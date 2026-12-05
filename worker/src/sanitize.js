/**
 * Sanitization, validation, and normalization helpers for foodmap.lol telemetry.
 *
 * Golden rule:
 *   - NEVER broadcast raw free-text search queries to other users in the live feed.
 *   - Only verified catalog dish events (select/save/translate) enter the live feed.
 *   - Raw queries are strictly sanitized, length-capped, and threshold-gated in D1.
 */

export const VALID_KINDS = new Set(['select', 'save', 'translate', 'miss']);
export const VALID_FEEDBACK_KINDS = new Set([
  'missing_dish',
  'bad_match',
  'wrong_country',
  'idea',
  'general',
]);
const VALID_PLANES = new Set(['globe', 'palate', 'craft']);

const URL_LIKE_RE = /(https?:\/\/|www\.|\.(com|net|org|io|gg|xyz|ru|cn|lol|co|me|ly|tv|ai|shop|store|click|top|info)\b)/i;
const FEEDBACK_SPAM_RE = /\b(viagra|cialis|casino|slots|poker|crypto|bitcoin|binance|forex|telegram|whatsapp|t\.me|onlyfans|escort|backlinks?|seo\s+services?|buy\s+followers|earn\s+money|click\s+here|free\s+money|loan\s+offer|porn|xxx)\b/i;
const REPEATED_CHAR_RE = /(.)\1{6,}/;
const CONTROL_RE = /[\u0000-\u001F\u007F]/g;
const FEEDBACK_CONTROL_RE = /[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g;
const MULTI_SPACE_RE = /\s+/g;
const ISO2_RE = /^[A-Z]{2}$/;
const DISH_KEY_RE = /^[a-z0-9:_-]{2,96}$/;

// Small safety blocklist for public "popular queries" chips (not exhaustive,
// paired with MIN_QUERY_HITS threshold and URL/symbol filtering).
const BLOCKED_QUERY_WORDS = new Set([
  'fuck', 'shit', 'bitch', 'cunt', 'nigger', 'nigga', 'faggot', 'retard',
  'porn', 'xxx', 'sex', 'nude', 'dick', 'pussy', 'whore', 'slut', 'nazi',
  'hitler', 'kill', 'suicide', 'viagra', 'casino', 'crypto', 'telegram',
]);

export function utcDay(ms = Date.now()) {
  return new Date(ms).toISOString().slice(0, 10);
}

export function cleanText(value, maxLen = 64) {
  if (typeof value !== 'string') return '';
  return value
    .replace(CONTROL_RE, ' ')
    .replace(MULTI_SPACE_RE, ' ')
    .trim()
    .slice(0, maxLen);
}

export function cleanIso2(value) {
  if (typeof value !== 'string') return '';
  const up = value.trim().toUpperCase();
  return ISO2_RE.test(up) ? up : '';
}

export function slugifyDishKey(name, iso2 = '') {
  const base = cleanText(name, 80)
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 72);
  if (!base) return '';
  const prefix = cleanIso2(iso2).toLowerCase();
  return prefix ? `${prefix}:${base}` : base;
}

export function cleanDishKey(value, fallbackName = '', fallbackIso2 = '') {
  if (typeof value === 'string') {
    const trimmed = value.trim().toLowerCase().slice(0, 96);
    if (DISH_KEY_RE.test(trimmed)) return trimmed;
  }
  return slugifyDishKey(fallbackName, fallbackIso2);
}

export function normalizeQuery(value) {
  const raw = cleanText(value, 48).toLowerCase();
  if (raw.length < 2 || raw.length > 48) return '';
  if (URL_LIKE_RE.test(raw)) return '';
  // Reject queries that are mostly punctuation/digits
  const letterCount = (raw.match(/\p{L}/gu) || []).length;
  if (letterCount < 2) return '';
  const tokens = raw.split(/[^a-z0-9]+/i).filter(Boolean);
  for (const tok of tokens) {
    if (BLOCKED_QUERY_WORDS.has(tok)) return '';
  }
  return raw;
}

export function isAllowedQueryForDisplay(query) {
  return Boolean(normalizeQuery(query));
}

export function parseEventPayload(raw, viewerIso = '') {
  if (!raw || typeof raw !== 'object') return null;

  const kind = typeof raw.kind === 'string' ? raw.kind.trim().toLowerCase() : '';
  if (!VALID_KINDS.has(kind)) return null;

  const ts = Date.now();
  const viewer = cleanIso2(viewerIso);

  if (kind === 'miss') {
    const query = normalizeQuery(raw.query);
    if (!query) return null;
    return { kind: 'miss', query, viewerIso: viewer, ts };
  }

  if (kind === 'translate') {
    const fromIso = cleanIso2(raw.fromIso);
    const toIso = cleanIso2(raw.toIso);
    const dishName = cleanText(raw.dishName, 72);
    const iso2 = cleanIso2(raw.iso2) || toIso;
    const dishKey = cleanDishKey(raw.dishKey, dishName, iso2);
    if (!fromIso || !toIso || fromIso === toIso) return null;
    return {
      kind: 'translate',
      fromIso,
      toIso,
      dishKey,
      dishName,
      country: cleanText(raw.country, 48),
      kitchen: cleanText(raw.kitchen, 48),
      iso2,
      viewerIso: viewer,
      ts,
    };
  }

  // kind === 'select' | 'save'
  const dishName = cleanText(raw.dishName, 72);
  if (dishName.length < 2 || URL_LIKE_RE.test(dishName)) return null;
  const iso2 = cleanIso2(raw.iso2);
  const dishKey = cleanDishKey(raw.dishKey, dishName, iso2);
  if (!dishKey) return null;

  const country = cleanText(raw.country, 48);
  const kitchen = cleanText(raw.kitchen, 48);
  const query = normalizeQuery(raw.query);

  return {
    kind,
    dishKey,
    dishName,
    country,
    kitchen,
    iso2,
    query,
    viewerIso: viewer,
    ts,
  };
}

export function isOriginAllowed(request, env) {
  const origin = request.headers.get('Origin');
  // Allow same-origin non-CORS requests or missing Origin only on GET/WS if Host matches
  const allowLocal = String(env?.ALLOW_LOCAL_DEV || '').toLowerCase() === 'true';
  const configured = String(env?.ALLOWED_ORIGINS || 'https://foodmap.lol,https://www.foodmap.lol')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);

  if (!origin) {
    // sendBeacon from browsers always includes Origin; allow direct curl/health if needed on GET
    return request.method === 'GET';
  }
  if (configured.includes(origin)) return true;
  if (allowLocal && /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i.test(origin)) {
    return true;
  }
  return false;
}

export function corsHeaders(request, env) {
  const origin = request.headers.get('Origin');
  if (!origin || !isOriginAllowed(request, env)) return {};
  return {
    'Access-Control-Allow-Origin': origin,
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
    'Vary': 'Origin',
  };
}

export function cleanFeedbackMessage(value, maxLen = 600) {
  if (typeof value !== 'string') return '';
  return value
    .replace(FEEDBACK_CONTROL_RE, ' ')
    .replace(/\r\n?/g, '\n')
    .replace(/[ \t]+/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
    .slice(0, maxLen);
}

/**
 * Validates and sanitizes a user feedback submission with anti-spam heuristics.
 * Returns:
 *   { honeypot: true }                  -> bot tripped hidden honeypot (silently accept & drop)
 *   { error: string, status: number }   -> user-facing validation error (400)
 *   { ok: true, data: {...} }           -> clean feedback ready for D1
 */
export function parseFeedbackPayload(raw, viewerIso = '') {
  if (!raw || typeof raw !== 'object') {
    return { error: 'Invalid request body.', status: 400 };
  }

  // 1. Silent honeypot trap (hidden "website" input bots auto-fill)
  if (typeof raw.website === 'string' && raw.website.trim().length > 0) {
    return { honeypot: true };
  }

  // 2. Minimum human dwell time check (bots submit in < 1.2s after opening form)
  const elapsedMs = Number(raw.elapsedMs);
  if (Number.isFinite(elapsedMs) && elapsedMs >= 0 && elapsedMs < 1200) {
    return { honeypot: true };
  }

  // 3. Message cleanliness & spam heuristics
  const message = cleanFeedbackMessage(raw.message, 600);
  if (message.length < 5) {
    return { error: 'Please write at least 5 characters.', status: 400 };
  }
  const letters = message.match(/\p{L}/gu) || [];
  if (letters.length < 3) {
    return { error: 'Please include a brief note in words.', status: 400 };
  }
  if (URL_LIKE_RE.test(message) || FEEDBACK_SPAM_RE.test(message)) {
    return { error: 'Links and promotional content are not allowed.', status: 400 };
  }
  if (REPEATED_CHAR_RE.test(message)) {
    return { error: 'Please enter a valid message.', status: 400 };
  }
  // Low-entropy keyboard mash guard (single character dominates > 65% of non-space chars)
  const compact = message.toLowerCase().replace(/\s+/g, '');
  if (compact.length >= 10) {
    const freq = new Map();
    let maxCount = 0;
    for (const ch of compact) {
      const c = (freq.get(ch) || 0) + 1;
      freq.set(ch, c);
      if (c > maxCount) maxCount = c;
    }
    if (maxCount / compact.length > 0.65) {
      return { error: 'Please enter a valid message.', status: 400 };
    }
  }
  // Excessive ALL-CAPS shouting spam guard (only when >= 25 letters)
  if (letters.length >= 25) {
    let upper = 0;
    for (const ch of letters) {
      if (ch === ch.toUpperCase() && ch !== ch.toLowerCase()) upper++;
    }
    if (upper / letters.length > 0.85) {
      return { error: 'Please avoid all-caps messages.', status: 400 };
    }
  }

  const rawKind = typeof raw.kind === 'string' ? raw.kind.trim().toLowerCase() : 'general';
  const kind = VALID_FEEDBACK_KINDS.has(rawKind) ? rawKind : 'general';

  const rawRating = Number(raw.rating);
  const rating = Number.isInteger(rawRating) && rawRating >= 1 && rawRating <= 5 ? rawRating : 0;

  const rawPlane = typeof raw.plane === 'string' ? raw.plane.trim().toLowerCase() : '';
  const contextPlane = VALID_PLANES.has(rawPlane) ? rawPlane : '';

  const contextDish = cleanText(raw.dish, 80);
  const contextCountry = cleanText(raw.country, 80);
  const contextQuery = cleanText(raw.query, 48);

  return {
    ok: true,
    data: {
      kind,
      rating,
      message,
      contextDish: URL_LIKE_RE.test(contextDish) ? '' : contextDish,
      contextCountry: URL_LIKE_RE.test(contextCountry) ? '' : contextCountry,
      contextPlane,
      contextQuery: URL_LIKE_RE.test(contextQuery) ? '' : contextQuery,
      viewerIso: cleanIso2(viewerIso),
      normalizedForHash: message.toLowerCase().replace(/[^a-z0-9\p{L}]+/gu, ' ').trim(),
    },
  };
}

export async function sha256Hex(input) {
  const bytes = new TextEncoder().encode(String(input || ''));
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}
