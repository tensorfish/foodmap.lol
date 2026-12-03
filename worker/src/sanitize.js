/**
 * Sanitization, validation, and normalization helpers for foodmap.lol telemetry.
 *
 * Golden rule:
 *   - NEVER broadcast raw free-text search queries to other users in the live feed.
 *   - Only verified catalog dish events (select/save/translate) enter the live feed.
 *   - Raw queries are strictly sanitized, length-capped, and threshold-gated in D1.
 */

export const VALID_KINDS = new Set(['select', 'save', 'translate', 'miss']);

const URL_LIKE_RE = /(https?:\/\/|www\.|\.(com|net|org|io|gg|xyz|ru|cn|lol)\b)/i;
const CONTROL_RE = /[\u0000-\u001F\u007F]/g;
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
