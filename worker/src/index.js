import { LiveHub } from './liveHub.js';
import { handleMcpRequest, handleWellKnownOAuth } from './mcp.js';
import {
  catalogDish,
  cleanIso2,
  corsHeaders,
  isAllowedQueryForDisplay,
  isOriginAllowed,
  parseEventPayload,
  parseFeedbackPayload,
  sha256Hex,
  utcDay,
} from './sanitize.js';

export { LiveHub };

function getShardCount(env) {
  const n = Number(env?.SHARD_COUNT);
  return Number.isFinite(n) && n >= 1 ? Math.min(32, Math.floor(n)) : 1;
}

function getHubStub(request, env, shardOverride = null) {
  const shards = getShardCount(env);
  let idx = 0;
  if (shards > 1) {
    if (shardOverride !== null) {
      idx = Math.abs(shardOverride) % shards;
    } else {
      // Stable-ish shard distribution by colo or IP without storing PII
      const key =
        request.cf?.colo ||
        request.headers.get('CF-Connecting-IP') ||
        String(Math.floor(Math.random() * shards));
      let h = 0;
      for (let i = 0; i < key.length; i++) h = (h * 31 + key.charCodeAt(i)) | 0;
      idx = Math.abs(h) % shards;
    }
  }
  const id = env.LIVE_HUB.idFromName(shards === 1 ? 'global' : `shard-${idx}`);
  return env.LIVE_HUB.get(id);
}

async function getEdgeCache() {
  if (typeof caches !== 'undefined' && caches.default) return caches.default;
  return null;
}

function jsonResponse(data, { status = 200, cacheControl = 'no-store', extraHeaders = {} } = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': cacheControl,
      ...extraHeaders,
    },
  });
}

async function handleTrack(request, env) {
  if (!isOriginAllowed(request, env)) {
    return new Response('Forbidden origin', { status: 403 });
  }

  let body;
  try {
    const text = await request.text();
    if (!text || text.length > 2048) {
      return new Response('Payload too large', { status: 413 });
    }
    body = JSON.parse(text);
  } catch {
    return new Response('Invalid JSON', { status: 400 });
  }

  const viewerIso = cleanIso2(request.cf?.country || '');
  const event = parseEventPayload(body, viewerIso);
  if (!event) {
    return new Response('Invalid event', { status: 400 });
  }

  // Don't acknowledge a beacon until LiveHub has durably queued the counters.
  const headers = corsHeaders(request, env);
  try {
    const res = await getHubStub(request, env).fetch('https://live-hub/ingest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(event),
    });
    if (res.ok) return new Response(null, { status: 204, headers });
  } catch {
    // Do not log the request, query, or storage error text.
  }
  console.error('analytics_ingest_failed');
  return new Response('Analytics unavailable', { status: 503, headers });
}

async function handleLiveWs(request, env) {
  if (!isOriginAllowed(request, env)) {
    return new Response('Forbidden origin', { status: 403 });
  }
  const stub = getHubStub(request, env);
  const res = await stub.fetch('https://live-hub/live', {
    method: 'GET',
    headers: request.headers,
  });
  return res;
}

async function handleLiveSnapshot(request, env, ctx) {
  const ttl = Math.max(2, Number(env?.SNAPSHOT_CACHE_TTL_SEC) || 5);
  const cache = await getEdgeCache();
  const cacheKey = new Request('https://cache.foodmap.lol/api/live/snapshot?v=2', { method: 'GET' });

  if (cache) {
    const cached = await cache.match(cacheKey);
    if (cached) {
      const headers = new Headers(cached.headers);
      for (const [k, v] of Object.entries(corsHeaders(request, env))) headers.set(k, v);
      return new Response(cached.body, { status: cached.status, headers });
    }
  }

  const shards = getShardCount(env);
  let online = 0;
  let feed = [];
  if (shards === 1) {
    const stub = getHubStub(request, env, 0);
    const res = await stub.fetch('https://live-hub/snapshot');
    const data = await res.json();
    online = Number(data.online) || 0;
    feed = Array.isArray(data.feed) ? data.feed : [];
  } else {
    // Stage 2: merge snapshots across shards
    const results = await Promise.all(
      Array.from({ length: shards }, (_, i) =>
        getHubStub(request, env, i)
          .fetch('https://live-hub/snapshot')
          .then((r) => r.json())
          .catch(() => ({ online: 0, feed: [] })),
      ),
    );
    for (const r of results) {
      online += Number(r.online) || 0;
      if (Array.isArray(r.feed)) feed.push(...r.feed);
    }
    feed.sort((a, b) => (b.ts || 0) - (a.ts || 0));
    feed = feed.slice(0, 25);
  }

  const response = jsonResponse(
    { online, feed, mode: 'snapshot', serverTime: Date.now() },
    {
      cacheControl: `public, max-age=${ttl}, stale-while-revalidate=${ttl * 2}`,
      extraHeaders: corsHeaders(request, env),
    },
  );

  if (cache) {
    const toStore = response.clone();
    if (ctx && typeof ctx.waitUntil === 'function') {
      ctx.waitUntil(cache.put(cacheKey, toStore));
    } else {
      await cache.put(cacheKey, toStore);
    }
  }

  return response;
}

export async function queryTrendingFromD1(db, env) {
  const now = Date.now();
  const dayToday = utcDay(now);
  const dayYesterday = utcDay(now - 86_400_000);
  const day7dAgo = utcDay(now - 7 * 86_400_000);
  const minQueryHits = Math.max(5, Number(env?.MIN_QUERY_HITS) || 5);

  if (!db) {
    return { trendingDishes: [], popularQueries: [], trendingRoutes: [], updatedAt: now };
  }

  // Rising score: compares last 48h activity against prior 7d daily baseline with Laplace smoothing (+5)
  const [dishRes, queryRes, routeRes] = await Promise.all([
    db
      .prepare(
        `SELECT
           dish_key,
           MAX(dish_name) AS dish_name,
           MAX(iso2) AS iso2,
           SUM(CASE WHEN day >= ? THEN selects + saves * 2 ELSE 0 END) AS recent_score,
           SUM(CASE WHEN day < ? THEN selects + saves * 2 ELSE 0 END) AS prev_score,
           SUM(selects) AS total_selects,
           SUM(saves) AS total_saves
         FROM dish_daily
         WHERE day >= ?
         GROUP BY dish_key
         ORDER BY (CAST(recent_score AS REAL) / (CAST(prev_score AS REAL) / 6.0 + 5.0)) DESC,
                  total_selects DESC
         LIMIT 16`,
      )
      .bind(dayYesterday, dayYesterday, day7dAgo)
      .all(),

    db
      .prepare(
        `SELECT query, SUM(hits - zero_results) AS hits
         FROM query_daily
         WHERE day >= ?
         GROUP BY query
         HAVING SUM(hits - zero_results) >= ?
         ORDER BY hits DESC
         LIMIT 12`,
      )
      .bind(day7dAgo, minQueryHits)
      .all(),

    db
      .prepare(
        `SELECT from_iso, to_iso, SUM(hits) AS hits
         FROM pair_daily
         WHERE day >= ?
         GROUP BY from_iso, to_iso
         ORDER BY hits DESC
         LIMIT 8`,
      )
      .bind(day7dAgo)
      .all(),
  ]);

  const trendingDishes = [];
  for (const r of dishRes?.results || []) {
    const dish = catalogDish(r.dish_name, r.iso2, r.dish_key);
    if (dish) trendingDishes.push({
      ...dish,
      selects: Number(r.total_selects) || 0,
      saves: Number(r.total_saves) || 0,
      recent: Number(r.recent_score) || 0,
    });
  }

  const popularQueries = (queryRes?.results || [])
    .filter((r) => isAllowedQueryForDisplay(r.query))
    .slice(0, 8)
    .map((r) => ({
      query: r.query,
      hits: Number(r.hits) || 0,
    }));

  const trendingRoutes = [];
  for (const r of routeRes?.results || []) {
    const fromIso = cleanIso2(r.from_iso);
    const toIso = cleanIso2(r.to_iso);
    if (fromIso && toIso && fromIso !== toIso) {
      trendingRoutes.push({ fromIso, toIso, hits: Number(r.hits) || 0 });
    }
  }

  return {
    day: dayToday,
    trendingDishes,
    popularQueries,
    trendingRoutes,
    updatedAt: now,
  };
}

async function handleTrending(request, env, ctx) {
  const ttl = Math.max(30, Number(env?.TRENDING_CACHE_TTL_SEC) || 300);
  const cache = await getEdgeCache();
  const cacheKey = new Request('https://cache.foodmap.lol/api/trending?v=3', { method: 'GET' });

  if (cache) {
    const cached = await cache.match(cacheKey);
    if (cached) {
      const headers = new Headers(cached.headers);
      for (const [k, v] of Object.entries(corsHeaders(request, env))) headers.set(k, v);
      return new Response(cached.body, { status: cached.status, headers });
    }
  }

  let data;
  try {
    data = await queryTrendingFromD1(env.DB, env);
  } catch {
    console.error('trending_query_failed');
    return jsonResponse(
      { trendingDishes: [], popularQueries: [], trendingRoutes: [], updatedAt: Date.now() },
      { status: 200, cacheControl: 'public, max-age=30', extraHeaders: corsHeaders(request, env) },
    );
  }

  const response = jsonResponse(data, {
    cacheControl: `public, max-age=${ttl}, stale-while-revalidate=${ttl * 2}`,
    extraHeaders: corsHeaders(request, env),
  });

  if (cache) {
    const toStore = response.clone();
    if (ctx && typeof ctx.waitUntil === 'function') {
      ctx.waitUntil(cache.put(cacheKey, toStore));
    } else {
      await cache.put(cacheKey, toStore);
    }
  }

  return response;
}

async function handleFeedback(request, env) {
  const cors = corsHeaders(request, env);
  if (!isOriginAllowed(request, env)) {
    return jsonResponse({ ok: false, error: 'Forbidden origin' }, { status: 403, extraHeaders: cors });
  }

  let body;
  try {
    const text = await request.text();
    if (!text || text.length > 4096) {
      return jsonResponse({ ok: false, error: 'Payload too large.' }, { status: 413, extraHeaders: cors });
    }
    body = JSON.parse(text);
  } catch {
    return jsonResponse({ ok: false, error: 'Invalid JSON.' }, { status: 400, extraHeaders: cors });
  }

  const viewerIso = cleanIso2(request.cf?.country || '');
  const parsed = parseFeedbackPayload(body, viewerIso);
  if (parsed.honeypot) {
    // Silently drop suspected bot without writing to D1
    return jsonResponse({ ok: true }, { status: 201, extraHeaders: cors });
  }
  if (!parsed.ok) {
    return jsonResponse({ ok: false, error: parsed.error }, { status: parsed.status || 400, extraHeaders: cors });
  }

  if (!env?.DB) {
    return jsonResponse({ ok: false, error: 'Feedback storage unavailable.' }, { status: 503, extraHeaders: cors });
  }

  const now = Date.now();
  const day = utcDay(now);
  const rawIp =
    request.headers.get('CF-Connecting-IP') ||
    request.headers.get('X-Forwarded-For')?.split(',')[0]?.trim() ||
    'unknown';
  const salt = String(env?.FEEDBACK_HASH_SALT || 'foodmap-fb-v1');
  const [clientHashFull, msgHashFull] = await Promise.all([
    sha256Hex(`${day}|${rawIp}|${salt}`),
    sha256Hex(parsed.data.normalizedForHash),
  ]);
  const clientHash = clientHashFull.slice(0, 32);
  const msgHash = msgHashFull.slice(0, 32);

  const maxPerClientDay = Math.max(1, Number(env?.FEEDBACK_MAX_PER_IP_DAY) || 3);
  const cooldownMs = Math.max(5_000, Number(env?.FEEDBACK_COOLDOWN_MS) || 30_000);
  const maxGlobalDay = Math.max(50, Number(env?.FEEDBACK_MAX_PER_DAY) || 500);

  try {
    const [clientStatRes, dupRes, globalRes] = await Promise.all([
      env.DB.prepare(
        `SELECT COUNT(*) AS cnt, MAX(created_at) AS last_ts
         FROM feedback
         WHERE day = ? AND client_hash = ?`,
      )
        .bind(day, clientHash)
        .all(),
      env.DB.prepare(
        `SELECT COUNT(*) AS cnt
         FROM feedback
         WHERE day = ? AND msg_hash = ?`,
      )
        .bind(day, msgHash)
        .all(),
      env.DB.prepare(
        `SELECT COUNT(*) AS cnt
         FROM feedback
         WHERE day = ?`,
      )
        .bind(day)
        .all(),
    ]);

    const cRow = clientStatRes?.results?.[0] || {};
    const clientCnt = Number(cRow.cnt) || 0;
    const lastTs = Number(cRow.last_ts) || 0;
    if (clientCnt >= maxPerClientDay || (lastTs > 0 && now - lastTs < cooldownMs)) {
      return jsonResponse(
        { ok: false, error: 'Please wait a bit before sending more feedback.' },
        { status: 429, extraHeaders: cors },
      );
    }

    const dupCnt = Number(dupRes?.results?.[0]?.cnt) || 0;
    if (dupCnt > 0) {
      return jsonResponse({ ok: true, deduped: true }, { status: 200, extraHeaders: cors });
    }

    const globalCnt = Number(globalRes?.results?.[0]?.cnt) || 0;
    if (globalCnt >= maxGlobalDay) {
      return jsonResponse(
        { ok: false, error: 'Feedback inbox is full for today — please try again tomorrow.' },
        { status: 429, extraHeaders: cors },
      );
    }

    const d = parsed.data;
    await env.DB.prepare(
      `INSERT INTO feedback (
         created_at, day, kind, rating, message,
         context_dish, context_country, context_plane, context_query,
         viewer_iso, client_hash, msg_hash
       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    )
      .bind(
        now,
        day,
        d.kind,
        d.rating,
        d.message,
        d.contextDish,
        d.contextCountry,
        d.contextPlane,
        d.contextQuery,
        d.viewerIso,
        clientHash,
        msgHash,
      )
      .run();

    return jsonResponse({ ok: true }, { status: 201, extraHeaders: cors });
  } catch {
    console.error('feedback_write_failed');
    return jsonResponse(
      { ok: false, error: 'Could not save feedback right now.' },
      { status: 500, extraHeaders: cors },
    );
  }
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);

    if (url.pathname === '/mcp' || url.pathname === '/api/mcp') {
      return handleMcpRequest(request, env);
    }

    if (url.pathname.startsWith('/.well-known/oauth-')) {
      return handleWellKnownOAuth();
    }

    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: corsHeaders(request, env) });
    }

    if (url.pathname === '/api/health' && request.method === 'GET') {
      return jsonResponse(
        { ok: true, shardCount: getShardCount(env) },
        { cacheControl: 'no-store', extraHeaders: corsHeaders(request, env) },
      );
    }

    if (url.pathname === '/api/t' && request.method === 'POST') {
      return handleTrack(request, env);
    }

    if (url.pathname === '/api/feedback' && request.method === 'POST') {
      return handleFeedback(request, env);
    }

    if (url.pathname === '/api/live' && request.method === 'GET') {
      return handleLiveWs(request, env);
    }

    if (url.pathname === '/api/live/snapshot' && request.method === 'GET') {
      return handleLiveSnapshot(request, env, ctx);
    }

    if (url.pathname === '/api/trending' && request.method === 'GET') {
      return handleTrending(request, env, ctx);
    }

    return new Response('Not found', { status: 404 });
  },
};
