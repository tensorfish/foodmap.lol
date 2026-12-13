import { catalogDish, cleanIso2, utcDay } from './sanitize.js';

// Old ring-buffer rows predate catalog verification. Project both snapshots
// and WebSocket ticks onto the same public fields, including after restarts.
function publicFeed(rows) {
  const events = [];
  for (const { payload } of rows) {
    let item;
    try {
      item = JSON.parse(payload);
    } catch {
      continue;
    }
    if (!item || !Number.isFinite(item.ts)) continue;
    const { kind, ts } = item;
    if (kind !== 'select' && kind !== 'save' && kind !== 'translate') continue;
    const dish = catalogDish(item.dishName, item.iso2, item.dishKey);
    if (!dish) continue;
    const event = { kind, ...dish, viewerIso: cleanIso2(item.viewerIso), ts };
    if (kind === 'translate') {
      event.fromIso = cleanIso2(item.fromIso);
      event.toIso = dish.iso2;
    }
    events.push(event);
  }
  return events;
}

// Both SQLite stores use identical columns and increments. D1 checks the
// per-hub receipt inside the same transaction as the additive upserts.
function rollup(name, target, columns, update = 'hits = hits + excluded.hits') {
  const fields = columns.split(', ');
  const slots = fields.map(() => '?').join(', ');
  return {
    fields,
    add: `INSERT INTO pending_${name} (${columns}) VALUES (${slots}) ON CONFLICT DO UPDATE SET ${update}`,
    take: `DELETE FROM pending_${name}
           WHERE rowid IN (SELECT rowid FROM pending_${name} ORDER BY rowid LIMIT ?)
           RETURNING ${columns}`,
    apply: `INSERT INTO ${target} (${columns}) SELECT ${slots}
            WHERE NOT EXISTS (SELECT 1 FROM analytics_flush WHERE hub = ? AND sequence >= ?)
            ON CONFLICT DO UPDATE SET ${update}`,
  };
}

const ROLLUPS = {
  dishes: rollup('dishes', 'dish_daily', 'day, dish_key, dish_name, country, kitchen, iso2, selects, saves',
    `dish_name = excluded.dish_name,
     country = COALESCE(NULLIF(excluded.country, ''), country),
     kitchen = COALESCE(NULLIF(excluded.kitchen, ''), kitchen),
     iso2 = COALESCE(NULLIF(excluded.iso2, ''), iso2),
     selects = selects + excluded.selects, saves = saves + excluded.saves`),
  queries: rollup('queries', 'query_daily', 'day, query, hits, zero_results',
    'hits = hits + excluded.hits, zero_results = zero_results + excluded.zero_results'),
  pairs: rollup('pairs', 'pair_daily', 'day, from_iso, to_iso, hits'),
  searches: rollup('searches', 'search_outcome_daily',
    'day, version, query, outcome, source, veg_only, result_bucket, selected_rank, hits'),
  geo: rollup('geo', 'search_geo_daily', 'day, version, viewer_iso, outcome, hits'),
  matches: rollup('matches', 'match_response_daily', 'day, version, origin_id, dish_id, action, plane, hits'),
};

const BATCH_SIZE = 80;

/**
 * LiveHub — SQLite-backed Cloudflare Durable Object with WebSocket Hibernation.
 *
 * Responsibilities:
 *  1. Track live online explorers (`ctx.getWebSockets().length`) with zero idle duration cost.
 *  2. Maintain a hibernation-safe ring buffer of the last N verified catalog events.
 *  3. Coalesce outgoing WebSocket broadcasts (max 1 tick per BROADCAST_INTERVAL_MS).
 *  4. Batch analytics counters locally in DO SQLite and flush to D1 every FLUSH_INTERVAL_MS.
 *  5. Enforce MAX_WS_CLIENTS soft cap and signal overflow clients to use the 5s edge snapshot.
 */
export class LiveHub {
  constructor(ctx, env) {
    this.ctx = ctx;
    this.env = env;
    this.schemaReady = false;

    // Auto-respond to lightweight keepalive pings without waking the DO from hibernation.
    if (
      typeof this.ctx?.setWebSocketAutoResponse === 'function' &&
      typeof WebSocketRequestResponsePair === 'function'
    ) {
      this.ctx.setWebSocketAutoResponse(new WebSocketRequestResponsePair('ping', 'pong'));
    }
  }

  get maxWsClients() {
    const n = Number(this.env?.MAX_WS_CLIENTS);
    return Number.isFinite(n) && n > 0 ? Math.floor(n) : 500;
  }

  get broadcastIntervalMs() {
    const n = Number(this.env?.BROADCAST_INTERVAL_MS);
    return Number.isFinite(n) && n >= 500 ? Math.floor(n) : 2000;
  }

  get flushIntervalMs() {
    const n = Number(this.env?.FLUSH_INTERVAL_MS);
    return Number.isFinite(n) && n >= 5000 ? Math.floor(n) : 30000;
  }

  get feedMaxItems() {
    const n = Number(this.env?.FEED_MAX_ITEMS);
    return Number.isFinite(n) && n >= 5 ? Math.min(100, Math.floor(n)) : 25;
  }

  ensureSchema() {
    if (this.schemaReady) return;
    const sql = this.ctx.storage.sql;
    sql.exec(`
      CREATE TABLE IF NOT EXISTS live_feed (
        id       INTEGER PRIMARY KEY AUTOINCREMENT,
        dish_key TEXT NOT NULL,
        viewer   TEXT NOT NULL DEFAULT '',
        payload  TEXT NOT NULL,
        ts       INTEGER NOT NULL
      );

      CREATE TABLE IF NOT EXISTS pending_dishes (
        day       TEXT NOT NULL,
        dish_key  TEXT NOT NULL,
        dish_name TEXT NOT NULL,
        country   TEXT NOT NULL DEFAULT '',
        kitchen   TEXT NOT NULL DEFAULT '',
        iso2      TEXT NOT NULL DEFAULT '',
        selects   INTEGER NOT NULL DEFAULT 0,
        saves     INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (day, dish_key)
      );

      CREATE TABLE IF NOT EXISTS pending_queries (
        day          TEXT NOT NULL,
        query        TEXT NOT NULL,
        hits         INTEGER NOT NULL DEFAULT 0,
        zero_results INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (day, query)
      );

      CREATE TABLE IF NOT EXISTS pending_pairs (
        day      TEXT NOT NULL,
        from_iso TEXT NOT NULL,
        to_iso   TEXT NOT NULL,
        hits     INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (day, from_iso, to_iso)
      );

      CREATE TABLE IF NOT EXISTS pending_searches (
        day TEXT NOT NULL, version TEXT NOT NULL, query TEXT NOT NULL,
        outcome TEXT NOT NULL, source TEXT NOT NULL, veg_only INTEGER NOT NULL,
        result_bucket TEXT NOT NULL, selected_rank INTEGER NOT NULL, hits INTEGER NOT NULL,
        PRIMARY KEY (day, version, query, outcome, source, veg_only, result_bucket, selected_rank)
      );

      CREATE TABLE IF NOT EXISTS pending_geo (
        day TEXT NOT NULL, version TEXT NOT NULL, viewer_iso TEXT NOT NULL,
        outcome TEXT NOT NULL, hits INTEGER NOT NULL,
        PRIMARY KEY (day, version, viewer_iso, outcome)
      );

      CREATE TABLE IF NOT EXISTS pending_matches (
        day TEXT NOT NULL, version TEXT NOT NULL, origin_id INTEGER NOT NULL,
        dish_id INTEGER NOT NULL, action TEXT NOT NULL, plane TEXT NOT NULL, hits INTEGER NOT NULL,
        PRIMARY KEY (day, version, origin_id, dish_id, action, plane)
      );

      CREATE TABLE IF NOT EXISTS flush_outbox (
        metric TEXT PRIMARY KEY,
        payload TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS meta (
        k TEXT PRIMARY KEY,
        v TEXT NOT NULL
      );
    `);
    this.schemaReady = true;
  }

  getMeta(key, fallback = '') {
    const rows = this.ctx.storage.sql.exec('SELECT v FROM meta WHERE k = ?', key).toArray();
    return rows.length ? rows[0].v : fallback;
  }

  setMeta(key, value) {
    this.ctx.storage.sql.exec(
      'INSERT INTO meta (k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v',
      key,
      String(value),
    );
  }

  getRecentFeed(limit = this.feedMaxItems) {
    const rows = this.ctx.storage.sql
      .exec('SELECT payload FROM live_feed ORDER BY id DESC LIMIT ?', limit)
      .toArray();
    return publicFeed(rows);
  }

  getOnlineCount() {
    return this.ctx.getWebSockets().length;
  }

  async scheduleEarliestAlarm(targetMs) {
    const current = await this.ctx.storage.getAlarm();
    if (current == null || targetMs < current) {
      await this.ctx.storage.setAlarm(targetMs);
    }
  }

  async scheduleBroadcast(now = Date.now()) {
    const nextBroadcastAt = Number(this.getMeta('next_broadcast_at', '0'));
    if (nextBroadcastAt) return this.scheduleEarliestAlarm(nextBroadcastAt);
    const target = now + this.broadcastIntervalMs;
    this.setMeta('next_broadcast_at', target);
    await this.scheduleEarliestAlarm(target);
  }

  async scheduleFlush(now = Date.now()) {
    const nextFlushAt = Number(this.getMeta('next_flush_at', '0'));
    // Arrivals after a deadline must not postpone a due flush/retry. During
    // an active flush the outbox is frozen and new arrivals need a new tick.
    if (nextFlushAt && (nextFlushAt > now || !this.flushing)) {
      await this.scheduleEarliestAlarm(nextFlushAt);
      return;
    }
    const target = now + this.flushIntervalMs;
    this.setMeta('next_flush_at', target);
    await this.scheduleEarliestAlarm(target);
  }

  async fetch(request) {
    this.ensureSchema();
    const url = new URL(request.url);

    if (url.pathname === '/live') {
      return this.handleWebSocketUpgrade(request);
    }

    if (url.pathname === '/snapshot') {
      return Response.json({
        online: this.getOnlineCount(),
        feed: this.getRecentFeed(),
        mode: 'snapshot',
        serverTime: Date.now(),
      });
    }

    if (url.pathname === '/ingest' && request.method === 'POST') {
      let ev;
      try {
        ev = await request.json();
      } catch {
        return new Response('Bad JSON', { status: 400 });
      }
      await this.ingestEvent(ev);
      return new Response(null, { status: 204 });
    }

    if (url.pathname === '/flush' && request.method === 'POST') {
      const flushed = await this.flushToD1();
      return Response.json({ ok: true, flushed });
    }

    return new Response('Not found', { status: 404 });
  }

  async handleWebSocketUpgrade(request) {
    const upgradeHeader = request.headers.get('Upgrade') || '';
    if (upgradeHeader.toLowerCase() !== 'websocket') {
      return new Response('Expected WebSocket upgrade', { status: 426 });
    }

    const currentOnline = this.getOnlineCount();
    if (currentOnline >= this.maxWsClients) {
      // Graceful overload fallback: client switches to 5s edge-cached /api/live/snapshot
      return Response.json(
        {
          fallback: 'poll',
          online: currentOnline,
          retryAfterMs: 5000,
        },
        { status: 503 },
      );
    }

    const pair = new WebSocketPair();
    const [client, server] = Object.values(pair);
    this.ctx.acceptWebSocket(server);

    const online = this.getOnlineCount();
    const feed = this.getRecentFeed();
    const now = Date.now();

    try {
      server.send(
        JSON.stringify({
          type: 'init',
          online,
          feed,
          serverTime: now,
        }),
      );
    } catch {
      // socket closed immediately
    }

    // Coalesce presence update to existing sockets on the next 2s tick
    this.setMeta('presence_dirty', '1');
    await this.scheduleBroadcast(now);

    return new Response(null, { status: 101, webSocket: client });
  }

  async webSocketMessage(ws, message) {
    if (message === 'ping') {
      try {
        ws.send('pong');
      } catch {
        // ignore
      }
      return;
    }
    // Clients do not push telemetry over WS (writes go through POST /api/t for WAF rate limiting).
    // Allow explicit JSON ping for clients that prefer structured heartbeats.
    if (typeof message === 'string' && message.length <= 64) {
      try {
        const data = JSON.parse(message);
        if (data?.type === 'ping') {
          ws.send(JSON.stringify({ type: 'pong', serverTime: Date.now() }));
        }
      } catch {
        // ignore unknown frames
      }
    }
  }

  async webSocketClose(ws) {
    this.ensureSchema();
    try {
      ws.close(1000, 'closing');
    } catch {
      // already closed
    }
    this.setMeta('presence_dirty', '1');
    await this.scheduleBroadcast(Date.now());
  }

  async webSocketError(ws) {
    this.ensureSchema();
    try {
      ws.close(1011, 'error');
    } catch {
      // already closed
    }
    this.setMeta('presence_dirty', '1');
    await this.scheduleBroadcast(Date.now());
  }

  async ingestEvent(ev) {
    if (!ev || typeof ev !== 'object') return;
    const now = Number.isFinite(ev.ts) ? ev.ts : Date.now();
    const day = utcDay(now);
    const sql = this.ctx.storage.sql;
    let addedToFeed = false;

    if (ev.kind === 'search_outcome') {
      sql.exec(ROLLUPS.searches.add, day, ev.version, ev.query, ev.outcome, ev.source,
        Number(ev.vegOnly), ev.bucket, ev.rank, 1);
      if (ev.viewerIso) {
        sql.exec(ROLLUPS.geo.add, day, ev.version, ev.viewerIso, ev.outcome, 1);
      }
      // Keep query_daily comparable with old clients: selections and misses
      // only. A reformulation or unselected result must not inflate trending.
      if (ev.rank > 0 || ev.outcome === 'miss') {
        sql.exec(ROLLUPS.queries.add, day, ev.query, 1, Number(ev.outcome === 'miss'));
      }
    } else if (ev.kind === 'match_response') {
      sql.exec(ROLLUPS.matches.add, day, ev.version, ev.originId, ev.dishId, ev.action, ev.plane, 1);
    } else if (ev.kind === 'select' || ev.kind === 'save') {
      sql.exec(ROLLUPS.dishes.add, day, ev.dishKey, ev.dishName, ev.country || '',
        ev.kitchen || '', ev.iso2 || '', Number(ev.kind === 'select'), Number(ev.kind === 'save'));
      if (ev.kind === 'select' && ev.query) {
        sql.exec(ROLLUPS.queries.add, day, ev.query, 1, 0);
      }

      addedToFeed = this.appendToLiveFeed({
        kind: ev.kind,
        dishKey: ev.dishKey,
        dishName: ev.dishName,
        country: ev.country || '',
        kitchen: ev.kitchen || '',
        iso2: ev.iso2 || '',
        viewerIso: ev.viewerIso || '',
        ts: now,
      });
    } else if (ev.kind === 'miss' && ev.query) {
      sql.exec(ROLLUPS.queries.add, day, ev.query, 1, 1);
    } else if (ev.kind === 'translate' && ev.fromIso && ev.toIso) {
      sql.exec(ROLLUPS.pairs.add, day, ev.fromIso, ev.toIso, 1);

      if (ev.dishKey && ev.dishName) {
        addedToFeed = this.appendToLiveFeed({
          kind: 'translate',
          dishKey: ev.dishKey,
          dishName: ev.dishName,
          country: ev.country || '',
          kitchen: ev.kitchen || '',
          iso2: ev.iso2 || ev.toIso,
          fromIso: ev.fromIso,
          toIso: ev.toIso,
          viewerIso: ev.viewerIso || '',
          ts: now,
        });
      }
    } else {
      return;
    }

    await this.scheduleFlush(now);
    if (addedToFeed) await this.scheduleBroadcast(now);
  }

  appendToLiveFeed(item) {
    const sql = this.ctx.storage.sql;
    const dedupeCutoff = item.ts - 10_000;
    const dupes = sql
      .exec(
        'SELECT 1 FROM live_feed WHERE dish_key = ? AND viewer = ? AND ts >= ? LIMIT 1',
        item.dishKey,
        item.viewerIso || '',
        dedupeCutoff,
      )
      .toArray();
    if (dupes.length > 0) return false;

    sql.exec(
      'INSERT INTO live_feed (dish_key, viewer, payload, ts) VALUES (?, ?, ?, ?)',
      item.dishKey,
      item.viewerIso || '',
      JSON.stringify(item),
      item.ts,
    );

    // Keep ring buffer bounded to FEED_MAX_ITEMS
    sql.exec(
      `DELETE FROM live_feed
       WHERE id NOT IN (SELECT id FROM live_feed ORDER BY id DESC LIMIT ?)`,
      this.feedMaxItems,
    );
    return true;
  }

  async alarm() {
    this.ensureSchema();
    const now = Date.now();

    // 1. Broadcast coalesced live tick if due
    const nextBroadcastAt = Number(this.getMeta('next_broadcast_at', '0'));
    if (nextBroadcastAt > 0 && now >= nextBroadcastAt) {
      this.setMeta('next_broadcast_at', '0');
      this.broadcastTick(now);
    }

    // 2. Flush batched counters to D1 if due
    const nextFlushAt = Number(this.getMeta('next_flush_at', '0'));
    if (nextFlushAt > 0 && now >= nextFlushAt) {
      const ok = await this.flushToD1();
      // An event may have scheduled a new flush while D1 was in flight.
      if (Number(this.getMeta('next_flush_at')) === nextFlushAt) {
        this.setMeta('next_flush_at', ok ? 0 : Date.now() + this.flushIntervalMs);
      }
    }

    // 3. Re-arm only if there is still pending future work; otherwise let DO hibernate at $0
    const pendingBroadcast = Number(this.getMeta('next_broadcast_at', '0'));
    const pendingFlush = Number(this.getMeta('next_flush_at', '0'));
    const candidates = [pendingBroadcast, pendingFlush].filter((t) => t > 0);
    if (candidates.length > 0) {
      await this.ctx.storage.setAlarm(Math.max(now + 250, Math.min(...candidates)));
    }
  }

  broadcastTick(now = Date.now()) {
    const sql = this.ctx.storage.sql;
    const lastId = Number(this.getMeta('last_broadcast_id', '0'));
    const lastOnline = Number(this.getMeta('last_broadcast_online', '-1'));
    const presenceDirty = this.getMeta('presence_dirty', '0') === '1';

    const newRows = sql
      .exec('SELECT id, payload FROM live_feed WHERE id > ? ORDER BY id ASC', lastId)
      .toArray();
    const online = this.getOnlineCount();

    const maxId = newRows.length ? newRows[newRows.length - 1].id : lastId;
    this.setMeta('last_broadcast_id', maxId);
    this.setMeta('last_broadcast_online', online);
    this.setMeta('presence_dirty', '0');

    if (newRows.length === 0 && !presenceDirty && online === lastOnline) {
      return 0;
    }

    const sockets = this.ctx.getWebSockets();
    if (sockets.length === 0) return 0;

    const frame = JSON.stringify({
      type: 'tick',
      online,
      events: publicFeed(newRows),
      serverTime: now,
    });

    let sent = 0;
    for (const ws of sockets) {
      try {
        ws.send(frame);
        sent++;
      } catch {
        try {
          ws.close(1011, 'send failed');
        } catch {
          // ignore
        }
      }
    }
    return sent;
  }

  takeBatch() {
    const { storage } = this.ctx;
    const sql = storage.sql;
    const saved = sql.exec('SELECT metric, payload FROM flush_outbox').toArray();
    if (saved.length) {
      return saved.map(({ metric, payload }) => ({ metric, rows: JSON.parse(payload) }));
    }

    // Freeze at most one batch. New arrivals (even for the same daily key)
    // now accumulate separately, and a restart can resume the exact snapshot.
    return storage.transactionSync(() => {
      const groups = [];
      let remaining = BATCH_SIZE;
      for (const metric in ROLLUPS) {
        const rows = sql.exec(ROLLUPS[metric].take, remaining).toArray();
        if (!rows.length) continue;
        sql.exec('INSERT INTO flush_outbox (metric, payload) VALUES (?, ?)', metric, JSON.stringify(rows));
        groups.push({ metric, rows });
        remaining -= rows.length;
        if (!remaining) break;
      }
      if (groups.length) this.setMeta('flush_sequence', Number(this.getMeta('flush_sequence', '0')) + 1);
      return groups;
    });
  }

  flushToD1() {
    // Internal /flush and an alarm can overlap across the D1 await.
    this.flushing ??= this.drainBatches().finally(() => { this.flushing = null; });
    return this.flushing;
  }

  async drainBatches() {
    const db = this.env.DB;
    const hub = this.ctx.id.toString();
    // Bound work per invocation even if writes keep arriving during a flush.
    for (let batch = 0; batch < 4; batch++) {
      const groups = this.takeBatch();
      if (!groups.length) return true;
      const sequence = Number(this.getMeta('flush_sequence'));
      try {
        const stmts = [];
        for (const { metric, rows } of groups) {
          const { apply, fields } = ROLLUPS[metric];
          const statement = db.prepare(apply);
          for (const row of rows) {
            stmts.push(statement.bind(...fields.map((key) => row[key]), hub, sequence));
          }
        }
        stmts.push(db.prepare(
          `INSERT INTO analytics_flush (hub, sequence) VALUES (?, ?)
           ON CONFLICT(hub) DO UPDATE SET sequence = MAX(sequence, excluded.sequence)`,
        ).bind(hub, sequence));
        const results = await db.batch(stmts);
        if (results.length !== stmts.length || results.some((r) => r.success === false)) {
          throw new Error('Incomplete analytics batch');
        }
      } catch {
        this.setMeta('flush_failures', Number(this.getMeta('flush_failures', '0')) + 1);
        console.error('analytics_flush_failed');
        return false;
      }
      // If the response or this local acknowledgement is lost, replaying
      // the same sequence cannot increment previously committed D1 rows.
      this.ctx.storage.sql.exec('DELETE FROM flush_outbox');
    }
    this.setMeta('next_flush_at', Date.now() + 250);
    await this.scheduleEarliestAlarm(Number(this.getMeta('next_flush_at')));
    return true;
  }
}
