import { utcDay } from './sanitize.js';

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
    const out = [];
    for (const r of rows) {
      try {
        out.push(JSON.parse(r.payload));
      } catch {
        // ignore malformed row
      }
    }
    return out;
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
    const target = nextBroadcastAt > now ? nextBroadcastAt : now + this.broadcastIntervalMs;
    this.setMeta('next_broadcast_at', target);
    await this.scheduleEarliestAlarm(target);
  }

  async scheduleFlush(now = Date.now()) {
    const nextFlushAt = Number(this.getMeta('next_flush_at', '0'));
    if (nextFlushAt > now) {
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
    let hasPendingD1 = false;
    let addedToFeed = false;

    if (ev.kind === 'select' || ev.kind === 'save') {
      const selInc = ev.kind === 'select' ? 1 : 0;
      const saveInc = ev.kind === 'save' ? 1 : 0;
      sql.exec(
        `INSERT INTO pending_dishes (day, dish_key, dish_name, country, kitchen, iso2, selects, saves)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(day, dish_key) DO UPDATE SET
           dish_name = excluded.dish_name,
           country = CASE WHEN excluded.country != '' THEN excluded.country ELSE pending_dishes.country END,
           kitchen = CASE WHEN excluded.kitchen != '' THEN excluded.kitchen ELSE pending_dishes.kitchen END,
           iso2 = CASE WHEN excluded.iso2 != '' THEN excluded.iso2 ELSE pending_dishes.iso2 END,
           selects = pending_dishes.selects + excluded.selects,
           saves = pending_dishes.saves + excluded.saves`,
        day,
        ev.dishKey,
        ev.dishName,
        ev.country || '',
        ev.kitchen || '',
        ev.iso2 || '',
        selInc,
        saveInc,
      );
      hasPendingD1 = true;

      if (ev.query) {
        sql.exec(
          `INSERT INTO pending_queries (day, query, hits, zero_results)
           VALUES (?, ?, 1, 0)
           ON CONFLICT(day, query) DO UPDATE SET hits = pending_queries.hits + 1`,
          day,
          ev.query,
        );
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
      sql.exec(
        `INSERT INTO pending_queries (day, query, hits, zero_results)
         VALUES (?, ?, 1, 1)
         ON CONFLICT(day, query) DO UPDATE SET
           hits = pending_queries.hits + 1,
           zero_results = pending_queries.zero_results + 1`,
        day,
        ev.query,
      );
      hasPendingD1 = true;
      // Intentionally NEVER broadcast raw miss queries to the live feed.
    } else if (ev.kind === 'translate' && ev.fromIso && ev.toIso) {
      sql.exec(
        `INSERT INTO pending_pairs (day, from_iso, to_iso, hits)
         VALUES (?, ?, ?, 1)
         ON CONFLICT(day, from_iso, to_iso) DO UPDATE SET hits = pending_pairs.hits + 1`,
        day,
        ev.fromIso,
        ev.toIso,
      );
      hasPendingD1 = true;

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
    }

    if (addedToFeed) {
      await this.scheduleBroadcast(now);
    }
    if (hasPendingD1) {
      await this.scheduleFlush(now);
    }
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
      if (ok) {
        this.setMeta('next_flush_at', '0');
      } else {
        // Retry on next flush interval if D1 transiently failed
        this.setMeta('next_flush_at', now + this.flushIntervalMs);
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

    const events = [];
    for (const r of newRows) {
      try {
        events.push(JSON.parse(r.payload));
      } catch {
        // ignore
      }
    }

    const frame = JSON.stringify({
      type: 'tick',
      online,
      events,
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

  async flushToD1() {
    const sql = this.ctx.storage.sql;
    const dishes = sql.exec('SELECT * FROM pending_dishes').toArray();
    const queries = sql.exec('SELECT * FROM pending_queries').toArray();
    const pairs = sql.exec('SELECT * FROM pending_pairs').toArray();

    if (dishes.length === 0 && queries.length === 0 && pairs.length === 0) {
      return true;
    }

    if (!this.env?.DB) {
      // Allow local/test usage without D1 bound
      return true;
    }

    const stmts = [];
    for (const d of dishes) {
      stmts.push(
        this.env.DB.prepare(
          `INSERT INTO dish_daily (day, dish_key, dish_name, country, kitchen, iso2, selects, saves)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(day, dish_key) DO UPDATE SET
             dish_name = excluded.dish_name,
             country = CASE WHEN excluded.country != '' THEN excluded.country ELSE dish_daily.country END,
             kitchen = CASE WHEN excluded.kitchen != '' THEN excluded.kitchen ELSE dish_daily.kitchen END,
             iso2 = CASE WHEN excluded.iso2 != '' THEN excluded.iso2 ELSE dish_daily.iso2 END,
             selects = dish_daily.selects + excluded.selects,
             saves = dish_daily.saves + excluded.saves`,
        ).bind(d.day, d.dish_key, d.dish_name, d.country, d.kitchen, d.iso2, d.selects, d.saves),
      );
    }

    for (const q of queries) {
      stmts.push(
        this.env.DB.prepare(
          `INSERT INTO query_daily (day, query, hits, zero_results)
           VALUES (?, ?, ?, ?)
           ON CONFLICT(day, query) DO UPDATE SET
             hits = query_daily.hits + excluded.hits,
             zero_results = query_daily.zero_results + excluded.zero_results`,
        ).bind(q.day, q.query, q.hits, q.zero_results),
      );
    }

    for (const p of pairs) {
      stmts.push(
        this.env.DB.prepare(
          `INSERT INTO pair_daily (day, from_iso, to_iso, hits)
           VALUES (?, ?, ?, ?)
           ON CONFLICT(day, from_iso, to_iso) DO UPDATE SET
             hits = pair_daily.hits + excluded.hits`,
        ).bind(p.day, p.from_iso, p.to_iso, p.hits),
      );
    }

    try {
      // D1 batch executes up to ~100 statements comfortably per chunk
      const CHUNK = 80;
      for (let i = 0; i < stmts.length; i += CHUNK) {
        await this.env.DB.batch(stmts.slice(i, i + CHUNK));
      }
      sql.exec('DELETE FROM pending_dishes');
      sql.exec('DELETE FROM pending_queries');
      sql.exec('DELETE FROM pending_pairs');
      return true;
    } catch (err) {
      console.error('LiveHub D1 flush failed, retaining pending rows for retry:', err);
      return false;
    }
  }
}
