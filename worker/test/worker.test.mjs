import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

import { createLiveClient } from '../../app/public/js/live.js';
import { ANALYTICS_VERSION } from '../../app/public/js/telemetry.js';
import atlas from '../../app/public/model/atlas.json' with { type: 'json' };
import worker, { LiveHub, queryTrendingFromD1 } from '../src/index.js';
import { isOriginAllowed, normalizeQuery, parseEventPayload, parseFeedbackPayload, slugifyDishKey, utcDay } from '../src/sanitize.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const MIGRATION_SQL =
  fs.readFileSync(path.join(__dirname, '../migrations/0001_analytics.sql'), 'utf8') +
  '\n' +
  fs.readFileSync(path.join(__dirname, '../migrations/0002_feedback.sql'), 'utf8') +
  '\n' +
  fs.readFileSync(path.join(__dirname, '../migrations/0003_outcomes.sql'), 'utf8');

/** Minimal D1-compatible wrapper over real Node built-in SQLite */
function createMockD1({ failBatch = false } = {}) {
  const db = new DatabaseSync(':memory:');
  db.exec(MIGRATION_SQL);
  let shouldFail = failBatch;

  return {
    db,
    setFail(v) {
      shouldFail = v;
    },
    prepare(sql) {
      return {
        sql,
        args: [],
        bind(...args) {
          return { ...this, args };
        },
        async all() {
          const stmt = db.prepare(this.sql);
          return { results: stmt.all(...this.args) };
        },
        async run() {
          const stmt = db.prepare(this.sql);
          return stmt.run(...this.args);
        },
      };
    },
    async batch(stmts) {
      if (shouldFail) throw new Error('Simulated D1 outage');
      db.exec('BEGIN');
      try {
        const out = [];
        for (const s of stmts) {
          const compiled = db.prepare(s.sql);
          out.push(compiled.run(...s.args));
        }
        db.exec('COMMIT');
        return out;
      } catch (err) {
        db.exec('ROLLBACK');
        throw err;
      }
    },
  };
}

/** Minimal Cloudflare DO ctx mock backed by real SQLite */
function createMockDoCtx(sharedDb = null) {
  const db = sharedDb || new DatabaseSync(':memory:');
  const sockets = new Set();
  let alarmAt = null;
  let autoResp = null;

  const sql = {
    exec(query, ...params) {
      const trimmed = query.trim();
      if (params.length === 0 && trimmed.includes(';') && trimmed.split(';').filter((s) => s.trim()).length > 1) {
        db.exec(trimmed);
        return { toArray: () => [] };
      }
      const stmt = db.prepare(trimmed);
      if (stmt.columns().length) {
        const rows = stmt.all(...params);
        return { toArray: () => rows };
      }
      stmt.run(...params);
      return { toArray: () => [] };
    },
  };

  return {
    id: 'global',
    db,
    sockets,
    getAutoResponse: () => autoResp,
    setWebSocketAutoResponse(pair) {
      autoResp = pair;
    },
    acceptWebSocket(ws) {
      sockets.add(ws);
      ws._onClose = () => sockets.delete(ws);
    },
    getWebSockets() {
      return [...sockets].filter((s) => !s.closed);
    },
    storage: {
      sql,
      transactionSync(fn) {
        db.exec('BEGIN');
        try {
          const result = fn();
          db.exec('COMMIT');
          return result;
        } catch (error) {
          db.exec('ROLLBACK');
          throw error;
        }
      },
      async getAlarm() {
        return alarmAt;
      },
      async setAlarm(ts) {
        alarmAt = ts;
      },
      clearAlarm() {
        alarmAt = null;
      },
    },
  };
}

function installMockWebSocketGlobals() {
  class MockSocket {
    constructor() {
      this.sent = [];
      this.closed = false;
    }
    send(msg) {
      if (this.closed) throw new Error('closed');
      this.sent.push(msg);
    }
    close() {
      this.closed = true;
      this._onClose?.();
    }
  }

  globalThis.WebSocketPair = class {
    constructor() {
      this[0] = new MockSocket();
      this[1] = new MockSocket();
    }
  };
  globalThis.WebSocketRequestResponsePair = class {
    constructor(req, res) {
      this.request = req;
      this.response = res;
    }
  };
  // Node's Response forbids status 101, so patch Response.constructor for WS upgrade tests only
  const OrigResponse = globalThis.Response;
  globalThis.Response = class extends OrigResponse {
    constructor(body, init) {
      if (init && init.status === 101) {
        super(null, { status: 200, headers: init.headers });
        this._wsStatus = 101;
        this.webSocket = init.webSocket;
      } else {
        super(body, init);
      }
    }
  };
  return () => {
    globalThis.Response = OrigResponse;
  };
}

describe('sanitize.js', () => {
  it('filters spam, URLs, and profanity from search queries', () => {
    assert.equal(normalizeQuery('  Tonkotsu Ramen  '), 'tonkotsu ramen');
    assert.equal(normalizeQuery('a'), '');
    assert.equal(normalizeQuery('https://spam.com/free'), '');
    assert.equal(normalizeQuery('visit foodmap.lol now'), '');
    assert.equal(normalizeQuery('fuck ramen'), '');
    assert.equal(normalizeQuery('12345'), '');
  });

  it('slugifies dish keys deterministically with iso2 prefix', () => {
    assert.equal(slugifyDishKey('Phở Bò', 'vn'), 'vn:pho-bo');
    assert.equal(slugifyDishKey('Cacio e Pepe', 'IT'), 'it:cacio-e-pepe');
  });

  it('validates event payloads and rejects invalid ones', () => {
    const sel = parseEventPayload(
      { kind: 'select', dishName: 'Tonkotsu Ramen', country: 'Japan', kitchen: 'Kyushu', iso2: 'jp', query: 'ramen' },
      'de',
    );
    assert.equal(sel.dishKey, 'jp:tonkotsu-ramen');
    assert.equal(sel.viewerIso, 'DE');
    assert.equal(sel.query, 'ramen');

    assert.equal(parseEventPayload({ kind: 'select', dishName: 'https://evil.com' }), null);
    assert.equal(parseEventPayload({ kind: 'translate', fromIso: 'JP', toIso: 'JP' }), null);
    assert.equal(parseEventPayload({ kind: 'unknown' }), null);
  });

  it('validates versioned outcomes and rejects contact details before they can be stored', () => {
    const search = {
      kind: 'search_outcome', version: ANALYTICS_VERSION, query: '  Chocolate   cake ',
      count: 6, rank: 2, outcome: 'selected', vegOnly: true, source: 'typed',
    };
    const parsed = parseEventPayload({ ...search, ts: 1, viewerIso: 'UK', session: 'test' }, 'ca');
    assert.equal(parsed.viewerIso, 'CA');
    assert.equal(parsed.query, 'chocolate cake');
    assert.equal(parsed.bucket, '6-10');
    assert.equal(parsed.rank, 2);
    assert.ok(!('session' in parsed) && !('count' in parsed) && parsed.ts !== 1);
    for (const change of [
      { version: 'other' }, { count: -1 }, { count: 2.5 }, { count: 1e6 },
      { rank: '2' }, { rank: 0 }, { rank: 7 }, { rank: -1 }, { vegOnly: 1 },
      { source: 'form' }, { outcome: 'opened' }, { outcome: 'miss', rank: 0 },
      { outcome: 'abandoned' }, { outcome: 'reformulated' },
      { query: 'text@example.test' }, { query: 'call +1 234 567 8900' },
      { query: 'example.test' }, { query: 'a'.repeat(49) }, { query: 'casino food' },
    ]) assert.equal(parseEventPayload({ ...search, ...change }), null, JSON.stringify(change));
    for (const [count, bucket] of [[0, '0'], [1, '1'], [5, '2-5'], [10, '6-10'], [11, '11+']]) {
      const event = parseEventPayload({ ...search, count, rank: 0, outcome: 'reformulated' });
      assert.equal(event.bucket, bucket);
    }
  });

  it('rejects personal search context and resolves public labels only from the atlas', () => {
    for (const query of ['my name is someone', 'person at example dot com', 'call me tomorrow', 'test@private.test']) {
      assert.equal(normalizeQuery(query), '');
      assert.equal(parseFeedbackPayload({ message: 'Thank you for the recipes', query }).data.contextQuery, '');
    }
    const fake = { dishName: 'Alice Smith', iso2: 'TH', dishKey: 'th:pad-thai' };
    assert.equal(parseEventPayload({ ...fake, kind: 'select' }), null);
    assert.equal(parseEventPayload({ ...fake, kind: 'save' }), null);
    const route = parseEventPayload({ ...fake, kind: 'translate', fromIso: 'JP', toIso: 'TH' });
    assert.equal(route.toIso, 'TH');
    assert.equal(route.dishName, undefined);
    const dish = parseEventPayload({
      kind: 'save', dishName: 'pad thai', iso2: 'TH', country: 'Alice Smith', kitchen: 'Personal text',
    });
    assert.equal(dish.dishName, 'Pad Thai');
    assert.equal(dish.country, 'Thailand');
    assert.equal(dish.kitchen, 'Thailand');
  });

  it('accepts only known catalog pairs, planes and match responses', () => {
    const pair = {
      kind: 'match_response', version: ANALYTICS_VERSION, originId: 0, dishId: 1, action: 'good', plane: 'globe',
    };
    for (const change of [
      { version: '' }, { originId: '0' }, { originId: -1 }, { dishId: 0 }, { dishId: 1.5 },
      { dishId: atlas.dishes.length }, { action: 'save' }, { plane: 'other' },
    ]) assert.equal(parseEventPayload({ ...pair, ...change }), null, JSON.stringify(change));
    assert.ok(parseEventPayload({ ...pair, dishId: atlas.dishes.length - 1 }));
    const event = parseEventPayload({ ...pair, query: 'private', name: 'private' }, 'FR');
    assert.ok(!('query' in event) && !('name' in event) && !('viewerIso' in event));
  });

  it('enforces allowed origins cleanly', () => {
    const env = { ALLOWED_ORIGINS: 'https://foodmap.lol,https://www.foodmap.lol', ALLOW_LOCAL_DEV: 'false' };
    assert.equal(
      isOriginAllowed(new Request('https://foodmap.lol/api/t', { method: 'POST', headers: { Origin: 'https://foodmap.lol' } }), env),
      true,
    );
    assert.equal(
      isOriginAllowed(new Request('https://foodmap.lol/api/t', { method: 'POST', headers: { Origin: 'https://evil.example' } }), env),
      false,
    );
    assert.equal(
      isOriginAllowed(
        new Request('http://localhost:4400/api/t', { method: 'POST', headers: { Origin: 'http://localhost:4400' } }),
        { ...env, ALLOW_LOCAL_DEV: 'true' },
      ),
      true,
    );
  });
});

describe('LiveHub Durable Object & D1 batching', () => {
  it('replays a lost acknowledgement after restart without duplicating chunks or dropping new arrivals', async () => {
    const d1 = createMockD1();
    const ctx = createMockDoCtx();
    const env = { DB: d1 };
    const hub = new LiveHub(ctx, env);
    hub.ensureSchema();
    const response = parseEventPayload({
      kind: 'match_response', version: ANALYTICS_VERSION, originId: 0, dishId: 1, action: 'bad', plane: 'palate',
    });
    for (let dishId = 1; dishId <= 90; dishId++) await hub.ingestEvent({ ...response, dishId });

    const batch = d1.batch;
    let calls = 0;
    d1.batch = async (stmts) => {
      const result = await batch(stmts);
      if (++calls === 2) {
        await hub.ingestEvent({ ...response, dishId: 90 });
        throw new Error('Lost D1 response after commit');
      }
      return result;
    };
    assert.equal(await hub.flushToD1(), false);
    const restarted = new LiveHub(ctx, env);
    restarted.ensureSchema();
    assert.equal(await restarted.flushToD1(), true);
    const rows = d1.db.prepare('SELECT dish_id, hits FROM match_response_daily ORDER BY dish_id').all();
    assert.equal(rows.length, 90);
    for (const row of rows) assert.equal(row.hits, row.dish_id === 90 ? 2 : 1);
  });

  it('keeps failed counters and an overdue retry deadline under continued traffic', async () => {
    const d1 = createMockD1();
    const ctx = createMockDoCtx();
    const hub = new LiveHub(ctx, { DB: d1 });
    hub.ensureSchema();
    const miss = parseEventPayload({ kind: 'miss', query: 'unlisted food' });
    await hub.ingestEvent(miss);
    const batch = d1.batch;
    d1.batch = async (stmts) => stmts.map(() => ({ success: false }));
    hub.setMeta('next_flush_at', Date.now() - 1);
    ctx.storage.clearAlarm();
    await hub.alarm();
    const retry = await ctx.storage.getAlarm();
    assert.ok(retry > miss.ts);
    await hub.ingestEvent({ ...miss, ts: retry + 1 });
    assert.equal(Number(hub.getMeta('next_flush_at')), retry);
    d1.batch = batch;
    hub.setMeta('next_flush_at', Date.now() - 1);
    await hub.alarm();
    assert.equal(d1.db.prepare('SELECT SUM(hits) AS n FROM query_daily').get().n, 2);
  });

  it('projects legacy feed rows to safe catalog fields in snapshots and ticks', () => {
    const ctx = createMockDoCtx();
    const hub = new LiveHub(ctx, {});
    hub.ensureSchema();
    const item = {
      kind: 'save', dishName: 'Pad Thai', iso2: 'TH', dishKey: 'th:pad-thai',
      ts: Date.now(), query: 'Alice Smith', country: 'Alice Smith', kitchen: 'Alice Smith',
    };
    const insert = ctx.db.prepare('INSERT INTO live_feed (dish_key, payload, ts) VALUES (?, ?, ?)');
    insert.run(item.dishKey, JSON.stringify(item), item.ts);
    insert.run('bad', JSON.stringify({ ...item, dishName: 'Alice Smith' }), item.ts);
    const feed = hub.getRecentFeed();
    assert.deepEqual(feed.map((r) => r.dishName), ['Pad Thai']);
    assert.ok(!JSON.stringify(feed).includes('Alice'));
    let tick;
    ctx.acceptWebSocket({ send: (frame) => { tick = JSON.parse(frame); } });
    hub.broadcastTick();
    assert.deepEqual(tick.events, feed);
  });

  it('handles WS upgrades, enforces MAX_WS_CLIENTS fallback, coalesces ticks, and survives hibernation', async () => {
    const restoreResponse = installMockWebSocketGlobals();
    try {
      const d1 = createMockD1();
      const ctx = createMockDoCtx();
      const env = {
        DB: d1,
        MAX_WS_CLIENTS: '2',
        BROADCAST_INTERVAL_MS: '500',
        FLUSH_INTERVAL_MS: '5000',
        FEED_MAX_ITEMS: '25',
      };

      const hub = new LiveHub(ctx, env);

      // 1. Connect two clients (up to MAX_WS_CLIENTS=2)
      const r1 = await hub.fetch(new Request('https://live-hub/live', { headers: { Upgrade: 'websocket' } }));
      assert.equal(r1._wsStatus, 101);
      const r2 = await hub.fetch(new Request('https://live-hub/live', { headers: { Upgrade: 'websocket' } }));
      assert.equal(r2._wsStatus, 101);
      assert.equal(hub.getOnlineCount(), 2);

      // 2. Third client hits soft cap -> graceful 503 poll fallback
      const r3 = await hub.fetch(new Request('https://live-hub/live', { headers: { Upgrade: 'websocket' } }));
      assert.equal(r3.status, 503);
      const fb = await r3.json();
      assert.equal(fb.fallback, 'poll');
      assert.equal(fb.online, 2);

      // 3. Ingest verified select + duplicate burst + raw miss query
      const now = Date.now();
      const ev1 = parseEventPayload(
        { kind: 'select', dishName: 'Tonkotsu Ramen', country: 'Japan', kitchen: 'Kyushu', iso2: 'JP', query: 'ramen' },
        'DE',
      );
      ev1.ts = now;
      await hub.ingestEvent(ev1);
      // Duplicate within 10s should still count for D1 analytics, but NOT spam live_feed twice
      await hub.ingestEvent({ ...ev1, ts: now + 1000 });
      // Raw miss must NEVER enter live_feed
      await hub.ingestEvent({ kind: 'miss', query: 'martian noodles', viewerIso: 'US', ts: now + 2000 });

      const feed = hub.getRecentFeed();
      assert.equal(feed.length, 1);
      assert.equal(feed[0].dishName, 'Tonkotsu Ramen');
      assert.equal(feed[0].viewerIso, 'DE');

      // 4. Simulate hibernation: create a brand-new LiveHub instance over the same SQLite DB
      const wokenHub = new LiveHub(ctx, env);
      wokenHub.ensureSchema();
      assert.equal(wokenHub.getRecentFeed().length, 1);

      // Trigger coalesced broadcast tick (pretend broadcast timer elapsed)
      wokenHub.setMeta('next_broadcast_at', String(Date.now() - 10));
      await wokenHub.alarm();

      const sockets = ctx.getWebSockets();
      // Every socket received init + 1 coalesced tick
      for (const s of sockets) {
        const ticks = s.sent.map((m) => JSON.parse(m)).filter((m) => m.type === 'tick');
        assert.equal(ticks.length, 1);
        assert.equal(ticks[0].online, 2);
        assert.equal(ticks[0].events.length, 1);
        assert.equal(ticks[0].events[0].dishName, 'Tonkotsu Ramen');
      }

      // 5. Simulate D1 outage -> pending rows retained; then recover -> flushed cleanly
      d1.setFail(true);
      wokenHub.setMeta('next_flush_at', String(Date.now() - 10));
      await wokenHub.alarm();
      assert.equal(d1.db.prepare('SELECT COUNT(*) AS c FROM dish_daily').get().c, 0);
      assert.ok(await ctx.storage.getAlarm());

      d1.setFail(false);
      wokenHub.setMeta('next_flush_at', String(Date.now() - 10));
      await wokenHub.alarm();

      // Verify rolled-up counts in D1
      const dishRow = d1.db.prepare('SELECT * FROM dish_daily').get();
      assert.equal(dishRow.dish_key, 'jp:tonkotsu-ramen');
      assert.equal(dishRow.selects, 2);

      const missRow = d1.db.prepare("SELECT * FROM query_daily WHERE query = 'martian noodles'").get();
      assert.equal(missRow.zero_results, 1);
    } finally {
      restoreResponse();
    }
  });
});

describe('Worker router & D1 trending query', () => {
  it('rejects malformed searches and does not acknowledge an unavailable Durable Object', async () => {
    const env = {
      LIVE_HUB: { idFromName: (name) => name, get: () => ({ fetch: async () => new Response(null, { status: 503 }) }) },
    };
    const post = (query) => worker.fetch(new Request('https://foodmap.lol/api/t', {
      method: 'POST', headers: { Origin: 'https://foodmap.lol' },
      body: JSON.stringify({
        kind: 'search_outcome', version: ANALYTICS_VERSION, query, outcome: 'miss',
        count: 0, rank: 0, source: 'place', vegOnly: false,
      }),
    }), env);
    assert.equal((await post('private@example.test')).status, 400);
    assert.equal((await post('pudding')).status, 503);
  });

  it('rolls up settled searches and match actions without leaking queries or duplicating legacy metrics', async (t) => {
    const d1 = createMockD1();
    const ctx = createMockDoCtx();
    const hub = new LiveHub(ctx, { DB: d1 });
    const env = {
      LIVE_HUB: {
        idFromName: (name) => name,
        get: () => ({ fetch: (url, init) => hub.fetch(new Request(url, init)) }),
      },
    };
    const sent = [];
    const saved = [];
    let selections = 0;
    const globals = {
      document: Object.assign(new EventTarget(), { getElementById: () => null, querySelectorAll: () => [] }),
      location: new URL('https://foodmap.lol/'),
      WebSocket: undefined,
      sessionStorage: { getItem: () => null, setItem: (_, value) => saved.push(value) },
      fetch: (url, init) => {
        if (url !== '/api/t') return worker.fetch(new Request(new URL(url, 'https://foodmap.lol')), env);
        assert.equal(init.credentials, 'omit');
        assert.equal(init.referrerPolicy, 'origin');
        assert.equal(init.keepalive, true);
        const event = JSON.parse(init.body);
        if (event.kind === 'select' && ++selections === 1) {
          return Promise.resolve(new Response(null, { status: 503 }));
        }
        sent.push(event);
        return Promise.resolve(new Response(null, { status: 204 }));
      },
    };
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
    for (const [key, value] of Object.entries(globals)) {
      const prior = Object.getOwnPropertyDescriptor(globalThis, key);
      t.after(() => {
        if (prior) Object.defineProperty(globalThis, key, prior);
        else delete globalThis[key];
      });
      Object.defineProperty(globalThis, key, { configurable: true, value });
    }

    const live = createLiveClient({ getDishPlace: () => ({ iso2: 'IT' }) });
    await live.start();
    const search = { query: ' Chocolate ', count: 12, rank: 3, source: 'typed', vegOnly: true, outcome: 'selected' };
    live.trackSearchOutcome({ ...search, query: 'a@example.test' });
    live.trackSearchOutcome({ ...search, query: 'call 555 555 1111' });
    live.trackSearchOutcome({ ...search, query: 'my name is Alice' });
    live.trackSearchOutcome({ ...search, query: 'alice at example dot com' });
    assert.deepEqual(sent, []);
    for (let i = 0; i < 5; i++) live.trackSearchOutcome(search);
    live.trackSearchOutcome({ ...search, query: 'unknown dish', count: 0, rank: 0, outcome: 'miss' });
    for (const outcome of ['reformulated', 'abandoned', 'browse', 'compare']) {
      live.trackSearchOutcome({ ...search, query: 'desserts', rank: 0, source: 'chip', outcome });
    }
    const origin = { id: 0, name: 'Butter Chicken' };
    const dish = { id: 4523, name: 'Spaghetti Carbonara' };
    for (const action of ['compare', 'accepted', 'good', 'bad', 'ingredients', 'country']) {
      live.trackMatch({ origin, dish, action, plane: 'craft' });
    }
    await live.trackDishSelect(dish);
    assert.equal(selections, 1, 'failed delivery must not trigger an automatic replay');
    await live.trackDishSelect(dish);
    await live.trackDishSelect(dish);
    assert.equal(selections, 2, 'allow a new selection after a failure, dedupe after acknowledgement');
    assert.ok(!saved.join('').includes('chocolate'));
    assert.ok(!('query' in sent.at(-1)));
    for (const body of sent) {
      const req = new Request('https://foodmap.lol/api/t', {
        method: 'POST', headers: { Origin: 'https://foodmap.lol' }, body: JSON.stringify(body),
      });
      req.cf = { country: 'DE' };
      assert.equal((await worker.fetch(req, env)).status, 204);
    }

    assert.equal(hub.getRecentFeed().length, 1);
    assert.equal(hub.getRecentFeed()[0].kind, 'select');
    assert.equal(await hub.flushToD1(), true);
    const { db } = d1;
    const searchRow = db.prepare('SELECT * FROM search_outcome_daily WHERE outcome = ?').get('selected');
    assert.equal(searchRow.query, 'chocolate');
    assert.equal(searchRow.hits, 5);
    assert.equal(searchRow.selected_rank, 3);
    assert.equal(searchRow.veg_only, 1);
    assert.equal(searchRow.result_bucket, '11+');
    assert.ok(!('viewer_iso' in searchRow));
    assert.equal(db.prepare('SELECT SUM(hits) AS n FROM search_outcome_daily').get().n, 10);
    const countries = db.prepare('SELECT * FROM search_geo_report').all();
    assert.equal(countries.length, 1);
    assert.equal(countries[0].viewer_iso, 'DE');
    assert.equal(countries[0].hits, 5);
    assert.ok(!('query' in countries[0]));
    assert.equal(db.prepare('SELECT SUM(hits) AS n FROM match_response_daily').get().n, 6);
    assert.equal(db.prepare('SELECT COUNT(*) AS n FROM pair_daily').get().n, 0);
    assert.equal(db.prepare('SELECT SUM(hits) AS n FROM query_daily').get().n, 6);
    assert.equal(db.prepare('SELECT zero_results FROM query_daily WHERE query = ?').get('unknown dish').zero_results, 1);
    const trending = await queryTrendingFromD1(d1, {});
    assert.deepEqual(trending.popularQueries, [{ query: 'chocolate', hits: 5 }]);
  });

  it('ranks surging dishes above stale ones and gates popular queries by MIN_QUERY_HITS', async () => {
    const d1 = createMockD1();
    const today = utcDay(Date.now());
    const fiveDaysAgo = utcDay(Date.now() - 5 * 86_400_000);

    // Dish A: steady older popularity (30 selects 5 days ago, 0 today)
    d1.db
      .prepare(
        'INSERT INTO dish_daily (day, dish_key, dish_name, country, kitchen, iso2, selects, saves) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
      )
      .run(fiveDaysAgo, 'it:spaghetti-carbonara', 'Spaghetti Carbonara', 'Italy', 'Rome', 'IT', 30, 2);

    // Dish B: surging today (18 selects + 4 saves today)
    d1.db
      .prepare(
        'INSERT INTO dish_daily (day, dish_key, dish_name, country, kitchen, iso2, selects, saves) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
      )
      .run(today, 'my:curry-laksa', 'Curry Laksa', 'Alice Smith', 'Alice Smith', 'MY', 18, 4);
    d1.db.prepare('INSERT INTO dish_daily (day, dish_key, dish_name, iso2, selects) VALUES (?, ?, ?, ?, ?)')
      .run(today, 'my:alice-smith', 'Alice Smith', 'MY', 50);

    // Queries: one above MIN_QUERY_HITS=5, one below, one zero-result only
    const qStmt = d1.db.prepare('INSERT INTO query_daily (day, query, hits, zero_results) VALUES (?, ?, ?, ?)');
    qStmt.run(today, 'laksa', 14, 0);
    qStmt.run(today, 'pad thai', 2, 0);
    qStmt.run(today, 'pizza', 12, 12);
    qStmt.run(today, 'butter chicken', 14, 13);
    qStmt.run(today, 'old@example.test', 14, 0);
    qStmt.run(today, 'alice smith', 100, 0);
    qStmt.run(today, 'alice smith ramen', 90, 0);
    qStmt.run(today, '山田太郎', 80, 0);
    qStmt.run(today, 'chocolate cake', 7, 2);
    const route = d1.db.prepare('INSERT INTO pair_daily (day, from_iso, to_iso, hits) VALUES (?, ?, ?, ?)');
    route.run(today, 'Alice Smith', 'MY', 45);
    route.run(today, 'IT', 'MY', 4);

    const trending = await queryTrendingFromD1(d1, { MIN_QUERY_HITS: '5' });
    assert.deepEqual(trending.trendingDishes.map((d) => d.dishName), ['Curry Laksa', 'Spaghetti Carbonara']);
    assert.equal(trending.trendingDishes[0].country, 'Malaysia');
    assert.ok(!JSON.stringify(trending).includes('Alice'));
    assert.deepEqual(trending.popularQueries, [{ query: 'laksa', hits: 14 }, { query: 'chocolate cake', hits: 5 }]);
    assert.deepEqual(trending.trendingRoutes, [{ fromIso: 'IT', toIso: 'MY', hits: 4 }]);
  });

  it('serves /api/health, /api/t, /api/live/snapshot, and /api/trending end-to-end', async () => {
    const d1 = createMockD1();
    const ctx = createMockDoCtx();
    let hubInstance = null;

    const env = {
      DB: d1,
      ALLOWED_ORIGINS: 'https://foodmap.lol',
      SHARD_COUNT: '1',
      MIN_QUERY_HITS: '1',
      LIVE_HUB: {
        idFromName: (name) => name,
        get: () => {
          if (!hubInstance) hubInstance = new LiveHub(ctx, env);
          return {
            fetch: (input, init) => hubInstance.fetch(input instanceof Request ? input : new Request(input, init)),
          };
        },
      },
    };

    const healthRes = await worker.fetch(new Request('https://foodmap.lol/api/health'), env);
    assert.equal(healthRes.status, 200);
    assert.equal((await healthRes.json()).ok, true);

    // Reject disallowed origin
    const badOrigin = await worker.fetch(
      new Request('https://foodmap.lol/api/t', {
        method: 'POST',
        headers: { Origin: 'https://evil.site' },
        body: JSON.stringify({ kind: 'select', dishName: 'Ramen', iso2: 'JP' }),
      }),
      env,
    );
    assert.equal(badOrigin.status, 403);

    // Accept valid event
    const okTrack = await worker.fetch(
      new Request('https://foodmap.lol/api/t', {
        method: 'POST',
        headers: { Origin: 'https://foodmap.lol', 'Content-Type': 'application/json' },
        body: JSON.stringify({ kind: 'select', dishName: 'Pad Thai', country: 'Thailand', iso2: 'TH', query: 'pad thai' }),
      }),
      env,
    );
    assert.equal(okTrack.status, 204);

    // Snapshot immediately shows Pad Thai in live feed
    const snapRes = await worker.fetch(new Request('https://foodmap.lol/api/live/snapshot'), env);
    assert.equal(snapRes.status, 200);
    const snap = await snapRes.json();
    assert.equal(snap.feed.length, 1);
    assert.equal(snap.feed[0].dishName, 'Pad Thai');

    // Flush to D1 & fetch /api/trending
    await hubInstance.flushToD1();
    const trendRes = await worker.fetch(new Request('https://foodmap.lol/api/trending'), env);
    assert.equal(trendRes.status, 200);
    const trend = await trendRes.json();
    assert.equal(trend.trendingDishes[0].dishName, 'Pad Thai');
    // A permissive environment value must not reveal one-off queries.
    assert.deepEqual(trend.popularQueries, []);
    assert.equal(d1.db.prepare('SELECT hits FROM query_daily WHERE query = ?').get('pad thai').hits, 1);
  });

  it('stores valid feedback in D1 and blocks bots, spam, duplicates, and floods', async () => {
    const d1 = createMockD1();
    const env = {
      DB: d1,
      ALLOWED_ORIGINS: 'https://foodmap.lol',
      FEEDBACK_MAX_PER_IP_DAY: '2',
      FEEDBACK_COOLDOWN_MS: '60000',
      FEEDBACK_MAX_PER_DAY: '50',
    };

    const postFb = (payload, { origin = 'https://foodmap.lol', ip = '203.0.113.10' } = {}) =>
      worker.fetch(
        new Request('https://foodmap.lol/api/feedback', {
          method: 'POST',
          headers: {
            Origin: origin,
            'Content-Type': 'application/json',
            'CF-Connecting-IP': ip,
          },
          body: JSON.stringify(payload),
        }),
        env,
      );

    // 1. Disallowed origin rejected
    const badOrigin = await postFb({ message: 'Great app, love Brazil dishes!', elapsedMs: 5000 }, { origin: 'https://spam.example' });
    assert.equal(badOrigin.status, 403);

    // 2. Honeypot silently dropped (201, 0 rows written)
    const honey = await postFb({ message: 'Looks awesome!', website: 'https://bot.spam', elapsedMs: 5000 });
    assert.equal(honey.status, 201);
    assert.equal(d1.db.prepare('SELECT COUNT(*) AS c FROM feedback').get().c, 0);

    // 3. Too-fast bot submit (<1200ms) silently dropped
    const fastBot = await postFb({ message: 'Automated fast bot message', elapsedMs: 300 });
    assert.equal(fastBot.status, 201);
    assert.equal(d1.db.prepare('SELECT COUNT(*) AS c FROM feedback').get().c, 0);

    // 4. URLs, spam keywords, gibberish, and all-caps rejected (400)
    assert.equal((await postFb({ message: 'Check out https://evil.com now', elapsedMs: 4000 })).status, 400);
    assert.equal((await postFb({ message: 'Best online casino crypto bonus', elapsedMs: 4000 })).status, 400);
    assert.equal((await postFb({ message: 'aaaaaaaaaaaaaaa', elapsedMs: 4000 })).status, 400);
    assert.equal((await postFb({ message: 'THIS IS AN ALL CAPS SHOUTING SPAM MESSAGE', elapsedMs: 4000 })).status, 400);
    assert.equal((await postFb({ message: 'hi', elapsedMs: 4000 })).status, 400);

    // 5. Valid feedback saved cleanly with context and privacy-safe hashed IP
    const okRes = await postFb({
      kind: 'missing_dish',
      rating: 5,
      message: 'Please add Farofa de Banana to Brazil — love the globe!',
      dish: 'Feijoada',
      country: 'Brazil',
      plane: 'globe',
      query: 'farofa',
      elapsedMs: 6500,
    });
    assert.equal(okRes.status, 201);
    const rows = d1.db.prepare('SELECT * FROM feedback').all();
    assert.equal(rows.length, 1);
    assert.equal(rows[0].kind, 'missing_dish');
    assert.equal(rows[0].rating, 5);
    assert.equal(rows[0].context_dish, 'Feijoada');
    assert.equal(rows[0].context_country, 'Brazil');
    assert.equal(rows[0].context_plane, 'globe');
    assert.equal(rows[0].context_query, 'farofa');
    assert.notEqual(rows[0].client_hash, '203.0.113.10');
    assert.equal(rows[0].client_hash.length, 32);

    // 6. Immediate second submission from same IP hits 30s/60s cooldown (429)
    const coolRes = await postFb({
      kind: 'idea',
      message: 'Another quick suggestion right away',
      elapsedMs: 5000,
    });
    assert.equal(coolRes.status, 429);

    // 7. Identical message from a different IP is deduped cleanly (200, no extra row)
    const dupRes = await postFb(
      {
        kind: 'missing_dish',
        message: 'please add farofa de banana to brazil love the globe',
        elapsedMs: 5000,
      },
      { ip: '198.51.100.42' },
    );
    assert.equal(dupRes.status, 200);
    assert.equal((await dupRes.json()).deduped, true);
    assert.equal(d1.db.prepare('SELECT COUNT(*) AS c FROM feedback').get().c, 1);

    // 8. Different IP with fresh valid feedback succeeds
    const secondOk = await postFb(
      {
        kind: 'bad_match',
        message: 'Samosa matching Lihapiirakka in Finland is spot on now!',
        dish: 'Samosa',
        country: 'Finland',
        elapsedMs: 8000,
      },
      { ip: '198.51.100.42' },
    );
    assert.equal(secondOk.status, 201);
    assert.equal(d1.db.prepare('SELECT COUNT(*) AS c FROM feedback').get().c, 2);

    // Direct sanitize helper sanity check
    assert.equal(parseFeedbackPayload({ message: 'Valid note about ramen', website: '' }).ok, true);
  });
});

describe('Remote Streamable HTTP MCP server (/mcp)', () => {
  it('handles initialize, tools/list, all 5 tools against live V15 engine, widget resource, and Meta Muse / OpenAI error contracts', async () => {
    const { loadFlavorEngine } = await import('../../app/public/model/flavorEngine.js');
    const engine = await loadFlavorEngine(path.join(__dirname, '../../app/public/model'));
    const env = { __TEST_ENGINE: engine };

    const postMcp = (payload) =>
      worker.fetch(
        new Request('https://foodmap.lol/mcp', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: typeof payload === 'string' ? payload : JSON.stringify(payload),
        }),
        env,
      );

    // 1. Clean 404 JSON on /.well-known/oauth-* (required by Meta Muse for no-auth servers)
    const oauthRes = await worker.fetch(new Request('https://foodmap.lol/.well-known/oauth-authorization-server'), env);
    assert.equal(oauthRes.status, 404);
    assert.equal((await oauthRes.json()).error, 'oauth_not_required');

    // 2. Malformed JSON returns strict JSON-RPC -32700 Parse Error (never HTML 500)
    const badJsonRes = await postMcp('{not valid json');
    assert.equal(badJsonRes.status, 400);
    assert.equal((await badJsonRes.json()).error.code, -32700);

    // 3. GET /mcp discovery metadata
    const infoRes = await worker.fetch(new Request('https://foodmap.lol/mcp', { method: 'GET' }), env);
    assert.equal(infoRes.status, 200);
    const info = await infoRes.json();
    assert.equal(info.ok, true);
    assert.equal(info.tools.length, 5);

    // 4. initialize handshake
    const initRes = await postMcp({
      jsonrpc: '2.0',
      id: 1,
      method: 'initialize',
      params: { protocolVersion: '2025-03-26', capabilities: {}, clientInfo: { name: 'test', version: '1.0' } },
    });
    assert.equal(initRes.status, 200);
    const initData = await initRes.json();
    assert.equal(initData.result.protocolVersion, '2025-03-26');
    assert.equal(initData.result.serverInfo.name, 'foodmap-lol');

    // 5. tools/list has 5 strictly readOnlyHint: true tools
    const listRes = await postMcp({ jsonrpc: '2.0', id: 2, method: 'tools/list', params: {} });
    const listData = await listRes.json();
    assert.equal(listData.result.tools.length, 5);
    for (const tool of listData.result.tools) {
      assert.equal(tool.annotations.readOnlyHint, true);
      assert.ok(tool.description.length > 20);
    }

    // 6. translate_dish_to_country (Butter Chicken -> Japan)
    const trRes = await postMcp({
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: { name: 'translate_dish_to_country', arguments: { dishName: 'Butter Chicken', targetCountry: 'Japan', limit: 3 } },
    });
    const trData = await trRes.json();
    assert.equal(trData.result.structuredContent.matches.length, 3);
    assert.equal(trData.result.structuredContent.targetCountry.id, 'jp');
    assert.ok(trData.result.structuredContent.exploreUrl.includes('compare=jp'));

    // 7. search_dishes (multilingual CJK synonym: 花椒)
    const searchRes = await postMcp({
      jsonrpc: '2.0',
      id: 4,
      method: 'tools/call',
      params: { name: 'search_dishes', arguments: { query: '花椒', limit: 5 } },
    });
    const searchData = await searchRes.json();
    assert.ok(searchData.result.structuredContent.count >= 5);

    // 8. shift_dish_flavor (Pad Thai -> spicier)
    const flavRes = await postMcp({
      jsonrpc: '2.0',
      id: 5,
      method: 'tools/call',
      params: { name: 'shift_dish_flavor', arguments: { dishName: 'Pad Thai', direction: 'spicier', limit: 3 } },
    });
    const flavData = await flavRes.json();
    assert.equal(flavData.result.structuredContent.matches.length, 3);

    // 9. shift_dish_cooking_method (Butter Chicken -> skillet 15m)
    const methRes = await postMcp({
      jsonrpc: '2.0',
      id: 6,
      method: 'tools/call',
      params: { name: 'shift_dish_cooking_method', arguments: { dishName: 'Butter Chicken', method: 'skillet', targetMinutes: 15, limit: 3 } },
    });
    const methData = await methRes.json();
    assert.equal(methData.result.structuredContent.matches.length, 3);
    assert.ok(methData.result.structuredContent.matches[0].cookMinutes <= 30);

    // 10. explore_country_cuisine (Bhutan -> dessert)
    const expRes = await postMcp({
      jsonrpc: '2.0',
      id: 7,
      method: 'tools/call',
      params: { name: 'explore_country_cuisine', arguments: { country: 'Bhutan', course: 'dessert', limit: 5 } },
    });
    const expData = await expRes.json();
    assert.ok(expData.result.structuredContent.dishes.length >= 1);

    // 11. resources/read ChatGPT Apps SDK widget HTML
    const widRes = await postMcp({
      jsonrpc: '2.0',
      id: 8,
      method: 'resources/read',
      params: { uri: 'ui://widget/foodmap-card.html' },
    });
    const widData = await widRes.json();
    assert.equal(widData.result.contents[0].mimeType, 'text/html+skybridge');
    assert.ok(widData.result.contents[0].text.includes('foodmap.lol'));

    // 12. Unknown method returns -32601
    const unkRes = await postMcp({ jsonrpc: '2.0', id: 9, method: 'unknown/method', params: {} });
    assert.equal((await unkRes.json()).error.code, -32601);
  });
});
