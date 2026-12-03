/**
 * foodmap.lol Live Presence, Live Activity Feed & Trending Client
 *
 * Connects to the companion Cloudflare Worker mounted at /api/*:
 *  - GET  /api/live/snapshot  (5s edge-cached bootstrap & viral overload fallback)
 *  - GET  /api/live           (WebSocket to hibernating LiveHub Durable Object)
 *  - GET  /api/trending       (5m edge-cached D1 rising dishes + popular queries)
 *  - POST /api/t              (session-deduped sendBeacon analytics)
 *
 * Gracefully stays hidden and zero-noise when running locally without the Worker.
 */

const DEDUPE_STORAGE_KEY = 'foodmap-live-seen-v1';
const HIDDEN_DISCONNECT_MS = 15_000;
const WS_PING_INTERVAL_MS = 30_000;
const POLL_OPEN_MS = 5_000;
const POLL_IDLE_MS = 15_000;
const TRENDING_REFRESH_MS = 300_000;
const MAX_FEED_ITEMS = 25;

let regionNames = null;
try {
  if (typeof Intl !== 'undefined' && typeof Intl.DisplayNames === 'function') {
    regionNames = new Intl.DisplayNames(['en'], { type: 'region' });
  }
} catch {
  regionNames = null;
}

function escHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function iso2ToFlagEmoji(iso2) {
  const code = String(iso2 || '').trim().toUpperCase();
  if (!/^[A-Z]{2}$/.test(code)) return '';
  return String.fromCodePoint(0x1f1e6 + code.charCodeAt(0) - 65, 0x1f1e6 + code.charCodeAt(1) - 65);
}

function formatRegion(iso2) {
  const code = String(iso2 || '').trim().toUpperCase();
  if (!/^[A-Z]{2}$/.test(code)) return '';
  try {
    return regionNames?.of(code) || code;
  } catch {
    return code;
  }
}

function formatRelativeTime(ts, now = Date.now()) {
  const diffSec = Math.max(0, Math.round((now - (Number(ts) || now)) / 1000));
  if (diffSec < 10) return 'now';
  if (diffSec < 60) return `${diffSec}s`;
  const mins = Math.floor(diffSec / 60);
  if (mins < 60) return `${mins}m`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h`;
  return `${Math.floor(hrs / 24)}d`;
}

export function slugifyDishKey(name, iso2 = '') {
  const base = String(name || '')
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 72);
  if (!base) return '';
  const code = String(iso2 || '').trim().toLowerCase();
  return /^[a-z]{2}$/.test(code) ? `${code}:${base}` : base;
}

function titleCaseChip(q) {
  return String(q || '')
    .trim()
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function loadSessionSeen() {
  try {
    const raw = sessionStorage.getItem(DEDUPE_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return new Set(Array.isArray(parsed) ? parsed.slice(-200) : []);
  } catch {
    return new Set();
  }
}

function saveSessionSeen(set) {
  try {
    const arr = [...set].slice(-200);
    sessionStorage.setItem(DEDUPE_STORAGE_KEY, JSON.stringify(arr));
  } catch {
    // ignore storage quota / private mode errors
  }
}

export function createLiveClient({
  getEngine,
  getDishPlace,
  renderFlagHtml,
  onSelectDish,
  onSelectQuery,
  onTrendingUpdate,
  audio,
}) {
  const els = {
    wrap: document.getElementById('live-menu-wrap'),
    btn: document.getElementById('live-pill-btn'),
    count: document.getElementById('live-count'),
    pop: document.getElementById('live-pop'),
    popCount: document.getElementById('live-pop-count'),
    popMode: document.getElementById('live-pop-mode'),
    popClose: document.getElementById('live-pop-close'),
    tabs: [...document.querySelectorAll('[data-live-tab]')],
    body: document.getElementById('live-pop-body'),
  };

  const state = {
    available: false,
    mode: 'off', // 'off' | 'ws' | 'poll'
    open: false,
    activeTab: 'live', // 'live' | 'trending'
    online: 0,
    feed: [],
    trendingDishes: [],
    popularQueries: [],
    trendingRoutes: [],
    ws: null,
    wsFailures: 0,
    reconnectTimer: 0,
    pingTimer: 0,
    pollTimer: 0,
    hiddenTimer: 0,
    relTimeTimer: 0,
    trendingTimer: 0,
    seen: loadSessionSeen(),
  };

  function markSeenOnce(dedupeKey) {
    if (!dedupeKey) return false;
    if (state.seen.has(dedupeKey)) return false;
    state.seen.add(dedupeKey);
    saveSessionSeen(state.seen);
    return true;
  }

  function resolveDishFromCatalog(dishName, iso2 = '', dishKey = '') {
    const engine = getEngine?.();
    if (!engine || !dishName) return null;
    const candidates = engine.searchDishes(dishName, { limit: 12 }) || [];
    if (!candidates.length) return null;

    const targetIso = String(iso2 || '').trim().toUpperCase();
    const targetName = dishName.trim().toLowerCase();

    for (const d of candidates) {
      const place = getDishPlace?.(d) || {};
      const key = slugifyDishKey(d.name, place.iso2);
      if (dishKey && key === dishKey) return d;
    }
    for (const d of candidates) {
      const place = getDishPlace?.(d) || {};
      if (d.name.trim().toLowerCase() === targetName && (!targetIso || place.iso2?.toUpperCase() === targetIso)) {
        return d;
      }
    }
    if (targetIso) {
      const sameCountry = candidates.find((d) => (getDishPlace?.(d)?.iso2 || '').toUpperCase() === targetIso);
      if (sameCountry) return sameCountry;
    }
    return candidates[0];
  }

  function updatePill() {
    if (!els.wrap) return;
    els.wrap.hidden = !state.available;
    if (!state.available) return;
    const displayCount = Math.max(1, Number(state.online) || 1);
    if (els.count) els.count.textContent = String(displayCount);
    if (els.popCount) {
      els.popCount.textContent = `${displayCount} ONLINE`;
    }
    if (els.popMode) {
      els.popMode.textContent = state.mode === 'ws' ? 'LIVE' : 'SYNC';
      els.popMode.classList.toggle('is-poll', state.mode !== 'ws');
    }
  }

  function renderFlag(iso2) {
    const code = String(iso2 || '').trim().toUpperCase();
    const emoji = iso2ToFlagEmoji(code);
    if (typeof renderFlagHtml === 'function') {
      return renderFlagHtml(emoji, code, 'sm');
    }
    return emoji;
  }

  function renderLiveRow(ev, idx, now) {
    const flag = renderFlag(ev.iso2);
    const viewer = formatRegion(ev.viewerIso);
    let sub = '';
    if (ev.kind === 'translate' && ev.fromIso && ev.toIso) {
      const route = `${ev.fromIso} → ${ev.toIso}`;
      sub = viewer ? `${viewer} · ${route}` : `Translated ${route}`;
    } else if (ev.kind === 'save') {
      sub = viewer ? `Saved in ${viewer}` : 'Saved';
      if (ev.country) sub += ` · ${ev.country}`;
    } else {
      sub = viewer ? `Explorer in ${viewer}` : 'Exploring now';
      if (ev.country) sub += ` · ${ev.country}`;
    }

    return `
      <button class="live-row" type="button" data-live-feed-idx="${idx}">
        <span class="live-row-flag" aria-hidden="true">${flag}</span>
        <span class="live-row-main">
          <span class="live-row-title">${escHtml(ev.dishName)}</span>
          <span class="live-row-sub">${escHtml(sub)}</span>
        </span>
        <span class="live-row-time mono">${escHtml(formatRelativeTime(ev.ts, now))}</span>
      </button>`;
  }

  function renderTrendingRow(item, idx) {
    const flag = renderFlag(item.iso2);
    const place = item.country && item.kitchen && item.country !== item.kitchen
      ? `${item.country} · ${item.kitchen}`
      : (item.country || item.kitchen || 'World');
    const score = (Number(item.selects) || 0) + (Number(item.saves) || 0);
    return `
      <button class="live-row" type="button" data-live-trend-idx="${idx}">
        <span class="live-row-rank mono">${idx + 1}</span>
        <span class="live-row-flag" aria-hidden="true">${flag}</span>
        <span class="live-row-main">
          <span class="live-row-title">${escHtml(item.dishName)}</span>
          <span class="live-row-sub">${escHtml(place)}</span>
        </span>
        ${score > 0 ? `<span class="live-row-metric mono">${score.toLocaleString()}</span>` : ''}
      </button>`;
  }

  function renderPopover() {
    if (!els.body || !state.open) return;
    updatePill();

    for (const tabBtn of els.tabs) {
      const active = tabBtn.dataset.liveTab === state.activeTab;
      tabBtn.classList.toggle('is-active', active);
      tabBtn.setAttribute('aria-selected', String(active));
    }

    const now = Date.now();
    if (state.activeTab === 'live') {
      if (!state.feed.length) {
        els.body.innerHTML = `<div class="live-empty">Quiet right now — pick any dish on the globe to start the live pulse.</div>`;
        return;
      }
      els.body.innerHTML = state.feed.slice(0, 18).map((ev, i) => renderLiveRow(ev, i, now)).join('');
      return;
    }

    // Trending tab
    const chipsHtml = state.popularQueries.length
      ? `
        <div class="live-sec-head">POPULAR SEARCHES</div>
        <div class="live-chips">
          ${state.popularQueries
            .slice(0, 8)
            .map(
              (q) =>
                `<button class="live-chip" type="button" data-live-query="${escHtml(titleCaseChip(q.query))}">${escHtml(titleCaseChip(q.query))}</button>`,
            )
            .join('')}
        </div>`
      : '';

    const dishesHtml = state.trendingDishes.length
      ? `
        <div class="live-sec-head">TRENDING DISHES</div>
        ${state.trendingDishes.slice(0, 12).map((item, i) => renderTrendingRow(item, i)).join('')}`
      : '';

    if (!chipsHtml && !dishesHtml) {
      els.body.innerHTML = `<div class="live-empty">Trending dishes will appear here as people explore foodmap.lol.</div>`;
      return;
    }

    els.body.innerHTML = chipsHtml + dishesHtml;
  }

  function setOpen(next) {
    if (!els.pop || !els.btn) return;
    const isOpen = Boolean(next);
    if (state.open === isOpen) return;
    state.open = isOpen;
    els.pop.hidden = !isOpen;
    els.btn.setAttribute('aria-expanded', String(isOpen));
    els.btn.classList.toggle('is-open', isOpen);

    if (isOpen) {
      renderPopover();
      // Refresh relative timestamps every 10s while popover is open
      clearInterval(state.relTimeTimer);
      state.relTimeTimer = setInterval(() => {
        if (state.open && state.activeTab === 'live') renderPopover();
      }, 10_000);
      // If in poll mode, speed up polling while open
      if (state.mode === 'poll') scheduleNextPoll(POLL_OPEN_MS);
    } else {
      clearInterval(state.relTimeTimer);
      state.relTimeTimer = 0;
      if (state.mode === 'poll') scheduleNextPoll(POLL_IDLE_MS);
    }
  }

  function mergeFeedEvents(newEvents) {
    if (!Array.isArray(newEvents) || !newEvents.length) return;
    // Newest first
    const ordered = [...newEvents].sort((a, b) => (b.ts || 0) - (a.ts || 0));
    state.feed = [...ordered, ...state.feed].slice(0, MAX_FEED_ITEMS);
  }

  function applySnapshotData(data) {
    if (!data || typeof data !== 'object') return;
    if (typeof data.online === 'number') state.online = data.online;
    if (Array.isArray(data.feed)) state.feed = data.feed.slice(0, MAX_FEED_ITEMS);
    updatePill();
    if (state.open && state.activeTab === 'live') renderPopover();
  }

  async function fetchSnapshot() {
    const res = await fetch('/api/live/snapshot', { cache: 'no-store' });
    if (!res.ok) return null;
    const ct = res.headers.get('content-type') || '';
    if (!ct.includes('application/json')) return null;
    const data = await res.json();
    if (typeof data?.online !== 'number') return null;
    return data;
  }

  async function fetchTrending() {
    try {
      const res = await fetch('/api/trending');
      if (!res.ok) return;
      const ct = res.headers.get('content-type') || '';
      if (!ct.includes('application/json')) return;
      const data = await res.json();
      if (Array.isArray(data?.trendingDishes)) state.trendingDishes = data.trendingDishes;
      if (Array.isArray(data?.popularQueries)) state.popularQueries = data.popularQueries;
      if (Array.isArray(data?.trendingRoutes)) state.trendingRoutes = data.trendingRoutes;
      onTrendingUpdate?.({
        trendingDishes: state.trendingDishes,
        popularQueries: state.popularQueries,
        popularChips: getPopularChips(),
      });
      if (state.open && state.activeTab === 'trending') renderPopover();
    } catch {
      // ignore offline/local errors
    }
  }

  function clearWsTimers() {
    clearTimeout(state.reconnectTimer);
    state.reconnectTimer = 0;
    clearInterval(state.pingTimer);
    state.pingTimer = 0;
  }

  function closeWs() {
    clearWsTimers();
    if (state.ws) {
      const sock = state.ws;
      state.ws = null;
      sock.onopen = null;
      sock.onmessage = null;
      sock.onerror = null;
      sock.onclose = null;
      try {
        sock.close(1000, 'client pause');
      } catch {
        // ignore
      }
    }
  }

  function scheduleNextPoll(delayMs = state.open ? POLL_OPEN_MS : POLL_IDLE_MS) {
    clearTimeout(state.pollTimer);
    state.pollTimer = 0;
    if (document.hidden || state.mode !== 'poll') return;
    state.pollTimer = setTimeout(async () => {
      state.pollTimer = 0;
      if (document.hidden || state.mode !== 'poll') return;
      try {
        const data = await fetchSnapshot();
        if (data) applySnapshotData(data);
      } catch {
        // ignore transient network errors
      }
      scheduleNextPoll();
    }, delayMs);
  }

  function switchToPollMode() {
    closeWs();
    state.mode = 'poll';
    updatePill();
    scheduleNextPoll(state.open ? POLL_OPEN_MS : POLL_IDLE_MS);
  }

  function connectWs() {
    if (!state.available || document.hidden) return;
    if (state.ws && (state.ws.readyState === WebSocket.OPEN || state.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }

    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${proto}//${location.host}/api/live`;
    let sock;
    try {
      sock = new WebSocket(wsUrl);
    } catch {
      switchToPollMode();
      return;
    }

    state.ws = sock;
    let opened = false;

    sock.onopen = () => {
      opened = true;
      state.wsFailures = 0;
      state.mode = 'ws';
      clearTimeout(state.pollTimer);
      state.pollTimer = 0;
      updatePill();

      clearInterval(state.pingTimer);
      state.pingTimer = setInterval(() => {
        if (state.ws && state.ws.readyState === WebSocket.OPEN) {
          try {
            state.ws.send('ping');
          } catch {
            // ignore
          }
        }
      }, WS_PING_INTERVAL_MS);
    };

    sock.onmessage = (e) => {
      if (e.data === 'pong') return;
      let msg;
      try {
        msg = JSON.parse(e.data);
      } catch {
        return;
      }
      if (msg.type === 'init') {
        if (typeof msg.online === 'number') state.online = msg.online;
        if (Array.isArray(msg.feed)) state.feed = msg.feed.slice(0, MAX_FEED_ITEMS);
        updatePill();
        if (state.open && state.activeTab === 'live') renderPopover();
      } else if (msg.type === 'tick') {
        if (typeof msg.online === 'number') state.online = msg.online;
        if (Array.isArray(msg.events) && msg.events.length) {
          mergeFeedEvents(msg.events);
        }
        updatePill();
        if (state.open && state.activeTab === 'live') renderPopover();
      }
    };

    sock.onerror = () => {
      // handled in onclose
    };

    sock.onclose = () => {
      clearWsTimers();
      if (state.ws === sock) state.ws = null;
      if (document.hidden) return;

      state.wsFailures += 1;
      // After 2 failed upgrades (e.g., 503 capacity cap or proxy blocking WS), smoothly switch to 5s edge snapshot polling
      if (!opened || state.wsFailures >= 3) {
        switchToPollMode();
        return;
      }

      const backoff = Math.min(16_000, 2000 * (2 ** (state.wsFailures - 1)));
      state.reconnectTimer = setTimeout(() => {
        state.reconnectTimer = 0;
        connectWs();
      }, backoff);
    };
  }

  function sendTelemetry(payload) {
    if (!state.available || !payload) return;
    const json = JSON.stringify(payload);
    try {
      if (typeof navigator.sendBeacon === 'function') {
        const blob = new Blob([json], { type: 'text/plain;charset=UTF-8' });
        if (navigator.sendBeacon('/api/t', blob)) return;
      }
      fetch('/api/t', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: json,
        keepalive: true,
      }).catch(() => {});
    } catch {
      // never interrupt UX
    }
  }

  function trackDishSelect(dish, query = '') {
    if (!state.available || !dish) return;
    const place = getDishPlace?.(dish) || {};
    const dishKey = slugifyDishKey(dish.name, place.iso2);
    if (!dishKey) return;
    const cleanQ = String(query || '').trim().toLowerCase().slice(0, 48);
    if (!markSeenOnce(`sel:${dishKey}:${cleanQ}`)) return;
    sendTelemetry({
      kind: 'select',
      dishKey,
      dishName: dish.name,
      country: place.countryName || dish.countryName || '',
      kitchen: dish.kitchenName || place.regionName || '',
      iso2: place.iso2 || '',
      query: cleanQ,
    });
  }

  function trackDishSave(dish) {
    if (!state.available || !dish) return;
    const place = getDishPlace?.(dish) || {};
    const dishKey = slugifyDishKey(dish.name, place.iso2);
    if (!dishKey || !markSeenOnce(`save:${dishKey}`)) return;
    sendTelemetry({
      kind: 'save',
      dishKey,
      dishName: dish.name,
      country: place.countryName || dish.countryName || '',
      kitchen: dish.kitchenName || place.regionName || '',
      iso2: place.iso2 || '',
    });
  }

  function trackTranslate(fromDish, toDish) {
    if (!state.available || !fromDish || !toDish) return;
    const fromPlace = getDishPlace?.(fromDish) || {};
    const toPlace = getDishPlace?.(toDish) || {};
    const fromIso = String(fromPlace.iso2 || '').trim().toUpperCase();
    const toIso = String(toPlace.iso2 || '').trim().toUpperCase();
    if (!fromIso || !toIso || fromIso === toIso) return;
    const dishKey = slugifyDishKey(toDish.name, toIso);
    if (!markSeenOnce(`tr:${fromIso}>${toIso}:${dishKey}`)) return;
    sendTelemetry({
      kind: 'translate',
      fromIso,
      toIso,
      dishKey,
      dishName: toDish.name,
      country: toPlace.countryName || toDish.countryName || '',
      kitchen: toDish.kitchenName || toPlace.regionName || '',
      iso2: toIso,
    });
  }

  function trackSearchMiss(query) {
    if (!state.available) return;
    const cleanQ = String(query || '').trim().toLowerCase().slice(0, 48);
    if (cleanQ.length < 2) return;
    if (!markSeenOnce(`miss:${cleanQ}`)) return;
    sendTelemetry({ kind: 'miss', query: cleanQ });
  }

  function getPopularChips() {
    if (state.popularQueries.length >= 3) {
      return state.popularQueries.slice(0, 6).map((q) => titleCaseChip(q.query));
    }
    if (state.trendingDishes.length >= 3) {
      return state.trendingDishes.slice(0, 6).map((d) => d.dishName);
    }
    return null;
  }

  function bindDomEvents() {
    if (els.btn) {
      els.btn.addEventListener('click', (e) => {
        e.stopPropagation();
        setOpen(!state.open);
        audio?.tick?.(state.open ? 1.05 : 0.96);
      });
    }

    if (els.popClose) {
      els.popClose.addEventListener('click', () => {
        setOpen(false);
        audio?.tick?.(0.95);
      });
    }

    for (const tabBtn of els.tabs) {
      tabBtn.addEventListener('click', () => {
        state.activeTab = tabBtn.dataset.liveTab === 'trending' ? 'trending' : 'live';
        renderPopover();
        audio?.tick?.(1.03);
      });
    }

    if (els.body) {
      els.body.addEventListener('click', (e) => {
        const queryBtn = e.target.closest('[data-live-query]');
        if (queryBtn) {
          const q = queryBtn.dataset.liveQuery || '';
          setOpen(false);
          if (q) onSelectQuery?.(q);
          return;
        }

        const feedBtn = e.target.closest('[data-live-feed-idx]');
        if (feedBtn) {
          const item = state.feed[Number(feedBtn.dataset.liveFeedIdx)];
          if (!item) return;
          const dish = resolveDishFromCatalog(item.dishName, item.iso2, item.dishKey);
          setOpen(false);
          if (dish) onSelectDish?.(dish, 'LIVE');
          return;
        }

        const trendBtn = e.target.closest('[data-live-trend-idx]');
        if (trendBtn) {
          const item = state.trendingDishes[Number(trendBtn.dataset.liveTrendIdx)];
          if (!item) return;
          const dish = resolveDishFromCatalog(item.dishName, item.iso2, item.dishKey);
          setOpen(false);
          if (dish) onSelectDish?.(dish, 'TRENDING');
        }
      });
    }

    document.addEventListener('click', (e) => {
      if (state.open && els.wrap && !els.wrap.contains(e.target)) {
        setOpen(false);
      }
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && state.open) {
        setOpen(false);
      }
    });

    // Tab visibility gating: pause live connections when tab sits in background >15s
    document.addEventListener('visibilitychange', () => {
      if (!state.available) return;
      if (document.hidden) {
        clearTimeout(state.hiddenTimer);
        state.hiddenTimer = setTimeout(() => {
          state.hiddenTimer = 0;
          if (!document.hidden) return;
          closeWs();
          clearTimeout(state.pollTimer);
          state.pollTimer = 0;
        }, HIDDEN_DISCONNECT_MS);
      } else {
        clearTimeout(state.hiddenTimer);
        state.hiddenTimer = 0;
        if (state.mode === 'poll') {
          fetchSnapshot().then((d) => d && applySnapshotData(d)).catch(() => {});
          scheduleNextPoll();
        } else {
          connectWs();
        }
      }
    });
  }

  async function start() {
    bindDomEvents();
    try {
      const snap = await fetchSnapshot();
      if (!snap) {
        // Running locally without the Cloudflare Worker — stay quietly hidden.
        state.available = false;
        updatePill();
        return;
      }
      state.available = true;
      applySnapshotData(snap);
      connectWs();
      fetchTrending();
      state.trendingTimer = setInterval(() => {
        if (!document.hidden) fetchTrending();
      }, TRENDING_REFRESH_MS);
    } catch {
      state.available = false;
      updatePill();
    }
  }

  return {
    start,
    trackDishSelect,
    trackDishSave,
    trackTranslate,
    trackSearchMiss,
    getPopularChips,
    isOpen: () => state.open,
    close: () => setOpen(false),
  };
}
