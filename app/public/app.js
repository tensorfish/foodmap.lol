import { loadFlavorEngine } from '/model/flavorEngine.js?v=16.2';
import { VectorInstrumentCanvas } from '/canvasInstrument.js?v=11.40';
import { audio } from '/js/audio.js?v=11.33';
import { renderFlagHtml } from '/js/flags.js?v=11.33';
import { createLiveClient } from '/js/live.js?v=16.2';
import { cleanSearchText } from '/js/telemetry.js?v=19';
import { loadDishImages, onDishImagesReady, getDishImage, hydrateDishMedia } from '/js/dishImages.js?v=16.3';

const STORAGE_SAVED = 'foodmap-saved-v2';
const LEGACY_SAVED = 'foodmap-saved-v1';
const STORAGE_SAVED_PLACES = 'foodmap-saved-places-v1';
const STORAGE_THEME = 'foodmap-theme-v1';
const STORAGE_TOUR = 'foodmap-tour-v2';
const STORAGE_FEEDBACK = 'foodmap-feedback-v1';

const COMMIT_THRESHOLD = 0.20;
const CANCEL_THRESHOLD = 0.15;
const GLOBE_CANCEL_PX = 18;
const CRAFT_CANCEL_PX = 24;
const QUICK_SEARCH_CHIPS = ['Ramen', 'Pizza', 'Biryani', 'Tacos', 'Pasta', 'Rendang'];
const DISCOVERY_CHIPS = ['Street food', 'Chocolate', 'Spicy noodles', 'Comfort food', 'Like biryani'];
const SEARCH_PAGE = 18;
const PLACE_PAGE = 60;

const BLOG_CHATTER_RE =
  /[?!]|\b(picky|sneak|company|great for|great-tasting|family|kids|husband|wife|mom|yummy|delicious|best ever|recipe|this dish|this is a|my |i made|i love|i developed|easy |quick and easy|try this|everyone loves|crowd pleaser|leftovers|baked potato|super easy)\b/i;

const SPARK_TEMPLATES = [
  {
    query: 'Butter Chicken',
    plane: 'globe',
    targetCountryId: 'my',
    targetKitchenId: 'my',
    kicker: 'GLOBE · FOOD TRIP',
    title: 'Fly Butter Chicken to Penang',
    sub: 'India → Malaysia · trading ghee & cream for belacan & lemongrass',
  },
  {
    query: 'Cacio e Pepe',
    plane: 'palate',
    dx: 0.45,
    dy: -0.78,
    kicker: 'FLAVOR · SPICE IT UP',
    title: 'Turn up the heat on Cacio e Pepe',
    sub: 'Cranking up chili kick & deep savory swagger',
  },
  {
    query: 'Butter Chicken',
    plane: 'craft',
    craftId: 'charred',
    targetMinutes: 20,
    kicker: 'METHOD · SPEED RUN',
    title: 'Fire-grill Butter Chicken in 20 min',
    sub: '45m Slow Simmer → 20m Charred & Grilled',
  },
  {
    query: 'Chicken Curry',
    plane: 'globe',
    targetCountryId: 'za',
    targetKitchenId: 'za',
    kicker: 'GLOBE · LONG HAUL',
    title: 'Send Chicken Curry to Cape Town',
    sub: 'Global Curry → Cape Malay · warm clove, cinnamon & sweet apricot',
  },
];

// ==========================================================================
// Immutable Transformation State Machine (V9 World Atlas)
// ==========================================================================
const state = {
  engine: null,
  canvas: null,

  plane: 'globe', // 'globe' | 'palate' | 'craft'
  vegOnly: false,

  // V9 Single-Row Globe Progressive Drill-Down State Machine
  globeNavLevel: 'world', // 'world' | 'continent' | 'country'
  globeContinentId: null,
  globeCountryId: null,
  globeBrowseMode: false, // true when user exits selected dish on Globe to freely click cities & countries
  programmaticZoomUntil: 0,

  // Active Hover Preview (Desktop idle pointer over a Globe pin)
  hoverTarget: null, // { type: 'country'|'kitchen', id, label, flag, iso2, dishName, isHoverPreview: true }
  hoverResult: null,
  hoverCache: new Map(),

  history: [],
  historyIndex: -1,
  lastMoveVisible: false,

  // Active live drag state (Globe / Palate / Craft)
  isPulling: false,
  pullDx: 0,
  pullDy: 0,
  inCancelZone: false,
  activeTarget: null, // { type: 'country'|'kitchen', id, label, flag, iso2, dishName }
  activeCraftTarget: null,
  liveResult: null,
  lastLivePrimaryId: null,
  hasInteracted: false,

  featuredDishes: [],
  curatedIdeas: [],
  savedIds: [],
  savedPlaces: loadSavedPlaces(),
  searchTab: 'ideas',
  searchQuery: '',
  searchResults: [],
  searchIdx: 0,
  searchLimit: SEARCH_PAGE,
  searchCourse: '',
  searchSource: 'typed',
  searchCatalog: null,
  discovery: null,
  compareExpanded: false,
  activeSpecDishId: null,
  lastOriginPointerOpenTs: 0,
  tourActive: false,
  tourStep: 0,
  comparedTargets: [],
  activeCompareKey: null,
  compareMinimized: false,
  matchVotes: new Map(),
  trendingChips: null,
  live: null,
};

// ==========================================================================
// DOM References
// ==========================================================================
const els = {
  topHeader: document.querySelector('.top-header'),
  stage: document.getElementById('instrument-stage'),
  canvas: document.getElementById('instrument-canvas'),
  currentDishBtn: document.getElementById('current-dish-btn'),
  currentDishFlag: document.getElementById('current-dish-flag'),
  currentDishName: document.getElementById('current-dish-name'),
  currentDishClear: document.getElementById('current-dish-clear'),
  undoBtn: document.getElementById('undo-btn'),
  redoBtn: document.getElementById('redo-btn'),
  luckyBtn: document.getElementById('lucky-btn'),

  globeRouteBar: document.getElementById('globe-route-bar'),
  globeCompareTray: document.getElementById('globe-compare-tray'),
  globeZoomControls: document.getElementById('globe-zoom-controls'),
  globeZoomIn: document.getElementById('globe-zoom-in'),
  globeZoomOut: document.getElementById('globe-zoom-out'),
  globeZoomReset: document.getElementById('globe-zoom-reset'),
  globeNavBar: document.getElementById('globe-nav-bar'),

  craftTimeControls: document.getElementById('craft-time-controls'),
  craftPanLeft: document.getElementById('craft-pan-left'),
  craftZoomOut: document.getElementById('craft-zoom-out'),
  craftZoomReset: document.getElementById('craft-zoom-reset'),
  craftZoomIn: document.getElementById('craft-zoom-in'),
  craftPanRight: document.getElementById('craft-pan-right'),

  liveHud: document.getElementById('live-hud'),
  originNode: document.getElementById('origin-node'),
  originKicker: document.getElementById('origin-kicker'),
  originTitle: document.getElementById('origin-title'),
  constellationLayer: document.getElementById('constellation-layer'),
  palateDeltaStrip: document.getElementById('palate-delta-strip'),
  draftPrompt: document.getElementById('draft-prompt'),

  tourTrigger: document.getElementById('tour-trigger'),
  tourCard: document.getElementById('tour-card'),
  tourStepLbl: document.getElementById('tour-step-lbl'),
  tourDots: [...document.querySelectorAll('#tour-dots .tour-dot')],
  tourTitle: document.getElementById('tour-title'),
  tourBody: document.getElementById('tour-body'),
  tourSkip: document.getElementById('tour-skip'),
  tourNext: document.getElementById('tour-next'),

  feedbackTrigger: document.getElementById('feedback-trigger'),
  feedbackNudge: document.getElementById('feedback-nudge'),
  feedbackNudgeClose: document.getElementById('feedback-nudge-close'),
  feedbackNudgeDismiss: document.getElementById('feedback-nudge-dismiss'),
  feedbackNudgeOpen: document.getElementById('feedback-nudge-open'),
  feedbackBackdrop: document.getElementById('feedback-backdrop'),
  feedbackForm: document.getElementById('feedback-form'),
  feedbackClose: document.getElementById('feedback-close'),
  feedbackCancel: document.getElementById('feedback-cancel'),
  feedbackKinds: [...document.querySelectorAll('.fb-kind-chip[data-fb-kind]')],
  feedbackMessage: document.getElementById('feedback-message'),
  feedbackWebsite: document.getElementById('feedback-website'),
  feedbackCtxWrap: document.getElementById('feedback-ctx-wrap'),
  feedbackIncludeCtx: document.getElementById('feedback-include-ctx'),
  feedbackCtxText: document.getElementById('feedback-ctx-text'),
  feedbackCharCount: document.getElementById('feedback-char-count'),
  feedbackRateBtns: [...document.querySelectorAll('.fb-rate-btn[data-fb-rate]')],
  feedbackStatus: document.getElementById('feedback-status'),
  feedbackSubmit: document.getElementById('feedback-submit'),

  planeBtns: [...document.querySelectorAll('.plane-btn[data-plane]')],
  vegBtn: document.getElementById('veg-btn'),

  searchTrigger: document.getElementById('search-trigger'),
  searchBackdrop: document.getElementById('search-backdrop'),
  searchTabs: [...document.querySelectorAll('.search-tab')],
  searchTabAll: document.getElementById('search-tab-all'),
  searchInput: document.getElementById('search-input'),
  searchResults: document.getElementById('search-results'),
  searchStatus: document.createElement('div'),
  searchClose: document.getElementById('search-close'),

  specBackdrop: document.getElementById('spec-backdrop'),
  specKicker: document.getElementById('spec-kicker'),
  specScroll: document.getElementById('spec-scroll'),
  specActions: document.getElementById('spec-actions'),
  specClose: document.getElementById('spec-close'),

  savedTrigger: document.getElementById('saved-trigger'),
  savedBadge: document.getElementById('saved-badge'),
  savedBackdrop: document.getElementById('saved-backdrop'),
  savedBody: document.getElementById('saved-body'),
  savedClose: document.getElementById('saved-close'),
  savedClear: document.getElementById('saved-clear'),
  atlasMeta: document.getElementById('atlas-meta'),

  placeBackdrop: document.getElementById('place-backdrop'),
  placeDrawer: document.querySelector('.place-drawer'),
  placeKicker: document.getElementById('place-kicker'),
  placeSaveBtn: document.getElementById('place-save-btn'),
  placeZoomBtn: document.getElementById('place-zoom-btn'),
  placeClose: document.getElementById('place-close'),
  placeModeTabs: document.getElementById('place-mode-tabs'),
  placeTabExplore: document.getElementById('place-tab-explore'),
  placeTabTranslate: document.getElementById('place-tab-translate'),
  placeTabTranslateLbl: document.getElementById('place-tab-translate-lbl'),
  placeSubregions: document.getElementById('place-subregions'),
  placeTranslatePanel: document.getElementById('place-translate-panel'),
  placeFilterRow: document.getElementById('place-filter-row'),
  placeFilterInput: document.getElementById('place-filter-input'),
  placeBody: document.getElementById('place-body'),
  placeMeta: document.getElementById('place-meta'),
  savedDrawer: document.querySelector('#saved-backdrop .saved-drawer'),

  moreMenuWrap: document.getElementById('more-menu-wrap'),
  moreMenuBtn: document.getElementById('more-menu-btn'),
  moreMenuPop: document.getElementById('more-menu-pop'),
  themeToggle: document.getElementById('theme-toggle'),
  themeIconDark: document.getElementById('theme-icon-dark'),
  themeIconLight: document.getElementById('theme-icon-light'),
  themeMenuVal: document.getElementById('theme-menu-val'),
  soundToggle: document.getElementById('sound-toggle'),
  soundIconOn: document.getElementById('sound-icon-on'),
  soundIconOff: document.getElementById('sound-icon-off'),
  soundMenuVal: document.getElementById('sound-menu-val'),

  bootVeil: document.getElementById('boot-veil'),
  bootPct: document.getElementById('boot-pct'),
  bootFill: document.getElementById('boot-fill'),
  bootLabel: document.getElementById('boot-label'),
  bootBytes: document.getElementById('boot-bytes'),
};

// ==========================================================================
// Helpers & V6/V5 World Hierarchy Accessors
// ==========================================================================
function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function fixArticleGrammar(text) {
  return String(text || '').replace(/\bin a ([AEIOUaeiou])/g, 'in an $1');
}

function cleanCulinaryNote(dish) {
  if (!dish) return '';
  const raw = (dish.blurb || '')
    .trim()
    .replace(/\s*[—–]\s*/g, ', ')
    .replace(/\bsimmered curry simmered with\b/gi, 'simmered curry built with')
    .replace(/\bstir-fry stir-fried with\b/gi, 'stir-fry tossed with')
    .replace(/\b(\w+)\s+\1\b/gi, '$1');
  if (raw.length >= 22 && raw.length <= 240 && !BLOG_CHATTER_RE.test(raw)) {
    return raw;
  }
  const skip = new Set(['salt', 'pepper', 'water', 'oil', 'vegetable oil', 'olive oil', 'sugar']);
  const stars = (dish.ingredients || []).filter((i) => !skip.has(i.toLowerCase())).slice(0, 3);
  const fmt = (dish.format || 'dish').toLowerCase();
  const fmtLabel = fmt.includes('&') ? `${dish.kitchenName} favorite` : fmt;
  if (stars.length >= 2) {
    return `A ${dish.kitchenName} ${fmtLabel} starring ${stars.join(', ')}.`;
  }
  return `A classic ${dish.kitchenName} ${fmtLabel}.`;
}

function getDishPlace(dish) {
  if (!dish) return { flag: '', iso2: '', countryName: '', regionName: '', shortLabel: '' };
  const kitchen = state.engine?.getKitchen?.(dish.kitchenId);
  const countryId = dish.countryId || kitchen?.countryId;
  const country = countryId ? state.canvas?.globe?.countryMap?.get(countryId) : null;
  const flag = dish.flag || kitchen?.flag || country?.flag || '';
  const iso2 = dish.iso2 || kitchen?.iso2 || country?.iso2 || '';
  const countryName = dish.countryName || country?.name || '';
  const regionName = dish.shortKitchenName || kitchen?.shortName || dish.kitchenName || '';
  const isWholeCountry = !countryId || dish.kitchenId === countryId;
  const shortLabel =
    !isWholeCountry && countryName && regionName && countryName.toLowerCase() !== regionName.toLowerCase()
      ? `${countryName.toUpperCase()} · ${regionName.toUpperCase()}`
      : (countryName || regionName).toUpperCase();
  return { flag, iso2, countryId: country?.id || countryId || dish.kitchenId, countryName, regionName, shortLabel };
}

function getContinents() {
  return state.canvas?.globe?.continents || [];
}

function getCountries() {
  return state.canvas?.globe?.countries || [];
}

function getCountryById(id) {
  return state.canvas?.globe?.countryMap?.get(id) || null;
}

function getKitchensForCountry(countryId) {
  if (typeof state.engine?.getKitchensForCountry === 'function') {
    return state.engine.getKitchensForCountry(countryId);
  }
  const c = getCountryById(countryId);
  if (!c) return [];
  if (c.childIds?.length) {
    return c.childIds.map((id) => state.engine?.getKitchen?.(id)).filter(Boolean);
  }
  const k = state.engine?.getKitchen?.(countryId);
  return k ? [k] : [];
}

function transformToGlobeTarget(originId, target, { limit = 4 } = {}) {
  if (!state.engine || !target) return null;
  if (target.type === 'country') {
    const c = target.country || getCountryById(target.id);
    // V6 engine supports targetCountryId natively; V5 fallback uses childIds[0] or id
    const supportsCountry = typeof state.engine.getCountries === 'function';
    const opts = {
      plane: 'globe',
      dx: 0.72,
      dy: -0.15,
      vegOnly: state.vegOnly,
      limit,
    };
    if (supportsCountry) {
      opts.targetCountryId = target.id;
    } else {
      opts.targetKitchenId = c?.childIds?.[0] || target.id;
    }
    return state.engine.transformFromOrigin(originId, opts);
  }
  return state.engine.transformFromOrigin(originId, {
    plane: 'globe',
    dx: 0.72,
    dy: -0.15,
    targetKitchenId: target.id,
    vegOnly: state.vegOnly,
    limit,
  });
}

function buildTargetMeta(target, res) {
  const dish = res?.primary?.dish || null;
  const c = target.type === 'country' ? (target.country || getCountryById(target.id)) : (target.country || getCountryById(target.kitchen?.countryId));
  const k = target.type === 'kitchen' ? (target.kitchen || state.engine?.getKitchen?.(target.id)) : res?.targetKitchen || null;
  const flag = c?.flag || k?.flag || dish?.flag || '';
  const iso2 = c?.iso2 || k?.iso2 || dish?.iso2 || '';
  let label = '';
  if (target.type === 'country') {
    label = (c?.shortName || c?.name || k?.shortName || '').toUpperCase();
  } else {
    const kLbl = k?.shortName || k?.name || '';
    const cLbl = c?.shortName || c?.name || '';
    label = cLbl && kLbl && cLbl.toLowerCase() !== kLbl.toLowerCase()
      ? `${cLbl.toUpperCase()} · ${kLbl.toUpperCase()}`
      : (kLbl || cLbl).toUpperCase();
  }
  return {
    type: target.type,
    id: target.id,
    label,
    flag,
    iso2,
    dishName: dish?.name || '',
  };
}

function restoreSavedDishes(variants) {
  try {
    const raw = localStorage.getItem(STORAGE_SAVED);
    const rows = JSON.parse(raw ?? localStorage.getItem(LEGACY_SAVED) ?? '[]');
    if (!Array.isArray(rows)) return;
    const ids = new Set();
    for (const value of rows) {
      const id = raw === null ? value : variants.rowFor(value);
      if (Number.isInteger(id) && variants.idFor(id)) ids.add(id);
    }
    state.savedIds = [...ids];
    if (raw === null && rows.length) {
      localStorage.setItem(STORAGE_SAVED, JSON.stringify(state.savedIds.map(id => variants.idFor(id))));
      localStorage.removeItem(LEGACY_SAVED);
    }
  } catch {
    // Storage can be blocked or contain invalid JSON. Keep in-memory saves usable.
  }
}

function loadSavedPlaces() {
  try {
    const raw = localStorage.getItem(STORAGE_SAVED_PLACES);
    const arr = raw ? JSON.parse(raw) : [];
    return Array.isArray(arr)
      ? arr.filter((x) => x && (x.type === 'country' || x.type === 'kitchen') && typeof x.id === 'string' && x.id)
      : [];
  } catch {
    return [];
  }
}

function persistSaved() {
  try {
    localStorage.setItem(STORAGE_SAVED, JSON.stringify(state.savedIds.map(id => state.engine.variants.idFor(id))));
    localStorage.setItem(STORAGE_SAVED_PLACES, JSON.stringify(state.savedPlaces));
  } catch {}
}

function isPlaceSaved(type, id) {
  return state.savedPlaces.some((p) => p.type === type && p.id === id);
}

function toggleSavePlace(type, id) {
  if (!type || !id) return;
  const idx = state.savedPlaces.findIndex((p) => p.type === type && p.id === id);
  if (idx >= 0) {
    state.savedPlaces.splice(idx, 1);
    audio.tick(0.92);
  } else {
    state.savedPlaces.unshift({ type, id });
    audio.warmChime();
  }
  persistSaved();
  syncSavedBadge();
  if (!els.savedBackdrop.hidden) renderSavedDrawer();
  if (!els.placeBackdrop.hidden) renderPlaceDrawer();
}

function dismissPrompt() {
  if (!state.hasInteracted) {
    state.hasInteracted = true;
    els.draftPrompt.classList.add('is-gone');
  }
}

function getCurrentState() {
  return state.history[state.historyIndex] || null;
}

function getCurrentDish() {
  return getCurrentState()?.dish || null;
}

function getTopSafeY() {
  const headerBottom = els.topHeader ? els.topHeader.getBoundingClientRect().bottom : 50;
  if (state.plane === 'globe' && els.globeRouteBar && !els.globeRouteBar.hidden) {
    const barRect = els.globeRouteBar.getBoundingClientRect();
    return Math.round(Math.max(headerBottom, barRect.bottom) + 8);
  }
  if (els.liveHud.hidden) return Math.round(headerBottom + 10);
  const hudRect = els.liveHud.getBoundingClientRect();
  return Math.round(Math.max(headerBottom, hudRect.bottom) + 10);
}

function syncTopSafeZone() {
  if (!state.canvas || state.isPulling) return;
  requestAnimationFrame(() => {
    if (!state.isPulling) {
      state.canvas.setTopSafeY(getTopSafeY());
    }
  });
}

function formatTimeShort(mins) {
  const m = Math.max(5, Math.round(mins || 30));
  if (m < 60) return `${m}m`;
  if (m % 60 === 0) return `${m / 60}h`;
  return m === 90 ? '1.5h' : m < 120 ? `${m}m` : `${(m / 60).toFixed(1)}h`;
}

function formatForceLabels(res) {
  const pct = res.intensityPct || 0;
  if (res.plane === 'globe') {
    const toPlace = res.targetCountry?.name || res.targetKitchen?.name || res.sectorLabel || '';
    return {
      hudForce: `${res.origin?.kitchenName || ''} → ${toPlace}`,
      viaShort: `${res.origin?.kitchenName || ''} → ${toPlace}`,
    };
  }
  if (res.plane === 'palate') {
    const sec = (res.sectorLabel || '').toUpperCase();
    return {
      hudForce: `+${pct}% ${sec}`,
      viaShort: `Flavor Shift (+${pct}% ${res.sectorLabel})`,
    };
  }
  if (res.methodShiftLabel || res.targetPoint) {
    const oMin = formatTimeShort(res.originPoint?.cookMinutes || res.origin?.cookMinutes || 35);
    const tMin = formatTimeShort(res.primary?.dish?.cookMinutes || res.targetPoint?.targetMinutes || 30);
    return {
      hudForce: `${oMin} → ${tMin}`,
      viaShort: `Method Shift (${oMin} → ${tMin})`,
    };
  }
  return { hudForce: res.sectorLabel || 'Shift', viaShort: res.sectorLabel || 'Shift' };
}

function buildDeltaChipsHtml(res, plane = state.plane) {
  if (!res || plane === 'globe') return '';
  const chips = [];
  const mobile = window.innerWidth < 768;
  const targetDish = res.primary?.dish || null;
  const ctxTags = Array.isArray(targetDish?.contextTags) ? targetDish.contextTags.slice(0, mobile ? 1 : 2) : [];

  if (plane === 'craft' && res.targetPoint) {
    const oRaw = Math.round(res.originPoint?.cookMinutes || res.origin?.cookMinutes || 35);
    const tRaw = Math.round(targetDish?.cookMinutes || res.targetPoint.targetMinutes || 30);
    const diff = tRaw - oRaw;
    chips.push(
      `<span class="prop-delta-chip is-time">${formatTimeShort(oRaw).toUpperCase()} → ${formatTimeShort(tRaw).toUpperCase()}${diff !== 0 ? ` (${diff > 0 ? '+' : '−'}${formatTimeShort(Math.abs(diff)).toUpperCase()})` : ''}</span>`
    );
    for (const t of (res.addedTechniques || []).slice(0, mobile ? 1 : 2)) {
      chips.push(`<span class="prop-delta-chip is-add">+ ${esc(t)}</span>`);
    }
    for (const t of (res.removedTechniques || []).slice(0, mobile ? 0 : 1)) {
      chips.push(`<span class="prop-delta-chip is-out">− ${esc(t)}</span>`);
    }
  } else if (plane === 'palate') {
    for (const p of (res.addedProperties || []).slice(0, mobile ? 2 : 2)) {
      chips.push(`<span class="prop-delta-chip is-up">${esc(p)}</span>`);
    }
    for (const p of (res.reducedProperties || []).slice(0, mobile ? 0 : 1)) {
      chips.push(`<span class="prop-delta-chip is-down">${esc(p)}</span>`);
    }
  }

  for (const tag of ctxTags) {
    const isNat = tag === 'National Dish';
    chips.push(`<span class="gcmp-ctx-chip is-hud${isNat ? ' is-national' : ''}">${esc(tag)}</span>`);
  }
  return chips.length ? `<div class="hud-deltas">${chips.slice(0, mobile ? 3 : 5).join('')}</div>` : '';
}

// ==========================================================================
// Theme, Sound & Zoom Sync
// ==========================================================================
function applyTheme(theme) {
  const next = theme === 'light' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  els.themeIconDark.toggleAttribute('hidden', next === 'light');
  els.themeIconLight.toggleAttribute('hidden', next === 'dark');
  if (els.themeMenuVal) els.themeMenuVal.textContent = next === 'light' ? 'Light' : 'Dark';
  state.canvas?.setTheme(next);
  try { localStorage.setItem(STORAGE_THEME, next); } catch {}
}

function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem(STORAGE_THEME); } catch {}
  applyTheme(saved || 'dark');
}

function syncSoundUI() {
  els.soundIconOn.toggleAttribute('hidden', !audio.enabled);
  els.soundIconOff.toggleAttribute('hidden', audio.enabled);
  els.soundToggle.classList.toggle('is-muted', !audio.enabled);
  if (els.soundMenuVal) els.soundMenuVal.textContent = audio.enabled ? 'On' : 'Off';
}

function setMoreMenuOpen(open) {
  if (!els.moreMenuPop || !els.moreMenuBtn) return;
  const next = Boolean(open);
  if (next) state.live?.close?.();
  els.moreMenuPop.hidden = !next;
  els.moreMenuBtn.setAttribute('aria-expanded', String(next));
  els.moreMenuBtn.classList.toggle('is-open', next);
}

let _zoomSyncTimer = null;

function syncZoomReadout({ userGesture = false } = {}) {
  if (!els.globeZoomReset || !state.canvas?.globe) return;
  const z = state.canvas.globe.targetZoom || 1;
  const isZoomed = Math.abs(z - 1) > 0.04;
  els.globeZoomReset.textContent = isZoomed
    ? `${z >= 10 ? Math.round(z) : z < 0.5 ? z.toFixed(2) : z.toFixed(1)}×`
    : '1×';
  els.globeZoomReset.classList.toggle('is-zoomed', isZoomed);

  if (!userGesture || performance.now() < state.programmaticZoomUntil) return;

  // Bidirectional zoom-out auto-step-up (immediate!)
  if (z < 1.12 && state.globeNavLevel !== 'world') {
    state.globeNavLevel = 'world';
    state.globeContinentId = null;
    state.globeCountryId = null;
    state.canvas.globe.activeContinentId = null;
    state.canvas.globe.activeCountryId = null;
    renderGlobeNavBar();
  } else if (z < 1.40 && state.globeNavLevel === 'country') {
    state.globeNavLevel = state.globeContinentId ? 'continent' : 'world';
    state.globeCountryId = null;
    state.canvas.globe.activeCountryId = null;
    renderGlobeNavBar();
  }

  // Debounced zoom-in auto-drill when centered over a multi-region country (>= 1.75x)
  clearTimeout(_zoomSyncTimer);
  if (z >= 1.75) {
    _zoomSyncTimer = setTimeout(() => {
      if (state.plane !== 'globe' || state.isPulling || performance.now() < state.programmaticZoomUntil) return;
      const g = state.canvas?.globe;
      if (!g || g.targetZoom < 1.75) return;
      const centered = g.getCenteredMultiRegionCountry(18);
      if (state.discovery && !state.discovery.counts.has(centered?.id)) return;
      if (centered && (state.globeNavLevel !== 'country' || state.globeCountryId !== centered.id)) {
        state.globeNavLevel = 'country';
        state.globeContinentId = centered.continent || state.globeContinentId;
        state.globeCountryId = centered.id;
        g.activeContinentId = state.globeContinentId;
        g.activeCountryId = centered.id;
        renderGlobeNavBar();
      }
    }, 280);
  }
}

function setGlobeBrowseMode(on, { silent = false } = {}) {
  const next = Boolean(on);
  state.globeBrowseMode = next;
  state.canvas?.setGlobeOriginHidden(next || !getCurrentDish());
  clearHoverPreview();
  if (next) {
    state.canvas?.clearPull();
  }
  syncGlobeComparisons();
  if (state.plane === 'globe') {
    renderGlobeRouteBar();
    renderGlobeNavBar();
    renderGlobeCompareTray();
    els.draftPrompt.textContent = next
      ? 'Tap any country or city to browse · Drag to spin'
      : window.innerWidth < 768
        ? 'Tap countries to compare similar dishes · Drag to spin'
        : 'Click countries to compare similar dishes · Drag to spin';
  }
  if (!els.placeBackdrop.hidden) renderPlaceDrawer();
  if (!silent) audio.tick(next ? 0.94 : 1.06);
}

// ==========================================================================
// GLOBE: Multi-Country Similar Dishes Comparison Engine & Tray (V11.15)
// ==========================================================================
const MAX_COMPARED_COUNTRIES = 8;

function syncGlobeComparisons() {
  if (!state.canvas) return;
  if (state.globeBrowseMode) {
    state.canvas.setComparedTargets([]);
    return;
  }
  const activeKey =
    state.activeCompareKey && state.comparedTargets.some((c) => c.key === state.activeCompareKey)
      ? state.activeCompareKey
      : state.comparedTargets[0]?.key || null;
  state.activeCompareKey = activeKey;
  const items = state.comparedTargets.map((entry) => ({
    key: entry.key,
    type: entry.type,
    id: entry.id,
    label: entry.label,
    flag: entry.flag,
    iso2: entry.iso2,
    dishName: entry.dish?.name || '',
    isActive: entry.key === activeKey,
  }));
  state.canvas.setComparedTargets(items);
  syncShareUrl();
}

const COMPARE_PAGE_SIZE = 5;
const COMPARE_MAX_RESULTS = 25;

function buildRankedFromRoute(origin, res, maxItems) {
  const primaryItem = res?.primary?.dish ? res.primary : null;
  const dish = primaryItem?.dish || null;
  if (!dish) return [];
  const relation = res.relation || primaryItem.relation || state.engine.getDishRelation?.(origin.id, dish.id) || null;
  const seenIds = new Set([dish.id]);
  const ranked = [{ dish, relation }];
  for (const a of (res.alternates || res.alternatives || [])) {
    const aDish = a?.dish || a;
    if (!aDish || seenIds.has(aDish.id)) continue;
    seenIds.add(aDish.id);
    const aRel = a?.relation || state.engine.getDishRelation?.(origin.id, aDish.id) || null;
    ranked.push({ dish: aDish, relation: aRel });
    if (ranked.length >= maxItems) break;
  }
  return ranked;
}

function evaluateCompareEntry(origin, target, { limit = COMPARE_PAGE_SIZE } = {}) {
  if (!origin || !target || !state.engine) return null;
  const want = Math.min(COMPARE_MAX_RESULTS, Math.max(COMPARE_PAGE_SIZE, limit));
  const res = transformToGlobeTarget(origin.id, target, { limit: want });
  const ranked = buildRankedFromRoute(origin, res, want);
  if (!ranked.length) return null;
  const dish = ranked[0].dish;
  const relation = ranked[0].relation;
  const meta = buildTargetMeta(target, res);
  const alts = ranked.slice(1).map((r) => r.dish);
  const country = target.type === 'country'
    ? (target.country || getCountryById(target.id))
    : (target.country || getCountryById(target.kitchen?.countryId || dish.countryId));
  const kitchen = target.type === 'kitchen'
    ? (target.kitchen || state.engine.getKitchen(target.id))
    : state.engine.getKitchen(dish.kitchenId);
  const countryTotal = Math.max(ranked.length, Number(country?.dishCount || kitchen?.dishCount || ranked.length));
  const maxAllowed = Math.min(COMPARE_MAX_RESULTS, countryTotal);
  return {
    key: `${target.type}:${target.id}`,
    type: target.type,
    id: target.id,
    country,
    kitchen,
    label: meta.label,
    flag: meta.flag,
    iso2: meta.iso2,
    dish,
    alts,
    ranked,
    selectedIndex: 0,
    page: 0,
    hasMore: ranked.length >= want && ranked.length < maxAllowed,
    maxAllowed,
    relation,
  };
}

function isSameScopeAsOrigin(origin, target) {
  if (!origin || !target) return false;
  const oPlace = getDishPlace(origin);
  if (target.type === 'kitchen') return origin.kitchenId === target.id;
  return oPlace.countryId === target.id;
}

function toggleCompareTarget(target, { forceAdd = false } = {}) {
  const origin = getCurrentDish();
  if (!origin || !target || !state.engine) return;

  if (isSameScopeAsOrigin(origin, target)) {
    openPlaceDrawer(target, { mode: 'explore' });
    return;
  }

  const key = `${target.type}:${target.id}`;
  const existingIdx = state.comparedTargets.findIndex((c) => c.key === key);
  if (existingIdx >= 0) {
    if (forceAdd) {
      state.activeCompareKey = key;
      syncGlobeComparisons();
      renderGlobeCompareTray();
      renderGlobeRouteBar();
      renderGlobeNavBar();
      audio.tick(1.06);
      return;
    }
    state.comparedTargets.splice(existingIdx, 1);
    if (state.activeCompareKey === key) {
      state.activeCompareKey = state.comparedTargets[0]?.key || null;
    }
    if (state.comparedTargets.length === 0) {
      state.compareMinimized = false;
    }
    syncGlobeComparisons();
    renderGlobeCompareTray();
    renderGlobeRouteBar();
    renderGlobeNavBar();
    audio.tick(0.92);
    return;
  }

  const entry = evaluateCompareEntry(origin, target);
  if (!entry) {
    openPlaceDrawer(target, { mode: 'explore' });
    return;
  }

  clearHoverPreview();
  if (state.tourActive && state.tourStep === 0) {
    closeTour({ markDone: true, returnToGlobe: false });
  }
  state.comparedTargets.unshift(entry);
  state.live?.trackMatch({ origin, dish: entry.dish, plane: 'globe', action: 'compare' });
  if (state.comparedTargets.length > MAX_COMPARED_COUNTRIES) {
    state.comparedTargets.length = MAX_COMPARED_COUNTRIES;
  }
  state.activeCompareKey = entry.key;
  dismissPrompt();
  syncGlobeComparisons();
  renderGlobeCompareTray();
  renderGlobeRouteBar();
  renderGlobeNavBar();
  audio.tick(1.10);
  noteFeedbackEngagement('explore');
}

function focusComparedTarget(key) {
  const entry = state.comparedTargets.find((c) => c.key === key);
  if (!entry) return;
  state.activeCompareKey = entry.key;
  clearHoverPreview();
  if (entry.type === 'kitchen' && entry.kitchen) {
    state.canvas?.globe?.centerOnKitchen(entry.kitchen);
  } else if (entry.country) {
    state.canvas?.globe?.centerOnPoint(entry.country.lat, entry.country.lon);
  }
  syncGlobeComparisons();
  renderGlobeCompareTray();
  renderGlobeNavBar();
  audio.tick(1.06);
  const activeCard = els.globeCompareTray?.querySelector('.gcmp-card.is-active');
  activeCard?.scrollIntoView?.({ behavior: 'smooth', inline: 'nearest', block: 'nearest' });
}

function removeComparedTarget(key) {
  const idx = state.comparedTargets.findIndex((c) => c.key === key);
  if (idx < 0) return;
  state.comparedTargets.splice(idx, 1);
  if (state.activeCompareKey === key) {
    state.activeCompareKey = state.comparedTargets[0]?.key || null;
  }
  if (state.comparedTargets.length === 0) {
    state.compareMinimized = false;
  }
  syncGlobeComparisons();
  renderGlobeCompareTray();
  renderGlobeRouteBar();
  renderGlobeNavBar();
  audio.tick(0.92);
}

function clearComparedTargets({ silent = false } = {}) {
  if (state.comparedTargets.length === 0) return;
  state.comparedTargets = [];
  state.activeCompareKey = null;
  state.compareMinimized = false;
  syncGlobeComparisons();
  renderGlobeCompareTray();
  renderGlobeRouteBar();
  renderGlobeNavBar();
  if (!silent) audio.tick(0.90);
}

function refreshComparedTargets() {
  const origin = getCurrentDish();
  if (!origin || !state.engine || state.comparedTargets.length === 0) {
    state.activeCompareKey = null;
    syncGlobeComparisons();
    renderGlobeCompareTray();
    return;
  }
  const next = [];
  for (const prev of state.comparedTargets) {
    const target = { type: prev.type, id: prev.id, country: prev.country, kitchen: prev.kitchen };
    if (isSameScopeAsOrigin(origin, target)) continue;
    const updated = evaluateCompareEntry(origin, target);
    if (updated) next.push(updated);
  }
  state.comparedTargets = next;
  if (!next.some((c) => c.key === state.activeCompareKey)) {
    state.activeCompareKey = next[0]?.key || null;
  }
  if (next.length === 0) {
    state.compareMinimized = false;
  }
  syncGlobeComparisons();
  renderGlobeCompareTray();
}

function getDishPhoto(dish) {
  if (!dish || !state.engine?.variants) return null;
  const vid = state.engine.variants.idFor(dish.id);
  return vid ? getDishImage(vid) : null;
}

function renderDishPhotoFigureHtml(dish, { compact = false, eager = false } = {}) {
  const photo = getDishPhoto(dish);
  if (!photo) return '';
  const isPortrait = photo.width > 0 && photo.height > 0 && photo.width / photo.height < 1.15;
  const classes = ['dish-photo-plate'];
  if (compact) classes.push('is-compact');
  if (isPortrait) classes.push('is-portrait');
  const licHtml = photo.fileUrl
    ? `<a class="dish-photo-lic" href="${esc(photo.fileUrl)}" target="_blank" rel="noopener noreferrer" title="View photo source &amp; license on Wikimedia Commons">${esc(photo.license)} ↗</a>`
    : `<span class="dish-photo-lic">${esc(photo.license)}</span>`;
  return `
    <figure class="${classes.join(' ')}" data-dish-photo-frame>
      <div class="dish-photo-viewport">
        <img class="dish-photo-img" data-dish-photo src="${esc(photo.src)}" alt="${esc(dish.name)}" width="${photo.width}" height="${photo.height}" loading="${eager ? 'eager' : 'lazy'}"${eager ? ' fetchpriority="high"' : ''} decoding="async" />
      </div>
      <figcaption class="dish-photo-credit">
        <span class="dish-photo-author" title="${esc(photo.author)}">PHOTO · ${esc(photo.author)}</span>
        ${licHtml}
      </figcaption>
    </figure>
  `;
}

function renderCompareThumbHtml(dish, photo) {
  if (!dish || !photo) return '';
  return `<button class="gcmp-thumb-btn" data-dish-photo-frame data-cmp-details="${dish.id}" type="button" title="${esc(`${dish.name} · Photo: ${photo.author} (${photo.license})`)}" aria-label="View photo and details for ${esc(dish.name)}"><img class="gcmp-thumb-img" data-dish-photo src="${esc(photo.src)}" alt="" width="${photo.width}" height="${photo.height}" loading="lazy" decoding="async" /></button>`;
}

function renderContextChipsHtml(dish, { max = 3, extraClass = '' } = {}) {
  const tags = Array.isArray(dish?.contextTags) ? dish.contextTags.slice(0, max) : [];
  if (!tags.length) return '';
  return `<div class="gcmp-ctx-row${extraClass ? ` ${extraClass}` : ''}">${tags
    .map((tag) => {
      const isNat = tag === 'National Dish';
      return `<span class="gcmp-ctx-chip${isNat ? ' is-national' : ''}">${esc(tag)}</span>`;
    })
    .join('')}</div>`;
}

function selectComparedDish(key, idx) {
  const entry = state.comparedTargets.find((c) => c.key === key);
  if (!entry || !Array.isArray(entry.ranked) || !entry.ranked[idx]) return;
  const prevActiveKey = state.activeCompareKey;
  const sameCountry = prevActiveKey === entry.key;
  entry.selectedIndex = idx;
  entry.page = Math.floor(idx / COMPARE_PAGE_SIZE);
  entry.dish = entry.ranked[idx].dish;
  entry.relation = entry.ranked[idx].relation;
  state.activeCompareKey = entry.key;
  if (!sameCountry) {
    if (entry.type === 'kitchen' && entry.kitchen) {
      state.canvas?.globe?.centerOnKitchen(entry.kitchen);
    } else if (entry.country) {
      state.canvas?.globe?.centerOnPoint(entry.country.lat, entry.country.lon);
    }
  }
  syncGlobeComparisons();
  renderGlobeCompareTray({ preserveScroll: false });
  audio.tick(1.08);
}

function paginateComparedCountry(key, delta) {
  const origin = getCurrentDish();
  const entry = state.comparedTargets.find((c) => c.key === key);
  if (!origin || !entry || !state.engine) return;
  const curPage = entry.page || 0;
  const nextPage = Math.max(0, curPage + delta);
  if (nextPage === curPage) return;

  const needCount = Math.min(entry.maxAllowed || COMPARE_MAX_RESULTS, (nextPage + 1) * COMPARE_PAGE_SIZE);
  if (needCount > entry.ranked.length && entry.hasMore) {
    const target = { type: entry.type, id: entry.id, country: entry.country, kitchen: entry.kitchen };
    const res = transformToGlobeTarget(origin.id, target, { limit: needCount });
    const nextRanked = buildRankedFromRoute(origin, res, needCount);
    if (nextRanked.length > entry.ranked.length) {
      entry.ranked = nextRanked;
      entry.alts = nextRanked.slice(1).map((r) => r.dish);
      entry.hasMore = nextRanked.length >= needCount && nextRanked.length < (entry.maxAllowed || COMPARE_MAX_RESULTS);
    } else {
      entry.hasMore = false;
    }
  }

  const maxPage = Math.max(0, Math.ceil(entry.ranked.length / COMPARE_PAGE_SIZE) - 1);
  const clampedPage = Math.min(nextPage, maxPage);
  if (clampedPage === curPage) {
    renderGlobeCompareTray({ preserveScroll: true });
    return;
  }
  entry.page = clampedPage;
  renderGlobeCompareTray({ preserveScroll: true });
  audio.tick(delta > 0 ? 1.06 : 0.96);
}

function renderGlobeCompareTray({ preserveScroll = false } = {}) {
  const tray = els.globeCompareTray;
  if (!tray) return;
  const origin = getCurrentDish();
  const visible = Boolean(
    state.plane === 'globe' &&
      !state.globeBrowseMode &&
      origin &&
      state.comparedTargets.length > 0
  );
  tray.hidden = !visible;
  document.body.classList.toggle('has-globe-compare', visible);
  document.body.classList.toggle('has-globe-compare-min', visible && state.compareMinimized);
  if (!visible) {
    tray.classList.remove('is-minimized');
    return;
  }

  const prevTabsLeft = tray.querySelector('.gcmp-tabs')?.scrollLeft || 0;
  const prevListTop = tray.querySelector('.gcmp-list')?.scrollTop || 0;

  const isMin = Boolean(state.compareMinimized);
  tray.classList.toggle('is-minimized', isMin);
  tray.classList.toggle('is-expanded', !isMin && state.compareExpanded);
  const count = state.comparedTargets.length;
  const activeKey = state.activeCompareKey || state.comparedTargets[0]?.key || null;
  const activeEntry = state.comparedTargets.find((c) => c.key === activeKey) || state.comparedTargets[0];
  if (!activeEntry) return;

  const activeFlagHtml = renderFlagHtml(activeEntry.flag, activeEntry.iso2, 'sm');
  const headerTitleHtml = count === 1
    ? `${activeFlagHtml}<span class="gcmp-title">${esc(activeEntry.label)}</span>`
    : `<span class="gcmp-dot" aria-hidden="true"></span><span class="gcmp-title">${count} COUNTRIES</span>`;

  if (isMin) {
    const activeDishName = activeEntry.dish?.name || '';
    tray.innerHTML = `
      <div class="gcmp-head is-minimized">
        <button class="gcmp-head-left gcmp-head-toggle" data-cmp-action="toggle-minimize" type="button" aria-expanded="false" title="Expand comparison">
          ${headerTitleHtml}
          ${activeDishName ? `<span class="gcmp-min-dish">· ${esc(activeDishName)}</span>` : ''}
        </button>
        <div class="gcmp-head-actions">
          <button class="gcmp-head-btn" data-cmp-action="share-link" type="button" title="Copy shareable link">Share</button>
          <button class="gcmp-head-btn gcmp-min-btn" data-cmp-action="toggle-minimize" type="button" title="Expand comparison" aria-label="Expand comparison">+</button>
          <button class="gcmp-head-btn" data-cmp-action="clear" type="button">Clear</button>
        </div>
      </div>
    `;
    return;
  }

  // Compact country switcher tabs (only when 2+ countries are pinned)
  const tabsHtml =
    count > 1
      ? `<div class="gcmp-tabs" role="tablist" aria-label="Selected countries">${state.comparedTargets
          .map((entry) => {
            const isActive = entry.key === activeEntry.key;
            const flagHtml = renderFlagHtml(entry.flag, entry.iso2, 'sm');
            return `
              <div class="gcmp-tab${isActive ? ' is-active' : ''}" role="tab" aria-selected="${isActive ? 'true' : 'false'}">
                <button class="gcmp-tab-main" data-cmp-tab="${esc(entry.key)}" type="button" title="Show similar dishes in ${esc(entry.label)}">
                  ${flagHtml}<span class="gcmp-tab-name">${esc(entry.label)}</span>
                </button>
                <button class="gcmp-tab-x" data-cmp-remove="${esc(entry.key)}" type="button" aria-label="Remove ${esc(entry.label)}">×</button>
              </div>`;
          })
          .join('')}</div>`
      : '';

  const entry = activeEntry;
  const ranked = Array.isArray(entry.ranked) && entry.ranked.length
    ? entry.ranked
    : [{ dish: entry.dish, relation: entry.relation }];
  const selIdx = Math.max(0, Math.min(ranked.length - 1, entry.selectedIndex || 0));
  const curItem = ranked[selIdx] || ranked[0];
  const curDish = curItem.dish;
  const curRel = curItem.relation || entry.relation;
  const tier = curRel?.kinshipTier || 2;
  const badge = tier === 4 ? 'No close equivalent' : curRel?.kinshipLabel || 'Related dish';
  const blurb = cleanCulinaryNote(curDish);
  const stays = curRel?.whatStays?.length
    ? `Matches: ${curRel.whatStays.slice(0, 3).join(' · ')}`
    : '';
  const leaving = (curRel?.leaving || []).slice(0, 2);
  const arriving = (curRel?.arriving || []).slice(0, 2);
  const twistText = arriving.length
    ? leaving.length
      ? `Swaps ${leaving.join(', ')} → ${arriving.join(', ')}`
      : `Adds ${arriving.join(', ')}`
    : '';

  // Ranked list of similar dishes for the active country (top 5 per page, paginated)
  let simListHtml = '';
  if (ranked.length > 1) {
    const maxLoadedPage = Math.max(0, Math.ceil(ranked.length / COMPARE_PAGE_SIZE) - 1);
    const page = Math.max(0, Math.min(maxLoadedPage, entry.page || 0));
    const startIdx = page * COMPARE_PAGE_SIZE;
    const endIdx = Math.min(ranked.length, startIdx + COMPARE_PAGE_SIZE);
    const pageSlice = ranked.slice(startIdx, endIdx);
    const canPrev = page > 0;
    const canNext = endIdx < ranked.length || Boolean(entry.hasMore);

    const rowsHtml = pageSlice
      .map((item, offset) => {
        const idx = startIdx + offset;
        const d = item.dish;
        const r = item.relation;
        const isSel = idx === selIdx;
        const tLabel = r?.kinshipTier === 4 ? 'No close equivalent' : r?.kinshipLabel || 'Related dish';
        const tagPreview = Array.isArray(d.contextTags) && d.contextTags.length
          ? ` · ${d.contextTags[0]}`
          : '';
        return `
          <div class="gcmp-sim-row${isSel ? ' is-selected' : ''}">
            <button class="gcmp-sim-pick" data-cmp-pick-key="${esc(entry.key)}" data-cmp-pick-idx="${idx}" type="button" title="Highlight ${esc(d.name)}">
              <span class="gcmp-sim-rank">${idx + 1}</span>
              <span class="gcmp-sim-copy">
                <span class="gcmp-sim-name">${esc(d.name)}</span>
                <span class="gcmp-sim-meta">${esc(tLabel)}${esc(tagPreview)}</span>
              </span>
            </button>
            <button class="gcmp-sim-info" data-cmp-details="${d.id}" type="button" title="Details for ${esc(d.name)}" aria-label="Details for ${esc(d.name)}">i</button>
          </div>`;
      })
      .join('');

    const pagerHtml =
      canPrev || canNext
        ? `
          <div class="gcmp-pager">
            <button class="gcmp-page-btn" data-cmp-page-key="${esc(entry.key)}" data-cmp-page-delta="-1" type="button"${canPrev ? '' : ' disabled'}>‹ Prev</button>
            <span class="gcmp-page-ind">${startIdx + 1}–${endIdx}</span>
            <button class="gcmp-page-btn" data-cmp-page-key="${esc(entry.key)}" data-cmp-page-delta="1" type="button"${canNext ? '' : ' disabled'}>${endIdx < ranked.length ? 'Next ›' : 'More ›'}</button>
          </div>`
        : '';

    simListHtml = `
      <div class="gcmp-sim-block">
        <div class="gcmp-sim-hdr">TOP MATCHES (${startIdx + 1}–${endIdx})</div>
        <div class="gcmp-sim-list">${rowsHtml}</div>
        ${pagerHtml}
      </div>`;
  }

  const curPhoto = getDishPhoto(curDish);
  const thumbHtml = renderCompareThumbHtml(curDish, curPhoto);
  const voted = state.matchVotes.get(`${origin.id}:${curDish.id}`) || null;

  const cardHtml = `
    <article class="gcmp-card is-active" data-cmp-focus="${esc(entry.key)}" aria-current="true">
      <div class="gcmp-dish-head">
        <div class="gcmp-dish-title">${esc(curDish.name)}</div>
        <span class="gcmp-match is-tier-${tier}">${esc(badge)}</span>
      </div>
      ${origin.isVegetarian && !curDish.isVegetarian ? '<div class="diet-warning">Not vegetarian</div>' : ''}
      ${renderContextChipsHtml(curDish)}
      ${blurb || thumbHtml ? `<div class="gcmp-summary-row">${blurb ? `<div class="gcmp-blurb">${esc(blurb)}</div>` : ''}${thumbHtml}</div>` : ''}
      ${stays || twistText ? `<div class="gcmp-meta-lines">${stays ? `<div class="gcmp-why">${esc(stays)}</div>` : ''}${twistText ? `<div class="gcmp-twist">${esc(twistText)}</div>` : ''}</div>` : ''}
      <div class="gcmp-actions">
        <button class="gcmp-act-btn gcmp-expand" data-cmp-action="why" aria-expanded="${state.compareExpanded}" type="button">${state.compareExpanded ? 'Less' : 'Why?'}</button>
        <button class="gcmp-act-btn" data-cmp-details="${curDish.id}" type="button">Details</button>
        <button class="gcmp-act-btn is-primary" data-cmp-origin="${curDish.id}" type="button">Jump Here</button>
        <button class="gcmp-act-btn" data-cmp-browse="${esc(entry.key)}" type="button">All Dishes</button>
      </div>
      <div class="match-feedback${voted ? ' is-voted' : ''}" role="group" aria-label="Rate this match" data-match-id="${curDish.id}">
        <span class="match-feedback-lbl">${voted ? 'THANKS FOR RATING' : 'GOOD MATCH?'}</span>
        <div class="match-feedback-btns">
          <button class="match-thumb-btn is-up${voted === 'good' ? ' is-selected' : ''}" type="button" data-match="good" aria-label="Good match" title="Good match" aria-pressed="${voted === 'good' ? 'true' : 'false'}"${voted ? ' disabled' : ''}>
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" stroke-linejoin="miter" aria-hidden="true">
              <path d="M7 10v11H3V10h4z"></path>
              <path d="M7 10l4-7a2 2 0 0 1 3 2l-1 5h6a2 2 0 0 1 2 2.3l-1.3 7A2 2 0 0 1 17.7 21H7"></path>
            </svg>
          </button>
          <button class="match-thumb-btn is-down${voted === 'bad' ? ' is-selected' : ''}" type="button" data-match="bad" aria-label="Not a good match" title="Not a good match" aria-pressed="${voted === 'bad' ? 'true' : 'false'}"${voted ? ' disabled' : ''}>
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" stroke-linejoin="miter" aria-hidden="true">
              <path d="M17 14V3h4v11h-4z"></path>
              <path d="M17 14l-4 7a2 2 0 0 1-3-2l1-5H5a2 2 0 0 1-2-2.3l1.3-7A2 2 0 0 1 6.3 3H17"></path>
            </svg>
          </button>
        </div>
      </div>
    </article>
  `;

  tray.innerHTML = `
    <div class="gcmp-head">
      <button class="gcmp-head-left gcmp-head-toggle" data-cmp-action="toggle-minimize" type="button" aria-expanded="true" title="Minimize">
        ${headerTitleHtml}
      </button>
      <div class="gcmp-head-actions">
        <button class="gcmp-head-btn" data-cmp-action="share-link" type="button" title="Copy shareable link">Share</button>
        <button class="gcmp-head-btn" data-cmp-action="share-card" type="button" title="Save comparison image card">Card</button>
        <button class="gcmp-head-btn gcmp-min-btn" data-cmp-action="toggle-minimize" type="button" title="Minimize" aria-label="Minimize">−</button>
        <button class="gcmp-head-btn" data-cmp-action="clear" type="button">Clear</button>
      </div>
    </div>
    ${tabsHtml}
    <div class="gcmp-list">${cardHtml}</div>
    ${simListHtml}
  `;

  const nextTabs = tray.querySelector('.gcmp-tabs');
  if (nextTabs && prevTabsLeft) nextTabs.scrollLeft = prevTabsLeft;
  if (preserveScroll) {
    const nextList = tray.querySelector('.gcmp-list');
    if (nextList) nextList.scrollTop = prevListTop;
  }
  hydrateDishMedia(tray);
}

// ==========================================================================
// GLOBE: Slim Single-Row Origin & Comparison Bar
// ==========================================================================
function renderGlobeRouteBar(liveRes = null, inCancelZone = false, { isHover = false } = {}) {
  if (!els.globeRouteBar) return;
  const cur = getCurrentState();
  const origin = cur?.dish;
  if (state.discovery && state.plane === 'globe') {
    const { query, counts, course } = state.discovery;
    els.globeRouteBar.hidden = false;
    els.globeRouteBar.classList.remove('is-preview', 'is-pulling', 'is-cancel');
    els.globeRouteBar.innerHTML = `
      <button class="discovery-label" data-route-action="edit-search" type="button" title="Edit search"><span>${esc(query)}</span>${course ? ` · ${course}` : ''} · ${counts.size} ${counts.size === 1 ? 'country' : 'countries'}</button>
      <button class="quick-chip" data-route-action="clear-search" type="button" aria-label="Clear globe search">Clear</button>`;
    syncTopSafeZone();
    return;
  }
  if (state.plane !== 'globe' || !origin) {
    els.globeRouteBar.hidden = true;
    els.globeRouteBar.classList.remove('is-pulling', 'is-cancel', 'is-preview', 'is-browse');
    syncTopSafeZone();
    return;
  }

  els.globeRouteBar.hidden = false;
  els.globeRouteBar.classList.remove('is-pulling', 'is-cancel');
  els.globeRouteBar.classList.toggle('is-preview', isHover);
  els.globeRouteBar.classList.toggle('is-browse', state.globeBrowseMode);

  if (isHover && !state.globeBrowseMode && liveRes?.primary?.dish) {
    const target = liveRes.primary.dish;
    const tPlace = getDishPlace(target);
    const tFlag = renderFlagHtml(tPlace.flag, tPlace.iso2, 'sm');
    els.globeRouteBar.innerHTML = `
      <div class="groute-hover">
        <span class="groute-arrow" aria-hidden="true">≈</span>
        <span class="groute-target">${tFlag}<span class="groute-target-name">${esc(target.name)}</span></span>
        <span class="groute-prompt">Click to pin</span>
      </div>
    `;
    return;
  }

  const isBrowse = state.globeBrowseMode;
  els.globeRouteBar.innerHTML = `
    <div class="groute-mode-seg" role="group" aria-label="Globe interaction mode">
      <button class="groute-seg-btn${!isBrowse ? ' is-active' : ''}" data-route-action="restore" type="button" aria-pressed="${!isBrowse}" title="Tap countries to compare similar dishes">Compare</button>
      <button class="groute-seg-btn${isBrowse ? ' is-active' : ''}" data-route-action="exit" type="button" aria-pressed="${isBrowse}" title="Tap countries to browse all their dishes">Browse</button>
      <span class="groute-seg-sep" aria-hidden="true"></span>
      <button class="groute-seg-btn groute-clear-btn" data-route-action="clear-dish" type="button" title="Exit selected dish (Esc)" aria-label="Exit selected dish">Exit</button>
    </div>
  `;
  syncTopSafeZone();
}

// ==========================================================================
// GLOBE: Restructured Single-Row Progressive Drill-Down Bar (#globe-nav-bar)
// Level 0: World (Continents) -> Level 1: Continent (Countries w/ Flags) -> Level 2: Country (States/Cities)
// ==========================================================================
function renderGlobeNavBar() {
  if (!els.globeNavBar || !state.engine) return;
  const curDish = getCurrentDish();
  const curPlace = getDishPlace(curDish);
  const continents = getContinents();
  const countries = getCountries();
  const discovery = state.discovery;
  const hadFocus = els.globeNavBar.contains(document.activeElement);
  const dishCount = count => `<span class="gnav-count">· ${count} ${count === 1 ? 'dish' : 'dishes'}</span>`;

  let backHtml = '';
  let chipsHtml = '';
  let isWorldLevel = state.globeNavLevel === 'world';

  if (state.globeNavLevel === 'country' && state.globeCountryId) {
    const country = getCountryById(state.globeCountryId);
    const cont = continents.find((c) => c.id === (country?.continent || state.globeContinentId));
    if (!country) {
      state.globeNavLevel = 'world';
      isWorldLevel = true;
    } else {
      const backLabel = cont?.shortName || cont?.name || 'World';
      backHtml = `<button class="gnav-back" data-nav-back="continent" type="button" aria-label="Back to ${esc(backLabel)}"><span class="gnav-back-chev" aria-hidden="true">‹</span><span>${esc(backLabel)}</span></button>`;
      const leaves = getKitchensForCountry(country.id);
      const flagHtml = renderFlagHtml(country.flag, country.iso2, 'sm');
      const allCompared = state.comparedTargets.some((ct) => ct.type === 'country' && ct.id === country.id);
      const allActive = allCompared || (state.activeTarget?.type === 'country' && state.activeTarget.id === country.id);
      const kitchens = discovery && new Map();
      if (discovery) {
        for (const hit of discovery.hits) {
          if (hit.countryId !== country.id) continue;
          const id = state.engine.getDish(hit.id).kitchenId;
          kitchens.set(id, (kitchens.get(id) || 0) + 1);
        }
      }
      const count = discovery ? dishCount(discovery.counts.get(country.id) || 0) : '';
      const allChip = `<button class="gnav-chip ${allActive ? 'is-target' : ''} ${allCompared ? 'is-compared' : ''}" data-nav-country-all="${esc(country.id)}" type="button">${flagHtml}<span>All ${esc(country.name)}</span>${count}</button>`;
      const leafChips = (discovery ? leaves.filter(k => kitchens.has(k.id)) : leaves)
        .map((k) => {
          const isOrig = !state.globeBrowseMode && curDish?.kitchenId === k.id;
          const isCompared = state.comparedTargets.some((ct) => ct.type === 'kitchen' && ct.id === k.id);
          const isTarget = isCompared || (state.activeTarget?.type === 'kitchen' && state.activeTarget.id === k.id);
          return `<button class="gnav-chip ${isOrig ? 'is-origin' : ''} ${isTarget ? 'is-target' : ''} ${isCompared ? 'is-compared' : ''}" data-nav-kitchen="${esc(k.id)}" type="button"><span>${esc(k.shortName || k.name)}</span>${discovery ? dishCount(kitchens.get(k.id)) : ''}</button>`;
        })
        .join('');
      chipsHtml = allChip + leafChips;
    }
  }

  if (state.globeNavLevel === 'continent' && state.globeContinentId) {
    const cont = continents.find((c) => c.id === state.globeContinentId);
    if (!cont) {
      state.globeNavLevel = 'world';
      isWorldLevel = true;
    } else {
      backHtml = `<button class="gnav-back" data-nav-back="world" type="button" aria-label="Back to World"><span class="gnav-back-chev" aria-hidden="true">‹</span><span>World</span></button>`;
      const list = countries
        .filter((c) => c.continent === cont.id && (!discovery || discovery.counts.has(c.id)))
        .sort((a, b) => (b.prominence || 0) - (a.prominence || 0) || a.name.localeCompare(b.name));
      chipsHtml = list
        .map((c) => {
          const isOrig = !state.globeBrowseMode && curPlace.countryId === c.id;
          const isCompared = state.comparedTargets.some((ct) => ct.type === 'country' && ct.id === c.id);
          const isTarget = isCompared || (state.activeTarget?.type === 'country' && state.activeTarget.id === c.id);
          const flagHtml = renderFlagHtml(c.flag, c.iso2, 'sm');
          const cnt = discovery ? dishCount(discovery.counts.get(c.id))
            : c.childIds?.length ? `<span class="gnav-count">·${c.childIds.length}</span>` : '';
          return `<button class="gnav-chip ${isOrig ? 'is-origin' : ''} ${isTarget ? 'is-target' : ''} ${isCompared ? 'is-compared' : ''}" data-nav-country="${esc(c.id)}" type="button">${flagHtml}<span>${esc(c.name)}</span>${cnt}</button>`;
        })
        .join('');
    }
  }

  if (isWorldLevel) {
    const worldChip = `<button class="gnav-chip is-active" data-nav-world="1" type="button"><span>World</span></button>`;
    const contChips = (discovery ? continents.filter(c => discovery.continents.has(c.id)) : continents)
      .map((c) => `<button class="gnav-chip" data-nav-continent="${esc(c.id)}" type="button"><span>${esc(c.shortName || c.name)}</span>${discovery ? dishCount(discovery.continents.get(c.id)) : ''}</button>`)
      .join('');
    chipsHtml = worldChip + contChips;
  }

  els.globeNavBar.innerHTML = `${backHtml}<div class="gnav-track">${chipsHtml}</div>`;

  const track = els.globeNavBar.querySelector('.gnav-track');
  if (hadFocus) els.globeNavBar.querySelector('button')?.focus({ preventScroll: true });
  if (track) {
    const fitsAll = track.scrollWidth <= track.clientWidth + 4;
    track.classList.toggle('no-fade', fitsAll);
    const focusChip = track.querySelector('.gnav-chip.is-target') || track.querySelector('.gnav-chip.is-origin');
    if (focusChip && !fitsAll && !hadFocus) {
      focusChip.scrollIntoView({ inline: 'center', block: 'nearest', behavior: 'instant' });
    }
  }
}

// ==========================================================================
// PALATE: Live Taste Property Delta Bar Strip (V10.1 zero-allocation DOM refs!)
// ==========================================================================
let _lastPalateStripKey = '';
let _pdeltaRefs = null;

function ensurePalateDeltaStripDom() {
  if (_pdeltaRefs) return _pdeltaRefs;
  const labels = ['Spicy', 'Rich', 'Savory', 'Sweet', 'Tangy', 'Aromatic'];
  els.palateDeltaStrip.innerHTML = `
    <div class="pdelta-head" data-pd-head hidden>
      <span data-pd-left style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap"></span>
      <span data-pd-right></span>
    </div>
    <div class="pdelta-grid">
      ${labels
        .map(
          (lbl, i) => `
          <div class="pdelta-item">
            <div class="pdelta-row">
              <span class="pdelta-lbl" data-pd-lbl="${i}">${lbl}</span>
              <span class="pdelta-val" data-pd-val="${i}">0%</span>
            </div>
            <div class="pdelta-track">
              <div class="pdelta-base" data-pd-base="${i}" style="width:0%"></div>
              <div class="pdelta-next" data-pd-next="${i}" style="width:0%"></div>
              <div class="pdelta-marker" data-pd-mark="${i}" hidden style="left:0%"></div>
            </div>
          </div>`
        )
        .join('')}
    </div>
  `;
  _pdeltaRefs = {
    head: els.palateDeltaStrip.querySelector('[data-pd-head]'),
    headLeft: els.palateDeltaStrip.querySelector('[data-pd-left]'),
    headRight: els.palateDeltaStrip.querySelector('[data-pd-right]'),
    lbls: labels.map((_, i) => els.palateDeltaStrip.querySelector(`[data-pd-lbl="${i}"]`)),
    vals: labels.map((_, i) => els.palateDeltaStrip.querySelector(`[data-pd-val="${i}"]`)),
    bases: labels.map((_, i) => els.palateDeltaStrip.querySelector(`[data-pd-base="${i}"]`)),
    nexts: labels.map((_, i) => els.palateDeltaStrip.querySelector(`[data-pd-next="${i}"]`)),
    marks: labels.map((_, i) => els.palateDeltaStrip.querySelector(`[data-pd-mark="${i}"]`)),
  };
  return _pdeltaRefs;
}

function renderPalateDeltaStrip(res = null) {
  const origin = getCurrentDish();
  if (!origin) return;

  const isShifting = Boolean(res?.primary?.dish && state.isPulling && !state.inCancelZone);
  const stripKey = `${origin.id}:${isShifting ? res.primary.dish.id : 'idle'}:${window.innerWidth < 768 ? 1 : 0}`;
  if (stripKey === _lastPalateStripKey) return;
  _lastPalateStripKey = stripKey;

  const refs = ensurePalateDeltaStripDom();
  els.palateDeltaStrip.classList.toggle('is-shifting', isShifting);

  let rows;
  if (isShifting && res.flavorDeltas?.length) {
    const want = ['fiery', 'rich', 'savory', 'sweet', 'bright', 'aromatic'];
    rows = want.map((k) => res.flavorDeltas.find((d) => d.key === k)).filter(Boolean);
  } else {
    const fl = origin.flavor || {};
    rows = [
      { key: 'fiery', label: 'Spicy', fromPct: Math.round((fl.fiery ?? 0.25) * 100), toPct: Math.round((fl.fiery ?? 0.25) * 100), deltaPct: 0 },
      { key: 'rich', label: 'Rich', fromPct: Math.round((fl.rich ?? 0.5) * 100), toPct: Math.round((fl.rich ?? 0.5) * 100), deltaPct: 0 },
      { key: 'savory', label: 'Savory', fromPct: Math.round((fl.savory ?? 0.55) * 100), toPct: Math.round((fl.savory ?? 0.55) * 100), deltaPct: 0 },
      { key: 'sweet', label: 'Sweet', fromPct: Math.round((fl.sweet ?? 0.25) * 100), toPct: Math.round((fl.sweet ?? 0.25) * 100), deltaPct: 0 },
      { key: 'bright', label: 'Tangy', fromPct: Math.round((fl.bright ?? 0.45) * 100), toPct: Math.round((fl.bright ?? 0.45) * 100), deltaPct: 0 },
      { key: 'aromatic', label: 'Aromatic', fromPct: Math.round((fl.aromatic ?? 0.5) * 100), toPct: Math.round((fl.aromatic ?? 0.5) * 100), deltaPct: 0 },
    ];
  }

  const mobile = window.innerWidth < 768;
  if (refs.head) refs.head.hidden = !isShifting;
  if (isShifting) {
    refs.headLeft.textContent = mobile
      ? 'FLAVOR SHIFT'
      : `${origin.name} → ${res.primary.dish.name}`;
    refs.headRight.textContent = 'BEFORE → AFTER';
  }

  for (let i = 0; i < rows.length && i < 6; i++) {
    const r = rows[i];
    const isUp = r.deltaPct > 2;
    const isDown = r.deltaPct < -2;
    const valStr = isShifting && Math.abs(r.deltaPct) >= 2
      ? `${r.deltaPct > 0 ? '+' : '−'}${Math.abs(r.deltaPct)}%`
      : `${r.toPct}%`;
    refs.lbls[i].textContent = r.label;
    refs.vals[i].textContent = valStr;
    refs.vals[i].className = `pdelta-val${isUp ? ' is-up' : isDown ? ' is-down' : ''}`;
    refs.bases[i].style.width = `${Math.max(4, Math.min(100, r.fromPct))}%`;
    refs.nexts[i].style.width = `${Math.max(4, Math.min(100, r.toPct))}%`;
    refs.nexts[i].className = `pdelta-next${isUp ? ' is-up' : ''}`;
    refs.marks[i].hidden = !isShifting;
    if (isShifting) {
      refs.marks[i].style.left = `${Math.max(2, Math.min(98, r.fromPct))}%`;
    }
  }
}

// ==========================================================================
// Plane Visibility & Mode Sync (3 Numberless Modes: Globe · Palate · Craft)
// ==========================================================================
function syncCraftTimeReadout() {
  if (!els.craftZoomReset || !state.canvas?.getCraftHorizonState) return;
  const st = state.canvas.getCraftHorizonState();
  els.craftZoomReset.textContent = st.label;
  els.craftZoomReset.classList.toggle('is-zoomed', !st.isDefault);
  if (els.craftPanLeft) els.craftPanLeft.disabled = !st.canPanLeft;
  if (els.craftPanRight) els.craftPanRight.disabled = !st.canPanRight;
  if (els.craftZoomIn) els.craftZoomIn.disabled = !st.canZoomIn;
  if (els.craftZoomOut) els.craftZoomOut.disabled = !st.canZoomOut;
}

function setOriginPreviewDish(dish) {
  if (!dish || !els.originNode) return;
  const place = getDishPlace(dish);
  els.originKicker.textContent = place.shortLabel || 'PREVIEW';
  els.originTitle.textContent = dish.name;
  els.originNode.classList.remove('is-dimmed');
  els.originNode.classList.add('is-preview-result');
}

function restoreOriginNode() {
  if (!els.originNode) return;
  els.originNode.classList.remove('is-preview-result', 'is-dimmed');
  const dish = getCurrentDish();
  if (!dish) {
    els.originKicker.textContent = 'START HERE';
    els.originTitle.textContent = 'Pick a dish';
    return;
  }
  const place = getDishPlace(dish);
  if (state.plane === 'craft' && typeof state.engine?.getDishCraftPoint === 'function') {
    const pt = state.engine.getDishCraftPoint(dish.id);
    els.originKicker.textContent = `${formatTimeShort(pt.cookMinutes).toUpperCase()} · ${pt.craftLabel.toUpperCase()}`;
  } else {
    els.originKicker.textContent = `${place.shortLabel}`;
  }
  els.originTitle.textContent = dish.name;
}

function syncPlaneChrome() {
  const p = state.plane;
  const isGlobe = p === 'globe';
  const isCraft = p === 'craft';
  const hasOrigin = Boolean(getCurrentDish());

  els.globeNavBar.hidden = !isGlobe;
  els.globeRouteBar.hidden = !isGlobe;
  if (els.globeZoomControls) els.globeZoomControls.hidden = !isGlobe;
  if (els.craftTimeControls) els.craftTimeControls.hidden = !isCraft;
  els.palateDeltaStrip.hidden = p !== 'palate';

  // Hide DOM #origin-node on Globe (Globe draws crisp 45° elbow-leader Origin Callout directly on Earth!)
  els.originNode.hidden = isGlobe;
  els.originNode.classList.toggle('is-craft-pin', isCraft);
  els.draftPrompt.classList.toggle('is-top-slot', isCraft);

  if (isGlobe) {
    els.liveHud.hidden = true;
    els.constellationLayer.innerHTML = '';
    renderGlobeRouteBar();
    renderGlobeNavBar();
    renderGlobeCompareTray();
    els.draftPrompt.textContent = !hasOrigin
      ? 'Tap any country to browse · Pick a dish to compare'
      : state.globeBrowseMode
        ? 'Tap any country to browse · Drag to spin'
        : window.innerWidth < 768
          ? 'Tap countries to compare · Drag to spin'
          : 'Click countries to compare · Drag to spin';
  } else {
    clearHoverPreview();
    renderGlobeCompareTray();
    restoreOriginNode();
    renderLastMoveHud();
    if (!els.liveHud.hidden) {
      els.draftPrompt.classList.add('is-gone');
    }
    if (p === 'palate') {
      els.draftPrompt.textContent = hasOrigin ? 'Drag toward the flavor vibe you crave' : 'Tap Pick a dish to start exploring flavors';
      renderPalateDeltaStrip();
    } else if (isCraft) {
      els.draftPrompt.textContent = !hasOrigin
        ? 'Tap Pick a dish to explore cooking methods'
        : window.innerWidth < 768
          ? 'Drag or tap a style · Use buttons below to stretch the clock'
          : 'Drag or tap a method · Scroll or pinch to stretch the clock';
      syncCraftTimeReadout();
    }
  }
  if (state.tourActive) {
    els.draftPrompt.classList.add('is-gone');
  }

  syncTopSafeZone();
}

// ==========================================================================
// Immutable State Machine Transitions (Commit / Back / Forward)
// ==========================================================================
function applyCurrentState({ instantGlobe = false, animateOrigin = false } = {}) {
  clearDiscovery();
  const cur = getCurrentState();
  if (!cur || !state.engine) return;
  const dish = cur.dish;
  const place = getDishPlace(dish);

  if (state.globeBrowseMode) {
    state.globeBrowseMode = false;
  }
  state.canvas?.setGlobeOriginHidden(false);

  state.hoverCache.clear();
  clearHoverPreview();

  const kitchen = state.engine.getKitchen(dish.kitchenId);
  state.canvas.setOriginKitchen(kitchen, {
    instant: instantGlobe,
    dishName: dish.name,
    flag: place.flag,
    iso2: place.iso2,
    placeLabel: place.shortLabel,
  });

  if (typeof state.engine.getDishCraftPoint === 'function') {
    const pt = state.engine.getDishCraftPoint(dish.id);
    state.canvas.setOriginCraftPoint(pt, dish.name);
    if (state.plane === 'craft') {
      els.originKicker.textContent = `${formatTimeShort(pt.cookMinutes).toUpperCase()} · ${pt.craftLabel.toUpperCase()}`;
      syncCraftTimeReadout();
    } else {
      els.originKicker.textContent = `${place.shortLabel}`;
    }
  } else {
    els.originKicker.textContent = `${place.shortLabel}`;
  }

  els.originNode.classList.remove('is-preview-result', 'is-dimmed');
  els.originTitle.textContent = dish.name;

  // Pre-warm neural kinship cache on idle so first drag frame on Palate has 0 ms stall!
  if (typeof state.engine.warmOriginCache === 'function') {
    const warmId = dish.id;
    setTimeout(() => {
      if (getCurrentDish()?.id === warmId) state.engine.warmOriginCache(warmId);
    }, 35);
  }

  if (animateOrigin) {
    els.originNode.classList.remove('is-committed');
    void els.originNode.offsetWidth;
    els.originNode.classList.add('is-committed');
    state.canvas.triggerCommitPulse();
  }

  state.canvas.clearPull();
  els.constellationLayer.innerHTML = '';

  renderHeaderDishAndHistory();
  refreshComparedTargets();
  renderGlobeNavBar();
  renderGlobeRouteBar();
  renderPalateDeltaStrip();
  renderLastMoveHud();
}

function commitTransition(dish, meta = {}) {
  if (!dish || !state.engine) return;
  const prev = getCurrentDish();

  if (state.historyIndex < state.history.length - 1) {
    state.history = state.history.slice(0, state.historyIndex + 1);
  }

  state.history.push({
    dish,
    fromDish: meta.fromDish !== undefined ? meta.fromDish : prev,
    viaPlane: meta.viaPlane || state.plane,
    viaForce: meta.viaForce || '',
    viaSummary: fixArticleGrammar(meta.viaSummary || ''),
    deltaHtml: meta.deltaHtml || '',
    leaving: meta.leaving || [],
    arriving: meta.arriving || [],
    relation: meta.relation || null,
  });

  if (state.history.length > 24) {
    state.history.shift();
  }
  state.historyIndex = state.history.length - 1;
  state.lastMoveVisible = Boolean(meta.showLastMove);

  if (meta.playSound !== false) {
    audio.warmChime();
  }

  applyCurrentState({
    instantGlobe: Boolean(meta.instantGlobe),
    animateOrigin: Boolean(meta.animateOrigin),
  });

  if (!meta.skipTrack && state.live) {
    const prevIso = prev ? getDishPlace(prev).iso2 : '';
    const nextIso = getDishPlace(dish).iso2;
    state.live.trackDishSelect(dish);
    if (prev && prev.id !== dish.id && (meta.relation || meta.acceptedMatch)) {
      const plane = meta.viaPlane || state.plane;
      state.live.trackMatch({ origin: prev, dish, action: 'accepted', plane });
      if (plane === 'globe' && prevIso && nextIso && prevIso !== nextIso) state.live.trackTranslate(prev, dish);
    }
  }

  if (meta.animateOrigin !== false) {
    noteFeedbackEngagement('dish');
  }
}

function undo() {
  if (state.historyIndex <= 0) return;
  state.historyIndex -= 1;
  state.lastMoveVisible = state.historyIndex > 0;
  audio.tick(0.92);
  applyCurrentState({ animateOrigin: true });
}

function redo() {
  if (state.historyIndex >= state.history.length - 1) return;
  state.historyIndex += 1;
  state.lastMoveVisible = true;
  audio.tick(1.08);
  applyCurrentState({ animateOrigin: true });
}

function clearSelectedDish({ silent = false } = {}) {
  clearDiscovery();
  if (!getCurrentDish()) return;
  state.history = [];
  state.historyIndex = -1;
  state.lastMoveVisible = false;
  state.globeBrowseMode = false;
  state.comparedTargets = [];
  state.activeCompareKey = null;
  state.compareMinimized = false;
  state.hoverCache.clear();
  clearHoverPreview();
  state.canvas?.clearPull();
  state.canvas?.setComparedTargets([]);
  state.canvas?.clearOriginKitchen?.();
  state.canvas?.setGlobeOriginHidden(true);
  els.constellationLayer.innerHTML = '';
  renderHeaderDishAndHistory();
  restoreOriginNode();
  syncPlaneChrome();
  if (!els.placeBackdrop.hidden) renderPlaceDrawer();
  if (!silent) audio.tick(0.92);
}

function renderHeaderDishAndHistory() {
  els.undoBtn.disabled = state.historyIndex <= 0;
  els.redoBtn.disabled = state.historyIndex >= state.history.length - 1;

  const dish = getCurrentDish();
  if (els.currentDishClear) els.currentDishClear.hidden = !dish;
  if (!dish) {
    els.currentDishBtn.classList.add('is-empty');
    els.currentDishFlag.innerHTML = '';
    els.currentDishName.textContent = 'Pick a dish';
    els.currentDishBtn.setAttribute('aria-label', 'Pick a dish');
    els.currentDishBtn.title = 'Pick a dish';
    syncShareUrl();
    return;
  }
  els.currentDishBtn.classList.remove('is-empty');
  const place = getDishPlace(dish);
  els.currentDishFlag.innerHTML = renderFlagHtml(place.flag, place.iso2, 'sm');
  els.currentDishName.textContent = dish.name;
  els.currentDishBtn.setAttribute('aria-label', `Inspect ${dish.name}`);
  els.currentDishBtn.title = `${dish.name} — Click for details`;
  syncShareUrl();
}

// ==========================================================================
// Live Transformation HUD (Palate & Craft, context-rich V11)
// ==========================================================================
let _lastPullHudKey = '';

function renderPullHud(res, inCancelZone) {
  if (state.plane === 'globe') {
    els.liveHud.hidden = true;
    _lastPullHudKey = '';
    renderGlobeRouteBar(res, inCancelZone);
    return;
  }
  const origin = getCurrentDish();
  if (!origin) return;

  const wasHidden = els.liveHud.hidden;
  const target = !inCancelZone ? res?.primary?.dish : null;
  const hudKey = target
    ? `${state.plane}:${origin.id}:${target.id}:${res.sectorLabel || ''}:${state.plane === 'craft' ? res.targetPoint?.targetMinutes || '' : ''}`
    : `${state.plane}:${origin.id}:cancel`;

  if (!wasHidden && hudKey === _lastPullHudKey) return;
  _lastPullHudKey = hudKey;

  els.liveHud.hidden = false;
  els.liveHud.classList.add('is-pulling');
  els.liveHud.classList.toggle('is-cancel', inCancelZone);

  if (inCancelZone || !target) {
    els.liveHud.innerHTML = `
      <div class="hud-main">
        <div class="hud-flow">
          <div class="hud-dishes">
            <span class="hud-target">${esc(origin.name)}</span>
            <span class="hud-meta">Cancel</span>
          </div>
        </div>
      </div>
    `;
    if (wasHidden) syncTopSafeZone();
    return;
  }

  const isCraft = state.plane === 'craft';
  const deltaChips = buildDeltaChipsHtml(res, state.plane);
  const tPlace = getDishPlace(target);
  const flagHtml = renderFlagHtml(tPlace.flag, tPlace.iso2, 'sm');
  const metaRight = isCraft
    ? `${esc(tPlace.regionName)}${target.cookMinutes ? ` · ${formatTimeShort(target.cookMinutes)}` : ''}`
    : `${esc(tPlace.regionName)}${res.sectorLabel ? ` · ${esc(res.sectorLabel)}` : ''}`;

  els.liveHud.innerHTML = `
    <div class="hud-main">
      <div class="hud-flow">
        <div class="hud-dishes">
          <span class="hud-origin">${esc(origin.name)}</span>
          <span class="hud-arrow" aria-hidden="true">→</span>
          ${flagHtml}<span class="hud-target">${esc(target.name)}</span>
          <span class="hud-meta">${metaRight}</span>
        </div>
        ${deltaChips}
      </div>
    </div>
  `;
  if (wasHidden) syncTopSafeZone();
}

function renderLastMoveHud() {
  _lastPullHudKey = '';
  if (state.isPulling || state.plane === 'globe') {
    if (state.plane === 'globe') els.liveHud.hidden = true;
    if (state.plane === 'globe' && !state.isPulling) renderGlobeRouteBar();
    return;
  }
  const cur = getCurrentState();
  // Only show the post-move HUD when a transformation actually occurred on THIS plane (not idle dish repetition!)
  const hasPlaneTransform = Boolean(
    state.lastMoveVisible &&
      cur &&
      cur.fromDish &&
      cur.viaForce &&
      cur.viaPlane === state.plane
  );
  if (!hasPlaneTransform) {
    els.liveHud.hidden = true;
    els.liveHud.classList.remove('is-pulling', 'is-cancel');
    syncTopSafeZone();
    return;
  }

  els.liveHud.hidden = false;
  els.liveHud.classList.remove('is-pulling', 'is-cancel');
  const fromName = cur.fromDish?.name;
  const toDish = cur.dish;
  const isCraft = state.plane === 'craft';
  const tPlace = getDishPlace(toDish);
  const flagHtml = renderFlagHtml(tPlace.flag, tPlace.iso2, 'sm');
  const metaRight = isCraft
    ? `${esc(tPlace.regionName)}${toDish.cookMinutes ? ` · ${formatTimeShort(toDish.cookMinutes)}` : ''}`
    : `${esc(tPlace.regionName)}`;
  const sectionDeltas = cur.deltaHtml || '';

  els.liveHud.innerHTML = `
    <div class="hud-main">
      <div class="hud-flow">
        <div class="hud-dishes">
          ${fromName ? `<span class="hud-origin">${esc(fromName)}</span><span class="hud-arrow" aria-hidden="true">→</span>` : ''}
          ${flagHtml}<span class="hud-target">${esc(toDish.name)}</span>
          <span class="hud-meta">${metaRight}</span>
        </div>
        ${sectionDeltas}
      </div>
      <div class="hud-actions">
        <button class="hud-btn" data-hud-action="spec" type="button">Details</button>
        <button class="hud-btn is-ghost" data-hud-action="dismiss" type="button" aria-label="Dismiss">×</button>
      </div>
    </div>
  `;
  syncTopSafeZone();
}

// ==========================================================================
// Desktop Hover Preview on Globe (0ms cached destination callout before drag!)
// ==========================================================================
function clearHoverPreview() {
  if (!state.hoverTarget && !state.hoverResult) return;
  state.hoverTarget = null;
  state.hoverResult = null;
  state.canvas?.setHoveredTarget(null);
  if (!state.isPulling) {
    state.canvas?.setActiveTarget(null);
    if (state.plane === 'globe') renderGlobeRouteBar();
  }
}

function updateGlobeHover(clientX, clientY) {
  if (state.plane !== 'globe' || state.isPulling || !state.engine) return;
  const origin = getCurrentDish();

  // Hovering the origin pin or Origin Callout card -> pointer cursor (click for details)
  if (origin && !state.globeBrowseMode) {
    const origHandle = state.canvas.globe.lastOriginHandle || state.canvas.globe.lastOriginScreen;
    const nearOrigPin = Boolean(origHandle && Math.hypot(origHandle.x - clientX, origHandle.y - clientY) < 32);
    const oRect = state.canvas.globe.lastOriginCardRect;
    const inOrigCard = oRect && clientX >= oRect.left - 4 && clientX <= oRect.right + 4 && clientY >= oRect.top - 4 && clientY <= oRect.bottom + 4;
    if (nearOrigPin || inOrigCard) {
      els.canvas.style.cursor = 'pointer';
      clearHoverPreview();
      return;
    }
  }
  // Hovering a pinned compare callout card on the globe -> pointer cursor (click to focus or deselect)
  if (origin && !state.globeBrowseMode && state.comparedTargets.length > 0) {
    const cardHit = state.canvas.globe.hitTestCompareCard?.(clientX, clientY);
    if (cardHit) {
      els.canvas.style.cursor = 'pointer';
      clearHoverPreview();
      return;
    }
  }
  els.canvas.style.cursor = '';

  const hitOriginId = (!origin || state.globeBrowseMode) ? null : origin.kitchenId;
  const hit = state.canvas.globe.findNearestTarget(clientX, clientY, hitOriginId, { maxDist: 28 });
  if (!hit || !hit.visible) {
    clearHoverPreview();
    return;
  }

  els.canvas.style.cursor = 'pointer';
  if (state.hoverTarget && state.hoverTarget.type === hit.type && state.hoverTarget.id === hit.id) {
    return;
  }

  state.hoverTarget = { type: hit.type, id: hit.id };
  state.canvas.setHoveredTarget({ type: hit.type, id: hit.id });

  // Live desktop hover preview: show subtle similar-dish preview before clicking to pin!
  if (!state.globeBrowseMode && origin) {
    const alreadyPinned = state.comparedTargets.some((c) => c.type === hit.type && c.id === hit.id);
    if (alreadyPinned) {
      state.hoverResult = null;
      state.canvas.setActiveTarget(null);
      renderGlobeRouteBar();
      return;
    }
    const cacheKey = `${origin.id}:${hit.type}:${hit.id}:${state.vegOnly ? 1 : 0}`;
    let res = state.hoverCache.get(cacheKey);
    if (!res) {
      res = transformToGlobeTarget(origin.id, hit, { limit: 2 });
      if (res) state.hoverCache.set(cacheKey, res);
    }
    state.hoverResult = res || null;
    if (res?.primary?.dish) {
      const meta = buildTargetMeta(hit, res);
      state.canvas.setActiveTarget({ ...meta, isHoverPreview: true });
      renderGlobeRouteBar(res, false, { isHover: true });
    } else {
      state.hoverResult = null;
      state.canvas.setActiveTarget(null);
      renderGlobeRouteBar();
    }
  }
}

// ==========================================================================
// Live Pull Evaluation (Globe / Palate / Craft Blueprint Matrix)
// ==========================================================================
function evaluateGlobeOrPalatePull(dx, dy, { rawFingerR = null, rawDistPx = null, tipX = null, tipY = null, rimPushAngle = null } = {}) {
  const origin = getCurrentDish();
  if (!state.engine || !origin) return;

  const mag = Math.hypot(dx, dy);
  const effectiveR = rawFingerR !== null ? rawFingerR : mag;
  state.pullDx = dx;
  state.pullDy = dy;
  state.isPulling = true;

  let resolvedTarget = null;
  const isRimPushing = state.plane === 'globe' && Number.isFinite(rimPushAngle);
  const globePastDeadzone = rawDistPx !== null ? rawDistPx >= GLOBE_CANCEL_PX : effectiveR >= CANCEL_THRESHOLD;

  if (state.plane === 'globe' && globePastDeadzone && !isRimPushing) {
    const geom = state.canvas.getGeometry();
    const px = tipX !== null ? tipX : geom.cx + dx * geom.maxR;
    const py = tipY !== null ? tipY : geom.cy + dy * geom.maxR;
    const curR = geom.R * state.canvas.globe.zoom;
    const tipDistFromCenter = Math.hypot(px - geom.cx, py - geom.cy);
    // Only snap to a country/city when the vector tip is on/near the visible sphere (not pushed past the rim spinning)
    if (tipDistFromCenter <= curR + 12) {
      const snapMax = Math.max(36, Math.min(96, 86 * Math.min(state.canvas.globe.zoom, 1.35)));
      resolvedTarget = state.canvas.globe.findNearestTarget(px, py, origin.kitchenId, {
        maxDist: snapMax,
        currentTarget: state.activeTarget,
      });
    }
  }

  const inCancel = state.plane === 'globe'
    ? (!isRimPushing && !globePastDeadzone) || (!resolvedTarget && !isRimPushing)
    : effectiveR < CANCEL_THRESHOLD;
  state.inCancelZone = inCancel;

  function resetPreview() {
    const hadTarget = Boolean(state.activeTarget || state.liveResult);
    state.lastLivePrimaryId = null;
    state.liveResult = null;
    state.activeTarget = null;
    state.canvas.setPull(dx, dy, {
      pulling: true,
      inCancelZone: inCancel,
      tipX,
      tipY,
      rimPushAngle,
    });
    state.canvas.setActiveTarget(null);
    state.canvas.setReadout({ sectorLabel: '', intensityPct: 0 });
    if (inCancel || hadTarget) restoreOriginNode();
    renderPullHud(null, inCancel);
    if (state.plane === 'palate') renderPalateDeltaStrip(null);
    if (state.plane === 'globe' && hadTarget) renderGlobeNavBar();
  }
  if (inCancel || (state.plane === 'globe' && !resolvedTarget)) return resetPreview();

  // Same locked globe target -> keep arrow & HUD rock-solid without redundant recompute or DOM churn
  if (
    state.plane === 'globe' &&
    resolvedTarget &&
    state.activeTarget &&
    state.activeTarget.type === resolvedTarget.type &&
    state.activeTarget.id === resolvedTarget.id &&
    state.liveResult?.origin?.id === origin.id
  ) {
    state.canvas.setPull(dx, dy, { pulling: true, inCancelZone: false, tipX, tipY, rimPushAngle });
    return;
  }

  const res =
    state.plane === 'globe'
      ? transformToGlobeTarget(origin.id, resolvedTarget, { limit: 4 })
      : state.engine.transformFromOrigin(origin.id, {
          plane: state.plane,
          dx,
          dy,
          vegOnly: state.vegOnly,
          limit: 1,
        });

  if (!res?.primary?.dish) return resetPreview();
  state.liveResult = res;

  const nextId = res.primary.dish.id;
  if (nextId !== state.lastLivePrimaryId) {
    if (state.lastLivePrimaryId !== null) audio.focusShift();
    state.lastLivePrimaryId = nextId;
  }

  state.canvas.setPull(dx, dy, { pulling: true, inCancelZone: false, tipX, tipY, rimPushAngle });
  if (state.plane === 'globe' && resolvedTarget) {
    const targetMeta = buildTargetMeta(resolvedTarget, res);
    state.activeTarget = targetMeta;
    state.canvas.setActiveTarget(targetMeta);
    renderGlobeNavBar();
  } else {
    state.activeTarget = null;
    state.canvas.setActiveTarget(null);
  }

  if (state.plane === 'palate') {
    state.canvas.setReadout({ sectorLabel: res.sectorLabel, intensityPct: res.intensityPct });
    renderPalateDeltaStrip(res);
    setOriginPreviewDish(res.primary.dish);
  } else {
    els.originNode.classList.add('is-dimmed');
  }
  renderPullHud(res, false);
}

function evaluateCraftPull(clientX, clientY, { rawDistPx = null } = {}) {
  const origin = getCurrentDish();
  if (!state.engine || !origin) return;

  const cell = state.canvas.screenToCraftMatrix(clientX, clientY);
  const dist = rawDistPx !== null ? rawDistPx : cell.distPx;
  const inCancel = dist < CRAFT_CANCEL_PX;

  state.isPulling = true;
  state.inCancelZone = inCancel;
  state.activeCraftTarget = cell;

  if (inCancel) {
    state.liveResult = null;
    state.canvas.setCraftTarget(cell, { pulling: true, inCancelZone: true });
    els.originNode.classList.remove('is-dimmed');
    renderPullHud(null, true);
    return;
  }

  const res =
    typeof state.engine.transformByCraftMatrix === 'function'
      ? state.engine.transformByCraftMatrix(origin.id, {
          craftId: cell.craftId,
          targetMinutes: cell.targetMinutes,
          vegOnly: state.vegOnly,
          limit: 1,
        })
      : state.engine.transformFromOrigin(origin.id, {
          plane: 'craft',
          dx: 0.5,
          dy: -0.5,
          vegOnly: state.vegOnly,
          limit: 1,
        });

  state.liveResult = res;
  const nextId = res.primary?.dish?.id ?? null;
  if (nextId !== null && nextId !== state.lastLivePrimaryId) {
    if (state.lastLivePrimaryId !== null) audio.focusShift();
    state.lastLivePrimaryId = nextId;
  }

  state.canvas.setCraftTarget(cell, { pulling: true, inCancelZone: false });
  els.originNode.classList.add('is-dimmed');
  renderPullHud(res, false);
}

function finishLivePull({ rawDistPx = null, isTouch = false } = {}) {
  const res = state.liveResult;
  const mag = Math.hypot(state.pullDx, state.pullDy);
  const minGlobeDragPx = isTouch ? 28 : GLOBE_CANCEL_PX;
  const passedGlobeDist = rawDistPx === null || rawDistPx >= minGlobeDragPx;
  const shouldCommit =
    !state.inCancelZone &&
    res?.primary?.dish &&
    (state.plane === 'craft' ||
      (state.plane === 'globe' ? passedGlobeDist && (mag >= COMMIT_THRESHOLD || Boolean(state.activeTarget)) : mag >= COMMIT_THRESHOLD));

  state.isPulling = false;
  state.inCancelZone = false;
  state.liveResult = null;
  state.lastLivePrimaryId = null;
  state.activeTarget = null;
  state.activeCraftTarget = null;
  state.canvas.setTouchFinger(false);
  els.originNode.classList.remove('is-dimmed', 'is-preview-result');

  if (shouldCommit) {
    const activeTourStep =
      state.tourActive && TOUR_STEPS[state.tourStep]?.plane === state.plane ? state.tourStep : -1;
    const labels = formatForceLabels(res);
    commitTransition(res.primary.dish, {
      viaPlane: state.plane,
      viaForce: labels.viaShort.toUpperCase(),
      viaSummary: res.transformationSummary,
      deltaHtml: buildDeltaChipsHtml(res, state.plane),
      leaving: res.leaving,
      arriving: res.arriving,
      relation: res.relation,
      showLastMove: true,
      animateOrigin: true,
    });
    if (activeTourStep >= 0) {
      setTimeout(() => {
        if (state.tourActive && state.tourStep === activeTourStep) {
          if (activeTourStep < TOUR_STEPS.length - 1) {
            goToTourStep(activeTourStep + 1);
          } else {
            closeTour({ markDone: true, returnToGlobe: false });
          }
        }
      }, 650);
    }
  } else {
    audio.tick(0.86);
    restoreOriginNode();
    state.canvas.clearPull();
    renderGlobeNavBar();
    renderGlobeRouteBar();
    renderPalateDeltaStrip();
    renderLastMoveHud();
  }
}

function jumpToGlobeTarget(target, { autoZoomCountry = false } = {}) {
  const origin = getCurrentDish();
  if (!state.engine || !origin || !target) return;
  dismissPrompt();
  clearHoverPreview();

  const res = transformToGlobeTarget(origin.id, target, { limit: 4 });
  if (!res?.primary?.dish) return;

  const labels = formatForceLabels(res);
  commitTransition(res.primary.dish, {
    viaPlane: 'globe',
    viaForce: labels.viaShort.toUpperCase(),
    viaSummary: res.transformationSummary,
    deltaHtml: '',
    leaving: res.leaving,
    arriving: res.arriving,
    relation: res.relation,
    showLastMove: true,
    animateOrigin: true,
  });

  if (autoZoomCountry && target.type === 'country') {
    const c = getCountryById(target.id);
    if (c && c.childIds?.length > 0) {
      state.programmaticZoomUntil = performance.now() + 900;
      state.globeNavLevel = 'country';
      state.globeContinentId = c.continent || state.globeContinentId;
      state.globeCountryId = c.id;
      state.canvas.globe.focusCountry(c.id, { mobile: window.innerWidth < 768 });
      renderGlobeNavBar();
      syncZoomReadout();
    }
  }
}

function setPlane(planeId) {
  if (!state.engine) return;
  if (planeId !== 'globe') clearDiscovery();
  state.plane = planeId;
  const cfg = state.engine.getPlaneConfig(planeId);
  state.canvas.setPlane(planeId, cfg);

  for (const btn of els.planeBtns) {
    btn.classList.toggle('is-active', btn.dataset.plane === planeId);
  }

  const curDish = getCurrentDish();
  state.canvas.clearPull();
  els.constellationLayer.innerHTML = '';
  syncShareUrl();
  if (planeId !== 'globe') noteFeedbackEngagement('explore');

  if (curDish) {
    const place = getDishPlace(curDish);
    els.originNode.classList.remove('is-preview-result', 'is-dimmed');
    els.originTitle.textContent = curDish.name;
    if (planeId === 'globe') {
      state.canvas.setOriginKitchen(state.engine.getKitchen(curDish.kitchenId), {
        dishName: curDish.name,
        flag: place.flag,
        iso2: place.iso2,
        placeLabel: place.shortLabel,
      });
    } else if (planeId === 'craft' && typeof state.engine.getDishCraftPoint === 'function') {
      const pt = state.engine.getDishCraftPoint(curDish.id);
      state.canvas.setOriginCraftPoint(pt, curDish.name);
      els.originKicker.textContent = `${formatTimeShort(pt.cookMinutes).toUpperCase()} · ${pt.craftLabel.toUpperCase()}`;
    } else {
      els.originKicker.textContent = `${place.shortLabel}`;
    }
  }

  syncPlaneChrome();
  audio.tick(1.06);
}

let _lastOriginHidden = null;
let _lastOriginX = -9999;
let _lastOriginY = -9999;

function handleCanvasFrame({ cx, cy }) {
  const hide = state.plane === 'globe';
  if (hide !== _lastOriginHidden) {
    els.originNode.hidden = hide;
    _lastOriginHidden = hide;
  }
  if (!hide) {
    const rx = Math.round(cx * 2) / 2;
    const ry = Math.round(cy * 2) / 2;
    if (rx !== _lastOriginX || ry !== _lastOriginY) {
      els.originNode.style.left = `${rx}px`;
      els.originNode.style.top = `${ry}px`;
      _lastOriginX = rx;
      _lastOriginY = ry;
    }
  }
}

// ==========================================================================
// Dynamic Cold Open, Dice Roll Randomizer, Curated Ideas & Spark Cards
// ==========================================================================
function sampleDiverseDishes(count = 8, excludeId = null) {
  const kitchens = state.engine.getKitchens();
  const shuffledK = [...kitchens].sort(() => Math.random() - 0.5);
  const picked = [];
  const used = new Set(excludeId != null ? [excludeId] : []);

  const shuffledFeat = [...state.featuredDishes].sort(() => Math.random() - 0.5);
  for (const d of shuffledFeat) {
    if (used.has(d.id)) continue;
    if (state.vegOnly && !d.isVegetarian) continue;
    picked.push(d);
    used.add(d.id);
    if (picked.length >= Math.min(4, count)) break;
  }

  for (const k of shuffledK) {
    if (picked.length >= count) break;
    if (picked.some((p) => p.kitchenId === k.id)) continue;
    const cands = state.engine.searchDishes('', { kitchenId: k.id, vegetarianOnly: state.vegOnly, limit: 35 });
    const good = cands.filter(
      (d) =>
        !used.has(d.id) &&
        d.name.length >= 6 &&
        d.name.length <= 32 &&
        d.ingredients.length >= 5 &&
        d.format !== 'Dip & Small Plate' &&
        !/\b(seasoning|marinade|dressing|rub|mix|sauce|glaze|dip|easy)\b/i.test(d.name)
    );
    if (good.length) {
      const pick = good[Math.floor(Math.random() * Math.min(12, good.length))];
      picked.push(pick);
      used.add(pick.id);
    }
  }
  return picked;
}

function triggerRandomDishRoll() {
  if (!state.engine) return;
  if (els.luckyBtn) {
    els.luckyBtn.classList.remove('is-rolling');
    void els.luckyBtn.offsetWidth;
    els.luckyBtn.classList.add('is-rolling');
  }
  dismissPrompt();
  const cur = getCurrentDish();
  const kitchens = state.engine.getKitchens().filter((k) => k.id !== cur?.kitchenId);
  const randKitchen = kitchens[Math.floor(Math.random() * kitchens.length)];
  const cands = state.engine.searchDishes('', {
    kitchenId: randKitchen.id,
    vegetarianOnly: state.vegOnly,
    limit: 60,
  });
  const quality = cands.filter(
    (d) =>
      d.id !== cur?.id &&
      d.name.length >= 6 &&
      d.name.length <= 34 &&
      d.ingredients.length >= 5 &&
      d.format !== 'Dip & Small Plate' &&
      !/\b(seasoning|marinade|dressing|rub|mix|sauce|dip)\b/i.test(d.name)
  );
  const pool = quality.length ? quality : cands;
  const pick = pool[Math.floor(Math.random() * Math.min(25, pool.length))] ||
    state.featuredDishes.find(d => !state.vegOnly || d.isVegetarian);
  if (!pick) return;

  commitTransition(pick, {
    viaPlane: state.plane,
    viaForce: pick.kitchenName.toUpperCase(),
    viaSummary: cleanCulinaryNote(pick),
    showLastMove: true,
    animateOrigin: true,
  });
}

function runSparkCard(sparkIdx) {
  const tpl = SPARK_TEMPLATES[sparkIdx];
  if (!tpl || !state.engine) return;

  const origin =
    state.engine.searchDishes(tpl.query, { limit: 1 })[0] ||
    state.featuredDishes[sparkIdx % state.featuredDishes.length];
  if (!origin) return;

  closeSearch();
  dismissPrompt();

  setPlane(tpl.plane);
  commitTransition(origin, {
    viaForce: '',
    showLastMove: false,
    playSound: false,
    instantGlobe: true,
  });

  let res = null;
  if (tpl.plane === 'craft' && typeof state.engine.transformByCraftMatrix === 'function') {
    res = state.engine.transformByCraftMatrix(origin.id, {
      craftId: tpl.craftId || 'charred',
      targetMinutes: tpl.targetMinutes || 20,
      vegOnly: state.vegOnly,
      limit: 4,
    });
  } else if (tpl.plane === 'globe' && tpl.targetCountryId && typeof state.engine.getCountries === 'function') {
    res = state.engine.transformFromOrigin(origin.id, {
      plane: 'globe',
      dx: 0.72,
      dy: -0.15,
      targetCountryId: tpl.targetCountryId,
      vegOnly: state.vegOnly,
      limit: 4,
    });
  } else {
    let resolvedKitchenId = tpl.targetKitchenId || null;
    if (resolvedKitchenId && state.engine.getKitchens) {
      const ks = state.engine.getKitchens();
      if (!ks.some((k) => k.id === resolvedKitchenId)) {
        const hit = ks.find(
          (k) =>
            k.id.includes(resolvedKitchenId) ||
            (k.name || '').toLowerCase().includes(resolvedKitchenId)
        );
        resolvedKitchenId = hit?.id || ks[0]?.id || null;
      }
    }
    res = state.engine.transformFromOrigin(origin.id, {
      plane: tpl.plane,
      dx: tpl.dx ?? 0.72,
      dy: tpl.dy ?? -0.15,
      targetKitchenId: resolvedKitchenId,
      vegOnly: state.vegOnly,
      limit: 4,
    });
  }

  if (res?.primary?.dish) {
    const labels = formatForceLabels(res);
    commitTransition(res.primary.dish, {
      fromDish: origin,
      viaPlane: tpl.plane,
      viaForce: labels.viaShort.toUpperCase(),
      viaSummary: res.transformationSummary,
      deltaHtml: buildDeltaChipsHtml(res, tpl.plane),
      leaving: res.leaving,
      arriving: res.arriving,
      relation: res.relation,
      showLastMove: true,
      animateOrigin: true,
    });
  }
}

// ==========================================================================
// Dish Spec Sheet Modal (with Country Flag + Cook Time preserved here!)
// ==========================================================================
function openSpecSheet(dish, relation = null) {
  if (!dish) return;
  state.activeSpecDishId = dish.id;
  audio.tick(1.06);

  const cur = getCurrentState();
  const isSaved = state.savedIds.includes(dish.id);
  const isOrigin = cur?.dish?.id === dish.id;
  const rel =
    relation ||
    (isOrigin ? cur?.relation : cur?.dish ? state.engine.getDishRelation(cur.dish.id, dish.id) : null);
  const fromName = isOrigin ? cur?.fromDish?.name : cur?.dish?.name;
  const place = getDishPlace(dish);
  const flagHtml = renderFlagHtml(place.flag, place.iso2, 'md');

  els.specKicker.innerHTML = `${flagHtml} <span>${esc(place.shortLabel)} · ${esc(dish.format.toUpperCase())}${dish.cookMinutes ? ` · ${dish.cookMinutes}M` : ''}</span>`;

  const bars = [
    { label: 'Richness', val: dish.flavor?.rich ?? 0.5 },
    { label: 'Heat', val: dish.flavor?.fiery ?? 0.25 },
    { label: 'Tang', val: dish.flavor?.bright ?? 0.45 },
    { label: 'Aroma', val: dish.flavor?.aromatic ?? 0.5 },
  ];

  const hasBridge = Boolean(
    rel && fromName && (rel.whatStays?.length || rel.leaving?.length || rel.arriving?.length)
  );

  els.specScroll.innerHTML = `
    ${renderDishPhotoFigureHtml(dish, { eager: true })}
    <h2 class="spec-title">${esc(dish.name)}</h2>
    ${renderContextChipsHtml(dish, { max: 3, extraClass: 'is-spec' })}
    <p class="spec-blurb">${esc(cleanCulinaryNote(dish))}</p>
    ${dish.streetFood ? `<p class="spec-blurb">Street food · ${esc(dish.streetFood.place)} · <a href="${esc(dish.streetFood.source)}" target="_blank" rel="noopener noreferrer">Source</a></p>` : ''}

    ${hasBridge ? `
      <div class="spec-bridge">
        ${rel.whatStays?.length ? `
          <div class="spec-bridge-line">
            <span class="spec-bridge-k">KEEPS</span>
            <span>${esc(rel.whatStays.join(' · '))}</span>
          </div>
        ` : ''}
        ${rel.leaving?.length ? `
          <div class="spec-bridge-line">
            <span class="spec-bridge-k out">TRADES OUT</span>
            <span style="text-transform:capitalize">${esc(rel.leaving.join(', '))}</span>
          </div>
        ` : ''}
        ${rel.arriving?.length ? `
          <div class="spec-bridge-line">
            <span class="spec-bridge-k in">BRINGS IN</span>
            <span style="text-transform:capitalize">${esc(rel.arriving.join(', '))}</span>
          </div>
        ` : ''}
      </div>
    ` : ''}

    <div class="spec-section-lbl">Flavor Vibe</div>
    <div class="spec-bars">
      ${bars
        .map((b) => {
          const pct = Math.max(4, Math.min(100, Math.round(b.val * 100)));
          return `
        <div class="sbar-row">
          <div class="sbar-head">
            <span class="sbar-lbl">${b.label}</span>
            <span class="sbar-val">${pct}%</span>
          </div>
          <div class="sbar-track"><div class="sbar-fill" style="width:${Math.max(8, pct)}%"></div></div>
        </div>`;
        })
        .join('')}
    </div>

    ${dish.techniques?.length ? `
      <div class="spec-section-lbl">How It's Cooked</div>
      <div class="tag-grid">
        ${dish.techniques.map((t) => `<span class="sharp-tag">${esc(t)}</span>`).join('')}
      </div>
    ` : ''}

    ${dish.ingredients?.length ? `
      <div class="spec-section-lbl">What's Inside (${dish.ingredients.length})</div>
      <div class="tag-grid">
        ${dish.ingredients.map((i) => `<span class="sharp-tag">${esc(i)}</span>`).join('')}
      </div>
    ` : ''}
  `;

  if (els.specActions) {
    els.specActions.innerHTML = `
      <button class="btn-land ${isOrigin ? 'is-disabled' : ''}" data-action="spec-set-origin" data-dish-id="${dish.id}" type="button" ${isOrigin ? 'disabled' : ''}>
        <span>${isOrigin ? 'CURRENT DISH' : 'START WITH THIS DISH ↵'}</span>
      </button>
      <button class="btn-spec" data-action="spec-share-dish" data-dish-id="${dish.id}" type="button" title="Copy shareable link">
        SHARE
      </button>
      <button class="btn-spec ${isOrigin ? 'is-promoted' : ''}" data-action="spec-toggle-save" data-dish-id="${dish.id}" type="button">
        ${isSaved ? 'SAVED ✓' : 'SAVE'}
      </button>
    `;
  }

  els.specScroll.scrollTop = 0;
  hydrateDishMedia(els.specScroll);
  if (els.specBackdrop.hidden) openDialog(els.specBackdrop, els.specClose);
}

function closeSpecSheet() {
  state.activeSpecDishId = null;
  closeDialog(els.specBackdrop);
}

const dialogTriggers = new WeakMap();

function openDialog(backdrop, initialFocus) {
  dialogTriggers.set(backdrop, document.activeElement);
  backdrop.hidden = false;
  initialFocus.focus({ preventScroll: true });
}

function closeDialog(backdrop) {
  if (backdrop.hidden) return;
  backdrop.hidden = true;
  const trigger = dialogTriggers.get(backdrop);
  dialogTriggers.delete(backdrop);
  if (trigger?.isConnected) trigger.focus({ preventScroll: true });
  if (document.activeElement === document.body) {
    (els.placeBackdrop.hidden ? els.searchTrigger : els.placeClose).focus({ preventScroll: true });
  }
}

// ==========================================================================
// Search & Ideas Modal (⌘K, with Country Flags)
// ==========================================================================
let searchInputTimer = 0;
let placeFilterTimer = 0;
let attempt = null;
let previousSelection = '';

function recordSearch(query, count, source, prefilled = false) {
  // A filter or region changes the ranked list, not the user's search text.
  if (attempt && attempt.query === query && attempt.source === source && attempt.vegOnly === state.vegOnly) {
    attempt.count = count;
    attempt.prefilled = prefilled;
    return;
  }
  finishSearch('reformulated');
  if (query.length < 2) return;
  attempt = { query, count, source, vegOnly: state.vegOnly, started: performance.now(), prefilled };
}

function finishSearch(outcome, rank = 0) {
  if (!attempt) return;
  const { started, prefilled, ...event } = attempt;
  attempt = null;
  if (prefilled && (!outcome || outcome === 'reformulated')) return;
  // Edits during normal typing are one search, not failures on every prefix.
  if (outcome === 'reformulated' && event.source !== 'chip' && performance.now() - started < 900) return;
  if (event.source !== 'place') noteFeedbackEngagement('search', event.query);
  state.live?.trackSearchOutcome({ ...event, rank, outcome: outcome || (event.count ? 'abandoned' : 'miss') });
}

function openSearch(tab = 'ideas', query = '', course = '', source = 'typed') {
  if (!state.engine) return;
  closePlaceDrawer();
  closeSavedDrawer();
  setMoreMenuOpen(false);
  state.searchTab = tab;
  state.canvas?.setPaused?.(true);
  updateQuery(query, source, course, source === 'typed' && Boolean(query));
  const focusInput = tab === 'all' || !window.matchMedia('(pointer: coarse)').matches;
  openDialog(els.searchBackdrop, focusInput ? els.searchInput : els.searchTabs[0]);
  if (focusInput) els.searchInput.select();
  audio.tick(1.06);
}

function closeSearch() {
  if (els.searchBackdrop.hidden) return;
  finishSearch(searchInputTimer ? 'reformulated' : undefined);
  clearTimeout(searchInputTimer);
  searchInputTimer = 0;
  closeDialog(els.searchBackdrop);
  state.canvas?.setPaused?.(false);
}

function updateQuery(query, source, course = '', prefilled = false) {
  clearTimeout(searchInputTimer);
  searchInputTimer = 0;
  state.searchQuery = query;
  state.searchSource = source;
  state.searchCourse = course;
  state.searchLimit = SEARCH_PAGE;
  state.searchIdx = 0;
  if (query) state.searchTab = 'all';
  if (els.searchInput.value !== query) els.searchInput.value = query;
  syncSearchTabs();
  const q = query.trim();
  state.searchCatalog = q ? state.engine.searchCatalog(q, { vegetarianOnly: state.vegOnly, course }) : null;
  recordSearch(q, state.searchCatalog?.hits.length || 0, source, prefilled);
  els.searchResults.scrollTop = 0;
  renderSearchBody();
}

function selectSearchDish(index) {
  const dish = state.searchResults[index];
  if (!dish) return;
  previousSelection = state.searchQuery.trim();
  finishSearch('selected', index + 1);
  closeSearch();
  dismissPrompt();
  commitTransition(dish, {
    viaForce: dish.kitchenName.toUpperCase(), viaSummary: cleanCulinaryNote(dish),
    showLastMove: true, animateOrigin: true,
  });
}

function setDiscoveryResults(query, course, hits) {
  const counts = new Map();
  const continents = new Map();
  for (const hit of hits) counts.set(hit.countryId, (counts.get(hit.countryId) || 0) + 1);
  for (const [id, count] of counts) {
    const continent = getCountryById(id).continent;
    continents.set(continent, (continents.get(continent) || 0) + count);
  }
  state.discovery = { query, course, counts, continents, hits };
  state.canvas.setDiscoveryCounts(counts);
  state.globeNavLevel = 'world';
  state.globeContinentId = null;
  state.globeCountryId = null;
  setGlobeBrowseMode(true, { silent: true });
}

function showDiscovery() {
  finishSearch('browse');
  closeSearch();
  if (state.plane !== 'globe') setPlane('globe');
  dismissPrompt();
  clearComparedTargets({ silent: true });
  dismissFeedbackNudge({ persist: false });
  state.canvas.globe.resetWorld();
  syncZoomReadout();
  setDiscoveryResults(state.searchQuery.trim(), state.searchCourse, state.searchCatalog.hits);
  els.globeRouteBar.querySelector('[data-route-action="edit-search"]').focus({ preventScroll: true });
}

function clearDiscovery() {
  if (!state.discovery) return;
  state.discovery = null;
  state.canvas.setDiscoveryCounts(null);
  setGlobeBrowseMode(false, { silent: true });
}

function syncSearchTabs() {
  for (const btn of els.searchTabs) {
    const active = btn.dataset.searchTab === state.searchTab;
    btn.tabIndex = active ? 0 : -1;
    if (active) els.searchResults.setAttribute('aria-labelledby', btn.id);
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-selected', String(active));
  }
}

function renderSearchRow(d, selected = false, reason = '') {
  const place = getDishPlace(d);
  const flagHtml = renderFlagHtml(place.flag, place.iso2, 'sm');
  return `
    <button class="search-row ${selected ? 'is-selected' : ''}" data-search-id="${d.id}" type="button">
      <span>
        <div class="search-row-title">${esc(d.name)}</div>
        <div class="search-row-sub">${flagHtml} ${esc(d.countryName && d.countryName !== d.kitchenName ? `${d.countryName} · ${d.kitchenName}` : d.kitchenName)} · ${esc(d.format)}${d.cookMinutes ? ` · ${d.cookMinutes}m` : ''}</div>
        ${reason ? `<div class="search-reason">${esc(reason)}</div>` : ''}
      </span>
      <span class="search-row-cta">SELECT ↵</span>
    </button>`;
}

function queryChips(terms) {
  return `<div class="quick-chips-bar">${terms.map(q => `<button class="quick-chip" data-quick-query="${esc(q)}" type="button">${esc(q)}</button>`).join('')}</div>`;
}

function emptyResults(q, constrained) {
  const tokens = q.split(/\s+/);
  // A bare dish name can broaden a filtered query to unrestricted variants.
  const parts = constrained ? [] : tokens.filter(t => t.length >= 3).slice(0, 3);
  if (parts.length && tokens.length > 2) parts.unshift(tokens.slice(0, -1).join(' '));
  const alternatives = constrained ? [] : state.searchCatalog.suggestions || [];
  const related = new Set(alternatives.map(h => state.engine.getDish(h.id).name));
  for (const part of parts) {
    if (alternatives.length) break;
    if (part === q) continue;
    for (const dish of state.engine.searchDishes(part, { vegetarianOnly: state.vegOnly, limit: 2, literal: true })) {
      if (dish.name.length <= 44) related.add(dish.name);
    }
    if (related.size >= 4) break;
  }
  return `<p class="spec-blurb">No matching dishes${state.vegOnly ? ' with Veg on' : ''}.</p>
    ${related.size ? `<div class="ideas-section-head">${alternatives.length ? 'LOCAL ALTERNATIVES' : 'RELATED DISHES'}</div>${queryChips([...related])}` : ''}
    <div class="quick-chips-bar">
      ${state.vegOnly ? '<button class="quick-chip" data-action="clear-veg" type="button">Remove Veg filter</button>' : ''}
      <button class="quick-chip" data-action="request" type="button">Request this dish</button>
    </div>`;
}

function renderSearchBody() {
  const catalog = state.searchCatalog;
  const q = state.searchQuery.trim();
  if (!catalog) {
    if (!state.curatedIdeas.length) state.curatedIdeas = sampleDiverseDishes(8, getCurrentDish()?.id);
    state.searchResults = state.curatedIdeas;
    els.searchStatus.textContent = `${state.searchResults.length} starting points`;
    const chips = state.trendingChips?.length ? state.trendingChips : QUICK_SEARCH_CHIPS;
    els.searchResults.innerHTML = (state.searchTab === 'all' ? `
      <div class="ideas-section-head">${state.trendingChips?.length ? 'TRENDING' : 'POPULAR SEARCHES'}</div>
      ${queryChips(chips)}
      <div class="ideas-section-head">EXPLORE THE GLOBE</div>
      ${queryChips(DISCOVERY_CHIPS)}` : '') + `
      <div class="ideas-section-head">STARTING POINTS
        <button class="modal-close" data-action="shuffle-ideas" type="button">SHUFFLE ↻</button>
      </div>${state.curatedIdeas.map((d, i) => renderSearchRow(d, i === state.searchIdx)).join('')}`;
    return;
  }

  const { hits, countryId, vegan } = catalog;
  const visible = hits.slice(0, state.searchLimit);
  state.searchResults = visible.map(h => state.engine.getDish(h.id));
  const constrained = vegan || /\b(vegan|vegetarian)\b/i.test(q.normalize('NFD').replace(/\p{M}/gu, '')) || Boolean(state.searchCourse);
  const country = !constrained && !catalog.streetFood && countryId && getCountryById(countryId);
  const canCompare = country && getCurrentDish() && getCurrentDish().countryId !== countryId;
  const countryIds = new Set();
  for (const hit of hits) countryIds.add(hit.countryId);
  const countries = countryIds.size;
  const count = `${visible.length} of ${hits.length} ${hits.length === 1 ? 'dish' : 'dishes'}${state.vegOnly ? ' · Veg' : ''}`;
  els.searchStatus.textContent = hits.length
    ? `${count}. ${state.searchResults[state.searchIdx].name} highlighted. Use up and down arrows, Enter to choose.`
    : 'No matching dishes';
  const filter = (label, course) => `<button class="quick-chip" data-course="${course}" aria-pressed="${state.searchCourse === course}" type="button">${label}</button>`;
  els.searchResults.innerHTML = `
    ${country ? `<div class="quick-chips-bar">
      <button class="quick-chip" data-country-action="browse" type="button">Browse ${esc(country.name)}</button>
      ${canCompare ? `<button class="quick-chip" data-country-action="compare" type="button">Compare with ${esc(country.name)}</button>` : ''}
    </div>` : ''}
    ${vegan ? '<p class="spec-blurb">Plant-based suggestions from listed ingredients. Recipes vary; check before ordering.</p>' : ''}
    ${hits.length > SEARCH_PAGE || state.searchCourse || countries > 1 ? `<div class="quick-chips-bar">
      ${filter('All', '')}${filter('Sweet', 'sweet')}${filter('Savory', 'savory')}
      ${countries > 1 ? `<button type="button" class="quick-chip map-action" data-action="map">View on globe · ${countries}</button>` : ''}
    </div>` : ''}
    ${!hits.length ? emptyResults(q, constrained) : `
      <div class="ideas-section-head">${count.toUpperCase()}</div>
      ${visible.map((h, i) => renderSearchRow(state.searchResults[i], i === state.searchIdx, h.reason)).join('')}
      ${hits.length > visible.length ? '<button type="button" class="quick-chip more-results" data-action="more">Show more dishes</button>' : ''}`}`;
}

// ==========================================================================
// Saved Drawer
// ==========================================================================
function syncSavedBadge() {
  const total = state.savedIds.length + state.savedPlaces.length;
  els.savedBadge.textContent = String(total);
  els.savedBadge.classList.toggle('has-items', total > 0);
}

function toggleSaveDish(dishId) {
  const idx = state.savedIds.indexOf(dishId);
  if (idx >= 0) {
    state.savedIds.splice(idx, 1);
    audio.tick(0.92);
  } else {
    state.savedIds.unshift(dishId);
    audio.warmChime();
    state.live?.trackDishSave(state.engine?.getDish?.(dishId));
  }
  persistSaved();
  syncSavedBadge();
  if (state.activeSpecDishId === dishId) {
    const saveBtn = els.specActions?.querySelector('[data-action="spec-toggle-save"]');
    if (saveBtn) {
      saveBtn.textContent = state.savedIds.includes(dishId) ? 'SAVED ✓' : 'SAVE';
    } else {
      openSpecSheet(state.engine.getDish(dishId));
    }
  }
  if (!els.savedBackdrop.hidden) renderSavedDrawer();
  if (!els.placeBackdrop.hidden) renderPlaceDrawer();
}

function openSavedDrawer() {
  closePlaceDrawer();
  renderSavedDrawer();
  els.savedBackdrop.hidden = false;
  audio.tick(1.04);
}

function closeSavedDrawer() {
  els.savedBackdrop.hidden = true;
  if (els.savedDrawer) {
    els.savedDrawer.style.transform = '';
    els.savedDrawer.style.transition = '';
  }
}

// ==========================================================================
// Country / City Dishes Drawer (opens when tapping any country or city pin!)
// Cleanly separates "Explore Dishes" (default) from "Translate Here" (opt-in)
// ==========================================================================
const placeState = {
  target: null,       // { type: 'country'|'kitchen', id, country, kitchen }
  activeSubId: 'all', // 'all' | kitchenId
  mode: 'explore',    // 'explore' | 'translate'
  query: '',
  openedAt: 0,
  matchedDishId: null,
};

function openPlaceDrawer(target, { mode = 'explore' } = {}) {
  if (!target || !state.engine) return;
  closeSavedDrawer();
  closeSearch();
  placeState.target = target;
  placeState.activeSubId = target.type === 'kitchen' ? target.id : 'all';
  placeState.mode = mode === 'translate' ? 'translate' : 'explore';
  placeState.limit = PLACE_PAGE;
  placeState.query = state.discovery?.query || '';
  placeState.openedAt = performance.now();
  els.placeFilterInput.value = placeState.query;
  renderPlaceDrawer();
  openDialog(els.placeBackdrop, els.placeClose);
  if (els.placeBody) els.placeBody.scrollTop = 0;
  if (els.placeTranslatePanel) els.placeTranslatePanel.scrollTop = 0;
  audio.tick(1.06);
  noteFeedbackEngagement('explore');
}

function closePlaceDrawer() {
  if (attempt?.source === 'place') finishSearch(placeFilterTimer ? 'reformulated' : undefined);
  clearTimeout(placeFilterTimer);
  placeFilterTimer = 0;
  closeDialog(els.placeBackdrop);
  if (els.placeDrawer) {
    els.placeDrawer.style.transform = '';
    els.placeDrawer.style.transition = '';
  }
  placeState.target = null;
  placeState.matchedDishId = null;
}

function getPlaceDishes() {
  const t = placeState.target;
  if (!t || !state.engine) return { dishes: [], totalInPlace: 0 };
  const q = placeState.query.trim();
  const veg = state.vegOnly;

  const scope = getActivePlaceScope();
  const countryId = scope.country?.id || scope.id;
  const kitchenId = scope.type === 'kitchen' ? scope.id : null;
  let hits;
  if (state.discovery && q === state.discovery.query) {
    hits = state.discovery.hits.filter(h => h.countryId === countryId && (!kitchenId || state.engine.getDish(h.id).kitchenId === kitchenId));
  } else {
    hits = state.engine.searchCatalog(q, { kitchenId, countryId, vegetarianOnly: veg }).hits;
  }
  const dishes = hits.slice(0, placeState.limit).map(h => state.engine.getDish(h.id));
  return { dishes, totalInPlace: hits.length };
}

function getActivePlaceScope() {
  const t = placeState.target;
  if (!t) return null;
  if (placeState.activeSubId !== 'all') {
    const kitchen = state.engine?.getKitchen?.(placeState.activeSubId) || t.kitchen || null;
    const country = kitchen ? getCountryById(kitchen.countryId) : t.country || null;
    return { type: 'kitchen', id: placeState.activeSubId, kitchen, country };
  }
  return {
    type: t.type,
    id: t.id,
    country: t.country || (t.kitchen ? getCountryById(t.kitchen.countryId) : null),
    kitchen: t.kitchen || null,
  };
}

function renderPlaceDrawer() {
  const t = placeState.target;
  if (!t || !state.engine) return;

  const country = t.country || (t.kitchen ? getCountryById(t.kitchen.countryId) : null);
  const flag = country?.flag || t.kitchen?.flag || '';
  const iso2 = country?.iso2 || t.kitchen?.iso2 || '';
  const flagHtml = renderFlagHtml(flag, iso2, 'md');
  const isMultiCountry = t.type === 'country' && country?.childIds?.length > 0;
  const activeScope = getActivePlaceScope();

  const kitchenName = t.kitchen?.name || t.id;
  const countryLabel = country?.shortName || country?.name || '';
  const showCountrySuffix =
    Boolean(countryLabel) &&
    kitchenName.toLowerCase() !== countryLabel.toLowerCase() &&
    kitchenName.toLowerCase() !== (country?.name || '').toLowerCase();
  const title =
    t.type === 'kitchen'
      ? `${kitchenName}${showCountrySuffix ? ` · ${countryLabel}` : ''}`
      : (country?.name || t.id);

  els.placeKicker.innerHTML = `${flagHtml} <span class="place-kicker-text">${esc(title.toUpperCase())}</span>`;
  els.placeZoomBtn.hidden = !isMultiCountry;

  if (els.placeSaveBtn && activeScope) {
    const placeSaved = isPlaceSaved(activeScope.type, activeScope.id);
    els.placeSaveBtn.innerHTML = `<span class="place-save-ico" aria-hidden="true">${placeSaved ? '♥' : '♡'}</span><span class="place-save-lbl">${placeSaved ? 'SAVED' : 'SAVE'}</span>`;
    els.placeSaveBtn.classList.toggle('is-saved', placeSaved);
    els.placeSaveBtn.setAttribute('aria-pressed', String(placeSaved));
    els.placeSaveBtn.title = placeSaved ? 'Remove from Saved' : 'Save this place';
  }

  if (isMultiCountry) {
    const kids = country.childIds.map((id) => state.engine.getKitchen(id)).filter(Boolean);
    els.placeSubregions.hidden = false;
    els.placeSubregions.innerHTML =
      `<button class="place-sub-chip${placeState.activeSubId === 'all' ? ' is-active' : ''}" aria-pressed="${placeState.activeSubId === 'all'}" data-place-sub="all" type="button">All (${kids.length})</button>` +
      kids
        .map(
          (k) =>
            `<button class="place-sub-chip${placeState.activeSubId === k.id ? ' is-active' : ''}" aria-pressed="${placeState.activeSubId === k.id}" data-place-sub="${esc(k.id)}" type="button">${esc(k.shortName || k.name)}</button>`
        )
        .join('');
  } else {
    els.placeSubregions.hidden = true;
    els.placeSubregions.innerHTML = '';
  }

  const { dishes, totalInPlace } = getPlaceDishes();
  placeState.visible = dishes;
  placeState.total = totalInPlace;
  if (attempt?.source === 'place' && attempt.query === placeState.query) attempt.count = totalInPlace;
  const activeSubKitchen = placeState.activeSubId !== 'all' ? state.engine.getKitchen(placeState.activeSubId) : null;
  const scopeLabel = activeSubKitchen ? activeSubKitchen.shortName || activeSubKitchen.name : (country?.shortName || country?.name || t.id);

  // Separate opt-in "Translate Here" tab when user has an active dish from another place
  const originDish = getCurrentDish();
  const originPlace = getDishPlace(originDish);
  const sameScope =
    state.globeBrowseMode ||
    !originDish ||
    !activeScope ||
    (activeScope.type === 'kitchen' && originDish.kitchenId === activeScope.id) ||
    (activeScope.type === 'country' && originPlace.countryId === activeScope.id);
  const translatePreview = !sameScope ? transformToGlobeTarget(originDish.id, activeScope, { limit: 4 }) : null;
  const matchedDish = translatePreview?.primary?.dish || null;
  const canTranslate = Boolean(matchedDish);

  if (!canTranslate && placeState.mode === 'translate') {
    placeState.mode = 'explore';
  }

  if (els.placeModeTabs) {
    els.placeModeTabs.hidden = !canTranslate;
    if (canTranslate) {
      const isExplore = placeState.mode === 'explore';
      if (els.placeTabExplore) {
        els.placeTabExplore.textContent = `Dishes (${totalInPlace.toLocaleString()})`;
        els.placeTabExplore.classList.toggle('is-active', isExplore);
        els.placeTabExplore.setAttribute('aria-selected', String(isExplore));
      }
      if (els.placeTabTranslate) {
        els.placeTabTranslate.classList.toggle('is-active', !isExplore);
        els.placeTabTranslate.setAttribute('aria-selected', String(!isExplore));
      }
      if (els.placeTabTranslateLbl) {
        els.placeTabTranslateLbl.textContent = `Similar Dish`;
      }
    }
  }

  const isTranslateTab = canTranslate && placeState.mode === 'translate';
  placeState.matchedDishId = isTranslateTab && matchedDish ? matchedDish.id : null;
  if (els.placeFilterRow) els.placeFilterRow.hidden = isTranslateTab;
  if (els.placeBody) els.placeBody.hidden = isTranslateTab;
  if (els.placeTranslatePanel) els.placeTranslatePanel.hidden = !isTranslateTab;

  els.placeFilterInput.placeholder = `Filter ${scopeLabel} dishes…`;
  els.placeFilterInput.setAttribute('aria-label', `Filter ${scopeLabel} dishes`);
  els.placeMeta.textContent = isTranslateTab
    ? `SIMILAR TO ${originDish.name.toUpperCase()} IN ${scopeLabel.toUpperCase()}`
    : `${dishes.length < totalInPlace ? `${dishes.length} OF ` : ''}${totalInPlace.toLocaleString()} ${totalInPlace === 1 ? 'DISH' : 'DISHES'} · ${scopeLabel.toUpperCase()}${state.vegOnly ? ' · VEG' : ''}`;

  if (isTranslateTab && els.placeTranslatePanel && matchedDish) {
    const oFlag = renderFlagHtml(originPlace.flag, originPlace.iso2, 'sm');
    const mPlace = getDishPlace(matchedDish);
    const mFlag = renderFlagHtml(mPlace.flag, mPlace.iso2, 'sm');
    const matchSaved = state.savedIds.includes(matchedDish.id);
    const rel = translatePreview.relation || state.engine.getDishRelation?.(originDish.id, matchedDish.id);
    const alts = (translatePreview.alternatives || [])
      .map((a) => a?.dish || a)
      .filter((d) => d && d.id !== matchedDish.id)
      .slice(0, 3);

    els.placeTranslatePanel.innerHTML = `
      <div class="ptrans-card">
        <div class="ptrans-eyebrow">MOST SIMILAR IN ${esc(scopeLabel.toUpperCase())}</div>
        <div class="ptrans-route">
          <span class="ptrans-route-from">${oFlag}<span>${esc(originDish.name)}</span></span>
          <span class="ptrans-route-arrow" aria-hidden="true">≈</span>
          <span class="ptrans-route-to">${mFlag}<span>${esc(matchedDish.name)}</span></span>
        </div>
        ${renderDishPhotoFigureHtml(matchedDish, { compact: true })}
        <p class="ptrans-blurb">${esc(cleanCulinaryNote(matchedDish))}</p>
        ${rel ? `
          <div class="ptrans-bridge">
            ${rel.kinshipLabel ? `<div class="ptrans-bridge-row"><span class="ptrans-bk">MATCH</span><span>${esc(rel.kinshipLabel)}</span></div>` : ''}
            ${rel.whatStays?.length ? `<div class="ptrans-bridge-row"><span class="ptrans-bk">SHARED</span><span>${esc(rel.whatStays.join(' · '))}</span></div>` : ''}
            ${rel.leaving?.length ? `<div class="ptrans-bridge-row"><span class="ptrans-bk out">IN YOURS</span><span style="text-transform:capitalize">${esc(rel.leaving.join(', '))}</span></div>` : ''}
            ${rel.arriving?.length ? `<div class="ptrans-bridge-row"><span class="ptrans-bk in">LOCAL TWIST</span><span style="text-transform:capitalize">${esc(rel.arriving.join(', '))}</span></div>` : ''}
          </div>
        ` : ''}
        <div class="ptrans-cta-row">
          <button class="ptrans-primary-btn" data-place-translate-select="${matchedDish.id}" type="button">Jump Here</button>
          <button class="place-info-btn" data-place-info-dish="${matchedDish.id}" type="button" title="Dish details" aria-label="Details for ${esc(matchedDish.name)}">i</button>
          <button class="place-save-btn${matchSaved ? ' is-saved' : ''}" data-place-save-dish="${matchedDish.id}" type="button" aria-pressed="${matchSaved}" title="${matchSaved ? 'Unsave dish' : 'Save dish'}" aria-label="${matchSaved ? 'Unsave' : 'Save'} ${esc(matchedDish.name)}">${matchSaved ? '♥' : '♡'}</button>
        </div>
      </div>
      ${alts.length ? `
        <div class="ptrans-alts-head">MORE SIMILAR DISHES IN ${esc(scopeLabel.toUpperCase())}</div>
        <div class="ptrans-alts-list">
          ${alts
            .map((d) => {
              const dSaved = state.savedIds.includes(d.id);
              const sub = [d.shortKitchenName || d.kitchenName, d.format, d.cookMinutes ? `${d.cookMinutes}m` : ''].filter(Boolean).join(' · ');
              return `
                <div class="place-row">
                  <button class="place-row-main" data-place-translate-alt="${d.id}" type="button">
                    <span class="place-row-copy">
                      <span class="search-row-title">${esc(d.name)}</span>
                      <span class="search-row-sub">${esc(sub)}</span>
                    </span>
                    <span class="search-row-cta">JUMP</span>
                  </button>
                  <button class="place-info-btn" data-place-info-dish="${d.id}" type="button" title="Dish details" aria-label="Details for ${esc(d.name)}">i</button>
                  <button class="place-save-btn${dSaved ? ' is-saved' : ''}" data-place-save-dish="${d.id}" type="button" aria-pressed="${dSaved}" title="${dSaved ? 'Unsave dish' : 'Save dish'}" aria-label="${dSaved ? 'Unsave' : 'Save'} ${esc(d.name)}">${dSaved ? '♥' : '♡'}</button>
                </div>`;
            })
            .join('')}
        </div>
      ` : ''}
    `;
    hydrateDishMedia(els.placeTranslatePanel);
    return;
  }

  if (!dishes.length) {
    els.placeBody.innerHTML = `<div class="spec-blurb">No matching dishes in ${esc(scopeLabel)}${state.vegOnly ? ' (Veg filter is on)' : ''}.</div>
      ${placeState.query ? '<button class="quick-chip" type="button" data-place-clear>Clear filter</button>' : ''}`;
    return;
  }

  const curId = originDish?.id;
  els.placeBody.innerHTML = dishes
    .map((d) => {
      const isCur = d.id === curId;
      const isSaved = state.savedIds.includes(d.id);
      const metaParts = [d.shortKitchenName || d.kitchenName, d.format];
      if (d.cookMinutes) metaParts.push(`${d.cookMinutes}m`);
      return `
        <div class="place-row${isCur ? ' is-selected' : ''}">
          <button class="place-row-main" data-place-dish-id="${d.id}" type="button">
            <span class="place-row-copy">
              <span class="search-row-title">${esc(d.name)}</span>
              <span class="search-row-sub">${esc(metaParts.join(' · '))}</span>
            </span>
            <span class="search-row-cta">${isCur ? 'CURRENT' : 'USE'}</span>
          </button>
          <button class="place-info-btn" data-place-info-dish="${d.id}" type="button" title="Dish details" aria-label="Details for ${esc(d.name)}">i</button>
          <button class="place-save-btn${isSaved ? ' is-saved' : ''}" data-place-save-dish="${d.id}" type="button" aria-pressed="${isSaved}" title="${isSaved ? 'Unsave dish' : 'Save dish'}" aria-label="${isSaved ? 'Unsave' : 'Save'} ${esc(d.name)}">${isSaved ? '♥' : '♡'}</button>
        </div>`;
    })
    .join('') + (totalInPlace > dishes.length ? '<button class="quick-chip more-results" type="button" data-place-more>Show more dishes</button>' : '');
}

function renderSavedDrawer() {
  const hasPlaces = state.savedPlaces.length > 0;
  const hasDishes = state.savedIds.length > 0;
  els.savedClear.hidden = !hasPlaces && !hasDishes;
  if (!hasPlaces && !hasDishes) {
    els.savedBody.innerHTML = `<div class="spec-blurb" style="padding:18px 6px">No saved places or dishes yet. Click any country on the globe or open dish details to save them here.</div>`;
    return;
  }

  const parts = [];
  if (hasPlaces) {
    const placeRows = state.savedPlaces
      .map((p) => {
        if (p.type === 'country') {
          const c = getCountryById(p.id);
          if (!c) return '';
          const flagHtml = renderFlagHtml(c.flag, c.iso2, 'sm');
          const sub = c.childIds?.length ? `${c.childIds.length} regions · ${c.dishCount || 0} dishes` : `${c.dishCount || 0} dishes`;
          return `
            <div class="place-row">
              <button class="place-row-main" data-saved-place-type="country" data-saved-place-id="${esc(c.id)}" type="button">
                <span class="place-row-copy">
                  <span class="search-row-title">${flagHtml} ${esc(c.name)}</span>
                  <span class="search-row-sub">${esc(sub)}</span>
                </span>
                <span class="search-row-cta">OPEN ↵</span>
              </button>
              <button class="place-save-btn is-saved" data-unsave-place-type="country" data-unsave-place-id="${esc(c.id)}" type="button" title="Remove saved place" aria-label="Remove ${esc(c.name)}">×</button>
            </div>`;
        }
        const k = state.engine.getKitchen(p.id);
        if (!k) return '';
        const c = getCountryById(k.countryId);
        const flagHtml = renderFlagHtml(c?.flag || k.flag || '', c?.iso2 || k.iso2 || '', 'sm');
        const sub = `${c?.name ? `${c.name} · ` : ''}${k.dishCount || 0} dishes`;
        return `
          <div class="place-row">
            <button class="place-row-main" data-saved-place-type="kitchen" data-saved-place-id="${esc(k.id)}" type="button">
              <span class="place-row-copy">
                <span class="search-row-title">${flagHtml} ${esc(k.name)}</span>
                <span class="search-row-sub">${esc(sub)}</span>
              </span>
              <span class="search-row-cta">OPEN ↵</span>
            </button>
            <button class="place-save-btn is-saved" data-unsave-place-type="kitchen" data-unsave-place-id="${esc(k.id)}" type="button" title="Remove saved region" aria-label="Remove ${esc(k.name)}">×</button>
          </div>`;
      })
      .filter(Boolean)
      .join('');
    if (placeRows) {
      parts.push(`<div class="saved-section-hdr">SAVED PLACES (${state.savedPlaces.length})</div>${placeRows}`);
    }
  }

  if (hasDishes) {
    const dishes = state.savedIds.map((id) => state.engine.getDish(id)).filter(Boolean);
    const dishRows = dishes
      .map((d) => {
        const place = getDishPlace(d);
        const flagHtml = renderFlagHtml(place.flag, place.iso2, 'sm');
        return `
          <div class="place-row">
            <button class="place-row-main" data-saved-id="${d.id}" type="button">
              <span class="place-row-copy">
                <span class="search-row-title">${esc(d.name)}</span>
                <span class="search-row-sub">${flagHtml} ${esc(d.kitchenName)} · ${esc(d.format)}</span>
              </span>
              <span class="search-row-cta">SELECT ↵</span>
            </button>
            <button class="place-save-btn is-saved" data-unsave-dish-id="${d.id}" type="button" title="Remove saved dish" aria-label="Remove ${esc(d.name)}">×</button>
          </div>`;
      })
      .join('');
    if (dishRows) {
      parts.push(`<div class="saved-section-hdr">SAVED DISHES (${dishes.length})</div>${dishRows}`);
    }
  }

  els.savedBody.innerHTML = parts.join('');
}

// ==========================================================================
// Property-Native Gesture Controller:
// - Globe: Drag from Origin Pin OR Origin Callout Card -> geodesic arrow; drag open Earth -> spin;
//          1-tap Country/City -> translate immediately; double-tap multi-region Country -> zoom to cities;
//          desktop hover -> 0ms cached Destination Callout preview!
// - Palate: rAF-coalesced drag + progressive touch lift + bold MIT polar vector!
// - Craft: Drag or 1-tap any (Time, Craft) cell!
// ==========================================================================
function bindPullInteractions() {
  let activePointerId = null;
  let pointerType = 'mouse';
  let downX = 0;
  let downY = 0;
  let dragOriginX = 0;
  let dragOriginY = 0;
  let lastX = 0;
  let lastY = 0;
  let moved = false;
  let startedOnOrigin = false;
  let startedOnOriginClose = false;
  let hasEnteredInterior = true;
  let mode = 'pull'; // 'pull' | 'spin' | 'pinch'
  let lastTapCountryId = null;
  let lastTapTs = 0;
  let lastPullDistPx = 0;
  let suppressGhostClickUntil = 0;

  // Shield against mobile touch synthetic compatibility click firing right after pointerup opens a sheet/modal
  document.addEventListener(
    'click',
    (ev) => {
      if (performance.now() < suppressGhostClickUntil) {
        ev.preventDefault();
        ev.stopPropagation();
        ev.stopImmediatePropagation();
      }
    },
    true
  );

  const activeTouches = new Map();
  let lastPinchDist = 0;
  let lastPinchMidX = 0;
  let lastPinchMidY = 0;

  const pointerToTip = (clientX, clientY, pType) => {
    const { cx, cy, maxR } = state.canvas.getGeometry();
    const refX = startedOnOrigin ? dragOriginX : cx;
    const refY = startedOnOrigin ? dragOriginY : cy;
    const rawDxPx = clientX - refX;
    const rawDyPx = clientY - refY;
    const rawDistPx = Math.hypot(rawDxPx, rawDyPx);
    const rawFingerR = maxR > 0 ? rawDistPx / maxR : 0;

    if (pType !== 'touch' || state.plane === 'craft') {
      return { tx: clientX, ty: clientY, rawFingerR, rawDistPx };
    }

    const topSafe = getTopSafeY();
    const distFrac = Math.max(0, Math.min(1, (rawDistPx - 16) / 60));
    const downFrac = Math.max(0, Math.min(1, rawDyPx / 52));
    const maxLift = 42 - 26 * downFrac;
    const topEase = Math.max(0, Math.min(1, (clientY - topSafe) / 72));
    const lift = maxLift * distFrac * (0.3 + 0.7 * topEase);
    let ty = Math.max(topSafe, clientY - lift);
    if (state.plane === 'palate' && rawDyPx > 14) {
      ty = Math.max(refY + 8, ty);
    }
    return { tx: clientX, ty, rawFingerR, rawDistPx };
  };

  const startDrag = (e, fromOrigin = false, { fromRouteBar = false } = {}) => {
    if (e.button && e.button !== 0) return;

    if (e.pointerType === 'touch') {
      activeTouches.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (state.plane === 'globe' && activeTouches.size === 2) {
        if (state.isPulling) {
          state.isPulling = false;
          state.inCancelZone = false;
          state.liveResult = null;
          state.activeTarget = null;
          state.canvas.clearPull();
          renderGlobeRouteBar();
        }
        mode = 'pinch';
        activePointerId = null;
        dismissPrompt();
        const pts = [...activeTouches.values()];
        lastPinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
        lastPinchMidX = (pts[0].x + pts[1].x) * 0.5;
        lastPinchMidY = (pts[0].y + pts[1].y) * 0.5;
        return;
      }
    }

    clearHoverPreview();
    const geom = state.canvas.getGeometry();
    activePointerId = e.pointerId;
    pointerType = e.pointerType || 'mouse';
    downX = e.clientX;
    downY = e.clientY;
    dragOriginX = fromOrigin ? e.clientX : geom.cx;
    dragOriginY = fromOrigin ? e.clientY : geom.cy;
    lastX = e.clientX;
    lastY = e.clientY;
    moved = false;
    lastPullDistPx = 0;
    startedOnOrigin = fromOrigin;
    startedOnOriginClose = false;
    hasEnteredInterior = !fromRouteBar;

    // On Globe: dragging ALWAYS rotates the Earth smoothly (zero clunky arrow-dragging!).
    // Tapping the Origin pin/card opens Origin details; tapping its × exits the selected dish;
    // tapping any country/region pins it to compare similar dishes!
    if (state.plane === 'globe' && !fromOrigin) {
      mode = 'spin';
      els.canvas.style.cursor = 'grabbing';
      if (!state.globeBrowseMode) {
        if (state.canvas.globe.hitTestOriginClose?.(e.clientX, e.clientY)) {
          startedOnOriginClose = true;
        } else {
          const handle = state.canvas.globe.lastOriginHandle;
          const origScreen = handle
            ? { x: handle.x, y: handle.y }
            : state.canvas.globe.lastOriginScreen?.visible
              ? { x: state.canvas.globe.lastOriginScreen.x, y: state.canvas.globe.lastOriginScreen.y }
              : null;
          const distToOrigin = origScreen ? Math.hypot(origScreen.x - e.clientX, origScreen.y - e.clientY) : Infinity;
          const cRect = state.canvas.globe.lastOriginCardRect;
          const pad = pointerType === 'touch' ? 4 : 6;
          const inOrigCard = Boolean(
            cRect &&
              e.clientX >= cRect.left - pad &&
              e.clientX <= cRect.right + pad &&
              e.clientY >= cRect.top - pad &&
              e.clientY <= cRect.bottom + pad
          );
          if (distToOrigin < 22 || inOrigCard) {
            startedOnOrigin = true;
          }
        }
      }
    } else if (state.plane === 'craft' && !fromOrigin && state.canvas.isPointOnCraftRuler(e.clientX, e.clientY)) {
      mode = 'craft-pan';
      els.canvas.style.cursor = 'grabbing';
    } else {
      mode = 'pull';
    }

    try {
      const captureTarget = fromRouteBar ? els.stage : e.currentTarget;
      captureTarget?.setPointerCapture?.(e.pointerId);
    } catch {}
  };

  els.stage.addEventListener('pointerdown', (e) => {
    if (e.target !== els.canvas) return;
    startDrag(e, false);
  });

  els.originNode.addEventListener('pointerdown', (e) => {
    startDrag(e, true);
  });

  els.originNode.addEventListener('click', () => {
    if (performance.now() - state.lastOriginPointerOpenTs < 400) return;
    const dish = getCurrentDish();
    if (dish) openSpecSheet(dish);
    else openSearch('ideas');
  });

  let pendingMove = null;
  let moveRafId = 0;
  let edgeSpinRafId = 0;
  let edgeSpinLastTs = 0;
  let heldClientX = 0;
  let heldClientY = 0;

  const computeGlobeRimPush = (tx, ty) => {
    const geom = state.canvas.getGeometry();
    const curR = geom.R * state.canvas.globe.zoom;
    const dx = tx - geom.cx;
    const dy = ty - geom.cy;
    const dist = Math.hypot(dx, dy);
    const W = window.innerWidth;

    let pushX = 0;
    let pushY = 0;
    let rimAngle = null;

    // 1. Pointer pushed cleanly to/past the 3D globe perimeter rim (leave interior pins 100% still!)
    const rimStart = curR * 0.96;
    if (dist > rimStart && dist > 1) {
      const excess = Math.min(1.8, (dist - rimStart) / Math.max(36, curR * 0.24));
      const strength = 0.24 + excess;
      pushX += (dx / dist) * strength;
      pushY += (dy / dist) * strength;
      rimAngle = Math.atan2(dy, dx);
    }

    // 2. Only when the globe overflows a viewport edge (e.g. zoomed in), pushing into that edge pans smoothly
    const edgePadX = W < 768 ? 26 : 34;
    const topEdge = geom.topSafeY + 18;
    const botEdge = geom.bottomSafeY - 18;
    if (geom.cx - curR < edgePadX && tx < edgePadX) pushX -= (edgePadX - tx) / edgePadX;
    else if (geom.cx + curR > W - edgePadX && tx > W - edgePadX) pushX += (tx - (W - edgePadX)) / edgePadX;
    if (geom.cy - curR < topEdge && ty < topEdge) pushY -= (topEdge - ty) / 36;
    else if (geom.cy + curR > botEdge && ty > botEdge) pushY += (ty - botEdge) / 36;

    const mag = Math.hypot(pushX, pushY);
    if (mag < 0.04) return null;
    const baseSpeed = 62 / Math.max(0.55, state.canvas.globe.zoom);
    return {
      dLonPerSec: pushX * baseSpeed,
      dLatPerSec: -pushY * baseSpeed * 0.72,
      rimAngle: rimAngle !== null ? rimAngle : Math.atan2(pushY, pushX),
    };
  };

  const stopEdgeSpin = () => {
    if (edgeSpinRafId) {
      cancelAnimationFrame(edgeSpinRafId);
      edgeSpinRafId = 0;
    }
  };

  const runEdgeSpinTick = (now) => {
    edgeSpinRafId = 0;
    if (state.plane !== 'globe' || activePointerId === null || mode !== 'pull' || !moved) return;
    const dt = Math.min(0.05, Math.max(0.001, (now - edgeSpinLastTs) / 1000));
    edgeSpinLastTs = now;

    const { tx, ty, rawFingerR, rawDistPx } = pointerToTip(heldClientX, heldClientY, pointerType);
    const push = computeGlobeRimPush(tx, ty);
    if (!push) return;

    state.canvas.globe.autoRotateStep(push.dLonPerSec * dt, push.dLatPerSec * dt);
    const geom = state.canvas.getGeometry();
    const curOrigin = getCurrentDish();
    state.canvas.globe.updateProjections(
      geom.cx,
      geom.cy,
      geom.R * state.canvas.globe.zoom,
      curOrigin?.kitchenId,
      window.innerWidth,
      geom.topSafeY,
      geom.bottomSafeY
    );
    const { dx, dy } = state.canvas.screenToPull(tx, ty);
    evaluateGlobeOrPalatePull(dx, dy, { rawFingerR, rawDistPx, tipX: tx, tipY: ty, rimPushAngle: push.rimAngle });
    edgeSpinRafId = requestAnimationFrame(runEdgeSpinTick);
  };

  const ensureEdgeSpinLoop = (tx, ty) => {
    const push = computeGlobeRimPush(tx, ty);
    if (!push) {
      hasEnteredInterior = true;
      stopEdgeSpin();
      return null;
    }
    // Wait until a drag started on a docked rim/edge handle or route bar has pulled inward into the globe first
    if (!hasEnteredInterior) {
      stopEdgeSpin();
      return null;
    }
    if (!edgeSpinRafId) {
      edgeSpinLastTs = performance.now();
      edgeSpinRafId = requestAnimationFrame(runEdgeSpinTick);
    }
    return push.rimAngle;
  };

  const flushPendingMove = () => {
    moveRafId = 0;
    if (!pendingMove || activePointerId === null) return;
    const { clientX, clientY } = pendingMove;
    pendingMove = null;
    heldClientX = clientX;
    heldClientY = clientY;

    if (state.plane === 'globe' && mode === 'spin') {
      const dxPx = clientX - lastX;
      const dyPx = clientY - lastY;
      lastX = clientX;
      lastY = clientY;
      state.canvas.globe.spinBy(-dxPx * 0.28, dyPx * 0.24);
      return;
    }

    if (state.plane === 'craft' && mode === 'craft-pan') {
      const dxPx = clientX - lastX;
      lastX = clientX;
      lastY = clientY;
      const lay = state.canvas.getCraftLayout();
      if (lay.gridW > 0) {
        state.canvas.panCraftHorizon(-dxPx / lay.gridW, { immediate: true });
        syncCraftTimeReadout();
      }
      return;
    }

    const { tx, ty, rawFingerR, rawDistPx } = pointerToTip(clientX, clientY, pointerType);
    lastPullDistPx = rawDistPx;
    if (pointerType === 'touch') {
      state.canvas.setTouchFinger(true, clientX, clientY);
    }

    if (state.plane === 'craft') {
      evaluateCraftPull(tx, ty, { rawDistPx });
    } else if (state.plane === 'globe') {
      const rimPushAngle = ensureEdgeSpinLoop(tx, ty);
      const { dx, dy } = state.canvas.screenToPull(tx, ty);
      evaluateGlobeOrPalatePull(dx, dy, { rawFingerR, rawDistPx, tipX: tx, tipY: ty, rimPushAngle });
    } else {
      const { dx, dy } = state.canvas.screenToPull(tx, ty);
      evaluateGlobeOrPalatePull(dx, dy, { rawFingerR, rawDistPx, tipX: tx, tipY: ty });
    }
  };

  window.addEventListener('pointermove', (e) => {
    if (state.plane === 'globe' && activeTouches.has(e.pointerId)) {
      activeTouches.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (activeTouches.size === 2) {
        const pts = [...activeTouches.values()];
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        const midX = (pts[0].x + pts[1].x) * 0.5;
        const midY = (pts[0].y + pts[1].y) * 0.5;
        if (lastPinchDist > 10 && dist > 10) {
          const geom = state.canvas.getGeometry();
          state.canvas.globe.zoomAtPoint(dist / lastPinchDist, midX, midY, geom.cx, geom.cy, geom.R, {
            prevAnchorX: lastPinchMidX,
            prevAnchorY: lastPinchMidY,
            immediate: true,
          });
          syncZoomReadout({ userGesture: true });
        }
        lastPinchDist = dist;
        lastPinchMidX = midX;
        lastPinchMidY = midY;
        return;
      }
    }

    // Desktop idle hover preview on Globe & horizontal pan cursor on Method ruler
    if (activePointerId === null) {
      if (
        state.plane === 'globe' &&
        e.pointerType === 'mouse' &&
        e.target === els.canvas &&
        els.specBackdrop.hidden &&
        els.searchBackdrop.hidden &&
        els.savedBackdrop.hidden
      ) {
        updateGlobeHover(e.clientX, e.clientY);
      } else if (
        state.plane === 'craft' &&
        e.pointerType === 'mouse' &&
        e.target === els.canvas &&
        els.specBackdrop.hidden &&
        els.searchBackdrop.hidden &&
        els.savedBackdrop.hidden
      ) {
        els.canvas.style.cursor = state.canvas.isPointOnCraftRuler(e.clientX, e.clientY) ? 'ew-resize' : '';
      } else if (state.hoverTarget) {
        clearHoverPreview();
      }
      return;
    }

    if (e.pointerId !== activePointerId) return;
    const dist = Math.hypot(e.clientX - downX, e.clientY - downY);
    const moveThresh = pointerType === 'touch' ? 10 : startedOnOrigin && state.plane === 'globe' ? 4 : 7;
    if (dist > moveThresh) {
      moved = true;
      dismissPrompt();
    }
    if (!moved) return;

    // Immediate visual vector update on pointermove (0-frame lag on both Flavor AND Globe red-dot pull!)
    if (state.plane === 'palate') {
      const { tx, ty, rawFingerR } = pointerToTip(e.clientX, e.clientY, pointerType);
      const { dx, dy } = state.canvas.screenToPull(tx, ty);
      const effR = rawFingerR !== null ? rawFingerR : Math.hypot(dx, dy);
      state.canvas.setPull(dx, dy, { pulling: true, inCancelZone: effR < CANCEL_THRESHOLD });
      if (pointerType === 'touch') state.canvas.setTouchFinger(true, e.clientX, e.clientY);
    } else if (state.plane === 'globe' && mode === 'pull') {
      const { tx, ty, rawDistPx } = pointerToTip(e.clientX, e.clientY, pointerType);
      lastPullDistPx = rawDistPx;
      const { dx, dy } = state.canvas.screenToPull(tx, ty);
      const cancelPx = pointerType === 'touch' ? 28 : GLOBE_CANCEL_PX;
      state.canvas.setPull(dx, dy, {
        pulling: true,
        inCancelZone: rawDistPx < cancelPx,
        tipX: tx,
        tipY: ty,
        rimPushAngle: state.canvas.globeInst.rimPushAngle,
      });
      if (pointerType === 'touch') state.canvas.setTouchFinger(true, e.clientX, e.clientY);
    }

    pendingMove = { clientX: e.clientX, clientY: e.clientY };
    if (!moveRafId) {
      moveRafId = requestAnimationFrame(flushPendingMove);
    }
  });

  const endDrag = (e) => {
    els.canvas.style.cursor = '';
    stopEdgeSpin();
    if (moveRafId) {
      cancelAnimationFrame(moveRafId);
      moveRafId = 0;
    }
    if (pendingMove && activePointerId !== null && e.pointerId === activePointerId) {
      flushPendingMove();
    }
    pendingMove = null;
    stopEdgeSpin();
    if (activeTouches.has(e.pointerId)) {
      activeTouches.delete(e.pointerId);
      if (mode === 'pinch') {
        if (activeTouches.size === 1) {
          // Seamlessly hand off remaining finger to 1-finger globe pan without jumping or tapping
          lastPinchDist = 0;
          const [[remId, remPt]] = activeTouches.entries();
          activePointerId = remId;
          mode = 'spin';
          moved = true;
          startedOnOrigin = false;
          lastX = remPt.x;
          lastY = remPt.y;
          downX = remPt.x;
          downY = remPt.y;
        } else if (activeTouches.size === 0) {
          lastPinchDist = 0;
          state.canvas.globe.endSpin();
          syncZoomReadout({ userGesture: true });
          mode = 'pull';
        }
        return;
      }
    }
    if (activePointerId === null || e.pointerId !== activePointerId) return;
    activePointerId = null;

    if (startedOnOrigin) {
      state.lastOriginPointerOpenTs = performance.now();
    }

    if (!moved && startedOnOriginClose) {
      if (pointerType !== 'mouse') {
        suppressGhostClickUntil = performance.now() + 450;
      }
      clearSelectedDish();
      return;
    }

    if (!moved && startedOnOrigin) {
      if (pointerType !== 'mouse') {
        suppressGhostClickUntil = performance.now() + 450;
      }
      const dish = getCurrentDish();
      if (dish) openSpecSheet(dish);
      else openSearch('ideas');
      return;
    }

    if (!moved && !startedOnOrigin) {
      const origin = getCurrentDish();
      if (state.plane === 'globe') {
        // Clicking a pinned comparison callout card on the globe:
        // - Active card or × button deselects that country cleanly
        // - Faded background card focuses it (and clicking again deselects it)
        if (origin && !state.globeBrowseMode && state.comparedTargets.length > 0) {
          const cardHit = state.canvas.globe.hitTestCompareCard?.(e.clientX, e.clientY);
          if (cardHit) {
            if (pointerType !== 'mouse') {
              suppressGhostClickUntil = performance.now() + 450;
            }
            if (cardHit.isClose || cardHit.isActive) {
              removeComparedTarget(cardHit.key);
            } else {
              focusComparedTarget(cardHit.key, { collapseMobile: false });
            }
            return;
          }
        }

        const hitOriginId = (!origin || state.globeBrowseMode) ? null : origin.kitchenId;
        const hitMaxDist = pointerType === 'touch' ? 48 : 52;
        const hit = state.canvas.globe.findNearestTarget(e.clientX, e.clientY, hitOriginId, { maxDist: hitMaxDist });
        if (hit) {
          if (pointerType !== 'mouse') {
            suppressGhostClickUntil = performance.now() + 450;
          }
          const now = performance.now();
          const isDoubleTap =
            pointerType === 'mouse' && hit.type === 'country' && hit.id === lastTapCountryId && now - lastTapTs < 340;
          lastTapCountryId = hit.type === 'country' ? hit.id : null;
          lastTapTs = now;

          if (isDoubleTap && hit.country?.childIds?.length > 0) {
            // Double-click a multi-region country -> smoothly zoom in (~2.25x) to inspect its states & cities!
            state.programmaticZoomUntil = performance.now() + 900;
            state.globeNavLevel = 'country';
            state.globeContinentId = hit.country.continent || state.globeContinentId;
            state.globeCountryId = hit.country.id;
            state.canvas.globe.focusCountry(hit.country.id, { mobile: window.innerWidth < 768 });
            if (origin && !state.globeBrowseMode) {
              toggleCompareTarget(hit, { forceAdd: true });
            }
            renderGlobeNavBar();
            syncZoomReadout();
            audio.tick(1.12);
          } else if (!origin || state.globeBrowseMode) {
            // No dish chosen yet or Browse mode -> open the country or region's full Dishes drawer!
            openPlaceDrawer(hit, { mode: 'explore' });
          } else {
            // Compare mode -> tap any country/region to pin/unpin its similar dish for side-by-side comparison!
            toggleCompareTarget(hit);
          }
        } else if (pointerType === 'mouse' && state.comparedTargets.length > 0) {
          // Clicking empty ocean / open background on desktop cleanly deselects compared countries!
          clearComparedTargets();
        }
        return;
      }

      if (state.plane === 'craft' && origin) {
        const cell = state.canvas.screenToCraftMatrix(e.clientX, e.clientY);
        if (cell.inMatrix && cell.distPx >= CRAFT_CANCEL_PX) {
          dismissPrompt();
          evaluateCraftPull(e.clientX, e.clientY, { rawDistPx: cell.distPx });
          finishLivePull({ rawDistPx: cell.distPx, isTouch: pointerType === 'touch' });
        }
        return;
      }
      return;
    }

    if (state.plane === 'globe' && mode === 'spin') {
      state.canvas.globe.endSpin();
      syncZoomReadout({ userGesture: true });
      return;
    }

    if (state.plane === 'craft' && mode === 'craft-pan') {
      syncCraftTimeReadout();
      return;
    }

    finishLivePull({ rawDistPx: lastPullDistPx, isTouch: pointerType === 'touch' });
  };

  window.addEventListener('pointerup', endDrag);
  window.addEventListener('pointercancel', endDrag);
}

// ==========================================================================
// Event Wiring
// ==========================================================================
function bindEvents() {
  bindPullInteractions();

  els.currentDishBtn.addEventListener('click', () => {
    const dish = getCurrentDish();
    if (dish) openSpecSheet(dish);
    else openSearch('ideas');
  });
  els.currentDishClear?.addEventListener('click', () => clearSelectedDish());
  els.undoBtn.addEventListener('click', undo);
  els.redoBtn.addEventListener('click', redo);
  els.luckyBtn.addEventListener('click', triggerRandomDishRoll);

  for (const btn of els.planeBtns) {
    btn.addEventListener('click', () => {
      const targetPlane = btn.dataset.plane;
      if (state.tourActive) {
        const idx = TOUR_STEPS.findIndex((s) => s.plane === targetPlane);
        if (idx >= 0) {
          goToTourStep(idx);
          return;
        }
      }
      setPlane(targetPlane);
    });
  }

  els.vegBtn.addEventListener('click', () => {
    state.vegOnly = !state.vegOnly;
    state.curatedIdeas = [];
    if (state.discovery) {
      const { query, course } = state.discovery;
      const { hits } = state.engine.searchCatalog(query, { vegetarianOnly: state.vegOnly, course });
      setDiscoveryResults(query, course, hits);
    }
    els.vegBtn.classList.toggle('is-on', state.vegOnly);
    els.vegBtn.setAttribute('aria-pressed', String(state.vegOnly));
    state.hoverCache.clear();
    refreshComparedTargets();
    // Comparison mode syncs its URL during refresh; browse mode hides those pins.
    if (state.globeBrowseMode) syncShareUrl();
    if (!els.placeBackdrop.hidden) renderPlaceDrawer();
    audio.tick(state.vegOnly ? 1.12 : 0.92);
  });

  // Globe Route Bar Spec / Browse / Compare actions
  els.globeRouteBar.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-route-action]');
    if (!btn) return;
    const action = btn.dataset.routeAction;
    if (action === 'clear-search') {
      clearDiscovery();
      els.searchTrigger.focus({ preventScroll: true });
      return;
    }
    if (action === 'edit-search') {
      openSearch('all', state.discovery.query, state.discovery.course);
      return;
    }
    if (action === 'exit') {
      setGlobeBrowseMode(true);
      return;
    }
    if (action === 'clear-dish') {
      clearSelectedDish();
      return;
    }
    if (action === 'restore') {
      setGlobeBrowseMode(false);
      return;
    }
    if (action === 'clear-compare') {
      clearComparedTargets();
      return;
    }
    if (action === 'toggle-compare') {
      state.compareMinimized = !state.compareMinimized;
      renderGlobeCompareTray();
      audio.tick(state.compareMinimized ? 0.94 : 1.06);
      return;
    }
    if (action === 'search') {
      openSearch('ideas');
      return;
    }
    if (action === 'random') {
      triggerRandomDishRoll();
      return;
    }
    if (action === 'spec') {
      if (btn.classList.contains('groute-origin-btn') && performance.now() - state.lastOriginPointerOpenTs < 400) return;
      const dish = getCurrentDish();
      if (dish) openSpecSheet(dish);
      else openSearch('ideas');
    }
  });

  // Globe Multi-Country Similar Dishes Comparison Tray actions
  els.globeCompareTray?.addEventListener('click', (e) => {
    const vote = e.target.closest('[data-match]');
    if (vote) {
      if (vote.disabled) return;
      const group = vote.closest('[data-match-id]');
      const origin = getCurrentDish();
      const dish = state.engine.getDish(Number(group.dataset.matchId));
      const action = vote.dataset.match;
      if (origin && dish) {
        state.matchVotes.set(`${origin.id}:${dish.id}`, action);
        state.live?.trackMatch({ origin, dish, plane: 'globe', action });
      }
      audio.tick(action === 'good' ? 1.1 : 0.9);
      group.classList.add('is-voted');
      const lbl = group.querySelector('.match-feedback-lbl');
      if (lbl) lbl.textContent = 'THANKS FOR RATING';
      group.querySelectorAll('[data-match]').forEach((btn) => {
        const chosen = btn === vote;
        btn.classList.toggle('is-selected', chosen);
        btn.setAttribute('aria-pressed', String(chosen));
        btn.disabled = true;
      });
      return;
    }
    const headAct = e.target.closest('[data-cmp-action]');
    if (headAct) {
      if (headAct.dataset.cmpAction === 'why') {
        state.compareExpanded = !state.compareExpanded;
        renderGlobeCompareTray();
      } else if (headAct.dataset.cmpAction === 'clear') {
        clearComparedTargets();
      } else if (headAct.dataset.cmpAction === 'share-link') {
        copyShareLink(headAct);
      } else if (headAct.dataset.cmpAction === 'share-card') {
        exportCompareShareCard(headAct);
      } else if (headAct.dataset.cmpAction === 'toggle-minimize') {
        state.compareMinimized = !state.compareMinimized;
        renderGlobeCompareTray();
        audio.tick(state.compareMinimized ? 0.94 : 1.06);
      }
      return;
    }

    const remBtn = e.target.closest('[data-cmp-remove]');
    if (remBtn) {
      removeComparedTarget(remBtn.dataset.cmpRemove);
      return;
    }

    const tabBtn = e.target.closest('[data-cmp-tab]');
    if (tabBtn) {
      focusComparedTarget(tabBtn.dataset.cmpTab, { collapseMobile: false });
      return;
    }

    const pageBtn = e.target.closest('[data-cmp-page-key]');
    if (pageBtn) {
      paginateComparedCountry(pageBtn.dataset.cmpPageKey, Number(pageBtn.dataset.cmpPageDelta));
      return;
    }

    const pickBtn = e.target.closest('[data-cmp-pick-key]');
    if (pickBtn) {
      selectComparedDish(pickBtn.dataset.cmpPickKey, Number(pickBtn.dataset.cmpPickIdx));
      return;
    }

    const originBtn = e.target.closest('[data-cmp-origin]');
    if (originBtn) {
      const dish = state.engine.getDish(Number(originBtn.dataset.cmpOrigin));
      if (dish) {
        commitTransition(dish, {
          acceptedMatch: true,
          fromDish: null,
          viaForce: '',
          viaSummary: '',
          showLastMove: false,
          animateOrigin: true,
        });
      }
      return;
    }

    const browseBtn = e.target.closest('[data-cmp-browse]');
    if (browseBtn) {
      const entry = state.comparedTargets.find((c) => c.key === browseBtn.dataset.cmpBrowse);
      if (entry) {
        openPlaceDrawer(
          { type: entry.type, id: entry.id, country: entry.country, kitchen: entry.kitchen },
          { mode: 'explore' }
        );
      }
      return;
    }

    // Only explicit Details button (or runner-up chip) opens the Dish Details modal!
    const detailsBtn = e.target.closest('[data-cmp-details]');
    if (detailsBtn) {
      const dish = state.engine.getDish(Number(detailsBtn.dataset.cmpDetails));
      if (dish) openSpecSheet(dish);
      return;
    }

    // Tapping anywhere else on a compared card jumps the globe to that location & selects it as the active opaque card!
    const card = e.target.closest('[data-cmp-focus]');
    if (card) {
      focusComparedTarget(card.dataset.cmpFocus);
    }
  });

  // Globe & Method Wheel / Trackpad Pinch Zoom + Horizontal Scroll
  els.stage.addEventListener(
    'wheel',
    (e) => {
      if (state.plane !== 'globe' && state.plane !== 'craft') return;
      if (!els.specBackdrop.hidden || !els.searchBackdrop.hidden || !els.savedBackdrop.hidden || !els.placeBackdrop.hidden) return;
      e.preventDefault();
      dismissPrompt();

      if (state.plane === 'globe') {
        const rawDelta = Math.max(-140, Math.min(140, e.deltaY));
        const sensitivity = e.ctrlKey ? 0.0085 : 0.0022;
        const factor = Math.exp(-rawDelta * sensitivity);
        const geom = state.canvas.getGeometry();
        state.canvas.globe.zoomAtPoint(factor, e.clientX, e.clientY, geom.cx, geom.cy, geom.R);
        syncZoomReadout({ userGesture: true });
        return;
      }

      // Method (craft) time horizon: horizontal swipe/shift-scroll pans, vertical scroll/pinch zooms
      const lay = state.canvas.getCraftLayout();
      const horizontal = Math.abs(e.deltaX) > Math.abs(e.deltaY) || (e.shiftKey && !e.ctrlKey);
      if (horizontal) {
        const raw = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
        const clamped = Math.max(-160, Math.min(160, raw));
        state.canvas.panCraftHorizon(clamped / Math.max(260, lay.gridW));
      } else {
        const anchor = lay.gridW > 0 ? Math.max(0, Math.min(1, (e.clientX - lay.gridL) / lay.gridW)) : 0.5;
        const rawDelta = Math.max(-140, Math.min(140, e.deltaY));
        const sensitivity = e.ctrlKey ? 0.0085 : 0.0026;
        const factor = Math.exp(rawDelta * sensitivity);
        state.canvas.zoomCraftHorizon(factor, anchor);
      }
      syncCraftTimeReadout();
    },
    { passive: false }
  );

  els.craftPanLeft?.addEventListener('click', () => {
    dismissPrompt();
    state.canvas.panCraftHorizon(-0.35);
    syncCraftTimeReadout();
    audio.tick(0.96);
  });
  els.craftPanRight?.addEventListener('click', () => {
    dismissPrompt();
    state.canvas.panCraftHorizon(0.35);
    syncCraftTimeReadout();
    audio.tick(1.04);
  });
  els.craftZoomOut?.addEventListener('click', () => {
    dismissPrompt();
    state.canvas.zoomCraftHorizon(1.48, 0.5);
    syncCraftTimeReadout();
    audio.tick(0.94);
  });
  els.craftZoomIn?.addEventListener('click', () => {
    dismissPrompt();
    state.canvas.zoomCraftHorizon(1 / 1.48, 0.5);
    syncCraftTimeReadout();
    audio.tick(1.08);
  });
  els.craftZoomReset?.addEventListener('click', () => {
    dismissPrompt();
    state.canvas.resetCraftHorizon();
    syncCraftTimeReadout();
    audio.tick(1.0);
  });

  els.globeZoomIn?.addEventListener('click', () => {
    dismissPrompt();
    state.canvas.globe.zoomBy(1.32);
    syncZoomReadout({ userGesture: true });
    audio.tick(1.08);
  });
  els.globeZoomOut?.addEventListener('click', () => {
    dismissPrompt();
    state.canvas.globe.zoomBy(1 / 1.32);
    syncZoomReadout({ userGesture: true });
    audio.tick(0.94);
  });
  els.globeZoomReset?.addEventListener('click', () => {
    state.programmaticZoomUntil = performance.now() + 700;
    state.globeNavLevel = 'world';
    state.globeContinentId = null;
    state.globeCountryId = null;
    state.canvas.globe.resetWorld();
    renderGlobeNavBar();
    syncZoomReadout();
    audio.tick(1.0);
  });

  // V9 Single-Row Progressive Drill-Down Bar Clicks
  els.globeNavBar.addEventListener('click', (e) => {
    const mobile = window.innerWidth < 768;

    const backBtn = e.target.closest('[data-nav-back]');
    if (backBtn) {
      const dest = backBtn.dataset.navBack;
      state.programmaticZoomUntil = performance.now() + 800;
      if (dest === 'world') {
        state.globeNavLevel = 'world';
        state.globeContinentId = null;
        state.globeCountryId = null;
        state.canvas.globe.resetWorld();
      } else if (dest === 'continent') {
        state.globeNavLevel = state.globeContinentId ? 'continent' : 'world';
        state.globeCountryId = null;
        if (state.globeContinentId) {
          state.canvas.globe.focusContinent(state.globeContinentId, { mobile });
        } else {
          state.canvas.globe.resetWorld();
        }
      }
      renderGlobeNavBar();
      syncZoomReadout();
      audio.tick(0.96);
      return;
    }

    const worldBtn = e.target.closest('[data-nav-world]');
    if (worldBtn) {
      state.programmaticZoomUntil = performance.now() + 700;
      state.globeNavLevel = 'world';
      state.globeContinentId = null;
      state.globeCountryId = null;
      state.canvas.globe.resetWorld();
      renderGlobeNavBar();
      syncZoomReadout();
      audio.tick(1.0);
      return;
    }

    const contBtn = e.target.closest('[data-nav-continent]');
    if (contBtn) {
      const cid = contBtn.dataset.navContinent;
      state.programmaticZoomUntil = performance.now() + 800;
      state.globeNavLevel = 'continent';
      state.globeContinentId = cid;
      state.globeCountryId = null;
      state.canvas.globe.focusContinent(cid, { mobile });
      renderGlobeNavBar();
      syncZoomReadout();
      audio.tick(1.04);
      return;
    }

    const countryBtn = e.target.closest('[data-nav-country]');
    if (countryBtn) {
      const cid = countryBtn.dataset.navCountry;
      const country = getCountryById(cid);
      if (!country) return;
      state.programmaticZoomUntil = performance.now() + 850;
      state.globeContinentId = country.continent || state.globeContinentId;
      if (!state.discovery && country.childIds?.length > 0) {
        state.globeNavLevel = 'country';
        state.globeCountryId = country.id;
      }
      state.canvas.globe.focusCountry(country.id, { mobile });
      const curOrigin = getCurrentDish();
      if (curOrigin && !state.globeBrowseMode && !isSameScopeAsOrigin(curOrigin, { type: 'country', id: country.id, country })) {
        toggleCompareTarget({ type: 'country', id: country.id, country }, { forceAdd: true });
      } else if (state.discovery || ((!curOrigin || state.globeBrowseMode) && !country.childIds?.length)) {
        openPlaceDrawer({ type: 'country', id: country.id, country }, { mode: 'explore' });
        syncZoomReadout();
        return;
      }
      renderGlobeNavBar();
      syncZoomReadout();
      audio.tick(1.06);
      return;
    }

    const countryAllBtn = e.target.closest('[data-nav-country-all]');
    if (countryAllBtn) {
      const cid = countryAllBtn.dataset.navCountryAll;
      const country = getCountryById(cid);
      if (!country) return;
      state.programmaticZoomUntil = performance.now() + 750;
      state.canvas.globe.focusCountry(country.id, { mobile });
      if (!getCurrentDish() || state.globeBrowseMode) {
        openPlaceDrawer({ type: 'country', id: country.id, country }, { mode: 'explore' });
      } else {
        toggleCompareTarget({ type: 'country', id: country.id, country });
      }
      syncZoomReadout();
      audio.tick(1.0);
      return;
    }

    const kitchenBtn = e.target.closest('[data-nav-kitchen]');
    if (kitchenBtn) {
      const kid = kitchenBtn.dataset.navKitchen;
      const kitchen = state.engine.getKitchen(kid);
      if (!kitchen) return;
      state.programmaticZoomUntil = performance.now() + 750;
      state.canvas.globe.centerOnKitchen(kitchen);
      syncZoomReadout();
      const country = getCountryById(kitchen.countryId);
      if (!getCurrentDish() || state.globeBrowseMode) {
        openPlaceDrawer({ type: 'kitchen', id: kitchen.id, kitchen, country }, { mode: 'explore' });
      } else {
        toggleCompareTarget({ type: 'kitchen', id: kitchen.id, kitchen, country });
      }
    }
  });

  els.liveHud.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-hud-action]');
    if (!btn) return;
    const act = btn.dataset.hudAction;
    if (act === 'spec') openSpecSheet(getCurrentDish());
    else if (act === 'dismiss') {
      state.lastMoveVisible = false;
      renderLastMoveHud();
    }
  });

  // Dish Spec Sheet
  els.specClose.addEventListener('click', closeSpecSheet);
  els.specBackdrop.addEventListener('click', (e) => {
    if (e.target === els.specBackdrop) {
      closeSpecSheet();
      return;
    }
    const btn = e.target.closest('[data-action]');
    if (!btn) return;
    const id = Number(btn.dataset.dishId);
    if (btn.dataset.action === 'spec-set-origin') {
      const dish = state.engine.getDish(id);
      closeSpecSheet();
      if (attempt?.source === 'place' && placeState.mode === 'explore') {
        finishSearch('selected', placeState.visible.findIndex(d => d.id === id) + 1);
      }
      closePlaceDrawer();
      if (dish && dish.id !== getCurrentDish()?.id) {
        commitTransition(dish, {
          fromDish: null,
          viaForce: '',
          viaSummary: cleanCulinaryNote(dish),
          showLastMove: false,
          animateOrigin: true,
        });
      }
    } else if (btn.dataset.action === 'spec-share-dish') {
      const dish = state.engine.getDish(id);
      copyShareLink(btn, dish);
    } else if (btn.dataset.action === 'spec-toggle-save') {
      toggleSaveDish(id);
    }
  });

  // Mobile keyboards can shrink the visual viewport without resizing the layout viewport.
  const viewport = window.visualViewport;
  if (viewport) {
    const positionDialogs = () => {
      if (viewport.scale !== 1) return;
      document.documentElement.style.setProperty('--dialog-height', `${viewport.height}px`);
      document.documentElement.style.setProperty('--dialog-top', `${viewport.offsetTop}px`);
    };
    viewport.addEventListener('resize', positionDialogs);
    viewport.addEventListener('scroll', positionDialogs);
    positionDialogs();
  }

  // Search Modal (⌘K)
  els.searchTabs[0].id = 'search-tab-ideas';
  els.searchTabs[0].parentElement.setAttribute('aria-label', 'Search views');
  els.searchResults.setAttribute('role', 'tabpanel');
  els.searchResults.tabIndex = -1;
  els.searchStatus.className = 'search-status';
  els.searchStatus.setAttribute('role', 'status');
  els.searchResults.before(els.searchStatus);
  els.searchInput.enterKeyHint = 'go';
  els.placeMeta.setAttribute('role', 'status');
  els.placeFilterInput.setAttribute('aria-controls', els.placeBody.id);
  els.searchTrigger.addEventListener('click', () => openSearch('all', previousSelection));
  els.searchClose.addEventListener('click', closeSearch);
  els.searchBackdrop.addEventListener('click', (e) => {
    if (e.target === els.searchBackdrop) closeSearch();
  });

  for (const tabBtn of els.searchTabs) {
    tabBtn.setAttribute('aria-controls', els.searchResults.id);
    tabBtn.addEventListener('keydown', e => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
      e.preventDefault();
      const next = e.key === 'Home' ? els.searchTabs[0] : e.key === 'End' ? els.searchTabs[1]
        : els.searchTabs.find(btn => btn !== tabBtn);
      next.focus();
      next.click();
    });
    tabBtn.addEventListener('click', () => {
      if (tabBtn.dataset.searchTab === state.searchTab) return;
      state.searchTab = tabBtn.dataset.searchTab;
      updateQuery('', 'typed');
      audio.tick(1.02);
    });
  }

  // Chromium can fire the last input while still composing, before compositionend.
  const scheduleQuery = e => {
    clearTimeout(searchInputTimer);
    searchInputTimer = e.isComposing || els.searchBackdrop.hidden
      ? 0 : setTimeout(() => updateQuery(els.searchInput.value, 'typed'), 45);
  };
  els.searchInput.addEventListener('input', scheduleQuery);
  els.searchInput.addEventListener('compositionend', scheduleQuery);
  els.searchInput.addEventListener('keydown', e => {
    if (e.isComposing || !['ArrowDown', 'ArrowUp', 'Enter'].includes(e.key)) return;
    e.preventDefault();
    if (searchInputTimer) updateQuery(els.searchInput.value, 'typed');
    const n = state.searchResults.length;
    if (e.key === 'Enter') {
      if (n) selectSearchDish(state.searchIdx);
      else finishSearch();
      return;
    }
    if (!n) return;
    const rows = els.searchResults.getElementsByClassName('search-row');
    rows[state.searchIdx].classList.remove('is-selected');
    state.searchIdx = (state.searchIdx + (e.key === 'ArrowDown' ? 1 : -1) + n) % n;
    const row = rows[state.searchIdx];
    row.classList.add('is-selected');
    row.scrollIntoView({ block: 'nearest' });
    els.searchStatus.textContent = `${state.searchIdx + 1} of ${n}. ${state.searchResults[state.searchIdx].name}`;
  });
  els.searchResults.addEventListener('click', e => {
    if (searchInputTimer) {
      updateQuery(els.searchInput.value, 'typed');
      return;
    }
    const btn = e.target.closest('button');
    if (!btn) return;
    const { action, quickQuery, course, countryAction } = btn.dataset;
    const q = state.searchQuery.trim();
    if (quickQuery) {
      updateQuery(quickQuery, 'chip');
      (e.detail ? els.searchResults : els.searchInput).focus({ preventScroll: true });
      return;
    }
    if (course !== undefined) {
      if (course === state.searchCourse) return;
      updateQuery(q, state.searchSource, course);
      els.searchResults.querySelector('[data-course][aria-pressed="true"]')?.focus({ preventScroll: true });
      return;
    }
    if (action === 'map') return showDiscovery();
    if (action === 'more') {
      const firstNew = state.searchLimit;
      state.searchIdx = firstNew;
      state.searchLimit += SEARCH_PAGE;
      renderSearchBody();
      els.searchResults.getElementsByClassName('search-row')[firstNew].focus({ preventScroll: true });
      return;
    }
    if (action === 'clear-veg') {
      finishSearch();
      els.vegBtn.click();
      updateQuery(q, state.searchSource, state.searchCourse);
      (e.detail ? els.searchResults : els.searchInput).focus({ preventScroll: true });
      return;
    }
    if (action === 'request') {
      finishSearch();
      setFeedbackKind('missing_dish');
      openFeedbackModal();
      els.feedbackMessage.value = `Please add: ${q}`;
      els.feedbackMessage.dispatchEvent(new Event('input'));
      return;
    }
    if (countryAction) {
      const id = state.searchCatalog.countryId;
      const country = getCountryById(id);
      const target = { type: 'country', id, country };
      finishSearch(countryAction);
      closeSearch();
      clearDiscovery();
      if (countryAction === 'browse') openPlaceDrawer(target);
      else {
        if (state.plane !== 'globe') setPlane('globe');
        setGlobeBrowseMode(false, { silent: true });
        state.compareMinimized = false;
        toggleCompareTarget(target, { forceAdd: true });
      }
      return;
    }
    const shuffleBtn = e.target.closest('[data-action="shuffle-ideas"]');
    if (shuffleBtn) {
      state.curatedIdeas = sampleDiverseDishes(8, getCurrentDish()?.id);
      state.searchIdx = 0;
      audio.tick(1.08);
      renderSearchBody();
      els.searchResults.querySelector('[data-action="shuffle-ideas"]').focus({ preventScroll: true });
      return;
    }

    if (btn.dataset.searchId) selectSearchDish(state.searchResults.findIndex(d => d.id === Number(btn.dataset.searchId)));
  });

  // Saved Drawer
  els.savedTrigger.addEventListener('click', openSavedDrawer);
  els.savedClose.addEventListener('click', closeSavedDrawer);

  // Place (Country / City) Dishes Drawer & Native Mobile Bottom Sheet
  els.placeClose.addEventListener('click', closePlaceDrawer);
  els.placeBackdrop.addEventListener('click', (e) => {
    if (e.target === els.placeBackdrop) closePlaceDrawer();
  });
  els.placeModeTabs?.addEventListener('click', (e) => {
    const tab = e.target.closest('[data-place-tab]');
    if (!tab) return;
    const nextMode = tab.dataset.placeTab === 'translate' ? 'translate' : 'explore';
    if (placeState.mode === nextMode) return;
    placeState.mode = nextMode;
    renderPlaceDrawer();
    if (els.placeBody) els.placeBody.scrollTop = 0;
    if (els.placeTranslatePanel) els.placeTranslatePanel.scrollTop = 0;
    audio.tick(1.04);
  });
  els.placeZoomBtn.addEventListener('click', () => {
    const c = placeState.target?.country;
    if (!c) return;
    closePlaceDrawer();
    state.programmaticZoomUntil = performance.now() + 900;
    state.globeNavLevel = 'country';
    state.globeContinentId = c.continent || state.globeContinentId;
    state.globeCountryId = c.id;
    state.canvas.globe.focusCountry(c.id, { mobile: window.innerWidth < 768 });
    renderGlobeNavBar();
    syncZoomReadout();
    audio.tick(1.12);
  });
  els.placeSubregions.addEventListener('click', (e) => {
    const chip = e.target.closest('[data-place-sub]');
    if (!chip) return;
    placeState.activeSubId = chip.dataset.placeSub;
    placeState.limit = PLACE_PAGE;
    renderPlaceDrawer();
    els.placeSubregions.querySelector('.is-active').focus();
    els.placeBody.scrollTop = 0;
    audio.tick(1.04);
  });
  const updatePlaceFilter = () => {
    placeFilterTimer = 0;
    placeState.query = els.placeFilterInput.value.trim();
    placeState.limit = PLACE_PAGE;
    renderPlaceDrawer();
    els.placeBody.scrollTop = 0;
    recordSearch(placeState.query, placeState.total, 'place');
  };
  const schedulePlaceFilter = e => {
    clearTimeout(placeFilterTimer);
    placeFilterTimer = e.isComposing || els.placeBackdrop.hidden ? 0 : setTimeout(updatePlaceFilter, 45);
  };
  els.placeFilterInput.addEventListener('input', schedulePlaceFilter);
  els.placeFilterInput.addEventListener('compositionend', schedulePlaceFilter);
  window.addEventListener('pagehide', () => {
    finishSearch(searchInputTimer || placeFilterTimer ? 'reformulated' : undefined);
    clearTimeout(searchInputTimer);
    clearTimeout(placeFilterTimer);
    searchInputTimer = placeFilterTimer = 0;
  });
  els.placeSaveBtn?.addEventListener('click', () => {
    const scope = getActivePlaceScope();
    if (!scope) return;
    toggleSavePlace(scope.type, scope.id);
  });
  els.placeTranslatePanel?.addEventListener('click', (e) => {
    const saveBtn = e.target.closest('[data-place-save-dish]');
    if (saveBtn) {
      toggleSaveDish(Number(saveBtn.dataset.placeSaveDish));
      return;
    }
    const infoBtn = e.target.closest('[data-place-info-dish]');
    if (infoBtn) {
      const dish = state.engine.getDish(Number(infoBtn.dataset.placeInfoDish));
      if (dish) openSpecSheet(dish);
      return;
    }
    const altBtn = e.target.closest('[data-place-translate-alt]');
    if (altBtn) {
      const dish = state.engine.getDish(Number(altBtn.dataset.placeTranslateAlt));
      const origin = getCurrentDish();
      const rel = origin && dish ? state.engine.getDishRelation?.(origin.id, dish.id) : null;
      closePlaceDrawer();
      if (dish) {
        dismissPrompt();
        commitTransition(dish, {
          fromDish: origin,
          viaPlane: 'globe',
          viaForce: `${origin?.kitchenName || ''} -> ${dish.kitchenName}`.toUpperCase(),
          viaSummary: cleanCulinaryNote(dish),
          leaving: rel?.leaving || [],
          arriving: rel?.arriving || [],
          relation: rel,
          showLastMove: true,
          animateOrigin: true,
        });
      }
      return;
    }
    const selBtn = e.target.closest('[data-place-translate-select]');
    if (!selBtn) return;
    const scope = getActivePlaceScope();
    closePlaceDrawer();
    if (scope) {
      jumpToGlobeTarget(scope);
    }
  });
  els.placeBody.addEventListener('click', (e) => {
    if (placeFilterTimer) return;
    if (e.target.closest('[data-place-more]')) {
      const firstNew = placeState.limit;
      placeState.limit += PLACE_PAGE;
      renderPlaceDrawer();
      els.placeBody.getElementsByClassName('place-row-main')[firstNew].focus({ preventScroll: true });
      return;
    }
    if (e.target.closest('[data-place-clear]')) {
      els.placeFilterInput.value = '';
      els.placeFilterInput.dispatchEvent(new Event('input'));
      return;
    }
    const saveBtn = e.target.closest('[data-place-save-dish]');
    if (saveBtn) {
      toggleSaveDish(Number(saveBtn.dataset.placeSaveDish));
      return;
    }
    const infoBtn = e.target.closest('[data-place-info-dish]');
    if (infoBtn) {
      const dish = state.engine.getDish(Number(infoBtn.dataset.placeInfoDish));
      if (dish) openSpecSheet(dish);
      return;
    }
    const row = e.target.closest('[data-place-dish-id]');
    if (!row) return;
    const dish = state.engine.getDish(Number(row.dataset.placeDishId));
    finishSearch('selected', placeState.visible.findIndex(d => d.id === dish.id) + 1);
    closePlaceDrawer();
    if (dish) {
      dismissPrompt();
      // Picking a dish while browsing a country starts fresh on that dish (no misleading Old -> New translation arrow!)
      commitTransition(dish, {
        fromDish: null,
        viaForce: '',
        viaSummary: cleanCulinaryNote(dish),
        showLastMove: false,
        animateOrigin: true,
      });
    }
  });

  // Mobile swipe-down to dismiss bottom sheets (Place Drawer & Saved Drawer)
  const bindSheetSwipeDismiss = (sheetEl, closeFn) => {
    if (!sheetEl) return;
    let startY = 0;
    let deltaY = 0;
    let dragging = false;
    const onDown = (e) => {
      if (window.innerWidth >= 768) return;
      if (e.target.closest('button, input')) return;
      if (!e.target.closest('.sheet-handle, .modal-head')) return;
      dragging = true;
      startY = e.clientY;
      deltaY = 0;
      sheetEl.style.transition = 'none';
    };
    const onMove = (e) => {
      if (!dragging) return;
      deltaY = Math.max(0, e.clientY - startY);
      sheetEl.style.transform = `translateY(${deltaY}px)`;
    };
    const onUp = () => {
      if (!dragging) return;
      dragging = false;
      if (deltaY > 68) {
        sheetEl.style.transition = 'transform 160ms ease-out';
        sheetEl.style.transform = 'translateY(100%)';
        setTimeout(closeFn, 150);
      } else {
        sheetEl.style.transition = 'transform 180ms cubic-bezier(0.16, 1, 0.3, 1)';
        sheetEl.style.transform = '';
      }
    };
    sheetEl.addEventListener('pointerdown', onDown);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
  };
  bindSheetSwipeDismiss(els.placeDrawer, closePlaceDrawer);
  bindSheetSwipeDismiss(els.savedDrawer, closeSavedDrawer);
  els.savedBackdrop.addEventListener('click', (e) => {
    if (e.target === els.savedBackdrop) closeSavedDrawer();
  });
  els.savedBody.addEventListener('click', (e) => {
    const unsavePlace = e.target.closest('[data-unsave-place-id]');
    if (unsavePlace) {
      toggleSavePlace(unsavePlace.dataset.unsavePlaceType, unsavePlace.dataset.unsavePlaceId);
      return;
    }
    const unsaveDish = e.target.closest('[data-unsave-dish-id]');
    if (unsaveDish) {
      toggleSaveDish(Number(unsaveDish.dataset.unsaveDishId));
      return;
    }
    const placeBtn = e.target.closest('[data-saved-place-id]');
    if (placeBtn) {
      const pType = placeBtn.dataset.savedPlaceType;
      const pId = placeBtn.dataset.savedPlaceId;
      closeSavedDrawer();
      if (state.plane !== 'globe') setPlane('globe');
      if (pType === 'country') {
        const c = getCountryById(pId);
        if (c) {
          state.programmaticZoomUntil = performance.now() + 850;
          state.globeContinentId = c.continent || state.globeContinentId;
          if (c.childIds?.length) {
            state.globeNavLevel = 'country';
            state.globeCountryId = c.id;
          }
          state.canvas.globe.focusCountry(c.id, { mobile: window.innerWidth < 768 });
          renderGlobeNavBar();
          syncZoomReadout();
          openPlaceDrawer({ type: 'country', id: c.id, country: c, kitchen: c.childIds?.length ? null : state.engine.getKitchen(c.id) });
        }
      } else {
        const k = state.engine.getKitchen(pId);
        if (k) {
          const c = getCountryById(k.countryId);
          state.programmaticZoomUntil = performance.now() + 850;
          state.canvas.globe.centerOnKitchen(k);
          openPlaceDrawer({ type: 'kitchen', id: k.id, kitchen: k, country: c });
        }
      }
      return;
    }
    const row = e.target.closest('[data-saved-id]');
    if (!row) return;
    const dish = state.engine.getDish(Number(row.dataset.savedId));
    closeSavedDrawer();
    if (dish) {
      dismissPrompt();
      commitTransition(dish, {
        viaForce: dish.kitchenName.toUpperCase(),
        viaSummary: cleanCulinaryNote(dish),
        showLastMove: true,
        animateOrigin: true,
      });
    }
  });
  els.savedClear.addEventListener('click', () => {
    state.savedIds = [];
    state.savedPlaces = [];
    persistSaved();
    syncSavedBadge();
    renderSavedDrawer();
    if (!els.placeBackdrop.hidden) renderPlaceDrawer();
  });

  if (els.moreMenuBtn) {
    els.moreMenuBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      const isOpen = !els.moreMenuPop.hidden;
      setMoreMenuOpen(!isOpen);
      audio.tick(isOpen ? 0.96 : 1.04);
    });
  }
  document.addEventListener('click', (e) => {
    if (els.moreMenuPop && !els.moreMenuPop.hidden && !els.moreMenuWrap?.contains(e.target)) {
      setMoreMenuOpen(false);
    }
  });

  els.themeToggle.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    applyTheme(cur === 'dark' ? 'light' : 'dark');
    audio.tick(1.04);
  });
  els.soundToggle.addEventListener('click', () => {
    audio.toggle();
    syncSoundUI();
  });

  // First-time / replayable 3-step walkthrough
  if (els.tourTrigger) {
    els.tourTrigger.addEventListener('click', () => {
      setMoreMenuOpen(false);
      if (state.tourActive) {
        closeTour({ markDone: true, returnToGlobe: false });
      } else {
        startTour(0);
      }
    });
  }
  if (els.tourSkip) {
    els.tourSkip.addEventListener('click', () => closeTour({ markDone: true, returnToGlobe: false }));
  }
  if (els.tourNext) {
    els.tourNext.addEventListener('click', advanceTour);
  }

  window.addEventListener('resize', () => {
    syncTopSafeZone();
    if (state.plane === 'globe') {
      renderGlobeRouteBar();
      renderGlobeNavBar();
    }
  });

  window.addEventListener('keydown', (e) => {
    const mod = e.metaKey || e.ctrlKey;
    const inInput = e.target.matches('input, textarea');
    if (e.isComposing) return;
    const dialog = !els.feedbackBackdrop.hidden ? els.feedbackBackdrop : !els.specBackdrop.hidden ? els.specBackdrop
      : !els.searchBackdrop.hidden ? els.searchBackdrop : !els.placeBackdrop.hidden ? els.placeBackdrop
      : !els.savedBackdrop.hidden ? els.savedBackdrop : null;
    if (e.key === 'Tab' && dialog) {
      const controls = [...dialog.querySelectorAll('button, input, textarea, a[href]')]
        .filter(el => el.tabIndex >= 0 && !el.disabled && el.getClientRects().length);
      const first = controls[0], last = controls.at(-1);
      if (!dialog.contains(e.target) || e.target === (e.shiftKey ? first : last)) {
        e.preventDefault();
        (e.shiftKey ? last : first)?.focus();
      }
      return;
    }
    if (mod && e.key.toLowerCase() === 'k') {
      if (dialog === els.feedbackBackdrop || dialog === els.specBackdrop) return;
      e.preventDefault();
      if (els.searchBackdrop.hidden) openSearch('all', previousSelection);
      else closeSearch();
    } else if (dialog && e.key !== 'Escape') {
      return;
    } else if (mod && !inInput && e.key.toLowerCase() === 'z' && !e.shiftKey) {
      e.preventDefault();
      undo();
    } else if (mod && !inInput && ((e.key.toLowerCase() === 'z' && e.shiftKey) || e.key.toLowerCase() === 'y')) {
      e.preventDefault();
      redo();
    } else if (e.key === '/' && !inInput) {
      e.preventDefault();
      openSearch('all');
    } else if (e.key === 'Escape') {
      if (els.feedbackBackdrop && !els.feedbackBackdrop.hidden) closeFeedbackModal();
      else if (els.moreMenuPop && !els.moreMenuPop.hidden) setMoreMenuOpen(false);
      else if (!els.specBackdrop.hidden) closeSpecSheet();
      else if (!els.searchBackdrop.hidden) closeSearch();
      else if (!els.savedBackdrop.hidden) closeSavedDrawer();
      else if (!els.placeBackdrop.hidden) closePlaceDrawer();
      else if (state.tourActive) closeTour({ markDone: true, returnToGlobe: false });
      else if (state.discovery) clearDiscovery();
      else if (state.plane === 'globe' && state.comparedTargets.length > 0) clearComparedTargets();
      else if (state.plane === 'globe' && getCurrentDish()) clearSelectedDish();
    }
  });
}

// ==========================================================================
// Quick 3-Step Show-Don't-Tell First-Time Guide
// ==========================================================================
const TOUR_STEPS = [
  {
    kicker: '1 / 3 · GLOBE',
    plane: 'globe',
    spotlight: true,
    title: 'Explore and compare world dishes',
    body: 'Tap any country to browse its dishes, or pick a dish from Search. Once you pick one, tap multiple countries to compare similar dishes side by side.',
    nextLabel: 'Next →',
  },
  {
    kicker: '2 / 3 · FLAVOR',
    plane: 'palate',
    spotlight: true,
    title: 'Turn up the flavor',
    body: 'Drag from the center dish toward spicy, sweet, rich, or tangy to watch it morph before you let go.',
    nextLabel: 'Next →',
  },
  {
    kicker: '3 / 3 · METHOD',
    plane: 'craft',
    spotlight: true,
    title: 'Remix the pan and the clock',
    body: 'Drag or tap any cooking style and time. Scroll or zoom the timeline to reach quick 5-minute tosses or 8-hour braises.',
    nextLabel: "Let's eat",
  },
];

function goToTourStep(idx) {
  if (!els.tourCard || !state.engine) return;
  const clamped = Math.max(0, Math.min(TOUR_STEPS.length - 1, idx));
  const step = TOUR_STEPS[clamped];
  state.tourActive = true;
  state.tourStep = clamped;

  if (state.plane !== step.plane) {
    setPlane(step.plane);
  }
  const useSpotlight = Boolean(step.spotlight);
  state.canvas?.setTourSpotlight(useSpotlight);
  els.originNode?.classList.toggle('is-tour-spotlight', useSpotlight);
  els.globeZoomControls?.classList.toggle('is-tour-dimmed', useSpotlight && step.plane === 'globe');
  els.globeNavBar?.classList.toggle('is-tour-dimmed', useSpotlight && step.plane === 'globe');
  els.palateDeltaStrip?.classList.toggle('is-tour-dimmed', useSpotlight && step.plane === 'palate');
  els.craftTimeControls?.classList.toggle('is-tour-dimmed', useSpotlight && step.plane === 'craft');

  if (els.tourStepLbl) els.tourStepLbl.textContent = step.kicker;
  if (els.tourTitle) els.tourTitle.textContent = step.title;
  if (els.tourBody) els.tourBody.textContent = step.body;
  if (els.tourNext) els.tourNext.textContent = step.nextLabel;
  if (els.tourDots?.length) {
    els.tourDots.forEach((dot, i) => dot.classList.toggle('is-active', i === clamped));
  }

  els.tourCard.hidden = false;
  els.draftPrompt.classList.add('is-gone');
  els.tourTrigger?.classList.add('is-active');
}

function startTour(stepIdx = 0) {
  if (!els.tourCard || !state.engine) return;
  closeSpecSheet();
  closeSearch();
  closeSavedDrawer();
  closePlaceDrawer();
  goToTourStep(stepIdx);
  audio.tick(1.06);
}

function advanceTour() {
  if (!state.tourActive) return;
  if (state.tourStep < TOUR_STEPS.length - 1) {
    goToTourStep(state.tourStep + 1);
    audio.tick(1.08);
  } else {
    closeTour({ markDone: true, returnToGlobe: true });
  }
}

function closeTour({ markDone = true, returnToGlobe = false } = {}) {
  state.tourActive = false;
  if (els.tourCard) els.tourCard.hidden = true;
  els.tourTrigger?.classList.remove('is-active');
  els.originNode?.classList.remove('is-tour-spotlight');
  els.globeZoomControls?.classList.remove('is-tour-dimmed');
  els.globeNavBar?.classList.remove('is-tour-dimmed');
  els.palateDeltaStrip?.classList.remove('is-tour-dimmed');
  els.craftTimeControls?.classList.remove('is-tour-dimmed');
  state.canvas?.setTourSpotlight(false);
  if (markDone) {
    try { localStorage.setItem(STORAGE_TOUR, 'done'); } catch {}
  }
  if (returnToGlobe && state.plane !== 'globe') {
    setPlane('globe');
  }
  audio.tick(0.96);
}

function maybeLaunchFirstTimeTour() {
  let seen = null;
  try { seen = localStorage.getItem(STORAGE_TOUR); } catch {}
  if (seen === 'done') return;
  startTour(0);
}

// ==========================================================================
// Shareable Deep Links (?dish=...&compare=fi,de,jp) & PNG Comparison Card
// ==========================================================================
let _urlReady = false;

function buildShareUrl(overrideDish = null) {
  const dish = overrideDish || getCurrentDish();
  const base = `${window.location.origin}${window.location.pathname}`;
  if (!dish) return base;
  const params = new URLSearchParams();
  params.set('dish', dish.name);
  params.set('variant', state.engine.variants.idFor(dish.id));
  if (state.vegOnly) params.set('veg', '1');
  if (!overrideDish && state.plane === 'globe' && state.comparedTargets.length > 0) {
    const codes = state.comparedTargets
      .map((c) => c.country?.id || c.id)
      .filter(Boolean);
    if (codes.length) params.set('compare', codes.join(','));
  } else if (!overrideDish && state.plane !== 'globe') {
    params.set('plane', state.plane);
  }
  return `${base}?${params.toString()}`;
}

function syncShareUrl() {
  if (!_urlReady || !window.history?.replaceState) return;
  try {
    const nextUrl = buildShareUrl();
    const rel = nextUrl.replace(window.location.origin, '');
    if (rel !== `${window.location.pathname}${window.location.search}`) {
      window.history.replaceState(null, '', rel);
    }
  } catch {}
}

async function copyShareLink(btnEl, overrideDish = null) {
  const url = buildShareUrl(overrideDish);
  let ok = false;
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(url);
      ok = true;
    }
  } catch {}
  if (!ok) {
    try {
      const ta = document.createElement('textarea');
      ta.value = url;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      ok = document.execCommand('copy');
      ta.remove();
    } catch {}
  }
  audio.tick(ok ? 1.14 : 0.88);
  if (btnEl) {
    const prev = btnEl.textContent;
    btnEl.textContent = ok ? 'Copied ✓' : 'Link Ready';
    btnEl.classList.add('is-copied');
    setTimeout(() => {
      if (btnEl.isConnected) {
        btnEl.textContent = prev;
        btnEl.classList.remove('is-copied');
      }
    }, 1800);
  }
}

async function exportCompareShareCard(btnEl) {
  const origin = getCurrentDish();
  if (!origin || !state.comparedTargets.length) return;
  const oPlace = getDishPlace(origin);
  const items = state.comparedTargets.slice(0, 6);

  const W = 1200;
  const H = 630;
  const cv = document.createElement('canvas');
  cv.width = W;
  cv.height = H;
  const c = cv.getContext('2d');

  // Background Obsidian #09090B + subtle radial glow
  c.fillStyle = '#09090B';
  c.fillRect(0, 0, W, H);
  const glow = c.createRadialGradient(W * 0.82, H * 0.25, 20, W * 0.82, H * 0.25, 480);
  glow.addColorStop(0, 'rgba(255, 59, 48, 0.14)');
  glow.addColorStop(1, 'rgba(9, 9, 11, 0)');
  c.fillStyle = glow;
  c.fillRect(0, 0, W, H);

  // Subtle architectural grid
  c.strokeStyle = 'rgba(255, 255, 255, 0.032)';
  c.lineWidth = 1;
  c.beginPath();
  for (let gx = 60; gx < W; gx += 60) { c.moveTo(gx + 0.5, 24); c.lineTo(gx + 0.5, H - 24); }
  for (let gy = 60; gy < H; gy += 60) { c.moveTo(24, gy + 0.5); c.lineTo(W - 24, gy + 0.5); }
  c.stroke();

  // Outer frame + signal corners
  c.strokeStyle = '#27272A';
  c.lineWidth = 1;
  c.strokeRect(24.5, 24.5, W - 49, H - 49);
  c.strokeStyle = '#FF3B30';
  c.lineWidth = 2;
  for (const [x0, y0, dx, dy] of [[24, 24, 16, 16], [W - 24, 24, -16, 16], [24, H - 24, 16, -16], [W - 24, H - 24, -16, -16]]) {
    c.beginPath();
    c.moveTo(x0 + dx, y0);
    c.lineTo(x0, y0);
    c.lineTo(x0, y0 + dy);
    c.stroke();
  }

  // Header brand + eyebrow
  c.fillStyle = '#FF3B30';
  c.fillRect(58, 56, 8, 8);
  c.fillStyle = '#FFFFFF';
  c.font = '700 20px Inter, -apple-system, system-ui, sans-serif';
  c.fillText('foodmap.lol', 76, 67);
  c.fillStyle = '#71717A';
  c.font = '600 12px "JetBrains Mono", ui-monospace, monospace';
  c.textAlign = 'right';
  c.fillText('CROSS-COUNTRY CULINARY TRANSLATION', W - 58, 66);
  c.textAlign = 'left';

  // Origin Hero
  c.fillStyle = '#A1A1AA';
  c.font = '600 13px "JetBrains Mono", ui-monospace, monospace';
  c.fillText(`ORIGIN DISH · ${(oPlace.name || origin.countryName || '').toUpperCase()}`, 58, 114);
  c.fillStyle = '#FFFFFF';
  c.font = '700 44px Inter, -apple-system, system-ui, sans-serif';
  const heroTitle = `${oPlace.flag ? `${oPlace.flag} ` : ''}${origin.name}`;
  c.fillText(heroTitle.slice(0, 38), 58, 164);

  // Hairline divider
  c.strokeStyle = '#27272A';
  c.beginPath();
  c.moveTo(58, 192);
  c.lineTo(W - 58, 192);
  c.stroke();

  // Comparison cards grid (up to 6 tiles)
  const cols = items.length === 1 ? 1 : items.length <= 4 ? 2 : 3;
  const rows = Math.ceil(items.length / cols);
  const gap = 18;
  const gridX = 58;
  const gridY = 216;
  const gridW = W - 116;
  const gridH = 330;
  const cardW = (gridW - gap * (cols - 1)) / cols;
  const cardH = Math.min(156, (gridH - gap * (rows - 1)) / rows);

  items.forEach((entry, idx) => {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const x = gridX + col * (cardW + gap);
    const y = gridY + row * (cardH + gap);
    const curItem = entry.ranked?.[entry.selectedIndex || 0] || { dish: entry.dish, relation: entry.relation };
    const d = curItem.dish || entry.dish;
    const rel = curItem.relation || entry.relation;

    c.fillStyle = '#121216';
    c.fillRect(x, y, cardW, cardH);
    c.strokeStyle = idx === 0 ? '#FF3B30' : '#27272A';
    c.lineWidth = idx === 0 ? 1.5 : 1;
    c.strokeRect(x + 0.5, y + 0.5, cardW - 1, cardH - 1);

    c.fillStyle = '#A1A1AA';
    c.font = '600 12px "JetBrains Mono", ui-monospace, monospace';
    c.fillText(`${entry.flag ? `${entry.flag}  ` : ''}${(entry.label || '').toUpperCase()}`, x + 18, y + 30);

    c.fillStyle = '#FFFFFF';
    c.font = `700 ${cols === 3 ? 21 : 25}px Inter, -apple-system, system-ui, sans-serif`;
    const nm = (d?.name || '').length > (cols === 3 ? 24 : 32)
      ? `${(d?.name || '').slice(0, cols === 3 ? 23 : 31)}…`
      : (d?.name || '');
    c.fillText(nm, x + 18, y + (cols === 3 ? 68 : 72));

    c.fillStyle = '#FF3B30';
    c.font = '600 11px "JetBrains Mono", ui-monospace, monospace';
    c.fillText((rel?.kinshipLabel || 'CLOSE EQUIVALENT').toUpperCase(), x + 18, y + cardH - 42);

    const why = (rel?.whatStays || []).slice(0, 2).join(' · ');
    if (why) {
      c.fillStyle = '#71717A';
      c.font = '500 13px Inter, -apple-system, system-ui, sans-serif';
      const maxChars = cols === 3 ? 34 : 52;
      c.fillText(why.length > maxChars ? `${why.slice(0, maxChars - 1)}…` : why, x + 18, y + cardH - 18);
    }
  });

  // Footer
  c.fillStyle = '#71717A';
  c.font = '500 13px "JetBrains Mono", ui-monospace, monospace';
  c.fillText('EXPLORE 15,000+ DISHES ACROSS 213 COUNTRIES · FOODMAP.LOL', 58, H - 46);
  c.textAlign = 'right';
  c.fillStyle = '#A1A1AA';
  c.fillText('made by tensorfish', W - 58, H - 46);
  c.textAlign = 'left';

  const slug = origin.name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'dish';
  const fileName = `foodmap-${slug}.png`;

  cv.toBlob(async (blob) => {
    if (!blob) return;
    let shared = false;
    try {
      const file = new File([blob], fileName, { type: 'image/png' });
      if (navigator.canShare?.({ files: [file] }) && navigator.share) {
        await navigator.share({ title: `${origin.name} around the world — foodmap.lol`, url: buildShareUrl(), files: [file] });
        shared = true;
      }
    } catch {}
    if (!shared) {
      const objUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = objUrl;
      a.download = fileName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(objUrl), 2500);
    }
    audio.tick(1.16);
    if (btnEl) {
      const prev = btnEl.textContent;
      btnEl.textContent = 'Saved ✓';
      btnEl.classList.add('is-copied');
      setTimeout(() => {
        if (btnEl.isConnected) {
          btnEl.textContent = prev;
          btnEl.classList.remove('is-copied');
        }
      }, 1800);
    }
  }, 'image/png');
}

function applyUrlDeepLink() {
  if (!state.engine) return false;
  const params = new URLSearchParams(window.location.search);
  const dishQuery = (params.get('dish') || '').trim();
  const compareRaw = (params.get('compare') || '').trim();
  const planeRaw = (params.get('plane') || '').trim().toLowerCase();
  const variant = params.get('variant');
  if (!dishQuery && !variant) return false;

  let dish = variant ? state.engine.getDish(state.engine.variants.rowFor(variant)) : null;
  if (variant && !dish) return false;
  if (!dish && dishQuery) {
    if (/^\d+$/.test(dishQuery)) {
      dish = state.engine.getDish(Number(dishQuery));
    }
    if (!dish) {
      const hits = state.engine.searchDishes(dishQuery, { limit: 8 });
      const qLow = dishQuery.toLowerCase();
      dish = hits.find((h) => h.name.toLowerCase() === qLow) || hits[0] || null;
    }
  }
  if (!dish) return false;
  if (params.get('veg') === '1') {
    state.vegOnly = true;
    state.curatedIdeas = [];
    els.vegBtn.classList.add('is-on');
    els.vegBtn.setAttribute('aria-pressed', 'true');
  }

  commitTransition(dish, {
    fromDish: null,
    viaForce: '',
    viaSummary: cleanCulinaryNote(dish),
    showLastMove: false,
    animateOrigin: false,
  });

  if (planeRaw === 'palate' || planeRaw === 'flavor') {
    setPlane('palate');
  } else if (planeRaw === 'craft' || planeRaw === 'method') {
    setPlane('craft');
  } else if (compareRaw) {
    const codes = compareRaw.split(',').map((s) => s.trim().toLowerCase()).filter(Boolean).slice(0, MAX_COMPARED_COUNTRIES);
    // Add in reverse so the first listed country becomes active
    for (let i = codes.length - 1; i >= 0; i--) {
      const c = getCountryById(codes[i]);
      if (c) toggleCompareTarget({ type: 'country', id: c.id, country: c }, { forceAdd: true });
    }
    const first = state.comparedTargets[0];
    if (first?.country) {
      state.canvas?.globe?.centerOnPoint(first.country.lat, first.country.lon, { instant: true });
    }
  }
  return true;
}

// ==========================================================================
// Subtle Post-Exploration Feedback Nudge & Compact Feedback Modal
// ==========================================================================
const FB_PLACEHOLDERS = {
  missing_dish: 'e.g. Please add a classic dish from your country or region…',
  bad_match: 'e.g. Which cross-country match felt off, and what would fit better?',
  wrong_country: 'e.g. Which dish is listed under the wrong country?',
  idea: 'e.g. Feature idea, UI tweak, or general impression…',
};

const feedbackState = {
  bootTs: performance.now(),
  didSearch: false,
  exploreActions: 0,
  lastQuery: '',
  kind: 'missing_dish',
  rating: 0,
  openedAt: 0,
  submitting: false,
  nudgeTimer: 0,
  nudgeShownThisSession: false,
};

function getFeedbackPref() {
  try { return localStorage.getItem(STORAGE_FEEDBACK) || ''; } catch { return ''; }
}

function setFeedbackPref(val) {
  try { localStorage.setItem(STORAGE_FEEDBACK, val); } catch {}
}

function isAnyOverlayOpen() {
  return Boolean(
    state.tourActive ||
      (els.searchBackdrop && !els.searchBackdrop.hidden) ||
      (els.specBackdrop && !els.specBackdrop.hidden) ||
      (els.placeBackdrop && !els.placeBackdrop.hidden) ||
      (els.savedBackdrop && !els.savedBackdrop.hidden) ||
      (els.feedbackBackdrop && !els.feedbackBackdrop.hidden)
  );
}

function noteFeedbackEngagement(type, query = '') {
  if (type === 'search') {
    feedbackState.didSearch = true;
    feedbackState.lastQuery = cleanSearchText(query);
  }
  feedbackState.exploreActions += 1;
  scheduleFeedbackNudgeCheck();
}

function scheduleFeedbackNudgeCheck(delayMs = 4500) {
  if (feedbackState.nudgeShownThisSession || getFeedbackPref()) return;
  if (feedbackState.nudgeTimer) clearTimeout(feedbackState.nudgeTimer);
  feedbackState.nudgeTimer = setTimeout(() => {
    feedbackState.nudgeTimer = 0;
    maybeShowFeedbackNudge();
  }, delayMs);
}

function maybeShowFeedbackNudge() {
  if (!els.feedbackNudge || feedbackState.nudgeShownThisSession || getFeedbackPref()) return;
  const elapsed = performance.now() - feedbackState.bootTs;
  const searchReady = feedbackState.didSearch && feedbackState.exploreActions >= 2 && elapsed >= 22_000;
  const browseReady = feedbackState.exploreActions >= 4 && elapsed >= 35_000;
  if (!searchReady && !browseReady) {
    if (feedbackState.didSearch || feedbackState.exploreActions >= 2) {
      scheduleFeedbackNudgeCheck(8000);
    }
    return;
  }
  if (isAnyOverlayOpen() || state.discovery) {
    scheduleFeedbackNudgeCheck(6000);
    return;
  }
  feedbackState.nudgeShownThisSession = true;
  els.feedbackNudge.hidden = false;
}

function dismissFeedbackNudge({ persist = true } = {}) {
  if (els.feedbackNudge) els.feedbackNudge.hidden = true;
  if (persist) setFeedbackPref('dismissed');
}

function getFeedbackContextSnapshot() {
  const dish = getCurrentDish();
  const dishName = dish?.name || '';
  const compared = state.comparedTargets.map((c) => c.label).filter(Boolean);
  const country = compared.length
    ? compared.slice(0, 3).join(', ')
    : (dish?.countryName || placeState.target?.country?.name || '');
  const plane = state.plane || 'globe';
  const query = feedbackState.lastQuery || '';
  const parts = [];
  if (dishName) parts.push(dishName);
  if (country && country !== dishName) parts.push(country);
  if (!parts.length && query) parts.push(`Search: "${query}"`);
  return { dish: dishName, country, plane, query, summary: parts.join(' · ') };
}

function setFeedbackKind(kind) {
  feedbackState.kind = kind || 'missing_dish';
  for (const btn of els.feedbackKinds) {
    const on = btn.dataset.fbKind === feedbackState.kind;
    btn.classList.toggle('is-active', on);
    btn.setAttribute('aria-pressed', String(on));
  }
  if (els.feedbackMessage) {
    els.feedbackMessage.placeholder = FB_PLACEHOLDERS[feedbackState.kind] || FB_PLACEHOLDERS.idea;
  }
}

function setFeedbackRating(val) {
  feedbackState.rating = feedbackState.rating === val ? 0 : val;
  for (const btn of els.feedbackRateBtns) {
    const on = Number(btn.dataset.fbRate) === feedbackState.rating;
    btn.classList.toggle('is-active', on);
    btn.setAttribute('aria-pressed', String(on));
  }
}

function setFeedbackStatus(msg, kind = '') {
  if (!els.feedbackStatus) return;
  if (!msg) {
    els.feedbackStatus.hidden = true;
    els.feedbackStatus.textContent = '';
    els.feedbackStatus.className = 'fb-status';
    return;
  }
  els.feedbackStatus.hidden = false;
  els.feedbackStatus.textContent = msg;
  els.feedbackStatus.className = `fb-status ${kind === 'ok' ? 'is-ok' : 'is-error'}`;
}

function openFeedbackModal() {
  if (!els.feedbackBackdrop) return;
  setMoreMenuOpen(false);
  dismissFeedbackNudge({ persist: false });
  closeSpecSheet();
  closeSearch();
  closeSavedDrawer();
  closePlaceDrawer();

  feedbackState.openedAt = performance.now();
  feedbackState.submitting = false;
  setFeedbackKind(feedbackState.kind || 'missing_dish');
  setFeedbackRating(0);
  setFeedbackStatus('');

  if (els.feedbackMessage) els.feedbackMessage.value = '';
  if (els.feedbackWebsite) els.feedbackWebsite.value = '';
  if (els.feedbackCharCount) els.feedbackCharCount.textContent = '0 / 600';
  if (els.feedbackSubmit) {
    els.feedbackSubmit.disabled = false;
    els.feedbackSubmit.textContent = 'SEND FEEDBACK →';
  }

  const snap = getFeedbackContextSnapshot();
  if (els.feedbackCtxWrap && els.feedbackCtxText && els.feedbackIncludeCtx) {
    if (snap.summary) {
      els.feedbackCtxWrap.hidden = false;
      els.feedbackIncludeCtx.checked = true;
      els.feedbackCtxText.textContent = `Attach: ${snap.summary}`;
    } else {
      els.feedbackCtxWrap.hidden = true;
    }
  }

  els.feedbackBackdrop.hidden = false;
  state.canvas?.setPaused?.(true);
  audio.tick(1.06);
  setTimeout(() => els.feedbackMessage?.focus(), 40);
}

function closeFeedbackModal() {
  if (!els.feedbackBackdrop || els.feedbackBackdrop.hidden) return;
  els.feedbackBackdrop.hidden = true;
  state.canvas?.setPaused?.(false);
}

async function submitFeedbackForm(e) {
  e.preventDefault();
  if (feedbackState.submitting) return;
  const msg = (els.feedbackMessage?.value || '').trim();
  if (msg.length < 5) {
    setFeedbackStatus('Please write at least 5 characters.', 'error');
    els.feedbackMessage?.focus();
    return;
  }

  feedbackState.submitting = true;
  setFeedbackStatus('');
  if (els.feedbackSubmit) {
    els.feedbackSubmit.disabled = true;
    els.feedbackSubmit.textContent = 'SENDING…';
  }

  const includeCtx = Boolean(els.feedbackIncludeCtx && !els.feedbackCtxWrap?.hidden && els.feedbackIncludeCtx.checked);
  const snap = includeCtx ? getFeedbackContextSnapshot() : { dish: '', country: '', plane: '', query: '' };

  try {
    const res = await fetch('/api/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        kind: feedbackState.kind,
        rating: feedbackState.rating,
        message: msg,
        dish: snap.dish,
        country: snap.country,
        plane: snap.plane,
        query: snap.query,
        website: els.feedbackWebsite?.value || '',
        elapsedMs: Math.round(performance.now() - feedbackState.openedAt),
      }),
    });
    let data = {};
    try { data = await res.json(); } catch {}

    if (!res.ok) {
      setFeedbackStatus(data?.error || 'Could not send feedback right now.', 'error');
      feedbackState.submitting = false;
      if (els.feedbackSubmit) {
        els.feedbackSubmit.disabled = false;
        els.feedbackSubmit.textContent = 'SEND FEEDBACK →';
      }
      audio.tick(0.86);
      return;
    }

    setFeedbackPref('submitted');
    setFeedbackStatus('Sent — thank you for helping improve foodmap.lol!', 'ok');
    if (els.feedbackSubmit) els.feedbackSubmit.textContent = 'SENT ✓';
    audio.tick(1.18);
    setTimeout(() => {
      feedbackState.submitting = false;
      closeFeedbackModal();
    }, 1350);
  } catch {
    setFeedbackStatus('Offline or unable to reach server. Please try again shortly.', 'error');
    feedbackState.submitting = false;
    if (els.feedbackSubmit) {
      els.feedbackSubmit.disabled = false;
      els.feedbackSubmit.textContent = 'SEND FEEDBACK →';
    }
    audio.tick(0.86);
  }
}

function bindFeedbackEvents() {
  els.feedbackTrigger?.addEventListener('click', () => openFeedbackModal());
  els.feedbackNudgeOpen?.addEventListener('click', () => openFeedbackModal());
  els.feedbackNudgeClose?.addEventListener('click', () => {
    dismissFeedbackNudge({ persist: true });
    audio.tick(0.94);
  });
  els.feedbackNudgeDismiss?.addEventListener('click', () => {
    dismissFeedbackNudge({ persist: true });
    audio.tick(0.94);
  });
  els.feedbackClose?.addEventListener('click', closeFeedbackModal);
  els.feedbackCancel?.addEventListener('click', closeFeedbackModal);
  els.feedbackBackdrop?.addEventListener('click', (e) => {
    if (e.target === els.feedbackBackdrop) closeFeedbackModal();
  });
  for (const btn of els.feedbackKinds) {
    btn.addEventListener('click', () => {
      setFeedbackKind(btn.dataset.fbKind);
      audio.tick(1.04);
    });
  }
  for (const btn of els.feedbackRateBtns) {
    btn.addEventListener('click', () => {
      setFeedbackRating(Number(btn.dataset.fbRate));
      audio.tick(1.04);
    });
  }
  els.feedbackMessage?.addEventListener('input', () => {
    const len = els.feedbackMessage.value.length;
    if (els.feedbackCharCount) els.feedbackCharCount.textContent = `${len} / 600`;
    if (els.feedbackStatus && !els.feedbackStatus.hidden) setFeedbackStatus('');
  });
  els.feedbackForm?.addEventListener('submit', submitFeedbackForm);
}

// ==========================================================================
// Bootstrapping
// ==========================================================================
async function init() {
  state.canvas = new VectorInstrumentCanvas(els.canvas, handleCanvasFrame);

  initTheme();
  syncSoundUI();
  bindEvents();
  bindFeedbackEvents();

  try {
    const engine = await loadFlavorEngine('/model', {
      onProgress: ({ progress, loadedBytes, totalBytes, label }) => {
        const pct = Math.max(4, Math.min(100, Math.round((progress || 0) * 100)));
        els.bootPct.textContent = `${pct}%`;
        els.bootFill.style.width = `${pct}%`;
        if (label) els.bootLabel.textContent = label.toUpperCase();
        if (totalBytes) {
          els.bootBytes.textContent = `${(loadedBytes / 1048576).toFixed(2)} / ${(totalBytes / 1048576).toFixed(2)} MB`;
        }
      },
    });
    state.engine = engine;
    restoreSavedDishes(engine.variants);
    syncSavedBadge();

    const stats = engine.getStats();
    const kitchens = engine.getKitchens();
    const continents = typeof engine.getContinents === 'function' ? engine.getContinents() : [];
    const countries = typeof engine.getCountries === 'function' ? engine.getCountries() : [];
    const macroRegions = typeof engine.getMacroRegions === 'function' ? engine.getMacroRegions() : [];

    state.featuredDishes = engine.getFeaturedDishes();
    const countryCount = stats.countryCount || countries.length || stats.kitchenCount;
    els.atlasMeta.textContent = `FOODMAP.LOL · ${stats.dishCount.toLocaleString()} DISHES · ${countryCount} COUNTRIES`;
    if (els.searchTabAll) {
      els.searchTabAll.textContent = `Search All ${stats.dishCount.toLocaleString()}`;
    }

    state.canvas.setWorldData({ continents, countries, kitchens, macroRegions });
    if (typeof engine.getCraftLanes === 'function') {
      state.canvas.setCraftLanes(engine.getCraftLanes());
    }
    state.canvas.setPlane('globe', engine.getPlaneConfig('globe'));

    state.curatedIdeas = sampleDiverseDishes(8);

    state.live = createLiveClient({
      getEngine: () => state.engine,
      getDishPlace,
      renderFlagHtml,
      audio,
      onSelectDish: (dish, sourceLabel) => {
        dismissPrompt();
        commitTransition(dish, {
          viaForce: `${sourceLabel || 'LIVE'} · ${dish.kitchenName.toUpperCase()}`,
          viaSummary: cleanCulinaryNote(dish),
          showLastMove: true,
          animateOrigin: true,
        });
      },
      onSelectQuery: (q) => {
        openSearch('all', q, '', 'chip');
      },
      onTrendingUpdate: ({ popularChips }) => {
        if (Array.isArray(popularChips) && popularChips.length) {
          state.trendingChips = popularChips;
          if (!els.searchBackdrop.hidden && !state.searchQuery.trim()) {
            renderSearchBody();
          }
        }
      },
    });
    state.live.start();

    // Boot cleanly into the open World Globe without auto-selecting a random dish
    state.canvas.setGlobeOriginHidden(true);
    state.canvas.globe.centerOnPoint(22, 16, { instant: true });
    renderHeaderDishAndHistory();
    restoreOriginNode();
    syncPlaneChrome();

    const hadDeepLink = applyUrlDeepLink();
    _urlReady = true;
    if (hadDeepLink) syncShareUrl();

    els.bootPct.textContent = '100%';
    els.bootFill.style.width = '100%';
    els.bootVeil.classList.add('is-gone');
    setTimeout(() => {
      els.bootVeil.hidden = true;
      if (!hadDeepLink) maybeLaunchFirstTimeTour();
    }, 280);

    // Lazily load verified dish photo manifest in the background after boot
    onDishImagesReady(() => {
      if (state.activeSpecDishId !== null && !els.specBackdrop.hidden) {
        const d = state.engine?.getDish(state.activeSpecDishId);
        if (d && getDishPhoto(d) && !els.specScroll.querySelector('[data-dish-photo-frame]')) {
          const html = renderDishPhotoFigureHtml(d, { eager: true });
          if (html) {
            const prevScrollTop = els.specScroll.scrollTop;
            els.specScroll.insertAdjacentHTML('afterbegin', html);
            hydrateDishMedia(els.specScroll);
            if (prevScrollTop > 0) {
              const inserted = els.specScroll.firstElementChild;
              const deltaH = inserted ? inserted.getBoundingClientRect().height + 14 : 0;
              els.specScroll.scrollTop = prevScrollTop + deltaH;
            }
          }
        }
      }
      if (!els.globeCompareTray.hidden && !state.compareMinimized && !els.globeCompareTray.querySelector('[data-dish-photo-frame]')) {
        const activeKey = state.activeCompareKey || state.comparedTargets[0]?.key || null;
        const activeEntry = state.comparedTargets.find((c) => c.key === activeKey) || state.comparedTargets[0];
        const ranked = activeEntry
          ? (Array.isArray(activeEntry.ranked) && activeEntry.ranked.length
              ? activeEntry.ranked
              : [{ dish: activeEntry.dish, relation: activeEntry.relation }])
          : [];
        const selIdx = activeEntry ? Math.max(0, Math.min(ranked.length - 1, activeEntry.selectedIndex || 0)) : 0;
        const curDish = ranked[selIdx]?.dish || activeEntry?.dish || null;
        const curPhoto = curDish ? getDishPhoto(curDish) : null;
        if (curDish && curPhoto) {
          const summaryRow = els.globeCompareTray.querySelector('.gcmp-card.is-active .gcmp-summary-row');
          if (summaryRow) {
            summaryRow.insertAdjacentHTML('beforeend', renderCompareThumbHtml(curDish, curPhoto));
            hydrateDishMedia(summaryRow);
          } else {
            const activeEl = els.globeCompareTray.contains(document.activeElement) ? document.activeElement : null;
            const focusAttr = activeEl?.getAttribute('data-cmp-details')
              ? `[data-cmp-details="${activeEl.getAttribute('data-cmp-details')}"]`
              : activeEl?.getAttribute('data-cmp-origin')
                ? `[data-cmp-origin="${activeEl.getAttribute('data-cmp-origin')}"]`
                : activeEl?.getAttribute('data-cmp-action')
                  ? `[data-cmp-action="${activeEl.getAttribute('data-cmp-action')}"]`
                  : null;
            renderGlobeCompareTray({ preserveScroll: true });
            if (focusAttr) els.globeCompareTray.querySelector(focusAttr)?.focus({ preventScroll: true });
          }
        }
      }
      if (
        !els.placeBackdrop.hidden &&
        placeState.mode === 'translate' &&
        placeState.matchedDishId !== null &&
        !els.placeTranslatePanel.querySelector('[data-dish-photo-frame]')
      ) {
        const md = state.engine?.getDish(placeState.matchedDishId);
        if (md && getDishPhoto(md)) {
          const html = renderDishPhotoFigureHtml(md, { compact: true });
          const routeEl = els.placeTranslatePanel.querySelector('.ptrans-card .ptrans-route');
          if (html && routeEl) {
            const prevScrollTop = els.placeTranslatePanel.scrollTop;
            routeEl.insertAdjacentHTML('afterend', html);
            hydrateDishMedia(els.placeTranslatePanel);
            if (prevScrollTop > 0) {
              const inserted = routeEl.nextElementSibling;
              const deltaH = inserted ? inserted.getBoundingClientRect().height + 20 : 0;
              els.placeTranslatePanel.scrollTop = prevScrollTop + deltaH;
            }
          }
        }
      }
    });
    loadDishImages();
  } catch (err) {
    console.error('Failed to load foodmap.lol:', err);
    els.bootLabel.textContent = 'UNABLE TO LOAD FOODMAP';
  }
}

init();
