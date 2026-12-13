/**
 * Multi-Instrument Canvas Host (V9.0)
 * Routes rendering & geometry to each property-native canvas instrument:
 * - Globe  -> GlobeInstrument  (2-Tier Progressive Disclosure 3D World Sphere + Dish Callouts)
 * - Palate -> PalateInstrument (Bold MIT Polar Vector + Live Taste Deltas)
 * - Craft  -> CraftInstrument  (Architectural Method × Cook-Time Blueprint Matrix)
 */

import { PALETTES, drawDraftingGrid } from './instruments/shared.js?v=11.32';
import { GlobeInstrument } from './instruments/globeInstrument.js?v=11.40';
import { PalateInstrument } from './instruments/palateInstrument.js?v=11.33';
import { CraftInstrument } from './instruments/craftInstrument.js?v=11.33';

export class VectorInstrumentCanvas {
  constructor(canvasEl, onFrame) {
    this.canvas = canvasEl;
    this.ctx = canvasEl.getContext('2d');
    this.onFrame = onFrame;

    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = window.innerWidth;
    this.height = window.innerHeight;
    this.theme = 'dark';
    this.plane = 'globe';
    this.topSafeY = 64;
    this.originRect = null;

    this.globeInst = new GlobeInstrument();
    this.palateInst = new PalateInstrument();
    this.craftInst = new CraftInstrument();

    // Direct reference for globe hit-testing, LOD & spin
    this.globe = this.globeInst.globe;

    this.lastTime = performance.now();
    this.resize();
    window.addEventListener('resize', () => this.resize());
    requestAnimationFrame((t) => this.#loop(t));
  }

  resize() {
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = window.innerWidth;
    this.height = window.innerHeight;
    this.canvas.width = Math.round(this.width * this.dpr);
    this.canvas.height = Math.round(this.height * this.dpr);
    this.canvas.style.width = `${this.width}px`;
    this.canvas.style.height = `${this.height}px`;
  }

  setTheme(theme) {
    this.theme = theme === 'light' ? 'light' : 'dark';
  }

  setTopSafeY(y) {
    if (Number.isFinite(y)) this.topSafeY = Math.max(54, y);
  }

  setOriginRect(rect) {
    this.originRect = rect;
  }

  setWorldData(data) {
    this.globeInst.setWorldData(data);
  }

  setKitchens(kitchens, macroRegions = []) {
    this.globeInst.setKitchens(kitchens, macroRegions);
  }

  /** Map of country id to matching dishes; null restores normal globe detail. */
  setDiscoveryCounts(counts) {
    this.globe.discoveryCounts = counts;
  }

  setOriginKitchen(kitchen, opts) {
    this.globeInst.setOriginKitchen(kitchen, opts);
  }

  clearOriginKitchen() {
    this.globeInst.clearOriginKitchen();
  }

  setGlobeOriginHidden(hidden) {
    this.globeInst.setOriginHidden(hidden);
  }

  setOriginCraftPoint(point, dishName) {
    this.craftInst.setOriginPoint(point, dishName);
  }

  setCraftLanes(lanes) {
    this.craftInst.setLanes(lanes);
  }

  setActiveTarget(target) {
    this.globeInst.setActiveTarget(target);
  }

  setHoveredTarget(target) {
    this.globeInst.setHoveredTarget(target);
  }

  setComparedTargets(list) {
    this.globeInst.setComparedTargets(list);
  }

  setTourSpotlight(on) {
    this.globeInst.setTourSpotlight(on);
    this.palateInst.setTourSpotlight(on);
    this.craftInst.setTourSpotlight(on);
  }

  zoomGlobeBy(factor, opts) {
    return this.globe.zoomBy(factor, opts);
  }

  setGlobeZoom(z, opts) {
    return this.globe.setZoom(z, opts);
  }

  getGlobeZoom() {
    return this.globe.zoom;
  }

  zoomCraftHorizon(factor, anchorNormX = 0.5, opts) {
    return this.craftInst.zoomTimeHorizon(factor, anchorNormX, opts);
  }

  panCraftHorizon(deltaNormX, opts) {
    return this.craftInst.panTimeHorizon(deltaNormX, opts);
  }

  resetCraftHorizon(opts) {
    return this.craftInst.resetTimeHorizon(opts);
  }

  getCraftHorizonState() {
    return this.craftInst.getTimeHorizonState();
  }

  isPointOnCraftRuler(clientX, clientY) {
    return this.craftInst.isPointOnTimeRuler(clientX, clientY, this.width, this.height, this.topSafeY);
  }

  getCraftLayout() {
    return this.craftInst.getLayout(this.width, this.height, this.topSafeY);
  }

  setPlane(planeId, planeConfig) {
    this.plane = planeId;
    if (planeId === 'palate' && planeConfig) {
      this.palateInst.setConfig(planeConfig);
    }
    this.clearPull();
  }

  setPull(dx, dy, opts = {}) {
    if (this.plane === 'globe') this.globeInst.setPull(dx, dy, opts);
    else if (this.plane === 'palate') this.palateInst.setPull(dx, dy, opts);
  }

  setCraftTarget(targetPoint, opts = {}) {
    this.craftInst.setTarget(targetPoint, opts);
  }

  setReadout(data) {
    this.palateInst.setReadout(data);
  }

  setTouchFinger(active, x = 0, y = 0) {
    this.globeInst.setTouchFinger(active, x, y);
    this.palateInst.setTouchFinger(active, x, y);
    this.craftInst.setTouchFinger(active, x, y);
  }

  setConstellation() {}
  setConstellationExcludeRects() {}

  triggerCommitPulse() {
    if (this.plane === 'globe') this.globeInst.triggerCommitPulse();
    else if (this.plane === 'palate') this.palateInst.triggerCommitPulse();
    else if (this.plane === 'craft') this.craftInst.triggerCommitPulse();
  }

  clearPull() {
    this.globeInst.clearPull();
    this.palateInst.clearPull();
    this.craftInst.clearPull();
  }

  getGeometry() {
    if (this.plane === 'globe') return this.globeInst.getGeometry(this.width, this.height, this.topSafeY);
    if (this.plane === 'palate') return this.palateInst.getGeometry(this.width, this.height, this.topSafeY);
    if (this.plane === 'craft') {
      const xy = this.craftInst.lastOriginXY;
      return { cx: xy.x, cy: xy.y, maxR: 160, mobile: this.width < 768 };
    }
    return { cx: this.width * 0.5, cy: this.height * 0.5, maxR: 160, mobile: this.width < 768 };
  }

  screenToPull(clientX, clientY) {
    if (this.plane === 'palate') {
      return this.palateInst.screenToPull(clientX, clientY, this.width, this.height, this.topSafeY);
    }
    const { cx, cy, maxR } = this.getGeometry();
    let dx = (clientX - cx) / maxR;
    let dy = (clientY - cy) / maxR;
    const r = Math.hypot(dx, dy);
    if (r > 1) {
      dx /= r;
      dy /= r;
    }
    return { dx, dy, r: Math.min(1, r) };
  }

  screenToCraftMatrix(clientX, clientY) {
    return this.craftInst.screenToMatrix(clientX, clientY, this.width, this.height, this.topSafeY);
  }

  setPaused(paused) {
    this.paused = Boolean(paused);
    if (!this.paused) {
      this.lastTime = performance.now();
    }
  }

  #loop(now) {
    if (this.paused) {
      requestAnimationFrame((t) => this.#loop(t));
      return;
    }
    const dt = Math.min(0.05, Math.max(0.001, (now - this.lastTime) / 1000));
    this.lastTime = now;

    if (this.plane === 'globe') this.globeInst.tick(dt);
    else if (this.plane === 'palate') this.palateInst.tick(dt);
    else if (this.plane === 'craft') this.craftInst.tick(dt);

    const ctx = this.ctx;
    const pal = PALETTES[this.theme] || PALETTES.dark;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    let frame = { cx: this.width * 0.5, cy: this.height * 0.5, maxR: 160, hasPull: false, constellationPoints: [] };
    if (this.plane === 'globe') {
      frame = this.globeInst.draw(ctx, this.width, this.height, pal, this.topSafeY);
    } else if (this.plane === 'palate') {
      frame = this.palateInst.draw(ctx, this.width, this.height, pal, this.topSafeY);
    } else if (this.plane === 'craft') {
      frame = this.craftInst.draw(ctx, this.width, this.height, pal, this.topSafeY);
    } else {
      ctx.fillStyle = pal.bg;
      ctx.fillRect(0, 0, this.width, this.height);
      drawDraftingGrid(ctx, this.width, this.height, pal);
    }

    if (this.onFrame) {
      this.onFrame(frame);
    }
    requestAnimationFrame((t) => this.#loop(t));
  }
}
