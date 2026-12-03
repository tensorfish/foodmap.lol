/**
 * GLOBE — Full-Screen Interactive 3D World Sphere Instrument (V9.0)
 * - 2-tier Progressive Disclosure LOD (Country -> State/Region -> Major City, 0.85x -> 4.2x)
 * - Unmistakable 45° elbow-leader architectural Origin & Destination Dish Callouts on the Earth
 * - Unified Origin Pin + Origin Callout Card drag handle -> animated #FF3B30 geodesic arrow
 * - Desktop hover preview arc + Destination Callout card before dragging!
 */

import { OrthographicGlobe } from '../globe.js?v=11.39';
import { drawDraftingGrid, drawTouchFingerRing, drawCommitSonar } from './shared.js?v=11.29';

export class GlobeInstrument {
  constructor() {
    this.globe = new OrthographicGlobe();
    this.originKitchenId = null;
    this.originDishName = '';
    this.originFlag = '';
    this.originIso2 = '';
    this.originPlaceLabel = '';
    this.originHidden = false;

    this.activeTarget = null; // { type, id, label, flag, iso2, dishName, isHoverPreview }
    this.hoveredTarget = null; // { type, id }
    this.comparedTargets = []; // [{ key, type, id, label, flag, iso2, dishName, isActive }]

    this.pullStrength = 0;
    this.isPulling = false;
    this.inCancelZone = false;
    this.dragTip = null;
    this.rimPushAngle = null;
    this.tourSpotlight = false;
    this.touchActive = false;
    this.fingerX = 0;
    this.fingerY = 0;
    this.commitPulseAge = 999;
  }

  setWorldData(data) {
    this.globe.setWorldData(data);
  }

  setKitchens(kitchens, macroRegions = []) {
    this.globe.setKitchens(kitchens, macroRegions);
  }

  setOriginKitchen(kitchen, { instant = false, dishName = '', flag = '', iso2 = '', placeLabel = '' } = {}) {
    if (dishName) this.originDishName = dishName;
    if (flag !== undefined) this.originFlag = flag;
    if (iso2 !== undefined) this.originIso2 = iso2;
    if (placeLabel) this.originPlaceLabel = placeLabel;
    if (!kitchen) return;
    this.originKitchenId = kitchen.id;
    this.globe.centerOnKitchen(kitchen, { instant });
  }

  clearOriginKitchen() {
    this.originKitchenId = null;
    this.originDishName = '';
    this.originFlag = '';
    this.originIso2 = '';
    this.originPlaceLabel = '';
    this.setOriginHidden(true);
  }

  setOriginHidden(hidden) {
    this.originHidden = Boolean(hidden);
    if (this.originHidden) {
      this.globe.lastOriginHandle = null;
      this.globe.lastOriginScreen = null;
      this.globe.lastOriginCardRect = null;
      this.globe.lastOriginCloseRect = null;
    }
  }

  setActiveTarget(target) {
    this.activeTarget = target || null;
  }

  setHoveredTarget(target) {
    this.hoveredTarget = target || null;
  }

  setComparedTargets(list) {
    this.comparedTargets = Array.isArray(list) ? list : [];
  }

  setPull(dx, dy, { pulling = false, inCancelZone = false, tipX = null, tipY = null, rimPushAngle = null } = {}) {
    this.isPulling = pulling;
    this.inCancelZone = inCancelZone;
    this.pullStrength = Math.min(1, Math.hypot(dx, dy));
    this.dragTip = pulling && Number.isFinite(tipX) && Number.isFinite(tipY) ? { x: tipX, y: tipY } : null;
    this.rimPushAngle = pulling && Number.isFinite(rimPushAngle) ? rimPushAngle : null;
  }

  clearPull() {
    this.isPulling = false;
    this.inCancelZone = false;
    this.pullStrength = 0;
    this.dragTip = null;
    this.rimPushAngle = null;
    this.activeTarget = null;
    this.touchActive = false;
    this.globe.resetTilt();
  }

  setTouchFinger(active, x = 0, y = 0) {
    this.touchActive = active;
    this.fingerX = x;
    this.fingerY = y;
  }

  setTourSpotlight(on) {
    this.tourSpotlight = Boolean(on);
  }

  setConstellation() {}
  setConstellationExcludeRects() {}

  triggerCommitPulse() {
    this.commitPulseAge = 0;
  }

  getGeometry(W, H, topSafeY = 64) {
    const mobile = W < 768;
    const bottomReserve = mobile ? 98 : 100;
    const topReserve = Math.max(mobile ? 58 : 60, Math.min(topSafeY, mobile ? 106 : 104));
    const cx = W * 0.5;
    const availH = Math.max(250, H - topReserve - bottomReserve);
    const cy = topReserve + availH * 0.5;

    let R;
    if (mobile) {
      R = Math.max(W * 0.54, Math.min(W * 0.64, availH * 0.49));
    } else {
      R = Math.min(W * 0.44, (availH - 12) * 0.49);
      R = Math.max(255, Math.min(430, R));
    }

    const bottomSafeY = H - bottomReserve;
    return { cx, cy, R, maxR: Math.min(W * 0.44, R * 0.88), topSafeY: topReserve, bottomSafeY, mobile };
  }

  tick(dt) {
    this.globe.tick(dt);
    if (this.commitPulseAge < 0.42) this.commitPulseAge += dt;
  }

  draw(ctx, W, H, pal, topSafeY) {
    const geom = this.getGeometry(W, H, topSafeY);
    const { cx, cy, R, maxR, bottomSafeY } = geom;

    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, W, H);
    drawDraftingGrid(ctx, W, H, pal);

    // Subtle full-viewport equatorial + meridian hairlines
    ctx.save();
    ctx.strokeStyle = pal.axis;
    ctx.lineWidth = 0.75;
    ctx.beginPath();
    ctx.moveTo(0, cy + 0.5);
    ctx.lineTo(W, cy + 0.5);
    ctx.moveTo(cx + 0.5, 48);
    ctx.lineTo(cx + 0.5, H - 54);
    ctx.stroke();
    ctx.restore();

    this.globe.draw(ctx, cx, cy, R, pal, {
      originKitchenId: this.originHidden ? null : this.originKitchenId,
      originDishName: this.originHidden ? '' : this.originDishName,
      originFlag: this.originFlag,
      originIso2: this.originIso2,
      originPlaceLabel: this.originPlaceLabel,
      activeTarget: this.activeTarget,
      hoveredTarget: this.hoveredTarget,
      comparedTargets: this.comparedTargets,
      pullStrength: this.isPulling ? Math.max(0.25, this.pullStrength) : 0,
      isDragging: this.isPulling,
      dragTip: this.dragTip,
      rimPushAngle: this.rimPushAngle,
      tourSpotlight: this.tourSpotlight,
      touchPoint: this.touchActive && this.isPulling ? { x: this.fingerX, y: this.fingerY } : null,
      viewW: W,
      viewH: H,
      topSafeY: geom.topSafeY,
      bottomSafeY,
    });

    const pulseOrigin = this.globe.lastOriginHandle || this.globe.lastOriginScreen || { x: cx, y: cy };
    if (this.commitPulseAge < 0.40) {
      drawCommitSonar(ctx, pulseOrigin.x, pulseOrigin.y, R * 0.62, this.commitPulseAge / 0.40, pal);
    }

    if (this.touchActive && this.isPulling) {
      drawTouchFingerRing(ctx, this.fingerX, this.fingerY, this.fingerX, this.fingerY, pal, { showTether: false });
    }

    return { cx, cy, maxR, R, hasPull: this.isPulling, constellationPoints: [] };
  }
}
