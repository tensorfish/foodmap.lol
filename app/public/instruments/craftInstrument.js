/**
 * 03 CRAFT — Full-Canvas Architectural Method × Cook-Time Blueprint Matrix (V5.0)
 * Completely distinct 2D engineering drafting matrix:
 * - X-axis: Calibrated Cook-Time Ruler (10m · 20m · 30m · 45m · 60m · 90m · 120m+)
 * - Y-axis: 6 Horizontal Craft Lanes (FRESH & RAW, QUICK SKILLET, CHARRED & GRILLED,
 *           CRISP & FRIED, BROTHY & NOODLE, SLOW SIMMER)
 * - Origin dish pinned at its real (cookMinutes, craftId) coordinate with Swiss corner brackets
 * - Dragging (or 1-tapping any cell) stretches a BOLD 3.2px luminous trajectory arrow + 14.5px arrowhead
 *   with explicit "45m SIMMER -> 20m CHARRED" target crosshair telemetry!
 */

import {
  drawDraftingGrid,
  drawBoldVectorArrow,
  drawTouchFingerRing,
  drawCommitSonar,
} from './shared.js?v=11.29';

export const DEFAULT_CRAFT_LANES = [
  { id: 'fresh',   label: 'FRESH & RAW',       short: 'FRESH',   hint: 'Raw · Toss · Cure' },
  { id: 'skillet', label: 'QUICK SKILLET',     short: 'SKILLET', hint: 'Wok · Stir-Fry · Pan' },
  { id: 'charred', label: 'CHARRED & GRILLED', short: 'CHARRED', hint: 'Flame · Broil · Sear' },
  { id: 'crisp',   label: 'CRISP & FRIED',     short: 'CRISP',   hint: 'Fry · Crunch · Golden' },
  { id: 'baked',   label: 'BAKED & ROASTED',   short: 'BAKED',   hint: 'Oven · Tart · Roast' },
  { id: 'brothy',  label: 'BROTHY & NOODLE',   short: 'BROTHY',  hint: 'Broth · Steep · Bowl' },
  { id: 'simmer',  label: 'SLOW SIMMER',       short: 'SIMMER',  hint: 'Braise · Stew · Curry' },
];

const ALL_TIME_STOPS = [5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 300, 360];
const ABS_MIN_MIN = 5;
const ABS_MAX_MIN = 360;
const ABS_MIN_LOG = Math.log(ABS_MIN_MIN);
const ABS_MAX_LOG = Math.log(ABS_MAX_MIN);
const DEFAULT_MIN_LOG = Math.log(10);
const DEFAULT_MAX_LOG = Math.log(240);
const MIN_SPAN_LOG = 0.65;
const MAX_SPAN_LOG = ABS_MAX_LOG - ABS_MIN_LOG;

function formatTimeStop(min) {
  const m = Math.round(min);
  if (m < 60) return `${m}m`;
  if (m % 60 === 0) return `${m / 60}h`;
  if (m === 90) return '1.5h';
  if (m < 120) return `${m}m`;
  return `${(m / 60).toFixed(1)}h`;
}

export function minutesToNormX(minutes, minLog = DEFAULT_MIN_LOG, maxLog = DEFAULT_MAX_LOG) {
  const m = Math.max(ABS_MIN_MIN, Math.min(ABS_MAX_MIN, minutes || 35));
  return (Math.log(m) - minLog) / Math.max(0.05, maxLog - minLog);
}

export function normXToMinutes(nx, minLog = DEFAULT_MIN_LOG, maxLog = DEFAULT_MAX_LOG) {
  const clamped = Math.max(0, Math.min(1, nx));
  const raw = Math.exp(minLog + clamped * (maxLog - minLog));
  const step = raw > 180 ? 15 : 5;
  return Math.max(ABS_MIN_MIN, Math.min(ABS_MAX_MIN, Math.round(raw / step) * step));
}

export class CraftInstrument {
  constructor() {
    this.lanes = DEFAULT_CRAFT_LANES.filter((l) => l.id !== 'baked'); // Auto-expands to 7 lanes when V6 engine exposes 'baked'
    this.originPoint = { craftId: 'simmer', craftLabel: 'Slow Simmer', cookMinutes: 45 };
    this.originDishName = '';
    this.targetPoint = null;
    this.isPulling = false;
    this.inCancelZone = false;
    this.touchActive = false;
    this.fingerX = 0;
    this.fingerY = 0;
    this.tourSpotlight = false;
    this.animTime = 0;
    this.commitPulseAge = 999;
    this.lastOriginXY = { x: 400, y: 400 };
    // Zoomable & horizontally scrollable log-time horizon (5m .. 8h)
    this.viewMinLog = DEFAULT_MIN_LOG;
    this.viewMaxLog = DEFAULT_MAX_LOG;
    this.targetMinLog = DEFAULT_MIN_LOG;
    this.targetMaxLog = DEFAULT_MAX_LOG;
  }

  zoomTimeHorizon(factor, anchorNormX = 0.5, { immediate = false } = {}) {
    const curSpan = this.targetMaxLog - this.targetMinLog;
    const nextSpan = Math.max(MIN_SPAN_LOG, Math.min(MAX_SPAN_LOG, curSpan * factor));
    const anchor = Math.max(0, Math.min(1, anchorNormX));
    const anchorLog = this.targetMinLog + anchor * curSpan;
    let lo = anchorLog - anchor * nextSpan;
    let hi = lo + nextSpan;
    if (lo < ABS_MIN_LOG) {
      lo = ABS_MIN_LOG;
      hi = Math.min(ABS_MAX_LOG, lo + nextSpan);
    }
    if (hi > ABS_MAX_LOG) {
      hi = ABS_MAX_LOG;
      lo = Math.max(ABS_MIN_LOG, hi - nextSpan);
    }
    this.targetMinLog = lo;
    this.targetMaxLog = hi;
    if (immediate) {
      this.viewMinLog = lo;
      this.viewMaxLog = hi;
    }
    return this.getTimeHorizonState();
  }

  panTimeHorizon(deltaNormX, { immediate = false } = {}) {
    const span = this.targetMaxLog - this.targetMinLog;
    let lo = this.targetMinLog + deltaNormX * span;
    let hi = lo + span;
    if (lo < ABS_MIN_LOG) {
      lo = ABS_MIN_LOG;
      hi = lo + span;
    }
    if (hi > ABS_MAX_LOG) {
      hi = ABS_MAX_LOG;
      lo = hi - span;
    }
    this.targetMinLog = lo;
    this.targetMaxLog = hi;
    if (immediate) {
      this.viewMinLog = lo;
      this.viewMaxLog = hi;
    }
    return this.getTimeHorizonState();
  }

  resetTimeHorizon({ immediate = false } = {}) {
    let lo = DEFAULT_MIN_LOG;
    let hi = DEFAULT_MAX_LOG;
    const origMin = this.originPoint?.cookMinutes || 35;
    const origLog = Math.log(Math.max(ABS_MIN_MIN, Math.min(ABS_MAX_MIN, origMin)));
    if (origLog < lo) lo = Math.max(ABS_MIN_LOG, origLog - 0.15);
    if (origLog > hi) hi = Math.min(ABS_MAX_LOG, origLog + 0.20);
    this.targetMinLog = lo;
    this.targetMaxLog = hi;
    if (immediate) {
      this.viewMinLog = lo;
      this.viewMaxLog = hi;
    }
    return this.getTimeHorizonState();
  }

  ensureOriginVisible() {
    const origMin = Math.max(ABS_MIN_MIN, Math.min(ABS_MAX_MIN, this.originPoint?.cookMinutes || 35));
    const origLog = Math.log(origMin);
    const span = this.targetMaxLog - this.targetMinLog;
    if (origLog < this.targetMinLog + 0.08) {
      this.targetMinLog = Math.max(ABS_MIN_LOG, origLog - 0.18);
      this.targetMaxLog = Math.min(ABS_MAX_LOG, this.targetMinLog + span);
    } else if (origLog > this.targetMaxLog - 0.08) {
      this.targetMaxLog = Math.min(ABS_MAX_LOG, origLog + 0.18);
      this.targetMinLog = Math.max(ABS_MIN_LOG, this.targetMaxLog - span);
    }
  }

  getTimeHorizonState() {
    const minM = Math.round(Math.exp(this.targetMinLog));
    const maxM = Math.round(Math.exp(this.targetMaxLog));
    const isDefault =
      Math.abs(this.targetMinLog - DEFAULT_MIN_LOG) < 0.04 &&
      Math.abs(this.targetMaxLog - DEFAULT_MAX_LOG) < 0.04;
    return {
      minMinutes: minM,
      maxMinutes: maxM,
      label: `${formatTimeStop(minM)} → ${formatTimeStop(maxM)}`,
      isDefault,
      canPanLeft: this.targetMinLog > ABS_MIN_LOG + 0.02,
      canPanRight: this.targetMaxLog < ABS_MAX_LOG - 0.02,
      canZoomIn: this.targetMaxLog - this.targetMinLog > MIN_SPAN_LOG + 0.04,
      canZoomOut: this.targetMaxLog - this.targetMinLog < MAX_SPAN_LOG - 0.04,
    };
  }

  isPointOnTimeRuler(clientX, clientY, W, H, topSafeY) {
    const lay = this.getLayout(W, H, topSafeY);
    return (
      clientX >= lay.gridL &&
      clientX <= lay.gridR &&
      clientY >= lay.gridT - lay.rulerH - 8 &&
      clientY <= lay.gridT + 4
    );
  }

  setLanes(lanes) {
    if (!Array.isArray(lanes) || !lanes.length) return;
    this.lanes = lanes.map((l) => {
      const def = DEFAULT_CRAFT_LANES.find((d) => d.id === l.id);
      return {
        id: l.id,
        label: (l.label || def?.label || l.id).toUpperCase(),
        short: (l.short || l.shortLabel || def?.short || l.label || l.id).toUpperCase().split(' ')[0],
        hint: l.hint || def?.hint || '',
      };
    });
  }

  setOriginPoint(point, dishName = '') {
    if (point) {
      const valid = this.lanes.some((l) => l.id === point.craftId);
      this.originPoint = {
        craftId: valid ? point.craftId : this.lanes[this.lanes.length - 1].id,
        craftLabel: point.craftLabel || 'Slow Simmer',
        cookMinutes: Math.max(5, Math.round(point.cookMinutes || 35)),
      };
      this.ensureOriginVisible();
    }
    this.originDishName = dishName;
  }

  setTarget(targetPoint, { pulling = false, inCancelZone = false } = {}) {
    this.targetPoint = targetPoint;
    this.isPulling = pulling;
    this.inCancelZone = inCancelZone;
  }

  clearPull() {
    this.isPulling = false;
    this.inCancelZone = false;
    this.targetPoint = null;
    this.touchActive = false;
  }

  setTouchFinger(active, x = 0, y = 0) {
    this.touchActive = active;
    this.fingerX = x;
    this.fingerY = y;
  }

  setTourSpotlight(on) {
    this.tourSpotlight = Boolean(on);
  }

  triggerCommitPulse() {
    this.commitPulseAge = 0;
  }

  getLayout(W, H, topSafeY = 64) {
    const mobile = W < 768;
    const compact = mobile && H < 720;
    const padL = mobile ? 8 : 28;
    const padR = mobile ? 12 : 32;
    const laneLabelW = mobile ? 84 : 186;
    const rulerH = mobile ? 28 : 34;
    const bottomReserve = mobile ? 106 : 110;
    // Reserve stable HUD clearance so the time ruler NEVER hides behind #live-hud AND never jumps mid-drag!
    const minHudClear = mobile ? 142 : 146;
    const topStart = Math.max(minHudClear, topSafeY + 4);

    const gridL = padL + laneLabelW;
    const gridR = W - padR;
    const gridW = Math.max(160, gridR - gridL);

    const gridT = topStart + rulerH;
    const gridB = Math.max(gridT + 220, H - bottomReserve);
    const gridH = gridB - gridT;
    const laneH = gridH / this.lanes.length;

    return {
      mobile,
      compact,
      padL,
      padR,
      laneLabelW,
      rulerH,
      gridL,
      gridR,
      gridW,
      gridT,
      gridB,
      gridH,
      laneH,
    };
  }

  pointToScreen(craftId, minutes, W, H, topSafeY) {
    const lay = this.getLayout(W, H, topSafeY);
    const laneIdx = Math.max(0, this.lanes.findIndex((l) => l.id === craftId));
    const nx = minutesToNormX(minutes, this.viewMinLog, this.viewMaxLog);
    const x = lay.gridL + nx * lay.gridW;
    const y = lay.gridT + (laneIdx + 0.5) * lay.laneH;
    return { x, y, laneIdx, nx };
  }

  screenToMatrix(clientX, clientY, W, H, topSafeY) {
    const lay = this.getLayout(W, H, topSafeY);
    const nx = Math.max(0, Math.min(1, (clientX - lay.gridL) / lay.gridW));
    const targetMinutes = normXToMinutes(nx, this.viewMinLog, this.viewMaxLog);
    const rawLane = Math.floor((clientY - lay.gridT) / lay.laneH);
    const laneIdx = Math.max(0, Math.min(this.lanes.length - 1, rawLane));
    const lane = this.lanes[laneIdx];
    const originXY = this.pointToScreen(this.originPoint.craftId, this.originPoint.cookMinutes, W, H, topSafeY);
    const pinX = Math.max(lay.gridL + 8, Math.min(lay.gridR - 8, originXY.x));
    const distPx = Math.hypot(clientX - pinX, clientY - originXY.y);
    return {
      craftId: lane.id,
      craftLabel: lane.label,
      shortLabel: lane.short,
      targetMinutes,
      laneIdx,
      distPx,
      inMatrix: clientX >= lay.padL && clientX <= lay.gridR + 12 && clientY >= lay.gridT - 12 && clientY <= lay.gridB + 12,
    };
  }

  tick(dt) {
    this.animTime += dt;
    if (this.commitPulseAge < 0.42) this.commitPulseAge += dt;
    const f = 1 - Math.exp(-10 * dt);
    this.viewMinLog += (this.targetMinLog - this.viewMinLog) * f;
    this.viewMaxLog += (this.targetMaxLog - this.viewMaxLog) * f;
    if (Math.abs(this.viewMinLog - this.targetMinLog) < 0.0005) this.viewMinLog = this.targetMinLog;
    if (Math.abs(this.viewMaxLog - this.targetMaxLog) < 0.0005) this.viewMaxLog = this.targetMaxLog;
  }

  draw(ctx, W, H, pal, topSafeY) {
    const lay = this.getLayout(W, H, topSafeY);
    const { mobile, padL, laneLabelW, gridL, gridR, gridW, gridT, gridB, laneH } = lay;

    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, W, H);
    drawDraftingGrid(ctx, W, H, pal);

    const rawOriginXY = this.pointToScreen(this.originPoint.craftId, this.originPoint.cookMinutes, W, H, topSafeY);
    const originOffLeft = rawOriginXY.x < gridL + 6;
    const originOffRight = rawOriginXY.x > gridR - 6;
    const originXY = {
      ...rawOriginXY,
      x: Math.max(gridL + 8, Math.min(gridR - 8, rawOriginXY.x)),
      isDocked: originOffLeft || originOffRight,
    };
    this.lastOriginXY = originXY;
    const targetXY =
      this.targetPoint && this.isPulling
        ? this.pointToScreen(this.targetPoint.craftId, this.targetPoint.targetMinutes, W, H, topSafeY)
        : null;

    const activeLaneId = this.isPulling && !this.inCancelZone ? this.targetPoint?.craftId : null;

    // 0. Cartographic Marine-Slate Instrument Chassis (matches Globe's ocean/land contrast & luminous rim!)
    ctx.save();
    const chartTop = gridT - lay.rulerH;
    const chartW = gridR - padL;
    const chartH = gridB - chartTop;

    // Deep ocean-slate gradient inside the cook-time plotting chart
    const oceanGrad = ctx.createRadialGradient(
      gridL + gridW * 0.35,
      gridT + (gridB - gridT) * 0.32,
      Math.min(gridW, gridB - gridT) * 0.08,
      gridL + gridW * 0.5,
      gridT + (gridB - gridT) * 0.5,
      Math.max(gridW, gridB - gridT) * 0.82
    );
    oceanGrad.addColorStop(0, pal.globeOceanInner);
    oceanGrad.addColorStop(0.62, pal.globeOceanMid);
    oceanGrad.addColorStop(1, pal.globeOceanOuter);
    ctx.fillStyle = oceanGrad;
    ctx.fillRect(gridL, gridT, gridW, gridB - gridT);

    // Distinct cartographic land-slate sidebar for method lanes (mirrors Globe land vs sea contrast!)
    ctx.fillStyle = pal.dialSidebarBg || pal.globeLandShade;
    ctx.fillRect(padL, gridT, laneLabelW, gridB - gridT);

    // Top cook-time scale ruler strip
    ctx.fillStyle = pal.dialRulerBg || pal.surface;
    ctx.fillRect(padL, chartTop, chartW, lay.rulerH);
    ctx.restore();

    // 1. Horizontal Craft Lanes (dynamic 6 or 7 crisp cartographic bands)
    ctx.save();
    for (let i = 0; i < this.lanes.length; i++) {
      const lane = this.lanes[i];
      const y0 = gridT + i * laneH;
      const isOrigLane = lane.id === this.originPoint.craftId;
      const isTargetLane = lane.id === activeLaneId;

      // Lane band fill (subtle marine tint across chart + emphasized land-slate on origin/target sidebar)
      if (isTargetLane) {
        ctx.fillStyle = pal.laneHover;
        ctx.fillRect(padL, y0, gridR - padL, laneH);
      } else if (isOrigLane) {
        ctx.fillStyle = pal.dialSidebarOrigin || pal.laneOrigin;
        ctx.fillRect(padL, y0, laneLabelW, laneH);
        ctx.fillStyle = pal.laneOrigin;
        ctx.fillRect(gridL, y0, gridW, laneH);
      } else if (i % 2 === 1) {
        ctx.fillStyle = pal.laneBg;
        ctx.fillRect(gridL, y0, gridW, laneH);
      }

      // Top lane border hairline in Globe graticule tone
      ctx.strokeStyle = isTargetLane ? pal.signal : (pal.dialGrid || pal.axis);
      ctx.lineWidth = isTargetLane ? 1.15 : 0.85;
      ctx.beginPath();
      ctx.moveTo(padL, y0 + 0.5);
      ctx.lineTo(gridR, y0 + 0.5);
      ctx.stroke();

      // Left active indicator bar
      if (isTargetLane || isOrigLane) {
        ctx.fillStyle = isTargetLane ? pal.signal : (pal.dialRim || pal.ink);
        ctx.fillRect(padL + 1, y0 + 1, 3, laneH - 2);
      }

      // Lane Label
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.font = mobile ? '600 9.5px "JetBrains Mono", ui-monospace, monospace' : '600 10.5px "JetBrains Mono", ui-monospace, monospace';
      ctx.fillStyle = isTargetLane ? pal.signal : isOrigLane ? pal.ink : (pal.dialLabel || pal.sectorLabel);
      const labelY = mobile ? y0 + laneH * 0.5 : y0 + laneH * 0.42;
      ctx.fillText(mobile ? lane.short : lane.label, padL + 11, labelY);

      if (!mobile) {
        ctx.font = '400 9.5px "JetBrains Mono", ui-monospace, monospace';
        ctx.fillStyle = pal.dialLabelMuted || pal.ringLabel;
        ctx.fillText(lane.hint, padL + 11, y0 + laneH * 0.66);
      }
    }

    // Outer luminous cartographic frame + divider between sidebar and chart
    ctx.strokeStyle = pal.dialRim || pal.globeRim;
    ctx.lineWidth = 1.25;
    ctx.strokeRect(padL + 0.5, chartTop + 0.5, chartW - 1, chartH - 1);

    ctx.strokeStyle = pal.dialStroke || pal.globeCoastStroke;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(gridL + 0.5, chartTop);
    ctx.lineTo(gridL + 0.5, gridB);
    ctx.moveTo(padL, gridT + 0.5);
    ctx.lineTo(gridR, gridT + 0.5);
    ctx.stroke();

    // 2. Top Zoomable & Scrollable Cook-Time Ruler (5m .. 6h adaptive stops!)
    ctx.font = mobile ? '500 9px "JetBrains Mono", ui-monospace, monospace' : '600 10px "JetBrains Mono", ui-monospace, monospace';
    ctx.textBaseline = 'bottom';

    // Top-left axis legend
    ctx.textAlign = 'left';
    ctx.fillStyle = pal.dialLabelMuted || pal.ringLabel;
    ctx.fillText(mobile ? 'METHOD ↓' : 'METHOD ↓   COOK TIME ↔', padL + 11, gridT - 10);

    const activeTargetRulerX = this.isPulling && !this.inCancelZone && targetXY ? targetXY.x : null;
    const minLabelGap = mobile ? 48 : 42;
    let lastLabelX = -9999;

    for (const min of ALL_TIME_STOPS) {
      const nx = minutesToNormX(min, this.viewMinLog, this.viewMaxLog);
      if (nx < -0.01 || nx > 1.01) continue;
      const x = gridL + nx * gridW;

      // Vertical cartographic time meridian (matches Globe graticule!)
      ctx.strokeStyle = pal.dialGrid || pal.globeGrid;
      ctx.lineWidth = 0.85;
      ctx.beginPath();
      ctx.moveTo(x + 0.5, gridT);
      ctx.lineTo(x + 0.5, gridB);
      ctx.stroke();

      // Subtle square coordinate dot on origin lane intersections (echoes Globe country nodes)
      ctx.fillStyle = pal.dialTick || pal.tick;
      ctx.fillRect(x - 1.5, originXY.y - 1.5, 3, 3);

      // Ruler tick
      ctx.strokeStyle = pal.dialStroke || pal.ringOuter;
      ctx.lineWidth = 1.15;
      ctx.beginPath();
      ctx.moveTo(x + 0.5, gridT - 6);
      ctx.lineTo(x + 0.5, gridT);
      ctx.stroke();

      // Suppress static stop labels within ±38px of origin/target pill or too close to previous label
      const nearOrigin = Math.abs(x - originXY.x) < 38;
      const nearTarget = activeTargetRulerX !== null && Math.abs(x - activeTargetRulerX) < 38;
      if (nearOrigin || nearTarget || x - lastLabelX < minLabelGap) continue;
      lastLabelX = x;

      // Ruler label
      ctx.textAlign = nx < 0.04 ? 'left' : nx > 0.96 ? 'right' : 'center';
      ctx.fillStyle = pal.dialLabel || pal.sectorLabel;
      ctx.fillText(formatTimeStop(min), x, gridT - 9);
    }

    // Origin vertical time hairline marker
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = pal.crosshair;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(originXY.x + 0.5, gridT);
    ctx.lineTo(originXY.x + 0.5, gridB);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();

    const mergeRulerBadges =
      this.isPulling &&
      !this.inCancelZone &&
      targetXY &&
      Math.abs(targetXY.x - originXY.x) < 46;

    // 3. Origin Coordinate Pin + Top Ruler Origin Badge (suppressed when merged into single "60m -> 65m" pill!)
    ctx.save();
    ctx.fillStyle = pal.ink;
    ctx.beginPath();
    ctx.arc(originXY.x, originXY.y, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = pal.signal;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(originXY.x, originXY.y, 9, 0, Math.PI * 2);
    ctx.stroke();

    if (!mergeRulerBadges) {
      const origTag = `${originOffLeft ? '‹ ' : ''}${formatTimeStop(this.originPoint.cookMinutes)}${originOffRight ? ' ›' : ''}`;
      ctx.font = '600 9px "JetBrains Mono", ui-monospace, monospace';
      const otw = ctx.measureText(origTag).width + 10;
      const otx = Math.max(gridL, Math.min(gridR - otw, originXY.x - otw / 2));
      ctx.fillStyle = pal.ink;
      ctx.fillRect(otx, gridT - 19, otw, 15);
      ctx.fillStyle = pal.bg;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(origTag, otx + otw / 2, gridT - 11.5);
    }
    ctx.restore();

    // 4. Active Drag Blueprint Trajectory Arrow + Target Cell Crosshair
    if (this.isPulling && targetXY) {
      const dx = targetXY.x - originXY.x;
      const dy = targetXY.y - originXY.y;
      const dist = Math.hypot(dx, dy);

      // Highlight target vertical time line + ruler badge (merged cleanly if within ±46px of origin!)
      if (!this.inCancelZone) {
        ctx.save();
        ctx.strokeStyle = pal.signal;
        ctx.globalAlpha = 0.55;
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(targetXY.x + 0.5, gridT);
        ctx.lineTo(targetXY.x + 0.5, gridB);
        ctx.stroke();
        ctx.globalAlpha = 1;

        const oMin = Math.round(this.originPoint.cookMinutes);
        const tMin = Math.round(this.targetPoint.targetMinutes);
        const tTag = mergeRulerBadges ? `${formatTimeStop(oMin)} → ${formatTimeStop(tMin)}` : formatTimeStop(tMin);
        const anchorX = mergeRulerBadges ? (originXY.x + targetXY.x) * 0.5 : targetXY.x;
        ctx.font = '700 9.5px "JetBrains Mono", ui-monospace, monospace';
        const ttw = ctx.measureText(tTag).width + 12;
        const ttx = Math.max(gridL, Math.min(gridR - ttw, anchorX - ttw / 2));
        ctx.fillStyle = pal.signal;
        ctx.fillRect(ttx, gridT - 20, ttw, 16);
        ctx.fillStyle = '#FFFFFF';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(tTag, ttx + ttw / 2, gridT - 11.5);

        // Target coordinate reticle
        ctx.strokeStyle = pal.signal;
        ctx.lineWidth = 1.6;
        ctx.strokeRect(targetXY.x - 8, targetXY.y - 8, 16, 16);
        ctx.restore();
      }

      // Bold 3.2px Luminous Curved Trajectory Vector + Traveling Chevrons + 14.5px Arrowhead
      const bow = dist > 36 ? Math.min(34, dist * 0.14) * (dx >= 0 ? -1 : 1) : 0;
      drawBoldVectorArrow(ctx, originXY.x, originXY.y, targetXY.x, targetXY.y, pal, this.animTime, {
        muted: this.inCancelZone,
        curveBow: bow,
      });

      // Target blueprint callout pill positioned cleanly ABOVE reticle & fingertip ring
      if (!this.inCancelZone) {
        const dtMin = Math.round(this.targetPoint.targetMinutes - this.originPoint.cookMinutes);
        const dtStr = dtMin === 0 ? 'SAME TIME' : `${dtMin > 0 ? '+' : '−'}${Math.abs(dtMin)}m`;
        const pill = `${Math.round(this.targetPoint.targetMinutes)}m ${this.targetPoint.shortLabel || this.targetPoint.craftLabel} · ${dtStr}`;
        ctx.save();
        ctx.font = '700 9.5px "JetBrains Mono", ui-monospace, monospace';
        const pw = ctx.measureText(pill).width + 14;
        const ph = 20;
        let px = targetXY.x - pw / 2;
        const topAnchorY = this.touchActive ? Math.min(targetXY.y, this.fingerY) : targetXY.y;
        let py = topAnchorY - 34;
        if (py < gridT + 6) py = Math.max(targetXY.y, this.touchActive ? this.fingerY : targetXY.y) + 22;
        px = Math.max(gridL + 4, Math.min(gridR - pw - 4, px));
        ctx.fillStyle = pal.signal;
        ctx.fillRect(px, py, pw, ph);
        ctx.fillStyle = '#FFFFFF';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(pill, px + pw / 2, py + ph / 2 + 0.5);
        ctx.restore();
      }

      if (this.touchActive) {
        drawTouchFingerRing(ctx, this.fingerX, this.fingerY, targetXY.x, targetXY.y, pal, { showTether: false });
      }
    }

    // Commit sonar pulse right at the newly pinned blueprint coordinate!
    if (this.commitPulseAge < 0.40) {
      drawCommitSonar(ctx, originXY.x, originXY.y, 120, this.commitPulseAge / 0.40, pal);
    }

    // 5. First-time show-don't-tell spotlight & animated ghost drag hint on Method (consistent with Globe!)
    if (this.tourSpotlight && !this.isPulling) {
      const isDark = pal.bg === '#09090B';
      // Pick a clearly visible upper/mid lane distinct from origin so the ghost drag avoids #tour-card!
      const preferredOrder = ['charred', 'skillet', 'crisp', 'fresh', 'baked', 'brothy', 'simmer'];
      let demoLane = null;
      for (const pid of preferredOrder) {
        if (pid === this.originPoint.craftId) continue;
        const found = this.lanes.find((l) => l.id === pid);
        if (found) {
          demoLane = found;
          break;
        }
      }
      if (!demoLane) {
        demoLane = this.lanes.find((l) => l.id !== this.originPoint.craftId) || this.lanes[0];
      }
      const viewLoM = Math.exp(this.viewMinLog);
      const viewHiM = Math.exp(this.viewMaxLog);
      const midM = Math.round(Math.exp((this.viewMinLog + this.viewMaxLog) * 0.5) / 5) * 5;
      const demoMinutes = (this.originPoint.cookMinutes || 35) >= midM
        ? Math.max(5, Math.round(Math.exp(this.viewMinLog + (this.viewMaxLog - this.viewMinLog) * 0.25) / 5) * 5)
        : Math.min(480, Math.round(Math.exp(this.viewMinLog + (this.viewMaxLog - this.viewMinLog) * 0.72) / 5) * 5);
      const demoXY = demoLane ? this.pointToScreen(demoLane.id, Math.max(viewLoM, Math.min(viewHiM, demoMinutes)), W, H, topSafeY) : null;

      ctx.save();
      // Soft radial spotlight dimming the rest of the matrix so the origin dish & drag path pop unmistakably
      const spotGrad = ctx.createRadialGradient(
        originXY.x,
        originXY.y,
        36,
        originXY.x,
        originXY.y,
        Math.max(210, Math.min(W, H) * 0.48)
      );
      spotGrad.addColorStop(0, 'rgba(0, 0, 0, 0)');
      spotGrad.addColorStop(1, isDark ? 'rgba(9, 9, 11, 0.56)' : 'rgba(250, 250, 250, 0.54)');
      ctx.fillStyle = spotGrad;
      ctx.fillRect(0, 0, W, H);

      // Re-draw crisp pulsing crimson origin pin above the dim veil (matches Globe's red dot!)
      const pulseR = 10 + ((this.animTime * 15) % 13);
      const pulseAlpha = Math.max(0, 0.56 * (1 - (pulseR - 10) / 13));
      ctx.strokeStyle = `rgba(255, 59, 48, ${pulseAlpha.toFixed(3)})`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(originXY.x, originXY.y, pulseR, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = pal.signal;
      ctx.beginPath();
      ctx.arc(originXY.x, originXY.y, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = pal.ink;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(originXY.x, originXY.y, 8.5, 0, Math.PI * 2);
      ctx.stroke();

      if (demoXY) {
        const cycle = (this.animTime % 2.4) / 2.4;
        // 0..0.62 glide out, 0.62..0.82 hold at target, 0.80..1.0 fade out (identical rhythm to Globe!)
        const glide = cycle < 0.62 ? cycle / 0.62 : 1;
        const eased = glide < 0.5 ? 2 * glide * glide : 1 - Math.pow(-2 * glide + 2, 2) / 2;
        const fadeOut = cycle > 0.80 ? Math.max(0, 1 - (cycle - 0.80) / 0.20) : Math.min(1, cycle / 0.12);
        const arrived = cycle >= 0.52;

        // Re-brighten the demo lane label on the left when the glide reaches it
        const demoLaneY0 = gridT + demoXY.laneIdx * laneH;
        const demoLabelY = mobile ? demoLaneY0 + laneH * 0.5 : demoLaneY0 + laneH * 0.42;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.font = mobile ? '600 9.5px "JetBrains Mono", ui-monospace, monospace' : '600 10.5px "JetBrains Mono", ui-monospace, monospace';
        ctx.fillStyle = arrived ? pal.signal : pal.ink;
        ctx.fillText(mobile ? demoLane.short : demoLane.label, padL + 10, demoLabelY);

        const ddx = demoXY.x - originXY.x;
        const ddy = demoXY.y - originXY.y;
        const dist = Math.hypot(ddx, ddy) || 1;
        const bow = Math.min(30, dist * 0.16) * (ddx >= 0 ? -1 : 1);
        const midX = (originXY.x + demoXY.x) * 0.5 + (-ddy / dist) * bow;
        const midY = (originXY.y + demoXY.y) * 0.5 + (ddx / dist) * bow;

        const steps = 28;
        const maxStep = Math.max(1, Math.round(eased * steps));
        ctx.globalAlpha = 0.88 * fadeOut;
        ctx.strokeStyle = pal.signal;
        ctx.lineWidth = 2.2;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        let tipX = originXY.x;
        let tipY = originXY.y;
        for (let s = 0; s <= maxStep; s++) {
          const t = s / steps;
          const u = 1 - t;
          const px = u * u * originXY.x + 2 * u * t * midX + t * t * demoXY.x;
          const py = u * u * originXY.y + 2 * u * t * midY + t * t * demoXY.y;
          if (s === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
          tipX = px;
          tipY = py;
        }
        ctx.stroke();
        ctx.setLineDash([]);

        // Animated gliding cursor dot
        ctx.fillStyle = pal.signal;
        ctx.beginPath();
        ctx.arc(tipX, tipY, 5.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 1.6;
        ctx.stroke();

        // Target cell reticle & expanding pulse when glide reaches it
        if (arrived) {
          ctx.globalAlpha = 0.72 * fadeOut;
          ctx.strokeStyle = pal.signal;
          ctx.lineWidth = 1.6;
          ctx.strokeRect(demoXY.x - 8, demoXY.y - 8, 16, 16);
          ctx.beginPath();
          ctx.arc(demoXY.x, demoXY.y, 10 + (cycle - 0.52) * 14, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // Anchor #origin-node neatly near the origin pin (clamped cleanly inside the blueprint grid!)
    const nodeW = mobile ? 148 : 196;
    const nodeX = Math.max(gridL + nodeW * 0.5 + 6, Math.min(gridR - nodeW * 0.5 - 6, originXY.x));
    const nodeY = originXY.y;

    return {
      cx: nodeX,
      cy: nodeY,
      originPinX: originXY.x,
      originPinY: originXY.y,
      maxR: 160,
      hasPull: this.isPulling,
      constellationPoints: [],
    };
  }
}
