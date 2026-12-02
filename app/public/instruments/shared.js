/**
 * Shared Swiss Architectural Palettes & Bold Luminous Vector Primitives (V5.0)
 * Design DNA: ui-sdk.dev precision × MIT Tangible Media Group vector steering
 */

export const PALETTES = {
  dark: {
    bg: '#09090B',
    gridMinor: 'rgba(255, 255, 255, 0.026)',
    gridMajor: 'rgba(255, 255, 255, 0.055)',
    crosshair: 'rgba(255, 255, 255, 0.14)',
    ring: 'rgba(255, 255, 255, 0.10)',
    ringOuter: 'rgba(255, 255, 255, 0.24)',
    ringLabel: 'rgba(255, 255, 255, 0.42)',
    axis: 'rgba(255, 255, 255, 0.14)',
    sectorLabel: 'rgba(255, 255, 255, 0.62)',
    sectorActive: '#FFFFFF',
    arcTrack: 'rgba(255, 255, 255, 0.72)',
    ink: '#FFFFFF',
    inkMuted: '#A1A1AA',
    shaft: '#FFFFFF',
    shaftGlow: 'rgba(255, 59, 48, 0.28)',
    signal: '#FF3B30',
    signalGlow: 'rgba(255, 59, 48, 0.24)',
    signalSoft: 'rgba(255, 59, 48, 0.11)',
    add: '#4ADE80',
    constellationLine: 'rgba(255, 255, 255, 0.22)',
    constellationDot: 'rgba(255, 255, 255, 0.65)',
    surface: '#0D0D10',
    laneBg: 'rgba(130, 178, 230, 0.035)',
    laneHover: 'rgba(255, 59, 48, 0.11)',
    laneOrigin: 'rgba(148, 194, 242, 0.09)',
    dialRim: 'rgba(148, 194, 242, 0.42)',
    dialRimGlow: 'rgba(88, 148, 220, 0.14)',
    dialGrid: 'rgba(130, 178, 230, 0.16)',
    dialStroke: 'rgba(216, 232, 250, 0.34)',
    dialTick: 'rgba(186, 214, 244, 0.30)',
    dialLabel: 'rgba(218, 232, 248, 0.84)',
    dialLabelMuted: 'rgba(156, 186, 220, 0.56)',
    dialContourFill: 'rgba(51, 58, 69, 0.24)',
    dialSidebarBg: 'rgba(37, 43, 52, 0.72)',
    dialSidebarOrigin: 'rgba(51, 58, 69, 0.92)',
    dialRulerBg: 'rgba(18, 28, 42, 0.86)',
    globeFillInner: 'rgba(255, 255, 255, 0.04)',
    globeFillOuter: 'rgba(255, 255, 255, 0.008)',
    globeOceanInner: '#091628',
    globeOceanMid: '#06101E',
    globeOceanOuter: '#030811',
    globeLandFill: '#333A45',
    globeLandShade: '#252B34',
    globeCoastStroke: 'rgba(216, 232, 250, 0.58)',
    globeBorderStroke: 'rgba(206, 222, 242, 0.20)',
    globeLabelHalo: 'rgba(7, 12, 20, 0.92)',
    globeGrid: 'rgba(130, 178, 230, 0.11)',
    globeDotRGB: '255, 255, 255',
    globeDotBase: 0.17,
    globeDotGain: 0.48,
    globeRim: 'rgba(148, 194, 242, 0.38)',
    tick: 'rgba(255, 255, 255, 0.28)',
    nodeVis: 'rgba(255, 255, 255, 0.88)',
    nodeBack: 'rgba(255, 255, 255, 0.34)',
    labelVis: 'rgba(255, 255, 255, 0.78)',
    labelBack: 'rgba(255, 255, 255, 0.42)',
  },
  light: {
    bg: '#FAFAFA',
    gridMinor: 'rgba(9, 9, 11, 0.042)',
    gridMajor: 'rgba(9, 9, 11, 0.092)',
    crosshair: 'rgba(9, 9, 11, 0.22)',
    ring: 'rgba(9, 9, 11, 0.14)',
    ringOuter: 'rgba(9, 9, 11, 0.28)',
    ringLabel: 'rgba(9, 9, 11, 0.50)',
    axis: 'rgba(9, 9, 11, 0.18)',
    sectorLabel: 'rgba(9, 9, 11, 0.68)',
    sectorActive: '#09090B',
    arcTrack: 'rgba(9, 9, 11, 0.68)',
    ink: '#09090B',
    inkMuted: '#52525B',
    shaft: '#09090B',
    shaftGlow: 'rgba(229, 46, 36, 0.20)',
    signal: '#E52E24',
    signalGlow: 'rgba(229, 46, 36, 0.20)',
    signalSoft: 'rgba(229, 46, 36, 0.09)',
    add: '#15803D',
    constellationLine: 'rgba(9, 9, 11, 0.24)',
    constellationDot: 'rgba(9, 9, 11, 0.62)',
    surface: '#FFFFFF',
    laneBg: 'rgba(36, 78, 122, 0.032)',
    laneHover: 'rgba(229, 46, 36, 0.09)',
    laneOrigin: 'rgba(36, 78, 122, 0.085)',
    dialRim: 'rgba(28, 56, 86, 0.40)',
    dialRimGlow: 'rgba(36, 78, 122, 0.10)',
    dialGrid: 'rgba(36, 78, 122, 0.15)',
    dialStroke: 'rgba(30, 56, 84, 0.34)',
    dialTick: 'rgba(30, 56, 84, 0.28)',
    dialLabel: 'rgba(22, 44, 68, 0.84)',
    dialLabelMuted: 'rgba(42, 70, 102, 0.56)',
    dialContourFill: 'rgba(247, 245, 239, 0.42)',
    dialSidebarBg: 'rgba(247, 245, 239, 0.90)',
    dialSidebarOrigin: 'rgba(236, 232, 222, 0.98)',
    dialRulerBg: 'rgba(232, 240, 248, 0.92)',
    globeFillInner: 'rgba(9, 9, 11, 0.04)',
    globeFillOuter: 'rgba(9, 9, 11, 0.012)',
    globeOceanInner: '#DFEEF9',
    globeOceanMid: '#CFE3F4',
    globeOceanOuter: '#BBD6EC',
    globeLandFill: '#F7F5EF',
    globeLandShade: '#ECE8DE',
    globeCoastStroke: 'rgba(30, 56, 84, 0.44)',
    globeBorderStroke: 'rgba(30, 56, 84, 0.17)',
    globeLabelHalo: 'rgba(250, 250, 250, 0.92)',
    globeGrid: 'rgba(36, 78, 122, 0.12)',
    globeDotRGB: '9, 9, 11',
    globeDotBase: 0.24,
    globeDotGain: 0.52,
    globeRim: 'rgba(28, 56, 86, 0.36)',
    tick: 'rgba(9, 9, 11, 0.34)',
    nodeVis: 'rgba(9, 9, 11, 0.88)',
    nodeBack: 'rgba(9, 9, 11, 0.36)',
    labelVis: 'rgba(9, 9, 11, 0.82)',
    labelBack: 'rgba(9, 9, 11, 0.46)',
  },
};

let _gridCacheCanvas = null;
let _gridCacheKey = '';

export function drawDraftingGrid(ctx, W, H, pal) {
  const key = `${W}x${H}x${pal.bg}`;
  if (!_gridCacheCanvas || _gridCacheKey !== key) {
    if (typeof document !== 'undefined') {
      _gridCacheCanvas = _gridCacheCanvas || document.createElement('canvas');
      _gridCacheCanvas.width = W;
      _gridCacheCanvas.height = H;
      const gctx = _gridCacheCanvas.getContext('2d');
      const step = W < 768 ? 28 : 32;
      const major = step * 4;

      gctx.clearRect(0, 0, W, H);
      gctx.lineWidth = 1;

      gctx.strokeStyle = pal.gridMinor;
      gctx.beginPath();
      for (let x = 0; x <= W; x += step) {
        gctx.moveTo(x + 0.5, 0);
        gctx.lineTo(x + 0.5, H);
      }
      for (let y = 0; y <= H; y += step) {
        gctx.moveTo(0, y + 0.5);
        gctx.lineTo(W, y + 0.5);
      }
      gctx.stroke();

      gctx.strokeStyle = pal.gridMajor;
      gctx.beginPath();
      for (let x = 0; x <= W; x += major) {
        gctx.moveTo(x + 0.5, 0);
        gctx.lineTo(x + 0.5, H);
      }
      for (let y = 0; y <= H; y += major) {
        gctx.moveTo(0, y + 0.5);
        gctx.lineTo(W, y + 0.5);
      }
      gctx.stroke();

      gctx.strokeStyle = pal.crosshair;
      const arm = 3.5;
      gctx.beginPath();
      for (let x = major; x < W; x += major) {
        for (let y = major; y < H; y += major) {
          gctx.moveTo(x - arm, y + 0.5);
          gctx.lineTo(x + arm + 1, y + 0.5);
          gctx.moveTo(x + 0.5, y - arm);
          gctx.lineTo(x + 0.5, y + arm + 1);
        }
      }
      gctx.stroke();
      _gridCacheKey = key;
    }
  }
  if (_gridCacheCanvas) {
    ctx.drawImage(_gridCacheCanvas, 0, 0, W, H);
  }
}

/**
 * Draw an unmistakable bold 3px luminous vector arrow with streaming chevrons
 * and a large 14px #FF3B30 arrowhead from (x0, y0) to (x1, y1).
 */
export function drawBoldVectorArrow(ctx, x0, y0, x1, y1, pal, animTime, { muted = false, curveBow = 0 } = {}) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy);
  if (len < 10) return;

  ctx.save();

  // Optional gentle curve for blueprint matrix trajectories
  let ctrlX = (x0 + x1) * 0.5;
  let ctrlY = (y0 + y1) * 0.5;
  if (Math.abs(curveBow) > 0.5) {
    const nx = -dy / len;
    const ny = dx / len;
    ctrlX += nx * curveBow;
    ctrlY += ny * curveBow;
  }

  const endAng = Math.abs(curveBow) > 0.5
    ? Math.atan2(y1 - ctrlY, x1 - ctrlX)
    : Math.atan2(dy, dx);

  const headLen = muted ? 10 : 14.5;
  const headAng = 0.44;
  const shaftEndX = x1 - Math.cos(endAng) * (headLen * 0.65);
  const shaftEndY = y1 - Math.sin(endAng) * (headLen * 0.65);

  // Subtle crimson outer glow halo when active
  if (!muted) {
    ctx.strokeStyle = pal.shaftGlow;
    ctx.lineWidth = 9;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    if (Math.abs(curveBow) > 0.5) ctx.quadraticCurveTo(ctrlX, ctrlY, shaftEndX, shaftEndY);
    else ctx.lineTo(shaftEndX, shaftEndY);
    ctx.stroke();
  }

  // Bold 3.2px shaft
  ctx.strokeStyle = muted ? pal.inkMuted : pal.shaft;
  ctx.lineWidth = muted ? 1.8 : 3.2;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  if (Math.abs(curveBow) > 0.5) ctx.quadraticCurveTo(ctrlX, ctrlY, shaftEndX, shaftEndY);
  else ctx.lineTo(shaftEndX, shaftEndY);
  ctx.stroke();

  // Streaming animated directional chevrons along the shaft
  if (!muted && len > 46) {
    const phase = (animTime * 1.15) % 1;
    const count = len > 140 ? 3 : 2;
    for (let i = 0; i < count; i++) {
      const t = (phase + i / count) % 1;
      if (t < 0.16 || t > 0.84) continue;
      const u = 1 - t;
      const px = Math.abs(curveBow) > 0.5
        ? u * u * x0 + 2 * u * t * ctrlX + t * t * x1
        : x0 + dx * t;
      const py = Math.abs(curveBow) > 0.5
        ? u * u * y0 + 2 * u * t * ctrlY + t * t * y1
        : y0 + dy * t;
      const tx = Math.abs(curveBow) > 0.5
        ? 2 * u * (ctrlX - x0) + 2 * t * (x1 - ctrlX)
        : dx;
      const ty = Math.abs(curveBow) > 0.5
        ? 2 * u * (ctrlY - y0) + 2 * t * (y1 - ctrlY)
        : dy;
      const segAng = Math.atan2(ty, tx);
      const fade = Math.sin(t * Math.PI);

      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(segAng);
      ctx.strokeStyle = pal.signal;
      ctx.globalAlpha = 0.92 * fade;
      ctx.lineWidth = 2.1;
      ctx.lineCap = 'square';
      ctx.beginPath();
      ctx.moveTo(-4.5, -4.5);
      ctx.lineTo(2.5, 0);
      ctx.lineTo(-4.5, 4.5);
      ctx.stroke();
      ctx.restore();
    }
  }

  // Large unmistakable 14.5px notched #FF3B30 arrowhead
  ctx.fillStyle = muted ? pal.inkMuted : pal.signal;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - headLen * Math.cos(endAng - headAng), y1 - headLen * Math.sin(endAng - headAng));
  ctx.lineTo(x1 - headLen * 0.62 * Math.cos(endAng), y1 - headLen * 0.62 * Math.sin(endAng));
  ctx.lineTo(x1 - headLen * Math.cos(endAng + headAng), y1 - headLen * Math.sin(endAng + headAng));
  ctx.closePath();
  ctx.fill();

  ctx.restore();
}

export function drawTouchFingerRing(ctx, fx, fy, tipX, tipY, pal, { showTether = true } = {}) {
  ctx.save();
  if (showTether && Math.hypot(tipX - fx, tipY - fy) > 10) {
    ctx.setLineDash([2, 3]);
    ctx.strokeStyle = pal.signal;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(fx, fy);
    ctx.lineTo(tipX, tipY);
    ctx.stroke();
  }
  ctx.globalAlpha = 0.55;
  ctx.setLineDash([4, 3]);
  ctx.strokeStyle = pal.inkMuted;
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.arc(fx, fy, 15, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = pal.inkMuted;
  ctx.beginPath();
  ctx.arc(fx, fy, 2.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

export function drawCommitSonar(ctx, cx, cy, maxR, progress, pal) {
  if (progress <= 0 || progress >= 1) return;
  const eased = 1 - Math.pow(1 - progress, 3);
  const pulseR = maxR * (0.14 + eased * 0.94);
  const alpha = (1 - progress) * 0.52;
  ctx.save();
  ctx.strokeStyle = progress < 0.35 ? pal.signal : pal.ink;
  ctx.globalAlpha = alpha;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.arc(cx, cy, pulseR, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();
}
