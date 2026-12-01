/**
 * 02 PALATE — Bold MIT Polar Vector + Live Property Delta Instrument (V5.0)
 * - 6 radial taste sectors (FIERY, RICH, SAVORY, SPICED, BRIGHT, LIGHT)
 * - Unmistakably bold 3.2px glowing vector shaft + streaming directional chevrons + 14.5px #FF3B30 arrowhead
 * - Bold 4px MIT #FF3B30 steering arc gauge + crisp sector intensity pill
 * - Works hand-in-hand with the Live Taste Property Delta Bar Strip (Richness / Heat / Brightness / Spice)
 */

import {
  drawDraftingGrid,
  drawBoldVectorArrow,
  drawTouchFingerRing,
  drawCommitSonar,
} from './shared.js?v=9.0';

const DEFAULT_SECTORS = [
  { angleDeg: -90, label: 'FIERY', shortLabel: 'FIERY' },
  { angleDeg: -30, label: 'SILKY & RICH', shortLabel: 'RICH' },
  { angleDeg: 30, label: 'DEEPLY SAVORY', shortLabel: 'SAVORY' },
  { angleDeg: 90, label: 'WARMLY SPICED', shortLabel: 'SPICED' },
  { angleDeg: 150, label: 'BRIGHT & ZESTY', shortLabel: 'BRIGHT' },
  { angleDeg: -150, label: 'LIGHT & SWEET', shortLabel: 'LIGHT' },
];

export class PalateInstrument {
  constructor() {
    this.sectors = DEFAULT_SECTORS;
    this.targetDx = 0;
    this.targetDy = 0;
    this.currDx = 0;
    this.currDy = 0;
    this.isPulling = false;
    this.inCancelZone = false;
    this.sectorLabel = '';
    this.intensityPct = 0;
    this.touchActive = false;
    this.fingerX = 0;
    this.fingerY = 0;
    this.animTime = 0;
    this.commitPulseAge = 999;
    this.constellationCount = 0;
    this.constellationAngle = -Math.PI * 0.25;
  }

  setConfig(cfg) {
    if (cfg?.sectors?.length) this.sectors = cfg.sectors;
  }

  setPull(dx, dy, { pulling = false, inCancelZone = false } = {}) {
    const mag = Math.hypot(dx, dy);
    const clamped = mag > 1 ? 1 / mag : 1;
    this.targetDx = dx * clamped;
    this.targetDy = dy * clamped;
    this.isPulling = pulling;
    this.inCancelZone = inCancelZone;
  }

  setReadout({ sectorLabel = '', intensityPct = 0 } = {}) {
    this.sectorLabel = sectorLabel;
    this.intensityPct = intensityPct;
  }

  setTouchFinger(active, x = 0, y = 0) {
    this.touchActive = active;
    this.fingerX = x;
    this.fingerY = y;
  }

  setConstellation() {
    this.constellationCount = 0;
  }

  clearPull() {
    this.targetDx = 0;
    this.targetDy = 0;
    this.currDx = 0;
    this.currDy = 0;
    this.isPulling = false;
    this.inCancelZone = false;
    this.sectorLabel = '';
    this.intensityPct = 0;
    this.touchActive = false;
    this.constellationCount = 0;
  }

  triggerCommitPulse() {
    this.commitPulseAge = 0;
  }

  getGeometry(W, H, topSafeY = 64) {
    const mobile = W < 768;
    const compact = mobile && H < 720;
    // Leave clean room for the Live Taste Property Delta Strip above the bottom dock!
    const bottomReserve = compact ? 132 : mobile ? 148 : 136;
    const topReserve = Math.max(mobile ? 62 : 70, topSafeY);
    const cx = W * 0.5;
    const availH = Math.max(190, H - topReserve - bottomReserve);
    const labelClear = compact ? 28 : mobile ? 32 : 40;
    const maxRByH = (availH - labelClear * 2) * 0.5;
    const maxRByW = mobile ? W * 0.36 : W * 0.25;
    const maxR = Math.max(compact ? 84 : mobile ? 104 : 155, Math.min(255, maxRByH, maxRByW));
    const cy = Math.round(topReserve + availH * 0.5);
    return { cx, cy, maxR, topSafeY: topReserve, bottomSafeY: H - bottomReserve, mobile, compact };
  }

  screenToPull(clientX, clientY, W, H, topSafeY) {
    const { cx, cy, maxR } = this.getGeometry(W, H, topSafeY);
    let dx = (clientX - cx) / maxR;
    let dy = (clientY - cy) / maxR;
    const r = Math.hypot(dx, dy);
    if (r > 1) {
      dx /= r;
      dy /= r;
    }
    return { dx, dy, r: Math.min(1, r) };
  }

  tick(dt) {
    this.animTime += dt;
    const spring = 1 - Math.exp(-26 * dt);
    this.currDx += (this.targetDx - this.currDx) * spring;
    this.currDy += (this.targetDy - this.currDy) * spring;
    if (Math.abs(this.currDx) < 0.001 && !this.isPulling) this.currDx = 0;
    if (Math.abs(this.currDy) < 0.001 && !this.isPulling) this.currDy = 0;
    if (this.commitPulseAge < 0.42) this.commitPulseAge += dt;
  }

  draw(ctx, W, H, pal, topSafeY) {
    const geom = this.getGeometry(W, H, topSafeY);
    const { cx, cy, maxR, mobile } = geom;

    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, W, H);
    drawDraftingGrid(ctx, W, H, pal);

    const mag = Math.hypot(this.currDx, this.currDy);
    const hasPull = mag > 0.025;
    const pullAngle = Math.atan2(this.currDy, this.currDx);

    // 1. Concentric magnitude rings (25 / 50 / 75 / 100) + subtle active sector wedge
    ctx.save();
    if (hasPull && !this.inCancelZone) {
      // Soft illuminated crimson wedge showing active direction slice
      ctx.fillStyle = pal.signalSoft;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, maxR * mag, pullAngle - 0.38, pullAngle + 0.38);
      ctx.closePath();
      ctx.fill();
    }

    const rings = [0.25, 0.5, 0.75, 1.0];
    for (const frac of rings) {
      const r = maxR * frac;
      ctx.strokeStyle = frac === 1 ? pal.ringOuter : pal.ring;
      ctx.lineWidth = frac === 1 ? 1.15 : 0.85;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();

      const lx = cx + Math.cos(-Math.PI * 0.72) * (r + 3);
      const ly = cy + Math.sin(-Math.PI * 0.72) * (r + 3);
      ctx.font = '500 9px "JetBrains Mono", ui-monospace, monospace';
      ctx.fillStyle = pal.ringLabel;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(Math.round(frac * 100)), lx - 3, ly);
    }

    // 2. 6 Radial taste spokes + clear sector labels
    const labelFont = mobile ? '600 9.5px "JetBrains Mono", ui-monospace, monospace' : '600 10.5px "JetBrains Mono", ui-monospace, monospace';
    ctx.font = labelFont;

    for (const sec of this.sectors) {
      const rad = (sec.angleDeg * Math.PI) / 180;
      const cos = Math.cos(rad);
      const sin = Math.sin(rad);

      ctx.strokeStyle = pal.axis;
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      ctx.moveTo(cx + cos * (maxR * 0.22), cy + sin * (maxR * 0.22));
      ctx.lineTo(cx + cos * maxR, cy + sin * maxR);
      ctx.stroke();

      ctx.strokeStyle = pal.ringOuter;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(cx + cos * (maxR - 4), cy + sin * (maxR - 4));
      ctx.lineTo(cx + cos * (maxR + 4), cy + sin * (maxR + 4));
      ctx.stroke();

      const labelDist = maxR + (mobile ? 17 : 22);
      let lx = cx + cos * labelDist;
      let ly = cy + sin * labelDist;

      let active = false;
      let suppressForPill = false;
      if (hasPull && !this.inCancelZone) {
        let diff = Math.abs(pullAngle - rad);
        if (diff > Math.PI) diff = Math.PI * 2 - diff;
        active = diff < 0.62;
        // Fade/hide outer sector axis label within ±26° of active crimson tip pill so it is never sliced!
        if (diff < 0.46 && mag > 0.56) {
          suppressForPill = true;
        }
      }
      if (suppressForPill) continue;

      const txt = mobile ? (sec.shortLabel || sec.label) : sec.label;
      if (Math.abs(cos) < 0.22) {
        ctx.textAlign = 'center';
        ctx.textBaseline = sin < 0 ? 'bottom' : 'top';
        ly = sin < 0 ? Math.max(geom.topSafeY + 12, cy - maxR - (mobile ? 11 : 15)) : cy + maxR + (mobile ? 11 : 15);
      } else {
        ctx.textAlign = cos > 0 ? 'left' : 'right';
        ctx.textBaseline = 'middle';
        const tw = ctx.measureText(txt).width;
        if (cos > 0 && lx + tw > W - 8) lx = W - 8 - tw;
        if (cos < 0 && lx - tw < 8) lx = 8 + tw;
      }

      ctx.fillStyle = active ? pal.signal : pal.sectorLabel;
      ctx.fillText(txt, lx, ly);
    }
    ctx.restore();

    // 3. Active Vector + Bold MIT Arc Gauge + High-Contrast Intensity Pill
    if (hasPull) {
      const tipX = cx + this.currDx * maxR;
      const tipY = cy + this.currDy * maxR;

      // Crosshair projections
      ctx.save();
      ctx.strokeStyle = pal.gridMajor;
      ctx.lineWidth = 0.85;
      ctx.beginPath();
      ctx.moveTo(tipX + 0.5, 48);
      ctx.lineTo(tipX + 0.5, H - 54);
      ctx.moveTo(0, tipY + 0.5);
      ctx.lineTo(W, tipY + 0.5);
      ctx.stroke();
      ctx.restore();

      // MIT Steering Arc Gauge (bold 4px crimson highlight!)
      if (!this.inCancelZone && mag * maxR >= 26) {
        const arcR = mag * maxR;
        const totalSpan = 1.04;
        const activeSpan = 0.34;
        ctx.save();
        ctx.strokeStyle = pal.arcTrack;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(cx, cy, arcR, pullAngle - totalSpan / 2, pullAngle + totalSpan / 2);
        ctx.stroke();

        ctx.strokeStyle = pal.signal;
        ctx.lineWidth = 4.2;
        ctx.beginPath();
        ctx.arc(cx, cy, arcR, pullAngle - activeSpan / 2, pullAngle + activeSpan / 2);
        ctx.stroke();

        // End ticks
        for (const tAng of [pullAngle - totalSpan / 2, pullAngle + totalSpan / 2]) {
          ctx.strokeStyle = pal.arcTrack;
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          ctx.moveTo(cx + Math.cos(tAng) * (arcR - 5), cy + Math.sin(tAng) * (arcR - 5));
          ctx.lineTo(cx + Math.cos(tAng) * (arcR + 5), cy + Math.sin(tAng) * (arcR + 5));
          ctx.stroke();
        }
        ctx.restore();
      }

      // BOLD 3.2px Luminous Vector Arrow + Streaming Chevrons + 14.5px Arrowhead!
      drawBoldVectorArrow(ctx, cx, cy, tipX, tipY, pal, this.animTime, { muted: this.inCancelZone });

      // Tip crisp badge (+82% FIERY & RICH) — clear of fingertip ring on downward touch pulls!
      if (!this.inCancelZone && this.sectorLabel) {
        const badgeText = `+${this.intensityPct}% ${this.sectorLabel.toUpperCase()}`;
        ctx.save();
        ctx.font = '700 10px "JetBrains Mono", ui-monospace, monospace';
        const tw = ctx.measureText(badgeText).width;
        const bw = tw + 14;
        const bh = 20;
        let bx = tipX - bw / 2;
        let by;
        const pullingDown = Math.sin(pullAngle) > 0.12;
        if (this.touchActive && pullingDown) {
          // Place cleanly laterally beside/above tip so it NEVER overlaps the dashed fingertip ring below!
          by = tipY - 30;
          if (Math.abs(tipX - cx) < 64 && by < cy + 42) {
            // If directly south and close to #origin-node, float cleanly to the right/left of the tip
            bx = tipX + 20;
            by = tipY - bh / 2;
            if (bx + bw > W - 10) bx = tipX - bw - 20;
          }
        } else {
          by = tipY + (Math.sin(pullAngle) < 0 ? -30 : 14);
        }
        bx = Math.max(10, Math.min(W - 10 - bw, bx));
        by = Math.max(geom.topSafeY + 4, Math.min(geom.bottomSafeY - bh - 4, by));
        ctx.fillStyle = pal.signal;
        ctx.fillRect(bx, by, bw, bh);
        ctx.fillStyle = '#FFFFFF';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(badgeText, bx + bw / 2, by + bh / 2 + 0.5);
        ctx.restore();
      }

      // Dashed touch fingertip tether ring
      if (this.touchActive && this.isPulling) {
        drawTouchFingerRing(ctx, this.fingerX, this.fingerY, tipX, tipY, pal, { showTether: true });
      }
    }

    // Commit sonar pulse
    if (this.commitPulseAge < 0.40) {
      drawCommitSonar(ctx, cx, cy, maxR, this.commitPulseAge / 0.40, pal);
    }

    // Spotless post-commit canvas (no dashed radial constellation lines or angle artefacts)
    return { cx, cy, maxR, hasPull, constellationPoints: [] };
  }
}
