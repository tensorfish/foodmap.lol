/**
 * 02 PALATE: Polar Flavor Vector Instrument (V11)
 * - 6 radial taste sectors (SPICY, RICH, SAVORY, SWEET, TANGY, AROMATIC)
 * - Cached cartographic dial body + bold vector arrow + MIT steering arc gauge
 * - Pairs with the Live Taste Property Delta Strip & context-rich Flavor HUD
 */

import {
  drawDraftingGrid,
  drawBoldVectorArrow,
  drawTouchFingerRing,
  drawCommitSonar,
} from './shared.js?v=11.32';

const DEFAULT_SECTORS = [
  { angleDeg: -90, label: 'SPICY', shortLabel: 'SPICY' },
  { angleDeg: -30, label: 'RICH', shortLabel: 'RICH' },
  { angleDeg: 30, label: 'SAVORY', shortLabel: 'SAVORY' },
  { angleDeg: 90, label: 'SWEET', shortLabel: 'SWEET' },
  { angleDeg: 150, label: 'TANGY', shortLabel: 'TANGY' },
  { angleDeg: -150, label: 'AROMATIC', shortLabel: 'AROMATIC' },
];

const MONO = '"JetBrains Mono", ui-monospace, monospace';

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
    this.tourSpotlight = false;
    this.animTime = 0;
    this.commitPulseAge = 999;
    this._dialCache = null;
    this._dialCacheKey = '';
  }

  setConfig(cfg) {
    if (cfg?.sectors?.length) {
      this.sectors = cfg.sectors;
      this._dialCacheKey = '';
    }
  }

  setPull(dx, dy, { pulling = false, inCancelZone = false } = {}) {
    const mag = Math.hypot(dx, dy);
    const k = mag > 1 ? 1 / mag : 1;
    this.targetDx = dx * k;
    this.targetDy = dy * k;
    this.isPulling = pulling;
    this.inCancelZone = inCancelZone;
    if (pulling) {
      this.currDx = this.targetDx;
      this.currDy = this.targetDy;
    }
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

  setTourSpotlight(on) {
    this.tourSpotlight = Boolean(on);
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
  }

  triggerCommitPulse() {
    this.commitPulseAge = 0;
  }

  getGeometry(W, H, topSafeY = 64) {
    const mobile = W < 768;
    const compact = mobile && H < 720;
    const bottomReserve = compact ? 114 : mobile ? 124 : 114;
    const topReserve = Math.max(mobile ? 58 : 64, topSafeY);
    const cx = W * 0.5;
    const availH = Math.max(190, H - topReserve - bottomReserve);
    const labelClear = compact ? 28 : mobile ? 32 : 40;
    const maxR = Math.max(
      compact ? 82 : mobile ? 98 : 155,
      Math.min(255, (availH - labelClear * 2) * 0.5, mobile ? W * 0.31 : W * 0.25)
    );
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
    if (this.isPulling) {
      this.currDx = this.targetDx;
      this.currDy = this.targetDy;
    } else {
      const spring = 1 - Math.exp(-28 * dt);
      this.currDx += (this.targetDx - this.currDx) * spring;
      this.currDy += (this.targetDy - this.currDy) * spring;
      if (Math.abs(this.currDx) < 0.001) this.currDx = 0;
      if (Math.abs(this.currDy) < 0.001) this.currDy = 0;
    }
    if (this.commitPulseAge < 0.42) this.commitPulseAge += dt;
  }

  #drawSectorLabel(ctx, sec, geom, W, pal, { active = false, drawHalo = true, tickOnly = false } = {}) {
    const { cx, cy, maxR, mobile } = geom;
    const rad = (sec.angleDeg * Math.PI) / 180;
    const cos = Math.cos(rad);
    const sin = Math.sin(rad);
    const txt = (mobile ? (sec.shortLabel || sec.label) : sec.label).toUpperCase();

    ctx.font = active
      ? (mobile ? `700 10px ${MONO}` : `700 11px ${MONO}`)
      : (mobile ? `600 9.5px ${MONO}` : `600 10.5px ${MONO}`);

    const labelDist = maxR + (mobile ? 17 : 22);
    let lx = cx + cos * labelDist;
    let ly = cy + sin * labelDist;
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

    if (active || tickOnly) {
      const px = cx + cos * maxR;
      const py = cy + sin * maxR;
      ctx.strokeStyle = active ? pal.signal : pal.ringOuter;
      ctx.lineWidth = active ? 2.2 : 1.4;
      ctx.beginPath();
      ctx.moveTo(cx + cos * (maxR - 6), cy + sin * (maxR - 6));
      ctx.lineTo(cx + cos * (maxR + 5), cy + sin * (maxR + 5));
      ctx.stroke();
      if (active) {
        ctx.fillStyle = pal.signal;
        ctx.fillRect(px - 3, py - 3, 6, 6);
      }
    }

    if (drawHalo) {
      ctx.strokeStyle = pal.globeLabelHalo;
      ctx.lineWidth = 3;
      ctx.lineJoin = 'round';
      ctx.strokeText(txt, lx, ly);
    }
    ctx.fillStyle = active ? pal.signal : tickOnly ? pal.ink : (pal.dialLabel || pal.sectorLabel);
    ctx.fillText(txt, lx, ly);
  }

  #ensureDialCache(W, H, pal, geom) {
    const { cx, cy, maxR } = geom;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const key = `${W}x${H}x${dpr}x${Math.round(cy)}x${Math.round(maxR)}x${pal.bg}`;
    if (this._dialCache && this._dialCacheKey === key) return this._dialCache;
    if (typeof document === 'undefined') return null;

    const c = this._dialCache || document.createElement('canvas');
    c.width = Math.round(W * dpr);
    c.height = Math.round(H * dpr);
    const g = c.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);

    g.fillStyle = pal.bg;
    g.fillRect(0, 0, W, H);
    drawDraftingGrid(g, W, H, pal);

    g.save();
    const glowGrad = g.createRadialGradient(cx, cy, maxR * 0.84, cx, cy, maxR * 1.12);
    glowGrad.addColorStop(0, pal.dialRimGlow || pal.globeFillInner);
    glowGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    g.fillStyle = glowGrad;
    g.beginPath();
    g.arc(cx, cy, maxR * 1.12, 0, Math.PI * 2);
    g.fill();

    const sphereGrad = g.createRadialGradient(cx - maxR * 0.24, cy - maxR * 0.26, maxR * 0.08, cx, cy, maxR);
    sphereGrad.addColorStop(0, pal.globeOceanInner);
    sphereGrad.addColorStop(0.62, pal.globeOceanMid);
    sphereGrad.addColorStop(1, pal.globeOceanOuter);
    g.fillStyle = sphereGrad;
    g.beginPath();
    g.arc(cx, cy, maxR, 0, Math.PI * 2);
    g.fill();

    if (this.sectors.length >= 3) {
      g.fillStyle = pal.dialContourFill || pal.laneBg;
      g.beginPath();
      for (let i = 0; i < this.sectors.length; i++) {
        const rad = (this.sectors[i].angleDeg * Math.PI) / 180;
        const hx = cx + Math.cos(rad) * (maxR * 0.50);
        const hy = cy + Math.sin(rad) * (maxR * 0.50);
        if (i === 0) g.moveTo(hx, hy);
        else g.lineTo(hx, hy);
      }
      g.closePath();
      g.fill();
    }

    g.strokeStyle = pal.dialTick || pal.tick;
    g.lineWidth = 0.85;
    g.beginPath();
    for (let deg = 0; deg < 360; deg += 15) {
      const rad = (deg * Math.PI) / 180;
      const rIn = maxR - (deg % 30 === 0 ? 5.5 : 3);
      g.moveTo(cx + Math.cos(rad) * rIn, cy + Math.sin(rad) * rIn);
      g.lineTo(cx + Math.cos(rad) * maxR, cy + Math.sin(rad) * maxR);
    }
    g.stroke();

    g.font = `500 9px ${MONO}`;
    g.textAlign = 'right';
    g.textBaseline = 'middle';
    for (const frac of [0.25, 0.5, 0.75, 1.0]) {
      const r = maxR * frac;
      g.strokeStyle = frac === 1 ? (pal.dialRim || pal.globeRim) : (pal.dialGrid || pal.globeGrid);
      g.lineWidth = frac === 1 ? 1.5 : 0.9;
      g.beginPath();
      g.arc(cx, cy, r, 0, Math.PI * 2);
      g.stroke();

      if (frac === 0.5 || frac === 1.0) {
        g.fillStyle = pal.dialLabelMuted || pal.ringLabel;
        g.fillText(String(Math.round(frac * 100)), cx + Math.cos(-Math.PI * 0.72) * (r + 3) - 3, cy + Math.sin(-Math.PI * 0.72) * (r + 3));
      }
    }

    for (const sec of this.sectors) {
      const rad = (sec.angleDeg * Math.PI) / 180;
      const cos = Math.cos(rad);
      const sin = Math.sin(rad);
      g.strokeStyle = pal.dialGrid || pal.globeGrid;
      g.lineWidth = 0.9;
      g.beginPath();
      g.moveTo(cx + cos * (maxR * 0.22), cy + sin * (maxR * 0.22));
      g.lineTo(cx + cos * maxR, cy + sin * maxR);
      g.stroke();

      g.strokeStyle = pal.dialStroke || pal.globeCoastStroke;
      g.lineWidth = 1.25;
      g.beginPath();
      g.moveTo(cx + cos * (maxR - 5), cy + sin * (maxR - 5));
      g.lineTo(cx + cos * (maxR + 4), cy + sin * (maxR + 4));
      g.stroke();

      g.fillStyle = pal.dialLabel || pal.nodeVis;
      g.fillRect(cx + cos * maxR - 2.2, cy + sin * maxR - 2.2, 4.4, 4.4);
    }
    g.restore();

    this._dialCache = c;
    this._dialCacheKey = key;
    return c;
  }

  draw(ctx, W, H, pal, topSafeY) {
    const geom = this.getGeometry(W, H, topSafeY);
    const { cx, cy, maxR } = geom;

    const dial = this.#ensureDialCache(W, H, pal, geom);
    if (dial) {
      ctx.drawImage(dial, 0, 0, W, H);
    } else {
      ctx.fillStyle = pal.bg;
      ctx.fillRect(0, 0, W, H);
      drawDraftingGrid(ctx, W, H, pal);
    }

    const mag = Math.hypot(this.currDx, this.currDy);
    const hasPull = mag > 0.025;
    const pullAngle = Math.atan2(this.currDy, this.currDx);

    ctx.save();
    if (hasPull && !this.inCancelZone) {
      ctx.fillStyle = pal.signalSoft;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, maxR * mag, pullAngle - 0.38, pullAngle + 0.38);
      ctx.closePath();
      ctx.fill();
    }

    for (const sec of this.sectors) {
      const rad = (sec.angleDeg * Math.PI) / 180;
      let active = false;
      if (hasPull && !this.inCancelZone) {
        let diff = Math.abs(pullAngle - rad);
        if (diff > Math.PI) diff = Math.PI * 2 - diff;
        active = diff < 0.58;
      }
      this.#drawSectorLabel(ctx, sec, geom, W, pal, { active, drawHalo: true });
    }
    ctx.restore();

    if (hasPull) {
      const tipX = cx + this.currDx * maxR;
      const tipY = cy + this.currDy * maxR;

      ctx.save();
      ctx.strokeStyle = pal.gridMajor;
      ctx.lineWidth = 0.85;
      ctx.beginPath();
      ctx.moveTo(tipX + 0.5, 48);
      ctx.lineTo(tipX + 0.5, H - 54);
      ctx.moveTo(0, tipY + 0.5);
      ctx.lineTo(W, tipY + 0.5);
      ctx.stroke();

      if (!this.inCancelZone && mag * maxR >= 26) {
        const arcR = mag * maxR;
        const halfTotal = 0.52;
        const halfActive = 0.17;
        ctx.strokeStyle = pal.arcTrack;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(cx, cy, arcR, pullAngle - halfTotal, pullAngle + halfTotal);
        ctx.stroke();

        ctx.strokeStyle = pal.signal;
        ctx.lineWidth = 4.2;
        ctx.beginPath();
        ctx.arc(cx, cy, arcR, pullAngle - halfActive, pullAngle + halfActive);
        ctx.stroke();

        ctx.strokeStyle = pal.arcTrack;
        ctx.lineWidth = 1.3;
        for (const tAng of [pullAngle - halfTotal, pullAngle + halfTotal]) {
          ctx.beginPath();
          ctx.moveTo(cx + Math.cos(tAng) * (arcR - 5), cy + Math.sin(tAng) * (arcR - 5));
          ctx.lineTo(cx + Math.cos(tAng) * (arcR + 5), cy + Math.sin(tAng) * (arcR + 5));
          ctx.stroke();
        }
      }
      ctx.restore();

      drawBoldVectorArrow(ctx, cx, cy, tipX, tipY, pal, this.animTime, { muted: this.inCancelZone });

      if (!this.inCancelZone && this.sectorLabel) {
        const badgeText = `+${this.intensityPct}% ${this.sectorLabel.toUpperCase()}`;
        ctx.save();
        ctx.font = `700 10px ${MONO}`;
        const bw = ctx.measureText(badgeText).width + 14;
        const bh = 20;
        const cosP = Math.cos(pullAngle);
        const sinP = Math.sin(pullAngle);
        let bx;
        let by;

        if (mag > 0.58) {
          const anchorR = Math.min(mag * maxR - 22, maxR - 28);
          const ax = cx + cosP * anchorR;
          const ay = cy + sinP * anchorR;
          if (Math.abs(cosP) < 0.35) {
            bx = ax + 16 + bw > W - 12 ? ax - bw - 16 : ax + 16;
            by = ay - bh * 0.5;
          } else {
            bx = cosP > 0 ? ax - bw - 10 : ax + 10;
            by = ay - bh * 0.5 + (sinP > 0 ? -14 : 14);
          }
        } else {
          bx = tipX - bw * 0.5;
          by = tipY + (sinP < 0 ? -28 : 14);
          if (this.touchActive && sinP > 0.12) {
            by = tipY - 28;
            if (Math.abs(tipX - cx) < 64 && by < cy + 42) {
              bx = tipX + 20 + bw > W - 10 ? tipX - bw - 20 : tipX + 20;
              by = tipY - bh * 0.5;
            }
          }
        }

        const safeTop = Math.max(geom.topSafeY + 4, cy - maxR + 6);
        const safeBot = Math.min(geom.bottomSafeY - bh - 4, cy + maxR - bh - 6);
        bx = Math.max(10, Math.min(W - 10 - bw, bx));
        by = Math.max(safeTop, Math.min(safeBot, by));

        ctx.fillStyle = pal.signal;
        ctx.fillRect(bx, by, bw, bh);
        ctx.fillStyle = '#FFFFFF';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(badgeText, bx + bw * 0.5, by + bh * 0.5 + 0.5);
        ctx.restore();
      }

      if (this.touchActive && this.isPulling) {
        drawTouchFingerRing(ctx, this.fingerX, this.fingerY, tipX, tipY, pal, { showTether: true });
      }
    }

    if (this.commitPulseAge < 0.40) {
      drawCommitSonar(ctx, cx, cy, maxR, this.commitPulseAge / 0.40, pal);
    }

    if (this.tourSpotlight && !this.isPulling && !hasPull) {
      this.#drawTourSpotlight(ctx, W, H, pal, geom);
    }

    return { cx, cy, maxR, hasPull, constellationPoints: [] };
  }

  #drawTourSpotlight(ctx, W, H, pal, geom) {
    const { cx, cy, maxR } = geom;
    const isDark = pal.bg === '#09090B';
    const demoSec =
      this.sectors.find((s) => Math.abs(s.angleDeg - -30) < 20) ||
      this.sectors.find((s) => s.angleDeg < 0 && s.angleDeg > -160) ||
      this.sectors[0];

    ctx.save();
    const spotGrad = ctx.createRadialGradient(cx, cy, Math.max(42, maxR * 0.24), cx, cy, Math.max(200, maxR * 1.18));
    spotGrad.addColorStop(0, 'rgba(0, 0, 0, 0)');
    spotGrad.addColorStop(1, isDark ? 'rgba(9, 9, 11, 0.56)' : 'rgba(250, 250, 250, 0.54)');
    ctx.fillStyle = spotGrad;
    ctx.fillRect(0, 0, W, H);

    if (demoSec) {
      const rad = (demoSec.angleDeg * Math.PI) / 180;
      const cos = Math.cos(rad);
      const sin = Math.sin(rad);
      const endX = cx + cos * (maxR * 0.80);
      const endY = cy + sin * (maxR * 0.80);
      const cycle = (this.animTime % 2.4) / 2.4;
      const glide = cycle < 0.62 ? cycle / 0.62 : 1;
      const eased = glide < 0.5 ? 2 * glide * glide : 1 - Math.pow(-2 * glide + 2, 2) * 0.5;
      const fadeOut = cycle > 0.80 ? Math.max(0, 1 - (cycle - 0.80) / 0.20) : Math.min(1, cycle / 0.12);
      const arrived = cycle >= 0.52;

      this.#drawSectorLabel(ctx, demoSec, geom, W, pal, { active: arrived, drawHalo: false, tickOnly: true });

      const midX = (cx + endX) * 0.5 - sin * 18;
      const midY = (cy + endY) * 0.5 + cos * 18;
      const maxStep = Math.max(1, Math.round(eased * 28));
      ctx.globalAlpha = 0.88 * fadeOut;
      ctx.strokeStyle = pal.signal;
      ctx.lineWidth = 2.2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      let tipX = cx;
      let tipY = cy;
      for (let s = 0; s <= maxStep; s++) {
        const t = s / 28;
        const u = 1 - t;
        tipX = u * u * cx + 2 * u * t * midX + t * t * endX;
        tipY = u * u * cy + 2 * u * t * midY + t * t * endY;
        if (s === 0) ctx.moveTo(tipX, tipY);
        else ctx.lineTo(tipX, tipY);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = pal.signal;
      ctx.beginPath();
      ctx.arc(tipX, tipY, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 1.6;
      ctx.stroke();

      if (arrived) {
        ctx.globalAlpha = 0.72 * fadeOut;
        ctx.strokeStyle = pal.signal;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(endX, endY, 10 + (cycle - 0.52) * 14, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    ctx.restore();
  }
}
