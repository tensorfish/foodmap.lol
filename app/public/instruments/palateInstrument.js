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
} from './shared.js?v=11.29';

const DEFAULT_SECTORS = [
  { angleDeg: -90, label: 'SPICY', shortLabel: 'SPICY' },
  { angleDeg: -30, label: 'RICH', shortLabel: 'RICH' },
  { angleDeg: 30, label: 'SAVORY', shortLabel: 'SAVORY' },
  { angleDeg: 90, label: 'SWEET', shortLabel: 'SWEET' },
  { angleDeg: 150, label: 'TANGY', shortLabel: 'TANGY' },
  { angleDeg: -150, label: 'AROMATIC', shortLabel: 'AROMATIC' },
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
    this.tourSpotlight = false;
    this.animTime = 0;
    this.commitPulseAge = 999;
    this.constellationCount = 0;
    this.constellationAngle = -Math.PI * 0.25;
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
    const clamped = mag > 1 ? 1 / mag : 1;
    this.targetDx = dx * clamped;
    this.targetDy = dy * clamped;
    this.isPulling = pulling;
    this.inCancelZone = inCancelZone;
    // Lock 1:1 to cursor/finger while dragging (zero rubber-band spring lag!)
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

    // 1. Spherical Cartographic Dial Body (matches Globe ocean-slate depth & atmospheric rim!)
    g.save();
    const glowGrad = g.createRadialGradient(cx, cy, maxR * 0.84, cx, cy, maxR * 1.12);
    glowGrad.addColorStop(0, pal.dialRimGlow || pal.globeFillInner);
    glowGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    g.fillStyle = glowGrad;
    g.beginPath();
    g.arc(cx, cy, maxR * 1.12, 0, Math.PI * 2);
    g.fill();

    const sphereGrad = g.createRadialGradient(
      cx - maxR * 0.24,
      cy - maxR * 0.26,
      maxR * 0.08,
      cx,
      cy,
      maxR
    );
    sphereGrad.addColorStop(0, pal.globeOceanInner);
    sphereGrad.addColorStop(0.62, pal.globeOceanMid);
    sphereGrad.addColorStop(1, pal.globeOceanOuter);
    g.fillStyle = sphereGrad;
    g.beginPath();
    g.arc(cx, cy, maxR, 0, Math.PI * 2);
    g.fill();

    // Subtle hexagonal cartographic land-slate contour inside the 50% ring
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

    // Fine 15-degree cartographic azimuth ticks around the compass rim
    g.strokeStyle = pal.dialTick || pal.tick;
    g.lineWidth = 0.85;
    g.beginPath();
    for (let deg = 0; deg < 360; deg += 15) {
      const rad = (deg * Math.PI) / 180;
      const major = deg % 30 === 0;
      const rIn = maxR - (major ? 5.5 : 3);
      g.moveTo(cx + Math.cos(rad) * rIn, cy + Math.sin(rad) * rIn);
      g.lineTo(cx + Math.cos(rad) * maxR, cy + Math.sin(rad) * maxR);
    }
    g.stroke();

    // Static concentric magnitude rings + 25/50/75/100 indices in Globe graticule ink
    const rings = [0.25, 0.5, 0.75, 1.0];
    g.font = '500 9px "JetBrains Mono", ui-monospace, monospace';
    g.textAlign = 'right';
    g.textBaseline = 'middle';
    for (const frac of rings) {
      const r = maxR * frac;
      g.strokeStyle = frac === 1 ? (pal.dialRim || pal.globeRim) : (pal.dialGrid || pal.globeGrid);
      g.lineWidth = frac === 1 ? 1.5 : 0.9;
      g.beginPath();
      g.arc(cx, cy, r, 0, Math.PI * 2);
      g.stroke();

      const lx = cx + Math.cos(-Math.PI * 0.72) * (r + 3);
      const ly = cy + Math.sin(-Math.PI * 0.72) * (r + 3);
      g.fillStyle = pal.dialLabelMuted || pal.ringLabel;
      g.fillText(String(Math.round(frac * 100)), lx - 3, ly);
    }

    // Static radial spokes + square cartographic anchor pins at the outer rim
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

      // Square pin matching Globe's country nodes
      const px = cx + cos * maxR;
      const py = cy + sin * maxR;
      g.fillStyle = pal.dialLabel || pal.nodeVis;
      g.fillRect(px - 2.2, py - 2.2, 4.4, 4.4);
    }
    g.restore();

    this._dialCache = c;
    this._dialCacheKey = key;
    return c;
  }

  draw(ctx, W, H, pal, topSafeY) {
    const geom = this.getGeometry(W, H, topSafeY);
    const { cx, cy, maxR, mobile } = geom;

    // 1. Single fast GPU blit of cached background + grid + concentric rings + spokes!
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

    // 2. Soft illuminated active sector wedge + permanent 6 outer compass labels
    ctx.save();
    if (hasPull && !this.inCancelZone) {
      ctx.fillStyle = pal.signalSoft;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, maxR * mag, pullAngle - 0.38, pullAngle + 0.38);
      ctx.closePath();
      ctx.fill();
    }

    const labelFont = mobile ? '600 9.5px "JetBrains Mono", ui-monospace, monospace' : '600 10.5px "JetBrains Mono", ui-monospace, monospace';

    for (const sec of this.sectors) {
      const rad = (sec.angleDeg * Math.PI) / 180;
      const cos = Math.cos(rad);
      const sin = Math.sin(rad);

      const labelDist = maxR + (mobile ? 17 : 22);
      let lx = cx + cos * labelDist;
      let ly = cy + sin * labelDist;

      let active = false;
      if (hasPull && !this.inCancelZone) {
        let diff = Math.abs(pullAngle - rad);
        if (diff > Math.PI) diff = Math.PI * 2 - diff;
        active = diff < 0.58;
      }

      const txt = (mobile ? (sec.shortLabel || sec.label) : sec.label).toUpperCase();
      ctx.font = active
        ? (mobile ? '700 10px "JetBrains Mono", ui-monospace, monospace' : '700 11px "JetBrains Mono", ui-monospace, monospace')
        : labelFont;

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

      if (active) {
        // Highlight outer ring tick + square pin in signal red while keeping the compass label permanently visible
        const px = cx + cos * maxR;
        const py = cy + sin * maxR;
        ctx.strokeStyle = pal.signal;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo(cx + cos * (maxR - 6), cy + sin * (maxR - 6));
        ctx.lineTo(cx + cos * (maxR + 5), cy + sin * (maxR + 5));
        ctx.stroke();
        ctx.fillStyle = pal.signal;
        ctx.fillRect(px - 3, py - 3, 6, 6);
      }

      ctx.strokeStyle = pal.globeLabelHalo;
      ctx.lineWidth = 3;
      ctx.lineJoin = 'round';
      ctx.strokeText(txt, lx, ly);
      ctx.fillStyle = active ? pal.signal : (pal.dialLabel || pal.sectorLabel);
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

      // Tip crisp badge (+82% SPICY & RICH) — placed INWARD/LATERAL of outer ring so outer axis labels NEVER disappear or collide!
      if (!this.inCancelZone && this.sectorLabel) {
        const badgeText = `+${this.intensityPct}% ${this.sectorLabel.toUpperCase()}`;
        ctx.save();
        ctx.font = '700 10px "JetBrains Mono", ui-monospace, monospace';
        const tw = ctx.measureText(badgeText).width;
        const bw = tw + 14;
        const bh = 20;

        // Keep pill inside the compass circle (inward from tip when near rim) so all 6 outer labels stay 100% clear!
        const cosP = Math.cos(pullAngle);
        const sinP = Math.sin(pullAngle);
        let bx;
        let by;

        if (mag > 0.58) {
          // Sit cleanly inside the rim, offset laterally from the shaft so it never covers the arrow tip or outer tag
          const anchorR = Math.min(mag * maxR - 22, maxR - 28);
          const ax = cx + cosP * anchorR;
          const ay = cy + sinP * anchorR;
          // Perpendicular offset away from vertical center line on near-vertical pulls, or inward on side pulls
          if (Math.abs(cosP) < 0.35) {
            bx = ax + 16;
            if (bx + bw > W - 12) bx = ax - bw - 16;
            by = ay - bh / 2;
          } else {
            bx = cosP > 0 ? ax - bw - 10 : ax + 10;
            by = ay - bh / 2 + (sinP > 0 ? -14 : 14);
          }
        } else {
          bx = tipX - bw / 2;
          by = tipY + (sinP < 0 ? -28 : 14);
          if (this.touchActive && sinP > 0.12) {
            by = tipY - 28;
            if (Math.abs(tipX - cx) < 64 && by < cy + 42) {
              bx = tipX + 20;
              by = tipY - bh / 2;
              if (bx + bw > W - 10) bx = tipX - bw - 20;
            }
          }
        }

        // Clamp strictly inside the compass vertical bounds so it never touches top/bottom compass labels
        const safeTop = Math.max(geom.topSafeY + 4, cy - maxR + 6);
        const safeBot = Math.min(geom.bottomSafeY - bh - 4, cy + maxR - bh - 6);
        bx = Math.max(10, Math.min(W - 10 - bw, bx));
        by = Math.max(safeTop, Math.min(safeBot, by));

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

    // 4. First-time show-don't-tell spotlight & animated ghost drag hint on Flavor (consistent with Globe!)
    if (this.tourSpotlight && !this.isPulling && !hasPull) {
      const isDark = pal.bg === '#09090B';
      // Pick an upper-right taste sector (e.g. -30° RICH) so the ghost drag stays completely clear of #tour-card!
      const demoSec =
        this.sectors.find((s) => Math.abs(s.angleDeg - -30) < 20) ||
        this.sectors.find((s) => s.angleDeg < 0 && s.angleDeg > -160) ||
        this.sectors[0];

      ctx.save();
      // Soft radial spotlight dimming the rest of the compass so the center dish & drag path pop unmistakably
      const spotGrad = ctx.createRadialGradient(cx, cy, Math.max(42, maxR * 0.24), cx, cy, Math.max(200, maxR * 1.18));
      spotGrad.addColorStop(0, 'rgba(0, 0, 0, 0)');
      spotGrad.addColorStop(1, isDark ? 'rgba(9, 9, 11, 0.56)' : 'rgba(250, 250, 250, 0.54)');
      ctx.fillStyle = spotGrad;
      ctx.fillRect(0, 0, W, H);

      if (demoSec) {
        const rad = (demoSec.angleDeg * Math.PI) / 180;
        const cos = Math.cos(rad);
        const sin = Math.sin(rad);
        const targetR = maxR * 0.80;
        const endX = cx + cos * targetR;
        const endY = cy + sin * targetR;

        const cycle = (this.animTime % 2.4) / 2.4;
        // 0..0.62 glide out, 0.62..0.82 hold at target, 0.80..1.0 fade out (identical rhythm to Globe!)
        const glide = cycle < 0.62 ? cycle / 0.62 : 1;
        const eased = glide < 0.5 ? 2 * glide * glide : 1 - Math.pow(-2 * glide + 2, 2) / 2;
        const fadeOut = cycle > 0.80 ? Math.max(0, 1 - (cycle - 0.80) / 0.20) : Math.min(1, cycle / 0.12);

        // Re-brighten the demo sector tick & label above the dim veil so the target taste reads crisply
        const arrived = cycle >= 0.52;
        const labelDist = maxR + (mobile ? 17 : 22);
        let lx = cx + cos * labelDist;
        let ly = cy + sin * labelDist;
        const txt = (mobile ? (demoSec.shortLabel || demoSec.label) : demoSec.label).toUpperCase();
        ctx.font = arrived
          ? (mobile ? '700 10px "JetBrains Mono", ui-monospace, monospace' : '700 11px "JetBrains Mono", ui-monospace, monospace')
          : labelFont;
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
        ctx.strokeStyle = arrived ? pal.signal : pal.ringOuter;
        ctx.lineWidth = arrived ? 2.2 : 1.4;
        ctx.beginPath();
        ctx.moveTo(cx + cos * (maxR - 5), cy + sin * (maxR - 5));
        ctx.lineTo(cx + cos * (maxR + 5), cy + sin * (maxR + 5));
        ctx.stroke();
        ctx.fillStyle = arrived ? pal.signal : pal.ink;
        ctx.fillText(txt, lx, ly);

        // Curved dashed crimson ghost drag path emerging from the center dish
        const midX = (cx + endX) * 0.5 - sin * 18;
        const midY = (cy + endY) * 0.5 + cos * 18;
        const steps = 28;
        const maxStep = Math.max(1, Math.round(eased * steps));

        ctx.globalAlpha = 0.88 * fadeOut;
        ctx.strokeStyle = pal.signal;
        ctx.lineWidth = 2.2;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        let tipX = cx;
        let tipY = cy;
        for (let s = 0; s <= maxStep; s++) {
          const t = s / steps;
          const u = 1 - t;
          const px = u * u * cx + 2 * u * t * midX + t * t * endX;
          const py = u * u * cy + 2 * u * t * midY + t * t * endY;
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

        // Subtle target pulse when glide reaches the taste direction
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

    // Spotless post-commit canvas (no dashed radial constellation lines or angle artefacts)
    return { cx, cy, maxR, hasPull, constellationPoints: [] };
  }
}
