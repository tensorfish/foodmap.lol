/**
 * 3D Orthographic Full-Screen World Sphere with 2-Tier Progressive Disclosure LOD
 * & Unmistakable Architectural Origin/Destination Dish Callouts (V11.14)
 *
 * - Solid Natural Earth 110m filled continents & islands over shaded ocean sphere with crisp coastlines
 * - Progressive Disclosure LOD (0.25x -> 12.0x), tuned separately for mobile and desktop viewports:
 *   * Tier 1: Countries only with screen-space pin spacing so dense regions never crowd on mobile
 *   * Tier 2: Multi-region countries unfurl States/Regions/Cities as 45° diamonds with strict spacing
 *   * Tier 3: Tighter collision padding + 10° / 5° graticule for full city detail
 * - Unmistakable 45° elbow-leader architectural Dish Callouts for Origin & Destination
 * - Canvas Flag Restraint: flags rendered ONLY on Origin Callout, Destination Callout, and hovered country pin
 */

import { GLOBE_LAND_SCALE, GLOBE_LAND_RINGS, GLOBE_LAND_HOLES } from './js/globeLand.js?v=11.14';
import { GLOBE_BORDER_ARCS } from './js/globeBorders.js?v=9.4';
import { drawFlagCanvas } from './js/flags.js?v=9.4';

const DEG = Math.PI / 180;
const TAU = Math.PI * 2;
const MIN_ZOOM = 0.25;
const MAX_ZOOM = 12.0;

// Precompute Natural Earth 110m closed landmass rings on unit sphere (zero per-frame trig!)
function decodeLandRings(packed, scale) {
  const rings = [];
  const inv = 1 / scale;
  let cur = [];
  let i = 0;
  const n = packed.length;
  while (i < n) {
    const v = packed[i];
    if (v === -32768) {
      if (cur.length >= 9) rings.push(new Float32Array(cur));
      cur = [];
      i += 1;
      continue;
    }
    const lat = v * inv * DEG;
    const lon = packed[i + 1] * inv * DEG;
    const cosLat = Math.cos(lat);
    cur.push(cosLat * Math.sin(lon), Math.sin(lat), cosLat * Math.cos(lon));
    i += 2;
  }
  if (cur.length >= 9) rings.push(new Float32Array(cur));
  return rings;
}

const LAND_OUTER_RINGS = decodeLandRings(GLOBE_LAND_RINGS, GLOBE_LAND_SCALE);
const LAND_HOLE_RINGS = decodeLandRings(GLOBE_LAND_HOLES, GLOBE_LAND_SCALE);
// Reusable scratch buffers for hemisphere clipping (zero GC per frame)
const MAX_RING_VERTS = Math.max(
  ...LAND_OUTER_RINGS.map((r) => r.length / 3),
  ...LAND_HOLE_RINGS.map((r) => r.length / 3),
  16
);
const _ringX = new Float32Array(MAX_RING_VERTS);
const _ringY = new Float32Array(MAX_RING_VERTS);
const _ringZ = new Float32Array(MAX_RING_VERTS);

// Precompute Natural Earth 110m vector coastlines & country borders on unit sphere (zero per-frame trig!)
const BORDER_POLYLINES = [];
{
  let cur = [];
  let i = 0;
  const n = GLOBE_BORDER_ARCS.length;
  while (i < n) {
    const v = GLOBE_BORDER_ARCS[i];
    if (v === -32768) {
      if (cur.length >= 6) BORDER_POLYLINES.push(new Float32Array(cur));
      cur = [];
      i += 1;
      continue;
    }
    const lat = (v / 10) * DEG;
    const lon = (GLOBE_BORDER_ARCS[i + 1] / 10) * DEG;
    const cosLat = Math.cos(lat);
    cur.push(cosLat * Math.sin(lon), Math.sin(lat), cosLat * Math.cos(lon));
    i += 2;
  }
  if (cur.length >= 6) BORDER_POLYLINES.push(new Float32Array(cur));
}

function latLonToXYZ(latDeg, lonDeg) {
  const lat = latDeg * DEG;
  const lon = lonDeg * DEG;
  const c = Math.cos(lat);
  return [c * Math.sin(lon), Math.sin(lat), c * Math.cos(lon)];
}

function shortestLonDelta(fromLon, toLon) {
  return ((toLon - fromLon + 540) % 360) - 180;
}

function truncText(str, maxLen = 24) {
  const s = String(str || '').trim();
  return s.length > maxLen ? `${s.slice(0, maxLen - 1)}…` : s;
}

const KEEP_UPPER_RE = /\b(nsw|vic|wa|nt|sa|bc|nwt|cdmx|nyc|bbq|se|ne|nw|uk|us|usa|dr|uae|kl)\b/gi;

function toTitleCase(str) {
  return String(str || '')
    .toLowerCase()
    .replace(/(^|[\s/\-&(])([a-z\u00c0-\u024f])/g, (m, sep, ch) => sep + ch.toUpperCase())
    .replace(KEEP_UPPER_RE, (w) => w.toUpperCase());
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export class OrthographicGlobe {
  constructor() {
    this.rotLon = 77.21;
    this.rotLat = 24.0;
    this.targetLon = 77.21;
    this.targetLat = 24.0;
    this.baseLon = 77.21;
    this.baseLat = 24.0;

    this.zoom = 1.0;
    this.targetZoom = 1.0;

    this.velLon = 0;
    this.velLat = 0;
    this.isSpinning = false;
    this.animTime = 0;

    // 2-tier world hierarchy
    this.continents = [];
    this.continentMap = new Map();
    this.countries = [];
    this.countryMap = new Map();
    this.kitchens = [];
    this.kitchenMap = new Map();

    // Active navigation filters (synced with single-row bottom bar)
    this.activeContinentId = null;
    this.activeCountryId = null;
    this.discoveryCounts = null;

    // Projected hit-test arrays updated every frame
    this.projectedCountries = [];
    this.projectedKitchens = [];
    this.hasMultiRegionCountries = false;
    this.shownCountryIds = new Set();
    this.shownKitchenIds = new Set();
    this.lastViewW = 1024;
    this.lastOriginScreen = null;
    this.lastOriginHandle = null;
    this.lastOriginCardRect = null;
    this.lastOriginCloseRect = null;
    this.lastCompareCardRects = [];
    this.originCardAlpha = 1.0;
    this._draggingTargetAlpha = 1.0;
  }

  /**
   * Populate 2-tier World Hierarchy (supports V6 native continents/countries/kitchens AND graceful V5 fallback!)
   */
  setWorldData({ continents = [], countries = [], kitchens = [], macroRegions = [] } = {}) {
    this.kitchens = kitchens.map((k) => ({
      ...k,
      xyz: latLonToXYZ(k.lat, k.lon),
    }));
    this.kitchenMap = new Map(this.kitchens.map((k) => [k.id, k]));

    if (countries.length > 0) {
      this.countries = countries.map((c) => ({
        ...c,
        childIds: Array.isArray(c.childIds) ? c.childIds : [],
        prominence: Number.isFinite(c.prominence) ? c.prominence : 3,
        xyz: latLonToXYZ(c.lat, c.lon),
      }));
    } else {
      // Graceful fallback when running against V5 (single-tier kitchens)
      this.countries = this.kitchens.map((k) => ({
        id: k.id,
        name: k.name,
        shortName: k.shortName || k.name,
        iso2: k.iso2 || '',
        flag: k.flag || '',
        continent: k.continent || k.macroRegion || 'world',
        lat: k.lat,
        lon: k.lon,
        prominence: k.prominence || 3,
        childIds: [],
        dishCount: k.dishCount || 0,
        xyz: k.xyz,
      }));
    }
    this.countryMap = new Map(this.countries.map((c) => [c.id, c]));
    this.hasMultiRegionCountries = this.countries.some((c) => c.childIds.length > 0);

    const rawConts = continents.length > 0 ? continents : macroRegions;
    this.continents = rawConts.map((m) => ({
      id: m.id || m.name,
      name: m.name || m.id,
      shortName: m.shortName || (m.name || m.id || '').toUpperCase(),
      centerLat: Number.isFinite(m.centerLat) ? m.centerLat : 15,
      centerLon: Number.isFinite(m.centerLon) ? m.centerLon : 20,
      zoom: Number.isFinite(m.zoom) ? m.zoom : Number.isFinite(m.zoomFactor) ? m.zoomFactor : 1.75,
      countryIds: Array.isArray(m.countryIds) ? m.countryIds : [],
    }));
    this.continentMap = new Map(this.continents.map((c) => [c.id, c]));
  }

  // Backwards-compatible alias
  setKitchens(kitchens, macroRegions = []) {
    this.setWorldData({ kitchens, macroRegions });
  }

  centerOnPoint(lat, lon, { instant = false } = {}) {
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
    this.velLon = 0;
    this.velLat = 0;
    this.baseLon = lon;
    this.baseLat = clamp(lat, -50, 56);
    this.targetLon = this.baseLon;
    this.targetLat = this.baseLat;
    if (instant) {
      this.rotLon = this.targetLon;
      this.rotLat = this.targetLat;
    }
  }

  centerOnKitchen(kitchen, { instant = false } = {}) {
    if (!kitchen) return;
    this.centerOnPoint(kitchen.lat, kitchen.lon, { instant });
  }

  focusContinent(continentId, { mobile = false } = {}) {
    this.activeContinentId = continentId || null;
    this.activeCountryId = null;
    this.velLon = 0;
    this.velLat = 0;
    if (!continentId) {
      this.targetZoom = 1.0;
      return;
    }
    const cont = this.continentMap.get(continentId);
    if (cont) {
      this.centerOnPoint(cont.centerLat, cont.centerLon);
      const rawZ = cont.zoom || 1.6;
      this.targetZoom = mobile ? clamp(rawZ * 0.78, 1.25, 1.62) : clamp(rawZ * 0.92, 1.38, 1.80);
    }
  }

  focusCountry(countryId, { mobile = false, zoom = null } = {}) {
    const country = this.countryMap.get(countryId);
    if (!country) return;
    this.activeContinentId = country.continent || this.activeContinentId;
    this.activeCountryId = country.id;
    this.centerOnPoint(country.lat, country.lon);
    const hasChildren = country.childIds.length > 0;
    const defaultZ = hasChildren ? (mobile ? 2.25 : 2.35) : (mobile ? 1.70 : 1.88);
    this.targetZoom = clamp(zoom ?? defaultZ, MIN_ZOOM, MAX_ZOOM);
  }

  resetWorld() {
    this.activeContinentId = null;
    this.activeCountryId = null;
    this.targetZoom = 1.0;
  }

  /** Interactive zoom (wheel / pinch / + − buttons): 0.25x whole Earth -> 12x city close-up */
  zoomBy(factor, { immediate = false } = {}) {
    const next = clamp(this.targetZoom * factor, MIN_ZOOM, MAX_ZOOM);
    this.targetZoom = next;
    if (immediate) this.zoom = next;
    return next;
  }

  /** Inverse orthographic projection: screen (px, py) -> geographic (lat, lon) on the front hemisphere */
  #screenToLatLon(px, py, cx, cy, curR, refLat, refLon) {
    if (!Number.isFinite(curR) || curR <= 1) return null;
    let x1 = (px - cx) / curR;
    let y2 = -(py - cy) / curR;
    const r2 = x1 * x1 + y2 * y2;
    const maxR = 0.94;
    if (r2 > maxR * maxR) {
      const s = maxR / Math.sqrt(r2);
      x1 *= s;
      y2 *= s;
    }
    const z2 = Math.sqrt(Math.max(0, 1 - x1 * x1 - y2 * y2));
    const phi = refLat * DEG;
    const lam = -refLon * DEG;
    const sinP = Math.sin(phi);
    const cosP = Math.cos(phi);
    const sinL = Math.sin(lam);
    const cosL = Math.cos(lam);

    const y = y2 * cosP + z2 * sinP;
    const z1 = -y2 * sinP + z2 * cosP;
    const x = x1 * cosL - z1 * sinL;
    const z = x1 * sinL + z1 * cosL;

    return {
      lat: Math.asin(clamp(y, -1, 1)) / DEG,
      lon: Math.atan2(x, z) / DEG,
    };
  }

  /**
   * Google-Maps-style anchored zoom + optional 2-finger pan:
   * keeps the exact geographic point under (prevAnchorX, prevAnchorY) locked under (anchorX, anchorY)
   * as zoom scales by `factor`.
   */
  zoomAtPoint(
    factor,
    anchorX,
    anchorY,
    cx,
    cy,
    baseR,
    { prevAnchorX = anchorX, prevAnchorY = anchorY, immediate = false } = {}
  ) {
    const refZoom = immediate ? this.zoom : this.targetZoom;
    const nextZoom = clamp(refZoom * factor, MIN_ZOOM, MAX_ZOOM);
    const refLat = immediate ? this.rotLat : this.targetLat;
    const refLon = immediate ? this.rotLon : this.targetLon;

    const oldR = baseR * refZoom;
    const newR = baseR * nextZoom;
    const before = this.#screenToLatLon(prevAnchorX, prevAnchorY, cx, cy, oldR, refLat, refLon);

    this.targetZoom = nextZoom;
    if (immediate) this.zoom = nextZoom;

    if (before && Number.isFinite(newR) && newR > 1) {
      let x1 = (anchorX - cx) / newR;
      let y2 = -(anchorY - cy) / newR;
      const r2 = x1 * x1 + y2 * y2;
      const maxR = 0.94;
      if (r2 > maxR * maxR) {
        const s = maxR / Math.sqrt(r2);
        x1 *= s;
        y2 *= s;
      }
      const z2 = Math.sqrt(Math.max(0, 1 - x1 * x1 - y2 * y2));

      // Exact closed-form inverse orthographic solve for (nextLat, nextLon)
      // so geographic point `before` lands at exact screen pixel (anchorX, anchorY) at `newR`:
      //   x1 = cos(lat) * sin(lon - nextLon)
      //   y2 = sin(lat) * cos(nextLat) - z1 * sin(nextLat)
      //   z2 = sin(lat) * sin(nextLat) + z1 * cos(nextLat)
      const latRad = before.lat * DEG;
      const cosLat = Math.cos(latRad);
      const y = Math.sin(latRad);
      if (cosLat > 1e-4) {
        const sinDLon = clamp(x1 / cosLat, -0.9999, 0.9999);
        const dLonRad = Math.asin(sinDLon);
        const nextLon = ((before.lon - dLonRad / DEG + 540) % 360) - 180;
        const z1 = cosLat * Math.cos(dLonRad);
        const denom = y * y + z1 * z1;
        const sinP = (y * z2 - z1 * y2) / denom;
        const cosP = (y * y2 + z1 * z2) / denom;
        const nextLat = clamp(Math.atan2(sinP, cosP) / DEG, -68, 72);

        this.velLon = 0;
        this.velLat = 0;
        this.targetLon = nextLon;
        this.targetLat = nextLat;
        this.baseLon = nextLon;
        this.baseLat = nextLat;
        if (immediate) {
          this.isSpinning = true;
          this.rotLon = nextLon;
          this.rotLat = nextLat;
        }
      }
    }

    return nextZoom;
  }

  setZoom(nextZoom, { immediate = false } = {}) {
    const clamped = clamp(nextZoom, MIN_ZOOM, MAX_ZOOM);
    this.targetZoom = clamped;
    if (immediate) this.zoom = clamped;
    return clamped;
  }

  getZoom() {
    return this.zoom;
  }

  /** Continuous edge-panning rotation while dragging a vector past the globe rim */
  autoRotateStep(dLon, dLat) {
    this.isSpinning = false;
    this.velLon = 0;
    this.velLat = 0;
    this.rotLon = ((this.rotLon + dLon + 540) % 360) - 180;
    this.rotLat = clamp(this.rotLat + dLat, -58, 64);
    this.targetLon = this.rotLon;
    this.targetLat = this.rotLat;
    this.baseLon = this.rotLon;
    this.baseLat = this.rotLat;
  }

  /** Free-spin the full-screen 3D Earth scaled 1:1 with current zoom */
  spinBy(dLon, dLat) {
    this.isSpinning = true;
    const zScale = 1 / Math.max(0.55, this.zoom);
    const sLon = dLon * zScale;
    const sLat = dLat * zScale;
    this.rotLon = ((this.rotLon + sLon + 540) % 360) - 180;
    this.rotLat = clamp(this.rotLat + sLat, -68, 72);
    this.targetLon = this.rotLon;
    this.targetLat = this.rotLat;
    this.baseLon = this.rotLon;
    this.baseLat = this.rotLat;
    this.velLon = sLon * 24;
    this.velLat = sLat * 24;
  }

  endSpin() {
    this.isSpinning = false;
  }

  resetTilt() {
    this.targetLon = this.baseLon;
    this.targetLat = this.baseLat;
  }

  rotateTowardPoint(lat, lon) {
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
    this.velLon = 0;
    this.velLat = 0;
    const dLon = shortestLonDelta(this.baseLon, lon);
    this.targetLon = this.baseLon + dLon * 0.42;
    this.targetLat = clamp(this.baseLat * 0.52 + lat * 0.48, -48, 56);
  }

  rotateTowardKitchen(kitchen) {
    if (kitchen) this.rotateTowardPoint(kitchen.lat, kitchen.lon);
  }

  /** Identify the closest multi-region country near the current camera center (for debounced auto-drill) */
  getCenteredMultiRegionCountry(maxDeg = 18) {
    let best = null;
    let bestAng = maxDeg;
    const camXYZ = latLonToXYZ(this.rotLat, this.rotLon);
    for (const c of this.countries) {
      if (!c.childIds || c.childIds.length === 0) continue;
      const dot = clamp(camXYZ[0] * c.xyz[0] + camXYZ[1] * c.xyz[1] + camXYZ[2] * c.xyz[2], -1, 1);
      const deg = Math.acos(dot) / DEG;
      if (deg < bestAng) {
        bestAng = deg;
        best = c;
      }
    }
    return best;
  }

  tick(dt) {
    this.animTime += dt;
    const af = 1 - Math.exp(-16 * dt);
    this.originCardAlpha += (this._draggingTargetAlpha - this.originCardAlpha) * af;
    if (Math.abs(this.originCardAlpha - this._draggingTargetAlpha) < 0.004) {
      this.originCardAlpha = this._draggingTargetAlpha;
    }
    const zf = 1 - Math.exp(-6.5 * dt);
    this.zoom += (this.targetZoom - this.zoom) * zf;
    if (Math.abs(this.zoom - this.targetZoom) < 0.001) this.zoom = this.targetZoom;

    if (!this.isSpinning && (Math.abs(this.velLon) > 0.2 || Math.abs(this.velLat) > 0.2)) {
      const damp = Math.exp(-5.2 * dt);
      this.rotLon = ((this.rotLon + this.velLon * dt + 540) % 360) - 180;
      this.rotLat = clamp(this.rotLat + this.velLat * dt, -68, 72);
      this.targetLon = this.rotLon;
      this.targetLat = this.rotLat;
      this.baseLon = this.rotLon;
      this.baseLat = this.rotLat;
      this.velLon *= damp;
      this.velLat *= damp;
      return;
    }
    const f = 1 - Math.exp(-8.2 * dt);
    const dLon = shortestLonDelta(this.rotLon, this.targetLon);
    this.rotLon = ((this.rotLon + dLon * f + 540) % 360) - 180;
    this.rotLat += (this.targetLat - this.rotLat) * f;
  }

  projectXYZ(x, y, z, cx, cy, R) {
    const lam = -this.rotLon * DEG;
    const phi = this.rotLat * DEG;
    const sinL = Math.sin(lam);
    const cosL = Math.cos(lam);
    const sinP = Math.sin(phi);
    const cosP = Math.cos(phi);

    const x1 = x * cosL + z * sinL;
    const z1 = -x * sinL + z * cosL;
    const y2 = y * cosP - z1 * sinP;
    const z2 = y * sinP + z1 * cosP;

    return { sx: cx + x1 * R, sy: cy - y2 * R, x: x1, y: y2, z: z2 };
  }

  #projectPointToScreen(xyz, cx, cy, R, viewW, topSafeY, bottomSafeY) {
    const [x, y, z] = xyz;
    const p = this.projectXYZ(x, y, z, cx, cy, R);
    const visible = p.z > 0.04;
    let sx = p.sx;
    let sy = p.sy;
    let onRim = false;
    if (!visible) {
      onRim = true;
      const padX = viewW < 768 ? 16 : 24;
      const rawMag = Math.hypot(p.x, p.y);
      const rx = rawMag > 1e-4 ? p.x / rawMag : -1;
      const ry = rawMag > 1e-4 ? -p.y / rawMag : 0;
      let dist = R * 1.015;
      const maxDx = rx > 0 ? (viewW - padX - cx) / Math.max(0.05, rx) : (padX - cx) / Math.min(-0.05, rx);
      const maxDy = ry > 0 ? (bottomSafeY - cy) / Math.max(0.05, ry) : (topSafeY - cy) / Math.min(-0.05, ry);
      dist = Math.min(dist, Math.max(80, Math.min(maxDx, maxDy)));
      sx = cx + rx * dist;
      sy = cy + ry * dist;
    }
    return { sx, sy, x: p.x, y: p.y, z: p.z, visible, onRim };
  }

  /**
   * Compute an always-visible, always-grabbable screen position for the Origin red dot:
   * - On-screen front hemisphere -> true projected pin coordinate (isDocked: false)
   * - Far side of Earth OR panned off-screen when zoomed in -> docked cleanly on the
   *   globe rim / viewport safe boundary in the exact direction of the hidden origin!
   */
  #computeOriginHandle(origNode, cx, cy, R, viewW, topSafeY, bottomSafeY) {
    if (!origNode) return null;
    const padX = viewW < 768 ? 22 : 28;
    const minX = padX;
    const maxX = viewW - padX;
    const minY = topSafeY + 20;
    const maxY = bottomSafeY - 20;

    const inSafeView =
      origNode.visible &&
      origNode.sx >= minX &&
      origNode.sx <= maxX &&
      origNode.sy >= minY &&
      origNode.sy <= maxY;

    if (inSafeView) {
      return {
        x: origNode.sx,
        y: origNode.sy,
        isDocked: false,
        onBackSide: false,
        dockAngle: 0,
      };
    }

    // Unit direction from globe center toward the hidden/off-screen origin
    let dx;
    let dy;
    if (!origNode.visible) {
      dx = origNode.x || 0;
      dy = -(origNode.y || 0);
    } else {
      dx = origNode.sx - cx;
      dy = origNode.sy - cy;
    }
    const mag = Math.hypot(dx, dy);
    const rx = mag > 1e-4 ? dx / mag : -1;
    const ry = mag > 1e-4 ? dy / mag : 0;

    const anchorCx = clamp(cx, minX + 1, maxX - 1);
    const anchorCy = clamp(cy, minY + 1, maxY - 1);
    let maxT = Infinity;
    if (rx > 1e-4) maxT = Math.min(maxT, (maxX - anchorCx) / rx);
    else if (rx < -1e-4) maxT = Math.min(maxT, (minX - anchorCx) / rx);
    if (ry > 1e-4) maxT = Math.min(maxT, (maxY - anchorCy) / ry);
    else if (ry < -1e-4) maxT = Math.min(maxT, (minY - anchorCy) / ry);

    const dist = Math.min(R, Math.max(0, maxT));
    return {
      x: anchorCx + rx * dist,
      y: anchorCy + ry * dist,
      isDocked: true,
      onBackSide: !origNode.visible,
      dockAngle: Math.atan2(ry, rx),
    };
  }

  updateProjections(cx, cy, R, originKitchenId, viewW = 1440, topSafeY = 104, bottomSafeY = 790) {
    this.lastViewW = viewW;
    const outK = [];
    let originScreen = null;
    for (const k of this.kitchens) {
      const pr = this.#projectPointToScreen(k.xyz, cx, cy, R, viewW, topSafeY, bottomSafeY);
      const item = {
        type: 'kitchen',
        id: k.id,
        kitchen: k,
        countryId: k.countryId || k.id,
        ...pr,
        isOrigin: k.id === originKitchenId,
      };
      if (item.isOrigin) originScreen = { x: pr.sx, y: pr.sy, visible: pr.visible };
      outK.push(item);
    }

    const outC = [];
    for (const c of this.countries) {
      const pr = this.#projectPointToScreen(c.xyz, cx, cy, R, viewW, topSafeY, bottomSafeY);
      outC.push({
        type: 'country',
        id: c.id,
        country: c,
        discoveryCount: this.discoveryCounts?.get(c.id) || 0,
        ...pr,
      });
    }

    this.projectedKitchens = outK;
    this.projectedCountries = outC;
    this.lastOriginScreen = originScreen;
    return { projKitchens: outK, projCountries: outC };
  }

  #getCityTierThreshold(viewW = this.lastViewW) {
    const isMobile = viewW < 768;
    if (this.activeCountryId) {
      return isMobile ? 1.95 : 1.75;
    }
    return isMobile ? 2.25 : 1.95;
  }

  #appendClippedLandRing(landPath, coastPath, ring, isHole, cosL, sinL, cosP, sinP, cx, cy, R) {
    const n = ring.length / 3;
    let frontCount = 0;
    let firstBack = -1;
    for (let i = 0; i < n; i++) {
      const j = i * 3;
      const x = ring[j];
      const y = ring[j + 1];
      const z = ring[j + 2];
      const x1 = x * cosL + z * sinL;
      const z1 = -x * sinL + z * cosL;
      const y2 = y * cosP - z1 * sinP;
      const z2 = y * sinP + z1 * cosP;
      _ringX[i] = x1;
      _ringY[i] = y2;
      _ringZ[i] = z2;
      if (z2 > 0) {
        frontCount++;
      } else if (firstBack === -1) {
        firstBack = i;
      }
    }

    if (frontCount === 0) return;

    if (frontCount === n) {
      const sx0 = cx + _ringX[0] * R;
      const sy0 = cy - _ringY[0] * R;
      landPath.moveTo(sx0, sy0);
      coastPath.moveTo(sx0, sy0);
      for (let i = 1; i < n; i++) {
        const sx = cx + _ringX[i] * R;
        const sy = cy - _ringY[i] * R;
        landPath.lineTo(sx, sy);
        coastPath.lineTo(sx, sy);
      }
      landPath.closePath();
      coastPath.closePath();
      return;
    }

    // Ring crosses the orthographic horizon (z = 0): extract front arcs and stitch along horizon rim
    const segs = [];
    let curSeg = null;
    for (let step = 0; step < n; step++) {
      const i0 = (firstBack + step) % n;
      const i1 = (i0 + 1) % n;
      const z0 = _ringZ[i0];
      const z1 = _ringZ[i1];

      if (z0 <= 0 && z1 > 0) {
        const t = -z0 / (z1 - z0);
        const hx = _ringX[i0] + t * (_ringX[i1] - _ringX[i0]);
        const hy = _ringY[i0] + t * (_ringY[i1] - _ringY[i0]);
        const hl = Math.hypot(hx, hy) || 1;
        const ux = hx / hl;
        const uy = hy / hl;
        const ex = cx + ux * R;
        const ey = cy - uy * R;
        const sx1 = cx + _ringX[i1] * R;
        const sy1 = cy - _ringY[i1] * R;
        curSeg = { pts: [ex, ey, sx1, sy1], enterAng: Math.atan2(-uy, ux), exitAng: 0 };
        coastPath.moveTo(ex, ey);
        coastPath.lineTo(sx1, sy1);
      } else if (z0 > 0 && z1 > 0) {
        const sx1 = cx + _ringX[i1] * R;
        const sy1 = cy - _ringY[i1] * R;
        curSeg.pts.push(sx1, sy1);
        coastPath.lineTo(sx1, sy1);
      } else if (z0 > 0 && z1 <= 0) {
        const t = z0 / (z0 - z1);
        const hx = _ringX[i0] + t * (_ringX[i1] - _ringX[i0]);
        const hy = _ringY[i0] + t * (_ringY[i1] - _ringY[i0]);
        const hl = Math.hypot(hx, hy) || 1;
        const ux = hx / hl;
        const uy = hy / hl;
        const xx = cx + ux * R;
        const xy = cy - uy * R;
        curSeg.pts.push(xx, xy);
        curSeg.exitAng = Math.atan2(-uy, ux);
        segs.push(curSeg);
        curSeg = null;
        coastPath.lineTo(xx, xy);
      }
    }

    const m = segs.length;
    if (m === 0) return;

    const visited = new Uint8Array(m);
    for (let s = 0; s < m; s++) {
      if (visited[s]) continue;
      let idx = s;
      let first = true;
      for (let guard = 0; guard <= m; guard++) {
        visited[idx] = 1;
        const seg = segs[idx];
        const pts = seg.pts;
        if (first) {
          landPath.moveTo(pts[0], pts[1]);
          first = false;
        } else {
          landPath.lineTo(pts[0], pts[1]);
        }
        for (let k = 2; k < pts.length; k += 2) {
          landPath.lineTo(pts[k], pts[k + 1]);
        }

        let nextIdx = idx;
        if (m > 1) {
          let bestDelta = Infinity;
          for (let j = 0; j < m; j++) {
            const raw = isHole
              ? seg.exitAng - segs[j].enterAng
              : segs[j].enterAng - seg.exitAng;
            const delta = ((raw % TAU) + TAU) % TAU;
            if (delta < bestDelta) {
              bestDelta = delta;
              nextIdx = j;
            }
          }
        }
        landPath.arc(cx, cy, R, seg.exitAng, segs[nextIdx].enterAng, isHole);
        if (nextIdx === s || visited[nextIdx]) break;
        idx = nextIdx;
      }
      landPath.closePath();
    }
  }

  /**
   * LOD-aware target hit-test:
   * - Below city-tier threshold -> prioritizes visible Tier 1 Countries
   * - At/above city-tier threshold -> prioritizes currently displayed Tier 2 States/Regions/Cities & single-node Countries
   */
  findNearestTarget(px, py, originKitchenId, { maxDist = Infinity, currentTarget = null } = {}) {
    const originK = originKitchenId ? this.kitchenMap.get(originKitchenId) : null;
    const originCountryId = originK?.countryId || originKitchenId || null;
    // Discovery totals belong to countries, even when zoomed past the regional threshold.
    const isCityTier = !this.discoveryCounts && this.hasMultiRegionCountries && this.zoom >= this.#getCityTierThreshold();

    let best = null;
    let bestScore = Infinity;

    if (!isCityTier) {
      // Tier 1: Country View (front hemisphere; strongly favor currently displayed LOD pins!)
      const hasShown = this.discoveryCounts !== null || this.shownCountryIds.size > 0;
      for (const item of this.projectedCountries) {
        if (originCountryId && item.country.id === originCountryId) continue;
        if (!item.visible) continue;
        const isCurrent = currentTarget?.type === 'country' && currentTarget.id === item.country.id;
        if (hasShown && !isCurrent && !this.shownCountryIds.has(item.country.id)) continue;
        // The entire discovery label (including its count) is a target, not just its small pin.
        const box = this.discoveryCounts && item.labelBox;
        const onLabel = box && px >= box.l && px <= box.r && py >= box.t && py <= box.b;
        const d = onLabel ? 0 : Math.hypot(item.sx - px, item.sy - py);
        if (d > maxDist) continue;
        const contPenalty = !this.discoveryCounts && this.activeContinentId && item.country.continent !== this.activeContinentId ? 24 : 0;
        // Small hysteresis bonus for the locked target so a static/micro-jittering cursor never oscillates at boundaries
        const stickBonus = isCurrent ? -8 : 0;
        const score = d + contPenalty + stickBonus;
        if (score < bestScore) {
          bestScore = score;
          best = {
            type: 'country',
            id: item.country.id,
            country: item.country,
            kitchen: item.country.childIds.length === 0 ? this.kitchenMap.get(item.country.id) : null,
            sx: item.sx,
            sy: item.sy,
            visible: item.visible,
            dist: d,
          };
        }
      }
      return best;
    }

    // Tier 2+: States/Regions/Cities + single-node Countries (match visible rendered pins 1:1!)
    const hasShownK = this.shownKitchenIds && this.shownKitchenIds.size > 0;
    for (const item of this.projectedKitchens) {
      if (originKitchenId && item.kitchen.id === originKitchenId) continue;
      if (!item.visible) continue;
      const isCurrent = currentTarget?.type === 'kitchen' && currentTarget.id === item.kitchen.id;
      if (hasShownK && !isCurrent && !this.shownKitchenIds.has(item.kitchen.id)) continue;
      const d = Math.hypot(item.sx - px, item.sy - py);
      if (d > maxDist) continue;
      const score = d + (isCurrent ? -8 : 0);
      if (score < bestScore) {
        bestScore = score;
        const parentCountry = this.countryMap.get(item.countryId) || null;
        best = {
          type: 'kitchen',
          id: item.kitchen.id,
          kitchen: item.kitchen,
          country: parentCountry,
          sx: item.sx,
          sy: item.sy,
          visible: item.visible,
          dist: d,
        };
      }
    }
    return best;
  }

  // Hit-test the × exit button on the Origin Dish callout card
  hitTestOriginClose(px, py) {
    const cr = this.lastOriginCloseRect;
    return Boolean(cr && px >= cr.left - 5 && px <= cr.right + 5 && py >= cr.top - 5 && py <= cr.bottom + 5);
  }

  // Hit-test pinned comparison callout cards (active card first, including its × close button)
  hitTestCompareCard(px, py) {
    if (!this.lastCompareCardRects?.length) return null;
    for (let i = 0; i < this.lastCompareCardRects.length; i++) {
      const item = this.lastCompareCardRects[i];
      const cr = item.closeRect;
      if (cr && px >= cr.left - 4 && px <= cr.right + 4 && py >= cr.top - 4 && py <= cr.bottom + 4) {
        return { key: item.key, type: item.type, id: item.id, isActive: item.isActive, isClose: true };
      }
      const r = item.rect;
      if (r && px >= r.left - 3 && px <= r.right + 3 && py >= r.top - 3 && py <= r.bottom + 3) {
        return { key: item.key, type: item.type, id: item.id, isActive: item.isActive, isClose: false };
      }
    }
    return null;
  }

  // Legacy wrapper for any callers
  findNearestKitchen(px, py, originKitchenId, opts = {}) {
    return this.findNearestTarget(px, py, originKitchenId, opts);
  }

  #drawChevron(ctx, x, y, ang, size, alpha) {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(ang);
    ctx.strokeStyle = `rgba(255, 255, 255, ${alpha.toFixed(3)})`;
    ctx.lineWidth = 1.9;
    ctx.lineCap = 'square';
    ctx.beginPath();
    ctx.moveTo(-size * 0.55, -size * 0.52);
    ctx.lineTo(size * 0.45, 0);
    ctx.lineTo(-size * 0.55, size * 0.52);
    ctx.stroke();
    ctx.restore();
  }

  #drawHaloText(ctx, text, x, y, fill, haloColor, align = 'left', alpha = 1) {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.textAlign = align;
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = haloColor;
    ctx.lineWidth = 3.5;
    ctx.strokeText(text, x, y);
    ctx.fillStyle = fill;
    ctx.fillText(text, x, y);
    ctx.restore();
  }

  #drawDiamond(ctx, x, y, r) {
    ctx.beginPath();
    ctx.moveTo(x, y - r);
    ctx.lineTo(x + r, y);
    ctx.lineTo(x, y + r);
    ctx.lineTo(x - r, y);
    ctx.closePath();
    ctx.fill();
  }

  #wrapDishLines(ctx, text, maxW) {
    const clean = String(text || '').trim().replace(/\s+/g, ' ');
    if (!clean) return [''];
    if (ctx.measureText(clean).width <= maxW) return [clean];

    const words = clean.split(' ');
    if (words.length > 1) {
      // Try a balanced 2-line word-boundary split so long dish names stay complete & visually even
      let bestPair = null;
      let bestMaxW = Infinity;
      for (let i = 1; i < words.length; i++) {
        const l1 = words.slice(0, i).join(' ');
        const l2 = words.slice(i).join(' ');
        const w1 = ctx.measureText(l1).width;
        const w2 = ctx.measureText(l2).width;
        if (w1 <= maxW && w2 <= maxW) {
          const m = Math.max(w1, w2);
          if (m < bestMaxW) {
            bestMaxW = m;
            bestPair = [l1, l2];
          }
        }
      }
      if (bestPair) return bestPair;
    }

    // Fallback for extraordinarily long (>2-line) names: greedy line 1 + clean ellipsis on line 2
    let line1 = '';
    let idx = 0;
    while (idx < words.length) {
      const next = line1 ? `${line1} ${words[idx]}` : words[idx];
      if (line1 && ctx.measureText(next).width > maxW) break;
      line1 = next;
      idx++;
    }
    if (ctx.measureText(line1).width > maxW) {
      while (line1.length > 4 && ctx.measureText(`${line1}…`).width > maxW) {
        line1 = line1.slice(0, -1);
      }
      return [`${line1.trimEnd()}…`];
    }
    const rest = words.slice(idx).join(' ');
    if (!rest) return [line1];
    let line2 = rest;
    if (ctx.measureText(line2).width > maxW) {
      while (line2.length > 3 && ctx.measureText(`${line2}…`).width > maxW) {
        line2 = line2.slice(0, -1);
      }
      line2 = `${line2.trimEnd()}…`;
    }
    return [line1, line2];
  }

  /**
   * Step 1 of 2: Compute 4-quadrant auto-flipping Callout Card layout (so Step 5 idle labels
   * can reserve its exact bounding box and NEVER peek behind Origin/Destination Callout cards!)
   */
  #layoutDishCallout(
    ctx,
    {
      pinX,
      pinY,
      variant, // 'origin' | 'dest'
      dishName,
      placeLabel,
      flag,
      iso2,
      viewW,
      topSafeY,
      bottomSafeY,
      avoidRect = null,
      avoidRect2 = null,
      touchPoint = null,
      showClose = false,
    }
  ) {
    const mobile = viewW < 768;
    const isDest = variant === 'dest';
    const shortPlace = truncText(String(placeLabel || '').toUpperCase(), mobile ? 22 : 28);
    const padX = mobile ? 8 : 9;
    const flagSlot = flag || iso2 ? 17 : 0;

    const baseDishFont = isDest
      ? (mobile ? '700 12.5px "Inter", -apple-system, sans-serif' : '700 14px "Inter", -apple-system, sans-serif')
      : (mobile ? '700 12px "Inter", -apple-system, sans-serif' : '700 13.5px "Inter", -apple-system, sans-serif');
    const wrappedDishFont = isDest
      ? (mobile ? '700 11.5px "Inter", -apple-system, sans-serif' : '700 12.5px "Inter", -apple-system, sans-serif')
      : (mobile ? '700 11px "Inter", -apple-system, sans-serif' : '700 12px "Inter", -apple-system, sans-serif');
    const kickerFont = isDest
      ? '700 8.5px "JetBrains Mono", ui-monospace, monospace'
      : '600 8.5px "JetBrains Mono", ui-monospace, monospace';

    const maxCardW = mobile ? 196 : 246;
    const innerPad = padX * 2 + (isDest ? 2 : 4);

    ctx.save();
    ctx.font = baseDishFont;
    const arrW = isDest ? ctx.measureText('≈ ').width : 0;
    const singleLineW = ctx.measureText(String(dishName || '').trim()).width;
    const maxSingleTextW = maxCardW - innerPad - arrW;

    let dishFont = baseDishFont;
    let dishLines;
    let finalArrW = arrW;
    if (singleLineW <= maxSingleTextW) {
      dishLines = [String(dishName || '').trim()];
    } else {
      dishFont = wrappedDishFont;
      ctx.font = dishFont;
      finalArrW = isDest ? ctx.measureText('≈ ').width : 0;
      const maxWrapW = maxCardW - innerPad - finalArrW;
      dishLines = this.#wrapDishLines(ctx, dishName, maxWrapW);
    }

    ctx.font = dishFont;
    let maxDishLineW = 0;
    for (const line of dishLines) {
      const w = ctx.measureText(line).width;
      if (w > maxDishLineW) maxDishLineW = w;
    }
    const dishBlockW = finalArrW + maxDishLineW;

    ctx.font = kickerFont;
    const closeSlot = showClose ? (mobile ? 16 : 18) : 0;
    const kickerW = flagSlot + ctx.measureText(shortPlace).width + closeSlot;
    ctx.restore();

    const isMultiLine = dishLines.length > 1;
    const lineH = isMultiLine ? (mobile ? 13.5 : 15) : (mobile ? 14 : 16);
    const cardW = Math.min(maxCardW, Math.max(mobile ? 114 : 132, Math.ceil(Math.max(dishBlockW, kickerW) + innerPad)));
    const headerH = isDest ? 17 : 0;
    const cardH = isDest
      ? (isMultiLine ? (mobile ? 56 : 60) : (mobile ? 43 : 46))
      : (isMultiLine ? (mobile ? 50 : 54) : (mobile ? 37 : 40));
    const diag = mobile ? 11 : 14;
    const shelf = mobile ? 7 : 10;

    const quadrants = [
      { sx: 1, sy: -1 },
      { sx: -1, sy: -1 },
      { sx: 1, sy: 1 },
      { sx: -1, sy: 1 },
    ];
    const rectsHit = (a, b, pad = 6) =>
      b && !(a.right + pad < b.left || a.left - pad > b.right || a.bottom + pad < b.top || a.top - pad > b.bottom);

    let best = null;
    let bestPenalty = Infinity;
    for (const q of quadrants) {
      const ex = pinX + q.sx * diag;
      const ey = pinY + q.sy * diag;
      const sx = ex + q.sx * shelf;
      let cx = q.sx > 0 ? sx : sx - cardW;
      let cy = q.sy < 0 ? ey - cardH * 0.72 : ey - cardH * 0.28;

      let penalty = 0;
      const clampedX = clamp(cx, 10, viewW - 10 - cardW);
      const clampedY = clamp(cy, topSafeY + 6, bottomSafeY - 6 - cardH);
      penalty += Math.abs(clampedX - cx) * 2 + Math.abs(clampedY - cy) * 2;
      cx = clampedX;
      cy = clampedY;

      const rect = { left: cx, right: cx + cardW, top: cy, bottom: cy + cardH };
      if (avoidRect && rectsHit(rect, avoidRect, 10)) penalty += 500;
      if (avoidRect2 && rectsHit(rect, avoidRect2, 6)) penalty += 250;
      if (pinX >= rect.left - 8 && pinX <= rect.right + 8 && pinY >= rect.top - 8 && pinY <= rect.bottom + 8) {
        penalty += 300;
      }
      if (touchPoint) {
        const fingerBox = { left: touchPoint.x - 28, right: touchPoint.x + 28, top: touchPoint.y - 28, bottom: touchPoint.y + 28 };
        if (rectsHit(rect, fingerBox, 6)) penalty += 400;
      }
      if (penalty < bestPenalty) {
        bestPenalty = penalty;
        best = { rect, ex, ey, q };
      }
    }

    return {
      ...best,
      pinX,
      pinY,
      variant,
      dishLines,
      arrW: finalArrW,
      lineH,
      shortPlace,
      flag,
      iso2,
      padX,
      dishFont,
      kickerFont,
      cardW,
      cardH,
      headerH,
      mobile,
    };
  }

  /**
   * Step 2 of 2: Paint pre-laid-out Elbow-Leader Architectural Dish Callout Card on TOP layer
   */
  #paintDishCallout(ctx, layout, pal, { dimmed = false, alpha = 1.0, docked = false, showClose = false } = {}) {
    const {
      rect, ex, ey, q, pinX, pinY, variant, dishLines, arrW, lineH,
      shortPlace, flag, iso2, padX, dishFont, kickerFont, cardW, cardH, headerH, mobile,
    } = layout;
    const isDest = variant === 'dest';
    const isDark = pal.bg === '#09090B';

    const anchorEdgeX = q.sx > 0 ? rect.left : rect.right;
    const anchorEdgeY = clamp(ey, rect.top + 6, rect.bottom - 6);

    ctx.save();
    if (alpha < 0.999) {
      ctx.globalAlpha = alpha;
    }

    // 1. Crisp 45° elbow leader line from pin edge to card edge
    const pinStartR = isDest ? 12 : 9;
    const leadAng = Math.atan2(ey - pinY, ex - pinX);
    ctx.strokeStyle = isDest ? pal.signal : dimmed ? pal.axis : pal.signal;
    ctx.lineWidth = isDest ? 1.5 : 1.25;
    ctx.beginPath();
    ctx.moveTo(pinX + Math.cos(leadAng) * pinStartR, pinY + Math.sin(leadAng) * pinStartR);
    ctx.lineTo(ex, anchorEdgeY);
    ctx.lineTo(anchorEdgeX, anchorEdgeY);
    ctx.stroke();

    // 2. Card plate with architectural shadow / crimson bloom
    ctx.save();
    if (isDest) {
      ctx.shadowColor = 'rgba(255, 59, 48, 0.22)';
      ctx.shadowBlur = 14;
      ctx.shadowOffsetY = 3;
    } else if (!dimmed) {
      ctx.shadowColor = isDark ? 'rgba(0, 0, 0, 0.48)' : 'rgba(9, 9, 11, 0.12)';
      ctx.shadowBlur = 12;
      ctx.shadowOffsetY = 3;
    }
    ctx.fillStyle = isDark ? 'rgba(13, 13, 16, 0.94)' : 'rgba(255, 255, 255, 0.96)';
    ctx.fillRect(rect.left, rect.top, cardW, cardH);
    ctx.restore();

    if (isDest) {
      ctx.fillStyle = pal.signal;
      ctx.fillRect(rect.left, rect.top, cardW, headerH);

      ctx.strokeStyle = pal.signal;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(rect.left + 0.75, rect.top + 0.75, cardW - 1.5, cardH - 1.5);

      let hx = rect.left + padX;
      const hy = rect.top + headerH / 2 + 0.5;
      if (flag || iso2) {
        const fw = drawFlagCanvas(ctx, flag, iso2, hx, hy, 11, pal);
        hx += fw + 5;
      }
      ctx.font = kickerFont;
      ctx.fillStyle = '#FFFFFF';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(shortPlace, hx, hy);

      if (showClose && cardW >= 72) {
        const cxClose = rect.right - padX - 2;
        const cyClose = rect.top + headerH / 2 + 0.5;
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.92)';
        ctx.lineWidth = 1.4;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(cxClose - 3, cyClose - 3);
        ctx.lineTo(cxClose + 3, cyClose + 3);
        ctx.moveTo(cxClose + 3, cyClose - 3);
        ctx.lineTo(cxClose - 3, cyClose + 3);
        ctx.stroke();
      }

      const bodyTop = rect.top + headerH;
      const bodyCenterY = bodyTop + (cardH - headerH) / 2 + 0.5;
      const firstLineY = dishLines.length > 1 ? bodyCenterY - lineH * 0.5 : bodyCenterY;

      ctx.font = dishFont;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = pal.signal;
      ctx.fillText('≈', rect.left + padX, firstLineY);
      ctx.fillStyle = pal.ink;
      for (let i = 0; i < dishLines.length; i++) {
        ctx.fillText(dishLines[i], rect.left + padX + arrW, firstLineY + i * lineH);
      }
    } else {
      ctx.strokeStyle = dimmed ? pal.axis : docked ? pal.signal : pal.ringOuter;
      ctx.lineWidth = docked && !dimmed ? 1.2 : 1;
      ctx.strokeRect(rect.left + 0.5, rect.top + 0.5, cardW - 1, cardH - 1);

      ctx.fillStyle = dimmed ? pal.axis : docked ? pal.signal : pal.ink;
      ctx.fillRect(rect.left, rect.top, 2.5, cardH);

      let kx = rect.left + padX + 2;
      const ky = rect.top + (mobile ? 11.5 : 12.5);
      if (flag || iso2) {
        const fw = drawFlagCanvas(ctx, flag, iso2, kx, ky, 11, pal);
        kx += fw + 5;
      }
      ctx.font = kickerFont;
      ctx.fillStyle = pal.inkMuted;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(shortPlace, kx, ky);

      if (showClose && cardW >= 72) {
        const cxClose = rect.right - padX - 2;
        const cyClose = ky;
        ctx.strokeStyle = dimmed ? pal.axis : pal.inkMuted;
        ctx.lineWidth = 1.35;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(cxClose - 3, cyClose - 3);
        ctx.lineTo(cxClose + 3, cyClose + 3);
        ctx.moveTo(cxClose + 3, cyClose - 3);
        ctx.lineTo(cxClose - 3, cyClose + 3);
        ctx.stroke();
      }

      const firstLineY = rect.top + (mobile ? 25.5 : 27.5);
      ctx.font = dishFont;
      ctx.fillStyle = dimmed ? pal.inkMuted : pal.ink;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      for (let i = 0; i < dishLines.length; i++) {
        ctx.fillText(dishLines[i], rect.left + padX + 2, firstLineY + i * lineH);
      }
    }

    ctx.restore();
  }

  draw(
    ctx,
    cx,
    cy,
    baseR,
    pal,
    {
      originKitchenId,
      originDishName = '',
      originFlag = '',
      originIso2 = '',
      originPlaceLabel = '',
      activeTarget = null, // { type: 'country'|'kitchen', id, lat, lon, xyz, label, flag, iso2, dishName, isHoverPreview }
      hoveredTarget = null, // { type: 'country'|'kitchen', id, sx, sy, flag, iso2 }
      comparedTargets = [], // [{ key, type, id, label, flag, iso2, dishName, isActive }]
      pullStrength = 0,
      isDragging = false,
      dragTip = null, // { x, y } live screen pointer tip while dragging vector
      rimPushAngle = null, // radians around globe rim when pushing past sphere to rotate
      tourSpotlight = false, // first-time walkthrough: dim other countries & show animated drag hint!
      touchPoint = null,
      viewW = 1440,
      viewH = 900,
      topSafeY = 104,
      bottomSafeY = 790,
    }
  ) {
    const R = baseR * this.zoom;
    const { projKitchens, projCountries } = this.updateProjections(
      cx,
      cy,
      R,
      originKitchenId,
      viewW,
      topSafeY,
      bottomSafeY
    );

    ctx.save();

    // 1. Distinct Cartographic Ocean Sphere Gradient (instantly readable water vs land in dark & light themes!)
    const oceanGrad = ctx.createRadialGradient(
      cx - R * 0.26,
      cy - R * 0.26,
      R * 0.05,
      cx,
      cy,
      R
    );
    oceanGrad.addColorStop(0, pal.globeOceanInner || pal.globeFillInner);
    oceanGrad.addColorStop(0.62, pal.globeOceanMid || pal.globeFillInner);
    oceanGrad.addColorStop(1, pal.globeOceanOuter || pal.globeFillOuter);
    ctx.fillStyle = oceanGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.fill();

    // Clip ocean graticule, landmasses, borders, and coastlines cleanly inside the sphere perimeter
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, R - 0.4, 0, Math.PI * 2);
    ctx.clip();

    // 2. Ocean-Only Navigational Graticule (drawn UNDER continents so sea vs land contrast is unmistakable!)
    const gridDeg = this.zoom >= 5.5 ? 5 : this.zoom >= 2.45 ? 10 : this.zoom >= 1.45 ? 15 : 20;
    ctx.strokeStyle = pal.globeGrid;
    ctx.lineWidth = 0.75;

    for (let lat = -60; lat <= 60; lat += gridDeg) {
      ctx.beginPath();
      let started = false;
      for (let lon = -180; lon <= 180; lon += 5) {
        const [x, y, z] = latLonToXYZ(lat, lon);
        const p = this.projectXYZ(x, y, z, cx, cy, R);
        if (p.z > 0) {
          if (!started) { ctx.moveTo(p.sx, p.sy); started = true; }
          else ctx.lineTo(p.sx, p.sy);
        } else started = false;
      }
      ctx.stroke();
    }

    for (let lon = -180; lon < 180; lon += gridDeg) {
      ctx.beginPath();
      let started = false;
      for (let lat = -84; lat <= 84; lat += 5) {
        const [x, y, z] = latLonToXYZ(lat, lon);
        const p = this.projectXYZ(x, y, z, cx, cy, R);
        if (p.z > 0) {
          if (!started) { ctx.moveTo(p.sx, p.sy); started = true; }
          else ctx.lineTo(p.sx, p.sy);
        } else started = false;
      }
      ctx.stroke();
    }

    // 3. Solid Filled Natural Earth 110m Landmasses (exact orthographic hemisphere clipping + Caspian Sea cutout!)
    const lam = -this.rotLon * DEG;
    const phi = this.rotLat * DEG;
    const sinL = Math.sin(lam);
    const cosL = Math.cos(lam);
    const sinP = Math.sin(phi);
    const cosP = Math.cos(phi);

    const landPath = new Path2D();
    const coastPath = new Path2D();
    for (let i = 0; i < LAND_OUTER_RINGS.length; i++) {
      this.#appendClippedLandRing(landPath, coastPath, LAND_OUTER_RINGS[i], false, cosL, sinL, cosP, sinP, cx, cy, R);
    }
    for (let i = 0; i < LAND_HOLE_RINGS.length; i++) {
      this.#appendClippedLandRing(landPath, coastPath, LAND_HOLE_RINGS[i], true, cosL, sinL, cosP, sinP, cx, cy, R);
    }

    const landGrad = ctx.createRadialGradient(
      cx - R * 0.24,
      cy - R * 0.24,
      R * 0.08,
      cx,
      cy,
      R
    );
    landGrad.addColorStop(0, pal.globeLandFill || '#29323E');
    landGrad.addColorStop(1, pal.globeLandShade || pal.globeLandFill || '#1D242E');
    ctx.fillStyle = landGrad;
    ctx.fill(landPath, 'nonzero');

    // 3b. Subtle Internal Country Borders (drawn cleanly over filled land; clarify gradually on zoom)
    {
      const borderScale = clamp(0.75 + (this.zoom - 0.9) * 0.28, 0.72, 1.55);
      ctx.save();
      ctx.globalAlpha = clamp(borderScale, 0.72, 1.0);
      ctx.strokeStyle = pal.globeBorderStroke || `rgba(${pal.globeDotRGB}, 0.20)`;
      ctx.lineWidth = this.zoom < 0.65 ? 0.55 : this.zoom >= 4.5 ? 1.15 : this.zoom >= 1.85 ? 0.95 : 0.75;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      for (let p = 0; p < BORDER_POLYLINES.length; p++) {
        const arr = BORDER_POLYLINES[p];
        const len = arr.length;
        let drawing = false;
        let prevX = 0;
        let prevY = 0;
        for (let j = 0; j < len; j += 3) {
          const x = arr[j];
          const y = arr[j + 1];
          const z = arr[j + 2];
          const x1 = x * cosL + z * sinL;
          const z1 = -x * sinL + z * cosL;
          const y2 = y * cosP - z1 * sinP;
          const z2 = y * sinP + z1 * cosP;
          if (z2 > 0.01) {
            const sx = cx + x1 * R;
            const sy = cy - y2 * R;
            if (!drawing) {
              ctx.moveTo(sx, sy);
              drawing = true;
            } else if (Math.abs(sx - prevX) + Math.abs(sy - prevY) < R * 0.45) {
              ctx.lineTo(sx, sy);
            } else {
              ctx.moveTo(sx, sy);
            }
            prevX = sx;
            prevY = sy;
          } else {
            drawing = false;
          }
        }
      }
      ctx.stroke();
      ctx.restore();
    }

    // 3c. Crisp Shoreline Coastlines on top so land/sea edges stay razor-sharp at every zoom!
    ctx.strokeStyle = pal.globeCoastStroke || `rgba(${pal.globeDotRGB}, 0.42)`;
    ctx.lineWidth = this.zoom < 0.65 ? 0.7 : this.zoom >= 4.5 ? 1.45 : this.zoom >= 1.85 ? 1.2 : 0.95;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.stroke(coastPath);

    ctx.restore(); // end sphere interior clip

    // 4. Crisp 1px architectural sphere perimeter rim + degree ticks
    ctx.strokeStyle = pal.globeRim;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.stroke();

    if (this.zoom < 1.35) {
      ctx.strokeStyle = pal.tick;
      for (let deg = 0; deg < 360; deg += 15) {
        const rad = deg * DEG;
        const len = deg % 45 === 0 ? 8 : 4;
        ctx.beginPath();
        ctx.moveTo(cx + Math.cos(rad) * (R + 2), cy + Math.sin(rad) * (R + 2));
        ctx.lineTo(cx + Math.cos(rad) * (R + 2 + len), cy + Math.sin(rad) * (R + 2 + len));
        ctx.stroke();
      }
    }

    // Resolve Origin & Active Destination nodes on screen
    const origNode = projKitchens.find((p) => p.kitchen.id === originKitchenId) || null;
    const origCountryId = origNode?.countryId || null;
    const originHandle = this.#computeOriginHandle(origNode, cx, cy, R, viewW, topSafeY, bottomSafeY);
    this.lastOriginHandle = originHandle;

    let destNode = null;
    if (activeTarget) {
      if (activeTarget.type === 'country') {
        const found = projCountries.find((c) => c.country.id === activeTarget.id);
        if (found) destNode = { sx: found.sx, sy: found.sy, visible: found.visible, xyz: found.country.xyz, id: found.country.id };
      } else {
        const found = projKitchens.find((k) => k.kitchen.id === activeTarget.id);
        if (found) destNode = { sx: found.sx, sy: found.sy, visible: found.visible, xyz: found.kitchen.xyz, id: found.kitchen.id };
      }
    }

    // Resolve Compared Targets (multi-country similar dishes!) on screen
    const isMobile = viewW < 768;
    const comparedNodes = [];
    const comparedCountryIds = new Set();
    const comparedKitchenIds = new Set();
    for (const ct of comparedTargets || []) {
      if (!ct || !ct.id) continue;
      if (ct.type === 'country') {
        const found = projCountries.find((c) => c.country.id === ct.id);
        if (found) {
          comparedCountryIds.add(ct.id);
          if (found.country.childIds.length === 0) comparedKitchenIds.add(ct.id);
          comparedNodes.push({
            ct,
            sx: found.sx,
            sy: found.sy,
            visible: found.visible,
            xyz: found.country.xyz,
            id: found.country.id,
            type: 'country',
          });
        }
      } else {
        const found = projKitchens.find((k) => k.kitchen.id === ct.id);
        if (found) {
          comparedKitchenIds.add(ct.id);
          comparedNodes.push({
            ct,
            sx: found.sx,
            sy: found.sy,
            visible: found.visible,
            xyz: found.kitchen.xyz,
            id: found.kitchen.id,
            type: 'kitchen',
          });
        }
      }
    }

    // Pre-layout Origin, Compared, and Hover Preview Callouts BEFORE Step 5 so idle labels NEVER peek behind cards!
    const trayMinimized = typeof document !== 'undefined' && document.body.classList.contains('has-globe-compare-min');
    const compareSafeRight = !isMobile && comparedNodes.length > 0 && !trayMinimized ? Math.max(360, viewW - 348) : viewW;
    let originLayout = null;
    if (origNode && originHandle && originDishName) {
      originLayout = this.#layoutDishCallout(ctx, {
        pinX: originHandle.x,
        pinY: originHandle.y,
        variant: 'origin',
        dishName: originDishName,
        placeLabel: originPlaceLabel || origNode.kitchen.shortName || origNode.kitchen.name,
        flag: originFlag || origNode.kitchen.flag || '',
        iso2: originIso2 || origNode.kitchen.iso2 || '',
        viewW: compareSafeRight,
        topSafeY,
        bottomSafeY,
        showClose: true,
      });
    }
    this.lastOriginCardRect = originLayout?.rect || null;
    this.lastOriginCloseRect = originLayout?.rect
      ? {
          left: originLayout.rect.right - 24,
          right: originLayout.rect.right,
          top: originLayout.rect.top,
          bottom: originLayout.rect.top + (isMobile ? 22 : 24),
        }
      : null;

    // Layout ALL visible pinned compared targets: active target first (full opaque, reserves label space),
    // then all other pinned targets (faded into background, never blocking neighboring countries!).
    const placedCalloutRects = [];
    if (originLayout?.rect) placedCalloutRects.push(originLayout.rect);

    const activeCompareNode = comparedNodes.find((cn) => cn.ct.isActive) || comparedNodes[0] || null;
    const mobileBottomSafe = isMobile && comparedNodes.length > 0 && !trayMinimized ? Math.max(topSafeY + 140, bottomSafeY - 122) : bottomSafeY;
    this.lastCompareCardRects = [];

    const activeInViewport = Boolean(
      activeCompareNode &&
        activeCompareNode.visible &&
        activeCompareNode.sx >= -16 &&
        activeCompareNode.sx <= compareSafeRight + 16 &&
        activeCompareNode.sy >= topSafeY - 16 &&
        activeCompareNode.sy <= mobileBottomSafe + 16
    );
    if (activeInViewport && activeCompareNode.ct.dishName) {
      const cand = this.#layoutDishCallout(ctx, {
        pinX: activeCompareNode.sx,
        pinY: activeCompareNode.sy,
        variant: 'dest',
        dishName: activeCompareNode.ct.dishName,
        placeLabel: activeCompareNode.ct.label || '',
        flag: activeCompareNode.ct.flag || '',
        iso2: activeCompareNode.ct.iso2 || '',
        viewW: compareSafeRight,
        topSafeY,
        bottomSafeY: mobileBottomSafe,
        avoidRect: originLayout?.rect || null,
        showClose: true,
      });
      if (cand?.rect) {
        activeCompareNode.layout = cand;
        placedCalloutRects.push(cand.rect);
        this.lastCompareCardRects.push({
          key: activeCompareNode.ct.key,
          type: activeCompareNode.type,
          id: activeCompareNode.id,
          isActive: true,
          rect: cand.rect,
          closeRect: {
            left: cand.rect.right - 24,
            right: cand.rect.right,
            top: cand.rect.top,
            bottom: cand.rect.top + cand.headerH + 4,
          },
        });
      }
    }

    // Inactive pinned countries render as crisp signal pins + subtle compact labels (no stacked overlapping callout boxes!)
    for (const item of comparedNodes) {
      if (item === activeCompareNode || !item.visible) continue;
      const inView = item.sx >= 14 && item.sx <= compareSafeRight - 14 && item.sy >= topSafeY + 12 && item.sy <= mobileBottomSafe - 12;
      if (!inView) continue;
      const lbl = (item.ct.label || '').toUpperCase();
      ctx.font = '600 9.5px "JetBrains Mono", ui-monospace, monospace';
      const tw = ctx.measureText(lbl).width;
      const pw = tw + 12;
      const ph = 18;
      const px = Math.max(8, Math.min(compareSafeRight - pw - 8, item.sx - pw * 0.5));
      const py = Math.max(topSafeY + 4, Math.min(mobileBottomSafe - ph - 4, item.sy + 11));
      const rect = { left: px, right: px + pw, top: py, bottom: py + ph };
      item.compactPill = { rect, lbl, x: px, y: py, w: pw, h: ph };
      this.lastCompareCardRects.push({
        key: item.ct.key,
        type: item.type,
        id: item.id,
        isActive: false,
        rect: {
          left: Math.min(rect.left, item.sx - 12),
          right: Math.max(rect.right, item.sx + 12),
          top: Math.min(rect.top, item.sy - 12),
          bottom: Math.max(rect.bottom, item.sy + 12),
        },
        closeRect: null,
      });
    }

    const isHoverPreview = Boolean(activeTarget?.isHoverPreview);
    let destLayout = null;
    const isDestAlreadyCompared = Boolean(
      destNode &&
        ((activeTarget?.type === 'country' && comparedCountryIds.has(activeTarget.id)) ||
          (activeTarget?.type === 'kitchen' && comparedKitchenIds.has(activeTarget.id)))
    );
    if (!isHoverPreview && destNode && destNode.visible && activeTarget?.dishName && !isDestAlreadyCompared) {
      const safeRight = !isMobile && comparedNodes.length > 0 ? Math.max(360, viewW - 344) : viewW;
      destLayout = this.#layoutDishCallout(ctx, {
        pinX: destNode.sx,
        pinY: destNode.sy,
        variant: 'dest',
        dishName: activeTarget.dishName,
        placeLabel: activeTarget.label || '',
        flag: activeTarget.flag || '',
        iso2: activeTarget.iso2 || '',
        viewW: safeRight,
        topSafeY,
        bottomSafeY,
        avoidRect: originLayout?.rect || null,
        touchPoint,
      });
    }

    // 5. Progressive Disclosure LOD Pins & Labels (mobile-aware spacing so medium zoom stays calm & legible!)
    const cityTierZoom = this.#getCityTierThreshold(viewW);
    const globalRegionStart = isMobile ? 2.15 : 1.85;
    const focusedRegionStart = isMobile ? 1.85 : 1.68;
    const discovery = this.discoveryCounts !== null;
    const regionFadeGlobal = discovery ? 0 : clamp((this.zoom - globalRegionStart) / 0.55, 0, 1);
    const regionFadeFocused = !discovery && this.activeCountryId ? clamp((this.zoom - focusedRegionStart) / 0.35, 0, 1) : 0;
    const regionFade = Math.max(regionFadeGlobal, regionFadeFocused);
    const parentDim = this.zoom >= cityTierZoom + 0.25 ? 0.34 : 1 - regionFade * 0.58;
    const padXBox = isMobile
      ? (this.zoom >= 4.5 ? 4 : this.zoom >= 2.5 ? 6 : 9)
      : (this.zoom >= 4.5 ? 2 : this.zoom >= 2.45 ? 3 : this.zoom >= 1.75 ? 4 : 6);
    const padYBox = isMobile
      ? (this.zoom >= 4.5 ? 3 : this.zoom >= 2.5 ? 4 : 6)
      : (this.zoom >= 4.5 ? 1 : this.zoom >= 2.45 ? 2 : this.zoom >= 1.75 ? 3 : 4);
    const labelHalo = pal.globeLabelHalo || pal.bg;

    const labelBoxes = [];
    this._draggingTargetAlpha = isDragging ? 0.28 : 1.0;

    // Pre-reserve origin, compared, and hover pin cores AND callout rectangles so idle labels steer cleanly around them!
    if (originHandle) {
      labelBoxes.push({ l: originHandle.x - 12, r: originHandle.x + 12, t: originHandle.y - 12, b: originHandle.y + 12, ownerId: '__origin__' });
    }
    if (originLayout?.rect && !isDragging) {
      const r = originLayout.rect;
      labelBoxes.push({ l: r.left - 4, r: r.right + 4, t: r.top - 4, b: r.bottom + 4, ownerId: '__origin_card__' });
    }
    for (let ci = 0; ci < comparedNodes.length; ci++) {
      const cn = comparedNodes[ci];
      if (!cn.visible) continue;
      labelBoxes.push({ l: cn.sx - 12, r: cn.sx + 12, t: cn.sy - 12, b: cn.sy + 12, ownerId: `__cmp_${ci}__` });
      if (cn === activeCompareNode && cn.layout?.rect) {
        const r = cn.layout.rect;
        labelBoxes.push({ l: r.left - 4, r: r.right + 4, t: r.top - 4, b: r.bottom + 4, ownerId: `__cmp_card_${ci}__` });
      } else if (cn.compactPill?.rect) {
        const r = cn.compactPill.rect;
        labelBoxes.push({ l: r.left - 2, r: r.right + 2, t: r.top - 2, b: r.bottom + 2, ownerId: `__cmp_pill_${ci}__` });
      }
    }
    if (!isHoverPreview && destNode && destNode.visible) {
      labelBoxes.push({ l: destNode.sx - 14, r: destNode.sx + 14, t: destNode.sy - 14, b: destNode.sy + 14, ownerId: '__dest__' });
    }
    if (!isHoverPreview && destLayout?.rect) {
      const r = destLayout.rect;
      labelBoxes.push({ l: r.left - 4, r: r.right + 4, t: r.top - 4, b: r.bottom + 4, ownerId: '__dest_card__' });
    }

    const overlaps = (box, selfId) =>
      labelBoxes.some(
        (b) => b.ownerId !== selfId && !(box.r + padXBox < b.l || box.l - padXBox > b.r || box.b + padYBox < b.t || box.t - padYBox > b.b)
      );

    // 5a. TIER 1: Google Maps-Style Progressive Country Markers (prominence fade + screen-space pin spacing!)
    // Sort strictly by deterministic non-hover priority so hovering never reorders or shifts neighboring labels!
    const orderedCountries = [...projCountries].sort((a, b) => {
      // Reserve space for results before ordinary labels, including low-prominence countries.
      if (discovery && (a.discoveryCount > 0) !== (b.discoveryCount > 0)) return a.discoveryCount > 0 ? -1 : 1;
      const aAct = this.activeCountryId && a.country.id === this.activeCountryId ? 1 : 0;
      const bAct = this.activeCountryId && b.country.id === this.activeCountryId ? 1 : 0;
      const aSel = this.activeContinentId && a.country.continent === this.activeContinentId ? 1 : 0;
      const bSel = this.activeContinentId && b.country.continent === this.activeContinentId ? 1 : 0;
      if (aAct !== bAct) return bAct - aAct;
      if (aSel !== bSel) return bSel - aSel;
      if (discovery && a.discoveryCount !== b.discoveryCount) return b.discoveryCount - a.discoveryCount;
      if (a.country.prominence !== b.country.prominence) return b.country.prominence - a.country.prominence;
      return b.z - a.z;
    });

    // Smooth zoom reveal windows per prominence tier (paced more gradually on mobile so medium zoom never floods!)
    const promReveal = isMobile
      ? (prom) => {
          if (prom >= 5) return 1.0;
          if (prom === 4) return clamp((this.zoom - 0.52) / 0.24, 0, 1);
          if (prom === 3) return clamp((this.zoom - 0.92) / 0.30, 0, 1);
          if (prom === 2) return clamp((this.zoom - 1.55) / 0.38, 0, 1);
          return clamp((this.zoom - 2.65) / 0.45, 0, 1);
        }
      : (prom) => {
          if (prom >= 5) return 1.0;
          if (prom === 4) return clamp((this.zoom - 0.42) / 0.18, 0, 1);
          if (prom === 3) return clamp((this.zoom - 0.72) / 0.22, 0, 1);
          if (prom === 2) return clamp((this.zoom - 1.18) / 0.28, 0, 1);
          return clamp((this.zoom - 1.95) / 0.36, 0, 1);
        };

    // Screen-space minimum spacing between country pins (prevents Europe/Caribbean dot clumping on mobile & desktop!)
    const minPinDist = isMobile
      ? (this.zoom < 0.60 ? 48
        : this.zoom < 1.05 ? 40
        : this.zoom < 1.65 ? 34
        : this.zoom < 2.35 ? 30
        : this.zoom < 3.40 ? 24
        : 18)
      : (this.zoom < 0.55 ? 38
        : this.zoom < 0.95 ? 30
        : this.zoom < 1.55 ? 24
        : this.zoom < 2.35 ? 20
        : this.zoom < 3.40 ? 15
        : 10);
    const minPinDistSq = minPinDist * minPinDist;
    const placedPins = [];
    if (origNode?.visible) placedPins.push({ x: origNode.sx, y: origNode.sy });
    if (!isHoverPreview && destNode?.visible) placedPins.push({ x: destNode.sx, y: destNode.sy });

    this.shownCountryIds.clear();
    this.shownKitchenIds.clear();
    if (!isHoverPreview && activeTarget?.type === 'kitchen') {
      this.shownKitchenIds.add(activeTarget.id);
    }
    for (const cn of comparedNodes) {
      if (!cn.visible) continue;
      // Only push the active compared pin into placedPins so faded pins never cull adjacent unpinned countries!
      if (cn === activeCompareNode) {
        placedPins.push({ x: cn.sx, y: cn.sy });
      }
      if (cn.type === 'country') {
        this.shownCountryIds.add(cn.id);
        const pc = this.countryMap.get(cn.id);
        if (pc && pc.childIds.length === 0) this.shownKitchenIds.add(cn.id);
      } else {
        this.shownKitchenIds.add(cn.id);
      }
    }

    let hoveredLabelRect = null;

    const drawTier1Countries = () => {
      for (const node of orderedCountries) {
        if (!node.visible) continue;
        const c = node.country;
        const hasChildren = c.childIds.length > 0;
        const isDestC = !isHoverPreview && activeTarget?.type === 'country' && activeTarget.id === c.id;
        const isComparedC = comparedCountryIds.has(c.id);
        const isOrigSingle = !hasChildren && c.id === originKitchenId;
        const isOrigParent = hasChildren && c.id === origCountryId;
        const isHovered = hoveredTarget?.type === 'country' && hoveredTarget.id === c.id;
        const isFocusedParent = this.activeCountryId && c.id === this.activeCountryId;
        const inView = node.sx >= 10 && node.sx <= viewW - 10 && node.sy >= topSafeY + 4 && node.sy <= bottomSafeY - 4;
        if (isDestC && inView) {
          this.shownCountryIds.add(c.id);
          if (!hasChildren) this.shownKitchenIds.add(c.id);
        }
        if (!inView || isDestC || isComparedC || isOrigSingle) continue;

        // Hide multi-region parent marker once its own Tier 2 regions have unfurled so it doesn't crowd its children!
        if (hasChildren) {
          if (isFocusedParent && regionFadeFocused >= 0.35) continue;
          if (regionFadeGlobal >= 0.45) continue;
        }

        const inContinent = !this.activeContinentId || c.continent === this.activeContinentId;
        // Progressive zoom-out culling BEFORE drawing the dot (Google Maps style, invariant to hover!)
        const isMatch = node.discoveryCount > 0;
        const lodFade = isMatch || isFocusedParent ? 1.0 : promReveal(c.prominence || 3);
        if (lodFade <= 0.02) continue;

        if (discovery || (!isOrigParent && !isFocusedParent)) {
          let tooClose = false;
          for (let k = 0; k < placedPins.length; k++) {
            const dx = node.sx - placedPins[k].x;
            const dy = node.sy - placedPins[k].y;
            if (dx * dx + dy * dy < minPinDistSq) {
              tooClose = true;
              break;
            }
          }
          if (tooClose) continue;
        }

        // Keep later pins off result text, and later labels off the signal squares.
        const pinBox = discovery && { l: node.sx - 4, r: node.sx + 4, t: node.sy - 4, b: node.sy + 4, ownerId: `c:${c.id}` };
        if (pinBox && overlaps(pinBox, pinBox.ownerId)) continue;

        const baseAlpha = discovery ? (isMatch ? 1 : 0.28) : hasChildren ? parentDim : (inContinent ? 1 : 0.55);
        const tourDimMult = tourSpotlight && !isDragging && !isHovered ? 0.24 : 1.0;
        const alpha = baseAlpha * lodFade * tourDimMult;
        if (alpha < 0.05) continue;

        // Suppress origin parent watermark when its own origin callout already marks that exact country at 1x
        const hideOrigLabel = isOrigParent && this.zoom < cityTierZoom;

        // Compute label placement with hover-invariant dimensions so hovering never shifts this or neighboring labels!
        const name = (c.shortName || c.name).toUpperCase();
        const baseLbl = isMatch ? `${name} · ${node.discoveryCount}` : name;
        const countSuffix = !discovery && hasChildren && this.zoom < cityTierZoom + 0.15 ? ` +${c.childIds.length}` : '';
        const labelFont = isMatch
          ? '600 10.5px "JetBrains Mono", ui-monospace, monospace'
          : '600 9.5px "JetBrains Mono", ui-monospace, monospace';

        let chosen = null;
        let baseW = 0;
        if (!hideOrigLabel) {
          ctx.font = labelFont;
          baseW = ctx.measureText(baseLbl).width;
          if (countSuffix) ctx.font = '600 8px "JetBrains Mono", ui-monospace, monospace';
          const suffixW = countSuffix ? ctx.measureText(countSuffix).width : 0;
          const bw = baseW + suffixW + (isMatch ? 12 : 6);
          const bh = isMatch ? 19 : 13;

          const preferRight = node.sx >= cx;
          const candidates = preferRight
            ? [
                { lx: node.sx + 9, ly: node.sy, align: 'left' },
                { lx: node.sx - 9, ly: node.sy, align: 'right' },
                { lx: node.sx, ly: node.sy - 13, align: 'center' },
                { lx: node.sx, ly: node.sy + 13, align: 'center' },
              ]
            : [
                { lx: node.sx - 9, ly: node.sy, align: 'right' },
                { lx: node.sx + 9, ly: node.sy, align: 'left' },
                { lx: node.sx, ly: node.sy - 13, align: 'center' },
                { lx: node.sx, ly: node.sy + 13, align: 'center' },
              ];

          for (const cand of candidates) {
            const bx = cand.align === 'left' ? cand.lx : cand.align === 'right' ? cand.lx - bw : cand.lx - bw / 2;
            const by = cand.ly - bh / 2;
            if (bx < 8 || bx + bw > viewW - 8 || by < topSafeY + 2 || by + bh > bottomSafeY - 2) continue;
            const box = { l: bx, r: bx + bw, t: by, b: by + bh, ownerId: `c:${c.id}` };
            if (!overlaps(box, `c:${c.id}`)) {
              chosen = { box, cy: by + bh / 2 };
              break;
            }
          }
        }

        // On mobile (and at < 2.2x on desktop), skip drawing orphan unlabeled country dots so the map stays airy!
        if (!chosen && !hideOrigLabel && (isMatch || (!isFocusedParent && (isMobile || this.zoom < 2.2)))) continue;

        if (isMatch) labelBoxes.push(pinBox);
        placedPins.push({ x: node.sx, y: node.sy });
        this.shownCountryIds.add(c.id);
        if (!hasChildren) this.shownKitchenIds.add(c.id);

        // Marker square (scales down gracefully when zoomed far out!)
        ctx.save();
        ctx.globalAlpha = isHovered ? 1 : alpha;
        const zoomDotScale = clamp(0.68 + this.zoom * 0.30, 0.72, 1.02);
        const sz = (isMatch || isHovered ? 6 : inContinent ? 4.6 : 3.4) * zoomDotScale;
        ctx.fillStyle = isMatch || isHovered ? pal.signal : inContinent ? pal.nodeVis : pal.nodeBack;
        ctx.fillRect(node.sx - sz * 0.5, node.sy - sz * 0.5, sz, sz);

        if (!discovery && hasChildren && this.zoom >= 0.62 && this.zoom < cityTierZoom + 0.15) {
          ctx.strokeStyle = isHovered ? pal.signal : pal.nodeVis;
          ctx.globalAlpha = isHovered ? 0.85 : 0.34 * alpha;
          ctx.lineWidth = 1;
          ctx.strokeRect(node.sx - 4.5, node.sy - 4.5, 9, 9);
        }
        ctx.restore();

        if (!chosen) continue;

        labelBoxes.push(chosen.box);
        if (isHovered) {
          hoveredLabelRect = { left: chosen.box.l, right: chosen.box.r, top: chosen.box.t, bottom: chosen.box.b };
        }
        ctx.font = labelFont;
        if (discovery) node.labelBox = chosen.box;
        if (isMatch) {
          const { l, r, t, b } = chosen.box;
          ctx.save();
          ctx.globalAlpha = isHovered ? 1 : alpha;
          ctx.fillStyle = isHovered ? pal.signal : pal.surface;
          ctx.fillRect(l, t, r - l, b - t);
          ctx.strokeStyle = pal.signal;
          ctx.lineWidth = 1;
          ctx.strokeRect(l + 0.5, t + 0.5, r - l - 1, b - t - 1);
          ctx.fillStyle = isHovered ? '#FFFFFF' : pal.ink;
          ctx.textAlign = 'left';
          ctx.textBaseline = 'middle';
          ctx.fillText(baseLbl, l + 6, chosen.cy + 0.5);
          ctx.restore();
          continue;
        }
        const drawX = chosen.box.l + 2;
        const lblColor = isHovered ? pal.ink : inContinent ? pal.labelVis : pal.labelBack;
        this.#drawHaloText(ctx, baseLbl, drawX, chosen.cy, lblColor, labelHalo, 'left', isHovered ? 1 : alpha);
        if (countSuffix) {
          ctx.font = '600 8px "JetBrains Mono", ui-monospace, monospace';
          this.#drawHaloText(ctx, countSuffix, drawX + baseW, chosen.cy + 0.5, pal.ringLabel, labelHalo, 'left', isHovered ? 0.9 : alpha * 0.85);
        }
      }
    };

    // 5b. TIER 2+: Multi-region States / Regions / Major Cities (paced reveal + strict screen-space spacing!)
    const drawTier2Regions = () => {
      if (regionFade <= 0.04) return;
      const orderedLeaves = projKitchens
        .filter((item) => {
          if (!item.visible || item.isOrigin) return false;
          if (!isHoverPreview && activeTarget?.type === 'kitchen' && activeTarget.id === item.kitchen.id) return false;
          if (comparedKitchenIds.has(item.kitchen.id)) return false;
          const parentC = this.countryMap.get(item.countryId);
          // Single-node countries are already drawn in Tier 1; Tier 2 unfurls multi-region leaves!
          if (!parentC || parentC.childIds.length === 0) return false;
          // Before global Tier 2 threshold, show ONLY the explicitly focused country's regions!
          if (regionFadeGlobal <= 0.04 && item.countryId !== this.activeCountryId) return false;
          return true;
        })
        .sort((a, b) => {
          const aAct = this.activeCountryId && a.countryId === this.activeCountryId ? 1 : 0;
          const bAct = this.activeCountryId && b.countryId === this.activeCountryId ? 1 : 0;
          if (aAct !== bAct) return bAct - aAct;
          const aDishes = a.kitchen.dishCount || 0;
          const bDishes = b.kitchen.dishCount || 0;
          if (aDishes !== bDishes) return bDishes - aDishes;
          return b.z - a.z;
        });

      const minLeafDistFocus = isMobile
        ? (this.zoom < 2.65 ? 30 : this.zoom < 3.60 ? 26 : 20)
        : (this.zoom < 2.50 ? 26 : this.zoom < 3.60 ? 22 : 14);
      const minLeafDistGlobal = isMobile
        ? (this.zoom < 2.65 ? 46 : this.zoom < 3.60 ? 38 : this.zoom < 5.0 ? 28 : 20)
        : (this.zoom < 2.50 ? 34 : this.zoom < 3.60 ? 26 : this.zoom < 5.0 ? 19 : 14);
      const placedLeafPins = [];
      if (origNode?.visible) placedLeafPins.push({ x: origNode.sx, y: origNode.sy });
      if (!isHoverPreview && destNode?.visible) placedLeafPins.push({ x: destNode.sx, y: destNode.sy });

      for (const node of orderedLeaves) {
        const inView = node.sx >= 10 && node.sx <= viewW - 10 && node.sy >= topSafeY + 4 && node.sy <= bottomSafeY - 4;
        if (!inView) continue;

        const isHovered = hoveredTarget?.type === 'kitchen' && hoveredTarget.id === node.kitchen.id;
        const isFocusedLeaf = this.activeCountryId && node.countryId === this.activeCountryId;
        const inSelCountry = !this.activeCountryId || isFocusedLeaf;
        const leafFade = inSelCountry ? regionFade : regionFadeGlobal;
        if (leafFade <= 0.04) continue;

        const minD = isFocusedLeaf ? minLeafDistFocus : minLeafDistGlobal;
        const minDSq = minD * minD;
        let tooClose = false;
        for (let k = 0; k < placedLeafPins.length; k++) {
          const dx = node.sx - placedLeafPins[k].x;
          const dy = node.sy - placedLeafPins[k].y;
          if (dx * dx + dy * dy < minDSq) {
            tooClose = true;
            break;
          }
        }
        if (tooClose) continue;

        const cityLbl = toTitleCase(node.kitchen.shortName || node.kitchen.name);
        ctx.font = '600 10px "JetBrains Mono", ui-monospace, monospace';
        const tw = ctx.measureText(cityLbl).width;
        const padPX = 6;
        const bw = tw + padPX * 2;
        const bh = 18;

        const candidates = [
          { lx: node.sx + 10, ly: node.sy, align: 'left' },
          { lx: node.sx - 10, ly: node.sy, align: 'right' },
          { lx: node.sx, ly: node.sy - 14, align: 'center' },
          { lx: node.sx, ly: node.sy + 14, align: 'center' },
        ];
        let chosen = null;
        for (const cand of candidates) {
          const bx = cand.align === 'left' ? cand.lx : cand.align === 'right' ? cand.lx - bw : cand.lx - bw / 2;
          const by = cand.ly - bh / 2;
          if (bx < 8 || bx + bw > viewW - 8 || by < topSafeY + 2 || by + bh > bottomSafeY - 2) continue;
          const box = { l: bx, r: bx + bw, t: by, b: by + bh, ownerId: `k:${node.kitchen.id}` };
          if (!overlaps(box, `k:${node.kitchen.id}`)) {
            chosen = { box, cy: by + bh / 2 };
            break;
          }
        }

        // Never draw orphan unlabeled sub-region diamonds that crowd out the map!
        if (!chosen) continue;

        placedLeafPins.push({ x: node.sx, y: node.sy });
        placedPins.push({ x: node.sx, y: node.sy });
        this.shownKitchenIds.add(node.kitchen.id);

        const alpha = isHovered ? 1 : leafFade * (inSelCountry ? 1 : 0.78);
        const isDark = pal.bg === '#09090B';

        // Crisp rotated 45° diamond + refined halo ring
        ctx.save();
        ctx.globalAlpha = alpha;
        const dr = isHovered ? 5.4 : isMobile ? (inSelCountry ? 3.8 : 3.2) : (inSelCountry ? 4.4 : 3.6);
        if (isHovered || inSelCountry) {
          ctx.strokeStyle = isHovered ? pal.signal : pal.ringOuter;
          ctx.lineWidth = isHovered ? 1.4 : 0.85;
          const hr = dr + (isMobile ? 2.4 : 3.0);
          ctx.beginPath();
          ctx.moveTo(node.sx, node.sy - hr);
          ctx.lineTo(node.sx + hr, node.sy);
          ctx.lineTo(node.sx, node.sy + hr);
          ctx.lineTo(node.sx - hr, node.sy);
          ctx.closePath();
          ctx.stroke();
        }
        ctx.fillStyle = isHovered ? pal.signal : pal.ink;
        this.#drawDiamond(ctx, node.sx, node.sy, dr);
        ctx.restore();

        labelBoxes.push(chosen.box);
        if (isHovered) {
          hoveredLabelRect = { left: chosen.box.l, right: chosen.box.r, top: chosen.box.t, bottom: chosen.box.b };
        }
        // High-contrast crisp micro-pill plate behind zoomed-in region/city names
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.fillStyle = isHovered
          ? pal.signal
          : isDark
            ? 'rgba(13, 18, 26, 0.88)'
            : 'rgba(255, 255, 255, 0.94)';
        ctx.fillRect(chosen.box.l, chosen.box.t, bw, bh);
        ctx.strokeStyle = isHovered
          ? pal.signal
          : inSelCountry
            ? pal.ringOuter
            : pal.axis;
        ctx.lineWidth = isHovered ? 1.2 : 0.85;
        ctx.strokeRect(chosen.box.l + 0.5, chosen.box.t + 0.5, bw - 1, bh - 1);
        ctx.font = '600 10px "JetBrains Mono", ui-monospace, monospace';
        ctx.fillStyle = isHovered ? '#FFFFFF' : pal.ink;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(cityLbl, chosen.box.l + padPX, chosen.cy + 0.5);
        ctx.restore();
      }
    };

    if (regionFade > 0.25) {
      drawTier2Regions();
      drawTier1Countries();
    } else {
      drawTier1Countries();
      drawTier2Regions();
    }

    // Layout transient hover preview card AFTER idle labels so it never pushes map labels and avoids the hovered country's own name!
    if (isHoverPreview && destNode && destNode.visible && activeTarget?.dishName && !isDestAlreadyCompared) {
      const safeRight = !isMobile && comparedNodes.length > 0 ? Math.max(360, viewW - 344) : viewW;
      destLayout = this.#layoutDishCallout(ctx, {
        pinX: destNode.sx,
        pinY: destNode.sy,
        variant: 'dest',
        dishName: activeTarget.dishName,
        placeLabel: activeTarget.label || '',
        flag: activeTarget.flag || '',
        iso2: activeTarget.iso2 || '',
        viewW: safeRight,
        topSafeY,
        bottomSafeY,
        avoidRect: originLayout?.rect || null,
        avoidRect2: hoveredLabelRect,
        touchPoint,
      });
    }

    // 5c. Subtle crimson rim-push indicator when dragging past the globe perimeter to rotate Earth!
    if (isDragging && Number.isFinite(rimPushAngle)) {
      ctx.save();
      ctx.strokeStyle = pal.signalGlow || 'rgba(255, 59, 48, 0.28)';
      ctx.lineWidth = 7;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.arc(cx, cy, R + 2, rimPushAngle - 0.46, rimPushAngle + 0.46);
      ctx.stroke();

      ctx.strokeStyle = pal.signal;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(cx, cy, R + 2, rimPushAngle - 0.34, rimPushAngle + 0.34);
      ctx.stroke();
      ctx.restore();
    }

    // 5d. First-time show-don't-tell spotlight: multi-country tap-to-compare demo!
    if (tourSpotlight && !isDragging && origNode?.visible && comparedNodes.length === 0) {
      ctx.save();
      const spotGrad = ctx.createRadialGradient(origNode.sx, origNode.sy, 32, origNode.sx, origNode.sy, Math.max(210, R * 0.78));
      const isDark = pal.bg === '#09090B';
      spotGrad.addColorStop(0, 'rgba(0, 0, 0, 0)');
      spotGrad.addColorStop(1, isDark ? 'rgba(9, 9, 11, 0.48)' : 'rgba(250, 250, 250, 0.46)');
      ctx.fillStyle = spotGrad;
      ctx.beginPath();
      ctx.arc(cx, cy, R + 2, 0, Math.PI * 2);
      ctx.fill();

      // Pick up to 2 clean visible nearby countries to demonstrate tapping multiple countries to compare!
      const demoCandidates = [];
      for (const item of projCountries) {
        if (!item.visible || item.country.id === origCountryId) continue;
        if (this.shownCountryIds.size > 0 && !this.shownCountryIds.has(item.country.id)) continue;
        const d = Math.hypot(item.sx - origNode.sx, item.sy - origNode.sy);
        if (d < 64 || d > Math.min(260, R * 0.80)) continue;
        demoCandidates.push({ item, score: Math.abs(d - 135) - (item.country.prominence || 3) * 14 });
      }
      demoCandidates.sort((a, b) => a.score - b.score);
      const demos = [];
      for (const cand of demoCandidates) {
        if (demos.length >= 2) break;
        if (demos.every((d) => Math.hypot(d.sx - cand.item.sx, d.sy - cand.item.sy) > 72)) {
          demos.push(cand.item);
        }
      }

      if (demos.length > 0) {
        const cycle = (this.animTime % 3.2) / 3.2;
        const fadeOut = cycle > 0.84 ? Math.max(0, 1 - (cycle - 0.84) / 0.16) : 1;

        demos.forEach((demoNode, idx) => {
          const startAt = idx === 0 ? 0.06 : 0.40;
          if (cycle < startAt) return;
          const localT = clamp((cycle - startAt) / 0.24, 0, 1);
          const eased = 1 - Math.pow(1 - localT, 3);
          const midX = (origNode.sx + demoNode.sx) * 0.5;
          const midY = (origNode.sy + demoNode.sy) * 0.5 - 22;

          ctx.save();
          ctx.globalAlpha = 0.85 * eased * fadeOut;
          ctx.strokeStyle = pal.signal;
          ctx.lineWidth = idx === 0 ? 2.1 : 1.8;
          ctx.setLineDash([5, 4]);
          ctx.beginPath();
          ctx.moveTo(origNode.sx, origNode.sy);
          ctx.quadraticCurveTo(midX, midY, demoNode.sx, demoNode.sy);
          ctx.stroke();
          ctx.setLineDash([]);

          // Tap ripple ring + pinned dot on the demo country
          ctx.fillStyle = pal.signal;
          ctx.beginPath();
          ctx.arc(demoNode.sx, demoNode.sy, 4.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = pal.signal;
          ctx.lineWidth = 1.6;
          ctx.globalAlpha = 0.78 * (1 - localT * 0.55) * fadeOut;
          ctx.beginPath();
          ctx.arc(demoNode.sx, demoNode.sy, 8 + eased * 13, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        });
      }
      ctx.restore();
    }

    // 6. Multi-Country Similar-Dish Geodesic Arcs & Desktop Hover Preview Arc
    const drawGeodesicConnection = (targetNode, { isPrimary = true, dashed = false, showChevrons = false } = {}) => {
      if (!origNode || !targetNode) return;
      const pts = [];
      let endAng = Math.atan2(targetNode.sy - origNode.sy, targetNode.sx - origNode.sx);

      if (targetNode.visible && origNode.kitchen?.xyz && targetNode.xyz) {
        const v1 = origNode.kitchen.xyz;
        const v2 = targetNode.xyz;
        const dot = clamp(v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2], -1, 1);
        const omega = Math.acos(dot);
        const steps = 48;
        for (let s = 0; s <= steps; s++) {
          const t = s / steps;
          let ax, ay, az;
          if (omega < 1e-4) {
            ax = v1[0]; ay = v1[1]; az = v1[2];
          } else {
            const s1 = Math.sin((1 - t) * omega) / Math.sin(omega);
            const s2 = Math.sin(t * omega) / Math.sin(omega);
            ax = s1 * v1[0] + s2 * v2[0];
            ay = s1 * v1[1] + s2 * v2[1];
            az = s1 * v1[2] + s2 * v2[2];
          }
          const lift = 1 + Math.sin(t * Math.PI) * Math.min(0.24, 0.06 + (omega / Math.PI) * 0.22);
          const pt = this.projectXYZ(ax * lift, ay * lift, az * lift, cx, cy, R);
          if (pt.z > -0.05) pts.push(pt);
        }
        if (pts.length >= 2) {
          pts.push({ sx: targetNode.sx, sy: targetNode.sy });
          const prev = pts[Math.max(0, pts.length - 4)];
          endAng = Math.atan2(targetNode.sy - prev.sy, targetNode.sx - prev.sx);
        }
      }

      if (pts.length < 2 && originHandle && targetNode.visible) {
        const sx0 = originHandle.x;
        const sy0 = originHandle.y;
        const dx = targetNode.sx - sx0;
        const dy = targetNode.sy - sy0;
        const dist = Math.hypot(dx, dy) || 1;
        const bow = Math.min(40, dist * 0.14);
        const mx = (sx0 + targetNode.sx) * 0.5 - (dy / dist) * bow;
        const my = (sy0 + targetNode.sy) * 0.5 + (dx / dist) * bow;
        const steps = 24;
        for (let s = 0; s <= steps; s++) {
          const t = s / steps;
          const u = 1 - t;
          pts.push({
            sx: u * u * sx0 + 2 * u * t * mx + t * t * targetNode.sx,
            sy: u * u * sy0 + 2 * u * t * my + t * t * targetNode.sy,
          });
        }
        const prev = pts[Math.max(0, pts.length - 3)];
        endAng = Math.atan2(targetNode.sy - prev.sy, targetNode.sx - prev.sx);
      }

      if (pts.length < 2) return;

      ctx.save();
      if (dashed) {
        ctx.globalAlpha = 0.62;
        ctx.strokeStyle = pal.signal;
        ctx.lineWidth = 1.65;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(pts[0].sx, pts[0].sy);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].sx, pts[i].sy);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.restore();
        return;
      }

      if (isPrimary) {
        ctx.globalAlpha = 0.96;
        ctx.strokeStyle = pal.signalGlow || 'rgba(255, 59, 48, 0.22)';
        ctx.lineWidth = 6.5;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(pts[0].sx, pts[0].sy);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].sx, pts[i].sy);
        ctx.stroke();

        ctx.strokeStyle = pal.signal;
        ctx.lineWidth = 2.3;
        ctx.beginPath();
        ctx.moveTo(pts[0].sx, pts[0].sy);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].sx, pts[i].sy);
        ctx.stroke();
      } else {
        // Inactive pinned arcs fade softly into the background so only the active result commands full visual focus
        ctx.globalAlpha = 0.26;
        ctx.strokeStyle = pal.signal;
        ctx.lineWidth = 1.35;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(pts[0].sx, pts[0].sy);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].sx, pts[i].sy);
        ctx.stroke();
      }

      if (showChevrons) {
        const phase = (this.animTime * 0.65) % 1;
        for (let k = 0; k < 2; k++) {
          const frac = (phase + k / 2) % 1;
          if (frac < 0.16 || frac > 0.84) continue;
          const idx = Math.min(pts.length - 2, Math.floor(frac * (pts.length - 1)));
          const a = pts[idx];
          const b = pts[idx + 1];
          const segAng = Math.atan2(b.sy - a.sy, b.sx - a.sx);
          const fade = Math.sin(frac * Math.PI);
          this.#drawChevron(ctx, a.sx, a.sy, segAng, 4.4, 0.88 * fade);
        }
      }
      ctx.restore();
    };

    // Draw faded background arcs for inactive pinned countries first, then active arc on top!
    for (let ci = comparedNodes.length - 1; ci >= 0; ci--) {
      const cn = comparedNodes[ci];
      if (!cn.visible || cn === activeCompareNode) continue;
      drawGeodesicConnection(cn, { isPrimary: false, dashed: false, showChevrons: false });
    }
    if (activeCompareNode && activeCompareNode.visible) {
      drawGeodesicConnection(activeCompareNode, { isPrimary: true, dashed: false, showChevrons: true });
    }

    // Desktop hover preview arc (subtle dashed line before user clicks to pin)
    if (origNode && destNode && destNode.visible && activeTarget?.isHoverPreview && !isDestAlreadyCompared) {
      drawGeodesicConnection(destNode, { isPrimary: false, dashed: true, showChevrons: false });
    }

    // 7. TOP LAYER: Compact Inactive Pinned Markers -> Origin Anchor -> Active Full-Opaque Result
    for (let ci = comparedNodes.length - 1; ci >= 0; ci--) {
      const cn = comparedNodes[ci];
      if (!cn.visible || cn === activeCompareNode) continue;
      const isDark = pal.bg === '#09090B';
      ctx.save();
      ctx.globalAlpha = 0.82;
      ctx.fillStyle = pal.signal;
      ctx.fillRect(cn.sx - 3, cn.sy - 3, 6, 6);
      ctx.strokeStyle = pal.signal;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(cn.sx, cn.sy, 8.5, 0, Math.PI * 2);
      ctx.stroke();

      if (cn.compactPill) {
        const { x, y, w, h, lbl } = cn.compactPill;
        ctx.globalAlpha = 0.92;
        ctx.fillStyle = isDark ? 'rgba(13, 18, 26, 0.90)' : 'rgba(255, 255, 255, 0.94)';
        ctx.fillRect(x, y, w, h);
        ctx.strokeStyle = pal.signal;
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
        ctx.font = '600 9.5px "JetBrains Mono", ui-monospace, monospace';
        ctx.fillStyle = pal.ink;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(lbl, x + w * 0.5, y + h * 0.5 + 0.5);
      }
      ctx.restore();
    }

    if (origNode && originHandle) {
      const ox = originHandle.x;
      const oy = originHandle.y;
      const pulseR = 10 + ((this.animTime * 15) % 13);
      const pulseAlpha = Math.max(0, 0.56 * (1 - (pulseR - 10) / 13));
      ctx.strokeStyle = `rgba(255, 59, 48, ${pulseAlpha.toFixed(3)})`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(ox, oy, pulseR, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = pal.signal;
      ctx.beginPath();
      ctx.arc(ox, oy, originHandle.isDocked ? 5.5 : 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = pal.ink;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(ox, oy, originHandle.isDocked ? 9 : 8.5, 0, Math.PI * 2);
      ctx.stroke();

      // Subtle off-horizon directional chevron when origin is docked to the rim/edge
      if (originHandle.isDocked) {
        const chx = ox + Math.cos(originHandle.dockAngle) * 14.5;
        const chy = oy + Math.sin(originHandle.dockAngle) * 14.5;
        ctx.save();
        ctx.translate(chx, chy);
        ctx.rotate(originHandle.dockAngle);
        ctx.strokeStyle = pal.signal;
        ctx.lineWidth = 1.8;
        ctx.lineCap = 'square';
        ctx.beginPath();
        ctx.moveTo(-3.2, -3.8);
        ctx.lineTo(1.8, 0);
        ctx.lineTo(-3.2, 3.8);
        ctx.stroke();
        ctx.restore();
      }

      if (originLayout) {
        this.#paintDishCallout(ctx, originLayout, pal, {
          dimmed: isDragging,
          alpha: this.originCardAlpha,
          docked: originHandle.isDocked,
          showClose: true,
        });
      }
    }

    // Active selected comparison result drawn last at full 1.0 opacity!
    if (activeCompareNode && activeCompareNode.visible) {
      ctx.save();
      ctx.globalAlpha = 1;
      ctx.fillStyle = pal.signal;
      ctx.fillRect(activeCompareNode.sx - 3.75, activeCompareNode.sy - 3.75, 7.5, 7.5);
      ctx.strokeStyle = pal.signal;
      ctx.lineWidth = 1.65;
      ctx.beginPath();
      ctx.arc(activeCompareNode.sx, activeCompareNode.sy, 11.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      if (activeCompareNode.layout) {
        this.#paintDishCallout(ctx, activeCompareNode.layout, pal, { alpha: 1, showClose: true });
      }
    }

    // Desktop hover preview reticle & callout
    if (destNode && destNode.visible && destLayout && !isDestAlreadyCompared) {
      ctx.save();
      ctx.globalAlpha = activeTarget?.isHoverPreview ? 0.9 : 1;
      ctx.fillStyle = pal.signal;
      ctx.fillRect(destNode.sx - 3.5, destNode.sy - 3.5, 7, 7);
      ctx.strokeStyle = pal.signal;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(destNode.sx, destNode.sy, 10.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      this.#paintDishCallout(ctx, destLayout, pal, {
        alpha: activeTarget?.isHoverPreview ? 0.92 : 1,
      });
    }

    ctx.restore();
  }
}
