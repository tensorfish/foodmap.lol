/**
 * Flavor Atlas: Zero-Dependency Browser Neural Inference Engine (FlavorNet-V11)
 * Runs FlavorNet-V11 (FAL9/DSH9 int8) locally at 60fps (<0.12 ms/frame)
 * with zero cloud calls and zero runtime regex classification bloat.
 */

import { createSearch } from './search.js?v=16.2';
import { buildVariantIndex } from '../js/identity.js?v=16.1';

const ASSET_VER = '16.2';
const RAD = Math.PI / 180;
const INV255 = 1.0 / 255.0;

const CANONICAL_ARCHETYPES = (
  'dumpling|noodle_soup|stir_fry_noodle|dry_pasta|rich_curry_stew|clear_soup_broth|' +
  'rice_pilaf_biryani|grilled_skewer_bbq|roasted_meat_poultry|fried_crispy_cutlet|' +
  'flatbread_pizza|stuffed_pastry_pie|raw_cured_ceviche|fresh_salad_slaw|' +
  'dip_mezze_spread|porridge_congee|braised_legume_dal|seafood_stew_roast|' +
  'egg_savory_pancake|taco_wrap_roll|sweet_cake_tart|sweet_fried_pastry|' +
  'chilled_custard_pudding|cookie_confection'
).split('|');

// --- Math, Bitwise & String Primitives ---

const gelu = (x) => x / (1.0 + Math.exp(-1.702 * x));
const sigmoid = (x) => (x >= 0 ? 1.0 / (1.0 + Math.exp(-x)) : (() => { const z = Math.exp(x); return z / (1.0 + z); })());
const align4 = (off) => (off + 3) & ~3;

function popcount32(v) {
  v = v - ((v >>> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

const firstBitIdx = (mask) => (mask ? 31 - Math.clz32(mask & -mask) : -1);

function haversineKm(lat1, lon1, lat2, lon2) {
  const s1 = Math.sin((lat2 - lat1) * RAD * 0.5);
  const s2 = Math.sin((lon2 - lon1) * RAD * 0.5);
  const a = s1 * s1 + Math.cos(lat1 * RAD) * Math.cos(lat2 * RAD) * s2 * s2;
  return Math.round(6371.0 * 2.0 * Math.atan2(Math.sqrt(a), Math.sqrt(Math.max(0, 1.0 - a))));
}

function foldAscii(str) {
  return String(str || '').toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '')
    .replace(/ı/g, 'i').replace(/ł/g, 'l').replace(/ø/g, 'o')
    .replace(/æ/g, 'ae').replace(/œ/g, 'oe').replace(/ß/g, 'ss');
}

function formatDuration(mins) {
  const m = Math.max(5, Math.round(mins || 30));
  if (m < 60) return `${m}m`;
  if (m % 60 === 0) return `${m / 60}h`;
  return m === 90 ? '1.5h' : m < 120 ? `${m}m` : `${(m / 60).toFixed(1)}h`;
}

function lruSet(map, key, val, maxSize) {
  if (map.size >= maxSize) map.delete(map.keys().next().value);
  map.set(key, val);
}

function lowerBoundU16(arr, target) {
  let lo = 0, hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// --- Binary Parsers (FAL9/DSH9 V11 zero-copy int8 + V10 backward compat) ---

function readLinearBlockInt8(buf, off, outDim, inDim) {
  const wLen = outDim * inDim;
  const w = new Int8Array(buf, off, wLen);
  off = align4(off + wLen);
  const scales = new Float32Array(buf, off, outDim);
  const bias = new Float32Array(buf, off + outDim * 4, outDim);
  return { layer: { outDim, inDim, w, scales, bias }, off: off + outDim * 8 };
}

const skipLinearBlockInt8 = (off, outDim, inDim) => align4(off + outDim * inDim) + outDim * 8;

function parseWeightsBin(buf) {
  const hdr = new Uint32Array(buf, 0, 12);
  if (hdr[0] !== 0x394c4146) throw new Error(`Unsupported weights.bin header: 0x${hdr[0].toString(16)}`);
  const [, version, dIn, dStruct, dHidden, dSoul, nKitchens, nFlavor, nIng = 1024, embDim = 32, nArchetypes = 24, flags = 0] = hdr;
  let off = 48;

  // V11 decoder-only bundle (flags & 2) strips unused encoder weights (~1.8 MB gzip freed)
  if ((flags & 2) === 0) {
    off = skipLinearBlockInt8(off, dHidden, dIn) + dHidden * 8;
    for (let b = 0; b < 2; b++) {
      off += dHidden * 8;
      off = skipLinearBlockInt8(skipLinearBlockInt8(skipLinearBlockInt8(off, dHidden, dHidden), dHidden, dHidden), dHidden, dHidden);
    }
    for (const [o, i] of [[dSoul, dHidden], [nKitchens, dHidden], [nFlavor, dSoul], [nArchetypes, dSoul], [4, dSoul], [7, dSoul]]) {
      off = skipLinearBlockInt8(off, o, i);
    }
  }

  const kitchenEmb = new Float32Array(buf, off, nKitchens * embDim);
  off += nKitchens * embDim * 4;
  const r1 = readLinearBlockInt8(buf, off, dHidden, dSoul + embDim);
  const r2 = readLinearBlockInt8(buf, r1.off, dStruct, dHidden);
  off = r2.off;
  const idf = new Float32Array(buf, off, dStruct);
  off += dStruct * 4;
  const ksCount = nKitchens * nIng;
  const ksQ = new Int8Array(buf, off, ksCount);
  const ksRowScales = new Float32Array(buf, align4(off + ksCount), nKitchens);
  return { version, dIn, dStruct, dHidden, dSoul, nKitchens, nFlavor, nIng, embDim, nArchetypes, flags, kitchenEmb, dec1: r1.layer, dec2: r2.layer, idf, ksRowScales, ksQ };
}

function unpackNormalizedInt8(zQ, scales, nRows, dim) {
  const out = new Float32Array(nRows * dim);
  for (let i = 0; i < nRows; i++) {
    const sc = scales[i], base = i * dim;
    let normSq = 0;
    for (let j = 0; j < dim; j++) { const v = zQ[base + j] * sc; out[base + j] = v; normSq += v * v; }
    if (normSq > 1e-12) {
      const inv = 1.0 / Math.sqrt(normSq);
      for (let j = 0; j < dim; j++) out[base + j] *= inv;
    }
  }
  return out;
}

function parseDishesBin(buf, ctxDimHint = 20) {
  const hdr = new Uint32Array(buf, 0, 6);
  if (hdr[0] !== 0x39485344) throw new Error(`Unsupported dishes.bin header: 0x${hdr[0].toString(16)}`);
  const [, nDishes, dSoul, nFlavor, nArchetypes = 24, flags = 0] = hdr;
  let off = 24;

  const readU8 = (len) => { const a = new Uint8Array(buf, off, len); off = align4(off + len); return a; };
  const readI8 = (len) => { const a = new Int8Array(buf, off, len); off = align4(off + len); return a; };
  const readU16 = (len) => { const a = new Uint16Array(buf, off, len); off = align4(off + len * 2); return a; };
  const readU32 = (len) => { const a = new Uint32Array(buf, off, len); off += len * 4; return a; };
  const readF32 = (len) => { const a = new Float32Array(buf, off, len); off += len * 4; return a; };
  const toNormU8 = (arr) => { const f = new Float32Array(arr.length); for (let i = 0; i < arr.length; i++) f[i] = arr[i] * INV255; return f; };

  const zSoul = unpackNormalizedInt8(readI8(nDishes * dSoul), readF32(nDishes), nDishes, dSoul);
  const flavors = toNormU8(readU8(nDishes * nFlavor));
  const archetype = readU8(nDishes);
  const regSpec = readU8(nDishes);

  let ctxDim = 0, dishContext = null;
  if ((flags & 2) !== 0) {
    const want = ctxDimHint > 0 ? ctxDimHint : 20;
    if (off + nDishes * want <= buf.byteLength) { ctxDim = want; dishContext = toNormU8(readU8(nDishes * ctxDim)); }
  }
  const dishLineage = ((flags & 4) !== 0 && off + nDishes <= buf.byteLength) ? readU8(nDishes) : null;

  let dCore = 0, zCore = null;
  if ((flags & 8) !== 0 && off + 4 <= buf.byteLength) {
    dCore = readU32(1)[0];
    zCore = unpackNormalizedInt8(readI8(nDishes * dCore), readF32(nDishes), nDishes, dCore);
  }

  let craftProbs = null, cookCal = null;
  if ((flags & 16) !== 0 && off + nDishes * 7 <= buf.byteLength) {
    craftProbs = toNormU8(readU8(nDishes * 7));
    cookCal = readU16(nDishes);
  }

  let inv = null;
  if ((flags & 32) !== 0 && off + nDishes * 40 <= buf.byteLength) {
    inv = {
      cat: readU8(nDishes), subfmt: readU8(nDishes), dishFlags: readU8(nDishes), quality: readI8(nDishes),
      meatTitle: readU32(nDishes), meatAll: readU32(nDishes),
      heroTitleLo: readU32(nDishes), heroTitleHi: readU32(nDishes), heroAllLo: readU32(nDishes), heroAllHi: readU32(nDishes),
      protTitle: readU16(nDishes), protAll: readU16(nDishes), carrier: readU16(nDishes),
      dessert: readU16(nDishes), spiceMask: readU16(nDishes), vegTitle: readU16(nDishes), vegAll: readU16(nDishes),
    };
  }

  return { nDishes, dSoul, nFlavor, nArchetypes, flags, zSoul, flavors, archetype, regSpec, dishContext, ctxDim, dishLineage, dCore, zCore, craftProbs, cookCal, inv };
}

function linearSingleRowSigmoidInt8(layer, x, rowIdx) {
  const { inDim, w, scales, bias } = layer;
  const rowOff = rowIdx * inDim, lim4 = inDim & ~3;
  let acc = 0.0, i = 0;
  for (; i < lim4; i += 4) acc += w[rowOff + i] * x[i] + w[rowOff + i + 1] * x[i + 1] + w[rowOff + i + 2] * x[i + 2] + w[rowOff + i + 3] * x[i + 3];
  for (; i < inDim; i++) acc += w[rowOff + i] * x[i];
  return sigmoid(acc * scales[rowIdx] + bias[rowIdx]);
}

// --- Asset Loader (browser streaming fetch / Node local fs) ---

async function fetchWithProgress(url, fallbackBytes, onChunk) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed loading ${url} (HTTP ${res.status})`);
  const rawHeader = Number(res.headers.get('x-raw-length'));
  const clHeader = Number(res.headers.get('content-length'));
  const expected = rawHeader > 0 ? rawHeader : (!res.headers.get('content-encoding') && clHeader > 0 ? clHeader : fallbackBytes);
  if (onChunk) onChunk(0, expected);
  if (res.body && typeof res.body.getReader === 'function') {
    const reader = res.body.getReader(), chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      if (onChunk) onChunk(received, Math.max(expected, received));
    }
    const merged = new Uint8Array(received);
    let offset = 0;
    for (const ch of chunks) { merged.set(ch, offset); offset += ch.byteLength; }
    if (onChunk) onChunk(received, received);
    return merged.buffer;
  }
  const ab = await res.arrayBuffer();
  if (onChunk) onChunk(ab.byteLength, ab.byteLength);
  return ab;
}

async function loadBinaryAndJson(baseUrl, onProgress) {
  const cleanBase = baseUrl.replace(/\/+$/, '');
  if (typeof process !== 'undefined' && process.versions?.node && !/^https?:\/\//i.test(cleanBase)) {
    const fsMod = 'node:fs/promises';
    const pathMod = 'node:path';
    const fs = await import(/* @vite-ignore */ fsMod);
    const path = await import(/* @vite-ignore */ pathMod);
    const dir = cleanBase.startsWith('file://') ? new URL(cleanBase).pathname : cleanBase;
    const [wBuf, dBuf, aTxt] = await Promise.all([
      fs.readFile(path.join(dir, 'weights.bin')), fs.readFile(path.join(dir, 'dishes.bin')), fs.readFile(path.join(dir, 'atlas.json'), 'utf8'),
    ]);
    const toAB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
    let jsBytes = 0;
    for (const name of ['flavorEngine.js', 'search.js']) {
      try { jsBytes += (await fs.stat(path.join(dir, name))).size; } catch {}
    }
    const total = wBuf.byteLength + dBuf.byteLength + Buffer.byteLength(aTxt, 'utf8');
    if (onProgress) onProgress({ progress: 1, loadedBytes: total, totalBytes: total, stage: 'ready', label: 'Ready to explore' });
    return { wAB: toAB(wBuf), dAB: toAB(dBuf), atlas: JSON.parse(aTxt), bundleBytes: total + jsBytes };
  }

  const assets = [
    { url: `${cleanBase}/atlas.json?v=${ASSET_VER}`, fallback: 2640000 },
    { url: `${cleanBase}/weights.bin?v=${ASSET_VER}`, fallback: 820000 },
    { url: `${cleanBase}/dishes.bin?v=${ASSET_VER}`, fallback: 3290000 },
  ];
  const st = assets.map((a) => ({ loaded: 0, total: a.fallback }));
  const emit = () => {
    if (!onProgress) return;
    let loadedBytes = 0, totalBytes = 0;
    for (const s of st) { loadedBytes += s.loaded; totalBytes += s.total; }
    const f = totalBytes > 0 ? Math.min(1, loadedBytes / totalBytes) : 0;
    onProgress({
      progress: f * 0.9, loadedBytes, totalBytes, stage: 'downloading',
      label: f < 0.35 ? 'Gathering authentic world dishes…' : f < 0.78 ? 'Awakening regional kitchens…' : 'Warming the tasting lantern…',
    });
  };
  emit();
  const [aAB, wAB, dAB] = await Promise.all(assets.map((a, i) => fetchWithProgress(a.url, a.fallback, (l, t) => { st[i].loaded = l; st[i].total = t; emit(); })));
  const totalBytes = aAB.byteLength + wAB.byteLength + dAB.byteLength;
  if (onProgress) onProgress({ progress: 0.94, loadedBytes: totalBytes, totalBytes, stage: 'preparing', label: 'Arranging the taste field…' });
  return { wAB, dAB, atlas: JSON.parse(new TextDecoder('utf-8').decode(new Uint8Array(aAB))), bundleBytes: totalBytes + 52000 };
}

// --- Static Culinary Affinity LUTs & Compact Display Labels ---

function buildSquareLut(n, bridges) {
  const lut = new Float32Array(n * n);
  for (let i = 0; i < n; i++) {
    lut[i * n + i] = 1.0;
    const row = bridges[i];
    if (row) for (const [k, v] of Object.entries(row)) lut[i * n + Number(k)] = v;
  }
  return lut;
}

const FORMAT_AFF_LUT = buildSquareLut(16, {
  0: { 10: 0.68, 9: 0.50, 14: 0.38, 1: 0.25 }, 1: { 2: 0.45, 0: 0.36, 10: 0.32 }, 2: { 1: 0.42, 9: 0.36, 3: 0.25 },
  3: { 0: 0.32, 9: 0.35, 2: 0.25 }, 4: { 7: 0.62, 5: 0.52, 6: 0.40, 9: 0.32 }, 5: { 4: 0.55, 14: 0.40, 6: 0.32 },
  6: { 4: 0.42, 8: 0.35, 5: 0.32 }, 7: { 4: 0.58, 10: 0.52, 9: 0.44, 8: 0.36 }, 8: { 9: 0.58, 7: 0.42, 6: 0.32, 0: 0.28 },
  9: { 0: 0.50, 8: 0.54, 7: 0.45, 10: 0.38 }, 10: { 0: 0.68, 7: 0.52, 14: 0.46, 9: 0.35 }, 11: { 12: 0.58 },
  12: { 11: 0.58, 5: 0.26 }, 13: { 14: 0.38, 5: 0.32, 0: 0.24 }, 14: { 10: 0.46, 0: 0.38, 5: 0.35 },
});
const BASE_AFF_LUT = buildSquareLut(8, {
  0: { 2: 0.30, 1: 0.26 }, 1: { 2: 0.55, 0: 0.30 }, 2: { 1: 0.55, 0: 0.35 },
  3: { 0: 0.14 }, 4: { 5: 0.56, 6: 0.28 }, 5: { 4: 0.56, 6: 0.32 }, 6: { 4: 0.34, 5: 0.30 },
});
const COURSE_PEN_LUT = new Float32Array([0, -0.05, -0.18, -0.75, -0.06, 0, -0.16, -0.75, -0.16, -0.14, 0, -0.75, -0.75, -0.75, -0.75, 0]);
const ARCHETYPE_BRIDGES = {
  dumpling: { stuffed_pastry_pie: 0.68, taco_wrap_roll: 0.42, fried_crispy_cutlet: 0.34, noodle_soup: 0.28, dry_pasta: 0.28 },
  noodle_soup: { clear_soup_broth: 0.74, stir_fry_noodle: 0.52, porridge_congee: 0.40, dry_pasta: 0.34, rich_curry_stew: 0.32 },
  stir_fry_noodle: { dry_pasta: 0.78, noodle_soup: 0.56, rice_pilaf_biryani: 0.42 },
  dry_pasta: { stir_fry_noodle: 0.78, noodle_soup: 0.36, dumpling: 0.34, rice_pilaf_biryani: 0.32 },
  rich_curry_stew: { braised_legume_dal: 0.74, seafood_stew_roast: 0.66, roasted_meat_poultry: 0.50, clear_soup_broth: 0.34, porridge_congee: 0.28 },
  clear_soup_broth: { noodle_soup: 0.74, porridge_congee: 0.56, seafood_stew_roast: 0.48, rich_curry_stew: 0.42, braised_legume_dal: 0.38 },
  rice_pilaf_biryani: { porridge_congee: 0.55, stir_fry_noodle: 0.40, dry_pasta: 0.32, rich_curry_stew: 0.30 },
  grilled_skewer_bbq: { roasted_meat_poultry: 0.72, taco_wrap_roll: 0.56, fried_crispy_cutlet: 0.44, seafood_stew_roast: 0.42 },
  roasted_meat_poultry: { grilled_skewer_bbq: 0.72, rich_curry_stew: 0.54, fried_crispy_cutlet: 0.46, seafood_stew_roast: 0.44 },
  fried_crispy_cutlet: { grilled_skewer_bbq: 0.44, roasted_meat_poultry: 0.46, dumpling: 0.36, stuffed_pastry_pie: 0.36 },
  flatbread_pizza: { stuffed_pastry_pie: 0.68, taco_wrap_roll: 0.56, egg_savory_pancake: 0.48 },
  stuffed_pastry_pie: { dumpling: 0.68, flatbread_pizza: 0.66, taco_wrap_roll: 0.46, fried_crispy_cutlet: 0.34 },
  raw_cured_ceviche: { fresh_salad_slaw: 0.68, dip_mezze_spread: 0.32, seafood_stew_roast: 0.28 },
  fresh_salad_slaw: { raw_cured_ceviche: 0.66, dip_mezze_spread: 0.46 },
  dip_mezze_spread: { fresh_salad_slaw: 0.48, flatbread_pizza: 0.28 },
  porridge_congee: { clear_soup_broth: 0.56, rice_pilaf_biryani: 0.54, braised_legume_dal: 0.48, noodle_soup: 0.38 },
  braised_legume_dal: { rich_curry_stew: 0.74, clear_soup_broth: 0.44, porridge_congee: 0.46 },
  seafood_stew_roast: { rich_curry_stew: 0.64, clear_soup_broth: 0.48, grilled_skewer_bbq: 0.46, roasted_meat_poultry: 0.44, raw_cured_ceviche: 0.34 },
  egg_savory_pancake: { flatbread_pizza: 0.48, stuffed_pastry_pie: 0.36, taco_wrap_roll: 0.34 },
  taco_wrap_roll: { flatbread_pizza: 0.58, grilled_skewer_bbq: 0.54, stuffed_pastry_pie: 0.46, dumpling: 0.40 },
  sweet_cake_tart: { cookie_confection: 0.56, sweet_fried_pastry: 0.54, chilled_custard_pudding: 0.50 },
  sweet_fried_pastry: { sweet_cake_tart: 0.54, cookie_confection: 0.54, chilled_custard_pudding: 0.34 },
  chilled_custard_pudding: { sweet_cake_tart: 0.50, sweet_fried_pastry: 0.34, cookie_confection: 0.34 },
  cookie_confection: { sweet_cake_tart: 0.56, sweet_fried_pastry: 0.54, chilled_custard_pudding: 0.34 },
};
const CATEGORY_AFF_LUT = new Float32Array([
  1, 0.56, 0.22, 0.25, 0.68, 0.36, 0.05, 0.05, 0.05, 0.08, 0.05, 0.05, 0.08, 0, 0,
  0.56, 1, 0.44, 0.34, 0.24, 0.28, 0.14, 0.12, 0.14, 0.14, 0.05, 0.12, 0.14, 0.05, 0,
  0.22, 0.44, 1, 0.18, 0.14, 0.16, 0.38, 0.46, 0.25, 0.14, 0, 0.05, 0.14, 0.18, 0,
  0.25, 0.34, 0.18, 1, 0.24, 0.38, 0.16, 0.16, 0.14, 0.24, 0.08, 0.1, 0.18, 0.05, 0,
  0.68, 0.24, 0.14, 0.24, 1, 0.58, 0.05, 0.05, 0.05, 0.1, 0.05, 0.08, 0.1, 0.08, 0,
  0.36, 0.28, 0.16, 0.38, 0.58, 1, 0.1, 0.14, 0.14, 0.48, 0.04, 0.06, 0.22, 0.1, 0,
  0.05, 0.14, 0.38, 0.16, 0.05, 0.1, 1, 0.52, 0.2, 0.18, 0.04, 0.08, 0.36, 0.2, 0,
  0.05, 0.12, 0.46, 0.16, 0.05, 0.14, 0.52, 1, 0.3, 0.36, 0.08, 0.14, 0.22, 0.12, 0,
  0.05, 0.14, 0.25, 0.14, 0.05, 0.14, 0.2, 0.3, 1, 0.5, 0.05, 0, 0.16, 0.12, 0,
  0.08, 0.14, 0.14, 0.24, 0.1, 0.48, 0.18, 0.36, 0.5, 1, 0.12, 0.12, 0.22, 0.08, 0,
  0.05, 0.05, 0, 0.08, 0.05, 0.04, 0.04, 0.08, 0.05, 0.12, 1, 0.62, 0.04, 0.24, 0,
  0.05, 0.12, 0.05, 0.1, 0.08, 0.06, 0.08, 0.14, 0, 0.12, 0.62, 1, 0.08, 0.28, 0,
  0.08, 0.14, 0.14, 0.18, 0.1, 0.22, 0.36, 0.22, 0.16, 0.22, 0.04, 0.08, 1, 0.1, 0,
  0, 0.05, 0.18, 0.05, 0.08, 0.1, 0.2, 0.12, 0.12, 0.08, 0.24, 0.28, 0.1, 1, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
]);
const CRAFT_AFF_LUT = new Float32Array([
  1, 0.25, 0.25, 0.15, 0.2, 0.1, 0.05, 0.25, 1, 0.58, 0.5, 0.3, 0.35, 0.4,
  0.25, 0.58, 1, 0.48, 0.15, 0.62, 0.35, 0.15, 0.5, 0.48, 1, 0.1, 0.42, 0.15,
  0.2, 0.3, 0.15, 0.1, 1, 0.2, 0.68, 0.1, 0.35, 0.62, 0.42, 0.2, 1, 0.55, 0.05, 0.4, 0.35, 0.15, 0.68, 0.55, 1,
]);

// Compact display label tables (zero regexes!)
const CATEGORY_IDS = 'noodle_soup|dry_noodle_pasta|dumpling_filled|rice_grain_dish|soup_broth|curry_stew_braise|flatbread_pizza_pancake|wrap_taco_sandwich|crisp_fried|grilled_roasted_seared|raw_cured_seafood|fresh_salad|egg_skillet|dip_small_plate|dessert_sweet'.split('|');
const KINSHIP_LABELS = ['Direct Equivalent', 'Close Equivalent', 'Local Parallel', 'Distant Cousin'];

// Bitmask constants matching offline export_bundle.py
const MEAT_LAND_BITS = 0x00000FFF, MEAT_SEA_BITS = 0x03FFF000;
const MEAT_FAM_MASKS = [0xF, 0x30, 0xC0, 0x100, 0xE00, 0x3F000, 0x1C0000, 0xE00000, 0x3000000];
const ANIMAL_PROT = 0x087F, LAND_MEAT = 0x081F, POULTRY = 0x0803, RED_MEAT = 0x000C, SEAFOOD = 0x0060, MEATLESS = 0x0780;
const SPICE_ACTIVE = 0x07, PREP_CHILLED = 1, PREP_POACHED = 2, PREP_HEAVY_FRY = 4;
const DESSERT_FORM_MASK = 0x41FF, DESSERT_FLAV_MASK = 0xBE00;
const HERO_ORCHARD = 0x0009001F, HERO_BERRY = 0x000000E0, HERO_CITRUS = 0x00000700, HERO_TROPICAL = 0x00007800;
const HERO_FRUIT_ALL = 0x000FFFFF, HERO_DARK = 0x00700000, HERO_NUT = 0x3F800000;
const HERO_FAM_MASKS = [HERO_ORCHARD, HERO_BERRY, HERO_CITRUS, HERO_TROPICAL, HERO_DARK, HERO_NUT];
const HERO_SAVORY_HI = 0xFFFFFF00, HERO_SWEET_HI = 0x0FFFFFBF;

const familyMask = (m, masks) => { let f = 0; for (let i = 0; i < masks.length; i++) if (m & masks[i]) f |= masks[i]; return f >>> 0; };

const CTX_WEIGHTS = new Float32Array([1.10, 1.55, 1.35, 0.70, 1.50, 0.80, 1.50, 1.60, 1.00, 1.60, 1.25, 0.80, 1.45, 1.45, 1.50, 1.35, 1.10, 1.55, 1.40, 1.35]);
const ROLE_SWAP_BONUS = new Float32Array([-1.50, 0.10, 0.44, 0.54, 0.42, 0.52, 0.38, 0.04]);
const NEUTRAL_SWAP_SET = new Set('salt|kosher salt|sea salt|table salt|fine salt|salt pepper|salt and pepper|water|ice|ice water|warm water|boiling water|oil|vegetable oil|canola oil|cooking oil|neutral oil|sunflower oil|corn oil|pepper|black pepper|white pepper|flour|all purpose flour|wheat flour|plain flour|cornstarch|corn starch|starch|sugar|white sugar|granulated sugar|caster sugar|baking powder|baking soda|yeast|egg|eggs|onion|yellow onion|white onion|garlic|broth|stock|chicken broth|chicken stock|beef broth|beef stock|vegetable broth|vegetable stock'.split('|'));
const NOISE_ING_RE = /^(de |del |la |el |al |sal |con |en |y |a |un |una |du |des |au |aux |di |da |in |to |of |or |and )|\b(taste|optional|divided|chopped|minced|sliced|diced|freshly|ground|powdered)\b/i;
const TITLE_STOP = new Set('with|and|in|the|of|a|an|style|dish|sauce|recipe|chicken|beef|pork|tofu|rice|noodles|pasta|soup|curry|salad'.split('|'));

// 6-axis orthogonalized polar flavor compass: [rich, fiery, bright, savory, aromatic, sweet]
const PALATE_SECTORS = [
  { id: 'spicy',    label: 'Spicy',    angleDeg: -90,  delta: [-0.22,  1.00,  0.04,  0.04,  0.08, -0.50], posW: [0.00, 0.96, 0.00, 0.00, 0.04, 0.00], offW: [0.34, 0.00, 0.26, 0.22, 0.24, 0.42], cue: 'chili heat and kick' },
  { id: 'rich',     label: 'Rich',     angleDeg: -30,  delta: [ 1.00, -0.36, -0.45,  0.06, -0.14,  0.14], posW: [0.96, 0.00, 0.00, 0.04, 0.00, 0.00], offW: [0.00, 0.54, 0.36, 0.36, 0.32, 0.16], cue: 'velvety richness and body' },
  { id: 'savory',   label: 'Savory',   angleDeg:  30,  delta: [-0.14,  0.04, -0.16,  1.00,  0.02, -0.65], posW: [0.00, 0.00, 0.00, 0.96, 0.04, 0.00], offW: [0.40, 0.28, 0.26, 0.00, 0.28, 0.58], cue: 'deep roasted umami' },
  { id: 'sweet',    label: 'Sweet',    angleDeg:  90,  delta: [ 0.08, -0.62, -0.06, -0.22,  0.04,  1.00], posW: [0.00, 0.00, 0.00, 0.00, 0.00, 1.00], offW: [0.20, 0.48, 0.24, 0.18, 0.22, 0.00], cue: 'caramelized sweetness and mildness' },
  { id: 'tangy',    label: 'Tangy',    angleDeg:  150, delta: [-0.46,  0.04,  1.00, -0.16, -0.10, -0.12], posW: [0.00, 0.00, 0.96, 0.00, 0.04, 0.00], offW: [0.42, 0.28, 0.00, 0.30, 0.42, 0.28], cue: 'bright citrus and crisp acidity' },
  { id: 'aromatic', label: 'Aromatic', angleDeg: -150, delta: [-0.24, -0.16, -0.06, -0.12,  1.00,  0.04], posW: [0.00, 0.00, 0.04, 0.00, 0.96, 0.00], offW: [0.32, 0.38, 0.40, 0.32, 0.00, 0.24], cue: 'fragrant herbs and warm spice' },
].map((s) => ({ ...s, shortLabel: s.label, angleRad: s.angleDeg * RAD, ux: Math.cos(s.angleDeg * RAD), uy: Math.sin(s.angleDeg * RAD) }));

const CRAFT_LANE_DEFS = [
  { id: 'fresh',   label: 'Fresh & Raw',       laneIdx: 0, angleDeg:  170, targetMins: 15,  cue: 'chilled raw freshness' },
  { id: 'skillet', label: 'Quick Skillet',     laneIdx: 1, angleDeg:  -90, targetMins: 20,  cue: 'high-heat wok and skillet sear' },
  { id: 'charred', label: 'Charred & Grilled', laneIdx: 2, angleDeg:  -38, targetMins: 25,  cue: 'open-flame char and smoke' },
  { id: 'crisp',   label: 'Crisp & Fried',     laneIdx: 3, angleDeg:   14, targetMins: 25,  cue: 'golden crackling crunch' },
  { id: 'brothy',  label: 'Brothy & Noodle',   laneIdx: 4, angleDeg:  118, targetMins: 40,  cue: 'steaming aromatic broth' },
  { id: 'baked',   label: 'Baked & Roasted',   laneIdx: 5, angleDeg: -140, targetMins: 50,  cue: 'oven-baked warmth and roast depth' },
  { id: 'simmer',  label: 'Slow Simmer',       laneIdx: 6, angleDeg:   66, targetMins: 120, cue: 'patient slow-simmered tenderness' },
].map((l) => ({ ...l, shortLabel: l.label.split(' ')[0], angleRad: l.angleDeg * RAD, ux: Math.cos(l.angleDeg * RAD), uy: Math.sin(l.angleDeg * RAD) }));

const CRAFT_LANE_BY_ID = new Map();
for (const l of CRAFT_LANE_DEFS) {
  CRAFT_LANE_BY_ID.set(l.id, l);
  CRAFT_LANE_BY_ID.set(l.label.toLowerCase().replace(/[^a-z]+/g, '_'), l);
}
for (const [alias, idx] of [['oven', 5], ['roasted', 5], ['quick_skillet', 1], ['charred_grilled', 2], ['crisp_fried', 3], ['brothy_noodle', 4], ['fresh_raw', 0], ['baked_roasted', 5], ['slow_simmer', 6]]) {
  CRAFT_LANE_BY_ID.set(alias, CRAFT_LANE_DEFS[idx]);
}

const FLAVOR_DELTA_SPEC = [
  { idx: 1, key: 'fiery', label: 'Spicy' }, { idx: 0, key: 'rich', label: 'Rich' },
  { idx: 3, key: 'savory', label: 'Savory' }, { idx: 5, key: 'sweet', label: 'Sweet' },
  { idx: 2, key: 'bright', label: 'Tangy' }, { idx: 4, key: 'aromatic', label: 'Aromatic' },
];

function titleWordsSet(nameLow) {
  const out = new Set();
  for (const w of nameLow.replace(/[^a-z\s]/g, ' ').split(/\s+/)) if (w.length >= 3 && !TITLE_STOP.has(w)) out.add(w);
  return out;
}

// =========================================================================
// Main Engine Factory
// =========================================================================

export async function loadFlavorEngine(baseUrl = '/model', options = {}) {
  const onProgress = typeof options === 'function' ? options : options?.onProgress;
  const { wAB, dAB, atlas, bundleBytes } = await loadBinaryAndJson(baseUrl, onProgress);
  const W = parseWeightsBin(wAB);
  const D = parseDishesBin(dAB, Array.isArray(atlas.contextDims) && atlas.contextDims.length ? atlas.contextDims.length : 20);

  const { kitchens, ingredients, techniques, formats, bases } = atlas;
  const nKitchens = kitchens.length;
  const continents = Array.isArray(atlas.continents) ? atlas.continents : [];
  const countries = Array.isArray(atlas.countries) ? atlas.countries : [];
  const macroRegions = atlas.macroRegions || [...new Set(kitchens.map((k) => k.macroRegion).filter(Boolean))];
  const courses = atlas.courses || ['Savory Main', 'Bowl & Soup', 'Fresh & Small Plate', 'Sweet & Bakery'];
  const featuredIds = atlas.featuredIds || [];
  const rawDishes = atlas.dishes, nDishes = rawDishes.length;
  const nIng = W.nIng || ingredients.length, dSoul = W.dSoul, embDim = W.embDim || 32;
  const { zSoul, flavors, dishContext, ctxDim, dishLineage, dCore, zCore, craftProbs, cookCal, inv } = D;
  const lineageNames = Array.isArray(atlas.lineages) ? atlas.lineages : [];
  const hasV10ML = Boolean(dishContext || dishLineage);

  const archetypeMeta = atlas.archetypes?.length ? atlas.archetypes : CANONICAL_ARCHETYPES.map((id) => ({ id, label: id.replace(/_/g, ' ') }));
  const archetypeIds = archetypeMeta.map((a) => (typeof a === 'string' ? a : a.id));
  const nArch = archetypeIds.length;
  const archIdToIdx = new Map(archetypeIds.map((id, i) => [id, i]));
  const ARCH_AFF_LUT = new Float32Array(nArch * nArch);
  for (let i = 0; i < nArch; i++) {
    ARCH_AFF_LUT[i * nArch + i] = 1.0;
    const row = ARCHETYPE_BRIDGES[archetypeIds[i]];
    if (row) for (const [k, v] of Object.entries(row)) { const j = archIdToIdx.get(k); if (j !== undefined) ARCH_AFF_LUT[i * nArch + j] = v; }
  }

  // Hierarchy lookup maps
  const kitchenById = new Map(), countryById = new Map(), countryIdxById = new Map(), kitchensByCountryId = new Map();
  const macroIdxMap = new Map(macroRegions.map((m, i) => [m, i]));
  countries.forEach((c, i) => { countryById.set(c.id, c); countryIdxById.set(c.id, i); });

  const kitchenCountryIdx = new Int16Array(nKitchens), kitchenMacroIdx = new Int8Array(nKitchens);
  const kitchenClimate = new Array(nKitchens), kitchenSearchFold = new Array(nKitchens);
  for (let i = 0; i < nKitchens; i++) {
    const k = kitchens[i], cid = k.countryId || '';
    kitchenById.set(k.id, k);
    kitchenCountryIdx[i] = countryIdxById.has(cid) ? countryIdxById.get(cid) : -1;
    kitchenMacroIdx[i] = macroIdxMap.has(k.macroRegion) ? macroIdxMap.get(k.macroRegion) : -1;
    const rc = k.climate || countryById.get(cid)?.climate || 'temperate';
    kitchenClimate[i] = (rc === 'tropical' || rc === 'arid' || rc === 'cold' || rc === 'temperate') ? rc : 'temperate';
    kitchenSearchFold[i] = foldAscii(`${k.name} ${k.shortName || ''} ${k.countryName || k.country || ''} ${k.continent || k.macroRegion || ''} ${k.iso2 || ''} ${k.code || ''}`).replace(/[^a-z0-9]+/g, ' ').trim();
    if (cid) { (kitchensByCountryId.get(cid) || kitchensByCountryId.set(cid, []).get(cid)).push(k); }
  }

  // Ingredient metadata
  const ingNameToId = new Map(), ingIsNeutral = new Uint8Array(nIng), ingRoles = new Uint8Array(nIng);
  const hasAtlasRoles = Array.isArray(atlas.ingRoles) && atlas.ingRoles.length >= nIng;
  for (let i = 0; i < nIng; i++) {
    const nm = (ingredients[i] || '').toLowerCase();
    ingNameToId.set(nm, i);
    const isNeut = nm.length <= 2 || NEUTRAL_SWAP_SET.has(nm) || NOISE_ING_RE.test(nm);
    ingRoles[i] = hasAtlasRoles ? (atlas.ingRoles[i] & 7) : (isNeut ? 0 : 7);
    ingIsNeutral[i] = (isNeut || ingRoles[i] === 0) ? 1 : 0;
  }
  const leafStapleSets = kitchens.map((k) => {
    const ids = (k.staples || []).map((s) => ingNameToId.get(String(s).toLowerCase())).filter((id) => id !== undefined);
    return ids.length ? Uint16Array.from(ids) : null;
  });

  // --- Structure-of-Arrays (SoA) per-dish typed arrays (zero regex boot!) ---
  const dishKit = new Int16Array(nDishes), dishCountry = new Int16Array(nDishes), dishMacro = new Int8Array(nDishes);
  const dishFmt = new Uint8Array(nDishes), dishBase = new Uint8Array(nDishes), dishCook = new Uint16Array(nDishes);
  const dishLogCook = new Float32Array(nDishes), dishVeg = new Uint8Array(nDishes), dishCourse = new Uint8Array(nDishes);
  const dishCraft = new Uint8Array(nDishes), dishArch = new Uint8Array(nDishes), dishIsSweet = new Uint8Array(nDishes);
  const dishIsCondiment = new Uint8Array(nDishes), dishSpiceLvl = new Uint8Array(nDishes), dishPrepMask = new Uint8Array(nDishes);
  const dishTitleAdj = new Float32Array(nDishes), dishRegSpec = new Float32Array(nDishes), techMask = new Uint32Array(nDishes);
  const dishNameLow = new Array(nDishes), dishNameFold = new Array(nDishes), featuredFlags = new Uint8Array(nDishes);
  for (const fid of featuredIds) if (fid >= 0 && fid < nDishes) featuredFlags[fid] = 1;

  // Zero-copy views straight from V11 dishes.bin when present
  const dishCategory = inv ? inv.cat : new Uint8Array(nDishes);
  const dishSubFmt = inv ? inv.subfmt : new Uint8Array(nDishes);
  const dishTitleMeatMask = inv ? inv.meatTitle : new Uint32Array(nDishes);
  const dishMeatMask = inv ? inv.meatAll : new Uint32Array(nDishes);
  const dishTitleHeroLo = inv ? inv.heroTitleLo : new Uint32Array(nDishes);
  const dishTitleHeroHi = inv ? inv.heroTitleHi : new Uint32Array(nDishes);
  const dishHeroLo = inv ? inv.heroAllLo : new Uint32Array(nDishes);
  const dishHeroHi = inv ? inv.heroAllHi : new Uint32Array(nDishes);
  const dishTitleProteinMask = inv ? inv.protTitle : new Uint16Array(nDishes);
  const dishProteinMask = inv ? inv.protAll : new Uint16Array(nDishes);
  const dishCarrierMask = inv ? inv.carrier : new Uint16Array(nDishes);
  const dishDessertMask = inv ? inv.dessert : new Uint16Array(nDishes);
  const dishSpiceMask = inv ? inv.spiceMask : new Uint16Array(nDishes);
  const dishTitleVegMask = inv ? inv.vegTitle : new Uint16Array(nDishes);
  const dishVegMask = inv ? inv.vegAll : new Uint16Array(nDishes);

  const leafCounts = new Int32Array(nKitchens), countryCounts = new Int32Array(Math.max(1, countries.length));
  const courseCounts = new Int32Array(4), craftCourseCounts = new Int32Array(28);
  let totalIngEntries = 0;

  for (let i = 0; i < nDishes; i++) {
    const rec = rawDishes[i], kIdx = rec[1], fmt = rec[2], base = rec[3];
    const mins = (cookCal && cookCal[i] > 0) ? cookCal[i] : (rec[4] || 30);
    const cIdx = kitchenCountryIdx[kIdx];
    const rawCourse = (rec.length > 9 && rec[9] != null) ? rec[9] : ((fmt === 15 || base === 7) ? 3 : 0);
    const fl = inv ? inv.dishFlags[i] : 0;
    const isSweet = inv ? (fl & 1) : ((rawCourse === 3 || fmt === 15 || base === 7) ? 1 : 0);
    const effCourse = isSweet ? 3 : Math.min(2, rawCourse);
    const cLane = (rec.length > 10 && rec[10] != null && rec[10] >= 0 && rec[10] < 7) ? rec[10] : 6;
    let tMask = 0;
    for (const t of rec[8]) tMask |= (1 << t);

    dishNameLow[i] = rec[0].toLowerCase();
    dishNameFold[i] = foldAscii(rec[0]);
    dishKit[i] = kIdx; dishCountry[i] = cIdx; dishMacro[i] = kitchenMacroIdx[kIdx];
    dishFmt[i] = fmt; dishBase[i] = base; dishCook[i] = mins; dishLogCook[i] = Math.log1p(mins);
    dishVeg[i] = rec[5] === 1 ? 1 : 0; dishCourse[i] = effCourse; dishCraft[i] = cLane;
    dishIsSweet[i] = isSweet;
    dishIsCondiment[i] = inv ? ((fl >> 1) & 1) : (fmt === 12 ? 1 : 0);
    dishSpiceLvl[i] = inv ? ((fl >> 2) & 3) : (flavors[i * 6 + 1] >= 0.55 ? 3 : flavors[i * 6 + 1] >= 0.35 ? 2 : 1);
    dishPrepMask[i] = inv ? ((fl >> 4) & 7) : 0;
    if (inv && (fl & 128)) featuredFlags[i] = 1;
    dishTitleAdj[i] = inv ? (inv.quality[i] * 0.01) : (featuredFlags[i] ? 0.16 : 0.0);
    techMask[i] = tMask;
    dishArch[i] = Math.min(nArch - 1, D.archetype[i]);

    leafCounts[kIdx]++;
    if (cIdx >= 0) countryCounts[cIdx]++;
    courseCounts[effCourse]++;
    craftCourseCounts[cLane * 4 + effCourse]++;
    totalIngEntries += rec[7].length;
  }

  // CSR ingredients, 64-bit bloom masks, regional specificity, & inverted search index
  const ingOff = new Int32Array(nDishes + 1), ingData = new Uint16Array(totalIngEntries);
  const dishIngBitLo = new Uint32Array(nDishes), dishIngBitHi = new Uint32Array(nDishes);
  const { ksQ, ksRowScales, idf } = W;
  const dishSearchClean = new Array(nDishes), dishSearchWords = new Array(nDishes);
  const dishSearchPop = new Float32Array(nDishes);
  let curIngPos = 0;
  for (let i = 0; i < nDishes; i++) {
    ingOff[i] = curIngPos;
    const ings = rawDishes[i][7], kIdx = dishKit[i], ksBase = kIdx * nIng, ksScale = ksRowScales[kIdx], staples = leafStapleSets[kIdx];
    let bLo = 0, bHi = 0, top1 = -10, top2 = -10, top3 = -10, stapleHits = 0;
    for (let j = 0; j < ings.length; j++) {
      const iid = ings[j], bit = iid & 63;
      ingData[curIngPos++] = iid;
      if (bit < 32) bLo |= (1 << bit); else bHi |= (1 << (bit - 32));
      if (!ingIsNeutral[iid]) {
        const lift = ksQ[ksBase + iid] * ksScale;
        if (lift > top1) { top3 = top2; top2 = top1; top1 = lift; }
        else if (lift > top2) { top3 = top2; top2 = lift; }
        else if (lift > top3) top3 = lift;
      }
      if (staples) for (let s = 0; s < staples.length; s++) if (staples[s] === iid) { stapleHits++; break; }
    }
    dishIngBitLo[i] = bLo >>> 0;
    dishIngBitHi[i] = bHi >>> 0;
    const topSum = (top1 > -9 ? top1 : 0) + (top2 > -9 ? top2 : 0) + (top3 > -9 ? top3 : 0);
    const topCnt = (top1 > -9 ? 1 : 0) + (top2 > -9 ? 1 : 0) + (top3 > -9 ? 1 : 0);
    const empSpec = Math.min(1.0, (topCnt > 0 ? sigmoid((topSum / topCnt) * 1.15) : 0.5) + Math.min(0.16, stapleHits * 0.08));
    dishRegSpec[i] = Math.min(1.0, 0.55 * (D.regSpec[i] * INV255) + 0.45 * empSpec);

    const clean = dishNameFold[i].replace(/[^a-z0-9]+/g, ' ').trim();
    const words = clean ? clean.split(' ') : [];
    dishSearchClean[i] = clean;
    dishSearchWords[i] = words;
    dishSearchPop[i] = (featuredFlags[i] ? 12 : 0) + (i < 550 ? 3 : 0) - Math.min(8, words.length);
  }
  ingOff[nDishes] = curIngPos;

  // Inverted indices
  const mkBuckets = (counts) => Array.from(counts, (n) => new Int32Array(n));
  const leafDishes = mkBuckets(leafCounts), countryDishes = mkBuckets(countryCounts.subarray(0, countries.length));
  const courseDishes = mkBuckets(courseCounts), craftCourseDishes = mkBuckets(craftCourseCounts);
  const lp = new Int32Array(nKitchens), cp = new Int32Array(Math.max(1, countries.length)), cop = new Int32Array(4), ccp = new Int32Array(28);
  for (let i = 0; i < nDishes; i++) {
    leafDishes[dishKit[i]][lp[dishKit[i]]++] = i;
    if (dishCountry[i] >= 0) countryDishes[dishCountry[i]][cp[dishCountry[i]]++] = i;
    courseDishes[dishCourse[i]][cop[dishCourse[i]]++] = i;
    const cc = dishCraft[i] * 4 + dishCourse[i];
    craftCourseDishes[cc][ccp[cc]++] = i;
  }
  const craftCourseMins = craftCourseDishes.map((arr) => {
    if (arr.length > 1) arr.sort((a, b) => dishCook[a] - dishCook[b]);
    const mins = new Uint16Array(arr.length);
    for (let j = 0; j < arr.length; j++) mins[j] = dishCook[arr[j]];
    return mins;
  });

  // --- Reusable zero-GC caches & scratch buffers ---
  const decSoulCache = new Map(), decHiddenCache = new Map(), originCache = new Map(), routeCache = new Map();
  const dishCache = new Array(nDishes), ingStamp = new Uint32Array(nIng);
  let curStamp = 1;
  const _searchDp = new Uint8Array(1024);
  const _craftSeen = new Uint32Array(nDishes);
  let _craftEpoch = 0;
  const TOP_CAP = 64, scratchTopIds = new Int32Array(TOP_CAP), scratchTopVals = new Float32Array(TOP_CAP);
  const SWAP_CAP = 64, swapIds = new Int32Array(SWAP_CAP), swapScores = new Float32Array(SWAP_CAP);
  const swapRoles = new Uint8Array(SWAP_CAP), swapUsed = new Uint8Array(SWAP_CAP);
  const keptIds = new Int32Array(SWAP_CAP), keptScores = new Float32Array(SWAP_CAP);

  function stampDishIngs(dishId) {
    if (++curStamp === 0) { ingStamp.fill(0); curStamp = 1; }
    for (let p = ingOff[dishId], e = ingOff[dishId + 1]; p < e; p++) ingStamp[ingData[p]] = curStamp;
    return curStamp;
  }

  function pushTopK(id, score, topN, st) {
    if (score <= st.minVal) return;
    scratchTopIds[st.minSlot] = id;
    scratchTopVals[st.minSlot] = score;
    st.found++;
    let mv = scratchTopVals[0], ms = 0;
    for (let k = 1; k < topN; k++) if (scratchTopVals[k] < mv) { mv = scratchTopVals[k]; ms = k; }
    st.minVal = mv; st.minSlot = ms;
  }

  function collectTopK(topN) {
    const out = [];
    for (let k = 0; k < topN; k++) if (scratchTopVals[k] > -1e8) out.push({ did: scratchTopIds[k], score: scratchTopVals[k] });
    return out.sort((a, b) => b.score - a.score);
  }

  // --- Split-dec1 Lazy Sparse Conditional Decoder & Unrolled Dot Products ---

  function getDec1Soul(originId) {
    let base = decSoulCache.get(originId);
    if (base) return base;
    const { outDim, inDim, w, scales, bias } = W.dec1, zOff = originId * dSoul, lim4 = dSoul & ~3;
    base = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      const r = o * inDim; let acc = 0.0, i = 0;
      for (; i < lim4; i += 4) acc += w[r + i] * zSoul[zOff + i] + w[r + i + 1] * zSoul[zOff + i + 1] + w[r + i + 2] * zSoul[zOff + i + 2] + w[r + i + 3] * zSoul[zOff + i + 3];
      for (; i < dSoul; i++) acc += w[r + i] * zSoul[zOff + i];
      base[o] = acc * scales[o] + bias[o];
    }
    lruSet(decSoulCache, originId, base, 12);
    return base;
  }

  function getDecoderState(originId, targetKitIdx) {
    let byKit = decHiddenCache.get(originId);
    if (!byKit) { byKit = new Map(); lruSet(decHiddenCache, originId, byKit, 12); }
    let st = byKit.get(targetKitIdx);
    if (!st) {
      const base = getDec1Soul(originId), { outDim, inDim, w, scales } = W.dec1, kEmb = W.kitchenEmb, kOff = targetKitIdx * embDim, lim4 = embDim & ~3;
      const h = new Float32Array(outDim);
      for (let o = 0; o < outDim; o++) {
        const r = o * inDim + dSoul; let acc = 0.0, i = 0;
        for (; i < lim4; i += 4) acc += w[r + i] * kEmb[kOff + i] + w[r + i + 1] * kEmb[kOff + i + 1] + w[r + i + 2] * kEmb[kOff + i + 2] + w[r + i + 3] * kEmb[kOff + i + 3];
        for (; i < embDim; i++) acc += w[r + i] * kEmb[kOff + i];
        h[o] = gelu(base[o] + acc * scales[o]);
      }
      st = { h, probs: new Float32Array(nIng).fill(-1.0) };
      byKit.set(targetKitIdx, st);
    }
    return st;
  }

  const getDecProb = (decState, iid) => (decState.probs[iid] >= 0 ? decState.probs[iid] : (decState.probs[iid] = linearSingleRowSigmoidInt8(W.dec2, decState.h, iid)));
  function computeDecOverlap(decState, dishId) {
    const s = ingOff[dishId], e = ingOff[dishId + 1];
    if (e <= s) return 0;
    let sum = 0;
    for (let p = s; p < e; p++) sum += getDecProb(decState, ingData[p]);
    return sum / (e - s);
  }

  function dotRows8(mat, dim, idA, idB) {
    const a = idA * dim, b = idB * dim, lim8 = dim & ~7;
    let dot = 0.0, j = 0;
    for (; j < lim8; j += 8) {
      dot += mat[a + j] * mat[b + j] + mat[a + j + 1] * mat[b + j + 1] + mat[a + j + 2] * mat[b + j + 2] + mat[a + j + 3] * mat[b + j + 3]
        + mat[a + j + 4] * mat[b + j + 4] + mat[a + j + 5] * mat[b + j + 5] + mat[a + j + 6] * mat[b + j + 6] + mat[a + j + 7] * mat[b + j + 7];
    }
    for (; j < dim; j++) dot += mat[a + j] * mat[b + j];
    return dot;
  }

  function batchDot8(mat, dim, originId) {
    const out = new Float32Array(nDishes);
    for (let i = 0; i < nDishes; i++) out[i] = dotRows8(mat, dim, originId, i);
    return out;
  }

  const kitSpecScore = (kIdx, iid) => ksQ[kIdx * nIng + iid] * ksRowScales[kIdx];
  const dishCraftPoint = (id) => { const l = CRAFT_LANE_DEFS[dishCraft[id]] || CRAFT_LANE_DEFS[6]; return { craftId: l.id, craftLabel: l.label, cookMinutes: dishCook[id] }; };

  // --- Climate-Safe Context Pills & Dish Hydration ---

  function getDishContextTags(dishId) {
    if (!dishContext || ctxDim < 12 || dishId == null || dishId < 0 || dishId >= nDishes) return [];
    const o = dishId * ctxDim, climate = kitchenClimate[dishKit[dishId]] || 'temperate';
    const c = (idx) => dishContext[o + idx];
    const cands = [];
    let hasChillSum = false, hasFeastHol = false, hasStreet = false;

    if (c(0) >= 0.72) cands.push(['National Dish', c(0) + 0.22]);
    if (c(1) >= 0.62) { hasFeastHol = climate === 'arid'; cands.push([hasFeastHol ? 'Feast & Holiday' : 'Holiday Favorite', c(1) + 0.08]); }
    if (c(2) >= 0.62) { hasStreet = true; cands.push(['Street Classic', c(2) + 0.04]); }
    if (c(4) >= 0.65) cands.push(['Breakfast Staple', c(4) + 0.05]);

    const warmForm = dishIsSweet[dishId] === 0 && !(dishPrepMask[dishId] & PREP_CHILLED)
      && (dishFmt[dishId] === 0 || dishFmt[dishId] === 1 || dishFmt[dishId] === 10 || dishCraft[dishId] === 4 || dishCraft[dishId] === 6);
    const coolOk = !warmForm ? (c(7) >= 0.62 && c(7) >= c(6) + 0.04) : (c(7) >= 0.80 && c(6) < 0.45);
    const chillOk = !warmForm ? (c(9) >= 0.68 && c(9) >= c(6) + 0.04) : (c(9) >= 0.80 && c(6) < 0.45);

    if (coolOk) {
      if (climate === 'tropical') cands.push(['Tropical Refreshing', c(7) + 0.06]);
      else if (climate === 'arid') cands.push(['Hot-Day Cooling', c(7) + 0.06]);
      else if (c(9) >= 0.62 && chillOk) { hasChillSum = true; cands.push(['Chilled Summer', Math.max(c(7), c(9)) + 0.06]); }
      else cands.push(['Summer Favorite', c(7) + 0.05]);
    } else if (c(6) >= 0.62 && (!chillOk || c(6) >= c(9))) {
      cands.push([climate === 'tropical' ? 'Rainy-Day Comfort' : climate === 'arid' ? 'Cool-Evening Comfort' : 'Winter Comfort', c(6) + 0.03]);
    }
    if (c(8) >= 0.62 && (climate === 'temperate' || climate === 'cold')) cands.push(['Autumn / Harvest', c(8)]);
    if (chillOk && !hasChillSum) cands.push(['Served Chilled', c(9) + 0.03]);
    if (c(10) >= 0.65 && !hasFeastHol) cands.push(['Communal Feast', c(10)]);

    if (ctxDim >= 20) {
      for (const [idx, thr, lbl, b, ok] of [[14, 0.72, 'Royal Banquet', 0.03, true], [12, 0.72, 'Restorative Classic', 0.02, true],
        [17, 0.72, 'Dipping Ritual', 0.02, true], [18, 0.74, 'Fermented Depth', 0, true], [13, 0.74, 'Handheld Classic', 0, !hasStreet],
        [15, 0.74, 'Peasant Soul', -0.02, c(14) < 0.50]]) {
        if (ok && c(idx) >= thr) cands.push([lbl, c(idx) + b]);
      }
    }
    cands.sort((a, b) => b[1] - a[1]);
    const out = [];
    for (const [lbl] of cands) { if (!out.includes(lbl)) out.push(lbl); if (out.length === 3) break; }
    return out;
  }

  function getDish(id) {
    if (id == null || id < 0 || id >= nDishes) return null;
    if (dishCache[id]) return dishCache[id];
    const rec = rawDishes[id], k = kitchens[dishKit[id]], fOff = id * 6;
    const lane = CRAFT_LANE_DEFS[dishCraft[id]] || CRAFT_LANE_DEFS[6], archObj = archetypeMeta[dishArch[id]];
    const r2 = (x) => Math.round(x * 100) / 100;
    return (dishCache[id] = {
      id, name: rec[0], kitchenId: k.id, kitchenCode: k.code, kitchenName: k.name, shortKitchenName: k.shortName || k.name,
      macroRegion: k.macroRegion || k.continent || '', continent: k.continent || k.macroRegion || '',
      countryId: k.countryId || '', countryName: k.countryName || k.country || '', iso2: k.iso2 || '', flag: k.flag || '',
      city: k.city, country: k.countryName || k.country || '', climate: kitchenClimate[dishKit[id]] || 'temperate',
      contextTags: getDishContextTags(id),
      streetFood: atlas.streetFood?.[id] || null,
      lineage: (dishLineage && dishLineage[id] !== 255 && lineageNames[dishLineage[id]]) ? lineageNames[dishLineage[id]] : '',
      format: formats[dishFmt[id]], base: bases[dishBase[id]], course: courses[dishCourse[id]] || 'Savory Main',
      category: CATEGORY_IDS[dishCategory[id]] || 'grilled_roasted_seared',
      archetype: archObj ? (typeof archObj === 'string' ? archObj : archObj.id) : '',
      craftId: lane.id, craftLabel: lane.label, cookMinutes: dishCook[id], blurb: rec[6],
      ingredients: rec[7].map((idx) => ingredients[idx]), techniques: rec[8].map((idx) => techniques[idx]),
      flavor: { rich: r2(flavors[fOff]), fiery: r2(flavors[fOff + 1]), bright: r2(flavors[fOff + 2]), savory: r2(flavors[fOff + 3]), aromatic: r2(flavors[fOff + 4]), sweet: r2(flavors[fOff + 5]) },
      isVegetarian: dishVeg[id] === 1,
    });
  }

  // --- Shared Culinary Similarity Primitives (Globe, Palate, Craft) ---

  function computeProteinSim(o, d) {
    if (dishIsSweet[o] === 1 && dishIsSweet[d] === 1) return 0.60;
    if (dishIsSweet[o] !== dishIsSweet[d]) return -0.35;
    const oTM = dishTitleMeatMask[o], dTM = dishTitleMeatMask[d];
    if (oTM && dTM) {
      if (oTM & dTM) return 1.00;
      if (familyMask(oTM, MEAT_FAM_MASKS) & dTM) return 0.60;
      return (((oTM & MEAT_LAND_BITS) && (dTM & MEAT_LAND_BITS)) || ((oTM & MEAT_SEA_BITS) && (dTM & MEAT_SEA_BITS))) ? 0.34 : -0.15;
    }
    const oTP = dishTitleProteinMask[o], dTP = dishTitleProteinMask[d], oP = dishProteinMask[o], dP = dishProteinMask[d];
    if (oTP && dTP && (oTP & dTP)) return 1.00;
    if (oTP & (1 << 8)) return (dP & (1 << 8)) ? 0.94 : (oP & dP & ANIMAL_PROT) ? 0.50 : !(dP & ANIMAL_PROT) ? 0.44 : 0.15;
    const oHead = oTP & ANIMAL_PROT, dHead = dTP & ANIMAL_PROT;
    if (oHead) {
      if (dP & oHead) return (dHead && !(dHead & oHead)) ? 0.42 : 0.90;
      if (((oHead & POULTRY) && (dP & POULTRY)) || ((oHead & RED_MEAT) && (dP & RED_MEAT))) return 0.58;
      if ((oHead & SEAFOOD) && (dP & SEAFOOD)) return 0.60;
      return ((oHead & LAND_MEAT) && (dP & LAND_MEAT) && !(oHead & SEAFOOD)) ? 0.28 : -0.15;
    }
    if (oP && dP && (oP & dP)) return (dHead && !(oP & dHead)) ? 0.42 : 0.90;
    if (((oP & POULTRY) && (dP & POULTRY)) || ((oP & RED_MEAT) && (dP & RED_MEAT))) return 0.58;
    if ((oP & SEAFOOD) && (dP & SEAFOOD)) return 0.60;
    if (!(oP & ANIMAL_PROT) && !(dP & ANIMAL_PROT)) return ((oP & MEATLESS) && (dP & MEATLESS)) ? 0.52 : 0.48;
    return ((oP & LAND_MEAT) && (dP & LAND_MEAT)) ? 0.30 : -0.15;
  }

  function computeVegSim(o, d) {
    if (dishTitleVegMask[o] && dishTitleVegMask[d] && (dishTitleVegMask[o] & dishTitleVegMask[d])) return 1.0;
    const oV = dishVegMask[o], dV = dishVegMask[d];
    if (!oV || !dV) return 0.25;
    const sh = oV & dV;
    if (!sh) return 0.0;
    return Math.min(1.0, (popcount32(sh) / Math.max(1, popcount32(oV | dV))) * 1.15 + (((dishTitleVegMask[o] & dV) || (dishTitleVegMask[d] & oV)) ? 0.22 : 0));
  }

  function computeCookSim(o, d) {
    const oT = techMask[o], dT = techMask[d];
    const techSim = (oT && dT) ? ((oT & dT) ? Math.min(1.0, popcount32(oT & dT) / Math.max(1, Math.min(popcount32(oT), popcount32(dT)))) : 0.0) : 0.25;
    return 0.52 * CRAFT_AFF_LUT[dishCraft[o] * 7 + dishCraft[d]] + 0.40 * techSim + 0.08 * Math.max(0.0, 1.0 - Math.abs(dishLogCook[o] - dishLogCook[d]) * 0.55);
  }

  function computeSpiceSim(o, d) {
    const oL = dishSpiceLvl[o], dL = dishSpiceLvl[d], diff = Math.abs(oL - dL);
    const oF = oL === 0 ? Math.min(0.15, flavors[o * 6 + 1]) : flavors[o * 6 + 1];
    const dF = dL === 0 ? Math.min(0.15, flavors[d * 6 + 1]) : flavors[d * 6 + 1];
    if (oL === 0 && dL === 0) return 0.96;
    if ((oL === 0 && dF >= 0.45) || (dL === 0 && oF >= 0.45)) return -0.28;
    if ((oL === 0 && dL >= 2) || (dL === 0 && oL >= 2)) return diff >= 3 ? -0.36 : -0.18;
    if (diff >= 2 && Math.abs(oF - dF) >= 0.42) return -0.24;
    const oM = dishSpiceMask[o], dM = dishSpiceMask[d];
    let combo = 0.35;
    if (oM && dM) {
      const sh = oM & dM;
      combo = Math.max(0.0, Math.min(1.0, (popcount32(sh) / Math.max(1, popcount32(oM | dM))) * 1.15 + (((oM & SPICE_ACTIVE) && (dM & SPICE_ACTIVE)) ? ((sh & SPICE_ACTIVE) ? 0.24 : -0.10) : 0)));
    }
    return 0.58 * combo + 0.42 * (diff === 0 ? 1.0 : diff === 1 ? 0.68 : 0.15);
  }

  function computeSweetnessSim(o, d) {
    const diff = Math.abs(flavors[o * 6 + 5] - flavors[d * 6 + 5]);
    const base = 1.0 - Math.min(1.0, diff * 1.45);
    if (dishIsSweet[o] === 0 && dishIsSweet[d] === 0) {
      if (diff > 0.45) return -0.20;
      const oG = Boolean(dishSpiceMask[o] & 512), dG = Boolean(dishSpiceMask[d] & 512);
      if (oG && dG) return Math.min(1.0, base + 0.18);
      if (oG !== dG && diff > 0.22) return Math.max(-0.10, base - 0.16);
    }
    return base;
  }

  function computeContextSim(o, d, ignoreThermal = false) {
    if (!dishContext || ctxDim < 12) return 0.0;
    const oOff = o * ctxDim, dOff = d * ctxDim, dims = Math.min(20, ctxDim);
    let dot = 0.0, nO = 0.0, nD = 0.0;
    for (let k = 0; k < dims; k++) {
      const w = CTX_WEIGHTS[k], ov = dishContext[oOff + k], dv = dishContext[dOff + k];
      dot += w * ov * dv; nO += w * ov * ov; nD += w * dv * dv;
    }
    let sim = (nO > 1e-6 && nD > 1e-6) ? (dot / Math.sqrt(nO * nD)) : 0.0;
    const o0 = dishContext[oOff], d0 = dishContext[dOff], o1 = dishContext[oOff + 1], d1 = dishContext[dOff + 1];
    const o2 = dishContext[oOff + 2], d2 = dishContext[dOff + 2], o4 = dishContext[oOff + 4], d4 = dishContext[dOff + 4];
    const o6 = dishContext[oOff + 6], d6 = dishContext[dOff + 6], o8 = dishContext[oOff + 8], d8 = dishContext[dOff + 8];
    const o10 = dishContext[oOff + 10], d10 = dishContext[dOff + 10];
    const oCool = dishContext[oOff + 7] > dishContext[oOff + 9] ? dishContext[oOff + 7] : dishContext[oOff + 9];
    const dCool = dishContext[dOff + 7] > dishContext[dOff + 9] ? dishContext[dOff + 7] : dishContext[dOff + 9];
    if (!ignoreThermal) {
      if (oCool >= 0.55 && dCool >= 0.55) sim += 0.24 * oCool * dCool;
      if (o6 >= 0.55 && d6 >= 0.55) sim += 0.18 * o6 * d6;
      if (oCool >= 0.58 && d6 >= 0.55 && dCool < 0.35) sim -= 0.44 * oCool * d6;
      else if (o6 >= 0.58 && dCool >= 0.55 && oCool < 0.35 && d6 < 0.35) sim -= 0.44 * o6 * dCool;
    }
    if (o8 >= 0.55 && d8 >= 0.55) sim += 0.10 * o8 * d8;
    if (o1 >= 0.55) sim += d1 >= 0.50 ? 0.28 * o1 * d1 : -0.10 * o1;
    if (o2 >= 0.55 && d2 >= 0.50) sim += 0.18 * o2 * d2;
    if (o4 >= 0.55) sim += d4 >= 0.50 ? 0.28 * o4 * d4 : -0.10 * o4;
    if (o10 >= 0.55 && d10 >= 0.50) sim += 0.14 * o10 * d10;
    if (ctxDim >= 20) {
      if (dishContext[oOff + 12] >= 0.58 && dishContext[dOff + 12] >= 0.52) sim += 0.16 * dishContext[oOff + 12] * dishContext[dOff + 12];
      if (dishContext[oOff + 13] >= 0.58 && dishContext[dOff + 13] >= 0.52) sim += 0.16 * dishContext[oOff + 13] * dishContext[dOff + 13];
      if (dishContext[oOff + 17] >= 0.58 && dishContext[dOff + 17] >= 0.52) sim += 0.22 * dishContext[oOff + 17] * dishContext[dOff + 17];
      if (dishContext[oOff + 18] >= 0.58 && dishContext[dOff + 18] >= 0.52) sim += 0.15 * dishContext[oOff + 18] * dishContext[dOff + 18];
      if (dishContext[oOff + 19] >= 0.58 && dishContext[dOff + 19] >= 0.52) sim += 0.14 * dishContext[oOff + 19] * dishContext[dOff + 19];
      const o14 = dishContext[oOff + 14], d14 = dishContext[dOff + 14], o15 = dishContext[oOff + 15], d15 = dishContext[dOff + 15];
      if (o14 >= 0.58) sim += d14 >= 0.52 ? 0.20 * o14 * d14 : (d15 >= 0.65 && d14 < 0.30 ? -0.12 * o14 * d15 : 0);
      if (o15 >= 0.58) sim += d15 >= 0.52 ? 0.16 * o15 * d15 : (d14 >= 0.65 && d15 < 0.30 ? -0.10 * o15 * d14 : 0);
    }
    sim += 0.30 * d0 + 0.14 * dishContext[dOff + 11] + (o0 >= 0.65 && d0 >= 0.65 ? 0.22 * o0 * d0 : 0);
    return sim < -0.95 ? -0.95 : (sim > 1.55 ? 1.55 : sim);
  }

  function computeHeroProtAnchor(o, d) {
    if (dishIsSweet[o] === 1 && dishIsSweet[d] === 1) {
      const oL = dishTitleHeroLo[o], oH = dishTitleHeroHi[o] & HERO_SWEET_HI;
      if (oL || oH) {
        if ((oL & dishTitleHeroLo[d]) || (oH & dishTitleHeroHi[d])) return 0.95;
        if ((oL & dishHeroLo[d]) || (oH & dishHeroHi[d])) return 0.72;
        return (oL && (dishHeroLo[d] & familyMask(oL, HERO_FAM_MASKS))) ? 0.28 : -0.22;
      }
      return ((dishHeroLo[o] & dishHeroLo[d]) || ((dishHeroHi[o] & dishHeroHi[d]) & HERO_SWEET_HI)) ? 0.55 : 0.10;
    }
    const oTM = dishTitleMeatMask[o];
    if (oTM) {
      if (oTM & dishTitleMeatMask[d]) return 1.00;
      if (oTM & dishMeatMask[d]) return 0.78;
      return (familyMask(oTM, MEAT_FAM_MASKS) & dishMeatMask[d]) ? 0.22 : -0.30;
    }
    let a = computeProteinSim(o, d) * 0.72;
    const savH = dishTitleHeroHi[o] & HERO_SAVORY_HI;
    if (savH) a = Math.max(a, (savH & dishTitleHeroHi[d]) ? 0.90 : (savH & dishHeroHi[d]) ? 0.65 : a);
    return a;
  }

  // Explanations use the ingredients, methods and context actually shown on both
  // dishes. Inferred categories and lineages can be useful for retrieval without
  // being evidence that the dishes share a specific ingredient or preparation.
  function getSharedContextNote(oId, dId) {
    const destTags = getDish(dId).contextTags;
    for (const tag of getDish(oId).contextTags) if (destTags.includes(tag)) return tag;
    return '';
  }

  // A noodle soup and a fish soup have different category IDs. Compare the
  // served bowls, not just technique or incidental fish sauce in a stock.
  const SEA_BROTH = 1, PASTA_BROTH = 2;
  function brothFeatures(id) {
    if (dishFmt[id] !== 1 || dishCourse[id] !== 1) return 0;
    const seafood = dishBase[id] === 3 && (dishMeatMask[id] & MEAT_SEA_BITS);
    return (seafood ? SEA_BROTH : 0) | (dishCarrierMask[id] & PASTA_BROTH);
  }

  function buildWhatTravels(o, d, kept) {
    const notes = [];
    const broth = brothFeatures(o) & brothFeatures(d);
    if (broth & SEA_BROTH) notes.push('Both have a seafood broth');
    if (broth & PASTA_BROTH) notes.push('Both serve noodles or pasta in broth');
    if (kept.length) notes.push(`Both use ${kept.slice(0, 2).join(' and ')}`);
    const commonTech = techMask[o] & techMask[d];
    if (commonTech) notes.push(`Shared technique: ${techniques[firstBitIdx(commonTech)]}`);
    if (dishVeg[o] && dishVeg[d]) notes.push('Both vegetarian');
    if (notes.length < 3) {
      let best = 0.55, label = '';
      for (const { idx, label: axis } of FLAVOR_DELTA_SPEC) {
        const strength = Math.min(flavors[o * 6 + idx], flavors[d * 6 + idx]);
        if (strength > best) { best = strength; label = axis; }
      }
      if (label) notes.push(`Shared flavor: ${label.toLowerCase()}`);
    }
    return notes;
  }

  function buildPalateSummary(origId, priId, cueText, addedProps) {
    const o = getDish(origId), p = getDish(priId);
    const boost = addedProps[0]?.replace(/^\+\d+%\s*/, '').toLowerCase() || cueText;
    return `From ${o.name} toward ${boost}: ${p.name} (${p.countryName || p.kitchenName})`;
  }

  function buildCraftSummary(origId, priId) {
    const o = getDish(origId), p = getDish(priId);
    return `From ${o.name} (${formatDuration(o.cookMinutes)}) to ${p.name} (${p.countryName || p.kitchenName}): ${p.craftLabel}, ${formatDuration(p.cookMinutes)}`;
  }

  // IDF discounts pantry staples. Give a shared protein, vegetable or starch
  // more weight than an aromatic or cooking fat; neutral ingredients don't vote.
  function ingredientEvidence(iid) {
    const role = ingRoles[iid];
    return idf[iid] * (role === 1 || role === 7 ? 0.18 : role === 6 ? 0.10 : 0.06);
  }

  function sharedIngredientWeight(originStamp, did) {
    let weight = 0;
    for (let p = ingOff[did], e = ingOff[did + 1]; p < e; p++) {
      const iid = ingData[p];
      if (!ingIsNeutral[iid] && ingStamp[iid] === originStamp) weight += ingredientEvidence(iid);
    }
    return weight;
  }

  function pickRoleDiverseTop3(nCands, prefMask, leadProtein) {
    const out = []; let used = 0;
    swapUsed.fill(0, 0, nCands);
    for (let k = 0; k < 3 && k < nCands; k++) {
      let best = -1, bestEff = -1e9, bestPriority = 0;
      for (let i = 0; i < nCands; i++) {
        if (swapUsed[i]) continue;
        const rBit = 1 << swapRoles[i];
        const eff = swapScores[i] + ((used & rBit) ? -0.28 : (prefMask & rBit) ? 0.22 : 0);
        // When seafood is the reason for the match, show the protein
        // change before pantry items typical of the destination country.
        const priority = leadProtein && k === 0 && swapRoles[i] === 1 ? 1 : 0;
        if (priority > bestPriority || (priority === bestPriority && eff > bestEff)) {
          bestPriority = priority;
          bestEff = eff;
          best = i;
        }
      }
      if (best < 0) break;
      swapUsed[best] = 1; used |= (1 << swapRoles[best]); out.push(ingredients[swapIds[best]]);
    }
    return { out, used };
  }

  function buildCustomsSwap(origId, destId, decState) {
    const oKit = dishKit[origId], dKit = dishKit[destId], sameKit = oKit === dKit;
    const dSt = stampDishIngs(destId);
    let nKept = 0, nLeave = 0, nArrive = 0, sharedWeight = 0;
    for (let p = ingOff[origId], e = ingOff[origId + 1]; p < e; p++) {
      const iid = ingData[p];
      if (ingIsNeutral[iid]) continue;
      if (ingStamp[iid] === dSt && nKept < SWAP_CAP) {
        const weight = ingredientEvidence(iid);
        sharedWeight += weight;
        keptIds[nKept] = iid; keptScores[nKept++] = weight;
      }
      else if (ingStamp[iid] !== dSt && nLeave < SWAP_CAP) {
        const r = ingRoles[iid];
        swapIds[nLeave] = iid; swapRoles[nLeave] = r;
        swapScores[nLeave++] = 0.52 * (sameKit ? 0 : kitSpecScore(oKit, iid) - 0.55 * kitSpecScore(dKit, iid)) + 0.48 * Math.min(2.2, idf[iid] * 0.42) + ROLE_SWAP_BONUS[r];
      }
    }
    const leadProtein = brothFeatures(origId) & brothFeatures(destId) & SEA_BROTH;
    const { out: leaving, used: leaveMask } = pickRoleDiverseTop3(nLeave, 0, leadProtein);
    const oSt = stampDishIngs(origId);
    for (let p = ingOff[destId], e = ingOff[destId + 1]; p < e; p++) {
      const iid = ingData[p];
      if (ingStamp[iid] !== oSt && !ingIsNeutral[iid] && nArrive < SWAP_CAP) {
        const r = ingRoles[iid];
        swapIds[nArrive] = iid; swapRoles[nArrive] = r;
        swapScores[nArrive++] = 0.50 * (sameKit ? 0 : kitSpecScore(dKit, iid) - 0.55 * kitSpecScore(oKit, iid)) + 0.45 * Math.min(2.2, idf[iid] * 0.42) + ROLE_SWAP_BONUS[r] + (decState ? 0.35 * getDecProb(decState, iid) : 0);
      }
    }
    const { out: arriving } = pickRoleDiverseTop3(nArrive, leaveMask, leadProtein);
    const kept = [];
    for (let k = 0; k < 4 && k < nKept; k++) {
      let bi = -1, bs = -1e9;
      for (let i = 0; i < nKept; i++) if (keptScores[i] > bs) { bs = keptScores[i]; bi = i; }
      if (bi < 0) break;
      kept.push(ingredients[keptIds[bi]]); keptScores[bi] = -1e9;
    }
    if (!kept.length) for (let p = ingOff[destId], e = ingOff[destId + 1]; p < e && kept.length < 3; p++) if (ingStamp[ingData[p]] === oSt) kept.push(ingredients[ingData[p]]);
    return { leaving, arriving, kept, sharedWeight };
  }

  function computeFlavorDeltas(oId, tId) {
    const oOff = oId * 6, tOff = tId * 6, deltas = new Array(6), pos = [], neg = [];
    for (let k = 0; k < 6; k++) {
      const sp = FLAVOR_DELTA_SPEC[k], fromPct = Math.round(flavors[oOff + sp.idx] * 100), toPct = Math.round(flavors[tOff + sp.idx] * 100), deltaPct = toPct - fromPct;
      deltas[k] = { key: sp.key, label: sp.label, fromPct, toPct, deltaPct };
      if (deltaPct >= 6) pos.push(deltas[k]); else if (deltaPct <= -6) neg.push(deltas[k]);
    }
    pos.sort((a, b) => b.deltaPct - a.deltaPct); neg.sort((a, b) => a.deltaPct - b.deltaPct);
    return { flavorDeltas: deltas, addedProperties: pos.slice(0, 3).map((d) => `+${d.deltaPct}% ${d.label}`), reducedProperties: neg.slice(0, 2).map((d) => `−${Math.abs(d.deltaPct)}% ${d.label}`) };
  }

  // --- Unified Globe Pre-Scorer ---

  // V11 subformats: pizza, pide, tlayuda, etc. share a category and
  // sometimes even a lineage with plain rolls. Egg in the dough isn't a
  // topping; a savory pancake or a flatbread with a filling is a better fit.
  const TOPPED_FLATBREAD = 11, SAVORY_PANCAKE = 9, BREAD = 30;
  const FLATBREAD_CARRIER = 1 << 4, EGG = 1 << 7, FRESH_HERBS = 1 << 3;
  function savoryFlatbread(id) {
    const sub = dishSubFmt[id];
    if (sub === TOPPED_FLATBREAD || sub === SAVORY_PANCAKE) return true;
    if (!(dishCarrierMask[id] & FLATBREAD_CARRIER) && (dishCategory[id] !== 6 || sub === BREAD)) return false;
    // Herb-topped breads and scallion pancakes can have no protein or
    // vegetable hero in the model, despite their savory filling.
    return Boolean((dishProteinMask[id] & ~EGG) || (dishHeroHi[id] & HERO_SAVORY_HI) || (dishSpiceMask[id] & FRESH_HERBS));
  }

  function computeGlobePreScore(originId, did, dot, flavSim, fmtRow, archRow, courseRow, origCond, sharedWeight) {
    const archAff = ARCH_AFF_LUT[archRow + dishArch[did]], fAff = FORMAT_AFF_LUT[fmtRow | dishFmt[did]];
    const oCat = dishCategory[originId], dCat = dishCategory[did], catAff = CATEGORY_AFF_LUT[oCat * 15 + dCat];
    const shC = dishCarrierMask[originId] & dishCarrierMask[did];
    const carrierSim = shC ? Math.min(1.0, popcount32(shC) / Math.max(1, Math.min(popcount32(dishCarrierMask[originId]), popcount32(dishCarrierMask[did])))) : 0.0;
    const formSim = 0.42 * Math.max(archAff, carrierSim * 0.92) + 0.30 * fAff + 0.28 * carrierSim;
    const cookSim = computeCookSim(originId, did), protSim = computeProteinSim(originId, did), vegSim = computeVegSim(originId, did);
    const spiceSim = computeSpiceSim(originId, did), sweetSim = computeSweetnessSim(originId, did);
    const ctxSim = dishContext ? computeContextSim(originId, did) : 0.0;
    const sameDiet = dishVeg[originId] === dishVeg[did];
    const sameLin = sameDiet && dishLineage && dishLineage[originId] !== 255 && dishLineage[originId] === dishLineage[did];
    const sameLane = dishCraft[originId] === dishCraft[did];
    const sharedTech = techMask[originId] & techMask[did];
    // Broad model classes often encode the same signal multiple times. Discount
    // them when neither the cooking method nor the ingredient list supports it.
    const methodGate = sharedTech ? (sameLane ? 0.20 * popcount32(sharedTech) : 0)
      : sameLane ? -0.10 : sharedWeight < 0.15 ? -0.32 : -0.16;
    const evidence = Math.min(0.48, sharedWeight) + methodGate + dishTitleAdj[did];

    if (dishIsSweet[originId] === 1 && dishIsSweet[did] === 1) {
      const oDF = dishDessertMask[originId] & DESSERT_FORM_MASK, dDF = dishDessertMask[did] & DESSERT_FORM_MASK, shDF = oDF & dDF;
      const desFormSim = shDF ? Math.max((shDF & (1 << 14)) ? 0.96 : 0, (2.0 * popcount32(shDF)) / Math.max(1, popcount32(oDF) + popcount32(dDF)))
        : ((oDF & (1 << 14)) && (dDF & (1 << 4))) ? 0.62 : (dDF === 0 ? 0.0 : archAff * 0.35);
      const oAL = dishHeroLo[originId], dAL = dishHeroLo[did], oAH = dishHeroHi[originId] & HERO_SWEET_HI, dAH = dishHeroHi[did] & HERO_SWEET_HI;
      const shH = popcount32(oAL & dAL) + popcount32(oAH & dAH), oHC = popcount32(oAL) + popcount32(oAH), dHC = popcount32(dAL) + popcount32(dAH);
      const heroFlav = (oHC && dHC) ? (shH ? (2.0 * shH) / (oHC + dHC) : 0.0) : 0.24;
      const oDFl = dishDessertMask[originId] & DESSERT_FLAV_MASK, dDFl = dishDessertMask[did] & DESSERT_FLAV_MASK, shDFl = oDFl & dDFl;
      const desFlav = 0.74 * heroFlav + 0.26 * ((oDFl && dDFl) ? (shDFl ? (2.0 * popcount32(shDFl)) / Math.max(1, popcount32(oDFl) + popcount32(dDFl)) : 0.0) : 0.28);
      const oHL = dishTitleHeroLo[originId], oHH = oHL ? 0 : ((dishTitleHeroHi[originId] & HERO_SWEET_HI) || (dishTitleHeroHi[originId] & (1 << 6)));
      const sameDF = shDF !== 0;
      let desAnchor = (sameDF && (shH > 0 || shDFl !== 0)) ? 0.32 : (sameDF && cookSim >= 0.62) ? 0.24 : sameDF ? 0.16 : desFormSim >= 0.55 ? 0.10 : -0.30;
      if (!dDF && oDF) desAnchor -= 0.14;

      let heroLock = 0.0, linB = sameLin ? 0.24 : 0.0;
      if (oHL || oHH) {
        const dTL = dishTitleHeroLo[did], oCnt = popcount32(oHL) + popcount32(oHH);
        const tHit = popcount32(oHL & dTL) + popcount32(oHH & dishTitleHeroHi[did]);
        const iHit = popcount32(oHL & dAL) + popcount32(oHH & dishHeroHi[did]);
        if (tHit > 0) {
          const tf = tHit / oCnt; heroLock = 0.64 * tf + 0.10 * Math.max(0, iHit / oCnt - tf);
          desAnchor = sameDF ? 0.34 : (desFormSim < 0.55 ? 0.16 * tf : desAnchor);
        } else if (iHit > 0) {
          const ifr = iHit / oCnt, otherStar = oHL && dTL && !(dTL & oHL) && !((oHL & HERO_DARK) && (dTL & HERO_DARK));
          if (otherStar) { heroLock = 0.04 * ifr; linB *= 0.35; if (sameDF && desAnchor > 0.20) desAnchor = 0.14; }
          else { heroLock = 0.52 * ifr; desAnchor = sameDF ? 0.28 : (desFormSim < 0.55 ? 0.12 * ifr : desAnchor); }
        } else {
          linB *= 0.30;
          heroLock = (oHL && (dAL & familyMask(oHL, HERO_FAM_MASKS))) ? -0.18
            : ((oHL & HERO_FRUIT_ALL) && (dAL & HERO_FRUIT_ALL)) ? -0.26
            : (!dTL && !(dAL & (HERO_DARK | (1 << 30)))) ? -0.30 : -0.38;
          if (sameDF && desAnchor > 0.20) desAnchor = 0.16;
        }
      } else {
        if (shH > 0) heroLock = 0.08 * heroFlav;
        if (sameLin && desAnchor < 0.22) desAnchor = 0.22;
      }
      if (Math.abs(flavors[originId * 6 + 2] - flavors[did * 6 + 2]) >= 0.55) desAnchor -= 0.18;
      const frozenLock = (oDF & 32) ? ((dDF & 32) ? 0.34 : (sameLin ? 0.0 : -0.18)) : 0.0;
      if ((oDF & 2) && (oAL & HERO_FRUIT_ALL) && (dDF & 2) && !(dAL & HERO_FRUIT_ALL)) desAnchor -= 0.12;
      return 0.34 * desFormSim + 0.20 * desFlav + 0.06 * cookSim + 0.10 * sweetSim + 0.11 * flavSim + (hasV10ML ? 0.28 : 0.11) * dot
        + 0.20 * ctxSim + linB + desAnchor + heroLock + frozenLock + ((shDF & (1 << 14)) ? 0.12 : 0) + 0.04 * archAff + 0.04 * dishRegSpec[did]
        + evidence - (sameDiet ? 0 : 0.32);
    }

    const oP = dishProteinMask[originId], dP = dishProteinMask[did], oMeatless = !(oP & ANIMAL_PROT), dMeat = Boolean(dP & ANIMAL_PROT);
    const oVeg = dishVeg[originId] === 1, dVeg = dishVeg[did] === 1;
    const oTM = dishTitleMeatMask[originId], dTM = dishTitleMeatMask[did], oM = dishMeatMask[originId], dM = dishMeatMask[did];
    const sameCat = oCat === dCat, sameArch = dishArch[originId] === dishArch[did];
    const exactMT = (oTM & dTM) !== 0, exactMI = oTM !== 0 && (oTM & dM) !== 0;
    const foreignTM = dTM !== 0 && (dTM & ~oTM) !== 0;
    const cleanMeat = (exactMT && !foreignTM) || (exactMI && dTM === 0);

    let meatLock = 0.0, linB = sameLin ? 0.22 : 0.0;
    // Shellfish alone are not a finfish substitute even
    // when both are breaded and deep-fried.
    const seaSwap = (oTM & 0x3F000) && (dM & MEAT_SEA_BITS) && !(dM & 0x3F000);
    if (oTM) {
      if (exactMT && !foreignTM) meatLock = 0.98;
      else if (exactMT) { meatLock = 0.44; linB *= 0.55; }
      else if (exactMI) { meatLock = dTM ? 0.08 : 0.74; if (dTM) linB *= 0.35; }
      else {
        linB *= 0.28;
        meatLock = (familyMask(oTM, MEAT_FAM_MASKS) & dM) ? -0.26
          : (((oTM & MEAT_LAND_BITS) && (dM & MEAT_LAND_BITS)) || ((oTM & MEAT_SEA_BITS) && (dM & MEAT_SEA_BITS))) ? -0.40 : -0.56;
      }
    } else if (oM && dTM && !(oM & dTM)) {
      // A shared garnish (e.g. bacon) doesn't preserve the main protein.
      meatLock = -0.18;
      linB *= 0.35;
    } else if (oM && (oM & dM)) meatLock = 0.14;
    if (seaSwap) meatLock -= 0.35;

    let savGate = 0.0, savHit = false;
    const oSavH = (dishTitleHeroHi[originId] & HERO_SAVORY_HI) >>> 0;
    if (oSavH) {
      const cnt = popcount32(oSavH), th = popcount32(oSavH & dishTitleHeroHi[did]), ih = popcount32(oSavH & dishHeroHi[did]);
      if (th) { savGate = (oMeatless ? 0.28 : 0.21) * (th / cnt); savHit = true; }
      else if (ih) { savGate = (oMeatless ? 0.19 : 0.14) * (ih / cnt); savHit = true; }
      else savGate = oMeatless ? -0.14 : -0.07;
    }

    // Preserve a vegetarian centre even if a meat dish has the exact model
    // category. A requested vegetarian-only filter is applied before scoring.
    const dietGate = oVeg
      ? (dVeg ? 0.24 : -1.12)
      : (oMeatless && dMeat)
        ? ((oP & MEATLESS) ? -0.22 : -0.26)
        : (!oMeatless && protSim < 0 && oCat !== 6)
          ? (((dishTitleProteinMask[originId] & ANIMAL_PROT) || (oP & SEAFOOD)) ? -0.20 : -0.09)
          : 0.0;
    const oFiery = flavors[originId * 6 + 1], dFiery = flavors[did * 6 + 1];
    const fieryScale = oTM ? 0.72 : 1.0;
    const fieryGate = fieryScale * ((oFiery <= 0.18 && dFiery >= 0.38)
      ? -0.46 * (dFiery - 0.22)
      : (oFiery >= 0.46 && dFiery <= 0.24)
        ? -0.42 * (oFiery - dFiery)
        : (oFiery >= 0.45 && dFiery >= 0.36)
          ? 0.16
          : 0.0);
    const sweetGate = Math.abs(flavors[originId * 6 + 5] - flavors[did * 6 + 5]) > 0.45 ? -0.16 : 0.0;
    const oSub = dishSubFmt[originId], dSub = dishSubFmt[did];
    const subGate = oSub && dSub && sameCat ? (oSub === dSub ? 0.32 : -0.10) : 0;

    const oPr = dishPrepMask[originId], dPr = dishPrepMask[did];
    const shChill = Boolean(oPr & dPr & PREP_CHILLED), shPoach = Boolean(oPr & dPr & PREP_POACHED);
    const oDel = Boolean(oPr & (PREP_CHILLED | PREP_POACHED)) && !(oPr & PREP_HEAVY_FRY);
    const prepGate = oDel ? ((shChill && shPoach) ? 0.38 : shChill ? 0.26 : shPoach ? 0.18 : (dPr & PREP_HEAVY_FRY) ? -0.18 : (dishCraft[did] === 5 && dishFmt[did] !== 3) ? -0.10 : 0) : (shChill ? 0.14 : 0);
    const catGate = sameCat ? 0.36 : (cleanMeat && shChill && shPoach) ? 0.26 : (cleanMeat && (shChill || shPoach)) ? 0.20 : catAff >= 0.65 ? 0.16 : catAff >= 0.50 ? 0.06 : catAff < 0.28 ? (cleanMeat ? -0.14 : -0.34) : 0;
    const archGate = sameArch ? 0.12 : (archAff >= 0.65 ? 0.05 : 0);

    const pillars = ((sameCat || formSim >= 0.54 || shC || sameArch || (cleanMeat && (shChill || shPoach))) ? 1 : 0)
      + ((cookSim >= 0.62 || shPoach || shChill) ? 1 : 0) + ((oTM ? cleanMeat : protSim >= 0.72) ? 1 : 0)
      + ((vegSim >= 0.72 || savHit) ? 1 : 0) + (spiceSim >= 0.65 ? 1 : 0);
    const anchor = pillars >= 4 ? 0.24 : pillars === 3 ? 0.16 : pillars === 2 ? 0.07 : pillars === 0 ? -0.34 : 0;

    // A shared vegetable centre matters even when it isn't named in the title.
    // Curd-based dishes can also travel between cheese and tofu cuisines.
    const vegCenter = oMeatless && !oSavH && (dishHeroHi[originId] & dishHeroHi[did] & HERO_SAVORY_HI);
    const curdPair = oVeg && dVeg && dishBase[originId] === 4 && dishBase[did] === 4;
    const sharedMeatlessProtein = oMeatless && (oP & dP & MEATLESS & ~(1 << 7));
    // Preserve the way a dish is served (e.g. a filled pocket) over incidental
    // spice or vegetable overlap, even if one is baked and the other fried.
    const sameCarrier = sameCat && shC && dishCourse[originId] === dishCourse[did];
    const sameServingStyle = dishFmt[originId] === dishFmt[did] && (!dTM || (oM & dTM));
    const carrierGate = sameCarrier ? (sameServingStyle ? 0.36 : 0.10) : 0;
    // Preserve a substantive soup base across categories before rewarding
    // generic simmered bowls. The confidence tier still needs independent evidence.
    const broth = brothFeatures(originId) & brothFeatures(did);
    const brothGate = (broth & SEA_BROTH ? 0.65 : 0) + (broth & PASTA_BROTH ? 0.36 : 0);
    // Counter the combined baking, fermentation and bread-class bonuses
    // when only the dough travels. Keep the diet preference within each group.
    const toppingGate = oSub !== TOPPED_FLATBREAD ? 0 : savoryFlatbread(did) ? 1.60 : sameCat ? -1.80 : 0;
    return 0.30 * catAff + 0.16 * formSim + 0.32 * cookSim + (oMeatless ? 0.08 : 0.16) * protSim + (oMeatless ? 0.16 : 0.08) * vegSim
      + 0.14 * spiceSim + 0.07 * sweetSim + 0.12 * flavSim + (hasV10ML ? 0.28 : 0.10) * dot + 0.18 * ctxSim
      + linB + catGate + archGate + prepGate + subGate + dietGate + fieryGate + sweetGate + meatLock + savGate + anchor
      + ((!oMeatless && protSim >= 0.90) ? 0.055 : 0) + 0.04 * dishRegSpec[did] + evidence
      + (vegCenter ? 0.22 : 0) + (curdPair ? 0.15 : sharedMeatlessProtein ? 0.12 : 0) + carrierGate + toppingGate + brothGate
      + 1.8 * COURSE_PEN_LUT[courseRow | dishCourse[did]] + ((!origCond && dishIsCondiment[did]) ? -0.42 : 0);
  }

  function kinshipTier(o, d, sharedWeight) {
    if (dishIsSweet[o] !== dishIsSweet[d]) return 4;
    if (o === d) return 1;
    const sweet = dishIsSweet[o];
    const sameForm = sweet
      ? Boolean(dishDessertMask[o] & dishDessertMask[d] & DESSERT_FORM_MASK)
      : dishCategory[o] === dishCategory[d] && (dishFmt[o] === dishFmt[d] || dishArch[o] === dishArch[d]
        || (dishSubFmt[o] !== 0 && dishSubFmt[o] === dishSubFmt[d]));
    const sharedTech = techMask[o] & techMask[d];
    const sharedHero = sweet
      ? (dishHeroLo[o] & dishHeroLo[d]) || (dishHeroHi[o] & dishHeroHi[d] & HERO_SWEET_HI)
      : (dishMeatMask[o] & dishMeatMask[d]) || (dishHeroHi[o] & dishHeroHi[d] & HERO_SAVORY_HI);
    const animalO = dishProteinMask[o] & ANIMAL_PROT, animalD = dishProteinMask[d] & ANIMAL_PROT;
    const proteinConflict = !sweet && ((animalO || animalD) && !(animalO & animalD)
      || (dishTitleMeatMask[o] && dishTitleMeatMask[d] && !(dishTitleMeatMask[o] & dishTitleMeatMask[d])));
    const dietConflict = dishVeg[o] !== dishVeg[d];
    const thermalConflict = (dishCraft[o] === 0) !== (dishCraft[d] === 0);
    const sameCourse = dishCourse[o] === dishCourse[d];
    const spiceClash = !sweet && Math.abs(flavors[o * 6 + 1] - flavors[d * 6 + 1]) >= 0.38;
    // A tier is a statement about this pair, not a percentile within a possibly
    // sparse destination. Neither a shared category nor a high score is proof.
    if (dietConflict || thermalConflict) return 4;
    // The same meat on a different carrier (or just the same oven) isn't
    // enough to recommend a local alternative to a topped flatbread.
    if ((dishSubFmt[o] === TOPPED_FLATBREAD && !savoryFlatbread(d))
        || (dishSubFmt[d] === TOPPED_FLATBREAD && !savoryFlatbread(o))) return 4;
    if (sameForm && sharedTech && sameCourse && !proteinConflict && !spiceClash
        && dishIsCondiment[o] === dishIsCondiment[d] && sharedWeight >= 0.15) {
      let diff = 0;
      for (let k = 0; k < 6; k++) diff += Math.abs(flavors[o * 6 + k] - flavors[d * 6 + k]);
      if (dishCraft[o] === dishCraft[d] && sharedHero && sharedWeight >= 0.28 && diff / 6 <= 0.16) return 1;
      if ((sharedHero || sharedWeight >= 0.30) && diff / 6 <= 0.24) return 2;
    }
    const relatedBase = sharedHero || (!sweet && (dishProteinMask[o] & dishProteinMask[d] & MEATLESS));
    if (sameForm || (!sweet && dishCategory[o] === dishCategory[d])) return 3;
    if (sameCourse && sharedTech && (dishCraft[o] === dishCraft[d] || sharedWeight >= 0.10)) return 3;
    return relatedBase && sharedWeight >= 0.15 ? 3 : 4;
  }

  function buildRelation(originId, targetId, decState = null, useDecoder = true) {
    const dState = decState || (useDecoder ? getDecoderState(originId, dishKit[targetId]) : null);
    const { leaving, arriving, kept, sharedWeight } = buildCustomsSwap(originId, targetId, dState);
    const tier = kinshipTier(originId, targetId, sharedWeight);
    return { kinshipLabel: KINSHIP_LABELS[tier - 1], kinshipTier: tier, whatStays: buildWhatTravels(originId, targetId, kept), leaving, arriving, kept };
  }

  // --- Diversity Selection & Warm Origin Cache ---

  function selectDiverseTop(cands, kCount) {
    if (kCount === 1 && cands.length) return [cands[0]];
    const picked = [], pLow = [], pW = [];
    for (let i = 0; i < cands.length && picked.length < kCount; i++) {
      const c = cands[i], nL = dishNameLow[c.did], w = titleWordsSet(nL);
      let dup = false;
      for (let p = 0; p < picked.length; p++) {
        if (nL === pLow[p] || nL.includes(pLow[p]) || pLow[p].includes(nL)) { dup = true; break; }
        const minSz = Math.min(w.size, pW[p].size);
        if (minSz) { let ov = 0; for (const tok of w) if (pW[p].has(tok)) ov++; if (ov / minSz >= 0.75) { dup = true; break; } }
        const lenA = ingOff[c.did + 1] - ingOff[c.did], lenB = ingOff[picked[p].did + 1] - ingOff[picked[p].did];
        if (lenA && lenB && (popcount32(dishIngBitLo[c.did] & dishIngBitLo[picked[p].did]) + popcount32(dishIngBitHi[c.did] & dishIngBitHi[picked[p].did])) / Math.max(lenA, lenB) >= 0.60) {
          const st = stampDishIngs(c.did); let sh = 0;
          for (let q = ingOff[picked[p].did], e = ingOff[picked[p].did + 1]; q < e; q++) if (ingStamp[ingData[q]] === st) sh++;
          if (sh / (lenA + lenB - sh) >= 0.72) { dup = true; break; }
        }
      }
      if (!dup) { picked.push(c); pLow.push(nL); pW.push(w); }
    }
    if (picked.length < kCount) {
      for (const c of cands) { if (picked.length >= kCount) break; if (!picked.some((p) => p.did === c.did)) picked.push(c); }
      if (picked[0]?.tier) picked.sort(compareDestinations);
    }
    return picked;
  }

  function getOriginCache(originId) {
    const hit = originCache.get(originId);
    if (hit) return hit;

    const soulDots = batchDot8(zSoul, dSoul, originId);
    const coreDots = (zCore && dCore > 0) ? batchDot8(zCore, dCore, originId) : soulDots;
    const origSweet = dishIsSweet[originId], origCond = dishIsCondiment[originId], origVeg = dishVeg[originId] === 1;
    const archRow = dishArch[originId] * nArch, fmtRow = dishFmt[originId] << 4;
    const origCat = dishCategory[originId], origCatRow = origCat * 15, origCraft = dishCraft[originId], origCraftRow = origCraft * 7;
    const origLin = dishLineage ? dishLineage[originId] : 255;
    const oTM = dishTitleMeatMask[originId];

    const POOL_CAP = Math.min(3072, nDishes), kinArr = new Float32Array(nDishes);
    let maxK = -1e9, minK = 1e9;
    for (let i = 0; i < nDishes; i++) {
      if (dishIsSweet[i] !== origSweet) { kinArr[i] = -1e9; continue; }
      const dCat = dishCategory[i], catAff = CATEGORY_AFF_LUT[origCatRow + dCat];
      const linArch = (origLin !== 255 && dishLineage[i] === origLin) ? 1.0 : Math.max(ARCH_AFF_LUT[archRow + dishArch[i]], FORMAT_AFF_LUT[fmtRow | dishFmt[i]] * 0.78);
      const craftAff = CRAFT_AFF_LUT[origCraftRow + dishCraft[i]];
      const thermalFlipPen = (!origSweet && (origCraft === 0) !== (dishCraft[i] === 0)) ? -0.24 : 0;
      const vegGate = (!origSweet && origVeg) ? (dishVeg[i] === 1 ? 0.14 : -0.48) : 0;
      const dTM = dishTitleMeatMask[i];
      const pureMeatB = (oTM && (oTM & dTM) && !(dTM & ~oTM)) ? 0.24 : 0;
      const kv = 0.34 * coreDots[i] + 0.12 * soulDots[i] + 0.46 * computeHeroProtAnchor(originId, i) + pureMeatB
        + 0.28 * catAff + (dCat === origCat ? 0.16 : 0) + 0.12 * linArch + 0.12 * craftAff + thermalFlipPen + vegGate
        + 0.12 * (dishContext ? computeContextSim(originId, i) : 0) + 0.18 * dishTitleAdj[i] + ((!origCond && dishIsCondiment[i]) ? -0.38 : 0);
      kinArr[i] = kv;
      if (kv > maxK) maxK = kv; if (kv < minK) minK = kv;
    }

    const BINS = 256, hist = new Int32Array(BINS), span = Math.max(1e-5, maxK - minK), invSpan = (BINS - 1) / span;
    for (let i = 0; i < nDishes; i++) if (kinArr[i] > -1e8) hist[Math.max(0, Math.min(BINS - 1, Math.floor((kinArr[i] - minK) * invSpan)))]++;
    let acc = 0, cutBin = 0;
    for (let b = BINS - 1; b >= 0; b--) { acc += hist[b]; if (acc >= POOL_CAP) { cutBin = b; break; } }
    const cutVal = minK + (cutBin / (BINS - 1)) * span, strictCut = minK + (Math.min(BINS - 1, cutBin + 1) / (BINS - 1)) * span;

    const poolTmp = [];
    for (let i = 0; i < nDishes; i++) if (kinArr[i] >= strictCut) poolTmp.push(i);
    for (let i = 0; i < nDishes && poolTmp.length < POOL_CAP; i++) if (kinArr[i] >= cutVal && kinArr[i] < strictCut) poolTmp.push(i);

    const len = poolTmp.length, palatePool = new Int32Array(len), palateKin = new Float32Array(len);
    const palateVeg = new Uint8Array(len), palateFlav = new Float32Array(len * 6);
    for (let p = 0; p < len; p++) {
      const id = poolTmp[p];
      palatePool[p] = id; palateKin[p] = kinArr[id]; palateVeg[p] = dishVeg[id];
      for (let k = 0; k < 6; k++) palateFlav[p * 6 + k] = flavors[id * 6 + k];
    }
    const entry = { soulDots, coreDots, palatePool, palateKin, palateVeg, palateFlav, origFold: dishNameFold[originId], origWords: titleWordsSet(dishNameFold[originId]) };
    lruSet(originCache, originId, entry, 12);
    return entry;
  }

  function isSameNamedDish(origFold, origWords, candId) {
    const cf = dishNameFold[candId];
    if (cf.includes(origFold) || origFold.includes(cf)) return true;
    if (origWords.size > 0) {
      const cw = dishSearchWords[candId];
      let hits = 0;
      for (let i = 0; i < cw.length; i++) if (origWords.has(cw[i])) hits++;
      if (hits >= origWords.size && origWords.size <= 2) return true;
    }
    return false;
  }

  // --- Unified Globe Pool Scorer (Leaf & Country) ---

  function compareDestinations(a, b) {
    return a.tier - b.tier || b.score - a.score;
  }

  const scratchSharedWeights = new Float64Array(TOP_CAP);

  function scoreGlobePool(originId, pool, vegOnly, fixedKitIdx = -1) {
    const poolLen = pool.length, fixedDec = fixedKitIdx >= 0 ? getDecoderState(originId, fixedKitIdx) : null;
    const cachedDots = originCache.get(originId)?.soulDots || null;
    const origSweet = dishIsSweet[originId], origCond = dishIsCondiment[originId];
    const fmtRow = dishFmt[originId] << 4, archRow = dishArch[originId] * nArch, courseRow = dishCourse[originId] << 2;
    const oF = originId * 6;
    // The confidence reranker must see the same shortlist on every page.
    const TOP_N = Math.min(TOP_CAP, poolLen);
    const useTwoStage = fixedKitIdx < 0 || poolLen > TOP_N;
    const topSt = { minSlot: 0, minVal: -1e9, found: 0 };
    if (useTwoStage) scratchTopVals.fill(-1e9, 0, TOP_N);
    const scored = [];

    const originStamp = stampDishIngs(originId);
    for (let idx = 0; idx < poolLen; idx++) {
      const did = pool[idx];
      if (did === originId || (vegOnly && dishVeg[did] !== 1) || dishIsSweet[did] !== origSweet) continue;
      const dot = cachedDots ? cachedDots[did] : dotRows8(zSoul, dSoul, originId, did);
      let fDiff = 0;
      for (let k = 0; k < 6; k++) fDiff += Math.abs(flavors[oF + k] - flavors[did * 6 + k]);
      const sharedWeight = sharedIngredientWeight(originStamp, did);
      const pre = computeGlobePreScore(originId, did, dot, 1.0 - fDiff / 6.0, fmtRow, archRow, courseRow, origCond, sharedWeight);
      if (useTwoStage) {
        if (pre <= topSt.minVal) continue;
        scratchSharedWeights[topSt.minSlot] = sharedWeight;
        pushTopK(did, pre, TOP_N, topSt);
      } else {
        scored.push({ did, tier: kinshipTier(originId, did, sharedWeight), score: pre + 0.08 * computeDecOverlap(fixedDec, did), decState: fixedDec });
        topSt.found++;
      }
    }
    if (!topSt.found && origSweet && fixedKitIdx >= 0) {
      const pCIdx = kitchenCountryIdx[fixedKitIdx];
      if (pCIdx >= 0 && countryDishes[pCIdx].length > poolLen) return scoreGlobePool(originId, countryDishes[pCIdx], vegOnly);
    }
    if (useTwoStage) {
      for (let k = 0; k < TOP_N; k++) {
        if (scratchTopVals[k] <= -1e8) continue;
        const did = scratchTopIds[k], ds = fixedDec || getDecoderState(originId, dishKit[did]);
        scored.push({ did, tier: kinshipTier(originId, did, scratchSharedWeights[k]), score: scratchTopVals[k] + 0.08 * computeDecOverlap(ds, did), decState: ds });
      }
    }
    return scored.sort(compareDestinations);
  }

  const hydrateDestinations = (originId, picked) => picked.map((c) => {
    const rel = buildRelation(originId, c.did, c.decState, true);
    return { dish: getDish(c.did), kinshipLabel: rel.kinshipLabel, kinshipTier: rel.kinshipTier, whatTravels: rel.whatStays, customsSwap: { leaving: rel.leaving, arriving: rel.arriving, kept: rel.kept }, relation: rel };
  });

  function emptyTransform(plane, origin) {
    return { plane, origin, primary: null, alternates: [], relation: null, whatStays: [], leaving: [], arriving: [], kept: [], transformationSummary: '' };
  }

  // --- Fast Bounded Fuzzy Search ---

  function damerauBounded(a, b, maxD) {
    const la = a.length, lb = b.length;
    if (la === lb && a === b) return 0;
    if (Math.abs(la - lb) > maxD || maxD <= 0) return maxD + 1;
    if (maxD === 1) {
      if (la === lb) {
        let d1 = -1, d2 = -1;
        for (let k = 0; k < la; k++) if (a.charCodeAt(k) !== b.charCodeAt(k)) { if (d1 < 0) d1 = k; else if (d2 < 0) d2 = k; else return 2; }
        return d2 < 0 ? 1 : (d2 === d1 + 1 && a.charCodeAt(d1) === b.charCodeAt(d2) && a.charCodeAt(d2) === b.charCodeAt(d1)) ? 1 : 2;
      }
      const sh = la < lb ? a : b, lg = la < lb ? b : a;
      let i = 0, j = 0, diffs = 0;
      while (i < sh.length && j < lg.length) { if (sh.charCodeAt(i) === lg.charCodeAt(j)) { i++; j++; } else { if (++diffs > 1) return 2; j++; } }
      return 1;
    }
    const cols = lb + 1, dp = (la + 1) * cols <= _searchDp.length ? _searchDp : new Uint8Array((la + 1) * cols);
    for (let i = 0; i <= la; i++) dp[i * cols] = i;
    for (let j = 0; j <= lb; j++) dp[j] = j;
    for (let i = 1; i <= la; i++) {
      let rowMin = maxD + 1; const ai = a.charCodeAt(i - 1);
      for (let j = 1; j <= lb; j++) {
        const bj = b.charCodeAt(j - 1);
        let v = Math.min(dp[(i - 1) * cols + j] + 1, dp[i * cols + (j - 1)] + 1, dp[(i - 1) * cols + (j - 1)] + (ai === bj ? 0 : 1));
        if (i > 1 && j > 1 && ai === b.charCodeAt(j - 2) && a.charCodeAt(i - 2) === bj) v = Math.min(v, dp[(i - 2) * cols + (j - 2)] + 1);
        dp[i * cols + j] = v;
        if (v < rowMin) rowMin = v;
      }
      if (rowMin > maxD) return maxD + 1;
    }
    return dp[la * cols + lb];
  }

  const variants = buildVariantIndex(atlas);
  const searchCatalog = createSearch({
    variants,
    atlas, clean: dishSearchClean, words: dishSearchWords, popularity: dishSearchPop,
    kitchenText: kitchenSearchFold, leafDishes, dishKit, dishVeg, dishIsSweet, dishFmt, dishArch, dishCraft,
    features: D, normalize: q => foldAscii(q).replace(/[^a-z0-9]+/g, ' ').trim(),
    distance: damerauBounded, similarity: (a, b) => dotRows8(zSoul, dSoul, a, b),
    translate: (id, target, opts) => api.flyDishToCountry(id, target, opts),
  });

  // --- Public Engine API ---

  const cloneK = (k) => ({ ...k, staples: [...(k.staples || [])] });
  const cloneC = (c) => ({ ...c, childIds: Array.isArray(c.childIds) ? [...c.childIds] : [] });

  const api = {
    variants,
    getStats: () => ({
      dishCount: nDishes, kitchenCount: nKitchens, countryCount: countries.length || nKitchens,
      continentCount: continents.length || macroRegions.length, macroRegionCount: macroRegions.length,
      craftLaneCount: CRAFT_LANE_DEFS.length, ingredientCount: ingredients.length, contextDimCount: ctxDim,
      hasContext: Boolean(dishContext), hasLineage: Boolean(dishLineage), hasV11Core: Boolean(zCore), hasV11CraftProbs: Boolean(craftProbs), bundleBytes,
    }),
    getContinents: () => (continents.length ? continents.map((c) => ({ ...c, countryIds: [...(c.countryIds || [])], kitchens: [...(c.kitchens || [])] })) : api.getMacroRegions()),
    getCountries: (opts = {}) => (opts?.continent ? countries.filter((c) => c.continent === opts.continent) : countries).map(cloneC),
    getCountry: (id) => (countryById.has(id) ? cloneC(countryById.get(id)) : null),
    getKitchensForCountry(id) {
      const c = countryById.get(id);
      if (c?.childIds?.length) return c.childIds.map((kid) => kitchenById.get(kid)).filter(Boolean).map(cloneK);
      return (kitchensByCountryId.get(id) || (kitchenById.has(id) ? [kitchenById.get(id)] : [])).map(cloneK);
    },
    getMacroRegions() {
      if (atlas.macroRegionMeta?.length) {
        return atlas.macroRegionMeta.map((m) => ({
          ...m, zoom: m.zoom ?? m.zoomFactor ?? 1.85, zoomFactor: m.zoomFactor ?? m.zoom ?? 1.85,
          kitchens: Array.isArray(m.kitchens) ? [...m.kitchens] : kitchens.filter((k) => k.macroRegion === m.name).map((k) => k.id),
        }));
      }
      return macroRegions.map((name) => {
        const ks = kitchens.filter((k) => k.macroRegion === name);
        return {
          id: name, name, shortName: name.toUpperCase(),
          centerLat: Math.round((ks.length ? ks.reduce((a, k) => a + k.lat, 0) / ks.length : 20) * 10) / 10,
          centerLon: Math.round((ks.length ? ks.reduce((a, k) => a + k.lon, 0) / ks.length : 10) * 10) / 10,
          zoomFactor: 1.85, zoom: 1.85, regionCount: ks.length, kitchens: ks.map((k) => k.id),
        };
      });
    },
    getCraftLanes: () => CRAFT_LANE_DEFS.map(({ id, label }) => ({ id, label })),
    getKitchens(opts = {}) {
      let list = kitchens;
      if (opts?.countryId) list = list.filter((k) => k.countryId === opts.countryId || k.id === opts.countryId);
      else if (opts?.continent) list = list.filter((k) => k.continent === opts.continent || k.macroRegion === opts.continent);
      else if (opts?.macroRegion) list = list.filter((k) => k.macroRegion === opts.macroRegion || k.continent === opts.macroRegion);
      return list.map(cloneK);
    },
    getKitchen: (id) => (kitchenById.has(id) ? cloneK(kitchenById.get(id)) : null),
    getFeaturedDishes: () => featuredIds.map((id) => getDish(id)).filter(Boolean),
    getDish: (id) => getDish(id),
    getDishContextTags: (id) => getDishContextTags(id),
    getDishCraftPoint: (id) => (id == null || id < 0 || id >= nDishes ? null : dishCraftPoint(id)),
    getDishRelation: (a, b) => (a == null || b == null || a < 0 || a >= nDishes || b < 0 || b >= nDishes ? null : buildRelation(a, b)),
    warmOriginCache(originId) { if (originId != null && originId >= 0 && originId < nDishes) { getOriginCache(originId); getDec1Soul(originId); } },

    searchCatalog,
    searchDishes(query, opts = {}) {
      const rawQ = String(query || '').trim(), limit = opts.limit || 20, vegOnly = Boolean(opts.vegetarianOnly);
      const kIdx = opts.kitchenId && kitchenById.has(opts.kitchenId) ? kitchenById.get(opts.kitchenId).index : -1;
      const scanPool = kIdx >= 0 ? leafDishes[kIdx] : null, scanLen = scanPool ? scanPool.length : nDishes;
      if (!rawQ && !opts.veganOnly) {
        const out = [];
        for (let idx = 0; idx < scanLen && out.length < limit; idx++) { const i = scanPool ? scanPool[idx] : idx; if (!vegOnly || dishVeg[i] === 1) out.push(getDish(i)); }
        return out;
      }
      return searchCatalog(rawQ, opts).hits.slice(0, limit).map(hit => getDish(hit.id));
    },

    getPlaneConfig(planeId = 'globe') {
      const pub = ({ id, label, shortLabel, angleDeg, angleRad, ux, uy, cue }) => ({ id, label, shortLabel, angleDeg, angleRad, ux, uy, cue });
      if (planeId === 'palate') return { id: 'palate', label: 'Palate', kind: 'polar', subtitle: 'Pull in any flavor direction', sectors: PALATE_SECTORS.map(pub) };
      if (planeId === 'craft') return { id: 'craft', label: 'Craft', kind: 'polar', subtitle: 'Transform cooking method & pace', lanes: CRAFT_LANE_DEFS.map(({ id, label }) => ({ id, label })), sectors: CRAFT_LANE_DEFS.map(pub) };
      return { id: 'globe', label: 'Globe', kind: 'globe', subtitle: `Sweep across ${countries.length || nKitchens} countries`, continents: api.getContinents(), countries: api.getCountries(), macroRegions: [...macroRegions], macroRegionMeta: api.getMacroRegions(), kitchens: kitchens.map(cloneK) };
    },

    flyDish(dishId, targetKitchenId, opts = {}) {
      const origin = getDish(dishId), tk = kitchenById.get(targetKitchenId);
      if (!origin || !tk) {
        if (origin && countryById.has(targetKitchenId)) return api.flyDishToCountry(dishId, targetKitchenId, opts);
        throw new Error(`Invalid route: dishId=${dishId}, targetKitchenId=${targetKitchenId}`);
      }
      const veg = Boolean(opts.vegetarianOnly || opts.vegOnly), want = Math.max(1, opts.limit || 4);
      const rKey = `L|${dishId}|${tk.index}|${veg ? 1 : 0}|${want}`;
      if (routeCache.has(rKey)) return routeCache.get(rKey);
      const ok = kitchens[dishKit[dishId]];
      const dests = hydrateDestinations(dishId, selectDiverseTop(scoreGlobePool(dishId, leafDishes[tk.index], veg, tk.index), want));
      const tc = tk.countryId ? api.getCountry(tk.countryId) : null;
      const res = {
        origin, targetKitchen: cloneK(tk), targetCountry: tc, flag: tk.flag || tc?.flag || '', iso2: tk.iso2 || tc?.iso2 || '',
        distanceKm: haversineKm(ok.lat, ok.lon, tk.lat, tk.lon), primary: dests[0] ?? null, alternates: dests.slice(1, want),
      };
      lruSet(routeCache, rKey, res, 160);
      return res;
    },

    flyDishToCountry(dishId, targetCountryId, opts = {}) {
      const origin = getDish(dishId), country = countryById.get(targetCountryId);
      if (!origin || !country) {
        if (origin && kitchenById.has(targetCountryId)) return api.flyDish(dishId, targetCountryId, opts);
        throw new Error(`Invalid country route: dishId=${dishId}, targetCountryId=${targetCountryId}`);
      }
      const leafIds = country.childIds?.length ? country.childIds : [country.id];
      if (leafIds.length === 1 && kitchenById.has(leafIds[0])) {
        const res = api.flyDish(dishId, leafIds[0], opts);
        return { ...res, targetCountry: cloneC(country), flag: country.flag || res.flag || '', iso2: country.iso2 || res.iso2 || '' };
      }
      const veg = Boolean(opts.vegetarianOnly || opts.vegOnly), want = Math.max(1, opts.limit || 4), cIdx = countryIdxById.get(targetCountryId);
      const rKey = `C|${dishId}|${cIdx}|${veg ? 1 : 0}|${want}`;
      if (routeCache.has(rKey)) return routeCache.get(rKey);
      const dests = hydrateDestinations(dishId, selectDiverseTop(scoreGlobePool(dishId, countryDishes[cIdx], veg), want));
      const winK = dests[0] ? kitchenById.get(dests[0].dish.kitchenId) : kitchenById.get(leafIds[0]), ok = kitchens[dishKit[dishId]];
      const res = {
        origin, targetCountry: cloneC(country), targetKitchen: winK ? cloneK(winK) : null,
        flag: country.flag || winK?.flag || '', iso2: country.iso2 || winK?.iso2 || '',
        distanceKm: haversineKm(ok.lat, ok.lon, country.lat, country.lon), primary: dests[0] ?? null, alternates: dests.slice(1, want),
      };
      lruSet(routeCache, rKey, res, 120);
      return res;
    },

    transformFromOrigin(originId, opts = {}) {
      const origin = getDish(originId);
      if (!origin) throw new Error(`Invalid originId=${originId}`);
      const plane = opts.plane || 'globe', dx = Number.isFinite(opts.dx) ? opts.dx : 0, dy = Number.isFinite(opts.dy) ? opts.dy : 0;
      const r = Math.min(1, Math.hypot(dx, dy)), intensityPct = Math.round(r * 100), vegOnly = Boolean(opts.vegetarianOnly || opts.vegOnly), limit = Math.max(1, opts.limit || 4);

      if (plane === 'globe') {
        const reqC = opts.targetCountryId ? countryById.get(opts.targetCountryId) : null;
        let tk = opts.targetKitchenId ? kitchenById.get(opts.targetKitchenId) : null, route;
        if (reqC && !tk) { route = api.flyDishToCountry(originId, reqC.id, { vegetarianOnly: vegOnly, limit }); tk = route.targetKitchen; }
        else {
          if (!tk) {
            const ok = kitchens[dishKit[originId]], ux = r > 1e-4 ? dx / r : 1, uy = r > 1e-4 ? dy / r : 0;
            let bestA = -Infinity; tk = kitchens[(dishKit[originId] + 1) % nKitchens];
            for (let k = 0; k < nKitchens; k++) {
              if (k === dishKit[originId]) continue;
              const dLon = kitchens[k].lon - ok.lon, dLat = -(kitchens[k].lat - ok.lat), mag = Math.hypot(dLon, dLat) || 1;
              const a = (dLon / mag) * ux + (dLat / mag) * uy;
              if (a > bestA) { bestA = a; tk = kitchens[k]; }
            }
          }
          route = api.flyDish(originId, tk.id, { vegetarianOnly: vegOnly, limit });
        }
        if (!route.primary) return { ...route, ...emptyTransform(plane, origin) };
        const pri = route.primary, rel = pri.relation, place = reqC ? reqC.name : tk.name;
        const lv = rel.leaving.slice(0, 2).join(' & '), ar = rel.arriving.slice(0, 2).join(' & ');
        const dietNote = origin.isVegetarian && !pri.dish.isVegetarian ? ' (not vegetarian)' : '';
        return {
          plane: 'globe', origin, targetCountry: route.targetCountry || (tk?.countryId ? api.getCountry(tk.countryId) : null),
          targetKitchen: route.targetKitchen, flag: route.flag || tk?.flag || '', iso2: route.iso2 || tk?.iso2 || '',
          distanceKm: route.distanceKm, primary: { dish: pri.dish, relation: rel },
          alternates: route.alternates.map((a) => ({ dish: a.dish, relation: a.relation })),
          readoutTag: `kitchen: ${place.toLowerCase()}`, intensityPct: Math.max(intensityPct, (opts.targetKitchenId || opts.targetCountryId) ? 100 : intensityPct),
          sectorLabel: place,
          transformationSummary: `${origin.name} → ${pri.dish.name} in ${place}${dietNote}${lv && ar ? `, trading ${lv} for ${ar}` : ''}`,
          whatStays: rel.whatStays, leaving: rel.leaving, arriving: rel.arriving, kept: rel.kept, relation: rel,
        };
      }

      const ux = r > 1e-4 ? dx / r : 0, uy = r > 1e-4 ? dy / r : -1;
      const top2 = (secs) => {
        const floor = secs.length === 6 ? 0.5001 : 0.6235;
        let i1 = 0, w1 = -1, i2 = 1, w2 = -1;
        for (let i = 0; i < secs.length; i++) {
          const w = Math.max(0, secs[i].ux * ux + secs[i].uy * uy - floor);
          if (w > w1) { i2 = i1; w2 = w1; i1 = i; w1 = w; } else if (w > w2) { i2 = i; w2 = w; }
        }
        const sum = (w1 + w2) || 1;
        return { s1: secs[i1], s2: secs[i2], w1: w1 / sum, w2: w2 / sum };
      };

      // --- PLANE 2: PALATE (V11 Orthogonal Flavor Compass + z_core DNA + Context, <0.07ms!) ---
      if (plane === 'palate') {
        const steer = getOriginCache(originId), { s1, s2, w1, w2 } = top2(PALATE_SECTORS);
        const oOff = originId * 6, scaleT = 0.36 + 0.64 * r;
        const o0 = flavors[oOff], o1 = flavors[oOff + 1], o2 = flavors[oOff + 2], o3 = flavors[oOff + 3], o4 = flavors[oOff + 4], o5 = flavors[oOff + 5];
        const p0 = w1 * s1.posW[0] + w2 * s2.posW[0], p1 = w1 * s1.posW[1] + w2 * s2.posW[1], p2 = w1 * s1.posW[2] + w2 * s2.posW[2];
        const p3 = w1 * s1.posW[3] + w2 * s2.posW[3], p4 = w1 * s1.posW[4] + w2 * s2.posW[4], p5 = w1 * s1.posW[5] + w2 * s2.posW[5];
        const x0 = w1 * s1.offW[0] + w2 * s2.offW[0], x1 = w1 * s1.offW[1] + w2 * s2.offW[1], x2 = w1 * s1.offW[2] + w2 * s2.offW[2];
        const x3 = w1 * s1.offW[3] + w2 * s2.offW[3], x4 = w1 * s1.offW[4] + w2 * s2.offW[4], x5 = w1 * s1.offW[5] + w2 * s2.offW[5];
        const rd0 = w1 * s1.delta[0] + w2 * s2.delta[0], rd1 = w1 * s1.delta[1] + w2 * s2.delta[1], rd2 = w1 * s1.delta[2] + w2 * s2.delta[2];
        const rd3 = w1 * s1.delta[3] + w2 * s2.delta[3], rd4 = w1 * s1.delta[4] + w2 * s2.delta[4], rd5 = w1 * s1.delta[5] + w2 * s2.delta[5];
        const d0 = rd0 * r, d1 = rd1 * r, d2 = rd2 * r, d3 = rd3 * r, d4 = rd4 * r, d5 = rd5 * r;
        const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
        const t0 = clamp01(o0 + rd0 * scaleT), t1 = clamp01(o1 + rd1 * scaleT), t2 = clamp01(o2 + rd2 * scaleT);
        const t3 = clamp01(o3 + rd3 * scaleT), t4 = clamp01(o4 + rd4 * scaleT), t5 = clamp01(o5 + rd5 * scaleT);

        const origAxis = p0 * o0 + p1 * o1 + p2 * o2 + p3 * o3 + p4 * o4 + p5 * o5;
        const headroom = Math.max(0.10, 1.0 - origAxis);
        const desiredDelta = headroom * (0.18 + 0.82 * r);
        const desiredVal = Math.min(1.0, origAxis + desiredDelta);
        const wOff0 = 1 - p0, wOff1 = 1 - p1, wOff2 = 1 - p2, wOff3 = 1 - p3, wOff4 = 1 - p4, wOff5 = 1 - p5;

        const wKin = 0.56 - 0.18 * r, wSteer = 0.56 + 0.52 * r, adjPenW = 0.30 * r;
        const skipOrigin = r > 0.12, supName = r > 0.22;
        const { palatePool: pool, palateKin: pKin, palateVeg: pVeg, palateFlav: pFlav, origFold, origWords } = steer;
        const TOP_N = limit === 1 ? 1 : Math.min(TOP_CAP, Math.max(12, limit * 3));
        scratchTopVals.fill(-1e9, 0, TOP_N);
        const topSt = { minSlot: 0, minVal: -1e9, found: 0 };

        for (let p = 0; p < pool.length; p++) {
          const id = pool[p];
          if ((skipOrigin && id === originId) || (vegOnly && pVeg[p] !== 1)) continue;
          const fOff = p * 6;
          const f0 = pFlav[fOff], f1 = pFlav[fOff + 1], f2 = pFlav[fOff + 2], f3 = pFlav[fOff + 3], f4 = pFlav[fOff + 4], f5 = pFlav[fOff + 5];
          const df0 = f0 - o0, df1 = f1 - o1, df2 = f2 - o2, df3 = f3 - o3, df4 = f4 - o4, df5 = f5 - o5;
          const posDelta = p0 * df0 + p1 * df1 + p2 * df2 + p3 * df3 + p4 * df4 + p5 * df5;
          const posLevel = p0 * f0 + p1 * f1 + p2 * f2 + p3 * f3 + p4 * f4 + p5 * f5;
          const secDir = d0 * df0 + d1 * df1 + d2 * df2 + d3 * df3 + d4 * df4 + d5 * df5;
          const targetFit = 1.0 - Math.abs(posLevel - desiredVal) * 1.45;
          const backPen = posDelta < 0.02 ? (posDelta - 0.02) * (1.25 + 0.70 * r) : 0;
          const overAmt = posLevel - (desiredVal + 0.09);
          const overPen = (r < 0.80 && overAmt > 0) ? -0.78 * (1.0 - r) * overAmt : 0;
          const offDrift = (wOff0 * Math.abs(df0) + wOff1 * Math.abs(df1) + wOff2 * Math.abs(df2) + wOff3 * Math.abs(df3) + wOff4 * Math.abs(df4) + wOff5 * Math.abs(df5)) * 0.2;
          let maxOffD = -1e9;
          if (p0 < 0.25 && df0 > maxOffD) maxOffD = df0;
          if (p1 < 0.25 && df1 > maxOffD) maxOffD = df1;
          if (p2 < 0.25 && df2 > maxOffD) maxOffD = df2;
          if (p3 < 0.25 && df3 > maxOffD) maxOffD = df3;
          if (p4 < 0.25 && df4 > maxOffD) maxOffD = df4;
          if (p5 < 0.25 && df5 > maxOffD) maxOffD = df5;
          const compPen = maxOffD > posDelta - 0.03 ? -1.32 * (maxOffD - (posDelta - 0.03)) : 0;
          const adjOver = (f0 > posLevel ? x0 * (f0 - posLevel) : 0) + (f1 > posLevel ? x1 * (f1 - posLevel) : 0)
            + (f2 > posLevel ? x2 * (f2 - posLevel) : 0) + (f3 > posLevel ? x3 * (f3 - posLevel) : 0)
            + (f4 > posLevel ? x4 * (f4 - posLevel) : 0) + (f5 > posLevel ? x5 * (f5 - posLevel) : 0);
          const flavSc = 0.48 * targetFit + (0.22 + 0.28 * r) * posDelta + (0.08 + 0.24 * r) * posLevel + 0.14 * secDir
            + backPen + overPen - (0.64 + 0.18 * r) * offDrift + compPen - adjPenW * adjOver;
          const sc = wKin * pKin[p] + wSteer * flavSc;
          if (sc > topSt.minVal) {
            if (supName && isSameNamedDish(origFold, origWords, id)) continue;
            if (dishIsSweet[originId] === 0 && /\bdessert\b/.test(dishNameLow[id])) continue;
            pushTopK(id, sc, TOP_N, topSt);
          }
        }

        const picked = selectDiverseTop(collectTopK(TOP_N), limit);
        if (!picked.length) return emptyTransform(plane, origin);
        const priId = picked[0].did, priDish = getDish(priId);
        const priRel = buildRelation(originId, priId, null, false);
        const { flavorDeltas, addedProperties, reducedProperties } = computeFlavorDeltas(originId, priId);
        const blend = w2 > 0.28;
        const sectorLabel = blend ? `${s1.shortLabel} & ${s2.shortLabel}` : s1.label;
        const cueText = blend ? `${s1.cue} with ${s2.cue}` : s1.cue;
        const r2 = (x) => Math.round(x * 100) / 100;
        return {
          plane: 'palate', origin, primary: { dish: priDish, relation: priRel },
          alternates: limit === 1 ? [] : picked.slice(1).map((c) => ({ dish: getDish(c.did), relation: buildRelation(originId, c.did, null, false) })),
          readoutTag: `palate: ${sectorLabel.toLowerCase()}`, intensityPct, sectorLabel,
          deltaAxes: { rich: r2(d0), fiery: r2(d1), bright: r2(d2), savory: r2(d3), aromatic: r2(d4), sweet: r2(d5) },
          flavorDeltas, addedProperties: addedProperties.length ? addedProperties : [`+${s1.shortLabel}`], reducedProperties,
          contextTags: priDish.contextTags, sharedContext: getSharedContextNote(originId, priId),
          transformationSummary: r < 0.12 ? `Starting from ${origin.name}. Drag outward to shift its flavor vibe` : buildPalateSummary(originId, priId, cueText, addedProperties),
          whatStays: priRel.whatStays, leaving: priRel.leaving, arriving: priRel.arriving, kept: priRel.kept, relation: priRel,
        };
      }

      const { s1 } = top2(CRAFT_LANE_DEFS);
      const cr = api.transformByCraftMatrix(originId, { craftId: s1.id, targetMinutes: s1.targetMins, vegOnly, limit });
      return {
        plane: 'craft', origin, primary: cr.primary, alternates: cr.alternates, readoutTag: `craft: ${s1.label.toLowerCase()}`,
        intensityPct, sectorLabel: s1.label, contextTags: cr.contextTags, sharedContext: cr.sharedContext,
        transformationSummary: r < 0.12 ? `Starting from ${origin.name}. Drag to switch cooking method` : cr.transformationSummary,
        whatStays: cr.whatStays, leaving: cr.leaving, arriving: cr.arriving, kept: cr.kept, relation: cr.relation,
      };
    },

    transformByCraftMatrix(originId, opts = {}) {
      const origin = getDish(originId);
      if (!origin) throw new Error(`Invalid originId=${originId}`);

      const lane = CRAFT_LANE_BY_ID.get(opts.craftId) || CRAFT_LANE_DEFS[1];
      const targetMinutes = Math.max(5, Math.min(360, Number(opts.targetMinutes) || 30));
      const vegOnly = Boolean(opts.vegetarianOnly || opts.vegOnly), limit = Math.max(1, opts.limit || 4);
      const originPoint = dishCraftPoint(originId), origSweet = dishIsSweet[originId], origCond = dishIsCondiment[originId], origVeg = dishVeg[originId] === 1;
      const origKitIdx = dishKit[originId], origMacroIdx = dishMacro[originId], origLin = dishLineage ? dishLineage[originId] : 255;
      const origCatRow = dishCategory[originId] * 15, oTM = dishTitleMeatMask[originId];
      const archRow = dishArch[originId] * nArch, origCourseRow = dishCourse[originId] << 2, oF = originId * 6;
      const o0 = flavors[oF], o1 = flavors[oF + 1], o2 = flavors[oF + 2], o3 = flavors[oF + 3], o4 = flavors[oF + 4], o5 = flavors[oF + 5];
      const steer = getOriginCache(originId), { soulDots, coreDots, origFold, origWords } = steer;
      const targetLaneIdx = lane.laneIdx, logT = Math.log1p(targetMinutes);
      const tolMin = Math.max(5, targetMinutes * 0.18), invTol = 1 / Math.max(1, tolMin - 3), invOut = 1 / Math.max(10, targetMinutes * 0.42);
      const ignoreThermal = targetLaneIdx === 0 || dishCraft[originId] === 0;
      const skipOrigin = !(originPoint.craftId === lane.id && Math.abs(originPoint.cookMinutes - targetMinutes) <= 5);
      const courseList = origSweet ? [3] : [0, 1, 2];

      const TOP_N = limit === 1 ? 1 : Math.min(TOP_CAP, Math.max(12, limit * 3));
      scratchTopVals.fill(-1e9, 0, TOP_N);
      const topSt = { minSlot: 0, minVal: -1e9, found: 0 };
      let scannedHits = 0;
      if (++_craftEpoch === 0) { _craftSeen.fill(0); _craftEpoch = 1; }
      const seenEp = _craftEpoch;

      function scoreCandidate(id, laneHint) {
        if ((skipOrigin && id === originId) || (vegOnly && dishVeg[id] !== 1) || _craftSeen[id] === seenEp) return;
        _craftSeen[id] = seenEp;
        const absDiff = Math.abs(dishCook[id] - targetMinutes);
        const timeFit = absDiff <= 3 ? 1.0 : absDiff <= tolMin ? (0.86 + 0.14 * (1 - (absDiff - 3) * invTol)) : Math.exp(-Math.abs(dishLogCook[id] - logT) * 2.6) * 0.78;
        const timePen = absDiff <= tolMin ? 0 : -0.58 * Math.min(2.0, (absDiff - tolMin) * invOut);
        const cProb = craftProbs ? craftProbs[id * 7 + targetLaneIdx] : (dishCraft[id] === targetLaneIdx ? 0.90 : CRAFT_AFF_LUT[dishCraft[id] * 7 + targetLaneIdx] * 0.45);
        const linArch = (origLin !== 255 && dishLineage[id] === origLin) ? 1.0 : ARCH_AFF_LUT[archRow + dishArch[id]];
        const vegGate = (!origSweet && origVeg) ? (dishVeg[id] === 1 ? 0.16 : -0.52) : 0;
        const catAff = CATEGORY_AFF_LUT[origCatRow + dishCategory[id]];
        const cheapBase = 0.48 * (0.46 * coreDots[id] + 0.12 * soulDots[id] + 0.14 * linArch)
          + (targetLaneIdx === 0 ? 0.06 : 0.18) * catAff
          + 0.18 * dishTitleAdj[id] + 0.34 * cProb + (dishCraft[id] === targetLaneIdx ? 0.24 : laneHint - 0.18)
          + 0.38 * timeFit + timePen + vegGate + (dishKit[id] === origKitIdx ? 0.06 : (origMacroIdx >= 0 && dishMacro[id] === origMacroIdx ? 0.03 : 0))
          + ((!origCond && dishIsCondiment[id]) ? -0.38 : 0) + (lane.id === 'fresh' ? 0 : COURSE_PEN_LUT[origCourseRow | dishCourse[id]] * 0.35);
        scannedHits++;
        // Exact branch-and-bound prune: max remaining (0.58 + 0.24 + 0.16*1.55 + 0.34 + 0.18 + 0.14 = 1.73)
        if (cheapBase + 1.76 <= topSt.minVal) return;

        const dF = id * 6, dFiery = flavors[dF + 1];
        const fDiff = Math.abs(o0 - flavors[dF]) + Math.abs(o1 - dFiery) + Math.abs(o2 - flavors[dF + 2])
          + Math.abs(o3 - flavors[dF + 3]) + Math.abs(o4 - flavors[dF + 4]) + Math.abs(o5 - flavors[dF + 5]);
        const dTM = dishTitleMeatMask[id];
        const pureMeatB = (oTM && (oTM & dTM) && !(dTM & ~oTM)) ? 0.24 : 0;
        const fieryGate = (!origSweet && o1 <= 0.18 && dFiery >= 0.36)
          ? -0.52 * (dFiery - 0.20)
          : (!origSweet && o1 >= 0.48 && dFiery <= 0.20)
            ? -0.26 * (o1 - dFiery)
            : 0;
        const sc = cheapBase + 0.58 * computeHeroProtAnchor(originId, id) + pureMeatB
          + 0.16 * (dishContext ? computeContextSim(originId, id, ignoreThermal) : 0)
          + 0.34 * (1 - fDiff * 0.16666667) + 0.18 * computeSpiceSim(originId, id) + fieryGate;
        if (sc > topSt.minVal) {
          if (skipOrigin && isSameNamedDish(origFold, origWords, id)) return;
          pushTopK(id, sc, TOP_N, topSt);
        }
      }

      const scanWin = (mult, minW) => {
        const w = Math.max(minW, Math.round(targetMinutes * mult)), loM = Math.max(0, targetMinutes - w), hiM = targetMinutes + w;
        for (const co of courseList) {
          const b = targetLaneIdx * 4 + co, arr = craftCourseDishes[b];
          if (!arr.length) continue;
          const lo = lowerBoundU16(craftCourseMins[b], loM), hi = lowerBoundU16(craftCourseMins[b], hiM + 1);
          for (let p = lo; p < hi; p++) scoreCandidate(arr[p], 0.0);
        }
      };

      scanWin(0.22, 7);
      if (scannedHits < Math.max(20, limit * 4)) scanWin(0.50, 20);
      if (origSweet || scannedHits < 55) {
        const pPool = steer.palatePool, kinCap = Math.min(origSweet ? 500 : 120, pPool.length);
        for (let p = 0; p < kinCap; p++) {
          const id = pPool[p];
          if (dishCraft[id] === targetLaneIdx || (craftProbs && craftProbs[id * 7 + targetLaneIdx] >= 0.35)) scoreCandidate(id, -0.06);
        }
      }
      if (topSt.found < Math.max(6, limit * 2)) for (const co of courseList) for (const id of craftCourseDishes[targetLaneIdx * 4 + co]) scoreCandidate(id, 0.0);
      if (topSt.found < limit) for (const co of courseList) for (const id of courseDishes[co]) scoreCandidate(id, -0.22);

      const picked = selectDiverseTop(collectTopK(TOP_N), limit);
      if (!picked.length) return emptyTransform('craft', origin);
      const priId = picked[0].did, priDish = getDish(priId);
      const priRel = buildRelation(originId, priId, null, false);
      const { flavorDeltas, addedProperties, reducedProperties } = computeFlavorDeltas(originId, priId);
      const addedM = techMask[priId] & ~techMask[originId], removedM = techMask[originId] & ~techMask[priId];
      const addedTechniques = [], removedTechniques = [];
      for (let t = 0; t < techniques.length; t++) {
        if (addedM & (1 << t)) addedTechniques.push(techniques[t]);
        if (removedM & (1 << t)) removedTechniques.push(techniques[t]);
      }

      return {
        origin, primary: { dish: priDish, relation: priRel },
        alternates: limit === 1 ? [] : picked.slice(1).map((c) => ({ dish: getDish(c.did), relation: buildRelation(originId, c.did, null, false) })),
        originPoint, targetPoint: { craftId: lane.id, craftLabel: lane.label, targetMinutes },
        timeDeltaMin: priDish.cookMinutes - origin.cookMinutes,
        methodShiftLabel: originPoint.craftId === lane.id ? `${formatDuration(origin.cookMinutes)} → ${formatDuration(priDish.cookMinutes)} ${lane.label}` : `${originPoint.craftLabel} → ${lane.label}`,
        addedTechniques, removedTechniques,
        contextTags: priDish.contextTags, sharedContext: getSharedContextNote(originId, priId),
        leaving: priRel.leaving, arriving: priRel.arriving, kept: priRel.kept, whatStays: priRel.whatStays, flavorDeltas, addedProperties, reducedProperties, transformationSummary: buildCraftSummary(originId, priId), relation: priRel,
      };
    },
  };

  return api;
}
