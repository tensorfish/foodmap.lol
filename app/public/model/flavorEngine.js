/**
 * Flavor Atlas — Zero-Dependency Browser Neural Inference Engine (V9 / V8)
 * Runs FlavorNet (FAL9 zero-copy int8 & FAL8 int6) 100% locally in <0.10 ms/frame
 * with zero cloud calls and zero external dependencies.
 */

const FLAVOR_KEYS = ['rich', 'fiery', 'bright', 'savory', 'aromatic', 'sweet'];

// Canonical 24 culinary archetype IDs (matches FAL9/DSH9 atlas.archetypes)
const CANONICAL_ARCHETYPES = [
  'dumpling',
  'noodle_soup',
  'stir_fry_noodle',
  'dry_pasta',
  'rich_curry_stew',
  'clear_soup_broth',
  'rice_pilaf_biryani',
  'grilled_skewer_bbq',
  'roasted_meat_poultry',
  'fried_crispy_cutlet',
  'flatbread_pizza',
  'stuffed_pastry_pie',
  'raw_cured_ceviche',
  'fresh_salad_slaw',
  'dip_mezze_spread',
  'porridge_congee',
  'braised_legume_dal',
  'seafood_stew_roast',
  'egg_savory_pancake',
  'taco_wrap_roll',
  'sweet_cake_tart',
  'sweet_fried_pastry',
  'chilled_custard_pudding',
  'cookie_confection',
];

// --- Math helpers ---

function gelu(x) {
  // Fast sigmoid-GELU approximation (max err < 0.01, ~3x faster than tanh in V8)
  return x / (1.0 + Math.exp(-1.702 * x));
}

function sigmoid(x) {
  if (x >= 0) return 1.0 / (1.0 + Math.exp(-x));
  const z = Math.exp(x);
  return z / (1.0 + z);
}

function haversineKm(lat1, lon1, lat2, lon2) {
  const rad = 0.017453292519943295;
  const dLat = (lat2 - lat1) * rad;
  const dLon = (lon2 - lon1) * rad;
  const s1 = Math.sin(dLat * 0.5);
  const s2 = Math.sin(dLon * 0.5);
  const a = s1 * s1 + Math.cos(lat1 * rad) * Math.cos(lat2 * rad) * s2 * s2;
  return Math.round(6371.0 * 2.0 * Math.atan2(Math.sqrt(a), Math.sqrt(Math.max(0, 1.0 - a))));
}

function align4(off) {
  return (off + 3) & ~3;
}

function unpackInt6ToInt8(bytes, count) {
  const out = new Int8Array(count);
  const full = count >> 2;
  let p = 0;
  let o = 0;
  for (let g = 0; g < full; g++) {
    const b0 = bytes[p++];
    const b1 = bytes[p++];
    const b2 = bytes[p++];
    out[o++] = (b0 & 0x3f) - 32;
    out[o++] = (((b0 >> 6) | ((b1 & 0x0f) << 2)) & 0x3f) - 32;
    out[o++] = (((b1 >> 4) | ((b2 & 0x03) << 4)) & 0x3f) - 32;
    out[o++] = ((b2 >> 2) & 0x3f) - 32;
  }
  const rem = count & 3;
  if (rem > 0) {
    const b0 = bytes[p++] || 0;
    const b1 = bytes[p++] || 0;
    const b2 = bytes[p++] || 0;
    if (o < count) out[o++] = (b0 & 0x3f) - 32;
    if (o < count) out[o++] = (((b0 >> 6) | ((b1 & 0x0f) << 2)) & 0x3f) - 32;
    if (o < count) out[o++] = (((b1 >> 4) | ((b2 & 0x03) << 4)) & 0x3f) - 32;
  }
  return out;
}

// --- Binary parsers (FAL9/DSH9 zero-copy int8 + FAL8/DSH8 int6) ---

function readLinearBlockInt8(buf, off, outDim, inDim) {
  const wLen = outDim * inDim;
  const w = new Int8Array(buf, off, wLen);
  off = align4(off + wLen);
  const scales = new Float32Array(buf, off, outDim);
  off += outDim * 4;
  const bias = new Float32Array(buf, off, outDim);
  off += outDim * 4;
  return { layer: { outDim, inDim, w, scales, bias }, off };
}

function readLinearBlockInt6(buf, off, outDim, inDim) {
  const wLen = outDim * inDim;
  const packedBytes = ((wLen + 3) >> 2) * 3;
  const w = unpackInt6ToInt8(new Uint8Array(buf, off, packedBytes), wLen);
  off = align4(off + packedBytes);
  const scales = new Float32Array(buf, off, outDim);
  off += outDim * 4;
  const bias = new Float32Array(buf, off, outDim);
  off += outDim * 4;
  return { layer: { outDim, inDim, w, scales, bias }, off };
}

function skipLinearBlockInt6(off, outDim, inDim) {
  const wLen = outDim * inDim;
  const packedBytes = ((wLen + 3) >> 2) * 3;
  off = align4(off + packedBytes);
  return off + outDim * 8;
}

function parseWeightsBin(buf) {
  const magic = new Uint32Array(buf, 0, 1)[0];

  // FAL9 (0x394C4146): Zero-copy symmetric per-row int8 + archetype/course/craft heads
  if (magic === 0x394c4146) {
    const hdr = new Uint32Array(buf, 0, 12);
    const version = hdr[1] || 9;
    const dIn = hdr[2];
    const dStruct = hdr[3];
    const dHidden = hdr[4];
    const dSoul = hdr[5];
    const nKitchens = hdr[6];
    const nFlavor = hdr[7];
    const nIng = hdr[8] || 1024;
    const embDim = hdr[9] || 32;
    const nArchetypes = hdr[10] || 24;

    let off = 48;
    let r;
    r = readLinearBlockInt8(buf, off, dHidden, dIn); off = r.off; // enc1
    off += dHidden * 8; // enc_ln gamma + beta
    for (let b = 0; b < 2; b++) {
      off += dHidden * 8; // res ln gamma + beta
      r = readLinearBlockInt8(buf, off, dHidden, dHidden); off = r.off; // gate
      r = readLinearBlockInt8(buf, off, dHidden, dHidden); off = r.off; // val
      r = readLinearBlockInt8(buf, off, dHidden, dHidden); off = r.off; // proj
    }
    r = readLinearBlockInt8(buf, off, dSoul, dHidden); off = r.off; // soulHead
    r = readLinearBlockInt8(buf, off, nKitchens, dHidden); off = r.off; // kitHead
    r = readLinearBlockInt8(buf, off, nFlavor, dSoul); off = r.off; // flavorHead
    r = readLinearBlockInt8(buf, off, nArchetypes, dSoul); const archetypeHead = r.layer; off = r.off;
    r = readLinearBlockInt8(buf, off, 4, dSoul); const courseHead = r.layer; off = r.off;
    r = readLinearBlockInt8(buf, off, 7, dSoul); const craftHead = r.layer; off = r.off;

    const kitchenEmb = new Float32Array(buf, off, nKitchens * embDim);
    off += nKitchens * embDim * 4;

    r = readLinearBlockInt8(buf, off, dHidden, dSoul + embDim); const dec1 = r.layer; off = r.off;
    r = readLinearBlockInt8(buf, off, dStruct, dHidden); const dec2 = r.layer; off = r.off;

    const idf = new Float32Array(buf, off, dStruct);
    off += dStruct * 4;

    const ksCount = nKitchens * nIng;
    const ksQ = new Int8Array(buf, off, ksCount);
    off = align4(off + ksCount);
    const ksRowScales = new Float32Array(buf, off, nKitchens);

    return {
      version, dIn, dStruct, dHidden, dSoul, nKitchens, nFlavor, nIng, embDim, nArchetypes,
      archetypeHead, courseHead, craftHead,
      kitchenEmb, dec1, dec2, idf, ksRowScales, ksQ,
    };
  }

  // FAL8 (0x384C4146): int6 bit-packed (skip unused encoder weights for fast load!)
  if (magic === 0x384c4146) {
    const hdr = new Uint32Array(buf, 0, 9);
    const version = hdr[1] || 8;
    const dIn = hdr[2];
    const dStruct = hdr[3];
    const dHidden = hdr[4];
    const dSoul = hdr[5];
    const nKitchens = hdr[6];
    const nFlavor = hdr[7];
    const nIng = hdr[8] || 1024;
    const embDim = 32;

    let off = 36;
    off = skipLinearBlockInt6(off, dHidden, dIn); // enc1
    off += dHidden * 8; // enc_ln
    for (let b = 0; b < 2; b++) {
      off += dHidden * 8; // res ln
      off = skipLinearBlockInt6(off, dHidden, dHidden); // gate
      off = skipLinearBlockInt6(off, dHidden, dHidden); // val
      off = skipLinearBlockInt6(off, dHidden, dHidden); // proj
    }
    off = skipLinearBlockInt6(off, dSoul, dHidden); // soulHead
    off = skipLinearBlockInt6(off, nKitchens, dHidden); // kitHead
    off = skipLinearBlockInt6(off, nFlavor, dSoul); // flavorHead

    const kitchenEmb = new Float32Array(buf, off, nKitchens * embDim);
    off += nKitchens * embDim * 4;

    let r;
    r = readLinearBlockInt6(buf, off, dHidden, dSoul + embDim); const dec1 = r.layer; off = r.off;
    r = readLinearBlockInt6(buf, off, dStruct, dHidden); const dec2 = r.layer; off = r.off;

    const idf = new Float32Array(buf, off, dStruct);
    off += dStruct * 4;

    const ksCount = nKitchens * nIng;
    const ksPackedBytes = ((ksCount + 3) >> 2) * 3;
    const ksQ = unpackInt6ToInt8(new Uint8Array(buf, off, ksPackedBytes), ksCount);
    off = align4(off + ksPackedBytes);
    const ksRowScales = new Float32Array(buf, off, nKitchens);

    return {
      version, dIn, dStruct, dHidden, dSoul, nKitchens, nFlavor, nIng, embDim, nArchetypes: 0,
      archetypeHead: null, courseHead: null, craftHead: null,
      kitchenEmb, dec1, dec2, idf, ksRowScales, ksQ,
    };
  }

  throw new Error(`Unsupported weights.bin header: 0x${magic.toString(16)} (expected FAL9 or FAL8)`);
}

function parseDishesBin(buf, ctxDimHint = 20) {
  const magic = new Uint32Array(buf, 0, 1)[0];
  let nDishes, dSoul, nFlavor, nArchetypes = 0;
  let zQ, zScales, flavQ, archetype = null, regSpec = null, ctxQ = null, dishLineage = null;
  let ctxDim = 0;

  if (magic === 0x39485344) {
    // DSH9: zero-copy int8 + archetype + regSpec (+ optional ctx[N * ctxDim] when flags & 2, + optional lineage[N] when flags & 4)
    const hdr = new Uint32Array(buf, 0, 6);
    nDishes = hdr[1];
    dSoul = hdr[2];
    nFlavor = hdr[3];
    nArchetypes = hdr[4] || 24;
    const flags = hdr[5] || 0;
    let off = 24;
    const totalEl = nDishes * dSoul;
    zQ = new Int8Array(buf, off, totalEl);
    off = align4(off + totalEl);
    zScales = new Float32Array(buf, off, nDishes);
    off += nDishes * 4;
    flavQ = new Uint8Array(buf, off, nDishes * nFlavor);
    off = align4(off + nDishes * nFlavor);
    archetype = new Uint8Array(buf, off, nDishes);
    off = align4(off + nDishes);
    regSpec = new Uint8Array(buf, off, nDishes);
    off = align4(off + nDishes);
    if ((flags & 2) !== 0) {
      const wantDim = ctxDimHint > 0 ? ctxDimHint : 20;
      if (off + nDishes * wantDim <= buf.byteLength) {
        ctxDim = wantDim;
        ctxQ = new Uint8Array(buf, off, nDishes * ctxDim);
        off = align4(off + nDishes * ctxDim);
      } else if (wantDim !== 12 && off + nDishes * 12 <= buf.byteLength) {
        ctxDim = 12;
        ctxQ = new Uint8Array(buf, off, nDishes * 12);
        off = align4(off + nDishes * 12);
      }
    }
    if ((flags & 4) !== 0 && off + nDishes <= buf.byteLength) {
      dishLineage = new Uint8Array(buf, off, nDishes);
    }
  } else if (magic === 0x38485344) {
    // DSH8: int6 bit-packed
    const hdr = new Uint32Array(buf, 0, 4);
    nDishes = hdr[1];
    dSoul = hdr[2];
    nFlavor = hdr[3];
    let off = 16;
    const totalEl = nDishes * dSoul;
    const packedBytes = ((totalEl + 3) >> 2) * 3;
    zQ = unpackInt6ToInt8(new Uint8Array(buf, off, packedBytes), totalEl);
    off = align4(off + packedBytes);
    zScales = new Float32Array(buf, off, nDishes);
    off += nDishes * 4;
    flavQ = new Uint8Array(buf, off, nDishes * nFlavor);
  } else {
    throw new Error(`Unsupported dishes.bin header: 0x${magic.toString(16)} (expected DSH9 or DSH8)`);
  }

  // Pre-unpack z_soul once into a single contiguous, L2-normalized Float32Array
  const zSoul = new Float32Array(nDishes * dSoul);
  for (let i = 0; i < nDishes; i++) {
    const sc = zScales[i];
    const base = i * dSoul;
    let normSq = 0;
    for (let j = 0; j < dSoul; j++) {
      const v = zQ[base + j] * sc;
      zSoul[base + j] = v;
      normSq += v * v;
    }
    if (normSq > 1e-12) {
      const inv = 1.0 / Math.sqrt(normSq);
      for (let j = 0; j < dSoul; j++) zSoul[base + j] *= inv;
    }
  }

  // Pre-unpack flavor once into contiguous Float32Array[N * 6]
  const flavors = new Float32Array(nDishes * nFlavor);
  const inv255 = 1.0 / 255.0;
  for (let i = 0; i < flavQ.length; i++) flavors[i] = flavQ[i] * inv255;

  // Pre-unpack recipe-book context/history vector into contiguous Float32Array[N * ctxDim] when present
  let dishContext = null;
  if (ctxQ && ctxDim > 0) {
    dishContext = new Float32Array(nDishes * ctxDim);
    for (let i = 0; i < ctxQ.length; i++) dishContext[i] = ctxQ[i] * inv255;
  }

  return { nDishes, dSoul, nFlavor, nArchetypes, zSoul, flavors, archetype, regSpec, dishContext, ctxDim, dishLineage };
}

// --- Fast 4x-unrolled int8 matmul primitive ---

function linearSingleRowSigmoidInt8(layer, x, rowIdx) {
  const { inDim, w, scales, bias } = layer;
  const rowOff = rowIdx * inDim;
  const lim4 = inDim & ~3;
  let acc = 0.0;
  let i = 0;
  for (; i < lim4; i += 4) {
    acc +=
      w[rowOff + i] * x[i] +
      w[rowOff + i + 1] * x[i + 1] +
      w[rowOff + i + 2] * x[i + 2] +
      w[rowOff + i + 3] * x[i + 3];
  }
  for (; i < inDim; i++) acc += w[rowOff + i] * x[i];
  return sigmoid(acc * scales[rowIdx] + bias[rowIdx]);
}

// --- Asset loader (fetch in browser, fs in Node) ---

async function fetchWithProgress(url, fallbackBytes, onChunk) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed loading ${url} (HTTP ${res.status})`);
  const rawHeader = Number(res.headers.get('x-raw-length'));
  const clHeader = Number(res.headers.get('content-length'));
  const isEncoded = Boolean(res.headers.get('content-encoding'));
  const expectedBytes = rawHeader > 0 ? rawHeader : (!isEncoded && clHeader > 0 ? clHeader : fallbackBytes);

  if (onChunk) onChunk(0, expectedBytes);

  if (res.body && typeof res.body.getReader === 'function') {
    const reader = res.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      if (onChunk) onChunk(received, Math.max(expectedBytes, received));
    }
    const merged = new Uint8Array(received);
    let offset = 0;
    for (let i = 0; i < chunks.length; i++) {
      merged.set(chunks[i], offset);
      offset += chunks[i].byteLength;
    }
    if (onChunk) onChunk(received, received);
    return merged.buffer;
  }

  const ab = await res.arrayBuffer();
  if (onChunk) onChunk(ab.byteLength, ab.byteLength);
  return ab;
}

async function loadBinaryAndJson(baseUrl, onProgress) {
  const cleanBase = baseUrl.replace(/\/+$/, '');
  const isNodeLocal =
    typeof process !== 'undefined' &&
    process.versions &&
    process.versions.node &&
    !/^https?:\/\//i.test(cleanBase);

  if (isNodeLocal) {
    const fs = await import('node:fs/promises');
    const path = await import('node:path');
    const dir = cleanBase.startsWith('file://') ? new URL(cleanBase).pathname : cleanBase;
    const [wBuf, dBuf, aTxt] = await Promise.all([
      fs.readFile(path.join(dir, 'weights.bin')),
      fs.readFile(path.join(dir, 'dishes.bin')),
      fs.readFile(path.join(dir, 'atlas.json'), 'utf8'),
    ]);
    const toAB = (b) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
    let jsBytes = 0;
    try {
      const st = await fs.stat(path.join(dir, 'flavorEngine.js'));
      jsBytes = st.size;
    } catch {}
    const total = wBuf.byteLength + dBuf.byteLength + Buffer.byteLength(aTxt, 'utf8');
    if (onProgress) {
      onProgress({ progress: 1, loadedBytes: total, totalBytes: total, stage: 'ready', label: 'Ready to explore' });
    }
    return { wAB: toAB(wBuf), dAB: toAB(dBuf), atlas: JSON.parse(aTxt), bundleBytes: total + jsBytes };
  }

  const assets = [
    { key: 'atlas', url: `${cleanBase}/atlas.json?v=11.24`, fallback: 3500000 },
    { key: 'weights', url: `${cleanBase}/weights.bin?v=11.24`, fallback: 2550000 },
    { key: 'dishes', url: `${cleanBase}/dishes.bin?v=11.24`, fallback: 2150000 },
  ];
  const state = assets.map((a) => ({ loaded: 0, total: a.fallback }));

  function emitDownloadProgress() {
    if (!onProgress) return;
    let loadedBytes = 0;
    let totalBytes = 0;
    for (let i = 0; i < state.length; i++) {
      loadedBytes += state[i].loaded;
      totalBytes += state[i].total;
    }
    const rawFrac = totalBytes > 0 ? Math.min(1, loadedBytes / totalBytes) : 0;
    const label =
      rawFrac < 0.35
        ? 'Gathering authentic world dishes…'
        : rawFrac < 0.78
          ? 'Awakening regional kitchens…'
          : 'Warming the tasting lantern…';
    onProgress({ progress: rawFrac * 0.9, loadedBytes, totalBytes, stage: 'downloading', label });
  }

  emitDownloadProgress();

  const [aAB, wAB, dAB] = await Promise.all(
    assets.map((asset, idx) =>
      fetchWithProgress(asset.url, asset.fallback, (loaded, total) => {
        state[idx].loaded = loaded;
        state[idx].total = total;
        emitDownloadProgress();
      }),
    ),
  );

  const totalBytes = aAB.byteLength + wAB.byteLength + dAB.byteLength;
  if (onProgress) {
    onProgress({ progress: 0.94, loadedBytes: totalBytes, totalBytes, stage: 'preparing', label: 'Arranging the taste field…' });
  }

  const aTxt = new TextDecoder('utf-8').decode(new Uint8Array(aAB));
  return { wAB, dAB, atlas: JSON.parse(aTxt), bundleBytes: totalBytes + 52000 };
}

// --- Static Affinity Lookup Tables (flat Float32Arrays for 1-cycle indexing) ---

const FORMAT_AFF_LUT = new Float32Array(256);
{
  const bridges = {
    0: { 10: 0.68, 9: 0.50, 14: 0.38, 1: 0.25 },
    1: { 2: 0.45, 0: 0.36, 10: 0.32 },
    2: { 1: 0.42, 9: 0.36, 3: 0.25 },
    3: { 0: 0.32, 9: 0.35, 2: 0.25 },
    4: { 7: 0.62, 5: 0.52, 6: 0.40, 9: 0.32 },
    5: { 4: 0.55, 14: 0.40, 6: 0.32 },
    6: { 4: 0.42, 8: 0.35, 5: 0.32 },
    7: { 4: 0.58, 10: 0.52, 9: 0.44, 8: 0.36 },
    8: { 9: 0.58, 7: 0.42, 6: 0.32, 0: 0.28 },
    9: { 0: 0.50, 8: 0.54, 7: 0.45, 10: 0.38 },
    10: { 0: 0.68, 7: 0.52, 14: 0.46, 9: 0.35 },
    11: { 12: 0.58 },
    12: { 11: 0.58, 5: 0.26 },
    13: { 14: 0.38, 5: 0.32, 0: 0.24 },
    14: { 10: 0.46, 0: 0.38, 5: 0.35 },
    15: {},
  };
  for (let i = 0; i < 16; i++) {
    FORMAT_AFF_LUT[(i << 4) | i] = 1.0;
    const row = bridges[i];
    if (row) {
      for (const [k, v] of Object.entries(row)) FORMAT_AFF_LUT[(i << 4) | Number(k)] = v;
    }
  }
}

const BASE_AFF_LUT = new Float32Array(64);
{
  const bridges = {
    0: { 2: 0.30, 1: 0.26 },
    1: { 2: 0.55, 0: 0.30 },
    2: { 1: 0.55, 0: 0.35 },
    3: { 0: 0.14 },
    4: { 5: 0.56, 6: 0.28 },
    5: { 4: 0.56, 6: 0.32 },
    6: { 4: 0.34, 5: 0.30 },
    7: {},
  };
  for (let i = 0; i < 8; i++) {
    BASE_AFF_LUT[(i << 3) | i] = 1.0;
    const row = bridges[i];
    if (row) {
      for (const [k, v] of Object.entries(row)) BASE_AFF_LUT[(i << 3) | Number(k)] = v;
    }
  }
}

// Strict course coherence penalties: [origCourse * 4 + destCourse]
// Courses: 0=Savory Main, 1=Bowl & Soup, 2=Fresh & Small Plate, 3=Sweet & Bakery
const COURSE_PEN_LUT = new Float32Array([
  // orig = 0 (Savory Main)
  0.00, -0.05, -0.18, -0.75,
  // orig = 1 (Bowl & Soup)
  -0.06, 0.00, -0.16, -0.75,
  // orig = 2 (Fresh & Small Plate)
  -0.16, -0.14, 0.00, -0.75,
  // orig = 3 (Sweet & Bakery)
  -0.75, -0.75, -0.75, 0.00,
]);

// 24-family culinary archetype affinities keyed by semantic archetype ID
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

function buildArchetypeLut(archetypeIds) {
  const n = archetypeIds.length;
  const idToIdx = new Map();
  for (let i = 0; i < n; i++) idToIdx.set(archetypeIds[i], i);
  const lut = new Float32Array(n * n);
  for (let i = 0; i < n; i++) {
    lut[i * n + i] = 1.0;
    const row = ARCHETYPE_BRIDGES[archetypeIds[i]];
    if (!row) continue;
    for (const [k, v] of Object.entries(row)) {
      const j = idToIdx.get(k);
      if (j !== undefined) lut[i * n + j] = v;
    }
  }
  return { lut, idToIdx, n };
}

// Fast V8 fallback archetype classifier (only runs on DSH8 where dishes.bin lacks archetype[])
const RE_DUMPLING = /\b(dumpling|gyoza|momo|pierogi|ravioli|tortellini|mandu|wonton|baozi|xiao long bao|khinkali|pelmeni|vareniki|manti|samosa|empanada|gnocchi|dim sum|siu mai|har gow)\b/;
const RE_NOODLE_SOUP = /\b(ramen|pho|laksa|udon|soba|bun bo|khao soi|soto mie|mohinga|thukpa|noodle soup|beef noodle|lanzhou|dan dan|mi quang|cao lau)\b/;
const RE_PASTA = /\b(spaghetti|penne|rigatoni|tagliatelle|fettuccine|linguine|lasagna|macaroni|carbonara|bolognese|cacio e pepe|pesto|amatriciana|pasta|orzo|bucatini|orecchiette)\b/;
const RE_FLATBREAD = /\b(pizza|pide|lahmacun|focaccia|flatbread|naan|paratha|roti|dosa|khachapuri|manakish|flammkuchen|okonomiyaki|injera|pupusa|arepa|quesadilla|gozleme)\b/;
const RE_STUFFED_PIE = /\b(pie|tart|quiche|borek|burek|spanakopita|pastilla|pasty|calzone|stromboli|pirozhki|knish|handvo|galette|pot pie|tourtiere|empanada)\b/;
const RE_WRAP = /\b(taco|burrito|wrap|kathi|frankie|shawarma|doner|gyro|souvlaki|banh mi|sandwich|burger|roll|fajita|enchilada|tostada|nachos?|kebab roll|sub|hoagie|cheesesteak|po'?boy)\b/;
const RE_RICE = /\b(rice|biryani|pilaf|pulao|plov|paella|risotto|jollof|fried rice|nasi|bibimbap|donburi|kabsa|mandi|khichdi|arroz|jambalaya|congee|porridge)\b/;
const RE_PORRIDGE = /\b(congee|porridge|jook|okay[au]|gruel|polenta|grits|oatmeal|kasha|kulesh|haleem|ugali|fufu|khichdi)\b/;
const RE_DAL = /\b(dal|daal|dahl|lentil|chickpea|chana|rajma|ful medames|cassoulet|feijoada|chili|chilli|bean stew|baked bean|fasolada|rib?ollita|pasta e fagioli)\b/;
const RE_CEVICHE = /\b(ceviche|tiradito|aguachile|tartare|carpaccio|crudo|sashimi|poke|kinilaw|poisson cru|gravlax|koi pla)\b/;
const RE_CUSTARD = /\b(tiramisu|creme brulee|flan|panna cotta|pudding|custard|mousse|gelato|ice cream|sorbet|kulfi|kheer|payasam|tres leches|cheesecake|purin|mango sticky|halwa|halva)\b/;
const RE_FRIED_SWEET = /\b(churro|donut|doughnut|beignet|gulab jamun|jalebi|loukoumades|malasada|cannoli|zeppole|fritter|funnel cake|syrniki|paczki|bunuelo)\b/;
const RE_COOKIE = /\b(cookie|biscuit|brownie|blondie|macaron|barfi|laddu|laddoo|baklava|fudge|truffle|shortbread|alfajor|biscotti|brigadeiro|mochi|candy|confection)\b/;
const RE_EGG_PANCAKE = /\b(omelet|omelette|frittata|shakshuka|tamagoyaki|crepe|pancake|blini|blinchiki|dosa|uttapam|scallion pancake|pajeon|jeo?n|tortilla espanola|quiche)\b/;
const RE_SOUP = /\b(soup|broth|borscht|ukha|solyanka|goulash|pozole|menudo|gumbo|chowder|bisque|bouillabaisse|tom yum|tom kha|sinigang|soto|miso soup|minestrone|gazpacho|lohikeitto|caldo|sopa|harira|avgolemono)\b/;
const RE_CONDIMENT_TITLE = /\b(spread|dip|dressing|sauce|chutney|salsa|relish|jam|paste|condiment|gravy|aioli|pesto|hummus|tzatziki|guacamole|tapenade|raita|sambal|chimichurri)\b/;
const RE_CONDIMENT_END = /\b(spread|dip|dressing|sauce|chutney|salsa|relish|jam|condiment|aioli|tapenade|raita|sambal|chimichurri)\s*$/;
const RE_MAIN_OVERRIDE = /\b(chicken|beef|pork|lamb|duck|salmon|fish|shrimp|prawn|noodle|pasta|spaghetti|rice|curry|stew|soup|burger|taco|wrap|pizza|pie|cake|steak|ribs|wings|cutlet|bento|bowl|biryani|ramen)\b/;

function inferV8Archetype(nameLow, fmt, base, course, archIdToIdx) {
  const idx = (id) => archIdToIdx.get(id) ?? 4;
  if (course === 3 || fmt === 15 || base === 7) {
    if (RE_CUSTARD.test(nameLow)) return idx('chilled_custard_pudding');
    if (RE_FRIED_SWEET.test(nameLow)) return idx('sweet_fried_pastry');
    if (RE_COOKIE.test(nameLow)) return idx('cookie_confection');
    return idx('sweet_cake_tart');
  }
  if (RE_DUMPLING.test(nameLow)) return idx('dumpling');
  if (RE_NOODLE_SOUP.test(nameLow)) return idx('noodle_soup');
  if (RE_CEVICHE.test(nameLow)) return idx('raw_cured_ceviche');
  if (RE_PORRIDGE.test(nameLow)) return idx('porridge_congee');
  if (RE_FLATBREAD.test(nameLow)) return idx('flatbread_pizza');
  if (RE_WRAP.test(nameLow)) return idx('taco_wrap_roll');
  if (RE_STUFFED_PIE.test(nameLow)) return idx('stuffed_pastry_pie');
  if (RE_PASTA.test(nameLow)) return idx('dry_pasta');
  if (RE_EGG_PANCAKE.test(nameLow)) return idx('egg_savory_pancake');
  if (RE_SOUP.test(nameLow)) return idx('clear_soup_broth');
  if (RE_RICE.test(nameLow)) return idx('rice_pilaf_biryani');
  if (RE_DAL.test(nameLow)) return idx('braised_legume_dal');

  switch (fmt) {
    case 0: return base === 3 ? idx('seafood_stew_roast') : idx('rich_curry_stew');
    case 1: return idx('clear_soup_broth');
    case 2: return idx('stir_fry_noodle');
    case 3: return idx('rice_pilaf_biryani');
    case 4: return idx('taco_wrap_roll');
    case 5: return idx('flatbread_pizza');
    case 6: return idx('dumpling');
    case 7: return idx('grilled_skewer_bbq');
    case 8: return idx('fried_crispy_cutlet');
    case 9: return base === 3 ? idx('seafood_stew_roast') : idx('roasted_meat_poultry');
    case 10: return base === 3 ? idx('seafood_stew_roast') : idx('rich_curry_stew');
    case 11: return base === 3 ? idx('raw_cured_ceviche') : idx('fresh_salad_slaw');
    case 12: return idx('dip_mezze_spread');
    case 13: return idx('egg_savory_pancake');
    case 14: return idx('stuffed_pastry_pie');
    default: return idx('rich_curry_stew');
  }
}

// --- Neutral / Noise Ingredient Filter & Role Inference for Swaps ---

const NEUTRAL_SWAP_SET = new Set([
  'salt', 'kosher salt', 'sea salt', 'table salt', 'fine salt', 'salt pepper', 'salt and pepper',
  'sale', 'sale fino', 'sale grosso', 'sel', 'salz', 'tuz', 'ka tuz', 'sol', 'sal',
  'water', 'ice', 'ice water', 'warm water', 'boiling water', 'agua', 'acqua', 'eau', 'su',
  'oil', 'vegetable oil', 'canola oil', 'cooking oil', 'neutral oil', 'sunflower oil', 'corn oil', 'peanut oil', 'rapeseed oil', 'aceite', 'sivi yag',
  'pepper', 'black pepper', 'white pepper', 'ground black pepper', 'cracked black pepper', 'pepe', 'pepe nero', 'karabiber',
  'flour', 'all purpose flour', 'wheat flour', 'plain flour', 'cornstarch', 'corn starch', 'starch', 'farina', 'un',
  'sugar', 'white sugar', 'granulated sugar', 'caster sugar', 'zucchero', 'seker',
  'baking powder', 'baking soda', 'yeast',
  'egg', 'eggs', 'onion', 'yellow onion', 'white onion', 'garlic',
  'broth', 'stock', 'chicken broth', 'chicken stock', 'beef broth', 'beef stock', 'vegetable broth', 'vegetable stock',
]);

const NOISE_ING_RE = /^(de |del |la |el |al |sal |con |en |y |a |un |una |du |des |au |aux |di |da |in |to |of |or |and |ka |qb |barda )|\b(taste|optional|divided|chopped|minced|sliced|diced|freshly|ground|powdered|tuz|sale fino|barda su)\b/i;

// V8 fallback role classifier matching V9 atlas.ingRoles:
// 0=pantry/neutral, 1=protein, 2=aromatic/herb, 3=spice/chile, 4=acid/citrus, 5=umami/ferment, 6=fat/dairy, 7=starch/veg/sweet
const RE_ROLE_SPICE = /\b(masala|chili|chile|chilli|peppercorn|paprika|cumin|coriander|turmeric|cardamom|cinnamon|clove|nutmeg|saffron|anise|fenugreek|sumac|za'atar|baharat|berbere|ras el hanout|curry|cayenne|chipotle|jalapeno|habanero|serrano|ancho|guajillo|gochugaru|aleppo|sichuan|five spice|allspice|mustard seed|fennel seed|caraway|asafoetida|amchur|annatto|achiote|harissa|shichimi|togarashi|juniper|wasabi|horseradish|aji)\b/;
const RE_ROLE_AROMATIC = /\b(ginger|galangal|lemongrass|basil|cilantro|parsley|mint|dill|thyme|rosemary|oregano|sage|tarragon|chive|scallion|shallot|leek|kaffir|curry leaf|pandan|shiso|epazote|bay leaf|marjoram|chervil|fennel|celery|garlic|onion|truffle|rosewater|orange blossom|vanilla)\b/;
const RE_ROLE_UMAMI = /\b(soy sauce|fish sauce|oyster sauce|miso|gochujang|doenjang|doubanjiang|hoisin|teriyaki|tamari|dashi|kombu|bonito|katsuobushi|anchovy|shrimp paste|belacan|terasi|worcestershire|marmite|kimchi|sauerkraut|black bean|fermented|nori|seaweed|mushroom|shiitake|porcini|parmesan|pecorino|kecap manis|shaoxing|sake|mirin|tomato paste|sun dried tomato|caper|olive)\b/;
const RE_ROLE_ACID = /\b(lime|lemon|yuzu|vinegar|tamarind|pomegranate|sumac|citric|orange|grapefruit|verjuice|wine|sherry|cider|amchur|asam|calamansi|sour|pickle|buttermilk|yogurt)\b/;
const RE_ROLE_FAT = /\b(butter|ghee|cream|coconut milk|coconut cream|olive oil|sesame oil|palm oil|lard|schmaltz|duck fat|tallow|cheese|mozzarella|cheddar|feta|ricotta|mascarpone|paneer|halloumi|brie|gruyere|gouda|sour cream|creme fraiche|mayonnaise|tahini|peanut butter|avocado)\b/;
const RE_ROLE_PROTEIN = /\b(chicken|beef|pork|lamb|mutton|duck|turkey|veal|venison|goat|bacon|ham|sausage|chorizo|salami|prosciutto|shrimp|prawn|crab|lobster|clam|mussel|oyster|squid|octopus|scallop|salmon|tuna|cod|halibut|trout|sardine|mackerel|herring|sturgeon|fish|tofu|tempeh|seitan|egg|lentil|chickpea|bean)\b/;

function inferIngredientRole(name, isNeutral) {
  if (isNeutral) return 0;
  if (RE_ROLE_SPICE.test(name)) return 3;
  if (RE_ROLE_UMAMI.test(name)) return 5;
  if (RE_ROLE_AROMATIC.test(name)) return 2;
  if (RE_ROLE_ACID.test(name)) return 4;
  if (RE_ROLE_FAT.test(name)) return 6;
  if (RE_ROLE_PROTEIN.test(name)) return 1;
  return 7;
}

// Role priority bonus for meaningful culinary swaps (spices/umami/aromatics/acid/fat shine over plain veg/starch)
const ROLE_SWAP_BONUS = new Float32Array([
  -1.50, // 0: neutral/pantry
  0.10,  // 1: protein
  0.44,  // 2: aromatic/herb
  0.54,  // 3: spice/chile
  0.42,  // 4: acid/citrus
  0.52,  // 5: umami/ferment
  0.38,  // 6: fat/dairy
  0.04,  // 7: starch/veg/sweet
]);

const TITLE_STOP = new Set([
  'with', 'and', 'in', 'the', 'of', 'a', 'an', 'style', 'dish', 'sauce', 'recipe',
  'chicken', 'beef', 'pork', 'tofu', 'rice', 'noodles', 'pasta', 'soup', 'curry', 'salad',
]);

function titleWordsSet(nameLow) {
  const out = new Set();
  const parts = nameLow.replace(/[^a-z\s]/g, ' ').split(/\s+/);
  for (let i = 0; i < parts.length; i++) {
    const w = parts[i];
    if (w.length >= 3 && !TITLE_STOP.has(w)) out.add(w);
  }
  return out;
}

function popcount32(v) {
  v = v - ((v >>> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

// --- Concrete Primary Protein & Visual Carrier Classifiers (Innate Culinary Kinship) ---
const RE_SEASONING_ONLY = /\b(broth|stock|sauce|paste|oil|fat|lard|schmaltz|tallow|powder|bouillon|seasoning|extract|essence|dripping|worcestershire|dashi|bonito|katsuobushi|nam pla|nuoc mam|belacan|terasi|dried shrimp|anchovy|anchovies|fish cake|goat cheese|chevre|clam juice|shrimp flavor)\b/;

function foldAscii(str) {
  return String(str || '')
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/ı/g, 'i')
    .replace(/ł/g, 'l')
    .replace(/ø/g, 'o')
    .replace(/æ/g, 'ae')
    .replace(/œ/g, 'oe')
    .replace(/ß/g, 'ss');
}

const PROTEIN_PATTERNS = [
  { bit: 1 << 0,  label: 'Same chicken base',      re: /\b(chicken|poulet|pollo|huhn|hahnchen|ayam|tori|murgh|dak|gai|hen|capon|poussin|coq|manok|tavuk|frango|kurczak)\b/ },
  { bit: 1 << 1,  label: 'Same duck base',         re: /\b(duck|canard|pato|ente|anatra|kamo|bebek|magret|foie gras|goose|quail|pheasant|pigeon|squab|guinea fowl)\b/ },
  { bit: 1 << 2,  label: 'Same beef & veal base',  re: /\b(beef|veal|veau|vitello|kalb|ternera|brisket|oxtail|short ribs?|sirloin|ribeye|filet|boeuf|manzo|rind|gyu|kalbi|galbi|venison|deer|elk|reindeer|bison|osso ?buco|sauerbraten|stroganoff|pastrami|corned beef|rabbit|hare|lapin|conejo|coniglio|boar|cinghiale|sanglier|meatball|meatballs|keema|kibbeh|sucuk|rabo de toro|matambre|lomo saltado|\bmeat\b)\b|(?<!dwaeji |pork |chicken |duck )\bbulgogi\b|(?<!lamb |chicken |pork |duck |tempeh |tofu |mushroom |veg )\brendang\b|(?<!pork |veal |chicken |lamb |mushroom |veg )\bgoulash\b|(?<!cauliflower |mushroom |tofu |eggplant |cabbage |tuna |salmon |swordfish |shark |halibut |pork )\bsteak\b/ },
  { bit: 1 << 3,  label: 'Same lamb & goat base',  re: /\b(lamb|mutton|goat(?!\s+cheese)|chivo|cabrito|cordero|agneau|agnello|lamm|gosht|kleftiko|haggis|kuzu|laal maa?s|isi ewu)\b|(?<!mushroom |vegetable |veg |paneer |tofu )\brogan josh\b/ },
  { bit: 1 << 4,  label: 'Same pork base',         re: /\b(pork|schwein|schweinshaxe|cerdo|maiale|porc|schabowy|dwaeji|buta|bacon|ham|prosciutto|pancetta|panceta|lomo(?!\s+saltado)|chorizo|salami|pepperoni|mortadella|trotters?|pork feet|pig feet|baboy|pork belly|carnitas|char siu|tonkatsu|chashu|kielbasa|bratwurst|lardon|jamon|guanciale|nduja|spare ?ribs?|al pastor|cochinita|lechon|sisig|kassler|andouille|porchetta|salsiccia|coppa)\b|(?<!turkey |chicken |beef |lamb |veal |vegan |veggie |soy )\bsausage\b/ },
  { bit: 1 << 5,  label: 'Same fish base',         re: /\b(fish|salmon|saumon|salmone|lachs|lox|gravlax|gravadlax|tuna|thon|tonno|atun|maguro|ahi|marmitako|cod|halibut|trout|forelle|sea bass|branzino|bass|snapper|mackerel|sardines?|sarde|alici|xoubas|anchovy|herring|catfish|tilapia|haddock|swordfish|mahi|bacalhau|bacalao|morue|merluzzo|kabeljau|pescado|poisson|ikan|saba|unagi|anago|eel|flounder|sole|perch|carp|pike|barramundi|pollock|whitefish|monkfish|dorade|dorada|pomfret|bream|turbot|fluke|tilefish|pla|bottarga|mentaiko|smoked haddock)\b/ },
  { bit: 1 << 6,  label: 'Same shellfish base',    re: /\b(shrimp|prawn|prawns|ebi|crab|crabs|crabe|granchio|cangrejo|kani|jaiba|lobster|lobsters|homard|astice|langosta|bogavante|clam|clams|almejas?|palourdes?|asari|hamaguri|cockles?|mussel|mussels|moules|cozze|mejillones|midye|oyster|oysters|huitres?|ostrica|squid|calamari|calamares|ika|chipirones|sepia|sotong|octopus|pulpo|polpo|tako|takoyaki|poulpe|khtapodi|oktopus|nakji|scallop|scallops|hotate|crawfish|crayfish|langoustine|scampi|cuttlefish|vongole|gambas|camaron|camarones|crevettes?|uni)\b/ },
  { bit: 1 << 7,  label: 'Same egg base',          re: /\b(egg|eggs|omelet|omelette|frittata|shakshuka|quiche|tamago|oyako|huevos|menemen|tortilla espanola)\b/ },
  { bit: 1 << 8,  label: 'Same tofu base',         re: /\b(tofu|tempeh|seitan)\b/ },
  { bit: 1 << 9,  label: 'Same bean & lentil base',re: /\b(lentil|dal|daal|dahl|chickpea|garbanzo|black bean|kidney bean|pinto bean|white bean|cannellini|fava|broad bean|split pea|mung bean|black-eyed pea|hummus|falafel|chana|channa|chole|rajma|ful medames|cassoulet|feijoada|frijoles)\b/ },
  { bit: 1 << 10, label: 'Same cheese base',       re: /\b(paneer|halloumi|ricotta|mozzarella|burrata|feta|cheddar|parmesan|pecorino|gruyere|brie|queso|cheese|fontina|raclette|fondue|cacio)\b/ },
  { bit: 1 << 11, label: 'Same turkey base',       re: /\b(turkey|dinde|pavo|tacchino|pute|hindi)\b/ },
];

// --- 26-Bit Granular Concrete Meat & Seafood Identity Engine (never lumps Duck/Chicken, Rabbit/Beef, Veal/Beef, Goat/Lamb, Salmon/Tuna/Cod, Shrimp/Crab/Lobster/Clam/Mussel/Octopus/Squid!) ---
const MEAT_HERO_PATTERNS = [
  { bit: 1 << 0,  label: 'Same chicken base',         re: /\b(chicken|poulet|pollo|huhn|hahnchen|ayam|tori|murgh|dak|gai|hen|capon|poussin|coq|manok|tavuk|frango|kurczak)\b/ },
  { bit: 1 << 1,  label: 'Same duck base',            re: /\b(duck(?!\s+eggs?)|canard|pato|ente|anatra|kamo|bebek|magret|foie gras)\b/ },
  { bit: 1 << 2,  label: 'Same turkey base',          re: /\b(turkey|dinde|pavo|tacchino|pute|hindi)\b/ },
  { bit: 1 << 3,  label: 'Same game bird base',       re: /\b(goose|quail|pheasant|pigeon|squab|guinea fowl|partridge|grouse)\b/ },
  { bit: 1 << 4,  label: 'Same beef base',            re: /\b(beef|brisket|oxtail|short ribs?|sirloin|ribeye|filet|boeuf|carne asada|carne guisada|manzo|rind|gyu|kalbi|galbi|bison|sauerbraten|stroganoff|pastrami|corned beef|sucuk|rabo de toro|matambre|bistecca|entrecote|lomo saltado)\b|(?<!dwaeji |pork |chicken |duck )\bbulgogi\b|(?<!lamb |chicken |pork |duck |tempeh |tofu |mushroom |veg )\brendang\b|(?<!pork |veal |chicken |lamb |mushroom |veg )\bgoulash\b|(?<!cauliflower |mushroom |tofu |eggplant |cabbage |tuna |salmon |swordfish |shark |halibut |veal |pork |venison |lamb )\bsteak\b/ },
  { bit: 1 << 5,  label: 'Same veal base',            re: /\b(veal|veau|vitello|kalb|kalbfleisch|ternera|osso ?buco|blanquette de veau|geschnetzeltes)\b/ },
  { bit: 1 << 6,  label: 'Same lamb base',            re: /\b(lamb|mutton|agneau|cordero|agnello|lamm|kuzu|gosht|kleftiko|haggis|laal maa?s)\b|(?<!mushroom |vegetable |veg |paneer |tofu )\brogan josh\b/ },
  { bit: 1 << 7,  label: 'Same goat base',            re: /\b(goat(?!\s+cheese)|cabrito|chivo|capretto|ziege|isi ewu|kadai goat|curry goat)\b/ },
  { bit: 1 << 8,  label: 'Same pork base',            re: /\b(pork|schwein|schweinshaxe|cerdo|maiale|porc|schabowy|dwaeji|buta|bacon|ham|prosciutto|pancetta|panceta|lomo(?!\s+saltado)|chorizo|salami|pepperoni|mortadella|trotters?|pork feet|pig feet|baboy|pork belly|carnitas|char siu|tonkatsu|chashu|kielbasa|bratwurst|lardon|jamon|guanciale|nduja|spare ?ribs?|al pastor|cochinita|lechon|sisig|kassler|andouille|porchetta|salsiccia|coppa)\b|(?<!turkey |chicken |beef |lamb |veal |vegan |veggie |soy )\bsausage\b/ },
  { bit: 1 << 9,  label: 'Same rabbit base',          re: /\b(rabbit|hare|lapin|conejo|coniglio|kaninchen|krolik)\b/ },
  { bit: 1 << 10, label: 'Same venison base',         re: /\b(venison|deer|elk|reindeer|moose|cervo|chevreuil|hirsch|reh|ciervo)\b/ },
  { bit: 1 << 11, label: 'Same wild boar base',       re: /\b(wild boar|boar|cinghiale|sanglier|jabali|wildschwein)\b/ },
  { bit: 1 << 12, label: 'Same salmon base',          re: /\b(salmon|saumon|salmone|lachs|lox|gravlax|gravadlax|shiozake)\b/ },
  { bit: 1 << 13, label: 'Same tuna base',            re: /\b(tuna|thon|tonno|atun|maguro|ahi|albacore|marmitako)\b/ },
  { bit: 1 << 14, label: 'Same cod base',             re: /\b(cod|bacalhau|bacalao|morue|merluzzo|kabeljau|haddock|smoked haddock)\b/ },
  { bit: 1 << 15, label: 'Same sardine & herring base', re: /\b(sardines?|sarde|xoubas|alici|herring|mackerel|saba|kipper|sprat)\b/ },
  { bit: 1 << 16, label: 'Same trout & eel base',     re: /\b(trout|forelle|truite|trota|eel|unagi|anago|arctic char)\b/ },
  { bit: 1 << 17, label: 'Same whitefish base',       re: /\b(halibut|flounder|sole|plaice|turbot|monkfish|sea bass|branzino|bass|barramundi|snapper|tilapia|catfish|carp|pike|perch|mahi|swordfish|dorade|dorada|pomfret|bream|fluke|tilefish|pollock|whitefish)\b/ },
  { bit: 1 << 18, label: 'Same shrimp & prawn base',  re: /\b(shrimp|prawn|prawns|gambas|camaron|camarones|crevettes?|ebi|scampi|langoustine|crawfish|crayfish)\b/ },
  { bit: 1 << 19, label: 'Same crab base',            re: /\b(crab|crabs|crabe|granchio|cangrejo|kani|jaiba|dungeness)\b/ },
  { bit: 1 << 20, label: 'Same lobster base',         re: /\b(lobster|lobsters|homard|astice|langosta|bogavante)\b/ },
  { bit: 1 << 21, label: 'Same clam base',            re: /\b(clam|clams|vongole|almejas?|palourdes?|asari|hamaguri|quahog|cockles?)\b/ },
  { bit: 1 << 22, label: 'Same mussel base',          re: /\b(mussel|mussels|moules|cozze|mejillones|midye)\b/ },
  { bit: 1 << 23, label: 'Same oyster & scallop base', re: /\b(oyster|oysters|huitres?|ostrica|ostras|scallop|scallops|coquilles saint[- ]jacques|hotate)\b/ },
  { bit: 1 << 24, label: 'Same squid & calamari base', re: /\b(squid|calamari|calamares|ika|chipirones|sepia|cuttlefish|sotong)\b/ },
  { bit: 1 << 25, label: 'Same octopus base',         re: /\b(octopus|pulpo|polpo|tako|takoyaki|poulpe|khtapodi|oktopus|nakji|jjukkumi)\b/ },
];

const MEAT_POULTRY_BITS = 0x0000000F; // bits 0..3
const MEAT_BOVINE_BITS  = 0x00000030; // bits 4..5 (beef, veal)
const MEAT_OVINE_BITS   = 0x000000C0; // bits 6..7 (lamb, goat)
const MEAT_PORK_BITS    = 0x00000100; // bit 8 (pork)
const MEAT_GAME_BITS    = 0x00000E00; // bits 9..11 (rabbit, venison, boar)
const MEAT_RED_ALL_BITS = 0x00000FF0; // bits 4..11
const MEAT_LAND_BITS    = 0x00000FFF; // bits 0..11
const MEAT_FISH_BITS    = 0x0003F000; // bits 12..17
const MEAT_CRUST_BITS   = 0x001C0000; // bits 18..20 (shrimp, crab, lobster)
const MEAT_BIVALVE_BITS = 0x00E00000; // bits 21..23 (clam, mussel, oyster/scallop)
const MEAT_CEPH_BITS    = 0x03000000; // bits 24..25 (squid, octopus)
const MEAT_SHELL_BITS   = 0x03FC0000; // bits 18..25
const MEAT_SEA_BITS     = 0x03FFF000; // bits 12..25

function classifyMeatMask(text, skipSeasonings = false) {
  if (!text) return 0;
  if (skipSeasonings && RE_SEASONING_ONLY.test(text)) return 0;
  let m = 0;
  for (let i = 0; i < MEAT_HERO_PATTERNS.length; i++) {
    if (MEAT_HERO_PATTERNS[i].re.test(text)) m |= MEAT_HERO_PATTERNS[i].bit;
  }
  return m >>> 0;
}

const RE_MEAT_GARNISH_SPLIT = /\b(wrapped in|topped with|garnished with|served with|stuffed with|over |on |with )\b/;
function classifyTitleMeatMask(nFold) {
  if (!nFold) return 0;
  const idx = nFold.search(RE_MEAT_GARNISH_SPLIT);
  if (idx > 0) {
    const headM = classifyMeatMask(nFold.slice(0, idx), false);
    if (headM !== 0) return headM;
  }
  return classifyMeatMask(nFold, false);
}

function meatSubFamilyMask(m) {
  let fam = 0;
  if (m & MEAT_POULTRY_BITS) fam |= MEAT_POULTRY_BITS;
  if (m & MEAT_BOVINE_BITS)  fam |= MEAT_BOVINE_BITS;
  if (m & MEAT_OVINE_BITS)   fam |= MEAT_OVINE_BITS;
  if (m & MEAT_GAME_BITS)    fam |= MEAT_GAME_BITS | MEAT_BOVINE_BITS;
  if (m & MEAT_FISH_BITS)    fam |= MEAT_FISH_BITS;
  if (m & MEAT_CRUST_BITS)   fam |= MEAT_CRUST_BITS;
  if (m & MEAT_BIVALVE_BITS) fam |= MEAT_BIVALVE_BITS;
  if (m & MEAT_CEPH_BITS)    fam |= MEAT_CEPH_BITS;
  return fam >>> 0;
}

const CARRIER_PATTERNS = [
  { bit: 1 << 0, label: 'Both rice dishes',              re: /\b(rice|risotto|paella|pilaf|pulao|biryani|congee|jook|arroz|donburi|don|bibimbap|nasi|jollof|khichdi|onigiri|sushi|kimbap|plov|kabsa|mandi|tahdig|oyakodon|katsudon|gyudon|chirashi|ochazuke|kedgeree|jambalaya|pelau)\b/ },
  { bit: 1 << 1, label: 'Both noodle & pasta dishes',    re: /\b(noodle|noodles|ramen|pho|udon|soba|laksa|pad thai|chow mein|lo mein|dan dan|vermicelli|pasta|spaghetti|penne|rigatoni|fettuccine|linguine|tagliatelle|lasagna|macaroni|gnocchi|orzo|spaetzle|spatzle|fideua|fideos|pancit|mee|mi goreng|japchae|cacio e pepe|carbonara|amatriciana|bolognese|pappardelle|orecchiette|chow fun|khao soi|pad see ew)\b/ },
  { bit: 1 << 2, label: 'Both brothy soups',             re: /\b(soup|broth|ramen|pho|laksa|chowder|bisque|borscht|consomme|gumbo|pozole|sancocho|sinigang|tom yum|tom kha|caldo|sopa|zuppa|potage|bouillabaisse|avgolemono|miso|jjigae|shorba|harira|soto|bak kut teh|menudo|solyanka|ukha|zurek|rasam|gazpacho|kapustnica|minestrone)\b/ },
  { bit: 1 << 3, label: 'Both curries & slow stews',     re: /\b(curry|stew|braise|braised|ragout|ragu|goulash|tagine|tajine|daube|blanquette|fricassee|stifado|rendang|korma|masala|vindaloo|rogan|mole|adobo|carbonnade|bourguignon|cassoulet|feijoada|chili|birria|guiso|estofado|caldereta|wat|mafe|yassa|geschnetzeltes|osso ?buco|paprikash|khoresht|ghormeh|fesenjan|potjiekos|nihari|haleem|katsu curry)\b/ },
  { bit: 1 << 4, label: 'Both flatbreads & pancakes',    re: /\b(pizza|flatbread|naan|roti|paratha|chapati|focaccia|pide|lahmacun|khachapuri|manakish|flammkuchen|tarte flambee|galette|crepe|dosa|dosai|injera|arepa|pupusa|quesadilla|okonomiyaki|jeon|banh xeo|blini|socca|piadina|lavash|rosti|latke|pancake|scallion pancake)\b/ },
  { bit: 1 << 5, label: 'Both wraps & handhelds',        re: /\b(taco|tacos|burrito|wrap|sandwich|burger|banh mi|shawarma|gyro|gyros|doner|souvlaki|kathi roll|spring roll|summer roll|goi cuon|po boy|cheesesteak|panini|croque|bocadillo|torta|bao|sando|smorrebrod|chivito|choripan|vada pav|fajita|flauta|doubles|kebab wrap)\b/ },
  { bit: 1 << 6, label: 'Both dumplings & filled pastries', re: /\b(dumpling|gyoza|pierogi|pelmeni|vareniki|varenyky|momo|manti|khinkali|ravioli|tortellini|agnolotti|xiao long bao|wonton|shumai|samosa|empanada|pastilla|bastilla|pasty|pasties|calzone|knish|kreplach|kibbeh|arancini|tamale|dolma|sarma|sarmale|borek|burek|spanakopita|tourtiere|pot pie|hand pie|khachapuri|pastel)\b/ },
  { bit: 1 << 7, label: 'Both grilled & roasted',        re: /\b(grill|grilled|roast|roasted|bbq|barbecue|kebab|kabob|skewer|brochettes?|satay|yakitori|tandoori|tikka|charred|smoked|asado|churrasco|jerk|suya|nyama choma|rotisserie|steak|chop|chops|rouladen|confit|saltimbocca|piccata|marsala|parmigiana|peking duck|bulgogi|galbi|kalbi|teriyaki|gai yang|pollo a la brasa|jingisukan)\b/ },
  { bit: 1 << 8, label: 'Both crispy & fried',           re: /\b(fried|crispy|crisp|tempura|katsu|tonkatsu|karaage|pakora|bhaji|fritter|croquette|falafel|schnitzel|milanesa|fish and chips|wings|chicharron|beignet|churro|lumpia|egg roll|tostones|calamari|zangi|fritto|pescado frito|pla tod|baja fish|deep-fried)\b/ },
  { bit: 1 << 9, label: 'Both fresh salads & raw plates',re: /\b(salad|slaw|ceviche|tartare|crudo|carpaccio|poke|sashimi|aguachile|tiradito|tabbouleh|fattoush|som tum|som tam|larb|kinilaw|kokoda|caprese|panzanella|nicoise|nam tok)\b/ },
];

// Fallback carrier bit per format index (0..15)
const FMT_DEFAULT_CARRIER = new Uint16Array([
  1 << 3, // 0: Simmered Curry
  1 << 2, // 1: Soup & Broth
  1 << 1, // 2: Noodles & Pasta
  1 << 0, // 3: Rice Dish
  1 << 5, // 4: Taco & Wrap
  1 << 4, // 5: Flatbread & Pizza
  1 << 6, // 6: Dumpling & Filled
  1 << 7, // 7: Charred & Grilled
  1 << 8, // 8: Crisp & Fried
  1 << 7, // 9: Wok & Glazed
  1 << 3 | 1 << 7, // 10: Slow Braise & Roast
  1 << 9, // 11: Salad & Fresh
  0,      // 12: Dip & Small Plate
  0,      // 13: Egg & Skillet (never fake flatbread!)
  1 << 7, // 14: Baked & Gratin
  0,      // 15: Pastry & Sweet
]);

function classifyProteinMask(text, skipSeasonings = false) {
  if (!text) return 0;
  if (skipSeasonings && RE_SEASONING_ONLY.test(text)) return 0;
  let m = 0;
  for (let i = 0; i < PROTEIN_PATTERNS.length; i++) {
    if (PROTEIN_PATTERNS[i].re.test(text)) m |= PROTEIN_PATTERNS[i].bit;
  }
  return m;
}

function classifyCarrierMask(text) {
  if (!text) return 0;
  let m = 0;
  for (let i = 0; i < CARRIER_PATTERNS.length; i++) {
    if (CARRIER_PATTERNS[i].re.test(text)) m |= CARRIER_PATTERNS[i].bit;
  }
  return m;
}

const ANIMAL_PROTEIN_MASK = 0x087F; // bits 0..6 + 11 (chicken, duck, beef, lamb, pork, fish, shellfish, turkey)
const LAND_MEAT_MASK = 0x081F;      // bits 0..4 + 11 (chicken, duck, beef, lamb, pork, turkey)
const POULTRY_MASK = 0x0803;        // bits 0, 1, 11 (chicken, duck, turkey)
const RED_MEAT_MASK = 0x00C;       // bits 2..3 (beef/veal, lamb/goat)
const SEAFOOD_MASK = 0x060;        // bits 5..6 (fish, shellfish)
const MEATLESS_PROT_MASK = 0x780;  // bits 7..10 (egg, tofu, legume, cheese)
// High-identity structured visual formats (dumpling, noodle soup, flatbread, taco/wrap, salad/raw)
const ICONIC_SHAPE_CARRIERS = (1 << 1) | (1 << 2) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 9);

// --- 15 Mutually Exclusive Top-Level Culinary Categories + 15x15 Affinity Matrix ---
const CATEGORY_IDS = [
  'noodle_soup',             // 0
  'dry_noodle_pasta',        // 1
  'dumpling_filled',         // 2
  'rice_grain_dish',         // 3
  'soup_broth',              // 4
  'curry_stew_braise',       // 5
  'flatbread_pizza_pancake', // 6
  'wrap_taco_sandwich',      // 7
  'crisp_fried',             // 8
  'grilled_roasted_seared',  // 9
  'raw_cured_seafood',       // 10
  'fresh_salad',             // 11
  'egg_skillet',             // 12
  'dip_small_plate',         // 13
  'dessert_sweet',           // 14
];

const CATEGORY_LABELS = [
  'Both brothy noodle soups',
  'Both noodle & pasta dishes',
  'Both dumplings & filled pastries',
  'Both rice & grain dishes',
  'Both soups & broths',
  'Both curries & slow-simmered stews',
  'Both flatbreads & savory pancakes',
  'Both wraps, tacos & sandwiches',
  'Both crisp & fried dishes',
  'Both grilled & roasted dishes',
  'Both raw & cured seafood plates',
  'Both fresh salads',
  'Both egg & skillet dishes',
  'Both dips & small plates',
  'Both sweet treats & desserts',
];

// 15x15 Culinary Category Affinity Matrix
const CATEGORY_AFF_LUT = new Float32Array([
  // 0:NdlSp 1:DryNd 2:Dump 3:Rice 4:Soup 5:Stew 6:Flat 7:Wrap 8:Fry  9:Gril 10:Raw 11:Sal 12:Egg 13:Dip 14:Des
  1.00, 0.56, 0.22, 0.25, 0.68, 0.36, 0.05, 0.05, 0.05, 0.08, 0.05, 0.05, 0.08, 0.00, 0.00, // 0: noodle_soup
  0.56, 1.00, 0.44, 0.34, 0.24, 0.28, 0.14, 0.12, 0.14, 0.14, 0.05, 0.12, 0.14, 0.05, 0.00, // 1: dry_noodle_pasta
  0.22, 0.44, 1.00, 0.18, 0.14, 0.16, 0.38, 0.46, 0.25, 0.14, 0.00, 0.05, 0.14, 0.18, 0.00, // 2: dumpling_filled
  0.25, 0.34, 0.18, 1.00, 0.24, 0.38, 0.16, 0.16, 0.14, 0.24, 0.08, 0.10, 0.18, 0.05, 0.00, // 3: rice_grain_dish
  0.68, 0.24, 0.14, 0.24, 1.00, 0.58, 0.05, 0.05, 0.05, 0.10, 0.05, 0.08, 0.10, 0.08, 0.00, // 4: soup_broth
  0.36, 0.28, 0.16, 0.38, 0.58, 1.00, 0.10, 0.14, 0.14, 0.48, 0.04, 0.06, 0.22, 0.10, 0.00, // 5: curry_stew_braise
  0.05, 0.14, 0.38, 0.16, 0.05, 0.10, 1.00, 0.52, 0.20, 0.18, 0.04, 0.08, 0.36, 0.20, 0.00, // 6: flatbread_pizza_pancake
  0.05, 0.12, 0.46, 0.16, 0.05, 0.14, 0.52, 1.00, 0.30, 0.36, 0.08, 0.14, 0.22, 0.12, 0.00, // 7: wrap_taco_sandwich
  0.05, 0.14, 0.25, 0.14, 0.05, 0.14, 0.20, 0.30, 1.00, 0.50, 0.05, 0.00, 0.16, 0.12, 0.00, // 8: crisp_fried
  0.08, 0.14, 0.14, 0.24, 0.10, 0.48, 0.18, 0.36, 0.50, 1.00, 0.12, 0.12, 0.22, 0.08, 0.00, // 9: grilled_roasted_seared
  0.05, 0.05, 0.00, 0.08, 0.05, 0.04, 0.04, 0.08, 0.05, 0.12, 1.00, 0.62, 0.04, 0.24, 0.00, // 10: raw_cured_seafood
  0.05, 0.12, 0.05, 0.10, 0.08, 0.06, 0.08, 0.14, 0.00, 0.12, 0.62, 1.00, 0.08, 0.28, 0.00, // 11: fresh_salad
  0.08, 0.14, 0.14, 0.18, 0.10, 0.22, 0.36, 0.22, 0.16, 0.22, 0.04, 0.08, 1.00, 0.10, 0.00, // 12: egg_skillet
  0.00, 0.05, 0.18, 0.05, 0.08, 0.10, 0.20, 0.12, 0.12, 0.08, 0.24, 0.28, 0.10, 1.00, 0.00, // 13: dip_small_plate
  0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 1.00, // 14: dessert_sweet
]);

// Precise title classifiers for Top-Level Culinary Category (runs on ASCII-folded nFold!)
const RE_CAT_SALAD = /\b(salad|slaw|salata|salatasi|ensalada|salade|som tum|som tam|larb|nam tok|tabbouleh|fattoush|panzanella|caprese|nicoise|waldorf|caesar|karedok|gado gado|rujak|pecel)\b/;
const RE_CAT_SIDE_SALAD = /\bwith\b.*\bsalad\b/;
const RE_CAT_RAW = /\b(ceviche|crudo|sashimi|poke|tartare|carpaccio|aguachile|tiradito|kinilaw|kokoda|gravlax|cured salmon|pickled herring|yukhoe|mulhoe|oysters osaka|nama yuba)\b/;
const RE_CAT_NOODLE_SOUP = /\b(ramen|pho|laksa|laksan|khao soi|bun bo|bun ga|bun mam|bun rieu|mi quang|noodle soup|udon soup|soba soup|kitsune udon|kake udon|tempura udon|boat noodle|boat noodles|jjamppong|kalguksu|mie celor|wonton noodle|banh canh|hu tieu|mohinga|thukpa|lagh?man|soto mie|mee rebus|prawn mee|curry mee|batchoy|mami|in brodo|gogi guksu|meat noodles|tteok mandu guk|soup.*noodle)\b/;
const RE_CAT_DRY_NOODLE_EX = /\b(bun thit nuong|pad thai|yaki udon|yakisoba|chow mein|lo mein|chow fun|mi goreng|mee goreng|char kway teow|japchae|soupless|naengmyeon)\b/;
const RE_CAT_DUMPLING = /\b(dumpling|dumplings|pierogi|gyoza|momo|momos|khinkali|pelmeni|vareniki|varenyky|manti|wonton|wontons|xiao long bao|dim sum.*(dumpling|bun|bao|pastry)|shumai|siu mai|samosa|samosas|sambusa|empanada|empanadas|saltenas?|chiles en nogada|chiles? rellenos?|pastilla|bastilla|tamal|tamale|tamales|pasty|pasties|calzone|borek|burek|bourek|boregi|bourekas|burekas|spanakopita|tiropita|knish|kreplach|kibbeh|arancini|dolma|sarma|sarmale|golabki|mahshi|karniyarik|ravioli|tortellini|tortelloni|agnolotti|casoncelli|baozi|cha siu bao|pyan-se|steamed buns?|pork buns?|takoyaki|stuffed (?:cabbage|pepper|peppers|grape|mushroom|mushrooms|eggplant|tomato|tomatoes|zucchini|squash|courgette|rocoto)|potsticker|potstickers|pastel|coxinha|kachori|mandu|katmer|molotes?|tlacoyo|ongsimi|meat pies?|pot pies?|fish pies?|chicken pies?|shepherd'?s? pie|cottage pie|tourtiere|cipaille|echpochmak|kalitki|rybnik|elesh|pie floater|steak and kidney|steak and ale|cheese pies?)\b/;
const RE_CAT_DUMPLING_BLOCK = /\b(feet|claws?|meatballs?|wings?|ribs?|congee)\b/;
const RE_CAT_WRAP = /\b(tacos?|burritos?|wraps?|sandwich|sandwiches|burger|burgers|banh mi|\bsub\b|shawarma|gyros?|doner|durum|durumu|kathi roll|spring rolls?|summer rolls?|goi cuon|rice paper|po boy|cheesesteak|panini|croque|bocadillo|torta|cemita|gua bao|sando|smorrebrod|chivito|choripan|vada pav|fajitas?|flautas?|doubles|hot dog|hoagie|quesadillas?|pork wraps?)\b/;
const RE_CAT_FLATBREAD = /\b(pizza|flatbread|naan|roti|paratha|chapati|focaccia|pide|lahmacun|khachapuri|manakish|flammkuchen|tarte flambee|galette|dosa|dosai|injera|arepas?|pupusas?|okonomiyaki|jeon|pajeon|bindaetteok|banh xeo|blini|socca|piadina|lavash|rosti|latkes?|tortilla espanola|scallion pancake|boxty|savory pancake|pancake|fry bread|bannock|msemen|kartoffelpuffer|reibekuchen|rievkooche|tlayuda|hash browns?|shao bing|jian bing|zhua bing|monjayaki|salbutes?|sopes?|tostadas?|pretzels?|bagels?|sourdough|ciabatta|baguettes?|cornbread|soda bread|pao de queijo|garlic bread|baps)\b/;
const RE_CAT_NOODLE_WORD = /\b(noodles?|pasta|spaghetti|penne|rigatoni|bucatini|ziti|fettuccin[ei]|linguine|tagliatelle|lasagn[ae]|macaroni|gnocchi|gnocchetti|cavatelli|strozzapreti|malloreddus|paccheri|pizzoccheri|cannelloni|manicotti|pastitsio|orzo|spaetzle|spatzle|kasespatzle|fideua|fideos|pancit|mee|mi goreng|mee goreng|kway teow|bihun|japchae|jajangmyeon|naengmyeon|guksu|pad thai|chow mein|lo mein|dan dan|yaki udon|yakisoba|pad see ew|pad kee mao|chow fun|zhajiangmian|cacio e pepe|carbonara|amatriciana|bolognese|pappardelle|orecchiette|udon|soba|somen|tsukemen|mazemen|vermicelli|bun cha|bun thit nuong|eriste|eristeli|halusky|kopytka|maultaschen)\b/;
const RE_CAT_SOUP_WORD = /\b(soup|broth|chowder|bisque|borscht|consomme|gumbo|pozole|sancocho|sinigang|tom yum|tom kha|caldo|sopa|zuppa|potage|bouillabaisse|avgolemono|miso soup|shorba|harira|soto|bak kut teh|menudo|solyanka|ukha|zurek|rasam|gazpacho|kapustnica|minestrone|waterzooi|chanko nabe|hotpot|hot pot|cullen skink|cacciucco|brodetto|cataplana)\b/;
const RE_CAT_RICE = /\b(biryani|paella|risotto|pilaf|pilau|pilav|pilavi|pulao|plov|fried rice|nasi goreng|nasi lemak|chicken rice|arroz|donburi|oyakodon|katsudon|gyudon|bibimbap|jollof|kabsa|mandi|tahdig|congee|jook|zousui|khichdi|ochazuke|onigiri|sushi|kimbap|chirashi|kedgeree|jambalaya|pelau|polenta|couscous|rice bowl|taco rice|morisqueta|\brice\b)\b/;
const RE_CAT_RICE_EX = /\b(rice noodle|rice paper|rice vinegar|rice wine|rice cake|rice pudding|sticky rice|jollof[- ]spiced)\b/;
const RE_CAT_EGG = /\b(shakshuka|menemen|frittata|omelet|omelette|huevos|chilaquiles|quiche|tamagoyaki|piperade|scrambled eggs?|poached eggs?|beans and eggs|egg foo young|strata)\b/;
const RE_CAT_STEW = /\b(curry|stew|braise|braised|ragout|ragu|goulash|tagine|tajine|daube|blanquette|fricassee|stifado|rendang|korma|masala|vindaloo|rogan josh|mole|adobo|carbonnade|bourguignon|burgundy|cassoulet|feijoada|chili|birria|guiso|estofado|caldereta|wat|mafe|yassa|geschnetzeltes|osso ?buco|paprikash|ghormeh|fesenjan|potjiekos|nihari|haleem|mapo tofu|ratatouille|caponata|baingan bharta|zaalouk|mirza ghasemi|escalivada|kashke bademjan|palak paneer|saag|chana masala|dal|daal|chole|cacciatora|tikka masala|butter chicken|pisto|imam bayildi|moussaka|vindaye|rougaille|moqueca|vatapa|jjigae|sukiyaki|picadinho|hunkar begendi|klopse|pork belly braised|enchiladas?)\b/;
const RE_CAT_FRIED = /\b(fish and chips|tonkatsu|katsu|kushikatsu|guo bao rou|crispy pork|schnitzel|milanesa|milanese|cotoletta|karaage|fried chicken|tempura|pakora|bhaji|fritters?|croquettes?|falafel|calamari|zangi|fritto|mixed fry|pescado frito|bacalao frito|pla tod|deep[- ]?fried|crispy.*fish|fried fish|fried shrimp|fried pork|chicken wings|chicharron|lumpia|egg rolls?|tostones|patacones|batter[- ]?fried|bunuelos de bacalao|bolinos de bacalhau|bolinhos de bacalhau|scotch egg|pomfret)\b/;
const RE_CAT_FRIED_BLOCK = /\b(mathri|cracker|biscuits?|salbutes?|sopes?|tostadas?|burgundy|asparagus|morisqueta|nopales)\b/;
const RE_CAT_GRILL = /\b(peking duck|roast|roasted|grill|grilled|bbq|barbecue|kebab|kebabs|kabob|skewer|skewers|brochettes?|satay|yakitori|tandoori|tikka|charred|smoked|asado|churrasco|jerk|suya|nyama choma|rotisserie|steak|chops?|cutlets?|rouladen|confit|saltimbocca|piccata|marsala|parmigiana|bulgogi|galbi|kalbi|teriyaki|gai yang|pollo a la brasa|stir[- ]?fry|shish tawook|souvlaki|jingisukan)\b/;
const RE_CAT_DIP = /\b(hummus|baba ghanoush|guacamole|tzatziki|muhammara|bruschetta|tapenade|taramasalata|labneh|rillettes|dip|spread|mezze|raita|mathri)\b/;

function inferCulinaryCategory(nFold, fmt, archId, isSweet, cLane, tMask, hasRiceIng, hasEggIng, hasFriedIng, hasBrothIng) {
  if (isSweet === 1) return 14;
  // Strip trailing side-dish clauses ("with Jasmine Rice", "with Tomato-Basil Salad") before head-dish classification
  const headText = nFold.replace(/\bwith\b[^,]*(rice|salad|bread|toast|rice cakes?)\b.*$/i, '').trim() || nFold;

  // 1. Fresh salads & raw/cured seafood (never hijack "X with Y Salad" unless head itself is salad!)
  if (RE_CAT_SALAD.test(headText) && !(RE_CAT_SIDE_SALAD.test(nFold) && !RE_CAT_SALAD.test(headText))) return 11;
  if (RE_CAT_RAW.test(nFold)) return 10;

  // 2. Noodle soups (check BEFORE dry noodles & dumplings so "Tortellini in brodo", "Thai Boat Noodles", "Bun Rieu" land cleanly!)
  if (!RE_CAT_DRY_NOODLE_EX.test(nFold)) {
    if (RE_CAT_NOODLE_SOUP.test(nFold)) return 0;
    if (RE_CAT_NOODLE_WORD.test(nFold) && RE_CAT_SOUP_WORD.test(nFold)) return 0;
    if (archId === 'noodle_soup' && RE_CAT_NOODLE_WORD.test(nFold) && (fmt === 1 || hasBrothIng)) return 0;
  }

  // 3. Dumplings & filled pastries (catches "French Onion Soup Stuffed Mushrooms", "Pastilla" BEFORE soup/stew!)
  if (RE_CAT_DUMPLING.test(nFold) && !/\bin brodo\b/.test(nFold) && !RE_CAT_DUMPLING_BLOCK.test(nFold)) return 2;

  // 4. Wraps / tacos / sandwiches (exclude "Okinawa Taco Rice" and "Bossam Radish Kimchi")
  if (RE_CAT_WRAP.test(nFold) && !/\btaco rice\b/.test(nFold) && !/\bbossam.*kimchi\b/.test(nFold)) return 7;

  // 5. Flatbreads / pizzas / savory pancakes
  if (RE_CAT_FLATBREAD.test(nFold)) return 6;

  // 6. Dry / sauced noodles & pasta (check BEFORE egg so "Poached Egg and Mentaiko Udon" stays noodle!)
  if (RE_CAT_NOODLE_WORD.test(nFold)) return 1;

  // 7. Egg & skillet dishes
  if (RE_CAT_EGG.test(nFold)) return 12;

  // 8. Soups & broths (guard against "soup stuffed")
  if (RE_CAT_SOUP_WORD.test(nFold) && !/\bsoup\s+stuffed\b/.test(nFold)) return 4;

  // 9. Stews, curries & braises BEFORE fried & rice (fixes "Ossobuco a la Milanesa", "Chicken Katsu Curry", "Beef Massaman Curry With Jasmine Rice"!)
  if (RE_CAT_STEW.test(headText)) return 5;

  // 10. Rice & grain dishes (require actual rice/grain if matched only via "jollof" or side clause)
  if (RE_CAT_RICE.test(headText) && !RE_CAT_RICE_EX.test(headText)) {
    if (!/\bjollof\b/.test(headText) || hasRiceIng) return 3;
  }

  // 11. Crisp & fried
  if (RE_CAT_FRIED.test(nFold) && !RE_CAT_FRIED_BLOCK.test(nFold)) return 8;

  // 12. Grilled / roasted / seared
  if (RE_CAT_GRILL.test(nFold)) return 9;

  // 13. Dips & small plates
  if (RE_CAT_DIP.test(nFold)) return 13;

  // 14. Clean format/archetype fallbacks (GUARDED against the 5,284 corrupted D.archetype / fmt=8 entries!)
  if (archId === 'noodle_soup' && fmt === 1) return 0;
  if (fmt === 2 || archId === 'stir_fry_noodle' || archId === 'dry_pasta') return 1;
  if (fmt === 6 && !RE_CAT_DUMPLING_BLOCK.test(nFold)) return 2;
  if (fmt === 3 || archId === 'rice_pilaf_biryani' || archId === 'porridge_congee') return 3;
  if (fmt === 1 || archId === 'clear_soup_broth') return 4;
  if (fmt === 0 || archId === 'rich_curry_stew' || archId === 'braised_legume_dal') return 5;
  if (fmt === 5) return 6;
  if (fmt === 4 || archId === 'taco_wrap_roll') return 7;
  if (archId === 'raw_cured_ceviche') return 10;
  if (fmt === 11 || archId === 'fresh_salad_slaw') return 11;
  if (fmt === 13 && hasEggIng) return 12;
  if (fmt === 12 || archId === 'dip_mezze_spread') return 13;
  // Require real fry cues (NEVER raw cLane===3 which is corrupted alongside fmt===8!)
  if ((fmt === 8 || archId === 'fried_crispy_cutlet') && (hasFriedIng || (tMask & (1 << 7)) !== 0) && !RE_CAT_FRIED_BLOCK.test(nFold)) return 8;
  if (fmt === 10 && cLane === 6) return 5;
  return 9;
}

// Full-Taxonomy Intra-Category Sub-Format Classifier (30 real dish groups discovered across all 21,640 dishes!)
function inferSubFormat(nFold, catId, cLane, tMask) {
  if (catId === 1) { // dry_noodle_pasta: 5 distinct global noodle/pasta sub-groups!
    if (/\b(zaru soba|soba|somen|naengmyeon|hiyashi chuka|cold noodle|cold sesame|bun thit nuong|bun cha|chilled noodle)\b/.test(nFold)) return 19;
    if (/\b(chow mein|lo mein|pad thai|pad see ew|pad kee mao|yakisoba|yaki udon|mi goreng|mee goreng|mee jawa|char kway teow|kway teow|japchae|pancit|chow fun|hokkien|bihun|fried noodle|sara udon)\b/.test(nFold)) return 15;
    if (/\b(dan dan|zhajiangmian|jajangmyeon|biang biang|sesame noodle|peanut noodle|mazemen|tsukemen|bibim guksu|chili oil noodle|sichuan noodle|soupless tom yum|birria fideos)\b/.test(nFold)) return 18;
    if (/\b(cacio e pepe|carbonara|alfredo|mac and cheese|macaroni and cheese|kasespatzle|cheese noodle|cheese pasta|creamy pasta|ricotta|truffle pasta|mentaiko pasta|butter noodle|pizzoccheri|noodles lorraine)\b/.test(nFold)) return 16;
    if (/\b(bolognese|ragu|amatriciana|puttanesca|marinara|pomodoro|arrabbiata|lasagn[ae]|baked ziti|pastitsio|cannelloni|manicotti|spaghetti and meatball|vodka pasta|pasta al forno|malloreddus)\b/.test(nFold)) return 17;
    return 0;
  }
  if (catId === 2) { // dumpling_filled: fried pastries, boiled/steamed dumplings, savory meat/pot pies, stuffed veg!
    if (/\b(meat pies?|pot pies?|fish pies?|chicken pies?|shepherd'?s? pie|cottage pie|tourtiere|cipaille|echpochmak|kalitki|rybnik|elesh|pie floater|pasty|pasties|steak and kidney|steak and ale|quiche|cheese pies?)\b/.test(nFold)) return 27;
    if (/\b(chiles? rellenos?|chiles en nogada|stuffed (?:pepper|peppers|cabbage|eggplant|tomato|tomatoes|zucchini|squash|courgette|mushroom|mushrooms|grape|rocoto)|dolma|sarma|sarmale|golabki|mahshi|karniyarik)\b/.test(nFold)) return 28;
    if (/\b(samosa|samosas|sambusa|empanada|empanadas|saltenas?|coxinha|pastel|chebureki|borek|burek|bourek|boregi|pastilla|bastilla|arancini|kibbeh|croquette|spring roll|egg roll|lumpia|fatayer|pirozhki|kachori)\b/.test(nFold) || cLane === 3 || (tMask & (1 << 7)) !== 0) return 7;
    if (/\b(pierogi|varenyky|vareniki|ravioli|tortellini|tortelloni|agnolotti|casoncelli|khinkali|manti|pelmeni|gyoza|jiaozi|wonton|bao|baozi|pyan-se|steamed bun|momo|xiao long bao|shumai|mandu|ongsimi)\b/.test(nFold)) return 8;
    return 0;
  }
  if (catId === 3) { // rice_grain_dish: fried rice, creamy risotto/congee, spiced pilaf/biryani, poached/donburi, sushi/rolls!
    if (/\b(sushi|maki|nigiri|onigiri|kimbap|gimbap|chirashi|musubi|hand roll)\b/.test(nFold)) return 29;
    if (/\b(nasi goreng|fried rice|chaufa|khao pad|chahan|yakimeshi|arroz frito)\b/.test(nFold)) return 1;
    if (/\b(risotto|congee|jook|okayu|porridge|grits|polenta|arroz caldoso|khichdi)\b/.test(nFold)) return 2;
    if (/\b(biryani|pulao|pilaf|pilau|pilav|plov|paella|jollof|tahdig|kabsa|machboos|maqluba|mandi|arroz con)\b/.test(nFold)) return 3;
    if (/\b(chicken rice|hainanese|khao man gai|donburi|oyakodon|katsudon|gyudon|bibimbap)\b/.test(nFold)) return 4;
    return 0;
  }
  if (catId === 4) { // soup_broth
    if (/\b(chowder|bisque|cullen skink|veloute|cream of|creamy)\b/.test(nFold)) return 5;
    if (/\b(tom yum|rasam|sinigang|sopa de lima|canh chua|hot and sour|kimchi jjigae|sundubu|lime soup|tamarind soup)\b/.test(nFold)) return 6;
    return 0;
  }
  if (catId === 5) { // curry_stew_braise: meatballs(23), gratin/fondue(22), spiced curry(24), legume/dal(25), veg braise(26)
    if (/\b(meatballs?|kofta|kofte|keftedes|polpette|albondigas|kottbullar|frikadell|cevap|kibbeh|kibe|tsukune|klopse|bifteki)\b/.test(nFold)) return 23;
    if (/\b(fondue|gratin|casserole|rarebit|tartiflette|dauphinoise|parmigiana|bobotie|strata)\b/.test(nFold)) return 22;
    if (/\b(dal|daal|dahl|chana|chole|rajma|lentil|chickpea|cassoulet|feijoada|chili|frijoles|ful medames|kuru fasulye|lobio|fabada|ribollita|misir wat|mercimek)\b/.test(nFold)) return 25;
    if (/\b(ratatouille|caponata|baingan bharta|zaalouk|mirza ghasemi|imam bayildi|pisto|escalivada|briam|turlu|aloo gobi|bhindi)\b/.test(nFold)) return 26;
    if (/\b(curry|masala|korma|vindaloo|rendang|rogan josh|mole|wat|saag|palak|tikka masala|butter chicken|massaman|panang|katsu curry)\b/.test(nFold)) return 24;
    return 0;
  }
  if (catId === 6) { // flatbread_pizza_pancake: potato/veg griddle(9), flaky flatbread(10), pizza(11), savory baked bread(30)
    if (/\b(rosti|latkes?|boxty|hash browns?|reibekuchen|kartoffelpuffer|rievkooche|tortilla espanola|tortilla de patatas|okonomiyaki|jeon|bindaetteok|pajeon|banh xeo|socca|farinata)\b/.test(nFold)) return 9;
    if (/\b(roti|paratha|msemen|scallion pancake|cong you bing|katlama|malawach|lachha|doubles|puri|chapati|naan|lavash|pita|shao bing|zhua bing)\b/.test(nFold)) return 10;
    if (/\b(pizza|pide|khachapuri|lahmacun|flammkuchen|tarte flambee|manakish|fougasse|coca|tlayuda|stromboli)\b/.test(nFold)) return 11;
    if (/\b(pretzels?|bagels?|sourdough|focaccia|ciabatta|baguettes?|cornbread|soda bread|pao de queijo|garlic bread|bannock|baps|bread|rolls?)\b/.test(nFold)) return 30;
    return 0;
  }
  if (catId === 7) { // wrap_taco_sandwich
    if (/\b(banh mi|sandwich|sandwiches|panini|\bsub\b|hoagie|po[- ]?boy|cuban|bocadillo|torta|cemita|croque|tramezzini|smorrebrod|sando|chivito|choripan)\b/.test(nFold)) return 12;
    if (/\b(tacos?|burritos?|shawarma|doner|durum|gyros?|souvlaki|kathi roll|falafel|wraps?|fajitas?|quesadillas?|bossam|ssam|goi cuon|spring roll|summer roll|doubles)\b/.test(nFold)) return 13;
    if (/\b(burgers?|sliders?)\b/.test(nFold)) return 14;
    return 0;
  }
  if (catId === 9) { // grilled_roasted_seared: meatballs(23), gratin/fondue(22), wok stir-fry(20), BBQ/skewers(21)
    if (/\b(meatballs?|kofta|kofte|keftedes|polpette|albondigas|kottbullar|frikadell|cevap|kibbeh|kibe|tsukune|klopse|bifteki|pozharsky)\b/.test(nFold)) return 23;
    if (/\b(fondue|gratin|casserole|rarebit|tartiflette|dauphinoise|parmigiana|bobotie|strata)\b/.test(nFold)) return 22;
    if (/\b(stir[- ]?fry|kung pao|lomo saltado|pad kra pao|bokkeum|chanpuru|teriyaki|mongolian|three cup|cumin beef|cashew chicken|orange chicken|general tso|sweet and sour|twice cooked|szechuan|rica-rica|suqaar|bulgogi)\b/.test(nFold)) return 20;
    if (/\b(bbq|barbecue|pulled pork|brisket|burnt ends|ribs|asado|churrasco|braai|kebab|kabob|skewer|satay|sate|yakitori|suya|nyama choma|jerk|tandoori|tikka|shashlik|souvlaki|brochette|espetada|smoked|rotisserie)\b/.test(nFold)) return 21;
    return 0;
  }
  return 0;
}

// --- 10-Bit Spice Combination & Lack-of-Spice Classifier ---
const SPICE_COMBO_PATTERNS = [
  { bit: 1 << 0, label: 'Chili heat kick',             re: /\b(chili|chile|chilli|bird eye|habanero|jalapeno|serrano|cayenne|gochugaru|sichuan pepper|sichuan|szechuan|mapo|chipotle|harissa|sambal|peri[- ]?peri|scotch bonnet|thai chili|red pepper flake|chili oil|chili paste|hot sauce|sriracha|tabasco|aji amarillo|aji panca|poblano|ancho|guajillo|arbol|aleppo)\b/ },
  { bit: 1 << 1, label: 'Warm sweet-spice aroma',      re: /\b(cinnamon|cardamom|clove|nutmeg|star anise|allspice|five spice|saffron|fennel seed|mace|caraway|juniper|anise)\b/ },
  { bit: 1 << 2, label: 'Earthy toasted spice blend',  re: /\b(cumin|coriander|turmeric|fenugreek|garam masala|curry powder|curry paste|spice mix|tagine|tajine|birria|stifado|paprikash|rendang|ras el hanout|baharat|berbere|paprika|smoked paprika|sumac|za'atar|zaatar|asafoetida|amchur|annatto|achiote|mustard seed|togarashi|shichimi|tandoori|masala|curry leaf|khmeli suneli|advieh|dukkah)\b/ },
  { bit: 1 << 3, label: 'Fresh garden herb lift',      re: /\b(basil|cilantro|mint|parsley|dill|tarragon|thyme|rosemary|oregano|sage|lemongrass|kaffir lime|shiso|scallion|chive|marjoram|chervil|epazote|bay leaf|culantro|perilla)\b/ },
  { bit: 1 << 4, label: 'Deep umami & ferment savor',  re: /\b(soy sauce|fish sauce|miso|oyster sauce|gochujang|doenjang|doubanjiang|shrimp paste|belacan|terasi|anchovy|worcestershire|dashi|kombu|bonito|parmesan|pecorino|truffle|black bean sauce|kimchi|sauerkraut|tamari|hoisin|kecap manis|shaoxing|nori|marmite)\b/ },
  { bit: 1 << 5, label: 'Ginger-garlic aromatic base', re: /\b(ginger|galangal|pandan|garlic|shallot|leek)\b/ },
  { bit: 1 << 6, label: 'Creamy dairy or coconut body',re: /\b(butter|ghee|heavy cream|cream|coconut milk|coconut cream|mascarpone|yogurt|yoghurt|creme fraiche|sour cream|buttermilk|bechamel|ricotta)\b/ },
  { bit: 1 << 7, label: 'Bright citrus & acid tang',   re: /\b(lime|lemon|yuzu|vinegar|tamarind|pomegranate|tomato|white wine|red wine|sherry|cider|calamansi|verjuice|pickle|caper|olive(?!\s+oil))\b/ },
  { bit: 1 << 8, label: 'Smoky charred depth',         re: /\b(smoked|chipotle|bacon|pancetta|chorizo|charred|charcoal|barbecue|bbq|liquid smoke|mezcal|katsuobushi|bonito|wood[- ]?fired|roasted)\b/ },
  { bit: 1 << 9, label: 'Sweet-savory glaze notes',    re: /\b(honey|brown sugar|mirin|hoisin|teriyaki|kecap manis|palm sugar|maple|apricot|raisin|prune|pomegranate molasses|plum sauce|sweet chili|pineapple|jaggery|molasses)\b/ },
];

const SPICE_ACTIVE_BITS = (1 << 0) | (1 << 1) | (1 << 2); // chili + warm spice + earthy spice

function classifySpiceMask(text) {
  if (!text) return 0;
  let m = 0;
  for (let i = 0; i < SPICE_COMBO_PATTERNS.length; i++) {
    if (SPICE_COMBO_PATTERNS[i].re.test(text)) m |= SPICE_COMBO_PATTERNS[i].bit;
  }
  return m;
}

// Strong nudge away from novelty/leftover/fusion/blog-slop titles when clean regional classics exist
const RE_NOVELTY_TITLE = /\b(leftover|leftovers|twist on|fusion|cranberry|pumpkin spice|style toast|pantry|revisited|awesomeness|almost|modern|sheet[- ]?pan|one[- ]?pot|quick and easy|weeknight|dump|shortcut|ten minute|five minute|economical|college student|pie bites|doughnut bites|cake cheesecake|stuffed with grilled|mason jar|apple turkey|schnitzel biscuits|spiced nuts, ricotta|wanna[- ]?be|ala weeble|from out of this|dinner soup|soup sips|peanut[- ]crusted|cardamom[- ]crumbed|grilled coq au vin|bbq meatballs|toast cups|tost makinasinda|sandwich wrap|tortilla pizzas?|christmas tree|spanish enchiladas|giant pancakes|with trotters|anyone can cook|amies |bistro black beans|al vinagre de|roasted grape|javanese peanut pasta|prepare this|deer bologna|hint usulu|jerky|barley biryani|or shrimp|two ways|from scratcheroo|backyard chef|macaroni ratatouille|rarebit macaroni|avocado pesto|butter chicken soup|kangaroo pasta|chicken fritz|chicken dinner)\b/i;
const RE_COCKTAIL_TITLE = /\b(tippler|cocktail|martini|margarita|mojito|sangria|smoothie|milkshake|eggnog|punch|spritz|negroni|daiquiri|bellini|shots)\b/i;

// Serving-temperature & preparation modality cues (distinguishes chilled/poached savory classics from fried/roasted dishes!)
const PREP_CHILLED = 1 << 0;
const PREP_POACHED = 1 << 1;
const PREP_HEAVY_FRY_CHAR = 1 << 2;
const RE_PREP_CHILLED = /\b(chilled|cold|iced|hainanese|khao man gai|bai qie|white cut|saliva chicken|koushui|drunken chicken|zui ji|mushidori|coronation chicken|vitello tonnato|cerkes tavugu|circassian|escabeche|ceviche|tiradito|carpaccio|tartare|gazpacho|salmorejo|vichyssoise|naengmyeon|zaru soba|hiyashi|prawn cocktail|poke|goi cuon|som tum|tarator|kholodnik|okroshka|ga luoc|com ga hoi an|hoi an[- ]style chicken)\b/i;
const RE_PREP_POACHED = /\b(poach|poached|steamed|hainanese|khao man gai|bai qie|white cut|saliva chicken|koushui|drunken chicken|zui ji|poule au pot|blanquette|bollito|samgyetang|baeksuk|cock[- ]a[- ]leekie|canja|waterzooi|yakhni|mushidori|ga luoc|com ga|hoi an[- ]style chicken|molokhia|congee|tavuklu pilav|riz bi djej|freekeh bil djej|oyakodon|kashiwa meshi|kedjenou|coronation chicken|cerkes tavugu|circassian|vitello tonnato)\b/i;

// Generic bare "<Demonym/Place> <Protein/Category>" detector so specific named culinary dishes always beat generic placeholders!
const RE_GENERIC_TAIL_NOUN = /^(chicken|beef|pork|lamb|goat|fish|shrimp|duck|turkey|meat|stew|soup|rice|curry|salad|bread|pie|cake|cakes|noodles|pasta|roast|grill|beans|greens|squash|cabbage|carrot|carrots|dish|dinner|cookies|cutlets|puree|sandwich|burgers?|potatoes|veggies|vegetables|sauce|pickles|porridge|fritters|pastry|dessert)$/;
const RE_GENERIC_PREFIX_FILLER = /^(style|from|african|west|east|south|north|asian|european|homestyle|traditional|classic|authentic|local|country|village|national|spicy|baked|fried|roast|roasted|grilled|boiled|vegetable|veggie|sweet|hot|simple|easy|best|good|melbourne|sydney|moscow|somerset|hunan|szechuan|malacca|seoul|veracruz|idaho|king|ranch)$/;
const RE_TEMPLATE_BLURB = /^(a |an |the )?(beloved|homestyle|zesty|cozy|fragrant|aromatic|luscious|hearty|crispy|creamy|fiery|bright|classic|rich|silky|vibrant|savory|sweet|smoky|tangy|tender|braised|roasted|grilled|steamed|simmered|umami-packed|velvety|lively)\b/i;

// Concrete star vegetables, produce & signature body (so veggie-led & pantry-led dishes find true twins!)
const VEG_PRODUCE_PATTERNS = [
  { bit: 1 << 0,  label: 'Potato & root starch base', re: /\b(potato|potatoes|rosti|latke|gnocchi|aloo|papas|pommes|sweet potato|yam|yuca|cassava|manioc|taro|plantain)\b/ },
  { bit: 1 << 1,  label: 'Eggplant centerpiece',      re: /\b(eggplant|eggplants|aubergine|baingan|brinjal|nasu|berenjena|melanzane|baba ghanoush|imam bayildi|caponata|moussaka)\b/ },
  { bit: 1 << 2,  label: 'Rich tomato base',          re: /\b(tomato|tomatoes|pomodoro|marinara|shakshuka|gazpacho|tomate|passata)\b/ },
  { bit: 1 << 3,  label: 'Leafy greens heart',        re: /\b(spinach|kale|chard|collard|mustard green|bok choy|saag|palak|watercress|arugula|broccoli|rapini|rabe|sorrel|amaranth)\b/ },
  { bit: 1 << 4,  label: 'Cabbage & brassica base',   re: /\b(cabbage|kimchi|sauerkraut|napa|slaw|choucroute|kraut|colcannon|brussels)\b/ },
  { bit: 1 << 5,  label: 'Earthy mushroom base',      re: /\b(mushroom|mushrooms|shiitake|porcini|chanterelle|portobello|enoki|oyster mushroom|champignon|funghi|truffle|morel)\b/ },
  { bit: 1 << 6,  label: 'Sweet & roasted peppers',   re: /\b(bell pepper|poblano|jalapeno|peppers|capsicum|pimento|piquillo|chile relleno|piperade|lecso|shishito|hatch chile)\b/ },
  { bit: 1 << 7,  label: 'Corn & masa base',          re: /\b(corn|maize|polenta|grits|elote|hominy|tamale|arepa|pupusa|choclo|humita|cachapa|masa)\b/ },
  { bit: 1 << 8,  label: 'Squash & zucchini base',    re: /\b(pumpkin|squash|butternut|zucchini|courgette|kabocha|calabaza|calabacitas|ratatouille)\b/ },
  { bit: 1 << 9,  label: 'Root & cauliflower veg',    re: /\b(cauliflower|daikon|radish|turnip|beet|beetroot|carrot|parsnip|celeriac|kohlrabi|lotus root)\b/ },
  { bit: 1 << 10, label: 'Tender stalk & pod veg',    re: /\b(leek|artichoke|asparagus|fennel|okra|bamboo shoot|green bean|string bean|snow pea|sugar snap|peas|edamame|cucumber|papaya)\b/ },
  { bit: 1 << 11, label: 'Creamy coconut & dairy body', re: /\b(coconut milk|coconut cream|heavy cream|sour cream|creme fraiche|yogurt|yoghurt|buttermilk|bechamel|korma|malai|alfredo|carbonara|mascarpone)\b/ },
  { bit: 1 << 12, label: 'Toasted nut & seed richness', re: /\b(peanut|almond|walnut|cashew|pistachio|pine nut|sesame|tahini|hazelnut|pecan|chestnut|satay|mafe|fesenjan|mole|pesto|romesco)\b/ },
  { bit: 1 << 13, label: 'Bright citrus & orchard fruit', re: /\b(lime|lemon|yuzu|tamarind|pomegranate|mango|pineapple|apple|pear|plum|apricot|fig|date|avocado|olive(?!\s+oil)|caper|preserved lemon)\b/ },
];

function classifyVegProduceMask(text, isIngredient = false) {
  if (!text) return 0;
  let m = 0;
  for (let i = 0; i < VEG_PRODUCE_PATTERNS.length; i++) {
    if (VEG_PRODUCE_PATTERNS[i].re.test(text)) m |= VEG_PRODUCE_PATTERNS[i].bit;
  }
  if (!isIngredient && /\bcornmeal\b/.test(text)) m |= (1 << 7);
  return m;
}

// 7x7 Craft-lane cooking method affinity (0=Fresh, 1=Skillet, 2=Charred, 3=Crisp/Fried, 4=Brothy, 5=Baked/Roast, 6=Slow Simmer)
const CRAFT_AFF_LUT = new Float32Array([
  // 0:Fresh  1:Skil  2:Char  3:Crisp 4:Broth 5:Baked 6:Simmer
  1.00, 0.25, 0.25, 0.15, 0.20, 0.10, 0.05, // 0: Fresh & Raw
  0.25, 1.00, 0.58, 0.50, 0.30, 0.35, 0.40, // 1: Quick Skillet
  0.25, 0.58, 1.00, 0.48, 0.15, 0.62, 0.35, // 2: Charred & Grilled
  0.15, 0.50, 0.48, 1.00, 0.10, 0.42, 0.15, // 3: Crisp & Fried
  0.20, 0.30, 0.15, 0.10, 1.00, 0.20, 0.68, // 4: Brothy & Noodle
  0.10, 0.35, 0.62, 0.42, 0.20, 1.00, 0.55, // 5: Baked & Roasted
  0.05, 0.40, 0.35, 0.15, 0.68, 0.55, 1.00, // 6: Slow Simmer
]);

const CRAFT_SHARED_LABELS = [
  'Both fresh & raw',
  'Both quick-skillet tossed',
  'Both charred & grilled',
  'Both crisp & fried',
  'Both brothy & steeped',
  'Both baked & oven-roasted',
  'Both slow-simmered & braised',
];

// High-precision dessert rescue + 15-bit concrete dessert identity (10 forms + 5 flavor families)
const RE_DESSERT_UNAMBIG = /\b(tiramisu|gelato|ice cream|sorbet|sherbet|parfait|brownies?|cheesecakes?|cupcakes?|shortbread|meringues?|marzipan|nougat|pralines?|toffee|brittle|fudge|macarons?|macaroons?|donuts?|doughnuts?|churros?|beignets?|baklava|baklawa|knafeh|kunafa|halva|halwa|gulab jamun|jalebi|kheer|payasam|rasmalai|ladoo|laddu|barfi|burfi|kulfi|pavlova|lamingtons?|cannoli|cannolo|sfogliatell[ae]|panettone|pandoro|panna cotta|zabaglione|profiteroles?|eclairs?|clafoutis?|madeleines?|caneles?|kouign[- ]amann|strudels?|streudels?|apfelstrudel|apfelkuchen|appeltaart|appelflappen|stollen|elisenlebkuchen|lebkuchen|brigadeiros?|quindim|cocada|pudim|alfajor|alfajores|tres leches|dulce de leche|picarones|mazamorra|suspiro|daifuku|dorayaki|taiyaki|wagashi|castella|anmitsu|kakigori|bingsu|hotteok|songpyeon|yakgwa|mooncakes?|tangyuan|egg tarts?|pastel de nata|pasteis de nata|cendol|halo[- ]halo|leche flan|bibingka|biko|bilo[- ]bilo|mango sticky rice|khanom tom|kanom krok|kanom piak poon|khanom chan|basbousa|maamoul|umm ali|lokma|loukoumades|melomakarona|galaktoboureko|milopita|kazan dibi|malva pudding|koeksister|melktert|mandazi|puff puff|chin chin|medovik|syrniki|zeppole|bomboloni|sfin[cg]i|babka|rugelach|hamantaschen|paczki|makowiec|falooda|shrikhand|modak|mysore pak|sandesh|rasgulla|malpua|gajar halwa|sooji halwa|kesari|chikki|kaju katli|rice pudding|bread pudding|apple crisp|cobbler|crumble|cinnamon rolls?|kardemummabullar|kanelbulle|semla|aebleskiver|stroopwafel|oliebollen|speculaas|tarte tatin|mille[- ]feuille|paris[- ]brest|opera cake|baba au rhum|financiers?|palmiers?|fraisier|genoise|far breton|bolinho de chuva|beijinho|cajuzinho|turron|ensaimada|polvoron|mantecado|natillas|arroz con leche|crema catalana|torrijas|bunuelos?|sopapillas?|capirotada|cajeta|jericalla|concha|pan dulce|queijada|arroz doce|sonhos|rabanada|serradura|bolo rei|pao de lo|sheer khurma|firni|firnee|sel roti|nepali peda|baursak|zhent|thiakry|degue|bortsoki|churchkhela|lokum|turkish delight|kaiserschmarrn|poffertjes|sachertorte|flan|custard|mousse|torte|cookies?|anzac biscuits?|waffles?|crepes?|scones?|muffins?|french toast|pain perdu|sweet bread|banana bread|trifle|posset|syllabub|semifreddo|affogato|granita|paletas?|sundaes?|banoffee|amaretti|cantucci|biscotti|galette des rois|pave|shaker delight|kringle|truffles?|briouat|chebakia|bavarian cream|bavarois|budino|bonet|sago pudding|nama chocolate|tartuf[io]|scottish tablet|bavarian mints|kulkuls?|malasadas?|kedi dili|tsoureki|vasilopita|pandespania|milky loaf|cuca|kuchen|sutlac|sutlaci|mahalabia|muhallebi|revani|kataifi)\b/i;
const RE_DESSERT_SOFT = /\b(cakes?|pies?|tarts?|tarte|tartlets?|taart|puddings?|pastry|pastries|pancakes?|mochi|blintz|kolache|brioche|danish|galette|kuih|kue|gateau|tarta|torta|bolo|kek|keki|gache|damper|pastasi|pastafrola|pasta frola|meetha)\b/i;
const RE_DESSERT_SAVORY_BLOCK = /\b(chicken|beef|pork|lamb|mutton|veal|duck|turkey|bacon|ham|prosciutto|sausage|chorizo|salami|fish|salmon|tuna|cod|shrimp|prawn|crab|lobster|clam|mussel|oyster|squid|octopus|meat|steak|shepherd|cottage|pot pie|meat pie|macaroni pie|haggis|tourtiere|quiche|spinach|onion|garlic|mushroom|(?<!sweet\s)potato|scallion|kimchi|savory|savoury|curry|stew|soup|broth|noodle|naengmyeon|pizza|burger|taco|chili|chilli|frito|maque choux|bobotie|papa|choclo|chucho|piment|loh bak|kanom jeen|khanom jeen|rice cake|tteokbokki|dosa|okonomiyaki|jeon|banh xeo|latke|rosti|arepa|pupusa|caviar|smoked|spanakopita|tiropita|burek|borek|bourek|boregi|khachapuri|ozoni|chawanmushi|yam cake|turnip cake|radish cake|taro cake|black pudding|blood pudding|yorkshire pudding|pease pudding|corn pudding|pie floater|tempeh|tofu|bean|lentil|chickpea|jalapeno|tomato|cheese pies?|cheese truffles?|cheese bunuelos|cheese & olive|cheese fondue|scrambled|feta|meatball|kofta|kebab|samosa|gyoza|ravioli|lasagna|frittata|omelet|omelette|shakshuka|poutine|nachos|quesadilla|burrito|enchilada|tostada|tamale|scallion pancake|kimchi pancake|potato pancake|mung bean|kuih siput|pao de queijo|green corn|cheese biscuit|buttermilk biscuit|missouri biscuit|pretzels?|jerusalem bagel|cornbread|slaw|arugula|frisee|croutons?|cranberry sauce|(?<!fruit\s)salad)\b/i;
const RE_SWEET_PASTA_TITLE = /\b(kedi dili|pastafrola|pasta frola|pastasi|muzlu .*pasta|cikolatali .*pasta|cilekli .*pasta)\b/i;
const RE_HARD_SAVORY_ING = /\b(chicken|beef|pork|lamb|mutton|veal|duck|turkey|bacon|ham|prosciutto|sausage|chorizo|fish|salmon|tuna|cod|shrimp|prawn|crab|lobster|anchovy|garlic|onion|shallot|scallion|leek|soy sauce|fish sauce|oyster sauce|cumin|turmeric|curry|garam masala|tomato|broth|stock|mustard|worcestershire|miso|kimchi|mushroom|celery|spinach|cabbage|(?<!sweet\s)potato|eggplant|broccoli|cauliflower)\b/i;
const RE_SOFT_SAVORY_ING = /\b(chili|chilli|jalapeno|cayenne|paprika|vinegar|cilantro|parsley|dill|oregano|thyme|rosemary|basil|black pepper|bell pepper)\b/i;
const RE_SWEET_CUE_ING = /\b(sugar|brown sugar|powdered sugar|honey|maple syrup|chocolate|cocoa|vanilla|condensed milk|caramel|jam|marzipan|whipped cream|custard|ice cream|cinnamon|cardamom|nutmeg|rose water|orange blossom|molasses|jaggery|palm sugar|date|raisin|strawberry|blueberry|raspberry|apple|pear|peach|apricot|mango|banana|plantain)\b/i;

const DESSERT_FORM_PATTERNS = [
  { bit: 1 << 14, label: 'Both sweet rice & grain puddings', re: /\b(arroz con leche|arroz doce|sutlac|sutlaci|kheer|payasam|rice pudding|sticky rice|sweet rice|risotto pudding|tapioca|sago|bilo[- ]bilo|bubur|pulut hitam|firni|firnee|sheer khurma|thiakry|degue|biko|mazamorra)\b/ },
  { bit: 1 << 0,  label: 'Both cakes & tortes',            re: /\b((?<!vettu\s)cakes?|tortes?|gateau|bolo|tarta|cheesecakes?|sponge(?!\s+candy)|chiffon|castella|medovik|tres leches|brownies?|blondies?|cupcakes?|muffins?|shortcake|lamingtons?|victoria|sachertorte|opera|genoise|cuca|(?<!leb\s)kuchen|apfelkuchen|kek|keki|pandespania|kedi dili|pastasi|roll cake|swiss roll|apple roll|sharlotka)\b/ },
  { bit: 1 << 1,  label: 'Both pies & tarts',              re: /\b(pies?|tarts?|tarte|tartlets?|taart|appeltaart|klappertaart|klappertert|galettes?|crostata|clafoutis?|cobblers?|crumbles?|crisp|strudels?|streudels?|apfelstrudel|pastel de nata|pasteis de nata|egg tarts?|melktert|tarte tatin|banoffee|key lime|pecan pie|apple pie|bakewell|linzer|frangipane|kringle|milopita|bougatsa|far breton|pastafrola|pasta frola|turnovers?|hand pie|tarta de [a-z\s]*(manzana|pera|limon|fresa|cereza|fruta|calabaza))\b/ },
  { bit: 1 << 2,  label: 'Both fried sweet pastries',      re: /\b(churros?|donuts?|doughnuts?|beignets?|zeppole|bomboloni|sfin[cg]i|paczki|oliebollen|lokma|loukoumades|jalebi|gulab jamun|malpua|puff puff|mandazi|koeksister|picarones|bunuelos?|sopapillas?|funnel cake|vettu cake|malasadas?|fritters?|sel roti|baursak|bortsoki|bolinho de chuva|sonhos|rabanada|torrijas|turon|hotteok|chebakia|chak-chak|vdolky)\b/ },
  { bit: 1 << 3,  label: 'Both layered & flaky pastries',  re: /\b(baklava|baklawa|knafeh|kunafa|sfogliatell[ae]|cannoli|cannolo|mille[- ]feuille|napoleon|croissants?|kouign[- ]amann|danish|palmiers?|galaktoboureko|kataifi|basbousa|revani|eclairs?|profiteroles?|choux|paris[- ]brest|ensaimada|puff pastry|phyllo|filo|briouat|appelflappen)\b/ },
  { bit: 1 << 4,  label: 'Both creamy custards & puddings',re: /\b(puddings?|pouding|custards?|flan|creme brulee|panna cotta|mousse|tiramisu|zabaglione|trifle|parfait|natillas|crema catalana|leche flan|pudim|quindim|malva|rasmalai|shrikhand|bread pudding|umm ali|mahalabia|muhallebi|kazan dibi|cendol|halo[- ]halo|suspiro|posset|syllabub|pave|serradura|bavarian cream|bavarois|budino|bonet|jericalla|haupia|akok|curd|fool|blancmange|bananas foster)\b/ },
  { bit: 1 << 5,  label: 'Both frozen & chilled treats',   re: /\b(ice[- ]?cream|gelato|sorbet|sherbet|granita|kulfi|bingsu|kakigori|semifreddo|affogato|sundaes?|frozen|popsicles?|paletas?|falooda|anmitsu|cassata|baked alaska|dondurma|snow cone|shaved ice)\b/ },
  { bit: 1 << 6,  label: 'Both cookies & crisp bites',     re: /\b(cookies?|biscuits?|shortbread|macarons?|macaroons?|biscotti|cantucci|alfajor|alfajores|polvoron|mantecado|speculaas|stroopwafel|madeleines?|financiers?|elisenlebkuchen|leb\s*kuchen|pryanik|rugelach|hamantaschen|maamoul|melomakarona|kourabiedes|nanaimo|flapjack|anzac|gingerbread|amaretti|tuile|yakgwa|mooncakes?|kulkuls?|brittle|chikki|nougat|turron|sables?|wafers?|snickerdoodles?|granola|bars|squares)\b/ },
  { bit: 1 << 7,  label: 'Both soft confections & truffles', re: /\b(brigadeiros?|beijinho|cajuzinho|truffles?|fudge|marzipan|halva|halwa|ladoo|laddu|barfi|burfi|peda|kaju katli|mysore pak|sandesh|rasgulla|modak|mochi|daifuku|dorayaki|taiyaki|wagashi|tangyuan|songpyeon|kuih|kue|bibingka|puto|khanom|kanom|cocada|dulce de leche|cajeta|lokum|turkish delight|churchkhela|zhent|pavlova|nama chocolate|tartuf[io]|scottish tablet|bavarian mints|candy|marshmallow|bonbon)\b/ },
  { bit: 1 << 8,  label: 'Both sweet breads & griddle bakes', re: /\b(pancakes?|hotcakes?|dutch baby|waffles?|crepes?|blintz|syrniki|sirniki|aebleskiver|poffertjes|kaiserschmarrn|french toast|pain perdu|scones?|brioche|cinnamon rolls?|sweet rolls?|kardemummabullar|kanelbulle|semla|kolaches?|pan dulce|concha|sweet bread|(?:banana|mango|zucchini|pumpkin|apple|cranberry|date|nut|fruit|cardamom|easter) bread|hot cross bun|challah|gache|damper|milky loaf|panettone|pandoro|babka|stollen|tsoureki|vasilopita)\b/ },
];

const DESSERT_FLAV_PATTERNS = [
  { bit: 1 << 9,  label: 'Chocolate & coffee notes',       re: /\b(chocolate|cocoa|cacao|espresso|coffee|mocha|tiramisu|nutella|ganache|brownies?|brigadeiros?)\b/ },
  { bit: 1 << 10, label: 'Orchard & berry fruit notes',    re: /\b(apple|milopita|pear|berry|strawberry|blueberry|raspberry|cherry|peach|apricot|plum|lemon|lime|orange|yuzu|fig|date|raisin|cranberry|rhubarb|pumpkin)\b/ },
  { bit: 1 << 11, label: 'Toasted nut sweetness',          re: /\b(almond|pistachio|walnut|hazelnut|pecan|peanut|cashew|sesame|tahini|marzipan|praline|chestnut|pine nut)\b/ },
  { bit: 1 << 12, label: 'Warm spice & floral notes',      re: /\b(cinnamon|cardamom|vanilla|nutmeg|clove|ginger|saffron|rose water|rosewater|orange blossom|anise|matcha|green tea)\b/ },
  { bit: 1 << 13, label: 'Caramel, honey & creamy richness', re: /\b(caramel|honey|maple|dulce de leche|condensed milk|mascarpone|ricotta|cream cheese|whipped cream|custard|heavy cream|butterscotch|toffee|molasses|jaggery|palm sugar)\b/ },
  { bit: 1 << 15, label: 'Tropical & coconut richness',    re: /\b(mango|coconut|banana|plantain|pineapple|passionfruit|papaya|pandan|ube)\b/ },
];

const DESSERT_FORM_MASK = 0x41FF; // bits 0..8 + bit 14 (sweet_rice_grain_pudding)
const DESSERT_FLAV_MASK = 0xBE00; // bits 9..13 + bit 15 (tropical & coconut)
const RE_DESSERT_FALLBACK_CONF = /\b(caramel|toffee|praline|meringues?)\b/;

function classifyDessertMask(text) {
  if (!text) return 0;
  let m = 0;
  for (let i = 0; i < DESSERT_FORM_PATTERNS.length; i++) {
    if (DESSERT_FORM_PATTERNS[i].re.test(text)) m |= DESSERT_FORM_PATTERNS[i].bit;
  }
  // Only treat caramel/toffee/praline/meringue as a confection form when no cake/pie/tart/custard form matched
  if ((m & DESSERT_FORM_MASK) === 0 && RE_DESSERT_FALLBACK_CONF.test(text)) {
    m |= (1 << 7);
  }
  for (let i = 0; i < DESSERT_FLAV_PATTERNS.length; i++) {
    if (DESSERT_FLAV_PATTERNS[i].re.test(text)) m |= DESSERT_FLAV_PATTERNS[i].bit;
  }
  return m;
}

// --- 64-Bit Concrete Hero-Ingredient Engine (Star Fruits, Sweet Heroes & Savory Star Produce) ---
// Distinct bits so apple NEVER gets lumped with date/lemon/berry/pumpkin, and eggplant/mushroom/potato lock cleanly!
const HERO_LO_PATTERNS = [
  // 0..19: Concrete fruits, squash & orchard/tropical stars (20 distinct bits)
  { bit: 1 << 0,  label: 'Same apple heart',               re: /\b(apples?|applesauce|bramley apple|smith apple|apple butter|apple cider(?!\s+vinegar)|apple juice|apfel|apfelstrudel|apfelkuchen|apfeltorte|apfelmus|apfelpfannkuchen|apfelringe|apfeltaschen|pommes?|mela|mele|manzanas?|maca|macas|milopita|appel|appels|appeltaart|appelflappen|appelgebak|appelbollen|appelbeignets|appelkaka|appelpaj|ringo|elma|jablk\w*|yablok\w*|sharlotka|szarlotka|tarte tatin|alma pongyolaban)\b/ },
  { bit: 1 << 1,  label: 'Same pear heart',                re: /\b(pears?|asian pear|poires?|birne|birnen|pera|pere|nashi)\b/ },
  { bit: 1 << 2,  label: 'Same cherry heart',              re: /\b(cherry(?!\s+(tomato|pepper))|cherries|tart cherry|kirsch|cerise|cerises|ciliegia|ciliegie|cereza|cerezas|visne|griotte|morello|maraschino|black forest|schwarzwalder)\b/ },
  { bit: 1 << 3,  label: 'Same stone fruit heart',         re: /\b(peach|peaches|apricot|apricots|dried apricot|nectarine|nectarines|peche|peches|pfirsich|melocoton|pesca|kayisi|marille|marillen)\b/ },
  { bit: 1 << 4,  label: 'Same plum & prune heart',        re: /\b(plums?(?!\s+tomato)|prunes?|dried prune|dried plum|sour plum|zwetschge\w*|pflaume\w*|mirabelle|damson|ciruela|prugna|sliv\w*|murdum erikli)\b/ },
  { bit: 1 << 5,  label: 'Same strawberry heart',          re: /\b(strawberry|strawberries|fraise|fraises|fraisier|erdbeer\w*|fragol\w*|fresa|fresas|cilek|cilekli|ichigo)\b/ },
  { bit: 1 << 6,  label: 'Same blueberry heart',           re: /\b(blueberry|blueberries|myrtille|heidelbeer\w*|mirtill\w*|arandano|bilberry)\b/ },
  { bit: 1 << 7,  label: 'Same berry heart',               re: /\b(raspberry|raspberries|blackberry|blackberries|boysenberry|marionberry|loganberry|lingonberry|lingonberries|cloudberry|cranberry|cranberries|partridgeberry|gooseberry|gooseberries|framboise|himbeer\w*|lampone|mora|mures)\b/ },
  { bit: 1 << 8,  label: 'Same lemon brightness',          re: /\b(lemons?(?!\s*(grass|pepper))|juice lemon|zest lemon|lemon rind|lemon peel|preserved lemon|lemon myrtle|one lemon|citron|zitrone|zitronen|limone|limoncello|limon|yuzu)\b/ },
  { bit: 1 << 9,  label: 'Same lime brightness',           re: /\b(limes?(?!\s+leaf)|key lime|juice lime|dried lime|calamansi|limette)\b/ },
  { bit: 1 << 10, label: 'Same citrus orange notes',       re: /\b(oranges?(?!\s+blossom)|blood orange|sour orange|orange peel|orange rind|orange liqueur|tangerine|mandarin|clementine|kumquat|arancia|naranja|portakal|mikan|grand marnier|cointreau)\b/ },
  { bit: 1 << 11, label: 'Same mango heart',               re: /\b(mango|mangoes|mangos|green mango|dried mango|mangue)\b/ },
  { bit: 1 << 12, label: 'Same banana heart',              re: /\b(banana|bananas|green banana|plantain|plantains|banoffee|platano|muzlu|pisang)\b/ },
  { bit: 1 << 13, label: 'Same pineapple heart',           re: /\b(pineapple|pineapples|ananas|pina)\b/ },
  { bit: 1 << 14, label: 'Same coconut richness',          re: /\b(coconut(?!\s+(oil|vinegar))|coco|cocada|haupia|klappertert|beijinho|kaya|nariyal|kerisik)\b/ },
  { bit: 1 << 15, label: 'Same pumpkin & squash heart',    re: /\b(pumpkin|butternut|kabocha|calabaza|kurbis|zucca|kabak|citrouille|potiron|acorn squash)\b/ },
  { bit: 1 << 16, label: 'Same fig heart',                 re: /\b(figs?|dried fig|figue|figues|feige|fico|higo|incir)\b/ },
  { bit: 1 << 17, label: 'Same date sweetness',            re: /\b(dates?|medjool|dattes?|datteln?|khajoor)\b/ },
  { bit: 1 << 18, label: 'Same raisin & currant notes',    re: /\b(raisins?|currants?|dried currant|sultanas?)\b/ },
  { bit: 1 << 19, label: 'Same rhubarb tartness',          re: /\b(rhubarb|rhabarbe|rhabarber)\b/ },
  // 20..31: Iconic sweet heroes (chocolate, coffee, matcha, nuts, cheese, sweet rice)
  { bit: 1 << 20, label: 'Same chocolate heart',           re: /\b(chocolate|white chocolate|semi-sweet chocolate|chocolat|cioccolato|schokolad\w*|cikolat\w*|cocoa|cacao|gianduja|nutella|ganache|brownies?|brigadeiros?|sachertorte|fudge|bonet|opera cake|mocha|devil'?s food)\b/ },
  { bit: 1 << 21, label: 'Same coffee & espresso notes',   re: /\b(coffee|strong coffee|espresso|mocha|tiramisu|affogato|cappuccino|kaffee|kahve|kopi|caffe|opera cake)\b/ },
  { bit: 1 << 22, label: 'Same matcha & green tea notes',  re: /\b(matcha|green tea|hojicha|sencha)\b/ },
  { bit: 1 << 23, label: 'Same pistachio richness',        re: /\b(pistachio|pistachios|pistache|pistacchio|fistik|fistikli)\b/ },
  { bit: 1 << 24, label: 'Same almond & marzipan heart',   re: /\b(almond|almonds|almond extract|marzipan|frangipane|bakewell|amaretti|amaretto|amande|mandel|mandorla|almendra|badem|badam)\b/ },
  { bit: 1 << 25, label: 'Same hazelnut richness',         re: /\b(hazelnut|hazelnuts|filbert|noisette|nocciola|gianduja|nutella|haselnuss|findik)\b/ },
  { bit: 1 << 26, label: 'Same walnut & pecan crunch',     re: /\b(walnut|walnuts|pecan|pecans|noix|walnuss|noci|nuez|ceviz)\b/ },
  { bit: 1 << 27, label: 'Same peanut richness',           re: /\b(peanuts?(?!\s+oil)|peanut butter|peanut sauce|groundnut|cacahuete|arachide)\b/ },
  { bit: 1 << 28, label: 'Same chestnut warmth',           re: /\b((?<!water\s)chestnuts?|chestnut flour|marron|marrons|castagna|castana|kestane)\b/ },
  { bit: 1 << 29, label: 'Same sesame & tahini depth',     re: /\b(sesame(?!\s+oil)|sesame seed|tahini|halva|halwa|goma|susam|benne seed)\b/ },
  { bit: 1 << 30, label: 'Same creamy cheese heart',       re: /\b(cheesecakes?|cream cheese|mascarpone|ricotta|quark|cottage cheese|queso|knafeh|kunafa|syrniki|sirniki|cassata|cannoli|tarta de queso|melopita|paneer|rasmalai|rasgulla|sandesh)\b/ },
  { bit: 1 << 31, label: 'Same sticky rice heart',         re: /\b(sticky rice|glutinous rice|sweet rice|arroz con leche|arroz doce|sutlac|sutlaci|kheer|payasam|rice pudding|risalamande|biko|bibingka|puto|mochi|daifuku|tangyuan|songpyeon|firni|firnee|sheer khurma)\b/ },
];

const HERO_HI_PATTERNS = [
  // 0..7: Sweet aromatics, honey, caramel & warm spices
  { bit: 1 << 0,  label: 'Same honey sweetness',           re: /\b(honey|heather honey|manuka honey|thyme honey|miel|honig|medovik|melomakarona|chak-chak|pryanik)\b/ },
  { bit: 1 << 1,  label: 'Same caramel richness',          re: /\b(caramel|dulce de leche|cajeta|arequipe|manjar|butterscotch|toffee|banoffee|maple|maple syrup|alfajor|alfajores|creme caramel)\b/ },
  { bit: 1 << 2,  label: 'Same cinnamon warmth',           re: /\b(cinnamon|ceylon cinnamon|cinnamon powder|kanel\w*|canela|zimt|cannelle|tarcin|dalchini|snickerdoodle)\b/ },
  { bit: 1 << 3,  label: 'Same cardamom aroma',            re: /\b(cardamom|black cardamom|cardamom seed|cardamom powder|kardemumma\w*|elaichi|elachi|kardamom)\b/ },
  { bit: 1 << 4,  label: 'Same saffron aroma',             re: /\b(saffron|saffron strand|zafran|azafran|zafferano|kesar|kesari)\b/ },
  { bit: 1 << 5,  label: 'Same ginger warmth',             re: /\b(ginger|ginger paste|ginger powder|thumb ginger|gingerbread|lebkuchen|speculoos|speculoo|gingersnap|galangal)\b/ },
  { bit: 1 << 6,  label: 'Same vanilla warmth',            re: /\b(vanilla|vanilla essence|vanilla sugar|vanille|vainilla|vaniglia)\b/ },
  { bit: 1 << 7,  label: 'Same floral aroma',              re: /\b(rose water|rosewater|rose petal|orange blossom|pandan|lavender|mastic|kewra)\b/ },
  // 8..27: Savory star produce & concrete hero bases (20 distinct bits)
  { bit: 1 << 8,  label: 'Same potato centerpiece',        re: /\b((?<!sweet\s)potato|(?<!sweet\s)potatoes|rosti|latkes?|boxty|kartoffel\w*|papas|patatas|pommes de terre|aloo|alu|colcannon|gnocchi|hash browns?|tater tot|french fry|kartopilis|reibekuchen|rievkooche|tortilla espanola)\b/ },
  { bit: 1 << 9,  label: 'Same sweet potato heart',        re: /\b(sweet potato|sweet potatoes|yams?|camote|batata|boniato|ube|kumara)\b/ },
  { bit: 1 << 10, label: 'Same eggplant centerpiece',      re: /\b(eggplant|eggplants|aubergine|baingan|brinjal|nasu|berenjena|melanzane|baba ghanoush|imam bayildi|caponata|moussaka|zaalouk|mirza ghasemi|kashke bademjan|hunkar begendi|mutabbal|patlican|karniyarik)\b/ },
  { bit: 1 << 11, label: 'Same mushroom centerpiece',      re: /\b(mushroom|mushrooms|wild mushroom|black mushroom|shiitake|porcini|chanterelle|portobello|enoki|oyster mushroom|champignon|funghi|morel|wood ear|matsutake|huitlacoche|cremini)\b/ },
  { bit: 1 << 12, label: 'Same tomato heart',              re: /\b(tomato|tomatoes|cherry tomato|sun-dried tomato|pomodoro|marinara|shakshuka|gazpacho|salmorejo|tomate|passata|pisto|menemen|caprese|amatriciana|arrabbiata|tomatillo)\b/ },
  { bit: 1 << 13, label: 'Same leafy greens heart',        re: /\b(spinach|water spinach|palak|saag|spanakopita|kale|chard|swiss chard|collard|mustard green|bok choy|watercress|arugula|rapini|rabe|sorrel|cavolo nero|escarole|turnip green)\b/ },
  { bit: 1 << 14, label: 'Same cabbage & kraut base',      re: /\b(cabbage|napa cabbage|black cabbage|kimchi|sauerkraut|slaw|choucroute|kraut|colcannon|brussels|golabki|sarmale|kapustnica)\b/ },
  { bit: 1 << 15, label: 'Same cauliflower & broccoli base', re: /\b(cauliflower|gobi|gobhi|broccoli|broccoli rabe|romanesco)\b/ },
  { bit: 1 << 16, label: 'Same corn & masa heart',         re: /\b(corn(?!\s*(starch|oil|syrup)|ed\b)|kernel corn|creamed corn|cream-style corn|white corn|yellow corn|cornmeal|yellow cornmeal|white cornmeal|corn meal|corn flour|cornbread|corn masa|corn tortilla|maize|polenta|grits|elote|hominy|tamales?|arepas?|pupusas?|choclo|humita|cachapa|masa|uchepos)\b/ },
  { bit: 1 << 17, label: 'Same roasted pepper base',       re: /\b(bell pepper|poblano|poblano chili|capsicum|pimento|piquillo|chile relleno|piperade|lecso|shishito|roasted red pepper|sweet pepper|yellow pepper|green pepper|stuffed pepper)\b/ },
  { bit: 1 << 18, label: 'Same avocado richness',          re: /\b(avocado|guacamole|aguacate|palta)\b/ },
  { bit: 1 << 19, label: 'Same chickpea heart',            re: /\b(chickpea|chickpeas|chickpea flour|besan|garbanzo|hummus|falafel|chana|channa|chole|socca|farinata)\b/ },
  { bit: 1 << 20, label: 'Same lentil heart',              re: /\b(lentil|lentils|red lentil|dal|daal|dahl|urad dal|masoor|moong|toor|mujaddara|khichdi|sambar|rasam)\b/ },
  { bit: 1 << 21, label: 'Same hearty bean base',          re: /\b(black bean|kidney bean|pinto bean|white bean|cannellini|fava|fava bean|broad bean|mung bean|black-eyed pea|black-eyed peas|rajma|ful medames|cassoulet|feijoada|frijoles|haricot|refried bean|baked bean|azuki|red bean|runner bean|cowpea|fasolada|ribollita|pasta e fagioli|bean stew)\b/ },
  { bit: 1 << 22, label: 'Same olive brine depth',         re: /\b(olives?(?!\s+oil)|tapenade|puttanesca)\b/ },
  { bit: 1 << 23, label: 'Same tender garden veg',         re: /\b(artichoke|artichokes|asparagus|white asparagus|fennel(?!\s+seed))\b/ },
  { bit: 1 << 24, label: 'Same okra base',                 re: /\b(okra|bhindi|bamia)\b/ },
  { bit: 1 << 25, label: 'Same beet earthiness',           re: /\b(beets?|beetroot|borscht|borsch|remolacha|barbabietola)\b/ },
  { bit: 1 << 26, label: 'Same carrot sweetness',          re: /\b(carrots?|gajar|zanahoria|carote|karotte)\b/ },
  { bit: 1 << 27, label: 'Same tropical root starch',      re: /\b(taro|cassava|yuca|manioc|cocoyam|dasheen|breadfruit|fufu|tapioca|sago)\b/ },
];

// Concrete Hero Family Bitmasks (for graceful fallback when target country has 0 dishes with the exact hero)
const HERO_ORCHARD_LO  = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 16) | (1 << 19); // apple, pear, cherry, peach/apricot, plum/prune, fig, rhubarb
const HERO_BERRY_LO    = (1 << 5) | (1 << 6) | (1 << 7); // strawberry, blueberry, raspberry/blackberry/cranberry
const HERO_CITRUS_LO   = (1 << 8) | (1 << 9) | (1 << 10); // lemon, lime, orange
const HERO_TROPICAL_LO = (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14); // mango, banana, pineapple, coconut
const HERO_FRUIT_ALL_LO = HERO_ORCHARD_LO | HERO_BERRY_LO | HERO_CITRUS_LO | HERO_TROPICAL_LO | (1 << 15) | (1 << 17) | (1 << 18);
const HERO_DARK_LO     = (1 << 20) | (1 << 21) | (1 << 22); // chocolate, coffee, matcha
const HERO_NUT_LO      = (1 << 23) | (1 << 24) | (1 << 25) | (1 << 26) | (1 << 27) | (1 << 28) | (1 << 29);
const HERO_SAVORY_PROD_HI = 0x0FFFFF00; // Hi bits 8..27 (potato .. taro/cassava)
const HERO_SWEET_AROM_HI  = 0x000000BF; // Hi bits 0..5, 7 (honey, caramel, cinnamon, cardamom, saffron, ginger, floral; excludes plain vanilla bit 6 unless solo)
const HERO_SWEET_HEAD_HI  = HERO_SWEET_AROM_HI | HERO_SAVORY_PROD_HI; // sweet aromatics + produce used in sweet bakes (carrot cake, sweet potato pie)

const RE_HERO_ACC_SPLIT = /\b(with|con|served with|topped with)\b/;
const RE_HERO_STANDALONE_FORM = /\b(churros?|donuts?|doughnuts?|beignets?|loukoumades|lokma|gulab jamun|jalebi|bunuelos?|oliebollen|baklava|cannoli|tiramisu|creme brulee|panna cotta|flan|panettone|pavlovas?|lamingtons?|waffles?|crepes?)\b/;

function classifyHeroLo(text) {
  if (!text) return 0;
  let m = 0;
  for (let i = 0; i < HERO_LO_PATTERNS.length; i++) {
    if (HERO_LO_PATTERNS[i].re.test(text)) m |= HERO_LO_PATTERNS[i].bit;
  }
  return m >>> 0;
}

function classifyHeroHi(text) {
  if (!text) return 0;
  let m = 0;
  for (let i = 0; i < HERO_HI_PATTERNS.length; i++) {
    if (HERO_HI_PATTERNS[i].re.test(text)) m |= HERO_HI_PATTERNS[i].bit;
  }
  return m >>> 0;
}

function classifyTitleHero(nFold, isSweet) {
  if (!nFold) return { lo: 0, hi: 0, allLo: 0, allHi: 0 };
  const allLo = classifyHeroLo(nFold);
  const allHi = classifyHeroHi(nFold);
  const m = RE_HERO_ACC_SPLIT.exec(nFold);
  if (!m) return { lo: allLo, hi: allHi, allLo, allHi };
  const headStr = nFold.slice(0, m.index).trim();
  const hLo = classifyHeroLo(headStr);
  const hHi = classifyHeroHi(headStr);
  // If head noun already names a non-cheese star hero (e.g. "Apple Cuca with Dulce de Leche", "Tarte Tatin with Brandy Cream"), keep head as headline hero!
  // If head only names dairy/cheese (e.g. "Ricotta Hotcakes With Banana", "Tarta de Queso con Mermelada de Fresa") and tail names a star fruit, keep BOTH!
  if (hLo !== 0 || hHi !== 0) {
    const tailFruit = (allLo & ~hLo) & HERO_FRUIT_ALL_LO;
    if ((hLo & ~(1 << 30)) === 0 && tailFruit !== 0) {
      return { lo: (hLo | tailFruit) >>> 0, hi: hHi, allLo, allHi };
    }
    return { lo: hLo, hi: hHi, allLo, allHi };
  }
  // If head noun is an iconic standalone dessert form (e.g. "Churros con Chocolate"), keep accompaniment in dishHero only!
  if (isSweet === 1 && RE_HERO_STANDALONE_FORM.test(headStr)) {
    return { lo: 0, hi: 0, allLo, allHi };
  }
  return { lo: allLo, hi: allHi, allLo, allHi };
}

function heroFamilyMaskLo(lo) {
  let fam = 0;
  if (lo & HERO_ORCHARD_LO) fam |= HERO_ORCHARD_LO;
  if (lo & HERO_BERRY_LO) fam |= HERO_BERRY_LO;
  if (lo & HERO_CITRUS_LO) fam |= HERO_CITRUS_LO;
  if (lo & HERO_TROPICAL_LO) fam |= HERO_TROPICAL_LO;
  if (lo & HERO_DARK_LO) fam |= HERO_DARK_LO;
  if (lo & HERO_NUT_LO) fam |= HERO_NUT_LO;
  return fam >>> 0;
}

// --- Static Palate & Craft Constants ---

const RAD = Math.PI / 180;

// 6-axis polar flavor compass: [rich, fiery, bright, savory, aromatic, sweet]
// posW focuses directional pull cleanly on the target axis so dropping an opposite axis cannot fake a pull!
const PALATE_SECTORS = [
  { id: 'spicy', label: 'Spicy', shortLabel: 'Spicy', angleDeg: -90, delta: [0.00, 1.00, 0.06, 0.10, 0.18, -0.35], posW: [0.00, 0.90, 0.00, 0.00, 0.10, 0.00], cue: 'chili heat & kick' },
  { id: 'rich', label: 'Rich', shortLabel: 'Rich', angleDeg: -30, delta: [1.00, -0.05, -0.35, 0.22, 0.05, 0.05], posW: [0.88, 0.00, 0.00, 0.12, 0.00, 0.00], cue: 'creamy richness & body' },
  { id: 'savory', label: 'Savory', shortLabel: 'Savory', angleDeg: 30, delta: [0.22, 0.04, -0.10, 1.00, 0.06, -0.40], posW: [0.12, 0.00, 0.00, 0.88, 0.00, 0.00], cue: 'deep roasted umami' },
  { id: 'sweet', label: 'Sweet', shortLabel: 'Sweet', angleDeg: 90, delta: [0.08, -0.55, 0.04, -0.40, 0.04, 1.00], posW: [0.00, 0.00, 0.00, 0.00, 0.00, 1.00], cue: 'gentle sweetness & mildness' },
  { id: 'tangy', label: 'Tangy', shortLabel: 'Tangy', angleDeg: 150, delta: [-0.35, 0.05, 1.00, -0.08, 0.12, -0.05], posW: [0.00, 0.00, 0.92, 0.00, 0.08, 0.00], cue: 'bright citrus & acidity' },
  { id: 'aromatic', label: 'Aromatic', shortLabel: 'Aromatic', angleDeg: -150, delta: [-0.15, 0.00, 0.20, -0.05, 1.00, 0.04], posW: [0.00, 0.00, 0.08, 0.00, 0.92, 0.00], cue: 'fresh herbs & fragrant spice' },
].map((s) => ({
  ...s,
  angleRad: s.angleDeg * RAD,
  ux: Math.cos(s.angleDeg * RAD),
  uy: Math.sin(s.angleDeg * RAD),
}));

// Technique bitmasks (indices match atlas.techniques 0..23)
// 0:Simmer 1:Braise 2:Stir-Fry 3:Sear 4:Roast 5:Bake 6:Grill 7:Crisp-Fry 8:Steam 9:Poach 10:Boil
// 11:Emulsify 12:Glaze 13:Velvet 14:Marinate 15:Ferment 16:Pickle 17:Toss Fresh 18:Fold&Wrap
// 19:Char&Smoke 20:Reduce 21:Bloom Spices 22:Whip&Cream 23:Slow Stew
const CRAFT_LANE_DEFS = [
  { id: 'fresh', label: 'Fresh & Raw', laneIdx: 0, sectorIdx: 5, fmtMask: (1 << 11) | (1 << 12), techMask: (1 << 16) | (1 << 17) | (1 << 11), badFmtMask: (1 << 7) | (1 << 8) | (1 << 10) | (1 << 14), targetMins: 16 },
  { id: 'skillet', label: 'Quick Skillet', laneIdx: 1, sectorIdx: 0, fmtMask: (1 << 9) | (1 << 13), techMask: (1 << 2) | (1 << 3) | (1 << 12) | (1 << 13), badFmtMask: (1 << 1) | (1 << 10) | (1 << 14), targetMins: 22 },
  { id: 'charred', label: 'Charred & Grilled', laneIdx: 2, sectorIdx: 1, fmtMask: (1 << 7) | (1 << 4), techMask: (1 << 6) | (1 << 14) | (1 << 19), badFmtMask: (1 << 1) | (1 << 11) | (1 << 12), targetMins: 28 },
  { id: 'crisp', label: 'Crisp & Fried', laneIdx: 3, sectorIdx: 2, fmtMask: (1 << 8) | (1 << 6) | (1 << 5), techMask: (1 << 7) | (1 << 5), badFmtMask: (1 << 1) | (1 << 11) | (1 << 12), targetMins: 30 },
  { id: 'brothy', label: 'Brothy & Noodle', laneIdx: 4, sectorIdx: 4, fmtMask: (1 << 1) | (1 << 2) | (1 << 3), techMask: (1 << 0) | (1 << 9) | (1 << 10), badFmtMask: (1 << 7) | (1 << 11) | (1 << 12), targetMins: 38 },
  { id: 'baked', label: 'Baked & Roasted', laneIdx: 5, sectorIdx: 6, fmtMask: (1 << 14) | (1 << 15), techMask: (1 << 4) | (1 << 5), badFmtMask: (1 << 1) | (1 << 9) | (1 << 11) | (1 << 12) | (1 << 13), targetMins: 48 },
  { id: 'simmer', label: 'Slow Simmer', laneIdx: 6, sectorIdx: 3, fmtMask: (1 << 0) | (1 << 10), techMask: (1 << 0) | (1 << 1) | (1 << 20) | (1 << 23), badFmtMask: (1 << 11) | (1 << 12) | (1 << 13), targetMins: 75 },
];

const CRAFT_SECTORS = [
  { id: 'quick_skillet', label: 'Quick Skillet', shortLabel: 'Skillet', laneIdx: 1, angleDeg: -90, cue: 'high-heat wok & skillet craft' },
  { id: 'charred_grilled', label: 'Charred & Grilled', shortLabel: 'Grilled', laneIdx: 2, angleDeg: -38, cue: 'open-flame char & smoke' },
  { id: 'crisp_fried', label: 'Crisp & Fried', shortLabel: 'Crispy', laneIdx: 3, angleDeg: 14, cue: 'golden crackling crunch' },
  { id: 'slow_simmer', label: 'Slow Simmer', shortLabel: 'Simmered', laneIdx: 6, angleDeg: 66, cue: 'patient braised tenderness' },
  { id: 'brothy_noodle', label: 'Brothy & Noodle', shortLabel: 'Broth', laneIdx: 4, angleDeg: 118, cue: 'steaming broth & slurpable noodles' },
  { id: 'fresh_raw', label: 'Fresh & Raw', shortLabel: 'Fresh', laneIdx: 0, angleDeg: 170, cue: 'chilled crisp freshness' },
  { id: 'baked_roasted', label: 'Baked & Roasted', shortLabel: 'Baked', laneIdx: 5, angleDeg: -140, cue: 'oven-baked warmth & crisp pastry' },
].map((s) => ({
  ...s,
  angleRad: s.angleDeg * RAD,
  ux: Math.cos(s.angleDeg * RAD),
  uy: Math.sin(s.angleDeg * RAD),
}));

const CRAFT_LANE_BY_ID = new Map();
for (let i = 0; i < CRAFT_LANE_DEFS.length; i++) {
  const lane = CRAFT_LANE_DEFS[i];
  CRAFT_LANE_BY_ID.set(lane.id, lane);
  CRAFT_LANE_BY_ID.set(CRAFT_SECTORS[lane.sectorIdx].id, lane);
}
CRAFT_LANE_BY_ID.set('oven', CRAFT_LANE_DEFS[5]);
CRAFT_LANE_BY_ID.set('roasted', CRAFT_LANE_DEFS[5]);

const FLAVOR_DELTA_SPEC = [
  { idx: 1, key: 'fiery', label: 'Spicy' },
  { idx: 0, key: 'rich', label: 'Rich' },
  { idx: 3, key: 'savory', label: 'Savory' },
  { idx: 5, key: 'sweet', label: 'Sweet' },
  { idx: 2, key: 'bright', label: 'Tangy' },
  { idx: 4, key: 'aromatic', label: 'Aromatic' },
];

const FMT_PHRASES = [
  'Velvety simmered gravy', 'Deep aromatic broth', 'Springy noodle craft',
  'Fragrant layered rice', 'Handheld wrap spirit', 'Hearth-baked flatbread',
  'Folded stuffed pocket', 'High-heat charred sear', 'Crisp golden crunch',
  'Glossy pan-seared glaze', 'Slow-braised tenderness', 'Bright raw freshness',
  'Shareable small-plate lift', 'Silky skillet egg craft', 'Bubbling oven-baked warmth',
  'Flaky patisserie craft',
];

const BASE_PHRASES = [
  'Tender poultry heart', 'Rich seared red meat', 'Savory pork backbone',
  'Delicate ocean seafood', 'Silky curd & cheese body', 'Hearty plant-forward core',
  'Comforting grain & starch', 'Indulgent sweet finish',
];

function lruSet(map, key, val, maxSize) {
  if (map.size >= maxSize) {
    map.delete(map.keys().next().value);
  }
  map.set(key, val);
}

// =========================================================================
// Main Engine Factory
// =========================================================================

export async function loadFlavorEngine(baseUrl = '/model', options = {}) {
  const onProgress = typeof options === 'function' ? options : options?.onProgress;
  const { wAB, dAB, atlas, bundleBytes } = await loadBinaryAndJson(baseUrl, onProgress);
  const W = parseWeightsBin(wAB);
  const ctxDimHint = Array.isArray(atlas.contextDims) && atlas.contextDims.length ? atlas.contextDims.length : 20;
  const D = parseDishesBin(dAB, ctxDimHint);

  const kitchens = atlas.kitchens;
  const nKitchens = kitchens.length;
  const continents = Array.isArray(atlas.continents) ? atlas.continents : [];
  const countries = Array.isArray(atlas.countries) ? atlas.countries : [];
  const macroRegions = atlas.macroRegions || [...new Set(kitchens.map((k) => k.macroRegion).filter(Boolean))];
  const ingredients = atlas.ingredients;
  const techniques = atlas.techniques;
  const formats = atlas.formats;
  const bases = atlas.bases;
  const courses = atlas.courses || ['Savory Main', 'Bowl & Soup', 'Fresh & Small Plate', 'Sweet & Bakery'];
  const featuredIds = atlas.featuredIds || [];
  const rawDishes = atlas.dishes;
  const nDishes = rawDishes.length;
  const nIng = W.nIng || ingredients.length;
  const dSoul = W.dSoul;
  const embDim = W.embDim || 32;
  const zSoul = D.zSoul;
  const flavors = D.flavors;
  const dishContext = D.dishContext || null;
  const ctxDim = D.ctxDim || 0;
  const dishLineage = D.dishLineage || null;
  const lineageNames = Array.isArray(atlas.lineages) ? atlas.lineages : [];
  const hasV10ML = Boolean(dishContext || dishLineage);

  // Archetype metadata & 24x24 affinity LUT
  const archetypeMeta = Array.isArray(atlas.archetypes) && atlas.archetypes.length
    ? atlas.archetypes
    : CANONICAL_ARCHETYPES.map((id) => ({ id, label: id.replace(/_/g, ' ') }));
  const archetypeIds = archetypeMeta.map((a) => (typeof a === 'string' ? a : a.id));
  const { lut: ARCH_AFF_LUT, idToIdx: archIdToIdx, n: nArch } = buildArchetypeLut(archetypeIds);

  // Lookup maps for hierarchy
  const kitchenById = new Map();
  const countryById = new Map();
  const countryIdxById = new Map();
  const macroRegionIdxMap = new Map(macroRegions.map((m, idx) => [m, idx]));
  const kitchensByCountryId = new Map();

  for (let i = 0; i < countries.length; i++) {
    countryById.set(countries[i].id, countries[i]);
    countryIdxById.set(countries[i].id, i);
  }

  const kitchenCountryIdx = new Int16Array(nKitchens);
  const kitchenMacroIdx = new Int8Array(nKitchens);
  const kitchenClimate = new Array(nKitchens);
  const kitchenSearchLow = new Array(nKitchens);
  const kitchenSearchFold = new Array(nKitchens);
  for (let i = 0; i < nKitchens; i++) {
    const k = kitchens[i];
    kitchenById.set(k.id, k);
    const cid = k.countryId || '';
    kitchenCountryIdx[i] = countryIdxById.has(cid) ? countryIdxById.get(cid) : -1;
    kitchenMacroIdx[i] = macroRegionIdxMap.has(k.macroRegion) ? macroRegionIdxMap.get(k.macroRegion) : -1;
    const rawClimate = k.climate || countryById.get(cid)?.climate || 'temperate';
    kitchenClimate[i] = (rawClimate === 'tropical' || rawClimate === 'arid' || rawClimate === 'cold' || rawClimate === 'temperate')
      ? rawClimate
      : 'temperate';
    kitchenSearchLow[i] = `${k.name} ${k.shortName || ''} ${k.countryName || k.country || ''} ${k.continent || k.macroRegion || ''} ${k.iso2 || ''} ${k.code || ''}`.toLowerCase();
    kitchenSearchFold[i] = foldAscii(kitchenSearchLow[i]).replace(/[^a-z0-9]+/g, ' ').trim();
    if (cid) {
      let arr = kitchensByCountryId.get(cid);
      if (!arr) { arr = []; kitchensByCountryId.set(cid, arr); }
      arr.push(k);
    }
  }

  // Ingredient metadata: neutral filter, roles, IDF, leaf staple IDs
  const ingNameToId = new Map();
  const ingIsNeutral = new Uint8Array(nIng);
  const ingRoles = new Uint8Array(nIng);
  const hasAtlasRoles = Array.isArray(atlas.ingRoles) && atlas.ingRoles.length >= nIng;
  for (let i = 0; i < nIng; i++) {
    const nm = (ingredients[i] || '').toLowerCase();
    ingNameToId.set(nm, i);
    const isNeut = nm.length <= 2 || NEUTRAL_SWAP_SET.has(nm) || NOISE_ING_RE.test(nm);
    ingIsNeutral[i] = isNeut ? 1 : 0;
    ingRoles[i] = hasAtlasRoles ? (atlas.ingRoles[i] & 7) : inferIngredientRole(nm, isNeut);
    if (ingRoles[i] === 0) ingIsNeutral[i] = 1;
  }

  // Resolve each leaf's curated signature staples to ingredient IDs
  const leafStapleSets = new Array(nKitchens);
  for (let k = 0; k < nKitchens; k++) {
    const st = kitchens[k].staples;
    if (!st || !st.length) {
      leafStapleSets[k] = null;
      continue;
    }
    const ids = [];
    for (let s = 0; s < st.length; s++) {
      const id = ingNameToId.get(String(st[s]).toLowerCase());
      if (id !== undefined) ids.push(id);
    }
    leafStapleSets[k] = ids.length ? Uint16Array.from(ids) : null;
  }

  // --- Structure-of-Arrays (SoA) per-dish typed arrays + CSR ingredients + inverted indices ---
  const dishKit = new Int16Array(nDishes);
  const dishCountry = new Int16Array(nDishes);
  const dishMacro = new Int8Array(nDishes);
  const dishFmt = new Uint8Array(nDishes);
  const dishBase = new Uint8Array(nDishes);
  const dishCook = new Uint16Array(nDishes);
  const dishLogCook = new Float32Array(nDishes);
  const dishVeg = new Uint8Array(nDishes);
  const dishCourse = new Uint8Array(nDishes);
  const dishCraft = new Uint8Array(nDishes);
  const dishArch = new Uint8Array(nDishes);
  const dishIsSweet = new Uint8Array(nDishes);
  const dishIsCondiment = new Uint8Array(nDishes);
  const dishRegSpec = new Float32Array(nDishes);
  const dishProteinMask = new Uint16Array(nDishes);
  const dishTitleProteinMask = new Uint16Array(nDishes);
  const dishMeatMask = new Uint32Array(nDishes);
  const dishTitleMeatMask = new Uint32Array(nDishes);
  const dishCarrierMask = new Uint16Array(nDishes);
  const dishVegMask = new Uint16Array(nDishes);
  const dishTitleVegMask = new Uint16Array(nDishes);
  const dishDessertMask = new Uint16Array(nDishes);
  const dishHeroLo = new Uint32Array(nDishes);
  const dishHeroHi = new Uint32Array(nDishes);
  const dishTitleHeroLo = new Uint32Array(nDishes);
  const dishTitleHeroHi = new Uint32Array(nDishes);
  const dishCategory = new Uint8Array(nDishes);
  const dishSubFmt = new Uint8Array(nDishes);
  const dishSpiceMask = new Uint16Array(nDishes);
  const dishSpiceLvl = new Uint8Array(nDishes); // 0=clean/unspiced, 1=mild/aromatic, 2=richly spiced, 3=fiery/bold
  const dishPrepMask = new Uint8Array(nDishes); // bit0=chilled savory, bit1=poached/steamed delicate, bit2=crisp-fried/charred
  const dishTitleAdj = new Float32Array(nDishes);
  const techMask = new Uint32Array(nDishes);
  const dishNameLow = new Array(nDishes);
  const dishNameFold = new Array(nDishes);

  // Precompute concrete primary protein, meat/seafood, starch/carrier, vegetable/produce, spice, dessert & 64-bit hero bitmasks on 1,024 vocab ingredients
  const ingProteinMask = new Uint16Array(nIng);
  const ingMeatMask = new Uint32Array(nIng);
  const ingCarrierMask = new Uint16Array(nIng);
  const ingVegMask = new Uint16Array(nIng);
  const ingSpiceMask = new Uint16Array(nIng);
  const ingDessertFlavMask = new Uint16Array(nIng);
  const ingHeroLo = new Uint32Array(nIng);
  const ingHeroHi = new Uint32Array(nIng);
  const ingHardSavory = new Uint8Array(nIng);
  const ingSoftSavory = new Uint8Array(nIng);
  const ingSweetCue = new Uint8Array(nIng);
  const ingIsRice = new Uint8Array(nIng);
  const ingIsEgg = new Uint8Array(nIng);
  const ingIsFried = new Uint8Array(nIng);
  const ingIsFeta = new Uint8Array(nIng);
  const ingIsBroth = new Uint8Array(nIng);
  for (let i = 0; i < nIng; i++) {
    const iFold = foldAscii(ingredients[i]);
    ingProteinMask[i] = classifyProteinMask(iFold, true);
    ingMeatMask[i] = classifyMeatMask(iFold, true);
    ingVegMask[i] = classifyVegProduceMask(iFold, true);
    ingSpiceMask[i] = classifySpiceMask(iFold);
    ingDessertFlavMask[i] = classifyDessertMask(iFold) & DESSERT_FLAV_MASK;
    ingHeroLo[i] = classifyHeroLo(iFold);
    ingHeroHi[i] = classifyHeroHi(iFold);
    if (RE_HARD_SAVORY_ING.test(iFold)) ingHardSavory[i] = 1;
    if (RE_SOFT_SAVORY_ING.test(iFold)) ingSoftSavory[i] = 1;
    if (RE_SWEET_CUE_ING.test(iFold)) ingSweetCue[i] = 1;
    if (/\b(egg|eggs)\b/.test(iFold) && !/\b(eggplant|noodle)\b/.test(iFold)) ingIsEgg[i] = 1;
    if (/\b(panko|breadcrumb|breadcrumbs|bread crumbs|frying oil|batter|cornstarch|tempura)\b/.test(iFold)) ingIsFried[i] = 1;
    if (/\bfeta\b/.test(iFold)) ingIsFeta[i] = 1;
    if (/\b(broth|stock|dashi|bouillon|consomme)\b/.test(iFold)) ingIsBroth[i] = 1;
    // Only strong staple starch carriers from ingredients (rice, noodles/pasta)
    let cm = 0;
    if (/\b(rice|risotto|arborio|basmati|jasmine rice)\b/.test(iFold) && !/\b(vinegar|wine|paper|flour|noodle|syrup|bran)\b/.test(iFold)) {
      cm |= (1 << 0);
      ingIsRice[i] = 1;
    }
    if (/\b(noodle|pasta|spaghetti|ramen|udon|soba|vermicelli|macaroni|penne|fettuccine|linguine|tagliatelle|lasagna|gnocchi|orzo|spaetzle|rice noodle|egg noodle)\b/.test(iFold)) cm |= (1 << 1);
    ingCarrierMask[i] = cm;
  }
  const featuredFlags = new Uint8Array(nDishes);
  for (let i = 0; i < featuredIds.length; i++) {
    const fid = featuredIds[i];
    if (fid >= 0 && fid < nDishes) featuredFlags[fid] = 1;
  }

  // Count totals for CSR + inverted indices in pass 1
  const leafCounts = new Int32Array(nKitchens);
  const countryCounts = new Int32Array(Math.max(1, countries.length));
  const courseCounts = new Int32Array(4);
  const craftCounts = new Int32Array(7);
  const craftCourseCounts = new Int32Array(28); // 7 lanes * 4 courses
  let totalIngEntries = 0;

  const RE_SAFE_SWEET_OVERRIDE = /\b(chocolate|ice cream|gelato|sorbet|cheesecakes?|brownies?|tiramisu|baklava|knafeh|gulab jamun|panna cotta|creme brulee|flan|churros?|donuts?|doughnuts?|cookies?|biscotti|macarons?|fudge)\b/;
  const RE_SWEET_FRIED_LANE = /\b(churros?|donuts?|doughnuts?|beignets?|zeppole|bomboloni|sfin[cg]i|paczki|oliebollen|lokma|loukoumades|jalebi|gulab jamun|malpua|puff puff|mandazi|koeksister|picarones|bunuelos?|sopapillas?|malasadas?|fritters?|chebakia)\b/;
  const RE_SWEET_CHILLED_LANE = /\b(tiramisu|mousse|parfait|panna cotta|bavarois|bavarian cream|gelato|ice cream|sorbet|sherbet|granita|kulfi|bingsu|kakigori|semifreddo|trifle|posset|syllabub|serradura|pave|shrikhand|anmitsu|halo[- ]halo|cendol)\b/;

  for (let i = 0; i < nDishes; i++) {
    const rec = rawDishes[i];
    const kIdx = rec[1];
    const fmt = rec[2];
    const base = rec[3];
    const mins = rec[4] || 30;
    const cIdx = kitchenCountryIdx[kIdx];
    const course = (rec.length > 9 && rec[9] != null) ? rec[9] : ((fmt === 15 || base === 7) ? 3 : 0);
    const nLow = rec[0].toLowerCase();
    const nFold = foldAscii(rec[0]);

    const ingsArr = rec[7];
    let hasHardSav = false;
    let hasSoftSav = false;
    let hasSweetCue = false;
    let hasFetaIng = false;
    for (let j = 0; j < ingsArr.length; j++) {
      const iid = ingsArr[j];
      if (ingHardSavory[iid]) hasHardSav = true;
      if (ingSoftSavory[iid]) hasSoftSav = true;
      if (ingSweetCue[iid]) hasSweetCue = true;
      if (ingIsFeta[iid]) hasFetaIng = true;
    }

    const isSweetPasta = RE_SWEET_PASTA_TITLE.test(nFold);
    const isSavoryBlocked = (RE_DESSERT_SAVORY_BLOCK.test(nFold) && !isSweetPasta) || (!isSweetPasta && /\bpasta\b/.test(nFold));

    let isSweet = (course === 3 || fmt === 15 || base === 7) ? 1 : 0;
    if (isSweet === 1) {
      // Guard course === 3 savory leaks (e.g. Scrambled Eggs with Truffle, Haggis Pie, Macaroni Pie, Baklava Borek)
      if (
        isSavoryBlocked ||
        (hasHardSav && !RE_SAFE_SWEET_OVERRIDE.test(nFold)) ||
        (hasFetaIng && !/\b(knafeh|kunafa|cheesecake|melopita)\b/.test(nFold))
      ) {
        isSweet = 0;
      }
    } else if (!isSavoryBlocked) {
      if ((RE_DESSERT_UNAMBIG.test(nFold) || isSweetPasta) && !hasHardSav) {
        isSweet = 1;
      } else if (RE_DESSERT_SOFT.test(nFold) && !hasHardSav && !hasSoftSav && hasSweetCue) {
        isSweet = 1;
      } else if (
        !hasHardSav && !hasSoftSav && hasSweetCue &&
        flavors[i * 6 + 5] >= 0.72 &&
        (fmt === 14 || fmt === 15 || /\b(sweet|honey|sugar|chocolate|caramel|vanilla|apple|banana|berry|cinnamon|almond|pistachio|coconut)\b/.test(nFold))
      ) {
        isSweet = 1;
      }
    }
    const effCourse = isSweet ? 3 : Math.min(2, course);

    let tMask = 0;
    const techs = rec[8];
    for (let t = 0; t < techs.length; t++) tMask |= (1 << techs[t]);

    // Validate/refine craft lane so mislabeled dishes land accurately
    let cLane = (rec.length > 10 && rec[10] != null && rec[10] >= 0 && rec[10] < 7) ? rec[10] : 6;
    const primaryTech = techs.length ? techs[0] : -1;
    if (cLane === 6 && fmt === 13) cLane = 1; // Egg & Skillet is Quick Skillet, not Slow Simmer
    if (cLane === 5 && fmt === 9 && (tMask & ((1 << 4) | (1 << 5))) === 0) cLane = 1; // Wok & Glazed -> Skillet
    if (cLane === 5 && fmt === 10 && (tMask & ((1 << 4) | (1 << 5))) === 0 && !/\b(roast|baked?|oven|tandoori|gratin|casserole|pie|tart|stuffed)\b/.test(nFold)) cLane = 6; // Braise without Roast/Bake -> Simmer
    if (cLane === 1 && fmt === 0 && mins >= 60) cLane = 6; // Long-simmered stew/curry -> Slow Simmer
    if (cLane === 1 && (fmt === 1 || /\b(khao piak|pho|ramen|soup|broth)\b/.test(nFold))) cLane = 4; // Soup -> Brothy
    if (cLane === 2 && (fmt === 11 || /\bsalad\b/.test(nFold))) cLane = 0; // Salad -> Fresh
    if (cLane === 0 && (fmt === 4 || fmt === 7 || fmt === 8)) cLane = fmt === 8 ? 3 : 2; // Wrap/Grill/Fried != Fresh
    if (isSweet === 1) {
      if (RE_SWEET_FRIED_LANE.test(nFold) || (tMask & (1 << 7)) !== 0) cLane = 3;
      else if (RE_SWEET_CHILLED_LANE.test(nFold)) cLane = 0;
    }

    dishNameLow[i] = nLow;
    dishNameFold[i] = nFold;
    dishKit[i] = kIdx;
    dishCountry[i] = cIdx;
    dishMacro[i] = kitchenMacroIdx[kIdx];
    dishFmt[i] = fmt;
    dishBase[i] = base;
    dishCook[i] = mins;
    dishLogCook[i] = Math.log1p(mins);
    dishVeg[i] = rec[5] === 1 ? 1 : 0;
    dishCourse[i] = effCourse;
    dishCraft[i] = cLane;
    dishIsSweet[i] = isSweet;
    techMask[i] = tMask;
    dishArch[i] = D.archetype ? Math.min(nArch - 1, D.archetype[i]) : inferV8Archetype(nFold, fmt, base, effCourse, archIdToIdx);
    dishIsCondiment[i] = (fmt === 12 || RE_CONDIMENT_END.test(nFold) || (RE_CONDIMENT_TITLE.test(nFold) && !RE_MAIN_OVERRIDE.test(nFold))) ? 1 : 0;

    leafCounts[kIdx]++;
    if (cIdx >= 0) countryCounts[cIdx]++;
    courseCounts[effCourse]++;
    craftCounts[cLane]++;
    craftCourseCounts[cLane * 4 + effCourse]++;
    totalIngEntries += rec[7].length;
  }

  // Precompute normalized search tokens, inverted unique-word index, & popularity prior (sub-2ms fuzzy + popularity search!)
  const dishSearchClean = new Array(nDishes);
  const dishSearchWords = new Array(nDishes);
  const dishSearchNoSpace = new Array(nDishes);
  const dishSearchPop = new Float32Array(nDishes);
  const countryPopBase = new Float32Array(Math.max(1, countries.length));
  for (let c = 0; c < countries.length; c++) {
    const co = countries[c];
    const prom = Number.isFinite(co?.prominence) ? co.prominence : 3;
    const cDishes = Math.max(1, co?.dishCount || countryCounts[c] || 1);
    const multiReg = co?.childIds?.length ? Math.min(3.5, Math.log2(co.childIds.length + 1) * 0.9) : 0;
    countryPopBase[c] = (prom - 1) * 2.2 + Math.log10(cDishes) * 4.2 + multiReg;
  }
  const _wordBuckets = new Map();
  for (let i = 0; i < nDishes; i++) {
    const clean = dishNameFold[i].replace(/[^a-z0-9]+/g, ' ').trim();
    const words = clean ? clean.split(' ') : [];
    dishSearchClean[i] = clean;
    dishSearchWords[i] = words;
    dishSearchNoSpace[i] = clean.replace(/ /g, '');

    for (let wIdx = 0; wIdx < words.length; wIdx++) {
      const w = words[wIdx];
      let arr = _wordBuckets.get(w);
      if (!arr) { arr = []; _wordBuckets.set(w, arr); }
      if (arr[arr.length - 1] !== i) arr.push(i);
    }

    const cIdx = dishCountry[i];
    let pop = cIdx >= 0 ? countryPopBase[cIdx] : 4;
    if (featuredFlags[i]) pop += 15;
    // Curated anchor dishes (packed at start of corpus) carry mild editorial authority
    if (i < 550) pop += 3.5;
    const wc = words.length;
    if (wc <= 2) pop += 3.2;
    else if (wc === 3) pop += 2.2;
    else if (wc === 4) pop += 0.8;
    else pop -= Math.min(7.5, (wc - 4) * 1.5);
    dishSearchPop[i] = pop;
  }

  const wordPostings = new Map();
  const vocabEntries = [];
  for (const [w, arr] of _wordBuckets.entries()) {
    const typed = Int32Array.from(arr);
    wordPostings.set(w, typed);
    vocabEntries.push({ w, len: w.length, c0: w.charCodeAt(0), ids: typed });
  }
  _wordBuckets.clear();

  // Country/kitchen word index for O(1) country-qualified search ("bosnia apple pie", "japan")
  const kitchenVocab = [];
  {
    const kwMap = new Map();
    for (let k = 0; k < nKitchens; k++) {
      const kWords = kitchenSearchFold[k].split(' ').filter((w) => w.length >= 2);
      for (let j = 0; j < kWords.length; j++) {
        const kw = kWords[j];
        let set = kwMap.get(kw);
        if (!set) { set = new Set(); kwMap.set(kw, set); }
        set.add(k);
      }
    }
    for (const [kw, kSet] of kwMap.entries()) {
      kitchenVocab.push({ w: kw, kitchens: [...kSet] });
    }
  }

  // Reusable zero-GC scratch arrays for sub-millisecond candidate gathering
  const _searchDp = new Uint8Array(1024);
  const _candEpochArr = new Uint32Array(nDishes);
  const _candTokStamp = new Uint32Array(nDishes);
  const _candHitCount = new Uint8Array(nDishes);
  const _candList = new Int32Array(nDishes);
  let _searchEpoch = 0;

  // Fast bounded Damerau-Levenshtein distance (returns > maxD immediately on mismatch)
  function damerauBounded(a, b, maxD) {
    const la = a.length;
    const lb = b.length;
    if (la === lb && a === b) return 0;
    if (Math.abs(la - lb) > maxD) return maxD + 1;
    if (maxD <= 0) return maxD + 1;
    // Fast 1-edit path for maxD === 1 (covers >90% of typos in O(n) with zero allocations!)
    if (maxD === 1) {
      if (la === lb) {
        let d1 = -1;
        let d2 = -1;
        for (let k = 0; k < la; k++) {
          if (a.charCodeAt(k) !== b.charCodeAt(k)) {
            if (d1 < 0) d1 = k;
            else if (d2 < 0) d2 = k;
            else return 2;
          }
        }
        if (d2 < 0) return 1; // single substitution
        // single adjacent transposition (e.g. ramne <-> ramen)
        return (d2 === d1 + 1 && a.charCodeAt(d1) === b.charCodeAt(d2) && a.charCodeAt(d2) === b.charCodeAt(d1)) ? 1 : 2;
      }
      const sh = la < lb ? a : b;
      const lg = la < lb ? b : a;
      let i = 0;
      let j = 0;
      let diffs = 0;
      while (i < sh.length && j < lg.length) {
        if (sh.charCodeAt(i) === lg.charCodeAt(j)) {
          i++;
          j++;
        } else {
          if (++diffs > 1) return 2;
          j++;
        }
      }
      return 1;
    }
    // General small-string Damerau-Levenshtein for maxD === 2 (reuses preallocated _searchDp!)
    const cols = lb + 1;
    const dp = (la + 1) * cols <= _searchDp.length ? _searchDp : new Uint8Array((la + 1) * cols);
    for (let i = 0; i <= la; i++) dp[i * cols] = i;
    for (let j = 0; j <= lb; j++) dp[j] = j;
    for (let i = 1; i <= la; i++) {
      let rowMin = maxD + 1;
      const ai = a.charCodeAt(i - 1);
      for (let j = 1; j <= lb; j++) {
        const bj = b.charCodeAt(j - 1);
        const cost = ai === bj ? 0 : 1;
        let v = Math.min(
          dp[(i - 1) * cols + j] + 1,
          dp[i * cols + (j - 1)] + 1,
          dp[(i - 1) * cols + (j - 1)] + cost
        );
        if (i > 1 && j > 1 && ai === b.charCodeAt(j - 2) && a.charCodeAt(i - 2) === bj) {
          const trans = dp[(i - 2) * cols + (j - 2)] + 1;
          if (trans < v) v = trans;
        }
        dp[i * cols + j] = v;
        if (v < rowMin) rowMin = v;
      }
      if (rowMin > maxD) return maxD + 1;
    }
    return dp[la * cols + lb];
  }

  // Words that indicate a derivative/mashup dish when NOT present in the user's query
  const SEARCH_DERIVATIVE_HEADS = new Set([
    'salad', 'pizza', 'soup', 'cheesecake', 'cookie', 'cookies', 'cupcake', 'cupcakes',
    'icecream', 'parfait', 'dip', 'fries', 'puff', 'frittata', 'sandwich', 'sandwiches',
    'toast', 'bites', 'skewer', 'skewers', 'pie', 'pies', 'cake', 'cakes', 'lasagna',
    'lasagne', 'pudding', 'roll', 'rolls', 'wrap', 'wraps', 'taco', 'tacos', 'burger',
    'burgers', 'bake', 'casserole', 'cannolo', 'puri', 'squares', 'cups', 'yoghurt',
    'yogurt', 'bowl', 'muffin', 'muffins', 'pancake', 'pancakes', 'waffle', 'waffles',
    'pasta', 'noodles', 'noodle', 'rice', 'sauce', 'masala', 'chammanthi', 'stuffed',
  ]);
  const SEARCH_MASHUP_ANYWHERE = new Set([
    'salad', 'pizza', 'cheesecake', 'cookie', 'cookies', 'cupcake', 'cupcakes',
    'icecream', 'parfait', 'puff', 'frittata', 'sandwich', 'sandwiches', 'toast',
    'bites', 'skewer', 'skewers', 'dip', 'pudding', 'cannolo', 'puri', 'bake',
    'casserole', 'squares', 'cups', 'yoghurt', 'yogurt', 'bowl', 'stuffed', 'pie',
  ]);
  const SEARCH_STOP_WORDS = new Set(['a', 'an', 'the', 'of', 'with', 'in', 'and', 'style', 'classic']);

  function wordFuzzyScore(tok, words) {
    const tLen = tok.length;
    const maxD = tLen >= 7 ? 2 : tLen >= 4 ? 1 : 0;
    const t0 = tok.charCodeAt(0);
    let best = 0;
    for (let wIdx = 0; wIdx < words.length; wIdx++) {
      const w = words[wIdx];
      if (w === tok) return 1.0;
      if (tLen >= 2 && w.startsWith(tok)) {
        const extra = w.length - tLen;
        // Guard short tokens ("pho" vs "phoolkopi") and compound prefixes ("butter" vs "buttermilk")
        const sc = extra <= 2 ? (0.82 + 0.10 * (tLen / w.length)) : (tLen <= 3 ? 0.42 : 0.56);
        if (sc > best) best = sc;
        continue;
      }
      if (maxD > 0 && Math.abs(w.length - tLen) <= maxD) {
        const d = damerauBounded(tok, w, maxD);
        if (d <= maxD) {
          const sameStart = w.charCodeAt(0) === t0;
          const sc = d === 1 ? (sameStart ? 0.80 : 0.62) : (sameStart ? 0.66 : 0.48);
          if (sc > best) best = sc;
          continue;
        }
      }
      // Substring inside a longer word only as low-confidence fallback (never outranks true fuzzy matches like aple->apple!)
      if (tLen >= 5 && w.length > tLen + 1 && w.includes(tok)) {
        const sc = 0.44;
        if (sc > best) best = sc;
      }
    }
    return best;
  }

  // Fill CSR ingredient arrays, IDF norms, 64-bit ingredient bitmasks, and precomputed dishRegSpec
  const ingOff = new Int32Array(nDishes + 1);
  const ingData = new Uint16Array(totalIngEntries);
  const dishIngIdfNorm = new Float32Array(nDishes);
  const dishIngBitLo = new Uint32Array(nDishes);
  const dishIngBitHi = new Uint32Array(nDishes);
  const ksQ = W.ksQ;
  const ksRowScales = W.ksRowScales;
  const idf = W.idf;

  const RE_MILD_CLASSIC_GUARD = /\b(hainanese|chicken rice|congee|risotto|blanquette|fish and chips|cacio e pepe|pierogi|rosti|carbonara|alfredo|clam chowder|cullen skink)\b/;

  let curIngPos = 0;
  for (let i = 0; i < nDishes; i++) {
    ingOff[i] = curIngPos;
    const ings = rawDishes[i][7];
    const kIdx = dishKit[i];
    const ksBase = kIdx * nIng;
    const ksScale = ksRowScales[kIdx];
    const staples = leafStapleSets[kIdx];

    let normSq = 0;
    let bLo = 0;
    let bHi = 0;
    // Track top-3 highest positive ksQ lifts among non-neutral ingredients for true regional DNA
    let top1 = -10, top2 = -10, top3 = -10;
    let stapleHits = 0;
    let ingProt = 0;
    let ingMeat = 0;
    let ingCarr = 0;
    let ingVeg = 0;
    let ingSpice = 0;
    let ingDesFlav = 0;
    let ingHLo = 0;
    let ingHHi = 0;
    let activeSpiceIngCount = 0;
    let hasRiceIng = false;
    let hasEggIng = false;
    let hasFriedIng = false;
    let hasBrothIng = false;

    for (let j = 0; j < ings.length; j++) {
      const iid = ings[j];
      ingData[curIngPos++] = iid;
      ingProt |= ingProteinMask[iid];
      ingMeat |= ingMeatMask[iid];
      ingCarr |= ingCarrierMask[iid];
      ingVeg |= ingVegMask[iid];
      ingHLo |= ingHeroLo[iid];
      ingHHi |= ingHeroHi[iid];
      if (ingIsRice[iid]) hasRiceIng = true;
      if (ingIsEgg[iid]) hasEggIng = true;
      if (ingIsFried[iid]) hasFriedIng = true;
      if (ingIsBroth[iid]) hasBrothIng = true;
      const sm = ingSpiceMask[iid];
      ingSpice |= sm;
      if (sm & SPICE_ACTIVE_BITS) activeSpiceIngCount++;
      ingDesFlav |= ingDessertFlavMask[iid];
      const wIdf = idf[iid];
      normSq += wIdf * wIdf;
      const bit = iid & 63;
      if (bit < 32) bLo |= (1 << bit);
      else bHi |= (1 << (bit - 32));

      if (!ingIsNeutral[iid]) {
        const lift = ksQ[ksBase + iid] * ksScale;
        if (lift > top1) { top3 = top2; top2 = top1; top1 = lift; }
        else if (lift > top2) { top3 = top2; top2 = lift; }
        else if (lift > top3) { top3 = lift; }
      }
      if (staples) {
        for (let s = 0; s < staples.length; s++) {
          if (staples[s] === iid) { stapleHits++; break; }
        }
      }
    }

    // Build concrete primary protein & visual carrier bitmasks for instant innate culinary kinship
    const nFold = dishNameFold[i];
    const archIdStr = archetypeIds[dishArch[i]] || '';
    const catId = inferCulinaryCategory(
      nFold, dishFmt[i], archIdStr, dishIsSweet[i], dishCraft[i],
      techMask[i], hasRiceIng, hasEggIng, hasFriedIng, hasBrothIng
    );
    dishCategory[i] = catId;
    dishSubFmt[i] = inferSubFormat(nFold, catId, dishCraft[i], techMask[i]);

    const tProt = classifyProteinMask(nFold, false);
    let pMask = tProt | ingProt;
    // Don't let binder eggs in pasta(1)/dumpling(2)/flatbread(6)/wrap(7) doughs act as primary protein unless named in title
    if ((catId === 1 || catId === 2 || catId === 6 || catId === 7) && (tProt & (1 << 7)) === 0) {
      pMask &= ~(1 << 7);
    }
    // If dish has an animal protein, don't let minor egg/cheese/bean garnishes act as primary protein unless named in title
    if (pMask & ANIMAL_PROTEIN_MASK) {
      pMask = (pMask & ANIMAL_PROTEIN_MASK) | (tProt & MEATLESS_PROT_MASK);
    }
    // Fallback to coarse base only when neither title nor ingredients yielded a protein bit
    if (pMask === 0 && dishIsSweet[i] === 0) {
      const b = dishBase[i];
      if (b === 0) pMask = 1 << 0;
      else if (b === 1) pMask = (1 << 2) | (1 << 3);
      else if (b === 2) pMask = 1 << 4;
      else if (b === 3) pMask = (1 << 5) | (1 << 6);
      else if (b === 4) pMask = 1 << 8;
    }
    dishTitleProteinMask[i] = tProt;
    dishProteinMask[i] = pMask;
    const tMeat = dishIsSweet[i] === 0 ? classifyTitleMeatMask(nFold) : 0;
    dishTitleMeatMask[i] = tMeat >>> 0;
    dishMeatMask[i] = dishIsSweet[i] === 0 ? ((tMeat | classifyMeatMask(nFold, false) | ingMeat) >>> 0) : 0;
    const tVeg = classifyVegProduceMask(nFold, false);
    dishTitleVegMask[i] = tVeg;
    dishVegMask[i] = tVeg | ingVeg;

    // 64-bit concrete Hero-Ingredient masks (headline title hero + full title|ingredient hero)
    const tHero = classifyTitleHero(nFold, dishIsSweet[i]);
    let thLo = tHero.lo;
    let thHi = tHero.hi;
    // Generic "Strudel" with apple ingredient (and no other fruit/nut in title) promotes apple as headline hero
    if (dishIsSweet[i] === 1 && thLo === 0 && /\b(strudels?|streudels?)\b/.test(nFold) && (ingHLo & (1 << 0)) !== 0) {
      thLo = (1 << 0);
    }
    // Sweet truffles (chocolate confections) map to chocolate in title hero only when sweet
    if (dishIsSweet[i] === 1 && /\b(truffles?|tartuf[io])\b/.test(nFold) && (ingHLo & (1 << 20)) !== 0) {
      thLo |= (1 << 20);
    }
    dishTitleHeroLo[i] = thLo >>> 0;
    dishTitleHeroHi[i] = thHi >>> 0;
    dishHeroLo[i] = (tHero.allLo | ingHLo | thLo) >>> 0;
    dishHeroHi[i] = (tHero.allHi | ingHHi | thHi) >>> 0;

    // 10-bit spice combination profile + 4-level spice intensity (explicitly captures LACK OF SPICES = 0!)
    let sMask = classifySpiceMask(nFold) | ingSpice;
    const fOffI = i * 6;
    const fFiery = flavors[fOffI + 1];
    const fArom = flavors[fOffI + 4];
    const hasChiliBit = (sMask & (1 << 0)) !== 0;
    const hasSpiceBlendBit = (sMask & ((1 << 1) | (1 << 2))) !== 0;
    let sLvl = 0;
    if (activeSpiceIngCount <= 1 && RE_MILD_CLASSIC_GUARD.test(nFold)) {
      sLvl = 0; // Mild classic with optional dipping chili (e.g. Hainanese Chicken Rice)
      sMask &= ~(1 << 0); // Strip dipping-sauce chili bit so it never claims "Chili heat kick"
    } else if (activeSpiceIngCount === 0 && (sMask & SPICE_ACTIVE_BITS) === 0 && fFiery < 0.35) {
      sLvl = 0; // Clean / delicate / unspiced purity!
    } else if ((hasChiliBit && fFiery >= 0.45) || fFiery >= 0.62 || activeSpiceIngCount >= 4) {
      sLvl = 3; // Fiery / heavily spiced
    } else if (activeSpiceIngCount >= 2 || (hasSpiceBlendBit && fArom >= 0.45) || fFiery >= 0.42) {
      sLvl = 2; // Warmly / richly spiced
    } else if (activeSpiceIngCount >= 1 || (sMask & ((1 << 3) | (1 << 4) | (1 << 5))) !== 0 || fArom >= 0.48) {
      sLvl = 1; // Mild / herby / gently aromatic
    } else {
      sLvl = 0;
    }
    dishSpiceMask[i] = sMask;
    dishSpiceLvl[i] = sLvl;

    // Serving-temperature & preparation modality bitmask (chilled savory, poached/steamed, crisp-fried/charred)
    let pStyle = 0;
    if (dishIsSweet[i] === 0) {
      const blurbFold = rawDishes[i][6] ? foldAscii(rawDishes[i][6]) : '';
      if (RE_PREP_CHILLED.test(nFold) || /\b(served cold|served chilled|chilled poached|chilled shredded|chilled dish|served cool)\b/.test(blurbFold)) {
        pStyle |= PREP_CHILLED;
      }
      if (RE_PREP_POACHED.test(nFold) || (techMask[i] & ((1 << 9) | (1 << 8))) !== 0 || /\b(poached|steamed)\b/.test(blurbFold)) {
        pStyle |= PREP_POACHED;
      }
      if ((techMask[i] & ((1 << 7) | (1 << 6) | (1 << 19))) !== 0 || dishCraft[i] === 2 || dishCraft[i] === 3) {
        pStyle |= PREP_HEAVY_FRY_CHAR;
      }
    }
    dishPrepMask[i] = pStyle;

    // Canonical authenticity prior + strong penalty for generic "<Country> Chicken" placeholders & blog-slop titles
    let tAdj = 0.0;
    if (RE_COCKTAIL_TITLE.test(nFold)) tAdj -= 0.55;
    if (RE_NOVELTY_TITLE.test(nFold)) tAdj -= 0.28;
    const cIso = kitchens[kIdx].countryId || '';
    if ((cIso === 'kr' || cIso === 'cn' || cIso === 'th' || cIso === 'vn' || cIso === 'id' || cIso === 'my') && /\b(aglio olio|lasagna|risotto|stromboli|\bpasta\b)\b/.test(nFold)) {
      tAdj -= 0.22;
    }
    // Detect bare generic "<Country/Demonym/City> <Meat/Category>" names (e.g. "Rwandan Chicken", "Syrian Chicken", "Bulgarian Stew")
    const titleWords = nFold.replace(/[^a-z0-9\s]+/g, ' ').trim().split(/\s+/).filter(Boolean);
    const kNameLow = (kitchens[kIdx].countryName || kitchens[kIdx].name || '').toLowerCase();
    const kStem = kNameLow.split(/\s+/)[0].slice(0, Math.min(4, kNameLow.length));
    if (titleWords.length >= 1 && titleWords.length <= 3) {
      const lastW = titleWords[titleWords.length - 1];
      if (RE_GENERIC_TAIL_NOUN.test(lastW)) {
        const prefixWords = titleWords.slice(0, -1);
        const allGenericPrefix = prefixWords.length === 0 || prefixWords.every((pw) =>
          (kStem.length >= 3 && pw.startsWith(kStem)) ||
          kNameLow.includes(pw) ||
          RE_GENERIC_PREFIX_FILLER.test(pw)
        );
        if (allGenericPrefix) {
          tAdj -= 0.36;
        }
      }
    }
    if (titleWords.length >= 7) {
      tAdj -= Math.min(0.14, (titleWords.length - 6) * 0.035);
    }
    if (featuredFlags[i] === 1) tAdj += 0.16;
    const rawBlurb = rawDishes[i][6] || '';
    if (rawBlurb.length >= 55 && !RE_TEMPLATE_BLURB.test(rawBlurb)) tAdj += 0.06;
    if (rawDishes[i][0].length <= 44 && tAdj >= 0) tAdj += 0.02;
    dishTitleAdj[i] = tAdj;

    if (dishIsSweet[i] === 1) {
      // Keep dessert form mask honest (no blind craft-based fabrication of fake custards/cakes!)
      dishDessertMask[i] = classifyDessertMask(nFold) | ingDesFlav;
    }

    let cMask = classifyCarrierMask(nFold) | ingCarr;
    if (dishIsSweet[i] === 0) {
      const fmtDef = FMT_DEFAULT_CARRIER[dishFmt[i]] || 0;
      // Always include format's primary carrier when dish has none, or when it's a core soup/rice/noodle/dumpling/wrap/flatbread format
      if (cMask === 0 || dishFmt[i] <= 6 || dishFmt[i] === 8 || dishFmt[i] === 11) {
        cMask |= fmtDef;
      }
    }
    dishCarrierMask[i] = cMask;

    dishIngIdfNorm[i] = normSq > 1e-12 ? Math.sqrt(normSq) : 1.0;
    dishIngBitLo[i] = bLo >>> 0;
    dishIngBitHi[i] = bHi >>> 0;

    let topSum = 0, topCnt = 0;
    if (top1 > -9) { topSum += top1; topCnt++; }
    if (top2 > -9) { topSum += top2; topCnt++; }
    if (top3 > -9) { topSum += top3; topCnt++; }
    const empiricalSpec = topCnt > 0 ? sigmoid((topSum / topCnt) * 1.15) : 0.5;
    const stapleBoost = stapleHits > 0 ? Math.min(0.16, stapleHits * 0.08) : 0.0;
    const computedSpec = Math.min(1.0, empiricalSpec + stapleBoost);
    dishRegSpec[i] = D.regSpec
      ? Math.min(1.0, 0.55 * (D.regSpec[i] * (1.0 / 255.0)) + 0.45 * computedSpec)
      : computedSpec;
  }
  ingOff[nDishes] = curIngPos;

  // Build compact Int32Array inverted indices
  const leafDishes = new Array(nKitchens);
  const leafPtr = new Int32Array(nKitchens);
  for (let k = 0; k < nKitchens; k++) leafDishes[k] = new Int32Array(leafCounts[k]);

  const countryDishes = new Array(countries.length);
  const countryPtr = new Int32Array(Math.max(1, countries.length));
  for (let c = 0; c < countries.length; c++) countryDishes[c] = new Int32Array(countryCounts[c]);

  const courseDishes = new Array(4);
  const coursePtr = new Int32Array(4);
  for (let c = 0; c < 4; c++) courseDishes[c] = new Int32Array(courseCounts[c]);

  const craftDishes = new Array(7);
  const craftPtr = new Int32Array(7);
  for (let l = 0; l < 7; l++) craftDishes[l] = new Int32Array(craftCounts[l]);

  const craftCourseDishes = new Array(28);
  const craftCoursePtr = new Int32Array(28);
  for (let idx = 0; idx < 28; idx++) craftCourseDishes[idx] = new Int32Array(craftCourseCounts[idx]);

  for (let i = 0; i < nDishes; i++) {
    const k = dishKit[i];
    leafDishes[k][leafPtr[k]++] = i;
    const c = dishCountry[i];
    if (c >= 0) countryDishes[c][countryPtr[c]++] = i;
    const co = dishCourse[i];
    courseDishes[co][coursePtr[co]++] = i;
    const la = dishCraft[i];
    craftDishes[la][craftPtr[la]++] = i;
    const cc = la * 4 + co;
    craftCourseDishes[cc][craftCoursePtr[cc]++] = i;
  }

  // Sort every (craftLane, course) bucket by cookMinutes for O(log N) binary-search windowing!
  const craftCourseMins = new Array(28);
  for (let idx = 0; idx < 28; idx++) {
    const arr = craftCourseDishes[idx];
    if (arr.length > 1) arr.sort((a, b) => dishCook[a] - dishCook[b]);
    const mins = new Uint16Array(arr.length);
    for (let j = 0; j < arr.length; j++) mins[j] = dishCook[arr[j]];
    craftCourseMins[idx] = mins;
  }

  // Precompute craft lane affinity per dish for all 7 lanes (fast bitmask check!)
  const craftLaneAff = new Array(7);
  for (let l = 0; l < 7; l++) {
    const def = CRAFT_LANE_DEFS[l];
    const fMask = def.fmtMask;
    const tMask = def.techMask;
    const bMask = def.badFmtMask;
    const targetLog = Math.log1p(def.targetMins);
    const arr = new Float32Array(nDishes);
    for (let i = 0; i < nDishes; i++) {
      const fmtBit = 1 << dishFmt[i];
      let sc = dishCraft[i] === l ? 0.66 : ((fMask & fmtBit) ? 0.30 : 0.0);
      if (fMask & fmtBit) sc += 0.14;
      if (bMask & fmtBit) sc -= 0.32;
      const tHits = popcount32(techMask[i] & tMask);
      sc += Math.min(0.24, tHits * 0.13);
      sc += 0.12 * Math.exp(-Math.abs(dishLogCook[i] - targetLog) * 0.80);
      arr[i] = Math.max(-0.25, Math.min(1.0, sc));
    }
    craftLaneAff[l] = arr;
  }

  // --- Reusable zero-GC scratch buffers ---
  const decSoulCache = new Map();   // originId -> Float32Array(dHidden) pre-accumulated W.dec1[:,0:dSoul]@z + bias
  const decHiddenCache = new Map(); // originId -> Map(kIdx -> { h: Float32Array(dHidden), probs: Float32Array(nIng) })
  const originCache = new Map();    // originId -> precomputed soulDots, palatePool, packed palateFlav, etc.
  const routeCache = new Map();     // `${originId}|${targetKey}|${vegOnly}|${limit}` -> result
  const ingStamp = new Uint32Array(nIng);
  let curStamp = 1;

  // Fixed-size top-K selection scratch buffers
  const TOP_CAP = 64;
  const scratchTopIds = new Int32Array(TOP_CAP);
  const scratchTopVals = new Float32Array(TOP_CAP);

  function stampDishIngs(dishId) {
    if (++curStamp === 0) {
      ingStamp.fill(0);
      curStamp = 1;
    }
    const s = ingOff[dishId];
    const e = ingOff[dishId + 1];
    for (let p = s; p < e; p++) ingStamp[ingData[p]] = curStamp;
    return curStamp;
  }

  // --- Split-dec1 Lazy Sparse Conditional Decoder ---
  // Splits dec1 into:
  //   1) dec1Soul[originId] = W.dec1[:, 0:dSoul] @ z_orig + bias (computed ONCE per origin!)
  //   2) Per-kitchen step: ONLY W.dec1[:, dSoul:dSoul+embDim] @ kitchenEmb[k] (3.3x fewer MACs!)
  //   3) dec2 rows computed lazily per queried ingredient ID!

  function getDec1Soul(originId) {
    let base = decSoulCache.get(originId);
    if (base) return base;
    const { outDim, inDim, w, scales, bias } = W.dec1;
    const zOff = originId * dSoul;
    const lim4 = dSoul & ~3;
    base = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      const rowOff = o * inDim;
      let acc = 0.0;
      let i = 0;
      for (; i < lim4; i += 4) {
        acc +=
          w[rowOff + i] * zSoul[zOff + i] +
          w[rowOff + i + 1] * zSoul[zOff + i + 1] +
          w[rowOff + i + 2] * zSoul[zOff + i + 2] +
          w[rowOff + i + 3] * zSoul[zOff + i + 3];
      }
      for (; i < dSoul; i++) acc += w[rowOff + i] * zSoul[zOff + i];
      base[o] = acc * scales[o] + bias[o];
    }
    lruSet(decSoulCache, originId, base, 12);
    return base;
  }

  function getDecoderState(originId, targetKitIdx) {
    let byKit = decHiddenCache.get(originId);
    if (!byKit) {
      byKit = new Map();
      lruSet(decHiddenCache, originId, byKit, 12);
    }
    let st = byKit.get(targetKitIdx);
    if (!st) {
      const base = getDec1Soul(originId);
      const { outDim, inDim, w, scales } = W.dec1;
      const kEmb = W.kitchenEmb;
      const kOff = targetKitIdx * embDim;
      const lim4 = embDim & ~3;
      const h = new Float32Array(outDim);
      for (let o = 0; o < outDim; o++) {
        const rowOff = o * inDim + dSoul;
        let acc = 0.0;
        let i = 0;
        for (; i < lim4; i += 4) {
          acc +=
            w[rowOff + i] * kEmb[kOff + i] +
            w[rowOff + i + 1] * kEmb[kOff + i + 1] +
            w[rowOff + i + 2] * kEmb[kOff + i + 2] +
            w[rowOff + i + 3] * kEmb[kOff + i + 3];
        }
        for (; i < embDim; i++) acc += w[rowOff + i] * kEmb[kOff + i];
        h[o] = gelu(base[o] + acc * scales[o]);
      }
      const probs = new Float32Array(nIng);
      probs.fill(-1.0);
      st = { h, probs };
      byKit.set(targetKitIdx, st);
    }
    return st;
  }

  function getDecProb(decState, iid) {
    let p = decState.probs[iid];
    if (p < 0) {
      p = linearSingleRowSigmoidInt8(W.dec2, decState.h, iid);
      decState.probs[iid] = p;
    }
    return p;
  }

  function computeDecOverlap(decState, dishId) {
    const s = ingOff[dishId];
    const e = ingOff[dishId + 1];
    const len = e - s;
    if (len <= 0) return 0;
    let sum = 0;
    for (let p = s; p < e; p++) sum += getDecProb(decState, ingData[p]);
    return sum / len;
  }

  // Fast 8x-unrolled cosine dot product on L2-normalized zSoul
  function soulDot(idA, idB) {
    const a = idA * dSoul;
    const b = idB * dSoul;
    const lim8 = dSoul & ~7;
    let dot = 0.0;
    let j = 0;
    for (; j < lim8; j += 8) {
      dot +=
        zSoul[a + j] * zSoul[b + j] +
        zSoul[a + j + 1] * zSoul[b + j + 1] +
        zSoul[a + j + 2] * zSoul[b + j + 2] +
        zSoul[a + j + 3] * zSoul[b + j + 3] +
        zSoul[a + j + 4] * zSoul[b + j + 4] +
        zSoul[a + j + 5] * zSoul[b + j + 5] +
        zSoul[a + j + 6] * zSoul[b + j + 6] +
        zSoul[a + j + 7] * zSoul[b + j + 7];
    }
    for (; j < dSoul; j++) dot += zSoul[a + j] * zSoul[b + j];
    return dot;
  }

  function kitSpecScore(kIdx, iid) {
    return ksQ[kIdx * nIng + iid] * ksRowScales[kIdx];
  }

  // --- Dish Hydration (lazy cached) ---
  const dishCache = new Array(nDishes);

  function dishCraftPoint(dishId) {
    const lane = CRAFT_LANE_DEFS[dishCraft[dishId]] || CRAFT_LANE_DEFS[6];
    return { craftId: lane.id, craftLabel: lane.label, cookMinutes: dishCook[dishId] };
  }

  function getDishContextTags(dishId) {
    if (!dishContext || ctxDim < 12 || dishId == null || dishId < 0 || dishId >= nDishes) return [];
    const off = dishId * ctxDim;
    const climate = kitchenClimate[dishKit[dishId]] || 'temperate';
    const c0 = dishContext[off];      // national_iconic
    const c1 = dishContext[off + 1];  // festive_holiday
    const c2 = dishContext[off + 2];  // street_hawker
    const c4 = dishContext[off + 4];  // breakfast_brunch
    const c6 = dishContext[off + 6];  // warming_comfort
    const c7 = dishContext[off + 7];  // cooling_refreshing
    const c8 = dishContext[off + 8];  // harvest_seasonal
    const c9 = dishContext[off + 9];  // served_chilled
    const c10 = dishContext[off + 10]; // communal_feast

    const candidates = [];
    let hasChilledSummer = false;
    let hasFeastHoliday = false;
    let hasStreet = false;

    if (c0 >= 0.72) {
      candidates.push({ label: 'National Dish', score: c0 + 0.22 });
    }
    if (c1 >= 0.62) {
      if (climate === 'arid') {
        hasFeastHoliday = true;
        candidates.push({ label: 'Feast & Holiday', score: c1 + 0.08 });
      } else {
        candidates.push({ label: 'Holiday Favorite', score: c1 + 0.08 });
      }
    }
    if (c2 >= 0.62) {
      hasStreet = true;
      candidates.push({ label: 'Street Classic', score: c2 + 0.04 });
    }
    if (c4 >= 0.65) {
      candidates.push({ label: 'Breakfast Staple', score: c4 + 0.05 });
    }

    // Climate-aware thermal / seasonal badges (NEVER Winter/Summer/Autumn/Spring on tropical dishes!)
    // Guard against warm poached stews/broths getting chilled/summer tags from shared lineage bleed
    const isSavoryWarmForm = dishIsSweet[dishId] === 0 && (dishPrepMask[dishId] & PREP_CHILLED) === 0 && (dishFmt[dishId] === 0 || dishFmt[dishId] === 1 || dishFmt[dishId] === 10 || dishCraft[dishId] === 4 || dishCraft[dishId] === 6);
    const coolAllowed = !isSavoryWarmForm ? (c7 >= 0.62 && c7 >= c6 + 0.04) : (c7 >= 0.80 && c6 < 0.45);
    const chilledAllowed = !isSavoryWarmForm ? (c9 >= 0.68 && c9 >= c6 + 0.04) : (c9 >= 0.80 && c6 < 0.45);

    if (coolAllowed) {
      if (climate === 'tropical') {
        candidates.push({ label: 'Tropical Refreshing', score: c7 + 0.06 });
      } else if (climate === 'arid') {
        candidates.push({ label: 'Hot-Day Cooling', score: c7 + 0.06 });
      } else if (c9 >= 0.62 && chilledAllowed) {
        hasChilledSummer = true;
        candidates.push({ label: 'Chilled Summer', score: Math.max(c7, c9) + 0.06 });
      } else {
        candidates.push({ label: 'Summer Favorite', score: c7 + 0.05 });
      }
    } else if (c6 >= 0.62 && (!chilledAllowed || c6 >= c9)) {
      if (climate === 'tropical') {
        candidates.push({ label: 'Rainy-Day Comfort', score: c6 + 0.03 });
      } else if (climate === 'arid') {
        candidates.push({ label: 'Cool-Evening Comfort', score: c6 + 0.03 });
      } else {
        candidates.push({ label: 'Winter Comfort', score: c6 + 0.03 });
      }
    }

    if (c8 >= 0.62 && (climate === 'temperate' || climate === 'cold')) {
      candidates.push({ label: 'Autumn / Harvest', score: c8 });
    }
    if (chilledAllowed && !hasChilledSummer) {
      candidates.push({ label: 'Served Chilled', score: c9 + 0.03 });
    }
    if (c10 >= 0.65 && !hasFeastHoliday) {
      candidates.push({ label: 'Communal Feast', score: c10 });
    }

    // Extended V10 historical / ritual context badges (dims 12..19)
    if (ctxDim >= 20) {
      const c12 = dishContext[off + 12]; // restorative_stamina
      const c13 = dishContext[off + 13]; // handheld_portable
      const c14 = dishContext[off + 14]; // royal_court_banquet
      const c15 = dishContext[off + 15]; // humble_peasant_soul
      const c17 = dishContext[off + 17]; // condiment_dip_ritual
      const c18 = dishContext[off + 18]; // fermented_umami_aged

      if (c14 >= 0.72) candidates.push({ label: 'Royal Banquet', score: c14 + 0.03 });
      if (c12 >= 0.72) candidates.push({ label: 'Restorative Classic', score: c12 + 0.02 });
      if (c17 >= 0.72) candidates.push({ label: 'Dipping Ritual', score: c17 + 0.02 });
      if (c18 >= 0.74) candidates.push({ label: 'Fermented Depth', score: c18 });
      if (c13 >= 0.74 && !hasStreet) candidates.push({ label: 'Handheld Classic', score: c13 });
      if (c15 >= 0.74 && c14 < 0.50) candidates.push({ label: 'Peasant Soul', score: c15 - 0.02 });
    }

    if (candidates.length <= 1) return candidates.map((x) => x.label);
    candidates.sort((a, b) => b.score - a.score);
    const out = [];
    for (let i = 0; i < candidates.length && out.length < 3; i++) {
      if (!out.includes(candidates[i].label)) out.push(candidates[i].label);
    }
    return out;
  }

  function getDish(id) {
    if (id == null || id < 0 || id >= nDishes) return null;
    let d = dishCache[id];
    if (d) return d;
    const rec = rawDishes[id];
    const k = kitchens[dishKit[id]];
    const fOff = id * 6;
    const lane = CRAFT_LANE_DEFS[dishCraft[id]] || CRAFT_LANE_DEFS[6];
    const archObj = archetypeMeta[dishArch[id]];
    d = {
      id,
      name: rec[0],
      kitchenId: k.id,
      kitchenCode: k.code,
      kitchenName: k.name,
      shortKitchenName: k.shortName || k.name,
      macroRegion: k.macroRegion || k.continent || '',
      continent: k.continent || k.macroRegion || '',
      countryId: k.countryId || '',
      countryName: k.countryName || k.country || '',
      iso2: k.iso2 || '',
      flag: k.flag || '',
      city: k.city,
      country: k.countryName || k.country || '',
      climate: kitchenClimate[dishKit[id]] || 'temperate',
      contextTags: getDishContextTags(id),
      lineage: (dishLineage && dishLineage[id] !== 255 && lineageNames[dishLineage[id]]) ? lineageNames[dishLineage[id]] : '',
      format: formats[dishFmt[id]],
      base: bases[dishBase[id]],
      course: courses[dishCourse[id]] || 'Savory Main',
      category: CATEGORY_IDS[dishCategory[id]] || 'grilled_roasted_seared',
      archetype: archObj ? (typeof archObj === 'string' ? archObj : archObj.id) : '',
      craftId: lane.id,
      craftLabel: lane.label,
      cookMinutes: dishCook[id],
      blurb: rec[6],
      ingredients: rec[7].map((idx) => ingredients[idx]),
      techniques: rec[8].map((idx) => techniques[idx]),
      flavor: {
        rich: Math.round(flavors[fOff] * 100) / 100,
        fiery: Math.round(flavors[fOff + 1] * 100) / 100,
        bright: Math.round(flavors[fOff + 2] * 100) / 100,
        savory: Math.round(flavors[fOff + 3] * 100) / 100,
        aromatic: Math.round(flavors[fOff + 4] * 100) / 100,
        sweet: Math.round(flavors[fOff + 5] * 100) / 100,
      },
      isVegetarian: dishVeg[id] === 1,
    };
    dishCache[id] = d;
    return d;
  }

  // --- Grounded Culinary Explanations & IDF/Role-Grouped Ingredient Swaps ---

  function pushHeroNotes(maskLo, maskHi, notes, maxCount) {
    if (maskLo) {
      for (let i = 0; i < HERO_LO_PATTERNS.length && notes.length < maxCount; i++) {
        if (maskLo & HERO_LO_PATTERNS[i].bit) {
          const lbl = HERO_LO_PATTERNS[i].label;
          if (!notes.includes(lbl)) notes.push(lbl);
        }
      }
    }
    if (maskHi && notes.length < maxCount) {
      for (let i = 0; i < HERO_HI_PATTERNS.length && notes.length < maxCount; i++) {
        if (maskHi & HERO_HI_PATTERNS[i].bit) {
          const lbl = HERO_HI_PATTERNS[i].label;
          if (!notes.includes(lbl)) notes.push(lbl);
        }
      }
    }
  }

  function pushSharedContextNote(origId, destId, notes, maxCount) {
    if (notes.length >= maxCount) return;
    const sameLineage = Boolean(dishLineage && dishLineage[origId] !== 255 && dishLineage[origId] === dishLineage[destId]);
    let bestLabel = null;
    let bestScore = 0.0;

    if (dishContext && ctxDim >= 12) {
      const oOff = origId * ctxDim;
      const dOff = destId * ctxDim;
      const hasChilledNote = notes.some((n) => /chilled|cool/i.test(n));

      const mFestive = Math.min(dishContext[oOff + 1], dishContext[dOff + 1]);
      if (mFestive >= 0.62 && mFestive + 0.10 > bestScore) {
        bestScore = mFestive + 0.10;
        bestLabel = 'Both festive holiday favorites';
      }
      const mBreakfast = Math.min(dishContext[oOff + 4], dishContext[dOff + 4]);
      if (mBreakfast >= 0.64 && mBreakfast + 0.08 > bestScore) {
        bestScore = mBreakfast + 0.08;
        bestLabel = 'Both morning & breakfast favorites';
      }
      const mCool = Math.min(
        Math.max(dishContext[oOff + 7], dishContext[oOff + 9] * 0.94),
        Math.max(dishContext[dOff + 7], dishContext[dOff + 9] * 0.94)
      );
      if (!hasChilledNote && mCool >= 0.62 && mCool + 0.07 > bestScore) {
        bestScore = mCool + 0.07;
        bestLabel = 'Both cooling hot-weather dishes';
      }
      const mNat = Math.min(dishContext[oOff], dishContext[dOff]);
      if (mNat >= 0.72 && mNat + 0.05 > bestScore) {
        bestScore = mNat + 0.05;
        bestLabel = 'Both iconic national dishes';
      }
      const mStreet = Math.min(dishContext[oOff + 2], dishContext[dOff + 2]);
      if (mStreet >= 0.62 && mStreet + 0.03 > bestScore) {
        bestScore = mStreet + 0.03;
        bestLabel = 'Both street-food staples';
      }
      const mWarm = Math.min(dishContext[oOff + 6], dishContext[dOff + 6]);
      if (mWarm >= 0.64 && mCool < 0.45 && mWarm + 0.01 > bestScore) {
        bestScore = mWarm + 0.01;
        bestLabel = 'Both warming comfort classics';
      }
      const mCommunal = Math.min(dishContext[oOff + 10], dishContext[dOff + 10]);
      if (mCommunal >= 0.64 && mCommunal > bestScore) {
        bestScore = mCommunal;
        bestLabel = 'Both shared communal centerpieces';
      }

      if (ctxDim >= 20) {
        const mDip = Math.min(dishContext[oOff + 17], dishContext[dOff + 17]);
        if (mDip >= 0.64 && mDip + 0.09 > bestScore) {
          bestScore = mDip + 0.09;
          const bothChilled = mCool >= 0.48 || ((dishPrepMask[origId] & dishPrepMask[destId] & PREP_CHILLED) !== 0);
          bestLabel = bothChilled ? 'Both chilled dipping-sauce classics' : 'Both dipping-sauce rituals';
        }
        const mRoyal = Math.min(dishContext[oOff + 14], dishContext[dOff + 14]);
        if (mRoyal >= 0.66 && mRoyal + 0.07 > bestScore) {
          bestScore = mRoyal + 0.07;
          bestLabel = 'Both royal banquet centerpieces';
        }
        const mRestor = Math.min(dishContext[oOff + 12], dishContext[dOff + 12]);
        if (mRestor >= 0.66 && mRestor + 0.06 > bestScore) {
          bestScore = mRestor + 0.06;
          const isBroth = dishFmt[origId] === 1 || dishFmt[destId] === 1 || dishCraft[origId] === 4;
          bestLabel = isBroth ? 'Both restorative broths' : 'Both restorative comfort classics';
        }
        const mPeasant = Math.min(dishContext[oOff + 15], dishContext[dOff + 15]);
        if (mPeasant >= 0.68 && mPeasant + 0.03 > bestScore) {
          bestScore = mPeasant + 0.03;
          bestLabel = 'Both working-class comfort icons';
        }
        const mHandheld = Math.min(dishContext[oOff + 13], dishContext[dOff + 13]);
        if (mHandheld >= 0.68 && mHandheld + 0.02 > bestScore) {
          bestScore = mHandheld + 0.02;
          bestLabel = 'Both handheld street favorites';
        }
        const mFerm = Math.min(dishContext[oOff + 18], dishContext[dOff + 18]);
        if (mFerm >= 0.68 && mFerm + 0.02 > bestScore) {
          bestScore = mFerm + 0.02;
          bestLabel = 'Both fermented umami classics';
        }
        const mText = Math.min(dishContext[oOff + 19], dishContext[dOff + 19]);
        if (mText >= 0.70 && mText + 0.01 > bestScore) {
          bestScore = mText + 0.01;
          bestLabel = 'Both prized for crisp-tender contrast';
        }
      }
    }

    if (bestLabel && !notes.includes(bestLabel)) {
      notes.push(bestLabel);
    } else if (sameLineage && !notes.includes('Shared cross-cultural lineage')) {
      notes.push('Shared cross-cultural lineage');
    }
  }

  function buildWhatTravels(origId, destId) {
    const notes = [];
    const oFmt = dishFmt[origId];
    const dFmt = dishFmt[destId];
    const oBase = dishBase[origId];
    const dBase = dishBase[destId];

    // 0. Dedicated Dessert-to-Dessert concrete explanation (Hero-Ingredient FIRST!)
    if (dishIsSweet[origId] === 1 && dishIsSweet[destId] === 1) {
      const oTLo = dishTitleHeroLo[origId];
      const oTHi = dishTitleHeroHi[origId] & HERO_SWEET_HEAD_HI;
      const dAllLo = dishHeroLo[destId];
      const dAllHi = dishHeroHi[destId] & HERO_SWEET_HEAD_HI;
      // 0a. Exact origin headline hero match (e.g. "Same apple heart", "Same lemon brightness", "Same chocolate heart")
      const headMatchLo = (oTLo & dAllLo) >>> 0;
      const headMatchHi = (oTHi & dAllHi) >>> 0;
      if (headMatchLo || headMatchHi) {
        pushHeroNotes(headMatchLo, headMatchHi, notes, 1);
      }
      // 0b. Shared dessert form ("Both pies & tarts", "Both cakes & tortes", etc.)
      const sharedDF = (dishDessertMask[origId] & dishDessertMask[destId]) & DESSERT_FORM_MASK;
      if (sharedDF) {
        for (let i = 0; i < DESSERT_FORM_PATTERNS.length; i++) {
          if (sharedDF & DESSERT_FORM_PATTERNS[i].bit) {
            notes.push(DESSERT_FORM_PATTERNS[i].label);
            break;
          }
        }
      }
      // 0c. Additional concrete shared hero ingredients (e.g. cinnamon, walnut, caramel, honey, cheese)
      const sharedHLo = ((dishHeroLo[origId] & dAllLo) & ~headMatchLo) >>> 0;
      const sharedHHi = ((dishHeroHi[origId] & dAllHi) & ~headMatchHi) >>> 0;
      if ((sharedHLo || sharedHHi) && notes.length < 3) {
        pushHeroNotes(sharedHLo, sharedHHi, notes, Math.min(3, notes.length + 1));
      }
      // 0d. Graceful family note when no exact hero matched (never use coarse 19-fruit bit 1<<10!)
      if (!headMatchLo && !headMatchHi && !sharedHLo && !sharedHHi && notes.length < 3) {
        if ((dishHeroLo[origId] & HERO_ORCHARD_LO) && (dAllLo & HERO_ORCHARD_LO)) {
          notes.push('Orchard fruit baking spirit');
        } else if ((dishHeroLo[origId] & HERO_CITRUS_LO) && (dAllLo & HERO_CITRUS_LO)) {
          notes.push('Bright citrus baking notes');
        } else if ((dishHeroLo[origId] & HERO_BERRY_LO) && (dAllLo & HERO_BERRY_LO)) {
          notes.push('Bright berry fruit notes');
        } else if ((dishHeroLo[origId] & HERO_NUT_LO) && (dAllLo & HERO_NUT_LO)) {
          notes.push('Toasted nut sweetness');
        } else if ((dishHeroLo[origId] & HERO_DARK_LO) && (dAllLo & HERO_DARK_LO)) {
          notes.push('Rich roasted dessert depth');
        } else {
          const sharedDFl = (dishDessertMask[origId] & dishDessertMask[destId]) & (DESSERT_FLAV_MASK & ~(1 << 10));
          if (sharedDFl) {
            for (let i = 0; i < DESSERT_FLAV_PATTERNS.length; i++) {
              if (sharedDFl & DESSERT_FLAV_PATTERNS[i].bit) {
                notes.push(DESSERT_FLAV_PATTERNS[i].label);
                break;
              }
            }
          }
        }
      }
      if (dishCraft[origId] === dishCraft[destId] && notes.length < 3 && CRAFT_SHARED_LABELS[dishCraft[origId]]) {
        notes.push(CRAFT_SHARED_LABELS[dishCraft[origId]]);
      }
      pushSharedContextNote(origId, destId, notes, 3);
      if (notes.length < 3) {
        const oF = origId * 6;
        const dF = destId * 6;
        if (Math.min(flavors[oF], flavors[dF]) >= 0.58 && notes.length < 3) notes.push('Silky, comforting richness');
        if (Math.min(flavors[oF + 4], flavors[dF + 4]) >= 0.52 && notes.length < 3) notes.push('Warm aromatic notes');
        if (Math.min(flavors[oF + 5], flavors[dF + 5]) >= 0.52 && notes.length < 3) notes.push('Sweet bakery soul');
      }
      if (notes.length === 0) notes.push('Both sweet treats & desserts');
      return notes.slice(0, 4);
    }

    // 1. Concrete primary meat/seafood/protein match FIRST (what you immediately recognize on the plate!)
    if (dishIsSweet[origId] === 0 && dishIsSweet[destId] === 0) {
      const sharedTM = (dishTitleMeatMask[origId] & dishTitleMeatMask[destId]) >>> 0;
      const sharedM = sharedTM || ((dishTitleMeatMask[origId] & dishMeatMask[destId]) >>> 0) || ((dishMeatMask[origId] & dishMeatMask[destId]) >>> 0);
      if (sharedM) {
        for (let i = 0; i < MEAT_HERO_PATTERNS.length; i++) {
          if (sharedM & MEAT_HERO_PATTERNS[i].bit) {
            notes.push(MEAT_HERO_PATTERNS[i].label);
            break;
          }
        }
      } else {
        const sharedTP = dishTitleProteinMask[origId] & dishTitleProteinMask[destId];
        const sharedP = sharedTP || (dishProteinMask[origId] & dishProteinMask[destId]);
        if (sharedP) {
          for (let i = 0; i < PROTEIN_PATTERNS.length; i++) {
            if (sharedP & PROTEIN_PATTERNS[i].bit) {
              notes.push(PROTEIN_PATTERNS[i].label);
              break;
            }
          }
        } else if (oBase === dBase && oBase !== 7) {
          const bothMeatless = (dishProteinMask[origId] & ANIMAL_PROTEIN_MASK) === 0 && (dishProteinMask[destId] & ANIMAL_PROTEIN_MASK) === 0;
          if (oBase !== 5 || bothMeatless) notes.push(BASE_PHRASES[oBase]);
        }
      }
    }

    // 2. Concrete category / visual form match SECOND
    const oCat = dishCategory[origId];
    const dCat = dishCategory[destId];
    if (oCat === dCat && CATEGORY_LABELS[oCat]) {
      notes.push(CATEGORY_LABELS[oCat]);
    } else {
      const sharedC = dishCarrierMask[origId] & dishCarrierMask[destId];
      if (sharedC) {
        for (let i = 0; i < CARRIER_PATTERNS.length; i++) {
          if (sharedC & CARRIER_PATTERNS[i].bit) {
            notes.push(CARRIER_PATTERNS[i].label);
            break;
          }
        }
      } else if (oFmt === dFmt) {
        notes.push(FMT_PHRASES[oFmt] || `${formats[oFmt]} craft`);
      } else if (FORMAT_AFF_LUT[(oFmt << 4) | dFmt] >= 0.5) {
        notes.push(`${formats[oFmt]} → ${formats[dFmt]} rhythm`);
      }
    }

    // 2.5. Shared serving style (chilled/cold savory or poached/steamed) — high-signal culinary bridge!
    const sharedPrep = dishPrepMask[origId] & dishPrepMask[destId];
    if ((sharedPrep & PREP_CHILLED) !== 0 && notes.length < 4) {
      notes.push('Both served chilled or cool');
    } else if ((sharedPrep & PREP_POACHED) !== 0 && notes.length < 4) {
      notes.push('Both gently poached or steamed');
    }

    // 2.6. Shared recipe-book / cultural occasion & thermal context
    pushSharedContextNote(origId, destId, notes, 4);

    // 3. Shared spice profile OR shared clean/delicate lack-of-spice profile!
    if (dishSpiceLvl[origId] === 0 && dishSpiceLvl[destId] === 0 && notes.length < 4) {
      notes.push('Clean, delicate unspiced balance');
    } else {
      const sharedSp = dishSpiceMask[origId] & dishSpiceMask[destId];
      if (sharedSp && notes.length < 4) {
        for (let i = 0; i < SPICE_COMBO_PATTERNS.length; i++) {
          if (sharedSp & SPICE_COMBO_PATTERNS[i].bit) {
            notes.push(SPICE_COMBO_PATTERNS[i].label);
            break;
          }
        }
      }
    }

    // 4. Shared concrete star vegetable / hero produce body
    if (notes.length < 4) {
      const shSavHead = (dishTitleHeroHi[origId] & dishHeroHi[destId] & HERO_SAVORY_PROD_HI) >>> 0;
      const shSavBoth = shSavHead || ((dishHeroHi[origId] & dishHeroHi[destId] & HERO_SAVORY_PROD_HI) >>> 0);
      if (shSavBoth) {
        pushHeroNotes(0, shSavBoth, notes, notes.length + 1);
      } else {
        const sharedTVeg = dishTitleVegMask[origId] & dishTitleVegMask[destId];
        const sharedVeg = sharedTVeg || (dishVegMask[origId] & dishVegMask[destId]);
        if (sharedVeg) {
          for (let i = 0; i < VEG_PRODUCE_PATTERNS.length; i++) {
            if (sharedVeg & VEG_PRODUCE_PATTERNS[i].bit) {
              notes.push(VEG_PRODUCE_PATTERNS[i].label);
              break;
            }
          }
        }
      }
    }

    // 4. Shared cooking method / technique (avoid repeating the exact same phrase as carrier, e.g. fried/brothy/grilled)
    const craftLbl = CRAFT_SHARED_LABELS[dishCraft[origId]];
    const dupCraft = craftLbl && notes.some((n) => (
      (dishCraft[origId] === 3 && /fried|crisp/i.test(n)) ||
      (dishCraft[origId] === 2 && /grill|char/i.test(n)) ||
      (dishCraft[origId] === 4 && /broth|soup|poach|steam/i.test(n)) ||
      (dishCraft[origId] === 0 && /raw|salad|fresh|chilled|cool/i.test(n)) ||
      (dishCraft[origId] === 6 && /simmer|stew|curry|braise/i.test(n))
    ));
    if (dishCraft[origId] === dishCraft[destId] && !dupCraft && notes.length < 4 && craftLbl) {
      notes.push(craftLbl);
    } else {
      const sharedT = techMask[origId] & techMask[destId];
      if (sharedT && notes.length < 4) {
        const bit = 31 - Math.clz32(sharedT & -sharedT);
        if (techniques[bit]) notes.push(`${techniques[bit]} technique`);
      }
    }

    const oF = origId * 6;
    const dF = destId * 6;
    if (Math.min(flavors[oF], flavors[dF]) >= 0.62 && notes.length < 4) notes.push('Silky, comforting richness');
    if (Math.min(flavors[oF + 1], flavors[dF + 1]) >= 0.52 && notes.length < 4) notes.push('Warming chili heat');
    if (Math.min(flavors[oF + 2], flavors[dF + 2]) >= 0.55 && notes.length < 4) notes.push('Bright, zesty lift');
    if (Math.min(flavors[oF + 4], flavors[dF + 4]) >= 0.60 && notes.length < 4) notes.push('Layered spice aroma');
    if (Math.min(flavors[oF + 3], flavors[dF + 3]) >= 0.65 && notes.length < 4) notes.push('Deep savory depth');
    if (Math.min(flavors[oF + 5], flavors[dF + 5]) >= 0.58 && notes.length < 4) notes.push('Caramelized sweet balance');

    if (notes.length < 3) {
      const tArr = rawDishes[destId][8];
      notes.push(`${(tArr.length ? techniques[tArr[0]] : 'Balanced')} finish`);
    }
    return notes.slice(0, 4);
  }

  // Zero-GC scratch buffers for IDF/role-grouped ingredient swaps
  const SWAP_CAP = 64;
  const swapIds = new Int32Array(SWAP_CAP);
  const swapScores = new Float32Array(SWAP_CAP);
  const swapRoles = new Uint8Array(SWAP_CAP);
  const swapUsed = new Uint8Array(SWAP_CAP);
  const keptIds = new Int32Array(SWAP_CAP);
  const keptScores = new Float32Array(SWAP_CAP);

  function pickRoleDiverseTop3Scratch(nCands, preferredRoleMask) {
    const out = [];
    let usedRoles = 0;
    for (let i = 0; i < nCands; i++) swapUsed[i] = 0;
    for (let k = 0; k < 3 && k < nCands; k++) {
      let bestIdx = -1;
      let bestEff = -1e9;
      for (let i = 0; i < nCands; i++) {
        if (swapUsed[i]) continue;
        const rBit = 1 << swapRoles[i];
        let eff = swapScores[i];
        if (usedRoles & rBit) eff -= 0.28;
        if ((preferredRoleMask & rBit) && !(usedRoles & rBit)) eff += 0.22;
        if (eff > bestEff) { bestEff = eff; bestIdx = i; }
      }
      if (bestIdx < 0) break;
      swapUsed[bestIdx] = 1;
      usedRoles |= (1 << swapRoles[bestIdx]);
      out.push(ingredients[swapIds[bestIdx]]);
    }
    return { out, usedRoles };
  }

  function buildCustomsSwap(origId, destId, decState) {
    const oKit = dishKit[origId];
    const dKit = dishKit[destId];
    const sameKit = oKit === dKit;

    const dStamp = stampDishIngs(destId);
    const oS = ingOff[origId];
    const oE = ingOff[origId + 1];
    let nKept = 0;
    let nLeave = 0;

    for (let p = oS; p < oE; p++) {
      const iid = ingData[p];
      if (ingIsNeutral[iid]) continue;
      if (ingStamp[iid] === dStamp) {
        if (nKept < SWAP_CAP) {
          keptIds[nKept] = iid;
          keptScores[nKept] = idf[iid] + ROLE_SWAP_BONUS[ingRoles[iid]];
          nKept++;
        }
      } else if (nLeave < SWAP_CAP) {
        const role = ingRoles[iid];
        const idfTerm = Math.min(2.2, idf[iid] * 0.42);
        const specTerm = sameKit ? 0 : (kitSpecScore(oKit, iid) - 0.55 * kitSpecScore(dKit, iid));
        swapIds[nLeave] = iid;
        swapRoles[nLeave] = role;
        swapScores[nLeave] = 0.52 * specTerm + 0.48 * idfTerm + ROLE_SWAP_BONUS[role];
        nLeave++;
      }
    }

    const { out: leaving, usedRoles: leaveRoleMask } = pickRoleDiverseTop3Scratch(nLeave, 0);

    const oStamp = stampDishIngs(origId);
    const dS = ingOff[destId];
    const dE = ingOff[destId + 1];
    let nArrive = 0;

    for (let p = dS; p < dE; p++) {
      const iid = ingData[p];
      if (ingStamp[iid] !== oStamp && !ingIsNeutral[iid] && nArrive < SWAP_CAP) {
        const role = ingRoles[iid];
        const idfTerm = Math.min(2.2, idf[iid] * 0.42);
        const specTerm = sameKit ? 0 : (kitSpecScore(dKit, iid) - 0.55 * kitSpecScore(oKit, iid));
        const decBoost = decState ? 0.35 * getDecProb(decState, iid) : 0;
        swapIds[nArrive] = iid;
        swapRoles[nArrive] = role;
        swapScores[nArrive] = 0.50 * specTerm + 0.45 * idfTerm + ROLE_SWAP_BONUS[role] + decBoost;
        nArrive++;
      }
    }

    const { out: arriving } = pickRoleDiverseTop3Scratch(nArrive, leaveRoleMask);

    // Top-4 kept without allocating sort arrays
    const kept = [];
    for (let k = 0; k < 4 && k < nKept; k++) {
      let bestIdx = -1;
      let bestS = -1e9;
      for (let i = 0; i < nKept; i++) {
        if (keptScores[i] > bestS) { bestS = keptScores[i]; bestIdx = i; }
      }
      if (bestIdx < 0) break;
      kept.push(ingredients[keptIds[bestIdx]]);
      keptScores[bestIdx] = -1e9;
    }
    if (!kept.length) {
      for (let p = dS; p < dE && kept.length < 3; p++) {
        if (ingStamp[ingData[p]] === oStamp) kept.push(ingredients[ingData[p]]);
      }
    }

    if (!leaving.length) {
      for (let p = oS; p < oE && leaving.length < 2; p++) {
        if (!NOISE_ING_RE.test(ingredients[ingData[p]])) leaving.push(ingredients[ingData[p]]);
      }
    }
    if (!arriving.length) {
      for (let p = dS; p < dE && arriving.length < 2; p++) {
        if (!NOISE_ING_RE.test(ingredients[ingData[p]])) arriving.push(ingredients[ingData[p]]);
      }
    }

    return { leaving, arriving, kept };
  }

  function kinshipFromSignals({ samePolarity, sameCat, sameFmt, sameBase, sameArch, sameCook, flavorClose, spiceClash, sharedPrep }) {
    if (!samePolarity) {
      return { kinshipTier: 4, kinshipLabel: 'Distant Cousin' };
    }
    const strongPrep = (sharedPrep & (PREP_CHILLED | PREP_POACHED)) !== 0;
    const bothChilledPoached = (sharedPrep & (PREP_CHILLED | PREP_POACHED)) === (PREP_CHILLED | PREP_POACHED);
    if (!spiceClash && sameBase && (bothChilledPoached || ((sameCat || sameArch || strongPrep) && sameCook && flavorClose))) {
      return { kinshipTier: 1, kinshipLabel: 'Direct Equivalent' };
    }
    if (!spiceClash && ((sameBase && (sameFmt || sameCat || strongPrep || sameCook)) || (sameCat && flavorClose))) {
      return { kinshipTier: 2, kinshipLabel: 'Close Equivalent' };
    }
    if (sameBase || sameFmt || sameCat || sameArch) {
      return { kinshipTier: 3, kinshipLabel: 'Local Parallel' };
    }
    return { kinshipTier: 4, kinshipLabel: 'Distant Cousin' };
  }

  function computeFlavorDeltas(originId, targetId) {
    const oOff = originId * 6;
    const tOff = targetId * 6;
    const deltas = new Array(6);
    const pos = [];
    const neg = [];
    for (let k = 0; k < 6; k++) {
      const sp = FLAVOR_DELTA_SPEC[k];
      const fromPct = Math.round(flavors[oOff + sp.idx] * 100);
      const toPct = Math.round(flavors[tOff + sp.idx] * 100);
      const deltaPct = toPct - fromPct;
      deltas[k] = { key: sp.key, label: sp.label, fromPct, toPct, deltaPct };
      if (deltaPct >= 6) pos.push(deltas[k]);
      else if (deltaPct <= -6) neg.push(deltas[k]);
    }
    pos.sort((a, b) => b.deltaPct - a.deltaPct);
    neg.sort((a, b) => a.deltaPct - b.deltaPct);
    return {
      flavorDeltas: deltas,
      addedProperties: pos.slice(0, 3).map((d) => `+${d.deltaPct}% ${d.label}`),
      reducedProperties: neg.slice(0, 2).map((d) => `−${Math.abs(d.deltaPct)}% ${d.label}`),
    };
  }

  // --- Holistic 6-Pillar Culinary Similarity Scorer (Form + Cook Method + Protein + Veggies + Flavor + Neural Soul) ---
  function computeProteinSim(o, d) {
    if (dishIsSweet[o] === 1 && dishIsSweet[d] === 1) return 0.60;
    if (dishIsSweet[o] !== dishIsSweet[d]) return -0.35;
    const oTP = dishTitleProteinMask[o];
    const dTP = dishTitleProteinMask[d];
    const oP = dishProteinMask[o];
    const dP = dishProteinMask[d];
    const oHeadAnim = oTP & ANIMAL_PROTEIN_MASK;
    const dHeadAnim = dTP & ANIMAL_PROTEIN_MASK;

    // Exact concrete meat/seafood named in BOTH titles (Duck<->Duck, Salmon<->Salmon, Lobster<->Lobster, Rabbit<->Rabbit, Veal<->Veal)
    const oTM = dishTitleMeatMask[o];
    const dTM = dishTitleMeatMask[d];
    if (oTM && dTM) {
      if (oTM & dTM) return 1.00;
      const subFam = meatSubFamilyMask(oTM);
      if (subFam && (dTM & subFam)) return 0.60;
      if (((oTM & MEAT_LAND_BITS) && (dTM & MEAT_LAND_BITS)) || ((oTM & MEAT_SEA_BITS) && (dTM & MEAT_SEA_BITS))) return 0.34;
      return -0.15;
    }

    // Exact protein named in BOTH titles (Egg<->Egg, Tofu<->Tofu, Cheese<->Cheese, Beans<->Beans)
    if (oTP && dTP && (oTP & dTP)) return 1.00;

    // Headline Tofu/Tempeh priority (e.g. Mapo Tofu): require tofu/tempeh for top protein score instead of letting secondary pork hijack!
    if ((oTP & (1 << 8)) !== 0) {
      if ((dP & (1 << 8)) !== 0) return 0.94;
      if ((oP & dP & ANIMAL_PROTEIN_MASK) !== 0) return 0.50;
      if ((dP & ANIMAL_PROTEIN_MASK) === 0) return 0.44;
      return 0.15;
    }

    // If origin names an explicit headline animal protein (e.g. Clam Chowder -> shellfish), require matching THAT protein
    // rather than letting a secondary garnish meat (e.g. bacon) trigger a false 0.90 match!
    if (oHeadAnim) {
      if (dP & oHeadAnim) {
        if (dHeadAnim && !(dHeadAnim & oHeadAnim)) return 0.42;
        return 0.90;
      }
      if ((oHeadAnim & POULTRY_MASK) && (dP & POULTRY_MASK)) return 0.58;
      if ((oHeadAnim & RED_MEAT_MASK) && (dP & RED_MEAT_MASK)) return 0.58;
      if ((oHeadAnim & SEAFOOD_MASK) && (dP & SEAFOOD_MASK)) return 0.60;
      // Secondary garnish meat overlap only (e.g. Clam Chowder bacon vs pork soup): keep modest or penalize sea/land clash
      if ((oHeadAnim & SEAFOOD_MASK) && !(dP & SEAFOOD_MASK)) return -0.15;
      if ((oHeadAnim & LAND_MEAT_MASK) && (dP & LAND_MEAT_MASK)) return 0.28;
      return -0.15;
    }

    // Exact primary protein match across ingredients (when origin title didn't name a specific animal)
    if (oP && dP && (oP & dP)) {
      if (dHeadAnim && !(oP & dHeadAnim)) return 0.42;
      return 0.90;
    }
    // Same animal/protein family (chicken <-> duck, beef <-> lamb, fish <-> shellfish)
    if ((oP & POULTRY_MASK) && (dP & POULTRY_MASK)) return 0.58;
    if ((oP & RED_MEAT_MASK) && (dP & RED_MEAT_MASK)) return 0.58;
    if ((oP & SEAFOOD_MASK) && (dP & SEAFOOD_MASK)) return 0.60;
    const oMeat = (oP & ANIMAL_PROTEIN_MASK) !== 0;
    const dMeat = (dP & ANIMAL_PROTEIN_MASK) !== 0;
    if (!oMeat && !dMeat) {
      if ((oP & MEATLESS_PROT_MASK) && (dP & MEATLESS_PROT_MASK)) return 0.52;
      return 0.48; // Both meatless veggie/grain dishes -> let veggies, method, format & flavor decide!
    }
    // Both land meats (e.g. pork <-> beef in noodle soup or wraps): gentle middle ground when method+form align
    if ((oP & LAND_MEAT_MASK) && (dP & LAND_MEAT_MASK)) return 0.30;
    // Cross-kingdom mismatch (e.g. chicken <-> tuna, or meat <-> vegan)
    return -0.15;
  }

  function computeVegSim(o, d) {
    const oTV = dishTitleVegMask[o];
    const dTV = dishTitleVegMask[d];
    if (oTV && dTV && (oTV & dTV)) return 1.00; // Same star veggie/produce in both titles (e.g. Eggplant <-> Eggplant, Potato <-> Potato)!
    const oV = dishVegMask[o];
    const dV = dishVegMask[d];
    if (!oV || !dV) return 0.25; // Neutral when neither has standout produce markers
    const shared = oV & dV;
    if (!shared) return 0.0;
    // Extra weight if one's title star vegetable appears in the other's produce body
    const titleBridge = ((oTV & dV) !== 0 || (dTV & oV) !== 0) ? 0.22 : 0.0;
    const unionCnt = popcount32(oV | dV);
    const sharedCnt = popcount32(shared);
    return Math.min(1.0, (sharedCnt / Math.max(1, unionCnt)) * 1.15 + titleBridge);
  }

  function computeCookSim(o, d) {
    const craftAff = CRAFT_AFF_LUT[dishCraft[o] * 7 + dishCraft[d]];
    const oT = techMask[o];
    const dT = techMask[d];
    let techSim = 0.25;
    if (oT && dT) {
      const sh = oT & dT;
      if (sh) {
        const minT = Math.min(popcount32(oT), popcount32(dT));
        techSim = Math.min(1.0, popcount32(sh) / Math.max(1, minT));
      } else {
        techSim = 0.0;
      }
    }
    const logDiff = Math.abs(dishLogCook[o] - dishLogCook[d]);
    const timeSim = Math.max(0.0, 1.0 - logDiff * 0.55);
    return 0.52 * craftAff + 0.40 * techSim + 0.08 * timeSim;
  }

  function computeSpiceSim(o, d) {
    const oLvl = dishSpiceLvl[o];
    const dLvl = dishSpiceLvl[d];
    const lvlDiff = Math.abs(oLvl - dLvl);
    // Clamp effective fiery when mild-classic guard forced sLvl=0 (prevents Hainanese Chicken Rice dipping chili from penalizing clean targets!)
    const oFiery = oLvl === 0 ? Math.min(0.15, flavors[o * 6 + 1]) : flavors[o * 6 + 1];
    const dFiery = dLvl === 0 ? Math.min(0.15, flavors[d * 6 + 1]) : flavors[d * 6 + 1];
    // Explicit LACK-OF-SPICE purity match: two delicate, clean, unspiced dishes!
    if (oLvl === 0 && dLvl === 0) return 0.96;
    // Clash penalty when one dish is delicate/unspiced and the other is fiery or heavily spiced
    if ((oLvl === 0 && dFiery >= 0.45) || (dLvl === 0 && oFiery >= 0.45)) {
      return -0.28;
    }
    if ((oLvl === 0 && dLvl >= 2) || (dLvl === 0 && oLvl >= 2)) {
      return lvlDiff >= 3 ? -0.36 : -0.18;
    }
    // Strong clash penalty when a fiery level-3 dish meets a mild/bland level-1 dish (e.g. Mapo Tofu vs Sukiyaki)
    if (lvlDiff >= 2 && Math.abs(oFiery - dFiery) >= 0.42) {
      return -0.24;
    }
    const oM = dishSpiceMask[o];
    const dM = dishSpiceMask[d];
    let comboSim = 0.35;
    if (oM && dM) {
      const sh = oM & dM;
      const union = oM | dM;
      // Extra credit for matching active spice bits (chili, warm spice, curry blend)
      const shAct = sh & SPICE_ACTIVE_BITS;
      const oAct = oM & SPICE_ACTIVE_BITS;
      const dAct = dM & SPICE_ACTIVE_BITS;
      const jacc = popcount32(sh) / Math.max(1, popcount32(union));
      const actBonus = (oAct && dAct) ? (shAct ? 0.24 : -0.10) : 0.0;
      comboSim = Math.max(0.0, Math.min(1.0, jacc * 1.15 + actBonus));
    }
    const intensitySim = lvlDiff === 0 ? 1.0 : lvlDiff === 1 ? 0.68 : 0.15;
    return 0.58 * comboSim + 0.42 * intensitySim;
  }

  function computeSweetnessSim(o, d) {
    const oSw = flavors[o * 6 + 5];
    const dSw = flavors[d * 6 + 5];
    const diff = Math.abs(oSw - dSw);
    const oGlaze = (dishSpiceMask[o] & (1 << 9)) !== 0;
    const dGlaze = (dishSpiceMask[d] & (1 << 9)) !== 0;
    const baseSim = 1.0 - Math.min(1.0, diff * 1.45);
    if (dishIsSweet[o] === 0 && dishIsSweet[d] === 0) {
      // Penalize strong savory-vs-sweetness clash (e.g. bone-dry Cacio e Pepe vs sugary Pad Thai or Sauerbraten)
      if (diff > 0.45) return -0.20;
      // Distinguish pure savory vs sweet-and-savory glazed dishes (e.g. Teriyaki, Al Pastor, Tagine with fruit)
      if (oGlaze && dGlaze) return Math.min(1.0, baseSim + 0.18);
      if (oGlaze !== dGlaze && diff > 0.22) return Math.max(-0.10, baseSim - 0.16);
    }
    return baseSim;
  }

  function computeContextSim(o, d) {
    if (!dishContext || ctxDim < 12) return 0.0;
    const oOff = o * ctxDim;
    const dOff = d * ctxDim;

    const o0 = dishContext[oOff],       d0 = dishContext[dOff];       // national_iconic
    const o1 = dishContext[oOff + 1],   d1 = dishContext[dOff + 1];   // festive_holiday
    const o2 = dishContext[oOff + 2],   d2 = dishContext[dOff + 2];   // street_hawker
    const o3 = dishContext[oOff + 3],   d3 = dishContext[dOff + 3];   // everyday_home
    const o4 = dishContext[oOff + 4],   d4 = dishContext[dOff + 4];   // breakfast_brunch
    const o5 = dishContext[oOff + 5],   d5 = dishContext[dOff + 5];   // dessert_treat
    const o6 = dishContext[oOff + 6],   d6 = dishContext[dOff + 6];   // warming_comfort
    const o7 = dishContext[oOff + 7],   d7 = dishContext[dOff + 7];   // cooling_refreshing
    const o8 = dishContext[oOff + 8],   d8 = dishContext[dOff + 8];   // harvest_seasonal
    const o9 = dishContext[oOff + 9],   d9 = dishContext[dOff + 9];   // served_chilled
    const o10 = dishContext[oOff + 10], d10 = dishContext[dOff + 10]; // communal_feast
    const o11 = dishContext[oOff + 11], d11 = dishContext[dOff + 11]; // heritage_classic

    // Weighted cosine similarity across core 12 + extended 8 historical/ritual dims (zero-GC unrolled)
    let dot =
      1.10 * o0 * d0 + 1.55 * o1 * d1 + 1.35 * o2 * d2 + 0.70 * o3 * d3 +
      1.50 * o4 * d4 + 0.80 * o5 * d5 + 1.50 * o6 * d6 + 1.60 * o7 * d7 +
      1.00 * o8 * d8 + 1.60 * o9 * d9 + 1.25 * o10 * d10 + 0.80 * o11 * d11;
    let nO =
      1.10 * o0 * o0 + 1.55 * o1 * o1 + 1.35 * o2 * o2 + 0.70 * o3 * o3 +
      1.50 * o4 * o4 + 0.80 * o5 * o5 + 1.50 * o6 * o6 + 1.60 * o7 * o7 +
      1.00 * o8 * o8 + 1.60 * o9 * o9 + 1.25 * o10 * o10 + 0.80 * o11 * o11;
    let nD =
      1.10 * d0 * d0 + 1.55 * d1 * d1 + 1.35 * d2 * d2 + 0.70 * d3 * d3 +
      1.50 * d4 * d4 + 0.80 * d5 * d5 + 1.50 * d6 * d6 + 1.60 * d7 * d7 +
      1.00 * d8 * d8 + 1.60 * d9 * d9 + 1.25 * d10 * d10 + 0.80 * d11 * d11;

    let extBonus = 0.0;
    if (ctxDim >= 20) {
      const o12 = dishContext[oOff + 12], d12 = dishContext[dOff + 12]; // restorative_stamina
      const o13 = dishContext[oOff + 13], d13 = dishContext[dOff + 13]; // handheld_portable
      const o14 = dishContext[oOff + 14], d14 = dishContext[dOff + 14]; // royal_court_banquet
      const o15 = dishContext[oOff + 15], d15 = dishContext[dOff + 15]; // humble_peasant_soul
      const o16 = dishContext[oOff + 16], d16 = dishContext[dOff + 16]; // diaspora_trade_lineage
      const o17 = dishContext[oOff + 17], d17 = dishContext[dOff + 17]; // condiment_dip_ritual
      const o18 = dishContext[oOff + 18], d18 = dishContext[dOff + 18]; // fermented_umami_aged
      const o19 = dishContext[oOff + 19], d19 = dishContext[dOff + 19]; // textural_contrast

      dot +=
        1.45 * o12 * d12 + 1.45 * o13 * d13 + 1.50 * o14 * d14 + 1.35 * o15 * d15 +
        1.10 * o16 * d16 + 1.55 * o17 * d17 + 1.40 * o18 * d18 + 1.35 * o19 * d19;
      nO +=
        1.45 * o12 * o12 + 1.45 * o13 * o13 + 1.50 * o14 * o14 + 1.35 * o15 * o15 +
        1.10 * o16 * o16 + 1.55 * o17 * o17 + 1.40 * o18 * o18 + 1.35 * o19 * o19;
      nD +=
        1.45 * d12 * d12 + 1.45 * d13 * d13 + 1.50 * d14 * d14 + 1.35 * d15 * d15 +
        1.10 * d16 * d16 + 1.55 * d17 * d17 + 1.40 * d18 * d18 + 1.35 * d19 * d19;

      // Historical / ritual role alignment & register coherence
      if (o12 >= 0.58 && d12 >= 0.52) extBonus += 0.16 * o12 * d12;
      if (o13 >= 0.58 && d13 >= 0.52) extBonus += 0.16 * o13 * d13;
      if (o17 >= 0.58 && d17 >= 0.52) extBonus += 0.22 * o17 * d17;
      if (o18 >= 0.58 && d18 >= 0.52) extBonus += 0.15 * o18 * d18;
      if (o19 >= 0.58 && d19 >= 0.52) extBonus += 0.14 * o19 * d19;
      if (o14 >= 0.58) {
        if (d14 >= 0.52) extBonus += 0.20 * o14 * d14;
        else if (d15 >= 0.65 && d14 < 0.30) extBonus -= 0.12 * o14 * d15;
      }
      if (o15 >= 0.58) {
        if (d15 >= 0.52) extBonus += 0.16 * o15 * d15;
        else if (d14 >= 0.65 && d15 < 0.30) extBonus -= 0.10 * o15 * d14;
      }
    }

    let sim = (nO > 1e-6 && nD > 1e-6) ? (dot / Math.sqrt(nO * nD)) : 0.0;
    sim += extBonus;

    // Thermal / Seasonal Alignment & Clash Guard (bridges Temperate Summer <-> Tropical Refreshing,
    // Temperate Winter Comfort <-> Tropical Rainy-Day Comfort; penalizes hot stew vs cold salad or gelato vs winter pudding)
    const oCool = o7 > o9 ? o7 : o9;
    const dCool = d7 > d9 ? d7 : d9;
    if (oCool >= 0.55 && dCool >= 0.55) sim += 0.24 * oCool * dCool;
    if (o6 >= 0.55 && d6 >= 0.55) sim += 0.18 * o6 * d6;
    if (o8 >= 0.55 && d8 >= 0.55) sim += 0.10 * o8 * d8;
    if (oCool >= 0.58 && d6 >= 0.55 && dCool < 0.35) {
      sim -= 0.44 * oCool * d6;
    } else if (o6 >= 0.58 && dCool >= 0.55 && oCool < 0.35 && d6 < 0.35) {
      sim -= 0.44 * o6 * dCool;
    }

    // Core Occasion / Role Alignment (Festive/Holiday, Street/Hawker, Breakfast/Brunch, Communal Feast)
    if (o1 >= 0.55) {
      sim += d1 >= 0.50 ? 0.28 * o1 * d1 : -0.10 * o1;
    }
    if (o2 >= 0.55 && d2 >= 0.50) sim += 0.18 * o2 * d2;
    if (o4 >= 0.55) {
      sim += d4 >= 0.50 ? 0.28 * o4 * d4 : -0.10 * o4;
    }
    if (o10 >= 0.55 && d10 >= 0.50) sim += 0.14 * o10 * d10;

    // National Dish & Heritage Authority (mild canonical quality lift + icon-to-icon alignment)
    sim += 0.30 * d0 + 0.14 * d11;
    if (o0 >= 0.65 && d0 >= 0.65) sim += 0.22 * o0 * d0;

    return sim < -0.95 ? -0.95 : (sim > 1.55 ? 1.55 : sim);
  }

  function computeGlobePreScore(originId, did, dot, flavSim, fmtRow, baseRow, archRow, courseRow, origCond) {
    const archAff = ARCH_AFF_LUT[archRow + dishArch[did]];
    const fAff = FORMAT_AFF_LUT[fmtRow | dishFmt[did]];
    const oCat = dishCategory[originId];
    const dCat = dishCategory[did];
    const catAff = CATEGORY_AFF_LUT[oCat * 15 + dCat];

    const oC = dishCarrierMask[originId];
    const dC = dishCarrierMask[did];
    const sharedC = oC & dC;
    let carrierSim = 0.0;
    if (sharedC) {
      const minBits = Math.min(popcount32(oC), popcount32(dC));
      carrierSim = minBits > 0 ? Math.min(1.0, popcount32(sharedC) / minBits) : 1.0;
    }
    const formSim = 0.42 * Math.max(archAff, carrierSim * 0.92) + 0.30 * fAff + 0.28 * carrierSim;
    const cookSim = computeCookSim(originId, did);
    const protSim = computeProteinSim(originId, did);
    const vegSim = computeVegSim(originId, did);
    const spiceSim = computeSpiceSim(originId, did);
    const sweetSim = computeSweetnessSim(originId, did);
    const ctxSim = dishContext ? computeContextSim(originId, did) : 0.0;
    const sameLineage = Boolean(dishLineage && dishLineage[originId] !== 255 && dishLineage[originId] === dishLineage[did]);
    const titleAdj = dishTitleAdj[did];

    const isSweetPair = dishIsSweet[originId] === 1 && dishIsSweet[did] === 1;
    if (isSweetPair) {
      // Dedicated Dessert-to-Dessert similarity (10 dessert forms + 64-bit concrete Hero-Ingredient Locking!)
      const oDF = dishDessertMask[originId] & DESSERT_FORM_MASK;
      const dDF = dishDessertMask[did] & DESSERT_FORM_MASK;
      const shDF = oDF & dDF;
      let desFormSim = 0.0;
      if (shDF) {
        desFormSim = (2.0 * popcount32(shDF)) / Math.max(1, popcount32(oDF) + popcount32(dDF));
        if ((shDF & (1 << 14)) !== 0) desFormSim = Math.max(desFormSim, 0.96);
      } else if ((oDF & (1 << 14)) !== 0 && (dDF & (1 << 4)) !== 0) {
        // Sweet rice/grain pudding gracefully falls back to creamy custard/pudding when target country has no rice pudding
        desFormSim = 0.62;
      } else if (dDF === 0) {
        desFormSim = 0.0;
      } else {
        desFormSim = archAff * 0.35;
      }

      // Concrete 64-bit hero overlap replaces coarse 19-fruit lumping so apple NEVER equals date/lemon/berry!
      const oAllLo = dishHeroLo[originId];
      const dAllLo = dishHeroLo[did];
      const oAllHi = dishHeroHi[originId] & HERO_SWEET_HEAD_HI;
      const dAllHi = dishHeroHi[did] & HERO_SWEET_HEAD_HI;
      const shHeroCnt = popcount32(oAllLo & dAllLo) + popcount32(oAllHi & dAllHi);
      const oHeroCnt = popcount32(oAllLo) + popcount32(oAllHi);
      const dHeroCnt = popcount32(dAllLo) + popcount32(dAllHi);
      const heroFlavSim = (oHeroCnt && dHeroCnt)
        ? (shHeroCnt ? (2.0 * shHeroCnt) / (oHeroCnt + dHeroCnt) : 0.0)
        : 0.24;

      const oDFl = dishDessertMask[originId] & DESSERT_FLAV_MASK;
      const dDFl = dishDessertMask[did] & DESSERT_FLAV_MASK;
      const shDFl = oDFl & dDFl;
      const coarseDesFlavSim = (oDFl && dDFl)
        ? (shDFl ? (2.0 * popcount32(shDFl)) / Math.max(1, popcount32(oDFl) + popcount32(dDFl)) : 0.0)
        : 0.28;
      const desFlavSim = 0.74 * heroFlavSim + 0.26 * coarseDesFlavSim;

      // Determine origin's concrete headline hero (primary star fruit/choc/coffee/nut/cheese/rice > sweet aromatics)
      const oTLo = dishTitleHeroLo[originId];
      const oTHi = dishTitleHeroHi[originId];
      let oHLo = 0;
      let oHHi = 0;
      if (oTLo !== 0) {
        oHLo = oTLo;
      } else if ((oTHi & HERO_SWEET_HEAD_HI) !== 0) {
        oHHi = oTHi & HERO_SWEET_HEAD_HI;
      } else if ((oTHi & (1 << 6)) !== 0) {
        oHHi = (1 << 6); // solo vanilla headline (e.g. Vanilla Custard)
      }
      const hasOrigHeadHero = oHLo !== 0 || oHHi !== 0;

      const sameDesForm = shDF !== 0;
      const ricePudLock = ((shDF & (1 << 14)) !== 0) ? 0.12 : 0.0;
      const sameDesFlav = shHeroCnt > 0 || shDFl !== 0;
      const sameDesCook = cookSim >= 0.62;
      let desAnchor = 0.0;
      if (sameDesForm && sameDesFlav) desAnchor = 0.32;
      else if (sameDesForm && sameDesCook) desAnchor = 0.24;
      else if (sameDesForm) desAnchor = 0.16;
      else if (desFormSim >= 0.55) desAnchor = 0.10;
      else desAnchor = -0.30; // Hard cross-form penalty when no exact headline hero bridges the form
      if (dDF === 0 && oDF !== 0) desAnchor -= 0.14;

      // Concrete Hero-Ingredient Priority Lock:
      // Tier 1: same-form + title hero >> Tier 2: same-form + clean ing hero >> Tier 3: off-form + title hero
      // >> Tier 4: off-form + clean ing hero >> Tier 5: graceful same-family fallback (0-hero countries) >> conflicting hero
      let heroLock = 0.0;
      let desLinBonus = sameLineage ? 0.24 : 0.0;
      if (hasOrigHeadHero) {
        const dTLo = dishTitleHeroLo[did];
        const dTHi = dishTitleHeroHi[did];
        const oHeadCnt = popcount32(oHLo) + popcount32(oHHi);
        const tHitCnt = popcount32(oHLo & dTLo) + popcount32(oHHi & dTHi);
        const iHitCnt = popcount32(oHLo & dAllLo) + popcount32(oHHi & dishHeroHi[did]);
        if (tHitCnt > 0) {
          const tFrac = tHitCnt / oHeadCnt;
          const iFrac = iHitCnt / oHeadCnt;
          heroLock = 0.64 * tFrac + 0.10 * Math.max(0.0, iFrac - tFrac);
          if (sameDesForm) {
            desAnchor = 0.34;
          } else if (desFormSim < 0.55) {
            // Off-form dessert with EXACT headline hero (e.g. Devon Apple Cake, Ligurian Lemon Cake, Spiced Apple Damper, Apple Baklava)
            // cleanly beats non-matching pies/tarts while always yielding to same-form exact-hero pies/tarts!
            desAnchor = 0.16 * tFrac;
          }
        } else if (iHitCnt > 0) {
          const iFrac = iHitCnt / oHeadCnt;
          // Check whether candidate's TITLE explicitly names a DIFFERENT unrelated star hero (e.g. "Pear Tarte Tatin" or
          // "German Apfel Kuchen" with 1 tsp lemon juice should NOT beat "Tarte Tatin" or "Ligurian Lemon Cake"!).
          // Chocolate + coffee (HERO_DARK_LO) are natural culinary partners and do NOT conflict.
          const sameDarkPair = (oHLo & HERO_DARK_LO) !== 0 && (dTLo & HERO_DARK_LO) !== 0;
          const candHasOtherTitleStar = oHLo !== 0 && dTLo !== 0 && (dTLo & oHLo) === 0 && !sameDarkPair;
          if (candHasOtherTitleStar) {
            heroLock = 0.04 * iFrac;
            desLinBonus *= 0.35;
            if (sameDesForm && desAnchor > 0.20) desAnchor = 0.14;
          } else {
            heroLock = 0.52 * iFrac;
            if (sameDesForm) {
              desAnchor = 0.28;
            } else if (desFormSim < 0.55) {
              desAnchor = 0.12 * iFrac;
            }
          }
        } else {
          // Candidate has ZERO match on origin's headline hero -> dampen shared lineage so broad family never beats exact hero!
          desLinBonus *= 0.30;
          const oFamLo = oHLo ? heroFamilyMaskLo(oHLo) : 0;
          if (oFamLo && ((dAllLo & oFamLo) !== 0)) {
            heroLock = -0.18; // Same concrete hero family (e.g. pear/peach/apricot/plum for apple; choc for coffee)
          } else if ((oHLo & HERO_FRUIT_ALL_LO) !== 0 && (dAllLo & HERO_FRUIT_ALL_LO) !== 0) {
            heroLock = -0.26; // Other fruit family
          } else if (dTLo === 0 && (dAllLo & (HERO_DARK_LO | (1 << 30))) === 0) {
            heroLock = -0.30; // Neutral/plain/spiced classic without conflicting dark/cheese/fruit hero
          } else {
            heroLock = -0.38; // Conflicting concrete hero (e.g. Date/Ricotta/Matcha/Chocolate for Apple Pie)
          }
          // Never award full "same flavor" bonus when headline hero missed
          if (sameDesForm && desAnchor > 0.20) desAnchor = 0.16;
        }
      } else {
        if (shHeroCnt > 0) {
          // Non-headline sweet (e.g. Churros con Chocolate, Baklava): gentle tie-break for shared concrete heroes
          heroLock = 0.08 * heroFlavSim;
        }
        // When two non-headline desserts share an exact V10 Equivalence Lineage (e.g. Panettone -> Cozonac / Black Cake / Stollen,
        // Cendol -> Halo-Halo / Gelato), bridge cross-form penalty cleanly so holiday cakes beat generic breakfast pancakes!
        if (sameLineage && desAnchor < 0.22) {
          desAnchor = 0.22;
        }
      }

      // Brightness clash penalty (stops bright tart Strawberry Parfait 0.89 from matching dark coffee Tiramisu 0.05!)
      const desBrightDiff = Math.abs(flavors[originId * 6 + 2] - flavors[did * 6 + 2]);
      if (desBrightDiff >= 0.55) desAnchor -= 0.18;

      // Frozen & chilled dessert lock: keep Gelato/Ice Cream/Sorbet/Kulfi/Bingsu on frozen treats instead of letting background ricotta drag it to Cheesecake!
      let frozenLock = 0.0;
      if ((oDF & (1 << 5)) !== 0) {
        frozenLock = ((dDF & (1 << 5)) !== 0) ? 0.34 : (sameLineage ? 0.0 : -0.18);
      }

      // Fruit pie/tart vs dairy-only pie check (ensures Milopita Bougatsa beats Cream Pie & fruit tarts beat cheese tarts!)
      const oHasFruit = (oAllLo & HERO_FRUIT_ALL_LO) !== 0;
      const dHasFruit = (dAllLo & HERO_FRUIT_ALL_LO) !== 0;
      if ((oDF & (1 << 1)) !== 0 && oHasFruit && (dDF & (1 << 1)) !== 0 && !dHasFruit) {
        desAnchor -= 0.12;
      }

      const wSoulSweet = hasV10ML ? 0.28 : 0.11;
      return (
        0.34 * desFormSim +
        0.20 * desFlavSim +
        0.06 * cookSim +
        0.10 * sweetSim +
        0.11 * flavSim +
        wSoulSweet * dot +
        0.20 * ctxSim +
        desLinBonus +
        desAnchor +
        heroLock +
        frozenLock +
        ricePudLock +
        0.04 * archAff +
        0.04 * dishRegSpec[did] +
        titleAdj
      );
    }

    // If a dessert ever has to fall back to a non-sweet dish (rare tiny leaf with 0 desserts), prefer sweetest meatless bread/fruit
    if (dishIsSweet[originId] === 1 && dishIsSweet[did] === 0) {
      const dMeat = (dishProteinMask[did] & ANIMAL_PROTEIN_MASK) !== 0;
      const dSweetVal = flavors[did * 6 + 5];
      return -0.50 + 0.35 * dSweetVal + (dMeat ? -0.35 : 0.22) + 0.12 * flavSim + 0.12 * dot + 0.08 * cookSim + titleAdj;
    }

    const oP = dishProteinMask[originId];
    const dP = dishProteinMask[did];
    const oMeatless = (oP & ANIMAL_PROTEIN_MASK) === 0;
    const dMeat = (dP & ANIMAL_PROTEIN_MASK) !== 0;
    const oHeadAnim = dishTitleProteinMask[originId] & ANIMAL_PROTEIN_MASK;
    const oTM = dishTitleMeatMask[originId];
    const dTM = dishTitleMeatMask[did];
    const oM = dishMeatMask[originId];
    const dM = dishMeatMask[did];
    const sameCat = oCat === dCat;
    const sameArch = dishArch[originId] === dishArch[did];
    const sameForm = sameCat || formSim >= 0.54 || sharedC !== 0 || sameArch;
    const sameCook = cookSim >= 0.62;
    const exactMeatTitleHit = (oTM & dTM) !== 0;
    const exactMeatIngHit = oTM !== 0 && (oTM & dM) !== 0;
    const sameProtein = oTM !== 0 ? (exactMeatTitleHit || (exactMeatIngHit && dTM === 0)) : (protSim >= 0.72);
    const exactProtBonus = (!oMeatless && protSim >= 0.90) ? 0.055 : 0.0;

    // Tiered 26-Bit Concrete Meat & Seafood Lock (locks Duck->Duck, Lamb->Lamb, Goat->Goat, Veal->Veal, Beef->Beef, Pork->Pork,
    // Chicken->Chicken, Turkey->Turkey, Rabbit->Rabbit, Venison->Venison, Salmon->Salmon, Tuna->Tuna, Cod->Cod, Shrimp->Shrimp,
    // Crab->Crab, Lobster->Lobster, Clam->Clam, Mussel->Mussel, Squid->Squid, Octopus->Octopus; graceful sub-family fallback for 0-match countries!)
    let meatLock = 0.0;
    let savLinBonus = sameLineage ? 0.22 : 0.0;
    const cleanExactMeatHit = exactMeatTitleHit || (exactMeatIngHit && dTM === 0);
    if (oTM !== 0) {
      if (exactMeatTitleHit) {
        meatLock = 0.78;
      } else if (exactMeatIngHit) {
        meatLock = (dTM === 0) ? 0.58 : 0.06;
        if (dTM !== 0) savLinBonus *= 0.35;
      } else {
        // Wrong concrete meat/seafood -> dampen broad lineage bonus so Chicken never beats Duck or Shrimp beats Crab!
        savLinBonus *= 0.30;
        const subFam = meatSubFamilyMask(oTM);
        if (subFam && (dM & subFam) !== 0) {
          meatLock = -0.20; // Close biological/culinary sibling (Veal->Beef, Goat->Lamb, Duck->Chicken, Clam->Mussel, Lobster->Crab, Octopus->Squid)
        } else if (((oTM & MEAT_LAND_BITS) !== 0 && (dM & MEAT_LAND_BITS) !== 0) || ((oTM & MEAT_SEA_BITS) !== 0 && (dM & MEAT_SEA_BITS) !== 0)) {
          meatLock = -0.32;
        } else {
          meatLock = -0.46; // Cross-kingdom (sea vs land) or vegetarian target when origin headlines a specific meat/seafood
        }
      }
    } else if (oM !== 0 && (oM & dM) !== 0) {
      // Unspecified-title savory dish (e.g. Pad Thai, Laksa, Tonkotsu Ramen): gentle concrete meat/seafood tie-break
      meatLock = 0.12;
    }

    // Concrete Savory Hero-Produce Lock (e.g. Eggplant in Baingan Bharta, Mushroom in Mushroom Risotto, Potato in Potato Rosti, Spinach in Palak Paneer)
    let savHeroGate = 0.0;
    let savHeroHit = false;
    const oSavHeadHi = (dishTitleHeroHi[originId] & HERO_SAVORY_PROD_HI) >>> 0;
    if (oSavHeadHi !== 0) {
      const oSavCnt = popcount32(oSavHeadHi);
      const tHit = popcount32(oSavHeadHi & dishTitleHeroHi[did]);
      const iHit = popcount32(oSavHeadHi & dishHeroHi[did]);
      if (tHit > 0) {
        savHeroGate = (oMeatless ? 0.28 : 0.21) * (tHit / oSavCnt);
        savHeroHit = true;
      } else if (iHit > 0) {
        savHeroGate = (oMeatless ? 0.19 : 0.14) * (iHit / oSavCnt);
        savHeroHit = true;
      } else {
        savHeroGate = oMeatless ? -0.14 : -0.07;
      }
    }

    const sameStarVeg = vegSim >= 0.72 || savHeroHit;
    const sameSpice = spiceSim >= 0.65;

    // Adaptive weights: veggie/plant dishes lean more on produce + spices; meat/fish dishes balance protein + method + spices
    const wProt = oMeatless ? 0.08 : 0.16;
    const wVeg  = oMeatless ? 0.16 : 0.08;

    // Direct Dietary & Cross-Kingdom Guard (keeps meat/seafood out of vegetarian classics without breaking category lock!)
    let dietGate = 0.0;
    if (oMeatless && dMeat) {
      dietGate = (oP & MEATLESS_PROT_MASK) ? -0.18 : -0.21;
    } else if (!oMeatless && protSim < 0 && oCat !== 6) {
      // Seafood origin matching land meat/vegan, or headline-meat origin matching seafood/vegan
      dietGate = (oHeadAnim || (oP & SEAFOOD_MASK)) ? -0.18 : -0.08;
    }

    // Direct Sweetness Clash Guard (stops bone-dry savory classics from matching sugary glazed dishes!)
    let sweetGate = 0.0;
    const swDiff = Math.abs(flavors[originId * 6 + 5] - flavors[did * 6 + 5]);
    if (swDiff > 0.45) sweetGate = -0.16;

    // Full-Taxonomy Sub-Format Alignment (noodle styles, savory pies, stuffed veg, meatballs/kofta, fondue/gratins, wok stir-fries, BBQ/skewers, sushi, breads!)
    let subFmtGate = 0.0;
    const oSub = dishSubFmt[originId];
    const dSub = dishSubFmt[did];
    if (oSub !== 0 && dSub !== 0) {
      if (oSub === dSub && (oSub === 23 || oSub === 22)) {
        // Cross-category shared sub-formats: Meatballs/Kofta (23) and Baked Gratins/Fondue (22) match cleanly across stews & roasts!
        subFmtGate = oSub === 23 ? 0.28 : 0.22;
      } else if (sameCat) {
        subFmtGate = oSub === dSub ? 0.15 : -0.10;
      }
    }

    // Serving-temperature & preparation modality alignment (chilled/cold savory + poached/steamed delicate!)
    // Ensures chilled poached classics like Hainanese Chicken Rice find true poached/chilled equivalents
    // (Khao Man Gai, Bai Qie Ji, Com Ga Hoi An, Samgyetang, Poule au Pot, Coronation Chicken, Cerkes Tavugu)
    // instead of defaulting to deep-fried or heavy roasted "<Country> Chicken"!
    let prepGate = 0.0;
    const oPrep = dishPrepMask[originId];
    const dPrep = dishPrepMask[did];
    const oDelicate = (oPrep & (PREP_CHILLED | PREP_POACHED)) !== 0 && (oPrep & PREP_HEAVY_FRY_CHAR) === 0;
    const sharedChilled = ((oPrep & dPrep) & PREP_CHILLED) !== 0;
    const sharedPoached = ((oPrep & dPrep) & PREP_POACHED) !== 0;
    if (oDelicate) {
      if (sharedChilled && sharedPoached) prepGate = 0.38;
      else if (sharedChilled) prepGate = 0.26;
      else if (sharedPoached) prepGate = 0.18;
      else if ((dPrep & PREP_HEAVY_FRY_CHAR) !== 0) prepGate = -0.18;
      else if (dishCraft[did] === 5 && dishFmt[did] !== 3) prepGate = -0.10;
    } else if (sharedChilled) {
      prepGate = 0.14;
    }

    // Crisp Category Lock: exact category gets strong priority, tight siblings (e.g. noodle_soup <-> soup_broth) get generous bridge
    // When both dishes share the exact headline meat/seafood (e.g. Duck, Octopus, Lobster, Rabbit, Venison), soften the off-category cliff
    // so countries that only have that meat in another format still pick the right meat while same-category + same-meat always wins first!
    // Also bridge poached/chilled poultry equivalents (e.g. Hainanese Chicken Rice -> Bai Qie Ji, Samgyetang, Poule au Pot, Coronation Chicken).
    let catGate = 0.0;
    if (sameCat) catGate = 0.26;
    else if (cleanExactMeatHit && sharedChilled && sharedPoached) catGate = 0.26;
    else if (cleanExactMeatHit && (sharedChilled || sharedPoached)) catGate = 0.20;
    else if (catAff >= 0.65) catGate = 0.16;
    else if (catAff >= 0.50) catGate = 0.06;
    else if (catAff < 0.28) catGate = cleanExactMeatHit ? -0.06 : -0.26;

    // Multi-Pillar Culinary Alignment Bonus (form + cook method + protein + star veggies + spice profile)
    let pillars = 0;
    if (sameForm || (cleanExactMeatHit && (sharedChilled || sharedPoached))) pillars++;
    if (sameCook || sharedPoached || sharedChilled) pillars++;
    if (sameProtein) pillars++;
    if (sameStarVeg) pillars++;
    if (sameSpice) pillars++;

    let anchor = 0.0;
    if (pillars >= 4) anchor = 0.24;
    else if (pillars === 3) anchor = 0.16;
    else if (pillars === 2) anchor = 0.07;
    else if (pillars === 0) anchor = -0.34;

    const cPen = COURSE_PEN_LUT[courseRow | dishCourse[did]];
    const condPen = (!origCond && dishIsCondiment[did]) ? -0.24 : 0.0;

    const wSoulSav = hasV10ML ? 0.28 : 0.10;
    return (
      0.22 * catAff +
      0.14 * formSim +
      0.14 * cookSim +
      wProt * protSim +
      wVeg * vegSim +
      0.13 * spiceSim +
      0.07 * sweetSim +
      0.09 * flavSim +
      wSoulSav * dot +
      0.20 * ctxSim +
      savLinBonus +
      catGate +
      prepGate +
      subFmtGate +
      dietGate +
      sweetGate +
      meatLock +
      savHeroGate +
      anchor +
      exactProtBonus +
      0.04 * dishRegSpec[did] +
      titleAdj +
      cPen +
      condPen
    );
  }

  function buildRelation(originId, targetId, decState = null, preScore = null, useDecoder = true) {
    const kIdx = dishKit[targetId];
    const dState = decState || (useDecoder ? getDecoderState(originId, kIdx) : null);

    let score = preScore;
    if (score === null) {
      if (originId === targetId) {
        score = 1.0;
      } else {
        const cachedOrigin = originCache.get(originId);
        const dot = cachedOrigin ? cachedOrigin.soulDots[targetId] : soulDot(originId, targetId);
        const decOv = dState ? computeDecOverlap(dState, targetId) : 0.45;
        const oF = originId * 6;
        const dF = targetId * 6;
        const fDiff =
          Math.abs(flavors[oF] - flavors[dF]) +
          Math.abs(flavors[oF + 1] - flavors[dF + 1]) +
          Math.abs(flavors[oF + 2] - flavors[dF + 2]) +
          Math.abs(flavors[oF + 3] - flavors[dF + 3]) +
          Math.abs(flavors[oF + 4] - flavors[dF + 4]) +
          Math.abs(flavors[oF + 5] - flavors[dF + 5]);
        const flavSim = 1.0 - fDiff * 0.16666667;
        score = computeGlobePreScore(
          originId,
          targetId,
          dot,
          flavSim,
          dishFmt[originId] << 4,
          dishBase[originId] << 3,
          dishArch[originId] * nArch,
          dishCourse[originId] << 2,
          dishIsCondiment[originId]
        ) + 0.08 * decOv;
      }
    }

    const protSim = computeProteinSim(originId, targetId);
    const isSweetPair = dishIsSweet[originId] === 1 && dishIsSweet[targetId] === 1;
    const sameConcreteProt = isSweetPair
      ? (((dishHeroLo[originId] & dishHeroLo[targetId]) !== 0) ||
         ((dishHeroHi[originId] & dishHeroHi[targetId] & HERO_SWEET_HEAD_HI) !== 0) ||
         ((dishDessertMask[originId] & dishDessertMask[targetId] & DESSERT_FLAV_MASK) !== 0))
      : protSim >= 0.60;
    const sameConcreteForm = isSweetPair
      ? ((dishDessertMask[originId] & dishDessertMask[targetId] & DESSERT_FORM_MASK) !== 0 || dishArch[originId] === dishArch[targetId])
      : (dishFmt[originId] === dishFmt[targetId] ||
         dishArch[originId] === dishArch[targetId] ||
         (dishCarrierMask[originId] & dishCarrierMask[targetId]) !== 0);

    const oF = originId * 6;
    const dF = targetId * 6;
    const fDiffRel =
      Math.abs(flavors[oF] - flavors[dF]) +
      Math.abs(flavors[oF + 1] - flavors[dF + 1]) +
      Math.abs(flavors[oF + 2] - flavors[dF + 2]) +
      Math.abs(flavors[oF + 3] - flavors[dF + 3]) +
      Math.abs(flavors[oF + 4] - flavors[dF + 4]) +
      Math.abs(flavors[oF + 5] - flavors[dF + 5]);
    const flavSimRel = 1.0 - fDiffRel * 0.16666667;
    const cookSimRel = computeCookSim(originId, targetId);
    const sharedPrepRel = dishPrepMask[originId] & dishPrepMask[targetId];
    const spiceClashRel = !isSweetPair && (
      Math.abs(dishSpiceLvl[originId] - dishSpiceLvl[targetId]) >= 2 &&
      Math.abs(flavors[oF + 1] - flavors[dF + 1]) >= 0.38
    );

    const { kinshipTier, kinshipLabel } = kinshipFromSignals({
      samePolarity: dishIsSweet[originId] === dishIsSweet[targetId],
      sameCat: dishCategory[originId] === dishCategory[targetId],
      sameFmt: sameConcreteForm,
      sameBase: sameConcreteProt,
      sameArch: dishArch[originId] === dishArch[targetId],
      sameCook: cookSimRel >= 0.56 || (sharedPrepRel & (PREP_CHILLED | PREP_POACHED)) !== 0,
      flavorClose: flavSimRel >= 0.72,
      spiceClash: spiceClashRel,
      sharedPrep: sharedPrepRel,
    });
    const whatStays = buildWhatTravels(originId, targetId).slice(0, 3);
    const swap = buildCustomsSwap(originId, targetId, dState);
    return {
      kinshipLabel,
      kinshipTier,
      whatStays,
      leaving: swap.leaving,
      arriving: swap.arriving,
      kept: swap.kept,
    };
  }

  // --- Fast Diversity Selection (only runs on <= 32 top candidates) ---

  function isNearDuplicateTitle(nameLowA, wordsA, nameLowB, wordsB) {
    if (nameLowA === nameLowB || nameLowA.includes(nameLowB) || nameLowB.includes(nameLowA)) return true;
    const minSz = Math.min(wordsA.size, wordsB.size);
    if (minSz === 0) return false;
    let ov = 0;
    for (const w of wordsA) if (wordsB.has(w)) ov++;
    return (ov / minSz) >= 0.75;
  }

  function exactIngJaccard(idA, idB) {
    // Quick 64-bit bitmask lower bound reject
    const loA = dishIngBitLo[idA], hiA = dishIngBitHi[idA];
    const loB = dishIngBitLo[idB], hiB = dishIngBitHi[idB];
    const interBits = popcount32(loA & loB) + popcount32(hiA & hiB);
    const lenA = ingOff[idA + 1] - ingOff[idA];
    const lenB = ingOff[idB + 1] - ingOff[idB];
    if (lenA === 0 || lenB === 0) return 0;
    if (interBits / Math.max(lenA, lenB) < 0.60) return 0;
    const st = stampDishIngs(idA);
    let shared = 0;
    const sB = ingOff[idB];
    const eB = ingOff[idB + 1];
    for (let p = sB; p < eB; p++) if (ingStamp[ingData[p]] === st) shared++;
    return shared / (lenA + lenB - shared);
  }

  function selectDiverseTop(cands, kCount) {
    if (kCount === 1 && cands.length > 0) return [cands[0]];
    const picked = [];
    const pickedLow = [];
    const pickedWords = [];
    for (let i = 0; i < cands.length && picked.length < kCount; i++) {
      const cand = cands[i];
      const nLow = dishNameLow[cand.did];
      const words = titleWordsSet(nLow);
      let dup = false;
      for (let p = 0; p < picked.length; p++) {
        if (isNearDuplicateTitle(nLow, words, pickedLow[p], pickedWords[p])) { dup = true; break; }
        if (exactIngJaccard(cand.did, picked[p].did) >= 0.72) { dup = true; break; }
      }
      if (!dup) {
        picked.push(cand);
        pickedLow.push(nLow);
        pickedWords.push(words);
      }
    }
    if (picked.length < kCount) {
      for (let i = 0; i < cands.length && picked.length < kCount; i++) {
        const did = cands[i].did;
        let seen = false;
        for (let p = 0; p < picked.length; p++) if (picked[p].did === did) { seen = true; break; }
        if (!seen) picked.push(cands[i]);
      }
    }
    return picked;
  }

  // --- Warm Origin Cache (contiguous L1-cached Palate Pool + fast soulDots!) ---

  function getOriginCache(originId) {
    let entry = originCache.get(originId);
    if (entry) return entry;

    const zOff0 = originId * dSoul;
    const origFmt = dishFmt[originId];
    const origBase = dishBase[originId];
    const origArch = dishArch[originId];
    const origSweet = dishIsSweet[originId];
    const origCond = dishIsCondiment[originId];
    const origCourse = dishCourse[originId];
    const fmtRow = origFmt << 4;
    const baseRow = origBase << 3;
    const archRow = origArch * nArch;
    const courseRow = origCourse << 2;
    const lim8 = dSoul & ~7;

    // 1. Vectorized 8x-unrolled z_soul dot product across catalog (~0.8 ms for 23k dishes!)
    const soulDots = new Float32Array(nDishes);
    const z0 = zSoul[zOff0], z1 = zSoul[zOff0 + 1], z2 = zSoul[zOff0 + 2], z3 = zSoul[zOff0 + 3];
    const z4 = zSoul[zOff0 + 4], z5 = zSoul[zOff0 + 5], z6 = zSoul[zOff0 + 6], z7 = zSoul[zOff0 + 7];
    for (let i = 0; i < nDishes; i++) {
      const off = i * dSoul;
      let dot =
        z0 * zSoul[off] + z1 * zSoul[off + 1] + z2 * zSoul[off + 2] + z3 * zSoul[off + 3] +
        z4 * zSoul[off + 4] + z5 * zSoul[off + 5] + z6 * zSoul[off + 6] + z7 * zSoul[off + 7];
      for (let j = 8; j < lim8; j += 8) {
        dot +=
          zSoul[zOff0 + j] * zSoul[off + j] +
          zSoul[zOff0 + j + 1] * zSoul[off + j + 1] +
          zSoul[zOff0 + j + 2] * zSoul[off + j + 2] +
          zSoul[zOff0 + j + 3] * zSoul[off + j + 3] +
          zSoul[zOff0 + j + 4] * zSoul[off + j + 4] +
          zSoul[zOff0 + j + 5] * zSoul[off + j + 5] +
          zSoul[zOff0 + j + 6] * zSoul[off + j + 6] +
          zSoul[zOff0 + j + 7] * zSoul[off + j + 7];
      }
      for (let j = lim8; j < dSoul; j++) dot += zSoul[zOff0 + j] * zSoul[off + j];
      soulDots[i] = dot;
    }

    // 2. Build compact L1-cache-resident Palate Pool (~1,000 top same-polarity kin dishes)
    const POOL_CAP = Math.min(1024, nDishes);
    const kinArr = new Float32Array(nDishes);
    let maxKin = -1e9;
    let minKin = 1e9;
    for (let i = 0; i < nDishes; i++) {
      if (dishIsSweet[i] !== origSweet) {
        kinArr[i] = -1e9;
        continue;
      }
      const kVal =
        0.48 * soulDots[i] +
        0.28 * ARCH_AFF_LUT[archRow + dishArch[i]] +
        0.12 * FORMAT_AFF_LUT[fmtRow | dishFmt[i]] +
        0.12 * BASE_AFF_LUT[baseRow | dishBase[i]] +
        COURSE_PEN_LUT[courseRow | dishCourse[i]] +
        (!origCond && dishIsCondiment[i] ? -0.24 : 0.0);
      kinArr[i] = kVal;
      if (kVal > maxKin) maxKin = kVal;
      if (kVal < minKin) minKin = kVal;
    }

    // Fast O(N) 256-bin histogram threshold to select strictly <= 1024 top kin (L1-resident 24 KB!)
    const BINS = 256;
    const hist = new Int32Array(BINS);
    const span = Math.max(1e-5, maxKin - minKin);
    const invSpan = (BINS - 1) / span;
    for (let i = 0; i < nDishes; i++) {
      const kv = kinArr[i];
      if (kv < -1e8) continue;
      const b = Math.max(0, Math.min(BINS - 1, Math.floor((kv - minKin) * invSpan)));
      hist[b]++;
    }
    let acc = 0;
    let cutBin = 0;
    for (let b = BINS - 1; b >= 0; b--) {
      acc += hist[b];
      if (acc >= POOL_CAP) { cutBin = b; break; }
    }
    const cutVal = minKin + (cutBin / (BINS - 1)) * span;
    const strictCutVal = minKin + (Math.min(BINS - 1, cutBin + 1) / (BINS - 1)) * span;

    const poolTmp = [];
    for (let i = 0; i < nDishes; i++) {
      if (kinArr[i] >= strictCutVal) poolTmp.push(i);
    }
    if (poolTmp.length < POOL_CAP) {
      for (let i = 0; i < nDishes && poolTmp.length < POOL_CAP; i++) {
        const kv = kinArr[i];
        if (kv >= cutVal && kv < strictCutVal) poolTmp.push(i);
      }
    }
    const poolLen = poolTmp.length;
    const palatePool = new Int32Array(poolLen);
    const palateKin = new Float32Array(poolLen);
    const palateVeg = new Uint8Array(poolLen);
    // Pack flavor vectors contiguously inside pool so live Palate drag stays 100% L1-resident!
    const palateFlav = new Float32Array(poolLen * 6);
    for (let p = 0; p < poolLen; p++) {
      const id = poolTmp[p];
      palatePool[p] = id;
      palateKin[p] = kinArr[id];
      palateVeg[p] = dishVeg[id];
      const srcF = id * 6;
      const dstF = p * 6;
      palateFlav[dstF] = flavors[srcF];
      palateFlav[dstF + 1] = flavors[srcF + 1];
      palateFlav[dstF + 2] = flavors[srcF + 2];
      palateFlav[dstF + 3] = flavors[srcF + 3];
      palateFlav[dstF + 4] = flavors[srcF + 4];
      palateFlav[dstF + 5] = flavors[srcF + 5];
    }

    entry = {
      soulDots,
      palatePool,
      palateKin,
      palateVeg,
      palateFlav,
      origNameLow: dishNameLow[originId],
      origWords: titleWordsSet(dishNameLow[originId]),
    };
    lruSet(originCache, originId, entry, 12);
    return entry;
  }

  // --- Core Globe Scorers (Leaf & Multi-Region Country) ---

  function scoreLeafCandidates(originId, targetKitIdx, vegOnly, want = 4) {
    const pool = leafDishes[targetKitIdx];
    const poolLen = pool.length;
    const decState = getDecoderState(originId, targetKitIdx);
    const cachedOrigin = originCache.get(originId);
    const cachedDots = cachedOrigin ? cachedOrigin.soulDots : null;

    const origSweet = dishIsSweet[originId];
    const origCond = dishIsCondiment[originId];
    const fmtRow = dishFmt[originId] << 4;
    const baseRow = dishBase[originId] << 3;
    const archRow = dishArch[originId] * nArch;
    const courseRow = dishCourse[originId] << 2;
    const oF = originId * 6;
    const o0 = flavors[oF], o1 = flavors[oF + 1], o2 = flavors[oF + 2];
    const o3 = flavors[oF + 3], o4 = flavors[oF + 4], o5 = flavors[oF + 5];

    // Two-stage scoring for large leaves: pre-filter top candidates before sparse dec2!
    const TOP_N = Math.min(TOP_CAP, poolLen, Math.max(20, want * 2));
    const useTwoStage = poolLen > TOP_N;
    if (useTwoStage) scratchTopVals.fill(-1e9, 0, TOP_N);
    let minSlot = 0;
    let minVal = -1e9;
    let found = 0;
    const scored = [];

    for (let pass = 0; pass < 2; pass++) {
      for (let idx = 0; idx < poolLen; idx++) {
        const did = pool[idx];
        if (did === originId) continue;
        if (vegOnly && dishVeg[did] !== 1) continue;
        if (pass === 0 && dishIsSweet[did] !== origSweet) continue;

        const dot = cachedDots ? cachedDots[did] : soulDot(originId, did);
        const dF = did * 6;
        const fDiff =
          Math.abs(o0 - flavors[dF]) + Math.abs(o1 - flavors[dF + 1]) + Math.abs(o2 - flavors[dF + 2]) +
          Math.abs(o3 - flavors[dF + 3]) + Math.abs(o4 - flavors[dF + 4]) + Math.abs(o5 - flavors[dF + 5]);
        const flavSim = 1.0 - fDiff * 0.16666667;

        const pre = computeGlobePreScore(originId, did, dot, flavSim, fmtRow, baseRow, archRow, courseRow, origCond);

        if (useTwoStage) {
          if (pre > minVal) {
            scratchTopIds[minSlot] = did;
            scratchTopVals[minSlot] = pre;
            found++;
            minVal = scratchTopVals[0];
            minSlot = 0;
            for (let k = 1; k < TOP_N; k++) {
              if (scratchTopVals[k] < minVal) { minVal = scratchTopVals[k]; minSlot = k; }
            }
          }
        } else {
          const decOv = computeDecOverlap(decState, did);
          scored.push({ did, score: pre + 0.08 * decOv });
          found++;
        }
      }
      if (found > 0) break;
      // If dragging a dessert onto a tiny sub-region leaf that has 0 desserts, search sibling leaves in the SAME country before ever returning a savory dish!
      if (pass === 0 && origSweet === 1) {
        const parentCIdx = kitchenCountryIdx[targetKitIdx];
        if (parentCIdx >= 0) {
          const cPool = countryDishes[parentCIdx];
          const countrySweetScored = [];
          for (let ci = 0; ci < cPool.length; ci++) {
            const did = cPool[ci];
            if (did === originId) continue;
            if (vegOnly && dishVeg[did] !== 1) continue;
            if (dishIsSweet[did] !== 1) continue;
            const dot = cachedDots ? cachedDots[did] : soulDot(originId, did);
            const dF = did * 6;
            const fDiff =
              Math.abs(o0 - flavors[dF]) + Math.abs(o1 - flavors[dF + 1]) + Math.abs(o2 - flavors[dF + 2]) +
              Math.abs(o3 - flavors[dF + 3]) + Math.abs(o4 - flavors[dF + 4]) + Math.abs(o5 - flavors[dF + 5]);
            const flavSim = 1.0 - fDiff * 0.16666667;
            const pre = computeGlobePreScore(originId, did, dot, flavSim, fmtRow, baseRow, archRow, courseRow, origCond);
            countrySweetScored.push({ did, score: pre + 0.08 * computeDecOverlap(decState, did) });
          }
          if (countrySweetScored.length > 0) {
            countrySweetScored.sort((a, b) => b.score - a.score);
            return { scored: countrySweetScored, decState };
          }
        }
      }
    }

    if (useTwoStage) {
      for (let k = 0; k < TOP_N; k++) {
        if (scratchTopVals[k] <= -1e8) continue;
        const did = scratchTopIds[k];
        const decOv = computeDecOverlap(decState, did);
        scored.push({ did, score: scratchTopVals[k] + 0.08 * decOv });
      }
    }

    scored.sort((a, b) => b.score - a.score);
    return { scored, decState };
  }

  // Two-stage blazing-fast country scorer (<0.08 ms even on 23-leaf USA!):
  // Stage 1 scores countryDishes[cIdx] without decoder -> top 24 candidates
  // Stage 2 refines top 24 with sparse neural decoder only for their leaves!
  function scoreCountryCandidates(originId, countryIdx, vegOnly, want = 4) {
    const pool = countryDishes[countryIdx];
    const poolLen = pool.length;
    const cachedOrigin = originCache.get(originId);
    const cachedDots = cachedOrigin ? cachedOrigin.soulDots : null;

    const origSweet = dishIsSweet[originId];
    const origCond = dishIsCondiment[originId];
    const fmtRow = dishFmt[originId] << 4;
    const baseRow = dishBase[originId] << 3;
    const archRow = dishArch[originId] * nArch;
    const courseRow = dishCourse[originId] << 2;
    const oF = originId * 6;
    const o0 = flavors[oF], o1 = flavors[oF + 1], o2 = flavors[oF + 2];
    const o3 = flavors[oF + 3], o4 = flavors[oF + 4], o5 = flavors[oF + 5];

    const TOP_N = Math.min(TOP_CAP, poolLen, Math.max(28, want * 2));
    scratchTopVals.fill(-1e9, 0, TOP_N);
    let minSlot = 0;
    let minVal = -1e9;
    let found = 0;

    for (let pass = 0; pass < 2; pass++) {
      for (let idx = 0; idx < poolLen; idx++) {
        const did = pool[idx];
        if (did === originId) continue;
        if (vegOnly && dishVeg[did] !== 1) continue;
        if (pass === 0 && dishIsSweet[did] !== origSweet) continue;

        const dot = cachedDots ? cachedDots[did] : soulDot(originId, did);
        const dF = did * 6;
        const fDiff =
          Math.abs(o0 - flavors[dF]) + Math.abs(o1 - flavors[dF + 1]) + Math.abs(o2 - flavors[dF + 2]) +
          Math.abs(o3 - flavors[dF + 3]) + Math.abs(o4 - flavors[dF + 4]) + Math.abs(o5 - flavors[dF + 5]);
        const flavSim = 1.0 - fDiff * 0.16666667;

        const pre = computeGlobePreScore(originId, did, dot, flavSim, fmtRow, baseRow, archRow, courseRow, origCond);

        if (pre > minVal) {
          scratchTopIds[minSlot] = did;
          scratchTopVals[minSlot] = pre;
          found++;
          minVal = scratchTopVals[0];
          minSlot = 0;
          for (let k = 1; k < TOP_N; k++) {
            if (scratchTopVals[k] < minVal) {
              minVal = scratchTopVals[k];
              minSlot = k;
            }
          }
        }
      }
      if (found > 0) break;
    }

    // Stage 2: refine top candidates with sparse neural decoder
    const refined = [];
    for (let k = 0; k < TOP_N; k++) {
      if (scratchTopVals[k] <= -1e8) continue;
      const did = scratchTopIds[k];
      const decState = getDecoderState(originId, dishKit[did]);
      const decOv = computeDecOverlap(decState, did);
      refined.push({ did, score: scratchTopVals[k] + 0.08 * decOv, decState });
    }
    refined.sort((a, b) => b.score - a.score);
    return refined;
  }

  // Binary search lower bound in sorted Uint16Array
  function lowerBoundU16(arr, target) {
    let lo = 0, hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (arr[mid] < target) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  // --- Public Engine API ---

  const api = {
    getStats() {
      return {
        dishCount: nDishes,
        kitchenCount: nKitchens,
        countryCount: countries.length || nKitchens,
        continentCount: continents.length || macroRegions.length,
        macroRegionCount: macroRegions.length,
        craftLaneCount: CRAFT_LANE_DEFS.length,
        ingredientCount: ingredients.length,
        contextDimCount: ctxDim,
        hasContext: Boolean(dishContext),
        hasLineage: Boolean(dishLineage),
        bundleBytes,
      };
    },

    getContinents() {
      if (continents.length) {
        return continents.map((c) => ({
          ...c,
          countryIds: Array.isArray(c.countryIds) ? [...c.countryIds] : [],
          kitchens: Array.isArray(c.kitchens) ? [...c.kitchens] : [],
        }));
      }
      return api.getMacroRegions();
    },

    getCountries(opts = {}) {
      const list = opts && opts.continent
        ? countries.filter((c) => c.continent === opts.continent)
        : countries;
      return list.map((c) => ({
        ...c,
        childIds: Array.isArray(c.childIds) ? [...c.childIds] : [],
      }));
    },

    getCountry(countryId) {
      const c = countryById.get(countryId);
      return c ? { ...c, childIds: Array.isArray(c.childIds) ? [...c.childIds] : [] } : null;
    },

    getKitchensForCountry(countryId) {
      const c = countryById.get(countryId);
      if (c && Array.isArray(c.childIds) && c.childIds.length) {
        return c.childIds
          .map((id) => kitchenById.get(id))
          .filter(Boolean)
          .map((k) => ({ ...k, staples: [...(k.staples || [])] }));
      }
      const direct = kitchensByCountryId.get(countryId) || (kitchenById.has(countryId) ? [kitchenById.get(countryId)] : []);
      return direct.map((k) => ({ ...k, staples: [...(k.staples || [])] }));
    },

    getMacroRegions() {
      if (Array.isArray(atlas.macroRegionMeta) && atlas.macroRegionMeta.length) {
        return atlas.macroRegionMeta.map((m) => ({
          ...m,
          zoom: m.zoom ?? m.zoomFactor ?? 1.85,
          zoomFactor: m.zoomFactor ?? m.zoom ?? 1.85,
          kitchens: Array.isArray(m.kitchens)
            ? [...m.kitchens]
            : kitchens.filter((k) => k.macroRegion === m.name).map((k) => k.id),
        }));
      }
      return macroRegions.map((name) => {
        const ks = kitchens.filter((k) => k.macroRegion === name);
        const avgLat = ks.length ? ks.reduce((a, k) => a + k.lat, 0) / ks.length : 20;
        const avgLon = ks.length ? ks.reduce((a, k) => a + k.lon, 0) / ks.length : 10;
        return {
          id: name,
          name,
          shortName: name.toUpperCase(),
          centerLat: Math.round(avgLat * 10) / 10,
          centerLon: Math.round(avgLon * 10) / 10,
          zoomFactor: 1.85,
          zoom: 1.85,
          regionCount: ks.length,
          kitchens: ks.map((k) => k.id),
        };
      });
    },

    getCraftLanes() {
      return CRAFT_LANE_DEFS.map(({ id, label }) => ({ id, label }));
    },

    getKitchens(opts = {}) {
      let list = kitchens;
      if (opts && opts.countryId) {
        list = list.filter((k) => k.countryId === opts.countryId || k.id === opts.countryId);
      } else if (opts && opts.continent) {
        list = list.filter((k) => k.continent === opts.continent || k.macroRegion === opts.continent);
      } else if (opts && opts.macroRegion) {
        list = list.filter((k) => k.macroRegion === opts.macroRegion || k.continent === opts.macroRegion);
      }
      return list.map((k) => ({ ...k, staples: [...(k.staples || [])] }));
    },

    getKitchen(kitchenId) {
      const k = kitchenById.get(kitchenId);
      return k ? { ...k, staples: [...(k.staples || [])] } : null;
    },

    getFeaturedDishes() {
      return featuredIds.map((id) => getDish(id)).filter(Boolean);
    },

    getDish(id) {
      return getDish(id);
    },

    getDishContextTags(dishId) {
      return getDishContextTags(dishId);
    },

    getDishCraftPoint(dishId) {
      if (dishId == null || dishId < 0 || dishId >= nDishes) return null;
      return dishCraftPoint(dishId);
    },

    getDishRelation(anchorId, targetId) {
      if (anchorId == null || targetId == null || anchorId < 0 || anchorId >= nDishes || targetId < 0 || targetId >= nDishes) {
        return null;
      }
      return buildRelation(anchorId, targetId);
    },

    warmOriginCache(originId) {
      if (originId == null || originId < 0 || originId >= nDishes) return;
      getOriginCache(originId);
      getDec1Soul(originId);
    },

    searchDishes(query, opts = {}) {
      const rawQ = String(query || '').trim();
      const limit = opts.limit || 20;
      const kFilter = opts.kitchenId ? kitchenById.get(opts.kitchenId) : null;
      const kIdxFilter = kFilter ? kFilter.index : -1;
      const vegOnly = Boolean(opts.vegetarianOnly);

      // Use inverted index leafDishes[kIdxFilter] directly when filtered by kitchen!
      const scanPool = kIdxFilter >= 0 ? leafDishes[kIdxFilter] : null;
      const scanLen = scanPool ? scanPool.length : nDishes;

      if (!rawQ) {
        const out = [];
        for (let idx = 0; idx < scanLen && out.length < limit; idx++) {
          const i = scanPool ? scanPool[idx] : idx;
          if (vegOnly && dishVeg[i] !== 1) continue;
          out.push(getDish(i));
        }
        return out;
      }

      const qFold = foldAscii(rawQ).replace(/[^a-z0-9]+/g, ' ').trim();
      if (!qFold) return [];
      const qNoSpace = qFold.replace(/ /g, '');
      const rawTokens = qFold.split(' ').filter(Boolean);
      const tokens = rawTokens.filter((t) => !SEARCH_STOP_WORDS.has(t));
      const effTokens = tokens.length > 0 ? tokens : rawTokens;
      const nTok = effTokens.length;
      const qTokSet = new Set(effTokens);
      const qLastTok = effTokens[nTok - 1];

      const matches = [];
      const countryHits = new Uint16Array(Math.max(1, countries.length));

      // Fast inverted-index candidate gathering when searching all 21k dishes (~0.6-1.8ms instead of 15-40ms!)
      let candPool = scanPool;
      let candLen = scanLen;
      if (!scanPool) {
        const baseEpoch = (++_searchEpoch) * 64;
        if (baseEpoch > 0x70000000) {
          _candEpochArr.fill(0);
          _candTokStamp.fill(0);
          _searchEpoch = 1;
        }
        const queryEpoch = _searchEpoch * 64;
        let nCands = 0;

        for (let t = 0; t < nTok; t++) {
          const tok = effTokens[t];
          const tLen = tok.length;
          const maxD = tLen >= 7 ? 2 : tLen >= 4 ? 1 : 0;
          const tokEpoch = queryEpoch + t + 1;

          const markDishes = (ids) => {
            for (let j = 0; j < ids.length; j++) {
              const did = ids[j];
              if (_candTokStamp[did] === tokEpoch) continue;
              _candTokStamp[did] = tokEpoch;
              if (_candEpochArr[did] !== queryEpoch) {
                _candEpochArr[did] = queryEpoch;
                _candHitCount[did] = 1;
                _candList[nCands++] = did;
              } else {
                _candHitCount[did]++;
              }
            }
          };

          // 1. Scan unique dish vocabulary (~11k words) once per token instead of 75k dish-word pairs!
          for (let v = 0; v < vocabEntries.length; v++) {
            const entry = vocabEntries[v];
            const w = entry.w;
            if (w === tok || (tLen >= 2 && w.startsWith(tok)) || (tLen === 1 && nTok > 1 && entry.c0 === tok.charCodeAt(0))) {
              markDishes(entry.ids);
            } else if (maxD > 0 && Math.abs(entry.len - tLen) <= maxD && damerauBounded(tok, w, maxD) <= maxD) {
              markDishes(entry.ids);
            } else if (tLen >= 5 && entry.len > tLen + 1 && w.includes(tok)) {
              markDishes(entry.ids);
            }
          }

          // 2. Country/kitchen word matches ("bosnia", "japan", "italy")
          if (tLen >= 2) {
            for (let kv = 0; kv < kitchenVocab.length; kv++) {
              if (kitchenVocab[kv].w.startsWith(tok)) {
                const ks = kitchenVocab[kv].kitchens;
                for (let j = 0; j < ks.length; j++) {
                  markDishes(leafDishes[ks[j]]);
                }
              }
            }
          }
        }

        // Filter to dishes that hit all tokens (fast intersection)
        let filtLen = 0;
        for (let c = 0; c < nCands; c++) {
          const did = _candList[c];
          if (_candHitCount[did] >= nTok) {
            _candList[filtLen++] = did;
          }
        }

        // Only fall back to full scan when inverted index finds 0 matches (ingredient-only or space-dropped compounds like "applepie")
        if (filtLen >= 1 || (nTok === 1 && qFold.length < 5)) {
          candPool = _candList;
          candLen = filtLen;
        }
      }

      for (let idx = 0; idx < candLen; idx++) {
        const i = candPool ? candPool[idx] : idx;
        if (vegOnly && dishVeg[i] !== 1) continue;

        const nameClean = dishSearchClean[i];
        const words = dishSearchWords[i];
        const nWords = words.length;
        const kFold = kitchenSearchFold[dishKit[i]];

        // 1. Phrase & Head-Noun Relevance (word-boundary aware; contiguous phrase beats split tokens!)
        let textScore = 0;
        let strongNameMatch = false;
        let isExactTitle = false;

        if (nameClean === qFold) {
          textScore = 82;
          strongNameMatch = true;
          isExactTitle = true;
        } else if (nameClean.endsWith(' ' + qFold)) {
          // Head-noun phrase match: "Michigan Apple Pie", "New York Cheesecake", "Pasta alla Carbonara", "Tonkotsu Ramen"
          textScore = 78;
          strongNameMatch = true;
        } else if (nameClean.startsWith(qFold + ' ')) {
          // Canonical style prefix: "Pizza Margherita", "Tacos al Pastor", "Pho Bo", "Paella Valenciana"
          textScore = 76;
          strongNameMatch = true;
        } else if (nameClean.includes(' ' + qFold + ' ')) {
          textScore = 68;
          strongNameMatch = true;
        } else if (nTok === 1 && qNoSpace.length >= 6 && (dishSearchNoSpace[i] === qNoSpace || dishSearchNoSpace[i].endsWith(qNoSpace))) {
          // Concatenated compound queries like "padthai" -> "Pad Thai", "applepie" -> "Apple Pie"
          textScore = 76;
          strongNameMatch = true;
        } else if (qFold.length >= 4 && nameClean.startsWith(qFold)) {
          textScore = 60;
          strongNameMatch = true;
        } else {
          // Token-level exact + prefix + fuzzy matching (handles typos, transpositions, reordered words, + country/ingredient queries!)
          let nameHits = 0;
          let nameQualSum = 0;
          let kitHits = 0;
          let ingHits = 0;
          const iS = ingOff[i];
          const iE = ingOff[i + 1];
          const kPadded = ' ' + kFold;

          for (let t = 0; t < nTok; t++) {
            const tok = effTokens[t];
            const wf = wordFuzzyScore(tok, words);
            if (wf >= 0.46) {
              nameHits++;
              nameQualSum += wf;
              continue;
            }
            // Word-start match on country/region name ("bosnia", "japan", "italy"; never lets "aple" match "naples"!)
            if (tok.length >= 2 && kPadded.includes(' ' + tok)) {
              kitHits++;
              continue;
            }
            if (tok.length >= 3) {
              for (let p = iS; p < iE; p++) {
                if (ingredients[ingData[p]].includes(tok)) {
                  ingHits++;
                  break;
                }
              }
            }
          }

          if (nameHits === nTok) {
            const avgQ = nameQualSum / nTok;
            textScore = 34 + avgQ * 34; // up to 68 for split/reordered exact tokens, ~61 for 1-typo fuzzy match
            // Exact word-count precision bonus ("tiramissu" -> "Tiramisu" beats "Panettone Tiramisù"!)
            if (nWords === nTok && avgQ >= 0.65) textScore += 7;
            // Head-noun alignment bonus ("aple pie" -> "Michigan Apple Pie")
            if (nWords > 0 && wordFuzzyScore(qLastTok, [words[nWords - 1]]) >= 0.78) {
              textScore += 5;
            }
            if (avgQ >= 0.62) strongNameMatch = true;
          } else if (nameHits + kitHits + ingHits === nTok) {
            // Country-qualified or ingredient-assisted query ("bosnia apple pie", "japanese curry")
            // Intentionally stays below full-name exact matches so "pad thai" NEVER loses to "Khao Pad [Central Thai]"!
            textScore = 20 + nameQualSum * 20 + kitHits * 15 + ingHits * 7;
            if (nameHits > 0 && kitHits > 0 && nameHits >= nTok - 1) {
              textScore += 10;
            }
          } else if (nTok === 1 && qFold.length >= 5) {
            // Single long compound typo fallback (e.g., "butterchiken", "cheescake")
            const ns = dishSearchNoSpace[i];
            const maxD = qNoSpace.length >= 8 ? 2 : 1;
            if (Math.abs(ns.length - qNoSpace.length) <= maxD) {
              const d = damerauBounded(qNoSpace, ns, maxD);
              if (d <= maxD) {
                textScore = d === 1 ? 66 : 54;
                strongNameMatch = true;
              }
            }
          }
        }

        if (textScore <= 0) continue;

        // 2. Derivative / Mashup Penalty (prevent "Carbonara Pizza", "Apple Pie Caramel Cheesecake", "Pizza Puff", "Pad Thai Salad" beating classics!)
        let derivPen = 0;
        if (!isExactTitle && strongNameMatch && nWords > 1) {
          const lastW = words[nWords - 1];
          const lastInQuery = qTokSet.has(lastW) || effTokens.some((t) => wordFuzzyScore(t, [lastW]) >= 0.72);
          if (!lastInQuery && SEARCH_DERIVATIVE_HEADS.has(lastW)) {
            derivPen += 15;
          } else {
            for (let wIdx = 0; wIdx < nWords - 1; wIdx++) {
              const w = words[wIdx];
              if (SEARCH_MASHUP_ANYWHERE.has(w) && !qTokSet.has(w) && !effTokens.some((t) => wordFuzzyScore(t, [w]) >= 0.72)) {
                derivPen += 10;
                break;
              }
            }
          }
        }

        const cIdx = dishCountry[i];
        if (strongNameMatch && derivPen === 0 && cIdx >= 0) {
          countryHits[cIdx]++;
        }

        matches.push({
          i,
          cIdx,
          strongNameMatch,
          s: textScore + dishSearchPop[i] - derivPen,
        });
      }

      // 3. Query-Time Country Culinary Authority (log match volume + Bayesian-smoothed country density!)
      if (kIdxFilter < 0 && matches.length > 1) {
        for (let m = 0; m < matches.length; m++) {
          const item = matches[m];
          if (item.strongNameMatch && item.cIdx >= 0) {
            const ch = countryHits[item.cIdx];
            if (ch > 0) {
              const cTotal = Math.max(1, countries[item.cIdx]?.dishCount || countryCounts[item.cIdx] || 1);
              const volBoost = Math.min(13, Math.log1p(ch) * 3.8);
              const densityBoost = Math.min(14, (ch / (cTotal + 120)) * 340);
              item.s += volBoost + densityBoost;
            }
          }
        }
      }

      matches.sort((a, b) => b.s - a.s);
      const out = new Array(Math.min(limit, matches.length));
      for (let m = 0; m < out.length; m++) out[m] = getDish(matches[m].i);
      return out;
    },

    getPlaneConfig(planeId = 'globe') {
      if (planeId === 'palate') {
        return {
          id: 'palate',
          label: 'Palate',
          kind: 'polar',
          subtitle: 'Pull in any flavor direction',
          sectors: PALATE_SECTORS.map(({ id, label, shortLabel, angleDeg, angleRad, ux, uy, cue }) => ({
            id, label, shortLabel, angleDeg, angleRad, ux, uy, cue,
          })),
        };
      }
      if (planeId === 'craft') {
        return {
          id: 'craft',
          label: 'Craft',
          kind: 'polar',
          subtitle: 'Transform cooking method & pace',
          lanes: CRAFT_LANE_DEFS.map(({ id, label }) => ({ id, label })),
          sectors: CRAFT_SECTORS.map(({ id, label, shortLabel, angleDeg, angleRad, ux, uy, cue }) => ({
            id, label, shortLabel, angleDeg, angleRad, ux, uy, cue,
          })),
        };
      }
      return {
        id: 'globe',
        label: 'Globe',
        kind: 'globe',
        subtitle: `Sweep across ${countries.length || nKitchens} countries`,
        continents: api.getContinents(),
        countries: api.getCountries(),
        macroRegions: [...macroRegions],
        macroRegionMeta: api.getMacroRegions(),
        kitchens: kitchens.map((k) => ({ ...k, staples: [...(k.staples || [])] })),
      };
    },

    flyDish(dishId, targetKitchenId, opts = {}) {
      const origin = getDish(dishId);
      const targetKitchen = kitchenById.get(targetKitchenId);
      if (!origin || !targetKitchen) {
        if (origin && countryById.has(targetKitchenId)) {
          return api.flyDishToCountry(dishId, targetKitchenId, opts);
        }
        throw new Error(`Invalid route: dishId=${dishId}, targetKitchenId=${targetKitchenId}`);
      }
      const vegOnly = Boolean(opts.vegetarianOnly || opts.vegOnly);
      const want = Math.max(1, opts.limit || 4);
      const rKey = `L|${dishId}|${targetKitchen.index}|${vegOnly ? 1 : 0}|${want}`;
      const hit = routeCache.get(rKey);
      if (hit) return hit;

      const originKitchen = kitchens[dishKit[dishId]];
      const distanceKm = haversineKm(originKitchen.lat, originKitchen.lon, targetKitchen.lat, targetKitchen.lon);

      const { scored, decState } = scoreLeafCandidates(dishId, targetKitchen.index, vegOnly, want);
      const picked = selectDiverseTop(scored, want);

      const destinations = picked.map((cand) => {
        const rel = buildRelation(dishId, cand.did, decState, cand.score);
        return {
          dish: getDish(cand.did),
          kinshipLabel: rel.kinshipLabel,
          kinshipTier: rel.kinshipTier,
          whatTravels: buildWhatTravels(dishId, cand.did),
          customsSwap: { leaving: rel.leaving, arriving: rel.arriving, kept: rel.kept },
          relation: rel,
        };
      });

      const targetCountry = targetKitchen.countryId ? api.getCountry(targetKitchen.countryId) : null;
      const res = {
        origin,
        targetKitchen: { ...targetKitchen, staples: [...(targetKitchen.staples || [])] },
        targetCountry,
        flag: targetKitchen.flag || targetCountry?.flag || '',
        iso2: targetKitchen.iso2 || targetCountry?.iso2 || '',
        distanceKm,
        primary: destinations[0],
        alternates: destinations.slice(1, want),
      };
      lruSet(routeCache, rKey, res, 160);
      return res;
    },

    flyDishToCountry(dishId, targetCountryId, opts = {}) {
      const origin = getDish(dishId);
      const country = countryById.get(targetCountryId);
      if (!origin || !country) {
        if (origin && kitchenById.has(targetCountryId)) {
          return api.flyDish(dishId, targetCountryId, opts);
        }
        throw new Error(`Invalid country route: dishId=${dishId}, targetCountryId=${targetCountryId}`);
      }
      const leafIds = Array.isArray(country.childIds) && country.childIds.length ? country.childIds : [country.id];
      if (leafIds.length === 1 && kitchenById.has(leafIds[0])) {
        const res = api.flyDish(dishId, leafIds[0], opts);
        return {
          ...res,
          targetCountry: { ...country, childIds: [...(country.childIds || [])] },
          flag: country.flag || res.flag || '',
          iso2: country.iso2 || res.iso2 || '',
        };
      }

      const vegOnly = Boolean(opts.vegetarianOnly || opts.vegOnly);
      const want = Math.max(1, opts.limit || 4);
      const cIdx = countryIdxById.get(targetCountryId);
      const rKey = `C|${dishId}|${cIdx}|${vegOnly ? 1 : 0}|${want}`;
      const hit = routeCache.get(rKey);
      if (hit) return hit;

      const refined = scoreCountryCandidates(dishId, cIdx, vegOnly, want);
      const picked = selectDiverseTop(refined, want);

      const destinations = picked.map((cand) => {
        const rel = buildRelation(dishId, cand.did, cand.decState, cand.score);
        return {
          dish: getDish(cand.did),
          kinshipLabel: rel.kinshipLabel,
          kinshipTier: rel.kinshipTier,
          whatTravels: buildWhatTravels(dishId, cand.did),
          customsSwap: { leaving: rel.leaving, arriving: rel.arriving, kept: rel.kept },
          relation: rel,
        };
      });

      const winningKitchen = destinations[0]
        ? kitchenById.get(destinations[0].dish.kitchenId)
        : kitchenById.get(leafIds[0]);
      const originKitchen = kitchens[dishKit[dishId]];
      const distanceKm = haversineKm(originKitchen.lat, originKitchen.lon, country.lat, country.lon);

      const res = {
        origin,
        targetCountry: { ...country, childIds: [...(country.childIds || [])] },
        targetKitchen: winningKitchen ? { ...winningKitchen, staples: [...(winningKitchen.staples || [])] } : null,
        flag: country.flag || winningKitchen?.flag || '',
        iso2: country.iso2 || winningKitchen?.iso2 || '',
        distanceKm,
        primary: destinations[0],
        alternates: destinations.slice(1, want),
      };
      lruSet(routeCache, rKey, res, 120);
      return res;
    },

    transformFromOrigin(originId, opts = {}) {
      const origin = getDish(originId);
      if (!origin) throw new Error(`Invalid originId=${originId}`);

      const plane = opts.plane || 'globe';
      const dx = typeof opts.dx === 'number' && !Number.isNaN(opts.dx) ? opts.dx : 0;
      const dy = typeof opts.dy === 'number' && !Number.isNaN(opts.dy) ? opts.dy : 0;
      const r = Math.min(1, Math.hypot(dx, dy));
      const intensityPct = Math.round(r * 100);
      const vegOnly = Boolean(opts.vegOnly);
      const limit = Math.max(1, opts.limit || 4);
      const origKitIdx = dishKit[originId];

      // --- PLANE 1: GLOBE ---
      if (plane === 'globe') {
        const reqCountry = opts.targetCountryId ? countryById.get(opts.targetCountryId) : null;
        let targetKitchen = opts.targetKitchenId ? kitchenById.get(opts.targetKitchenId) : null;
        let route;
        if (reqCountry && !targetKitchen) {
          route = api.flyDishToCountry(originId, reqCountry.id, { vegetarianOnly: vegOnly, limit });
          targetKitchen = route.targetKitchen;
        } else {
          if (!targetKitchen) {
            const ok = kitchens[origKitIdx];
            let bestK = kitchens[(origKitIdx + 1) % nKitchens];
            let bestAlign = -Infinity;
            const ux = r > 1e-4 ? dx / r : 1;
            const uy = r > 1e-4 ? dy / r : 0;
            for (let k = 0; k < nKitchens; k++) {
              if (k === origKitIdx) continue;
              const tk = kitchens[k];
              const dLon = tk.lon - ok.lon;
              const dLat = -(tk.lat - ok.lat);
              const mag = Math.hypot(dLon, dLat) || 1;
              const align = (dLon / mag) * ux + (dLat / mag) * uy;
              if (align > bestAlign) { bestAlign = align; bestK = tk; }
            }
            targetKitchen = bestK;
          }
          route = api.flyDish(originId, targetKitchen.id, { vegetarianOnly: vegOnly, limit });
        }

        const pri = route.primary;
        const rel = pri.relation;
        const displayPlace = reqCountry ? reqCountry.name : targetKitchen.name;
        const leaveStr = rel.leaving.slice(0, 2).join(' & ');
        const arriveStr = rel.arriving.slice(0, 2).join(' & ');
        const transformationSummary =
          leaveStr && arriveStr
            ? `Taking ${origin.name} to ${displayPlace}, trading ${leaveStr} for ${arriveStr}`
            : `What ${displayPlace} cooks in the spirit of ${origin.name}`;

        return {
          plane: 'globe',
          origin,
          targetCountry: route.targetCountry || (targetKitchen?.countryId ? api.getCountry(targetKitchen.countryId) : null),
          targetKitchen: route.targetKitchen,
          flag: route.flag || targetKitchen?.flag || '',
          iso2: route.iso2 || targetKitchen?.iso2 || '',
          distanceKm: route.distanceKm,
          primary: { dish: pri.dish, relation: rel },
          alternates: route.alternates.map((a) => ({ dish: a.dish, relation: a.relation })),
          readoutTag: `kitchen: ${displayPlace.toLowerCase()}`,
          intensityPct: Math.max(intensityPct, (opts.targetKitchenId || opts.targetCountryId) ? 100 : intensityPct),
          sectorLabel: displayPlace,
          transformationSummary,
          whatStays: rel.whatStays,
          leaving: rel.leaving,
          arriving: rel.arriving,
          kept: rel.kept,
          relation: rel,
        };
      }

      const steer = getOriginCache(originId);
      const skipOrigin = r > 0.12;
      const ux = r > 1e-4 ? dx / r : 0;
      const uy = r > 1e-4 ? dy / r : -1;

      // Top-2 polar sectors without array allocation
      function top2Sectors(sectors) {
        let i1 = 0, w1 = -1, i2 = 1, w2 = -1;
        for (let i = 0; i < sectors.length; i++) {
          const w = Math.max(0, sectors[i].ux * ux + sectors[i].uy * uy);
          if (w > w1) { i2 = i1; w2 = w1; i1 = i; w1 = w; }
          else if (w > w2) { i2 = i; w2 = w; }
        }
        const sum = (w1 + w2) || 1;
        return { s1: sectors[i1], s2: sectors[i2], w1: w1 / sum, w2: w2 / sum };
      }

      // --- PLANE 2: PALATE (Calibrated 6-Axis L1-Cached Polar Flavor Steering, <0.04ms!) ---
      if (plane === 'palate') {
        const { s1, s2, w1, w2 } = top2Sectors(PALATE_SECTORS);
        const origFOff = originId * 6;
        const o0 = flavors[origFOff], o1 = flavors[origFOff + 1], o2 = flavors[origFOff + 2];
        const o3 = flavors[origFOff + 3], o4 = flavors[origFOff + 4], o5 = flavors[origFOff + 5];

        // Positive pull direction (primary axes) vs secondary opposite guidance
        const p0 = w1 * s1.posW[0] + w2 * s2.posW[0];
        const p1 = w1 * s1.posW[1] + w2 * s2.posW[1];
        const p2 = w1 * s1.posW[2] + w2 * s2.posW[2];
        const p3 = w1 * s1.posW[3] + w2 * s2.posW[3];
        const p4 = w1 * s1.posW[4] + w2 * s2.posW[4];
        const p5 = w1 * s1.posW[5] + w2 * s2.posW[5];

        const d0 = (w1 * s1.delta[0] + w2 * s2.delta[0]) * r;
        const d1 = (w1 * s1.delta[1] + w2 * s2.delta[1]) * r;
        const d2 = (w1 * s1.delta[2] + w2 * s2.delta[2]) * r;
        const d3 = (w1 * s1.delta[3] + w2 * s2.delta[3]) * r;
        const d4 = (w1 * s1.delta[4] + w2 * s2.delta[4]) * r;
        const d5 = (w1 * s1.delta[5] + w2 * s2.delta[5]) * r;

        const scaleT = 0.34 + 0.66 * r;
        const t0 = Math.max(0, Math.min(1, o0 + (w1 * s1.delta[0] + w2 * s2.delta[0]) * scaleT));
        const t1 = Math.max(0, Math.min(1, o1 + (w1 * s1.delta[1] + w2 * s2.delta[1]) * scaleT));
        const t2 = Math.max(0, Math.min(1, o2 + (w1 * s1.delta[2] + w2 * s2.delta[2]) * scaleT));
        const t3 = Math.max(0, Math.min(1, o3 + (w1 * s1.delta[3] + w2 * s2.delta[3]) * scaleT));
        const t4 = Math.max(0, Math.min(1, o4 + (w1 * s1.delta[4] + w2 * s2.delta[4]) * scaleT));
        const t5 = Math.max(0, Math.min(1, o5 + (w1 * s1.delta[5] + w2 * s2.delta[5]) * scaleT));

        const kinshipW = 0.46 - 0.30 * r;
        const steerW = 0.54 + 0.30 * r;
        const backPenW = 0.90 * r;
        const pool = steer.palatePool;
        const pKin = steer.palateKin;
        const pVeg = steer.palateVeg;
        const pFlav = steer.palateFlav;
        const poolLen = pool.length;
        const suppressOrigName = r > 0.28;
        const origNameLow = steer.origNameLow;

        let picked;
        if (limit === 1) {
          let bestId = originId;
          let bestScore = -1e9;
          for (let p = 0; p < poolLen; p++) {
            const id = pool[p];
            if (skipOrigin && id === originId) continue;
            if (vegOnly && pVeg[p] !== 1) continue;
            const fOff = p * 6;
            const f0 = pFlav[fOff], f1 = pFlav[fOff + 1], f2 = pFlav[fOff + 2];
            const f3 = pFlav[fOff + 3], f4 = pFlav[fOff + 4], f5 = pFlav[fOff + 5];

            const df0 = f0 - o0, df1 = f1 - o1, df2 = f2 - o2;
            const df3 = f3 - o3, df4 = f4 - o4, df5 = f5 - o5;
            const dist =
              Math.abs(f0 - t0) + Math.abs(f1 - t1) + Math.abs(f2 - t2) +
              Math.abs(f3 - t3) + Math.abs(f4 - t4) + Math.abs(f5 - t5);
            const posDelta = p0 * df0 + p1 * df1 + p2 * df2 + p3 * df3 + p4 * df4 + p5 * df5;
            const posLevel = p0 * f0 + p1 * f1 + p2 * f2 + p3 * f3 + p4 * f4 + p5 * f5;
            const secDir = d0 * df0 + d1 * df1 + d2 * df2 + d3 * df3 + d4 * df4 + d5 * df5;
            // Directional monotonicity guard: penalize moving backwards on pulled axis!
            const backPen = posDelta < 0 ? backPenW * posDelta : 0;

            const flavorScore = 0.36 * (1.0 - dist * 0.16666667) + 0.44 * posDelta + 0.22 * posLevel + 0.26 * secDir + backPen;
            const sc = kinshipW * pKin[p] + steerW * flavorScore;
            if (sc > bestScore) {
              if (suppressOrigName) {
                const cLow = dishNameLow[id];
                if (cLow.includes(origNameLow) || origNameLow.includes(cLow)) continue;
              }
              bestScore = sc;
              bestId = id;
            }
          }
          picked = [{ did: bestId, score: bestScore }];
        } else {
          // Zero-full-scan partial top-K directly over L1-cached palatePool!
          const TOP_N = Math.min(TOP_CAP, Math.max(10, limit * 3));
          scratchTopVals.fill(-1e9, 0, TOP_N);
          let minSlot = 0;
          let minVal = -1e9;
          for (let p = 0; p < poolLen; p++) {
            const id = pool[p];
            if (skipOrigin && id === originId) continue;
            if (vegOnly && pVeg[p] !== 1) continue;
            const fOff = p * 6;
            const f0 = pFlav[fOff], f1 = pFlav[fOff + 1], f2 = pFlav[fOff + 2];
            const f3 = pFlav[fOff + 3], f4 = pFlav[fOff + 4], f5 = pFlav[fOff + 5];

            const df0 = f0 - o0, df1 = f1 - o1, df2 = f2 - o2;
            const df3 = f3 - o3, df4 = f4 - o4, df5 = f5 - o5;
            const dist =
              Math.abs(f0 - t0) + Math.abs(f1 - t1) + Math.abs(f2 - t2) +
              Math.abs(f3 - t3) + Math.abs(f4 - t4) + Math.abs(f5 - t5);
            const posDelta = p0 * df0 + p1 * df1 + p2 * df2 + p3 * df3 + p4 * df4 + p5 * df5;
            const posLevel = p0 * f0 + p1 * f1 + p2 * f2 + p3 * f3 + p4 * f4 + p5 * f5;
            const secDir = d0 * df0 + d1 * df1 + d2 * df2 + d3 * df3 + d4 * df4 + d5 * df5;
            const backPen = posDelta < 0 ? backPenW * posDelta : 0;

            const flavorScore = 0.36 * (1.0 - dist * 0.16666667) + 0.44 * posDelta + 0.22 * posLevel + 0.26 * secDir + backPen;
            const sc = kinshipW * pKin[p] + steerW * flavorScore;
            if (sc > minVal) {
              if (suppressOrigName) {
                const cLow = dishNameLow[id];
                if (cLow.includes(origNameLow) || origNameLow.includes(cLow)) continue;
              }
              scratchTopIds[minSlot] = id;
              scratchTopVals[minSlot] = sc;
              minVal = scratchTopVals[0];
              minSlot = 0;
              for (let k = 1; k < TOP_N; k++) {
                if (scratchTopVals[k] < minVal) { minVal = scratchTopVals[k]; minSlot = k; }
              }
            }
          }
          const cands = [];
          for (let k = 0; k < TOP_N; k++) {
            if (scratchTopVals[k] > -1e8) cands.push({ did: scratchTopIds[k], score: scratchTopVals[k] });
          }
          cands.sort((a, b) => b.score - a.score);
          picked = selectDiverseTop(cands, limit);
        }

        const priId = picked[0]?.did ?? originId;
        const priRel = limit === 1 ? null : buildRelation(originId, priId, null, null, false);
        const { flavorDeltas, addedProperties, reducedProperties } = computeFlavorDeltas(originId, priId);
        const blendLabels = w2 > 0.28 ? `${s1.shortLabel.toLowerCase()} & ${s2.shortLabel.toLowerCase()}` : s1.label.toLowerCase();
        const sectorLabel = w2 > 0.28 ? `${s1.shortLabel} & ${s2.shortLabel}` : s1.label;
        const cueText = w2 > 0.28 ? `${s1.cue} with ${s2.cue}` : s1.cue;
        const transformationSummary = r < 0.12
          ? `Starting from ${origin.name}. Drag outward to chase a craving`
          : `Dialing up ${cueText} while keeping that ${origin.format.toLowerCase()} magic`;

        return {
          plane: 'palate',
          origin,
          primary: { dish: getDish(priId), relation: priRel },
          alternates: limit === 1 ? [] : picked.slice(1).map((c) => ({ dish: getDish(c.did), relation: buildRelation(originId, c.did, null, null, false) })),
          readoutTag: `palate: ${blendLabels}`,
          intensityPct,
          sectorLabel,
          deltaAxes: {
            rich: Math.round(d0 * 100) / 100,
            fiery: Math.round(d1 * 100) / 100,
            bright: Math.round(d2 * 100) / 100,
            savory: Math.round(d3 * 100) / 100,
            aromatic: Math.round(d4 * 100) / 100,
            sweet: Math.round(d5 * 100) / 100,
          },
          flavorDeltas,
          addedProperties: addedProperties.length ? addedProperties : [`+${s1.shortLabel}`],
          reducedProperties,
          transformationSummary,
          whatStays: priRel?.whatStays || [],
          leaving: priRel?.leaving || [],
          arriving: priRel?.arriving || [],
          kept: priRel?.kept || [],
          relation: priRel,
        };
      }

      // --- PLANE 3: CRAFT (Polar fallback delegating to fast lane inverted index) ---
      const { s1 } = top2Sectors(CRAFT_SECTORS);
      const laneDef = CRAFT_LANE_DEFS[s1.laneIdx] || CRAFT_LANE_DEFS[1];
      const craftRes = api.transformByCraftMatrix(originId, {
        craftId: laneDef.id,
        targetMinutes: laneDef.targetMins,
        vegOnly,
        limit,
      });
      return {
        plane: 'craft',
        origin,
        primary: craftRes.primary,
        alternates: craftRes.alternates,
        readoutTag: `craft: ${s1.label.toLowerCase()}`,
        intensityPct,
        sectorLabel: s1.label,
        transformationSummary: r < 0.12
          ? `Starting from ${origin.name}. Drag to switch up the cooking style`
          : `Switching ${origin.name} toward ${s1.cue} while keeping its vibe`,
        whatStays: craftRes.whatStays,
        leaving: craftRes.leaving,
        arriving: craftRes.arriving,
        kept: craftRes.kept,
        relation: craftRes.relation,
      };
    },

    transformByCraftMatrix(originId, opts = {}) {
      const origin = getDish(originId);
      if (!origin) throw new Error(`Invalid originId=${originId}`);

      const lane = CRAFT_LANE_BY_ID.get(opts.craftId) || CRAFT_LANE_DEFS[1];
      const targetMinutes = Math.max(5, Math.min(360, Number(opts.targetMinutes) || 30));
      const vegOnly = Boolean(opts.vegOnly);
      const limit = Math.max(1, opts.limit || 4);

      const originPoint = dishCraftPoint(originId);
      const origSweet = dishIsSweet[originId];
      const origCond = dishIsCondiment[originId];
      const origKitIdx = dishKit[originId];
      const origMacroIdx = dishMacro[originId];
      const origBaseRow = dishBase[originId] << 3;
      const origCourse = dishCourse[originId];
      const origCourseRow = origCourse << 2;
      const origFOff = originId * 6;
      const o0 = flavors[origFOff], o1 = flavors[origFOff + 1], o2 = flavors[origFOff + 2];
      const o3 = flavors[origFOff + 3], o4 = flavors[origFOff + 4], o5 = flavors[origFOff + 5];

      const steer = getOriginCache(originId);
      const soulDots = steer.soulDots;
      const laneTbl = craftLaneAff[lane.laneIdx];
      const targetLaneIdx = lane.laneIdx;
      const logTargetMin = Math.log1p(targetMinutes);
      const tolMin = Math.max(4, targetMinutes * 0.16);
      const invTolDiff = 1.0 / Math.max(1, tolMin - 3);
      const invOutDenom = 1.0 / Math.max(8, targetMinutes * 0.35);

      const sameCell = originPoint.craftId === lane.id && Math.abs(originPoint.cookMinutes - targetMinutes) <= 5;
      const skipOrigin = !sameCell;
      const origNameLow = steer.origNameLow;

      // Determine matching course buckets for this craft lane (strict sweet vs savory!)
      const courseList = origSweet ? [3] : [0, 1, 2];

      // Binary-search time window in pre-sorted craftCourseDishes -> scans ~120-350 dishes instead of 23,309!
      const TOP_N = limit === 1 ? 1 : Math.min(TOP_CAP, Math.max(10, limit * 3));
      scratchTopVals.fill(-1e9, 0, TOP_N);
      let minSlot = 0;
      let minVal = -1e9;
      let bestId = originId;
      let bestScore = -1e9;
      let scannedHits = 0;

      function scanBucketRange(arr, lo, hi, laneBonus) {
        for (let p = lo; p < hi; p++) {
          const id = arr[p];
          if (skipOrigin && id === originId) continue;
          if (vegOnly && dishVeg[id] !== 1) continue;

          const dishMin = dishCook[id];
          const absMinDiff = Math.abs(dishMin - targetMinutes);
          let timeFit;
          let timeOutPen;
          if (absMinDiff <= 3) {
            timeFit = 1.0;
            timeOutPen = 0.0;
          } else if (absMinDiff <= tolMin) {
            timeFit = 0.85 + 0.15 * (1.0 - (absMinDiff - 3) * invTolDiff);
            timeOutPen = 0.0;
          } else {
            timeFit = Math.exp(-Math.abs(dishLogCook[id] - logTargetMin) * 3.4) * 0.72;
            timeOutPen = -0.95 * Math.min(2.2, (absMinDiff - tolMin) * invOutDenom);
          }

          const fOff = id * 6;
          const fDiff =
            Math.abs(o0 - flavors[fOff]) + Math.abs(o1 - flavors[fOff + 1]) + Math.abs(o2 - flavors[fOff + 2]) +
            Math.abs(o3 - flavors[fOff + 3]) + Math.abs(o4 - flavors[fOff + 4]) + Math.abs(o5 - flavors[fOff + 5]);
          const flavKeep = 1.0 - fDiff * 0.16666667;
          const kin = 0.50 * soulDots[id] + 0.25 * flavKeep + 0.25 * BASE_AFF_LUT[origBaseRow | dishBase[id]];

          const dKit = dishKit[id];
          const regionBonus = dKit === origKitIdx ? 0.14 : (origMacroIdx >= 0 && dishMacro[id] === origMacroIdx ? 0.06 : 0.0);
          const condPen = (!origCond && dishIsCondiment[id]) ? -0.32 : 0.0;
          const cPen = lane.id === 'fresh' ? 0.0 : COURSE_PEN_LUT[origCourseRow | dishCourse[id]] * 0.45;

          const sc = 0.30 * kin + 0.44 * (0.45 * laneTbl[id] + laneBonus) + 0.58 * timeFit + timeOutPen + regionBonus + condPen + cPen;
          scannedHits++;

          if (limit === 1) {
            if (sc > bestScore) {
              if (skipOrigin) {
                const cLow = dishNameLow[id];
                if (cLow.includes(origNameLow) || origNameLow.includes(cLow)) continue;
              }
              bestScore = sc;
              bestId = id;
            }
          } else if (sc > minVal) {
            if (skipOrigin) {
              const cLow = dishNameLow[id];
              if (cLow.includes(origNameLow) || origNameLow.includes(cLow)) continue;
            }
            scratchTopIds[minSlot] = id;
            scratchTopVals[minSlot] = sc;
            minVal = scratchTopVals[0];
            minSlot = 0;
            for (let k = 1; k < TOP_N; k++) {
              if (scratchTopVals[k] < minVal) { minVal = scratchTopVals[k]; minSlot = k; }
            }
          }
        }
      }

      // Pass 1: tight time window around targetMinutes inside targetLaneIdx (covers full zero-penalty tolMin!)
      const win1 = Math.max(6, Math.round(targetMinutes * 0.22));
      const loMin1 = Math.max(0, targetMinutes - win1);
      const hiMin1 = targetMinutes + win1;
      for (let c = 0; c < courseList.length; c++) {
        const bIdx = targetLaneIdx * 4 + courseList[c];
        const arr = craftCourseDishes[bIdx];
        if (!arr.length) continue;
        const mins = craftCourseMins[bIdx];
        const lo = lowerBoundU16(mins, loMin1);
        const hi = lowerBoundU16(mins, hiMin1 + 1);
        if (hi > lo) scanBucketRange(arr, lo, hi, 0.64);
      }

      // Pass 2 fallback: wider window if Pass 1 was sparse
      if (scannedHits < Math.max(16, limit * 4)) {
        const win2 = Math.max(18, Math.round(targetMinutes * 0.45));
        const loMin2 = Math.max(0, targetMinutes - win2);
        const hiMin2 = targetMinutes + win2;
        for (let c = 0; c < courseList.length; c++) {
          const bIdx = targetLaneIdx * 4 + courseList[c];
          const arr = craftCourseDishes[bIdx];
          if (!arr.length) continue;
          const mins = craftCourseMins[bIdx];
          const lo = lowerBoundU16(mins, loMin2);
          const hi = lowerBoundU16(mins, hiMin2 + 1);
          if (hi > lo) scanBucketRange(arr, lo, hi, 0.64);
        }
      }

      // Pass 3 fallback: full targetLaneIdx buckets
      if (scannedHits < Math.max(8, limit * 2)) {
        for (let c = 0; c < courseList.length; c++) {
          const bIdx = targetLaneIdx * 4 + courseList[c];
          const arr = craftCourseDishes[bIdx];
          if (arr.length) scanBucketRange(arr, 0, arr.length, 0.64);
        }
      }

      // Pass 3 ultimate fallback: if targetLane has 0 dishes for this course/veg filter, scan matching course
      if (scannedHits === 0) {
        for (let c = 0; c < courseList.length; c++) {
          const arr = courseDishes[courseList[c]];
          if (arr.length) scanBucketRange(arr, 0, arr.length, -0.35);
        }
      }

      let picked;
      if (limit === 1) {
        picked = [{ did: bestId, score: bestScore }];
      } else {
        const cands = [];
        for (let k = 0; k < TOP_N; k++) {
          if (scratchTopVals[k] > -1e8) cands.push({ did: scratchTopIds[k], score: scratchTopVals[k] });
        }
        cands.sort((a, b) => b.score - a.score);
        picked = selectDiverseTop(cands, limit);
      }

      const priId = picked[0]?.did ?? originId;
      const priDish = getDish(priId);
      const priRel = buildRelation(originId, priId, null, null, false);
      const { flavorDeltas, addedProperties, reducedProperties } = computeFlavorDeltas(originId, priId);

      // Zero-Set technique diff using 32-bit techMask!
      const oMask = techMask[originId];
      const pMask = techMask[priId];
      const addedMask = pMask & ~oMask;
      const removedMask = oMask & ~pMask;
      const addedTechniques = [];
      const removedTechniques = [];
      for (let t = 0; t < techniques.length; t++) {
        const bit = 1 << t;
        if (addedMask & bit) addedTechniques.push(techniques[t]);
        if (removedMask & bit) removedTechniques.push(techniques[t]);
      }

      const timeDeltaMin = priDish.cookMinutes - origin.cookMinutes;
      const methodShiftLabel =
        originPoint.craftId === lane.id
          ? `${origin.cookMinutes}m → ${priDish.cookMinutes}m ${lane.label}`
          : `${originPoint.craftLabel} → ${lane.label}`;

      const timePhrase =
        timeDeltaMin <= -10
          ? `cutting cook time to ${priDish.cookMinutes}m`
          : timeDeltaMin >= 10
            ? `stretching into a ${priDish.cookMinutes}m cook`
            : `around ${priDish.cookMinutes}m`;

      const transformationSummary = `Reworking ${origin.name} as ${lane.label.toLowerCase()} (${timePhrase}) while keeping its flavor soul`;

      return {
        origin,
        primary: { dish: priDish, relation: priRel },
        alternates: limit === 1 ? [] : picked.slice(1).map((c) => ({ dish: getDish(c.did), relation: buildRelation(originId, c.did, null, null, false) })),
        originPoint,
        targetPoint: { craftId: lane.id, craftLabel: lane.label, targetMinutes },
        timeDeltaMin,
        methodShiftLabel,
        addedTechniques,
        removedTechniques,
        leaving: priRel.leaving,
        arriving: priRel.arriving,
        kept: priRel.kept,
        whatStays: priRel.whatStays,
        flavorDeltas,
        addedProperties,
        reducedProperties,
        transformationSummary,
        relation: priRel,
      };
    },
  };

  return api;
}
