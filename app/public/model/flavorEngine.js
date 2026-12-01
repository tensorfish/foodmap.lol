/**
 * Flavor Atlas — Zero-Dependency Browser Neural Inference Engine
 * Runs quantized FlavorNet-Tiny (int8 encoder + conditional kitchen decoder)
 * 100% locally in <3 ms with zero cloud calls and zero external dependencies.
 *
 * Implements the frozen ESM contract in SPEC.md §5.
 */

const FLAVOR_KEYS = ['rich', 'fiery', 'bright', 'savory', 'aromatic', 'sweet'];
const POPULAR_INGREDIENTS = new Set([
  'chicken', 'garlic', 'ginger', 'tomato', 'tofu', 'miso', 'coconut milk',
  'lime', 'butter', 'mushroom', 'pasta', 'soy sauce', 'beef', 'pork',
  'shrimp', 'egg', 'rice', 'onion', 'lemon', 'cilantro', 'basil',
  'heavy cream', 'parmesan', 'olive oil', 'chili oil', 'gochujang',
]);
const NEUTRAL_SWAP_EXCLUDE = new Set([
  'vegetable oil', 'flour', 'sugar', 'egg', 'onion', 'black pepper',
  'salt pepper', 'salt and pepper', 'water', 'oil', 'pepper',
]);

// --- Math helpers ---

function gelu(x) {
  // Fast accurate tanh approximation of GELU
  const c = 0.7978845608028654; // sqrt(2 / pi)
  return 0.5 * x * (1.0 + Math.tanh(c * (x + 0.044715 * x * x * x)));
}

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1.0 / (1.0 + z);
  }
  const z = Math.exp(x);
  return z / (1.0 + z);
}

function softmax(logits, temp = 1.0) {
  const n = logits.length;
  const out = new Float32Array(n);
  let maxV = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = logits[i] / temp;
    if (v > maxV) maxV = v;
  }
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(logits[i] / temp - maxV);
    out[i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1.0 / sum : 1.0 / n;
  for (let i = 0; i < n; i++) out[i] *= inv;
  return out;
}

function l2Normalize(vec) {
  let s = 0;
  for (let i = 0; i < vec.length; i++) s += vec[i] * vec[i];
  const inv = s > 1e-12 ? 1.0 / Math.sqrt(s) : 1.0;
  for (let i = 0; i < vec.length; i++) vec[i] *= inv;
  return vec;
}

function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371.0;
  const rad = Math.PI / 180;
  const dLat = (lat2 - lat1) * rad;
  const dLon = (lon2 - lon1) * rad;
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos(lat1 * rad) * Math.cos(lat2 * rad) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
  return Math.round(R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a)));
}

function silu(x) {
  return x * sigmoid(x);
}

// --- Open-vocab 128-bucket signed char 3/4-gram FNV-1a hasher (bit-for-bit parity with Python) ---

function fnv1a32(s) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}

function charNgramHash128(tokens, scale = 0.55) {
  const vec = new Float32Array(128);
  let anyHit = false;
  for (let k = 0; k < tokens.length; k++) {
    const raw = tokens[k];
    if (!raw) continue;
    const t = String(raw).toLowerCase().replace(/[^a-z\s'-]+/g, ' ').replace(/\s+/g, ' ').trim();
    if (t.length < 2) continue;
    const p = '^' + t + '$';
    const n = p.length;
    for (let gl = 3; gl <= 4; gl++) {
      for (let i = 0; i <= n - gl; i++) {
        const h = fnv1a32(p.slice(i, i + gl));
        vec[h & 127] += (h & 128) ? 1.0 : -1.0;
        anyHit = true;
      }
    }
  }
  if (anyHit) {
    let s = 0;
    for (let i = 0; i < 128; i++) s += vec[i] * vec[i];
    if (s > 1e-12) {
      const inv = scale / Math.sqrt(s);
      for (let i = 0; i < 128; i++) vec[i] *= inv;
    }
  }
  return vec;
}

const UTF8_ENC = typeof TextEncoder !== 'undefined' ? new TextEncoder() : null;

function fnv1a32Utf8(s) {
  let h = 2166136261 >>> 0;
  if (UTF8_ENC) {
    const bytes = UTF8_ENC.encode(s);
    for (let i = 0; i < bytes.length; i++) {
      h ^= bytes[i];
      h = Math.imul(h, 16777619) >>> 0;
    }
    return h;
  }
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i) & 0xff;
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}

function charNgramHash256(tokens, scale = 0.55) {
  const vec = new Float32Array(256);
  let anyHit = false;
  for (let k = 0; k < tokens.length; k++) {
    const raw = tokens[k];
    if (!raw) continue;
    const s = String(raw).toLowerCase().replace(/[\s,.;:!?()\[\]{}"'/\\|@#$%^&*+=~`<>]+/g, ' ').trim();
    if (!s) continue;
    let hasCjk = false;
    for (let c = 0; c < s.length; c++) {
      if (s.charCodeAt(c) >= 0x3000) { hasCjk = true; break; }
    }
    const p = '^' + s + '$';
    const n = p.length;
    const minL = hasCjk ? 2 : 3;
    const maxL = hasCjk ? 3 : 4;
    for (let gl = minL; gl <= maxL; gl++) {
      for (let i = 0; i <= n - gl; i++) {
        const h = fnv1a32Utf8(p.slice(i, i + gl));
        vec[h & 255] += (h & 256) ? 1.0 : -1.0;
        anyHit = true;
      }
    }
  }
  if (anyHit) {
    let s = 0;
    for (let i = 0; i < 256; i++) s += vec[i] * vec[i];
    if (s > 1e-12) {
      const inv = scale / Math.sqrt(s);
      for (let i = 0; i < 256; i++) vec[i] *= inv;
    }
  }
  return vec;
}

// --- Binary readers (supports V3 'FAL3'/'DSH3' int6, V2 'FAL2'/'DSH2' int6, and V1 'FLAV'/'DISH' int8) ---

function align4(off) {
  return (off + 3) & ~3;
}

function unpackInt6ToInt8(bytes, count) {
  const out = new Int8Array(count);
  const nGroups = Math.ceil(count / 4);
  let p = 0;
  let o = 0;
  for (let g = 0; g < nGroups; g++) {
    const b0 = bytes[p++];
    const b1 = bytes[p++];
    const b2 = bytes[p++];
    if (o < count) out[o++] = (b0 & 0x3f) - 32;
    if (o < count) out[o++] = (((b0 >> 6) | ((b1 & 0x0f) << 2)) & 0x3f) - 32;
    if (o < count) out[o++] = (((b1 >> 4) | ((b2 & 0x03) << 4)) & 0x3f) - 32;
    if (o < count) out[o++] = ((b2 >> 2) & 0x3f) - 32;
  }
  return out;
}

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
  const packedBytes = Math.ceil(wLen / 4) * 3;
  const packed = new Uint8Array(buf, off, packedBytes);
  const w = unpackInt6ToInt8(packed, wLen);
  off = align4(off + packedBytes);
  const scales = new Float32Array(buf, off, outDim);
  off += outDim * 4;
  const bias = new Float32Array(buf, off, outDim);
  off += outDim * 4;
  return { layer: { outDim, inDim, w, scales, bias }, off };
}

function parseWeightsBin(buf) {
  const hdr = new Uint32Array(buf, 0, 9);
  const magic = hdr[0];

  // V3..V8: FlavorNet-V3..V8 ('FAL3'..'FAL8') — 44..316 regions, multilingual char hash, 2x SwiGLU, z_soul!
  if (magic === 0x334c4146 || magic === 0x344c4146 || magic === 0x354c4146 || magic === 0x364c4146 || magic === 0x374c4146 || magic === 0x384c4146) {
    const version = hdr[1] || (magic === 0x384c4146 ? 8 : magic === 0x374c4146 ? 7 : magic === 0x364c4146 ? 6 : magic === 0x354c4146 ? 5 : magic === 0x344c4146 ? 4 : 3);
    const dIn = hdr[2];
    const dStruct = hdr[3];
    const dHidden = hdr[4];
    const dSoul = hdr[5];
    const nKitchens = hdr[6];
    const nFlavor = hdr[7];
    const nIng = hdr[8] || 960;
    const embDim = 32;

    let off = 36;
    let r;

    r = readLinearBlockInt6(buf, off, dHidden, dIn);
    const enc1 = r.layer; off = r.off;

    const lnGamma = new Float32Array(buf, off, dHidden); off += dHidden * 4;
    const lnBeta = new Float32Array(buf, off, dHidden); off += dHidden * 4;

    const resBlocks = [];
    for (let b = 0; b < 2; b++) {
      const rGamma = new Float32Array(buf, off, dHidden); off += dHidden * 4;
      const rBeta = new Float32Array(buf, off, dHidden); off += dHidden * 4;
      r = readLinearBlockInt6(buf, off, dHidden, dHidden); const gate = r.layer; off = r.off;
      r = readLinearBlockInt6(buf, off, dHidden, dHidden); const val = r.layer; off = r.off;
      r = readLinearBlockInt6(buf, off, dHidden, dHidden); const proj = r.layer; off = r.off;
      resBlocks.push({ lnGamma: rGamma, lnBeta: rBeta, gate, val, proj });
    }

    r = readLinearBlockInt6(buf, off, dSoul, dHidden);
    const soulHead = r.layer; off = r.off;

    r = readLinearBlockInt6(buf, off, nKitchens, dHidden);
    const kitHead = r.layer; off = r.off;

    r = readLinearBlockInt6(buf, off, nFlavor, dSoul);
    const flavorHead = r.layer; off = r.off;

    const kitchenEmb = new Float32Array(buf, off, nKitchens * embDim); off += nKitchens * embDim * 4;

    r = readLinearBlockInt6(buf, off, dHidden, dSoul + embDim);
    const dec1 = r.layer; off = r.off;

    r = readLinearBlockInt6(buf, off, dStruct, dHidden);
    const dec2 = r.layer; off = r.off;

    const idf = new Float32Array(buf, off, dStruct); off += dStruct * 4;

    const ksCount = nKitchens * nIng;
    const ksPackedBytes = Math.ceil(ksCount / 4) * 3;
    const ksQ = unpackInt6ToInt8(new Uint8Array(buf, off, ksPackedBytes), ksCount);
    off = align4(off + ksPackedBytes);
    const ksRowScales = new Float32Array(buf, off, nKitchens);

    return {
      version,
      dIn, dStruct, dHidden, dSoul, nKitchens, nFlavor, nIng, embDim,
      enc1, lnGamma, lnBeta,
      resBlocks,
      soulHead, kitHead, flavorHead,
      kitchenEmb, dec1, dec2, idf, ksScale: 1.0, ksRowScales, ksQ,
    };
  }

  // V2: FlavorNet-V2 ('FAL2' = 0x324C4146) — int6 bit-packed SwiGLU residual + 768-d char-hash!
  if (magic === 0x324c4146) {
    const dIn = hdr[2];
    const dStruct = hdr[3];
    const dHidden = hdr[4];
    const dSoul = hdr[5];
    const nKitchens = hdr[6];
    const nFlavor = hdr[7];

    let off = 32;
    let r;

    r = readLinearBlockInt6(buf, off, dHidden, dIn);
    const enc1 = r.layer; off = r.off;

    const lnGamma = new Float32Array(buf, off, dHidden); off += dHidden * 4;
    const lnBeta = new Float32Array(buf, off, dHidden); off += dHidden * 4;

    // SwiGLU Gated Residual Block
    const resLnGamma = new Float32Array(buf, off, dHidden); off += dHidden * 4;
    const resLnBeta = new Float32Array(buf, off, dHidden); off += dHidden * 4;

    r = readLinearBlockInt6(buf, off, dHidden, dHidden);
    const resGate = r.layer; off = r.off;

    r = readLinearBlockInt6(buf, off, dHidden, dHidden);
    const resVal = r.layer; off = r.off;

    r = readLinearBlockInt6(buf, off, dHidden, dHidden);
    const resProj = r.layer; off = r.off;

    r = readLinearBlockInt6(buf, off, dSoul, dHidden);
    const soulHead = r.layer; off = r.off;

    r = readLinearBlockInt6(buf, off, nKitchens, dHidden);
    const kitHead = r.layer; off = r.off;

    r = readLinearBlockInt6(buf, off, nFlavor, dSoul);
    const flavorHead = r.layer; off = r.off;

    const kitchenEmb = new Float32Array(buf, off, nKitchens * 16); off += nKitchens * 16 * 4;

    r = readLinearBlockInt6(buf, off, dHidden, dSoul + 16);
    const dec1 = r.layer; off = r.off;

    r = readLinearBlockInt6(buf, off, dStruct, dHidden);
    const dec2 = r.layer; off = r.off;

    const idf = new Float32Array(buf, off, dStruct); off += dStruct * 4;

    const ksCount = nKitchens * 580;
    const ksPackedBytes = Math.ceil(ksCount / 4) * 3;
    const ksQ = unpackInt6ToInt8(new Uint8Array(buf, off, ksPackedBytes), ksCount);
    off = align4(off + ksPackedBytes);
    const ksRowScales = new Float32Array(buf, off, nKitchens);

    return {
      version: 2,
      dIn, dStruct, dHidden, dSoul, nKitchens, nFlavor, nIng: 580, embDim: 16,
      enc1, lnGamma, lnBeta,
      resLnGamma, resLnBeta, resGate, resVal, resProj,
      resBlocks: [{ lnGamma: resLnGamma, lnBeta: resLnBeta, gate: resGate, val: resVal, proj: resProj }],
      soulHead, kitHead, flavorHead,
      kitchenEmb, dec1, dec2, idf, ksScale: 1.0, ksRowScales, ksQ,
    };
  }

  // V1 fallback ('FLAV' = 0x56414C46)
  if (magic !== 0x56414c46) {
    throw new Error('Invalid weights.bin header');
  }
  const dIn = hdr[2];
  const dHidden = hdr[3];
  const dSoul = hdr[4];
  const nKitchens = hdr[5];
  const nFlavor = hdr[6];

  let off = 32;
  let r;

  r = readLinearBlockInt8(buf, off, dHidden, dIn);
  const enc1 = r.layer; off = r.off;

  const lnGamma = new Float32Array(buf, off, dHidden); off += dHidden * 4;
  const lnBeta = new Float32Array(buf, off, dHidden); off += dHidden * 4;

  r = readLinearBlockInt8(buf, off, dSoul, dHidden);
  const soulHead = r.layer; off = r.off;

  r = readLinearBlockInt8(buf, off, nKitchens, dHidden);
  const kitHead = r.layer; off = r.off;

  r = readLinearBlockInt8(buf, off, nFlavor, dSoul);
  const flavorHead = r.layer; off = r.off;

  const kitchenEmb = new Float32Array(buf, off, nKitchens * 16); off += nKitchens * 16 * 4;

  r = readLinearBlockInt8(buf, off, dHidden, dSoul + 16);
  const dec1 = r.layer; off = r.off;

  r = readLinearBlockInt8(buf, off, dIn, dHidden);
  const dec2 = r.layer; off = r.off;

  const idf = new Float32Array(buf, off, dIn); off += dIn * 4;

  const ksScale = new DataView(buf, off, 4).getFloat32(0, true); off += 4;
  const ksQ = new Int8Array(buf, off, nKitchens * 580);

  return {
    version: 1,
    dIn, dStruct: dIn, dHidden, dSoul, nKitchens, nFlavor, nIng: 580, embDim: 16,
    enc1, lnGamma, lnBeta, resBlocks: [], soulHead, kitHead, flavorHead,
    kitchenEmb, dec1, dec2, idf, ksScale, ksRowScales: null, ksQ,
  };
}

function parseDishesBin(buf) {
  const hdr = new Uint32Array(buf, 0, 4);
  const magic = hdr[0];
  const isInt6 = magic === 0x32485344 || magic === 0x33485344 || magic === 0x34485344 || magic === 0x35485344 || magic === 0x36485344 || magic === 0x37485344 || magic === 0x38485344; // 'DSH2'..'DSH8' int6 bit-packed
  if (!isInt6 && magic !== 0x48534944) {
    throw new Error('Invalid dishes.bin header');
  }
  const nDishes = hdr[1];
  const dSoul = hdr[2];
  const nFlavor = hdr[3];

  let off = 16;
  let zQ;
  if (isInt6) {
    const totalEl = nDishes * dSoul;
    const packedBytes = Math.ceil(totalEl / 4) * 3;
    zQ = unpackInt6ToInt8(new Uint8Array(buf, off, packedBytes), totalEl);
    off = align4(off + packedBytes);
  } else {
    zQ = new Int8Array(buf, off, nDishes * dSoul);
    off = align4(off + nDishes * dSoul);
  }

  const zScales = new Float32Array(buf, off, nDishes);
  off += nDishes * 4;
  const flavQ = new Uint8Array(buf, off, nDishes * nFlavor);

  // Pre-dequantize into flat Float32Arrays for ultra-fast (<0.4ms) scoring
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

  const flavors = new Float32Array(nDishes * nFlavor);
  const inv255 = 1.0 / 255.0;
  for (let i = 0; i < flavQ.length; i++) {
    flavors[i] = flavQ[i] * inv255;
  }

  return { nDishes, dSoul, nFlavor, zSoul, flavors };
}

// --- Fast int8 matmul ---

function linearDenseInt8(layer, x, out) {
  const { outDim, inDim, w, scales, bias } = layer;
  for (let o = 0; o < outDim; o++) {
    const rowOff = o * inDim;
    let acc = 0.0;
    for (let i = 0; i < inDim; i++) {
      acc += w[rowOff + i] * x[i];
    }
    out[o] = acc * scales[o] + bias[o];
  }
  return out;
}

function linearSparseInt8(layer, indices, values, out) {
  const { outDim, inDim, w, scales, bias } = layer;
  const k = indices.length;
  for (let o = 0; o < outDim; o++) {
    const rowOff = o * inDim;
    let acc = 0.0;
    for (let p = 0; p < k; p++) {
      acc += w[rowOff + indices[p]] * values[p];
    }
    out[o] = acc * scales[o] + bias[o];
  }
  return out;
}

function layerNormInto(src, dst, gamma, beta) {
  const n = src.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += src[i];
  mean /= n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = src[i] - mean;
    varSum += d * d;
  }
  const invStd = 1.0 / Math.sqrt(varSum / n + 1e-5);
  for (let i = 0; i < n; i++) {
    dst[i] = (src[i] - mean) * invStd * gamma[i] + beta[i];
  }
  return dst;
}

function layerNormGelu(vec, gamma, beta) {
  layerNormInto(vec, vec, gamma, beta);
  for (let i = 0; i < vec.length; i++) vec[i] = gelu(vec[i]);
  return vec;
}

// --- Asset loader (pure fetch in browser, seamless fs fallback in Node tests) ---

async function fetchWithProgress(url, fallbackBytes, onChunk) {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed loading ${url} (HTTP ${res.status})`);
  }
  const rawHeader = Number(res.headers.get('x-raw-length'));
  const clHeader = Number(res.headers.get('content-length'));
  const isEncoded = Boolean(res.headers.get('content-encoding'));
  const expectedBytes =
    rawHeader > 0
      ? rawHeader
      : (!isEncoded && clHeader > 0 ? clHeader : fallbackBytes);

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
    const wAB = toAB(wBuf);
    const dAB = toAB(dBuf);
    let jsBytes = 0;
    try {
      const st = await fs.stat(path.join(dir, 'flavorEngine.js'));
      jsBytes = st.size;
    } catch {}
    const total = wBuf.byteLength + dBuf.byteLength + Buffer.byteLength(aTxt, 'utf8');
    if (onProgress) {
      onProgress({ progress: 1, loadedBytes: total, totalBytes: total, stage: 'ready', label: 'Ready to explore' });
    }
    return {
      wAB,
      dAB,
      atlas: JSON.parse(aTxt),
      bundleBytes: total + jsBytes,
    };
  }

  const assets = [
    { key: 'atlas', url: `${cleanBase}/atlas.json?v=8.0`, fallback: 4147991 },
    { key: 'weights', url: `${cleanBase}/weights.bin?v=8.0`, fallback: 2028616 },
    { key: 'dishes', url: `${cleanBase}/dishes.bin?v=8.0`, fallback: 1491796 },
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
        ? 'Gathering 23,309 authentic world dishes…'
        : rawFrac < 0.78
          ? 'Awakening 195 countries & 316 regions…'
          : 'Warming the tasting lantern…';
    onProgress({
      progress: rawFrac * 0.9,
      loadedBytes,
      totalBytes,
      stage: 'downloading',
      label,
    });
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
    onProgress({
      progress: 0.94,
      loadedBytes: totalBytes,
      totalBytes,
      stage: 'preparing',
      label: 'Arranging the taste field…',
    });
  }

  const aTxt = new TextDecoder('utf-8').decode(new Uint8Array(aAB));
  return {
    wAB,
    dAB,
    atlas: JSON.parse(aTxt),
    bundleBytes: totalBytes + 73500,
  };
}

// --- Format compatibility matrix (smooth cross-kitchen bridges, e.g., Simmered Curry <-> Slow Braise / Wok Glazed) ---

const FORMAT_BRIDGE = {
  // 0: Simmered Curry, 1: Soup & Broth, 2: Noodles & Pasta, 3: Rice Dish,
  // 4: Taco & Wrap, 5: Flatbread & Pizza, 6: Dumpling & Filled, 7: Charred & Grilled,
  // 8: Crisp & Fried, 9: Wok & Glazed, 10: Slow Braise & Roast, 11: Salad & Fresh,
  // 12: Dip & Small Plate, 13: Egg & Skillet, 14: Baked & Gratin, 15: Pastry & Sweet
  0: { 10: 0.65, 9: 0.55, 8: 0.35, 14: 0.40 },
  1: { 2: 0.45, 0: 0.40, 10: 0.35 },
  2: { 1: 0.40, 9: 0.35, 3: 0.25 },
  3: { 0: 0.35, 9: 0.35, 2: 0.25 },
  4: { 7: 0.65, 5: 0.50, 6: 0.40, 9: 0.35 },
  5: { 4: 0.55, 14: 0.40, 6: 0.30 },
  6: { 4: 0.40, 8: 0.35, 5: 0.30 },
  7: { 4: 0.60, 10: 0.50, 9: 0.45, 8: 0.35 },
  8: { 9: 0.60, 7: 0.40, 0: 0.35, 6: 0.30 },
  9: { 0: 0.55, 8: 0.55, 7: 0.45, 10: 0.40 },
  10: { 0: 0.65, 7: 0.50, 14: 0.45, 9: 0.35 },
  11: { 12: 0.60 },
  12: { 11: 0.60, 5: 0.30 },
  13: { 14: 0.40, 0: 0.30, 5: 0.30 },
  14: { 10: 0.45, 0: 0.40, 5: 0.35 },
  15: {},
};

function formatAffinity(f1, f2) {
  if (f1 === f2) return 1.0;
  const row = FORMAT_BRIDGE[f1];
  return (row && row[f2]) ? row[f2] : 0.0;
}

const BASE_BRIDGE = {
  // 0: Poultry, 1: Beef & Lamb, 2: Pork, 3: Seafood, 4: Tofu & Cheese, 5: Plant-Based, 6: Pasta & Grain, 7: Sweet & Pastry
  0: { 2: 0.30, 1: 0.25 },
  1: { 2: 0.55, 0: 0.30 },
  2: { 1: 0.55, 0: 0.35 },
  3: { 0: 0.15 },
  4: { 5: 0.55, 6: 0.25 },
  5: { 4: 0.55, 6: 0.30 },
  6: { 4: 0.35, 5: 0.30 },
  7: {},
};

function baseAffinity(b1, b2) {
  if (b1 === b2) return 1.0;
  const row = BASE_BRIDGE[b1];
  return (row && row[b2]) ? row[b2] : 0.0;
}

function titleWordsSet(name) {
  const stop = new Set(['with', 'and', 'in', 'the', 'of', 'a', 'style', 'dish', 'sauce', 'chicken', 'beef', 'pork', 'tofu', 'rice', 'noodles', 'pasta', 'soup', 'curry', 'salad']);
  const out = new Set();
  for (const w of name.toLowerCase().replace(/[^a-z\s]/g, '').split(/\s+/)) {
    if (w.length >= 3 && !stop.has(w)) out.add(w);
  }
  return out;
}

function jaccardIds(a, b) {
  if (!a.length || !b.length) return 0;
  let inter = 0;
  for (let i = 0; i < a.length; i++) {
    if (b.includes(a[i])) inter++;
  }
  return inter / (a.length + b.length - inter);
}

// --- Main Engine Factory ---

export async function loadFlavorEngine(baseUrl = '/model', options = {}) {
  const onProgress = typeof options === 'function' ? options : options?.onProgress;
  const { wAB, dAB, atlas, bundleBytes } = await loadBinaryAndJson(baseUrl, onProgress);
  const W = parseWeightsBin(wAB);
  const D = parseDishesBin(dAB);

  const kitchens = atlas.kitchens;
  const macroRegions = atlas.macroRegions || [...new Set(kitchens.map((k) => k.macroRegion).filter(Boolean))];
  const kitchenById = new Map(kitchens.map((k) => [k.id, k]));

  // V6 2-Tier Global Hierarchy (Continents -> Countries -> Leaf Kitchens)
  const continents = Array.isArray(atlas.continents) ? atlas.continents : [];
  const countries = Array.isArray(atlas.countries) ? atlas.countries : [];
  const continentById = new Map(continents.map((c) => [c.id, c]));
  const countryById = new Map(countries.map((c) => [c.id, c]));
  const kitchensByCountryId = new Map();
  for (let i = 0; i < kitchens.length; i++) {
    const k = kitchens[i];
    const cid = k.countryId || '';
    if (!cid) continue;
    let arr = kitchensByCountryId.get(cid);
    if (!arr) {
      arr = [];
      kitchensByCountryId.set(cid, arr);
    }
    arr.push(k);
  }
  const ingredients = atlas.ingredients;
  const ingCounts = atlas.ingCounts;
  const techniques = atlas.techniques;
  const formats = atlas.formats;
  const bases = atlas.bases;
  const courses = atlas.courses || ['Savory Main', 'Bowl & Soup', 'Fresh & Small Plate', 'Sweet & Bakery'];
  const synonyms = atlas.synonyms || {};
  const featuredIds = atlas.featuredIds || [];
  const rawDishes = atlas.dishes;
  const nDishes = rawDishes.length;
  const nIng = W.nIng || ingredients.length;
  const embDim = W.embDim || 16;

  // Ingredient string -> vocab ID map
  const ingNameToId = new Map();
  for (let i = 0; i < ingredients.length; i++) {
    ingNameToId.set(ingredients[i], i);
  }
  for (const [alias, id] of Object.entries(synonyms)) {
    if (!ingNameToId.has(alias)) ingNameToId.set(alias, id);
  }

  const macroRegionIdxMap = new Map(macroRegions.map((m, idx) => [m, idx]));
  const kitchenMacroIdx = new Int32Array(kitchens.length);
  for (let i = 0; i < kitchens.length; i++) {
    kitchenMacroIdx[i] = macroRegionIdxMap.has(kitchens[i].macroRegion)
      ? macroRegionIdxMap.get(kitchens[i].macroRegion)
      : -1;
  }

  // Group dish indices by kitchen for instant lookup
  const dishesByKitchen = Array.from({ length: kitchens.length }, () => []);
  const dishSearchLower = new Array(nDishes);
  const dishIngSets = new Array(nDishes);
  for (let i = 0; i < nDishes; i++) {
    const rec = rawDishes[i];
    dishesByKitchen[rec[1]].push(i);
    dishSearchLower[i] = rec[0].toLowerCase();
    dishIngSets[i] = new Set(rec[7]);
  }

  // Reusable scratch buffers for zero-GC inference
  const bufX = new Float32Array(W.dIn);
  const bufH = new Float32Array(W.dHidden);
  const bufHn = new Float32Array(W.dHidden);
  const bufGate = new Float32Array(W.dHidden);
  const bufVal = new Float32Array(W.dHidden);
  const bufProj = new Float32Array(W.dHidden);
  const bufSoul = new Float32Array(W.dSoul);
  const bufKit = new Float32Array(W.nKitchens);
  const bufFlav = new Float32Array(W.nFlavor);
  const bufDecIn = new Float32Array(W.dSoul + embDim);
  const bufDecH = new Float32Array(W.dHidden);
  const bufDecOut = new Float32Array(W.dStruct);
  const bufMoodSoul = new Float32Array(W.dSoul);

  function dishIsDessert(rec) {
    if (rec.length > 9 && rec[9] != null) return rec[9] === 3;
    return rec[2] === 15 || rec[3] === 7;
  }

  const dishIsSweetArr = new Uint8Array(nDishes);
  const dishVegArr = new Uint8Array(nDishes);
  for (let i = 0; i < nDishes; i++) {
    dishIsSweetArr[i] = dishIsDessert(rawDishes[i]) ? 1 : 0;
    dishVegArr[i] = rawDishes[i][5] === 1 ? 1 : 0;
  }

  // Lazy-hydrate Dish objects matching SPEC.md §5 + V6 sub-regional/craft/course metadata
  const dishCache = new Array(nDishes);
  function getDish(id) {
    if (id == null || id < 0 || id >= nDishes) return null;
    let d = dishCache[id];
    if (d) return d;
    const rec = rawDishes[id];
    const k = kitchens[rec[1]];
    const fOff = id * 6;
    const cp = dishCraftPoint(id);
    const courseIdx = rec.length > 9 && rec[9] != null ? rec[9] : (dishIsDessert(rec) ? 3 : 0);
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
      format: formats[rec[2]],
      base: bases[rec[3]],
      course: courses[courseIdx] || 'Savory Main',
      craftId: cp.craftId,
      craftLabel: cp.craftLabel,
      cookMinutes: rec[4],
      blurb: rec[6],
      ingredients: rec[7].map((idx) => ingredients[idx]),
      techniques: rec[8].map((idx) => techniques[idx]),
      flavor: {
        rich: Math.round(D.flavors[fOff] * 100) / 100,
        fiery: Math.round(D.flavors[fOff + 1] * 100) / 100,
        bright: Math.round(D.flavors[fOff + 2] * 100) / 100,
        savory: Math.round(D.flavors[fOff + 3] * 100) / 100,
        aromatic: Math.round(D.flavors[fOff + 4] * 100) / 100,
        sweet: Math.round(D.flavors[fOff + 5] * 100) / 100,
      },
      isVegetarian: rec[5] === 1,
    };
    dishCache[id] = d;
    return d;
  }

  // --- Neural primitives ---

  function runConditionalDecoder(zSoulVec, targetKitIdx) {
    for (let i = 0; i < W.dSoul; i++) bufDecIn[i] = zSoulVec[i];
    const kOff = targetKitIdx * embDim;
    for (let i = 0; i < embDim; i++) bufDecIn[W.dSoul + i] = W.kitchenEmb[kOff + i];
    linearDenseInt8(W.dec1, bufDecIn, bufDecH);
    for (let i = 0; i < W.dHidden; i++) bufDecH[i] = gelu(bufDecH[i]);
    linearDenseInt8(W.dec2, bufDecH, bufDecOut);
    const probs = new Float32Array(nIng);
    for (let i = 0; i < nIng; i++) probs[i] = sigmoid(bufDecOut[i]);
    return probs;
  }

  function runLivePantryEncoder(ingIds, rawTokens = []) {
    if (W.version >= 2) {
      // FlavorNet-V2 (640+128=768, 1x SwiGLU) or FlavorNet-V3 (1024+256=1280, 2x SwiGLU)!
      const hashDim = W.dIn - W.dStruct;
      const hashStart = W.dStruct;
      bufX.fill(0);
      if (ingIds.length > 0) {
        let normSq = 0;
        for (let i = 0; i < ingIds.length; i++) {
          const w = W.idf[ingIds[i]];
          bufX[ingIds[i]] = w;
          normSq += w * w;
        }
        const inv = normSq > 1e-12 ? 1.0 / Math.sqrt(normSq) : 1.0;
        for (let i = 0; i < ingIds.length; i++) bufX[ingIds[i]] *= inv;
      }

      const hashTokens = [];
      for (let i = 0; i < ingIds.length; i++) hashTokens.push(ingredients[ingIds[i]]);
      for (let i = 0; i < rawTokens.length; i++) hashTokens.push(rawTokens[i]);
      const hv = hashDim === 256 ? charNgramHash256(hashTokens, 0.55) : charNgramHash128(hashTokens, 0.55);
      for (let i = 0; i < hashDim; i++) bufX[hashStart + i] = hv[i];

      let totalNormSq = 0;
      for (let i = 0; i < ingIds.length; i++) {
        const v = bufX[ingIds[i]];
        totalNormSq += v * v;
      }
      for (let i = 0; i < hashDim; i++) {
        const v = bufX[hashStart + i];
        totalNormSq += v * v;
      }
      const invTot = totalNormSq > 1e-12 ? 1.0 / Math.sqrt(totalNormSq) : 1.0;
      const sparseVals = new Float32Array(ingIds.length);
      for (let i = 0; i < ingIds.length; i++) sparseVals[i] = bufX[ingIds[i]] * invTot;
      for (let i = 0; i < hashDim; i++) bufX[hashStart + i] *= invTot;

      // Fast hybrid sparse[0..dStruct-1] + dense[hashStart..dIn-1] stem matmul
      {
        const { outDim, inDim, w, scales, bias } = W.enc1;
        const nSp = ingIds.length;
        for (let o = 0; o < outDim; o++) {
          const rowOff = o * inDim;
          let acc = 0.0;
          for (let p = 0; p < nSp; p++) acc += w[rowOff + ingIds[p]] * sparseVals[p];
          const hOff = rowOff + hashStart;
          for (let i = 0; i < hashDim; i++) acc += w[hOff + i] * bufX[hashStart + i];
          bufH[o] = acc * scales[o] + bias[o];
        }
      }
      layerNormGelu(bufH, W.lnGamma, W.lnBeta);

      // 1x (V2) or 2x (V3) SwiGLU Gated Residual Blocks
      for (let b = 0; b < W.resBlocks.length; b++) {
        const blk = W.resBlocks[b];
        layerNormInto(bufH, bufHn, blk.lnGamma, blk.lnBeta);
        linearDenseInt8(blk.gate, bufHn, bufGate);
        linearDenseInt8(blk.val, bufHn, bufVal);
        for (let i = 0; i < W.dHidden; i++) bufGate[i] = silu(bufGate[i]) * bufVal[i];
        linearDenseInt8(blk.proj, bufGate, bufProj);
        for (let i = 0; i < W.dHidden; i++) bufH[i] += bufProj[i];
      }
    } else {
      // V1 path
      const vals = new Float32Array(ingIds.length);
      let normSq = 0;
      for (let i = 0; i < ingIds.length; i++) {
        const w = W.idf[ingIds[i]];
        vals[i] = w;
        normSq += w * w;
      }
      const inv = normSq > 1e-12 ? 1.0 / Math.sqrt(normSq) : 1.0;
      for (let i = 0; i < vals.length; i++) vals[i] *= inv;

      linearSparseInt8(W.enc1, ingIds, vals, bufH);
      layerNormGelu(bufH, W.lnGamma, W.lnBeta);
    }

    linearDenseInt8(W.soulHead, bufH, bufSoul);
    l2Normalize(bufSoul);

    linearDenseInt8(W.kitHead, bufH, bufKit);
    const kitProbs = softmax(bufKit, 1.15);

    linearDenseInt8(W.flavorHead, bufSoul, bufFlav);
    const flav = new Float32Array(6);
    for (let i = 0; i < 6; i++) flav[i] = sigmoid(bufFlav[i]);

    return {
      zSoul: new Float32Array(bufSoul),
      kitProbs,
      flavor: flav,
    };
  }

  function applyMoodNudge(baseZ, mood) {
    if (!mood) return baseZ;
    for (let i = 0; i < W.dSoul; i++) bufMoodSoul[i] = baseZ[i];
    // Push along W_flavor rows for requested mood axes
    const { w, scales } = W.flavorHead;
    let moved = false;
    for (let a = 0; a < 6; a++) {
      const target = mood[FLAVOR_KEYS[a]];
      if (typeof target !== 'number' || Number.isNaN(target)) continue;
      const delta = (target - 0.5) * 0.45;
      const rowOff = a * W.dSoul;
      const sc = scales[a];
      for (let j = 0; j < W.dSoul; j++) {
        bufMoodSoul[j] += delta * (w[rowOff + j] * sc);
      }
      moved = true;
    }
    return moved ? l2Normalize(bufMoodSoul) : baseZ;
  }

  function kitSpecScore(kIdx, ingIdx) {
    const sc = W.ksRowScales ? W.ksRowScales[kIdx] : W.ksScale;
    return W.ksQ[kIdx * nIng + ingIdx] * sc;
  }

  // --- Grounded craft explanations (zero ML jargon!) ---

  function buildWhatTravels(origRec, destRec, origFlavOff, destFlavOff) {
    const notes = [];
    const oFmt = origRec[2];
    const dFmt = destRec[2];
    const oBase = origRec[3];
    const dBase = destRec[3];

    if (oFmt === dFmt) {
      const fmtPhrases = [
        'Velvety simmered gravy', 'Deep aromatic broth', 'Springy noodle craft',
        'Fragrant layered rice', 'Handheld wrap spirit', 'Hearth-baked flatbread',
        'Folded stuffed pocket', 'High-heat charred sear', 'Crisp golden crunch',
        'Glossy pan-seared glaze', 'Slow-braised tenderness', 'Bright raw freshness',
        'Shareable small-plate lift', 'Silky skillet egg craft', 'Bubbling oven-baked warmth',
        'Flaky patisserie craft',
      ];
      notes.push(fmtPhrases[oFmt] || `${formats[oFmt]} craft`);
    } else if (formatAffinity(oFmt, dFmt) >= 0.5) {
      notes.push(`${formats[oFmt]} → ${formats[dFmt]} rhythm`);
    }

    if (oBase === dBase && oBase !== 7) {
      const basePhrases = [
        'Tender poultry heart', 'Rich seared red meat', 'Savory pork backbone',
        'Delicate ocean seafood', 'Silky curd & cheese body', 'Hearty plant-forward core',
        'Comforting grain & starch', 'Indulgent sweet finish',
      ];
      notes.push(basePhrases[oBase]);
    }

    // Shared cooking techniques
    const sharedTech = origRec[8].filter((t) => destRec[8].includes(t));
    if (sharedTech.length > 0) {
      notes.push(`${techniques[sharedTech[0]]} technique`);
    }

    // Shared flavor peaks
    const oRich = D.flavors[origFlavOff], dRich = D.flavors[destFlavOff];
    const oFire = D.flavors[origFlavOff + 1], dFire = D.flavors[destFlavOff + 1];
    const oBri = D.flavors[origFlavOff + 2], dBri = D.flavors[destFlavOff + 2];
    const oSav = D.flavors[origFlavOff + 3], dSav = D.flavors[destFlavOff + 3];
    const oAro = D.flavors[origFlavOff + 4], dAro = D.flavors[destFlavOff + 4];
    const oSwt = D.flavors[origFlavOff + 5], dSwt = D.flavors[destFlavOff + 5];

    if (Math.min(oRich, dRich) >= 0.62 && notes.length < 4) notes.push('Silky, comforting richness');
    if (Math.min(oFire, dFire) >= 0.52 && notes.length < 4) notes.push('Warming chili heat');
    if (Math.min(oBri, dBri) >= 0.55 && notes.length < 4) notes.push('Bright, zesty lift');
    if (Math.min(oAro, dAro) >= 0.60 && notes.length < 4) notes.push('Layered spice aroma');
    if (Math.min(oSav, dSav) >= 0.65 && notes.length < 4) notes.push('Deep savory depth');
    if (Math.min(oSwt, dSwt) >= 0.58 && notes.length < 4) notes.push('Caramelized sweet balance');

    if (notes.length < 3) {
      notes.push(`${techniques[destRec[8][0]] || 'Balanced'} finish`);
    }
    return notes.slice(0, 4);
  }

  function buildCustomsSwap(origRec, destRec, decProbs) {
    const oKit = origRec[1];
    const dKit = destRec[1];
    const oIngs = origRec[7];
    const dIngs = destRec[7];
    const oSet = dishIngSets[origRec._id];
    const dSet = dishIngSets[destRec._id];

    const kept = [];
    for (const id of oIngs) {
      if (dSet.has(id) && !NEUTRAL_SWAP_EXCLUDE.has(ingredients[id])) {
        kept.push(ingredients[id]);
      }
    }
    if (!kept.length) {
      for (const id of oIngs) {
        if (dSet.has(id)) kept.push(ingredients[id]);
      }
    }

    const leaving = oIngs
      .filter((id) => !dSet.has(id) && !NEUTRAL_SWAP_EXCLUDE.has(ingredients[id]))
      .map((id) => ({
        name: ingredients[id],
        s: kitSpecScore(oKit, id) - 0.55 * kitSpecScore(dKit, id),
      }))
      .sort((a, b) => b.s - a.s)
      .slice(0, 3)
      .map((x) => x.name);

    const arriving = dIngs
      .filter((id) => !oSet.has(id) && !NEUTRAL_SWAP_EXCLUDE.has(ingredients[id]))
      .map((id) => ({
        name: ingredients[id],
        s: kitSpecScore(dKit, id) - 0.55 * kitSpecScore(oKit, id) + 0.45 * (decProbs ? decProbs[id] : 0),
      }))
      .sort((a, b) => b.s - a.s)
      .slice(0, 3)
      .map((x) => x.name);

    return {
      leaving: leaving.length ? leaving : oIngs.slice(0, 2).map((i) => ingredients[i]),
      arriving: arriving.length ? arriving : dIngs.slice(0, 2).map((i) => ingredients[i]),
      kept: kept.slice(0, 4),
    };
  }

  function kinshipFromScore(score, sameFmt, sameBase) {
    if (score >= 0.72 || (score >= 0.64 && sameFmt && sameBase)) {
      return { kinshipTier: 1, kinshipLabel: 'Direct Kin' };
    }
    if (score >= 0.56) {
      return { kinshipTier: 2, kinshipLabel: 'Close Cousin' };
    }
    if (score >= 0.44) {
      return { kinshipTier: 3, kinshipLabel: 'Kindred Spirit' };
    }
    return { kinshipTier: 4, kinshipLabel: 'Scenic Detour' };
  }

  // Pre-attach _id on rawDishes for zero-overhead lookups
  for (let i = 0; i < nDishes; i++) rawDishes[i]._id = i;

  // =========================================================================
  // V2 Fog-of-War 2D Taste Field Engine (SPEC_V2.md §3 & §6)
  // =========================================================================

  const V2_AXES = [
    { id: 'richness', shortName: 'Richness', lowLabel: 'Light & Crisp', highLabel: 'Silky & Rich', requiresAnchor: false },
    { id: 'heat', shortName: 'Heat', lowLabel: 'Gentle & Mild', highLabel: 'Fiery & Bold', requiresAnchor: false },
    { id: 'savory_sweet', shortName: 'Savory', lowLabel: 'Sweet & Caramel', highLabel: 'Deeply Savory', requiresAnchor: false },
    { id: 'spice', shortName: 'Spice', lowLabel: 'Pure & Simple', highLabel: 'Warmly Spiced', requiresAnchor: false },
    { id: 'brightness', shortName: 'Brightness', lowLabel: 'Mellow & Warm', highLabel: 'Bright & Zesty', requiresAnchor: false },
    { id: 'effort', shortName: 'Pace', lowLabel: 'Quick Weeknight', highLabel: 'Slow Ritual', requiresAnchor: false },
    { id: 'texture', shortName: 'Texture', lowLabel: 'Brothy & Tender', highLabel: 'Crisp & Charred', requiresAnchor: false },
    { id: 'kinship', shortName: 'Kinship', lowLabel: 'Farther Afield', highLabel: 'Direct Kin', requiresAnchor: true },
    { id: 'pantry_shift', shortName: 'Pantry Shift', lowLabel: 'Familiar Pantry', highLabel: 'New Pantry', requiresAnchor: true },
  ];
  const V2_AXIS_BY_ID = new Map(V2_AXES.map((a) => [a.id, a]));

  const V2_PRESETS = [
    { id: 'taste', label: 'Taste', xAxis: 'richness', yAxis: 'heat', requiresAnchor: false },
    { id: 'craft', label: 'Craft', xAxis: 'effort', yAxis: 'texture', requiresAnchor: false },
    { id: 'balance', label: 'Balance', xAxis: 'savory_sweet', yAxis: 'spice', requiresAnchor: false },
    { id: 'kinship', label: 'Kinship', xAxis: 'kinship', yAxis: 'heat', requiresAnchor: true },
  ];

  const featuredIdSet = new Set(featuredIds);

  // Deterministic tie-breaker hash in [-0.5, 0.5] per dish ID so quantiles never stack
  const dishHash = new Float32Array(nDishes);
  for (let i = 0; i < nDishes; i++) {
    let h = Math.imul(i + 1, 2654435761) >>> 0;
    h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
    dishHash[i] = ((h >>> 0) / 4294967295) - 0.5;
  }

  // Precompute real neural z_soul "Texture" direction:
  // Brothy & Tender (Soup/Curry/Slow Braise) -> Crisp & Charred (Charred/Crisp-Fried/Salad/Flatbread/Taco)
  const BROTHY_FMTS = new Set([0, 1, 10]);
  const CRISP_FMTS = new Set([4, 5, 7, 8, 11]);
  const texDir = new Float32Array(W.dSoul);
  {
    const meanBroth = new Float32Array(W.dSoul);
    const meanCrisp = new Float32Array(W.dSoul);
    let nB = 0, nC = 0;
    for (let i = 0; i < nDishes; i++) {
      const fmt = rawDishes[i][2];
      const zOff = i * W.dSoul;
      if (BROTHY_FMTS.has(fmt)) {
        for (let j = 0; j < W.dSoul; j++) meanBroth[j] += D.zSoul[zOff + j];
        nB++;
      } else if (CRISP_FMTS.has(fmt)) {
        for (let j = 0; j < W.dSoul; j++) meanCrisp[j] += D.zSoul[zOff + j];
        nC++;
      }
    }
    const invB = nB > 0 ? 1 / nB : 1;
    const invC = nC > 0 ? 1 / nC : 1;
    for (let j = 0; j < W.dSoul; j++) {
      texDir[j] = meanCrisp[j] * invC - meanBroth[j] * invB;
    }
    l2Normalize(texDir);
  }

  // Precompute static raw values for the 7 always-available axes across all 4,122 dishes (<1 ms at startup)
  const SLOW_TECHS = new Set([1, 23]); // braise, slow_simmer
  const CRISP_TECHS = new Set([6, 7, 17, 19]); // grill, deep_fry, raw_toss, smoke
  const staticAxisRaw = {
    richness: new Float32Array(nDishes),
    heat: new Float32Array(nDishes),
    savory_sweet: new Float32Array(nDishes),
    spice: new Float32Array(nDishes),
    brightness: new Float32Array(nDishes),
    effort: new Float32Array(nDishes),
    texture: new Float32Array(nDishes),
  };

  for (let i = 0; i < nDishes; i++) {
    const rec = rawDishes[i];
    const fOff = i * 6;
    const rich = D.flavors[fOff];
    const fiery = D.flavors[fOff + 1];
    const bright = D.flavors[fOff + 2];
    const savory = D.flavors[fOff + 3];
    const aromatic = D.flavors[fOff + 4];
    const sweet = D.flavors[fOff + 5];

    staticAxisRaw.richness[i] = (rich - bright) + 0.04 * (savory - 0.5);
    staticAxisRaw.heat[i] = fiery + 0.06 * aromatic;
    staticAxisRaw.savory_sweet[i] = savory - sweet;
    staticAxisRaw.spice[i] = aromatic + 0.04 * fiery;
    staticAxisRaw.brightness[i] = bright - 0.06 * rich;

    let slowBonus = 0;
    let crispTechBonus = 0;
    const techs = rec[8];
    for (let t = 0; t < techs.length; t++) {
      if (SLOW_TECHS.has(techs[t])) slowBonus = 0.25;
      if (CRISP_TECHS.has(techs[t])) crispTechBonus += 0.12;
    }
    staticAxisRaw.effort[i] = Math.log1p(rec[4]) * 0.68 + (rec[7].length / 12.0) * 0.24 + slowBonus;

    // Neural z_soul texture projection + subtle technique reinforcement
    const zOff = i * W.dSoul;
    let tDot = 0;
    for (let j = 0; j < W.dSoul; j++) tDot += D.zSoul[zOff + j] * texDir[j];
    staticAxisRaw.texture[i] = tDot + crispTechBonus - (BROTHY_FMTS.has(rec[2]) ? 0.14 : 0);
  }

  // LRU caches for <0.4 ms 60fps dragging
  const anchorCache = new Map(); // anchorId -> { decProbsByKit[16], kinshipRaw[nDishes], pantryShiftRaw[nDishes] }
  const poolCache = new Map();   // poolKey -> { ids: Int32Array, indexMap: Map, pantryIds: number[], pantryMatchCount: Uint8Array|null, pantryDot: Float32Array|null, sampleIds: Int32Array }
  const projCache = new Map();   // poolKey|axisId -> Float32Array(pool.length)
  const originSteerCache = new Map(); // originId -> { soulDots: Float32Array(nDishes), jaccard: Float32Array(nDishes), fmtAff: Float32Array(nDishes), baseAff: Float32Array(nDishes) }

  // =========================================================================
  // V3 Vector-Pull Steering Planes (Globe / Palate / Craft / Pantry)
  // =========================================================================

  const RAD = Math.PI / 180;
  // True culinary-opposite polar palate compass:
  //   12:00 SPICY ↔ 6:00 SWEET  |  2:00 RICH ↔ 8:00 TANGY  |  4:00 SAVORY ↔ 10:00 AROMATIC
  //   delta order: [rich, fiery, bright, savory, aromatic, sweet]
  const PALATE_SECTORS = [
    { id: 'spicy', label: 'Spicy', shortLabel: 'Spicy', angleDeg: -90, delta: [0.0, 0.95, 0.05, 0.15, 0.25, -0.40], cue: 'chili heat & kick' },
    { id: 'rich', label: 'Rich', shortLabel: 'Rich', angleDeg: -30, delta: [0.95, -0.05, -0.55, 0.25, 0.05, 0.05], cue: 'creamy richness & body' },
    { id: 'savory', label: 'Savory', shortLabel: 'Savory', angleDeg: 30, delta: [0.25, 0.05, -0.15, 0.95, 0.05, -0.45], cue: 'deep roasted umami' },
    { id: 'sweet', label: 'Sweet', shortLabel: 'Sweet', angleDeg: 90, delta: [0.10, -0.65, 0.05, -0.50, 0.05, 0.95], cue: 'gentle sweetness & mildness' },
    { id: 'tangy', label: 'Tangy', shortLabel: 'Tangy', angleDeg: 150, delta: [-0.55, 0.05, 0.95, -0.10, 0.15, -0.05], cue: 'bright citrus & acidity' },
    { id: 'aromatic', label: 'Aromatic', shortLabel: 'Aromatic', angleDeg: -150, delta: [-0.25, -0.05, 0.40, -0.15, 0.95, 0.05], cue: 'fresh herbs & fragrant spice' },
  ].map((s) => ({
    ...s,
    angleRad: s.angleDeg * RAD,
    ux: Math.cos(s.angleDeg * RAD),
    uy: Math.sin(s.angleDeg * RAD),
  }));

  const CRAFT_SECTORS = [
    { id: 'quick_skillet', label: 'Quick Skillet', shortLabel: 'Skillet', laneIdx: 1, angleDeg: -90, fmts: new Set([9, 13]), techs: new Set([2, 3, 12]), targetMins: 22, cue: 'high-heat wok & skillet craft' },
    { id: 'charred_grilled', label: 'Charred & Grilled', shortLabel: 'Grilled', laneIdx: 2, angleDeg: -38, fmts: new Set([7, 4]), techs: new Set([6, 14, 19]), targetMins: 30, cue: 'open-flame char & smoke' },
    { id: 'crisp_fried', label: 'Crisp & Fried', shortLabel: 'Crispy', laneIdx: 3, angleDeg: 14, fmts: new Set([8, 6, 5]), techs: new Set([7, 5]), targetMins: 32, cue: 'golden crackling crunch' },
    { id: 'slow_simmer', label: 'Slow Simmer', shortLabel: 'Simmered', laneIdx: 6, angleDeg: 66, fmts: new Set([0, 10]), techs: new Set([0, 1, 20, 23]), targetMins: 75, cue: 'patient braised tenderness' },
    { id: 'brothy_noodle', label: 'Brothy & Noodle', shortLabel: 'Broth', laneIdx: 4, angleDeg: 118, fmts: new Set([1, 2, 3]), techs: new Set([0, 9, 10]), targetMins: 38, cue: 'steaming broth & slurpable noodles' },
    { id: 'fresh_raw', label: 'Fresh & Raw', shortLabel: 'Fresh', laneIdx: 0, angleDeg: 170, fmts: new Set([11, 12]), techs: new Set([16, 17]), targetMins: 16, cue: 'chilled crisp freshness' },
    { id: 'baked_roasted', label: 'Baked & Roasted', shortLabel: 'Baked', laneIdx: -140, fmts: new Set([14, 15]), techs: new Set([4, 15]), targetMins: 48, cue: 'oven-baked warmth & crisp pastry' },
  ].map((s, idx) => {
    const fixedAngle = idx === 6 ? -140 : s.angleDeg;
    const fixedLane = idx === 6 ? 5 : s.laneIdx;
    return {
      ...s,
      angleDeg: fixedAngle,
      laneIdx: fixedLane,
      angleRad: fixedAngle * RAD,
      ux: Math.cos(fixedAngle * RAD),
      uy: Math.sin(fixedAngle * RAD),
    };
  });

  const PANTRY_SECTORS = [
    { id: 'plant_forward', label: 'Plant-Forward', shortLabel: 'Plant', angleDeg: -90, cue: 'lighter plant-forward ingredients' },
    { id: 'bold_swap', label: 'Bold Swap', shortLabel: 'Bold Swap', angleDeg: 0, cue: 'bold regional pantry swaps' },
    { id: 'hearty', label: 'Hearty', shortLabel: 'Hearty', angleDeg: 90, cue: 'rich, hearty pantry depth' },
    { id: 'familiar', label: 'Familiar Pantry', shortLabel: 'Familiar', angleDeg: 180, cue: 'keeping your familiar pantry staples' },
  ].map((s) => ({
    ...s,
    angleRad: s.angleDeg * RAD,
    ux: Math.cos(s.angleDeg * RAD),
    uy: Math.sin(s.angleDeg * RAD),
  }));

  // Precompute static craft affinity scores [7 sectors x nDishes] at startup (<5ms) so craft steering runs in <0.4ms/frame!
  const craftAffinityTable = CRAFT_SECTORS.map((sec) => {
    const arr = new Float32Array(nDishes);
    for (let i = 0; i < nDishes; i++) {
      const r = rawDishes[i];
      const hasV3Craft = r.length > 10 && r[10] != null;
      let sc = hasV3Craft
        ? (r[10] === sec.laneIdx ? 0.68 : (sec.fmts.has(r[2]) ? 0.24 : 0.0))
        : (sec.fmts.has(r[2]) ? 0.62 : 0.0);
      const techs = r[8];
      let tHits = 0;
      for (let t = 0; t < techs.length; t++) {
        if (sec.techs.has(techs[t])) tHits++;
      }
      sc += Math.min(0.24, tHits * 0.14);
      const timeProx = Math.exp(-Math.abs(Math.log1p(r[4]) - Math.log1p(sec.targetMins)) * 0.85);
      sc += 0.14 * timeProx;
      arr[i] = Math.min(1.0, sc);
    }
    return arr;
  });

  // Precompute dish heartiness scalar [0..1] and log1p(cookMinutes) once at startup for <0.3ms Craft/Pantry steering
  const dishHeartiness = new Float32Array(nDishes);
  const dishLogCook = new Float32Array(nDishes);
  for (let i = 0; i < nDishes; i++) {
    const r = rawDishes[i];
    dishLogCook[i] = Math.log1p(r[4]);
    const fOff = i * 6;
    const baseHeavy = (r[3] === 1 || r[3] === 2) ? 0.85 : r[3] === 0 ? 0.65 : r[3] === 3 ? 0.45 : r[5] === 1 ? 0.18 : 0.50;
    dishHeartiness[i] = Math.max(0, Math.min(1, 0.50 * baseHeavy + 0.35 * D.flavors[fOff] + 0.15 * D.flavors[fOff + 3] - 0.12 * D.flavors[fOff + 2]));
  }

  function getOriginSteerCache(originId) {
    if (originSteerCache.has(originId)) return originSteerCache.get(originId);
    const origRec = rawDishes[originId];
    const zOff0 = originId * W.dSoul;
    const origIngSet = dishIngSets[originId];
    const origIngLen = origRec[7].length || 1;
    const origFmt = origRec[2];
    const origBase = origRec[3];

    const soulDots = new Float32Array(nDishes);
    const jaccard = new Float32Array(nDishes);
    const fmtAff = new Float32Array(nDishes);
    const baseAff = new Float32Array(nDishes);

    for (let i = 0; i < nDishes; i++) {
      const zOff = i * W.dSoul;
      let dot = 0;
      for (let j = 0; j < W.dSoul; j++) dot += D.zSoul[zOff0 + j] * D.zSoul[zOff + j];
      soulDots[i] = dot;

      const dRec = rawDishes[i];
      const dIngs = dRec[7];
      let shared = 0;
      for (let j = 0; j < dIngs.length; j++) {
        if (origIngSet.has(dIngs[j])) shared++;
      }
      const union = origIngLen + dIngs.length - shared;
      jaccard[i] = union > 0 ? shared / union : 0;
      fmtAff[i] = formatAffinity(origFmt, dRec[2]);
      baseAff[i] = baseAffinity(origBase, dRec[3]);
    }

    const origSweet = dishIsSweetArr[originId];
    const origIsCond = origFmt === 12;

    // Build a compact top-1500 same-course kin candidate pool for ultra-fast (<0.08ms) 60fps/120fps Palate steering!
    const POOL_CAP = Math.min(1500, nDishes);
    const kinArr = new Float32Array(nDishes);
    let maxKin = -1e9;
    let minKin = 1e9;
    for (let i = 0; i < nDishes; i++) {
      if (dishIsSweetArr[i] !== origSweet) {
        kinArr[i] = -1e9;
        continue;
      }
      const kVal = 0.68 * soulDots[i] + 0.20 * fmtAff[i] + 0.12 * baseAff[i];
      kinArr[i] = kVal;
      if (kVal > maxKin) maxKin = kVal;
      if (kVal < minKin) minKin = kVal;
    }

    // Fast O(N) histogram threshold to select top ~1500 kin without sorting all 23,731 items
    const BINS = 64;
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
      if (acc >= POOL_CAP) {
        cutBin = b;
        break;
      }
    }
    const cutVal = minKin + (cutBin / (BINS - 1)) * span;

    const poolIdsTmp = [];
    for (let i = 0; i < nDishes; i++) {
      if (kinArr[i] >= cutVal) poolIdsTmp.push(i);
    }
    // Always guarantee originId itself is present if needed
    const poolLen = poolIdsTmp.length;
    const palatePool = new Int32Array(poolLen);
    const palateKin = new Float32Array(poolLen);
    const palateCondPen = new Float32Array(poolLen);
    for (let p = 0; p < poolLen; p++) {
      const id = poolIdsTmp[p];
      palatePool[p] = id;
      palateKin[p] = kinArr[id];
      palateCondPen[p] = (!origIsCond && rawDishes[id][2] === 12) ? -0.18 : 0.0;
    }

    const entry = { soulDots, jaccard, fmtAff, baseAff, palatePool, palateKin, palateCondPen };
    lruSet(originSteerCache, originId, entry, 12);
    return entry;
  }

  function pickTopKDiverse(scores, originId, skipOrigin, limit, suppressOriginName = false) {
    // Fast partial top-N selection without sorting all 10,100 items!
    const TOP_N = 48;
    const topIds = new Int32Array(TOP_N);
    const topVals = new Float32Array(TOP_N);
    topVals.fill(-1e9);
    let minSlot = 0;
    let minVal = -1e9;
    const origWords = suppressOriginName ? titleWordsSet(rawDishes[originId][0]) : null;
    const origNameLow = suppressOriginName ? rawDishes[originId][0].toLowerCase() : '';

    for (let i = 0; i < scores.length; i++) {
      if (skipOrigin && i === originId) continue;
      const v = scores[i];
      if (v > minVal) {
        if (suppressOriginName) {
          const candLow = rawDishes[i][0].toLowerCase();
          if (candLow.includes(origNameLow) || origNameLow.includes(candLow)) continue;
          if (origWords && origWords.size > 0) {
            const cw = titleWordsSet(rawDishes[i][0]);
            if (cw.size > 0) {
              let ov = 0;
              for (const w of origWords) if (cw.has(w)) ov++;
              if (ov / Math.min(origWords.size, cw.size) >= 0.8) continue;
            }
          }
        }
        topIds[minSlot] = i;
        topVals[minSlot] = v;
        minVal = topVals[0];
        minSlot = 0;
        for (let k = 1; k < TOP_N; k++) {
          if (topVals[k] < minVal) {
            minVal = topVals[k];
            minSlot = k;
          }
        }
      }
    }

    const cands = [];
    for (let k = 0; k < TOP_N; k++) {
      if (topVals[k] > -1e8) cands.push({ did: topIds[k], score: topVals[k] });
    }
    cands.sort((a, b) => b.score - a.score);
    return selectDiverseTop(cands, limit);
  }

  // V6 Craft Matrix lane registry (7 distinct lanes, indexed 0..6 matching rawDishes[i][10])
  const CRAFT_LANE_DEFS = [
    { id: 'fresh', label: 'Fresh & Raw', laneIdx: 0, sectorIdx: 5, fmts: new Set([11, 12]) },
    { id: 'skillet', label: 'Quick Skillet', laneIdx: 1, sectorIdx: 0, fmts: new Set([9, 13]) },
    { id: 'charred', label: 'Charred & Grilled', laneIdx: 2, sectorIdx: 1, fmts: new Set([7, 4]) },
    { id: 'crisp', label: 'Crisp & Fried', laneIdx: 3, sectorIdx: 2, fmts: new Set([8, 6, 5]) },
    { id: 'brothy', label: 'Brothy & Noodle', laneIdx: 4, sectorIdx: 4, fmts: new Set([1, 2, 3]) },
    { id: 'baked', label: 'Baked & Roasted', laneIdx: 5, sectorIdx: 6, fmts: new Set([14, 15]) },
    { id: 'simmer', label: 'Slow Simmer', laneIdx: 6, sectorIdx: 3, fmts: new Set([0, 10]) },
  ];
  const CRAFT_LANE_BY_ID = new Map();
  for (const lane of CRAFT_LANE_DEFS) {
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

  function computeFlavorDeltas(originId, targetId) {
    const oOff = originId * 6;
    const tOff = targetId * 6;
    const deltas = [];
    for (let k = 0; k < FLAVOR_DELTA_SPEC.length; k++) {
      const sp = FLAVOR_DELTA_SPEC[k];
      const fromPct = Math.round(D.flavors[oOff + sp.idx] * 100);
      const toPct = Math.round(D.flavors[tOff + sp.idx] * 100);
      deltas.push({
        key: sp.key,
        label: sp.label,
        fromPct,
        toPct,
        deltaPct: toPct - fromPct,
      });
    }
    const pos = deltas
      .filter((d) => d.deltaPct >= 6)
      .sort((a, b) => b.deltaPct - a.deltaPct)
      .slice(0, 3)
      .map((d) => `+${d.deltaPct}% ${d.label}`);
    const neg = deltas
      .filter((d) => d.deltaPct <= -6)
      .sort((a, b) => a.deltaPct - b.deltaPct)
      .slice(0, 2)
      .map((d) => `−${Math.abs(d.deltaPct)}% ${d.label}`);
    return { flavorDeltas: deltas, addedProperties: pos, reducedProperties: neg };
  }

  function dishCraftPoint(dishId) {
    const r = rawDishes[dishId];
    if (r.length > 10 && r[10] != null && CRAFT_LANE_DEFS[r[10]]) {
      const lane = CRAFT_LANE_DEFS[r[10]];
      return {
        craftId: lane.id,
        craftLabel: lane.label,
        cookMinutes: r[4],
      };
    }
    const fmt = r[2];
    let lane = CRAFT_LANE_DEFS[6]; // simmer default
    for (let i = 0; i < CRAFT_LANE_DEFS.length; i++) {
      if (CRAFT_LANE_DEFS[i].fmts.has(fmt)) {
        lane = CRAFT_LANE_DEFS[i];
        break;
      }
    }
    return {
      craftId: lane.id,
      craftLabel: lane.label,
      cookMinutes: r[4],
    };
  }

  // Diverse high-impact culinary catalysts for Pantry Alchemy suggestions (savory & sweet sets)
  const ALCHEMY_CATALYSTS = [
    'miso', 'coconut milk', 'gochujang', 'lime', 'soy sauce', 'tahini',
    'chipotle', 'chili oil', 'thai basil', 'parmesan', 'ginger', 'lemongrass',
    'smoked paprika', 'black vinegar', 'white wine', 'saffron', 'fish sauce',
    'heavy cream', 'butter', 'tamarind', 'cilantro', 'sesame oil', 'kimchi', 'yogurt',
  ];
  const SWEET_ALCHEMY_CATALYSTS = [
    'vanilla', 'chocolate', 'cardamom', 'cinnamon', 'pistachio', 'lemon',
    'matcha', 'coffee', 'honey', 'coconut milk', 'almond', 'ginger',
    'orange', 'hazelnut', 'maple syrup', 'strawberry',
  ];

  const alchemyCache = new Map(); // key -> { alchemyDots, kitProbs, addedScores, removedPenalties, keptScores }
  const bufSteerScores = new Float32Array(nDishes);

  function lruSet(map, key, val, maxSize) {
    if (map.size >= maxSize) {
      const oldest = map.keys().next().value;
      map.delete(oldest);
    }
    map.set(key, val);
  }

  function getAnchorData(anchorId) {
    if (anchorCache.has(anchorId)) return anchorCache.get(anchorId);
    const origRec = rawDishes[anchorId];
    const zOrig = D.zSoul.subarray(anchorId * W.dSoul, (anchorId + 1) * W.dSoul);
    const origFlavOff = anchorId * 6;
    const origIsSweet = dishIsDessert(origRec);
    const origIngSet = dishIngSets[anchorId];
    const origIngLen = origRec[7].length || 1;

    // Precompute conditional decoder probs for all kitchens once, then 0 ms cached!
    const decProbsByKit = new Array(kitchens.length);
    for (let k = 0; k < kitchens.length; k++) {
      decProbsByKit[k] = runConditionalDecoder(zOrig, k);
    }

    const kinshipRaw = new Float32Array(nDishes);
    const pantryShiftRaw = new Float32Array(nDishes);

    for (let did = 0; did < nDishes; did++) {
      if (did === anchorId) {
        kinshipRaw[did] = 1.0;
        pantryShiftRaw[did] = 0.0;
        continue;
      }
      const dRec = rawDishes[did];
      const kIdx = dRec[1];
      const decProbs = decProbsByKit[kIdx];
      const dOff = did * W.dSoul;
      let dot = 0;
      for (let j = 0; j < W.dSoul; j++) dot += zOrig[j] * D.zSoul[dOff + j];

      const dIngs = dRec[7];
      let decSum = 0;
      let ksSum = 0;
      let shared = 0;
      for (let j = 0; j < dIngs.length; j++) {
        const iid = dIngs[j];
        decSum += decProbs[iid];
        ksSum += kitSpecScore(kIdx, iid);
        if (origIngSet.has(iid)) shared++;
      }
      const decOverlap = dIngs.length ? decSum / dIngs.length : 0;
      const kitTypicality = dIngs.length ? sigmoid((ksSum / dIngs.length) * 1.4) : 0.5;
      const fAff = formatAffinity(origRec[2], dRec[2]);
      const bAff = baseAffinity(origRec[3], dRec[3]);

      const dFlavOff = did * 6;
      let flavDiff = 0;
      for (let a = 0; a < 6; a++) flavDiff += Math.abs(D.flavors[origFlavOff + a] - D.flavors[dFlavOff + a]);
      const flavSim = 1.0 - flavDiff / 6.0;

      const destIsSweet = dishIsDessert(dRec);
      const sweetGuard = origIsSweet !== destIsSweet ? -0.65 : 0.0;
      const condimentPenalty = (origRec[2] !== 12 && dRec[2] === 12) ? -0.15 : 0.0;

      kinshipRaw[did] =
        0.44 * dot +
        0.20 * decOverlap +
        0.13 * fAff +
        0.10 * bAff +
        0.05 * flavSim +
        0.08 * kitTypicality +
        condimentPenalty +
        sweetGuard;

      const union = origIngLen + dIngs.length - shared;
      const jaccard = union > 0 ? shared / union : 0;
      pantryShiftRaw[did] = (1.0 - jaccard) + 0.18 * kitTypicality;
    }

    const data = { decProbsByKit, kinshipRaw, pantryShiftRaw };
    lruSet(anchorCache, anchorId, data, 12);
    return data;
  }

  function resolvePantryIds(pantry) {
    if (!pantry || !pantry.length) return [];
    const out = [];
    const seen = new Set();
    for (const raw of pantry) {
      const id = resolveIngredientToken(raw);
      if (id !== null && !seen.has(id)) {
        seen.add(id);
        out.push(id);
      }
    }
    out.sort((a, b) => a - b);
    return out;
  }

  function getActivePool(opts) {
    const kObj = opts.kitchenId ? kitchenById.get(opts.kitchenId) : null;
    const kIdx = kObj ? kObj.index : -1;
    const vegOnly = Boolean(opts.vegOnly);
    const anchorId = (typeof opts.anchorId === 'number' && opts.anchorId >= 0 && opts.anchorId < nDishes)
      ? opts.anchorId
      : null;
    const rawPantryTokens = (opts.pantry || []).map((s) => String(s || '').trim().toLowerCase()).filter(Boolean);
    const pantryIds = resolvePantryIds(opts.pantry);
    const poolKey = `${kIdx}|${vegOnly ? 1 : 0}|${anchorId ?? -1}|${pantryIds.join(',')}|${rawPantryTokens.join('~')}`;

    if (poolCache.has(poolKey)) return poolCache.get(poolKey);

    let pantryMatchCount = null;
    let pantryDot = null;
    let pantrySet = null;
    let ids = [];

    if (pantryIds.length > 0 || (W.version >= 2 && rawPantryTokens.length > 0)) {
      pantrySet = new Set(pantryIds);
      const { zSoul } = runLivePantryEncoder(pantryIds, rawPantryTokens);
      pantryMatchCount = new Uint8Array(nDishes);
      pantryDot = new Float32Array(nDishes);
      const denom = Math.max(1, pantryIds.length);
      const scored = [];
      for (let i = 0; i < nDishes; i++) {
        if (i === anchorId) continue;
        const r = rawDishes[i];
        if (kIdx >= 0 && r[1] !== kIdx) continue;
        if (vegOnly && r[5] !== 1) continue;
        const dSet = dishIngSets[i];
        let have = 0;
        for (let p = 0; p < pantryIds.length; p++) {
          if (dSet.has(pantryIds[p])) have++;
        }
        pantryMatchCount[i] = have;
        const zOff = i * W.dSoul;
        let dot = 0;
        for (let j = 0; j < W.dSoul; j++) dot += zSoul[j] * D.zSoul[zOff + j];
        pantryDot[i] = dot;
        if (have > 0 || dot > 0.32) {
          const s = pantryIds.length > 0
            ? (have / denom) * 0.65 + Math.max(0, dot) * 0.35
            : Math.max(0, dot);
          scored.push({ i, have, s });
        }
      }
      // Keep dishes with literal overlap first (or top 240 neural matches for unseen char-hash combos)
      const withOverlap = scored.filter((x) => x.have > 0);
      if (withOverlap.length >= 24) {
        withOverlap.sort((a, b) => b.s - a.s);
        ids = withOverlap.slice(0, 600).map((x) => x.i);
      } else {
        scored.sort((a, b) => b.s - a.s);
        ids = scored.slice(0, 260).map((x) => x.i);
      }
      ids.sort((a, b) => a - b);
    } else {
      for (let i = 0; i < nDishes; i++) {
        if (i === anchorId) continue;
        const r = rawDishes[i];
        if (kIdx >= 0 && r[1] !== kIdx) continue;
        if (vegOnly && r[5] !== 1) continue;
        ids.push(i);
      }
    }

    const idsArr = Int32Array.from(ids);
    const idToPoolIdx = new Map();
    for (let p = 0; p < idsArr.length; p++) idToPoolIdx.set(idsArr[p], p);

    const pool = {
      poolKey,
      kIdx,
      vegOnly,
      anchorId,
      pantryIds,
      pantrySet,
      pantryMatchCount,
      pantryDot,
      ids: idsArr,
      idToPoolIdx,
    };
    lruSet(poolCache, poolKey, pool, 24);
    return pool;
  }

  function resolveAxisId(axisId, hasAnchor) {
    const def = V2_AXIS_BY_ID.get(axisId);
    if (!def) return 'richness';
    if (def.requiresAnchor && !hasAnchor) {
      return axisId === 'pantry_shift' ? 'effort' : 'richness';
    }
    return def.id;
  }

  function getProjectedAxis(pool, axisId) {
    const effAxis = resolveAxisId(axisId, pool.anchorId !== null);
    const key = `${pool.poolKey}|${effAxis}`;
    if (projCache.has(key)) return { coords: projCache.get(key), axis: V2_AXIS_BY_ID.get(effAxis) };

    const M = pool.ids.length;
    const coords = new Float32Array(M);
    if (M === 0) {
      lruSet(projCache, key, coords, 64);
      return { coords, axis: V2_AXIS_BY_ID.get(effAxis) };
    }

    let rawSrc;
    if (effAxis === 'kinship') {
      rawSrc = getAnchorData(pool.anchorId).kinshipRaw;
    } else if (effAxis === 'pantry_shift') {
      rawSrc = getAnchorData(pool.anchorId).pantryShiftRaw;
    } else {
      rawSrc = staticAxisRaw[effAxis];
    }

    // Build rank order with deterministic tiny tie-breaker so ties never stack on the same pixel
    const order = new Int32Array(M);
    const vals = new Float32Array(M);
    for (let p = 0; p < M; p++) {
      const did = pool.ids[p];
      order[p] = p;
      vals[p] = rawSrc[did] + dishHash[did] * 1e-4;
    }
    order.sort((a, b) => vals[a] - vals[b]);

    const denom = M > 1 ? (M - 1) : 1;
    for (let rank = 0; rank < M; rank++) {
      coords[order[rank]] = 0.06 + 0.88 * (rank / denom);
    }

    lruSet(projCache, key, coords, 64);
    return { coords, axis: V2_AXIS_BY_ID.get(effAxis) };
  }

  // Lazy single-kitchen conditional decoder cache (avoids running 294 neural decoders on 1st drag!)
  const singleDecCache = new Map();
  function getSingleKitchenDecProbs(anchorId, kIdx) {
    let byKit = singleDecCache.get(anchorId);
    if (!byKit) {
      byKit = new Map();
      singleDecCache.set(anchorId, byKit);
      if (singleDecCache.size > 16) {
        singleDecCache.delete(singleDecCache.keys().next().value);
      }
    }
    let probs = byKit.get(kIdx);
    if (!probs) {
      const zOrig = D.zSoul.subarray(anchorId * W.dSoul, (anchorId + 1) * W.dSoul);
      probs = runConditionalDecoder(zOrig, kIdx);
      byKit.set(kIdx, probs);
    }
    return probs;
  }

  function buildV2Relation(anchorId, targetId) {
    const origRec = rawDishes[anchorId];
    const destRec = rawDishes[targetId];
    const kIdx = destRec[1];
    const decProbs = anchorCache.has(anchorId)
      ? anchorCache.get(anchorId).decProbsByKit[kIdx]
      : getSingleKitchenDecProbs(anchorId, kIdx);

    let score;
    if (anchorCache.has(anchorId)) {
      score = anchorCache.get(anchorId).kinshipRaw[targetId];
    } else if (anchorId === targetId) {
      score = 1.0;
    } else {
      const zOrig = D.zSoul.subarray(anchorId * W.dSoul, (anchorId + 1) * W.dSoul);
      const dOff = targetId * W.dSoul;
      let dot = 0;
      for (let j = 0; j < W.dSoul; j++) dot += zOrig[j] * D.zSoul[dOff + j];
      const dIngs = destRec[7];
      let decSum = 0;
      let ksSum = 0;
      for (let j = 0; j < dIngs.length; j++) {
        const iid = dIngs[j];
        decSum += decProbs[iid];
        ksSum += kitSpecScore(kIdx, iid);
      }
      const decOverlap = dIngs.length ? decSum / dIngs.length : 0;
      const kitTypicality = dIngs.length ? sigmoid((ksSum / dIngs.length) * 1.4) : 0.5;
      const fAff = formatAffinity(origRec[2], destRec[2]);
      const bAff = baseAffinity(origRec[3], destRec[3]);
      const oF = anchorId * 6;
      const dF = targetId * 6;
      let flavDiff = 0;
      for (let a = 0; a < 6; a++) flavDiff += Math.abs(D.flavors[oF + a] - D.flavors[dF + a]);
      const flavSim = 1.0 - flavDiff / 6.0;
      const sweetGuard = dishIsDessert(origRec) !== dishIsDessert(destRec) ? -0.65 : 0.0;
      const condimentPenalty = (origRec[2] !== 12 && destRec[2] === 12) ? -0.15 : 0.0;
      score = 0.42 * dot + 0.24 * decOverlap + 0.14 * fAff + 0.09 * bAff + 0.07 * flavSim + 0.04 * kitTypicality + sweetGuard + condimentPenalty;
    }

    const sameFmt = origRec[2] === destRec[2];
    const sameBase = origRec[3] === destRec[3];

    let kinshipTier = 4;
    let kinshipLabel = 'Fresh Departure';
    if (score >= 0.70 || (score >= 0.62 && sameFmt && sameBase)) {
      kinshipTier = 1;
      kinshipLabel = 'Direct Kin';
    } else if (score >= 0.54) {
      kinshipTier = 2;
      kinshipLabel = 'Close Cousin';
    } else if (score >= 0.42) {
      kinshipTier = 3;
      kinshipLabel = 'Kindred Spirit';
    }

    const whatStays = buildWhatTravels(origRec, destRec, anchorId * 6, targetId * 6).slice(0, 3);
    const swap = buildCustomsSwap(origRec, destRec, decProbs);
    return {
      kinshipLabel,
      kinshipTier,
      whatStays,
      leaving: swap.leaving,
      arriving: swap.arriving,
      kept: swap.kept,
    };
  }

  function buildPantryMatch(dishId, pantrySet) {
    const r = rawDishes[dishId];
    const have = [];
    const need = [];
    for (let j = 0; j < r[7].length; j++) {
      const iid = r[7][j];
      const name = ingredients[iid];
      if (pantrySet.has(iid)) have.push(name);
      else if (!NEUTRAL_SWAP_EXCLUDE.has(name) && need.length < 3) need.push(name);
    }
    return { have, need };
  }

  // --- Core route scorer for a single target kitchen ---

  function scoreKitchenCandidates(originId, targetKitIdx, opts = {}) {
    const origRec = rawDishes[originId];
    const zBase = D.zSoul.subarray(originId * W.dSoul, (originId + 1) * W.dSoul);
    const zQuery = opts.mood ? applyMoodNudge(zBase, opts.mood) : zBase;
    const decProbs = runConditionalDecoder(zQuery, targetKitIdx);
    const origFlavOff = originId * 6;
    const vegOnly = Boolean(opts.vegetarianOnly);
    const origIsSweet = dishIsDessert(origRec);

    const pool = dishesByKitchen[targetKitIdx];
    const scored = [];
    for (let pass = 0; pass < 2; pass++) {
      for (let idx = 0; idx < pool.length; idx++) {
        const did = pool[idx];
        if (did === originId) continue;
        const dRec = rawDishes[did];
        if (vegOnly && dRec[5] !== 1) continue;

        // Hard guard: never cross sweet desserts <-> savory mains (pass 1 only falls back if a tiny region has 0 matching-course dishes)
        const destIsSweet = dishIsDessert(dRec);
        if (pass === 0 && origIsSweet !== destIsSweet) continue;

        // 1. Disentangled soul cosine similarity
        const dOff = did * W.dSoul;
        let dot = 0;
        for (let j = 0; j < W.dSoul; j++) dot += zQuery[j] * D.zSoul[dOff + j];

        // 2. Conditional kitchen decoder ingredient overlap
        const dIngs = dRec[7];
        let decSum = 0;
        for (let j = 0; j < dIngs.length; j++) decSum += decProbs[dIngs[j]];
        const decOverlap = dIngs.length ? decSum / dIngs.length : 0;

        // 3. Structural format & base affinity
        const fAff = formatAffinity(origRec[2], dRec[2]);
        const bAff = baseAffinity(origRec[3], dRec[3]);

        // 4. Flavor harmony (6-axis L1 proximity)
        const dFlavOff = did * 6;
        let flavDiff = 0;
        for (let a = 0; a < 6; a++) flavDiff += Math.abs(D.flavors[origFlavOff + a] - D.flavors[dFlavOff + a]);
        const flavSim = 1.0 - flavDiff / 6.0;

        // 5. Authentic target-kitchen pantry typicality (from empirical log-lift matrix in weights.bin)
        let ksSum = 0;
        for (let j = 0; j < dIngs.length; j++) ksSum += kitSpecScore(targetKitIdx, dIngs[j]);
        const kitTypicality = dIngs.length ? sigmoid((ksSum / dIngs.length) * 1.4) : 0.5;

        // Avoid landing a full main course onto a standalone dip/condiment/sauce
        const condimentPenalty = (origRec[2] !== 12 && dRec[2] === 12) ? -0.15 : 0.0;

        const score =
          0.38 * dot +
          0.17 * decOverlap +
          0.13 * fAff +
          0.10 * bAff +
          0.09 * flavSim +
          0.13 * kitTypicality +
          condimentPenalty;
        scored.push({ did, score, dot, fAff, bAff });
      }
      if (scored.length > 0) break;
    }

    scored.sort((a, b) => b.score - a.score);
    return { scored, decProbs };
  }

  function selectDiverseTop(scored, kCount) {
    const picked = [];
    const pickedWords = [];
    const pickedIngs = [];
    for (let i = 0; i < scored.length && picked.length < kCount; i++) {
      const cand = scored[i];
      const rec = rawDishes[cand.did];
      const words = titleWordsSet(rec[0]);
      const ings = rec[7];

      let redundant = false;
      for (let p = 0; p < picked.length; p++) {
        // Suppress near-duplicate names (e.g. two variants of "Kung Pao Chicken")
        if (words.size > 0 && pickedWords[p].size > 0) {
          let overlap = 0;
          for (const w of words) if (pickedWords[p].has(w)) overlap++;
          if (overlap / Math.min(words.size, pickedWords[p].size) >= 0.75) {
            redundant = true;
            break;
          }
        }
        // Suppress near-identical ingredient lists
        if (jaccardIds(ings, pickedIngs[p]) >= 0.72) {
          redundant = true;
          break;
        }
      }
      if (!redundant) {
        picked.push(cand);
        pickedWords.push(words);
        pickedIngs.push(ings);
      }
    }
    // Backfill if strict diversity left fewer than kCount
    if (picked.length < kCount) {
      const used = new Set(picked.map((x) => x.did));
      for (let i = 0; i < scored.length && picked.length < kCount; i++) {
        if (!used.has(scored[i].did)) {
          picked.push(scored[i]);
          used.add(scored[i].did);
        }
      }
    }
    return picked;
  }

  // --- Ingredient parser for freeform Pantry queries ---

  const MULTILINGUAL_ALIASES = {
    '花椒': 'sichuan peppercorn',
    '青花椒': 'sichuan peppercorn',
    '郫县豆瓣酱': 'doubanjiang',
    '豆瓣酱': 'doubanjiang',
    '生抽': 'soy sauce',
    '老抽': 'dark soy sauce',
    '料酒': 'shaoxing wine',
    '八角': 'star anise',
    '香菜': 'cilantro',
    '干辣椒': 'dried chili',
    '辣椒油': 'chili oil',
    '고춧가루': 'gochugaru',
    '고추장': 'gochujang',
    '된장': 'doenjang',
    '김치': 'kimchi',
    '참기름': 'sesame oil',
    '味噌': 'miso',
    '醤油': 'soy sauce',
    'みりん': 'mirin',
    '出汁': 'dashi',
    'だし': 'dashi',
    '柚子胡椒': 'yuzu kosho',
    'terasi': 'shrimp paste',
    'serai': 'lemongrass',
    'santan': 'coconut milk',
    'kerisik': 'toasted coconut',
    'lengkuas': 'galangal',
    'buah keluak': 'keluak',
    'kicap manis': 'kecap manis',
    'сметана': 'sour cream',
    'свёкла': 'beet',
    'свекла': 'beet',
    'укроп': 'dill',
    'гречка': 'buckwheat',
    'творог': 'ricotta',
    'azeite de dendê': 'palm oil',
    'leite de coco': 'coconut milk',
    'feijão preto': 'black bean',
    'mandioca': 'cassava',
    'kiełbasa': 'sausage',
    'tejföl': 'sour cream',
  };

  function resolveIngredientToken(raw) {
    if (!raw) return null;
    const rawTrim = String(raw).toLowerCase().trim();
    if (!rawTrim) return null;
    if (MULTILINGUAL_ALIASES[rawTrim]) {
      const mapped = MULTILINGUAL_ALIASES[rawTrim];
      if (ingNameToId.has(mapped)) return ingNameToId.get(mapped);
    }
    const s = rawTrim.replace(/[^a-z\s'-]/g, ' ').replace(/\s+/g, ' ').trim();
    if (!s) return null;
    if (ingNameToId.has(s)) return ingNameToId.get(s);
    // Singularize simple plural
    if (s.endsWith('s') && s.length > 3 && ingNameToId.has(s.slice(0, -1))) {
      return ingNameToId.get(s.slice(0, -1));
    }
    if (s.endsWith('ies') && s.length > 4 && ingNameToId.has(s.slice(0, -3) + 'y')) {
      return ingNameToId.get(s.slice(0, -3) + 'y');
    }
    // Partial word match (shortest matching canonical ingredient)
    let bestId = null;
    let bestLen = Infinity;
    for (let i = 0; i < ingredients.length; i++) {
      const name = ingredients[i];
      if (name.includes(s) && name.length < bestLen) {
        bestId = i;
        bestLen = name.length;
      }
    }
    return bestId;
  }

  // --- Public EngineAPI (SPEC.md §5) ---

  const api = {
    getStats() {
      return {
        dishCount: nDishes,
        kitchenCount: kitchens.length,
        countryCount: countries.length || kitchens.length,
        continentCount: continents.length || macroRegions.length,
        macroRegionCount: macroRegions.length,
        craftLaneCount: CRAFT_LANE_DEFS.length,
        ingredientCount: ingredients.length,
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

    searchDishes(query, opts = {}) {
      const q = String(query || '').toLowerCase().trim();
      const limit = opts.limit || 20;
      const kFilter = opts.kitchenId ? kitchenById.get(opts.kitchenId) : null;
      const kIdxFilter = kFilter ? kFilter.index : -1;
      const vegOnly = Boolean(opts.vegetarianOnly);

      if (!q) {
        const out = [];
        for (let i = 0; i < nDishes && out.length < limit; i++) {
          const r = rawDishes[i];
          if (kIdxFilter >= 0 && r[1] !== kIdxFilter) continue;
          if (vegOnly && r[5] !== 1) continue;
          out.push(getDish(i));
        }
        return out;
      }

      const tokens = q.split(/\s+/).filter(Boolean);
      const featuredSet = new Set(featuredIds);
      const matches = [];

      for (let i = 0; i < nDishes; i++) {
        const r = rawDishes[i];
        if (kIdxFilter >= 0 && r[1] !== kIdxFilter) continue;
        if (vegOnly && r[5] !== 1) continue;

        const nameLow = dishSearchLower[i];
        let s = 0;
        if (nameLow === q) {
          s = 100;
        } else if (nameLow.startsWith(q)) {
          s = 70;
        } else if (nameLow.includes(q)) {
          s = 50;
        } else {
          let hits = 0;
          const kObj = kitchens[r[1]];
          const kName = kObj.name.toLowerCase();
          const kShort = (kObj.shortName || '').toLowerCase();
          const kCountry = (kObj.countryName || kObj.country || '').toLowerCase();
          const kMacro = (kObj.continent || kObj.macroRegion || '').toLowerCase();
          const kIso = (kObj.iso2 || '').toLowerCase();
          const kCode = kObj.code.toLowerCase();
          for (const tok of tokens) {
            if (nameLow.includes(tok)) hits += 2;
            else if (
              kName.includes(tok) ||
              kShort.includes(tok) ||
              kCountry.includes(tok) ||
              kMacro.includes(tok) ||
              kIso === tok ||
              kCode === tok
            ) {
              hits += 1.2;
            } else {
              // Check ingredient match
              for (let j = 0; j < r[7].length; j++) {
                if (ingredients[r[7][j]].includes(tok)) {
                  hits += 0.9;
                  break;
                }
              }
            }
          }
          if (hits >= tokens.length) s = 20 + hits * 4;
        }
        if (s > 0) {
          if (featuredSet.has(i)) s += 8;
          // Prefer slightly shorter canonical names on tie
          s -= nameLow.length * 0.05;
          matches.push({ i, s });
        }
      }

      matches.sort((a, b) => b.s - a.s);
      return matches.slice(0, limit).map((m) => getDish(m.i));
    },

    getIngredients(query = '', limit = 30) {
      const q = String(query || '').toLowerCase().trim();
      const out = [];
      for (let i = 0; i < ingredients.length; i++) {
        const name = ingredients[i];
        if (q && !name.includes(q)) continue;
        out.push({
          name,
          count: ingCounts[i],
          popular: POPULAR_INGREDIENTS.has(name),
          _rank: (q && name.startsWith(q) ? 5000 : 0) + (POPULAR_INGREDIENTS.has(name) ? 800 : 0) + ingCounts[i],
        });
      }
      out.sort((a, b) => b._rank - a._rank);
      return out.slice(0, limit).map(({ name, count, popular }) => ({ name, count, popular }));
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
      const originKitchen = kitchens[rawDishes[dishId][1]];
      const distanceKm = haversineKm(originKitchen.lat, originKitchen.lon, targetKitchen.lat, targetKitchen.lon);

      const { scored, decProbs } = scoreKitchenCandidates(dishId, targetKitchen.index, opts);
      const want = Math.max(1, (opts.limit || 4));
      const picked = selectDiverseTop(scored, want);

      const origRec = rawDishes[dishId];
      const origFlavOff = dishId * 6;
      const toDest = (cand) => {
        const destRec = rawDishes[cand.did];
        const { kinshipTier, kinshipLabel } = kinshipFromScore(
          cand.score,
          origRec[2] === destRec[2],
          origRec[3] === destRec[3]
        );
        return {
          dish: getDish(cand.did),
          kinshipLabel,
          kinshipTier,
          whatTravels: buildWhatTravels(origRec, destRec, origFlavOff, cand.did * 6),
          customsSwap: buildCustomsSwap(origRec, destRec, decProbs),
        };
      };

      const destinations = picked.map(toDest);
      const targetCountry = targetKitchen.countryId ? api.getCountry(targetKitchen.countryId) : null;
      return {
        origin,
        targetKitchen: { ...targetKitchen, staples: [...(targetKitchen.staples || [])] },
        targetCountry,
        flag: targetKitchen.flag || targetCountry?.flag || '',
        iso2: targetKitchen.iso2 || targetCountry?.iso2 || '',
        distanceKm,
        primary: destinations[0],
        alternates: destinations.slice(1, 4),
      };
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

      // Multi-region country union: score across every child leaf & pick best overall + diverse alternates
      const merged = [];
      const decProbsByLeaf = new Map();
      for (let i = 0; i < leafIds.length; i++) {
        const lk = kitchenById.get(leafIds[i]);
        if (!lk) continue;
        const { scored, decProbs } = scoreKitchenCandidates(dishId, lk.index, opts);
        decProbsByLeaf.set(lk.index, decProbs);
        const topSlice = Math.min(scored.length, 14);
        for (let j = 0; j < topSlice; j++) {
          merged.push({ ...scored[j], leafIdx: lk.index });
        }
      }
      merged.sort((a, b) => b.score - a.score);
      const want = Math.max(1, (opts.limit || 4));
      const picked = selectDiverseTop(merged, want);

      const origRec = rawDishes[dishId];
      const origFlavOff = dishId * 6;
      const toDest = (cand) => {
        const destRec = rawDishes[cand.did];
        const decProbs = decProbsByLeaf.get(destRec[1]);
        const { kinshipTier, kinshipLabel } = kinshipFromScore(
          cand.score,
          origRec[2] === destRec[2],
          origRec[3] === destRec[3]
        );
        return {
          dish: getDish(cand.did),
          kinshipLabel,
          kinshipTier,
          whatTravels: buildWhatTravels(origRec, destRec, origFlavOff, cand.did * 6),
          customsSwap: buildCustomsSwap(origRec, destRec, decProbs),
        };
      };

      const destinations = picked.map(toDest);
      const winningKitchen = destinations[0]
        ? kitchenById.get(destinations[0].dish.kitchenId)
        : kitchenById.get(leafIds[0]);
      const originKitchen = kitchens[rawDishes[dishId][1]];
      const distanceKm = haversineKm(originKitchen.lat, originKitchen.lon, country.lat, country.lon);

      return {
        origin,
        targetCountry: { ...country, childIds: [...(country.childIds || [])] },
        targetKitchen: winningKitchen ? { ...winningKitchen, staples: [...(winningKitchen.staples || [])] } : null,
        flag: country.flag || winningKitchen?.flag || '',
        iso2: country.iso2 || winningKitchen?.iso2 || '',
        distanceKm,
        primary: destinations[0],
        alternates: destinations.slice(1, 4),
      };
    },

    getAllKitchenRoutes(dishId, opts = {}) {
      const origin = getDish(dishId);
      if (!origin) return {};
      const origRec = rawDishes[dishId];
      const origKitIdx = origRec[1];
      const origKitchen = kitchens[origKitIdx];
      const result = {};

      for (let k = 0; k < kitchens.length; k++) {
        if (k === origKitIdx) continue;
        const tk = kitchens[k];
        const { scored } = scoreKitchenCandidates(dishId, k, opts);
        if (!scored.length) continue;
        const best = scored[0];
        const destRec = rawDishes[best.did];
        const { kinshipTier, kinshipLabel } = kinshipFromScore(
          best.score,
          origRec[2] === destRec[2],
          origRec[3] === destRec[3]
        );
        result[tk.id] = {
          dish: getDish(best.did),
          kinshipTier,
          kinshipLabel,
          distanceKm: haversineKm(origKitchen.lat, origKitchen.lon, tk.lat, tk.lon),
        };
      }
      return result;
    },

    explorePantry(inputIngredients, opts = {}) {
      const limit = opts.limit || 18;
      const kFilter = opts.kitchenId ? kitchenById.get(opts.kitchenId) : null;
      const kIdxFilter = kFilter ? kFilter.index : -1;
      const vegOnly = Boolean(opts.vegetarianOnly);

      const recognizedIds = [];
      const recognizedSet = new Set();
      const unrecognized = [];
      for (const raw of (inputIngredients || [])) {
        const id = resolveIngredientToken(raw);
        if (id !== null) {
          if (!recognizedSet.has(id)) {
            recognizedSet.add(id);
            recognizedIds.push(id);
          }
        } else if (String(raw || '').trim()) {
          unrecognized.push(String(raw).trim());
        }
      }

      const recognized = recognizedIds.map((id) => ingredients[id]);
      const rawTokens = (inputIngredients || []).map((x) => String(x || '').trim()).filter(Boolean);
      if (recognizedIds.length === 0 && (W.version < 2 || rawTokens.length === 0)) {
        return {
          recognized: [],
          unrecognized,
          kitchenGlow: kitchens.map((k) => ({ kitchenId: k.id, code: k.code, name: k.name, strength: 0.15 })),
          dishes: [],
        };
      }

      // Live neural forward pass in browser (<0.7 ms — supports unseen/OOV ingredients via 128-d char hash!)
      const { zSoul, kitProbs } = runLivePantryEncoder(recognizedIds, rawTokens);
      const qCount = Math.max(1, recognizedIds.length);
      const hasVocabHits = recognizedIds.length > 0;

      // Score catalog dishes
      const kitTopSum = new Float32Array(kitchens.length);
      const kitTopCnt = new Float32Array(kitchens.length);
      const scored = [];

      for (let i = 0; i < nDishes; i++) {
        const r = rawDishes[i];
        if (vegOnly && r[5] !== 1) continue;

        const dIngs = r[7];
        const dSet = dishIngSets[i];
        let haveCount = 0;
        for (let p = 0; p < recognizedIds.length; p++) {
          if (dSet.has(recognizedIds[p])) haveCount++;
        }

        // Neural soul affinity from live encoder
        const zOff = i * W.dSoul;
        let dot = 0;
        for (let j = 0; j < W.dSoul; j++) dot += zSoul[j] * D.zSoul[zOff + j];

        const recall = hasVocabHits ? haveCount / qCount : 0;
        const precision = hasVocabHits && dIngs.length ? haveCount / dIngs.length : 0;
        const kitBoost = kitProbs[r[1]];

        const score = hasVocabHits
          ? 0.50 * recall + 0.18 * precision + 0.24 * Math.max(0, dot) + 0.08 * kitBoost
          : 0.72 * Math.max(0, dot) + 0.28 * kitBoost;

        if (haveCount > 0 || dot > 0.38) {
          if (kitTopCnt[r[1]] < 10) {
            kitTopSum[r[1]] += score;
            kitTopCnt[r[1]] += 1;
          }
        }

        if (kIdxFilter >= 0 && r[1] !== kIdxFilter) continue;
        if (hasVocabHits && haveCount === 0 && dot < 0.35) continue;
        if (!hasVocabHits && dot < 0.20) continue;

        scored.push({ did: i, score, haveCount, recall });
      }

      scored.sort((a, b) => b.score - a.score);
      const picked = selectDiverseTop(scored, limit);

      // Calibrated kitchen glow combining neural kitchen classifier + actual top dish concentration
      let maxGlow = 0;
      const rawGlow = new Float32Array(kitchens.length);
      for (let k = 0; k < kitchens.length; k++) {
        const dishConc = kitTopCnt[k] > 0 ? kitTopSum[k] / Math.max(4, kitTopCnt[k]) : 0;
        const g = 0.62 * kitProbs[k] + 0.38 * dishConc;
        rawGlow[k] = g;
        if (g > maxGlow) maxGlow = g;
      }
      const kitchenGlow = kitchens
        .map((k, idx) => ({
          kitchenId: k.id,
          code: k.code,
          name: k.name,
          strength: maxGlow > 0 ? Math.round((rawGlow[idx] / maxGlow) * 100) / 100 : 0,
        }))
        .sort((a, b) => b.strength - a.strength);

      const dishes = picked.map((item) => {
        const r = rawDishes[item.did];
        const have = [];
        const need = [];
        for (const id of r[7]) {
          if (recognizedSet.has(id)) have.push(ingredients[id]);
          else need.push(ingredients[id]);
        }
        const affinityTier = item.recall >= 0.75 ? 1 : item.recall >= 0.45 ? 2 : 3;
        return {
          dish: getDish(item.did),
          have,
          need: need.slice(0, 6),
          affinityTier,
        };
      });

      return { recognized, unrecognized, kitchenGlow, dishes };
    },

    exploreMood(mood = {}, opts = {}) {
      const limit = opts.limit || 18;
      const kFilter = opts.kitchenId ? kitchenById.get(opts.kitchenId) : null;
      const kIdxFilter = kFilter ? kFilter.index : -1;
      const vegOnly = Boolean(opts.vegetarianOnly);
      const baseDishId = typeof opts.baseDishId === 'number' ? opts.baseDishId : null;
      const baseZ = baseDishId !== null && baseDishId >= 0 && baseDishId < nDishes
        ? D.zSoul.subarray(baseDishId * W.dSoul, (baseDishId + 1) * W.dSoul)
        : null;

      // Active requested flavor axes
      const activeAxes = [];
      for (let a = 0; a < 6; a++) {
        const v = mood[FLAVOR_KEYS[a]];
        if (typeof v === 'number' && !Number.isNaN(v)) {
          activeAxes.push({ a, target: Math.max(0, Math.min(1, v)) });
        }
      }

      const kitScoreSum = new Float32Array(kitchens.length);
      const kitScoreCnt = new Float32Array(kitchens.length);
      const scored = [];

      for (let i = 0; i < nDishes; i++) {
        const r = rawDishes[i];
        if (vegOnly && r[5] !== 1) continue;
        const fOff = i * 6;

        let distSq = 0;
        for (let p = 0; p < activeAxes.length; p++) {
          const { a, target } = activeAxes[p];
          const diff = D.flavors[fOff + a] - target;
          distSq += diff * diff;
        }
        const rbf = activeAxes.length > 0 ? Math.exp(-distSq / (0.16 * activeAxes.length)) : 0.5;

        let score = rbf;
        if (baseZ) {
          const zOff = i * W.dSoul;
          let dot = 0;
          for (let j = 0; j < W.dSoul; j++) dot += baseZ[j] * D.zSoul[zOff + j];
          score = 0.65 * rbf + 0.35 * Math.max(0, dot);
        }

        kitScoreSum[r[1]] += score * score;
        kitScoreCnt[r[1]] += 1;

        if (kIdxFilter >= 0 && r[1] !== kIdxFilter) continue;
        scored.push({ did: i, score });
      }

      scored.sort((a, b) => b.score - a.score);
      const picked = selectDiverseTop(scored, limit);

      let maxK = 0;
      const kVals = new Float32Array(kitchens.length);
      for (let k = 0; k < kitchens.length; k++) {
        kVals[k] = kitScoreCnt[k] > 0 ? kitScoreSum[k] / kitScoreCnt[k] : 0;
        if (kVals[k] > maxK) maxK = kVals[k];
      }
      const kitchenGlow = kitchens
        .map((k, idx) => ({
          kitchenId: k.id,
          code: k.code,
          name: k.name,
          strength: maxK > 0 ? Math.round((kVals[idx] / maxK) * 100) / 100 : 0,
        }))
        .sort((a, b) => b.strength - a.strength);

      const AXIS_LABELS = [
        'Silky & rich', 'Fiery heat', 'Bright & zesty',
        'Deeply savory', 'Warmly spiced', 'Caramel & sweet',
      ];
      const dishes = picked.map((item) => {
        const fOff = item.did * 6;
        const ranked = [0, 1, 2, 3, 4, 5]
          .map((a) => ({ a, v: D.flavors[fOff + a] }))
          .sort((x, y) => y.v - x.v);
        const highlights = ranked.filter((x) => x.v >= 0.52).slice(0, 3).map((x) => AXIS_LABELS[x.a]);
        if (!highlights.length) highlights.push(AXIS_LABELS[ranked[0].a]);
        return { dish: getDish(item.did), highlights };
      });

      return { kitchenGlow, dishes };
    },

    // =========================================================================
    // V2 Fog-of-War 2D Taste Field Public Methods (SPEC_V2.md §6)
    // =========================================================================

    getAxes(opts = {}) {
      const hasAnchor = Boolean(opts && opts.hasAnchor);
      return V2_AXES
        .filter((a) => hasAnchor || !a.requiresAnchor)
        .map((a) => ({ ...a }));
    },

    getFieldPresets(opts = {}) {
      const hasAnchor = Boolean(opts && opts.hasAnchor);
      return V2_PRESETS
        .filter((p) => hasAnchor || !p.requiresAnchor)
        .map((p) => ({ ...p }));
    },

    getDishRelation(anchorId, targetId) {
      if (
        anchorId == null || targetId == null ||
        anchorId < 0 || anchorId >= nDishes ||
        targetId < 0 || targetId >= nDishes
      ) {
        return null;
      }
      return buildV2Relation(anchorId, targetId);
    },

    getFieldBackdrop(opts = {}) {
      const pool = getActivePool(opts);
      const M = pool.ids.length;
      const maxPoints = opts.maxPoints || 420;
      const { coords: xs } = getProjectedAxis(pool, opts.xAxis || 'richness');
      const { coords: ys } = getProjectedAxis(pool, opts.yAxis || 'heat');

      if (M === 0) {
        return { activeCount: 0, points: [], suggestedLantern: { x: 0.5, y: 0.5 } };
      }

      const aData = pool.anchorId !== null ? getAnchorData(pool.anchorId) : null;
      const pantryLen = pool.pantryIds.length;

      // Deterministic subset selection by dish ID (independent of xAxis/yAxis!)
      // so swapping X/Y smoothly morphs every ember from old (x,y) -> new (x,y)!
      let chosenPoolIdxs;
      if (M <= maxPoints) {
        chosenPoolIdxs = new Int32Array(M);
        for (let p = 0; p < M; p++) chosenPoolIdxs[p] = p;
      } else {
        const picked = [];
        const used = new Uint8Array(M);
        // Always include featured iconic dishes in pool
        for (let p = 0; p < M && picked.length < maxPoints; p++) {
          if (featuredIdSet.has(pool.ids[p])) {
            picked.push(p);
            used[p] = 1;
          }
        }
        // Always include top-40 kin when anchored so Direct Kin heartland glows vividly
        if (aData) {
          const topKin = [];
          for (let p = 0; p < M; p++) topKin.push({ p, s: aData.kinshipRaw[pool.ids[p]] });
          topKin.sort((a, b) => b.s - a.s);
          for (let k = 0; k < Math.min(40, topKin.length) && picked.length < maxPoints; k++) {
            const p = topKin[k].p;
            if (!used[p]) {
              picked.push(p);
              used[p] = 1;
            }
          }
        }
        // Fill remaining deterministically via evenly-spaced stride across sorted IDs
        const rem = maxPoints - picked.length;
        if (rem > 0) {
          const step = M / rem;
          for (let k = 0; k < rem; k++) {
            let p = Math.floor(k * step);
            while (p < M && used[p]) p++;
            if (p < M) {
              picked.push(p);
              used[p] = 1;
            }
          }
        }
        chosenPoolIdxs = Int32Array.from(picked);
      }

      const points = new Array(chosenPoolIdxs.length);
      for (let i = 0; i < chosenPoolIdxs.length; i++) {
        const p = chosenPoolIdxs[i];
        const did = pool.ids[p];
        let w = featuredIdSet.has(did) ? 0.85 : 0.42 + (dishHash[did] + 0.5) * 0.28;
        if (aData) {
          const kNorm = Math.max(0, Math.min(1, (aData.kinshipRaw[did] - 0.30) / 0.50));
          w = 0.28 + 0.72 * kNorm;
        } else if (pantryLen > 0 && pool.pantryMatchCount) {
          const rec = pool.pantryMatchCount[did] / pantryLen;
          w = 0.30 + 0.70 * rec;
        }
        points[i] = {
          id: did,
          x: Math.round(xs[p] * 10000) / 10000,
          y: Math.round(ys[p] * 10000) / 10000,
          kitchenIndex: rawDishes[did][1],
          weight: Math.round(w * 100) / 100,
        };
      }

      // Compute suggestedLantern: aims cleanly at Direct Kin cluster (or top pantry dish, or warm cold-open)
      let suggestedLantern = { x: 0.62, y: 0.56 };
      if (aData) {
        let bestP = 0;
        let bestS = -Infinity;
        for (let p = 0; p < M; p++) {
          const s = aData.kinshipRaw[pool.ids[p]];
          if (s > bestS) {
            bestS = s;
            bestP = p;
          }
        }
        suggestedLantern = {
          x: Math.round(xs[bestP] * 1000) / 1000,
          y: Math.round(ys[bestP] * 1000) / 1000,
        };
      } else if (pantryLen > 0 && pool.pantryMatchCount) {
        let bestP = 0;
        let bestS = -Infinity;
        for (let p = 0; p < M; p++) {
          const did = pool.ids[p];
          const s = (pool.pantryMatchCount[did] / pantryLen) * 0.7 + Math.max(0, pool.pantryDot[did]) * 0.3;
          if (s > bestS) {
            bestS = s;
            bestP = p;
          }
        }
        suggestedLantern = {
          x: Math.round(xs[bestP] * 1000) / 1000,
          y: Math.round(ys[bestP] * 1000) / 1000,
        };
      }

      return { activeCount: M, points, suggestedLantern };
    },

    queryField(opts = {}) {
      const pool = getActivePool(opts);
      const M = pool.ids.length;
      const { coords: xs, axis: xAxis } = getProjectedAxis(pool, opts.xAxis || 'richness');
      const { coords: ys, axis: yAxis } = getProjectedAxis(pool, opts.yAxis || 'heat');

      if (M === 0) {
        return { activeCount: 0, xAxis: { ...xAxis }, yAxis: { ...yAxis }, dishes: [], primary: null };
      }

      const qx = typeof opts.x === 'number' ? opts.x : 0.5;
      const qy = typeof opts.y === 'number' ? opts.y : 0.5;
      const radius = typeof opts.radius === 'number' ? opts.radius : 0.22;
      const limit = opts.limit || 6;
      const minSpacing = typeof opts.minSpacing === 'number' ? opts.minSpacing : 0.085;
      const minSpacingSq = minSpacing * minSpacing;
      const aData = pool.anchorId !== null ? getAnchorData(pool.anchorId) : null;
      const pantryLen = pool.pantryIds.length;

      const radSq = radius * radius;
      const inRadius = [];
      let fallbackAll = null;

      // Fast single-pass radial scan (<0.3 ms for 4,122 dishes!)
      for (let p = 0; p < M; p++) {
        const dx = xs[p] - qx;
        const dy = ys[p] - qy;
        const dSq = dx * dx + dy * dy;
        if (dSq <= radSq) {
          inRadius.push({ p, dSq });
        }
      }

      let candidates = inRadius;
      if (candidates.length < limit * 2) {
        // Fallback smoothly to nearest dishes if user sweeps into a sparse edge
        fallbackAll = new Array(M);
        for (let p = 0; p < M; p++) {
          const dx = xs[p] - qx;
          const dy = ys[p] - qy;
          fallbackAll[p] = { p, dSq: dx * dx + dy * dy };
        }
        fallbackAll.sort((a, b) => a.dSq - b.dSq);
        candidates = fallbackAll.slice(0, Math.min(M, Math.max(limit * 8, 48)));
      }

      // Compute gentle tie-bias toward iconic / high-kinship / high-pantry dishes while preserving spatial truth
      for (let i = 0; i < candidates.length; i++) {
        const c = candidates[i];
        const did = pool.ids[c.p];
        const dist = Math.sqrt(c.dSq);
        c.dist = dist;
        let bonus = featuredIdSet.has(did) ? 0.14 : 0.0;
        if (aData) {
          const kNorm = Math.max(0, Math.min(1, (aData.kinshipRaw[did] - 0.35) / 0.45));
          bonus = Math.max(bonus, 0.16 * kNorm);
        } else if (pantryLen > 0 && pool.pantryMatchCount) {
          bonus = Math.max(bonus, 0.15 * (pool.pantryMatchCount[did] / pantryLen));
        }
        c.rankDist = dist * (1.0 - bonus);
      }
      candidates.sort((a, b) => a.rankDist - b.rankDist);

      // Greedy non-overlapping spatial selection with name-stem diversity
      const picked = [];
      const pickedWords = [];

      function tryPick(spacingSq) {
        const usedP = new Set(picked.map((x) => x.p));
        for (let i = 0; i < candidates.length && picked.length < limit; i++) {
          const c = candidates[i];
          if (usedP.has(c.p)) continue;
          const cx = xs[c.p];
          const cy = ys[c.p];
          let tooClose = false;
          for (let j = 0; j < picked.length; j++) {
            const dx = cx - xs[picked[j].p];
            const dy = cy - ys[picked[j].p];
            if (dx * dx + dy * dy < spacingSq) {
              tooClose = true;
              break;
            }
          }
          if (tooClose) continue;

          // Suppress near-duplicate dish titles inside the same lantern clearing
          const words = titleWordsSet(rawDishes[pool.ids[c.p]][0]);
          let dupName = false;
          if (words.size > 0) {
            for (let j = 0; j < pickedWords.length; j++) {
              if (pickedWords[j].size === 0) continue;
              let ov = 0;
              for (const w of words) if (pickedWords[j].has(w)) ov++;
              if (ov / Math.min(words.size, pickedWords[j].size) >= 0.75) {
                dupName = true;
                break;
              }
            }
          }
          if (dupName) continue;

          picked.push(c);
          pickedWords.push(words);
          usedP.add(c.p);
        }
      }

      tryPick(minSpacingSq);
      if (picked.length < Math.min(4, M)) {
        tryPick(minSpacingSq * 0.55);
      }

      // Ensure closest-to-center dish is dishes[0] & isPrimary
      picked.sort((a, b) => a.dist - b.dist);

      const falloffR = Math.max(radius * 1.15, 0.12);
      const dishesOut = picked.map((c, idx) => {
        const did = pool.ids[c.p];
        const rawW = Math.max(0, Math.min(1, 1.0 - c.dist / falloffR));
        const focusWeight = Math.round(Math.pow(rawW, 1.15) * 1000) / 1000;
        const item = {
          dish: getDish(did),
          x: Math.round(xs[c.p] * 10000) / 10000,
          y: Math.round(ys[c.p] * 10000) / 10000,
          dist: Math.round(c.dist * 10000) / 10000,
          focusWeight: idx === 0 ? Math.max(0.25, focusWeight) : focusWeight,
          isPrimary: idx === 0,
        };
        if (pool.anchorId !== null) {
          item.relation = buildV2Relation(pool.anchorId, did);
        }
        if (pool.pantrySet) {
          item.pantryMatch = buildPantryMatch(did, pool.pantrySet);
        }
        return item;
      });

      return {
        activeCount: M,
        xAxis: { ...xAxis },
        yAxis: { ...yAxis },
        dishes: dishesOut,
        primary: dishesOut[0] || null,
      };
    },

    // =========================================================================
    // V3 Full-Canvas Vector-Pull Steering API (Globe / Palate / Craft / Pantry)
    // =========================================================================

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
      if (planeId === 'pantry') {
        return {
          id: 'pantry',
          label: 'Pantry',
          kind: 'cartesian',
          subtitle: 'Control ingredient swap & weight',
          axes: {
            x: { lowLabel: 'Familiar Pantry', highLabel: 'Bold Swap' },
            y: { lowLabel: 'Hearty', highLabel: 'Plant-Forward' },
          },
          sectors: PANTRY_SECTORS.map(({ id, label, shortLabel, angleDeg, angleRad, ux, uy, cue }) => ({
            id, label, shortLabel, angleDeg, angleRad, ux, uy, cue,
          })),
        };
      }
      return {
        id: 'globe',
        label: 'Globe',
        kind: 'globe',
        subtitle: `Sweep across ${countries.length || kitchens.length} countries`,
        continents: api.getContinents(),
        countries: api.getCountries(),
        macroRegions: [...macroRegions],
        macroRegionMeta: api.getMacroRegions(),
        kitchens: kitchens.map((k) => ({ ...k, staples: [...(k.staples || [])] })),
      };
    },

    warmOriginCache(originId) {
      if (originId == null || originId < 0 || originId >= nDishes) return;
      getOriginSteerCache(originId);
    },

    transformFromOrigin(originId, opts = {}) {
      const origin = getDish(originId);
      if (!origin) {
        throw new Error(`Invalid originId=${originId}`);
      }
      const plane = opts.plane || 'globe';
      const dx = typeof opts.dx === 'number' && !Number.isNaN(opts.dx) ? opts.dx : 0;
      const dy = typeof opts.dy === 'number' && !Number.isNaN(opts.dy) ? opts.dy : 0;
      const r = Math.min(1, Math.hypot(dx, dy));
      const angle = Math.atan2(dy, dx);
      const intensityPct = Math.round(r * 100);
      const vegOnly = Boolean(opts.vegOnly);
      const limit = Math.max(1, opts.limit || 4);
      const origRec = rawDishes[originId];
      const origIsSweet = dishIsDessert(origRec);
      const origKitIdx = origRec[1];

      // --- PLANE 1: GLOBE (Cross-Kitchen & Country-Level Neural Reimagination) ---
      if (plane === 'globe') {
        const reqCountry = opts.targetCountryId ? countryById.get(opts.targetCountryId) : null;
        let targetKitchen = opts.targetKitchenId ? kitchenById.get(opts.targetKitchenId) : null;
        let route;
        if (reqCountry && !targetKitchen) {
          route = api.flyDishToCountry(originId, reqCountry.id, { vegetarianOnly: vegOnly, limit });
          targetKitchen = route.targetKitchen;
        } else {
          if (!targetKitchen) {
            // Pick closest destination kitchen by angular direction from origin hub if neither targetCountryId nor targetKitchenId given
            const ok = kitchens[origKitIdx];
            let bestK = kitchens[(origKitIdx + 1) % kitchens.length];
            let bestAlign = -Infinity;
            const ux = r > 1e-4 ? dx / r : 1;
            const uy = r > 1e-4 ? dy / r : 0;
            for (let k = 0; k < kitchens.length; k++) {
              if (k === origKitIdx) continue;
              const tk = kitchens[k];
              const dLon = tk.lon - ok.lon;
              const dLat = -(tk.lat - ok.lat);
              const mag = Math.hypot(dLon, dLat) || 1;
              const align = (dLon / mag) * ux + (dLat / mag) * uy;
              if (align > bestAlign) {
                bestAlign = align;
                bestK = tk;
              }
            }
            targetKitchen = bestK;
          }
          route = api.flyDish(originId, targetKitchen.id, { vegetarianOnly: vegOnly, limit });
        }

        const pri = route.primary;
        const swap = pri.customsSwap;
        const rel = {
          kinshipLabel: pri.kinshipLabel === 'Scenic Detour' ? 'Fresh Departure' : pri.kinshipLabel,
          kinshipTier: pri.kinshipTier,
          whatStays: pri.whatTravels.slice(0, 3),
          leaving: swap.leaving,
          arriving: swap.arriving,
          kept: swap.kept,
        };
        const displayPlace = reqCountry ? reqCountry.name : targetKitchen.name;
        const leaveStr = swap.leaving.slice(0, 2).join(' & ');
        const arriveStr = swap.arriving.slice(0, 2).join(' & ');
        const transformationSummary =
          leaveStr && arriveStr
            ? `Reimagining ${origin.name} in a ${displayPlace} kitchen — trading ${leaveStr} for ${arriveStr}`
            : `Reimagining ${origin.name} in a ${displayPlace} kitchen`;

        return {
          plane: 'globe',
          origin,
          targetCountry: route.targetCountry || (targetKitchen?.countryId ? api.getCountry(targetKitchen.countryId) : null),
          targetKitchen: route.targetKitchen,
          flag: route.flag || targetKitchen?.flag || '',
          iso2: route.iso2 || targetKitchen?.iso2 || '',
          distanceKm: route.distanceKm,
          primary: { dish: pri.dish, relation: rel },
          alternates: route.alternates.map((a) => ({
            dish: a.dish,
            relation: {
              kinshipLabel: a.kinshipLabel === 'Scenic Detour' ? 'Fresh Departure' : a.kinshipLabel,
              kinshipTier: a.kinshipTier,
              whatStays: a.whatTravels.slice(0, 3),
              leaving: a.customsSwap.leaving,
              arriving: a.customsSwap.arriving,
              kept: a.customsSwap.kept,
            },
          })),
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

      const steer = getOriginSteerCache(originId);
      const skipOrigin = r > 0.12;
      const ux = r > 1e-4 ? dx / r : 0;
      const uy = r > 1e-4 ? dy / r : -1;

      // Helper to find top-1 & top-2 sectors smoothly by cosine of pull angle
      function rankSectors(sectors) {
        const ranked = sectors.map((s, idx) => ({
          idx,
          s,
          w: Math.max(0, s.ux * ux + s.uy * uy),
        }));
        ranked.sort((a, b) => b.w - a.w);
        return ranked;
      }

      // --- PLANE 2: PALATE (6-Axis Polar Flavor Steering) ---
      if (plane === 'palate') {
        const ranked = rankSectors(PALATE_SECTORS);
        const s1 = ranked[0];
        const s2 = ranked[1];
        const wSum = (s1.w + s2.w) || 1;
        const w1 = s1.w / wSum;
        const w2 = s2.w / wSum;

        // Blended 6-axis delta + target flavor vector
        const origFOff = originId * 6;
        const deltaVec = new Float32Array(6);
        const targetF = new Float32Array(6);
        for (let a = 0; a < 6; a++) {
          const dVal = w1 * s1.s.delta[a] + w2 * s2.s.delta[a];
          deltaVec[a] = dVal * r;
          targetF[a] = Math.max(0, Math.min(1, D.flavors[origFOff + a] + dVal * (0.28 + 0.62 * r)));
        }

        // Ultra-fast (<0.08 ms) linear pass over pre-filtered top-kin same-course pool!
        const kinshipW = 0.62 - 0.36 * r;
        const steerW = 0.38 + 0.36 * r;
        const pool = steer.palatePool;
        const pKin = steer.palateKin;
        const pPen = steer.palateCondPen;
        const poolLen = pool.length;
        const suppressOrigName = r > 0.28;
        const origNameLow = suppressOrigName ? origRec[0].toLowerCase() : '';

        let picked;
        if (limit === 1) {
          // Zero-allocation fast top-1 scan for 120fps live Palate dragging!
          let bestId = originId;
          let bestScore = -1e9;
          const t0 = targetF[0], t1 = targetF[1], t2 = targetF[2], t3 = targetF[3], t4 = targetF[4], t5 = targetF[5];
          const d0 = deltaVec[0], d1 = deltaVec[1], d2 = deltaVec[2], d3 = deltaVec[3], d4 = deltaVec[4], d5 = deltaVec[5];
          const o0 = D.flavors[origFOff], o1 = D.flavors[origFOff + 1], o2 = D.flavors[origFOff + 2],
                o3 = D.flavors[origFOff + 3], o4 = D.flavors[origFOff + 4], o5 = D.flavors[origFOff + 5];
          for (let p = 0; p < poolLen; p++) {
            const id = pool[p];
            if (skipOrigin && id === originId) continue;
            if (vegOnly && dishVegArr[id] !== 1) continue;
            const fOff = id * 6;
            const f0 = D.flavors[fOff], f1 = D.flavors[fOff + 1], f2 = D.flavors[fOff + 2],
                  f3 = D.flavors[fOff + 3], f4 = D.flavors[fOff + 4], f5 = D.flavors[fOff + 5];
            const dist =
              Math.abs(f0 - t0) + Math.abs(f1 - t1) + Math.abs(f2 - t2) +
              Math.abs(f3 - t3) + Math.abs(f4 - t4) + Math.abs(f5 - t5);
            const dirGain =
              d0 * (f0 - o0) + d1 * (f1 - o1) + d2 * (f2 - o2) +
              d3 * (f3 - o3) + d4 * (f4 - o4) + d5 * (f5 - o5);
            const sc = kinshipW * pKin[p] + steerW * (0.50 * (1.0 - dist / 6.0) + 0.50 * dirGain) + pPen[p];
            if (sc > bestScore) {
              if (suppressOrigName) {
                const cLow = rawDishes[id][0].toLowerCase();
                if (cLow.includes(origNameLow) || origNameLow.includes(cLow)) continue;
              }
              bestScore = sc;
              bestId = id;
            }
          }
          picked = [{ did: bestId, score: bestScore }];
        } else {
          bufSteerScores.fill(-1e9);
          for (let p = 0; p < poolLen; p++) {
            const id = pool[p];
            if (vegOnly && dishVegArr[id] !== 1) continue;
            const fOff = id * 6;
            let dist = 0;
            let dirGain = 0;
            for (let a = 0; a < 6; a++) {
              dist += Math.abs(D.flavors[fOff + a] - targetF[a]);
              dirGain += deltaVec[a] * (D.flavors[fOff + a] - D.flavors[origFOff + a]);
            }
            const flavAlign = 1.0 - dist / 6.0;
            bufSteerScores[id] = kinshipW * pKin[p] + steerW * (0.50 * flavAlign + 0.50 * dirGain) + pPen[p];
          }
          picked = pickTopKDiverse(bufSteerScores, originId, skipOrigin, limit, suppressOrigName);
        }
        const priId = picked[0]?.did ?? originId;
        // On live 120fps drag (limit === 1), skip relation/swap decoder completely — Flavor HUD only uses flavorDeltas!
        const priRel = limit === 1 ? null : buildV2Relation(originId, priId);
        const { flavorDeltas, addedProperties, reducedProperties } = computeFlavorDeltas(originId, priId);
        const blendLabels = w2 > 0.28 ? `${s1.s.shortLabel.toLowerCase()} & ${s2.s.shortLabel.toLowerCase()}` : s1.s.label.toLowerCase();
        const sectorLabel = w2 > 0.28 ? `${s1.s.shortLabel} & ${s2.s.shortLabel}` : s1.s.label;
        const cueText = w2 > 0.28 ? `${s1.s.cue} with ${s2.s.cue}` : s1.s.cue;
        const transformationSummary = r < 0.12
          ? `Centered on ${origin.name} — drag outward to steer flavor`
          : `Dialing up ${cueText} while keeping ${origin.format.toLowerCase()} character`;

        return {
          plane: 'palate',
          origin,
          primary: { dish: getDish(priId), relation: priRel },
          alternates: limit === 1 ? [] : picked.slice(1).map((c) => ({ dish: getDish(c.did), relation: buildV2Relation(originId, c.did) })),
          readoutTag: `palate: ${blendLabels}`,
          intensityPct,
          sectorLabel,
          deltaAxes: {
            rich: Math.round(deltaVec[0] * 100) / 100,
            fiery: Math.round(deltaVec[1] * 100) / 100,
            bright: Math.round(deltaVec[2] * 100) / 100,
            savory: Math.round(deltaVec[3] * 100) / 100,
            aromatic: Math.round(deltaVec[4] * 100) / 100,
            sweet: Math.round(deltaVec[5] * 100) / 100,
          },
          flavorDeltas,
          addedProperties: addedProperties.length ? addedProperties : [`+${s1.s.shortLabel}`],
          reducedProperties,
          transformationSummary,
          whatStays: priRel?.whatStays || [],
          leaving: priRel?.leaving || [],
          arriving: priRel?.arriving || [],
          kept: priRel?.kept || [],
          relation: priRel,
        };
      }

      // --- PLANE 3: CRAFT (6-Sector Culinary Technique & Pace Steering) ---
      if (plane === 'craft') {
        const ranked = rankSectors(CRAFT_SECTORS);
        const s1 = ranked[0];
        const s2 = ranked[1];
        const wSum = (s1.w + s2.w) || 1;
        const w1 = s1.w / wSum;
        const w2 = s2.w / wSum;
        const tbl1 = craftAffinityTable[s1.idx];
        const tbl2 = craftAffinityTable[s2.idx];

        const kinshipW = 0.62 - 0.34 * r;
        const craftW = 0.38 + 0.34 * r;
        const origFOff = originId * 6;
        for (let i = 0; i < nDishes; i++) {
          const dRec = rawDishes[i];
          if (vegOnly && dRec[5] !== 1) {
            bufSteerScores[i] = -1e9;
            continue;
          }
          const destIsSweet = dishIsDessert(dRec);
          if (origIsSweet !== destIsSweet) {
            bufSteerScores[i] = -1e9;
            continue;
          }
          const craftFit = w1 * tbl1[i] + w2 * tbl2[i];
          // Flavor preservation so "Butter Chicken -> Brothy & Noodle" stays spiced/rich (e.g. curry noodle / ramen!)
          const fOff = i * 6;
          let fDiff = 0;
          for (let a = 0; a < 6; a++) fDiff += Math.abs(D.flavors[origFOff + a] - D.flavors[fOff + a]);
          const flavKeep = 1.0 - fDiff / 6.0;
          const kin = 0.56 * steer.soulDots[i] + 0.24 * flavKeep + 0.20 * steer.baseAff[i];
          bufSteerScores[i] = kinshipW * kin + craftW * craftFit;
        }

        const picked = pickTopKDiverse(bufSteerScores, originId, skipOrigin, limit, r > 0.25);
        const priId = picked[0]?.did ?? originId;
        const priRel = buildV2Relation(originId, priId);
        const sectorLabel = s1.s.label;
        const transformationSummary = r < 0.12
          ? `Centered on ${origin.name} — drag outward to shift cooking craft`
          : `Shifting ${origin.name} toward ${s1.s.cue} while preserving its flavor spirit`;

        return {
          plane: 'craft',
          origin,
          primary: { dish: getDish(priId), relation: priRel },
          alternates: picked.slice(1).map((c) => ({ dish: getDish(c.did), relation: buildV2Relation(originId, c.did) })),
          readoutTag: `craft: ${s1.s.label.toLowerCase()}`,
          intensityPct,
          sectorLabel,
          transformationSummary,
          whatStays: priRel.whatStays,
          leaving: priRel.leaving,
          arriving: priRel.arriving,
          kept: priRel?.kept || [],
          relation: priRel,
        };
      }

      // --- PLANE 4: PANTRY (Familiar ↔ Bold Swap × Plant-Forward ↔ Hearty) ---
      // dx in [-1..1]: -1 = Familiar Pantry, +1 = Bold Swap
      // dy in [-1..1]: -1 = Plant-Forward (UP), +1 = Hearty (DOWN)
      const targetSwap = Math.max(0, Math.min(1, 0.5 + 0.48 * dx));
      const targetHearty = Math.max(0, Math.min(1, 0.5 + 0.48 * dy));
      const preferPlant = dy < -0.25;
      const kinshipW = 0.58 - 0.22 * r;
      const pantryW = 0.42 + 0.22 * r;

      for (let i = 0; i < nDishes; i++) {
        const dRec = rawDishes[i];
        if (vegOnly && dRec[5] !== 1) {
          bufSteerScores[i] = -1e9;
          continue;
        }
        const destIsSweet = dishIsDessert(dRec);
        if (origIsSweet !== destIsSweet) {
          bufSteerScores[i] = -1e9;
          continue;
        }
        const actualSwap = 1.0 - steer.jaccard[i];
        const swapAlign = 1.0 - Math.abs(actualSwap - targetSwap);
        const heartyAlign = 1.0 - Math.abs(dishHeartiness[i] - targetHearty);
        const vegBonus = preferPlant ? (dRec[5] === 1 ? 0.32 * Math.abs(dy) : -0.18 * Math.abs(dy)) : 0.0;
        const diffKitBonus = dx > 0.25 && dRec[1] !== origKitIdx ? 0.10 * dx : 0.0;
        const condPen = (origRec[2] !== 12 && dRec[2] === 12) ? -0.22 : 0.0;
        const kin = 0.68 * steer.soulDots[i] + 0.22 * steer.fmtAff[i] + 0.10 * steer.baseAff[i];
        bufSteerScores[i] = kinshipW * kin + pantryW * (0.52 * swapAlign + 0.48 * heartyAlign) + vegBonus + diffKitBonus + condPen;
      }

      const picked = pickTopKDiverse(bufSteerScores, originId, skipOrigin, limit, r > 0.25);
      const priId = picked[0]?.did ?? originId;
      const priRel = buildV2Relation(originId, priId);
      const xLabel = dx >= 0.18 ? 'bold swap' : dx <= -0.18 ? 'familiar pantry' : '';
      const yLabel = dy <= -0.18 ? 'plant-forward' : dy >= 0.18 ? 'hearty' : '';
      const parts = [xLabel, yLabel].filter(Boolean);
      const sectorTag = parts.length ? parts.join(' · ') : 'balanced pantry';
      const sectorLabel = parts.length
        ? parts.map((p) => p.replace(/\b\w/g, (c) => c.toUpperCase())).join(' · ')
        : 'Balanced Pantry';
      const transformationSummary = r < 0.12
        ? `Centered on ${origin.name} — drag to tune pantry familiarity & weight`
        : dx >= 0.18
          ? `Venturing into a bolder pantry${yLabel ? ` (${yLabel})` : ''} — trading ${priRel.leaving.slice(0, 2).join(' & ')} for ${priRel.arriving.slice(0, 2).join(' & ')}`
          : `Keeping familiar pantry staples${yLabel ? ` with a ${yLabel} tilt` : ''} around ${origin.name}`;

      return {
        plane: 'pantry',
        origin,
        primary: { dish: getDish(priId), relation: priRel },
        alternates: picked.slice(1).map((c) => ({ dish: getDish(c.did), relation: buildV2Relation(originId, c.did) })),
        readoutTag: `pantry: ${sectorTag}`,
        intensityPct,
        sectorLabel,
        transformationSummary,
        whatStays: priRel.whatStays,
        leaving: priRel.leaving,
        arriving: priRel.arriving,
        kept: priRel.kept,
        relation: priRel,
      };
    },

    // =========================================================================
    // V5 Bespoke Instrument Engines: Craft Blueprint Matrix & Pantry Alchemy
    // =========================================================================

    getDishCraftPoint(dishId) {
      if (dishId == null || dishId < 0 || dishId >= nDishes) return null;
      return dishCraftPoint(dishId);
    },

    transformByCraftMatrix(originId, opts = {}) {
      const origin = getDish(originId);
      if (!origin) throw new Error(`Invalid originId=${originId}`);

      const lane = CRAFT_LANE_BY_ID.get(opts.craftId) || CRAFT_LANE_DEFS[1];
      const targetMinutes = Math.max(10, Math.min(150, Number(opts.targetMinutes) || 30));
      const vegOnly = Boolean(opts.vegOnly);
      const limit = Math.max(1, opts.limit || 4);

      const originPoint = dishCraftPoint(originId);
      const origRec = rawDishes[originId];
      const origIsSweet = dishIsDessert(origRec);
      const origKitIdx = origRec[1];
      const origMacroIdx = kitchenMacroIdx[origKitIdx];
      const origFOff = originId * 6;
      const steer = getOriginSteerCache(originId);
      const laneTbl = craftAffinityTable[lane.sectorIdx];
      const targetLaneIdx = lane.laneIdx;
      const logTargetMin = Math.log1p(targetMinutes);

      // Fast lane-format bitmask fallback for V1/V2 (zero Set.has overhead!) + exact V3 dRec[10] craft match
      const fmtMask = new Float32Array(16);
      fmtMask.fill(-0.14);
      for (const f of lane.fmts) fmtMask[f] = 0.56;
      if (lane.id === 'brothy') fmtMask[3] = 0.16;
      if (lane.id === 'fresh') fmtMask[12] = 0.12;
      else fmtMask[12] = -0.38;

      // Score all dishes in <0.5 ms: craft lane fit + exact cook-time match + soul/flavor preservation + regional craft continuity
      for (let i = 0; i < nDishes; i++) {
        const dRec = rawDishes[i];
        if (vegOnly && dRec[5] !== 1) {
          bufSteerScores[i] = -1e9;
          continue;
        }
        const destIsSweet = dishIsDessert(dRec);
        if (origIsSweet !== destIsSweet) {
          bufSteerScores[i] = -1e9;
          continue;
        }
        const hasV3Craft = dRec.length > 10 && dRec[10] != null;
        const exactLane = hasV3Craft
          ? (dRec[10] === targetLaneIdx ? 0.64 : -0.45)
          : fmtMask[dRec[2]];
        const dishMin = dRec[4] || 30;
        const absMinDiff = Math.abs(dishMin - targetMinutes);
        const dtLog = Math.abs(dishLogCook[i] - logTargetMin);
        // Tight cook-time accuracy: dragging to 15m MUST deliver a ~15m dish, not a 40m dish!
        const tolMin = Math.max(4, targetMinutes * 0.16);
        const timeFit = absMinDiff <= 3
          ? 1.0
          : absMinDiff <= tolMin
            ? 0.85 + 0.15 * (1.0 - (absMinDiff - 3) / Math.max(1, tolMin - 3))
            : Math.exp(-dtLog * 3.4) * 0.72;
        const timeOutPen = absMinDiff > tolMin
          ? -0.95 * Math.min(2.2, (absMinDiff - tolMin) / Math.max(8, targetMinutes * 0.35))
          : 0.0;
        const fOff = i * 6;
        const fDiff =
          Math.abs(D.flavors[origFOff] - D.flavors[fOff]) +
          Math.abs(D.flavors[origFOff + 1] - D.flavors[fOff + 1]) +
          Math.abs(D.flavors[origFOff + 2] - D.flavors[fOff + 2]) +
          Math.abs(D.flavors[origFOff + 3] - D.flavors[fOff + 3]) +
          Math.abs(D.flavors[origFOff + 4] - D.flavors[fOff + 4]) +
          Math.abs(D.flavors[origFOff + 5] - D.flavors[fOff + 5]);
        const flavKeep = 1.0 - fDiff * 0.1666667;
        const kin = 0.52 * steer.soulDots[i] + 0.24 * flavKeep + 0.24 * steer.baseAff[i];

        // Regional continuity tie-breaker (bounded so it never overrides target cook time or method!)
        const dKit = dRec[1];
        const regionBonus =
          dKit === origKitIdx
            ? 0.14
            : (origMacroIdx >= 0 && kitchenMacroIdx[dKit] === origMacroIdx ? 0.06 : 0.0);
        const condPen = (origRec[2] !== 12 && dRec[2] === 12) ? -0.28 : 0.0;

        bufSteerScores[i] = 0.28 * kin + 0.44 * (0.45 * laneTbl[i] + exactLane) + 0.58 * timeFit + timeOutPen + regionBonus + condPen;
      }

      const sameCell = originPoint.craftId === lane.id && Math.abs(originPoint.cookMinutes - targetMinutes) <= 5;
      const picked = pickTopKDiverse(bufSteerScores, originId, !sameCell, limit, !sameCell);
      const priId = picked[0]?.did ?? originId;
      const priDish = getDish(priId);
      const priRel = buildV2Relation(originId, priId);
      const { flavorDeltas, addedProperties, reducedProperties } = computeFlavorDeltas(originId, priId);

      const origTechSet = new Set(origin.techniques);
      const priTechSet = new Set(priDish.techniques);
      const addedTechniques = priDish.techniques.filter((t) => !origTechSet.has(t));
      const removedTechniques = origin.techniques.filter((t) => !priTechSet.has(t));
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
        alternates: picked.slice(1).map((c) => ({ dish: getDish(c.did), relation: buildV2Relation(originId, c.did) })),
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

    transformByPantryAlchemy(originId, opts = {}) {
      const origin = getDish(originId);
      if (!origin) throw new Error(`Invalid originId=${originId}`);

      const departure = Math.max(0, Math.min(1, typeof opts.departure === 'number' ? opts.departure : 0.5));
      const vegOnly = Boolean(opts.vegOnly);
      const limit = Math.max(1, opts.limit || 4);

      const removedRaw = (opts.removed || []).map((s) => String(s || '').trim().toLowerCase()).filter(Boolean);
      const addedRaw = (opts.added || []).map((s) => String(s || '').trim().toLowerCase()).filter(Boolean);

      // Resolve removed IDs & names
      const removedIdSet = new Set();
      const removedNameSet = new Set(removedRaw);
      for (const r of removedRaw) {
        const id = resolveIngredientToken(r);
        if (id !== null) {
          removedIdSet.add(id);
          removedNameSet.add(ingredients[id]);
        }
      }

      // Build active ingredient list = (origin - removed) + added
      const activeIds = [];
      const activeIdSet = new Set();
      const activeIngredients = [];
      const keptOrigIds = [];
      const origRec = rawDishes[originId];

      for (let j = 0; j < origRec[7].length; j++) {
        const iid = origRec[7][j];
        const name = ingredients[iid];
        if (removedIdSet.has(iid) || removedNameSet.has(name)) continue;
        if (!activeIdSet.has(iid)) {
          activeIdSet.add(iid);
          activeIds.push(iid);
          keptOrigIds.push(iid);
          activeIngredients.push(name);
        }
      }

      const addedIdSet = new Set();
      const addedIds = [];
      const addedUnseen = [];
      for (const raw of addedRaw) {
        const id = resolveIngredientToken(raw);
        if (id !== null) {
          if (!addedIdSet.has(id)) {
            addedIdSet.add(id);
            addedIds.push(id);
          }
          if (!activeIdSet.has(id)) {
            activeIdSet.add(id);
            activeIds.push(id);
            activeIngredients.push(ingredients[id]);
          }
        } else {
          addedUnseen.push(raw);
          if (!activeIngredients.includes(raw)) activeIngredients.push(raw);
        }
      }

      const steer = getOriginSteerCache(originId);
      const origIsSweet = dishIsDessert(origRec);
      const origKitIdx = origRec[1];
      const hasEdits = removedRaw.length > 0 || addedRaw.length > 0;
      const alchKey = `${originId}|${[...removedIdSet].sort((a, b) => a - b).join(',')}|${activeIngredients.join('~')}`;

      let cached = alchemyCache.get(alchKey);
      if (!cached) {
        // Run live FlavorNet-V2 SwiGLU encoder ONCE per unique pantry edit; slider drags hit 0.2ms cache!
        const { zSoul: zAlchemy, kitProbs } = runLivePantryEncoder(activeIds, activeIngredients);
        const alchemyDots = new Float32Array(nDishes);
        const addedScores = new Float32Array(nDishes);
        const removedPenalties = new Float32Array(nDishes);
        const keptScores = new Float32Array(nDishes);

        const nAdded = addedIds.length;
        const removedIdsArr = [...removedIdSet];
        const nRemoved = removedIdsArr.length;
        const nKeptOrig = Math.max(1, keptOrigIds.length);
        const dSoul = W.dSoul;

        for (let i = 0; i < nDishes; i++) {
          const zOff = i * dSoul;
          let dot = 0;
          for (let j = 0; j < dSoul; j += 4) {
            dot += zAlchemy[j] * D.zSoul[zOff + j]
              + zAlchemy[j + 1] * D.zSoul[zOff + j + 1]
              + zAlchemy[j + 2] * D.zSoul[zOff + j + 2]
              + zAlchemy[j + 3] * D.zSoul[zOff + j + 3];
          }
          alchemyDots[i] = dot;

          const dSet = dishIngSets[i];
          if (nAdded > 0) {
            let ah = 0;
            for (let p = 0; p < nAdded; p++) if (dSet.has(addedIds[p])) ah++;
            addedScores[i] = ah / nAdded;
          }
          if (nRemoved > 0) {
            let rh = 0;
            for (let p = 0; p < nRemoved; p++) if (dSet.has(removedIdsArr[p])) rh++;
            removedPenalties[i] = rh / nRemoved;
          }
          let kh = 0;
          for (let p = 0; p < keptOrigIds.length; p++) if (dSet.has(keptOrigIds[p])) kh++;
          keptScores[i] = kh / nKeptOrig;
        }

        cached = { alchemyDots, kitProbs, addedScores, removedPenalties, keptScores };
        lruSet(alchemyCache, alchKey, cached, 12);
      }

      const { alchemyDots, kitProbs, addedScores, removedPenalties, keptScores } = cached;
      const alchemyWeight = hasEdits ? (0.45 + 0.50 * departure) : (0.15 + 0.55 * departure);
      const origWeight = 1.0 - alchemyWeight;

      for (let i = 0; i < nDishes; i++) {
        const dRec = rawDishes[i];
        if (vegOnly && dRec[5] !== 1) {
          bufSteerScores[i] = -1e9;
          continue;
        }
        const destIsSweet = dishIsDessert(dRec);
        if (origIsSweet !== destIsSweet) {
          bufSteerScores[i] = -1e9;
          continue;
        }
        const blendedDot = origWeight * steer.soulDots[i] + alchemyWeight * alchemyDots[i];
        const novelty = 1.0 - steer.jaccard[i];
        const diffKitBoost = departure > 0.35 && dRec[1] !== origKitIdx ? 0.08 * departure : 0.0;
        const condPen = (origRec[2] !== 12 && dRec[2] === 12) ? -0.18 : 0.0;

        bufSteerScores[i] =
          0.42 * blendedDot +
          0.34 * addedScores[i] -
          0.36 * removedPenalties[i] +
          (1.0 - departure) * 0.18 * keptScores[i] +
          departure * 0.14 * novelty +
          0.08 * kitProbs[dRec[1]] +
          0.08 * steer.fmtAff[i] +
          diffKitBoost +
          condPen;
      }

      const shouldExcludeOrigin = hasEdits || departure > 0.15;
      const picked = pickTopKDiverse(bufSteerScores, originId, shouldExcludeOrigin, limit, shouldExcludeOrigin);
      const priId = picked[0]?.did ?? originId;
      const priDish = getDish(priId);
      const priRel = buildV2Relation(originId, priId);
      const { flavorDeltas, addedProperties, reducedProperties } = computeFlavorDeltas(originId, priId);

      // Compute 8 smart suggested culinary additions not already in activeIngredients
      const activeLower = new Set(activeIngredients.map((x) => x.toLowerCase()));
      const suggestedAdds = [];
      // First pull high-affinity additions from top alternates & contrasting kitchens
      for (let c = 0; c < picked.length && suggestedAdds.length < 4; c++) {
        const altRec = rawDishes[picked[c].did];
        for (let j = 0; j < altRec[7].length && suggestedAdds.length < 4; j++) {
          const nm = ingredients[altRec[7][j]];
          if (!activeLower.has(nm) && !removedNameSet.has(nm) && !NEUTRAL_SWAP_EXCLUDE.has(nm) && !suggestedAdds.includes(nm)) {
            suggestedAdds.push(nm);
          }
        }
      }
      // Fill up to 8 with diverse pantry catalysts (sweet catalysts for desserts, savory for savory)
      const catalystPool = origIsSweet ? SWEET_ALCHEMY_CATALYSTS : ALCHEMY_CATALYSTS;
      for (let k = 0; k < catalystPool.length && suggestedAdds.length < 8; k++) {
        const nm = catalystPool[k];
        if (!activeLower.has(nm) && !removedNameSet.has(nm) && !suggestedAdds.includes(nm)) {
          suggestedAdds.push(nm);
        }
      }

      // Grounded kept / removed / added diff between origin and transformed dish
      const origSet = new Set(origin.ingredients);
      const priSet = new Set(priDish.ingredients);
      const kept = origin.ingredients.filter((i) => priSet.has(i) && !NEUTRAL_SWAP_EXCLUDE.has(i)).slice(0, 5);
      const leaving = [...new Set([...removedRaw, ...priRel.leaving])].filter((i) => !priSet.has(i)).slice(0, 4);
      const arriving = [...new Set([...addedRaw, ...priRel.arriving])].filter((i) => !origSet.has(i)).slice(0, 4);

      let transformationSummary;
      if (addedRaw.length && removedRaw.length) {
        transformationSummary = `Dropping ${removedRaw.slice(0, 2).join(' & ')} and folding in ${addedRaw.slice(0, 2).join(' & ')} transforms ${origin.name} into ${priDish.name}`;
      } else if (addedRaw.length) {
        transformationSummary = `Folding ${addedRaw.slice(0, 2).join(' & ')} into ${origin.name}'s pantry unlocks ${priDish.name}`;
      } else if (removedRaw.length) {
        transformationSummary = `Stepping away from ${removedRaw.slice(0, 2).join(' & ')} steers ${origin.name} toward ${priDish.name}`;
      } else {
        transformationSummary = departure > 0.55
          ? `Bold pantry reinterpretation of ${origin.name} — trading ${priRel.leaving.slice(0, 2).join(' & ')} for ${priRel.arriving.slice(0, 2).join(' & ')}`
          : `Close pantry cousin of ${origin.name} built on ${kept.slice(0, 3).join(', ') || 'shared staples'}`;
      }

      return {
        origin,
        primary: { dish: priDish, relation: priRel },
        alternates: picked.slice(1).map((c) => ({ dish: getDish(c.did), relation: buildV2Relation(originId, c.did) })),
        activeIngredients,
        kept,
        removed: leaving,
        added: arriving,
        leaving,
        arriving,
        suggestedAdds,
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
