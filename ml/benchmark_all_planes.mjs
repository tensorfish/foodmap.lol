#!/usr/bin/env node
/**
 * Comprehensive 3-Plane ML Benchmark Suite for foodmap.lol (Globe · Flavor · Method)
 *
 * Quantitatively measures correctness, accuracy, precision, disentanglement,
 * monotonicity, invariant preservation, and 60fps latency across all 3 instruments.
 *
 * Usage:
 *   node ml/benchmark_all_planes.mjs [--json out.json] [--verbose]
 */

import fs from 'node:fs/promises';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const MODEL_DIR = path.resolve(__dirname, '../app/public/model');
const ENGINE_PATH = path.join(MODEL_DIR, 'flavorEngine.js');

const VERBOSE = process.argv.includes('--verbose');
const jsonArgIdx = process.argv.indexOf('--json');
const JSON_OUT = jsonArgIdx >= 0 ? process.argv[jsonArgIdx + 1] : null;

// Diverse 48-dish benchmark anchor panel spanning every course, protein, region, craft, and spice level
const BENCHMARK_ANCHORS = [
  // Curries / Stews / Braises
  'Butter Chicken', 'Boeuf Bourguignon', 'Beef Rendang', 'Moroccan Lamb Tagine',
  'Thai Green Curry Chicken', 'Chana Masala', 'Dal Makhani', 'Feijoada',
  // Noodle Soups & Broths
  'Tonkotsu Ramen', 'Pho Bo', 'Tom Yum Goong', 'French Onion Soup', 'Borscht', 'Clam Chowder',
  // Dry Noodles & Pasta
  'Pad Thai', 'Cacio e Pepe', 'Spaghetti Carbonara', 'Char Kway Teow', 'Dan Dan Noodles',
  // Rice Dishes
  'Hyderabadi Biryani', 'Paella Valenciana', 'Nasi Goreng', 'Bibimbap', 'Hong Kong Clay Pot Rice',
  // Dumplings & Stuffed
  'Polish Pierogi Ruskie', 'Xiao Long Bao', 'Japanese Pork Gyoza', 'Empanadas',
  // Grilled / Charred / BBQ
  'Chicken Satay', 'Bulgogi', 'Peking Duck', 'Grilled Octopus', 'Carne Asada',
  // Crisp & Fried
  'Tonkatsu Pork', 'Fish and Chips', 'Falafel', 'Korean Fried Chicken',
  // Fresh & Raw / Salads
  'Peruvian Ceviche', 'Caesar Salad', 'Som Tum', 'Gazpacho',
  // Flatbread / Handheld / Vegetarian
  'Margherita Pizza', 'Banh Mi', 'Shakshuka',
  // Desserts & Frozen Sweets
  'Apple Pie', 'Tiramisu', 'Chocolate Mousse', 'Crème Brûlée',
];

const GLOBE_TARGET_COUNTRIES = [
  'jp', 'th', 'vn', 'cn', 'in', 'kr', 'my', 'id',
  'it', 'fr', 'es', 'de', 'gr', 'tr', 'pl', 'gb',
  'mx', 'pe', 'br', 'us', 'ma', 'lb', 'et', 'ng',
];

const PALATE_DIRS = [
  { id: 'spicy',    axisIdx: 1, dx:  0.000, dy: -1.000 },
  { id: 'rich',     axisIdx: 0, dx:  0.866, dy: -0.500 },
  { id: 'savory',   axisIdx: 3, dx:  0.866, dy:  0.500 },
  { id: 'sweet',    axisIdx: 5, dx:  0.000, dy:  1.000 },
  { id: 'tangy',    axisIdx: 2, dx: -0.866, dy:  0.500 },
  { id: 'aromatic', axisIdx: 4, dx: -0.866, dy: -0.500 },
];

const METHOD_PROBES = [
  { craftId: 'fresh',   times: [10, 18] },
  { craftId: 'skillet', times: [15, 30] },
  { craftId: 'charred', times: [20, 45] },
  { craftId: 'crisp',   times: [20, 35] },
  { craftId: 'brothy',  times: [25, 60] },
  { craftId: 'baked',   times: [35, 75] },
  { craftId: 'simmer',  times: [60, 150, 240] },
];

const FLAVOR_KEYS = ['rich', 'fiery', 'bright', 'savory', 'aromatic', 'sweet'];

// Simple culinary meat/seafood detector on titles for ground-truth retention checks
const MEAT_PATTERNS = [
  ['chicken', /\b(chicken|poulet|pollo|ayam|tori|murgh|dak|gai|tavuk|frango)\b/i],
  ['duck',    /\b(duck|canard|pato|ente|anatra|bebek|kamo)\b/i],
  ['beef',    /\b(beef|brisket|oxtail|short ribs?|steak|boeuf|carne asada|manzo|gyu|bulgogi|galbi|kalbi|stroganoff|rendang)\b/i],
  ['pork',    /\b(pork|bacon|ham|prosciutto|chorizo|carnitas|char siu|tonkatsu|chashu|porchetta|lechon|al pastor|sausage)\b/i],
  ['lamb',    /\b(lamb|mutton|agneau|cordero|agnello|kuzu|gosht|kleftiko)\b/i],
  ['shrimp',  /\b(shrimp|prawn|prawns|gambas|camaron|ebi|scampi|crevettes?)\b/i],
  ['fish',    /\b(fish|salmon|tuna|cod|halibut|trout|bass|snapper|mackerel|sardine|herring|catfish|tilapia|haddock|bacalhau|bacalao|pescado|poisson|ikan)\b/i],
  ['crab',    /\b(crab|crabs|crabe|cangrejo)\b/i],
  ['lobster', /\b(lobster|homard|langosta)\b/i],
  ['clam',    /\b(clam|clams|vongole|almejas?)\b/i],
  ['octopus', /\b(octopus|pulpo|polpo|tako)\b/i],
  ['squid',   /\b(squid|calamari|calamares)\b/i],
];

const CONDIMENT_RE = /\b(sauce|salsa|chutney|relish|dressing|vinaigrette|dip|aioli|pesto|chimichurri|sambal|marinade|glaze|gravy|butter|oil|paste|mayo|mayonnaise|ketchup|mustard|harissa|zhoug|nam prik)\b/i;

function detectTitleMeats(name) {
  const hits = [];
  for (const [k, rx] of MEAT_PATTERNS) {
    if (rx.test(name)) hits.push(k);
  }
  return hits;
}

function dishHasMeat(dish, meatKey) {
  const rx = MEAT_PATTERNS.find(([k]) => k === meatKey)?.[1];
  if (!rx) return false;
  if (rx.test(dish.name)) return true;
  if (Array.isArray(dish.ingredients)) {
    return dish.ingredients.some((ing) => rx.test(ing));
  }
  return false;
}

function isCondimentLike(dish) {
  return dish.format === 'Dip & Small Plate' && CONDIMENT_RE.test(dish.name);
}

function flavorVec(d) {
  return FLAVOR_KEYS.map((k) => Number(d.flavor?.[k] ?? 0.5));
}

function flavorSim(a, b) {
  const va = flavorVec(a), vb = flavorVec(b);
  let diff = 0;
  for (let i = 0; i < 6; i++) diff += Math.abs(va[i] - vb[i]);
  return 1 - diff / 6;
}

function pct(num, den) {
  return den > 0 ? Number(((100 * num) / den).toFixed(2)) : 0;
}

async function main() {
  const { loadFlavorEngine } = await import(ENGINE_PATH);
  const engine = await loadFlavorEngine(MODEL_DIR);
  const stats = engine.getStats();

  const findDish = (q) => {
    const hits = engine.searchDishes(q, { limit: 12 });
    return hits.find((d) => d.name.toLowerCase() === q.toLowerCase()) || hits[0];
  };

  const anchors = [];
  const missing = [];
  for (const q of BENCHMARK_ANCHORS) {
    const d = findDish(q);
    if (d) anchors.push(d);
    else missing.push(q);
  }

  // Pre-build per-country dish lists for availability checks
  const countryDishes = new Map();
  for (const cid of GLOBE_TARGET_COUNTRIES) {
    const ks = engine.getKitchensForCountry(cid);
    if (!ks.length) continue;
    const all = [];
    for (const k of ks) {
      all.push(...engine.searchDishes('', { kitchenId: k.id, limit: 5000 }));
    }
    countryDishes.set(cid, all);
  }

  // =========================================================================
  // 1. GLOBE TRANSLATION BENCHMARK
  // =========================================================================
  const globe = {
    pairs: 0,
    emptyRoutes: 0,
    equivalentConflicts: 0,
    samePolarity: 0,
    sameCategory: 0,
    catAvail: 0,
    sameFormatOrCraft: 0,
    sameCourse: 0,
    meatAvail: 0,
    meatRetained: 0,
    vegOrigins: 0,
    vegRetained: 0,
    mildOrigins: 0,
    mildClean: 0,
    spicyOrigins: 0,
    spicyRetained: 0,
    condimentLeaks: 0,
    nonCondimentOrigins: 0,
    tier12Count: 0,
    flavSimSum: 0,
    top5UniqueSum: 0,
    top5TotalSlots: 0,
    misses: [],
  };

  const tG0 = performance.now();
  for (const orig of anchors) {
    const oMeats = detectTitleMeats(orig.name);
    const oSweet = orig.course === 'Sweet & Bakery';
    const oMild = (orig.flavor?.fiery ?? 0) <= 0.16 && !oSweet;
    const oSpicy = (orig.flavor?.fiery ?? 0) >= 0.45 && !oSweet;
    const oCond = isCondimentLike(orig);

    for (const cid of GLOBE_TARGET_COUNTRIES) {
      if (orig.countryId === cid) continue;
      const pool = countryDishes.get(cid);
      if (!pool || !pool.length) continue;

      const res = engine.transformFromOrigin(orig.id, { plane: 'globe', targetCountryId: cid, limit: 5 });
      const pri = res.primary?.dish;
      if (!pri) {
        globe.emptyRoutes++;
        globe.misses.push(`NO_MATCH: ${orig.name} -> ${cid}`);
        continue;
      }
      globe.pairs++;

      const pSweet = pri.course === 'Sweet & Bakery';
      if (oSweet === pSweet) globe.samePolarity++;
      else globe.misses.push(`POLARITY: ${orig.name} -> ${cid}:${pri.name}`);

      if (orig.course === pri.course) globe.sameCourse++;
      if (orig.format === pri.format || orig.craftId === pri.craftId) globe.sameFormatOrCraft++;
      const hasCat = pool.some((d) => (d.course === 'Sweet & Bakery') === oSweet && d.category === orig.category);
      if (hasCat) {
        globe.catAvail++;
        if (pri.category === orig.category) globe.sameCategory++;
        else globe.misses.push(`CAT_MISS: ${orig.name} [${orig.category}] -> ${cid}:${pri.name} [${pri.category}]`);
      }
      globe.flavSimSum += flavorSim(orig, pri);

      const tier = res.relation?.kinshipTier ?? 4;
      if (tier <= 2) {
        globe.tier12Count++;
        if (orig.course !== pri.course || orig.isVegetarian !== pri.isVegetarian
          || !orig.techniques.some((t) => pri.techniques.includes(t))
          || !orig.ingredients.some((i) => pri.ingredients.includes(i))) {
          globe.equivalentConflicts++;
          globe.misses.push(`EQUIVALENT_CONFLICT: ${orig.name} -> ${cid}:${pri.name}`);
        }
      }

      if (!oCond) {
        globe.nonCondimentOrigins++;
        if (isCondimentLike(pri)) {
          globe.condimentLeaks++;
          globe.misses.push(`CONDIMENT: ${orig.name} -> ${cid}:${pri.name}`);
        }
      }

      if (orig.isVegetarian && !oSweet) {
        const hasVeg = pool.some((d) => d.isVegetarian && d.course !== 'Sweet & Bakery');
        if (hasVeg) {
          globe.vegOrigins++;
          if (pri.isVegetarian) globe.vegRetained++;
          else globe.misses.push(`VEG_DROP: ${orig.name} -> ${cid}:${pri.name}`);
        }
      }

      if (oMeats.length > 0 && !oSweet) {
        const avail = pool.some((d) => d.course !== 'Sweet & Bakery' && oMeats.some((m) => dishHasMeat(d, m)));
        if (avail) {
          globe.meatAvail++;
          if (oMeats.some((m) => dishHasMeat(pri, m))) globe.meatRetained++;
          else globe.misses.push(`MEAT_MISS: ${orig.name} (${oMeats}) -> ${cid}:${pri.name}`);
        }
      }

      if (oMild) {
        globe.mildOrigins++;
        if ((pri.flavor?.fiery ?? 0) <= 0.38) globe.mildClean++;
        else globe.misses.push(`SPICE_LEAK: ${orig.name} (fiery=${orig.flavor.fiery.toFixed(2)}) -> ${cid}:${pri.name} (fiery=${pri.flavor.fiery.toFixed(2)})`);
      }
      if (oSpicy) {
        globe.spicyOrigins++;
        if ((pri.flavor?.fiery ?? 0) >= 0.30) globe.spicyRetained++;
        else globe.misses.push(`SPICE_DROP: ${orig.name} (fiery=${orig.flavor.fiery.toFixed(2)}) -> ${cid}:${pri.name} (fiery=${pri.flavor.fiery.toFixed(2)})`);
      }

      const all5 = [pri, ...(res.alternates || []).map((a) => a.dish)].filter(Boolean);
      const uniqNames = new Set(all5.map((d) => d.name.toLowerCase()));
      globe.top5UniqueSum += uniqNames.size;
      globe.top5TotalSlots += all5.length;
    }
  }
  const globeMs = (performance.now() - tG0) / Math.max(1, globe.pairs);

  // =========================================================================
  // 2. FLAVOR (PALATE) STEERING BENCHMARK
  // =========================================================================
  const palate = {
    pulls: 0,
    unsatPulls: 0,
    posDeltaHits: 0,
    strongLiftPulls: 0,
    strongLiftHits: 0,
    axisDominantHits: 0,
    axisTop2Hits: 0,
    offAxisDriftSum: 0,
    targetDeltaSum: 0,
    samePolarity: 0,
    sameCategory: 0,
    sameCourse: 0,
    sameCraftOrCompat: 0,
    meatAnchors: 0,
    meatRetained: 0,
    vegAnchors: 0,
    vegRetained: 0,
    condimentLeaks: 0,
    nonCondimentPulls: 0,
    monoChains: 0,
    monoPass: 0,
    progressionPass: 0,
    misses: [],
  };

  const tP0 = performance.now();
  const RADII = [0.35, 0.65, 0.95];
  for (const orig of anchors) {
    engine.warmOriginCache(orig.id);
    const oV = flavorVec(orig);
    const oMeats = detectTitleMeats(orig.name);
    const oSweet = orig.course === 'Sweet & Bakery';
    const oCond = isCondimentLike(orig);

    for (const dir of PALATE_DIRS) {
      const chainVals = [];
      const chainIds = [];

      for (const r of RADII) {
        const res = engine.transformFromOrigin(orig.id, {
          plane: 'palate',
          dx: dir.dx * r,
          dy: dir.dy * r,
          limit: 4,
        });
        const pri = res.primary?.dish;
        if (!pri) continue;
        palate.pulls++;

        const tV = flavorVec(pri);
        const targetVal = tV[dir.axisIdx];
        const origVal = oV[dir.axisIdx];
        const delta = targetVal - origVal;
        chainVals.push(targetVal);
        chainIds.push(pri.id);

        if (origVal < 0.85) {
          palate.unsatPulls++;
          palate.targetDeltaSum += delta;
          if (delta > 0.01) palate.posDeltaHits++;
          else if (r === 0.95) {
            palate.misses.push(`NO_LIFT: ${orig.name} +${dir.id} (r=${r}) -> ${pri.name} (${origVal.toFixed(2)} -> ${targetVal.toFixed(2)})`);
          }
          if (r === 0.95) {
            palate.strongLiftPulls++;
            if (delta >= 0.12 || targetVal >= 0.82) palate.strongLiftHits++;
            else palate.misses.push(`WEAK_LIFT: ${orig.name} +${dir.id} -> ${pri.name} (${origVal.toFixed(2)} -> ${targetVal.toFixed(2)})`);
          }

          // Check axis dominance: is target axis the biggest positive shift?
          const deltas = tV.map((v, k) => ({ k, d: v - oV[k] })).sort((a, b) => b.d - a.d);
          if (deltas[0].k === dir.axisIdx && delta > 0) palate.axisDominantHits++;
          if ((deltas[0].k === dir.axisIdx || deltas[1].k === dir.axisIdx) && delta > 0) palate.axisTop2Hits++;

          // Off-axis drift (mean absolute change on the OTHER 5 axes)
          let off = 0;
          for (let k = 0; k < 6; k++) if (k !== dir.axisIdx) off += Math.abs(tV[k] - oV[k]);
          palate.offAxisDriftSum += off / 5;
        }

        const pSweet = pri.course === 'Sweet & Bakery';
        if (oSweet === pSweet) palate.samePolarity++;
        else palate.misses.push(`PALATE_POLARITY: ${orig.name} +${dir.id} -> ${pri.name}`);

        if (orig.course === pri.course) palate.sameCourse++;
        if (orig.category === pri.category) palate.sameCategory++;
        if (orig.craftId === pri.craftId || (orig.craftId !== 'fresh' && pri.craftId !== 'fresh')) {
          palate.sameCraftOrCompat++;
        }

        if (!oCond) {
          palate.nonCondimentPulls++;
          if (isCondimentLike(pri)) {
            palate.condimentLeaks++;
            palate.misses.push(`PALATE_CONDIMENT: ${orig.name} +${dir.id} -> ${pri.name}`);
          }
        }

        if (oMeats.length > 0 && !oSweet) {
          palate.meatAnchors++;
          if (oMeats.some((m) => dishHasMeat(pri, m))) palate.meatRetained++;
        }
        if (orig.isVegetarian && !oSweet) {
          palate.vegAnchors++;
          if (pri.isVegetarian) palate.vegRetained++;
        }
      }

      if (chainVals.length === 3 && oV[dir.axisIdx] < 0.85) {
        palate.monoChains++;
        if (chainVals[2] >= chainVals[1] - 0.03 && chainVals[1] >= chainVals[0] - 0.03 && chainVals[2] >= chainVals[0] - 0.01) {
          palate.monoPass++;
        }
        if (new Set(chainIds).size >= 2) palate.progressionPass++;
      }
    }
  }
  const palateMs = (performance.now() - tP0) / Math.max(1, palate.pulls);

  // =========================================================================
  // 3. METHOD (CRAFT × COOK-TIME) TRANSFORMATION BENCHMARK
  // =========================================================================
  const method = {
    probes: 0,
    exactLane: 0,
    timeWithinTol: 0,
    timeMaeSum: 0,
    timeLogErrSum: 0,
    samePolarity: 0,
    meatAnchors: 0,
    meatRetained: 0,
    vegAnchors: 0,
    vegRetained: 0,
    flavSimSum: 0,
    mildOrigins: 0,
    mildClean: 0,
    condimentLeaks: 0,
    nonCondimentProbes: 0,
    timeMonoChains: 0,
    timeMonoPass: 0,
    misses: [],
  };

  const tM0 = performance.now();
  for (const orig of anchors) {
    const oMeats = detectTitleMeats(orig.name);
    const oSweet = orig.course === 'Sweet & Bakery';
    const oMild = (orig.flavor?.fiery ?? 0) <= 0.16 && !oSweet;
    const oCond = isCondimentLike(orig);

    for (const mp of METHOD_PROBES) {
      // Skip non-existent dessert combos like savory brothy 60m for sweet desserts if none exist
      const chainMins = [];
      for (const mins of mp.times) {
        const res = engine.transformByCraftMatrix(orig.id, {
          craftId: mp.craftId,
          targetMinutes: mins,
          limit: 4,
        });
        const pri = res.primary?.dish;
        if (!pri) continue;
        method.probes++;
        chainMins.push(pri.cookMinutes);

        if (pri.craftId === mp.craftId) method.exactLane++;
        else method.misses.push(`LANE_MISS: ${orig.name} -> ${mp.craftId} ${mins}m got ${pri.name} (${pri.craftId} ${pri.cookMinutes}m)`);

        const absErr = Math.abs(pri.cookMinutes - mins);
        const tol = Math.max(8, mins * 0.28);
        method.timeMaeSum += absErr;
        method.timeLogErrSum += Math.abs(Math.log1p(pri.cookMinutes) - Math.log1p(mins));
        if (absErr <= tol) method.timeWithinTol++;
        else if (absErr > tol * 1.8) {
          method.misses.push(`TIME_MISS: ${orig.name} -> ${mp.craftId} ${mins}m got ${pri.name} (${pri.cookMinutes}m)`);
        }

        const pSweet = pri.course === 'Sweet & Bakery';
        if (oSweet === pSweet) method.samePolarity++;
        else method.misses.push(`METHOD_POLARITY: ${orig.name} -> ${mp.craftId} ${mins}m got ${pri.name}`);

        method.flavSimSum += flavorSim(orig, pri);

        if (!oCond) {
          method.nonCondimentProbes++;
          if (isCondimentLike(pri)) {
            method.condimentLeaks++;
            method.misses.push(`METHOD_CONDIMENT: ${orig.name} -> ${mp.craftId} ${mins}m got ${pri.name}`);
          }
        }

        if (oMeats.length > 0 && !oSweet) {
          method.meatAnchors++;
          if (oMeats.some((m) => dishHasMeat(pri, m))) method.meatRetained++;
        }
        if (orig.isVegetarian && !oSweet) {
          method.vegAnchors++;
          if (pri.isVegetarian) method.vegRetained++;
        }
        if (oMild) {
          method.mildOrigins++;
          if ((pri.flavor?.fiery ?? 0) <= 0.38) method.mildClean++;
        }
      }
      if (chainMins.length >= 2) {
        method.timeMonoChains++;
        let ok = true;
        for (let k = 1; k < chainMins.length; k++) {
          if (chainMins[k] < chainMins[k - 1] - 3) ok = false;
        }
        if (ok) method.timeMonoPass++;
      }
    }
  }
  const methodMs = (performance.now() - tM0) / Math.max(1, method.probes);

  const summary = {
    anchorsLoaded: anchors.length,
    anchorsMissing: missing,
    dishCount: stats.dishCount,
    globe: {
      pairs: globe.pairs,
      msPerPair: Number(globeMs.toFixed(3)),
      polarityPct: pct(globe.samePolarity, globe.pairs),
      emptyRoutes: globe.emptyRoutes,
      exactCategoryPct: pct(globe.sameCategory, globe.catAvail),
      exactCategoryAllRoutesPct: pct(globe.sameCategory, globe.pairs + globe.emptyRoutes),
      equivalentConflicts: globe.equivalentConflicts,
      coursePct: pct(globe.sameCourse, globe.pairs),
      formatOrCraftPct: pct(globe.sameFormatOrCraft, globe.pairs),
      tier12Pct: pct(globe.tier12Count, globe.pairs),
      meatRetentionPct: pct(globe.meatRetained, globe.meatAvail),
      vegRetentionPct: pct(globe.vegRetained, globe.vegOrigins),
      mildCleanPct: pct(globe.mildClean, globe.mildOrigins),
      spicyRetainedPct: pct(globe.spicyRetained, globe.spicyOrigins),
      condimentLeakPct: pct(globe.condimentLeaks, globe.nonCondimentOrigins),
      meanFlavorSim: Number((globe.flavSimSum / Math.max(1, globe.pairs)).toFixed(3)),
      top5UniquenessPct: pct(globe.top5UniqueSum, globe.top5TotalSlots),
    },
    flavor: {
      pulls: palate.pulls,
      msPerPull: Number(palateMs.toFixed(3)),
      polarityPct: pct(palate.samePolarity, palate.pulls),
      posDeltaHitPct: pct(palate.posDeltaHits, palate.unsatPulls),
      strongLiftAtMaxPct: pct(palate.strongLiftHits, palate.strongLiftPulls),
      axisDominantPct: pct(palate.axisDominantHits, palate.unsatPulls),
      axisTop2Pct: pct(palate.axisTop2Hits, palate.unsatPulls),
      meanTargetDelta: Number((palate.targetDeltaSum / Math.max(1, palate.unsatPulls)).toFixed(3)),
      meanOffAxisDrift: Number((palate.offAxisDriftSum / Math.max(1, palate.unsatPulls)).toFixed(3)),
      radialMonotonicityPct: pct(palate.monoPass, palate.monoChains),
      radialProgressionPct: pct(palate.progressionPass, palate.monoChains),
      exactCategoryPct: pct(palate.sameCategory, palate.pulls),
      courseRetentionPct: pct(palate.sameCourse, palate.pulls),
      thermalCompatPct: pct(palate.sameCraftOrCompat, palate.pulls),
      meatRetentionPct: pct(palate.meatRetained, palate.meatAnchors),
      vegRetentionPct: pct(palate.vegRetained, palate.vegAnchors),
      condimentLeakPct: pct(palate.condimentLeaks, palate.nonCondimentPulls),
    },
    method: {
      probes: method.probes,
      msPerProbe: Number(methodMs.toFixed(3)),
      polarityPct: pct(method.samePolarity, method.probes),
      exactLanePct: pct(method.exactLane, method.probes),
      timeWithinTolPct: pct(method.timeWithinTol, method.probes),
      timeMaeMin: Number((method.timeMaeSum / Math.max(1, method.probes)).toFixed(1)),
      timeLogErr: Number((method.timeLogErrSum / Math.max(1, method.probes)).toFixed(3)),
      timeMonotonicityPct: pct(method.timeMonoPass, method.timeMonoChains),
      meanFlavorSim: Number((method.flavSimSum / Math.max(1, method.probes)).toFixed(3)),
      mildCleanPct: pct(method.mildClean, method.mildOrigins),
      meatRetentionPct: pct(method.meatRetained, method.meatAnchors),
      vegRetentionPct: pct(method.vegRetained, method.vegAnchors),
      condimentLeakPct: pct(method.condimentLeaks, method.nonCondimentProbes),
    },
  };

  console.log('======================================================================');
  console.log('  FOODMAP.LOL — 3-PLANE ML ACCURACY & PRECISION BENCHMARK');
  console.log('======================================================================');
  console.log(JSON.stringify(summary, null, 2));

  if (VERBOSE) {
    console.log('\n--- SAMPLE GLOBE MISSES (first 20) ---');
    globe.misses.slice(0, 20).forEach((m) => console.log(' ', m));
    console.log('\n--- SAMPLE FLAVOR MISSES (first 20) ---');
    palate.misses.slice(0, 20).forEach((m) => console.log(' ', m));
    console.log('\n--- SAMPLE METHOD MISSES (first 20) ---');
    method.misses.slice(0, 20).forEach((m) => console.log(' ', m));
  }

  if (JSON_OUT) {
    await fs.writeFile(JSON_OUT, JSON.stringify({ summary, misses: { globe: globe.misses.slice(0, 80), flavor: palate.misses.slice(0, 80), method: method.misses.slice(0, 80) } }, null, 2));
    console.log(`\nSaved benchmark report to ${JSON_OUT}`);
  }
}

main().catch((err) => { console.error(err); process.exit(1); });
