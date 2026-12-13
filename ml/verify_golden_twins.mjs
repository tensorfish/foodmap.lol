#!/usr/bin/env node
/**
 * Golden Cross-Country Culinary Twins & Hard-Negative Verification Suite
 *
 * Evaluates 150 curated assertions from ml/golden_twins.json:
 *   - 90 Globe Cross-Country Culinary Twin assertions (iconic classics, thin countries, dietary/structural)
 *   - 15 Flavor Plane Directional assertions
 *   - 15 Method Plane Thermal Craft & Time assertions
 *   - 30 Hard-Negative Invariants (savory/sweet polarity, beef!=seafood, raw!=slow braise, veg!=meat)
 *
 * Usage:
 *   node ml/verify_golden_twins.mjs [--verbose] [--json out.json] [--min-twin-pct 88]
 */

import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const MODEL_DIR = process.env.MODEL_DIR ? path.resolve(process.env.MODEL_DIR) : path.join(ROOT_DIR, 'app/public/model');
const ENGINE_PATH = path.join(MODEL_DIR, 'flavorEngine.js');
const SPEC_PATH = path.join(__dirname, 'golden_twins.json');

const VERBOSE = process.argv.includes('--verbose');
const argVal = (flag) => {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 ? process.argv[idx + 1] : null;
};
const JSON_OUT = argVal('--json');
const MIN_TWIN_PCT = Number(argVal('--min-twin-pct') ?? 96);

const PALATE_DIRS = {
  spicy:    { axis: 'fiery',    dx:  0.000, dy: -1.000 },
  rich:     { axis: 'rich',     dx:  0.866, dy: -0.500 },
  savory:   { axis: 'savory',   dx:  0.866, dy:  0.500 },
  sweet:    { axis: 'sweet',    dx:  0.000, dy:  1.000 },
  tangy:    { axis: 'bright',   dx: -0.866, dy:  0.500 },
  aromatic: { axis: 'aromatic', dx: -0.866, dy: -0.500 },
};

const SEAFOOD_RE = /\b(fish|salmon|tuna|cod|shrimp|prawn|crab|lobster|clam|mussel|oyster|scallop|squid|calamari|octopus|sardine|herring|mackerel|trout|anchovy|bacalhau|bacalao|pescado|ikan|ebi|pulpo|polpo|unagi|sashimi|ceviche|white fish)\b/i;

function foldAscii(str) {
  return String(str || '')
    .toLowerCase()
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/ı/g, 'i')
    .replace(/ł/g, 'l')
    .replace(/ø/g, 'o')
    .replace(/đ/g, 'd')
    .replace(/æ/g, 'ae')
    .replace(/œ/g, 'oe')
    .replace(/ß/g, 'ss');
}

async function main() {
  const spec = JSON.parse(await fs.readFile(SPEC_PATH, 'utf8'));
  const { loadFlavorEngine } = await import(ENGINE_PATH);
  const engine = await loadFlavorEngine(MODEL_DIR);

  const findDish = (q, requireVegetarian = false) => {
    const hits = engine.searchDishes(q, { limit: 15 });
    const exact = hits.find((d) => d.name.toLowerCase() === q.toLowerCase());
    // Retention tests require an actual vegetarian origin, not a nearby search
    // result or a meat-stock recipe that happened to be mislabeled previously.
    if (requireVegetarian) return exact?.isVegetarian ? exact : null;
    return exact || hits[0] || null;
  };

  const results = {
    globe: { pass: 0, total: spec.globeTwins.length, failures: [] },
    flavor: { pass: 0, total: spec.flavorTwins.length, failures: [] },
    method: { pass: 0, total: spec.methodTwins.length, failures: [] },
    hardNegatives: { pass: 0, total: spec.hardNegatives.length, failures: [] },
  };

  // 1. Globe Twins (90)
  for (const t of spec.globeTwins) {
    const orig = findDish(t.origin, t.expectVeg);
    if (!orig) {
      results.globe.failures.push({ id: t.id, reason: `Missing ${t.expectVeg ? 'vegetarian ' : ''}origin "${t.origin}"` });
      continue;
    }
    const res = engine.transformFromOrigin(orig.id, { plane: 'globe', targetCountryId: t.targetCountry, limit: 3 });
    const pri = res.primary?.dish;
    if (!pri) {
      results.globe.failures.push({ id: t.id, reason: `No match for ${orig.name} -> ${t.targetCountry}` });
      continue;
    }
    const reasons = [];
    if (t.expectCourse && pri.course !== t.expectCourse) {
      reasons.push(`course=${pri.course} (expected ${t.expectCourse})`);
    }
    if (t.expectCategories && !t.expectCategories.includes(pri.category)) {
      reasons.push(`cat=${pri.category} (expected ${t.expectCategories.join('|')})`);
    }
    if (t.expectVeg === true && !pri.isVegetarian) {
      reasons.push(`veg=false (expected true)`);
    }
    if (t.expectNameOrIngRe) {
      const rx = new RegExp(t.expectNameOrIngRe, 'i');
      const hay = foldAscii(`${pri.name} ${(pri.ingredients || []).join(' ')} ${pri.blurb || ''}`);
      if (!rx.test(hay)) {
        reasons.push(`text "${pri.name}" missed /${t.expectNameOrIngRe}/`);
      }
    }
    if (reasons.length === 0) {
      results.globe.pass++;
      if (VERBOSE) console.log(`  ✅ ${t.id} ${orig.name} -> ${t.targetCountry.toUpperCase()}: ${pri.name} [${pri.category} | veg=${pri.isVegetarian}]`);
    } else {
      results.globe.failures.push({ id: t.id, origin: orig.name, target: t.targetCountry, got: pri.name, cat: pri.category, veg: pri.isVegetarian, reasons });
    }
  }

  // 2. Flavor Twins (15)
  for (const t of spec.flavorTwins) {
    const orig = findDish(t.origin);
    if (!orig) {
      results.flavor.failures.push({ id: t.id, reason: `Missing origin "${t.origin}"` });
      continue;
    }
    const dir = PALATE_DIRS[t.direction];
    const r = t.radius ?? 0.85;
    const res = engine.transformFromOrigin(orig.id, { plane: 'palate', dx: dir.dx * r, dy: dir.dy * r, limit: 3 });
    const pri = res.primary?.dish;
    if (!pri) {
      results.flavor.failures.push({ id: t.id, reason: `No match for ${orig.name} +${t.direction}` });
      continue;
    }
    const oSweet = orig.course === 'Sweet & Bakery';
    const pSweet = pri.course === 'Sweet & Bakery';
    const delta = Number(pri.flavor?.[dir.axis] ?? 0) - Number(orig.flavor?.[dir.axis] ?? 0);
    const reasons = [];
    if (oSweet !== pSweet) reasons.push(`polarity flip (${orig.course} -> ${pri.course})`);
    if (delta < (t.minDelta ?? 0.03)) reasons.push(`${dir.axis} delta=${delta.toFixed(3)} < ${t.minDelta}`);
    if (reasons.length === 0) {
      results.flavor.pass++;
      if (VERBOSE) console.log(`  ✅ ${t.id} ${orig.name} +${t.direction} -> ${pri.name} (${dir.axis} +${delta.toFixed(2)})`);
    } else {
      results.flavor.failures.push({ id: t.id, origin: orig.name, dir: t.direction, got: pri.name, delta: +delta.toFixed(3), reasons });
    }
  }

  // 3. Method Twins (15)
  for (const t of spec.methodTwins) {
    const orig = findDish(t.origin);
    if (!orig) {
      results.method.failures.push({ id: t.id, reason: `Missing origin "${t.origin}"` });
      continue;
    }
    const res = engine.transformByCraftMatrix(orig.id, { craftId: t.craftId, targetMinutes: t.targetMinutes, limit: 3 });
    const pri = res.primary?.dish;
    if (!pri) {
      results.method.failures.push({ id: t.id, reason: `No match for ${orig.name} -> ${t.craftId} ${t.targetMinutes}m` });
      continue;
    }
    const oSweet = orig.course === 'Sweet & Bakery';
    const pSweet = pri.course === 'Sweet & Bakery';
    const timeDiff = Math.abs(pri.cookMinutes - t.targetMinutes);
    const reasons = [];
    if (oSweet !== pSweet) reasons.push(`polarity flip`);
    if (pri.craftId !== t.craftId) reasons.push(`lane=${pri.craftId} (expected ${t.craftId})`);
    if (timeDiff > (t.maxTimeDiff ?? 30)) reasons.push(`time=${pri.cookMinutes}m (target ${t.targetMinutes}m ±${t.maxTimeDiff}m)`);
    if (reasons.length === 0) {
      results.method.pass++;
      if (VERBOSE) console.log(`  ✅ ${t.id} ${orig.name} -> ${t.craftId} ${t.targetMinutes}m: ${pri.name} (${pri.cookMinutes}m)`);
    } else {
      results.method.failures.push({ id: t.id, origin: orig.name, craft: t.craftId, target: t.targetMinutes, got: pri.name, mins: pri.cookMinutes, lane: pri.craftId, reasons });
    }
  }

  // 4. Hard Negatives (30 — MUST BE 100% / 30/30!)
  for (const n of spec.hardNegatives) {
    const requiresVeg = n.type === 'veg_never_meat';
    const orig = findDish(n.origin, requiresVeg);
    if (!orig) {
      results.hardNegatives.failures.push({ id: n.id, reason: `Missing ${requiresVeg ? 'vegetarian ' : ''}origin "${n.origin}"` });
      continue;
    }
    let res;
    if (n.plane === 'globe') {
      res = engine.transformFromOrigin(orig.id, { plane: 'globe', targetCountryId: n.targetCountry, limit: 3 });
    } else if (n.plane === 'flavor') {
      const dir = PALATE_DIRS[n.direction];
      const r = n.radius ?? 0.9;
      res = engine.transformFromOrigin(orig.id, { plane: 'palate', dx: dir.dx * r, dy: dir.dy * r, limit: 3 });
    } else if (n.plane === 'method') {
      res = engine.transformByCraftMatrix(orig.id, { craftId: n.craftId, targetMinutes: n.targetMinutes, limit: 3 });
    }
    const pri = res?.primary?.dish;
    if (!pri) {
      results.hardNegatives.failures.push({ id: n.id, reason: `No match` });
      continue;
    }
    let violated = null;
    if (n.type === 'savory_never_sweet' && pri.course === 'Sweet & Bakery') {
      violated = `Savory leaked into dessert: ${pri.name}`;
    } else if (n.type === 'sweet_never_savory' && pri.course !== 'Sweet & Bakery') {
      violated = `Sweet leaked into savory (${pri.course}): ${pri.name}`;
    } else if (n.type === 'beef_never_seafood') {
      const hay = foldAscii(`${pri.name} ${(pri.ingredients || []).join(' ')}`);
      if (pri.base === 'Seafood' || (SEAFOOD_RE.test(pri.name) && !/\b(beef|lamb|pork|chicken|steak|oxtail)\b/i.test(pri.name))) {
        violated = `Beef/lamb jumped to seafood: ${pri.name} [${pri.base}]`;
      }
    } else if (n.type === 'raw_never_slow_braise') {
      if (pri.cookMinutes > (n.maxMinutes ?? 60) || pri.craftId === 'simmer') {
        violated = `Raw/chilled jumped to ${pri.craftId} ${pri.cookMinutes}m: ${pri.name}`;
      }
    } else if (n.type === 'veg_never_meat' && !pri.isVegetarian) {
      violated = `Vegetarian anchor leaked non-veg dish: ${pri.name}`;
    }

    if (!violated) {
      results.hardNegatives.pass++;
      if (VERBOSE) console.log(`  ✅ ${n.id} [${n.type}] ${orig.name} -> ${pri.name}`);
    } else {
      results.hardNegatives.failures.push({ id: n.id, type: n.type, origin: orig.name, target: n.targetCountry || n.direction || n.craftId, got: pri.name, violated });
    }
  }

  const twinPass = results.globe.pass + results.flavor.pass + results.method.pass;
  const twinTotal = results.globe.total + results.flavor.total + results.method.total;
  const twinPct = Number(((100 * twinPass) / twinTotal).toFixed(2));
  const hardNegPct = Number(((100 * results.hardNegatives.pass) / results.hardNegatives.total).toFixed(2));
  const overallPass = twinPass + results.hardNegatives.pass;
  const overallTotal = twinTotal + results.hardNegatives.total;
  const overallPct = Number(((100 * overallPass) / overallTotal).toFixed(2));

  const summary = {
    overallPass,
    overallTotal,
    overallPct,
    twinPass,
    twinTotal,
    twinPct,
    globe: { pass: results.globe.pass, total: results.globe.total, pct: Number(((100 * results.globe.pass) / results.globe.total).toFixed(2)) },
    flavor: { pass: results.flavor.pass, total: results.flavor.total, pct: Number(((100 * results.flavor.pass) / results.flavor.total).toFixed(2)) },
    method: { pass: results.method.pass, total: results.method.total, pct: Number(((100 * results.method.pass) / results.method.total).toFixed(2)) },
    hardNegatives: { pass: results.hardNegatives.pass, total: results.hardNegatives.total, pct: hardNegPct },
  };

  console.log('========================================================================');
  console.log('  FOODMAP.LOL V15 — GOLDEN CULINARY TWINS & HARD-NEGATIVE BENCHMARK');
  console.log('========================================================================');
  console.log(`  Globe Twins    : ${summary.globe.pass}/${summary.globe.total} (${summary.globe.pct}%)`);
  console.log(`  Flavor Twins   : ${summary.flavor.pass}/${summary.flavor.total} (${summary.flavor.pct}%)`);
  console.log(`  Method Twins   : ${summary.method.pass}/${summary.method.total} (${summary.method.pct}%)`);
  console.log(`  Twin Subtotal  : ${twinPass}/${twinTotal} (${twinPct}%) [gate >= ${MIN_TWIN_PCT}%]`);
  console.log(`  Hard Negatives : ${summary.hardNegatives.pass}/${summary.hardNegatives.total} (${hardNegPct}%) [gate == 100%]`);
  console.log(`  OVERALL        : ${overallPass}/${overallTotal} (${overallPct}%)`);

  const allFails = [
    ...results.globe.failures.map((f) => `[Globe ${f.id}] ${f.origin} -> ${f.target}: got "${f.got}" (${(f.reasons || [f.reason]).join('; ')})`),
    ...results.flavor.failures.map((f) => `[Flavor ${f.id}] ${f.origin} +${f.dir}: got "${f.got}" (${(f.reasons || [f.reason]).join('; ')})`),
    ...results.method.failures.map((f) => `[Method ${f.id}] ${f.origin} -> ${f.craft} ${f.target}m: got "${f.got}" (${(f.reasons || [f.reason]).join('; ')})`),
    ...results.hardNegatives.failures.map((f) => `[HardNeg ${f.id}] ${f.origin} -> ${f.target}: ${f.violated || f.reason}`),
  ];
  if (allFails.length) {
    console.log(`\n  Misses (${allFails.length}):`);
    for (const line of allFails) console.log(`    • ${line}`);
  }

  if (JSON_OUT) {
    await fs.writeFile(JSON_OUT, JSON.stringify({ summary, results }, null, 2));
    console.log(`\nSaved JSON report to ${JSON_OUT}`);
  }

  const ok = twinPct >= MIN_TWIN_PCT && results.hardNegatives.pass === results.hardNegatives.total;
  console.log('========================================================================');
  console.log(ok ? '  ✅ GOLDEN TWINS BENCHMARK PASSED!' : '  ❌ GOLDEN TWINS BENCHMARK FAILED!');
  console.log('========================================================================');
  process.exit(ok ? 0 : 1);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
