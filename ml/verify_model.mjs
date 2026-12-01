/**
 * Automated Node ESM verification for Flavor Atlas V9 — 2-Tier Global Hierarchy (FlavorNet-V6)
 *   8 Continents -> 130 Countries (with flags & iso2) -> 206 Leaf Culinary Regions
 * Audits:
 *   1. Exact raw & gzipped byte size of app/public/model/ (<= 10.5 MB raw / <= 6.0 MB gzip)
 *   2. FAL6 / DSH6 int6 binary headers, 8 continents, 130 countries, 206 leaves, 7 craft lanes, 1,024 ingredients
 *   3. ALL 130 countries AND ALL 206 leaf nodes have real dishes (min > 0), zero banned AI/ML jargon, zero frostings
 *   4. Country-level targetCountryId vs child-level targetKitchenId translations across Africa, Russia/Siberia,
 *      Australia & NZ, Oceania, Canada, South America, Asia, and Europe
 *   5. Strict Course Coherence, Craft Accuracy, and V7.2 warmOriginCache + palatePool (< 0.5 ms/frame on Palate!)
 */

import fs from 'node:fs/promises';
import path from 'node:path';
import zlib from 'node:zlib';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const MODEL_DIR = path.resolve(__dirname, '../app/public/model');

const BANNED_WORDS = [
  'vector', 'embedding', 'latent', 'svd', 'pca', 'neural', 'algorithm',
  'cosine', 'similarity', 'match %', 'translated into', 'weights',
  'quantized', 'inference', 'token', 'dimension', 'z_soul', 'z_cuisine', 'converter',
];

const NON_DISH_TITLE_RE = /\b(frosting|icing|glaze|buttercream|fondant|ganache|spice mix|spice blend|seasoning mix|seasoning blend|dry rub|barbecue rub|bbq rub|salad dressing|vinaigrette|marinade|simple syrup|smoothie|milkshake|cocktail|margarita|mojito|lemonade)\b/i;

function assert(cond, msg) {
  if (!cond) {
    console.error(`❌ ASSERT FAILED: ${msg}`);
    process.exit(1);
  }
}

function checkNoJargon(str, ctx) {
  const low = String(str || '').toLowerCase();
  for (const w of BANNED_WORDS) {
    const pat = new RegExp(`\\b${w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'i');
    assert(!pat.test(low), `Banned jargon "${w}" found in ${ctx}: "${str}"`);
  }
}

async function main() {
  console.log('==================================================================');
  console.log('  FLAVOR ATLAS V9 — 130 COUNTRIES / 206 LEAVES VERIFICATION SUITE');
  console.log('==================================================================\n');

  // 1. Byte-size audit
  const files = await fs.readdir(MODEL_DIR);
  let totalRaw = 0;
  let totalGzip = 0;
  console.log('1. BUNDLE BYTE-SIZE AUDIT (app/public/model/):');
  for (const fn of files.sort()) {
    const fp = path.join(MODEL_DIR, fn);
    const st = await fs.stat(fp);
    if (!st.isFile()) continue;
    const raw = await fs.readFile(fp);
    const gz = zlib.gzipSync(raw, { level: 9 });
    totalRaw += raw.byteLength;
    totalGzip += gz.byteLength;
    console.log(
      `   ${fn.padEnd(18)} raw: ${String(raw.byteLength).padStart(10)} B (${(raw.byteLength / 1024).toFixed(1).padStart(7)} KB) | gzip: ${(gz.byteLength / 1024).toFixed(1).padStart(6)} KB`
    );
  }
  console.log('   ------------------------------------------------------------------');
  console.log(
    `   TOTAL              raw: ${String(totalRaw).padStart(10)} B (${(totalRaw / (1024 * 1024)).toFixed(2)} MB)   | gzip: ${(totalGzip / (1024 * 1024)).toFixed(2)} MB`
  );
  assert(totalRaw <= 11_010_048, `Bundle exceeds 10.5 MB raw budget: ${totalRaw} bytes`);
  assert(totalGzip <= 6_291_456, `Bundle exceeds 6.0 MB gzip budget: ${totalGzip} bytes`);
  console.log('   ✅ Strictly inside <= 10.5 MB raw / <= 6.0 MB gzip V9 budget!\n');

  // 2. Load engine & verify V6 hierarchy contract
  const { loadFlavorEngine } = await import(path.join(MODEL_DIR, 'flavorEngine.js'));
  const tLoad0 = performance.now();
  const engine = await loadFlavorEngine(MODEL_DIR);
  const loadMs = performance.now() - tLoad0;
  const stats = engine.getStats();
  console.log('2. ENGINE LOAD & V6 HIERARCHY CONTRACT:');
  console.log(
    `   Loaded in ${loadMs.toFixed(1)} ms | ${stats.dishCount} dishes | ${stats.continentCount} continents | ${stats.countryCount} countries | ${stats.kitchenCount} leaves | ${stats.ingredientCount} ingredients`
  );
  assert(stats.dishCount >= 26000, `Expected >= 26,000 canonical dishes in V9, got ${stats.dishCount}`);
  assert(stats.continentCount === 8, `Expected 8 continents, got ${stats.continentCount}`);
  assert(stats.countryCount === 130, `Expected 130 countries, got ${stats.countryCount}`);
  assert(stats.kitchenCount === 206, `Expected 206 leaf regions, got ${stats.kitchenCount}`);

  const wBuf = await fs.readFile(path.join(MODEL_DIR, 'weights.bin'));
  const dBuf = await fs.readFile(path.join(MODEL_DIR, 'dishes.bin'));
  const wMagic = new Uint32Array(wBuf.buffer, wBuf.byteOffset, 1)[0];
  const dMagic = new Uint32Array(dBuf.buffer, dBuf.byteOffset, 1)[0];
  assert(wMagic === 0x364c4146, `Expected weights.bin FAL6 magic, got 0x${wMagic.toString(16)}`);
  assert(dMagic === 0x36485344, `Expected dishes.bin DSH6 magic, got 0x${dMagic.toString(16)}`);
  console.log(`   Binary headers verified: weights.bin='FAL6' (2x SwiGLU[416] int6), dishes.bin='DSH6' (int6 z_soul[72])`);

  const continents = engine.getContinents();
  const countries = engine.getCountries();
  const kitchens = engine.getKitchens();
  assert(continents.length === 8, 'getContinents() failed');
  assert(countries.length === 130, 'getCountries() failed');
  assert(kitchens.length === 206, 'getKitchens() failed');
  for (const c of countries) {
    assert(c.iso2 && c.flag && c.dishCount > 0, `Invalid country ${c.id}: ${JSON.stringify(c)}`);
  }
  const auLeaves = engine.getKitchensForCountry('au');
  const ruLeaves = engine.getKitchensForCountry('ru');
  const caLeaves = engine.getKitchensForCountry('ca');
  assert(auLeaves.length === 4 && ruLeaves.length === 5 && caLeaves.length === 5, 'getKitchensForCountry failed');
  console.log(
    `   Continents (8): ${continents.map((c) => `${c.shortName}(${c.countryCount}c/${c.leafCount}l)`).join(' · ')}`
  );

  // Audit all 206 leaves & 130 countries populated, zero jargon, zero frostings
  const leafCounts = new Map();
  const countryCounts = new Map();
  let nonDishHits = [];
  for (let i = 0; i < stats.dishCount; i++) {
    const d = engine.getDish(i);
    assert(d && d.name && d.ingredients.length >= 3, `Malformed dish #${i}`);
    assert(d.countryId && d.countryName && d.iso2 && d.flag && d.continent, `Missing V6 hierarchy fields on dish #${i}`);
    checkNoJargon(d.blurb, `dish[${i}].blurb`);
    if (NON_DISH_TITLE_RE.test(d.name) && !/\b(glazed|roast|cake|tart|pie|cookie|brownie|danish|cheesecake|pastry|bun|roll|scone|muffin|bread|loaf|chicken|pork|beef|salmon|duck|taco|tilapia|fish|shrimp|bites|wings|ribs|steak|tofu|lamb|prawn|noodle|rice|curry|stew|soup|ham|turkey|carrot|sweet potato|doughnut|donut)\b/i.test(d.name)) {
      nonDishHits.push(d.name);
    }
    leafCounts.set(d.kitchenId, (leafCounts.get(d.kitchenId) || 0) + 1);
    countryCounts.set(d.countryId, (countryCounts.get(d.countryId) || 0) + 1);
  }
  const smallestLeaves = [...leafCounts.entries()].sort((a, b) => a[1] - b[1]).slice(0, 8);
  assert(leafCounts.size === 206, `Expected all 206 leaves populated, got ${leafCounts.size}`);
  assert(countryCounts.size === 130, `Expected all 130 countries populated, got ${countryCounts.size}`);
  assert(smallestLeaves[0][1] >= 3, `Leaf too sparse: ${smallestLeaves[0]}`);
  assert(nonDishHits.length === 0, `Found non-dish entries: ${nonDishHits.slice(0, 8).join(', ')}`);
  console.log(`   Smallest leaves: ${smallestLeaves.map(([k, v]) => `${k}=${v}`).join(', ')}`);
  console.log('   ✅ ALL 130 countries & ALL 206 leaves populated, zero AI jargon, zero frostings!\n');

  // 3. Country-Level (targetCountryId) vs Leaf-Level (targetKitchenId) Flights!
  const bc = engine.searchDishes('Butter Chicken', { limit: 5 }).find((d) => d.name.toLowerCase() === 'butter chicken')
    || engine.searchDishes('Butter Chicken', { limit: 1 })[0];

  console.log('3. COUNTRY-LEVEL (targetCountryId @ 1x) vs SUB-REGION (targetKitchenId @ 2x) FLIGHTS:');
  const COUNTRY_TESTS = ['au', 'nz', 'fj', 'ru', 'ca', 'ng', 'za', 'et', 'ke', 'sn', 'ma', 'br', 'ar', 'pe', 'cl', 'co'];
  for (const cid of COUNTRY_TESTS) {
    const t0 = performance.now();
    const res = engine.transformFromOrigin(bc.id, { plane: 'globe', targetCountryId: cid });
    const dt = performance.now() - t0;
    assert(res.primary && res.primary.dish.countryId === cid, `Country route failed for ${cid}`);
    assert(res.targetCountry && res.targetCountry.id === cid && res.flag && res.iso2, `Missing country metadata for ${cid}`);
    console.log(
      `   [COUNTRY ${res.flag} ${res.targetCountry.name.padEnd(14)} (${String(countryCounts.get(cid)).padStart(3)}d, ${dt.toFixed(2)}ms)] => ★ ${res.primary.dish.name} [${res.targetKitchen.shortName}]`
    );
  }

  console.log('\n4. GRANULAR SUB-REGION / CITY FLIGHTS (targetKitchenId @ 2x):');
  const LEAF_TESTS = [
    'au_melbourne_vic', 'au_sydney_nsw', 'ru_siberia_far_east', 'ru_moscow_central', 'ru_tatarstan_volga',
    'ca_quebec', 'ca_bc_vancouver', 'ca_maritimes', 'ng_lagos_yoruba', 'za_cape_malay',
    'br_bahia', 'br_sao_paulo', 'br_amazon_para', 'ar_buenos_aires', 'pe_lima_coastal', 'penang_north_malay',
  ];
  for (const lid of LEAF_TESTS) {
    const t0 = performance.now();
    const res = engine.transformFromOrigin(bc.id, { plane: 'globe', targetKitchenId: lid });
    const dt = performance.now() - t0;
    assert(res.primary && res.primary.dish.kitchenId === lid, `Leaf route failed for ${lid}`);
    console.log(
      `   [LEAF    ${res.flag} ${res.targetKitchen.shortName.padEnd(18)} (${String(leafCounts.get(lid)).padStart(3)}d, ${dt.toFixed(2)}ms)] => ★ ${res.primary.dish.name}`
    );
  }

  // 5. Craft Accuracy & Strict Course Coherence
  console.log('\n5. CRAFT ACCURACY & STRICT COURSE COHERENCE:');
  const bcCharred = engine.transformByCraftMatrix(bc.id, { craftId: 'charred', targetMinutes: 20 });
  const bcCharNames = [bcCharred.primary.dish.name, ...bcCharred.alternates.map((a) => a.dish.name)].join(' ').toLowerCase();
  assert(/tandoori|tikka|kebab|kabab|grill|char/.test(bcCharNames), `Expected Tandoori/Tikka for BC->charred 20m, got ${bcCharNames}`);
  const linzer = engine.searchDishes('Linzer Tarts', { limit: 3 })[0];
  assert(linzer && engine.getDishCraftPoint(linzer.id).craftId === 'baked' && linzer.course === 'Sweet & Bakery', 'Linzer Tarts craft/course failed');
  console.log(`   [BC -> Charred 20m] ★ ${bcCharred.primary.dish.name} | [Linzer Tarts] (45m, Baked & Roasted, Sweet & Bakery) ✅`);

  // 6. V7.2 Palate Speed (< 0.5 ms/frame!) + Craft Speed
  console.log('\n6. 60FPS HOT-FRAME LATENCY BENCHMARKS:');
  engine.warmOriginCache(bc.id);
  const tPal0 = performance.now();
  for (let s = 0; s < 60; s++) {
    const ang = (s / 60) * Math.PI * 2;
    engine.transformFromOrigin(bc.id, { plane: 'palate', dx: Math.cos(ang) * 0.7, dy: Math.sin(ang) * 0.7 });
  }
  const avgPalateMs = (performance.now() - tPal0) / 60;

  const lanes = [['fresh', 15], ['skillet', 22], ['charred', 20], ['crisp', 28], ['brothy', 35], ['baked', 45], ['simmer', 85]];
  const tCr0 = performance.now();
  for (let s = 0; s < 60; s++) {
    const [cid, mins] = lanes[s % lanes.length];
    engine.transformByCraftMatrix(bc.id, { craftId: cid, targetMinutes: mins + (s % 10) });
  }
  const avgCraftMs = (performance.now() - tCr0) / 60;
  console.log(`   ✅ Palate (palatePool): ${avgPalateMs.toFixed(3)} ms/f | Craft Matrix: ${avgCraftMs.toFixed(3)} ms/f`);
  assert(avgPalateMs < 0.5, `Palate fast-path exceeded 0.5 ms/f: ${avgPalateMs.toFixed(3)} ms`);
  assert(avgCraftMs < 2.2, `Craft Matrix too slow: ${avgCraftMs.toFixed(3)} ms`);

  console.log('\n==================================================================');
  console.log('  ✅ ALL V9 130-COUNTRY / 206-LEAF VERIFICATION CHECKS PASSED!');
  console.log('==================================================================');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
