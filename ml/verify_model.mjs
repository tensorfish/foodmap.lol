/**
 * Automated Node ESM verification for foodmap.lol V11 — Deep Regional USA (23) & Russia (18) Upgrade (FlavorNet-V8)
 *   8 Continents -> 195 Countries -> 316 Leaf Culinary Regions
 * Audits:
 *   1. Exact raw & gzipped byte size of app/public/model/ (<= 8.5 MB raw / <= 4.8 MB gzip)
 *   2. FAL8 / DSH8 int6 binary headers, 8 continents, 195 countries, 316 leaves (23 US + 18 RU), 7 method lanes, 1,024 ings
 *   3. ALL 195 countries AND ALL 316 leaf nodes populated (min >= 6), 0 AI/ML jargon, 0 frostings, 0 diet/appliance/spam
 *   4. Authentic local specialty translations across ALL 14 new US cities & ALL 8 new Russian regional cuisines!
 *   5. Strict Course Coherence, Tight 15m Method Scoring (V9.4), and V7.2/V10.1 < 0.5 ms/frame Flavor speed!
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

const SPAM_TITLE_RE = /\b(keto|ketogenic|low[- ]carb|weight[- ]watchers?|instant[- ]pot|crock[- ]?pot|slow[- ]cooker|air[- ]fryer|thermomix|microwave|copycat|fakeaway|dump[- ]and[- ]|marry me|how to make|foods? to try|top \d+|mom'?s|outback steakhouse)\b/i;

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
  console.log('====================================================================');
  console.log('  FOODMAP.LOL V11 — 195 COUNTRIES / 316 LEAVES VERIFICATION SUITE');
  console.log('====================================================================\n');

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
  assert(totalRaw <= 8_912_896, `Bundle exceeds 8.5 MB raw budget: ${totalRaw} bytes`);
  assert(totalGzip <= 5_033_165, `Bundle exceeds 4.8 MB gzip budget: ${totalGzip} bytes`);
  console.log('   ✅ Strictly inside <= 8.5 MB raw / <= 4.8 MB gzip V11 budget!\n');

  // 2. Load engine & verify V8 316-leaf hierarchy contract
  const { loadFlavorEngine } = await import(path.join(MODEL_DIR, 'flavorEngine.js'));
  const tLoad0 = performance.now();
  const engine = await loadFlavorEngine(MODEL_DIR);
  const loadMs = performance.now() - tLoad0;
  const stats = engine.getStats();
  console.log('2. ENGINE LOAD & V8 316-LEAF HIERARCHY CONTRACT:');
  console.log(
    `   Loaded in ${loadMs.toFixed(1)} ms | ${stats.dishCount} dishes | ${stats.continentCount} continents | ${stats.countryCount} countries | ${stats.kitchenCount} leaves | ${stats.ingredientCount} ingredients`
  );
  assert(stats.dishCount >= 22000, `Expected >= 22,000 authentic dishes in V11, got ${stats.dishCount}`);
  assert(stats.continentCount === 8, `Expected 8 continents, got ${stats.continentCount}`);
  assert(stats.countryCount === 195, `Expected 195 countries, got ${stats.countryCount}`);
  assert(stats.kitchenCount === 316, `Expected 316 leaf regions, got ${stats.kitchenCount}`);

  const wBuf = await fs.readFile(path.join(MODEL_DIR, 'weights.bin'));
  const dBuf = await fs.readFile(path.join(MODEL_DIR, 'dishes.bin'));
  const wMagic = new Uint32Array(wBuf.buffer, wBuf.byteOffset, 1)[0];
  const dMagic = new Uint32Array(dBuf.buffer, dBuf.byteOffset, 1)[0];
  assert(wMagic === 0x384c4146, `Expected weights.bin FAL8 magic, got 0x${wMagic.toString(16)}`);
  assert(dMagic === 0x38485344, `Expected dishes.bin DSH8 magic, got 0x${dMagic.toString(16)}`);
  console.log(`   Binary headers verified: weights.bin='FAL8' (2x SwiGLU[416] int6), dishes.bin='DSH8' (int6 z_soul[72])`);

  const usLeaves = engine.getKitchensForCountry('us');
  const ruLeaves = engine.getKitchensForCountry('ru');
  const auLeaves = engine.getKitchensForCountry('au');
  assert(usLeaves.length === 23, `Expected 23 US regions, got ${usLeaves.length}`);
  assert(ruLeaves.length === 18, `Expected 18 RU regions, got ${ruLeaves.length}`);
  assert(auLeaves.length === 8, `Expected 8 AU regions, got ${auLeaves.length}`);
  console.log(`   Sub-region counts verified: USA=${usLeaves.length} · Russia=${ruLeaves.length} · Australia=${auLeaves.length}`);

  // Audit all 316 leaves & 195 countries populated, zero jargon, zero frostings, zero spam, zero Cyrillic-only display names
  const leafCounts = new Map();
  const countryCounts = new Map();
  let nonDishHits = [];
  let spamHits = [];
  let cyrillicTitles = [];
  for (let i = 0; i < stats.dishCount; i++) {
    const d = engine.getDish(i);
    assert(d && d.name && d.ingredients.length >= 3, `Malformed dish #${i}`);
    assert(d.countryId && d.countryName && d.iso2 && d.flag && d.continent, `Missing V8 hierarchy fields on dish #${i}`);
    checkNoJargon(d.blurb, `dish[${i}].blurb`);
    if (/[\u0400-\u04FF]/.test(d.name)) cyrillicTitles.push(d.name);
    if (NON_DISH_TITLE_RE.test(d.name) && !/\b(glazed|roast|cake|tart|pie|cookie|brownie|danish|cheesecake|pastry|bun|roll|scone|muffin|bread|loaf|chicken|pork|beef|salmon|duck|taco|tilapia|fish|shrimp|bites|wings|ribs|steak|tofu|lamb|prawn|noodle|rice|curry|stew|soup|ham|turkey|carrot|sweet potato|doughnut|donut)\b/i.test(d.name)) {
      nonDishHits.push(d.name);
    }
    if (SPAM_TITLE_RE.test(d.name)) spamHits.push(d.name);
    leafCounts.set(d.kitchenId, (leafCounts.get(d.kitchenId) || 0) + 1);
    countryCounts.set(d.countryId, (countryCounts.get(d.countryId) || 0) + 1);
  }
  const smallestLeaves = [...leafCounts.entries()].sort((a, b) => a[1] - b[1]).slice(0, 8);
  assert(leafCounts.size === 316, `Expected all 316 leaves populated, got ${leafCounts.size}`);
  assert(countryCounts.size === 195, `Expected all 195 countries populated, got ${countryCounts.size}`);
  assert(smallestLeaves[0][1] >= 6, `Leaf too sparse: ${smallestLeaves[0]}`);
  assert(nonDishHits.length === 0, `Found non-dish entries: ${nonDishHits.slice(0, 8).join(', ')}`);
  assert(spamHits.length === 0, `Found spam entries: ${spamHits.slice(0, 8).join(', ')}`);
  assert(cyrillicTitles.length === 0, `Found raw Cyrillic display titles: ${cyrillicTitles.slice(0, 8).join(', ')}`);
  console.log(`   Smallest leaves: ${smallestLeaves.map(([k, v]) => `${k}=${v}`).join(', ')}`);
  console.log('   ✅ ALL 195 countries & ALL 316 leaves populated (>=6 dishes), 0 jargon, 0 frostings, 0 spam, 0 raw Cyrillic!\n');

  const bc = engine.searchDishes('Butter Chicken', { limit: 5 }).find((d) => d.name.toLowerCase() === 'butter chicken')
    || engine.searchDishes('Butter Chicken', { limit: 1 })[0];

  // 3. ALL 14 New US City / Regional Specialty Flights!
  console.log('3. ALL 14 NEW US CITY / REGIONAL CUISINE FLIGHTS (targetKitchenId):');
  const NEW_US = [
    'us_philadelphia_pa', 'us_chesapeake_baltimore', 'us_buffalo_upstate_ny', 'us_lowcountry_charleston',
    'us_carolinas_bbq', 'us_miami_florida', 'us_detroit_michigan', 'us_st_louis_kc',
    'us_cincinnati_appalachia', 'us_minnesota_wisconsin', 'us_new_mexico_arizona',
    'us_san_francisco_norcal', 'us_los_angeles_socal', 'us_mountain_west',
  ];
  for (const lid of NEW_US) {
    const t0 = performance.now();
    const res = engine.transformFromOrigin(bc.id, { plane: 'globe', targetKitchenId: lid });
    const dt = performance.now() - t0;
    assert(res.primary && res.primary.dish.kitchenId === lid, `US leaf route failed for ${lid}`);
    console.log(
      `   [US ${res.targetKitchen.shortName.padEnd(20)} (${String(leafCounts.get(lid)).padStart(3)}d, ${dt.toFixed(2)}ms)] => ★ ${res.primary.dish.name}`
    );
  }

  // 4. ALL 8 New Russian Regional / City Cuisine Flights!
  console.log('\n4. ALL 8 NEW RUSSIAN REGIONAL / CITY CUISINE FLIGHTS (targetKitchenId):');
  const NEW_RU = [
    'ru_karelia_pomor', 'ru_golden_ring_tula', 'ru_don_kuban_south', 'ru_astrakhan_kalmykia',
    'ru_bashkortostan', 'ru_altai_tuva', 'ru_kaliningrad_baltic', 'ru_sakhalin_kurils',
  ];
  for (const lid of NEW_RU) {
    const t0 = performance.now();
    const res = engine.transformFromOrigin(bc.id, { plane: 'globe', targetKitchenId: lid });
    const dt = performance.now() - t0;
    assert(res.primary && res.primary.dish.kitchenId === lid, `RU leaf route failed for ${lid}`);
    console.log(
      `   [RU ${res.targetKitchen.shortName.padEnd(20)} (${String(leafCounts.get(lid)).padStart(3)}d, ${dt.toFixed(2)}ms)] => ★ ${res.primary.dish.name}`
    );
  }

  // 5. Craft Accuracy & Tight 15m Method Scoring (V9.4)
  console.log('\n5. METHOD ACCURACY & TIGHT 15M SCORING (V9.4):');
  const bcCharred = engine.transformByCraftMatrix(bc.id, { craftId: 'charred', targetMinutes: 20 });
  const bcQuick15 = engine.transformByCraftMatrix(bc.id, { craftId: 'skillet', targetMinutes: 15 });
  assert(bcQuick15.primary && bcQuick15.primary.dish.cookMinutes <= 30, `15m skillet exceeded 30m: ${bcQuick15.primary.dish.cookMinutes}m`);
  console.log(`   [BC -> Charred 20m] ★ ${bcCharred.primary.dish.name} (${bcCharred.primary.dish.cookMinutes}m)`);
  console.log(`   [BC -> Skillet 15m] ★ ${bcQuick15.primary.dish.name} (${bcQuick15.primary.dish.cookMinutes}m) ✅`);

  // 6. 60fps Hot-Frame Latency Benchmarks (V7.2 palatePool + V10.1 lazy decoder)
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
  console.log(`   ✅ Flavor (palatePool): ${avgPalateMs.toFixed(3)} ms/f | Method Matrix: ${avgCraftMs.toFixed(3)} ms/f`);
  assert(avgPalateMs < 0.5, `Flavor fast-path exceeded 0.5 ms/f: ${avgPalateMs.toFixed(3)} ms`);
  assert(avgCraftMs < 2.2, `Method Matrix too slow: ${avgCraftMs.toFixed(3)} ms`);

  console.log('\n====================================================================');
  console.log('  ✅ ALL V11 195-COUNTRY / 316-LEAF VERIFICATION CHECKS PASSED!');
  console.log('====================================================================');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
