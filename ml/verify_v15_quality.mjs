#!/usr/bin/env node
/**
 * Standalone V15 Quality Gate & 32-Round Regression Scoreboard for foodmap.lol
 *
 * Non-destructive upgrade over verify_v14_quality.mjs:
 *   1. Runs core sub-suites (verify_model.mjs, benchmark_all_planes.mjs, worker.test.mjs)
 *   2. Audits exact raw & gzip bundle sizes (budget: <= 12.0 MB raw, <= 6.0 MB gzip)
 *   3. Verifies hard contract & V14 catalog hygiene invariants (213 countries >= 6,
 *      dishCount sync, zero em/en-dash, zero Cyrillic, zero tropical harvest_seasonal,
 *      Page-1 cleanliness across all 213 countries)
 *   4. Tracks all V15 P0/P1 defect regression counters with configurable thresholds
 *      and optional delta comparison against a previous round JSON snapshot:
 *        - Shifted fmt_idx archetypes (8-slot vs 13/16-slot bug) + poisoned baked_savory_pie_gratin lineage
 *        - Citrus/veg rind false beef bitmask (bit4=16)
 *        - Meat/seafood dishes wrongly marked vegetarian
 *        - Rotated-staple within-country ingredient clones (Jaccard >= 0.75 & exact clones)
 *        - cookMinutes == 169 clamp spikes, raw/fresh >= 40m, slow braise <= 20m
 *        - Non-Asian Wok & Glazed mislabels
 *        - Low-sweet desserts (< 0.50) & high-sweet savory (>= 0.60)
 *        - Negative cat_quality stubs (< 0)
 *        - Dead (0-use) & garbled/prep-contaminated ingredient vocab slots
 *        - Robotic fallback blurb %, duplicate blurb groups/dishes, raw recipe-step/MT blurbs
 *        - Thin countries (<= 10, <= 15, <= 20 dishes)
 *
 * Usage:
 *   node ml/verify_v15_quality.mjs [--skip-suites] [--json out.json] [--baseline prev.json]
 *                                  [--thresholds thresholds.json] [--strict]
 */

import fs from 'node:fs/promises';
import path from 'node:path';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const MODEL_DIR = process.env.MODEL_DIR ? path.resolve(process.env.MODEL_DIR) : path.join(ROOT_DIR, 'app/public/model');
const ENGINE_PATH = path.join(MODEL_DIR, 'flavorEngine.js');

const SKIP_SUITES = process.argv.includes('--skip-suites');
const STRICT_MODE = process.argv.includes('--strict');
const argVal = (flag) => {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 ? process.argv[idx + 1] : null;
};
const JSON_OUT = argVal('--json');
const BASELINE_IN = argVal('--baseline');
const THRESHOLDS_IN = argVal('--thresholds');

// Round 0 (V14 live baseline) reference numbers for clear delta tracking
const ROUND0_BENCHMARK = {
  dishCount: 14231,
  globe: {
    exactCategoryPct: 89.24,
    coursePct: 89.46,
    polarityPct: 99.64,
    meatRetentionPct: 90.85,
    vegRetentionPct: 78.11,
    formatOrCraftPct: 78.38,
    tier12Pct: 73.06,
    condimentLeakPct: 0.0,
    meanFlavorSim: 0.812,
  },
  flavor: {
    polarityPct: 100.0,
    posDeltaHitPct: 100.0,
    axisDominantPct: 88.89,
    axisTop2Pct: 96.68,
    meanTargetDelta: 0.348,
    meanOffAxisDrift: 0.131,
    exactCategoryPct: 89.47,
    courseRetentionPct: 92.36,
  },
  method: {
    polarityPct: 100.0,
    exactLanePct: 100.0,
    timeWithinTolPct: 99.58,
    timeMaeMin: 5.5,
    meanFlavorSim: 0.847,
  },
};

// Default configurable V15 defect thresholds (tightened round by round; Rounds 1–2 locked!)
const DEFAULT_THRESHOLDS = {
  shiftedFmtIdxArchetypes: 0,
  bakedSavoryPieLineage: 130,
  citrusRindBeefBitmask: 0,
  meatMarkedVeg: 0,
  dessertsWithMeatIngs: 0,
  pigeonPeaGameBird: 0,
  kidneyBeanFalseNonVeg: 0,
  rotatedStapleCloneDishes: 360,
  rotatedStapleExactClones: 0,
  thinCountryCloneDishes: 0,
  cookMinutes169Spikes: 0,
  cookMinutes226Spikes: 0,
  rawSaladGe40m: 0,
  slowBraiseLe20m: 0,
  nonAsianWokGlazed: 20,
  lowSweetDesserts: 0,
  highSweetSavory: 0,
  negQualityStubs: 450,
  hardStubsQleNeg25: 0,
  deadVocabSlots: 70,
  garbledVocabSlots: 0,
  vocabCollisionSlots: 0,
  activeJunkVocabSlots: 0,
  roboticFallbackBlurbPct: 0.0,
  page1RoboticBlurbCount: 0,
  duplicateBlurbGroups: 0,
  recipeStepOrMtBlurbs: 0,
  sweetSavoryBlurb: 0,
  wikiArtifactBlurbs: 0,
  savoryFritterMarkedSweet: 0,
  countriesMissingDessert: 0,
  countriesMissingBowl: 0,
  countriesMissingFresh: 0,
  countriesMissingVegSavory: 0,
  zeroDessertMaskCount: 0,
  missingTitleProteinCount: 0,
  staleEmbeddingPolarityOutliers: 0,
  severeCategoryEmbeddingOutliers: 0,
  zeroHeroMaskPct: 12.2,
  thinCountriesLe10: 0,
  thinCountriesLe15: 0,
  thinCountriesLe20: 115,
};

// Transliteration & normalization helpers (aligned with verify_v14_quality.mjs)
const SPELL_REPLACEMENTS = [
  [/\bphở\b|\bpho\b/g, 'pho'],
  [/\bborshch\b|\bborscht\b|\bborsch\b|\bborsht\b/g, 'borscht'],
  [/\bmolokhia\b|\bmulukhiyah\b|\bmolokheya\b|\bmloukhia\b|\bmolokhiya\b|\bmelokhia\b/g, 'molokhia'],
  [/\bful\s+m[euo]dam+[ae]s\b|\bfoul\s+m[euo]dam+[ae]s\b/g, 'ful medames'],
  [/\bmoi\s+moi\b|\bmoin\s+moin\b|\bmoyin\s+moyin\b/g, 'moin moin'],
  [/\bbiriyani\b|\bbiryani\b|\bbriyani\b/g, 'biryani'],
  [/\btteokbokki\b|\bddukbokki\b|\btopokki\b/g, 'tteokbokki'],
  [/\bshakshouka\b|\bshakshuka\b|\bchakchouka\b/g, 'shakshuka'],
  [/\btajine\b|\btagine\b/g, 'tagine'],
  [/\bhoumous\b|\bhumus\b|\bhummus\b|\bhommus\b/g, 'hummus'],
  [/\bfelafel\b|\bfalafel\b/g, 'falafel'],
  [/\bkoshari\b|\bkushari\b|\bkoshary\b|\bkoushari\b/g, 'koshari'],
  [/\bphad\s+thai\b|\bpad\s+thai\b/g, 'pad thai'],
  [/\btom\s+yam\b|\btom\s+yum\b/g, 'tom yum'],
  [/\bseviche\b|\bcebiche\b|\bcevich[ei]\b/g, 'ceviche'],
  [/\bsnitzel\b|\bshnitzel\b|\bschnitzel\b/g, 'schnitzel'],
  [/\btzaziki\b|\btzatziki\b/g, 'tzatziki'],
  [/\bghannouj\b|\bghanoush\b|\bganoush\b|\bghanouj\b/g, 'ganoush'],
  [/\bborek\b|\bburek\b|\bboerek\b/g, 'borek'],
  [/\bkebab\b|\bkabab\b|\bkebap\b/g, 'kebab'],
  [/\bshawerma\b|\bshawarma\b|\bshwarma\b/g, 'shawarma'],
  [/\bkibbe\b|\bkibbeh\b|\bkubbeh\b|\bkubba\b/g, 'kibbeh'],
  [/\btabouli\b|\btabbouleh\b|\btabouleh\b/g, 'tabbouleh'],
  [/\bvarenyky\b|\bvareniki\b/g, 'varenyky'],
  [/\bpierogi\b|\bperogi\b|\bpyrohy\b|\bpirogi\b/g, 'pierogi'],
  [/\bspaetzle\b|\bspatzle\b/g, 'spatzle'],
  [/\bknodel\b|\bknoedel\b/g, 'knodel'],
  [/\bsyrnyky\b|\bsyrniki\b/g, 'syrnyky'],
  [/\bgoulash\b|\bgulyas\b|\bgulasch\b/g, 'goulash'],
];

const FILLER_MODIFIERS = new Set([
  'the', 'a', 'an', 'of', 'with', 'and', 'in', 'on', 'de', 'da', 'do', 'di', 'del', 'du', 'la', 'le', 'el', 'al', 'alla', 'con', 'y', 'e', 'et',
  'traditional', 'classic', 'authentic', 'homemade', 'original', 'real', 'true', 'old', 'fashioned', 'style', 'recipe', 'dish',
  'easy', 'quick', 'simple', 'best', 'perfect', 'ultimate', 'favorite', 'favourite', 'delicious', 'amazing', 'great', 'super', 'famous', 'popular',
  'assorted', 'mini', 'little', 'big', 'giant', 'jumbo', 'special', 'extra', 'fresh', 'hot', 'warm', 'cold', 'sweet', 'spicy', 'crispy', 'creamy',
  'i', 'ii', 'iii', 'iv', 'v', 'vi', 'vii', 'viii', 'ix', 'x', 'xi', 'xii',
]);

const ASIAN_CONTINENTS = new Set(['asia']);
const ASIAN_EXTRA_ISO = new Set([]);

const RIND_TEXT_RX = /\b(lemon|orange|lime|citrus|grapefruit|tangerine|mandarin|yuzu|citron|melon|watermelon|cantaloupe|cheese|parmesan|pork)\s+rinds?\b|\brinds?\b/i;
const REAL_BEEF_RX = /\b(beef|veal|brisket|oxtail|short ribs?|sirloin|ribeye|boeuf|manzo|rindfleisch|rinder|rinds|gyu|kalbi|galbi|carne|steak|sauerbraten|stroganoff|pastrami|corned beef|sucuk|rabo de toro|matambre|bistecca|entrecote|lomo saltado|bulgogi|rendang|goulash|biltong|bresaola|pho bo|bo kho)\b/i;

const EXPLICIT_MEAT_TITLE_RX = /\b(beef|pork|chicken|lamb|mutton|veal|duck|turkey|goose|venison|boar|rabbit|bacon|ham|prosciutto|pancetta|panceta|speck|lardon|chorizo|sausage|salami|nduja|biltong|bresaola|pastrami|meatball|meatballs|brisket|oxtail|short ribs?|spare ribs?|steak|fish|salmon|tuna|cod|bacalhau|bacalao|sardines?|anchovy|anchovies|herring|mackerel|trout|arctic char|shrimp|prawn|prawns|camarones?|crab|lobster|lobsters|clam|clams|mussel|mussels|oyster|oysters|scallop|scallops|squid|calamari|calamares|sepia|octopus|pulpo|polpo|kielbasa|bratwurst|pepperoni|carnitas|cochinita|bulgogi|chashu|tonkatsu|gyudon|katsudon|oyakodon|bolognese|carbonara|rabo de toro|lomo)\b/i;
const VEG_OVERRIDE_RX = /\b(vegan|vegetarian|veggie|plant[- ]based|meatless|tofu|seitan|tempeh|mock|faux|cauliflower|mushroom|chanterelle|portobello|eggplant|aubergine|jackfruit|soy|paneer|lentil|chickpea|bean|squash|pumpkin|butternut|coconut|sweet potato|cabbage|carrot|beet|walnut|nut)\b/i;
const NON_MEAT_COMPOUND_RX = /\b(hamantaschen|hamburger\s+bun|chicken[- ]of[- ]the[- ]woods|egg\s+roll|lomo\s+vegano|oyster\s+mushroom|king\s+oyster|lobster\s+mushroom|crabapple|crab\s+apple|beefsteak\s+tomato|duck\s+egg|lamb\s+cake)\b/i;

const ROBOTIC_BLURB_RX = /\b(starring|built around|layered with|packed with|brimming with|bringing together|celebrating|pairing)\s+[a-z][a-z\s'\-]+,\s+[a-z][a-z\s'\-]+,?\s+and\s+/i;
const RECIPE_STEP_OR_MT_BLURB_RX = /\b(preheat\s+(?:the\s+)?oven|bring\s+to\s+a\s+boil|in\s+a\s+large\s+(?:bowl|pot|skillet|pan)|stir\s+in\s+the|bake\s+(?:for|at)\s+\d+|cook\s+for\s+\d+\s+min|add\s+the\s+remaining|set\s+aside|whisk\s+together|saute\s+until|simmer\s+for\s+\d+|drain\s+and\s+rinse|cut\s+into\s+cubes|chop\s+finely|let\s+(?:it\s+)?(?:stand|sit|rest)\s+(?:for\s+)?\d+\s+min|coat\s+the\s+\w+\s+with|rub\s+the\s+\w+\s+with|this\s+(?:is\s+a\s+)?(?:time\s+consuming\s+|traditional\s+)?recipe|recipe\s+(?:is|makes|serves|was|for|that)|easy\s+to\s+make\s+at\s+home|(?:ready|done)\s+in\s+(?:just\s+)?\d+\s+min|makes\s+a\s+great\s+meal|gives\s+this\s+.+\s+a\s+great\s+taste|my\s+(?:mom|mother|grandma|family|husband|wife)|i\s+(?:love|made|found|got)\s+this|adapted\s+from|source:|http:|https:|www\.|click\s+here)\b/i;

const GARBLED_VOCAB_RX = /^(one|two|three|four|none|half(?!-and-half)|quarter|freshly|snipped|finely|coarsely|minced|chopped|sliced|diced|grated|shredded|optional|divided|drained|rinsed|peeled|seeded|thawed|melted|softened|beaten|whisked|crumbled|packed|sifted|toasted|blanched|uncooked|prepared|store[- ]bought|leftover|juice\s+\w+|zest\s+\w+)\b/i;
const JUNK_VOCAB_SET = new Set([
  'sale fino', 'sal', 'acqua', 'tuz', 'jalape o', 'your choice', 'oil butter', 'dog bun', "sooper's thru",
]);

const SWEET_SAVORY_ALLOWED_RX = /\b(sweet\s+and\s+sour|sweet[- ]?sour|sweet\s+chili|sweet\s+soy|teriyaki|glaze|glazed|bbq|barbecue|barbeque|mole|honey|maple|pineapple|peach|mango|apricot|plum|pomegranate|cranberry|apple|cherry|orange|tamarind|date|fig|raisin|prune|coconut|caramel|hoisin|kecap\s+manis|brown\s+sugar|palm\s+sugar|jaggery|molasses|char\s+siu|huli\s+huli|tahitian|nogada|general\s+tso|sesame\s+chicken|orange\s+chicken|sweet\s+potato|plantain|butternut|pumpkin|marmalade|jam|chutney|fruit\s+salad)\b/i;
const SWEET_SAVORY_BLURB_RX = /\b(spiced stew|braised plate|hearty stew|rich stew|savory stew|noodle soup|brothy soup)\b/i;
const WIKI_ARTIFACT_BLURB_CS_RX = /\[[^\]]+\]|\(;|^[a-z,\(;]|[\u0600-\u06FF\u0900-\u097F\u10A0-\u10FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF\u0400-\u04FF]/;
const WIKI_ARTIFACT_BLURB_CI_RX = /soft\s+redirect|romanized:|IPA:|\bpronounced\b|^an\s+item\s+made\s+of\b|\(\s*[^()]*:\s*\)|\(\s*\)|\b(?:and|or|sometimes|then|is|are|usually|typically|often)\s+(?:deep|slow|pan|stir|char|oven|hand|home|double|flash|dry)\.\s*$/i;
const FRITTER_TITLE_RX = /\b(fritters?|beignets?|croquettes?|pakoras?|bhajis?|acras?|accras?|cala)\b/i;
const SAVORY_FRITTER_ING_RX = /^(onion|red onion|scallion|shallot|garlic|habanero|jalapeno|chili pepper|green chili|red chili|dried chili|black-eyed peas|chickpea|lentil|white fish|shrimp|crab|cod|bacon|ham|chicken|beef|pork|sausage)$/i;

const TITLE_PROTEIN_EXEMPT_RX = /\b(vegan|vegetarian|veggie|plant[- ]based|meatless|mountain\s+chicken|mock|tofu|seitan|tempeh|beefsteak\s+tomato|chicken[- ]of[- ]the[- ]woods|duck\s+egg|geoduck|pork\s+and\s+beans)\b/i;
const TITLE_PROTEIN_RULES = [
  ['beef', /\bbeef\b/i, /\b(beef|ground beef|beef short rib|brisket|oxtail|steak|veal|sirloin|chuck|ribeye|flank|tri-tip|corned beef|roast beef|pastrami|bresaola|beef stock|beef gravy)\b/i],
  ['chicken', /\bchicken\b/i, /\b(chicken|ground chicken|chicken wing|chicken breast|chicken thigh|chicken stock|poultry|hen|rotisserie)\b/i],
  ['lamb', /\blamb\b/i, /\b(lamb|mutton|goat)\b/i],
  ['pork', /\bpork\b/i, /\b(pork|ground pork|pork belly|pork rib|pork shoulder|pork chop|bacon|ham|smoked ham|prosciutto|pancetta|chorizo|sausage|lard|carnitas|char siu)\b/i],
  ['shrimp', /\b(shrimp|prawns?)\b/i, /\b(shrimp|prawn|langoustine|scampi|shrimp paste)\b/i],
  ['tuna', /\btuna\b/i, /\b(tuna|bonito|katsuobushi)\b/i],
  ['salmon', /\bsalmon\b/i, /\b(salmon|smoked salmon|trout)\b/i],
  ['herring', /\bherring\b/i, /\b(herring|kipper|sardine|mackerel|white fish)\b/i],
  ['duck', /\bduck\b/i, /\b(duck|duck fat|goose)\b/i],
];

const MEAT_ING_STRICT_RX = /^(chicken|beef|pork|lamb|mutton|veal|duck|turkey|venison|boar|rabbit|bacon|ham|smoked ham|prosciutto|pancetta|chorizo|sausage|salami|andouille|oxtail|brisket|white fish|salmon|tuna|cod|shrimp|prawn|crab|lobster|clam|mussel|oyster|scallop|calamari|squid|octopus|anchovy|sardine|herring|mackerel|trout|ground beef|ground pork|ground chicken|pork belly|pork rib|beef short rib|chicken wing)$/i;
const MEAT_ING_NON_SEASONING_RX = /^(chicken|beef|pork|lamb|mutton|veal|duck|turkey|venison|boar|rabbit|bacon|ham|smoked ham|prosciutto|pancetta|chorizo|sausage|salami|andouille|oxtail|brisket|white fish|salmon|tuna|cod|shrimp|prawn|crab|lobster|clam|mussel|oyster|scallop|calamari|squid|octopus|sardine|herring|mackerel|trout|ground beef|ground pork|ground chicken|pork belly|pork rib|beef short rib|chicken wing)$/i;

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

function normalizeCanon(name) {
  let s = foldAscii(name).replace(/[^a-z0-9\s]+/g, ' ').replace(/\s+/g, ' ').trim();
  for (const [rx, rep] of SPELL_REPLACEMENTS) s = s.replace(rx, rep);
  return s.replace(/\s+/g, ' ').trim();
}

function parseDishesBinFull(dBuf, ctxDimHint = 20) {
  const buf = dBuf.buffer.slice(dBuf.byteOffset, dBuf.byteOffset + dBuf.byteLength);
  const hdr = new Uint32Array(buf, 0, 6);
  if (hdr[0] !== 0x39485344) throw new Error(`Unexpected dishes.bin magic: 0x${hdr[0].toString(16)}`);
  const [, nDishes, dSoul, nFlavor, nArchetypes = 24, flags = 0] = hdr;
  const align4 = (o) => (o + 3) & ~3;
  let off = 24;

  const readU8 = (len) => { const a = new Uint8Array(buf, off, len); off = align4(off + len); return a; };
  const readI8 = (len) => { const a = new Int8Array(buf, off, len); off = align4(off + len); return a; };
  const readU16 = (len) => { const a = new Uint16Array(buf, off, len); off = align4(off + len * 2); return a; };
  const readU32 = (len) => { const a = new Uint32Array(buf, off, len); off += len * 4; return a; };
  const readF32 = (len) => { const a = new Float32Array(buf, off, len); off += len * 4; return a; };

  const zsQ = readI8(nDishes * dSoul);
  const zsS = readF32(nDishes);
  const zSoul = new Float32Array(nDishes * dSoul);
  for (let i = 0; i < nDishes; i++) {
    const sc = zsS[i];
    const base = i * dSoul;
    let ns = 0;
    for (let j = 0; j < dSoul; j++) {
      const v = zsQ[base + j] * sc;
      zSoul[base + j] = v;
      ns += v * v;
    }
    if (ns > 1e-12) {
      const inv = 1.0 / Math.sqrt(ns);
      for (let j = 0; j < dSoul; j++) zSoul[base + j] *= inv;
    }
  }
  const flavors = readU8(nDishes * nFlavor);
  const archetype = readU8(nDishes);
  const regSpec = readU8(nDishes);
  const ctx = (flags & 2) ? readU8(nDishes * ctxDimHint) : null;
  const lineage = (flags & 4) ? readU8(nDishes) : null;
  let dCore = 0;
  let zCore = null;
  if (flags & 8) {
    dCore = readU32(1)[0];
    const zcQ = readI8(nDishes * dCore);
    const zcS = readF32(nDishes);
    zCore = new Float32Array(nDishes * dCore);
    for (let i = 0; i < nDishes; i++) {
      const sc = zcS[i];
      const base = i * dCore;
      let ns = 0;
      for (let j = 0; j < dCore; j++) {
        const v = zcQ[base + j] * sc;
        zCore[base + j] = v;
        ns += v * v;
      }
      if (ns > 1e-12) {
        const inv = 1.0 / Math.sqrt(ns);
        for (let j = 0; j < dCore; j++) zCore[base + j] *= inv;
      }
    }
  }
  const craftProbs = (flags & 16) ? readU8(nDishes * 7) : null;
  const cookCal = (flags & 16) ? readU16(nDishes) : null;
  let inv = null;
  if (flags & 32) {
    inv = {
      cat: readU8(nDishes), subfmt: readU8(nDishes), dishFlags: readU8(nDishes), quality: readI8(nDishes),
      meatTitle: readU32(nDishes), meatAll: readU32(nDishes),
      heroTitleLo: readU32(nDishes), heroTitleHi: readU32(nDishes),
      heroAllLo: readU32(nDishes), heroAllHi: readU32(nDishes),
      protTitle: readU16(nDishes), protAll: readU16(nDishes),
      carrier: readU16(nDishes), dessert: readU16(nDishes),
      spiceMask: readU16(nDishes), vegTitle: readU16(nDishes), vegAll: readU16(nDishes),
    };
  }
  return { nDishes, dSoul, zSoul, dCore, zCore, nFlavor, nArchetypes, flags, flavors, archetype, regSpec, ctx, lineage, craftProbs, cookCal, inv };
}

function runCmd(args) {
  try {
    const out = execFileSync(process.execPath, args, {
      cwd: ROOT_DIR,
      encoding: 'utf8',
      maxBuffer: 16 * 1024 * 1024,
    });
    return { ok: true, out };
  } catch (err) {
    return { ok: false, out: (err.stdout || '') + '\n' + (err.stderr || ''), status: err.status };
  }
}

async function checkBundleSizes() {
  const names = ['atlas.json', 'dishes.bin', 'weights.bin', 'flavorEngine.js', 'search.js'];
  const files = {};
  let totalRaw = 0;
  let totalGzip6 = 0;
  let totalGzip9 = 0;
  for (const fn of names) {
    const fp = path.join(MODEL_DIR, fn);
    const buf = await fs.readFile(fp);
    const gz6 = zlib.gzipSync(buf, { level: 6 });
    const gz9 = zlib.gzipSync(buf, { level: 9 });
    files[fn] = { raw: buf.byteLength, gzip6: gz6.byteLength, gzip9: gz9.byteLength };
    totalRaw += buf.byteLength;
    totalGzip6 += gz6.byteLength;
    totalGzip9 += gz9.byteLength;
  }
  return {
    files,
    totalRaw,
    totalGzip6,
    totalGzip9,
    rawMB: +(totalRaw / (1024 * 1024)).toFixed(3),
    gzip6MB: +(totalGzip6 / (1024 * 1024)).toFixed(3),
    gzip9MB: +(totalGzip9 / (1024 * 1024)).toFixed(3),
    withinBudget: totalRaw <= 12_582_912 && totalGzip9 <= 6_291_456,
  };
}

async function checkAssetVersions() {
  const fe = await fs.readFile(path.join(ROOT_DIR, 'app/public/model/flavorEngine.js'), 'utf8');
  const app = await fs.readFile(path.join(ROOT_DIR, 'app/public/app.js'), 'utf8');
  const html = await fs.readFile(path.join(ROOT_DIR, 'app/public/index.html'), 'utf8');
  const feVer = fe.match(/const\s+ASSET_VER\s*=\s*['"]([^'"]+)['"]/)?.[1] || null;
  const appVer = app.match(/flavorEngine\.js\?v=([^'"]+)/)?.[1] || null;
  const htmlAppVer = html.match(/\/app\.js\?v=([^'"]+)/)?.[1] || null;
  const htmlCssVer = html.match(/\/styles\.css\?v=([^'"]+)/)?.[1] || null;
  return { feVer, appVer, htmlAppVer, htmlCssVer, synced: Boolean(feVer && feVer === appVer && feVer === htmlAppVer && feVer === htmlCssVer) };
}

function fmtDelta(curr, prev, suffix = '', lowerIsBetter = true) {
  if (prev === undefined || prev === null) return '';
  const d = curr - prev;
  if (Math.abs(d) < 1e-9) return ' (Δ 0)';
  const sign = d > 0 ? '+' : '';
  const valStr = Number.isInteger(curr) && Number.isInteger(prev) ? `${sign}${d}` : `${sign}${d.toFixed(2)}`;
  const arrow = d > 0 ? '↑' : '↓';
  const good = lowerIsBetter ? d < 0 : d > 0;
  return ` (${good ? '✓' : '!'}${arrow}${valStr}${suffix})`;
}

async function main() {
  let thresholds = { ...DEFAULT_THRESHOLDS };
  if (THRESHOLDS_IN) {
    const custom = JSON.parse(await fs.readFile(THRESHOLDS_IN, 'utf8'));
    thresholds = { ...thresholds, ...custom };
  }
  let prevReport = null;
  if (BASELINE_IN) {
    try {
      prevReport = JSON.parse(await fs.readFile(BASELINE_IN, 'utf8'));
    } catch (e) {
      console.warn(`⚠️ Could not load baseline ${BASELINE_IN}: ${e.message}`);
    }
  }

  console.log('========================================================================');
  console.log('  FOODMAP.LOL V15 — QUALITY GATE & 32-ROUND REGRESSION SCOREBOARD');
  console.log('========================================================================\n');

  const hardFailures = [];
  const thresholdBreaches = [];
  const warnings = [];

  const report = {
    timestamp: new Date().toISOString(),
    suites: {},
    bundle: null,
    assetVersions: null,
    hardInvariants: null,
    v15Metrics: null,
    v15Samples: {},
    thresholds,
    hardFailures,
    thresholdBreaches,
    warnings,
  };

  // 1. Sub-suites
  if (!SKIP_SUITES) {
    const vm = runCmd([path.join(ROOT_DIR, 'ml/verify_model.mjs')]);
    report.suites.verifyModel = { ok: vm.ok };
    if (!vm.ok) hardFailures.push('ml/verify_model.mjs failed');

    const tmpBench = '/tmp/v15_benchmark_report.json';
    const bm = runCmd([path.join(ROOT_DIR, 'ml/benchmark_all_planes.mjs'), '--json', tmpBench]);
    if (bm.ok) {
      const parsed = JSON.parse(await fs.readFile(tmpBench, 'utf8'));
      report.suites.benchmark = parsed.summary;
      const s = parsed.summary;
      if (s.anchorsLoaded < 48) hardFailures.push(`Missing anchors: ${s.anchorsMissing.join(', ')}`);
      if (s.globe.polarityPct < 99.0) hardFailures.push(`Globe polarity < 99.0%: ${s.globe.polarityPct}%`);
      if (s.flavor.polarityPct < 99.5) hardFailures.push(`Flavor polarity < 99.5%: ${s.flavor.polarityPct}%`);
      if (s.method.exactLanePct < 99.5) hardFailures.push(`Method exactLanePct < 99.5%: ${s.method.exactLanePct}%`);
    } else {
      report.suites.benchmark = { ok: false };
      hardFailures.push('ml/benchmark_all_planes.mjs failed');
    }

    const wt = runCmd(['--test', path.join(ROOT_DIR, 'worker/test/worker.test.mjs')]);
    const passMatch = wt.out.match(/ℹ pass (\d+)/);
    const failMatch = wt.out.match(/ℹ fail (\d+)/);
    report.suites.workerTest = {
      ok: wt.ok,
      pass: passMatch ? Number(passMatch[1]) : 0,
      fail: failMatch ? Number(failMatch[1]) : (wt.ok ? 0 : 1),
    };
    if (!wt.ok) hardFailures.push('worker/test/worker.test.mjs failed');

    console.log('1. CORE SUITES:');
    console.log(`   verify_model.mjs : ${vm.ok ? '✅ PASS' : '❌ FAIL'}`);
    console.log(`   worker.test.mjs  : ${wt.ok ? `✅ PASS (${report.suites.workerTest.pass}/${report.suites.workerTest.pass + report.suites.workerTest.fail})` : '❌ FAIL'}`);
    if (report.suites.benchmark?.globe) {
      const b = report.suites.benchmark;
      const pb = prevReport?.suites?.benchmark || ROUND0_BENCHMARK;
      console.log(`   benchmark (48/48): anchors=${b.anchorsLoaded}/48 | dishes=${b.dishCount}`);
      console.log(`     Globe  : exactCat=${b.globe.exactCategoryPct}%${fmtDelta(b.globe.exactCategoryPct, pb.globe?.exactCategoryPct, 'pp', false)} | course=${b.globe.coursePct}%${fmtDelta(b.globe.coursePct, pb.globe?.coursePct, 'pp', false)} | pol=${b.globe.polarityPct}% | meat=${b.globe.meatRetentionPct}% | veg=${b.globe.vegRetentionPct}% | fmt/craft=${b.globe.formatOrCraftPct}% | T12=${b.globe.tier12Pct}%`);
      console.log(`     Flavor : pol=${b.flavor.polarityPct}% | posDelta=${b.flavor.posDeltaHitPct}% | axisDom=${b.flavor.axisDominantPct}%${fmtDelta(b.flavor.axisDominantPct, pb.flavor?.axisDominantPct, 'pp', false)} | exactCat=${b.flavor.exactCategoryPct}% | course=${b.flavor.courseRetentionPct}%`);
      console.log(`     Method : lane=${b.method.exactLanePct}% | pol=${b.method.polarityPct}% | timeTol=${b.method.timeWithinTolPct}% | MAE=${b.method.timeMaeMin}m | flavSim=${b.method.meanFlavorSim}`);
    }
    console.log('');
  }

  // 2. Bundle size audit
  const bundle = await checkBundleSizes();
  report.bundle = bundle;
  if (!bundle.withinBudget) hardFailures.push(`Bundle exceeds 12MB raw / 6MB gzip budget: ${bundle.rawMB}MB raw, ${bundle.gzip9MB}MB gz`);
  console.log('2. BUNDLE SIZE AUDIT:');
  for (const [fn, sz] of Object.entries(bundle.files)) {
    console.log(`   ${fn.padEnd(16)} raw=${String(sz.raw).padStart(9)} B (${(sz.raw / 1024).toFixed(1).padStart(7)} KB) | gz6=${(sz.gzip6 / 1024).toFixed(1).padStart(6)} KB | gz9=${(sz.gzip9 / 1024).toFixed(1).padStart(6)} KB`);
  }
  console.log(`   TOTAL            raw=${bundle.rawMB.toFixed(2)} MB (<=12.0) | gz6=${bundle.gzip6MB.toFixed(2)} MB | gz9=${bundle.gzip9MB.toFixed(2)} MB (<=6.0) ${bundle.withinBudget ? '✅' : '❌'}\n`);

  // 3. Load model artifacts directly
  const { loadFlavorEngine } = await import(ENGINE_PATH);
  const engine = await loadFlavorEngine(MODEL_DIR);
  const stats = engine.getStats();
  const atlas = JSON.parse(await fs.readFile(path.join(MODEL_DIR, 'atlas.json'), 'utf8'));
  const dBuf = await fs.readFile(path.join(MODEL_DIR, 'dishes.bin'));
  const bin = parseDishesBinFull(dBuf, atlas.contextDims?.length || 20);
  const assetVers = await checkAssetVersions();
  report.assetVersions = assetVers;
  if (!assetVers.synced) warnings.push(`ASSET_VER mismatch: ${JSON.stringify(assetVers)}`);

  const countryById = new Map((atlas.countries || []).map((c) => [c.id, c]));
  const kitchenById = new Map((atlas.kitchens || []).map((k) => [k.id, k]));
  const archIds = (atlas.archetypes || []).map((a) => (typeof a === 'string' ? a : a.id));
  const linIds = (atlas.lineages || []).map((l) => (typeof l === 'string' ? l : l.id));

  // Hard invariant accumulators
  let emDashCount = 0;
  let cyrillicCount = 0;
  let tropicalSeasonViolations = 0;
  let blurbHygieneErrors = 0;
  const dishesByCountry = new Map();

  // V15 defect accumulators
  const shiftedBreakdown = {
    fmt4_skewer: 0,
    fmt5_fried: 0,
    fmt6_stew: 0,
    fmt7_roasted: 0,
    fmt8_flatbread: 0,
    fmt9_dumpling: 0,
    fmt10_stuffed: 0,
    fmt14_seafood: 0,
  };
  let bakedSavoryPieLineage = 0;
  const citrusRindBeefSamples = [];
  const meatMarkedVegSamples = [];
  const dessertsWithMeatIngsSamples = [];
  const pigeonPeaGameBirdSamples = [];
  const kidneyBeanFalseNonVegSamples = [];
  let cookMinutes169Spikes = 0;
  let cookMinutes226Spikes = 0;
  const rawSaladGe40Samples = [];
  const slowBraiseLe20Samples = [];
  let nonAsianWokGlazed = 0;
  let lowSweetDesserts = 0;
  let highSweetSavory = 0;
  let negQualityStubs = 0;
  let hardStubsQleNeg25 = 0;
  let roboticFallbackBlurbs = 0;
  let sweetSavoryBlurb = 0;
  let zeroHeroMasks = 0;
  let zeroDessertMaskCount = 0;
  const wikiArtifactBlurbs = [];
  const savoryFritterMarkedSweetSamples = [];
  const missingTitleProteinSamples = [];
  const recipeStepBlurbs = [];
  const blurbFreq = new Map();
  const actualIngUses = new Uint32Array(atlas.ingredients.length);

  for (let i = 0; i < stats.dishCount; i++) {
    const row = atlas.dishes[i];
    const d = engine.getDish(i);
    if (!dishesByCountry.has(d.countryId)) dishesByCountry.set(d.countryId, []);
    dishesByCountry.get(d.countryId).push({ idx: i, row, d });

    // Hard hygiene
    if (/[—–]/.test(d.name) || /[—–]/.test(d.blurb || '')) emDashCount++;
    if (/[\u0400-\u04FF]/.test(d.name) || /[\u0400-\u04FF]/.test(d.blurb || '')) cyrillicCount++;
    const cObj = countryById.get(d.countryId);
    if (cObj?.climate === 'tropical' && bin.ctx && bin.ctx[i * 20 + 8] !== 0) tropicalSeasonViolations++;
    const blurb = (d.blurb || '').trim();
    if (
      !blurb ||
      /\b(flatbread & pizza|slow braise & roast|wok & glazed|pastry & sweet|soup & broth|taco & wrap|crisp & fried|salad & fresh|charred & grilled|baked & gratin|noodles & pasta|dumpling & filled|dip & small plate|egg & skillet)\b/i.test(blurb) ||
      /\b(simmered curry simmered|char-grilled.*char-grilled|crisp-fried.*crisp-fried|oven-baked.*oven-baked|wok-tossed.*wok-tossed)\b/i.test(blurb) ||
      /\b(and|with|in|of|or|the|a|an|for|to|from)\.\s*$/i.test(blurb)
    ) {
      blurbHygieneErrors++;
    }

    // Track actual ingredient usage
    for (const ingIdx of row[7] || []) {
      if (ingIdx >= 0 && ingIdx < actualIngUses.length) actualIngUses[ingIdx]++;
    }

    // 1. Shifted fmt_idx archetypes (stale 8-slot mapping in multilingual_vocab.py)
    const fmt = row[2];
    const aId = archIds[bin.archetype[i]] || '';
    if (fmt === 4 && aId === 'grilled_skewer_bbq') shiftedBreakdown.fmt4_skewer++;
    else if (fmt === 5 && aId === 'fried_crispy_cutlet') shiftedBreakdown.fmt5_fried++;
    else if (fmt === 6 && (aId === 'rich_curry_stew' || aId === 'braised_legume_dal')) shiftedBreakdown.fmt6_stew++;
    else if (fmt === 7 && (aId === 'roasted_meat_poultry' || aId === 'seafood_stew_roast')) shiftedBreakdown.fmt7_roasted++;
    else if (fmt === 8 && aId === 'flatbread_pizza') shiftedBreakdown.fmt8_flatbread++;
    else if (fmt === 9 && aId === 'dumpling') shiftedBreakdown.fmt9_dumpling++;
    else if (fmt === 10 && aId === 'stuffed_pastry_pie') shiftedBreakdown.fmt10_stuffed++;
    else if (fmt === 14 && aId === 'seafood_stew_roast' && row[3] !== 3) shiftedBreakdown.fmt14_seafood++;

    // Poisoned baked_savory_pie_gratin lineage
    const lId = bin.lineage ? linIds[bin.lineage[i]] : '';
    if (lId === 'baked_savory_pie_gratin') bakedSavoryPieLineage++;

    // 2. Citrus/veg rind false beef bitmask (bit4=16 in meatAll/meatTitle)
    const ingStr = (row[7] || []).map((idx) => atlas.ingredients[idx] || '').join(' ');
    const textAll = `${d.name} ${blurb} ${ingStr}`;
    const hasBeefBit = bin.inv && (((bin.inv.meatAll[i] & 16) !== 0) || ((bin.inv.meatTitle[i] & 16) !== 0));
    if (hasBeefBit && RIND_TEXT_RX.test(textAll) && !REAL_BEEF_RX.test(textAll)) {
      citrusRindBeefSamples.push({ id: i, cid: d.countryId, name: d.name });
    }

    // 3. Meat/seafood wrongly marked vegetarian (title, meatTitle bitmask, OR explicit non-seasoning meat/fish vocab ID)
    const ingList = (row[7] || []).map((idx) => atlas.ingredients[idx] || '');
    if (d.isVegetarian) {
      const hasMeatTitleBit = bin.inv && bin.inv.meatTitle[i] !== 0;
      const hasExplicitMeatTitle = EXPLICIT_MEAT_TITLE_RX.test(d.name);
      const explicitMeatIngs = ingList.filter((ing) => MEAT_ING_NON_SEASONING_RX.test(ing));
      const isVegExempt = VEG_OVERRIDE_RX.test(d.name) || NON_MEAT_COMPOUND_RX.test(d.name);
      if ((((hasMeatTitleBit || hasExplicitMeatTitle) && !isVegExempt) || explicitMeatIngs.length > 0)) {
        meatMarkedVegSamples.push({ id: i, cid: d.countryId, name: d.name, meatTitle: bin.inv ? bin.inv.meatTitle[i] : 0, ings: explicitMeatIngs });
      }
    }

    // 3b. Adversarial edge cases: desserts with meat/fish ings, pigeon peas -> game bird, kidney bean -> false non-veg
    if (d.course === 'Sweet & Bakery') {
      const badMeatIngs = ingList.filter((ing) => MEAT_ING_STRICT_RX.test(ing));
      if (badMeatIngs.length > 0) {
        dessertsWithMeatIngsSamples.push({ id: i, cid: d.countryId, name: d.name, ings: badMeatIngs });
      }
    }
    if (/\bpigeon\s+peas?\b/i.test(textAll) && bin.inv && (((bin.inv.meatAll[i] & 8) !== 0) || ((bin.inv.meatTitle[i] & 8) !== 0))) {
      pigeonPeaGameBirdSamples.push({ id: i, cid: d.countryId, name: d.name });
    }
    if (
      !d.isVegetarian &&
      ingList.some((ing) => /\bkidney\s+bean/i.test(ing)) &&
      bin.inv && bin.inv.meatAll[i] === 0 && bin.inv.meatTitle[i] === 0 &&
      !ingList.some((ing) => MEAT_ING_STRICT_RX.test(ing) || /\b(stock|broth|fish sauce|oyster sauce|lard|tallow|dripping|bonito|katsuobushi|shrimp paste)\b/i.test(ing)) &&
      !EXPLICIT_MEAT_TITLE_RX.test(d.name)
    ) {
      kidneyBeanFalseNonVegSamples.push({ id: i, cid: d.countryId, name: d.name });
    }
    // 4. Cook time anomalies
    const mins = d.cookMinutes;
    if (mins === 169) cookMinutes169Spikes++;
    if (mins === 226) cookMinutes226Spikes++;
    if ((d.craftId === 'fresh' || fmt === 11) && mins >= 40) {
      rawSaladGe40Samples.push({ id: i, cid: d.countryId, name: d.name, mins, craft: d.craftId });
    }
    if ((d.craftId === 'simmer' || fmt === 10) && mins <= 20) {
      slowBraiseLe20Samples.push({ id: i, cid: d.countryId, name: d.name, mins, craft: d.craftId });
    }

    // 5. Non-Asian Wok & Glazed
    if (fmt === 9 && cObj && !ASIAN_CONTINENTS.has(cObj.continent) && !ASIAN_EXTRA_ISO.has(d.countryId)) {
      nonAsianWokGlazed++;
    }

    // 6. Flavor calibration anomalies (flavors = [rich, fiery, bright, savory, aromatic, sweet])
    const sweet = bin.flavors[i * 6 + 5] / 255;
    if (d.course === 'Sweet & Bakery' && sweet < 0.50) lowSweetDesserts++;
    if (d.course !== 'Sweet & Bakery') {
      if (sweet >= 0.72 || (sweet >= 0.60 && !SWEET_SAVORY_ALLOWED_RX.test(`${d.name} ${ingStr}`))) {
        highSweetSavory++;
      }
    }

    // 7. Negative quality stubs
    if (bin.inv && bin.inv.quality[i] < 0) negQualityStubs++;
    if (bin.inv && bin.inv.quality[i] <= -25) hardStubsQleNeg25++;

    // 8. Blurbs: robotic fallback, duplicates, raw recipe-step/MT, sweet-with-savory blurb, wiki IPA/fragment artifacts
    if (ROBOTIC_BLURB_RX.test(blurb)) roboticFallbackBlurbs++;
    if (d.course === 'Sweet & Bakery' && SWEET_SAVORY_BLURB_RX.test(blurb)) sweetSavoryBlurb++;
    const parenOpens = (blurb.match(/\(/g) || []).length;
    const parenCloses = (blurb.match(/\)/g) || []).length;
    if (WIKI_ARTIFACT_BLURB_CS_RX.test(blurb) || WIKI_ARTIFACT_BLURB_CI_RX.test(blurb) || parenOpens !== parenCloses || blurb.length < 28) {
      wikiArtifactBlurbs.push({ id: i, cid: d.countryId, name: d.name, blurb: blurb.slice(0, 80) });
    }
    if (d.course === 'Sweet & Bakery' && FRITTER_TITLE_RX.test(d.name) && ingList.some((ing) => SAVORY_FRITTER_ING_RX.test(ing))) {
      savoryFritterMarkedSweetSamples.push({ id: i, cid: d.countryId, name: d.name });
    }
    if (bin.inv && bin.inv.heroAllLo[i] === 0 && bin.inv.heroAllHi[i] === 0 && bin.inv.heroTitleLo[i] === 0 && bin.inv.heroTitleHi[i] === 0) {
      zeroHeroMasks++;
    }
    if (d.course === 'Sweet & Bakery' && bin.inv && bin.inv.dessert[i] === 0) {
      zeroDessertMaskCount++;
    }
    if (d.course !== 'Sweet & Bakery' && !d.isVegetarian && !TITLE_PROTEIN_EXEMPT_RX.test(d.name)) {
      const ingPipe = ingList.join(' | ');
      for (const [label, tRx, iRx] of TITLE_PROTEIN_RULES) {
        if (tRx.test(d.name) && !iRx.test(ingPipe)) {
          missingTitleProteinSamples.push({ id: i, cid: d.countryId, name: d.name, missing: label });
          break;
        }
      }
    }
    if (RECIPE_STEP_OR_MT_BLURB_RX.test(blurb)) {
      recipeStepBlurbs.push({ id: i, cid: d.countryId, name: d.name, blurb: blurb.slice(0, 90) });
    }
    blurbFreq.set(blurb, (blurbFreq.get(blurb) || 0) + 1);
  }

  // Stale embedding polarity outliers (z_core wrong-polarity cosine margin > 0.25)
  // and severe savory category outliers (z_core or z_soul: own_cat_sim < 0.30 && best - own > 0.35)
  let staleEmbeddingPolarityOutliers = 0;
  const staleEmbeddingSamples = [];
  const severeCatOutlierSet = new Set();
  const severeCatSamples = [];
  const computeCatCentroids = (vecs, dim) => {
    const cent = Array.from({ length: 15 }, () => new Float32Array(dim));
    for (let i = 0; i < stats.dishCount; i++) {
      const c = bin.inv.cat[i];
      if (c >= 15) continue;
      const b = i * dim;
      const t = cent[c];
      for (let j = 0; j < dim; j++) t[j] += vecs[b + j];
    }
    for (let c = 0; c < 15; c++) {
      let ns = 0;
      for (let j = 0; j < dim; j++) ns += cent[c][j] * cent[c][j];
      if (ns > 1e-12) {
        const inv = 1.0 / Math.sqrt(ns);
        for (let j = 0; j < dim; j++) cent[c][j] *= inv;
      }
    }
    return cent;
  };
  if (bin.zCore && bin.dCore > 0 && bin.inv) {
    const dCore = bin.dCore;
    const cent = computeCatCentroids(bin.zCore, dCore);
    const sims = new Float32Array(15);
    for (let i = 0; i < stats.dishCount; i++) {
      const c = bin.inv.cat[i];
      if (c >= 15) continue;
      const b = i * dCore;
      for (let k = 0; k < 15; k++) {
        let s = 0;
        const ck = cent[k];
        for (let j = 0; j < dCore; j++) s += bin.zCore[b + j] * ck[j];
        sims[k] = s;
      }
      let maxSav = -2;
      for (let k = 0; k < 14; k++) if (sims[k] > maxSav) maxSav = sims[k];
      const margin = c === 14 ? (maxSav - sims[14]) : (sims[14] - maxSav);
      if (margin > 0.25) {
        staleEmbeddingPolarityOutliers++;
        if (staleEmbeddingSamples.length < 10) {
          staleEmbeddingSamples.push({ id: i, name: atlas.dishes[i][0], cat: c, margin: +margin.toFixed(3) });
        }
      }
      if (c < 14 && sims[c] < 0.30 && (maxSav - sims[c]) > 0.35) {
        severeCatOutlierSet.add(i);
        if (severeCatSamples.length < 10) {
          severeCatSamples.push({ id: i, name: atlas.dishes[i][0], cat: c, space: 'z_core', own: +sims[c].toFixed(3), best: +maxSav.toFixed(3) });
        }
      }
    }
  }
  if (bin.zSoul && bin.dSoul > 0 && bin.inv) {
    const dSoul = bin.dSoul;
    const cent = computeCatCentroids(bin.zSoul, dSoul);
    const sims = new Float32Array(15);
    for (let i = 0; i < stats.dishCount; i++) {
      const c = bin.inv.cat[i];
      if (c >= 14) continue;
      const b = i * dSoul;
      let maxSav = -2;
      for (let k = 0; k < 14; k++) {
        let s = 0;
        const ck = cent[k];
        for (let j = 0; j < dSoul; j++) s += bin.zSoul[b + j] * ck[j];
        sims[k] = s;
        if (s > maxSav) maxSav = s;
      }
      if (sims[c] < 0.30 && (maxSav - sims[c]) > 0.35) {
        if (!severeCatOutlierSet.has(i) && severeCatSamples.length < 10) {
          severeCatSamples.push({ id: i, name: atlas.dishes[i][0], cat: c, space: 'z_soul', own: +sims[c].toFixed(3), best: +maxSav.toFixed(3) });
        }
        severeCatOutlierSet.add(i);
      }
    }
  }
  const severeCategoryEmbeddingOutliers = severeCatOutlierSet.size;

  // Country-level checks: sparse (<6), dishCount sync, thin countries (<=10, <=15, <=20), rotated-staple clones
  let sparseCountries = 0;
  let dishCountMismatches = 0;
  let thinCountriesLe10 = 0;
  let thinCountriesLe15 = 0;
  let thinCountriesLe20 = 0;
  const countriesMissingDessertList = [];
  const countriesMissingBowlList = [];
  const countriesMissingFreshList = [];
  const countriesMissingVegSavoryList = [];
  let rotatedStapleExactClones = 0;
  let rotatedStapleCloneDishes = 0;
  let rotatedStapleCountries = 0;
  let thinCountryCloneDishes = 0;
  const cloneCountrySamples = [];

  for (const c of atlas.countries || []) {
    const list = dishesByCountry.get(c.id) || [];
    const actual = list.length;
    const k = kitchenById.get(c.id);
    if (actual < 6) sparseCountries++;
    if (c.dishCount !== actual || (k && k.dishCount !== actual)) dishCountMismatches++;
    if (actual <= 10) thinCountriesLe10++;
    if (actual <= 15) thinCountriesLe15++;
    if (actual <= 20) thinCountriesLe20++;
    if (!list.some((x) => x.d.course === 'Sweet & Bakery')) countriesMissingDessertList.push(c.id);
    if (!list.some((x) => x.d.course === 'Bowl & Soup')) countriesMissingBowlList.push(c.id);
    if (!list.some((x) => x.d.course === 'Fresh & Small Plate')) countriesMissingFreshList.push(c.id);
    if (!list.some((x) => x.d.isVegetarian && x.d.course !== 'Sweet & Bakery')) countriesMissingVegSavoryList.push(c.id);

    // Within-country ingredient clone detection (rotated-staple clones)
    const clonedSet = new Set();
    let cExact = 0;
    for (let a = 0; a < list.length; a++) {
      const sA = new Set(list[a].row[7] || []);
      if (sA.size < 3) continue;
      for (let b = a + 1; b < list.length; b++) {
        const sB = new Set(list[b].row[7] || []);
        if (sB.size < 3) continue;
        let inter = 0;
        for (const x of sA) if (sB.has(x)) inter++;
        const union = sA.size + sB.size - inter;
        if (inter === union) {
          cExact++;
          rotatedStapleExactClones++;
        }
        if (union > 0 && inter / union >= 0.75) {
          clonedSet.add(list[a].idx);
          clonedSet.add(list[b].idx);
        }
      }
    }
    if (clonedSet.size > 0) {
      rotatedStapleCloneDishes += clonedSet.size;
      rotatedStapleCountries++;
      if (actual <= 25) thinCountryCloneDishes += clonedSet.size;
      if (actual <= 25) cloneCountrySamples.push(`${c.id.toUpperCase()}(${clonedSet.size}/${actual},exact=${cExact})`);
    }
  }

  // Duplicate blurbs
  let duplicateBlurbGroups = 0;
  let duplicateBlurbDishes = 0;
  for (const [, cnt] of blurbFreq.entries()) {
    if (cnt > 1) {
      duplicateBlurbGroups++;
      duplicateBlurbDishes += cnt;
    }
  }

  // Vocab dead, active garbled, active junk, and active spelling/plural collision slots
  const deadVocabList = [];
  const garbledVocabList = [];
  const activeJunkVocabList = [];
  const vocabNormBuckets = new Map();
  const normVocabKey = (s) => s.toLowerCase().replace(/\bchill(?:i|y)\b/g, 'chili').replace(/\byoghurt\b/g, 'yogurt').replace(/\bflavour/g, 'flavor').replace(/ies$/, 'y').replace(/s$/, '').trim();
  for (let i = 0; i < atlas.ingredients.length; i++) {
    const ing = atlas.ingredients[i];
    const cnt = actualIngUses[i];
    if (cnt === 0) {
      deadVocabList.push(`${i}:${ing}`);
      continue;
    }
    const nk = normVocabKey(ing);
    if (!vocabNormBuckets.has(nk)) vocabNormBuckets.set(nk, []);
    vocabNormBuckets.get(nk).push(`${i}:${ing}(${cnt})`);
    if (JUNK_VOCAB_SET.has(ing.toLowerCase())) {
      activeJunkVocabList.push(`${i}:${ing}(${cnt})`);
    }
    if (
      GARBLED_VOCAB_RX.test(ing) ||
      /\d/.test(ing) ||
      ing.length <= 2 ||
      /[^a-z0-9'\s\-]/.test(ing) ||
      /\b(bicarbonate soda|molasse)\b/i.test(ing)
    ) {
      garbledVocabList.push(`${i}:${ing}(${cnt})`);
    }
  }
  const vocabCollisionList = [];
  for (const [k, arr] of vocabNormBuckets.entries()) {
    if (arr.length > 1) vocabCollisionList.push(`${k}:[${arr.join('|')}]`);
  }

  // Page-1 exact/folded duplicates & Page-1 robotic blurbs check across 213 countries
  let page1ExactDupes = 0;
  let page1RoboticBlurbCount = 0;
  for (const c of atlas.countries || []) {
    const ks = engine.getKitchensForCountry(c.id);
    const top15 = ks.length ? engine.searchDishes('', { kitchenId: ks[0].id, limit: 15 }) : [];
    for (let rank = 0; rank < Math.min(12, top15.length); rank++) {
      if (ROBOTIC_BLURB_RX.test((top15[rank].blurb || '').trim())) page1RoboticBlurbCount++;
    }
    if ((c.dishCount || 0) <= 7) continue;
    const seen = new Set();
    for (const d of top15) {
      const norm = normalizeCanon(d.name);
      const toks = norm.split(' ').filter((t) => t && !FILLER_MODIFIERS.has(t));
      const key = (toks.length ? toks : norm.split(' ')).join('');
      if (seen.has(key)) page1ExactDupes++;
      else seen.add(key);
    }
  }

  // Hard invariant checks
  if (sparseCountries > 0) hardFailures.push(`${sparseCountries} countries have < 6 dishes`);
  if (dishCountMismatches > 0) hardFailures.push(`${dishCountMismatches} country/kitchen dishCount mismatches`);
  if (emDashCount > 0) hardFailures.push(`${emDashCount} em/en-dash violations`);
  if (cyrillicCount > 0) hardFailures.push(`${cyrillicCount} raw Cyrillic violations`);
  if (tropicalSeasonViolations > 0) hardFailures.push(`${tropicalSeasonViolations} tropical harvest_seasonal != 0 violations`);
  if (blurbHygieneErrors > 0) hardFailures.push(`${blurbHygieneErrors} blurb hygiene violations`);
  if (page1ExactDupes > 0) hardFailures.push(`${page1ExactDupes} Page-1 exact canonical duplicates`);

  report.hardInvariants = {
    dishCount: stats.dishCount,
    countryCount: stats.countryCount,
    kitchenCount: stats.kitchenCount,
    sparseCountries,
    dishCountMismatches,
    emDashCount,
    cyrillicCount,
    tropicalSeasonViolations,
    blurbHygieneErrors,
    page1ExactDupes,
  };

  const shiftedFmtIdxArchetypes = Object.values(shiftedBreakdown).reduce((a, b) => a + b, 0);
  const roboticFallbackBlurbPct = +((100 * roboticFallbackBlurbs) / stats.dishCount).toFixed(2);
  const zeroHeroMaskPct = +((100 * zeroHeroMasks) / stats.dishCount).toFixed(2);

  const v15Metrics = {
    shiftedFmtIdxArchetypes,
    shiftedBreakdown,
    bakedSavoryPieLineage,
    citrusRindBeefBitmask: citrusRindBeefSamples.length,
    meatMarkedVeg: meatMarkedVegSamples.length,
    dessertsWithMeatIngs: dessertsWithMeatIngsSamples.length,
    pigeonPeaGameBird: pigeonPeaGameBirdSamples.length,
    kidneyBeanFalseNonVeg: kidneyBeanFalseNonVegSamples.length,
    rotatedStapleCloneDishes,
    rotatedStapleExactClones,
    rotatedStapleCountries,
    thinCountryCloneDishes,
    cookMinutes169Spikes,
    cookMinutes226Spikes,
    rawSaladGe40m: rawSaladGe40Samples.length,
    slowBraiseLe20m: slowBraiseLe20Samples.length,
    nonAsianWokGlazed,
    lowSweetDesserts,
    highSweetSavory,
    negQualityStubs,
    hardStubsQleNeg25,
    deadVocabSlots: deadVocabList.length,
    garbledVocabSlots: garbledVocabList.length,
    vocabCollisionSlots: vocabCollisionList.length,
    activeJunkVocabSlots: activeJunkVocabList.length,
    roboticFallbackBlurbs,
    roboticFallbackBlurbPct,
    page1RoboticBlurbCount,
    duplicateBlurbGroups,
    duplicateBlurbDishes,
    recipeStepOrMtBlurbs: recipeStepBlurbs.length,
    sweetSavoryBlurb,
    wikiArtifactBlurbs: wikiArtifactBlurbs.length,
    savoryFritterMarkedSweet: savoryFritterMarkedSweetSamples.length,
    countriesMissingDessert: countriesMissingDessertList.length,
    countriesMissingBowl: countriesMissingBowlList.length,
    countriesMissingFresh: countriesMissingFreshList.length,
    countriesMissingVegSavory: countriesMissingVegSavoryList.length,
    zeroDessertMaskCount,
    missingTitleProteinCount: missingTitleProteinSamples.length,
    staleEmbeddingPolarityOutliers,
    severeCategoryEmbeddingOutliers,
    zeroHeroMasks,
    zeroHeroMaskPct,
    thinCountriesLe10,
    thinCountriesLe15,
    thinCountriesLe20,
  };
  report.v15Metrics = v15Metrics;
  report.v15Samples = {
    citrusRindBeef: citrusRindBeefSamples.slice(0, 10),
    meatMarkedVeg: meatMarkedVegSamples.slice(0, 15),
    dessertsWithMeatIngs: dessertsWithMeatIngsSamples.slice(0, 10),
    pigeonPeaGameBird: pigeonPeaGameBirdSamples.slice(0, 10),
    kidneyBeanFalseNonVeg: kidneyBeanFalseNonVegSamples.slice(0, 10),
    rawSaladGe40: rawSaladGe40Samples.slice(0, 10),
    slowBraiseLe20: slowBraiseLe20Samples.slice(0, 10),
    recipeStepBlurbs: recipeStepBlurbs.slice(0, 10),
    wikiArtifactBlurbs: wikiArtifactBlurbs.slice(0, 15),
    savoryFritterMarkedSweet: savoryFritterMarkedSweetSamples.slice(0, 10),
    missingTitleProtein: missingTitleProteinSamples.slice(0, 15),
    staleEmbeddingPolarityOutliers: staleEmbeddingSamples,
    severeCategoryEmbeddingOutliers: severeCatSamples,
    countriesMissingDessert: countriesMissingDessertList,
    countriesMissingBowl: countriesMissingBowlList,
    countriesMissingFresh: countriesMissingFreshList,
    countriesMissingVegSavory: countriesMissingVegSavoryList,
    garbledVocab: garbledVocabList.slice(0, 20),
    vocabCollisions: vocabCollisionList.slice(0, 20),
    activeJunkVocab: activeJunkVocabList.slice(0, 20),
    thinCloneCountries: cloneCountrySamples.slice(0, 15),
  };

  console.log('3. HARD CONTRACT & HYGIENE INVARIANTS:');
  console.log(`   Catalog: ${stats.dishCount.toLocaleString()} dishes | ${stats.countryCount} countries | ${stats.kitchenCount} kitchens`);
  console.log(`   ASSET_VER synced=${assetVers.synced} (fe=${assetVers.feVer}, app=${assetVers.appVer}, html=${assetVers.htmlAppVer}/${assetVers.htmlCssVer})`);
  console.log(`   sparse(<6)=${sparseCountries} | countSyncErr=${dishCountMismatches} | emDash=${emDashCount} | cyrillic=${cyrillicCount} | tropCtx8=${tropicalSeasonViolations} | blurbErr=${blurbHygieneErrors} | p1Dupes=${page1ExactDupes}\n`);

  console.log('4. V15 P0/P1 TRACKED DEFECT SCOREBOARD:');
  const rows = [
    ['shiftedFmtIdxArchetypes', 'Shifted fmt_idx archetypes (8 buckets)', v15Metrics.shiftedFmtIdxArchetypes, thresholds.shiftedFmtIdxArchetypes, ''],
    ['bakedSavoryPieLineage', 'Poisoned baked_savory_pie_gratin lin', v15Metrics.bakedSavoryPieLineage, thresholds.bakedSavoryPieLineage, ''],
    ['citrusRindBeefBitmask', 'Citrus/veg rind false beef bitmask', v15Metrics.citrusRindBeefBitmask, thresholds.citrusRindBeefBitmask, ''],
    ['meatMarkedVeg', 'Meat/seafood wrongly marked veg=1', v15Metrics.meatMarkedVeg, thresholds.meatMarkedVeg, ''],
    ['dessertsWithMeatIngs', 'Desserts w/ bogus meat/fish ings', v15Metrics.dessertsWithMeatIngs, thresholds.dessertsWithMeatIngs, ''],
    ['pigeonPeaGameBird', 'Pigeon peas -> game bird bitmask', v15Metrics.pigeonPeaGameBird, thresholds.pigeonPeaGameBird, ''],
    ['kidneyBeanFalseNonVeg', 'Meat-free kidney bean marked veg=0', v15Metrics.kidneyBeanFalseNonVeg, thresholds.kidneyBeanFalseNonVeg, ''],
    ['rotatedStapleCloneDishes', 'Rotated-staple clone dishes (J>=0.75)', v15Metrics.rotatedStapleCloneDishes, thresholds.rotatedStapleCloneDishes, ''],
    ['rotatedStapleExactClones', 'Within-country exact ing-set clones', v15Metrics.rotatedStapleExactClones, thresholds.rotatedStapleExactClones, ''],
    ['thinCountryCloneDishes', 'Thin-country (<=25) clone dishes', v15Metrics.thinCountryCloneDishes, thresholds.thinCountryCloneDishes, ''],
    ['cookMinutes169Spikes', 'cookMinutes == 169 clamp spikes', v15Metrics.cookMinutes169Spikes, thresholds.cookMinutes169Spikes, ''],
    ['cookMinutes226Spikes', 'cookMinutes == 226 clamp spikes', v15Metrics.cookMinutes226Spikes, thresholds.cookMinutes226Spikes, ''],
    ['rawSaladGe40m', 'Raw/Fresh/Salad dishes >= 40m', v15Metrics.rawSaladGe40m, thresholds.rawSaladGe40m, ''],
    ['slowBraiseLe20m', 'Slow Braise/Simmer dishes <= 20m', v15Metrics.slowBraiseLe20m, thresholds.slowBraiseLe20m, ''],
    ['nonAsianWokGlazed', 'Non-Asian Wok & Glazed mislabels', v15Metrics.nonAsianWokGlazed, thresholds.nonAsianWokGlazed, ''],
    ['lowSweetDesserts', 'Low-sweet desserts (sweet < 0.50)', v15Metrics.lowSweetDesserts, thresholds.lowSweetDesserts, ''],
    ['highSweetSavory', 'High-sweet savory (unjustified)', v15Metrics.highSweetSavory, thresholds.highSweetSavory, ''],
    ['negQualityStubs', 'Negative quality (cat_quality < 0)', v15Metrics.negQualityStubs, thresholds.negQualityStubs, ''],
    ['hardStubsQleNeg25', 'Hard stubs/novelty (quality <= -25)', v15Metrics.hardStubsQleNeg25, thresholds.hardStubsQleNeg25, ''],
    ['deadVocabSlots', 'Dead vocab slots (0 dishes)', v15Metrics.deadVocabSlots, thresholds.deadVocabSlots, ''],
    ['garbledVocabSlots', 'Active garbled/prep vocab slots', v15Metrics.garbledVocabSlots, thresholds.garbledVocabSlots, ''],
    ['vocabCollisionSlots', 'Active spelling/plural vocab dupes', v15Metrics.vocabCollisionSlots, thresholds.vocabCollisionSlots, ''],
    ['activeJunkVocabSlots', 'Active junk/foreign-salt vocab slots', v15Metrics.activeJunkVocabSlots, thresholds.activeJunkVocabSlots, ''],
    ['roboticFallbackBlurbPct', 'Robotic fallback blurb %', v15Metrics.roboticFallbackBlurbPct, thresholds.roboticFallbackBlurbPct, '%'],
    ['page1RoboticBlurbCount', 'Page-1 (top 12 x 213) robotic blurbs', v15Metrics.page1RoboticBlurbCount, thresholds.page1RoboticBlurbCount, ''],
    ['duplicateBlurbGroups', 'Duplicate blurb groups', v15Metrics.duplicateBlurbGroups, thresholds.duplicateBlurbGroups, ''],
    ['recipeStepOrMtBlurbs', 'Raw recipe-step / MT blurbs', v15Metrics.recipeStepOrMtBlurbs, thresholds.recipeStepOrMtBlurbs, ''],
    ['sweetSavoryBlurb', 'Desserts w/ savory stew/braise blurb', v15Metrics.sweetSavoryBlurb, thresholds.sweetSavoryBlurb, ''],
    ['wikiArtifactBlurbs', 'Wiki IPA / fragment blurb leaks', v15Metrics.wikiArtifactBlurbs, thresholds.wikiArtifactBlurbs, ''],
    ['savoryFritterMarkedSweet', 'Savory fritters wrongly marked sweet', v15Metrics.savoryFritterMarkedSweet, thresholds.savoryFritterMarkedSweet, ''],
    ['countriesMissingDessert', 'Countries missing any dessert (of 213)', v15Metrics.countriesMissingDessert, thresholds.countriesMissingDessert, ''],
    ['countriesMissingBowl', 'Countries missing Bowl & Soup (of 213)', v15Metrics.countriesMissingBowl, thresholds.countriesMissingBowl, ''],
    ['countriesMissingFresh', 'Countries missing Fresh/Small (of 213)', v15Metrics.countriesMissingFresh, thresholds.countriesMissingFresh, ''],
    ['countriesMissingVegSavory', 'Countries missing Veg Savory (of 213)', v15Metrics.countriesMissingVegSavory, thresholds.countriesMissingVegSavory, ''],
    ['zeroDessertMaskCount', 'Desserts with zero dessert bitmask', v15Metrics.zeroDessertMaskCount, thresholds.zeroDessertMaskCount, ''],
    ['missingTitleProteinCount', 'Savory dishes missing title protein', v15Metrics.missingTitleProteinCount, thresholds.missingTitleProteinCount, ''],
    ['staleEmbeddingPolarityOutliers', 'Stale z_core wrong-polarity (>0.25)', v15Metrics.staleEmbeddingPolarityOutliers, thresholds.staleEmbeddingPolarityOutliers, ''],
    ['severeCategoryEmbeddingOutliers', 'Severe savory cat outliers (z_c/z_s)', v15Metrics.severeCategoryEmbeddingOutliers, thresholds.severeCategoryEmbeddingOutliers, ''],
    ['zeroHeroMaskPct', 'Zero-hero-mask catalog rate', v15Metrics.zeroHeroMaskPct, thresholds.zeroHeroMaskPct, '%'],
    ['thinCountriesLe10', 'Thin countries (<= 10 dishes)', v15Metrics.thinCountriesLe10, thresholds.thinCountriesLe10, ''],
    ['thinCountriesLe15', 'Thin countries (<= 15 dishes)', v15Metrics.thinCountriesLe15, thresholds.thinCountriesLe15, ''],
    ['thinCountriesLe20', 'Thin countries (<= 20 dishes)', v15Metrics.thinCountriesLe20, thresholds.thinCountriesLe20, ''],
  ];

  const prevM = prevReport?.v15Metrics || null;
  for (const [key, label, val, lim, unit] of rows) {
    const breached = val > lim;
    if (breached) thresholdBreaches.push(`${key}=${val}${unit} > limit ${lim}${unit}`);
    const icon = val === 0 ? '✅' : (breached ? '❌' : '📊');
    const delta = prevM ? fmtDelta(val, prevM[key], unit, true) : '';
    const valStr = `${val}${unit}`.padStart(8);
    const limStr = `(<= ${lim}${unit})`.padEnd(13);
    console.log(`   ${icon} ${label.padEnd(40)} ${valStr}  ${limStr}${delta}`);
  }
  console.log(`      Shifted fmt breakdown: ${JSON.stringify(shiftedBreakdown)}`);
  console.log(`      Dup blurb dishes=${duplicateBlurbDishes} | Rotated-clone countries=${rotatedStapleCountries}`);
  if (garbledVocabList.length) {
    console.log(`      Garbled vocab sample : ${garbledVocabList.slice(0, 8).join(', ')}`);
  }
  if (meatMarkedVegSamples.length) {
    console.log(`      Meat-marked-veg sample: ${meatMarkedVegSamples.slice(0, 6).map((x) => `#${x.id} ${x.name}`).join(' | ')}`);
  }

  if (JSON_OUT) {
    await fs.writeFile(JSON_OUT, JSON.stringify(report, null, 2));
    console.log(`\nSaved JSON scoreboard to ${JSON_OUT}`);
  }

  console.log('\n========================================================================');
  const failCount = hardFailures.length + (STRICT_MODE ? thresholdBreaches.length : 0);
  if (failCount === 0) {
    console.log(`  ✅ V15 QUALITY GATE PASSED! (hardFailures=0, thresholdBreaches=${thresholdBreaches.length}, warnings=${warnings.length})`);
    for (const b of thresholdBreaches) console.log(`   ⚠️  [threshold] ${b}`);
    for (const w of warnings) console.log(`   ⚠️  ${w}`);
    console.log('========================================================================');
    process.exit(0);
  } else {
    console.log(`  ❌ V15 QUALITY GATE FAILED (hardFailures=${hardFailures.length}, thresholdBreaches=${thresholdBreaches.length})`);
    for (const f of hardFailures) console.log(`   ❌ [hard] ${f}`);
    for (const b of thresholdBreaches) console.log(`   ❌ [threshold] ${b}`);
    for (const w of warnings) console.log(`   ⚠️  ${w}`);
    console.log('========================================================================');
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
