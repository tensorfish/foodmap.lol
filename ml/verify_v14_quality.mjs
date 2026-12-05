#!/usr/bin/env node
/**
 * Standalone V14 Quality Verification Suite for foodmap.lol
 *
 * Verifies:
 *   1. `node ml/verify_model.mjs` (binary contract, size budgets, 213 countries >= 6 dishes, 60fps latency)
 *   2. `node ml/benchmark_all_planes.mjs` (48/48 anchors, Globe/Flavor/Method metrics vs V13 baseline)
 *   3. Global catalog hygiene across all dishes & all 213 countries:
 *      - country.dishCount === kitchen.dishCount === actual count >= 6
 *      - ASSET_VER sync across flavorEngine.js, app.js, index.html
 *      - Zero raw Cyrillic, zero em-dashes/en-dashes, zero trailing Roman numerals
 *      - Tropical countries have harvest_seasonal (ctx dim 8) == 0
 *      - Exact/accent-folded/space-collapsed/sorted-token/transliteration within-country duplicates
 *      - Personal possessives ('s / " S ") outside culinary allowlist
 *   4. 25-Country Page-1 Human-Readability Audit (exact Top 12 printed for 25 target countries)
 *   5. ALL 213 Countries Page-1 (Top 15) Automated Audit:
 *      - Duplicate stems / near-duplicates on Page 1
 *      - Remaining homograph hijacks
 *      - Diet / clickbait / junk words & 1-word junk titles
 *      - Blurb hygiene (raw '&' format labels, tautologies, dangling endings, raw Spanish prepositions)
 *   6. Cross-Country Translation Spot Checks (6 anchors x 10 diverse countries each)
 *
 * Usage:
 *   node ml/verify_v14_quality.mjs [--skip-suites] [--json out.json]
 */

import fs from 'node:fs/promises';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const MODEL_DIR = path.join(ROOT_DIR, 'app/public/model');
const ENGINE_PATH = path.join(MODEL_DIR, 'flavorEngine.js');

const SKIP_SUITES = process.argv.includes('--skip-suites');
const jsonIdx = process.argv.indexOf('--json');
const JSON_OUT = jsonIdx >= 0 ? process.argv[jsonIdx + 1] : null;

const V13_BASELINE = {
  globe: {
    exactCategoryPct: 88.19,
    coursePct: 86.59,
    polarityPct: 99.64,
  },
  flavor: {
    polarityPct: 100.0,
  },
  method: {
    exactLanePct: 100.0,
  },
};

const AUDIT_25_COUNTRIES = [
  'br', 'ua', 'de', 'us', 'mx',
  'ar', 'it', 'fr', 'es', 'gb',
  'pl', 'ru', 'fi', 'tr', 'eg',
  'lb', 'ma', 'ng', 'et', 'in',
  'cn', 'jp', 'kr', 'th', 'vn',
];

const SPOT_CHECK_ANCHORS = [
  'Samosa',
  'Bean and Cheese Burrito',
  'Feijoada',
  'Tonkotsu Ramen',
  'Polish Pierogi Ruskie',
  'Tacos al Pastor',
];

const SPOT_TARGET_POOL = ['br', 'ua', 'de', 'us', 'mx', 'it', 'eg', 'ng', 'jp', 'in', 'fr', 'th', 'tr'];

// Transliteration & spelling normalizer for duplicate detection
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
  [/\bbanh\s+mi\b/g, 'banh mi'],
  [/\bbun\s+bo\s+hue\b/g, 'bun bo hue'],
  [/\bcheese\s+steak\b/g, 'cheesesteak'],
  [/\bosso\s+buco\b|\bossobuco\b/g, 'ossobuco'],
  [/\bchow\s+mein\b/g, 'chowmein'],
  [/\balfajor(?:es)?\b/g, 'alfajores'],
  [/\bempanada(?:s)?\b/g, 'empanada'],
  [/\bcoxinha(?:s)?\b/g, 'coxinha'],
  [/\bbrigadeiro(?:s)?\b/g, 'brigadeiro'],
  [/\barancin[io]\b/g, 'arancini'],
  [/\bcannol[io]\b/g, 'cannoli'],
  [/\bsamosa(?:s)?\b/g, 'samosa'],
  [/\bpakora(?:s)?\b/g, 'pakora'],
  [/\btamale(?:s)?\b/g, 'tamale'],
  [/\bchilaquil(?:es)?\b/g, 'chilaquiles'],
  [/\ben[ch]+ilada(?:s)?\b/g, 'enchilada'],
  [/\bquesadilla(?:s)?\b/g, 'quesadilla'],
  [/\bcroqueta(?:s)?\b/g, 'croqueta'],
  [/\bchurro(?:s)?\b/g, 'churro'],
  [/\bpelmen[iy]\b/g, 'pelmeni'],
  [/\bpirozhk[iy]\b/g, 'pirozhki'],
  [/\bkolach(?:e|es|i)?\b/g, 'kolache'],
  [/\bsate\b|\bsatay\b/g, 'satay'],
  [/\bkarjalanpiirak(?:ka|at)\b/g, 'karjalanpiirakka'],
  [/\baebleskiver(?:s)?\b/g, 'aebleskiver'],
  [/\bmoqueca(?:s)?\b/g, 'moqueca'],
  [/\bpao\s+de\s+queijo\b/g, 'paodequeijo'],
  [/\bfeijoada(?:s)?\b/g, 'feijoada'],
  [/\bchoripan(?:es)?\b/g, 'choripan'],
  [/\bmatambre(?:s)?\b/g, 'matambre'],
  [/\bmilanesa(?:s)?\b/g, 'milanesa'],
  [/\blahmacun(?:s)?\b/g, 'lahmacun'],
  [/\bmenemen\b/g, 'menemen'],
  [/\bpanettone\b/g, 'panettone'],
  [/\begusi\b/g, 'egusi'],
  [/\bjollof\b/g, 'jollof'],
  [/\bsuya\b/g, 'suya'],
  [/\binjera\b/g, 'injera'],
  [/\bdoro\s+w[aeo]t\b/g, 'dorowat'],
];

const FILLER_MODIFIERS = new Set([
  'the', 'a', 'an', 'of', 'with', 'and', 'in', 'on', 'de', 'da', 'do', 'di', 'del', 'du', 'la', 'le', 'el', 'al', 'alla', 'con', 'a', 'y', 'e', 'et',
  'traditional', 'classic', 'authentic', 'homemade', 'original', 'real', 'true', 'old', 'fashioned', 'style', 'recipe', 'dish',
  'easy', 'quick', 'simple', 'best', 'perfect', 'ultimate', 'favorite', 'favourite', 'delicious', 'amazing', 'great', 'super', 'famous', 'popular',
  'assorted', 'mini', 'little', 'big', 'giant', 'jumbo', 'special', 'extra', 'fresh', 'hot', 'warm', 'cold', 'sweet', 'spicy', 'crispy', 'creamy',
  'brazilian', 'brasileira', 'brasileiro', 'ukrainian', 'german', 'american', 'mexican', 'argentine', 'argentinian', 'italian', 'french', 'spanish',
  'british', 'english', 'polish', 'russian', 'finnish', 'turkish', 'egyptian', 'lebanese', 'moroccan', 'nigerian', 'ethiopian', 'indian',
  'chinese', 'japanese', 'korean', 'thai', 'vietnamese', 'greek', 'persian', 'iranian', 'indonesian', 'malaysian', 'filipino', 'peruvian',
  'colombian', 'cuban', 'jamaican', 'hungarian', 'austrian', 'swedish', 'norwegian', 'danish', 'dutch', 'portuguese', 'irish', 'scottish',
  'canadian', 'australian', 'african', 'west', 'east', 'north', 'south', 'northern', 'southern', 'eastern', 'western', 'central',
  'i', 'ii', 'iii', 'iv', 'v', 'vi', 'vii', 'viii', 'ix', 'x', 'xi', 'xii',
]);

// Iconic single-dish signature stems that should NEVER appear twice on the same country's Page 1
const ICONIC_SIGNATURES = [
  'feijoada', 'paodequeijo', 'coxinha', 'brigadeiro', 'moqueca', 'acaraje', 'vatapa', 'farofa', 'bobodecamarao', 'picanha', 'pudim',
  'borscht', 'varenyky', 'holubtsi', 'deruny', 'syrnyky', 'banosh', 'pampushky', 'okroshka', 'solyanka', 'holodets', 'kholodets', 'kotleta',
  'schnitzel', 'sauerbraten', 'currywurst', 'bratwurst', 'spatzle', 'kartoffelsalat', 'rouladen', 'schweinshaxe', 'kasespatzle', 'stollen', 'apfelstrudel', 'flammkuchen', 'labskaus', 'maultaschen',
  'molokhia', 'ful medames', 'koshari', 'taameya', 'hawawshi', 'mahshi', 'fattah', 'feteer', 'basbousa', 'konafa', 'kunafa', 'om ali', 'umm ali',
  'moin moin', 'jollof', 'egusi', 'suya', 'akara', 'puff puff', 'efo riro', 'ogbono', 'pepper soup', 'edikang ikong', 'afang', 'amala', 'ewedu', 'kilishi', 'ofada',
  'tacos al pastor', 'chilaquiles', 'pozole', 'mole poblano', 'cochinita pibil', 'chile relleno', 'chiles en nogada', 'tamale', 'elote', 'esquites', 'birria', 'carnitas', 'barbacoa', 'sopes', 'huaraches', 'tlayuda', 'aguachile',
  'choripan', 'matambre', 'alfajores', 'milanesa', 'locro', 'provoleta', 'humita', 'carbonada', 'asado', 'chimichurri', 'dulce de leche', 'medialunas', 'fugazzeta',
  'carbonara', 'cacio e pepe', 'amatriciana', 'lasagna', 'tiramisu', 'arancini', 'cannoli', 'panettone', 'ossobuco', 'saltimbocca', 'ribollita', 'pappa al pomodoro', 'vitello tonnato', 'bolognese', 'parmigiana', 'focaccia', 'panna cotta',
  'bouillabaisse', 'cassoulet', 'ratatouille', 'boeuf bourguignon', 'coq au vin', 'quiche lorraine', 'tartiflette', 'blanquette', 'choucroute', 'creme brulee', 'tarte tatin', 'croque monsieur', 'pot au feu', 'gratin dauphinois', 'galette',
  'paella', 'gazpacho', 'salmorejo', 'fabada', 'pulpo a la gallega', 'patatas bravas', 'tortilla espanola', 'pisto', 'fideua', 'callos', 'cochinillo', 'migas', 'churro', 'crema catalana',
  'pierogi', 'bigos', 'zurek', 'barszcz', 'golabki', 'kotlet schabowy', 'placki ziemniaczane', 'sernik', 'paczki', 'makowiec', 'zapiekanka', 'kopytka',
  'pelmeni', 'blini', 'stroganoff', 'shchi', 'ukha', 'rassolnik', 'coulibiac', 'pirozhki', 'syrniki', 'medovik', 'olivier', 'shashlik',
  'karjalanpiirakka', 'lohikeitto', 'kalakukko', 'hernekeitto', 'korvapuusti', 'poronkaristys', 'mustikkapiirakka', 'vispipuuro', 'silakkalaatikko', 'kaalikaaryleet',
  'lahmacun', 'menemen', 'iskender', 'manti', 'imam bayildi', 'hunkar begendi', 'karniyarik', 'cig kofte', 'mercimek', 'baklava', 'kunefe', 'lokma', 'gozleme', 'pide', 'simit', 'ali nazik',
  'kibbeh', 'tabbouleh', 'fattoush', 'hummus', 'falafel', 'shawarma', 'manakish', 'mujaddara', 'shish taouk', 'kafta', 'baba ganoush', 'labneh', 'knafeh', 'sfiha', 'warak enab',
  'tagine', 'couscous', 'harira', 'pastilla', 'bastilla', 'rfissa', 'tanjia', 'zaalouk', 'msemen', 'baghrir', 'chebakia', 'briouat', 'mechoui', 'maakouda',
  'dorowat', 'kitfo', 'shiro', 'tibs', 'misir wot', 'gomen', 'injera', 'beyaynetu', 'dulet', 'fitfit', 'chechebsa', 'kolo',
  'biryani', 'butter chicken', 'palak paneer', 'chana masala', 'dal makhani', 'rogan josh', 'vindaloo', 'samosa', 'masala dosa', 'idli', 'vada pav', 'pav bhaji', 'chole bhature', 'gulab jamun', 'jalebi', 'malai kofta', 'tandoori chicken', 'pani puri', 'aloo gobi', 'kheer',
  'peking duck', 'mapo tofu', 'kung pao', 'xiao long bao', 'dan dan', 'char siu', 'hot pot', 'zhajiangmian', 'jianbing', 'chowmein', 'wonton', 'dongpo', 'youtiao', 'mooncake', 'congee',
  'ramen', 'tonkatsu', 'okonomiyaki', 'takoyaki', 'gyoza', 'katsudon', 'oyakodon', 'gyudon', 'tempura', 'sukiyaki', 'shabu shabu', 'yakitori', 'unagi', 'onigiri', 'nikujaga', 'miso soup', 'karaage', 'chawanmushi', 'mochi', 'dorayaki',
  'bibimbap', 'bulgogi', 'tteokbokki', 'japchae', 'samgyetang', 'kimchi jjigae', 'doenjang jjigae', 'sundubu jjigae', 'galbi', 'kalbi', 'samgyeopsal', 'pajeon', 'bingsu', 'hotteok', 'kimbap', 'gimbap', 'jjajangmyeon', 'jjamppong', 'bossam', 'jokbal',
  'pad thai', 'tom yum', 'tom kha', 'som tum', 'massaman', 'panang', 'khao soi', 'pad see ew', 'pad kra pao', 'larb', 'mango sticky rice', 'satay', 'boat noodles', 'khao pad',
  'pho', 'banh mi', 'bun bo hue', 'banh xeo', 'goi cuon', 'bun cha', 'com tam', 'cao lau', 'bo kho', 'cha gio', 'banh cuon', 'hu tieu', 'mi quang', 'ca kho to', 'che ba mau',
  'rendang', 'nasi goreng', 'laksa', 'roti canai', 'char kway teow', 'hainanese chicken', 'nasi lemak', 'gado gado', 'soto ayam', 'bakso',
  'ceviche', 'lomo saltado', 'aji de gallina', 'causa', 'anticuchos', 'papa a la huancaina',
  'fish and chips', 'shepherd pie', 'cottage pie', 'beef wellington', 'toad in the hole', 'bangers and mash', 'cornish pasty', 'full english', 'sticky toffee', 'eton mess', 'yorkshire pudding', 'scotch egg', 'victoria sponge', 'tikka masala',
  'gumbo', 'jambalaya', 'clam chowder', 'cheesesteak', 'buffalo wings', 'mac and cheese', 'pulled pork', 'brisket', 'biscuits and gravy', 'shrimp and grits', 'crab cake', 'lobster roll', 'po boy', 'reuben', 'cobb salad', 'key lime pie', 'pecan pie', 'apple pie', 'pumpkin pie', 'brownie', 'cornbread',
];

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
  for (const [rx, rep] of SPELL_REPLACEMENTS) {
    s = s.replace(rx, rep);
  }
  return s.replace(/\s+/g, ' ').trim();
}

function canonTokens(name) {
  const s = normalizeCanon(name);
  const raw = s.split(' ').filter(Boolean);
  const filt = raw.filter((t) => !FILLER_MODIFIERS.has(t));
  return filt.length ? filt : raw;
}

function canonKeys(name) {
  const norm = normalizeCanon(name);
  const toks = canonTokens(name);
  const collapsed = toks.join('');
  const sorted = [...new Set(toks)].sort().join(' ');
  const exactCollapsed = norm.replace(/\s+/g, '');
  return { norm, toks, collapsed, sorted, exactCollapsed };
}

function matchedSignatures(name) {
  const norm = normalizeCanon(name);
  const padded = ` ${norm} `;
  const hits = [];
  for (const sig of ICONIC_SIGNATURES) {
    if (padded.includes(` ${sig} `)) hits.push(sig);
  }
  return hits;
}

// Homograph hijack rules: [countryIds (or '*' for any), regex, label]
const HOMOGRAPH_RULES = [
  [['br'], /\bbrazil\s+nuts?\b/i, 'Brazil Nut in BR', /\b(cupuacu|cupuaçu|tucupi|acai|açaí|farofa|brigadeiro|beijinho)\b/i],
  [['br'], /\bpara\s+(?:ni[nñ]os|adelgazar|diab[eé]ticos|principiantes|la\s+cena|el\s+desayuno|navidad|fiestas|llevar|bajar)\b/i, 'Spanish "para" hijack in BR'],
  [['eg'], /\begypt\s+ridge\b/i, 'Egypt Ridge in EG'],
  [['ca'], /\byukon\s+gold\b/i, 'Yukon Gold in CA'],
  [['us'], /\bchile\s+colorado\b/i, 'Chile Colorado in US'],
  [['it'], /\bcaesar\s+salad\b/i, 'Caesar Salad in IT'],
  [['fr'], /\bburgundy\s+burgers?\b/i, 'Burgundy Burger in FR'],
  [['au'], /\boutback\b/i, 'Outback Steakhouse hijack in AU'],
  [['ca'], /\bvictoria\s+sponge\b/i, 'Victoria Sponge in CA'],
  [['re'], /\bfamily\s+reunion\b|\breunion\s+(?:baked|meatball|salad|dip|punch|cake)\b/i, 'Family Reunion hijack in RE'],
  [['gf'], /\bcayenne\b/i, 'Cayenne pepper hijack in GF'],
  [['de'], /\bhamburg\s+(?:macaroni|casserole|skillet|soup|gravy|patty|stew|helper)\b/i, 'Hamburg ground-beef hijack in DE'],
  [['ua'], /\b(?:eggplant|peach|berry|strawberry|tomato|chicken|salmon|mushroom|portobello|french)\s+napoleon\b|\bnapoleon\s+(?:of|salad|stack)\b/i, 'Non-Ukrainian Napoleon hijack in UA'],
  [['ir'], /\bnougat\b/i, 'Western nougat hijack in IR'],
  [['gn'], /\btoro\b/i, 'Toro hijack in GN'],
  [['cm'], /\bsoya\s+(?:chicken|wings|sauce|methi|chunks|curry|noodles|beans|milk|paneer|tofu)\b/i, 'Soya hijack in CM'],
  [['gh'], /\btilapia\b/i, 'Generic tilapia hijack in GH', /\bbanku\b/i],
  [['my'], /\bbaba\s+(?:ganoush|ghanoush|au\s+rhum)\b/i, 'Baba hijack in MY'],
  [['my'], /\bsabah\s+kahvalt/i, 'Turkish Sabah hijack in MY'],
  [['cn'], /\b(?:sabzi|lubia|adas|baghali|zereshk|albaloo|shirin)\s+polo\b/i, 'Persian Polo hijack in CN'],
  [['ph'], /\bmoro\s+de\s+gandules\b/i, 'Dominican Moro hijack in PH'],
  [['tt'], /\broti\s+canai\b/i, 'Malaysian Roti Canai hijack in TT'],
  [['lc'], /\bno[- ]?bakes?\b|\begg\s+bakes?\b/i, 'No-Bake hijack in LC'],
  [['fm'], /\bbreadfruit\s+palya\b/i, 'Indian Breadfruit Palya hijack in FM'],
  [['us'], /\b(?:chicken|beef|pork)\s+lo\s+mein\b/i, 'Lo Mein check (informational)'],
];

// Diet / clickbait / junk words
const JUNK_TITLE_PATTERNS = [
  ['Saludables', /\bsaludables?\b/i],
  ['Integrales', /\bintegrales?\b/i],
  ['Para Adelgazar', /\bpara\s+adelgazar\b/i],
  ['Sin Gluten', /\bsin\s+gluten\b/i],
  ['Veganas/Vegano', /\bvegan[ao]s?\b/i],
  ['Tam Olculu', /\btam\s+[oö]l[cç][uü]l[uü]\b/i],
  ['Lezzeti Olay', /\blezzeti\s+olay\b/i],
  ['Pratik', /\bpratik\b/i],
  ['Paling Sedap/Sedap', /\b(?:paling\s+)?sedap\b/i],
  ['Teeny-Weeny', /\bteeny[- ]weeny\b/i],
  ['Emergency', /\bemergency\b/i],
  ['Lumpy', /\blumpy\b/i],
  ['Basic', /^basic\s+/i],
  ['Naked Cake', /\bnaked\s+cake\b/i],
  ['Senza Lievitazione', /\bsenza\s+lievitazione\b/i],
  ['Reduced Fat', /\breduced[- ]?fat\b|\blow[- ]?fat\b|\bfat[- ]?free\b|\bnon[- ]?fat\b/i],
  ['Skinny', /\bskinny\b/i],
  ['Keto', /\bketo(?:genic)?\b/i],
  ['No-Bake', /\bno[- ]?bake\b/i],
  ['Low-Carb', /\blow[- ]?carb\b|\bsugar[- ]?free\b|\bgluten[- ]?free\b/i],
  ['Diet/Weight Watchers', /\bweight[- ]watchers?\b|\bww\s+points?\b|\bguilt[- ]free\b/i],
  ['Appliance/Copycat', /\b(instant[- ]pot|crock[- ]?pot|slow[- ]cooker|air[- ]fryer|thermomix|microwave|copycat|fakeaway|dump[- ]and[- ]|marry me)\b/i],
  ['Blog/Contest Junk', /\b(giveaway|cookoff|contest|winner|#rsc|paso a paso|excelente receta|muy facil|facil y rapido|anak-anak pasti suka)\b/i],
  ['Trailing Roman Numeral', /\s+(?:I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)$/],
];

const ONE_WORD_JUNK = new Set([
  'cone', 'cones', 'dip', 'dips', 'mix', 'base', 'sauce', 'salsa', 'dough', 'crust', 'batter',
  'paste', 'rub', 'glaze', 'icing', 'frosting', 'syrup', 'dressing', 'marinade', 'topping',
  'gravy', 'broth', 'stock', 'wrapper', 'wrappers', 'filling', 'oil', 'butter', 'salt', 'sugar',
  'flour', 'bread', 'cake', 'pie', 'soup', 'stew', 'salad', 'rice', 'noodles', 'pasta', 'chicken',
  'beef', 'pork', 'fish', 'shrimp', 'lamb', 'eggs', 'egg', 'toast', 'roll', 'rolls', 'bun', 'buns',
]);

const CULINARY_POSSESSIVE_ALLOW = new Set([
  "shepherd's", "shepherds'", "devil's", "angel's", "po'", "hoppin'", "general tso's", "tso's",
  "ploughman's", "fisherman's", "hunter's", "baker's", "butcher's", "farmer's", "miller's",
  "poor man's", "man's", "lady's", "ladies'", "widow's", "queen's", "king's", "emperor's",
  "empress'", "sultan's", "pasha's", "imam's", "monk's", "nun's", "priest's", "saint's",
  "st.", "bride's", "groom's", "maiden's", "lion's", "tiger's", "dragon's", "bird's", "bull's",
  "cow's", "ox's", "pig's", "lamb's", "goat's", "cat's", "dog's", "bear's", "wolf's", "fox's",
  "ant's", "ants'", "bee's", "beggar's", "smuggler's", "sailor's", "cowboy's", "rancher's",
  "lumberjack's", "miner's", "woodcutter's", "za'atar", "man'oushe", "o'brien", "haggis",
  "o'connor", "d'or", "d'anjou", "l'orange", "d'alembert", "bucatini", "alla", "all'arrabbiata",
  "all'amatriciana", "all'aglio", "all'ortolana", "all'isolana", "all'acqua", "all'uovo",
  "dell'orto", "s'mores", "s'more", "reuben's", "romanoff", "stroganoff", "wellington",
  "beef", "hen's", "rooster's", "crow's", "monkey's", "elephant's", "horse's", "camel's",
  "peasant's", "merchant's", "prince's", "princess'", "duke's", "duchess'", "earl's",
  "governor's", "captain's", "admiral's", "colonel's", "sergeant's", "doctor's", "chef's",
  "cook's", "tavern's", "innkeeper's", "gypsy's", "nomad's", "sheik's", "sheikh's", "vizier's",
  "tsar's", "czar's", "kaiser's", "khan's", "shogun's", "samurai's", "viking's", "bey's",
]);

function checkPersonalPossessive(name) {
  // Check space-separated "Foo S Bar" (Food.com apostrophe-stripped possessives)
  if (/\b[A-Z][a-z]{2,}\s+S\s+[A-Z]/.test(name)) {
    return 'Space-separated possessive ("... S ...")';
  }
  const m = name.match(/\b([A-Za-z][A-Za-z-]*'s)\b/gi);
  if (m) {
    for (const tok of m) {
      const low = tok.toLowerCase();
      if (CULINARY_POSSESSIVE_ALLOW.has(low)) continue;
      // Check two-word phrases like "General Tso's" or "Poor Man's"
      if (/\b(general tso's|poor man's|lion's head|beggar's chicken|imam's|sultan's|shepherd's|devil's|angel's|bird's nest|tiger's milk|monkey's|ploughman's|fisherman's|hunter's|queen's|king's|pasha's|monk's|nun's|sailor's|beggar's|tsar's|s'mores)\b/i.test(name)) {
        continue;
      }
      // Exclude French/Italian elisions like d'or, l'orange, all'amatriciana, dell'
      if (/^(l'|d'|all'|dell'|nell'|sull'|dall'|c'|n'|qu'|m'|t'|s')/i.test(low)) continue;
      return `Possessive "${tok}"`;
    }
  }
  return null;
}

function checkBlurbIssues(blurb) {
  const issues = [];
  if (!blurb || !blurb.trim()) {
    issues.push('empty blurb');
    return issues;
  }
  if (/[—–]/.test(blurb)) issues.push('em/en-dash');
  if (/[\u0400-\u04FF]/.test(blurb)) issues.push('raw Cyrillic');
  if (/\b(flatbread & pizza|slow braise & roast|wok & glazed|pastry & sweet|soup & broth|taco & wrap|crisp & fried|salad & fresh|charred & grilled|baked & gratin|noodles & pasta|dumpling & filled|dip & small plate|egg & skillet)\b/i.test(blurb)) {
    issues.push('raw UI "&" format label');
  }
  if (/\b(simmered curry simmered|char-grilled.*char-grilled|crisp-fried.*crisp-fried|oven-baked.*oven-baked|wok-tossed.*wok-tossed)\b/i.test(blurb)) {
    issues.push('tautological verb');
  }
  if (/\b(and|with|in|of|or|the|a|an|for|to|from)\.\s*$/i.test(blurb.trim())) {
    issues.push('dangling word ending');
  }
  if (/(?<!dulce\s)\bde\s+(sal|ajo|agua|pimienta|aceite|huevo|vainilla|mantequilla|leche|cebolla|harina|laurel|perejil|tomate|pollo|canela|zanahoria|cilantro|arroz|comino)\b/i.test(blurb)) {
    issues.push('raw Spanish prep ingredient');
  }
  return issues;
}

function parseDishesBinContext(buf) {
  const hdr = new Uint32Array(buf.buffer, buf.byteOffset, 6);
  const [, nDishes, dSoul, nFlavor, , flags] = hdr;
  const align4 = (off) => (off + 3) & ~3;
  let off = 24;
  off = align4(off + nDishes * dSoul); // zSoul int8
  off += nDishes * 4; // zSoul scales f32
  off = align4(off + nDishes * nFlavor); // flavors u8
  off = align4(off + nDishes); // archetype u8
  off = align4(off + nDishes); // regSpec u8
  let ctx = null;
  if ((flags & 2) !== 0) {
    ctx = new Uint8Array(buf.buffer, buf.byteOffset + off, nDishes * 20);
  }
  return { nDishes, flags, ctx };
}

async function checkAssetVersions() {
  const fe = await fs.readFile(path.join(ROOT_DIR, 'app/public/model/flavorEngine.js'), 'utf8');
  const app = await fs.readFile(path.join(ROOT_DIR, 'app/public/app.js'), 'utf8');
  const html = await fs.readFile(path.join(ROOT_DIR, 'app/public/index.html'), 'utf8');

  const feVer = fe.match(/const\s+ASSET_VER\s*=\s*['"]([^'"]+)['"]/)?.[1] || null;
  const appVer = app.match(/flavorEngine\.js\?v=([^'"]+)/)?.[1] || null;
  const htmlAppVer = html.match(/\/app\.js\?v=([^'"]+)/)?.[1] || null;
  const htmlCssVer = html.match(/\/styles\.css\?v=([^'"]+)/)?.[1] || null;

  const synced = Boolean(feVer && feVer === appVer && feVer === htmlAppVer && feVer === htmlCssVer);
  return { feVer, appVer, htmlAppVer, htmlCssVer, synced };
}

function runSubScript(scriptRel, extraArgs = []) {
  const full = path.join(ROOT_DIR, scriptRel);
  try {
    const out = execFileSync(process.execPath, [full, ...extraArgs], {
      cwd: ROOT_DIR,
      encoding: 'utf8',
      maxBuffer: 16 * 1024 * 1024,
    });
    return { ok: true, out };
  } catch (err) {
    return {
      ok: false,
      out: (err.stdout || '') + '\n' + (err.stderr || ''),
      status: err.status,
    };
  }
}

function fmtDelta(curr, base) {
  const d = curr - base;
  const sign = d >= 0 ? '+' : '';
  return `${curr.toFixed(2)}% (vs V13 ${base.toFixed(2)}%, ${sign}${d.toFixed(2)}pp)`;
}

async function main() {
  console.log('========================================================================');
  console.log('  FOODMAP.LOL V14 — STANDALONE QUALITY VERIFICATION SUITE');
  console.log('========================================================================\n');

  const failures = [];
  const warnings = [];
  const report = {
    verifyModel: null,
    benchmark: null,
    assetVersions: null,
    globalHygiene: null,
    page1AllCountries: null,
    top12By25Countries: {},
    spotChecks: [],
    failures,
    warnings,
  };

  // -------------------------------------------------------------------------
  // 1. Run ml/verify_model.mjs & ml/benchmark_all_planes.mjs
  // -------------------------------------------------------------------------
  if (!SKIP_SUITES) {
    console.log('1. RUNNING ml/verify_model.mjs ...');
    const vm = runSubScript('ml/verify_model.mjs');
    report.verifyModel = { ok: vm.ok };
    if (vm.ok) {
      const lines = vm.out.trim().split('\n');
      const totalLine = lines.find((l) => l.includes('TOTAL')) || '';
      const loadLine = lines.find((l) => l.includes('Loaded in')) || '';
      const latLine = lines.find((l) => l.includes('Globe:') && l.includes('Flavor:')) || '';
      console.log(`   ✅ PASS`);
      if (totalLine) console.log(`  ${totalLine}`);
      if (loadLine) console.log(`  ${loadLine}`);
      if (latLine) console.log(`  ${latLine}`);
    } else {
      console.log('   ❌ FAIL:');
      console.log(vm.out);
      failures.push('verify_model.mjs failed');
    }
    console.log('');

    console.log('2. RUNNING ml/benchmark_all_planes.mjs ...');
    const tmpBench = '/tmp/v14_benchmark_report.json';
    const bm = runSubScript('ml/benchmark_all_planes.mjs', ['--json', tmpBench]);
    if (bm.ok) {
      const parsed = JSON.parse(await fs.readFile(tmpBench, 'utf8'));
      const s = parsed.summary;
      report.benchmark = s;
      console.log(`   Anchors loaded: ${s.anchorsLoaded}/48${s.anchorsMissing.length ? ` (MISSING: ${s.anchorsMissing.join(', ')})` : ' ✅'}`);
      if (s.anchorsLoaded < 48) failures.push(`benchmark missing anchors: ${s.anchorsMissing.join(', ')}`);

      console.log(`   Globe  exactCategoryPct : ${fmtDelta(s.globe.exactCategoryPct, V13_BASELINE.globe.exactCategoryPct)}`);
      console.log(`   Globe  coursePct        : ${fmtDelta(s.globe.coursePct, V13_BASELINE.globe.coursePct)}`);
      console.log(`   Globe  polarityPct      : ${fmtDelta(s.globe.polarityPct, V13_BASELINE.globe.polarityPct)}`);
      console.log(`   Globe  meatRetentionPct : ${s.globe.meatRetentionPct}% | vegRetentionPct: ${s.globe.vegRetentionPct}% | condimentLeakPct: ${s.globe.condimentLeakPct}% | ${s.globe.msPerPair} ms/pair`);
      console.log(`   Flavor polarityPct      : ${fmtDelta(s.flavor.polarityPct, V13_BASELINE.flavor.polarityPct)} | posDelta: ${s.flavor.posDeltaHitPct}% | axisDom: ${s.flavor.axisDominantPct}% | ${s.flavor.msPerPull} ms/pull`);
      console.log(`   Method exactLanePct     : ${fmtDelta(s.method.exactLanePct, V13_BASELINE.method.exactLanePct)} | polarity: ${s.method.polarityPct}% | timeTol: ${s.method.timeWithinTolPct}% | ${s.method.msPerProbe} ms/probe`);

      if (s.globe.exactCategoryPct < V13_BASELINE.globe.exactCategoryPct - 1.5) {
        failures.push(`Globe exactCategoryPct regressed: ${s.globe.exactCategoryPct}% < ${V13_BASELINE.globe.exactCategoryPct - 1.5}%`);
      }
      if (s.globe.coursePct < V13_BASELINE.globe.coursePct - 1.5) {
        failures.push(`Globe coursePct regressed: ${s.globe.coursePct}% < ${V13_BASELINE.globe.coursePct - 1.5}%`);
      }
      if (s.globe.polarityPct < 99.0) {
        failures.push(`Globe polarityPct below 99.0%: ${s.globe.polarityPct}%`);
      }
      if (s.flavor.polarityPct < 99.5) {
        failures.push(`Flavor polarityPct below 99.5%: ${s.flavor.polarityPct}%`);
      }
      if (s.method.exactLanePct < 99.5) {
        failures.push(`Method exactLanePct below 99.5%: ${s.method.exactLanePct}%`);
      }
    } else {
      console.log('   ❌ FAIL:');
      console.log(bm.out);
      failures.push('benchmark_all_planes.mjs failed');
    }
    console.log('');
  }

  // -------------------------------------------------------------------------
  // 3. Load engine + raw atlas.json + dishes.bin for deep global audits
  // -------------------------------------------------------------------------
  const { loadFlavorEngine } = await import(ENGINE_PATH);
  const engine = await loadFlavorEngine(MODEL_DIR);
  const stats = engine.getStats();
  const atlas = JSON.parse(await fs.readFile(path.join(MODEL_DIR, 'atlas.json'), 'utf8'));
  const dBinBuf = await fs.readFile(path.join(MODEL_DIR, 'dishes.bin'));
  const dBinCtx = parseDishesBinContext(dBinBuf);

  const assetVers = await checkAssetVersions();
  report.assetVersions = assetVers;
  console.log('3. GLOBAL CATALOG & CONTRACT HYGIENE AUDIT:');
  console.log(`   Catalog: ${stats.dishCount.toLocaleString()} dishes | ${stats.countryCount} countries | ${stats.kitchenCount} kitchens`);
  console.log(`   ASSET_VER: flavorEngine=${assetVers.feVer} app.js=${assetVers.appVer} index.html(app=${assetVers.htmlAppVer}, css=${assetVers.htmlCssVer}) ${assetVers.synced ? '✅' : '⚠️ OUT OF SYNC'}`);
  if (!assetVers.synced) {
    warnings.push(`ASSET_VER mismatch: ${JSON.stringify(assetVers)}`);
  }

  const countryById = new Map((atlas.countries || []).map((c) => [c.id, c]));
  const kitchenById = new Map((atlas.kitchens || []).map((k) => [k.id, k]));

  const countMismatches = [];
  const sparseCountries = [];
  const emDashDishes = [];
  const cyrillicDishes = [];
  const tropicalSeasonViolations = [];
  const globalDupes = [];
  const globalRomanHits = [];
  const globalPossessiveHits = [];
  const globalBlurbStats = { rawAmp: 0, tautology: 0, dangling: 0, spanishPrep: 0, sweetSavoryBlurb: 0, emDash: 0, empty: 0 };

  // Group all dishes by country in catalog order
  const dishesByCountry = new Map();
  for (let i = 0; i < stats.dishCount; i++) {
    const d = engine.getDish(i);
    if (!dishesByCountry.has(d.countryId)) dishesByCountry.set(d.countryId, []);
    dishesByCountry.get(d.countryId).push(d);

    if (/[—–]/.test(d.name)) emDashDishes.push({ id: d.id, cid: d.countryId, name: d.name, where: 'title' });
    if (/[—–]/.test(d.blurb || '')) {
      emDashDishes.push({ id: d.id, cid: d.countryId, name: d.name, where: 'blurb' });
      globalBlurbStats.emDash++;
    }
    if (/[\u0400-\u04FF]/.test(d.name) || /[\u0400-\u04FF]/.test(d.blurb || '')) {
      cyrillicDishes.push({ id: d.id, cid: d.countryId, name: d.name });
    }
    if (/\s+(?:I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)$/.test(d.name)) {
      globalRomanHits.push({ id: d.id, cid: d.countryId, name: d.name });
    }
    const poss = checkPersonalPossessive(d.name);
    if (poss) {
      globalPossessiveHits.push({ id: d.id, cid: d.countryId, name: d.name, reason: poss });
    }

    const cObj = countryById.get(d.countryId);
    if (cObj?.climate === 'tropical' && dBinCtx.ctx) {
      const harvestVal = dBinCtx.ctx[i * 20 + 8];
      if (harvestVal !== 0) {
        tropicalSeasonViolations.push({ id: d.id, cid: d.countryId, name: d.name, val: harvestVal });
      }
    }

    const bIssues = checkBlurbIssues(d.blurb);
    for (const bi of bIssues) {
      if (bi === 'raw UI "&" format label') globalBlurbStats.rawAmp++;
      else if (bi === 'tautological verb') globalBlurbStats.tautology++;
      else if (bi === 'dangling word ending') globalBlurbStats.dangling++;
      else if (bi === 'raw Spanish prep ingredient') globalBlurbStats.spanishPrep++;
      else if (bi === 'empty blurb') globalBlurbStats.empty++;
    }
    if (d.course === 'Sweet & Bakery' && /\b(spiced stew|braised plate|hearty stew|rich stew|savory stew|noodle soup|brothy soup)\b/i.test(d.blurb || '')) {
      globalBlurbStats.sweetSavoryBlurb++;
    }
  }

  for (const c of atlas.countries || []) {
    const actual = (dishesByCountry.get(c.id) || []).length;
    const k = kitchenById.get(c.id);
    if (actual < 6) sparseCountries.push({ cid: c.id, actual });
    if (c.dishCount !== actual || (k && k.dishCount !== actual)) {
      countMismatches.push({ cid: c.id, countryCount: c.dishCount, kitchenCount: k?.dishCount, actual });
    }
  }

  // Global exact/folded/space-collapsed/sorted-token within-country duplicate check
  for (const [cid, list] of dishesByCountry.entries()) {
    const seenExact = new Map();
    const seenCollapsed = new Map();
    const seenSorted = new Map();
    for (const d of list) {
      const k = canonKeys(d.name);
      const prev = seenExact.get(k.exactCollapsed) || seenCollapsed.get(k.collapsed) || (k.toks.length >= 2 ? seenSorted.get(k.sorted) : null);
      if (prev) {
        globalDupes.push({ cid, a: { id: prev.id, name: prev.name }, b: { id: d.id, name: d.name } });
      } else {
        seenExact.set(k.exactCollapsed, d);
        if (k.collapsed) seenCollapsed.set(k.collapsed, d);
        if (k.toks.length >= 2) seenSorted.set(k.sorted, d);
      }
    }
  }

  report.globalHygiene = {
    dishCount: stats.dishCount,
    countryCount: stats.countryCount,
    sparseCountries: sparseCountries.length,
    countMismatches: countMismatches.length,
    emDashCount: emDashDishes.length,
    cyrillicCount: cyrillicDishes.length,
    tropicalSeasonViolations: tropicalSeasonViolations.length,
    globalWithinCountryDupes: globalDupes.length,
    romanNumeralTitles: globalRomanHits.length,
    personalPossessiveTitles: globalPossessiveHits.length,
    blurbStats: globalBlurbStats,
  };

  console.log(`   Sparse countries (<6)           : ${sparseCountries.length} ${sparseCountries.length === 0 ? '✅' : '❌'}`);
  console.log(`   Country/Kitchen dishCount sync  : ${countMismatches.length} mismatches ${countMismatches.length === 0 ? '✅' : '❌'}`);
  console.log(`   Em-dash/en-dash violations      : ${emDashDishes.length} ${emDashDishes.length === 0 ? '✅' : '❌'}`);
  console.log(`   Raw Cyrillic violations         : ${cyrillicDishes.length} ${cyrillicDishes.length === 0 ? '✅' : '❌'}`);
  console.log(`   Tropical harvest_seasonal != 0  : ${tropicalSeasonViolations.length} ${tropicalSeasonViolations.length === 0 ? '✅' : '❌'}`);
  console.log(`   Trailing Roman numeral titles   : ${globalRomanHits.length} ${globalRomanHits.length === 0 ? '✅' : '⚠️'}`);
  console.log(`   Personal possessive titles      : ${globalPossessiveHits.length} ${globalPossessiveHits.length === 0 ? '✅' : '⚠️'}`);
  console.log(`   Within-country exact/canon dupes: ${globalDupes.length} ${globalDupes.length === 0 ? '✅' : '⚠️'}`);
  console.log(`   Blurb hygiene (all dishes)      : rawAmp=${globalBlurbStats.rawAmp}, tautology=${globalBlurbStats.tautology}, dangling=${globalBlurbStats.dangling}, spanishPrep=${globalBlurbStats.spanishPrep}, sweetSavoryBlurb=${globalBlurbStats.sweetSavoryBlurb}`);

  if (sparseCountries.length) failures.push(`${sparseCountries.length} countries < 6 dishes: ${JSON.stringify(sparseCountries.slice(0, 5))}`);
  if (countMismatches.length) failures.push(`${countMismatches.length} dishCount mismatches: ${JSON.stringify(countMismatches.slice(0, 5))}`);
  if (emDashDishes.length) failures.push(`${emDashDishes.length} em/en-dash violations (e.g. #${emDashDishes[0].id} ${emDashDishes[0].name})`);
  if (cyrillicDishes.length) failures.push(`${cyrillicDishes.length} raw Cyrillic violations`);
  if (tropicalSeasonViolations.length) failures.push(`${tropicalSeasonViolations.length} tropical harvest_seasonal != 0 violations`);
  if (globalDupes.length > 0) {
    console.log('   Sample within-country canon dupes (first 12):');
    for (const dp of globalDupes.slice(0, 12)) {
      console.log(`     [${dp.cid.toUpperCase()}] #${dp.a.id} "${dp.a.name}"  <->  #${dp.b.id} "${dp.b.name}"`);
    }
  }
  console.log('');

  // -------------------------------------------------------------------------
  // 4. ALL 213 Countries Page-1 (Top 15) Automated Audit
  // -------------------------------------------------------------------------
  console.log('4. ALL 213 COUNTRIES PAGE-1 (TOP 15) QUALITY AUDIT:');
  // Distinct culinary pairs that share a root word but are legitimately different iconic dishes
  const DISTINCT_PAIR_ALLOW = [
    ['sate ayam', 'sate lilit'],
    ['gomen wat', 'tikil gomen'],
    ['chipa', 'chipa guazu'],
    ['kubba hamuth', 'kurdish kibbeh'],
    ['fattet makdous', 'makdous'],
  ];
  const isDistinctAllowedPair = (nameA, nameB) => {
    const a = foldAscii(nameA), b = foldAscii(nameB);
    return DISTINCT_PAIR_ALLOW.some(([x, y]) => (a.includes(x) && b.includes(y)) || (a.includes(y) && b.includes(x)));
  };

  const p1Dupes = [];
  const p1FloorDupes = [];
  const p1Hijacks = [];
  const p1Junk = [];
  const p1Possessives = [];
  const p1OneWordJunk = [];

  for (const c of atlas.countries || []) {
    const cid = c.id;
    const totalInCountry = c.dishCount || (dishesByCountry.get(cid) || []).length;
    const ks = engine.getKitchensForCountry(cid);
    const top15 = ks.length ? engine.searchDishes('', { kitchenId: ks[0].id, limit: 15 }) : [];

    // 4a. Duplicate stems / near-duplicates on Page 1
    const seenCanon = new Map();
    const seenSig = new Map();
    const seenTokSets = [];

    for (let rank = 0; rank < top15.length; rank++) {
      const d = top15[rank];
      const k = canonKeys(d.name);
      const sigs = matchedSignatures(d.name);

      // Exact/collapsed/sorted duplicate
      let dupMatch = seenCanon.get(k.exactCollapsed) || seenCanon.get(k.collapsed) || (k.toks.length >= 2 ? seenCanon.get(k.sorted) : null);
      let dupReason = 'canonical/folded/reordered duplicate';

      // Iconic signature collision on Page 1
      if (!dupMatch && sigs.length) {
        for (const sig of sigs) {
          if (seenSig.has(sig)) {
            dupMatch = seenSig.get(sig);
            dupReason = `shared iconic stem "${sig}"`;
            break;
          }
        }
      }

      // Strict token-subset check for multi-word distinct non-generic dishes
      // e.g. "Pao De Queijo" subset of "Assorted Pao De Queijo", "Feijoada" subset of "Feijoada Brasileira"
      const GENERIC_HEADS = new Set([
        'chicken', 'beef', 'pork', 'lamb', 'fish', 'shrimp', 'rice', 'soup', 'stew', 'curry',
        'salad', 'cake', 'pie', 'bread', 'pasta', 'noodles', 'noodle', 'tacos', 'taco', 'beans',
        'potatoes', 'potato', 'corn', 'cheese', 'egg', 'eggs', 'sauce', 'sausage', 'steak',
        'duck', 'goat', 'crab', 'prawn', 'prawns', 'squid', 'tofu', 'lentil', 'lentils', 'tea',
        'roasted', 'fried', 'grilled', 'baked', 'braised', 'steamed', 'stuffed', 'smoked', 'sweet',
        'meat', 'meatballs', 'dumplings', 'pancakes', 'cookies', 'pudding', 'tart', 'roll', 'rolls',
        'sandwich', 'burger', 'pizza', 'wrap', 'flatbread', 'pie', 'fries', 'wings', 'ribs',
      ]);

      if (!dupMatch && k.toks.length >= 1) {
        const curSet = new Set(k.toks);
        const curNonGen = k.toks.filter((t) => !GENERIC_HEADS.has(t));
        for (const prev of seenTokSets) {
          const smaller = curSet.size <= prev.set.size ? curSet : prev.set;
          const larger = curSet.size <= prev.set.size ? prev.set : curSet;
          const smallerNonGen = [...smaller].filter((t) => !GENERIC_HEADS.has(t));
          if (smallerNonGen.length >= 1 && [...smaller].every((t) => larger.has(t))) {
            // Avoid flagging single generic words; require either >=2 tokens in smaller OR >=1 non-generic token >= 5 chars
            if (smaller.size >= 2 || (smallerNonGen.length === 1 && smallerNonGen[0].length >= 5 && curNonGen.length >= 1)) {
              dupMatch = prev.dish;
              dupReason = `token-subset stem (${[...smaller].join(' ')})`;
              break;
            }
          }
        }
      }

      if (dupMatch && !isDistinctAllowedPair(dupMatch.name, d.name)) {
        const rec = {
          cid,
          totalDishes: totalInCountry,
          rankA: top15.indexOf(dupMatch) + 1,
          a: { id: dupMatch.id, name: dupMatch.name },
          rankB: rank + 1,
          b: { id: d.id, name: d.name },
          reason: dupReason,
        };
        if (totalInCountry <= 7) p1FloorDupes.push(rec);
        else p1Dupes.push(rec);
      } else {
        seenCanon.set(k.exactCollapsed, d);
        if (k.collapsed) seenCanon.set(k.collapsed, d);
        if (k.toks.length >= 2) seenCanon.set(k.sorted, d);
        for (const sig of sigs) {
          if (!seenSig.has(sig)) seenSig.set(sig, d);
        }
        seenTokSets.push({ set: new Set(k.toks), dish: d });
      }

      // 4b. Homograph hijack check
      for (const [cids, rx, label, exemptRx] of HOMOGRAPH_RULES) {
        if ((cids.includes('*') || cids.includes(cid)) && rx.test(d.name) && !(exemptRx && exemptRx.test(d.name))) {
          if (!label.includes('informational')) {
            p1Hijacks.push({ cid, rank: rank + 1, id: d.id, name: d.name, rule: label });
          }
        }
      }

      // 4c. Diet / clickbait / junk words
      for (const [label, rx] of JUNK_TITLE_PATTERNS) {
        if (rx.test(d.name)) {
          p1Junk.push({ cid, rank: rank + 1, id: d.id, name: d.name, rule: label });
        }
      }

      // 4d. 1-word junk titles
      const words = foldAscii(d.name).replace(/[^a-z0-9\s]+/g, ' ').trim().split(/\s+/).filter(Boolean);
      if (words.length === 1 && ONE_WORD_JUNK.has(words[0])) {
        p1OneWordJunk.push({ cid, rank: rank + 1, id: d.id, name: d.name });
      }

      // 4e. Personal possessives on Page 1
      const pPoss = checkPersonalPossessive(d.name);
      if (pPoss) {
        p1Possessives.push({ cid, rank: rank + 1, id: d.id, name: d.name, reason: pPoss });
      }
    }
  }

  // Also scan ALL dishes (not just Page 1) for the critical homograph hijacks & junk
  const globalHijacks = [];
  const globalJunk = [];
  const globalOneWordJunk = [];
  for (const [cid, list] of dishesByCountry.entries()) {
    for (const d of list) {
      for (const [cids, rx, label, exemptRx] of HOMOGRAPH_RULES) {
        if ((cids.includes('*') || cids.includes(cid)) && rx.test(d.name) && !(exemptRx && exemptRx.test(d.name))) {
          if (!label.includes('informational')) {
            globalHijacks.push({ cid, id: d.id, name: d.name, rule: label });
          }
        }
      }
      for (const [label, rx] of JUNK_TITLE_PATTERNS) {
        if (rx.test(d.name)) {
          globalJunk.push({ cid, id: d.id, name: d.name, rule: label });
        }
      }
      const words = foldAscii(d.name).replace(/[^a-z0-9\s]+/g, ' ').trim().split(/\s+/).filter(Boolean);
      if (words.length === 1 && ONE_WORD_JUNK.has(words[0])) {
        globalOneWordJunk.push({ cid, id: d.id, name: d.name });
      }
    }
  }

  report.page1AllCountries = {
    page1Duplicates: p1Dupes,
    page1FloorLockedDuplicates: p1FloorDupes,
    page1Hijacks: p1Hijacks,
    globalHijacks,
    page1Junk: p1Junk,
    globalJunk,
    page1OneWordJunk: p1OneWordJunk,
    globalOneWordJunk,
    page1Possessives: p1Possessives,
  };

  console.log(`   Page-1 duplicate stems (>7 dish) : ${p1Dupes.length} (<=7 floor-locked: ${p1FloorDupes.length}) ${p1Dupes.length === 0 ? '✅' : '❌'}`);
  for (const x of p1Dupes.slice(0, 35)) {
    console.log(`     [${x.cid.toUpperCase()}] #${x.rankA} (id=${x.a.id}) "${x.a.name}"  <->  #${x.rankB} (id=${x.b.id}) "${x.b.name}"  [${x.reason}]`);
  }
  if (p1Dupes.length > 35) console.log(`     ... and ${p1Dupes.length - 35} more`);

  console.log(`   Page-1 homograph hijacks         : ${p1Hijacks.length} (catalog-wide: ${globalHijacks.length}) ${p1Hijacks.length === 0 && globalHijacks.length === 0 ? '✅' : '❌'}`);
  for (const x of p1Hijacks.slice(0, 20)) {
    console.log(`     [P1 ${x.cid.toUpperCase()} #${x.rank}] id=${x.id} "${x.name}"  (${x.rule})`);
  }
  const p1HijackIds = new Set(p1Hijacks.map((x) => x.id));
  const nonP1Hijacks = globalHijacks.filter((x) => !p1HijackIds.has(x.id));
  for (const x of nonP1Hijacks.slice(0, 15)) {
    console.log(`     [CAT ${x.cid.toUpperCase()}] id=${x.id} "${x.name}"  (${x.rule})`);
  }

  console.log(`   Page-1 diet/clickbait/junk       : ${p1Junk.length} (catalog-wide: ${globalJunk.length}) ${p1Junk.length === 0 && globalJunk.length === 0 ? '✅' : '❌'}`);
  for (const x of p1Junk.slice(0, 25)) {
    console.log(`     [P1 ${x.cid.toUpperCase()} #${x.rank}] id=${x.id} "${x.name}"  (${x.rule})`);
  }
  const p1JunkIds = new Set(p1Junk.map((x) => x.id));
  for (const x of globalJunk.filter((g) => !p1JunkIds.has(g.id)).slice(0, 15)) {
    console.log(`     [CAT ${x.cid.toUpperCase()}] id=${x.id} "${x.name}"  (${x.rule})`);
  }

  console.log(`   Page-1 1-word junk titles        : ${p1OneWordJunk.length} (catalog-wide: ${globalOneWordJunk.length}) ${p1OneWordJunk.length === 0 && globalOneWordJunk.length === 0 ? '✅' : '❌'}`);
  for (const x of p1OneWordJunk.slice(0, 15)) {
    console.log(`     [P1 ${x.cid.toUpperCase()} #${x.rank}] id=${x.id} "${x.name}"`);
  }
  const p1OneIds = new Set(p1OneWordJunk.map((x) => x.id));
  for (const x of globalOneWordJunk.filter((g) => !p1OneIds.has(g.id)).slice(0, 15)) {
    console.log(`     [CAT ${x.cid.toUpperCase()}] id=${x.id} "${x.name}"`);
  }

  console.log(`   Page-1 personal possessives      : ${p1Possessives.length} ${p1Possessives.length === 0 ? '✅' : '⚠️'}`);
  for (const x of p1Possessives.slice(0, 20)) {
    console.log(`     [${x.cid.toUpperCase()} #${x.rank}] id=${x.id} "${x.name}"  (${x.reason})`);
  }
  console.log('');

  if (p1Dupes.length > 0) failures.push(`${p1Dupes.length} Page-1 duplicate stems across 213 countries`);
  if (p1Hijacks.length > 0) failures.push(`${p1Hijacks.length} Page-1 homograph hijacks`);
  if (globalHijacks.length > 0) warnings.push(`${globalHijacks.length} catalog-wide homograph hijacks`);
  if (p1Junk.length > 0) failures.push(`${p1Junk.length} Page-1 diet/clickbait/junk titles`);
  if (p1OneWordJunk.length > 0) failures.push(`${p1OneWordJunk.length} Page-1 1-word junk titles`);

  // -------------------------------------------------------------------------
  // 5. 25-Country Page-1 Human-Readability Audit (Exact Top 12)
  // -------------------------------------------------------------------------
  console.log('5. 25-COUNTRY PAGE-1 HUMAN-READABILITY AUDIT (EXACT TOP 12):');
  for (const cid of AUDIT_25_COUNTRIES) {
    const c = countryById.get(cid);
    const ks = engine.getKitchensForCountry(cid);
    const top12 = ks.length ? engine.searchDishes('', { kitchenId: ks[0].id, limit: 12 }) : [];
    report.top12By25Countries[cid] = top12.map((d, i) => ({
      rank: i + 1,
      id: d.id,
      name: d.name,
      course: d.course,
      category: d.category,
      veg: d.isVegetarian,
      mins: d.cookMinutes,
    }));
    const totalC = c?.dishCount ?? 0;
    console.log(`\n   [${cid.toUpperCase()}] ${c?.flag || ''} ${c?.name || cid} (${totalC} dishes):`);
    for (let i = 0; i < top12.length; i++) {
      const d = top12[i];
      const vegTag = d.isVegetarian ? 'V' : ' ';
      console.log(
        `     ${String(i + 1).padStart(2)}. ${d.name.padEnd(36)} | id=${String(d.id).padStart(5)} | ${d.course.padEnd(15)} | ${d.category.padEnd(20)} | ${vegTag} | ${d.cookMinutes}m`
      );
    }
  }
  console.log('');

  // -------------------------------------------------------------------------
  // 6. Cross-Country Translation Spot Checks (6 anchors x 10 diverse countries)
  // -------------------------------------------------------------------------
  console.log('6. CROSS-COUNTRY TRANSLATION SPOT CHECKS (6 ANCHORS x 10 COUNTRIES):');
  const findDish = (q) => {
    const hits = engine.searchDishes(q, { limit: 12 });
    return hits.find((d) => d.name.toLowerCase() === q.toLowerCase()) || hits[0];
  };

  for (const q of SPOT_CHECK_ANCHORS) {
    const orig = findDish(q);
    if (!orig) {
      console.log(`   ❌ MISSING ANCHOR: ${q}`);
      failures.push(`Spot-check anchor missing: ${q}`);
      continue;
    }
    const targets = SPOT_TARGET_POOL.filter((cid) => cid !== orig.countryId).slice(0, 10);
    const oSweet = orig.course === 'Sweet & Bakery';
    const row = { anchor: orig.name, anchorId: orig.id, originCountry: orig.countryId, category: orig.category, veg: orig.isVegetarian, matches: [] };
    console.log(`\n   ★ ${orig.name} [${orig.countryId.toUpperCase()} | ${orig.course} | ${orig.category} | veg=${orig.isVegetarian}]:`);
    for (const cid of targets) {
      const res = engine.transformFromOrigin(orig.id, { plane: 'globe', targetCountryId: cid, limit: 3 });
      const pri = res.primary?.dish;
      if (!pri) {
        row.matches.push({ cid, dish: null, ok: false });
        console.log(`     -> ${cid.toUpperCase()}: ❌ NO MATCH`);
        failures.push(`No translation match for ${orig.name} -> ${cid}`);
        continue;
      }
      const pSweet = pri.course === 'Sweet & Bakery';
      const polOk = oSweet === pSweet;
      if (!polOk) {
        failures.push(`Spot-check polarity flip: ${orig.name} -> ${cid}:${pri.name}`);
      }
      row.matches.push({
        cid,
        id: pri.id,
        name: pri.name,
        category: pri.category,
        course: pri.course,
        veg: pri.isVegetarian,
        tier: res.relation?.kinshipTier,
        polOk,
      });
      console.log(
        `     -> ${cid.toUpperCase()}: ${pri.name.padEnd(36)} [${pri.category.padEnd(18)} | veg=${String(pri.isVegetarian).padEnd(5)} | T${res.relation?.kinshipTier ?? '?'}]${polOk ? '' : ' ❌ POLARITY'}`
      );
    }
    report.spotChecks.push(row);
  }

  if (JSON_OUT) {
    await fs.writeFile(JSON_OUT, JSON.stringify(report, null, 2));
    console.log(`\nSaved JSON report to ${JSON_OUT}`);
  }

  console.log('\n========================================================================');
  if (failures.length === 0) {
    console.log(`  ✅ V14 QUALITY VERIFICATION PASSED! (${warnings.length} warnings)`);
    if (warnings.length) {
      for (const w of warnings) console.log(`   ⚠️  ${w}`);
    }
    console.log('========================================================================');
    process.exit(0);
  } else {
    console.log(`  ❌ V14 QUALITY VERIFICATION FAILED (${failures.length} failures, ${warnings.length} warnings):`);
    for (const f of failures) console.log(`   ❌ ${f}`);
    for (const w of warnings) console.log(`   ⚠️  ${w}`);
    console.log('========================================================================');
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
