#!/usr/bin/env node
/**
 * Comprehensive Cross-Country Globe Translation Benchmark & Culinary Accuracy Test Suite
 * Tests 40 iconic origin dishes across ALL 15 culinary categories × 10 diverse target countries = 400 pairs,
 * measuring category coherence, dessert coherence, spice & lack-of-spice parity, sweetness parity,
 * protein/veggie alignment, and 60fps latency, and writing a structured report for subagent culinary review.
 */

import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { loadFlavorEngine } from '../app/public/model/flavorEngine.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const MODEL_DIR = path.resolve(__dirname, '..', 'app', 'public', 'model');
const OUT_JSON = path.join(__dirname, 'GLOBE_TRANSLATION_BENCHMARK.json');

const TEST_GROUPS = [
  // Group 1: Rice, Noodle Soups, Dry Noodles/Pasta, Soups
  {
    group: 'rice_noodles_soups',
    cases: [
      { query: 'Hainanese Chicken Rice', preferExact: true, kind: 'delicate_rice', expectedCat: 'rice_grain_dish', spiceExpect: 'low', targets: ['ch', 'it', 'fr', 'es', 'de', 'jp', 'mx', 'in', 'gr', 'tr'] },
      { query: 'Risotto alla Milanese', preferExact: true, kind: 'delicate_rice', expectedCat: 'rice_grain_dish', spiceExpect: 'low', targets: ['fr', 'es', 'jp', 'in', 'mx', 'ch', 'tr', 'gr', 'cn', 'th'] },
      { query: 'Chicken Biryani', kind: 'spiced_rice', expectedCat: 'rice_grain_dish', spiceExpect: 'high', targets: ['es', 'it', 'fr', 'jp', 'mx', 'id', 'tr', 'ir', 'ng', 'ma'] },
      { query: 'Nasi Goreng', kind: 'fried_rice', expectedCat: 'rice_grain_dish', spiceExpect: 'mid', targets: ['jp', 'cn', 'th', 'es', 'it', 'mx', 'pe', 'in', 'kr', 'ng'] },
      { query: 'Tonkotsu Ramen', preferExact: true, kind: 'noodle_soup', expectedCat: 'noodle_soup', spiceExpect: 'low_mid', targets: ['vn', 'th', 'cn', 'my', 'kr', 'it', 'fr', 'de', 'mx', 'es'] },
      { query: 'Pho Bo', preferExact: true, kind: 'noodle_soup', expectedCat: 'noodle_soup', spiceExpect: 'aromatic', targets: ['jp', 'th', 'cn', 'my', 'kr', 'it', 'fr', 'de', 'mx', 'in'] },
      { query: 'Laksa', kind: 'spicy_noodle_soup', expectedCat: 'noodle_soup', spiceExpect: 'high', targets: ['th', 'vn', 'jp', 'cn', 'id', 'in', 'it', 'mx', 'fr', 'kr'] },
      { query: 'Pad Thai', preferExact: true, kind: 'dry_noodle', expectedCat: 'dry_noodle_pasta', spiceExpect: 'mid', targets: ['it', 'jp', 'cn', 'kr', 'vn', 'es', 'fr', 'mx', 'in', 'id'] },
      { query: 'Cacio e Pepe', preferExact: true, kind: 'delicate_pasta', expectedCat: 'dry_noodle_pasta', spiceExpect: 'low', targets: ['jp', 'cn', 'kr', 'th', 'fr', 'de', 'es', 'mx', 'in', 'gr'] },
      { query: 'Dan Dan Noodles', preferExact: true, kind: 'spicy_noodle', expectedCat: 'dry_noodle_pasta', spiceExpect: 'high', targets: ['th', 'jp', 'kr', 'it', 'mx', 'in', 'id', 'vn', 'my', 'tr'] },
      { query: 'Tom Yum', preferExact: true, kind: 'spicy_soup', expectedCat: 'soup_broth', spiceExpect: 'high', targets: ['vn', 'jp', 'cn', 'mx', 'es', 'fr', 'it', 'in', 'kr', 'ph'] },
      { query: 'Clam Chowder', preferExact: true, kind: 'creamy_soup', expectedCat: 'soup_broth', spiceExpect: 'low', targets: ['fr', 'it', 'es', 'jp', 'gb', 'de', 'pl', 'gr', 'mx', 'pt'] },
    ],
  },

  // Group 2: Curries/Stews, Grilled/Roasted, Crisp/Fried, Delicate Low-Spice Mains
  {
    group: 'stews_grilled_fried_delicate',
    cases: [
      { query: 'Butter Chicken', preferExact: true, kind: 'creamy_curry', expectedCat: 'curry_stew_braise', spiceExpect: 'high', targets: ['fr', 'it', 'es', 'jp', 'th', 'mx', 'gr', 'ma', 'tr', 'hu'] },
      { query: 'Rendang Padang', preferExact: true, kind: 'spiced_braise', expectedCat: 'curry_stew_braise', spiceExpect: 'high', targets: ['fr', 'it', 'es', 'hu', 'mx', 'jp', 'in', 'ma', 'tr', 'br'] },
      { query: 'Blanquette de Veau', preferExact: true, kind: 'delicate_braise', expectedCat: 'curry_stew_braise', spiceExpect: 'low', targets: ['it', 'de', 'ch', 'jp', 'gb', 'es', 'gr', 'in', 'mx', 'pl'] },
      { query: 'Mapo Tofu', preferExact: true, kind: 'fiery_tofu_stew', expectedCat: 'curry_stew_braise', spiceExpect: 'high', targets: ['kr', 'jp', 'th', 'in', 'mx', 'it', 'fr', 'id', 'vn', 'et'] },
      { query: 'Moroccan Lamb Tagine', preferExact: true, kind: 'sweet_spiced_stew', expectedCat: 'curry_stew_braise', spiceExpect: 'high', targets: ['in', 'ir', 'tr', 'gr', 'es', 'fr', 'it', 'mx', 'id', 'hu'] },
      { query: 'Peking Duck', preferExact: true, kind: 'roasted_bird', expectedCat: 'grilled_roasted_seared', spiceExpect: 'aromatic', targets: ['fr', 'it', 'de', 'es', 'jp', 'th', 'in', 'mx', 'gb', 'vn'] },
      { query: 'Chicken Satay', preferExact: true, kind: 'grilled_skewer', expectedCat: 'grilled_roasted_seared', spiceExpect: 'mid', targets: ['jp', 'tr', 'gr', 'lb', 'in', 'mx', 'ng', 'ke', 'fr', 'es'] },
      { query: 'Bulgogi', preferExact: true, kind: 'sweet_savory_grill', expectedCat: 'grilled_roasted_seared', spiceExpect: 'mid', targets: ['jp', 'cn', 'th', 'vn', 'mx', 'ar', 'fr', 'it', 'tr', 'us'] },
      { query: 'Fish and Chips', preferExact: true, kind: 'mild_fried_fish', expectedCat: 'crisp_fried', spiceExpect: 'low', targets: ['jp', 'it', 'fr', 'es', 'mx', 'th', 'in', 'pt', 'de', 'kr'] },
      { query: 'Tonkatsu', kind: 'fried_cutlet', expectedCat: 'crisp_fried', spiceExpect: 'low', targets: ['de', 'at', 'it', 'ar', 'mx', 'kr', 'fr', 'es', 'gb', 'pl'] },
    ],
  },

  // Group 3: Dumplings, Flatbreads, Wraps, Salads/Raw, Veggie/Egg Classics
  {
    group: 'dumplings_flatbreads_wraps_veggies',
    cases: [
      { query: 'Polish Pierogi Ruskie', preferExact: true, kind: 'dumpling', expectedCat: 'dumpling_filled', spiceExpect: 'low', targets: ['cn', 'jp', 'ge', 'it', 'in', 'mx', 'tr', 'ru', 'kr', 'es'] },
      { query: 'Khinkali', preferExact: true, kind: 'meat_dumpling', expectedCat: 'dumpling_filled', spiceExpect: 'mid', targets: ['cn', 'pl', 'it', 'tr', 'in', 'mx', 'ru', 'jp', 'ar', 'ua'] },
      { query: 'Samosa', preferExact: true, kind: 'fried_filled', expectedCat: 'dumpling_filled', spiceExpect: 'high', targets: ['es', 'ar', 'mx', 'tr', 'gr', 'cn', 'it', 'gb', 'et', 'br'] },
      { query: 'Margherita Pizza', kind: 'flatbread', expectedCat: 'flatbread_pizza_pancake', spiceExpect: 'low', targets: ['tr', 'ge', 'fr', 'de', 'in', 'jp', 'mx', 'lb', 'es', 'gr'] },
      { query: 'Roti Canai', preferExact: true, kind: 'flaky_flatbread', expectedCat: 'flatbread_pizza_pancake', spiceExpect: 'low_mid', targets: ['in', 'pk', 'it', 'fr', 'tr', 'ge', 'cn', 'mx', 'tt', 'ma'] },
      { query: 'Potato Rosti', preferExact: true, kind: 'potato_pancake', expectedCat: 'flatbread_pizza_pancake', spiceExpect: 'low', targets: ['de', 'es', 'pl', 'ie', 'fr', 'in', 'kr', 'it', 'us', 'il'] },
      { query: 'Tacos al Pastor', preferExact: true, kind: 'wrap_handheld', expectedCat: 'wrap_taco_sandwich', spiceExpect: 'high', targets: ['gr', 'lb', 'tr', 'in', 'vn', 'jp', 'kr', 'fr', 'it', 'us'] },
      { query: 'Banh Mi', preferExact: true, kind: 'sandwich', expectedCat: 'wrap_taco_sandwich', spiceExpect: 'mid', targets: ['fr', 'it', 'mx', 'us', 'gr', 'tr', 'jp', 'in', 'es', 'cu'] },
      { query: 'Peruvian Ceviche', kind: 'raw_cured', expectedCat: 'raw_cured_seafood', spiceExpect: 'bright', targets: ['jp', 'it', 'fr', 'mx', 'ph', 'fj', 'kr', 'es', 'th', 'gr'] },
      { query: 'Greek Salad', kind: 'fresh_salad', expectedCat: 'fresh_salad', spiceExpect: 'low', targets: ['it', 'fr', 'lb', 'tr', 'th', 'vn', 'mx', 'jp', 'es', 'ma'] },
      { query: 'Som Tum', preferExact: true, kind: 'spicy_salad', expectedCat: 'fresh_salad', spiceExpect: 'high', targets: ['vn', 'mx', 'lb', 'gr', 'it', 'jp', 'in', 'id', 'ph', 'pe'] },
      { query: 'Baingan Bharta', preferExact: true, kind: 'spiced_eggplant', expectedCat: 'curry_stew_braise', spiceExpect: 'high', targets: ['lb', 'tr', 'it', 'gr', 'cn', 'jp', 'fr', 'es', 'ir', 'ma'] },
      { query: 'Shakshuka', kind: 'egg_tomato', expectedCat: 'egg_skillet', spiceExpect: 'mid', targets: ['tr', 'mx', 'it', 'es', 'fr', 'in', 'cn', 'jp', 'gr', 'ma'] },
    ],
  },

  // Group 4: Desserts (every dessert sub-category!)
  {
    group: 'desserts',
    cases: [
      { query: 'Tiramisu', preferExact: true, kind: 'creamy_coffee_dessert', expectedCat: 'dessert_sweet', spiceExpect: 'sweet_creamy', targets: ['fr', 'es', 'mx', 'jp', 'in', 'tr', 'gr', 'de', 'br', 'au'] },
      { query: 'Churros con Chocolate', preferExact: true, kind: 'fried_sweet', expectedCat: 'dessert_sweet', spiceExpect: 'sweet_fried', targets: ['fr', 'it', 'gr', 'tr', 'in', 'jp', 'mx', 'ng', 'nl', 'us'] },
      { query: 'Baklava', preferExact: true, kind: 'layered_nut_syrup', expectedCat: 'dessert_sweet', spiceExpect: 'sweet_layered', targets: ['gr', 'it', 'fr', 'lb', 'in', 'es', 'de', 'jp', 'mx', 'ma'] },
      { query: 'Apple Pie', preferExact: true, kind: 'fruit_pie_tart', expectedCat: 'dessert_sweet', spiceExpect: 'sweet_tart', targets: ['fr', 'de', 'it', 'gb', 'jp', 'es', 'gr', 'za', 'au', 'nl'] },
      { query: 'Mango Sticky Rice', preferExact: true, kind: 'sweet_rice_coconut', expectedCat: 'dessert_sweet', spiceExpect: 'sweet_creamy', targets: ['in', 'es', 'mx', 'jp', 'ph', 'br', 'tr', 'fr', 'it', 'id'] },
      { query: 'Medovik', preferExact: true, kind: 'layered_cake', expectedCat: 'dessert_sweet', spiceExpect: 'sweet_cake', targets: ['de', 'fr', 'it', 'gb', 'jp', 'mx', 'in', 'tr', 'gr', 'br'] },
      { query: 'Brigadeiro', preferExact: true, kind: 'bite_confection', expectedCat: 'dessert_sweet', spiceExpect: 'sweet_bite', targets: ['in', 'jp', 'fr', 'it', 'es', 'mx', 'tr', 'de', 'gb', 'ar'] },
    ],
  },
];

// Dedicated Hero-Ingredient Lock Test Suite (asserts >= 95% hero retention whenever target country has a same-polarity hero dish!)
const HERO_LOCK_CASES = [
  {
    query: 'Apple Pie',
    preferExact: true,
    hero: 'apple',
    titleRe: /\b(apples?|apfel\w*|pommes?|mela|mele|manzanas?|milopita|appel\w*|tarte tatin|sharlotka)\b/i,
    ingRe: /\b(apple|applesauce|bramley apple|smith apple|apple butter|apple cider(?!\s+vinegar)|apple juice)\b/i,
    targets: ['fr', 'de', 'at', 'gb', 'nl', 'gr', 'es', 'au', 'ca', 'tr', 'br', 'in', 'pl', 'us', 'it', 'jp', 'ru', 'mx', 'ch', 'se'],
  },
  {
    query: 'Michigan Apple Pie',
    preferExact: true,
    hero: 'apple',
    titleRe: /\b(apples?|apfel\w*|pommes?|mela|mele|manzanas?|milopita|appel\w*|tarte tatin|sharlotka)\b/i,
    ingRe: /\b(apple|applesauce|bramley apple|smith apple|apple butter|apple cider(?!\s+vinegar)|apple juice)\b/i,
    targets: ['fr', 'de', 'at', 'gb', 'nl', 'gr', 'es', 'au', 'ca', 'tr', 'br', 'in', 'pl'],
  },
  {
    query: 'Lemon Butter Tarts',
    preferExact: true,
    hero: 'lemon',
    titleRe: /\b(lemons?|citron|zitron\w*|limon\w*|yuzu)\b/i,
    ingRe: /\b(lemon(?!\s*(grass|pepper))|zest lemon|juice lemon|lemon rind|lemon peel|preserved lemon|one lemon|yuzu)\b/i,
    targets: ['fr', 'de', 'at', 'gb', 'it', 'es', 'gr', 'jp', 'us', 'ch', 'tr', 'au'],
  },
  {
    query: 'Warm Chocolate Cake a la Kiev',
    preferExact: true,
    hero: 'chocolate',
    titleRe: /\b(choc\w*|cocoa|cacao|gianduja|nutella|brownies?|brigadeiros?|sachertorte|fudge|bonet|mocha)\b/i,
    ingRe: /\b(chocolate|white chocolate|semi-sweet chocolate|cocoa)\b/i,
    targets: ['fr', 'de', 'at', 'gb', 'it', 'es', 'us', 'mx', 'jp', 'br', 'in', 'au'],
  },
  {
    query: 'Honduran Banana Bread',
    preferExact: true,
    hero: 'banana',
    titleRe: /\b(bananas?|plantains?|banoffee|platano|muzlu|pisang)\b/i,
    ingRe: /\b(banana|green banana|plantain)\b/i,
    targets: ['us', 'gb', 'au', 'id', 'ng', 'br', 'jp', 'fr', 'ph', 'in', 'ca', 'uy'],
  },
  {
    query: 'Strawberry Roll',
    preferExact: true,
    hero: 'strawberry',
    titleRe: /\b(strawberr\w*|fraise\w*|fraisier|erdbeer\w*|fragol\w*|fresa\w*|cilek\w*)\b/i,
    ingRe: /\b(strawberry)\b/i,
    targets: ['fr', 'gb', 'it', 'jp', 'us', 'ca', 'au', 'de', 'ru', 'es', 'nz', 'tr'],
  },
  {
    query: 'Thai Pumpkin Custard',
    preferExact: true,
    hero: 'pumpkin',
    titleRe: /\b(pumpkin|butternut|kabocha|calabaza|kurbis|zucca|kabak)\b/i,
    ingRe: /\b(pumpkin|butternut squash)\b/i,
    targets: ['us', 'ca', 'it', 'jp', 'ng', 'mx', 'fr', 'de', 'tr', 'in', 'au', 'gb'],
  },
  {
    query: 'Mango Sticky Rice',
    preferExact: true,
    hero: 'mango_or_sweet_rice',
    titleRe: /\b(mango\w*|sticky rice|arroz con leche|arroz doce|sutlac\w*|kheer|payasam|rice pudding|biko|bilo|sago|tapioca|risotto pudding|sweet rice)\b/i,
    ingRe: /\b(mango|green mango|dried mango|glutinous rice)\b/i,
    targets: ['in', 'es', 'mx', 'jp', 'ph', 'br', 'tr', 'fr', 'it', 'id'],
  },
  {
    query: 'Tiramisu',
    preferExact: true,
    hero: 'coffee',
    titleRe: /\b(tiramisu|coffee|caffe|espresso|mocha|kaffee|kahve)\b/i,
    ingRe: /\b(coffee|strong coffee)\b/i,
    targets: ['fr', 'es', 'mx', 'jp', 'in', 'tr', 'gr', 'de', 'br', 'au'],
  },
  {
    query: 'Michigan Cherry Pie',
    preferExact: true,
    hero: 'cherry',
    titleRe: /\b(cherr\w*|kirsch|cerise\w*|cilieg\w*|cereza\w*|visne|black forest)\b/i,
    ingRe: /\b(cherry(?!\s+(tomato|pepper))|tart cherry|kirsch)\b/i,
    targets: ['fr', 'de', 'at', 'gb', 'es', 'it', 'ca', 'pl', 'tr', 'nz'],
  },
  {
    query: 'Mushroom Risotto',
    preferExact: true,
    hero: 'mushroom',
    titleRe: /\b(mushrooms?|shiitake|porcini|chanterelle|portobello|enoki|funghi|morel|matsutake|huitlacoche)\b/i,
    ingRe: /\b(mushroom|wild mushroom|black mushroom|shiitake|porcini|enoki|wood ear|huitlacoche)\b/i,
    targets: ['fr', 'es', 'jp', 'cn', 'de', 'pl', 'ru', 'in', 'mx', 'us'],
  },
  {
    query: 'Potato Rosti',
    preferExact: true,
    hero: 'potato',
    titleRe: /\b((?<!sweet\s)potato\w*|rosti|latkes?|boxty|kartoffel\w*|papas|patatas|aloo|colcannon|gnocchi|hash browns?|kartopilis|reibekuchen|rievkooche|tortilla espanola)\b/i,
    ingRe: /\b((?<!sweet\s)potato|hash brown|tater tot|french fry)\b/i,
    targets: ['de', 'es', 'pl', 'ie', 'fr', 'in', 'kr', 'it', 'us', 'il'],
  },
  {
    query: 'Baingan Bharta',
    preferExact: true,
    hero: 'eggplant',
    titleRe: /\b(eggplants?|aubergine|baingan|brinjal|nasu|berenjena|melanzane|baba ghanoush|imam bayildi|caponata|moussaka|zaalouk|mirza ghasemi|kashke bademjan|hunkar begendi)\b/i,
    ingRe: /\b(eggplant)\b/i,
    targets: ['lb', 'tr', 'it', 'gr', 'cn', 'jp', 'fr', 'es', 'ir', 'ma'],
  },
];

// Dedicated Meat & Seafood Type Lock Suite: verifies specific meats & seafoods stay true (Duck->Duck, Lamb->Lamb, Goat->Goat,
// Veal->Veal, Beef->Beef, Pork->Pork, Chicken->Chicken, Turkey->Turkey, Rabbit->Rabbit, Venison->Venison, Salmon->Salmon,
// Tuna->Tuna, Cod->Cod, Shrimp->Shrimp, Crab->Crab, Lobster->Lobster, Clam->Clam, Mussel->Mussel, Squid->Squid, Octopus->Octopus)
const RE_MEAT_SEASONING_SKIP = /\b(broth|stock|sauce|paste|oil|fat|lard|schmaltz|tallow|powder|bouillon|seasoning|extract|essence|dripping|worcestershire|dashi|bonito|katsuobushi|nam pla|nuoc mam|belacan|terasi|dried shrimp|anchovy|anchovies|fish cake|goat cheese|chevre|clam juice)\b/i;

const MEAT_LOCK_CASES = [
  { query: 'Peking Duck', preferExact: true, meat: 'duck', re: /\b(duck(?!\s+eggs?)|canard|pato|ente|anatra|kamo|bebek|magret|foie gras)\b/i, targets: ['fr', 'it', 'de', 'es', 'jp', 'th', 'in', 'mx', 'gb', 'vn', 'pl', 'hu'] },
  { query: 'Moroccan Lamb Tagine', preferExact: true, meat: 'lamb', re: /\b(lamb|mutton|agneau|cordero|agnello|lamm|kuzu|gosht|kleftiko|laal maa?s)\b/i, targets: ['in', 'ir', 'tr', 'gr', 'es', 'fr', 'it', 'mx', 'gb', 'au', 'ie'] },
  { query: 'Boeuf Bourguignon', preferExact: true, meat: 'beef', re: /\b(beef|boeuf|carne asada|manzo|rind|gyu|brisket|oxtail|steak|short ribs?|goulash|rabo de toro|matambre|bulgogi|rendang)\b/i, targets: ['it', 'de', 'es', 'hu', 'jp', 'cn', 'mx', 'kr', 'id', 'th', 'gb', 'us'] },
  { query: 'Tonkatsu Pork', preferExact: true, meat: 'pork', re: /\b(pork|schwein|schweinshaxe|cerdo|maiale|porc|schabowy|dwaeji|bacon|ham|chorizo|lomo|carnitas|char siu|lechon|chashu|tonkatsu)\b/i, targets: ['de', 'at', 'it', 'es', 'fr', 'mx', 'cn', 'kr', 'pl', 'ph', 'vn', 'us'] },
  { query: 'Butter Chicken', preferExact: true, meat: 'chicken', re: /\b(chicken|poulet|pollo|huhn|hahnchen|ayam|tori|murgh|dak|gai|tavuk|manok)\b/i, targets: ['fr', 'it', 'es', 'de', 'jp', 'th', 'mx', 'gr', 'ma', 'tr', 'hu', 'cn'] },
  { query: 'Mahogany Madeira Roast Turkey', preferExact: true, meat: 'turkey', re: /\b(turkey|dinde|pavo|tacchino|pute|hindi)\b/i, targets: ['us', 'gb', 'fr', 'it', 'mx', 'de', 'ca', 'es', 'tr', 'br'] },
  { query: 'Cretan Rabbit Stew', preferExact: true, meat: 'rabbit', re: /\b(rabbit|lapin|conejo|coniglio|kaninchen|hare)\b/i, targets: ['fr', 'it', 'es', 'de', 'mt', 'gb', 'pt', 'be', 'pl', 'mx'] },
  { query: 'Blanquette de Veau', preferExact: true, meat: 'veal', re: /\b(veal|veau|vitello|kalb|ternera|osso ?buco|geschnetzeltes)\b/i, targets: ['it', 'de', 'at', 'ch', 'es', 'pl', 'gb', 'us', 'gr', 'be'] },
  { query: 'Goat Curry', preferExact: true, meat: 'goat', re: /\b(goat(?!\s+cheese)|cabrito|chivo|capretto|ziege|isi ewu)\b/i, targets: ['in', 'mx', 'jm', 'gr', 'it', 'ng', 'ke', 'pk', 'ma', 'es'] },
  { query: 'Venison Gyros', preferExact: true, meat: 'venison', re: /\b(venison|deer|elk|reindeer|moose)\b/i, targets: ['de', 'at', 'gb', 'no', 'se', 'fi', 'fr', 'it', 'pl', 'us'] },
  { query: 'Grilled Salmon Candy', preferExact: true, meat: 'salmon', re: /\b(salmon|saumon|salmone|lachs|lox|gravlax|gravadlax)\b/i, targets: ['jp', 'fr', 'it', 'de', 'se', 'no', 'gb', 'ca', 'es', 'ru', 'cl'] },
  { query: 'Tuna Poutine', preferExact: true, meat: 'tuna', re: /\b(tuna|thon|tonno|atun|maguro|ahi|marmitako)\b/i, targets: ['jp', 'es', 'it', 'fr', 'pt', 'us', 'mx', 'ph', 'id', 'gr'] },
  { query: 'Cod Stew', preferExact: true, meat: 'cod', re: /\b(cod|bacalhau|bacalao|morue|merluzzo|kabeljau|haddock)\b/i, targets: ['es', 'gb', 'no', 'is', 'it', 'fr', 'us', 'ca', 'jp'] },
  { query: 'Garlic Shrimp and Grits', preferExact: true, meat: 'shrimp', re: /\b(shrimp|prawn|prawns|gambas|camaron|crevettes?|ebi|scampi|langoustine)\b/i, targets: ['es', 'it', 'fr', 'jp', 'th', 'cn', 'mx', 'in', 'kr', 'vn', 'pt', 'gr'] },
  { query: 'Crab Soup', preferExact: true, meat: 'crab', re: /\b(crab|crabs|crabe|granchio|cangrejo|kani|jaiba)\b/i, targets: ['us', 'jp', 'sg', 'th', 'cn', 'it', 'fr', 'es', 'gb', 'in', 'mx', 'vn'] },
  { query: 'Lobster Neva', preferExact: true, meat: 'lobster', re: /\b(lobster|lobsters|homard|astice|langosta|bogavante)\b/i, targets: ['fr', 'it', 'es', 'us', 'ca', 'jp', 'mx', 'gb', 'au', 'pt'] },
  { query: 'Clam Chowder', preferExact: true, meat: 'clam', re: /\b(clam|clams|vongole|almejas?|palourdes?|asari|hamaguri)\b/i, targets: ['it', 'es', 'pt', 'fr', 'jp', 'kr', 'cn', 'gb', 'mx', 'th'] },
  { query: 'Mussels Dijon', preferExact: true, meat: 'mussel', re: /\b(mussel|mussels|moules|cozze|mejillones|midye)\b/i, targets: ['be', 'it', 'es', 'pt', 'tr', 'gb', 'nz', 'cl', 'gr'] },
  { query: 'Calamari Roast', preferExact: true, meat: 'squid', re: /\b(squid|calamari|calamares|ika|chipirones|sepia|cuttlefish)\b/i, targets: ['it', 'es', 'gr', 'jp', 'kr', 'cn', 'th', 'pt', 'fr', 'ph'] },
  { query: 'Grilled Octopus', preferExact: true, meat: 'octopus', re: /\b(octopus|pulpo|polpo|tako|takoyaki|poulpe|khtapodi|oktopus|nakji)\b/i, targets: ['es', 'pt', 'it', 'jp', 'kr', 'mx', 'fr', 'tr', 'pe'] },
];

function foldText(s) {
  return String(s || '').toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '');
}

async function main() {
  const eng = await loadFlavorEngine(MODEL_DIR);

  const findOrigin = (tc) => {
    const hits = eng.searchDishes(tc.query, { limit: 15 });
    if (!hits.length) return null;
    if (tc.preferExact) {
      const exact = hits.find((h) => h.name.toLowerCase() === tc.query.toLowerCase());
      if (exact) return exact;
    }
    if (tc.avoidRe) {
      const clean = hits.find((h) => !tc.avoidRe.test(h.name));
      if (clean) return clean;
    }
    // Prefer shortest / cleanest canonical match
    return hits.find((h) => h.name.toLowerCase().includes(tc.query.toLowerCase()) && !/\b(salad|pizza|pie|toast)\b/i.test(h.name.replace(tc.query, ''))) || hits[0];
  };

  const report = { generatedAt: new Date().toISOString(), summary: {}, groups: {} };
  let totalPairs = 0;
  let samePolarityOk = 0;
  let dessertPairs = 0;
  let dessertOk = 0;
  let sameCatOk = 0;
  let lowSpiceCleanOk = 0;
  let lowSpiceTotal = 0;
  let highSpiceOk = 0;
  let highSpiceTotal = 0;

  const t0 = performance.now();
  for (const grp of TEST_GROUPS) {
    const gOut = [];
    for (const tc of grp.cases) {
      const origin = findOrigin(tc);
      if (!origin) {
        console.warn(`Origin not found for query: ${tc.query}`);
        continue;
      }
      const oSweet = origin.course === 'Sweet & Bakery';
      const pairs = [];
      for (const cid of tc.targets) {
        if (cid === origin.countryId) continue;
        const r = eng.flyDishToCountry(origin.id, cid, { limit: 3 });
        const d = r?.primary?.dish;
        if (!d) continue;
        const rel = eng.getDishRelation(origin.id, d.id);
        totalPairs++;
        const dSweet = d.course === 'Sweet & Bakery';
        if (oSweet === dSweet) samePolarityOk++;
        if (oSweet) {
          dessertPairs++;
          if (dSweet) dessertOk++;
        }
        if (d.category && origin.category && d.category === origin.category) sameCatOk++;
        if (tc.spiceExpect === 'low') {
          lowSpiceTotal++;
          if ((d.flavor?.fiery ?? 0) <= 0.42) lowSpiceCleanOk++;
        } else if (tc.spiceExpect === 'high') {
          highSpiceTotal++;
          if ((d.flavor?.aromatic ?? 0) >= 0.42 || (d.flavor?.fiery ?? 0) >= 0.32) highSpiceOk++;
        }
        pairs.push({
          targetCountry: cid,
          destId: d.id,
          destName: d.name,
          destRegion: d.kitchenName,
          destCategory: d.category || d.format,
          destCourse: d.course,
          destBase: d.base,
          destFlavor: {
            rich: +(d.flavor?.rich ?? 0).toFixed(2),
            fiery: +(d.flavor?.fiery ?? 0).toFixed(2),
            bright: +(d.flavor?.bright ?? 0).toFixed(2),
            savory: +(d.flavor?.savory ?? 0).toFixed(2),
            aromatic: +(d.flavor?.aromatic ?? 0).toFixed(2),
            sweet: +(d.flavor?.sweet ?? 0).toFixed(2),
          },
          vibe: rel.kinshipLabel,
          keeps: rel.whatStays,
          alts: (r.alternates || []).slice(0, 2).map((a) => a.dish.name),
        });
      }
      gOut.push({
        query: tc.query,
        kind: tc.kind,
        spiceExpect: tc.spiceExpect,
        origin: {
          id: origin.id,
          name: origin.name,
          country: origin.countryId,
          category: origin.category || origin.format,
          course: origin.course,
          base: origin.base,
          flavor: {
            rich: +(origin.flavor?.rich ?? 0).toFixed(2),
            fiery: +(origin.flavor?.fiery ?? 0).toFixed(2),
            bright: +(origin.flavor?.bright ?? 0).toFixed(2),
            savory: +(origin.flavor?.savory ?? 0).toFixed(2),
            aromatic: +(origin.flavor?.aromatic ?? 0).toFixed(2),
            sweet: +(origin.flavor?.sweet ?? 0).toFixed(2),
          },
          ingredients: origin.ingredients.slice(0, 10),
        },
        pairs,
      });
    }
    report.groups[grp.group] = gOut;
  }
  const elapsedMs = performance.now() - t0;

  // --- Dedicated Hero-Ingredient Lock Suite ---
  const totalCatalog = eng.getStats().dishCount;
  const dishesByCountry = new Map();
  for (let i = 0; i < totalCatalog; i++) {
    const d = eng.getDish(i);
    if (!d) continue;
    let arr = dishesByCountry.get(d.countryId);
    if (!arr) { arr = []; dishesByCountry.set(d.countryId, arr); }
    arr.push(d);
  }

  let heroTotalPairs = 0;
  let heroAvailablePairs = 0;
  let heroRetainedPairs = 0;
  let appleAvailablePairs = 0;
  let appleRetainedPairs = 0;
  const heroSuiteReport = [];

  for (const hc of HERO_LOCK_CASES) {
    const origin = findOrigin(hc);
    if (!origin) {
      console.warn(`Hero origin not found: ${hc.query}`);
      continue;
    }
    const oSweet = origin.course === 'Sweet & Bakery';
    const hcPairs = [];
    for (const cid of hc.targets) {
      if (cid === origin.countryId) continue;
      const cList = dishesByCountry.get(cid) || [];
      const countryHasHero = cList.some((cand) => {
        if ((cand.course === 'Sweet & Bakery') !== oSweet) return false;
        return hc.titleRe.test(foldText(cand.name)) || cand.ingredients.some((ing) => hc.ingRe.test(ing));
      });
      const r = eng.flyDishToCountry(origin.id, cid, { limit: 3 });
      const d = r?.primary?.dish;
      if (!d) continue;
      const rel = r.primary.relation;
      const matched = hc.titleRe.test(foldText(d.name)) || d.ingredients.some((ing) => hc.ingRe.test(ing));
      heroTotalPairs++;
      if (countryHasHero) {
        heroAvailablePairs++;
        if (matched) heroRetainedPairs++;
        if (hc.hero === 'apple') {
          appleAvailablePairs++;
          if (matched) appleRetainedPairs++;
        }
      }
      hcPairs.push({
        targetCountry: cid,
        destName: d.name,
        countryHasHero,
        heroRetained: matched,
        keeps: rel?.whatStays || [],
        alts: (r.alternates || []).slice(0, 2).map((a) => a.dish.name),
      });
    }
    heroSuiteReport.push({
      query: hc.query,
      hero: hc.hero,
      origin: { id: origin.id, name: origin.name, country: origin.countryId },
      pairs: hcPairs,
    });
  }

  const heroRetentionPct = +((100 * heroRetainedPairs) / Math.max(1, heroAvailablePairs)).toFixed(1);
  const appleRetentionPct = +((100 * appleRetainedPairs) / Math.max(1, appleAvailablePairs)).toFixed(1);

  // --- Dedicated 20-Anchor Meat & Seafood Type Lock Suite ---
  let meatTotalPairs = 0;
  let meatAvailablePairs = 0;
  let meatRetainedPairs = 0;
  const meatSuiteReport = [];

  for (const mc of MEAT_LOCK_CASES) {
    const origin = findOrigin(mc);
    if (!origin) {
      console.warn(`Meat origin not found: ${mc.query}`);
      continue;
    }
    const mcPairs = [];
    for (const cid of mc.targets) {
      if (cid === origin.countryId) continue;
      const cList = dishesByCountry.get(cid) || [];
      const countryHasMeat = cList.some((cand) => {
        if (cand.course === 'Sweet & Bakery') return false;
        if (mc.re.test(foldText(cand.name))) return true;
        return cand.ingredients.some((ing) => !RE_MEAT_SEASONING_SKIP.test(ing) && mc.re.test(foldText(ing)));
      });
      const r = eng.flyDishToCountry(origin.id, cid, { limit: 3 });
      const d = r?.primary?.dish;
      if (!d) continue;
      const rel = r.primary.relation;
      const matched =
        mc.re.test(foldText(d.name)) ||
        d.ingredients.some((ing) => !RE_MEAT_SEASONING_SKIP.test(ing) && mc.re.test(foldText(ing)));
      meatTotalPairs++;
      if (countryHasMeat) {
        meatAvailablePairs++;
        if (matched) meatRetainedPairs++;
      }
      mcPairs.push({
        targetCountry: cid,
        destName: d.name,
        countryHasMeat,
        meatRetained: matched,
        keeps: rel?.whatStays || [],
      });
    }
    meatSuiteReport.push({
      query: mc.query,
      meat: mc.meat,
      origin: { id: origin.id, name: origin.name, country: origin.countryId },
      pairs: mcPairs,
    });
  }
  const meatRetentionPct = +((100 * meatRetainedPairs) / Math.max(1, meatAvailablePairs)).toFixed(1);

  report.heroLockSuite = heroSuiteReport;
  report.meatLockSuite = meatSuiteReport;
  report.summary = {
    totalPairs,
    msPerPair: +(elapsedMs / Math.max(1, totalPairs)).toFixed(3),
    samePolarityPct: +((100 * samePolarityOk) / Math.max(1, totalPairs)).toFixed(1),
    dessertCoherencePct: +((100 * dessertOk) / Math.max(1, dessertPairs)).toFixed(1),
    exactCategoryPct: +((100 * sameCatOk) / Math.max(1, totalPairs)).toFixed(1),
    lowSpiceCleanPct: +((100 * lowSpiceCleanOk) / Math.max(1, lowSpiceTotal)).toFixed(1),
    highSpiceRichPct: +((100 * highSpiceOk) / Math.max(1, highSpiceTotal)).toFixed(1),
    heroSuitePairs: heroTotalPairs,
    heroAvailablePairs,
    heroRetainedPairs,
    heroRetentionPct,
    appleRetentionPct,
    meatSuitePairs: meatTotalPairs,
    meatAvailablePairs,
    meatRetainedPairs,
    meatRetentionPct,
  };

  fs.writeFileSync(OUT_JSON, JSON.stringify(report, null, 2));
  console.log('=== GLOBE TRANSLATION BENCHMARK SUMMARY ===');
  console.log(JSON.stringify(report.summary, null, 2));
  console.log('\n=== MEAT & SEAFOOD TYPE LOCK (20 ANCHORS) ===');
  for (const entry of meatSuiteReport) {
    const avail = entry.pairs.filter((p) => p.countryHasMeat);
    const ok = avail.filter((p) => p.meatRetained);
    const misses = avail.filter((p) => !p.meatRetained).map((p) => `${p.targetCountry}:${p.destName}`);
    console.log(`  [${entry.meat.padEnd(7)}] ${entry.origin.name}: ${ok.length}/${avail.length} (${avail.length ? Math.round((100 * ok.length) / avail.length) : 100}%)${misses.length ? ' | miss: ' + misses.slice(0, 3).join(', ') : ''}`);
  }
  console.log(`\nSaved full ${totalPairs}-pair + ${heroTotalPairs}-pair hero + ${meatTotalPairs}-pair meat benchmark to ${OUT_JSON}`);
  if (heroRetentionPct < 95.0) {
    console.error(`❌ Hero-ingredient retention dropped below 95.0%: ${heroRetentionPct}% (${heroRetainedPairs}/${heroAvailablePairs})`);
    process.exit(1);
  }
  if (appleRetentionPct < 100.0) {
    console.error(`❌ Apple Pie hero retention dropped below 100.0%: ${appleRetentionPct}% (${appleRetainedPairs}/${appleAvailablePairs})`);
    process.exit(1);
  }
  if (meatRetentionPct < 85.0) {
    console.error(`❌ Meat/seafood type retention dropped below 85.0%: ${meatRetentionPct}% (${meatRetainedPairs}/${meatAvailablePairs})`);
    process.exit(1);
  }
  console.log(`✅ Hero-Ingredient Lock Suite PASSED: ${heroRetentionPct}% (${heroRetainedPairs}/${heroAvailablePairs}), Apple Pie: ${appleRetentionPct}% (${appleRetainedPairs}/${appleAvailablePairs})`);
  console.log(`✅ Meat & Seafood Type Lock Suite PASSED: ${meatRetentionPct}% (${meatRetainedPairs}/${meatAvailablePairs})`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
