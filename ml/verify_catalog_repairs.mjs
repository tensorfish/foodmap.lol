// Local, engine-facing regressions for the repaired V15 catalog.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import { loadFlavorEngine } from '../app/public/model/flavorEngine.js';

const model = new URL('../app/public/model/', import.meta.url);
const atlas = JSON.parse(await readFile(new URL('atlas.json', model), 'utf8'));
const engine = await loadFlavorEngine(fileURLToPath(model));
const ids = new Map(atlas.dishes.map(([name, country], i) => [`${atlas.countries[country].id} ${name}`, i]));
function dish(key) {
  assert.ok(ids.has(key), `Missing ${key}`);
  return engine.getDish(ids.get(key));
}

test('the shipped atlas and DSH9 rows stay aligned; ingredient frequencies reflect repairs', () => {
  assert.equal(engine.getStats().dishCount, atlas.dishes.length);
  const counts = new Array(atlas.ingredients.length).fill(0);
  for (const row of atlas.dishes) for (const id of row[7]) counts[id]++;
  assert.deepEqual(counts, atlas.ingCounts);
});

test('vegetarian means no animal flesh, broth, fish-based sauce, rendered fat or gelatin', () => {
  const animal = /\b(?:anchov(?:y|ies)|fish|salmon|sardine|tuna|mackerel|whitebait|shrimp|lobster|crab|clam|oyster|squid|mussel|geoduck|scallop|caviar|roe|chicken|beef|lamb|pork|duck|turkey|ham|sausage|salami|chorizo|chicharron|suckling pig|meat|pigeon|bacon|pancetta|prosciutto|veal|goat(?! cheese)|lard|gelatin|suet|tallow|bone broth|belacan|dashi|katsuobushi|worcestershire)\b/i;
  for (const row of atlas.dishes) {
    if (!row[5]) continue;
    for (const id of row[7]) {
      const ingredient = atlas.ingredients[id];
      assert.ok(!animal.test(ingredient), `${row[0]}: ${ingredient}`);
    }
  }
  for (const key of ['fr French Onion Tart Pissaladiere', 'it Ligurian Focaccia', 'cn Tangyuan', 'it Panna Cotta',
    'us Geoduck and Mushroom Salad', 'it Soppressata Pizza', 'nz Whitebait Fritters', 'cl Chilean Suckling Pig BBQ']) {
    assert.equal(dish(key).isVegetarian, false, key);
  }
  for (const key of ['it Pizza Margherita', 'in Samosa', 'lk Sri Lankan Soy Meat Curry', 'in Awadhi Style Kathal Ke Kebab',
    'us Meatless Chicken Fried Steak', 'jm Jamaican Red Peas Soup Without Meat', 'cz Czech Easter Lamb Cake']) {
    assert.equal(dish(key).isVegetarian, true, key);
  }
});

test('chocolate and cocoa claims have structured evidence, including savory sauces', () => {
  const cocoa = /\b(?:chocolate|cocoa|cacao)\b/i;
  for (const row of atlas.dishes) {
    if (!cocoa.test(row[0]) && !cocoa.test(row[6])) continue;
    assert.ok(row[7].some(i => cocoa.test(atlas.ingredients[i])), row[0]);
  }
  assert.ok(dish('at Sachertorte').ingredients.includes('chocolate'));
  assert.ok(dish('hu Dobos Torte').ingredients.includes('chocolate'));
  assert.ok(dish('mx Mole Poblano').ingredients.includes('cocoa'));
  assert.ok(!dish('br Cupuaçu Mousse with Chocolate').ingredients.includes('pasta'));
  assert.ok(!dish('in Barfi').ingredients.includes('chocolate'));
});

test('bread, curries, soups and no-bake bars keep their own culinary identities', () => {
  for (const key of ['jp Hokkaido Milk Rolls', 'jp Hokkaido Milk Bread', 'it Pane Pugliese', 'am Armenian Bread Matnakash', 'ge Khachapuri Adjaruli']) {
    const d = dish(key);
    assert.equal(d.category, 'flatbread_pizza_pancake', key);
    assert.equal(d.archetype, 'flatbread_pizza', key);
    assert.equal(d.craftId, 'baked', key);
    assert.ok(d.techniques.includes('Bake'), key);
  }
  for (const key of ['in Paneer Kofta Curry', 'in Paneer Gassi']) {
    const d = dish(key);
    assert.equal(d.category, 'curry_stew_braise', key);
    assert.equal(d.archetype, 'rich_curry_stew', key);
    assert.equal(d.craftId, 'simmer', key);
  }
  assert.equal(dish('th Chiang Mai Noodles').category, 'noodle_soup');
  assert.equal(dish('jp Hijiki Rice').category, 'rice_grain_dish');
  assert.equal(dish('us Pimento Cheese Chili Fries').category, 'crisp_fried');
  assert.notEqual(dish('ru Bashkir Beshbarmak with Lamb').lineage, 'noodle_pasta_creamy_cheesy');
  assert.equal(dish('de Käsespätzle').lineage, 'noodle_pasta_creamy_cheesy');
  for (const key of ['ca Nanaimo Bar', 'ca Nanaimo Bars', 'ca Mint Nanaimo Bars', 'ca Cherry Nanaimo Bars']) {
    const d = dish(key);
    assert.ok(!d.techniques.includes('Bake'), key);
    assert.equal(d.craftId, 'fresh', key);
    assert.equal(d.archetype, 'cookie_confection', key);
  }
});
