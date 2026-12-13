import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { loadFlavorEngine } from '../app/public/model/flavorEngine.js';

const engine = await loadFlavorEngine(fileURLToPath(new URL('../app/public/model/', import.meta.url)));
const results = (q, opts) => engine.searchDishes(q, { limit: 18, ...opts });
const names = (q, opts) => results(q, opts).map(d => d.name);

test('ingredients retrieve unnamed dishes and preserve explicit country filters', () => {
  const expected = ['Brigadeiro', 'Black Forest Cake', 'Sachertorte', 'Oaxacan Mole Negro', 'Gianduja Gelato'];
  const all = names('chocolate', { limit: 1000 });
  for (const name of expected) assert.ok(all.includes(name), name);
  for (const term of ['chocolate', 'cocoa', 'cacao']) {
    const first = results(term);
    assert.ok(first.some(d => !/chocolat|cocoa|cacao/i.test(d.name)), term);
    for (const dish of first) assert.match([dish.name, ...dish.ingredients].join(' '), /chocolat|cocoa|cacao/i, dish.name);
  }
  for (const [name, id] of [['Mexico', 'mx'], ['Japan', 'jp'], ['Italy', 'it'], ['Brazil', 'br']]) {
    const actual = results('chocolate ' + name, { limit: 1000 });
    assert.ok(actual.some(d => !/chocolat/i.test(d.name)));
    assert.deepEqual(new Set(actual.map(d => d.id)), new Set(results('chocolate', { kitchenId: id, limit: 1000 }).map(d => d.id)));
  }
  assert.ok(names('chocolate', { course: 'savory' }).includes('Oaxacan Mole Negro'));
  assert.ok(!names('chocolate', { course: 'sweet', limit: 1000 }).includes('Oaxacan Mole Negro'));
});

test('real prefixes, typos and exact names resolve without promoting fuzzy false positives', () => {
  for (const [q, match] of [['kug', /Kugelis/], ['katsu cu', /Chicken Katsu Curry/], ['beef gou', /Beef Goulash/], ['lobster r', /Lobster Roll/], ['fried chicekn', /fried chicken/i], ['sví', /Svíčková/], ['ikura', /Ikura/]]) {
    assert.ok(names(q, { limit: 5 }).some(n => match.test(n)), q);
  }
  for (const q of ['Käsespätzle', 'Butter Chicken', 'Pizza Margherita', 'Chocolate Mousse']) assert.equal(names(q)[0], q);
  assert.ok(names('pizza').includes('Pizza Margherita'));
  assert.match(names('french toas')[0], /French Toast/);
  assert.match(names('potatobake')[0], /Potato Bake/);
  assert.match(names('meatpi')[0], /Meat Pie/);
  assert.deepEqual(names('meatpz'), []);
  assert.match(names('lobster r')[0], /Lobster Roll/);
  assert.deepEqual(names('chelo kebab'), ['Chelow Kabab']);
  assert.equal(names('chelo kebab Iran')[0], 'Chelow Kabab');
  assert.match(names('soon dubu')[0], /Sundubu/);
  assert.ok(names('plov', {limit: 100}).every(name => /plov/i.test(name)));
  assert.ok(new Set(results('tofu').map(d => d.countryId)).size > 1);
  assert.ok(!names('brownie').includes('Hot Brown'));
  assert.deepEqual(names('daegu joen'), []);
  assert.deepEqual(names('xxxxzzzzzz'), []);
});

test('partial titles require evidence for the final word', () => {
  for (const q of ['ikura don', 'salmon ikura don', 'salmon ikura donburi']) {
    assert.deepEqual(names(q), ['Salmon Sashimi Bowl with Ikura']);
    assert.deepEqual(names(q, { vegetarianOnly: true }), []);
    assert.deepEqual(names(q, { countryId: 'in' }), []);
  }
  for (const q of ['pizza ne', 'pizza nea', 'pizza neapolitan', 'neapolitan pizza']) {
    assert.deepEqual(names(q), ['Pizza Napoletana'], q);
  }
  for (const q of ['pizza nz', 'pizza nezz', 'salmon ikura beef', 'ikura don', 'pizza ne']) {
    assert.deepEqual(names(q, { literal: true }), [], q);
  }
  for (const q of ['pizza no', 'pizza ni', 'pizza nz', 'pizza nezz', 'salmon ikura beef', 'salmon ikura xyz']) assert.deepEqual(names(q), [], q);
});

test('literal catalog titles win over normalized variants and popular partials', () => {
  for (const q of ['Puff Puff', 'Puff-puff', 'Cou-cou', 'Cou Cou', 'Vegetarian Mapo Tofu']) assert.equal(names(q)[0], q);
  assert.equal(names('vegetarian hummus')[0], 'Hummus');
});

test('diet markers preserve country and ingredient phrases in either order', () => {
  for (const q of ['vegan Indian curry', 'Indian vegan curry', 'vegan India curry', 'curry India vegan']) {
    assert.deepEqual(new Set(names(q)), new Set(['Aloo Gobi', 'Sambar']), q);
  }
  assert.deepEqual(names('vegan Indian food'), names('vegan India'));
  assert.deepEqual(names('vegan food'), names('vegan'));
  assert.deepEqual(names('vegan dishes'), names('vegan'));
  assert.deepEqual(names('Indian recipes', { veganOnly: true }), names('vegan India'));
  assert.deepEqual(names('vegan coconut milk recipes'), ['Mango Sticky Rice']);
  assert.deepEqual(names('coconut milk', { veganOnly: true }), ['Mango Sticky Rice']);
  assert.deepEqual(names('', { veganOnly: true }), names('vegan'));
  assert.deepEqual(names('chicken', { veganOnly: true }), []);
  assert.deepEqual(names('vegan coconut milk'), ['Mango Sticky Rice']);
  assert.deepEqual(names('olive oil vegan'), names('vegan olive oil'));
  assert.ok(names('vegan olive oil').includes('Hummus'));
  for (const q of ['vegan chicken', 'vegan salmon ikura don', 'like vegan chicken', 'vegan milk', 'vegan Japanese pizza']) {
    const result = engine.searchCatalog(q);
    assert.deepEqual(result.hits, [], q);
    assert.ok(!result.suggestions?.length, q);
  }
});

test('a filtered ingredient miss is not a spelling mistake', () => {
  const opts = { countryId: 'in', vegetarianOnly: true };
  for (const q of ['chicken', 'chicken curry', 'beef', 'pork', 'veal']) assert.deepEqual(names(q, opts), [], q);
  assert.ok(names('chickpea curry', opts).includes('Chickpea Curry'));
  assert.ok(names('chicken curry', { countryId: 'in' }).some(name => /chicken/i.test(name)));
});

test('semantic and dietary searches keep scope and do not silently weaken constraints', () => {
  assert.ok(results('comfort food').some(d => d.contextTags.some(t => /Comfort/.test(t))));
  assert.ok(results('spicy noodles').some(d => d.flavor.fiery >= 0.62));
  const similar = results('like biryani');
  assert.ok(similar.some(d => d.format === 'Rice Dish'));
  assert.ok(!similar.some(d => d.id === results('biryani')[0].id));
  const japanese = engine.searchCatalog('Japanese pizza');
  assert.equal(japanese.hits.length, 0);
  assert.match(engine.getDish(japanese.suggestions[0].id).name, /Okonomiyaki/);
  assert.match(names('like pizza Japan')[0], /Okonomiyaki/);
  const vegan = results('vegan', { limit: 1000 });
  assert.ok(vegan.some(d => d.name === 'Aloo Gobi'));
  for (const d of vegan) {
    assert.ok(d.isVegetarian);
    assert.doesNotMatch(d.ingredients.join(' ').replaceAll('coconut milk', ''), /\b(egg|butter|milk|ghee|honey|yogurt|feta|cheese|paneer|lard|anchovy)\b/);
  }
  const reviewed = new Set(vegan.map(d => d.id));
  for (const q of ['like vegan hummus', 'vegan like hummus', 'vegan potato', 'vegan spicy']) {
    const hits = results(q);
    assert.ok(hits.length, q);
    for (const d of hits) assert.ok(reviewed.has(d.id), d.name);
  }
  assert.deepEqual(names('Japan', { kitchenId: 'it' }), []);
  for (const q of ['chocolate', 'like biryani', 'pizza', 'cheese', 'chicken']) {
    for (const d of results(q, { vegetarianOnly: true })) assert.ok(d.isVegetarian, d.name);
  }
});
