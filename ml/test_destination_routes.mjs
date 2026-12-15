import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { loadFlavorEngine } from '../app/public/model/flavorEngine.js';

const model = new URL('../app/public/model/', import.meta.url);
const engine = await loadFlavorEngine(fileURLToPath(model));
// Resolve exact country + title in the shipped catalog. A fuzzy search hit for a
// different variant would make this test measure the wrong route.
const { dishes, kitchens } = JSON.parse(await readFile(new URL('atlas.json', model), 'utf8'));
function dish(country, title) {
  const id = dishes.findIndex(([name, kitchen]) => name === title && kitchens[kitchen].countryId === country);
  assert.notEqual(id, -1, `Missing ${country}: ${title}`);
  return engine.getDish(id);
}

function route(country, title, targetCountryId) {
  const origin = dish(country, title);
  const result = engine.transformFromOrigin(origin.id, { targetCountryId, limit: 5 });
  assert.ok(result.primary, `${title} → ${targetCountryId} returned no result`);
  console.log(`${title} → ${targetCountryId}: ${result.primary.dish.name} (${result.relation.kinshipLabel})`);
  assert.equal(engine.flyDishToCountry(origin.id, targetCountryId, { limit: 1 }).primary.dish.id, result.primary.dish.id);
  let lastTier = 0;
  for (const { dish: match, relation } of [result.primary, ...result.alternates]) {
    assert.ok(relation.kinshipTier >= lastTier, `Stronger match ranked below a weaker one: ${match.name}`);
    lastTier = relation.kinshipTier;
    assert.equal(match.countryId, targetCountryId);
    assert.equal(match.course === 'Sweet & Bakery', origin.course === 'Sweet & Bakery');
    assert.deepEqual(relation, engine.getDishRelation(origin.id, match.id));
    assert.equal(relation.kinshipTier, engine.getDishRelation(match.id, origin.id).kinshipTier);
    for (const item of relation.kept) assert.ok(origin.ingredients.includes(item) && match.ingredients.includes(item));
    for (const item of relation.leaving) assert.ok(origin.ingredients.includes(item) && !match.ingredients.includes(item));
    for (const item of relation.arriving) assert.ok(match.ingredients.includes(item) && !origin.ingredients.includes(item));
    if (relation.kinshipTier <= 2) {
      assert.equal(match.course, origin.course);
      assert.equal(match.isVegetarian, origin.isVegetarian);
      assert.ok(origin.techniques.some((technique) => match.techniques.includes(technique)));
      assert.ok(relation.kept.length > 0);
    }
  }
  return result.primary;
}

test('a shared noodle lineage does not make a meat dish equivalent to vegetarian cheese noodles', () => {
  const { dish: match } = route('de', 'Käsespätzle', 'ru');
  assert.ok(match.isVegetarian);
  assert.ok(match.ingredients.some((i) => /cheese|mozzarella|feta/.test(i)), match.name);
  const rel = engine.getDishRelation(dish('de', 'Käsespätzle').id, dish('ru', 'Bashkir Beshbarmak with Lamb').id);
  assert.ok(rel.kinshipTier > 2);
  assert.doesNotMatch(rel.whatStays.join(' '), /cheese|creamy|vegetarian|lineage/i);
});

test('Japanese paneer parallels distinguish rice, fried, grilled and simmered preparations', () => {
  for (const title of ['Palak Paneer', 'Paneer Kofta Curry', 'Paneer Gassi', 'Kadhai Paneer']) {
    const { dish: match, relation } = route('in', title, 'jp');
    assert.ok(match.isVegetarian);
    assert.doesNotMatch(match.name, /bread|milk rolls/i);
    assert.ok(match.techniques.some((t) => ['Simmer', 'Slow Stew', 'Sear', 'Stir-Fry', 'Braise'].includes(t)), match.name);
    assert.ok(relation.kinshipTier > 2, `${match.name} is not a paneer curry`);
    if (title === 'Paneer Kofta Curry' || title === 'Paneer Gassi') assert.ok(match.ingredients.some((i) => /tofu/.test(i)), match.name);
  }
  for (const [title, technique] of [['Makki Paneer Pakora', 'Crisp-Fry'], ['Aloo Paneer Kebab', 'Grill'], ['Matar Paneer', 'Sear']]) {
    const { dish: match } = route('in', title, 'jp');
    assert.ok(match.isVegetarian && match.techniques.includes(technique), match.name);
  }
  const rice = route('in', 'Paneer Tikka Pulao', 'jp').dish;
  assert.ok(rice.isVegetarian && rice.ingredients.some((i) => /\brice\b/i.test(i)), rice.name);
  const dessert = route('in', 'Dry Fruits Meetha Paneer Paratha', 'jp').dish;
  assert.equal(dessert.course, 'Sweet & Bakery');
});

test('Poutine retains a fried potato base in the US, not just an unrelated fried protein', () => {
  const { dish: match } = route('ca', 'Quebecois Poutine', 'us');
  assert.ok(match.techniques.includes('Crisp-Fry') && match.ingredients.some((i) => ['potato', 'french fry'].includes(i)), match.name);
});

test('pizza retains a topped, cheesy flatbread in Mexico', () => {
  for (const [country, title] of [['it', 'Pizza Margherita'], ['us', 'Detroit-Style Square Pizza']]) {
    const { dish: match } = route(country, title, 'mx');
    assert.ok(match.ingredients.some((i) => /tortilla|crust/.test(i)), match.name);
    assert.ok(match.ingredients.some((i) => /cheese|mozzarella|cheddar/.test(i)), match.name);
    if (country === 'it') assert.ok(match.isVegetarian);
    else assert.ok(match.ingredients.includes('pork') && match.ingredients.includes('tomato'), match.name);
  }
});

test('topped flatbreads travel to savory pancakes rather than plain bread or unrelated pork dishes', () => {
  for (const [country, title] of [['it', 'Pizza Margherita'], ['us', 'Detroit-Style Square Pizza']]) {
    const { dish: match, relation } = route(country, title, 'jp');
    assert.match(match.name, /Okonomiyaki|Monjayaki/);
    assert.equal(relation.kinshipTier, country === 'it' ? 4 : 3);
    const origin = dish(country, title);
    const local = engine.flyDishToCountry(origin.id, 'jp', { limit: 5 });
    for (const item of [local.primary, ...local.alternates]) {
      if (item.kinshipTier < 4) assert.match(item.dish.name, /Okonomiyaki|Monjayaki/);
    }
  }
  const vegetarian = engine.flyDishToCountry(dish('it', 'Pizza Margherita').id, 'jp', { vegetarianOnly: true });
  assert.ok(vegetarian.primary);
  for (const item of [vegetarian.primary, ...vegetarian.alternates]) {
    assert.ok(item.dish.isVegetarian);
    assert.equal(item.kinshipTier, 4, `${item.dish.name} lacks a savory topping`);
  }
});

test('regional flatbreads retain vegetarian fillings where available', () => {
  const pancake = route('it', 'Pizza Margherita', 'cn').dish;
  assert.ok(pancake.isVegetarian && pancake.ingredients.includes('scallion'), pancake.name);
  const flatbread = route('it', 'Pizza Margherita', 'es').dish;
  assert.ok(flatbread.isVegetarian && flatbread.format === 'Flatbread & Pizza', flatbread.name);
});

test('Brazilian chocolate mousse retains both the chocolate and the whipped texture', () => {
  const { dish: match, relation } = route('fr', 'Chocolate Mousse', 'br');
  assert.ok(match.ingredients.includes('chocolate') && match.techniques.includes('Whip & Cream'));
  assert.ok(relation.kinshipTier <= 2);
  assert.match(relation.whatStays.join(' '), /chocolate/i);
  const confection = engine.getDishRelation(dish('fr', 'Chocolate Mousse').id, dish('br', 'Brigadeiro').id);
  assert.ok(confection.kinshipTier > 2, 'Chocolate alone is not equivalent preparation');
});

test('Singapore laksa keeps a seafood broth in Switzerland, not just a shared simmer', () => {
  for (const title of ['Singaporean Laksa', 'Singapore Katong Laksa']) {
    const origin = dish('sg', title);
    assert.ok(origin.ingredients.includes('rice noodle') && origin.ingredients.includes('coconut milk'));
    assert.ok(!origin.techniques.includes('Bake'));
    const { dish: match, relation } = route('sg', title, 'ch');
    assert.equal(match.format, 'Soup & Broth');
    assert.equal(match.base, 'Seafood');
    assert.ok(match.ingredients.includes('freshwater fish'));
    assert.match(relation.whatStays.join(' '), /seafood broth/i);
    assert.ok(relation.arriving.slice(0, 2).includes('freshwater fish'), 'Show the fish in the comparison card');
    assert.equal(relation.kinshipTier, 3, 'Different soup bases are a parallel, not an equivalent');
    const { alternates } = engine.flyDishToCountry(origin.id, 'ch', { limit: 3 });
    assert.ok(alternates.some(({ dish: d }) => d.format === 'Soup & Broth' &&
      d.ingredients.includes('pasta') && d.ingredients.includes('heavy cream')));
  }
});

test('scarce destinations retain a fresh course or a broth before unrelated cooked mains', () => {
  const salad = route('pe', 'Peruvian Ceviche', 'cv').dish;
  assert.equal(salad.craftId, 'fresh');
  assert.equal(salad.course, 'Fresh & Small Plate');
  const broth = route('jp', 'Tonkotsu Ramen', 'so').dish;
  assert.equal(broth.course, 'Bowl & Soup');
  assert.equal(broth.craftId, 'brothy');
});

test('same protein and generic preparation do not imply direct equivalence', () => {
  const rel = engine.getDishRelation(dish('de', 'Thüringer Rostbratwurst').id, dish('ru', 'St. Petersburg Pork Chops').id);
  assert.ok(rel.kinshipTier > 1);
  assert.doesNotMatch(rel.whatStays.join(' '), /grilled|roasted|braised/i);
});

test('vegetarian filters apply to every candidate across transforms, not just a vegetarian origin', () => {
  const origin = dish('in', 'Butter Chicken');
  for (const opts of [{ vegOnly: true }, { vegetarianOnly: true }]) {
    for (const result of [
      engine.flyDishToCountry(origin.id, 'jp', opts),
      engine.transformFromOrigin(origin.id, { targetCountryId: 'jp', ...opts }),
      engine.transformFromOrigin(origin.id, { plane: 'palate', dy: -0.8, ...opts }),
      engine.transformByCraftMatrix(origin.id, { craftId: 'simmer', targetMinutes: 40, ...opts }),
    ]) {
      assert.ok(result.primary);
      for (const item of [result.primary, ...result.alternates]) assert.ok(item.dish.isVegetarian, item.dish.name);
    }
  }
});

test('a single-dessert destination never substitutes a savory dish or the excluded origin', () => {
  const origin = dish('bd', 'Sylheti Rice Pudding');
  const result = engine.transformFromOrigin(origin.id, { targetCountryId: 'bd', vegetarianOnly: true });
  assert.equal(result.primary, null);
  assert.equal(result.relation, null);
  assert.deepEqual(result.alternates, []);
});
