import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { loadFlavorEngine } from '../../app/public/model/flavorEngine.js';
import { handleMcpRequest } from '../src/mcp.js';

const engine = await loadFlavorEngine(fileURLToPath(new URL('../../app/public/model', import.meta.url)));

async function callTool(name, args, expectError = false) {
  const request = new Request('http://localhost/mcp', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name, arguments: args } }),
  });
  const response = await handleMcpRequest(request, { __TEST_ENGINE: engine });
  const { result, error } = await response.json();
  assert.ifError(error);
  assert.equal(Boolean(result.isError), expectError, result.content[0].text);
  return result;
}

for (const [tool, args] of [
  ['translate_dish_to_country', { dishName: 'Palak Paneer', targetCountry: 'Japan' }],
  ['translate_dish_to_country', { dishName: 'Pizza Margherita', targetCountry: 'France' }],
  ['shift_dish_flavor', { dishName: 'Pad Thai', direction: 'spicier' }],
  ['shift_dish_cooking_method', { dishName: 'Butter Chicken', method: 'skillet', targetMinutes: 15 }],
]) {
  test(`${tool} only recommends vegetarian matches for ${args.dishName}`, async () => {
    const { structuredContent: { matches, exploreUrl } } = await callTool(tool, { ...args, vegetarianOnly: true, limit: 8 });
    assert.equal(new URL(exploreUrl).searchParams.get('veg'), '1');
    assert.ok(matches.length > 0);
    for (const match of matches) {
      assert.equal(match.vegetarian, true, match.name);
      assert.ok(!match.ingredients.includes('anchovy'), match.name);
      const params = new URL(match.url).searchParams;
      assert.equal(params.get('veg'), '1');
      assert.equal(engine.variants.rowFor(params.get('variant')), match.id);
    }
  });
}

test('MCP reports an empty vegetarian route rather than relaxing diet or course', async () => {
  // This is the only savory vegetarian dish in its country; a dish cannot be its own twin.
  const result = await callTool('translate_dish_to_country', {
    dishName: 'Icelandic Roasted Root & Skyr Herb Salad', originCountry: 'Iceland',
    targetCountry: 'Iceland', vegetarianOnly: true,
  });
  assert.deepEqual(result.structuredContent.matches, []);
  assert.match(result.content[0].text, /No vegetarian matches found in Iceland/);
});

test('a country and course with no vegetarian dishes do not fall back to dessert or meat', async () => {
  const result = await callTool('explore_country_cuisine', {
    country: 'Iceland', course: 'main', vegetarianOnly: true,
  });
  assert.equal(result.structuredContent.totalMatching, 0);
  assert.deepEqual(result.structuredContent.dishes, []);
  assert.match(result.content[0].text, /No vegetarian dishes found in Iceland for Savory Main/);
});

test('vegan country browsing keeps course, counts before paging and excludes dairy', async () => {
  const result = await callTool('explore_country_cuisine', {
    country: 'India', course: 'main', veganOnly: true, limit: 1,
  });
  const { totalMatching, dishes } = result.structuredContent;
  assert.ok(totalMatching > 1);
  assert.equal(dishes.length, 1);
  assert.ok(['Masala Dosa', 'Pani Puri', 'Sambar', 'Aloo Gobi'].includes(dishes[0].name));
  assert.match(result.content[0].text, /Recipes vary/);
  assert.ok(result.content[0].text.includes(dishes[0].url));
  assert.doesNotMatch(result.content[0].text, /\/cuisine\//);
  const desserts = await callTool('explore_country_cuisine', {
    country: 'India', course: 'dessert', veganOnly: true,
  });
  assert.deepEqual(desserts.structuredContent.dishes, []);
  assert.match(desserts.content[0].text, /No vegan dishes found in India for Sweet & Bakery/);
});

test('invalid diet or country filters never return unrestricted results', async () => {
  for (const args of [{ vegan: true }, { vegetarian: true }, { veganOnly: 'false' }, { vegetarianOnly: null }, { country: '???', veganOnly: true }]) {
    const result = await callTool('search_dishes', { query: 'rice', ...args }, true);
    assert.equal(result.structuredContent, undefined);
    assert.match(result.content[0].text, /Unknown argument|must be a boolean|Unknown country/);
  }
});

test('vegetarian searches exclude chicken recipes without hiding a meatless namesake', async () => {
  const result = await callTool('search_dishes', { query: 'chicken', vegetarianOnly: true });
  assert.ok(result.structuredContent.dishes.some(d => d.name === 'Meatless Chicken Fried Steak'));
  for (const dish of result.structuredContent.dishes) {
    assert.equal(dish.vegetarian, true);
    assert.ok(!dish.ingredients.includes('chicken'));
  }
  const empty = await callTool('search_dishes', { query: 'chicken', country: 'India', vegetarianOnly: true });
  assert.deepEqual(empty.structuredContent.dishes, []);
  assert.match(empty.content[0].text, /No vegetarian dishes matched "chicken" in India/);
});

test('vegan search respects both typed and explicit filters when no eligible recipe exists', async () => {
  for (const args of [{ query: 'vegan paneer' }, { query: 'paneer', veganOnly: true, vegetarianOnly: true }]) {
    const result = await callTool('search_dishes', { country: 'India', ...args });
    assert.deepEqual(result.structuredContent.dishes, []);
    assert.match(result.content[0].text, /No vegan dishes matched .* in India/);
  }
});

test('reviewed coconut milk dessert stays discoverable with either vegan filter', async () => {
  for (const args of [{ query: 'vegan rice' }, { query: 'rice', veganOnly: true }]) {
    const result = await callTool('search_dishes', { country: 'Thailand', limit: 1, ...args });
    assert.equal(result.structuredContent.dishes[0].name, 'Mango Sticky Rice');
    assert.match(result.content[0].text, /Recipes vary/);
  }
});

for (const [tool, args, expected] of [
  ['translate_dish_to_country', { dishName: 'Gulab Jamun', targetCountry: 'Thailand' }, 'Mango Sticky Rice'],
  ['shift_dish_flavor', { dishName: 'Butter Chicken', direction: 'spicier' }, 'Aloo Gobi'],
  ['shift_dish_cooking_method', { dishName: 'Baba Ganoush', method: 'fresh' }, 'Gazpacho'],
]) {
  test(`${tool} finds a reviewed vegan candidate beyond the first vegetarian match`, async () => {
    const result = await callTool(tool, { ...args, veganOnly: true, limit: 1 });
    const { matches, exploreUrl, dietNote } = result.structuredContent;
    assert.deepEqual(matches.map(m => m.name), [expected]);
    assert.equal(matches[0].rank, 1);
    assert.equal(exploreUrl, matches[0].url);
    assert.equal(new URL(exploreUrl).searchParams.get('dish'), expected);
    assert.match(dietNote, /listed ingredients/);
  });
}

test('empty vegan transformations never link to an unfiltered alternative', async () => {
  for (const [tool, args] of [
    ['translate_dish_to_country', { targetCountry: 'Japan' }],
    ['shift_dish_flavor', { direction: 'spicier' }],
    ['shift_dish_cooking_method', { method: 'fresh' }],
  ]) {
    const result = await callTool(tool, { dishName: 'Palak Paneer', veganOnly: true, ...args });
    assert.deepEqual(result.structuredContent.matches, []);
    assert.equal(result.structuredContent.exploreUrl, null);
    assert.match(result.structuredContent.summary, /No vegan/);
    assert.match(result.content[0].text, /No vegan/);
    assert.doesNotMatch(result.content[0].text, /https?:\/\//);
  }
});
