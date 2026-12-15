import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { loadFlavorEngine } from '../app/public/model/flavorEngine.js';

const load = async path => JSON.parse(await readFile(new URL(path, import.meta.url)));
const report = await load('./street_food/coverage.json');
const engine = await loadFlavorEngine(fileURLToPath(new URL('../app/public/model/', import.meta.url)));
const search = (q, opts) => engine.searchCatalog(q, opts).hits.map(h => engine.getDish(h.id));
const all = search('street food');

test('the country directory, globe and country searches agree, including territories', () => {
  const countries = engine.getCountries();
  assert.equal(Object.keys(report).length, countries.length);
  const ids = new Set();
  for (const c of countries) {
    const matches = search(`street food in ${c.name}`);
    assert.ok(matches.length, `Missing street food for ${c.name}`);
    assert.deepEqual(new Set(matches.map(d => d.name)), new Set(report[c.id].dishes), c.name);
    for (const d of matches) {
      assert.equal(d.countryId, c.id);
      assert.equal(new URL(d.streetFood.source).protocol, 'https:');
      assert.ok(d.streetFood.place.trim());
      assert.ok(!ids.has(d.id));
      ids.add(d.id);
    }
  }
  assert.deepEqual(ids, new Set(all.map(d => d.id)));
});

test('street discovery keeps diet and geographical constraints; no unverified fallback', () => {
  for (const [q, continent] of [['African street food', 'africa'], ['street food South America', 'south_america']]) {
    const expected = all.filter(d => d.continent === continent && d.isVegetarian);
    assert.ok(expected.length);
    assert.deepEqual(new Set(search(q, { vegetarianOnly: true }).map(d => d.id)), new Set(expected.map(d => d.id)));
  }
  const malaysia = search('Malaysian hawker food');
  assert.ok(malaysia.some(d => d.name === 'Apam Balik'));
  assert.ok(malaysia.every(d => d.countryId === 'my'));
  assert.deepEqual(search('street food Malaysia', { countryId: 'pe' }), []);
  assert.deepEqual(search('street food Malaysia', { course: 'sweet' }).map(d => d.id).sort(),
    malaysia.filter(d => d.course === 'Sweet & Bakery').map(d => d.id).sort());
  assert.ok(search('street food Peru').some(d => d.name === 'Anticuchos'));
  assert.ok(search('street food Niger').some(d => d.name === 'Fari Masa'));
  assert.ok(search('street food Brazil').some(d => d.name === 'Acarajé'));
  assert.ok(search('Char Koay Teow Malaysia').some(d => d.name === 'Char Kway Teow'));
});
