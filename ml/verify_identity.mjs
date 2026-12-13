import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { buildVariantIndex, variantId } from '../app/public/js/identity.js';
import { identityMapping, reconcileLinks } from './repair_identity.mjs';

const atlas = JSON.parse(await readFile(new URL('../app/public/model/atlas.json', import.meta.url), 'utf8'));
const manifest = JSON.parse(await readFile(new URL('catalog_identity.json', import.meta.url), 'utf8'));
const index = buildVariantIndex(atlas);

test('all public links survive dish and kitchen permutations independent of country ordering', () => {
  const kitchens = [...atlas.kitchens].reverse();
  const dishes = atlas.dishes.map(([name, k]) => [name, kitchens.length - 1 - k]).reverse();
  const reordered = buildVariantIndex({ countries: atlas.countries, kitchens, dishes });
  for (let row = 0; row < dishes.length; row++) {
    const id = index.idFor(row);
    assert.match(id, /^v1-[a-z]{2}-[a-z0-9_-]+$/);
    assert.equal(index.rowFor(id), row);
    assert.equal(reordered.rowFor(id), dishes.length - 1 - row);
  }
  assert.equal(index.idFor(-1), undefined);
  assert.equal(index.idFor('0'), undefined);
  assert.equal(index.rowFor('0'), undefined);
  assert.equal(index.rowFor('constructor'), undefined);
});

test('IDs preserve accents, punctuation and regional variations; true duplicates fail closed', () => {
  assert.equal(variantId('IN', 'Butter Chicken'), 'v1-in-butter-chicken');
  assert.equal(variantId('de', ' KÄSESPÄTZLE '), variantId('DE', 'Ka\u0308sespa\u0308tzle'));
  assert.notEqual(variantId('DE', 'Käsespätzle'), variantId('DE', 'Kasespatzle'));
  assert.notEqual(variantId('US', 'Hot Dog'), variantId('US', 'Hot-Dog'));
  assert.notEqual(variantId('US', 'Hot_2d_Dog'), variantId('US', 'Hot-Dog'));
  const kitchens = [{ iso2: 'IN' }, { iso2: 'BD' }];
  const dishes = [['Shorshe Ilish', 0], ['Shorshe Ilish', 1]];
  const regional = buildVariantIndex({ kitchens, dishes });
  assert.equal(regional.rowFor('v1-in-shorshe-ilish'), 0);
  assert.equal(regional.rowFor('v1-bd-shorshe-ilish'), 1);
  dishes.push(['Shorshe  ILISH', 0]);
  assert.throws(() => buildVariantIndex({ kitchens, dishes }), /Duplicate variant/);
});

test('tracked external joins resolve to the same full title and ISO, not the first QID hit', () => {
  const result = reconcileLinks(index, manifest);
  assert.deepEqual(JSON.parse(JSON.stringify(identityMapping(result))), manifest);
  for (const record of Object.values(result.links)) {
    const [name, kitchen] = atlas.dishes[record.dish_id];
    assert.equal(atlas.kitchens[kitchen].iso2, record.iso2);
    assert.equal(name, record.name);
    assert.ok(record.wc_name || /^Q\d+$/.test(record.qid));
  }
  const india = result.links['in::shorshe ilish'];
  const bangladesh = result.links['bd::shorshe ilish'];
  assert.equal(india.qid, 'Q19898437');
  assert.equal(bangladesh.qid, india.qid);
  assert.notEqual(india.dish_id, bangladesh.dish_id);
  for (const record of Object.values(result.quarantine)) {
    assert.equal(index.rowFor(variantId(record.iso2, record.name)), undefined);
    assert.ok(!('dish_id' in record) && !('variant_id' in record));
  }
});

test('stale offsets are replaced, not trusted; partial matches remain quarantined until an exact return', () => {
  const kitchens = [{ iso2: 'IN' }, { iso2: 'US' }];
  const dishes = [['Butter Chicken', 0], ['Cincinnati Chili Dogs', 1], ['Cincinnati Chili', 0]];
  const source = { stats: {}, links: {
    'in::butter chicken': { iso2: 'IN', name: 'Butter Chicken', qid: 'Q1322549', dish_id: 1 },
    'us::cincinnati chili': { iso2: 'US', name: 'Cincinnati Chili', qid: 'Q5120346', dish_id: 0 },
  } };
  const initial = buildVariantIndex({ kitchens, dishes });
  const result = reconcileLinks(initial, source);
  assert.equal(result.links['in::butter chicken'].dish_id, 0);
  assert.equal(result.links['us::cincinnati chili'], undefined);
  assert.deepEqual(result.quarantine['us::cincinnati chili'], {
    iso2: 'US', name: 'Cincinnati Chili', qid: 'Q5120346', reason: 'no_iso2_title_match',
  });
  assert.deepEqual(reconcileLinks(initial, result), result);
  dishes.push(['Cincinnati Chili', 1]);
  const restored = reconcileLinks(buildVariantIndex({ kitchens, dishes }), result);
  assert.equal(restored.links['us::cincinnati chili'].dish_id, 3);
  assert.equal(restored.stats.quarantined, 0);
});

test('inconsistent external keys and IDs cannot silently redirect an existing association', () => {
  const record = manifest.links['in::shorshe ilish'];
  assert.throws(() => reconcileLinks(index, {
    stats: {}, links: { 'bd::shorshe ilish': record },
  }), /Conflicting source identity/);
  assert.throws(() => reconcileLinks(index, {
    stats: {}, links: { 'in::shorshe ilish': { ...record, variant_id: 'v1-bd-shorshe-ilish' } },
  }), /Conflicting source identity/);
});
