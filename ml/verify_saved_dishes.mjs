import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { buildVariantIndex } from '../app/public/js/identity.js';

const atlas = JSON.parse(await readFile(new URL('../app/public/model/atlas.json', import.meta.url)));

test('v1 saves and v16-atlas15 match responses still identify the same recipes', () => {
  // The shipped v15 browser stored raw row numbers, not stable IDs. Appending is safe.
  // Before reordering these rows, preserve the old row -> variant mapping for migration.
  const legacy = atlas.dishes.slice(0, 15209).map(([name, k]) => [atlas.kitchens[k].iso2, name]);
  assert.equal(createHash('sha256').update(JSON.stringify(legacy)).digest('hex'),
    'de8c0fc31ecb005df756c9538d1252b126dec481308e4fb4405fd58d5b47015e',
    'The published legacy row mapping changed; do not silently redirect saved dishes or historical ratings.');
});

test('a shared country variant survives catalog reordering and URL encoding', () => {
  const sameName = new Map();
  const before = buildVariantIndex(atlas);
  const after = buildVariantIndex({ ...atlas, dishes: atlas.dishes.toReversed() });
  for (const [i, [name]] of atlas.dishes.entries()) {
    const params = new URLSearchParams({dish: name, variant: before.idFor(i)});
    const parsed = new URL('https://foodmap.lol/?' + params).searchParams;
    const variant = parsed.get('variant');
    if (sameName.has(name)) assert.notEqual(sameName.get(name), variant);
    sameName.set(name, variant);
    assert.equal(after.rowFor(variant), atlas.dishes.length - i - 1);
  }
});
