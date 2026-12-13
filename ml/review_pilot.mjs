// Offline review queue. Never merge ingredients from different regional variants.
import { readFile } from 'node:fs/promises';
import { buildVariantIndex } from '../app/public/js/identity.js';

const load = async file => JSON.parse(await readFile(new URL(file, import.meta.url), 'utf8'));
const atlas = await load('../app/public/model/atlas.json');
const candidates = await load('./recipe_pilot/candidates.json');
const variants = buildVariantIndex(atlas);
const vocabulary = new Map();
for (const [id, term] of atlas.ingredients.entries()) {
  if (atlas.ingCounts[id]) vocabulary.set(term.toLowerCase(), id);
}
const regions = new Map(candidates.map(candidate => [candidate.country, []]));
for (const [row, dish] of atlas.dishes.entries()) {
  const region = regions.get(atlas.kitchens[dish[1]].iso2.toLowerCase());
  if (region) region.push({ row, name: dish[0], ingredients: new Set(dish[7]) });
}

for (const candidate of candidates) {
  const ids = new Set(), unmapped = [], aliases = [];
  for (const ingredient of candidate.ingredients) {
    const term = ingredient.name.trim().toLowerCase();
    const exact = vocabulary.get(term);
    const id = exact ?? atlas.synonyms[term];
    if (!Number.isInteger(id) || !atlas.ingCounts[id]) unmapped.push(term);
    else {
      ids.add(id);
      // Synonyms can be lossy (e.g. a specific fish mapped to white fish).
      if (exact === undefined) aliases.push([term, atlas.ingredients[id]]);
    }
  }
  const neighbors = [];
  const region = regions.get(candidate.country);
  if (!region.length) throw new Error(`Unknown region: ${candidate.country}`);
  for (const { row, name, ingredients } of region) {
    let shared = 0;
    for (const id of ingredients) if (ids.has(id)) shared++;
    const overlap = shared / (ids.size + ingredients.size - shared);
    const titleMatch = candidate.review.atlasMatches.includes(name);
    if (shared || titleMatch) {
      neighbors.push({ variant: variants.idFor(row), overlap, possibleClone: titleMatch || overlap >= 0.72 });
    }
  }
  neighbors.sort((a, b) => b.overlap - a.overlap);
  console.log(JSON.stringify({ candidate: candidate.id, source: candidate.source.url,
    review: candidate.review, activeIngredients: ids.size, insufficientEvidence: ids.size < 4,
    aliases, unmapped, nearest: neighbors.filter((n, i) => i < 2 || n.possibleClone) }));
}
