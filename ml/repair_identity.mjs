// node ml/repair_identity.mjs [--apply]
// The tracked projection contains only the join, never offsets or imported text.
// When present, also reconcile the full local V15 round-4 export in place.
import { readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { buildVariantIndex, variantId } from '../app/public/js/identity.js';

const atlasPath = new URL('../app/public/model/atlas.json', import.meta.url);
const mapPath = new URL('catalog_identity.json', import.meta.url);
const rawPath = new URL('external_sources/catalog_wikidata_links.json', import.meta.url);

export function reconcileLinks(index, source) {
  const links = {};
  const quarantine = {};
  const stats = {
    wd_filtered_non_dish_or_generic: source.stats.wd_filtered_non_dish_or_generic,
    linked_wikidata: 0, linked_wikidata_iso2_exact: 0, linked_total_unique: 0,
    linked_worldcuisines: 0, quarantined: 0,
  };
  const seen = new Set();
  // Source keys are lossy (e.g. accents stripped). Only join the actual
  // ISO and title, including records quarantined on a previous run.
  const keys = Object.keys(source.links).concat(Object.keys(source.quarantine ?? {})).sort();
  for (const key of keys) {
    const { dish_id, variant_id, reason, ...entry } = source.links[key] ?? source.quarantine[key];
    const id = variantId(entry.iso2, entry.name);
    if (!key.startsWith(`${entry.iso2.toLowerCase()}::`) || (variant_id && variant_id !== id)) {
      throw new Error(`Conflicting source identity: ${key}`);
    }
    if (seen.has(id)) throw new Error(`Duplicate external mapping: ${id}`);
    seen.add(id);
    const row = index.rowFor(id);
    if (row === undefined) {
      quarantine[key] = { ...entry, reason: 'no_iso2_title_match' };
      stats.quarantined++;
      continue;
    }
    links[key] = { dish_id: row, variant_id: id, ...entry };
    stats.linked_total_unique++;
    if (entry.qid) stats.linked_wikidata++;
    if (entry.iso2_match) stats.linked_wikidata_iso2_exact++;
    if (entry.wc_name) stats.linked_worldcuisines++;
  }
  return { ...source, stats, links, quarantine };
}

export function identityMapping({ license, stats, links, quarantine }) {
  function project(records) {
    return Object.fromEntries(Object.entries(records).map(([key, record]) => {
      const { iso2, name, variant_id, qid, iso2_match, wc_name, reason } = record;
      return [key, { iso2, name, variant_id, qid, iso2_match, wc_name, reason }];
    }));
  }
  return {
    license,
    sources: [
      'https://www.wikidata.org/wiki/Wikidata:Licensing',
      'https://huggingface.co/datasets/worldcuisines/food-kb-v1.1',
    ],
    changes: 'WorldCuisines names and Wikidata IDs linked to Foodmap variants; unmatched titles separated for review.',
    stats, links: project(links), quarantine: project(quarantine),
  };
}

async function optionalText(path) {
  try {
    return await readFile(path, 'utf8');
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
    return null;
  }
}

async function main() {
  const apply = process.argv.includes('--apply');
  const atlas = JSON.parse(await readFile(atlasPath, 'utf8'));
  const raw = await optionalText(rawPath);
  const tracked = await optionalText(mapPath);
  if (!raw && !tracked) throw new Error('Missing catalog identity mapping and round-4 export');
  const source = JSON.parse(raw ?? tracked);
  const result = reconcileLinks(buildVariantIndex(atlas), source);
  // A fresh round-4 export can omit deleted dishes altogether. Never let a
  // partial export silently erase either historical evidence or quarantines.
  if (raw && tracked && apply) {
    const previous = JSON.parse(tracked);
    for (const records of [previous.links, previous.quarantine]) {
      for (const key in records) {
        const entry = result.links[key] ?? result.quarantine[key];
        if (!entry || (records[key].qid && !entry.qid) || (records[key].wc_name && !entry.wc_name)) {
          throw new Error(`Round-4 export would drop source evidence for ${key}`);
        }
      }
    }
  }
  let offsetsToRepair = 0;
  if (raw) {
    for (const key in result.links) {
      if (source.links[key]?.dish_id !== result.links[key].dish_id) offsetsToRepair++;
    }
  }
  console.log(result.stats, raw ? { offsetsToRepair } : 'tracked mapping only');
  async function sync(path, previous, updated) {
    if (previous === updated) return;
    if (!apply) throw new Error(`Stale ${path.pathname}; run node ml/repair_identity.mjs --apply`);
    await writeFile(path, updated);
  }
  await sync(mapPath, tracked, JSON.stringify(identityMapping(result), null, 2) + '\n');
  if (raw) await sync(rawPath, raw, JSON.stringify(result));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await main();
