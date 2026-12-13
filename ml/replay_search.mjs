// Pipe the grouped query_daily export into stdin. Never print user-entered queries.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { loadFlavorEngine } from '../app/public/model/flavorEngine.js';

const rows = JSON.parse(readFileSync(0, 'utf8'));
if (!Array.isArray(rows) || !rows.length) throw new Error('Expected a nonempty array of grouped query rows');
const engine = await loadFlavorEngine(fileURLToPath(new URL('../app/public/model/', import.meta.url)));
const totals = { terms: 0, events: 0, recordedMisses: 0, nowWithHits: 0, stillEmpty: 0,
  alternativesOnly: 0, previouslySuccessfulNowEmpty: 0, successfulEventsNowEmpty: 0 };
const seen = new Set();
for (const { query, n, z } of rows) {
  if (typeof query !== 'string' || !query.trim() || seen.has(query) || !Number.isSafeInteger(n) ||
      !Number.isSafeInteger(z) || n < 1 || z < 0 || z > n) throw new Error(`Invalid grouped query at row ${totals.terms}`);
  seen.add(query);
  totals.terms++;
  totals.events += n;
  totals.recordedMisses += z;
  const result = engine.searchCatalog(query);
  if (result.hits.length) totals.nowWithHits += z;
  else {
    totals.stillEmpty += z;
    if (result.suggestions?.length) totals.alternativesOnly += z;
    if (n > z) totals.previouslySuccessfulNowEmpty++;
    totals.successfulEventsNowEmpty += n - z;
  }
}
console.log(JSON.stringify(totals));
