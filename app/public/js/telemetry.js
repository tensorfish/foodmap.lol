// Shared by the browser and Worker. Only these explicit fields cross the wire.
export const ANALYTICS_VERSION = 'v16-atlas15';
const DISH_COUNT = 15_977; // Append-only atlas; worker tests check both sides of this bound.
const SOURCES = new Set(['typed', 'chip', 'place']);
const OUTCOMES = new Set(['selected', 'miss', 'abandoned', 'reformulated', 'browse', 'compare']);
const ACTIONS = new Set(['compare', 'accepted', 'good', 'bad', 'ingredients', 'country']);
const PLANES = new Set(['globe', 'palate', 'craft']);

export function cleanSearchText(value) {
  if (typeof value !== 'string') return '';
  const query = value.trim().replace(/\s+/g, ' ').toLowerCase();
  // Reject rather than truncate contact details, links, numbers and markup.
  if (query.length < 2 || query.length > 48 || !/^[\p{L}\p{M}'’& -]+$/u.test(query)) return '';
  // Also exclude explicit personal introductions and spelled-out contacts.
  // A valid private search is NOT necessarily safe for public display.
  if (/\b(?:my name is|my address|call me|contact me|email|e-mail|phone|password|at .+ dot)\b/u.test(query)) return '';
  return /\p{L}.*\p{L}/u.test(query) ? query : '';
}

export function searchOutcome({ version, query, count, rank, source, vegOnly, outcome }) {
  if (version !== ANALYTICS_VERSION || !SOURCES.has(source) || !OUTCOMES.has(outcome)) return null;
  if (typeof vegOnly !== 'boolean' || !Number.isInteger(count) || count < 0 || count > DISH_COUNT) return null;
  if (!Number.isInteger(rank) || rank < 0 || rank > count) return null;
  if (outcome === 'selected' && !rank) return null;
  if (outcome === 'miss' && count !== 0) return null;
  if (rank && (outcome === 'abandoned' || outcome === 'reformulated')) return null;
  const text = cleanSearchText(query);
  if (!text) return null;
  return { kind: 'search_outcome', version, query: text, count, rank, source, vegOnly, outcome };
}

function isDishId(id) {
  return Number.isInteger(id) && id >= 0 && id < DISH_COUNT;
}

export function matchResponse({ version, originId, dishId, action, plane }) {
  if (version !== ANALYTICS_VERSION || !ACTIONS.has(action) || !PLANES.has(plane)) return null;
  if (!isDishId(originId) || !isDishId(dishId) || originId === dishId) return null;
  return { kind: 'match_response', version, originId, dishId, action, plane };
}
