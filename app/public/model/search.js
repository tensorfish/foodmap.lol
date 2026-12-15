// The same ranked IDs drive autocomplete, country drawers, map counts and MCP.
// Ingredient families are directional: searching rice shouldn't imply rice vinegar.
const families = {
  chocolate: /chocolate$|^cocoa$/,
  cheese: /\bcheese\b|^(cheddar|mozzarella|feta|paneer|parmesan|ricotta|gouda|halloumi|gruyere|mascarpone|provolone|pecorino|brie|queso fresco)$/,
  rice: /\brice$/,
  noodle: /\bnoodle$|^(udon|soba|vermicelli|ramen)$/,
  pasta: /^(pasta|spaghetti|macaroni|penne|fettuccine|linguine|rigatoni|lasagna|tagliatelle|ravioli|fusilli|tortellini)$/,
  chili: /\bchili\b|^(jalapeno|chipotle|habanero|cayenne pepper)$/,
  lentil: /\b(lentil|dal)$/,
  bean: /\bbean$/,
  bread: /\bbread$|^(baguette|pita|naan|flatbread|brioche|sourdough)$/,
  coconut: /^coconut$|^(dried|flaked) coconut$|^coconut (milk|cream|water)$/,
  seafood: /\b(fish|shrimp|prawn|crab|squid|scallop|clam|salmon|tuna|lobster|mussel|oyster|octopus|cod|trout|sardine|seafood)$/,
  fish: /fish$|^(salmon|tuna|cod|trout|sardine|snapper|anchovy|mackerel|halibut|tilapia)$/,
};
const familyNames = new Map(Object.entries({ cocoa: 'chocolate', cacao: 'chocolate', chocolates: 'chocolate', noodles: 'noodle', beans: 'bean', lentils: 'lentil', cheeses: 'cheese', breads: 'bread', chilies: 'chili', chilli: 'chili' }));
// The legacy ingredient vocabulary also maps named dishes and specific cuts
// to parent staples. A title like "plov" must not match every use of rice.
const broadParents = new Set(['rice', 'pasta', 'rice noodle', 'bread', 'white fish', 'beef', 'ground beef', 'chicken', 'pork', 'cornmeal']);
const stop = new Set(['a', 'an', 'the', 'of', 'with', 'in', 'and', 'style', 'classic', 'food', 'vegan', 'vegetarian']);
const titleScore = 96;
const adjectives = { japanese: 'jp', italian: 'it', mexican: 'mx', brazilian: 'br', indian: 'in', french: 'fr', korean: 'kr', american: 'us', british: 'gb', german: 'de', chinese: 'cn', spanish: 'es', thai: 'th', turkish: 'tr', vietnamese: 'vn', australian: 'au', canadian: 'ca', greek: 'gr' };
// Only recipes whose listed ingredients and description have been reviewed.
// Not inferred from vegetarian=true: stocks, dairy, eggs and honey are common.
const plantRecipes = [
  'v1-in-masala-dosa', 'v1-in-pani-puri', 'v1-in-sambar', 'v1-in-aloo-gobi', 'v1-th-mango-sticky-rice',
  'v1-tr-hummus', 'v1-lb-tabbouleh', 'v1-lb-mujaddara', 'v1-lb-baba-ganoush', 'v1-es-gazpacho',
  'v1-es-patatas-bravas', 'v1-et-injera', 'v1-ke-kachumbari', 'v1-cu-tostones',
];
const context = new Map([['comfort', 6], ['breakfast', 4], ['street', 2], ['festive', 1], ['chilled', 9], ['fermented', 18], ['refreshing', 7]]);

export function createSearch({ atlas, variants, clean, words, popularity, kitchenText, leafDishes, dishKit, dishVeg, dishIsSweet, dishFmt, dishArch, dishCraft, features, normalize, distance, similarity, translate }) {
  const { dishes, ingredients, kitchens, countries } = atlas;
  const plantRows = new Set(plantRecipes.map(variants.rowFor));
  const street = atlas.streetFood || {};
  const streetAliases = new Map();
  for (const [id, info] of Object.entries(street)) {
    for (const alias of info.aliases || []) {
      const text = normalize(alias);
      if (text) add(streetAliases, text, Number(id));
    }
  }
  const areas = new Map([
    ['africa', 'africa'], ['african', 'africa'], ['asia', 'asia'], ['asian', 'asia'],
    ['south america', 'south_america'], ['south american', 'south_america'],
    ['north america', 'north_america'], ['caribbean and central america', 'caribbean_central'],
    ['europe', 'europe'], ['european', 'europe'], ['oceania', 'oceania'],
    ['middle east', 'middle_east'], ['middle eastern', 'middle_east'],
  ]);
  const { flavors, dishContext, ctxDim, dishLineage } = features;
  const n = dishes.length;
  const titles = new Map(), names = new Set(clean), aliases = new Map(), countryNames = new Map();
  const postings = ingredients.map(() => []);
  const compact = new Map();
  function add(index, key, id) {
    let ids = index.get(key);
    if (!ids) index.set(key, ids = []);
    if (ids.at(-1) !== id) ids.push(id);
  }
  for (let i = 0; i < n; i++) {
    for (const w of words[i]) add(titles, w, i);
    if (words[i].length > 1) {
      add(compact, clean[i].replaceAll(' ', ''), i);
      if (words[i].length > 2) add(compact, words[i].slice(-2).join(''), i);
    }
    for (const id of dishes[i][7]) postings[id].push(i);
  }
  const ingredientIds = new Map();
  ingredients.forEach((name, id) => {
    if (!postings[id].length) return;
    ingredientIds.set(normalize(name), id);
    for (const [family, pattern] of Object.entries(families)) if (pattern.test(name)) add(aliases, family, id);
  });
  for (const [name, id] of Object.entries(atlas.synonyms || {})) {
    if (!postings[id]?.length) continue;
    const key = normalize(name) || name.toLowerCase();
    if (titles.has(key) && broadParents.has(ingredients[id])) continue;
    if (!ingredientIds.has(key) && !names.has(key)) ingredientIds.set(key, id);
  }
  for (const c of countries) {
    countryNames.set(normalize(c.name), c.id);
    if (c.code) countryNames.set(c.code.toLowerCase(), c.id);
    if (c.iso2) countryNames.set(c.iso2.toLowerCase(), c.id);
  }
  const streetRegions = new Map(Object.entries(atlas.streetRegions || {}).map(([name, id]) => [normalize(name), id]));
  const countryId = kitchens.map(k => k.countryId || k.id);
  const countryWords = kitchenText.map(s => s.split(' '));
  const scores = new Float32Array(n), best = new Float32Array(n), counts = new Uint16Array(n);
  const touched = new Int32Array(n), reasons = new Array(n);
  let used = 0;
  function mark(i, score, reason) {
    if (score <= best[i]) return;
    if (!best[i]) touched[used++] = i;
    best[i] = score;
    if (reason || !counts[i]) reasons[i] = reason;
  }
  function concept(term, i) {
    if (context.has(term)) return dishContext?.[i * ctxDim + context.get(term)] || 0;
    switch (term) {
      case 'spicy': return flavors[i * 6 + 1];
      case 'creamy': return flavors[i * 6];
      case 'crispy': case 'crisp': return dishCraft[i] === 3 ? 1 : 0;
      case 'curry': return dishFmt[i] === 0 ? 1 : 0;
      case 'noodle': case 'noodles': return dishFmt[i] === 2 ? 1 : 0;
      case 'dumpling': case 'dumplings': return dishFmt[i] === 6 ? 1 : 0;
      case 'cutlet': return dishArch[i] === 9 ? 1 : 0;
      case 'bowl': return dishFmt[i] === 3 || dishFmt[i] === 1 ? 1 : 0;
      default: return 0;
    }
  }
  function knownIngredient(term) {
    return ingredientIds.has(term) || aliases.has(familyNames.get(term) || term);
  }
  function matchTerm(term, multi, fuzzy) {
    const family = familyNames.get(term) || term;
    const primary = ingredientIds.get(term);
    const related = aliases.get(family);
    // A filter can empty a valid ingredient query. That isn't a typo:
    // do not turn chicken into chickpea or beef into beet.
    const correctSpelling = fuzzy && primary === undefined && !related;
    const exact = titles.get(term);
    if (exact) for (const i of exact) mark(i, titleScore, '');
    if (term.length >= 2 || multi) {
      for (const [w, ids] of titles) {
        if (w === term) continue;
        if (w.startsWith(term) && (!related || w === term + 's' || !exact)) {
          for (const i of ids) mark(i, w === term + 's' ? 87 : 60, '');
        } else if (correctSpelling && term.length >= 4 && (!multi || w[0] === term[0])) {
          const max = term.length >= 7 ? 2 : 1;
          if (Math.abs(term.length - w.length) > max) continue;
          const d = distance(term, w, max);
          if (d <= max && d * 3 < term.length) {
            for (const i of ids) mark(i, 50 - 8 * d, 'Similar spelling');
          }
        }
      }
    }
    if (term.length >= 5 && compact.has(term)) for (const i of compact.get(term)) mark(i, 94, '');
    // A missing space in an unfinished two-word title (e.g. "meatpi").
    if (correctSpelling && !multi && term.length >= 5 && !exact) {
      for (let split = 3; split <= term.length - 2; split++) {
        const first = term.slice(0, split);
        const ids = titles.get(first);
        if (!ids) continue;
        const next = term.slice(split);
        for (const i of ids) {
          const pos = words[i].indexOf(first);
          if (words[i][pos + 1]?.startsWith(next)) mark(i, 60, '');
        }
      }
    }
    if (!multi && term.length >= 2 && !related && primary === undefined && !exact) {
      for (let k = 0; k < kitchens.length; k++) {
        if (countryWords[k].some(w => w.startsWith(term))) for (const i of leafDishes[k]) mark(i, 38, '');
      }
    }
    function ingredient(id) {
      const name = ingredients[id];
      for (const i of postings[id]) {
        // Early ingredients and named ingredients carry more evidence than a garnish.
        const pos = dishes[i][7].indexOf(id);
        const described = dishes[i][6].toLowerCase().includes(name);
        const role = described ? 86 : pos < 3 ? 76 : 63;
        mark(i, role + (id === primary ? 3 : 0), `Contains ${name}`);
      }
    }
    if (primary !== undefined) ingredient(primary);
    if (related) for (const id of related) if (id !== primary) ingredient(id);
    if (context.has(term) || /^(spicy|creamy|crispy|crisp|curry|noodles?|dumplings?|cutlet|bowl)$/.test(term)) {
      for (let i = 0; i < n; i++) {
        const weight = concept(term, i);
        if (weight >= 0.62) mark(i, 42 + weight * 14, `Related · ${term}`);
      }
    }
  }
  // Accept an alternate spelling only when another local dish with the same
  // title word uses it in its description, with the same consonant sequence.
  function localSpelling(i, term, terms) {
    for (const word of words[i]) {
      if (word[0] !== term[0] || terms.includes(word)) continue;
      const stem = word.replace(/[aeiou]/g, '');
      if (stem.length < 4 || !stem.startsWith(term.replace(/[aeiou]/g, ''))) continue;
      const pattern = new RegExp(`\\b${term}[a-z]*`, 'gi');
      for (const j of titles.get(word)) {
        if (j === i || dishKit[i] !== dishKit[j]) continue;
        for (const [match] of dishes[j][6].matchAll(pattern)) {
          if (match.toLowerCase().replace(/[aeiou]/g, '') === stem) return true;
        }
      }
    }
    return false;
  }
  // A regional suffix can describe a format named in the candidate's title.
  // Require two other local titles with that suffix whose blurbs name the format.
  function localFormat(i, suffix) {
    const format = words[i].find(w => /^(bowl|curry|noodles?|dumplings?|cutlet)$/.test(w));
    if (!format) return;
    const evidence = new RegExp(`\\b${format}\\b`, 'i');
    let support = 0;
    for (const j of leafDishes[dishKit[i]]) {
      if (j !== i && words[j].at(-1)?.startsWith(suffix) && evidence.test(dishes[j][6]) && ++support === 2) return format;
    }
  }
  // Greedily diversify the visible head, without changing the set, exact hits or tail order.
  function diversify(hits) {
    const seen = new Map(), duplicates = new Map();
    const end = Math.min(hits.length, 100);
    for (let i = 0; i < Math.min(18, end); i++) {
      let winner = i, high = -Infinity;
      for (let j = i; j < end; j++) {
        const h = hits[j];
        const score = h.score - (seen.get(h.countryId) || 0) * 8 - (duplicates.get(h.group) || 0) * 12;
        if (score > high) { high = score; winner = j; }
      }
      const h = hits[winner];
      for (let j = winner; j > i; j--) hits[j] = hits[j - 1];
      hits[i] = h;
      seen.set(h.countryId, (seen.get(h.countryId) || 0) + 1);
      duplicates.set(h.group, (duplicates.get(h.group) || 0) + 1);
    }
  }
  function search(raw, opts = {}) {
    const q = String(raw || '').trim().toLowerCase().slice(0, 120);
    const folded = normalize(q);
    // Resolve dietary constraints before parsing a country or multiword ingredient.
    // Preserve a full catalog title such as "Vegetarian Mapo Tofu".
    const vegan = opts.veganOnly || /\bvegan\b/.test(folded);
    const vegetarian = /\bvegetarian\b/.test(folded);
    const veg = opts.vegetarianOnly || vegan || vegetarian;
    const streetPattern = /\b(?:street ?foods?|hawkers?(?: food)?|night market(?: food)?|street snacks?)\b/;
    const vendor = streetPattern.test(folded);
    let query = veg && !names.has(folded)
      ? folded.replace(/\b(?:vegan|vegetarian|dishes|recipes?)\b/g, '').replace(/ +/g, ' ').trim() : folded;
    let area;
    if (vendor) {
      query = query.replace(streetPattern, '').replace(/ +/g, ' ').trim().replace(/^in /, '');
      area = areas.get(query);
      if (area) query = '';
    }
    const like = /^(?:something )?(?:like|similar to) (.+)$/.exec(query);
    let text = like ? like[1] : query;
    let scope = vendor ? countryNames.get(text) || streetRegions.get(text) : names.has(text) ? undefined : countryNames.get(text);
    if (scope) text = '';
    else if (text.includes(' ') && !names.has(text)) {
      for (const [name, id] of countryNames) {
        if (name.length < 4) continue;
        if (text.endsWith(' ' + name)) { scope = id; text = text.slice(0, -name.length - 1); break; }
        if (text.startsWith(name + ' ')) { scope = id; text = text.slice(name.length + 1); break; }
      }
    }
    const parts = text.split(' ');
    const titlePhrase = () => titles.get(parts[0])?.some(i => clean[i].startsWith(text) || clean[i].includes(' ' + text));
    const adjective = Object.hasOwn(adjectives, parts[0]) ? adjectives[parts[0]] : vendor && streetRegions.get(parts[0]);
    if (!scope && adjective && (parts.length === 1 || !titlePhrase())) {
      scope = adjective;
      parts.shift();
      text = parts.join(' ');
    }
    const allowed = i => (!opts.kitchenId || kitchens[dishKit[i]].id === opts.kitchenId) && (!scope || countryId[dishKit[i]] === scope)
      && (!opts.countryId || countryId[dishKit[i]] === opts.countryId)
      && (!vendor || (street[i] && (!area || kitchens[dishKit[i]].continent === area)))
      && (!veg || dishVeg[i]) && (!vegan || plantRows.has(i))
      && (!opts.course || (opts.course === 'sweet') === Boolean(dishIsSweet[i]));
    const result = { hits: [], countryId: scope, vegan, streetFood: vendor };
    if (q && !folded && !ingredientIds.has(q)) return result;
    function parallels() {
      const seed = search(text, { vegetarianOnly: veg, veganOnly: vegan, literal: true }).hits[0];
      if (!seed || seed.countryId === scope) return [];
      const route = translate(seed.id, scope, { vegetarianOnly: veg, limit: 5 });
      if (!route.primary) return [];
      return [route.primary, ...route.alternates]
        .filter(m => m.kinshipTier < 4 && allowed(m.dish.id))
        .map(m => ({ id: m.dish.id, countryId: scope, reason: `Local alternative to ${dishes[seed.id][0]}` }));
    }
    if (like) {
      if (scope) {
        if (text) result.hits = parallels();
        return result;
      }
      const anchor = search(text, { vegetarianOnly: veg, veganOnly: vegan }).hits[0];
      if (!anchor) return result;
      const a = anchor.id;
      for (let i = 0; i < n; i++) {
        if (!allowed(i) || i === a || dishIsSweet[a] !== dishIsSweet[i]) continue;
        const shared = dishLineage && dishLineage[a] !== 255 && dishLineage[i] === dishLineage[a];
        const sim = similarity(a, i);
        if (sim < 0.58 || (!shared && dishArch[i] !== dishArch[a] && dishFmt[i] !== dishFmt[a])) continue;
        result.hits.push({ id: i, countryId: countryId[dishKit[i]], score: sim * 100 + (shared ? 12 : 0), group: clean[i], reason: `Similar to ${dishes[a][0]}` });
      }
      result.hits.sort((a, b) => b.score - a.score);
      diversify(result.hits);
      return result;
    }
    const ingredient = folded ? text : q;
    const whole = ingredientIds.has(ingredient) && !titles.has(text) && !names.has(text);
    let terms = whole ? [ingredient] : parts.filter(t => t && !stop.has(t));
    if (!terms.length && !scope && !vegan && !vegetarian && text) terms = parts;
    if (terms.length > 16) return result;
    const chocolate = terms.some(t => (familyNames.get(t) || t) === 'chocolate');
    const run = fuzzy => {
      counts.fill(0); scores.fill(0);
      for (const term of terms) {
        matchTerm(term, terms.length > 1, fuzzy);
        for (let p = 0; p < used; p++) {
          const i = touched[p];
          counts[i]++;
          scores[i] += best[i];
          best[i] = 0;
        }
        used = 0;
      }
      for (let i = 0; i < n; i++) {
        if (counts[i] !== terms.length) {
          // Recover one missing word only when every other term is a literal
          // title token. An explicit ingredient must never be weakened.
          if (!fuzzy || terms.length < 2 || counts[i] !== terms.length - 1 || scores[i] !== titleScore * counts[i] || !allowed(i)) continue;
          const term = terms.find(w => !words[i].includes(w));
          if (term.length < 2 || knownIngredient(term)) continue;
          if (localSpelling(i, term, terms)) reasons[i] = 'Similar spelling';
          else {
            const format = term.length >= 3 && titles.has(term) && localFormat(i, term);
            if (!format) continue;
            reasons[i] = `Related · ${format}`;
          }
          scores[i] += 40;
        } else if (!allowed(i)) continue;
        const name = clean[i], exact = text === name;
        const named = text && (name.startsWith(text + ' ') || name.endsWith(' ' + text));
        const head = words[i].at(-1);
        let score = scores[i] / (terms.length || 1) + popularity[i];
        if (exact) score += dishes[i][0].toLowerCase() === q ? 180 : 150;
        else if (named) score += 6;
        else if (terms.length > 1 && (name.startsWith(text) || name.includes(' ' + text))) score += 12;
        else if (terms.length && name.startsWith(text)) score += 4;
        if (chocolate) {
          if (!dishIsSweet[i]) score -= 30;
          else if (dishLineage && atlas.lineages[dishLineage[i]] === 'chocolate_dark_cake') {
            // Make room for a defining ingredient hidden behind a regional dish name.
            score += 11;
            if (reasons[i]?.startsWith('Contains') && /chocolat|cocoa|cacao/i.test(dishes[i][6])) score += 10;
          }
        }
        result.hits.push({ id: i, score, countryId: countryId[dishKit[i]], group: terms.includes(head) ? name : head, reason: exact || !terms.length ? '' : reasons[i] });
      }
    };
    run(false);
    if (text && streetAliases.has(text) && !opts.literal) {
      for (const id of streetAliases.get(text)) {
        if (!allowed(id)) continue;
        const match = result.hits.find(h => h.id === id);
        if (match) match.score = Math.max(150, match.score);
        else result.hits.push({ id, countryId: countryId[dishKit[id]], score: 150, group: clean[id], reason: `Also called ${text}` });
      }
    }
    if (!vendor && !result.hits.length && scope && text && !opts.literal && !vegan && !names.has(folded)) {
      result.suggestions = parallels();
      if (result.suggestions.length) return result;
    }
    if (!opts.literal && !result.hits.length && terms.some(t => t.length >= 4) && !terms.every(knownIngredient)) run(true);
    if (!vendor && !opts.literal && !result.hits.length && terms.length > 1 && !scope && text.length <= 28 && !vegan && !vegetarian && !terms.some(knownIngredient)) {
      // Joining and correcting a phrase must not discard a whole word (e.g. “pizza ne”).
      const joined = terms.join('');
      if (titles.has(joined) || compact.has(joined) || (terms.every(t => t.length >= 3) && !titles.has(terms[0]))) {
        return search(joined, opts);
      }
    }
    // Use the strongest name matches as a local text-to-dish prototype. Never
    // introduce an embedding-only neighbor into a literal ingredient result set.
    if (terms.length && result.hits.length > 1) {
      const seeds = [];
      for (const h of result.hits) {
        if (words[h.id].includes(terms[0]) && scores[h.id] >= 85 * terms.length) seeds.push(h.id);
        if (seeds.length === 6) break;
      }
      if (seeds.length) for (const h of result.hits) {
        let sum = 0;
        for (const id of seeds) sum += similarity(id, h.id);
        h.score += 6 * sum / seeds.length;
      }
    }
    result.hits.sort((a, b) => b.score - a.score);
    if (vendor) for (const h of result.hits) h.reason = `Street food · ${street[h.id].place}`;
    if (!opts.kitchenId && !scope && (terms.length || vendor)) diversify(result.hits);
    return result;
  }
  return search;
}
