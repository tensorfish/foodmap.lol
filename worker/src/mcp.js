/**
 * Foodmap.lol Remote Streamable HTTP MCP Server (ChatGPT Apps SDK + Meta Muse + Claude/Cursor)
 * Zero-dependency JSON-RPC 2.0 implementation backed directly by FlavorNet V15.
 *
 * Mounts on:
 *   - POST /mcp  (and /api/mcp)  -> JSON-RPC 2.0 Streamable HTTP MCP
 *   - GET  /mcp  (and /api/mcp)  -> Server capability/discovery metadata JSON
 *   - DELETE /mcp                -> Stateless session close (204)
 *   - /.well-known/oauth-*       -> Clean 404 JSON (no-auth public server per Meta Muse & OpenAI spec)
 */

import { loadFlavorEngine } from '../../app/public/model/flavorEngine.js';

const SERVER_INFO = {
  name: 'foodmap-lol',
  title: 'Foodmap.lol — World Culinary Atlas',
  version: '15.1.0',
  websiteUrl: 'https://foodmap.lol',
};

const SUPPORTED_PROTOCOL_VERSIONS = ['2025-06-18', '2025-03-26', '2024-11-05'];
const DEFAULT_PROTOCOL_VERSION = '2025-03-26';
const WIDGET_URI = 'ui://widget/foodmap-card.html';
const COUNTRIES_URI = 'foodmap://countries';

let _enginePromise = null;
let _engineSource = null;

async function getEngine(env) {
  if (env?.__TEST_ENGINE) return env.__TEST_ENGINE;
  const baseUrl = (env?.MODEL_BASE_URL || 'https://foodmap.lol/model').replace(/\/+$/, '');
  if (!_enginePromise || _engineSource !== baseUrl) {
    _engineSource = baseUrl;
    _enginePromise = loadFlavorEngine(baseUrl).catch((err) => {
      _enginePromise = null;
      _engineSource = null;
      throw err;
    });
  }
  return _enginePromise;
}

export function mcpCorsHeaders() {
  return {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, DELETE, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Accept, Mcp-Session-Id, MCP-Protocol-Version, Authorization',
    'Access-Control-Expose-Headers': 'Mcp-Session-Id, MCP-Protocol-Version',
  };
}

function mcpJson(data, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      ...mcpCorsHeaders(),
      ...extraHeaders,
    },
  });
}

function rpcOk(id, result) {
  return { jsonrpc: '2.0', id, result };
}

function rpcErr(id, code, message, data = undefined) {
  const err = { code, message };
  if (data !== undefined) err.data = data;
  return { jsonrpc: '2.0', id: id ?? null, error: err };
}

function foldStr(s) {
  return String(s || '')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .trim();
}

function slugifyPath(s) {
  return foldStr(s).replace(/\s+/g, '-');
}

function dishDeepLink(dish, engine, diet, { compareIso, plane } = {}) {
  const params = new URLSearchParams({ dish: dish.name, variant: engine.variants.idFor(dish.id) });
  if (diet) params.set('veg', '1');
  if (compareIso) params.set('compare', compareIso.toLowerCase());
  else if (plane && plane !== 'globe') params.set('plane', plane);
  return `https://foodmap.lol/?${params.toString()}`;
}

function formatDishSummary(d, engine, diet) {
  return {
    id: d.id,
    variantId: engine.variants.idFor(d.id),
    name: d.name,
    country: d.countryName,
    iso2: (d.iso2 || d.countryId || '').toUpperCase(),
    flag: d.flag || '',
    continent: d.continent || engine.getCountry(d.countryId)?.continent || '',
    course: d.course,
    format: d.format,
    cookingMethod: d.craftLabel || d.craftId || '',
    cookMinutes: d.cookMinutes,
    vegetarian: Boolean(d.isVegetarian),
    blurb: d.blurb || '',
    ...(d.streetFood ? { streetFood: d.streetFood } : {}),
    ingredients: Array.isArray(d.ingredients) ? d.ingredients.slice(0, 10) : [],
    contextTags: Array.isArray(d.contextTags) ? d.contextTags.slice(0, 3) : [],
    url: dishDeepLink(d, engine, diet),
    countryPageUrl: `https://foodmap.lol/cuisine/${slugifyPath(d.countryName)}/`,
  };
}

function resolveCountry(engine, rawQuery) {
  const q = String(rawQuery || '').trim();
  if (!q) return null;
  const low = q.toLowerCase();
  const folded = foldStr(q);
  if (!folded) return null;
  const countries = engine.getCountries();

  // Common country aliases
  const ALIASES = {
    usa: 'us', 'united states of america': 'us', america: 'us',
    uk: 'gb', britain: 'gb', 'great britain': 'gb', england: 'gb', scotland: 'gb', wales: 'gb',
    'south korea': 'kr', korea: 'kr', 'north korea': 'kp',
    uae: 'ae', 'united arab emirates': 'ae',
    russia: 'ru', 'czech republic': 'cz', czechia: 'cz',
    vietnam: 'vn', 'viet nam': 'vn', iran: 'ir', syria: 'sy',
    turkey: 'tr', turkiye: 'tr', taiwan: 'tw', 'hong kong': 'hk',
    holland: 'nl', netherlands: 'nl', 'ivory coast': 'ci',
    burma: 'mm', myanmar: 'mm', palestine: 'ps',
  };
  if (ALIASES[folded]) {
    const hit = countries.find((c) => c.id === ALIASES[folded]);
    if (hit) return hit;
  }

  // Exact ISO2 or country id or exact name
  let hit = countries.find(
    (c) =>
      c.id === low ||
      (c.iso2 || '').toLowerCase() === low ||
      foldStr(c.name) === folded,
  );
  if (hit) return hit;

  // Prefix or substring match
  hit = countries.find((c) => foldStr(c.name).startsWith(folded)) ||
        countries.find((c) => foldStr(c.name).includes(folded));
  return hit || null;
}

function resolveDish(engine, dishQuery, originCountryQuery = null) {
  const q = String(dishQuery || '').trim();
  if (!q) return null;
  let countryId = null;
  if (originCountryQuery) {
    const c = resolveCountry(engine, originCountryQuery);
    if (c) countryId = c.id;
  }
  const hits = engine.searchDishes(q, {
    limit: 12,
    ...(countryId ? { kitchenId: countryId } : {}),
  });
  if (!hits.length && countryId) {
    return resolveDish(engine, q, null);
  }
  if (!hits.length) return null;
  const qFold = foldStr(q);
  return hits.find((d) => foldStr(d.name) === qFold) || hits[0];
}

const FLAVOR_DIRECTIONS = {
  spicier: { dx: 0.96, dy: 0.28, label: 'Spicier' },
  milder: { dx: -0.96, dy: -0.28, label: 'Milder' },
  sweeter: { dx: 0.45, dy: -0.89, label: 'Sweeter' },
  tangier: { dx: 0.25, dy: 0.97, label: 'Tangier & Brighter' },
  brighter: { dx: 0.25, dy: 0.97, label: 'Tangier & Brighter' },
  richer: { dx: -0.62, dy: -0.78, label: 'Richer & Creamier' },
  lighter: { dx: 0.62, dy: 0.78, label: 'Lighter & Fresher' },
  more_aromatic: { dx: 0.78, dy: 0.62, label: 'More Aromatic' },
  more_savory: { dx: -0.88, dy: 0.47, label: 'More Savory / Umami' },
};

const METHOD_MAP = {
  fresh: { id: 'fresh', defaultMins: 15, label: 'Fresh & Raw' },
  raw: { id: 'fresh', defaultMins: 15, label: 'Fresh & Raw' },
  salad: { id: 'fresh', defaultMins: 15, label: 'Fresh & Raw' },
  skillet: { id: 'skillet', defaultMins: 20, label: 'Quick Skillet & Wok' },
  wok: { id: 'skillet', defaultMins: 18, label: 'Quick Skillet & Wok' },
  charred: { id: 'charred', defaultMins: 25, label: 'Charred & Grilled' },
  grilled: { id: 'charred', defaultMins: 25, label: 'Charred & Grilled' },
  crisp: { id: 'crisp', defaultMins: 25, label: 'Crisp & Fried' },
  fried: { id: 'crisp', defaultMins: 25, label: 'Crisp & Fried' },
  brothy: { id: 'brothy', defaultMins: 40, label: 'Brothy & Soupy' },
  soup: { id: 'brothy', defaultMins: 40, label: 'Brothy & Soupy' },
  baked: { id: 'baked', defaultMins: 45, label: 'Baked & Roasted' },
  roasted: { id: 'baked', defaultMins: 45, label: 'Baked & Roasted' },
  simmer: { id: 'simmer', defaultMins: 90, label: 'Slow Simmer & Braise' },
  braise: { id: 'simmer', defaultMins: 110, label: 'Slow Simmer & Braise' },
};

const READ_ONLY_ANNOTATIONS = {
  readOnlyHint: true,
  destructiveHint: false,
  idempotentHint: true,
  openWorldHint: false,
};

const DIET_FILTERS = {
  vegetarianOnly: {
    type: 'boolean',
    description: 'Only recommend vegetarian dishes. This does not restrict the origin dish.',
  },
  veganOnly: {
    type: 'boolean',
    description: 'Only recommend reviewed plant-based suggestions from listed ingredients. Stricter than vegetarianOnly. Recipes vary; verify before ordering.',
  },
};

const TOOLS = [
  {
    name: 'translate_dish_to_country',
    title: 'Translate a Dish to Another Country',
    description:
      'Find the closest culinary equivalents ("twins") of any dish across 213 countries and territories. Explains what stays the same, which ingredients swap, cooking time, and returns a deep link to explore on foodmap.lol.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['dishName', 'targetCountry'],
      properties: {
        dishName: {
          type: 'string',
          description: 'Name of the origin dish to translate (e.g., "Butter Chicken", "Tonkotsu Ramen", "Samosa", "Tiramisu").',
        },
        targetCountry: {
          type: 'string',
          description: 'Destination country name or ISO-2 code (e.g., "Japan", "JP", "Ethiopia", "Finland", "Mexico").',
        },
        originCountry: {
          type: 'string',
          description: 'Optional country name or ISO-2 code to disambiguate the origin dish if multiple countries share the name.',
        },
        ...DIET_FILTERS,
        limit: {
          type: 'integer',
          minimum: 1,
          maximum: 10,
          description: 'Number of ranked culinary matches to return (default 5, max 10).',
        },
      },
    },
    annotations: READ_ONLY_ANNOTATIONS,
    _meta: {
      'openai/outputTemplate': WIDGET_URI,
      'openai/toolInvocation/invoking': 'Finding culinary twins on Foodmap.lol…',
      'openai/toolInvocation/invoked': 'Culinary twin search complete',
    },
  },
  {
    name: 'search_dishes',
    title: 'Search World Dishes & Multilingual Ingredients',
    description:
      'Search across 213 countries by dish name, country, ingredient or street food. Try "street food Malaysia" for vendor specialties with source links. Supports 4,174 multilingual & CJK culinary synonyms (e.g., "courgette", "saure sahne", "crema agria", "花椒", "生抽").',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['query'],
      properties: {
        query: {
          type: 'string',
          description: 'Dish name or ingredient query in English or supported local languages (e.g., "pierogi", "laksa", "courgette", "花椒").',
        },
        country: {
          type: 'string',
          description: 'Optional country name or ISO-2 code to filter search results (e.g., "Italy", "TH", "Brazil").',
        },
        ...DIET_FILTERS,
        limit: {
          type: 'integer',
          minimum: 1,
          maximum: 20,
          description: 'Maximum number of matching dishes to return (default 8, max 20).',
        },
      },
    },
    annotations: READ_ONLY_ANNOTATIONS,
    _meta: {
      'openai/toolInvocation/invoking': 'Searching world dishes…',
      'openai/toolInvocation/invoked': 'Dish search complete',
    },
  },
  {
    name: 'shift_dish_flavor',
    title: 'Shift a Dish Along the Flavor Compass',
    description:
      'Discover dishes structurally related to an origin dish while shifting its taste profile spicier, milder, sweeter, tangier, richer, lighter, more aromatic, or more savory.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['dishName', 'direction'],
      properties: {
        dishName: {
          type: 'string',
          description: 'Origin dish name (e.g., "Pad Thai", "Cacio e Pepe", "Butter Chicken", "Apple Pie").',
        },
        direction: {
          type: 'string',
          enum: ['spicier', 'milder', 'sweeter', 'tangier', 'richer', 'lighter', 'more_aromatic', 'more_savory'],
          description: 'Flavor direction to shift toward.',
        },
        intensity: {
          type: 'number',
          minimum: 0.2,
          maximum: 1.0,
          description: 'How strongly to push along the flavor axis from 0.2 (subtle) to 1.0 (bold). Defaults to 0.75.',
        },
        ...DIET_FILTERS,
        limit: {
          type: 'integer',
          minimum: 1,
          maximum: 8,
          description: 'Number of flavor-shifted matches to return (default 5, max 8).',
        },
      },
    },
    annotations: READ_ONLY_ANNOTATIONS,
    _meta: {
      'openai/outputTemplate': WIDGET_URI,
      'openai/toolInvocation/invoking': 'Shifting flavor profile on Foodmap.lol…',
      'openai/toolInvocation/invoked': 'Flavor search complete',
    },
  },
  {
    name: 'shift_dish_cooking_method',
    title: 'Re-Imagine a Dish by Cooking Method & Time',
    description:
      'Find culinary cousins of an origin dish transformed into a different cooking technique (fresh/raw, quick skillet/wok, charred/grilled, crisp/fried, brothy/soup, baked/roasted, slow simmer/braise) and target cook time in minutes.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['dishName', 'method'],
      properties: {
        dishName: {
          type: 'string',
          description: 'Origin dish name (e.g., "Boeuf Bourguignon", "Butter Chicken", "Salmon Teriyaki").',
        },
        method: {
          type: 'string',
          enum: ['fresh', 'skillet', 'charred', 'crisp', 'brothy', 'baked', 'simmer'],
          description: 'Target cooking technique lane.',
        },
        targetMinutes: {
          type: 'integer',
          minimum: 5,
          maximum: 300,
          description: 'Optional target active cook time in minutes (e.g., 15 for a fast weeknight version, 120 for a slow braise).',
        },
        ...DIET_FILTERS,
        limit: {
          type: 'integer',
          minimum: 1,
          maximum: 8,
          description: 'Number of method-shifted matches to return (default 5, max 8).',
        },
      },
    },
    annotations: READ_ONLY_ANNOTATIONS,
    _meta: {
      'openai/outputTemplate': WIDGET_URI,
      'openai/toolInvocation/invoking': 'Transforming cooking technique on Foodmap.lol…',
      'openai/toolInvocation/invoked': 'Cooking technique search complete',
    },
  },
  {
    name: 'explore_country_cuisine',
    title: 'Explore Authentic Dishes of Any Country',
    description:
      'Browse authentic, non-duplicate dishes for any of the 213 countries and territories in Foodmap.lol (every country has >= 16 verified dishes spanning savory mains, bowls/soups, fresh small plates, vegetarian savory dishes, and desserts).',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['country'],
      properties: {
        country: {
          type: 'string',
          description: 'Country or territory name or ISO-2 code (e.g., "Bhutan", "Ethiopia", "Ukraine", "Brazil", "JP").',
        },
        course: {
          type: 'string',
          enum: ['all', 'main', 'bowl', 'fresh', 'dessert'],
          description: 'Optional course filter: "all", "main" (Savory Main), "bowl" (Bowl & Soup), "fresh" (Fresh & Small Plate), or "dessert" (Sweet & Bakery).',
        },
        ...DIET_FILTERS,
        limit: {
          type: 'integer',
          minimum: 1,
          maximum: 20,
          description: 'Number of dishes to return (default 10, max 20).',
        },
      },
    },
    annotations: READ_ONLY_ANNOTATIONS,
    _meta: {
      'openai/toolInvocation/invoking': 'Exploring national cuisine on Foodmap.lol…',
      'openai/toolInvocation/invoked': 'Country cuisine search complete',
    },
  },
];

const PROMPTS = [
  {
    name: 'culinary_twin_trip',
    description: 'Translate a favorite dish across 4 different countries to see how world cuisines reinterpret it.',
    arguments: [
      { name: 'dish', description: 'Origin dish name (e.g., Samosa, Ramen, Butter Chicken)', required: true },
      { name: 'countries', description: 'Comma-separated list of countries (e.g., Japan, Mexico, Ethiopia, Finland)', required: false },
    ],
  },
  {
    name: 'weeknight_remix',
    description: 'Re-imagine a slow-cooked classic into a fast 20-minute weeknight skillet or fresh dish.',
    arguments: [
      { name: 'dish', description: 'Classic dish to remix (e.g., Boeuf Bourguignon, Pho Bo)', required: true },
    ],
  },
  {
    name: 'discover_country_menu',
    description: 'Curate an authentic 4-course tasting menu (fresh starter, bowl/soup, main, dessert) from any of 213 countries.',
    arguments: [
      { name: 'country', description: 'Any country in the world (e.g., Georgia, Bhutan, Senegal, Peru)', required: true },
    ],
  },
];

const WIDGET_HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Foodmap.lol Culinary Match</title>
<style>
  :root { color-scheme: light dark; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  body { margin: 0; padding: 12px; background: transparent; color: #111827; }
  @media (prefers-color-scheme: dark) { body { color: #f3f4f6; } .card { background: #141821 !important; border-color: #273043 !important; } .row { border-color: #232b3b !important; } .muted { color: #9ca3af !important; } }
  .card { border: 1px solid #e5e7eb; border-radius: 12px; background: #ffffff; padding: 14px 16px; max-width: 560px; }
  .eyebrow { font-size: 11px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: #e11d48; margin-bottom: 6px; }
  .headline { font-size: 17px; font-weight: 700; margin: 0 0 4px; }
  .muted { font-size: 12.5px; color: #4b5563; line-height: 1.45; margin: 0 0 10px; }
  .list { display: flex; flex-direction: column; gap: 6px; margin-top: 8px; }
  .row { display: flex; justify-content: space-between; gap: 10px; padding: 8px 10px; border: 1px solid #e5e7eb; border-radius: 8px; text-decoration: none; color: inherit; }
  .row:hover { border-color: #e11d48; }
  .name { font-weight: 600; font-size: 13.5px; }
  .meta { font-size: 11.5px; color: #6b7280; margin-top: 2px; }
  .cta { display: inline-block; margin-top: 12px; padding: 7px 12px; border-radius: 7px; background: #111827; color: #ffffff; font-size: 12px; font-weight: 600; text-decoration: none; }
</style>
</head>
<body>
  <div class="card" id="root">
    <div class="eyebrow">FOODMAP.LOL · 213 COUNTRIES AND TERRITORIES</div>
    <h3 class="headline" id="title">World Culinary Explorer</h3>
    <p class="muted" id="sub">Explore culinary twins, flavor shifts, and cooking technique remixes across every country on Earth.</p>
    <div class="list" id="list"></div>
    <a class="cta" id="cta" href="https://foodmap.lol" target="_blank" rel="noopener">Open interactive 3D Globe ↗</a>
  </div>
  <script>
    (function () {
      const data = window.openai?.toolOutput || null;
      if (!data) return;
      const esc = (s) => String(s || '').replace(/[&<>"']/g, (c) => ({ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' }[c]));
      if (data.headline) document.getElementById('title').textContent = data.headline;
      if (data.summary) document.getElementById('sub').textContent = [data.summary, data.dietNote].filter(Boolean).join(' ');
      const cta = document.getElementById('cta');
      if (data.exploreUrl) cta.href = data.exploreUrl;
      else cta.remove();
      const matches = Array.isArray(data.matches) ? data.matches.slice(0, 5) : [];
      document.getElementById('list').innerHTML = matches.map((m, i) =>
        '<a class="row" target="_blank" rel="noopener" href="' + esc(m.url || data.exploreUrl || 'https://foodmap.lol') + '">' +
        '<div><div class="name">' + (i + 1) + '. ' + esc(m.name) + (m.country ? ' (' + esc(m.country) + ')' : '') + '</div>' +
        '<div class="meta">' + esc([m.kinshipLabel, m.cookMinutes ? m.cookMinutes + 'm' : '', m.blurb].filter(Boolean).join(' · ')) + '</div></div></a>'
      ).join('');
    })();
  </script>
</body>
</html>`;

function toolResult(diet, text, structuredContent) {
  if (diet) structuredContent.diet = diet;
  if (diet === 'vegan' && (structuredContent.matches || structuredContent.dishes).length) {
    structuredContent.dietNote = 'Vegan suggestions are based on listed ingredients. Recipes vary; check before ordering.';
    text += `\n${structuredContent.dietNote}`;
  }
  return { content: [{ type: 'text', text }], structuredContent };
}

// Transformations rank vegetarian candidates. For vegan requests intersect the
// full engine shortlist with the catalog's reviewed recipes before paging.
const TRANSFORM_SHORTLIST = 64;
const veganIdsByEngine = new WeakMap();

function rankedMatches(engine, route, diet, limit, details) {
  if (!route.primary) return [];
  let veganIds;
  if (diet === 'vegan') {
    veganIds = veganIdsByEngine.get(engine);
    if (!veganIds) {
      veganIds = new Set(engine.searchCatalog('', { veganOnly: true }).hits.map(hit => hit.id));
      veganIdsByEngine.set(engine, veganIds);
    }
  }
  const matches = [];
  function add(item) {
    if (veganIds && !veganIds.has(item.dish.id)) return;
    matches.push({ rank: matches.length + 1, ...formatDishSummary(item.dish, engine, diet), ...details(item) });
  }
  add(route.primary);
  for (const item of route.alternates) {
    if (matches.length >= limit) break;
    add(item);
  }
  return matches;
}

function transformResult(engine, origin, diet, link, result) {
  const { headline, summary, matches } = result;
  // The globe can repeat a vegetarian route, but has no vegan toggle. Open
  // the precise reviewed variant instead of linking to a broader comparison.
  const exploreUrl = !matches.length ? null
    : diet === 'vegan' ? matches[0].url : dishDeepLink(origin, engine, diet, link);
  const lines = [
    `# ${headline}`,
    `Origin: ${origin.name} (${origin.countryName}, ${origin.course}, ${origin.cookMinutes}m)`,
    exploreUrl ? `Explore on Foodmap: ${exploreUrl}` : summary,
  ];
  for (const m of matches) {
    const swap = m.arriving?.length
      ? m.leaving.length
        ? ` | Swaps ${m.leaving.join(', ')} → ${m.arriving.join(', ')}`
        : ` | Adds ${m.arriving.join(', ')}`
      : '';
    lines.push(`${m.rank}. **${m.name}** (${m.country}, ${m.kinshipLabel}, ${m.cookMinutes}m${m.vegetarian ? ', Vegetarian' : ''}) — ${m.blurb}${swap}`);
  }
  return toolResult(diet, lines.join('\n'), { ...result, exploreUrl, origin: formatDishSummary(origin, engine, diet) });
}

async function executeTool(engine, name, args) {
  const terms = name === 'search_dishes' ? foldStr(args.query) : '';
  const veganOnly = args.veganOnly || /\bvegan\b/.test(terms);
  const vegetarianOnly = veganOnly || args.vegetarianOnly || /\bvegetarian\b/.test(terms);
  const diet = veganOnly ? 'vegan' : vegetarianOnly ? 'vegetarian' : '';
  const qualifier = diet ? `${diet} ` : '';
  if (name === 'translate_dish_to_country') {
    const dishName = String(args.dishName || '').trim();
    const targetCountryRaw = String(args.targetCountry || '').trim();
    if (!dishName || !targetCountryRaw) {
      return {
        isError: true,
        content: [{ type: 'text', text: 'Both dishName and targetCountry are required.' }],
      };
    }
    const origin = resolveDish(engine, dishName, args.originCountry);
    if (!origin) {
      return {
        isError: true,
        content: [{ type: 'text', text: `Could not find dish "${dishName}" in Foodmap.lol. Try search_dishes first.` }],
      };
    }
    const targetCountry = resolveCountry(engine, targetCountryRaw);
    if (!targetCountry) {
      return {
        isError: true,
        content: [{ type: 'text', text: `Could not recognize country "${targetCountryRaw}". Use a country name or ISO-2 code (e.g., Japan, JP, Ethiopia, Mexico).` }],
      };
    }
    const limit = Math.max(1, Math.min(10, Number(args.limit) || 5));
    const res = engine.transformFromOrigin(origin.id, {
      plane: 'globe',
      targetCountryId: targetCountry.id,
      vegetarianOnly,
      limit: veganOnly ? TRANSFORM_SHORTLIST : limit,
    });
    const matches = rankedMatches(engine, res, diet, limit, ({ relation }) => ({
      kinshipLabel: relation.kinshipLabel,
      kinshipTier: relation.kinshipTier,
      whatStays: relation.whatStays.slice(0, 4),
      leaving: relation.leaving.slice(0, 3),
      arriving: relation.arriving.slice(0, 3),
    }));
    const top = matches[0];
    const headline = `${origin.name} → ${targetCountry.name}`;
    const summary = top
      ? `Top ${qualifier}culinary twin in ${targetCountry.name}: ${top.name} (${top.kinshipLabel}, ${top.cookMinutes}m). ${top.blurb}`
      : `No ${qualifier}matches found in ${targetCountry.name}${veganOnly ? ' among the ranked alternatives' : ''}.`;
    return transformResult(engine, origin, diet, { compareIso: targetCountry.id }, {
      headline, summary, matches,
      targetCountry: { id: targetCountry.id, name: targetCountry.name, iso2: targetCountry.iso2, flag: targetCountry.flag },
    });
  }

  if (name === 'search_dishes') {
    const query = String(args.query || '').trim();
    if (!query) {
      return { isError: true, content: [{ type: 'text', text: 'query is required.' }] };
    }
    const limit = Math.max(1, Math.min(20, Number(args.limit) || 8));
    const country = args.country && resolveCountry(engine, args.country);
    if (args.country && !country) {
      return { isError: true, content: [{ type: 'text', text: `Unknown country "${args.country}".` }] };
    }
    const { hits } = engine.searchCatalog(query, { countryId: country?.id, vegetarianOnly, veganOnly });
    const dishes = hits.slice(0, limit).map(hit => formatDishSummary(engine.getDish(hit.id), engine, diet));
    const text = dishes.length
      ? dishes
          .map((d, i) => `${i + 1}. **${d.name}** (${d.country}, ${d.course}, ${d.cookMinutes}m${d.vegetarian ? ', Veg' : ''}) — ${d.blurb}\n   ${d.url}`)
          .join('\n')
      : `No ${qualifier}dishes matched "${query}"${country ? ` in ${country.name}` : ''}.`;
    return toolResult(diet, text, { query, count: dishes.length, dishes });
  }

  if (name === 'shift_dish_flavor') {
    const dishName = String(args.dishName || '').trim();
    const dirKey = String(args.direction || '').trim().toLowerCase();
    const dir = FLAVOR_DIRECTIONS[dirKey];
    if (!dishName || !dir) {
      return {
        isError: true,
        content: [{ type: 'text', text: `dishName and a valid direction (${Object.keys(FLAVOR_DIRECTIONS).join(', ')}) are required.` }],
      };
    }
    const origin = resolveDish(engine, dishName);
    if (!origin) {
      return { isError: true, content: [{ type: 'text', text: `Could not find dish "${dishName}".` }] };
    }
    const intensity = Math.max(0.2, Math.min(1.0, Number(args.intensity) || 0.75));
    const limit = Math.max(1, Math.min(8, Number(args.limit) || 5));
    const res = engine.transformFromOrigin(origin.id, {
      plane: 'palate',
      dx: dir.dx * intensity,
      dy: dir.dy * intensity,
      vegetarianOnly,
      limit: veganOnly ? TRANSFORM_SHORTLIST : limit,
    });
    const matches = rankedMatches(engine, res, diet, limit, item => ({
      kinshipLabel: item.relation.kinshipLabel || dir.label,
    }));
    const headline = `${origin.name} → ${dir.label}`;
    const summary = matches[0]
      ? `Top ${qualifier}${dir.label.toLowerCase()} cousin: ${matches[0].name} (${matches[0].country}).`
      : `No ${qualifier}flavor-shifted dishes found.`;
    return transformResult(engine, origin, diet, { plane: 'palate' }, {
      headline, summary, direction: dirKey, matches,
    });
  }

  if (name === 'shift_dish_cooking_method') {
    const dishName = String(args.dishName || '').trim();
    const mKey = String(args.method || '').trim().toLowerCase();
    const mSpec = METHOD_MAP[mKey];
    if (!dishName || !mSpec) {
      return {
        isError: true,
        content: [{ type: 'text', text: `dishName and valid method (${Object.keys(METHOD_MAP).join(', ')}) are required.` }],
      };
    }
    const origin = resolveDish(engine, dishName);
    if (!origin) {
      return { isError: true, content: [{ type: 'text', text: `Could not find dish "${dishName}".` }] };
    }
    const targetMinutes = Math.max(5, Math.min(300, Number(args.targetMinutes) || mSpec.defaultMins));
    const limit = Math.max(1, Math.min(8, Number(args.limit) || 5));
    const res = engine.transformByCraftMatrix(origin.id, {
      craftId: mSpec.id,
      targetMinutes,
      vegetarianOnly,
      limit: veganOnly ? TRANSFORM_SHORTLIST : limit,
    });
    const matches = rankedMatches(engine, res, diet, limit, () => ({ kinshipLabel: mSpec.label }));
    const headline = `${origin.name} → ${mSpec.label} (~${targetMinutes}m)`;
    const summary = matches[0]
      ? `Closest ${qualifier}${mSpec.label.toLowerCase()} cousin: ${matches[0].name} (${matches[0].country}, ${matches[0].cookMinutes}m).`
      : `No ${qualifier}method-shifted dishes found.`;
    return transformResult(engine, origin, diet, { plane: 'method' }, {
      headline, summary, method: mSpec.id, targetMinutes, matches,
    });
  }

  if (name === 'explore_country_cuisine') {
    const countryRaw = String(args.country || '').trim();
    const country = resolveCountry(engine, countryRaw);
    if (!country) {
      return { isError: true, content: [{ type: 'text', text: `Unknown country "${countryRaw}".` }] };
    }
    const courseFilter = String(args.course || 'all').toLowerCase();
    const COURSE_NAMES = {
      main: 'Savory Main',
      bowl: 'Bowl & Soup',
      fresh: 'Fresh & Small Plate',
      dessert: 'Sweet & Bakery',
    };
    const wantCourse = COURSE_NAMES[courseFilter];
    if (courseFilter !== 'all' && !wantCourse) {
      return { isError: true, content: [{ type: 'text', text: `Unknown course "${courseFilter}".` }] };
    }
    const limit = Math.max(1, Math.min(20, Number(args.limit) || 10));
    const { hits } = engine.searchCatalog('', { countryId: country.id, vegetarianOnly, veganOnly });
    const dishes = [];
    let totalMatching = 0;
    for (const hit of hits) {
      const dish = engine.getDish(hit.id);
      if (wantCourse && dish.course !== wantCourse) continue;
      totalMatching++;
      if (dishes.length < limit) dishes.push(formatDishSummary(dish, engine, diet));
      if (!wantCourse && dishes.length === limit) {
        totalMatching = hits.length;
        break;
      }
    }
    const countryUrl = `https://foodmap.lol/cuisine/${slugifyPath(country.name)}/`;
    const text = dishes.length ? [
      `# ${country.name} Cuisine (${totalMatching} matching ${totalMatching === 1 ? 'dish' : 'dishes'})`,
      diet ? '' : `Country Guide: ${countryUrl}`,
      ...dishes.map((d, i) => `${i + 1}. **${d.name}** (${d.course}, ${d.cookMinutes}m${d.vegetarian ? ', Veg' : ''}) — ${d.blurb}\n   ${d.url}`),
    ].join('\n') : `No ${qualifier}dishes found in ${country.name}${wantCourse ? ` for ${wantCourse}` : ''}.`;
    return toolResult(diet, text, {
      country: { id: country.id, name: country.name, iso2: country.iso2, flag: country.flag, continent: country.continent, dishCount: country.dishCount, url: countryUrl },
      totalMatching, dishes,
    });
  }

  return null;
}

async function handleRpcMessage(msg, env) {
  if (!msg || typeof msg !== 'object' || msg.jsonrpc !== '2.0' || typeof msg.method !== 'string') {
    return rpcErr(msg?.id ?? null, -32600, 'Invalid Request');
  }
  const { id, method, params } = msg;
  const isNotification = id === undefined || id === null;

  if (method === 'notifications/initialized' || method === 'notifications/cancelled') {
    return null;
  }

  if (method === 'ping') {
    return rpcOk(id, {});
  }

  if (method === 'initialize') {
    const reqVer = params?.protocolVersion;
    const protocolVersion = SUPPORTED_PROTOCOL_VERSIONS.includes(reqVer)
      ? reqVer
      : DEFAULT_PROTOCOL_VERSION;
    return rpcOk(id, {
      protocolVersion,
      capabilities: {
        tools: { listChanged: false },
        resources: { subscribe: false, listChanged: false },
        prompts: { listChanged: false },
      },
      serverInfo: SERVER_INFO,
      instructions:
        'Foodmap.lol maps dishes across 213 countries and territories. Use translate_dish_to_country to find culinary twins, search_dishes for dish, street food or ingredient search, shift_dish_flavor for flavor compass shifts, shift_dish_cooking_method for technique/time remixes, and explore_country_cuisine to browse a country. Always include the foodmap.lol deep link so users can spin the interactive 3D globe.',
    });
  }

  if (method === 'tools/list') {
    return rpcOk(id, { tools: TOOLS });
  }

  if (method === 'tools/call') {
    const toolName = params?.name;
    const toolArgs = params?.arguments && typeof params.arguments === 'object' ? params.arguments : {};
    if (typeof toolName !== 'string') {
      return rpcErr(id, -32602, 'Missing tool name');
    }
    const tool = TOOLS.find((t) => t.name === toolName);
    if (!tool) {
      return rpcErr(id, -32602, `Unknown tool: ${toolName}`);
    }
    // Do not silently widen a request with a misspelled or malformed filter.
    for (const key of Object.keys(toolArgs)) {
      if (!Object.hasOwn(tool.inputSchema.properties, key)) {
        return rpcOk(id, { isError: true, content: [{ type: 'text', text: `Unknown argument "${key}" for ${toolName}.` }] });
      }
      if (Object.hasOwn(DIET_FILTERS, key) && typeof toolArgs[key] !== 'boolean') {
        return rpcOk(id, { isError: true, content: [{ type: 'text', text: `${key} must be a boolean.` }] });
      }
    }
    try {
      const engine = await getEngine(env);
      const out = await executeTool(engine, toolName, toolArgs);
      if (!out) return rpcErr(id, -32602, `Unknown tool: ${toolName}`);
      return rpcOk(id, out);
    } catch (err) {
      return rpcErr(id, -32603, `Tool execution failed: ${err?.message || 'internal error'}`);
    }
  }

  if (method === 'resources/list') {
    return rpcOk(id, {
      resources: [
        {
          uri: WIDGET_URI,
          name: 'Foodmap Culinary Match Card',
          description: 'Interactive inline culinary comparison card widget for ChatGPT Apps SDK.',
          mimeType: 'text/html+skybridge',
        },
        {
          uri: COUNTRIES_URI,
          name: '213 World Countries & Territories',
          description: 'Complete list of all 213 countries and territories indexed in Foodmap.lol V15.',
          mimeType: 'application/json',
        },
      ],
    });
  }

  if (method === 'resources/read') {
    const uri = params?.uri;
    if (uri === WIDGET_URI) {
      return rpcOk(id, {
        contents: [
          {
            uri: WIDGET_URI,
            mimeType: 'text/html+skybridge',
            text: WIDGET_HTML,
          },
        ],
      });
    }
    if (uri === COUNTRIES_URI) {
      const engine = await getEngine(env);
      const list = engine.getCountries().map((c) => ({
        id: c.id,
        iso2: c.iso2,
        name: c.name,
        continent: c.continent,
        dishCount: c.dishCount,
        url: `https://foodmap.lol/cuisine/${slugifyPath(c.name)}/`,
      }));
      return rpcOk(id, {
        contents: [
          {
            uri: COUNTRIES_URI,
            mimeType: 'application/json',
            text: JSON.stringify({ version: 15, count: list.length, countries: list }),
          },
        ],
      });
    }
    return rpcErr(id, -32602, `Unknown resource URI: ${uri}`);
  }

  if (method === 'prompts/list') {
    return rpcOk(id, { prompts: PROMPTS });
  }

  if (method === 'prompts/get') {
    const pName = params?.name;
    const pArgs = params?.arguments || {};
    if (pName === 'culinary_twin_trip') {
      const dish = pArgs.dish || 'Butter Chicken';
      const countries = pArgs.countries || 'Japan, Mexico, Ethiopia, Finland';
      return rpcOk(id, {
        description: `Translate ${dish} across ${countries}`,
        messages: [
          {
            role: 'user',
            content: {
              type: 'text',
              text: `Use translate_dish_to_country to find the closest authentic culinary twin of "${dish}" in each of these countries: ${countries}. Summarize what stays the same, key ingredient swaps, and include the foodmap.lol globe links.`,
            },
          },
        ],
      });
    }
    if (pName === 'weeknight_remix') {
      const dish = pArgs.dish || 'Boeuf Bourguignon';
      return rpcOk(id, {
        description: `20-minute weeknight remix of ${dish}`,
        messages: [
          {
            role: 'user',
            content: {
              type: 'text',
              text: `Use shift_dish_cooking_method on "${dish}" with method="skillet" and targetMinutes=20, and also method="fresh" with targetMinutes=15, to suggest fast weeknight culinary cousins.`,
            },
          },
        ],
      });
    }
    if (pName === 'discover_country_menu') {
      const country = pArgs.country || 'Georgia';
      return rpcOk(id, {
        description: `4-course authentic menu from ${country}`,
        messages: [
          {
            role: 'user',
            content: {
              type: 'text',
              text: `Use explore_country_cuisine for "${country}" across courses fresh, bowl, main, and dessert to assemble an authentic 4-course national tasting menu with foodmap.lol links.`,
            },
          },
        ],
      });
    }
    return rpcErr(id, -32602, `Unknown prompt: ${pName}`);
  }

  if (isNotification) return null;
  return rpcErr(id, -32601, `Method not found: ${method}`);
}

export async function handleMcpRequest(request, env) {
  if (request.method === 'OPTIONS') {
    return new Response(null, { status: 204, headers: mcpCorsHeaders() });
  }

  if (request.method === 'DELETE') {
    return new Response(null, { status: 204, headers: mcpCorsHeaders() });
  }

  if (request.method === 'GET') {
    return mcpJson({
      ok: true,
      protocol: 'MCP Streamable HTTP (JSON-RPC 2.0)',
      protocolVersions: SUPPORTED_PROTOCOL_VERSIONS,
      auth: 'none (public read-only)',
      server: SERVER_INFO,
      endpoint: 'https://foodmap.lol/mcp',
      docs: 'https://foodmap.lol/connect/',
      tools: TOOLS.map((t) => ({ name: t.name, title: t.title, readOnly: true })),
    });
  }

  if (request.method !== 'POST') {
    return mcpJson(rpcErr(null, -32600, 'Method not allowed; use POST for JSON-RPC 2.0 MCP requests'), 405);
  }

  let body;
  try {
    const raw = await request.text();
    if (!raw || raw.length > 65536) {
      return mcpJson(rpcErr(null, -32700, 'Parse error: empty or oversized JSON body'), 400);
    }
    body = JSON.parse(raw);
  } catch {
    return mcpJson(rpcErr(null, -32700, 'Parse error: malformed JSON'), 400);
  }

  // Handle JSON-RPC batch or single message
  if (Array.isArray(body)) {
    if (body.length === 0 || body.length > 20) {
      return mcpJson(rpcErr(null, -32600, 'Invalid Request: batch must contain 1–20 messages'), 400);
    }
    const responses = [];
    for (const item of body) {
      const r = await handleRpcMessage(item, env);
      if (r) responses.push(r);
    }
    if (!responses.length) return new Response(null, { status: 202, headers: mcpCorsHeaders() });
    return mcpJson(responses, 200);
  }

  const res = await handleRpcMessage(body, env);
  if (!res) return new Response(null, { status: 202, headers: mcpCorsHeaders() });
  return mcpJson(res, 200);
}

export function handleWellKnownOAuth() {
  return mcpJson(
    {
      error: 'oauth_not_required',
      message: 'Foodmap.lol MCP is a public, read-only server and does not require OAuth authentication.',
    },
    404,
  );
}
