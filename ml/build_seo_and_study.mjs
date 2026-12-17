/**
 * Generates:
 *  1. 213x213 World Cuisine Similarity Data Study -> app/public/study/index.html
 *  2. 213 Country Cuisine SEO pages               -> app/public/cuisine/<slug>/index.html + /cuisine/index.html
 *  3. Top 500 Iconic Dish SEO pages               -> app/public/dish/<slug>/index.html
 *  4. Sitemap + Robots                            -> app/public/sitemap.xml + app/public/robots.txt
 *  5. Study summary JSON for press pitches        -> promo/study_highlights.json
 */

import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadFlavorEngine } from '../app/public/model/flavorEngine.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.resolve(__dirname, '../app/public');
const MODEL_DIR = path.join(PUBLIC_DIR, 'model');
const PROMO_DIR = path.resolve(__dirname, '../promo');

const SITE = 'https://foodmap.lol';
const TODAY = new Date().toISOString().slice(0, 10);

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function slugify(s) {
  return String(s || '')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
}

function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371;
  const toRad = (d) => (d * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(a));
}

function deepLink(dishName, compareIso = null) {
  const p = new URLSearchParams();
  p.set('dish', dishName);
  if (compareIso) p.set('compare', compareIso.toLowerCase());
  return `/?${p.toString()}`;
}

const SHARED_CSS = `
:root { --bg:#0d1017; --panel:#141923; --panel2:#19202e; --border:#252e40; --ink:#f3f4f6; --muted:#9ca3af; --accent:#ff4d4d; --teal:#38bdf8; --green:#34d399; --mono:'JetBrains Mono',ui-monospace,monospace; --sans:'Inter',system-ui,-apple-system,sans-serif; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font-family:var(--sans); line-height:1.6; }
a { color:#93c5fd; }
.wrap { max-width:980px; margin:0 auto; padding:28px 20px 72px; }
.nav { display:flex; align-items:center; justify-content:space-between; gap:12px; padding-bottom:18px; border-bottom:1px solid var(--border); margin-bottom:28px; flex-wrap:wrap; }
.brand { font-family:var(--mono); font-weight:700; font-size:14px; letter-spacing:.08em; text-transform:uppercase; color:#fff; text-decoration:none; }
.nav-links { display:flex; gap:16px; flex-wrap:wrap; }
.nav-links a { color:var(--muted); text-decoration:none; font-size:13px; }
.nav-links a:hover { color:#fff; }
.eyebrow { font-family:var(--mono); font-size:11px; letter-spacing:.1em; text-transform:uppercase; color:var(--accent); font-weight:600; }
h1 { font-size:clamp(26px,4vw,40px); line-height:1.15; margin:8px 0 12px; letter-spacing:-.025em; }
h2 { font-size:21px; margin:34px 0 12px; letter-spacing:-.015em; }
h3 { font-size:16px; margin:18px 0 8px; }
p { color:var(--muted); margin:0 0 14px; }
.cta-row { display:flex; gap:10px; flex-wrap:wrap; margin:18px 0 24px; }
.btn { display:inline-flex; align-items:center; gap:6px; padding:9px 15px; border-radius:8px; font-size:13px; font-weight:600; text-decoration:none; border:1px solid var(--border); background:var(--panel); color:#fff; }
.btn.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
.btn:hover { filter:brightness(1.08); }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(270px,1fr)); gap:12px; }
.card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }
.card-title { font-weight:650; font-size:15px; color:#fff; margin:0 0 4px; }
.card-title a { color:#fff; text-decoration:none; }
.card-title a:hover { color:var(--accent); }
.meta { font-family:var(--mono); font-size:11px; color:var(--muted); margin-bottom:6px; }
.blurb { font-size:13px; color:#cbd5e1; margin:0 0 8px; }
.chips { display:flex; flex-wrap:wrap; gap:5px; margin-top:8px; }
.chip { font-family:var(--mono); font-size:10.5px; padding:2px 7px; border-radius:4px; border:1px solid var(--border); background:var(--panel2); color:#cbd5e1; text-decoration:none; }
.chip:hover { border-color:var(--accent); color:#fff; }
.chip.veg { border-color:rgba(52,211,153,.4); color:var(--green); }
table { width:100%; border-collapse:collapse; margin:12px 0 22px; font-size:13.5px; }
th, td { text-align:left; padding:9px 10px; border-bottom:1px solid var(--border); }
th { font-family:var(--mono); font-size:11px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); background:var(--panel); }
tr:hover td { background:rgba(255,255,255,.02); }
.bar-bg { width:110px; height:7px; background:#1f2937; border-radius:4px; overflow:hidden; display:inline-block; vertical-align:middle; margin-right:7px; }
.bar-fill { height:100%; background:linear-gradient(90deg,#f97316,#ff4d4d); }
.stat-row { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; margin:20px 0 26px; }
.stat { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; }
.stat-val { font-family:var(--mono); font-size:22px; font-weight:700; color:#fff; }
.stat-lbl { font-size:12px; color:var(--muted); margin-top:2px; }
select, input.search { background:var(--panel); color:#fff; border:1px solid var(--border); border-radius:8px; padding:9px 12px; font-size:14px; font-family:var(--sans); width:100%; max-width:340px; }
footer { margin-top:52px; padding-top:20px; border-top:1px solid var(--border); display:flex; justify-content:space-between; flex-wrap:wrap; gap:12px; font-size:12.5px; color:var(--muted); }
footer a { color:var(--muted); text-decoration:none; }
footer a:hover { color:#fff; }
`;

const DISH_PHOTO_CSS = `
.dish-photo { margin:16px 0 18px; max-width:520px; border:1px solid var(--border); border-radius:4px; background:var(--panel); overflow:hidden; }
.dish-photo-frame { position:relative; width:100%; aspect-ratio:16/9; background:var(--panel2); overflow:hidden; }
.dish-photo img { position:absolute; inset:0; display:block; width:100%; height:100%; object-fit:cover; object-position:center; background:var(--panel2); }
.dish-photo.is-portrait img { inset:auto; top:50%; left:50%; transform:translate(-50%,-50%); width:auto; height:auto; max-width:calc(100% - 16px); max-height:calc(100% - 16px); object-fit:contain; border:1px solid rgba(255,255,255,.07); }
.dish-photo figcaption { display:flex; align-items:center; justify-content:space-between; gap:10px; padding:6px 10px; border-top:1px solid var(--border); font-family:var(--mono); font-size:10px; letter-spacing:.04em; text-transform:uppercase; color:var(--muted); }
.dish-photo figcaption span { min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.dish-photo figcaption a, .dish-photo figcaption .dish-photo-lic { color:var(--ink); text-decoration:none; white-space:nowrap; flex-shrink:0; }
.dish-photo figcaption a:hover { color:var(--accent); }
`;

function pageShell({ title, desc, canonical, jsonLd, extraCss = '', body }) {
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>${esc(title)}</title>
  <meta name="description" content="${esc(desc)}" />
  <link rel="canonical" href="${esc(canonical)}" />
  <meta property="og:type" content="article" />
  <meta property="og:title" content="${esc(title)}" />
  <meta property="og:description" content="${esc(desc)}" />
  <meta property="og:url" content="${esc(canonical)}" />
  <meta property="og:image" content="${SITE}/og-card.png" />
  <meta name="twitter:card" content="summary_large_image" />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>${SHARED_CSS}${extraCss}</style>
  ${jsonLd ? `<script type="application/ld+json">${JSON.stringify(jsonLd)}</script>` : ''}
</head>
<body>
  <div class="wrap">
    <nav class="nav">
      <a class="brand" href="/">FOODMAP.LOL</a>
      <div class="nav-links">
        <a href="/">3D Globe</a>
        <a href="/cuisine/">213 Countries</a>
        <a href="/study/">Cuisine Similarity Study</a>
        <a href="/connect/">ChatGPT &amp; Muse MCP</a>
      </div>
    </nav>
    ${body}
    <footer>
      <span>Foodmap.lol · 213 countries and territories · Made by <a href="https://tensor.fish" target="_blank" rel="noopener">tensorfish</a></span>
      <span><a href="/connect/">MCP API</a> · <a href="/study/">Data Study</a> · <a href="/privacy/">Privacy</a> · <a href="/terms/">Terms</a></span>
    </footer>
  </div>
</body>
</html>`;
}

async function main() {
  const atlas = JSON.parse(await fs.readFile(path.join(MODEL_DIR, 'atlas.json'), 'utf8'));
  const engine = await loadFlavorEngine(MODEL_DIR);
  let imageManifest = null;
  try {
    imageManifest = JSON.parse(await fs.readFile(path.join(PUBLIC_DIR, 'data', 'dish_images.json'), 'utf8'));
  } catch {}
  function getDishPhoto(dishId) {
    if (!imageManifest?.items || !engine.variants) return null;
    const vid = engine.variants.idFor(dishId);
    const entry = vid ? imageManifest.items[vid] : null;
    if (!Array.isArray(entry) || entry.length < 5) return null;
    const [relPath, author, licIdx, width, height] = entry;
    const parts = String(relPath).split('/');
    const filePart = parts[0] === 'thumb' && parts.length >= 4 ? parts[3] : (parts.length >= 3 ? parts[2] : parts.at(-1));
    return {
      src: `${imageManifest.base}${relPath}`,
      fileUrl: filePart && imageManifest.commons ? `${imageManifest.commons}${filePart}` : '',
      author: author || 'Wikimedia Commons',
      license: imageManifest.licenses?.[licIdx] || 'CC BY-SA',
      width: Number(width) || 500,
      height: Number(height) || 333,
    };
  }
  const countries = engine.getCountries();
  const nIng = atlas.ingredients.length;

  // Compute IDF weights for all 1,024 ingredients
  const nDishes = atlas.dishes.length;
  const ingCounts = atlas.ingCounts || new Array(nIng).fill(0);
  const idf = new Float64Array(nIng);
  for (let i = 0; i < nIng; i++) {
    idf[i] = ingCounts[i] > 0 ? Math.log((nDishes + 1) / (ingCounts[i] + 1)) + 1.0 : 0;
  }

  // Build normalized country culinary profiles (TF-IDF ingredients + course/format/craft distribution)
  const countryById = new Map(countries.map((c) => [c.id, c]));
  const countrySlug = new Map();
  const usedCountrySlugs = new Set();
  for (const c of countries) {
    let sl = slugify(c.name);
    if (usedCountrySlugs.has(sl)) sl = `${sl}-${c.id}`;
    usedCountrySlugs.add(sl);
    countrySlug.set(c.id, sl);
  }

  const countryIngVecs = new Map();
  const countryTopIngs = new Map();
  const countryDishesMap = new Map();

  for (const c of countries) {
    const list = engine.searchDishes('', { kitchenId: c.id, limit: 5000 });
    countryDishesMap.set(c.id, list);
    const raw = new Float64Array(nIng);
    const freq = new Map();
    const ingIndex = new Map(atlas.ingredients.map((name, idx) => [name, idx]));
    for (const d of list) {
      for (const ingName of d.ingredients || []) {
        const idx = ingIndex.get(ingName);
        if (idx !== undefined && idf[idx] > 0) {
          raw[idx] += 1;
          freq.set(ingName, (freq.get(ingName) || 0) + 1);
        }
      }
    }
    // TF-IDF weighting + L2 normalization
    let norm2 = 0;
    const invN = 1 / Math.max(1, list.length);
    for (let i = 0; i < nIng; i++) {
      if (raw[i] > 0) {
        const v = Math.sqrt(raw[i] * invN) * idf[i];
        raw[i] = v;
        norm2 += v * v;
      }
    }
    const invNorm = norm2 > 0 ? 1 / Math.sqrt(norm2) : 0;
    for (let i = 0; i < nIng; i++) raw[i] *= invNorm;
    countryIngVecs.set(c.id, raw);

    // Most distinctive ingredients for this country
    const scored = [...freq.entries()]
      .filter(([name]) => !['salt', 'water', 'oil', 'vegetable oil', 'sugar', 'black pepper', 'onion', 'garlic'].includes(name))
      .map(([name, cnt]) => ({ name, score: (cnt * invN) * (idf[ingIndex.get(name)] || 1) }))
      .sort((a, b) => b.score - a.score)
      .slice(0, 6)
      .map((x) => x.name);
    countryTopIngs.set(c.id, scored);
  }

  // Compute full 213 x 213 pairwise cosine similarity matrix
  const pairs = [];
  const countryNeighbors = new Map(countries.map((c) => [c.id, []]));
  const avgSimMap = new Map();

  for (let i = 0; i < countries.length; i++) {
    const a = countries[i];
    const va = countryIngVecs.get(a.id);
    let sumSim = 0;
    for (let j = 0; j < countries.length; j++) {
      if (i === j) continue;
      const b = countries[j];
      const vb = countryIngVecs.get(b.id);
      let dot = 0;
      for (let k = 0; k < nIng; k++) dot += va[k] * vb[k];
      sumSim += dot;
      const distKm = Math.round(haversineKm(a.lat, a.lon, b.lat, b.lon));
      countryNeighbors.get(a.id).push({ id: b.id, name: b.name, flag: b.flag, sim: dot, distKm });
      if (j > i) {
        // Compute top 3 shared distinctive ingredients
        const shared = [];
        for (let k = 0; k < nIng; k++) {
          if (va[k] > 0.04 && vb[k] > 0.04) {
            const nm = atlas.ingredients[k];
            if (!['salt', 'water', 'oil', 'vegetable oil', 'sugar', 'black pepper', 'onion', 'garlic', 'butter', 'flour', 'egg'].includes(nm)) {
              shared.push({ nm, w: va[k] * vb[k] });
            }
          }
        }
        shared.sort((x, y) => y.w - x.w);
        pairs.push({
          a: a.id, aName: a.name, aFlag: a.flag, aCont: a.continent,
          b: b.id, bName: b.name, bFlag: b.flag, bCont: b.continent,
          sim: dot,
          distKm,
          shared: shared.slice(0, 3).map((x) => x.nm),
        });
      }
    }
    avgSimMap.set(a.id, sumSim / (countries.length - 1));
    countryNeighbors.get(a.id).sort((x, y) => y.sim - x.sim);
  }

  pairs.sort((x, y) => y.sim - x.sim);
  const topPairs = pairs.slice(0, 25);
  const western = new Set(['us','ca','au','nz','gb','ie','fr','de','es','it','nl','be','ch','at','se','no','dk','fi','pt']);
  const distantTwins = pairs
    .filter((p) => p.distKm >= 4500 && p.aCont !== p.bCont && !(western.has(p.a) && western.has(p.b)))
    .slice(0, 15);
  const mostUnique = countries
    .map((c) => ({ ...c, avgSim: avgSimMap.get(c.id), topNeighbor: countryNeighbors.get(c.id)[0] }))
    .sort((a, b) => a.avgSim - b.avgSim)
    .slice(0, 15);

  // Global Icon Twin Matrix (6 icons x 8 diverse countries)
  const ICONS = [
    { name: 'Butter Chicken', targets: ['jp', 'th', 'mx', 'fr', 'et', 'ga', 'pe', 'br'] },
    { name: 'Tonkotsu Ramen', targets: ['vn', 'kr', 'my', 'cn', 'pl', 'pe', 'mx', 'ng'] },
    { name: 'Samosa', targets: ['fi', 'ar', 'pl', 'jp', 'et', 'br', 'tr', 'jm'] },
    { name: 'Tiramisu', targets: ['jp', 'in', 'mx', 'fr', 'tr', 'sz', 'br', 'bt'] },
    { name: 'Peruvian Ceviche', targets: ['jp', 'th', 'mx', 'ng', 'it', 'ph', 'ck', 'sc'] },
    { name: 'Polish Pierogi Ruskie', targets: ['jp', 'cn', 'ge', 'it', 'bt', 'kr', 'in', 'tr'] },
  ];
  const iconShowcase = [];
  for (const ic of ICONS) {
    const hits = engine.searchDishes(ic.name, { limit: 6 });
    const origin = hits.find((d) => d.name.toLowerCase() === ic.name.toLowerCase()) || hits[0];
    if (!origin) continue;
    const twins = [];
    for (const tid of ic.targets) {
      if (tid === origin.countryId) continue;
      const res = engine.transformFromOrigin(origin.id, { plane: 'globe', targetCountryId: tid, limit: 1 });
      const t = res?.primary?.dish;
      if (t) {
        twins.push({
          countryId: tid,
          countryName: countryById.get(tid)?.name || tid.toUpperCase(),
          flag: countryById.get(tid)?.flag || '',
          dishName: t.name,
          kinship: res.primary.relation?.kinshipLabel || 'Close Equivalent',
          url: deepLink(origin.name, tid),
        });
      }
    }
    iconShowcase.push({ originName: origin.name, originCountry: origin.countryName, twins });
  }

  // ------------------------------------------------------------------------
  // 1. Write Data Study Page -> app/public/study/index.html
  // ------------------------------------------------------------------------
  await fs.mkdir(path.join(PUBLIC_DIR, 'study'), { recursive: true });
  const explorerData = {};
  for (const c of countries) {
    const nb = countryNeighbors.get(c.id);
    const distant = nb.filter((x) => x.distKm >= 4500).slice(0, 3);
    explorerData[c.id] = {
      n: c.name,
      f: c.flag,
      s: countrySlug.get(c.id),
      d: c.dishCount,
      i: countryTopIngs.get(c.id).slice(0, 5),
      t: nb.slice(0, 5).map((x) => [x.id, x.name, x.flag, Math.round(x.sim * 100), x.distKm, countrySlug.get(x.id)]),
      r: distant.map((x) => [x.id, x.name, x.flag, Math.round(x.sim * 100), x.distKm, countrySlug.get(x.id)]),
    };
  }

  const studyBody = `
    <div class="eyebrow">FOODMAP.LOL DATA STUDY · ${TODAY}</div>
    <h1>The 213×213 World Cuisine Similarity Study</h1>
    <p>We analyzed <strong>${nDishes.toLocaleString()} authentic dishes across all ${countries.length} countries and territories</strong> (every nation populated with at least 16 dishes across all 4 courses) to mathematically measure which cuisines share the deepest culinary DNA — and which long-distance countries evolved shockingly similar kitchens thousands of kilometers apart.</p>

    <div class="stat-row">
      <div class="stat"><div class="stat-val">${nDishes.toLocaleString()}</div><div class="stat-lbl">Verified world dishes</div></div>
      <div class="stat"><div class="stat-val">${countries.length}</div><div class="stat-lbl">Countries &amp; territories</div></div>
      <div class="stat"><div class="stat-val">${pairs.length.toLocaleString()}</div><div class="stat-lbl">Country pairs measured</div></div>
      <div class="stat"><div class="stat-val">4,174</div><div class="stat-lbl">Multilingual ingredient synonyms</div></div>
    </div>

    <div class="cta-row">
      <a class="btn primary" href="/">Spin the Interactive 3D Globe ↗</a>
      <a class="btn" href="/cuisine/">Browse All 213 Country Guides</a>
      <a class="btn" href="/connect/">Connect via ChatGPT / Muse MCP</a>
    </div>

    <h2>Interactive Lookup: Find Any Country's Culinary Twins</h2>
    <p>Pick any of the 213 countries below to see its closest neighbors, surprise long-distance culinary twins (&gt;4,500 km away), and signature ingredients.</p>
    <select id="country-pick" aria-label="Choose a country">
      ${[...countries].sort((a, b) => a.name.localeCompare(b.name)).map((c) => `<option value="${c.id}"${c.id === 'jp' ? ' selected' : ''}>${esc(c.name)} (${c.dishCount} dishes)</option>`).join('')}
    </select>
    <div id="country-out" class="card" style="margin-top:12px;"></div>

    <h2>1. Most Surprising Long-Distance Culinary Twins (&gt; 4,500 km Apart)</h2>
    <p>Different continents, oceans apart — yet trade routes, diaspora history, and shared climates created remarkably overlapping pantries.</p>
    <table>
      <thead><tr><th>#</th><th>Country Pair</th><th>Distance</th><th>Similarity</th><th>Shared Signature Ingredients</th></tr></thead>
      <tbody>
        ${distantTwins
          .map(
            (p, idx) => `<tr>
              <td>${idx + 1}</td>
              <td><a href="/cuisine/${countrySlug.get(p.a)}/">${esc(p.aName)}</a> ↔ <a href="/cuisine/${countrySlug.get(p.b)}/">${esc(p.bName)}</a></td>
              <td style="font-family:var(--mono);font-size:12px;">${p.distKm.toLocaleString()} km</td>
              <td style="font-family:var(--mono);white-space:nowrap;"><span class="bar-bg"><span class="bar-fill" style="width:${Math.round(p.sim * 100)}%"></span></span>${(p.sim * 100).toFixed(1)}%</td>
              <td style="color:var(--muted);font-size:12.5px;">${esc(p.shared.join(', ') || 'regional aromatics')}</td>
            </tr>`,
          )
          .join('')}
      </tbody>
    </table>

    <h2>2. Top 25 Most Mathematically Similar Country Pairs on Earth</h2>
    <table>
      <thead><tr><th>#</th><th>Country Pair</th><th>Similarity</th><th>Distance</th><th>Shared Culinary Backbone</th></tr></thead>
      <tbody>
        ${topPairs
          .map(
            (p, idx) => `<tr>
              <td>${idx + 1}</td>
              <td><a href="/cuisine/${countrySlug.get(p.a)}/">${esc(p.aName)}</a> ↔ <a href="/cuisine/${countrySlug.get(p.b)}/">${esc(p.bName)}</a></td>
              <td style="font-family:var(--mono);white-space:nowrap;"><span class="bar-bg"><span class="bar-fill" style="width:${Math.round(p.sim * 100)}%"></span></span>${(p.sim * 100).toFixed(1)}%</td>
              <td style="font-family:var(--mono);font-size:12px;">${p.distKm.toLocaleString()} km</td>
              <td style="color:var(--muted);font-size:12.5px;">${esc(p.shared.join(', ') || 'staple aromatics')}</td>
            </tr>`,
          )
          .join('')}
      </tbody>
    </table>

    <h2>3. The 15 Most Singular (Distinctive) Cuisines on Earth</h2>
    <p>Countries with the lowest average ingredient overlap against the other 212 nations — truly one-of-a-kind culinary ecosystems.</p>
    <table>
      <thead><tr><th>#</th><th>Country</th><th>Avg Global Overlap</th><th>Closest Neighbor</th><th>Signature Pantry</th></tr></thead>
      <tbody>
        ${mostUnique
          .map(
            (c, idx) => `<tr>
              <td>${idx + 1}</td>
              <td><a href="/cuisine/${countrySlug.get(c.id)}/">${esc(c.name)}</a></td>
              <td style="font-family:var(--mono);">${(c.avgSim * 100).toFixed(1)}%</td>
              <td><a href="/cuisine/${countrySlug.get(c.topNeighbor.id)}/">${esc(c.topNeighbor.name)}</a> (${(c.topNeighbor.sim * 100).toFixed(0)}%)</td>
              <td style="color:var(--muted);font-size:12.5px;">${esc((countryTopIngs.get(c.id) || []).slice(0, 4).join(', '))}</td>
            </tr>`,
          )
          .join('')}
      </tbody>
    </table>

    <h2>4. Six Global Icons — Translated Around the World</h2>
    <p>Click any pair to open the live comparison directly on the 3D Globe.</p>
    <div class="grid">
      ${iconShowcase
        .map(
          (ic) => `<div class="card">
            <div class="meta">${esc(ic.originCountry.toUpperCase())}</div>
            <div class="card-title"><a href="${deepLink(ic.originName)}">${esc(ic.originName)}</a></div>
            <div style="display:flex;flex-direction:column;gap:5px;margin-top:8px;">
              ${ic.twins
                .map(
                  (t) => `<a href="${esc(t.url)}" style="display:flex;justify-content:space-between;gap:8px;font-size:12.5px;text-decoration:none;color:#e5e7eb;padding:4px 0;border-bottom:1px solid rgba(255,255,255,.05);">
                    <span><strong>${esc(t.countryName)}:</strong> ${esc(t.dishName)}</span>
                    <span style="color:var(--muted);font-family:var(--mono);font-size:10.5px;flex-shrink:0;">↗</span>
                  </a>`,
                )
                .join('')}
            </div>
          </div>`,
        )
        .join('')}
    </div>

    <h2>Methodology &amp; Open Data</h2>
    <p>Each country's culinary vector is built from TF-IDF weighted ingredient frequencies across all verified V15 catalog dishes (minimum 16 dishes per country, spanning savory mains, bowls/soups, fresh plates, vegetarian savory options, and desserts), normalized to unit L2 length and compared via cosine similarity across all ${pairs.length.toLocaleString()} country pairs. Dish-level translations use Foodmap.lol's FlavorNet V15 engine combining structure, cooking method, course polarity, flavor balance, and ingredient overlap. Open-licensed backbone data incorporates Wikidata (CC0), Wikipedia &amp; WorldCuisines (CC BY-SA 4.0), and Open Food Facts (ODbL 1.0).</p>
    <p><strong>For journalists &amp; researchers:</strong> Feel free to quote or link any findings above with attribution to <a href="https://foodmap.lol/study/">Foodmap.lol</a>, or query all ${nDishes.toLocaleString()} dishes live via our free public MCP endpoint at <a href="/connect/"><code>https://foodmap.lol/mcp</code></a>.</p>

    <script>
      const DATA = ${JSON.stringify(explorerData)};
      const sel = document.getElementById('country-pick');
      const out = document.getElementById('country-out');
      function render(id) {
        const c = DATA[id];
        if (!c) return;
        const row = (x) => '<a class="chip" href="/cuisine/' + x[5] + '/">' + x[1] + ' (' + x[3] + '%)</a>';
        out.innerHTML =
          '<div class="meta">' + c.d + ' AUTHENTIC DISHES · <a href="/cuisine/' + c.s + '/">OPEN FULL COUNTRY GUIDE ↗</a></div>' +
          '<h3 style="margin:4px 0 8px;">' + c.n + '</h3>' +
          '<div style="font-size:13px;color:var(--muted);margin-bottom:8px;"><strong>Closest culinary twins:</strong></div>' +
          '<div class="chips" style="margin-bottom:12px;">' + c.t.map(row).join('') + '</div>' +
          (c.r.length ? '<div style="font-size:13px;color:var(--muted);margin-bottom:8px;"><strong>Surprise distant twins (&gt;4,500 km):</strong></div><div class="chips" style="margin-bottom:12px;">' + c.r.map(row).join('') + '</div>' : '') +
          '<div style="font-size:12.5px;color:var(--muted);"><strong>Signature pantry:</strong> ' + c.i.join(', ') + '</div>';
      }
      sel.addEventListener('change', () => render(sel.value));
      render(sel.value);
    </script>
  `;

  await fs.writeFile(
    path.join(PUBLIC_DIR, 'study/index.html'),
    pageShell({
      title: 'The 213×213 World Cuisine Similarity Study — foodmap.lol',
      desc: `We mapped ${nDishes.toLocaleString()} authentic dishes across all ${countries.length} countries to find the world's closest culinary twins, long-distance flavor cousins, and most unique national cuisines.`,
      canonical: `${SITE}/study/`,
      jsonLd: {
        '@context': 'https://schema.org',
        '@type': 'Article',
        headline: 'The 213x213 World Cuisine Similarity Study',
        datePublished: TODAY,
        dateModified: TODAY,
        author: { '@type': 'Organization', name: 'Foodmap.lol (tensorfish)', url: SITE },
        publisher: { '@type': 'Organization', name: 'Foodmap.lol', url: SITE },
        description: `Mathematical analysis of ${nDishes} authentic dishes across ${countries.length} countries.`,
        mainEntityOfPage: `${SITE}/study/`,
      },
      body: studyBody,
    }),
  );

  // Save compact highlights JSON for the press pitch kit
  await fs.mkdir(PROMO_DIR, { recursive: true });
  await fs.writeFile(
    path.join(PROMO_DIR, 'study_highlights.json'),
    JSON.stringify({ generatedAt: TODAY, nDishes, nCountries: countries.length, topPairs: topPairs.slice(0, 10), distantTwins: distantTwins.slice(0, 10), mostUnique: mostUnique.slice(0, 10).map((c) => ({ name: c.name, avgSim: +(c.avgSim * 100).toFixed(1), closest: c.topNeighbor.name })), iconShowcase }, null, 2),
  );

  // ------------------------------------------------------------------------
  // 2. Select Top 500 Iconic Dishes for Individual SEO Pages
  // ------------------------------------------------------------------------
  const dishPageMap = new Map(); // dishId -> slug
  const usedDishSlugs = new Set();
  const selectedDishes = [];

  const addDishCandidate = (d) => {
    if (!d || dishPageMap.has(d.id) || selectedDishes.length >= 500) return;
    let sl = slugify(d.name);
    if (!sl || sl.length < 2) return;
    if (usedDishSlugs.has(sl)) sl = `${sl}-${d.countryId}`;
    if (usedDishSlugs.has(sl)) return;
    usedDishSlugs.add(sl);
    dishPageMap.set(d.id, sl);
    selectedDishes.push(d);
  };

  // Priority 1: featured dishes + #1 iconic dish from every single one of the 213 countries!
  for (const d of engine.getFeaturedDishes()) addDishCandidate(d);
  for (const c of countries) {
    const list = countryDishesMap.get(c.id) || [];
    if (list[0]) addDishCandidate(list[0]);
  }
  // Priority 2: #2 and #3 dishes from top countries until we reach 500
  const countriesBySize = [...countries].sort((a, b) => b.dishCount - a.dishCount);
  for (let rank = 1; rank <= 6 && selectedDishes.length < 500; rank++) {
    for (const c of countriesBySize) {
      const list = countryDishesMap.get(c.id) || [];
      if (list[rank]) addDishCandidate(list[rank]);
      if (selectedDishes.length >= 500) break;
    }
  }

  // ------------------------------------------------------------------------
  // 3. Write 213 Country Cuisine Pages + /cuisine/ Directory
  // ------------------------------------------------------------------------
  const cuisineRoot = path.join(PUBLIC_DIR, 'cuisine');
  await fs.mkdir(cuisineRoot, { recursive: true });

  const byContinent = new Map();
  for (const c of [...countries].sort((a, b) => a.name.localeCompare(b.name))) {
    const cont = c.continent || 'World';
    if (!byContinent.has(cont)) byContinent.set(cont, []);
    byContinent.get(cont).push(c);
  }

  const cuisineIndexBody = `
    <div class="eyebrow">WORLD CULINARY INDEX · ${countries.length} COUNTRIES · ${nDishes.toLocaleString()} DISHES</div>
    <h1>Explore All ${countries.length} World Cuisines</h1>
    <p>Every country and territory in Foodmap.lol includes at least 16 verified dishes spanning savory mains, bowls &amp; soups, fresh plates, vegetarian savory options, and desserts.</p>
    <div class="cta-row">
      <a class="btn primary" href="/">Open Interactive 3D Globe ↗</a>
      <a class="btn" href="/study/">Read the 213×213 Similarity Study</a>
    </div>
    ${[...byContinent.entries()]
      .sort((a, b) => a[0].localeCompare(b[0]))
      .map(
        ([cont, list]) => `
        <h2>${esc(cont)} (${list.length})</h2>
        <div class="chips" style="gap:7px;">
          ${list
            .map((c) => `<a class="chip" style="padding:5px 9px;font-size:12px;" href="/cuisine/${countrySlug.get(c.id)}/">${esc(c.name)} <span style="color:var(--muted);">(${c.dishCount})</span></a>`)
            .join('')}
        </div>`,
      )
      .join('')}
  `;

  await fs.writeFile(
    path.join(cuisineRoot, 'index.html'),
    pageShell({
      title: `Explore All ${countries.length} World Cuisines — foodmap.lol`,
      desc: `Browse ${nDishes.toLocaleString()} authentic traditional dishes across all ${countries.length} countries and territories.`,
      canonical: `${SITE}/cuisine/`,
      jsonLd: {
        '@context': 'https://schema.org',
        '@type': 'CollectionPage',
        name: `World Cuisines Directory (${countries.length} Countries)`,
        url: `${SITE}/cuisine/`,
      },
      body: cuisineIndexBody,
    }),
  );

  for (const c of countries) {
    const sl = countrySlug.get(c.id);
    const dir = path.join(cuisineRoot, sl);
    await fs.mkdir(dir, { recursive: true });
    const dishes = countryDishesMap.get(c.id) || [];
    const topDishes = dishes.slice(0, 24);
    const street = dishes.filter(d => d.streetFood);
    const twins = (countryNeighbors.get(c.id) || []).slice(0, 6);
    const pantry = countryTopIngs.get(c.id) || [];
    const topName = topDishes[0]?.name || c.name;

    const body = `
      <div class="eyebrow">${esc((c.continent || 'WORLD').toUpperCase())} · ${c.dishCount} AUTHENTIC DISHES</div>
      <h1>${esc(c.name)} Cuisine: Traditional Dishes &amp; Culinary Twins</h1>
      <p>Discover <strong>${c.dishCount} authentic dishes from ${esc(c.name)}</strong>, explore its signature pantry (${esc(pantry.slice(0, 5).join(', ') || 'regional staples')}), and translate any dish from ${esc(c.name)} into 212 other countries on the interactive 3D Globe.</p>
      <div class="cta-row">
        <a class="btn primary" href="${esc(deepLink(topName))}">Explore ${esc(c.name)} on 3D Globe ↗</a>
        <a class="btn" href="/study/">213×213 Cuisine Similarity Study</a>
        <a class="btn" href="/cuisine/">All 213 Countries</a>
      </div>

      ${street.length ? `<h2>Street food in ${esc(c.name)}</h2>
        <div class="grid">${street.map(d => `<article class="card">
          <div class="card-title"><a href="${esc(deepLink(d.name))}&amp;variant=${engine.variants.idFor(d.id)}">${esc(d.name)}</a></div>
          <p class="blurb">${esc(d.blurb)}</p>
          <a class="chip" href="${esc(d.streetFood.source)}" rel="noreferrer">${esc(d.streetFood.place)} · Source ↗</a>
        </article>`).join('')}</div>` : ''}
      <h2>Closest Culinary Twin Countries to ${esc(c.name)}</h2>
      <div class="chips" style="gap:7px;margin-bottom:24px;">
        ${twins
          .map(
            (t) => `<a class="chip" style="padding:5px 10px;font-size:12px;" href="/cuisine/${countrySlug.get(t.id)}/">${esc(t.name)} · ${(t.sim * 100).toFixed(0)}% match</a>`,
          )
          .join('')}
      </div>

      <h2>Signature ${esc(c.name)} Dishes</h2>
      <div class="grid">
        ${topDishes
          .map((d) => {
            const dSlug = dishPageMap.get(d.id);
            const href = dSlug ? `/dish/${dSlug}/` : deepLink(d.name);
            return `<article class="card">
              <div class="meta">${esc(d.course)} · ${d.cookMinutes}m${d.isVegetarian ? ' · VEGETARIAN' : ''}</div>
              <div class="card-title"><a href="${esc(href)}">${esc(d.name)}</a></div>
              <p class="blurb">${esc(d.blurb)}</p>
              <div class="chips">
                ${(d.ingredients || []).slice(0, 4).map((ing) => `<span class="chip">${esc(ing)}</span>`).join('')}
                <a class="chip" style="border-color:var(--accent);color:#fff;" href="${esc(deepLink(d.name))}">3D Globe ↗</a>
              </div>
            </article>`;
          })
          .join('')}
      </div>
    `;

    await fs.writeFile(
      path.join(dir, 'index.html'),
      pageShell({
        title: `${c.name} Cuisine: ${c.dishCount} Traditional Dishes & Culinary Twins — foodmap.lol`,
        desc: `Explore ${c.dishCount} authentic dishes from ${c.name} (${topDishes.slice(0, 4).map((d) => d.name).join(', ')}), discover its closest culinary twin countries, and translate dishes across 213 nations.`,
        canonical: `${SITE}/cuisine/${sl}/`,
        jsonLd: {
          '@context': 'https://schema.org',
          '@type': 'CollectionPage',
          name: `${c.name} Cuisine — Traditional Dishes`,
          url: `${SITE}/cuisine/${sl}/`,
          mainEntity: {
            '@type': 'ItemList',
            numberOfItems: topDishes.length,
            itemListElement: topDishes.slice(0, 12).map((d, idx) => ({
              '@type': 'ListItem',
              position: idx + 1,
              name: d.name,
              url: dishPageMap.has(d.id) ? `${SITE}/dish/${dishPageMap.get(d.id)}/` : `${SITE}${deepLink(d.name)}`,
            })),
          },
        },
        body,
      }),
    );
  }

  // ------------------------------------------------------------------------
  // 4. Write Top 500 Iconic Dish SEO Pages -> app/public/dish/<slug>/index.html
  // ------------------------------------------------------------------------
  const dishRoot = path.join(PUBLIC_DIR, 'dish');
  await fs.mkdir(dishRoot, { recursive: true });
  const COMPARE_TARGETS = ['jp', 'it', 'mx', 'in', 'fr', 'th', 'et', 'br', 'tr', 'kr'];

  let dishPagesWithPhotos = 0;
  for (const d of selectedDishes) {
    const sl = dishPageMap.get(d.id);
    const dir = path.join(dishRoot, sl);
    await fs.mkdir(dir, { recursive: true });
    const cSlug = countrySlug.get(d.countryId);
    const photo = getDishPhoto(d.id);
    if (photo) dishPagesWithPhotos += 1;

    const targets = COMPARE_TARGETS.filter((id) => id !== d.countryId).slice(0, 8);
    const worldTwins = [];
    for (const tid of targets) {
      const res = engine.transformFromOrigin(d.id, { plane: 'globe', targetCountryId: tid, limit: 1 });
      const td = res?.primary?.dish;
      if (!td) continue;
      const rel = res.primary.relation || {};
      const swap = rel.arriving?.length
        ? rel.leaving?.length
          ? `Swaps ${rel.leaving.slice(0, 2).join(', ')} → ${rel.arriving.slice(0, 2).join(', ')}`
          : `Adds ${rel.arriving.slice(0, 2).join(', ')}`
        : '';
      worldTwins.push({
        countryId: tid,
        countryName: countryById.get(tid)?.name || tid.toUpperCase(),
        dishName: td.name,
        dishSlug: dishPageMap.get(td.id) || null,
        kinship: rel.kinshipLabel || 'Close Equivalent',
        cookMinutes: td.cookMinutes,
        blurb: td.blurb,
        swap,
        compareUrl: deepLink(d.name, tid),
      });
    }

    const isPortrait = Boolean(photo && photo.width > 0 && photo.height > 0 && photo.width / photo.height < 1.15);
    const photoHtml = photo
      ? `<figure class="dish-photo${isPortrait ? ' is-portrait' : ''}">
          <div class="dish-photo-frame">
            <img src="${esc(photo.src)}" alt="${esc(d.name)}" width="${photo.width}" height="${photo.height}" loading="eager" fetchpriority="high" decoding="async" onerror="this.closest('figure')?.remove()" />
          </div>
          <figcaption>
            <span>PHOTO · ${esc(photo.author)}</span>
            ${photo.fileUrl ? `<a href="${esc(photo.fileUrl)}" target="_blank" rel="noopener noreferrer">${esc(photo.license)} ↗</a>` : `<span class="dish-photo-lic">${esc(photo.license)}</span>`}
          </figcaption>
        </figure>`
      : '';

    const body = `
      <div class="eyebrow"><a href="/cuisine/${cSlug}/" style="color:var(--accent);text-decoration:none;">${esc(d.countryName.toUpperCase())}</a> · ${esc(d.course.toUpperCase())} · ${d.cookMinutes} MIN</div>
      <h1>${esc(d.name)}: World Culinary Twins &amp; Flavor Profile</h1>
      <p style="font-size:16px;color:#e5e7eb;">${esc(d.blurb)}</p>${photoHtml ? `\n      ${photoHtml}` : ''}

      <div class="chips" style="margin-bottom:18px;">
        <span class="chip">${esc(d.format)}</span>
        <span class="chip">${esc(d.craftLabel || d.craftId)} · ${d.cookMinutes}m</span>
        ${d.isVegetarian ? '<span class="chip veg">Vegetarian</span>' : ''}
        ${(d.ingredients || []).slice(0, 8).map((ing) => `<span class="chip">${esc(ing)}</span>`).join('')}
      </div>

      <div class="cta-row">
        <a class="btn primary" href="${esc(deepLink(d.name))}">Translate ${esc(d.name)} to Any of 213 Countries ↗</a>
        <a class="btn" href="/cuisine/${cSlug}/">More ${esc(d.countryName)} Dishes</a>
      </div>

      <h2>What Is the Equivalent of ${esc(d.name)} Around the World?</h2>
      <p>Foodmap.lol matches dishes across borders by cooking technique, flavor balance, course structure, and pantry DNA. Click any country below to compare side-by-side on the 3D Globe.</p>
      <div class="grid">
        ${worldTwins
          .map(
            (t) => `<article class="card">
              <div class="meta"><a href="/cuisine/${countrySlug.get(t.countryId)}/" style="color:var(--muted);text-decoration:none;">${esc(t.countryName.toUpperCase())}</a> · ${esc(t.kinship)} · ${t.cookMinutes}m</div>
              <div class="card-title"><a href="${esc(t.compareUrl)}">${esc(t.dishName)}</a></div>
              <p class="blurb">${esc(t.blurb)}</p>
              ${t.swap ? `<div class="meta" style="color:#93c5fd;">${esc(t.swap)}</div>` : ''}
            </article>`,
          )
          .join('')}
      </div>
    `;

    await fs.writeFile(
      path.join(dir, 'index.html'),
      pageShell({
        title: `${d.name} (${d.countryName}): Global Equivalents & Culinary Twins — foodmap.lol`,
        desc: `${d.blurb} Discover what ${d.name} becomes in Japan, Italy, Mexico, India, France, Ethiopia, Brazil, and 206 other countries on Foodmap.lol.`,
        canonical: `${SITE}/dish/${sl}/`,
        jsonLd: {
          '@context': 'https://schema.org',
          '@type': 'Recipe',
          name: d.name,
          description: d.blurb,
          ...(photo ? { image: photo.src } : {}),
          recipeCuisine: d.countryName,
          recipeCategory: d.course,
          cookTime: `PT${Math.max(1, d.cookMinutes || 20)}M`,
          recipeIngredient: (d.ingredients || []).slice(0, 12),
          url: `${SITE}/dish/${sl}/`,
        },
        extraCss: photo ? DISH_PHOTO_CSS : '',
        body,
      }),
    );
  }

  // ------------------------------------------------------------------------
  // 5. Write sitemap.xml & robots.txt
  // ------------------------------------------------------------------------
  const urls = [
    { loc: `${SITE}/`, prio: '1.0' },
    { loc: `${SITE}/study/`, prio: '0.9' },
    { loc: `${SITE}/connect/`, prio: '0.9' },
    { loc: `${SITE}/cuisine/`, prio: '0.9' },
    { loc: `${SITE}/privacy/`, prio: '0.3' },
    { loc: `${SITE}/terms/`, prio: '0.3' },
    ...countries.map((c) => ({ loc: `${SITE}/cuisine/${countrySlug.get(c.id)}/`, prio: '0.8' })),
    ...selectedDishes.map((d) => ({ loc: `${SITE}/dish/${dishPageMap.get(d.id)}/`, prio: '0.7' })),
  ];

  const sitemapXml = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${urls.map((u) => `  <url><loc>${u.loc}</loc><lastmod>${TODAY}</lastmod><priority>${u.prio}</priority></url>`).join('\n')}
</urlset>
`;
  await fs.writeFile(path.join(PUBLIC_DIR, 'sitemap.xml'), sitemapXml);

  const robotsTxt = `User-agent: *
Allow: /

Sitemap: ${SITE}/sitemap.xml
`;
  await fs.writeFile(path.join(PUBLIC_DIR, 'robots.txt'), robotsTxt);

  console.log(`✅ Generated Study (/study/index.html) + ${countries.length} Country SEO pages + ${selectedDishes.length} Dish SEO pages (${dishPagesWithPhotos} with verified photos) + sitemap.xml (${urls.length} URLs) + robots.txt`);
  console.log('Top 5 Long-Distance Twins (>4,500 km):');
  for (const p of distantTwins.slice(0, 5)) {
    console.log(`  - ${p.aName} <-> ${p.bName}: ${(p.sim * 100).toFixed(1)}% (${p.distKm} km) [${p.shared.join(', ')}]`);
  }
  console.log('Top 5 Most Singular Cuisines:');
  for (const c of mostUnique.slice(0, 5)) {
    console.log(`  - ${c.name}: ${(c.avgSim * 100).toFixed(1)}% avg global overlap (closest: ${c.topNeighbor.name})`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
