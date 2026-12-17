import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { buildVariantIndex } from '../app/public/js/identity.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const ATLAS_PATH = path.join(ROOT, 'app/public/model/atlas.json');
const MANIFEST_PATH = path.join(ROOT, 'app/public/data/dish_images.json');

const ALLOWED_LICENSE_RE = /^(?:CC0|Public domain|CC BY(?:-SA)?(?: \d+\.\d+)?|FAL)$/;
const STANDARD_THUMB_WIDTHS = new Set([20, 40, 60, 120, 250, 330, 500, 960, 1280, 1920, 3840]);
const VALID_IMAGE_EXT_RE = /\.(?:jpe?g|png|webp)$/i;
const FORBIDDEN_EXT_RE = /\.(?:svg|gif|pdf|djvu|ogg|ogv|webm|tiff?)(?:\?|$)/i;

// Attribution hygiene regression guard (catches unexpanded templates, boilerplate, raw URLs, HTML, wiki suffixes, interwiki User:)
const BAD_AUTHOR_RE =
  /\{\{\{|\}\}\}|no machine-readable|https?:\/\/|original uploader|(?:at|on|from)\s+.*wikipedia|<[^>]+>|unknown photographer|unknown author|\banonymous\b|i would appreciate|derivative work|\(utc\)|transferred from|camera location|(?:^|[\s(/])(?:w:)?(?:[a-z-]+:)?user:/i;

// Non-food / raw / unsuitable filename regression guard (audited P0s)
const BAD_NON_FOOD_FILE_RE =
  /time_series|aquaculture|siluriformes|companion_planting|recipe\.png$|femme_kanak|vendeuses_|chimmichurri_vendor|shop_in_the_old_souk|being_sliced|cutting_lerotse|uncooked|cochinillos-mercado|schweinebauch|philly_cream_cheese|zizania_palustris|zamia_integrifolia|peeps_candy|wikidata.*birthday|national_school_lunch|loomi_at_market|being_made_in_a_pan/i;

// Audited P0 wrong-dish regressions: variantId -> disallowed wrong filename substring
const DISALLOWED_VID_MATCHES = {
  'v1-nz-new-zealand-mince-and-cheese-pie': 'mince_pie.jpg',
  'v1-au-salt-and-pepper-squid': 'red_wine_&_stuffed_squid',
  'v1-cu-lech_f3_n-asado': '7520santa_rita',
  'v1-do-pollo-guisado': 'arroz-con-pollo.jpg',
  'v1-pe-escabeche-de-pollo': 'arroz-con-pollo.jpg',
  'v1-mx-oaxacan-mole-negro': 'chickredmole.jpg',
  'v1-mx-escabeche-oriental-de-pollo': 'trucha_en_escabeche.jpg',
  'v1-vn-ca-kho-to': 'thit-kho-tieu-1.jpg',
  'v1-lc-saint-lucian-roti': 'chapati_being_made_in_a_pan',
  'v1-tt-buss-up-shut-roti': 'chapati_being_made_in_a_pan',
  'v1-gb-welsh-cakes': 'jaffa_cake.jpg',
  'v1-gb-welsh-cookies': 'koekjestrommel_open.jpg',
  'v1-us-new-england-dinner': 'rumpsteak.jpg',
  'v1-sz-swazi-goat-stew': 'mangú_with_veggie_meat.jpg',
  'v1-jo-jordanian-hareesa-_28_sweet-semolina-almond-cake_29_': 'armenian_harisa.jpg',
  'v1-ph-chicken-adobo': 'lomo_en_adobo-2009.jpg',
  'v1-al-albanian-fried-meatballs': 'soup_with_meatballs-01.jpg',
  'v1-se-swedish-meatballs': 'soup_with_meatballs-01.jpg',
  'v1-iq-tebit-_28_iraqi-stuffed-spiced-chicken_29_': 'chol_001.jpg',
  'v1-ga-gabonese-riz-au-gras-de-libreville-_28_spiced-rice_29_': 'spiced_indian_basmati_rice_dish.jpg',
  'v1-ro-romanian-lemon-cake': 'piece_of_chocolate_cake',
  'v1-ws-samoan-poi': 'mango_ka_shake.png',
  'v1-ec-encebollado': 'salsa_mexicana.jpg',
  'v1-eg-kishk': 'fromage_kyrghize.jpg',
  'v1-za-cape-malay-yellow-rice-with-raisins': 'afghani_lamb_kebab.jpg',
  'v1-gb-butter-scotch-pie': 'scotch_pie.jpg',
  'v1-ca-maple-butter-tarts': 'maple_butter.jpg',
  'v1-us-buffalo-wing-pizza': 'buffalo_wings-01.jpg',
  'v1-ph-dulce-de-leche-flan': 'dulcedeleche.jpg',
  'v1-mx-carne-asada-burritos': 'carne_asada',
  'v1-jp-rice-cracker-soup': 'arare_rice_crackers',
  'v1-kr-sundae': 'strawberrysundae',
  'v1-td-boule-_28_chadian-millet-porridge-with-beef-sauce_29_': 'boule_de_campagne',
};

const MAX_IMAGE_REUSE = 8;

function commonsFileFromPath(relPath) {
  const parts = String(relPath || '').split('/');
  if (parts[0] === 'thumb' && parts.length >= 4) return parts[3];
  if (parts.length >= 3) return parts[2];
  return parts[parts.length - 1] || '';
}

test('dish_images.json schema, variantId parity, free licenses, author hygiene, and regression guards', async () => {
  const atlas = JSON.parse(await fs.readFile(ATLAS_PATH, 'utf8'));
  const rawBuf = await fs.readFile(MANIFEST_PATH);
  const gzBuf = zlib.gzipSync(rawBuf, { level: 9 });
  const manifest = JSON.parse(rawBuf.toString('utf8'));

  assert.equal(manifest.v, 1);
  assert.equal(manifest.base, 'https://upload.wikimedia.org/wikipedia/commons/');
  assert.equal(manifest.commons, 'https://commons.wikimedia.org/wiki/File:');
  assert.ok(Array.isArray(manifest.licenses) && manifest.licenses.length > 0);
  assert.ok(manifest.items && typeof manifest.items === 'object');

  // Verify gzip budget stays lightweight for silent background loading
  assert.ok(gzBuf.byteLength <= 262_144, `dish_images.json gzip too large: ${gzBuf.byteLength} bytes`);

  // Every license must be strictly free and commercially reusable (no NC/ND/Fair-use)
  for (const lic of manifest.licenses) {
    assert.match(lic, ALLOWED_LICENSE_RE, `Disallowed license in manifest: ${lic}`);
  }

  const variants = buildVariantIndex(atlas);
  const entries = Object.entries(manifest.items);
  assert.ok(entries.length >= 2500, `Expected >= 2500 verified photos, got ${entries.length}`);

  const countriesCovered = new Set();
  const featuredSet = new Set(atlas.featuredIds || []);
  const pathReuse = new Map();
  let featuredCovered = 0;

  for (const [vid, tuple] of entries) {
    const row = variants.rowFor(vid);
    assert.ok(Number.isInteger(row), `Orphan or mismatched variantId: ${vid}`);
    assert.ok(Array.isArray(tuple) && tuple.length === 5, `Malformed tuple for ${vid}`);

    const [relPath, author, licIdx, w, h] = tuple;
    assert.ok(
      typeof relPath === 'string' && relPath.length > 5 && !/[?#\s]/.test(relPath),
      `Invalid relPath for ${vid}: ${relPath}`
    );
    assert.ok(!FORBIDDEN_EXT_RE.test(relPath), `Forbidden non-photo file extension for ${vid}: ${relPath}`);

    // Validate commonsFileFromPath structure for both thumb/ (5 parts) and original (3 parts)
    const parts = relPath.split('/');
    if (relPath.startsWith('thumb/')) {
      assert.equal(parts.length, 5, `Expected 5 path segments for thumb/ path on ${vid}: ${relPath}`);
      assert.match(parts[1], /^[0-9a-f]$/i, `Invalid hash dir1 for ${vid}: ${relPath}`);
      assert.match(parts[2], /^[0-9a-f]{2}$/i, `Invalid hash dir2 for ${vid}: ${relPath}`);
      assert.match(parts[3], VALID_IMAGE_EXT_RE, `Invalid Commons file ext in thumb path for ${vid}: ${relPath}`);
      const m = parts[4].match(/^(\d+)px-/);
      assert.ok(m, `Expected <width>px- prefix in thumb path for ${vid}: ${relPath}`);
      assert.ok(STANDARD_THUMB_WIDTHS.has(Number(m[1])), `Non-standard Wikimedia thumb width ${m[1]}px for ${vid}`);
      assert.match(parts[4], VALID_IMAGE_EXT_RE, `Invalid thumb ext for ${vid}: ${relPath}`);
    } else {
      assert.equal(parts.length, 3, `Expected 3 path segments for original path on ${vid}: ${relPath}`);
      assert.match(parts[0], /^[0-9a-f]$/i, `Invalid hash dir1 for ${vid}: ${relPath}`);
      assert.match(parts[1], /^[0-9a-f]{2}$/i, `Invalid hash dir2 for ${vid}: ${relPath}`);
      assert.match(parts[2], VALID_IMAGE_EXT_RE, `Invalid Commons file ext for ${vid}: ${relPath}`);
    }

    const fileEncoded = commonsFileFromPath(relPath);
    const fileDecoded = decodeURIComponent(fileEncoded);
    assert.ok(fileDecoded.length > 4 && VALID_IMAGE_EXT_RE.test(fileDecoded), `Invalid decoded Commons file for ${vid}: ${fileDecoded}`);

    // Non-food / raw / unsuitable filename regression check
    assert.ok(!BAD_NON_FOOD_FILE_RE.test(fileDecoded), `Blocked non-food/unsuitable file for ${vid}: ${fileDecoded}`);

    // Audited P0 wrong-dish regression check
    const disallowedSub = DISALLOWED_VID_MATCHES[vid];
    if (disallowedSub) {
      assert.ok(
        !fileDecoded.toLowerCase().includes(disallowedSub),
        `Audited P0 wrong-dish regression for ${vid}: ${fileDecoded}`
      );
    }

    // Author hygiene check
    assert.ok(typeof author === 'string' && author.length > 0 && author.length <= 64, `Invalid author for ${vid}: ${author}`);
    assert.ok(!BAD_AUTHOR_RE.test(author), `Unhygienic author string for ${vid}: ${JSON.stringify(author)}`);
    if (!author.endsWith('…')) {
      const openP = (author.match(/\(/g) || []).length;
      const closeP = (author.match(/\)/g) || []).length;
      assert.equal(openP, closeP, `Unbalanced parentheses in author for ${vid}: ${JSON.stringify(author)}`);
    }

    // License & dimensions check
    assert.ok(Number.isInteger(licIdx) && licIdx >= 0 && licIdx < manifest.licenses.length, `Invalid license index for ${vid}`);
    assert.ok(Number.isInteger(w) && w >= 150 && w <= 2000, `Invalid width for ${vid}: ${w}`);
    assert.ok(Number.isInteger(h) && h >= 100 && h <= 2000, `Invalid height for ${vid}: ${h}`);
    const ar = w / h;
    assert.ok(ar >= 0.54 && ar <= 2.65, `Extreme aspect ratio ${ar.toFixed(2)} for ${vid}`);

    pathReuse.set(relPath, (pathReuse.get(relPath) || 0) + 1);

    const dish = atlas.dishes[row];
    countriesCovered.add(atlas.countries[dish[1]].iso2);
    if (featuredSet.has(row)) featuredCovered += 1;
  }

  // Max image reuse ceiling check
  let maxReuse = 0;
  let maxReusePath = '';
  for (const [p, count] of pathReuse.entries()) {
    if (count > maxReuse) {
      maxReuse = count;
      maxReusePath = p;
    }
  }
  assert.ok(
    maxReuse <= MAX_IMAGE_REUSE,
    `Excessive stock photo reuse (${maxReuse}x > ${MAX_IMAGE_REUSE}x) for ${maxReusePath}`
  );

  assert.ok(countriesCovered.size >= 200, `Expected >= 200 countries covered, got ${countriesCovered.size}`);
  assert.ok(featuredCovered >= 180, `Expected >= 180 featured dishes covered, got ${featuredCovered}`);
});
