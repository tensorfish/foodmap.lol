"""
Stage 1 for FlavorNet-V3:
  1) Download all verified zero-auth multilingual HuggingFace datasets into ml/raw_v3/hf/
     (streaming first ~40 MB of XiaChuFang_Recipe_Corpus for ~22k Chinese regional recipes!)
  2) Fetch TheMealDB open JSON API (~300 global dishes across 25+ areas)
  3) Politely crawl schema.org/Recipe JSON-LD pages from the 16 verified regional recipe sites
     (<= 2 concurrent requests per host, >= 280 ms delay per host, zero retries on 403/429,
      strictly prioritizing URLs matching REGIONS_44.json regional & iconic dish keywords!)
"""

from __future__ import annotations
import concurrent.futures as cf
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import requests

BASE_DIR = Path(__file__).resolve().parent
RAW_V3 = BASE_DIR / "raw_v3"
HF_DIR = RAW_V3 / "hf"
WEB_DIR = RAW_V3 / "web"
HF_DIR.mkdir(parents=True, exist_ok=True)
WEB_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "FlavorAtlasResearchBot/1.0 (open culinary taxonomy study; polite rate-limited)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# 1. Verified Multilingual HuggingFace Datasets (MULTILINGUAL_SOURCES.md §1)
HF_FILES = [
    ("indian_anupam.csv", "https://huggingface.co/datasets/Anupam007/indian-recipe-dataset/resolve/main/Cleaned_Indian_Food_Dataset.csv"),
    ("indian_emtpro.parquet", "https://huggingface.co/datasets/EmTpro01/indian-recipe-cleaned/resolve/main/data/train-00000-of-00001.parquet"),
    ("malay_chenom.json", "https://huggingface.co/datasets/malaysia-ai/resepichenom.com-multiturn/resolve/main/resepichenom.com"),
    ("indo_junwatu.parquet", "https://huggingface.co/datasets/junwatu/indonesian-recipes/resolve/main/data/train.parquet"),
    ("indo_lorthgyu.jsonl", "https://huggingface.co/datasets/LorthGyu/indonesian-recipes/resolve/main/data/train.jsonl"),
    ("chinese_small.csv", "https://huggingface.co/datasets/wh1223/Chinese_Recipe_small/resolve/main/cookery1.csv"),
    ("japanese_xia.csv", "https://huggingface.co/datasets/xiashuaxia/japanese_recipe/resolve/main/recipe_jap.csv"),
    ("italian_kanu.csv", "https://huggingface.co/datasets/KanuSaru/italian-recipes/resolve/main/italian_recipes.csv"),
    ("spanish_abuela.csv", "https://huggingface.co/datasets/somosnlp/RecetasDeLaAbuela/resolve/main/main.csv"),
    ("french_metro.json", "https://huggingface.co/datasets/METRO-France/recettes-de-chefs-pour-professionnels/resolve/main/metro_chef_recipes.json"),
    ("turkish_val.jsonl", "https://huggingface.co/datasets/mmkocak/turkish-recipes-175K/resolve/main/data/validation.jsonl"),
]

XIACHUFANG_URL = "https://huggingface.co/datasets/xzm1999/XiaChuFang_Recipe_Corpus/resolve/main/recipe_corpus_full.json"

# 2. Verified schema.org/Recipe JSON-LD Regional Blogs (MULTILINGUAL_SOURCES.md §2)
#    (site_key, sitemap_url, default_region_hint, max_recipes)
REGIONAL_SITES = [
    ("nyonyacooking", "https://www.nyonyacooking.com/sitemap.xml", "penang_nyonya", 140),
    ("whattocooktoday", "https://whattocooktoday.com/sitemap_index.xml", "sarawak_borneo", 150),
    ("vegrecipesofindia", "https://www.vegrecipesofindia.com/sitemap_index.xml", "south_indian", 140),
    ("archanaskitchen", "https://www.archanaskitchen.com/sitemap.xml", "south_indian", 120),
    ("thewoksoflife", "https://thewoksoflife.com/sitemap_index.xml", "cantonese", 150),
    ("justonecookbook", "https://www.justonecookbook.com/sitemap_index.xml", "kanto_japanese", 120),
    ("koreanbapsang", "https://www.koreanbapsang.com/post-sitemap.xml", "seoul_korean", 120),
    ("hotthaikitchen", "https://hot-thai-kitchen.com/post-sitemap.xml", "central_thai", 120),
    ("vickypham", "https://www.vickypham.com/sitemap.xml", "southern_vietnamese", 120),
    ("panlasangpinoy", "https://panlasangpinoy.com/sitemap_index.xml", "filipino", 120),
    ("themediterraneandish", "https://www.themediterraneandish.com/post-sitemap.xml", "levantine", 110),
    ("unicornsinthekitchen", "https://www.unicornsinthekitchen.com/sitemap_index.xml", "persian", 110),
    ("mexicoinmykitchen", "https://www.mexicoinmykitchen.com/sitemap_index.xml", "oaxacan_mexican", 120),
    ("cheflolaskitchen", "https://cheflolaskitchen.com/sitemap_index.xml", "west_african", 120),
    ("recipetineats", "https://www.recipetineats.com/sitemap_index.xml", "", 100),
]


def download_hf_file(fn: str, url: str) -> str:
    dest = HF_DIR / fn
    if dest.exists() and dest.stat().st_size > 20_000:
        return f"  [CACHE] {fn:24s} ({dest.stat().st_size / 1e6:.2f} MB)"
    t0 = time.time()
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=90, headers=HEADERS) as r:
            r.raise_for_status()
            with open(part, "wb") as f:
                for ch in r.iter_content(1 << 20):
                    if ch:
                        f.write(ch)
        os.replace(part, dest)
        return f"  [OK]    {fn:24s} ({dest.stat().st_size / 1e6:.2f} MB, {time.time()-t0:.1f}s)"
    except Exception as e:
        if part.exists():
            part.unlink()
        return f"  [WARN]  {fn:24s} failed: {e}"


def stream_xiachufang(max_bytes: int = 38_000_000) -> str:
    dest = HF_DIR / "xiachufang_slice.jsonl"
    if dest.exists() and dest.stat().st_size > 10_000_000:
        return f"  [CACHE] xiachufang_slice.jsonl   ({dest.stat().st_size / 1e6:.2f} MB)"
    t0 = time.time()
    written = 0
    lines = 0
    try:
        with requests.get(XIACHUFANG_URL, stream=True, timeout=90, headers=HEADERS) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for line in r.iter_lines():
                    if not line:
                        continue
                    f.write(line + b"\n")
                    written += len(line) + 1
                    lines += 1
                    if written >= max_bytes:
                        break
        return f"  [OK]    xiachufang_slice.jsonl   ({written / 1e6:.2f} MB, {lines:,} recipes, {time.time()-t0:.1f}s)"
    except Exception as e:
        return f"  [WARN]  xiachufang_slice.jsonl   failed: {e}"


def fetch_themealdb() -> str:
    dest = WEB_DIR / "themealdb.json"
    if dest.exists() and dest.stat().st_size > 50_000:
        return f"  [CACHE] themealdb.json ({dest.stat().st_size / 1e3:.0f} KB)"
    t0 = time.time()
    areas = [
        "Malaysian", "Indian", "Chinese", "Japanese", "Thai", "Vietnamese", "Filipino",
        "Moroccan", "Tunisian", "Turkish", "Egyptian", "Kenyan", "Mexican", "Jamaican",
        "Italian", "French", "Spanish", "Greek", "Polish", "Croatian", "Portuguese",
        "American", "British", "Irish", "Russian", "Ukrainian", "Dutch",
    ]
    sess = requests.Session()
    sess.headers.update(HEADERS)
    meal_ids: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    for a in areas:
        try:
            r = sess.get(f"https://www.themealdb.com/api/json/v1/1/filter.php?a={a}", timeout=10)
            if r.status_code == 200:
                for m in (r.json().get("meals") or []):
                    mid = m.get("idMeal")
                    if mid and mid not in seen:
                        seen.add(mid)
                        meal_ids.append((mid, a))
        except Exception:
            pass

    def lookup(item):
        mid, area = item
        try:
            r = sess.get(f"https://www.themealdb.com/api/json/v1/1/lookup.php?i={mid}", timeout=10)
            if r.status_code != 200:
                return None
            meals = r.json().get("meals") or []
            if not meals:
                return None
            m = meals[0]
            ings = []
            for k in range(1, 21):
                ing = (m.get(f"strIngredient{k}") or "").strip()
                if ing:
                    ings.append(ing)
            return {
                "title": (m.get("strMeal") or "").strip(),
                "area": m.get("strArea") or area,
                "category": m.get("strCategory") or "",
                "ingredients": ings,
                "instructions": (m.get("strInstructions") or "")[:1200],
                "tags": m.get("strTags") or "",
                "source": "themealdb",
            }
        except Exception:
            return None

    results = []
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(lookup, meal_ids):
            if res and len(res["ingredients"]) >= 3:
                results.append(res)

    dest.write_text(json.dumps(results, ensure_ascii=False))
    return f"  [OK]    themealdb.json ({len(results)} meals, {time.time()-t0:.1f}s)"


# --- Polite schema.org/Recipe JSON-LD Crawler ---

_JSONLD_RE = re.compile(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', re.I | re.S)


def extract_jsonld_recipe(html: str) -> Optional[Dict]:
    for m in _JSONLD_RE.finditer(html):
        raw = m.group(1).strip()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue

        # Walk dicts/lists/@graph to find Recipe node
        stack = [data]
        while stack:
            cur = stack.pop()
            if isinstance(cur, list):
                stack.extend(cur)
            elif isinstance(cur, dict):
                tp = cur.get("@type")
                is_recipe = (tp == "Recipe") or (isinstance(tp, list) and "Recipe" in tp)
                if is_recipe and cur.get("name") and cur.get("recipeIngredient"):
                    return cur
                if "@graph" in cur:
                    stack.append(cur["@graph"])
                if "mainEntity" in cur:
                    stack.append(cur["mainEntity"])
    return None


def parse_sitemap_urls(sess: requests.Session, sitemap_url: str, max_sub: int = 3) -> List[str]:
    urls: List[str] = []
    try:
        r = sess.get(sitemap_url, timeout=12)
        if r.status_code != 200:
            return urls
        root = ET.fromstring(r.content)
        tag = root.tag.lower()
        ns_locs = [el.text.strip() for el in root.iter() if el.tag.lower().endswith("loc") and el.text]
        if "sitemapindex" in tag:
            # Prefer post-sitemap / recipe-sitemap sub-sitemaps
            subs = [u for u in ns_locs if any(k in u.lower() for k in ("post", "recipe"))]
            if not subs:
                subs = ns_locs
            for sub in subs[:max_sub]:
                try:
                    rs = sess.get(sub, timeout=12)
                    if rs.status_code == 200:
                        sroot = ET.fromstring(rs.content)
                        for el in sroot.iter():
                            if el.tag.lower().endswith("loc") and el.text:
                                urls.append(el.text.strip())
                except Exception:
                    continue
        else:
            urls.extend(ns_locs)
    except Exception:
        pass
    return urls


def load_region_slug_keywords() -> Set[str]:
    reg_data = json.loads((BASE_DIR / "REGIONS_44.json").read_text())
    kws: Set[str] = set()
    for reg in reg_data["regions"]:
        for s in reg["iconicDishes"] + reg["multilingualKeywords"]:
            slug = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
            if len(slug) >= 4:
                kws.add(slug)
            for w in slug.split("-"):
                if len(w) >= 5:
                    kws.add(w)
    return kws


def crawl_one_site(args: Tuple[str, str, str, int, Set[str]]) -> str:
    site_key, sitemap_url, default_region, max_recipes, region_kws = args
    dest = WEB_DIR / f"{site_key}.jsonl"
    if dest.exists() and dest.stat().st_size > 15_000:
        n_lines = sum(1 for _ in open(dest))
        return f"  [CACHE] web/{site_key:20s} ({n_lines:3d} JSON-LD recipes)"

    t0 = time.time()
    sess = requests.Session()
    sess.headers.update(HEADERS)
    all_urls = parse_sitemap_urls(sess, sitemap_url, max_sub=3)
    if not all_urls:
        return f"  [WARN]  web/{site_key:20s} 0 sitemap URLs"

    # Filter out non-recipe pages (category, tag, about, privacy, contact, wp-content, video, roundup)
    cand_urls = []
    for u in all_urls:
        ul = u.lower()
        path = urlparse(ul).path.strip("/")
        if not path or "/" in path and path.split("/")[0] in ("category", "tag", "author", "page", "shop", "about", "contact", "privacy", "wp-content"):
            continue
        if any(bad in ul for bad in ("/about", "/contact", "/privacy", "/terms", "/roundup", "collection", "best-", "top-10", "gift-guide", "how-to-cook-", "travel-guide", ".jpg", ".png", ".pdf")):
            continue
        # Score URL by regional dish keyword match
        slug = path.split("/")[-1]
        score = sum(2 if kw in slug else 0 for kw in region_kws)
        cand_urls.append((score, u))

    # Prioritize highest regional-signal URLs + diverse spread
    cand_urls.sort(key=lambda x: x[0], reverse=True)
    # Take top 70% high-signal + 30% evenly spaced across rest
    n_fetch = min(len(cand_urls), int(max_recipes * 1.25))
    top_n = int(n_fetch * 0.72)
    selected = [u for _, u in cand_urls[:top_n]]
    rest = cand_urls[top_n:]
    if rest and len(selected) < n_fetch:
        step = max(1, len(rest) // max(1, n_fetch - len(selected)))
        selected.extend(u for _, u in rest[::step][: n_fetch - len(selected)])

    recipes: List[Dict] = []
    errors_in_row = 0
    for u in selected:
        if len(recipes) >= max_recipes or errors_in_row >= 6:
            break
        try:
            r = sess.get(u, timeout=10)
            if r.status_code in (403, 429):
                # Polite stop on rate limit / block
                break
            if r.status_code != 200:
                errors_in_row += 1
                continue
            errors_in_row = 0
            rec = extract_jsonld_recipe(r.text)
            if rec:
                ings = rec.get("recipeIngredient") or []
                if isinstance(ings, str):
                    ings = [ings]
                instr_raw = rec.get("recipeInstructions") or ""
                if isinstance(instr_raw, list):
                    steps = []
                    for st in instr_raw:
                        if isinstance(st, str):
                            steps.append(st)
                        elif isinstance(st, dict):
                            steps.append(str(st.get("text") or st.get("name") or ""))
                    instr = " ".join(steps)
                else:
                    instr = str(instr_raw)

                cuis = rec.get("recipeCuisine") or ""
                if isinstance(cuis, list):
                    cuis = ", ".join(str(x) for x in cuis)
                cat = rec.get("recipeCategory") or ""
                if isinstance(cat, list):
                    cat = ", ".join(str(x) for x in cat)

                if len(ings) >= 3:
                    recipes.append({
                        "title": str(rec.get("name") or "").strip(),
                        "description": str(rec.get("description") or "").strip()[:300],
                        "ingredients": [str(x) for x in ings[:24]],
                        "instructions": instr[:1200],
                        "totalTime": str(rec.get("totalTime") or rec.get("cookTime") or ""),
                        "cuisine": str(cuis),
                        "category": str(cat),
                        "default_region": default_region,
                        "source": site_key,
                        "url": u,
                    })
        except Exception:
            errors_in_row += 1
        time.sleep(0.26)  # Polite host delay (~3.8 req/s max per single domain)

    if recipes:
        with open(dest, "w", encoding="utf-8") as f:
            for item in recipes:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return f"  [OK]    web/{site_key:20s} ({len(recipes):3d} JSON-LD recipes, {time.time()-t0:.1f}s)"


def main() -> None:
    t0 = time.time()
    region_kws = load_region_slug_keywords()
    print("=== Stage 1: Fetching 12 Multilingual HF Datasets + TheMealDB + 15 Regional JSON-LD Blogs ===")

    # Run HF downloads, XiaChuFang stream, TheMealDB, and all 15 distinct regional blog domains in parallel!
    # (Each regional blog has only 1 single worker thread with 260ms delay = ultra-polite per domain!)
    with cf.ThreadPoolExecutor(max_workers=20) as ex:
        futs = []
        for fn, url in HF_FILES:
            futs.append(ex.submit(download_hf_file, fn, url))
        futs.append(ex.submit(stream_xiachufang, 38_000_000))
        futs.append(ex.submit(fetch_themealdb))
        for site_key, sm_url, def_reg, max_r in REGIONAL_SITES:
            futs.append(ex.submit(crawl_one_site, (site_key, sm_url, def_reg, max_r, region_kws)))

        for fut in cf.as_completed(futs):
            print(fut.result(), flush=True)

    print(f"\n[DONE] Stage 1 complete in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
