"""
foodmap.lol V10 — Polite Global 195-Country Recipe Harvester (FlavorNet-V7)
Harvests authentic recipes across ALL 195 countries & 294 regions from:
  1. 12 Encyclopedic 195-Country Culinary Sites (SCRAPE_MANIFEST_V7.json)
  2. 50 Regional Specialist Sites (JSON-LD + Clean-HTML fallback extractor)
  3. 78 Wikibooks Cookbook MediaWiki API categories

Strictly polite: clean User-Agent, 1 req/host with sleep, timeout=8s,
per-site wall-clock cap, skips 401/403/404/429/503 gracefully, never bypasses auth/CAPTCHAs.
Output: /Users/k/Development/tensorfish/foodmap.lol/ml/raw/scraped_v7.jsonl
"""

from __future__ import annotations

import html
import json
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import requests

ML_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = ML_DIR / "SCRAPE_MANIFEST_V7.json"
HIER_PATH = ML_DIR / "WORLD_HIERARCHY_V7.json"
OUT_JSONL = ML_DIR / "raw" / "scraped_v7.jsonl"

UA = "Mozilla/5.0 (compatible; FoodmapLolHarvester/7.0; +open-culinary-research)"
HEADERS = {
    "User-Agent": UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

BAD_URL_RE = re.compile(
    r"/(about|contact|privacy|terms|disclaimer|category|tag|author|page|search|shop|store|cookbook|"
    r"roundup|round-up|collection|meal-plan|best-\d+|top-\d+|\d+-best|\d+-recipes|\d+-ways|\d+-foods|"
    r"how-to-store|how-to-freeze|guide|travel|podcast|newsletter|subscribe|video|glossary|"
    r"frosting|icing|buttercream|spice-mix|spice-blend|seasoning-mix|dry-rub|salad-dressing|vinaigrette|"
    r"keto-|low-carb-|weight-watchers|air-fryer-|instant-pot-|crockpot-|slow-cooker-|thermomix-|"
    r"foods-to-try|what-to-eat|where-to-eat|restaurants-in|best-restaurants)",
    re.I,
)

JSONLD_RE = re.compile(
    r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
    re.I | re.S,
)
ISO_DUR_RE = re.compile(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?", re.I)

# Clean HTML extraction patterns (for sites without schema.org JSON-LD)
WPRM_ING_RE = re.compile(r'<li[^>]*class="[^"]*wprm-recipe-ingredient[^"]*"[^>]*>(.*?)</li>', re.I | re.S)
WPRM_INST_RE = re.compile(r'<li[^>]*class="[^"]*wprm-recipe-instruction[^"]*"[^>]*>(.*?)</li>', re.I | re.S)
WPRM_NAME_RE = re.compile(r'<h[1-4][^>]*class="[^"]*wprm-recipe-name[^"]*"[^>]*>(.*?)</h[1-4]>', re.I | re.S)
WPRM_CUIS_RE = re.compile(r'<span[^>]*class="[^"]*wprm-recipe-cuisine[^"]*"[^>]*>(.*?)</span>', re.I | re.S)

TASTY_ING_BLOCK_RE = re.compile(r'<div[^>]*class="[^"]*tasty-recipes-ingredients[^"]*"[^>]*>(.*?)</div>', re.I | re.S)
TASTY_INST_BLOCK_RE = re.compile(r'<div[^>]*class="[^"]*tasty-recipes-instructions[^"]*"[^>]*>(.*?)</div>', re.I | re.S)
TASTY_NAME_RE = re.compile(r'<h[1-4][^>]*class="[^"]*tasty-recipes-title[^"]*"[^>]*>(.*?)</h[1-4]>', re.I | re.S)

ITEMPROP_ING_RE = re.compile(r'<(?:li|p|span)[^>]*itemprop=["\'](?:recipeIngredient|ingredients)["\'][^>]*>(.*?)</(?:li|p|span)>', re.I | re.S)
ITEMPROP_INST_RE = re.compile(r'<(?:li|p|div)[^>]*itemprop=["\']recipeInstructions["\'][^>]*>(.*?)</(?:li|p|div)>', re.I | re.S)
ITEMPROP_CUIS_RE = re.compile(r'<[^>]*itemprop=["\']recipeCuisine["\'][^>]*>(.*?)</[^>]+>', re.I | re.S)

ING_HEADING_UL_RE = re.compile(
    r'<h[2-5][^>]*>[^<]*ingredients[^<]*</h[2-5]>.*?<ul[^>]*>(.*?)</ul>',
    re.I | re.S,
)
INST_HEADING_OL_RE = re.compile(
    r'<h[2-5][^>]*>[^<]*(?:instructions|directions|method|preparation)[^<]*</h[2-5]>.*?<(?:ol|ul)[^>]*>(.*?)</(?:ol|ul)>',
    re.I | re.S,
)
LI_RE = re.compile(r'<li[^>]*>(.*?)</li>', re.I | re.S)
H1_RE = re.compile(r'<h1[^>]*>(.*?)</h1>', re.I | re.S)
OG_TITLE_RE = re.compile(r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']', re.I)
ARTICLE_TAG_RE = re.compile(
    r'<meta[^>]+property=["\']article:(?:section|tag)["\'][^>]+content=["\']([^"\']+)["\']',
    re.I,
)
WP_CAT_CLASS_RE = re.compile(r'\b(?:category|cuisine|country|region)-([a-z0-9-]{3,35})\b', re.I)

write_lock = threading.Lock()


def strip_tags(s: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", s or "")
    txt = html.unescape(txt)
    return re.sub(r"\s+", " ", txt).strip()


def parse_iso_minutes(val: Any) -> Optional[int]:
    if not val:
        return None
    if isinstance(val, (int, float)):
        return int(val) if 3 <= int(val) <= 480 else None
    m = ISO_DUR_RE.search(str(val))
    if not m:
        return None
    days = int(m.group(1) or 0)
    hrs = int(m.group(2) or 0)
    mins = int(m.group(3) or 0)
    total = days * 1440 + hrs * 60 + mins
    return total if 3 <= total <= 480 else None


def flatten_instructions(inst: Any) -> str:
    if not inst:
        return ""
    if isinstance(inst, str):
        return strip_tags(inst)
    parts: List[str] = []
    if isinstance(inst, list):
        for item in inst:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
                elif "itemListElement" in item:
                    parts.append(flatten_instructions(item["itemListElement"]))
    elif isinstance(inst, dict):
        if "text" in inst:
            parts.append(str(inst["text"]))
        elif "itemListElement" in inst:
            parts.append(flatten_instructions(inst["itemListElement"]))
    return strip_tags(" ".join(parts))


def find_recipe_obj(obj: Any) -> Optional[Dict[str, Any]]:
    if isinstance(obj, dict):
        t = obj.get("@type")
        if t == "Recipe" or (isinstance(t, list) and "Recipe" in t):
            if obj.get("name") and obj.get("recipeIngredient"):
                return obj
        if "@graph" in obj and isinstance(obj["@graph"], list):
            for node in obj["@graph"]:
                r = find_recipe_obj(node)
                if r:
                    return r
        for v in obj.values():
            if isinstance(v, (dict, list)):
                r = find_recipe_obj(v)
                if r:
                    return r
    elif isinstance(obj, list):
        for item in obj:
            r = find_recipe_obj(item)
            if r:
                return r
    return None


def extract_jsonld_recipe(page_html: str) -> Optional[Dict[str, Any]]:
    for m in JSONLD_RE.finditer(page_html):
        blob = m.group(1).strip()
        if not blob or "Recipe" not in blob:
            continue
        try:
            data = json.loads(blob)
        except Exception:
            blob2 = re.sub(r"^\s*//.*$", "", blob, flags=re.M).strip()
            try:
                data = json.loads(blob2)
            except Exception:
                continue
        rec = find_recipe_obj(data)
        if rec:
            return rec
    return None


def extract_page_meta_tags(page_html: str) -> str:
    tags: List[str] = []
    for m in ARTICLE_TAG_RE.finditer(page_html[:35000]):
        val = html.unescape(m.group(1)).strip()
        if val and len(val) <= 45:
            tags.append(val)
    # Also pick up WP body/article category-* slugs
    for m in WP_CAT_CLASS_RE.finditer(page_html[:50000]):
        tok = m.group(1).replace("-", " ").strip()
        if len(tok) >= 3 and tok not in ("recipes", "recipe", "food", "uncategorized", "blog", "post", "posts"):
            tags.append(tok)
        if len(tags) >= 18:
            break
    # Deduplicate preserving order
    seen: Set[str] = set()
    out: List[str] = []
    for t in tags:
        tl = t.lower()
        if tl not in seen:
            seen.add(tl)
            out.append(t)
    return ", ".join(out[:14])


def extract_clean_html_recipe(page_html: str) -> Optional[Dict[str, Any]]:
    """Fallback HTML extractor for clean-html sites (WPRM, Tasty, microdata, or Ingredients UL)."""
    ings: List[str] = []
    inst_parts: List[str] = []
    title = ""
    cuisine = ""

    # 1. WPRM plugin markup
    wprm_ings = WPRM_ING_RE.findall(page_html)
    if len(wprm_ings) >= 3:
        ings = [strip_tags(x) for x in wprm_ings if strip_tags(x)]
        m_name = WPRM_NAME_RE.search(page_html)
        if m_name:
            title = strip_tags(m_name.group(1))
        m_cuis = WPRM_CUIS_RE.search(page_html)
        if m_cuis:
            cuisine = strip_tags(m_cuis.group(1))
        inst_parts = [strip_tags(x) for x in WPRM_INST_RE.findall(page_html) if strip_tags(x)]

    # 2. Tasty Recipes plugin markup
    if len(ings) < 3:
        m_tb = TASTY_ING_BLOCK_RE.search(page_html)
        if m_tb:
            t_ings = [strip_tags(x) for x in LI_RE.findall(m_tb.group(1)) if strip_tags(x)]
            if len(t_ings) >= 3:
                ings = t_ings
                m_tn = TASTY_NAME_RE.search(page_html)
                if m_tn:
                    title = strip_tags(m_tn.group(1))
                m_ti = TASTY_INST_BLOCK_RE.search(page_html)
                if m_ti:
                    inst_parts = [strip_tags(x) for x in LI_RE.findall(m_ti.group(1)) if strip_tags(x)]

    # 3. Microdata itemprop="recipeIngredient"
    if len(ings) < 3:
        ip_ings = [strip_tags(x) for x in ITEMPROP_ING_RE.findall(page_html) if strip_tags(x)]
        if len(ip_ings) >= 3:
            ings = ip_ings
            inst_parts = [strip_tags(x) for x in ITEMPROP_INST_RE.findall(page_html) if strip_tags(x)]
            m_ic = ITEMPROP_CUIS_RE.search(page_html)
            if m_ic:
                cuisine = strip_tags(m_ic.group(1))

    # 4. Semantic <h2>Ingredients</h2><ul><li> fallback
    if len(ings) < 3:
        m_ul = ING_HEADING_UL_RE.search(page_html)
        if m_ul:
            cand = [strip_tags(x) for x in LI_RE.findall(m_ul.group(1)) if 2 <= len(strip_tags(x)) <= 160]
            if 3 <= len(cand) <= 45:
                ings = cand
                m_ol = INST_HEADING_OL_RE.search(page_html)
                if m_ol:
                    inst_parts = [strip_tags(x) for x in LI_RE.findall(m_ol.group(1)) if strip_tags(x)]

    if len(ings) < 3:
        return None

    if not title:
        m_h1 = H1_RE.search(page_html)
        if m_h1:
            title = strip_tags(m_h1.group(1))
    if not title:
        m_og = OG_TITLE_RE.search(page_html[:25000])
        if m_og:
            title = html.unescape(m_og.group(1)).strip()
            title = re.split(r"\s+[|\-–—]\s+", title)[0].strip()

    if not title or len(title) < 3 or len(title) > 120:
        return None

    return {
        "name": title,
        "recipeIngredient": ings[:35],
        "recipeInstructions": " ".join(inst_parts)[:1600],
        "recipeCuisine": cuisine,
        "recipeCategory": "",
        "keywords": "",
        "totalTime": None,
    }


def parse_sitemap_urls(
    session: requests.Session,
    url: str,
    depth: int = 0,
    max_sub_sitemaps: int = 4,
    max_urls: int = 2500,
) -> List[str]:
    try:
        resp = session.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return []
        text = resp.text
        if "<urlset" not in text and "<sitemapindex" not in text:
            return []
        root = ET.fromstring(resp.content)
        tag = root.tag.lower()
        ns = root.tag.split("}")[0] + "}" if "}" in root.tag else ""
        if tag.endswith("sitemapindex") and depth < 1:
            sub_sitemaps = []
            for sm in root.findall(f"{ns}sitemap"):
                loc = sm.find(f"{ns}loc")
                if loc is not None and loc.text:
                    u = loc.text.strip()
                    low = u.lower()
                    if any(k in low for k in ("post-sitemap", "posts-post", "recipe", "post_sitemap", "wprm", "dish")):
                        sub_sitemaps.append(u)
            urls: List[str] = []
            for sub in sub_sitemaps[:max_sub_sitemaps]:
                urls.extend(parse_sitemap_urls(session, sub, depth + 1, max_sub_sitemaps, max_urls))
                if len(urls) >= max_urls:
                    break
            return urls[:max_urls]
        else:
            out = []
            for uel in root.findall(f"{ns}url"):
                loc = uel.find(f"{ns}loc")
                if loc is not None and loc.text:
                    out.append(loc.text.strip())
                    if len(out) >= max_urls:
                        break
            return out
    except Exception:
        return []


def parse_wikibooks_wikitext(title: str, wikitext: str) -> Optional[Tuple[List[str], str]]:
    if not wikitext or len(wikitext) < 80:
        return None
    m_ing = re.search(
        r"==\s*Ingredients\s*==(.*?)(?:\n==[^=]|$)",
        wikitext,
        re.I | re.S,
    )
    if not m_ing:
        return None
    ing_lines = []
    for ln in m_ing.group(1).splitlines():
        s = ln.strip()
        if not s.startswith("*"):
            continue
        s = re.sub(r"^\*+\s*", "", s)
        s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", s)
        s = re.sub(r"\{\{[^}]+\}\}", "", s)
        s = re.sub(r"'{2,}", "", s).strip()
        if 2 <= len(s) <= 140:
            ing_lines.append(s)
    if len(ing_lines) < 3:
        return None

    m_proc = re.search(
        r"==\s*(?:Procedure|Directions|Instructions|Method|Preparation)\s*==(.*?)(?:\n==[^=]|$)",
        wikitext,
        re.I | re.S,
    )
    inst = ""
    if m_proc:
        raw = m_proc.group(1)
        raw = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", raw)
        raw = re.sub(r"\{\{[^}]+\}\}", "", raw)
        raw = re.sub(r"'{2,}", "", raw)
        inst = re.sub(r"\s+", " ", raw).strip()[:1600]
    return ing_lines[:30], inst


def load_already_seen_urls() -> Set[str]:
    seen_urls: Set[str] = set()
    for fn in ("scraped_v4.jsonl", "scraped_v5.jsonl", "scraped_v6.jsonl"):
        p = ML_DIR / "raw" / fn
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                u = json.loads(ln).get("url", "")
                if u:
                    seen_urls.add(u)
            except Exception:
                continue
    return seen_urls


def build_country_url_index(hier: Dict[str, Any]) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]], Set[str]]:
    """Build per-node token sets and rare-country priority tokens for smart sitemap ranking."""
    kw_by_id: Dict[str, Set[str]] = {}
    country_tokens: Dict[str, Set[str]] = {}
    rare_tokens: Set[str] = set()

    for c in hier["countries"]:
        cid = c["id"]
        toks: Set[str] = set()
        for src_str in [c["name"], c.get("shortName", "")] + list(c.get("keywords", [])) + list(c.get("iconicDishes", [])):
            s = str(src_str).lower().strip()
            if len(s) >= 4 and s.isascii():
                toks.add(s.replace(" ", "-"))
            for tok in re.split(r"[\s/_,'-]+", s):
                if len(tok) >= 4 and tok.isascii() and tok not in ("soup", "stew", "rice", "cake", "bread", "meat", "fish", "chicken", "beef", "pork", "salad", "curry", "fried", "baked", "roast", "grilled", "sweet", "spicy", "food", "dish", "recipe"):
                    toks.add(tok)
        kw_by_id[cid] = toks
        country_tokens[cid] = toks
        # Give extra boost to prominence 1-3 countries (rare / underserved countries!)
        if c.get("prominence", 3) <= 3:
            rare_tokens.update(toks)

    for r in hier["regions"]:
        rid = r["id"]
        toks = set()
        for src_str in [r["name"], r.get("city", "")] + list(r.get("keywords", [])) + list(r.get("iconicDishes", [])):
            s = str(src_str).lower().strip()
            if len(s) >= 4 and s.isascii():
                toks.add(s.replace(" ", "-"))
            for tok in re.split(r"[\s/_,'-]+", s):
                if len(tok) >= 4 and tok.isascii() and tok not in ("soup", "stew", "rice", "cake", "bread", "meat", "fish", "chicken", "beef", "pork", "salad", "curry", "fried", "baked", "roast", "grilled", "sweet", "spicy"):
                    toks.add(tok)
        kw_by_id[rid] = toks
        if r.get("parentCountryId") in country_tokens:
            country_tokens[r["parentCountryId"]].update(toks)

    return kw_by_id, country_tokens, rare_tokens


def score_url_v7(url: str, kw_set: Set[str], rare_tokens: Set[str], is_encyclopedic: bool) -> int:
    low = url.lower().rstrip("/")
    slug = low.split("/")[-1]
    parts = set(re.split(r"[-_/]+", low.split("://", 1)[-1]))
    score = 0
    if is_encyclopedic:
        # Strongly prioritize URLs mentioning rare countries or native iconic dishes!
        for tok in parts:
            if len(tok) >= 4:
                if tok in rare_tokens:
                    score += 6
                elif tok in kw_set:
                    score += 3
        if slug in rare_tokens:
            score += 8
    else:
        for tok in parts:
            if len(tok) >= 4 and tok in kw_set:
                score += 4
        for kw in kw_set:
            if "-" in kw and kw in slug:
                score += 6
    if "recipe" in slug or "recipes" in low:
        score += 1
    return score


def harvest_site_v7(
    site: Dict[str, Any],
    kw_set: Set[str],
    rare_tokens: Set[str],
    already_urls: Set[str],
    out_f,
) -> Tuple[str, int, int, str]:
    t_site = time.time()
    sid = site["id"]
    is_enc = bool(site.get("coversAll195Countries"))
    trust_tier = site.get("trustTier", "regional_strict")
    req_explicit = bool(site.get("requiresExplicitRegionMatch", True))
    target_countries = site.get("targetCountries", [])
    target_regions = site.get("targetRegions", [])

    # Balanced quotas & wall-clock caps so all 62 sites finish cleanly in ~4-5 min
    if is_enc:
        quota = min(int(site.get("targetQuota", 280)), 280)
        max_sec = 165.0
        max_sub = 8
        max_urls = 5500
    elif trust_tier == "lifestyle_guarded":
        quota = min(int(site.get("targetQuota", 90)), 90)
        max_sec = 75.0
        max_sub = 3
        max_urls = 1600
    else:
        quota = min(int(site.get("targetQuota", 145)), 145)
        max_sec = 95.0
        max_sub = 4
        max_urls = 2200

    session = requests.Session()
    urls = parse_sitemap_urls(
        session,
        site["verifiedPostSitemap"],
        max_sub_sitemaps=max_sub,
        max_urls=max_urls,
    )
    if (is_enc or len(urls) < quota * 2) and site.get("sitemapIndex") and site["sitemapIndex"] != site["verifiedPostSitemap"]:
        extra = parse_sitemap_urls(
            session,
            site["sitemapIndex"],
            max_sub_sitemaps=max_sub,
            max_urls=max_urls,
        )
        seen_e = set(urls)
        for u in extra:
            if u not in seen_e:
                seen_e.add(u)
                urls.append(u)

    clean_urls: List[str] = []
    seen_u: Set[str] = set()
    for u in urls:
        if u in seen_u or u in already_urls or BAD_URL_RE.search(u):
            continue
        if u.rstrip("/").count("/") < 3:
            continue
        seen_u.add(u)
        clean_urls.append(u)

    if not clean_urls:
        return sid, 0, 0, "no_urls"

    scored = [(score_url_v7(u, kw_set, rare_tokens, is_enc), idx, u) for idx, u in enumerate(clean_urls)]
    scored.sort(key=lambda x: (-x[0], x[1]))

    # For encyclopedic sites, take top 70% highest-scoring rare-country/native URLs + 30% strided across alphabet
    top_n = min(len(scored), int(quota * 1.65))
    if is_enc and len(scored) > top_n:
        n_top = int(top_n * 0.72)
        selected = [x[2] for x in scored[:n_top]]
        rem = scored[n_top:]
        step = max(1, len(rem) // max(1, (top_n - n_top)))
        selected.extend(x[2] for x in rem[::step][: (top_n - n_top)])
    else:
        selected = [x[2] for x in scored[:top_n]]

    kept = 0
    tried = 0
    consec_blocks = 0
    consec_misses = 0
    batch_lines: List[str] = []
    status_note = "ok"

    for u in selected:
        if kept >= quota:
            break
        if time.time() - t_site > max_sec:
            status_note = "time_cap"
            break
        tried += 1
        try:
            resp = session.get(u, headers=HEADERS, timeout=8)
            if resp.status_code in (401, 403, 429, 503):
                consec_blocks += 1
                if consec_blocks >= 3:
                    status_note = f"http_{resp.status_code}"
                    break
                continue
            if resp.status_code != 200:
                continue
            consec_blocks = 0
            page_html = resp.text

            rec = extract_jsonld_recipe(page_html)
            extracted_via = "jsonld"
            if not rec:
                rec = extract_clean_html_recipe(page_html)
                extracted_via = "html"
            if not rec:
                consec_misses += 1
                if consec_misses >= 25 and kept == 0:
                    status_note = "no_recipe_markup"
                    break
                continue
            consec_misses = 0

            title = strip_tags(str(rec.get("name", "")))
            raw_ings = rec.get("recipeIngredient") or []
            if isinstance(raw_ings, str):
                raw_ings = [raw_ings]
            ings = [strip_tags(str(x)) for x in raw_ings if strip_tags(str(x))]
            if not title or len(ings) < 3:
                continue

            total_m = parse_iso_minutes(rec.get("totalTime"))
            if total_m is None:
                p_m = parse_iso_minutes(rec.get("prepTime")) or 0
                c_m = parse_iso_minutes(rec.get("cookTime")) or 0
                total_m = (p_m + c_m) if (p_m + c_m) >= 5 else None

            cuis = rec.get("recipeCuisine")
            if isinstance(cuis, list):
                cuis = ", ".join(str(c) for c in cuis)
            cat = rec.get("recipeCategory")
            if isinstance(cat, list):
                cat = ", ".join(str(c) for c in cat)
            kw = rec.get("keywords")
            if isinstance(kw, list):
                kw = ", ".join(str(k) for k in kw)

            meta_tags = extract_page_meta_tags(page_html)

            record = {
                "title": title,
                "ingredients": ings[:35],
                "instructions": flatten_instructions(rec.get("recipeInstructions"))[:1600],
                "cookMinutes": total_m,
                "cuisineHint": str(cuis or ""),
                "categoryHint": str(cat or ""),
                "keywordsHint": str(kw or ""),
                "metaTags": meta_tags,
                "source": f"web7_{sid}",
                "trustTier": trust_tier,
                "requiresExplicitRegionMatch": req_explicit,
                "coversAll195Countries": is_enc,
                "extractedVia": extracted_via,
                "targetCountries": target_countries,
                "targetRegions": target_regions,
                "url": u,
            }
            batch_lines.append(json.dumps(record, ensure_ascii=False))
            kept += 1

            # Flush incrementally every 30 recipes so nothing is ever lost
            if len(batch_lines) >= 30:
                with write_lock:
                    out_f.write("\n".join(batch_lines) + "\n")
                    out_f.flush()
                batch_lines.clear()

            time.sleep(0.08)
        except Exception:
            continue

    if batch_lines:
        with write_lock:
            out_f.write("\n".join(batch_lines) + "\n")
            out_f.flush()

    return sid, kept, tried, status_note


def harvest_wikibooks_v7(categories: List[Dict[str, Any]], out_f) -> int:
    endpoint = "https://en.wikibooks.org/w/api.php"
    session = requests.Session()
    seen_titles: Set[str] = set()
    lines: List[str] = []

    for cat_entry in categories:
        cat = cat_entry["category"] if isinstance(cat_entry, dict) else str(cat_entry)
        target_countries = cat_entry.get("targetCountries", []) if isinstance(cat_entry, dict) else []
        target_regions = cat_entry.get("targetRegions", []) if isinstance(cat_entry, dict) else []
        try:
            r = session.get(
                endpoint,
                params={
                    "action": "query",
                    "list": "categorymembers",
                    "cmtitle": cat,
                    "cmlimit": 200,
                    "format": "json",
                },
                headers={"User-Agent": UA},
                timeout=10,
            )
            if r.status_code != 200:
                continue
            members = r.json().get("query", {}).get("categorymembers", [])
            titles = [
                m["title"]
                for m in members
                if m.get("title", "").startswith("Cookbook:") and m["title"] not in seen_titles
            ][:70]
            for b in range(0, len(titles), 25):
                batch = titles[b : b + 25]
                seen_titles.update(batch)
                r2 = session.get(
                    endpoint,
                    params={
                        "action": "query",
                        "prop": "revisions",
                        "rvprop": "content",
                        "rvslots": "main",
                        "titles": "|".join(batch),
                        "format": "json",
                    },
                    headers={"User-Agent": UA},
                    timeout=12,
                )
                if r2.status_code != 200:
                    continue
                for p in r2.json().get("query", {}).get("pages", {}).values():
                    pt = p.get("title", "")
                    revs = p.get("revisions") or []
                    if not revs:
                        continue
                    wtxt = revs[0].get("slots", {}).get("main", {}).get("*") or revs[0].get("*") or ""
                    parsed = parse_wikibooks_wikitext(pt, wtxt)
                    if not parsed:
                        continue
                    ings, inst = parsed
                    ct = re.sub(r"\s*\([^)]*\)$", "", re.sub(r"^Cookbook:", "", pt).strip()).strip()
                    if len(ct) < 3:
                        continue
                    cat_clean = cat.replace("Category:", "").replace(" recipes", "").strip()
                    lines.append(
                        json.dumps(
                            {
                                "title": ct,
                                "ingredients": ings,
                                "instructions": inst,
                                "cookMinutes": None,
                                "cuisineHint": cat_clean,
                                "categoryHint": "",
                                "keywordsHint": cat_clean,
                                "metaTags": cat_clean,
                                "source": "wikibooks_v7",
                                "trustTier": "encyclopedic_country_tagged",
                                "requiresExplicitRegionMatch": False,
                                "coversAll195Countries": False,
                                "extractedVia": "mediawiki",
                                "targetCountries": target_countries,
                                "targetRegions": target_regions,
                                "url": f"https://en.wikibooks.org/wiki/{pt.replace(' ', '_')}",
                            },
                            ensure_ascii=False,
                        )
                    )
                time.sleep(0.05)
        except Exception:
            continue

    if lines:
        with write_lock:
            out_f.write("\n".join(lines) + "\n")
            out_f.flush()
    return len(lines)


def main() -> None:
    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    hier = json.loads(HIER_PATH.read_text(encoding="utf-8"))
    already_urls = load_already_seen_urls()
    kw_by_id, country_tokens, rare_tokens = build_country_url_index(hier)

    all_global_kws: Set[str] = set()
    for toks in country_tokens.values():
        all_global_kws.update(toks)

    enc_sites = manifest.get("encyclopedicGlobalSites", [])
    spec_sites = manifest.get("regionalSpecialistSites", [])
    all_sites = enc_sites + spec_sites
    wb_cats = manifest.get("wikibooksMediaWikiApi", {}).get("verifiedCategories", [])

    print(
        f"=== foodmap.lol V10 Global Harvester: {len(enc_sites)} encyclopedic + "
        f"{len(spec_sites)} specialist + {len(wb_cats)} Wikibooks cats "
        f"(skipping {len(already_urls):,} previously harvested URLs) ===",
        flush=True,
    )

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(OUT_JSONL, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=24) as pool:
            futs = {}
            for s in all_sites:
                if s.get("coversAll195Countries"):
                    kws = all_global_kws
                else:
                    kws = set()
                    for cid in s.get("targetCountries", []):
                        kws.update(country_tokens.get(cid, set()))
                    for rid in s.get("targetRegions", []):
                        kws.update(kw_by_id.get(rid, set()))
                    if not kws:
                        kws = all_global_kws
                futs[pool.submit(harvest_site_v7, s, kws, rare_tokens, already_urls, out_f)] = s["id"]

            wb_fut = pool.submit(harvest_wikibooks_v7, wb_cats, out_f) if wb_cats else None

            for fut in as_completed(futs):
                sid, kept, tried, note = fut.result()
                total += kept
                print(
                    f"  [WEB7] {sid:28s}: {kept:4d} recipes ({tried:4d} pages, {note}) | total={total:,}",
                    flush=True,
                )
            if wb_fut:
                wb_k = wb_fut.result()
                total += wb_k
                print(
                    f"  [WIKIBOOKS] {len(wb_cats):2d} categories         : {wb_k:4d} recipes | total={total:,}",
                    flush=True,
                )

    print(
        f"\n[DONE] Harvested {total:,} fresh V7 global recipes into {OUT_JSONL.name} in {time.time() - t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
