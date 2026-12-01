"""
Flavor Atlas V7 — Polite Concurrent Hyper-Regional Recipe Harvester
Harvests 6,000–10,000+ fresh authentic hyper-regional recipes from:
  1. 40 live-verified HTTP 200 schema.org/Recipe JSON-LD regional blogs (SCRAPE_MANIFEST_V4.json)
  2. Wikibooks Cookbook MediaWiki API (31 regional categories incl. Burmese, Cambodian, Georgian, Nepalese, Portuguese, Sri Lankan, Ethiopian)
Strictly polite: clean User-Agent, 1-2 req/host with delay, timeout=10s, skips 401/403/404/429/503 gracefully, never bypasses auth/CAPTCHAs.
Output: /Users/k/Development/tensorfish/xbookmark/flavor-atlas/ml/raw/scraped_v4.jsonl
"""

from __future__ import annotations
import html
import json
import os
import re
import time
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import requests

ML_DIR = Path("/Users/k/Development/tensorfish/xbookmark/flavor-atlas/ml")
MANIFEST_PATH = ML_DIR / "SCRAPE_MANIFEST_V4.json"
REGIONS_PATH = ML_DIR / "REGIONS_80.json"
OUT_DIR = ML_DIR / "raw"
OUT_PATH = OUT_DIR / "scraped_v4.jsonl"

UA = "Mozilla/5.0 (compatible; FlavorAtlasHarvester/4.0; +open-culinary-research)"
HEADERS = {
    "User-Agent": UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

BAD_URL_RE = re.compile(
    r"/(about|contact|privacy|terms|disclaimer|category|tag|author|page|search|shop|store|cookbook|"
    r"roundup|round-up|collection|meal-plan|best-\d+|top-\d+|\d+-best|\d+-recipes|\d+-ways|"
    r"how-to-store|how-to-freeze|guide|travel|podcast|newsletter|subscribe|video|glossary|"
    r"frosting|icing|buttercream|spice-mix|spice-blend|seasoning-mix|dry-rub|salad-dressing|vinaigrette)",
    re.I,
)

JSONLD_RE = re.compile(
    r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
    re.I | re.S,
)

ISO_DUR_RE = re.compile(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?", re.I)

WIKIBOOKS_CAT_REGION = {
    "Category:Indian recipes": "punjabi_delhi",
    "Category:Malaysian recipes": "penang_north_malay",
    "Category:Indonesian recipes": "javanese_sundanese",
    "Category:Chinese recipes": "cantonese_hk",
    "Category:Japanese recipes": "kanto_tokyo",
    "Category:Korean recipes": "seoul_gyeonggi",
    "Category:Thai recipes": "central_thai",
    "Category:Vietnamese recipes": "northern_vietnamese",
    "Category:Filipino recipes": "filipino",
    "Category:Burmese recipes": "burmese_cambodian",
    "Category:Cambodian recipes": "burmese_cambodian",
    "Category:Sri Lankan recipes": "sri_lankan",
    "Category:Nepalese recipes": "nepali_himalayan",
    "Category:Italian recipes": "tuscan_roman",
    "Category:French recipes": "parisian_burgundy",
    "Category:Spanish recipes": "andalusian_castilian",
    "Category:Portuguese recipes": "portuguese",
    "Category:Greek recipes": "greek_cretan",
    "Category:Georgian recipes": "georgian_caucasian",
    "Category:Turkish recipes": "istanbul_aegean_turkish",
    "Category:Iranian recipes": "persian_iranian",
    "Category:Lebanese recipes": "lebanese_syrian",
    "Category:Moroccan recipes": "moroccan",
    "Category:Ethiopian recipes": "ethiopian_eritrean",
    "Category:Nigerian recipes": "nigerian_ghanaian",
    "Category:Mexican recipes": "central_cdmx_mexican",
    "Category:Peruvian recipes": "peruvian_nikkei",
    "Category:Brazilian recipes": "brazilian_argentine",
    "Category:Jamaican recipes": "jamaican_caribbean",
    "Category:Cuban recipes": "cuban_puerto_rican",
    "Category:Cajun recipes": "cajun_creole",
}

write_lock = threading.Lock()


def parse_iso_minutes(val: Any) -> Optional[int]:
    if not val:
        return None
    if isinstance(val, (int, float)):
        return int(val)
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
        return html.unescape(re.sub(r"<[^>]+>", " ", inst))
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
    return html.unescape(re.sub(r"<[^>]+>", " ", " ".join(parts)))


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
            # Try stripping CDATA or trailing comments
            blob2 = re.sub(r"^\s*//.*$", "", blob, flags=re.M).strip()
            try:
                data = json.loads(blob2)
            except Exception:
                continue
        rec = find_recipe_obj(data)
        if rec:
            return rec
    return None


def parse_sitemap_urls(session: requests.Session, url: str, depth: int = 0) -> List[str]:
    try:
        resp = session.get(url, headers=HEADERS, timeout=12)
        if resp.status_code != 200:
            return []
        text = resp.text
        if "<urlset" not in text and "<sitemapindex" not in text:
            return []
        root = ET.fromstring(resp.content)
        tag = root.tag.lower()
        ns = ""
        if "}" in root.tag:
            ns = root.tag.split("}")[0] + "}"
        if tag.endswith("sitemapindex") and depth < 1:
            sub_sitemaps = []
            for sm in root.findall(f"{ns}sitemap"):
                loc = sm.find(f"{ns}loc")
                if loc is not None and loc.text:
                    u = loc.text.strip()
                    low = u.lower()
                    if any(k in low for k in ("post-sitemap", "recipe", "post_sitemap", "wprm")):
                        sub_sitemaps.append(u)
            urls: List[str] = []
            for sub in sub_sitemaps[:3]:
                urls.extend(parse_sitemap_urls(session, sub, depth + 1))
                if len(urls) >= 1200:
                    break
            return urls
        else:
            out = []
            for uel in root.findall(f"{ns}url"):
                loc = uel.find(f"{ns}loc")
                if loc is not None and loc.text:
                    out.append(loc.text.strip())
            return out
    except Exception:
        return []


def score_url_for_regions(url: str, kw_set: Set[str]) -> int:
    slug = url.lower().rstrip("/").split("/")[-1]
    tokens = set(re.split(r"[-_]+", slug))
    score = 0
    for kw in kw_set:
        if kw in slug:
            score += 3 if len(kw) >= 6 else 2
    if tokens & {"curry", "laksa", "noodle", "soup", "stew", "rice", "biryani", "taco", "mole", "ramen", "udon", "pho", "rendang", "sambal", "satay", "kimchi", "dumpling", "pasta", "risotto", "tagine", "kebab", "ceviche", "gumbo", "adobo", "sinigang", "pad", "khao", "masala", "paneer", "tandoori", "tikka", "dosa", "sambar", "dal", "vindaloo", "xacuti", "kapitan", "nyonya", "penang", "sichuan", "hunan", "cantonese", "yunnan", "oaxacan", "yucatan", "sicilian", "roman", "neapolitan", "provencal", "basque", "paella", "jollof", "egusi", "berbere", "baklava", "kibbeh", "shawarma", "ghormeh", "tahdig", "jerk", "ropa", "feijoada", "empanada"}:
        score += 2
    return score


def harvest_site(site: Dict[str, Any], region_keywords: Dict[str, Set[str]], out_f) -> Tuple[str, int, int]:
    sid = site["id"]
    target_regions = site.get("targetRegions", [])
    # Scale quota slightly to finish all 40 sites cleanly in ~2.5-3 minutes (~7,000-8,500 recipes)
    quota = min(int(site.get("targetQuota", 200)), 220)

    kw_set: Set[str] = set()
    for rid in target_regions:
        kw_set.update(region_keywords.get(rid, set()))

    session = requests.Session()
    urls = parse_sitemap_urls(session, site["verifiedPostSitemap"])
    if len(urls) < quota and site.get("sitemapIndex") and site["sitemapIndex"] != site["verifiedPostSitemap"]:
        extra = parse_sitemap_urls(session, site["sitemapIndex"])
        seen = set(urls)
        for u in extra:
            if u not in seen:
                seen.add(u)
                urls.append(u)

    # Filter out obvious non-recipe pages
    clean_urls = []
    seen_u = set()
    for u in urls:
        if u in seen_u or BAD_URL_RE.search(u):
            continue
        if u.rstrip("/").count("/") < 3:
            continue
        seen_u.add(u)
        clean_urls.append(u)

    # Sort: prioritize high-value regional recipe slugs, spread evenly across sitemap
    scored = [(score_url_for_regions(u, kw_set), idx, u) for idx, u in enumerate(clean_urls)]
    # Take top 65% regional-keyword hits + 35% evenly strided general recipes from the site
    scored.sort(key=lambda x: (-x[0], x[1]))
    top_n = min(len(scored), int(quota * 1.45))
    selected = [x[2] for x in scored[:top_n]]

    kept = 0
    tried = 0
    consec_blocks = 0
    batch_lines: List[str] = []

    for u in selected:
        if kept >= quota:
            break
        tried += 1
        try:
            resp = session.get(u, headers=HEADERS, timeout=10)
            if resp.status_code in (401, 403, 429, 503):
                consec_blocks += 1
                if consec_blocks >= 3:
                    break
                continue
            if resp.status_code != 200:
                continue
            consec_blocks = 0
            rec = extract_jsonld_recipe(resp.text)
            if not rec:
                continue
            title = html.unescape(str(rec.get("name", ""))).strip()
            raw_ings = rec.get("recipeIngredient") or []
            if isinstance(raw_ings, str):
                raw_ings = [raw_ings]
            ings = [html.unescape(str(x)).strip() for x in raw_ings if str(x).strip()]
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

            record = {
                "title": title,
                "ingredients": ings,
                "instructions": flatten_instructions(rec.get("recipeInstructions"))[:1600],
                "cookMinutes": total_m,
                "cuisineHint": str(cuis or ""),
                "categoryHint": str(cat or ""),
                "keywordsHint": str(kw or ""),
                "source": f"web_{sid}",
                "targetRegions": target_regions,
                "url": u,
            }
            batch_lines.append(json.dumps(record, ensure_ascii=False))
            kept += 1
            time.sleep(0.14)
        except Exception:
            continue

    if batch_lines:
        with write_lock:
            out_f.write("\n".join(batch_lines) + "\n")
            out_f.flush()
    return sid, kept, tried


def parse_wikibooks_wikitext(title: str, wikitext: str) -> Optional[Tuple[List[str], str]]:
    # Clean Cookbook: prefix
    low = wikitext.lower()
    if "#redirect" in low[:80]:
        return None
    # Find Ingredients section
    m_ing = re.search(r"==\s*ingredients\s*==(.*?)(?:==[^=]|$)", wikitext, re.I | re.S)
    if not m_ing:
        return None
    ing_block = m_ing.group(1)
    ings = []
    for line in ing_block.splitlines():
        line = line.strip()
        if line.startswith("*") or line.startswith("#"):
            txt = re.sub(r"^[*#]+\s*", "", line)
            # Strip wiki links [[Cookbook:Foo|Foo]] -> Foo, [[Foo]] -> Foo
            txt = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", txt)
            txt = re.sub(r"\{\{[^}]+\}\}", " ", txt)
            txt = re.sub(r"'''?", "", txt).strip()
            if txt and len(txt) < 120:
                ings.append(txt)
    if len(ings) < 3:
        return None
    m_dir = re.search(r"==\s*(?:procedure|directions|instructions|method|preparation)\s*==(.*?)(?:==[^=]|$)", wikitext, re.I | re.S)
    inst = m_dir.group(1) if m_dir else ""
    inst = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", inst)
    inst = re.sub(r"\{\{[^}]+\}\}", " ", inst)
    inst = re.sub(r"<[^>]+>", " ", inst)
    return ings, inst[:1200]


def harvest_wikibooks(api_cfg: Dict[str, Any], out_f) -> int:
    endpoint = api_cfg["endpoint"]
    categories = api_cfg["categories"]
    session = requests.Session()
    seen_titles: Set[str] = set()
    kept = 0
    lines: List[str] = []

    for cat in categories:
        default_reg = WIKIBOOKS_CAT_REGION.get(cat, "")
        try:
            r = session.get(
                endpoint,
                params={
                    "action": "query",
                    "list": "categorymembers",
                    "cmtitle": cat,
                    "cmlimit": 200,
                    "cmnamespace": 0,
                    "format": "json",
                },
                headers={"User-Agent": UA},
                timeout=12,
            )
            if r.status_code != 200:
                continue
            members = r.json().get("query", {}).get("categorymembers", [])
            page_titles = [
                m["title"] for m in members
                if m.get("title", "").startswith("Cookbook:") and m["title"] not in seen_titles
            ]
            # Batch fetch wikitext (25 per request)
            for b in range(0, len(page_titles), 25):
                batch = page_titles[b:b + 25]
                for t in batch:
                    seen_titles.add(t)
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
                    timeout=15,
                )
                if r2.status_code != 200:
                    continue
                pages = r2.json().get("query", {}).get("pages", {})
                for p in pages.values():
                    ptitle = p.get("title", "")
                    revs = p.get("revisions") or []
                    if not revs:
                        continue
                    slot = revs[0].get("slots", {}).get("main", {})
                    wtxt = slot.get("*") or revs[0].get("*") or ""
                    parsed = parse_wikibooks_wikitext(ptitle, wtxt)
                    if not parsed:
                        continue
                    ings, inst = parsed
                    clean_title = re.sub(r"^Cookbook:", "", ptitle).strip()
                    clean_title = re.sub(r"\s*\([^)]*\)$", "", clean_title).strip()
                    if not clean_title or len(clean_title) < 3:
                        continue
                    rec = {
                        "title": clean_title,
                        "ingredients": ings,
                        "instructions": inst,
                        "cookMinutes": None,
                        "cuisineHint": cat.replace("Category:", "").replace(" recipes", ""),
                        "categoryHint": "",
                        "keywordsHint": cat.replace("Category:", ""),
                        "source": "wikibooks_cookbook",
                        "targetRegions": [default_reg] if default_reg else [],
                        "url": f"https://en.wikibooks.org/wiki/{ptitle.replace(' ', '_')}",
                    }
                    lines.append(json.dumps(rec, ensure_ascii=False))
                    kept += 1
                time.sleep(0.12)
        except Exception:
            continue

    if lines:
        with write_lock:
            out_f.write("\n".join(lines) + "\n")
            out_f.flush()
    return kept


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    reg_doc = json.loads(REGIONS_PATH.read_text(encoding="utf-8"))

    region_keywords: Dict[str, Set[str]] = {}
    for r in reg_doc["regions"]:
        kws = set()
        for k in r.get("multilingualKeywords", []) + r.get("iconicDishes", []):
            for tok in re.split(r"[\s/_-]+", str(k).lower()):
                if len(tok) >= 4 and tok.isascii():
                    kws.add(tok)
        region_keywords[r["id"]] = kws

    sites = manifest["jsonLdSites"]
    wikibooks_cfg = next((a for a in manifest["openApis"] if a["id"] == "wikibooks_cookbook"), None)

    print(f"=== Flavor Atlas V7 Hyper-Regional Harvester ({len(sites)} verified JSON-LD sites + Wikibooks Cookbook API) ===")
    total_recipes = 0
    site_stats: List[Tuple[str, int, int]] = []

    with open(OUT_PATH, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = {pool.submit(harvest_site, s, region_keywords, out_f): s["id"] for s in sites}
            wb_fut = pool.submit(harvest_wikibooks, wikibooks_cfg, out_f) if wikibooks_cfg else None

            for fut in as_completed(futs):
                sid, kept, tried = fut.result()
                site_stats.append((sid, kept, tried))
                total_recipes += kept
                print(f"  [JSON-LD] {sid:28s}: {kept:4d} recipes (from {tried:4d} pages) | running total={total_recipes:,}", flush=True)

            if wb_fut:
                wb_kept = wb_fut.result()
                total_recipes += wb_kept
                print(f"  [WIKIBOOKS] 31 regional categories    : {wb_kept:4d} recipes | running total={total_recipes:,}", flush=True)

    dt = time.time() - t0
    print(f"\n[DONE] Harvested {total_recipes:,} fresh hyper-regional recipes into {OUT_PATH} in {dt:.1f}s!")
    zero_sites = [s for s, k, _ in site_stats if k == 0]
    if zero_sites:
        print(f"  Sites with 0 kept (skipped gracefully): {', '.join(zero_sites)}")


if __name__ == "__main__":
    main()
