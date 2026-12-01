"""
Flavor Atlas V8 — Polite Concurrent 112-Region Harvester
Downloads & harvests fresh global culinary data covering Russia, Ukraine, Poland, Hungary, Balkans,
Central Asia, Armenia/Azerbaijan, Swahili Kenya/Tanzania, South African/Cape Malay, Cameroon,
Somali/Sudanese, Madagascar/Mauritius, Gulf/Yemeni, Algeria/Libya, Brazil (Bahia & Minas/Rio),
Argentina/Uruguay, Colombia/Venezuela, Chile, Ecuador/Bolivia, Central America, Tex-Mex/SW,
California/PNW, Midwest, NY/Mid-Atlantic, Quebec/Canada, Hawaii/Pacific:
  1. 3 compact HF datasets (Povarenok 10k RU, Remy Receitas 84.8k pt-BR, Wikibooks Cookbook 3.9k pre-parsed)
  2. 37 NEW live-verified HTTP 200 JSON-LD regional sites -> ml/raw/scraped_v5.jsonl
Strictly polite: clean User-Agent, 1 req/host with delay, timeout=10s, skips 401/403/404/429/503 gracefully.
"""

from __future__ import annotations
import json
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
import requests

import harvest_regional_v4 as H4

ML_DIR = Path("/Users/k/Development/tensorfish/xbookmark/flavor-atlas/ml")
MANIFEST_PATH = ML_DIR / "SCRAPE_MANIFEST_V5.json"
REGIONS_PATH = ML_DIR / "REGIONS_112.json"
OUT_JSONL = ML_DIR / "raw" / "scraped_v5.jsonl"
HF_V5_DIR = ML_DIR / "raw_v5" / "hf"

UA = "Mozilla/5.0 (compatible; FlavorAtlasHarvester/5.0; +open-culinary-research)"
HEADERS = {
    "User-Agent": UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

write_lock = threading.Lock()


def download_hf_file(ds: Dict[str, Any]) -> Tuple[str, bool, str]:
    ds_id = ds["id"]
    url = ds["url"]
    ext = ".parquet" if url.endswith(".parquet") else ".json"
    dest = HF_V5_DIR / f"{ds_id}{ext}"
    if dest.exists() and dest.stat().st_size > 100_000:
        return ds_id, True, f"cached ({dest.stat().st_size / (1024*1024):.1f} MB)"
    try:
        with requests.get(url, headers={"User-Agent": UA}, stream=True, timeout=60) as r:
            if r.status_code != 200:
                return ds_id, False, f"HTTP {r.status_code}"
            tmp = dest.with_suffix(ext + ".tmp")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 18):
                    if chunk:
                        f.write(chunk)
            tmp.rename(dest)
        return ds_id, True, f"downloaded ({dest.stat().st_size / (1024*1024):.1f} MB)"
    except Exception as e:
        return ds_id, False, str(e)[:80]


def harvest_site_v5(site: Dict[str, Any], region_keywords: Dict[str, Set[str]], out_f) -> Tuple[str, int, int]:
    sid = site["id"]
    target_regions = site.get("targetRegions", [])
    quota = min(int(site.get("targetQuota", 180)), 180)

    kw_set: Set[str] = set()
    for rid in target_regions:
        kw_set.update(region_keywords.get(rid, set()))

    session = requests.Session()
    urls = H4.parse_sitemap_urls(session, site["verifiedPostSitemap"])
    if len(urls) < quota and site.get("sitemapIndex") and site["sitemapIndex"] != site["verifiedPostSitemap"]:
        extra = H4.parse_sitemap_urls(session, site["sitemapIndex"])
        seen = set(urls)
        for u in extra:
            if u not in seen:
                seen.add(u)
                urls.append(u)

    clean_urls = []
    seen_u = set()
    for u in urls:
        if u in seen_u or H4.BAD_URL_RE.search(u):
            continue
        if u.rstrip("/").count("/") < 3:
            continue
        seen_u.add(u)
        clean_urls.append(u)

    scored = [(H4.score_url_for_regions(u, kw_set), idx, u) for idx, u in enumerate(clean_urls)]
    scored.sort(key=lambda x: (-x[0], x[1]))
    top_n = min(len(scored), int(quota * 1.4))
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
            rec = H4.extract_jsonld_recipe(resp.text)
            if not rec:
                continue
            title = H4.html.unescape(str(rec.get("name", ""))).strip()
            raw_ings = rec.get("recipeIngredient") or []
            if isinstance(raw_ings, str):
                raw_ings = [raw_ings]
            ings = [H4.html.unescape(str(x)).strip() for x in raw_ings if str(x).strip()]
            if not title or len(ings) < 3:
                continue

            total_m = H4.parse_iso_minutes(rec.get("totalTime"))
            if total_m is None:
                p_m = H4.parse_iso_minutes(rec.get("prepTime")) or 0
                c_m = H4.parse_iso_minutes(rec.get("cookTime")) or 0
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
                "instructions": H4.flatten_instructions(rec.get("recipeInstructions"))[:1600],
                "cookMinutes": total_m,
                "cuisineHint": str(cuis or ""),
                "categoryHint": str(cat or ""),
                "keywordsHint": str(kw or ""),
                "source": f"web5_{sid}",
                "targetRegions": target_regions,
                "url": u,
            }
            batch_lines.append(json.dumps(record, ensure_ascii=False))
            kept += 1
            time.sleep(0.11)
        except Exception:
            continue

    if batch_lines:
        with write_lock:
            out_f.write("\n".join(batch_lines) + "\n")
            out_f.flush()
    return sid, kept, tried


def main() -> None:
    t0 = time.time()
    HF_V5_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)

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

    # 1. Download the 3 compact HF datasets (skip optional 79MB rurecipes mirror since povarenok_10k is already 10k RU recipes!)
    hf_list = [d for d in manifest["newMultilingualHfDatasets"] if d["id"] != "russian_rurecipes_93k"]
    print(f"=== Step A: Downloading {len(hf_list)} NEW Multilingual/Cookbook HF Datasets ===", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for ds_id, ok, msg in pool.map(download_hf_file, hf_list):
            print(f"  [HF] {ds_id:28s}: {'OK' if ok else 'SKIP'} ({msg})", flush=True)

    # 2. Harvest 37 NEW verified JSON-LD sites
    sites = manifest["newJsonLdSites"]
    print(f"\n=== Step B: Harvesting {len(sites)} NEW Verified JSON-LD Regional Sites -> {OUT_JSONL.name} ===", flush=True)
    total_recipes = 0
    zero_sites = []

    with open(OUT_JSONL, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=18) as pool:
            futs = {pool.submit(harvest_site_v5, s, region_keywords, out_f): s["id"] for s in sites}
            for fut in as_completed(futs):
                sid, kept, tried = fut.result()
                total_recipes += kept
                if kept == 0:
                    zero_sites.append(sid)
                print(f"  [JSON-LD] {sid:28s}: {kept:4d} recipes (from {tried:4d} pages) | running total={total_recipes:,}", flush=True)

    print(f"\n[DONE] Harvested {total_recipes:,} fresh V5 regional recipes + 3 HF corpora in {time.time()-t0:.1f}s!", flush=True)
    if zero_sites:
        print(f"  Zero-kept sites (skipped gracefully): {', '.join(zero_sites)}", flush=True)


if __name__ == "__main__":
    main()
