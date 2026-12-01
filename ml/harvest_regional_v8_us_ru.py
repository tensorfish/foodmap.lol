"""
foodmap.lol V11 — Polite US (23 regions) & Russia (18 regions) Recipe Harvester (FlavorNet-V8)
  1. Downloads epishchik/RuRecipes-93k (92,144 Russian Cyrillic recipes) -> ml/raw_v5/hf/rurecipes_93k.parquet
  2. Politely harvests 23 live-verified US regional JSON-LD sites + 7 clean Russian/Slavic JSON-LD sites
     from ml/SCRAPE_MANIFEST_V8_US_RU.json -> ml/raw/scraped_v8_us_ru.jsonl
Strictly polite: clean User-Agent, 1 req/host, timeout=8s, per-site cap 95s, skips 401/403/404/429/503 gracefully.
"""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import requests

import harvest_regional_v7 as H7

ML_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = ML_DIR / "SCRAPE_MANIFEST_V8_US_RU.json"
HIER_PATH = ML_DIR / "WORLD_HIERARCHY_V8.json"
OUT_JSONL = ML_DIR / "raw" / "scraped_v8_us_ru.jsonl"
HF_RU_PATH = ML_DIR / "raw_v5" / "hf" / "rurecipes_93k.parquet"

SKIP_NOISY_V8 = {"let_the_baking_begin"}

LIFESTYLE_GUARDED_SITES = {
    "sallys_baking_addiction", "spend_with_pennies", "gimme_some_oven", "downshiftology",
    "the_cozy_cook", "the_chunky_chef", "i_am_homesteader", "flavor_the_moments",
    "girl_gone_gourmet", "the_suburban_soapbox", "sip_and_feast", "belquis_twist",
    "a_sassy_spoon", "chili_pepper_madness",
    "vikalinka", "olgas_flavor_factory", "natashas_kitchen", "momsdish",
}

write_lock = threading.Lock()


def download_rurecipes_93k(url: str) -> int:
    HF_RU_PATH.parent.mkdir(parents=True, exist_ok=True)
    if HF_RU_PATH.exists() and HF_RU_PATH.stat().st_size > 50_000_000:
        print(f"  [HF] {HF_RU_PATH.name} already cached ({HF_RU_PATH.stat().st_size / (1024*1024):.1f} MB)", flush=True)
        return HF_RU_PATH.stat().st_size
    print(f"  [HF] Downloading epishchik/RuRecipes-93k (~79 MB) ...", flush=True)
    t0 = time.time()
    tmp = HF_RU_PATH.with_suffix(".parquet.part")
    with requests.get(url, headers={"User-Agent": H7.UA}, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 512):
                if chunk:
                    f.write(chunk)
    tmp.replace(HF_RU_PATH)
    sz = HF_RU_PATH.stat().st_size
    print(f"  [HF] Downloaded {HF_RU_PATH.name} ({sz / (1024*1024):.1f} MB) in {time.time() - t0:.1f}s!", flush=True)
    return sz


def load_seen_urls_all() -> Set[str]:
    seen: Set[str] = set()
    for fn in ("scraped_v4.jsonl", "scraped_v5.jsonl", "scraped_v6.jsonl", "scraped_v7.jsonl"):
        p = ML_DIR / "raw" / fn
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                u = json.loads(ln).get("url", "")
                if u:
                    seen.add(u)
            except Exception:
                continue
    return seen


def build_us_ru_kw_index(hier: Dict[str, Any]) -> Tuple[Dict[str, Set[str]], Set[str], Set[str]]:
    kw_by_id: Dict[str, Set[str]] = {}
    us_all: Set[str] = set()
    ru_all: Set[str] = set()
    stop = {
        "soup", "stew", "rice", "cake", "bread", "meat", "fish", "chicken", "beef", "pork",
        "salad", "curry", "fried", "baked", "roast", "grilled", "sweet", "spicy", "food",
        "dish", "recipe", "style", "classic", "traditional", "homemade", "best", "easy",
    }
    for r in hier["regions"]:
        pc = r.get("parentCountryId")
        if pc not in ("us", "ru"):
            continue
        toks: Set[str] = set()
        for s in [r["name"], r.get("city", "")] + list(r.get("keywords", [])) + list(r.get("iconicDishes", [])):
            sl = str(s).lower().strip()
            if len(sl) >= 4 and sl.isascii():
                toks.add(sl.replace(" ", "-"))
            for tok in re.split(r"[\s/_,'-]+", sl):
                if len(tok) >= 4 and tok.isascii() and tok not in stop:
                    toks.add(tok)
        kw_by_id[r["id"]] = toks
        if pc == "us":
            us_all.update(toks)
        else:
            ru_all.update(toks)
    return kw_by_id, us_all, ru_all


def harvest_us_ru_site(
    site: Dict[str, Any],
    country_code: str,
    kw_set: Set[str],
    all_country_kws: Set[str],
    already_urls: Set[str],
    out_f,
) -> Tuple[str, int, int, str]:
    t_site = time.time()
    sid = site["id"]
    is_lifestyle = sid in LIFESTYLE_GUARDED_SITES
    trust_tier = "lifestyle_guarded" if is_lifestyle else "regional_strict"
    quota = min(int(site.get("targetQuota", 160)), 165 if not is_lifestyle else 115)
    max_sec = 95.0 if not is_lifestyle else 75.0
    target_regions = site.get("targetRegions", [])

    session = requests.Session()
    urls = H7.parse_sitemap_urls(
        session,
        site["verifiedPostSitemap"],
        max_sub_sitemaps=5,
        max_urls=3500,
    )
    if len(urls) < quota * 3 and site.get("sitemapIndex") and site["sitemapIndex"] != site["verifiedPostSitemap"]:
        extra = H7.parse_sitemap_urls(session, site["sitemapIndex"], max_sub_sitemaps=5, max_urls=3500)
        seen_e = set(urls)
        for u in extra:
            if u not in seen_e:
                seen_e.add(u)
                urls.append(u)

    clean_urls: List[str] = []
    seen_u: Set[str] = set()
    for u in urls:
        if u in seen_u or u in already_urls or H7.BAD_URL_RE.search(u):
            continue
        if u.rstrip("/").count("/") < 3:
            continue
        seen_u.add(u)
        clean_urls.append(u)

    if not clean_urls:
        return sid, 0, 0, "no_urls"

    # Strongly prioritize URL slugs matching specific US city/state dishes or RU city/regional dishes!
    scored = []
    for idx, u in enumerate(clean_urls):
        sc = H7.score_url_v7(u, kw_set, all_country_kws, is_encyclopedic=False)
        scored.append((sc, idx, u))
    scored.sort(key=lambda x: (-x[0], x[1]))
    # For lifestyle sites, ONLY fetch URLs that actually scored >= 3 on regional keywords!
    if is_lifestyle:
        selected = [x[2] for x in scored if x[0] >= 3][: int(quota * 1.5)]
    else:
        selected = [x[2] for x in scored[: int(quota * 1.6)]]

    kept = 0
    tried = 0
    consec_blocks = 0
    batch_lines: List[str] = []
    note = "ok"

    for u in selected:
        if kept >= quota:
            break
        if time.time() - t_site > max_sec:
            note = "time_cap"
            break
        tried += 1
        try:
            resp = session.get(u, headers=H7.HEADERS, timeout=8)
            if resp.status_code in (401, 403, 429, 503):
                consec_blocks += 1
                if consec_blocks >= 3:
                    note = f"http_{resp.status_code}"
                    break
                continue
            if resp.status_code != 200:
                continue
            consec_blocks = 0
            page_html = resp.text

            rec = H7.extract_jsonld_recipe(page_html)
            extracted_via = "jsonld"
            if not rec:
                rec = H7.extract_clean_html_recipe(page_html)
                extracted_via = "html"
            if not rec:
                continue

            title = H7.strip_tags(str(rec.get("name", "")))
            raw_ings = rec.get("recipeIngredient") or []
            if isinstance(raw_ings, str):
                raw_ings = [raw_ings]
            ings = [H7.strip_tags(str(x)) for x in raw_ings if H7.strip_tags(str(x))]
            if not title or len(ings) < 3:
                continue

            total_m = H7.parse_iso_minutes(rec.get("totalTime"))
            if total_m is None:
                p_m = H7.parse_iso_minutes(rec.get("prepTime")) or 0
                c_m = H7.parse_iso_minutes(rec.get("cookTime")) or 0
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
                "ingredients": ings[:35],
                "instructions": H7.flatten_instructions(rec.get("recipeInstructions"))[:1600],
                "cookMinutes": total_m,
                "cuisineHint": str(cuis or ""),
                "categoryHint": str(cat or ""),
                "keywordsHint": str(kw or ""),
                "metaTags": H7.extract_page_meta_tags(page_html),
                "source": f"web8_{sid}",
                "trustTier": trust_tier,
                "requiresExplicitRegionMatch": True,
                "extractedVia": extracted_via,
                "targetCountries": [country_code],
                "targetRegions": target_regions,
                "url": u,
            }
            batch_lines.append(json.dumps(record, ensure_ascii=False))
            kept += 1
            if len(batch_lines) >= 25:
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
    return sid, kept, tried, note


def main() -> None:
    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    hier = json.loads(HIER_PATH.read_text(encoding="utf-8"))
    already_urls = load_seen_urls_all()
    kw_by_id, us_all, ru_all = build_us_ru_kw_index(hier)

    # Start RuRecipes-93k download + web harvesting in parallel!
    hf_list = manifest.get("russianCyrillicHfDatasets", [])
    ru93_url = next((x["url"] for x in hf_list if x["id"] == "epishchik_rurecipes_93k"), None)

    us_sites = [(s, "us") for s in manifest.get("usJsonLdSites", []) if s["id"] not in SKIP_NOISY_V8]
    ru_sites = [(s, "ru") for s in manifest.get("russiaJsonLdSites", []) if s["id"] not in SKIP_NOISY_V8]
    all_sites = us_sites + ru_sites

    print(
        f"=== foodmap.lol V11 US/RU Harvester: {len(us_sites)} US + {len(ru_sites)} RU sites + RuRecipes-93k "
        f"(skipping {len(already_urls):,} previously harvested URLs) ===",
        flush=True,
    )

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(OUT_JSONL, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=20) as pool:
            hf_fut = pool.submit(download_rurecipes_93k, ru93_url) if ru93_url else None
            futs = {}
            for s, cc in all_sites:
                kws = set()
                for rid in s.get("targetRegions", []):
                    kws.update(kw_by_id.get(rid, set()))
                all_c = us_all if cc == "us" else ru_all
                if not kws:
                    kws = all_c
                futs[pool.submit(harvest_us_ru_site, s, cc, kws, all_c, already_urls, out_f)] = s["id"]

            for fut in as_completed(futs):
                sid, kept, tried, note = fut.result()
                total += kept
                print(
                    f"  [WEB8] {sid:26s}: {kept:4d} recipes ({tried:4d} pages, {note}) | total={total:,}",
                    flush=True,
                )
            if hf_fut:
                hf_fut.result()

    print(f"\n[DONE] Harvested {total:,} fresh US/RU recipes into {OUT_JSONL.name} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
