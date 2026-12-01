"""
Flavor Atlas V9 — Fast Incremental V6 Gap Harvester
Harvests ONLY the 11 brand-new verified JSON-LD sites in SCRAPE_MANIFEST_V6.json
(AU/NZ/Oceania, Canada, Russia/Belarus, Egypt/MENA, Ghana/West/East Africa, Venezuela)
+ unseen rare-country pages from Curious Cuisiniere + 25 Wikibooks regional categories -> ml/raw/scraped_v6.jsonl!
Strictly polite: clean User-Agent, 1 req/host, timeout=10s, skips 401/403/404/429/503 gracefully.
"""

from __future__ import annotations
import json
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
from urllib.parse import urlparse
import requests

import harvest_regional_v4 as H4

ML_DIR = Path("/Users/k/Development/tensorfish/xbookmark/flavor-atlas/ml")
MANIFEST_PATH = ML_DIR / "SCRAPE_MANIFEST_V6.json"
HIER_PATH = ML_DIR / "WORLD_HIERARCHY_V6.json"
OUT_JSONL = ML_DIR / "raw" / "scraped_v6.jsonl"

UA = "Mozilla/5.0 (compatible; FlavorAtlasHarvester/6.0; +open-culinary-research)"
HEADERS = {
    "User-Agent": UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
write_lock = threading.Lock()


def load_already_seen_urls() -> Tuple[Set[str], Set[str]]:
    seen_urls: Set[str] = set()
    seen_hosts: Set[str] = set()
    for fn in ("scraped_v4.jsonl", "scraped_v5.jsonl"):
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
                    seen_hosts.add(urlparse(u).netloc.replace("www.", ""))
            except Exception:
                continue
    return seen_urls, seen_hosts


def harvest_site_v6(site: Dict[str, Any], kw_set: Set[str], already_urls: Set[str], out_f) -> Tuple[str, int, int]:
    sid = site["id"]
    target_countries = site.get("targetCountries", [])
    target_leaves = site.get("targetRegions", []) or site.get("targetLeaves", [])
    quota = min(int(site.get("targetQuota", 220)), 220)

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
        if u in seen_u or u in already_urls or H4.BAD_URL_RE.search(u):
            continue
        if u.rstrip("/").count("/") < 3:
            continue
        seen_u.add(u)
        clean_urls.append(u)

    scored = [(H4.score_url_for_regions(u, kw_set), idx, u) for idx, u in enumerate(clean_urls)]
    scored.sort(key=lambda x: (-x[0], x[1]))
    selected = [x[2] for x in scored[: min(len(scored), int(quota * 1.4))]]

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
                "source": f"web6_{sid}",
                "targetCountries": target_countries,
                "targetRegions": target_leaves,
                "url": u,
            }
            batch_lines.append(json.dumps(record, ensure_ascii=False))
            kept += 1
            time.sleep(0.10)
        except Exception:
            continue

    if batch_lines:
        with write_lock:
            out_f.write("\n".join(batch_lines) + "\n")
            out_f.flush()
    return sid, kept, tried


def harvest_wikibooks_v6(categories: List[str], out_f) -> int:
    endpoint = "https://en.wikibooks.org/w/api.php"
    session = requests.Session()
    seen_titles: Set[str] = set()
    lines: List[str] = []
    for cat in categories:
        try:
            r = session.get(
                endpoint,
                params={"action": "query", "list": "categorymembers", "cmtitle": cat, "cmlimit": 200, "format": "json"},
                headers={"User-Agent": UA},
                timeout=10,
            )
            if r.status_code != 200:
                continue
            members = r.json().get("query", {}).get("categorymembers", [])
            titles = [m["title"] for m in members if m.get("title", "").startswith("Cookbook:") and m["title"] not in seen_titles][:60]
            for b in range(0, len(titles), 25):
                batch = titles[b : b + 25]
                seen_titles.update(batch)
                r2 = session.get(
                    endpoint,
                    params={"action": "query", "prop": "revisions", "rvprop": "content", "rvslots": "main", "titles": "|".join(batch), "format": "json"},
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
                    parsed = H4.parse_wikibooks_wikitext(pt, wtxt)
                    if not parsed:
                        continue
                    ings, inst = parsed
                    ct = re.sub(r"\s*\([^)]*\)$", "", re.sub(r"^Cookbook:", "", pt).strip()).strip()
                    if len(ct) < 3:
                        continue
                    lines.append(json.dumps({
                        "title": ct,
                        "ingredients": ings,
                        "instructions": inst,
                        "cookMinutes": None,
                        "cuisineHint": cat.replace("Category:", "").replace(" recipes", ""),
                        "categoryHint": "",
                        "keywordsHint": cat.replace("Category:", ""),
                        "source": "wikibooks_v6",
                        "targetCountries": [],
                        "targetRegions": [],
                        "url": f"https://en.wikibooks.org/wiki/{pt.replace(' ', '_')}",
                    }, ensure_ascii=False))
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
    already_urls, already_hosts = load_already_seen_urls()

    kw_by_id: Dict[str, Set[str]] = {}
    for node in hier["countries"] + hier["regions"]:
        kws = set()
        for k in node.get("keywords", []) + node.get("iconicDishes", []):
            for tok in re.split(r"[\s/_-]+", str(k).lower()):
                if len(tok) >= 4 and tok.isascii():
                    kws.add(tok)
        kw_by_id[node["id"]] = kws

    # Select all brand-new hosts + extra pass on curious_cuisiniere_global (which skips already_urls!)
    sites_to_run = []
    for s in manifest["jsonLdSites"]:
        host = urlparse(s["verifiedPostSitemap"]).netloc.replace("www.", "")
        if host not in already_hosts or s["id"] == "curious_cuisiniere_global":
            sites_to_run.append(s)

    print(f"=== Flavor Atlas V9 Incremental Gap Harvester ({len(sites_to_run)} sites + {len(manifest.get('wikibooksMediaWikiCategories', []))} Wikibooks cats) ===", flush=True)
    total = 0
    with open(OUT_JSONL, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=14) as pool:
            futs = {}
            for s in sites_to_run:
                kws = set()
                for cid in s.get("targetCountries", []) + s.get("targetRegions", []) + s.get("targetLeaves", []):
                    kws.update(kw_by_id.get(cid, set()))
                futs[pool.submit(harvest_site_v6, s, kws, already_urls, out_f)] = s["id"]
            wb_cats = manifest.get("wikibooksMediaWikiCategories", [])
            wb_fut = pool.submit(harvest_wikibooks_v6, wb_cats, out_f) if wb_cats else None

            for fut in as_completed(futs):
                sid, kept, tried = fut.result()
                total += kept
                print(f"  [JSON-LD] {sid:28s}: {kept:4d} recipes (from {tried:4d} pages) | total={total:,}", flush=True)
            if wb_fut:
                wb_k = wb_fut.result()
                total += wb_k
                print(f"  [WIKIBOOKS] 25 gap categories        : {wb_k:4d} recipes | total={total:,}", flush=True)

    print(f"\n[DONE] Harvested {total:,} fresh V6 gap recipes into {OUT_JSONL.name} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
