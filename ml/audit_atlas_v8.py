"""
Independent Authenticity Re-Audit of FlavorNet-V8 app/public/model/atlas.json
(8 continents, 195 countries, 316 leaf regions — incl. USA 23 regions & Russia 18 regions)
against ml/WORLD_HIERARCHY_V8.json.
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
import audit_atlas_v6 as A6
import audit_atlas_v7 as A7

ATLAS_PATH = BASE_DIR.parent / "app" / "public" / "model" / "atlas.json"
HIER_PATH = BASE_DIR / "WORLD_HIERARCHY_V8.json"

CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
NON_LATIN_HEAVY_RE = re.compile(r"[\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\u0600-\u06FF\u0E00-\u0E7F]")


def main() -> None:
    atlas = json.loads(ATLAS_PATH.read_text(encoding="utf-8"))
    hier = json.loads(HIER_PATH.read_text(encoding="utf-8"))

    kitchens = atlas["kitchens"]
    countries = atlas["countries"]
    ingredients = atlas["ingredients"]
    dishes = atlas["dishes"]

    country_by_id = {c["id"]: c for c in hier["countries"]}
    region_by_id = {r["id"]: r for r in hier["regions"]}

    leaf_kw_regex = {}
    leaf_distinct_ings = {}
    leaf_meta = []

    for idx, k in enumerate(kitchens):
        lid = k["id"]
        cid = k["countryId"]
        c_obj = country_by_id.get(cid, {})
        r_obj = region_by_id.get(lid, {})
        kws = set()
        for src in (r_obj, c_obj):
            for field in ("keywords", "iconicDishes"):
                for w in src.get(field, []) or []:
                    w = w.strip().lower()
                    if len(w) >= 4 and w not in A7.TOO_GENERIC_KW:
                        kws.add(w)
            for field in ("name", "shortName", "city"):
                v = (src.get(field) or "").strip().lower()
                for part in re.split(r"[/,&()]+", v):
                    p = part.strip()
                    if len(p) >= 4 and p not in A7.TOO_GENERIC_KW:
                        kws.add(p)
        if kws:
            pat = "|".join(re.escape(w) for w in sorted(kws, key=len, reverse=True))
            leaf_kw_regex[idx] = re.compile(rf"(?<!\w)(?:{pat})(?!\w)", re.IGNORECASE)
        else:
            leaf_kw_regex[idx] = re.compile(r"$^")

        sig_all = set()
        for src in (r_obj, c_obj):
            for s in src.get("signatureIngredients", []) or []:
                sig_all.add(s.strip().lower())
        leaf_distinct_ings[idx] = {s for s in sig_all if s not in A6.GENERIC_PANTRY_INGS}
        leaf_meta.append({
            "idx": idx,
            "id": lid,
            "name": k["name"],
            "countryId": cid,
            "countryName": k["countryName"],
            "continent": k["continent"],
        })

    total_dishes = len(dishes)
    leaf_stats = [
        {
            "total": 0, "authentic": 0, "title_hit": 0, "distinct_ing": 0,
            "spam": 0, "clickbait": 0, "diet": 0, "appliance": 0, "possessive": 0,
            "leak": 0, "generic": 0, "pork_violation": 0, "cyrillic": 0, "non_latin": 0,
            "spam_ex": [], "leak_ex": [], "gen_ex": [], "samples": [],
        }
        for _ in range(len(kitchens))
    ]
    g = collections.Counter()
    spam_toks = collections.Counter()
    pork_hits = []
    cyrillic_hits = []
    non_latin_hits = []
    leak_hits = []

    for d in dishes:
        title, reg_idx, fmt_idx, base_idx, cook_mins, veg, blurb, ing_ids, techs, course_idx, craft_idx = d
        st = leaf_stats[reg_idx]
        st["total"] += 1
        if len(st["samples"]) < 8:
            st["samples"].append(title)
        meta = leaf_meta[reg_idx]
        cid = meta["countryId"]
        lid = meta["id"]
        ing_names = {ingredients[i].lower() for i in ing_ids if 0 <= i < len(ingredients)}

        if CYRILLIC_RE.search(title):
            st["cyrillic"] += 1
            g["cyrillic"] += 1
            cyrillic_hits.append((lid, title))
        if NON_LATIN_HEAVY_RE.search(title):
            st["non_latin"] += 1
            g["non_latin"] += 1
            non_latin_hits.append((lid, title))

        m_sev = A6.SEVERE_CLICKBAIT_RE.search(title)
        m_diet = A6.DIET_BUZZWORD_RE.search(title)
        m_app = A6.APPLIANCE_SHORTCUT_RE.search(title)
        is_poss = A6.has_personal_possessive(title)

        if m_sev:
            st["clickbait"] += 1
            g["clickbait"] += 1
            spam_toks[f"cb:{m_sev.group(0).lower()}"] += 1
        if m_diet:
            st["diet"] += 1
            g["diet"] += 1
            spam_toks[f"diet:{m_diet.group(0).lower()}"] += 1
        if m_app:
            st["appliance"] += 1
            g["appliance"] += 1
            spam_toks[f"app:{m_app.group(0).lower()}"] += 1
        if is_poss:
            st["possessive"] += 1
            g["possessive"] += 1
            spam_toks["poss"] += 1

        is_spam = bool(m_sev or m_diet or m_app or is_poss)
        if is_spam:
            st["spam"] += 1
            g["spam"] += 1
            if len(st["spam_ex"]) < 5:
                st["spam_ex"].append(title)

        has_native_title = bool(leaf_kw_regex[reg_idx].search(title))
        distinct_hits = len(ing_names & leaf_distinct_ings[reg_idx])
        if has_native_title:
            st["title_hit"] += 1
            g["title_hit"] += 1
        if distinct_hits >= 1:
            st["distinct_ing"] += 1
            g["distinct_ing"] += 1

        leaked = []
        if not has_native_title:
            for cname, pat, allowed_cids in A6.FOREIGN_SIGNALS:
                if cid not in allowed_cids and pat.search(title):
                    leaked.append(cname)
        is_leak = len(leaked) > 0
        if is_leak:
            st["leak"] += 1
            g["leak"] += 1
            leak_hits.append((lid, title, leaked))
            if len(st["leak_ex"]) < 5:
                st["leak_ex"].append(f"{title} [<-{','.join(leaked)}]")

        is_generic = (not has_native_title) and (not is_leak) and (
            bool(A6.GENERIC_WESTERN_RE.match(title))
            or (distinct_hits == 0 and len(title.split()) <= 5 and not any(ord(c) > 127 for c in title))
        )
        if is_generic:
            st["generic"] += 1
            g["generic"] += 1
            if len(st["gen_ex"]) < 5:
                st["gen_ex"].append(title)

        if lid in A7.MUSLIM_MAJORITY_LEAVES or cid in A7.MUSLIM_MAJORITY_LEAVES:
            if A7.PORK_RE.search(title) or any(p in ing_names for p in ("pork", "bacon", "ham", "lard", "ground pork", "pork belly", "pork rib")):
                st["pork_violation"] += 1
                g["pork_violation"] += 1
                pork_hits.append((lid, title))

        is_auth = (not is_spam) and (not is_leak) and (has_native_title or distinct_hits >= 2)
        if is_auth:
            st["authentic"] += 1
            g["authentic"] += 1

    counts = [(leaf_stats[i]["total"], leaf_meta[i]["id"], leaf_meta[i]["name"]) for i in range(len(kitchens))]
    counts.sort()

    print(f"=== V8 INDEPENDENT RE-AUDIT ({total_dishes:,} dishes | {len(countries)} countries | {len(kitchens)} leaves) ===")
    print(f"  Authentic (native signal & clean): {g['authentic']:,} ({g['authentic']/total_dishes*100:.1f}%)  [V6: 41.7% | V7: 89.9%]")
    print(f"  Native title match:                {g['title_hit']:,} ({g['title_hit']/total_dishes*100:.1f}%)  [V6: 37.4% | V7: 85.9%]")
    print(f"  ANY Blog-Spam / Junk title:        {g['spam']:,} ({g['spam']/total_dishes*100:.3f}%)  [V6: 702 | V7: 2]")
    print(f"    - Clickbait={g['clickbait']}, Diet={g['diet']}, Appliance={g['appliance']}, Possessive={g['possessive']}")
    print(f"  Explicit Foreign-Country Leaks:    {g['leak']:,} ({g['leak']/total_dishes*100:.3f}%)  [V6: 1,844 | V7: 0]")
    print(f"  Generic Western Filler (no sig):   {g['generic']:,} ({g['generic']/total_dishes*100:.2f}%)  [V6: 11,366 | V7: 1,046]")
    print(f"  Muslim-majority Pork Violations:   {g['pork_violation']:,}")
    print(f"  Raw Cyrillic Titles:               {g['cyrillic']:,} | Any Non-Latin Titles: {g['non_latin']:,}")
    print(f"  Empty leaves: {sum(1 for c, _, _ in counts if c == 0)} | Min leaf size: {counts[0][0]} ({counts[0][1]})")
    if spam_toks:
        print("  Spam tokens:", spam_toks.most_common(10))
    if leak_hits:
        print("  Leak hits:", leak_hits[:10])
    if pork_hits:
        print("  Pork hits:", pork_hits[:10])
    if cyrillic_hits:
        print("  Cyrillic hits:", cyrillic_hits[:10])

    by_id = {leaf_meta[i]["id"]: (leaf_meta[i], leaf_stats[i]) for i in range(len(kitchens))}

    print("\n=== ALL 23 UNITED STATES REGIONS IN V8 ===")
    us_leaves = [m["id"] for m in leaf_meta if m["countryId"] == "us"]
    print(f"  Total US leaves: {len(us_leaves)} | Total US dishes: {sum(by_id[l][1]['total'] for l in us_leaves):,}")
    for lid in us_leaves:
        m, st = by_id[lid]
        n = max(1, st["total"])
        print(f"  {lid:26s} ({m['name']:28s}) n={n:3d} Auth={st['authentic']/n*100:5.1f}% Leak={st['leak']/n*100:4.1f}% Spam={st['spam']/n*100:4.1f}% | {st['samples'][:5]}")

    print("\n=== ALL 18 RUSSIA REGIONS IN V8 ===")
    ru_leaves = [m["id"] for m in leaf_meta if m["countryId"] == "ru"]
    print(f"  Total RU leaves: {len(ru_leaves)} | Total RU dishes: {sum(by_id[l][1]['total'] for l in ru_leaves):,}")
    for lid in ru_leaves:
        m, st = by_id[lid]
        n = max(1, st["total"])
        print(f"  {lid:26s} ({m['name']:28s}) n={n:3d} Auth={st['authentic']/n*100:5.1f}% Leak={st['leak']/n*100:4.1f}% Spam={st['spam']/n*100:4.1f}% Cyr={st['cyrillic']} | {st['samples'][:5]}")

    print("\n=== V7 MINOR POLISH RE-CHECK (kw, bn) ===")
    for lid in ("kw", "bn"):
        m, st = by_id[lid]
        n = max(1, st["total"])
        print(f"  {lid:8s} n={n:3d} Auth={st['authentic']/n*100:5.1f}% | {st['samples']}")


if __name__ == "__main__":
    main()
