"""
Independent Re-Audit of FlavorNet-V7 app/public/model/atlas.json
(195 countries, 294 leaf regions, 8 continents) against ml/WORLD_HIERARCHY_V7.json
using the exact same strict authenticity, spam, foreign-leak, generic-filler,
and Muslim-pork-guard checks established in RECIPE_AUDIT_REPORT.md.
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

ATLAS_PATH = BASE_DIR.parent / "app" / "public" / "model" / "atlas.json"
HIER_PATH = BASE_DIR / "WORLD_HIERARCHY_V7.json"

MUSLIM_MAJORITY_LEAVES = {
    "so", "sa", "ye", "om", "kw", "qa", "bh", "ae", "iq", "ir", "af", "pk", "bd",
    "ly", "dz", "tn", "ma", "eg", "sd", "mr", "ne", "td", "km", "dj", "mv", "bn",
    "uz", "kz", "kg", "tj", "tm", "az", "tr", "ps", "jo", "sy", "ng_north_hausa",
    "aceh_sumatra", "kelantan_malay", "cn_xinjiang",
}
PORK_RE = re.compile(r"\b(pork|bacon|ham|prosciutto|pancetta|chorizo|lard|salami|pepperoni|carnitas|char siu|tonkotsu)\b", re.I)

TOO_GENERIC_KW = {
    "pie", "meat pie", "beef pie", "soup", "stew", "rice", "curry", "bread", "cake", "fish", "beef",
    "pork", "lamb", "roast lamb", "lamb roast", "chicken", "chicken pot", "salad", "mango salad",
    "pasta", "macaroni", "noodle", "noodles", "roast", "grill", "bbq", "barbecue", "fried", "baked",
    "baked eggs", "avocado toast", "smashed avo", "sausage roll", "prawn", "prawns", "prawn cocktail",
    "crab", "king crab", "mud crab", "salmon", "sweet potato", "coconut cream", "coconut milk",
    "cassava", "taro", "tapioca", "polenta", "couscous", "chutney", "maple", "macadamia", "spatchcock",
    "fern", "far east", "non", "api", "pap", "pom", "oka", "umu", "rio", "goa", "hue", "pei", "uae", "usa", "png",
    "sweet", "spicy", "hot", "sour", "tart", "bun", "roll", "tea", "coffee", "wine", "beer", "cheese",
    "sausage", "sausages", "dumpling", "dumplings", "pancake", "pancakes", "fritter", "fritters",
    "pudding", "custard", "jam", "sauce", "dip", "beans", "corn", "potato", "potatoes", "tomato",
    "apple", "berry", "peach", "cherry", "coconut", "mango", "banana", "chili", "pepper", "garlic",
    "ginger", "herb", "meat", "seafood", "shrimp", "lobster", "oyster", "cod", "tuna", "duck",
    "goose", "venison", "rabbit", "goat", "mutton", "scone", "pumpkin scones", "biscuit", "cookie",
    "muffin", "donut", "waffle", "omelette", "crepe", "tacos", "burger", "kebab", "dal", "paneer",
    "red rice", "white rice", "fried rice", "chili cheese", "meatballs", "gravy", "salsa",
    "west", "east", "north", "south", "central", "island", "coastal", "mountain", "tropical",
    "valley", "plain", "plains", "interior", "metro", "city", "town", "royal", "street", "home",
    "style", "classic", "modern", "new", "old", "big", "red", "green", "white", "black", "gold",
    "golden", "blue", "yellow", "brown", "sand", "sea", "lake", "river", "bay", "port", "cape", "gulf", "park",
}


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
                    if len(w) >= 4 and w not in TOO_GENERIC_KW:
                        kws.add(w)
            for field in ("name", "shortName", "city"):
                v = (src.get(field) or "").strip().lower()
                for part in re.split(r"[/,&()]+", v):
                    p = part.strip()
                    if len(p) >= 4 and p not in TOO_GENERIC_KW:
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
            "leak": 0, "generic": 0, "pork_violation": 0,
            "spam_ex": [], "leak_ex": [], "gen_ex": [], "pork_ex": [], "samples": [],
        }
        for _ in range(len(kitchens))
    ]
    g = collections.Counter()
    spam_toks = collections.Counter()
    leak_pairs = collections.Counter()
    pork_hits = []

    for d in dishes:
        title, reg_idx, fmt_idx, base_idx, cook_mins, veg, blurb, ing_ids, techs, course_idx, craft_idx = d
        st = leaf_stats[reg_idx]
        st["total"] += 1
        if len(st["samples"]) < 6:
            st["samples"].append(title)
        meta = leaf_meta[reg_idx]
        cid = meta["countryId"]
        lid = meta["id"]
        ing_names = {ingredients[i].lower() for i in ing_ids if 0 <= i < len(ingredients)}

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
            for lc in leaked:
                leak_pairs[(f"{meta['countryName']} ({lid})", lc)] += 1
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

        # Muslim-majority pork violation check
        if lid in MUSLIM_MAJORITY_LEAVES or cid in MUSLIM_MAJORITY_LEAVES:
            if PORK_RE.search(title) or any(p in ing_names for p in ("pork", "bacon", "ham", "lard", "ground pork", "pork belly", "pork rib")):
                st["pork_violation"] += 1
                g["pork_violation"] += 1
                pork_hits.append((lid, title))
                if len(st["pork_ex"]) < 4:
                    st["pork_ex"].append(title)

        is_auth = (not is_spam) and (not is_leak) and (has_native_title or distinct_hits >= 2)
        if is_auth:
            st["authentic"] += 1
            g["authentic"] += 1

    print(f"=== V7 INDEPENDENT RE-AUDIT ({total_dishes:,} dishes | {len(countries)} countries | {len(kitchens)} leaves) ===")
    print(f"  Authentic (native signal & clean): {g['authentic']:,} ({g['authentic']/total_dishes*100:.1f}%)  [V6 was 41.7%]")
    print(f"  Native title match:                {g['title_hit']:,} ({g['title_hit']/total_dishes*100:.1f}%)  [V6 was 37.4%]")
    print(f"  ANY Blog-Spam / Junk title:        {g['spam']:,} ({g['spam']/total_dishes*100:.2f}%)  [V6 was 2.1% / 702]")
    print(f"    - Clickbait={g['clickbait']}, Diet={g['diet']}, Appliance={g['appliance']}, Possessive={g['possessive']}")
    print(f"  Explicit Foreign-Country Leaks:    {g['leak']:,} ({g['leak']/total_dishes*100:.2f}%)  [V6 was 5.5% / 1,844]")
    print(f"  Generic Western Filler (no sig):   {g['generic']:,} ({g['generic']/total_dishes*100:.2f}%)  [V6 was 33.6% / 11,366]")
    print(f"  Muslim-majority Pork Violations:   {g['pork_violation']:,}")
    if pork_hits:
        print("    Pork hits:", pork_hits[:10])
    if spam_toks:
        print("  Spam tokens left:", spam_toks.most_common(15))
    if leak_pairs:
        print("  Top 15 remaining foreign-leak pairs:")
        for (l, fc), cnt in leak_pairs.most_common(15):
            print(f"    {l:42s} <- {fc:18s}: {cnt:3d}")

    # Check empty/tiny leaves
    counts = [(leaf_stats[i]["total"], leaf_meta[i]["id"], leaf_meta[i]["name"]) for i in range(len(kitchens))]
    counts.sort()
    print(f"\n  Empty leaves: {sum(1 for c, _, _ in counts if c == 0)} | Min leaf size: {counts[0][0]} ({counts[0][1]})")

    # Compute worst 20 leaves in V7
    ranked = []
    for i, meta in enumerate(leaf_meta):
        st = leaf_stats[i]
        n = max(1, st["total"])
        auth_r = st["authentic"] / n * 100
        leak_r = st["leak"] / n * 100
        spam_r = st["spam"] / n * 100
        gen_r = st["generic"] / n * 100
        ranked.append((auth_r - 1.5 * leak_r - 2.0 * spam_r - 0.5 * gen_r, meta, st, auth_r, leak_r, spam_r, gen_r))
    ranked.sort(key=lambda x: x[0])

    print("\n--- WORST 20 LEAVES IN V7 ---")
    for idx_r, (sc, meta, st, ar, lr, sr, gr) in enumerate(ranked[:20], 1):
        print(f"  {idx_r:2d}. {meta['id']:24s} ({meta['name']:28s}) n={st['total']:3d} Auth={ar:5.1f}% Leak={lr:4.1f}% Spam={sr:4.1f}% Gen={gr:4.1f}%")
        if st["leak_ex"] or st["spam_ex"] or st["gen_ex"]:
            print(f"        EX: {st['leak_ex'][:2] + st['spam_ex'][:2] + st['gen_ex'][:2]}")

    # Spot-check V6's worst offenders + V7's brand-new remote corners!
    by_id = {leaf_meta[i]["id"]: (leaf_meta[i], leaf_stats[i]) for i in range(len(kitchens))}
    print("\n--- BEFORE/AFTER SPOT-CHECK: V6 WORST OFFENDERS -> V7 ---")
    for lid in ["kg", "kz", "bt", "lv", "mn", "pg", "ba", "uy", "uz", "br_sao_paulo", "au_melbourne_vic", "au_sydney_nsw", "ru_siberia_far_east", "ro", "ly", "al", "ke", "fj", "so", "ng_north_hausa"]:
        if lid in by_id:
            m, st = by_id[lid]
            n = max(1, st["total"])
            print(f"  {lid:22s} n={n:3d} Auth={st['authentic']/n*100:5.1f}% Leak={st['leak']/n*100:4.1f}% Spam={st['spam']/n*100:4.1f}% Gen={st['generic']/n*100:4.1f}% | {st['samples'][:4]}")

    print("\n--- SPOT-CHECK: NEWLY ADDED V7 REMOTE CORNERS ---")
    for lid in ["gl", "fo", "us_alaska", "ca_nunavut_arctic", "ru_yakutia_sakha", "ru_kamchatka_chukotka", "au_perth_wa", "au_darwin_nt", "na", "bw", "zm", "rw", "td", "tm", "tj", "cn_tibet", "cn_xinjiang", "pf", "to", "gu", "bz", "sr", "br_amazonas_manaus", "ar_tierra_del_fuego", "es_canary_islands", "kw"]:
        if lid in by_id:
            m, st = by_id[lid]
            n = max(1, st["total"])
            print(f"  {lid:22s} n={n:3d} Auth={st['authentic']/n*100:5.1f}% Leak={st['leak']/n*100:4.1f}% Spam={st['spam']/n*100:4.1f}% | {st['samples'][:4]}")


if __name__ == "__main__":
    main()
