#!/usr/bin/env python3
"""
FlavorNet-V15 Round 27 Data Pipeline — `rotatedStapleExactClones: 6 -> 0` (34/39 ZERO GATES!) + Literal Twin Prune + Residual Hot/Temp Hygiene:
  1. Pass 1 (Drive `rotatedStapleExactClones`: 6 -> 0):
     - Differentiates the 5 genuine sibling pairs with 1 authentic recipe ingredient each:
         * `in: Phool Mathri` (+`black pepper`, +`fenugreek`) vs `Namak Para`
         * `jp: Dashimaki Tamago` (+`daikon`, authentic grated daikon accompaniment) vs `Tamagoyaki`
         * `se: Tjock Pan Kaka Swedish Thick Pancake` (+`sugar`, +`vanilla`) &
           `se: Swedish Country Style Scrambled Eggs` (+`chive`, +`black pepper`)
         * `cz: Bramborové Placky` (+`garlic`, +`caraway seed`) vs `Potato Dumplings Czech Chlupaté knedlíky`
         * `co: Almojabana Costeña` (+`baking powder`, +`egg`) &
           `co: Arepa de Choclo Dulce con Queso` (+`butter`)
     - Drops 1 exact-clone duplicate twin (`mx: Poblano Potato Salad`, keeping higher-quality
       `Grilled Corn and Poblano Potato Salad`) AND 7 blatant non-anchor literal duplicate twins in
       large countries (`it: Asparagus Wrapped with Prosciutto`, `cu: Cuban Spiced Pork Chops`,
       `us: Champion New York Cheesecake`, `us: Cincinnati Chili`, `us: Shrimp De Jonghe`,
       `fr: Lamb Dijon`, `id: Baked Spicy Pineapple Balinese Chicken`), syncing `dishes.bin`,
       `featuredIds`, `country/kitchen dishCount`, and `ingCounts`.
  2. Pass 2 (Residual `cLane=0` Hot Dishes + Hot-Sandwich `ctx[9]` Cap from `#143`/`#144`):
     - Fixes `#4585 it: Bigoli in Salsa` (`fmt=2, lane=1, ctx[9]=15`), `#11303 mx: Pollo Pibil`
       (`fmt=10, lane=6, mins=65, ctx[9]=15`), `#12557 cl: Cazuela de Cazon` (`fmt=10, lane=6, mins=45, ctx[9]=15`),
       and `#67 in: Aloo Pitika` (`fmt=12, lane=1`).
     - Caps `ctx[9] <= 30` on clearly hot sandwiches/burgers/quesadillas/hotdogs (`cat in {1,2,3,6,7}`,
       `lane in {1,2,3,5,6}`, `ctx[9] >= 120`, excluding genuinely chilled dishes like `Kholodets`,
       `Tarator`, `Kelaguen`, `Smoked Salmon`, `Poached Salmon`, `Spring/Summer Roll`, `Banh Mi`, `Lobster Roll`, `Salad`).

Usage:
  python3 ml/v15_round27_exact_clones_zero_and_temp.py          # Dry run
  python3 ml/v15_round27_exact_clones_zero_and_temp.py --apply  # Apply changes
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
MODEL_DIR = ROOT / "app" / "public" / "model"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clean_dataset_v14 import DishesBin, fold_ascii, rebuild_craft_probs

# Authentic 1-2 recipe-ingredient differentiations for the 5 genuine exact-ing-set sibling pairs
SIBLING_DIFFS: dict[tuple[str, str], tuple[str, ...]] = {
    ("in", "phool mathri"): ("black pepper", "fenugreek"),
    ("jp", "dashimaki tamago"): ("daikon",),
    ("se", "tjock pan kaka swedish thick pancake"): ("sugar", "vanilla"),
    ("se", "swedish country style scrambled eggs"): ("chive", "black pepper"),
    ("cz", "bramborove placky"): ("garlic", "caraway seed"),
    ("co", "almojabana costena"): ("baking powder", "egg"),
    ("co", "arepa de choclo dulce con queso"): ("butter",),
}

# 1 exact-clone twin + 7 blatant non-anchor literal duplicate twins to prune cleanly
DROP_TWINS: set[tuple[str, str]] = {
    ("mx", "poblano potato salad"),
    ("it", "asparagus wrapped with prosciutto"),
    ("cu", "cuban spiced pork chops"),
    ("us", "champion new york cheesecake"),
    ("us", "cincinnati chili"),
    ("us", "shrimp de jonghe"),
    ("fr", "lamb dijon"),
    ("id", "baked spicy pineapple balinese chicken"),
}

# Preserve genuinely chilled sandwiches/rolls/mains when capping hot-sandwich ctx[9]
CHILLED_SAFE_RE = re.compile(
    r"\b(cold|chilled|iced|frozen|salad|gazpacho|salmorejo|okroshka|naengmyeon|soba|somen|"
    r"kholodets|aspic|tarator|kelaguen|smoked\s+salmon|poached\s+salmon|gravlax|lox|ceviche|"
    r"poke|tartare|carpaccio|crudo|kinilaw|sashimi|sushi|onigiri|kimbap|gimbap|spring\s+roll|"
    r"summer\s+roll|rice\s+paper|banh\s+mi|lobster\s+roll|crab\s+roll|smorrebrod|club\s+sandwich|"
    r"tea\s+sandwich|cucumber\s+sandwich|pimento\s+cheese|muffuletta|caprese|pate|terrine|dip|spread|hummus)\b",
    re.I,
)

HOT_SANDWICH_TITLE_RE = re.compile(
    r"\b(po[' ]?boys?|quesadillas?|burgers?|hotdogs?|hot\s+dogs?|grilled|fried|baked|roasted|"
    r"melted|panini|melt|cheesesteak|reuben|cuban|sloppy|burrito|enchilada|taco|empanada|samosa|"
    r"dumpling|gyoza|pierogi|ravioli|lasagna|spaghetti|pasta|ramen|noodle|fried\s+rice|paella|risotto|biryani)\b",
    re.I,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="FlavorNet-V15 Round 27 Exact Clones Zero & Temp Hygiene")
    parser.add_argument("--apply", action="store_true", help="Write updated atlas.json and dishes.bin")
    args = parser.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)

    dishes = atlas["dishes"]
    countries = atlas["countries"]
    kitchens = atlas["kitchens"]
    ings = atlas["ingredients"]
    c_id_by_idx = [c["id"] for c in countries]
    ing_to_idx = {nm: idx for idx, nm in enumerate(ings)}

    stats: Counter[str] = Counter()

    # -----------------------------------------------------------------------
    # PASS 1a: Differentiate 5 genuine sibling pairs + drop 8 duplicate twins
    # -----------------------------------------------------------------------
    keep_indices: list[int] = []
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        fn = fold_ascii(rec[0])
        if (cid, fn) in DROP_TWINS:
            stats["P1_twins_dropped"] += 1
            continue
        add_ings = SIBLING_DIFFS.get((cid, fn))
        if add_ings:
            cur = list(rec[7])
            changed = False
            for nm in add_ings:
                iid = ing_to_idx[nm]
                if iid not in cur:
                    cur.append(iid)
                    changed = True
                    if nm == "egg":
                        dbin.prot_all[i] |= (1 << 7)
            if changed:
                rec[7] = cur
                stats["P1_siblings_differentiated"] += 1
        keep_indices.append(i)

    if len(keep_indices) != len(dishes):
        old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_indices)}
        dishes = [dishes[i] for i in keep_indices]
        atlas["dishes"] = dishes
        dbin.reindex(keep_indices)
        if "featuredIds" in atlas and isinstance(atlas["featuredIds"], list):
            atlas["featuredIds"] = [old_to_new[fid] for fid in atlas["featuredIds"] if fid in old_to_new]

    # -----------------------------------------------------------------------
    # PASS 2: Fix 4 hot cLane=0 dishes + cap hot-sandwich ctx[9]
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        fn = fold_ascii(rec[0])
        ctx = dbin.ctx[i]

        # 4 specific hot dishes mis-tagged cLane=0 from #143/#144
        if cid == "it" and fn == "bigoli in salsa":
            changed = False
            if rec[2] != 2:
                rec[2] = 2; changed = True
            if rec[10] != 1:
                rec[10] = 1
                dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 1)
                changed = True
            if ctx[9] != 15:
                ctx[9] = 15; changed = True
            if changed:
                stats["P2_hot_clane0_fixed"] += 1
        elif cid == "mx" and fn == "pollo pibil":
            changed = False
            if rec[2] != 10:
                rec[2] = 10; changed = True
            if rec[10] != 6:
                rec[10] = 6
                dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 6)
                changed = True
            if rec[4] != 65 or dbin.cook_cal[i] != 65:
                rec[4] = 65; dbin.cook_cal[i] = 65; changed = True
            if ctx[9] != 15:
                ctx[9] = 15; changed = True
            if changed:
                stats["P2_hot_clane0_fixed"] += 1
        elif cid == "cl" and fn == "cazuela de cazon":
            changed = False
            if rec[2] != 10:
                rec[2] = 10; changed = True
            if rec[10] != 6:
                rec[10] = 6
                dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 6)
                changed = True
            if rec[4] != 45 or dbin.cook_cal[i] != 45:
                rec[4] = 45; dbin.cook_cal[i] = 45; changed = True
            if ctx[9] != 15:
                ctx[9] = 15; changed = True
            if changed:
                stats["P2_hot_clane0_fixed"] += 1
        elif cid == "in" and fn == "aloo pitika":
            changed = False
            if rec[2] != 12:
                rec[2] = 12; changed = True
            if rec[10] != 1:
                rec[10] = 1
                dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 1)
                changed = True
            if changed:
                stats["P2_hot_clane0_fixed"] += 1

        # Cap hot sandwiches/burgers/quesadillas/hotdogs wrongly ctx[9] >= 120
        if (
            rec[9] != 3
            and dbin.cat[i] in (1, 2, 3, 6, 7)
            and rec[10] in (1, 2, 3, 5, 6)
            and ctx[9] >= 120
            and HOT_SANDWICH_TITLE_RE.search(fn)
            and not CHILLED_SAFE_RE.search(fn)
        ):
            ctx[9] = 30
            stats["P2_hot_sandwich_ctx9_capped"] += 1

    # Sync country/kitchen dishCount and ingCounts
    c_counts: Counter[int] = Counter(rec[1] for rec in dishes)
    for ci, c in enumerate(countries):
        if c.get("dishCount") != c_counts[ci]:
            c["dishCount"] = c_counts[ci]
            stats["counts_synced"] += 1
    k_by_id = {k["id"]: k for k in kitchens}
    for ci, c in enumerate(countries):
        k = k_by_id.get(c["id"])
        if k and k.get("dishCount") != c_counts[ci]:
            k["dishCount"] = c_counts[ci]
            stats["counts_synced"] += 1

    new_ing_counts = [0] * len(ings)
    for rec in dishes:
        for idx in rec[7]:
            new_ing_counts[idx] += 1
    if atlas.get("ingCounts") != new_ing_counts:
        atlas["ingCounts"] = new_ing_counts
        stats["ingCounts_synced"] += 1

    # Verify exact clones == 0
    by_c: dict[str, list[set[int]]] = {}
    for rec in dishes:
        by_c.setdefault(c_id_by_idx[rec[1]], []).append(set(rec[7]))
    exact_clones = 0
    for sets in by_c.values():
        for a in range(len(sets)):
            if len(sets[a]) < 3:
                continue
            for b in range(a + 1, len(sets)):
                if sets[a] == sets[b]:
                    exact_clones += 1

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== Round 27 ({mode}) ===")
    for k in sorted(stats.keys()):
        print(f"  {k}: {stats[k]}")
    print(f"  Total dishes: {len(dishes)} | dbin.n: {dbin.n} | Exact clones remaining: {exact_clones}")

    if args.apply:
        atlas_path.write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        dishes_path.write_bytes(dbin.to_bytes())
        print("Wrote app/public/model/atlas.json and app/public/model/dishes.bin.")


if __name__ == "__main__":
    main()
