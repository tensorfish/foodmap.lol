#!/usr/bin/env python3
"""
FlavorNet-V15 Round 28 Data Pipeline — Two-Way `drumstick veg` Fix + Pure-Plant `veg=1` Restoration + Iconic `meat_all=0` Protein Backfill:
  1. Pass 1a (Strip bogus moringa `'drumstick veg'` from chicken-drumstick dishes):
     - Removes `'drumstick veg'` (moringa pod) from non-veg chicken-drumstick dishes where the
       original parser confused chicken drumstick with moringa drumstick (`Goan Style Frango Vera`,
       `Chinese Chicken Stew with Potatoes`, `Peeled Chili Chicken Soup with Rice Noodles`,
       `Char Siu Chicken Drumsticks`), keeping every dish >= 3 active ingredients.
  2. Pass 1b (Pure-Plant `veg=1, base=5` Restoration):
     - Restores `veg=1, base=5 (Plant-Based)` on verified pure-plant dishes wrongly marked `veg=0`
       with ZERO animal ingredients, broths, sauces, or meat/seafood titles:
         * 6 moringa/jackfruit/soy-meat dishes (`Drumstick Flower Thoran`, `Kerala Drumstick Leaf Thoran`,
           `Corn And Drumstick Leaves Salad`, `Spicy Drumstick Curry`, `Awadhi Style Kathal Ke Kebab`,
           `Sri Lankan Soy Meat Curry`)
         * 7 pure-vegetable chowders wrongly tagged Seafood (`Basque Rice-And-Kale Chowder`,
           `Bavarian Cabbage Chowder`, `Pennsylvania Dutch Corn Chowder`, `Acadian Potato Chowder`,
           `Poblano Corn Chowder`, `Roasted Poblano Corn Chowder`, `New Zealand Sweet Potato Chowder`).
  3. Pass 2 (Iconic Non-Veg `meat_all == 0` Protein Backfill):
     - Backfills canonical active protein vocab ID + syncs `meat_title`/`meat_all`/`prot_title`/`prot_all`
       on ~54 unmistakable iconic non-veg savory dishes sitting at `meat_all == 0`:
       `Har Gow` (`shrimp`), `Guobaorou`/`Kau Yoke`/`Ribs` (`pork`), `Oxtails`/`Short Ribs`/`Nihari`/
       `Paya`/`Haleem`/`Shami`/`Gola`/`Bun Kabab` (`beef`), `Galouti`/`Keema`/`Attirachi`/`Hyderabadi Marag`/
       `Kashmiri Chops`/`Lamb Ribs` (`lamb`), `Meen`/`Macher`/`Bhetki`/`Walleye`/`Pickerel`/`Codfish`
       (`white fish`), `Kokur`/`Koli` (`chicken`), `Boerewors` (`sausage`).
     - Recomputes exact `atlas["ingCounts"]`.

Usage:
  python3 ml/v15_round28_veg_drumstick_and_iconic_proteins.py          # Dry run
  python3 ml/v15_round28_veg_drumstick_and_iconic_proteins.py --apply  # Apply changes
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

from clean_dataset_v14 import DishesBin, fold_ascii

# 4 chicken-drumstick dishes that received bogus moringa 'drumstick veg'
STRIP_DRUMSTICK_VEG_KEYS: set[tuple[str, str]] = {
    ("in", "goan style frango vera"),
    ("cn", "chinese chicken stew with potatoes"),
    ("tw", "peeled chili chicken soup with rice noodles"),
    ("hk", "char siu chicken drumsticks"),
}

# 13 verified 100% pure-plant dishes wrongly marked veg=0 (0 animal ings/broths/sauces/fats)
PURE_PLANT_RESTORE_KEYS: set[tuple[str, str]] = {
    ("in", "drumstick flower thoran"),
    ("in", "kerala drumstick leaf thoran"),
    ("in", "corn and drumstick leaves salad"),
    ("lk", "spicy drumstick curry"),
    ("in", "awadhi style kathal ke kebab"),
    ("lk", "sri lankan soy meat curry"),
    ("es", "basque rice-and-kale chowder"),
    ("de", "bavarian cabbage chowder"),
    ("us", "pennsylvania dutch corn chowder"),
    ("ca", "acadian potato chowder"),
    ("mx", "poblano corn chowder"),
    ("mx", "roasted poblano corn chowder"),
    ("nz", "new zealand sweet potato chowder"),
}

# Unmistakable iconic non-veg dishes currently sitting at meat_all == 0 & meat_title == 0
# (label, regex, canonical_vocab, meat_bit, prot_bit)
ICONIC_NONVEG_RULES: list[tuple[str, re.Pattern[str], str, int, int]] = [
    ("shrimp", re.compile(r"\b(har\s+gow|ha\s+gow|hargow)\b"), "shrimp", 1 << 18, 1 << 6),
    (
        "pork",
        re.compile(r"\b(guobaorou|guo\s+bao\s+rou|kau\s+yoke|spare\s?ribs?|baby\s+back\s+ribs?|(?<!beef\s)(?<!lamb\s)(?<!short\s)\bribs?\b)\b"),
        "pork",
        1 << 8,
        1 << 4,
    ),
    (
        "beef",
        re.compile(r"\b(oxtails?|short\s+ribs?|beef\s+ribs?|shami\s+kebabs?|shami\s+kababs?|haleem|nihari|paya|bun\s+kabab|gola\s+kabab|peshawari\s+kabab)\b"),
        "beef",
        1 << 4,
        1 << 2,
    ),
    (
        "lamb",
        re.compile(r"\b(galouti|keema|kheema|attirachi|hyderabadi\s+marag|kashmiri\s+chops?|shami\s+mutsch|lamb\s+ribs?)\b"),
        "lamb",
        1 << 6,
        1 << 3,
    ),
    (
        "fish",
        re.compile(r"\b(meen|macher|bhetki|machh?er|machor|walleye|pickerel|codfish)\b"),
        "white fish",
        1 << 17,
        1 << 5,
    ),
    (
        "chicken",
        re.compile(r"\b(kokur|nati\s+koli|\bkoli\b|koli\s+saaru)\b"),
        "chicken",
        1 << 0,
        1 << 0,
    ),
    (
        "sausage",
        re.compile(r"\b(boerewors)\b"),
        "sausage",
        1 << 8,
        1 << 4,
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="FlavorNet-V15 Round 28 Veg/Drumstick & Iconic Protein Backfill")
    parser.add_argument("--apply", action="store_true", help="Write updated atlas.json and dishes.bin")
    args = parser.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)

    dishes = atlas["dishes"]
    ings = atlas["ingredients"]
    c_id_by_idx = [c["id"] for c in atlas["countries"]]
    ing_to_idx = {nm: idx for idx, nm in enumerate(ings)}
    dv_idx = ing_to_idx["drumstick veg"]

    stats: Counter[str] = Counter()

    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        fn = fold_ascii(rec[0])
        key = (cid, fn)

        # Pass 1a: Strip bogus 'drumstick veg' from chicken-drumstick dishes
        if key in STRIP_DRUMSTICK_VEG_KEYS and dv_idx in rec[7]:
            new_ings = [x for x in rec[7] if x != dv_idx]
            if len(new_ings) >= 3:
                rec[7] = new_ings
                stats["P1a_drumstick_veg_stripped"] += 1

        # Pass 1b: Restore pure-plant veg=1, base=5
        if key in PURE_PLANT_RESTORE_KEYS:
            changed = False
            if rec[5] != 1:
                rec[5] = 1
                changed = True
            if rec[3] != 5:
                rec[3] = 5
                changed = True
            if dbin.meat_all[i] != 0 or dbin.meat_title[i] != 0:
                dbin.meat_all[i] = 0
                dbin.meat_title[i] = 0
                changed = True
            if changed:
                stats["P1b_pure_plant_restored"] += 1
            continue

        # Pass 2: Iconic non-veg meat_all==0 protein backfill
        if rec[9] == 3 or rec[5] == 1:
            continue
        if dbin.meat_all[i] != 0 or dbin.meat_title[i] != 0:
            continue
        for lbl, rx, canon, mbit, pbit in ICONIC_NONVEG_RULES:
            if rx.search(fn):
                cid_ing = ing_to_idx[canon]
                if cid_ing not in rec[7]:
                    rec[7] = [cid_ing] + rec[7]
                dbin.meat_all[i] |= mbit
                dbin.meat_title[i] |= mbit
                dbin.prot_all[i] |= pbit
                dbin.prot_title[i] |= pbit
                stats["P2_iconic_nonveg_backfilled"] += 1
                stats[f"P2_by_{lbl}"] += 1
                break

    # Recompute exact ingCounts
    new_counts = [0] * len(ings)
    for rec in dishes:
        for idx in rec[7]:
            new_counts[idx] += 1
    if atlas.get("ingCounts") != new_counts:
        atlas["ingCounts"] = new_counts
        stats["ingCounts_synced"] += 1

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== Round 28 ({mode}) ===")
    for k in sorted(stats.keys()):
        print(f"  {k}: {stats[k]}")
    print(f"  Total dishes: {len(dishes)} | dbin.n: {dbin.n}")

    if args.apply:
        atlas_path.write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        dishes_path.write_bytes(dbin.to_bytes())
        print("Wrote app/public/model/atlas.json and app/public/model/dishes.bin.")


if __name__ == "__main__":
    main()
