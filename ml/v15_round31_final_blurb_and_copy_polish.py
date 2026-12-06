#!/usr/bin/env python3
"""
FlavorNet-V15 Round 31 Pipeline — Final Museum-Grade Page-1 Blurb Polish & Djibouti Beverage Replacement:
  1. Fixes the last 4 broken Page-1 blurbs found in the full 15,209-dish audit (`#159`):
     - `jp: Tempura` (#2354): fixes truncated "...and deep." -> "...deep-fried until crisp."
     - `us: Knish` (#9006): fixes truncated "...or sometimes deep." -> "...baked or deep-fried."
     - `ca: Fèves au Lard` (#11048): fixes truncated "...that is then slow." -> "...slow-cooked until rich."
     - `gl: Suaasat` (#13535): strips empty "(Greenlandic pronunciation: )" parenthetical cleanly.
  2. Replaces beverage `dj: Thé Djiboutien` (#13470) in-place with an authentic Djiboutian savory dish:
     `Nafaqo (Djiboutian Spiced Lentil & Potato Patties)` synthesized via `synthesize_v15_dish()`
     with donor-blended DSH9 vectors, zero dupes, and synced `ingCounts`.

Usage:
  python3 ml/v15_round31_final_blurb_and_copy_polish.py          # Dry run
  python3 ml/v15_round31_final_blurb_and_copy_polish.py --apply  # Apply changes
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
MODEL_DIR = ROOT / "app" / "public" / "model"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clean_dataset_v14 import DishesBin, fold_ascii
from v15_ingest_helper import synthesize_v15_dish

BLURB_FIXES: dict[tuple[str, str], str] = {
    ("jp", "tempura"): (
        "Japanese specialty of seafood and vegetables coated in a light airy batter and deep-fried until crisp."
    ),
    ("us", "knish"): (
        "Savory Ashkenazi-American pastry of seasoned filling wrapped in tender dough, baked or deep-fried."
    ),
    ("ca", "feves au lard"): (
        "Traditional Quebecois white beans mixed with bacon and maple syrup or molasses, slow-cooked until rich."
    ),
    ("gl", "suaasat"): (
        "Suaasat is a traditional Greenlandic soup slow-simmered with meat, onions, potatoes, and pearl barley."
    ),
}

DJ_REPLACEMENT = {
    "target_key": ("dj", "the djiboutien"),
    "name": "Nafaqo (Djiboutian Spiced Lentil & Potato Fritters)",
    "blurb": "Crisp golden Djiboutian potato and lentil patties spiced with cumin, garlic, cilantro, and green chili.",
    "ings": ["potato", "lentil", "onion", "garlic", "cumin", "cilantro", "green chili", "vegetable oil"],
    "hint_category": "crispy fried fritter",
}

ROW_FIELD_MAP = [
    ("zs_rows", "zs_row"),
    ("zs_scales", "zs_scale"),
    ("flav", "flav"),
    ("arch", "arch"),
    ("reg_spec", "reg_spec"),
    ("ctx", "ctx"),
    ("lineage", "lineage"),
    ("zc_rows", "zc_row"),
    ("zc_scales", "zc_scale"),
    ("craft_probs", "craft_probs"),
    ("cook_cal", "cook_cal"),
    ("cat", "cat"),
    ("subfmt", "subfmt"),
    ("dish_flags", "dish_flags"),
    ("quality", "quality"),
    ("meat_title", "meat_title"),
    ("meat_all", "meat_all"),
    ("hero_t_lo", "hero_t_lo"),
    ("hero_t_hi", "hero_t_hi"),
    ("hero_a_lo", "hero_a_lo"),
    ("hero_a_hi", "hero_a_hi"),
    ("prot_title", "prot_title"),
    ("prot_all", "prot_all"),
    ("carrier", "carrier"),
    ("dessert", "dessert"),
    ("spice_mask", "spice_mask"),
    ("veg_title", "veg_title"),
    ("veg_all", "veg_all"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="FlavorNet-V15 Round 31 Page-1 Blurb Polish & Djibouti Beverage Replacement")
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
    used_blurbs = {d[6] for d in dishes}

    stats: Counter[str] = Counter()

    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        fn = fold_ascii(rec[0])
        key = (cid, fn)

        if key in BLURB_FIXES:
            new_b = BLURB_FIXES[key]
            if rec[6] != new_b:
                rec[6] = new_b
                used_blurbs.add(new_b)
                stats["P1_blurbs_fixed"] += 1

        if key == DJ_REPLACEMENT["target_key"]:
            ing_ids = [ing_to_idx[nm] for nm in DJ_REPLACEMENT["ings"]]
            new_rec, new_row = synthesize_v15_dish(
                atlas=atlas,
                dbin=dbin,
                cidx=rec[1],
                name=DJ_REPLACEMENT["name"],
                raw_blurb=DJ_REPLACEMENT["blurb"],
                ing_ids=ing_ids,
                used_blurbs=used_blurbs,
                hint_category=DJ_REPLACEMENT["hint_category"],
            )
            # Ensure crisp non-chilled, non-dessert savory context
            new_row["ctx"][5] = 0
            new_row["ctx"][9] = min(new_row["ctx"][9], 40)
            dishes[i] = new_rec
            for attr, row_key in ROW_FIELD_MAP:
                getattr(dbin, attr)[i] = new_row[row_key]
            stats["P1_dj_beverage_replaced"] += 1
            print(f"  Replaced #{i} dj:Thé Djiboutien -> {new_rec[0]} | cat={new_row['cat']} fmt={new_rec[2]} course={new_rec[9]} lane={new_rec[10]} veg={new_rec[5]} mins={new_rec[4]}")

    # Recompute exact ingCounts
    new_counts = [0] * len(ings)
    for rec in dishes:
        for idx in rec[7]:
            new_counts[idx] += 1
    if atlas.get("ingCounts") != new_counts:
        atlas["ingCounts"] = new_counts
        stats["ingCounts_synced"] += 1

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== Round 31 ({mode}) ===")
    for k in sorted(stats.keys()):
        print(f"  {k}: {stats[k]}")
    print(f"  Total dishes: {len(dishes)} | dbin.n: {dbin.n}")

    if args.apply:
        atlas_path.write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        dishes_path.write_bytes(dbin.to_bytes())
        print("Wrote app/public/model/atlas.json and app/public/model/dishes.bin.")


if __name__ == "__main__":
    main()
