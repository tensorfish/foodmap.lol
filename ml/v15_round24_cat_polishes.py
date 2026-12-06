#!/usr/bin/env python3
"""
FlavorNet-V15 Round 24 Data Polish Pipeline — Bouillon D'awara + Italian Fregola Pasta Category Fixes:
  1. Fixes `gf|Bouillon D'awara` (iconic French Guianese slow-braised awara-palm stew) from
     misclassified `cat=9 (grilled_roasted_seared), lane=2 (char), mins=27` ->
     `fmt=10 (Slow Braise & Roast), cat=5 (curry_stew_braise), lane=6 (simmer), mins=90, arch=rich_curry_stew`.
  2. Fixes all 6 Italian `Fregola` toasted semolina pasta dishes wrongly classified as `cat=3 (rice_grain_dish)`
     (`Sardinian Fregola with Lamb`, `Sardinian Clams with Fregola`, `Sardinian Fregola with Chickpeas and Tomato`,
     `Fregola with Clams and Bottarga`, `Fregola with Clams and Mussels`, `Fregola With Tuna And Bottarga`)
     -> `fmt=2 (Noodles & Pasta), cat=1 (dry_noodle_pasta), course=1 (Bowl & Soup), arch=dry_pasta`.

Usage:
  python3 ml/v15_round24_cat_polishes.py          # Dry run
  python3 ml/v15_round24_cat_polishes.py --apply  # Apply changes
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

from clean_dataset_v14 import CAT_IDX, DishesBin, fold_ascii, rebuild_craft_probs
from v15_round1_p0_fixes import ARCH_IDX, infer_lineage_from_arch


def main() -> None:
    parser = argparse.ArgumentParser(description="FlavorNet-V15 Round 24 Cat Polishes")
    parser.add_argument("--apply", action="store_true", help="Write updated atlas.json and dishes.bin")
    args = parser.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)

    dishes = atlas["dishes"]
    ings = atlas["ingredients"]
    c_id_by_idx = [c["id"] for c in atlas["countries"]]
    stats: Counter[str] = Counter()

    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        fn = fold_ascii(rec[0])

        # 1. gf|Bouillon D'awara -> curry_stew_braise / Slow Braise / simmer / 90m
        if cid == "gf" and "awara" in fn:
            changed = False
            if rec[2] != 10:
                rec[2] = 10; changed = True
            if dbin.cat[i] != CAT_IDX["curry_stew_braise"]:
                dbin.cat[i] = CAT_IDX["curry_stew_braise"]; changed = True
            if rec[9] != 0:
                rec[9] = 0; changed = True
            if rec[10] != 6:
                rec[10] = 6
                dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 6)
                changed = True
            if rec[4] != 90 or dbin.cook_cal[i] != 90:
                rec[4] = 90; dbin.cook_cal[i] = 90; changed = True
            if dbin.arch[i] != ARCH_IDX["rich_curry_stew"]:
                dbin.arch[i] = ARCH_IDX["rich_curry_stew"]
                dbin.lineage[i] = infer_lineage_from_arch(
                    rec[0], rec[6], [ings[k] for k in rec[7]], ARCH_IDX["rich_curry_stew"],
                    rec[2], rec[3], rec[10], rec[9], rec[5]
                )
                changed = True
            if changed:
                stats["P1_bouillon_awara_fixed"] += 1

        # 2. Italian Fregola pasta dishes wrongly marked cat=3 (rice_grain_dish) -> dry_noodle_pasta
        if cid == "it" and "fregola" in fn and dbin.cat[i] == CAT_IDX["rice_grain_dish"]:
            rec[2] = 2
            dbin.cat[i] = CAT_IDX["dry_noodle_pasta"]
            rec[9] = 1
            dbin.arch[i] = ARCH_IDX["dry_pasta"]
            dbin.lineage[i] = infer_lineage_from_arch(
                rec[0], rec[6], [ings[k] for k in rec[7]], ARCH_IDX["dry_pasta"],
                rec[2], rec[3], rec[10], rec[9], rec[5]
            )
            stats["P2_fregola_pasta_fixed"] += 1

        # 3. id|Tempeh Cake already fmt=8 (Crisp & Fried) -> sync cat=8 (crisp_fried), lane=3 (crisp)
        if cid == "id" and fn == "tempeh cake" and dbin.cat[i] != CAT_IDX["crisp_fried"]:
            rec[2] = 8
            dbin.cat[i] = CAT_IDX["crisp_fried"]
            rec[10] = 3
            dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 3)
            dbin.arch[i] = ARCH_IDX["fried_crispy_cutlet"]
            dbin.lineage[i] = infer_lineage_from_arch(
                rec[0], rec[6], [ings[k] for k in rec[7]], ARCH_IDX["fried_crispy_cutlet"],
                rec[2], rec[3], rec[10], rec[9], rec[5]
            )
            stats["P3_tempeh_cake_fixed"] += 1

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== Round 24 Cat Polishes ({mode}) ===")
    for k in sorted(stats.keys()):
        print(f"  {k}: {stats[k]}")
    print(f"  Total dishes: {len(dishes)} | dbin.n: {dbin.n}")

    if args.apply:
        atlas_path.write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        dishes_path.write_bytes(dbin.to_bytes())
        print("Wrote app/public/model/atlas.json and app/public/model/dishes.bin.")


if __name__ == "__main__":
    main()
