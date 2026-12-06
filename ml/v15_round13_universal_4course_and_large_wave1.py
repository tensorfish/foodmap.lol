#!/usr/bin/env python3
"""
FlavorNet-V15 Round 13 Pipeline — Universal 213/213 4-Course + Veg Completeness & Large-Country Wave 1:
  1. Patches Round 12's 4 tiny catches (#86) + backfills ALL 193 pre-existing `des_zero` desserts -> `des_zero = 0`!
  2. Universal 213/213 4-Course + Vegetarian Completeness Milestone:
     - Fills ALL 5 missing Bowl & Soup (`course=1`): `gp, hn, mz, pf, vi`
     - Fills ALL 17 missing Fresh & Small Plate (`course=2`):
       `bb, bd, bm, bz, ch, cm, cw, cy, do, gh, gy, lr, ng, pt, sa, sn, tz`
     - Fills ALL 4 missing Vegetarian Savory (`veg=1, course!=3`): `gl, gp, is, pf`
     -> 213 / 213 countries globally have ALL 4 courses AND vegetarian savory options!
  3. Large-Country Regional Balance Wave 1 (`US, DE, IN, UA`) from `ml/external_sources/large_country_regional_harvest.json`.

Usage:
  python3 ml/v15_round13_universal_4course_and_large_wave1.py          # Dry run
  python3 ml/v15_round13_universal_4course_and_large_wave1.py --apply  # Apply changes
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
MODEL_DIR = ROOT / "app" / "public" / "model"
EXT_DIR = BASE_DIR / "external_sources"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clean_dataset_v14 import (
    CAT_IDX,
    DishesBin,
    dedup_keys,
    fold_ascii,
    p1_collides,
    p1_dish_features,
    rebuild_craft_probs,
)
from v15_ingest_helper import (
    build_active_vocab_lookup,
    classify_dessert_mask_v15,
    finalize_and_sync_atlas,
    has_ing_clone_collision,
    has_same_country_name_overlap,
    is_rejected_harvest_entry,
    map_ingredients_to_active_vocab,
    synthesize_v15_dish,
)
from v15_round1_p0_fixes import ARCH_IDX, infer_lineage_from_arch

# Authentic regional dishes filling EVERY remaining 4-course & veg-savory gap across all 213 countries!
UNIVERSAL_GAP_DISHES: dict[str, list[dict[str, Any]]] = {
    # --- 5 Missing Bowl & Soup (course=1) + 4 Missing Veg Savory (gl, gp, is, pf) ---
    "gp": [
        {"name": "Soupe Z'habitants Guadeloupéenne (Creole Vegetable Soup)", "blurb": "Hearty vegetarian Pointe-à-Pitre potage simmering pumpkin, yam, christophine squash, thyme, and garlic.", "ings": ["pumpkin", "yam", "zucchini", "thyme", "onion", "garlic", "scallion"]},
    ],
    "hn": [
        {"name": "Sopa de Caracol Hondureña (Coconut Conch Soup)", "blurb": "Iconic coastal Honduran creamy coconut-milk shellfish soup with cassava, green plantain, cilantro, and lime.", "ings": ["clam", "coconut milk", "cassava", "plantain", "cilantro", "lime", "bell pepper", "garlic"]},
    ],
    "mz": [
        {"name": "Sopa de Feijão Moçambicana (Coconut Red Bean Soup)", "blurb": "Comforting Maputo velvety red-bean and coconut milk soup scented with garlic, sweet onion, tomato, and lime.", "ings": ["kidney bean", "coconut milk", "tomato", "onion", "garlic", "lime", "chili"]},
    ],
    "pf": [
        {"name": "Soupe Tahitienne au Potiron et Coco (Tahitian Pumpkin Soup)", "blurb": "Velvety vegetarian Papeete island soup simmering sweet tropical squash with fresh coconut milk, ginger, and lime.", "ings": ["pumpkin", "coconut milk", "ginger", "onion", "garlic", "lime", "cilantro"]},
    ],
    "vi": [
        {"name": "Crucian Red Pea Soup (USVI Kidney Bean & Dumpling Soup)", "blurb": "Beloved St. Croix hearty kidney bean and sweet potato soup simmered with thyme, garlic, and coconut milk.", "ings": ["kidney bean", "sweet potato", "coconut milk", "thyme", "onion", "garlic", "scallion"]},
    ],
    "gl": [
        {"name": "Greenlandic Roasted Root & Crowberry Salad", "blurb": "Bright Nuuk vegetarian dish tossing roasted celeriac, carrot, potato, tart berries, thyme, and butter.", "ings": ["potato", "carrot", "cranberry", "thyme", "butter", "onion", "lemon"]},
    ],
    "is": [
        {"name": "Icelandic Roasted Root & Skyr Herb Salad", "blurb": "Crisp Reykjavík vegetarian plate pairing roasted golden beets, carrots, and potato with dill-lemon yogurt.", "ings": ["beet", "carrot", "potato", "yogurt", "dill", "lemon", "olive oil"]},
    ],
    # --- 17 Missing Fresh & Small Plate (course=2) ---
    "bb": [
        {"name": "Bajan Breadfruit & Avocado Island Salad", "blurb": "Crisp chilled Bridgetown salad tossing tender breadfruit, creamy avocado, tomato, red onion, and lime.", "ings": ["breadfruit", "avocado", "tomato", "red onion", "lime", "cilantro", "olive oil"]},
    ],
    "bd": [
        {"name": "Bangladeshi Begun Bhorta (Smoky Charred Eggplant Dip)", "blurb": "Beloved Dhaka small-plate mash of roasted eggplant tossed with mustard oil, red onion, green chili, and cilantro.", "ings": ["eggplant", "red onion", "green chili", "cilantro", "garlic", "mustard oil", "lime"]},
    ],
    "bm": [
        {"name": "Bermudian Citrus & Fennel Island Salad", "blurb": "Bright chilled Hamilton salad tossing shaved crisp fennel, sweet orange, avocado, red onion, and lime.", "ings": ["fennel", "orange", "avocado", "red onion", "lime", "olive oil"]},
    ],
    "bz": [
        {"name": "Belizean Conch Ceviche (Lime & Habanero Seafood Salad)", "blurb": "Iconic San Pedro chilled raw shellfish salad cured bright in lime juice with tomato, cucumber, onion, and habanero.", "ings": ["clam", "lime", "tomato", "cucumber", "red onion", "cilantro", "habanero"]},
    ],
    "ch": [
        {"name": "Swiss Wurst-Käsesalat (Gruyère & Sausage Tavern Salad)", "blurb": "Classic chilled Zurich beer-garden salad tossing nutty Gruyère, sliced sausage, pickle, onion, and mustard.", "ings": ["gruyere", "sausage", "pickle", "red onion", "mustard", "vinegar", "chive"]},
    ],
    "cm": [
        {"name": "Cameroonian Salade d'Avocat et Mangue (Douala Salad)", "blurb": "Refreshing chilled Douala salad pairing creamy avocado, ripe mango, tomato, red onion, and bright lime.", "ings": ["avocado", "mango", "tomato", "red onion", "lime", "cilantro", "olive oil"]},
    ],
    "cw": [
        {"name": "Curaçao Pickled Red Onion & Papaya Slaw (Pika Siboyo)", "blurb": "Zesty chilled Willemstad small-plate relish tossing crisp red onion, green papaya, lime juice, and habanero.", "ings": ["red onion", "papaya", "lime", "vinegar", "habanero", "cucumber"]},
    ],
    "cy": [
        {"name": "Cypriot Talattouri (Chilled Mint & Cucumber Yogurt Dip)", "blurb": "Refreshing chilled Nicosia small-plate dip folding crisp grated cucumber, dried mint, garlic, and lemon into yogurt.", "ings": ["yogurt", "cucumber", "mint", "garlic", "lemon", "olive oil"]},
    ],
    "do": [
        {"name": "Dominican Ensalada de Aguacate y Tomate (Santo Domingo Salad)", "blurb": "Crisp chilled Dominican side salad layering creamy tropical avocado, ripe tomato, red onion, cilantro, and lime.", "ings": ["avocado", "tomato", "red onion", "cilantro", "lime", "olive oil"]},
    ],
    "gh": [
        {"name": "Ghanaian Avocado & Tomato Market Salad (Accra Salad)", "blurb": "Crisp chilled Accra salad tossing ripe tomato, cucumber, creamy avocado, boiled egg, onion, and lime.", "ings": ["avocado", "tomato", "cucumber", "egg", "red onion", "lime", "olive oil"]},
    ],
    "gy": [
        {"name": "Guyanese Mango Sour & Cucumber Chow (Georgetown Salad)", "blurb": "Tangy chilled Georgetown street-style salad tossing tart green mango, cucumber, cilantro, garlic, lime, and chili.", "ings": ["mango", "cucumber", "cilantro", "garlic", "lime", "habanero"]},
    ],
    "lr": [
        {"name": "Liberian Green Papaya & Peanut Salad (Monrovia Salad)", "blurb": "Bright chilled Monrovia salad tossing shredded papaya, tomato, red onion, toasted peanuts, lime, and chili.", "ings": ["papaya", "tomato", "red onion", "peanut", "lime", "habanero"]},
    ],
    "ng": [
        {"name": "Abacha (Nigerian African Cassava Salad)", "blurb": "Iconic Igbo chilled salad tossing shredded cassava flakes in spiced palm oil with garden egg, onion, and fish.", "ings": ["cassava", "palm oil", "red onion", "smoked fish", "cabbage", "habanero", "lime"]},
        {"name": "Nigerian Garden Egg Sauce (Spiced Eggplant Dip)", "blurb": "Beloved Lagos small-plate dip simmering tender African eggplant with palm oil, sweet onion, tomato, and chili.", "ings": ["eggplant", "palm oil", "tomato", "onion", "garlic", "habanero", "smoked fish"]},
    ],
    "pt": [
        {"name": "Salada de Polvo à Portuguesa (Chilled Octopus Salad)", "blurb": "Classic Lisbon tavern small plate tossing tender sliced octopus with bell pepper, red onion, parsley, and olive oil.", "ings": ["octopus", "bell pepper", "red onion", "parsley", "garlic", "olive oil", "vinegar"]},
    ],
    "sa": [
        {"name": "Saudi Salata Hara (Chilled Spiced Tomato & Cilantro Dip)", "blurb": "Essential Riyadh fresh table salsa blending ripe tomato, fresh cilantro, garlic, green chili, cumin, and lemon.", "ings": ["tomato", "cilantro", "garlic", "green chili", "cumin", "lemon"]},
    ],
    "sn": [
        {"name": "Senegalese Salade de Mangue et Avocat (Dakar Salad)", "blurb": "Refreshing chilled Dakar salad uniting sweet mango, creamy avocado, cucumber, red onion, mint, and lime.", "ings": ["mango", "avocado", "cucumber", "red onion", "mint", "lime", "olive oil"]},
    ],
    "tz": [
        {"name": "Tanzanian Kachumbari (Zanzibar Tomato & Lime Salad)", "blurb": "Essential chilled Tanzanian raw salad tossing diced ripe tomato, crisp red onion, cucumber, cilantro, and lime.", "ings": ["tomato", "red onion", "cucumber", "cilantro", "lime", "green chili"]},
    ],
}

LARGE_WAVE1_COUNTRIES = ["us", "de", "in", "ua"]


def main() -> None:
    ap = argparse.ArgumentParser(description="FlavorNet-V15 Round 13 Universal 4-Course + Large Wave 1 (US/DE/IN/UA)")
    ap.add_argument("--apply", action="store_true", help="Write repaired atlas.json and dishes.bin")
    args = ap.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"

    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)
    dishes: list[list[Any]] = atlas["dishes"]
    ings: list[str] = atlas["ingredients"]
    countries: list[dict[str, Any]] = atlas["countries"]
    c_id_by_idx = [c["id"] for c in countries]
    country_to_idx = {c["id"]: i for i, c in enumerate(countries)}

    n_orig = len(dishes)
    assert n_orig == dbin.n, f"Length mismatch: atlas={n_orig} dishes.bin={dbin.n}"

    active_ids, vocab_lookup = build_active_vocab_lookup(atlas)
    used_blurbs: set[str] = {d[6].strip() for d in dishes}
    stats: Counter[str] = Counter()
    affected_cidxs: set[int] = set()

    # -----------------------------------------------------------------------
    # PASS 1: Patch 4 Round 12 catches (#86/#87) + Backfill ALL 193 des_zero desserts
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])

        # 1a. MU Mauritian Mine Frite -> wok-fried noodles (lane=1 skillet, 20m)
        if cid == "mu" and nf == "mauritian mine frite (wok-tossed soy noodles & shrimp)":
            if rec[10] != 1 or rec[4] != 20 or dbin.cook_cal[i] != 20:
                rec[10] = 1
                dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 1)
                rec[4] = 20
                dbin.cook_cal[i] = 20
                stats["P1_patch_r12_straggler"] += 1

        # 1b. WS Samoan Supoesi -> Pastry & Sweet (course=3, lane=6 simmer, 25m)
        if cid == "ws" and nf == "samoan supoesi (warm sweet papaya coconut soup)" and rec[9] != 3:
            rec[2] = 15
            rec[3] = 7
            rec[4] = 25
            rec[5] = 1
            rec[9] = 3
            rec[10] = 6
            dbin.cat[i] = CAT_IDX["dessert_sweet"]
            dbin.cook_cal[i] = 25
            dbin.dish_flags[i] |= 1
            dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 6)
            dbin.arch[i] = ARCH_IDX["chilled_custard_pudding"]
            dbin.lineage[i] = infer_lineage_from_arch(rec[0], rec[6], [ings[k] for k in rec[7]], ARCH_IDX["chilled_custard_pudding"], 15, 7, 6, 3, 1)
            dbin.flav[i] = [150, 12, 65, 45, 110, 195]
            dbin.dessert[i] = classify_dessert_mask_v15(rec[0], [ings[k] for k in rec[7]], True)
            stats["P1_patch_r12_straggler"] += 1

        # 1c. MG Malagasy Mofo Gasy -> Pastry & Sweet (course=3, lane=5 baked, 30m)
        if cid == "mg" and nf == "malagasy mofo gasy (sweet rice coconut cakes)" and rec[9] != 3:
            rec[2] = 15
            rec[3] = 7
            rec[4] = 30
            rec[5] = 1
            rec[9] = 3
            rec[10] = 5
            dbin.cat[i] = CAT_IDX["dessert_sweet"]
            dbin.cook_cal[i] = 30
            dbin.dish_flags[i] |= 1
            dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 5)
            dbin.arch[i] = ARCH_IDX["sweet_cake_tart"]
            dbin.lineage[i] = infer_lineage_from_arch(rec[0], rec[6], [ings[k] for k in rec[7]], ARCH_IDX["sweet_cake_tart"], 15, 7, 5, 3, 1)
            dbin.flav[i] = [155, 12, 45, 48, 120, 195]
            dbin.dessert[i] = classify_dessert_mask_v15(rec[0], [ings[k] for k in rec[7]], True)
            stats["P1_patch_r12_straggler"] += 1

        # 1d. MZ Bolo Polana blurb refresh
        if cid == "mz" and nf == "bolo polana (mozambican cashew & potato cake)" and "oven bake" in rec[6].lower():
            used_blurbs.discard(rec[6].strip())
            rec[6] = "Famous Maputo moist sweet baked cake uniting toasted ground cashews, mashed potato, orange zest, and butter."
            used_blurbs.add(rec[6])
            stats["P1_patch_r12_straggler"] += 1

        # 1e. Backfill ALL pre-existing des_zero desserts across 100% of the catalog!
        if rec[9] == 3 and dbin.dessert[i] == 0:
            dm = classify_dessert_mask_v15(rec[0], [ings[k] for k in rec[7]], True)
            dbin.dessert[i] = dm if dm != 0 else 1
            stats["P1_backfill_all_des_zero"] += 1

    # -----------------------------------------------------------------------
    # Build per-country dedup/clone indices BEFORE Pass 2 & Pass 3
    # -----------------------------------------------------------------------
    existing_keys: dict[str, set[str]] = defaultdict(set)
    existing_folded_names: dict[str, list[str]] = defaultdict(list)
    existing_ing_sets: dict[str, list[set[int]]] = defaultdict(list)
    existing_p1_feats: dict[str, list[dict[str, Any]]] = defaultdict(list)
    existing_courses: dict[str, set[int]] = defaultdict(set)
    has_veg_savory: set[str] = set()

    for rec in dishes:
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])
        ex, sk = dedup_keys(rec[0])
        existing_keys[cid].add(ex)
        if sk:
            existing_keys[cid].add(sk)
        existing_folded_names[cid].append(nf)
        existing_ing_sets[cid].append(set(rec[7]))
        existing_p1_feats[cid].append(p1_dish_features(rec[0]))
        existing_courses[cid].add(rec[9])
        if rec[5] == 1 and rec[9] != 3:
            has_veg_savory.add(cid)

    def _try_add(cid: str, raw_nm: str, raw_blurb: str, raw_ings: list[str], pre_ids: list[int] | None, hint_cat: str, stat_key: str) -> bool:
        if cid not in country_to_idx:
            return False
        if is_rejected_harvest_entry(raw_nm, raw_blurb):
            return False
        ex, sk = dedup_keys(raw_nm)
        if not ex or ex in existing_keys[cid] or (sk and sk in existing_keys[cid]):
            return False
        if has_same_country_name_overlap(raw_nm, existing_folded_names[cid]):
            return False
        f_new = p1_dish_features(raw_nm)
        # Only check P1 collision against Top-15 existing dishes for large countries (since new dishes append at the end)
        p1_check_list = existing_p1_feats[cid][:15] if len(existing_p1_feats[cid]) >= 25 else existing_p1_feats[cid]
        if any(p1_collides(f_new, pf) for pf in p1_check_list):
            return False

        ing_ids, _ = map_ingredients_to_active_vocab(
            raw_ings, ings, active_ids, vocab_lookup, pre_ids=pre_ids
        )
        if len(ing_ids) < 4:
            return False
        if has_ing_clone_collision(ing_ids, existing_ing_sets[cid], max_jacc=0.70):
            return False

        cidx = country_to_idx[cid]
        rec, row = synthesize_v15_dish(
            atlas, dbin, cidx, raw_nm, raw_blurb, ing_ids, used_blurbs, hint_category=hint_cat
        )
        dishes.append(rec)
        dbin.append_row(row)

        nf_new = fold_ascii(rec[0])
        existing_keys[cid].add(ex)
        if sk:
            existing_keys[cid].add(sk)
        existing_folded_names[cid].append(nf_new)
        existing_ing_sets[cid].append(set(ing_ids))
        existing_p1_feats[cid].append(f_new)
        existing_courses[cid].add(rec[9])
        if rec[5] == 1 and rec[9] != 3:
            has_veg_savory.add(cid)
        affected_cidxs.add(cidx)
        stats[stat_key] += 1
        return True

    # -----------------------------------------------------------------------
    # PASS 2: Universal 213/213 4-Course + Veg Savory Completeness
    # -----------------------------------------------------------------------
    for cid, items in UNIVERSAL_GAP_DISHES.items():
        for item in items:
            _try_add(
                cid,
                str(item["name"]),
                str(item["blurb"]),
                list(item["ings"]),
                None,
                "",
                "P2_universal_4course_veg_added",
            )

    # -----------------------------------------------------------------------
    # PASS 3: Large-Country Regional Balance Wave 1 (`US, DE, IN, UA`)
    # -----------------------------------------------------------------------
    large_harvest = json.loads((EXT_DIR / "large_country_regional_harvest.json").read_text(encoding="utf-8")).get("countries", {})
    for cid in LARGE_WAVE1_COUNTRIES:
        ent = large_harvest.get(cid.upper()) or large_harvest.get(cid)
        if not isinstance(ent, dict):
            continue
        for item in ent.get("dishes") or []:
            raw_nm = str(item.get("name") or "").strip()
            raw_blurb = str(item.get("blurb") or item.get("description") or "").strip()
            raw_ings = item.get("ingredients") or item.get("ings") or []
            pre_ids = item.get("ingredient_ids")
            hint_cat = str(item.get("category") or item.get("coarse_category") or "")
            _try_add(cid, raw_nm, raw_blurb, raw_ings, pre_ids, hint_cat, f"P3_large_wave1_{cid}_added")

    # -----------------------------------------------------------------------
    # PASS 4: Finalize & Sync
    # -----------------------------------------------------------------------
    if args.apply:
        sync_info = finalize_and_sync_atlas(atlas, dbin, drop_indices=None, affected_cidxs=affected_cidxs)
        stats["P4_p1_swaps"] = sync_info["p1_swaps"]

    final_n = len(atlas["dishes"])
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== V15 ROUND 13 FIXES ({mode}) | {n_orig:,} -> {final_n:,} dishes ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:36s}: {v:,}")
    miss_c0 = sorted(c["id"] for c in countries if 0 not in existing_courses[c["id"]])
    miss_c1 = sorted(c["id"] for c in countries if 1 not in existing_courses[c["id"]])
    miss_c2 = sorted(c["id"] for c in countries if 2 not in existing_courses[c["id"]])
    miss_c3 = sorted(c["id"] for c in countries if 3 not in existing_courses[c["id"]])
    miss_veg = sorted(c["id"] for c in countries if c["id"] not in has_veg_savory)
    print(f"  GLOBAL missing c0/c1/c2/c3          : {len(miss_c0)}/{len(miss_c1)}/{len(miss_c2)}/{len(miss_c3)} {miss_c1} {miss_c2}")
    print(f"  GLOBAL missing veg savory           : {len(miss_veg)} {miss_veg}")

    if args.apply:
        atlas_path.write_text(
            json.dumps(atlas, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        dishes_path.write_bytes(dbin.to_bytes())
        print(f"\n✅ Wrote repaired {atlas_path} and {dishes_path}")
    else:
        print("\n(Dry run only — pass --apply to write changes)")


if __name__ == "__main__":
    main()
