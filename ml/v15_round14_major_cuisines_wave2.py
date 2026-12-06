#!/usr/bin/env python3
"""
FlavorNet-V15 Round 14 Pipeline — Large-Country Regional Wave 2 (CN/BR/MX) + 11 Major Cuisines:
  1. Patches ALL R13 catches (#90/#91):
     - `us | Huckleberry cobbler` -> Pastry & Sweet, lane=baked, 42m, course=3
     - `ua | Lviv Syrnyk` -> lane=baked, 48m + baked Lviv cheesecake blurb
     - `us | Navajo frybread` -> Crisp & Fried, lane=crisp, 20m, veg=1
     - `de | Matjes Hausfrauenart` & `in | Manipuri Singju` -> Salad & Fresh, course=2, lane=fresh, 15m
     - `de | Krabbenbrötchen` -> lane=fresh, 12m
     - `in | Kumura Hanh` & `ua | Kruchenyky` -> Slow Braise & Roast, lane=simmer, 50m
     - `de | Finkenwerder Scholle` & `ua | Kartopliani Zrazy` -> Crisp & Fried, lane=crisp, 25m
  2. Large-Country Regional Wave 2 (`large_country_regional_harvest.json`): `CN, BR, MX`
  3. 11 Major Cuisines Regional Harvest (`major_cuisines_regional_harvest.json`):
     `IT, FR, ES, GB, JP, KR, PL, CA, AR, PE, CO`

Usage:
  python3 ml/v15_round14_major_cuisines_wave2.py          # Dry run
  python3 ml/v15_round14_major_cuisines_wave2.py --apply  # Apply changes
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
    finalize_and_sync_atlas,
    has_ing_clone_collision,
    has_same_country_name_overlap,
    has_wikidata_protein_bloat,
    is_rejected_harvest_entry,
    map_ingredients_to_active_vocab,
    synthesize_v15_dish,
)
from v15_round1_p0_fixes import ARCH_IDX, infer_lineage_from_arch

LARGE_WAVE2_COUNTRIES = ["cn", "br", "mx"]
MAJOR_11_COUNTRIES = ["it", "fr", "es", "gb", "jp", "kr", "pl", "ca", "ar", "pe", "co"]


def main() -> None:
    ap = argparse.ArgumentParser(description="FlavorNet-V15 Round 14 Large Wave 2 & 11 Major Cuisines")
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

    def _replace_inplace(i: int, name: str, blurb: str, ing_list: list[str]) -> None:
        ing_ids, _ = map_ingredients_to_active_vocab(ing_list, ings, active_ids, vocab_lookup)
        used_blurbs.discard(dishes[i][6].strip())
        new_rec, new_row = synthesize_v15_dish(atlas, dbin, dishes[i][1], name, blurb, ing_ids, used_blurbs)
        dishes[i] = new_rec
        dbin.zs_rows[i] = new_row["zs_row"]
        dbin.zs_scales[i] = new_row["zs_scale"]
        dbin.zc_rows[i] = new_row["zc_row"]
        dbin.zc_scales[i] = new_row["zc_scale"]
        for field in (
            "flav", "arch", "reg_spec", "ctx", "lineage",
            "craft_probs", "cook_cal", "cat", "subfmt",
            "dish_flags", "quality", "meat_title", "meat_all",
            "hero_t_lo", "hero_t_hi", "hero_a_lo", "hero_a_hi",
            "prot_title", "prot_all", "carrier", "dessert", "spice_mask",
            "veg_title", "veg_all",
        ):
            getattr(dbin, field)[i] = new_row[field]
        affected_cidxs.add(dishes[i][1])

    # -----------------------------------------------------------------------
    # PASS 1: Patch ALL R13 Catches (#90/#91)
    # -----------------------------------------------------------------------
    r13_patches: dict[tuple[str, str], dict[str, Any]] = {
        ("ua", "lviv syrnyk"): {
            "lane": 5, "mins": 48, "arch": ARCH_IDX["sweet_cake_tart"],
            "blurb": "Classic Lviv baked sweet quark cheesecake studded with raisins, lemon zest, and dark chocolate glaze.",
        },
        ("de", "matjes hausfrauenart"): {
            "fmt": 11, "cat": CAT_IDX["raw_cured_seafood"], "course": 2, "lane": 0, "mins": 15,
            "arch": ARCH_IDX["raw_cured_ceviche"],
            "blurb": "North German chilled soused herring bathed in creamy sour-cream, apple, cucumber, onion, and dill sauce.",
        },
        ("in", "manipuri singju"): {
            "fmt": 11, "cat": CAT_IDX["fresh_salad"], "course": 2, "lane": 0, "mins": 15,
            "arch": ARCH_IDX["fresh_salad_slaw"],
        },
        ("de", "krabbenbrotchen"): {
            "lane": 0, "mins": 12,
        },
        ("in", "kumura hanh"): {
            "fmt": 10, "cat": CAT_IDX["curry_stew_braise"], "course": 0, "lane": 6, "mins": 50,
            "arch": ARCH_IDX["rich_curry_stew"],
        },
        ("ua", "kruchenyky"): {
            "fmt": 10, "cat": CAT_IDX["curry_stew_braise"], "course": 0, "lane": 6, "mins": 50,
            "arch": ARCH_IDX["rich_curry_stew"],
        },
        ("de", "finkenwerder scholle"): {
            "fmt": 8, "cat": CAT_IDX["crisp_fried"], "course": 0, "lane": 3, "mins": 25,
            "arch": ARCH_IDX["fried_crispy_cutlet"],
            "blurb": "Hamburg-style crisp pan-fried North Sea plaice topped with sizzling smoked bacon, shrimp, onion, and parsley.",
        },
    }

    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])

        # 1a. Huckleberry cobbler -> Sweet baked cobbler (course=3)
        if cid == "us" and nf == "huckleberry cobbler" and rec[9] != 3:
            _replace_inplace(
                i,
                "Huckleberry Cobbler",
                "Warm Pacific Northwest baked wild huckleberry cobbler bubbling beneath golden cinnamon-sugar biscuit crust.",
                ["blueberry", "sugar", "flour", "butter", "milk", "cinnamon", "lemon"],
            )
            stats["P1_patch_r13_catch"] += 1
            continue

        # 1b. Navajo frybread -> Crisp & Fried veg=1
        if cid == "us" and nf == "navajo frybread" and (rec[10] != 3 or rec[5] != 1):
            _replace_inplace(
                i,
                "Navajo Frybread",
                "Golden Southwest Indigenous deep-fried flat dough crisp outside and pillowy inside, served warm.",
                ["flour", "baking powder", "milk", "vegetable oil", "honey"],
            )
            dishes[i][2] = 8
            dishes[i][4] = 20
            dishes[i][10] = 3
            dbin.cat[i] = CAT_IDX["crisp_fried"]
            dbin.cook_cal[i] = 20
            dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 3)
            stats["P1_patch_r13_catch"] += 1
            continue

        # 1c. Kartopliani Zrazy -> Crisp & Fried potato patties (remove multi-meat bloat)
        if cid == "ua" and nf == "kartopliani zrazy" and rec[2] == 13:
            _replace_inplace(
                i,
                "Kartopliani Zrazy",
                "Crisp golden Ukrainian pan-fried mashed potato patties stuffed with sautéed wild mushrooms, onion, and dill.",
                ["potato", "mushroom", "onion", "egg", "flour", "butter", "sour cream", "dill"],
            )
            dishes[i][2] = 8
            dishes[i][4] = 25
            dishes[i][10] = 3
            dbin.cat[i] = CAT_IDX["crisp_fried"]
            dbin.cook_cal[i] = 25
            dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 3)
            stats["P1_patch_r13_catch"] += 1
            continue

        spec = r13_patches.get((cid, nf))
        if spec:
            changed = False
            if "fmt" in spec and rec[2] != spec["fmt"]:
                rec[2] = spec["fmt"]; changed = True
            if "cat" in spec and dbin.cat[i] != spec["cat"]:
                dbin.cat[i] = spec["cat"]; changed = True
            if "course" in spec and rec[9] != spec["course"]:
                rec[9] = spec["course"]; changed = True
            if "lane" in spec and rec[10] != spec["lane"]:
                rec[10] = spec["lane"]
                dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], spec["lane"])
                changed = True
            if "mins" in spec and (rec[4] != spec["mins"] or dbin.cook_cal[i] != spec["mins"]):
                rec[4] = spec["mins"]; dbin.cook_cal[i] = spec["mins"]; changed = True
            if "arch" in spec and dbin.arch[i] != spec["arch"]:
                dbin.arch[i] = spec["arch"]
                dbin.lineage[i] = infer_lineage_from_arch(
                    rec[0], rec[6], [ings[k] for k in rec[7]], spec["arch"], rec[2], rec[3], rec[10], rec[9], rec[5]
                )
                changed = True
            if "blurb" in spec and rec[6] != spec["blurb"]:
                used_blurbs.discard(rec[6].strip())
                rec[6] = spec["blurb"]
                used_blurbs.add(rec[6])
                changed = True
            if changed:
                stats["P1_patch_r13_catch"] += 1

    # -----------------------------------------------------------------------
    # Build per-country dedup/clone indices BEFORE Pass 2 & Pass 3
    # -----------------------------------------------------------------------
    existing_keys: dict[str, set[str]] = defaultdict(set)
    existing_folded_names: dict[str, list[str]] = defaultdict(list)
    existing_ing_sets: dict[str, list[set[int]]] = defaultdict(list)
    existing_p1_feats: dict[str, list[dict[str, Any]]] = defaultdict(list)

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

    def _ingest_harvest_country(cid: str, items: list[dict[str, Any]], stat_key: str) -> None:
        if cid not in country_to_idx:
            return
        cidx = country_to_idx[cid]
        for item in items:
            raw_nm = str(item.get("name") or "").strip()
            raw_blurb = str(item.get("blurb") or item.get("description") or "").strip()
            if is_rejected_harvest_entry(raw_nm, raw_blurb):
                continue
            ex, sk = dedup_keys(raw_nm)
            if not ex or ex in existing_keys[cid] or (sk and sk in existing_keys[cid]):
                continue
            if has_same_country_name_overlap(raw_nm, existing_folded_names[cid]):
                continue
            f_new = p1_dish_features(raw_nm)
            # Check P1 collision against Top-15 existing dishes (new dishes append at end)
            p1_check = existing_p1_feats[cid][:15] if len(existing_p1_feats[cid]) >= 25 else existing_p1_feats[cid]
            if any(p1_collides(f_new, pf) for pf in p1_check):
                continue

            raw_ings = item.get("ingredients") or item.get("ings") or []
            pre_ids = item.get("ingredient_ids")
            ing_ids, mapped_names = map_ingredients_to_active_vocab(
                raw_ings, ings, active_ids, vocab_lookup, pre_ids=pre_ids, strip_hypernyms=True
            )
            if len(ing_ids) < 4:
                continue
            if has_wikidata_protein_bloat(mapped_names):
                continue
            if has_ing_clone_collision(ing_ids, existing_ing_sets[cid], max_jacc=0.70):
                continue

            hint_cat = str(item.get("category") or item.get("coarse_category") or "")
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
            affected_cidxs.add(cidx)
            stats[stat_key] += 1
            stats["P2_3_total_regional_added"] += 1

    # -----------------------------------------------------------------------
    # PASS 2: Large-Country Regional Wave 2 (`CN, BR, MX`)
    # -----------------------------------------------------------------------
    large_harvest = json.loads((EXT_DIR / "large_country_regional_harvest.json").read_text(encoding="utf-8")).get("countries", {})
    for cid in LARGE_WAVE2_COUNTRIES:
        ent = large_harvest.get(cid.upper()) or large_harvest.get(cid)
        if isinstance(ent, dict):
            _ingest_harvest_country(cid, ent.get("dishes") or [], f"P2_large_wave2_{cid}")

    # -----------------------------------------------------------------------
    # PASS 3: 11 Major Cuisines Regional Harvest (`IT, FR, ES, GB, JP, KR, PL, CA, AR, PE, CO`)
    # -----------------------------------------------------------------------
    major_harvest = json.loads((EXT_DIR / "major_cuisines_regional_harvest.json").read_text(encoding="utf-8")).get("countries", {})
    for cid in MAJOR_11_COUNTRIES:
        ent = major_harvest.get(cid.upper()) or major_harvest.get(cid)
        if isinstance(ent, dict):
            _ingest_harvest_country(cid, ent.get("dishes") or [], f"P3_major11_{cid}")

    # -----------------------------------------------------------------------
    # PASS 4: Finalize & Sync
    # -----------------------------------------------------------------------
    if args.apply:
        sync_info = finalize_and_sync_atlas(atlas, dbin, drop_indices=None, affected_cidxs=affected_cidxs)
        stats["P4_p1_swaps"] = sync_info["p1_swaps"]

    final_n = len(atlas["dishes"])
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== V15 ROUND 14 FIXES ({mode}) | {n_orig:,} -> {final_n:,} dishes ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:36s}: {v:,}")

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
