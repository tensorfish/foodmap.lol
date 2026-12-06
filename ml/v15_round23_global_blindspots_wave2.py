#!/usr/bin/env python3
"""
FlavorNet-V15 Round 23 Pipeline — Final 24-Country Culinary Blindspots Wave 2 (30 Authentic Classics):
  1. 10 `dry_noodle_pasta` classics (both veg & savory!) in the 5 missing Globe countries (`PL, PE, BR, ET, NG`):
     - `PL`: `Łazanki z Kapustą i Grzybami` (veg), `Kopytka` (veg)
     - `PE`: `Tallarines Verdes` (veg), `Tallarín Saltado de Carne` (beef)
     - `BR`: `Macarrão ao Alho e Óleo` (veg), `Macarrão à Bolonhesa Brasileira` (beef)
     - `ET`: `Ethiopian Pasta be Atikilt` (veg), `Ethiopian Pasta be Siga` (beef)
     - `NG`: `Nigerian Stir-Fried Jollof Spaghetti` (chicken/savory), `Nigerian Vegetable Jollof Pasta` (veg)
  2. 13 Iconic Crispy Fried Chicken (`chicken + crisp_fried`) classics across `VN, ES, DE, GR, TR, PL, GB, MX, PE, MA, LB, ET, NG`:
     - `VN: Gà Chiên Nước Mắm`, `ES: Pollo Frito Andaluz`, `DE: Backhendl`, `GR: Kotopoulo Tiganito`,
       `TR: Çıtır Tavuk`, `PL: Kotlet z Kurczaka`, `GB: Crispy British Chicken Goujons`,
       `MX: Pollo Frito Estilo Sinaloa`, `PE: Pollo Broaster Peruano`, `MA: Moroccan Spiced Crispy Chicken`,
       `LB: Lebanese Garlic Crispy Chicken`, `ET: Ethiopian Berbere Crispy Chicken`,
       `NG: Nigerian Crispy Spiced Chicken`.
  3. 7 Remaining Structural Classics (`dumpling_filled`, `flatbread_pizza_pancake`, `soup_broth`):
     - `ID: Siomay Bandung` (`dumpling_filled`), `NG: Nigerian Meat Pie` (`dumpling_filled`),
       `TH: Roti Mataba` (`flatbread_pizza_pancake`), `ID: Martabak Telur` (`flatbread_pizza_pancake`),
       `PE: Cachangas Saladas` (veg `flatbread_pizza_pancake`),
       `NG: Masa (Northern Nigerian Rice Cakes)` (veg `flatbread_pizza_pancake`),
       `ET: Ethiopian Spiced Lamb Broth (Kikil)` (`soup_broth`, `course=1`).

Usage:
  python3 ml/v15_round23_global_blindspots_wave2.py          # Dry run
  python3 ml/v15_round23_global_blindspots_wave2.py --apply  # Apply changes
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
MODEL_DIR = ROOT / "app" / "public" / "model"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clean_dataset_v14 import CAT_IDX, DishesBin, fold_ascii, rebuild_craft_probs
from v15_ingest_helper import (
    finalize_and_sync_atlas,
    has_ing_clone_collision,
    synthesize_v15_dish,
)
from v15_round1_p0_fixes import ARCH_IDX, infer_lineage_from_arch

NEW_CLASSICS_W2: list[dict[str, Any]] = [
    # --- 10 dry_noodle_pasta classics in PL, PE, BR, ET, NG (fmt=2, cat=1, course=1) ---
    {
        "iso": "pl", "name": "Łazanki z Kapustą i Grzybami",
        "blurb": "Polish square egg pasta tossed with braised sauerkraut, earthy woodland mushrooms, onion, and caraway.",
        "ings": ["pasta", "sauerkraut", "mushroom", "onion", "butter", "caraway seed", "black pepper", "bay leaf"],
        "fmt": 2, "cat": CAT_IDX["dry_noodle_pasta"], "lane": 1, "course": 1, "veg": 1, "base": 6, "mins": 35,
        "arch": ARCH_IDX["dry_pasta"], "meat_bit": 0, "prot_bit": 0,
    },
    {
        "iso": "pl", "name": "Kopytka",
        "blurb": "Polish pillowy diamond-cut potato dumplings simmered tender and finished in browned butter with herbs.",
        "ings": ["potato", "flour", "egg", "butter", "onion", "breadcrumbs", "parsley", "black pepper"],
        "fmt": 2, "cat": CAT_IDX["dry_noodle_pasta"], "lane": 4, "course": 1, "veg": 1, "base": 6, "mins": 30,
        "arch": ARCH_IDX["dry_pasta"], "meat_bit": 0, "prot_bit": 1 << 7,
    },
    {
        "iso": "pe", "name": "Tallarines Verdes",
        "blurb": "Peruvian spaghetti coated in a vibrant creamy basil, spinach, queso fresco, walnut, and garlic sauce.",
        "ings": ["pasta", "basil", "spinach", "milk", "walnut", "parmesan", "garlic", "olive oil"],
        "fmt": 2, "cat": CAT_IDX["dry_noodle_pasta"], "lane": 1, "course": 1, "veg": 1, "base": 6, "mins": 25,
        "arch": ARCH_IDX["dry_pasta"], "meat_bit": 0, "prot_bit": 1 << 10,
    },
    {
        "iso": "pe", "name": "Tallarín Saltado de Carne",
        "blurb": "Peruvian-Chinese chifa wok-seared beef and noodles tossed with red onions, tomatoes, soy sauce, and vinegar.",
        "ings": ["beef", "pasta", "red onion", "tomato", "soy sauce", "aji amarillo", "garlic", "cilantro"],
        "fmt": 2, "cat": CAT_IDX["dry_noodle_pasta"], "lane": 1, "course": 1, "veg": 0, "base": 1, "mins": 25,
        "arch": ARCH_IDX["stir_fry_noodle"], "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    {
        "iso": "br", "name": "Macarrão ao Alho e Óleo",
        "blurb": "Brazilian everyday spaghetti tossed in fragrant golden fried garlic, olive oil, parsley, and chili flakes.",
        "ings": ["pasta", "garlic", "olive oil", "parsley", "butter", "red pepper flakes", "parmesan", "black pepper"],
        "fmt": 2, "cat": CAT_IDX["dry_noodle_pasta"], "lane": 1, "course": 1, "veg": 1, "base": 6, "mins": 20,
        "arch": ARCH_IDX["dry_pasta"], "meat_bit": 0, "prot_bit": 1 << 10,
    },
    {
        "iso": "br", "name": "Macarrão à Bolonhesa Brasileira",
        "blurb": "Brazilian comforting spaghetti topped with garlic-and-onion simmered ground beef tomato sauce and basil.",
        "ings": ["beef", "pasta", "tomato", "tomato paste", "onion", "garlic", "basil", "olive oil"],
        "fmt": 2, "cat": CAT_IDX["dry_noodle_pasta"], "lane": 6, "course": 1, "veg": 0, "base": 1, "mins": 40,
        "arch": ARCH_IDX["dry_pasta"], "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    {
        "iso": "et", "name": "Ethiopian Pasta be Atikilt",
        "blurb": "Ethiopian spiced vegetarian spaghetti tossed with berbere tomato sauce, carrots, cabbage, and garlic.",
        "ings": ["pasta", "tomato", "berbere", "carrot", "cabbage", "onion", "garlic", "olive oil"],
        "fmt": 2, "cat": CAT_IDX["dry_noodle_pasta"], "lane": 1, "course": 1, "veg": 1, "base": 6, "mins": 25,
        "arch": ARCH_IDX["dry_pasta"], "meat_bit": 0, "prot_bit": 0,
    },
    {
        "iso": "et", "name": "Ethiopian Pasta be Siga",
        "blurb": "Ethiopian fusion spaghetti tossed in a rich spiced beef ragu scented with berbere, garlic, and herbs.",
        "ings": ["beef", "pasta", "tomato", "berbere", "onion", "garlic", "ginger", "olive oil"],
        "fmt": 2, "cat": CAT_IDX["dry_noodle_pasta"], "lane": 6, "course": 1, "veg": 0, "base": 1, "mins": 35,
        "arch": ARCH_IDX["dry_pasta"], "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    {
        "iso": "ng", "name": "Nigerian Stir-Fried Jollof Spaghetti",
        "blurb": "Nigerian smoky tomato-pepper jollof spaghetti stir-fried with spiced chicken, bell peppers, and thyme.",
        "ings": ["chicken", "pasta", "tomato paste", "bell pepper", "carrot", "green bean", "garlic", "bay leaf", "vegetable oil"],
        "fmt": 2, "cat": CAT_IDX["dry_noodle_pasta"], "lane": 1, "course": 1, "veg": 0, "base": 0, "mins": 30,
        "arch": ARCH_IDX["stir_fry_noodle"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    {
        "iso": "ng", "name": "Nigerian Vegetable Jollof Pasta",
        "blurb": "Nigerian vegetarian pasta cooked in spiced tomato-habanero sauce with carrots, peas, and green beans.",
        "ings": ["pasta", "tomato", "bell pepper", "carrot", "peas", "green bean", "habanero", "thyme"],
        "fmt": 2, "cat": CAT_IDX["dry_noodle_pasta"], "lane": 1, "course": 1, "veg": 1, "base": 6, "mins": 25,
        "arch": ARCH_IDX["dry_pasta"], "meat_bit": 0, "prot_bit": 0,
    },

    # --- 13 Iconic Crispy Fried Chicken classics (fmt=8, cat=8, lane=3, course=0, base=0 Poultry) ---
    {
        "iso": "vn", "name": "Gà Chiên Nước Mắm",
        "blurb": "Vietnamese crispy golden fried chicken wings glazed in savory caramelized fish sauce, garlic, and chili.",
        "ings": ["chicken wing", "fish sauce", "garlic", "sugar", "red chili", "cornstarch", "lime", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 0, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    {
        "iso": "es", "name": "Pollo Frito Andaluz",
        "blurb": "Andalusian crispy fried chicken pieces marinated in garlic, smoked paprika, sherry, oregano, and lemon.",
        "ings": ["chicken", "garlic", "smoked paprika", "oregano", "lemon", "flour", "olive oil", "white wine"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 0, "mins": 30,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    {
        "iso": "de", "name": "Backhendl",
        "blurb": "Southern German golden breaded crispy fried chicken marinated with lemon juice, paprika, and fresh parsley.",
        "ings": ["chicken", "flour", "egg", "breadcrumbs", "lemon", "paprika", "parsley", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 0, "mins": 30,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    {
        "iso": "gr", "name": "Kotopoulo Tiganito",
        "blurb": "Greek taverna-style crispy golden pan-fried chicken seasoned with dried oregano, garlic, and bright lemon.",
        "ings": ["chicken", "oregano", "lemon", "garlic", "flour", "olive oil", "white wine", "black pepper"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 0, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    {
        "iso": "tr", "name": "Çıtır Tavuk",
        "blurb": "Turkish crunchy buttermilk-and-yogurt marinated chicken strips crusted with paprika, cumin, and breadcrumbs.",
        "ings": ["chicken", "yogurt", "paprika", "cumin", "garlic", "breadcrumbs", "flour", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 0, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    {
        "iso": "pl", "name": "Kotlet z Kurczaka",
        "blurb": "Polish crisp golden breaded chicken cutlets pan-fried tender and finished with black pepper and lemon.",
        "ings": ["chicken", "egg", "breadcrumbs", "flour", "butter", "black pepper", "lemon", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 0, "mins": 20,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    {
        "iso": "gb", "name": "Crispy British Chicken Goujons",
        "blurb": "British pub-style golden breaded chicken tender strips seasoned with mustard, thyme, and lemon wedges.",
        "ings": ["chicken", "breadcrumbs", "flour", "egg", "mustard", "thyme", "lemon", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 0, "mins": 20,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    {
        "iso": "mx", "name": "Pollo Frito Estilo Sinaloa",
        "blurb": "Mexican Sinaloa crispy golden fried chicken marinated in tangy lime, garlic, oregano, and chili spice.",
        "ings": ["chicken", "lime", "garlic", "oregano", "chili powder", "cumin", "flour", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 0, "mins": 30,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    {
        "iso": "pe", "name": "Pollo Broaster Peruano",
        "blurb": "Peruvian street-classic ultra-crisp fried chicken seasoned with garlic, cumin, aji panca, and cornstarch.",
        "ings": ["chicken", "garlic", "cumin", "soy sauce", "cornstarch", "flour", "egg", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 0, "mins": 30,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    {
        "iso": "ma", "name": "Moroccan Spiced Crispy Chicken",
        "blurb": "Moroccan crunchy fried chicken pieces marinated in buttermilk, cumin, paprika, turmeric, ginger, and lemon.",
        "ings": ["chicken", "cumin", "paprika", "turmeric", "ginger", "garlic", "flour", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 0, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    {
        "iso": "lb", "name": "Lebanese Garlic Crispy Chicken",
        "blurb": "Lebanese broasted crispy golden fried chicken scented with warm spices, lemon, and whipped garlic.",
        "ings": ["chicken", "garlic", "lemon", "allspice", "cinnamon", "yogurt", "flour", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 0, "mins": 30,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    {
        "iso": "et", "name": "Ethiopian Berbere Crispy Chicken",
        "blurb": "Ethiopian fiery golden fried chicken marinated in aromatic berbere spice, ginger, garlic, and bright lime.",
        "ings": ["chicken", "berbere", "ginger", "garlic", "lime", "flour", "cornstarch", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 0, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    {
        "iso": "ng", "name": "Nigerian Crispy Spiced Chicken",
        "blurb": "Nigerian golden crispy fried chicken pieces crusted with spiced flour, paprika, cayenne, and black pepper.",
        "ings": ["chicken", "flour", "cornstarch", "buttermilk", "paprika", "cayenne pepper", "black pepper", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 0, "mins": 30,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },

    # --- 7 Remaining Structural Classics (dumpling_filled, flatbread_pizza_pancake, soup_broth) ---
    {
        "iso": "id", "name": "Siomay Bandung",
        "blurb": "Indonesian steamed savory fish dumplings served with rich spicy peanut sauce, lime, and sweet soy.",
        "ings": ["white fish", "tapioca", "garlic", "scallion", "peanut", "lime", "dark soy sauce", "chili"],
        "fmt": 6, "cat": CAT_IDX["dumpling_filled"], "lane": 4, "course": 0, "veg": 0, "base": 3, "mins": 35,
        "arch": ARCH_IDX["dumpling"], "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    {
        "iso": "ng", "name": "Nigerian Meat Pie",
        "blurb": "Nigerian flaky golden baked hand pies stuffed with spiced minced beef, diced potatoes, carrots, and thyme.",
        "ings": ["beef", "potato", "carrot", "onion", "egg", "nutmeg", "baking powder", "flour", "butter"],
        "fmt": 6, "cat": CAT_IDX["dumpling_filled"], "lane": 5, "course": 0, "veg": 0, "base": 1, "mins": 45,
        "arch": ARCH_IDX["stuffed_pastry_pie"], "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    {
        "iso": "th", "name": "Roti Mataba",
        "blurb": "Southern Thai crisp griddled flaky flatbread folded around curry-spiced chicken, onions, and beaten egg.",
        "ings": ["chicken", "flour", "egg", "curry powder", "onion", "butter", "cucumber", "vinegar"],
        "fmt": 5, "cat": CAT_IDX["flatbread_pizza_pancake"], "lane": 1, "course": 0, "veg": 0, "base": 0, "mins": 30,
        "arch": ARCH_IDX["flatbread_pizza"], "meat_bit": 1 << 0, "prot_bit": (1 << 0) | (1 << 7),
    },
    {
        "iso": "id", "name": "Martabak Telur",
        "blurb": "Indonesian crisp pan-fried flatbread stuffed with spiced minced beef, eggs, scallions, and shallots.",
        "ings": ["beef", "egg", "scallion", "shallot", "garlic", "curry powder", "flour", "vegetable oil"],
        "fmt": 5, "cat": CAT_IDX["flatbread_pizza_pancake"], "lane": 1, "course": 0, "veg": 0, "base": 1, "mins": 30,
        "arch": ARCH_IDX["flatbread_pizza"], "meat_bit": 1 << 4, "prot_bit": (1 << 2) | (1 << 7),
    },
    {
        "iso": "pe", "name": "Cachangas Saladas",
        "blurb": "Peruvian Andean crisp blistered fried savory flatbreads made from wheat dough, butter, and warm anise.",
        "ings": ["flour", "butter", "egg", "milk", "anise", "cheese", "baking powder", "vegetable oil"],
        "fmt": 5, "cat": CAT_IDX["flatbread_pizza_pancake"], "lane": 3, "course": 0, "veg": 1, "base": 6, "mins": 25,
        "arch": ARCH_IDX["flatbread_pizza"], "meat_bit": 0, "prot_bit": (1 << 7) | (1 << 10),
    },
    {
        "iso": "ng", "name": "Masa (Northern Nigerian Rice Cakes)",
        "blurb": "Northern Nigerian soft fermented rice cakes griddled crisp outside and served with spiced yaji pepper.",
        "ings": ["rice", "yeast", "yogurt", "sugar", "onion", "ginger", "cayenne pepper", "vegetable oil"],
        "fmt": 5, "cat": CAT_IDX["flatbread_pizza_pancake"], "lane": 1, "course": 0, "veg": 1, "base": 6, "mins": 30,
        "arch": ARCH_IDX["flatbread_pizza"], "meat_bit": 0, "prot_bit": 0,
    },
    {
        "iso": "et", "name": "Ethiopian Spiced Lamb Broth (Kikil)",
        "blurb": "Ethiopian golden lamb broth gently simmered with turmeric, ginger, garlic, rosemary, and green chili.",
        "ings": ["lamb", "turmeric", "ginger", "garlic", "onion", "rosemary", "green chili", "butter"],
        "fmt": 1, "cat": CAT_IDX["soup_broth"], "lane": 4, "course": 1, "veg": 0, "base": 1, "mins": 60,
        "arch": ARCH_IDX["clear_soup_broth"], "meat_bit": 1 << 6, "prot_bit": 1 << 3,
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="FlavorNet-V15 Round 23 Pipeline")
    parser.add_argument("--apply", action="store_true", help="Write updated atlas.json and dishes.bin")
    args = parser.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)

    dishes = atlas["dishes"]
    countries = atlas["countries"]
    ings = atlas["ingredients"]
    ing_counts = atlas["ingCounts"]
    c_id_by_idx = [c["id"] for c in countries]
    c_idx_by_id = {c["id"]: i for i, c in enumerate(countries)}
    ing_to_idx = {nm: idx for idx, nm in enumerate(ings)}

    existing_keys = {(c_id_by_idx[rec[1]], fold_ascii(rec[0])) for rec in dishes}
    existing_blurbs = {rec[6] for rec in dishes}
    existing_sets_by_c: dict[str, list[set[int]]] = {}
    for rec in dishes:
        existing_sets_by_c.setdefault(c_id_by_idx[rec[1]], []).append(set(rec[7]))

    stats: Counter[str] = Counter()

    for item in NEW_CLASSICS_W2:
        iso = item["iso"]
        nm = item["name"]
        blurb = item["blurb"]
        if len(blurb) > 108 or len(blurb) < 32:
            raise RuntimeError(f"Blurb length out of bounds ({len(blurb)}) for {iso}:{nm}")
        key = (iso, fold_ascii(nm))
        if key in existing_keys:
            continue
        if blurb in existing_blurbs:
            raise RuntimeError(f"Duplicate blurb for {iso}:{nm}")

        cidx = c_idx_by_id[iso]
        ing_ids: list[int] = []
        for iname in item["ings"]:
            iid = ing_to_idx.get(iname)
            if iid is None or ing_counts[iid] == 0:
                raise RuntimeError(f"Ingredient {iname!r} missing or dead in vocab for {nm!r}")
            if iid not in ing_ids:
                ing_ids.append(iid)
        if len(ing_ids) < 5:
            raise RuntimeError(f"Curated classic {nm!r} has < 5 active ingredients")
        if has_ing_clone_collision(ing_ids, existing_sets_by_c.get(iso, []), max_jacc=0.72):
            raise RuntimeError(f"Clone collision for {iso}:{nm}")

        rec, bin_row = synthesize_v15_dish(
            atlas=atlas,
            dbin=dbin,
            cidx=cidx,
            name=nm,
            raw_blurb=blurb,
            ing_ids=ing_ids,
            used_blurbs=existing_blurbs,
            hint_category="",
        )
        rec[2] = item["fmt"]
        rec[3] = item["base"]
        rec[4] = item["mins"]
        rec[5] = item["veg"]
        rec[6] = blurb
        rec[9] = item["course"]
        rec[10] = item["lane"]

        bin_row["cat"] = item["cat"]
        bin_row["arch"] = item["arch"]
        bin_row["cook_cal"] = item["mins"]
        bin_row["craft_probs"] = rebuild_craft_probs(bin_row["craft_probs"], item["lane"])
        bin_row["lineage"] = infer_lineage_from_arch(
            rec[0], rec[6], [ings[k] for k in rec[7]], item["arch"], rec[2], rec[3], rec[10], rec[9], rec[5]
        )
        bin_row["quality"] = 6
        if item["veg"] == 1:
            bin_row["meat_title"] = 0
            bin_row["meat_all"] = 0
            bin_row["prot_title"] = item["prot_bit"]
            bin_row["prot_all"] = item["prot_bit"]
        else:
            bin_row["meat_title"] |= item["meat_bit"]
            bin_row["meat_all"] |= item["meat_bit"]
            bin_row["prot_title"] |= item["prot_bit"]
            bin_row["prot_all"] |= item["prot_bit"]

        dishes.append(rec)
        dbin.append_row(bin_row)
        existing_keys.add(key)
        existing_blurbs.add(blurb)
        existing_sets_by_c.setdefault(iso, []).append(set(ing_ids))
        stats["P1_new_classics_added"] += 1

    finalize_and_sync_atlas(atlas, dbin)

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== Round 23 ({mode}) ===")
    for k in sorted(stats.keys()):
        print(f"  {k}: {stats[k]}")
    print(f"  Total dishes: {len(dishes)} | dbin.n: {dbin.n}")

    if args.apply:
        atlas_path.write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        dishes_path.write_bytes(dbin.to_bytes())
        print("Wrote app/public/model/atlas.json and app/public/model/dishes.bin.")


if __name__ == "__main__":
    main()
