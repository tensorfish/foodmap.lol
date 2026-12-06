#!/usr/bin/env python3
"""
FlavorNet-V15 Round 22 Pipeline — Global Culinary Blindspot Fill + Full-Catalog Concrete Fish/Meat Bitmask Sync + R21 Foreign-Protein Blurb Refresh:
  1. Pass 1 (Concrete Fish/Meat Bitmask Sync + 'Ota 'ika + R21 Foreign-Protein Blurb Refresh):
     - Adds `white fish` to `'Ota 'ika` (`CK`, `NC`) where missing.
     - Fixes the massive legacy V14 binary blindspot where `white fish`, `fish`, and named fish/meat
       vocab items had `meat_all == 0` / `meat_title == 0` (including `GB: Fish and Chips`, `IN: Goan
       Fish Curry`, `IN: Shorshe Ilish`, `IN: Kerala Fish Moilee`, `PK: Lahori Fried Fish`, `TR: Hamsi Tava`
       — ~850+ dishes!). Uses an exact concrete vocab-ingredient lookup (NEVER matching stocks/sauces
       like `chicken stock`, `beef stock`, `fish sauce`, `oyster sauce`, `shrimp paste`).
     - Refreshes blurbs on R21 foreign-protein dishes where the blurb omitted the newly prepended
       protein (`Rhineland Sauerbraten`, `Carne Guisada`, etc.) while maintaining 0 robotic blurbs
       and 0 duplicates.
  2. Pass 2 (Patch 3 Existing Blindspot Classics — Zero Duplicate Creation):
     - `DE: Kartoffelpuffer` -> `fmt=8 (Crisp & Fried)`, `cat=8 (crisp_fried)`, `lane=3 (crisp)`, `mins=20`
     - `PL: Placki Ziemniaczane` -> `cat=8 (crisp_fried)` (already `fmt=8, veg=1, lane=3`)
     - `TR: Hamsi Tava` -> `fmt=8 (Crisp & Fried)`, `lane=3 (crisp)`, `mins=20`, anchovy fish bitmasks
  3. Pass 3 (Ingest 41 Iconic Classics Filling Exact 24-Country Blindspots from `#123`/`#124`):
     - 12 Veg `crisp_fried` classics (`JP, TH, VN, KR, MY, ID, FR, GB, MX, PE, BR, ET`)
     - 8 Veg `dumpling_filled` classics (`JP, TH, VN, MY, ID, MA, ET, NG`)
     - 5 Veg `soup_broth` + 1 `VN` Veg `curry_stew_braise` (`VN x2, MY, ID, ET, NG`)
     - 12 Crispy Fried Fish (`fish + crisp_fried`) classics (`TH, VN, ID, GR, PL, MX, PE, BR, MA, LB, ET, NG`)
     - 3 Iconic `curry_stew_braise` classics (`PL: Potrawka z Kurczaka`, `NG: Nigerian Chicken Stew (Obe Ata)`,
       `MA: Moroccan Beef & Prune Tagine (Mrouzia)`)

Usage:
  python3 ml/v15_round22_global_culinary_blindspots.py          # Dry run
  python3 ml/v15_round22_global_culinary_blindspots.py --apply  # Apply changes
"""

from __future__ import annotations

import argparse
import json
import re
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
from v15_round20_zero_robotic_blurbs import compose_v20_blurb
from v15_round21_foreign_proteins_and_vocab_revival import FOREIGN_PROTEIN_SPECS, NON_MEAT_GUARD

# Exact concrete meat/seafood vocab name -> (meat_bit, prot_bit)
# NEVER includes stocks/sauces/seasonings (chicken stock, beef stock, fish sauce, oyster sauce, shrimp paste)
EXACT_MEAT_VOCAB_BITS: dict[str, tuple[int, int]] = {
    "chicken": (1 << 0, 1 << 0),
    "ground chicken": (1 << 0, 1 << 0),
    "chicken wing": (1 << 0, 1 << 0),
    "chicken thigh": (1 << 0, 1 << 0),
    "chicken breast": (1 << 0, 1 << 0),
    "chicken liver": (1 << 0, 1 << 0),
    "duck": (1 << 1, 1 << 1),
    "duck breast": (1 << 1, 1 << 1),
    "foie gras": (1 << 1, 1 << 1),
    "turkey": (1 << 2, 1 << 11),
    "ground turkey": (1 << 2, 1 << 11),
    "goose": (1 << 3, 1 << 1),
    "beef": (1 << 4, 1 << 2),
    "ground beef": (1 << 4, 1 << 2),
    "brisket": (1 << 4, 1 << 2),
    "oxtail": (1 << 4, 1 << 2),
    "beef short rib": (1 << 4, 1 << 2),
    "steak": (1 << 4, 1 << 2),
    "roast beef": (1 << 4, 1 << 2),
    "corned beef": (1 << 4, 1 << 2),
    "pastrami": (1 << 4, 1 << 2),
    "bison": (1 << 4, 1 << 2),
    "veal": (1 << 5, 1 << 2),
    "lamb": (1 << 6, 1 << 3),
    "mutton": (1 << 6, 1 << 3),
    "goat": (1 << 7, 1 << 3),
    "pork": (1 << 8, 1 << 4),
    "ground pork": (1 << 8, 1 << 4),
    "pork belly": (1 << 8, 1 << 4),
    "pork rib": (1 << 8, 1 << 4),
    "pork shoulder": (1 << 8, 1 << 4),
    "pork chop": (1 << 8, 1 << 4),
    "pork roast": (1 << 8, 1 << 4),
    "roast pork": (1 << 8, 1 << 4),
    "bacon": (1 << 8, 1 << 4),
    "ham": (1 << 8, 1 << 4),
    "smoked ham": (1 << 8, 1 << 4),
    "prosciutto": (1 << 8, 1 << 4),
    "pancetta": (1 << 8, 1 << 4),
    "chorizo": (1 << 8, 1 << 4),
    "sausage": (1 << 8, 1 << 4),
    "salami": (1 << 8, 1 << 4),
    "kielbasa": (1 << 8, 1 << 4),
    "bratwurst": (1 << 8, 1 << 4),
    "andouille": (1 << 8, 1 << 4),
    "rabbit": (1 << 9, 1 << 2),
    "venison": (1 << 10, 1 << 2),
    "salmon": (1 << 12, 1 << 5),
    "smoked salmon": (1 << 12, 1 << 5),
    "tuna": (1 << 13, 1 << 5),
    "sardine": (1 << 15, 1 << 5),
    "herring": (1 << 15, 1 << 5),
    "mackerel": (1 << 15, 1 << 5),
    "anchovy": (1 << 15, 1 << 5),
    "kipper": (1 << 15, 1 << 5),
    "trout": (1 << 16, 1 << 5),
    "white fish": (1 << 17, 1 << 5),
    "fish": (1 << 17, 1 << 5),
    "smoked fish": (1 << 17, 1 << 5),
    "dried fish": (1 << 17, 1 << 5),
    "marlin": (1 << 17, 1 << 5),
    "seafood": (1 << 17, 1 << 5),
    "shrimp": (1 << 18, 1 << 6),
    "dried shrimp": (1 << 18, 1 << 6),
    "crab": (1 << 19, 1 << 6),
    "king crab": (1 << 19, 1 << 6),
    "lobster": (1 << 20, 1 << 6),
    "clam": (1 << 21, 1 << 6),
    "mussel": (1 << 22, 1 << 6),
    "oyster": (1 << 23, 1 << 6),
    "scallop": (1 << 23, 1 << 6),
    "calamari": (1 << 24, 1 << 6),
    "octopus": (1 << 25, 1 << 6),
}

TITLE_FISH_RE = re.compile(
    r"\b(fish|cod|bacalhau|bacalao|haddock|halibut|snapper|tilapia|catfish|perch|barramundi|sea bass|branzino|pomfret|dorsz|pescado|samak|ikan|pla|ca\s+ran|ilish|hilsa|shark|sole|flounder|carp)\b(?!\s+sauce)",
    re.I,
)
TITLE_ANCHOVY_RE = re.compile(r"\b(hamsi|anchov(?:y|ies)|boquerones|sardines?|herring|mackerel|kipper)\b", re.I)

# 41 Iconic World Classics filling every single remaining 24-country Globe blindspot from `#123`/`#124`
# Each entry: dict with iso, name, blurb, ings, fmt, cat, lane, course, veg, base, mins, arch, meat_bit, prot_bit
NEW_CLASSICS: list[dict[str, Any]] = [
    # --- 12 Veg crisp_fried classics (DE Kartoffelpuffer & PL Placki Ziemniaczane patched in Pass 2!) ---
    {
        "iso": "jp", "name": "Yasai Tempura",
        "blurb": "Japanese airy battered sweet potato, eggplant, shiitake, and pumpkin slices flash-fried crisp.",
        "ings": ["sweet potato", "eggplant", "shiitake", "pumpkin", "flour", "cornstarch", "soy sauce", "ginger"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 20,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 0, "prot_bit": 0,
    },
    {
        "iso": "th", "name": "Tod Mun Khao Pod (Thai Corn Fritters)",
        "blurb": "Thai golden fried sweet-corn fritters fragrant with red curry paste, lime leaves, and cilantro.",
        "ings": ["corn", "rice flour", "red curry paste", "green bean", "cilantro", "lime", "vegetable oil", "sugar"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 20,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 0, "prot_bit": 0,
    },
    {
        "iso": "vn", "name": "Bánh Khoai Chay",
        "blurb": "Vietnamese crispy vegetarian sweet-potato fritters fried golden in a turmeric rice-flour batter.",
        "ings": ["sweet potato", "rice flour", "turmeric", "scallion", "coconut milk", "vegetable oil", "chili"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 0, "prot_bit": 0,
    },
    {
        "iso": "kr", "name": "Yachae Twigim",
        "blurb": "Korean street-food crispy vegetable fritters bundling julienned sweet potato, carrot, onion, and perilla.",
        "ings": ["sweet potato", "carrot", "onion", "scallion", "flour", "cornstarch", "soy sauce", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 20,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 0, "prot_bit": 0,
    },
    {
        "iso": "my", "name": "Cucur Bawang",
        "blurb": "Malaysian crisp teatime onion fritters seasoned with turmeric, red chilies, and fresh scallions.",
        "ings": ["onion", "scallion", "red chili", "turmeric", "flour", "baking powder", "vegetable oil", "cilantro"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 20,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 0, "prot_bit": 0,
    },
    {
        "iso": "id", "name": "Bakwan Sayur",
        "blurb": "Indonesian crunchy street-cart fritters packed with shredded cabbage, bean sprouts, carrots, and garlic.",
        "ings": ["cabbage", "carrot", "bean sprout", "scallion", "garlic", "coriander spice", "flour", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 20,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 0, "prot_bit": 0,
    },
    {
        "iso": "fr", "name": "Beignets de Courgettes",
        "blurb": "Provencal crisp fried zucchini fritters lifted with fresh parsley, garlic, lemon zest, and thyme.",
        "ings": ["zucchini", "flour", "egg", "garlic", "parsley", "thyme", "lemon", "olive oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 0, "prot_bit": 1 << 7,
    },
    {
        "iso": "gb", "name": "Crispy Bubble and Squeak",
        "blurb": "British golden pan-fried cakes of mashed potatoes, savoy cabbage, caramelized onions, and butter.",
        "ings": ["potato", "cabbage", "onion", "butter", "black pepper", "thyme", "chive", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 0, "prot_bit": 0,
    },
    {
        "iso": "mx", "name": "Tortitas de Papa",
        "blurb": "Mexican crisp golden mashed-potato patties bound with cotija cheese, cilantro, egg, and mild chili.",
        "ings": ["potato", "cotija", "egg", "cilantro", "onion", "garlic", "breadcrumbs", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 0, "prot_bit": (1 << 7) | (1 << 10),
    },
    {
        "iso": "pe", "name": "Torrejas de Verduras",
        "blurb": "Peruvian homestyle crisp vegetable fritters of sweet corn, carrots, spinach, onions, and aji amarillo.",
        "ings": ["corn", "carrot", "spinach", "onion", "egg", "flour", "aji amarillo", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 0, "prot_bit": 1 << 7,
    },
    {
        "iso": "br", "name": "Bolinho de Mandioca",
        "blurb": "Brazilian crisp golden cassava croquettes stuffed with melty cheese, fresh parsley, and garlic.",
        "ings": ["cassava", "mozzarella", "parsley", "garlic", "onion", "butter", "flour", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 30,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 0, "prot_bit": 1 << 10,
    },
    {
        "iso": "et", "name": "Ye'shimbra Asa",
        "blurb": "Ethiopian fasting-day crispy chickpea-flour patties shaped like little fish and spiced with berbere.",
        "ings": ["chickpea flour", "berbere", "onion", "garlic", "ginger", "tomato", "vegetable oil", "cardamom"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 30,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 0, "prot_bit": 1 << 9,
    },

    # --- 8 Veg dumpling_filled classics ---
    {
        "iso": "jp", "name": "Yasai Gyoza",
        "blurb": "Japanese crisp-bottomed pan-fried dumplings filled with minced cabbage, shiitake, ginger, and chives.",
        "ings": ["cabbage", "shiitake", "chive", "ginger", "garlic", "soy sauce", "sesame oil", "flour"],
        "fmt": 6, "cat": CAT_IDX["dumpling_filled"], "lane": 1, "course": 0, "veg": 1, "base": 5, "mins": 25,
        "arch": ARCH_IDX["dumpling"], "meat_bit": 0, "prot_bit": 0,
    },
    {
        "iso": "th", "name": "Karipap Pak (Thai Vegetable Curry Puffs)",
        "blurb": "Thai flaky spiral pastry puffs filled with yellow curry-spiced diced potatoes, carrots, and sweet onions.",
        "ings": ["potato", "carrot", "onion", "curry powder", "turmeric", "flour", "vegetable oil", "white pepper"],
        "fmt": 6, "cat": CAT_IDX["dumpling_filled"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 35,
        "arch": ARCH_IDX["stuffed_pastry_pie"], "meat_bit": 0, "prot_bit": 0,
    },
    {
        "iso": "vn", "name": "Bánh Bột Lọc Chay",
        "blurb": "Vietnamese chewy translucent tapioca dumplings stuffed with savory mung beans, mushrooms, and shallots.",
        "ings": ["tapioca", "mung bean", "mushroom", "shallot", "soy sauce", "black pepper", "scallion", "vegetable oil"],
        "fmt": 6, "cat": CAT_IDX["dumpling_filled"], "lane": 4, "course": 0, "veg": 1, "base": 5, "mins": 35,
        "arch": ARCH_IDX["dumpling"], "meat_bit": 0, "prot_bit": 1 << 9,
    },
    {
        "iso": "my", "name": "Karipap Kentang",
        "blurb": "Malaysian crisp crimped pastry turnovers stuffed with aromatic curry-spiced potatoes and curry leaves.",
        "ings": ["potato", "onion", "curry powder", "curry leaf", "garlic", "flour", "butter", "vegetable oil"],
        "fmt": 6, "cat": CAT_IDX["dumpling_filled"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 35,
        "arch": ARCH_IDX["stuffed_pastry_pie"], "meat_bit": 0, "prot_bit": 0,
    },
    {
        "iso": "id", "name": "Pastel Sayur",
        "blurb": "Indonesian flaky golden half-moon pastries stuffed with sautéed carrots, potatoes, glass noodles, and egg.",
        "ings": ["carrot", "potato", "rice noodle", "egg", "garlic", "shallot", "flour", "vegetable oil"],
        "fmt": 6, "cat": CAT_IDX["dumpling_filled"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 35,
        "arch": ARCH_IDX["stuffed_pastry_pie"], "meat_bit": 0, "prot_bit": 1 << 7,
    },
    {
        "iso": "ma", "name": "Moroccan Cheese & Herb Briouats",
        "blurb": "Moroccan crisp warqa-pastry triangles filled with tangy goat cheese, parsley, mint, and black pepper.",
        "ings": ["goat cheese", "cream cheese", "parsley", "mint", "egg", "butter", "black pepper", "phyllo"],
        "fmt": 6, "cat": CAT_IDX["dumpling_filled"], "lane": 3, "course": 0, "veg": 1, "base": 4, "mins": 25,
        "arch": ARCH_IDX["stuffed_pastry_pie"], "meat_bit": 0, "prot_bit": (1 << 7) | (1 << 10),
    },
    {
        "iso": "et", "name": "Misir Sambusa (Ethiopian Lentil Sambusa)",
        "blurb": "Ethiopian crisp triangular pastries stuffed with spiced whole lentils, jalapenos, shallots, and garlic.",
        "ings": ["lentil", "onion", "garlic", "jalapeno", "cumin", "turmeric", "flour", "vegetable oil"],
        "fmt": 6, "cat": CAT_IDX["dumpling_filled"], "lane": 3, "course": 0, "veg": 1, "base": 5, "mins": 35,
        "arch": ARCH_IDX["stuffed_pastry_pie"], "meat_bit": 0, "prot_bit": 1 << 9,
    },
    {
        "iso": "ng", "name": "Nigerian Lentil & Vegetable Meatless Pie",
        "blurb": "Nigerian flaky golden baked hand pies filled with curry-spiced lentils, diced potatoes, carrots, and thyme.",
        "ings": ["lentil", "potato", "carrot", "onion", "curry powder", "thyme", "flour", "butter"],
        "fmt": 6, "cat": CAT_IDX["dumpling_filled"], "lane": 5, "course": 0, "veg": 1, "base": 5, "mins": 40,
        "arch": ARCH_IDX["stuffed_pastry_pie"], "meat_bit": 0, "prot_bit": 1 << 9,
    },

    # --- 5 Veg soup_broth + 1 VN Veg curry_stew_braise ---
    {
        "iso": "vn", "name": "Canh Chua Chay",
        "blurb": "Vietnamese bright sweet-and-sour vegetarian tamarind soup with tofu, pineapple, tomatoes, and bean sprouts.",
        "ings": ["tofu", "tamarind", "pineapple", "tomato", "bean sprout", "okra", "cilantro", "chili"],
        "fmt": 1, "cat": CAT_IDX["soup_broth"], "lane": 4, "course": 1, "veg": 1, "base": 5, "mins": 25,
        "arch": ARCH_IDX["clear_soup_broth"], "meat_bit": 0, "prot_bit": 1 << 8,
    },
    {
        "iso": "my", "name": "Sup Sayur (Malaysian Vegetable Clear Soup)",
        "blurb": "Malaysian light vegetable broth simmered with tofu, cabbage, carrots, glass noodles, and shallots.",
        "ings": ["tofu", "cabbage", "carrot", "rice noodle", "shallot", "garlic", "white pepper", "scallion"],
        "fmt": 1, "cat": CAT_IDX["soup_broth"], "lane": 4, "course": 1, "veg": 1, "base": 5, "mins": 20,
        "arch": ARCH_IDX["clear_soup_broth"], "meat_bit": 0, "prot_bit": 1 << 8,
    },
    {
        "iso": "id", "name": "Sayur Bening Bayam",
        "blurb": "Indonesian clear Javanese spinach and sweet-corn soup gently infused with shallots and galangal.",
        "ings": ["spinach", "corn", "shallot", "garlic", "galangal", "bay leaf", "sugar", "tomato"],
        "fmt": 1, "cat": CAT_IDX["soup_broth"], "lane": 4, "course": 1, "veg": 1, "base": 5, "mins": 20,
        "arch": ARCH_IDX["clear_soup_broth"], "meat_bit": 0, "prot_bit": 0,
    },
    {
        "iso": "et", "name": "Ethiopian Spiced Chickpea Soup",
        "blurb": "Ethiopian velvety vegetarian soup simmering tender chickpeas with berbere, ginger, garlic, and tomatoes.",
        "ings": ["chickpea", "onion", "garlic", "ginger", "berbere", "tomato", "cumin", "olive oil"],
        "fmt": 1, "cat": CAT_IDX["soup_broth"], "lane": 4, "course": 1, "veg": 1, "base": 5, "mins": 35,
        "arch": ARCH_IDX["clear_soup_broth"], "meat_bit": 0, "prot_bit": 1 << 9,
    },
    {
        "iso": "ng", "name": "Nigerian Vegetable Pepper Soup",
        "blurb": "Nigerian fiery vegetarian pepper broth simmered with cocoyam, mushrooms, habanero, and nutmeg.",
        "ings": ["cocoyam", "mushroom", "habanero", "onion", "garlic", "ginger", "nutmeg", "basil"],
        "fmt": 1, "cat": CAT_IDX["soup_broth"], "lane": 4, "course": 1, "veg": 1, "base": 5, "mins": 30,
        "arch": ARCH_IDX["clear_soup_broth"], "meat_bit": 0, "prot_bit": 0,
    },
    {
        "iso": "vn", "name": "Cà Ri Chay (Vietnamese Vegetable Coconut Curry)",
        "blurb": "Vietnamese fragrant vegetarian coconut curry stewing tofu, sweet potatoes, taro, carrots, and lemongrass.",
        "ings": ["tofu", "sweet potato", "taro", "carrot", "coconut milk", "lemongrass", "curry powder", "shallot"],
        "fmt": 0, "cat": CAT_IDX["curry_stew_braise"], "lane": 6, "course": 0, "veg": 1, "base": 5, "mins": 40,
        "arch": ARCH_IDX["rich_curry_stew"], "meat_bit": 0, "prot_bit": 1 << 8,
    },

    # --- 12 Crispy Fried Fish classics (TR Hamsi Tava patched in Pass 2!) ---
    {
        "iso": "th", "name": "Pla Tod (Thai Crispy Fried Fish)",
        "blurb": "Thai scored whole white fish deep-fried crisp with golden garlic, fish sauce, and chili-lime.",
        "ings": ["white fish", "garlic", "fish sauce", "lime", "cilantro", "red chili", "rice flour", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 3, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    {
        "iso": "vn", "name": "Cá Rán Giòn",
        "blurb": "Vietnamese crispy golden fried whole fish served with tangy garlic-chili nuoc cham dipping sauce and herbs.",
        "ings": ["white fish", "garlic", "fish sauce", "lime", "ginger", "scallion", "red chili", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 3, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    {
        "iso": "id", "name": "Ikan Goreng",
        "blurb": "Indonesian turmeric-and-coriander marinated fish deep-fried golden alongside fiery sambal and lime.",
        "ings": ["white fish", "turmeric", "coriander spice", "garlic", "shallot", "lime", "red chili", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 3, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    {
        "iso": "gr", "name": "Bakaliaros Skordalia",
        "blurb": "Greek crisp beer-battered salt cod fried golden and paired with rich garlicky potato-olive oil skordalia.",
        "ings": ["white fish", "potato", "garlic", "olive oil", "beer", "flour", "lemon", "wine vinegar"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 3, "mins": 30,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": (1 << 14) | (1 << 17), "prot_bit": 1 << 5,
    },
    {
        "iso": "pl", "name": "Smażony Dorsz",
        "blurb": "Polish Baltic coastal crisp breaded cod fillets pan-fried in butter with lemon wedges and fresh dill.",
        "ings": ["white fish", "flour", "egg", "breadcrumbs", "butter", "lemon", "dill", "black pepper"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 3, "mins": 20,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": (1 << 14) | (1 << 17), "prot_bit": 1 << 5,
    },
    {
        "iso": "mx", "name": "Pescado Frito Baja",
        "blurb": "Mexican Baja crisp beer-battered white fish fillets seasoned with oregano, cumin, garlic, and lime.",
        "ings": ["white fish", "beer", "flour", "garlic", "oregano", "cumin", "lime", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 3, "mins": 20,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    {
        "iso": "pe", "name": "Chicharrón de Pescado",
        "blurb": "Peruvian coastal crispy fried fish bites marinated in lime, garlic, and cumin with red-onion salsa.",
        "ings": ["white fish", "lime", "garlic", "cumin", "cornstarch", "red onion", "cilantro", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 3, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    {
        "iso": "br", "name": "Bolinho de Bacalhau",
        "blurb": "Brazilian golden fried salt-cod and potato croquettes flecked with fresh parsley, onion, and olive oil.",
        "ings": ["white fish", "potato", "egg", "parsley", "onion", "garlic", "olive oil", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 3, "mins": 30,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": (1 << 14) | (1 << 17), "prot_bit": 1 << 5,
    },
    {
        "iso": "ma", "name": "Samak Maqli",
        "blurb": "Moroccan chermoula-marinated fish dusted in semolina and fried crisp with cumin, paprika, and cilantro.",
        "ings": ["white fish", "cilantro", "garlic", "cumin", "paprika", "lemon", "semolina", "olive oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 3, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    {
        "iso": "lb", "name": "Samak Maqli Bil Tarator",
        "blurb": "Lebanese crisp golden fried coastal fish spiced with cumin and served with tangy lemon-garlic tahini.",
        "ings": ["white fish", "tahini", "lemon", "garlic", "cumin", "parsley", "flour", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 3, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    {
        "iso": "et", "name": "Asa Tibs Crispy Nile Perch",
        "blurb": "Ethiopian Rift Valley crisp pan-fried Nile perch seasoned with berbere, garlic, rosemary, and lemon.",
        "ings": ["white fish", "berbere", "garlic", "rosemary", "onion", "lemon", "green chili", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 3, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    {
        "iso": "ng", "name": "Crispy Nigerian Fried Tilapia",
        "blurb": "Nigerian whole spiced tilapia scored and fried crisp with ginger, garlic, thyme, and fiery pepper sauce.",
        "ings": ["white fish", "ginger", "garlic", "thyme", "curry powder", "habanero", "onion", "vegetable oil"],
        "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "course": 0, "veg": 0, "base": 3, "mins": 25,
        "arch": ARCH_IDX["fried_crispy_cutlet"], "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },

    # --- 3 Iconic curry_stew_braise classics (PL, NG, MA) ---
    {
        "iso": "pl", "name": "Potrawka z Kurczaka",
        "blurb": "Polish homestyle tender chicken fricassee braised gently in creamy lemon-dill sauce with carrots and peas.",
        "ings": ["chicken", "carrot", "peas", "onion", "butter", "heavy cream", "lemon", "dill"],
        "fmt": 10, "cat": CAT_IDX["curry_stew_braise"], "lane": 6, "course": 0, "veg": 0, "base": 0, "mins": 50,
        "arch": ARCH_IDX["rich_curry_stew"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    {
        "iso": "ng", "name": "Nigerian Chicken Stew (Obe Ata)",
        "blurb": "Nigerian rich slow-simmered tomato, red bell pepper, and habanero stew braised with spiced tender chicken.",
        "ings": ["chicken", "tomato", "bell pepper", "habanero", "onion", "ginger", "thyme", "curry powder"],
        "fmt": 0, "cat": CAT_IDX["curry_stew_braise"], "lane": 6, "course": 0, "veg": 0, "base": 0, "mins": 55,
        "arch": ARCH_IDX["rich_curry_stew"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    {
        "iso": "ma", "name": "Moroccan Beef & Prune Tagine (Mrouzia)",
        "blurb": "Moroccan slow-braised beef tagine perfumed with cinnamon, sweet prunes, saffron, honey, and almonds.",
        "ings": ["beef", "prune", "almond", "onion", "cinnamon", "ginger", "saffron", "honey"],
        "fmt": 10, "cat": CAT_IDX["curry_stew_braise"], "lane": 6, "course": 0, "veg": 0, "base": 1, "mins": 110,
        "arch": ARCH_IDX["rich_curry_stew"], "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="FlavorNet-V15 Round 22 Pipeline")
    parser.add_argument("--apply", action="store_true", help="Write updated atlas.json and dishes.bin")
    args = parser.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)

    dishes = atlas["dishes"]
    countries = atlas["countries"]
    ings = atlas["ingredients"]
    c_id_by_idx = [c["id"] for c in countries]
    c_idx_by_id = {c["id"]: i for i, c in enumerate(countries)}
    ing_to_idx = {nm: idx for idx, nm in enumerate(ings)}

    stats: Counter[str] = Counter()

    # -----------------------------------------------------------------------
    # PASS 1a: Add `white fish` to `'Ota 'ika` (`CK`, `NC`) + Full Concrete Fish/Meat Bitmask Sync
    # -----------------------------------------------------------------------
    wf_idx = ing_to_idx["white fish"]
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        fn = fold_ascii(rec[0])
        if cid in ("ck", "nc", "fm") and "ota" in fn and "ika" in fn:
            if wf_idx not in rec[7]:
                rec[7] = [wf_idx] + rec[7]
                dbin.meat_all[i] |= (1 << 17)
                dbin.meat_title[i] |= (1 << 17)
                dbin.prot_all[i] |= (1 << 5)
                dbin.prot_title[i] |= (1 << 5)
                stats["P1_ota_ika_fixed"] += 1

    # Full-catalog concrete meat/fish bitmask sync (fixes GB Fish and Chips + ~850 fish/meat dishes!)
    for i, rec in enumerate(dishes):
        if rec[9] == 3 or rec[5] == 1:
            continue
        title_f = fold_ascii(rec[0])
        m_add = 0
        p_add = 0
        mt_add = 0
        pt_add = 0
        for idx_ing in rec[7]:
            nm = ings[idx_ing].lower()
            bits = EXACT_MEAT_VOCAB_BITS.get(nm)
            if bits:
                m_add |= bits[0]
                p_add |= bits[1]
        if TITLE_FISH_RE.search(title_f):
            mt_add |= (1 << 17)
            pt_add |= (1 << 5)
        if TITLE_ANCHOVY_RE.search(title_f):
            mt_add |= (1 << 15)
            pt_add |= (1 << 5)
        m_add |= mt_add
        p_add |= pt_add
        changed = False
        if (m_add & ~dbin.meat_all[i]) != 0:
            if dbin.meat_all[i] == 0:
                stats["P1_zero_meat_all_fixed"] += 1
            dbin.meat_all[i] |= m_add
            changed = True
        if (mt_add & ~dbin.meat_title[i]) != 0:
            dbin.meat_title[i] |= mt_add
            changed = True
        if (p_add & ~dbin.prot_all[i]) != 0:
            dbin.prot_all[i] |= p_add
            changed = True
        if (pt_add & ~dbin.prot_title[i]) != 0:
            dbin.prot_title[i] |= pt_add
            changed = True
        if changed:
            stats["P1_meat_bitmasks_synced"] += 1

    # -----------------------------------------------------------------------
    # PASS 1b: Refresh blurbs on R21 foreign-protein dishes where blurb omitted the newly prepended protein
    # -----------------------------------------------------------------------
    existing_blurbs = {rec[6] for rec in dishes}
    prot_blurb_rx = {
        "beef": re.compile(r"\b(beef|veal|steak|brisket|oxtail|sauerbraten|stroganoff|rendang|bulgogi|carne|boeuf|manzo|bresaola|biltong|meat)\b"),
        "pork": re.compile(r"\b(pork|bacon|ham|prosciutto|pancetta|chorizo|sausage|salami|mortadella|pepperoni|carnitas|cochinita|char siu|chashu|porchetta|jamon|lardon|lechon|tonkatsu|meat)\b"),
        "chicken": re.compile(r"\b(chicken|poultry|hen|pollo|poulet|ayam|frango|tavuk|murgh)\b"),
        "lamb": re.compile(r"\b(lamb|mutton|goat|kuzu|gosht|cordero|agneau|agnello|birria|meat)\b"),
        "goat": re.compile(r"\b(goat|cabrito|chivo|mutton|lamb|meat)\b"),
        "duck": re.compile(r"\b(duck|canard|anatra|pato|foie gras|poultry)\b"),
        "white fish": re.compile(r"\b(fish|cod|bacalhau|bacalao|salmon|tuna|herring|sardine|mackerel|trout|anchovy|gravlax|kipper|seafood)\b"),
        "shrimp": re.compile(r"\b(shrimp|prawns?|gambas|camaron|crevette|scampi|seafood)\b"),
        "octopus": re.compile(r"\b(octopus|pulpo|polpo|seafood)\b"),
        "calamari": re.compile(r"\b(calamari|squid|cuttlefish|seafood)\b"),
    }
    for i, rec in enumerate(dishes):
        if rec[9] == 3 or rec[5] == 1:
            continue
        nf = fold_ascii(rec[0])
        if NON_MEAT_GUARD.search(nf):
            continue
        bf = fold_ascii(rec[6])
        # Only refresh blurbs that were generated by our composer (never overwrite grounded Wikipedia blurbs)
        # AND explicitly omit the dish's foreign protein (e.g. Rhineland Sauerbraten -> beef, Carne Guisada -> beef)
        first_ing = ings[rec[7][0]].lower() if rec[7] else ""
        if first_ing not in prot_blurb_rx:
            continue
        if prot_blurb_rx[first_ing].search(bf):
            continue
        # Check if title matches a foreign protein spec pointing to first_ing
        matched_foreign = any(
            rx.search(nf) and canon == first_ing
            for _lbl, rx, canon, *_ in FOREIGN_PROTEIN_SPECS
        )
        if not matched_foreign:
            continue
        inames = [ings[x] for x in rec[7]]
        new_b = compose_v20_blurb(
            cid=c_id_by_idx[rec[1]],
            name=rec[0],
            ing_names=inames,
            fmt=rec[2],
            course=rec[9],
            lane=rec[10],
            mins=rec[4],
            veg=rec[5],
            existing_blurbs=existing_blurbs,
        )
        if new_b != rec[6] and new_b not in existing_blurbs:
            existing_blurbs.discard(rec[6])
            rec[6] = new_b
            existing_blurbs.add(new_b)
            stats["P1b_foreign_prot_blurbs_refreshed"] += 1

    # -----------------------------------------------------------------------
    # PASS 2: Patch 3 Existing Blindspot Classics (DE, PL, TR) — No Dupes!
    # -----------------------------------------------------------------------
    existing_patches: dict[tuple[str, str], dict[str, Any]] = {
        ("de", "kartoffelpuffer"): {
            "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "mins": 20,
            "arch": ARCH_IDX["fried_crispy_cutlet"],
        },
        ("pl", "placki ziemniaczane"): {
            "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3,
            "arch": ARCH_IDX["fried_crispy_cutlet"],
        },
        ("tr", "hamsi tava"): {
            "fmt": 8, "cat": CAT_IDX["crisp_fried"], "lane": 3, "mins": 20,
            "arch": ARCH_IDX["fried_crispy_cutlet"],
            "meat_bit": 1 << 15, "prot_bit": 1 << 5,
        },
    }
    for i, rec in enumerate(dishes):
        key = (c_id_by_idx[rec[1]], fold_ascii(rec[0]))
        spec = existing_patches.get(key)
        if not spec:
            continue
        changed = False
        if rec[2] != spec["fmt"]:
            rec[2] = spec["fmt"]
            changed = True
        if dbin.cat[i] != spec["cat"]:
            dbin.cat[i] = spec["cat"]
            changed = True
        if rec[10] != spec["lane"]:
            rec[10] = spec["lane"]
            dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], spec["lane"])
            changed = True
        if "mins" in spec and (rec[4] != spec["mins"] or dbin.cook_cal[i] != spec["mins"]):
            rec[4] = spec["mins"]
            dbin.cook_cal[i] = spec["mins"]
            changed = True
        if dbin.arch[i] != spec["arch"]:
            dbin.arch[i] = spec["arch"]
            dbin.lineage[i] = infer_lineage_from_arch(
                rec[0], rec[6], [ings[k] for k in rec[7]], spec["arch"], rec[2], rec[3], rec[10], rec[9], rec[5]
            )
            changed = True
        if "meat_bit" in spec:
            mb = spec["meat_bit"]
            if (dbin.meat_all[i] & mb) == 0 or (dbin.meat_title[i] & mb) == 0:
                dbin.meat_all[i] |= mb
                dbin.meat_title[i] |= mb
                changed = True
        if "prot_bit" in spec:
            pb = spec["prot_bit"]
            if (dbin.prot_all[i] & pb) == 0 or (dbin.prot_title[i] & pb) == 0:
                dbin.prot_all[i] |= pb
                dbin.prot_title[i] |= pb
                changed = True
        if changed:
            stats["P2_existing_blindspots_patched"] += 1

    # -----------------------------------------------------------------------
    # PASS 3: Ingest 41 Authentic World Classics Filling Exact 24-Country Holes
    # -----------------------------------------------------------------------
    existing_keys = {(c_id_by_idx[rec[1]], fold_ascii(rec[0])) for rec in dishes}
    existing_sets_by_c: dict[str, list[set[int]]] = {}
    for rec in dishes:
        existing_sets_by_c.setdefault(c_id_by_idx[rec[1]], []).append(set(rec[7]))

    for item in NEW_CLASSICS:
        iso = item["iso"]
        nm = item["name"]
        key = (iso, fold_ascii(nm))
        if key in existing_keys:
            continue
        cidx = c_idx_by_id[iso]
        # Resolve exact active vocab IDs (skip any missing optional name, assert >= 5 active ings)
        ing_ids: list[int] = []
        for iname in item["ings"]:
            iid = ing_to_idx.get(iname)
            if iid is None:
                raise RuntimeError(f"Unknown ingredient {iname!r} in curated classic {nm!r}")
            if iid not in ing_ids:
                ing_ids.append(iid)
        if len(ing_ids) < 5:
            raise RuntimeError(f"Curated classic {nm!r} has < 5 active ingredients: {ing_ids}")
        if has_ing_clone_collision(ing_ids, existing_sets_by_c.get(iso, []), max_jacc=0.72):
            raise RuntimeError(f"Clone collision for {iso}:{nm}")

        rec, bin_row = synthesize_v15_dish(
            atlas=atlas,
            dbin=dbin,
            cidx=cidx,
            name=nm,
            raw_blurb=item["blurb"],
            ing_ids=ing_ids,
            used_blurbs=existing_blurbs,
            hint_category="",
        )
        # Explicitly enforce exact curated metadata & bitmasks so 100% aligned with Globe blindspot
        rec[2] = item["fmt"]
        rec[3] = item["base"]
        rec[4] = item["mins"]
        rec[5] = item["veg"]
        rec[6] = item["blurb"]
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
        existing_blurbs.add(rec[6])
        existing_sets_by_c.setdefault(iso, []).append(set(ing_ids))
        stats["P3_new_classics_added"] += 1

    # Finalize counts cleanly
    finalize_and_sync_atlas(atlas, dbin)

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== Round 22 ({mode}) ===")
    for k in sorted(stats.keys()):
        print(f"  {k}: {stats[k]}")
    print(f"  Total dishes: {len(dishes)} | dbin.n: {dbin.n}")

    if args.apply:
        atlas_path.write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        dishes_path.write_bytes(dbin.to_bytes())
        print("Wrote app/public/model/atlas.json and app/public/model/dishes.bin.")


if __name__ == "__main__":
    main()
