#!/usr/bin/env python3
"""
FlavorNet-V15 Round 6 Pipeline:
  1. Rewrites stale blurbs on ALL 114 Round 5 detoxed dishes + fixes Frozen Arctic Stroganina & Kotor Crni Rižot.
  2. Fixes all 9 hot-dog/burger veg=1 rows (and scans all veg=1 savory dishes for strict meat/fish vocab IDs).
  3. Eliminates ALL remaining thin-country (<= 25) J>=0.75 clones across the last 12 countries
     (`BF, BJ, CG, DJ, BY, GL, GP, GU, MV, RW, SM, TO`) -> `thinCountryCloneDishes = 0`!
  4. Wave 1A Ultra-Thin Africa Backfill: lifts all 22 6-dish African countries
     (`NA, ZM, MW, BI, TD, MR, BF, BJ, TG, GN, SL, GA, CG, CF, SS, DJ, SC, KM, SZ, LS, GW, ST`)
     from 6 -> 12..14 authentic dishes each using `africa_deep_harvest.json` + `wiki_rotated_replacements.json`
     via `ml/v15_ingest_helper.py`, and replaces the `NA`/`TD` generic stubs once lifted!

Usage:
  python3 ml/v15_round6_detox_finish_and_africa_wave1a.py          # Dry run
  python3 ml/v15_round6_detox_finish_and_africa_wave1a.py --apply  # Apply changes
"""

from __future__ import annotations

import argparse
import json
import re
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
    MEAT_PROT_BITS,
    build_active_vocab_lookup,
    finalize_and_sync_atlas,
    has_ing_clone_collision,
    has_same_country_name_overlap,
    has_wikidata_protein_bloat,
    is_rejected_harvest_entry,
    map_ingredients_to_active_vocab,
    sanitize_clean_blurb,
    synthesize_v15_dish,
)
from v15_round5_vocab_and_clone_detox import DISH_REPAIRS as R5_REPAIRS

# 22 ultra-thin 6-dish African countries for Wave 1A backfill
WAVE1A_AFRICA_COUNTRIES = [
    "na", "zm", "mw", "bi", "td", "mr", "bf", "bj", "tg", "gn", "sl",
    "ga", "cg", "cf", "ss", "dj", "sc", "km", "sz", "ls", "gw", "st",
]

# Explicit meat/fish vocab names that should NEVER be on a veg=1 savory dish
STRICT_MEAT_VOCAB_TO_META: dict[str, tuple[int, int, int]] = {
    # vocab_name -> (base_idx, meat_bit, prot_bit)
    "sausage": (2, 1 << 8, 1 << 4),
    "chicken": (0, 1 << 0, 1 << 0),
    "ground chicken": (0, 1 << 0, 1 << 0),
    "chicken wing": (0, 1 << 0, 1 << 0),
    "duck": (0, 1 << 1, 1 << 1),
    "turkey": (0, 1 << 2, 1 << 11),
    "beef": (1, 1 << 4, 1 << 2),
    "ground beef": (1, 1 << 4, 1 << 2),
    "beef short rib": (1, 1 << 4, 1 << 2),
    "oxtail": (1, 1 << 4, 1 << 2),
    "brisket": (1, 1 << 4, 1 << 2),
    "chuck": (1, 1 << 4, 1 << 2),
    "veal": (1, 1 << 5, 1 << 2),
    "lamb": (1, 1 << 6, 1 << 3),
    "goat": (1, 1 << 7, 1 << 3),
    "pork": (2, 1 << 8, 1 << 4),
    "ground pork": (2, 1 << 8, 1 << 4),
    "pork belly": (2, 1 << 8, 1 << 4),
    "pork rib": (2, 1 << 8, 1 << 4),
    "loin chop": (2, 1 << 8, 1 << 4),
    "bacon": (2, 1 << 8, 1 << 4),
    "ham": (2, 1 << 8, 1 << 4),
    "smoked ham": (2, 1 << 8, 1 << 4),
    "prosciutto": (2, 1 << 8, 1 << 4),
    "pancetta": (2, 1 << 8, 1 << 4),
    "chorizo": (2, 1 << 8, 1 << 4),
    "salami": (2, 1 << 8, 1 << 4),
    "andouille": (2, 1 << 8, 1 << 4),
    "venison": (1, 1 << 10, 1 << 2),
    "salmon": (3, 1 << 12, 1 << 5),
    "tuna": (3, 1 << 13, 1 << 5),
    "cod": (3, 1 << 14, 1 << 5),
    "sardine": (3, 1 << 15, 1 << 5),
    "herring": (3, 1 << 15, 1 << 5),
    "mackerel": (3, 1 << 15, 1 << 5),
    "trout": (3, 1 << 16, 1 << 5),
    "arctic char": (3, 1 << 16, 1 << 5),
    "white fish": (3, 1 << 17, 1 << 5),
    "fish": (3, 1 << 17, 1 << 5),
    "smoked fish": (3, 1 << 17, 1 << 5),
    "dried fish": (3, 1 << 17, 1 << 5),
    "shrimp": (3, 1 << 18, 1 << 6),
    "prawn": (3, 1 << 18, 1 << 6),
    "crab": (3, 1 << 19, 1 << 6),
    "king crab": (3, 1 << 19, 1 << 6),
    "lobster": (3, 1 << 20, 1 << 6),
    "clam": (3, 1 << 21, 1 << 6),
    "geoduck": (3, 1 << 21, 1 << 6),
    "seafood": (3, 1 << 17, 1 << 5),
    "mussel": (3, 1 << 22, 1 << 6),
    "oyster": (3, 1 << 23, 1 << 6),
    "scallop": (3, 1 << 23, 1 << 6),
    "calamari": (3, 1 << 24, 1 << 6),
    "squid": (3, 1 << 24, 1 << 6),
    "octopus": (3, 1 << 25, 1 << 6),
}

# Last 12 thin-country (<= 25) J>=0.75 clone fixes -> drives thinCountryCloneDishes to 0!
THIN12_CLONE_FIXES: dict[tuple[str, str], dict[str, Any]] = {
    ("bf", "riz gras burkinabe"): {
        "ings": ["rice", "chicken", "tomato", "onion", "garlic", "carrot", "cabbage", "vegetable oil"],
        "veg": 0, "base": 0, "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    ("bf", "babenda fermented greens and rice"): {
        "ings": ["spinach", "rice", "peanut butter", "fermented black bean", "garlic", "onion", "chili"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },
    ("bj", "wagasi fried cheese in tomato"): {
        "ings": ["cheese", "tomato", "onion", "garlic", "habanero", "ginger", "vegetable oil"],
        "veg": 1, "base": 4, "meat_bit": 0, "prot_bit": 1 << 10,
    },
    ("bj", "igname pilee and sauce arachide"): {
        "ings": ["yam", "peanut butter", "tomato", "onion", "garlic", "habanero", "palm oil"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },
    ("cg", "poulet moambe brazzaville"): {
        "ings": ["chicken", "palm oil", "peanut butter", "onion", "garlic", "tomato", "chili"],
        "veg": 0, "base": 0, "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    ("cg", "saka-saka cassava leaves"): {
        "ings": ["cassava", "spinach", "palm oil", "smoked fish", "peanut", "onion", "garlic"],
        "veg": 0, "base": 3, "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    ("dj", "lahoh spongy flatbread"): {
        "ings": ["flour", "sorghum", "yeast", "sugar", "vegetable oil"],
        "veg": 1, "base": 6, "meat_bit": 0, "prot_bit": 0,
    },
    ("dj", "skoudehkaris spiced lamb and rice"): {
        "ings": ["lamb", "basmati rice", "tomato", "onion", "cardamom", "cinnamon", "cumin", "clove"],
        "veg": 0, "base": 1, "meat_bit": 1 << 6, "prot_bit": 1 << 3,
    },
    ("by", "belarusian kolduny"): {
        "ings": ["potato", "ground beef", "onion", "egg", "flour", "sour cream", "black pepper"],
        "veg": 0, "base": 1, "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    ("by", "casserole dranik"): {
        "ings": ["potato", "pork", "mushroom", "onion", "sour cream", "butter", "garlic", "dill"],
        "veg": 0, "base": 2, "meat_bit": 1 << 8, "prot_bit": 1 << 4,
    },
    ("gl", "greenlandic cake"): {
        "rename": "Greenlandic Crowberry Tart",
        "blurb": "Traditional Greenlandic Arctic berry tart baked in a buttery crust with wild berries, sugar, and vanilla.",
        "ings": ["blueberry", "flour", "butter", "sugar", "egg", "vanilla", "heavy cream"],
        "veg": 1, "base": 7, "course": 3, "fmt": 15, "cat": 14, "arch": 20, "lin": 32, "lane": 5, "mins": 45,
        "quality": 6,
    },
    ("gp", "christopher stew"): {
        "rename": "Bokit (Guadeloupean Fried Dough Sandwich)",
        "blurb": "Crispy Guadeloupean golden fried dough pocket stuffed with spiced shredded chicken, avocado, and lime.",
        "ings": ["flour", "baking powder", "chicken", "lettuce", "tomato", "avocado", "lime", "habanero"],
        "veg": 0, "base": 0, "course": 0, "fmt": 4, "cat": 7, "arch": 19, "lin": 22, "lane": 3, "mins": 30,
        "meat_bit": 1 << 0, "prot_bit": 1 << 0, "quality": 8,
    },
    ("gu", "coconut latiya"): {
        "rename": "Kelaguen Mannok (Chamorro Lime Chicken)",
        "blurb": "Chamorro grilled minced chicken tossed fresh with grated coconut, bright lemon, scallions, and fiery chili.",
        "ings": ["chicken", "lemon", "coconut", "scallion", "habanero", "onion"],
        "veg": 0, "base": 0, "course": 2, "fmt": 11, "cat": 11, "arch": 13, "lin": 28, "lane": 0, "mins": 20,
        "meat_bit": 1 << 0, "prot_bit": 1 << 0, "flav": [110, 145, 220, 180, 145, 50], "quality": 8,
    },
    ("gu", "guamanian chicken estufao"): {
        "ings": ["chicken", "soy sauce", "vinegar", "garlic", "onion", "bay leaf", "black pepper"],
        "veg": 0, "base": 0, "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    ("gu", "chamorro bistek"): {
        "ings": ["beef", "soy sauce", "lemon", "onion", "garlic", "butter", "black pepper"],
        "veg": 0, "base": 1, "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    ("mv", "masroshi"): {
        "ings": ["flour", "tuna", "coconut", "curry leaf", "ginger", "chili", "lime", "vegetable oil"],
        "veg": 0, "base": 3, "meat_bit": 1 << 13, "prot_bit": 1 << 5,
    },
    ("mv", "mas huni"): {
        "ings": ["tuna", "coconut", "red onion", "lime", "habanero", "curry leaf"],
        "veg": 0, "base": 3, "meat_bit": 1 << 13, "prot_bit": 1 << 5,
    },
    ("rw", "ibihaza (rwandan pumpkin & bean stew)"): {
        "ings": ["pumpkin", "kidney bean", "onion", "peanut", "tomato", "vegetable oil"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 1 << 9,
    },
    ("rw", "ibiharage (rwandan braised red kidney beans)"): {
        "ings": ["kidney bean", "garlic", "bell pepper", "tomato paste", "chili", "olive oil"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 1 << 9,
    },
    ("sm", "chicken soup with passatelli"): {
        "rename": "Bustrengo (San Marino Honey Apple Cake)",
        "blurb": "Traditional Sammarinese rustic baked cornmeal cake studded with apple, dried fig, raisin, honey, and lemon.",
        "ings": ["cornmeal", "flour", "apple", "fig", "raisin", "honey", "lemon", "olive oil", "egg"],
        "veg": 1, "base": 7, "course": 3, "fmt": 15, "cat": 14, "arch": 20, "lin": 38, "lane": 5, "mins": 50,
        "meat_bit": 0, "prot_bit": 0, "flav": [140, 10, 50, 40, 120, 200], "quality": 9,
    },
    ("to", "kapisi pulu"): {
        "ings": ["cabbage", "corned beef", "onion", "tomato", "coconut milk", "garlic", "ginger"],
        "veg": 0, "base": 1, "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    ("to", "lu pulu"): {
        "ings": ["taro", "corned beef", "coconut milk", "onion", "lime"],
        "veg": 0, "base": 1, "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
}

# Supplementary authentic African dishes for ultra-thin countries whose harvest yields < 12 mapped 4-ing dishes
SUPPLEMENTAL_AFRICA_DISHES: dict[str, list[dict[str, Any]]] = {
    "na": [
        {"name": "Mahangu Porridge with Sour Milk", "blurb": "Traditional Namibian pearl millet porridge simmered creamy and served with tangy cultured milk.", "ings": ["millet", "milk", "yogurt", "butter", "sugar"]},
        {"name": "Namibian Braaied Lamb Chops", "blurb": "Flame-grilled Namibian Karoo lamb chops seasoned with coriander spice, garlic, rosemary, and lemon.", "ings": ["lamb", "coriander spice", "garlic", "rosemary", "lemon", "olive oil"]},
        {"name": "Matangara (Namibian Spiced Tripe Stew)", "blurb": "Savory Namibian slow-braised beef and tripe stew simmered with onion, tomato, curry powder, and chili.", "ings": ["beef", "onion", "tomato", "curry powder", "garlic", "chili", "potato"]},
        {"name": "Brötchen with Smoked Springbok", "blurb": "Crisp Windhoek-style bread roll layered with cured venison, butter, mustard, and pickled cucumber.", "ings": ["bread", "venison", "butter", "dijon mustard", "pickle", "red onion"]},
        {"name": "Namibian Mieliepap and Chakalaka", "blurb": "Fluffy white cornmeal pap paired with spicy tomato, bean, carrot, and bell pepper relish.", "ings": ["white cornmeal", "kidney bean", "tomato", "carrot", "bell pepper", "curry powder", "onion"]},
        {"name": "Vetkoek with Spiced Mince", "blurb": "Golden deep-fried Namibian yeast dough stuffed with fragrant curried ground beef, onion, and tomato.", "ings": ["flour", "yeast", "ground beef", "curry powder", "onion", "tomato", "vegetable oil"]},
    ],
    "zm": [
        {"name": "Nshima with Ifisashi Peanut Greens", "blurb": "Zambian white cornmeal nshima served with tender greens slow-simmered in roasted peanut and tomato sauce.", "ings": ["white cornmeal", "spinach", "peanut", "tomato", "onion", "vegetable oil"]},
        {"name": "Kapenta (Crispy Fried Lake Tanganyika Fish)", "blurb": "Crunchy pan-fried Zambian small dried fish tossed with sautéed onions, ripe tomatoes, and chili.", "ings": ["dried fish", "tomato", "onion", "garlic", "vegetable oil", "chili"]},
        {"name": "Chikanda (Zambian Spiced Peanut Loaf)", "blurb": "Savory Bemba baked peanut and tuber cake seasoned with baking soda, bird's-eye chili, and warm spices.", "ings": ["peanut", "potato", "baking soda", "chili", "onion", "garlic"]},
        {"name": "Zambian Kalembula (Sweet Potato Leaves)", "blurb": "Tender braised sweet potato greens cooked with crushed groundnuts, ripe tomato, and sweet onion.", "ings": ["spinach", "sweet potato", "peanut", "tomato", "onion", "vegetable oil"]},
        {"name": "Delele (Zambian Braised Okra)", "blurb": "Silky Zambian okra simmered with ripe tomato, onion, and a pinch of baking soda for classic texture.", "ings": ["okra", "tomato", "onion", "baking soda", "vegetable oil", "chili"]},
        {"name": "Zambian Village Chicken Stew", "blurb": "Slow-simmered Zambian free-range chicken stew rich with tomato, onion, garlic, curry powder, and greens.", "ings": ["chicken", "tomato", "onion", "garlic", "curry powder", "vegetable oil", "carrot"]},
        {"name": "Vitumbuwa (Zambian Sweet Fried Dough Balls)", "blurb": "Pillowy golden Lusaka street-market sweet yeast fritters crisp outside and tender inside.", "ings": ["flour", "yeast", "sugar", "milk", "vanilla", "vegetable oil"]},
    ],
    "mw": [
        {"name": "Chambo in Tomato Peanut Gravy", "blurb": "Lake Malawi tilapia simmered gently in rich tomato, roasted groundnut, onion, and bright lemon sauce.", "ings": ["white fish", "tomato", "peanut", "onion", "lemon", "garlic", "vegetable oil"]},
        {"name": "Mkhwani (Malawian Pumpkin Leaves in Peanut Sauce)", "blurb": "Tender pumpkin greens simmered creamy with pounded peanuts, sweet tomato, and sautéed onion.", "ings": ["pumpkin", "spinach", "peanut", "tomato", "onion", "vegetable oil"]},
        {"name": "Mandasi (Malawian Spiced Doughnuts)", "blurb": "Fluffy golden Malawian fried dough triangles lightly scented with cardamom, coconut milk, and sugar.", "ings": ["flour", "coconut milk", "sugar", "cardamom", "yeast", "vegetable oil"]},
        {"name": "Kachumbari Malawian Tomato Salad", "blurb": "Bright Malawian side salad of diced tomato, crisp red onion, green chili, cilantro, and fresh lime.", "ings": ["tomato", "red onion", "green chili", "cilantro", "lime"]},
        {"name": "Malawian Nyemba (Cowpea Stew)", "blurb": "Hearty Malawian black-eyed pea stew slow-cooked with sweet onion, ripe tomato, garlic, and paprika.", "ings": ["black-eyed peas", "tomato", "onion", "garlic", "paprika", "vegetable oil"]},
        {"name": "Zitumbuwa (Malawian Banana Fritters)", "blurb": "Crisp sweet Malawian mashed banana and cornmeal fritters fried golden with cinnamon and brown sugar.", "ings": ["banana", "cornmeal", "flour", "brown sugar", "cinnamon", "vegetable oil"]},
    ],
    "bi": [
        {"name": "Boko Boko (Burundian Spiced Wheat and Chicken)", "blurb": "Velvety Burundian slow-cooked cracked wheat and tender chicken flavored with cumin, turmeric, and ghee.", "ings": ["bulgur", "chicken", "ghee", "onion", "turmeric", "cumin", "garlic"]},
        {"name": "Burundian Brochettes de Chèvre", "blurb": "Charcoal-grilled Burundian goat skewers brushed with garlic, lime, ginger, and fiery pili-pili chili.", "ings": ["goat", "garlic", "ginger", "lime", "chili", "onion", "vegetable oil"]},
        {"name": "Isombe (Burundian Cassava Leaf Stew)", "blurb": "Rich Burundian pounded cassava leaves simmered with palm oil, peanut paste, leek, and eggplant.", "ings": ["cassava", "spinach", "palm oil", "peanut butter", "eggplant", "onion", "garlic"]},
        {"name": "Ndagala (Crispy Lake Tanganyika Whitebait)", "blurb": "Crisp fried Lake Tanganyika small fish tossed with sautéed onions, bright lime, garlic, and chili.", "ings": ["dried fish", "onion", "lime", "garlic", "chili", "vegetable oil"]},
        {"name": "Burundian Umuceri (Spiced Coconut Rice)", "blurb": "Fragrant Burundian rice simmered with coconut milk, sweet onion, cardamom, and caramelized carrots.", "ings": ["rice", "coconut milk", "onion", "carrot", "cardamom", "vegetable oil"]},
        {"name": "Ubugali with Beef Tomato Sauce", "blurb": "Warm Burundian cassava-maize ugali served alongside rich braised beef, tomato, and bell pepper stew.", "ings": ["white cornmeal", "beef", "tomato", "bell pepper", "onion", "garlic", "vegetable oil"]},
        {"name": "Renga-Renga (Burundian Amaranth Peanut Greens)", "blurb": "Tender Burundian leafy amaranth sautéed with toasted crushed peanuts, sweet onion, and ripe tomato.", "ings": ["spinach", "peanut", "tomato", "onion", "garlic", "vegetable oil"]},
        {"name": "Imyumbati (Burundian Steamed Cassava with Chili)", "blurb": "Soft boiled Burundian cassava pieces served warm with fiery tomato, lime, and garlic chili oil.", "ings": ["cassava", "tomato", "lime", "garlic", "chili", "onion", "vegetable oil"]},
    ],
    "td": [
        {"name": "Daraba (Chadian Okra and Peanut Stew)", "blurb": "Classic Chadian stew of tender okra, sweet potato, greens, and creamy peanut butter in palm oil.", "ings": ["okra", "sweet potato", "spinach", "peanut butter", "tomato", "onion", "palm oil"]},
        {"name": "Boule (Chadian Millet Porridge with Beef Sauce)", "blurb": "Hearty Chadian millet boule served with slow-simmered beef, okra, garlic, and dried tomato sauce.", "ings": ["millet", "beef", "okra", "tomato", "onion", "garlic", "chili"]},
        {"name": "Jarret de Boeuf Tchadien", "blurb": "Slow-braised Chadian beef shin simmered until fall-apart tender with sweet potato, carrot, and cumin.", "ings": ["beef", "sweet potato", "carrot", "onion", "tomato paste", "cumin", "garlic"]},
        {"name": "Kisra Chadian Fermented Flatbread", "blurb": "Tangy thin sorghum flatbread cooked on a hot griddle to scoop up savory Chadian stews.", "ings": ["sorghum", "flour", "yeast", "vegetable oil"]},
        {"name": "Chadian Fish in Peanut Tomato Sauce", "blurb": "Lake Chad river fish braised in velvety groundnut, ripe tomato, onion, garlic, and bright lime.", "ings": ["white fish", "peanut butter", "tomato", "onion", "garlic", "lime", "chili"]},
        {"name": "Aiysh (Chadian Millet and Okra Bowl)", "blurb": "Comforting Chadian millet porridge paired with spiced okra, onion, coriander, and tender lamb.", "ings": ["millet", "lamb", "okra", "onion", "coriander spice", "garlic", "tomato"]},
        {"name": "Mouloukhia Tchadienne (Chadian Jute Leaf Beef Stew)", "blurb": "Silky N'Djamena stew of braised beef and leafy greens simmered with garlic, coriander, and tomato.", "ings": ["beef", "spinach", "garlic", "coriander spice", "onion", "tomato", "vegetable oil"]},
        {"name": "Brochettes de Mouton de N'Djamena", "blurb": "Charcoal-grilled Chadian spiced mutton skewers rubbed with roasted peanut dust, ginger, and chili.", "ings": ["lamb", "peanut", "ginger", "garlic", "chili", "onion", "vegetable oil"]},
        {"name": "Beignets de Mil Tchadiens", "blurb": "Golden crisp Chadian sweet millet-flour fritters lightly scented with vanilla, nutmeg, and sugar.", "ings": ["millet", "flour", "sugar", "yeast", "vanilla", "nutmeg", "vegetable oil"]},
    ],
    "sz": [
        {"name": "Emasi (Swazi Maize Meal with Cultured Milk)", "blurb": "Comforting Eswatini steamed cornmeal crumbled with tangy cultured milk and a pat of melted butter.", "ings": ["white cornmeal", "yogurt", "milk", "butter"]},
        {"name": "Siphuphe Setindlubu (Swazi Bambara Bean Mash)", "blurb": "Earthy Eswatini slow-simmered legume mash folded with roasted peanuts, onion, and warm butter.", "ings": ["black-eyed peas", "peanut", "onion", "butter", "garlic"]},
        {"name": "Sidvudvu (Swazi Pumpkin and Maize Porridge)", "blurb": "Velvety golden Eswatini mash of sweet roasted pumpkin folded into warm cornmeal and butter.", "ings": ["pumpkin", "cornmeal", "butter", "brown sugar", "milk"]},
        {"name": "Tinkhobe (Swazi Boiled Corn and Beans)", "blurb": "Wholesome Eswatini one-pot dish of whole corn kernels and kidney beans simmered with onion and oil.", "ings": ["corn", "kidney bean", "onion", "tomato", "vegetable oil"]},
        {"name": "Swazi Braai Beef with Peri-Peri", "blurb": "Flame-charred Eswatini beef strips glazed with garlic, lemon, smoked paprika, and fiery chili.", "ings": ["beef", "lemon", "garlic", "smoked paprika", "chili", "olive oil"]},
        {"name": "Umbidvo with Groundnuts", "blurb": "Savory Eswatini braised wild greens folded with toasted crushed peanuts, ripe tomato, and onion.", "ings": ["kale", "peanut", "tomato", "onion", "garlic", "vegetable oil"]},
    ],
    "ls": [
        {"name": "Chakalaka and Papa (Lesotho)", "blurb": "Fluffy Basotho maize porridge topped with fiery spiced bean, carrot, cabbage, and curry relish.", "ings": ["white cornmeal", "kidney bean", "carrot", "cabbage", "curry powder", "tomato", "onion"]},
        {"name": "Likahare (Basotho Spiced Lamb Stew)", "blurb": "Hearty highland Lesotho lamb stew slow-simmered with cabbage, potato, onion, thyme, and garlic.", "ings": ["lamb", "cabbage", "potato", "onion", "garlic", "thyme", "carrot"]},
        {"name": "Makoenya (Basotho Golden Fried Bread)", "blurb": "Fluffy deep-fried Basotho yeast dough buns crisp outside and tender inside, enjoyed warm.", "ings": ["flour", "yeast", "sugar", "milk", "vegetable oil"]},
        {"name": "Likhobe (Basotho Sorghum and Pea Medley)", "blurb": "Rustic highland Lesotho pot of whole sorghum grains simmered with split peas, onion, and butter.", "ings": ["sorghum", "peas", "onion", "butter", "carrot"]},
        {"name": "Maluti Mountain Trout", "blurb": "Pan-seared Lesotho highland trout finished with brown butter, fresh lemon, garlic, and parsley.", "ings": ["trout", "butter", "lemon", "garlic", "parsley", "black pepper"]},
        {"name": "Basotho Braised Pumpkin and Beans", "blurb": "Sweet highland pumpkin slow-cooked with tender kidney beans, caramelized onion, and warm spices.", "ings": ["pumpkin", "kidney bean", "onion", "garlic", "paprika", "vegetable oil"]},
    ],
    "sc": [
        {"name": "Ladob Bannann (Seychellois Sweet Plantain)", "blurb": "Silky Seychellois dessert of ripe plantain simmered in coconut milk, nutmeg, vanilla, and brown sugar.", "ings": ["plantain", "coconut milk", "brown sugar", "nutmeg", "vanilla"]},
        {"name": "Salade de Palmiste (Seychellois Millionaire Salad)", "blurb": "Crisp tropical Seychellois salad of hearts of palm, mango, red onion, lime, and chili vinaigrette.", "ings": ["mango", "red onion", "lime", "olive oil", "chili", "cilantro"]},
        {"name": "Kat-Kat Banann (Seychellois Fish and Plantain)", "blurb": "Comforting Seychellois stew of salted white fish and green plantain braised in rich coconut milk.", "ings": ["white fish", "plantain", "coconut milk", "onion", "garlic", "thyme", "chili"]},
        {"name": "Daube de Poulet Seychelloise", "blurb": "Fragrant Seychellois chicken curry simmered with cinnamon, curry leaf, coconut milk, and sweet potato.", "ings": ["chicken", "coconut milk", "sweet potato", "curry leaf", "cinnamon", "garlic", "onion"]},
        {"name": "Satini Requin (Seychellois Spiced Fish Chutney)", "blurb": "Zesty Seychellois shredded poached fish tossed with turmeric, bilimbi lime, fried onion, and chili.", "ings": ["white fish", "turmeric", "lime", "onion", "chili", "garlic", "vegetable oil"]},
        {"name": "Bred Mouroum (Seychellois Moringa Soup)", "blurb": "Light aromatic Seychellois leafy green broth simmered with garlic, ginger, onion, and black pepper.", "ings": ["spinach", "garlic", "ginger", "onion", "vegetable oil", "black pepper"]},
    ],
    "km": [
        {"name": "Langouste à la Vanille (Comorian Vanilla Lobster)", "blurb": "Signature Comorian butter-poached lobster bathed in velvety Madagascar vanilla, lime, and cream sauce.", "ings": ["lobster", "vanilla", "butter", "heavy cream", "lime", "shallot"]},
        {"name": "Mkatra Foutra (Comorian Sesame Flatbread)", "blurb": "Flaky Comorian skillet flatbread layered with ghee, toasted sesame seeds, and warm cardamom.", "ings": ["flour", "ghee", "sesame seed", "cardamom", "milk", "yeast"]},
        {"name": "Pilao Comorien (Comorian Spiced Beef Rice)", "blurb": "Fragrant Indian Ocean basmati pilaf simmered with tender beef, cloves, cinnamon, cardamom, and potato.", "ings": ["beef", "basmati rice", "clove", "cinnamon", "cardamom", "potato", "onion", "garlic"]},
        {"name": "Mtsolola (Comorian Fish and Plantain Stew)", "blurb": "Island stew of reef fish, green plantain, and cassava simmered gently in rich coconut milk and lime.", "ings": ["white fish", "plantain", "cassava", "coconut milk", "tomato", "onion", "lime"]},
        {"name": "Poutou (Comorian Fiery Chili Relish)", "blurb": "Bright Comorian table condiment pounding red chilies, garlic, tomato, and tangy lime juice.", "ings": ["red chili", "tomato", "garlic", "lime", "onion"]},
        {"name": "Mkatra Siniya (Comorian Coconut Sponge Cake)", "blurb": "Soft baked Comorian rice-flour cake scented with creamy coconut milk, cardamom, and toasted sesame.", "ings": ["rice flour", "coconut milk", "sugar", "cardamom", "yeast", "sesame seed"]},
        {"name": "Mataba (Comorian Cassava Leaf Coconut Stew)", "blurb": "Velvety Comorian pounded cassava greens slow-cooked with coconut milk, smoked fish, onion, and garlic.", "ings": ["cassava", "spinach", "coconut milk", "smoked fish", "onion", "garlic", "chili"]},
        {"name": "Poulet au Coco Comorien", "blurb": "Fragrant Moroni braised chicken simmered in rich coconut milk with turmeric, ginger, lime, and tomato.", "ings": ["chicken", "coconut milk", "turmeric", "ginger", "lime", "tomato", "onion"]},
        {"name": "Bananas au Lait de Coco (Comorian Sweet Coconut Bananas)", "blurb": "Warm Comorian sweet ripe bananas poached gently in vanilla-and-cardamom coconut milk.", "ings": ["banana", "coconut milk", "brown sugar", "vanilla", "cardamom"]},
    ],
    "st": [
        {"name": "Cachupa Santomense", "blurb": "Hearty São Toméan slow-cooked hominy corn and bean stew enriched with pork, cassava, and bay leaf.", "ings": ["corn", "kidney bean", "pork", "cassava", "onion", "garlic", "bay leaf"]},
        {"name": "Peixe Grelhado com Banana Pão", "blurb": "Char-grilled São Toméan reef fish glazed with lime and chili alongside roasted breadfruit and plantain.", "ings": ["white fish", "plantain", "lime", "garlic", "chili", "olive oil"]},
        {"name": "Arroz Doce de Coco Santomense", "blurb": "Creamy São Toméan coconut rice pudding simmered with cinnamon stick, lemon peel, and sweet milk.", "ings": ["rice", "coconut milk", "milk", "sugar", "cinnamon", "lemon"]},
        {"name": "Molho no Fogo (São Toméan Smoked Fish Stew)", "blurb": "Smoky São Toméan stew of dried fish, palm oil, sweet onion, okra, tomato, and habanero chili.", "ings": ["smoked fish", "palm oil", "okra", "tomato", "onion", "habanero", "garlic"]},
        {"name": "Feijoada à Moda de São Tomé", "blurb": "Rich São Toméan bean stew slow-simmered with pork, sausage, palm oil, garlic, and fragrant greens.", "ings": ["black bean", "pork", "sausage", "palm oil", "onion", "garlic", "kale"]},
        {"name": "Angu de Banana (São Toméan Plantain Mash)", "blurb": "Velvety whipped green plantain mash drizzled with fragrant garlic-infused palm oil and lime.", "ings": ["plantain", "palm oil", "garlic", "onion", "lime"]},
        {"name": "Blá-Blá de Fruta-Pão (São Toméan Breadfruit Stew)", "blurb": "Savory São Toméan roasted breadfruit simmered with coconut milk, onion, tomato, garlic, and bay leaf.", "ings": ["breadfruit", "coconut milk", "tomato", "onion", "garlic", "bay leaf", "chili"]},
        {"name": "Mussá de Peixe (São Toméan Spiced Fish Soup)", "blurb": "Fragrant São Toméan coastal fish broth simmered with sweet potato, okra, lime, and malagueta chili.", "ings": ["white fish", "sweet potato", "okra", "lime", "tomato", "garlic", "chili"]},
    ],
    "dj": [
        {"name": "Fah-Fah (Djiboutian Spiced Goat Soup)", "blurb": "Aromatic Djiboutian spiced goat and vegetable soup scented with green chili, coriander, garlic, and lime.", "ings": ["goat", "potato", "carrot", "onion", "garlic", "green chili", "cilantro", "lime"]},
        {"name": "Yemeni-Djiboutian Grilled Fish (Mofa)", "blurb": "Clay-oven charred Red Sea fish rubbed with cumin, turmeric, garlic, and bright lime juice.", "ings": ["white fish", "cumin", "turmeric", "garlic", "lime", "onion", "olive oil"]},
        {"name": "Xalwo (Djiboutian Spiced Halva)", "blurb": "Glossy festive Djiboutian confection of caramelized sugar, ghee, cardamom, nutmeg, and toasted peanuts.", "ings": ["sugar", "ghee", "cornstarch", "cardamom", "nutmeg", "peanut"]},
        {"name": "Sambusa Djiboutienne", "blurb": "Crisp golden pastry triangles stuffed with spiced minced beef, leek, cumin, and green chili.", "ings": ["flour", "ground beef", "onion", "cumin", "garlic", "green chili", "vegetable oil"]},
        {"name": "Bariis Iskukaris Djiboutien", "blurb": "Fragrant Djiboutian spiced basmati rice layered with raisins, caramelized onions, cinnamon, and cardamom.", "ings": ["basmati rice", "onion", "raisin", "cinnamon", "cardamom", "cumin", "ghee"]},
        {"name": "Maraqa (Djiboutian Spiced Vegetable Stew)", "blurb": "Warming Djiboutian stew of potato, carrot, tomato, and chickpea seasoned with fragrant xawaash spices.", "ings": ["potato", "carrot", "chickpea", "tomato", "onion", "cumin", "coriander spice", "turmeric"]},
        {"name": "Suqaar Djiboutien (Spiced Sautéed Beef)", "blurb": "Quick-seared Djiboutian diced beef tossed with bell pepper, sweet onion, cumin, turmeric, and cilantro.", "ings": ["beef", "bell pepper", "onion", "garlic", "cumin", "turmeric", "cilantro"]},
        {"name": "Maraq Digaag (Djiboutian Spiced Chicken Stew)", "blurb": "Fragrant Djiboutian braised chicken stew simmered with potato, carrot, cardamom, cinnamon, and tomato.", "ings": ["chicken", "potato", "carrot", "tomato", "onion", "cardamom", "cinnamon"]},
        {"name": "Malawah (Djiboutian Sweet Cardamom Crepe)", "blurb": "Tender golden Djiboutian skillet pancake lightly perfumed with cardamom, ghee, honey, and sugar.", "ings": ["flour", "egg", "milk", "sugar", "cardamom", "ghee", "honey"]},
    ],
    "ga": [
        {"name": "Brochettes de Capitaine (Gabonese Fish Skewers)", "blurb": "Char-grilled Gabonese river fish skewers marinated with lime, garlic, ginger, and fiery chili.", "ings": ["white fish", "lime", "garlic", "ginger", "chili", "onion", "vegetable oil"]},
        {"name": "Beignets de Banane Gabonaise", "blurb": "Fluffy golden Gabonese ripe banana fritters scented with nutmeg, vanilla, and dusted sugar.", "ings": ["banana", "flour", "sugar", "nutmeg", "vanilla", "egg", "vegetable oil"]},
        {"name": "Sanglier au Nyembwé (Gabonese Pork Palm Stew)", "blurb": "Rich Gabonese slow-braised pork simmered in velvety palm nut sauce with garlic, onion, and habanero.", "ings": ["pork", "palm oil", "onion", "garlic", "habanero", "tomato"]},
        {"name": "Feuilles de Manioc à l'Arachide", "blurb": "Silky Gabonese cassava leaves braised with roasted peanut paste, onion, chili, and smoked fish.", "ings": ["cassava", "spinach", "peanut butter", "smoked fish", "onion", "chili", "palm oil"]},
        {"name": "Ragoût d'Igname Gabonais", "blurb": "Comforting Gabonese yam and beef stew simmered with ripe tomato, bell pepper, thyme, and garlic.", "ings": ["yam", "beef", "tomato", "bell pepper", "onion", "garlic", "thyme"]},
        {"name": "Bananes Plantains Frites au Piment", "blurb": "Caramelized crispy fried sweet plantain slices served with fiery Gabonese onion-chili relish.", "ings": ["plantain", "onion", "habanero", "tomato", "lime", "vegetable oil"]},
    ],
    "cf": [
        {"name": "Maboké de Poulet (Leaf-Steamed Chicken)", "blurb": "Aromatic Central African chicken steamed tender with ripe tomato, onion, garlic, lemon, and chili.", "ings": ["chicken", "tomato", "onion", "garlic", "lemon", "chili", "vegetable oil"]},
        {"name": "Sauce Gombo Centrafricaine", "blurb": "Silky Central African okra stew slow-simmered with beef, palm oil, onion, tomato, and habanero.", "ings": ["okra", "beef", "palm oil", "onion", "tomato", "habanero", "garlic"]},
        {"name": "Makara (Bangui Fried Dough Beignets)", "blurb": "Crisp golden Central African street-market sweet dough fritters lightly perfumed with vanilla and nutmeg.", "ings": ["flour", "sugar", "yeast", "vanilla", "nutmeg", "vegetable oil"]},
        {"name": "Fufu de Manioc avec Sauce Arachide", "blurb": "Smooth Central African cassava fufu paired with creamy spiced peanut butter and tomato stew.", "ings": ["cassava", "peanut butter", "tomato", "onion", "garlic", "chili"]},
        {"name": "Ragoût de Haricots à l'Huile de Palme", "blurb": "Hearty Central African red bean stew enriched with red palm oil, sweet onion, garlic, and ginger.", "ings": ["kidney bean", "palm oil", "onion", "garlic", "ginger", "tomato"]},
        {"name": "Capitaine Grillé de l'Oubangui", "blurb": "Whole Oubangui River fish flame-grilled with bright lime, crushed garlic, ginger, and hot pepper.", "ings": ["white fish", "lime", "garlic", "ginger", "chili", "onion", "vegetable oil"]},
    ],
    "ss": [
        {"name": "Kisra with Molokhia Stew", "blurb": "South Sudanese thin sorghum flatbread served alongside silky garlic-and-coriander jute leaf beef stew.", "ings": ["sorghum", "beef", "spinach", "garlic", "coriander spice", "onion", "tomato"]},
        {"name": "Kajaik (South Sudanese Dried Fish Stew)", "blurb": "Rich Nile River dried fish stew slow-simmered with onion, ripe tomato, peanut paste, and okra.", "ings": ["dried fish", "okra", "peanut butter", "tomato", "onion", "garlic"]},
        {"name": "Ful Sudani (South Sudanese Spiced Fava Beans)", "blurb": "Warm mashed fava beans dressed with sesame oil, cumin, diced tomato, red onion, and bright lemon.", "ings": ["fava bean", "sesame oil", "cumin", "tomato", "red onion", "lemon", "garlic"]},
        {"name": "Wala-Wala (South Sudanese Millet Porridge)", "blurb": "Wholesome South Sudanese millet porridge served with braised lamb, onion, and spiced tomato gravy.", "ings": ["millet", "lamb", "tomato", "onion", "garlic", "cumin", "vegetable oil"]},
        {"name": "Tamia (South Sudanese Chickpea Fritters)", "blurb": "Crisp golden spiced chickpea and herb fritters fried crunchy with garlic, cumin, and sesame.", "ings": ["chickpea", "onion", "garlic", "cilantro", "cumin", "sesame seed", "vegetable oil"]},
        {"name": "Kombo (South Sudanese Peanut Spinach Stew)", "blurb": "Creamy South Sudanese greens slow-cooked with roasted peanut butter, tomato, onion, and warm spices.", "ings": ["spinach", "peanut butter", "tomato", "onion", "garlic", "vegetable oil"]},
        {"name": "Shayaa (South Sudanese Spiced Grilled Lamb)", "blurb": "Charcoal-seared Juba spiced lamb strips seasoned with garlic, cumin, coriander spice, onion, and lemon.", "ings": ["lamb", "garlic", "cumin", "coriander spice", "onion", "lemon", "vegetable oil"]},
        {"name": "Bamia Juba (South Sudanese Okra & Beef Stew)", "blurb": "Rich South Sudanese slow-cooked okra and beef stew simmered with ripe tomato, garlic, and coriander.", "ings": ["okra", "beef", "tomato", "onion", "garlic", "coriander spice", "vegetable oil"]},
        {"name": "South Sudanese Cardamom Mandazi", "blurb": "Pillowy golden fried South Sudanese sweet dough triangles scented with coconut milk and cardamom.", "ings": ["flour", "coconut milk", "sugar", "cardamom", "yeast", "vegetable oil"]},
    ],
    "gw": [
        {"name": "Peixe Assado à Moda de Bissau", "blurb": "Char-grilled Guinea-Bissauan sea bream basted with crushed garlic, fiery malagueta chili, lime, and olive oil.", "ings": ["white fish", "lime", "garlic", "red chili", "onion", "olive oil"]},
        {"name": "Caldo Branco de Peixe (Bissau Lime Fish Broth)", "blurb": "Fragrant Guinea-Bissauan clear fish stew simmered with tart lime juice, sweet potato, onion, and chili.", "ings": ["white fish", "lime", "sweet potato", "onion", "tomato", "garlic", "chili"]},
        {"name": "Bolo de Caju da Guiné-Bissau", "blurb": "Moist baked Guinea-Bissauan cashew nut cake lightly scented with lime zest, cinnamon, and golden sugar.", "ings": ["cashew", "flour", "sugar", "butter", "egg", "lime", "cinnamon"]},
        {"name": "Arroz de Marisco de Bubaque", "blurb": "Coastal Bijagós Islands seafood rice simmered with shrimp, clams, ripe tomato, garlic, and bay leaf.", "ings": ["rice", "shrimp", "clam", "tomato", "onion", "garlic", "bay leaf", "olive oil"]},
        {"name": "Mancarra de Porco (Guinea-Bissau Pork Peanut Stew)", "blurb": "Savory Guinea-Bissauan braised pork simmered creamy with roasted peanuts, onion, tomato, and lime.", "ings": ["pork", "peanut butter", "tomato", "onion", "garlic", "lime", "chili"]},
    ],
    "mr": [
        {"name": "Yassa au Poulet Mauritanien", "blurb": "Mauritanian marinated chicken simmered with caramelized onions, Dijon mustard, bright lemon, and green olives.", "ings": ["chicken", "onion", "lemon", "dijon mustard", "olive", "garlic", "habanero"]},
        {"name": "Thieboudienne Mauritanien", "blurb": "Coastal Mauritanian stuffed sea fish braised over tomato rice with cassava, cabbage, carrot, and tamarind.", "ings": ["white fish", "rice", "tomato paste", "cassava", "cabbage", "carrot", "tamarind", "garlic"]},
        {"name": "Harira Mauritanienne", "blurb": "Comforting Mauritanian lentil and chickpea soup spiced with ginger, cumin, tomato, cilantro, and lemon.", "ings": ["lentil", "chickpea", "tomato", "onion", "ginger", "cumin", "cilantro", "lemon"]},
        {"name": "Mafé de Boeuf Mauritanien", "blurb": "Rich Mauritanian beef stew slow-simmered in velvety peanut butter sauce with sweet potato and okra.", "ings": ["beef", "peanut butter", "sweet potato", "okra", "tomato", "onion", "garlic"]},
        {"name": "Couscous Chameau et Légumes (Mauritanian Camel Couscous)", "blurb": "Steamed Mauritanian millet couscous topped with spiced braised meat, pumpkin, carrot, and caramelized onion.", "ings": ["couscous", "beef", "pumpkin", "carrot", "onion", "cumin", "cinnamon"]},
        {"name": "Hakko (Mauritanian Bean Leaf Couscous)", "blurb": "Traditional Mauritanian couscous folded with savory dried bean greens, onion, garlic, and spiced butter.", "ings": ["couscous", "spinach", "kidney bean", "onion", "garlic", "butter", "chili"]},
        {"name": "Chakchouka Mauritanienne", "blurb": "Simmered Mauritanian spiced tomato and roasted bell pepper skillet topped with gently poached eggs.", "ings": ["egg", "tomato", "bell pepper", "onion", "garlic", "cumin", "olive oil"]},
        {"name": "Pastels au Thon Mauritaniens", "blurb": "Crisp golden Mauritanian fried pastry pockets stuffed with spiced tuna, parsley, garlic, and tomato.", "ings": ["flour", "tuna", "tomato", "onion", "parsley", "garlic", "vegetable oil"]},
    ],
    "bf": [
        {"name": "Tô with Sauce Gombo (Burkinabé Millet Paste)", "blurb": "Soft Burkinabé sorghum-millet tô served alongside silky okra, dried fish, tomato, and dawadawa stew.", "ings": ["millet", "okra", "dried fish", "tomato", "onion", "garlic", "palm oil"]},
        {"name": "Poulet Bicyclette (Ouagadougou Charred Chicken)", "blurb": "Signature Burkinabé charcoal-grilled free-range chicken rubbed with garlic, ginger, lime, and chili.", "ings": ["chicken", "lime", "garlic", "ginger", "chili", "onion", "vegetable oil"]},
        {"name": "Ragout d'Igname Burkinabé", "blurb": "Hearty Burkinabé braised yam stew simmered with tender beef, ripe tomato, bell pepper, and thyme.", "ings": ["yam", "beef", "tomato", "bell pepper", "onion", "garlic", "thyme"]},
        {"name": "Dégué (Burkinabé Millet and Yogurt)", "blurb": "Chilled Burkinabé sweet pearl millet couscous folded into creamy vanilla yogurt with nutmeg.", "ings": ["millet", "yogurt", "sugar", "vanilla", "nutmeg", "milk"]},
        {"name": "Gonré (Burkinabé Steamed Bean Cakes)", "blurb": "Steamed Burkinabé black-eyed pea and leafy green parcels dressed with chili oil and caramelized onions.", "ings": ["black-eyed peas", "spinach", "onion", "garlic", "chili", "vegetable oil"]},
        {"name": "Brochettes de Boeuf de Bobo-Dioulasso", "blurb": "Smoky street-grilled Burkinabé beef skewers dusted with roasted peanut spice, ginger, and cayenne.", "ings": ["beef", "peanut", "ginger", "cayenne pepper", "onion", "garlic", "vegetable oil"]},
        {"name": "Sauce Arachide Burkinabé au Poulet", "blurb": "Creamy Ouagadougou roasted peanut butter chicken stew simmered with ripe tomato, onion, and habanero.", "ings": ["chicken", "peanut butter", "tomato", "onion", "garlic", "habanero", "carrot"]},
        {"name": "Samsa (Burkinabé Crispy Bean Fritters)", "blurb": "Golden fried Burkinabé black-eyed pea fritters seasoned with sweet onion, ginger, and spicy pepper.", "ings": ["black-eyed peas", "onion", "ginger", "chili", "garlic", "vegetable oil"]},
        {"name": "Soumbala Rice (Burkinabé Locust Bean Pilaf)", "blurb": "Savory Burkinabé steamed rice flavored with fermented locust bean, sweet onion, tomato, and thyme.", "ings": ["rice", "fermented black bean", "tomato", "onion", "garlic", "thyme", "vegetable oil"]},
    ],
    "bj": [
        {"name": "Amiwo (Beninese Red Cornmeal with Chicken)", "blurb": "Savory Beninese palm-oil and tomato seasoned cornmeal paste served with spiced braised chicken.", "ings": ["cornmeal", "chicken", "palm oil", "tomato", "onion", "garlic", "habanero"]},
        {"name": "Kuli-Kuli (Beninese Spiced Peanut Crisps)", "blurb": "Crunchy fried Beninese roasted groundnut sticks seasoned with ginger, cayenne pepper, and garlic.", "ings": ["peanut", "ginger", "cayenne pepper", "garlic", "onion"]},
        {"name": "Atassi (Beninese Rice and Black-Eyed Peas)", "blurb": "Classic Cotonou one-pot rice and cowpeas served with rich fried tomato, onion, and chili dja sauce.", "ings": ["rice", "black-eyed peas", "tomato", "onion", "garlic", "habanero", "palm oil"]},
        {"name": "Moyo Sauce with Grilled Tilapia", "blurb": "Char-grilled Beninese tilapia topped with zesty diced tomato, red onion, habanero, and lime moyo relish.", "ings": ["white fish", "tomato", "red onion", "habanero", "lime", "vegetable oil"]},
        {"name": "Aloko avec Poisson Braisé (Benin)", "blurb": "Caramelized fried ripe plantains paired with ginger-garlic grilled sea fish and fiery pepper sauce.", "ings": ["plantain", "white fish", "ginger", "garlic", "habanero", "onion", "vegetable oil"]},
        {"name": "Ablo (Beninese Steamed Sweet Corn Cakes)", "blurb": "Pillowy lightly sweet Beninese steamed fermented corn and rice flour cakes, served warm.", "ings": ["cornmeal", "rice flour", "sugar", "yeast", "milk"]},
        {"name": "Crincrin (Beninese Jute Leaf Crab Stew)", "blurb": "Silky Porto-Novo stewed jute greens simmered with crab, smoked fish, palm oil, and fiery chili.", "ings": ["spinach", "crab", "smoked fish", "palm oil", "onion", "garlic", "habanero"]},
    ],
    "tg": [
        {"name": "Fufu Togolais avec Sauce Arachide", "blurb": "Smooth pounded Togolese yam fufu served with rich chicken, roasted peanut paste, and tomato stew.", "ings": ["yam", "chicken", "peanut butter", "tomato", "onion", "garlic", "chili"]},
        {"name": "Gboma Dessi (Togolese Spinach Beef Stew)", "blurb": "Beloved Togolese African spinach braised with tender beef, smoked fish, palm oil, and ripe tomato.", "ings": ["spinach", "beef", "smoked fish", "palm oil", "tomato", "onion", "habanero"]},
        {"name": "Ayimolou (Togolese Rice and Beans)", "blurb": "Lomé street-food classic of fluffy rice cooked with black-eyed peas and smoky pepper-tomato sauce.", "ings": ["rice", "black-eyed peas", "tomato", "onion", "habanero", "garlic", "vegetable oil"]},
        {"name": "Koklo Meme (Togolese Charcoal-Grilled Chicken)", "blurb": "Fiery Togolese grilled chicken marinated in crushed ginger, garlic, lime, clove, and red chili.", "ings": ["chicken", "ginger", "garlic", "lime", "clove", "red chili", "vegetable oil"]},
        {"name": "Akoumé with Adémè (Togolese Jute Leaf Stew)", "blurb": "Warm Togolese cornmeal paste paired with silky stewed jute greens, crab, dried shrimp, and palm oil.", "ings": ["white cornmeal", "spinach", "crab", "dried shrimp", "palm oil", "onion", "garlic"]},
        {"name": "Ablo Togolais (Steamed Corn Rice Cakes)", "blurb": "Tender Lomé steamed corn and rice cakes with a gentle sweetness, often enjoyed alongside grilled fish.", "ings": ["cornmeal", "rice flour", "sugar", "yeast", "vegetable oil"]},
        {"name": "Djenkoumé (Togolese Spiced Tomato Corn Cake)", "blurb": "Savory Togolese cornmeal baked with red palm oil, ripe tomato, ginger, and roasted chicken.", "ings": ["cornmeal", "chicken", "palm oil", "tomato", "ginger", "onion", "chili"]},
        {"name": "Koko (Togolese Spiced Millet Porridge)", "blurb": "Warming Lomé breakfast porridge of fermented millet spiced with ginger, clove, black pepper, and sugar.", "ings": ["millet", "ginger", "clove", "black pepper", "sugar"]},
    ],
    "gn": [
        {"name": "Poulet Yassa Guinéen", "blurb": "Guinean citrus-marinated chicken braised with heaps of sweet onions, Dijon mustard, lime, and chili.", "ings": ["chicken", "onion", "lime", "dijon mustard", "garlic", "habanero", "vegetable oil"]},
        {"name": "Kansiyé (Guinean Peanut Beef Stew)", "blurb": "Velvety Conakry beef stew slow-simmered in roasted peanut butter, tomato paste, onion, and habanero.", "ings": ["beef", "peanut butter", "tomato paste", "onion", "garlic", "habanero", "carrot"]},
        {"name": "Riz Gras Guinéen (Guinean Jollof Rice)", "blurb": "Festive Guinean spiced tomato rice steamed with tender lamb, cabbage, carrot, eggplant, and bay leaf.", "ings": ["rice", "lamb", "tomato paste", "cabbage", "carrot", "eggplant", "bay leaf", "onion"]},
        {"name": "Fouti (Guinean Okra and Eggplant Stew)", "blurb": "Comforting Guinean vegetarian stew of okra, eggplant, and sweet onion simmered with red palm oil.", "ings": ["okra", "eggplant", "onion", "tomato", "palm oil", "garlic", "habanero"]},
        {"name": "Tô de Fonio aux Légumes", "blurb": "Nutty Guinean steamed fonio millet served with braised greens, ripe tomato, peanut, and garlic.", "ings": ["millet", "spinach", "peanut", "tomato", "onion", "garlic", "vegetable oil"]},
        {"name": "Toron (Guinean Sweet Potato Leaf Stew)", "blurb": "Rich Guinean braised sweet potato greens cooked with smoked fish, palm oil, onion, and chili.", "ings": ["sweet potato", "spinach", "smoked fish", "palm oil", "onion", "garlic", "chili"]},
    ],
    "sl": [
        {"name": "Jollof Rice Sierra Leonean Style", "blurb": "Freetown festive spiced tomato rice simmered with tender chicken, bell pepper, thyme, and bay leaf.", "ings": ["rice", "chicken", "tomato paste", "bell pepper", "onion", "garlic", "thyme", "bay leaf"]},
        {"name": "Groundnut Stew with Fufu (Sierra Leone)", "blurb": "Creamy Sierra Leonean peanut stew slow-cooked with beef, ripe tomato, onion, and Scotch bonnet chili.", "ings": ["beef", "peanut butter", "tomato", "onion", "habanero", "garlic", "cassava"]},
        {"name": "Potato Leaf Plasas (Sierra Leone)", "blurb": "Classic Sierra Leonean sweet potato leaves braised rich with smoked fish, palm oil, onion, and chili.", "ings": ["sweet potato", "spinach", "smoked fish", "palm oil", "onion", "garlic", "habanero"]},
        {"name": "Binchi Akara (Sierra Leonean Bean Fritters)", "blurb": "Crisp golden Freetown whipped black-eyed pea fritters seasoned with sweet onion and hot pepper.", "ings": ["black-eyed peas", "onion", "habanero", "garlic", "vegetable oil"]},
        {"name": "Pepper Soup Sierra Leonean Style", "blurb": "Fiery fragrant Freetown goat broth simmered with ginger, lemongrass, garlic, nutmeg, and chili.", "ings": ["goat", "ginger", "lemongrass", "garlic", "nutmeg", "habanero", "onion"]},
        {"name": "Fry-Fry Sweet Plantain and Beans", "blurb": "Beloved Freetown street plate of caramelized fried plantains served alongside spiced stewed black-eyed peas.", "ings": ["plantain", "black-eyed peas", "palm oil", "tomato", "onion", "chili"]},
    ],
    "cg": [
        {"name": "Maboké de Poisson du Congo", "blurb": "Brazzaville river fish steamed aromatic with tomato, onion, garlic, lemon, and fiery pili-pili.", "ings": ["white fish", "tomato", "onion", "garlic", "lemon", "chili", "palm oil"]},
        {"name": "Ntaba (Congolese Charcoal-Grilled Goat)", "blurb": "Smoky Brazzaville-style spiced grilled goat chops rubbed with ginger, garlic, lime, and chili.", "ings": ["goat", "ginger", "garlic", "lime", "chili", "onion", "vegetable oil"]},
        {"name": "Madesu (Congolese Tomato Bean Stew)", "blurb": "Hearty Congolese braised kidney beans simmered creamy with ripe tomato, onion, garlic, and palm oil.", "ings": ["kidney bean", "tomato", "onion", "garlic", "palm oil", "bay leaf"]},
        {"name": "Mikate (Congolese Golden Beignets)", "blurb": "Fluffy sweet deep-fried Brazzaville street doughnuts lightly scented with vanilla and nutmeg.", "ings": ["flour", "sugar", "yeast", "vanilla", "nutmeg", "vegetable oil"]},
        {"name": "Liboké de Poulet Congolais", "blurb": "Tender Congolese parcel-steamed chicken cooked with bell pepper, sweet onion, tomato, and lime.", "ings": ["chicken", "bell pepper", "tomato", "onion", "garlic", "lime", "chili"]},
        {"name": "Makayabu (Congolese Salted Fish with Peppers)", "blurb": "Savory Brazzaville salted white fish sautéed with colorful bell peppers, caramelized onion, and tomato.", "ings": ["white fish", "bell pepper", "onion", "tomato", "garlic", "vegetable oil"]},
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="FlavorNet-V15 Round 6 Detox Finish & Africa Wave 1A Backfill")
    ap.add_argument("--apply", action="store_true", help="Write repaired atlas.json and dishes.bin")
    args = ap.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"

    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)
    dishes: list[list[Any]] = atlas["dishes"]
    ings: list[str] = atlas["ingredients"]
    fmts: list[str] = atlas["formats"]
    ing_to_id = {nm.lower(): i for i, nm in enumerate(ings)}
    countries: list[dict[str, Any]] = atlas["countries"]
    c_id_by_idx = [c["id"] for c in countries]
    c_name_by_idx = [c["name"] for c in countries]
    country_to_idx = {c["id"]: i for i, c in enumerate(countries)}
    arch_ids = [a["id"] if isinstance(a, dict) else a for a in atlas["archetypes"]]
    arch_to_idx = {aid: i for i, aid in enumerate(arch_ids)}

    n_orig = len(dishes)
    assert n_orig == dbin.n, f"Length mismatch: atlas={n_orig} dishes.bin={dbin.n}"

    active_ids, vocab_lookup = build_active_vocab_lookup(atlas)
    used_blurbs: set[str] = {d[6].strip() for d in dishes}
    stats: Counter[str] = Counter()
    affected_cidxs: set[int] = set()

    # -----------------------------------------------------------------------
    # PASS 1: Fix #57 Bug #1 (Rewrite stale blurbs on ALL R5 detoxed dishes + Stroganina & Kotor Crni Rižot)
    # -----------------------------------------------------------------------
    r5_renamed_skip = {
        "blabla (sao tomean roasted breadfruit & fish)",
        "rosto (gibraltarian tomato pasta bake)",
        "solomon islands reef fish in coconut lime",
        "yassa de frango da guine",
    }
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])

        # Fix Frozen Arctic Stroganina & Kotor Crni Rižot formats/lanes/times
        if cid == "ru" and nf == "frozen arctic stroganina":
            changed = False
            if rec[2] != 11:
                rec[2] = 11; changed = True
            if dbin.cat[i] != CAT_IDX["raw_cured_seafood"]:
                dbin.cat[i] = CAT_IDX["raw_cured_seafood"]; changed = True
            if rec[9] != 2:
                rec[9] = 2; changed = True
            if dbin.arch[i] != arch_to_idx["raw_cured_ceviche"]:
                dbin.arch[i] = arch_to_idx["raw_cured_ceviche"]; changed = True
            if dbin.lineage[i] != 6:
                dbin.lineage[i] = 6; changed = True
            if rec[10] != 0:
                rec[10] = 0
                dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 0)
                changed = True
            if rec[4] != 15 or dbin.cook_cal[i] != 15:
                rec[4] = 15; dbin.cook_cal[i] = 15; changed = True
            if changed:
                stats["P1_fix_stroganina_rizot"] += 1
        elif cid == "me" and nf == "kotor crni rizot":
            changed = False
            if rec[2] != 3:
                rec[2] = 3; changed = True
            if dbin.cat[i] != CAT_IDX["rice_grain_dish"]:
                dbin.cat[i] = CAT_IDX["rice_grain_dish"]; changed = True
            if rec[9] != 1:
                rec[9] = 1; changed = True
            if dbin.arch[i] != arch_to_idx["rice_pilaf_biryani"]:
                dbin.arch[i] = arch_to_idx["rice_pilaf_biryani"]; changed = True
            if dbin.lineage[i] != 18:
                dbin.lineage[i] = 18; changed = True
            if changed:
                stats["P1_fix_stroganina_rizot"] += 1

        # Rewrite stale blurbs on Round 5 detoxed dishes (only when still robotic/stale!)
        if (cid, nf) in R5_REPAIRS and nf not in r5_renamed_skip:
            old_b = rec[6]
            ing_names = [ings[k] for k in rec[7]]
            # Check if blurb is old robotic template or mentions a deleted bogus ingredient
            is_stale = bool(re.search(r"\b(starring|built around|layered with|packed with|brimming with|bringing together|celebrating|pairing|shining with|slow-simmered until rich with|venison|watermelon|king crab|caraway seed|heavy cream|creme fraiche|cornmeal|smoked ham|green tea|date|cocoa|calamari|mussel|rhubarb|rutabaga|angelica)\b", old_b, re.I))
            if is_stale:
                used_blurbs.discard(old_b.strip())
                new_b = sanitize_clean_blurb(
                    "", rec[0], c_name_by_idx[rec[1]], fmts[rec[2]], rec[10], ing_names, rec[9] == 3, used_blurbs
                )
                if new_b != old_b:
                    rec[6] = new_b
                    used_blurbs.add(new_b)
                    stats["P1_rewrite_r5_stale_blurb"] += 1
                else:
                    used_blurbs.add(old_b.strip())

    # -----------------------------------------------------------------------
    # PASS 2: Fix #57 Bug #2 (9 Hot-Dog/Burger veg=1 rows + scan ALL veg=1 savory for strict meat vocab!)
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        if rec[5] != 1 or rec[9] == 3:
            continue
        nf = fold_ascii(rec[0])
        # Never flip explicit vegan/vegetarian/mock dishes
        if re.search(r"\b(vegan|vegetarian|veggie|plant[- ]based|meatless|without meat|no meat|mock|faux)\b", nf):
            continue
        d_ings = [ings[k] for k in rec[7]]
        hit_meta = None
        for ing_nm in d_ings:
            if ing_nm in STRICT_MEAT_VOCAB_TO_META:
                hit_meta = STRICT_MEAT_VOCAB_TO_META[ing_nm]
                break
        # Also catch explicit beef/buffalo cheeseburgers on hamburger buns whose ground beef got stripped
        if hit_meta is None and "hamburger bun" in d_ings and re.search(r"\b(burger|cheeseburger)\b", nf):
            hit_meta = (1, 1 << 4, 1 << 2)
            beef_id = ing_to_id.get("ground beef") or ing_to_id.get("beef")
            if beef_id is not None and beef_id not in rec[7]:
                rec[7] = [beef_id] + list(rec[7])
        if hit_meta is not None:
            b_idx, m_bit, p_bit = hit_meta
            # Burgers with beef/sausage -> beef base
            if "burger" in nf:
                b_idx, m_bit, p_bit = 1, 1 << 4, 1 << 2
            rec[5] = 0
            rec[3] = b_idx
            dbin.meat_all[i] |= m_bit
            dbin.prot_all[i] |= p_bit
            if any(w in nf for w in ("dog", "frank", "burger", "sausage", "bacon", "ham", "pork", "beef", "chicken", "fish", "shrimp", "geoduck")):
                dbin.meat_title[i] |= m_bit
                dbin.prot_title[i] |= p_bit
            stats["P2_fix_meat_vocab_marked_veg"] += 1

    # -----------------------------------------------------------------------
    # PASS 3: Finish Last 12 Thin Countries (<= 25) with J>=0.75 Clones -> 0!
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])
        spec = THIN12_CLONE_FIXES.get((cid, nf))
        if not spec:
            continue

        changed = False
        new_ids = [ing_to_id[nm] for nm in spec["ings"] if nm in ing_to_id]
        new_ids = list(dict.fromkeys(new_ids))
        assert len(new_ids) >= 3, f"Bad ing list for {(cid, nf)}"
        if rec[7] != new_ids:
            rec[7] = new_ids
            changed = True
        if "rename" in spec and rec[0] != spec["rename"]:
            rec[0] = spec["rename"]
            changed = True
        if "veg" in spec and rec[5] != spec["veg"]:
            rec[5] = spec["veg"]; changed = True
        if "base" in spec and rec[3] != spec["base"]:
            rec[3] = spec["base"]; changed = True
        if "course" in spec and rec[9] != spec["course"]:
            rec[9] = spec["course"]
            if spec["course"] == 3:
                dbin.dish_flags[i] |= 1; dbin.dessert[i] = 1
            else:
                dbin.dish_flags[i] &= ~1; dbin.dessert[i] = 0
            changed = True
        if "fmt" in spec and rec[2] != spec["fmt"]:
            rec[2] = spec["fmt"]; changed = True
        if "cat" in spec and dbin.cat[i] != spec["cat"]:
            dbin.cat[i] = spec["cat"]; changed = True
        if "arch" in spec and dbin.arch[i] != spec["arch"]:
            dbin.arch[i] = spec["arch"]; changed = True
        if "lin" in spec and dbin.lineage[i] != spec["lin"]:
            dbin.lineage[i] = spec["lin"]; changed = True
        if "lane" in spec and rec[10] != spec["lane"]:
            rec[10] = spec["lane"]
            dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], spec["lane"])
            changed = True
        if "mins" in spec and (rec[4] != spec["mins"] or dbin.cook_cal[i] != spec["mins"]):
            rec[4] = spec["mins"]; dbin.cook_cal[i] = spec["mins"]; changed = True
        if "flav" in spec and dbin.flav[i] != spec["flav"]:
            dbin.flav[i] = list(spec["flav"]); changed = True
        if "quality" in spec and dbin.quality[i] != spec["quality"]:
            dbin.quality[i] = spec["quality"]; changed = True
        if "meat_bit" in spec:
            mb = int(spec["meat_bit"])
            if dbin.meat_all[i] != mb or (dbin.meat_title[i] & ~mb) != 0:
                dbin.meat_all[i] = mb
                dbin.meat_title[i] = mb if mb else 0
                changed = True
        if "prot_bit" in spec:
            pb = int(spec["prot_bit"])
            if dbin.prot_all[i] != pb or (dbin.prot_title[i] & ~pb) != 0:
                dbin.prot_all[i] = pb
                dbin.prot_title[i] = pb if (pb & MEAT_PROT_BITS) else 0
                changed = True

        # Update blurb cleanly if specified OR if ingredients changed
        if "blurb" in spec and rec[6] != spec["blurb"]:
            used_blurbs.discard(rec[6].strip())
            rec[6] = spec["blurb"]
            used_blurbs.add(rec[6])
            changed = True
        elif changed:
            used_blurbs.discard(rec[6].strip())
            new_b = sanitize_clean_blurb(
                "", rec[0], c_name_by_idx[rec[1]], fmts[rec[2]], rec[10], [ings[k] for k in rec[7]], rec[9] == 3, used_blurbs
            )
            rec[6] = new_b
            used_blurbs.add(new_b)

        if changed:
            affected_cidxs.add(rec[1])
            stats["P3_fix_thin12_clone"] += 1

    # -----------------------------------------------------------------------
    # PASS 4: Wave 1A Ultra-Thin Africa Backfill (22 6-dish countries -> >= 12-14 dishes)
    # -----------------------------------------------------------------------
    af_harvest = json.loads((EXT_DIR / "africa_deep_harvest.json").read_text(encoding="utf-8")).get("countries", {})
    wr_harvest = json.loads((EXT_DIR / "wiki_rotated_replacements.json").read_text(encoding="utf-8")).get("countries", {})

    # Track per-country existing dedup keys, folded names, Page-1 stems, and ingredient sets
    existing_keys: dict[str, set[str]] = defaultdict(set)
    existing_folded_names: dict[str, list[str]] = defaultdict(list)
    existing_ing_sets: dict[str, list[set[int]]] = defaultdict(list)
    existing_p1_feats: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cur_counts: Counter[str] = Counter()

    # Pre-identify the 3 NA/TD generic q <= -25 stubs AND 6 pre-existing V14 bare duplicates
    # in Wave 1A countries (formerly hidden under <=7 floor-lock!) so all 213 countries have 0 P1 dupes!
    preexisting_p1_dupes = {
        ("zm", "nshima"),
        ("bi", "maharagwe"),
        ("mr", "mechoui"),
        ("bf", "riz gras"),
        ("bf", "babenda"),
        ("tg", "gboma dessi"),
        ("st", "calulu"),
    }
    drop_indices: set[int] = set()
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])
        if cid == "zm" and nf == "inkoko ya zambian (zambian village braised chicken & nshima)":
            rec[0] = "Inkoko ya Zambian (Village Braised Chicken)"
            nf = fold_ascii(rec[0])
            stats["P4_disambiguated_p1_title"] += 1
        if cid in ("na", "td") and dbin.quality[i] <= -25 and nf in ("namibia greens", "chadian salad", "chadian grilled fish"):
            drop_indices.add(i)
            stats["P4_dropped_replaced_generic_stub"] += 1
            continue
        if (cid, nf) in preexisting_p1_dupes:
            drop_indices.add(i)
            stats["P4_dropped_preexisting_p1_dupe"] += 1
            continue
        cur_counts[cid] += 1
        ex, sk = dedup_keys(rec[0])
        existing_keys[cid].add(ex)
        if sk:
            existing_keys[cid].add(sk)
        existing_folded_names[cid].append(nf)
        existing_ing_sets[cid].append(set(rec[7]))
        existing_p1_feats[cid].append(p1_dish_features(rec[0]))

    target_min_per_country = 13  # lifts all 22 out of <= 10 (74 -> 52!) and well above 12!

    for cid in WAVE1A_AFRICA_COUNTRIES:
        if cid not in country_to_idx:
            continue
        cidx = country_to_idx[cid]
        if cur_counts[cid] >= target_min_per_country:
            continue

        iso_up = cid.upper()
        # Priority order: 1) Curated authentic country-specific dishes, 2) wiki_rotated_replacements, 3) filtered africa_deep_harvest
        pool: list[tuple[dict[str, Any], bool]] = []
        for item in SUPPLEMENTAL_AFRICA_DISHES.get(cid, []):
            pool.append((item, False))
        for src_dict in (wr_harvest, af_harvest):
            c_entry = src_dict.get(iso_up) or src_dict.get(cid)
            if isinstance(c_entry, dict):
                for item in c_entry.get("dishes") or []:
                    pool.append((item, True))

        added_here = 0
        for item, is_raw_harvest in pool:
            if cur_counts[cid] >= target_min_per_country:
                break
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
            if any(p1_collides(f_new, pf) for pf in existing_p1_feats[cid]):
                continue

            raw_ings = item.get("ingredients") or item.get("ings") or []
            pre_ids = item.get("ingredient_ids")
            ing_ids, mapped_names = map_ingredients_to_active_vocab(
                raw_ings, ings, active_ids, vocab_lookup, pre_ids=pre_ids, strip_hypernyms=is_raw_harvest
            )
            if len(ing_ids) < 4:
                continue
            if is_raw_harvest and has_wikidata_protein_bloat(mapped_names):
                continue
            if has_ing_clone_collision(ing_ids, existing_ing_sets[cid], max_jacc=0.70):
                continue

            hint_cat = str(item.get("category") or item.get("coarse_category") or "")
            rec, row = synthesize_v15_dish(
                atlas, dbin, cidx, raw_nm, raw_blurb, ing_ids, used_blurbs, hint_category=hint_cat
            )
            dishes.append(rec)
            dbin.append_row(row)

            cur_counts[cid] += 1
            existing_keys[cid].add(ex)
            if sk:
                existing_keys[cid].add(sk)
            existing_folded_names[cid].append(fold_ascii(rec[0]))
            existing_ing_sets[cid].append(set(ing_ids))
            existing_p1_feats[cid].append(f_new)
            affected_cidxs.add(cidx)
            added_here += 1
            stats["P4_africa_wave1a_added"] += 1

        if added_here > 0:
            stats["P4_countries_lifted"] += 1

    # -----------------------------------------------------------------------
    # PASS 5: Finalize & Sync All Counts / featuredIds / Page-1 Guard
    # -----------------------------------------------------------------------
    if args.apply:
        sync_info = finalize_and_sync_atlas(atlas, dbin, drop_indices=drop_indices, affected_cidxs=affected_cidxs)
        stats["P5_p1_swaps"] = sync_info["p1_swaps"]

    final_n = len(atlas["dishes"]) - (0 if args.apply else len(drop_indices))
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== V15 ROUND 6 FIXES ({mode}) | {n_orig:,} -> {final_n:,} dishes ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:36s}: {v:,}")
    low_after = [(cid, cur_counts[cid]) for cid in WAVE1A_AFRICA_COUNTRIES if cur_counts[cid] < 12]
    print(f"  Wave 1A countries still < 12        : {len(low_after)} {low_after}")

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
