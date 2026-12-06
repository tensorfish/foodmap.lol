#!/usr/bin/env python3
"""
FlavorNet-V15 Round 5 Pipeline: Active Junk Vocab Cleanup & Rotated-Staple Clone Detox (Part 1)
(Pure Python 3 stdlib only; idempotent; operates on app/public/model/atlas.json + dishes.bin)

Implements:
  1. Cleans the 9 remaining active junk / foreign-salt vocab slots (394 dish hits):
     - Strips `sale fino`, `sal`, `acqua`, `tuz`, `your choice`, `sooper's thru` (safely keeping >= 3 ings/dish).
     - Remaps `jalape o` -> `jalapeno`, `oil butter` -> `butter`, `dog bun` -> `bread`.
     - Recomputes `ingCounts` and prunes/repoints any `atlas.synonyms` entries pointing to dead slots.
  2. Repairs large-country rotated-staple exact-clone pockets:
     - `RU` (14 Siberian / Far-East / Kalmyk / Astrakhan clones)
     - `GE` (5 Svanetian / Highland clones)
     - `CA` (4 Nunavut / Inuit clones)
     - `ET` (4 Southern Ethiopian clones)
  3. Detoxes ALL 22 worst rotated-staple micro-countries:
     `MR, GA, CF, SZ, TM, FO, VU, SB, CK, PW, LS, GW, ME, XK, NA, SL, SC, GI, LC, MW, BI, ST`
     - Replaces rotated country-staple ingredient lists with authentic dish-specific canonical vocab
       ingredients (>= 4 ings per dish), syncing `veg`, `base`, `meat_title/meat_all`, `prot_title/prot_all`,
       and `flav` polarity (e.g., removing false savory/spicy spikes on desserts).
     - Replaces 4 within-country exact duplicates (`ST` Arroz Doce dupe, `GI` Rolitos dupe, `SB` Cassava Pudding
       dupe, `GW` Caldo de Mancarra dupe) with authentic regional classics so every country stays >= 6 dishes.

Usage:
  python3 ml/v15_round5_vocab_and_clone_detox.py          # Dry run
  python3 ml/v15_round5_vocab_and_clone_detox.py --apply  # Write repaired atlas.json & dishes.bin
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

MEAT_PROT_BITS = 0x087F

# ---------------------------------------------------------------------------
# 1. 9 Active Junk / Foreign-Salt Vocab Cleanup
# ---------------------------------------------------------------------------

STRIP_JUNK_VOCAB = {
    "sale fino",
    "sal",
    "acqua",
    "tuz",
    "your choice",
    "sooper's thru",
}

REMAP_JUNK_VOCAB = {
    "jalape o": "jalapeno",
    "oil butter": "butter",
    "dog bun": "bread",
}

# ---------------------------------------------------------------------------
# 2. Curated Dish-Specific Authentic Ingredient & Metadata Repairs
#    Keyed by (country_id, folded_title) -> dict with:
#      ings: list of canonical vocab names (>= 4 valid active slots!)
#      veg: 0 or 1
#      base: 0=Poultry, 1=Beef&Lamb, 2=Pork, 3=Seafood, 4=Tofu&Cheese, 5=Plant-Based, 6=Pasta&Grain, 7=Sweet
#      meat_bit (optional): int bitmask for meat_all (and meat_title if in title)
#      prot_bit (optional): int bitmask for prot_all
#      rename / blurb / course / fmt / cat / arch / lane / mins (optional, for duplicate replacements!)
# ---------------------------------------------------------------------------

DISH_REPAIRS: dict[tuple[str, str], dict[str, Any]] = {
    # ==================== RU (14 Siberian / Far-East / Kalmyk / Astrakhan clones) ====================
    ("ru", "yakut salamat porridge"): {
        "ings": ["flour", "sour cream", "butter", "milk"],
        "veg": 1, "base": 6, "meat_bit": 0, "prot_bit": 0,
    },
    ("ru", "whipped berry kuerchekh"): {
        "ings": ["heavy cream", "cranberry", "sugar", "milk", "vanilla"],
        "veg": 1, "base": 7, "meat_bit": 0, "prot_bit": 0,
    },
    ("ru", "frozen arctic stroganina"): {
        "ings": ["arctic char", "white fish", "red onion", "lemon", "vinegar", "black pepper"],
        "veg": 0, "base": 3, "meat_bit": 1 << 16, "prot_bit": 1 << 5,
    },
    ("ru", "yakut roast foal oyogos"): {
        "ings": ["beef short rib", "garlic", "onion", "black pepper", "bay leaf", "thyme"],
        "veg": 0, "base": 1, "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    ("ru", "baked yenisei grayling"): {
        "ings": ["trout", "white fish", "butter", "onion", "lemon", "dill", "sour cream"],
        "veg": 0, "base": 3, "meat_bit": 1 << 16, "prot_bit": 1 << 5,
    },
    ("ru", "siberian borscht with meatballs"): {
        "ings": ["beet", "ground beef", "cabbage", "potato", "carrot", "onion", "tomato paste", "dill", "sour cream"],
        "veg": 0, "base": 1, "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    ("ru", "siberian venison stew"): {
        "ings": ["venison", "mushroom", "onion", "garlic", "cranberry", "carrot", "beef stock", "bay leaf", "thyme"],
        "veg": 0, "base": 1, "meat_bit": 1 << 10, "prot_bit": 1 << 2,
    },
    ("ru", "taiga pine nut and berry dessert"): {
        "ings": ["pine nut", "cranberry", "heavy cream", "honey", "sugar", "vanilla"],
        "veg": 1, "base": 7, "meat_bit": 0, "prot_bit": 0,
    },
    ("ru", "seared primorye scallops"): {
        "ings": ["scallop", "butter", "garlic", "lemon", "white wine", "parsley", "black pepper"],
        "veg": 0, "base": 3, "meat_bit": 1 << 23, "prot_bit": 1 << 6,
    },
    ("ru", "sea cucumber skoblyanka"): {
        "ings": ["sea cucumber", "pork", "onion", "garlic", "soy sauce", "tomato paste", "carrot", "black pepper"],
        "veg": 0, "base": 2, "meat_bit": 1 << 8, "prot_bit": (1 << 4) | (1 << 6),
    },
    ("ru", "far east king crab salad"): {
        "ings": ["king crab", "crab", "egg", "cucumber", "mayonnaise", "dill", "lemon", "scallion"],
        "veg": 0, "base": 3, "meat_bit": 1 << 19, "prot_bit": 1 << 6,
    },
    ("ru", "stir-fried bracken fern and pork"): {
        "ings": ["pork", "garlic", "onion", "soy sauce", "sesame oil", "chili", "coriander spice", "vegetable oil"],
        "veg": 0, "base": 2, "meat_bit": 1 << 8, "prot_bit": 1 << 4,
    },
    ("ru", "kalmyk steamed berigi dumplings"): {
        "ings": ["flour", "lamb", "onion", "garlic", "butter", "black pepper", "bay leaf"],
        "veg": 0, "base": 1, "meat_bit": 1 << 6, "prot_bit": 1 << 3,
    },
    ("ru", "astrakhan pike roe with blini"): {
        "ings": ["white fish", "flour", "egg", "milk", "butter", "sour cream", "scallion", "dill"],
        "veg": 0, "base": 3, "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },

    # ==================== GE (5 Svanetian / Highland clones) ====================
    ("ge", "fetvraal millet and cheese flatbread"): {
        "ings": ["millet", "flour", "sulguni", "butter", "egg", "milk"],
        "veg": 1, "base": 4, "meat_bit": 0, "prot_bit": 1 << 10,
    },
    ("ge", "svanetian roast potatoes with svanuri marili"): {
        "ings": ["potato", "garlic", "blue fenugreek", "coriander spice", "dill", "vegetable oil", "red chili"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },
    ("ge", "ossetian-highland khabizgina potato cheese pie"): {
        "ings": ["flour", "potato", "sulguni", "butter", "yogurt", "egg"],
        "veg": 1, "base": 4, "meat_bit": 0, "prot_bit": 1 << 10,
    },
    ("ge", "highland khevsureti beef khinkali"): {
        "ings": ["flour", "ground beef", "onion", "garlic", "caraway seed", "cilantro", "black pepper"],
        "veg": 0, "base": 1, "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    ("ge", "tashmijabi cheesy mashed potatoes with sulguni"): {
        "ings": ["potato", "sulguni", "butter", "milk", "black pepper"],
        "veg": 1, "base": 4, "meat_bit": 0, "prot_bit": 1 << 10,
    },

    # ==================== CA (4 Nunavut / Inuit clones) ====================
    ("ca", "palaugaaq inuit bannock"): {
        "ings": ["flour", "baking powder", "lard", "milk", "butter"],
        "veg": 0, "base": 6, "meat_bit": 0, "prot_bit": 0,
    },
    ("ca", "braised arctic musk ox"): {
        "ings": ["beef", "onion", "carrot", "potato", "garlic", "thyme", "bay leaf", "beef stock"],
        "veg": 0, "base": 1, "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    ("ca", "iqaluit pan-seared arctic char"): {
        "ings": ["arctic char", "butter", "lemon", "garlic", "dill", "black pepper"],
        "veg": 0, "base": 3, "meat_bit": 1 << 16, "prot_bit": 1 << 5,
    },
    ("ca", "caribou and cloudberry stew"): {
        "ings": ["caribou", "cloudberry", "onion", "carrot", "thyme", "beef stock", "black pepper"],
        "veg": 0, "base": 1, "meat_bit": 1 << 10, "prot_bit": 1 << 2,
    },

    # ==================== ET (4 Southern Ethiopian clones) ====================
    ("et", "fermented enset kocho flatbread"): {
        "ings": ["flour", "ghee", "berbere", "garlic", "onion"],
        "veg": 1, "base": 6, "meat_bit": 0, "prot_bit": 0,
    },
    ("et", "gurage bulla porridge with spiced butter"): {
        "ings": ["cornmeal", "ghee", "berbere", "cottage cheese", "cardamom"],
        "veg": 1, "base": 4, "meat_bit": 0, "prot_bit": 1 << 10,
    },
    ("et", "hawassa lake crispy tilapia"): {
        "ings": ["white fish", "lemon", "garlic", "berbere", "vegetable oil", "onion", "chili"],
        "veg": 0, "base": 3, "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    ("et", "southern fosese"): {
        "ings": ["cornmeal", "kale", "ghee", "garlic", "onion", "green chili", "ginger"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },

    # ==================== 22 ROTATED-STAPLE MICRO-COUNTRIES ====================
    # --- MR (Mauritania) ---
    ("mr", "desert mechoui"): {
        "ings": ["lamb", "garlic", "cumin", "paprika", "butter", "onion"],
        "veg": 0, "base": 1, "meat_bit": 1 << 6, "prot_bit": 1 << 3,
    },
    ("mr", "mahfe peanut meat sauce"): {
        "ings": ["beef", "peanut butter", "tomato paste", "onion", "garlic", "chili", "vegetable oil"],
        "veg": 0, "base": 1, "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    ("mr", "maru we-llham spiced rice and lamb"): {
        "ings": ["lamb", "rice", "onion", "tomato", "carrot", "garlic", "cumin", "bay leaf"],
        "veg": 0, "base": 1, "meat_bit": 1 << 6, "prot_bit": 1 << 3,
    },
    ("mr", "bonava lamb and potato stew"): {
        "ings": ["lamb", "potato", "onion", "garlic", "lemon", "bay leaf", "black pepper"],
        "veg": 0, "base": 1, "meat_bit": 1 << 6, "prot_bit": 1 << 3,
    },
    ("mr", "lakh millet and yogurt"): {
        "ings": ["millet", "yogurt", "milk", "sugar", "vanilla", "butter"],
        "veg": 1, "base": 6, "meat_bit": 0, "prot_bit": 0,
    },

    # --- GA (Gabon) ---
    ("ga", "poulet nyembwe"): {
        "ings": ["chicken", "palm oil", "onion", "garlic", "chili", "tomato"],
        "veg": 0, "base": 0, "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    ("ga", "roasted atanga bush butter"): {
        "ings": ["avocado", "olive oil", "garlic", "lime", "chili", "onion"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },
    ("ga", "gabonese poisson sale"): {
        "ings": ["white fish", "tomato", "onion", "garlic", "bell pepper", "palm oil", "chili"],
        "veg": 0, "base": 3, "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    ("ga", "folong amaranth greens"): {
        "ings": ["spinach", "tomato", "onion", "garlic", "palm oil", "chili"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },
    ("ga", "odika wild mango sauce"): {
        "ings": ["smoked fish", "mango", "onion", "garlic", "palm oil", "habanero", "tomato"],
        "veg": 0, "base": 3, "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },

    # --- CF (Central African Republic) ---
    ("cf", "bangui chichinga skewers"): {
        "ings": ["beef", "peanut", "ginger", "garlic", "cayenne pepper", "onion", "vegetable oil"],
        "veg": 0, "base": 1, "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    ("cf", "maboke river fish"): {
        "ings": ["white fish", "tomato", "onion", "garlic", "lime", "chili", "palm oil"],
        "veg": 0, "base": 3, "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    ("cf", "kanda ti nyma spiced meatballs"): {
        "ings": ["ground beef", "onion", "garlic", "tomato", "chili", "egg", "breadcrumbs"],
        "veg": 0, "base": 1, "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    ("cf", "koko leaf and peanut stew"): {
        "ings": ["spinach", "peanut butter", "palm oil", "onion", "tomato", "garlic", "smoked fish"],
        "veg": 0, "base": 3, "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    ("cf", "gozo cassava paste with ngunza"): {
        "ings": ["cassava", "spinach", "peanut butter", "palm oil", "onion", "chili"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },

    # --- SZ (Eswatini) ---
    ("sz", "swazi goat stew"): {
        "ings": ["goat", "onion", "tomato", "garlic", "curry powder", "carrot", "potato"],
        "veg": 0, "base": 1, "meat_bit": 1 << 7, "prot_bit": 1 << 3,
    },
    ("sz", "incwancwa sour porridge"): {
        "ings": ["cornmeal", "sorghum", "sugar", "milk", "butter"],
        "veg": 1, "base": 6, "meat_bit": 0, "prot_bit": 0,
    },
    ("sz", "umncweba dried beef"): {
        "ings": ["beef", "coriander spice", "black pepper", "vinegar", "brown sugar", "garlic"],
        "veg": 0, "base": 1, "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    ("sz", "umbidvo wetintsanga pumpkin greens"): {
        "ings": ["pumpkin", "spinach", "peanut", "onion", "tomato", "vegetable oil"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },
    ("sz", "sishwala thick maize porridge"): {
        "ings": ["cornmeal", "butter", "onion", "tomato", "spinach"],
        "veg": 1, "base": 6, "meat_bit": 0, "prot_bit": 0,
    },

    # --- TM (Turkmenistan) ---
    ("tm", "gutap stuffed flatbread"): {
        "ings": ["flour", "spinach", "pumpkin", "onion", "butter", "black pepper"],
        "veg": 1, "base": 6, "meat_bit": 0, "prot_bit": 0,
    },
    ("tm", "chorek clay-oven bread"): {
        "ings": ["flour", "yeast", "milk", "butter", "sesame seed"],
        "veg": 1, "base": 6, "meat_bit": 0, "prot_bit": 0,
    },
    ("tm", "turkmen plov with dried apricots"): {
        "ings": ["lamb", "rice", "carrot", "onion", "dried apricot", "cumin", "garlic", "vegetable oil"],
        "veg": 0, "base": 1, "meat_bit": 1 << 6, "prot_bit": 1 << 3,
    },
    ("tm", "unash mung bean noodle soup"): {
        "ings": ["noodle", "mung bean", "onion", "yogurt", "mint", "chili", "garlic"],
        "veg": 1, "base": 6, "meat_bit": 0, "prot_bit": 1 << 9,
    },
    ("tm", "dograma shredded bread and lamb soup"): {
        "ings": ["lamb", "bread", "onion", "tomato", "black pepper", "dill"],
        "veg": 0, "base": 1, "meat_bit": 1 << 6, "prot_bit": 1 << 3,
    },

    # --- FO (Faroe Islands) ---
    ("fo", "fiskakokur cod cakes"): {
        "ings": ["cod", "white fish", "potato", "onion", "egg", "flour", "milk", "butter"],
        "veg": 0, "base": 3, "meat_bit": 1 << 14, "prot_bit": 1 << 5,
    },
    ("fo", "faroese salmon tartare"): {
        "ings": ["salmon", "shallot", "dill", "lemon", "caper", "olive oil", "black pepper"],
        "veg": 0, "base": 3, "meat_bit": 1 << 12, "prot_bit": 1 << 5,
    },
    ("fo", "skerpikjot wind-dried mutton"): {
        "ings": ["lamb", "rye flour", "butter", "potato", "black pepper"],
        "veg": 0, "base": 1, "meat_bit": 1 << 6, "prot_bit": 1 << 3,
    },
    ("fo", "raest fermented lamb soup"): {
        "ings": ["lamb", "potato", "rutabaga", "barley", "onion", "carrot"],
        "veg": 0, "base": 1, "meat_bit": 1 << 6, "prot_bit": 1 << 3,
    },
    ("fo", "raestur fiskur and garnatalg"): {
        "ings": ["white fish", "cod", "potato", "butter", "onion", "black pepper"],
        "veg": 0, "base": 3, "meat_bit": 1 << 14, "prot_bit": 1 << 5,
    },

    # --- VU (Vanuatu) ---
    ("vu", "santo coconut crab"): {
        "ings": ["crab", "coconut milk", "lime", "garlic", "ginger", "scallion"],
        "veg": 0, "base": 3, "meat_bit": 1 << 19, "prot_bit": 1 << 6,
    },
    ("vu", "tuluk pork-stuffed cassava"): {
        "ings": ["cassava", "pork", "coconut milk", "onion", "garlic", "ginger"],
        "veg": 0, "base": 2, "meat_bit": 1 << 8, "prot_bit": 1 << 4,
    },
    ("vu", "simboro island cabbage rolls"): {
        "ings": ["cabbage", "cassava", "banana", "coconut milk", "onion", "lime"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },
    ("vu", "bunia earth-oven stew"): {
        "ings": ["chicken", "sweet potato", "taro", "coconut milk", "onion", "tomato", "spinach"],
        "veg": 0, "base": 0, "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    ("vu", "laplap baked taro and coconut pudding"): {
        "ings": ["taro", "sweet potato", "coconut milk", "spinach", "onion", "banana"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },

    # --- SB (Solomon Islands) ---
    ("sb", "solomon islands poi"): {
        "ings": ["taro", "coconut milk", "banana", "lime"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },
    ("sb", "slippery cabbage in coconut"): {
        "ings": ["cabbage", "coconut milk", "onion", "tomato", "garlic", "lime"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },
    ("sb", "motu stone-oven reef fish"): {
        "ings": ["white fish", "coconut milk", "lime", "ginger", "scallion", "tomato", "chili"],
        "veg": 0, "base": 3, "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    ("sb", "ngali nut and taro pudding"): {
        "ings": ["taro", "coconut milk", "macadamia", "brown sugar", "banana"],
        "veg": 1, "base": 7, "meat_bit": 0, "prot_bit": 0,
    },
    ("sb", "solomon islands cassava pudding"): {
        "rename": "Solomon Islands Reef Fish in Coconut Lime",
        "blurb": "Fresh Solomon Islands reef fish cured in bright lime juice with creamy coconut milk, shallot, and chili.",
        "ings": ["white fish", "lime", "coconut milk", "shallot", "cucumber", "chili", "cilantro"],
        "veg": 0, "base": 3, "course": 2, "fmt": 11, "cat": 10, "arch": 12, "lin": 6, "lane": 0, "mins": 18,
        "meat_bit": 1 << 17, "prot_bit": 1 << 5,
        "flav": [130, 95, 210, 155, 145, 55],
    },

    # --- CK (Cook Islands) ---
    ("ck", "curried green pawpaw"): {
        "ings": ["papaya", "coconut milk", "curry powder", "onion", "garlic", "ginger", "lime"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },
    ("ck", "cook islands banana poke"): {
        "ings": ["banana", "arrowroot", "coconut milk", "brown sugar", "vanilla"],
        "veg": 1, "base": 7, "meat_bit": 0, "prot_bit": 0,
    },
    ("ck", "rukau braised taro leaves"): {
        "ings": ["taro", "spinach", "coconut milk", "onion", "garlic", "lime"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },
    ("ck", "umukai earth-oven feast"): {
        "ings": ["pork", "chicken", "sweet potato", "taro", "breadfruit", "coconut milk"],
        "veg": 0, "base": 2, "meat_bit": (1 << 8) | (1 << 0), "prot_bit": (1 << 4) | (1 << 0),
    },
    ("ck", "ika mata coconut-lime tuna"): {
        "ings": ["tuna", "lime", "coconut milk", "red onion", "tomato", "cucumber", "chili"],
        "veg": 0, "base": 3, "meat_bit": 1 << 13, "prot_bit": 1 << 5,
    },

    # --- PW (Palau) ---
    ("pw", "tama sweet fritters"): {
        "ings": ["flour", "sugar", "egg", "milk", "baking powder", "vanilla", "vegetable oil"],
        "veg": 1, "base": 7, "meat_bit": 0, "prot_bit": 0,
    },
    ("pw", "palauan mangrove crab in coconut"): {
        "ings": ["crab", "coconut milk", "garlic", "ginger", "onion", "lime", "chili"],
        "veg": 0, "base": 3, "meat_bit": 1 << 19, "prot_bit": 1 << 6,
    },
    ("pw", "grilled reef fish and taro"): {
        "ings": ["white fish", "taro", "lime", "garlic", "soy sauce", "ginger", "scallion"],
        "veg": 0, "base": 3, "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    ("pw", "cassava and coconut seba"): {
        "ings": ["cassava", "coconut milk", "sugar", "coconut", "vanilla"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },
    ("pw", "demok taro leaf and crab soup"): {
        "ings": ["taro", "crab", "coconut milk", "onion", "ginger", "lime"],
        "veg": 0, "base": 3, "meat_bit": 1 << 19, "prot_bit": 1 << 6,
    },

    # --- LS (Lesotho) ---
    ("ls", "lesotho oxtail potjie"): {
        "ings": ["oxtail", "onion", "carrot", "potato", "tomato", "garlic", "red wine", "thyme"],
        "veg": 0, "base": 1, "meat_bit": 1 << 4, "prot_bit": 1 << 2,
    },
    ("ls", "motoho fermented sorghum porridge"): {
        "ings": ["sorghum", "sugar", "milk", "butter"],
        "veg": 1, "base": 6, "meat_bit": 0, "prot_bit": 0,
    },
    ("ls", "papa and moroho greens"): {
        "ings": ["white cornmeal", "spinach", "onion", "tomato", "vegetable oil", "garlic"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },
    ("ls", "nyekoe sorghum and bean stew"): {
        "ings": ["sorghum", "black-eyed peas", "pumpkin", "onion", "vegetable oil"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 1 << 9,
    },

    # --- GW (Guinea-Bissau) ---
    ("gw", "cafriela grilled lime chicken"): {
        "ings": ["chicken", "lime", "onion", "garlic", "bird eye chili", "bay leaf", "vegetable oil"],
        "veg": 0, "base": 0, "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    ("gw", "siga okra and seafood stew"): {
        "ings": ["okra", "shrimp", "white fish", "palm oil", "onion", "tomato", "garlic", "chili"],
        "veg": 0, "base": 3, "meat_bit": (1 << 17) | (1 << 18), "prot_bit": (1 << 5) | (1 << 6),
    },
    ("gw", "caldo de chabeu palm nut stew"): {
        "ings": ["chicken", "palm oil", "onion", "tomato", "garlic", "lime", "habanero", "rice"],
        "veg": 0, "base": 0, "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    ("gw", "caldo de mancarra peanut stew"): {
        "rename": "Yassa de Frango da Guiné",
        "blurb": "Bissau-Guinean citrus-marinated chicken braised with caramelized onions, Dijon mustard, lime, and chili.",
        "ings": ["chicken", "onion", "lime", "dijon mustard", "garlic", "habanero", "rice", "vegetable oil"],
        "veg": 0, "base": 0, "course": 0, "fmt": 10, "cat": 5, "arch": 4, "lin": 5, "lane": 6, "mins": 50,
        "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },

    # --- ME (Montenegro) ---
    ("me", "kotor crni rizot"): {
        "ings": ["calamari", "rice", "onion", "garlic", "red wine", "olive oil", "parsley", "parmesan"],
        "veg": 0, "base": 3, "meat_bit": 1 << 24, "prot_bit": 1 << 6,
    },
    ("me", "adriatic mussels buzara"): {
        "ings": ["mussel", "garlic", "white wine", "olive oil", "parsley", "breadcrumbs", "tomato"],
        "veg": 0, "base": 3, "meat_bit": 1 << 22, "prot_bit": 1 << 6,
    },
    ("me", "njeguski prsut and cheese"): {
        "ings": ["prosciutto", "smoked ham", "cheese", "olive", "bread", "fig"],
        "veg": 0, "base": 2, "meat_bit": 1 << 8, "prot_bit": (1 << 4) | (1 << 10),
    },
    ("me", "montenegrin kacamak with kajmak"): {
        "ings": ["potato", "cornmeal", "creme fraiche", "butter", "milk", "cheese"],
        "veg": 1, "base": 4, "meat_bit": 0, "prot_bit": 1 << 10,
    },

    # --- XK (Kosovo) ---
    ("xk", "prizren qebapa"): {
        "ings": ["ground beef", "lamb", "onion", "garlic", "paprika", "black pepper", "bread"],
        "veg": 0, "base": 1, "meat_bit": (1 << 4) | (1 << 6), "prot_bit": (1 << 2) | (1 << 3),
    },
    ("xk", "kosovar pite"): {
        "ings": ["phyllo", "flour", "spinach", "cottage cheese", "egg", "yogurt", "butter"],
        "veg": 1, "base": 4, "meat_bit": 0, "prot_bit": 1 << 10,
    },
    ("xk", "speca me maz peppers in cream"): {
        "ings": ["bell pepper", "heavy cream", "creme fraiche", "butter", "garlic", "flour"],
        "veg": 1, "base": 4, "meat_bit": 0, "prot_bit": 0,
    },
    ("xk", "tave prizreni"): {
        "ings": ["lamb", "bell pepper", "tomato", "eggplant", "onion", "garlic", "paprika", "olive oil"],
        "veg": 0, "base": 1, "meat_bit": 1 << 6, "prot_bit": 1 << 3,
    },

    # --- NA (Namibia) ---
    ("na", "kudu biltong"): {
        "ings": ["venison", "coriander spice", "black pepper", "brown sugar", "vinegar", "garlic"],
        "veg": 0, "base": 1, "meat_bit": 1 << 10, "prot_bit": 1 << 2,
    },
    ("na", "oshifima millet porridge"): {
        "ings": ["millet", "cornmeal", "butter", "milk"],
        "veg": 1, "base": 6, "meat_bit": 0, "prot_bit": 0,
    },
    ("na", "omajowa mushroom fry"): {
        "ings": ["wild mushroom", "butter", "garlic", "onion", "parsley", "black pepper"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },

    # --- SL (Sierra Leone) ---
    ("sl", "cassava leaf plasas"): {
        "ings": ["cassava", "palm oil", "peanut butter", "smoked fish", "beef", "onion", "habanero"],
        "veg": 0, "base": 1, "meat_bit": (1 << 4) | (1 << 17), "prot_bit": (1 << 2) | (1 << 5),
    },
    ("sl", "sierra leonean groundnut soup"): {
        "ings": ["chicken", "peanut butter", "tomato paste", "onion", "garlic", "ginger", "habanero", "rice"],
        "veg": 0, "base": 0, "meat_bit": 1 << 0, "prot_bit": 1 << 0,
    },
    ("sl", "krain krain jute leaf stew"): {
        "ings": ["spinach", "okra", "palm oil", "smoked fish", "onion", "habanero", "garlic"],
        "veg": 0, "base": 3, "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },

    # --- SC (Seychelles) ---
    ("sc", "seychellois rougaille"): {
        "ings": ["white fish", "tomato", "onion", "garlic", "ginger", "thyme", "chili", "vegetable oil"],
        "veg": 0, "base": 3, "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    ("sc", "pwason griye grilled snapper"): {
        "ings": ["white fish", "garlic", "ginger", "lime", "chili", "olive oil", "parsley"],
        "veg": 0, "base": 3, "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    ("sc", "kari zourit octopus coconut curry"): {
        "ings": ["octopus", "coconut milk", "curry leaf", "turmeric", "onion", "garlic", "ginger", "cinnamon"],
        "veg": 0, "base": 3, "meat_bit": 1 << 25, "prot_bit": 1 << 6,
    },

    # --- GI (Gibraltar) ---
    ("gi", "crispy fried panissa"): {
        "ings": ["chickpea flour", "olive oil", "garlic", "parsley", "black pepper"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 1 << 9,
    },
    ("gi", "gibraltar calentita chickpea bake"): {
        "ings": ["chickpea flour", "olive oil", "black pepper", "cumin"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 1 << 9,
    },
    ("gi", "rolitos beef and olive rolls"): {
        "rename": "Rosto (Gibraltarian Tomato Pasta Bake)",
        "blurb": "Hearty Gibraltarian penne tossed in slow-simmered pork, tomato, red wine, carrot, mushroom, and Edam sauce.",
        "ings": ["pasta", "pork", "tomato", "carrot", "mushroom", "edam cheese", "red wine", "garlic"],
        "veg": 0, "base": 2, "course": 1, "fmt": 2, "cat": 1, "arch": 3, "lin": 13, "lane": 5, "mins": 65,
        "meat_bit": 1 << 8, "prot_bit": (1 << 4) | (1 << 10),
    },

    # --- LC (Saint Lucia) ---
    ("lc", "lambi grilled conch"): {
        "ings": ["conch", "lime", "garlic", "thyme", "habanero", "butter", "scallion"],
        "veg": 0, "base": 3, "meat_bit": 0, "prot_bit": 1 << 6,
    },
    ("lc", "saltfish accra fritters"): {
        "ings": ["cod", "white fish", "flour", "scallion", "thyme", "garlic", "habanero", "baking powder"],
        "veg": 0, "base": 3, "meat_bit": 1 << 14, "prot_bit": 1 << 5,
    },
    ("lc", "saint lucian bouyon stew"): {
        "ings": ["kidney bean", "pork", "dasheen", "plantain", "pumpkin", "thyme", "garlic", "scallion"],
        "veg": 0, "base": 2, "meat_bit": 1 << 8, "prot_bit": (1 << 4) | (1 << 9),
    },

    # --- MW (Malawi) ---
    ("mw", "kondowole cassava porridge"): {
        "ings": ["cassava", "white cornmeal", "tomato", "onion", "peanut"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 0,
    },
    ("mw", "usipa dried fish stew"): {
        "ings": ["dried fish", "tomato", "onion", "garlic", "vegetable oil", "chili"],
        "veg": 0, "base": 3, "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },
    ("mw", "grilled lake malawi chambo"): {
        "ings": ["white fish", "lemon", "garlic", "paprika", "olive oil", "black pepper", "onion"],
        "veg": 0, "base": 3, "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },

    # --- BI (Burundi) ---
    ("bi", "burundian ibiharage"): {
        "ings": ["kidney bean", "onion", "tomato", "garlic", "palm oil", "vegetable oil"],
        "veg": 1, "base": 5, "meat_bit": 0, "prot_bit": 1 << 9,
    },
    ("bi", "grilled lake tanganyika mukeke"): {
        "ings": ["white fish", "lemon", "garlic", "onion", "chili", "olive oil", "parsley"],
        "veg": 0, "base": 3, "meat_bit": 1 << 17, "prot_bit": 1 << 5,
    },

    # --- ST (São Tomé & Príncipe) ---
    ("st", "arroz doce portuguese sweet rice"): {
        "rename": "Bláblá (São Toméan Roasted Breadfruit & Fish)",
        "blurb": "São Toméan fire-roasted breadfruit served alongside palm-oil grilled reef fish, bright lime, and chili.",
        "ings": ["breadfruit", "white fish", "palm oil", "lime", "garlic", "chili", "onion"],
        "veg": 0, "base": 3, "course": 0, "fmt": 7, "cat": 9, "arch": 7, "lin": 7, "lane": 2, "mins": 35,
        "meat_bit": 1 << 17, "prot_bit": 1 << 5,
        "flav": [135, 115, 165, 185, 140, 48],
    },
}


def main() -> None:
    ap = argparse.ArgumentParser(description="FlavorNet-V15 Round 5 Junk Vocab & Clone Detox")
    ap.add_argument("--apply", action="store_true", help="Write repaired atlas.json and dishes.bin")
    args = ap.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"

    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)
    dishes: list[list[Any]] = atlas["dishes"]
    ings: list[str] = atlas["ingredients"]
    ing_to_id = {nm.lower(): i for i, nm in enumerate(ings)}
    synonyms: dict[str, int] = atlas["synonyms"]
    c_id_by_idx = [c["id"] for c in atlas["countries"]]

    n = len(dishes)
    assert n == dbin.n, f"Length mismatch: atlas={n} dishes.bin={dbin.n}"
    assert len(ings) == 1024, f"Expected 1024 vocab slots, got {len(ings)}"

    stats: Counter[str] = Counter()

    # -----------------------------------------------------------------------
    # PASS 1: Clean the 9 Remaining Active Junk / Foreign-Salt Vocab Slots
    # -----------------------------------------------------------------------
    strip_ids = {ing_to_id[nm] for nm in STRIP_JUNK_VOCAB if nm in ing_to_id}
    remap_ids = {
        ing_to_id[old_nm]: ing_to_id[new_nm]
        for old_nm, new_nm in REMAP_JUNK_VOCAB.items()
        if old_nm in ing_to_id and new_nm in ing_to_id
    }
    pantry_fallbacks = [ing_to_id[x] for x in ("garlic", "onion", "olive oil", "butter", "black pepper") if x in ing_to_id]

    for i, rec in enumerate(dishes):
        orig = rec[7]
        if not any(k in strip_ids or k in remap_ids for k in orig):
            continue
        seen: set[int] = set()
        new_ids: list[int] = []
        for k in orig:
            if k in strip_ids:
                continue
            nk = remap_ids.get(k, k)
            if nk not in seen:
                seen.add(nk)
                new_ids.append(nk)
        if len(new_ids) < 3:
            for pf in pantry_fallbacks:
                if pf not in seen:
                    seen.add(pf)
                    new_ids.append(pf)
                if len(new_ids) >= 3:
                    break
        if new_ids != orig:
            rec[7] = new_ids
            stats["P1_dishes_cleaned_junk_vocab"] += 1

    # -----------------------------------------------------------------------
    # PASS 2 & 3: Repair RU/GE/CA/ET Exact-Clone Pockets + 22 Micro-Countries
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])
        spec = DISH_REPAIRS.get((cid, nf))
        if not spec:
            continue

        changed = False
        new_ing_ids: list[int] = []
        for nm in spec["ings"]:
            k = ing_to_id.get(nm.lower())
            if k is not None and k not in new_ing_ids:
                new_ing_ids.append(k)
        assert len(new_ing_ids) >= 3, f"Too few mapped ings for {(cid, nf)}: {spec['ings']}"
        if rec[7] != new_ing_ids:
            rec[7] = new_ing_ids
            changed = True

        if "rename" in spec and rec[0] != spec["rename"]:
            rec[0] = spec["rename"]
            changed = True
        if "blurb" in spec and rec[6] != spec["blurb"]:
            rec[6] = spec["blurb"]
            changed = True
        if "veg" in spec and rec[5] != spec["veg"]:
            rec[5] = spec["veg"]
            changed = True
        if "base" in spec and rec[3] != spec["base"]:
            rec[3] = spec["base"]
            changed = True
        if "course" in spec and rec[9] != spec["course"]:
            rec[9] = spec["course"]
            if spec["course"] == 3:
                dbin.dish_flags[i] |= 1
            else:
                dbin.dish_flags[i] &= ~1
                dbin.dessert[i] = 0
            changed = True
        if "fmt" in spec and rec[2] != spec["fmt"]:
            rec[2] = spec["fmt"]
            changed = True
        if "cat" in spec and dbin.cat[i] != spec["cat"]:
            dbin.cat[i] = spec["cat"]
            changed = True
        if "arch" in spec and dbin.arch[i] != spec["arch"]:
            dbin.arch[i] = spec["arch"]
            changed = True
        if "lin" in spec and dbin.lineage[i] != spec["lin"]:
            dbin.lineage[i] = spec["lin"]
            changed = True
        if "lane" in spec and rec[10] != spec["lane"]:
            rec[10] = spec["lane"]
            dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], spec["lane"])
            changed = True
        if "mins" in spec and (rec[4] != spec["mins"] or dbin.cook_cal[i] != spec["mins"]):
            rec[4] = spec["mins"]
            dbin.cook_cal[i] = spec["mins"]
            changed = True
        if "flav" in spec and dbin.flav[i] != spec["flav"]:
            dbin.flav[i] = list(spec["flav"])
            changed = True

        # Sync meat & protein bitmasks cleanly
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

        if changed:
            if cid in ("ru", "ge", "ca", "et"):
                stats[f"P2_repaired_{cid}_clone"] += 1
            else:
                stats["P3_repaired_micro_clone"] += 1

    # -----------------------------------------------------------------------
    # PASS 4: Recompute ingCounts & Prune/Repoint Synonyms to Active Slots Only
    # -----------------------------------------------------------------------
    ing_counts = [0] * len(ings)
    for rec in dishes:
        for k in rec[7]:
            if 0 <= k < len(ing_counts):
                ing_counts[k] += 1
    atlas["ingCounts"] = ing_counts
    active_ids = {idx for idx, c in enumerate(ing_counts) if c > 0}
    stats["P4_dead_vocab_slots_total"] = sum(1 for c in ing_counts if c == 0)

    for k_syn in list(synonyms.keys()):
        v = synonyms[k_syn]
        if v in remap_ids:
            synonyms[k_syn] = remap_ids[v]
            stats["P4_synonyms_repointed"] += 1
        elif v in strip_ids or v not in active_ids:
            del synonyms[k_syn]
            stats["P4_synonyms_pruned"] += 1

    # Ensure clean English mappings for remapped slots
    for old_nm, new_nm in REMAP_JUNK_VOCAB.items():
        tid = ing_to_id.get(new_nm)
        if tid is not None and tid in active_ids and old_nm not in ("jalape o",):
            if synonyms.get(old_nm) != tid:
                synonyms[old_nm] = tid

    # -----------------------------------------------------------------------
    # Report Summary & Write
    # -----------------------------------------------------------------------
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== V15 ROUND 5 FIXES ({mode}) | {n:,} dishes | vocab={len(ings)} ===")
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
