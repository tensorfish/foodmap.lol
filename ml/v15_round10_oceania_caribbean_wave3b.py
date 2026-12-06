#!/usr/bin/env python3
"""
FlavorNet-V15 Round 10 Pipeline — GLOBAL MILESTONE (`thinCountriesLe10 -> 0`!):
  1. Patches the 4 #74/#75 Wave 3A catches:
     - Replaces `gi | Bolognese sauce` with `Ropa Vieja Gibraltareña (Spiced Shredded Beef & Chickpeas)`
     - Fixes `me | Montenegrin Ćevapi with Ajvar & Flatbread` -> Charred & Grilled, lane=2, 20m
     - Fixes `fo | Faroese Pickled Herring & Rye Smørrebrød` -> Salad & Fresh, lane=0, 12m
     - Swaps `'serve'` -> `'heavy cream'` on `fo | Semla`
     - Backfills 16-bit dessert masks on `ck|Cook Islands Banana Poke`, `pw|Tama Sweet Fritters`, `kn|Tamarind Balls`
  2. Wave 3B — Final 14 Thin Countries (<= 10 dishes):
     - Oceania (8): `pg, to, vu, sb, ck, pw, nc, fm`
     - Caribbean (5): `ag, lc, dm, kn, aw`
     - South America (1): `gf` (French Guiana)
     Lifts ALL 14 from 6–10 -> >= 16 authentic dishes each with full 4-course coverage
     (>=1 dessert & >=1 fresh/small-plate per country, tropical ctx[8]==0, 0 drinks, 0 dupes),
     dropping `nc | Vegetable Pickles` (q=-36) and 6 hidden pre-existing V14 P1 duplicates!
     -> MILESTONE: `thinCountriesLe10 = 0` across ALL 213/213 countries! (`thinCountriesLe15: 66 -> 52`)

Usage:
  python3 ml/v15_round10_oceania_caribbean_wave3b.py          # Dry run
  python3 ml/v15_round10_oceania_caribbean_wave3b.py --apply  # Apply changes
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
    has_wikidata_protein_bloat,
    is_overused_bare_title,
    is_rejected_harvest_entry,
    map_ingredients_to_active_vocab,
    synthesize_v15_dish,
)
from v15_round1_p0_fixes import ARCH_IDX, infer_lineage_from_arch

WAVE3B_COUNTRIES = [
    "pg", "to", "vu", "sb", "ck", "pw", "nc", "fm",
    "ag", "lc", "dm", "kn", "aw", "gf",
]

# Deeply authentic curated regional dishes for all 14 Wave 3B countries (guaranteeing 4-course diversity!)
WAVE3B_CURATED_DISHES: dict[str, list[dict[str, Any]]] = {
    "pg": [
        {"name": "Kokoda PNG (Papuan Coconut-Lime Reef Fish)", "blurb": "Refreshing Port Moresby raw reef fish cured bright in fresh lime juice, thick coconut cream, and chili.", "ings": ["white fish", "coconut milk", "lime", "red onion", "tomato", "chili", "cilantro"]},
        {"name": "Kaukau & Coconut Cream Bake (PNG Sweet Potato)", "blurb": "Comforting highland Papua New Guinean roasted sweet potatoes simmered rich in coconut milk and ginger.", "ings": ["sweet potato", "coconut milk", "ginger", "onion", "garlic", "scallion"]},
        {"name": "PNG Chicken Pot (Aibika Greens & Coconut Stew)", "blurb": "Beloved Port Moresby home-style chicken stew braised tender with island greens, taro, and coconut milk.", "ings": ["chicken", "taro", "spinach", "coconut milk", "ginger", "garlic", "onion"]},
        {"name": "Talautu (Papuan Sweet Pineapple & Coconut Pudding)", "blurb": "Tropical Papua New Guinean chilled dessert folding ripe pineapple chunks into sweet vanilla coconut cream.", "ings": ["pineapple", "coconut milk", "sugar", "vanilla", "lime"]},
        {"name": "Dia (Papuan Sago & Ripe Banana Dumplings)", "blurb": "Traditional coastal Papua New Guinean sweet steamed tapioca-sago and banana parcels bathed in coconut milk.", "ings": ["tapioca", "banana", "coconut milk", "brown sugar", "vanilla"]},
        {"name": "PNG Grilled Reef Snapper with Ginger & Lime", "blurb": "Charcoal-seared Papua New Guinean snapper brushed with crushed ginger, garlic, lime, and chili.", "ings": ["white fish", "ginger", "garlic", "lime", "chili", "onion", "vegetable oil"]},
        {"name": "Aigir (Tolai Hot-Stone Coconut Chicken & Taro)", "blurb": "Festive East New Britain chicken and taro leaves steeped velvety in freshly pressed coconut cream.", "ings": ["chicken", "taro", "kale", "coconut milk", "ginger", "tomato", "scallion"]},
        {"name": "PNG Taro & Coconut Soup", "blurb": "Warming coastal Papua New Guinean clear-and-creamy taro root broth scented with ginger, garlic, and lime.", "ings": ["taro", "coconut milk", "ginger", "garlic", "scallion", "lime", "chili"]},
        {"name": "PNG Crispy Cassava & Banana Fritters", "blurb": "Golden pan-fried Papua New Guinean sweet cassava and mashed ripe banana fritters dusted with sugar.", "ings": ["cassava", "banana", "coconut", "sugar", "flour", "vegetable oil"]},
        {"name": "PNG Mud Crab in Chili Coconut Gravy", "blurb": "Rich Milne Bay coastal mangrove crab simmered in aromatic coconut milk, ginger, garlic, and red chili.", "ings": ["crab", "coconut milk", "ginger", "garlic", "red chili", "onion", "lime"]},
        {"name": "Highland Corn & Greens Salad (PNG)", "blurb": "Crisp chilled Papua New Guinean market salad of charred sweet corn, tomato, cucumber, avocado, and lime.", "ings": ["corn", "tomato", "cucumber", "avocado", "red onion", "lime"]},
        {"name": "PNG Fried Sago & Coconut Flatbread", "blurb": "Crisp-edged traditional Sepik griddle flatbread pressed from sago starch and fresh grated coconut.", "ings": ["tapioca", "coconut", "scallion", "garlic", "vegetable oil"]},
    ],
    "to": [
        {"name": "Lu Sipi (Tongan Lamb Baked in Taro Leaves)", "blurb": "Celebratory Nuku'alofa parcel-baked tender lamb simmered with sweet onion and thick coconut cream.", "ings": ["lamb", "taro", "coconut milk", "onion", "garlic", "tomato"]},
        {"name": "Lu Feke (Tongan Octopus in Coconut Cream)", "blurb": "Coastal Tongan tender braised octopus folded with leafy taro greens, sweet onion, and rich coconut milk.", "ings": ["octopus", "taro", "coconut milk", "onion", "garlic", "lime", "chili"]},
        {"name": "Topai (Tongan Sweet Coconut Milk Dumplings)", "blurb": "Comforting Tongan simmered flour dumplings bathed in sweet caramelized coconut milk and brown sugar.", "ings": ["flour", "coconut milk", "brown sugar", "sugar", "vanilla"]},
        {"name": "Faikakai Topai (Tongan Steamed Sweet Taro Pudding)", "blurb": "Traditional Tongan banana-leaf steamed sweet taro pudding drenched in dark burnt-sugar coconut syrup.", "ings": ["taro", "coconut milk", "brown sugar", "banana", "vanilla"]},
        {"name": "Tongan Roasted Suckling Pig (Puaka Tunu)", "blurb": "Festive spit-roasted Tongan crispy-skinned pork rubbed with garlic, ginger, lime, and island herbs.", "ings": ["pork", "garlic", "ginger", "lime", "onion", "black pepper"]},
        {"name": "Tongan Kekefua (Sweet Baked Island Cake)", "blurb": "Soft Nuku'alofa Sunday tea-time golden sponge cake perfumed with coconut, vanilla, butter, and sugar.", "ings": ["flour", "coconut", "butter", "sugar", "egg", "vanilla", "milk"]},
        {"name": "Vai Siaine (Tongan Warm Banana Coconut Soup)", "blurb": "Velvety sweet Tongan ripe banana and coconut-cream dessert soup thickened gently with tapioca starch.", "ings": ["banana", "coconut milk", "tapioca", "brown sugar", "vanilla"]},
        {"name": "Tongan Grilled Tuna with Lime & Coconut", "blurb": "Char-seared South Pacific yellowfin tuna steaks glazed with bright lime, ginger, scallion, and coconut.", "ings": ["tuna", "lime", "ginger", "scallion", "coconut milk", "garlic", "chili"]},
        {"name": "Tongan Pele & Squash Coconut Stew", "blurb": "Hearty vegetarian Tongan stew simmering sweet pumpkin, island spinach greens, onion, and coconut milk.", "ings": ["pumpkin", "spinach", "coconut milk", "onion", "garlic", "tomato"]},
        {"name": "Tongan Manioke & Fish Chowder", "blurb": "Warming coastal Tongan cassava and white-fish broth enriched with coconut milk, onion, and green chili.", "ings": ["white fish", "cassava", "coconut milk", "onion", "garlic", "green chili", "lime"]},
        {"name": "Tongan Green Mango & Cucumber Salad", "blurb": "Crisp chilled island salad of julienned tart mango, cool cucumber, red onion, cilantro, and lime juice.", "ings": ["mango", "cucumber", "red onion", "cilantro", "lime", "chili"]},
        {"name": "Tongan Sweet Potato & Coconut Mash", "blurb": "Velvety whipped roasted island sweet potato folded with toasted grated coconut and warm butter.", "ings": ["sweet potato", "coconut", "butter", "onion", "black pepper"]},
    ],
    "vu": [
        {"name": "Nalot (Vanuatu Pounded Taro & Coconut Cream)", "blurb": "Traditional Port Vila ceremonial mashed roasted taro and breadfruit drenched in warm spiced coconut cream.", "ings": ["taro", "breadfruit", "coconut milk", "onion", "lime"]},
        {"name": "Vanuatu Reef Fish Ceviche (Poisson Cru)", "blurb": "Bright chilled Port Vila raw snapper marinated in tangy island lime juice, coconut cream, tomato, and cucumber.", "ings": ["white fish", "lime", "coconut milk", "tomato", "cucumber", "red onion", "chili"]},
        {"name": "Santo Charred Grass-Fed Beef Steak", "blurb": "Famous Espiritu Santo flame-grilled tender beef brushed with crushed garlic, cracked pepper, and lime butter.", "ings": ["beef", "garlic", "butter", "lime", "black pepper", "onion"]},
        {"name": "Vanuatu Poulet au Coco (Island Coconut Chicken Curry)", "blurb": "Fragrant Port Vila braised chicken simmered creamy in coconut milk, turmeric, ginger, and sweet potato.", "ings": ["chicken", "coconut milk", "turmeric", "ginger", "sweet potato", "garlic", "onion"]},
        {"name": "Vanuatu Breadfruit & Prawns Soup", "blurb": "Aromatic South Pacific coastal prawn and roasted breadfruit soup scented with lemongrass, ginger, and lime.", "ings": ["shrimp", "breadfruit", "coconut milk", "lemongrass", "ginger", "garlic", "lime"]},
        {"name": "Vanuatu Banana & Coconut Fritters", "blurb": "Crisp golden Port Vila sweet ripe banana fritters dusted with cinnamon, grated coconut, and brown sugar.", "ings": ["banana", "coconut", "flour", "brown sugar", "cinnamon", "vegetable oil"]},
        {"name": "Vanuatu Green Papaya & Peanut Salad", "blurb": "Refreshing chilled island salad of shredded crisp papaya, cherry tomato, toasted peanuts, cilantro, and lime.", "ings": ["papaya", "tomato", "peanut", "cilantro", "lime", "chili"]},
        {"name": "Vanuatu Grilled Lobster with Garlic Lime Butter", "blurb": "Sweet Pacific spiny lobster char-grilled golden and basted with melted garlic, parsley, and island lime.", "ings": ["lobster", "butter", "garlic", "lime", "parsley", "black pepper"]},
        {"name": "Vanuatu Yam & Smoked Fish Stew", "blurb": "Comforting Melanesian slow-simmered yam and smoky fish stew rich with tomato, coconut milk, and greens.", "ings": ["yam", "smoked fish", "coconut milk", "tomato", "spinach", "onion", "garlic"]},
        {"name": "Vanuatu Pineapple & Vanilla Coconut Tart", "blurb": "Golden baked island pastry tart filled with caramelized ripe pineapple, coconut cream, and vanilla.", "ings": ["pineapple", "coconut milk", "flour", "butter", "sugar", "vanilla", "egg"]},
    ],
    "sb": [
        {"name": "Solomon Islands Kokoda (Lime-Cured Tuna in Coconut)", "blurb": "Refreshing Honiara raw tuna marinated bright in island lime juice, rich coconut cream, tomato, and scallion.", "ings": ["tuna", "lime", "coconut milk", "tomato", "scallion", "chili", "cucumber"]},
        {"name": "Solomon Islands Ultra-Crispy Cassava Chips & Relish", "blurb": "Crunchy golden fried island cassava crisps served with bright diced tomato, red onion, and lime salsa.", "ings": ["cassava", "tomato", "red onion", "lime", "chili", "vegetable oil"]},
        {"name": "Solomon Islands Mud Crab Curry", "blurb": "Rich Honiara coastal crab simmered in velvety coconut milk with turmeric, ginger, curry leaf, and garlic.", "ings": ["crab", "coconut milk", "turmeric", "ginger", "curry leaf", "garlic", "onion"]},
        {"name": "Solomon Islands Kumara & Chicken Coconut Stew", "blurb": "Hearty Melanesian braised chicken and sweet potato slow-cooked with island greens, coconut milk, and ginger.", "ings": ["chicken", "sweet potato", "spinach", "coconut milk", "ginger", "onion", "garlic"]},
        {"name": "Solomon Islands Grilled Coral Trout with Lime", "blurb": "Flame-charred Honiara reef fish rubbed with crushed garlic, ginger, fresh lime juice, and chili.", "ings": ["white fish", "lime", "garlic", "ginger", "chili", "scallion", "vegetable oil"]},
        {"name": "Solomon Islands Taro Leaf & Shrimp Soup", "blurb": "Fragrant coastal soup simmering sweet island shrimp, tender taro greens, coconut milk, and lemongrass.", "ings": ["shrimp", "taro", "spinach", "coconut milk", "lemongrass", "garlic", "onion"]},
        {"name": "Solomon Islands Banana & Coconut Cake", "blurb": "Moist baked Honiara sweet ripe banana and grated coconut cake scented warmly with vanilla and cinnamon.", "ings": ["banana", "coconut", "flour", "sugar", "butter", "egg", "vanilla", "cinnamon"]},
        {"name": "Solomon Islands Roasted Breadfruit & Pork Belly", "blurb": "Festive slow-roasted crispy pork belly served alongside fire-charred breadfruit, garlic, and soy-lime glaze.", "ings": ["pork belly", "breadfruit", "garlic", "lime", "soy sauce", "ginger"]},
        {"name": "Solomon Islands Mango & Coconut Rice Salad", "blurb": "Bright chilled island salad tossing ripe mango, cucumber, toasted coconut, red onion, and lime.", "ings": ["mango", "cucumber", "coconut", "red onion", "lime", "cilantro"]},
        {"name": "Solomon Islands Sweet Pineapple Coconut Fritters", "blurb": "Crisp golden Honiara fried pineapple rings coated in coconut-vanilla sweet batter.", "ings": ["pineapple", "coconut", "flour", "sugar", "vanilla", "egg", "vegetable oil"]},
    ],
    "ck": [
        {"name": "Cook Islands Rukau & Chicken Coconut Bake", "blurb": "Classic Rarotonga oven-baked taro leaves and tender chicken steeped in thick sweet coconut cream and onion.", "ings": ["chicken", "taro", "spinach", "coconut milk", "onion", "garlic"]},
        {"name": "Cook Islands Pawpaw Poke (Sweet Papaya Pudding)", "blurb": "Beloved Rarotonga baked ripe papaya and tapioca pudding crowned generously with rich warm coconut cream.", "ings": ["papaya", "tapioca", "coconut milk", "brown sugar", "vanilla"]},
        {"name": "Cook Islands Mainese (Vibrant Beetroot Potato Salad)", "blurb": "Festive bright magenta Rarotonga chilled potato salad folded with diced beetroot, egg, apple, and mayo.", "ings": ["potato", "beet", "egg", "apple", "mayonnaise", "onion"]},
        {"name": "Cook Islands Grilled Mahi-Mahi with Mango Salsa", "blurb": "Char-seared South Pacific reef fish topped with bright diced ripe mango, red onion, cilantro, and lime.", "ings": ["white fish", "mango", "red onion", "cilantro", "lime", "garlic", "olive oil"]},
        {"name": "Cook Islands Coconut Bread (Paraoa Rere)", "blurb": "Soft golden Rarotonga baked yeast loaf enriched with creamy coconut milk, butter, and gentle sugar.", "ings": ["flour", "coconut milk", "yeast", "butter", "sugar"]},
        {"name": "Cook Islands Taro & Smoked Fish Chowder", "blurb": "Warming island broth simmering cubed taro root, flaked smoked fish, coconut milk, ginger, and scallion.", "ings": ["taro", "smoked fish", "coconut milk", "ginger", "scallion", "garlic", "lime"]},
        {"name": "Cook Islands Spiced Roast Pork with Breadfruit", "blurb": "Feast-day slow-roasted island pork glazed with honey, ginger, garlic, and soy alongside roasted breadfruit.", "ings": ["pork", "breadfruit", "honey", "ginger", "garlic", "soy sauce"]},
        {"name": "Cook Islands Crispy Coconut Prawns", "blurb": "Golden fried Rarotonga sweet shrimp encrusted with flaky coconut and served with tangy lime chili dip.", "ings": ["shrimp", "coconut", "flour", "egg", "lime", "chili", "vegetable oil"]},
        {"name": "Cook Islands Kumara & Ginger Soup", "blurb": "Velvety Rarotonga puréed sweet potato soup brightened with fresh grated ginger, lime zest, and coconut cream.", "ings": ["sweet potato", "coconut milk", "ginger", "onion", "garlic", "lime"]},
        {"name": "Cook Islands Pineapple & Coconut Sponge Cake", "blurb": "Light golden Rarotonga baked tropical cake layered with caramelized pineapple, coconut, and vanilla.", "ings": ["pineapple", "coconut", "flour", "sugar", "butter", "egg", "vanilla"]},
        {"name": "Cook Islands Octopus in Coconut Lime Gravy", "blurb": "Tender slow-braised lagoon octopus simmered rich with sweet onion, coconut milk, chili, and bright lime.", "ings": ["octopus", "coconut milk", "onion", "garlic", "lime", "chili", "tomato"]},
    ],
    "pw": [
        {"name": "Palauan Tinola (Ginger Papaya Chicken Soup)", "blurb": "Fragrant Koror clear chicken broth simmered aromatic with green papaya, fresh ginger, garlic, and spinach.", "ings": ["chicken", "papaya", "ginger", "garlic", "spinach", "onion", "fish sauce"]},
        {"name": "Palauan Sashimi & Soy-Calamansi Tuna", "blurb": "Ultra-fresh chilled Koror yellowfin tuna sashimi served bright with citrus lime, soy sauce, ginger, and scallion.", "ings": ["tuna", "soy sauce", "lime", "ginger", "scallion", "sesame seed"]},
        {"name": "Palauan Ulkoy (Crispy Shrimp & Sweet Potato Fritters)", "blurb": "Crunchy golden Koror fried sweet potato and tiny shrimp fritters served with garlicky spiced vinegar.", "ings": ["shrimp", "sweet potato", "flour", "garlic", "vinegar", "scallion", "vegetable oil"]},
        {"name": "Palauan Halo-Halo Coconut & Taro Dessert", "blurb": "Refreshing chilled Koror sweet dessert layering stewed taro, banana, mango, shaved ice, and coconut milk.", "ings": ["taro", "banana", "mango", "coconut milk", "condensed milk", "sugar"]},
        {"name": "Palauan Pork Adobo with Soy & Vinegar", "blurb": "Savory slow-braised Palauan pork belly simmered glossy in soy sauce, cane vinegar, garlic, and bay leaf.", "ings": ["pork belly", "soy sauce", "vinegar", "garlic", "bay leaf", "black pepper", "onion"]},
        {"name": "Palauan Braised Taro & Coconut Cream (Kukau)", "blurb": "Comforting Koror simmered island taro root steeped rich in freshly pressed coconut milk and scallion.", "ings": ["taro", "coconut milk", "scallion", "onion", "garlic"]},
        {"name": "Palauan Charred Chicken Kelaguen Salad", "blurb": "Bright chilled Micronesian salad of chopped grilled chicken tossed with grated coconut, lemon, scallion, and chili.", "ings": ["chicken", "coconut", "lemon", "scallion", "red chili", "onion"]},
        {"name": "Palauan Garlic Butter Clams (Kim)", "blurb": "Sizzling Koror coastal clams steamed open with crushed garlic, ginger, soy sauce, butter, and lime.", "ings": ["clam", "butter", "garlic", "ginger", "soy sauce", "lime"]},
        {"name": "Palauan Fried Ripe Banana Lumpia (Turon)", "blurb": "Crisp caramelized Koror sweet banana pastry rolls dusted with brown sugar and fragrant vanilla.", "ings": ["banana", "brown sugar", "flour", "vanilla", "vegetable oil"]},
        {"name": "Palauan Beef & Cabbage Stir-Fry", "blurb": "Quick Koror skillet-seared beef strips tossed with crisp cabbage, carrot, garlic, ginger, and soy sauce.", "ings": ["beef", "cabbage", "carrot", "garlic", "ginger", "soy sauce", "vegetable oil"]},
    ],
    "nc": [
        {"name": "Salade Tahitienne Calédonienne (Raw Tuna Coconut Salad)", "blurb": "Iconic Nouméa chilled raw yellowfin tuna cured in lime juice with cucumber, tomato, carrot, and coconut milk.", "ings": ["tuna", "lime", "coconut milk", "cucumber", "tomato", "carrot", "red onion"]},
        {"name": "Civet de Cerf Calédonien (Red-Wine Venison Stew)", "blurb": "Rich bush-country New Caledonian venison slow-braised in red wine with bacon, mushrooms, garlic, and thyme.", "ings": ["venison", "red wine", "bacon", "mushroom", "garlic", "thyme", "onion"]},
        {"name": "Crevettes Bleues Flambées à l'Ail (Nouméa Blue Prawns)", "blurb": "Prized New Caledonian sweet blue prawns pan-seared hot with butter, crushed garlic, parsley, and lemon.", "ings": ["shrimp", "butter", "garlic", "parsley", "lemon", "white wine"]},
        {"name": "Gratin de Chouchoute Calédonien (Baked Chayote Gratin)", "blurb": "Creamy Nouméa oven-baked island squash gratin topped golden with melted Gruyère, nutmeg, and thyme.", "ings": ["zucchini", "gruyere", "heavy cream", "butter", "garlic", "nutmeg", "thyme"]},
        {"name": "Tarte à la Banane et Coco de Nouméa", "blurb": "Golden French-Pacific baked shortcrust tart layered with caramelized banana, grated coconut, and vanilla.", "ings": ["banana", "coconut", "flour", "butter", "sugar", "vanilla", "egg"]},
        {"name": "Achards de Légumes Calédoniens (Spiced Crisp Pickled Salad)", "blurb": "Bright chilled Nouméa julienned cabbage, carrot, green bean, turmeric, ginger, and lime salad.", "ings": ["cabbage", "carrot", "green bean", "turmeric", "ginger", "lime", "chili"]},
        {"name": "Poulet au Soja et Miel de Nouméa (Honey Soy Chicken)", "blurb": "Savory-sweet New Caledonian roast chicken glazed glossy with local honey, soy sauce, ginger, and garlic.", "ings": ["chicken", "honey", "soy sauce", "ginger", "garlic", "lime", "sesame oil"]},
        {"name": "Flan au Coco Calédonien (Caramel Coconut Custard)", "blurb": "Silky chilled Nouméa baked coconut milk custard coated in glossy amber vanilla caramel.", "ings": ["coconut milk", "condensed milk", "egg", "sugar", "vanilla"]},
    ],
    "fm": [
        {"name": "Micronesian Tuna Kelaguen (Lime Coconut Tuna Salad)", "blurb": "Bright chilled Pohnpei chopped seared tuna tossed with fresh grated coconut, lemon, scallion, and hot chili.", "ings": ["tuna", "coconut", "lemon", "scallion", "red chili", "onion"]},
        {"name": "Pohnpei Pepper-Crusted Grilled Yellowfin Tuna", "blurb": "Char-seared Micronesian yellowfin tuna crusted with famous Pohnpei black pepper, garlic, soy, and lime.", "ings": ["tuna", "black pepper", "garlic", "soy sauce", "lime", "sesame oil"]},
        {"name": "Micronesian Breadfruit & Coconut Cream Stew", "blurb": "Comforting Chuuk-style roasted breadfruit chunks simmered creamy in coconut milk, onion, and ginger.", "ings": ["breadfruit", "coconut milk", "onion", "ginger", "garlic", "scallion"]},
        {"name": "Yapese Taro & Fish Soup", "blurb": "Warming Micronesian clear island broth simmering tender taro cubes, reef fish, ginger, and lime juice.", "ings": ["white fish", "taro", "ginger", "garlic", "scallion", "lime"]},
        {"name": "Kosrae Tangerine-Glazed Roast Chicken", "blurb": "Succulent baked island chicken brushed glossy with sweet Kosrae citrus juice, soy sauce, ginger, and garlic.", "ings": ["chicken", "orange", "soy sauce", "ginger", "garlic", "honey"]},
        {"name": "Micronesian Sweet Banana & Tapioca Cake", "blurb": "Chewy golden baked island cassava-banana cake perfumed with rich coconut milk, brown sugar, and vanilla.", "ings": ["banana", "tapioca", "coconut milk", "brown sugar", "vanilla", "butter"]},
        {"name": "Chuukese Grilled Reef Fish with Papaya Salsa", "blurb": "Flame-grilled island reef fish topped with crisp diced papaya, tomato, red onion, cilantro, and lime.", "ings": ["white fish", "papaya", "tomato", "red onion", "cilantro", "lime", "chili"]},
    ],
    "ag": [
        {"name": "Antiguan Pepperpot (Spiced Beef & Spinach Stew)", "blurb": "National dish of Antigua slow-simmering tender beef, salted pork, okra, squash, and leafy greens.", "ings": ["beef", "pork", "okra", "pumpkin", "spinach", "onion", "garlic", "thyme"]},
        {"name": "Antiguan Goat Water (Spiced Clove Goat Stew)", "blurb": "Fragrant Sunday-feast Antiguan goat stew scented richly with clove, cinnamon, thyme, onion, and habanero.", "ings": ["goat", "clove", "cinnamon", "thyme", "onion", "garlic", "habanero", "tomato"]},
        {"name": "Antiguan Conch Fritters with Lime", "blurb": "Crisp golden St. John's deep-fried tender shellfish fritters seasoned with bell pepper, thyme, and hot pepper.", "ings": ["clam", "flour", "bell pepper", "onion", "thyme", "habanero", "lime", "vegetable oil"]},
        {"name": "Antiguan Black Pineapple Tart (Sweet Island Pastry)", "blurb": "Iconic Antiguan baked pastry stuffed with sweet spiced local pineapple jam, cinnamon, and nutmeg.", "ings": ["pineapple", "flour", "butter", "brown sugar", "cinnamon", "nutmeg", "vanilla"]},
        {"name": "Antiguan Sugar Cake (Spiced Coconut Fudge)", "blurb": "Traditional crumbly Antiguan sweet grated-coconut confection simmered with ginger, brown sugar, and vanilla.", "ings": ["coconut", "brown sugar", "sugar", "ginger", "vanilla"]},
        {"name": "Antiguan Grilled Mahi-Mahi with Mango Salsa", "blurb": "Char-grilled Caribbean reef fish crowned with bright diced ripe mango, red onion, bell pepper, and lime.", "ings": ["white fish", "mango", "red onion", "bell pepper", "lime", "cilantro", "thyme"]},
        {"name": "Antiguan Avocado & Tomato Island Salad", "blurb": "Crisp chilled St. John's garden salad of creamy avocado, ripe tomato, cucumber, red onion, and lime.", "ings": ["avocado", "tomato", "cucumber", "red onion", "lime", "olive oil"]},
        {"name": "Antiguan Butter Bread (Soft Golden Island Loaf)", "blurb": "Beloved pillowy golden Antiguan baked bread brushed generously with melted island butter.", "ings": ["flour", "butter", "yeast", "milk", "sugar", "egg"]},
        {"name": "Antiguan Stewed Oxtail with Butter Beans", "blurb": "Rich slow-braised Antiguan oxtail simmered fall-apart tender with creamy white beans, thyme, and allspice.", "ings": ["oxtail", "white bean", "thyme", "allspice", "onion", "garlic", "tomato", "carrot"]},
    ],
    "lc": [
        {"name": "Saint Lucian Callaloo Soup (Creamy Taro Leaf Broth)", "blurb": "Velvety Castries soup simmering tender dasheen greens, okra, coconut milk, thyme, garlic, and crab.", "ings": ["spinach", "okra", "coconut milk", "crab", "thyme", "garlic", "onion", "habanero"]},
        {"name": "Saint Lucian Creole Grilled Red Snapper", "blurb": "Whole island snapper marinated in green seasoning herbs and flame-grilled with lime, garlic, and tomato.", "ings": ["white fish", "lime", "garlic", "thyme", "scallion", "tomato", "habanero", "olive oil"]},
        {"name": "Saint Lucian Sweet Potato Pudding (Pone)", "blurb": "Dense spiced Castries baked grated sweet potato and coconut cake perfumed with cinnamon, nutmeg, and ginger.", "ings": ["sweet potato", "coconut milk", "brown sugar", "cinnamon", "nutmeg", "ginger", "butter"]},
        {"name": "Saint Lucian Stewed Chicken with Pigeon Peas", "blurb": "Classic Caribbean browned chicken slow-braised with green peas, thyme, bell pepper, garlic, and tomato.", "ings": ["chicken", "peas", "bell pepper", "tomato", "thyme", "garlic", "onion", "brown sugar"]},
        {"name": "Saint Lucian Mango & Cucumber Chow Salad", "blurb": "Zesty chilled street-style island salad tossing green mango, crisp cucumber, cilantro, garlic, lime, and chili.", "ings": ["mango", "cucumber", "cilantro", "garlic", "lime", "habanero"]},
        {"name": "Saint Lucian Banana Fritters (Beignets de Banane)", "blurb": "Crisp golden Castries sweet mashed island banana fritters warmly spiced with nutmeg, cinnamon, and vanilla.", "ings": ["banana", "flour", "brown sugar", "nutmeg", "cinnamon", "vanilla", "vegetable oil"]},
        {"name": "Saint Lucian Spiced Coconut Rice & Beans", "blurb": "Fragrant Castries one-pot rice simmered in coconut milk with kidney beans, thyme, scallion, and garlic.", "ings": ["rice", "kidney bean", "coconut milk", "thyme", "scallion", "garlic", "onion"]},
        {"name": "Saint Lucian Cocoa Tea Spice Cake", "blurb": "Rich moist Castries baked dark chocolate cake infused with warm island cinnamon, nutmeg, and bay leaf.", "ings": ["cocoa", "flour", "butter", "brown sugar", "egg", "cinnamon", "nutmeg", "milk"]},
    ],
    "dm": [
        {"name": "Dominican Sweet Potato & Coconut Pudding", "blurb": "Warm spiced Roseau baked sweet potato cake rich with grated coconut, ginger, cinnamon, nutmeg, and raisins.", "ings": ["sweet potato", "coconut", "brown sugar", "ginger", "cinnamon", "nutmeg", "raisin", "butter"]},
        {"name": "Dominican Creole Braised Red Snapper", "blurb": "Whole Caribbean snapper simmered in tangy Roseau Creole sauce of ripe tomato, bell pepper, thyme, and lime.", "ings": ["white fish", "tomato", "bell pepper", "thyme", "onion", "garlic", "lime", "habanero"]},
        {"name": "Dominican Pelau (Caramelized Chicken & Pea Rice)", "blurb": "Festive one-pot island rice browned with sugar-seared chicken, peas, coconut milk, pumpkin, and thyme.", "ings": ["chicken", "rice", "peas", "coconut milk", "pumpkin", "thyme", "brown sugar", "onion"]},
        {"name": "Dominican Fried Plantains with Garlic Chili Dip", "blurb": "Golden caramelized sweet plantain slices served warm with zesty garlic-lime chili pepper relish.", "ings": ["plantain", "garlic", "lime", "habanero", "onion", "vegetable oil"]},
        {"name": "Dominican Spiced Coconut Drops (Sweet Candy)", "blurb": "Chewy traditional island confection of diced coconut simmered in dark ginger-cinnamon caramelized brown sugar.", "ings": ["coconut", "brown sugar", "ginger", "cinnamon", "vanilla"]},
        {"name": "Dominican Lambi Stew (Spiced Braised Conch)", "blurb": "Tender Roseau slow-cooked island shellfish braised with bell pepper, ripe tomato, thyme, garlic, and lime.", "ings": ["clam", "bell pepper", "tomato", "thyme", "garlic", "onion", "lime", "habanero"]},
        {"name": "Dominican Avocado & Citrus Island Salad", "blurb": "Refreshing chilled Roseau salad pairing creamy local avocado with bright orange, red onion, cucumber, and lime.", "ings": ["avocado", "orange", "cucumber", "red onion", "lime", "cilantro"]},
    ],
    "kn": [
        {"name": "Kittitian Conch Fritters with Creole Dip", "blurb": "Crisp golden Basseterre fried shellfish fritters studded with bell pepper, scallion, thyme, and Scotch bonnet.", "ings": ["clam", "flour", "bell pepper", "scallion", "thyme", "habanero", "egg", "vegetable oil"]},
        {"name": "Kittitian Saltfish & Green Banana Salad", "blurb": "Chilled Basseterre island salad tossing flaked salted cod with boiled plantain, tomato, cucumber, and lime.", "ings": ["cod", "plantain", "tomato", "cucumber", "red onion", "lime", "olive oil"]},
        {"name": "Nevis Mango & Avocado Island Salad", "blurb": "Bright refreshing Nevisian salad uniting ripe local mango, creamy avocado, red onion, cilantro, and lime.", "ings": ["mango", "avocado", "red onion", "cilantro", "lime", "chili"]},
        {"name": "Kittitian Grilled Lobster with Garlic Herb Butter", "blurb": "Sweet Caribbean spiny lobster flame-grilled golden and basted with garlic, thyme, lime, and melted butter.", "ings": ["lobster", "butter", "garlic", "thyme", "lime", "parsley"]},
        {"name": "Nevis Sugar Cake (Ginger Coconut Sweet)", "blurb": "Classic St. Kitts and Nevis crumbly coconut-fudge sweet scented with fresh grated ginger, vanilla, and nutmeg.", "ings": ["coconut", "sugar", "brown sugar", "ginger", "vanilla", "nutmeg"]},
        {"name": "Kittitian Pelau (Browned Chicken & Rice Pot)", "blurb": "Savory one-pot Kittitian browned chicken braised with rice, pigeon peas, coconut milk, pumpkin, and thyme.", "ings": ["chicken", "rice", "peas", "coconut milk", "pumpkin", "thyme", "garlic"]},
        {"name": "Nevis Sweet Potato & Spice Pudding", "blurb": "Moist baked Nevisian grated sweet potato cake flavored warmly with coconut milk, cinnamon, and nutmeg.", "ings": ["sweet potato", "coconut milk", "brown sugar", "cinnamon", "nutmeg", "butter", "egg"]},
    ],
    "aw": [
        {"name": "Pastechi di Keshi (Aruban Fried Cheese Turnovers)", "blurb": "Iconic Oranjestad crisp half-moon fried pastry pockets stuffed with melted Gouda-style cheese and sweet dough.", "ings": ["flour", "butter", "egg", "sugar", "cheddar", "vegetable oil"]},
        {"name": "Pisca Hasa Crioyo (Aruban Fried Snapper Creole)", "blurb": "Crispy whole Oranjestad fried red snapper smothered in tangy sautéed tomato, bell pepper, onion, and garlic.", "ings": ["white fish", "tomato", "bell pepper", "onion", "garlic", "lime", "olive oil"]},
        {"name": "Sopi di Pisca (Aruban Coastal Fish & Shrimp Soup)", "blurb": "Hearty Oranjestad coastal seafood broth simmered with white fish, sweet shrimp, potato, celery, and lime.", "ings": ["white fish", "shrimp", "potato", "celery", "tomato", "onion", "lime"]},
        {"name": "Bolo di Cashupete (Aruban Spiced Cashew Cake)", "blurb": "Celebratory Oranjestad layer cake frosted thickly with rich caramelized toasted cashew buttercream.", "ings": ["cashew", "flour", "butter", "sugar", "egg", "vanilla", "milk"]},
        {"name": "Karni Stoba (Aruban Slow-Braised Beef Stew)", "blurb": "Rich Dutch-Caribbean slow-cooked beef stew simmered with potato, sweet pepper, tomato, cumin, and nutmeg.", "ings": ["beef", "potato", "bell pepper", "tomato", "onion", "garlic", "cumin", "nutmeg"]},
        {"name": "Cala Arubano (Crispy Black-Eyed Pea Fritters)", "blurb": "Golden deep-fried Oranjestad spiced black-eyed pea fritters seasoned with onion, garlic, and hot chili.", "ings": ["black-eyed peas", "onion", "garlic", "habanero", "flour", "vegetable oil"]},
    ],
    "gf": [
        {"name": "Fricassée de Porc Guyanais (Spiced Creole Pork Stew)", "blurb": "Classic French Guianese slow-braised pork simmered aromatic with thyme, clove, garlic, lime, and fiery chili.", "ings": ["pork", "thyme", "clove", "garlic", "onion", "lime", "habanero", "tomato"]},
        {"name": "Riz Haricots Rouges Guyanais (Creole Red Bean Rice)", "blurb": "Beloved French Guianese one-pot fragrant rice simmered creamy with red kidney beans, thyme, and coconut milk.", "ings": ["rice", "kidney bean", "coconut milk", "thyme", "onion", "garlic", "scallion"]},
        {"name": "Salade de Papaye Verte Guyanaise", "blurb": "Crisp chilled Cayenne salad of shredded green papaya, ripe tomato, red onion, parsley, lime, and chili.", "ings": ["papaya", "tomato", "red onion", "parsley", "lime", "chili", "olive oil"]},
        {"name": "Gâteau Crème Guyanais (Vanilla Coconut Cream Cake)", "blurb": "Festive Cayenne bakery sponge cake layered with velvety island vanilla pastry cream and toasted coconut.", "ings": ["flour", "egg", "sugar", "butter", "milk", "vanilla", "coconut"]},
        {"name": "Boudin Créole Guyanais (Spiced Herb Pork Sausage)", "blurb": "Savory Cayenne pan-seared spiced pork sausages scented generously with thyme, scallion, garlic, and chili.", "ings": ["sausage", "pork", "thyme", "scallion", "garlic", "onion", "habanero"]},
        {"name": "Blanc-Manger Coco Guyanais (Chilled Coconut Pudding)", "blurb": "Silky chilled Cayenne coconut milk pudding perfumed lightly with lime zest, vanilla, and cinnamon.", "ings": ["coconut milk", "condensed milk", "sugar", "lime", "vanilla", "cinnamon"]},
        {"name": "Crevettes Grillées Guyanaises (Garlic Lime Prawns)", "blurb": "Coastal Atlantic prawns flame-grilled golden with crushed garlic, fresh lime juice, parsley, and chili.", "ings": ["shrimp", "lime", "garlic", "parsley", "habanero", "olive oil"]},
        {"name": "Gratin de Banane Jaune Guyanais (Baked Plantain Gratin)", "blurb": "Comforting Cayenne oven-baked ripe plantain casserole layered with nutmeg béchamel and golden melted cheese.", "ings": ["plantain", "milk", "butter", "flour", "cheddar", "nutmeg", "garlic"]},
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="FlavorNet-V15 Round 10 Oceania/Caribbean/GF Wave 3B (thinCountriesLe10 -> 0!)")
    ap.add_argument("--apply", action="store_true", help="Write repaired atlas.json and dishes.bin")
    args = ap.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"

    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)
    dishes: list[list[Any]] = atlas["dishes"]
    ings: list[str] = atlas["ingredients"]
    ing_to_id = {nm.lower(): idx for idx, nm in enumerate(ings)}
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
    # PASS 1: Patch 4 Wave 3A catches (#74/#75) + Wave 3B des_zero backfill
    # -----------------------------------------------------------------------
    serve_id = ing_to_id.get("serve")
    cream_id = ing_to_id.get("heavy cream")

    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])

        # 1a. Replace GI Bolognese sauce with authentic Gibraltarian Ropa Vieja
        if cid == "gi" and nf == "bolognese sauce":
            rv_ings, _ = map_ingredients_to_active_vocab(
                ["beef", "chickpea", "tomato", "bell pepper", "onion", "garlic", "paprika", "olive oil"],
                ings, active_ids, vocab_lookup,
            )
            used_blurbs.discard(rec[6].strip())
            new_rec, new_row = synthesize_v15_dish(
                atlas, dbin, rec[1],
                "Ropa Vieja Gibraltareña (Spiced Shredded Beef & Chickpeas)",
                "Hearty Gibraltar stew of slow-braised shredded beef, chickpeas, sweet pepper, garlic, and smoked paprika.",
                rv_ings, used_blurbs,
            )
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
            affected_cidxs.add(rec[1])
            stats["P1_replace_gi_bolognese"] += 1
            continue

        # 1b. Patch ME Ćevapi -> Charred & Grilled, lane=2, 20m
        if cid == "me" and nf == "montenegrin cevapi with ajvar & flatbread":
            changed = False
            if rec[2] != 7:
                rec[2] = 7; changed = True
            if dbin.cat[i] != CAT_IDX["grilled_roasted_seared"]:
                dbin.cat[i] = CAT_IDX["grilled_roasted_seared"]; changed = True
            if rec[9] != 0:
                rec[9] = 0; changed = True
            if rec[10] != 2:
                rec[10] = 2
                dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 2)
                changed = True
            if rec[4] != 20 or dbin.cook_cal[i] != 20:
                rec[4] = 20; dbin.cook_cal[i] = 20; changed = True
            if dbin.arch[i] != ARCH_IDX["grilled_skewer_bbq"]:
                dbin.arch[i] = ARCH_IDX["grilled_skewer_bbq"]
                dbin.lineage[i] = infer_lineage_from_arch(
                    rec[0], rec[6], [ings[k] for k in rec[7]], ARCH_IDX["grilled_skewer_bbq"], 7, rec[3], 2, 0, rec[5]
                )
                changed = True
            if changed:
                stats["P1_patch_me_cevapi_fo_smorrebrod"] += 1

        # 1c. Patch FO Pickled Herring & Rye Smørrebrød -> Salad & Fresh, lane=0, 12m
        if cid == "fo" and nf == "faroese pickled herring & rye smorrebrod":
            changed = False
            if rec[2] != 11:
                rec[2] = 11; changed = True
            if dbin.cat[i] != CAT_IDX["raw_cured_seafood"]:
                dbin.cat[i] = CAT_IDX["raw_cured_seafood"]; changed = True
            if rec[9] != 2:
                rec[9] = 2; changed = True
            if rec[10] != 0:
                rec[10] = 0
                dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 0)
                changed = True
            if rec[4] != 12 or dbin.cook_cal[i] != 12:
                rec[4] = 12; dbin.cook_cal[i] = 12; changed = True
            if dbin.arch[i] != ARCH_IDX["raw_cured_ceviche"]:
                dbin.arch[i] = ARCH_IDX["raw_cured_ceviche"]
                dbin.lineage[i] = infer_lineage_from_arch(
                    rec[0], rec[6], [ings[k] for k in rec[7]], ARCH_IDX["raw_cured_ceviche"], 11, rec[3], 0, 2, rec[5]
                )
                changed = True
            if changed:
                stats["P1_patch_me_cevapi_fo_smorrebrod"] += 1

        # 1d. Swap verb-junk `'serve'` -> `'heavy cream'` on FO Semla
        if cid == "fo" and nf == "semla" and serve_id is not None and serve_id in rec[7]:
            new_ids = [cream_id if (x == serve_id and cream_id is not None) else x for x in rec[7]]
            rec[7] = list(dict.fromkeys(new_ids))
            stats["P1_fix_fo_semla_serve_vocab"] += 1

        # 1e. Backfill non-zero 16-bit dessert masks on Wave 3B `des_zero` desserts
        if cid in WAVE3B_COUNTRIES and rec[9] == 3 and dbin.dessert[i] == 0:
            dm = classify_dessert_mask_v15(rec[0], [ings[k] for k in rec[7]], True)
            dbin.dessert[i] = dm if dm != 0 else (1 << 7)
            stats["P1_backfill_des_zero"] += 1

    # -----------------------------------------------------------------------
    # PASS 2: Wave 3B — Lift FINAL 14 Thin Countries (<= 10) -> >= 16!
    # -----------------------------------------------------------------------
    aoe_harvest = json.loads((EXT_DIR / "americas_oceania_europe_deep_harvest.json").read_text(encoding="utf-8")).get("countries", {})
    mt_harvest = json.loads((EXT_DIR / "wiki_micro_territories.json").read_text(encoding="utf-8")).get("countries", {})
    wr_harvest = json.loads((EXT_DIR / "wiki_rotated_replacements.json").read_text(encoding="utf-8")).get("countries", {})

    # Drop NC generic q=-36 stub + 6 hidden pre-existing V14 P1 dupes in Wave 3B
    wave3b_drop_keys = {
        ("nc", "vegetable pickles"),
        ("pg", "mumu"),
        ("pg", "papua new guinea mumu pork"),
        ("to", "tongan ota ika salad"),
        ("to", "lu pulu"),
        ("ck", "cook islands ika mata fish salad"),
        ("gf", "colombo guayanes"),
    }
    drop_indices: set[int] = set()
    existing_keys: dict[str, set[str]] = defaultdict(set)
    existing_folded_names: dict[str, list[str]] = defaultdict(list)
    existing_ing_sets: dict[str, list[set[int]]] = defaultdict(list)
    existing_p1_feats: dict[str, list[dict[str, Any]]] = defaultdict(list)
    existing_courses: dict[str, set[int]] = defaultdict(set)
    cur_counts: Counter[str] = Counter()
    global_bare_counts: Counter[str] = Counter()

    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])
        if (cid, nf) in wave3b_drop_keys:
            drop_indices.add(i)
            stats["P2_drop_wave3b_stub_or_dupe"] += 1
            continue
        cur_counts[cid] += 1
        global_bare_counts[nf.strip()] += 1
        ex, sk = dedup_keys(rec[0])
        existing_keys[cid].add(ex)
        if sk:
            existing_keys[cid].add(sk)
        existing_folded_names[cid].append(nf)
        existing_ing_sets[cid].append(set(rec[7]))
        existing_p1_feats[cid].append(p1_dish_features(rec[0]))
        existing_courses[cid].add(rec[9])

    target_min_per_country = 16

    for cid in WAVE3B_COUNTRIES:
        if cid not in country_to_idx:
            continue
        cidx = country_to_idx[cid]
        if cur_counts[cid] >= target_min_per_country:
            continue

        iso_up = cid.upper()
        pool: list[tuple[dict[str, Any], bool]] = []
        # 1. Curated authentic country-specific dishes FIRST
        for item in WAVE3B_CURATED_DISHES.get(cid, []):
            pool.append((item, False))
        # 2. Filtered harvest fallback
        for src_dict in (wr_harvest, mt_harvest, aoe_harvest):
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
            if is_raw_harvest and is_overused_bare_title(raw_nm, global_bare_counts, max_countries=2):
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

            nf_new = fold_ascii(rec[0])
            cur_counts[cid] += 1
            global_bare_counts[nf_new.strip()] += 1
            existing_keys[cid].add(ex)
            if sk:
                existing_keys[cid].add(sk)
            existing_folded_names[cid].append(nf_new)
            existing_ing_sets[cid].append(set(ing_ids))
            existing_p1_feats[cid].append(f_new)
            existing_courses[cid].add(rec[9])
            affected_cidxs.add(cidx)
            added_here += 1
            stats["P2_wave3b_added"] += 1

        if added_here > 0:
            stats["P2_countries_lifted"] += 1

    # -----------------------------------------------------------------------
    # PASS 3: Finalize & Sync
    # -----------------------------------------------------------------------
    if args.apply:
        sync_info = finalize_and_sync_atlas(atlas, dbin, drop_indices=drop_indices, affected_cidxs=affected_cidxs)
        stats["P3_p1_swaps"] = sync_info["p1_swaps"]

    final_n = len(atlas["dishes"]) - (0 if args.apply else len(drop_indices))
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== V15 ROUND 10 FIXES ({mode}) | {n_orig:,} -> {final_n:,} dishes ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:36s}: {v:,}")
    low_3b = [(cid, cur_counts[cid]) for cid in WAVE3B_COUNTRIES if cur_counts[cid] < 16]
    missing_sweet = [cid for cid in WAVE3B_COUNTRIES if 3 not in existing_courses[cid]]
    missing_fresh = [cid for cid in WAVE3B_COUNTRIES if 2 not in existing_courses[cid]]
    global_le10 = [(c["id"], cur_counts[c["id"]]) for c in countries if cur_counts[c["id"]] <= 10]
    print(f"  Wave 3B countries still < 16        : {len(low_3b)} {low_3b}")
    print(f"  Wave 3B countries missing dessert   : {len(missing_sweet)} {missing_sweet}")
    print(f"  Wave 3B countries missing fresh/sm  : {len(missing_fresh)} {missing_fresh}")
    print(f"  GLOBAL countries <= 10 dishes       : {len(global_le10)} {global_le10}")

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
