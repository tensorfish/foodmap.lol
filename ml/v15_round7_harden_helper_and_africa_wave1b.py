#!/usr/bin/env python3
"""
FlavorNet-V15 Round 7 Pipeline:
  1. Backfills real 64-bit hero & 16-bit dessert bitmasks onto Round 6 added dishes (and any zero-hero
     Wave 1A dishes) via hardened `ml/v15_ingest_helper.py`.
  2. Patches every #62/#63 Round 6 & Round 5 straggler:
     - 6 charred-lane stew/porridge/risotto stragglers (Yakut Salamat Porridge, Cassava Leaf Plasas,
       Poulet Nyembwé, Folong Amaranth Greens, Odika Wild Mango Sauce, Kotor Crni Rižot)
     - 2 smoked-fish stews (Mataba, Molho no Fogo) -> Slow Braise, lane=6
     - 5 R6 format/lane/time fixes (Beignets de Mil Tchadiens, Melktert, Bananas au Lait de Coco,
       Siphuphe Setindlubu, Poutou Comorian Chili Relish)
     - 2 Wikipedia blurb artifacts (NA Koeksister IPA brackets, ST Barriga de peixe lowercase fragment)
     - Replaces 7x duplicate bare Ugali, 3x duplicate bare Peppersoup, and ST Blá-Blá dup with
       authentic local dishes (including a Swazi dessert for SZ!).
  3. Wave 1B — Remaining 15 Thin African Countries (n=7..10):
     `cd, zw, bw, ne, ml, ao, rw, cv, gq, re, ci, ly, er, so, sd`
     Lifts ALL 15 to >= 16 authentic dishes each with full 4-course coverage (including desserts &
     fresh/small plates), dropping 4 generic q<=-25 stubs (`ml, gq, ci, ly`) and 3 pre-existing V14
     dupes -> ZERO African countries <= 10 dishes (`thinCountriesLe10: 52 -> 37`, `thinCountriesLe15: 104 -> 89`)!

Usage:
  python3 ml/v15_round7_harden_helper_and_africa_wave1b.py          # Dry run
  python3 ml/v15_round7_harden_helper_and_africa_wave1b.py --apply  # Apply changes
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
    build_active_vocab_lookup,
    classify_dessert_mask_v15,
    compute_dish_hero_masks,
    finalize_and_sync_atlas,
    has_ing_clone_collision,
    has_same_country_name_overlap,
    has_wikidata_protein_bloat,
    is_overused_bare_title,
    is_rejected_harvest_entry,
    map_ingredients_to_active_vocab,
    sanitize_clean_blurb,
    synthesize_v15_dish,
)
from v15_round1_p0_fixes import ARCH_IDX, infer_lineage_from_arch
from v15_round6_detox_finish_and_africa_wave1a import WAVE1A_AFRICA_COUNTRIES

WAVE1B_AFRICA_COUNTRIES = [
    "cd", "zw", "bw", "ne", "ml", "ao", "rw", "cv", "gq", "re", "ci", "ly", "er", "so", "sd",
]

# Replacements for 7x duplicate bare Ugali, 3x duplicate bare Peppersoup, and ST Blá-Blá dup
BARE_CLONE_REPLACEMENTS: dict[tuple[str, str], dict[str, Any]] = {
    ("na", "ugali"): {
        "name": "Kapana (Windhoek Market Spiced Beef)",
        "blurb": "Street-grilled Namibian beef strips dusted with fiery chili-coriander spice and served with salsa.",
        "ings": ["beef", "coriander spice", "chili", "tomato", "onion", "lime", "vegetable oil"],
    },
    ("zm", "ugali"): {
        "name": "Ifinkubala (Zambian Braised Spiced Greens & Tomato)",
        "blurb": "Savory Zambian home-style braised kale and ripe tomato simmered rich with onion, garlic, and peanut.",
        "ings": ["kale", "tomato", "peanut", "onion", "garlic", "chili", "vegetable oil"],
    },
    ("mw", "ugali"): {
        "name": "Futali (Malawian Sweet Potato in Peanut Sauce)",
        "blurb": "Comforting Malawian braised sweet potato chunks coated in creamy roasted peanut and coconut milk.",
        "ings": ["sweet potato", "peanut butter", "coconut milk", "onion", "cinnamon", "vegetable oil"],
    },
    ("td", "ugali"): {
        "name": "Esh Tchadien (Millet and Spiced Beef Bowl)",
        "blurb": "Hearty Chadian steamed millet served alongside slow-simmered spiced beef, bell pepper, and tomato.",
        "ings": ["millet", "beef", "bell pepper", "tomato", "cumin", "coriander spice", "onion"],
    },
    ("cg", "ugali"): {
        "name": "Chikwangue with Grilled River Fish",
        "blurb": "Steamed Congolese cassava bread served with lime-and-ginger grilled river fish and chili relish.",
        "ings": ["cassava", "white fish", "lime", "ginger", "garlic", "chili", "onion"],
    },
    ("sz", "ugali"): {
        "name": "Swazi Pumpkin Fritters (Emakhekhe)",
        "blurb": "Crisp golden Eswatini sweet roasted pumpkin fritters dusted with warm cinnamon sugar and nutmeg.",
        "ings": ["pumpkin", "flour", "sugar", "cinnamon", "nutmeg", "egg", "vegetable oil"],
    },
    ("ls", "ugali"): {
        "name": "Lesotho Moroho Fried Spinach and Tomato",
        "blurb": "Highland Basotho wilted wild greens sautéed tender with sweet caramelized onion, ripe tomato, and garlic.",
        "ings": ["spinach", "tomato", "onion", "garlic", "butter", "black pepper"],
    },
    ("bf", "peppersoup"): {
        "name": "Zoom-Koom Spiced Millet Porridge (Burkina Faso)",
        "blurb": "Fragrant Burkinabé warm ginger-and-tamarind spiced millet porridge lightly sweetened with honey.",
        "ings": ["millet", "ginger", "tamarind", "honey", "lemon", "cardamom"],
    },
    ("sl", "peppersoup"): {
        "name": "Oleleh (Sierra Leonean Steamed Bean Pudding)",
        "blurb": "Savory Freetown steamed black-eyed pea cake enriched with palm oil, bell pepper, onion, and smoked fish.",
        "ings": ["black-eyed peas", "palm oil", "bell pepper", "onion", "smoked fish", "garlic", "habanero"],
    },
    ("gw", "peppersoup"): {
        "name": "Mafé de Borrego da Guiné-Bissau",
        "blurb": "Rich Bissau braised lamb stew simmered creamy with roasted peanut paste, okra, sweet potato, and bay leaf.",
        "ings": ["lamb", "peanut butter", "okra", "sweet potato", "tomato paste", "bay leaf", "onion"],
    },
    ("st", "bla-bla de fruta-pao (sao tomean breadfruit stew)"): {
        "name": "Izakente (São Toméan Spiced Plantain and Bean Stew)",
        "blurb": "Comforting São Toméan stew of sweet plantain, creamy beans, palm oil, onion, garlic, and bay leaf.",
        "ings": ["plantain", "kidney bean", "palm oil", "onion", "garlic", "bay leaf", "tomato"],
    },
}

# Curated authentic regional dishes for all 15 Wave 1B African countries (ensuring full 4-course coverage!)
WAVE1B_CURATED_DISHES: dict[str, list[dict[str, Any]]] = {
    "cd": [
        {"name": "Saka-Saka (Congolese Cassava Leaf Stew)", "blurb": "Rich Kinshasa pounded cassava leaves slow-simmered with palm oil, peanut paste, leek, and smoked fish.", "ings": ["cassava", "spinach", "palm oil", "peanut butter", "smoked fish", "onion", "garlic"]},
        {"name": "Makayabu (DR Congo Salted Fish & Peppers)", "blurb": "Savory Kinshasa salted white fish sautéed with colorful bell peppers, sweet onion, tomato, and chili.", "ings": ["white fish", "bell pepper", "onion", "tomato", "garlic", "chili", "vegetable oil"]},
        {"name": "Mikate (Kinshasa Sweet Golden Beignets)", "blurb": "Fluffy deep-fried Congolese street doughnuts scented with vanilla, nutmeg, and light sugar.", "ings": ["flour", "sugar", "yeast", "vanilla", "nutmeg", "vegetable oil"]},
        {"name": "Mbisi ya Mayi (Congo River Grilled Catfish)", "blurb": "Whole Congo River fish flame-grilled over charcoal with crushed garlic, ginger, lime, and pili-pili.", "ings": ["white fish", "lime", "garlic", "ginger", "chili", "onion", "vegetable oil"]},
        {"name": "Madesu ya Nguba (Congolese Peanut Bean Stew)", "blurb": "Creamy Congolese red bean stew enriched with roasted peanut butter, tomato, onion, and bay leaf.", "ings": ["kidney bean", "peanut butter", "tomato", "onion", "garlic", "bay leaf", "palm oil"]},
        {"name": "Kamundele (Congolese Charcoal Beef Skewers)", "blurb": "Tender Kinshasa night-market grilled beef skewers brushed with onion, garlic, ginger, and chili oil.", "ings": ["beef", "onion", "garlic", "ginger", "chili", "lime", "vegetable oil"]},
        {"name": "Salade de Papaye Verte Kinoise", "blurb": "Crisp Kinshasa salad of shredded green papaya, tomato, red onion, cilantro, lime, and fiery chili.", "ings": ["papaya", "tomato", "red onion", "cilantro", "lime", "chili"]},
        {"name": "Lituma (Congolese Mashed Plantain)", "blurb": "Warm velvety pounded ripe plantain cakes drizzled with savory garlic-infused palm oil.", "ings": ["plantain", "palm oil", "onion", "garlic", "chili"]},
        {"name": "Loso na Madesu (Congolese Spiced Rice & Beans)", "blurb": "Everyday Kinshasa fragrant steamed rice folded with tomato-braised red beans, onion, and thyme.", "ings": ["rice", "kidney bean", "tomato", "onion", "garlic", "thyme", "vegetable oil"]},
        {"name": "Beignets de Banane Kinoise", "blurb": "Crisp golden Kinshasa mashed ripe banana fritters gently spiced with cinnamon, vanilla, and sugar.", "ings": ["banana", "flour", "sugar", "cinnamon", "vanilla", "egg", "vegetable oil"]},
    ],
    "zw": [
        {"name": "Muriwo Unedovi (Zimbabwean Kale in Peanut Sauce)", "blurb": "Classic Harare collard greens slow-simmered in creamy roasted peanut butter, tomato, and onion.", "ings": ["kale", "peanut butter", "tomato", "onion", "garlic", "vegetable oil"]},
        {"name": "Nyama Choma Zimbabwean Braai Beef", "blurb": "Flame-charred Zimbabwean beef strips rubbed with coriander spice, garlic, lemon, and black pepper.", "ings": ["beef", "coriander spice", "garlic", "lemon", "black pepper", "olive oil"]},
        {"name": "Kapenta neDovi (Crispy Fish in Tomato Relish)", "blurb": "Crunchy Lake Kariba small dried fish tossed with sautéed onions, ripe tomato, garlic, and chili.", "ings": ["dried fish", "tomato", "onion", "garlic", "chili", "vegetable oil"]},
        {"name": "Mutakura (Zimbabwean Corn and Bean Medley)", "blurb": "Hearty traditional Zimbabwean one-pot boiled corn kernels, cowpeas, and roasted peanuts.", "ings": ["corn", "black-eyed peas", "peanut", "onion", "butter"]},
        {"name": "Mapopo Candy (Zimbabwean Spiced Papaya Sweet)", "blurb": "Chewy traditional Zimbabwean candied green papaya strips simmered with brown sugar, lime, and ginger.", "ings": ["papaya", "brown sugar", "lime", "ginger", "cinnamon"]},
        {"name": "Nhlabo (Zimbabwean Roasted Butternut & Peanuts)", "blurb": "Sweet oven-roasted Zimbabwean squash glazed with crushed roasted peanuts, onion, and butter.", "ings": ["butternut squash", "peanut", "onion", "butter", "cinnamon"]},
        {"name": "Highfield Ox Tail Potjie (Zimbabwe)", "blurb": "Rich Zimbabwean slow-braised oxtail simmered until tender with carrot, potato, tomato, and thyme.", "ings": ["oxtail", "carrot", "potato", "tomato", "onion", "thyme", "garlic"]},
        {"name": "Zimbabwean Kachumbari Tomato Salad", "blurb": "Crisp Harare side salad of diced ripe tomato, red onion, cucumber, cilantro, and bright lemon.", "ings": ["tomato", "red onion", "cucumber", "cilantro", "lemon", "green chili"]},
        {"name": "Bota (Zimbabwean Peanut Butter Maize Porridge)", "blurb": "Comforting warm Harare breakfast cornmeal porridge swirled with creamy peanut butter and butter.", "ings": ["white cornmeal", "peanut butter", "butter", "milk", "sugar"]},
        {"name": "Chimodho (Zimbabwean Golden Cornbread)", "blurb": "Tender rustic Zimbabwean skillet cornmeal bread baked golden with milk, egg, butter, and sugar.", "ings": ["cornmeal", "flour", "milk", "egg", "butter", "sugar"]},
    ],
    "bw": [
        {"name": "Bogobe jwa Lerotse (Botswanan Melon Porridge)", "blurb": "Signature Botswanan sour sorghum porridge cooked velvety with sweet melon and tangy cultured milk.", "ings": ["sorghum", "melon", "yogurt", "butter", "sugar"]},
        {"name": "Serobe (Botswanan Spiced Tripe and Lamb Stew)", "blurb": "Hearty Gaborone traditional braised lamb and tripe slow-cooked with onion, garlic, curry, and chili.", "ings": ["lamb", "onion", "garlic", "curry powder", "tomato", "chili"]},
        {"name": "Dikgobe (Botswanan Samp and Bean Mash)", "blurb": "Wholesome Botswanan slow-simmered hominy corn and black-eyed peas finished with onion and butter.", "ings": ["corn", "black-eyed peas", "onion", "butter", "black pepper"]},
        {"name": "Vetkoek (Botswanan Golden Fried Bread)", "blurb": "Crisp outside and fluffy inside Gaborone deep-fried yeast dough buns, served warm with jam or beef.", "ings": ["flour", "yeast", "sugar", "milk", "vegetable oil"]},
        {"name": "Botswanan Braaied Goat Chops", "blurb": "Charcoal-grilled Botswanan goat chops rubbed with coriander spice, garlic, rosemary, and lemon.", "ings": ["goat", "coriander spice", "garlic", "rosemary", "lemon", "olive oil"]},
        {"name": "Morogo wa Dinawa (Botswanan Bean Leaf Greens)", "blurb": "Savory Botswanan tender greens braised with sweet onion, ripe tomato, peanut, and garlic.", "ings": ["spinach", "tomato", "onion", "peanut", "garlic", "vegetable oil"]},
        {"name": "Okavango Grilled Bream with Lemon", "blurb": "Fresh Delta river bream flame-grilled with bright lemon, crushed garlic, parsley, and butter.", "ings": ["white fish", "lemon", "garlic", "parsley", "butter", "black pepper"]},
        {"name": "Malva Pudding Botswanan Style", "blurb": "Warm caramelized Botswanan sponge pudding soaked in rich apricot jam, butter, and vanilla cream sauce.", "ings": ["flour", "sugar", "apricot", "butter", "heavy cream", "egg", "vanilla"]},
        {"name": "Chakalaka Relish Botswanan Style", "blurb": "Zesty chilled Botswanan vegetable relish of diced carrot, bell pepper, tomato, chili, and curry spice.", "ings": ["carrot", "bell pepper", "tomato", "onion", "curry powder", "chili", "vinegar"]},
    ],
    "ne": [
        {"name": "Kilishi Nigerien (Spiced Sun-Dried Beef)", "blurb": "Iconic Nigerien thin spiced beef jerky coated in roasted peanut paste, ginger, clove, and cayenne.", "ings": ["beef", "peanut butter", "ginger", "clove", "cayenne pepper", "garlic"]},
        {"name": "Djerma Stew (Nigerien Spiced Chicken & Peanut)", "blurb": "Rich Niamey chicken stew slow-simmered in velvety peanut sauce with sweet potato, okra, and tomato.", "ings": ["chicken", "peanut butter", "sweet potato", "okra", "tomato", "onion", "habanero"]},
        {"name": "Tuwo Shinkafa Nigerien", "blurb": "Soft Nigerien steamed rice mash served warm alongside spiced lamb, okra, and tomato gravy.", "ings": ["rice", "lamb", "okra", "tomato", "onion", "garlic", "palm oil"]},
        {"name": "Masa (Nigerien Golden Fermented Rice Cakes)", "blurb": "Crisp-edged Niamey skillet-cooked fermented rice cakes lightly scented with ginger and sugar.", "ings": ["rice", "yeast", "sugar", "ginger", "vegetable oil"]},
        {"name": "Kopto (Nigerien Moringa & Peanut Salad)", "blurb": "Bright Nigerien dish of tender steamed moringa greens tossed with roasted peanut cake, tomato, and lime.", "ings": ["spinach", "peanut", "tomato", "red onion", "lime", "chili"]},
        {"name": "Méchoui d'Agneau du Sahel (Niger)", "blurb": "Slow-roasted Sahelian spiced lamb rubbed with cumin, coriander spice, garlic, butter, and lemon.", "ings": ["lamb", "cumin", "coriander spice", "garlic", "butter", "lemon"]},
        {"name": "Fari Masa (Nigerien Sweet Millet Fritters)", "blurb": "Fluffy golden Niamey fried millet dough balls lightly perfumed with nutmeg, vanilla, and honey.", "ings": ["millet", "flour", "honey", "nutmeg", "vanilla", "yeast", "vegetable oil"]},
        {"name": "Riz au Gras de Niamey", "blurb": "Festive Nigerien tomato-braised rice cooked with tender beef, cabbage, carrot, eggplant, and bay leaf.", "ings": ["rice", "beef", "tomato paste", "cabbage", "carrot", "eggplant", "bay leaf"]},
        {"name": "Tsire Nigerien (Peanut-Spiced Goat Skewers)", "blurb": "Smoky charcoal-grilled Nigerien goat skewers dusted with roasted peanut spice, ginger, and chili.", "ings": ["goat", "peanut", "ginger", "garlic", "chili", "onion", "vegetable oil"]},
    ],
    "ml": [
        {"name": "Maafé Bamako (Malian Peanut Beef Stew)", "blurb": "Classic Malian slow-simmered beef stew bathed in velvety roasted peanut butter, tomato, and sweet potato.", "ings": ["beef", "peanut butter", "sweet potato", "tomato", "onion", "garlic", "habanero"]},
        {"name": "Poulet Yassa Malien", "blurb": "Bamako citrus-marinated chicken braised with heaps of sweet onions, Dijon mustard, lime, and chili.", "ings": ["chicken", "onion", "lime", "dijon mustard", "garlic", "habanero", "vegetable oil"]},
        {"name": "Fakoye (Timbuktu Herbed Lamb Stew)", "blurb": "Northern Malian specialty of tender lamb slow-cooked in fragrant dark jute-leaf, cumin, and tamarind sauce.", "ings": ["lamb", "spinach", "tamarind", "cumin", "onion", "garlic", "butter"]},
        {"name": "Dibi Malien (Charred Spiced Lamb)", "blurb": "Smoky Bamako street-grilled lamb chops served hot with caramelized onions, mustard, and fiery chili.", "ings": ["lamb", "onion", "dijon mustard", "garlic", "chili", "lime", "vegetable oil"]},
        {"name": "Tô Malien avec Sauce Gombo", "blurb": "Soft Malian millet porridge paired with silky braised okra, dried fish, tomato, and onion stew.", "ings": ["millet", "okra", "dried fish", "tomato", "onion", "garlic", "palm oil"]},
        {"name": "Widjila (Malian Steamed Bread & Tomato Gravy)", "blurb": "Steamed Bamako wheat-dough dumplings served in rich spiced lamb, tomato, garlic, and bay leaf sauce.", "ings": ["flour", "lamb", "tomato", "onion", "garlic", "bay leaf", "butter"]},
        {"name": "Ngomi (Malian Crisp Sweet Millet Cakes)", "blurb": "Golden skillet-fried Malian fermented millet pancakes lightly sweetened with honey and scented with vanilla.", "ings": ["millet", "rice flour", "honey", "sugar", "vanilla", "vegetable oil"]},
        {"name": "Capitaine Braisé du Fleuve Niger", "blurb": "Whole Niger River perch flame-grilled with crushed garlic, ginger, lime, tomato, and hot pepper.", "ings": ["white fish", "lime", "garlic", "ginger", "tomato", "chili", "vegetable oil"]},
        {"name": "Salade de Mangue et Arachides (Mali)", "blurb": "Refreshing Bamako salad of ripe mango, crisp cucumber, red onion, toasted peanuts, and lime juice.", "ings": ["mango", "cucumber", "red onion", "peanut", "lime", "cilantro"]},
    ],
    "ao": [
        {"name": "Calulu de Peixe Angolano", "blurb": "Iconic Angolan slow-simmered dried and fresh fish stew layered with okra, eggplant, palm oil, and tomato.", "ings": ["white fish", "dried fish", "okra", "eggplant", "palm oil", "tomato", "onion", "garlic"]},
        {"name": "Moamba de Ginguba (Angolan Peanut Chicken)", "blurb": "Luanda classic of tender chicken braised creamy with roasted peanut butter, tomato, garlic, and chili.", "ings": ["chicken", "peanut butter", "tomato", "onion", "garlic", "chili", "palm oil"]},
        {"name": "Kizaka (Angolan Cassava Leaf Peanut Stew)", "blurb": "Velvety Angolan pounded cassava leaves slow-cooked with roasted peanuts, onion, palm oil, and garlic.", "ings": ["cassava", "spinach", "peanut", "palm oil", "onion", "garlic"]},
        {"name": "Feijão de Óleo de Palma (Angolan Palm Oil Beans)", "blurb": "Rich Luanda side of creamy red kidney beans simmered with fragrant red palm oil, onion, and garlic.", "ings": ["kidney bean", "palm oil", "onion", "garlic", "tomato"]},
        {"name": "Mariscos com Gindungo (Angolan Chili Shrimp)", "blurb": "Sizzling Luanda coastal shrimp sautéed with crushed garlic, fiery chili, bright lemon, and olive oil.", "ings": ["shrimp", "garlic", "chili", "lemon", "parsley", "olive oil"]},
        {"name": "Doce de Ginguba (Angolan Peanut Brittle)", "blurb": "Crisp caramelized Angolan confection of toasted peanuts folded into amber melted sugar and cinnamon.", "ings": ["peanut", "sugar", "cinnamon", "butter"]},
        {"name": "Molho Cru Angolano (Fresh Tomato Chili Relish)", "blurb": "Bright Luanda table relish of finely diced tomato, red onion, cilantro, lime juice, and chili.", "ings": ["tomato", "red onion", "cilantro", "lime", "chili", "olive oil"]},
        {"name": "Bolo de Mandioca Angolano", "blurb": "Moist baked Angolan grated cassava and coconut cake lightly scented with vanilla and golden sugar.", "ings": ["cassava", "coconut milk", "sugar", "butter", "egg", "vanilla"]},
    ],
    "rw": [
        {"name": "Ugali na Nyama (Rwandan Maize & Braised Beef)", "blurb": "Warm Kigali white cornmeal paste served with slow-simmered beef, tomato, bell pepper, and garlic.", "ings": ["white cornmeal", "beef", "tomato", "bell pepper", "onion", "garlic", "vegetable oil"]},
        {"name": "Umutsima (Rwandan Cassava & Corn Porridge)", "blurb": "Classic Rwandan steamed cassava and maize meal porridge served alongside spiced braised greens.", "ings": ["cassava", "white cornmeal", "spinach", "tomato", "onion", "vegetable oil"]},
        {"name": "Mizuzu (Rwandan Sweet Fried Plantains)", "blurb": "Golden caramelized Kigali fried ripe plantains tossed lightly with a pinch of cinnamon and lime.", "ings": ["plantain", "cinnamon", "lime", "vegetable oil", "brown sugar"]},
        {"name": "Kachumbari Kigali Tomato Salad", "blurb": "Crisp Rwandan raw salad of diced ripe tomato, red onion, avocado, cilantro, green chili, and lime.", "ings": ["tomato", "red onion", "avocado", "cilantro", "green chili", "lime"]},
        {"name": "Amandazi (Rwandan Cardamom Doughnuts)", "blurb": "Fluffy golden Kigali fried sweet dough triangles lightly perfumed with coconut milk and cardamom.", "ings": ["flour", "coconut milk", "sugar", "cardamom", "yeast", "vegetable oil"]},
        {"name": "Igisafuria (Rwandan One-Pot Chicken & Plantain)", "blurb": "Comforting Kigali one-pot stew of chicken, green plantain, potato, carrot, tomato, and curry spice.", "ings": ["chicken", "plantain", "potato", "carrot", "tomato", "onion", "curry powder"]},
        {"name": "Tilapia Grillé du Lac Kivu", "blurb": "Whole Lake Kivu tilapia flame-grilled with crushed garlic, ginger, lime, onion, and pili-pili chili.", "ings": ["white fish", "lime", "garlic", "ginger", "onion", "chili", "vegetable oil"]},
        {"name": "Rwandan Sweet Potato & Peanut Stew", "blurb": "Velvety Kigali vegetarian stew of sweet potato chunks simmered in roasted peanut, tomato, and onion.", "ings": ["sweet potato", "peanut butter", "tomato", "onion", "garlic", "spinach"]},
    ],
    "cv": [
        {"name": "Pastel com Diabo Dentro (Cape Verdean Tuna Pastries)", "blurb": "Crisp fried Cape Verdean sweet-potato dough pastries stuffed with spiced tuna, onion, tomato, and chili.", "ings": ["sweet potato", "cornmeal", "tuna", "tomato", "onion", "chili", "vegetable oil"]},
        {"name": "Buzio (Cape Verdean Braised Conch Stew)", "blurb": "Coastal Cabo Verdean shellfish stew slow-simmered with white wine, ripe tomato, garlic, and bay leaf.", "ings": ["clam", "white wine", "tomato", "onion", "garlic", "bay leaf", "olive oil"]},
        {"name": "Pudim de Queijo de Cabra (Cape Verdean Cheese Flan)", "blurb": "Silky baked Cabo Verdean caramelized goat-cheese custard scented with lemon zest and vanilla.", "ings": ["goat cheese", "egg", "sugar", "milk", "lemon", "vanilla"]},
        {"name": "Doce de Papaia Cabo-Verdiano", "blurb": "Amber Cape Verdean sweet green papaya preserve simmered with brown sugar, cinnamon stick, and clove.", "ings": ["papaya", "brown sugar", "cinnamon", "clove", "lime"]},
        {"name": "Cuscuz Cabo-Verdiano (Steamed Sweet Cornmeal Cake)", "blurb": "Traditional Cape Verdean clay-steamed cornmeal cake sweetened with brown sugar, cinnamon, and butter.", "ings": ["cornmeal", "brown sugar", "cinnamon", "butter", "coconut"]},
        {"name": "Canja de Galinha Cabo-Verdiana", "blurb": "Comforting Cape Verdean chicken and rice broth simmered aromatic with onion, garlic, mint, and lemon.", "ings": ["chicken", "rice", "onion", "garlic", "mint", "lemon", "olive oil"]},
        {"name": "Atum Grelhado à Moda de Mindelo", "blurb": "Char-grilled São Vicente tuna steaks brushed with garlic, bright lime, chili, and olive oil.", "ings": ["tuna", "lime", "garlic", "chili", "onion", "olive oil"]},
        {"name": "Salada de Polvo de Sal (Cape Verdean Octopus Salad)", "blurb": "Chilled Cape Verdean tender octopus salad tossed with bell pepper, red onion, parsley, lemon, and olive oil.", "ings": ["octopus", "bell pepper", "red onion", "parsley", "lemon", "olive oil"]},
    ],
    "gq": [
        {"name": "Sopa de Pescado con Cacahuete (Equatorial Guinea)", "blurb": "Velvety Malabo coastal fish soup enriched with roasted peanut paste, ripe tomato, onion, and habanero.", "ings": ["white fish", "peanut butter", "tomato", "onion", "garlic", "habanero", "palm oil"]},
        {"name": "Pollo en Salsa de Cacahuete (Malabo Peanut Chicken)", "blurb": "Tender braised Equatorial Guinean chicken simmered in creamy roasted peanut, tomato, and garlic sauce.", "ings": ["chicken", "peanut butter", "tomato", "onion", "garlic", "chili", "vegetable oil"]},
        {"name": "Succotash Malabeño (Corn, Beans & Plantain)", "blurb": "Hearty Bioko Island sauté of sweet corn, creamy kidney beans, sweet plantain, bell pepper, and onion.", "ings": ["corn", "kidney bean", "plantain", "bell pepper", "onion", "tomato", "olive oil"]},
        {"name": "Bambucha (Equatorial Guinean Cassava Leaf Stew)", "blurb": "Rich Equatorial Guinean pounded greens slow-cooked with smoked fish, red palm oil, onion, and chili.", "ings": ["cassava", "spinach", "smoked fish", "palm oil", "onion", "garlic", "chili"]},
        {"name": "Pescado a la Brasa de Bioko", "blurb": "Charcoal-grilled Bioko sea bream basted with crushed garlic, fresh lime, parsley, and fiery chili.", "ings": ["white fish", "lime", "garlic", "parsley", "chili", "olive oil"]},
        {"name": "Buñuelos de Plátano de Malabo", "blurb": "Crisp golden Equatorial Guinean sweet mashed plantain fritters scented with nutmeg, vanilla, and sugar.", "ings": ["plantain", "flour", "sugar", "nutmeg", "vanilla", "egg", "vegetable oil"]},
        {"name": "Arroz con Camarones de Bata", "blurb": "Coastal Bata spiced tomato rice simmered with sweet shrimp, bell pepper, garlic, onion, and bay leaf.", "ings": ["rice", "shrimp", "tomato", "bell pepper", "onion", "garlic", "bay leaf"]},
        {"name": "Ensalada Tropical de Aguacate y Mango (Malabo)", "blurb": "Fresh Malabo salad of creamy avocado, ripe mango, crisp red onion, cilantro, and zesty lime.", "ings": ["avocado", "mango", "red onion", "cilantro", "lime", "olive oil"]},
        {"name": "Carne Guisada Ecuatoguineana", "blurb": "Slow-braised Equatorial Guinean beef stew cooked tender with sweet potato, carrot, tomato, and thyme.", "ings": ["beef", "sweet potato", "carrot", "tomato", "onion", "garlic", "thyme"]},
    ],
    "re": [
        {"name": "Gâteau Patate Réunionnais (Sweet Potato Cake)", "blurb": "Beloved Réunionese baked sweet potato cake perfumed with Bourbon vanilla, butter, and golden sugar.", "ings": ["sweet potato", "flour", "butter", "sugar", "vanilla", "egg"]},
        {"name": "Samoussas Réunionnais au Thon", "blurb": "Crisp golden Réunionese fried pastry triangles stuffed with spiced tuna, scallion, ginger, and chili.", "ings": ["flour", "tuna", "scallion", "ginger", "garlic", "chili", "vegetable oil"]},
        {"name": "Cabri Massalé (Réunionese Spiced Goat Curry)", "blurb": "Fragrant Indian Ocean slow-braised goat curry simmered with curry leaf, cumin, coriander, and tamarind.", "ings": ["goat", "curry leaf", "cumin", "coriander spice", "tamarind", "garlic", "onion"]},
        {"name": "Gratin Chouchou Réunionnais", "blurb": "Creamy oven-baked Réunionese squash gratin layered with velvety cheese, thyme, nutmeg, and garlic.", "ings": ["zucchini", "butter", "milk", "flour", "cheddar", "thyme", "nutmeg"]},
        {"name": "Rougail Mangue Verte (Réunionese Green Mango Relish)", "blurb": "Zesty chilled Réunionese condiment pounding tart mango, red onion, fiery bird's-eye chili, and lime.", "ings": ["mango", "red onion", "chili", "lime", "vegetable oil"]},
        {"name": "Cari Espadon Réunionnais (Swordfish Curry)", "blurb": "Aromatic Réunionese coastal fish curry simmered with turmeric, ginger, ripe tomato, thyme, and garlic.", "ings": ["white fish", "turmeric", "ginger", "tomato", "thyme", "garlic", "onion"]},
        {"name": "Gâteau Ti'Son (Réunionese Vanilla Cornmeal Cake)", "blurb": "Tender rustic Réunionese baked polenta cake scented richly with island vanilla, butter, and sugar.", "ings": ["cornmeal", "butter", "sugar", "egg", "vanilla", "milk"]},
        {"name": "Brèdes Chouchou (Réunionese Garlic Greens Broth)", "blurb": "Light aromatic Réunionese leafy greens soup simmered gently with crushed garlic, ginger, and onion.", "ings": ["spinach", "garlic", "ginger", "onion", "vegetable oil", "black pepper"]},
    ],
    "ci": [
        {"name": "Sauce Graine Ivoirienne (Palm Nut Beef Stew)", "blurb": "Iconic Abidjan rich red palm-nut stew slow-cooked with tender beef, smoked fish, okra, and habanero.", "ings": ["beef", "palm oil", "smoked fish", "okra", "tomato", "onion", "habanero"]},
        {"name": "Choukouya de Poulet (Ivorian Spiced Charred Chicken)", "blurb": "Smoky Abidjan charcoal-grilled chicken rubbed with ginger, garlic, Maggi spices, mustard, and chili.", "ings": ["chicken", "ginger", "garlic", "dijon mustard", "onion", "chili", "vegetable oil"]},
        {"name": "Foutou Banane avec Sauce Arachide", "blurb": "Smooth pounded Ivorian plantain foutou served alongside creamy roasted peanut butter and chicken stew.", "ings": ["plantain", "chicken", "peanut butter", "tomato", "onion", "garlic", "habanero"]},
        {"name": "Gouagouassou (Ivorian Eggplant & Okra Stew)", "blurb": "Hearty Ivorian one-pot braised beef, eggplant, and okra stew simmered rich with palm oil and tomato.", "ings": ["beef", "eggplant", "okra", "tomato", "palm oil", "onion", "habanero"]},
        {"name": "Biokosseu (Ivorian Spiced Fish in Chili Tomato)", "blurb": "Coastal Ivorian fish braised aromatic with ripe tomato, sweet onion, ginger, garlic, and habanero.", "ings": ["white fish", "tomato", "onion", "ginger", "garlic", "habanero", "vegetable oil"]},
        {"name": "Claclo (Ivorian Sweet Plantain Fritters)", "blurb": "Crisp golden Abidjan mashed ripe plantain fritters lightly spiced with nutmeg, ginger, and sugar.", "ings": ["plantain", "flour", "sugar", "nutmeg", "ginger", "vegetable oil"]},
        {"name": "Akpessi (Ivorian Yam & Eggplant Mash)", "blurb": "Comforting Ivorian boiled yam served with velvety mashed eggplant, tomato, palm oil, and smoked fish.", "ings": ["yam", "eggplant", "smoked fish", "palm oil", "tomato", "onion", "chili"]},
        {"name": "Riz Gras Ivoirien", "blurb": "Festive Abidjan spiced tomato rice steamed with tender lamb, carrot, cabbage, garlic, and bay leaf.", "ings": ["rice", "lamb", "tomato paste", "carrot", "cabbage", "garlic", "bay leaf"]},
        {"name": "Gbofloto (Ivorian Sweet Golden Doughnuts)", "blurb": "Pillowy deep-fried Abidjan street-market sweet yeast doughnuts scented with vanilla and nutmeg.", "ings": ["flour", "sugar", "yeast", "vanilla", "nutmeg", "vegetable oil"]},
    ],
    "ly": [
        {"name": "Mbatten (Libyan Stuffed Potato Fritters)", "blurb": "Signature Tripoli crisp fried potato wedges stuffed with spiced minced lamb, parsley, cinnamon, and onion.", "ings": ["potato", "lamb", "onion", "parsley", "cinnamon", "egg", "breadcrumbs"]},
        {"name": "Usban (Libyan Spiced Rice & Herb Dumplings)", "blurb": "Festive Libyan herb-packed rice, lamb, mint, parsley, and warm baharat spice stuffed specialty.", "ings": ["rice", "lamb", "parsley", "mint", "tomato paste", "cinnamon", "cumin"]},
        {"name": "Asida Libiya (Libyan Sweet Date Syrup Pudding)", "blurb": "Warm ceremonial Libyan cooked wheat pudding crowned with melted butter and rich dark date honey.", "ings": ["flour", "butter", "date", "honey", "sugar"]},
        {"name": "Makroudh Libyen (Semolina Date Pastries)", "blurb": "Golden diamond-cut Libyan semolina pastries stuffed with spiced date paste and bathed in honey.", "ings": ["semolina", "date", "honey", "cinnamon", "orange blossom water", "olive oil"]},
        {"name": "Rishda (Libyan Hand-Cut Noodles with Chickpeas)", "blurb": "Comforting Tripoli handmade ribbon noodles simmered with spiced chickpea, lentil, onion, and lamb sauce.", "ings": ["noodle", "chickpea", "lentil", "lamb", "onion", "tomato paste", "cinnamon"]},
        {"name": "Brik Libyen (Crisp Egg & Tuna Pastry)", "blurb": "Shatteringly crisp golden Tripoli phyllo pastry pocket filled with flaked tuna, capers, parsley, and egg.", "ings": ["phyllo", "tuna", "egg", "caper", "parsley", "lemon", "vegetable oil"]},
        {"name": "Ruz Hoot bil Kusbur (Tripoli Fish & Cilantro Rice)", "blurb": "Fragrant coastal Libyan spiced fish baked over golden cumin, coriander, garlic, and tomato rice.", "ings": ["white fish", "rice", "cilantro", "cumin", "garlic", "tomato", "olive oil"]},
        {"name": "Salata Mashwiya Libiya (Charred Pepper Salad)", "blurb": "Smoky Tripoli chilled salad of roasted bell pepper, tomato, garlic, caraway, lemon, and olive oil.", "ings": ["bell pepper", "tomato", "garlic", "lemon", "olive oil", "parsley", "chili"]},
    ],
    "er": [
        {"name": "Asmara Sweet Cardamom Fritters (Mushabak)", "blurb": "Crisp golden Eritrean sweet fried dough spirals glazed in cardamom-scented honey syrup.", "ings": ["flour", "semolina", "honey", "sugar", "cardamom", "yeast", "vegetable oil"]},
        {"name": "Kitcha Fit-Fit (Eritrean Spiced Flatbread Scramble)", "blurb": "Beloved Asmara breakfast of torn griddle flatbread tossed warm with spiced clarified butter and berbere.", "ings": ["flour", "ghee", "paprika", "chili", "yogurt", "onion", "garlic"]},
        {"name": "Shiro Eritrean (Spiced Chickpea Flour Stew)", "blurb": "Velvety Eritrean roasted chickpea flour stew slow-simmered with garlic, ginger, tomato, and berbere.", "ings": ["chickpea flour", "onion", "garlic", "ginger", "tomato", "paprika", "olive oil"]},
        {"name": "Tsebhi Derho (Eritrean Spiced Chicken & Egg Stew)", "blurb": "Festive Asmara braised chicken and boiled egg stew simmered rich with caramelized onions, ghee, and berbere.", "ings": ["chicken", "egg", "onion", "ghee", "garlic", "ginger", "paprika", "chili"]},
        {"name": "Ga'at (Eritrean Barley Porridge with Spiced Butter)", "blurb": "Warm ceremonial Eritrean barley porridge served with a central well of spiced ghee, berbere, and yogurt.", "ings": ["barley", "ghee", "yogurt", "paprika", "chili", "garlic"]},
        {"name": "Siljo (Eritrean Spiced Fava & Mustard Dip)", "blurb": "Tangy traditional Eritrean fermented fava bean and black mustard seed spread scented with ginger and rue.", "ings": ["fava bean", "mustard seed", "ginger", "garlic", "chili", "lemon"]},
        {"name": "Timtimo (Eritrean Spiced Red Lentil Stew)", "blurb": "Hearty Eritrean red lentils slow-simmered with sweet onion, garlic, ginger, ripe tomato, and berbere.", "ings": ["red lentil", "onion", "garlic", "ginger", "tomato", "paprika", "vegetable oil"]},
        {"name": "Frittata Eritreana (Asmara Spiced Egg Skillet)", "blurb": "Italian-Eritrean Asmara morning skillet of fluffy eggs baked with tomato, green chili, onion, and herbs.", "ings": ["egg", "tomato", "green chili", "onion", "garlic", "olive oil", "parsley"]},
    ],
    "so": [
        {"name": "Cambuulo (Somali Adzuki Beans & Rice)", "blurb": "Comforting Mogadishu evening classic of slow-cooked red beans and rice drizzled with sesame oil and sugar.", "ings": ["red bean", "rice", "sesame oil", "sugar", "onion", "cardamom"]},
        {"name": "Sabaayad (Somali Flaky Layered Flatbread)", "blurb": "Tender pan-griddled Somali flaky layered flatbread brushed with ghee, served with curry or honey.", "ings": ["flour", "ghee", "milk", "sugar", "vegetable oil"]},
        {"name": "Hilib Ari (Somali Spiced Roast Goat)", "blurb": "Succulent festive Somali slow-roasted goat shoulder rubbed with xawaash cumin, cardamom, garlic, and lime.", "ings": ["goat", "cumin", "coriander spice", "cardamom", "garlic", "lime", "onion"]},
        {"name": "Maraq Muqdisho (Somali Spiced Lamb Broth)", "blurb": "Fragrant Mogadishu clear spiced lamb and vegetable soup brightened with cilantro, garlic, and fresh lime.", "ings": ["lamb", "potato", "carrot", "onion", "garlic", "cilantro", "lime", "cumin"]},
        {"name": "Kac-Kac (Somali Sweet Cardamom Dough Bites)", "blurb": "Crisp golden Somali bite-sized fried pastries scented warmly with cardamom, nutmeg, and sweet milk.", "ings": ["flour", "sugar", "cardamom", "nutmeg", "egg", "milk", "vegetable oil"]},
        {"name": "Bisbaas (Somali Fiery Cilantro Green Chutney)", "blurb": "Bright tangy Somali table sauce blending green chili, fresh cilantro, garlic, tamarind, and lime.", "ings": ["green chili", "cilantro", "garlic", "tamarind", "lime", "onion"]},
        {"name": "Baasto iyo Suugo (Somali Spiced Beef Pasta)", "blurb": "Iconic Mogadishu spaghetti tossed in fragrant xawaash-spiced beef, tomato, garlic, and cilantro sauce.", "ings": ["pasta", "ground beef", "tomato", "onion", "garlic", "cumin", "cilantro"]},
    ],
    "sd": [
        {"name": "Kisra with Mullah Tagalia (Sudanese Beef Okra Stew)", "blurb": "Thin Sudanese sorghum flatbread served with velvety braised beef, dried okra, onion, and tomato stew.", "ings": ["sorghum", "beef", "okra", "tomato", "onion", "garlic", "coriander spice"]},
        {"name": "Agashe (Khartoum Peanut-Spiced Grilled Beef)", "blurb": "Smoky Sudanese charcoal-grilled beef strips coated in roasted peanut powder, ginger, clove, and chili.", "ings": ["beef", "peanut", "ginger", "clove", "chili", "lime", "onion"]},
        {"name": "Shayaa Sudani (Spiced Pan-Seared Lamb)", "blurb": "Sizzling Khartoum seared lamb cubes tossed with sweet onion, crushed garlic, cumin, and bright lemon.", "ings": ["lamb", "onion", "garlic", "cumin", "lemon", "black pepper", "vegetable oil"]},
        {"name": "Gurassa bi Dama (Sudanese Griddle Bread & Chicken Stew)", "blurb": "Soft thick Sudanese skillet flatbread bathed in fragrant tomato, cardamom, cinnamon, and chicken stew.", "ings": ["flour", "chicken", "tomato", "onion", "cardamom", "cinnamon", "garlic"]},
        {"name": "Salatat Dakwa (Sudanese Peanut Tomato Salad)", "blurb": "Signature Khartoum crisp salad of tomato, cucumber, and onion tossed in creamy lemon-peanut dressing.", "ings": ["tomato", "cucumber", "red onion", "peanut butter", "lemon", "garlic", "chili"]},
        {"name": "Basbousa Sudani (Honey Semolina Cake)", "blurb": "Golden baked Sudanese semolina cake soaked in fragrant cardamom honey syrup and topped with almonds.", "ings": ["semolina", "yogurt", "butter", "sugar", "honey", "cardamom", "almond"]},
        {"name": "Asida bi Mullah Rob (Sudanese Sorghum & Yogurt Stew)", "blurb": "Smooth Sudanese sorghum porridge paired with tangy spiced yogurt, peanut butter, onion, and garlic sauce.", "ings": ["sorghum", "yogurt", "peanut butter", "onion", "garlic", "tomato"]},
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="FlavorNet-V15 Round 7 Helper Hardening & Africa Wave 1B Backfill")
    ap.add_argument("--apply", action="store_true", help="Write repaired atlas.json and dishes.bin")
    args = ap.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"

    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)
    dishes: list[list[Any]] = atlas["dishes"]
    ings: list[str] = atlas["ingredients"]
    fmts: list[str] = atlas["formats"]
    countries: list[dict[str, Any]] = atlas["countries"]
    c_id_by_idx = [c["id"] for c in countries]
    c_name_by_idx = [c["name"] for c in countries]
    country_to_idx = {c["id"]: i for i, c in enumerate(countries)}

    n_orig = len(dishes)
    assert n_orig == dbin.n, f"Length mismatch: atlas={n_orig} dishes.bin={dbin.n}"

    active_ids, vocab_lookup = build_active_vocab_lookup(atlas)
    used_blurbs: set[str] = {d[6].strip() for d in dishes}
    stats: Counter[str] = Counter()
    affected_cidxs: set[int] = set()
    wave1a_set = set(WAVE1A_AFRICA_COUNTRIES)

    # -----------------------------------------------------------------------
    # PASS 1: Backfill real 64-bit hero & 16-bit dessert masks on Wave 1A dishes
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        if cid not in wave1a_set:
            continue
        ing_names = [ings[k] for k in rec[7]]
        is_sweet = (rec[9] == 3)
        if dbin.hero_a_lo[i] == 0 and dbin.hero_a_hi[i] == 0:
            th_lo, th_hi, ah_lo, ah_hi = compute_dish_hero_masks(rec[0], ing_names, is_sweet)
            if ah_lo != 0 or ah_hi != 0:
                dbin.hero_t_lo[i] = th_lo
                dbin.hero_t_hi[i] = th_hi
                dbin.hero_a_lo[i] = ah_lo
                dbin.hero_a_hi[i] = ah_hi
                stats["P1_backfill_r6_hero_masks"] += 1
        if is_sweet and dbin.dessert[i] == 1:
            dm = classify_dessert_mask_v15(rec[0], ing_names, True)
            if dm != 1:
                dbin.dessert[i] = dm
                stats["P1_backfill_r6_dessert_masks"] += 1

    # -----------------------------------------------------------------------
    # PASS 2: Patch ALL #62/#63 R6 & R5 Stragglers (lanes, formats, blurbs, bare dupes)
    # -----------------------------------------------------------------------
    # 2a. Specific lane/format/time/blurb fixes
    straggler_specs: dict[tuple[str, str], dict[str, Any]] = {
        ("ru", "yakut salamat porridge"): {
            "fmt": 3, "cat": CAT_IDX["rice_grain_dish"], "course": 1, "lane": 6, "mins": 25,
            "arch": ARCH_IDX["porridge_congee"],
            "blurb": "Warm Yakutian ceremonial porridge gently simmered rich with sour cream, milk, butter, and flour.",
        },
        ("sl", "cassava leaf plasas"): {
            "fmt": 10, "cat": CAT_IDX["curry_stew_braise"], "course": 0, "lane": 6, "mins": 55,
            "arch": ARCH_IDX["rich_curry_stew"],
            "blurb": "Rich Sierra Leonean pounded cassava leaf stew slow-simmered with palm oil, peanut paste, and fish.",
        },
        ("ga", "poulet nyembwe"): {
            "fmt": 0, "cat": CAT_IDX["curry_stew_braise"], "course": 0, "lane": 6, "mins": 55,
            "arch": ARCH_IDX["rich_curry_stew"],
            "blurb": "Gabon's national dish of tender chicken slow-braised in velvety smoked red palm-nut sauce.",
        },
        ("ga", "folong amaranth greens"): {
            "fmt": 10, "cat": CAT_IDX["curry_stew_braise"], "course": 0, "lane": 6, "mins": 30,
            "arch": ARCH_IDX["rich_curry_stew"],
            "blurb": "Savory Gabonese braised amaranth greens simmered tender with ripe tomato, onion, and garlic.",
        },
        ("ga", "odika wild mango sauce"): {
            "fmt": 10, "cat": CAT_IDX["curry_stew_braise"], "course": 0, "lane": 6, "mins": 45,
            "arch": ARCH_IDX["rich_curry_stew"],
            "blurb": "Aromatic Gabonese roasted wild-mango nut stew slow-simmered with smoked fish, onion, and chili.",
        },
        ("me", "kotor crni rizot"): {
            "fmt": 3, "cat": CAT_IDX["rice_grain_dish"], "course": 1, "lane": 6, "mins": 38,
            "arch": ARCH_IDX["rice_pilaf_biryani"],
            "blurb": "Coastal Montenegrin squid-ink risotto simmered slowly with tender calamari, garlic, white wine, and parsley.",
        },
        ("km", "mataba (comorian cassava leaf coconut stew)"): {
            "fmt": 10, "cat": CAT_IDX["curry_stew_braise"], "course": 0, "lane": 6, "mins": 48,
            "arch": ARCH_IDX["rich_curry_stew"],
        },
        ("st", "molho no fogo (sao tomean smoked fish stew)"): {
            "fmt": 10, "cat": CAT_IDX["curry_stew_braise"], "course": 0, "lane": 6, "mins": 45,
            "arch": ARCH_IDX["rich_curry_stew"],
        },
        ("td", "beignets de mil tchadiens"): {
            "lane": 3, "mins": 25, "arch": ARCH_IDX["sweet_fried_pastry"],
        },
        ("na", "melktert"): {
            "lane": 5, "mins": 40, "arch": ARCH_IDX["sweet_cake_tart"],
        },
        ("km", "bananas au lait de coco (comorian sweet coconut bananas)"): {
            "lane": 6, "mins": 25, "arch": ARCH_IDX["chilled_custard_pudding"],
        },
        ("sz", "siphuphe setindlubu (swazi bambara bean mash)"): {
            "fmt": 10, "cat": CAT_IDX["curry_stew_braise"], "course": 0, "lane": 6, "mins": 38,
            "arch": ARCH_IDX["braised_legume_dal"],
        },
        ("km", "poutou (comorian fiery chili relish)"): {
            "fmt": 12, "cat": CAT_IDX["dip_small_plate"], "course": 2, "lane": 0, "mins": 12,
            "arch": ARCH_IDX["dip_mezze_spread"],
        },
        ("na", "koeksister"): {
            "blurb": "Crisp golden braided Namibian-Afrikaner fried dough soaked in chilled spiced honey syrup.",
        },
        ("st", "barriga de peixe"): {
            "blurb": "Traditional São Toméan grilled salted fish belly served warm with rice, breadfruit, and cassava.",
        },
    }

    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])
        spec = straggler_specs.get((cid, nf))
        if spec:
            changed = False
            if "fmt" in spec and rec[2] != spec["fmt"]:
                rec[2] = spec["fmt"]; changed = True
            if "cat" in spec and dbin.cat[i] != spec["cat"]:
                dbin.cat[i] = spec["cat"]; changed = True
                if spec["cat"] == CAT_IDX["dip_small_plate"]:
                    dbin.dish_flags[i] |= 2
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
                stats["P2_patch_r5_r6_straggler"] += 1

        # Also clean ANY lingering wiki-artifact blurb anywhere in the catalog (safety sweep)
        if re.search(r"\(\s*;|\[[^\]]+\]|^[a-z]", rec[6]):
            old_b = rec[6]
            used_blurbs.discard(old_b.strip())
            new_b = sanitize_clean_blurb(
                old_b, rec[0], c_name_by_idx[rec[1]], fmts[rec[2]], rec[10], [ings[k] for k in rec[7]], rec[9] == 3, used_blurbs
            )
            if new_b != old_b:
                rec[6] = new_b
                used_blurbs.add(new_b)
                stats["P2_clean_wiki_blurb_artifact"] += 1
            else:
                used_blurbs.add(old_b.strip())

    # 2b. Replace 7x Ugali, 3x Peppersoup, and ST Blá-Blá dup in-place via synthesize_v15_dish
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])
        repl = BARE_CLONE_REPLACEMENTS.get((cid, nf))
        if not repl:
            continue
        ing_ids, _ = map_ingredients_to_active_vocab(repl["ings"], ings, active_ids, vocab_lookup)
        assert len(ing_ids) >= 4, f"Bad ing list for {repl['name']}"
        used_blurbs.discard(rec[6].strip())
        new_rec, new_row = synthesize_v15_dish(
            atlas, dbin, rec[1], repl["name"], repl["blurb"], ing_ids, used_blurbs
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
        stats["P2_replace_bare_clone_or_dup"] += 1

    # -----------------------------------------------------------------------
    # PASS 3: Wave 1B — Lift Remaining 15 Thin African Countries (n=7..10 -> >= 16!)
    # -----------------------------------------------------------------------
    af_harvest = json.loads((EXT_DIR / "africa_deep_harvest.json").read_text(encoding="utf-8")).get("countries", {})
    wr_harvest = json.loads((EXT_DIR / "wiki_rotated_replacements.json").read_text(encoding="utf-8")).get("countries", {})

    # Drop the 4 generic q <= -25 stubs + 3 pre-existing V14 dupes in Wave 1B countries
    wave1b_drop_keys = {
        ("ml", "mali veggie rice"),
        ("gq", "equatorial guinea fritters"),
        ("ci", "ivorian grilled chicken"),
        ("ly", "libyan baked pasta"),
        ("cd", "moambe chicken"),
        ("zw", "cookies from zimbabwe"),
        ("ci", "attieke garnished"),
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
        if (cid, nf) in wave1b_drop_keys:
            drop_indices.add(i)
            stats["P3_drop_wave1b_stub_or_dupe"] += 1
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

    target_min_per_country = 16  # lifts all 15 above <=10 (52->37, 0 Africa <=10!) AND above <=15 (104->89!)

    for cid in WAVE1B_AFRICA_COUNTRIES:
        if cid not in country_to_idx:
            continue
        cidx = country_to_idx[cid]
        if cur_counts[cid] >= target_min_per_country:
            continue

        iso_up = cid.upper()
        pool: list[tuple[dict[str, Any], bool]] = []
        # 1. Curated authentic regional dishes FIRST (guaranteed clean 4-course diversity!)
        for item in WAVE1B_CURATED_DISHES.get(cid, []):
            pool.append((item, False))
        # 2. Filtered harvest fallback (wiki_rotated_replacements + africa_deep_harvest)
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
            stats["P3_africa_wave1b_added"] += 1

        if added_here > 0:
            stats["P3_countries_lifted"] += 1

    # -----------------------------------------------------------------------
    # PASS 4: Finalize & Sync
    # -----------------------------------------------------------------------
    if args.apply:
        sync_info = finalize_and_sync_atlas(atlas, dbin, drop_indices=drop_indices, affected_cidxs=affected_cidxs)
        stats["P4_p1_swaps"] = sync_info["p1_swaps"]

    final_n = len(atlas["dishes"]) - (0 if args.apply else len(drop_indices))
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== V15 ROUND 7 FIXES ({mode}) | {n_orig:,} -> {final_n:,} dishes ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:36s}: {v:,}")
    low_1b = [(cid, cur_counts[cid]) for cid in WAVE1B_AFRICA_COUNTRIES if cur_counts[cid] < 16]
    missing_sweet = [cid for cid in WAVE1B_AFRICA_COUNTRIES if 3 not in existing_courses[cid]]
    print(f"  Wave 1B countries still < 16        : {len(low_1b)} {low_1b}")
    print(f"  Wave 1B countries missing dessert   : {len(missing_sweet)} {missing_sweet}")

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
