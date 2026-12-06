#!/usr/bin/env python3
"""
FlavorNet-V15 Round 11 Pipeline — Wave 4A Non-African <= 15 Countries + Dessert Push + Stub Purge:
  1. Patches ALL 5 Wave 3B catches (#78/#79):
     - `pg | Lamb flaps` -> Charred & Grilled lamb (`lane=2, base=1, 35m`, authentic lamb/garlic/soy/ginger ings)
     - `aw | Cala Arubano` -> Savory Crisp & Fried (`course=0, veg=1, lane=3`)
     - `gf | Cassava cake` -> `Mont-Blanc Guyanais (Spiced Coconut Cream Sponge Cake)` (no Filipino blurb)
     - `vu | Bougna` -> Localized Vanuatu earth-oven blurb (no New Caledonia)
     - `fm | Fina'denne'` -> `Dip & Small Plate` (`fmt=12, cat=12, course=2, lane=0, 10m`)
     - `ag | Fudge / Brittle / Chicken curry` -> 3 authentic Antiguan classics
  2. Wave 4A — Lifts ALL 26 Non-African <= 15 Countries to >= 16 authentic dishes each:
     - Central Asia (4): `kz, uz, kg, tj` (drops `tj` 2 stubs; adds UZ desserts!)
     - Middle East (3): `jo, ye, om` (drops `om` stub)
     - Europe (7): `by, ba, lu, si, md, ee, lv` (drops `ba/si/md` stubs; adds BY desserts!)
     - Americas/Caribbean (12): `gd, vc, tc, ky, bm, mq, cw, vi, uy, py, gp, sr` (adds TC desserts!)
     -> `thinCountriesLe15: 52 -> 26`!
  3. Dessert Coverage Push (`ET, GE, MZ`) + Stub Purge (`AZ, WS` replacements):
     - Adds authentic local desserts to `ET, GE, MZ` -> `countriesMissingDessert: 11 -> 5`!
     - Drops `AZ` & `WS` generic stubs (+1 replacement each) -> `hardStubsQleNeg25: 9 -> 1`!

Usage:
  python3 ml/v15_round11_non_africa_le15_wave4a.py          # Dry run
  python3 ml/v15_round11_non_africa_le15_wave4a.py --apply  # Apply changes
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
    is_overused_bare_title,
    is_rejected_harvest_entry,
    map_ingredients_to_active_vocab,
    synthesize_v15_dish,
)
from v15_round1_p0_fixes import ARCH_IDX, infer_lineage_from_arch

WAVE4A_COUNTRIES = [
    "kz", "uz", "kg", "tj",
    "jo", "ye", "om",
    "by", "ba", "lu", "si", "md", "ee", "lv",
    "gd", "vc", "tc", "ky", "bm", "mq", "cw", "vi", "uy", "py", "gp", "sr", "ag",
]

# In-place re-synthesis replacements for Wave 3B catches (#78/#79)
WAVE3B_REPLACEMENTS: dict[tuple[str, str], dict[str, Any]] = {
    ("pg", "lamb flaps"): {
        "name": "PNG Charred Lamb Flaps (Spiced Island Grill)",
        "blurb": "Smoky Port Moresby street-grilled spiced lamb ribs glazed with crushed garlic, ginger, soy sauce, and lime.",
        "ings": ["lamb", "garlic", "ginger", "soy sauce", "lime", "black pepper", "onion"],
    },
    ("aw", "cala arubano (crispy black-eyed pea fritters)"): {
        "name": "Cala Arubano (Crispy Black-Eyed Pea Fritters)",
        "blurb": "Golden deep-fried Oranjestad savory black-eyed pea fritters seasoned with onion, garlic, and hot chili.",
        "ings": ["black-eyed peas", "onion", "garlic", "habanero", "flour", "vegetable oil"],
    },
    ("gf", "cassava cake"): {
        "name": "Mont-Blanc Guyanais (Coconut Cream Sponge Cake)",
        "blurb": "Beloved French Guianese airy sponge cake layered with velvety spiced coconut pastry cream and cinnamon.",
        "ings": ["coconut", "coconut milk", "flour", "egg", "sugar", "butter", "cinnamon", "vanilla"],
    },
    ("ag", "fudge"): {
        "name": "Antiguan Ginger & Coconut Drops (Sweet Candy)",
        "blurb": "Traditional chewy Antiguan diced coconut sweet simmered with fresh ginger, brown sugar, and cinnamon.",
        "ings": ["coconut", "brown sugar", "ginger", "cinnamon", "vanilla"],
    },
    ("ag", "brittle"): {
        "name": "Antiguan Spiced Plantain Tarts (Baked Island Pastry)",
        "blurb": "Crisp golden St. John's turnover pastries filled with sweet cinnamon-and-nutmeg mashed ripe plantain.",
        "ings": ["plantain", "flour", "butter", "brown sugar", "cinnamon", "nutmeg", "vanilla"],
    },
    ("ag", "chicken curry"): {
        "name": "Antiguan Curried Chicken & Spinners",
        "blurb": "Hearty Antiguan slow-simmered Caribbean chicken curry studded with hand-rolled dumplings, potato, and thyme.",
        "ings": ["chicken", "potato", "curry powder", "thyme", "onion", "garlic", "habanero", "flour"],
    },
}

# Authentic curated dishes for all 26 Wave 4A countries (+ AZ/WS stub replacements + ET/GE/MZ desserts!)
WAVE4A_CURATED_DISHES: dict[str, list[dict[str, Any]]] = {
    "kz": [
        {"name": "Kazakh Shelpek (Golden Griddle Flatbread)", "blurb": "Traditional Kazakh thin fried flatbread puffed golden in oil and served warm alongside tea or stew.", "ings": ["flour", "milk", "yogurt", "butter", "vegetable oil"]},
        {"name": "Kazakh Chak-Chak (Honey Fried Pastry Mound)", "blurb": "Festive Kazakh crunchy fried dough morsels tossed glossy in warm steppe wildflower honey and walnuts.", "ings": ["flour", "egg", "honey", "sugar", "walnut", "vegetable oil"]},
        {"name": "Kazakh Shashlik (Charred Steppe Lamb Skewers)", "blurb": "Smoky Almaty charcoal-grilled spiced lamb cubes marinated overnight with sweet onion, cumin, and vinegar.", "ings": ["lamb", "onion", "vinegar", "cumin", "coriander spice", "black pepper"]},
        {"name": "Kazakh Plov with Quince & Lamb", "blurb": "Fragrant Kazakh festive rice pilaf slow-cooked with lamb, yellow carrot, garlic, cumin, and sweet raisins.", "ings": ["lamb", "rice", "carrot", "onion", "garlic", "cumin", "raisin"]},
        {"name": "Kazakh Sorpa (Rich Clear Lamb & Herb Broth)", "blurb": "Restorative steppe lamb bone soup simmered clear with potato, sweet onion, carrot, and fresh dill.", "ings": ["lamb", "potato", "carrot", "onion", "dill", "black pepper"]},
    ],
    "uz": [
        {"name": "Uzbek Chak-Chak (Caramelized Honey Pastry)", "blurb": "Beloved Samarkand celebratory fried dough nuggets glazed in fragrant amber honey and toasted pistachios.", "ings": ["flour", "egg", "honey", "sugar", "pistachio", "vegetable oil"]},
        {"name": "Uzbek Halva with Pistachios & Saffron", "blurb": "Silky Bukhara celebratory milk-and-butter confection scented richly with cardamom, saffron, and pistachios.", "ings": ["butter", "flour", "sugar", "milk", "pistachio", "cardamom", "saffron"]},
        {"name": "Uzbek Achichuk (Paper-Thin Tomato & Onion Salad)", "blurb": "Essential Tashkent crisp chilled salad of ripe summer tomatoes, sweet onion, green chili, and fresh basil.", "ings": ["tomato", "onion", "green chili", "basil", "black pepper"]},
        {"name": "Uzbek Dimlama (Slow-Braised Lamb & Vegetable Pot)", "blurb": "Hearty layered Uzbek stew slow-steaming lamb, cabbage, potato, carrot, eggplant, garlic, and cumin.", "ings": ["lamb", "cabbage", "potato", "carrot", "eggplant", "garlic", "cumin", "onion"]},
        {"name": "Uzbek Chuchvara (Hand-Pinched Lamb Dumpling Soup)", "blurb": "Delicate tiny Tashkent boiled lamb dumplings served in fragrant tomato-and-dill broth with sour cream.", "ings": ["flour", "lamb", "onion", "tomato", "dill", "sour cream", "black pepper"]},
    ],
    "kg": [
        {"name": "Kyrgyz Kuurdak (Pan-Roasted Lamb & Potatoes)", "blurb": "Hearty Bishkek nomadic skillet dish searing tender lamb chunks with caramelized onions, garlic, and potatoes.", "ings": ["lamb", "potato", "onion", "garlic", "black pepper", "vegetable oil"]},
        {"name": "Kyrgyz Samsa (Flaky Clay-Oven Lamb Turnovers)", "blurb": "Crisp Bishkek tandoor-baked triangular pastries packed with juicy chopped lamb, onion, and cumin.", "ings": ["flour", "butter", "lamb", "onion", "cumin", "sesame seed", "egg"]},
        {"name": "Kyrgyz Boorsok (Golden Fried Puffed Bread Bites)", "blurb": "Traditional Kyrgyz pillowy diamond-shaped fried dough bites served warm with honey and clotted cream.", "ings": ["flour", "milk", "yeast", "butter", "sugar", "honey", "vegetable oil"]},
        {"name": "Kyrgyz Ashlyam-Fu (Chilled Spicy Starch Noodles)", "blurb": "Iconic Karakol cold soup pairing wheat noodles and starch jelly in tangy chili-garlic vinegar broth.", "ings": ["noodle", "vinegar", "garlic", "chili", "egg", "cilantro", "soy sauce"]},
    ],
    "tj": [
        {"name": "Tajik Sambusa (Crisp Baked Pumpkin & Lamb Pastry)", "blurb": "Golden Dushanbe flaky tandoor turnovers stuffed with spiced lamb, sweet pumpkin, onion, and cumin.", "ings": ["flour", "butter", "lamb", "pumpkin", "onion", "cumin", "black pepper"]},
        {"name": "Tajik Mantu (Steamed Spiced Beef Dumplings)", "blurb": "Plump steamed Tajik wheat dumplings filled with peppered minced beef and onion, topped with tangy yogurt.", "ings": ["flour", "ground beef", "onion", "yogurt", "dill", "black pepper", "garlic"]},
        {"name": "Tajik Shakarob (Fresh Tomato, Herb & Flatbread Salad)", "blurb": "Refreshing chilled Pamir salad tossing ripe tomato, cucumber, onion, basil, and torn flatbread in yogurt.", "ings": ["tomato", "cucumber", "onion", "basil", "cilantro", "yogurt", "bread"]},
        {"name": "Tajik Halvaitar (Warm Spiced Cardamom Pudding)", "blurb": "Comforting Dushanbe celebratory golden butter-toasted semolina pudding scented with cardamom and walnuts.", "ings": ["flour", "butter", "sugar", "cardamom", "walnut", "vanilla"]},
        {"name": "Tajik Chak-Chak (Honey Walnut Pastry)", "blurb": "Festive Dushanbe crunchy fried dough bites glazed glossy with mountain honey and toasted walnuts.", "ings": ["flour", "egg", "honey", "sugar", "walnut", "vegetable oil"]},
        {"name": "Tajik Shashlik (Charred Cumin Lamb Skewers)", "blurb": "Smoky Dushanbe charcoal-grilled lamb skewers seasoned with coriander seeds, cumin, vinegar, and sweet onion.", "ings": ["lamb", "onion", "vinegar", "cumin", "coriander spice", "paprika"]},
        {"name": "Tajik Chakka Herb & Cucumber Spread", "blurb": "Tangy chilled Tajik strained yogurt mezze folded with crisp diced cucumber, fresh dill, mint, and garlic.", "ings": ["yogurt", "cucumber", "dill", "mint", "garlic", "black pepper"]},
    ],
    "jo": [
        {"name": "Jordanian Musakhan (Sumac Roast Chicken on Flatbread)", "blurb": "Beloved Levantine roast chicken piled over taboon flatbread with caramelized onions, tangy sumac, and pine nuts.", "ings": ["chicken", "onion", "sumac", "pine nut", "olive oil", "bread", "allspice"]},
        {"name": "Jordanian Zarb (Bedouin Spiced Roast Lamb & Veg)", "blurb": "Succulent Wadi Rum slow-roasted spiced lamb baked tender alongside potato, carrot, onion, and cardamom.", "ings": ["lamb", "potato", "carrot", "onion", "garlic", "cardamom", "cinnamon", "olive oil"]},
        {"name": "Jordanian Fattoush with Sumac & Mint", "blurb": "Crisp Amman garden salad tossing cucumber, ripe tomato, radish, fresh mint, sumac, pomegranate, and olive oil.", "ings": ["cucumber", "tomato", "radish", "mint", "sumac", "pomegranate", "olive oil", "lemon"]},
        {"name": "Jordanian Hareesa (Sweet Semolina Almond Cake)", "blurb": "Golden baked Amman semolina cake drenched in fragrant orange-blossom honey syrup and crowned with almonds.", "ings": ["semolina", "yogurt", "butter", "sugar", "almond", "orange blossom water", "honey"]},
    ],
    "ye": [
        {"name": "Yemeni Saltah (Sizzling Fenugreek Lamb Stew)", "blurb": "Yemen's national bubbling clay-pot spiced lamb stew topped with frothy whipped fenugreek and zesty salsa.", "ings": ["lamb", "fenugreek", "tomato", "onion", "garlic", "cumin", "coriander spice", "chili"]},
        {"name": "Yemeni Sahawiq (Chilled Spiced Tomato & Herb Salsa)", "blurb": "Bright Sana'a table condiment blending ripe tomato, fresh cilantro, garlic, green chili, cumin, and lemon.", "ings": ["tomato", "cilantro", "garlic", "green chili", "cumin", "lemon"]},
    ],
    "om": [
        {"name": "Omani Majboos al-Dajaj (Spiced Saffron Chicken Rice)", "blurb": "Fragrant Muscat golden basmati rice slow-cooked with spiced chicken, dried black lime, saffron, and cardamom.", "ings": ["chicken", "basmati rice", "lime", "saffron", "cardamom", "cinnamon", "onion", "tomato"]},
        {"name": "Omani Fattoush & Pomegranate Salad", "blurb": "Crisp chilled Muscat salad combining cucumber, ripe tomato, radish, mint, sumac, pomegranate, and lime.", "ings": ["cucumber", "tomato", "radish", "mint", "sumac", "pomegranate", "lime", "olive oil"]},
    ],
    "by": [
        {"name": "Belarusian Syrniki (Sweet Cottage Cheese Cakes)", "blurb": "Beloved Minsk pan-seared sweet farmer's cheese cakes served warm with wildflower honey and sour cream.", "ings": ["cottage cheese", "flour", "egg", "sugar", "vanilla", "butter", "sour cream"]},
        {"name": "Belarusian Machanka (Creamy Pork & Sausage Stew)", "blurb": "Hearty Minsk slow-simmered pork rib and smoked sausage gravy thickened with sour cream, onion, and dill.", "ings": ["pork", "sausage", "sour cream", "onion", "flour", "dill", "bay leaf"]},
        {"name": "Belarusian Berry Nalistniki (Sweet Blueberry Torte)", "blurb": "Delicate Minsk skillet crepes layered with sweetened farmer's cheese, wild blueberries, and vanilla.", "ings": ["flour", "milk", "egg", "cottage cheese", "blueberry", "sugar", "butter", "vanilla"]},
        {"name": "Belarusian Zhur (Tangy Oat & Bacon Soup)", "blurb": "Traditional comforting Belarusian fermented-oat broth simmered with smoky bacon, potato, onion, and garlic.", "ings": ["oats", "bacon", "potato", "onion", "garlic", "bay leaf", "dill"]},
        {"name": "Belarusian Beetroot & Horseradish Salad", "blurb": "Crisp chilled Minsk table salad tossing roasted ruby beets with grated apple, walnut, dill, and sour cream.", "ings": ["beet", "apple", "walnut", "dill", "sour cream", "garlic"]},
    ],
    "ba": [
        {"name": "Bosnian Klepe (Steamed Beef Dumplings in Garlic Yogurt)", "blurb": "Hand-folded Sarajevo meat dumplings simmered tender and finished with tangy garlic yogurt and paprika butter.", "ings": ["flour", "ground beef", "onion", "yogurt", "garlic", "butter", "paprika"]},
        {"name": "Bosnian Sogan-Dolma (Stuffed Caramelized Onions)", "blurb": "Traditional Mostar sweet onion layers stuffed with spiced minced beef, rice, paprika, and tangy sour cream.", "ings": ["onion", "ground beef", "rice", "paprika", "tomato", "sour cream", "garlic"]},
        {"name": "Bosnian Hurmašice (Honey-Soaked Walnut Pastries)", "blurb": "Golden Sarajevo ridged baked butter cookies steeped warm in lemon-scented sugar and walnut syrup.", "ings": ["flour", "butter", "egg", "sugar", "walnut", "lemon", "vanilla"]},
        {"name": "Bosnian Šopska Salad with Kajmak & Peppers", "blurb": "Crisp chilled Balkan garden salad of ripe tomato, cucumber, roasted bell pepper, onion, and crumbled feta.", "ings": ["tomato", "cucumber", "bell pepper", "onion", "feta", "olive oil"]},
        {"name": "Bosnian Sirnica (Crisp Spiral Cheese Burek)", "blurb": "Flaky golden hand-stretched Sarajevo phyllo coil filled generously with tangy cottage cheese, egg, and cream.", "ings": ["phyllo", "cottage cheese", "egg", "sour cream", "butter", "milk"]},
        {"name": "Bosnian Baklava with Walnuts & Honey", "blurb": "Festive Sarajevo layered crisp phyllo pastry packed with crushed walnuts and bathed in lemon honey.", "ings": ["phyllo", "walnut", "butter", "sugar", "honey", "lemon"]},
    ],
    "lu": [
        {"name": "Gromperekichelcher (Luxembourg Crispy Potato Pancakes)", "blurb": "Iconic Luxembourg festival golden grated potato fritters seasoned with shallot, parsley, and crisp edges.", "ings": ["potato", "shallot", "parsley", "egg", "flour", "vegetable oil"]},
        {"name": "Quetschentaart (Luxembourg Spiced Plum Tart)", "blurb": "Beloved autumn Luxembourg baked yeast pastry tart lined thickly with halved purple plums and cinnamon sugar.", "ings": ["plum", "flour", "butter", "sugar", "yeast", "egg", "cinnamon"]},
        {"name": "F'rell am Rèisleck (Moselle Riesling Cream Trout)", "blurb": "Delicate Luxembourg pan-poached river trout bathed in crisp white wine, shallot, heavy cream, and parsley.", "ings": ["trout", "white wine", "heavy cream", "shallot", "butter", "parsley", "lemon"]},
        {"name": "Rieslingspaschtéit (Luxembourg Wine-Jelly Pork Pie)", "blurb": "Celebratory golden crusted pork and veal pâté loaf infused delicately with Moselle white wine and thyme.", "ings": ["pork", "veal", "flour", "butter", "white wine", "shallot", "thyme", "egg"]},
        {"name": "Kachkéis & Herb Rye Salad Plate (Luxembourg)", "blurb": "Crisp chilled Luxembourg bistro plate pairing tangy melted cheese spread with radish, cucumber, chive, and rye.", "ings": ["cheese", "radish", "cucumber", "chive", "rye bread", "mustard"]},
    ],
    "si": [
        {"name": "Kranjska Klobasa (Slovenian Carniolan Sausage & Mustard)", "blurb": "Protected Slovenian smoked pork sausage gently poached and served hot with tangy mustard and sauerkraut.", "ings": ["sausage", "pork", "sauerkraut", "mustard", "garlic", "black pepper"]},
        {"name": "Prekmurska Gibanica (Slovenian Layered Poppy-Apple Cake)", "blurb": "Iconic Slovenian multi-layered festive pastry uniting poppy seed, cottage cheese, walnut, and spiced apple.", "ings": ["phyllo", "apple", "walnut", "cottage cheese", "sugar", "butter", "cinnamon"]},
        {"name": "Bled Cream Cake (Kremna Rezina)", "blurb": "Famous Lake Bled crisp puff pastry layered tall with velvety vanilla egg custard and whipped heavy cream.", "ings": ["puff pastry", "milk", "egg", "sugar", "vanilla", "heavy cream", "butter"]},
        {"name": "Štruklji (Slovenian Rolled Cottage Cheese Dumplings)", "blurb": "Traditional Slovenian steamed dough rolls filled with creamy cottage cheese, tarragon, and browned breadcrumbs.", "ings": ["flour", "cottage cheese", "egg", "tarragon", "butter", "breadcrumbs", "sour cream"]},
        {"name": "Slovenian Dandelion & Warm Potato Salad", "blurb": "Bright spring Ljubljana salad tossing bitter greens with warm sliced potato, pumpkin-seed oil, and garlic.", "ings": ["arugula", "potato", "garlic", "vinegar", "olive oil", "egg"]},
    ],
    "md": [
        {"name": "Mămăligă cu Brânză și Smântână (Moldovan Polenta)", "blurb": "Moldova's comforting golden cornmeal polenta served warm with tangy sheep feta, sour cream, and butter.", "ings": ["cornmeal", "feta", "sour cream", "butter", "dill"]},
        {"name": "Sarmale Moldovenești (Stuffed Cabbage & Pork Rolls)", "blurb": "Festive Chișinău slow-braised sour cabbage rolls stuffed with seasoned pork, rice, tomato, and fresh dill.", "ings": ["cabbage", "pork", "rice", "onion", "tomato", "dill", "paprika"]},
        {"name": "Zeamă Moldovenească (Sour Chicken & Homemade Noodle Soup)", "blurb": "Restorative Moldovan clear chicken noodle soup brightened with lovage, parsley, carrot, and lemon.", "ings": ["chicken", "noodle", "carrot", "onion", "parsley", "lemon", "bell pepper"]},
        {"name": "Cușma lui Guguță (Moldovan Cherry Crepe Cake)", "blurb": "Iconic Chișinău pyramid dessert stacking sour-cherry filled crepes beneath rich whipped vanilla sour cream.", "ings": ["cherry", "flour", "milk", "egg", "sour cream", "sugar", "chocolate"]},
        {"name": "Mititei Moldovenești (Charred Garlic Beef Rolls)", "blurb": "Smoky Chișinău charcoal-grilled spiced beef and pork rolls served hot with tangy mustard and garlic.", "ings": ["ground beef", "pork", "garlic", "paprika", "thyme", "black pepper", "mustard"]},
    ],
    "ee": [
        {"name": "Estonian Verivorst & Lingonberry (Spiced Roast Sausage)", "blurb": "Traditional Tallinn festive pan-browned spiced pork and barley sausage paired with tangy berry compote.", "ings": ["sausage", "barley", "onion", "marjoram", "cranberry", "butter", "potato"]},
        {"name": "Estonian Kiluvõileib (Spiced Sprat & Egg Rye Open Sandwich)", "blurb": "Iconic Tallinn Baltic open-faced dark rye bread topped with cured fish, sliced boiled egg, butter, and chive.", "ings": ["herring", "rye bread", "egg", "butter", "chive", "dill"]},
        {"name": "Estonian Kohuke (Chocolate-Glazed Vanilla Curd Bar)", "blurb": "Beloved Estonian chilled sweet vanilla farmer's cheese confection coated crisp in dark chocolate.", "ings": ["cottage cheese", "chocolate", "butter", "sugar", "vanilla"]},
    ],
    "lv": [
        {"name": "Latvian Pelēkie Zirņi ar Speķi (Grey Peas & Smoked Bacon)", "blurb": "Latvia's iconic winter comfort dish tossing tender earthy peas with crisp caramelized onion and smoky bacon.", "ings": ["peas", "bacon", "onion", "sour cream", "black pepper", "butter"]},
    ],
    "gd": [
        {"name": "Grenadian Callaloo Soup (Creamy Coconut Dasheen Broth)", "blurb": "Velvety St. George's soup simmering island greens, okra, coconut milk, crab, thyme, and nutmeg.", "ings": ["spinach", "okra", "coconut milk", "crab", "thyme", "garlic", "nutmeg", "onion"]},
        {"name": "Grenadian Lambi Souse (Chilled Spiced Conch Salad)", "blurb": "Bright refreshing Spice Isle chilled shellfish salad marinated in fresh lime, cucumber, onion, and habanero.", "ings": ["clam", "lime", "cucumber", "red onion", "habanero", "parsley", "garlic"]},
        {"name": "Grenadian Pelau (Caramelized Chicken & Coconut Rice)", "blurb": "Hearty one-pot Grenadian rice simmered with browned chicken, pigeon peas, pumpkin, thyme, and coconut milk.", "ings": ["chicken", "rice", "peas", "coconut milk", "pumpkin", "thyme", "brown sugar"]},
        {"name": "Grenadian Curried Goat with Nutmeg", "blurb": "Fragrant slow-braised Spice Isle goat curry scented warmly with freshly grated nutmeg, ginger, and thyme.", "ings": ["goat", "curry powder", "nutmeg", "ginger", "thyme", "garlic", "onion", "potato"]},
        {"name": "Grenadian Sweet Potato & Coconut Pudding", "blurb": "Moist spiced baked Grenadian sweet potato cake rich with nutmeg, cinnamon, ginger, and brown sugar.", "ings": ["sweet potato", "coconut milk", "brown sugar", "nutmeg", "cinnamon", "ginger", "butter"]},
    ],
    "vc": [
        {"name": "Vincentian Roasted Breadfruit & Fried Jackfish", "blurb": "National dish of St. Vincent pairing fire-roasted smoky breadfruit with crisp lime-seasoned coastal fish.", "ings": ["breadfruit", "white fish", "lime", "garlic", "onion", "thyme", "vegetable oil"]},
        {"name": "Vincentian Madongo Dumplings (Spiced Arrowroot Dumplings)", "blurb": "Traditional Kingstown pan-browned arrowroot and grated coconut dumplings scented with nutmeg and cinnamon.", "ings": ["cornstarch", "coconut", "flour", "nutmeg", "cinnamon", "brown sugar", "butter"]},
        {"name": "Vincentian Creole Stewed Snapper", "blurb": "Whole island red snapper braised tender in tangy Kingstown tomato, bell pepper, thyme, and lime gravy.", "ings": ["white fish", "tomato", "bell pepper", "thyme", "onion", "garlic", "lime", "habanero"]},
        {"name": "Vincentian Green Mango & Cucumber Chow", "blurb": "Crisp chilled island street salad tossing tart mango, cool cucumber, cilantro, garlic, lime, and hot pepper.", "ings": ["mango", "cucumber", "cilantro", "garlic", "lime", "habanero"]},
        {"name": "Vincentian Pelau (Spiced Chicken & Pigeon Pea Rice)", "blurb": "Festive one-pot browned chicken and rice simmered rich in coconut milk, peas, pumpkin, and thyme.", "ings": ["chicken", "rice", "peas", "coconut milk", "pumpkin", "thyme", "onion"]},
    ],
    "tc": [
        {"name": "Turks and Caicos Guava Duff (Steamed Guava Roulade)", "blurb": "Beloved Providenciales warm sweet guava-filled rolled cake draped in velvety vanilla butter glaze.", "ings": ["flour", "butter", "sugar", "egg", "vanilla", "cinnamon", "guava"]},
        {"name": "Turks and Caicos Coconut Sweet Potato Pie", "blurb": "Golden baked island sweet potato custard pie scented warmly with coconut milk, nutmeg, and brown sugar.", "ings": ["sweet potato", "coconut milk", "brown sugar", "egg", "butter", "nutmeg", "flour"]},
        {"name": "Turks and Caicos Grilled Spiny Lobster with Lime", "blurb": "Char-grilled sweet Caicos spiny lobster tail brushed generously with melted garlic, thyme, and lime butter.", "ings": ["lobster", "butter", "garlic", "lime", "thyme", "parsley"]},
        {"name": "Turks and Caicos Conch Chowder", "blurb": "Hearty Providenciales tomato-based coastal shellfish chowder simmered with potato, celery, thyme, and chili.", "ings": ["clam", "tomato", "potato", "celery", "onion", "thyme", "habanero"]},
        {"name": "Turks and Caicos Island Peas & Rice", "blurb": "Classic Providenciales fluffy rice simmered with pigeon peas, smoky bacon, sweet pepper, tomato, and thyme.", "ings": ["rice", "peas", "bacon", "bell pepper", "tomato", "thyme", "onion"]},
    ],
    "ky": [
        {"name": "Cayman-Style Braised Beef (Slow-Spiced Peppers & Beef)", "blurb": "National dish of the Cayman Islands slow-braising shredded beef with sweet peppers, cassava, garlic, and chili.", "ings": ["beef", "bell pepper", "cassava", "onion", "garlic", "thyme", "habanero", "tomato"]},
        {"name": "Cayman Heavy Cake (Spiced Cassava Coconut Pudding)", "blurb": "Traditional dense baked Caymanian grated cassava cake rich with coconut milk, brown sugar, and nutmeg.", "ings": ["cassava", "coconut milk", "brown sugar", "butter", "nutmeg", "cinnamon", "vanilla"]},
        {"name": "Cayman Marinated Conch Ceviche", "blurb": "Refreshing chilled Grand Cayman raw shellfish salad cured bright in lime, orange juice, onion, and chili.", "ings": ["clam", "lime", "orange", "red onion", "bell pepper", "habanero", "cilantro"]},
        {"name": "Cayman Grilled Mahi-Mahi with Mango Salsa", "blurb": "Char-seared Caribbean mahi-mahi crowned with bright diced ripe mango, red onion, cilantro, and fresh lime.", "ings": ["white fish", "mango", "red onion", "cilantro", "lime", "garlic", "olive oil"]},
    ],
    "bm": [
        {"name": "Bermudian Shark Hash (Spiced Curried Fish Skillet)", "blurb": "Traditional Hamilton minced coastal white fish sautéed fragrant with thyme, curry spice, onion, and sherry-style wine.", "ings": ["white fish", "curry powder", "thyme", "onion", "garlic", "chili", "lemon"]},
        {"name": "Bermudian Hoppin' John (Black-Eyed Peas & Rice)", "blurb": "Hearty Hamilton one-pot rice simmered with black-eyed peas, smoky bacon, thyme, onion, and sweet pepper.", "ings": ["rice", "black-eyed peas", "bacon", "bell pepper", "onion", "thyme", "garlic"]},
        {"name": "Bermudian Ginger & Molasses Spice Cake", "blurb": "Warm fragrant island baked gingerbread cake enriched with dark molasses, fresh ginger, cinnamon, and butter.", "ings": ["flour", "molasses", "ginger", "cinnamon", "butter", "brown sugar", "egg"]},
        {"name": "Bermudian Pawpaw Montespan (Baked Papaya & Beef)", "blurb": "Classic Bermudian layered casserole baking green papaya with seasoned ground beef, tomato, and cheddar.", "ings": ["papaya", "ground beef", "tomato", "onion", "cheddar", "thyme", "garlic"]},
        {"name": "Bermudian Avocado & Citrus Salad", "blurb": "Crisp chilled Hamilton island salad pairing creamy avocado with bright orange, cucumber, red onion, and lime.", "ings": ["avocado", "orange", "cucumber", "red onion", "lime", "olive oil"]},
    ],
    "mq": [
        {"name": "Colombo de Poulet Martiniquais (Spiced Island Chicken)", "blurb": "Signature Fort-de-France fragrant chicken curry simmered with squash, eggplant, thyme, lime, and colombo spice.", "ings": ["chicken", "pumpkin", "eggplant", "curry powder", "thyme", "garlic", "lime", "onion"]},
        {"name": "Féroce d'Avocat (Martinique Avocado & Saltfish Dip)", "blurb": "Bold chilled Fort-de-France spread blending creamy avocado, flaked salted cod, cassava flour, lime, and chili.", "ings": ["avocado", "cod", "cassava", "lime", "garlic", "habanero", "scallion"]},
        {"name": "Blanc-Manger Coco Martiniquais (Chilled Coconut Pudding)", "blurb": "Silky chilled Martinique coconut milk pudding delicately perfumed with lime zest, cinnamon, and vanilla.", "ings": ["coconut milk", "condensed milk", "sugar", "lime", "cinnamon", "vanilla"]},
    ],
    "cw": [
        {"name": "Sopi di Mondongo Curaçao (Spiced Tripe & Beef Soup)", "blurb": "Hearty Willemstad celebratory soup slow-simmered with beef, potato, sweet pepper, lime, capers, and cumin.", "ings": ["beef", "potato", "bell pepper", "tomato", "caper", "lime", "cumin", "onion"]},
        {"name": "Karni Stoba Curaçao (Slow-Braised Beef Stew)", "blurb": "Rich Dutch-Caribbean Willemstad beef stew cooked fall-apart tender with tomato, sweet pepper, garlic, and nutmeg.", "ings": ["beef", "tomato", "bell pepper", "onion", "garlic", "nutmeg", "cumin"]},
        {"name": "Tutu Curaçao (Black-Eyed Pea & Cornmeal Polenta)", "blurb": "Traditional Willemstad savory-sweet yellow cornmeal mash folded with black-eyed peas, coconut milk, and butter.", "ings": ["cornmeal", "black-eyed peas", "coconut milk", "butter", "onion", "brown sugar"]},
        {"name": "Salada di Pisca Curaçao (Chilled Lime Fish Salad)", "blurb": "Crisp chilled Willemstad island salad tossing poached flaked white fish with cucumber, red onion, bell pepper, and lime.", "ings": ["white fish", "cucumber", "red onion", "bell pepper", "lime", "olive oil"]},
    ],
    "vi": [
        {"name": "Crucian Stewed Oxtail with Butter Beans (USVI)", "blurb": "Rich St. Croix slow-braised oxtail simmered tender with creamy white beans, thyme, allspice, and tomato.", "ings": ["oxtail", "white bean", "thyme", "allspice", "tomato", "onion", "garlic"]},
        {"name": "Virgin Islands Vienna Cake (Layered Jam Sponge Cake)", "blurb": "Festive St. Thomas golden multi-layered butter sponge cake filled with sweet guava-apricot jam and vanilla.", "ings": ["flour", "butter", "sugar", "egg", "apricot", "vanilla", "milk"]},
    ],
    "uy": [
        {"name": "Guiso de Lentejas Uruguayo (Chorizo & Lentil Stew)", "blurb": "Hearty Montevideo winter stew slow-simmering earthy lentils with smoky chorizo, potato, squash, and paprika.", "ings": ["lentil", "chorizo", "potato", "pumpkin", "tomato", "onion", "paprika"]},
        {"name": "Milanesa a la Napolitana Uruguaya", "blurb": "Crispy Montevideo breaded beef cutlet baked bubbling under tangy tomato sauce, ham, mozzarella, and oregano.", "ings": ["beef", "breadcrumbs", "egg", "tomato", "ham", "mozzarella", "oregano"]},
    ],
    "py": [
        {"name": "Vori-Vori (Paraguayan Cornmeal Dumpling Chicken Soup)", "blurb": "Beloved Asunción golden chicken broth floating tender cheese-and-cornmeal dumplings with oregano and carrot.", "ings": ["chicken", "cornmeal", "cheddar", "carrot", "onion", "tomato", "oregano"]},
        {"name": "Bife Koygua (Paraguayan Pan-Seared Beef & Egg)", "blurb": "Classic Paraguayan comfort skillet searing tender beef steak under caramelized onions, tomato, and sunny eggs.", "ings": ["beef", "egg", "onion", "tomato", "bell pepper", "garlic", "olive oil"]},
    ],
    "gp": [
        {"name": "Dombrés aux Crevettes (Guadeloupe Shrimp & Dumpling Stew)", "blurb": "Beloved Pointe-à-Pitre rich tomato-and-thyme shrimp stew simmered with pillowy hand-rolled flour dumplings.", "ings": ["shrimp", "flour", "tomato", "thyme", "garlic", "onion", "habanero", "lime"]},
    ],
    "sr": [
        {"name": "Surinamese Bara (Crisp Spiced Lentil Flatbread)", "blurb": "Iconic Paramaribo puffy fried spiced lentil-and-spinach dough rings seasoned with cumin, turmeric, and garlic.", "ings": ["flour", "lentil", "spinach", "cumin", "turmeric", "garlic", "vegetable oil"]},
    ],
    "ag": [
        {"name": "Antiguan Ginger & Coconut Drops (Sweet Candy)", "blurb": "Traditional chewy Antiguan diced coconut sweet simmered with fresh ginger, brown sugar, and cinnamon.", "ings": ["coconut", "brown sugar", "ginger", "cinnamon", "vanilla"]},
        {"name": "Antiguan Spiced Plantain Tarts (Baked Island Pastry)", "blurb": "Crisp golden St. John's turnover pastries filled with sweet cinnamon-and-nutmeg mashed ripe plantain.", "ings": ["plantain", "flour", "butter", "brown sugar", "cinnamon", "nutmeg", "vanilla"]},
        {"name": "Antiguan Curried Chicken & Spinners", "blurb": "Hearty Antiguan slow-simmered Caribbean chicken curry studded with hand-rolled dumplings, potato, and thyme.", "ings": ["chicken", "potato", "curry powder", "thyme", "onion", "garlic", "habanero", "flour"]},
    ],
    # Stub replacements for AZ & WS (keeps both >= 16 while dropping generic stubs!)
    "az": [
        {"name": "Azerbaijani Choban Salati (Crisp Shepherd Salad)", "blurb": "Bright chilled Baku salad tossing diced ripe tomato, crisp cucumber, sweet onion, cilantro, mint, and lemon.", "ings": ["tomato", "cucumber", "red onion", "cilantro", "mint", "lemon", "olive oil"]},
    ],
    "ws": [
        {"name": "Samoan Fa'alifu Taro (Taro in Warm Coconut Cream)", "blurb": "Classic Apia comfort side simmering tender cubed island taro in freshly pressed coconut milk and sweet onion.", "ings": ["taro", "coconut milk", "onion", "garlic", "lime"]},
    ],
    # Dessert coverage push for ET, GE, MZ (already >= 16 dishes!) -> drops countriesMissingDessert 11 -> 5!
    "et": [
        {"name": "Ethiopian Honey Himbasha (Spiced Cardamom Cake)", "blurb": "Festive Addis Ababa wheel-shaped sweet baked cake perfumed with cardamom, raisins, butter, and wildflower honey.", "ings": ["flour", "honey", "cardamom", "raisin", "butter", "yeast", "sugar"]},
        {"name": "Ethiopian Spiced Banana & Honey Cake", "blurb": "Moist aromatic Addis Ababa baked ripe banana cake infused with roasted cardamom, cinnamon, and honey.", "ings": ["banana", "flour", "honey", "cardamom", "cinnamon", "butter", "egg", "vanilla"]},
    ],
    "ge": [
        {"name": "Georgian Churchkhela (Walnut & Grape Sweet)", "blurb": "Iconic Kakheti hand-dipped walnut strings coated chewy in thick flour-thickened sweet grape must.", "ings": ["walnut", "grape", "flour", "honey", "sugar"]},
        {"name": "Pelamushi (Georgian Spiced Grape Juice Pudding)", "blurb": "Velvety chilled Tbilisi autumn pudding of thickened dark grape juice crowned with toasted walnuts.", "ings": ["grape", "cornmeal", "flour", "sugar", "walnut", "vanilla"]},
    ],
    "mz": [
        {"name": "Bolo Polana (Mozambican Cashew & Potato Cake)", "blurb": "Famous Maputo moist baked cake uniting toasted ground cashews, mashed potato, citrus zest, butter, and sugar.", "ings": ["cashew", "potato", "butter", "sugar", "egg", "orange", "vanilla"]},
        {"name": "Cocada Moçambicana (Spiced Toasted Coconut Sweet)", "blurb": "Traditional coastal Mozambican chewy caramelized grated coconut sweet scented with cinnamon and vanilla.", "ings": ["coconut", "brown sugar", "sugar", "cinnamon", "vanilla", "butter"]},
        {"name": "Salada de Manga Moçambicana (Mango & Chili Salad)", "blurb": "Refreshing chilled Maputo salad of ripe tropical mango, red onion, cucumber, cilantro, lime, and peri-peri.", "ings": ["mango", "cucumber", "red onion", "cilantro", "lime", "chili"]},
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="FlavorNet-V15 Round 11 Wave 4A Non-Africa <=15 + Desserts + Stubs")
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
    # PASS 1: Patch ALL 5 Wave 3B Catches (#78/#79)
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])

        # 1a. In-place re-synthesis replacements (PG Lamb flaps, AW Cala Arubano, GF Cassava cake, AG Fudge/Brittle/Chicken curry)
        repl = WAVE3B_REPLACEMENTS.get((cid, nf))
        if repl:
            # Skip Cala Arubano if already fixed to course=0 (idempotency!)
            if cid == "aw" and nf == "cala arubano (crispy black-eyed pea fritters)" and rec[9] == 0:
                continue
            ing_ids, _ = map_ingredients_to_active_vocab(repl["ings"], ings, active_ids, vocab_lookup)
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
            stats["P1_replace_wave3b_catch"] += 1
            continue

        # 1b. Localize VU Bougna blurb (remove "New Caledonia")
        if cid == "vu" and nf == "bougna" and "caledonia" in rec[6].lower():
            used_blurbs.discard(rec[6].strip())
            rec[6] = "Traditional Vanuatu earth-oven banana-leaf parcel of yam, taro, chicken, and rich fresh coconut cream."
            used_blurbs.add(rec[6])
            stats["P1_localize_vu_bougna"] += 1

        # 1c. Patch FM Fina'denne' -> Dip & Small Plate, lane=fresh, 10m
        if cid == "fm" and "fina'denne" in nf:
            changed = False
            if rec[2] != 12:
                rec[2] = 12; changed = True
            if dbin.cat[i] != CAT_IDX["dip_small_plate"]:
                dbin.cat[i] = CAT_IDX["dip_small_plate"]
                dbin.dish_flags[i] |= 2
                changed = True
            if rec[9] != 2:
                rec[9] = 2; changed = True
            if rec[10] != 0:
                rec[10] = 0
                dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 0)
                changed = True
            if rec[4] != 10 or dbin.cook_cal[i] != 10:
                rec[4] = 10; dbin.cook_cal[i] = 10; changed = True
            if dbin.arch[i] != ARCH_IDX["dip_mezze_spread"]:
                dbin.arch[i] = ARCH_IDX["dip_mezze_spread"]
                dbin.lineage[i] = infer_lineage_from_arch(
                    rec[0], rec[6], [ings[k] for k in rec[7]], ARCH_IDX["dip_mezze_spread"], 12, rec[3], 0, 2, rec[5]
                )
                changed = True
            if changed:
                stats["P1_patch_fm_finadenne"] += 1

    # -----------------------------------------------------------------------
    # PASS 2: Wave 4A (26 Non-African <= 15 Countries -> >= 16!) + Stub Purge + ET/GE/MZ Desserts
    # -----------------------------------------------------------------------
    mena_harvest = json.loads((EXT_DIR / "mena_caucasus_deep_harvest.json").read_text(encoding="utf-8")).get("countries", {})
    asia_harvest = json.loads((EXT_DIR / "asia_deep_harvest.json").read_text(encoding="utf-8")).get("countries", {})
    aoe_harvest = json.loads((EXT_DIR / "americas_oceania_europe_deep_harvest.json").read_text(encoding="utf-8")).get("countries", {})
    wr_harvest = json.loads((EXT_DIR / "wiki_rotated_replacements.json").read_text(encoding="utf-8")).get("countries", {})

    # Drop 8 generic q <= -25 stubs across TJ(2), OM(1), BA(1), SI(1), MD(1), AZ(1), WS(1) -> hardStubsQleNeg25: 9 -> 1!
    stub_drop_keys = {
        ("tj", "tajik cookies"),
        ("tj", "tajik bread"),
        ("om", "omani chicken"),
        ("ba", "bosnian bread"),
        ("si", "slovenian cookies"),
        ("md", "moldovan bread"),
        ("az", "azerbaijan salad"),
        ("ws", "samoan fish"),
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
        if (cid, nf) in stub_drop_keys:
            drop_indices.add(i)
            stats["P2_drop_generic_stub"] += 1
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

    # Targets: >= 16 for all 26 Wave 4A + AZ/WS; plus dessert additions for ET, GE, MZ!
    all_target_cids = list(WAVE4A_COUNTRIES) + ["az", "ws", "et", "ge", "mz"]

    for cid in all_target_cids:
        if cid not in country_to_idx:
            continue
        cidx = country_to_idx[cid]
        is_dessert_push = cid in ("et", "ge", "mz")
        target_n = (cur_counts[cid] + len(WAVE4A_CURATED_DISHES[cid])) if is_dessert_push else 16
        if not is_dessert_push and cur_counts[cid] >= target_n:
            continue
        # For dessert push countries, only add curated entries not already present (100% idempotent!)
        iso_up = cid.upper()
        pool: list[tuple[dict[str, Any], bool]] = []
        for item in WAVE4A_CURATED_DISHES.get(cid, []):
            pool.append((item, False))
        if not is_dessert_push:
            for src_dict in (wr_harvest, mena_harvest, asia_harvest, aoe_harvest):
                c_entry = src_dict.get(iso_up) or src_dict.get(cid)
                if isinstance(c_entry, dict):
                    for item in c_entry.get("dishes") or []:
                        pool.append((item, True))

        added_here = 0
        for item, is_raw_harvest in pool:
            if not is_dessert_push and cur_counts[cid] >= target_n:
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
            stats["P2_wave4a_added"] += 1

        if added_here > 0 and cid in WAVE4A_COUNTRIES:
            stats["P2_countries_lifted"] += 1

    # -----------------------------------------------------------------------
    # PASS 3: Finalize & Sync
    # -----------------------------------------------------------------------
    if args.apply:
        sync_info = finalize_and_sync_atlas(atlas, dbin, drop_indices=drop_indices, affected_cidxs=affected_cidxs)
        stats["P3_p1_swaps"] = sync_info["p1_swaps"]

    final_n = len(atlas["dishes"]) - (0 if args.apply else len(drop_indices))
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== V15 ROUND 11 FIXES ({mode}) | {n_orig:,} -> {final_n:,} dishes ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:36s}: {v:,}")
    low_4a = [(cid, cur_counts[cid]) for cid in WAVE4A_COUNTRIES if cur_counts[cid] < 16]
    missing_sweet_all = sorted(c["id"] for c in countries if 3 not in existing_courses[c["id"]])
    print(f"  Wave 4A countries still < 16        : {len(low_4a)} {low_4a}")
    print(f"  GLOBAL countries missing dessert    : {len(missing_sweet_all)} {missing_sweet_all}")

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
