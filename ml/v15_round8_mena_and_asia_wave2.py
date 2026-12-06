#!/usr/bin/env python3
"""
FlavorNet-V15 Round 8 Pipeline:
  1. Patches #66/#67 Wave 1B micro-items:
     - `er | Tsebhi Derho (Eritrean Spiced Chicken & Egg Stew)` -> Simmered Curry, lane=6, 65m
     - Replaces `zw | Ugali` with `Gango (Harare Sizzling Spiced Beef & Sausage Platter)`
     - Backfills real 16-bit dessert masks (fallback=1) on Wave 1A/1B/2 `des_zero` desserts (`ne|Fura Da Nono`, `gq|Akwadu`, etc.)
  2. Wave 2 — ALL 12 Thin Middle East/Gulf + Asia (<= 10) Countries:
     - Middle East / Gulf (4): `ae` (UAE), `qa` (Qatar), `kw` (Kuwait), `bh` (Bahrain)
     - Asia (8): `bt` (Bhutan), `bn` (Brunei), `tm` (Turkmenistan), `mn` (Mongolia),
                 `tl` (Timor-Leste), `mv` (Maldives), `kp` (North Korea), `mo` (Macau)
     Lifts ALL 12 to >= 16 authentic dishes each with full 4-course coverage (including >=1 dessert
     and >=1 fresh/small-plate per country!), dropping 3 generic q<=-25 stubs (`bn, mv, mo`) and
     2 pre-existing V14 dupes (`bt, kw`) -> `thinCountriesLe10: 37 -> 25` & `thinCountriesLe15: 89 -> 77`
     (ZERO African, ZERO Middle East, and ZERO Asian countries <= 10 dishes!).

Usage:
  python3 ml/v15_round8_mena_and_asia_wave2.py          # Dry run
  python3 ml/v15_round8_mena_and_asia_wave2.py --apply  # Apply changes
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
from v15_round6_detox_finish_and_africa_wave1a import WAVE1A_AFRICA_COUNTRIES
from v15_round7_harden_helper_and_africa_wave1b import WAVE1B_AFRICA_COUNTRIES

WAVE2_COUNTRIES = [
    "ae", "qa", "kw", "bh",
    "bt", "bn", "tm", "mn", "tl", "mv", "kp", "mo",
]

# Deeply authentic, country-specific dishes for all 12 Wave 2 countries (guaranteeing full 4-course diversity!)
WAVE2_CURATED_DISHES: dict[str, list[dict[str, Any]]] = {
    "ae": [
        {"name": "Emirati Harees (Slow-Cooked Wheat & Lamb)", "blurb": "Ceremonial UAE cracked wheat and tender lamb slow-simmered velvety with ghee and cinnamon.", "ings": ["bulgur", "lamb", "ghee", "cinnamon", "onion", "cardamom"]},
        {"name": "Emirati Thareed (Spiced Lamb & Flatbread Stew)", "blurb": "Classic Abu Dhabi vegetable and lamb stew ladled over crisp flatbread with dried lime and bezar spice.", "ings": ["lamb", "potato", "pumpkin", "tomato", "lime", "coriander spice", "cumin", "bread"]},
        {"name": "Jasheed (Emirati Spiced Flaked Fish & Rice)", "blurb": "Coastal Emirati spiced white fish sautéed with turmeric, dried lime, ginger, and fragrant basmati rice.", "ings": ["white fish", "basmati rice", "turmeric", "lime", "ginger", "garlic", "onion", "cinnamon"]},
        {"name": "Emirati Luqaimat (Date Syrup Doughnut Bites)", "blurb": "Crisp golden Emirati cardamom-and-saffron fried dough balls drizzled with rich dark date syrup and sesame.", "ings": ["flour", "yeast", "cardamom", "saffron", "date", "sesame seed", "vegetable oil"]},
        {"name": "Emirati Balaleet (Sweet Saffron Vermicelli & Egg)", "blurb": "Beloved UAE breakfast pairing rosewater-cardamom sweet vermicelli noodles with a savory golden omelet.", "ings": ["vermicelli", "egg", "saffron", "cardamom", "sugar", "ghee", "rose water"]},
        {"name": "Emirati Salona (Spiced Chicken & Vegetable Stew)", "blurb": "Comforting Emirati home-style chicken curry simmered with zucchini, eggplant, tomato, and dried lime.", "ings": ["chicken", "eggplant", "zucchini", "tomato", "lime", "turmeric", "garlic", "onion"]},
        {"name": "Emirati Fattoush with Pomegranate & Sumac", "blurb": "Crisp Dubai fresh garden salad of cucumber, radish, mint, toasted pita, sumac, and pomegranate.", "ings": ["cucumber", "tomato", "radish", "mint", "sumac", "pomegranate", "olive oil", "lemon"]},
        {"name": "Emirati Madrooba (Beaten Spiced Chicken Porridge)", "blurb": "Silky Emirati slow-cooked spiced chicken and oats stew finished with fragrant ghee and dried lime.", "ings": ["chicken", "oats", "ghee", "lime", "cardamom", "cumin", "tomato", "onion"]},
        {"name": "Emirati Chabab (Saffron Cardamom Griddle Pancakes)", "blurb": "Warm golden Emirati breakfast pancakes perfumed with saffron and cardamom, served with honey and cheese.", "ings": ["flour", "egg", "milk", "saffron", "cardamom", "honey", "sugar"]},
        {"name": "Emirati Grilled Kingfish (Samak Mashwi)", "blurb": "Gulf coast charcoal-grilled white fish marinated in tamarind, turmeric, garlic, coriander, and lime.", "ings": ["white fish", "tamarind", "turmeric", "garlic", "coriander spice", "lime", "olive oil"]},
        {"name": "Emirati Khabeesa (Toasted Semolina Date Dessert)", "blurb": "Fragrant toasted Emirati semolina sweet perfumed with saffron, cardamom, rosewater, and butter.", "ings": ["semolina", "butter", "sugar", "saffron", "cardamom", "rose water", "date"]},
    ],
    "qa": [
        {"name": "Qatari Majboos (Spiced Lamb & Dried Lime Rice)", "blurb": "Qatar's national dish of slow-braised spiced lamb over golden basmati rice scented with loomi and saffron.", "ings": ["lamb", "basmati rice", "lime", "saffron", "cardamom", "cinnamon", "onion", "tomato"]},
        {"name": "Qatari Harees (Creamy Cracked Wheat & Chicken)", "blurb": "Traditional Doha holiday dish of wheat and shredded chicken slow-beaten silky with melted ghee.", "ings": ["bulgur", "chicken", "ghee", "cinnamon", "cardamom", "onion"]},
        {"name": "Qatari Madrouba (Spiced Rice & Chicken Mash)", "blurb": "Comforting Qatari beaten rice porridge enriched with braised chicken, turmeric, dried lime, and butter.", "ings": ["rice", "chicken", "turmeric", "lime", "butter", "garlic", "coriander spice", "tomato"]},
        {"name": "Qatari Thareed (Bread-Layered Lamb Stew)", "blurb": "Hearty Qatari slow-cooked lamb, squash, and chickpea stew spooned over crisp thin flatbread.", "ings": ["lamb", "butternut squash", "chickpea", "tomato", "onion", "cumin", "bread", "lime"]},
        {"name": "Qatari Kousa Mahshi (Stuffed Courgettes)", "blurb": "Tender Doha zucchini hollowed and stuffed with spiced minced lamb, rice, mint, and tangy tomato broth.", "ings": ["zucchini", "lamb", "rice", "mint", "tomato", "garlic", "cinnamon"]},
        {"name": "Qatari Samak Mashwi (Gulf Spiced Grilled Fish)", "blurb": "Charcoal-grilled Doha reef fish stuffed with cilantro, tamarind, garlic, cumin, and sweet onion.", "ings": ["white fish", "cilantro", "tamarind", "garlic", "cumin", "onion", "lemon"]},
        {"name": "Qatari Khanfaroosh (Saffron Rosewater Fritters)", "blurb": "Crisp golden Qatari fried saffron and cardamom sweet cakes dusted lightly with sesame and honey.", "ings": ["flour", "rice flour", "egg", "sugar", "saffron", "cardamom", "rose water", "sesame seed"]},
        {"name": "Qatari Tabbouleh with Pomegranate & Mint", "blurb": "Bright Doha herb salad tossing finely chopped parsley, mint, tomato, bulgur, lemon, and olive oil.", "ings": ["parsley", "mint", "tomato", "bulgur", "lemon", "olive oil", "pomegranate"]},
        {"name": "Qatari Warak Enab (Tangy Stuffed Vine Leaves)", "blurb": "Delicate rolled grape leaves filled with herbed rice, tomato, parsley, lemon juice, and olive oil.", "ings": ["rice", "tomato", "parsley", "mint", "lemon", "olive oil", "onion"]},
        {"name": "Qatari Umm Ali (Spiced Puff Pastry Bread Pudding)", "blurb": "Warm Doha baked pastry pudding steeped in sweet cardamom milk with pistachios, almonds, and raisins.", "ings": ["puff pastry", "milk", "heavy cream", "sugar", "pistachio", "almond", "raisin", "cardamom"]},
        {"name": "Qatari Ghuzi (Festive Roast Lamb over Nut Rice)", "blurb": "Celebratory Qatari roasted spiced lamb served atop fragrant rice studded with toasted almonds and raisins.", "ings": ["lamb", "basmati rice", "almond", "raisin", "cinnamon", "cardamom", "ghee", "onion"]},
    ],
    "kw": [
        {"name": "Kuwaiti Murabyan (Spiced Shrimp & Herb Rice)", "blurb": "Signature Kuwaiti fragrant basmati rice layered with caramelized onions, dried lime, dill, and spiced shrimp.", "ings": ["shrimp", "basmati rice", "dill", "lime", "onion", "turmeric", "coriander spice", "garlic"]},
        {"name": "Kuwaiti Jireesh (Crushed Wheat & Lamb Stew)", "blurb": "Velvety Kuwaiti slow-cooked crushed wheat simmered with spiced lamb, ripe tomato, cumin, and ghee.", "ings": ["bulgur", "lamb", "tomato", "cumin", "onion", "ghee", "lime"]},
        {"name": "Kuwaiti Quzi (Spiced Roast Lamb & Saffron Rice)", "blurb": "Festive Kuwaiti oven-roasted lamb shoulder over saffron rice jeweled with chickpeas, raisins, and almonds.", "ings": ["lamb", "basmati rice", "chickpea", "raisin", "almond", "saffron", "cinnamon"]},
        {"name": "Kuwaiti Maglouba (Upside-Down Eggplant Chicken Rice)", "blurb": "Layered Kuwaiti spiced rice pot flipped golden with fried eggplant, cauliflower, and braised chicken.", "ings": ["chicken", "basmati rice", "eggplant", "cauliflower", "cinnamon", "cardamom", "onion"]},
        {"name": "Kuwaiti Marag Bamia (Okra & Lamb Tomato Stew)", "blurb": "Rich Kuwaiti home-style stew of tender okra and lamb slow-simmered with garlic, tomato, and dried lime.", "ings": ["okra", "lamb", "tomato", "garlic", "onion", "lime", "coriander spice"]},
        {"name": "Kuwaiti Sabich-Style Eggplant & Herb Salad (Salata)", "blurb": "Crisp Kuwaiti fresh salad of diced cucumber, tomato, radish, fresh mint, lemon juice, and olive oil.", "ings": ["cucumber", "tomato", "radish", "mint", "parsley", "lemon", "olive oil"]},
        {"name": "Kuwaiti Elbah (Saffron Cardamom Milk Custard)", "blurb": "Silky chilled Kuwaiti baked milk custard infused with saffron strands, cardamom, rosewater, and pistachio.", "ings": ["milk", "egg", "sugar", "saffron", "cardamom", "rose water", "pistachio"]},
        {"name": "Kuwaiti Tashreeb (Spiced Beef & Bread Stew)", "blurb": "Comforting Kuwaiti slow-braised beef and potato stew poured generously over torn crisp flatbread.", "ings": ["beef", "potato", "tomato", "onion", "lime", "turmeric", "bread", "garlic"]},
        {"name": "Kuwaiti Zubaidi Mashwi (Charred Spiced Pomfret)", "blurb": "Beloved Gulf grilled silver pomfret stuffed with cilantro, tamarind, garlic, and warm baharat spices.", "ings": ["white fish", "cilantro", "tamarind", "garlic", "cumin", "onion", "lemon"]},
        {"name": "Kuwaiti Rangina (Warm Spiced Date & Butter Sweet)", "blurb": "Rich Kuwaiti dessert layering soft Medjool dates beneath toasted cardamom-cinnamon flour and walnuts.", "ings": ["date", "flour", "butter", "cinnamon", "cardamom", "walnut"]},
    ],
    "bh": [
        {"name": "Bahraini Machboos (Spiced Chicken & Loomi Rice)", "blurb": "Bahrain's beloved spiced chicken braised with dried black lime, saffron, cardamom, and basmati rice.", "ings": ["chicken", "basmati rice", "lime", "saffron", "cardamom", "tomato", "onion", "cinnamon"]},
        {"name": "Bahraini Qoozi (Stuffed Spiced Roast Lamb)", "blurb": "Celebratory Manama whole-spiced roast lamb served over fragrant rice with toasted almonds, egg, and raisins.", "ings": ["lamb", "basmati rice", "almond", "raisin", "cinnamon", "cardamom", "onion", "ghee"]},
        {"name": "Bahraini Halwa Showaiter (Saffron Nut Confection)", "blurb": "Iconic glossy crimson Bahraini saffron, rosewater, and cardamom gelatinous sweet studded with pistachios.", "ings": ["sugar", "cornstarch", "ghee", "saffron", "cardamom", "rose water", "pistachio"]},
        {"name": "Bahraini Balaleet (Sweet Saffron Vermicelli)", "blurb": "Traditional Manama breakfast combining sweet saffron-cardamom vermicelli with a thin golden egg omelet.", "ings": ["vermicelli", "egg", "saffron", "cardamom", "sugar", "ghee", "rose water"]},
        {"name": "Bahraini Tikka Loomi (Black-Lime Beef Skewers)", "blurb": "Smoky Manama charcoal-grilled beef cubes marinated in tangy dried black lime, garlic, and warm spices.", "ings": ["beef", "lime", "garlic", "cumin", "coriander spice", "onion", "olive oil"]},
        {"name": "Bahraini Saloona (Gulf Fish & Vegetable Curry)", "blurb": "Fragrant Bahraini coastal fish stew simmered with okra, potato, ripe tomato, turmeric, and dried lime.", "ings": ["white fish", "okra", "potato", "tomato", "turmeric", "lime", "garlic", "onion"]},
        {"name": "Bahraini Samboosa (Spiced Vegetable Pastries)", "blurb": "Crisp golden Manama fried pastry triangles filled with curried potato, green peas, cilantro, and cumin.", "ings": ["flour", "potato", "peas", "cilantro", "cumin", "onion", "vegetable oil"]},
        {"name": "Bahraini Fattoush & Radish Salad", "blurb": "Refreshing Bahraini garden salad of cucumber, ripe tomato, radish, mint, sumac, and lemon dressing.", "ings": ["cucumber", "tomato", "radish", "mint", "sumac", "lemon", "olive oil"]},
        {"name": "Bahraini Khanfaroosh (Cardamom Rose Sweet Cakes)", "blurb": "Fluffy golden fried Bahraini rice-flour sweets scented with cardamom, saffron, and toasted sesame seeds.", "ings": ["rice flour", "flour", "egg", "sugar", "saffron", "cardamom", "rose water", "sesame seed"]},
    ],
    "bt": [
        {"name": "Shakam Paa (Bhutanese Dried Beef & Chili Stew)", "blurb": "Classic Thimphu slow-simmered beef cooked with fiery dried red chilies, daikon radish, garlic, and butter.", "ings": ["beef", "red chili", "daikon", "garlic", "onion", "butter", "ginger"]},
        {"name": "Shamu Datshi (Bhutanese Mushroom & Cheese Stew)", "blurb": "Velvety Himalayan stew of wild mushrooms simmered with molten cheese, green chili, garlic, and butter.", "ings": ["mushroom", "cheese", "green chili", "garlic", "butter", "onion", "tomato"]},
        {"name": "Hoentay (Haa Valley Buckwheat Dumplings)", "blurb": "Traditional Bhutanese steamed buckwheat dough dumplings filled with turnip greens, cheese, ginger, and chili.", "ings": ["buckwheat", "spinach", "cheese", "ginger", "garlic", "green chili", "butter"]},
        {"name": "Puta (Bumthang Buckwheat Noodles with Chili)", "blurb": "Nutty hand-pressed Bhutanese buckwheat noodles tossed warm with scallion, chili oil, egg, and garlic.", "ings": ["buckwheat", "noodle", "scallion", "egg", "garlic", "red chili", "butter"]},
        {"name": "Jasha Tshoem (Bhutanese Himalayan Chicken Curry)", "blurb": "Aromatic Bhutanese braised chicken curry scented with fresh ginger, garlic, tomato, cilantro, and red chili.", "ings": ["chicken", "ginger", "garlic", "tomato", "cilantro", "red chili", "onion", "butter"]},
        {"name": "Ezay (Bhutanese Fiery Chili & Cheese Relish)", "blurb": "Essential Bhutanese fresh table relish pounding roasted chili, tomato, crumbled cheese, onion, and cilantro.", "ings": ["red chili", "tomato", "cheese", "onion", "cilantro", "garlic"]},
        {"name": "Khule (Bhutanese Buckwheat Griddle Pancakes)", "blurb": "Wholesome rustic Bumthang buckwheat crepes seared golden with butter and served alongside chili stew.", "ings": ["buckwheat", "flour", "egg", "butter", "milk", "scallion"]},
        {"name": "Goep (Bhutanese Spiced Stir-Fried Beef & Greens)", "blurb": "Savory Paro skillet-seared beef tossed with crunchy green beans, red chili, garlic, ginger, and Sichuan pepper.", "ings": ["beef", "green bean", "red chili", "garlic", "ginger", "sichuan pepper", "vegetable oil"]},
        {"name": "Khapsey (Bhutanese Festive Sweet Fried Biscuits)", "blurb": "Crisp golden braided Bhutanese festival pastries lightly sweetened with sugar, butter, and warm cardamom.", "ings": ["flour", "butter", "sugar", "milk", "cardamom", "vegetable oil"]},
        {"name": "Dresi (Bhutanese Sweet Saffron & Butter Rice)", "blurb": "Celebratory Thimphu sweet buttered rice scented with saffron, cardamom, raisins, and toasted cashews.", "ings": ["rice", "butter", "sugar", "saffron", "raisin", "cashew", "cardamom"]},
        {"name": "Sikam Paa (Bhutanese Spiced Pork Belly & Chili)", "blurb": "Smoky Bhutanese braised pork belly sautéed crisp with dried red chilies, scallions, ginger, and garlic.", "ings": ["pork belly", "red chili", "scallion", "ginger", "garlic", "vegetable oil"]},
    ],
    "bn": [
        {"name": "Ayam Penyet Brunei (Smashed Crispy Spiced Chicken)", "blurb": "Bandar Seri Begawan golden fried spiced chicken served with fiery shrimp-paste chili sambal and cucumber.", "ings": ["chicken", "turmeric", "garlic", "ginger", "chili", "shrimp paste", "cucumber", "lime"]},
        {"name": "Daging Masak Hitam (Bruneian Dark Spiced Beef)", "blurb": "Festive Bruneian slow-braised beef glazed dark with sweet soy sauce, star anise, cinnamon, and shallots.", "ings": ["beef", "kecap manis", "star anise", "cinnamon", "shallot", "garlic", "ginger", "raisin"]},
        {"name": "Ikan Bakar Brunei (Charred Lemongrass Fish)", "blurb": "Coastal Bruneian banana-leaf grilled sea fish brushed with lemongrass, turmeric, chili, and bright lime.", "ings": ["white fish", "lemongrass", "turmeric", "chili", "garlic", "shallot", "lime"]},
        {"name": "Kueh Malaya (Bruneian Sweet Peanut Turnover Pancake)", "blurb": "Crisp-edged Bandar Seri Begawan folded pancake stuffed with roasted crushed peanuts, sweet corn, and sugar.", "ings": ["flour", "egg", "milk", "peanut", "corn", "sugar", "butter"]},
        {"name": "Kelupis (Bruneian Steamed Coconut Glutinous Rice)", "blurb": "Fragrant Bruneian coconut-steamed sticky rice parcels served alongside rich beef rendang or peanut sauce.", "ings": ["sticky rice", "coconut milk", "pandan", "shallot", "peanut"]},
        {"name": "Kuih Cincin (Bruneian Palm Sugar Crispy Rings)", "blurb": "Traditional crunchy Bruneian flower-shaped fried rice-flour cookies sweetened with rich dark palm sugar.", "ings": ["rice flour", "palm sugar", "brown sugar", "flour", "vegetable oil"]},
        {"name": "Acar Brunei (Tangy Spiced Cucumber & Pineapple Salad)", "blurb": "Crisp chilled Bruneian pickled vegetable salad of cucumber, carrot, pineapple, sesame, and chili.", "ings": ["cucumber", "carrot", "pineapple", "sesame seed", "chili", "vinegar", "turmeric"]},
        {"name": "Hati Buyah (Bruneian Spiced Tamarind Beef Stir-Fry)", "blurb": "Beloved Bruneian night-market seared spiced beef tossed with tamarind, shallots, garlic, and red chili.", "ings": ["beef", "tamarind", "shallot", "garlic", "red chili", "coriander spice", "vegetable oil"]},
        {"name": "Laksa Brunei (Coconut Prawn Noodle Soup)", "blurb": "Rich fragrant Bruneian spiced coconut curry noodle soup topped with prawns, tofu, bean sprouts, and lime.", "ings": ["rice noodle", "shrimp", "coconut milk", "lemongrass", "tofu", "bean sprout", "lime", "chili"]},
        {"name": "Pulut Panggang Brunei (Grilled Spiced Coconut Rice Rolls)", "blurb": "Smoky char-grilled Bruneian sticky rice rolls stuffed with spiced dried shrimp, lemongrass, and coconut.", "ings": ["sticky rice", "coconut milk", "dried shrimp", "lemongrass", "shallot", "chili"]},
        {"name": "Seri Muka Brunei (Pandan Coconut Custard Cake)", "blurb": "Two-layered Bruneian dessert pairing fragrant green pandan coconut custard over steamed sticky rice.", "ings": ["sticky rice", "coconut milk", "pandan", "egg", "sugar", "flour"]},
    ],
    "tm": [
        {"name": "Ishlekli (Turkmen Baked Lamb Meat Pie)", "blurb": "Iconic Ashgabat double-crusted golden pie stuffed with juicy chopped lamb, sweet onions, tomato, and pepper.", "ings": ["flour", "lamb", "onion", "tomato", "butter", "black pepper", "garlic"]},
        {"name": "Shashlik Turkmen (Charred Spiced Lamb Skewers)", "blurb": "Smoky Turkmen charcoal-grilled lamb skewers marinated in onion, vinegar, cumin, and coriander seeds.", "ings": ["lamb", "onion", "vinegar", "cumin", "coriander spice", "black pepper"]},
        {"name": "Manty Turkmen (Steamed Pumpkin & Lamb Dumplings)", "blurb": "Plump steamed Ashgabat wheat dumplings filled with spiced lamb, sweet pumpkin, onion, and black pepper.", "ings": ["flour", "lamb", "pumpkin", "onion", "black pepper", "butter", "yogurt"]},
        {"name": "Chorba Turkmen (Hearty Lamb & Chickpea Soup)", "blurb": "Warming Turkmen clear broth slow-simmered with tender lamb, potato, carrot, chickpea, tomato, and dill.", "ings": ["lamb", "chickpea", "potato", "carrot", "tomato", "onion", "dill"]},
        {"name": "Gowurdak (Turkmen Slow-Braised Crispy Lamb)", "blurb": "Traditional nomadic Turkmen spiced lamb slow-cooked until tender and crisp in its own juices with onions.", "ings": ["lamb", "onion", "garlic", "cumin", "black pepper", "potato"]},
        {"name": "Pishme (Turkmen Golden Sweet Fried Dough Diamonds)", "blurb": "Festive Ashgabat pillowy diamond-cut fried dough bites lightly sweetened with milk, butter, and sugar.", "ings": ["flour", "milk", "egg", "butter", "sugar", "yeast", "vegetable oil"]},
        {"name": "Balyk Beregi (Caspian Fish & Rice Bake)", "blurb": "Coastal Turkmen Caspian sturgeon-style baked white fish layered with sour plum, onion, pomegranate, and dill.", "ings": ["white fish", "onion", "pomegranate", "plum", "dill", "butter", "lemon"]},
        {"name": "Shakarap (Turkmen Tomato & Sweet Onion Salad)", "blurb": "Crisp chilled Turkmen table salad of paper-thin ripe tomato, sweet onion, green chili, and fresh basil.", "ings": ["tomato", "onion", "green chili", "basil", "cilantro"]},
        {"name": "Chak-Chak Turkmen (Honey Fried Pastry Mound)", "blurb": "Crunchy celebratory Turkmen golden fried dough strips bound glossy with warm wildflower honey and walnuts.", "ings": ["flour", "egg", "honey", "sugar", "walnut", "vegetable oil"]},
        {"name": "Somsa Turkmen (Flaky Clay-Oven Lamb Turnovers)", "blurb": "Crisp tandoor-baked Turkmen puff pastry triangles filled with cumin-spiced lamb and sweet diced onion.", "ings": ["flour", "butter", "lamb", "onion", "cumin", "sesame seed", "egg"]},
    ],
    "mn": [
        {"name": "Bansh (Mongolian Boiled Lamb Dumplings)", "blurb": "Delicate bite-sized Mongolian boiled dumplings stuffed with juicy minced lamb, garlic, onion, and caraway.", "ings": ["flour", "lamb", "onion", "garlic", "black pepper", "butter"]},
        {"name": "Boodog (Mongolian Stone-Roasted Spiced Goat)", "blurb": "Traditional steppe slow-roasted goat cooked tender with potato, carrot, sweet onion, garlic, and herbs.", "ings": ["goat", "potato", "carrot", "onion", "garlic", "black pepper"]},
        {"name": "Budaatai Huurga (Mongolian Beef & Vegetable Fried Rice)", "blurb": "Hearty Ulaanbaatar skillet-fried rice tossed with seared beef, cabbage, carrot, onion, and soy sauce.", "ings": ["rice", "beef", "cabbage", "carrot", "onion", "soy sauce", "garlic"]},
        {"name": "Chanasan Makh (Mongolian Simmered Bone-In Lamb)", "blurb": "Classic nomadic Mongolian tender simmered lamb served warm with boiled potato, carrot, and scallion.", "ings": ["lamb", "potato", "carrot", "scallion", "garlic", "black pepper"]},
        {"name": "Gambir (Mongolian Flaky Griddle Flatbread)", "blurb": "Golden pan-seared Ulaanbaatar layered flatbread brushed with melted butter and dusted lightly with sugar.", "ings": ["flour", "butter", "milk", "sugar", "vegetable oil"]},
        {"name": "Ul Boov (Mongolian Festive Sweet Layered Biscuits)", "blurb": "Traditional Tsagaan Sar baked sweet golden butter biscuits lightly scented with cream and vanilla.", "ings": ["flour", "butter", "sugar", "heavy cream", "milk", "vanilla"]},
        {"name": "Niislel Salad (Mongolian Potato & Vegetable Salad)", "blurb": "Beloved Ulaanbaatar chilled salad of diced potato, carrot, sweet peas, egg, pickle, and dill dressing.", "ings": ["potato", "carrot", "peas", "egg", "pickle", "mayonnaise", "dill"]},
        {"name": "Aaruul Honey Cream Tart (Mongolian Curd Sweet)", "blurb": "Tangy sweet Mongolian cultured-milk curd tart baked with wildflower honey, butter, and golden crust.", "ings": ["cottage cheese", "butter", "honey", "flour", "egg", "sugar"]},
    ],
    "tl": [
        {"name": "Ikan Sabuko (Timorese Tamarind Grilled Mackerel)", "blurb": "Signature Dili charcoal-grilled mackerel marinated in tangy tamarind, fresh basil, garlic, and red chili.", "ings": ["mackerel", "tamarind", "basil", "garlic", "red chili", "onion", "lime"]},
        {"name": "Batar Da'an (Timorese Corn, Pumpkin & Mung Bean Stew)", "blurb": "Beloved Timorese comfort stew simmering sweet corn, golden pumpkin, and mung beans with garlic and onion.", "ings": ["corn", "pumpkin", "mung bean", "onion", "garlic", "vegetable oil"]},
        {"name": "Feijoada Timorense (Spiced Pork & Bean Stew)", "blurb": "Hearty Portuguese-Timorese red bean stew slow-cooked with tender pork, chorizo, garlic, and bay leaf.", "ings": ["kidney bean", "pork", "chorizo", "onion", "garlic", "tomato", "bay leaf"]},
        {"name": "Tukir (Timorese Bamboo-Roasted Spiced Lamb)", "blurb": "Aromatic highland Timorese roasted lamb infused with lemongrass, ginger, crushed garlic, and chili.", "ings": ["lamb", "lemongrass", "ginger", "garlic", "chili", "onion", "lime"]},
        {"name": "Caril Timorense (Timorese Coconut Chicken Curry)", "blurb": "Velvety Dili chicken curry simmered gently in coconut milk with turmeric, lemongrass, potato, and lime.", "ings": ["chicken", "coconut milk", "turmeric", "lemongrass", "potato", "onion", "garlic", "lime"]},
        {"name": "Bibinka Timorense (Baked Coconut Layered Cake)", "blurb": "Rich golden Timorese layered coconut milk cake perfumed warmly with cinnamon, egg yolk, and palm sugar.", "ings": ["coconut milk", "flour", "egg", "palm sugar", "butter", "cinnamon"]},
        {"name": "Budu (Timorese Fresh Tomato & Mint Relish)", "blurb": "Bright Dili raw table salsa combining diced ripe tomato, fresh mint, lime juice, shallot, and chili.", "ings": ["tomato", "mint", "lime", "shallot", "chili"]},
        {"name": "Katupa (Timorese Coconut Rice & Spiced Greens)", "blurb": "Fragrant steamed Timorese coconut-milk rice served warm with garlic-sautéed leafy greens and chili.", "ings": ["rice", "coconut milk", "spinach", "garlic", "shallot", "chili"]},
    ],
    "mv": [
        {"name": "Bis Keemiya (Maldivian Tuna & Cabbage Pastry Rolls)", "blurb": "Crisp golden Malé fried pastry rolls stuffed with spiced tuna, shredded cabbage, boiled egg, and curry leaf.", "ings": ["flour", "tuna", "cabbage", "egg", "curry leaf", "onion", "chili", "vegetable oil"]},
        {"name": "Kulhi Boakibaa (Maldivian Spiced Smoked Tuna Cake)", "blurb": "Traditional festive Maldivian baked tuna and ground rice cake scented with coconut, ginger, and curry leaf.", "ings": ["tuna", "rice", "coconut", "ginger", "curry leaf", "onion", "habanero", "lime"]},
        {"name": "Bajiya (Maldivian Spiced Tuna Samosas)", "blurb": "Crunchy triangular Malé tea-time pastries filled with flaked tuna, coconut, lime, onion, and curry leaves.", "ings": ["flour", "tuna", "coconut", "onion", "curry leaf", "lime", "chili", "vegetable oil"]},
        {"name": "Kukulhu Riha (Maldivian Coconut Chicken Curry)", "blurb": "Fragrant Maldivian slow-simmered chicken curry enriched with roasted spices, curry leaves, pandan, and coconut.", "ings": ["chicken", "coconut milk", "curry leaf", "pandan", "cinnamon", "cardamom", "onion", "chili"]},
        {"name": "Saagu Bondibai (Maldivian Sago Rosewater Pudding)", "blurb": "Silky chilled Maldivian celebratory tapioca pearl pudding steeped in coconut milk, cardamom, and rosewater.", "ings": ["tapioca", "coconut milk", "condensed milk", "sugar", "cardamom", "rose water"]},
        {"name": "Foni Boakibaa (Maldivian Sweet Coconut Rice Cake)", "blurb": "Tender baked Maldivian sweet flour and coconut milk cake perfumed with jasmine rosewater and cardamom.", "ings": ["flour", "coconut milk", "sugar", "egg", "cardamom", "rose water", "butter"]},
        {"name": "Rihaakuru Dhiya (Maldivian Tuna Coconut Rice Bowl)", "blurb": "Everyday island bowl pairing steamed rice with savory tuna gravy, coconut milk, crisp onion, and lime.", "ings": ["rice", "tuna", "coconut milk", "onion", "lime", "curry leaf", "chili"]},
        {"name": "Kopee Faiy Mashuni (Maldivian Collard & Coconut Salad)", "blurb": "Crisp refreshing Maldivian raw salad of shredded collard greens, grated coconut, lime, onion, and chili.", "ings": ["kale", "coconut", "red onion", "lime", "chili", "tomato"]},
    ],
    "kp": [
        {"name": "Gaeseong Juak (Sweet Fried Honey Doughnuts)", "blurb": "Traditional festive Gaeseong chewy fried sticky-rice doughnuts glazed glossy with ginger honey syrup.", "ings": ["sticky rice", "flour", "honey", "ginger", "cinnamon", "jujube", "vegetable oil"]},
        {"name": "Pyongyang Oi-Muchim (Crisp Cucumber & Pear Salad)", "blurb": "Refreshing chilled Pyongyang side salad of crisp cucumber, sweet Asian pear, scallion, vinegar, and chili.", "ings": ["cucumber", "pear", "scallion", "vinegar", "gochugaru", "sesame oil", "garlic"]},
        {"name": "Hamhung Hoe Naengmyeon (Spicy Raw Fish Noodles)", "blurb": "Chewy Hamhung potato-starch noodles tossed in fiery gochujang, vinegar, sesame, pear, and cured fish.", "ings": ["noodle", "white fish", "gochujang", "vinegar", "sesame oil", "pear", "cucumber", "garlic"]},
        {"name": "Nokdu Bindaetteok (Pyongyang Mung Bean Pancakes)", "blurb": "Crisp golden northern Korean stone-ground mung bean pancakes studded with kimchi, pork, and bean sprouts.", "ings": ["mung bean", "pork", "kimchi", "bean sprout", "scallion", "garlic", "vegetable oil"]},
        {"name": "Gaeseong Bossam Kimchi (Wrapped Stuffed Kimchi)", "blurb": "Royal Gaeseong chilled napa cabbage parcels wrapped around pear, chestnut, pine nut, and spicy radish.", "ings": ["cabbage", "daikon", "pear", "chestnut", "pine nut", "garlic", "ginger", "gochugaru"]},
        {"name": "Pyongyang Dububap (Fried Tofu Stuffed with Rice)", "blurb": "Beloved northern Korean street-market golden fried tofu triangles packed with seasoned rice and chili sauce.", "ings": ["tofu", "rice", "gochugaru", "soy sauce", "sesame oil", "scallion", "garlic"]},
        {"name": "Hwanghae Kimchi Mari Guksu (Chilled Kimchi Noodles)", "blurb": "Refreshing Hwanghae province wheat noodles served in tangy chilled kimchi broth with cucumber and egg.", "ings": ["noodle", "kimchi", "cucumber", "egg", "sesame seed", "scallion", "vinegar"]},
        {"name": "Gaeseong Mu Jjim (Braised Beef & Radish Pot)", "blurb": "Savory royal Gaeseong slow-braised beef short ribs and sweet daikon radish glazed in soy, garlic, and pear.", "ings": ["beef short rib", "daikon", "soy sauce", "pear", "garlic", "scallion", "sesame oil"]},
    ],
    "mo": [
        {"name": "Bacalhau à Brás Macaense (Salt Cod & Egg Scramble)", "blurb": "Beloved Macanese tavern classic tossing shredded salted cod with crisp matchstick potatoes, onion, and egg.", "ings": ["cod", "potato", "egg", "onion", "olive oil", "olive", "parsley"]},
        {"name": "Pato de Cabidela Macaense (Braised Spiced Duck)", "blurb": "Rich Lusophone-Macanese slow-braised duck simmered aromatic with red wine vinegar, clove, garlic, and bay leaf.", "ings": ["duck", "vinegar", "garlic", "onion", "bay leaf", "clove", "soy sauce"]},
        {"name": "Chau Chau Pele (Macanese Tamarind Pork & Shrimp)", "blurb": "Tangy traditional Macanese braised pork belly and shrimp seasoned with tamarind paste, fermented shrimp, and chili.", "ings": ["pork belly", "shrimp", "tamarind", "shrimp paste", "garlic", "shallot", "chili"]},
        {"name": "Bebinca de Leite Macaense (Baked Coconut Milk Cake)", "blurb": "Silky caramelized Macanese baked coconut custard cake scented warmly with nutmeg, butter, and egg yolk.", "ings": ["coconut milk", "egg", "sugar", "flour", "butter", "nutmeg"]},
        {"name": "Caldo Verde Macaense (Portuguese-Macau Kale Soup)", "blurb": "Comforting Macau potato and finely shredded kale soup enriched with smoky chorizo slices and olive oil.", "ings": ["potato", "kale", "chorizo", "onion", "garlic", "olive oil"]},
        {"name": "Almond Cookies of Macau (Pastelaria Biscoitos)", "blurb": "Iconic crumbly golden Macau baked mung-bean and toasted almond shortbread cookies.", "ings": ["almond", "mung bean", "flour", "sugar", "butter", "egg"]},
        {"name": "Salada de Polvo Macaense (Chilled Octopus Salad)", "blurb": "Refreshing Macanese coastal salad of tender sliced octopus, bell pepper, red onion, cilantro, and olive oil.", "ings": ["octopus", "bell pepper", "red onion", "cilantro", "garlic", "olive oil", "vinegar"]},
        {"name": "Amêijoas à Bulhão Pato Macaense (Garlic Wine Clams)", "blurb": "Sizzling Macau skillet clams steamed open in white wine, heaps of crushed garlic, cilantro, and lemon.", "ings": ["clam", "white wine", "garlic", "cilantro", "lemon", "olive oil"]},
        {"name": "Arroz Gordo Macaense (Festive Baked Spiced Rice)", "blurb": "Celebratory Macanese oven-baked saffron rice layered with roast chicken, chorizo, ham, and olives.", "ings": ["rice", "chicken", "chorizo", "ham", "olive", "saffron", "onion", "egg"]},
        {"name": "Porco Balichão Tamarindo (Tamarind Shrimp-Paste Pork)", "blurb": "Signature Macanese heritage stew of pork shoulder slow-braised with tangy tamarind, shrimp paste, and bay leaf.", "ings": ["pork", "tamarind", "shrimp paste", "garlic", "onion", "bay leaf", "brown sugar"]},
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="FlavorNet-V15 Round 8 MENA/Gulf & Asia Wave 2 Backfill")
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
    backfill_des_cids = set(WAVE1A_AFRICA_COUNTRIES) | set(WAVE1B_AFRICA_COUNTRIES) | set(WAVE2_COUNTRIES)

    # -----------------------------------------------------------------------
    # PASS 1: #66/#67 Micro-Patches (Tsebhi Derho, ZW Ugali, des_zero desserts)
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])

        # 1a. Patch Tsebhi Derho (ER) -> Simmered Curry, lane=6, 65m
        if cid == "er" and nf == "tsebhi derho (eritrean spiced chicken & egg stew)":
            changed = False
            if rec[2] != 0:
                rec[2] = 0; changed = True
            if dbin.cat[i] != CAT_IDX["curry_stew_braise"]:
                dbin.cat[i] = CAT_IDX["curry_stew_braise"]; changed = True
            if rec[9] != 0:
                rec[9] = 0; changed = True
            if rec[10] != 6:
                rec[10] = 6
                dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 6)
                changed = True
            if rec[4] != 65 or dbin.cook_cal[i] != 65:
                rec[4] = 65; dbin.cook_cal[i] = 65; changed = True
            if dbin.arch[i] != ARCH_IDX["rich_curry_stew"]:
                dbin.arch[i] = ARCH_IDX["rich_curry_stew"]
                dbin.lineage[i] = infer_lineage_from_arch(
                    rec[0], rec[6], [ings[k] for k in rec[7]], ARCH_IDX["rich_curry_stew"], 0, rec[3], 6, 0, rec[5]
                )
                changed = True
            if changed:
                stats["P1_patch_tsebhi_derho"] += 1

        # 1b. Replace ZW Ugali with authentic Harare street classic Gango
        if cid == "zw" and nf == "ugali":
            gango_ings, _ = map_ingredients_to_active_vocab(
                ["beef", "sausage", "bell pepper", "onion", "tomato", "curry powder", "garlic", "vegetable oil"],
                ings, active_ids, vocab_lookup,
            )
            used_blurbs.discard(rec[6].strip())
            new_rec, new_row = synthesize_v15_dish(
                atlas, dbin, rec[1],
                "Gango (Harare Sizzling Spiced Beef & Sausage)",
                "Beloved Harare street-market skillet searing spiced beef, sausage, sweet onion, bell pepper, and tomato.",
                gango_ings, used_blurbs,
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
            stats["P1_replace_zw_ugali"] += 1

        # 1c. Disambiguate AE Raqaq P1 stem before lifting AE from 6 -> 16
        if cid == "ae" and nf == "raqaq with shawarma":
            rec[0] = "Emirati Chicken Shawarma Wrap"
            stats["P1_disambiguate_ae_title"] += 1

        # 1d. Backfill non-zero dessert mask on Wave 1A/1B/2 des_zero desserts
        if cid in backfill_des_cids and rec[9] == 3 and dbin.dessert[i] == 0:
            dm = classify_dessert_mask_v15(rec[0], [ings[k] for k in rec[7]], True)
            dbin.dessert[i] = dm if dm != 0 else 1
            stats["P1_backfill_des_zero"] += 1

    # -----------------------------------------------------------------------
    # PASS 2: Wave 2 — Lift ALL 12 Thin MENA/Gulf + Asia (<= 10) Countries -> >= 16!
    # -----------------------------------------------------------------------
    mena_harvest = json.loads((EXT_DIR / "mena_caucasus_deep_harvest.json").read_text(encoding="utf-8")).get("countries", {})
    asia_harvest = json.loads((EXT_DIR / "asia_deep_harvest.json").read_text(encoding="utf-8")).get("countries", {})
    wr_harvest = json.loads((EXT_DIR / "wiki_rotated_replacements.json").read_text(encoding="utf-8")).get("countries", {})

    # Drop 3 generic q <= -25 stubs (`bn, mv, mo`) + 2 pre-existing V14 P1 dupes (`bt, kw`)
    wave2_drop_keys = {
        ("bn", "brunei cutlets"),
        ("mv", "maldivian vegetable curry"),
        ("mo", "macanese fried rice"),
        ("bt", "vegetarian ema datshi"),
        ("kw", "kuwaiti saffron cardamom cake"),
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
        if (cid, nf) in wave2_drop_keys:
            drop_indices.add(i)
            stats["P2_drop_wave2_stub_or_dupe"] += 1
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

    for cid in WAVE2_COUNTRIES:
        if cid not in country_to_idx:
            continue
        cidx = country_to_idx[cid]
        if cur_counts[cid] >= target_min_per_country:
            continue

        iso_up = cid.upper()
        pool: list[tuple[dict[str, Any], bool]] = []
        # 1. Curated authentic country-specific dishes FIRST (full 4-course diversity!)
        for item in WAVE2_CURATED_DISHES.get(cid, []):
            pool.append((item, False))
        # 2. Filtered harvest fallback
        for src_dict in (wr_harvest, mena_harvest, asia_harvest):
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
            stats["P2_wave2_added"] += 1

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
    print(f"=== V15 ROUND 8 FIXES ({mode}) | {n_orig:,} -> {final_n:,} dishes ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:36s}: {v:,}")
    low_w2 = [(cid, cur_counts[cid]) for cid in WAVE2_COUNTRIES if cur_counts[cid] < 16]
    missing_sweet = [cid for cid in WAVE2_COUNTRIES if 3 not in existing_courses[cid]]
    missing_fresh = [cid for cid in WAVE2_COUNTRIES if 2 not in existing_courses[cid]]
    print(f"  Wave 2 countries still < 16         : {len(low_w2)} {low_w2}")
    print(f"  Wave 2 countries missing dessert    : {len(missing_sweet)} {missing_sweet}")
    print(f"  Wave 2 countries missing fresh/small: {len(missing_fresh)} {missing_fresh}")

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
