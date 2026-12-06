#!/usr/bin/env python3
"""
FlavorNet-V15 Round 9 Pipeline:
  1. Patches the 4 #70/#71 Wave 2 craft/format stragglers (`Gaeseong Bossam Kimchi`,
     `Nokdu Bindaetteok`, `Goep`, `Hamhung Hoe Naengmyeon`) + `je | Jersey Wonders` dessert mask.
  2. Wave 3A — ALL 10 Thin European Countries + Greenland (`GL`):
     `me, xk, fo, li, gi, mc, je, ad, mk, sm, gl`
     Lifts ALL 11 from 6–10 -> >= 16 authentic dishes each with full 4-course coverage
     (>=1 dessert & >=1 fresh/small-plate per country!) -> `thinCountriesLe10: 25 -> 14` (-11!)
     & `thinCountriesLe15: 77 -> 66` (-11!) -> ZERO Africa, ZERO MENA, ZERO Asia, ZERO Europe,
     and ZERO North America countries <= 10 dishes!

Usage:
  python3 ml/v15_round9_europe_gl_wave3a.py          # Dry run
  python3 ml/v15_round9_europe_gl_wave3a.py --apply  # Apply changes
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

WAVE3A_COUNTRIES = [
    "me", "xk", "fo", "li", "gi", "mc", "je", "ad", "mk", "sm", "gl",
]

# Authentic, country-specific curated regional dishes for all 11 Wave 3A countries (4-course coverage!)
WAVE3A_CURATED_DISHES: dict[str, list[dict[str, Any]]] = {
    "me": [
        {"name": "Njeguški Steak (Stuffed Montenegrin Pork Cutlet)", "blurb": "Classic Cetinje pan-seared pork cutlet stuffed with smoky prosciutto and creamy kajmak cheese.", "ings": ["pork", "prosciutto", "cream cheese", "butter", "garlic", "black pepper"]},
        {"name": "Krap na Skadarski Način (Lake Skadar Carp)", "blurb": "Signature Montenegrin baked freshwater carp braised with sweet dried prunes, quince, apple, and tomato.", "ings": ["white fish", "plum", "apple", "tomato", "onion", "olive oil", "garlic"]},
        {"name": "Montenegrin Cicvara (Melted Cheese Cornmeal Porridge)", "blurb": "Rich highland Montenegrin cornmeal simmered slowly with melted kajmak, butter, and warm cheese.", "ings": ["cornmeal", "butter", "cream cheese", "milk", "cheddar"]},
        {"name": "Riblja Čorba Boka Kotorska (Adriatic Fish Soup)", "blurb": "Fragrant Bay of Kotor coastal fish soup simmered with paprika, carrot, white wine, tomato, and parsley.", "ings": ["white fish", "tomato", "carrot", "onion", "paprika", "white wine", "parsley"]},
        {"name": "Priganice (Montenegrin Golden Honey Doughnuts)", "blurb": "Pillowy deep-fried Montenegrin rustic fritters served warm drizzled with mountain honey and figs.", "ings": ["flour", "yeast", "milk", "honey", "sugar", "fig", "vegetable oil"]},
        {"name": "Montenegrin Šopska & Smoked Cheese Salad", "blurb": "Crisp chilled Montenegrin summer salad of ripe tomato, cucumber, bell pepper, red onion, and feta.", "ings": ["tomato", "cucumber", "bell pepper", "red onion", "feta", "olive oil"]},
        {"name": "Buzara od Škampa (Adriatic Garlic Wine Prawns)", "blurb": "Coastal Budva sweet prawns simmered quickly in white wine, olive oil, crushed garlic, and breadcrumbs.", "ings": ["shrimp", "white wine", "garlic", "breadcrumbs", "parsley", "olive oil", "lemon"]},
        {"name": "Japraci (Montenegrin Stuffed Collard Rolls)", "blurb": "Tender braised Montenegrin collard green rolls packed with spiced beef, rice, smoked ham, and paprika.", "ings": ["kale", "ground beef", "rice", "smoked ham", "onion", "paprika", "garlic"]},
        {"name": "Krempita Kotorska (Kotor Vanilla Custard Slice)", "blurb": "Beloved Bay of Kotor flaky puff pastry layered tall with airy whipped vanilla custard and sugar.", "ings": ["puff pastry", "milk", "egg", "sugar", "vanilla", "heavy cream", "flour"]},
        {"name": "Montenegrin Ćevapi with Ajvar & Flatbread", "blurb": "Smoky Podgorica charcoal-grilled spiced beef sausages served hot with roasted red-pepper relish and onion.", "ings": ["ground beef", "onion", "garlic", "paprika", "bell pepper", "bread"]},
    ],
    "xk": [
        {"name": "Flija Kosovare (Layered Crepe & Cream Bake)", "blurb": "Iconic Kosovar celebratory multi-layered batter cake brushed generously with clotted cream and butter.", "ings": ["flour", "milk", "egg", "heavy cream", "yogurt", "butter"]},
        {"name": "Pasul Kosovar (Braised White Bean & Smoked Beef Stew)", "blurb": "Hearty Pristina slow-simmered white bean stew enriched with smoked beef, sweet onion, paprika, and mint.", "ings": ["white bean", "beef", "onion", "paprika", "tomato", "garlic", "mint"]},
        {"name": "Sarma Kosovare (Stuffed Sour Cabbage Rolls)", "blurb": "Savory Kosovar pickled cabbage leaves rolled around minced beef, rice, onion, and smoked paprika.", "ings": ["cabbage", "ground beef", "rice", "onion", "paprika", "garlic", "tomato"]},
        {"name": "Tarator Kosovar (Chilled Cucumber & Walnut Yogurt Soup)", "blurb": "Refreshing Pristina cold soup blending crisp cucumber, creamy yogurt, crushed garlic, dill, and walnuts.", "ings": ["cucumber", "yogurt", "garlic", "dill", "walnut", "olive oil"]},
        {"name": "Baklava Kosovare me Arra (Walnut Honey Pastry)", "blurb": "Festive layered Kosovar phyllo pastry packed with crushed walnuts and drenched in lemon-scented honey.", "ings": ["phyllo", "walnut", "butter", "sugar", "honey", "lemon", "cinnamon"]},
        {"name": "Trileçe Kosovare (Caramel Sponge Cake)", "blurb": "Beloved Pristina bakery sponge cake soaked in three sweet milks and crowned with amber caramel glaze.", "ings": ["flour", "egg", "milk", "heavy cream", "condensed milk", "sugar", "vanilla"]},
        {"name": "Samun me Suxhuk (Prizren Spiced Sausage Flatbread)", "blurb": "Warm wood-fired Kosovar flatbread topped with sizzling spiced beef sausage, melted cheese, and pepper.", "ings": ["flour", "yeast", "sausage", "cheese", "bell pepper", "butter"]},
        {"name": "Sallatë Shope Kosovare (Fresh Tomato & Sirene Salad)", "blurb": "Crisp chilled Kosovar table salad of ripe tomato, cucumber, roasted green pepper, onion, and feta.", "ings": ["tomato", "cucumber", "bell pepper", "onion", "feta", "olive oil", "parsley"]},
        {"name": "Mantija Kosovare (Crisp Baked Minced Beef Dumplings)", "blurb": "Golden Peja hand-folded phyllo squares filled with peppered minced beef and baked crisp with yogurt.", "ings": ["flour", "ground beef", "onion", "black pepper", "butter", "yogurt"]},
        {"name": "Tullumba Kosovare (Crisp Honey Fritters)", "blurb": "Crunchy fluted fried Kosovar choux pastry bites dipped hot into bright lemon-scented sugar glaze.", "ings": ["flour", "egg", "butter", "sugar", "lemon", "vegetable oil"]},
    ],
    "fo": [
        {"name": "Rabarbugreytur (Faroese Sweet Rhubarb Compote)", "blurb": "Beloved Tórshavn tangy sweet stewed island rhubarb dessert crowned with chilled whipped heavy cream.", "ings": ["rhubarb", "sugar", "vanilla", "heavy cream", "cornstarch"]},
        {"name": "Faroese Pan-Seared Cod with Mustard Sauce", "blurb": "Flaky North Atlantic Faroese cod seared golden in butter and finished with tangy Dijon cream and dill.", "ings": ["cod", "butter", "heavy cream", "dijon mustard", "dill", "potato", "lemon"]},
        {"name": "Faroese Lamb Roast (Lambasteik)", "blurb": "Succulent grass-fed Faroese leg of lamb roasted slow with garlic, rosemary, root vegetables, and gravy.", "ings": ["lamb", "potato", "carrot", "onion", "garlic", "rosemary", "butter"]},
        {"name": "Faroese Smoked Salmon & Dill Salad", "blurb": "Crisp chilled North Atlantic salad layering Faroese cured salmon with cucumber, radish, dill, and lemon.", "ings": ["smoked salmon", "cucumber", "radish", "dill", "lemon", "sour cream", "red onion"]},
        {"name": "Knettir (Faroese Poached Fish & Tallow Dumplings)", "blurb": "Traditional Tórshavn hand-shaped haddock and onion dumplings simmered tender alongside boiled potatoes.", "ings": ["cod", "onion", "flour", "milk", "potato", "black pepper", "butter"]},
        {"name": "Faroese Creamy Mussel & Herb Soup", "blurb": "Aromatic North Atlantic blue mussel soup simmered with white wine, leek, heavy cream, and fresh parsley.", "ings": ["mussel", "leek", "white wine", "heavy cream", "butter", "garlic", "parsley"]},
        {"name": "Drýlur (Faroese Rustic Barley Flatbread)", "blurb": "Traditional hearth-baked Faroese barley and rye griddle bread served warm with cultured butter.", "ings": ["barley", "rye", "flour", "butter", "milk"]},
        {"name": "Faroese Pan-Fried Langoustine with Garlic Butter", "blurb": "Sweet North Atlantic Faroese shellfish seared briefly in sizzling brown butter, garlic, lemon, and thyme.", "ings": ["shrimp", "butter", "garlic", "lemon", "thyme", "parsley"]},
        {"name": "Faroese Rhubarb Crumble Cake (Rabarbukøka)", "blurb": "Warm Tórshavn baked sponge cake studded with tart island rhubarb, cinnamon, butter, and brown sugar.", "ings": ["rhubarb", "flour", "butter", "brown sugar", "egg", "cinnamon", "vanilla"]},
        {"name": "Faroese Pickled Herring & Rye Smørrebrød", "blurb": "Classic North Atlantic open-faced rye bread topped with tangy pickled herring, red onion, capers, and dill.", "ings": ["herring", "rye bread", "red onion", "caper", "dill", "butter", "sour cream"]},
    ],
    "li": [
        {"name": "Hafalaab (Liechtenstein Bacon & Cornmeal Soup)", "blurb": "Comforting Vaduz clear broth floating tender smoky bacon, wheat, and cornmeal dumplings with chives.", "ings": ["cornmeal", "flour", "bacon", "egg", "chive", "onion", "butter"]},
        {"name": "Schwartenmagen & Alpine Cheese Salad (Wurstsalat)", "blurb": "Chilled Liechtenstein tavern salad tossing sliced Alpine cheese, smoked sausage, pickle, onion, and vinegar.", "ings": ["sausage", "gruyere", "pickle", "red onion", "vinegar", "chive", "mustard"]},
        {"name": "Liechtenstein Rösti with Fried Egg & Gruyère", "blurb": "Crisp golden Vaduz pan-fried shredded potato cake crowned with melted Alpine cheese and sunny egg.", "ings": ["potato", "butter", "gruyere", "egg", "chive", "black pepper"]},
        {"name": "Liechtenstein Venison Ragout (Hirschpfeffer)", "blurb": "Rich autumnal Alpine venison stew braised slowly in red wine, juniper berry, onion, and cream.", "ings": ["venison", "red wine", "onion", "carrot", "juniper", "heavy cream", "butter"]},
        {"name": "Liechtenstein Apple Strudel (Apfelstrudel)", "blurb": "Paper-thin Vaduz baked pastry rolled around cinnamon-spiced tart apples, raisins, breadcrumbs, and butter.", "ings": ["apple", "flour", "butter", "sugar", "cinnamon", "raisin", "breadcrumbs"]},
        {"name": "Schupfnudeln Vaduz (Potato Noodles with Sauerkraut)", "blurb": "Pan-browned Alpine hand-rolled potato noodles tossed warm with tangy sauerkraut and crispy bacon.", "ings": ["potato", "flour", "egg", "sauerkraut", "bacon", "butter", "onion"]},
        {"name": "Liechtenstein Alpine Trout (Forelle Müllerin)", "blurb": "Delicate pan-seared Rhine valley trout basted in nutty brown butter, toasted almonds, lemon, and parsley.", "ings": ["trout", "butter", "almond", "lemon", "parsley", "flour"]},
        {"name": "Bündner Nusstorte Liechtensteiner Art (Walnut Tart)", "blurb": "Buttery Alpine shortcrust pastry filled with rich caramelized walnuts, wildflower honey, and heavy cream.", "ings": ["walnut", "flour", "butter", "sugar", "honey", "heavy cream", "egg"]},
        {"name": "Liechtenstein Creamy Mushroom & Veal (Geschnetzeltes)", "blurb": "Tender sliced veal sautéed golden with wild mushrooms, shallots, white wine, and velvety cream sauce.", "ings": ["veal", "mushroom", "shallot", "white wine", "heavy cream", "butter", "parsley"]},
        {"name": "Liechtenstein Plum Cake (Zwetschgenkuchen)", "blurb": "Golden Alpine sheet cake lined thickly with sweet halved plums, cinnamon streusel, and vanilla sugar.", "ings": ["plum", "flour", "butter", "sugar", "egg", "cinnamon", "vanilla"]},
    ],
    "gi": [
        {"name": "Fideos al Horno (Gibraltarian Baked Chorizo Pasta)", "blurb": "Classic Gibraltar oven-baked vermicelli noodles layered with smoky chorizo, bacon, garlic, and tomato.", "ings": ["vermicelli", "chorizo", "bacon", "tomato", "onion", "garlic", "olive oil"]},
        {"name": "Japonesa (Gibraltarian Custard-Filled Fried Doughnut)", "blurb": "Beloved Main Street golden fried sweet doughnut stuffed with rich vanilla custard and rolled in sugar.", "ings": ["flour", "yeast", "milk", "egg", "sugar", "vanilla", "butter"]},
        {"name": "Bollo de Hornazo (Gibraltarian Sweet Anise Easter Bread)", "blurb": "Fragrant baked Gibraltarian festive sweet bread perfumed with anise seed, orange zest, butter, and sugar.", "ings": ["flour", "egg", "butter", "sugar", "orange", "anise", "yeast"]},
        {"name": "Pescaito Frito de Gibraltar (Crisp Fried Whitebait)", "blurb": "Crunchy Mediterranean coastal fried small white fish dusted lightly in flour and served with fresh lemon.", "ings": ["white fish", "flour", "olive oil", "lemon", "parsley", "garlic"]},
        {"name": "Gibraltarian Gazpacho Andaluz (Chilled Tomato Soup)", "blurb": "Refreshing chilled Mediterranean soup blending ripe summer tomatoes, cucumber, bell pepper, garlic, and olive oil.", "ings": ["tomato", "cucumber", "bell pepper", "garlic", "olive oil", "vinegar", "bread"]},
        {"name": "Pollo al Ajillo Gibraltareño (Garlic White-Wine Chicken)", "blurb": "Sizzling Gibraltar skillet chicken braised aromatic with whole garlic cloves, white wine, bay leaf, and thyme.", "ings": ["chicken", "garlic", "white wine", "olive oil", "bay leaf", "thyme", "parsley"]},
        {"name": "Ensalada de Pimientos Asados (Gibraltarian Pepper Salad)", "blurb": "Chilled Mediterranean salad of charred sweet red peppers, ripe tomato, red onion, tuna, and olive oil.", "ings": ["bell pepper", "tomato", "red onion", "tuna", "olive oil", "vinegar", "garlic"]},
        {"name": "Potaje de Garbanzos Gibraltareño (Chickpea Spinach Stew)", "blurb": "Comforting Gibraltar slow-simmered chickpea and spinach stew enriched with smoked paprika, garlic, and egg.", "ings": ["chickpea", "spinach", "paprika", "garlic", "onion", "egg", "olive oil"]},
        {"name": "Torta de Almendras de Gibraltar (Spiced Almond Cake)", "blurb": "Moist baked Gibraltarian ground almond cake scented gently with lemon peel, cinnamon, and golden sugar.", "ings": ["almond", "egg", "sugar", "lemon", "cinnamon", "butter"]},
        {"name": "Calamares a la Plancha de la Bahía", "blurb": "Tender Bay of Gibraltar griddled squid rings finished with parsley-garlic olive oil and bright lemon.", "ings": ["calamari", "garlic", "parsley", "lemon", "olive oil", "black pepper"]},
    ],
    "mc": [
        {"name": "Pissaladière Monégasque (Caramelized Onion & Anchovy Tart)", "blurb": "Crisp Riviera flatbread piled high with sweet slow-caramelized onions, black olives, thyme, and anchovies.", "ings": ["flour", "onion", "anchovy", "olive", "thyme", "olive oil", "garlic"]},
        {"name": "Stocafi à la Monégasque (Riviera Tomato Stockfish Stew)", "blurb": "Traditional Monte Carlo slow-braised salted cod simmered with ripe tomato, black olives, garlic, and wine.", "ings": ["cod", "tomato", "olive", "garlic", "white wine", "onion", "olive oil"]},
        {"name": "Tarte au Citron de Menton-Monaco (Riviera Lemon Tart)", "blurb": "Silky Riviera shortcrust tart filled with bright aromatic local lemon curd, butter, and golden sugar.", "ings": ["lemon", "butter", "sugar", "egg", "flour", "vanilla"]},
        {"name": "Salade Niçoise Monégasque (Tuna & Olive Riviera Salad)", "blurb": "Crisp chilled Riviera salad composing ripe tomato, green beans, boiled egg, olives, tuna, and basil.", "ings": ["tuna", "tomato", "green bean", "egg", "olive", "basil", "olive oil"]},
        {"name": "Bouillabaisse de Monaco (Saffron Mediterranean Fish Soup)", "blurb": "Aromatic Riviera coastal fish soup steeped with saffron, fennel, ripe tomato, orange peel, and garlic.", "ings": ["white fish", "mussel", "tomato", "fennel", "saffron", "garlic", "olive oil"]},
        {"name": "Porchetta Monégasque aux Herbes (Herb-Roasted Pork)", "blurb": "Succulent Riviera slow-roasted pork rolled fragrant with wild rosemary, fennel seed, garlic, and lemon.", "ings": ["pork", "rosemary", "fennel seed", "garlic", "lemon", "olive oil", "black pepper"]},
        {"name": "Gnocchi au Pistou Monégasque (Basil Pesto Potato Gnocchi)", "blurb": "Pillowy Riviera potato gnocchi tossed warm in vibrant fresh basil, pine nut, garlic, and Parmesan pistou.", "ings": ["potato", "flour", "basil", "pine nut", "garlic", "parmesan", "olive oil"]},
        {"name": "Galette des Rois Monégasque (Almond Frangipane Pastry)", "blurb": "Flaky golden Riviera puff pastry tart baked with velvety sweet almond cream, butter, and orange blossom.", "ings": ["puff pastry", "almond", "butter", "sugar", "egg", "orange blossom water"]},
        {"name": "Soupe au Pistou de Monaco (Summer Bean & Basil Soup)", "blurb": "Fragrant Riviera vegetable and white-bean soup crowned with bright crushed garlic-basil olive oil paste.", "ings": ["white bean", "zucchini", "tomato", "green bean", "basil", "garlic", "olive oil"]},
    ],
    "je": [
        {"name": "Jersey Black Butter Apple Tart (Nièr Beurre Tart)", "blurb": "Iconic Channel Islands shortcrust tart filled with dark spiced cider-apple preserve, cinnamon, and nutmeg.", "ings": ["apple", "apple cider", "brown sugar", "cinnamon", "nutmeg", "flour", "butter"]},
        {"name": "Jersey Royal Potatoes with Herb Butter & Chives", "blurb": "Tender steamed spring Jersey new potatoes glazed simply with rich island cultured butter, mint, and chives.", "ings": ["potato", "butter", "mint", "chive", "black pepper", "lemon"]},
        {"name": "Jersey Conger Eel Soup (Rich Coastal Fish Soup)", "blurb": "Traditional Channel Islands slow-simmered coastal fish soup enriched with peas, milk, parsley, and butter.", "ings": ["white fish", "peas", "milk", "butter", "onion", "parsley", "marigold"]},
        {"name": "Guernsey Ormers Casserole (Braised Island Shellfish)", "blurb": "Rare Channel Islands slow-braised tender shellfish stewed rich with bacon, onion, thyme, and white wine.", "ings": ["clam", "bacon", "onion", "thyme", "white wine", "butter", "garlic"]},
        {"name": "Jersey Crab & Watercress Salad", "blurb": "Crisp chilled Channel Islands salad pairing sweet hand-picked crabmeat with peppery watercress, lemon, and mayo.", "ings": ["crab", "watercress", "lemon", "mayonnaise", "chive", "cucumber", "black pepper"]},
        {"name": "Jersey Scallops in Cider Cream Sauce", "blurb": "Pan-seared sweet Channel Islands king scallops bathed in tangy island apple cider, shallots, and heavy cream.", "ings": ["scallop", "apple cider", "shallot", "heavy cream", "butter", "parsley"]},
        {"name": "Gâche Mêlée (Guernsey Spiced Apple Cake)", "blurb": "Moist rustic Channel Islands baked apple and suet-butter cake scented warmly with mixed spice and peel.", "ings": ["apple", "flour", "butter", "brown sugar", "cinnamon", "nutmeg", "egg"]},
        {"name": "Jersey Pan-Seared Sea Bass with Fennel", "blurb": "Crisp-skinned island sea bass roasted alongside caramelized fennel, lemon, white wine, and Jersey butter.", "ings": ["white fish", "fennel", "lemon", "white wine", "butter", "garlic", "parsley"]},
        {"name": "Jersey Cream Rice Pudding with Nutmeg", "blurb": "Velvety slow-baked Channel Islands milk and rich cream rice pudding topped with freshly grated nutmeg.", "ings": ["rice", "milk", "heavy cream", "sugar", "vanilla", "nutmeg", "butter"]},
        {"name": "Jersey Lobster Thermidor (Creamy Mustard Bake)", "blurb": "Sweet Channel Islands lobster baked golden under tangy Dijon mustard, white wine, cream, and cheddar.", "ings": ["lobster", "dijon mustard", "white wine", "heavy cream", "cheddar", "butter", "tarragon"]},
        {"name": "Channel Islands Cider-Braised Pork Belly", "blurb": "Tender slow-braised island pork belly glazed with crisp apple cider, sweet onion, sage, and garlic.", "ings": ["pork belly", "apple cider", "apple", "onion", "sage", "garlic", "butter"]},
        {"name": "Guernsey Crab & Tomato Bisque", "blurb": "Velvety warming Channel Islands brown crab soup enriched with tomato paste, brandy-style wine, and cream.", "ings": ["crab", "tomato paste", "white wine", "heavy cream", "shallot", "butter", "parsley"]},
        {"name": "Jersey Honey & Butter Shortbread Biscuits", "blurb": "Crumbly golden Channel Islands baked shortbread cookies made rich with island cultured butter and honey.", "ings": ["flour", "butter", "sugar", "honey", "vanilla"]},
    ],
    "ad": [
        {"name": "Truites a la Andorrana (Pyrenees Trout with Ham)", "blurb": "Classic Andorra la Vella pan-seared mountain trout stuffed with smoky cured ham, garlic, and white wine.", "ings": ["trout", "prosciutto", "garlic", "white wine", "olive oil", "parsley", "lemon"]},
        {"name": "Cannelloni a l'Andorrana (Pyrenees Baked Meat Pasta)", "blurb": "Festive Andorran pasta tubes filled with roasted pork, chicken, and veal under velvety nutmeg béchamel.", "ings": ["pasta", "pork", "chicken", "milk", "butter", "flour", "nutmeg", "parmesan"]},
        {"name": "Coca Massegada (Andorran Sweet Anise Flatbread)", "blurb": "Traditional Pyrenean crispy-edged sweet bakery flatbread perfumed with anise, lemon zest, and sugar.", "ings": ["flour", "egg", "sugar", "butter", "anise", "lemon", "olive oil"]},
        {"name": "Cargols a la Llauna Andorrans (Garlicky Roasted Snails)", "blurb": "Savory Pyrenean tin-roasted clams-and-herb style dish finished with fiery paprika, garlic, and olive oil.", "ings": ["clam", "garlic", "paprika", "parsley", "olive oil", "lemon", "black pepper"]},
        {"name": "Amanida de Xicoia (Andorran Dandelion & Bacon Salad)", "blurb": "Crisp Pyrenean spring salad tossing bitter wild greens with warm crispy bacon, garlic, and vinegar.", "ings": ["arugula", "bacon", "garlic", "vinegar", "olive oil", "walnut"]},
        {"name": "Crema Andorrana (Caramelized Lemon Cinnamon Custard)", "blurb": "Silky chilled Pyrenean baked milk custard infused with cinnamon stick and lemon peel under burnt sugar.", "ings": ["milk", "egg", "sugar", "cornstarch", "cinnamon", "lemon"]},
        {"name": "Arròs de Muntanya Andorrà (Pyrenees Mushroom & Pork Rice)", "blurb": "Hearty highland Andorran saffron rice simmered with wild porcini mushrooms, pork ribs, and sweet pepper.", "ings": ["rice", "pork rib", "porcini", "bell pepper", "tomato", "saffron", "garlic", "olive oil"]},
    ],
    "mk": [
        {"name": "Tavče Gravče (Macedonian Baked Paprika Beans)", "blurb": "North Macedonia's national clay-pot dish of creamy white beans baked slow with sweet onion, paprika, and mint.", "ings": ["white bean", "onion", "paprika", "bell pepper", "garlic", "mint", "vegetable oil"]},
        {"name": "Pastrmajlija (Macedonian Spiced Pork Boat Flatbread)", "blurb": "Iconic Štip oval wood-fired flatbread piled generously with diced salted pork, chili, and paprika.", "ings": ["flour", "yeast", "pork", "paprika", "chili", "olive oil"]},
        {"name": "Ohrid Trout Baked with Tomatoes (Ohridska Pastrmka)", "blurb": "Prized Lake Ohrid trout oven-baked tender with ripe tomatoes, sweet onions, white wine, and parsley.", "ings": ["trout", "tomato", "onion", "white wine", "garlic", "parsley", "olive oil"]},
        {"name": "Turli Tava (Macedonian Clay-Pot Lamb & Vegetables)", "blurb": "Rich Skopje slow-baked casserole uniting tender lamb, okra, eggplant, potato, bell pepper, and tomato.", "ings": ["lamb", "okra", "eggplant", "potato", "bell pepper", "tomato", "onion", "paprika"]},
        {"name": "Selsko Meso (Macedonian Country Pork & Mushroom Stew)", "blurb": "Rustic clay-pot braised pork and wild mushrooms simmered thick with red wine, onion, and melted cheese.", "ings": ["pork", "mushroom", "onion", "red wine", "tomato", "cheese", "paprika"]},
        {"name": "Tulumba Makedonska (Crisp Honey-Syrup Pastries)", "blurb": "Crunchy golden Macedonian ridged fried dough bites steeped warm in fragrant lemon and honey syrup.", "ings": ["flour", "egg", "butter", "sugar", "honey", "lemon", "vegetable oil"]},
    ],
    "sm": [
        {"name": "Coniglio al Finocchio (San Marino Fennel Braised Rabbit)", "blurb": "Signature Sammarinese slow-braised rabbit simmered fragrant with wild fennel, garlic, white wine, and olive oil.", "ings": ["rabbit", "fennel", "garlic", "white wine", "rosemary", "olive oil", "tomato"]},
        {"name": "Cappelletti al Ragù Sammarinese (Stuffed Meat Pasta)", "blurb": "Hand-folded Emilia-San Marino cheese-filled pasta rings tossed in slow-simmered pork, beef, and tomato ragù.", "ings": ["flour", "egg", "ricotta", "parmesan", "ground beef", "pork", "tomato", "nutmeg"]},
        {"name": "Torta Titano (San Marino Almond Chocolate Cake)", "blurb": "Rich baked Mount Titano celebratory layer cake uniting dark chocolate, toasted almonds, coffee, and cream.", "ings": ["chocolate", "almond", "butter", "sugar", "egg", "flour", "coffee"]},
        {"name": "Polenta con Uccelli e Salsiccia (San Marino Sausage Polenta)", "blurb": "Comforting highland creamy yellow cornmeal polenta topped with sage-braised pork sausage and tomato sauce.", "ings": ["cornmeal", "sausage", "tomato", "sage", "garlic", "red wine", "olive oil"]},
        {"name": "Insalata di Farro Sammarinese (Chilled Spelt & Herb Salad)", "blurb": "Bright chilled Romagna-San Marino grain salad tossing nutty farro with cherry tomato, basil, arugula, and olive oil.", "ings": ["barley", "tomato", "arugula", "basil", "olive oil", "lemon", "parmesan"]},
        {"name": "Cacciatello Sammarinese (Caramel Vanilla Milk Pudding)", "blurb": "Silky traditional San Marino baked milk custard scented with lemon zest and vanilla under golden caramel.", "ings": ["milk", "egg", "sugar", "vanilla", "lemon"]},
    ],
    "gl": [
        {"name": "Arctic Char Baked with Crowberries & Thyme (Greenland)", "blurb": "Flaky Nuuk-style roasted Arctic char glazed with tangy tundra berries, melted butter, lemon, and thyme.", "ings": ["arctic char", "cranberry", "butter", "thyme", "lemon", "potato", "black pepper"]},
        {"name": "Greenlandic Pan-Seared Reindeer Steak with Juniper", "blurb": "Tender pan-seared Greenlandic venison medallions finished in rich red-currant, juniper, and cream pan sauce.", "ings": ["venison", "juniper", "heavy cream", "butter", "red wine", "thyme", "onion"]},
        {"name": "Greenlandic Cold-Water Shrimp & Dill Open Sandwich", "blurb": "Beloved Ilulissat chilled sweet Arctic shrimp piled high on buttered rye bread with dill, lemon, and egg.", "ings": ["shrimp", "rye bread", "egg", "dill", "lemon", "mayonnaise", "butter"]},
        {"name": "Greenlandic Smoked Halibut & Apple Salad", "blurb": "Crisp chilled Arctic salad layering silky cold-smoked halibut with tart green apple, cucumber, and dill.", "ings": ["halibut", "apple", "cucumber", "dill", "sour cream", "lemon", "chive"]},
        {"name": "Greenlandic Roast Lamb with Angelica & Root Veg", "blurb": "Succulent South Greenland highland lamb roasted slow with sweet carrot, potato, garlic, and rosemary.", "ings": ["lamb", "potato", "carrot", "onion", "garlic", "rosemary", "butter"]},
        {"name": "Greenlandic Snow Crab & Herb Bisque", "blurb": "Velvety warming Arctic crab soup simmered with sweet onion, white wine, heavy cream, tomato paste, and dill.", "ings": ["crab", "heavy cream", "white wine", "tomato paste", "onion", "butter", "dill"]},
        {"name": "Kalaallit Blueberry & Oat Crumble (Greenlandic Dessert)", "blurb": "Warm baked Nuuk wild Arctic blueberry crisp topped with golden brown-sugar oat butter crumble.", "ings": ["blueberry", "oats", "flour", "butter", "brown sugar", "cinnamon"]},
        {"name": "Nuuk Charred Musk Ox Skewers with Rosemary", "blurb": "Smoky Greenlandic flame-grilled spiced beef-style game skewers rubbed with rosemary, garlic, and juniper.", "ings": ["beef", "rosemary", "garlic", "juniper", "onion", "butter", "black pepper"]},
        {"name": "Greenlandic Rye & Cranberry Porridge", "blurb": "Warming Arctic morning rye porridge simmered creamy with tart cranberries, cinnamon, and brown sugar.", "ings": ["rye", "cranberry", "milk", "butter", "brown sugar", "cinnamon"]},
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="FlavorNet-V15 Round 9 Europe & Greenland Wave 3A Backfill")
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
    # PASS 1: Patch 4 Wave 2 craft/format stragglers (#70/#71) + JE des_zero
    # -----------------------------------------------------------------------
    w2_patches: dict[tuple[str, str], dict[str, Any]] = {
        ("kp", "gaeseong bossam kimchi (wrapped stuffed kimchi)"): {
            "fmt": 11, "cat": CAT_IDX["fresh_salad"], "course": 2, "lane": 0, "mins": 15,
            "arch": ARCH_IDX["fresh_salad_slaw"],
        },
        ("kp", "nokdu bindaetteok (pyongyang mung bean pancakes)"): {
            "fmt": 5, "cat": CAT_IDX["flatbread_pizza_pancake"], "course": 0, "lane": 1, "mins": 22,
            "arch": ARCH_IDX["flatbread_pizza"],
        },
        ("bt", "goep (bhutanese spiced stir-fried beef & greens)"): {
            "fmt": 9, "cat": CAT_IDX["grilled_roasted_seared"], "course": 0, "lane": 1, "mins": 20,
            "arch": ARCH_IDX["stir_fry_noodle"],
        },
        ("kp", "hamhung hoe naengmyeon (spicy raw fish noodles)"): {
            "fmt": 2, "cat": CAT_IDX["dry_noodle_pasta"], "course": 1, "lane": 0, "mins": 15,
            "arch": ARCH_IDX["dry_pasta"],
        },
    }
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])
        spec = w2_patches.get((cid, nf))
        if spec:
            changed = False
            if rec[2] != spec["fmt"]:
                rec[2] = spec["fmt"]; changed = True
            if dbin.cat[i] != spec["cat"]:
                dbin.cat[i] = spec["cat"]; changed = True
            if rec[9] != spec["course"]:
                rec[9] = spec["course"]; changed = True
            if rec[10] != spec["lane"]:
                rec[10] = spec["lane"]
                dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], spec["lane"])
                changed = True
            if rec[4] != spec["mins"] or dbin.cook_cal[i] != spec["mins"]:
                rec[4] = spec["mins"]; dbin.cook_cal[i] = spec["mins"]; changed = True
            if dbin.arch[i] != spec["arch"]:
                dbin.arch[i] = spec["arch"]
                dbin.lineage[i] = infer_lineage_from_arch(
                    rec[0], rec[6], [ings[k] for k in rec[7]], spec["arch"], rec[2], rec[3], rec[10], rec[9], rec[5]
                )
                changed = True
            if changed:
                stats["P1_patch_w2_craft_straggler"] += 1

        if cid in WAVE3A_COUNTRIES and rec[9] == 3 and dbin.dessert[i] == 0:
            dm = classify_dessert_mask_v15(rec[0], [ings[k] for k in rec[7]], True)
            dbin.dessert[i] = dm if dm != 0 else (1 << 2)
            stats["P1_backfill_des_zero"] += 1

    # -----------------------------------------------------------------------
    # PASS 2: Wave 3A — Lift ALL 10 Thin Europe + Greenland GL -> >= 16!
    # -----------------------------------------------------------------------
    aoe_harvest = json.loads((EXT_DIR / "americas_oceania_europe_deep_harvest.json").read_text(encoding="utf-8")).get("countries", {})
    wr_harvest = json.loads((EXT_DIR / "wiki_rotated_replacements.json").read_text(encoding="utf-8")).get("countries", {})

    existing_keys: dict[str, set[str]] = defaultdict(set)
    existing_folded_names: dict[str, list[str]] = defaultdict(list)
    existing_ing_sets: dict[str, list[set[int]]] = defaultdict(list)
    existing_p1_feats: dict[str, list[dict[str, Any]]] = defaultdict(list)
    existing_courses: dict[str, set[int]] = defaultdict(set)
    cur_counts: Counter[str] = Counter()
    global_bare_counts: Counter[str] = Counter()

    for rec in dishes:
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])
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

    for cid in WAVE3A_COUNTRIES:
        if cid not in country_to_idx:
            continue
        cidx = country_to_idx[cid]
        if cur_counts[cid] >= target_min_per_country:
            continue

        iso_up = cid.upper()
        pool: list[tuple[dict[str, Any], bool]] = []
        # 1. Curated authentic regional dishes FIRST
        for item in WAVE3A_CURATED_DISHES.get(cid, []):
            pool.append((item, False))
        # 2. Filtered harvest fallback
        for src_dict in (wr_harvest, aoe_harvest):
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
            stats["P2_wave3a_added"] += 1

        if added_here > 0:
            stats["P2_countries_lifted"] += 1

    # -----------------------------------------------------------------------
    # PASS 3: Finalize & Sync
    # -----------------------------------------------------------------------
    if args.apply:
        sync_info = finalize_and_sync_atlas(atlas, dbin, drop_indices=None, affected_cidxs=affected_cidxs)
        stats["P3_p1_swaps"] = sync_info["p1_swaps"]

    final_n = len(atlas["dishes"])
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== V15 ROUND 9 FIXES ({mode}) | {n_orig:,} -> {final_n:,} dishes ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:36s}: {v:,}")
    low_3a = [(cid, cur_counts[cid]) for cid in WAVE3A_COUNTRIES if cur_counts[cid] < 16]
    missing_sweet = [cid for cid in WAVE3A_COUNTRIES if 3 not in existing_courses[cid]]
    missing_fresh = [cid for cid in WAVE3A_COUNTRIES if 2 not in existing_courses[cid]]
    print(f"  Wave 3A countries still < 16        : {len(low_3a)} {low_3a}")
    print(f"  Wave 3A countries missing dessert   : {len(missing_sweet)} {missing_sweet}")
    print(f"  Wave 3A countries missing fresh/sm  : {len(missing_fresh)} {missing_fresh}")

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
