#!/usr/bin/env python3
"""
Clean generic placeholder dishes ("Rwandan Chicken", "Chicken Dinner",
"Kangaroo Pasta", "BLT with Welsh Rarebit Macaroni", etc.) and enrich
`ml/processed_v9_countries/` with authentic, specifically named national dishes
and accurate metadata/blurbs (especially chilled/poached savory classics like
Hainanese Chicken Rice, Khao Man Gai, Bai Qie Ji, Samgyetang, Poule au Pot,
Coronation Chicken, Cerkes Tavugu, Inkoko n'Umuceri, and Aussie classics).

Recomputes exact CSR features (`cat_data/cat_indices/cat_indptr`),
int8 char-hashes (`cat_hash_q`), `cat_archetype`, `cat_reg_spec`, and appends
the newly added dishes to the training split so `train_model.py` + `export_bundle.py`
embed them natively in FlavorNet-V9.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import multilingual_vocab as MV

BASE_DIR = Path(__file__).resolve().parent
PROC_DIR = BASE_DIR / "processed_v9_countries"

# ---------------------------------------------------------------------------
# 1. Exact Dish Purge List (obvious blog mashups, scraper slop, & generic
#    placeholders where authentic named dishes replace them)
# ---------------------------------------------------------------------------
PURGE_EXACT: set[Tuple[str, str]] = {
    # Rwanda generic placeholders (replaced with authentic named Rwandan dishes)
    ("rw", "Rwandan Chicken"),
    ("rw", "Rwandan Fried Beans"),
    ("rw", "Rwandan Goat Brochette"),
    # Australia generic/blog slop (replaced with authentic Australian classics)
    ("au", "Chicken Dinner"),
    ("au", "Melbourne Chicken"),
    ("au", "Kangaroo Island Chicken"),
    ("au", "Chicken Fritz"),
    ("au", "Kangaroo Pasta"),
    ("au", "Pasta Sydney"),
    ("au", "Sydney Salad"),
    ("au", "Sydney Special Slice"),
    ("au", "Kangaroo Burgers"),
    # Major country blog-mashup slop that was beating iconic dishes
    ("in", "Chicken Barley Biryani"),
    ("in", "Chicken Or Shrimp Biryani"),
    ("in", "Butter Chicken Soup"),
    ("in", "Hot Chicken"),
    ("in", "Vegetable Stew"),
    ("in", "Lamb Curry"),
    ("gb", "BLT with Welsh Rarebit Macaroni"),
    ("gb", "Somerset Chicken"),
    ("gb", "Somerset Pork"),
    ("fr", "Macaroni Ratatouille Soup"),
    ("fr", "Lobster and Macaroni Gratin"),
    ("it", "Shrimp and Avocado Pesto Genovese"),
    ("cn", "Yyyy Backyard Chef Spicy Saliva Chicken"),
    ("cn", "Szechuan Chicken"),
    ("cn", "Hunan Chicken"),
    ("cn", "Hunan Beef"),
    ("cn", "Hunan Pork"),
    ("cn", "Hunan Salad"),
    ("cn", "Hunan Vegetables"),
    ("cn", "Szechuan Shrimp"),
    ("cn", "Vegetable Stir-Fry"),
    ("ru", "Moscow Chicken"),
    ("ru", "Moscow Salad"),
    ("ru", "Beef Stroganoff From Le Cordon Bleu"),
    ("us", "King Ranch Chicken"),
    ("us", "Idaho Lentil Soup"),
    # Generic 2-word "<Demonym> <Meat/Base>" placeholders in other countries
    ("bt", "Bhutanese Chicken"),
    ("bt", "Bhutanese Pickles"),
    ("bn", "Brunei Cakes"),
    ("bn", "Brunei Cutlets"),
    ("ci", "Ivory Coast Chicken"),
    ("ao", "Angolan Chicken"),
    ("et", "Ethiopian Chicken"),
    ("sy", "Syrian Chicken"),
    ("sy", "Syrian Rice"),
    ("za", "South African Chicken"),
    ("zm", "Zambian Beef Stew"),
    ("zm", "Zambian Fish Stew"),
    ("zm", "Zambian Beans and Rice"),
    ("zm", "Zambian Vegetable Stir-Fry"),
    ("zm", "Zambian Tomato and Onion Salad"),
    ("td", "Lamb Stew from Chad"),
    ("td", "Chadian Peanut Stew"),
    ("td", "Chadian Salad"),
    ("td", "Chadian Grilled Fish"),
    ("ne", "Peanut Chicken From Niger"),
    ("tg", "Peanut Chicken From Togo"),
    ("zw", "Zimbabwe Greens"),
    ("zw", "Zimbabwe Squash"),
    ("zw", "Zimbabwe African Chicken Stew"),
    ("bw", "Botswana Beef"),
    ("bw", "Botswanan Cabbage"),
    ("sd", "Puree"),
    ("sd", "Meat Cumin"),
    ("ly", "The Upset"),
    ("ly", "Baked with Meat"),
    ("ss", "Porridge"),
    ("ls", "Corn Porridge"),
    ("sz", "Swazi Salad"),
    ("so", "Somali Stew"),
    ("so", "Somali Goat Meat"),
    ("ba", "Chicken Bosnian Style"),
    ("bg", "Bulgarian Stew"),
    ("bg", "Bulgarian Salad"),
    ("bg", "Bulgarian Burgers"),
    ("gt", "Guatemalan Stew"),
    ("gt", "Guatemalan Soup"),
    ("gt", "Guatemalan Rice"),
    ("gt", "Guatemalan Bread"),
    ("dz", "Algerian Soup"),
    ("iq", "Iraqi Rice"),
    ("rs", "Serbian Fish"),
    ("il", "Israeli Fish"),
    ("cu", "Cuban Rice"),
    ("br", "Brazilian Rice"),
    ("br", "Brazilian Beef"),
    ("br", "Brazilian Salad"),
    ("do", "Dominican Pork"),
    ("do", "Dominican Beans"),
    ("mn", "Mongolian Style Meat"),
    ("mn", "Mongolian Soup"),
    ("mn", "Mongolian Beef"),
    ("mn", "Mongolian Lamb"),
    ("aw", "Aruba Chicken"),
    ("aw", "Chicken Ala Aruba"),
    ("fm", "Chicken Micronesia"),
    ("gd", "Noodles Grenada"),
    ("sr", "Surinamese Noodles"),
    ("cw", "Chicken Dish From Netherlands Antilles"),
    ("kr", "Seoul Chicken"),
    ("ma", "Moroccan Fish"),
    ("my", "Malacca Chicken"),
    ("be", "Belgium Salad"),
    ("be", "Belgium Cookies"),
    ("be", "Belgium Vegetables"),
    ("se", "Swedish Stew"),
    ("se", "Swedish Fish"),
    ("pt", "Portuguese Stew"),
    ("cl", "Chilean Salad"),
    ("cl", "Chilean Rice"),
    ("cl", "Baked Goat"),
    ("tn", "Tunisian Sandwich"),
    ("am", "Armenian Cookies"),
    ("no", "Norwegian Cookies"),
    ("in", "Pork Vindaloo from Scratcheroo"),
}

# ---------------------------------------------------------------------------
# 2. In-Place Metadata & Blurb Repairs for Key Existing Dishes
#    Format indices:
#      0 Simmered Curry, 1 Soup & Broth, 2 Noodles & Pasta, 3 Rice Dish,
#      4 Taco & Wrap, 5 Flatbread & Pizza, 6 Dumpling & Filled, 7 Charred & Grilled,
#      8 Crisp & Fried, 9 Wok & Glazed, 10 Slow Braise & Roast, 11 Salad & Fresh,
#      12 Dip & Small Plate, 13 Egg & Skillet, 14 Baked & Gratin, 15 Pastry & Sweet
#    Tech indices:
#      0 Simmer, 1 Braise, 2 Stir-Fry, 3 Sear, 4 Roast, 5 Bake, 6 Grill,
#      7 Crisp-Fry, 8 Steam, 9 Poach, 10 Boil, 11 Emulsify, 12 Glaze, 13 Velvet,
#      14 Marinate, 15 Ferment, 16 Pickle, 17 Toss Fresh, 18 Fold & Wrap,
#      19 Char & Smoke, 20 Reduce, 21 Bloom Spices, 22 Whip & Cream, 23 Slow Stew
#    Base indices:
#      0 Poultry, 1 Beef & Lamb, 2 Pork, 3 Seafood, 4 Tofu & Cheese,
#      5 Plant-Based, 6 Pasta & Grain, 7 Sweet & Pastry
#    Course indices: 0 Main, 1 Bowl & Soup, 2 Side & Small Plate, 3 Dessert
#    Craft indices: 0 Fresh/Raw, 1 Skillet/Wok, 2 Grill/Char, 3 Crisp-Fry,
#                   4 Brothy/Poach, 5 Bake/Roast, 6 Slow Simmer/Braise
#    Archetype indices:
#      0 dumpling, 1 noodle_soup, 2 stir_fry_noodle, 3 dry_pasta,
#      4 rich_curry_stew, 5 clear_soup_broth, 6 rice_pilaf_biryani,
#      7 grilled_skewer_bbq, 8 roasted_meat_poultry, 9 fried_crispy_cutlet,
#      10 flatbread_pizza, 11 stuffed_pastry_pie, 12 raw_cured_ceviche,
#      13 fresh_salad_slaw, 14 dip_mezze_spread, 15 porridge_congee,
#      16 braised_legume_dal, 17 seafood_stew_roast, 18 egg_savory_pancake,
#      19 taco_wrap_roll, 20 sweet_cake_tart, 21 sweet_fried_pastry,
#      22 chilled_custard_pudding, 23 cookie_confection
# ---------------------------------------------------------------------------
INPLACE_FIXES: Dict[Tuple[str, str], dict] = {
    ("sg", "Hainanese Chicken Rice"): {
        "fmt_idx": 3, "base_idx": 0, "course_idx": 0, "craft_idx": 4, "arch_idx": 6,
        "techs": [9, 8],
        "flavor": [0.46, 0.16, 0.56, 0.86, 0.78, 0.14],
        "cook_mins": 50,
        "blurb": "Silky chilled poached chicken sliced over fragrant pandan and ginger chicken-stock jasmine rice, served with ginger-scallion oil and bright chili-garlic dipping sauce.",
        "featured": True,
    },
    ("th", "Khao Man Gai"): {
        "fmt_idx": 3, "base_idx": 0, "course_idx": 0, "craft_idx": 4, "arch_idx": 6,
        "techs": [9, 8],
        "flavor": [0.48, 0.22, 0.58, 0.86, 0.78, 0.18],
        "cook_mins": 55,
        "blurb": "Thai poached chicken served cool over aromatic chicken-fat jasmine rice with fermented yellow soybean (tao jiao), ginger, garlic, and chili dipping sauce.",
        "featured": True,
    },
    ("vn", "Hoi An-style Chicken and Rice"): {
        "name": "Cơm Gà Hội An (Hoi An Chicken Rice)",
        "fmt_idx": 3, "base_idx": 0, "course_idx": 0, "craft_idx": 4, "arch_idx": 6,
        "techs": [9, 8],
        "flavor": [0.42, 0.24, 0.72, 0.84, 0.82, 0.16],
        "cook_mins": 50,
        "blurb": "Central Vietnamese shredded poached chicken tossed with Vietnamese coriander and pickled shallots over turmeric chicken-stock rice.",
        "featured": True,
    },
    ("cn", "Bai Qie Ji"): {
        "name": "Bai Qie Ji (White Cut Chicken)",
        "fmt_idx": 10, "base_idx": 0, "course_idx": 0, "craft_idx": 4, "arch_idx": 8,
        "techs": [9],
        "flavor": [0.48, 0.08, 0.44, 0.86, 0.76, 0.10],
        "cook_mins": 45,
        "blurb": "Classic Cantonese chilled poached chicken plunged into ice water for gelatinous silky skin, served with sizzling ginger-scallion dipping oil.",
        "featured": True,
    },
    ("cn", "White Cut Chicken"): {
        "fmt_idx": 10, "base_idx": 0, "course_idx": 0, "craft_idx": 4, "arch_idx": 8,
        "techs": [9],
        "flavor": [0.48, 0.08, 0.44, 0.86, 0.76, 0.10],
        "cook_mins": 45,
        "blurb": "Chilled Cantonese poached chicken with tender bone-in meat and glossy skin, paired with aromatic minced ginger and scallion oil.",
        "featured": True,
    },
    ("cn", "Saliva Chicken"): {
        "name": "Koushui Ji (Sichuan Mouthwatering Chicken)",
        "fmt_idx": 11, "base_idx": 0, "course_idx": 0, "craft_idx": 4, "arch_idx": 8,
        "techs": [9],
        "flavor": [0.58, 0.74, 0.56, 0.88, 0.84, 0.22],
        "cook_mins": 40,
        "blurb": "Sichuan chilled poached chicken sliced cold and drenched in fragrant chili oil, numbing Sichuan peppercorn, black vinegar, and toasted sesame.",
        "featured": True,
    },
    ("kr", "Samgyetang"): {
        "name": "Samgyetang (Ginseng Chicken & Rice Soup)",
        "fmt_idx": 1, "base_idx": 0, "course_idx": 1, "craft_idx": 4, "arch_idx": 5,
        "techs": [9, 0],
        "flavor": [0.52, 0.08, 0.34, 0.84, 0.78, 0.14],
        "cook_mins": 75,
        "blurb": "Whole young chicken gently poached in clear herbal broth and stuffed with glutinous rice, Korean ginseng, whole garlic cloves, and sweet jujube.",
        "featured": True,
    },
    ("jp", "Oyakodon"): {
        "fmt_idx": 3, "base_idx": 0, "course_idx": 0, "craft_idx": 4, "arch_idx": 6,
        "techs": [0, 9],
        "flavor": [0.56, 0.08, 0.36, 0.88, 0.62, 0.34],
        "cook_mins": 25,
        "blurb": "Tender chicken thighs and onions gently simmered in dashi, soy sauce, and mirin, folded with silky soft-set egg over steamed Japanese short-grain rice.",
        "featured": True,
    },
    ("rw", "Akabenz"): {
        "name": "Akabenzi",
        "fmt_idx": 8, "base_idx": 2, "course_idx": 0, "craft_idx": 3, "arch_idx": 9,
        "ings": ["pork", "onion", "garlic", "bell pepper", "chili", "vegetable oil", "salt", "black pepper"],
        "techs": [7, 3],
        "flavor": [0.74, 0.42, 0.38, 0.86, 0.62, 0.16],
        "cook_mins": 45,
        "blurb": "Iconic Rwandan crispy pan-fried spiced pork chunks tossed with caramelized onions, sweet peppers, and fresh chili, traditionally shared with fried plantains.",
        "featured": True,
    },
    ("rw", "Isombe"): {
        "blurb": "Beloved Rwandan slow-simmered stew of pounded young cassava leaves enriched with ground peanut paste, palm oil, onion, garlic, and eggplant.",
        "featured": True,
    },
    ("in", "Chicken Dum Biryani"): {
        "name": "Hyderabadi Chicken Dum Biryani",
        "fmt_idx": 3, "base_idx": 0, "course_idx": 0, "craft_idx": 4, "arch_idx": 6,
        "techs": [8, 1],
        "flavor": [0.68, 0.56, 0.48, 0.88, 0.94, 0.18],
        "cook_mins": 75,
        "blurb": "Layered fragrant basmati rice and yogurt-marinated spiced chicken sealed and slow-steamed (dum) with saffron, crispy fried onions, mint, and cardamom.",
        "featured": True,
    },
    ("ru", "Circassian Chicken"): {
        "name": "Çerkes Tavuğu (Circassian Chilled Chicken)",
        "fmt_idx": 11, "base_idx": 0, "course_idx": 0, "craft_idx": 4, "arch_idx": 8,
        "techs": [9],
        "flavor": [0.74, 0.24, 0.38, 0.80, 0.72, 0.14],
        "cook_mins": 50,
        "blurb": "Traditional chilled shredded poached chicken coated in a velvety crushed walnut, garlic, and broth-soaked bread sauce finished with paprika butter.",
        "featured": True,
    },
}

# ---------------------------------------------------------------------------
# 3. Authentic Named Dishes to Add (filling thin countries, Australia, and
#    missing poached/chilled/iconic culinary equivalents worldwide!)
#    Each entry: (country_id, name, ings, techs, fmt_idx, base_idx, course_idx,
#                 craft_idx, arch_idx, flavor[6], cook_mins, veg, blurb)
# ---------------------------------------------------------------------------
NEW_DISHES: List[tuple] = [
    # --- RWANDA (replace generic placeholders with genuine Rwandan classics!) ---
    ("rw", "Inkoko n'Umuceri (Rwandan Spiced Chicken & Pilau Rice)",
     ["chicken", "rice", "onion", "garlic", "ginger", "tomato", "cardamom", "clove", "cinnamon", "cumin", "cilantro"],
     [1, 8], 3, 0, 0, 6, 6, [0.58, 0.32, 0.42, 0.86, 0.84, 0.18], 55, False,
     "Festive Rwandan gently braised chicken served over fragrant spiced pilau rice simmered in chicken stock with cardamom, cinnamon, and caramelized onion."),
    ("rw", "Mushikaki (Rwandan Charcoal Goat Brochettes)",
     ["goat", "onion", "garlic", "ginger", "bell pepper", "chili", "lemon", "vegetable oil"],
     [6, 14], 7, 1, 0, 2, 7, [0.68, 0.46, 0.48, 0.88, 0.72, 0.14], 35, False,
     "Kigali street-food favorite of tender goat chunks marinated in garlic, ginger, and chili, threaded onto skewers and charred over glowing charcoal."),
    ("rw", "Agatogo (Rwandan Plantain & Vegetable Stew)",
     ["plantain", "tomato", "onion", "garlic", "spinach", "peanut", "vegetable oil", "bell pepper"],
     [0, 1], 0, 5, 0, 6, 4, [0.62, 0.24, 0.42, 0.78, 0.64, 0.30], 45, True,
     "Comforting Rwandan one-pot braise of green plantains simmered in a rich tomato, onion, greens, and ground peanut sauce."),
    ("rw", "Ibiharage (Rwandan Braised Red Kidney Beans)",
     ["kidney bean", "onion", "garlic", "tomato", "vegetable oil", "salt"],
     [0, 1], 0, 5, 0, 6, 16, [0.56, 0.16, 0.32, 0.82, 0.56, 0.18], 60, True,
     "Everyday Rwandan staple of tender red kidney beans slow-cooked and pan-finished with sweet caramelized onions, garlic, and ripe tomato."),
    ("rw", "Sambaza (Crispy Lake Kivu Silverfish)",
     ["fish", "lemon", "garlic", "chili", "wheat flour", "vegetable oil", "salt"],
     [7], 8, 3, 0, 3, 9, [0.60, 0.34, 0.66, 0.86, 0.54, 0.10], 20, False,
     "Delicate tiny silverfish from Lake Kivu dusted in seasoned flour, flash-fried until crisp, and served whole with fresh lime and chili."),
    ("rw", "Ibihaza (Rwandan Pumpkin & Bean Stew)",
     ["pumpkin", "kidney bean", "onion", "garlic", "tomato", "vegetable oil"],
     [0, 1], 0, 5, 0, 6, 16, [0.54, 0.12, 0.30, 0.74, 0.52, 0.44], 50, True,
     "Wholesome Rwandan comfort stew pairing sweet unpeeled pumpkin chunks simmered gently with creamy red beans and onions."),
    ("rw", "Umutsima (Cassava & Maize Mash)",
     ["cornmeal", "cassava", "water", "salt"],
     [10, 0], 3, 6, 2, 6, 15, [0.40, 0.05, 0.12, 0.54, 0.28, 0.16], 30, True,
     "Traditional Rwandan staple mash of cassava flour and cornmeal cooked to a smooth, hearty scoopable accompaniment for stews and brochettes."),
    ("rw", "Mizuzu (Golden Fried Sweet Plantains)",
     ["plantain", "vegetable oil", "salt"],
     [7], 8, 5, 2, 3, 9, [0.58, 0.06, 0.24, 0.46, 0.36, 0.72], 15, True,
     "Ripe sweet plantains sliced on the diagonal and pan-fried until deeply caramelized and crisp at the edges."),

    # --- AUSTRALIA (authentic named Australian classics!) ---
    ("au", "Chicken Parmigiana (Aussie Parma)",
     ["chicken", "breadcrumbs", "tomato", "mozzarella", "ham", "garlic", "oregano", "olive oil"],
     [7, 5], 8, 0, 0, 3, 9, [0.78, 0.14, 0.48, 0.88, 0.62, 0.24], 35, False,
     "Quintessential Australian pub classic: golden crumbed chicken schnitzel crowned with rich Napoli tomato sauce, smoked ham, and bubbling melted mozzarella."),
    ("au", "Lemon Myrtle Poached Chicken",
     ["chicken", "lemon", "chicken stock", "ginger", "scallion", "garlic", "celery", "olive oil"],
     [9], 10, 0, 0, 4, 8, [0.44, 0.08, 0.76, 0.82, 0.80, 0.12], 40, False,
     "Silky Australian poached chicken infused with fragrant native lemon myrtle, ginger, and light poultry broth, served warm or chilled with crisp greens."),
    ("au", "Poached Chicken & Avocado Salad",
     ["chicken", "avocado", "lemon", "celery", "lettuce", "dill", "olive oil", "black pepper"],
     [9, 17], 11, 0, 0, 0, 13, [0.58, 0.08, 0.72, 0.74, 0.56, 0.14], 25, False,
     "Fresh Australian café staple of chilled poached chicken breast tossed with ripe creamy avocado, crisp celery, lemon juice, and tender herbs."),
    ("au", "Australian Apricot Chicken",
     ["chicken", "apricot", "onion", "garlic", "curry powder", "chicken stock", "butter"],
     [1, 5], 10, 0, 0, 6, 4, [0.68, 0.20, 0.52, 0.78, 0.64, 0.58], 55, False,
     "Nostalgic Australian family bake of bone-in chicken slow-braised in sweet-tangy apricot nectar, caramelized onion, and gentle curry spice over steamed rice."),
    ("au", "Curried Sausages",
     ["sausage", "onion", "apple", "curry powder", "pea", "carrot", "beef stock", "butter"],
     [0, 1], 0, 1, 0, 6, 4, [0.72, 0.34, 0.36, 0.84, 0.72, 0.34], 40, False,
     "Beloved Australian weeknight comfort dish of beef sausages simmered in a mild, velvety curry gravy with diced apple, peas, and sweet onions."),
    ("au", "Aussie Roast Lamb with Rosemary & Mint",
     ["lamb", "rosemary", "garlic", "mint", "vinegar", "potato", "olive oil", "black pepper"],
     [4], 10, 1, 0, 5, 8, [0.80, 0.10, 0.44, 0.90, 0.78, 0.18], 95, False,
     "Classic Australian Sunday roast leg of lamb studded with garlic and fresh rosemary, served with crisp roasted potatoes and bright garden mint sauce."),
    ("au", "Battered Flathead & Chips",
     ["white fish", "wheat flour", "beer", "potato", "lemon", "mayonnaise", "caper", "vegetable oil"],
     [7], 8, 3, 0, 3, 9, [0.72, 0.08, 0.58, 0.84, 0.42, 0.12], 30, False,
     "Coastal Australian fish-and-chip shop staple of sweet local flathead fillets fried in crisp beer batter with sea-salted chips, lemon, and tartare sauce."),
    ("au", "Garlic Prawns (Aussie Pub Style)",
     ["shrimp", "garlic", "butter", "white wine", "parsley", "lemon", "cream", "rice"],
     [3, 0], 9, 3, 0, 1, 17, [0.82, 0.12, 0.54, 0.88, 0.72, 0.18], 20, False,
     "Plump Australian king prawns sautéed in sizzling garlic butter, white wine, cream, and fresh parsley, spooned generously over steamed rice."),
    ("au", "Salt and Pepper Squid",
     ["squid", "cornstarch", "sichuan peppercorn", "chili", "scallion", "garlic", "lime", "vegetable oil"],
     [7, 2], 8, 3, 0, 3, 9, [0.62, 0.46, 0.62, 0.86, 0.72, 0.12], 20, False,
     "Modern Australian pub and café favorite of scored tender squid flash-fried crisp and tossed with cracked Sichuan pepper, sea salt, fresh chili, and lime."),
    ("au", "Aussie Works Burger with Beetroot",
     ["beef", "beetroot", "cheddar", "egg", "pineapple", "onion", "lettuce", "bread"],
     [6, 3], 4, 1, 0, 2, 19, [0.82, 0.14, 0.46, 0.90, 0.54, 0.36], 25, False,
     "Iconic Australian corner-shop burger stacked with a seared beef patty, pickled sliced beetroot, melted cheddar, runny fried egg, bacon, and grilled pineapple."),
    ("au", "Prawn Cocktail (Aussie Christmas Classic)",
     ["shrimp", "lettuce", "mayonnaise", "ketchup", "worcestershire sauce", "lemon", "avocado", "paprika"],
     [9, 17], 11, 3, 2, 0, 12, [0.64, 0.16, 0.66, 0.76, 0.48, 0.28], 15, False,
     "Chilled poached Australian tiger prawns piled over crisp iceberg lettuce and creamy avocado with tangy Marie Rose sauce and fresh lemon."),
    ("au", "Aussie Sausage Roll",
     ["pork", "beef", "puff pastry", "onion", "breadcrumbs", "thyme", "egg", "black pepper"],
     [5], 6, 2, 0, 5, 11, [0.80, 0.12, 0.22, 0.86, 0.58, 0.16], 35, False,
     "Australian bakery staple of herb-seasoned minced pork and beef rolled tightly inside flaky, golden-baked puff pastry."),
    ("au", "Pavlova",
     ["egg", "sugar", "cream", "passion fruit", "strawberry", "kiwi", "vanilla", "cornstarch"],
     [5, 22], 15, 7, 3, 5, 20, [0.64, 0.02, 0.74, 0.10, 0.56, 0.92], 75, True,
     "Iconic Antipodean celebration meringue with a crisp shell and marshmallow-soft center piled high with whipped cream, passionfruit pulp, and fresh berries."),
    ("au", "Spaghetti Bolognese (Aussie Spag Bol)",
     ["spaghetti", "beef", "tomato", "onion", "carrot", "celery", "garlic", "parmesan", "red wine"],
     [0, 1], 2, 1, 0, 6, 3, [0.74, 0.12, 0.44, 0.90, 0.66, 0.24], 55, False,
     "Rich Australian family-table classic of slow-simmered beef, tomato, garlic, and red wine ragu ladled generously over spaghetti with grated parmesan."),

    # --- CHINA (chilled/poached poultry & iconic claypot rice!) ---
    ("cn", "Zui Ji (Shaoxing Drunken Chicken)",
     ["chicken", "shaoxing wine", "ginger", "scallion", "goji berry", "salt", "chicken stock"],
     [9, 14], 10, 0, 0, 4, 8, [0.52, 0.06, 0.42, 0.84, 0.86, 0.24], 50, False,
     "Jiangnan delicacy of gently poached chicken chilled overnight in fragrant aged Shaoxing rice wine, ginger, scallion, and sweet goji berries."),
    ("cn", "Bao Zai Fan (Cantonese Claypot Chicken Rice)",
     ["chicken", "jasmine rice", "chinese sausage", "shiitake", "ginger", "soy sauce", "scallion", "sesame oil"],
     [8, 1], 3, 0, 0, 4, 6, [0.66, 0.10, 0.28, 0.92, 0.78, 0.24], 45, False,
     "Cantonese claypot jasmine rice steamed over direct flame with ginger-marinated chicken, lap cheong sausage, shiitake, and crispy golden socarrat crust."),

    # --- VIETNAM (poached chicken & rice) ---
    ("vn", "Gà Luộc (Vietnamese Poached Chicken with Lime-Pepper Salt)",
     ["chicken", "ginger", "shallot", "kaffir lime leaf", "lime", "black pepper", "salt", "fish sauce"],
     [9], 10, 0, 0, 4, 8, [0.46, 0.12, 0.68, 0.84, 0.78, 0.10], 45, False,
     "Whole free-range chicken gently poached with ginger and shallots until silky, chopped and served cool with shredded lime leaves and tangy salt-pepper-lime dip."),

    # --- SOUTH KOREA (poached chicken & rice) ---
    ("kr", "Dak Baeksuk (Korean Poached Whole Chicken & Sticky Rice)",
     ["chicken", "glutinous rice", "garlic", "ginger", "scallion", "jujube", "black pepper", "salt"],
     [9, 0], 1, 0, 1, 4, 5, [0.50, 0.06, 0.30, 0.86, 0.74, 0.14], 70, False,
     "Delicate Korean whole chicken gently poached with whole garlic, ginger, and scallion until fall-off-the-bone tender, finished with savory rice porridge in the broth."),

    # --- JAPAN (chilled steamed chicken & regional chicken rice!) ---
    ("jp", "Mushidori (Chilled Steamed Chicken with Ginger-Scallion)",
     ["chicken", "ginger", "scallion", "sake", "sesame oil", "soy sauce", "rice vinegar", "cucumber"],
     [8, 9], 11, 0, 0, 4, 8, [0.42, 0.10, 0.56, 0.84, 0.74, 0.14], 25, False,
     "Tender sake-steamed Japanese chicken breast chilled and sliced over crisp cucumber with bright grated ginger, scallion, and toasted sesame-soy dressing."),
    ("jp", "Kashiwa Meshi (Fukuoka Chicken & Burdock Rice)",
     ["chicken", "short-grain rice", "burdock root", "carrot", "dashi", "soy sauce", "mirin", "sake"],
     [8, 0], 3, 0, 0, 4, 6, [0.50, 0.06, 0.28, 0.88, 0.70, 0.26], 45, False,
     "Kyushu regional specialty of Japanese short-grain rice steamed in rich chicken and dashi stock with finely simmered chicken, earthy burdock root, and carrot."),

    # --- FRANCE (poached chicken & iconic classics!) ---
    ("fr", "Poule au Pot (French Poached Chicken in Aromatic Broth)",
     ["chicken", "leek", "carrot", "turnip", "celery", "onion", "thyme", "bay leaf", "clove", "butter", "rice"],
     [9, 0], 10, 0, 0, 4, 5, [0.56, 0.06, 0.36, 0.86, 0.76, 0.14], 90, False,
     "Henri IV's classic French Sunday dish of whole chicken gently poached with leeks, carrots, turnips, and herbs, carved with its golden aromatic broth and rice."),
    ("fr", "Blanquette de Poulet (Creamy Poached Chicken)",
     ["chicken", "cream", "butter", "mushroom", "carrot", "onion", "lemon", "thyme", "white wine", "rice"],
     [9, 0], 10, 0, 0, 4, 4, [0.80, 0.06, 0.44, 0.84, 0.68, 0.14], 70, False,
     "Delicate French white ragout of gently poached chicken and button mushrooms folded into a velvety lemon-brightened cream velouté served over steamed rice."),

    # --- UNITED KINGDOM (chilled poached chicken & traditional classics!) ---
    ("gb", "Coronation Chicken (Chilled Spiced Poached Chicken)",
     ["chicken", "mayonnaise", "apricot", "curry powder", "lemon", "almond", "celery", "cilantro"],
     [9, 17], 11, 0, 0, 0, 13, [0.72, 0.24, 0.56, 0.76, 0.72, 0.44], 35, False,
     "Classic British cold poached chicken tossed in a velvety mild curried cream-and-mayonnaise sauce with sweet apricot, lemon, and toasted flaked almonds."),
    ("gb", "Cock-a-Leekie (Scottish Poached Chicken & Leek Broth)",
     ["chicken", "leek", "chicken stock", "rice", "thyme", "parsley", "black pepper", "prune"],
     [9, 0], 1, 0, 1, 4, 5, [0.50, 0.08, 0.34, 0.84, 0.66, 0.20], 65, False,
     "Scotland's storied national soup of whole chicken gently poached with sweet sliced leeks, herbs, and rice in a clear, comforting golden broth."),
    ("gb", "British Macaroni Cheese",
     ["macaroni", "cheddar", "milk", "butter", "wheat flour", "mustard", "breadcrumbs", "black pepper"],
     [5, 11], 2, 4, 0, 5, 3, [0.88, 0.12, 0.26, 0.84, 0.44, 0.14], 40, True,
     "Comforting British oven-baked macaroni folded into a sharp mature cheddar and English mustard béchamel beneath a crisp golden breadcrumb crust."),

    # --- ITALY (chilled/poached classics & risotto!) ---
    ("it", "Vitello Tonnato (Chilled Poached Veal with Tuna-Caper Sauce)",
     ["veal", "tuna", "caper", "lemon", "anchovy", "olive oil", "white wine", "celery", "carrot", "bay leaf"],
     [9, 11], 11, 1, 0, 0, 12, [0.70, 0.06, 0.64, 0.88, 0.62, 0.10], 75, False,
     "Piedmontese summertime icon of delicately wine-poached veal chilled and sliced paper-thin beneath a silky lemon, caper, and olive-oil tuna sauce."),
    ("it", "Bollito Misto (Poached Meats with Salsa Verde)",
     ["beef", "chicken", "parsley", "caper", "garlic", "anchovy", "olive oil", "carrot", "celery", "onion"],
     [9, 0], 10, 1, 0, 4, 5, [0.64, 0.08, 0.56, 0.90, 0.72, 0.12], 120, False,
     "Northern Italian feast of beef and capon gently poached in aromatic root-vegetable broth and carved alongside bright, punchy parsley-caper salsa verde."),
    ("it", "Risotto al Pollo (Saffron Chicken Broth Risotto)",
     ["chicken", "arborio rice", "chicken stock", "parmesan", "butter", "white wine", "shallot", "saffron"],
     [0, 9], 3, 0, 0, 4, 6, [0.76, 0.06, 0.36, 0.88, 0.72, 0.14], 40, False,
     "Creamy Northern Italian Arborio rice slowly coaxed with golden chicken stock, tender poached chicken, white wine, butter, and aged Parmigiano-Reggiano."),

    # --- INDIA (delicate aromatic stock-poached chicken & rice!) ---
    ("in", "Chicken Yakhni Pulao",
     ["chicken", "basmati rice", "ginger", "garlic", "fennel", "cardamom", "cinnamon", "bay leaf", "yogurt", "onion", "ghee"],
     [9, 8], 3, 0, 0, 4, 6, [0.62, 0.24, 0.38, 0.86, 0.90, 0.16], 60, False,
     "Delicate Kashmiri and Awadhi rice dish where basmati rice is steamed in a fragrant poached-chicken broth infused with whole fennel, cardamom, and ginger."),

    # --- TURKEY (chilled poached chicken classic!) ---
    ("tr", "Çerkes Tavuğu (Circassian Chilled Poached Chicken in Walnut Sauce)",
     ["chicken", "walnut", "garlic", "bread", "paprika", "chicken stock", "olive oil", "coriander spice"],
     [9, 11], 11, 0, 0, 4, 8, [0.74, 0.22, 0.34, 0.82, 0.74, 0.14], 50, False,
     "Beloved Turkish meze and main of chilled shredded poached chicken folded into a creamy crushed walnut and garlic sauce drizzled with red paprika oil."),
    ("tr", "Tavuklu Pilav (Turkish Poached Chicken & Buttered Rice)",
     ["chicken", "rice", "chickpea", "butter", "chicken stock", "black pepper", "salt"],
     [9, 8], 3, 0, 0, 4, 6, [0.64, 0.08, 0.24, 0.84, 0.60, 0.12], 45, False,
     "Istanbul's quintessential street-cart comfort plate of fluffy chicken-broth buttered rice studded with tender chickpeas and crowned with shredded poached chicken."),

    # --- LEBANON (spiced poached chicken & rice!) ---
    ("lb", "Riz bi Djej (Lebanese Spiced Chicken & Rice)",
     ["chicken", "rice", "cinnamon", "allspice", "pine nut", "almond", "butter", "onion", "bay leaf", "yogurt"],
     [9, 8], 3, 0, 0, 4, 6, [0.68, 0.14, 0.32, 0.86, 0.86, 0.18], 60, False,
     "Celebratory Lebanese platter of cinnamon-and-allspice scented chicken-stock rice topped with shredded poached chicken, toasted pine nuts, almonds, and cool yogurt."),

    # --- BRAZIL (iconic chicken & rice!) ---
    ("br", "Galinhada (Brazilian Saffron Chicken & Rice)",
     ["chicken", "rice", "turmeric", "garlic", "onion", "bell pepper", "tomato", "cilantro", "lime"],
     [1, 0], 3, 0, 0, 6, 6, [0.60, 0.22, 0.48, 0.86, 0.76, 0.16], 55, False,
     "Iconic Minas Gerais and Goiás one-pot classic of golden turmeric-scented rice simmered with tender braised chicken, sweet peppers, garlic, and fresh herbs."),

    # --- PORTUGAL (poached chicken & rice classics!) ---
    ("pt", "Arroz de Frango (Portuguese Chicken & Herb Rice)",
     ["chicken", "rice", "onion", "garlic", "tomato", "white wine", "olive oil", "bay leaf", "parsley"],
     [0, 1], 3, 0, 0, 6, 6, [0.58, 0.12, 0.44, 0.86, 0.68, 0.16], 50, False,
     "Homestyle Portuguese brothy rice simmered in golden chicken stock, white wine, ripe tomato, and bay leaf with tender pieces of chicken."),
    ("pt", "Canja de Galinha (Portuguese Poached Chicken & Rice Broth)",
     ["chicken", "rice", "mint", "onion", "carrot", "lemon", "olive oil", "salt"],
     [9, 0], 1, 0, 1, 4, 5, [0.46, 0.06, 0.48, 0.82, 0.62, 0.12], 55, False,
     "Classic Portuguese comforting clear broth of gently poached chicken, tender rice, and fresh garden mint served with a bright squeeze of lemon."),

    # --- PERU (chilled poached chicken!) ---
    ("pe", "Escabeche de Pollo (Peruvian Chilled Pickled Chicken)",
     ["chicken", "red onion", "vinegar", "chili", "garlic", "cumin", "olive", "egg", "sweet potato", "lettuce"],
     [9, 16], 11, 0, 0, 0, 12, [0.54, 0.42, 0.78, 0.82, 0.74, 0.24], 45, False,
     "Tangy Peruvian chilled dish of poached chicken steeped in an aromatic ají amarillo, red-wine vinegar, and red onion marinade over lettuce and sweet potato."),

    # --- SPAIN (classic chicken & rice!) ---
    ("es", "Arroz con Pollo Español",
     ["chicken", "rice", "saffron", "paprika", "bell pepper", "tomato", "garlic", "onion", "pea", "olive oil"],
     [0, 1], 3, 0, 0, 6, 6, [0.60, 0.18, 0.44, 0.88, 0.78, 0.16], 50, False,
     "Traditional Spanish saffron and smoked-paprika chicken rice simmered in poultry stock with sweet red peppers, peas, and garlic."),

    # --- MEXICO (chilled pickled poached chicken & classic chicken rice!) ---
    ("mx", "Escabeche Oriental de Pollo (Yucatecan Pickled Poached Chicken)",
     ["chicken", "red onion", "sour orange", "vinegar", "oregano", "allspice", "clove", "garlic", "chili"],
     [9, 16], 10, 0, 0, 4, 8, [0.50, 0.36, 0.80, 0.84, 0.82, 0.16], 55, False,
     "Yucatecan specialty of whole poached chicken steeped in fragrant sour-orange, toasted oregano, allspice, and pickled red onion broth, served warm or cool."),

    # --- EGYPT (poached chicken classic!) ---
    ("eg", "Molokhia with Poached Chicken & Rice",
     ["chicken", "jute leaf", "garlic", "coriander spice", "rice", "butter", "chicken stock", "lemon"],
     [9, 0], 1, 0, 1, 4, 5, [0.58, 0.14, 0.46, 0.88, 0.82, 0.12], 55, False,
     "Egypt's national comfort dish of silky garlic-and-coriander jeweled jute-leaf broth served with tender poached chicken and fluffy vermicelli rice."),

    # --- THIN AFRICAN / ASIAN / BALKAN / CARIBBEAN COUNTRIES (replacing generic filler!) ---
    ("bt", "Jasha Maru (Bhutanese Spiced Minced Chicken & Red Rice)",
     ["chicken", "red rice", "ginger", "garlic", "chili", "tomato", "scallion", "cilantro", "butter"],
     [0, 1], 0, 0, 0, 6, 4, [0.56, 0.74, 0.52, 0.84, 0.78, 0.14], 35, False,
     "Iconic Bhutanese comforting minced chicken stew simmered with generous ginger, garlic, green chilies, and fresh tomato, spooned over nutty red rice."),
    ("bt", "Phaksha Paa (Bhutanese Braised Pork with Red Chilies & Radish)",
     ["pork", "dried chili", "radish", "ginger", "garlic", "spinach", "red rice"],
     [1, 0], 10, 2, 0, 6, 4, [0.74, 0.78, 0.34, 0.86, 0.72, 0.18], 55, False,
     "Classic Bhutanese mountain dish of pork belly slow-simmered with whole dried red chilies, crisp mountain radish, and ginger over steamed red rice."),
    ("ci", "Kedjenou de Poulet (Ivorian Slow-Steamed Claypot Chicken)",
     ["chicken", "tomato", "onion", "eggplant", "ginger", "garlic", "chili", "thyme", "rice"],
     [8, 1], 10, 0, 0, 4, 4, [0.58, 0.48, 0.46, 0.88, 0.78, 0.16], 65, False,
     "Ivory Coast's signature sealed claypot dish of chicken slow-steamed in its own fragrant juices with ginger, tomato, eggplant, and chili, served over rice or attiéké."),
    ("ci", "Attiéké & Poisson Braisé",
     ["fish", "cassava", "tomato", "onion", "chili", "lime", "garlic", "ginger"],
     [6, 8], 7, 3, 0, 2, 17, [0.56, 0.46, 0.68, 0.86, 0.72, 0.14], 40, False,
     "Beloved Abidjan street classic pairing charcoal-grilled spiced whole fish with fluffy fermented cassava couscous and bright raw tomato-onion relish."),
    ("zm", "Nshima with Ifisashi (Zambian Peanut Greens & Maize Mash)",
     ["cornmeal", "peanut", "spinach", "tomato", "onion", "salt"],
     [0, 1], 0, 5, 0, 6, 15, [0.68, 0.12, 0.34, 0.78, 0.56, 0.20], 45, True,
     "Zambia's signature meal of velvety peanut-sauce braised greens spooned alongside warm, hand-shaped white maize-meal nshima."),
    ("zm", "Kapenta with Tomato & Onion",
     ["fish", "tomato", "onion", "garlic", "vegetable oil", "salt"],
     [3, 0], 9, 3, 0, 1, 17, [0.60, 0.22, 0.42, 0.90, 0.58, 0.14], 25, False,
     "Savory Zambian everyday dish of crisp dried Lake Tanganyika kapenta sardines sautéed into a rich caramelized onion and fresh tomato relish."),
    ("zm", "Inkoko ya Zambian (Zambian Village Braised Chicken & Nshima)",
     ["chicken", "tomato", "onion", "garlic", "peanut", "cornmeal", "salt"],
     [1, 0], 10, 0, 0, 6, 4, [0.64, 0.18, 0.38, 0.86, 0.62, 0.14], 60, False,
     "Traditional Zambian slow-braised village chicken simmered with ripe tomato, sweet onion, and toasted peanut gravy served alongside warm nshima."),
    ("td", "Daraba (Chadian Okra & Peanut Stew)",
     ["okra", "peanut", "tomato", "sweet potato", "spinach", "onion", "garlic", "chili"],
     [0, 1], 0, 5, 0, 6, 4, [0.68, 0.36, 0.38, 0.80, 0.64, 0.26], 50, True,
     "Chad's iconic thick, comforting stew of tender okra, leafy greens, and sweet potato simmered in rich roasted peanut-tomato gravy."),
    ("td", "Kissar with Tagalia (Chadian Fermented Crepes & Spiced Meat Stew)",
     ["beef", "rice", "tomato", "onion", "garlic", "okra", "cumin", "chili"],
     [1, 15], 0, 1, 0, 6, 4, [0.70, 0.42, 0.46, 0.88, 0.72, 0.16], 75, False,
     "Spongy fermented rice-flour crepes torn to scoop up rich Chadian dried-okra and spiced braised beef tomato sauce."),
    ("ne", "Dambou (Nigerien Moringa & Peanut Couscous)",
     ["couscous", "peanut", "spinach", "onion", "garlic", "chili", "vegetable oil"],
     [8], 3, 5, 0, 4, 6, [0.62, 0.34, 0.36, 0.78, 0.64, 0.16], 40, True,
     "Festive Nigerien dish of fluffy steamed grain couscous folded with tender moringa greens, crushed roasted peanuts, caramelized onions, and spice."),
    ("ne", "Miyan Taushe (Nigerien Spiced Pumpkin & Peanut Stew)",
     ["beef", "pumpkin", "peanut", "spinach", "tomato", "onion", "garlic", "ginger", "chili"],
     [0, 1], 0, 1, 0, 6, 4, [0.72, 0.46, 0.40, 0.86, 0.72, 0.32], 65, False,
     "Velvety Hausa stew of tender spiced beef, sweet pumpkin, and leafy sorrel simmered in aromatic roasted peanut-ginger sauce."),
    ("zw", "Dovi (Zimbabwean Peanut Butter Chicken Stew)",
     ["chicken", "peanut", "tomato", "onion", "garlic", "spinach", "chili", "cornmeal"],
     [0, 1], 0, 0, 0, 6, 4, [0.74, 0.30, 0.36, 0.86, 0.68, 0.22], 55, False,
     "Zimbabwe's beloved national stew of bone-in chicken slow-simmered in a silky roasted peanut-butter, tomato, and garlic sauce served with sadza."),
    ("zw", "Sadza neNyama (Zimbabwean Braised Beef & Maize Mash)",
     ["beef", "cornmeal", "tomato", "onion", "garlic", "kale", "vegetable oil"],
     [1, 0], 10, 1, 0, 6, 4, [0.70, 0.18, 0.34, 0.88, 0.58, 0.14], 75, False,
     "Zimbabwe's classic national meal of slow-braised onion-and-tomato beef stew served beside steaming white maize-meal sadza and sautéed covo greens."),
    ("bw", "Koko ya Setswana (Botswanan Slow-Braised Chicken & Bogobe)",
     ["chicken", "onion", "tomato", "garlic", "sorghum", "black pepper", "salt"],
     [1, 0], 10, 0, 0, 6, 4, [0.60, 0.14, 0.32, 0.86, 0.58, 0.14], 70, False,
     "Traditional Botswanan free-range chicken slow-braised in its own savory juices with onion and tomato, served over hearty sorghum porridge (bogobe)."),
    ("et", "Doro Wat (Ethiopian Berbere Chicken Stew)",
     ["chicken", "onion", "berbere", "ghee", "egg", "garlic", "ginger", "cardamom", "lemon"],
     [1, 23], 0, 0, 0, 6, 4, [0.78, 0.78, 0.42, 0.92, 0.94, 0.18], 95, False,
     "Ethiopia's celebrated national feast dish of chicken and hard-boiled eggs slow-simmered in deeply caramelized red onions, spiced niter kibbeh, and fiery berbere over injera."),
    ("sy", "Freekeh bil Djej (Syrian Smoked Green Wheat & Spiced Chicken)",
     ["chicken", "freekeh", "cinnamon", "allspice", "cardamom", "pine nut", "almond", "butter", "onion"],
     [9, 8], 3, 0, 0, 4, 6, [0.66, 0.16, 0.30, 0.88, 0.88, 0.18], 65, False,
     "Aromatic Levantine platter of nutty roasted green wheat steamed in spiced poached-chicken stock and crowned with shredded chicken and toasted nuts."),
    ("ba", "Begova Čorba (Bosnian Bey's Chicken & Okra Soup)",
     ["chicken", "okra", "carrot", "celery", "parsley", "cream", "egg", "lemon", "butter"],
     [9, 0], 1, 0, 1, 4, 5, [0.72, 0.08, 0.48, 0.84, 0.66, 0.14], 70, False,
     "Sarajevo's refined traditional soup of gently poached chicken, tender dried okra, and root vegetables finished with a velvety lemon-sour-cream liaison."),
    ("bg", "Kavarma (Bulgarian Claypot Braised Pork & Leek Stew)",
     ["pork", "leek", "onion", "bell pepper", "mushroom", "paprika", "red wine", "savory", "tomato"],
     [1, 5], 10, 2, 0, 6, 4, [0.74, 0.24, 0.38, 0.88, 0.74, 0.20], 75, False,
     "Traditional Bulgarian earthenware claypot stew of pork, sweet leeks, mushrooms, and bell peppers slow-baked with red wine, paprika, and aromatic chubritsa."),
    ("gt", "Pepián de Pollo (Guatemalan Toasted Seed Chicken Stew)",
     ["chicken", "pumpkin seed", "sesame seed", "tomato", "tomatillo", "dried chili", "cinnamon", "cilantro", "potato", "rice"],
     [1, 4], 0, 0, 0, 6, 4, [0.74, 0.44, 0.48, 0.90, 0.88, 0.20], 75, False,
     "Guatemala's ancient national dish of chicken simmered in a rich, smoky roasted tomato, tomatillo, charred chili, and toasted pepita-sesame sauce over rice."),
    ("cu", "Arroz con Pollo a la Chorrera (Cuban Beer-Saffron Chicken Rice)",
     ["chicken", "rice", "beer", "saffron", "bell pepper", "onion", "garlic", "tomato", "pea", "olive"],
     [0, 1], 3, 0, 0, 6, 6, [0.64, 0.16, 0.46, 0.88, 0.78, 0.18], 55, False,
     "Festive Havana brothy chicken-and-rice dish simmered in sofrito, saffron, and crisp lager beer, garnished with roasted red pimientos and sweet peas."),
    ("do", "Pollo Guisado (Dominican Braised Chicken & Rice)",
     ["chicken", "rice", "bell pepper", "onion", "garlic", "oregano", "olive", "tomato", "lime", "cilantro"],
     [1, 3], 10, 0, 0, 6, 4, [0.64, 0.18, 0.56, 0.88, 0.78, 0.22], 50, False,
     "Heart of La Bandera Dominicana: caramelized-sugar seared chicken braised with Dominican oregano, bitter orange, olives, and peppers over white rice."),
    ("mn", "Tsuivan (Mongolian Steamed Noodle & Lamb Stir-Fry)",
     ["lamb", "wheat noodle", "carrot", "cabbage", "onion", "garlic", "vegetable oil", "black pepper"],
     [8, 2], 2, 1, 0, 1, 2, [0.70, 0.14, 0.22, 0.88, 0.58, 0.18], 40, False,
     "Beloved Mongolian steppe comfort dish of hand-cut steamed wheat noodles tossed in a wok with seared lamb, sweet carrots, cabbage, and onion."),
    ("mn", "Buuz (Mongolian Steamed Lamb Dumplings)",
     ["lamb", "wheat flour", "onion", "garlic", "caraway", "black pepper", "salt"],
     [8, 18], 6, 1, 0, 4, 0, [0.74, 0.12, 0.18, 0.90, 0.62, 0.12], 35, False,
     "Festive Mongolian pleated wheat dumplings filled with juicy minced lamb, garlic, and onion, steamed upright to trap their savory broth inside."),
    ("rs", "Karađorđeva Šnicla (Serbian Stuffed Rolled Pork Schnitzel)",
     ["pork", "cream cheese", "breadcrumbs", "egg", "wheat flour", "lemon", "parsley", "vegetable oil"],
     [7, 18], 8, 2, 0, 3, 9, [0.84, 0.10, 0.36, 0.88, 0.52, 0.14], 35, False,
     "Belgrade classic of tender pounded pork or veal rolled around rich kajmak clotted cream, breaded golden crisp, and served with tartare sauce and lemon."),
    ("bn", "Soto Brunei (Bruneian Spiced Chicken & Rice Noodle Soup)",
     ["chicken", "rice noodle", "lemongrass", "galangal", "turmeric", "shallot", "garlic", "bean sprout", "lime"],
     [9, 0], 1, 0, 1, 4, 1, [0.54, 0.30, 0.62, 0.86, 0.86, 0.16], 55, False,
     "Fragrant Bruneian golden broth simmered with lemongrass, galangal, and turmeric, poured over shredded poached chicken, rice noodles, and crisp shallots."),
    ("sn", "Poulet Yassa (Senegalese Caramelized Onion & Lemon Chicken)",
     ["chicken", "onion", "lemon", "mustard", "garlic", "chili", "rice", "olive oil"],
     [6, 1], 10, 0, 0, 6, 4, [0.64, 0.42, 0.84, 0.88, 0.78, 0.24], 60, False,
     "Iconic Casamance dish of citrus-and-mustard marinated grilled chicken simmered in a lush mountain of golden caramelized onions and lime over broken rice."),
    ("ke", "Pilau ya Kuku (Kenyan Swahili Spiced Chicken Pilau)",
     ["chicken", "basmati rice", "onion", "garlic", "ginger", "cumin", "cardamom", "clove", "cinnamon", "black pepper"],
     [1, 8], 3, 0, 0, 6, 6, [0.62, 0.32, 0.36, 0.88, 0.92, 0.16], 55, False,
     "Coastal Kenyan Swahili celebratory rice dish infused with whole toasted pilau masala spices, deeply browned onions, and tender braised chicken."),
    ("ke", "Kuku Paka (Kenyan Coconut-Tamarind Charcoal Chicken Curry)",
     ["chicken", "coconut milk", "tamarind", "tomato", "ginger", "garlic", "turmeric", "cumin", "chili", "cilantro"],
     [6, 0], 0, 0, 0, 6, 4, [0.76, 0.46, 0.58, 0.88, 0.86, 0.24], 55, False,
     "Mombasa Swahili specialty of smoky charcoal-grilled chicken finished in a velvety spiced coconut-milk and tangy tamarind curry sauce."),
]


def main() -> None:
    vocab = json.loads((PROC_DIR / "vocab_v9.json").read_text(encoding="utf-8"))
    catalog = json.loads((PROC_DIR / "catalog_v9.json").read_text(encoding="utf-8"))
    leaves = json.loads((PROC_DIR / "leaves_v9.json").read_text(encoding="utf-8"))
    npz = np.load(PROC_DIR / "train_data_v9.npz")

    n_countries = len(leaves)
    cid_to_idx = {lf["id"]: i for i, lf in enumerate(leaves)}
    ingredients: List[str] = vocab["ingredients"]
    n_ing = len(ingredients)
    ing_to_idx = {name: i for i, name in enumerate(ingredients)}
    idf = np.asarray(npz["idf"], dtype=np.float32)
    reg_specificity = np.asarray(npz["reg_specificity"], dtype=np.float32)
    HASH_MAX = 0.55
    HASH_SCALE = np.float32(npz["hash_scale"])
    LOG_COOK_CAP = math.log1p(240.0)

    # Track featured IDs by (countryId, dishName) so reindexing preserves & expands featured list cleanly!
    old_featured_set = set(vocab.get("featured_ids") or [])
    featured_keys: set[Tuple[str, str]] = set()
    for idx, d in enumerate(catalog):
        if idx in old_featured_set:
            featured_keys.add((leaves[d["reg_idx"]]["id"], d["name"]))

    # 1. Purge generic filler / blog slop dishes (only if country will still have >= 6 dishes after additions)
    add_counts: Dict[str, int] = {}
    for row in NEW_DISHES:
        add_counts[row[0]] = add_counts.get(row[0], 0) + 1
    orig_counts: Dict[str, int] = {}
    for d in catalog:
        cid = leaves[d["reg_idx"]]["id"]
        orig_counts[cid] = orig_counts.get(cid, 0) + 1

    purged = 0
    kept_catalog: List[dict] = []
    # Also track per-country remaining count to never drop below 6
    rem_counts = dict(orig_counts)
    existing_keys: set[Tuple[str, str]] = set()

    for d in catalog:
        cid = leaves[d["reg_idx"]]["id"]
        key = (cid, d["name"])
        if key in PURGE_EXACT and (rem_counts[cid] - 1 + add_counts.get(cid, 0)) >= 6:
            rem_counts[cid] -= 1
            purged += 1
            continue

        # 2. Apply in-place repairs
        fix = INPLACE_FIXES.get(key)
        if fix:
            if "name" in fix:
                d["name"] = fix["name"]
            for fld in ("fmt_idx", "base_idx", "course_idx", "craft_idx", "arch_idx", "techs", "flavor", "cook_mins", "blurb"):
                if fld in fix:
                    d[fld] = fix[fld]
            if "ings" in fix:
                mapped = [g for g in fix["ings"] if g in ing_to_idx]
                if mapped:
                    d["ings"] = mapped
                    d["ing_ids"] = [ing_to_idx[g] for g in mapped]
            if fix.get("featured"):
                featured_keys.add((cid, d["name"]))
                d["popularity"] = max(float(d.get("popularity") or 0), 9.8)

        kept_catalog.append(d)
        existing_keys.add((cid, d["name"].lower()))

    # 3. Append newly curated authentic dishes (skipping duplicates by normalized name)
    added = 0
    new_train_records = []
    for (cid, name, raw_ings, techs, fmt_idx, base_idx, course_idx, craft_idx, arch_idx, flavor, cook_mins, veg, blurb) in NEW_DISHES:
        if cid not in cid_to_idx:
            continue
        if (cid, name.lower()) in existing_keys:
            continue
        reg_idx = cid_to_idx[cid]
        # Map ingredient strings into known vocab (with gentle fallback aliases)
        alias = {
            "red rice": "rice",
            "burdock root": "carrot",
            "jujube": "date",
            "jute leaf": "spinach",
            "freekeh": "bulgur",
            "sorghum": "millet",
            "savory": "thyme",
            "sour orange": "orange",
            "kaffir lime leaf": "lime",
            "goji berry": "raisin",
            "kiwi": "strawberry",
            "passion fruit": "mango",
            "beetroot": "beet",
            "tomatillo": "green tomato",
            "chinese sausage": "sausage",
        }
        mapped_ings = []
        for g in raw_ings:
            cand = g if g in ing_to_idx else alias.get(g)
            if cand and cand in ing_to_idx and cand not in mapped_ings:
                mapped_ings.append(cand)
        if len(mapped_ings) < 3:
            continue
        ing_ids = [ing_to_idx[g] for g in mapped_ings]
        entry = {
            "name": name,
            "reg_idx": reg_idx,
            "ings": mapped_ings,
            "ing_ids": ing_ids,
            "techs": techs,
            "textures": [],
            "fmt_idx": fmt_idx,
            "base_idx": base_idx,
            "course_idx": course_idx,
            "craft_idx": craft_idx,
            "arch_idx": arch_idx,
            "flavor": flavor,
            "cook_mins": cook_mins,
            "veg": veg,
            "blurb": blurb,
            "popularity": 9.8,
            "id": len(kept_catalog),
        }
        kept_catalog.append(entry)
        existing_keys.add((cid, name.lower()))
        featured_keys.add((cid, name))
        new_train_records.append(entry)
        added += 1

    # Re-number sequential IDs 0..N-1
    new_featured_ids = []
    for idx, d in enumerate(kept_catalog):
        d["id"] = idx
        cid = leaves[d["reg_idx"]]["id"]
        if (cid, d["name"]) in featured_keys:
            new_featured_ids.append(idx)

    # Helper to encode catalog rows into exact CSR + int8 char-hash format matching build_corpus.py!
    def encode_catalog(entries: List[dict]):
        n = len(entries)
        indptr = np.zeros(n + 1, dtype=np.int32)
        indices_list: List[int] = []
        data_list: List[float] = []
        hash_q = np.zeros((n, 256), dtype=np.int8)
        for i, d in enumerate(entries):
            feats: Dict[int, float] = {}
            for iid in d["ing_ids"]:
                if iid < n_ing:
                    feats[iid] = float(idf[iid])
            for ti in d["techs"]:
                feats[n_ing + ti] = float(idf[n_ing + ti])
            feats[n_ing + 24 + d["fmt_idx"]] = float(idf[n_ing + 24 + d["fmt_idx"]])
            for txi in (d.get("textures") or []):
                feats[n_ing + 40 + txi] = float(idf[n_ing + 40 + txi])
            feats[n_ing + 60 + d["course_idx"]] = float(idf[n_ing + 60 + d["course_idx"]])

            norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
            for kf in sorted(feats.keys()):
                indices_list.append(kf)
                data_list.append(feats[kf] / norm)
            indptr[i + 1] = len(indices_list)

            hv = MV.char_ngram_hash_256(d["ings"], scale=HASH_MAX)
            hash_q[i] = np.clip(np.round(hv / HASH_SCALE), -127, 127).astype(np.int8)
        return (
            np.asarray(data_list, dtype=np.float32),
            np.asarray(indices_list, dtype=np.int32),
            indptr,
            hash_q,
        )

    cat_data, cat_indices, cat_indptr, cat_hash_q = encode_catalog(kept_catalog)
    cat_arch = np.asarray([d["arch_idx"] for d in kept_catalog], dtype=np.uint8)

    # Recompute cat_reg_spec cleanly
    country_sig_sets = [set(lf.get("signatureIngredients") or []) for lf in leaves]
    country_kw_regex = []
    for lf in leaves:
        toks = [re.escape(w) for w in (lf.get("keywords") or []) if isinstance(w, str) and len(w) >= 4][:40]
        toks.append(re.escape(lf["name"]))
        country_kw_regex.append(re.compile(r"\b(?:" + "|".join(toks) + r")\b", re.IGNORECASE))

    cat_reg_spec = np.zeros(len(kept_catalog), dtype=np.float32)
    for idx_d, d in enumerate(kept_catalog):
        cidx = d["reg_idx"]
        pos_specs = [float(reg_specificity[cidx, iid]) for iid in d["ing_ids"] if iid < n_ing and reg_specificity[cidx, iid] > 0]
        mean_spec = math.tanh((sum(pos_specs) / max(1, len(pos_specs))) / 1.8) if pos_specs else 0.0
        sig_hits = len(set(d["ings"]) & country_sig_sets[cidx])
        sig_score = min(1.0, sig_hits / 2.5)
        title_native = 1.0 if country_kw_regex[cidx].search(d["name"]) else 0.0
        cat_reg_spec[idx_d] = float(np.clip(0.45 * title_native + 0.35 * mean_spec + 0.20 * sig_score, 0.0, 1.0))

    # Also append the newly curated dishes (3x oversampled) to training split so FlavorNet-V9 learns their exact coordinates!
    out_npz = {k: npz[k] for k in npz.files}
    if new_train_records:
        oversampled = new_train_records * 3
        nd, ni, nip, nhq = encode_catalog(oversampled)
        old_nnz = len(out_npz["tr_data"])
        out_npz["tr_data"] = np.concatenate([out_npz["tr_data"], nd])
        out_npz["tr_indices"] = np.concatenate([out_npz["tr_indices"], ni])
        out_npz["tr_indptr"] = np.concatenate([out_npz["tr_indptr"], nip[1:] + old_nnz])
        out_npz["tr_hash_q"] = np.concatenate([out_npz["tr_hash_q"], nhq], axis=0)

        cont_ids = ["asia", "middle_east", "europe", "africa", "north_america", "central_carib", "south_america", "oceania"]
        cont_to_idx = {c: i for i, c in enumerate(cont_ids)}
        n_add = len(oversampled)
        out_npz["y_region"] = np.concatenate([out_npz["y_region"], np.asarray([d["reg_idx"] for d in oversampled], dtype=np.int32)])
        out_npz["y_country"] = np.concatenate([out_npz["y_country"], np.asarray([d["reg_idx"] for d in oversampled], dtype=np.int32)])
        out_npz["y_macro"] = np.concatenate([out_npz["y_macro"], np.asarray([cont_to_idx.get(leaves[d["reg_idx"]]["continent"], 0) for d in oversampled], dtype=np.int32)])
        out_npz["y_flavor"] = np.concatenate([out_npz["y_flavor"], np.asarray([d["flavor"] for d in oversampled], dtype=np.float32)], axis=0)
        out_npz["y_format"] = np.concatenate([out_npz["y_format"], np.asarray([d["fmt_idx"] for d in oversampled], dtype=np.int32)])
        out_npz["y_base"] = np.concatenate([out_npz["y_base"], np.asarray([d["base_idx"] for d in oversampled], dtype=np.int32)])
        out_npz["y_course"] = np.concatenate([out_npz["y_course"], np.asarray([d["course_idx"] for d in oversampled], dtype=np.int32)])
        out_npz["y_craft"] = np.concatenate([out_npz["y_craft"], np.asarray([d["craft_idx"] for d in oversampled], dtype=np.int32)])
        out_npz["y_archetype"] = np.concatenate([out_npz["y_archetype"], np.asarray([d["arch_idx"] for d in oversampled], dtype=np.int32)])
        out_npz["y_log_cook"] = np.concatenate([out_npz["y_log_cook"], np.asarray([min(1.0, math.log1p(max(1, int(d["cook_mins"]))) / LOG_COOK_CAP) for d in oversampled], dtype=np.float32)])
        out_npz["is_val"] = np.concatenate([out_npz["is_val"], np.zeros(n_add, dtype=np.bool_)])

    out_npz["cat_data"] = cat_data
    out_npz["cat_indices"] = cat_indices
    out_npz["cat_indptr"] = cat_indptr
    out_npz["cat_hash_q"] = cat_hash_q
    out_npz["cat_archetype"] = cat_arch
    out_npz["cat_reg_spec"] = cat_reg_spec
    np.savez(PROC_DIR / "train_data_v9.npz", **out_npz)

    # Update vocab_v9.json ing_counts & featured_ids
    cat_ing_freq = [0] * n_ing
    for d in kept_catalog:
        for iid in d["ing_ids"]:
            if iid < n_ing:
                cat_ing_freq[iid] += 1
    vocab["ing_counts"] = cat_ing_freq
    vocab["featured_ids"] = sorted(set(new_featured_ids))
    (PROC_DIR / "vocab_v9.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (PROC_DIR / "catalog_v9.json").write_text(json.dumps(kept_catalog, ensure_ascii=False), encoding="utf-8")

    print(f"[DONE] Enriched country catalog: purged={purged}, repaired={len(INPLACE_FIXES)}, added={added}, total={len(kept_catalog):,}, featured={len(vocab['featured_ids']):,}")


if __name__ == "__main__":
    main()
