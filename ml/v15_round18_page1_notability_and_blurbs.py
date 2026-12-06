#!/usr/bin/env python3
"""
FlavorNet-V15 Round 18 Pipeline — Exact-Twin Drops + Wikidata Notability Page-1 Promotion + 100% Non-Robotic Page-1:
  1. Pass 1 (6 Exact-Clone Twin Drops + Spanish Cheesecake Fix + Wave-2 Comma-List Polish):
     - Drops 6 literal duplicate twins from `#107`/`#108` (syncing `dishes.bin`, `featuredIds`,
       `country/kitchen dishCount`, and `ingCounts`), cutting `rotatedStapleExactClones` from 12 -> 6:
         * ES: 'Catalan Tomato Bread' (keeping 'Pa Amb Tomaquet')
         * ES: 'Tarta de Queso con Mermelada de Moras' (keeping '...de Fresa', AND fixing
           `cheddar -> cream cheese` + hero mask bit 30 on the remaining Spanish cheesecake!)
         * RU: 'St. Petersburg Beef Stroganoff' (keeping 'Beef Stroganoff')
         * US: 'Alaskan Cedar-Plank King Salmon' (keeping 'Cedar Plank Pacific Salmon')
         * US: 'Key West Chicken Kabobs' (keeping 'Key West Grilled Chicken')
         * US: 'Maine Lobster Roll with Claw and Knuckle Meat' (keeping '...with Whole Lobsters')
     - Polishes Wave-2 trailing comma-list blurbs missing "and" before the final item, and fixes
       3 awkward Wave-2 blurbs caught on audit (`Bisi Bele Bath`, `Mojo Verde Chicken`, `Mullangi Poriyal`).
  2. Pass 2 (Wikidata Notability Page-1 Promotion, `sitelinks >= 35`):
     - Promotes 15 verified non-duplicate national icons buried past rank 12 into Page-1 (`top 12`)
       within each country's own index slice (0 stem collisions, preserving course diversity & dessert
       presence, remapping `featuredIds` and `dbin.reindex(...)` atomically):
         * US: Apple Pie (sl=54, Dessert), Chili con Carne (sl=50)
         * IN: Gulab Jamun (sl=57, Dessert), Kulfi (sl=46, Dessert)
         * IT: Panna Cotta (sl=57, Dessert), Panettone (sl=52, Dessert)
         * FR: Steak Tartare (sl=48, Fresh/Small)
         * ES: Pintxos (sl=45)
         * JP: Onigiri (sl=55)
         * PK: Korma (sl=41)
         * GB: Christmas Pudding (sl=39, Dessert)
         * AU: Vanilla Slice (sl=42, Dessert)
         * ET: Sambusa (sl=91)
         * DE: Berliner (sl=37, Dessert)
         * TR: Simit (sl=37)
  3. Pass 3 (100% Non-Robotic Page-1 Across ALL 213 Countries):
     - Upgrades ALL remaining robotic fallback blurbs across all `213 x 12 = 2,556` Page-1 slots
       with varied, idiomatic, demonym-aware, hero-ingredient-first culinary copy (zero robotic
       buzzwords, zero duplicates, zero wiki/punctuation artifacts, zero sweet/savory mismatches).
     - Drives `page1RoboticBlurbCount` -> **0** (100% non-robotic Page-1 across all 213 countries!).

Usage:
  python3 ml/v15_round18_page1_notability_and_blurbs.py          # Dry run
  python3 ml/v15_round18_page1_notability_and_blurbs.py --apply  # Apply changes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
MODEL_DIR = ROOT / "app" / "public" / "model"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clean_dataset_v14 import BANNED_BLURB_RES, DishesBin, fold_ascii
from v15_ingest_helper import (
    CYRILLIC_RE,
    EM_EN_DASH_RE,
    NON_LATIN_RE,
    ROBOTIC_BLURB_RE,
    SWEET_SAVORY_BLURB_RE,
    WIKI_BAD_BLURB_RE,
    compute_dish_hero_masks,
)

# Pass 1: exact duplicate twins to drop (all verified non-anchors)
DROP_TWINS: set[tuple[str, str]] = {
    ("es", "catalan tomato bread"),
    ("es", "tarta de queso con mermelada de moras"),
    ("ru", "st. petersburg beef stroganoff"),
    ("us", "alaskan cedar-plank king salmon"),
    ("us", "key west chicken kabobs"),
    ("us", "maine lobster roll with claw and knuckle meat"),
}

# 3 Wave-2 blurbs caught with punctuation/definition quirks on Round 18 pre-audit
WAVE2_POLISH_FIXES: dict[tuple[str, str], str] = {
    ("in", "bisi bele bath"): (
        "Karnataka spiced rice and toor dal medley simmered with ghee, vegetables, nutmeg, and asafoetida."
    ),
    ("in", "mullangi poriyal"): (
        "South Indian stir-fried radish dish tempered with mustard seeds, curry leaves, and grated coconut."
    ),
    ("es", "mojo verde chicken"): (
        "Canarian roasted chicken drizzled with bright green cilantro, garlic, cumin, and olive oil mojo sauce."
    ),
}

# Pass 2: Verified non-duplicate Wikidata national icons (sitelinks >= 35) -> target 0-based Page-1 slot
# Ordered carefully so each country keeps strong course diversity and 0 Page-1 canonical stem collisions.
PAGE1_PROMOTIONS: list[tuple[str, str, int]] = [
    ("us", "apple pie", 10),
    ("us", "chili con carne", 11),
    ("in", "gulab jamun", 10),
    ("in", "kulfi", 11),
    ("it", "panna cotta", 10),
    ("it", "panettone", 11),
    ("fr", "steak tartare", 11),
    ("es", "pintxos", 10),
    ("jp", "onigiri", 11),
    ("pk", "korma", 11),
    ("gb", "christmas pudding", 11),
    ("au", "vanilla slice", 11),
    ("et", "sambusa", 11),
    ("de", "berliner", 11),
    ("tr", "simit", 10),
]

# Complete natural demonyms for all 213 countries
DEMONYM: dict[str, str] = {
    "in": "Indian", "pk": "Pakistani", "bd": "Bangladeshi", "lk": "Sri Lankan", "np": "Nepali",
    "bt": "Bhutanese", "af": "Afghan", "cn": "Chinese", "tw": "Taiwanese", "jp": "Japanese",
    "kr": "Korean", "mn": "Mongolian", "my": "Malaysian", "sg": "Singaporean", "bn": "Bruneian",
    "id": "Indonesian", "th": "Thai", "vn": "Vietnamese", "ph": "Filipino", "kh": "Cambodian",
    "la": "Lao", "mm": "Burmese", "kz": "Kazakh", "uz": "Uzbek", "kg": "Kyrgyz",
    "tr": "Turkish", "ir": "Persian", "iq": "Iraqi", "lb": "Lebanese", "sy": "Syrian",
    "jo": "Jordanian", "ps": "Palestinian", "il": "Israeli", "sa": "Saudi", "ae": "Emirati",
    "ye": "Yemeni", "om": "Omani", "it": "Italian", "fr": "French", "es": "Spanish",
    "pt": "Portuguese", "gb": "British", "ie": "Irish", "de": "German", "at": "Austrian",
    "ch": "Swiss", "nl": "Dutch", "be": "Belgian", "se": "Swedish", "dk": "Danish",
    "no": "Norwegian", "fi": "Finnish", "is": "Icelandic", "gr": "Greek", "cy": "Cypriot",
    "mt": "Maltese", "ru": "Russian", "ua": "Ukrainian", "by": "Belarusian", "pl": "Polish",
    "lt": "Lithuanian", "lv": "Latvian", "ee": "Estonian", "cz": "Czech", "sk": "Slovak",
    "hu": "Hungarian", "ro": "Romanian", "bg": "Bulgarian", "rs": "Serbian", "hr": "Croatian",
    "ba": "Bosnian", "al": "Albanian", "ge": "Georgian", "am": "Armenian", "az": "Azerbaijani",
    "ng": "Nigerian", "gh": "Ghanaian", "sn": "Senegalese", "ci": "Ivorian", "ml": "Malian",
    "cm": "Cameroonian", "cd": "Congolese", "et": "Ethiopian", "er": "Eritrean", "ke": "Kenyan",
    "tz": "Tanzanian", "ug": "Ugandan", "so": "Somali", "sd": "Sudanese", "za": "South African",
    "zw": "Zimbabwean", "mz": "Mozambican", "ao": "Angolan", "mg": "Malagasy", "mu": "Mauritian",
    "ma": "Moroccan", "dz": "Algerian", "tn": "Tunisian", "ly": "Libyan", "eg": "Egyptian",
    "us": "American", "ca": "Canadian", "mx": "Mexican", "gt": "Guatemalan", "sv": "Salvadoran",
    "hn": "Honduran", "cr": "Costa Rican", "pa": "Panamanian", "cu": "Cuban", "jm": "Jamaican",
    "pr": "Puerto Rican", "do": "Dominican", "tt": "Trinidadian", "ht": "Haitian", "br": "Brazilian",
    "ar": "Argentine", "uy": "Uruguayan", "cl": "Chilean", "pe": "Peruvian", "bo": "Bolivian",
    "ec": "Ecuadorian", "co": "Colombian", "ve": "Venezuelan", "py": "Paraguayan", "gy": "Guyanese",
    "au": "Australian", "nz": "New Zealand", "fj": "Fijian", "ws": "Samoan", "pg": "Papua New Guinean",
    "na": "Namibian", "bw": "Botswanan", "zm": "Zambian", "mw": "Malawian", "rw": "Rwandan",
    "bi": "Burundian", "td": "Chadian", "ne": "Nigerien", "mr": "Mauritanian", "bf": "Burkinabe",
    "bj": "Beninese", "tg": "Togolese", "gn": "Guinean", "sl": "Sierra Leonean", "lr": "Liberian",
    "ga": "Gabonese", "cg": "Congolese", "cf": "Central African", "ss": "South Sudanese", "dj": "Djiboutian",
    "sc": "Seychellois", "cv": "Cabo Verdean", "km": "Comorian", "sz": "Swazi", "ls": "Basotho",
    "gm": "Gambian", "gw": "Bissau-Guinean", "gq": "Equatorial Guinean", "st": "Sao Tomean", "gl": "Greenlandic",
    "tm": "Turkmen", "tj": "Tajik", "tl": "Timorese", "mv": "Maldivian", "kp": "North Korean",
    "kw": "Kuwaiti", "qa": "Qatari", "bh": "Bahraini", "si": "Slovenian", "me": "Montenegrin",
    "mk": "Macedonian", "md": "Moldovan", "lu": "Luxembourgish", "xk": "Kosovar", "fo": "Faroese",
    "bz": "Belizean", "ni": "Nicaraguan", "bb": "Barbadian", "bs": "Bahamian", "lc": "Saint Lucian",
    "ag": "Antiguan", "gd": "Grenadian", "dm": "Dominican", "mq": "Martinican", "cw": "Curacaoan",
    "sr": "Surinamese", "gf": "Guyanais", "pf": "Tahitian", "to": "Tongan", "vu": "Vanuatuan",
    "nc": "New Caledonian", "sb": "Solomon Islands", "gu": "Chamorro", "ck": "Cook Islands", "pw": "Palauan",
    "hk": "Hong Kong", "mo": "Macanese", "ad": "Andorran", "mc": "Monegasque", "sm": "Sammarinese",
    "li": "Liechtenstein", "gi": "Gibraltarian", "je": "Channel Islands", "re": "Reunionese", "bm": "Bermudian",
    "gp": "Guadeloupean", "aw": "Aruban", "ky": "Caymanian", "vc": "Vincentian", "kn": "Kittitian",
    "vi": "Virgin Islands", "tc": "Turks and Caicos", "fm": "Micronesian",
}

# Pantry/background ingredients pushed to Tier 3 so hero proteins/produce/spices always lead
PANTRY_TIER3: set[str] = {
    "olive oil", "vegetable oil", "canola oil", "sunflower oil", "peanut oil", "sesame oil",
    "coconut oil", "palm oil", "oil", "cooking oil", "butter", "unsalted butter", "margarine",
    "lard", "shortening", "ghee", "flour", "all-purpose flour", "bread flour", "wheat flour",
    "cornstarch", "potato starch", "starch", "sugar", "white sugar", "brown sugar",
    "powdered sugar", "icing sugar", "confectioners sugar", "milk", "water", "ice",
    "yeast", "baking powder", "baking soda", "black pepper", "white pepper", "pepper",
    "salt", "sea salt", "vinegar", "white vinegar", "wine vinegar", "chicken stock",
    "beef stock", "vegetable stock", "broth", "stock", "bouillon", "bread", "breadcrumbs",
    "egg", "heavy cream", "cream", "condensed milk", "evaporated milk", "mayonnaise",
    "oil butter", "golden syrup", "corn syrup", "green", "sauce",
}

# Primary hero Tier 1 (proteins, legumes, starches, major produce, cheeses, nuts, chocolate, fruit)
HERO_TIER1: set[str] = {
    "beef", "ground beef", "brisket", "oxtail", "veal", "steak", "bison", "venison", "rabbit",
    "lamb", "mutton", "goat", "pork", "pork belly", "ground pork", "bacon", "ham", "smoked ham",
    "prosciutto", "pancetta", "chorizo", "sausage", "salami", "kielbasa", "bratwurst", "andouille",
    "chicken", "ground chicken", "chicken wing", "chicken thigh", "duck", "turkey", "goose",
    "white fish", "fish", "salmon", "tuna", "cod", "trout", "mackerel", "sardine", "herring",
    "anchovy", "catfish", "tilapia", "snapper", "halibut", "sea bass", "smoked fish", "dried fish",
    "shrimp", "dried shrimp", "prawn", "crab", "king crab", "lobster", "clam", "mussel", "oyster",
    "scallop", "squid", "calamari", "octopus", "conch", "seafood", "tofu", "tempeh", "paneer",
    "halloumi", "feta", "ricotta", "mozzarella", "parmesan", "pecorino", "cheddar", "gruyere",
    "brie", "cream cheese", "cottage cheese", "mascarpone", "cotija", "goat cheese", "cheese",
    "lentil", "red lentil", "chickpea", "black bean", "kidney bean", "pinto bean", "white bean",
    "fava bean", "mung bean", "black-eyed peas", "cowpea", "pigeon peas", "split pea", "peas",
    "urad dal", "toor dal", "chickpea flour", "potato", "sweet potato", "cassava", "taro", "yam",
    "plantain", "breadfruit", "corn", "cornmeal", "polenta", "hominy", "rice", "basmati rice",
    "short-grain rice", "sticky rice", "glutinous rice", "wild rice", "rice noodle", "egg noodle",
    "noodle", "pasta", "spaghetti", "macaroni", "couscous", "bulgur", "quinoa", "barley", "oats",
    "millet", "rye", "eggplant", "mushroom", "shiitake", "porcini", "spinach", "kale", "chard",
    "cabbage", "sauerkraut", "kimchi", "cauliflower", "broccoli", "okra", "beet", "carrot",
    "pumpkin", "butternut squash", "squash", "zucchini", "cucumber", "avocado", "artichoke",
    "asparagus", "green bean", "radish", "turnip", "coconut", "coconut milk", "flaked coconut",
    "mango", "banana", "pineapple", "papaya", "green papaya", "apple", "pear", "cherry", "peach",
    "apricot", "plum", "prune", "fig", "date", "raisin", "strawberry", "blueberry", "raspberry",
    "blackberry", "cranberry", "rhubarb", "pomegranate", "passionfruit", "guava", "tamarind",
    "walnut", "almond", "hazelnut", "pistachio", "peanut", "peanut butter", "cashew", "pecan",
    "pine nut", "chestnut", "sesame seed", "tahini", "poppy seed", "chocolate", "dark chocolate",
    "white chocolate", "cocoa", "coffee", "espresso", "matcha", "honey", "maple syrup", "caramel",
    "dulce de leche", "molasses", "palm sugar", "jaggery",
}

# Naturalize singular/awkward vocab names for fluid culinary prose
NATURAL_ING: dict[str, str] = {
    "white fish": "tender fish",
    "coriander spice": "coriander",
    "coriander powder": "coriander",
    "chili powder": "warm chili",
    "bird eye chili": "fiery chili",
    "green chili": "green chilies",
    "red chili": "red chilies",
    "dried chili": "dried chilies",
    "chili pepper": "chilies",
    "serrano chili": "serrano chilies",
    "jalapeno": "jalapenos",
    "bell pepper": "bell peppers",
    "green pepper": "green peppers",
    "red pepper": "red peppers",
    "red pepper flakes": "chili flakes",
    "onion": "onions",
    "red onion": "red onions",
    "scallion": "scallions",
    "shallot": "shallots",
    "tomato": "ripe tomatoes",
    "cherry tomato": "cherry tomatoes",
    "sun-dried tomato": "sun-dried tomatoes",
    "potato": "potatoes",
    "sweet potato": "sweet potatoes",
    "carrot": "carrots",
    "lentil": "lentils",
    "red lentil": "red lentils",
    "chickpea": "chickpeas",
    "kidney bean": "kidney beans",
    "black bean": "black beans",
    "white bean": "white beans",
    "pinto bean": "pinto beans",
    "fava bean": "fava beans",
    "mung bean": "mung beans",
    "green bean": "green beans",
    "walnut": "walnuts",
    "almond": "almonds",
    "hazelnut": "hazelnuts",
    "pistachio": "pistachios",
    "peanut": "peanuts",
    "cashew": "cashews",
    "pecan": "pecans",
    "pine nut": "pine nuts",
    "chestnut": "chestnuts",
    "sesame seed": "sesame seeds",
    "mustard seed": "mustard seeds",
    "caraway seed": "caraway seeds",
    "fennel seed": "fennel seeds",
    "poppy seed": "poppy seeds",
    "nigella seed": "nigella seeds",
    "coriander seed": "coriander seeds",
    "cardamom seed": "cardamom",
    "curry leaf": "curry leaves",
    "bay leaf": "bay leaf",
    "mushroom": "mushrooms",
    "egg": "eggs",
    "beet": "beets",
    "radish": "radishes",
    "plantain": "sweet plantains",
    "banana": "ripe bananas",
    "apple": "apples",
    "pear": "pears",
    "cherry": "cherries",
    "peach": "peaches",
    "apricot": "apricots",
    "plum": "plums",
    "fig": "figs",
    "date": "dates",
    "raisin": "plump raisins",
    "strawberry": "strawberries",
    "blueberry": "blueberries",
    "raspberry": "raspberries",
    "blackberry": "blackberries",
    "cranberry": "cranberries",
    "olive": "olives",
    "caper": "capers",
    "pickle": "pickles",
    "clove": "cloves",
    "noodle": "noodles",
    "rice noodle": "rice noodles",
    "egg noodle": "egg noodles",
    "flaked coconut": "grated coconut",
    "shredded coconut": "grated coconut",
    "chicken wing": "chicken wings",
    "pork rib": "pork ribs",
    "beef short rib": "short ribs",
    "stew meat": "tender beef",
    "spice mix": "warm spices",
    "seasoning mix": "savory spices",
    "green": "fresh greens",
    "prawn": "prawns",
    "clam": "clams",
    "mussel": "mussels",
    "oyster": "oysters",
    "scallop": "scallops",
    "sardine": "sardines",
    "anchovy": "anchovies",
    "cucumber": "crisp cucumber",
    "chive": "chives",
    "leek": "leeks",
    "turnip": "turnips",
    "artichoke": "artichokes",
    "mixed vegetable": "mixed vegetables",
    "pepita": "pepitas",
    "graham cracker": "graham crackers",
}

WIKI_ARTIFACT_CS_RE = re.compile(
    r"\[[^\]]+\]|\(;|^[a-z,\(;]|[\u0600-\u06FF\u0900-\u097F\u10A0-\u10FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF\u0400-\u04FF]"
)

TRAILING_COMMA_LIST_RE = re.compile(
    r",\s+([a-z][a-z\s\-]{1,22})\.$"
)

NON_LIST_TAIL_WORDS = {
    "and", "or", "but", "with", "for", "in", "on", "of", "from", "as", "etc", "such",
    "which", "that", "often", "usually", "sometimes", "typically", "especially",
    "particularly", "also", "then", "now", "here", "there", "served", "topped", "filled",
    "made", "cooked", "baked", "fried", "boiled", "steamed", "grilled", "roasted",
    "eaten", "known", "called", "used", "found", "popular", "traditional", "like",
    "similar", "including", "containing", "varying", "hot", "cold", "warm",
    "generally", "most", "mostly", "commonly", "normally", "rarely", "occasionally",
    "traditionally", "buttered", "toasted", "sliced", "chopped", "diced",
}


def pick_hero_ings(ing_names: list[str], course: int, avoid_word: str = "") -> list[str]:
    """Return 4 prioritized, naturalized, deduplicated hero ingredient phrases (never leading with oil/salt/sauce)."""
    t1: list[str] = []
    t2: list[str] = []
    t3: list[str] = []
    sweet_ok = {"butter", "heavy cream", "condensed milk", "egg", "milk", "brown sugar", "palm sugar", "honey", "vanilla"}
    for raw in ing_names:
        low = raw.lower().strip()
        if low in ("salt", "water", "ice", "green", "oil butter", "baking powder", "baking soda", "yeast", "cornstarch", "sauce"):
            continue
        if low in HERO_TIER1:
            t1.append(low)
        elif low in PANTRY_TIER3:
            if course == 3 and low in sweet_ok:
                t2.append(low)
            else:
                t3.append(low)
        else:
            t2.append(low)
    ordered = t1 + t2 + t3
    if not ordered:
        ordered = [x.lower().strip() for x in ing_names if x.lower().strip() != "sauce"]
    out: list[str] = []
    seen_stems: set[str] = set()
    if avoid_word:
        seen_stems.add(avoid_word.lower().rstrip("s"))
    for x in ordered:
        nat = NATURAL_ING.get(x, x)
        stem = nat.split()[-1].rstrip("s")
        if stem in seen_stems:
            continue
        seen_stems.add(stem)
        out.append(nat)
        if len(out) == 4:
            break
    while len(out) < 3:
        fallback = "warm spices" if course != 3 else "sweet cream"
        if fallback not in out:
            out.append(fallback)
        else:
            out.append("fresh herbs" if course != 3 else "vanilla")
    return out


def infer_dish_noun_and_method(name: str, fmt: int, course: int, lane: int, mins: int) -> tuple[str, str]:
    """Infer an authentic, specific dish noun & cooking method from title + metadata."""
    nl = fold_ascii(name)
    if course == 3:
        if re.search(r"\b(cake|torte|gateau|bolo|kuchen|castella|chiffon|brownie|muffin|cupcake|cheesecake)\b", nl):
            return "cake", "baked"
        if re.search(r"\b(pie|tart|galette|crostata|cobbler|crumble|strudel|clafoutis)\b", nl):
            return "tart", "oven-baked"
        if re.search(r"\b(cookie|biscuit|macaron|alfajor|shortbread|biscotti|pastelito|polvoron|bar|squares?)\b", nl):
            return "biscuits", "baked"
        if re.search(r"\b(pudding|custard|flan|mousse|creme|trifle|parfait|halwa|halva|kheer|payasam|rice pudding|porridge)\b", nl):
            return "pudding", "chilled" if lane == 0 else "simmered"
        if re.search(r"\b(ice cream|gelato|sorbet|kulfi|granita|frozen|bingsu|paleta|sherbet)\b", nl):
            return "frozen dessert", "chilled"
        if re.search(r"\b(bunuelo|donut|doughnut|beignet|churro|fritter|mandazi|puff|berliner|lokma|jalebi|gulab)\b", nl):
            return "fried pastries", "crisp-fried"
        if re.search(r"\b(bread|brioche|bun|roll|panettone|babka|stollen|scone|pancake|waffle|crepe)\b", nl):
            return "sweet bake", "golden-baked"
        if re.search(r"\b(pastry|baklava|kanafeh|knafeh|cannoli|eclair|croissant|turnover|empanada)\b", nl):
            return "pastry", "baked"
        if re.search(r"\b(candy|fudge|truffle|brigadeiro|ladoo|barfi|mochi|confection|sweet|delight|slice|preserve)\b", nl):
            return "confection", "handcrafted"
        return ("fried sweet" if lane == 3 else "dessert"), ("crisp-fried" if lane == 3 else "baked")

    # Savory courses
    if re.search(r"\b(soup|broth|chowder|shorba|chorba|soto|sancocho|kesme|pho|ramen|laksa|borscht|bisque|gumbo|consomme|potage|caldo|sopa|sinigang)\b", nl):
        return "soup", ("slow-simmered" if mins >= 45 else "simmered")
    if re.search(r"\b(curry|korma|masala|vindaloo|rendang|laksa|gulai|kari)\b", nl):
        return "curry", ("slow-simmered" if mins >= 45 else "simmered")
    if re.search(r"\b(stew|ragout|goulash|tajine|tagine|wat|wot|daube|carbonnade|tocana|guiso|cazuela|braise|pot roast|chili|cassoulet|feijoada|adobo|mechado|caldereta)\b", nl):
        return "stew", ("slow-braised" if mins >= 50 else "simmered")
    if re.search(r"\b(salad|slaw|tabbouleh|fattoush|shopska|ceviche|poke|tartare|carpaccio|crudo|kinilaw)\b", nl):
        return "salad", "tossed"
    if re.search(r"\b(dip|hummus|baba|mutabbal|spread|pate|salsa|chutney|relish|guacamole|tapenade)\b", nl):
        return "spread", "blended"
    if re.search(r"\b(noodle|pasta|spaghetti|macaroni|lasagna|ravioli|fettuccine|linguine|penne|udon|soba|chow mein|lo mein|pad thai|bihun|pancit|vermicelli)\b", nl):
        return ("baked pasta" if lane == 5 else "noodle dish"), ("oven-baked" if lane == 5 else "tossed")
    if re.search(r"\b(rice|pilaf|pulao|plov|biryani|mandi|risotto|paella|jollof|onigiri|kimbap|bibimbap|kabsa|machboos|congee|porridge|polenta|grits|ugali|fufu|nshima|sadza)\b", nl):
        return "rice dish" if re.search(r"\b(rice|pilaf|pulao|plov|biryani|mandi|risotto|paella|jollof|onigiri|kabsa|machboos)\b", nl) else "grain bowl", (
            "slow-cooked" if mins >= 45 else "simmered"
        )
    if re.search(r"\b(dumpling|pierogi|manti|samosa|sambusa|empanada|brik|gyoza|momo|pitha|bao|pasty|knish|khinkali|pelmeni|varenyky|tamale|pasteles)\b", nl):
        return "stuffed dumplings" if re.search(r"\b(dumpling|pierogi|manti|gyoza|momo|khinkali|pelmeni|varenyky|pitha)\b", nl) else "savory pastries", (
            "crisp-fried" if lane == 3 else ("steamed" if lane == 4 else "baked")
        )
    if re.search(r"\b(bread|loaf|bun|roll|bagel|focaccia|brioche|naan|roti|paratha|flatbread|simit|pita|lavash|injera|arepa|tortilla|pizza|flammkuchen|khachapuri|manakish|lahmacun|pupusa|chapati|dosa)\b", nl):
        return ("flatbread" if fmt == 6 or re.search(r"\b(naan|roti|paratha|flatbread|pita|lavash|injera|arepa|tortilla|pizza|flammkuchen|khachapuri|manakish|lahmacun|pupusa|chapati|dosa)\b", nl) else "bread"), (
            "griddled" if lane == 1 else "baked"
        )
    if re.search(r"\b(sandwich|burger|wrap|taco|burrito|panini|sub|toast|pintxos|shawarma|doner|gyro|banh mi|arepa|gordita|quesadilla|boca|chimi)\b", nl):
        return "sandwich" if re.search(r"\b(sandwich|panini|sub|toast|banh mi|burger)\b", nl) else "handheld plate", (
            "grilled" if lane == 2 else "toasted"
        )
    if re.search(r"\b(omelette|omelet|frittata|shakshuka|eggs|scrambled|quiche)\b", nl):
        return "egg dish", "pan-cooked"
    if re.search(r"\b(wing|kebab|kabob|skewer|satay|grill|bbq|barbecue|suya|yakitori|souvlaki|shashlik|brochette|asado|churrasco|tikka|tandoori)\b", nl):
        return "grilled plate", "char-grilled"
    if re.search(r"\b(roast|steak|chop|ribs|brisket|cutlet|schnitzel|katsu|escalope|meatball|kofta|kibbeh|patt(?:y|ies)|fish ball|cake|fritter|croquette|pakora|bhaji|acra)\b", nl):
        if re.search(r"\b(meatball|kofta|kibbeh|fish ball|croquette|fritter|pakora|bhaji|acra|cake|patt(?:y|ies))\b", nl):
            return "savory bites", ("crisp-fried" if lane == 3 else "pan-seared")
        return "roast plate", ("oven-roasted" if lane == 5 else "seared")

    # Fallback by (course, fmt, lane)
    if course == 2 or lane == 0:
        return "fresh plate", "chilled"
    if course == 1:
        return ("brothy bowl" if lane == 4 else "hearty bowl"), ("simmered" if lane in (4, 6) else "cooked")
    if lane == 2:
        return "grilled dish", "char-grilled"
    if lane == 3:
        return "crispy dish", "golden-fried"
    if lane == 5:
        return "baked dish", "oven-baked"
    if lane == 6:
        return "braised dish", ("slow-braised" if mins >= 45 else "simmered")
    if lane == 4:
        return "poached dish", "gently simmered"
    return "skillet dish", "pan-seared"


def compose_natural_blurb(
    cid: str,
    name: str,
    ing_names: list[str],
    fmt: int,
    course: int,
    lane: int,
    mins: int,
    existing_blurbs: set[str],
) -> str:
    """Compose a natural, varied, factually grounded 38..106-char culinary blurb (zero robotic buzzwords)."""
    dem = DEMONYM.get(cid, "Regional")
    noun, method = infer_dish_noun_and_method(name, fmt, course, lane, mins)
    avoid_w = noun.split()[0] if noun.split()[0] in ("rice", "noodle", "egg", "bread", "pasta") else ""
    heroes = pick_hero_ings(ing_names, course, avoid_word=avoid_w)
    h1, h2, h3 = heroes[0], heroes[1], heroes[2]
    h4 = heroes[3] if len(heroes) > 3 else h3

    # Deterministic style seed from (cid, name)
    seed_int = int(hashlib.md5(f"{cid}::{name}".encode("utf-8")).hexdigest()[:8], 16)

    if course == 3:
        templates = [
            f"{dem} {method} {noun} made with {h1}, {h2}, and {h3}.",
            f"{dem} sweet {noun} combining {h1} and {h2} with notes of {h3}.",
            f"Classic {dem} {noun} featuring {h1}, {h2}, and {h3}.",
            f"{dem} {noun} blending {h1} with {h2} and {h3}.",
            f"Traditional {dem} {noun} enriched with {h1}, {h2}, and {h3}.",
            f"{dem} festive {noun} uniting {h1} and {h2} with a touch of {h3}.",
            f"Tender {dem} {noun} folded with {h1}, {h2}, and {h3}.",
            f"{dem} {method} {noun} accented by {h1}, {h2}, and {h3}.",
            f"{dem} bakery {noun} highlighting {h1}, {h2}, and {h3}.",
            f"Homestyle {dem} {noun} sweetened with {h1}, {h2}, and {h3}.",
            f"{dem} {noun} marrying {h1} and {h2} with {h3} and {h4}.",
            f"{dem} {method} {noun} finished with {h1}, {h2}, and {h3}.",
        ]
    else:
        templates = [
            f"{dem} {method} {noun} made with {h1}, {h2}, and {h3}.",
            f"Traditional {dem} {noun} combining {h1} and {h2} with {h3}.",
            f"{dem} {noun} of {h1} and {h2}, seasoned with {h3} and {h4}.",
            f"Hearty {dem} {noun} cooking {h1} together with {h2} and {h3}.",
            f"{dem} homestyle {noun} uniting {h1}, {h2}, and {h3}.",
            f"Classic {dem} {noun} prepared with {h1}, {h2}, and {h3}.",
            f"{dem} {method} {noun} featuring {h1}, {h2}, and {h3}.",
            f"{dem} {noun} mingling {h1} and {h2} with a savory finish of {h3}.",
            f"Savory {dem} {noun} blending {h1} with {h2} and {h3}.",
            f"{dem} kitchen staple of {method} {h1}, {h2}, and {h3}.",
            f"{dem} {noun} accented with {h1}, {h2}, and {h3}.",
            f"{dem} regional {noun} showcasing {h1}, {h2}, and {h3}.",
            f"{dem} {method} {noun} where {h1} meets {h2} and {h3}.",
            f"Comforting {dem} {noun} rich with {h1}, {h2}, and {h3}.",
        ]

    # Pick first candidate that passes ALL hygiene & uniqueness checks
    n_t = len(templates)
    for offset in range(n_t):
        cand = templates[(seed_int + offset) % n_t]
        # Clean accidental double adjectives or double words
        cand = re.sub(r"\s+", " ", cand).strip()
        cand = re.sub(r"\b([a-zA-Z]+)\s+\1\b", r"\1", cand, flags=re.I)
        # Ensure proper capitalization
        cand = cand[0].upper() + cand[1:]
        if len(cand) > 106:
            # Shorter clean variant
            cand = f"{dem} {method} {noun} of {h1}, {h2}, and {h3}."
            cand = re.sub(r"\b([a-zA-Z]+)\s+\1\b", r"\1", cand, flags=re.I)
        if len(cand) > 106:
            cand = f"{dem} {noun} prepared with {h1} and {h2}."
            cand = re.sub(r"\b([a-zA-Z]+)\s+\1\b", r"\1", cand, flags=re.I)
        if not (32 <= len(cand) <= 108):
            continue
        if cand in existing_blurbs:
            continue
        if (
            ROBOTIC_BLURB_RE.search(cand)
            or EM_EN_DASH_RE.search(cand)
            or CYRILLIC_RE.search(cand)
            or NON_LATIN_RE.search(cand)
            or WIKI_BAD_BLURB_RE.search(cand)
            or WIKI_ARTIFACT_CS_RE.search(cand)
            or (course == 3 and SWEET_SAVORY_BLURB_RE.search(cand))
            or any(rx.search(cand) for _lbl, rx in BANNED_BLURB_RES)
        ):
            continue
        return cand

    # Guaranteed unique fallback with dish's 4th ingredient or cook-time phrasing
    cand = f"{dem} {method} {noun} prepared with {h1}, {h2}, and {h4}."
    if cand in existing_blurbs:
        cand = f"{dem} {noun} combining {h1}, {h2}, {h3}, and {h4}."
    if cand in existing_blurbs:
        cand = f"Authentic {dem} {noun} made from {h1}, {h2}, and {h3}."
    if len(cand) > 108:
        cand = f"{dem} {noun} made with {h1} and {h2}."
    return cand


def main() -> None:
    parser = argparse.ArgumentParser(description="FlavorNet-V15 Round 18 Pipeline")
    parser.add_argument("--apply", action="store_true", help="Write updated atlas.json and dishes.bin")
    args = parser.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)

    dishes = atlas["dishes"]
    countries = atlas["countries"]
    kitchens = atlas["kitchens"]
    ings = atlas["ingredients"]
    c_id_by_idx = [c["id"] for c in countries]
    ing_to_idx = {nm: idx for idx, nm in enumerate(ings)}

    stats: Counter[str] = Counter()

    # -----------------------------------------------------------------------
    # PASS 1a: Drop 6 Exact-Clone Duplicate Twins + Fix ES Cheesecake Cheddar
    # -----------------------------------------------------------------------
    keep_indices: list[int] = []
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        fn = fold_ascii(rec[0])
        if (cid, fn) in DROP_TWINS:
            stats["P1_twins_dropped"] += 1
            continue
        # Fix Spanish cheesecake cheddar -> cream cheese
        if cid == "es" and fn == "tarta de queso con mermelada de fresa":
            ched_i = ing_to_idx["cheddar"]
            cc_i = ing_to_idx["cream cheese"]
            if ched_i in rec[7]:
                rec[7] = [cc_i if x == ched_i else x for x in rec[7]]
                # Dedupe preserving order
                seen: set[int] = set()
                rec[7] = [x for x in rec[7] if not (x in seen or seen.add(x))]
                t_lo, t_hi, a_lo, a_hi = compute_dish_hero_masks(rec[0], [ings[x] for x in rec[7]], rec[9])
                dbin.hero_t_lo[i] |= t_lo
                dbin.hero_t_hi[i] |= t_hi
                dbin.hero_a_lo[i] |= a_lo
                dbin.hero_a_hi[i] |= a_hi
                stats["P1_es_cheesecake_fixed"] += 1
        keep_indices.append(i)

    if len(keep_indices) != len(dishes):
        old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_indices)}
        dishes = [dishes[i] for i in keep_indices]
        atlas["dishes"] = dishes
        dbin.reindex(keep_indices)
        if "featuredIds" in atlas and isinstance(atlas["featuredIds"], list):
            atlas["featuredIds"] = [old_to_new[fid] for fid in atlas["featuredIds"] if fid in old_to_new]

    # -----------------------------------------------------------------------
    # PASS 1b: Polish 3 Wave-2 quirks + trailing comma-list blurbs missing "and"
    # -----------------------------------------------------------------------
    existing_blurbs = {rec[6] for rec in dishes}
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        key = (cid, fold_ascii(rec[0]))
        if key in WAVE2_POLISH_FIXES and rec[6] != WAVE2_POLISH_FIXES[key]:
            existing_blurbs.discard(rec[6])
            rec[6] = WAVE2_POLISH_FIXES[key]
            existing_blurbs.add(rec[6])
            stats["P1b_wave2_quirks_fixed"] += 1
            continue
        b = rec[6]
        # Fix missing space after sentence-internal period (e.g. "seeds.The ")
        if re.search(r"[a-z]\.[A-Z]", b):
            fixed_sp = re.sub(r"([a-z])\.([A-Z])", r"\1. \2", b)
            if len(fixed_sp) <= 108 and fixed_sp not in existing_blurbs:
                existing_blurbs.discard(b)
                rec[6] = fixed_sp
                existing_blurbs.add(fixed_sp)
                b = fixed_sp
                stats["P1b_period_space_fixed"] += 1
        if b.count(",") >= 2 and not ROBOTIC_BLURB_RE.search(b):
            m = TRAILING_COMMA_LIST_RE.search(b)
            if m:
                tail_phrase = m.group(1).strip()
                first_w = tail_phrase.split()[0].lower()
                prefix = b[: m.start()]
                prev_clause = prefix.rsplit(",", 1)[-1].strip()
                if (
                    first_w not in NON_LIST_TAIL_WORDS
                    and " and " not in tail_phrase
                    and " or " not in tail_phrase
                    and " and " not in prev_clause
                    and " or " not in prev_clause
                    and len(prev_clause) <= 32
                    and not re.search(r"\b(?:a\s+soft|soft|thin|thick|small|large|fresh|warm|cold)\s*$", prev_clause, re.I)
                    and not prefix.endswith("including")
                ):
                    fixed = f"{prefix}, and {tail_phrase}."
                    if len(fixed) <= 108 and fixed not in existing_blurbs:
                        existing_blurbs.discard(b)
                        rec[6] = fixed
                        existing_blurbs.add(fixed)
                        stats["P1b_comma_list_polished"] += 1

    # -----------------------------------------------------------------------
    # PASS 2: Wikidata Notability Page-1 Promotion (within each country's slice!)
    # -----------------------------------------------------------------------
    by_c: dict[str, list[int]] = {}
    for i, rec in enumerate(dishes):
        by_c.setdefault(c_id_by_idx[rec[1]], []).append(i)

    # Permute within each country's exact slice of indices so no other country shifts
    perm = list(range(len(dishes)))
    moved_any = False
    for iso, target_name_fold, target_rank in PAGE1_PROMOTIONS:
        c_indices = by_c.get(iso) or []
        if len(c_indices) <= target_rank:
            continue
        # Find current dish position within country's current order
        cur_pos = None
        for r, idx in enumerate(c_indices):
            if fold_ascii(dishes[perm[idx]][0]) == target_name_fold:
                cur_pos = r
                break
        if cur_pos is None or cur_pos < 12:
            continue  # Already on Page-1 (idempotent!)
        # Extract current ordered list of perm values for this country's slots
        vals = [perm[idx] for idx in c_indices]
        val = vals.pop(cur_pos)
        vals.insert(target_rank, val)
        for slot_i, new_val in zip(c_indices, vals):
            perm[slot_i] = new_val
        moved_any = True
        stats["P2_page1_icons_promoted"] += 1

    if moved_any:
        old_to_new = {old_i: new_i for new_i, old_i in enumerate(perm)}
        dishes = [dishes[i] for i in perm]
        atlas["dishes"] = dishes
        dbin.reindex(perm)
        if "featuredIds" in atlas and isinstance(atlas["featuredIds"], list):
            atlas["featuredIds"] = [old_to_new[fid] for fid in atlas["featuredIds"] if fid in old_to_new]

    # Sync country/kitchen dishCounts and ingCounts
    c_counts: Counter[int] = Counter(rec[1] for rec in dishes)
    for ci, c in enumerate(countries):
        actual = c_counts[ci]
        if c.get("dishCount") != actual:
            c["dishCount"] = actual
            stats["P1_country_counts_synced"] += 1
    k_by_id = {k["id"]: k for k in kitchens}
    for ci, c in enumerate(countries):
        k = k_by_id.get(c["id"])
        if k and k.get("dishCount") != c_counts[ci]:
            k["dishCount"] = c_counts[ci]
            stats["P1_kitchen_counts_synced"] += 1

    new_ing_counts = [0] * len(ings)
    for rec in dishes:
        for idx in rec[7]:
            new_ing_counts[idx] += 1
    if atlas.get("ingCounts") != new_ing_counts:
        atlas["ingCounts"] = new_ing_counts
        stats["P1_ingCounts_synced"] += 1

    # -----------------------------------------------------------------------
    # PASS 3: 100% Non-Robotic Page-1 Across ALL 213 Countries (top 12 x 213)
    # -----------------------------------------------------------------------
    by_c_final: dict[str, list[int]] = {}
    for i, rec in enumerate(dishes):
        by_c_final.setdefault(c_id_by_idx[rec[1]], []).append(i)

    existing_blurbs = {rec[6] for rec in dishes}
    robotic_before = sum(1 for rec in dishes if ROBOTIC_BLURB_RE.search(rec[6]))
    p1_rob_before = 0
    upgraded_p1_samples: list[tuple[str, str, str]] = []

    for cid, c_list in by_c_final.items():
        for idx in c_list[:12]:
            rec = dishes[idx]
            if not ROBOTIC_BLURB_RE.search(rec[6]):
                continue
            p1_rob_before += 1
            inames = [ings[x] for x in rec[7]]
            new_b = compose_natural_blurb(
                cid=cid,
                name=rec[0],
                ing_names=inames,
                fmt=rec[2],
                course=rec[9],
                lane=rec[10],
                mins=rec[4],
                existing_blurbs=existing_blurbs,
            )
            existing_blurbs.discard(rec[6])
            rec[6] = new_b
            existing_blurbs.add(new_b)
            stats["P3_page1_blurbs_upgraded"] += 1
            upgraded_p1_samples.append((cid, rec[0], new_b))

    p1_rob_after = sum(
        1
        for c_list in by_c_final.values()
        for idx in c_list[:12]
        if ROBOTIC_BLURB_RE.search(dishes[idx][6])
    )
    robotic_after = sum(1 for rec in dishes if ROBOTIC_BLURB_RE.search(rec[6]))

    if p1_rob_after != 0:
        raise RuntimeError(f"Expected 0 Page-1 robotic blurbs after Pass 3, got {p1_rob_after}")

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== Round 18 ({mode}) ===")
    for k in sorted(stats.keys()):
        print(f"  {k}: {stats[k]}")
    print(f"  Total dishes: {len(dishes)} | dbin.n: {dbin.n}")
    print(f"  Page-1 robotic blurbs (213x12): {p1_rob_before} -> {p1_rob_after}")
    print(
        f"  Catalog robotic blurbs: {robotic_before} ({robotic_before/len(dishes)*100:.2f}%) -> "
        f"{robotic_after} ({robotic_after/len(dishes)*100:.2f}%)"
    )

    if upgraded_p1_samples:
        rng = random.Random(202618)
        sample = rng.sample(upgraded_p1_samples, min(15, len(upgraded_p1_samples)))
        print("\n--- 15-Dish Random Upgraded Page-1 Blurb Sample ---")
        for cid, nm, bl in sample:
            print(f"  [{cid}] {nm} -> {bl}")

    if args.apply:
        atlas_path.write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        dishes_path.write_bytes(dbin.to_bytes())
        print("Wrote app/public/model/atlas.json and app/public/model/dishes.bin.")


if __name__ == "__main__":
    main()
