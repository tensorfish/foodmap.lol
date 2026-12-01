"""
foodmap.lol V9 — Self-Contained, Authenticity-First Hyperregional Corpus Builder.

Zero legacy imports. Reads `WORLD_HIERARCHY_V9.json` + all raw recipe corpora
(including `scraped_v9_west.jsonl` & `scraped_v9_east.jsonl`, V8..V4 scrapes,
HF multilingual corpora, regional JSON-LD blogs, and 2.14M corbt shards) and
builds:
  - processed_v9/train_data_v9.npz  (CSR 1088-d struct + int8 256-d UTF-8 char-hash +
                                     leaf/country/continent/archetype/flavor/cook labels +
                                     title-disjoint 5% held-out validation split +
                                     catalog archetype & hyperregional specificity arrays)
  - processed_v9/vocab_v9.json
  - processed_v9/catalog_v9.json
  - processed_v9/leaves_v9.json
"""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import html
import json
import math
import multiprocessing as mp
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import audit_atlas as AUDIT
import multilingual_vocab as MV
import origin_hygiene_rules as OHR
import taxonomy as T

BASE_DIR = Path(__file__).resolve().parent
MAIN_REPO_ML = Path(os.environ.get("FOODMAP_ML_DATA_DIR", "/Users/k/Development/tensorfish/foodmap.lol/ml"))

# ---------------------------------------------------------------------------
# 0. Data Directory Resolution (works seamlessly in git worktrees & main repo)
# ---------------------------------------------------------------------------

def _pick_existing(rel: str) -> Path:
    for root in (BASE_DIR, MAIN_REPO_ML):
        p = root / rel
        if p.exists():
            return p
    return BASE_DIR / rel


RAW_DIR = _pick_existing("raw")
CORBT_DIR = RAW_DIR / "corbt"
RAW_V3_HF = _pick_existing("raw_v3/hf")
RAW_V3_WEB = _pick_existing("raw_v3/web")
RAW_V5_HF = _pick_existing("raw_v5/hf")
HIER_PATH = _pick_existing("WORLD_HIERARCHY_V9.json")
if not HIER_PATH.exists():
    HIER_PATH = _pick_existing("WORLD_HIERARCHY_V8.json")
ANCHORS_PATH = _pick_existing("curated_anchors.json")
OUT_DIR = BASE_DIR / "processed_v9"

# ---------------------------------------------------------------------------
# 1. Strict Title & Authenticity Rules
# ---------------------------------------------------------------------------

DRINK_REJECT_RE = re.compile(
    r"\b(cocktail|martini|margarita|mojito|daiquiri|negroni|spritz|sangria|smoothie|milkshake|"
    r"lemonade|iced tea|latte|cappuccino|espresso tonic|punch|eggnog|hot chocolate|cider|"
    r"mimosa|bellini|bloody mary|whiskey sour|old fashioned|manhattan|cosmopolitan|gin and tonic|"
    r"mai tai|pina colada|paloma|michelada|agua fresca|lassi|chai tea|mulled wine|syrup|"
    r"simple syrup|infused vodka|liqueur|boozy)\b",
    re.IGNORECASE,
)

JUNK_TITLE_RE = re.compile(
    r"(?:http|www\.|@|!|\?|®|™|^\d+\s|cake mix|box mix|campbell|velveeta|cool whip|jell-o|"
    r"bisquick|oreo|doritos|cheetos|spam|kraft|lipton|pillsbury|betty crocker|ranch packet|"
    r"taco seasoning packet|instant pot|crock ?pot|slow cooker|air fryer|diet|weight watchers|"
    r"ww\b|zero point|points|baby food|dog treat|cat treat|playdough|scrub|soap|copycat|"
    r"low[- ]carb|keto|ww |supreme\b|casserole$|dressing mix|salad dressing|\byet$|\bjam$|ramjam)",
    re.IGNORECASE,
)

CATALOG_SPAM_ING_RE = re.compile(
    r"(?:cream of (?:mushroom|chicken|celery|broccoli)|velveeta|cool whip|miracle whip|bisquick|"
    r"cake mix|pudding mix|jell-?o|stove top|tater tot|cheez whiz|condensed .* soup|margarine|"
    r"oleo|crisco|shortening|ranch dressing mix|onion soup mix|crescent roll|pie filling|"
    r"canned biscuit|marshmallow)",
    re.IGNORECASE,
)

V9_BANNED_TITLE_RE = re.compile(
    AUDIT.SEVERE_CLICKBAIT_RE.pattern
    + "|" + AUDIT.DIET_BUZZWORD_RE.pattern
    + "|" + AUDIT.APPLIANCE_SHORTCUT_RE.pattern
    + r"|\b(mom'?s|mom s|mama'?s|dad'?s|grandma'?s|grandpa'?s|nana'?s|grammy'?s|my way|my favorite|our favorite|mrs\.?|mr\.?|"
    + r"diy|drool[- ]?worthy|trendy|viral|internet[- ]famous|mouth[- ]watering|finger[- ]licking|must[- ]try)\b",
    re.IGNORECASE,
)

SPICE_ONLY_RE = re.compile(r"\b(spice|seasoning|rub|blend|powder|mix|paste|dressing|marinade)$", re.IGNORECASE)
LEADING_FILLER_STRIP_RE = re.compile(
    r"^(?:the\s+)?(?:easy|simple|quick|best\s+ever|best|authentic|traditional|classic|homemade|original|real|favorite)\s+",
    re.IGNORECASE,
)
STRIP_PREFIX_RE = re.compile(
    r"^(?:how to make|recipe for|authentic|traditional|homemade|classic|easy|quick|simple|the best|best ever|best|ultimate|perfect|delicious|amazing)\s+",
    re.IGNORECASE,
)
STRIP_SUFFIX_RE = re.compile(r"\s*(?:\([^)]*\)|\[[^\]]*\]|\|\s*.*$|-\s*recipe$|recipe\s*$)", re.IGNORECASE)
POSSESSIVE_PERSON_RE = re.compile(
    r"^(?:my\s+|our\s+)?(?:mom'?s|mama'?s|grandma'?s|nana'?s|dad'?s|aunt\s+\w+'?s|uncle\s+\w+'?s)\s+",
    re.IGNORECASE,
)
SINGLE_WORD_JUNK = {"recipe", "dinner", "lunch", "breakfast", "snack", "food", "dish", "meal", "sauce", "soup", "salad"}

PIZZA_TITLE_RE = re.compile(r"\bpizza\b", re.IGNORECASE)
PIZZA_ALLOWED_COUNTRIES = {"it", "us", "ar", "br", "ca", "au", "gb"}
ANGLO_COUNTRIES = {"us", "gb", "ca", "au", "nz", "ie"}

DROPPED_NOISY_SOURCES = {
    "web6_low_carb_africa", "web6_best_recipes_au", "web6_bake_play_smile_au",
    "web6_simply_delicious_za", "web6_let_the_baking_begin_ru", "web8_let_the_baking_begin",
    "low_carb_africa", "best_recipes_au", "bake_play_smile_au",
    "simply_delicious_za", "let_the_baking_begin_ru", "let_the_baking_begin",
}

ENCYCLOPEDIC_SOURCES = {
    "web7_196_flavors", "web7_international_cuisine", "web7_global_table_adventure",
    "web7_curious_cuisiniere", "web7_foreign_fork", "web7_taras_multicultural_table",
    "web7_a_kitchen_hoors_adventures", "web7_daring_gourmet", "web7_tasteatlas",
    "web7_travel_food_atlas", "web7_global_kitchen_travels", "web7_cooking_the_globe",
    "web7_where_is_my_spoon", "web7_mission_food", "wikibooks_v7", "wikibooks_v6",
    "wikibooks_v5", "wikibooks_v4", "wikibooks_parsed", "web5_curious_cuisiniere",
    "web6_curious_cuisiniere_global", "web5_196_flavors", "web5_daring_gourmet",
    "web5_foreign_fork", "worldcuisines",
}

SHORT_NATIVE_ALLOWLIST = {"pho", "dal", "ube"}

POISON_KEYWORDS: Set[str] = set(AUDIT.TOO_GENERIC_KW) | set(OHR.POISON_KEYWORDS_EXTRA) | {
    "non", "api", "pap", "pom", "oka", "umu", "eru", "zyr", "rio", "goa", "hue",
    "pei", "uae", "usa", "png", "uk", "tea", "pie", "bun", "ham", "cod", "yam",
    "fig", "rum", "gin", "ale", "oat", "rye", "pea", "nut", "dip", "jam", "egg",
    "wings", "ribs", "steak", "chops", "pizza", "taco", "burrito", "hot dog", "chili",
    "grits", "okra", "crab", "clams", "oysters", "trout", "bison", "venison", "caviar",
    "pretzel", "fudge", "cherry pie", "peach cobbler", "coleslaw", "pulled pork",
    "brisket", "shawarma", "bratwurst", "cheese curds", "cobb salad", "french dip",
    "barbecue", "bbq", "smoked", "roasted", "southern", "northern", "eastern", "western",
    "midwest", "pacific", "atlantic", "mountain", "valley", "desert", "coastal", "lake",
    "river", "ring", "south", "north", "central", "far east", "baltic", "siberian",
    "cossack", "pomor", "golden", "silver", "wild rice", "green chili", "red rice",
    "potato pie", "fish pie", "meat pie", "tomato pie", "chicken pie", "pork steak",
    "gingerbread", "marzipan", "rye bread", "sour cherry", "cloudberry", "huckleberry",
    "pine nut", "pine nuts", "scallop", "scallops", "sea urchin", "burdock", "bracken", "buckthorn",
    "rice and beans", "beans and rice", "chicken soup", "beef stew", "fish soup",
    "fish stew", "roast chicken", "roast beef", "roast pork", "grilled fish",
    "grilled chicken", "fried fish", "fried chicken", "fried plantain", "plantain",
    "chocolate", "vanilla", "caramel", "lemon", "lime", "orange", "honey",
    "butter", "cream", "milk", "sugar", "flour", "eggs", "bacon", "crispy",
    "creamy", "cheesy", "grilled", "braised", "stewed", "steamed", "boiled",
    "poached", "stuffed", "glazed", "marinated", "baked fish", "pork ribs", "beef ribs",
    "lamb chops", "pork chops", "fish cakes", "crab cakes", "cornbread", "flatbread",
    "bread pudding", "rice pudding", "apple pie", "cheesecake", "shortbread", "ice cream",
    "sorbet", "smoothie", "lemonade", "punch", "cocktail", "roast duck", "roast goose",
    "chicken stew", "lamb stew", "goat stew", "vegetable soup", "lentil soup", "bean soup",
    "tomato soup", "pumpkin soup", "potato soup", "squash soup", "mushroom soup", "noodle soup",
    "pepper soup", "peanut soup", "peanut stew", "okra soup", "clam chowder", "lobster roll",
    "salmon chowder", "smoked salmon", "roast turkey", "shepherd", "hunter", "fisherman",
    "peasant", "farmhouse", "country", "marron",
    # Homograph keywords (ambiguous English words that cause false region matches)
    "chile", "turkey", "brussels", "lima", "jersey", "java", "jordan", "guinea", "masa", "caesar", "dutch oven",
} | OHR.POISON_KEYWORDS_EXTRA

EXPLICIT_KEEP_KW: Set[str] = {
    "philly cheesesteak", "cheesesteak", "scrapple", "shoofly pie", "philadelphia", "pennsylvania dutch",
    "maryland crab cakes", "old bay", "pit beef", "smith island cake", "baltimore", "chesapeake",
    "buffalo wings", "buffalo chicken", "beef on weck", "garbage plate", "utica greens", "chicken riggies",
    "shrimp and grits", "she-crab soup", "she crab soup", "frogmore stew", "lowcountry boil", "hoppin john", "charleston", "lowcountry",
    "carolina pulled pork", "lexington barbecue", "mustard bbq", "hushpuppies", "north carolina", "south carolina",
    "cubano sandwich", "cuban sandwich", "key lime pie", "stone crab", "conch fritters", "vaca frita", "medianoche", "miami",
    "detroit-style pizza", "detroit pizza", "coney dog", "michigan pasty", "detroit", "michigan",
    "burnt ends", "kansas city ribs", "toasted ravioli", "gooey butter cake", "st louis", "kansas city",
    "cincinnati chili", "goetta", "kentucky hot brown", "hot brown", "pepperoni roll", "cincinnati", "kentucky",
    "juicy lucy", "jucy lucy", "tater tot hotdish", "hotdish", "wild rice soup", "fried cheese curds", "wisconsin", "minnesota",
    "hatch green chile", "green chile stew", "carne adovada", "navajo frybread", "frybread", "posole rojo", "new mexico", "arizona",
    "cioppino", "mission burrito", "dungeness crab", "san francisco",
    "french dip", "santa maria tri-tip", "tri-tip", "baja fish tacos", "los angeles",
    "colorado green chili", "rocky mountain trout", "bison burger", "funeral potatoes", "colorado", "montana", "utah",
    "kalitki", "karelian", "lohikeitto", "rybnik", "pozharsky", "tula pryanik", "pryanik", "pastila", "suzdal",
    "don ukha", "kuban borscht", "kulesh", "astrakhan", "sturgeon ukha", "berigi", "kalmyk", "bortsoki",
    "bashkir", "elesh", "vak-balesh", "gubadiya", "chak-chak", "altai", "tuvan", "tuva", "boortsog",
    "konigsberger klopse", "kaliningrad", "pelamida", "stroganina", "sakhalin", "kuksi", "morkovcha",
    "machboos", "majboos", "mutabbaq samak", "gers ogaily", "ambuyat", "nasi katok", "kelupis",
}

EXTRA_COUNTRY_ALIASES: Dict[str, str] = {
    "indian": "in", "pakistani": "pk", "bangladeshi": "bd", "sri lankan": "lk", "nepali": "np",
    "nepalese": "np", "bhutanese": "bt", "afghan": "af", "chinese": "cn", "taiwanese": "tw",
    "hong kong": "hk", "cantonese": "hk", "macanese": "mo", "macau": "mo",
    "mongolian": "mn", "japanese": "jp", "korean": "kr", "north korean": "kp",
    "malaysian": "my", "peranakan": "my", "nyonya": "my", "singaporean": "sg", "bruneian": "bn",
    "indonesian": "id", "thai": "th", "vietnamese": "vn", "filipino": "ph", "cambodian": "kh",
    "khmer": "kh", "lao": "la", "laotian": "la", "burmese": "mm", "timorese": "tl", "east timor": "tl",
    "maldivian": "mv", "kazakh": "kz", "uzbek": "uz", "kyrgyz": "kg", "tajik": "tj", "turkmen": "tm",
    "turkish": "tr", "persian": "ir", "iranian": "ir", "iraqi": "iq", "lebanese": "lb", "syrian": "sy",
    "jordanian": "jo", "palestinian": "ps", "israeli": "il", "saudi": "sa", "emirati": "ae",
    "yemeni": "ye", "omani": "om", "kuwaiti": "kw", "qatari": "qa", "bahraini": "bh",
    "italian": "it", "french": "fr", "spanish": "es", "esp": "es", "españa": "es", "portuguese": "pt",
    "greek": "gr", "cypriot": "cy", "maltese": "mt", "british": "gb", "english": "gb", "scottish": "gb",
    "welsh": "gb", "irish": "ie", "german": "de", "austrian": "at", "swiss": "ch", "dutch": "nl",
    "belgian": "be", "swedish": "se", "danish": "dk", "norwegian": "no", "finnish": "fi",
    "icelandic": "is", "faroese": "fo", "faroe": "fo", "greenlandic": "gl", "greenland": "gl",
    "nordic": "se", "scandinavian": "se", "russian": "ru", "ukrainian": "ua", "belarusian": "by",
    "polish": "pl", "lithuanian": "lt", "latvian": "lv", "estonian": "ee", "czech": "cz",
    "slovak": "sk", "hungarian": "hu", "romanian": "ro", "bulgarian": "bg", "serbian": "rs",
    "croatian": "hr", "bosnian": "ba", "albanian": "al", "georgian": "ge", "armenian": "am",
    "azerbaijani": "az", "nigerian": "ng", "ghanaian": "gh", "senegalese": "sn", "ivorian": "ci",
    "malian": "ml", "cameroonian": "cm", "congolese": "cd", "ethiopian": "et", "eritrean": "er",
    "kenyan": "ke", "tanzanian": "tz", "swahili": "tz", "zanzibari": "tz", "ugandan": "ug",
    "somali": "so", "sudanese": "sd", "south african": "za", "cape malay": "za", "zimbabwean": "zw",
    "mozambican": "mz", "angolan": "ao", "malagasy": "mg", "mauritian": "mu", "reunionese": "re",
    "namibian": "na", "botswanan": "bw", "zambian": "zm", "malawian": "mw", "rwandan": "rw",
    "burundian": "bi", "djiboutian": "dj", "comorian": "km", "seychellois": "sc", "gabonese": "ga",
    "chadian": "td", "nigerien": "ne", "mauritanian": "mr", "burkinabe": "bf", "beninese": "bj",
    "togolese": "tg", "moroccan": "ma", "algerian": "dz", "tunisian": "tn", "libyan": "ly", "egyptian": "eg",
    "american": "us", "cajun": "us", "creole": "us", "southern-united-states": "us", "tex-mex": "us",
    "southwestern-united-states": "us", "hawaiian": "us", "pacific-northwest": "us", "californian": "us",
    "midwestern": "us", "new england": "us", "canadian": "ca", "quebec": "ca", "quebecois": "ca",
    "mexican": "mx", "mex": "mx", "méxico": "mx", "guatemalan": "gt", "gtm": "gt", "belizean": "bz",
    "salvadoran": "sv", "slv": "sv", "honduran": "hn", "nicaraguan": "ni", "costa rican": "cr",
    "cri": "cr", "panamanian": "pa", "cuban": "cu", "cub": "cu", "jamaican": "jm", "puerto rican": "pr",
    "dominican": "do", "trinidadian": "tt", "haitian": "ht", "bahamian": "bs", "barbadian": "bb",
    "bajan": "bb", "grenadian": "gd", "martinican": "mq", "guadeloupean": "gp", "aruban": "aw",
    "curacaoan": "cw", "bermudian": "bm", "caymanian": "ky",
    "brazilian": "br", "bra": "br", "argentinian": "ar", "argentine": "ar", "arg": "ar",
    "uruguayan": "uy", "ury": "uy", "chilean": "cl", "chl": "cl", "peruvian": "pe", "per": "pe",
    "perú": "pe", "bolivian": "bo", "bol": "bo", "ecuadorian": "ec", "ecu": "ec", "colombian": "co",
    "col": "co", "venezuelan": "ve", "ven": "ve", "paraguayan": "py", "pry": "py",
    "guyanese": "gy", "surinamese": "sr", "australian": "au", "aussie": "au",
    "new zealand": "nz", "kiwi": "nz", "fijian": "fj", "samoan": "ws", "tongan": "to",
    "vanuatuan": "vu", "tahitian": "pf", "polynesian": "pf", "guamanian": "gu", "chamorro": "gu",
    "papua new guinean": "pg",
}

# ---------------------------------------------------------------------------
# 2. Load Hierarchy & Build Poison-Filtered Hyperregional Indexes
# ---------------------------------------------------------------------------

HIER = json.loads(HIER_PATH.read_text(encoding="utf-8"))
CONTINENTS: List[Dict] = HIER["continents"]
CONT_IDS: List[str] = [c["id"] for c in CONTINENTS]
CONT_ID_TO_IDX: Dict[str, int] = {cid: i for i, cid in enumerate(CONT_IDS)}

COUNTRIES: List[Dict] = HIER["countries"]
COUNTRY_BY_ID: Dict[str, Dict] = {c["id"]: c for c in COUNTRIES}
COUNTRY_ID_TO_IDX: Dict[str, int] = {c["id"]: i for i, c in enumerate(COUNTRIES)}

LEAVES: List[Dict] = []
for r in HIER["regions"]:
    pc = COUNTRY_BY_ID[r["parentCountryId"]]
    LEAVES.append({
        "id": r["id"],
        "name": r["name"],
        "shortName": r["shortName"],
        "city": r.get("city") or r["name"],
        "lat": r["lat"],
        "lon": r["lon"],
        "countryId": pc["id"],
        "countryName": pc["name"],
        "iso2": pc["iso2"],
        "flag": pc["flag"],
        "continent": pc["continent"],
        "tier": "region",
        "prominence": r.get("prominence", pc.get("prominence", 3)),
        "keywords": list(dict.fromkeys((r.get("keywords") or []) + (r.get("iconicDishes") or []))),
        "signatureIngredients": r.get("signatureIngredients") or [],
        "iconicDishes": r.get("iconicDishes") or [],
    })

for c in COUNTRIES:
    if not c.get("childIds"):
        LEAVES.append({
            "id": c["id"],
            "name": c["name"],
            "shortName": c["shortName"],
            "city": c.get("city") or c["name"],
            "lat": c["lat"],
            "lon": c["lon"],
            "countryId": c["id"],
            "countryName": c["name"],
            "iso2": c["iso2"],
            "flag": c["flag"],
            "continent": c["continent"],
            "tier": "country",
            "prominence": c.get("prominence", 3),
            "keywords": list(dict.fromkeys((c.get("keywords") or []) + (c.get("iconicDishes") or []))),
            "signatureIngredients": c.get("signatureIngredients") or [],
            "iconicDishes": c.get("iconicDishes") or [],
        })

N_LEAVES = len(LEAVES)
N_COUNTRIES = len(COUNTRIES)
LEAF_ID_TO_IDX: Dict[str, int] = {lf["id"]: i for i, lf in enumerate(LEAVES)}
LEAF_CONT_IDX: List[int] = [CONT_ID_TO_IDX[lf["continent"]] for lf in LEAVES]
LEAF_COUNTRY_ID: List[str] = [lf["countryId"] for lf in LEAVES]
LEAF_COUNTRY_IDX: List[int] = [COUNTRY_ID_TO_IDX[lf["countryId"]] for lf in LEAVES]

COUNTRY_TO_LEAF_IDXS: Dict[str, List[int]] = collections.defaultdict(list)
for _i, _lf in enumerate(LEAVES):
    COUNTRY_TO_LEAF_IDXS[_lf["countryId"]].append(_i)

# Frontier / specialized sub-regions that require explicit sub-regional title/meta/url match (never generic country spillover!)
STRICT_CITY_SUBREGIONS: Set[str] = {
    "us_alaska", "us_philadelphia_pa", "us_chesapeake_baltimore", "us_buffalo_upstate_ny",
    "us_lowcountry_charleston", "us_carolinas_bbq", "us_miami_florida", "us_detroit_michigan",
    "us_st_louis_kc", "us_cincinnati_appalachia", "us_minnesota_wisconsin",
    "us_new_mexico_arizona", "us_san_francisco_norcal", "us_los_angeles_socal", "us_mountain_west",
    "ru_ural_west_siberia", "ru_central_siberia", "ru_yakutia_sakha", "ru_kamchatka_chukotka",
    "ru_primorye_far_east", "ru_karelia_pomor", "ru_golden_ring_tula", "ru_don_kuban_south",
    "ru_astrakhan_kalmykia", "ru_bashkortostan", "ru_altai_tuva", "ru_kaliningrad_baltic",
    "ru_sakhalin_kurils", "ca_yukon_nwt", "ca_nunavut_arctic", "cn_tibet", "cn_xinjiang",
    "cn_inner_mongolia", "cn_manchuria_harbin", "id_sulawesi_maluku", "es_canary_islands",
    "pt_azores_madeira", "br_amazonas_manaus", "br_pantanal_centro_oeste", "ar_norte_salta",
    "ar_tierra_del_fuego", "au_perth_wa", "au_darwin_nt", "au_adelaide_sa", "au_red_centre_outback",
    "ng_north_hausa",
}

_WORD_TOK_RE = re.compile(r"[a-z0-9'-]+")
_LATIN_KW_NORM: Dict[str, List[int]] = collections.defaultdict(list)
_NONLATIN_BY_FIRST: Dict[str, List[Tuple[str, List[int]]]] = collections.defaultdict(list)
_NONLATIN_KW_TO_LEAVES: Dict[str, List[int]] = collections.defaultdict(list)
_LEAF_DISTINCT_SIG_INGS: List[Set[str]] = []
_LEAF_OWN_COUNTRY_TOKENS: Dict[str, Set[str]] = collections.defaultdict(set)
_LEAF_NATIVE_KW_REGEX: List[re.Pattern] = []

_COUNTRY_NAME_TO_ID: Dict[str, str] = {}
for c in COUNTRIES:
    cid = c["id"]
    _COUNTRY_NAME_TO_ID[c["name"].lower()] = cid
    _COUNTRY_NAME_TO_ID[c["shortName"].lower()] = cid
    slug = re.sub(r"[^a-z0-9]+", "-", c["name"].lower()).strip("-")
    if len(slug) >= 4:
        _COUNTRY_NAME_TO_ID[slug] = cid
for alias, cid in EXTRA_COUNTRY_ALIASES.items():
    if cid in COUNTRY_BY_ID:
        _COUNTRY_NAME_TO_ID[alias] = cid

_GENERIC_DIR_WORDS = {
    "northeast", "northwest", "southeast", "southwest",
    "northeastern", "northwestern", "southeastern", "southwestern",
    "northern", "southern", "eastern", "western", "central", "coastal",
    "mountain", "island", "islands", "highlands", "lowlands", "plains",
    "interior", "valley", "desert", "river", "delta", "north", "south", "east", "west",
}

for _i, _lf in enumerate(LEAVES):
    cid = _lf["countryId"]
    for part in re.split(r"[\s/,&()-]+", f"{_lf['countryName']} {_lf['name']} {_lf['city']}".lower()):
        if (
            len(part) >= 4
            and part not in POISON_KEYWORDS
            and part not in AUDIT.TOO_GENERIC_KW
            and part not in _GENERIC_DIR_WORDS
            and part not in OHR.HOMOGRAPH_NO_EXEMPT_TOKENS
        ):
            _LEAF_OWN_COUNTRY_TOKENS[cid].add(part)

    sig_set: Set[str] = set()
    for s in _lf["signatureIngredients"]:
        cs = MV.canonicalize_ingredient_v6(str(s)) or str(s).lower()
        if cs and cs not in AUDIT.GENERIC_PANTRY_INGS:
            sig_set.add(cs)
    _LEAF_DISTINCT_SIG_INGS.append(sig_set)

    leaf_kws_clean: Set[str] = set()
    raw_kws = list(_lf["keywords"]) + [_lf["countryName"], _lf["name"], _lf["city"]]
    for kw in raw_kws:
        k = str(kw).strip().lower()
        if not k:
            continue
        if any(ord(ch) > 127 for ch in k):
            if len(k) >= 2:
                _NONLATIN_KW_TO_LEAVES[k].append(_i)
            continue
        norm = " ".join(_WORD_TOK_RE.findall(k))
        if not norm:
            continue
        if norm not in EXPLICIT_KEEP_KW:
            if norm in POISON_KEYWORDS:
                continue
            if len(norm) < 4 and norm not in SHORT_NATIVE_ALLOWLIST:
                continue
            toks = norm.split()
            if len(toks) == 2 and toks[0] in POISON_KEYWORDS and toks[1] in POISON_KEYWORDS:
                continue
        if _i not in _LATIN_KW_NORM[norm]:
            _LATIN_KW_NORM[norm].append(_i)
        if len(norm) >= 4 and norm not in AUDIT.TOO_GENERIC_KW:
            leaf_kws_clean.add(norm)

    if leaf_kws_clean:
        pat = "|".join(re.escape(w) for w in sorted(leaf_kws_clean, key=len, reverse=True))
        _LEAF_NATIVE_KW_REGEX.append(re.compile(rf"(?<!\w)(?:{pat})(?!\w)", re.IGNORECASE))
    else:
        _LEAF_NATIVE_KW_REGEX.append(re.compile(r"$^"))

for _kw, _lidxs in _NONLATIN_KW_TO_LEAVES.items():
    _NONLATIN_BY_FIRST[_kw[0]].append((_kw, _lidxs))

# ---------------------------------------------------------------------------
# 3. Title Cleaning, Blurb Generation, Cook-Time & Classification Helpers
# ---------------------------------------------------------------------------

def norm_title_key(title: str) -> str:
    ck = OHR.canonical_dedup_key(title, strip_demonyms=False)
    if ck:
        return ck
    s = re.sub(r"[^a-z0-9\s]", "", OHR.fold_accents(title).lower())
    s = re.sub(r"\b(with|and|in|a|the|of|style|de|al|la|el|con|au|aux|alla)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0370-\u03FF\u0400-\u052F\u0530-\u058F\u0590-\u05FF\u0600-\u06FF\u0700-\u07BF"
    r"\u0750-\u077F\u08A0-\u08FF\u0900-\u0DFF\u0E00-\u109F\u10A0-\u10FF\u1100-\u11FF"
    r"\u1200-\u139F\u1780-\u17FF\u2D00-\u2D2F\u3040-\u30FF\u3130-\u318F\u31F0-\u31FF"
    r"\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF\uFB50-\uFDFF\uFE70-\uFEFF]"
)
_CTRL_ZW_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)


_MOJIBAKE_RE = re.compile(r"(?:â(?:€|™|\s+[a-zA-Z]\b)|Ã[\x80-\xbf]|Â\xa0)")
_BLURB_ARTIFACT_RE = re.compile(
    r"(?:\[\s*['\"]|['\"]\s*\]|\bthumb(?:nail)?\||\[\[|\]\]|\{\{|"
    r",\s*/\d|,\s*(?:g|kg|ml|tbsp|tsp)\s*[,.]|"
    r"\b\d+\s*(?:small|large|medium)\s+section|"
    r"&(?:#\d+|#x[0-9a-f]+|[a-z]{2,8});)",
    re.IGNORECASE,
)


def _sanitize_ascii_dashes_and_ctrl(text: str) -> str:
    if not text:
        return ""
    s = html.unescape(html.unescape(str(text)))
    s = s.replace("\xa0", " ")
    s = (
        s.replace("â€™", "'")
        .replace("â€˜", "'")
        .replace("â€œ", '"')
        .replace("â€\x9d", '"')
        .replace("â€”", ", ")
        .replace("â€“", "-")
        .replace("Â ", " ")
    )
    s = _HTML_TAG_RE.sub(" ", s)
    s = _CTRL_ZW_RE.sub("", s)
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"\s*[—–]\s*", ", ", s)
    return re.sub(r"\s+", " ", s).strip()


def _is_latin_char(ch: str) -> bool:
    cp = ord(ch)
    return (32 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF) or ch in "’‘'\"&®™·°"


_TRAIL_AUTHOR_RE = re.compile(r",?\s+\bby\s+[A-Za-z0-9_.'-]+(?:\s+[A-Za-z0-9_.'-]+){0,3}\s*$", re.I)
_RECIPE_TAIL_RE = re.compile(r"\s+\brecipes?\b(?:\s*[-–—:|].*|\s+(?:for|from|with|by)\b.*|\s+[a-z][a-z0-9_.-]{2,}(?:\s+[a-z][a-z0-9_.-]{2,})?)?\s*$", re.I)
_ROMAN_SUFFIX_RE = re.compile(r"\s+(?:version\s+)?(?:XII|XI|IX|VIII|VII|VI|IV|III|II|I|V|X|#\d+)\s*$", re.I)
_SERVING_TAIL_RE = re.compile(r"\s+(?:for\s+(?:two|2|one|1|a\s+crowd|kids|beginners)|from\s+scratch|on\s+the\s+stove\s*top|deluxe)\s*$", re.I)
_WEIRD_CAMEL_RE = re.compile(r"[a-z][A-Z]")
_OK_CAMEL_RE = re.compile(r"\b(?:Mc|Mac|De|La|Le|Di|Da|El|Al|PoBoy|SoCal|NorCal|TexMex|PadThai|PhillyCheesesteak)\b")
_PURE_CONDIMENT_RE = re.compile(r"\b(?:curry\s+paste|chili\s+paste|chilli\s+paste|pepper\s+sauce|wiener\s+sauce|dip|spread|dressing|marinade|seasoning|spice\s+mix|rub)\s*$", re.I)


def clean_display_title(raw: str) -> str:
    if not raw:
        return ""
    s = html.unescape(html.unescape(str(raw))).replace("\xa0", " ")
    s = s.replace("â€™", "'").replace("â€˜", "'").replace("â€”", "-").replace("â€“", "-")
    s = _HTML_TAG_RE.sub(" ", s)
    s = _CTRL_ZW_RE.sub("", s)
    s = s.replace("’", "'").replace("‘", "'").replace("—", "-").replace("–", "-")
    s = re.sub(r"\s+", " ", s.strip()).strip("\"'`•-* ")
    s = re.sub(r"\s*\{[^}]*\}\s*", " ", s)
    s = STRIP_SUFFIX_RE.sub("", s).strip()
    s = _TRAIL_AUTHOR_RE.sub("", s).strip()
    s = _RECIPE_TAIL_RE.sub("", s).strip()
    s = _SERVING_TAIL_RE.sub("", s).strip()
    s = _ROMAN_SUFFIX_RE.sub("", s).strip()
    s = re.sub(r"\s+video\s*$", "", s, flags=re.I).strip()
    stripped = STRIP_PREFIX_RE.sub("", s).strip()
    if len(stripped) >= 6 and len(stripped.split()) >= 2:
        s = stripped
    s = POSSESSIVE_PERSON_RE.sub("", s).strip()
    s = re.sub(r"\s*Recipes?\s*$", "", s, flags=re.I).strip()
    s = re.sub(r"\s+", " ", s).strip(" ,.-:;|/")
    if not s or s.lower() in SINGLE_WORD_JUNK:
        return ""
    if re.search(r"\b(with|and|in|of|for|the|a|stir|pan|pot|slow|deep|oven)$", s, re.IGNORECASE):
        return ""
    small = {"e", "de", "la", "el", "al", "au", "aux", "alla", "con", "en", "a", "y", "and", "with", "in", "of", "the", "on", "du", "des", "di", "da", "le"}
    alpha_chars = [c for c in s if c.isalpha()]
    mostly_upper = bool(alpha_chars) and sum(c.isupper() for c in alpha_chars) > 0.65 * len(alpha_chars) and len(alpha_chars) > 5
    if mostly_upper or s.isupper() or s.islower() or (len(s.split()) >= 2 and s.split()[1].islower() and s.split()[1] not in small):
        words = s.split()
        s = " ".join(w.capitalize() if (i == 0 or w.lower() not in small) else w.lower() for i, w in enumerate(words))
    s = re.sub(r"'S\b", "'s", s)
    s = OHR.apply_title_cleanup(s)
    return s


def is_readable_latin_title(title: str) -> bool:
    if not title or len(title) < 4 or len(title) > 56:
        return False
    return all(_is_latin_char(ch) for ch in title)


def parse_cook_minutes(raw_time: str, instructions: str) -> int:
    if raw_time and str(raw_time).lower() != "nan":
        s = str(raw_time).lower()
        m_iso = re.match(r"pt(?:(\d+)h)?(?:(\d+)m)?", s)
        if m_iso and (m_iso.group(1) or m_iso.group(2)):
            tot = int(m_iso.group(1) or 0) * 60 + int(m_iso.group(2) or 0)
            if 5 <= tot <= 480:
                return tot
        hrs = sum(int(x) for x in re.findall(r"(\d+)\s*(?:hr|hour)", s))
        mins = sum(int(x) for x in re.findall(r"(\d+)\s*(?:min|m\b)", s))
        tot = hrs * 60 + mins
        if 5 <= tot <= 480:
            return tot
    text = (instructions or "").lower()
    if re.search(r"\b(2 hours|3 hours|4 hours|overnight|slow cook|braise for 2)\b", text):
        return 120
    if re.search(r"\b(1 hour|60 minutes|45 minutes|50 minutes)\b", text):
        return 55
    if re.search(r"\b(30 minutes|35 minutes|40 minutes)\b", text):
        return 35
    if re.search(r"\b(15 minutes|20 minutes|25 minutes)\b", text):
        return 25
    return 35


def clean_blurb(
    raw_desc: str,
    title: str,
    fmt_label: str,
    tech_labels: List[str],
    ings: List[str],
    flavor: List[float],
    fmt_idx: int = -1,
    leaf_name: str = "",
    country_name: str = "",
) -> str:
    if fmt_idx < 0:
        try:
            fmt_idx = T.FORMAT_LABELS.index(fmt_label)
        except ValueError:
            fmt_idx = 0
    return OHR.generate_natural_blurb(
        raw_desc=raw_desc,
        title=title,
        fmt_idx=fmt_idx,
        tech_labels=tech_labels,
        ings=ings,
        flavor=flavor,
        leaf_name=leaf_name,
        country_name=country_name,
    )


def violates_muslim_pork_guard(title: str, ings: List[str], leaf_id: str, country_id: str) -> bool:
    if (
        leaf_id not in AUDIT.MUSLIM_MAJORITY_LEAVES
        and leaf_id not in OHR.EXTRA_MUSLIM_MAJORITY_LEAVES
        and country_id not in AUDIT.MUSLIM_MAJORITY_COUNTRIES
    ):
        return False
    if AUDIT.PORK_RE.search(title):
        return True
    return any(i in AUDIT.PORK_INGS for i in ings)


def has_foreign_conflict(title: str, assigned_country_id: str, assigned_leaf_id: str = "", ings: Sequence[str] = ()) -> bool:
    if assigned_leaf_id:
        if AUDIT.has_place_ownership_conflict(title, assigned_leaf_id, assigned_country_id):
            return True
        if AUDIT.has_homograph_trap(title, assigned_leaf_id, assigned_country_id):
            return True
        if OHR.has_extended_homograph_trap(title, ings, assigned_leaf_id, assigned_country_id):
            return True
        if OHR.violates_canonical_origin(title, assigned_leaf_id, assigned_country_id):
            return True
    if PIZZA_TITLE_RE.search(title) and assigned_country_id not in PIZZA_ALLOWED_COUNTRIES:
        return True
    # Hard foreign iconic dish guard (never allow "Sushi All'italiana" into Italy!)
    if re.search(r"\b(sushi|sashimi|ramen|pad thai|kimchi|biryani|paella|tiramisu|guacamole)\b", title, re.I):
        for _label, pat, allowed in AUDIT.FOREIGN_SIGNALS:
            if pat.search(title) and assigned_country_id not in allowed:
                return True
    # Only exempt non-homograph own-country/own-region place demonyms!
    t_low = title.lower()
    own_toks = _LEAF_OWN_COUNTRY_TOKENS.get(assigned_country_id, set())
    if any(
        re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", t_low)
        for tok in own_toks
        if len(tok) >= 5
        and tok not in AUDIT.TOO_GENERIC_KW
        and tok not in _GENERIC_DIR_WORDS
        and tok not in OHR.HOMOGRAPH_NO_EXEMPT_TOKENS
    ):
        return False
    for _label, pat, allowed in AUDIT.FOREIGN_SIGNALS:
        if pat.search(title) and assigned_country_id not in allowed:
            return True
    return False


def clean_and_validate_title(raw_title: str, allow_leading_strip: bool = False) -> Tuple[Optional[str], bool]:
    if not raw_title:
        return None, False
    is_non_latin = any(not _is_latin_char(c) for c in raw_title)
    if is_non_latin:
        t = str(raw_title).strip()
        return (t, False) if 2 <= len(t) <= 72 else (None, False)

    t = clean_display_title(raw_title)
    if not t or len(t) < 3 or len(t) > 68:
        return None, False

    if (
        AUDIT.DIET_BUZZWORD_RE.search(raw_title)
        or AUDIT.APPLIANCE_SHORTCUT_RE.search(raw_title)
        or AUDIT.has_personal_possessive(raw_title)
        or AUDIT.has_personal_possessive(t)
        or AUDIT.has_personal_possessive(t.lower())
        or OHR.is_oddity_or_non_dish(raw_title)
        or OHR.is_oddity_or_non_dish(t)
        or JUNK_TITLE_RE.search(t)
        or DRINK_REJECT_RE.search(t)
        or _PURE_CONDIMENT_RE.search(t)
    ):
        return None, False

    if _WEIRD_CAMEL_RE.search(t) and not _OK_CAMEL_RE.search(t):
        return None, False

    if allow_leading_strip:
        t_s = LEADING_FILLER_STRIP_RE.sub("", LEADING_FILLER_STRIP_RE.sub("", t).strip()).strip()
        if len(t_s) >= 4:
            t = t_s
    elif V9_BANNED_TITLE_RE.search(raw_title):
        return None, False

    if V9_BANNED_TITLE_RE.search(t):
        return None, False
    if re.search(r"\brecipes?\b", t, re.I):
        return None, False
    if SPICE_ONLY_RE.search(t) and len(t.split()) <= 3:
        return None, False
    if t.lower() in _COUNTRY_NAME_TO_ID and len(t.split()) <= 3:
        return None, False
    if re.search(r"[:;/\\()\[\]{}\"0-9]", t):
        return None, False
    if _MOJIBAKE_RE.search(t) or re.match(r"^(?:and|or|but|to|of|for|with|from)\s+", t, re.I):
        return None, False
    if re.search(r"(?<!\bSt)(?<!\bSte)(?<!\bMt)(?<!\bDr)\.\s+", t) or re.search(
        r"\b(what is it|how is it|history of|\bhistory$|origin of)\b", t, re.I
    ):
        return None, False
    if not is_readable_latin_title(t):
        return None, False
    return t, True


def extract_url_hints(url: str) -> Tuple[Set[str], Set[int]]:
    cids: Set[str] = set()
    lidxs: Set[int] = set()
    if not url:
        return cids, lidxs
    low = urlparse(url).path.lower().strip("/")
    if not low:
        return cids, lidxs
    slug_words = [w for w in re.split(r"[-_/]+", low) if len(w) >= 3]
    nw = len(slug_words)
    for i in range(nw):
        w1 = slug_words[i]
        if len(w1) >= 4 and w1 in _COUNTRY_NAME_TO_ID:
            cids.add(_COUNTRY_NAME_TO_ID[w1])
        lh = _LATIN_KW_NORM.get(w1)
        if lh and len(lh) <= 2:
            lidxs.update(lh)
        if i + 1 < nw:
            w2 = f"{w1} {slug_words[i + 1]}"
            w2h = f"{w1}-{slug_words[i + 1]}"
            if w2 in _COUNTRY_NAME_TO_ID:
                cids.add(_COUNTRY_NAME_TO_ID[w2])
            elif w2h in _COUNTRY_NAME_TO_ID:
                cids.add(_COUNTRY_NAME_TO_ID[w2h])
            lh2 = _LATIN_KW_NORM.get(w2)
            if lh2 and len(lh2) <= 2:
                lidxs.update(lh2)
            if i + 2 < nw:
                lh3 = _LATIN_KW_NORM.get(f"{w2} {slug_words[i + 2]}")
                if lh3 and len(lh3) <= 2:
                    lidxs.update(lh3)
    return cids, lidxs


def expand_target_hints(target_countries: List[str], target_regions: List[str]) -> Set[int]:
    out: Set[int] = set()
    for cid in target_countries or []:
        out.update(COUNTRY_TO_LEAF_IDXS.get(cid, []))
    for rid in target_regions or []:
        if rid in LEAF_ID_TO_IDX:
            out.add(LEAF_ID_TO_IDX[rid])
        elif rid in COUNTRY_TO_LEAF_IDXS:
            out.update(COUNTRY_TO_LEAF_IDXS[rid])
    return out


def classify_and_score(
    title: str,
    raw_cuisine: str,
    meta_tags: str,
    url: str,
    ings: List[str],
    source: str = "",
    trust_tier: str = "",
    target_countries: Optional[List[str]] = None,
    target_regions: Optional[List[str]] = None,
    is_corbt: bool = False,
    is_local_v10: bool = False,
) -> Optional[Tuple[int, float]]:
    ing_set = set(ings)
    rc_low = (raw_cuisine or "").lower()
    mt_low = (meta_tags or "").lower()
    title_low = title.lower()
    meta_combined = f"{rc_low} {mt_low}".strip()

    is_encyclopedic = (trust_tier == "encyclopedic_country_tagged") or (source in ENCYCLOPEDIC_SOURCES)
    is_regional_strict = (trust_tier == "regional_strict")
    is_lifestyle = (trust_tier == "lifestyle_guarded")

    # 0a. Verified Explicit Reassignment fast-path (from all 5 consolidated audits)
    lk_title = OHR.normalize_lookup_key(title)
    explicit_tgt = OHR.EXPLICIT_REASSIGNMENTS.get(lk_title)
    if explicit_tgt and explicit_tgt in LEAF_ID_TO_IDX:
        li = LEAF_ID_TO_IDX[explicit_tgt]
        cid = LEAF_COUNTRY_ID[li]
        if (
            not violates_muslim_pork_guard(title, ings, explicit_tgt, cid)
            and not OHR.violates_canonical_origin(title, explicit_tgt, cid)
            and not has_foreign_conflict(title, cid, explicit_tgt, ings)
        ):
            dist_hits = len(ing_set & _LEAF_DISTINCT_SIG_INGS[li])
            return li, 7.2 + min(3.6, dist_hits * 1.2)
        return None

    # 0b. Canonical Dish-to-Origin Rule Constraints (all 494 verified origin rules!)
    canon_ok_cids, canon_def_leaf = OHR.get_canonical_origin_constraints(title)
    if canon_ok_cids is not None and len(canon_ok_cids) == 0:
        return None  # cross-rule fusion that cannot satisfy all canonical origin rules

    # 0. Explicit Indian sub-cuisine fast-path (routes indian_anupam.csv across all 16 V9 Indian leaves!)
    if rc_low and ("indian" in rc_low or source == "indian_anupam"):
        for key, lid in (
            ("assamese", "in_assam_northeast"), ("northeast", "in_assam_northeast"),
            ("nagaland", "in_nagaland"), ("naga", "in_nagaland"),
            ("bihari", "in_bihar_jharkhand"), ("jharkhand", "in_bihar_jharkhand"),
            ("andhra", "in_andhra_telangana"), ("telangana", "in_andhra_telangana"),
            ("mangalorean", "in_mangalore_coorg"), ("coorg", "in_mangalore_coorg"), ("udupi", "in_mangalore_coorg"),
            ("old delhi", "in_old_delhi"), ("mughlai", "awadhi_mughlai"), ("awadhi", "awadhi_mughlai"),
            ("lucknowi", "awadhi_mughlai"), ("punjabi", "punjabi_delhi"), ("north indian", "punjabi_delhi"),
            ("kashmiri", "kashmiri"), ("rajasthani", "rajasthani_gujarati"), ("gujarati", "rajasthani_gujarati"),
            ("bengali", "bengali_odia"), ("odia", "bengali_odia"), ("oriya", "bengali_odia"),
            ("goan", "goan_konkani"), ("konkan", "goan_konkani"), ("maharashtrian", "maharashtrian_malvani"),
            ("malvani", "maharashtrian_malvani"), ("parsi", "maharashtrian_malvani"),
            ("hyderabadi", "hyderabadi_deccan"), ("chettinad", "chettinad_tamil"), ("tamil", "chettinad_tamil"),
            ("south indian", "chettinad_tamil"), ("kerala", "kerala_malabar"), ("malabar", "kerala_malabar"),
        ):
            if key in rc_low and lid in LEAF_ID_TO_IDX:
                li = LEAF_ID_TO_IDX[lid]
                cid = LEAF_COUNTRY_ID[li]
                if not has_foreign_conflict(title, cid, lid, ings) and not violates_muslim_pork_guard(title, ings, lid, cid):
                    dist_hits = len(ing_set & _LEAF_DISTINCT_SIG_INGS[li])
                    return li, 5.2 + min(3.6, dist_hits * 1.2)

    # 1. Score TITLE 1/2/3-gram keywords against poison-filtered leaf keyword index
    title_scores: Dict[int, float] = {}
    if canon_def_leaf and canon_def_leaf in LEAF_ID_TO_IDX:
        title_scores[LEAF_ID_TO_IDX[canon_def_leaf]] = 6.0
    t_words = _WORD_TOK_RE.findall(title_low)
    nt = len(t_words)
    for i in range(nt):
        w1 = t_words[i]
        lh = _LATIN_KW_NORM.get(w1)
        if lh:
            wt = 5.0 if len(lh) == 1 else (4.2 if len(lh) <= 3 else 2.5)
            for li in lh:
                title_scores[li] = title_scores.get(li, 0.0) + wt
        if i + 1 < nt:
            w2 = f"{w1} {t_words[i + 1]}"
            lh2 = _LATIN_KW_NORM.get(w2)
            if lh2:
                wt = 5.8 if len(lh2) == 1 else 4.6
                for li in lh2:
                    title_scores[li] = title_scores.get(li, 0.0) + wt
            if i + 2 < nt:
                lh3 = _LATIN_KW_NORM.get(f"{w2} {t_words[i + 2]}")
                if lh3:
                    for li in lh3:
                        title_scores[li] = title_scores.get(li, 0.0) + 6.4

    if any(ord(c) > 127 for c in title_low):
        seen_nl: Set[str] = set()
        for idx_c, ch in enumerate(title_low):
            if ord(ch) > 127 and ch in _NONLATIN_BY_FIRST:
                for kw_nl, lidxs in _NONLATIN_BY_FIRST[ch]:
                    if kw_nl not in seen_nl and title_low.startswith(kw_nl, idx_c):
                        seen_nl.add(kw_nl)
                        for li in lidxs:
                            title_scores[li] = title_scores.get(li, 0.0) + 5.0

    # Strict corbt gate: explicit non-generic regional keyword in TITLE required!
    if is_corbt:
        if not title_scores:
            return None
        best_li = -1
        best_key = (-99.0, 0, 0)
        best_sc = 0.0
        for li, tsc in title_scores.items():
            lf_c = LEAVES[li]
            cid_c = lf_c["countryId"]
            if canon_ok_cids is not None and cid_c not in canon_ok_cids:
                continue
            if has_foreign_conflict(title, cid_c, lf_c["id"], ings) or violates_muslim_pork_guard(title, ings, lf_c["id"], cid_c):
                continue
            dist_hits = len(ing_set & _LEAF_DISTINCT_SIG_INGS[li])
            sc = tsc + min(3.6, dist_hits * 1.2)
            key = (round(sc, 3), dist_hits, int(lf_c["prominence"]))
            if key > best_key:
                best_key = key
                best_sc = sc
                best_li = li
        if best_li < 0 or title_scores.get(best_li, 0.0) < 4.0:
            return None
        lf = LEAVES[best_li]
        cid = lf["countryId"]
        if cid not in ANGLO_COUNTRIES and AUDIT.GENERIC_WESTERN_RE.match(title) and title_scores[best_li] < 5.0:
            return None
        return best_li, best_sc

    # 2. Extract explicit country & leaf signals from cuisineHint, metaTags, URL
    meta_scores: Dict[int, float] = {}
    meta_country_leaves: Set[int] = set()
    if meta_combined:
        cleaned_mc = re.split(r"(?:text:|note:|this answer|the recipe)", meta_combined)[0]
        parts = [p.strip() for p in re.split(r"[,/|;]+", cleaned_mc) if p.strip()]
        for p in parts:
            if p in ("american", "usa", "north-american", "international", "world", "global") and len(parts) > 1:
                continue
            cid = _COUNTRY_NAME_TO_ID.get(p)
            if not cid:
                p_words = _WORD_TOK_RE.findall(p)
                for pi in range(len(p_words)):
                    if p_words[pi] in _COUNTRY_NAME_TO_ID:
                        cid = _COUNTRY_NAME_TO_ID[p_words[pi]]
                        break
                    if pi + 1 < len(p_words):
                        p2 = f"{p_words[pi]} {p_words[pi + 1]}"
                        if p2 in _COUNTRY_NAME_TO_ID:
                            cid = _COUNTRY_NAME_TO_ID[p2]
                            break
            if cid:
                meta_country_leaves.update(COUNTRY_TO_LEAF_IDXS.get(cid, []))

        m_words = _WORD_TOK_RE.findall(cleaned_mc)
        for mi in range(len(m_words)):
            lh = _LATIN_KW_NORM.get(m_words[mi])
            if lh and len(lh) <= 3:
                for li in lh:
                    meta_scores[li] = meta_scores.get(li, 0.0) + 3.0
            if mi + 1 < len(m_words):
                lh2 = _LATIN_KW_NORM.get(f"{m_words[mi]} {m_words[mi + 1]}")
                if lh2 and len(lh2) <= 3:
                    for li in lh2:
                        meta_scores[li] = meta_scores.get(li, 0.0) + 3.6
                if mi + 2 < len(m_words):
                    lh3 = _LATIN_KW_NORM.get(f"{m_words[mi]} {m_words[mi + 1]} {m_words[mi + 2]}")
                    if lh3 and len(lh3) <= 3:
                        for li in lh3:
                            meta_scores[li] = meta_scores.get(li, 0.0) + 4.2

    url_cids, url_lidxs = extract_url_hints(url)
    url_leaves: Set[int] = set(url_lidxs)
    for ucid in url_cids:
        url_leaves.update(COUNTRY_TO_LEAF_IDXS.get(ucid, []))

    raw_tc = target_countries or []
    raw_tr = target_regions or []
    explicit_leaf_targets: Set[int] = {LEAF_ID_TO_IDX[r] for r in raw_tr if r in LEAF_ID_TO_IDX}
    narrow_target_leaves: Set[int] = set()
    if (is_regional_strict or (not is_lifestyle and not is_encyclopedic)) and len(raw_tc) <= 8 and len(raw_tr) <= 8:
        narrow_target_leaves = expand_target_hints(raw_tc, raw_tr)

    if is_local_v10 and explicit_leaf_targets:
        # Pin V10 local-language dishes strictly to their verified harvested leaf_id
        # (unless a canonical origin rule redirects to another country!)
        cand_pool: Set[int] = set(explicit_leaf_targets)
        if canon_def_leaf and canon_def_leaf in LEAF_ID_TO_IDX:
            cand_pool.add(LEAF_ID_TO_IDX[canon_def_leaf])
    else:
        cand_pool = set(title_scores.keys()) | set(meta_scores.keys()) | meta_country_leaves | url_leaves
        if narrow_target_leaves and not is_lifestyle:
            cand_pool |= narrow_target_leaves
        if canon_def_leaf and canon_def_leaf in LEAF_ID_TO_IDX:
            cand_pool.add(LEAF_ID_TO_IDX[canon_def_leaf])
    if canon_ok_cids is not None:
        cand_pool = {li for li in cand_pool if LEAF_COUNTRY_ID[li] in canon_ok_cids}
    if not cand_pool:
        return None

    best_li = -1
    best_auth = -99.0
    best_tie_key = (-99.0, 0, 0, 0)
    is_generic_w = bool(AUDIT.GENERIC_WESTERN_RE.match(title))

    for li in cand_pool:
        lf = LEAVES[li]
        cid = lf["countryId"]

        if has_foreign_conflict(title, cid, lf["id"], ings) or violates_muslim_pork_guard(title, ings, lf["id"], cid):
            continue

        t_sc = title_scores.get(li, 0.0)
        m_sc = meta_scores.get(li, 0.0)
        in_meta_c = li in meta_country_leaves
        in_url = li in url_leaves
        in_url_leaf = li in url_lidxs
        in_explicit_leaf = li in explicit_leaf_targets
        in_narrow_t = li in narrow_target_leaves
        dist_hits = len(ing_set & _LEAF_DISTINCT_SIG_INGS[li])

        if is_generic_w and cid not in ANGLO_COUNTRIES and t_sc < 4.5:
            continue
        if lf["id"] in STRICT_CITY_SUBREGIONS and t_sc < 4.0 and m_sc < 3.0 and not in_url_leaf and not in_explicit_leaf:
            continue
        # Prevent generic country-level spillover into newly split hyperregions when no sub-regional signal exists!
        if lf["tier"] == "region" and len(COUNTRY_TO_LEAF_IDXS[cid]) >= 2:
            if t_sc < 3.5 and m_sc < 3.0 and not in_url_leaf and not in_explicit_leaf:
                if is_generic_w or dist_hits < 2:
                    continue
        if is_lifestyle and t_sc < 4.0 and m_sc < 3.0 and not in_meta_c and not in_url and dist_hits < 2:
            continue

        auth = 0.0
        if t_sc >= 4.0:
            auth += 4.5 + min(2.4, (t_sc - 4.0) * 0.38)
        elif t_sc > 0:
            auth += t_sc * 0.8

        if is_encyclopedic and (in_meta_c or in_url or m_sc >= 3.0):
            auth += 4.5
        elif in_meta_c or in_url or m_sc >= 3.0:
            auth += 3.2

        if in_explicit_leaf and is_local_v10:
            auth += 4.6
        elif in_explicit_leaf and is_regional_strict:
            auth += 3.8
        elif in_narrow_t and is_regional_strict:
            auth += 3.0
        elif in_narrow_t:
            auth += 2.0

        auth += min(3.8, dist_hits * 1.3)
        # Only grant region-tier bonus when a region-specific signal matched (fixes Root Cause #5)
        if (t_sc >= 5.0 or m_sc >= 3.0 or in_url_leaf or in_explicit_leaf) and lf["tier"] == "region":
            auth += 0.50

        # Deterministic tie-breaking by explicit country/meta signal, distinct ingredients & prominence (never ascending reg_idx!)
        has_explicit_sig = 1 if (in_explicit_leaf or in_meta_c or in_url or (canon_def_leaf and lf["id"] == canon_def_leaf)) else 0
        tie_key = (round(auth, 3), has_explicit_sig, dist_hits, int(lf["prominence"]))
        if tie_key > best_tie_key:
            best_tie_key = tie_key
            best_auth = auth
            best_li = li

    if best_li < 0 or best_auth < 3.0:
        return None
    return best_li, best_auth


# ---------------------------------------------------------------------------
# 4. Self-Contained Loaders for ALL Raw Datasets
# ---------------------------------------------------------------------------

def load_scraped_jsonl(
    path: Path,
    popularity: float = 4.2,
    default_tier: str = "regional_strict",
    is_local_v10: bool = False,
) -> List[Dict]:
    if not path.exists():
        return []
    out: List[Dict] = []
    dropped = 0
    dropped_non_latin = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            src = str(rec.get("source") or rec.get("source_site") or ("local_v10" if is_local_v10 else ""))
            if src in DROPPED_NOISY_SOURCES:
                dropped += 1
                continue
            title = str(rec.get("title") or "").strip()
            ings = rec.get("ingredients") or []
            if not title or not isinstance(ings, list) or len(ings) < 3:
                continue
            if is_local_v10 and _NON_LATIN_SCRIPT_RE.search(title):
                dropped_non_latin += 1
                continue
            cook_m = rec.get("cookMinutes") or rec.get("cook_mins") or rec.get("cook_minutes") or 0
            c_hint = str(rec.get("cuisineHint") or rec.get("cuisine") or "")
            meta_parts = [
                str(rec.get("metaTags") or ""),
                str(rec.get("keywordsHint") or ""),
                str(rec.get("categoryHint") or ""),
                str(rec.get("format") or ""),
            ]
            meta_combined = ", ".join(p for p in meta_parts if p.strip())
            # Normalize single targetRegion/targetCountry/matchedLeaf/leaf_id strings or lists
            raw_tr = rec.get("targetRegions") or ([] if not rec.get("targetRegion") else [rec["targetRegion"]])
            tr = [raw_tr] if isinstance(raw_tr, str) else list(raw_tr)
            for extra_leaf_key in ("matchedLeaf", "leaf_id"):
                mlf = rec.get(extra_leaf_key)
                if mlf and str(mlf) not in tr:
                    tr.insert(0, str(mlf))
            raw_tc = rec.get("targetCountries") or ([] if not rec.get("targetCountry") else [rec["targetCountry"]])
            tc = [raw_tc] if isinstance(raw_tc, str) else list(raw_tc)
            cid_extra = rec.get("country_id")
            if cid_extra and str(cid_extra).lower() not in tc:
                tc.insert(0, str(cid_extra).lower())

            instr = str(rec.get("instructions") or "")[:1000]
            tech_hint = rec.get("techniques")
            if not instr and isinstance(tech_hint, list) and tech_hint:
                instr = " ".join(str(x) for x in tech_hint if x)
            desc = str(rec.get("description") or rec.get("blurb") or "")
            url = str(rec.get("url") or rec.get("source_url") or "")

            out.append({
                "title": title,
                "raw_ings": [str(x) for x in ings[:24]],
                "raw_cuisine": c_hint,
                "meta_tags": meta_combined,
                "url": url,
                "instructions": instr,
                "total_time": f"{int(cook_m)} minutes" if isinstance(cook_m, (int, float)) and cook_m > 0 else str(rec.get("totalTime") or ""),
                "description": desc,
                "source": src,
                "trust_tier": str(rec.get("trustTier") or default_tier),
                "popularity": popularity,
                "target_countries": tc,
                "target_regions": tr,
                "is_local_v10": is_local_v10,
            })
    extra_msg = f", dropped {dropped_non_latin} non-Latin" if is_local_v10 else ""
    print(f"  Loaded {path.name:28s}: {len(out):6,d} recipes (dropped {dropped} noisy{extra_msg})", flush=True)
    return out


def load_rurecipes_93k(max_rows: int = 32_000) -> List[Dict]:
    p = RAW_V5_HF / "rurecipes_93k.parquet"
    if not p.exists():
        return []
    pf = pq.ParquetFile(p)
    reg_hits: List[Dict] = []
    gen_hits: List[Dict] = []
    for batch in pf.iter_batches(batch_size=8192, columns=["title", "ingredients", "recipe"]):
        for t, ing_l, steps in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), batch.column(2).to_pylist()):
            if not t or not ing_l or len(ing_l) < 3:
                continue
            t_str = str(t).strip().strip('"«»')
            if len(t_str) < 3 or len(t_str) > 70:
                continue
            t_low = t_str.lower()
            has_reg_nl = False
            for idx_c, ch in enumerate(t_low):
                if ord(ch) > 127 and ch in _NONLATIN_BY_FIRST:
                    for kw_nl, _ in _NONLATIN_BY_FIRST[ch]:
                        if t_low.startswith(kw_nl, idx_c):
                            has_reg_nl = True
                            break
                if has_reg_nl:
                    break
            rec = {
                "title": t_str,
                "raw_ings": [str(x) for x in ing_l[:20]],
                "raw_cuisine": "russian",
                "meta_tags": "",
                "url": "",
                "instructions": " ".join(str(x) for x in (steps or [])[:4])[:600],
                "total_time": "",
                "description": "",
                "source": "hf_rurecipes_93k",
                "trust_tier": "regional_strict",
                "popularity": 2.5,
                "target_countries": ["ru"],
                "target_regions": [],
            }
            if has_reg_nl:
                reg_hits.append(rec)
            elif len(gen_hits) < max_rows:
                gen_hits.append(rec)
    out = reg_hits + gen_hits[: max(0, max_rows - len(reg_hits))]
    print(f"  Loaded rurecipes_93k.parquet       : {len(out):6,d} Cyrillic RU recipes ({len(reg_hits):,} regional hits)", flush=True)
    return out


def load_v5_hf_datasets() -> List[Dict]:
    out: List[Dict] = []
    wb_path = RAW_V5_HF / "wikibooks_cookbook_parsed.json"
    if wb_path.exists():
        cnt = 0
        for item in json.loads(wb_path.read_text(encoding="utf-8")):
            rd = item.get("recipe_data") or {}
            title = re.sub(r"\s*\([^)]*\)$", "", str(rd.get("title") or "").strip()).strip()
            lines = rd.get("text_lines") or []
            ings = [ln["text"].strip() for ln in lines if str(ln.get("section") or "").lower().startswith("ingredient") and ln.get("text")]
            if not title or len(ings) < 3:
                continue
            inst = " ".join(ln["text"].strip() for ln in lines if str(ln.get("section") or "").lower() in ("procedure", "directions", "instructions", "method") and ln.get("text"))
            desc = " ".join(ln["text"].strip() for ln in lines if ln.get("section") is None and ln.get("text"))[:220]
            cat = re.sub(r"^/wiki/Category:", "", str((rd.get("infobox") or {}).get("category") or "")).replace("_", " ").replace("recipes", "").strip()
            out.append({
                "title": title, "raw_ings": ings, "raw_cuisine": cat, "meta_tags": "", "url": "",
                "instructions": inst[:1000], "total_time": str((rd.get("infobox") or {}).get("time") or ""),
                "description": desc, "source": "wikibooks_parsed", "trust_tier": "encyclopedic_country_tagged",
                "popularity": 3.4, "target_countries": [], "target_regions": [],
            })
            cnt += 1
        print(f"  Loaded wikibooks_cookbook_parsed   : {cnt:6,d} global cookbook recipes", flush=True)

    ru_path = RAW_V5_HF / "russian_povarenok_10k.parquet"
    if ru_path.exists():
        df = pd.read_parquet(ru_path)
        cnt = 0
        for row in df.itertuples(index=False):
            title = str(getattr(row, "title", "") or "").strip()
            raw_ings = getattr(row, "ingridients", None)
            if raw_ings is None:
                continue
            ings = [str(x).strip() for x in raw_ings if str(x).strip()] if hasattr(raw_ings, "__iter__") and not isinstance(raw_ings, str) else []
            if not title or len(ings) < 3:
                continue
            steps = getattr(row, "steps", None)
            inst = " ".join(str(x) for x in steps[:5]) if hasattr(steps, "__iter__") and not isinstance(steps, str) else ""
            out.append({
                "title": title, "raw_ings": ings, "raw_cuisine": "russian", "meta_tags": "", "url": "",
                "instructions": inst[:900], "total_time": "", "description": "", "source": "povarenok_10k",
                "trust_tier": "regional_strict", "popularity": 2.4, "target_countries": ["ru", "ua", "by"], "target_regions": [],
            })
            cnt += 1
        print(f"  Loaded russian_povarenok_10k       : {cnt:6,d} Cyrillic recipes", flush=True)

    remy_path = RAW_V5_HF / "brazilian_remy_receitas.parquet"
    if remy_path.exists():
        df = pd.read_parquet(remy_path)
        cnt = 0
        KEEP_TAGS = {
            "african", "south-african", "ethiopian", "moroccan", "egyptian", "nigerian", "kenyan",
            "russian", "polish", "hungarian", "czech", "austrian", "german", "swiss", "scandinavian",
            "swedish", "norwegian", "danish", "british", "english", "irish", "scottish", "welsh",
            "brazilian", "argentine", "chilean", "colombian", "ecuadorian", "peruvian", "venezuelan",
            "caribbean", "cuban", "puerto-rican", "jamaican", "central-american", "south-american",
            "canadian", "quebec", "ontario", "british-columbian", "hawaiian", "polynesian",
            "southwestern-united-states", "tex-mex", "pacific-northwest", "californian",
            "midwestern", "northeastern-united-states", "pennsylvania-dutch", "cajun", "creole",
            "southern-united-states", "georgian", "armenian", "turkish", "lebanese", "greek", "portuguese",
        }
        for row in df.itertuples(index=False):
            tags_raw = getattr(row, "tags", None)
            if tags_raw is None:
                continue
            tags = [str(t).lower().strip() for t in tags_raw] if hasattr(tags_raw, "__iter__") and not isinstance(tags_raw, str) else []
            matched = [t for t in tags if t in KEEP_TAGS]
            if not matched:
                continue
            title = str(getattr(row, "name", "") or "").strip()
            raw_ings = getattr(row, "ingredients", None)
            ings = [str(x).strip() for x in raw_ings if str(x).strip()] if hasattr(raw_ings, "__iter__") and not isinstance(raw_ings, str) else []
            if not title or len(ings) < 3:
                continue
            steps = getattr(row, "steps", None)
            inst = " ".join(str(x) for x in steps[:6]) if hasattr(steps, "__iter__") and not isinstance(steps, str) else ""
            mins = getattr(row, "minutes", None)
            n_rat = int(getattr(row, "n_ratings", 1) or 1)
            out.append({
                "title": title.title(), "raw_ings": ings, "raw_cuisine": ", ".join(matched), "meta_tags": "", "url": "",
                "instructions": inst[:900], "total_time": f"{int(mins)} minutes" if mins and 5 <= int(mins) <= 360 else "",
                "description": "", "source": "remy_tagged", "trust_tier": "regional_strict",
                "popularity": 2.3 + min(1.2, math.log1p(n_rat) * 0.35), "target_countries": [], "target_regions": [],
            })
            cnt += 1
        print(f"  Loaded remy_receitas (regional)    : {cnt:6,d} regionally-tagged recipes", flush=True)
    return out


def load_multilingual_and_web_records() -> List[Dict]:
    recs: List[Dict] = []

    # Regional JSON-LD blogs
    if RAW_V3_WEB.exists():
        n_web = 0
        for jf in sorted(RAW_V3_WEB.glob("*.jsonl")):
            with open(jf, encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                    except Exception:
                        continue
                    title = d.get("title") or ""
                    ings = d.get("ingredients") or []
                    if not title or len(ings) < 3:
                        continue
                    recs.append({
                        "title": title, "raw_ings": ings[:24], "instructions": d.get("instructions") or "",
                        "description": d.get("description") or "",
                        "raw_cuisine": f"{d.get('cuisine','')} {d.get('category','')}",
                        "meta_tags": "", "url": "", "total_time": d.get("totalTime") or "",
                        "popularity": 4.8, "source": f"web_{d.get('source','')}",
                        "trust_tier": "encyclopedic_country_tagged", "target_countries": [], "target_regions": [],
                    })
                    n_web += 1
        print(f"  Loaded regional JSON-LD blogs      : {n_web:6,d} recipes", flush=True)

        tmdb_p = RAW_V3_WEB / "themealdb.json"
        if tmdb_p.exists():
            items = json.loads(tmdb_p.read_text(encoding="utf-8"))
            for m in items:
                recs.append({
                    "title": m["title"], "raw_ings": m["ingredients"][:22], "instructions": m.get("instructions", ""),
                    "description": "", "raw_cuisine": f"{m.get('area','')} {m.get('category','')} {m.get('tags','')}",
                    "meta_tags": "", "url": "", "total_time": "", "popularity": 4.5, "source": "themealdb",
                    "trust_tier": "encyclopedic_country_tagged", "target_countries": [], "target_regions": [],
                })
            print(f"  Loaded TheMealDB                   : {len(items):6,d} recipes", flush=True)

    if not RAW_V3_HF.exists():
        return recs

    # Indian Anupam
    p_ind = RAW_V3_HF / "indian_anupam.csv"
    if p_ind.exists():
        n0 = len(recs)
        df = pd.read_csv(p_ind, low_memory=False)
        for row in df.itertuples(index=False):
            t = str(getattr(row, "TranslatedRecipeName", "") or "").strip()
            ing_s = str(getattr(row, "TranslatedIngredients", "") or "")
            raw_ings = [x.strip() for x in ing_s.split(",") if x.strip()]
            if not t or len(raw_ings) < 3:
                continue
            mins = str(getattr(row, "TotalTimeInMins", "") or "")
            recs.append({
                "title": t, "raw_ings": raw_ings[:24], "instructions": str(getattr(row, "TranslatedInstructions", "") or "")[:1000],
                "description": "", "raw_cuisine": str(getattr(row, "Cuisine", "") or ""), "meta_tags": "", "url": "",
                "total_time": f"{mins} mins" if mins.isdigit() else "", "popularity": 3.8, "source": "indian_anupam",
                "trust_tier": "encyclopedic_country_tagged", "target_countries": ["in"], "target_regions": [],
            })
        print(f"  Loaded indian_anupam.csv           : {len(recs)-n0:6,d} recipes", flush=True)

    # Malay CheNom
    p_my = RAW_V3_HF / "malay_chenom.json"
    if p_my.exists():
        n0 = len(recs)
        for m in json.loads(p_my.read_text(encoding="utf-8")):
            t = str(m.get("title") or "").strip()
            raw_ings = m.get("bahan") or m.get("ingredients") or []
            if isinstance(raw_ings, str):
                raw_ings = [x.strip() for x in re.split(r"[\n,;]+", raw_ings) if x.strip()]
            if not t or len(raw_ings) < 3:
                continue
            steps = m.get("cara") or m.get("instructions") or ""
            if isinstance(steps, list):
                steps = " ".join(str(x) for x in steps)
            recs.append({
                "title": t, "raw_ings": [str(x) for x in raw_ings[:24]], "instructions": str(steps)[:1000],
                "description": "", "raw_cuisine": "Malaysian Malay", "meta_tags": "", "url": "",
                "total_time": str(m.get("Masa Memasak") or ""), "popularity": 4.4, "source": "malay_chenom",
                "trust_tier": "encyclopedic_country_tagged", "target_countries": ["my"], "target_regions": [],
            })
        print(f"  Loaded malay_chenom.json           : {len(recs)-n0:6,d} recipes", flush=True)

    # Indonesian
    p_id = RAW_V3_HF / "indo_lorthgyu.jsonl"
    if p_id.exists():
        n0 = len(recs)
        with open(p_id, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    ings = ast.literal_eval(d["ingredients"]) if isinstance(d.get("ingredients"), str) else d.get("ingredients")
                    steps = d.get("steps") or ""
                    if isinstance(steps, str) and steps.startswith("["):
                        steps = " ".join(ast.literal_eval(steps))
                    if d.get("name") and isinstance(ings, list) and len(ings) >= 3:
                        recs.append({
                            "title": str(d["name"]), "raw_ings": [str(x) for x in ings[:24]],
                            "instructions": str(steps)[:1000], "description": "",
                            "raw_cuisine": f"Indonesian {d.get('region','')} {d.get('category','')}",
                            "meta_tags": "", "url": "", "total_time": f"{d.get('time_minutes','')} mins",
                            "popularity": 4.4, "source": "indo_lorthgyu", "trust_tier": "encyclopedic_country_tagged",
                            "target_countries": ["id"], "target_regions": [],
                        })
                except Exception:
                    continue
        print(f"  Loaded indo_lorthgyu.jsonl         : {len(recs)-n0:6,d} recipes", flush=True)

    # XiaChuFang Chinese
    p_zh = RAW_V3_HF / "xiachufang_slice.jsonl"
    if p_zh.exists():
        n0 = len(recs)
        with open(p_zh, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    t = str(d.get("dish") or d.get("name") or "").strip()
                    ings = d.get("recipeIngredient") or []
                    if isinstance(ings, str):
                        ings = ast.literal_eval(ings)
                    instr = d.get("recipeInstructions") or ""
                    if isinstance(instr, str) and instr.startswith("["):
                        instr = " ".join(ast.literal_eval(instr))
                    elif isinstance(instr, list):
                        instr = " ".join(str(x) for x in instr)
                    if t and isinstance(ings, list) and len(ings) >= 3:
                        recs.append({
                            "title": t, "raw_ings": [str(x) for x in ings[:20]], "instructions": str(instr)[:800],
                            "description": "", "raw_cuisine": "Chinese", "meta_tags": "", "url": "",
                            "total_time": "", "popularity": 2.0, "source": "xiachufang_zh",
                            "trust_tier": "encyclopedic_country_tagged", "target_countries": ["cn"], "target_regions": [],
                        })
                except Exception:
                    continue
        print(f"  Loaded xiachufang_slice.jsonl      : {len(recs)-n0:6,d} native Chinese recipes", flush=True)

    # Japanese
    p_ja = RAW_V3_HF / "japanese_xia.csv"
    if p_ja.exists():
        n0 = len(recs)
        try:
            for row in pd.read_csv(p_ja, low_memory=False).itertuples(index=False):
                t = str(row[0] or "").strip()
                raw_ings = [x.strip() for x in re.split(r"[、,\n]+", str(row[1] or "")) if x.strip()]
                if t and len(raw_ings) >= 3:
                    recs.append({
                        "title": t, "raw_ings": raw_ings[:20], "instructions": str(row[2] or "")[:800],
                        "description": "", "raw_cuisine": "Japanese", "meta_tags": "", "url": "",
                        "total_time": str(row[3] or ""), "popularity": 2.0, "source": "japanese_ja",
                        "trust_tier": "encyclopedic_country_tagged", "target_countries": ["jp"], "target_regions": [],
                    })
        except Exception:
            pass
        print(f"  Loaded japanese_xia.csv            : {len(recs)-n0:6,d} native Japanese recipes", flush=True)

    # Italian
    p_it = RAW_V3_HF / "italian_kanu.csv"
    if p_it.exists():
        n0 = len(recs)
        try:
            for row in pd.read_csv(p_it, low_memory=False).itertuples(index=False):
                t = str(getattr(row, "Nome", "") or "").strip()
                cat = str(getattr(row, "Categoria", "") or "")
                try:
                    pairs = ast.literal_eval(str(getattr(row, "Ingredienti", "") or ""))
                    raw_ings = [str(p[0]) for p in pairs if isinstance(p, (list, tuple)) and p]
                except Exception:
                    continue
                if t and len(raw_ings) >= 3:
                    recs.append({
                        "title": t, "raw_ings": raw_ings[:22], "instructions": str(getattr(row, "Steps", "") or "")[:800],
                        "description": "", "raw_cuisine": f"Italian {cat}", "meta_tags": "", "url": "",
                        "total_time": "", "popularity": 3.6, "source": "italian_it",
                        "trust_tier": "encyclopedic_country_tagged", "target_countries": ["it"], "target_regions": [],
                    })
        except Exception:
            pass
        print(f"  Loaded italian_kanu.csv            : {len(recs)-n0:6,d} native Italian recipes", flush=True)

    # Spanish & Latin
    p_es = RAW_V3_HF / "spanish_abuela.csv"
    if p_es.exists():
        n0 = len(recs)
        try:
            df = pd.read_csv(p_es, usecols=["Nombre", "Ingredientes", "Pasos", "Pais", "Duracion", "Categoria"], low_memory=False)
            for row in df.itertuples(index=False):
                t = str(row.Nombre or "").strip()
                raw_ings = [x.strip() for x in re.split(r"[,;\n]+", str(row.Ingredientes or "")) if x.strip()]
                if not t or len(raw_ings) < 3:
                    continue
                pais = str(row.Pais or "").strip()
                cat = str(row.Categoria or "").strip()
                recs.append({
                    "title": t, "raw_ings": raw_ings[:22], "instructions": str(row.Pasos or "")[:800],
                    "description": "", "raw_cuisine": f"{pais} {cat}", "meta_tags": "", "url": "",
                    "total_time": str(row.Duracion or ""), "popularity": 3.4 if pais.upper() in ("PER", "MEX", "CUB", "ESP", "COL") else 2.6,
                    "source": "spanish_es", "trust_tier": "encyclopedic_country_tagged",
                    "target_countries": [], "target_regions": [],
                })
        except Exception:
            pass
        print(f"  Loaded spanish_abuela.csv          : {len(recs)-n0:6,d} Spanish & Latin recipes", flush=True)

    # French Metro
    p_fr = RAW_V3_HF / "french_metro.json"
    if p_fr.exists():
        n0 = len(recs)
        try:
            for m in json.loads(p_fr.read_text(encoding="utf-8")):
                t = str(m.get("title") or "").strip()
                raw_ings = []
                for blk in (m.get("ingredients") or []):
                    if isinstance(blk, str):
                        raw_ings.append(blk)
                    elif isinstance(blk, dict):
                        val = blk.get("ingredient") or blk.get("name") or blk.get("raw")
                        if val:
                            raw_ings.append(str(val))
                        for sub in (blk.get("items") or []):
                            raw_ings.append(str(sub.get("ingredient") or sub.get("name") if isinstance(sub, dict) else sub))
                if t and len(raw_ings) >= 3:
                    cat = m.get("category") or {}
                    cat_s = cat.get("en", "") if isinstance(cat, dict) else str(cat)
                    recs.append({
                        "title": t, "raw_ings": raw_ings[:22], "instructions": str(m.get("intro") or "")[:600],
                        "description": "", "raw_cuisine": f"French {cat_s}", "meta_tags": "", "url": "",
                        "total_time": "", "popularity": 4.0, "source": "french_fr",
                        "trust_tier": "encyclopedic_country_tagged", "target_countries": ["fr"], "target_regions": [],
                    })
        except Exception:
            pass
        print(f"  Loaded french_metro.json           : {len(recs)-n0:6,d} French chef recipes", flush=True)

    # Turkish
    p_tr = RAW_V3_HF / "turkish_val.jsonl"
    if p_tr.exists():
        n0 = len(recs)
        with open(p_tr, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    t = str(d.get("title") or "").strip()
                    ings = d.get("ingredients") or []
                    if isinstance(ings, str):
                        ings = [x.strip() for x in re.split(r"[\n,;]+", ings) if x.strip()]
                    if t and len(ings) >= 3:
                        recs.append({
                            "title": t, "raw_ings": [str(x) for x in ings[:22]],
                            "instructions": str(d.get("instructions") or "")[:800], "description": "",
                            "raw_cuisine": f"Turkish {d.get('category','')}", "meta_tags": "", "url": "",
                            "total_time": "", "popularity": 3.4, "source": "turkish_tr",
                            "trust_tier": "encyclopedic_country_tagged", "target_countries": ["tr"], "target_regions": [],
                        })
                except Exception:
                    continue
        print(f"  Loaded turkish_val.jsonl           : {len(recs)-n0:6,d} native Turkish recipes", flush=True)
    return recs


def load_legacy_base_datasets() -> List[Dict]:
    records: List[Dict] = []

    p1 = RAW_DIR / "eitanli_cuisine.parquet"
    if p1.exists():
        for row in pd.read_parquet(p1).itertuples(index=False):
            lines = [ln.strip() for ln in str(row.recipe or "").splitlines() if ln.strip()]
            if len(lines) < 4:
                continue
            title = lines[0]
            if DRINK_REJECT_RE.search(title):
                continue
            raw_ings, instr_lines = [], []
            for ln in lines[1:]:
                if len(ln) > 110 or re.match(r"^(step\s*\d|directions|instructions|preheat|heat|in a |combine |bring |place |cook )", ln, re.I):
                    instr_lines.append(ln)
                else:
                    raw_ings.append(ln)
            if len(raw_ings) < 3:
                continue
            records.append({
                "title": title, "raw_ings": raw_ings[:24], "instructions": " ".join(instr_lines[:8]),
                "description": "", "raw_cuisine": str(row.cuisine_type or ""), "meta_tags": "", "url": "",
                "total_time": "", "popularity": 1.0, "source": "eitanli", "trust_tier": "lifestyle_guarded",
                "target_countries": [], "target_regions": [],
            })
        print(f"  Loaded eitanli_cuisine.parquet     : {len(records):6,d} recipes", flush=True)

    p2 = RAW_DIR / "shengtao_allrecipes.csv"
    if p2.exists():
        n0 = len(records)
        df2 = pd.read_csv(p2, usecols=["title", "category", "description", "rating", "review_count", "ingredients", "directions", "total_time"], low_memory=False)
        for row in df2.itertuples(index=False):
            if "drink" in str(row.category or "").lower():
                continue
            title = str(row.title or "").strip()
            if not title or DRINK_REJECT_RE.search(title):
                continue
            raw_ings = [x.strip() for x in str(row.ingredients or "").split(";") if x.strip()]
            if len(raw_ings) < 3:
                continue
            rev = float(row.review_count) if pd.notna(row.review_count) else 0.0
            rat = float(row.rating) if pd.notna(row.rating) else 4.0
            records.append({
                "title": title, "raw_ings": raw_ings[:24], "instructions": str(row.directions or "")[:1000],
                "description": str(row.description or ""), "raw_cuisine": "", "meta_tags": "", "url": "",
                "total_time": str(row.total_time or ""), "popularity": math.log1p(max(0.0, rev)) * (rat / 5.0) + 1.2,
                "source": "allrecipes", "trust_tier": "lifestyle_guarded", "target_countries": [], "target_regions": [],
            })
        print(f"  Loaded shengtao_allrecipes.csv     : {len(records)-n0:6,d} recipes", flush=True)

    p3 = RAW_DIR / "epicurious_13k.csv"
    if p3.exists():
        n0 = len(records)
        df3 = pd.read_csv(p3, usecols=["Title", "Cleaned_Ingredients", "Instructions"], low_memory=False)
        for row in df3.itertuples(index=False):
            title = str(row.Title or "").strip()
            if not title or DRINK_REJECT_RE.search(title):
                continue
            try:
                raw_ings = ast.literal_eval(str(row.Cleaned_Ingredients or "[]"))
            except Exception:
                continue
            if not isinstance(raw_ings, list) or len(raw_ings) < 3:
                continue
            records.append({
                "title": title, "raw_ings": [str(x) for x in raw_ings[:24]], "instructions": str(row.Instructions or "")[:1000],
                "description": "", "raw_cuisine": "", "meta_tags": "", "url": "", "total_time": "",
                "popularity": 2.4, "source": "epicurious", "trust_tier": "lifestyle_guarded",
                "target_countries": [], "target_regions": [],
            })
        print(f"  Loaded epicurious_13k.csv          : {len(records)-n0:6,d} recipes", flush=True)

    p4 = RAW_DIR / "foodcom_recipes.csv"
    if p4.exists():
        n0 = len(records)
        df4 = pd.read_csv(
            p4, usecols=["Name", "Description", "Keywords", "RecipeIngredientParts", "RecipeInstructions", "TotalTime", "ReviewCount", "AggregatedRating"],
            low_memory=False,
        ).dropna(subset=["Name", "RecipeIngredientParts"])
        for row in df4.itertuples(index=False):
            title = str(row.Name or "").strip()
            if not title or DRINK_REJECT_RE.search(title):
                continue
            raw_ings = re.findall(r'"([^"]+)"', str(row.RecipeIngredientParts))
            if len(raw_ings) < 3:
                continue
            kws = ", ".join(re.findall(r'"([^"]+)"', str(row.Keywords or "")))
            rev = float(row.ReviewCount) if pd.notna(row.ReviewCount) else 0.0
            rat = float(row.AggregatedRating) if pd.notna(row.AggregatedRating) else 4.0
            records.append({
                "title": title, "raw_ings": raw_ings[:24], "instructions": str(row.RecipeInstructions or "")[:1000],
                "description": str(row.Description or ""), "raw_cuisine": kws, "meta_tags": "", "url": "",
                "total_time": str(row.TotalTime or ""), "popularity": math.log1p(max(0.0, rev)) * (rat / 5.0) + 0.8,
                "source": "foodcom", "trust_tier": "lifestyle_guarded", "target_countries": [], "target_regions": [],
            })
        print(f"  Loaded foodcom_recipes.csv         : {len(records)-n0:6,d} recipes", flush=True)

    p5 = RAW_DIR / "worldcuisines.csv"
    if p5.exists():
        n0 = len(records)
        known_terms = sorted(
            set(T.INGREDIENT_SYNONYMS.keys()) | set(T.INGREDIENT_SYNONYMS.values()) | set(T.INGREDIENT_SENSORY.keys()),
            key=len, reverse=True,
        )
        scan_terms = [w for w in known_terms if len(w) >= 4 or w in {"egg", "ham", "pea", "cod", "yam", "fig"}]
        term_pat = re.compile(r"\b(" + "|".join(re.escape(w) for w in scan_terms) + r")\b")
        df5 = pd.read_csv(p5, low_memory=False)
        for rec_d in df5[["Name", "Cuisines", "Area", "Countries", "Text Description"]].to_dict("records"):
            title = str(rec_d.get("Name") or "").strip()
            desc = str(rec_d.get("Text Description") or "").strip()
            if not title or len(desc) < 25 or DRINK_REJECT_RE.search(title):
                continue
            cuis_toks = re.findall(r'"([^"]+)"', str(rec_d.get("Cuisines") or ""))
            area_toks = re.findall(r'"([^"]+)"', str(rec_d.get("Area") or ""))
            ctry_toks = re.findall(r'"([^"]+)"', str(rec_d.get("Countries") or ""))
            raw_c = ", ".join(dict.fromkeys(cuis_toks + ctry_toks))
            meta_t = ", ".join(area_toks)
            raw_ings = list(dict.fromkeys(term_pat.findall(desc.lower())))
            if len(raw_ings) < 3:
                continue
            records.append({
                "title": title, "raw_ings": raw_ings[:18], "instructions": desc, "description": desc,
                "raw_cuisine": raw_c, "meta_tags": meta_t, "url": "", "total_time": "", "popularity": 4.2,
                "source": "worldcuisines", "trust_tier": "encyclopedic_country_tagged",
                "target_countries": [], "target_regions": [],
            })
        print(f"  Loaded worldcuisines.csv           : {len(records)-n0:6,d} recipes", flush=True)
    return records


# ---------------------------------------------------------------------------
# 5. Parallel corbt/all-recipes Streamer (Strict Native Title Gate)
# ---------------------------------------------------------------------------

def _parse_corbt_batch(texts: List[str]) -> List[Tuple]:
    out: List[Tuple] = []
    for txt in texts:
        if not txt or "Ingredients:" not in txt:
            continue
        first_nl = txt.find("\n")
        if first_nl < 3:
            continue
        title, is_clean = clean_and_validate_title(txt[:first_nl].strip(), allow_leading_strip=False)
        if not title or not is_clean or not (2 <= len(title.split()) <= 6):
            continue

        ing_pos = txt.find("Ingredients:")
        dir_pos = txt.find("Directions:", ing_pos)
        if dir_pos < 0:
            dir_pos = txt.find("Instructions:", ing_pos)
        ing_block = txt[ing_pos + 12 : dir_pos if dir_pos > 0 else len(txt)]
        instr = txt[dir_pos + 11 : dir_pos + 700] if dir_pos > 0 else ""

        raw_ings = [ln.lstrip("-•* \t").strip() for ln in ing_block.splitlines() if ln.strip()]
        if not (4 <= len(raw_ings) <= 20):
            continue

        ings: List[str] = []
        seen: Set[str] = set()
        has_spam_ing = False
        for ri in raw_ings:
            if not has_spam_ing and CATALOG_SPAM_ING_RE.search(ri):
                has_spam_ing = True
            ri_clean = OHR.preprocess_raw_ingredient(ri)
            if not ri_clean:
                continue
            ci = OHR.postclean_canonical_ingredient(MV.canonicalize_ingredient_v6(ri_clean))
            if ci and ci not in seen:
                seen.add(ci)
                ings.append(ci)
        if has_spam_ing or len(ings) < 4 or MV.is_non_dish(title, ings) or OHR.is_oddity_or_non_dish(title, ings):
            continue

        res = classify_and_score(title, "", "", "", ings, is_corbt=True)
        if res is None:
            continue
        leaf_idx, auth_score = res
        if auth_score < 4.0:
            continue

        techs = T.extract_techniques(title, instr, ings)
        textures = T.extract_textures(title, instr, ings)
        fmt_idx, base_idx = T.classify_format_and_base(title, ings, techs)
        course_idx, craft_idx = MV.classify_course_and_craft(title, ings, techs, fmt_idx, base_idx)
        fmt_idx, course_idx = OHR.reclassify_savory_override(title, ings, fmt_idx, course_idx)
        if course_idx != 3 and base_idx == 7:
            base_idx = 5
        arch_idx = MV.classify_archetype(title, ings, techs, fmt_idx, base_idx, course_idx, craft_idx)
        flavor = T.compute_sensory_profile(ings, techs)
        cook_mins = OHR.clamp_cook_minutes(parse_cook_minutes("", instr))
        veg = T.is_vegetarian_dish(title, ings)

        pop = 1.2 + (0.5 if 6 <= len(ings) <= 11 else 0.0) + (0.4 if 2 <= len(title.split()) <= 4 else 0.0)
        out.append((
            title, norm_title_key(title), leaf_idx, ings, techs, textures,
            fmt_idx, base_idx, course_idx, craft_idx, arch_idx, flavor, cook_mins, veg,
            True, pop, auth_score, "",
        ))
    return out


def stream_corbt(n_workers: int = 8) -> List[Tuple]:
    shards = sorted(CORBT_DIR.glob("train_*.parquet"))
    if not shards:
        return []
    print(f"  Streaming {len(shards)} corbt shards (strict native gate -> {N_LEAVES} leaves) across {n_workers} workers ...", flush=True)

    def batch_iter():
        for spath in shards:
            pf = pq.ParquetFile(spath)
            for batch in pf.iter_batches(batch_size=8192, columns=["input"]):
                yield batch.column(0).to_pylist()

    all_rows: List[Tuple] = []
    leaf_seen = [0] * N_LEAVES
    PER_LEAF_CAP = 5_000
    raw_batches = 0
    t0 = time.time()

    with mp.Pool(processes=n_workers) as pool:
        for res in pool.imap_unordered(_parse_corbt_batch, batch_iter(), chunksize=2):
            raw_batches += 1
            for row in res:
                li = row[2]
                if leaf_seen[li] < PER_LEAF_CAP:
                    all_rows.append(row)
                    leaf_seen[li] += 1
            if raw_batches % 75 == 0:
                print(f"    processed ~{raw_batches * 8192:,} corbt rows -> kept {len(all_rows):,} ({time.time()-t0:.1f}s)", flush=True)
    print(f"  Finished corbt streaming: {len(all_rows):,} strict native recipes in {time.time()-t0:.1f}s", flush=True)
    return all_rows


def load_curated_anchors() -> List[Dict]:
    if not ANCHORS_PATH.exists():
        return []
    raw_ancs = json.loads(ANCHORS_PATH.read_text(encoding="utf-8"))
    out: List[Dict] = []
    seen: Set[str] = set()
    valid_leaf_ids = set(LEAF_ID_TO_IDX.keys())
    for anc in raw_ancs:
        name = OHR.apply_title_cleanup(anc["name"])
        if not name or name.lower() in seen or OHR.is_oddity_or_non_dish(name, anc.get("ings", [])):
            continue
        reg = anc["reg"]
        li = LEAF_ID_TO_IDX.get(reg)
        if li is None:
            guess = classify_and_score(name, reg.replace("_", " "), "", "", anc["ings"], trust_tier="regional_strict")
            if guess is not None:
                li = guess[0]
            elif reg in COUNTRY_TO_LEAF_IDXS:
                li = COUNTRY_TO_LEAF_IDXS[reg][0]
            else:
                prefix = reg.split("_")[0]
                if prefix in COUNTRY_TO_LEAF_IDXS:
                    li = COUNTRY_TO_LEAF_IDXS[prefix][0]
        if li is not None:
            lf = LEAVES[li]
            canon_tgt = OHR.resolve_canonical_origin(name, lf["id"], lf["countryId"], valid_leaf_ids)
            if canon_tgt and canon_tgt in LEAF_ID_TO_IDX:
                li = LEAF_ID_TO_IDX[canon_tgt]
                lf = LEAVES[li]
            if OHR.violates_canonical_origin(name, lf["id"], lf["countryId"]):
                continue
            a = dict(anc)
            a["name"] = name
            a["reg_idx"] = li
            a["cook"] = OHR.clamp_cook_minutes(anc.get("cook", 35))
            out.append(a)
            seen.add(name.lower())
    print(f"  Mapped curated anchors             : {len(out):6,d} / {len(raw_ancs)} into V9 leaves", flush=True)
    return out


def _parse_curated_batch(batch: List[Dict]) -> Tuple[List[Tuple], int, int]:
    parsed: List[Tuple] = []
    rej_t = 0
    rej_c = 0
    for rec in batch:
        raw_t = rec["title"]
        tier = rec.get("trust_tier", "")
        src = rec.get("source", "")
        allow_strip = (tier in ("encyclopedic_country_tagged", "regional_strict")) or (src in ENCYCLOPEDIC_SOURCES)
        title, is_clean_title = clean_and_validate_title(raw_t, allow_leading_strip=allow_strip)
        if not title:
            rej_t += 1
            continue
        is_non_latin = any(not _is_latin_char(c) for c in title)

        ings: List[str] = []
        seen: Set[str] = set()
        has_spam_ing = False
        for ri in rec["raw_ings"]:
            s_ri = str(ri)
            if not has_spam_ing and CATALOG_SPAM_ING_RE.search(s_ri):
                has_spam_ing = True
            ri_clean = OHR.preprocess_raw_ingredient(s_ri)
            if not ri_clean:
                continue
            ci = OHR.postclean_canonical_ingredient(MV.canonicalize_ingredient_v6(ri_clean))
            if ci and ci not in seen:
                seen.add(ci)
                ings.append(ci)
        if len(ings) < 3:
            continue
        if not is_non_latin and (MV.is_non_dish(title, ings) or OHR.is_oddity_or_non_dish(title, ings)):
            continue

        is_local_v10 = bool(rec.get("is_local_v10", False))
        res = classify_and_score(
            title=title,
            raw_cuisine=rec.get("raw_cuisine", ""),
            meta_tags=rec.get("meta_tags", ""),
            url=rec.get("url", ""),
            ings=ings,
            source=src,
            trust_tier=tier,
            target_countries=rec.get("target_countries", []),
            target_regions=rec.get("target_regions", []),
            is_corbt=False,
            is_local_v10=is_local_v10,
        )
        if res is None:
            rej_c += 1
            continue
        leaf_idx, auth_score = res

        instr = rec.get("instructions", "")
        techs = T.extract_techniques(title, instr, ings)
        textures = T.extract_textures(title, instr, ings)
        fmt_idx, base_idx = T.classify_format_and_base(title, ings, techs)
        course_idx, craft_idx = MV.classify_course_and_craft(title, ings, techs, fmt_idx, base_idx)
        fmt_idx, course_idx = OHR.reclassify_savory_override(title, ings, fmt_idx, course_idx)
        if course_idx != 3 and base_idx == 7:
            base_idx = 5
        arch_idx = MV.classify_archetype(title, ings, techs, fmt_idx, base_idx, course_idx, craft_idx)
        flavor = T.compute_sensory_profile(ings, techs)
        cook_mins = OHR.clamp_cook_minutes(parse_cook_minutes(rec.get("total_time", ""), instr))
        veg = T.is_vegetarian_dish(title, ings)

        has_native_t = bool(_LEAF_NATIVE_KW_REGEX[leaf_idx].search(title))
        dist_sig_hits = len(set(ings) & _LEAF_DISTINCT_SIG_INGS[leaf_idx])
        is_gen_w = bool(AUDIT.GENERIC_WESTERN_RE.match(title))
        is_explicit_or_canon = (
            OHR.normalize_lookup_key(title) in OHR.EXPLICIT_REASSIGNMENTS
            or OHR.get_canonical_origin_constraints(title)[0] is not None
        )
        base_clean = (
            is_clean_title
            and (not is_non_latin)
            and (not _NON_LATIN_SCRIPT_RE.search(title))
            and (not has_spam_ing)
            and (auth_score >= 4.0)
            and (len(ings) >= 4)
        )
        is_cat_clean = base_clean and (has_native_t or is_explicit_or_canon or (dist_sig_hits >= 2 and not is_gen_w))
        is_v10_thin_boost = (
            is_local_v10
            and base_clean
            and (not is_cat_clean)
            and (not is_gen_w)
            and (LEAVES[leaf_idx]["id"] in set(rec.get("target_regions") or []))
        )
        pop = float(rec.get("popularity", 2.0)) + (0.7 if 5 <= len(ings) <= 12 else 0.0) + (0.4 * dist_sig_hits if is_local_v10 else 0.0)
        desc_out = rec.get("description", "")
        if is_local_v10 and rec.get("target_regions") and LEAVES[leaf_idx]["id"] not in set(rec.get("target_regions") or []):
            desc_out = ""
        parsed.append((
            title, norm_title_key(title), leaf_idx, ings, techs, textures,
            fmt_idx, base_idx, course_idx, craft_idx, arch_idx, flavor, cook_mins, veg,
            is_cat_clean, pop, auth_score, desc_out, is_v10_thin_boost,
        ))
    return parsed, rej_t, rej_c


# ---------------------------------------------------------------------------
# 6. Main V9 Corpus Build Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Build FlavorNet-V9 training & catalog corpus")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    ap.add_argument("--skip-corbt", action="store_true", help="Fast smoke test skipping 2.14M corbt stream")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    print(f"=== Step 1: Loading ALL Raw Corpora -> {N_LEAVES} Leaves / {N_COUNTRIES} Countries / {len(CONT_IDS)} Continents ===", flush=True)
    print(f"  Hierarchy: {HIER_PATH}", flush=True)

    all_curated_raw: List[Dict] = []
    # Highest-priority V10 translated local-language + V9 hyperregional harvests!
    all_curated_raw += load_scraped_jsonl(
        RAW_DIR / "scraped_v10_local_en.jsonl",
        popularity=5.2,
        default_tier="regional_strict",
        is_local_v10=True,
    )
    all_curated_raw += load_scraped_jsonl(RAW_DIR / "scraped_v9_west.jsonl", popularity=4.9, default_tier="regional_strict")
    all_curated_raw += load_scraped_jsonl(RAW_DIR / "scraped_v9_east.jsonl", popularity=4.9, default_tier="regional_strict")
    all_curated_raw += load_scraped_jsonl(RAW_DIR / "scraped_v8_us_ru.jsonl", popularity=4.6, default_tier="regional_strict")
    all_curated_raw += load_rurecipes_93k(max_rows=32_000)
    all_curated_raw += load_scraped_jsonl(RAW_DIR / "scraped_v7.jsonl", popularity=4.4, default_tier="regional_strict")
    all_curated_raw += load_scraped_jsonl(RAW_DIR / "scraped_v6.jsonl", popularity=3.9, default_tier="regional_strict")
    all_curated_raw += load_scraped_jsonl(RAW_DIR / "scraped_v5.jsonl", popularity=3.8, default_tier="regional_strict")
    all_curated_raw += load_v5_hf_datasets()
    all_curated_raw += load_scraped_jsonl(RAW_DIR / "scraped_v4.jsonl", popularity=3.6, default_tier="regional_strict")
    all_curated_raw += load_multilingual_and_web_records()
    all_curated_raw += load_legacy_base_datasets()

    print(f"  Total non-corbt raw recipes to filter into {N_LEAVES} leaves: {len(all_curated_raw):,} (across {args.workers} workers)", flush=True)

    t_f0 = time.time()
    curated_parsed: List[Tuple] = []
    rejected_title = 0
    rejected_classify = 0
    chunk_size = 4096
    chunks = [all_curated_raw[i : i + chunk_size] for i in range(0, len(all_curated_raw), chunk_size)]
    with mp.Pool(processes=args.workers) as pool:
        for p_rows, rt, rc in pool.imap(_parse_curated_batch, chunks):
            curated_parsed.extend(p_rows)
            rejected_title += rt
            rejected_classify += rc

    print(
        f"  Classified clean non-corbt recipes: {len(curated_parsed):,} in {time.time()-t_f0:.1f}s "
        f"(rejected_title={rejected_title:,}, rejected_auth/foreign={rejected_classify:,})",
        flush=True,
    )

    print(f"\n=== Step 2: Streaming corbt/all-recipes -> {N_LEAVES} Leaves ===", flush=True)
    corbt_parsed = [] if args.skip_corbt else stream_corbt(n_workers=args.workers)

    ing_counter: collections.Counter = collections.Counter()
    for r in curated_parsed:
        for ci in r[3]:
            ing_counter[ci] += 1
    for r in corbt_parsed:
        for ci in r[3]:
            ing_counter[ci] += 1

    total_classified = len(curated_parsed) + len(corbt_parsed)
    print(f"\n  TOTAL STRICT-AUTHENTIC {N_LEAVES}-LEAF TRAINING CORPUS: {total_classified:,} real recipes!", flush=True)

    # -----------------------------------------------------------------------
    # Step 3: Build 1,024 Canonical Multilingual Ingredient Vocab
    # -----------------------------------------------------------------------
    N_ING = 1024
    print(f"\n=== Step 3: Building {N_ING}-ingredient vocab (D_struct=1088, D_in=1344) ===", flush=True)
    anchors = load_curated_anchors()
    core_keep: Set[str] = set(T.INGREDIENT_SENSORY.keys())
    for anc in anchors:
        core_keep.update(anc["ings"])
    sig_keep: Set[str] = set()
    for lf in LEAVES:
        for s in lf["signatureIngredients"]:
            c = MV.canonicalize_ingredient_v6(str(s))
            if c:
                sig_keep.add(c)

    selected_ings: List[str] = []
    seen_vocab: Set[str] = set()
    ban_vocab = {"salt pepper", "salt and pepper", "pepper", "salt", "water", "oil"} | OHR.BAN_VOCAB_EXTRA | OHR.BAN_VOCAB_EXTRA

    def _try_add(ing: str) -> None:
        if len(selected_ings) >= N_ING:
            return
        if not ing or ing in seen_vocab or ing in ban_vocab:
            return
        if not (2 <= len(ing) <= 26) or re.search(r"[^a-z\s'-]", ing):
            return
        seen_vocab.add(ing)
        selected_ings.append(ing)

    # 1. Core sensory + anchor ingredients (sorted by corpus frequency DESC)
    for ing in sorted(core_keep, key=lambda x: (-ing_counter[x], x)):
        _try_add(ing)
    # 2. High-signal hyperregional signature ingredients (sorted by corpus frequency DESC)
    for ing in sorted(sig_keep, key=lambda x: (-ing_counter[x], x)):
        if ing_counter[ing] >= 2:
            _try_add(ing)
    # 3. Remaining slots filled by most common canonical ingredients across the global corpus
    for ing, cnt in ing_counter.most_common(5000):
        if len(selected_ings) >= N_ING:
            break
        if cnt < 3:
            break
        _try_add(ing)
    # 4. Backfill from remaining signature ingredients if corpus was tiny
    if len(selected_ings) < N_ING:
        for ing in sorted(sig_keep):
            _try_add(ing)

    assert len(selected_ings) == N_ING, f"Expected {N_ING} ingredients, got {len(selected_ings)}"
    ing_to_idx = {ing: i for i, ing in enumerate(selected_ings)}
    D_STRUCT = N_ING + 24 + 16 + 20 + 4  # 1088 exact

    df_counts = np.ones(D_STRUCT, dtype=np.float64)
    leaf_ing_counts = np.ones((N_LEAVES, N_ING), dtype=np.float64) * 0.5
    leaf_totals = np.ones(N_LEAVES, dtype=np.float64) * 6.0

    def accum(rows):
        for r in rows:
            li = r[2]
            leaf_totals[li] += 1.0
            for ci in r[3]:
                idx = ing_to_idx.get(ci)
                if idx is not None:
                    df_counts[idx] += 1.0
                    leaf_ing_counts[li, idx] += 1.0
            for ti in r[4]:
                df_counts[N_ING + ti] += 1.0
            df_counts[N_ING + 24 + r[6]] += 1.0
            for txi in r[5]:
                df_counts[N_ING + 40 + txi] += 1.0
            df_counts[N_ING + 60 + r[8]] += 1.0

    accum(curated_parsed)
    accum(corbt_parsed)

    idf = np.log((total_classified + 1.0) / df_counts) + 1.0
    idf[:N_ING] = np.clip(idf[:N_ING], 1.0, 6.5) / 3.2
    idf[N_ING : N_ING + 24] = 0.85
    idf[N_ING + 24 : N_ING + 40] = 1.50
    idf[N_ING + 40 : N_ING + 60] = 0.70
    idf[N_ING + 60 : D_STRUCT] = 1.40
    idf = idf.astype(np.float32)

    p_global = (df_counts[:N_ING] / (total_classified + 1.0))[None, :]
    p_given_l = leaf_ing_counts / leaf_totals[:, None]
    reg_specificity = np.log((p_given_l + 1e-4) / (p_global + 1e-4)).astype(np.float32)

    # -----------------------------------------------------------------------
    # Step 4: Curate Authenticity-First V9 Global Catalog (~28k–32k dishes)
    # -----------------------------------------------------------------------
    print(f"\n=== Step 4: Curating V9 Catalog across ALL {N_LEAVES} leaves ({N_COUNTRIES} countries) ===", flush=True)
    catalog: List[Dict] = []
    used_keys: Set[Tuple[int, str]] = set()
    used_global_canon: Set[str] = set()
    used_global_audit_canon: Set[str] = set()
    used_global_collapsed: Set[str] = set()
    used_country_demonym: Set[Tuple[str, str]] = set()
    used_country_sorted: Set[Tuple[str, str]] = set()
    used_country_coll_sorted: Set[Tuple[str, str]] = set()
    used_titles_lower: Set[str] = set()
    featured_ids: List[int] = []
    FEATURED_NAMES = {
        "Butter Chicken", "Penang Asam Laksa", "Ayam Buah Keluak", "Sarawak Laksa",
        "Rendang Padang", "Mapo Tofu", "Tonkotsu Ramen", "Pho Bo",
        "Cacio e Pepe", "Coq au Vin", "Ukrainian Borscht", "Polish Pierogi Ruskie",
        "Hungarian Chicken Paprikash", "Uzbek Lamb Plov", "Ghormeh Sabzi",
        "Jollof Rice", "Cape Malay Bobotie", "Kenyan Nyama Choma",
        "Bahian Moqueca de Peixe", "Oaxacan Mole Negro", "Tacos al Pastor",
        "Quebecois Poutine", "Hawaiian Ahi Poke Bowl", "Australian Beef Meat Pie",
        "New Zealand Pavlova", "Buryat Buuzy Dumplings", "Fijian Kokoda",
        "Philly Cheesesteak", "Maryland Lump Crab Cakes", "Charleston Shrimp and Grits",
        "Detroit-Style Square Pizza", "Kansas City Burnt Ends", "San Francisco Cioppino",
        "Karelian Kalitki Rye Pies", "Torzhok Pozharsky Chicken Cutlets", "Kaliningrad Konigsberger Klopse",
    }

    def _is_catalog_dup(name: str, li: int, cid: str) -> bool:
        t_low = name.lower()
        nk = norm_title_key(name)
        ak = AUDIT.canonical_dish_key(name)
        ck_col = OHR.space_collapsed_dedup_key(name)
        ck_dem = OHR.canonical_dedup_key(name, strip_demonyms=True)
        ck_srt = OHR.sorted_token_dedup_key(name)
        ck_ccs = OHR.country_collapsed_sorted_key(name)
        if t_low in used_titles_lower or (li, nk) in used_keys:
            return True
        if len(nk) >= 4 and nk in used_global_canon:
            return True
        if len(ak) >= 4 and ak in used_global_audit_canon:
            return True
        if len(ck_col) >= 5 and ck_col in used_global_collapsed:
            return True
        if len(ck_dem) >= 4 and (cid, ck_dem) in used_country_demonym:
            return True
        if len(ck_srt) >= 5 and (cid, ck_srt) in used_country_sorted:
            return True
        if len(ck_ccs) >= 5 and (cid, ck_ccs) in used_country_coll_sorted:
            return True
        return False

    def add_to_catalog(entry: Dict, is_featured: bool = False) -> bool:
        raw_n = _sanitize_ascii_dashes_and_ctrl(entry["name"]).replace("—", "-").replace("–", "-")
        entry["name"] = OHR.apply_title_cleanup(raw_n)
        if not entry["name"] or _NON_LATIN_SCRIPT_RE.search(entry["name"]):
            return False
        if OHR.is_oddity_or_non_dish(entry["name"], entry["ings"]):
            return False
        t_low = entry["name"].lower()
        nk = norm_title_key(entry["name"])
        ck_col = OHR.space_collapsed_dedup_key(entry["name"])
        ck_dem = OHR.canonical_dedup_key(entry["name"], strip_demonyms=True)
        ck_srt = OHR.sorted_token_dedup_key(entry["name"])
        li = entry["reg_idx"]
        lf = LEAVES[li]
        cid = lf["countryId"]
        if has_foreign_conflict(entry["name"], cid, lf["id"], entry["ings"]):
            return False
        if violates_muslim_pork_guard(entry["name"], entry["ings"], lf["id"], cid):
            return False
        if _is_catalog_dup(entry["name"], li, cid):
            return False
        v_ings = [ing_to_idx[i] for i in entry["ings"] if i in ing_to_idx]
        if len(v_ings) < 3:
            return False
        hero_ing_names = [selected_ings[idx] for idx in v_ings[:12]]
        blurb_clean = clean_blurb(
            entry.get("blurb", ""),
            entry["name"],
            T.FORMAT_LABELS[entry["fmt_idx"]],
            [T.TECH_LABELS[ti] for ti in entry["techs"][:3]],
            hero_ing_names,
            entry["flavor"],
            fmt_idx=entry["fmt_idx"],
            leaf_name=lf["name"],
            country_name=lf["countryName"],
        )
        entry["blurb"] = blurb_clean
        entry["cook_mins"] = OHR.clamp_cook_minutes(entry.get("cook_mins", 35))
        dish_id = len(catalog)
        entry["id"] = dish_id
        entry["ing_ids"] = v_ings[:12]
        entry["all_ings"] = entry["ings"][:16]
        entry["ings"] = hero_ing_names
        catalog.append(entry)
        used_titles_lower.add(t_low)
        used_keys.add((li, nk))
        if len(nk) >= 4:
            used_global_canon.add(nk)
        ak = AUDIT.canonical_dish_key(entry["name"])
        if len(ak) >= 4:
            used_global_audit_canon.add(ak)
        if len(ck_col) >= 5:
            used_global_collapsed.add(ck_col)
        if len(ck_dem) >= 4:
            used_country_demonym.add((cid, ck_dem))
        if len(ck_srt) >= 5:
            used_country_sorted.add((cid, ck_srt))
        ck_ccs = OHR.country_collapsed_sorted_key(entry["name"])
        if len(ck_ccs) >= 5:
            used_country_coll_sorted.add((cid, ck_ccs))
        if is_featured:
            featured_ids.append(dish_id)
        return True

    for anc in anchors:
        li = anc["reg_idx"]
        tech_idxs = [T.TECH_TO_IDX[tk] for tk in anc["techs"] if tk in T.TECH_TO_IDX]
        fmt_idx, base_idx = T.classify_format_and_base(anc["name"], anc["ings"], tech_idxs)
        course_idx, craft_idx = MV.classify_course_and_craft(anc["name"], anc["ings"], tech_idxs, fmt_idx, base_idx)
        fmt_idx, course_idx = OHR.reclassify_savory_override(anc["name"], anc["ings"], fmt_idx, course_idx)
        if course_idx != 3 and base_idx == 7:
            base_idx = 5
        arch_idx = MV.classify_archetype(anc["name"], anc["ings"], tech_idxs, fmt_idx, base_idx, course_idx, craft_idx)
        textures = T.extract_textures(anc["name"], anc["blurb"], anc["ings"])
        flavor = T.compute_sensory_profile(anc["ings"], tech_idxs)
        add_to_catalog({
            "name": anc["name"], "reg_idx": li, "ings": anc["ings"], "techs": tech_idxs,
            "textures": textures, "fmt_idx": fmt_idx, "base_idx": base_idx,
            "course_idx": course_idx, "craft_idx": craft_idx, "arch_idx": arch_idx,
            "flavor": flavor, "cook_mins": anc["cook"],
            "veg": T.is_vegetarian_dish(anc["name"], anc["ings"]),
            "blurb": anc["blurb"], "popularity": 10.0,
        }, is_featured=(anc["name"] in FEATURED_NAMES))

    per_leaf_cands: List[List[Tuple]] = [[] for _ in range(N_LEAVES)]
    per_leaf_v10_boost: List[List[Tuple]] = [[] for _ in range(N_LEAVES)]
    for r in curated_parsed:
        item_t = (r[16], r[15], r[0], r[1], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[17])
        if r[14]:
            per_leaf_cands[r[2]].append(item_t)
        elif len(r) > 18 and r[18]:
            per_leaf_v10_boost[r[2]].append(item_t)
    for r in corbt_parsed:
        if r[14]:
            per_leaf_cands[r[2]].append((r[16], r[15], r[0], r[1], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], ""))

    # Global winner-takes-all per canonical dish key so cross-region duplicates ALWAYS go to their single best home leaf!
    best_leaf_for_canon: Dict[str, Tuple[float, float, int, int]] = {}
    for li in range(N_LEAVES):
        for item in per_leaf_cands[li]:
            nk_c = item[3]
            if len(nk_c) >= 4:
                sc_triple = (round(item[0], 2), item[1], -len(item[2]))
                prev = best_leaf_for_canon.get(nk_c)
                if prev is None or sc_triple > (prev[0], prev[1], prev[2]):
                    best_leaf_for_canon[nk_c] = (sc_triple[0], sc_triple[1], sc_triple[2], li)

    # Budget-calibrated per-leaf cap (~20.5k–23.5k dishes -> comfortably <= 12 MB raw / <= 6 MB gzip!)
    scale_cap = 450.0 / max(320.0, float(N_LEAVES))
    v10_thin_added = 0
    for li in range(N_LEAVES):
        lf = LEAVES[li]
        cid = lf["countryId"]
        prom = int(lf["prominence"])
        base_target = 135 if prom >= 5 else (110 if prom == 4 else (88 if prom == 3 else 65))
        target = max(55, int(round(base_target * scale_cap)))
        pool = per_leaf_cands[li]
        pool.sort(key=lambda x: (round(x[0], 2), x[1], -len(x[2])), reverse=True)
        craft_kept: Dict[int, List[Set[str]]] = collections.defaultdict(list)
        craft_counts: collections.Counter = collections.Counter()
        added_l = sum(1 for c in catalog if c["reg_idx"] == li)

        for craft_cap in (26, 75):
            for item in pool:
                if added_l >= target:
                    break
                auth_s, pop, title, nk, ings, techs, textures, fmt_idx, base_idx, course_idx, craft_idx, arch_idx, flavor, cook_mins, veg, desc = item
                if craft_counts[craft_idx] >= craft_cap:
                    continue
                if len(nk) >= 4:
                    winner = best_leaf_for_canon.get(nk)
                    if winner is not None and winner[3] != li:
                        continue
                if _is_catalog_dup(title, li, cid):
                    continue
                v_ings = [i for i in ings if i in ing_to_idx][:12]
                if len(v_ings) < 4:
                    continue
                ing_set = set(v_ings)
                if any(
                    (len(ing_set & prev) / max(1, len(ing_set | prev))) >= 0.80
                    for prev in craft_kept[craft_idx][-75:]
                ):
                    continue

                blurb = clean_blurb(
                    desc, title, T.FORMAT_LABELS[fmt_idx], [T.TECH_LABELS[ti] for ti in techs[:3]],
                    v_ings, flavor, fmt_idx=fmt_idx, leaf_name=lf["name"], country_name=lf["countryName"],
                )
                if add_to_catalog({
                    "name": title, "reg_idx": li, "ings": ings, "techs": techs[:3], "textures": textures,
                    "fmt_idx": fmt_idx, "base_idx": base_idx, "course_idx": course_idx, "craft_idx": craft_idx,
                    "arch_idx": arch_idx, "flavor": flavor, "cook_mins": cook_mins, "veg": veg,
                    "blurb": blurb, "popularity": pop,
                }):
                    craft_kept[craft_idx].append(ing_set)
                    craft_counts[craft_idx] += 1
                    added_l += 1

        # Thin-leaf boost pass: promote authentic V10 local-language translated recipes for thin leaves
        thin_target_sig = min(target, 28)
        thin_target_any = min(target, 14)
        if added_l < thin_target_sig and per_leaf_v10_boost[li]:
            boost_pool = per_leaf_v10_boost[li]
            boost_pool.sort(key=lambda x: (len(set(x[4]) & _LEAF_DISTINCT_SIG_INGS[li]) > 0, round(x[0], 2), x[1], -len(x[2])), reverse=True)
            for item in boost_pool:
                if added_l >= thin_target_sig:
                    break
                auth_s, pop, title, nk, ings, techs, textures, fmt_idx, base_idx, course_idx, craft_idx, arch_idx, flavor, cook_mins, veg, desc = item
                has_sig = bool(set(ings) & _LEAF_DISTINCT_SIG_INGS[li])
                if not has_sig and added_l >= thin_target_any:
                    continue
                if _is_catalog_dup(title, li, cid):
                    continue
                v_ings = [i for i in ings if i in ing_to_idx][:12]
                if len(v_ings) < 4:
                    continue
                ing_set = set(v_ings)
                if any(
                    (len(ing_set & prev) / max(1, len(ing_set | prev))) >= 0.80
                    for prev in craft_kept[craft_idx][-75:]
                ):
                    continue
                blurb = clean_blurb(
                    desc, title, T.FORMAT_LABELS[fmt_idx], [T.TECH_LABELS[ti] for ti in techs[:3]],
                    v_ings, flavor, fmt_idx=fmt_idx, leaf_name=lf["name"], country_name=lf["countryName"],
                )
                if add_to_catalog({
                    "name": title, "reg_idx": li, "ings": ings, "techs": techs[:3], "textures": textures,
                    "fmt_idx": fmt_idx, "base_idx": base_idx, "course_idx": course_idx, "craft_idx": craft_idx,
                    "arch_idx": arch_idx, "flavor": flavor, "cook_mins": cook_mins, "veg": veg,
                    "blurb": blurb, "popularity": pop,
                }):
                    craft_kept[craft_idx].append(ing_set)
                    craft_counts[craft_idx] += 1
                    added_l += 1
                    v10_thin_added += 1

    print(f"  V10 thin-leaf local-language booster added: {v10_thin_added:,} real dishes", flush=True)

    # Zero-Empty-Leaf Iconic Authentic Guarantee (min >= 6 authentic dishes per leaf!)
    cat_lc = collections.Counter(d["reg_idx"] for d in catalog)
    seeded_count = 0
    for li, lf in enumerate(LEAVES):
        if cat_lc[li] >= 6:
            continue
        cid = lf["countryId"]
        # First pull any clean authentic backup candidate from scraped pools (relaxing only craft/Jaccard, NEVER origin/oddity/pork/dedup!)
        for backup_pool in (per_leaf_cands[li], per_leaf_v10_boost[li]):
            for item in backup_pool:
                if cat_lc[li] >= 6:
                    break
                auth_s, pop, title, nk, ings, techs, textures, fmt_idx, base_idx, course_idx, craft_idx, arch_idx, flavor, cook_mins, veg, desc = item
                if _is_catalog_dup(title, li, cid):
                    continue
                v_ings = [i for i in ings if i in ing_to_idx][:12]
                if len(v_ings) < 3:
                    continue
                blurb = clean_blurb(
                    desc, title, T.FORMAT_LABELS[fmt_idx], [T.TECH_LABELS[ti] for ti in techs[:3]],
                    v_ings, flavor, fmt_idx=fmt_idx, leaf_name=lf["name"], country_name=lf["countryName"],
                )
                if add_to_catalog({
                    "name": title, "reg_idx": li, "ings": ings, "techs": techs[:3], "textures": textures,
                    "fmt_idx": fmt_idx, "base_idx": base_idx, "course_idx": course_idx, "craft_idx": craft_idx,
                    "arch_idx": arch_idx, "flavor": flavor, "cook_mins": cook_mins, "veg": veg,
                    "blurb": blurb, "popularity": pop,
                }):
                    cat_lc[li] += 1

        if cat_lc[li] >= 6:
            continue

        sig_ings = [OHR.postclean_canonical_ingredient(MV.canonicalize_ingredient_v6(str(s))) for s in lf["signatureIngredients"]]
        sig_ings = [s for s in dict.fromkeys(sig_ings) if s and s in ing_to_idx]
        if len(sig_ings) < 5:
            for extra in ("onion", "garlic", "tomato", "rice", "lemon", "olive oil"):
                if extra in ing_to_idx and extra not in sig_ings:
                    sig_ings.append(extra)
        for d_idx, dish_name in enumerate(lf["iconicDishes"]):
            if cat_lc[li] >= 6:
                break
            raw_dn = re.sub(r"\s*\([^)]*\)", "", str(dish_name)).replace(" & ", " and ").strip()
            d_clean = clean_display_title(raw_dn)
            if not d_clean:
                continue
            if V9_BANNED_TITLE_RE.search(d_clean) or AUDIT.has_personal_possessive(d_clean):
                d_clean = re.sub(r"\b\w+'s\b", "", LEADING_FILLER_STRIP_RE.sub("", d_clean)).strip()
            if not d_clean or len(d_clean) < 3 or not is_readable_latin_title(d_clean):
                continue
            if OHR.is_oddity_or_non_dish(d_clean):
                continue
            if OHR.violates_canonical_origin(d_clean, lf["id"], cid):
                continue
            rot = d_idx % max(1, min(3, len(sig_ings)))
            d_ings = list(dict.fromkeys(sig_ings[rot:] + sig_ings[:rot]))[:8]
            d_low = d_clean.lower()
            for hint_w, hint_ing in (
                ("fish", "white fish"), ("salmon", "salmon"), ("crab", "crab"), ("lobster", "lobster"),
                ("shrimp", "shrimp"), ("prawn", "shrimp"), ("chicken", "chicken"), ("beef", "beef"),
                ("lamb", "lamb"), ("mutton", "lamb"), ("goat", "goat"), ("pork", "pork"),
                ("rice", "rice"), ("noodle", "noodle"), ("potato", "potato"), ("taro", "taro"),
                ("cassava", "cassava"), ("coconut", "coconut milk"), ("banana", "banana"), ("plantain", "plantain"),
                ("bread", "flour"), ("cake", "flour"), ("pie", "flour"), ("dumpling", "flour"),
            ):
                if hint_w in d_low and hint_ing in ing_to_idx and hint_ing not in d_ings:
                    if not (hint_ing == "pork" and violates_muslim_pork_guard(d_clean, [hint_ing], lf["id"], cid)):
                        d_ings = [hint_ing] + d_ings[:7]
            if violates_muslim_pork_guard(d_clean, d_ings, lf["id"], cid):
                d_ings = [x for x in d_ings if x not in AUDIT.PORK_INGS]
                if AUDIT.PORK_RE.search(d_clean) or len(d_ings) < 3:
                    continue

            techs = T.extract_techniques(d_clean, "", d_ings) or [T.TECH_TO_IDX.get("simmer", 0)]
            textures = T.extract_textures(d_clean, "", d_ings)
            fmt_idx, base_idx = T.classify_format_and_base(d_clean, d_ings, techs)
            course_idx, craft_idx = MV.classify_course_and_craft(d_clean, d_ings, techs, fmt_idx, base_idx)
            fmt_idx, course_idx = OHR.reclassify_savory_override(d_clean, d_ings, fmt_idx, course_idx)
            if course_idx != 3 and base_idx == 7:
                base_idx = 5
            arch_idx = MV.classify_archetype(d_clean, d_ings, techs, fmt_idx, base_idx, course_idx, craft_idx)
            flavor = T.compute_sensory_profile(d_ings, techs)
            blurb = clean_blurb(
                "", d_clean, T.FORMAT_LABELS[fmt_idx], [T.TECH_LABELS[ti] for ti in techs[:3]],
                d_ings, flavor, fmt_idx=fmt_idx, leaf_name=lf["name"], country_name=lf["countryName"],
            )
            if add_to_catalog({
                "name": d_clean, "reg_idx": li, "ings": d_ings, "techs": techs[:3], "textures": textures,
                "fmt_idx": fmt_idx, "base_idx": base_idx, "course_idx": course_idx, "craft_idx": craft_idx,
                "arch_idx": arch_idx, "flavor": flavor, "cook_mins": 40,
                "veg": T.is_vegetarian_dish(d_clean, d_ings), "blurb": blurb, "popularity": 6.0,
            }):
                cat_lc[li] += 1
                seeded_count += 1

    smallest = sorted((cat_lc[i], LEAVES[i]["id"]) for i in range(N_LEAVES))[:10]
    print(f"  Final curated V9 catalog: {len(catalog):,} dishes across ALL {N_LEAVES} leaves ({N_COUNTRIES} countries)! (iconic anchors={seeded_count})", flush=True)
    print("  Smallest leaves:", ", ".join(f"{lid}={cnt}" for cnt, lid in smallest), flush=True)

    # Compute precomputed hyperregional specificity score [0,1] for every catalog dish!
    cat_arch = np.asarray([d["arch_idx"] for d in catalog], dtype=np.uint8)
    cat_reg_spec = np.zeros(len(catalog), dtype=np.float32)
    for ci_d, d in enumerate(catalog):
        li = d["reg_idx"]
        pos_specs = [float(reg_specificity[li, iid]) for iid in d["ing_ids"] if reg_specificity[li, iid] > 0]
        mean_spec = math.tanh((sum(pos_specs) / max(1, len(pos_specs))) / 1.8) if pos_specs else 0.0
        sig_hits = len(set(d["ings"]) & _LEAF_DISTINCT_SIG_INGS[li])
        sig_score = min(1.0, sig_hits / 2.5)
        title_native = 1.0 if _LEAF_NATIVE_KW_REGEX[li].search(d["name"]) else 0.0
        cat_reg_spec[ci_d] = float(np.clip(0.45 * title_native + 0.35 * mean_spec + 0.20 * sig_score, 0.0, 1.0))

    # -----------------------------------------------------------------------
    # Step 5: Encode CSR [1088] + int8 UTF-8 char-hash [256] + Title-Disjoint Val Split
    # -----------------------------------------------------------------------
    print(f"\n=== Step 5: Encoding CSR [{D_STRUCT}] + int8 256-d UTF-8 char-hash + 5% Held-Out Split ===", flush=True)
    HASH_MAX = 0.55
    HASH_SCALE = np.float32(HASH_MAX / 127.0)
    LOG_COOK_CAP = math.log1p(240.0)

    def _is_val_key(nk: str) -> bool:
        h = int(hashlib.blake2b(nk.encode("utf-8"), digest_size=4).hexdigest(), 16)
        return (h % 20) == 0  # deterministic 5% title-disjoint held-out validation split!

    def encode_rows(rows_iter, n_expected: int):
        indptr = np.zeros(n_expected + 1, dtype=np.int32)
        indices_list: List[int] = []
        data_list: List[float] = []
        hash_q = np.zeros((n_expected, 256), dtype=np.int8)
        y_reg = np.zeros(n_expected, dtype=np.int32)
        y_ctry = np.zeros(n_expected, dtype=np.int32)
        y_mac = np.zeros(n_expected, dtype=np.int32)
        y_flav = np.zeros((n_expected, 6), dtype=np.float32)
        y_fmt = np.zeros(n_expected, dtype=np.int32)
        y_base = np.zeros(n_expected, dtype=np.int32)
        y_course = np.zeros(n_expected, dtype=np.int32)
        y_craft = np.zeros(n_expected, dtype=np.int32)
        y_arch = np.zeros(n_expected, dtype=np.int32)
        y_log_cook = np.zeros(n_expected, dtype=np.float32)
        is_val = np.zeros(n_expected, dtype=np.bool_)

        for i, r in enumerate(rows_iter):
            nk, li, ings, techs, textures, fmt_idx, base_idx, course_idx, craft_idx, arch_idx, flavor, cook_mins, force_train = r
            feats: Dict[int, float] = {}
            for ci in ings:
                idx = ing_to_idx.get(ci)
                if idx is not None:
                    feats[idx] = float(idf[idx])
            for ti in techs:
                feats[N_ING + ti] = float(idf[N_ING + ti])
            feats[N_ING + 24 + fmt_idx] = float(idf[N_ING + 24 + fmt_idx])
            for txi in textures:
                feats[N_ING + 40 + txi] = float(idf[N_ING + 40 + txi])
            feats[N_ING + 60 + course_idx] = float(idf[N_ING + 60 + course_idx])

            norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
            for kf in sorted(feats.keys()):
                indices_list.append(kf)
                data_list.append(feats[kf] / norm)
            indptr[i + 1] = len(indices_list)

            hv = MV.char_ngram_hash_256(ings, scale=HASH_MAX)
            hash_q[i] = np.clip(np.round(hv / HASH_SCALE), -127, 127).astype(np.int8)

            y_reg[i] = li
            y_ctry[i] = LEAF_COUNTRY_IDX[li]
            y_mac[i] = LEAF_CONT_IDX[li]
            y_flav[i] = flavor
            y_fmt[i] = fmt_idx
            y_base[i] = base_idx
            y_course[i] = course_idx
            y_craft[i] = craft_idx
            y_arch[i] = arch_idx
            y_log_cook[i] = min(1.0, math.log1p(max(1, int(cook_mins))) / LOG_COOK_CAP)
            is_val[i] = False if force_train else _is_val_key(nk)

        return (
            np.asarray(data_list, dtype=np.float32),
            np.asarray(indices_list, dtype=np.int32),
            indptr, hash_q, y_reg, y_ctry, y_mac, y_flav, y_fmt, y_base, y_course, y_craft, y_arch, y_log_cook, is_val,
        )

    def train_iter():
        for r in curated_parsed:
            yield (r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], False)
        for r in corbt_parsed:
            yield (r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], False)
        for d in catalog:
            nk = norm_title_key(d["name"])
            # Keep catalog entries in same title-disjoint bucket so zero train/val leakage!
            yield (nk, d["reg_idx"], d["all_ings"], d["techs"], d["textures"], d["fmt_idx"], d["base_idx"], d["course_idx"], d["craft_idx"], d["arch_idx"], d["flavor"], d["cook_mins"], False)

    n_train = len(curated_parsed) + len(corbt_parsed) + len(catalog)
    t_enc = time.time()
    (
        tr_data, tr_indices, tr_indptr, tr_hash_q,
        y_reg, y_ctry, y_mac, y_flav, y_fmt, y_base, y_course, y_craft, y_arch, y_log_cook, is_val,
    ) = encode_rows(train_iter(), n_train)
    print(
        f"  Encoded {n_train:,} rows in {time.time()-t_enc:.1f}s "
        f"(train={int((~is_val).sum()):,} / held-out val={int(is_val.sum()):,}, CSR nnz={len(tr_data):,})",
        flush=True,
    )

    def cat_iter():
        for d in catalog:
            yield (norm_title_key(d["name"]), d["reg_idx"], d["all_ings"], d["techs"], d["textures"], d["fmt_idx"], d["base_idx"], d["course_idx"], d["craft_idx"], d["arch_idx"], d["flavor"], d["cook_mins"], True)

    cat_data, cat_indices, cat_indptr, cat_hash_q, *_ = encode_rows(cat_iter(), len(catalog))

    np.savez(
        out_dir / "train_data_v9.npz",
        tr_data=tr_data, tr_indices=tr_indices, tr_indptr=tr_indptr,
        tr_hash_q=tr_hash_q, hash_scale=HASH_SCALE,
        y_region=y_reg, y_country=y_ctry, y_macro=y_mac, y_flavor=y_flav,
        y_format=y_fmt, y_base=y_base, y_course=y_course, y_craft=y_craft,
        y_archetype=y_arch, y_log_cook=y_log_cook, is_val=is_val,
        cat_data=cat_data, cat_indices=cat_indices, cat_indptr=cat_indptr,
        cat_hash_q=cat_hash_q, cat_archetype=cat_arch, cat_reg_spec=cat_reg_spec,
        idf=idf, reg_specificity=reg_specificity,
    )

    all_syns = dict(T.INGREDIENT_SYNONYMS)
    all_syns.update(MV.MULTILINGUAL_INGREDIENT_MAP)
    browser_synonyms = {k: ing_to_idx[v] for k, v in all_syns.items() if v in ing_to_idx and k != v}

    cat_ing_freq = [0] * N_ING
    for d in catalog:
        for idx in d["ing_ids"]:
            cat_ing_freq[idx] += 1

    with open(out_dir / "vocab_v9.json", "w", encoding="utf-8") as f:
        json.dump({
            "d_in": D_STRUCT + 256,
            "d_struct": D_STRUCT,
            "n_regions": N_LEAVES,
            "n_countries": N_COUNTRIES,
            "n_macros": len(CONT_IDS),
            "n_archetypes": len(MV.ARCHETYPES_24),
            "ingredients": selected_ings,
            "ing_counts": cat_ing_freq,
            "techniques": T.TECH_LABELS,
            "formats": T.FORMAT_LABELS,
            "bases": T.BASE_LABELS,
            "archetypes": [{"id": aid, "label": lbl} for aid, lbl in MV.ARCHETYPES_24],
            "synonyms": browser_synonyms,
            "featured_ids": featured_ids,
        }, f, ensure_ascii=False)

    for d in catalog:
        d.pop("all_ings", None)
    with open(out_dir / "catalog_v9.json", "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False)

    with open(out_dir / "leaves_v9.json", "w", encoding="utf-8") as f:
        json.dump(LEAVES, f, ensure_ascii=False)

    # Print archetype balance summary
    arch_dist = collections.Counter(int(a) for a in cat_arch)
    top_arch = ", ".join(f"{MV.ARCHETYPES_24[k][0]}={v}" for k, v in arch_dist.most_common(8))
    print(f"  Catalog top archetypes: {top_arch}", flush=True)
    print(f"\n[DONE] Built V9 corpus ({N_LEAVES} leaves / {N_COUNTRIES} countries / {n_train:,} train rows / {len(catalog):,} catalog dishes) in {time.time()-t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
