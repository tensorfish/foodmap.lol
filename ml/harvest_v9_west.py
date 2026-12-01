"""
foodmap.lol V9 — Hyperregional Western Hemisphere + Europe + Africa + Oceania Recipe Harvester
Strictly owns:
  - ml/harvest_v9_west.py
  - ml/SCRAPE_MANIFEST_V9_WEST.json
  - ml/raw/scraped_v9_west.jsonl

4-Stage Polite Multi-Source Architecture:
  Stage 1: Full-sitemap indexing & precision per-leaf URL matching across 12 encyclopedic
           195-country sites + 101 live-verified regional specialist sites (JSON-LD + clean HTML).
  Stage 2: Wikibooks Cookbook MediaWiki API (direct iconic-dish & regional category search).
  Stage 3: YouTube regional cooking creators via yt-dlp public metadata (--skip-download,
           strictly parses real >=4-ingredient lists from video descriptions; aborts YouTube
           immediately on any 429/bot-check without bypassing).
  Stage 4: Wikipedia Culinary Infobox + Preparation MediaWiki API last-mile gap filler ONLY
           for ultra-rare territories/leaves still below target floor after Stages 1-3.

Strict Authenticity Gate:
  - Real ingredients >= 4 (excluding section headers)
  - Clean English/romanized dish titles (zero Cyrillic/CJK/Arabic/Greek script)
  - ZERO clickbait, diet buzzwords, appliance shortcuts, personal possessives, or roundups
  - ZERO explicit foreign-country leaks
  - Strict pork-free firewall for Muslim-majority regions/countries
  - Polite crawling: clean User-Agent, per-host rate limiting, 9s timeout, skips 401/403/404/429/503.
"""

from __future__ import annotations

import argparse
import collections
import html
import json
import re
import subprocess
import sys
import threading
import time
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import requests

ML_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = ML_DIR / "SCRAPE_MANIFEST_V9_WEST.json"
TARGETS_PATH = ML_DIR / "HARVEST_TARGETS_V9.json"
HIER_PATH = ML_DIR / "WORLD_HIERARCHY_V9.json"
OUT_JSONL = ML_DIR / "raw" / "scraped_v9_west.jsonl"

UA = "Mozilla/5.0 (compatible; FoodmapLolHarvester/9.0; +open-culinary-research)"
WIKI_UA = "FoodmapLolHarvester/9.0 (https://foodmap.lol; open-culinary-research) python-requests"
HEADERS = {
    "User-Agent": UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# ---------------------------------------------------------------------------
# 1. Authenticity & Quality Firewalls (aligned with audit_atlas_v6/v7/v8)
# ---------------------------------------------------------------------------

BAD_URL_RE = re.compile(
    r"/(about|contact|privacy|terms|disclaimer|category|tag|author|page|search|shop|store|cookbook|"
    r"roundup|round-up|collection|meal-plan|best-\d+|top-\d+|\d+-best|\d+-recipes|\d+-ways|\d+-foods|"
    r"how-to-store|how-to-freeze|guide|travel|podcast|newsletter|subscribe|video|glossary|"
    r"frosting|icing|buttercream|spice-mix|spice-blend|seasoning-mix|dry-rub|salad-dressing|vinaigrette|"
    r"keto-|low-carb-|weight-watchers|air-fryer-|instant-pot-|crockpot-|slow-cooker-|thermomix-|"
    r"foods-to-try|what-to-eat|where-to-eat|restaurants-in|best-restaurants|things-to-do|hotels|itinerary)",
    re.I,
)

SEVERE_CLICKBAIT_RE = re.compile(
    r"\b("
    r"speedy|quick|quickest|easy|easiest|super easy|simplest|simple\b|"
    r"best ever|world'?s best|\bbest\b|ultimate|perfect|to die for|amazing|awesome|"
    r"incredible|insane|killer|crazy|mouthwatering|scrumptious|yummy|delicious|"
    r"foolproof|no[- ]fail|crowd[- ]pleasing|weeknight|busy[- ]day|lazy|cheater|shortcut|"
    r"copycat|fakeaway|restaurant[- ]style|better than|magic|miracle|heavenly|addictive|"
    r"crack\b|marry me|divorce|funeral|million dollar|dump\b|"
    r"one[- ]pot|one[- ]pan|one[- ]bowl|sheet[- ]pan|"
    r"\d+[- ]minute|\d+[- ]ingredient|five[- ]ingredient|three[- ]ingredient|four[- ]ingredient|"
    r"no[- ]bake|no[- ]cook|make[- ]ahead|freezer|meal[- ]prep|budget|everyday|"
    r"award[- ]winning|prize[- ]winning|blue ribbon|secret|ridiculously|insanely|seriously|literally|truly|"
    r"top \d+|best \d+|\d+ best|\d+ traditional|\d+ popular|\d+ famous|\d+ must[- ]try|"
    r"roundup|recipe collection|meal plan|grocery list|cooking guide"
    r")\b",
    re.I,
)

DIET_BUZZWORD_RE = re.compile(
    r"\b("
    r"keto|ketogenic|low[- ]carb|low[- ]fat|fat[- ]free|sugar[- ]free|gluten[- ]free|"
    r"dairy[- ]free|grain[- ]free|nut[- ]free|egg[- ]free|oil[- ]free|guilt[- ]free|"
    r"skinny|skinnier|skinniest|lighter|lightened|\blight\b|healthier|healthy|"
    r"weight[- ]watchers?|\bww\b|paleo|whole30|whole 30|vegan|plant[- ]based|"
    r"high[- ]protein|low[- ]cal|low[- ]calorie|clean[- ]eating|slimming|\bslim\b|"
    r"diabetic|detox|macro[- ]friendly|zero[- ]point|\bpoints?\b|\bdiet\b|banting|atkins|mediterranean diet"
    r")\b",
    re.I,
)

APPLIANCE_SHORTCUT_RE = re.compile(
    r"\b("
    r"instant[- ]pot|crock[- ]?pot|slow[- ]cooker|air[- ]fryer|air[- ]fried|"
    r"thermomix|microwave|pressure[- ]cooker|ninja[- ]foodi|bread[- ]machine|"
    r"rice[- ]cooker|electric[- ]skillet|vitamix|box[- ]mix|cake[- ]mix|\bcanned\b|"
    r"rotisserie|leftover|campbell|velveeta|cool whip|bisquick|jell-?o|kraft|"
    r"pillsbury|ranch packet|taco packet|condensed|miracle whip|hamburger helper|"
    r"how to make|how to cook|foods? to try|recipes? to try|guide to"
    r")\b",
    re.I,
)

CULINARY_POSSESSIVE_ALLOW = {
    "shepherd", "hunter", "fisherman", "baker", "devil", "general tso", "tso", "tsao",
    "ploughman", "po", "bird", "lamb", "chef", "king", "queen", "emperor", "sultan",
    "monk", "priest", "widow", "peasant", "cowboy", "rancher", "sailor", "butcher",
    "miller", "farmer", "gardener", "woodcutter", "drunkard", "beggar", "old wives",
    "angel", "saint", "st", "lady", "lord", "duke", "duchess", "prince", "princess",
    "earl", "count", "baron", "governor", "captain", "admiral", "colonel", "sgt",
    "maitre", "grandmother", "baba", "babushka", "nonna", "abuela", "oma", "brewer",
    "drover", "miners", "miner", "cook", "swaggies", "st", "jansson", "janssons",
    "bavaria", "sicily", "oaxaca", "mexico", "italy", "france", "spain", "greece",
    "poland", "ukraine", "morocco", "ethiopia", "egypt", "peru", "colombia", "chile",
}

POSSESSIVE_PERSONAL_RE = re.compile(
    r"(?:^|\b)(mom'?s|mama'?s|mommy'?s|dad'?s|daddy'?s|grandma'?s|grandpa'?s|nana'?s|grammy'?s|gramma'?s|"
    r"aunt\s+\w+'?s?|uncle\s+\w+'?s?|my\s+|our\s+|his\s+|her\s+|mrs\.?\s+\w+|mr\.?\s+\w+)\b",
    re.I,
)
ANY_POSSESSIVE_RE = re.compile(r"\b([A-Za-z][A-Za-z\-]{1,16})['’]s\b")
NON_LATIN_HEAVY_RE = re.compile(r"[\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\u0600-\u06FF\u0E00-\u0E7F\u0370-\u03FF\u0590-\u05FF\u0900-\u097F\u1200-\u137F]")

MUSLIM_MAJORITY_COUNTRIES = {
    "so", "sa", "ye", "om", "kw", "qa", "bh", "ae", "iq", "ir", "af", "pk", "bd",
    "ly", "dz", "tn", "ma", "eg", "sd", "mr", "ne", "td", "km", "dj", "mv", "bn",
    "uz", "kz", "kg", "tj", "tm", "az", "tr", "ps", "jo", "sy", "sn", "gm", "gn", "ml",
}
MUSLIM_MAJORITY_LEAF_TOKENS = ("zanzibar", "hausa", "aceh", "kelantan", "xinjiang", "morocco", "algeria", "tunisia", "egypt", "fez", "marrakech", "cairo", "alexandria", "nubia", "tangier", "casablanca", "kabylie", "oran", "algiers", "tunis", "sfax", "djerba")
PORK_RE = re.compile(
    r"\b(pork|bacon|ham|prosciutto|pancetta|chorizo|lard|salami|pepperoni|carnitas|"
    r"char siu|tonkotsu|guanciale|speck|jamon|jamón|lardon|lardons|pork belly|pork loin|pork shoulder|pork chop|pig'?s? feet|swine)\b",
    re.I,
)

# Explicit foreign-country dish signals (matches audit_atlas_v6)
FOREIGN_SIGNALS: List[Tuple[str, re.Pattern, Set[str]]] = [
    ("Italian", re.compile(r"\b(italian|tuscan|sicilian|neapolitan|venetian|milanese|bolognese|carbonara|amatriciana|puttanesca|cacio e pepe|alfredo|lasagn[ae]|ravioli|tortellini|gnocchi|risotto|tiramisu|focaccia|ciabatta|bruschetta|caprese|minestrone|osso ?buco|parmigiana|piccata|marsala|saltimbocca|panna cotta|cannoli|arancini|pesto|marinara|orecchiette|tagliatelle|fettuccine|manicotti|calzone|stromboli)\b", re.I), {"it", "us", "ar", "uy", "ch", "mt", "sm", "va"}),
    ("Mexican", re.compile(r"\b(mexican|oaxacan|yucatan|veracruz|jalisco|tex[- ]?mex|enchiladas?|quesadillas?|burritos?|fajitas?|chimichangas?|chilaquiles|pozole|menudo|carnitas|al pastor|birria|mole negro|mole poblano|guacamole|pico de gallo|huevos rancheros|tostadas?|flautas?|taquitos?|elote|esquites|sopapillas?|chili con carne|nachos|tacos?)\b", re.I), {"mx", "us", "gt", "sv", "hn", "bz", "ni", "cr", "pa"}),
    ("Trinidadian/Jamaican", re.compile(r"\b(trini|trinidadian|tobago|doubles|pelau|bake and shark|channa and aloo|jamaican|ackee|jerk chicken|jerk pork|bajan|barbadian|guyanese|pepperpot|metemgee)\b", re.I), {"tt", "jm", "bb", "gy", "ky", "vc", "kn", "vi", "tc", "bm"}),
    ("Venezuelan", re.compile(r"\b(venezuelan|arepa pabellon|pabellon criollo|hallaca|cachapa|tequenos?|ensalada de gallina|asado negro|mandoca|patacon zuliano)\b", re.I), {"ve", "co", "aw", "cw"}),
    ("Colombian", re.compile(r"\b(colombian|bandeja paisa|ajiaco|sancocho colombiano|chang[uü]a|pandebono|bunuelos colombianos|mote de queso|lechona)\b", re.I), {"co", "ve", "ec"}),
    ("Chinese", re.compile(r"\b(chinese|sichuan|szechuan|cantonese|hunan|shanghai|beijing|peking|hakka|dim sum|chow mein|lo mein|kung pao|mapo tofu|char siu|wonton|general tso|orange chicken|moo shu|dan dan|xiao long bao|jianbing|baozi|mantou|chow fun|chop suey)\b", re.I), {"cn", "tw", "hk", "mo", "sg", "my", "us", "ca", "au", "pe", "mu", "re"}),
    ("Japanese", re.compile(r"\b(japanese|tokyo|osaka|kyoto|hokkaido|okinawa|teriyaki|sushi|sashimi|ramen|udon|soba|tempura|tonkatsu|yakitori|okonomiyaki|takoyaki|gyoza|onigiri|donburi|oyakodon|katsudon|gyudon|matcha|miso soup|nikujaga|sukiyaki|shabu[- ]shabu|karaage|tamagoyaki|chawanmushi|mochi|dorayaki|unagi)\b", re.I), {"jp", "us", "pe", "br", "gu"}),
    ("Korean", re.compile(r"\b(korean|seoul|busan|jeju|kimchi|bulgogi|bibimbap|japchae|tteokbokki|samgyeopsal|galbi|kalbi|sundubu|jjigae|doenjang|gochujang|kimbap|gimbap|pajeon|banchan|dakgalbi|samgyetang|bossam|bingsu|hotteok)\b", re.I), {"kr", "kp", "cn", "uz", "kz", "us"}),
    ("Indian", re.compile(r"\b(indian|punjabi|bengali|gujarati|goan|kerala|kashmiri|hyderabadi|chettinad|mughlai|tandoori|tikka masala|butter chicken|vindaloo|korma|rogan josh|saag paneer|palak paneer|chana masala|dal makhani|samosa|pakora|dosa|idli|uttapam|paratha|naan|gulab jamun|rasmalai|jalebi|raita|paneer|khichdi|aloo gobi|malai kofta)\b", re.I), {"in", "pk", "bd", "lk", "np", "bt", "my", "sg", "gb", "za", "tt", "gy", "fj", "mu", "ke", "tz", "ug", "re", "gp", "mq"}),
    ("Thai", re.compile(r"\b(thai|bangkok|chiang mai|isan|pad thai|tom yum|tom kha|massaman|panang|som tum|larb|laab|pad see ew|pad kra pao|khao soi|mango sticky rice|khao pad)\b", re.I), {"th", "la", "kh", "mm", "my"}),
    ("Vietnamese", re.compile(r"\b(vietnamese|hanoi|saigon|pho bo|pho ga|\bpho\b|banh mi|banh xeo|bun cha|bun bo hue|goi cuon|com tam|cao lau|bo kho|cha ca|nuoc cham)\b", re.I), {"vn", "la", "kh"}),
    ("French", re.compile(r"\b(french|parisian|provencal|lyonnais|alsatian|breton|norman|coq au vin|boeuf bourguignon|beef bourguignon|ratatouille|bouillabaisse|cassoulet|quiche lorraine|croissant|creme brulee|tarte tatin|clafoutis|vichyssoise|nicoise|croque monsieur|croque madame|pot[- ]au[- ]feu|blanquette|tartiflette|gratin dauphinois|madeleines?|macarons?|profiteroles?|eclairs?|mille[- ]feuille)\b", re.I), {"fr", "be", "ch", "ca", "us", "ht", "sn", "ci", "mg", "mu", "mq", "gp", "re", "pf", "gf", "mc", "lu", "ma", "dz", "tn"}),
    ("Greek", re.compile(r"\b(greek|athenian|cretan|moussaka|pastitsio|spanakopita|tiropita|souvlaki|gyros?|tzatziki|dolmades|avgolemono|stifado|kleftiko|saganaki|fasolada|taramosalata|galaktoboureko|loukoumades|horiatiki)\b", re.I), {"gr", "cy", "tr", "al", "bg"}),
    ("Spanish", re.compile(r"\b(spanish|catalan|basque|andalusian|galician|valencian|paella|gazpacho|salmorejo|tortilla espanola|patatas bravas|fabada|pisto|crema catalana|espeto|pulpo a la gallega)\b", re.I), {"es", "pt", "ad", "mx", "ar", "co", "pe", "cl", "cu", "pr", "do", "ve", "uy", "ec", "bo", "py", "gt", "sv", "hn", "cr", "pa", "ph"}),
    ("German/Austrian", re.compile(r"\b(german|bavarian|austrian|viennese|schnitzel|sauerbraten|bratwurst|currywurst|spatzle|spaetzle|knodel|knoedel|sauerkraut|rouladen|kartoffelsalat|apfelstrudel|sachertorte|kaiserschmarrn|lebkuchen|stollen|black forest cake|schwarzwalder)\b", re.I), {"de", "at", "ch", "li", "lu", "cz", "hu", "pl", "sk", "si", "hr", "fr", "us", "br", "ar", "cl", "na"}),
    ("Turkish", re.compile(r"\b(turkish|istanbul|anatolian|iskender|adana kebab|doner|lahmacun|pide|borek|manti|menemen|imam bayildi|karniyarik|mercimek|kunefe|lokum|simit|gozleme|kisir|cacik)\b", re.I), {"tr", "cy", "gr", "az", "am", "ge", "bg", "ba", "rs", "al", "lb", "sy", "iq"}),
    ("American", re.compile(r"\b(philly cheesesteak|buffalo wings?|buffalo chicken|sloppy joes?|mac and cheese|mac 'n' cheese|hushpuppies|gumbo|jambalaya|etouffee|po'? ?boy|clam chowder|lobster roll|key lime pie|pecan pie|pumpkin pie|s'?mores|biscuits and gravy|chicken fried steak|tater tot|corn dog|reuben|banana pudding|pulled pork)\b", re.I), {"us", "ca", "pr", "bm"}),
    ("Russian/Slavic", re.compile(r"\b(russian|siberian|ukrainian|belarusian|borscht|borsch|stroganoff|pelmeni|vareniki|blini|syrniki|solyanka|okroshka|olivier salad|shchi|ukha|pirozhki|kulebyaka|coulibiac|golubtsy|kholodets|medovik)\b", re.I), {"ru", "ua", "by", "kz", "uz", "kg", "pl", "lt", "lv", "ee", "ge", "am", "az", "md"}),
    ("Polish", re.compile(r"\b(polish|pierogi|bigos|zurek|barszcz|kielbasa|golabki|paczki|sernik|makowiec|kotlet schabowy)\b", re.I), {"pl", "ua", "by", "cz", "sk", "lt", "de"}),
    ("British/Irish", re.compile(r"\b(british|english|scottish|welsh|irish|fish and chips|shepherd'?s pie|cottage pie|bangers and mash|toad in the hole|yorkshire pudding|cornish pasty|beef wellington|sticky toffee|banoffee|bubble and squeak|colcannon|boxty|soda bread|haggis|cullen skink|welsh rarebit|victoria sponge|eton mess)\b", re.I), {"gb", "ie", "au", "nz", "ca", "us", "za", "bm", "ky", "fk"}),
    ("Ethiopian", re.compile(r"\b(ethiopian|eritrean|doro wat|doro wot|injera|berbere|misir wat|kitfo|tibs|shiro|niter kibbeh|zigni)\b", re.I), {"et", "er", "so", "sd", "ke"}),
    ("Brazilian", re.compile(r"\b(brazilian|bahian|mineiro|gaucho|feijoada|moqueca|pao de queijo|coxinha|brigadeiro|farofa|acaraje|vatapa|picanha|bobo de camarao|tacaca|caipirinha|quindim|beijinho)\b", re.I), {"br", "pt", "uy", "py", "ar"}),
    ("Peruvian", re.compile(r"\b(peruvian|lomo saltado|aji de gallina|anticuchos|papa a la huancaina|arroz chaufa|pachamanca|rocoto relleno|pollo a la brasa|aguadito|tacu tacu)\b", re.I), {"pe", "ec", "bo", "cl", "co"}),
    ("Nordic", re.compile(r"\b(swedish|danish|norwegian|finnish|icelandic|faroese|greenlandic|nordic|scandinavian|gravlax|smorrebrod|frikadeller|kottbullar|janssons|kanelbullar|aebleskiver|risalamande|lutefisk|lefse|farikal|raspeball|karjalanpiirakka|lohikeitto|korvapuusti|skyr|plokkfiskur|hangikjot|kjotsupa|suaasat|skerpikjot)\b", re.I), {"se", "dk", "no", "fi", "is", "gl", "fo", "ee", "lv", "ax"}),
    ("Filipino", re.compile(r"\b(filipino|tagalog|sinigang|kare[- ]kare|lumpia|pancit|sisig|bistek|caldereta|kaldereta|afritada|tinola|arroz caldo|halo[- ]halo|bibingka|longganisa|tocino|dinuguan|laing|bicol express)\b", re.I), {"ph", "gu"}),
    ("Indian Regional", re.compile(r"\b(hyderabadi|punjabi|bengali|gujarati|kerala|kashmiri|chettinad|mughlai|goan|lucknowi|awadhi|tamil|maharashtrian)\b", re.I), {"in", "pk", "bd", "lk", "np"}),
    ("Haitian/CentralAm", re.compile(r"\b(haitian|panamanian|garifuna|belizean|guatemalan|honduran|nicaraguan|salvadoran|costa rican|griot|pikliz|pain patate)\b", re.I), {"ht", "pa", "bz", "gt", "hn", "ni", "sv", "cr"}),
    ("German/Berliner", re.compile(r"\b(berliner|bavarian|swabian|franconian|saxon|german|austrian|viennese|tyrolean)\b", re.I), {"de", "at", "ch", "li", "lu", "fr"}),
    ("Australian/NZ", re.compile(r"\b(australian|aussie|new zealand|kiwi|lamington|anzac biscuit|pavlova|vegemite|damper|chiko roll|fairy bread|tim tam|barramundi|hangi|hokey pokey|kumara|whitebait)\b", re.I), {"au", "nz", "gb"}),
    ("Central Asian", re.compile(r"\b(uzbek|kazakh|kyrgyz|tajik|turkmen|mongolian|plov|lagman|laghman|beshbarmak|baursak|kuurdak|shorpo|buuz|khuushuur|tsuivan)\b", re.I), {"uz", "kz", "kg", "tj", "tm", "mn", "ru", "af"}),
]

TOO_GENERIC_KW = {
    "soup", "stew", "rice", "cake", "bread", "meat", "fish", "chicken", "beef", "pork", "lamb",
    "salad", "curry", "fried", "baked", "roast", "grilled", "sweet", "spicy", "food", "dish",
    "recipe", "style", "classic", "traditional", "homemade", "best", "easy", "quick", "simple",
    "west", "east", "north", "south", "central", "island", "coastal", "mountain", "tropical",
    "valley", "plain", "plains", "interior", "city", "town", "royal", "street", "home",
    "pie", "pasta", "noodle", "noodles", "sauce", "dip", "beans", "corn", "potato", "potatoes",
    "tomato", "apple", "berry", "coconut", "mango", "banana", "chili", "pepper", "garlic",
    "ginger", "herb", "seafood", "shrimp", "lobster", "oyster", "cod", "tuna", "duck",
    "sausage", "dumpling", "pancake", "fritter", "pudding", "custard", "cheese", "coffee", "tea",
    "wine", "beer", "red", "green", "white", "black", "gold", "golden", "blue", "yellow", "brown",
    "new", "old", "big", "small", "hot", "cold", "fresh", "warm", "wild", "local", "national",
    "region", "regional", "cuisine", "kitchen", "cooking", "dishes", "recipes", "flavor", "flavors",
    "taste", "table", "plate", "bowl", "pot", "pan", "oven", "grill",
    "mediterranean", "european", "caribbean", "latin", "african", "pacific", "nordic", "atlantic",
    "alpine", "andean", "cabbage", "spinach", "broccoli", "peppers", "zucchini", "squash", "mushroom",
    "mushrooms", "sandwich", "sandwiches", "vinaigrette", "dressing", "salsa", "quinoa", "eggplant",
    "lentil", "lentils", "chickpea", "chickpeas", "omelette", "flatbread", "flatbreads", "cookies",
    "sponge", "asparagus", "blanch", "creamy", "crispy", "roasted", "stuffed", "braised", "spiced",
    "smoked", "garlic", "lemon", "orange", "lime", "butter", "cream", "yogurt", "honey", "olive",
    "vegetable", "vegetables", "vegetarian", "beef", "turkey", "shrimp", "salmon", "herring",
}

ING_HEADER_RE = re.compile(r"^(for the |for |garnish|topping|sauce|marinade|filling|dough|crust|glaze|serving|optional|ingredients|directions|instructions|method|notes)\b.*:?$", re.I)

# ---------------------------------------------------------------------------
# 2. HTML / JSON-LD / Wikitext / YouTube Parsers
# ---------------------------------------------------------------------------

JSONLD_RE = re.compile(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', re.I | re.S)
ISO_DUR_RE = re.compile(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?", re.I)
WPRM_ING_RE = re.compile(r'<li[^>]*class="[^"]*wprm-recipe-ingredient[^"]*"[^>]*>(.*?)</li>', re.I | re.S)
WPRM_INST_RE = re.compile(r'<li[^>]*class="[^"]*wprm-recipe-instruction[^"]*"[^>]*>(.*?)</li>', re.I | re.S)
WPRM_NAME_RE = re.compile(r'<h[1-4][^>]*class="[^"]*wprm-recipe-name[^"]*"[^>]*>(.*?)</h[1-4]>', re.I | re.S)
WPRM_CUIS_RE = re.compile(r'<span[^>]*class="[^"]*wprm-recipe-cuisine[^"]*"[^>]*>(.*?)</span>', re.I | re.S)
TASTY_ING_BLOCK_RE = re.compile(r'<div[^>]*class="[^"]*tasty-recipes-ingredients[^"]*"[^>]*>(.*?)</div>', re.I | re.S)
TASTY_INST_BLOCK_RE = re.compile(r'<div[^>]*class="[^"]*tasty-recipes-instructions[^"]*"[^>]*>(.*?)</div>', re.I | re.S)
TASTY_NAME_RE = re.compile(r'<h[1-4][^>]*class="[^"]*tasty-recipes-title[^"]*"[^>]*>(.*?)</h[1-4]>', re.I | re.S)
ITEMPROP_ING_RE = re.compile(r'<(?:li|p|span)[^>]*itemprop=["\'](?:recipeIngredient|ingredients)["\'][^>]*>(.*?)</(?:li|p|span)>', re.I | re.S)
ITEMPROP_INST_RE = re.compile(r'<(?:li|p|div)[^>]*itemprop=["\']recipeInstructions["\'][^>]*>(.*?)</(?:li|p|div)>', re.I | re.S)
ITEMPROP_CUIS_RE = re.compile(r'<[^>]*itemprop=["\']recipeCuisine["\'][^>]*>(.*?)</[^>]+>', re.I | re.S)
ING_HEADING_UL_RE = re.compile(r'<(?:h[2-5]|p|div|strong|b)[^>]*>(?:<[^>]+>|\s)*ingredients\b[^<]*(?:<[^>]+>|\s)*</(?:h[2-5]|p|div|strong|b)>.*?(?:<ul[^>]*>(.*?)</ul>)', re.I | re.S)
ING_STRONG_BR_RE = re.compile(r'<(?:strong|b|h[2-5])[^>]*>\s*ingredients\s*:?\s*</(?:strong|b|h[2-5])>\s*(?:<br\s*/?>\s*)+(.*?)</(?:p|div)>', re.I | re.S)
ING_DIV_CLASS_RE = re.compile(r'<div[^>]*class="[^"]*\bingredients?\b[^"]*"[^>]*>(.*?)</div>', re.I | re.S)
INST_HEADING_OL_RE = re.compile(r'<(?:h[2-5]|p|strong|b)[^>]*>(?:<[^>]+>|\s)*(?:instructions|directions|method|preparation)\b[^<]*(?:<[^>]+>|\s)*</(?:h[2-5]|p|strong|b)>.*?(?:<(?:ol|ul)[^>]*>(.*?)</(?:ol|ul)>|<p[^>]*>(.*?)</p>)', re.I | re.S)
LI_RE = re.compile(r'<li[^>]*>(.*?)</li>', re.I | re.S)
H1_RE = re.compile(r'<h1[^>]*>(.*?)</h1>', re.I | re.S)
OG_TITLE_RE = re.compile(r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']', re.I)
ARTICLE_TAG_RE = re.compile(r'<meta[^>]+property=["\']article:(?:section|tag)["\'][^>]+content=["\']([^"\']+)["\']', re.I)
WP_CAT_CLASS_RE = re.compile(r'\b(?:category|cuisine|country|region)-([a-z0-9-]{3,35})\b', re.I)


def strip_tags(s: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", s or "")
    txt = html.unescape(txt)
    return re.sub(r"\s+", " ", txt).strip()


def fold_ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode("ascii").lower()


def norm_title_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", fold_ascii(s))


def clean_dish_title(raw: str) -> Optional[str]:
    if not raw:
        return None
    t = html.unescape(str(raw)).strip()
    t = re.sub(r"\s+", " ", t)
    # Remove emoji / hashtags / decorative symbols
    t = re.sub(r"#\w+", "", t)
    t = re.sub(r"[\U00010000-\U0010FFFF\u2600-\u27BF]+", "", t)
    # Strip trailing site separators
    t = re.split(r"\s+[|\-–—]\s+(?:recipe|how to|authentic|traditional|classic|easy|simple|best|by |ep\.?\s*\d|episode|world cooking|cooking with|kitchen|channel|nyt cooking|chef\b)", t, maxsplit=1, flags=re.I)[0].strip()
    if " | " in t:
        t = t.split(" | ", 1)[0].strip()
    # Strip leading clickbait/how-to wrappers cleanly
    t = re.sub(r"^(?:how to make|how to cook|recipe for|making|let'?s make|try this|homemade|authentic|traditional|classic|easy|quick|simple|best|delicious|ultimate|perfect|amazing|super easy)\s+", "", t, flags=re.I).strip()
    # Repeat once in case of "Easy Authentic ..."
    t = re.sub(r"^(?:authentic|traditional|classic|easy|quick|simple|best|homemade|delicious)\s+", "", t, flags=re.I).strip()
    # Strip mojibake UTF-8-as-Latin-1 sequences (e.g. "Pastilla / Ø¨Ø³Ø·...")
    t = re.sub(r"\s*/\s*[^\x00-\x7F]{2,}.*$", "", t).strip()
    if re.search(r"[\u00C2-\u00DF][\u0080-\u00BF]|Ø[\u0080-\u00BF]|Ù[\u0080-\u00BF]", t):
        t = re.sub(r"\s*[\(\[/\-–—]\s*.*[\u00C2-\u00DF\u00D8\u00D9].*$", "", t).strip()
    # Strip trailing "+ video", "(video)", "(with video)"
    t = re.sub(r"\s*(?:\+\s*video|\(with video\)|\(video\)|\[video\])\s*$", "", t, flags=re.I).strip()
    # Strip trailing "Recipe" / "(Recipe)" and mid-title "Recipe ("
    t = re.sub(r"\s*\(?\brecipes?\b\)?\s*$", "", t, flags=re.I).strip()
    t = re.sub(r"\s+\brecipe\b(?=\s*[\(\-–—:])", "", t, flags=re.I).strip()
    t = re.sub(r"\s*[:!?.]+$", "", t).strip()
    t = re.sub(r"\s+", " ", t).strip()

    if len(t) < 3 or len(t) > 90:
        return None
    if re.search(r"[\u00D8\u00D9][\u0080-\u00BF]", t):
        return None
    if re.search(r"\bhow to\b", t, re.I):
        return None
    if NON_LATIN_HEAVY_RE.search(t):
        return None
    if SEVERE_CLICKBAIT_RE.search(t):
        return None
    if DIET_BUZZWORD_RE.search(t):
        return None
    if APPLIANCE_SHORTCUT_RE.search(t):
        return None
    if has_personal_possessive(t):
        return None
    if re.match(r"^\d+\s+", t):
        return None
    # Reject frosting/rub/spice-mix/vinaigrette/non-dishes & false-positive "Family Reunion"
    if re.search(r"\b(buttercream|frosting|icing|spice mix|spice blend|seasoning mix|dry rub|vinaigrette|salad dressing|how to store|meal prep|blanch|family reunion|reindeer munch|unveiling the secrets)\b", t, re.I):
        return None
    return t


def has_personal_possessive(title: str) -> bool:
    if POSSESSIVE_PERSONAL_RE.search(title):
        return True
    for m in ANY_POSSESSIVE_RE.finditer(title):
        word = m.group(1).lower()
        if word not in CULINARY_POSSESSIVE_ALLOW and not word.endswith("s"):
            return True
    return False


def clean_ingredients(raw_ings: List[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for item in raw_ings:
        s = strip_tags(str(item))
        s = re.sub(r"^[\-\*•▪▫◦–—]+\s*", "", s).strip()
        if not s or len(s) < 2 or len(s) > 150:
            continue
        if s.endswith(":") or ING_HEADER_RE.match(s):
            continue
        if NON_LATIN_HEAVY_RE.search(s):
            continue
        key = s.lower()
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out[:35]


def is_muslim_leaf(leaf_id: str, country_id: str) -> bool:
    cid = (country_id or "").lower()
    lid = (leaf_id or "").lower()
    if cid in MUSLIM_MAJORITY_COUNTRIES:
        return True
    return any(tok in lid for tok in MUSLIM_MAJORITY_LEAF_TOKENS)


def violates_pork_firewall(title: str, ings: List[str], leaf_id: str, country_id: str) -> bool:
    if not is_muslim_leaf(leaf_id, country_id):
        return False
    if PORK_RE.search(title):
        return True
    for ing in ings:
        if PORK_RE.search(ing):
            return True
    return False


def violates_foreign_leak(title: str, country_id: str, leaf_dish_re: re.Pattern) -> bool:
    # ONLY exempt if the title explicitly matches a true iconic dish name of this leaf!
    if leaf_dish_re.search(title) or leaf_dish_re.search(fold_ascii(title)):
        return False
    cid = (country_id or "").lower()
    t_fold = fold_ascii(title)
    for _, pat, allowed in FOREIGN_SIGNALS:
        if cid not in allowed and (pat.search(title) or pat.search(t_fold)):
            return True
    return False


def parse_iso_minutes(val: Any) -> Optional[int]:
    if not val:
        return None
    if isinstance(val, (int, float)):
        return int(val) if 3 <= int(val) <= 480 else None
    m = ISO_DUR_RE.search(str(val))
    if not m:
        return None
    total = int(m.group(1) or 0) * 1440 + int(m.group(2) or 0) * 60 + int(m.group(3) or 0)
    return total if 3 <= total <= 480 else None


def flatten_instructions(inst: Any) -> str:
    if not inst:
        return ""
    if isinstance(inst, str):
        return strip_tags(inst)
    parts: List[str] = []
    if isinstance(inst, list):
        for item in inst:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif "itemListElement" in item:
                    parts.append(flatten_instructions(item["itemListElement"]))
    elif isinstance(inst, dict):
        if "text" in inst:
            parts.append(str(inst["text"]))
        elif "itemListElement" in inst:
            parts.append(flatten_instructions(inst["itemListElement"]))
    return strip_tags(" ".join(parts))


def find_recipe_obj(obj: Any) -> Optional[Dict[str, Any]]:
    if isinstance(obj, dict):
        t = obj.get("@type")
        if t == "Recipe" or (isinstance(t, list) and "Recipe" in t):
            if obj.get("name") and obj.get("recipeIngredient"):
                return obj
        if isinstance(obj.get("@graph"), list):
            for node in obj["@graph"]:
                r = find_recipe_obj(node)
                if r:
                    return r
        for v in obj.values():
            if isinstance(v, (dict, list)):
                r = find_recipe_obj(v)
                if r:
                    return r
    elif isinstance(obj, list):
        for item in obj:
            r = find_recipe_obj(item)
            if r:
                return r
    return None


def extract_jsonld_recipe(page_html: str) -> Optional[Dict[str, Any]]:
    for m in JSONLD_RE.finditer(page_html):
        blob = m.group(1).strip()
        if not blob or "Recipe" not in blob:
            continue
        try:
            data = json.loads(blob)
        except Exception:
            try:
                data = json.loads(re.sub(r"^\s*//.*$", "", blob, flags=re.M).strip())
            except Exception:
                continue
        rec = find_recipe_obj(data)
        if rec:
            return rec
    return None


def extract_clean_html_recipe(page_html: str) -> Optional[Dict[str, Any]]:
    ings: List[str] = []
    inst_parts: List[str] = []
    title = ""
    cuisine = ""

    wprm_ings = WPRM_ING_RE.findall(page_html)
    if len(wprm_ings) >= 4:
        ings = [strip_tags(x) for x in wprm_ings if strip_tags(x)]
        m_n = WPRM_NAME_RE.search(page_html)
        if m_n:
            title = strip_tags(m_n.group(1))
        m_c = WPRM_CUIS_RE.search(page_html)
        if m_c:
            cuisine = strip_tags(m_c.group(1))
        inst_parts = [strip_tags(x) for x in WPRM_INST_RE.findall(page_html) if strip_tags(x)]

    if len(ings) < 4:
        m_tb = TASTY_ING_BLOCK_RE.search(page_html)
        if m_tb:
            t_ings = [strip_tags(x) for x in LI_RE.findall(m_tb.group(1)) if strip_tags(x)]
            if len(t_ings) >= 4:
                ings = t_ings
                m_tn = TASTY_NAME_RE.search(page_html)
                if m_tn:
                    title = strip_tags(m_tn.group(1))
                m_ti = TASTY_INST_BLOCK_RE.search(page_html)
                if m_ti:
                    inst_parts = [strip_tags(x) for x in LI_RE.findall(m_ti.group(1)) if strip_tags(x)]

    if len(ings) < 4:
        ip_ings = [strip_tags(x) for x in ITEMPROP_ING_RE.findall(page_html) if strip_tags(x)]
        if len(ip_ings) >= 4:
            ings = ip_ings
            inst_parts = [strip_tags(x) for x in ITEMPROP_INST_RE.findall(page_html) if strip_tags(x)]
            m_ic = ITEMPROP_CUIS_RE.search(page_html)
            if m_ic:
                cuisine = strip_tags(m_ic.group(1))

    if len(ings) < 4:
        m_ul = ING_HEADING_UL_RE.search(page_html)
        if m_ul:
            cand = [strip_tags(x) for x in LI_RE.findall(m_ul.group(1)) if 2 <= len(strip_tags(x)) <= 150]
            if 4 <= len(cand) <= 45:
                ings = cand
                m_ol = INST_HEADING_OL_RE.search(page_html)
                if m_ol:
                    blk = m_ol.group(1) or m_ol.group(2) or ""
                    li_inst = [strip_tags(x) for x in LI_RE.findall(blk) if strip_tags(x)]
                    inst_parts = li_inst if li_inst else [strip_tags(blk)]

    if len(ings) < 4:
        m_br = ING_STRONG_BR_RE.search(page_html)
        if m_br:
            parts = [strip_tags(x) for x in re.split(r"<br\s*/?>|\n", m_br.group(1), flags=re.I)]
            cand = [x for x in parts if 3 <= len(x) <= 140]
            if 4 <= len(cand) <= 40:
                ings = cand
                m_ol = INST_HEADING_OL_RE.search(page_html)
                if m_ol:
                    blk = m_ol.group(1) or m_ol.group(2) or ""
                    li_inst = [strip_tags(x) for x in LI_RE.findall(blk) if strip_tags(x)]
                    inst_parts = li_inst if li_inst else [strip_tags(blk)]

    if len(ings) < 4:
        m_dv = ING_DIV_CLASS_RE.search(page_html)
        if m_dv:
            cand = [strip_tags(x) for x in LI_RE.findall(m_dv.group(1)) if 2 <= len(strip_tags(x)) <= 150]
            if 4 <= len(cand) <= 45:
                ings = cand

    if len(ings) < 4:
        return None
    if not title:
        m_et = re.search(r'<h[12][^>]*class="[^"]*(?:entry-title|post-title|recipe-title)[^"]*"[^>]*>(.*?)</h[12]>', page_html, re.I | re.S)
        if m_et:
            title = strip_tags(m_et.group(1))
    if not title:
        m_og = OG_TITLE_RE.search(page_html[:25000])
        if m_og:
            title = html.unescape(m_og.group(1)).strip()
            title = re.split(r"\s+[|\-–—]\s+", title)[0].strip()
    if not title:
        m_h1 = H1_RE.search(page_html)
        if m_h1:
            title = strip_tags(m_h1.group(1))
    if not title:
        return None
    return {
        "name": title,
        "recipeIngredient": ings[:35],
        "recipeInstructions": " ".join(inst_parts)[:1600],
        "recipeCuisine": cuisine,
        "recipeCategory": "",
        "keywords": "",
        "totalTime": None,
    }


def extract_page_meta_tags(page_html: str) -> str:
    tags: List[str] = []
    for m in ARTICLE_TAG_RE.finditer(page_html[:35000]):
        val = html.unescape(m.group(1)).strip()
        if val and len(val) <= 45:
            tags.append(val)
    for m in WP_CAT_CLASS_RE.finditer(page_html[:50000]):
        tok = m.group(1).replace("-", " ").strip()
        if len(tok) >= 3 and tok not in ("recipes", "recipe", "food", "uncategorized", "blog", "post", "posts"):
            tags.append(tok)
        if len(tags) >= 18:
            break
    seen: Set[str] = set()
    out: List[str] = []
    for t in tags:
        tl = t.lower()
        if tl not in seen:
            seen.add(tl)
            out.append(t)
    return ", ".join(out[:14])


# ---------------------------------------------------------------------------
# 3. Target Leaf Indexing & Sitemap Parsing
# ---------------------------------------------------------------------------

class LeafTarget:
    def __init__(self, lid: str, info: Dict[str, Any]):
        self.id = lid
        self.name = str(info.get("name") or lid)
        self.city = str(info.get("city") or "")
        self.country_id = str(info.get("parentCountryId") or info.get("countryId") or lid.split("_")[0]).lower()
        self.country_name = str(info.get("countryName") or "")
        self.continent = str(info.get("continent") or "")
        self.halal_strict: bool = bool(info.get("halalStrict")) or (lid == "ua_crimea_tatar")
        self.keywords: List[str] = [str(x).strip() for x in (info.get("keywords") or []) if str(x).strip()]
        self.iconic_dishes: List[str] = [str(x).strip() for x in (info.get("iconicDishes") or []) if str(x).strip()]
        self.sig_ingredients: List[str] = [str(x).strip().lower() for x in (info.get("signatureIngredients") or []) if str(x).strip()]
        self.search_queries: List[str] = [str(x).strip() for x in (info.get("searchQueries") or []) if str(x).strip()]

        # Extract clean dish names (both before parens and inside parens)
        self.clean_dish_names: List[str] = []
        for d in self.iconic_dishes:
            outer = re.sub(r"\s*\([^)]*\)", "", d).strip()
            if outer:
                self.clean_dish_names.append(outer)
            for inner in re.findall(r"\(([^)]+)\)", d):
                inn = inner.strip()
                if len(inn) >= 4:
                    self.clean_dish_names.append(inn)

        # Build phrase & token matchers
        self.dish_slugs: Set[str] = set()
        self.kw_slugs: Set[str] = set()
        self.single_tokens: Set[str] = set()
        self.region_markers: Set[str] = set()

        for d in self.clean_dish_names:
            f = fold_ascii(d).strip()
            slug = re.sub(r"[^a-z0-9]+", "-", f).strip("-")
            if len(slug) >= 4:
                self.dish_slugs.add(slug)
            # Also add 2-word core dish sub-slugs (e.g. "bavarian-schweinshaxe" -> "schweinshaxe")
            parts = [p for p in slug.split("-") if len(p) >= 4 and p not in TOO_GENERIC_KW]
            for p in parts:
                self.single_tokens.add(p)
                if len(p) >= 6:
                    self.dish_slugs.add(p)

        for k in self.keywords + [self.name, self.city]:
            f = fold_ascii(k).strip()
            for part in re.split(r"[/,&()]+", f):
                p = part.strip()
                slug = re.sub(r"[^a-z0-9]+", "-", p).strip("-")
                if len(slug) >= 4 and slug not in TOO_GENERIC_KW:
                    self.kw_slugs.add(slug)
                    self.region_markers.add(p)
                for tok in re.split(r"[^a-z0-9]+", p):
                    if len(tok) >= 4 and tok not in TOO_GENERIC_KW:
                        self.single_tokens.add(tok)
                        self.region_markers.add(tok)

        cn_f = fold_ascii(self.country_name).strip()
        if len(cn_f) >= 4:
            self.country_slug = re.sub(r"[^a-z0-9]+", "-", cn_f).strip("-")
        else:
            self.country_slug = ""

        # Native regex for leak check & title verification
        native_terms = set()
        for src in self.clean_dish_names + self.keywords + [self.name, self.city, self.country_name]:
            for part in re.split(r"[/,&()]+", fold_ascii(src)):
                p = part.strip()
                if len(p) >= 4 and p not in TOO_GENERIC_KW:
                    native_terms.add(p)
                for tok in re.split(r"[^a-z0-9]+", p):
                    if len(tok) >= 6 and tok not in TOO_GENERIC_KW:
                        native_terms.add(tok)
        if native_terms:
            pat = "|".join(re.escape(w) for w in sorted(native_terms, key=len, reverse=True))
            self.native_re = re.compile(rf"(?<!\w)(?:{pat})(?!\w)", re.I)
        else:
            self.native_re = re.compile(r"$^")

        # Strict iconic-dish-only regex for foreign-leak exemption (never matches loose generic words!)
        dish_only_terms = {fold_ascii(d).strip() for d in self.clean_dish_names if len(fold_ascii(d).strip()) >= 5}
        if dish_only_terms:
            dpat = "|".join(re.escape(w) for w in sorted(dish_only_terms, key=len, reverse=True))
            self.dish_only_re = re.compile(rf"(?<!\w)(?:{dpat})(?!\w)", re.I)
        else:
            self.dish_only_re = re.compile(r"$^")


def load_west_targets() -> Tuple[Dict[str, LeafTarget], Dict[str, List[str]]]:
    """Loads west targets from HARVEST_TARGETS_V9.json enriched with WORLD_HIERARCHY_V9.json."""
    if not TARGETS_PATH.exists():
        raise FileNotFoundError(f"Missing {TARGETS_PATH} — wait for @geo-architect to create it.")
    targets_raw = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    hier = json.loads(HIER_PATH.read_text(encoding="utf-8")) if HIER_PATH.exists() else {}

    country_by_id = {c["id"]: c for c in hier.get("countries", [])}
    region_by_id = {r["id"]: r for r in hier.get("regions", [])}

    west_raw = targets_raw.get("west") or targets_raw.get("westTargets") or []
    if isinstance(west_raw, dict):
        west_items = [{"id": k, **(v if isinstance(v, dict) else {})} for k, v in west_raw.items()]
    else:
        west_items = list(west_raw)

    leaves: Dict[str, LeafTarget] = {}
    by_country: Dict[str, List[str]] = collections.defaultdict(list)

    for item in west_items:
        lid = item if isinstance(item, str) else (item.get("id") or item.get("regionId") or item.get("leafId"))
        if not lid:
            continue
        merged: Dict[str, Any] = {}
        r_obj = region_by_id.get(lid, {})
        cid = (r_obj.get("parentCountryId") or (item.get("countryId") if isinstance(item, dict) else None) or (item.get("parentCountryId") if isinstance(item, dict) else None) or lid.split("_")[0]).lower()
        c_obj = country_by_id.get(cid, {})

        merged.update(c_obj)
        merged.update(r_obj)
        if isinstance(item, dict):
            for k, v in item.items():
                if v:
                    if k in ("keywords", "iconicDishes", "signatureIngredients", "searchQueries") and isinstance(v, list):
                        merged[k] = list(dict.fromkeys(list(merged.get(k) or []) + v))
                    else:
                        merged[k] = v
        merged["parentCountryId"] = cid
        merged["countryName"] = c_obj.get("name") or merged.get("countryName") or ""
        merged["continent"] = r_obj.get("continent") or c_obj.get("continent") or merged.get("continent") or ""

        # Ensure leaf-level keywords & iconic dishes don't get drowned by sibling regions when country has many leaves
        if r_obj:
            merged["keywords"] = list(dict.fromkeys((r_obj.get("keywords") or []) + (item.get("keywords", []) if isinstance(item, dict) else [])))
            merged["iconicDishes"] = list(dict.fromkeys((r_obj.get("iconicDishes") or []) + (item.get("iconicDishes", []) if isinstance(item, dict) else [])))
            merged["signatureIngredients"] = list(dict.fromkeys((r_obj.get("signatureIngredients") or []) + (item.get("signatureIngredients", []) if isinstance(item, dict) else [])))

        lt = LeafTarget(lid, merged)
        leaves[lid] = lt
        by_country[lt.country_id].append(lid)

    return leaves, by_country


def parse_sitemap_urls(
    session: requests.Session,
    url: str,
    depth: int = 0,
    max_sub_sitemaps: int = 8,
    max_urls: int = 8000,
) -> List[str]:
    try:
        resp = session.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return []
        text = resp.text
        if "<urlset" not in text and "<sitemapindex" not in text:
            return []
        # Handle CDATA safely via regex fallback if ElementTree struggles
        try:
            root = ET.fromstring(resp.content)
            tag = root.tag.lower()
            ns = root.tag.split("}")[0] + "}" if "}" in root.tag else ""
            if tag.endswith("sitemapindex") and depth < 1:
                subs = []
                for sm in root.findall(f"{ns}sitemap"):
                    loc = sm.find(f"{ns}loc")
                    if loc is not None and loc.text:
                        u = loc.text.strip()
                        low = u.lower()
                        if any(k in low for k in ("post-sitemap", "posts-post", "recipe", "post_sitemap", "wprm", "dish", "food")):
                            subs.append(u)
                if not subs:
                    for sm in root.findall(f"{ns}sitemap"):
                        loc = sm.find(f"{ns}loc")
                        if loc is not None and loc.text and "image" not in loc.text.lower() and "category" not in loc.text.lower():
                            subs.append(loc.text.strip())
                urls: List[str] = []
                for sub in subs[:max_sub_sitemaps]:
                    urls.extend(parse_sitemap_urls(session, sub, depth + 1, max_sub_sitemaps, max_urls))
                    if len(urls) >= max_urls:
                        break
                return urls[:max_urls]
            else:
                out = []
                for uel in root.findall(f"{ns}url"):
                    loc = uel.find(f"{ns}loc")
                    if loc is not None and loc.text:
                        out.append(loc.text.strip())
                        if len(out) >= max_urls:
                            break
                return out
        except Exception:
            locs = [re.sub(r"<!\[CDATA\[|\]\]>", "", x).strip() for x in re.findall(r"<loc>(.*?)</loc>", text)]
            if "<sitemapindex" in text and depth < 1:
                subs = [u for u in locs if any(k in u.lower() for k in ("post-sitemap", "posts-post", "recipe", "post_sitemap", "dish"))]
                urls = []
                for sub in subs[:max_sub_sitemaps]:
                    urls.extend(parse_sitemap_urls(session, sub, depth + 1, max_sub_sitemaps, max_urls))
                    if len(urls) >= max_urls:
                        break
                return urls[:max_urls]
            return locs[:max_urls]
    except Exception:
        return []


def score_url_for_leaf(slug: str, slug_tokens: Set[str], leaf: LeafTarget, is_country_specialist: bool) -> int:
    score = 0
    # Exact iconic dish slug match is GOLD!
    for ds in leaf.dish_slugs:
        if ds in slug:
            score += 14 if "-" in ds else 10
    # Hyperregional keyword/city slug match
    for ks in leaf.kw_slugs:
        if ks in slug:
            score += 10 if "-" in ks else 7
    # Country name in slug
    if leaf.country_slug and leaf.country_slug in slug:
        score += 5
    # Individual distinctive token matches
    tok_hits = slug_tokens & leaf.single_tokens
    if tok_hits:
        score += min(12, len(tok_hits) * 4)
    # Country specialist site gets small base bonus only if at least one signal matched (or single-leaf country)
    if is_country_specialist and score > 0:
        score += 3
    return score


def score_recipe_for_leaf(
    title: str,
    ings: List[str],
    cuisine_hint: str,
    meta_tags: str,
    url: str,
    leaf: LeafTarget,
    site_countries: Set[str],
) -> int:
    t_fold = fold_ascii(title)
    u_fold = fold_ascii(url)
    ctx_fold = fold_ascii(f"{title} {cuisine_hint} {meta_tags} {url}")
    ing_blob = " ".join(fold_ascii(x) for x in ings)
    score = 0

    for d in leaf.clean_dish_names:
        df = fold_ascii(d).strip()
        if len(df) >= 4 and re.search(rf"(?<!\w){re.escape(df)}(?!\w)", t_fold):
            score += 18
        elif len(df) >= 5 and df.replace(" ", "-") in u_fold:
            score += 14

    for m in leaf.region_markers:
        if len(m) >= 4 and re.search(rf"(?<!\w){re.escape(m)}(?!\w)", t_fold):
            score += 10
        elif len(m) >= 4 and re.search(rf"(?<!\w){re.escape(m)}(?!\w)", ctx_fold):
            score += 5

    if leaf.country_name:
        cn = fold_ascii(leaf.country_name)
        if len(cn) >= 4 and re.search(rf"(?<!\w){re.escape(cn)}(?!\w)", ctx_fold):
            score += 6

    # Only award small site-country prior for dedicated 1-2 country specialist sites (never pan-Caribbean/pan-Med aggregators!)
    if len(site_countries) <= 2 and leaf.country_id in site_countries:
        score += 3

    sig_hits = sum(1 for s in leaf.sig_ingredients if len(s) >= 4 and s in ing_blob)
    score += min(6, sig_hits * 2)
    return score


# ---------------------------------------------------------------------------
# 4. Shared Thread-Safe Writer & Per-Host Rate Limiter
# ---------------------------------------------------------------------------

class HarvestStore:
    def __init__(self, out_path: Path, seen_urls: Set[str], leaves: Dict[str, LeafTarget]):
        self.out_path = out_path
        self.seen_urls: Set[str] = set(seen_urls)
        self.seen_leaf_titles: Dict[str, Set[str]] = collections.defaultdict(set)
        self.leaf_counts: collections.Counter = collections.Counter()
        self.source_counts: collections.Counter = collections.Counter()
        self.channel_counts: collections.Counter = collections.Counter()
        self.samples_by_leaf: Dict[str, List[str]] = collections.defaultdict(list)
        self.leaves = leaves
        self.lock = threading.Lock()
        self.total = 0
        self.rejected = collections.Counter()
        self._out_f = None

        # Pre-load any already written V9 west recipes (for resume/top-up mode)
        if out_path.exists():
            for ln in out_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    u = rec.get("url", "")
                    if u:
                        self.seen_urls.add(u)
                    tk = norm_title_key(rec.get("title", ""))
                    for lid in rec.get("targetRegions", []):
                        if lid in leaves:
                            self.seen_leaf_titles[lid].add(tk)
                            self.leaf_counts[lid] += 1
                            if len(self.samples_by_leaf[lid]) < 6:
                                self.samples_by_leaf[lid].append(rec.get("title", ""))
                    self.source_counts[rec.get("source", "unknown")] += 1
                    self.channel_counts[rec.get("extractedVia", "unknown")] += 1
                    self.total += 1
                except Exception:
                    continue

    def open(self, append: bool = False) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        if not append:
            self.seen_leaf_titles.clear()
            self.leaf_counts.clear()
            self.source_counts.clear()
            self.channel_counts.clear()
            self.samples_by_leaf.clear()
            self.total = 0
        self._out_f = open(self.out_path, mode, encoding="utf-8")

    def close(self) -> None:
        if self._out_f:
            self._out_f.flush()
            self._out_f.close()
            self._out_f = None

    def try_add(
        self,
        raw_title: str,
        raw_ings: List[str],
        instructions: str,
        cook_minutes: Optional[int],
        cuisine_hint: str,
        category_hint: str,
        keywords_hint: str,
        meta_tags: str,
        source: str,
        trust_tier: str,
        extracted_via: str,
        leaf_id: str,
        url: str,
        max_per_leaf: int = 36,
    ) -> bool:
        leaf = self.leaves.get(leaf_id)
        if not leaf:
            return False

        title = clean_dish_title(raw_title)
        if not title:
            with self.lock:
                self.rejected["bad_title"] += 1
            return False

        ings = clean_ingredients(raw_ings)
        if len(ings) < 4:
            with self.lock:
                self.rejected["few_ings"] += 1
            return False

        if leaf.halal_strict or is_muslim_leaf(leaf.id, leaf.country_id):
            if PORK_RE.search(title) or any(PORK_RE.search(ing) for ing in ings):
                with self.lock:
                    self.rejected["pork"] += 1
                return False

        if violates_foreign_leak(title, leaf.country_id, leaf.dish_only_re):
            with self.lock:
                self.rejected["foreign_leak"] += 1
            return False

        tk = norm_title_key(title)
        if len(tk) < 3:
            return False

        with self.lock:
            if self.leaf_counts[leaf_id] >= max_per_leaf:
                return False
            if url and url in self.seen_urls:
                return False
            if tk in self.seen_leaf_titles[leaf_id]:
                self.rejected["dup_title"] += 1
                return False

            # Enrich cuisine/keywords hints gently with verified target leaf name
            c_hint = cuisine_hint.strip()
            if leaf.name.lower() not in c_hint.lower():
                c_hint = f"{c_hint}, {leaf.name}, {leaf.country_name}".strip(", ")
            kw_hint = keywords_hint.strip()
            if leaf.name.lower() not in kw_hint.lower():
                kw_hint = f"{kw_hint}, {leaf.name}".strip(", ")

            record = {
                "title": title,
                "ingredients": ings,
                "instructions": strip_tags(instructions)[:1600],
                "cookMinutes": cook_minutes,
                "cuisineHint": c_hint,
                "categoryHint": category_hint.strip(),
                "keywordsHint": kw_hint,
                "metaTags": meta_tags.strip(),
                "source": source,
                "trustTier": trust_tier,
                "requiresExplicitRegionMatch": False,
                "coversAll195Countries": False,
                "extractedVia": extracted_via,
                "targetCountries": [leaf.country_id],
                "targetRegions": [leaf.id],
                "url": url,
            }
            self._out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if self.total % 25 == 0:
                self._out_f.flush()
            if url:
                self.seen_urls.add(url)
            self.seen_leaf_titles[leaf_id].add(tk)
            self.leaf_counts[leaf_id] += 1
            self.source_counts[source] += 1
            self.channel_counts[extracted_via] += 1
            if len(self.samples_by_leaf[leaf_id]) < 6:
                self.samples_by_leaf[leaf_id].append(title)
            self.total += 1
            return True


class HostRateLimiter:
    def __init__(self, min_delay: float = 0.18):
        self.min_delay = min_delay
        self._locks: Dict[str, threading.Lock] = {}
        self._last: Dict[str, float] = {}
        self._blocked: Dict[str, int] = collections.Counter()
        self._guard = threading.Lock()

    def is_blocked(self, host: str) -> bool:
        with self._guard:
            return self._blocked[host] >= 4

    def record_block(self, host: str) -> None:
        with self._guard:
            self._blocked[host] += 1

    def record_ok(self, host: str) -> None:
        with self._guard:
            self._blocked[host] = 0

    def wait(self, host: str) -> None:
        with self._guard:
            lk = self._locks.get(host)
            if lk is None:
                lk = threading.Lock()
                self._locks[host] = lk
        with lk:
            now = time.monotonic()
            last = self._last.get(host, 0.0)
            gap = self.min_delay - (now - last)
            if gap > 0:
                time.sleep(gap)
            self._last[host] = time.monotonic()


# ---------------------------------------------------------------------------
# 5. Stage 1: Full-Sitemap Indexing + Leaf-Targeted Web Recipe Harvesting
# ---------------------------------------------------------------------------

def run_stage1_web_sites(
    manifest: Dict[str, Any],
    leaves: Dict[str, LeafTarget],
    by_country: Dict[str, List[str]],
    store: HarvestStore,
    max_per_leaf: int = 34,
    dry_run: bool = False,
) -> int:
    t0 = time.time()
    enc_sites = manifest.get("encyclopedicSites", [])
    reg_sites = manifest.get("regionalSpecialistSites", [])
    all_sites = []
    for s in enc_sites:
        all_sites.append({**s, "isEnc": True, "countries": []})
    for s in reg_sites:
        all_sites.append({**s, "isEnc": False, "trustTier": s.get("trustTier", "regional_strict")})

    print(f"\n=== Stage 1: Indexing Sitemaps Across {len(all_sites)} Verified Sites ===", flush=True)

    # Build fast inverted token -> leaf_ids map for O(1) URL scoring!
    tok_to_leaves: Dict[str, Set[str]] = collections.defaultdict(set)
    for lid, lf in leaves.items():
        for tok in lf.single_tokens:
            tok_to_leaves[tok].add(lid)
        for ks in lf.kw_slugs:
            for p in ks.split("-"):
                if len(p) >= 4:
                    tok_to_leaves[p].add(lid)
        if lf.country_slug:
            for p in lf.country_slug.split("-"):
                if len(p) >= 4:
                    tok_to_leaves[p].add(lid)

    cache_path = Path("/Users/k/.gemini/antigravity/brain/f1240dc5-31bf-4fbe-8e94-a1eceb4c02c3/scratch/sitemap_cache_v9_west.json")
    site_by_id = {s["id"]: s for s in all_sites}
    site_urls: Dict[str, Tuple[Dict[str, Any], List[str]]] = {}

    if cache_path.exists() and (time.time() - cache_path.stat().st_mtime < 7200):
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        total_indexed = 0
        missing_sites = [s for s in all_sites if s["id"] not in cached]
        if missing_sites:
            def fetch_missing(site: Dict[str, Any]) -> Tuple[str, List[str]]:
                sess = requests.Session()
                urls = parse_sitemap_urls(sess, site["postSitemap"], max_sub_sitemaps=5, max_urls=4000)
                if len(urls) < 150 and site.get("sitemapIndex") and site["sitemapIndex"] != site["postSitemap"]:
                    extra = parse_sitemap_urls(sess, site["sitemapIndex"], max_sub_sitemaps=5, max_urls=4000)
                    urls = list(dict.fromkeys(urls + extra))
                return site["id"], [u for u in urls if u.startswith("http") and u.rstrip("/").count("/") >= 3 and not BAD_URL_RE.search(u)]
            with ThreadPoolExecutor(max_workers=16) as pool:
                for sid, urls in pool.map(fetch_missing, missing_sites):
                    if urls:
                        cached[sid] = urls
            try:
                cache_path.write_text(json.dumps(cached), encoding="utf-8")
            except Exception:
                pass
        for sid, urls in cached.items():
            if sid in site_by_id:
                clean = [u for u in urls if u not in store.seen_urls]
                if clean:
                    site_urls[sid] = (site_by_id[sid], clean)
                    total_indexed += len(clean)
        print(f"  Loaded {total_indexed:,} cached (+{len(missing_sites)} new) recipe URLs across {len(site_urls)} sitemaps in {time.time() - t0:.1f}s", flush=True)
    else:
        def fetch_site_sitemap(site: Dict[str, Any]) -> Tuple[str, Dict[str, Any], List[str]]:
            sess = requests.Session()
            max_sub = int(site.get("maxSubSitemaps", 8 if site["isEnc"] else 5))
            max_u = 12000 if site["isEnc"] else 4000
            urls = parse_sitemap_urls(sess, site["postSitemap"], max_sub_sitemaps=max_sub, max_urls=max_u)
            if (site["isEnc"] or len(urls) < 150) and site.get("sitemapIndex") and site["sitemapIndex"] != site["postSitemap"]:
                extra = parse_sitemap_urls(sess, site["sitemapIndex"], max_sub_sitemaps=max_sub, max_urls=max_u)
                seen_u = set(urls)
                for u in extra:
                    if u not in seen_u:
                        seen_u.add(u)
                        urls.append(u)
            clean = [
                u for u in urls
                if u.startswith("http") and u.rstrip("/").count("/") >= 3 and not BAD_URL_RE.search(u) and u not in store.seen_urls
            ]
            return site["id"], site, clean

        total_indexed = 0
        raw_cache: Dict[str, List[str]] = {}
        with ThreadPoolExecutor(max_workers=28) as pool:
            futs = [pool.submit(fetch_site_sitemap, s) for s in all_sites]
            for fut in as_completed(futs):
                sid, site, urls = fut.result()
                if urls:
                    site_urls[sid] = (site, urls)
                    raw_cache[sid] = urls
                    total_indexed += len(urls)
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(raw_cache), encoding="utf-8")
        except Exception:
            pass
        print(f"  Indexed {total_indexed:,} candidate recipe URLs across {len(site_urls)} live sitemaps in {time.time() - t0:.1f}s", flush=True)

    # Match every indexed URL to its best-matching West target leaf(s)
    leaf_queues: Dict[str, List[Tuple[int, str, Dict[str, Any]]]] = collections.defaultdict(list)
    for sid, (site, urls) in site_urls.items():
        site_cids = set(site.get("countries") or [])
        candidate_leaves_for_site: Optional[Set[str]] = None
        if not site["isEnc"] and site_cids:
            candidate_leaves_for_site = set()
            for cid in site_cids:
                candidate_leaves_for_site.update(by_country.get(cid, []))
            if not candidate_leaves_for_site:
                continue

        for u in urls:
            low = u.lower().rstrip("/")
            slug = low.split("/")[-1]
            slug_tokens = {tok for tok in re.split(r"[-_/0-9]+", slug) if len(tok) >= 4}
            # Candidate leaves via inverted index + site country leaves
            cand_lids: Set[str] = set()
            for tok in slug_tokens:
                if tok in tok_to_leaves:
                    cand_lids.update(tok_to_leaves[tok])
            if candidate_leaves_for_site is not None:
                if cand_lids:
                    inter = cand_lids & candidate_leaves_for_site
                    cand_lids = inter if inter else (candidate_leaves_for_site if len(site_cids) <= 2 else set())
                elif len(site_cids) <= 2:
                    # Dedicated 1-2 country specialist site (e.g. Guam, Portugal, Germany, Switzerland, Belgium, Peru, Chile, Sweden, Egypt, Morocco, Ethiopia, NZ)
                    cand_lids = candidate_leaves_for_site
            if not cand_lids:
                continue

            best_sc = 0
            best_lid = None
            for lid in cand_lids:
                lf = leaves[lid]
                sc = score_url_for_leaf(slug, slug_tokens, lf, is_country_specialist=(lf.country_id in site_cids))
                if sc > best_sc:
                    best_sc = sc
                    best_lid = lid
            # Dedicated single-leaf specialist (e.g. Guam/Faroe/Greenland/Belgium) can sample even slug_sc==0 (page text still validated!)
            if best_lid is None and candidate_leaves_for_site is not None and len(site_cids) == 1 and len(candidate_leaves_for_site) >= 1:
                best_lid = sorted(candidate_leaves_for_site)[hash(u) % len(candidate_leaves_for_site)]
                best_sc = 2
            min_sc = 2 if (candidate_leaves_for_site is not None and len(site_cids) <= 2) else 7
            if best_lid and best_sc >= min_sc:
                leaf_queues[best_lid].append((best_sc, u, site))

    # Build ROUND-ROBIN interleaved fetch queue so ALL 141 leaves populate simultaneously!
    per_leaf_picked: Dict[str, List[Tuple[int, str, str, Dict[str, Any]]]] = {}
    seen_job_urls: Set[str] = set()
    for lid, lf in leaves.items():
        q = leaf_queues.get(lid, [])
        q.sort(key=lambda x: (-x[0], x[1]))
        host_cap: collections.Counter = collections.Counter()
        need = max(0, max_per_leaf - store.leaf_counts[lid])
        target_urls = max(need * 3, 50)
        picked_list = []
        for sc, u, site in q:
            if len(picked_list) >= target_urls:
                break
            if u in seen_job_urls:
                continue
            h = urlparse(u).netloc
            if host_cap[h] >= 20:
                continue
            host_cap[h] += 1
            seen_job_urls.add(u)
            picked_list.append((sc, lid, u, site))
        if picked_list:
            per_leaf_picked[lid] = picked_list

    # Round-robin across leaves (ordered by smallest queue first within each round)
    ordered_lids = sorted(per_leaf_picked.keys(), key=lambda x: len(per_leaf_picked[x]))
    fetch_jobs: List[Tuple[int, str, str, Dict[str, Any]]] = []
    max_depth = max((len(v) for v in per_leaf_picked.values()), default=0)
    for r_idx in range(max_depth):
        for lid in ordered_lids:
            lst = per_leaf_picked[lid]
            if r_idx < len(lst):
                fetch_jobs.append(lst[r_idx])

    covered_in_sitemaps = sum(1 for lid in leaves if len(leaf_queues.get(lid, [])) > 0)
    print(f"  Matched {len(fetch_jobs):,} round-robin URLs covering {covered_in_sitemaps}/{len(leaves)} West leaves!", flush=True)
    if dry_run:
        return 0

    limiter = HostRateLimiter(min_delay=0.14)
    kept_stage1 = 0
    tried = 0
    t_fetch = time.time()
    max_stage1_sec = 460.0  # 7.7 min cap for Stage 1

    local_sessions = threading.local()

    def get_session() -> requests.Session:
        s = getattr(local_sessions, "session", None)
        if s is None:
            s = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=40, pool_maxsize=40)
            s.mount("http://", adapter)
            s.mount("https://", adapter)
            local_sessions.session = s
        return s

    def process_job(job: Tuple[int, str, str, Dict[str, Any]]) -> int:
        if time.time() - t_fetch > max_stage1_sec:
            return 0
        _, primary_lid, u, site = job
        with store.lock:
            if store.leaf_counts[primary_lid] >= max_per_leaf or u in store.seen_urls:
                return 0
        host = urlparse(u).netloc
        if limiter.is_blocked(host):
            return 0
        limiter.wait(host)
        sess = get_session()
        try:
            resp = sess.get(u, headers=HEADERS, timeout=9)
            if resp.status_code in (401, 403, 429, 503):
                limiter.record_block(host)
                return 0
            if resp.status_code != 200:
                return 0
            limiter.record_ok(host)
            page_html = resp.text

            rec = extract_jsonld_recipe(page_html)
            via = "jsonld"
            if not rec:
                rec = extract_clean_html_recipe(page_html)
                via = "html"
            if not rec:
                return 0

            raw_title = strip_tags(str(rec.get("name", "")))
            raw_ings = rec.get("recipeIngredient") or []
            if isinstance(raw_ings, str):
                raw_ings = [raw_ings]
            if not raw_title or len(raw_ings) < 4:
                return 0

            total_m = parse_iso_minutes(rec.get("totalTime"))
            if total_m is None:
                pm = parse_iso_minutes(rec.get("prepTime")) or 0
                cm = parse_iso_minutes(rec.get("cookTime")) or 0
                total_m = (pm + cm) if (pm + cm) >= 5 else None

            cuis = rec.get("recipeCuisine")
            cuis = ", ".join(str(c) for c in cuis) if isinstance(cuis, list) else str(cuis or "")
            cat = rec.get("recipeCategory")
            cat = ", ".join(str(c) for c in cat) if isinstance(cat, list) else str(cat or "")
            kw = rec.get("keywords")
            kw = ", ".join(str(k) for k in kw) if isinstance(kw, list) else str(kw or "")
            meta = extract_page_meta_tags(page_html)

            # Re-verify best matching leaf within country/candidate set using full recipe text!
            site_cids = set(site.get("countries") or [])
            primary_lf = leaves[primary_lid]
            sib_lids = by_country.get(primary_lf.country_id, [primary_lid])
            best_lid = primary_lid
            best_sc = score_recipe_for_leaf(raw_title, raw_ings, cuis, meta, u, primary_lf, site_cids)
            for sib in sib_lids:
                if sib == primary_lid:
                    continue
                sc = score_recipe_for_leaf(raw_title, raw_ings, cuis, meta, u, leaves[sib], site_cids)
                if sc > best_sc + 2:
                    best_sc = sc
                    best_lid = sib

            # Require genuine regional relevance (>= 8 for multi-country/encyclopedic sites, >= 5 for dedicated 1-2 country specialists, >= 3 for single-leaf specialists)
            if not site["isEnc"] and len(site_cids) == 1 and len(sib_lids) == 1:
                min_rec_sc = 3
            elif not site["isEnc"] and len(site_cids) <= 2:
                min_rec_sc = 5
            else:
                min_rec_sc = 8
            if best_sc < min_rec_sc:
                return 0

            added = store.try_add(
                raw_title=raw_title,
                raw_ings=raw_ings,
                instructions=flatten_instructions(rec.get("recipeInstructions")),
                cook_minutes=total_m,
                cuisine_hint=cuis,
                category_hint=cat,
                keywords_hint=kw,
                meta_tags=meta,
                source=f"web9_{site['id']}",
                trust_tier=site.get("trustTier", "regional_strict"),
                extracted_via=via,
                leaf_id=best_lid,
                url=u,
                max_per_leaf=max_per_leaf,
            )
            return 1 if added else 0
        except Exception:
            return 0

    with ThreadPoolExecutor(max_workers=36) as pool:
        futs = [pool.submit(process_job, j) for j in fetch_jobs]
        for fut in as_completed(futs):
            tried += 1
            kept_stage1 += fut.result()
            if tried % 400 == 0:
                ge15 = sum(1 for lid in leaves if store.leaf_counts[lid] >= 15)
                print(
                    f"  [Stage 1] {tried:5d}/{len(fetch_jobs)} fetched | +{kept_stage1:4d} kept | "
                    f"leaves>=15: {ge15}/{len(leaves)} | {time.time()-t_fetch:.0f}s",
                    flush=True,
                )

    ge15 = sum(1 for lid in leaves if store.leaf_counts[lid] >= 15)
    print(f"  [Stage 1 DONE] +{kept_stage1:,} clean web recipes in {time.time()-t0:.1f}s | leaves>=15: {ge15}/{len(leaves)}", flush=True)
    return kept_stage1


# ---------------------------------------------------------------------------
# 5b. Stage 1B: WP-REST Full-Text Gap Fill for Thin Leaves
# ---------------------------------------------------------------------------

def run_stage1b_wp_search(
    manifest: Dict[str, Any],
    leaves: Dict[str, LeafTarget],
    by_country: Dict[str, List[str]],
    store: HarvestStore,
    min_per_leaf: int = 20,
    max_per_leaf: int = 38,
) -> int:
    thin_leaves = [lf for lid, lf in leaves.items() if store.leaf_counts[lid] < min_per_leaf]
    if not thin_leaves:
        return 0
    thin_leaves.sort(key=lambda lf: store.leaf_counts[lf.id])
    print(f"\n=== Stage 1B: WP-REST Full-Text Gap Fill for {len(thin_leaves)} Thin Leaves (< {min_per_leaf}) ===", flush=True)
    t0 = time.time()

    wp_enc = [
        ("196_flavors", "https://www.196flavors.com"),
        ("international_cuisine", "https://www.internationalcuisine.com"),
        ("global_table_adventure", "https://globaltableadventure.com"),
        ("curious_cuisiniere", "https://www.curiouscuisiniere.com"),
        ("foreign_fork", "https://foreignfork.com"),
        ("taras_multicultural_table", "https://tarasmulticulturaltable.com"),
        ("daring_gourmet", "https://www.daringgourmet.com"),
        ("travel_food_atlas", "https://travelfoodatlas.com"),
        ("global_kitchen_travels", "https://globalkitchentravels.com"),
        ("cooking_the_globe", "https://cookingtheglobe.com"),
    ]
    # Also index regional specialist WP sites by country
    reg_by_cid: Dict[str, List[Tuple[str, str]]] = collections.defaultdict(list)
    for s in manifest.get("regionalSpecialistSites", []):
        if "post-sitemap" in s.get("postSitemap", "") or "wp-sitemap" in s.get("postSitemap", ""):
            for c in s.get("countries", []):
                reg_by_cid[c].append((s["id"], s["baseUrl"].rstrip("/")))

    limiter = HostRateLimiter(min_delay=0.18)
    kept = 0
    max_sec = 210.0

    def search_leaf_wp(lf: LeafTarget) -> int:
        if time.time() - t0 > max_sec:
            return 0
        sess = requests.Session()
        local_kept = 0
        # Choose queries: region name / country name + top iconic dishes
        q_list = []
        if lf.name and lf.name.lower() != lf.country_name.lower():
            q_list.append(lf.name.split("&")[0].split(":")[0].strip())
        if lf.country_name:
            q_list.append(lf.country_name)
        for d in lf.clean_dish_names[:5]:
            short_d = " ".join(d.split()[:3])
            if short_d not in q_list:
                q_list.append(short_d)

        # Pick country specialists first, then encyclopedic sites
        target_sites = reg_by_cid.get(lf.country_id, [])[:5] + wp_enc
        seen_links: Set[str] = set()

        for sid, base in target_sites:
            if time.time() - t0 > max_sec or store.leaf_counts[lf.id] >= min_per_leaf:
                break
            host = urlparse(base).netloc
            if limiter.is_blocked(host):
                continue
            for q in q_list[:3]:
                if time.time() - t0 > max_sec or store.leaf_counts[lf.id] >= min_per_leaf:
                    break
                limiter.wait(host)
                try:
                    r = sess.get(
                        f"{base}/wp-json/wp/v2/posts",
                        params={"search": q, "per_page": 10, "_fields": "link,title,content"},
                        headers=HEADERS,
                        timeout=7,
                    )
                    if r.status_code in (401, 403, 429, 503):
                        limiter.record_block(host)
                        break
                    if r.status_code != 200 or not r.text.startswith("["):
                        break
                    limiter.record_ok(host)
                    posts = r.json()
                    for post in posts:
                        if store.leaf_counts[lf.id] >= min_per_leaf:
                            break
                        link = post.get("link") or ""
                        if not link or link in seen_links or link in store.seen_urls or BAD_URL_RE.search(link):
                            continue
                        seen_links.add(link)
                        ptitle = strip_tags((post.get("title") or {}).get("rendered") or "")
                        phtml = (post.get("content") or {}).get("rendered") or ""
                        # Quick relevance pre-check on title + content snippet
                        ctx = fold_ascii(ptitle + " " + link + " " + phtml[:2000])
                        if not (lf.native_re.search(ptitle) or lf.native_re.search(ctx)):
                            continue

                        rec = extract_clean_html_recipe(phtml)
                        via = "wp_rest_html"
                        if not rec:
                            # Fetch full page for JSON-LD if rendered post didn't embed ingredients directly
                            limiter.wait(host)
                            rp = sess.get(link, headers=HEADERS, timeout=8)
                            if rp.status_code == 200:
                                rec = extract_jsonld_recipe(rp.text) or extract_clean_html_recipe(rp.text)
                                via = "wp_rest_jsonld"
                        if not rec:
                            continue
                        raw_title = strip_tags(str(rec.get("name") or ptitle))
                        raw_ings = rec.get("recipeIngredient") or []
                        if isinstance(raw_ings, str):
                            raw_ings = [raw_ings]
                        if not raw_title or len(raw_ings) < 4:
                            continue
                        cuis = rec.get("recipeCuisine")
                        cuis = ", ".join(str(c) for c in cuis) if isinstance(cuis, list) else str(cuis or "")
                        if store.try_add(
                            raw_title=raw_title,
                            raw_ings=raw_ings,
                            instructions=flatten_instructions(rec.get("recipeInstructions")),
                            cook_minutes=parse_iso_minutes(rec.get("totalTime")),
                            cuisine_hint=cuis,
                            category_hint="",
                            keywords_hint=lf.name,
                            meta_tags=f"wp_search, {q}",
                            source=f"wp9_{sid}",
                            trust_tier="encyclopedic_country_tagged",
                            extracted_via=via,
                            leaf_id=lf.id,
                            url=link,
                            max_per_leaf=max_per_leaf,
                        ):
                            local_kept += 1
                except Exception:
                    continue
        return local_kept

    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(search_leaf_wp, lf) for lf in thin_leaves]
        for fut in as_completed(futs):
            kept += fut.result()

    ge15 = sum(1 for lid in leaves if store.leaf_counts[lid] >= 15)
    print(f"  [Stage 1B DONE] +{kept:,} WP-REST recipes in {time.time()-t0:.1f}s | leaves>=15: {ge15}/{len(leaves)}", flush=True)
    return kept


# ---------------------------------------------------------------------------
# 6. Stage 2: Wikibooks Cookbook MediaWiki Search (Targeted for Thin Leaves)
# ---------------------------------------------------------------------------

def parse_wikibooks_wikitext(wikitext: str) -> Optional[Tuple[List[str], str]]:
    if not wikitext or len(wikitext) < 80:
        return None
    m_ing = re.search(r"==\s*Ingredients\s*==(.*?)(?:\n==[^=]|$)", wikitext, re.I | re.S)
    if not m_ing:
        return None
    ing_lines = []
    for ln in m_ing.group(1).splitlines():
        s = ln.strip()
        if not s.startswith("*"):
            continue
        s = re.sub(r"^\*+\s*", "", s)
        s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", s)
        s = re.sub(r"\{\{[^}]+\}\}", "", s)
        s = re.sub(r"'{2,}", "", s).strip()
        if 2 <= len(s) <= 140:
            ing_lines.append(s)
    if len(ing_lines) < 4:
        return None
    m_proc = re.search(r"==\s*(?:Procedure|Directions|Instructions|Method|Preparation)\s*==(.*?)(?:\n==[^=]|$)", wikitext, re.I | re.S)
    inst = ""
    if m_proc:
        raw = m_proc.group(1)
        raw = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", raw)
        raw = re.sub(r"\{\{[^}]+\}\}", "", raw)
        raw = re.sub(r"'{2,}", "", raw)
        inst = re.sub(r"\s+", " ", raw).strip()[:1600]
    return ing_lines[:30], inst


def run_stage2_wikibooks(
    leaves: Dict[str, LeafTarget],
    store: HarvestStore,
    min_per_leaf: int = 22,
    max_per_leaf: int = 34,
) -> int:
    thin_leaves = sorted(
        [lf for lid, lf in leaves.items() if store.leaf_counts[lid] < min_per_leaf],
        key=lambda lf: store.leaf_counts[lf.id],
    )
    if not thin_leaves:
        return 0
    print(f"\n=== Stage 2: Wikibooks Cookbook Search (Polite Serial) for {len(thin_leaves)} Leaves (< {min_per_leaf}) ===", flush=True)
    t0 = time.time()
    endpoint = "https://en.wikibooks.org/w/api.php"
    sess = requests.Session()
    kept = 0
    max_sec = 90.0

    for lf in thin_leaves:
        if time.time() - t0 > max_sec:
            break
        queries = []
        if lf.name and lf.name.lower() != lf.country_name.lower():
            queries.append(lf.name.split("&")[0].split(":")[0].strip())
        if lf.country_name:
            queries.append(lf.country_name)
        for d in lf.clean_dish_names[:4]:
            queries.append(" ".join(d.split()[:3]))

        found_titles: List[str] = []
        seen_t: Set[str] = set()
        rate_limited = False
        for q in queries[:4]:
            if len(found_titles) >= 16 or time.time() - t0 > max_sec:
                break
            try:
                r = sess.get(
                    endpoint,
                    params={"action": "query", "list": "search", "srnamespace": 102, "srsearch": q, "srlimit": 6, "format": "json"},
                    headers={"User-Agent": WIKI_UA},
                    timeout=8,
                )
                time.sleep(0.35)
                if r.status_code == 429:
                    rate_limited = True
                    break
                if r.status_code != 200:
                    continue
                for hit in r.json().get("query", {}).get("search", []):
                    pt = hit.get("title", "")
                    if pt.startswith("Cookbook:") and pt not in seen_t and "/" not in pt:
                        seen_t.add(pt)
                        found_titles.append(pt)
            except Exception:
                continue
        if rate_limited:
            print("  [Wikibooks] HTTP 429 — stopping Stage 2 politely.", flush=True)
            break

        if not found_titles:
            continue
        try:
            r2 = sess.get(
                endpoint,
                params={
                    "action": "query", "prop": "revisions", "rvprop": "content", "rvslots": "main",
                    "titles": "|".join(found_titles[:20]), "format": "json",
                },
                headers={"User-Agent": WIKI_UA},
                timeout=10,
            )
            time.sleep(0.35)
            if r2.status_code == 429:
                print("  [Wikibooks] HTTP 429 — stopping Stage 2 politely.", flush=True)
                break
            if r2.status_code != 200:
                continue
            for p in r2.json().get("query", {}).get("pages", {}).values():
                if store.leaf_counts[lf.id] >= min_per_leaf:
                    break
                pt = p.get("title", "")
                revs = p.get("revisions") or []
                if not revs:
                    continue
                wtxt = revs[0].get("slots", {}).get("main", {}).get("*") or revs[0].get("*") or ""
                parsed = parse_wikibooks_wikitext(wtxt)
                if not parsed:
                    continue
                ings, inst = parsed
                ct = re.sub(r"\s*\([^)]*\)$", "", re.sub(r"^Cookbook:", "", pt).strip()).strip()
                blob = fold_ascii(ct + " " + wtxt[:1200])
                if not (lf.native_re.search(ct) or lf.native_re.search(blob)):
                    continue
                url = f"https://en.wikibooks.org/wiki/{pt.replace(' ', '_')}"
                if store.try_add(
                    raw_title=ct,
                    raw_ings=ings,
                    instructions=inst,
                    cook_minutes=None,
                    cuisine_hint=f"{lf.name}, {lf.country_name}",
                    category_hint="",
                    keywords_hint=lf.name,
                    meta_tags=f"wikibooks, {lf.country_name}",
                    source="wikibooks_v9_west",
                    trust_tier="encyclopedic_country_tagged",
                    extracted_via="mediawiki",
                    leaf_id=lf.id,
                    url=url,
                    max_per_leaf=max_per_leaf,
                ):
                    kept += 1
        except Exception:
            continue

    ge15 = sum(1 for lid in leaves if store.leaf_counts[lid] >= 15)
    print(f"  [Stage 2 DONE] +{kept:,} Wikibooks recipes in {time.time()-t0:.1f}s | leaves>=15: {ge15}/{len(leaves)}", flush=True)
    return kept


# ---------------------------------------------------------------------------
# 7. Stage 3: YouTube Authentic Regional Creators (yt-dlp metadata/description)
# ---------------------------------------------------------------------------

YT_MEASUREMENT_RE = re.compile(
    r"(?:^\s*[-•*▪▫◦\d¼½¾⅓⅔⅛]+\s*|"
    r"\b(?:cups?|tbsp|tsp|tablespoons?|teaspoons?|grams?|g\b|kg\b|oz\b|ounces?|lbs?|pounds?|ml\b|liters?|cloves?|pinch|bunch|stalks?|slices?|sprigs?|handful|pieces?|cans?|medium|large|small)\b)",
    re.I,
)
YT_URL_SOCIAL_RE = re.compile(r"(https?://|www\.|instagram|facebook|tiktok|twitter|patreon|subscribe|music|track:|copyright|affiliate|amazon|equipment|camera|lens|business inquiries)", re.I)


def parse_youtube_recipe_description(desc: str) -> Optional[Tuple[List[str], str]]:
    if not desc or len(desc) < 120:
        return None
    lines = [ln.strip() for ln in desc.splitlines()]
    # Locate an "Ingredients" section
    start_idx = -1
    for i, ln in enumerate(lines):
        if re.match(r"^(?:[\W_]*)(?:ingredients|what you(?:'ll)? need|recipe ingredients)(?:[\W_]*)$", ln, re.I) or re.match(r"^ingredients\s*[:\-–—]", ln, re.I):
            start_idx = i + 1
            break
    if start_idx == -1:
        return None

    ings: List[str] = []
    inst_lines: List[str] = []
    in_inst = False
    blank_run = 0

    for ln in lines[start_idx:]:
        if not ln:
            blank_run += 1
            if blank_run >= 2 and len(ings) >= 4 and not in_inst:
                # Could be instructions after blank lines, or end of recipe
                continue
            continue
        blank_run = 0
        if YT_URL_SOCIAL_RE.search(ln):
            if in_inst or len(ings) >= 4:
                break
            continue
        if re.match(r"^(?:[\W_]*)(?:instructions|directions|method|preparation|steps|how to make|procedure)(?:[\W_]*)$", ln, re.I):
            in_inst = True
            continue
        if re.match(r"^(?:[\W_]*)(?:timestamps?|chapters?|00:00|0:00|music|follow me|connect|more recipes|related)", ln, re.I):
            break

        if not in_inst:
            clean_ln = re.sub(r"^[\-•*▪▫◦►▸✅👉]+\s*", "", ln).strip()
            if 3 <= len(clean_ln) <= 120 and not clean_ln.endswith(":"):
                if YT_MEASUREMENT_RE.search(clean_ln):
                    ings.append(clean_ln)
                elif len(clean_ln.split()) <= 6 and not re.search(r"[!?]|subscribe|comment|like|video", clean_ln, re.I):
                    ings.append(clean_ln)
            if len(ings) >= 32:
                break
        else:
            if 10 <= len(ln) <= 400 and not re.match(r"^\d+:\d+", ln):
                inst_lines.append(ln)
            if len(inst_lines) >= 12:
                break

    ings = clean_ingredients(ings)
    if len(ings) < 4:
        return None
    inst = " ".join(inst_lines)[:1500]
    if not inst:
        # Grab brief summary paragraph before ingredients
        pre = [x for x in lines[: max(0, start_idx - 1)] if 25 <= len(x) <= 280 and not YT_URL_SOCIAL_RE.search(x)]
        inst = " ".join(pre[:3])[:1000]
    return ings, inst


def run_stage3_youtube(
    leaves: Dict[str, LeafTarget],
    store: HarvestStore,
    min_per_leaf: int = 20,
    max_per_leaf: int = 34,
    max_wall_sec: float = 240.0,
) -> int:
    thin_leaves = [lf for lid, lf in leaves.items() if store.leaf_counts[lid] < min_per_leaf]
    if not thin_leaves:
        return 0
    # Sort thinnest leaves first!
    thin_leaves.sort(key=lambda lf: store.leaf_counts[lf.id])
    print(f"\n=== Stage 3: YouTube Regional Creators (yt-dlp) for {len(thin_leaves)} Thin Leaves (< {min_per_leaf}) ===", flush=True)
    t0 = time.time()
    kept = 0
    abort_yt = threading.Event()

    def harvest_leaf_yt(lf: LeafTarget) -> int:
        if abort_yt.is_set() or (time.time() - t0 > max_wall_sec):
            return 0
        local_kept = 0
        # Pick up to 6 iconic dishes not already in this leaf!
        existing_keys = store.seen_leaf_titles.get(lf.id, set())
        queries: List[Tuple[str, str]] = []
        region_tag = lf.name if lf.name.lower() != lf.country_name.lower() else lf.country_name
        for d in lf.clean_dish_names:
            if norm_title_key(d) not in existing_keys:
                queries.append((d, f"{d} {region_tag} recipe"))
            if len(queries) >= 7:
                break
        for sq in lf.search_queries[:3]:
            if len(queries) >= 9:
                break
            queries.append((lf.name, sq))

        for dish_hint, q in queries:
            if abort_yt.is_set() or (time.time() - t0 > max_wall_sec):
                break
            if store.leaf_counts[lf.id] >= min_per_leaf:
                break
            try:
                proc = subprocess.run(
                    ["yt-dlp", "--skip-download", "--no-warnings", "--ignore-errors", "-J", f"ytsearch3:{q}"],
                    capture_output=True,
                    text=True,
                    timeout=32,
                )
                stderr_low = (proc.stderr or "").lower()
                if any(tok in stderr_low for tok in ("sign in to confirm", "captcha", "429", "too many requests", "bot")):
                    print("  [YT] Bot-check/rate-limit detected — halting Stage 3 politely.", flush=True)
                    abort_yt.set()
                    break
                if not proc.stdout.strip():
                    continue
                data = json.loads(proc.stdout)
                for entry in data.get("entries") or []:
                    if not isinstance(entry, dict):
                        continue
                    vurl = entry.get("webpage_url") or ""
                    if not vurl or vurl in store.seen_urls:
                        continue
                    vtitle = str(entry.get("title") or "")
                    vdesc = str(entry.get("description") or "")
                    vchan = str(entry.get("uploader") or entry.get("channel") or "youtube")
                    parsed = parse_youtube_recipe_description(vdesc)
                    if not parsed:
                        continue
                    ings, inst = parsed
                    # Prefer clean title; if video title is noisy but matches iconic dish, use clean title
                    ct = clean_dish_title(vtitle)
                    if not ct:
                        continue
                    # Ensure relevance to this leaf
                    if not (lf.native_re.search(ct) or lf.native_re.search(fold_ascii(vtitle + " " + vdesc[:400]))):
                        continue
                    if store.try_add(
                        raw_title=ct,
                        raw_ings=ings,
                        instructions=inst,
                        cook_minutes=None,
                        cuisine_hint=f"{lf.name}, {lf.country_name}",
                        category_hint="",
                        keywords_hint=f"{lf.name}, {dish_hint}",
                        meta_tags=f"youtube, {vchan}",
                        source="youtube_v9_west",
                        trust_tier="regional_strict",
                        extracted_via="youtube_description",
                        leaf_id=lf.id,
                        url=vurl,
                        max_per_leaf=max_per_leaf,
                    ):
                        local_kept += 1
                        break  # 1 clean video per iconic dish query
            except Exception:
                continue
        return local_kept

    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = [pool.submit(harvest_leaf_yt, lf) for lf in thin_leaves]
        for fut in as_completed(futs):
            kept += fut.result()

    ge15 = sum(1 for lid in leaves if store.leaf_counts[lid] >= 15)
    print(f"  [Stage 3 DONE] +{kept:,} YouTube creator recipes in {time.time()-t0:.1f}s | leaves>=15: {ge15}/{len(leaves)}", flush=True)
    return kept


# ---------------------------------------------------------------------------
# 8. Stage 4: Wikipedia Culinary Infobox Gap Filler (ONLY for leaves < 16)
# ---------------------------------------------------------------------------

def parse_wiki_infobox_recipe(wikitext: str) -> Optional[Tuple[List[str], str]]:
    if not wikitext:
        return None
    m_box = re.search(r"\{\{Infobox\s+(?:food|prepared food|dish)(.*?)\n\}\}", wikitext, re.I | re.S)
    if not m_box:
        return None
    box = m_box.group(1)
    raw_ing_chunks = []
    for field in ("main_ingredient", "main_ingredients", "minor_ingredient", "other_ingredients"):
        m = re.search(rf"\|\s*{field}\s*=\s*([^\n]*(?:\n(?!\s*\|)[^\n]*)*)", box, re.I)
        if m and m.group(1).strip():
            raw_ing_chunks.append(m.group(1).strip())
    if not raw_ing_chunks:
        return None

    blob = "\n".join(raw_ing_chunks)
    blob = re.sub(r"<ref[^>]*>.*?</ref>", "", blob, flags=re.I | re.S)
    blob = re.sub(r"<ref[^/>]*/>", "", blob, flags=re.I)
    blob = re.sub(r"<!--.*?-->", "", blob, flags=re.S)
    blob = re.sub(r"\{\{(?:plainlist|flatlist|unbulleted list|hlist|ubl|collapsible list)\|", "\n", blob, flags=re.I)
    blob = re.sub(r"\{\{[^}]+\}\}", " ", blob)
    blob = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", blob)
    blob = re.sub(r"<br\s*/?>", ",", blob, flags=re.I)
    blob = re.sub(r"<[^>]+>", " ", blob)
    blob = re.sub(r"'{2,}", "", blob)
    blob = blob.replace("(", ", ").replace(")", ", ")

    items = []
    for part in re.split(r"[\n,*•;/]+|\band\b|\bor\b", blob):
        s = part.strip(" .:-–—()[]|")
        s = re.sub(r"\s+", " ", s).strip()
        if 2 <= len(s) <= 65 and "|" not in s and "=" not in s and not re.search(r"\b(varies|various|optional|etc|often|sometimes|usually|such as|including|other)\b", s, re.I):
            items.append(s)

    ings = clean_ingredients(items)
    if len(ings) < 4:
        return None

    m_prep = re.search(r"==\s*(?:Preparation|Ingredients and preparation|Cooking|Recipe|Making|Method)\s*==(.*?)(?:\n==[^=]|$)", wikitext, re.I | re.S)
    summary_raw = m_prep.group(1) if m_prep else wikitext[m_box.end() : m_box.end() + 1800]
    summary_raw = re.split(r"\n==\s*(?:References|See also|External links|Notes|Sources|Gallery)", summary_raw, maxsplit=1, flags=re.I)[0]
    summary_raw = re.sub(r"\[\[Category:[^\]]+\]\]", "", summary_raw, flags=re.I)
    summary_raw = re.sub(r"<ref[^>]*>.*?</ref>", "", summary_raw, flags=re.I | re.S)
    summary_raw = re.sub(r"<ref[^/>]*/>", "", summary_raw, flags=re.I)
    summary_raw = re.sub(r"\{\{[^}]+\}\}", "", summary_raw)
    summary_raw = re.sub(r"\[\[(?:File|Image):[^\]]+\]\]", "", summary_raw, flags=re.I)
    summary_raw = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", summary_raw)
    summary_raw = re.sub(r"'{2,}", "", summary_raw)
    summary_raw = re.sub(r"<[^>]+>", " ", summary_raw)
    inst = re.sub(r"\s+", " ", summary_raw).strip()[:1400]
    return ings, inst


def run_stage4_wikipedia_gaps(
    leaves: Dict[str, LeafTarget],
    store: HarvestStore,
    min_per_leaf: int = 18,
    max_per_leaf: int = 34,
) -> int:
    thin_leaves = sorted(
        [lf for lid, lf in leaves.items() if store.leaf_counts[lid] < min_per_leaf],
        key=lambda lf: store.leaf_counts[lf.id],
    )
    if not thin_leaves:
        return 0
    print(f"\n=== Stage 4: Wikipedia Culinary Dish Infobox Gap Filler (Polite Serial) for {len(thin_leaves)} Thin Leaves (< {min_per_leaf}) ===", flush=True)
    t0 = time.time()
    endpoint = "https://en.wikipedia.org/w/api.php"
    sess = requests.Session()
    kept = 0
    max_sec = 120.0

    for lf in thin_leaves:
        if time.time() - t0 > max_sec:
            break
        existing_keys = store.seen_leaf_titles.get(lf.id, set())
        cand_pages: List[str] = []
        seen_p: Set[str] = set()
        rate_limited = False

        cuisine_queries = [f"{lf.country_name} cuisine"]
        if lf.name and lf.name.lower() != lf.country_name.lower():
            cuisine_queries.insert(0, f"{lf.name.split('&')[0].split(':')[0].strip()} cuisine")

        for cq in cuisine_queries[:2]:
            try:
                rc = sess.get(
                    endpoint,
                    params={"action": "query", "list": "search", "srsearch": cq, "srlimit": 2, "format": "json"},
                    headers={"User-Agent": WIKI_UA},
                    timeout=8,
                )
                time.sleep(0.35)
                if rc.status_code == 429:
                    rate_limited = True
                    break
                if rc.status_code == 200:
                    for hit in rc.json().get("query", {}).get("search", []):
                        c_title = hit.get("title", "")
                        if "cuisine" in c_title.lower() or "dishes" in c_title.lower():
                            rl = sess.get(
                                endpoint,
                                params={"action": "query", "prop": "revisions", "rvprop": "content", "rvslots": "main", "titles": c_title, "format": "json"},
                                headers={"User-Agent": WIKI_UA},
                                timeout=8,
                            )
                            time.sleep(0.35)
                            if rl.status_code == 429:
                                rate_limited = True
                                break
                            if rl.status_code == 200:
                                for pg in rl.json().get("query", {}).get("pages", {}).values():
                                    revs = pg.get("revisions") or []
                                    if not revs:
                                        continue
                                    body = revs[0].get("slots", {}).get("main", {}).get("*") or ""
                                    body = re.split(r"\n==\s*(?:See also|References|External links|Notes|Sources)", body, maxsplit=1, flags=re.I)[0]
                                    for m_lk in re.finditer(r"\[\[(?!File:|Image:|Category:|Wikipedia:|Help:|Template:|Special:)([^|\]]+?)(?:\|[^\]]*)?\]\]", body):
                                        lt = m_lk.group(1).strip()
                                        if 3 <= len(lt) <= 65 and lt not in seen_p and "#" not in lt and not lt.lower().startswith(("list of ", "cuisine of ", "history of ", "culture of ")):
                                            seen_p.add(lt)
                                            cand_pages.append(lt)
            except Exception:
                continue
            if rate_limited:
                break
        if rate_limited:
            print("  [Wikipedia] HTTP 429 — stopping Stage 4 politely.", flush=True)
            break

        # Also add direct iconic dish page titles (first 1-2 words or clean dish title)
        for d in lf.clean_dish_names:
            if norm_title_key(d) not in existing_keys and d not in seen_p:
                seen_p.add(d)
                cand_pages.insert(0, d)

        for b in range(0, min(len(cand_pages), 60), 20):
            if store.leaf_counts[lf.id] >= min_per_leaf or time.time() - t0 > max_sec:
                break
            batch = cand_pages[b : b + 20]
            try:
                r2 = sess.get(
                    endpoint,
                    params={
                        "action": "query", "prop": "revisions", "rvprop": "content", "rvslots": "main",
                        "titles": "|".join(batch), "format": "json",
                    },
                    headers={"User-Agent": WIKI_UA},
                    timeout=10,
                )
                time.sleep(0.35)
                if r2.status_code == 429:
                    rate_limited = True
                    break
                if r2.status_code != 200:
                    continue
                for p in r2.json().get("query", {}).get("pages", {}).values():
                    pt = p.get("title", "")
                    revs = p.get("revisions") or []
                    if not revs:
                        continue
                    wtxt = revs[0].get("slots", {}).get("main", {}).get("*") or revs[0].get("*") or ""
                    parsed = parse_wiki_infobox_recipe(wtxt)
                    if not parsed:
                        continue
                    ings, inst = parsed
                    ct = re.sub(r"\s*\([^)]*\)$", "", pt).strip()
                    if not (lf.native_re.search(ct) or lf.native_re.search(fold_ascii(wtxt[:3000]))):
                        continue
                    url = f"https://en.wikipedia.org/wiki/{pt.replace(' ', '_')}"
                    if store.try_add(
                        raw_title=ct,
                        raw_ings=ings,
                        instructions=inst,
                        cook_minutes=None,
                        cuisine_hint=f"{lf.name}, {lf.country_name}",
                        category_hint="",
                        keywords_hint=lf.name,
                        meta_tags=f"wikipedia_culinary, {lf.country_name}",
                        source="wikipedia_v9_west",
                        trust_tier="encyclopedic_country_tagged",
                        extracted_via="wikipedia_infobox",
                        leaf_id=lf.id,
                        url=url,
                        max_per_leaf=max_per_leaf,
                    ):
                        kept += 1
            except Exception:
                continue
        if rate_limited:
            print("  [Wikipedia] HTTP 429 — stopping Stage 4 politely.", flush=True)
            break

    ge15 = sum(1 for lid in leaves if store.leaf_counts[lid] >= 15)
    print(f"  [Stage 4 DONE] +{kept:,} Wikipedia culinary infobox recipes in {time.time()-t0:.1f}s | leaves>=15: {ge15}/{len(leaves)}", flush=True)
    return kept


# ---------------------------------------------------------------------------
# 9. Existing URL Loader + Post-Harvest Verifier
# ---------------------------------------------------------------------------

def load_previously_scraped_urls() -> Set[str]:
    seen: Set[str] = set()
    for fn in ("scraped_v4.jsonl", "scraped_v5.jsonl", "scraped_v6.jsonl", "scraped_v7.jsonl", "scraped_v8_us_ru.jsonl"):
        p = ML_DIR / "raw" / fn
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                u = json.loads(ln).get("url", "")
                if u:
                    seen.add(u)
            except Exception:
                continue
    return seen


def print_verification_report(leaves: Dict[str, LeafTarget], store: HarvestStore) -> None:
    print("\n" + "=" * 78)
    print(f"V9 WEST HARVEST VERIFICATION REPORT ({OUT_JSONL.name})")
    print("=" * 78)
    counts = sorted((store.leaf_counts[lid], lid, lf.name, lf.country_id) for lid, lf in leaves.items())
    ge30 = sum(1 for c, *_ in counts if c >= 30)
    ge20 = sum(1 for c, *_ in counts if c >= 20)
    ge15 = sum(1 for c, *_ in counts if c >= 15)
    ge10 = sum(1 for c, *_ in counts if c >= 10)
    zero = sum(1 for c, *_ in counts if c == 0)

    print(f"Total clean recipes written : {store.total:,}")
    print(f"Total West target leaves    : {len(leaves)}")
    print(f"Coverage >=30: {ge30} | >=20: {ge20} | >=15: {ge15} | >=10: {ge10} | empty(0): {zero}")
    print(f"By extraction channel       : {dict(store.channel_counts)}")
    print(f"Rejected by quality gates   : {dict(store.rejected)}")
    print(f"Top 15 sources              : {store.source_counts.most_common(15)}")

    # Independent re-verification of the written JSONL file
    spam_n = pork_n = few_ing_n = non_latin_n = total_lines = 0
    if OUT_JSONL.exists():
        for ln in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            total_lines += 1
            r = json.loads(ln)
            t = r.get("title", "")
            ings = r.get("ingredients", [])
            if len(ings) < 4:
                few_ing_n += 1
            if NON_LATIN_HEAVY_RE.search(t):
                non_latin_n += 1
            if SEVERE_CLICKBAIT_RE.search(t) or DIET_BUZZWORD_RE.search(t) or APPLIANCE_SHORTCUT_RE.search(t) or has_personal_possessive(t):
                spam_n += 1
            lid = (r.get("targetRegions") or [""])[0]
            cid = (r.get("targetCountries") or [""])[0]
            if violates_pork_firewall(t, ings, lid, cid):
                pork_n += 1

    print(f"\nSelf-Audit on {total_lines:,} JSONL lines: spam={spam_n}, pork_violations={pork_n}, <4_ings={few_ing_n}, non_latin={non_latin_n}")

    thin = [x for x in counts if x[0] < 15]
    if thin:
        print(f"\nLeaves still < 15 ({len(thin)}):")
        for c, lid, name, cid in thin[:40]:
            print(f"  {lid:28s} ({name:28s}) n={c:2d} | {store.samples_by_leaf[lid][:4]}")
    else:
        print("\nALL West target leaves achieved >= 15 authentic recipes!")

    print("\nSample harvested dishes across key regions/territories:")
    for c, lid, name, cid in counts[:15] + counts[-15:]:
        print(f"  {lid:28s} ({name:26s}) n={c:2d} | {store.samples_by_leaf[lid][:4]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="foodmap.lol V9 West Multi-Source Hyperregional Harvester")
    parser.add_argument("--dry-run", action="store_true", help="Only index sitemaps and report leaf match coverage")
    parser.add_argument("--append", action="store_true", help="Resume/append to existing ml/raw/scraped_v9_west.jsonl")
    parser.add_argument("--skip-web", action="store_true", help="Skip Stage 1 web sitemap harvesting")
    parser.add_argument("--skip-youtube", action="store_true", help="Skip Stage 3 YouTube creator harvesting")
    parser.add_argument("--min-per-leaf", type=int, default=20, help="Target floor before Stages 2-4 kick in")
    parser.add_argument("--max-per-leaf", type=int, default=34, help="Max recipes per leaf to keep corpus balanced")
    args = parser.parse_args()

    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    leaves, by_country = load_west_targets()
    prev_urls = load_previously_scraped_urls()

    print(
        f"=== foodmap.lol V9 WEST Harvester ===\n"
        f"  West target leaves : {len(leaves)} across {len(by_country)} countries/territories\n"
        f"  Verified web sites : {len(manifest.get('encyclopedicSites', []))} encyclopedic + "
        f"{len(manifest.get('regionalSpecialistSites', []))} specialist\n"
        f"  Skipping prev URLs : {len(prev_urls):,}",
        flush=True,
    )

    store = HarvestStore(OUT_JSONL, prev_urls, leaves)
    if not args.dry_run:
        store.open(append=args.append)

    try:
        if not args.skip_web:
            run_stage1_web_sites(manifest, leaves, by_country, store, max_per_leaf=args.max_per_leaf, dry_run=args.dry_run)
        if not args.dry_run:
            run_stage1b_wp_search(manifest, leaves, by_country, store, min_per_leaf=args.min_per_leaf, max_per_leaf=args.max_per_leaf)
            run_stage2_wikibooks(leaves, store, min_per_leaf=args.min_per_leaf + 2, max_per_leaf=args.max_per_leaf)
            if not args.skip_youtube:
                run_stage3_youtube(leaves, store, min_per_leaf=args.min_per_leaf, max_per_leaf=args.max_per_leaf)
            run_stage4_wikipedia_gaps(leaves, store, min_per_leaf=max(16, args.min_per_leaf - 2), max_per_leaf=args.max_per_leaf)
    finally:
        store.close()

    if not args.dry_run:
        print_verification_report(leaves, store)
    print(f"\n[DONE] V9 West harvester finished in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
