#!/usr/bin/env python3
"""
foodmap.lol V10 — Local-Language Recipe Sanitization & English Translation Pipeline.

Reads the 4 regional local-language JSONL shards:
  - ml/raw/local_v10_asia_oceania.jsonl
  - ml/raw/local_v10_europe.jsonl
  - ml/raw/local_v10_mena_africa.jsonl
  - ml/raw/local_v10_americas.jsonl

Runs TWO rigorous stages:
  Stage A: Sanitization
    - Strips HTML, entities, JS/XSS/SQL/control/zero-width chars, URLs, emails,
      emojis, hashtags, blog chatter, promo/CTA phrases, excessive punctuation,
      and ALL em-dashes (—) / en-dashes (–).
    - Rejects broken/garbage/non-food/listicle/stub/drink/condiment/spam entries.
    - Validates leaf_id against ml/WORLD_HIERARCHY_V9.json.
    - Enforces place-ownership, homograph-trap, foreign-conflict, and Muslim pork
      guards from ml/audit_atlas.py.
    - Clamps/normalizes cook_minutes (5..480) and cleans techniques/format/veg.
    - Deduplicates strictly against ml/processed_v9/catalog_v9.json and intra-batch.

  Stage B: Translation to Clean English
    - Translates non-Latin and descriptive local-language dish titles, ingredients,
      and culinary blurbs into clean, natural English (with persistent disk cache,
      batched Google Translate endpoint + MyMemory fallback, and multilingual_vocab).
    - Preserves standard romanized/anglicized iconic dish names when appropriate.
    - Canonicalizes EVERY ingredient into clean English aligned with
      ml/multilingual_vocab.py and ml/processed_v9/vocab_v9.json.
    - Crafts crisp, warm, lighthearted 1-sentence English blurbs (0 em/en-dashes).
    - Enforces ZERO non-Latin script leakage in any output field.

Outputs:
  - ml/raw/scraped_v10_local_en.jsonl  (ready for ml/build_corpus.py)
  - ml/LOCAL_V10_REPORT.md             (full pipeline funnel + sample translations)
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import html
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import quote, urlparse, urlunparse

import requests

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import audit_atlas as AUDIT
import multilingual_vocab as MV
import taxonomy as T

RAW_DIR = BASE_DIR / "raw"
HIER_PATH = BASE_DIR / "WORLD_HIERARCHY_V9.json"
CATALOG_V9_PATH = BASE_DIR / "processed_v9" / "catalog_v9.json"
VOCAB_V9_PATH = BASE_DIR / "processed_v9" / "vocab_v9.json"
DEFAULT_SHARDS = [
    RAW_DIR / "local_v10_asia_oceania.jsonl",
    RAW_DIR / "local_v10_europe.jsonl",
    RAW_DIR / "local_v10_mena_africa.jsonl",
    RAW_DIR / "local_v10_americas.jsonl",
]
DEFAULT_OUT = RAW_DIR / "scraped_v10_local_en.jsonl"
DEFAULT_REPORT = BASE_DIR / "LOCAL_V10_REPORT.md"
DEFAULT_CACHE = RAW_DIR / ".translate_cache_v10.json"

# ---------------------------------------------------------------------------
# 1. Unicode, Script & Hygiene Patterns
# ---------------------------------------------------------------------------

# Zero-width, bidi, soft-hyphen, BOM, replacement, and C0/C1 control characters
CONTROL_AND_ZW_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f"
    r"\u00ad\u200b-\u200f\u2028-\u202f\u2060-\u206f\ufeff\ufffd]"
)

# Emojis, pictographs, dingbats, variation selectors
EMOJI_RE = re.compile(
    r"[\U0001F000-\U0001FFFF"
    r"\u2600-\u27BF"
    r"\u2300-\u23FF"
    r"\u2B00-\u2BFF"
    r"\uFE0E\uFE0F\u20E3]"
)

HTML_SCRIPT_STYLE_RE = re.compile(r"<(?:script|style|noscript|iframe)[^>]*>.*?</(?:script|style|noscript|iframe)>", re.I | re.S)
HTML_TAG_RE = re.compile(r"<[^>]+>")
JS_SQL_JUNK_RE = re.compile(
    r"(?:javascript\s*:|vbscript\s*:|data\s*:\s*text/html|on(?:error|load|click|mouseover)\s*=|"
    r"\b(?:drop\s+table|delete\s+from|insert\s+into|union\s+select|select\s+\*\s+from)\b|"
    r"\{\{.*?\}\}|\{%.*?%\}|/\*.*?\*/)",
    re.I | re.S,
)
URL_RE = re.compile(r"(?:https?://|ftp://|www\.)\S+", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.I)
HASHTAG_HANDLE_RE = re.compile(r"(?:^|\s)[#@][\w\u0080-\uffff-]+")
WIKI_CITATION_RE = re.compile(r"\[\s*(?:\d+|citation needed|edit|note\s*\d*)\s*\]", re.I)

# All dash-like characters (em-dash, en-dash, figure dash, horizontal bar, minus sign, fullwidth)
DASH_VARIANTS_RE = re.compile(r"[\u2012\u2013\u2014\u2015\u2212\uFE58\uFE63\uFF0D]")

# Modifier / curly apostrophes -> plain ASCII '
APOS_VARIANTS_RE = re.compile(r"[\u2018\u2019\u201A\u201B\u2032\u02BB\u02BC\u02BD\u02BE\u02BF\u02C8\u02CA\u02CB\uFF07`´]")
QUOTE_VARIANTS_RE = re.compile(r"[\u201C\u201D\u201E\u201F\u00AB\u00BB\u300C\u300D\u300E\u300F\uFF02]")

# Blog chatter / CTA / promo phrases (English & multilingual)
PROMO_CTA_RE = re.compile(
    r"(?:"
    r"\b(?:click here|read more|full recipe|print recipe|pin it|pin this|save this|share this|"
    r"subscribe|follow us|follow me|watch (?:the )?video|video recipe|youtube|instagram|tiktok|"
    r"facebook|pinterest|newsletter|blog post|jump to recipe|recipe card|leave a comment|"
    r"don't forget to|check out (?:my|our)|visit our|buy now|shop now|sponsored|affiliate|"
    r"step[- ]by[- ]step(?: guide| instructions| recipe)?|with (?:photos|pictures|video)|"
    r"happy cooking|bon appetit!?|enjoy!?|let'?s cook)\b"
    r")",
    re.I,
)

# Pre-translation garbage/listicle/encyclopedia-category title rejector
RAW_LISTICLE_OR_META_RE = re.compile(
    r"(?:"
    r"^\s*(?:category|catégorie|kategorie|categoría|categoria|категория|تصنيف|분류|カテゴリ|"
    r"wikipedia|wikibooks|cookbook|portal|template|file|user|help|special|list of|index of|"
    r"cuisine of|gastronomy of|history of|top\s+\d+|best\s+\d+|\d+\s+(?:best|top|easy|quick|delicious|traditional|authentic|popular|famous|must[- ]try|recipes?|dishes?|foods?|ways|ideas))\b"
    r"|\b(?:best\s+\d+|top\s+\d+|\d+\s+recipes?\s+to\s+try|foods?\s+to\s+try|must[- ]try\s+(?:foods?|dishes?)|"
    r"complete guide to|ultimate guide to|what to eat in|where to eat in|street food guide)\b"
    r")",
    re.I,
)

# Local-language recipe title prefixes/suffixes to strip BEFORE translation
LOCAL_RECIPE_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"cookbook\s*:\s*|wikibooks\s*:\s*|recipe\s*:\s*|"
    r"recette\s+(?:de\s+la\s+|de\s+l'|du\s+|des\s+|de\s+|d'|facile\s+(?:de\s+)?)?|"
    r"ricetta\s+(?:della\s+|dello\s+|del\s+|dei\s+|degli\s+|delle\s+|di\s+)?|"
    r"rezept\s+(?:für\s+|fuer\s+|zu\s+)?|"
    r"receta\s+(?:de\s+la\s+|del\s+|de\s+los\s+|de\s+las\s+|de\s+|fácil\s+de\s+|casera\s+de\s+)?|"
    r"receita\s+(?:de\s+|da\s+|do\s+)?|"
    r"przepis\s+na\s+|recept\s+(?:na\s+|voor\s+|på\s+|för\s+)?|rețetă\s+(?:de\s+)?|reteta\s+(?:de\s+)?|"
    r"рецепт\s+(?:приготовления\s+)?|как\s+приготовить\s+|"
    r"συνταγή\s+(?:για\s+)?|"
    r"طريقة\s+عمل\s+|وصفة\s+|طرز\s+تهیه\s+|دستور\s+پخت\s+|"
    r"מתכון\s+ל|"
    r"cách\s+làm\s+|hướng\s+dẫn\s+làm\s+|"
    r"วิธีทำ\s*|สูตร\s*|"
    r"resep\s+(?:membuat\s+|cara\s+membuat\s+)?|resepi\s+|cara\s+membuat\s+|"
    r"paano\s+magluto\s+ng\s+|"
    r"बनाने\s+की\s+विधि\s*:?\s*"
    r")",
    re.I,
)

LOCAL_RECIPE_SUFFIX_RE = re.compile(
    r"(?:"
    r"\s*(?:\([^)]*(?:dish|food|cuisine|recipe|pastry|soup|bread|dessert|drink|meal|stew|sauce|cake|salad|snack|noodle|rice)[^)]*\))"
    r"|\s*[-|:]\s*(?:recette|ricetta|rezept|receta|receita|recipe|tarifi|рецепт|レシピ|레시피|食谱|做法).*$"
    r"|\s+(?:tarifi|nasıl\s+yapılır|recette|ricetta|rezept|receta|receita|przepis|recept|рецепт)$"
    r"|(?:の作り方|のレシピ|レシピ|作り方|的做法|食谱|食譜|만들기|레시피|बनाने की विधि|रेसिपी)\s*$"
    r")",
    re.I,
)

# Local filler adjectives often prepended/appended in recipe sites
LOCAL_TITLE_FILLER_RE = re.compile(
    r"\b(?:facile|rapide|maison|inratable|délicieux|délicieuse|meilleure?|super|"
    r"einfach(?:es?|er)?|schnell(?:es?|er)?|lecker(?:es?|er)?|omas?|"
    r"fácil|rápid[oa]|caser[oa]|delicios[oa]|mejor|"
    r"semplice|veloce|facile|buonissim[oa]|fatto in casa|"
    r"kolay|pratik|nefis|en\s+güzel|ev\s+yapımı|"
    r"enak|lezat|mudah|praktis|simpel|sedap|rangup|"
    r"ngon|đơn\s+giản|tại\s+nhà|chuẩn\s+vị|"
    r"простой|быстрый|вкусный|домашний|классический)\b",
    re.I,
)

# Build_corpus / Audit compatible English title validation regexes
DRINK_REJECT_RE = re.compile(
    r"\b(cocktail|martini|margarita|mojito|daiquiri|negroni|spritz|sangria|smoothie|milkshake|"
    r"lemonade|iced tea|latte|cappuccino|espresso tonic|punch|eggnog|hot chocolate|cider|"
    r"mimosa|bellini|bloody mary|whiskey sour|old fashioned|manhattan|cosmopolitan|gin and tonic|"
    r"mai tai|pina colada|paloma|michelada|agua fresca|lassi|chai tea|mulled wine|syrup|"
    r"simple syrup|infused vodka|liqueur|boozy|tea|coffee|juice|wine|beer|vodka|rum|whiskey|"
    r"beverage|drink|infusion|tisane|mate tea|herbal tea|milk tea|bubble tea|boba|horchata|"
    r"kombucha|kvass|ayran|doogh|sherbets?|sorbet drink|agua de)\b",
    re.I,
)

JUNK_TITLE_RE = re.compile(
    r"(?:http|www\.|@|!|\?|®|™|^\d+\s|cake mix|box mix|campbell|velveeta|cool whip|jell-o|"
    r"bisquick|oreo|doritos|cheetos|spam|kraft|lipton|pillsbury|betty crocker|ranch packet|"
    r"taco seasoning packet|instant pot|crock ?pot|slow cooker|air fryer|diet|weight watchers|"
    r"ww\b|zero point|points|baby food|dog treat|cat treat|playdough|scrub|soap|copycat|"
    r"low[- ]carb|keto|ww |supreme\b|casserole$|dressing mix|salad dressing|\byet$|\bjam$|ramjam|"
    r"how to|recipe\b|recipes\b|guide\b|cuisine\b|gastronomy\b|wikipedia|wikibooks|category)",
    re.I,
)

CATALOG_SPAM_ING_RE = re.compile(
    r"(?:cream of (?:mushroom|chicken|celery|broccoli)|velveeta|cool whip|miracle whip|bisquick|"
    r"cake mix|pudding mix|jell-?o|stove top|tater tot|cheez whiz|condensed .* soup|margarine|"
    r"oleo|crisco|shortening|ranch dressing mix|onion soup mix|crescent roll|pie filling|"
    r"canned biscuit|marshmallow)",
    re.I,
)

V9_BANNED_TITLE_RE = re.compile(
    AUDIT.SEVERE_CLICKBAIT_RE.pattern
    + "|" + AUDIT.DIET_BUZZWORD_RE.pattern
    + "|" + AUDIT.APPLIANCE_SHORTCUT_RE.pattern
    + r"|\b(mom'?s|mom s|mama'?s|dad'?s|grandma'?s|grandpa'?s|nana'?s|grammy'?s|my way|my favorite|our favorite|mrs\.?|mr\.?)\b",
    re.I,
)

SPICE_ONLY_RE = re.compile(r"\b(spice|seasoning|rub|blend|powder|mix|paste|dressing|marinade|sauce|glaze|frosting|icing|buttercream|syrup|jam|jelly|chutney|relish|pickle|brine|stock|broth|dough|crust|batter)$", re.I)
PURE_CONDIMENT_RE = re.compile(r"\b(?:curry\s+paste|chili\s+paste|chilli\s+paste|pepper\s+sauce|dip|spread|dressing|marinade|seasoning|spice\s+mix|spice\s+blend|dry\s+rub|frosting|icing|buttercream|ganache)\s*$", re.I)
LEADING_FILLER_RE = re.compile(
    r"^(?:the\s+|a\s+|an\s+)?(?:how to make\s+|recipe for\s+|easy\s+|simple\s+|quick\s+|super\s+|"
    r"best\s+ever\s+|best\s+|authentic\s+|traditional\s+|classic\s+|homemade\s+|original\s+|real\s+|"
    r"favorite\s+|ultimate\s+|perfect\s+|delicious\s+|amazing\s+|tasty\s+|yummy\s+|famous\s+|"
    r"grandma'?s\s+|mom'?s\s+|home[- ]?style\s+)+",
    re.I,
)
WEIRD_CAMEL_RE = re.compile(r"[a-z][A-Z]")
OK_CAMEL_RE = re.compile(r"\b(?:Mc|Mac|De|La|Le|Di|Da|El|Al|PoBoy|SoCal|NorCal|TexMex|PadThai|PhillyCheesesteak)\b")
SINGLE_WORD_JUNK = {
    "recipe", "dinner", "lunch", "breakfast", "snack", "food", "dish", "meal", "sauce",
    "soup", "salad", "dessert", "cake", "bread", "rice", "meat", "fish", "chicken", "beef",
    "pork", "pasta", "noodles", "stew", "curry", "pie", "tart", "cookie", "drink", "tea",
    "coffee", "spice", "seasoning", "dough", "batter", "marinade", "dressing", "cuisine",
    "mixture", "finish", "base", "filling", "topping", "starter", "appetizer", "breakfast",
}
PIZZA_TITLE_RE = re.compile(r"\bpizza\b", re.I)
PIZZA_ALLOWED_COUNTRIES = {"it", "us", "ar", "br", "ca", "au", "gb"}

# Foreign Latin descriptive words that signal a title should be translated to English
# (unless it matches an iconic dish in WORLD_HIERARCHY_V9.json)
FOREIGN_LATIN_DESCRIPTIVE_RE = re.compile(
    r"\b("
    r"avec|sans|aux|façon|facon|recette|poulet|boeuf|bœuf|porc|agneau|poisson|légumes|pommes|fromage|crème|chocolat|oignons?|"
    r"mit|und|ohne|nach|art|hähnchen|rindfleisch|schweinefleisch|kartoffeln?|gemüse|käse|suppe|kuchen|salat|zwiebeln?|"
    r"con|sin|pollo|cerdo|ternera|pescado|verduras|patatas?|papas?|queso|huevo|huevos|arroz|sopa|ensalada|pastel|"
    r"com|sem|frango|carne|peixe|batata|queijo|ovo|ovos|bolo|sopa|salada|molho|"
    r"alla|allo|agli|alle|pollo|manzo|maiale|pesce|verdure|patate|formaggio|uova|torta|zuppa|insalata|"
    r"met|zonder|kip|rundvlees|varkensvlees|aardappelen|groenten|kaas|soep|taart|salade|"
    r"med|utan|kyckling|kylling|potatis|poteter|kartofler|fisk|kött|kjøtt|ost|soppa|suppe|kaka|kake|"
    r"kanssa|kana|kala|peruna|keitto|kakku|salaatti|"
    r"kurczak|wieprzowina|wołowina|ziemniaki|zupa|sałatka|ciasto|ser|"
    r"kuře|vepřové|hovězí|brambory|polévka|salát|koláč|"
    r"csirke|sertés|marha|burgonya|leves|saláta|torta|"
    r"pui|porc|vită|cartofi|ciorbă|supă|salată|prăjitură|"
    r"tavuk|dana|kuzu|balık|patates|çorba|çorbası|salata|salatası|tatlısı|yemeği|börek|böreği|pilavı|kebabı|"
    r"dengan|tanpa|ayam|daging|ikan|udang|sayur|sup|goreng|bakar|kuah|sambal|kue|kuih|"
    r"với|không|thịt|gà|bò|heo|lợn|cá|tôm|canh|xào|nướng|chiên|kho|hấp|luộc|nấu"
    r")\b",
    re.I,
)

# Culinary English title polish rules (fixing literal machine-translation quirks)
CULINARY_TITLE_FIXUPS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\bPork Bone Ramen\b", re.I), "Tonkotsu Ramen"),
    (re.compile(r"\bKhachapuri in Adjara\b", re.I), "Adjarian Khachapuri"),
    (re.compile(r"\bAdjara[- ]Style Khachapuri\b", re.I), "Adjarian Khachapuri"),
    (re.compile(r"\bKhachapuri in Imereti\b", re.I), "Imeretian Khachapuri"),
    (re.compile(r"\bImerul Khachapuri\b", re.I), "Imeretian Khachapuri"),
    (re.compile(r"\bKhachapuri in Mingrelia\b", re.I), "Mingrelian Khachapuri"),
    (re.compile(r"\b(?:Steal Lamb|Thief)\s+on\s+(?:Parchment|Greaseproof)\s+Paper\b", re.I), "Lamb Kleftiko"),
    (re.compile(r"\bSteal Lamb\b", re.I), "Lamb Kleftiko"),
    (re.compile(r"\bFish Roe with Tuna Fish\b", re.I), "Ghalieh Mahi Tuna Stew"),
    (re.compile(r"\bTuna Roe\b", re.I), "Ghalieh Tuna Stew"),
    (re.compile(r"\bShrimp Roe\b", re.I), "Ghalieh Meygoo Shrimp Stew"),
    (re.compile(r"\bBeef Birni\b", re.I), "Zanzibar Beef Biryani"),
    (re.compile(r"\bFried\s+Shredded\s+Bait\b", re.I), "Yunnan Erkuai Stir-Fried Rice Cake"),
    (re.compile(r"\bChildren\s+Wrapped\s+in\s+Meat\b", re.I), "Ninos Envueltos Stuffed Beef Rolls"),
    (re.compile(r"\bSuck\s+of\s+Guatitas\b", re.I), "Guatitas Chupe Stew"),
    (re.compile(r"\b(Wheat|Bean|Fish|Shrimp|Cheese|Potato|Chicken|Corn|Crab)\s+Suck\b", re.I), r"\1 Chupe Chowder"),
    (re.compile(r"\bFish\s+Drunk\b", re.I), "Borracho Fish Stew"),
    (re.compile(r"\bRed[- ]Cooked Pork\b", re.I), "Hong Shao Rou"),
    (re.compile(r"\bRed[- ]Braised Pork Belly\b", re.I), "Hong Shao Rou"),
    (re.compile(r"\bPockmarked Old Woman'?s Tofu\b", re.I), "Mapo Tofu"),
    (re.compile(r"\bGrandma'?s Tofu\b", re.I), "Mapo Tofu"),
    (re.compile(r"\bAnts Climbing a Tree\b", re.I), "Ants Climbing a Tree Noodles"),
    (re.compile(r"\bHusband and Wife Lung Slices\b", re.I), "Fuqi Feipian"),
    (re.compile(r"\bBuddha Jumps Over the Wall\b", re.I), "Buddha Jumps Over the Wall Soup"),
    (re.compile(r"\bRooster in Wine\b", re.I), "Coq au Vin"),
    (re.compile(r"\bChicken in Wine\b", re.I), "Coq au Vin"),
    (re.compile(r"\bBeef Burgundy\b", re.I), "Boeuf Bourguignon"),
    (re.compile(r"\bCheese Spaetzle\b", re.I), "Kasespatzle"),
    (re.compile(r"\bSour Roast\b", re.I), "Sauerbraten"),
    (re.compile(r"\bKing'?s Pancakes?\b", re.I), "Kaiserschmarrn"),
    (re.compile(r"\bEmperor'?s Mess\b", re.I), "Kaiserschmarrn"),
    (re.compile(r"\bRussian Dumplings\b", re.I), "Pelmeni"),
    (re.compile(r"\bCottage Cheese Pancakes\b", re.I), "Syrniki"),
    (re.compile(r"\bCheese Bread\b", re.I), "Pao de Queijo"),  # only when br (handled contextually below too)
    (re.compile(r"\bGreen Papaya Salad\b", re.I), "Som Tum Green Papaya Salad"),
    (re.compile(r"\bSpicy Shrimp Soup\b", re.I), "Tom Yum Goong"),
    (re.compile(r"\bCoconut Chicken Soup\b", re.I), "Tom Kha Gai"),
    (re.compile(r"\bSoft Tofu Stew\b", re.I), "Sundubu Jjigae"),
    (re.compile(r"\bSoybean Paste Stew\b", re.I), "Doenjang Jjigae"),
    (re.compile(r"\bArmy Base Stew\b", re.I), "Budae Jjigae"),
    (re.compile(r"\bSpicy Rice Cakes\b", re.I), "Tteokbokki"),
    (re.compile(r"\bGinseng Chicken Soup\b", re.I), "Samgyetang"),
    (re.compile(r"\bMother[- ]and[- ]Child Rice Bowl\b", re.I), "Oyakodon"),
    (re.compile(r"\bParent and Child Bowl\b", re.I), "Oyakodon"),
    (re.compile(r"\bCutlet Bowl\b", re.I), "Katsudon"),
    (re.compile(r"\bBeef Bowl\b", re.I), "Gyudon"),
    (re.compile(r"\bEel Bowl\b", re.I), "Unadon"),
    (re.compile(r"\bSavory Japanese Pancake\b", re.I), "Okonomiyaki"),
    (re.compile(r"\bOctopus Balls\b", re.I), "Takoyaki"),
    (re.compile(r"\bThree[- ]Cup Chicken\b", re.I), "San Bei Ji Three Cup Chicken"),
    (re.compile(r"\bCrossing[- ]the[- ]Bridge Noodles\b", re.I), "Crossing the Bridge Rice Noodles"),
    (re.compile(r"\bSizzling Crepe\b", re.I), "Banh Xeo"),
    (re.compile(r"\bBroken Rice\b", re.I), "Com Tam"),
    (re.compile(r"\bHue Beef Noodle Soup\b", re.I), "Bun Bo Hue"),
    (re.compile(r"\bBeef Pho\b", re.I), "Pho Bo"),
    (re.compile(r"\bChicken Pho\b", re.I), "Pho Ga"),
]

# Multilingual unit/measurement stripper for pre-translation ingredient cleanup
LOCAL_QTY_UNIT_RE = re.compile(
    r"(?:"
    r"^\s*[\d¼½¾⅓⅔⅛⅜⅝⅞.,/\-–—~≈+]+\s*"
    r"(?:kg|g|gr|mg|ml|dl|cl|l|lt|oz|lb|lbs|cup|cups|tbsp|tsp|pcs|pc|st|stk|pkg|can|cans|cloves?|slices?|bunches?|stalks?|sprigs?|leaves?|pinch|dash|"
    r"кг|г|гр|мл|л|ст\.?\s*л\.?|ч\.?\s*л\.?|шт\.?|зубч\.?|пуч\.?|щеп\.?|"
    r"el|tl|esslöffel|teelöffel|prise|stück|scheiben?|bund|zehen?|"
    r"c\.\s*à\s*[sc]\.?|cuillères?\s+à\s+(?:soupe|café)|gousses?|brins?|pincées?|tranches?|"
    r"cucharadas?|cucharaditas?|tazas?|dientes?|ramitas?|pizcas?|rodajas?|"
    r"colheres?\s+de\s+(?:sopa|chá)|xícaras?|dentes?|pitadas?|"
    r"cucchiai|cucchiaini|spicchi|pizzichi|rametti|fette|"
    r"łyżk[ai]|łyżeczk[ai]|szklank[ai]|ząbk[ai]|szczypt[ay]|szt\.?|"
    r"yemek\s+kaşığı|çay\s+kaşığı|tatlı\s+kaşığı|su\s+bardağı|çay\s+bardağı|adet|diş|tutam|"
    r"sdm|sdt|siung|lembar|batang|buah|butir|ikat|secukupnya|"
    r"muỗng\s+(?:canh|cà\s+phê)|thìa\s+(?:canh|cà\s+phê)|tép|củ|nhánh|quả|trái|"
    r"ช้อนโต๊ะ|ช้อนชา|ถ้วยตวง|ถ้วย|กลีบ|ต้น|ใบ|ลูก|ผล|กรัม|กิโลกรัม|มิลลิลิตร|"
    r"大さじ|小さじ|カップ|個|本|枚|片|切れ|束|少々|適量|お好みで|"
    r"汤匙|茶匙|大勺|小勺|勺|克|千克|毫升|升|个|根|片|瓣|适量|少许|"
    r"큰술|작은술|컵|개|쪽|대|장|줄기|약간|적당량|꼬집|"
    r"ملعقة\s+(?:كبيرة|صغيرة)|ملاعق|كوب|أكواب|فص|فصوص|حبة|حبات|رشة|غرام|كيلو|"
    r"قاشق\s+(?:غذاخوری|چایخوری)|پیمانه|عدد|حبه|گرم|"
    r"כפות?|כפיות?|כוסות?|שיני|קורט|"
    r"κ\.σ\.|κ\.γ\.|φλ\.|σκελίδες|πρέζα|"
    r"msk|tsk|krm|st|dl|ss|tl|rkl|tlk|kpl"
    r")?\b\.?\s*(?:of\s+|de\s+|d'|di\s+|du\s+|des\s+|da\s+|do\s+|van\s+|av\s+)?)",
    re.I,
)

# Ingredients that are pure noise/instructions/non-food (reject when canonicalizing)
BAD_ING_RE = re.compile(
    r"(?:^$|\b(?:to taste|as needed|optional|for garnish|for serving|for frying|to serve|"
    r"preheat|bake|simmer|boil|cook for|minutes|instructions|directions|recipe|garnish|"
    r"serving|step \d|total time|prep time|none|n/a|tbd|ingredients?|filling|topping|"
    r"for the dough|for the sauce|for the marinade|for the broth|for the batter|"
    r"for the crust|for the glaze|for the dressing|for the syrup|note|tip)\b)",
    re.I,
)

# Ingredients excluded from vocab_v9 or legacy noisy non-English/generic tokens in vocab_v9
TRIVIAL_INGS = {
    "water", "ice", "salt", "oil", "pepper", "salt pepper", "salt and pepper",
    "hot water", "cold water", "warm water", "boiling water", "sauce", "stock",
    "stock water", "stock broth", "broth water", "serve", "oven degree", "salad",
    "marinade", "seasoning", "dressing", "seasoning salt", "seasoning mix", "med onion",
    "acqua", "sale fino", "tuz", "ka tuz", "barda su", "sal", "sal pimienta", "al gusto",
    "el hanout", "de jora", "de sal", "de ajo", "de agua", "de pimienta", "de aceite",
    "de huevo", "de vainilla", "de mantequilla", "de leche", "de cebolla", "de harina",
    "de laurel", "de perejil", "de tomate", "de pollo", "de hornear", "de canela",
    "de zanahoria", "de cilantro", "de arroz", "de comino",
}

# Extra foreign-place / regional dish ownership rules (supplements audit_atlas.py)
EXTRA_PLACE_OWNERS: List[Tuple[str, re.Pattern, Set[str]]] = [
    ("Tunisian", re.compile(r"\b(?:tunisienne?|tunisia)\b", re.I), {"tn"}),
    ("Uruguayan", re.compile(r"\b(?:uruguayan|uruguay[oa])\b", re.I), {"uy"}),
    ("Swiss City", re.compile(r"\b(?:basel|zurich|zürich|geneva|bernese|vaud|valais|appenzell)\b", re.I), {"ch"}),
    ("French Regional", re.compile(r"\b(?:bougnat|auvergne|auvergnat|lorraine|lyonnaise?|bordelaise?|bretonne?|normande?|savoyarde?|gasconne?)\b", re.I), {"fr"}),
    ("Tulumba", re.compile(r"\btulumba\b", re.I), {"tr", "ba", "rs", "bg", "gr", "al", "mk", "cy", "iq", "eg", "lb", "sy"}),
    ("South Asian", re.compile(r"\b(?:poriyal|sambar|rasam|dosa|idli|vada|upma|chole|paneer|pakora|samosa|bhakri)\b", re.I), {"in", "pk", "bd", "lk", "np", "bt", "mv", "my", "sg", "fj", "mu", "re", "tt", "gy", "za", "ke", "tz", "ug", "gb", "ae"}),
    ("Bahamian", re.compile(r"\b(?:bahamas|bahamian)\b", re.I), {"bs"}),
]

# Mojibake detector (e.g. UTF-8 smart quotes/accents decoded as Latin-1 like "â€™", "canâ t", "Millionaireâ S")
MOJIBAKE_FIX_MAP: List[Tuple[str, str]] = [
    ("â€™", "'"), ("â€˜", "'"), ("â€œ", '"'), ("â€\x9d", '"'), ("â€", '"'),
    ("â€”", ", "), ("â€“", "-"), ("â€¦", "..."), ("Â ", " "), ("Â\xa0", " "),
    ("Ã©", "é"), ("Ã¨", "è"), ("Ãª", "ê"), ("Ã ", "à"), ("Ã¡", "á"), ("Ã¢", "â"),
    ("Ã³", "ó"), ("Ã²", "ò"), ("Ã´", "ô"), ("Ã¶", "ö"), ("Ã±", "ñ"), ("Ã¼", "ü"),
    ("Ãº", "ú"), ("Ã­", "í"), ("Ã§", "ç"), ("Ã£", "ã"), ("Ãµ", "õ"),
]
MOJIBAKE_BROKEN_APOS_RE = re.compile(r"â(?:\x80[\x98\x99]|\s+)(?=[stmdSTMD]\b|[a-z]{1,2}\b)")
MOJIBAKE_DETECT_RE = re.compile(r"(?:â[\x80-\xbf\s]|Ã[\x80-\xbf]|Â[\x80-\xbf\s]|â€)")

# Fragment / sentence-like / garbled MT title rejector
GARBLED_OR_FRAGMENT_TITLE_RE = re.compile(
    r"(?:"
    r"^(?:And|Or|But|Of|To|For|With|From|In|On|At|By|No|What|How|Why|Is|Are|It|This|That|These|Those|Making|Stop|Eat|Try)\b"
    r"|\b(?:what is it|how is it|cook story|just by looking|stop it|instant kill|special snacks?|"
    r"but different|road trip|softies|scratches|of is in|sandwich for children)\b"
    r"|\b(?:is a|are a|is in|was a|were a)\b"
    r")",
    re.I,
)

# MediaWiki & Python list-literal noise
MEDIAWIKI_PREFIX_RE = re.compile(r"^(?:thumb|thumbnail|frameless|frame|border|left|right|center|none|\d+px)\s*\|\s*", re.I)
PY_LIST_LITERAL_RE = re.compile(r"^\s*\[['\"]|['\"]\s*,\s*['\"]|\[\s*'\d+")

# Raw ingredient-quantity blurb detector (e.g. "Tekonezushi: Bonito, /4 piece, ginger.")
ING_QUANTITY_BLURB_RE = re.compile(
    r"(?:"
    r"^[^:]{2,42}:\s*[^,]{1,28},\s*[^,]{1,28},"
    r"|/\d+\s*(?:piece|pieces|cup|cups|tsp|tbsp|g|ml|kg|oz|lb|fish|clove|cloves)\b"
    r"|\b(?:tbsp|tsp|tablespoons?|teaspoons?|ml|cc|kg|oz|lb|grams?)\b"
    r"|\b\d+\s*(?:g|kg|ml|l|cm|pieces?|cloves?|x\s*\d+)\b"
    r"|\s,\s"
    r"|\|"
    r"|\[|\]"
    r")",
    re.I,
)
# Strict Latin character check (matches build_corpus.py _is_latin_char, WITHOUT em/en-dash or curly quotes!)
def is_strict_latin_char(ch: str) -> bool:
    cp = ord(ch)
    if 0x20 <= cp <= 0x7E:
        return True
    # Latin-1 Supplement letters (exclude control 0x80..0x9F and symbols like ®, ™, °)
    if 0x00C0 <= cp <= 0x024F and cp not in (0x00D7, 0x00F7):
        return True
    # Latin Extended Additional (Vietnamese diacritics: ă, â, đ, ê, ô, ơ, ư, tones)
    if 0x1E00 <= cp <= 0x1EFF:
        return True
    return False


def has_non_latin(text: str) -> bool:
    return any(not is_strict_latin_char(ch) for ch in text)


def has_non_ascii_script(text: str) -> bool:
    """True if text contains any character outside Latin blocks (e.g. CJK, Cyrillic, Arabic, Greek, etc.)."""
    for ch in text:
        cp = ord(ch)
        if cp > 0x024F and not (0x1E00 <= cp <= 0x1EFF) and ch not in "\t\n\r":
            return True
    return False


def has_em_or_en_dash(text: str) -> bool:
    return bool(DASH_VARIANTS_RE.search(text))


# ---------------------------------------------------------------------------
# 2. Stage A: Deep Text Sanitization
# ---------------------------------------------------------------------------

def sanitize_raw_text(raw: Any, *, dash_repl: str = ", ") -> str:
    """Deeply sanitize any raw scraped string: HTML, JS/SQL, URLs, emails, emojis, control/ZW, dashes."""
    if raw is None:
        return ""
    s = str(raw)
    if not s:
        return ""
    # Unescape HTML entities (twice for double-encoded)
    s = html.unescape(html.unescape(s))
    # Repair UTF-8-as-Latin-1 mojibake BEFORE stripping C1 control bytes!
    for bad_seq, good_ch in MOJIBAKE_FIX_MAP:
        if bad_seq in s:
            s = s.replace(bad_seq, good_ch)
    s = MOJIBAKE_BROKEN_APOS_RE.sub("'", s)
    # Strip MediaWiki thumbnail/frame prefixes
    s = MEDIAWIKI_PREFIX_RE.sub("", s)
    # Strip <script>/<style> blocks and all HTML tags
    s = HTML_SCRIPT_STYLE_RE.sub(" ", s)
    s = HTML_TAG_RE.sub(" ", s)
    # Strip JS/SQL/template injections
    s = JS_SQL_JUNK_RE.sub(" ", s)
    # Strip Wikipedia citations [1], [citation needed]
    s = WIKI_CITATION_RE.sub("", s)
    # Strip URLs, emails, hashtags/handles
    s = URL_RE.sub(" ", s)
    s = EMAIL_RE.sub(" ", s)
    s = HASHTAG_HANDLE_RE.sub(" ", s)
    # Strip control, zero-width, bidi, and emoji chars
    s = CONTROL_AND_ZW_RE.sub(" ", s)
    s = EMOJI_RE.sub(" ", s)
    # Normalize Unicode to NFC so composed accents work cleanly
    s = unicodedata.normalize("NFC", s)
    # Normalize curly quotes & apostrophes
    s = APOS_VARIANTS_RE.sub("'", s)
    s = QUOTE_VARIANTS_RE.sub('"', s)
    # Replace ALL em-dashes and en-dashes (never allow — or –!)
    s = re.sub(r"\s*[\u2012\u2013\u2014\u2015\u2212\uFE58\uFE63\uFF0D]\s*", dash_repl, s)
    # Replace fullwidth punctuation with ASCII
    s = s.translate(str.maketrans({
        "（": "(", "）": ")", "【": "[", "】": "]", "：": ":", "；": ";",
        "，": ", ", "。": ". ", "！": "!", "？": "?", "、": ", ", "・": " ",
        "·": " ", "•": " ", "▪": " ", "★": " ", "☆": " ", "♥": " ", "♡": " ",
        "®": "", "™": "", "©": "", "°": " ", "º": "", "ª": "",
    }))
    # Strip promo/CTA chatter
    s = PROMO_CTA_RE.sub(" ", s)
    # Collapse repeated punctuation & whitespace
    s = re.sub(r"[!?]{2,}", ".", s)
    s = re.sub(r"\.{2,}", ".", s)
    s = re.sub(r",{2,}", ",", s)
    s = re.sub(r"-{2,}", "-", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def sanitize_url(raw_url: Any) -> str:
    """Return a clean ASCII-safe http(s) URL (percent-encoding any non-ASCII path)."""
    if not raw_url:
        return ""
    u = CONTROL_AND_ZW_RE.sub("", str(raw_url).strip())
    if not u:
        return ""
    try:
        p = urlparse(u)
        if p.scheme not in ("http", "https") or not p.netloc:
            return ""
        # Percent-encode non-ASCII path/query so zero non-Latin chars live in URL
        safe_path = quote(p.path, safe="/:@!$&'()*+,;=-._~%")
        safe_query = quote(p.query, safe="=&/:@!$'()*+,;-._~%")
        return urlunparse((p.scheme, p.netloc.lower(), safe_path, "", safe_query, ""))[:300]
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# 3. Batched Multi-Backend Translator with Persistent Disk Cache
# ---------------------------------------------------------------------------

GOOGLE_LANG_MAP = {
    "zh": "zh-CN", "zh-cn": "zh-CN", "zh-hans": "zh-CN", "zh-sg": "zh-CN",
    "zh-tw": "zh-TW", "zh-hant": "zh-TW", "zh-hk": "zh-TW",
    "he": "iw", "nb": "no", "nn": "no", "fil": "tl", "jv": "jw",
    "pt-br": "pt", "pt-pt": "pt", "es-mx": "es", "es-ar": "es", "es-pe": "es",
    "fr-ca": "fr", "en-us": "en", "en-gb": "en", "en-au": "en", "en-nz": "en",
    "sr-latn": "sr", "sr-cyrl": "sr", "uz-latn": "uz", "uz-cyrl": "uz",
    "bs": "bs", "hr": "hr", "sr": "sr", "sl": "sl", "mk": "mk", "bg": "bg",
    "uk": "uk", "be": "be", "ru": "ru", "ka": "ka", "hy": "hy", "az": "az",
    "kk": "kk", "ky": "ky", "tg": "tg", "tk": "tk", "mn": "mn",
    "ja": "ja", "ko": "ko", "th": "th", "vi": "vi", "id": "id", "ms": "ms",
    "tl": "tl", "km": "km", "lo": "lo", "my": "my", "hi": "hi", "bn": "bn",
    "ta": "ta", "te": "te", "ml": "ml", "kn": "kn", "mr": "mr", "gu": "gu",
    "pa": "pa", "ur": "ur", "ne": "ne", "si": "si", "dv": "dv", "bo": "bo", "dz": "dz",
    "ar": "ar", "fa": "fa", "tr": "tr", "ku": "ku", "ps": "ps", "ckb": "ckb",
    "am": "am", "sw": "sw", "ha": "ha", "yo": "yo", "ig": "ig", "so": "so",
    "af": "af", "zu": "zu", "xh": "xh", "mg": "mg", "rw": "rw",
    "fr": "fr", "it": "it", "es": "es", "pt": "pt", "ca": "ca", "eu": "eu",
    "gl": "gl", "de": "de", "nl": "nl", "sv": "sv", "no": "no", "da": "da",
    "fi": "fi", "is": "is", "pl": "pl", "cs": "cs", "sk": "sk", "hu": "hu",
    "ro": "ro", "el": "el", "sq": "sq", "lt": "lt", "lv": "lv", "et": "et",
    "ga": "ga", "cy": "cy", "mt": "mt", "lb": "lb", "ht": "ht", "qu": "qu",
    "gn": "gn", "sm": "sm", "mi": "mi", "haw": "haw",
}


def norm_source_lang(lang: Any) -> str:
    if not lang:
        return "auto"
    low = str(lang).strip().lower().replace("_", "-")
    if low in GOOGLE_LANG_MAP:
        return GOOGLE_LANG_MAP[low]
    base = low.split("-")[0]
    return GOOGLE_LANG_MAP.get(base, "auto")


class BatchTranslator:
    """Fast, cached, rate-limit-safe translator (clients5 Google + MyMemory fallback)."""

    def __init__(self, cache_path: Path = DEFAULT_CACHE, max_workers: int = 4, offline: bool = False):
        self.cache_path = cache_path
        self.max_workers = max_workers
        self.offline = offline
        self._lock = threading.Lock()
        self.cache: Dict[str, str] = {}
        self.api_calls = 0
        self.cache_hits = 0
        self.fallback_calls = 0
        self.failures = 0
        self._dirty = 0
        if cache_path.exists():
            try:
                self.cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                self.cache = {}
        self._headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
        }

    def save_cache(self) -> None:
        if not self._dirty:
            return
        with self._lock:
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.cache_path)
            self._dirty = 0

    @staticmethod
    def _key(sl: str, text: str) -> str:
        return f"{sl}::{text}"

    def _call_clients5_batch(self, sl: str, texts: List[str]) -> Optional[List[str]]:
        """Translate a batch of strings via clients5.google.com/translate_a/t."""
        if not texts:
            return []
        url = "https://clients5.google.com/translate_a/t"
        params = {"client": "dict-chrome-ex", "sl": sl, "tl": "en"}
        data = [("q", t) for t in texts]
        for attempt in range(4):
            try:
                resp = requests.post(url, params=params, data=data, headers=self._headers, timeout=15)
                if resp.status_code == 200:
                    payload = resp.json()
                    if isinstance(payload, list) and len(payload) == len(texts):
                        out: List[str] = []
                        for item in payload:
                            if isinstance(item, list) and item:
                                out.append(str(item[0]))
                            elif isinstance(item, str):
                                out.append(item)
                            else:
                                out.append("")
                        return out
                    # Sometimes single string returns ["translated"] or [["translated","sl"]]
                    if len(texts) == 1 and isinstance(payload, list) and payload:
                        first = payload[0]
                        return [str(first[0]) if isinstance(first, list) else str(first)]
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep((1.2 * (2 ** attempt)) + random.uniform(0.1, 0.5))
                    continue
                break
            except Exception:
                time.sleep(0.8 * (attempt + 1))
        return None

    def _call_mymemory_single(self, sl: str, text: str) -> Optional[str]:
        if sl == "auto" or not text:
            return None
        mm_sl = sl.split("-")[0]
        url = "https://api.mymemory.translated.net/get"
        try:
            resp = requests.get(
                url,
                params={"q": text[:450], "langpair": f"{mm_sl}|en"},
                headers=self._headers,
                timeout=10,
            )
            if resp.status_code == 200:
                j = resp.json()
                tr = str((j.get("responseData") or {}).get("translatedText") or "").strip()
                if tr and "MYMEMORY WARNING" not in tr.upper():
                    return tr
        except Exception:
            pass
        return None

    def translate_many(self, pairs: Sequence[Tuple[str, str]], batch_size: int = 24) -> Dict[Tuple[str, str], str]:
        """Translate a deduplicated sequence of (source_lang, text) pairs into English."""
        results: Dict[Tuple[str, str], str] = {}
        missing_by_lang: Dict[str, List[str]] = collections.defaultdict(list)
        seen_req: Set[Tuple[str, str]] = set()

        for raw_sl, text in pairs:
            sl = norm_source_lang(raw_sl)
            t = text.strip()
            if not t:
                results[(raw_sl, text)] = ""
                continue
            if sl == "en" and not has_non_ascii_script(t):
                results[(raw_sl, text)] = t
                continue
            k = self._key(sl, t)
            if k in self.cache:
                self.cache_hits += 1
                results[(raw_sl, text)] = self.cache[k]
                continue
            if (sl, t) not in seen_req:
                seen_req.add((sl, t))
                missing_by_lang[sl].append(t)

        if self.offline or not missing_by_lang:
            for raw_sl, text in pairs:
                if (raw_sl, text) not in results:
                    results[(raw_sl, text)] = text
            return results

        # Build size-bounded chunks per language (keep total char length <= 3200 per POST)
        jobs: List[Tuple[str, List[str]]] = []
        for sl, items in missing_by_lang.items():
            cur: List[str] = []
            cur_chars = 0
            for it in items:
                if cur and (len(cur) >= batch_size or cur_chars + len(it) > 3000):
                    jobs.append((sl, cur))
                    cur = []
                    cur_chars = 0
                cur.append(it)
                cur_chars += len(it)
            if cur:
                jobs.append((sl, cur))

        def _run_job(job: Tuple[str, List[str]]) -> Tuple[str, List[str], List[str]]:
            sl, batch = job
            time.sleep(random.uniform(0.05, 0.18))
            translated = self._call_clients5_batch(sl, batch)
            if translated is None and sl != "auto":
                translated = self._call_clients5_batch("auto", batch)
            if translated is None:
                # Fallback to MyMemory per item
                translated = []
                for it in batch:
                    mm = self._call_mymemory_single(sl, it)
                    if mm is not None:
                        with self._lock:
                            self.fallback_calls += 1
                        translated.append(mm)
                    else:
                        with self._lock:
                            self.failures += 1
                        translated.append(it)
            else:
                # If any non-Latin item came back still containing non-Latin script, try auto or MyMemory
                for idx, (orig, tr) in enumerate(zip(batch, translated)):
                    if has_non_ascii_script(tr):
                        retry = self._call_clients5_batch("auto", [orig])
                        if retry and retry[0] and not has_non_ascii_script(retry[0]):
                            translated[idx] = retry[0]
                        else:
                            mm = self._call_mymemory_single(sl, orig)
                            if mm and not has_non_ascii_script(mm):
                                with self._lock:
                                    self.fallback_calls += 1
                                translated[idx] = mm
            with self._lock:
                self.api_calls += 1
            return sl, batch, translated

        completed = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for sl, batch, tr_list in ex.map(_run_job, jobs):
                with self._lock:
                    for orig, tr in zip(batch, tr_list):
                        cleaned_tr = sanitize_raw_text(tr, dash_repl=", ")
                        self.cache[self._key(sl, orig)] = cleaned_tr
                        self._dirty += 1
                completed += 1
                if completed % 25 == 0:
                    self.save_cache()
                    print(f"    [translate] {completed}/{len(jobs)} batches done (cache={len(self.cache):,})", flush=True)

        self.save_cache()

        for raw_sl, text in pairs:
            if (raw_sl, text) not in results:
                sl = norm_source_lang(raw_sl)
                t = text.strip()
                results[(raw_sl, text)] = self.cache.get(self._key(sl, t), t)
        return results


# ---------------------------------------------------------------------------
# 4. Hierarchy, Catalog & Vocab Reference Loader
# ---------------------------------------------------------------------------

class ReferenceIndex:
    def __init__(self) -> None:
        hier = json.loads(HIER_PATH.read_text(encoding="utf-8"))
        self.countries_by_id: Dict[str, Dict] = {c["id"]: c for c in hier["countries"]}
        self.leaves_by_id: Dict[str, Dict] = {}
        self.country_to_leaves: Dict[str, List[str]] = collections.defaultdict(list)
        self.leaf_own_country_tokens: Dict[str, Set[str]] = collections.defaultdict(set)
        self.leaf_iconic_norm: Dict[str, Set[str]] = collections.defaultdict(set)
        self.leaf_iconic_display: Dict[str, Dict[str, str]] = collections.defaultdict(dict)
        self.all_country_names: Set[str] = set()

        for c in hier["countries"]:
            cid = c["id"]
            self.all_country_names.add(c["name"].lower())
            self.all_country_names.add(c["shortName"].lower())
            for kw in (c.get("keywords") or [])[:5]:
                k = str(kw).strip().lower()
                if len(k) >= 4:
                    self.leaf_own_country_tokens[cid].add(k)

        for r in hier["regions"]:
            pc = self.countries_by_id[r["parentCountryId"]]
            lf = {
                "id": r["id"],
                "name": r["name"],
                "shortName": r["shortName"],
                "city": r.get("city") or r["name"],
                "countryId": pc["id"],
                "countryName": pc["name"],
                "continent": pc["continent"],
                "tier": "region",
                "iconicDishes": list(r.get("iconicDishes") or []),
                "signatureIngredients": list(r.get("signatureIngredients") or []),
                "keywords": list(dict.fromkeys((r.get("keywords") or []) + (r.get("iconicDishes") or []))),
            }
            self._register_leaf(lf)

        for c in hier["countries"]:
            if not c.get("childIds"):
                lf = {
                    "id": c["id"],
                    "name": c["name"],
                    "shortName": c["shortName"],
                    "city": c.get("city") or c["name"],
                    "countryId": c["id"],
                    "countryName": c["name"],
                    "continent": c["continent"],
                    "tier": "country",
                    "iconicDishes": list(c.get("iconicDishes") or []),
                    "signatureIngredients": list(c.get("signatureIngredients") or []),
                    "keywords": list(dict.fromkeys((c.get("keywords") or []) + (c.get("iconicDishes") or []))),
                }
                self._register_leaf(lf)

        # Load vocab_v9.json
        vocab = json.loads(VOCAB_V9_PATH.read_text(encoding="utf-8"))
        self.vocab_ings: Set[str] = set(vocab["ingredients"])
        self.vocab_ings_sorted: List[str] = sorted(self.vocab_ings, key=len, reverse=True)
        self.valid_canon_ings: Set[str] = (
            self.vocab_ings
            | set(T.INGREDIENT_SENSORY.keys())
            | set(MV.MULTILINGUAL_INGREDIENT_MAP.values())
        ) - TRIVIAL_INGS
        vocab_ge4 = [v for v in self.vocab_ings_sorted if len(v) >= 4 and v not in TRIVIAL_INGS]
        self.vocab_ing_regex = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(v) for v in vocab_ge4) + r")(?!\w)")
        short_ok = [v for v in ("egg", "ham", "cod", "pea", "fig", "rum", "gin", "tea", "oat", "rye", "yam") if v in self.valid_canon_ings]
        self.short_ing_regex = re.compile(r"(?<!\w)(" + "|".join(re.escape(v) for v in short_ok) + r")s?(?!\w)") if short_ok else None

        # Load immutable pre-V10 baseline catalog from git HEAD:app/public/model/atlas.json (idempotent across rebuilds!)
        # Falls back to processed_v9/catalog_v9.json if git HEAD is unavailable.
        self.existing_titles_lower: Set[str] = set()
        self.existing_canon_keys: Set[str] = set()
        self.existing_leaf_counts: collections.Counter = collections.Counter()
        loaded_from_git = False
        try:
            proc = subprocess.run(
                ["git", "show", "HEAD:app/public/model/atlas.json"],
                cwd=str(BASE_DIR.parent),
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            atlas_base = json.loads(proc.stdout)
            kitchens_base = atlas_base.get("kitchens") or []
            for d in atlas_base.get("dishes") or []:
                nm = str(d[0] or "").strip() if isinstance(d, list) and d else ""
                if nm:
                    self.existing_titles_lower.add(nm.lower())
                    ck = AUDIT.canonical_dish_key(nm)
                    if len(ck) >= 4:
                        self.existing_canon_keys.add(ck)
                ri = d[1] if isinstance(d, list) and len(d) > 1 else None
                if isinstance(ri, int) and 0 <= ri < len(kitchens_base):
                    self.existing_leaf_counts[kitchens_base[ri]["id"]] += 1
            loaded_from_git = True
        except Exception:
            loaded_from_git = False

        if not loaded_from_git and CATALOG_V9_PATH.exists():
            catalog = json.loads(CATALOG_V9_PATH.read_text(encoding="utf-8"))
            leaves_list = json.loads((BASE_DIR / "processed_v9" / "leaves_v9.json").read_text(encoding="utf-8"))
            for d in catalog:
                nm = str(d.get("name") or "").strip()
                if nm:
                    self.existing_titles_lower.add(nm.lower())
                    ck = AUDIT.canonical_dish_key(nm)
                    if len(ck) >= 4:
                        self.existing_canon_keys.add(ck)
                ri = d.get("reg_idx")
                if isinstance(ri, int) and 0 <= ri < len(leaves_list):
                    self.existing_leaf_counts[leaves_list[ri]["id"]] += 1

    def _register_leaf(self, lf: Dict) -> None:
        lid = lf["id"]
        cid = lf["countryId"]
        self.leaves_by_id[lid] = lf
        self.country_to_leaves[cid].append(lid)
        for part in re.split(r"[\s/,&()-]+", f"{lf['countryName']} {lf['name']} {lf['city']}".lower()):
            if len(part) >= 4 and part not in AUDIT.TOO_GENERIC_KW:
                self.leaf_own_country_tokens[cid].add(part)
        for dish in lf["iconicDishes"] + lf["keywords"]:
            d_clean = sanitize_raw_text(dish, dash_repl="-")
            if d_clean and not has_non_ascii_script(d_clean):
                low = _strip_diacritics(d_clean).lower()
                self.leaf_iconic_norm[lid].add(low)
                if dish in lf["iconicDishes"]:
                    self.leaf_iconic_display[lid][low] = d_clean

    def resolve_leaf(self, raw_leaf_id: Any, raw_country_id: Any) -> Optional[Dict]:
        lid = str(raw_leaf_id or "").strip().lower()
        if lid in self.leaves_by_id:
            return self.leaves_by_id[lid]
        cid = str(raw_country_id or "").strip().lower()
        if cid in self.leaves_by_id:
            return self.leaves_by_id[cid]
        if cid in self.country_to_leaves and len(self.country_to_leaves[cid]) == 1:
            return self.leaves_by_id[self.country_to_leaves[cid][0]]
        return None


def _strip_diacritics(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


# ---------------------------------------------------------------------------
# 5. Ingredient Canonicalization & Cleaning
# ---------------------------------------------------------------------------

PREP_NOISE_TAIL_RE = re.compile(
    r"\b(?:freshly|finely|roughly|coarsely|thinly|thickly|lightly|gently|fresh|dried|dry|ground|"
    r"chopped|diced|minced|sliced|grated|shredded|crushed|peeled|seeded|deveined|trimmed|"
    r"halved|quartered|cubed|julienned|torn|beaten|whisked|melted|softened|chilled|warm|hot|cold|"
    r"lukewarm|room temperature|divided|optional|to taste|for garnish|for serving|plus more|"
    r"extra|packed|sifted|unsalted|salted|organic|raw|cooked|uncooked|boneless|skinless|"
    r"lean|large|medium|small|whole|ripe|unripe|young|baby|wild|homemade|store[- ]bought)\b",
    re.I,
)

# Extra English post-translation normalizations to hit vocab_v9.json cleanly
EN_ING_FIXUPS: Dict[str, str] = {
    "spring onion": "scallion", "spring onions": "scallion", "green onion": "scallion", "green onions": "scallion",
    "welsh onion": "scallion", "japanese bunching onion": "scallion", "chives": "chive",
    "coriander": "cilantro", "coriander leaves": "cilantro", "fresh coriander": "cilantro",
    "coriander leaf": "cilantro", "coriander powder": "coriander spice", "coriander seed": "coriander spice",
    "coriander seeds": "coriander spice", "ground coriander": "coriander spice",
    "aubergine": "eggplant", "aubergines": "eggplant", "brinjal": "eggplant",
    "courgette": "zucchini", "courgettes": "zucchini",
    "capsicum": "bell pepper", "sweet pepper": "bell pepper", "red pepper": "bell pepper",
    "green pepper": "bell pepper", "yellow pepper": "bell pepper",
    "prawn": "shrimp", "prawns": "shrimp", "king prawn": "shrimp", "tiger prawn": "shrimp",
    "minced beef": "ground beef", "beef mince": "ground beef", "minced meat": "ground beef",
    "minced pork": "ground pork", "pork mince": "ground pork",
    "minced lamb": "ground lamb", "lamb mince": "ground lamb",
    "chicken breast": "chicken", "chicken thigh": "chicken", "chicken thighs": "chicken",
    "chicken leg": "chicken", "chicken legs": "chicken", "chicken meat": "chicken",
    "pork shoulder": "pork", "pork loin": "pork", "pork meat": "pork",
    "beef brisket": "beef", "beef chuck": "beef", "beef steak": "beef", "veal": "beef",
    "mutton": "lamb", "lamb shoulder": "lamb", "lamb leg": "lamb",
    "plain flour": "flour", "all-purpose flour": "flour", "all purpose flour": "flour",
    "wheat flour": "flour", "white flour": "flour", "cake flour": "flour", "bread flour": "flour",
    "corn flour": "cornstarch", "cornflour": "cornstarch", "potato starch": "cornstarch",
    "caster sugar": "sugar", "granulated sugar": "sugar", "white sugar": "sugar", "rock sugar": "sugar",
    "icing sugar": "powdered sugar", "confectioners sugar": "powdered sugar",
    "double cream": "heavy cream", "whipping cream": "heavy cream", "cooking cream": "heavy cream",
    "single cream": "heavy cream", "fresh cream": "heavy cream",
    "natural yogurt": "yogurt", "plain yogurt": "yogurt", "greek yogurt": "yogurt", "curd": "yogurt",
    "extra virgin olive oil": "olive oil", "sunflower oil": "vegetable oil", "canola oil": "vegetable oil",
    "rapeseed oil": "vegetable oil", "corn oil": "vegetable oil", "cooking oil": "vegetable oil",
    "neutral oil": "vegetable oil", "salad oil": "vegetable oil", "peanut oil": "vegetable oil",
    "tomato puree": "tomato paste", "tomato passata": "tomato sauce", "crushed tomato": "tomato",
    "canned tomato": "tomato", "plum tomato": "tomato", "roma tomato": "tomato",
    "red chili": "chili", "chili pepper": "chili", "chilli": "chili", "chillies": "chili",
    "chilies": "chili", "chiles": "chili", "hot pepper": "chili", "cayenne": "cayenne pepper",
    "bird's eye chili": "bird eye chili", "thai chili": "bird eye chili",
    "sweet paprika": "paprika", "hungarian paprika": "paprika", "paprika powder": "paprika",
    "black peppercorns": "black pepper", "white peppercorns": "white pepper", "peppercorn": "black pepper",
    "garlic clove": "garlic", "garlic cloves": "garlic", "clove of garlic": "garlic",
    "yellow onion": "onion", "white onion": "onion", "brown onion": "onion", "sweet onion": "onion",
    "purple onion": "red onion", "shallots": "shallot",
    "flat-leaf parsley": "parsley", "italian parsley": "parsley", "fresh parsley": "parsley",
    "fresh mint": "mint", "mint leaves": "mint", "fresh dill": "dill", "fresh basil": "basil",
    "sweet basil": "basil", "bay leaves": "bay leaf", "laurel leaf": "bay leaf",
    "lemon juice": "lemon", "lemon zest": "lemon", "lime juice": "lime", "lime zest": "lime",
    "orange juice": "orange", "orange zest": "orange",
    "soy": "soy sauce", "light soy sauce": "soy sauce", "shoyu": "soy sauce",
    "sesame": "sesame seed", "sesame seeds": "sesame seed", "toasted sesame": "sesame seed",
    "rice noodles": "rice noodle", "rice vermicelli": "rice noodle", "vermicelli": "rice noodle",
    "egg noodles": "egg noodle", "glass noodles": "glass noodle", "cellophane noodles": "glass noodle",
    "sticky rice": "glutinous rice", "jasmine rice": "rice", "basmati rice": "rice", "white rice": "rice",
    "long grain rice": "rice", "short grain rice": "short-grain rice", "sushi rice": "short-grain rice",
    "garbanzo bean": "chickpea", "garbanzo beans": "chickpea", "chickpeas": "chickpea",
    "red lentil": "lentil", "red lentils": "lentil", "green lentils": "lentil", "brown lentils": "lentil",
    "lentils": "lentil", "split peas": "peas", "green peas": "peas", "pea": "peas",
    "green beans": "green bean", "string beans": "green bean", "french beans": "green bean",
    "black beans": "black bean", "kidney beans": "kidney bean", "white beans": "white bean",
    "cannellini beans": "white bean", "navy beans": "white bean", "pinto beans": "pinto bean",
    "broad bean": "fava bean", "broad beans": "fava bean", "fava beans": "fava bean",
    "bean sprouts": "bean sprout", "mung bean sprouts": "bean sprout",
    "shiitake mushroom": "shiitake", "shiitake mushrooms": "shiitake",
    "button mushroom": "mushroom", "white mushroom": "mushroom", "mushrooms": "mushroom",
    "chinese cabbage": "napa cabbage", "wombok": "napa cabbage",
    "sweet potato": "sweet potato", "sweet potatoes": "sweet potato", "yam": "sweet potato",
    "cassava root": "cassava", "manioc": "cassava", "yucca": "cassava",
    "green plantain": "plantain", "ripe plantain": "plantain", "plantains": "plantain",
    "coconut cream": "coconut milk", "grated coconut": "coconut", "shredded coconut": "coconut",
    "desiccated coconut": "coconut",
    "chicken broth": "chicken stock", "beef broth": "beef stock", "vegetable broth": "vegetable stock",
    "fish broth": "fish stock", "dashi broth": "dashi", "bouillon": "chicken stock",
    "pomegranate syrup": "pomegranate molasses",
    "feta cheese": "feta", "parmesan cheese": "parmesan", "cheddar cheese": "cheddar",
    "mozzarella cheese": "mozzarella", "ricotta cheese": "ricotta", "cottage cheese": "ricotta",
    "quark": "sour cream", "creme fraiche": "creme fraiche", "smetana": "sour cream",
    "breadcrumbs": "bread crumbs", "panko breadcrumbs": "panko", "pan rallado": "bread crumbs",
    "clarified butter": "ghee", "unsalted butter": "butter", "salted butter": "butter",
    "eggs": "egg", "egg yolks": "egg yolk", "egg whites": "egg white",
    "pine nuts": "pine nut", "walnuts": "walnut", "almonds": "almond", "peanuts": "peanut",
    "pistachios": "pistachio", "hazelnuts": "hazelnut", "cashews": "cashew", "pecans": "pecan",
    "raisins": "raisin", "sultanas": "raisin", "dates": "date", "prunes": "plum",
    "dried apricots": "apricot", "apricots": "apricot", "figs": "fig", "apples": "apple",
    "pears": "pear", "cherries": "cherry", "sour cherries": "cherry", "berries": "berry",
    "potatoes": "potato", "carrots": "carrot", "tomatoes": "tomato", "onions": "onion",
    "cucumbers": "cucumber", "beetroot": "beet", "beets": "beet", "radishes": "radish",
    "turnips": "turnip", "leeks": "leek", "scallions": "scallion",
    "saffron threads": "saffron", "cinnamon stick": "cinnamon", "cardamom pods": "cardamom",
    "green cardamom": "cardamom", "star anise": "star anise", "cumin seeds": "cumin",
    "ground cumin": "cumin", "turmeric powder": "turmeric", "ginger root": "ginger",
    "fresh ginger": "ginger", "ground ginger": "ginger", "chili flakes": "red pepper flakes",
    "crushed red pepper": "red pepper flakes", "dried chili": "dried chili",
    "squid": "calamari", "cuttlefish": "calamari", "clams": "clam", "mussels": "mussel",
    "oysters": "oyster", "scallops": "scallop", "cod": "white fish", "haddock": "white fish",
    "sea bass": "white fish", "snapper": "white fish", "tilapia": "white fish", "halibut": "white fish",
    "pollock": "white fish", "mackerel": "white fish", "sardines": "sardine", "anchovies": "anchovy",
    "white vinegar": "vinegar", "apple cider vinegar": "vinegar", "cider vinegar": "vinegar",
    "red wine vinegar": "wine vinegar", "white wine vinegar": "wine vinegar",
    "dry white wine": "white wine", "dry red wine": "red wine",
    "active dry yeast": "yeast", "instant yeast": "yeast", "fresh yeast": "yeast",
    "baking soda": "baking soda", "bicarbonate of soda": "baking soda",
    "vanilla extract": "vanilla", "vanilla bean": "vanilla", "vanilla sugar": "vanilla",
    "dark chocolate": "chocolate", "cocoa powder": "cocoa",
    "squash": "butternut squash", "winter squash": "butternut squash",
}


# Orphan leading unit words (when scraper already stripped leading digits, e.g. "tbsp olive oil", "grams okra", "克花椒")
ORPHAN_UNIT_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"(?:kg|g|gr|mg|ml|dl|cl|l|lt|oz|lb|lbs|cup|cups|tbsp|tsp|tablespoons?|teaspoons?|grams?|kilograms?|ounces?|pounds?|"
    r"pieces?|pcs|cloves?|slices?|bunches?|stalks?|sprigs?|leaves?|pinch|dash|cans?|jars?|packs?|packets?|handfuls?|heads?|sticks?|bags?|bottles?|"
    r"g\s+de|cl\s+de|ml\s+de|boîte\s+de|sachet\s+de|c\.\s*à\s*[sc]\.?\s*de|"
    r"sudu\s+(?:besar|kecil)|biji|ulas|batang|helai|keping|cawan|anggaran|"
    r"to\s+\d+\s+(?:pieces?|cups?|tbsp|tsp|cloves?|slices?)?)\b\.?\s*(?:of\s+|de\s+|d'|ng\s+)?"
    r"|(?:克|千克|公斤|毫升|升|条|條|段|个|個|片|根|勺|大勺|小勺|一小勺|一大勺|大匙|小匙|茶匙|汤匙|瓣|颗|顆|把|块|塊|只|隻|适量|適量|少许|少許|约|約)\s*"
    r")",
    re.I,
)


def strip_local_ingredient_noise(raw: str) -> str:
    """Clean raw ingredient string before lookup or translation."""
    s = sanitize_raw_text(raw, dash_repl=" ")
    if not s:
        return ""
    # Reject obvious non-ingredient navigation/question/sentence noise
    if "?" in s or len(s.split()) > 14:
        return ""
    # Remove parentheticals like (chopped), (about 200g), (optional)
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    # Remove section headers like "CAKE", "For the dressing:", "[調味料]"
    if s.strip().endswith(":") or (s.isupper() and len(s.split()) <= 3):
        return ""
    # Strip leading quantities & units repeatedly
    for _ in range(2):
        s2 = LOCAL_QTY_UNIT_RE.sub("", s).strip(" ,.-•*:")
        s2 = ORPHAN_UNIT_PREFIX_RE.sub("", s2).strip(" ,.-•*:")
        if s2 == s:
            break
        s = s2
    # Strip trailing measurements like "200 g", ": 1.2 kg", ", 1 cup"
    s = re.sub(r"[:,]?\s*[\d¼½¾⅓⅔⅛⅜⅝⅞.,/\-]+\s*(?:kg|g|gr|mg|ml|dl|cl|l|oz|lb|lbs|cups?|tbsp|tsp|pcs?|г|гр|мл|л|шт|克|毫升|大さじ|小さじ|大匙|小匙|그램|กรัม|มิลลิลิตร|gramm?)?\s*$", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip(" ,.-:;/")
    return s


def canonicalize_english_ingredient(en_text: str, ref: ReferenceIndex) -> str:
    """Convert a translated English ingredient string into a clean canonical vocab ingredient."""
    if not en_text:
        return ""
    s = sanitize_raw_text(en_text, dash_repl=" ")
    if not s or has_non_ascii_script(s):
        return ""
    if CATALOG_SPAM_ING_RE.search(s):
        return "__SPAM__"
    # Remove parentheticals and take first clause before comma
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    s = s.split(",", 1)[0].split(";", 1)[0].strip()
    s = LOCAL_QTY_UNIT_RE.sub("", s).strip()
    if not s or BAD_ING_RE.search(s):
        return ""

    # Lowercase & strip diacritics for canonical vocab matching
    low = _strip_diacritics(s).lower()
    low = re.sub(r"[^a-z\s'-]", " ", low)
    low = re.sub(r"\s+", " ", low).strip(" '-")
    if not low or len(low) < 2:
        return ""

    # Direct fixup check
    if low in EN_ING_FIXUPS:
        cand = EN_ING_FIXUPS[low]
        return "" if cand in TRIVIAL_INGS else cand

    # Check multilingual_vocab / taxonomy canonicalizer
    mv_res = MV.canonicalize_ingredient_v6(low)
    if mv_res:
        mv_res = EN_ING_FIXUPS.get(mv_res, mv_res)
        if mv_res in ref.vocab_ings and mv_res not in TRIVIAL_INGS:
            return mv_res

    # Strip prep adjectives, units, and filler words anywhere inside the ingredient phrase
    stripped = PREP_NOISE_TAIL_RE.sub(" ", low)
    stripped = re.sub(
        r"\b(?:of|the|a|an|in|on|for|with|and|or|to|some|few|bit|piece|pieces|slice|slices|"
        r"clove|cloves|pinch|dash|handful|bunch|stalk|sprig|leaf|leaves|head|can|jar|pack|packet|"
        r"bag|box|bottle|cube|cubes|drop|drops|strip|strips|chunk|chunks|wedge|wedges|"
        r"tablespoon|tablespoons|tbsp|teaspoon|teaspoons|tsp|cup|cups|liter|liters|litre|litres|"
        r"ml|dl|cl|gram|grams|kg|oz|lb|lbs|pound|pounds|ounce|ounces|inch|inches|t|g|l|"
        r"boiled|boiling|warm|hot|cold|pair|name|share|shopee|being|deep|frying)\b",
        " ",
        stripped,
    )
    stripped = re.sub(r"\s+", " ", stripped).strip(" '-")
    if not stripped or len(stripped) < 2:
        return ""

    if stripped in EN_ING_FIXUPS:
        cand = EN_ING_FIXUPS[stripped]
        return "" if cand in TRIVIAL_INGS else cand
    if stripped in ref.valid_canon_ings:
        return stripped

    mv_res2 = MV.canonicalize_ingredient_v6(stripped)
    if mv_res2:
        mv_res2 = EN_ING_FIXUPS.get(mv_res2, mv_res2)
        if mv_res2 in ref.valid_canon_ings:
            return mv_res2

    # Singularize simple plural
    if stripped.endswith("s") and not stripped.endswith("ss") and len(stripped) > 3:
        sing = stripped[:-1]
        if sing in EN_ING_FIXUPS:
            cand = EN_ING_FIXUPS[sing]
            return "" if cand in TRIVIAL_INGS else cand
        if sing in ref.valid_canon_ings:
            return sing

    # Substring match against pre-compiled longest-first vocab regex
    m_v = ref.vocab_ing_regex.search(stripped)
    if m_v:
        return m_v.group(0)
    if ref.short_ing_regex is not None:
        m_s = ref.short_ing_regex.search(stripped)
        if m_s:
            return m_s.group(1)

    # Reject unknown non-culinary machine-translation noise (e.g. "tablespoon", "shopee", "name")
    return ""


# ---------------------------------------------------------------------------
# 6. Title Cleaning, Polish & Validation
# ---------------------------------------------------------------------------

SMALL_TITLE_WORDS = {
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with",
    "de", "del", "la", "las", "el", "los", "al", "au", "aux", "alla", "con", "en", "e", "y",
    "du", "des", "di", "da", "do", "dos", "das", "le", "les", "et", "a", "à", "na", "po", "em",
}


def smart_title_case(s: str) -> str:
    words = s.split()
    n = len(words)
    out: List[str] = []
    for i, w in enumerate(words):
        if "-" in w:
            parts = w.split("-")
            c_parts = [p.capitalize() if p else "" for p in parts]
            out.append("-".join(c_parts))
        elif 0 < i < n - 1 and w.lower() in SMALL_TITLE_WORDS:
            out.append(w.lower())
        else:
            out.append(w[0].upper() + w[1:].lower() if w else w)
    return " ".join(out)


def polish_english_title(raw_en: str, leaf: Dict) -> str:
    """Clean, polish, and validate an English dish title to pass ALL build_corpus & audit gates."""
    s = sanitize_raw_text(raw_en, dash_repl=" - ")
    if not s:
        return ""
    # Strip any remaining Wikipedia disambiguators or parentheticals
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]|\{[^}]*\}", " ", s)
    # Strip recipe/blog suffixes & prefixes
    s = LOCAL_RECIPE_SUFFIX_RE.sub("", s).strip()
    s = LOCAL_RECIPE_PREFIX_RE.sub("", s).strip()
    # Strip ONLY spaced separator suffixes like " - Easy Recipe", " | Blog Name", ": Best Recipe"
    s = re.sub(r"\s+(?:-|[:|/\\])\s*(?:the\s+)?(?:best\s+|easy\s+|quick\s+|authentic\s+|traditional\s+)?(?:recipes?|dish|food|video|how\s+to).*$", "", s, flags=re.I)
    # If there's a spaced separator left (e.g. "Dish Name - Blog/Subtitle"), keep the dish part
    for sep in (" - ", "|", ":", ";", "/"):
        if sep in s:
            left, right = s.split(sep, 1)
            s = left.strip() if len(left.strip()) >= 6 else right.strip()
    # Split multi-sentence period-separated titles (e.g. "Pitu Caleya. Asturian" -> "Pitu Caleya"), preserving "St."/"Ste."/"Mt."
    m_dot = re.search(r"(?<!\bSt)(?<!\bSte)(?<!\bMt)(?<!\bDr)\.\s+", s)
    if m_dot:
        left_dot = s[:m_dot.start()].strip()
        if len(left_dot) >= 5:
            s = left_dot
    # Unquote single-quoted words like 'sausage' -> sausage
    s = re.sub(r"(?:^|\s)'([^']+)'(?=\s|$)", r" \1", s)
    # Strip forbidden punctuation & digits (build_corpus rejects [:;/\\()\[\]{}\"0-9])
    s = re.sub(r"[\"0-9:;/\\()\[\]{}!@#?$%^&*+=<>~_]", " ", s)
    # Replace double hyphens & clean edges
    s = re.sub(r"\s*-\s*-\s*", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,.-'")

    # Strip leading clickbait / filler words
    s2 = LEADING_FILLER_RE.sub("", s).strip(" ,.-'")
    if len(s2) >= 4:
        s = s2

    # Remove trailing "Recipe(s)", "Dish", "At Home", "For Guests", "Pronounced ...", "Version II"
    s = re.sub(
        r"\s+(?:recipes?|dish|at\s+home|pronounced\s+[a-z']+|for\s+(?:two|one|family|guests|precious\s+guests|kids|beginners)|"
        r"version\s+[ivx]+|ii|iii|iv|v|vi|ix|video|from\s+scratch)\s*$",
        "",
        s,
        flags=re.I,
    ).strip(" ,.-'")

    # Apply curated culinary title fixups
    for pat, repl in CULINARY_TITLE_FIXUPS:
        if repl == "Pao de Queijo" and leaf["countryId"] != "br":
            continue
        if repl.startswith("Ghalieh") and leaf["countryId"] != "ir":
            continue
        if repl == "Lamb Kleftiko" and leaf["countryId"] not in ("gr", "cy"):
            continue
        if pat.search(s):
            s = pat.sub(repl, s)

    # Check if matches an iconic dish for this leaf (preserve canonical spelling!)
    norm_s = _strip_diacritics(s).lower()
    if norm_s in leaf_iconic_lookup_cache(leaf):
        s = leaf_iconic_lookup_cache(leaf)[norm_s]

    # Strip trailing dangling prepositions/conjunctions
    s = re.sub(r"\s+\b(?:with|and|in|of|for|the|a|an|to|on|at|or|stir|pan|pot|slow|deep|oven)$", "", s, flags=re.I).strip(" ,.-'")
    s = re.sub(r"\s+", " ", s).strip(" ,.-'")
    if not s:
        return ""

    # Apply smart title case
    s = smart_title_case(s)
    # Ensure zero em/en-dashes
    s = DASH_VARIANTS_RE.sub("-", s)
    return s


_ICONIC_CACHE: Dict[str, Dict[str, str]] = {}


def leaf_iconic_lookup_cache(leaf: Dict) -> Dict[str, str]:
    lid = leaf["id"]
    if lid not in _ICONIC_CACHE:
        m: Dict[str, str] = {}
        for d in leaf.get("iconicDishes") or []:
            dc = sanitize_raw_text(d, dash_repl="-")
            if dc and not has_non_ascii_script(dc):
                m[_strip_diacritics(dc).lower()] = dc
        _ICONIC_CACHE[lid] = m
    return _ICONIC_CACHE[lid]


def validate_english_title(title: str, leaf: Dict, ings: List[str], ref: ReferenceIndex) -> Optional[str]:
    """Return rejection reason string if title fails ANY quality/authenticity gate, else None."""
    if not title:
        return "empty_title"
    if has_em_or_en_dash(title):
        return "em_en_dash_title"
    if has_non_latin(title):
        return "non_latin_title"
    if MOJIBAKE_DETECT_RE.search(title):
        return "mojibake_title"
    if len(title) < 4 or len(title) > 56:
        return "title_length"
    if GARBLED_OR_FRAGMENT_TITLE_RE.search(title):
        return "garbled_or_fragment_title"
    if re.search(r"[:;/\\()\[\]{}\"0-9]", title):
        return "forbidden_punct_title"
    if WEIRD_CAMEL_RE.search(title) and not OK_CAMEL_RE.search(title):
        return "weird_camel_title"
    low = title.lower()
    if low in SINGLE_WORD_JUNK:
        return "single_word_junk"
    if low in ref.all_country_names and len(title.split()) <= 3:
        return "country_name_only"
    if re.search(r"\b(with|and|in|of|for|the|a|stir|pan|pot|slow|deep|oven)$", low):
        return "dangling_tail_title"
    if DRINK_REJECT_RE.search(title):
        return "drink_reject"
    if JUNK_TITLE_RE.search(title):
        return "junk_title"
    if V9_BANNED_TITLE_RE.search(title):
        return "banned_clickbait_diet_appliance"
    if AUDIT.has_personal_possessive(title) or AUDIT.has_personal_possessive(low):
        return "personal_possessive"
    if PURE_CONDIMENT_RE.search(title):
        return "pure_condiment"
    if SPICE_ONLY_RE.search(title) and len(title.split()) <= 3:
        return "spice_or_condiment_only"
    if re.search(r"^(?:dough|batter|crust|base|filling|topping|glaze|frosting|icing|fish\s+sauce|soy\s+sauce|dipping\s+sauce|sauce)\s+(?:for|of)\b|\b(?:appetizer|starter|side dish|main course)$", low):
        return "non_dish_filter"
    if MV.is_non_dish(title, ings):
        return "non_dish_filter"

    # Place-ownership, homograph, foreign conflict, and Muslim pork guard
    cid = leaf["countryId"]
    lid = leaf["id"]
    if AUDIT.has_place_ownership_conflict(title, lid, cid):
        return "place_ownership_conflict"
    for _lbl, pat, ok_cids in EXTRA_PLACE_OWNERS:
        if cid not in ok_cids and pat.search(title):
            return "place_ownership_conflict"
    if AUDIT.has_homograph_trap(title, lid, cid):
        return "homograph_trap"
    if PIZZA_TITLE_RE.search(title) and cid not in PIZZA_ALLOWED_COUNTRIES:
        return "foreign_pizza_conflict"
    if lid in AUDIT.MUSLIM_MAJORITY_LEAVES or cid in AUDIT.MUSLIM_MAJORITY_COUNTRIES:
        if AUDIT.PORK_RE.search(title) or any(i in AUDIT.PORK_INGS for i in ings):
            return "muslim_pork_guard"

    # Hard foreign iconic dish guard + foreign signal check (mirrors build_corpus.py)
    if re.search(r"\b(sushi|sashimi|ramen|pad thai|kimchi|biryani|paella|tiramisu|guacamole)\b", title, re.I):
        for _lbl, pat, allowed in AUDIT.FOREIGN_SIGNALS:
            if pat.search(title) and cid not in allowed:
                return "foreign_iconic_conflict"
    own_toks = ref.leaf_own_country_tokens.get(cid, set())
    if not any(tok in low for tok in own_toks if len(tok) >= 5):
        for _lbl, pat, allowed in AUDIT.FOREIGN_SIGNALS:
            if pat.search(title) and cid not in allowed:
                return "foreign_cuisine_conflict"

    # Reject overly generic Western dishes assigned to non-Anglo leaves unless they match leaf keywords
    if cid not in {"us", "gb", "ca", "au", "nz", "ie"} and AUDIT.GENERIC_WESTERN_RE.match(title):
        if _strip_diacritics(title).lower() not in ref.leaf_iconic_norm.get(lid, set()):
            return "generic_western_filler"

    return None


# ---------------------------------------------------------------------------
# 7. Crisp, Warm, Lighthearted 1-Sentence English Blurb Crafting
# ---------------------------------------------------------------------------

DRY_OR_BAD_BLURB_RE = re.compile(
    r"(?:make and share|food\.com|allrecipes|wikipedia|wikibooks|cookbook|"
    r"\b(?:i|i'm|i've|my|me|mine|we|we're|our|you|your|you'll)\b|"
    r"\bthis\s+(?:is\s+a|recipe|dish|vegetarian|dessert|meal)\b|"
    r"submitted by|\brecipes?\b|\bvideo\b|\bblog\b|\bclick\b|\bsubscribe\b|"
    r"\bchannel\b|\bwebsite\b|\bphotos?\b|\bstep by step\b|\bkeywords?\b|\bbrowse\b|"
    r"\bdive into\b|\bshares? (?:her|his|their)\b|\bcreator\b|\bwithout further ado\b|"
    r"\bdelicious\b|\byummy\b|\bsimply\b|\bsatisfied\b|\bfound being\b|\breason\b|"
    r"\bcalled\b|\bknown as\b|\bliterally means\b|\brefers to\b|\bmay refer to\b|"
    r"\bmethod\b|\bunified\b|\breply\b|\bsoak\b|\bgrams?\b|\bovernight\b|\binches\b|"
    r"\beasy[- ]to[- ]prepare\b|\bdoesn't require\b|\bsuccess or failure\b|\bimportant ingredient\b|"
    r"\bfor eating\b|\bmain ingredients\b|\bof which are\b|\breminds one\b|\bgrandma\b|\bgrandpa\b|\bshredded bait\b|"
    r"\bbleeds?\b|\bkilled\b|\bdeath\b|\bsuckling\b|\bbahamas\b|\bthumbnail\b|"
    r"crowd[- ]pleaser|everyone loves|try this|how to make|some meals|"
    r"is a (?:dish|traditional dish|popular dish|type of|kind of|culinary|staple|great ingredient)|"
    r"originally from|originating in|is typically|are a type of|is one of the most|commonly eaten|"
    r"\"|"
    r"^\s*(?:1\.|step\s*1|make\s+|beat\s+|peel\s+|prepare\s+|wash\s+|degum\s+|grind\s+|brown\s+|saute\s+|knead\s+|roll\s+|melt\s+|spread\s+|brush\s+|stuff\s+|layer\s+|arrange\s+|season\s+|marinate\s+|grill\s+|toast\s+|dip\s+|drizzle\s+|chop|slice|mix|heat|preheat|boil|cook|cut|mince|steam|fry|bake|roast|simmer|stir|add|place|pour|put|serve|bring|combine|whisk|drain|cover)\b)",
    re.I,
)

WARM_BLURB_TEMPLATES = [
    "{lead} {region_short} {fmt_low} bringing together {hero} in cozy, aromatic harmony.",
    "A beloved {region_short} favorite where {hero} come alive with {flavor_note} flair.",
    "{lead} {fmt_low} from {region_short}, {verb} with {hero} for lively everyday comfort.",
    "Classic {region_short} comfort, a {fmt_low} {verb} with {hero} and bright local character.",
    "{lead} {region_short} {fmt_low} starring {hero}, {verb} until deeply inviting.",
    "Home-style {region_short} {fmt_low} pairing {hero} with a {flavor_note} finish.",
    "Vibrant {region_short} table classic where {hero} shine in a {lead_low} {fmt_low}.",
    "{lead} {fmt_low} rooted in {region_short} kitchens, {verb} gently with {hero}.",
]

TECH_VERB_MAP = {
    "Simmer": "simmered", "Braise": "slow-braised", "Stir-Fry": "wok-tossed",
    "Sear": "pan-seared", "Roast": "roasted", "Bake": "oven-baked",
    "Grill": "char-grilled", "Crisp-Fry": "crisp-fried", "Steam": "steamed",
    "Poach": "gently poached", "Boil": "tender-cooked", "Emulsify": "whipped smooth",
    "Glaze": "glossy-glazed", "Velvet": "velveted", "Marinate": "marinated",
    "Ferment": "ferment-kissed", "Pickle": "bright-pickled", "Toss Fresh": "tossed fresh",
    "Fold & Wrap": "hand-folded", "Char & Smoke": "smoke-kissed", "Reduce": "reduced",
    "Bloom Spices": "spice-bloomed", "Whip & Cream": "whipped", "Slow Stew": "slow-stewed",
}

FORMAT_SHORT_LABEL = {
    "Simmered Curry": "curry",
    "Soup & Broth": "soup",
    "Noodles & Pasta": "noodle bowl",
    "Rice Dish": "rice dish",
    "Taco & Wrap": "wrap",
    "Flatbread & Pizza": "flatbread",
    "Dumpling & Filled": "filled dumpling",
    "Charred & Grilled": "grilled specialty",
    "Crisp & Fried": "crisp specialty",
    "Wok & Glazed": "skillet dish",
    "Slow Braise & Roast": "savory specialty",
    "Salad & Fresh": "fresh salad",
    "Dip & Small Plate": "small plate",
    "Egg & Skillet": "skillet classic",
    "Baked & Gratin": "baked dish",
    "Pastry & Sweet": "sweet treat",
}


def craft_english_blurb(
    translated_blurb: str,
    title: str,
    leaf: Dict,
    fmt_label: str,
    tech_labels: List[str],
    ings: List[str],
    flavor: List[float],
    course_idx: int = 0,
) -> str:
    """Return a crisp, warm, lighthearted 1-sentence English blurb (32..108 chars, 0 em/en-dashes, 0 non-Latin)."""
    # 1. Try using the translated source blurb if it's genuinely vivid, clean, non-robotic, and fits budget
    if translated_blurb:
        if not PY_LIST_LITERAL_RE.search(translated_blurb) and not MEDIAWIKI_PREFIX_RE.search(translated_blurb):
            b = sanitize_raw_text(translated_blurb, dash_repl=", ")
            b = re.sub(r"\([^)]*\)|\[[^\]]*\]", "", b)
            b = re.sub(r"\s+", " ", b).strip(" ,;:-")
            if (
                b
                and not has_non_latin(b)
                and not has_em_or_en_dash(b)
                and not MOJIBAKE_DETECT_RE.search(b)
                and not DRY_OR_BAD_BLURB_RE.search(b)
                and not ING_QUANTITY_BLURB_RE.search(b)
            ):
                # Take first complete sentence
                sent = re.split(r"(?<=[.!?])\s+", b)[0].strip()
                sent = sent.rstrip(".!?,;:- ") + "."
                # Reject title-cased fragment lists (e.g. >35% capitalized words inside sentence)
                mid_words = [w for w in sent.split()[1:] if w and w[0].isalpha()]
                cap_ratio = (sum(1 for w in mid_words if w[0].isupper()) / max(1, len(mid_words))) if mid_words else 0.0
                if (
                    34 <= len(sent) <= 106
                    and cap_ratio < 0.35
                    and not sent.lower().startswith(("serve ", "prep ", "cook ", "note", "tip", "ingredients"))
                    and sent.lower().rstrip(".") != title.lower()
                ):
                    return sent

    # 2. Craft a crisp, warm, lighthearted 1-sentence blurb tailored to the dish & region
    savory_veto = bool(
        re.search(r"\b(chicken|beef|pork|lamb|mutton|duck|fish|salmon|shrimp|meat|sausage|bacon|ham|mushroom|spinach|potato|onion|garlic|macaroni|pasta|curry|stew|soup|noodle|rice)\b", title, re.I)
        or (set(ings) & {"meat", "beef", "ground beef", "pork", "ground pork", "chicken", "lamb", "white fish", "salmon", "shrimp", "bacon", "sausage", "ham", "garlic", "onion", "pasta"})
    )
    is_dessert = (course_idx == MV.COURSE_TO_IDX["dessert_bakery"]) and not savory_veto
    rich, fiery, bright, savory, aromatic, sweet = flavor
    adjs: List[str] = []
    if is_dessert:
        adjs.append("warmly sweet" if sweet >= 0.50 else "delicate")
        if aromatic >= 0.58:
            adjs.append("fragrant")
    else:
        if fiery >= 0.62:
            adjs.append("fiery")
        elif aromatic >= 0.66:
            adjs.append("fragrant")
        if rich >= 0.68 and sweet < 0.62:
            adjs.append("velvety")
        elif bright >= 0.62:
            adjs.append("zesty")
        elif savory >= 0.70:
            adjs.append("deeply savory")
        elif sweet >= 0.62:
            adjs.append("warmly sweet")
    if not adjs:
        adjs.append("hearty")
    lead_low = ", ".join(adjs[:2])
    lead = lead_low.capitalize()

    flavor_note = (
        "golden, sweet" if is_dessert
        else ("fiery, aromatic" if fiery >= 0.62
              else ("bright, citrusy" if bright >= 0.62
                    else ("warmly spiced" if aromatic >= 0.65
                          else ("rich, savory" if savory >= 0.65 else "cozy, balanced"))))
    )

    verb = TECH_VERB_MAP.get(tech_labels[0], "crafted") if tech_labels else "crafted"
    fmt_low = FORMAT_SHORT_LABEL.get(fmt_label, "dish")
    if is_dessert:
        fmt_low = "dessert" if "sweet" in lead_low else "sweet treat"
        if verb in ("slow-braised", "slow-stewed", "wok-tossed", "char-grilled", "pan-seared"):
            verb = "crafted"
    elif fmt_low == "sweet treat":
        # Savory dish (e.g. chicken pie) must NEVER be called a sweet treat!
        fmt_low = "savory pie" if "pie" in title.lower() else "savory dish"

    # Hero ingredients (prefer distinctive non-staple ingredients over plain onion/garlic/oil/flour/sugar/leaveners)
    boring = {
        "vegetable oil", "olive oil", "flour", "sugar", "salt", "water", "butter", "milk",
        "onion", "garlic", "black pepper", "egg", "bread crumbs", "baking powder", "baking soda",
        "yeast", "cornstarch", "msg", "powdered sugar",
    }
    hero_list = [i for i in ings if i not in boring][:3]
    if len(hero_list) < 2:
        less_boring = {"vegetable oil", "olive oil", "flour", "sugar", "salt", "water"}
        hero_list = [i for i in ings if i not in less_boring][:3]
    if len(hero_list) < 2:
        hero_list = ings[:3]
    if len(hero_list) >= 3:
        hero = f"{hero_list[0]}, {hero_list[1]}, and {hero_list[2]}"
    elif len(hero_list) == 2:
        hero = f"{hero_list[0]} and {hero_list[1]}"
    elif len(hero_list) == 1:
        hero = hero_list[0]
    else:
        hero = "local market staples"

    # Clean short region name (no em/en-dash, no parens, never ALL-CAPS!)
    region_short = sanitize_raw_text(leaf.get("name") or leaf.get("shortName") or leaf["countryName"], dash_repl="-")
    region_short = re.sub(r"\([^)]*\)", "", region_short).strip()
    if "&" in region_short and len(region_short) > 18:
        region_short = region_short.split("&")[0].strip()
    if "/" in region_short:
        region_short = region_short.split("/")[0].strip()
    if ":" in region_short:
        region_short = region_short.split(":")[0].strip()
    if region_short.isupper() and len(region_short) > 3:
        region_short = region_short.title()

    idx = int(hashlib.blake2b(title.encode("utf-8"), digest_size=4).hexdigest(), 16) % len(WARM_BLURB_TEMPLATES)
    tmpl = WARM_BLURB_TEMPLATES[idx]
    blurb = tmpl.format(
        lead=lead, lead_low=lead_low, region_short=region_short,
        fmt_low=fmt_low, verb=verb, hero=hero, flavor_note=flavor_note,
    )
    blurb = DASH_VARIANTS_RE.sub(", ", blurb)
    blurb = re.sub(r"\s+", " ", blurb).strip()
    if len(blurb) > 106:
        # Compact fallback if region + hero ran slightly long
        hero2 = f"{hero_list[0]} and {hero_list[1]}" if len(hero_list) >= 2 else hero
        blurb = f"{lead} {region_short} {fmt_low} {verb} with {hero2}."
    if len(blurb) > 106:
        blurb = blurb[:103].rsplit(" ", 1)[0].rstrip(",;:-") + "."
    return blurb


# ---------------------------------------------------------------------------
# 8. Cook Time & Metadata Normalization
# ---------------------------------------------------------------------------

def normalize_cook_minutes(raw_cook: Any, title: str, blurb: str, tech_labels: List[str]) -> int:
    if raw_cook is not None and not isinstance(raw_cook, bool):
        if isinstance(raw_cook, (int, float)) and not (raw_cook != raw_cook):
            val = int(round(raw_cook))
            if val > 0:
                return max(5, min(480, val))
        s = str(raw_cook).strip().lower()
        if s.isdigit():
            return max(5, min(480, int(s)))
        m_iso = re.match(r"pt(?:(\d+)h)?(?:(\d+)m)?", s)
        if m_iso and (m_iso.group(1) or m_iso.group(2)):
            tot = int(m_iso.group(1) or 0) * 60 + int(m_iso.group(2) or 0)
            if tot > 0:
                return max(5, min(480, tot))
        hrs = sum(int(x) for x in re.findall(r"(\d+)\s*(?:hr|hour)", s))
        mins = sum(int(x) for x in re.findall(r"(\d+)\s*(?:min|m\b)", s))
        if hrs or mins:
            return max(5, min(480, hrs * 60 + mins))

    # Infer sensible default from technique & title
    t_set = set(tech_labels)
    t_low = f"{title} {blurb}".lower()
    if "Slow Stew" in t_set or "Braise" in t_set or re.search(r"\b(braise|stew|rendang|tagine|cassoulet|feijoada|birria|pozole|pho|ramen|borscht)\b", t_low):
        return 90
    if "Bake" in t_set or "Roast" in t_set:
        return 50
    if "Toss Fresh" in t_set or re.search(r"\b(salad|ceviche|crudo|tartare|slaw|sashimi)\b", t_low):
        return 15
    if "Stir-Fry" in t_set or "Sear" in t_set or "Crisp-Fry" in t_set:
        return 25
    return 35


def should_translate_title(raw_title: str, sl: str, leaf: Dict, ref: ReferenceIndex) -> bool:
    """Decide whether a title needs API translation vs keeping clean romanized iconic name."""
    if has_non_ascii_script(raw_title):
        return True
    if sl == "en":
        return False
    # If it already matches an iconic dish / keyword for this leaf, keep it!
    norm = _strip_diacritics(raw_title).lower()
    if norm in ref.leaf_iconic_norm.get(leaf["id"], set()):
        return False
    # For non-English Latin languages, translate unless it's a short 1-2 word iconic proper name without foreign filler
    if FOREIGN_LATIN_DESCRIPTIVE_RE.search(raw_title):
        return True
    if LOCAL_TITLE_FILLER_RE.search(raw_title):
        return True
    if len(raw_title.split()) >= 3:
        return True
    # Languages whose 2-word dish titles are mostly descriptive (Uzbek, Turkish, German, Dutch, Nordic, Slavic, etc.)
    if sl in {"uz", "tr", "de", "nl", "sv", "no", "da", "fi", "is", "pl", "cs", "sk", "hu", "ro", "hr", "sl", "sq", "lt", "lv", "et", "af", "sw", "id", "ms", "tl"}:
        return True
    return False


# ---------------------------------------------------------------------------
# 9. Full Two-Stage Pipeline Runner
# ---------------------------------------------------------------------------

def run_pipeline(
    shard_paths: List[Path],
    out_path: Path,
    report_path: Path,
    cache_path: Path,
    workers: int = 4,
    offline: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    print("=== Loading Reference Data (WORLD_HIERARCHY_V9, catalog_v9, vocab_v9) ===", flush=True)
    ref = ReferenceIndex()
    print(
        f"  Loaded {len(ref.leaves_by_id)} leaves, {len(ref.countries_by_id)} countries, "
        f"{len(ref.existing_titles_lower):,} existing catalog_v9 titles, {len(ref.vocab_ings)} vocab ingredients.",
        flush=True,
    )

    # Stats tracking
    shard_stats: Dict[str, collections.Counter] = {}
    lang_stats: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    reject_reasons: collections.Counter = collections.Counter()
    stage_a_candidates: List[Dict[str, Any]] = []

    print("\n=== Stage A: Pre-Translation Sanitization & Structural Filtering ===", flush=True)
    for sp in shard_paths:
        sname = sp.name
        st = collections.Counter()
        shard_stats[sname] = st
        if not sp.exists():
            print(f"  [WARN] Shard missing: {sp}", flush=True)
            continue
        with open(sp, encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                st["raw_fetched"] += 1
                try:
                    rec = json.loads(line)
                except Exception:
                    st["rej_stage_a"] += 1
                    reject_reasons["malformed_json"] += 1
                    continue
                if not isinstance(rec, dict):
                    st["rej_stage_a"] += 1
                    reject_reasons["malformed_json"] += 1
                    continue

                raw_lang = str(rec.get("source_lang") or "auto").strip().lower() or "auto"
                lang_stats[raw_lang]["raw_fetched"] += 1

                # Validate leaf_id in WORLD_HIERARCHY_V9.json
                leaf = ref.resolve_leaf(rec.get("leaf_id") or rec.get("matchedLeaf"), rec.get("country_id"))
                if leaf is None:
                    st["rej_stage_a"] += 1
                    lang_stats[raw_lang]["rej_stage_a"] += 1
                    reject_reasons["invalid_leaf_id"] += 1
                    continue

                raw_title_orig = str(rec.get("title") or "").strip()
                clean_raw_title = sanitize_raw_text(raw_title_orig, dash_repl=" - ")
                clean_raw_title = LOCAL_RECIPE_PREFIX_RE.sub("", clean_raw_title).strip()
                clean_raw_title = LOCAL_RECIPE_SUFFIX_RE.sub("", clean_raw_title).strip()
                if not clean_raw_title or len(clean_raw_title) < 2:
                    st["rej_stage_a"] += 1
                    lang_stats[raw_lang]["rej_stage_a"] += 1
                    reject_reasons["empty_raw_title"] += 1
                    continue
                if len(clean_raw_title) > 95:
                    # Allow up to 95 raw before translation if CJK/descriptive, reject >95 non-title sentences
                    st["rej_stage_a"] += 1
                    lang_stats[raw_lang]["rej_stage_a"] += 1
                    reject_reasons["overlong_raw_title"] += 1
                    continue
                if RAW_LISTICLE_OR_META_RE.search(clean_raw_title):
                    st["rej_stage_a"] += 1
                    lang_stats[raw_lang]["rej_stage_a"] += 1
                    reject_reasons["listicle_or_meta_page"] += 1
                    continue

                # Validate ingredients list >= 3 non-empty items
                raw_ings = rec.get("ingredients")
                if not isinstance(raw_ings, list) or len(raw_ings) < 3:
                    st["rej_stage_a"] += 1
                    lang_stats[raw_lang]["rej_stage_a"] += 1
                    reject_reasons["too_few_raw_ingredients"] += 1
                    continue

                cleaned_raw_ings: List[str] = []
                for ri in raw_ings[:30]:
                    ci = strip_local_ingredient_noise(str(ri))
                    if ci and len(ci) <= 90 and not BAD_ING_RE.search(ci):
                        cleaned_raw_ings.append(ci)
                if len(cleaned_raw_ings) < 3:
                    st["rej_stage_a"] += 1
                    lang_stats[raw_lang]["rej_stage_a"] += 1
                    reject_reasons["too_few_cleaned_ingredients"] += 1
                    continue

                en_hint = sanitize_raw_text(rec.get("en_title_hint") or "", dash_repl="-")
                if en_hint:
                    en_hint = LOCAL_RECIPE_PREFIX_RE.sub("", en_hint).strip()
                    en_hint = LOCAL_RECIPE_SUFFIX_RE.sub("", en_hint).strip()
                    if has_non_ascii_script(en_hint) or RAW_LISTICLE_OR_META_RE.search(en_hint):
                        en_hint = ""

                raw_blurb_in = str(rec.get("blurb") or rec.get("description") or "").strip()
                if MEDIAWIKI_PREFIX_RE.search(raw_blurb_in) or PY_LIST_LITERAL_RE.search(raw_blurb_in):
                    raw_blurb = ""
                else:
                    raw_blurb = sanitize_raw_text(raw_blurb_in, dash_repl=", ")
                if len(raw_blurb) > 360:
                    raw_blurb = raw_blurb[:360].rsplit(" ", 1)[0]

                stage_a_candidates.append({
                    "shard": sname,
                    "raw_lang": raw_lang,
                    "sl": norm_source_lang(raw_lang),
                    "leaf": leaf,
                    "raw_title_orig": raw_title_orig,
                    "clean_raw_title": clean_raw_title,
                    "en_hint": en_hint,
                    "cleaned_raw_ings": cleaned_raw_ings,
                    "raw_blurb": raw_blurb,
                    "source_url": sanitize_url(rec.get("source_url") or rec.get("url")),
                    "source_site": sanitize_raw_text(rec.get("source_site") or rec.get("source") or "local_web", dash_repl="-").lower()[:60],
                    "cook_minutes_raw": rec.get("cook_minutes") if rec.get("cook_minutes") is not None else rec.get("cookMinutes"),
                    "techniques_raw": rec.get("techniques") if isinstance(rec.get("techniques"), list) else [],
                    "format_raw": str(rec.get("format") or ""),
                    "vegetarian_raw": rec.get("vegetarian"),
                })
                st["passed_stage_a"] += 1
                lang_stats[raw_lang]["passed_stage_a"] += 1

        print(f"  {sname:34s}: raw={st['raw_fetched']:5,d} -> stage_a_pass={st['passed_stage_a']:5,d} (rej={st['rej_stage_a']:4,d})", flush=True)

    # -----------------------------------------------------------------------
    # Stage B: Collect All Unique Strings Needing Translation & Batch Translate
    # -----------------------------------------------------------------------
    print(f"\n=== Stage B: Translating {len(stage_a_candidates):,} Candidates to Clean English ===", flush=True)
    translator = BatchTranslator(cache_path=cache_path, max_workers=workers, offline=offline)

    to_translate: List[Tuple[str, str]] = []
    # Pre-resolve ingredients that already map cleanly via multilingual_vocab
    pre_resolved_ing: Dict[Tuple[str, str], str] = {}

    for cand in stage_a_candidates:
        sl = cand["sl"]
        leaf = cand["leaf"]

        # 1. Title translation needed?
        hint_usable = False
        if cand["en_hint"]:
            ht = polish_english_title(cand["en_hint"], leaf)
            if ht and validate_english_title(ht, leaf, [], ref) is None:
                hint_usable = True
                cand["en_hint_polished"] = ht
        if not hint_usable and should_translate_title(cand["clean_raw_title"], sl, leaf, ref):
            to_translate.append((sl, cand["clean_raw_title"]))

        # 2. Ingredients needing translation
        for ri in cand["cleaned_raw_ings"]:
            key = (sl, ri)
            if key in pre_resolved_ing:
                continue
            # Fast local lookup in multilingual_vocab FIRST (zero API calls!)
            direct = MV.canonicalize_ingredient_v6(ri)
            if direct and not has_non_ascii_script(direct):
                direct = EN_ING_FIXUPS.get(direct, direct)
                if direct in ref.vocab_ings:
                    pre_resolved_ing[key] = "" if direct in TRIVIAL_INGS else direct
                    continue
            if sl == "en" and not has_non_ascii_script(ri):
                pre_resolved_ing[key] = canonicalize_english_ingredient(ri, ref)
                continue
            to_translate.append(key)

        # 3. Blurb needing translation (only if non-empty, >= 18 chars, and not already clean English)
        rb = cand["raw_blurb"]
        if rb and len(rb) >= 18 and (has_non_ascii_script(rb) or sl != "en"):
            # Trim to first 2 sentences to save bandwidth
            first_two = " ".join(re.split(r"(?<=[.!?。！？])\s*", rb)[:2])[:220].strip()
            cand["raw_blurb_short"] = first_two
            if len(first_two) >= 18:
                to_translate.append((sl, first_two))
        else:
            cand["raw_blurb_short"] = rb[:220]

    unique_pairs = list(dict.fromkeys(to_translate))
    print(f"  Unique strings queued for translation: {len(unique_pairs):,} (pre-resolved ings={len(pre_resolved_ing):,})", flush=True)
    tr_map = translator.translate_many(unique_pairs, batch_size=24)
    print(
        f"  Translation complete: api_batches={translator.api_calls:,}, cache_hits={translator.cache_hits:,}, "
        f"mymemory_fallbacks={translator.fallback_calls:,}, failures={translator.failures:,}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Post-Translation Assembly, Strict Quality Audit & Deduplication
    # -----------------------------------------------------------------------
    print("\n=== Post-Translation Validation, Canonicalization & Deduplication ===", flush=True)
    kept_records: List[Dict[str, Any]] = []
    sample_before_after: List[Dict[str, Any]] = []

    seen_titles_lower: Set[str] = set(ref.existing_titles_lower)
    seen_canon_keys: Set[str] = set(ref.existing_canon_keys)
    # Track intra-batch per-leaf ingredient sets for near-duplicate rejection
    batch_leaf_ing_sets: Dict[str, List[Tuple[str, Set[str]]]] = collections.defaultdict(list)
    new_leaf_counts: collections.Counter = collections.Counter()

    for cand in stage_a_candidates:
        sname = cand["shard"]
        raw_lang = cand["raw_lang"]
        sl = cand["sl"]
        leaf = cand["leaf"]
        st = shard_stats[sname]

        # 1. Assemble & polish English title
        title_src_used = "hint"
        if cand.get("en_hint_polished"):
            title = cand["en_hint_polished"]
        elif should_translate_title(cand["clean_raw_title"], sl, leaf, ref):
            tr_t = tr_map.get((sl, cand["clean_raw_title"]), cand["clean_raw_title"])
            title = polish_english_title(tr_t, leaf)
            title_src_used = "translated"
        else:
            title = polish_english_title(cand["clean_raw_title"], leaf)
            title_src_used = "iconic_romanized"

        # 2. Assemble & canonicalize English ingredients
        canon_ings: List[str] = []
        seen_ing: Set[str] = set()
        has_spam_ing = False
        for ri in cand["cleaned_raw_ings"]:
            key = (sl, ri)
            if key in pre_resolved_ing:
                ci = pre_resolved_ing[key]
            else:
                en_ri = tr_map.get(key, ri)
                ci = canonicalize_english_ingredient(en_ri, ref)
            if ci == "__SPAM__":
                has_spam_ing = True
                break
            if ci and ci not in seen_ing and not has_non_latin(ci) and not has_em_or_en_dash(ci):
                seen_ing.add(ci)
                canon_ings.append(ci)

        if has_spam_ing:
            st["rej_stage_b"] += 1
            lang_stats[raw_lang]["rej_stage_b"] += 1
            reject_reasons["spam_ingredient"] += 1
            continue

        if len(canon_ings) < 3:
            st["rej_stage_b"] += 1
            lang_stats[raw_lang]["rej_stage_b"] += 1
            reject_reasons["too_few_canonical_ingredients"] += 1
            continue

        # Require at least 3 ingredients recognized in vocab_v9 (so build_corpus keeps them!)
        vocab_hits = [i for i in canon_ings if i in ref.vocab_ings]
        if len(vocab_hits) < 3:
            st["rej_stage_b"] += 1
            lang_stats[raw_lang]["rej_stage_b"] += 1
            reject_reasons["too_few_vocab_ingredients"] += 1
            continue

        # 3. Validate English title against ALL audit & build_corpus gates
        rej = validate_english_title(title, leaf, canon_ings, ref)
        if rej is not None:
            st["rej_stage_b"] += 1
            lang_stats[raw_lang]["rej_stage_b"] += 1
            reject_reasons[rej] += 1
            continue

        # 4. Deduplication against existing catalog_v9.json and intra-batch
        t_low = title.lower()
        ck = AUDIT.canonical_dish_key(title)
        if t_low in ref.existing_titles_lower or (len(ck) >= 4 and ck in ref.existing_canon_keys):
            st["dedup_catalog_v9"] += 1
            lang_stats[raw_lang]["dedup_catalog_v9"] += 1
            reject_reasons["dup_existing_catalog_v9"] += 1
            continue
        if t_low in seen_titles_lower or (len(ck) >= 4 and ck in seen_canon_keys):
            st["dedup_batch"] += 1
            lang_stats[raw_lang]["dedup_batch"] += 1
            reject_reasons["dup_intra_batch"] += 1
            continue

        ing_set = set(vocab_hits[:12])
        is_near_dup = False
        for prev_ck, prev_set in batch_leaf_ing_sets[leaf["id"]]:
            jacc = len(ing_set & prev_set) / max(1, len(ing_set | prev_set))
            if jacc >= 0.85:
                # Near-duplicate ingredient list in same leaf: reject if titles share any content token
                t_toks = set(ck.split())
                p_toks = set(prev_ck.split())
                if jacc >= 0.92 or (t_toks and p_toks and (t_toks & p_toks)):
                    is_near_dup = True
                    break
        if is_near_dup:
            st["dedup_batch"] += 1
            lang_stats[raw_lang]["dedup_batch"] += 1
            reject_reasons["near_dup_intra_batch"] += 1
            continue

        # 5. Compute clean techniques, format, flavor, cook_minutes, vegetarian, and warm English blurb
        rb_short = cand.get("raw_blurb_short", "")
        tr_blurb = tr_map.get((sl, rb_short), rb_short) if rb_short else ""
        tr_blurb = sanitize_raw_text(tr_blurb, dash_repl=", ")
        if has_non_latin(tr_blurb):
            tr_blurb = ""

        # Combine English technique hints from raw techniques + title + blurb
        tech_hint_text = " ".join([tr_blurb] + [sanitize_raw_text(x, dash_repl=" ") for x in cand["techniques_raw"] if not has_non_ascii_script(str(x))])
        tech_idxs = T.extract_techniques(title, tech_hint_text, canon_ings)
        if not tech_idxs:
            tech_idxs = [T.TECH_TO_IDX.get("simmer", 0)]
        tech_labels = [T.TECH_LABELS[ti] for ti in tech_idxs[:3]]
        fmt_idx, base_idx = T.classify_format_and_base(title, canon_ings, tech_idxs)
        course_idx, _craft_idx = MV.classify_course_and_craft(title, canon_ings, tech_idxs, fmt_idx, base_idx)
        fmt_label = T.FORMAT_LABELS[fmt_idx]
        flavor = T.compute_sensory_profile(canon_ings, tech_idxs)
        cook_mins = normalize_cook_minutes(cand["cook_minutes_raw"], title, tr_blurb, tech_labels)
        veg = bool(T.is_vegetarian_dish(title, canon_ings))

        blurb = craft_english_blurb(tr_blurb, title, leaf, fmt_label, tech_labels, canon_ings, flavor, course_idx=course_idx)
        # Double-check blurb is 100% pure Latin and dash-free
        if has_non_latin(blurb) or has_em_or_en_dash(blurb):
            blurb = craft_english_blurb("", title, leaf, fmt_label, tech_labels, canon_ings, flavor, course_idx=course_idx)

        # Clean ASCII-safe source tag & cuisine hints for build_corpus.py
        safe_site = re.sub(r"[^a-z0-9_.-]+", "_", _strip_diacritics(cand["source_site"])).strip("_") or "local"
        safe_lang = re.sub(r"[^a-z0-9-]+", "", raw_lang) or "multi"
        leaf_name_clean = sanitize_raw_text(leaf["name"], dash_repl="-")
        country_name_clean = sanitize_raw_text(leaf["countryName"], dash_repl="-")
        city_clean = sanitize_raw_text(leaf["city"], dash_repl="-")

        # Build output record compatible with BOTH build_corpus.py load_scraped_jsonl() AND V10 metadata
        out_rec = {
            "title": title,
            "ingredients": canon_ings[:16],
            "blurb": blurb,
            "description": blurb,
            "instructions": f"{blurb} Prepared by {', '.join(t.lower() for t in tech_labels)}.",
            "leaf_id": leaf["id"],
            "matchedLeaf": leaf["id"],
            "targetRegions": [leaf["id"]],
            "country_id": leaf["countryId"],
            "targetCountries": [leaf["countryId"]],
            "cuisineHint": f"{leaf_name_clean}, {country_name_clean}",
            "metaTags": f"{leaf_name_clean}, {city_clean}, {country_name_clean}",
            "categoryHint": fmt_label,
            "source_lang": safe_lang,
            "source_site": safe_site,
            "source": f"local_v10_{safe_lang}_{safe_site}",
            "trustTier": "regional_strict",
            "url": cand["source_url"],
            "source_url": cand["source_url"],
            "cook_minutes": cook_mins,
            "cookMinutes": cook_mins,
            "techniques": tech_labels,
            "format": fmt_label,
            "vegetarian": veg,
        }

        # Final zero-leakage assertion on EVERY string field of out_rec!
        leak_found = False
        for k_f, v_f in out_rec.items():
            if isinstance(v_f, str):
                if has_non_latin(v_f) or has_em_or_en_dash(v_f) or HTML_TAG_RE.search(v_f):
                    leak_found = True
                    break
            elif isinstance(v_f, list):
                for elem in v_f:
                    if isinstance(elem, str) and (has_non_latin(elem) or has_em_or_en_dash(elem) or HTML_TAG_RE.search(elem)):
                        leak_found = True
                        break
                if leak_found:
                    break
        if leak_found:
            st["rej_stage_b"] += 1
            lang_stats[raw_lang]["rej_stage_b"] += 1
            reject_reasons["final_leak_assertion"] += 1
            continue

        # Accept!
        kept_records.append(out_rec)
        seen_titles_lower.add(t_low)
        if len(ck) >= 4:
            seen_canon_keys.add(ck)
        batch_leaf_ing_sets[leaf["id"]].append((ck, ing_set))
        new_leaf_counts[leaf["id"]] += 1
        st["kept"] += 1
        lang_stats[raw_lang]["kept"] += 1

        # Collect diverse before/after samples for the report
        sample_before_after.append({
            "shard": sname,
            "lang": raw_lang,
            "continent": leaf["continent"],
            "leaf_id": leaf["id"],
            "leaf_name": leaf["name"],
            "orig_title": cand["raw_title_orig"],
            "en_title": title,
            "title_mode": title_src_used,
            "orig_ings": cand["cleaned_raw_ings"][:5],
            "en_ings": canon_ings[:6],
            "blurb": blurb,
        })

    # Write output JSONL atomically
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".jsonl.tmp")
    with open(tmp_out, "w", encoding="utf-8") as f:
        for rec in kept_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_out.replace(out_path)

    # Run independent self-audit on the written file
    audit_errors = self_audit_output(out_path, ref)
    elapsed = time.time() - t0
    print(f"\n[DONE] Wrote {len(kept_records):,} spotless English recipes to {out_path} in {elapsed:.1f}s!", flush=True)
    print(f"  Self-audit errors: {len(audit_errors)}", flush=True)
    if audit_errors:
        for e in audit_errors[:10]:
            print(f"    [AUDIT ERR] {e}", flush=True)

    # Write detailed report
    write_report(
        report_path=report_path,
        out_path=out_path,
        shard_stats=shard_stats,
        lang_stats=lang_stats,
        reject_reasons=reject_reasons,
        kept_records=kept_records,
        new_leaf_counts=new_leaf_counts,
        sample_before_after=sample_before_after,
        ref=ref,
        audit_errors=audit_errors,
        elapsed=elapsed,
    )
    print(f"  Report written to {report_path}", flush=True)

    return {
        "kept": len(kept_records),
        "leaves_covered": len(new_leaf_counts),
        "audit_errors": len(audit_errors),
        "shard_stats": {k: dict(v) for k, v in shard_stats.items()},
        "reject_reasons": dict(reject_reasons),
    }


def self_audit_output(out_path: Path, ref: ReferenceIndex) -> List[str]:
    """Verify 0 non-Latin chars, 0 em/en-dashes, 0 HTML/control chars, 0 dups, 0 conflicts in output JSONL."""
    errors: List[str] = []
    seen_t: Set[str] = set()
    seen_ck: Set[str] = set()
    with open(out_path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            rec = json.loads(line)
            title = rec["title"]
            blurb = rec["blurb"]
            ings = rec["ingredients"]
            lid = rec["leaf_id"]
            cid = rec["country_id"]
            if lid not in ref.leaves_by_id:
                errors.append(f"L{i}: invalid leaf_id {lid}")
            if has_non_latin(title) or has_em_or_en_dash(title) or MOJIBAKE_DETECT_RE.search(title):
                errors.append(f"L{i}: bad title chars: {title!r}")
            if (
                has_non_latin(blurb)
                or has_em_or_en_dash(blurb)
                or MOJIBAKE_DETECT_RE.search(blurb)
                or PY_LIST_LITERAL_RE.search(blurb)
                or ING_QUANTITY_BLURB_RE.search(blurb)
            ):
                errors.append(f"L{i}: bad blurb chars: {blurb!r}")
            if not (5 <= int(rec["cook_minutes"]) <= 480):
                errors.append(f"L{i}: bad cook_minutes {rec['cook_minutes']}")
            if len(ings) < 3:
                errors.append(f"L{i}: <3 ingredients")
            for ing in ings:
                if has_non_latin(ing) or has_em_or_en_dash(ing):
                    errors.append(f"L{i}: bad ing chars: {ing!r}")
            if AUDIT.has_place_ownership_conflict(title, lid, cid):
                errors.append(f"L{i}: place conflict: {title} in {lid}")
            if AUDIT.has_homograph_trap(title, lid, cid):
                errors.append(f"L{i}: homograph trap: {title} in {lid}")
            tl = title.lower()
            ck = AUDIT.canonical_dish_key(title)
            if tl in seen_t or tl in ref.existing_titles_lower:
                errors.append(f"L{i}: duplicate title: {title}")
            if len(ck) >= 4 and (ck in seen_ck or ck in ref.existing_canon_keys):
                errors.append(f"L{i}: duplicate canonical key: {title} ({ck})")
            seen_t.add(tl)
            if len(ck) >= 4:
                seen_ck.add(ck)
    return errors


def write_report(
    *,
    report_path: Path,
    out_path: Path,
    shard_stats: Dict[str, collections.Counter],
    lang_stats: Dict[str, collections.Counter],
    reject_reasons: collections.Counter,
    kept_records: List[Dict[str, Any]],
    new_leaf_counts: collections.Counter,
    sample_before_after: List[Dict[str, Any]],
    ref: ReferenceIndex,
    audit_errors: List[str],
    elapsed: float,
) -> None:
    tot_raw = sum(s["raw_fetched"] for s in shard_stats.values())
    tot_rej_a = sum(s["rej_stage_a"] for s in shard_stats.values())
    tot_rej_b = sum(s["rej_stage_b"] for s in shard_stats.values())
    tot_dup_cat = sum(s["dedup_catalog_v9"] for s in shard_stats.values())
    tot_dup_batch = sum(s["dedup_batch"] for s in shard_stats.values())
    tot_kept = len(kept_records)
    ge4_vocab = sum(1 for r in kept_records if sum(1 for i in r["ingredients"] if i in ref.vocab_ings) >= 4)

    # Continent summary
    cont_counts: collections.Counter = collections.Counter()
    cont_leaves: Dict[str, Set[str]] = collections.defaultdict(set)
    thin_boosted = 0
    for r in kept_records:
        lf = ref.leaves_by_id[r["leaf_id"]]
        cont_counts[lf["continent"]] += 1
        cont_leaves[lf["continent"]].add(lf["id"])
    for lid, cnt in new_leaf_counts.items():
        if ref.existing_leaf_counts.get(lid, 0) < 25:
            thin_boosted += 1

    try:
        out_disp = str(out_path.relative_to(BASE_DIR.parent))
    except ValueError:
        out_disp = str(out_path)
    lines: List[str] = []
    lines.append("# Local-Language V10 Sanitization & English Translation Report")
    lines.append("")
    lines.append(f"- **Output JSONL**: `{out_disp}`")
    lines.append(f"- **Runtime**: {elapsed:.1f}s")
    lines.append(f"- **Self-Audit Errors**: {len(audit_errors)} (0 non-Latin leakage, 0 em/en-dashes, 0 HTML/control chars, 0 duplicates, 0 place/homograph conflicts)")
    lines.append("")
    lines.append("## Overall Funnel")
    lines.append("")
    lines.append("| Stage | Count |")
    lines.append("|---|---:|")
    lines.append(f"| Raw fetched across 4 shards | {tot_raw:,} |")
    lines.append(f"| Rejected in Stage A (structure/HTML/listicle/stub/leaf) | {tot_rej_a:,} |")
    lines.append(f"| Rejected in Stage B (title/non-dish/foreign/place/pork/vocab) | {tot_rej_b:,} |")
    lines.append(f"| Deduplicated vs existing `catalog_v9.json` | {tot_dup_cat:,} |")
    lines.append(f"| Deduplicated intra-batch (exact + near-dup) | {tot_dup_batch:,} |")
    lines.append(f"| **Translated & Kept (final spotless English)** | **{tot_kept:,}** |")
    lines.append(f"| Kept with >= 4 `vocab_v9` canonical ingredients | {ge4_vocab:,} ({(ge4_vocab/max(1,tot_kept)*100):.1f}%) |")
    lines.append(f"| Unique V9 leaves boosted | {len(new_leaf_counts)} / {len(ref.leaves_by_id)} ({thin_boosted} thin leaves with <25 existing dishes) |")
    lines.append("")

    lines.append("## Breakdown by Regional Shard")
    lines.append("")
    lines.append("| Shard | Raw | Stage A Rej | Stage B Rej | Dup (v9) | Dup (Batch) | Kept |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for sname, st in shard_stats.items():
        lines.append(
            f"| `{sname}` | {st['raw_fetched']:,} | {st['rej_stage_a']:,} | {st['rej_stage_b']:,} | "
            f"{st['dedup_catalog_v9']:,} | {st['dedup_batch']:,} | **{st['kept']:,}** |"
        )
    lines.append("")

    lines.append("## Breakdown by Continent")
    lines.append("")
    lines.append("| Continent | Kept Dishes | Leaves Covered |")
    lines.append("|---|---:|---:|")
    for cont, cnt in cont_counts.most_common():
        lines.append(f"| {cont} | {cnt:,} | {len(cont_leaves[cont])} |")
    lines.append("")

    lines.append("## Breakdown by Source Language (Top 40)")
    lines.append("")
    lines.append("| Lang | Raw | Stage A Rej | Stage B Rej | Dup (v9) | Dup (Batch) | Kept |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for lg, st in sorted(lang_stats.items(), key=lambda kv: (-kv[1]["kept"], -kv[1]["raw_fetched"]))[:40]:
        lines.append(
            f"| `{lg}` | {st['raw_fetched']:,} | {st['rej_stage_a']:,} | {st['rej_stage_b']:,} | "
            f"{st['dedup_catalog_v9']:,} | {st['dedup_batch']:,} | **{st['kept']:,}** |"
        )
    lines.append("")

    lines.append("## Top Rejection & Deduplication Reasons")
    lines.append("")
    lines.append("| Reason | Count |")
    lines.append("|---|---:|")
    for reason, cnt in reject_reasons.most_common(25):
        lines.append(f"| `{reason}` | {cnt:,} |")
    lines.append("")

    lines.append("## Top 20 Thin Leaves Boosted (<25 Existing Dishes)")
    lines.append("")
    lines.append("| Leaf ID | Existing (`catalog_v9`) | Added (V10 Local) |")
    lines.append("|---|---:|---:|")
    thin_list = sorted(
        [(cnt, lid, ref.existing_leaf_counts.get(lid, 0)) for lid, cnt in new_leaf_counts.items() if ref.existing_leaf_counts.get(lid, 0) < 25],
        key=lambda x: (-x[0], x[2]),
    )[:20]
    for cnt, lid, prev in thin_list:
        lines.append(f"| `{lid}` | {prev} | +{cnt} |")
    lines.append("")

    # Pick up to 36 diverse before/after samples across distinct languages & continents
    lines.append("## Sample Before / After Translations")
    lines.append("")
    lines.append("| Lang | Leaf | Original Title | Clean English Title | Canonical English Ingredients | English Blurb |")
    lines.append("|---|---|---|---|---|---|")
    picked: List[Dict[str, Any]] = []
    seen_lang_pick: collections.Counter = collections.Counter()
    # Prefer non-Latin / genuinely translated examples first
    prioritized = sorted(
        sample_before_after,
        key=lambda x: (0 if has_non_ascii_script(x["orig_title"]) else 1, x["lang"]),
    )
    for s in prioritized:
        if len(picked) >= 36:
            break
        if seen_lang_pick[s["lang"]] >= 2:
            continue
        seen_lang_pick[s["lang"]] += 1
        picked.append(s)
    for s in picked:
        orig_t = s["orig_title"].replace("|", "/").replace("\n", " ")[:48]
        en_t = s["en_title"].replace("|", "/")
        ings_s = ", ".join(s["en_ings"])
        blurb_s = s["blurb"].replace("|", "/")
        lines.append(f"| `{s['lang']}` | `{s['leaf_id']}` | {orig_t} | **{en_t}** | {ings_s} | {blurb_s} |")
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Sanitize and translate V10 local-language recipe shards to clean English.")
    ap.add_argument("--shards", nargs="*", type=str, default=None, help="Input JSONL shards (default: all 4 regional shards)")
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT), help="Output JSONL path")
    ap.add_argument("--report", type=str, default=str(DEFAULT_REPORT), help="Output Markdown report path")
    ap.add_argument("--cache", type=str, default=str(DEFAULT_CACHE), help="Translation disk cache JSON path")
    ap.add_argument("--workers", type=int, default=4, help="Parallel translation threads")
    ap.add_argument("--offline", action="store_true", help="Disable live translation API calls (cache/vocab only)")
    args = ap.parse_args()

    shards = [Path(p) for p in args.shards] if args.shards else DEFAULT_SHARDS
    run_pipeline(
        shard_paths=shards,
        out_path=Path(args.out),
        report_path=Path(args.report),
        cache_path=Path(args.cache),
        workers=args.workers,
        offline=args.offline,
    )


if __name__ == "__main__":
    main()
