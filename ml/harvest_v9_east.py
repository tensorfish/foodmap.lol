"""
foodmap.lol V9 — Fast Concurrent Hyperregional Recipe Harvester (EAST)
Scope: Asia + Middle East + Caucasus + Central Asia + Indian Ocean/East Islands
  - Pass 1: ~95 live-verified specialist & encyclopedic culinary sites (JSON-LD / WPRM / Tasty / Microdata / HTML)
            + 14 public YouTube regional chef RSS feeds
            + 22 Wikibooks Cookbook Eastern categories
  - Pass 2: Precision Gap-Fill via public WordPress REST API / site search & Wikibooks search
            for every thin target leaf (< 22 recipes) using leaf iconicDishes & searchQueries.

Strictly polite: clean User-Agent, streaming byte-capped fetches, timeout=(4, 7),
per-host pacing, graceful skip on 401/403/404/429/503, zero auth/CAPTCHA bypass.
Strict authenticity gates:
  - >= 4 real ingredients
  - Clean English/romanized dish titles (ZERO raw CJK/Hangul/Arabic/Cyrillic/Thai/Devanagari/Georgian scripts)
  - ZERO clickbait / diet / appliance / personal-possessive spam
  - ZERO foreign-country leaks
  - Strict Muslim-majority pork guard

Output: ml/raw/scraped_v9_east.jsonl
"""

from __future__ import annotations

import argparse
import collections
import html
import json
import os
import re
import sys
import threading
import time
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote_plus, urlparse

import requests

ML_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ML_DIR))

import audit_atlas_v6 as A6
import audit_atlas_v7 as A7
import harvest_regional_v7 as H7

MANIFEST_PATH = ML_DIR / "SCRAPE_MANIFEST_V9_EAST.json"
TARGETS_PATH = ML_DIR / "HARVEST_TARGETS_V9.json"
HIER_PATH = ML_DIR / "WORLD_HIERARCHY_V9.json"
OUT_JSONL = ML_DIR / "raw" / "scraped_v9_east.jsonl"

UA = "Mozilla/5.0 (compatible; FoodmapLolHarvester/9.0; +open-culinary-research)"
HEADERS = {
    "User-Agent": UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
YT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

# Heavy non-Latin scripts forbidden in final English/romanized dish titles
HEAVY_NON_LATIN_RE = re.compile(
    r"[\u0400-\u04FF\u0530-\u058F\u0590-\u05FF\u0600-\u06FF\u0750-\u077F"
    r"\u0900-\u0D7F\u0E00-\u0EFF\u1000-\u10FF\u1780-\u17FF\u3040-\u30FF"
    r"\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF]"
)

# Parenthetical or bracketed segments containing heavy non-Latin script
PAREN_NON_LATIN_RE = re.compile(
    r"\s*[\(\[（【][^\)\]）】]*"
    r"[\u0400-\u04FF\u0530-\u058F\u0590-\u05FF\u0600-\u06FF\u0900-\u0D7F"
    r"\u0E00-\u0EFF\u1000-\u10FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]"
    r"[^\)\]）】]*[\)\]）】]"
)

# Leading benign adjectives we can safely strip ONLY if title is otherwise clean
BENIGN_PREFIX_RE = re.compile(
    r"^(?:how to make\s+|authentic\s+|traditional\s+|classic\s+|homemade\s+|"
    r"original\s+|real\s+|genuine\s+)",
    re.I,
)
TRAILING_RECIPE_RE = re.compile(
    r"\s*(?:\brecipes?\b\s*!?\s*$|\(\s*video\s*\)\s*$)",
    re.I,
)
TIME_SHORTCUT_RE = re.compile(r"\b\d+[\-\s]?(?:min|mins|minute|minutes|hr|hour|hours)\b", re.I)
EXTRA_WESTERN_JUNK_RE = re.compile(
    r"\b(sloppy joe|caprese|brussels sprouts|oatmeal raisin|clotted cream|hutspot|"
    r"dutch\b|ethiopian|mexican|italian|greek\b|french\b|american|cajun|creole|"
    r"cornbread|mashed potatoes|bread\s*&\s*butter pudding|blueberry|peach\b.*tart|"
    r"almond milk|almond flour|zucchini boats|stuffed mushrooms|oven roasted potatoes|"
    r"honey butter carrots|honey garlic|roasted cauliflower|vegetable crumble|"
    r"chocolate chip|brownies?|cheesecake|mac and cheese|pot pie|meatloaf)\b",
    re.I,
)
GENERIC_SINGLE_ENGLISH = {
    "stuffed", "roasted", "grilled", "braised", "steamed", "fried", "baked", "crispy",
    "creamy", "spicy", "sweet", "sour", "bitter", "smoky", "smoked", "salted", "pickled",
    "fermented", "marinated", "glaze", "glazed", "spiced", "herb", "herbed", "herbs",
    "butter", "buttered", "mashed", "whipped", "layered", "shredded", "minced", "chopped",
    "sliced", "ground", "whole", "fresh", "dried", "charred", "blackened", "seared",
    "cornbread", "carrots", "carrot", "peppers", "pepper", "walnut", "walnuts", "almond",
    "almonds", "pistachio", "peanut", "peanuts", "cashew", "sesame", "pumpkin", "squash",
    "cabbage", "eggplant", "eggplants", "spinach", "zucchini", "cauliflower", "broccoli",
    "cucumber", "radish", "turnip", "shallot", "scallion", "ginger", "garlic", "onion",
    "onions", "tomato", "tomatoes", "potato", "potatoes", "mushroom", "mushrooms", "tofu",
    "shrimp", "prawns", "squid", "cuttlefish", "octopus", "oyster", "oysters", "crab",
    "lobster", "clam", "clams", "mussels", "duck", "lamb", "mutton", "goat", "beef",
    "pork", "chicken", "turkey", "fish", "salmon", "tuna", "mackerel", "anchovy", "egg",
    "eggs", "meat", "meatballs", "rolls", "roll", "balls", "ball", "strips", "skewers",
    "skewer", "wraps", "wrap", "boats", "bites", "pie", "pies", "pudding", "custard",
    "fritters", "fritter", "dough", "paste", "broth", "gravy", "sauce", "dip", "oil",
    "milk", "cream", "cheese", "yogurt", "honey", "sugar", "syrup", "flour", "wheat",
    "corn", "bean", "beans", "lentil", "lentils", "chickpea", "chickpeas", "pea", "peas",
    "noodle", "noodles", "dumpling", "dumplings", "porridge", "congee", "flatbread",
    "pancake", "pancakes", "cookie", "cookies", "biscuit", "biscuits", "cake", "cakes",
    "tart", "tarts", "bread", "breads", "rice", "soup", "soups", "stew", "stews", "salad",
    "salads", "curry", "curries", "kebab", "kebabs", "kabab", "kababs", "paratha",
    "parathas", "biryani", "pulao", "pilaf", "chutney", "pickle", "achar", "tea", "coffee",
    "lemon", "lime", "orange", "mango", "apple", "peach", "plum", "date", "dates", "fig",
    "pomegranate", "coconut", "banana", "pineapple", "jackfruit", "tamarind", "turmeric",
    "cumin", "coriander", "cardamom", "cinnamon", "saffron", "chili", "chilli", "chiles",
    "mint", "basil", "cilantro", "dill", "parsley", "tarragon", "fennel", "clove", "star",
    "anise", "vinegar", "soy", "miso", "dashi", "kelp", "seaweed", "bamboo", "taro", "yam",
    "cassava", "millet", "buckwheat", "barley", "oats", "oatmeal", "raisin", "raisins",
    "chocolate", "vanilla", "caramel", "jelly", "ice", "crumble", "soda", "drink", "juice",
    "pita", "bun", "buns", "toast", "sandwich", "burger", "pizza", "pasta", "spaghetti",
    "stuffed peppers", "stuffed eggplant", "roasted chicken", "grilled chicken",
    "fried rice", "fried chicken", "pork belly", "beef stew", "chicken soup",
    "ice cream", "sweet potato", "green beans", "red bean", "black bean",
    "spring rolls", "spring roll", "egg rolls", "rice cakes", "rice cake",
    "sticky rice", "glutinous rice", "coconut milk", "brown sugar", "palm sugar",
    "baked eggplant", "stuffed paratha", "vegetable biryani", "chicken curry",
    "beef curry", "lamb stew", "fish curry", "prawn curry", "shrimp curry",
    "hot pot", "stir fry", "stir-fry", "stir fried", "deep fried", "pan fried",
    "street food", "night market", "home style", "family style", "village style",
    "north", "south", "east", "west", "central", "southern", "northern", "eastern", "western",
    "highland", "highlands", "coastal", "island", "mountain", "valley", "delta", "gulf",
    "traditional", "authentic", "classic", "modern", "royal", "imperial", "indigenous",
}
LISTICLE_RE = re.compile(
    r"(?:\b\d+\s+(?:best|top|easy|quick|ways|recipes|dishes|foods|ideas|things|tips)\b|"
    r"\b(?:roundup|round-up|meal plan|grocery list|pantry staples|how to store|"
    r"how to freeze|how to cook rice|what to eat|where to eat|restaurant guide|"
    r"cookbook review|giveaway|weekly menu|gift guide|kitchen tools)\b)",
    re.I,
)

# Extended Muslim-majority countries & hyperregional leaves strictly pork-free
MUSLIM_COUNTRIES_EAST: Set[str] = {
    "ir", "pk", "sa", "tr", "bd", "af", "iq", "ye", "om", "kw", "qa", "bh",
    "ae", "jo", "sy", "ps", "az", "uz", "kz", "kg", "tj", "tm", "mv", "bn",
}
MUSLIM_LEAF_TOKENS = (
    "aceh", "padang", "minang", "kelantan", "terengganu", "xinjiang", "uyghur",
    "mindanao", "moro", "maranao", "tausug", "kashmir", "awadh", "lucknow",
    "hyderabad", "old_delhi", "mughlai", "baloch", "sindh", "punjab_pk", "kpk",
    "peshawar", "karachi", "lahore", "najd", "hejaz", "asir", "gaziantep",
    "hatay", "trabzon", "aegean", "istanbul", "anatolia", "kayseri",
    "gilan", "tabriz", "shiraz", "isfahan", "tehran", "khorasan", "mazandaran",
)
STRICT_PORK_RE = re.compile(
    r"\b(pork|bacon|ham|prosciutto|pancetta|chorizo|lard|salami|pepperoni|"
    r"carnitas|char\s*siu|tonkotsu|chashu|lap\s*cheong|sausage\s+pork|"
    r"pork\s+belly|pork\s+ribs?|ground\s+pork|pork\s+shoulder|pork\s+loin|"
    r"spareribs?|baby\s+back\s+ribs?|guanciale|speck|jamon|lardon|pig'?s?\s+feet|"
    r"pork\s+hock|pork\s+knuckle|pork\s+chops?|pork\s+mince)\b",
    re.I,
)

# Ingredient line detector for YouTube descriptions
YT_ING_MEASURE_RE = re.compile(
    r"(?:^\s*[-•*▪▫‣·]?\s*(?:\d+(?:[./]\d+)?|[¼½¾⅓⅔⅛⅜⅝⅞])\s*"
    r"(?:cups?|tbsp|tsp|tablespoons?|teaspoons?|grams?|g\b|kg\b|ml\b|l\b|oz\b|lbs?|pounds?|"
    r"cloves?|stalks?|sprigs?|slices?|pieces?|pcs|inch|cm|pinch|handful|bunch|can|cans|"
    r"head|heads|medium|large|small|whole|pkg|pack|sheets?|leaves?))",
    re.I,
)
SECTION_HEADER_ING_RE = re.compile(
    r"^(?:for\s+the\s+|ingredients?|sauce|marinade|garnish|topping|dough|filling|broth|glaze|dipping|optional)[^:]*:\s*$",
    re.I,
)

GENERIC_STOP_TOKENS = set(A7.TOO_GENERIC_KW) | {
    "recipe", "recipes", "food", "dish", "dishes", "style", "homemade",
    "classic", "traditional", "authentic", "easy", "quick", "best", "make",
    "cook", "cooking", "kitchen", "meal", "dinner", "lunch", "breakfast",
    "snack", "dessert", "drink", "with", "from", "and", "the", "for", "asian",
}

write_lock = threading.Lock()
state_lock = threading.Lock()


def safe_get(
    session: requests.Session,
    url: str,
    headers: Optional[Dict[str, str]] = None,
    timeout: Tuple[float, float] = (4.0, 7.0),
    max_bytes: int = 2_500_000,
) -> Tuple[int, str, str]:
    """Streaming byte-capped GET so no huge or hung response can stall a worker."""
    try:
        r = session.get(
            url,
            headers=headers or HEADERS,
            timeout=timeout,
            allow_redirects=True,
            stream=True,
        )
        status = r.status_code
        final_url = r.url
        if status != 200:
            r.close()
            return status, "", final_url
        chunks: List[bytes] = []
        read_len = 0
        for chunk in r.iter_content(chunk_size=65536):
            if not chunk:
                continue
            chunks.append(chunk)
            read_len += len(chunk)
            if read_len >= max_bytes:
                break
        r.close()
        raw = b"".join(chunks)
        enc = r.encoding or "utf-8"
        try:
            text = raw.decode(enc, errors="ignore")
        except Exception:
            text = raw.decode("utf-8", errors="ignore")
        return status, text, final_url
    except Exception:
        return 0, "", url


def parse_sitemap_urls_fast(
    session: requests.Session,
    url: str,
    depth: int = 0,
    max_sub_sitemaps: int = 8,
    max_urls: int = 4500,
) -> List[str]:
    status, text, _ = safe_get(session, url, timeout=(4.0, 8.0), max_bytes=4_500_000)
    if status != 200 or ("<urlset" not in text and "<sitemapindex" not in text):
        return []
    try:
        root = ET.fromstring(text.encode("utf-8", errors="ignore"))
    except Exception:
        # Regex fallback when sitemap XML is truncated near cap or slightly malformed
        locs = re.findall(r"<loc>\s*(https?://[^<\s]+)\s*</loc>", text)
        if "<sitemapindex" in text and depth < 1:
            sub = [
                u for u in locs
                if any(k in u.lower() for k in ("post-sitemap", "posts-post", "recipe", "post_sitemap", "wprm", "dish", "article", "sitemap-post"))
            ] or locs[:max_sub_sitemaps]
            out: List[str] = []
            for s_url in sub[:max_sub_sitemaps]:
                out.extend(parse_sitemap_urls_fast(session, s_url, depth + 1, max_sub_sitemaps, max_urls))
                if len(out) >= max_urls:
                    break
            return out[:max_urls]
        return locs[:max_urls]

    tag = root.tag.lower()
    ns = root.tag.split("}")[0] + "}" if "}" in root.tag else ""
    if tag.endswith("sitemapindex") and depth < 1:
        sub_sitemaps: List[str] = []
        fallback_subs: List[str] = []
        for sm in root.findall(f"{ns}sitemap"):
            loc = sm.find(f"{ns}loc")
            if loc is not None and loc.text:
                u = loc.text.strip()
                low = u.lower()
                if any(b in low for b in ("category", "tag", "author", "page-sitemap", "product", "video", "image", "tax-")):
                    continue
                if any(k in low for k in ("post-sitemap", "posts-post", "recipe", "post_sitemap", "wprm", "dish", "sitemap-post")):
                    sub_sitemaps.append(u)
                else:
                    fallback_subs.append(u)
        chosen = sub_sitemaps if sub_sitemaps else fallback_subs
        urls: List[str] = []
        for sub in chosen[:max_sub_sitemaps]:
            urls.extend(parse_sitemap_urls_fast(session, sub, depth + 1, max_sub_sitemaps, max_urls))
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


def clean_dish_title(raw_title: str, site_id: str = "") -> Optional[str]:
    """Produce a spotless English/romanized dish title, or None if spam/invalid."""
    if not raw_title:
        return None
    t = html.unescape(str(raw_title))
    t = re.sub(r"<[^>]+>", " ", t)
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"\s+", " ", t).strip()

    # Made With Lau authentic chef titles start with "Dad's <Dish>: <Subtitle>"
    if site_id == "made_with_lau":
        t = re.sub(r"^Dad'?s\s+", "", t, flags=re.I)
        if ":" in t:
            t = t.split(":", 1)[0].strip()

    # Strip parenthetical/bracketed raw non-Latin scripts
    t = PAREN_NON_LATIN_RE.sub("", t)
    if HEAVY_NON_LATIN_RE.search(t):
        parts = re.split(r"\s*[|•·—–:]\s*", t)
        latin_parts = [p.strip() for p in parts if p.strip() and not HEAVY_NON_LATIN_RE.search(p)]
        if latin_parts:
            t = latin_parts[0]
        else:
            return None

    # Strip site brand after | or ~ or spaced —/– (NEVER inside parentheses!)
    for sep in (" | ", " ~ ", " • ", " — ", " – "):
        if sep in t:
            left = t.split(sep, 1)[0].strip()
            if len(left) >= 3 and left.count("(") == left.count(")"):
                t = left
    # Strip trailing " - Site Name" only when parens stay balanced
    if " - " in t:
        left, right = t.rsplit(" - ", 1)
        if len(left.strip()) >= 4 and left.count("(") == left.count(")") and (
            len(right.split()) <= 5 or any(w in right.lower() for w in ("recipe", "kitchen", "cook", "blog", "food", "table", "spice", "style"))
        ):
            t = left.strip()

    # Strip trailing "Recipe" / "(Video)"
    for _ in range(2):
        t2 = TRAILING_RECIPE_RE.sub("", t).strip()
        if len(t2) >= 3:
            t = t2
        else:
            break

    # Fix any dangling unclosed parenthesis at end
    if t.count("(") > t.count(")"):
        t = re.sub(r"\s*\([^)]*$", "", t).strip()
    if t.count("[") > t.count("]"):
        t = re.sub(r"\s*\[[^\]]*$", "", t).strip()

    # Remove empty parens or dangling punctuation
    t = re.sub(r"\(\s*\)|\[\s*\]", "", t)
    t = re.sub(r"^[\s\-–—:|•,.'\"!?~]+|[\s\-–—:|•,!?\"]+$", "", t).strip()
    t = re.sub(r"\s+", " ", t).strip()

    # Reject listicles, clickbait, diet buzzwords, appliance shortcuts, time shortcuts, personal possessives
    if not t or len(t) < 3 or len(t) > 95:
        return None
    if t.count("(") != t.count(")") or t.count("[") != t.count("]"):
        return None
    if HEAVY_NON_LATIN_RE.search(t):
        return None
    if LISTICLE_RE.search(t) or TIME_SHORTCUT_RE.search(t):
        return None
    if A6.SEVERE_CLICKBAIT_RE.search(t):
        return None
    if A6.DIET_BUZZWORD_RE.search(t):
        return None
    if A6.APPLIANCE_SHORTCUT_RE.search(t):
        return None
    if A6.has_personal_possessive(t):
        return None

    # Strip benign leading phrases ("How to Make ", "Authentic ", etc.)
    t_clean = BENIGN_PREFIX_RE.sub("", t).strip()
    if len(t_clean) >= 3:
        t = t_clean

    if len(t) < 3 or len(t) > 90:
        return None
    if A6.SEVERE_CLICKBAIT_RE.search(t) or A6.DIET_BUZZWORD_RE.search(t) or A6.APPLIANCE_SHORTCUT_RE.search(t):
        return None
    if t.lower().startswith(("how to ", "why ", "what is ", "guide ", "review ")):
        return None
    return t


def extract_paragraph_ingredients_recipe(page_html: str) -> Optional[Dict[str, Any]]:
    """Clean fallback for paragraph-formatted sites like georgianrecipes.net:
    <p>Ingredients (filling): 500g pork, 1 onion, ...</p>
    """
    ing_chunks: List[str] = []
    inst_chunks: List[str] = []
    for m in re.finditer(r"<p[^>]*>(.*?)</p>", page_html, re.I | re.S):
        txt = H7.strip_tags(m.group(1))
        low = txt.lower()
        if re.match(r"^ingredients?\b[^:]{0,35}:", low):
            body = txt.split(":", 1)[1].strip()
            # Split comma / semicolon / " and " separated ingredient lists
            parts = re.split(r"[,;]+|\band\s+(?=\d)", body)
            for p in parts:
                p = p.strip(" .")
                if 2 <= len(p) <= 130:
                    ing_chunks.append(p)
        elif re.match(r"^(?:preparation|method|instructions?|directions?)\b[^:]{0,35}:", low):
            inst_chunks.append(txt)
        elif inst_chunks and len(inst_chunks) < 6 and len(txt) > 35:
            inst_chunks.append(txt)
    if len(ing_chunks) < 4:
        return None
    title = ""
    # Prefer entry-title / og:title over generic site-logo <h1> (e.g., georgianrecipes.net has <h1>Georgian Recipes</h1>)
    m_et = re.search(r'<h[1-3][^>]*class="[^"]*(?:entry-title|post-title)[^"]*"[^>]*>(.*?)</h[1-3]>', page_html, re.I | re.S)
    if m_et:
        title = H7.strip_tags(m_et.group(1))
    if not title:
        m_og = H7.OG_TITLE_RE.search(page_html[:30000])
        if m_og:
            title = html.unescape(m_og.group(1)).strip()
            title = re.split(r"\s+[|\-–—]\s+", title)[0].strip()
    if not title:
        m_title = re.search(r"<title[^>]*>(.*?)</title>", page_html[:25000], re.I | re.S)
        if m_title:
            raw_t = H7.strip_tags(m_title.group(1))
            raw_t = re.split(r"\s+[|\-–—]\s+", raw_t)[0].strip()
            if raw_t.isupper():
                raw_t = raw_t.title()
            title = raw_t
    if not title:
        m_h1 = H7.H1_RE.search(page_html)
        if m_h1:
            title = H7.strip_tags(m_h1.group(1))
    if not title or title.lower() in ("georgian recipes", "home", "recipes"):
        return None
    return {
        "name": title,
        "recipeIngredient": ing_chunks[:35],
        "recipeInstructions": " ".join(inst_chunks)[:1600],
        "recipeCuisine": "",
        "recipeCategory": "",
        "keywords": "",
        "totalTime": None,
    }


def clean_ingredients(raw_ings: Any) -> List[str]:
    if isinstance(raw_ings, str):
        raw_ings = [x for x in re.split(r"[\n\r]+", raw_ings) if x.strip()]
    if not isinstance(raw_ings, list):
        return []
    out: List[str] = []
    seen: Set[str] = set()
    for item in raw_ings:
        s = H7.strip_tags(str(item or ""))
        s = unicodedata.normalize("NFKC", s)
        # Strip inline raw non-Latin script inside parens to keep ingredients clean
        s = PAREN_NON_LATIN_RE.sub("", s)
        s = re.sub(r"^[\s\-•*▪▫‣·□▢☐✓]+", "", s).strip()
        s = re.sub(r"\s+", " ", s).strip()
        if not s or len(s) < 2 or len(s) > 180:
            continue
        if SECTION_HEADER_ING_RE.match(s):
            continue
        if s.endswith(":") and len(s) < 40:
            continue
        # Drop pure non-Latin lines
        if HEAVY_NON_LATIN_RE.search(s):
            s = HEAVY_NON_LATIN_RE.sub("", s).strip(" ()[]-/,:")
            if len(s) < 2:
                continue
        sl = s.lower()
        if sl not in seen:
            seen.add(sl)
            out.append(s)
    return out[:35]


def is_muslim_leaf(leaf_id: str, country_id: str) -> bool:
    cid = (country_id or "").lower()
    lid = (leaf_id or "").lower()
    if cid in MUSLIM_COUNTRIES_EAST or lid in A7.MUSLIM_MAJORITY_LEAVES or cid in A7.MUSLIM_MAJORITY_LEAVES:
        return True
    for tok in MUSLIM_LEAF_TOKENS:
        if tok in lid:
            return True
    return False


def has_pork(title: str, ingredients: List[str]) -> bool:
    if STRICT_PORK_RE.search(title):
        return True
    for ing in ingredients:
        if STRICT_PORK_RE.search(ing):
            return True
    return False


def has_foreign_leak(title: str, country_id: str, leaf_native_hit: bool) -> bool:
    cid = (country_id or "").lower()
    # Always block explicit foreign cuisine demonyms/dishes regardless of generic keyword overlap!
    for _cname, pat, allowed_cids in A6.FOREIGN_SIGNALS:
        if cid not in allowed_cids and pat.search(title):
            return True
    if not leaf_native_hit and EXTRA_WESTERN_JUNK_RE.search(title):
        return True
    # Even with a weak keyword hit, reject blatant Western junk phrases (e.g. Sloppy Joe, Caprese, Dutch Hutspot, Oatmeal Raisin)
    if re.search(r"\b(sloppy joe|caprese|hutspot|oatmeal raisin|clotted cream|cornbread|mashed potatoes|brussels sprouts|bread\s*&\s*butter pudding|blueberry.*soda|peach.*blueberry|almond milk|almond flour chocolate)\b", title, re.I):
        return True
    return False


class EastLeafIndex:
    """Indexes every V9 Eastern target leaf for fast URL scoring & recipe-to-leaf assignment."""

    def __init__(self, east_targets: List[Dict[str, Any]], hier: Optional[Dict[str, Any]] = None) -> None:
        self.leaves: Dict[str, Dict[str, Any]] = {}
        self.leaves_by_country: Dict[str, List[str]] = collections.defaultdict(list)
        self.all_east_countries: Set[str] = set()
        self.leaf_slug_tokens: Dict[str, Set[str]] = {}
        self.leaf_phrases: Dict[str, List[str]] = {}
        self.leaf_title_re: Dict[str, re.Pattern] = {}
        self.leaf_sig_ings: Dict[str, Set[str]] = {}
        self.leaf_search_queries: Dict[str, List[str]] = {}
        self.country_name_map: Dict[str, str] = {}

        hier_regions: Dict[str, Dict[str, Any]] = {}
        hier_countries: Dict[str, Dict[str, Any]] = {}
        if hier:
            for c in hier.get("countries", []):
                hier_countries[c["id"]] = c
                self.country_name_map[c["id"]] = c.get("name", c["id"])
            for r in hier.get("regions", []):
                hier_regions[r["id"]] = r

        for raw_leaf in east_targets:
            lid = raw_leaf.get("id") or raw_leaf.get("regionId") or raw_leaf.get("leafId")
            if not lid:
                continue
            r_obj = hier_regions.get(lid, {})
            cid = (
                raw_leaf.get("countryId")
                or raw_leaf.get("parentCountryId")
                or r_obj.get("parentCountryId")
                or r_obj.get("countryId")
                or lid.split("_")[0]
            ).lower()
            c_obj = hier_countries.get(cid, {})
            name = raw_leaf.get("name") or r_obj.get("name") or c_obj.get("name") or lid
            city = raw_leaf.get("city") or r_obj.get("city") or c_obj.get("city") or ""
            country_name = raw_leaf.get("countryName") or c_obj.get("name") or self.country_name_map.get(cid, cid)

            iconic = list(dict.fromkeys(
                [str(x) for x in (raw_leaf.get("iconicDishes") or [])]
                + [str(x) for x in (r_obj.get("iconicDishes") or [])]
                + ([str(x) for x in (c_obj.get("iconicDishes") or [])] if lid == cid else [])
            ))
            keywords = list(dict.fromkeys(
                [str(x) for x in (raw_leaf.get("keywords") or [])]
                + [str(x) for x in (r_obj.get("keywords") or [])]
                + ([str(x) for x in (c_obj.get("keywords") or [])] if lid == cid else [])
            ))
            sig_ings = list(dict.fromkeys(
                [str(x).lower().strip() for x in (raw_leaf.get("signatureIngredients") or [])]
                + [str(x).lower().strip() for x in (r_obj.get("signatureIngredients") or [])]
                + [str(x).lower().strip() for x in (c_obj.get("signatureIngredients") or [])]
            ))
            search_qs = list(dict.fromkeys(
                [str(x) for x in (raw_leaf.get("searchQueries") or [])]
                + iconic[:12]
            ))

            self.leaves[lid] = {
                "id": lid,
                "countryId": cid,
                "countryName": country_name,
                "name": name,
                "city": city,
                "halalStrict": bool(raw_leaf.get("halalStrict", False)),
                "iconicDishes": iconic,
                "keywords": keywords,
                "signatureIngredients": sig_ings,
            }
            self.leaves_by_country[cid].append(lid)
            self.all_east_countries.add(cid)
            # Prioritize crisp 1-3 word native dish keywords for WordPress/site search!
            crisp_qs = [k for k in keywords if 4 <= len(k) <= 32 and k.lower() not in GENERIC_STOP_TOKENS]
            self.leaf_search_queries[lid] = list(dict.fromkeys(crisp_qs + search_qs))

            # Build slug tokens & STRICT non-generic phrase regexes (never generic single English cooking words!)
            slug_toks: Set[str] = set()
            phrases: Set[str] = set()

            def _norm_ascii(term: str) -> str:
                s = unicodedata.normalize("NFKD", term).encode("ascii", "ignore").decode("ascii").lower().strip()
                s = re.sub(r"[^a-z0-9\s\-']", " ", s)
                return re.sub(r"\s+", " ", s).strip()

            def add_keyword(term: str) -> None:
                s = _norm_ascii(term)
                if not s or len(s) < 4:
                    return
                if s in GENERIC_STOP_TOKENS or s in GENERIC_SINGLE_ENGLISH:
                    return
                # If multi-word, reject if ALL words are generic English cooking/ingredient words
                words = [w for w in re.split(r"[\s\-']+", s) if w]
                if len(words) == 1 and (words[0] in GENERIC_SINGLE_ENGLISH or words[0] in GENERIC_STOP_TOKENS):
                    return
                if len(words) >= 2 and all(w in GENERIC_SINGLE_ENGLISH or w in GENERIC_STOP_TOKENS or len(w) <= 2 for w in words):
                    return
                phrases.add(s)
                slug_toks.add(s.replace(" ", "-"))
                for tok in words:
                    if len(tok) >= 4 and tok not in GENERIC_STOP_TOKENS and tok not in GENERIC_SINGLE_ENGLISH:
                        slug_toks.add(tok)

            def add_iconic(dish: str) -> None:
                # Extract core dish name outside parentheses & inside parentheses (often native name!)
                for seg in re.findall(r"\(([^)]+)\)", dish):
                    add_keyword(seg)
                core = re.sub(r"\([^)]*\)", "", dish).strip()
                add_keyword(core)
                # Extract only non-English / culinary-proper individual tokens from iconicDishes (not generic English!)
                for tok in re.split(r"[\s\-',/]+", _norm_ascii(core)):
                    if len(tok) >= 5 and tok not in GENERIC_STOP_TOKENS and tok not in GENERIC_SINGLE_ENGLISH:
                        slug_toks.add(tok)

            for k in keywords:
                add_keyword(k)
            for d in iconic:
                add_iconic(d)
            for part in re.split(r"[/,&()\-]+", f"{name} {city}"):
                add_keyword(part)
            if lid == cid or len(self.leaves_by_country[cid]) <= 1:
                add_keyword(country_name)

            self.leaf_slug_tokens[lid] = slug_toks
            sorted_phrases = sorted(phrases, key=len, reverse=True)
            self.leaf_phrases[lid] = sorted_phrases
            if sorted_phrases:
                pat = "|".join(re.escape(p) for p in sorted_phrases[:140])
                self.leaf_title_re[lid] = re.compile(rf"(?<!\w)(?:{pat})(?!\w)", re.I)
            else:
                self.leaf_title_re[lid] = re.compile(r"$^")

            self.leaf_sig_ings[lid] = {
                s for s in sig_ings if s and s not in A6.GENERIC_PANTRY_INGS and len(s) >= 3
            }

    def candidate_leaves_for_countries(self, countries: List[str]) -> List[str]:
        if not countries or "ALL_EAST" in countries:
            return list(self.leaves.keys())
        out: List[str] = []
        for c in countries:
            out.extend(self.leaves_by_country.get(c.lower(), []))
        return out

    def score_url_for_leaves(self, url: str, candidate_lids: List[str], leaf_counts: Dict[str, int]) -> Tuple[int, Optional[str]]:
        low = url.lower().rstrip("/")
        slug = low.split("/")[-1]
        parts = set(re.split(r"[-_/]+", low.split("://", 1)[-1]))
        best_score = 0
        best_lid = None
        for lid in candidate_lids:
            toks = self.leaf_slug_tokens.get(lid)
            if not toks:
                continue
            sc = 0
            for tok in parts:
                if len(tok) >= 4 and tok in toks:
                    sc += 4
            for kw in toks:
                if "-" in kw and kw in slug:
                    sc += 9
            if sc > 0:
                # Strongly boost under-filled leaves so thin hyperregions get harvested first!
                cur = leaf_counts.get(lid, 0)
                if cur < 15:
                    sc += 12
                elif cur < 30:
                    sc += 6
                if sc > best_score:
                    best_score = sc
                    best_lid = lid
        return best_score, best_lid

    def match_recipe(
        self,
        title: str,
        url: str,
        ingredients: List[str],
        cuisine_hint: str,
        keywords_hint: str,
        meta_tags: str,
        candidate_lids: List[str],
        single_country_site: bool = False,
    ) -> Tuple[Optional[str], int, bool]:
        """Returns (best_leaf_id, score, has_native_title_hit)."""
        title_ascii = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode("ascii").lower()
        url_ascii = url.lower()
        meta_blob = f"{cuisine_hint} {keywords_hint} {meta_tags}".lower()
        meta_ascii = unicodedata.normalize("NFKD", meta_blob).encode("ascii", "ignore").decode("ascii")
        ing_blob = " ".join(ingredients).lower()

        best_lid: Optional[str] = None
        best_score = 0
        best_title_hit = False

        for lid in candidate_lids:
            pat = self.leaf_title_re[lid]
            sc = 0
            t_hit = False

            m_title = pat.findall(title_ascii)
            if m_title:
                # Reward multi-word iconic dish matches heavily
                sc += sum(10 if " " in m else 6 for m in set(m_title))
                t_hit = True

            m_url = pat.findall(url_ascii.replace("-", " "))
            if m_url:
                sc += min(10, 4 * len(set(m_url)))

            m_meta = pat.findall(meta_ascii)
            if m_meta:
                sc += min(8, 3 * len(set(m_meta)))

            # Distinct signature ingredients boost (cap lower than native title match so ingredients alone never force a generic Western dish!)
            sig_hits = 0
            for sig in self.leaf_sig_ings[lid]:
                if sig in ing_blob:
                    sig_hits += 1
            sc += min(4, sig_hits)

            # Tie-break: prefer explicit regional/iconic title hit
            if sc > best_score or (sc == best_score and t_hit and not best_title_hit):
                best_score = sc
                best_lid = lid
                best_title_hit = t_hit

        # Require genuine regional/native signal:
        # Either native title hit, OR strong URL/meta regional hit + >=2 signature ingredients (min_req >= 6)!
        min_req = 5 if single_country_site else 6
        if best_score < min_req:
            return None, best_score, False
        return best_lid, best_score, best_title_hit


def load_already_seen_urls() -> Set[str]:
    seen: Set[str] = set()
    for fn in ("scraped_v4.jsonl", "scraped_v5.jsonl", "scraped_v6.jsonl", "scraped_v7.jsonl", "scraped_v8_us_ru.jsonl"):
        p = ML_DIR / "raw" / fn
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                u = json.loads(ln).get("url", "")
                if u:
                    seen.add(u)
            except Exception:
                continue
    return seen


def extract_and_validate_page(
    page_html: str,
    url: str,
    site_id: str,
    trust_tier: str,
    candidate_lids: List[str],
    single_country_site: bool,
    index: EastLeafIndex,
    is_encyclopedic: bool = False,
) -> Optional[Tuple[Dict[str, Any], str]]:
    rec = H7.extract_jsonld_recipe(page_html)
    extracted_via = "jsonld"
    if not rec:
        rec = H7.extract_clean_html_recipe(page_html)
        extracted_via = "html"
    if not rec:
        rec = extract_paragraph_ingredients_recipe(page_html)
        extracted_via = "html_para"
    if not rec:
        return None

    title = clean_dish_title(str(rec.get("name", "")), site_id=site_id.replace("_gap", ""))
    if not title:
        return None

    ings = clean_ingredients(rec.get("recipeIngredient"))
    if len(ings) < 4:
        return None

    total_m = H7.parse_iso_minutes(rec.get("totalTime"))
    if total_m is None:
        p_m = H7.parse_iso_minutes(rec.get("prepTime")) or 0
        c_m = H7.parse_iso_minutes(rec.get("cookTime")) or 0
        total_m = (p_m + c_m) if (p_m + c_m) >= 5 else None

    cuis = rec.get("recipeCuisine")
    if isinstance(cuis, list):
        cuis = ", ".join(str(c) for c in cuis)
    cat = rec.get("recipeCategory")
    if isinstance(cat, list):
        cat = ", ".join(str(c) for c in cat)
    kw = rec.get("keywords")
    if isinstance(kw, list):
        kw = ", ".join(str(k) for k in kw)
    meta_tags = H7.extract_page_meta_tags(page_html)

    best_lid, match_score, has_title_hit = index.match_recipe(
        title=title,
        url=url,
        ingredients=ings,
        cuisine_hint=str(cuis or ""),
        keywords_hint=str(kw or ""),
        meta_tags=meta_tags,
        candidate_lids=candidate_lids,
        single_country_site=single_country_site,
    )
    if not best_lid:
        return None

    leaf_info = index.leaves[best_lid]
    cid = leaf_info["countryId"]

    # Strict foreign-country leak firewall
    if has_foreign_leak(title, cid, has_title_hit):
        return None

    # Strict Muslim-majority pork firewall
    if (leaf_info.get("halalStrict") or is_muslim_leaf(best_lid, cid)) and has_pork(title, ings):
        return None

    # Reject generic Western filler if no native title hit
    if (not has_title_hit) and A6.GENERIC_WESTERN_RE.match(title):
        return None

    # Enrich cuisineHint with matched leaf + country so build_corpus_v9 routes cleanly
    cuis_clean = str(cuis or "").strip()
    leaf_tag = f"{leaf_info['name']}, {leaf_info['countryName']}"
    if leaf_info["name"].lower() not in cuis_clean.lower():
        cuis_clean = f"{leaf_tag}, {cuis_clean}".strip(", ")

    inst = H7.flatten_instructions(rec.get("recipeInstructions"))[:1600]

    record = {
        "title": title,
        "ingredients": ings[:35],
        "instructions": inst,
        "cookMinutes": total_m,
        "cuisineHint": cuis_clean,
        "categoryHint": str(cat or ""),
        "keywordsHint": str(kw or ""),
        "metaTags": meta_tags,
        "source": f"web9_east_{site_id}",
        "trustTier": trust_tier,
        "requiresExplicitRegionMatch": True if (is_encyclopedic or trust_tier == "lifestyle_guarded") else False,
        "coversAll195Countries": False,
        "extractedVia": extracted_via,
        "targetCountries": [cid],
        "targetRegions": [best_lid],
        "matchedLeaf": best_lid,
        "matchScore": match_score,
        "url": url,
    }
    return record, best_lid


def harvest_site(
    site: Dict[str, Any],
    index: EastLeafIndex,
    already_urls: Set[str],
    seen_title_keys: Set[Tuple[str, str]],
    leaf_counts: Dict[str, int],
    out_f,
    is_encyclopedic: bool = False,
) -> Tuple[str, int, int, str]:
    t0 = time.time()
    sid = site["id"]
    countries = site.get("countries", [])
    candidate_lids = index.candidate_leaves_for_countries(countries)
    if not candidate_lids:
        return sid, 0, 0, "no_target_leaves"

    single_country_site = (not is_encyclopedic) and ("ALL_EAST" not in countries) and (len(countries) == 1)
    trust_tier = site.get("trustTier", "regional_strict")
    quota = int(site.get("quota", 180))
    max_sec = 105.0 if is_encyclopedic else 78.0

    session = requests.Session()
    urls = parse_sitemap_urls_fast(
        session,
        site["sitemap"],
        max_sub_sitemaps=10 if is_encyclopedic else 7,
        max_urls=5000 if is_encyclopedic else 3200,
    )
    if not urls:
        return sid, 0, 0, "no_sitemap_urls"

    clean_urls: List[str] = []
    local_seen: Set[str] = set()
    for u in urls:
        if u in local_seen or u in already_urls or H7.BAD_URL_RE.search(u):
            continue
        if u.rstrip("/").count("/") < 3:
            continue
        local_seen.add(u)
        clean_urls.append(u)

    if not clean_urls:
        return sid, 0, 0, "all_seen"

    with state_lock:
        snapshot_counts = dict(leaf_counts)

    scored: List[Tuple[int, int, str]] = []
    for idx_u, u in enumerate(clean_urls):
        sc, _ = index.score_url_for_leaves(u, candidate_lids, snapshot_counts)
        scored.append((sc, idx_u, u))
    scored.sort(key=lambda x: (-x[0], x[1]))

    # For encyclopedic/multi-country/lifestyle sites, ONLY fetch URLs that actually matched target Eastern keywords!
    if is_encyclopedic or trust_tier == "lifestyle_guarded" or "ALL_EAST" in countries:
        selected = [x[2] for x in scored if x[0] >= 4][: int(quota * 1.5)]
    else:
        # Take highest-scoring hyperregional matches first, plus a small sample of remaining site URLs
        hi = [x[2] for x in scored if x[0] >= 4]
        lo = [x[2] for x in scored if x[0] < 4]
        target_fetch = int(quota * 1.45)
        selected = hi[:target_fetch]
        if len(selected) < target_fetch and single_country_site:
            rem = target_fetch - len(selected)
            step = max(1, len(lo) // max(1, rem))
            selected.extend(lo[::step][:rem])

    if not selected:
        return sid, 0, 0, "no_matching_urls"

    kept = 0
    tried = 0
    consec_blocks = 0
    consec_misses = 0
    batch_lines: List[str] = []
    note = "ok"

    for u in selected:
        if kept >= quota:
            break
        if time.time() - t0 > max_sec:
            note = "time_cap"
            break
        tried += 1
        status, page_html, _ = safe_get(session, u, timeout=(4.0, 7.0), max_bytes=1_800_000)
        if status in (401, 403, 429, 503):
            consec_blocks += 1
            if consec_blocks >= 3:
                note = f"http_{status}"
                break
            continue
        if status != 200 or not page_html:
            continue
        consec_blocks = 0

        res = extract_and_validate_page(
            page_html=page_html,
            url=u,
            site_id=sid,
            trust_tier=trust_tier,
            candidate_lids=candidate_lids,
            single_country_site=single_country_site,
            index=index,
            is_encyclopedic=is_encyclopedic,
        )
        if not res:
            consec_misses += 1
            if consec_misses >= 35 and kept == 0:
                note = "no_recipe_match"
                break
            continue
        consec_misses = 0

        record, best_lid = res
        tkey = (best_lid, re.sub(r"[^a-z0-9]+", "", record["title"].lower()))
        with state_lock:
            if u in already_urls or tkey in seen_title_keys:
                continue
            already_urls.add(u)
            seen_title_keys.add(tkey)
            leaf_counts[best_lid] = leaf_counts.get(best_lid, 0) + 1

        batch_lines.append(json.dumps(record, ensure_ascii=False))
        kept += 1
        if len(batch_lines) >= 20:
            with write_lock:
                out_f.write("\n".join(batch_lines) + "\n")
                out_f.flush()
            batch_lines.clear()
        time.sleep(0.08)

    if batch_lines:
        with write_lock:
            out_f.write("\n".join(batch_lines) + "\n")
            out_f.flush()

    return sid, kept, tried, note


def parse_youtube_description_ingredients(desc: str) -> Tuple[List[str], str]:
    """Extract real ingredient lines & brief method from a YouTube chef's video description."""
    if not desc or len(desc) < 40:
        return [], ""
    lines = [ln.strip() for ln in desc.splitlines()]
    ings: List[str] = []
    in_ing_section = False
    method_lines: List[str] = []

    for ln in lines:
        low = ln.lower()
        if not ln:
            continue
        if any(bad in low for bad in ("http://", "https://", "instagram.com", "tiktok.com", "facebook.com", "subscribe", "affiliate", "amazon", "patreon", "merch", "music:", "timestamps", "chapters")):
            if in_ing_section and len(ings) >= 4:
                in_ing_section = False
            continue
        if re.match(r"^(?:ingredients?|what you need|for the \w+|you will need)\b", low):
            in_ing_section = True
            continue
        if re.match(r"^(?:instructions?|directions?|method|steps?|preparation|how to make)\b", low):
            in_ing_section = False
            continue
        if YT_ING_MEASURE_RE.match(ln):
            cleaned = re.sub(r"^[\s\-•*▪▫‣·]+", "", ln).strip()
            if 3 <= len(cleaned) <= 140:
                ings.append(cleaned)
        elif in_ing_section and len(ln) <= 90 and not ln.endswith("?") and len(ln.split()) <= 12:
            if re.match(r"^[\-•*▪▫‣·]", ln) or any(ch.isdigit() for ch in ln[:6]):
                cleaned = re.sub(r"^[\s\-•*▪▫‣·]+", "", ln).strip()
                if 3 <= len(cleaned) <= 140:
                    ings.append(cleaned)
        elif len(ln) > 35 and len(method_lines) < 6 and not ln.startswith("#"):
            method_lines.append(ln)

    return clean_ingredients(ings), " ".join(method_lines)[:1200]


def harvest_youtube_channels(
    channels: List[Dict[str, Any]],
    index: EastLeafIndex,
    already_urls: Set[str],
    seen_title_keys: Set[Tuple[str, str]],
    leaf_counts: Dict[str, int],
    out_f,
) -> int:
    session = requests.Session()
    kept_total = 0
    lines_out: List[str] = []

    for ch in channels:
        cid_yt = ch["channelId"]
        ch_id = ch["id"]
        countries = ch.get("countries", [])
        candidate_lids = index.candidate_leaves_for_countries(countries)
        if not candidate_lids:
            continue
        rss_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={cid_yt}"
        status, text, _ = safe_get(session, rss_url, headers=YT_HEADERS, timeout=(4.0, 8.0), max_bytes=1_500_000)
        if status != 200 or "<entry>" not in text:
            continue
        try:
            root = ET.fromstring(text.encode("utf-8", errors="ignore"))
        except Exception:
            continue
        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "media": "http://search.yahoo.com/mrss/",
            "yt": "http://www.youtube.com/xml/schemas/2015",
        }
        for entry in root.findall("atom:entry", ns):
            t_el = entry.find("atom:title", ns)
            vid_el = entry.find("yt:videoId", ns)
            desc_el = entry.find("media:group/media:description", ns)
            if t_el is None or vid_el is None or desc_el is None:
                continue
            vid_url = f"https://www.youtube.com/watch?v={vid_el.text.strip()}"
            if vid_url in already_urls:
                continue
            raw_title = t_el.text or ""
            title = clean_dish_title(raw_title)
            if not title:
                continue
            ings, inst = parse_youtube_description_ingredients(desc_el.text or "")
            if len(ings) < 4:
                continue

            best_lid, match_score, has_title_hit = index.match_recipe(
                title=title,
                url=vid_url,
                ingredients=ings,
                cuisine_hint=ch_id.replace("_", " "),
                keywords_hint=raw_title,
                meta_tags="youtube",
                candidate_lids=candidate_lids,
                single_country_site=(len(countries) == 1),
            )
            if not best_lid:
                continue
            leaf_info = index.leaves[best_lid]
            c_code = leaf_info["countryId"]
            if has_foreign_leak(title, c_code, has_title_hit):
                continue
            if (leaf_info.get("halalStrict") or is_muslim_leaf(best_lid, c_code)) and has_pork(title, ings):
                continue
            if (not has_title_hit) and A6.GENERIC_WESTERN_RE.match(title):
                continue

            tkey = (best_lid, re.sub(r"[^a-z0-9]+", "", title.lower()))
            with state_lock:
                if vid_url in already_urls or tkey in seen_title_keys:
                    continue
                already_urls.add(vid_url)
                seen_title_keys.add(tkey)
                leaf_counts[best_lid] = leaf_counts.get(best_lid, 0) + 1

            record = {
                "title": title,
                "ingredients": ings[:35],
                "instructions": inst,
                "cookMinutes": None,
                "cuisineHint": f"{leaf_info['name']}, {leaf_info['countryName']}",
                "categoryHint": "",
                "keywordsHint": ch_id,
                "metaTags": f"youtube, {ch_id}",
                "source": f"yt9_east_{ch_id}",
                "trustTier": "regional_strict",
                "requiresExplicitRegionMatch": False,
                "coversAll195Countries": False,
                "extractedVia": "youtube_rss",
                "targetCountries": [c_code],
                "targetRegions": [best_lid],
                "matchedLeaf": best_lid,
                "matchScore": match_score,
                "url": vid_url,
            }
            lines_out.append(json.dumps(record, ensure_ascii=False))
            kept_total += 1
        time.sleep(0.1)

    if lines_out:
        with write_lock:
            out_f.write("\n".join(lines_out) + "\n")
            out_f.flush()
    return kept_total


def harvest_wikibooks_east(
    categories: List[Dict[str, Any]],
    index: EastLeafIndex,
    already_urls: Set[str],
    seen_title_keys: Set[Tuple[str, str]],
    leaf_counts: Dict[str, int],
    out_f,
) -> int:
    endpoint = "https://en.wikibooks.org/w/api.php"
    session = requests.Session()
    seen_pages: Set[str] = set()
    lines_out: List[str] = []

    for cat_entry in categories:
        cat = cat_entry["category"]
        countries = cat_entry.get("countries", [])
        candidate_lids = index.candidate_leaves_for_countries(countries)
        if not candidate_lids:
            continue
        try:
            r = session.get(
                endpoint,
                params={"action": "query", "list": "categorymembers", "cmtitle": cat, "cmlimit": 200, "format": "json"},
                headers={"User-Agent": UA},
                timeout=(4.0, 8.0),
            )
            if r.status_code != 200:
                continue
            members = r.json().get("query", {}).get("categorymembers", [])
            titles = [m["title"] for m in members if m.get("title", "").startswith("Cookbook:") and m["title"] not in seen_pages][:90]
            for b in range(0, len(titles), 25):
                batch = titles[b : b + 25]
                seen_pages.update(batch)
                r2 = session.get(
                    endpoint,
                    params={"action": "query", "prop": "revisions", "rvprop": "content", "rvslots": "main", "titles": "|".join(batch), "format": "json"},
                    headers={"User-Agent": UA},
                    timeout=(4.0, 9.0),
                )
                if r2.status_code != 200:
                    continue
                for p in r2.json().get("query", {}).get("pages", {}).values():
                    pt = p.get("title", "")
                    url = f"https://en.wikibooks.org/wiki/{pt.replace(' ', '_')}"
                    if url in already_urls:
                        continue
                    revs = p.get("revisions") or []
                    if not revs:
                        continue
                    wtxt = revs[0].get("slots", {}).get("main", {}).get("*") or revs[0].get("*") or ""
                    parsed = H7.parse_wikibooks_wikitext(pt, wtxt)
                    if not parsed:
                        continue
                    raw_ings, inst = parsed
                    ings = clean_ingredients(raw_ings)
                    if len(ings) < 4:
                        continue
                    raw_ct = re.sub(r"\s*\([^)]*\)$", "", re.sub(r"^Cookbook:", "", pt).strip()).strip()
                    title = clean_dish_title(raw_ct)
                    if not title:
                        continue
                    cat_clean = cat.replace("Category:", "").replace(" recipes", "").strip()
                    best_lid, match_score, has_title_hit = index.match_recipe(
                        title=title,
                        url=url,
                        ingredients=ings,
                        cuisine_hint=cat_clean,
                        keywords_hint=cat_clean,
                        meta_tags=cat_clean,
                        candidate_lids=candidate_lids,
                        single_country_site=(len(countries) == 1),
                    )
                    if not best_lid:
                        continue
                    leaf_info = index.leaves[best_lid]
                    c_code = leaf_info["countryId"]
                    if has_foreign_leak(title, c_code, has_title_hit):
                        continue
                    if is_muslim_leaf(best_lid, c_code) and has_pork(title, ings):
                        continue

                    tkey = (best_lid, re.sub(r"[^a-z0-9]+", "", title.lower()))
                    with state_lock:
                        if url in already_urls or tkey in seen_title_keys:
                            continue
                        already_urls.add(url)
                        seen_title_keys.add(tkey)
                        leaf_counts[best_lid] = leaf_counts.get(best_lid, 0) + 1

                    record = {
                        "title": title,
                        "ingredients": ings[:35],
                        "instructions": inst,
                        "cookMinutes": None,
                        "cuisineHint": f"{leaf_info['name']}, {leaf_info['countryName']}, {cat_clean}",
                        "categoryHint": "",
                        "keywordsHint": cat_clean,
                        "metaTags": cat_clean,
                        "source": "wikibooks9_east",
                        "trustTier": "encyclopedic_country_tagged",
                        "requiresExplicitRegionMatch": False,
                        "coversAll195Countries": False,
                        "extractedVia": "mediawiki",
                        "targetCountries": [c_code],
                        "targetRegions": [best_lid],
                        "matchedLeaf": best_lid,
                        "matchScore": match_score,
                        "url": url,
                    }
                    lines_out.append(json.dumps(record, ensure_ascii=False))
                time.sleep(0.06)
        except Exception:
            continue

    if lines_out:
        with write_lock:
            out_f.write("\n".join(lines_out) + "\n")
            out_f.flush()
    return len(lines_out)


def gap_fill_leaf(
    lid: str,
    target_min: int,
    sites_for_leaf: List[Dict[str, Any]],
    index: EastLeafIndex,
    already_urls: Set[str],
    seen_title_keys: Set[Tuple[str, str]],
    leaf_counts: Dict[str, int],
    out_f,
) -> Tuple[str, int]:
    """Pass 2 surgical precision search via public WP REST API / site search for thin leaves."""
    leaf_info = index.leaves[lid]
    queries = index.leaf_search_queries.get(lid, [])[:14]
    if not queries:
        queries = [leaf_info["name"]] + leaf_info.get("iconicDishes", [])[:10]

    session = requests.Session()
    added = 0
    batch_lines: List[str] = []
    t0 = time.time()

    # Build ordered (site, query) pairs
    candidate_urls: List[Tuple[str, Dict[str, Any]]] = []
    seen_cand: Set[str] = set()

    for site in sites_for_leaf[:16]:
        if time.time() - t0 > 45.0:
            break
        base = site["baseUrl"].rstrip("/")
        host = urlparse(base).netloc
        for q in queries[:10]:
            if len(candidate_urls) >= 75:
                break
            if time.time() - t0 > 35.0:
                break
            q_clean = re.sub(r"\brecipes?\b", "", q, flags=re.I)
            q_clean = re.sub(r"[^A-Za-z0-9\s\-']", " ", q_clean).strip()
            q_clean = " ".join(q_clean.split()[:4])
            if len(q_clean) < 3:
                continue
            # Try public WordPress REST search first (fast, lightweight JSON!)
            wp_api = f"{base}/wp-json/wp/v2/posts?search={quote_plus(q_clean)}&per_page=6&_fields=link,title"
            st, txt, _ = safe_get(session, wp_api, timeout=(3.0, 5.0), max_bytes=250_000)
            if st == 200 and txt.startswith("["):
                try:
                    posts = json.loads(txt)
                    for p in posts:
                        link = p.get("link", "")
                        if link and link not in already_urls and link not in seen_cand and not H7.BAD_URL_RE.search(link):
                            seen_cand.add(link)
                            candidate_urls.append((link, site))
                except Exception:
                    pass
            elif st in (401, 403, 429):
                break
            else:
                # Fallback to standard public ?s= search page HTML links
                st2, html_s, _ = safe_get(session, f"{base}/?s={quote_plus(q_clean)}", timeout=(3.0, 5.0), max_bytes=350_000)
                if st2 == 200 and html_s:
                    for m_href in re.finditer(r'href=["\'](https?://' + re.escape(host) + r'/[^"\'#?]+)["\']', html_s, re.I):
                        link = m_href.group(1)
                        if link.rstrip("/").count("/") >= 3 and link not in already_urls and link not in seen_cand and not H7.BAD_URL_RE.search(link):
                            if not any(ext in link.lower() for ext in (".jpg", ".png", ".css", ".js", ".xml", "/wp-content/", "/wp-includes/", "/feed/")):
                                seen_cand.add(link)
                                candidate_urls.append((link, site))
                                if len(candidate_urls) >= 55:
                                    break
            time.sleep(0.05)

    # Fetch candidate recipe pages & strictly validate for this leaf
    for u, site in candidate_urls:
        with state_lock:
            if leaf_counts.get(lid, 0) >= target_min:
                break
        if time.time() - t0 > 55.0:
            break
        st, page_html, _ = safe_get(session, u, timeout=(4.0, 7.0), max_bytes=1_800_000)
        if st != 200 or not page_html:
            continue
        res = extract_and_validate_page(
            page_html=page_html,
            url=u,
            site_id=f"{site['id']}_gap",
            trust_tier=site.get("trustTier", "regional_strict"),
            candidate_lids=[lid],
            single_country_site=True,
            index=index,
            is_encyclopedic=False,
        )
        if not res:
            continue
        record, best_lid = res
        tkey = (best_lid, re.sub(r"[^a-z0-9]+", "", record["title"].lower()))
        with state_lock:
            if u in already_urls or tkey in seen_title_keys:
                continue
            already_urls.add(u)
            seen_title_keys.add(tkey)
            leaf_counts[best_lid] = leaf_counts.get(best_lid, 0) + 1
        batch_lines.append(json.dumps(record, ensure_ascii=False))
        added += 1
        time.sleep(0.07)

    if batch_lines:
        with write_lock:
            out_f.write("\n".join(batch_lines) + "\n")
            out_f.flush()
    return lid, added


def load_east_targets_from_files() -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    hier = json.loads(HIER_PATH.read_text(encoding="utf-8")) if HIER_PATH.exists() else None
    if TARGETS_PATH.exists():
        raw = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
        east = raw.get("east", [])
        if isinstance(east, dict):
            # Support dict keyed by leaf id
            east_list = []
            for k, v in east.items():
                item = dict(v) if isinstance(v, dict) else {"id": k}
                item.setdefault("id", k)
                east_list.append(item)
            return east_list, hier
        return list(east), hier
    raise FileNotFoundError(f"Waiting for {TARGETS_PATH} to be created by @geo-architect")


def self_test() -> None:
    """Quick self-test of title cleaner, pork guard, foreign leak guard, and YouTube parser."""
    cases = [
        ("Goya Champuru (ゴーヤーチャンプルー) Recipe | Just One Cookbook", "Goya Champuru"),
        ("Spicy Garlic Fried Shrimp (Kkanpung Saeu: 깐풍새우)", "Spicy Garlic Fried Shrimp"),
        ("10 Best Instant Pot Keto Chicken Recipes", None),
        ("Mom's Easy 15-Minute Air Fryer Dumplings", None),
        ("Authentic Mapo Tofu (麻婆豆腐)", "Mapo Tofu"),
        ("Adjarian Khachapuri - Cheese Bread Boat", "Adjarian Khachapuri"),
    ]
    for raw, exp in cases:
        got = clean_dish_title(raw)
        assert got == exp, f"Title clean mismatch for {raw!r}: got={got!r} exp={exp!r}"
    assert is_muslim_leaf("ir_gilan", "ir") and has_pork("Pork Khoresht", ["1 lb pork"])
    assert not is_muslim_leaf("jp_okinawa", "jp")
    assert has_foreign_leak("Italian Carbonara Pasta", "jp", False)
    assert not has_foreign_leak("Okinawa Soba", "jp", True)
    print("[SELF-TEST] All title, pork-guard, and foreign-leak checks PASSED!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="foodmap.lol V9 East Hyperregional Recipe Harvester")
    parser.add_argument("--self-test", action="store_true", help="Run unit self-tests and exit")
    parser.add_argument("--refine-existing", action="store_true", help="Re-filter existing scraped_v9_east.jsonl strictly, harvest newly unlocked sites, and gap-fill any leaves < gap-min")
    parser.add_argument("--rare-boost", action="store_true", help="Append recipes from newly discovered rare-leaf specialist sites (Macau, Tibet, Shanxi, Georgia, Mindanao, Southern Iran, Jeju, Tainan)")
    parser.add_argument("--workers", type=int, default=28, help="Concurrent site worker threads")
    parser.add_argument("--gap-min", type=int, default=22, help="Target minimum recipes per leaf for Pass 2 gap-fill")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    t_start = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    east_targets, hier = load_east_targets_from_files()
    index = EastLeafIndex(east_targets, hier)
    already_urls = load_already_seen_urls()
    seen_title_keys: Set[Tuple[str, str]] = set()
    leaf_counts: Dict[str, int] = {lid: 0 for lid in index.leaves}

    spec_sites = manifest.get("specialistSites", [])
    enc_sites = manifest.get("encyclopedicSites", [])
    yt_channels = manifest.get("youtubeChannels", [])
    wb_cats = manifest.get("wikibooksCategories", [])

    if args.rare_boost and OUT_JSONL.exists():
        print("=== RARE-BOOST MODE: Harvesting 14 rare-leaf specialist sites into scraped_v9_east.jsonl ===", flush=True)
        for ln in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            u = rec.get("url", "")
            lid = rec.get("matchedLeaf") or (rec.get("targetRegions") or [""])[0]
            if u:
                already_urls.add(u)
            if lid:
                leaf_counts[lid] = leaf_counts.get(lid, 0) + 1
                seen_title_keys.add((lid, re.sub(r"[^a-z0-9]+", "", rec.get("title", "").lower())))

        rare_ids = {
            "georgian_recipes", "macaneserecipes_org", "thehongkongcookery", "simplytibetan",
            "themalamarket", "bettysliu", "cookingandcooking", "stellanspice", "cafemaddy",
            "theodehlicious", "expphblog", "storminmykitchen", "foodiebaker", "eggwansfoododyssey",
        }
        rare_sites = [s for s in spec_sites if s["id"] in rare_ids]
        added_total = 0
        with open(OUT_JSONL, "a", encoding="utf-8") as out_f:
            with ThreadPoolExecutor(max_workers=14) as pool:
                rfuts = {
                    pool.submit(harvest_site, s, index, already_urls, seen_title_keys, leaf_counts, out_f, False): s["id"]
                    for s in rare_sites
                }
                for fut in as_completed(rfuts):
                    sid, kept, tried, note = fut.result()
                    added_total += kept
                    print(f"  [RARE] {sid:28s}: +{kept:4d} kept ({tried:4d} tried, {note}) | added={added_total:,}", flush=True)
        total_now = sum(leaf_counts.values())
        covered = sum(1 for c in leaf_counts.values() if c > 0)
        gte15 = sum(1 for c in leaf_counts.values() if c >= 15)
        gte20 = sum(1 for c in leaf_counts.values() if c >= 20)
        print(f"\n=== RARE-BOOST COMPLETE (+{added_total:,} -> {total_now:,} total) in {time.time() - t_start:.1f}s ===", flush=True)
        print(f"  Leaf coverage : {covered}/{len(leaf_counts)} (>0), {gte15}/{len(leaf_counts)} (>=15), {gte20}/{len(leaf_counts)} (>=20)", flush=True)
        for lid, c in sorted(leaf_counts.items(), key=lambda x: x[1])[:20]:
            print(f"    {lid:28s} ({index.leaves[lid]['name']:30s}): {c:4d}", flush=True)
        return

    if args.refine_existing and OUT_JSONL.exists():
        print("=== REFINE MODE: Re-filtering existing scraped_v9_east.jsonl with strict authenticity gates ===", flush=True)
        raw_lines = [ln for ln in OUT_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
        kept_records: List[Dict[str, Any]] = []
        dropped = collections.Counter()
        for ln in raw_lines:
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            src = rec.get("source", "")
            sid_guess = src.replace("web9_east_", "").replace("_gap", "")
            title = clean_dish_title(rec.get("title", ""), site_id=sid_guess)
            if not title:
                dropped["title"] += 1
                continue
            ings = clean_ingredients(rec.get("ingredients", []))
            if len(ings) < 4:
                dropped["ings"] += 1
                continue
            cids = rec.get("targetCountries") or []
            cand_lids = index.candidate_leaves_for_countries(cids) if cids else list(index.leaves.keys())
            best_lid, match_score, has_title_hit = index.match_recipe(
                title=title,
                url=rec.get("url", ""),
                ingredients=ings,
                cuisine_hint=rec.get("cuisineHint", ""),
                keywords_hint=rec.get("keywordsHint", ""),
                meta_tags=rec.get("metaTags", ""),
                candidate_lids=cand_lids,
                single_country_site=(len(cids) == 1),
            )
            if not best_lid:
                dropped["no_native_signal"] += 1
                continue
            leaf_info = index.leaves[best_lid]
            cid = leaf_info["countryId"]
            if has_foreign_leak(title, cid, has_title_hit):
                dropped["foreign_leak"] += 1
                continue
            if (leaf_info.get("halalStrict") or is_muslim_leaf(best_lid, cid)) and has_pork(title, ings):
                dropped["pork"] += 1
                continue
            if (not has_title_hit) and A6.GENERIC_WESTERN_RE.match(title):
                dropped["generic_western"] += 1
                continue
            u = rec.get("url", "")
            tkey = (best_lid, re.sub(r"[^a-z0-9]+", "", title.lower()))
            if tkey in seen_title_keys:
                dropped["dup"] += 1
                continue
            if u:
                already_urls.add(u)
            seen_title_keys.add(tkey)
            leaf_counts[best_lid] = leaf_counts.get(best_lid, 0) + 1
            rec["title"] = title
            rec["ingredients"] = ings
            rec["targetCountries"] = [cid]
            rec["targetRegions"] = [best_lid]
            rec["matchedLeaf"] = best_lid
            rec["matchScore"] = match_score
            kept_records.append(rec)

        print(f"  Kept {len(kept_records):,} / {len(raw_lines):,} strictly authentic records (dropped: {dict(dropped)})", flush=True)
        total = len(kept_records)
        src_totals: Dict[str, int] = collections.Counter({"refined_kept": total})

        with open(OUT_JSONL, "w", encoding="utf-8") as out_f:
            for rec in kept_records:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()

            # Harvest newly unlocked + boost specialist sites
            unlocked_ids = {
                "georgian_recipes", "xantilicious_goa", "ruchik_randhap_goa", "goan_food_recipes",
                "pups_with_chopsticks", "takes_two_eggs", "drive_me_hungry", "pickled_plum",
                "aaron_and_claire", "the_foodie_takes_flight", "casabaluarte_ph",
                "marions_kitchen", "everylittlecrumb", "simply_leb",
            }
            unlocked_sites = [s for s in spec_sites if s["id"] in unlocked_ids]
            print(f"\n--- Harvesting {len(unlocked_sites)} boost & unlocked sites ---", flush=True)
            with ThreadPoolExecutor(max_workers=14) as pool:
                ufuts = {
                    pool.submit(harvest_site, s, index, already_urls, seen_title_keys, leaf_counts, out_f, s["id"] == "marions_kitchen"): s["id"]
                    for s in unlocked_sites
                }
                for fut in as_completed(ufuts):
                    sid, kept, tried, note = fut.result()
                    total += kept
                    src_totals["unlocked"] += kept
                    print(f"  [BOST] {sid:28s}: {kept:4d} kept ({tried:4d} tried, {note}) | total={total:,}", flush=True)

            # Precision Gap-Fill for all leaves < gap-min (using crisp short native dish queries + Wikibooks search!)
            thin_leaves = [lid for lid, c in sorted(leaf_counts.items(), key=lambda x: x[1]) if c < args.gap_min]
            print(f"\n--- PASS 2: Precision Gap-Fill for {len(thin_leaves)} leaves (< {args.gap_min} recipes) ---", flush=True)
            if thin_leaves:
                all_searchable = spec_sites + enc_sites
                with ThreadPoolExecutor(max_workers=16) as pool:
                    gap_futs = {}
                    for lid in thin_leaves:
                        cid = index.leaves[lid]["countryId"]
                        matched_sites = [s for s in spec_sites if cid in s.get("countries", [])]
                        fallback_sites = [s for s in all_searchable if "ALL_EAST" in s.get("countries", [])]
                        sites_for_leaf = matched_sites + fallback_sites
                        gap_futs[pool.submit(
                            gap_fill_leaf, lid, args.gap_min, sites_for_leaf, index,
                            already_urls, seen_title_keys, leaf_counts, out_f
                        )] = lid
                    for fut in as_completed(gap_futs):
                        lid, added = fut.result()
                        if added > 0:
                            total += added
                            src_totals["gap_fill"] += added
                            print(f"  [GAP ] {lid:28s}: +{added:3d} -> now {leaf_counts[lid]:3d} | total={total:,}", flush=True)

        elapsed = time.time() - t_start
        covered = sum(1 for c in leaf_counts.values() if c > 0)
        gte15 = sum(1 for c in leaf_counts.values() if c >= 15)
        gte20 = sum(1 for c in leaf_counts.values() if c >= 20)
        print(f"\n=== V9 EAST REFINE + GAP-FILL COMPLETE in {elapsed:.1f}s ===", flush=True)
        print(f"  Total clean recipes   : {total:,} -> {OUT_JSONL}", flush=True)
        print(f"  Breakdown             : {dict(src_totals)}", flush=True)
        print(f"  Leaf coverage         : {covered}/{len(leaf_counts)} (>0), {gte15}/{len(leaf_counts)} (>=15), {gte20}/{len(leaf_counts)} (>=20)", flush=True)
        print("\n  Lowest 25 leaves:", flush=True)
        for lid, c in sorted(leaf_counts.items(), key=lambda x: x[1])[:25]:
            print(f"    {lid:28s} ({index.leaves[lid]['name']:30s}): {c:4d}", flush=True)
        return

    print(
        f"=== foodmap.lol V9 EAST Harvester ===\n"
        f"  Target Eastern leaves : {len(index.leaves)} across {len(index.all_east_countries)} countries\n"
        f"  Verified sources      : {len(spec_sites)} specialist + {len(enc_sites)} encyclopedic + "
        f"{len(yt_channels)} YouTube RSS + {len(wb_cats)} Wikibooks\n"
        f"  Skipping previously harvested URLs: {len(already_urls):,}",
        flush=True,
    )

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    src_totals: Dict[str, int] = collections.Counter()

    with open(OUT_JSONL, "w", encoding="utf-8") as out_f:
        # ---------------- PASS 1: Concurrent Sweep ----------------
        print("\n--- PASS 1: Concurrent Specialist + Encyclopedic + YouTube + Wikibooks Harvest ---", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {}
            for s in spec_sites:
                futs[pool.submit(harvest_site, s, index, already_urls, seen_title_keys, leaf_counts, out_f, False)] = ("spec", s["id"])
            for s in enc_sites:
                futs[pool.submit(harvest_site, s, index, already_urls, seen_title_keys, leaf_counts, out_f, True)] = ("enc", s["id"])
            yt_fut = pool.submit(harvest_youtube_channels, yt_channels, index, already_urls, seen_title_keys, leaf_counts, out_f)
            wb_fut = pool.submit(harvest_wikibooks_east, wb_cats, index, already_urls, seen_title_keys, leaf_counts, out_f)

            for fut in as_completed(futs):
                kind, sid = futs[fut]
                try:
                    sid, kept, tried, note = fut.result()
                except Exception as e:
                    print(f"  [ERR] {sid:28s}: {e}", flush=True)
                    continue
                total += kept
                src_totals[kind] += kept
                if kept > 0 or note not in ("no_target_leaves",):
                    print(f"  [{kind.upper():4s}] {sid:28s}: {kept:4d} kept ({tried:4d} tried, {note}) | total={total:,}", flush=True)

            yt_k = yt_fut.result()
            total += yt_k
            src_totals["youtube"] += yt_k
            print(f"  [YT  ] {len(yt_channels):2d} chef RSS feeds          : {yt_k:4d} kept | total={total:,}", flush=True)

            wb_k = wb_fut.result()
            total += wb_k
            src_totals["wikibooks"] += wb_k
            print(f"  [WB  ] {len(wb_cats):2d} Wikibooks categories    : {wb_k:4d} kept | total={total:,}", flush=True)

        # ---------------- PASS 2: Precision Gap-Fill for Thin Leaves ----------------
        thin_leaves = [lid for lid, c in sorted(leaf_counts.items(), key=lambda x: x[1]) if c < args.gap_min]
        print(
            f"\n--- PASS 2: Precision WP-REST Gap-Fill for {len(thin_leaves)} thin leaves (< {args.gap_min} recipes) ---",
            flush=True,
        )
        if thin_leaves:
            all_searchable = spec_sites + enc_sites
            with ThreadPoolExecutor(max_workers=14) as pool:
                gap_futs = {}
                for lid in thin_leaves:
                    cid = index.leaves[lid]["countryId"]
                    # Prioritize specialist sites covering this country, then pan-East/encyclopedic sites
                    matched_sites = [s for s in spec_sites if cid in s.get("countries", [])]
                    fallback_sites = [s for s in all_searchable if "ALL_EAST" in s.get("countries", [])]
                    sites_for_leaf = matched_sites + fallback_sites
                    gap_futs[pool.submit(
                        gap_fill_leaf, lid, args.gap_min, sites_for_leaf, index,
                        already_urls, seen_title_keys, leaf_counts, out_f
                    )] = lid
                for fut in as_completed(gap_futs):
                    lid, added = fut.result()
                    if added > 0:
                        total += added
                        src_totals["gap_fill"] += added
                        print(f"  [GAP ] {lid:28s}: +{added:3d} -> now {leaf_counts[lid]:3d} | total={total:,}", flush=True)

    # ---------------- FINAL SUMMARY ----------------
    elapsed = time.time() - t_start
    covered = sum(1 for c in leaf_counts.values() if c > 0)
    gte15 = sum(1 for c in leaf_counts.values() if c >= 15)
    gte25 = sum(1 for c in leaf_counts.values() if c >= 25)
    print(f"\n=== V9 EAST HARVEST COMPLETE in {elapsed:.1f}s ===", flush=True)
    print(f"  Total recipes written : {total:,} -> {OUT_JSONL}", flush=True)
    print(f"  Source breakdown      : {dict(src_totals)}", flush=True)
    print(f"  Leaf coverage         : {covered}/{len(leaf_counts)} (>0), {gte15}/{len(leaf_counts)} (>=15), {gte25}/{len(leaf_counts)} (>=25)", flush=True)
    print("\n  Lowest 20 leaves:", flush=True)
    for lid, c in sorted(leaf_counts.items(), key=lambda x: x[1])[:20]:
        print(f"    {lid:28s} ({index.leaves[lid]['name']:30s}): {c:4d}", flush=True)


if __name__ == "__main__":
    main()
