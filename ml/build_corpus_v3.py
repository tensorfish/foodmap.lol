"""
Stage 2 for FlavorNet-V3:
  Build the multilingual + web-scoured + corbt 44-region culinary corpus
  (~550k–700k real classified training recipes, ~18k–20k deduplicated world dishes
   strictly purged of non-dishes, across 44 sub-regions, 7 craft lanes, 4 courses).

Outputs (into ml/processed_v3/):
  - train_data_v3.npz (CSR 1024-d struct + int8 256-d UTF-8 multilingual char-hash + labels + idf + reg_specificity)
  - vocab_v3.json     (960 canonical multilingual ingredients + synonyms + craft/course/region metadata)
  - catalog_v3.json   (~18k–20k curated readable world dishes across all 44 sub-regions)
"""

from __future__ import annotations
import ast
import collections
import json
import math
import multiprocessing as mp
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import taxonomy as T
import build_corpus as BC
import build_corpus_v2 as BC2
import multilingual_vocab as MV

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw"
CORBT_DIR = RAW_DIR / "corbt"
RAW_V3 = BASE_DIR / "raw_v3"
HF_DIR = RAW_V3 / "hf"
WEB_DIR = RAW_V3 / "web"
OUT_DIR = BASE_DIR / "processed_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load REGIONS_44.json & Build 44-Region Sub-Regional Classifier
# ---------------------------------------------------------------------------

REG_META = json.loads((BASE_DIR / "REGIONS_44.json").read_text())
REGIONS: List[Dict] = REG_META["regions"]
MACRO_NAMES: List[str] = REG_META["macroRegions"]
REG_ID_TO_IDX: Dict[str, int] = {r["id"]: i for i, r in enumerate(REGIONS)}
REG_MACRO_IDX: List[int] = [MACRO_NAMES.index(r["macroRegion"]) for r in REGIONS]

# Compile per-region keyword regexes + signature ingredient sets
_REG_KW_PATS: List[re.Pattern] = []
_REG_SIG_INGS: List[Set[str]] = []
for _r in REGIONS:
    kws = []
    for kw in _r["multilingualKeywords"] + _r["iconicDishes"]:
        k = kw.strip().lower()
        if len(k) >= 3 or any(ord(c) > 127 for c in k):
            kws.append(re.escape(k))
    # Sort longest first so specific phrases match cleanly
    kws.sort(key=len, reverse=True)
    # Use word boundaries for Latin keywords, direct match for CJK/Devanagari/Hangul
    latin_kws = [k for k in kws if not any(ord(c) > 127 for c in k)]
    nonlatin_kws = [k for k in kws if any(ord(c) > 127 for c in k)]
    parts = []
    if latin_kws:
        parts.append(r"\b(?:" + "|".join(latin_kws) + r")\b")
    if nonlatin_kws:
        parts.append(r"(?:" + "|".join(nonlatin_kws) + r")")
    _REG_KW_PATS.append(re.compile("|".join(parts), re.IGNORECASE))
    _REG_SIG_INGS.append({MV.canonicalize_ingredient_v6(s) or s.lower() for s in _r["signatureIngredients"]})

# Broad country/macro-tag to candidate sub-region lists (disambiguated by signature ingredients!)
COUNTRY_TO_SUBREGIONS: Dict[str, List[int]] = {
    "indian": [0, 1, 2, 3],
    "india": [0, 1, 2, 3],
    "malaysian": [4, 5, 6, 7],
    "malaysia": [4, 5, 6, 7],
    "singaporean": [7, 4],
    "indonesian": [8],
    "indonesia": [8],
    "thai": [9, 10],
    "thailand": [9, 10],
    "vietnamese": [11, 12],
    "vietnam": [11, 12],
    "filipino": [13],
    "philippines": [13],
    "chinese": [14, 15, 16, 17, 18],
    "china": [14, 15, 16, 17, 18],
    "taiwanese": [18],
    "japanese": [19, 20, 21],
    "japan": [19, 20, 21],
    "korean": [22, 23],
    "korea": [22, 23],
    "italian": [24, 25],
    "italy": [24, 25],
    "french": [26, 27],
    "france": [26, 27],
    "spanish": [28, 29],
    "spain": [28, 29],
    "esp": [28, 29],
    "españa": [28, 29],
    "portuguese": [29, 28],
    "greek": [30],
    "greece": [30],
    "german": [31],
    "austrian": [31],
    "polish": [31],
    "swedish": [31],
    "nordic": [31],
    "hungarian": [31],
    "russian": [31],
    "ukrainian": [31],
    "swiss": [31],
    "dutch": [31],
    "croatian": [31],
    "british": [31],
    "irish": [31],
    "middle eastern": [32, 34, 33],
    "lebanese": [32],
    "syrian": [32],
    "israeli": [32],
    "egyptian": [32],
    "palestinian": [32],
    "jordanian": [32],
    "turkish": [33],
    "turkey": [33],
    "persian": [34],
    "iranian": [34],
    "iran": [34],
    "moroccan": [35],
    "morocco": [35],
    "tunisian": [35],
    "algerian": [35],
    "north african": [35],
    "west african": [36],
    "nigerian": [36],
    "ghanaian": [36],
    "senegalese": [36],
    "african": [36, 37, 35],
    "ethiopian": [37],
    "kenyan": [37],
    "east african": [37],
    "mexican": [38, 39],
    "mexico": [38, 39],
    "mex": [38, 39],
    "méxico": [38, 39],
    "peruvian": [40],
    "peru": [40],
    "per": [40],
    "perú": [40],
    "colombian": [40, 41],
    "col": [40, 41],
    "argentinian": [40],
    "arg": [40],
    "chilean": [40],
    "ecuadorian": [40],
    "latin american": [40, 41, 38],
    "caribbean": [41],
    "cuban": [41],
    "cub": [41],
    "jamaican": [41],
    "puerto rican": [41],
    "venezuelan": [41, 40],
    "brazilian": [40, 41],
    "cajun": [42],
    "creole": [42],
    "southern": [42],
    "soul food": [42],
    "bbq": [42],
    "american": [43, 42],
    "new england": [43],
    "canadian": [43],
}

# Explicit Indian sub-regional cuisine column mapping (Anupam007/indian-recipe-dataset!)
INDIAN_SUBCUISINE_MAP: Dict[str, int] = {
    "bengali": 2, "oriya": 2, "assamese": 2, "bihari": 2, "jharkhand": 2,
    "goan": 3, "konkan": 3, "maharashtrian": 3, "gujarati": 3, "parsi": 3, "malvani": 3, "sindhi": 3,
    "south indian": 1, "tamil": 1, "kerala": 1, "chettinad": 1, "andhra": 1, "karnataka": 1, "hyderabadi": 1, "udupi": 1, "malabar": 1, "mangalorean": 1, "coorg": 1, "kongunadu": 1,
    "north indian": 0, "punjabi": 0, "mughlai": 0, "awadhi": 0, "lucknowi": 0, "kashmiri": 0, "rajasthani": 0, "uttar pradesh": 0, "himachal": 0, "uttarakhand": 0, "haryanvi": 0,
}


def classify_region_44(
    title: str,
    raw_cuisine: str,
    ings: List[str],
    default_region_id: str = "",
) -> Optional[int]:
    """Classify any multilingual or English recipe into one of the 44 nuanced sub-regions."""
    text = f"{title} {raw_cuisine}".lower()
    ing_set = set(ings)

    # 1. Explicit Indian sub-cuisine check (highest precision for Anupam007 & Indian blogs!)
    rc_low = (raw_cuisine or "").lower()
    for key, ridx in INDIAN_SUBCUISINE_MAP.items():
        if key in rc_low:
            return ridx

    # 2. Score all 44 regions by multilingual title/cuisine keyword matches + signature ingredient overlap
    best_r = -1
    best_score = 0.0
    for ridx in range(44):
        kw_hits = len(_REG_KW_PATS[ridx].findall(text))
        sig_hits = len(ing_set & _REG_SIG_INGS[ridx])
        if kw_hits == 0 and sig_hits < 3:
            continue
        sc = kw_hits * 4.2 + sig_hits * 0.95
        # Boost slightly if default_region_id matches
        if default_region_id and REGIONS[ridx]["id"] == default_region_id:
            sc += 2.2
        if sc > best_score:
            best_score = sc
            best_r = ridx

    if best_r >= 0 and best_score >= 4.0:
        return best_r

    # 3. Country/macro cuisine disambiguation using signature ingredients
    if rc_low:
        cleaned_rc = re.split(r"(?:text:|note:|this answer|the recipe)", rc_low)[0]
        parts = [p.strip() for p in re.split(r"[,/|;]+", cleaned_rc) if p.strip()]
        # Prefer non-American heritage tag if multi-labeled ("American, Italian")
        cand_subregs: List[int] = []
        for p in parts:
            if p in ("american", "usa") and len(parts) > 1:
                continue
            for ck, sub_list in COUNTRY_TO_SUBREGIONS.items():
                if ck == p or (len(ck) >= 4 and ck in p):
                    cand_subregs.extend(sub_list)
                    break
        if not cand_subregs and ("american" in cleaned_rc):
            cand_subregs = [43, 42]
        if cand_subregs:
            # Disambiguate among candidate sub-regions by signature ingredients + keywords!
            uniq_cands = list(dict.fromkeys(cand_subregs))
            best_c = uniq_cands[0]
            best_cs = -1.0
            for c_idx in uniq_cands:
                cs = len(ing_set & _REG_SIG_INGS[c_idx]) * 1.2 + len(_REG_KW_PATS[c_idx].findall(text)) * 3.0
                if default_region_id and REGIONS[c_idx]["id"] == default_region_id:
                    cs += 1.5
                if cs > best_cs:
                    best_cs = cs
                    best_c = c_idx
            return best_c

    # 4. Default blog region hint if provided
    if default_region_id and default_region_id in REG_ID_TO_IDX:
        return REG_ID_TO_IDX[default_region_id]

    # 5. Pure pantry signature fallback (strict >= 3 signature hits!)
    if best_r >= 0 and best_score >= 2.85:
        return best_r
    return None


def is_readable_latin_title(title: str) -> bool:
    """Return True if title is readable Latin script (for browser catalog display)."""
    if not title or len(title) < 4 or len(title) > 54:
        return False
    # Reject CJK / Cyrillic / Arabic / Hangul / Devanagari in display titles (kept in training set!)
    non_latin = sum(1 for ch in title if ord(ch) > 0x024F and ch not in "–—’‘'\"&®™·°")
    return non_latin == 0


def clean_display_title(raw: str) -> str:
    s = BC.clean_title(raw)
    if not s:
        return ""
    s = re.sub(r"\s*Recipe\s*$", "", s, flags=re.I).strip()
    s = re.sub(r"\s+", " ", s).strip(" ,.-:;|/")
    return s


# ---------------------------------------------------------------------------
# 2. Iconic Sub-Regional Anchors (covering ALL 44 regions cleanly!)
# ---------------------------------------------------------------------------

EXTRA_REGIONAL_ANCHORS: List[Dict] = [
    # South Asia (4)
    {"name": "Butter Chicken", "reg": "north_indian", "ings": ["chicken", "butter", "heavy cream", "tomato", "garam masala", "ginger", "garlic", "yogurt", "fenugreek", "kashmiri chili"], "techs": ["marinate", "sear", "simmer"], "cook": 45, "blurb": "Tandoor-charred chicken simmered in a velvety spiced tomato, butter, and fenugreek gravy."},
    {"name": "Tandoori Chicken", "reg": "north_indian", "ings": ["chicken", "yogurt", "garam masala", "kashmiri chili", "ginger", "garlic", "lemon", "cumin", "coriander spice", "ghee"], "techs": ["marinate", "grill", "smoke"], "cook": 25, "blurb": "Yogurt and Kashmiri chili marinated chicken blistered smoky over glowing charcoal."},
    {"name": "Chicken Tikka", "reg": "north_indian", "ings": ["chicken", "yogurt", "garam masala", "kashmiri chili", "ginger", "garlic", "lemon", "fenugreek", "ghee", "cumin"], "techs": ["marinate", "grill", "smoke"], "cook": 20, "blurb": "Spiced yogurt-marinated chicken morsels threaded onto skewers and charred golden."},
    {"name": "Kadai Chicken", "reg": "north_indian", "ings": ["chicken", "tomato", "bell pepper", "onion", "coriander spice", "dried chili", "garam masala", "ginger", "garlic", "fenugreek"], "techs": ["stir_fry", "sear", "temper"], "cook": 25, "blurb": "Wok-seared North Indian chicken tossed with crushed coriander, peppers, and bright tomato."},
    {"name": "Masala Dosa", "reg": "south_indian", "ings": ["rice", "urad dal", "potato", "onion", "curry leaf", "mustard seed", "turmeric", "green chili", "ginger", "coconut"], "techs": ["ferment", "sear"], "cook": 30, "blurb": "Fermented rice-and-lentil crepe griddled lacy crisp around spiced mustard-seed potato."},
    {"name": "Kerala Fish Moilee", "reg": "south_indian", "ings": ["white fish", "coconut milk", "curry leaf", "ginger", "garlic", "shallot", "turmeric", "green chili", "coconut oil", "tomato"], "techs": ["simmer", "temper"], "cook": 25, "blurb": "Delicate coastal fish poached in fragrant Kerala coconut milk with curry leaves and ginger."},
    {"name": "Chettinad Chicken Curry", "reg": "south_indian", "ings": ["chicken", "black pepper", "curry leaf", "fennel seed", "star anise", "coconut", "shallot", "tomato", "garlic", "ginger", "dried chili"], "techs": ["temper", "simmer"], "cook": 45, "blurb": "Fiery Tamil peppercorn and star-anise chicken simmered with toasted coconut and curry leaves."},
    {"name": "Shorshe Ilish", "reg": "bengali", "ings": ["white fish", "mustard seed", "mustard oil", "turmeric", "green chili", "nigella seed"], "techs": ["simmer", "steam"], "cook": 25, "blurb": "Iconic Bengali river fish simmered in pungent ground mustard paste, green chili, and mustard oil."},
    {"name": "Kosha Mangsho", "reg": "bengali", "ings": ["lamb", "mustard oil", "onion", "yogurt", "ginger", "garlic", "garam masala", "bay leaf", "cardamom", "cinnamon", "kashmiri chili"], "techs": ["braise", "slow_simmer"], "cook": 90, "blurb": "Slow-caramelized Kolkata goat curry braised in pungent mustard oil, yogurt, and warm spices."},
    {"name": "Chingri Malai Curry", "reg": "bengali", "ings": ["shrimp", "coconut milk", "mustard oil", "onion", "ginger", "turmeric", "green chili", "cardamom", "cinnamon", "bay leaf", "ghee"], "techs": ["sear", "simmer"], "cook": 30, "blurb": "Plump prawns bathed in silky sweet Bengali coconut milk perfumed with green cardamom."},
    {"name": "Pork Vindaloo", "reg": "goan_west", "ings": ["pork", "coconut vinegar", "kashmiri chili", "garlic", "ginger", "cinnamon", "cloves", "cumin", "tamarind", "onion", "palm sugar"], "techs": ["marinate", "braise", "slow_simmer"], "cook": 75, "blurb": "Fiery, tangy Goan pork braised in palm vinegar, Kashmiri chilies, garlic, and warm spices."},
    {"name": "Goan Fish Curry", "reg": "goan_west", "ings": ["white fish", "coconut", "kokum", "kashmiri chili", "tamarind", "coriander spice", "turmeric", "onion", "garlic", "green chili"], "techs": ["simmer"], "cook": 30, "blurb": "Vibrant crimson coconut fish curry soured with coastal kokum and aromatic red chilies."},
    {"name": "Chicken Xacuti", "reg": "goan_west", "ings": ["chicken", "coconut", "poppy seed", "dried chili", "coriander spice", "star anise", "fennel seed", "tamarind", "onion", "garlic"], "techs": ["temper", "simmer"], "cook": 50, "blurb": "Complex Goan roasted-coconut and toasted poppy-seed curry layered with star anise and chili."},

    # Malay & SEA (10)
    {"name": "Penang Asam Laksa", "reg": "penang_nyonya", "ings": ["rice noodle", "white fish", "tamarind", "belacan", "laksa leaf", "torch ginger", "lemongrass", "galangal", "pineapple", "cucumber", "mint", "bird eye chili"], "techs": ["simmer", "boil"], "cook": 45, "blurb": "Tangy, electric Penang mackerel-and-tamarind broth crowned with laksa leaf and torch ginger."},
    {"name": "Penang Char Kway Teow", "reg": "penang_nyonya", "ings": ["rice noodle", "shrimp", "chinese sausage", "egg", "bean sprout", "soy sauce", "dark soy sauce", "garlic", "chive", "chili paste"], "techs": ["stir_fry", "sear"], "cook": 15, "blurb": "Smoky wok-hei flat rice noodles seared fast with prawns, lap cheong, bean sprouts, and dark soy."},
    {"name": "Ayam Pongteh", "reg": "penang_nyonya", "ings": ["chicken", "fermented bean paste", "shiitake", "potato", "shallot", "garlic", "dark soy sauce", "palm sugar"], "techs": ["braise", "slow_simmer"], "cook": 50, "blurb": "Savory Peranakan chicken and potato braised gently in fermented soybean paste and palm sugar."},
    {"name": "Ayam Buah Keluak", "reg": "penang_nyonya", "ings": ["chicken", "buah keluak", "candlenut", "lemongrass", "galangal", "belacan", "tamarind", "shallot", "turmeric", "dried chili"], "techs": ["braise", "slow_simmer"], "cook": 75, "blurb": "Earthy, smoky Nyonya heirloom chicken stewed with black keluak nuts and fragrant rempah."},
    {"name": "Nyonya Curry Kapitan", "reg": "penang_nyonya", "ings": ["chicken", "coconut milk", "candlenut", "lemongrass", "galangal", "belacan", "kaffir lime leaf", "turmeric", "shallot", "lime", "dried chili"], "techs": ["sear", "simmer"], "cook": 45, "blurb": "Rich, aromatic Penang Peranakan chicken curry thickened with candlenuts, lime leaf, and coconut."},
    {"name": "Nasi Kerabu", "reg": "kelantan_malay", "ings": ["rice", "coconut", "lemongrass", "galangal", "fish sauce", "laksa leaf", "torch ginger", "bean sprout", "cucumber", "lime", "kerisik", "bird eye chili"], "techs": ["steam", "raw_toss"], "cook": 45, "blurb": "Kelantan blue-herb rice served with fresh ulam herbs, toasted coconut serunding, and budu."},
    {"name": "Ayam Percik", "reg": "kelantan_malay", "ings": ["chicken", "coconut milk", "lemongrass", "galangal", "shallot", "ginger", "garlic", "tamarind", "palm sugar", "dried chili"], "techs": ["marinate", "grill", "glaze"], "cook": 40, "blurb": "East Coast Malay charcoal-grilled chicken basted repeatedly in spiced, smoky coconut percik sauce."},
    {"name": "Kelantan Beef Rendang", "reg": "kelantan_malay", "ings": ["beef", "coconut milk", "kerisik", "lemongrass", "galangal", "turmeric leaf", "kaffir lime leaf", "shallot", "dried chili", "palm sugar"], "techs": ["braise", "slow_simmer", "reduce"], "cook": 120, "blurb": "Velvety, caramelized East Coast beef slow-braised in coconut milk, toasted kerisik, and turmeric leaf."},
    {"name": "Sarawak Laksa", "reg": "sarawak_borneo", "ings": ["rice noodle", "shrimp", "chicken", "coconut milk", "belacan", "lemongrass", "galangal", "coriander spice", "cumin", "egg", "bean sprout", "lime", "cilantro"], "techs": ["simmer", "boil"], "cook": 45, "blurb": "Kuching's beloved spiced prawn-and-coconut broth over vermicelli with shredded chicken and lime."},
    {"name": "Kolo Mee", "reg": "sarawak_borneo", "ings": ["egg noodle", "ground pork", "pork", "shallot", "garlic", "soy sauce", "rice vinegar", "scallion", "lard"], "techs": ["boil", "sear"], "cook": 15, "blurb": "Springy Kuching curly noodles tossed in fragrant fried shallot oil, vinegar, and savory pork."},
    {"name": "Manok Pansoh", "reg": "sarawak_borneo", "ings": ["chicken", "lemongrass", "ginger", "galangal", "garlic", "tapioca starch", "shallot", "torch ginger"], "techs": ["steam", "slow_simmer"], "cook": 60, "blurb": "Iban bamboo-cooked chicken steamed in its own fragrant broth with lemongrass and young ginger."},
    {"name": "Hainanese Chicken Rice", "reg": "singapore_hawker", "ings": ["chicken", "jasmine rice", "ginger", "garlic", "scallion", "pandan", "sesame oil", "soy sauce", "bird eye chili", "lime", "cucumber"], "techs": ["poach", "steam"], "cook": 50, "blurb": "Silky poached chicken served over aromatic pandan-ginger chicken rice with fiery chili-lime dip."},
    {"name": "Singapore Chili Crab", "reg": "singapore_hawker", "ings": ["crab", "tomato sauce", "chili paste", "egg", "garlic", "ginger", "shallot", "fermented bean paste", "rice vinegar", "sugar", "scallion"], "techs": ["stir_fry", "simmer", "glaze"], "cook": 35, "blurb": "Sweet, fiery, velvety egg-ribbon tomato chili gravy coating wok-seared mud crab."},
    {"name": "Bak Kut Teh", "reg": "singapore_hawker", "ings": ["pork rib", "garlic", "white pepper", "soy sauce", "dark soy sauce", "star anise", "cinnamon", "cloves"], "techs": ["simmer", "slow_simmer"], "cook": 75, "blurb": "Peppery Teochew pork rib broth infused with whole roasted garlic bulbs and warm spices."},
    {"name": "Nasi Lemak", "reg": "singapore_hawker", "ings": ["jasmine rice", "coconut milk", "pandan", "dried anchovy", "peanut", "egg", "cucumber", "belacan", "shallot", "dried chili", "tamarind"], "techs": ["steam", "simmer"], "cook": 45, "blurb": "Pandan-scented coconut rice plated with sweet-fiery sambal, crisp ikan bilis, peanuts, and egg."},
    {"name": "Rendang Padang", "reg": "indonesian", "ings": ["beef", "coconut milk", "lemongrass", "galangal", "turmeric leaf", "kaffir lime leaf", "candlenut", "shallot", "garlic", "dried chili", "ginger"], "techs": ["braise", "slow_simmer", "reduce"], "cook": 150, "blurb": "Deeply caramelized Minangkabau beef simmered dry in spiced coconut milk and aromatic leaves."},
    {"name": "Gado-Gado", "reg": "indonesian", "ings": ["peanut", "tofu", "tempeh", "egg", "cabbage", "green bean", "bean sprout", "kecap manis", "tamarind", "palm sugar", "lime", "garlic"], "techs": ["boil", "raw_toss"], "cook": 30, "blurb": "Blanched vegetables, crisp tofu, and tempeh cloaked in velvety toasted peanut-tamarind dressing."},
    {"name": "Nasi Goreng", "reg": "indonesian", "ings": ["rice", "kecap manis", "belacan", "shallot", "garlic", "bird eye chili", "egg", "chicken", "scallion", "cucumber"], "techs": ["stir_fry", "sear"], "cook": 20, "blurb": "Smoky Indonesian sweet-soy fried rice spiked with toasted shrimp paste and crowned with fried egg."},
    {"name": "Pad Thai", "reg": "central_thai", "ings": ["rice noodle", "shrimp", "tamarind", "fish sauce", "palm sugar", "egg", "peanut", "bean sprout", "lime", "scallion"], "techs": ["stir_fry", "glaze"], "cook": 25, "blurb": "Wok-tossed Bangkok rice noodles glazed in tangy tamarind, fish sauce, crushed peanuts, and lime."},
    {"name": "Thai Green Curry Chicken", "reg": "central_thai", "ings": ["chicken", "coconut milk", "green curry paste", "fish sauce", "palm sugar", "thai basil", "kaffir lime leaf", "bamboo shoot", "eggplant", "lime"], "techs": ["simmer", "temper"], "cook": 30, "blurb": "Velvety coconut milk simmered with vibrant green chili paste, chicken, and sweet Thai basil."},
    {"name": "Khao Soi", "reg": "northern_isan_thai", "ings": ["egg noodle", "chicken", "coconut milk", "red curry paste", "curry powder", "turmeric", "shallot", "lime", "fish sauce", "cilantro", "chili oil"], "techs": ["simmer", "deep_fry"], "cook": 45, "blurb": "Chiang Mai golden coconut curry noodle soup crowned with crackling fried noodles and lime."},
    {"name": "Som Tum", "reg": "northern_isan_thai", "ings": ["green mango", "lime", "fish sauce", "palm sugar", "bird eye chili", "garlic", "peanut", "tomato", "green bean", "dried shrimp"], "techs": ["raw_toss"], "cook": 15, "blurb": "Mortar-pounded Isan green papaya salad pulsing with lime, fiery bird's eye chili, and peanuts."},
    {"name": "Pho Bo", "reg": "northern_vietnamese", "ings": ["rice noodle", "beef", "beef stock", "star anise", "cinnamon", "ginger", "onion", "fish sauce", "lime", "scallion", "cilantro"], "techs": ["simmer", "smoke", "boil"], "cook": 90, "blurb": "Clear Hanoi star-anise and charred-ginger beef broth ladled over silky rice noodles."},
    {"name": "Bun Cha Hanoi", "reg": "northern_vietnamese", "ings": ["pork belly", "ground pork", "rice noodle", "fish sauce", "lime", "sugar", "garlic", "mint", "cilantro", "bird eye chili"], "techs": ["marinate", "grill", "smoke"], "cook": 35, "blurb": "Charcoal-grilled caramelized pork patties and belly dipped in bright nuoc cham with cold noodles."},
    {"name": "Bun Bo Hue", "reg": "southern_vietnamese", "ings": ["rice noodle", "beef", "pork", "lemongrass", "shrimp paste", "chili oil", "fish sauce", "achiote paste", "lime", "thai basil", "bean sprout"], "techs": ["simmer", "slow_simmer"], "cook": 100, "blurb": "Fiery lemongrass-and-shrimp-paste central Vietnamese beef noodle soup with vibrant chili oil."},
    {"name": "Banh Mi", "reg": "southern_vietnamese", "ings": ["bread", "pork", "carrot", "daikon", "cucumber", "cilantro", "jalapeno", "mayonnaise", "soy sauce", "rice vinegar"], "techs": ["bake", "pickle", "grill"], "cook": 25, "blurb": "Crackling Saigon baguette layered with savory grilled pork, tangy pickled daikon, and herbs."},
    {"name": "Chicken Adobo", "reg": "filipino", "ings": ["chicken", "soy sauce", "vinegar", "garlic", "bay leaf", "black pepper", "brown sugar"], "techs": ["braise", "simmer", "glaze"], "cook": 45, "blurb": "Savory-tangy Filipino chicken braised tender in cane vinegar, soy sauce, crushed garlic, and bay."},
    {"name": "Pork Sinigang", "reg": "filipino", "ings": ["pork belly", "tamarind", "tomato", "onion", "daikon", "green bean", "water spinach", "fish sauce", "green chili"], "techs": ["simmer"], "cook": 60, "blurb": "Bright, comforting Filipino sour tamarind pork broth brimming with tender radish and greens."},

    # East Asia (10)
    {"name": "Mapo Tofu", "reg": "sichuan", "ings": ["silken tofu", "ground pork", "doubanjiang", "sichuan peppercorn", "chili oil", "fermented black bean", "garlic", "ginger", "scallion", "shaoxing wine"], "techs": ["stir_fry", "simmer", "ferment"], "cook": 25, "blurb": "Silken tofu quivering in a fiery, numbing Chengdu chili-bean sauce with fragrant scallions."},
    {"name": "Kung Pao Chicken", "reg": "sichuan", "ings": ["chicken", "peanut", "dried chili", "sichuan peppercorn", "soy sauce", "black vinegar", "shaoxing wine", "garlic", "ginger", "scallion", "cornstarch"], "techs": ["velvet", "stir_fry", "glaze"], "cook": 25, "blurb": "Velveted chicken wok-seared with roasted peanuts, blistered chilies, and tangy black vinegar."},
    {"name": "Dan Dan Noodles", "reg": "sichuan", "ings": ["egg noodle", "ground pork", "tahini", "chili oil", "sichuan peppercorn", "soy sauce", "black vinegar", "pickled mustard greens", "garlic", "scallion"], "techs": ["boil", "stir_fry", "emulsify"], "cook": 25, "blurb": "Chewy Sichuan noodles tossed in creamy sesame paste, fiery chili oil, crisp pork, and ya cai."},
    {"name": "Chinese Curry Chicken", "reg": "cantonese", "ings": ["chicken", "curry powder", "soy sauce", "shaoxing wine", "coconut milk", "chicken stock", "ginger", "garlic", "onion", "potato", "scallion"], "techs": ["sear", "simmer"], "cook": 35, "blurb": "Hong Kong-style tender chicken and potatoes simmered in a velvety golden curry gravy."},
    {"name": "Char Siu", "reg": "cantonese", "ings": ["pork", "hoisin sauce", "soy sauce", "dark soy sauce", "shaoxing wine", "honey", "five spice", "garlic", "fermented tofu"], "techs": ["marinate", "roast", "glaze"], "cook": 55, "blurb": "Cantonese honey-lacquered barbecue pork roasted smoky at the edges with five-spice and hoisin."},
    {"name": "Cantonese Steamed Fish", "reg": "cantonese", "ings": ["white fish", "ginger", "scallion", "soy sauce", "shaoxing wine", "sesame oil", "cilantro", "sugar"], "techs": ["steam"], "cook": 20, "blurb": "Delicate whole fish steamed silky and finished with sizzling oil over ginger, scallion, and sweet soy."},
    {"name": "Red-Braised Pork Belly", "reg": "jiangnan_shanghai", "ings": ["pork belly", "shaoxing wine", "soy sauce", "dark soy sauce", "sugar", "star anise", "cinnamon", "ginger", "scallion"], "techs": ["braise", "glaze", "slow_simmer"], "cook": 90, "blurb": "Glossy Shanghai hong shao rou lacquered in caramelized sugar, Shaoxing wine, and star anise."},
    {"name": "Scallion Oil Noodles", "reg": "jiangnan_shanghai", "ings": ["egg noodle", "scallion", "soy sauce", "dark soy sauce", "sugar", "vegetable oil"], "techs": ["boil", "sear", "glaze"], "cook": 20, "blurb": "Springy Shanghai wheat noodles slicked in deeply caramelized scallion oil and double soy."},
    {"name": "Peking Duck", "reg": "northern_chinese", "ings": ["duck", "hoisin sauce", "five spice", "soy sauce", "shaoxing wine", "honey", "scallion", "cucumber", "flour"], "techs": ["marinate", "roast", "glaze"], "cook": 120, "blurb": "Glass-crisp Beijing roast duck carved into thin pancakes with sweet bean sauce and scallions."},
    {"name": "Biang Biang Noodles", "reg": "northern_chinese", "ings": ["flour", "chili oil", "black vinegar", "soy sauce", "garlic", "scallion", "bok choy", "dried chili", "cumin"], "techs": ["boil", "sear"], "cook": 30, "blurb": "Hand-pulled Xi'an belt noodles doused with sizzling garlic, chili flakes, and black vinegar."},
    {"name": "Three Cup Chicken", "reg": "taiwanese", "ings": ["chicken", "sesame oil", "soy sauce", "shaoxing wine", "ginger", "garlic", "thai basil", "sugar", "dried chili"], "techs": ["sear", "braise", "glaze"], "cook": 35, "blurb": "Taiwanese braised chicken lacquered in toasted sesame oil, rice wine, soy, and sweet basil."},
    {"name": "Taiwanese Beef Noodle Soup", "reg": "taiwanese", "ings": ["beef", "egg noodle", "doubanjiang", "soy sauce", "shaoxing wine", "star anise", "cinnamon", "ginger", "garlic", "tomato", "bok choy", "scallion"], "techs": ["braise", "simmer", "boil"], "cook": 120, "blurb": "Deeply aromatic Taipei spiced beef shank broth over chewy noodles and tender bok choy."},
    {"name": "Chicken Katsu Curry", "reg": "kanto_japanese", "ings": ["chicken", "panko", "curry roux", "onion", "carrot", "potato", "short-grain rice", "egg", "flour", "ginger"], "techs": ["deep_fry", "simmer"], "cook": 45, "blurb": "Crisp panko-breaded chicken cutlet ladled with silky, warmly spiced Tokyo curry gravy."},
    {"name": "Oyakodon", "reg": "kanto_japanese", "ings": ["chicken", "egg", "dashi", "soy sauce", "mirin", "onion", "short-grain rice", "scallion"], "techs": ["simmer", "poach"], "cook": 20, "blurb": "Tender chicken folded into softly set dashi-soy eggs over steaming short-grain rice."},
    {"name": "Osaka Okonomiyaki", "reg": "kansai_japanese", "ings": ["cabbage", "pork belly", "flour", "dashi", "egg", "tonkatsu sauce", "mayonnaise", "katsuobushi", "scallion", "pickled ginger"], "techs": ["sear"], "cook": 25, "blurb": "Savory Osaka cabbage pancake griddled crisp with pork belly, smoky bonito, and tangy glaze."},
    {"name": "Takoyaki", "reg": "kansai_japanese", "ings": ["octopus", "flour", "dashi", "egg", "scallion", "pickled ginger", "tonkatsu sauce", "mayonnaise", "katsuobushi", "nori"], "techs": ["sear"], "cook": 25, "blurb": "Crisp-shelled Osaka octopus spheres molten inside and crowned with dancing bonito flakes."},
    {"name": "Tonkotsu Ramen", "reg": "kyushu_hokkaido", "ings": ["ramen noodle", "pork belly", "soy sauce", "garlic", "ginger", "scallion", "egg", "sesame oil", "mirin", "nori"], "techs": ["simmer", "braise", "boil"], "cook": 120, "blurb": "Rich, milky Hakata pork broth cradling springy noodles, braised chashu, and soft-yolk egg."},
    {"name": "Sapporo Miso Ramen", "reg": "kyushu_hokkaido", "ings": ["ramen noodle", "miso", "ground pork", "butter", "corn", "garlic", "ginger", "scallion", "bean sprout", "sesame oil", "chicken stock"], "techs": ["stir_fry", "simmer", "boil"], "cook": 35, "blurb": "Hearty Hokkaido toasted-miso noodle broth topped with sweet corn, charred pork, and melting butter."},
    {"name": "Bibimbap", "reg": "seoul_korean", "ings": ["short-grain rice", "beef", "gochujang", "egg", "spinach", "carrot", "mushroom", "bean sprout", "sesame oil", "garlic", "soy sauce"], "techs": ["sear", "stir_fry"], "cook": 40, "blurb": "Warm rice crowned with seasoned greens, seared beef, fried egg, and fiery gochujang."},
    {"name": "Dwaeji Bulgogi", "reg": "seoul_korean", "ings": ["pork", "gochujang", "gochugaru", "soy sauce", "garlic", "ginger", "sesame oil", "asian pear", "scallion", "sugar"], "techs": ["marinate", "grill", "stir_fry"], "cook": 30, "blurb": "Fiery-sweet gochujang marinated pork charred crisp over high heat for lettuce wraps."},
    {"name": "Bossam Pork Wraps", "reg": "jeolla_busan_korean", "ings": ["pork belly", "napa cabbage", "kimchi", "garlic", "ginger", "doenjang", "scallion", "gochujang", "sesame oil"], "techs": ["braise", "fold"], "cook": 90, "blurb": "Meltingly tender braised pork belly wrapped in crisp cabbage leaves with aged kimchi."},
    {"name": "Haemul Pajeon", "reg": "jeolla_busan_korean", "ings": ["shrimp", "calamari", "scallion", "flour", "egg", "soy sauce", "rice vinegar", "gochugaru", "sesame seed"], "techs": ["sear"], "cook": 20, "blurb": "Crisp Busan coastal seafood and scallion pancake dipped in tangy chili-soy vinegar."},

    # Europe (8)
    {"name": "Cacio e Pepe", "reg": "northern_central_italian", "ings": ["pasta", "pecorino", "black pepper", "butter"], "techs": ["boil", "emulsify"], "cook": 20, "blurb": "Roman pasta glazed in a silky emulsion of aged pecorino and toasted cracked black pepper."},
    {"name": "Tiramisu", "reg": "northern_central_italian", "ings": ["mascarpone", "ladyfinger", "coffee", "egg yolk", "sugar", "cocoa", "marsala"], "techs": ["whip"], "cook": 30, "blurb": "Espresso-soaked ladyfingers layered under cloud-light Venetian mascarpone cream and cocoa."},
    {"name": "Eggplant Parmigiana", "reg": "southern_italian", "ings": ["eggplant", "tomato sauce", "mozzarella", "parmesan", "basil", "garlic", "olive oil", "breadcrumbs"], "techs": ["sear", "bake"], "cook": 55, "blurb": "Silky roasted Sicilian eggplant layered in bubbling basil tomato sauce and melted mozzarella."},
    {"name": "Pasta alla Norma", "reg": "southern_italian", "ings": ["pasta", "eggplant", "tomato", "ricotta", "basil", "garlic", "olive oil", "red pepper flakes"], "techs": ["boil", "sear", "simmer"], "cook": 35, "blurb": "Catania pasta tossed with golden fried eggplant, sweet tomato, fresh basil, and salted ricotta."},
    {"name": "Coq au Vin", "reg": "northern_french", "ings": ["chicken", "red wine", "bacon", "mushroom", "shallot", "butter", "garlic", "thyme", "bay leaf", "carrot"], "techs": ["sear", "braise", "reduce"], "cook": 85, "blurb": "Chicken slow-braised in Burgundy red wine with smoky lardons, mushrooms, and pearl shallots."},
    {"name": "Chicken Fricassee", "reg": "northern_french", "ings": ["chicken", "butter", "heavy cream", "white wine", "mushroom", "shallot", "garlic", "thyme", "chicken stock", "flour"], "techs": ["sear", "braise", "reduce"], "cook": 55, "blurb": "Golden-seared chicken gently braised in white wine, mushrooms, thyme, and velvety cream."},
    {"name": "Croissant", "reg": "northern_french", "ings": ["flour", "butter", "milk", "yeast", "sugar", "egg"], "techs": ["bake", "fold"], "cook": 120, "blurb": "Shatteringly flaky laminated pastry folded around cool cultured butter until golden."},
    {"name": "Bouillabaisse", "reg": "provencal_french", "ings": ["white fish", "mussel", "shrimp", "saffron", "fennel", "tomato", "garlic", "olive oil", "orange", "thyme", "white wine"], "techs": ["simmer"], "cook": 50, "blurb": "Marseille's saffron-and-fennel coastal fish stew fragrant with orange zest and garlic rouille."},
    {"name": "Ratatouille", "reg": "provencal_french", "ings": ["eggplant", "zucchini", "bell pepper", "tomato", "onion", "garlic", "olive oil", "thyme", "basil", "herbes de provence"], "techs": ["roast", "bake"], "cook": 55, "blurb": "Sun-drenched Provençal summer vegetables slow-roasted in olive oil, garlic, and fragrant herbs."},
    {"name": "Basque Burnt Cheesecake", "reg": "basque_northern_spanish", "ings": ["cream cheese", "heavy cream", "sugar", "egg", "flour", "vanilla"], "techs": ["bake"], "cook": 50, "blurb": "San Sebastián high-heat baked cheesecake with a deeply caramelized crust and custardy center."},
    {"name": "Paella Valenciana", "reg": "andalusian_spanish", "ings": ["bomba rice", "chicken", "saffron", "smoked paprika", "olive oil", "tomato", "garlic", "green bean", "white bean", "rosemary"], "techs": ["sear", "simmer"], "cook": 50, "blurb": "Saffron-stained rice simmered in a wide pan to a crisp socarrat crust with paprika and herbs."},
    {"name": "Moussaka", "reg": "greek_aegean", "ings": ["eggplant", "ground beef", "tomato", "onion", "cinnamon", "olive oil", "butter", "milk", "flour", "parmesan", "egg"], "techs": ["roast", "bake"], "cook": 85, "blurb": "Layers of roasted eggplant and cinnamon-spiced ragu baked under golden nutmeg bechamel."},
    {"name": "Linzer Tarts", "reg": "central_nordic_europe", "ings": ["flour", "almond", "butter", "sugar", "egg yolk", "cinnamon", "cloves", "raspberry", "lemon"], "techs": ["bake"], "cook": 45, "blurb": "Austrian spiced hazelnut-almond shortcrust pastry latticed over bright raspberry jam."},
    {"name": "Wiener Schnitzel", "reg": "central_nordic_europe", "ings": ["pork", "flour", "egg", "breadcrumbs", "butter", "lemon", "parsley"], "techs": ["deep_fry", "sear"], "cook": 20, "blurb": "Paper-thin Viennese breaded cutlet pan-fried in butter until puffed, lacy, and crisp with lemon."},

    # MENA & Africa (6)
    {"name": "Chicken Shawarma", "reg": "levantine", "ings": ["chicken", "yogurt", "lemon", "garlic", "cumin", "coriander spice", "turmeric", "paprika", "pita", "tahini"], "techs": ["marinate", "roast", "grill"], "cook": 45, "blurb": "Warmly spiced, charred chicken shaved thin into pillowy flatbread with garlicky tahini."},
    {"name": "Shakshuka", "reg": "levantine", "ings": ["egg", "tomato", "bell pepper", "onion", "garlic", "cumin", "paprika", "olive oil", "cilantro", "feta"], "techs": ["simmer", "poach"], "cook": 30, "blurb": "Runny eggs poached directly in a bubbling spiced tomato and roasted red pepper skillet."},
    {"name": "Adana Kebab", "reg": "anatolian_turkish", "ings": ["lamb", "aleppo pepper", "paprika", "garlic", "onion", "sumac", "parsley", "pita"], "techs": ["grill", "smoke"], "cook": 25, "blurb": "Hand-minced spiced Anatolian lamb charred over coals on flat skewers with sumac onion."},
    {"name": "Iskender Kebab", "reg": "anatolian_turkish", "ings": ["lamb", "tomato sauce", "butter", "yogurt", "pita", "paprika", "oregano", "garlic"], "techs": ["grill", "roast"], "cook": 40, "blurb": "Sliced charred lamb over warm pita drenched in spiced tomato sauce, sizzling butter, and yogurt."},
    {"name": "Ghormeh Sabzi", "reg": "persian", "ings": ["lamb", "parsley", "cilantro", "fenugreek", "scallion", "kidney bean", "dried lime", "turmeric", "onion", "basmati rice"], "techs": ["sear", "braise", "slow_simmer"], "cook": 110, "blurb": "Iran's cherished slow-simmered herb stew brightened with tart pierced dried limes and kidney beans."},
    {"name": "Fesenjan", "reg": "persian", "ings": ["chicken", "walnut", "pomegranate molasses", "onion", "turmeric", "cinnamon", "saffron", "sugar", "basmati rice"], "techs": ["simmer", "slow_simmer", "reduce"], "cook": 90, "blurb": "Velvety Persian sweet-and-sour chicken braised in toasted ground walnuts and pomegranate molasses."},
    {"name": "Moroccan Chicken Tagine", "reg": "maghrebi", "ings": ["chicken", "preserved lemon", "olive", "onion", "garlic", "ginger", "saffron", "turmeric", "cumin", "cinnamon", "cilantro", "olive oil"], "techs": ["braise", "slow_simmer"], "cook": 70, "blurb": "Tender chicken braised slow with saffron, preserved lemon, green olives, and warm spice."},
    {"name": "Jollof Rice", "reg": "west_african", "ings": ["rice", "tomato", "bell pepper", "tomato paste", "onion", "habanero", "ginger", "garlic", "thyme", "curry powder", "bay leaf", "chicken stock"], "techs": ["simmer", "steam"], "cook": 55, "blurb": "Smoky West African party rice simmered in vibrant roasted tomato, red pepper, and Scotch bonnet."},
    {"name": "Egusi Stew", "reg": "west_african", "ings": ["egusi", "palm oil", "spinach", "tomato", "onion", "habanero", "dried shrimp", "beef", "garlic", "ginger"], "techs": ["simmer", "braise"], "cook": 50, "blurb": "Rich Nigerian toasted melon-seed stew simmered in red palm oil, greens, and smoky spices."},
    {"name": "Doro Wat", "reg": "ethiopian_east_african", "ings": ["chicken", "berbere", "ghee", "red onion", "garlic", "ginger", "egg", "cardamom", "lemon"], "techs": ["braise", "slow_simmer"], "cook": 95, "blurb": "Deeply caramelized Ethiopian spiced red onion and berbere chicken stew with simmered eggs."},

    # Americas (6)
    {"name": "Chicken Mole Poblano", "reg": "oaxacan_mexican", "ings": ["chicken", "ancho chili", "guajillo chili", "chocolate", "tomato", "almond", "sesame seed", "cinnamon", "garlic", "onion", "chicken stock"], "techs": ["roast", "simmer", "slow_simmer"], "cook": 90, "blurb": "Tender chicken cloaked in velvety Oaxacan dark chili, toasted nut, spice, and cacao sauce."},
    {"name": "Tacos al Pastor", "reg": "oaxacan_mexican", "ings": ["pork", "corn tortilla", "guajillo chili", "achiote paste", "pineapple", "cilantro", "onion", "lime", "garlic", "vinegar"], "techs": ["marinate", "grill", "smoke"], "cook": 40, "blurb": "Spit-charred achiote chili pork sliced onto warm corn tortillas with sweet pineapple and lime."},
    {"name": "Cochinita Pibil", "reg": "northern_yucatecan_mexican", "ings": ["pork", "achiote paste", "orange", "lime", "garlic", "cumin", "oregano", "red onion", "habanero", "corn tortilla"], "techs": ["marinate", "braise", "roast"], "cook": 150, "blurb": "Yucatecan citrus-and-achiote pork slow-roasted tender and topped with pickled red onions."},
    {"name": "Birria Tacos", "reg": "northern_yucatecan_mexican", "ings": ["beef", "guajillo chili", "ancho chili", "tomato", "garlic", "onion", "cinnamon", "oregano", "cumin", "corn tortilla", "oaxaca cheese", "cilantro", "lime"], "techs": ["braise", "sear", "slow_simmer"], "cook": 140, "blurb": "Jalisco spiced chili-braised beef tucked into consomme-dipped crisp griddled tacos."},
    {"name": "Peruvian Ceviche", "reg": "peruvian_andean", "ings": ["white fish", "lime", "red onion", "cilantro", "aji amarillo", "sweet potato", "corn", "garlic"], "techs": ["pickle", "raw_toss"], "cook": 20, "blurb": "Chilled ocean fish cured bright in tiger's milk lime, aji chili, red onion, and sweet corn."},
    {"name": "Lomo Saltado", "reg": "peruvian_andean", "ings": ["beef", "soy sauce", "wine vinegar", "tomato", "red onion", "aji amarillo", "potato", "cilantro", "garlic", "rice"], "techs": ["stir_fry", "sear", "deep_fry"], "cook": 25, "blurb": "Peruvian high-flame wok-seared beef with soy, vinegar, tomatoes, cilantro, and crisp fries."},
    {"name": "Ropa Vieja", "reg": "caribbean_cuban", "ings": ["beef", "bell pepper", "tomato sauce", "onion", "garlic", "olive", "cumin", "oregano", "white wine", "bay leaf"], "techs": ["braise", "slow_simmer"], "cook": 120, "blurb": "Cuban shredded flank steak braised tender in fragrant sofrito, roasted peppers, and olives."},
    {"name": "Jamaican Jerk Chicken", "reg": "caribbean_cuban", "ings": ["chicken", "allspice", "habanero", "scallion", "thyme", "garlic", "ginger", "brown sugar", "soy sauce", "lime", "cinnamon"], "techs": ["marinate", "grill", "smoke"], "cook": 45, "blurb": "Fiery allspice, thyme, and Scotch bonnet marinated chicken charred smoky over open fire."},
    {"name": "Chicken and Andouille Gumbo", "reg": "cajun_southern", "ings": ["chicken", "andouille", "flour", "vegetable oil", "onion", "celery", "bell pepper", "garlic", "chicken stock", "rice", "thyme", "cayenne pepper"], "techs": ["simmer", "braise", "reduce"], "cook": 95, "blurb": "Deep chocolate-roux Louisiana stew simmered with smoky andouille, chicken, and the holy trinity."},
    {"name": "New England Clam Chowder", "reg": "classic_american", "ings": ["clam", "bacon", "potato", "heavy cream", "onion", "celery", "butter", "flour", "thyme", "bay leaf"], "techs": ["simmer"], "cook": 40, "blurb": "Velvety coastal cream chowder rich with sweet clams, smoky bacon, tender potatoes, and thyme."},
]


# ---------------------------------------------------------------------------
# 3. Multilingual & Web Dataset Loaders
# ---------------------------------------------------------------------------

def load_multilingual_and_web_records() -> List[Dict]:
    recs: List[Dict] = []

    # A) Regional JSON-LD blogs (ml/raw_v3/web/*.jsonl)
    n_web = 0
    for jf in sorted(WEB_DIR.glob("*.jsonl")):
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
                    "title": title,
                    "raw_ings": ings[:24],
                    "instructions": d.get("instructions") or "",
                    "description": d.get("description") or "",
                    "raw_cuisine": f"{d.get('cuisine','')} {d.get('category','')}",
                    "default_region": d.get("default_region") or "",
                    "total_time": d.get("totalTime") or "",
                    "popularity": 4.8,  # ultra-high-craft curated regional blog JSON-LD!
                    "source": f"web_{d.get('source','')}",
                })
                n_web += 1
    print(f"  Loaded regional JSON-LD blogs: {n_web:,} recipes")

    # B) TheMealDB
    tmdb_p = WEB_DIR / "themealdb.json"
    if tmdb_p.exists():
        items = json.loads(tmdb_p.read_text())
        for m in items:
            recs.append({
                "title": m["title"],
                "raw_ings": m["ingredients"][:22],
                "instructions": m.get("instructions", ""),
                "description": "",
                "raw_cuisine": f"{m.get('area','')} {m.get('category','')} {m.get('tags','')}",
                "default_region": "",
                "total_time": "",
                "popularity": 4.5,
                "source": "themealdb",
            })
        print(f"  Loaded TheMealDB open API:     {len(items):,} recipes")

    # C) Indian Sub-Regional (Anupam007 — explicit sub-regional Cuisine!)
    p_ind = HF_DIR / "indian_anupam.csv"
    if p_ind.exists():
        n0 = len(recs)
        df = pd.read_csv(p_ind, low_memory=False)
        for row in df.itertuples(index=False):
            t = str(getattr(row, "TranslatedRecipeName", "") or "").strip()
            ing_s = str(getattr(row, "TranslatedIngredients", "") or "")
            if not t or not ing_s:
                continue
            raw_ings = [x.strip() for x in ing_s.split(",") if x.strip()]
            if len(raw_ings) < 3:
                continue
            cuis = str(getattr(row, "Cuisine", "") or "")
            mins = str(getattr(row, "TotalTimeInMins", "") or "")
            recs.append({
                "title": t,
                "raw_ings": raw_ings[:24],
                "instructions": str(getattr(row, "TranslatedInstructions", "") or "")[:1000],
                "description": "",
                "raw_cuisine": cuis,
                "default_region": "north_indian",
                "total_time": f"{mins} mins" if mins.isdigit() else "",
                "popularity": 3.8,
                "source": "indian_anupam",
            })
        print(f"  Loaded indian_anupam.csv:      {len(recs)-n0:,} sub-regional Indian recipes")

    # D) Malay (resepichenom.com)
    p_my = HF_DIR / "malay_chenom.json"
    if p_my.exists():
        n0 = len(recs)
        try:
            items = json.loads(p_my.read_text(encoding="utf-8"))
            for m in items:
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
                    "title": t,
                    "raw_ings": [str(x) for x in raw_ings[:24]],
                    "instructions": str(steps)[:1000],
                    "description": "",
                    "raw_cuisine": "Malaysian Malay",
                    "default_region": "kelantan_malay",
                    "total_time": str(m.get("Masa Memasak") or ""),
                    "popularity": 4.4,
                    "source": "malay_chenom",
                })
        except Exception as e:
            print("  [WARN] malay_chenom parse:", e)
        print(f"  Loaded malay_chenom.json:      {len(recs)-n0:,} authentic Malay recipes")

    # E) Indonesian (LorthGyu structured JSONL)
    p_id = HF_DIR / "indo_lorthgyu.jsonl"
    if p_id.exists():
        n0 = len(recs)
        with open(p_id, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    ings = d.get("ingredients")
                    if isinstance(ings, str):
                        ings = ast.literal_eval(ings)
                    steps = d.get("steps") or ""
                    if isinstance(steps, str) and steps.startswith("["):
                        steps = " ".join(ast.literal_eval(steps))
                    if d.get("name") and isinstance(ings, list) and len(ings) >= 3:
                        recs.append({
                            "title": str(d["name"]),
                            "raw_ings": [str(x) for x in ings[:24]],
                            "instructions": str(steps)[:1000],
                            "description": "",
                            "raw_cuisine": f"Indonesian {d.get('region','')} {d.get('category','')}",
                            "default_region": "indonesian",
                            "total_time": f"{d.get('time_minutes','')} mins",
                            "popularity": 4.4,
                            "source": "indo_lorthgyu",
                        })
                except Exception:
                    continue
        print(f"  Loaded indo_lorthgyu.jsonl:    {len(recs)-n0:,} structured Indonesian recipes")

    # F) Chinese (XiaChuFang streamed JSONL — native Chinese training superpower!)
    p_zh = HF_DIR / "xiachufang_slice.jsonl"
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
                            "title": t,
                            "raw_ings": [str(x) for x in ings[:20]],
                            "instructions": str(instr)[:800],
                            "description": "",
                            "raw_cuisine": "Chinese",
                            "default_region": "",
                            "total_time": "",
                            "popularity": 2.0,
                            "source": "xiachufang_zh",
                        })
                except Exception:
                    continue
        print(f"  Loaded xiachufang_slice.jsonl: {len(recs)-n0:,} native Chinese recipes")

    # G) Japanese (recipe_jap.csv)
    p_ja = HF_DIR / "japanese_xia.csv"
    if p_ja.exists():
        n0 = len(recs)
        try:
            df = pd.read_csv(p_ja, low_memory=False)
            for row in df.itertuples(index=False):
                t = str(row[0] or "").strip()
                ing_s = str(row[1] or "")
                raw_ings = [x.strip() for x in re.split(r"[、,\n]+", ing_s) if x.strip()]
                if t and len(raw_ings) >= 3:
                    recs.append({
                        "title": t,
                        "raw_ings": raw_ings[:20],
                        "instructions": str(row[2] or "")[:800],
                        "description": "",
                        "raw_cuisine": "Japanese",
                        "default_region": "kanto_japanese",
                        "total_time": str(row[3] or ""),
                        "popularity": 2.0,
                        "source": "japanese_ja",
                    })
        except Exception as e:
            print("  [WARN] japanese_xia parse:", e)
        print(f"  Loaded japanese_xia.csv:       {len(recs)-n0:,} native Japanese recipes")

    # H) Italian (GialloZafferano italian_recipes.csv)
    p_it = HF_DIR / "italian_kanu.csv"
    if p_it.exists():
        n0 = len(recs)
        try:
            df = pd.read_csv(p_it, low_memory=False)
            for row in df.itertuples(index=False):
                t = str(getattr(row, "Nome", "") or "").strip()
                cat = str(getattr(row, "Categoria", "") or "")
                ing_raw = str(getattr(row, "Ingredienti", "") or "")
                try:
                    pairs = ast.literal_eval(ing_raw)
                    raw_ings = [str(p[0]) for p in pairs if isinstance(p, (list, tuple)) and p]
                except Exception:
                    continue
                if t and len(raw_ings) >= 3:
                    recs.append({
                        "title": t,
                        "raw_ings": raw_ings[:22],
                        "instructions": str(getattr(row, "Steps", "") or "")[:800],
                        "description": "",
                        "raw_cuisine": f"Italian {cat}",
                        "default_region": "northern_central_italian",
                        "total_time": "",
                        "popularity": 3.6,
                        "source": "italian_it",
                    })
        except Exception as e:
            print("  [WARN] italian_kanu parse:", e)
        print(f"  Loaded italian_kanu.csv:       {len(recs)-n0:,} native Italian recipes")

    # I) Spanish & Latin American (RecetasDeLaAbuela — explicit Pais!)
    p_es = HF_DIR / "spanish_abuela.csv"
    if p_es.exists():
        n0 = len(recs)
        try:
            df = pd.read_csv(p_es, usecols=["Nombre", "Ingredientes", "Pasos", "Pais", "Duracion", "Categoria"], low_memory=False)
            for row in df.itertuples(index=False):
                t = str(row.Nombre or "").strip()
                ing_s = str(row.Ingredientes or "")
                raw_ings = [x.strip() for x in re.split(r"[,;\n]+", ing_s) if x.strip()]
                if not t or len(raw_ings) < 3:
                    continue
                pais = str(row.Pais or "").strip()
                cat = str(row.Categoria or "").strip()
                recs.append({
                    "title": t,
                    "raw_ings": raw_ings[:22],
                    "instructions": str(row.Pasos or "")[:800],
                    "description": "",
                    "raw_cuisine": f"{pais} {cat}",
                    "default_region": "andalusian_spanish" if not pais or pais.lower() == "nan" else "",
                    "total_time": str(row.Duracion or ""),
                    "popularity": 3.4 if pais.upper() in ("PER", "MEX", "CUB", "ESP", "COL") else 2.6,
                    "source": "spanish_es",
                })
        except Exception as e:
            print("  [WARN] spanish_abuela parse:", e)
        print(f"  Loaded spanish_abuela.csv:     {len(recs)-n0:,} Spanish & Latin recipes")

    # J) French Chef (METRO-France)
    p_fr = HF_DIR / "french_metro.json"
    if p_fr.exists():
        n0 = len(recs)
        try:
            items = json.loads(p_fr.read_text(encoding="utf-8"))
            for m in items:
                t = str(m.get("title") or "").strip()
                raw_ings = []
                for blk in (m.get("ingredients") or []):
                    if isinstance(blk, str):
                        raw_ings.append(blk)
                    elif isinstance(blk, dict):
                        if blk.get("name"):
                            raw_ings.append(str(blk["name"]))
                        for sub in (blk.get("items") or []):
                            raw_ings.append(str(sub.get("name") if isinstance(sub, dict) else sub))
                if t and len(raw_ings) >= 3:
                    cat = m.get("category") or {}
                    cat_s = cat.get("en", "") if isinstance(cat, dict) else str(cat)
                    recs.append({
                        "title": t,
                        "raw_ings": raw_ings[:22],
                        "instructions": str(m.get("intro") or "")[:600],
                        "description": "",
                        "raw_cuisine": f"French {cat_s}",
                        "default_region": "northern_french",
                        "total_time": "",
                        "popularity": 4.0,
                        "source": "french_fr",
                    })
        except Exception as e:
            print("  [WARN] french_metro parse:", e)
        print(f"  Loaded french_metro.json:      {len(recs)-n0:,} French chef recipes")

    # K) Turkish (turkish-recipes-175K validation slice)
    p_tr = HF_DIR / "turkish_val.jsonl"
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
                            "title": t,
                            "raw_ings": [str(x) for x in ings[:22]],
                            "instructions": str(d.get("instructions") or "")[:800],
                            "description": "",
                            "raw_cuisine": f"Turkish {d.get('category','')}",
                            "default_region": "anatolian_turkish",
                            "total_time": "",
                            "popularity": 3.4,
                            "source": "turkish_tr",
                        })
                except Exception:
                    continue
        print(f"  Loaded turkish_val.jsonl:      {len(recs)-n0:,} native Turkish recipes")

    return recs


def parse_corbt_batch_v3(texts: List[str]) -> List[Tuple]:
    """Worker function: parse corbt/all-recipes strings into 44-region V3 compact tuples."""
    out: List[Tuple] = []
    for txt in texts:
        if not txt or len(txt) < 60:
            continue
        ing_pos = txt.find("\nIngredients:\n")
        if ing_pos < 4 or ing_pos > 90:
            continue
        raw_title = txt[:ing_pos].strip()
        title = clean_display_title(raw_title)
        if len(title) < 4 or len(title) > 60 or BC.JUNK_TITLE_RE.search(title):
            continue

        dir_pos = txt.find("\nDirections:\n", ing_pos + 14)
        if dir_pos < 0:
            ing_block = txt[ing_pos + 14 :]
            instr = ""
        else:
            ing_block = txt[ing_pos + 14 : dir_pos]
            instr = txt[dir_pos + 13 : dir_pos + 700]

        raw_ings = [ln[2:].strip() if ln.startswith("- ") else ln.strip() for ln in ing_block.splitlines() if ln.strip()]
        if len(raw_ings) < 3 or len(raw_ings) > 28:
            continue

        ings: List[str] = []
        seen: Set[str] = set()
        has_spam_ing = False
        for ri in raw_ings[:22]:
            if not has_spam_ing and BC2.CATALOG_SPAM_ING_RE.search(ri):
                has_spam_ing = True
            ci = MV.canonicalize_ingredient_v6(ri)
            if ci and ci not in seen:
                seen.add(ci)
                ings.append(ci)
        if len(ings) < 3 or MV.is_non_dish(title, ings):
            continue

        reg_idx = classify_region_44(title, "", ings)
        if reg_idx is None:
            continue

        techs = T.extract_techniques(title, instr, ings)
        textures = T.extract_textures(title, instr, ings)
        fmt_idx, base_idx = T.classify_format_and_base(title, ings, techs)
        course_idx, craft_idx = MV.classify_course_and_craft(title, ings, techs, fmt_idx, base_idx)
        flavor = T.compute_sensory_profile(ings, techs)
        cook_mins = BC.parse_cook_minutes("", instr)
        veg = T.is_vegetarian_dish(title, ings)

        is_cat_clean = (
            not has_spam_ing
            and not BC2.CATALOG_SPAM_TITLE_RE.search(raw_title)
            and not BC2.CATALOG_SPAM_TITLE_RE.search(title)
            and not BC2.POSSESSIVE_RE.search(title)
            and is_readable_latin_title(title)
            and 2 <= len(title.split()) <= 6
            and not re.search(r"[:;/\\()\[\]\"0-9]", title)
            and 4 <= len(ings) <= 14
        )
        pop = 1.15 + (0.5 if 6 <= len(ings) <= 11 else 0.0) + (0.4 if 2 <= len(title.split()) <= 4 else 0.0)
        out.append((
            title, BC.norm_title_key(title), reg_idx, ings, techs, textures,
            fmt_idx, base_idx, course_idx, craft_idx, flavor, cook_mins, veg, is_cat_clean, pop,
        ))
    return out


def stream_corbt_v3(n_workers: int = 8) -> List[Tuple]:
    shards = sorted(CORBT_DIR.glob("train_*.parquet"))
    if not shards:
        return []
    print(f"  Streaming {len(shards)} corbt/all-recipes shards into 44 regions across {n_workers} workers ...")

    def batch_iter():
        for spath in shards:
            pf = pq.ParquetFile(spath)
            for batch in pf.iter_batches(batch_size=8192, columns=["input"]):
                yield batch.column(0).to_pylist()

    all_rows: List[Tuple] = []
    reg_seen = [0] * 44
    PER_REG_CAP = 32_000
    raw_batches = 0
    t0 = time.time()

    with mp.Pool(processes=n_workers) as pool:
        for res in pool.imap_unordered(parse_corbt_batch_v3, batch_iter(), chunksize=2):
            raw_batches += 1
            for row in res:
                ri = row[2]
                if reg_seen[ri] < PER_REG_CAP:
                    all_rows.append(row)
                    reg_seen[ri] += 1
            if raw_batches % 75 == 0:
                print(f"    processed ~{raw_batches * 8192:,} corbt rows -> kept {len(all_rows):,} ({time.time()-t0:.1f}s)")
    print(f"  Finished corbt stream: {len(all_rows):,} 44-region classified recipes ({time.time()-t0:.1f}s)")
    return all_rows


def main() -> None:
    t_start = time.time()
    print("=== Step 1: Loading NEW Multilingual HF Datasets + Regional JSON-LD Blogs + Existing 5 Datasets ===")
    multi_raw = load_multilingual_and_web_records()
    existing_raw = BC.load_all_raw_recipes()
    for r in existing_raw:
        r["default_region"] = ""

    all_curated_raw = multi_raw + existing_raw
    print(f"  Total non-corbt raw recipes to classify: {len(all_curated_raw):,}")

    # Parse all curated + multilingual + web records
    curated_parsed: List[Tuple] = []
    for rec in all_curated_raw:
        raw_t = rec["title"]
        is_non_latin = any(ord(c) > 0x024F for c in raw_t)
        title = raw_t.strip() if is_non_latin else clean_display_title(raw_t)
        if len(title) < 2 or len(title) > 72:
            continue
        if not is_non_latin and BC.JUNK_TITLE_RE.search(title):
            continue

        ings: List[str] = []
        seen: Set[str] = set()
        has_spam_ing = False
        for ri in rec["raw_ings"]:
            if not has_spam_ing and BC2.CATALOG_SPAM_ING_RE.search(str(ri)):
                has_spam_ing = True
            ci = MV.canonicalize_ingredient_v6(str(ri))
            if ci and ci not in seen:
                seen.add(ci)
                ings.append(ci)
        if len(ings) < 3:
            continue
        if not is_non_latin and MV.is_non_dish(title, ings):
            continue

        reg_idx = classify_region_44(title, rec.get("raw_cuisine", ""), ings, rec.get("default_region", ""))
        if reg_idx is None:
            continue

        techs = T.extract_techniques(title, rec.get("instructions", ""), ings)
        textures = T.extract_textures(title, rec.get("instructions", ""), ings)
        fmt_idx, base_idx = T.classify_format_and_base(title, ings, techs)
        course_idx, craft_idx = MV.classify_course_and_craft(title, ings, techs, fmt_idx, base_idx)
        flavor = T.compute_sensory_profile(ings, techs)
        cook_mins = BC.parse_cook_minutes(rec.get("total_time", ""), rec.get("instructions", ""))
        veg = T.is_vegetarian_dish(title, ings)

        is_cat_clean = (
            not is_non_latin
            and not has_spam_ing
            and not BC2.CATALOG_SPAM_TITLE_RE.search(raw_t)
            and not BC2.CATALOG_SPAM_TITLE_RE.search(title)
            and not BC2.POSSESSIVE_RE.search(title)
            and is_readable_latin_title(title)
            and not re.search(r"[:;/\\()\[\]\"0-9]", title)
            and len(ings) >= 4
        )
        pop = float(rec.get("popularity", 2.0)) + (0.7 if 5 <= len(ings) <= 12 else 0.0)
        curated_parsed.append((
            title, BC.norm_title_key(title), reg_idx, ings, techs, textures,
            fmt_idx, base_idx, course_idx, craft_idx, flavor, cook_mins, veg,
            is_cat_clean, pop, rec.get("description", ""),
        ))

    print(f"  Classified curated + multilingual + web recipes: {len(curated_parsed):,}")

    print("\n=== Step 2: Streaming 2.14M corbt/all-recipes into 44 regions ===")
    corbt_parsed = stream_corbt_v3(n_workers=8)

    ing_counter: collections.Counter = collections.Counter()
    reg_counts = [0] * 44
    for r in curated_parsed:
        reg_counts[r[2]] += 1
        for ci in r[3]:
            ing_counter[ci] += 1
    for r in corbt_parsed:
        reg_counts[r[2]] += 1
        for ci in r[3]:
            ing_counter[ci] += 1

    total_classified = len(curated_parsed) + len(corbt_parsed)
    print(f"\n  TOTAL 44-REGION TRAINING CORPUS: {total_classified:,} real recipes!")
    for idx, reg in enumerate(REGIONS):
        print(f"    [{idx:2d}] {reg['shortName']:17s} ({reg['macroRegion']:13s}): {reg_counts[idx]:6,d}")

    # -----------------------------------------------------------------------
    # Step 3: Build 960 canonical multilingual ingredient vocab (D_struct=1024, D_in=1280)
    # -----------------------------------------------------------------------
    print("\n=== Step 3: Building 960-ingredient multilingual vocab (D_struct=1024, D_in=1280) ===")
    must_keep: Set[str] = set()
    for reg in REGIONS:
        for s in reg["signatureIngredients"]:
            c = MV.canonicalize_ingredient_v6(s)
            if c:
                must_keep.add(c)
    for anc in EXTRA_REGIONAL_ANCHORS:
        must_keep.update(anc["ings"])
    must_keep.update(T.INGREDIENT_SENSORY.keys())

    selected_ings: List[str] = []
    seen_vocab: Set[str] = set()
    for ing in sorted(must_keep):
        if ing and ing not in seen_vocab and len(ing) >= 2 and len(ing) <= 26 and not re.search(r"[^a-z\s'-]", ing):
            seen_vocab.add(ing)
            selected_ings.append(ing)
    for ing, cnt in ing_counter.most_common(2600):
        if len(selected_ings) >= 960:
            break
        if ing in seen_vocab:
            continue
        if len(ing) < 2 or len(ing) > 24 or re.search(r"[^a-z\s'-]", ing):
            continue
        if ing in {"salt pepper", "salt and pepper", "pepper", "salt", "water", "oil"}:
            continue
        if cnt < 12:
            break
        seen_vocab.add(ing)
        selected_ings.append(ing)

    assert len(selected_ings) == 960, f"Expected 960 ingredients, got {len(selected_ings)}"
    ing_to_idx = {ing: i for i, ing in enumerate(selected_ings)}
    D_STRUCT = 960 + 24 + 16 + 20 + 4  # 1024 exact!
    assert D_STRUCT == 1024

    df_counts = np.ones(D_STRUCT, dtype=np.float64)
    reg_ing_counts = np.ones((44, 960), dtype=np.float64) * 0.6
    reg_totals = np.ones(44, dtype=np.float64) * 8.0

    def accum(rows):
        for r in rows:
            ri = r[2]
            reg_totals[ri] += 1.0
            for ci in r[3]:
                idx = ing_to_idx.get(ci)
                if idx is not None:
                    df_counts[idx] += 1.0
                    reg_ing_counts[ri, idx] += 1.0
            for ti in r[4]:
                df_counts[960 + ti] += 1.0
            df_counts[984 + r[6]] += 1.0
            for txi in r[5]:
                df_counts[1000 + txi] += 1.0
            df_counts[1020 + r[8]] += 1.0

    accum(curated_parsed)
    accum(corbt_parsed)

    idf = np.log((total_classified + 1.0) / df_counts) + 1.0
    idf[:960] = np.clip(idf[:960], 1.0, 6.2) / 3.2
    idf[960:984] = 0.85
    idf[984:1000] = 1.50
    idf[1000:1020] = 0.70
    idf[1020:1024] = 1.40
    idf = idf.astype(np.float32)

    p_global = (df_counts[:960] / (total_classified + 1.0))[None, :]
    p_given_r = reg_ing_counts / reg_totals[:, None]
    reg_specificity = np.log((p_given_r + 1e-4) / (p_global + 1e-4)).astype(np.float32)

    # -----------------------------------------------------------------------
    # Step 4: Curate ~17,000–19,000 museum-grade dishes across ALL 44 regions!
    # -----------------------------------------------------------------------
    print("\n=== Step 4: Curating ~18,000 deduplicated course-clean dishes across 44 sub-regions ===")
    catalog: List[Dict] = []
    used_keys: Set[Tuple[int, str]] = set()
    used_titles_lower: Set[str] = set()
    featured_ids: List[int] = []
    FEATURED_NAMES = {
        "Butter Chicken", "Penang Asam Laksa", "Mapo Tofu", "Cacio e Pepe",
        "Tonkotsu Ramen", "Tacos al Pastor", "Sarawak Laksa", "Pho Bo",
        "Coq au Vin", "Bibimbap", "Ghormeh Sabzi", "Jollof Rice",
    }

    def add_to_catalog(entry: Dict, is_featured: bool = False) -> bool:
        t_low = entry["name"].lower()
        nk = BC.norm_title_key(entry["name"])
        ri = entry["reg_idx"]
        if t_low in used_titles_lower or (ri, nk) in used_keys:
            return False
        v_ings = [ing_to_idx[i] for i in entry["ings"] if i in ing_to_idx]
        if len(v_ings) < 3:
            return False
        dish_id = len(catalog)
        entry["id"] = dish_id
        entry["ing_ids"] = v_ings[:12]
        entry["all_ings"] = entry["ings"][:16]
        entry["ings"] = [selected_ings[idx] for idx in v_ings[:12]]
        catalog.append(entry)
        used_titles_lower.add(t_low)
        used_keys.add((ri, nk))
        if is_featured:
            featured_ids.append(dish_id)
        return True

    # Anchor all 88 iconic regional classics first
    for anc in EXTRA_REGIONAL_ANCHORS:
        ri = REG_ID_TO_IDX[anc["reg"]]
        tech_idxs = [T.TECH_TO_IDX[tk] for tk in anc["techs"] if tk in T.TECH_TO_IDX]
        fmt_idx, base_idx = T.classify_format_and_base(anc["name"], anc["ings"], tech_idxs)
        course_idx, craft_idx = MV.classify_course_and_craft(anc["name"], anc["ings"], tech_idxs, fmt_idx, base_idx)
        textures = T.extract_textures(anc["name"], anc["blurb"], anc["ings"])
        flavor = T.compute_sensory_profile(anc["ings"], tech_idxs)
        add_to_catalog({
            "name": anc["name"],
            "reg_idx": ri,
            "ings": anc["ings"],
            "techs": tech_idxs,
            "textures": textures,
            "fmt_idx": fmt_idx,
            "base_idx": base_idx,
            "course_idx": course_idx,
            "craft_idx": craft_idx,
            "flavor": flavor,
            "cook_mins": anc["cook"],
            "veg": T.is_vegetarian_dish(anc["name"], anc["ings"]),
            "blurb": anc["blurb"],
            "popularity": 10.0,
        }, is_featured=(anc["name"] in FEATURED_NAMES))

    # Pool all clean readable candidates per region
    per_reg_cands: List[List[Tuple]] = [[] for _ in range(44)]
    for r in curated_parsed:
        if r[13]:
            per_reg_cands[r[2]].append((r[14], r[0], r[1], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[15]))
    for r in corbt_parsed:
        if r[13]:
            per_reg_cands[r[2]].append((r[14], r[0], r[1], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], ""))

    # Balanced target ~450 dishes per region -> ~18,000–19,500 distinct dishes (~8 MB total bundle!)
    PER_REG_TARGET = 450
    for ri in range(44):
        pool = per_reg_cands[ri]
        pool.sort(key=lambda x: x[0], reverse=True)
        craft_kept: Dict[int, List[Set[str]]] = collections.defaultdict(list)
        craft_counts: collections.Counter = collections.Counter()
        added_r = sum(1 for c in catalog if c["reg_idx"] == ri)

        for craft_cap in (95, 220):
            for item in pool:
                if added_r >= PER_REG_TARGET:
                    break
                pop, title, nk, ings, techs, textures, fmt_idx, base_idx, course_idx, craft_idx, flavor, cook_mins, veg, desc = item
                if craft_counts[craft_idx] >= craft_cap:
                    continue
                if (ri, nk) in used_keys or title.lower() in used_titles_lower:
                    continue
                v_ings = [i for i in ings if i in ing_to_idx][:12]
                if len(v_ings) < 4:
                    continue
                ing_set = set(v_ings)
                is_dup = False
                for prev in craft_kept[craft_idx][-90:]:
                    inter = len(ing_set & prev)
                    union = len(ing_set | prev)
                    if union > 0 and (inter / union) >= 0.80:
                        is_dup = True
                        break
                if is_dup:
                    continue

                tech_labels = [T.TECH_LABELS[ti] for ti in techs[:3]]
                fmt_label = T.FORMAT_LABELS[fmt_idx]
                blurb = BC.clean_blurb(desc, title, fmt_label, tech_labels, v_ings, flavor)
                ok = add_to_catalog({
                    "name": title,
                    "reg_idx": ri,
                    "ings": ings,
                    "techs": techs[:3],
                    "textures": textures,
                    "fmt_idx": fmt_idx,
                    "base_idx": base_idx,
                    "course_idx": course_idx,
                    "craft_idx": craft_idx,
                    "flavor": flavor,
                    "cook_mins": cook_mins,
                    "veg": veg,
                    "blurb": blurb,
                    "popularity": pop,
                })
                if ok:
                    craft_kept[craft_idx].append(ing_set)
                    craft_counts[craft_idx] += 1
                    added_r += 1

    print(f"  Final curated V3 catalog: {len(catalog):,} distinct course-clean dishes across 44 regions!")
    cat_rc = collections.Counter(d["reg_idx"] for d in catalog)
    for idx, reg in enumerate(REGIONS):
        print(f"    [{idx:2d}] {reg['shortName']:17s}: {cat_rc[idx]:4d} dishes")

    # -----------------------------------------------------------------------
    # Step 5: Encode CSR [1024] + int8 UTF-8 multilingual char-hash [256]
    # -----------------------------------------------------------------------
    print("\n=== Step 5: Encoding CSR struct [1024] + int8 256-d multilingual char-hash ===")
    HASH_MAX = 0.55
    HASH_SCALE = np.float32(HASH_MAX / 127.0)

    def encode_rows(rows_iter, n_expected: int):
        indptr = np.zeros(n_expected + 1, dtype=np.int32)
        indices_list: List[int] = []
        data_list: List[float] = []
        hash_q = np.zeros((n_expected, 256), dtype=np.int8)
        y_reg = np.zeros(n_expected, dtype=np.int64)
        y_mac = np.zeros(n_expected, dtype=np.int64)
        y_flav = np.zeros((n_expected, 6), dtype=np.float32)
        y_fmt = np.zeros(n_expected, dtype=np.int64)
        y_base = np.zeros(n_expected, dtype=np.int64)
        y_course = np.zeros(n_expected, dtype=np.int64)
        y_craft = np.zeros(n_expected, dtype=np.int64)

        for i, r in enumerate(rows_iter):
            ri, ings, techs, textures, fmt_idx, base_idx, course_idx, craft_idx, flavor = r
            feats: Dict[int, float] = {}
            for ci in ings:
                idx = ing_to_idx.get(ci)
                if idx is not None:
                    feats[idx] = float(idf[idx])
            for ti in techs:
                feats[960 + ti] = float(idf[960 + ti])
            feats[984 + fmt_idx] = float(idf[984 + fmt_idx])
            for txi in textures:
                feats[1000 + txi] = float(idf[1000 + txi])
            feats[1020 + course_idx] = float(idf[1020 + course_idx])

            norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
            for kf in sorted(feats.keys()):
                indices_list.append(kf)
                data_list.append(feats[kf] / norm)
            indptr[i + 1] = len(indices_list)

            hv = MV.char_ngram_hash_256(ings, scale=HASH_MAX)
            hash_q[i] = np.clip(np.round(hv / HASH_SCALE), -127, 127).astype(np.int8)

            y_reg[i] = ri
            y_mac[i] = REG_MACRO_IDX[ri]
            y_flav[i] = flavor
            y_fmt[i] = fmt_idx
            y_base[i] = base_idx
            y_course[i] = course_idx
            y_craft[i] = craft_idx

        return (
            np.asarray(data_list, dtype=np.float32),
            np.asarray(indices_list, dtype=np.int32),
            indptr,
            hash_q,
            y_reg, y_mac, y_flav, y_fmt, y_base, y_course, y_craft,
        )

    def train_iter():
        for r in curated_parsed:
            yield (r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10])
        for r in corbt_parsed:
            yield (r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10])
        for d in catalog:
            yield (d["reg_idx"], d["all_ings"], d["techs"], d["textures"], d["fmt_idx"], d["base_idx"], d["course_idx"], d["craft_idx"], d["flavor"])

    n_train = len(curated_parsed) + len(corbt_parsed) + len(catalog)
    t_enc = time.time()
    tr_data, tr_indices, tr_indptr, tr_hash_q, y_reg, y_mac, y_flav, y_fmt, y_base, y_course, y_craft = encode_rows(train_iter(), n_train)
    print(f"  Encoded {n_train:,} training recipes in {time.time()-t_enc:.1f}s (CSR nnz={len(tr_data):,})")

    def cat_iter():
        for d in catalog:
            yield (d["reg_idx"], d["all_ings"], d["techs"], d["textures"], d["fmt_idx"], d["base_idx"], d["course_idx"], d["craft_idx"], d["flavor"])

    cat_data, cat_indices, cat_indptr, cat_hash_q, *_ = encode_rows(cat_iter(), len(catalog))

    np.savez(
        OUT_DIR / "train_data_v3.npz",
        tr_data=tr_data, tr_indices=tr_indices, tr_indptr=tr_indptr,
        tr_hash_q=tr_hash_q, hash_scale=HASH_SCALE,
        y_region=y_reg, y_macro=y_mac, y_flavor=y_flav,
        y_format=y_fmt, y_base=y_base, y_course=y_course, y_craft=y_craft,
        cat_data=cat_data, cat_indices=cat_indices, cat_indptr=cat_indptr,
        cat_hash_q=cat_hash_q, idf=idf, reg_specificity=reg_specificity,
    )

    # Compact synonym lookup combining English + multilingual aliases into 960 vocab!
    all_syns = dict(T.INGREDIENT_SYNONYMS)
    all_syns.update(MV.MULTILINGUAL_INGREDIENT_MAP)
    browser_synonyms = {
        k: ing_to_idx[v]
        for k, v in all_syns.items()
        if v in ing_to_idx and k != v
    }

    cat_ing_freq = [0] * 960
    for d in catalog:
        for idx in d["ing_ids"]:
            cat_ing_freq[idx] += 1

    with open(OUT_DIR / "vocab_v3.json", "w", encoding="utf-8") as f:
        json.dump({
            "d_in": 1280,
            "d_struct": 1024,
            "ingredients": selected_ings,
            "ing_counts": cat_ing_freq,
            "techniques": T.TECH_LABELS,
            "formats": T.FORMAT_LABELS,
            "bases": T.BASE_LABELS,
            "synonyms": browser_synonyms,
            "featured_ids": featured_ids,
        }, f, ensure_ascii=False)

    for d in catalog:
        d.pop("all_ings", None)
    with open(OUT_DIR / "catalog_v3.json", "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False)

    print(f"\n[DONE] Built V3 44-region corpus ({n_train:,} training recipes, {len(catalog):,} dishes) in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
