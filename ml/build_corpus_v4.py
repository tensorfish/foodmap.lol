"""
Stage 2 for FlavorNet-V4 (84 Hyper-Specific Regional Cuisines):
  Merges:
    1. Freshly harvested 40-site JSON-LD + Wikibooks Cookbook dataset (ml/raw/scraped_v4.jsonl)
    2. 11 multilingual HuggingFace datasets + V3 web blogs + TheMealDB (ml/raw_v3/)
    3. 5 curated open datasets (eitanli, shengtao, epicurious, foodcom, worldcuisines)
    4. 2.14M corbt/all-recipes streamed across 8 workers into all 84 hyper-specific regions
  Enforces strict non-dish purging & 4-class course coherence + 7-lane craft accuracy.

Outputs (into ml/processed_v4/):
  - train_data_v4.npz (CSR 1024-d struct + int8 256-d UTF-8 multilingual char-hash + 84-region labels)
  - vocab_v4.json     (960 canonical multilingual ingredients + synonyms + craft/course/region metadata)
  - catalog_v4.json   (~22,000–25,500 deduplicated course-clean dishes across ALL 84 regions)
"""

from __future__ import annotations
import collections
import json
import math
import multiprocessing as mp
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pyarrow.parquet as pq

import taxonomy as T
import build_corpus as BC
import build_corpus_v2 as BC2
import build_corpus_v3 as BC3
import multilingual_vocab as MV

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw"
SCRAPED_V4_PATH = RAW_DIR / "scraped_v4.jsonl"
CORBT_DIR = RAW_DIR / "corbt"
OUT_DIR = BASE_DIR / "processed_v4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load REGIONS_80.json (84 Hyper-Specific Regions across 7 Macro-Regions)
# ---------------------------------------------------------------------------

REG_META = json.loads((BASE_DIR / "REGIONS_80.json").read_text(encoding="utf-8"))
REGIONS: List[Dict] = REG_META["regions"]
N_REGIONS = len(REGIONS)
MACRO_META: List[Dict] = REG_META["macroRegions"]
MACRO_NAMES: List[str] = [m["name"] for m in MACRO_META]
REG_ID_TO_IDX: Dict[str, int] = {r["id"]: i for i, r in enumerate(REGIONS)}
REG_MACRO_IDX: List[int] = [MACRO_NAMES.index(r["macroRegion"]) for r in REGIONS]

# Precompile per-region multilingual keyword regexes + fast inverted indexes (30x speedup on 2.34M recipes!)
_REG_KW_PATS: List[re.Pattern] = []
_REG_SIG_INGS: List[Set[str]] = []
_WORD_TO_KW_REGS: Dict[str, Set[int]] = collections.defaultdict(set)
_NONLATIN_KW_TO_REGS: List[Tuple[str, int]] = []
_ING_TO_REGS: Dict[str, List[int]] = collections.defaultdict(list)

for _ridx, _r in enumerate(REGIONS):
    kws = []
    for kw in _r.get("multilingualKeywords", []) + _r.get("iconicDishes", []):
        k = kw.strip().lower()
        if len(k) >= 3 or any(ord(c) > 127 for c in k):
            kws.append(re.escape(k))
            if any(ord(c) > 127 for c in k):
                _NONLATIN_KW_TO_REGS.append((k, _ridx))
            else:
                for tok in re.findall(r"[a-z]+", k):
                    if len(tok) >= 3:
                        _WORD_TO_KW_REGS[tok].add(_ridx)
    kws.sort(key=len, reverse=True)
    latin_kws = [k for k in kws if not any(ord(c) > 127 for c in k)]
    nonlatin_kws = [k for k in kws if any(ord(c) > 127 for c in k)]
    parts = []
    if latin_kws:
        parts.append(r"\b(?:" + "|".join(latin_kws) + r")\b")
    if nonlatin_kws:
        parts.append(r"(?:" + "|".join(nonlatin_kws) + r")")
    _REG_KW_PATS.append(re.compile("|".join(parts) if parts else r"(?!x)x", re.IGNORECASE))
    sig_set = {MV.canonicalize_ingredient_v6(s) or s.lower() for s in _r.get("signatureIngredients", [])}
    _REG_SIG_INGS.append(sig_set)
    for si in sig_set:
        _ING_TO_REGS[si].append(_ridx)

_WORD_RE = re.compile(r"[a-z]{3,}")

# Explicit Indian sub-cuisine mapping for Anupam007 + Indian regional blogs
INDIAN_SUBCUISINE_MAP_84: Dict[str, int] = {
    "punjabi": 0, "north indian": 0, "delhi": 0, "haryanvi": 0, "himachal": 0, "uttarakhand": 0,
    "awadhi": 1, "mughlai": 1, "lucknowi": 1, "uttar pradesh": 1,
    "kashmiri": 2,
    "rajasthani": 3, "gujarati": 3, "marwari": 3, "kathiyawadi": 3, "sindhi": 3,
    "bengali": 4, "oriya": 4, "odia": 4, "assamese": 4, "bihari": 4, "jharkhand": 4,
    "goan": 5, "konkan": 5, "mangalorean": 5,
    "maharashtrian": 6, "malvani": 6, "parsi": 6,
    "hyderabadi": 7, "andhra": 7, "telangana": 7,
    "chettinad": 8, "tamil": 8, "south indian": 8, "kongunadu": 8, "udupi": 8, "karnataka": 8, "coorg": 8,
    "kerala": 9, "malabar": 9,
    "sri lankan": 10, "ceylon": 10,
    "nepali": 11, "nepalese": 11, "tibetan": 11, "sikkimese": 11,
}

# Broad country/macro tags disambiguated by signature ingredients & keywords
COUNTRY_TO_SUBREGIONS_84: Dict[str, List[int]] = {
    "indian": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    "india": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    "pakistani": [0, 1, 2],
    "sri lankan": [10],
    "nepalese": [11], "nepali": [11],
    "malaysian": [12, 13, 14, 15, 16, 17],
    "malaysia": [12, 13, 14, 15, 16, 17],
    "peranakan": [13, 12], "nyonya": [13, 12],
    "singaporean": [18, 12],
    "indonesian": [20, 19, 21],
    "indonesia": [20, 19, 21],
    "chinese": [24, 22, 26, 27, 23, 25, 28, 29, 30],
    "china": [24, 22, 26, 27, 23, 25, 28, 29, 30],
    "taiwanese": [30],
    "japanese": [31, 32, 33, 34],
    "japan": [31, 32, 33, 34],
    "korean": [35, 36],
    "korea": [35, 36],
    "thai": [37, 38, 39, 40],
    "thailand": [37, 38, 39, 40],
    "lao": [39], "laotian": [39],
    "vietnamese": [41, 43, 42],
    "vietnam": [41, 43, 42],
    "filipino": [44], "philippines": [44],
    "burmese": [45], "cambodian": [45], "khmer": [45], "myanmar": [45],
    "italian": [49, 50, 47, 46, 48, 51],
    "italy": [49, 50, 47, 46, 48, 51],
    "french": [52, 54, 53, 55],
    "france": [52, 54, 53, 55],
    "spanish": [58, 57, 56], "spain": [58, 57, 56], "esp": [58, 57, 56], "españa": [58, 57, 56],
    "portuguese": [59], "portugal": [59],
    "greek": [60], "greece": [60],
    "georgian": [61], "armenian": [61],
    "german": [62, 55], "austrian": [62], "polish": [62], "swedish": [62], "nordic": [62],
    "hungarian": [62], "russian": [62], "ukrainian": [62], "swiss": [55, 62], "dutch": [62],
    "british": [62], "irish": [62], "scottish": [62], "scandinavian": [62], "danish": [62],
    "lebanese": [63], "syrian": [63],
    "palestinian": [64], "jordanian": [64], "israeli": [64, 63],
    "middle eastern": [63, 64, 65, 67],
    "turkish": [65, 66], "turkey": [65, 66],
    "persian": [67], "iranian": [67], "iran": [67],
    "moroccan": [68], "morocco": [68],
    "tunisian": [69], "egyptian": [69], "algerian": [68, 69], "north african": [68, 69],
    "nigerian": [70], "ghanaian": [70], "west african": [70, 71],
    "senegalese": [71], "malian": [71],
    "ethiopian": [72], "eritrean": [72], "kenyan": [72], "east african": [72],
    "african": [70, 72, 68, 71],
    "mexican": [76, 73, 75, 74], "mexico": [76, 73, 75, 74], "mex": [76, 73, 75, 74], "méxico": [76, 73, 75, 74],
    "peruvian": [77], "peru": [77], "per": [77], "perú": [77], "ecuadorian": [77], "chilean": [77],
    "brazilian": [78], "argentinian": [78], "argentine": [78], "arg": [78], "colombian": [77, 78], "col": [77, 78],
    "latin american": [77, 78, 76, 80],
    "jamaican": [79], "caribbean": [79, 80], "trinidadian": [79],
    "cuban": [80], "cub": [80], "puerto rican": [80], "dominican": [80], "venezuelan": [80, 78],
    "cajun": [81], "creole": [81],
    "southern": [82], "soul food": [82], "bbq": [82], "tex-mex": [75, 82],
    "american": [83, 82], "new england": [83], "canadian": [83],
}


def classify_region_84(
    title: str,
    raw_cuisine: str,
    ings: List[str],
    target_regions: Optional[List[str]] = None,
) -> Optional[int]:
    """High-precision classifier mapping any recipe into one of the 84 hyper-specific regions."""
    text = f"{title} {raw_cuisine}".lower()
    ing_set = set(ings)
    rc_low = (raw_cuisine or "").lower()
    target_idxs = {REG_ID_TO_IDX[rid] for rid in (target_regions or []) if rid in REG_ID_TO_IDX}

    # 1. Explicit Indian sub-cuisine check (Anupam007 & regional Indian blogs)
    for key, ridx in INDIAN_SUBCUISINE_MAP_84.items():
        if key in rc_low:
            # Allow title keyword override between Punjabi/Awadhi/Kashmiri/Chettinad/Malabar if specific
            best_override = ridx
            best_ov_sc = 0.0
            for cand in range(12):
                kh = len(_REG_KW_PATS[cand].findall(title.lower()))
                if kh > 0:
                    sc = kh * 4.5 + len(ing_set & _REG_SIG_INGS[cand]) * 0.8
                    if sc > best_ov_sc:
                        best_ov_sc = sc
                        best_override = cand
            return best_override if best_ov_sc >= 4.5 else ridx

    # 2. Fast candidate pruning via inverted keyword & signature-ingredient indexes (30x faster than 84 regexes!)
    cand_kw_regs: Set[int] = set()
    for w in _WORD_RE.findall(text):
        rs = _WORD_TO_KW_REGS.get(w)
        if rs:
            cand_kw_regs.update(rs)
    if any(ord(c) > 127 for c in text):
        for nkw, ridx in _NONLATIN_KW_TO_REGS:
            if nkw in text:
                cand_kw_regs.add(ridx)

    sig_counts: Dict[int, int] = {}
    for ci in ing_set:
        rs = _ING_TO_REGS.get(ci)
        if rs:
            for ridx in rs:
                sig_counts[ridx] = sig_counts.get(ridx, 0) + 1

    cand_regs = cand_kw_regs | target_idxs | {ridx for ridx, cnt in sig_counts.items() if cnt >= 3}

    best_r = -1
    best_score = 0.0
    for ridx in cand_regs:
        kw_hits = len(_REG_KW_PATS[ridx].findall(text)) if ridx in cand_kw_regs else 0
        sig_hits = sig_counts.get(ridx, 0)
        in_target = ridx in target_idxs
        if kw_hits == 0 and sig_hits < 3 and not (in_target and sig_hits >= 2):
            continue
        sc = kw_hits * 4.4 + sig_hits * 1.0 + (2.4 if in_target else 0.0)
        if sc > best_score:
            best_score = sc
            best_r = ridx

    if best_r >= 0 and best_score >= 4.2:
        return best_r

    # 3. Country/macro cuisine disambiguation among child sub-regions
    if rc_low:
        cleaned_rc = re.split(r"(?:text:|note:|this answer|the recipe)", rc_low)[0]
        parts = [p.strip() for p in re.split(r"[,/|;]+", cleaned_rc) if p.strip()]
        cand_subregs: List[int] = []
        for p in parts:
            if p in ("american", "usa") and len(parts) > 1:
                continue
            for ck, sub_list in COUNTRY_TO_SUBREGIONS_84.items():
                if ck == p or (len(ck) >= 4 and ck in p):
                    cand_subregs.extend(sub_list)
                    break
        if not cand_subregs and ("american" in cleaned_rc):
            cand_subregs = [83, 82]
        if cand_subregs:
            uniq_cands = list(dict.fromkeys(cand_subregs))
            best_c = uniq_cands[0]
            best_cs = -1.0
            for c_idx in uniq_cands:
                cs = (
                    len(ing_set & _REG_SIG_INGS[c_idx]) * 1.25
                    + len(_REG_KW_PATS[c_idx].findall(text)) * 3.5
                    + (1.8 if c_idx in target_idxs else 0.0)
                )
                if cs > best_cs:
                    best_cs = cs
                    best_c = c_idx
            return best_c

    # 4. If scraped from a specialized regional site with targetRegions, pick best matching target region
    if target_idxs:
        best_c = next(iter(target_idxs))
        best_cs = -1.0
        for c_idx in target_idxs:
            cs = len(ing_set & _REG_SIG_INGS[c_idx]) * 1.3 + len(_REG_KW_PATS[c_idx].findall(text)) * 4.0
            if cs > best_cs:
                best_cs = cs
                best_c = c_idx
        if best_cs >= 1.2 or len(target_idxs) == 1:
            return best_c

    # 5. Pure pantry signature fallback (strict >= 3 signature hits)
    if best_r >= 0 and best_score >= 3.0:
        return best_r
    return None


# ---------------------------------------------------------------------------
# 2. Iconic Hyper-Regional Anchors (covering ALL 84 regions!)
# ---------------------------------------------------------------------------

HYPER_ANCHORS_84: List[Dict] = [
    # South Asia (12)
    {"name": "Butter Chicken", "reg": "punjabi_delhi", "ings": ["chicken", "butter", "heavy cream", "tomato", "garam masala", "ginger", "garlic", "yogurt", "fenugreek", "kashmiri chili"], "techs": ["marinate", "sear", "simmer"], "cook": 45, "blurb": "Tandoor-charred chicken simmered in a velvety spiced tomato, butter, and fenugreek gravy."},
    {"name": "Tandoori Chicken", "reg": "punjabi_delhi", "ings": ["chicken", "yogurt", "garam masala", "kashmiri chili", "ginger", "garlic", "lemon", "cumin", "coriander spice", "ghee"], "techs": ["marinate", "grill", "smoke"], "cook": 25, "blurb": "Yogurt and Kashmiri chili marinated chicken blistered smoky over glowing charcoal."},
    {"name": "Chicken Tikka", "reg": "punjabi_delhi", "ings": ["chicken", "yogurt", "garam masala", "kashmiri chili", "ginger", "garlic", "lemon", "fenugreek", "ghee", "cumin"], "techs": ["marinate", "grill", "smoke"], "cook": 20, "blurb": "Spiced yogurt-marinated chicken morsels threaded onto skewers and charred golden."},
    {"name": "Kadai Chicken", "reg": "punjabi_delhi", "ings": ["chicken", "tomato", "bell pepper", "onion", "coriander spice", "dried chili", "garam masala", "ginger", "garlic", "fenugreek"], "techs": ["stir_fry", "sear", "temper"], "cook": 25, "blurb": "Wok-seared Punjabi chicken tossed with crushed coriander, peppers, and bright tomato."},
    {"name": "Lucknowi Dum Biryani", "reg": "awadhi_mughlai", "ings": ["basmati rice", "lamb", "saffron", "cardamom", "yogurt", "ghee", "onion", "rose water", "cloves", "cinnamon"], "techs": ["marinate", "braise", "steam"], "cook": 75, "blurb": "Delicate Awadhi saffron-perfumed lamb and aged basmati slow-steamed under a sealed lid."},
    {"name": "Chicken Korma", "reg": "awadhi_mughlai", "ings": ["chicken", "yogurt", "cashew", "almond", "ghee", "cardamom", "saffron", "onion", "ginger", "garlic"], "techs": ["braise", "simmer"], "cook": 50, "blurb": "Silky royal Mughlai chicken simmered in toasted cashew, caramelized onion, and saffron yogurt."},
    {"name": "Kashmiri Rogan Josh", "reg": "kashmiri", "ings": ["lamb", "kashmiri chili", "yogurt", "fennel seed", "ginger", "mustard oil", "cardamom", "cloves", "saffron", "asafoetida"], "techs": ["braise", "slow_simmer"], "cook": 90, "blurb": "Crimson Kashmiri braised lamb perfumed with Kashmiri chili, sweet fennel, and dried ginger."},
    {"name": "Kashmiri Dum Aloo", "reg": "kashmiri", "ings": ["potato", "yogurt", "kashmiri chili", "fennel seed", "ginger", "mustard oil", "cardamom", "cloves", "asafoetida"], "techs": ["deep_fry", "simmer"], "cook": 45, "blurb": "Crisp baby potatoes slow-simmered in a vivid, fennel-scented Kashmiri spiced yogurt gravy."},
    {"name": "Dal Baati Churma", "reg": "rajasthani_gujarati", "ings": ["lentil", "whole wheat flour", "ghee", "cumin", "mustard seed", "asafoetida", "dried chili", "jaggery", "turmeric"], "techs": ["bake", "temper", "simmer"], "cook": 65, "blurb": "Char-baked Rajasthani wheat dough spheres drenched in ghee alongside spiced five-lentil dal."},
    {"name": "Dhokla", "reg": "rajasthani_gujarati", "ings": ["chickpea flour", "yogurt", "mustard seed", "curry leaf", "green chili", "ginger", "lemon", "sugar", "turmeric"], "techs": ["ferment", "steam", "temper"], "cook": 30, "blurb": "Feather-light steamed Gujarati chickpea cake finished with sizzling mustard-seed and curry-leaf tadka."},
    {"name": "Shorshe Ilish", "reg": "bengali_odia", "ings": ["white fish", "mustard seed", "mustard oil", "turmeric", "green chili", "nigella seed"], "techs": ["simmer", "steam"], "cook": 25, "blurb": "Iconic Bengali river fish simmered in pungent ground mustard paste, green chili, and mustard oil."},
    {"name": "Kosha Mangsho", "reg": "bengali_odia", "ings": ["lamb", "mustard oil", "onion", "yogurt", "ginger", "garlic", "garam masala", "bay leaf", "cardamom", "cinnamon", "kashmiri chili"], "techs": ["braise", "slow_simmer"], "cook": 90, "blurb": "Slow-caramelized Kolkata goat curry braised in pungent mustard oil, yogurt, and warm spices."},
    {"name": "Pork Vindaloo", "reg": "goan_konkani", "ings": ["pork", "coconut vinegar", "kashmiri chili", "garlic", "ginger", "cinnamon", "cloves", "cumin", "tamarind", "onion", "palm sugar"], "techs": ["marinate", "braise", "slow_simmer"], "cook": 75, "blurb": "Fiery, tangy Goan pork braised in palm vinegar, Kashmiri chilies, garlic, and warm spices."},
    {"name": "Goan Fish Curry", "reg": "goan_konkani", "ings": ["white fish", "coconut", "kokum", "kashmiri chili", "tamarind", "coriander spice", "turmeric", "onion", "garlic", "green chili"], "techs": ["simmer"], "cook": 30, "blurb": "Vibrant crimson coconut fish curry soured with coastal kokum and aromatic red chilies."},
    {"name": "Malvani Chicken Curry", "reg": "maharashtrian_malvani", "ings": ["chicken", "coconut", "dried chili", "coriander spice", "fennel seed", "cloves", "onion", "garlic", "ginger", "turmeric"], "techs": ["temper", "simmer"], "cook": 50, "blurb": "Fiery Konkan-coast Maharashtrian chicken curry enriched with roasted coconut and aromatic spices."},
    {"name": "Misal Pav", "reg": "maharashtrian_malvani", "ings": ["lentil", "onion", "tomato", "garlic", "ginger", "coconut", "dried chili", "mustard seed", "curry leaf", "bread"], "techs": ["simmer", "temper"], "cook": 45, "blurb": "Spiced Maharashtrian sprouted-moth curry topped with crunchy sev and served with buttered pav."},
    {"name": "Hyderabadi Dum Biryani", "reg": "hyderabadi_deccan", "ings": ["basmati rice", "chicken", "yogurt", "saffron", "mint", "cilantro", "onion", "ghee", "cardamom", "green chili", "garam masala"], "techs": ["marinate", "steam", "braise"], "cook": 75, "blurb": "Layered Deccan spiced chicken, fried onions, fresh mint, and saffron basmati slow-cooked on dum."},
    {"name": "Mirchi Ka Salan", "reg": "hyderabadi_deccan", "ings": ["green chili", "peanut", "sesame seed", "coconut", "tamarind", "curry leaf", "mustard seed", "cumin", "turmeric"], "techs": ["sear", "simmer"], "cook": 35, "blurb": "Velvety Hyderabadi toasted-peanut, sesame, and tamarind gravy cradling blistered green chilies."},
    {"name": "Chettinad Chicken Curry", "reg": "chettinad_tamil", "ings": ["chicken", "black pepper", "curry leaf", "fennel seed", "star anise", "coconut", "shallot", "tomato", "garlic", "ginger", "dried chili"], "techs": ["temper", "simmer"], "cook": 45, "blurb": "Fiery Tamil peppercorn and star-anise chicken simmered with toasted coconut and curry leaves."},
    {"name": "Masala Dosa", "reg": "chettinad_tamil", "ings": ["rice", "urad dal", "potato", "onion", "curry leaf", "mustard seed", "turmeric", "green chili", "ginger", "coconut"], "techs": ["ferment", "sear"], "cook": 30, "blurb": "Fermented rice-and-lentil crepe griddled lacy crisp around spiced mustard-seed potato."},
    {"name": "Kerala Fish Moilee", "reg": "kerala_malabar", "ings": ["white fish", "coconut milk", "curry leaf", "ginger", "garlic", "shallot", "turmeric", "green chili", "coconut oil", "tomato"], "techs": ["simmer", "temper"], "cook": 25, "blurb": "Delicate coastal fish poached in fragrant Kerala coconut milk with curry leaves and ginger."},
    {"name": "Malabar Beef Fry", "reg": "kerala_malabar", "ings": ["beef", "coconut oil", "coconut", "curry leaf", "black pepper", "shallot", "fennel seed", "ginger", "garlic", "garam masala"], "techs": ["braise", "stir_fry", "sear"], "cook": 75, "blurb": "Dark, peppery Kerala slow-roasted beef tossed crisp with coconut slivers and fried curry leaves."},
    {"name": "Sri Lankan Black Pork Curry", "reg": "sri_lankan", "ings": ["pork", "curry leaf", "pandan", "cinnamon", "black pepper", "tamarind", "coconut milk", "garlic", "shallot", "coriander spice"], "techs": ["braise", "slow_simmer"], "cook": 70, "blurb": "Deeply roasted Ceylon curry-powder pork braised dark with pandan, goraka-tamarind, and pepper."},
    {"name": "Sri Lankan Parippu Dal", "reg": "sri_lankan", "ings": ["lentil", "coconut milk", "curry leaf", "pandan", "mustard seed", "turmeric", "onion", "garlic", "dried chili"], "techs": ["simmer", "temper"], "cook": 25, "blurb": "Creamy red-lentil Sri Lankan curry perfumed with pandan leaf, coconut milk, and mustard seeds."},
    {"name": "Nepali Chicken Momo", "reg": "nepali_himalayan", "ings": ["chicken", "flour", "onion", "garlic", "ginger", "cilantro", "cumin", "turmeric", "sichuan peppercorn", "tomato"], "techs": ["fold", "steam"], "cook": 40, "blurb": "Pleated Himalayan dumplings steamed juicy and served with fiery timur-tomato achar."},
    {"name": "Dal Bhat Tarkari", "reg": "nepali_himalayan", "ings": ["lentil", "rice", "ghee", "cumin", "turmeric", "garlic", "ginger", "dried chili", "potato", "spinach"], "techs": ["simmer", "temper"], "cook": 45, "blurb": "Comforting Himalayan jimbu-tempered black lentil dal paired with spiced seasonal greens and rice."},

    # Malay & Nusantara (10)
    {"name": "Penang Asam Laksa", "reg": "penang_north_malay", "ings": ["rice noodle", "white fish", "tamarind", "belacan", "laksa leaf", "torch ginger", "lemongrass", "galangal", "pineapple", "cucumber", "mint", "bird eye chili"], "techs": ["simmer", "boil"], "cook": 45, "blurb": "Tangy, electric Penang mackerel-and-tamarind broth crowned with laksa leaf and torch ginger."},
    {"name": "Penang Char Kway Teow", "reg": "penang_north_malay", "ings": ["rice noodle", "shrimp", "chinese sausage", "egg", "bean sprout", "soy sauce", "dark soy sauce", "garlic", "chive", "chili paste"], "techs": ["stir_fry", "sear"], "cook": 15, "blurb": "Smoky wok-hei flat rice noodles seared fast with prawns, lap cheong, bean sprouts, and dark soy."},
    {"name": "Nyonya Curry Kapitan", "reg": "penang_north_malay", "ings": ["chicken", "coconut milk", "candlenut", "lemongrass", "galangal", "belacan", "kaffir lime leaf", "turmeric", "shallot", "lime", "dried chili"], "techs": ["sear", "simmer"], "cook": 45, "blurb": "Rich, aromatic Penang Peranakan chicken curry thickened with candlenuts, lime leaf, and coconut."},
    {"name": "Ayam Buah Keluak", "reg": "melaka_nyonya", "ings": ["chicken", "buah keluak", "candlenut", "lemongrass", "galangal", "belacan", "tamarind", "shallot", "turmeric", "dried chili"], "techs": ["braise", "slow_simmer"], "cook": 75, "blurb": "Earthy, smoky Melaka Nyonya heirloom chicken stewed with black keluak nuts and fragrant rempah."},
    {"name": "Ayam Pongteh", "reg": "melaka_nyonya", "ings": ["chicken", "fermented bean paste", "shiitake", "potato", "shallot", "garlic", "dark soy sauce", "palm sugar"], "techs": ["braise", "slow_simmer"], "cook": 50, "blurb": "Savory Melaka Peranakan chicken and potato braised gently in taucheo soybean paste and gula melaka."},
    {"name": "Nasi Kerabu", "reg": "kelantan_east_coast", "ings": ["rice", "coconut", "lemongrass", "galangal", "fish sauce", "laksa leaf", "torch ginger", "bean sprout", "cucumber", "lime", "kerisik", "bird eye chili"], "techs": ["steam", "raw_toss"], "cook": 45, "blurb": "Kelantan blue-herb rice served with fresh ulam herbs, toasted coconut serunding, and budu."},
    {"name": "Ayam Percik", "reg": "kelantan_east_coast", "ings": ["chicken", "coconut milk", "lemongrass", "galangal", "shallot", "ginger", "garlic", "tamarind", "palm sugar", "dried chili"], "techs": ["marinate", "grill", "glaze"], "cook": 40, "blurb": "East Coast Malay charcoal-grilled chicken basted repeatedly in spiced, smoky coconut percik sauce."},
    {"name": "Masak Lemak Cili Api", "reg": "negeri_sembilan_minang", "ings": ["chicken", "coconut milk", "bird eye chili", "turmeric", "lemongrass", "turmeric leaf", "asam gelugor", "shallot"], "techs": ["simmer", "slow_simmer"], "cook": 40, "blurb": "Fiery Negeri Sembilan golden turmeric-coconut gravy ignited with pounded bird's eye chilies."},
    {"name": "Daging Salai Masak Lemak", "reg": "negeri_sembilan_minang", "ings": ["beef", "coconut milk", "bird eye chili", "turmeric", "lemongrass", "turmeric leaf", "asam gelugor"], "techs": ["smoke", "simmer"], "cook": 60, "blurb": "Smoked Negeri Sembilan beef simmered velvety in vivid turmeric, lemongrass, and fiery coconut milk."},
    {"name": "Laksa Johor", "reg": "johor_south_malay", "ings": ["pasta", "white fish", "coconut milk", "kerisik", "lemongrass", "galangal", "belacan", "curry powder", "laksa leaf", "lime"], "techs": ["simmer", "boil"], "cook": 55, "blurb": "Rich Johorean thick spiced-mackerel and toasted-coconut gravy ladled over spaghetti and fresh herbs."},
    {"name": "Mee Bandung Muar", "reg": "johor_south_malay", "ings": ["egg noodle", "dried shrimp", "shrimp", "beef", "peanut", "shallot", "garlic", "dried chili", "egg", "bok choy"], "techs": ["simmer", "boil"], "cook": 35, "blurb": "Savory Johor noodles bathed in rich dried-shrimp, toasted peanut, and chili-tomato gravy."},
    {"name": "Sarawak Laksa", "reg": "sarawak_sabah_borneo", "ings": ["rice noodle", "shrimp", "chicken", "coconut milk", "belacan", "lemongrass", "galangal", "coriander spice", "cumin", "egg", "bean sprout", "lime", "cilantro"], "techs": ["simmer", "boil"], "cook": 45, "blurb": "Kuching's beloved spiced prawn-and-coconut broth over vermicelli with shredded chicken and lime."},
    {"name": "Kolo Mee", "reg": "sarawak_sabah_borneo", "ings": ["egg noodle", "ground pork", "pork", "shallot", "garlic", "soy sauce", "rice vinegar", "scallion", "lard"], "techs": ["boil", "sear"], "cook": 15, "blurb": "Springy Kuching curly noodles tossed in fragrant fried shallot oil, vinegar, and savory pork."},
    {"name": "Manok Pansoh", "reg": "sarawak_sabah_borneo", "ings": ["chicken", "lemongrass", "ginger", "galangal", "garlic", "tapioca starch", "shallot", "torch ginger"], "techs": ["steam", "slow_simmer"], "cook": 60, "blurb": "Iban bamboo-cooked chicken steamed in its own fragrant broth with lemongrass and young ginger."},
    {"name": "Hainanese Chicken Rice", "reg": "singapore_hawker", "ings": ["chicken", "jasmine rice", "ginger", "garlic", "scallion", "pandan", "sesame oil", "soy sauce", "bird eye chili", "lime", "cucumber"], "techs": ["poach", "steam"], "cook": 50, "blurb": "Silky poached chicken served over aromatic pandan-ginger chicken rice with fiery chili-lime dip."},
    {"name": "Singapore Chili Crab", "reg": "singapore_hawker", "ings": ["crab", "tomato sauce", "chili paste", "egg", "garlic", "ginger", "shallot", "fermented bean paste", "rice vinegar", "sugar", "scallion"], "techs": ["stir_fry", "simmer", "glaze"], "cook": 35, "blurb": "Sweet, fiery, velvety egg-ribbon tomato chili gravy coating wok-seared mud crab."},
    {"name": "Rendang Padang", "reg": "padang_sumatran", "ings": ["beef", "coconut milk", "lemongrass", "galangal", "turmeric leaf", "kaffir lime leaf", "candlenut", "shallot", "garlic", "dried chili", "ginger"], "techs": ["braise", "slow_simmer", "reduce"], "cook": 150, "blurb": "Deeply caramelized Minangkabau beef simmered dry in spiced coconut milk and aromatic leaves."},
    {"name": "Gulai Ayam Padang", "reg": "padang_sumatran", "ings": ["chicken", "coconut milk", "lemongrass", "galangal", "turmeric", "candlenut", "kaffir lime leaf", "shallot", "dried chili"], "techs": ["simmer", "braise"], "cook": 45, "blurb": "Fragrant West Sumatran golden coconut chicken curry perfumed with turmeric leaf and candlenut."},
    {"name": "Nasi Goreng", "reg": "javanese_sundanese", "ings": ["rice", "kecap manis", "belacan", "shallot", "garlic", "bird eye chili", "egg", "chicken", "scallion", "cucumber"], "techs": ["stir_fry", "sear"], "cook": 20, "blurb": "Smoky Javanese sweet-soy fried rice spiked with toasted terasi and crowned with a crispy fried egg."},
    {"name": "Soto Ayam", "reg": "javanese_sundanese", "ings": ["chicken", "turmeric", "lemongrass", "kaffir lime leaf", "candlenut", "shallot", "garlic", "rice noodle", "egg", "lime"], "techs": ["simmer", "boil"], "cook": 50, "blurb": "Golden Javanese turmeric-lemongrass chicken soup served over glass noodles with crisp shallots and lime."},
    {"name": "Ayam Betutu", "reg": "balinese_east_indo", "ings": ["chicken", "shallot", "garlic", "turmeric", "galangal", "ginger", "candlenut", "lemongrass", "bird eye chili", "belacan", "coconut oil"], "techs": ["marinate", "roast", "slow_simmer"], "cook": 90, "blurb": "Ceremonial Balinese chicken packed with fiery base genep spice paste and slow-roasted meltingly tender."},
    {"name": "Sate Lilit Bali", "reg": "balinese_east_indo", "ings": ["white fish", "coconut", "lemongrass", "kaffir lime leaf", "turmeric", "galangal", "shallot", "garlic", "palm sugar", "bird eye chili"], "techs": ["grill", "smoke"], "cook": 30, "blurb": "Fragrant Balinese spiced coconut-fish skewers wrapped around lemongrass stalks and grilled smoky."},

    # East Asia (15)
    {"name": "Mapo Tofu", "reg": "sichuan_chongqing", "ings": ["silken tofu", "ground pork", "doubanjiang", "sichuan peppercorn", "chili oil", "fermented black bean", "garlic", "ginger", "scallion", "shaoxing wine"], "techs": ["stir_fry", "simmer", "ferment"], "cook": 25, "blurb": "Silken tofu quivering in a fiery, numbing Chengdu chili-bean sauce with fragrant scallions."},
    {"name": "Kung Pao Chicken", "reg": "sichuan_chongqing", "ings": ["chicken", "peanut", "dried chili", "sichuan peppercorn", "soy sauce", "black vinegar", "shaoxing wine", "garlic", "ginger", "scallion", "cornstarch"], "techs": ["velvet", "stir_fry", "glaze"], "cook": 25, "blurb": "Velveted chicken wok-seared with roasted peanuts, blistered chilies, and tangy black vinegar."},
    {"name": "Hunan Cumin Beef", "reg": "hunan", "ings": ["beef", "cumin", "dried chili", "bird eye chili", "garlic", "ginger", "cilantro", "soy sauce", "shaoxing wine", "chili oil"], "techs": ["stir_fry", "sear"], "cook": 20, "blurb": "Blistering Hunan wok-seared beef crusted with toasted cumin, fresh chilies, and fragrant cilantro."},
    {"name": "Chairman Mao Red Braised Pork", "reg": "hunan", "ings": ["pork belly", "shaoxing wine", "dried chili", "star anise", "cinnamon", "bay leaf", "ginger", "sugar", "soy sauce"], "techs": ["braise", "glaze", "slow_simmer"], "cook": 90, "blurb": "Caramelized Hunan pork belly braised ruby-red with fiery chilies, star anise, and glossy sugar."},
    {"name": "Chinese Curry Chicken", "reg": "cantonese_hk", "ings": ["chicken", "curry powder", "soy sauce", "shaoxing wine", "coconut milk", "chicken stock", "ginger", "garlic", "onion", "potato", "scallion"], "techs": ["sear", "simmer"], "cook": 35, "blurb": "Hong Kong-style tender chicken and potatoes simmered in a velvety golden curry gravy."},
    {"name": "Char Siu", "reg": "cantonese_hk", "ings": ["pork", "hoisin sauce", "soy sauce", "dark soy sauce", "shaoxing wine", "honey", "five spice", "garlic", "fermented tofu"], "techs": ["marinate", "roast", "glaze"], "cook": 55, "blurb": "Cantonese honey-lacquered barbecue pork roasted smoky at the edges with five-spice and hoisin."},
    {"name": "Teochew Braised Duck", "reg": "teochew_fujian", "ings": ["duck", "soy sauce", "dark soy sauce", "galangal", "star anise", "cinnamon", "cloves", "garlic", "rock sugar", "rice vinegar"], "techs": ["braise", "slow_simmer"], "cook": 95, "blurb": "Silky Teochew master-stock duck perfumed with galangal and warm spices, served with garlic vinegar."},
    {"name": "Oyster Omelette", "reg": "teochew_fujian", "ings": ["oyster", "egg", "tapioca starch", "garlic", "scallion", "fish sauce", "cilantro", "chili paste"], "techs": ["sear", "stir_fry"], "cook": 15, "blurb": "Crisp-edged chewy Fujian-Teochew starch and egg pancake studded with plump sea oysters."},
    {"name": "Red-Braised Pork Belly", "reg": "jiangnan_shanghai", "ings": ["pork belly", "shaoxing wine", "soy sauce", "dark soy sauce", "sugar", "star anise", "cinnamon", "ginger", "scallion"], "techs": ["braise", "glaze", "slow_simmer"], "cook": 90, "blurb": "Glossy Shanghai hong shao rou lacquered in caramelized sugar, Shaoxing wine, and star anise."},
    {"name": "Scallion Oil Noodles", "reg": "jiangnan_shanghai", "ings": ["egg noodle", "scallion", "soy sauce", "dark soy sauce", "sugar", "vegetable oil"], "techs": ["boil", "sear", "glaze"], "cook": 20, "blurb": "Springy Shanghai wheat noodles slicked in deeply caramelized scallion oil and double soy."},
    {"name": "Peking Duck", "reg": "beijing_shandong", "ings": ["duck", "hoisin sauce", "five spice", "soy sauce", "shaoxing wine", "honey", "scallion", "cucumber", "flour"], "techs": ["marinate", "roast", "glaze"], "cook": 120, "blurb": "Glass-crisp Beijing roast duck carved into thin pancakes with sweet bean sauce and scallions."},
    {"name": "Zha Jiang Mian", "reg": "beijing_shandong", "ings": ["egg noodle", "ground pork", "fermented bean paste", "hoisin sauce", "cucumber", "bean sprout", "scallion", "ginger", "shaoxing wine"], "techs": ["stir_fry", "simmer", "boil"], "cook": 30, "blurb": "Chewy Beijing wheat noodles blanketed in rich, savory fried bean-paste pork sauce and crisp cucumber."},
    {"name": "Biang Biang Noodles", "reg": "shaanxi_xinjiang", "ings": ["flour", "chili oil", "black vinegar", "soy sauce", "garlic", "scallion", "bok choy", "dried chili", "cumin"], "techs": ["boil", "sear"], "cook": 30, "blurb": "Hand-pulled Xi'an belt noodles doused with sizzling garlic, chili flakes, and black vinegar."},
    {"name": "Xinjiang Cumin Lamb Skewers", "reg": "shaanxi_xinjiang", "ings": ["lamb", "cumin", "dried chili", "sichuan peppercorn", "onion", "garlic", "sesame seed"], "techs": ["marinate", "grill", "smoke"], "cook": 20, "blurb": "Charcoal-seared Uyghur lamb skewers crusted in fragrant toasted cumin and crushed red chilies."},
    {"name": "Crossing-the-Bridge Noodles", "reg": "yunnan", "ings": ["rice noodle", "chicken", "chicken stock", "pork", "mushroom", "chive", "bean sprout", "ginger", "scallion", "chili oil"], "techs": ["simmer", "poach"], "cook": 45, "blurb": "Steaming Yunnan golden chicken broth sealed beneath hot oil, poaching tender meats and rice noodles."},
    {"name": "Yunnan Wild Mushroom Stir-Fry", "reg": "yunnan", "ings": ["mushroom", "shiitake", "dried chili", "garlic", "ginger", "scallion", "soy sauce", "bacon"], "techs": ["stir_fry", "sear"], "cook": 20, "blurb": "High-heat Kunming forest mushrooms wok-seared with smoky cured ham, garlic, and blistered chilies."},
    {"name": "Three Cup Chicken", "reg": "taiwanese", "ings": ["chicken", "sesame oil", "soy sauce", "shaoxing wine", "ginger", "garlic", "thai basil", "sugar", "dried chili"], "techs": ["sear", "braise", "glaze"], "cook": 35, "blurb": "Taiwanese braised chicken lacquered in toasted sesame oil, rice wine, soy, and sweet basil."},
    {"name": "Taiwanese Beef Noodle Soup", "reg": "taiwanese", "ings": ["beef", "egg noodle", "doubanjiang", "soy sauce", "shaoxing wine", "star anise", "cinnamon", "ginger", "garlic", "tomato", "bok choy", "scallion"], "techs": ["braise", "simmer", "boil"], "cook": 120, "blurb": "Deeply aromatic Taipei spiced beef shank broth over chewy noodles and tender bok choy."},
    {"name": "Chicken Katsu Curry", "reg": "kanto_tokyo", "ings": ["chicken", "panko", "curry roux", "onion", "carrot", "potato", "short-grain rice", "egg", "flour", "ginger"], "techs": ["deep_fry", "simmer"], "cook": 45, "blurb": "Crisp panko-breaded chicken cutlet ladled with silky, warmly spiced Tokyo curry gravy."},
    {"name": "Oyakodon", "reg": "kanto_tokyo", "ings": ["chicken", "egg", "dashi", "soy sauce", "mirin", "onion", "short-grain rice", "scallion"], "techs": ["simmer", "poach"], "cook": 20, "blurb": "Tender chicken folded into softly set dashi-soy eggs over steaming short-grain rice."},
    {"name": "Osaka Okonomiyaki", "reg": "kansai_kyoto_osaka", "ings": ["cabbage", "pork belly", "flour", "dashi", "egg", "tonkatsu sauce", "mayonnaise", "katsuobushi", "scallion", "pickled ginger"], "techs": ["sear"], "cook": 25, "blurb": "Savory Osaka cabbage pancake griddled crisp with pork belly, smoky bonito, and tangy glaze."},
    {"name": "Takoyaki", "reg": "kansai_kyoto_osaka", "ings": ["octopus", "flour", "dashi", "egg", "scallion", "pickled ginger", "tonkatsu sauce", "mayonnaise", "katsuobushi", "nori"], "techs": ["sear"], "cook": 25, "blurb": "Crisp-shelled Osaka octopus spheres molten inside and crowned with dancing bonito flakes."},
    {"name": "Tonkotsu Ramen", "reg": "kyushu_okinawa", "ings": ["ramen noodle", "pork belly", "soy sauce", "garlic", "ginger", "scallion", "egg", "sesame oil", "mirin", "nori"], "techs": ["simmer", "braise", "boil"], "cook": 120, "blurb": "Rich, milky Hakata pork broth cradling springy noodles, braised chashu, and soft-yolk egg."},
    {"name": "Goya Chanpuru", "reg": "kyushu_okinawa", "ings": ["tofu", "pork belly", "egg", "soy sauce", "dashi", "katsuobushi", "sesame oil"], "techs": ["stir_fry", "sear"], "cook": 20, "blurb": "Okinawan bitter-melon stir-fry tossed briskly with crisp tofu, pork belly, egg, and smoky bonito."},
    {"name": "Sapporo Miso Ramen", "reg": "hokkaido_tohoku", "ings": ["ramen noodle", "miso", "ground pork", "butter", "corn", "garlic", "ginger", "scallion", "bean sprout", "sesame oil", "chicken stock"], "techs": ["stir_fry", "simmer", "boil"], "cook": 35, "blurb": "Hearty Hokkaido toasted-miso noodle broth topped with sweet corn, charred pork, and melting butter."},
    {"name": "Hokkaido Soup Curry", "reg": "hokkaido_tohoku", "ings": ["chicken", "chicken stock", "curry powder", "carrot", "potato", "bell pepper", "eggplant", "tomato", "garlic", "ginger"], "techs": ["simmer", "roast"], "cook": 55, "blurb": "Aromatic Sapporo brothy spice soup brimming with fall-off-the-bone chicken leg and roasted vegetables."},
    {"name": "Bibimbap", "reg": "seoul_gyeonggi", "ings": ["short-grain rice", "beef", "gochujang", "egg", "spinach", "carrot", "mushroom", "bean sprout", "sesame oil", "garlic", "soy sauce"], "techs": ["sear", "stir_fry"], "cook": 40, "blurb": "Warm rice crowned with seasoned greens, seared beef, fried egg, and fiery gochujang."},
    {"name": "Dwaeji Bulgogi", "reg": "seoul_gyeonggi", "ings": ["pork", "gochujang", "gochugaru", "soy sauce", "garlic", "ginger", "sesame oil", "asian pear", "scallion", "sugar"], "techs": ["marinate", "grill", "stir_fry"], "cook": 30, "blurb": "Fiery-sweet gochujang marinated pork charred crisp over high heat for lettuce wraps."},
    {"name": "Bossam Pork Wraps", "reg": "jeolla_busan_jeju", "ings": ["pork belly", "napa cabbage", "kimchi", "garlic", "ginger", "doenjang", "scallion", "gochujang", "sesame oil"], "techs": ["braise", "fold"], "cook": 90, "blurb": "Meltingly tender braised pork belly wrapped in crisp cabbage leaves with aged Jeolla kimchi."},
    {"name": "Haemul Pajeon", "reg": "jeolla_busan_jeju", "ings": ["shrimp", "calamari", "scallion", "flour", "egg", "soy sauce", "rice vinegar", "gochugaru", "sesame seed"], "techs": ["sear"], "cook": 20, "blurb": "Crisp Busan coastal seafood and scallion pancake dipped in tangy chili-soy vinegar."},

    # Mainland SEA (9)
    {"name": "Pad Thai", "reg": "central_thai", "ings": ["rice noodle", "shrimp", "tamarind", "fish sauce", "palm sugar", "egg", "peanut", "bean sprout", "lime", "scallion"], "techs": ["stir_fry", "glaze"], "cook": 25, "blurb": "Wok-tossed Bangkok rice noodles glazed in tangy tamarind, fish sauce, crushed peanuts, and lime."},
    {"name": "Thai Green Curry Chicken", "reg": "central_thai", "ings": ["chicken", "coconut milk", "green curry paste", "fish sauce", "palm sugar", "thai basil", "kaffir lime leaf", "bamboo shoot", "eggplant", "lime"], "techs": ["simmer", "temper"], "cook": 30, "blurb": "Velvety coconut milk simmered with vibrant green chili paste, chicken, and sweet Thai basil."},
    {"name": "Khao Soi", "reg": "northern_lanna_thai", "ings": ["egg noodle", "chicken", "coconut milk", "red curry paste", "curry powder", "turmeric", "shallot", "lime", "fish sauce", "cilantro", "chili oil"], "techs": ["simmer", "deep_fry"], "cook": 45, "blurb": "Chiang Mai golden coconut curry noodle soup crowned with crackling fried noodles and lime."},
    {"name": "Sai Ua Northern Thai Sausage", "reg": "northern_lanna_thai", "ings": ["ground pork", "lemongrass", "galangal", "kaffir lime leaf", "turmeric", "shallot", "garlic", "fish sauce", "dried chili"], "techs": ["grill", "smoke"], "cook": 35, "blurb": "Herbal Chiang Mai charcoal-grilled pork sausage bursting with lemongrass, turmeric, and lime leaf."},
    {"name": "Som Tum", "reg": "isan_lao", "ings": ["green mango", "lime", "fish sauce", "palm sugar", "bird eye chili", "garlic", "peanut", "tomato", "green bean", "dried shrimp"], "techs": ["raw_toss"], "cook": 15, "blurb": "Mortar-pounded Isan green papaya salad pulsing with lime, fiery bird's eye chili, and peanuts."},
    {"name": "Larb Gai", "reg": "isan_lao", "ings": ["chicken", "lime", "fish sauce", "shallot", "mint", "cilantro", "scallion", "bird eye chili", "rice"], "techs": ["stir_fry", "raw_toss"], "cook": 20, "blurb": "Bright Lao-Isan minced chicken salad tossed with toasted rice powder, lime, mint, and chili."},
    {"name": "Gaeng Massaman Chicken", "reg": "southern_thai", "ings": ["chicken", "coconut milk", "potato", "peanut", "tamarind", "palm sugar", "fish sauce", "cinnamon", "cardamom", "shallot"], "techs": ["braise", "simmer"], "cook": 60, "blurb": "Rich Southern Thai spiced coconut curry layered with roasted peanuts, tamarind, and warm cardamom."},
    {"name": "Khua Kling Southern Dry Curry", "reg": "southern_thai", "ings": ["ground pork", "lemongrass", "turmeric", "galangal", "kaffir lime leaf", "bird eye chili", "shrimp paste", "black pepper", "fish sauce"], "techs": ["stir_fry", "sear"], "cook": 25, "blurb": "Blistering dry-fried Southern Thai pork coated in fresh turmeric, black pepper, and shredded lime leaf."},
    {"name": "Pho Bo", "reg": "northern_vietnamese", "ings": ["rice noodle", "beef", "beef stock", "star anise", "cinnamon", "ginger", "onion", "fish sauce", "lime", "scallion", "cilantro"], "techs": ["simmer", "smoke", "boil"], "cook": 90, "blurb": "Clear Hanoi star-anise and charred-ginger beef broth ladled over silky rice noodles."},
    {"name": "Bun Cha Hanoi", "reg": "northern_vietnamese", "ings": ["pork belly", "ground pork", "rice noodle", "fish sauce", "lime", "sugar", "garlic", "mint", "cilantro", "bird eye chili"], "techs": ["marinate", "grill", "smoke"], "cook": 35, "blurb": "Charcoal-grilled caramelized pork patties and belly dipped in bright nuoc cham with cold noodles."},
    {"name": "Bun Bo Hue", "reg": "central_vietnamese", "ings": ["rice noodle", "beef", "pork", "lemongrass", "shrimp paste", "chili oil", "fish sauce", "achiote paste", "lime", "thai basil", "bean sprout"], "techs": ["simmer", "slow_simmer"], "cook": 100, "blurb": "Fiery lemongrass-and-shrimp-paste royal Hue beef noodle soup shimmering with crimson chili oil."},
    {"name": "Mi Quang", "reg": "central_vietnamese", "ings": ["rice noodle", "shrimp", "pork", "turmeric", "peanut", "shallot", "fish sauce", "lime", "mint", "chili oil"], "techs": ["simmer", "boil"], "cook": 45, "blurb": "Golden turmeric Da Nang noodles tossed in concentrated savory broth with prawns, pork, and peanuts."},
    {"name": "Banh Mi", "reg": "southern_vietnamese", "ings": ["bread", "pork", "carrot", "daikon", "cucumber", "cilantro", "jalapeno", "mayonnaise", "soy sauce", "rice vinegar"], "techs": ["bake", "pickle", "grill"], "cook": 25, "blurb": "Crackling Saigon baguette layered with savory grilled pork, tangy pickled daikon, and herbs."},
    {"name": "Com Tam Suon Nuong", "reg": "southern_vietnamese", "ings": ["pork", "rice", "lemongrass", "fish sauce", "garlic", "sugar", "scallion", "cucumber", "tomato", "egg"], "techs": ["marinate", "grill"], "cook": 35, "blurb": "Saigon broken rice topped with smoky lemongrass-glazed grilled pork chop and scallion oil."},
    {"name": "Chicken Adobo", "reg": "filipino", "ings": ["chicken", "soy sauce", "vinegar", "garlic", "bay leaf", "black pepper", "brown sugar"], "techs": ["braise", "simmer", "glaze"], "cook": 45, "blurb": "Savory-tangy Filipino chicken braised tender in cane vinegar, soy sauce, crushed garlic, and bay."},
    {"name": "Pork Sinigang", "reg": "filipino", "ings": ["pork belly", "tamarind", "tomato", "onion", "daikon", "green bean", "water spinach", "fish sauce", "green chili"], "techs": ["simmer"], "cook": 60, "blurb": "Bright, comforting Filipino sour tamarind pork broth brimming with tender radish and greens."},
    {"name": "Mohinga", "reg": "burmese_cambodian", "ings": ["rice noodle", "white fish", "lemongrass", "ginger", "garlic", "shallot", "turmeric", "fish sauce", "chickpea flour", "lime", "cilantro"], "techs": ["simmer", "boil"], "cook": 55, "blurb": "Beloved Burmese aromatic catfish and roasted-chickpea lemongrass broth over fine rice noodles."},
    {"name": "Fish Amok", "reg": "burmese_cambodian", "ings": ["white fish", "coconut milk", "lemongrass", "galangal", "turmeric", "kaffir lime leaf", "shrimp paste", "fish sauce", "egg", "palm sugar"], "techs": ["steam", "simmer"], "cook": 40, "blurb": "Silky Cambodian steamed coconut fish custard perfumed with golden kroeung spice paste."},

    # Europe (17)
    {"name": "Risotto alla Milanese", "reg": "piedmont_lombardy", "ings": ["arborio rice", "saffron", "butter", "parmesan", "white wine", "onion", "chicken stock"], "techs": ["simmer", "emulsify"], "cook": 35, "blurb": "Velvety golden Milanese saffron risotto finished to a rippling shine with butter and Parmigiano."},
    {"name": "Osso Buco alla Milanese", "reg": "piedmont_lombardy", "ings": ["beef", "white wine", "tomato", "carrot", "celery", "onion", "butter", "lemon", "parsley", "garlic"], "techs": ["braise", "slow_simmer"], "cook": 120, "blurb": "Fork-tender Lombard braised shanks brightened at the table with crisp lemon-parsley gremolata."},
    {"name": "Tagliatelle al Ragu Bolognese", "reg": "emilia_romagna", "ings": ["pasta", "ground beef", "ground pork", "pancetta", "tomato", "milk", "white wine", "carrot", "celery", "onion", "parmesan"], "techs": ["braise", "slow_simmer"], "cook": 120, "blurb": "Rich, silky Emilia-Romagna meat sauce gently simmered with milk and wine over egg ribbons."},
    {"name": "Pesto alla Genovese", "reg": "veneto_liguria", "ings": ["pasta", "basil", "pine nut", "parmesan", "pecorino", "garlic", "olive oil"], "techs": ["boil", "emulsify"], "cook": 20, "blurb": "Vibrant Ligurian sweet basil, toasted pine nut, and aged cheese emulsion tossed with pasta."},
    {"name": "Cacio e Pepe", "reg": "tuscan_roman", "ings": ["pasta", "pecorino", "black pepper", "olive oil"], "techs": ["boil", "emulsify"], "cook": 20, "blurb": "Glossy Roman spaghetti bound in sharp Pecorino Romano and freshly cracked toasted black pepper."},
    {"name": "Pasta alla Carbonara", "reg": "tuscan_roman", "ings": ["pasta", "guanciale", "egg yolk", "pecorino", "black pepper"], "techs": ["boil", "sear", "emulsify"], "cook": 20, "blurb": "Silky Roman pasta emulsified with cured guanciale, glossy egg yolks, and sharp Pecorino."},
    {"name": "Pizza Margherita", "reg": "neapolitan", "ings": ["flour", "tomato", "mozzarella", "basil", "olive oil", "yeast"], "techs": ["ferment", "bake"], "cook": 25, "blurb": "Blistered Neapolitan hearth dough topped with sweet San Marzano tomatoes, mozzarella, and basil."},
    {"name": "Eggplant Parmigiana", "reg": "neapolitan", "ings": ["eggplant", "tomato sauce", "mozzarella", "parmesan", "basil", "olive oil", "garlic"], "techs": ["bake", "sear"], "cook": 65, "blurb": "Golden layered Southern Italian eggplant baked bubbling with sweet tomato sauce and melted cheese."},
    {"name": "Pasta alla Norma", "reg": "sicilian_sardinian", "ings": ["pasta", "eggplant", "tomato", "ricotta", "basil", "garlic", "olive oil", "red pepper flakes"], "techs": ["sear", "simmer", "boil"], "cook": 35, "blurb": "Catania's jewel: fried eggplant, sweet tomato-basil sauce, and snowy salted ricotta over pasta."},
    {"name": "Sicilian Caponata", "reg": "sicilian_sardinian", "ings": ["eggplant", "tomato", "celery", "olive", "caper", "pine nut", "vinegar", "sugar", "olive oil", "basil"], "techs": ["sear", "simmer"], "cook": 45, "blurb": "Sweet-and-sour agrodolce Sicilian eggplant medley studded with green olives, capers, and pine nuts."},
    {"name": "Coq au Vin", "reg": "parisian_burgundy", "ings": ["chicken", "red wine", "bacon", "mushroom", "shallot", "carrot", "garlic", "thyme", "butter", "chicken stock"], "techs": ["braise", "slow_simmer", "reduce"], "cook": 95, "blurb": "Burgundian chicken slow-braised in silky red wine with crisp lardons, shallots, and mushrooms."},
    {"name": "Chicken Fricassee", "reg": "parisian_burgundy", "ings": ["chicken", "butter", "heavy cream", "white wine", "mushroom", "shallot", "garlic", "thyme", "chicken stock", "lemon"], "techs": ["sear", "braise", "simmer"], "cook": 50, "blurb": "Velvety French country chicken gently braised in white wine, cream, mushrooms, and fresh thyme."},
    {"name": "Galette Bretonne", "reg": "normandy_brittany", "ings": ["flour", "egg", "ham", "gruyere", "butter", "milk"], "techs": ["sear"], "cook": 20, "blurb": "Crisp lacy Brittany buckwheat crepe folded around melted Gruyere, savory ham, and a runny egg."},
    {"name": "Normandy Cider Chicken", "reg": "normandy_brittany", "ings": ["chicken", "apple cider", "creme fraiche", "butter", "apple", "shallot", "thyme", "brandy"], "techs": ["sear", "braise", "simmer"], "cook": 50, "blurb": "Tender Norman chicken braised in crisp orchard cider, caramelized apples, and velvety creme fraiche."},
    {"name": "Bouillabaisse", "reg": "provencal", "ings": ["white fish", "shrimp", "mussel", "fennel", "tomato", "saffron", "orange", "garlic", "olive oil", "thyme"], "techs": ["simmer", "reduce"], "cook": 60, "blurb": "Sun-drenched Marseille saffron, fennel, and orange-peel seafood stew served with garlicky rouille."},
    {"name": "Ratatouille Provencale", "reg": "provencal", "ings": ["eggplant", "zucchini", "bell pepper", "tomato", "onion", "garlic", "olive oil", "herbes de provence", "basil"], "techs": ["roast", "simmer"], "cook": 60, "blurb": "Melting Provençal summer vegetables slow-stewed in olive oil with thyme, garlic, and sweet basil."},
    {"name": "Choucroute Garnie", "reg": "alsatian_alpine", "ings": ["cabbage", "sausage", "bacon", "pork", "white wine", "juniper berry", "caraway seed", "potato", "onion"], "techs": ["braise", "ferment", "slow_simmer"], "cook": 90, "blurb": "Alsatian Riesling-braised sauerkraut perfumed with juniper and crowned with smoked sausages and pork."},
    {"name": "Tartiflette Savoyarde", "reg": "alsatian_alpine", "ings": ["potato", "bacon", "onion", "white wine", "brie", "heavy cream", "garlic", "butter"], "techs": ["bake", "roast"], "cook": 55, "blurb": "Bubbling Alpine gratin of golden potatoes, crisp lardons, white wine, and molten mountain cheese."},
    {"name": "Bacalao al Pil Pil", "reg": "basque_galician", "ings": ["white fish", "olive oil", "garlic", "dried chili"], "techs": ["poach", "emulsify"], "cook": 30, "blurb": "Silky Basque salt cod gently confited in garlicky olive oil swirled into a glossy golden emulsion."},
    {"name": "Pulpo a la Gallega", "reg": "basque_galician", "ings": ["octopus", "potato", "smoked paprika", "olive oil"], "techs": ["boil"], "cook": 55, "blurb": "Tender Galician sliced octopus over warm potatoes dusted with smoky pimenton and fruity olive oil."},
    {"name": "Paella Valenciana", "reg": "catalan_valencian", "ings": ["arborio rice", "chicken", "saffron", "smoked paprika", "tomato", "green bean", "olive oil", "garlic", "rosemary", "lemon"], "techs": ["sear", "simmer"], "cook": 50, "blurb": "Saffron-tinted Valencian rice cooked wide and thin to a crackling caramelized socarrat crust."},
    {"name": "Gazpacho Andaluz", "reg": "andalusian_castilian", "ings": ["tomato", "cucumber", "bell pepper", "garlic", "bread", "olive oil", "sherry", "onion"], "techs": ["raw_toss", "emulsify"], "cook": 15, "blurb": "Chilled velvet Seville soup of ripe tomatoes, cucumber, sherry vinegar, and grassy olive oil."},
    {"name": "Bacalhau a Bras", "reg": "portuguese", "ings": ["white fish", "potato", "egg", "onion", "garlic", "olive oil", "olive", "parsley"], "techs": ["sear", "stir_fry"], "cook": 35, "blurb": "Beloved Lisbon shredded salt cod folded with crisp matchstick potatoes, soft eggs, and black olives."},
    {"name": "Caldo Verde", "reg": "portuguese", "ings": ["potato", "kale", "chorizo", "onion", "garlic", "olive oil"], "techs": ["simmer"], "cook": 35, "blurb": "Velvety Northern Portuguese potato soup ribboned with tender greens and smoky chourico."},
    {"name": "Moussaka", "reg": "greek_cretan", "ings": ["eggplant", "ground lamb", "tomato", "cinnamon", "onion", "garlic", "milk", "butter", "flour", "nutmeg", "olive oil"], "techs": ["roast", "braise", "bake"], "cook": 90, "blurb": "Layered Aegean roasted eggplant and cinnamon-spiced lamb crowned with golden nutmeg bechamel."},
    {"name": "Khachapuri Adjaruli", "reg": "georgian_caucasian", "ings": ["flour", "mozzarella", "feta", "egg", "butter", "milk", "yeast"], "techs": ["ferment", "bake"], "cook": 45, "blurb": "Boat-shaped Georgian hearth bread brimming with molten tangy cheese, butter, and a golden yolk."},
    {"name": "Chicken Shkmeruli", "reg": "georgian_caucasian", "ings": ["chicken", "garlic", "milk", "butter", "cilantro", "coriander spice", "fenugreek"], "techs": ["sear", "simmer"], "cook": 35, "blurb": "Crisp pan-pressed Georgian chicken bathed in an intoxicating, sizzling roasted-garlic cream sauce."},
    {"name": "Linzer Tarts", "reg": "central_nordic_british", "ings": ["flour", "butter", "almond", "sugar", "egg yolk", "cinnamon", "raspberry", "lemon"], "techs": ["bake"], "cook": 45, "blurb": "Spiced Austrian almond-shortbread lattice tarts filled with jewel-bright raspberry jam."},
    {"name": "Wiener Schnitzel", "reg": "central_nordic_british", "ings": ["pork", "flour", "egg", "breadcrumbs", "butter", "lemon", "parsley"], "techs": ["deep_fry", "sear"], "cook": 25, "blurb": "Paper-thin Viennese cutlet fried billowing golden-crisp and served with bright lemon wedges."},

    # MENA & Africa (10)
    {"name": "Kibbeh Bil Sanieh", "reg": "lebanese_syrian", "ings": ["bulgur", "ground lamb", "onion", "pine nut", "baharat", "cinnamon", "olive oil", "mint"], "techs": ["bake", "sear"], "cook": 60, "blurb": "Crisp Levantine baked bulgur-and-lamb pie layered with spiced toasted pine nuts and sweet onions."},
    {"name": "Shish Tawook", "reg": "lebanese_syrian", "ings": ["chicken", "yogurt", "garlic", "lemon", "olive oil", "paprika", "cumin", "cinnamon", "tomato paste"], "techs": ["marinate", "grill", "smoke"], "cook": 25, "blurb": "Garlicky lemon-yogurt marinated Lebanese chicken skewers blistered over charcoal."},
    {"name": "Palestinian Musakhan", "reg": "palestinian_jordanian", "ings": ["chicken", "sumac", "onion", "olive oil", "flatbread", "pine nut", "allspice", "cinnamon", "cardamom"], "techs": ["roast", "bake"], "cook": 70, "blurb": "Sumac-rubbed roast chicken and deeply caramelized onions piled over olive-oil soaked taboon bread."},
    {"name": "Maqluba", "reg": "palestinian_jordanian", "ings": ["chicken", "rice", "eggplant", "cauliflower", "tomato", "allspice", "cinnamon", "turmeric", "cardamom", "pine nut"], "techs": ["sear", "braise", "steam"], "cook": 75, "blurb": "Dramatic upside-down Levantine spiced rice cake layered with golden eggplant and tender chicken."},
    {"name": "Imam Bayildi", "reg": "istanbul_aegean_turkish", "ings": ["eggplant", "olive oil", "onion", "tomato", "garlic", "parsley", "sugar", "lemon"], "techs": ["braise", "bake"], "cook": 65, "blurb": "Whole Aegean eggplants braised meltingly soft in olive oil with sweet caramelized onions and tomatoes."},
    {"name": "Manti Turkish Dumplings", "reg": "istanbul_aegean_turkish", "ings": ["flour", "ground beef", "onion", "yogurt", "garlic", "butter", "aleppo pepper", "mint", "sumac"], "techs": ["fold", "boil"], "cook": 55, "blurb": "Tiny pinched Anatolian beef dumplings crowned with garlicky yogurt and sizzling Aleppo-pepper butter."},
    {"name": "Adana Kebab", "reg": "gaziantep_anatolian", "ings": ["ground lamb", "aleppo pepper", "red pepper paste", "sumac", "onion", "garlic", "parsley", "flatbread"], "techs": ["grill", "smoke"], "cook": 25, "blurb": "Hand-minced Southeastern Anatolian lamb skewers rich with smoky Urfa chili and sumac."},
    {"name": "Lahmacun", "reg": "gaziantep_anatolian", "ings": ["flour", "ground lamb", "tomato", "bell pepper", "red pepper paste", "aleppo pepper", "parsley", "onion", "lemon"], "techs": ["bake"], "cook": 30, "blurb": "Paper-thin crisp Gaziantep flatbread baked with spiced minced lamb, pepper paste, and herbs."},
    {"name": "Ghormeh Sabzi", "reg": "persian_iranian", "ings": ["lamb", "parsley", "cilantro", "fenugreek", "scallion", "dried lime", "kidney bean", "turmeric", "onion"], "techs": ["braise", "slow_simmer"], "cook": 120, "blurb": "Beloved Persian herb stew slow-simmered dark with fenugreek, tangy dried limes, and tender lamb."},
    {"name": "Fesenjan", "reg": "persian_iranian", "ings": ["chicken", "walnut", "pomegranate molasses", "onion", "turmeric", "cinnamon", "saffron", "sugar"], "techs": ["braise", "slow_simmer"], "cook": 95, "blurb": "Jewel-rich Persian chicken stew velvety with toasted ground walnuts and tart pomegranate molasses."},
    {"name": "Moroccan Chicken Tagine", "reg": "moroccan", "ings": ["chicken", "preserved lemon", "olive", "saffron", "ginger", "turmeric", "garlic", "onion", "cilantro", "olive oil"], "techs": ["braise", "slow_simmer"], "cook": 70, "blurb": "Aromatic clay-pot braised chicken perfumed with saffron, ginger, briny olives, and preserved lemon."},
    {"name": "Moroccan Lamb Couscous", "reg": "moroccan", "ings": ["lamb", "couscous", "chickpea", "carrot", "zucchini", "butternut squash", "ras el hanout", "saffron", "cinnamon", "onion"], "techs": ["braise", "steam"], "cook": 95, "blurb": "Fluffy steamed couscous bathed in fragrant spiced lamb broth, tender squash, and chickpeas."},
    {"name": "Egyptian Koshari", "reg": "tunisian_egyptian", "ings": ["rice", "lentil", "pasta", "chickpea", "tomato", "garlic", "cumin", "vinegar", "onion", "dried chili"], "techs": ["boil", "simmer", "deep_fry"], "cook": 50, "blurb": "Cairo's iconic comforting street bowl of lentils, rice, pasta, spiced tomato-vinegar sauce, and crispy onions."},
    {"name": "Tunisian Shakshuka", "reg": "tunisian_egyptian", "ings": ["egg", "tomato", "bell pepper", "harissa", "caraway seed", "cumin", "garlic", "onion", "olive oil", "cilantro"], "techs": ["simmer", "poach"], "cook": 25, "blurb": "Eggs gently poached in a fiery harissa, caraway, and charred-pepper Tunisian tomato skillet."},
    {"name": "Jollof Rice", "reg": "nigerian_ghanaian", "ings": ["rice", "tomato", "bell pepper", "habanero", "onion", "tomato paste", "ginger", "garlic", "thyme", "bay leaf", "curry powder"], "techs": ["sear", "simmer", "steam"], "cook": 55, "blurb": "Smoky West African party rice steamed red in roasted bell pepper, tomato, ginger, and Scotch bonnet."},
    {"name": "Egusi Soup", "reg": "nigerian_ghanaian", "ings": ["egusi", "palm oil", "beef", "spinach", "dried shrimp", "habanero", "onion", "tomato", "garlic"], "techs": ["simmer", "braise"], "cook": 55, "blurb": "Rich, velvety Nigerian toasted melon-seed stew simmered with red palm oil, greens, and tender meat."},
    {"name": "Thieboudienne", "reg": "senegalese_sahelian", "ings": ["white fish", "rice", "tomato paste", "cassava", "carrot", "cabbage", "eggplant", "habanero", "parsley", "garlic", "lime"], "techs": ["sear", "braise", "simmer"], "cook": 75, "blurb": "Senegal's celebratory stuffed-fish and broken-rice stew infused with rof herbs and smoky tomato."},
    {"name": "Chicken Yassa", "reg": "senegalese_sahelian", "ings": ["chicken", "onion", "lime", "dijon mustard", "habanero", "garlic", "olive", "thyme"], "techs": ["marinate", "grill", "simmer"], "cook": 55, "blurb": "Bright Senegalese grilled chicken braised in a mountain of tangy lime, Dijon, and caramelized onions."},
    {"name": "Doro Wat", "reg": "ethiopian_eritrean", "ings": ["chicken", "berbere", "onion", "ghee", "garlic", "ginger", "egg", "cardamom", "lemon"], "techs": ["braise", "slow_simmer"], "cook": 95, "blurb": "Deep crimson Ethiopian spiced chicken stew slow-cooked with sweet caramelized onions and spiced butter."},
    {"name": "Misir Wat", "reg": "ethiopian_eritrean", "ings": ["lentil", "berbere", "onion", "ghee", "garlic", "ginger", "tomato paste"], "techs": ["simmer", "slow_simmer"], "cook": 45, "blurb": "Velvety Ethiopian red lentils simmered rich with warming berbere chili spice and garlic."},

    # Americas (11)
    {"name": "Oaxacan Mole Negro", "reg": "oaxacan", "ings": ["chicken", "ancho chili", "pasilla chili", "chocolate", "tomato", "sesame seed", "almond", "peanut", "cinnamon", "cloves", "plantain", "garlic"], "techs": ["roast", "braise", "slow_simmer"], "cook": 120, "blurb": "Velvety, complex Oaxacan dark chili-and-chocolate sauce draped over tender braised chicken."},
    {"name": "Tlayuda Oaxaquena", "reg": "oaxacan", "ings": ["corn tortilla", "black bean", "oaxaca cheese", "avocado", "cabbage", "tomato", "pork", "lard"], "techs": ["grill", "sear"], "cook": 25, "blurb": "Crisp charcoal-toasted giant Oaxacan tortilla layered with black bean paste, melting quesillo, and avocado."},
    {"name": "Cochinita Pibil", "reg": "yucatecan", "ings": ["pork", "achiote paste", "orange", "lime", "habanero", "red onion", "garlic", "oregano", "cumin", "allspice"], "techs": ["marinate", "braise", "slow_simmer"], "cook": 150, "blurb": "Yucatecan citrus-and-achiote marinated pork slow-roasted tender and crowned with pickled red onions."},
    {"name": "Sopa de Lima", "reg": "yucatecan", "ings": ["chicken", "lime", "chicken stock", "corn tortilla", "tomato", "bell pepper", "onion", "garlic", "oregano", "cilantro"], "techs": ["simmer", "deep_fry"], "cook": 40, "blurb": "Bright, aromatic Merida lime-and-shredded-chicken broth topped with crisp tortilla strips."},
    {"name": "Baja Fish Tacos", "reg": "northern_baja_mexican", "ings": ["white fish", "corn tortilla", "cabbage", "lime", "sour cream", "mayonnaise", "cilantro", "flour", "jalapeno"], "techs": ["deep_fry", "fold"], "cook": 25, "blurb": "Crisp beer-battered Ensenada fish nestled in warm corn tortillas with crunchy slaw and tangy crema."},
    {"name": "Carne Asada Tacos", "reg": "northern_baja_mexican", "ings": ["beef", "lime", "orange", "cilantro", "garlic", "cumin", "corn tortilla", "avocado", "onion", "jalapeno"], "techs": ["marinate", "grill", "smoke"], "cook": 30, "blurb": "Mesquite-charred Northern Mexican citrus-marinated steak chopped onto warm tortillas with salsa."},
    {"name": "Tacos al Pastor", "reg": "central_cdmx_mexican", "ings": ["pork", "pineapple", "achiote paste", "guajillo chili", "corn tortilla", "onion", "cilantro", "lime", "vinegar", "garlic", "oregano"], "techs": ["marinate", "grill", "smoke"], "cook": 45, "blurb": "Mexico City spit-charred achiote-chili pork shaved with caramelized pineapple onto warm tortillas."},
    {"name": "Pozole Rojo", "reg": "central_cdmx_mexican", "ings": ["pork", "hominy", "guajillo chili", "ancho chili", "garlic", "onion", "oregano", "radish", "cabbage", "lime"], "techs": ["braise", "simmer", "slow_simmer"], "cook": 110, "blurb": "Vibrant Central Mexican crimson chili pork-and-hominy soup crowned with crisp radish and lime."},
    {"name": "Peruvian Ceviche Clasico", "reg": "peruvian_nikkei", "ings": ["white fish", "lime", "red onion", "habanero", "cilantro", "sweet potato", "corn", "garlic", "ginger"], "techs": ["raw_toss", "pickle"], "cook": 20, "blurb": "Electric Lima fresh fish cured instantly in bright tiger's milk lime, chili, and crisp red onion."},
    {"name": "Lomo Saltado", "reg": "peruvian_nikkei", "ings": ["beef", "soy sauce", "vinegar", "red onion", "tomato", "potato", "cilantro", "garlic", "cumin", "rice"], "techs": ["stir_fry", "sear", "deep_fry"], "cook": 25, "blurb": "Smoky wok-seared Peruvian-Chinese beef strips tossed with tomato, red onion, soy, and crisp fries."},
    {"name": "Feijoada Brasileira", "reg": "brazilian_argentine", "ings": ["black bean", "pork", "bacon", "sausage", "garlic", "onion", "bay leaf", "orange", "rice"], "techs": ["braise", "slow_simmer"], "cook": 120, "blurb": "Deep, smoky Rio black-bean and salted-pork stew served with bright orange slices and steamed rice."},
    {"name": "Argentine Beef Empanadas", "reg": "brazilian_argentine", "ings": ["ground beef", "flour", "onion", "paprika", "cumin", "olive", "egg", "butter", "scallion"], "techs": ["fold", "bake"], "cook": 50, "blurb": "Golden crimped Buenos Aires pastries filled with juicy cumin-spiced beef, olives, and hard-boiled egg."},
    {"name": "Jamaican Jerk Chicken", "reg": "jamaican_caribbean", "ings": ["chicken", "allspice", "habanero", "thyme", "scallion", "garlic", "ginger", "brown sugar", "soy sauce", "lime", "cinnamon"], "techs": ["marinate", "grill", "smoke"], "cook": 45, "blurb": "Fiery Kingston pimento-allspice, thyme, and Scotch-bonnet chicken charred smoky over open flame."},
    {"name": "Cuban Ropa Vieja", "reg": "cuban_puerto_rican", "ings": ["beef", "bell pepper", "tomato", "onion", "garlic", "cumin", "oregano", "olive", "caper", "white wine"], "techs": ["braise", "slow_simmer"], "cook": 120, "blurb": "Shredded Havana flank steak slow-braised in sweet bell peppers, tomato sofrito, cumin, and olives."},
    {"name": "Chicken and Andouille Gumbo", "reg": "cajun_creole", "ings": ["chicken", "sausage", "okra", "celery", "bell pepper", "onion", "garlic", "flour", "chicken stock", "thyme", "file powder", "rice"], "techs": ["braise", "simmer", "slow_simmer"], "cook": 90, "blurb": "Deep chocolate-roux Louisiana gumbo brimming with smoky andouille, tender chicken, and holy trinity."},
    {"name": "Shrimp and Grits", "reg": "american_southern_bbq", "ings": ["shrimp", "cornmeal", "bacon", "cheddar", "butter", "heavy cream", "garlic", "lemon", "scallion", "paprika"], "techs": ["sear", "simmer"], "cook": 30, "blurb": "Creamy Lowcountry stone-ground cheddar grits topped with smoky bacon and sizzling spiced shrimp."},
    {"name": "New England Clam Chowder", "reg": "new_england_classic_us", "ings": ["clam", "potato", "bacon", "heavy cream", "butter", "onion", "celery", "thyme", "bay leaf", "flour"], "techs": ["simmer"], "cook": 45, "blurb": "Velvety coastal cream chowder rich with sweet clams, smoky salt pork, tender potatoes, and thyme."},
]


def load_scraped_v4_records() -> List[Dict]:
    """Load freshly harvested 40-site JSON-LD + Wikibooks recipes with high catalog priority."""
    out: List[Dict] = []
    if not SCRAPED_V4_PATH.exists():
        print(f"  [WARN] {SCRAPED_V4_PATH} not found!")
        return out
    with open(SCRAPED_V4_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            title = str(rec.get("title") or "").strip()
            ings = rec.get("ingredients") or []
            if not title or len(ings) < 3:
                continue
            c_hint = " ".join(filter(None, [
                str(rec.get("cuisineHint") or ""),
                str(rec.get("categoryHint") or ""),
                str(rec.get("keywordsHint") or ""),
            ]))
            cook_m = rec.get("cookMinutes")
            out.append({
                "title": title,
                "raw_ings": ings,
                "raw_cuisine": c_hint,
                "instructions": str(rec.get("instructions") or ""),
                "total_time": f"{cook_m} minutes" if cook_m else "",
                "description": "",
                "source": str(rec.get("source") or "scraped_v4"),
                "popularity": 3.6,
                "target_regions": rec.get("targetRegions") or [],
            })
    print(f"  Loaded freshly harvested scraped_v4.jsonl: {len(out):,} hyper-regional recipes!")
    return out


def parse_corbt_batch_v4(texts: List[str]) -> List[Tuple]:
    out: List[Tuple] = []
    for txt in texts:
        if not txt or "Ingredients:" not in txt:
            continue
        first_nl = txt.find("\n")
        if first_nl < 3:
            continue
        raw_title = txt[:first_nl].strip()
        title = BC3.clean_display_title(raw_title)
        if len(title) < 4 or len(title) > 58 or BC.JUNK_TITLE_RE.search(title):
            continue
        ing_pos = txt.find("Ingredients:")
        dir_pos = txt.find("Directions:", ing_pos)
        if dir_pos < 0:
            dir_pos = txt.find("Instructions:", ing_pos)
        ing_block = txt[ing_pos + 12 : dir_pos if dir_pos > 0 else len(txt)]
        instr = txt[dir_pos + 11 : dir_pos + 700] if dir_pos > 0 else ""

        raw_ings = [ln.lstrip("-•* \t").strip() for ln in ing_block.splitlines() if ln.strip()]
        if len(raw_ings) < 3 or len(raw_ings) > 22:
            continue

        ings: List[str] = []
        seen: Set[str] = set()
        has_spam_ing = False
        for ri in raw_ings:
            if not has_spam_ing and BC2.CATALOG_SPAM_ING_RE.search(ri):
                has_spam_ing = True
            ci = MV.canonicalize_ingredient_v6(ri)
            if ci and ci not in seen:
                seen.add(ci)
                ings.append(ci)
        if len(ings) < 3 or MV.is_non_dish(title, ings):
            continue

        reg_idx = classify_region_84(title, "", ings)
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
            and BC3.is_readable_latin_title(title)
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


def stream_corbt_v4(n_workers: int = 8) -> List[Tuple]:
    shards = sorted(CORBT_DIR.glob("train_*.parquet"))
    if not shards:
        return []
    print(f"  Streaming {len(shards)} corbt/all-recipes shards into {N_REGIONS} regions across {n_workers} workers ...")

    def batch_iter():
        for spath in shards:
            pf = pq.ParquetFile(spath)
            for batch in pf.iter_batches(batch_size=8192, columns=["input"]):
                yield batch.column(0).to_pylist()

    all_rows: List[Tuple] = []
    reg_seen = [0] * N_REGIONS
    PER_REG_CAP = 20_000
    raw_batches = 0
    t0 = time.time()

    with mp.Pool(processes=n_workers) as pool:
        for res in pool.imap_unordered(parse_corbt_batch_v4, batch_iter(), chunksize=2):
            raw_batches += 1
            for row in res:
                ri = row[2]
                if reg_seen[ri] < PER_REG_CAP:
                    all_rows.append(row)
                    reg_seen[ri] += 1
            if raw_batches % 75 == 0:
                print(f"    processed ~{raw_batches * 8192:,} corbt rows -> kept {len(all_rows):,} ({time.time()-t0:.1f}s)", flush=True)
    print(f"  Finished corbt stream: {len(all_rows):,} {N_REGIONS}-region classified recipes ({time.time()-t0:.1f}s)")
    return all_rows


def main() -> None:
    t_start = time.time()
    print(f"=== Step 1: Loading Scraped V4 ({SCRAPED_V4_PATH.name}) + Multilingual HF + Existing Curated Datasets ===")
    scraped_v4 = load_scraped_v4_records()
    multi_raw = BC3.load_multilingual_and_web_records()
    for r in multi_raw:
        r["target_regions"] = []
    existing_raw = BC.load_all_raw_recipes()
    for r in existing_raw:
        r["target_regions"] = []

    all_curated_raw = scraped_v4 + multi_raw + existing_raw
    print(f"  Total non-corbt raw recipes to classify into {N_REGIONS} regions: {len(all_curated_raw):,}")

    curated_parsed: List[Tuple] = []
    for rec in all_curated_raw:
        raw_t = rec["title"]
        is_non_latin = any(ord(c) > 0x024F for c in raw_t)
        title = raw_t.strip() if is_non_latin else BC3.clean_display_title(raw_t)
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

        reg_idx = classify_region_84(title, rec.get("raw_cuisine", ""), ings, rec.get("target_regions"))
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
            and BC3.is_readable_latin_title(title)
            and not re.search(r"[:;/\\()\[\]\"0-9]", title)
            and len(ings) >= 4
        )
        pop = float(rec.get("popularity", 2.0)) + (0.7 if 5 <= len(ings) <= 12 else 0.0)
        curated_parsed.append((
            title, BC.norm_title_key(title), reg_idx, ings, techs, textures,
            fmt_idx, base_idx, course_idx, craft_idx, flavor, cook_mins, veg,
            is_cat_clean, pop, rec.get("description", ""),
        ))

    print(f"  Classified scraped_v4 + multilingual + curated recipes: {len(curated_parsed):,}")

    print(f"\n=== Step 2: Streaming 2.14M corbt/all-recipes into {N_REGIONS} regions ===")
    corbt_parsed = stream_corbt_v4(n_workers=8)

    ing_counter: collections.Counter = collections.Counter()
    reg_counts = [0] * N_REGIONS
    for r in curated_parsed:
        reg_counts[r[2]] += 1
        for ci in r[3]:
            ing_counter[ci] += 1
    for r in corbt_parsed:
        reg_counts[r[2]] += 1
        for ci in r[3]:
            ing_counter[ci] += 1

    total_classified = len(curated_parsed) + len(corbt_parsed)
    print(f"\n  TOTAL {N_REGIONS}-REGION TRAINING CORPUS: {total_classified:,} real recipes!")
    for idx, reg in enumerate(REGIONS):
        print(f"    [{idx:2d}] {reg['shortName']:18s} ({reg['macroRegion']:17s}): {reg_counts[idx]:6,d}")

    # -----------------------------------------------------------------------
    # Step 3: Build 960 canonical multilingual ingredient vocab (D_struct=1024, D_in=1280)
    # -----------------------------------------------------------------------
    print("\n=== Step 3: Building 960-ingredient multilingual vocab (D_struct=1024, D_in=1280) ===")
    must_keep: Set[str] = set()
    for reg in REGIONS:
        for s in reg.get("signatureIngredients", []):
            c = MV.canonicalize_ingredient_v6(s)
            if c:
                must_keep.add(c)
    for anc in HYPER_ANCHORS_84:
        must_keep.update(anc["ings"])
    must_keep.update(T.INGREDIENT_SENSORY.keys())

    selected_ings: List[str] = []
    seen_vocab: Set[str] = set()
    for ing in sorted(must_keep):
        if ing and ing not in seen_vocab and 2 <= len(ing) <= 26 and not re.search(r"[^a-z\s'-]", ing):
            seen_vocab.add(ing)
            selected_ings.append(ing)
    for ing, cnt in ing_counter.most_common(3000):
        if len(selected_ings) >= 960:
            break
        if ing in seen_vocab:
            continue
        if len(ing) < 2 or len(ing) > 24 or re.search(r"[^a-z\s'-]", ing):
            continue
        if ing in {"salt pepper", "salt and pepper", "pepper", "salt", "water", "oil"}:
            continue
        if cnt < 10:
            break
        seen_vocab.add(ing)
        selected_ings.append(ing)

    assert len(selected_ings) == 960, f"Expected 960 ingredients, got {len(selected_ings)}"
    ing_to_idx = {ing: i for i, ing in enumerate(selected_ings)}
    D_STRUCT = 960 + 24 + 16 + 20 + 4  # 1024 exact!

    df_counts = np.ones(D_STRUCT, dtype=np.float64)
    reg_ing_counts = np.ones((N_REGIONS, 960), dtype=np.float64) * 0.5
    reg_totals = np.ones(N_REGIONS, dtype=np.float64) * 6.0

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
    idf[:960] = np.clip(idf[:960], 1.0, 6.4) / 3.2
    idf[960:984] = 0.85
    idf[984:1000] = 1.50
    idf[1000:1020] = 0.70
    idf[1020:1024] = 1.40
    idf = idf.astype(np.float32)

    p_global = (df_counts[:960] / (total_classified + 1.0))[None, :]
    p_given_r = reg_ing_counts / reg_totals[:, None]
    reg_specificity = np.log((p_given_r + 1e-4) / (p_global + 1e-4)).astype(np.float32)

    # -----------------------------------------------------------------------
    # Step 4: Curate ~22,500–25,500 museum-grade dishes across ALL 84 regions!
    # -----------------------------------------------------------------------
    print(f"\n=== Step 4: Curating ~24,000 deduplicated course-clean dishes across {N_REGIONS} regions ===")
    catalog: List[Dict] = []
    used_keys: Set[Tuple[int, str]] = set()
    used_titles_lower: Set[str] = set()
    featured_ids: List[int] = []
    FEATURED_NAMES = {
        "Butter Chicken", "Penang Asam Laksa", "Ayam Buah Keluak", "Sarawak Laksa",
        "Rendang Padang", "Mapo Tofu", "Tonkotsu Ramen", "Pho Bo",
        "Cacio e Pepe", "Coq au Vin", "Ghormeh Sabzi", "Jollof Rice",
        "Oaxacan Mole Negro", "Tacos al Pastor", "Peruvian Ceviche Clasico", "Khachapuri Adjaruli",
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

    for anc in HYPER_ANCHORS_84:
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

    per_reg_cands: List[List[Tuple]] = [[] for _ in range(N_REGIONS)]
    for r in curated_parsed:
        if r[13]:
            per_reg_cands[r[2]].append((r[14], r[0], r[1], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[15]))
    for r in corbt_parsed:
        if r[13]:
            per_reg_cands[r[2]].append((r[14], r[0], r[1], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], ""))

    # Target ~330 dishes per region -> ~23,000–25,500 dishes (keeps total bundle ~7.8–8.6 MB raw / ~4.5 MB gzip!)
    PER_REG_TARGET = 330
    for ri in range(N_REGIONS):
        pool = per_reg_cands[ri]
        pool.sort(key=lambda x: x[0], reverse=True)
        craft_kept: Dict[int, List[Set[str]]] = collections.defaultdict(list)
        craft_counts: collections.Counter = collections.Counter()
        added_r = sum(1 for c in catalog if c["reg_idx"] == ri)

        for craft_cap in (75, 180):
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

    print(f"  Final curated V4 catalog: {len(catalog):,} distinct course-clean dishes across {N_REGIONS} regions!")
    cat_rc = collections.Counter(d["reg_idx"] for d in catalog)
    for idx, reg in enumerate(REGIONS):
        print(f"    [{idx:2d}] {reg['shortName']:18s}: {cat_rc[idx]:4d} dishes")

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
        OUT_DIR / "train_data_v4.npz",
        tr_data=tr_data, tr_indices=tr_indices, tr_indptr=tr_indptr,
        tr_hash_q=tr_hash_q, hash_scale=HASH_SCALE,
        y_region=y_reg, y_macro=y_mac, y_flavor=y_flav,
        y_format=y_fmt, y_base=y_base, y_course=y_course, y_craft=y_craft,
        cat_data=cat_data, cat_indices=cat_indices, cat_indptr=cat_indptr,
        cat_hash_q=cat_hash_q, idf=idf, reg_specificity=reg_specificity,
    )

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

    with open(OUT_DIR / "vocab_v4.json", "w", encoding="utf-8") as f:
        json.dump({
            "d_in": 1280,
            "d_struct": 1024,
            "n_regions": N_REGIONS,
            "n_macros": len(MACRO_NAMES),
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
    with open(OUT_DIR / "catalog_v4.json", "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False)

    print(f"\n[DONE] Built V4 {N_REGIONS}-region corpus ({n_train:,} training recipes, {len(catalog):,} dishes) in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
