"""
Stage 2 for FlavorNet-V5 (112 Global Culinary Regions across 10 Macro-Regions):
  Merges:
    1. Freshly harvested 37-site V5 JSON-LD dataset (ml/raw/scraped_v5.jsonl)
    2. 3 NEW multilingual/cookbook HF datasets (Povarenok 10k RU, Remy Receitas 84.8k tagged global, Wikibooks Cookbook 3.9k)
    3. V4 40-site JSON-LD + Wikibooks dataset (ml/raw/scraped_v4.jsonl)
    4. 11 multilingual HF datasets + V3 web blogs + TheMealDB (ml/raw_v3/)
    5. 5 curated open datasets + 2.14M corbt/all-recipes streamed across 8 workers into all 112 regions!
  Enforces strict non-dish purging, 4-class course coherence, 7-lane craft accuracy, and 1,024 canonical ingredients.

Outputs (into ml/processed_v5/):
  - train_data_v5.npz (CSR 1088-d struct + int8 256-d UTF-8 multilingual char-hash + 112-region labels)
  - vocab_v5.json     (1,024 canonical multilingual ingredients + synonyms + craft/course/region metadata)
  - catalog_v5.json   (~27,000–28,800 deduplicated course-clean dishes across ALL 112 regions)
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
import pandas as pd
import pyarrow.parquet as pq

import taxonomy as T
import build_corpus as BC
import build_corpus_v2 as BC2
import build_corpus_v3 as BC3
import build_corpus_v4 as BC4
import multilingual_vocab as MV

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw"
SCRAPED_V5_PATH = RAW_DIR / "scraped_v5.jsonl"
HF_V5_DIR = BASE_DIR / "raw_v5" / "hf"
CORBT_DIR = RAW_DIR / "corbt"
OUT_DIR = BASE_DIR / "processed_v5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load REGIONS_112.json (112 Global Regions across 10 Macro-Regions)
# ---------------------------------------------------------------------------

REG_META = json.loads((BASE_DIR / "REGIONS_112.json").read_text(encoding="utf-8"))
REGIONS: List[Dict] = REG_META["regions"]
N_REGIONS = len(REGIONS)
MACRO_META: List[Dict] = REG_META["macroRegions"]
MACRO_IDS: List[str] = [m["id"] for m in MACRO_META]
REG_ID_TO_IDX: Dict[str, int] = {r["id"]: i for i, r in enumerate(REGIONS)}
REG_MACRO_IDX: List[int] = [MACRO_IDS.index(r["macroRegion"]) for r in REGIONS]

_REG_KW_PATS: List[re.Pattern] = []
_REG_SIG_INGS: List[Set[str]] = []
for _r in REGIONS:
    kws = []
    for kw in _r.get("multilingualKeywords", []) + _r.get("iconicDishes", []):
        k = kw.strip().lower()
        if len(k) >= 3 or any(ord(c) > 127 for c in k):
            kws.append(re.escape(k))
    kws.sort(key=len, reverse=True)
    latin_kws = [k for k in kws if not any(ord(c) > 127 for c in k)]
    nonlatin_kws = [k for k in kws if any(ord(c) > 127 for c in k)]
    parts = []
    if latin_kws:
        parts.append(r"\b(?:" + "|".join(latin_kws) + r")\b")
    if nonlatin_kws:
        parts.append(r"(?:" + "|".join(nonlatin_kws) + r")")
    _REG_KW_PATS.append(re.compile("|".join(parts) if parts else r"(?!x)x", re.IGNORECASE))
    _REG_SIG_INGS.append({MV.canonicalize_ingredient_v6(s) or s.lower() for s in _r.get("signatureIngredients", [])})


def _rids(*names: str) -> List[int]:
    return [REG_ID_TO_IDX[n] for n in names if n in REG_ID_TO_IDX]


INDIAN_SUBCUISINE_MAP_112: Dict[str, int] = {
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

COUNTRY_TO_SUBREGIONS_112: Dict[str, List[int]] = {
    # Asia (46)
    "indian": list(range(10)), "india": list(range(10)), "pakistani": [0, 1, 2],
    "sri lankan": [10], "nepalese": [11], "nepali": [11],
    "malaysian": [12, 13, 14, 15, 16, 17], "malaysia": [12, 13, 14, 15, 16, 17],
    "peranakan": [13, 12], "nyonya": [13, 12], "singaporean": [18, 12],
    "indonesian": [20, 19, 21], "indonesia": [20, 19, 21],
    "chinese": [24, 22, 26, 27, 23, 25, 28, 29, 30], "china": [24, 22, 26, 27, 23, 25, 28, 29, 30],
    "taiwanese": [30], "japanese": [31, 32, 33, 34], "japan": [31, 32, 33, 34],
    "korean": [35, 36], "korea": [35, 36],
    "thai": [37, 38, 39, 40], "thailand": [37, 38, 39, 40], "lao": [39], "laotian": [39],
    "vietnamese": [41, 43, 42], "vietnam": [41, 43, 42],
    "filipino": [44], "philippines": [44], "burmese": [45], "cambodian": [45], "khmer": [45],
    # West Europe (18)
    "italian": _rids("tuscan_roman", "neapolitan", "emilia_romagna", "piedmont_lombardy", "veneto_liguria", "sicilian_sardinian"),
    "italy": _rids("tuscan_roman", "neapolitan", "emilia_romagna", "piedmont_lombardy", "veneto_liguria", "sicilian_sardinian"),
    "french": _rids("parisian_burgundy", "provencal", "normandy_brittany", "alsatian_alpine"),
    "france": _rids("parisian_burgundy", "provencal", "normandy_brittany", "alsatian_alpine"),
    "spanish": _rids("andalusian_castilian", "catalan_valencian", "basque_galician"),
    "spain": _rids("andalusian_castilian", "catalan_valencian", "basque_galician"),
    "esp": _rids("andalusian_castilian", "catalan_valencian", "basque_galician"),
    "españa": _rids("andalusian_castilian", "catalan_valencian", "basque_galician"),
    "portuguese": _rids("portuguese"), "portugal": _rids("portuguese"),
    "greek": _rids("greek_cretan"), "greece": _rids("greek_cretan"),
    "british": _rids("british_irish"), "english": _rids("british_irish"), "irish": _rids("british_irish"),
    "scottish": _rids("british_irish"), "welsh": _rids("british_irish"), "uk": _rids("british_irish"),
    "german": _rids("german_austrian_swiss"), "austrian": _rids("german_austrian_swiss"),
    "swiss": _rids("german_austrian_swiss", "alsatian_alpine"), "dutch": _rids("german_austrian_swiss"),
    "nordic": _rids("nordic_scandinavian"), "scandinavian": _rids("nordic_scandinavian"),
    "swedish": _rids("nordic_scandinavian"), "norwegian": _rids("nordic_scandinavian"),
    "danish": _rids("nordic_scandinavian"), "finnish": _rids("nordic_scandinavian"), "icelandic": _rids("nordic_scandinavian"),
    # East Europe, Russia & Central Asia (8)
    "georgian": _rids("georgian_caucasian"),
    "russian": _rids("russian_siberian"), "russia": _rids("russian_siberian"), "siberian": _rids("russian_siberian"),
    "ukrainian": _rids("ukrainian_belarusian"), "belarusian": _rids("ukrainian_belarusian"),
    "polish": _rids("polish_baltic"), "lithuanian": _rids("polish_baltic"), "latvian": _rids("polish_baltic"), "estonian": _rids("polish_baltic"),
    "hungarian": _rids("hungarian_czech"), "czech": _rids("hungarian_czech"), "slovak": _rids("hungarian_czech"),
    "balkan": _rids("balkan_adriatic"), "serbian": _rids("balkan_adriatic"), "croatian": _rids("balkan_adriatic"),
    "bosnian": _rids("balkan_adriatic"), "bulgarian": _rids("balkan_adriatic"), "romanian": _rids("balkan_adriatic"), "albanian": _rids("balkan_adriatic"),
    "eastern european": _rids("polish_baltic", "ukrainian_belarusian", "hungarian_czech", "russian_siberian"),
    "uzbek": _rids("central_asian_silk_road"), "kazakh": _rids("central_asian_silk_road"), "central asian": _rids("central_asian_silk_road"), "afghan": _rids("central_asian_silk_road"),
    "armenian": _rids("armenian_azerbaijani"), "azerbaijani": _rids("armenian_azerbaijani"),
    # MENA (9)
    "lebanese": _rids("lebanese_syrian"), "syrian": _rids("lebanese_syrian"),
    "palestinian": _rids("palestinian_jordanian"), "jordanian": _rids("palestinian_jordanian"), "israeli": _rids("palestinian_jordanian", "lebanese_syrian"),
    "middle eastern": _rids("lebanese_syrian", "palestinian_jordanian", "istanbul_aegean_turkish", "persian_iranian", "gulf_arabian_yemeni"),
    "turkish": _rids("istanbul_aegean_turkish", "gaziantep_anatolian"), "turkey": _rids("istanbul_aegean_turkish", "gaziantep_anatolian"),
    "persian": _rids("persian_iranian"), "iranian": _rids("persian_iranian"), "iran": _rids("persian_iranian"),
    "moroccan": _rids("moroccan"), "morocco": _rids("moroccan"),
    "tunisian": _rids("tunisian_egyptian"), "egyptian": _rids("tunisian_egyptian"),
    "algerian": _rids("algerian_libyan"), "libyan": _rids("algerian_libyan"),
    "north african": _rids("moroccan", "tunisian_egyptian", "algerian_libyan"),
    "yemeni": _rids("gulf_arabian_yemeni"), "emirati": _rids("gulf_arabian_yemeni"), "saudi": _rids("gulf_arabian_yemeni"), "arabian": _rids("gulf_arabian_yemeni"), "iraqi": _rids("gulf_arabian_yemeni"),
    # Africa (8)
    "nigerian": _rids("nigerian_ghanaian"), "ghanaian": _rids("nigerian_ghanaian"), "west african": _rids("nigerian_ghanaian", "senegalese_sahelian"),
    "senegalese": _rids("senegalese_sahelian"), "malian": _rids("senegalese_sahelian"), "ivorian": _rids("senegalese_sahelian"),
    "ethiopian": _rids("ethiopian_eritrean"), "eritrean": _rids("ethiopian_eritrean"),
    "kenyan": _rids("kenyan_tanzanian_swahili"), "tanzanian": _rids("kenyan_tanzanian_swahili"), "swahili": _rids("kenyan_tanzanian_swahili"), "ugandan": _rids("kenyan_tanzanian_swahili"), "east african": _rids("kenyan_tanzanian_swahili", "ethiopian_eritrean"),
    "south african": _rids("south_african_cape_malay"), "cape malay": _rids("south_african_cape_malay"), "zimbabwean": _rids("south_african_cape_malay"),
    "cameroonian": _rids("cameroonian_central_african"), "congolese": _rids("cameroonian_central_african"), "central african": _rids("cameroonian_central_african"),
    "somali": _rids("somali_sudanese"), "sudanese": _rids("somali_sudanese"),
    "malagasy": _rids("malagasy_mauritian"), "mauritian": _rids("malagasy_mauritian"), "madagascar": _rids("malagasy_mauritian"),
    "african": _rids("nigerian_ghanaian", "kenyan_tanzanian_swahili", "south_african_cape_malay", "ethiopian_eritrean", "senegalese_sahelian", "cameroonian_central_african"),
    # Latin America & Caribbean (14)
    "mexican": _rids("central_cdmx_mexican", "oaxacan", "northern_baja_mexican", "yucatecan"),
    "mexico": _rids("central_cdmx_mexican", "oaxacan", "northern_baja_mexican", "yucatecan"),
    "mex": _rids("central_cdmx_mexican", "oaxacan", "northern_baja_mexican", "yucatecan"),
    "méxico": _rids("central_cdmx_mexican", "oaxacan", "northern_baja_mexican", "yucatecan"),
    "peruvian": _rids("peruvian_nikkei"), "peru": _rids("peruvian_nikkei"), "per": _rids("peruvian_nikkei"), "perú": _rids("peruvian_nikkei"),
    "jamaican": _rids("jamaican_caribbean"), "caribbean": _rids("jamaican_caribbean", "cuban_puerto_rican"), "trinidadian": _rids("jamaican_caribbean"),
    "cuban": _rids("cuban_puerto_rican"), "cub": _rids("cuban_puerto_rican"), "puerto rican": _rids("cuban_puerto_rican"), "dominican": _rids("cuban_puerto_rican"),
    "salvadoran": _rids("central_american_salvadoran"), "guatemalan": _rids("central_american_salvadoran"), "costa rican": _rids("central_american_salvadoran"), "central american": _rids("central_american_salvadoran"), "honduran": _rids("central_american_salvadoran"), "nicaraguan": _rids("central_american_salvadoran"),
    "brazilian": _rids("mineiro_south_brazilian", "bahian_ne_brazilian"), "brazil": _rids("mineiro_south_brazilian", "bahian_ne_brazilian"), "bahian": _rids("bahian_ne_brazilian"),
    "argentinian": _rids("argentine_uruguayan"), "argentine": _rids("argentine_uruguayan"), "arg": _rids("argentine_uruguayan"), "uruguayan": _rids("argentine_uruguayan"),
    "colombian": _rids("colombian_venezuelan"), "col": _rids("colombian_venezuelan"), "venezuelan": _rids("colombian_venezuelan"),
    "chilean": _rids("chilean_patagonian"), "chile": _rids("chilean_patagonian"),
    "ecuadorian": _rids("ecuadorian_bolivian"), "bolivian": _rids("ecuadorian_bolivian"), "paraguayan": _rids("ecuadorian_bolivian"),
    "south american": _rids("argentine_uruguayan", "colombian_venezuelan", "peruvian_nikkei", "mineiro_south_brazilian", "chilean_patagonian", "ecuadorian_bolivian"),
    "latin american": _rids("colombian_venezuelan", "argentine_uruguayan", "central_american_salvadoran", "peruvian_nikkei"),
    # North America & Pacific (9)
    "cajun": _rids("cajun_creole"), "creole": _rids("cajun_creole"),
    "southern-united-states": _rids("american_southern_bbq"), "southern": _rids("american_southern_bbq"), "soul food": _rids("american_southern_bbq"), "bbq": _rids("american_southern_bbq"),
    "new england": _rids("new_england_maritime"), "northeastern-united-states": _rids("new_england_maritime", "ny_mid_atlantic"),
    "tex-mex": _rids("tex_mex_southwestern"), "southwestern-united-states": _rids("tex_mex_southwestern"), "southwestern": _rids("tex_mex_southwestern"),
    "pacific-northwest": _rids("pacific_nw_california"), "californian": _rids("pacific_nw_california"), "california": _rids("pacific_nw_california"),
    "midwestern": _rids("midwest_great_lakes"), "midwest": _rids("midwest_great_lakes"),
    "mid-atlantic": _rids("ny_mid_atlantic"), "pennsylvania-dutch": _rids("ny_mid_atlantic"), "appalachian": _rids("ny_mid_atlantic"),
    "canadian": _rids("quebecois_canadian"), "quebec": _rids("quebecois_canadian"), "quebecois": _rids("quebecois_canadian"), "ontario": _rids("quebecois_canadian"), "british-columbian": _rids("quebecois_canadian"),
    "hawaiian": _rids("hawaiian_pacific"), "polynesian": _rids("hawaiian_pacific"),
    "american": _rids("ny_mid_atlantic", "midwest_great_lakes", "pacific_nw_california", "new_england_maritime", "american_southern_bbq"),
}


def classify_region_112(
    title: str,
    raw_cuisine: str,
    ings: List[str],
    target_regions: Optional[List[str]] = None,
) -> Optional[int]:
    """High-precision classifier mapping any recipe into one of the 112 global regions."""
    text = f"{title} {raw_cuisine}".lower()
    ing_set = set(ings)
    rc_low = (raw_cuisine or "").lower()
    target_idxs = {REG_ID_TO_IDX[rid] for rid in (target_regions or []) if rid in REG_ID_TO_IDX}

    # 1. Explicit Indian sub-cuisine check
    for key, ridx in INDIAN_SUBCUISINE_MAP_112.items():
        if key in rc_low:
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

    # 2. Score all 112 regions by multilingual keyword matches + signature ingredient overlap + site targetRegions
    best_r = -1
    best_score = 0.0
    for ridx in range(N_REGIONS):
        kw_hits = len(_REG_KW_PATS[ridx].findall(text))
        sig_hits = len(ing_set & _REG_SIG_INGS[ridx])
        in_target = ridx in target_idxs
        if kw_hits == 0 and sig_hits < 3 and not (in_target and sig_hits >= 2):
            continue
        sc = kw_hits * 4.4 + sig_hits * 1.0 + (2.5 if in_target else 0.0)
        if sc > best_score:
            best_score = sc
            best_r = ridx

    if best_r >= 0 and best_score >= 4.2:
        return best_r

    # 3. Country/macro/tag disambiguation among child sub-regions
    if rc_low:
        cleaned_rc = re.split(r"(?:text:|note:|this answer|the recipe)", rc_low)[0]
        parts = [p.strip() for p in re.split(r"[,/|;]+", cleaned_rc) if p.strip()]
        cand_subregs: List[int] = []
        for p in parts:
            if p in ("american", "usa", "north-american") and len(parts) > 1:
                continue
            for ck, sub_list in COUNTRY_TO_SUBREGIONS_112.items():
                if ck == p or (len(ck) >= 4 and ck in p):
                    cand_subregs.extend(sub_list)
                    break
        if not cand_subregs and ("american" in cleaned_rc):
            cand_subregs = _rids("ny_mid_atlantic", "midwest_great_lakes", "american_southern_bbq", "new_england_maritime")
        if cand_subregs:
            uniq_cands = list(dict.fromkeys(cand_subregs))
            best_c = uniq_cands[0]
            best_cs = -1.0
            for c_idx in uniq_cands:
                cs = (
                    len(ing_set & _REG_SIG_INGS[c_idx]) * 1.25
                    + len(_REG_KW_PATS[c_idx].findall(text)) * 3.5
                    + (2.0 if c_idx in target_idxs else 0.0)
                )
                if cs > best_cs:
                    best_cs = cs
                    best_c = c_idx
            return best_c

    # 4. Target regions hint from specialized scraped site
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

    # 5. Pure pantry signature fallback
    if best_r >= 0 and best_score >= 3.0:
        return best_r
    return None


# ---------------------------------------------------------------------------
# 2. Iconic Anchors Covering ALL 112 Regions (V4 anchors remapped + 56 NEW!)
# ---------------------------------------------------------------------------

V4_TO_V5_REG_REMAP = {
    "central_nordic_british": "german_austrian_swiss",
    "brazilian_argentine": "mineiro_south_brazilian",
    "new_england_classic_us": "new_england_maritime",
}

NEW_V5_ANCHORS: List[Dict] = [
    # West Europe splits (British/Irish, German/Austrian/Swiss, Nordic)
    {"name": "Fish and Chips", "reg": "british_irish", "ings": ["white fish", "potato", "flour", "beer", "peas", "lemon", "vinegar"], "techs": ["deep_fry"], "cook": 35, "blurb": "Crisp golden beer-battered Atlantic cod plated alongside fluffy twice-fried chips and malt vinegar."},
    {"name": "Shepherd's Pie", "reg": "british_irish", "ings": ["ground lamb", "potato", "onion", "carrot", "peas", "butter", "worcestershire", "thyme", "tomato paste"], "techs": ["braise", "bake"], "cook": 65, "blurb": "Savory thyme-simmered lamb and vegetables blanketed beneath a golden, ridged buttered mash."},
    {"name": "German Sauerbraten", "reg": "german_austrian_swiss", "ings": ["beef", "vinegar", "red wine", "onion", "carrot", "juniper berry", "cloves", "bay leaf", "ginger", "brown sugar"], "techs": ["marinate", "braise", "slow_simmer"], "cook": 150, "blurb": "Tangy-sweet Rhineland marinated beef slow-braised meltingly tender in spiced red-wine gravy."},
    {"name": "Swedish Meatballs", "reg": "nordic_scandinavian", "ings": ["ground beef", "ground pork", "heavy cream", "butter", "onion", "allspice", "nutmeg", "breadcrumbs", "cranberry", "potato"], "techs": ["sear", "simmer"], "cook": 40, "blurb": "Tender allspice-scented Nordic meatballs bathed in silky cream gravy alongside tart lingonberries."},
    {"name": "Gravlax", "reg": "nordic_scandinavian", "ings": ["salmon", "dill", "sugar", "black pepper", "lemon", "dijon mustard", "rye flour"], "techs": ["pickle", "raw_toss"], "cook": 20, "blurb": "Silky Scandinavian dill-and-peppercorn cured salmon sliced paper-thin with sweet mustard sauce."},

    # East Europe, Russia & Central Asia (7 NEW!)
    {"name": "Beef Stroganoff", "reg": "russian_siberian", "ings": ["beef", "mushroom", "sour cream", "onion", "butter", "dijon mustard", "beef stock", "dill", "garlic"], "techs": ["sear", "simmer"], "cook": 35, "blurb": "Tender seared Russian beef ribbons folded into a velvety sautéed mushroom and sour-cream sauce."},
    {"name": "Siberian Pelmeni", "reg": "russian_siberian", "ings": ["flour", "ground beef", "ground pork", "onion", "garlic", "butter", "sour cream", "dill", "black pepper"], "techs": ["fold", "boil"], "cook": 45, "blurb": "Delicate hand-pinched Russian broth dumplings served steaming with melted butter, dill, and smetana."},
    {"name": "Ukrainian Borscht", "reg": "ukrainian_belarusian", "ings": ["beet", "cabbage", "potato", "beef", "carrot", "onion", "tomato paste", "garlic", "dill", "sour cream", "vinegar"], "techs": ["simmer", "slow_simmer"], "cook": 85, "blurb": "Ruby-red Ukrainian sweet-tangy beet and cabbage soup crowned with fresh dill and cool smetana."},
    {"name": "Ukrainian Varenyky", "reg": "ukrainian_belarusian", "ings": ["flour", "potato", "onion", "butter", "sour cream", "ricotta", "dill", "egg"], "techs": ["fold", "boil", "sear"], "cook": 50, "blurb": "Pillowy crescent dumplings stuffed with velvety potato and caramelized onions, served with sour cream."},
    {"name": "Polish Pierogi Ruskie", "reg": "polish_baltic", "ings": ["flour", "potato", "ricotta", "onion", "butter", "sour cream", "black pepper", "egg"], "techs": ["fold", "boil", "sear"], "cook": 55, "blurb": "Golden pan-seared Polish dumplings filled with tangy farmer's cheese, potato, and sweet browned onions."},
    {"name": "Polish Bigos Hunter's Stew", "reg": "polish_baltic", "ings": ["sauerkraut", "cabbage", "pork", "sausage", "bacon", "mushroom", "onion", "bay leaf", "allspice", "red wine"], "techs": ["braise", "slow_simmer"], "cook": 120, "blurb": "Deeply savory Polish slow-simmered sauerkraut, smoked kielbasa, wild mushroom, and forest-berry stew."},
    {"name": "Hungarian Chicken Paprikash", "reg": "hungarian_czech", "ings": ["chicken", "paprika", "sour cream", "onion", "bell pepper", "tomato", "garlic", "butter", "flour"], "techs": ["sear", "braise", "simmer"], "cook": 50, "blurb": "Velvety Budapest chicken braised in sweet crimson Hungarian paprika and finished with rich tejfol."},
    {"name": "Hungarian Beef Goulash", "reg": "hungarian_czech", "ings": ["beef", "paprika", "onion", "potato", "carrot", "bell pepper", "tomato", "caraway seed", "garlic"], "techs": ["braise", "slow_simmer"], "cook": 110, "blurb": "Hearty Magyar kettle stew of tender beef, sweet paprika, toasted caraway, and peppers."},
    {"name": "Balkan Cevapi", "reg": "balkan_adriatic", "ings": ["ground beef", "ground lamb", "garlic", "paprika", "onion", "flatbread", "roasted red pepper", "creme fraiche"], "techs": ["grill", "smoke"], "cook": 25, "blurb": "Smoky charcoal-grilled Balkan minced-meat links tucked into warm somun flatbread with ajvar and kajmak."},
    {"name": "Balkan Sarma", "reg": "balkan_adriatic", "ings": ["cabbage", "ground beef", "ground pork", "rice", "bacon", "paprika", "onion", "garlic", "bay leaf"], "techs": ["fold", "braise", "slow_simmer"], "cook": 120, "blurb": "Tangy fermented cabbage leaves rolled around spiced meat and rice and slow-braised with smoked pork."},
    {"name": "Uzbek Lamb Plov", "reg": "central_asian_silk_road", "ings": ["lamb", "rice", "carrot", "onion", "garlic", "cumin", "barberry", "chickpea", "coriander spice"], "techs": ["sear", "braise", "steam"], "cook": 80, "blurb": "Fragrant Tashkent kazan rice layered with caramelized sweet carrots, cumin-scented lamb, and tart barberries."},
    {"name": "Silk Road Manti Dumplings", "reg": "central_asian_silk_road", "ings": ["flour", "lamb", "onion", "cumin", "black pepper", "yogurt", "garlic", "cilantro", "butter"], "techs": ["fold", "steam"], "cook": 55, "blurb": "Plump steamed Central Asian hand-diced lamb and sweet-onion dumplings crowned with garlicky yogurt."},
    {"name": "Armenian Khorovats", "reg": "armenian_azerbaijani", "ings": ["pork", "onion", "pomegranate", "sumac", "cilantro", "basil", "paprika", "black pepper", "flatbread"], "techs": ["marinate", "grill", "smoke"], "cook": 40, "blurb": "Wood-fire charred Armenian spiced skewers served over lavash with sumac onions and ruby pomegranate."},
    {"name": "Azeri Shah Pilaf", "reg": "armenian_azerbaijani", "ings": ["basmati rice", "lamb", "saffron", "apricot", "onion", "butter", "chestnut", "flatbread", "cinnamon"], "techs": ["braise", "bake"], "cook": 95, "blurb": "Regal Baku saffron rice baked inside a crisp golden lavash crust with spiced lamb and dried apricots."},

    # MENA additions (2 NEW)
    {"name": "Algerian Rechta", "reg": "algerian_libyan", "ings": ["chicken", "egg noodle", "chickpea", "onion", "cinnamon", "turnip", "zucchini", "butter", "orange blossom"], "techs": ["steam", "simmer"], "cook": 65, "blurb": "Delicate hand-cut Algiers ribbons steamed over fragrant cinnamon-scented chicken and chickpea broth."},
    {"name": "Yemeni Chicken Mandi", "reg": "gulf_arabian_yemeni", "ings": ["chicken", "basmati rice", "cardamom", "cloves", "cinnamon", "dried lime", "saffron", "turmeric", "cumin", "onion", "garlic"], "techs": ["roast", "smoke", "steam"], "cook": 75, "blurb": "Smoky Yemeni hawaij-spiced roast chicken nestled atop fragrant cardamom and saffron basmati rice."},
    {"name": "Gulf Chicken Machboos", "reg": "gulf_arabian_yemeni", "ings": ["chicken", "basmati rice", "dried lime", "baharat", "tomato", "onion", "saffron", "cardamom", "rose water", "almond"], "techs": ["braise", "steam"], "cook": 65, "blurb": "Aromatic Arabian Gulf spiced chicken and rice perfumed with tangy black loomi lime and toasted nuts."},

    # Sub-Saharan Africa additions (5 NEW!)
    {"name": "Kenyan Nyama Choma", "reg": "kenyan_tanzanian_swahili", "ings": ["beef", "lime", "garlic", "ginger", "tomato", "red onion", "cilantro", "bird eye chili", "kale"], "techs": ["marinate", "grill", "smoke"], "cook": 45, "blurb": "Charcoal-seared East African spiced roast meat plated with bright kachumbari tomato salad and greens."},
    {"name": "Swahili Coastal Chicken Biryani", "reg": "kenyan_tanzanian_swahili", "ings": ["chicken", "basmati rice", "coconut milk", "yogurt", "cardamom", "cinnamon", "cloves", "tomato", "onion", "ginger", "garlic", "saffron"], "techs": ["braise", "steam"], "cook": 75, "blurb": "Zanzibar-Mombasa coastal spiced chicken layered with fragrant saffron rice, caramelized onions, and coconut."},
    {"name": "Cape Malay Bobotie", "reg": "south_african_cape_malay", "ings": ["ground beef", "curry powder", "apricot", "almond", "onion", "garlic", "egg", "milk", "bread", "turmeric", "bay leaf"], "techs": ["sear", "bake"], "cook": 65, "blurb": "Iconic Cape Town spiced minced-beef bake enriched with sweet apricot, toasted almonds, and golden egg custard."},
    {"name": "Cape Malay Chicken Curry", "reg": "south_african_cape_malay", "ings": ["chicken", "curry powder", "cinnamon", "cardamom", "cloves", "potato", "tomato", "onion", "ginger", "garlic", "turmeric", "cilantro"], "techs": ["sear", "simmer"], "cook": 50, "blurb": "Warmly spiced, gently sweet Cape Town chicken and potato curry fragrant with whole cinnamon and cardamom."},
    {"name": "Cameroonian Ndole", "reg": "cameroonian_central_african", "ings": ["spinach", "peanut", "beef", "shrimp", "dried shrimp", "onion", "garlic", "ginger", "habanero", "palm oil"], "techs": ["braise", "simmer"], "cook": 75, "blurb": "Cameroon's treasured velvety roasted-peanut and bitterleaf stew enriched with tender beef and sweet prawns."},
    {"name": "Cameroonian Poulet DG", "reg": "cameroonian_central_african", "ings": ["chicken", "plantain", "bell pepper", "carrot", "tomato", "onion", "garlic", "ginger", "green bean", "habanero"], "techs": ["deep_fry", "sear", "simmer"], "cook": 50, "blurb": "Festive Douala spiced chicken simmered glossy with golden fried ripe plantains and vibrant peppers."},
    {"name": "Somali Beef Suqaar", "reg": "somali_sudanese", "ings": ["beef", "cumin", "coriander spice", "cardamom", "turmeric", "bell pepper", "onion", "garlic", "potato", "cilantro", "lime"], "techs": ["stir_fry", "sear"], "cook": 30, "blurb": "Quick-seared Mogadishu xawaash-spiced beef cubes tossed bright with peppers, fresh cilantro, and lime."},
    {"name": "Somali Bariis Iskukaris", "reg": "somali_sudanese", "ings": ["basmati rice", "lamb", "cumin", "cardamom", "cinnamon", "cloves", "onion", "tomato", "garlic", "raisin"], "techs": ["braise", "steam"], "cook": 70, "blurb": "Fragrant Horn-of-Africa spiced lamb rice perfumed with xawaash, caramelized onions, and sweet raisins."},
    {"name": "Mauritian Fish Vindaye", "reg": "malagasy_mauritian", "ings": ["white fish", "mustard seed", "turmeric", "garlic", "ginger", "vinegar", "shallot", "bird eye chili", "curry leaf"], "techs": ["sear", "pickle"], "cook": 35, "blurb": "Tangy island golden mustard-seed and turmeric marinated fish sparked with bright chilies and shallots."},
    {"name": "Malagasy Romazava", "reg": "malagasy_mauritian", "ings": ["beef", "spinach", "tomato", "ginger", "garlic", "onion", "watercress", "cloves"], "techs": ["braise", "simmer"], "cook": 75, "blurb": "Madagascar's comforting national ginger-and-tomato braised beef broth brimming with tender leafy greens."},

    # Latin America additions (6 NEW!)
    {"name": "Salvadoran Pupusas", "reg": "central_american_salvadoran", "ings": ["cornmeal", "pork", "black bean", "mozzarella", "cabbage", "vinegar", "tomato", "oregano"], "techs": ["fold", "sear"], "cook": 35, "blurb": "Griddled golden Salvadoran masa cakes stuffed with molten cheese and savory pork, topped with tangy curtido."},
    {"name": "Bahian Moqueca de Peixe", "reg": "bahian_ne_brazilian", "ings": ["white fish", "shrimp", "coconut milk", "palm oil", "bell pepper", "tomato", "onion", "garlic", "cilantro", "lime", "bird eye chili"], "techs": ["simmer"], "cook": 35, "blurb": "Vibrant Salvador da Bahia clay-pot seafood stew glowing with golden dende palm oil, coconut milk, and lime."},
    {"name": "Bahian Bobo de Camarao", "reg": "bahian_ne_brazilian", "ings": ["shrimp", "cassava", "coconut milk", "palm oil", "tomato", "bell pepper", "onion", "garlic", "cilantro", "lime"], "techs": ["simmer", "emulsify"], "cook": 45, "blurb": "Velvety Northeastern Brazilian whipped cassava and coconut milk puree studded with golden dende shrimp."},
    {"name": "Argentine Steak with Chimichurri", "reg": "argentine_uruguayan", "ings": ["beef", "parsley", "oregano", "garlic", "red pepper flakes", "olive oil", "wine vinegar", "lemon"], "techs": ["grill", "smoke"], "cook": 25, "blurb": "Wood-grilled Buenos Aires ribeye carved juicy and drenched in bright garlicky parsley-oregano chimichurri."},
    {"name": "Colombian Ajiaco Bogotano", "reg": "colombian_venezuelan", "ings": ["chicken", "potato", "corn", "cilantro", "scallion", "garlic", "caper", "heavy cream", "avocado"], "techs": ["simmer", "slow_simmer"], "cook": 65, "blurb": "Velvety Bogota three-potato and sweet-corn chicken soup finished at the table with capers, cream, and avocado."},
    {"name": "Venezuelan Pabellon Criollo", "reg": "colombian_venezuelan", "ings": ["beef", "black bean", "plantain", "rice", "bell pepper", "onion", "tomato", "garlic", "cumin", "cilantro"], "techs": ["braise", "deep_fry", "simmer"], "cook": 95, "blurb": "Classic Venezuelan shredded braised beef plated alongside savory black beans, sweet fried plantains, and rice."},
    {"name": "Chilean Pastel de Choclo", "reg": "chilean_patagonian", "ings": ["corn", "ground beef", "chicken", "onion", "olive", "egg", "basil", "cumin", "paprika", "milk", "butter"], "techs": ["sear", "bake"], "cook": 75, "blurb": "Golden sweet-corn and basil crust baked bubbling over savory cumin-spiced Chilean pino beef and olives."},
    {"name": "Ecuadorian Encebollado", "reg": "ecuadorian_bolivian", "ings": ["tuna", "cassava", "red onion", "tomato", "cilantro", "lime", "cumin", "garlic", "bell pepper"], "techs": ["simmer", "pickle"], "cook": 50, "blurb": "Guayaquil's restorative bright tuna and tender yuca broth crowned with crisp lime-pickled red onions."},

    # North America & Pacific additions (6 NEW!)
    {"name": "Tex-Mex Beef Fajitas", "reg": "tex_mex_southwestern", "ings": ["beef", "bell pepper", "onion", "lime", "cumin", "garlic", "jalapeno", "cilantro", "flour tortilla", "chili powder"], "techs": ["marinate", "grill", "sear"], "cook": 25, "blurb": "Sizzling smoky Texas skirt steak seared blistered with sweet peppers, onions, and bright lime."},
    {"name": "New Mexico Green Chile Stew", "reg": "tex_mex_southwestern", "ings": ["pork", "green chili", "potato", "tomato", "onion", "garlic", "cumin", "oregano", "chicken stock"], "techs": ["braise", "simmer"], "cook": 75, "blurb": "Smoky roasted Hatch green-chile and tender pork stew simmered hearty with golden potatoes."},
    {"name": "San Francisco Cioppino", "reg": "pacific_nw_california", "ings": ["crab", "shrimp", "clam", "mussel", "white fish", "tomato", "white wine", "fennel", "garlic", "olive oil", "red pepper flakes", "parsley"], "techs": ["simmer"], "cook": 45, "blurb": "Bright California fisherman's stew brimming with sweet crab, shellfish, fennel, and garlicky wine tomato broth."},
    {"name": "Cedar Plank Pacific Salmon", "reg": "pacific_nw_california", "ings": ["salmon", "maple syrup", "lemon", "dill", "garlic", "dijon mustard", "butter", "black pepper"], "techs": ["grill", "smoke", "roast"], "cook": 25, "blurb": "Wild Pacific Northwest salmon roasted smoky over cedar with bright lemon, fresh dill, and maple glaze."},
    {"name": "Minnesota Wild Rice Hotdish", "reg": "midwest_great_lakes", "ings": ["rice", "chicken", "mushroom", "celery", "onion", "heavy cream", "butter", "cheddar", "thyme"], "techs": ["bake", "simmer"], "cook": 60, "blurb": "Comforting Great Lakes nutty wild-rice, tender chicken, and savory mushroom casserole baked bubbling golden."},
    {"name": "Philly Cheesesteak", "reg": "ny_mid_atlantic", "ings": ["beef", "provolone", "onion", "bell pepper", "bread", "butter", "black pepper"], "techs": ["sear", "stir_fry"], "cook": 20, "blurb": "Thinly shaved ribeye seared sizzling on a flat-top with sweet caramelized onions and molten provolone."},
    {"name": "Quebecois Poutine", "reg": "quebecois_canadian", "ings": ["potato", "cheddar", "beef stock", "butter", "flour", "worcestershire", "black pepper"], "techs": ["deep_fry", "simmer"], "cook": 35, "blurb": "Crisp golden twice-fried potatoes layered with squeaky cheese curds and rich velvety peppered brown gravy."},
    {"name": "Tourtiere Quebecoise", "reg": "quebecois_canadian", "ings": ["ground pork", "ground beef", "potato", "onion", "cinnamon", "cloves", "allspice", "flour", "butter", "garlic"], "techs": ["simmer", "bake"], "cook": 75, "blurb": "Flaky golden French-Canadian spiced pork and potato meat pie perfumed warmly with clove and cinnamon."},
    {"name": "Hawaiian Ahi Poke Bowl", "reg": "hawaiian_pacific", "ings": ["tuna", "soy sauce", "sesame oil", "scallion", "onion", "sesame seed", "nori", "macadamia", "short-grain rice", "avocado"], "techs": ["raw_toss"], "cook": 15, "blurb": "Silky cubed Hawaiian ahi tossed fresh with savory shoyu, toasted sesame oil, crisp onion, and macadamia."},
    {"name": "Hawaiian Loco Moco", "reg": "hawaiian_pacific", "ings": ["ground beef", "short-grain rice", "egg", "mushroom", "onion", "beef stock", "soy sauce", "worcestershire", "butter"], "techs": ["sear", "simmer"], "cook": 30, "blurb": "Island comfort plate: steaming rice topped with a seared burger patty, rich mushroom gravy, and runny egg."},
]


def build_all_anchors_112() -> List[Dict]:
    out = []
    seen = set()
    for anc in BC4.HYPER_ANCHORS_84:
        reg = V4_TO_V5_REG_REMAP.get(anc["reg"], anc["reg"])
        if reg in REG_ID_TO_IDX and anc["name"].lower() not in seen:
            item = dict(anc)
            item["reg"] = reg
            out.append(item)
            seen.add(anc["name"].lower())
    for anc in NEW_V5_ANCHORS:
        if anc["reg"] in REG_ID_TO_IDX and anc["name"].lower() not in seen:
            out.append(anc)
            seen.add(anc["name"].lower())
    return out


# ---------------------------------------------------------------------------
# 3. Loaders for New V5 Sources (scraped_v5.jsonl + 3 HF datasets)
# ---------------------------------------------------------------------------

def load_scraped_jsonl(path: Path, popularity: float = 3.8) -> List[Dict]:
    out: List[Dict] = []
    if not path.exists():
        print(f"  [WARN] {path.name} not found")
        return out
    with open(path, "r", encoding="utf-8") as f:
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
            t_regs = [V4_TO_V5_REG_REMAP.get(r, r) for r in (rec.get("targetRegions") or [])]
            out.append({
                "title": title,
                "raw_ings": ings,
                "raw_cuisine": c_hint,
                "instructions": str(rec.get("instructions") or ""),
                "total_time": f"{cook_m} minutes" if cook_m else "",
                "description": "",
                "source": str(rec.get("source") or path.stem),
                "popularity": popularity,
                "target_regions": t_regs,
            })
    print(f"  Loaded {path.name:28s}: {len(out):6,d} recipes")
    return out


def load_v5_hf_datasets() -> List[Dict]:
    out: List[Dict] = []

    # 1. Wikibooks Cookbook pre-parsed (3,895 global cookbook recipes!)
    wb_path = HF_V5_DIR / "wikibooks_cookbook_parsed.json"
    if wb_path.exists():
        arr = json.loads(wb_path.read_text(encoding="utf-8"))
        cnt = 0
        for item in arr:
            rd = item.get("recipe_data") or {}
            title = re.sub(r"\s*\([^)]*\)$", "", str(rd.get("title") or "").strip()).strip()
            lines = rd.get("text_lines") or []
            ings = [ln["text"].strip() for ln in lines if str(ln.get("section") or "").lower().startswith("ingredient") and ln.get("text")]
            if not title or len(ings) < 3:
                continue
            inst = " ".join(ln["text"].strip() for ln in lines if str(ln.get("section") or "").lower() in ("procedure", "directions", "instructions", "method") and ln.get("text"))
            desc = " ".join(ln["text"].strip() for ln in lines if ln.get("section") is None and ln.get("text"))[:220]
            cat = str((rd.get("infobox") or {}).get("category") or "")
            cat_clean = re.sub(r"^/wiki/Category:", "", cat).replace("_", " ").replace("recipes", "").strip()
            out.append({
                "title": title,
                "raw_ings": ings,
                "raw_cuisine": cat_clean,
                "instructions": inst[:1200],
                "total_time": str((rd.get("infobox") or {}).get("time") or ""),
                "description": desc,
                "source": "wikibooks_parsed",
                "popularity": 3.4,
                "target_regions": [],
            })
            cnt += 1
        print(f"  Loaded wikibooks_cookbook_parsed : {cnt:6,d} global cookbook recipes")

    # 2. Povarenok 10k Russian/Ukrainian/Central Asian Cyrillic recipes
    ru_path = HF_V5_DIR / "russian_povarenok_10k.parquet"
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
                "title": title,
                "raw_ings": ings,
                "raw_cuisine": "russian",
                "instructions": inst[:900],
                "total_time": "",
                "description": "",
                "source": "povarenok_10k",
                "popularity": 2.4,
                "target_regions": ["russian_siberian", "ukrainian_belarusian", "central_asian_silk_road", "georgian_caucasian", "armenian_azerbaijani"],
            })
            cnt += 1
        print(f"  Loaded russian_povarenok_10k     : {cnt:6,d} Cyrillic Russian/Eastern EU recipes")

    # 3. Remy Receitas 84.8k tagged global recipes (huge boost for African, Eastern EU, Latin, Canadian, US regional!)
    remy_path = HF_V5_DIR / "brazilian_remy_receitas.parquet"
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
                "title": title.title(),
                "raw_ings": ings,
                "raw_cuisine": ", ".join(matched),
                "instructions": inst[:900],
                "total_time": f"{int(mins)} minutes" if mins and 5 <= int(mins) <= 360 else "",
                "description": "",
                "source": "remy_tagged",
                "popularity": 2.3 + min(1.2, math.log1p(n_rat) * 0.35),
                "target_regions": [],
            })
            cnt += 1
        print(f"  Loaded remy_receitas (regional)  : {cnt:6,d} regionally-tagged global recipes")

    return out


# ---------------------------------------------------------------------------
# 4. Multiprocessing corbt Streamer for 112 Regions
# ---------------------------------------------------------------------------

def parse_corbt_batch_v5(texts: List[str]) -> List[Tuple]:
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

        reg_idx = classify_region_112(title, "", ings)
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


def stream_corbt_v5(n_workers: int = 8) -> List[Tuple]:
    shards = sorted(CORBT_DIR.glob("train_*.parquet"))
    if not shards:
        return []
    print(f"  Streaming {len(shards)} corbt/all-recipes shards into {N_REGIONS} regions across {n_workers} workers ...", flush=True)

    def batch_iter():
        for spath in shards:
            pf = pq.ParquetFile(spath)
            for batch in pf.iter_batches(batch_size=8192, columns=["input"]):
                yield batch.column(0).to_pylist()

    all_rows: List[Tuple] = []
    reg_seen = [0] * N_REGIONS
    PER_REG_CAP = 15_000
    raw_batches = 0
    t0 = time.time()

    with mp.Pool(processes=n_workers) as pool:
        for res in pool.imap_unordered(parse_corbt_batch_v5, batch_iter(), chunksize=2):
            raw_batches += 1
            for row in res:
                ri = row[2]
                if reg_seen[ri] < PER_REG_CAP:
                    all_rows.append(row)
                    reg_seen[ri] += 1
            if raw_batches % 75 == 0:
                print(f"    processed ~{raw_batches * 8192:,} corbt rows -> kept {len(all_rows):,} ({time.time()-t0:.1f}s)", flush=True)
    print(f"  Finished corbt stream: {len(all_rows):,} {N_REGIONS}-region classified recipes ({time.time()-t0:.1f}s)", flush=True)
    return all_rows


def main() -> None:
    t_start = time.time()
    print(f"=== Step 1: Loading V5 Harvest + New HF Corpora + V4 Harvest + Multilingual + Curated ===")
    scraped_v5 = load_scraped_jsonl(SCRAPED_V5_PATH, popularity=3.8)
    hf_v5 = load_v5_hf_datasets()
    scraped_v4 = load_scraped_jsonl(RAW_DIR / "scraped_v4.jsonl", popularity=3.6)
    multi_raw = BC3.load_multilingual_and_web_records()
    for r in multi_raw:
        r["target_regions"] = []
    existing_raw = BC.load_all_raw_recipes()
    for r in existing_raw:
        r["target_regions"] = []

    all_curated_raw = scraped_v5 + hf_v5 + scraped_v4 + multi_raw + existing_raw
    print(f"  Total non-corbt raw recipes to classify into {N_REGIONS} regions: {len(all_curated_raw):,}", flush=True)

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

        reg_idx = classify_region_112(title, rec.get("raw_cuisine", ""), ings, rec.get("target_regions"))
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

    print(f"  Classified V5+V4+multilingual+curated recipes: {len(curated_parsed):,}", flush=True)

    print(f"\n=== Step 2: Streaming 2.14M corbt/all-recipes into {N_REGIONS} regions ===")
    corbt_parsed = stream_corbt_v5(n_workers=8)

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

    # -----------------------------------------------------------------------
    # Step 3: Build 1,024 canonical multilingual ingredient vocab (D_struct=1088, D_in=1344)
    # -----------------------------------------------------------------------
    N_ING = 1024
    print(f"\n=== Step 3: Building {N_ING}-ingredient multilingual vocab (D_struct=1088, D_in=1344) ===")
    anchors = build_all_anchors_112()
    must_keep: Set[str] = set()
    for reg in REGIONS:
        for s in reg.get("signatureIngredients", []):
            c = MV.canonicalize_ingredient_v6(s)
            if c:
                must_keep.add(c)
    for anc in anchors:
        must_keep.update(anc["ings"])
    must_keep.update(T.INGREDIENT_SENSORY.keys())

    selected_ings: List[str] = []
    seen_vocab: Set[str] = set()
    for ing in sorted(must_keep):
        if ing and ing not in seen_vocab and 2 <= len(ing) <= 26 and not re.search(r"[^a-z\s'-]", ing):
            seen_vocab.add(ing)
            selected_ings.append(ing)
    for ing, cnt in ing_counter.most_common(3600):
        if len(selected_ings) >= N_ING:
            break
        if ing in seen_vocab:
            continue
        if len(ing) < 2 or len(ing) > 24 or re.search(r"[^a-z\s'-]", ing):
            continue
        if ing in {"salt pepper", "salt and pepper", "pepper", "salt", "water", "oil"}:
            continue
        if cnt < 8:
            break
        seen_vocab.add(ing)
        selected_ings.append(ing)

    assert len(selected_ings) == N_ING, f"Expected {N_ING} ingredients, got {len(selected_ings)}"
    ing_to_idx = {ing: i for i, ing in enumerate(selected_ings)}
    D_STRUCT = N_ING + 24 + 16 + 20 + 4  # 1088 exact!

    df_counts = np.ones(D_STRUCT, dtype=np.float64)
    reg_ing_counts = np.ones((N_REGIONS, N_ING), dtype=np.float64) * 0.5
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
    p_given_r = reg_ing_counts / reg_totals[:, None]
    reg_specificity = np.log((p_given_r + 1e-4) / (p_global + 1e-4)).astype(np.float32)

    # -----------------------------------------------------------------------
    # Step 4: Curate ~27,000–28,800 museum-grade dishes across ALL 112 regions!
    # -----------------------------------------------------------------------
    print(f"\n=== Step 4: Curating ~28,000 deduplicated course-clean dishes across {N_REGIONS} regions ===")
    catalog: List[Dict] = []
    used_keys: Set[Tuple[int, str]] = set()
    used_titles_lower: Set[str] = set()
    featured_ids: List[int] = []
    FEATURED_NAMES = {
        "Butter Chicken", "Penang Asam Laksa", "Ayam Buah Keluak", "Sarawak Laksa",
        "Rendang Padang", "Mapo Tofu", "Tonkotsu Ramen", "Pho Bo",
        "Cacio e Pepe", "Coq au Vin", "Ukrainian Borscht", "Polish Pierogi Ruskie",
        "Hungarian Chicken Paprikash", "Uzbek Lamb Plov", "Ghormeh Sabzi",
        "Jollof Rice", "Cape Malay Bobotie", "Kenyan Nyama Choma",
        "Bahian Moqueca de Peixe", "Oaxacan Mole Negro", "Tacos al Pastor",
        "Quebecois Poutine", "Hawaiian Ahi Poke Bowl", "Tex-Mex Beef Fajitas",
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

    for anc in anchors:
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

    # Target 285 dishes per region -> ~27,000–28,800 dishes -> strictly <= 9.4 MB raw / ~5.0 MB gzip!
    PER_REG_TARGET = 285
    for ri in range(N_REGIONS):
        pool = per_reg_cands[ri]
        pool.sort(key=lambda x: x[0], reverse=True)
        craft_kept: Dict[int, List[Set[str]]] = collections.defaultdict(list)
        craft_counts: collections.Counter = collections.Counter()
        added_r = sum(1 for c in catalog if c["reg_idx"] == ri)

        for craft_cap in (65, 160):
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

    print(f"  Final curated V5 catalog: {len(catalog):,} distinct course-clean dishes across {N_REGIONS} regions!")
    cat_rc = collections.Counter(d["reg_idx"] for d in catalog)
    for idx, reg in enumerate(REGIONS):
        if idx >= 46 or cat_rc[idx] < 100:
            print(f"    [{idx:3d}] {reg['shortName']:19s} ({reg['macroRegion']:16s}): {cat_rc[idx]:4d} dishes (train={reg_counts[idx]:6,d})")

    # -----------------------------------------------------------------------
    # Step 5: Encode CSR [1088] + int8 UTF-8 multilingual char-hash [256]
    # -----------------------------------------------------------------------
    print(f"\n=== Step 5: Encoding CSR struct [{D_STRUCT}] + int8 256-d multilingual char-hash ===")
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
        OUT_DIR / "train_data_v5.npz",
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

    cat_ing_freq = [0] * N_ING
    for d in catalog:
        for idx in d["ing_ids"]:
            cat_ing_freq[idx] += 1

    with open(OUT_DIR / "vocab_v5.json", "w", encoding="utf-8") as f:
        json.dump({
            "d_in": D_STRUCT + 256,
            "d_struct": D_STRUCT,
            "n_regions": N_REGIONS,
            "n_macros": len(MACRO_IDS),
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
    with open(OUT_DIR / "catalog_v5.json", "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False)

    print(f"\n[DONE] Built V5 {N_REGIONS}-region corpus ({n_train:,} training recipes, {len(catalog):,} dishes) in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
