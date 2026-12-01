"""
foodmap.lol V11 — Authenticity-First Global Corpus Builder for FlavorNet-V8
(8 Continents -> 195 Countries -> 316 Leaf Culinary Regions:
 incl. 23 US city/regional cuisines + 18 Russian regional/city cuisines!)

Enforces ALL 6 Mandatory Authenticity Rules from ml/RECIPE_AUDIT_REPORT.md §4:
  Rule 1: Hard-Reject Clickbait, Diet, Appliance, Possessive, Chain-Restaurant & Listicle Titles
  Rule 2: DELETE corbt generic pantry-staple fallback (explicit non-generic regional title match ONLY)
  Rule 3: Load-Time Poison-Keyword Firewall on WORLD_HIERARCHY_V8.json
  Rule 4: Two-Tier Blog Trust Gate + Frontier/City Spillover Guard (all 23 US & 18 RU leaves require explicit city/regional signals!)
  Rule 5: Cross-Country FOREIGN_CONFLICT Firewall + Muslim-Majority Pork Guard + Non-Western Pizza Guard
  Rule 6: Authenticity Quality Score (auth_score >= 4.0 admission floor; sorted auth_score DESC, popularity DESC)

Outputs (into ml/processed_v8/):
  - train_data_v8.npz (CSR 1088-d struct + int8 256-d UTF-8 char-hash + 316-leaf & 8-continent labels)
  - vocab_v8.json     (1,024 canonical multilingual ingredients + hierarchy metadata)
  - catalog_v8.json   (~25,000–27,500 100%-authentic deduplicated dishes across ALL 195 countries / 316 leaves)
  - leaves_v8.json    (exact 316 leaf order for export_bundle_v8.py)
"""

from __future__ import annotations

import collections
import json
import math
import multiprocessing as mp
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import numpy as np
import pyarrow.parquet as pq

import audit_atlas_v6 as AUDIT
import build_corpus as BC
import build_corpus_v2 as BC2
import build_corpus_v3 as BC3
import build_corpus_v5 as BC5
import build_corpus_v7 as BC7
import multilingual_vocab as MV
import taxonomy as T

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw"
CORBT_DIR = RAW_DIR / "corbt"
HF_RU_PATH = BASE_DIR / "raw_v5" / "hf" / "rurecipes_93k.parquet"
OUT_DIR = BASE_DIR / "processed_v8"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load WORLD_HIERARCHY_V8.json (8 Continents -> 195 Countries -> 316 Leaves)
# ---------------------------------------------------------------------------

HIER = json.loads((BASE_DIR / "WORLD_HIERARCHY_V8.json").read_text(encoding="utf-8"))
CONTINENTS: List[Dict] = HIER["continents"]
CONT_IDS: List[str] = [c["id"] for c in CONTINENTS]
CONT_ID_TO_IDX: Dict[str, int] = {cid: i for i, cid in enumerate(CONT_IDS)}

COUNTRIES: List[Dict] = HIER["countries"]
COUNTRY_BY_ID: Dict[str, Dict] = {c["id"]: c for c in COUNTRIES}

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
        "prominence": pc.get("prominence", 3),
        "keywords": list(dict.fromkeys(r.get("keywords", []) + r.get("iconicDishes", []))),
        "signatureIngredients": r.get("signatureIngredients", []),
        "iconicDishes": r.get("iconicDishes", []),
    })

for c in COUNTRIES:
    if not c.get("childIds"):
        LEAVES.append({
            "id": c["id"],
            "name": c["name"],
            "shortName": c["shortName"],
            "city": c["name"],
            "lat": c["lat"],
            "lon": c["lon"],
            "countryId": c["id"],
            "countryName": c["name"],
            "iso2": c["iso2"],
            "flag": c["flag"],
            "continent": c["continent"],
            "tier": "country",
            "prominence": c.get("prominence", 3),
            "keywords": list(dict.fromkeys(c.get("keywords", []) + c.get("iconicDishes", []))),
            "signatureIngredients": c.get("signatureIngredients", []),
            "iconicDishes": c.get("iconicDishes", []),
        })

N_LEAVES = len(LEAVES)
assert N_LEAVES == HIER["leafCount"] == 316, f"Expected 316 leaves, got {N_LEAVES}"
assert len(COUNTRIES) == 195, f"Expected 195 countries, got {len(COUNTRIES)}"

LEAF_ID_TO_IDX: Dict[str, int] = {lf["id"]: i for i, lf in enumerate(LEAVES)}
LEAF_CONT_IDX: List[int] = [CONT_ID_TO_IDX[lf["continent"]] for lf in LEAVES]
LEAF_COUNTRY_ID: List[str] = [lf["countryId"] for lf in LEAVES]

COUNTRY_TO_LEAF_IDXS: Dict[str, List[int]] = collections.defaultdict(list)
for _i, _lf in enumerate(LEAVES):
    COUNTRY_TO_LEAF_IDXS[_lf["countryId"]].append(_i)

# Specialized city/frontier sub-regions that MUST receive an explicit regional/city keyword match
# (never catch-all country-level "American" or "Russian" spillover!)
STRICT_CITY_SUBREGIONS: Set[str] = {
    # All 14 newly added US cities/regions + Alaska
    "us_alaska", "us_philadelphia_pa", "us_chesapeake_baltimore", "us_buffalo_upstate_ny",
    "us_lowcountry_charleston", "us_carolinas_bbq", "us_miami_florida", "us_detroit_michigan",
    "us_st_louis_kc", "us_cincinnati_appalachia", "us_minnesota_wisconsin",
    "us_new_mexico_arizona", "us_san_francisco_norcal", "us_los_angeles_socal", "us_mountain_west",
    # All 8 newly added Russian regional/city cuisines + 5 Siberia/Far East leaves
    "ru_ural_west_siberia", "ru_central_siberia", "ru_yakutia_sakha", "ru_kamchatka_chukotka",
    "ru_primorye_far_east", "ru_karelia_pomor", "ru_golden_ring_tula", "ru_don_kuban_south",
    "ru_astrakhan_kalmykia", "ru_bashkortostan", "ru_altai_tuva", "ru_kaliningrad_baltic",
    "ru_sakhalin_kurils",
    # Other specialized V7 frontier/island leaves
    "ca_yukon_nwt", "ca_nunavut_arctic", "cn_tibet", "cn_xinjiang", "cn_inner_mongolia",
    "cn_manchuria_harbin", "id_sulawesi_maluku", "es_canary_islands", "pt_azores_madeira",
    "br_amazonas_manaus", "br_pantanal_centro_oeste", "ar_norte_salta", "ar_tierra_del_fuego",
    "au_perth_wa", "au_darwin_nt", "au_adelaide_sa", "au_red_centre_outback", "ng_north_hausa",
}

# Extend V7 poison keywords with any extra generic US/RU single-word tokens
V8_POISON_KEYWORDS: Set[str] = set(BC7.V7_POISON_KEYWORDS) | {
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
}

# Re-use BC7's strict banned title regex + also block "crazy" (fixes the 2 benign V7 spam hits -> 0 spam!)
V8_BANNED_TITLE_RE = re.compile(
    BC7.V7_BANNED_TITLE_RE.pattern + r"|\b(crazy|insane|to die for)\b",
    re.IGNORECASE,
)

# Non-Western pizza guard (fixes Brunei's Honey Barbecue Chicken Pizza & Gulf pizza leaks!)
PIZZA_TITLE_RE = re.compile(r"\bpizza\b", re.IGNORECASE)
PIZZA_ALLOWED_COUNTRIES = {"it", "us", "ar", "br", "ca", "au", "gb"}

# Also exclude `web8_let_the_baking_begin` just in case
DROPPED_NOISY_V8 = set(BC7.DROPPED_NOISY_SOURCES) | {"web8_let_the_baking_begin", "let_the_baking_begin"}

# Precompute Rule-3 Poison-Filtered Keyword & Distinctive-Ingredient Indexes across ALL 316 leaves
_WORD_TOK_RE = re.compile(r"[a-z0-9'-]+")
_LATIN_KW_NORM: Dict[str, List[int]] = collections.defaultdict(list)
_NONLATIN_BY_FIRST: Dict[str, List[Tuple[str, List[int]]]] = collections.defaultdict(list)
_NONLATIN_KW_TO_LEAVES: Dict[str, List[int]] = collections.defaultdict(list)
_LEAF_DISTINCT_SIG_INGS: List[Set[str]] = []
_LEAF_OWN_COUNTRY_TOKENS: Dict[str, Set[str]] = collections.defaultdict(set)

# High-precision US & RU city/regional keywords that MUST stay indexed even if multi-word
EXPLICIT_V8_KEEP_KW: Set[str] = {
    "philly cheesesteak", "cheesesteak", "scrapple", "shoofly pie", "philadelphia", "pennsylvania dutch",
    "maryland crab cakes", "old bay", "pit beef", "smith island cake", "baltimore", "chesapeake", "coddies",
    "buffalo wings", "buffalo chicken", "beef on weck", "garbage plate", "utica greens", "chicken riggies", "spiedies", "cornell chicken",
    "shrimp and grits", "she-crab soup", "she crab soup", "frogmore stew", "lowcountry boil", "hoppin john", "benne wafers", "charleston", "lowcountry", "savannah",
    "carolina pulled pork", "lexington barbecue", "mustard bbq", "livermush", "hushpuppies", "moravian chicken pie", "north carolina", "south carolina",
    "cubano sandwich", "cuban sandwich", "key lime pie", "stone crab", "conch fritters", "frita cubana", "vaca frita", "medianoche", "miami",
    "detroit-style pizza", "detroit pizza", "coney dog", "upper peninsula pasty", "michigan pasty", "mackinac fudge", "traverse city cherry pie", "detroit", "michigan",
    "burnt ends", "kansas city ribs", "toasted ravioli", "st louis pork steaks", "gooey butter cake", "st louis", "kansas city",
    "cincinnati chili", "goetta", "kentucky hot brown", "hot brown", "kentucky burgoo", "pepperoni roll", "appalachian stack cake", "cincinnati", "kentucky", "appalachian",
    "juicy lucy", "jucy lucy", "tater tot hotdish", "hotdish", "wild rice soup", "beer brats", "fried cheese curds", "booyah", "wisconsin", "minnesota", "minneapolis",
    "hatch green chile", "green chile stew", "carne adovada", "navajo frybread", "frybread", "sonoran hot dog", "posole rojo", "biscochitos", "new mexico", "santa fe", "arizona", "tucson",
    "cioppino", "mission burrito", "dungeness crab", "hangtown fry", "dutch crunch", "san francisco",
    "french dip", "santa maria tri-tip", "tri-tip", "baja fish tacos", "korean bbq tacos", "california burrito", "los angeles",
    "colorado green chili", "rocky mountain trout", "bison burger", "funeral potatoes", "pastrami burger", "huckleberry pie", "colorado", "montana", "utah", "denver",
    # Russian regional English/transliterated keywords
    "kalitki", "karelian", "lohikeitto", "rybnik", "kozuli", "pozharsky", "tula pryanik", "pryanik", "pastila", "kalach", "suzdal", "yaroslavl",
    "don ukha", "kuban borscht", "kulesh", "rostov", "krasnodar", "astrakhan", "sturgeon ukha", "balyk", "berigi", "kalmyk", "dzhomba", "bortsoki", "dotur",
    "bashkir", "bashkortostan", "elesh", "vak-balesh", "gubadiya", "chak-chak", "kurut",
    "altai", "tuvan", "tuva", "talkan", "kara-mun", "maral", "boortsog",
    "konigsberger klopse", "königsberger klopse", "kaliningrad", "pelamida", "stroganina",
    "sakhalin", "kuksi", "morkovcha", "pyan-se", "pyanse", "paporotnik", "koryo-saram",
    "posikunchiki", "shangi", "sugudai", "indigirka", "kuerchekh", "yukola",
    # Kuwait & Brunei
    "machboos", "majboos", "mutabbaq samak", "gers ogaily", "ambuyat", "nasi katok", "kelupis", "kuwaiti", "bruneian",
}

for _i, _lf in enumerate(LEAVES):
    cid = _lf["countryId"]
    for part in re.split(r"[\s/,&()-]+", f"{_lf['countryName']} {_lf['name']} {_lf['city']}".lower()):
        if len(part) >= 4 and part not in V8_POISON_KEYWORDS:
            _LEAF_OWN_COUNTRY_TOKENS[cid].add(part)

    sig_set: Set[str] = set()
    for s in _lf["signatureIngredients"]:
        cs = MV.canonicalize_ingredient_v6(s) or s.lower()
        if cs and cs not in AUDIT.GENERIC_PANTRY_INGS:
            sig_set.add(cs)
    _LEAF_DISTINCT_SIG_INGS.append(sig_set)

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
        if norm not in EXPLICIT_V8_KEEP_KW:
            if norm in V8_POISON_KEYWORDS:
                continue
            if len(norm) < 4 and norm not in BC7.SHORT_NATIVE_ALLOWLIST:
                continue
            toks = norm.split()
            if len(toks) == 2 and toks[0] in V8_POISON_KEYWORDS and toks[1] in V8_POISON_KEYWORDS:
                continue
        if _i not in _LATIN_KW_NORM[norm]:
            _LATIN_KW_NORM[norm].append(_i)

for _kw, _lidxs in _NONLATIN_KW_TO_LEAVES.items():
    _NONLATIN_BY_FIRST[_kw[0]].append((_kw, _lidxs))

_COUNTRY_NAME_TO_ID: Dict[str, str] = dict(BC7._COUNTRY_NAME_TO_ID)
for c in COUNTRIES:
    cid = c["id"]
    _COUNTRY_NAME_TO_ID[c["name"].lower()] = cid
    _COUNTRY_NAME_TO_ID[c["shortName"].lower()] = cid


def has_foreign_conflict_v8(title: str, assigned_country_id: str) -> bool:
    if PIZZA_TITLE_RE.search(title) and assigned_country_id not in PIZZA_ALLOWED_COUNTRIES:
        return True
    t_low = title.lower()
    own_toks = _LEAF_OWN_COUNTRY_TOKENS.get(assigned_country_id, set())
    if any(tok in t_low for tok in own_toks if len(tok) >= 5):
        return False
    for _label, pat, allowed in AUDIT.FOREIGN_SIGNALS:
        if pat.search(title):
            if assigned_country_id not in allowed:
                return True
    return False


def clean_and_validate_title_v8(raw_title: str, allow_leading_strip: bool = False) -> Tuple[Optional[str], bool]:
    is_non_latin = any(ord(c) > 0x024F for c in raw_title)
    if is_non_latin:
        t = raw_title.strip()
        if 2 <= len(t) <= 72:
            return t, False
        return None, False

    t = BC3.clean_display_title(raw_title)
    if not t or len(t) < 3 or len(t) > 68:
        return None, False

    if (
        AUDIT.DIET_BUZZWORD_RE.search(raw_title)
        or AUDIT.APPLIANCE_SHORTCUT_RE.search(raw_title)
        or AUDIT.has_personal_possessive(raw_title)
        or AUDIT.has_personal_possessive(t)
        or AUDIT.has_personal_possessive(t.lower())
        or BC.JUNK_TITLE_RE.search(t)
    ):
        return None, False

    if allow_leading_strip:
        t_stripped = BC7.LEADING_FILLER_STRIP_RE.sub("", t).strip()
        t_stripped = BC7.LEADING_FILLER_STRIP_RE.sub("", t_stripped).strip()
        if len(t_stripped) >= 4:
            t = t_stripped
    else:
        if V8_BANNED_TITLE_RE.search(raw_title):
            return None, False

    if V8_BANNED_TITLE_RE.search(t):
        return None, False
    if BC7.SPICE_ONLY_RE.search(t) and len(t.split()) <= 3:
        return None, False
    if t.lower() in _COUNTRY_NAME_TO_ID and len(t.split()) <= 3:
        return None, False
    if re.search(r"[:;/\\()\[\]\"0-9]", t):
        return None, False
    if not BC3.is_readable_latin_title(t):
        return None, False
    return t, True


def extract_url_hints_v8(url: str) -> Tuple[Set[str], Set[int]]:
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
                w3 = f"{w2} {slug_words[i + 2]}"
                lh3 = _LATIN_KW_NORM.get(w3)
                if lh3 and len(lh3) <= 2:
                    lidxs.update(lh3)
    return cids, lidxs


def expand_target_hints_v8(target_countries: List[str], target_regions: List[str]) -> Set[int]:
    out: Set[int] = set()
    for cid in target_countries or []:
        for li in COUNTRY_TO_LEAF_IDXS.get(cid, []):
            out.add(li)
    for rid in target_regions or []:
        if rid in LEAF_ID_TO_IDX:
            out.add(LEAF_ID_TO_IDX[rid])
        elif rid in BC7.V6_TO_V7_LEAF_MAP:
            for mapped in BC7.V6_TO_V7_LEAF_MAP[rid]:
                if mapped in LEAF_ID_TO_IDX:
                    out.add(LEAF_ID_TO_IDX[mapped])
        elif rid in COUNTRY_TO_LEAF_IDXS:
            for li in COUNTRY_TO_LEAF_IDXS[rid]:
                out.add(li)
    return out


def classify_and_score_v8(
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
) -> Optional[Tuple[int, float]]:
    ing_set = set(ings)
    rc_low = (raw_cuisine or "").lower()
    mt_low = (meta_tags or "").lower()
    title_low = title.lower()
    meta_combined = f"{rc_low} {mt_low}".strip()

    is_encyclopedic = (trust_tier == "encyclopedic_country_tagged") or (source in BC7.ENCYCLOPEDIC_SOURCES)
    is_regional_strict = (trust_tier == "regional_strict")
    is_lifestyle = (trust_tier == "lifestyle_guarded")

    # 1. Explicit Indian sub-cuisine shortcut
    if rc_low:
        for key, lid in BC7.BC6.INDIAN_SUBCUISINE_MAP_206.items():
            if key in rc_low and lid in LEAF_ID_TO_IDX:
                li = LEAF_ID_TO_IDX[lid]
                cid = LEAF_COUNTRY_ID[li]
                if not has_foreign_conflict_v8(title, cid) and not BC7.violates_muslim_pork_guard(title, ings, lid, cid):
                    dist_hits = len(ing_set & _LEAF_DISTINCT_SIG_INGS[li])
                    return li, 5.2 + min(3.6, dist_hits * 1.2)

    # 2. Score TITLE 1/2/3-gram keywords
    title_scores: Dict[int, float] = {}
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
                wt = 5.6 if len(lh2) == 1 else 4.6
                for li in lh2:
                    title_scores[li] = title_scores.get(li, 0.0) + wt
            if i + 2 < nt:
                w3 = f"{w2} {t_words[i + 2]}"
                lh3 = _LATIN_KW_NORM.get(w3)
                if lh3:
                    for li in lh3:
                        title_scores[li] = title_scores.get(li, 0.0) + 6.2

    if any(ord(c) > 127 for c in title_low):
        seen_nl: Set[str] = set()
        for idx_c, ch in enumerate(title_low):
            if ord(ch) > 127 and ch in _NONLATIN_BY_FIRST:
                for kw_nl, lidxs in _NONLATIN_BY_FIRST[ch]:
                    if kw_nl not in seen_nl and title_low.startswith(kw_nl, idx_c):
                        seen_nl.add(kw_nl)
                        for li in lidxs:
                            title_scores[li] = title_scores.get(li, 0.0) + 5.0

    # Rule 2: For corbt recipes, REQUIRE explicit regional keyword in TITLE!
    if is_corbt:
        if not title_scores:
            return None
        best_li = -1
        best_sc = 0.0
        for li, tsc in title_scores.items():
            dist_hits = len(ing_set & _LEAF_DISTINCT_SIG_INGS[li])
            sc = tsc + min(3.6, dist_hits * 1.2)
            if sc > best_sc:
                best_sc = sc
                best_li = li
        if best_li < 0 or title_scores.get(best_li, 0.0) < 4.0:
            return None
        lf = LEAVES[best_li]
        cid = lf["countryId"]
        if has_foreign_conflict_v8(title, cid):
            return None
        if BC7.violates_muslim_pork_guard(title, ings, lf["id"], cid):
            return None
        if cid not in BC7.ANGLO_COUNTRIES and AUDIT.GENERIC_WESTERN_RE.match(title) and title_scores[best_li] < 5.0:
            return None
        return best_li, best_sc

    # 3. Extract explicit country & leaf signals from cuisineHint, metaTags, URL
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

    url_cids, url_lidxs = extract_url_hints_v8(url)
    url_leaves: Set[int] = set(url_lidxs)
    for ucid in url_cids:
        url_leaves.update(COUNTRY_TO_LEAF_IDXS.get(ucid, []))

    raw_tc = target_countries or []
    raw_tr = target_regions or []
    narrow_target_leaves: Set[int] = set()
    if (is_regional_strict or (not is_lifestyle and not is_encyclopedic)) and len(raw_tc) <= 8 and len(raw_tr) <= 8:
        narrow_target_leaves = expand_target_hints_v8(raw_tc, raw_tr)

    cand_pool: Set[int] = set(title_scores.keys()) | set(meta_scores.keys()) | meta_country_leaves | url_leaves
    if narrow_target_leaves and not is_lifestyle:
        cand_pool |= narrow_target_leaves

    if not cand_pool:
        return None

    best_li = -1
    best_auth = -99.0

    for li in cand_pool:
        lf = LEAVES[li]
        cid = lf["countryId"]

        if has_foreign_conflict_v8(title, cid):
            continue
        if BC7.violates_muslim_pork_guard(title, ings, lf["id"], cid):
            continue

        is_generic_w = bool(AUDIT.GENERIC_WESTERN_RE.match(title))
        t_sc = title_scores.get(li, 0.0)
        m_sc = meta_scores.get(li, 0.0)
        in_meta_c = li in meta_country_leaves
        in_url = li in url_leaves
        in_url_leaf = li in url_lidxs
        in_narrow_t = li in narrow_target_leaves
        dist_hits = len(ing_set & _LEAF_DISTINCT_SIG_INGS[li])

        if is_generic_w and cid not in BC7.ANGLO_COUNTRIES and t_sc < 4.5:
            continue

        # Block generic country-level spillover into specialized US/RU cities & frontier sub-regions!
        if lf["id"] in STRICT_CITY_SUBREGIONS and t_sc < 4.0 and m_sc < 3.0 and not in_url_leaf:
            continue

        if is_lifestyle and t_sc < 4.0 and m_sc < 3.0 and not in_meta_c and not in_url and dist_hits < 2:
            continue

        auth = 0.0
        if t_sc >= 4.0:
            auth += 4.5 + min(2.2, (t_sc - 4.0) * 0.35)
        elif t_sc > 0:
            auth += t_sc * 0.8

        if is_encyclopedic and (in_meta_c or in_url or m_sc >= 3.0):
            auth += 4.5
        elif in_meta_c or in_url or m_sc >= 3.0:
            auth += 3.2

        if in_narrow_t and is_regional_strict:
            auth += 3.2
        elif in_narrow_t:
            auth += 2.2

        auth += min(3.8, dist_hits * 1.3)

        if t_sc > 0 and lf["tier"] == "region":
            auth += 0.45

        if auth > best_auth:
            best_auth = auth
            best_li = li

    if best_li < 0 or best_auth < 3.0:
        return None
    return best_li, best_auth


# ---------------------------------------------------------------------------
# 2. Iconic Curated Anchors for ALL 14 New US Cities + 8 New Russian Regions + Kuwait/Brunei!
# ---------------------------------------------------------------------------

NEW_V8_ANCHORS: List[Dict] = [
    # --- 14 NEW US CITY / REGIONAL CUISINES ---
    # 1. Philadelphia & PA Dutch
    {"name": "Philly Cheesesteak", "reg": "us_philadelphia_pa", "ings": ["beef", "provolone", "onion", "bell pepper", "bread", "butter", "olive oil", "black pepper"], "techs": ["sear"], "cook": 20, "blurb": "Griddle-seared thinly shaved Philadelphia ribeye folded with sweet caramelized onions and molten cheese in a crusty roll."},
    {"name": "Pennsylvania Dutch Shoofly Pie", "reg": "us_philadelphia_pa", "ings": ["molasses", "brown sugar", "flour", "butter", "egg", "cinnamon", "nutmeg", "baking soda"], "techs": ["bake"], "cook": 55, "blurb": "Lancaster County rich dark-molasses hearth pie crowned with a sweet golden brown-sugar crumb topping."},
    {"name": "Philadelphia Roast Pork with Broccoli Rabe", "reg": "us_philadelphia_pa", "ings": ["pork", "broccoli", "provolone", "garlic", "rosemary", "fennel seed", "olive oil", "bread"], "techs": ["roast", "braise"], "cook": 120, "blurb": "South Philly herb-roasted pork sliced juicy into a seeded roll with garlicky bitter greens and sharp aged provolone."},

    # 2. Baltimore & Chesapeake
    {"name": "Maryland Lump Crab Cakes", "reg": "us_chesapeake_baltimore", "ings": ["crab", "mayonnaise", "dijon mustard", "worcestershire", "egg", "bread crumbs", "parsley", "lemon", "paprika", "cayenne"], "techs": ["sear", "bake"], "cook": 25, "blurb": "Chesapeake Bay jumbo lump crab cakes seasoned with savory celery-paprika spice and seared golden crisp."},
    {"name": "Baltimore Pit Beef Sandwich", "reg": "us_chesapeake_baltimore", "ings": ["beef", "horseradish", "mayonnaise", "onion", "garlic", "paprika", "black pepper", "bread"], "techs": ["grill", "smoke"], "cook": 45, "blurb": "Charcoal-seared Baltimore beef sliced paper-thin onto a Kaiser roll with crisp raw onion and pungent tiger sauce."},
    {"name": "Maryland Smith Island Layer Cake", "reg": "us_chesapeake_baltimore", "ings": ["flour", "butter", "sugar", "egg", "milk", "cocoa", "chocolate", "vanilla"], "techs": ["bake"], "cook": 75, "blurb": "Chesapeake Island signature multi-layer golden sponge cake stacked high with glossy cooked chocolate fudge."},

    # 3. Buffalo & Upstate NY
    {"name": "Buffalo Chicken Wings", "reg": "us_buffalo_upstate_ny", "ings": ["chicken wing", "hot sauce", "butter", "vinegar", "garlic", "cayenne", "celery", "blue cheese"], "techs": ["deep_fry", "glaze"], "cook": 30, "blurb": "Crisp golden Buffalo-born chicken wings tossed fiery in tangy cayenne-butter glaze with cool blue cheese."},
    {"name": "Buffalo Beef on Weck", "reg": "us_buffalo_upstate_ny", "ings": ["beef", "caraway", "horseradish", "beef stock", "garlic", "black pepper", "bread"], "techs": ["roast"], "cook": 75, "blurb": "Western New York slow-roasted rare beef piled on a warm caraway-and-coarse-salt kummelweck roll with horseradish."},
    {"name": "Utica Greens", "reg": "us_buffalo_upstate_ny", "ings": ["escarole", "prosciutto", "garlic", "red pepper flakes", "parmesan", "bread crumbs", "olive oil", "chicken stock"], "techs": ["sear", "bake"], "cook": 25, "blurb": "Upstate New York garlicky braised escarole baked bubbling with crisp prosciutto, hot cherry peppers, and parmesan crumbs."},

    # 4. Charleston & Lowcountry
    {"name": "Charleston Shrimp and Grits", "reg": "us_lowcountry_charleston", "ings": ["shrimp", "cornmeal", "bacon", "cheddar", "butter", "garlic", "scallion", "lemon", "cayenne", "chicken stock"], "techs": ["sear", "simmer"], "cook": 30, "blurb": "Lowcountry plump coastal shrimp seared in smoky bacon-garlic gravy over velvety stone-ground cheddar grits."},
    {"name": "Charleston She-Crab Soup", "reg": "us_lowcountry_charleston", "ings": ["crab", "heavy cream", "butter", "onion", "celery", "white wine", "nutmeg", "paprika", "worcestershire", "chive"], "techs": ["simmer"], "cook": 45, "blurb": "Silky Lowcountry bisque enriched with sweet blue crab, dry sherry warmth, gentle mace, and cream."},
    {"name": "Lowcountry Frogmore Stew", "reg": "us_lowcountry_charleston", "ings": ["shrimp", "sausage", "corn", "potato", "onion", "lemon", "garlic", "bay leaf", "paprika", "cayenne"], "techs": ["boil"], "cook": 35, "blurb": "Festive Sea Islands coastal boil of sweet shrimp, smoky sausage, sweet corn, and tender red potatoes in spiced broth."},

    # 5. The Carolinas BBQ
    {"name": "Eastern North Carolina Pulled Pork", "reg": "us_carolinas_bbq", "ings": ["pork", "vinegar", "red pepper flakes", "brown sugar", "cayenne", "black pepper", "cabbage"], "techs": ["smoke", "slow_simmer"], "cook": 180, "blurb": "Hickory-smoked Carolina chopped pork shoulder splashed bright with tangy peppery cider vinegar mop sauce."},
    {"name": "South Carolina Mustard BBQ Pork", "reg": "us_carolinas_bbq", "ings": ["pork", "mustard", "honey", "vinegar", "brown sugar", "worcestershire", "garlic", "paprika", "cayenne"], "techs": ["smoke", "braise"], "cook": 150, "blurb": "Midlands South Carolina slow-smoked pork lacquered in tangy golden yellow-mustard and warm spice barbecue sauce."},
    {"name": "Carolina Crispy Hushpuppies", "reg": "us_carolinas_bbq", "ings": ["cornmeal", "flour", "onion", "buttermilk", "egg", "baking powder", "cayenne", "butter"], "techs": ["deep_fry"], "cook": 20, "blurb": "Golden fried Carolina sweet-onion buttermilk cornmeal fritters served piping hot alongside smoky barbecue."},

    # 6. Miami & South Florida
    {"name": "Miami Cubano Sandwich", "reg": "us_miami_florida", "ings": ["pork", "ham", "swiss cheese", "cucumber", "mustard", "butter", "bread", "garlic", "orange", "lime"], "techs": ["roast", "sear"], "cook": 25, "blurb": "Crisp pressed Little Havana Cuban bread layered with citrus-mojo roast pork, glazed ham, tangy pickles, mustard, and Swiss."},
    {"name": "Florida Key Lime Pie", "reg": "us_miami_florida", "ings": ["lime", "egg yolk", "condensed milk", "butter", "sugar", "heavy cream", "flour"], "techs": ["bake"], "cook": 35, "blurb": "Tart, silky Florida Keys custard pie bursting with aromatic lime zest inside a crisp toasted graham crust."},
    {"name": "Key West Conch Fritters", "reg": "us_miami_florida", "ings": ["white fish", "bell pepper", "onion", "celery", "garlic", "lime", "flour", "egg", "cayenne", "cilantro"], "techs": ["deep_fry"], "cook": 25, "blurb": "Crisp golden South Florida island seafood fritters speckled with sweet peppers, bright lime, and warm chili."},

    # 7. Detroit & Michigan
    {"name": "Detroit-Style Square Pizza", "reg": "us_detroit_michigan", "ings": ["flour", "yeast", "mozzarella", "cheddar", "tomato", "pepperoni", "garlic", "oregano", "olive oil"], "techs": ["ferment", "bake"], "cook": 45, "blurb": "Airy Motor City pan pizza with caramelized crispy frico cheese edges, brick cheese, and racing stripes of rich tomato sauce."},
    {"name": "Michigan Upper Peninsula Pasty", "reg": "us_detroit_michigan", "ings": ["beef", "potato", "rutabaga", "carrot", "onion", "butter", "flour", "black pepper", "thyme"], "techs": ["fold", "bake"], "cook": 65, "blurb": "Flaky golden Yooper miners' hand pie packed hearty with diced beef, sweet rutabaga, potato, and onion."},
    {"name": "Detroit Coney Dog", "reg": "us_detroit_michigan", "ings": ["sausage", "ground beef", "onion", "tomato paste", "cumin", "paprika", "chili powder", "mustard", "bread"], "techs": ["simmer", "grill"], "cook": 30, "blurb": "Snap-casing Detroit frankfurter topped with savory spiced all-beef chili sauce, diced white onion, and yellow mustard."},

    # 8. Kansas City & St. Louis
    {"name": "Kansas City Burnt Ends", "reg": "us_st_louis_kc", "ings": ["beef", "brown sugar", "molasses", "paprika", "garlic", "onion", "tomato sauce", "vinegar", "black pepper"], "techs": ["smoke", "glaze"], "cook": 180, "blurb": "Oak-smoked Kansas City brisket point cubes double-glazed sticky and caramelized in sweet smoky molasses sauce."},
    {"name": "St. Louis Toasted Ravioli", "reg": "us_st_louis_kc", "ings": ["pasta", "ground beef", "parmesan", "ricotta", "bread crumbs", "egg", "tomato", "garlic", "basil", "oregano"], "techs": ["deep_fry"], "cook": 25, "blurb": "The Hill's iconic golden breaded beef ravioli fried crisp, dusted with parmesan, and dipped in warm marinara."},
    {"name": "St. Louis Gooey Butter Cake", "reg": "us_st_louis_kc", "ings": ["butter", "cream cheese", "sugar", "powdered sugar", "flour", "egg", "vanilla", "milk"], "techs": ["bake"], "cook": 45, "blurb": "Beloved Gateway City bakery classic: tender golden cake base beneath a rich, custard-soft cream cheese top."},

    # 9. Cincinnati & Appalachia
    {"name": "Cincinnati Five-Way Chili", "reg": "us_cincinnati_appalachia", "ings": ["ground beef", "pasta", "cheddar", "kidney bean", "onion", "cinnamon", "allspice", "cloves", "cocoa", "tomato paste", "chili powder"], "techs": ["simmer"], "cook": 75, "blurb": "Queen City warm cinnamon-and-cocoa spiced chili ladled over spaghetti with beans, onions, and a mountain of cheddar."},
    {"name": "Kentucky Hot Brown", "reg": "us_cincinnati_appalachia", "ings": ["turkey", "bacon", "tomato", "bread", "butter", "flour", "milk", "parmesan", "cheddar", "nutmeg"], "techs": ["bake", "emulsify"], "cook": 25, "blurb": "Louisville's open-faced roasted turkey toast broiled bubbling under velvety Mornay sauce with crisp bacon and tomato."},
    {"name": "West Virginia Pepperoni Roll", "reg": "us_cincinnati_appalachia", "ings": ["flour", "yeast", "pepperoni", "mozzarella", "butter", "milk", "sugar", "egg"], "techs": ["ferment", "bake"], "cook": 45, "blurb": "Pillowy Appalachian coal-country soft yeast rolls baked golden around spiced pepperoni and melted provolone."},

    # 10. Upper Midwest — Minneapolis & Wisconsin
    {"name": "Minneapolis Juicy Lucy Burger", "reg": "us_minnesota_wisconsin", "ings": ["ground beef", "cheddar", "onion", "butter", "cucumber", "bread", "black pepper", "worcestershire"], "techs": ["sear", "grill"], "cook": 20, "blurb": "Twin Cities icon: seared beef patty stuffed inside with a molten core of sharp cheddar and caramelized onions."},
    {"name": "Minnesota Wild Rice Soup", "reg": "us_minnesota_wisconsin", "ings": ["wild rice", "chicken", "mushroom", "carrot", "celery", "onion", "heavy cream", "butter", "chicken stock", "thyme"], "techs": ["simmer"], "cook": 55, "blurb": "Northwoods nutty Minnesota wild rice simmered velvety with tender chicken, woodsy mushrooms, and sweet cream."},
    {"name": "Wisconsin Beer-Battered Cheese Curds", "reg": "us_minnesota_wisconsin", "ings": ["cheddar", "beer", "flour", "egg", "garlic", "paprika", "baking powder"], "techs": ["deep_fry"], "cook": 20, "blurb": "Squeaky Wisconsin dairy curds dipped in crisp golden lager batter and fried molten hot."},

    # 11. New Mexico & Arizona
    {"name": "New Mexico Hatch Green Chile Stew", "reg": "us_new_mexico_arizona", "ings": ["pork", "green chili", "potato", "tomato", "onion", "garlic", "cumin", "oregano", "chicken stock"], "techs": ["braise", "simmer"], "cook": 75, "blurb": "Fire-roasted Hatch green chiles slow-simmered with tender pork, potatoes, and earthy oregano in Santa Fe broth."},
    {"name": "New Mexican Carne Adovada", "reg": "us_new_mexico_arizona", "ings": ["pork", "ancho chili", "guajillo chili", "garlic", "onion", "oregano", "cumin", "vinegar", "honey"], "techs": ["marinate", "braise"], "cook": 150, "blurb": "High-desert pork shoulder braised falling-apart tender in velvety sun-dried crimson New Mexico chile sauce."},
    {"name": "Navajo Frybread Tacos", "reg": "us_new_mexico_arizona", "ings": ["flour", "baking powder", "milk", "ground beef", "pinto bean", "cheddar", "lettuce", "tomato", "green chili", "onion"], "techs": ["deep_fry", "sear"], "cook": 35, "blurb": "Puffy golden Southwest frybread piled warm with seasoned beef, pinto beans, green chile, cheddar, and crisp greens."},

    # 12. San Francisco & Northern California
    {"name": "San Francisco Cioppino", "reg": "us_san_francisco_norcal", "ings": ["crab", "shrimp", "clam", "mussel", "white fish", "tomato", "white wine", "fennel", "garlic", "onion", "red pepper flakes", "parsley"], "techs": ["simmer"], "cook": 45, "blurb": "North Beach fishermen's stew of sweet Dungeness crab, clams, prawns, and fish in garlicky white-wine tomato broth."},
    {"name": "San Francisco Mission Burrito", "reg": "us_san_francisco_norcal", "ings": ["flour tortilla", "beef", "black bean", "rice", "avocado", "sour cream", "cheddar", "tomato", "cilantro", "lime", "jalapeno"], "techs": ["grill", "fold"], "cook": 30, "blurb": "Steamed giant Mission District tortilla packed generously with charred carne asada, cilantro-lime rice, beans, and salsa."},
    {"name": "San Francisco Sourdough Clam Chowder", "reg": "us_san_francisco_norcal", "ings": ["clam", "potato", "bacon", "heavy cream", "celery", "onion", "butter", "thyme", "bread"], "techs": ["simmer"], "cook": 40, "blurb": "Fisherman's Wharf velvety clam and smoky bacon chowder ladled steaming into a tangy crusty sourdough bowl."},

    # 13. Los Angeles & Southern California
    {"name": "Los Angeles French Dip Sandwich", "reg": "us_los_angeles_socal", "ings": ["beef", "beef stock", "onion", "garlic", "thyme", "worcestershire", "provolone", "bread", "butter"], "techs": ["roast", "simmer"], "cook": 90, "blurb": "Downtown LA classic: thinly sliced roast beef on a crisp French roll dipped generously in rich herb-infused au jus."},
    {"name": "Santa Maria Tri-Tip", "reg": "us_los_angeles_socal", "ings": ["beef", "garlic", "black pepper", "rosemary", "oregano", "olive oil", "pinto bean", "tomato"], "techs": ["grill", "smoke"], "cook": 40, "blurb": "Central Coast red-oak grilled tri-tip steak crusted bold in coarse cracked pepper, garlic, and herbs, carved juicy."},
    {"name": "SoCal Baja Fish Tacos", "reg": "us_los_angeles_socal", "ings": ["white fish", "corn tortilla", "cabbage", "lime", "sour cream", "mayonnaise", "beer", "flour", "cilantro", "jalapeno"], "techs": ["deep_fry"], "cook": 25, "blurb": "Crisp beer-battered Pacific fish tucked into warm corn tortillas with crunchy slaw, bright lime, and tangy crema."},

    # 14. Rocky Mountains & Mountain West
    {"name": "Colorado Pork Green Chili", "reg": "us_mountain_west", "ings": ["pork", "green chili", "tomatillo", "tomato", "onion", "garlic", "cumin", "oregano", "chicken stock", "lime"], "techs": ["braise", "simmer"], "cook": 75, "blurb": "Denver's thick, smoky roasted Pueblo green chile and tender pork stew seasoned with cumin, oregano, and lime."},
    {"name": "Pan-Seared Rocky Mountain Trout", "reg": "us_mountain_west", "ings": ["white fish", "butter", "almond", "lemon", "garlic", "thyme", "parsley", "flour"], "techs": ["sear"], "cook": 20, "blurb": "Crisp-skinned mountain-stream rainbow trout pan-fried in browned almond-lemon butter and fresh herbs."},
    {"name": "Montana Bison Burger", "reg": "us_mountain_west", "ings": ["beef", "cheddar", "onion", "bacon", "garlic", "worcestershire", "bread", "black pepper"], "techs": ["grill", "sear"], "cook": 20, "blurb": "Big Sky lean seared bison burger stacked with smoky caramelized onions, sharp cheddar, and toasted brioche."},

    # --- 8 NEW RUSSIAN REGIONAL / CITY CUISINES (CRISP ENGLISH / TRANSLITERATED!) ---
    # 1. Karelia & Russian North (Pomor)
    {"name": "Karelian Kalitki Rye Pies", "reg": "ru_karelia_pomor", "ings": ["rye flour", "flour", "potato", "butter", "sour cream", "milk", "egg"], "techs": ["fold", "bake"], "cook": 45, "blurb": "Open-faced Karelian crimped rye-crust boats filled with velvety mashed potato and brushed warm with melted butter."},
    {"name": "Pomor Creamy Salmon Lohikeitto", "reg": "ru_karelia_pomor", "ings": ["salmon", "potato", "leek", "carrot", "heavy cream", "butter", "dill", "allspice", "bay leaf"], "techs": ["simmer"], "cook": 35, "blurb": "Northern Karelian silky wild salmon and tender potato soup scented with sweet leek, allspice, cream, and fresh dill."},
    {"name": "Northern Russian Rybnik Fish Pie", "reg": "ru_karelia_pomor", "ings": ["white fish", "salmon", "flour", "yeast", "onion", "butter", "dill", "bay leaf", "black pepper"], "techs": ["ferment", "bake"], "cook": 65, "blurb": "Arkhangelsk golden yeast-crusted whole-fillet fish pie steamed tender inside its aromatic buttery dough."},

    # 2. Golden Ring & Tula
    {"name": "Torzhok Pozharsky Chicken Cutlets", "reg": "ru_golden_ring_tula", "ings": ["chicken", "butter", "heavy cream", "bread", "onion", "egg", "black pepper", "nutmeg"], "techs": ["sear", "bake"], "cook": 35, "blurb": "Golden Ring's famed minced-chicken and cold-butter cutlets crusted in crisp golden toasted bread cubes."},
    {"name": "Tula Spiced Honey Pryanik", "reg": "ru_golden_ring_tula", "ings": ["flour", "honey", "butter", "sugar", "egg", "cinnamon", "cloves", "nutmeg", "ginger", "apricot"], "techs": ["bake"], "cook": 45, "blurb": "Stamped Tula aromatic honey gingerbread filled with tart orchard jam and brushed with glossy sugar glaze."},
    {"name": "Suzdal Cucumber and Herb Okroshka", "reg": "ru_golden_ring_tula", "ings": ["cucumber", "potato", "egg", "radish", "scallion", "dill", "sour cream", "horseradish", "dijon mustard"], "techs": ["raw_toss"], "cook": 20, "blurb": "Chilled Golden Ring summer soup brimming with crisp Suzdal garden cucumbers, fresh dill, radish, and tangy smetana."},

    # 3. Don & Kuban Cossack South
    {"name": "Don Cossack Tomato Fish Ukha", "reg": "ru_don_kuban_south", "ings": ["white fish", "tomato", "potato", "onion", "bell pepper", "carrot", "dill", "parsley", "bay leaf", "black pepper"], "techs": ["simmer"], "cook": 45, "blurb": "Rostov-on-Don bright ruby river-fish soup simmered with sweet southern tomatoes, garden herbs, and cracked pepper."},
    {"name": "Kuban Red Borscht", "reg": "ru_don_kuban_south", "ings": ["beef", "beet", "cabbage", "potato", "tomato", "bell pepper", "carrot", "onion", "garlic", "dill", "sour cream"], "techs": ["simmer"], "cook": 85, "blurb": "Southern Kuban ruby-sweet striped beet and sweet pepper borscht served steaming with garlic and thick smetana."},
    {"name": "Cossack Millet Kulesh", "reg": "ru_don_kuban_south", "ings": ["millet", "bacon", "potato", "onion", "garlic", "egg", "dill", "parsley", "black pepper"], "techs": ["simmer"], "cook": 40, "blurb": "Hearty steppe-fire creamy millet porridge enriched with crisp rendered pork fat, sweet caramelized onions, and herbs."},

    # 4. Astrakhan & Kalmykia (Lower Volga)
    {"name": "Astrakhan Royal Sturgeon Ukha", "reg": "ru_astrakhan_kalmykia", "ings": ["white fish", "potato", "carrot", "onion", "bay leaf", "dill", "parsley", "lemon", "black pepper"], "techs": ["simmer"], "cook": 50, "blurb": "Crystal-clear Volga Delta double-simmered sturgeon broth brightened with fresh dill, black peppercorns, and lemon."},
    {"name": "Kalmyk Berigi Boiled Dumplings", "reg": "ru_astrakhan_kalmykia", "ings": ["flour", "lamb", "ground beef", "onion", "garlic", "black pepper", "butter", "egg"], "techs": ["fold", "boil"], "cook": 45, "blurb": "Large pleated Kalmyk steppe dumplings filled with juicy chopped mutton and sweet onion, brushed with butter."},
    {"name": "Kalmyk Golden Bortsoki Pastries", "reg": "ru_astrakhan_kalmykia", "ings": ["flour", "yogurt", "butter", "egg", "sugar", "baking soda"], "techs": ["deep_fry"], "cook": 30, "blurb": "Pillowy golden fried steppe dough pillows served warm alongside savory mutton dishes or salted milk tea."},

    # 5. Bashkortostan (Ufa & Southern Urals)
    {"name": "Bashkir Elesh Meat and Potato Pies", "reg": "ru_bashkortostan", "ings": ["flour", "butter", "sour cream", "chicken", "potato", "onion", "black pepper", "chicken stock"], "techs": ["fold", "bake"], "cook": 60, "blurb": "Ufa's domed golden individual meat pies cradling juicy diced chicken, sweet onion, and tender potato."},
    {"name": "Bashkir Linden Honey Chak-Chak", "reg": "ru_bashkortostan", "ings": ["flour", "egg", "honey", "sugar", "butter", "walnut"], "techs": ["deep_fry", "glaze"], "cook": 40, "blurb": "Celebratory pyramid of crisp golden fried dough pearls glazed glossy in fragrant Bashkir wild linden honey."},
    {"name": "Bashkir Beshbarmak with Lamb", "reg": "ru_bashkortostan", "ings": ["lamb", "flour", "egg", "onion", "potato", "dill", "parsley", "bay leaf", "black pepper"], "techs": ["simmer", "boil"], "cook": 110, "blurb": "Southern Ural slow-simmered tender lamb laid over silky wide home-cut noodles drenched in sweet onion broth."},

    # 6. Altai & Tuva
    {"name": "Altai Braised Venison with Pine Nuts", "reg": "ru_altai_tuva", "ings": ["venison", "pine nut", "onion", "carrot", "garlic", "juniper berry", "bay leaf", "thyme", "red wine"], "techs": ["braise", "slow_simmer"], "cook": 115, "blurb": "Mountain Altai wild venison slow-braised fragrant with taiga juniper berries, toasted pine nuts, and root vegetables."},
    {"name": "Tuvan Crispy Khuushuur Meat Pies", "reg": "ru_altai_tuva", "ings": ["flour", "lamb", "ground beef", "onion", "garlic", "black pepper", "cumin"], "techs": ["fold", "deep_fry"], "cook": 35, "blurb": "Golden blistered Kyzyl crescent hand pies fried crisp around hand-chopped juicy mutton and fragrant onion."},
    {"name": "Tuvan Kara-Mun Spiced Mutton Broth", "reg": "ru_altai_tuva", "ings": ["lamb", "onion", "garlic", "potato", "carrot", "bay leaf", "black pepper", "dill"], "techs": ["simmer"], "cook": 95, "blurb": "Deeply restorative clear Tuvan steppe mutton broth enriched with sweet root vegetables and aromatic wild herbs."},

    # 7. Kaliningrad & Baltic Coast
    {"name": "Kaliningrad Konigsberger Klopse", "reg": "ru_kaliningrad_baltic", "ings": ["ground beef", "ground pork", "caper", "lemon", "heavy cream", "butter", "flour", "onion", "egg", "parsley"], "techs": ["poach", "simmer"], "cook": 45, "blurb": "Historic Kaliningrad tender poached meatballs cloaked in velvety tangy lemon-and-caper white sauce."},
    {"name": "Kaliningrad Pelamida Stroganina", "reg": "ru_kaliningrad_baltic", "ings": ["white fish", "red onion", "lemon", "olive oil", "black pepper", "bread", "dill"], "techs": ["raw_toss"], "cook": 15, "blurb": "Baltic port signature: paper-thin ribbons of chilled cured mackerel dressed bright with lemon, red onion, and cracked pepper."},
    {"name": "Baltic Smoked Fish Chowder", "reg": "ru_kaliningrad_baltic", "ings": ["white fish", "potato", "carrot", "onion", "heavy cream", "butter", "dill", "bay leaf", "black pepper"], "techs": ["simmer"], "cook": 35, "blurb": "Aromatic Curonian coast creamy smoked-fish soup finished with sweet root vegetables and feathery fresh dill."},

    # 8. Sakhalin & Kuril Islands
    {"name": "Sakhalin Koryo-Saram Kuksi Cold Noodles", "reg": "ru_sakhalin_kurils", "ings": ["noodle", "beef", "cucumber", "cabbage", "egg", "tomato", "soy sauce", "rice vinegar", "garlic", "coriander spice", "sesame oil", "cilantro"], "techs": ["boil", "raw_toss"], "cook": 35, "blurb": "Iconic Sakhalin chilled sweet-tart noodle bowl crowned with savory spiced beef, crisp pickled salads, and egg ribbons."},
    {"name": "Sakhalin Heh Spicy Marinated Fish", "reg": "ru_sakhalin_kurils", "ings": ["white fish", "carrot", "onion", "garlic", "rice vinegar", "soy sauce", "coriander spice", "red pepper flakes", "sesame oil", "cilantro"], "techs": ["pickle", "raw_toss"], "cook": 30, "blurb": "Zesty island raw fish cured bright in vinegar, toasted coriander, red chili, and crisp julienned vegetables."},
    {"name": "Sakhalin Stir-Fried Pork and Fern", "reg": "ru_sakhalin_kurils", "ings": ["pork", "green bean", "garlic", "onion", "soy sauce", "sesame oil", "red pepper flakes", "coriander spice"], "techs": ["stir_fry"], "cook": 25, "blurb": "Savory Far Eastern island skillet of seared pork and tender bracken greens perfumed with garlic, soy, and sesame."},

    # --- KUWAIT & BRUNEI AUTHENTIC ANCHORS (fixing V7 audit minor notes!) ---
    {"name": "Kuwaiti Chicken Machboos", "reg": "kw", "ings": ["basmati rice", "chicken", "cardamom", "cinnamon", "cloves", "turmeric", "saffron", "dried lime", "onion", "garlic", "raisin"], "techs": ["braise", "steam"], "cook": 75, "blurb": "Kuwait's fragrant national feast of spiced roasted chicken over golden saffron-and-loomi basmati rice."},
    {"name": "Kuwaiti Mutabbaq Samak", "reg": "kw", "ings": ["white fish", "basmati rice", "dried lime", "turmeric", "cardamom", "cumin", "coriander spice", "onion", "garlic", "cilantro"], "techs": ["sear", "steam"], "cook": 55, "blurb": "Crisp spiced Gulf fish nestled into caramelized-onion and warm loomi fragrant basmati rice."},
    {"name": "Kuwaiti Gers Ogaily Saffron Cake", "reg": "kw", "ings": ["flour", "egg", "sugar", "cardamom", "saffron", "sesame seed", "rose water", "milk", "butter"], "techs": ["bake"], "cook": 45, "blurb": "Golden aromatic Kuwaiti tea cake perfumed with crushed green cardamom, saffron threads, rose water, and toasted sesame."},
    {"name": "Bruneian Nasi Katok", "reg": "bn", "ings": ["chicken", "rice", "shallot", "garlic", "bird eye chili", "shrimp paste", "lime", "turmeric", "lemongrass"], "techs": ["deep_fry", "simmer"], "cook": 35, "blurb": "Bandar Seri Begawan's beloved crisp spiced fried chicken served warm with fragrant rice and fiery sambal."},
    {"name": "Bruneian Ambuyat with Cacah Tempoyak", "reg": "bn", "ings": ["tapioca", "bird eye chili", "shallot", "lime", "shrimp paste", "white fish", "garlic", "lemongrass"], "techs": ["simmer", "boil"], "cook": 30, "blurb": "Brunei's traditional glossy sago-starch delicacy dipped into bright tangy chili-lime and grilled-fish sauces."},
]


def build_all_anchors_v8() -> List[Dict]:
    out: List[Dict] = []
    seen: Set[str] = set()
    for anc in NEW_V8_ANCHORS:
        if anc["reg"] in LEAF_ID_TO_IDX and anc["name"].lower() not in seen:
            out.append(anc)
            seen.add(anc["name"].lower())
    for anc in BC7.build_all_anchors_v7():
        reg = anc["reg"]
        if reg not in LEAF_ID_TO_IDX:
            continue
        if anc["name"].lower() not in seen:
            out.append(dict(anc))
            seen.add(anc["name"].lower())
    return out


# ---------------------------------------------------------------------------
# 3. Load epishchik/RuRecipes-93k (Russian Cyrillic HF Corpus -> All 18 RU Regions!)
# ---------------------------------------------------------------------------

def load_rurecipes_93k(max_rows: int = 35_000) -> List[Dict]:
    """Loads up to 35k high-signal Cyrillic recipes from epishchik/RuRecipes-93k for multilingual training
    across all 18 Russian regional/city cuisines!"""
    if not HF_RU_PATH.exists():
        print(f"  [WARN] {HF_RU_PATH.name} not found")
        return []
    out: List[Dict] = []
    pf = pq.ParquetFile(HF_RU_PATH)
    # Prioritize recipes whose title matches any Cyrillic Russian regional keyword, plus balanced general RU
    reg_hits: List[Dict] = []
    gen_hits: List[Dict] = []
    for batch in pf.iter_batches(batch_size=8192, columns=["title", "ingredients", "recipe"]):
        titles = batch.column(0).to_pylist()
        ings_col = batch.column(1).to_pylist()
        rec_col = batch.column(2).to_pylist()
        for t, ing_l, steps in zip(titles, ings_col, rec_col):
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
            inst = " ".join(str(x) for x in (steps or [])[:4])[:600]
            rec = {
                "title": t_str,
                "raw_ings": [str(x) for x in ing_l[:20]],
                "raw_cuisine": "russian",
                "meta_tags": "",
                "url": "",
                "instructions": inst,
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
    print(f"  Loaded rurecipes_93k.parquet       : {len(out):6,d} Cyrillic RU recipes ({len(reg_hits):,} explicit regional hits!)")
    return out


# ---------------------------------------------------------------------------
# 4. Strict corbt Streamer for 316 Leaves (Rule 1 + Rule 2 + Rule 5!)
# ---------------------------------------------------------------------------

def parse_corbt_batch_v8(texts: List[str]) -> List[Tuple]:
    out: List[Tuple] = []
    for txt in texts:
        if not txt or "Ingredients:" not in txt:
            continue
        first_nl = txt.find("\n")
        if first_nl < 3:
            continue
        raw_title = txt[:first_nl].strip()
        title, is_clean = clean_and_validate_title_v8(raw_title, allow_leading_strip=False)
        if not title or not is_clean:
            continue
        if len(title.split()) < 2 or len(title.split()) > 6:
            continue

        ing_pos = txt.find("Ingredients:")
        dir_pos = txt.find("Directions:", ing_pos)
        if dir_pos < 0:
            dir_pos = txt.find("Instructions:", ing_pos)
        ing_block = txt[ing_pos + 12 : dir_pos if dir_pos > 0 else len(txt)]
        instr = txt[dir_pos + 11 : dir_pos + 700] if dir_pos > 0 else ""

        raw_ings = [ln.lstrip("-•* \t").strip() for ln in ing_block.splitlines() if ln.strip()]
        if len(raw_ings) < 4 or len(raw_ings) > 20:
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
        if has_spam_ing or len(ings) < 4 or MV.is_non_dish(title, ings):
            continue

        res = classify_and_score_v8(title, "", "", "", ings, is_corbt=True)
        if res is None:
            continue
        leaf_idx, auth_score = res
        if auth_score < 4.0:
            continue

        techs = T.extract_techniques(title, instr, ings)
        textures = T.extract_textures(title, instr, ings)
        fmt_idx, base_idx = T.classify_format_and_base(title, ings, techs)
        course_idx, craft_idx = MV.classify_course_and_craft(title, ings, techs, fmt_idx, base_idx)
        flavor = T.compute_sensory_profile(ings, techs)
        cook_mins = BC.parse_cook_minutes("", instr)
        veg = T.is_vegetarian_dish(title, ings)

        pop = 1.2 + (0.5 if 6 <= len(ings) <= 11 else 0.0) + (0.4 if 2 <= len(title.split()) <= 4 else 0.0)
        out.append((
            title, BC.norm_title_key(title), leaf_idx, ings, techs, textures,
            fmt_idx, base_idx, course_idx, craft_idx, flavor, cook_mins, veg,
            True, pop, auth_score,
        ))
    return out


def stream_corbt_v8(n_workers: int = 8) -> List[Tuple]:
    shards = sorted(CORBT_DIR.glob("train_*.parquet"))
    if not shards:
        return []
    print(f"  Streaming {len(shards)} corbt/all-recipes shards (STRICT Rule-1/2/5 gate -> 316 leaves) across {n_workers} workers ...", flush=True)

    def batch_iter():
        for spath in shards:
            pf = pq.ParquetFile(spath)
            for batch in pf.iter_batches(batch_size=8192, columns=["input"]):
                yield batch.column(0).to_pylist()

    all_rows: List[Tuple] = []
    leaf_seen = [0] * N_LEAVES
    PER_LEAF_CAP = 5_500
    raw_batches = 0
    t0 = time.time()

    with mp.Pool(processes=n_workers) as pool:
        for res in pool.imap_unordered(parse_corbt_batch_v8, batch_iter(), chunksize=2):
            raw_batches += 1
            for row in res:
                li = row[2]
                if leaf_seen[li] < PER_LEAF_CAP:
                    all_rows.append(row)
                    leaf_seen[li] += 1
            if raw_batches % 75 == 0:
                print(f"    processed ~{raw_batches * 8192:,} corbt rows -> kept {len(all_rows):,} strict native ({time.time()-t0:.1f}s)", flush=True)
    print(f"  Finished strict corbt stream: {len(all_rows):,} explicit-region native recipes ({time.time()-t0:.1f}s)", flush=True)
    return all_rows


def load_scraped_jsonl_v8(path: Path, popularity: float = 4.3, default_tier: str = "") -> List[Dict]:
    out: List[Dict] = []
    dropped = 0
    if not path.exists():
        print(f"  [WARN] {path.name} not found")
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        src = str(rec.get("source") or path.stem)
        if src in DROPPED_NOISY_V8:
            dropped += 1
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
            "meta_tags": str(rec.get("metaTags") or ""),
            "url": str(rec.get("url") or ""),
            "instructions": str(rec.get("instructions") or ""),
            "total_time": f"{cook_m} minutes" if cook_m else "",
            "description": "",
            "source": src,
            "trust_tier": str(rec.get("trustTier") or default_tier),
            "popularity": popularity,
            "target_countries": rec.get("targetCountries") or [],
            "target_regions": rec.get("targetRegions") or [],
        })
    print(f"  Loaded {path.name:28s}: {len(out):6,d} recipes (dropped {dropped} noisy)")
    return out


# ---------------------------------------------------------------------------
# 5. Main Build Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.time()
    print(f"=== Step 1: Loading V8 US/RU Harvest + RuRecipes-93k + V7/V6/V5/V4 + HF -> {N_LEAVES} Leaves ({len(COUNTRIES)} Countries) ===")
    scraped_v8 = load_scraped_jsonl_v8(RAW_DIR / "scraped_v8_us_ru.jsonl", popularity=4.6, default_tier="regional_strict")
    ru_93k = load_rurecipes_93k(max_rows=32_000)
    scraped_v7 = load_scraped_jsonl_v8(RAW_DIR / "scraped_v7.jsonl", popularity=4.4, default_tier="regional_strict")
    scraped_v6 = load_scraped_jsonl_v8(RAW_DIR / "scraped_v6.jsonl", popularity=3.9, default_tier="regional_strict")
    scraped_v5 = load_scraped_jsonl_v8(RAW_DIR / "scraped_v5.jsonl", popularity=3.8, default_tier="regional_strict")
    hf_v5 = BC5.load_v5_hf_datasets()
    for r in hf_v5:
        r.setdefault("target_countries", [])
        r.setdefault("target_regions", [])
        r.setdefault("meta_tags", "")
        r.setdefault("url", "")
        r.setdefault("trust_tier", "encyclopedic_country_tagged" if "wikibooks" in str(r.get("source", "")) else "regional_strict")
    scraped_v4 = load_scraped_jsonl_v8(RAW_DIR / "scraped_v4.jsonl", popularity=3.6, default_tier="regional_strict")
    multi_raw = BC3.load_multilingual_and_web_records()
    for r in multi_raw:
        r["target_countries"] = []
        r["target_regions"] = []
        r["meta_tags"] = ""
        r["url"] = ""
        r["trust_tier"] = "encyclopedic_country_tagged"
    existing_raw = BC.load_all_raw_recipes()
    for r in existing_raw:
        r["target_countries"] = []
        r["target_regions"] = []
        r["meta_tags"] = ""
        r["url"] = ""
        r["trust_tier"] = "lifestyle_guarded"

    all_curated_raw = scraped_v8 + ru_93k + scraped_v7 + scraped_v6 + scraped_v5 + hf_v5 + scraped_v4 + multi_raw + existing_raw
    print(f"  Total non-corbt raw recipes to authenticity-filter into {N_LEAVES} leaves: {len(all_curated_raw):,}", flush=True)

    curated_parsed: List[Tuple] = []
    rejected_title = 0
    rejected_classify = 0

    for rec in all_curated_raw:
        raw_t = rec["title"]
        tier = rec.get("trust_tier", "")
        src = rec.get("source", "")
        allow_strip = (tier in ("encyclopedic_country_tagged", "regional_strict")) or (src in BC7.ENCYCLOPEDIC_SOURCES)
        title, is_clean_title = clean_and_validate_title_v8(raw_t, allow_leading_strip=allow_strip)
        if not title:
            rejected_title += 1
            continue
        is_non_latin = any(ord(c) > 0x024F for c in title)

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

        res = classify_and_score_v8(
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
        )
        if res is None:
            rejected_classify += 1
            continue
        leaf_idx, auth_score = res

        techs = T.extract_techniques(title, rec.get("instructions", ""), ings)
        textures = T.extract_textures(title, rec.get("instructions", ""), ings)
        fmt_idx, base_idx = T.classify_format_and_base(title, ings, techs)
        course_idx, craft_idx = MV.classify_course_and_craft(title, ings, techs, fmt_idx, base_idx)
        flavor = T.compute_sensory_profile(ings, techs)
        cook_mins = BC.parse_cook_minutes(rec.get("total_time", ""), rec.get("instructions", ""))
        veg = T.is_vegetarian_dish(title, ings)

        is_cat_clean = (
            is_clean_title
            and not is_non_latin
            and not has_spam_ing
            and auth_score >= 4.0
            and len(ings) >= 4
        )
        pop = float(rec.get("popularity", 2.0)) + (0.7 if 5 <= len(ings) <= 12 else 0.0)
        curated_parsed.append((
            title, BC.norm_title_key(title), leaf_idx, ings, techs, textures,
            fmt_idx, base_idx, course_idx, craft_idx, flavor, cook_mins, veg,
            is_cat_clean, pop, auth_score, rec.get("description", ""),
        ))

    print(
        f"  Classified clean non-corbt recipes: {len(curated_parsed):,} "
        f"(rejected_title={rejected_title:,}, rejected_auth/foreign={rejected_classify:,})",
        flush=True,
    )

    print(f"\n=== Step 2: Streaming 2.14M corbt/all-recipes with STRICT Rule-1/2/5 Gate -> {N_LEAVES} Leaves ===")
    corbt_parsed = stream_corbt_v8(n_workers=8)

    ing_counter: collections.Counter = collections.Counter()
    for r in curated_parsed:
        for ci in r[3]:
            ing_counter[ci] += 1
    for r in corbt_parsed:
        for ci in r[3]:
            ing_counter[ci] += 1

    total_classified = len(curated_parsed) + len(corbt_parsed)
    print(f"\n  TOTAL STRICT-AUTHENTIC {N_LEAVES}-LEAF TRAINING CORPUS: {total_classified:,} real recipes!")

    # -----------------------------------------------------------------------
    # Step 3: Build 1,024 canonical multilingual ingredient vocab (D_struct=1088, D_in=1344)
    # -----------------------------------------------------------------------
    N_ING = 1024
    print(f"\n=== Step 3: Building {N_ING}-ingredient multilingual vocab (D_struct=1088, D_in=1344) ===")
    anchors = build_all_anchors_v8()
    must_keep: Set[str] = set()
    for lf in LEAVES:
        for s in lf["signatureIngredients"]:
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
    for ing, cnt in ing_counter.most_common(4500):
        if len(selected_ings) >= N_ING:
            break
        if ing in seen_vocab:
            continue
        if len(ing) < 2 or len(ing) > 24 or re.search(r"[^a-z\s'-]", ing):
            continue
        if ing in {"salt pepper", "salt and pepper", "pepper", "salt", "water", "oil"}:
            continue
        if cnt < 5:
            break
        seen_vocab.add(ing)
        selected_ings.append(ing)

    assert len(selected_ings) == N_ING, f"Expected {N_ING} ingredients, got {len(selected_ings)}"
    ing_to_idx = {ing: i for i, ing in enumerate(selected_ings)}
    D_STRUCT = N_ING + 24 + 16 + 20 + 4  # 1088 exact!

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
    # Step 4: Curate Authenticity-First V8 Global Catalog (316 Leaves!)
    # -----------------------------------------------------------------------
    print(f"\n=== Step 4: Curating Authenticity-First V8 Catalog across ALL {N_LEAVES} leaves ({len(COUNTRIES)} countries) ===")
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
        "Quebecois Poutine", "Hawaiian Ahi Poke Bowl", "Australian Beef Meat Pie",
        "New Zealand Pavlova", "Buryat Buuzy Dumplings", "Fijian Kokoda",
        "Philly Cheesesteak", "Maryland Lump Crab Cakes", "Charleston Shrimp and Grits",
        "Detroit-Style Square Pizza", "Kansas City Burnt Ends", "San Francisco Cioppino",
        "Karelian Kalitki Rye Pies", "Torzhok Pozharsky Chicken Cutlets", "Kaliningrad Konigsberger Klopse",
    }

    def add_to_catalog(entry: Dict, is_featured: bool = False) -> bool:
        t_low = entry["name"].lower()
        nk = BC.norm_title_key(entry["name"])
        li = entry["reg_idx"]
        if t_low in used_titles_lower or (li, nk) in used_keys:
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
        used_keys.add((li, nk))
        if is_featured:
            featured_ids.append(dish_id)
        return True

    for anc in anchors:
        li = LEAF_ID_TO_IDX[anc["reg"]]
        tech_idxs = [T.TECH_TO_IDX[tk] for tk in anc["techs"] if tk in T.TECH_TO_IDX]
        fmt_idx, base_idx = T.classify_format_and_base(anc["name"], anc["ings"], tech_idxs)
        course_idx, craft_idx = MV.classify_course_and_craft(anc["name"], anc["ings"], tech_idxs, fmt_idx, base_idx)
        textures = T.extract_textures(anc["name"], anc["blurb"], anc["ings"])
        flavor = T.compute_sensory_profile(anc["ings"], tech_idxs)
        add_to_catalog({
            "name": anc["name"],
            "reg_idx": li,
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

    per_leaf_cands: List[List[Tuple]] = [[] for _ in range(N_LEAVES)]
    for r in curated_parsed:
        if r[13]:
            per_leaf_cands[r[2]].append((r[15], r[14], r[0], r[1], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[16]))
    for r in corbt_parsed:
        if r[13]:
            per_leaf_cands[r[2]].append((r[15], r[14], r[0], r[1], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], ""))

    # Lean budget-calibrated per-leaf cap (~25k-27k dishes -> strictly <= 8.5 MB raw / <= 4.8 MB gzip!)
    for li in range(N_LEAVES):
        lf = LEAVES[li]
        prom = lf["prominence"]
        if lf["countryId"] in ("us", "ru"):
            target = 115
        else:
            target = 165 if prom >= 5 else (135 if prom == 4 else (105 if prom == 3 else 75))
        pool = per_leaf_cands[li]
        pool.sort(key=lambda x: (round(x[0], 2), x[1]), reverse=True)
        craft_kept: Dict[int, List[Set[str]]] = collections.defaultdict(list)
        craft_counts: collections.Counter = collections.Counter()
        added_l = sum(1 for c in catalog if c["reg_idx"] == li)

        for craft_cap in (38, 95):
            for item in pool:
                if added_l >= target:
                    break
                auth_s, pop, title, nk, ings, techs, textures, fmt_idx, base_idx, course_idx, craft_idx, flavor, cook_mins, veg, desc = item
                if craft_counts[craft_idx] >= craft_cap:
                    continue
                if (li, nk) in used_keys or title.lower() in used_titles_lower:
                    continue
                v_ings = [i for i in ings if i in ing_to_idx][:12]
                if len(v_ings) < 4:
                    continue
                ing_set = set(v_ings)
                is_dup = False
                for prev in craft_kept[craft_idx][-75:]:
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
                    "reg_idx": li,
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
                    added_l += 1

    # Step 4c: Zero-Empty-Leaf Authentic Iconic Guarantee (min >= 6 authentic dishes per leaf)
    cat_lc = collections.Counter(d["reg_idx"] for d in catalog)
    seeded_count = 0
    for li, lf in enumerate(LEAVES):
        if cat_lc[li] >= 6:
            continue
        sig_ings = [MV.canonicalize_ingredient_v6(s) for s in lf["signatureIngredients"]]
        sig_ings = [s for s in dict.fromkeys(sig_ings) if s and s in ing_to_idx]
        if len(sig_ings) < 5:
            for extra in ("onion", "garlic", "tomato", "rice", "lemon", "olive oil"):
                if extra in ing_to_idx and extra not in sig_ings:
                    sig_ings.append(extra)
        for d_idx, dish_name in enumerate(lf["iconicDishes"]):
            if cat_lc[li] >= 6:
                break
            d_clean = BC3.clean_display_title(dish_name)
            if not d_clean:
                continue
            if V8_BANNED_TITLE_RE.search(d_clean) or AUDIT.has_personal_possessive(d_clean):
                d_clean = BC7.LEADING_FILLER_STRIP_RE.sub("", d_clean).strip()
                d_clean = re.sub(r"\b\w+'s\b", "", d_clean).strip()
            if not d_clean or len(d_clean) < 3:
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
                    if not (hint_ing == "pork" and BC7.violates_muslim_pork_guard(d_clean, [hint_ing], lf["id"], lf["countryId"])):
                        d_ings = [hint_ing] + d_ings[:7]

            techs = T.extract_techniques(d_clean, "", d_ings)
            if not techs:
                techs = [T.TECH_TO_IDX.get("simmer", 0)]
            textures = T.extract_textures(d_clean, "", d_ings)
            fmt_idx, base_idx = T.classify_format_and_base(d_clean, d_ings, techs)
            course_idx, craft_idx = MV.classify_course_and_craft(d_clean, d_ings, techs, fmt_idx, base_idx)
            flavor = T.compute_sensory_profile(d_ings, techs)
            hero = ", ".join(d_ings[:3])
            blurb = f"Traditional {lf['name']} {T.FORMAT_LABELS[fmt_idx].lower()} prepared with {hero}."
            if add_to_catalog({
                "name": d_clean,
                "reg_idx": li,
                "ings": d_ings,
                "techs": techs[:3],
                "textures": textures,
                "fmt_idx": fmt_idx,
                "base_idx": base_idx,
                "course_idx": course_idx,
                "craft_idx": craft_idx,
                "flavor": flavor,
                "cook_mins": 40,
                "veg": T.is_vegetarian_dish(d_clean, d_ings),
                "blurb": blurb,
                "popularity": 6.0,
            }):
                cat_lc[li] += 1
                seeded_count += 1

    print(f"  Final curated V8 catalog: {len(catalog):,} distinct 100%-authentic dishes across ALL {N_LEAVES} leaves ({len(COUNTRIES)} countries)! (iconic anchors={seeded_count})")
    smallest = sorted([(cat_lc[i], LEAVES[i]["id"]) for i in range(N_LEAVES)])[:12]
    print("  Smallest leaves:", ", ".join(f"{lid}={cnt}" for cnt, lid in smallest))
    assert smallest[0][0] >= 6, f"Leaf {smallest[0][1]} has too few dishes: {smallest[0][0]}"

    # Print US (23) & RU (18) counts!
    us_summary = [(LEAVES[i]["id"], cat_lc[i]) for i in range(N_LEAVES) if LEAVES[i]["countryId"] == "us"]
    ru_summary = [(LEAVES[i]["id"], cat_lc[i]) for i in range(N_LEAVES) if LEAVES[i]["countryId"] == "ru"]
    print(f"  US ({len(us_summary)} regions, {sum(x[1] for x in us_summary)} dishes):", ", ".join(f"{k}={v}" for k, v in us_summary))
    print(f"  RU ({len(ru_summary)} regions, {sum(x[1] for x in ru_summary)} dishes):", ", ".join(f"{k}={v}" for k, v in ru_summary))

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
            li, ings, techs, textures, fmt_idx, base_idx, course_idx, craft_idx, flavor = r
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
            y_mac[i] = LEAF_CONT_IDX[li]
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
        OUT_DIR / "train_data_v8.npz",
        tr_data=tr_data, tr_indices=tr_indices, tr_indptr=tr_indptr,
        tr_hash_q=tr_hash_q, hash_scale=HASH_SCALE,
        y_region=y_reg, y_macro=y_mac, y_flavor=y_flav,
        y_format=y_fmt, y_base=y_base, y_course=y_course, y_craft=y_craft,
        cat_data=cat_data, cat_indices=cat_indices, cat_indptr=cat_indptr,
        cat_hash_q=cat_hash_q, idf=idf, reg_specificity=reg_specificity,
    )

    all_syns = dict(T.INGREDIENT_SYNONYMS)
    all_syns.update(MV.MULTILINGUAL_INGREDIENT_MAP)
    browser_synonyms = {k: ing_to_idx[v] for k, v in all_syns.items() if v in ing_to_idx and k != v}

    cat_ing_freq = [0] * N_ING
    for d in catalog:
        for idx in d["ing_ids"]:
            cat_ing_freq[idx] += 1

    with open(OUT_DIR / "vocab_v8.json", "w", encoding="utf-8") as f:
        json.dump({
            "d_in": D_STRUCT + 256,
            "d_struct": D_STRUCT,
            "n_regions": N_LEAVES,
            "n_macros": len(CONT_IDS),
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
    with open(OUT_DIR / "catalog_v8.json", "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False)

    with open(OUT_DIR / "leaves_v8.json", "w", encoding="utf-8") as f:
        json.dump(LEAVES, f, ensure_ascii=False)

    print(f"\n[DONE] Built V8 {N_LEAVES}-leaf / {len(COUNTRIES)}-country corpus ({n_train:,} training recipes, {len(catalog):,} dishes) in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
