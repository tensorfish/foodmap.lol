"""
Geographic / Koppen culinary climate regimes for all 213 countries in
`ml/processed_v9_countries/leaves_v9.json`.

Used by:
- `ml/build_context_features.py` (context/seasonality mining + tropical rule)
- `ml/train_model.py` (4-dim climate one-hot input conditioning)
- `ml/export_bundle.py` (exporting `climate` onto `atlas.json` countries & kitchens)

Critical climate rule:
  Countries with `climate == 'tropical'` have NO 4-season Western winter/summer
  cycle. Their dishes NEVER activate `harvest_seasonal` (dim 8 = 0.0) and never
  receive Western Winter/Summer/Autumn/Spring badges in UI.
"""

from __future__ import annotations

from typing import Dict, List

CLIMATE_ORDER: List[str] = ["tropical", "arid", "temperate", "cold"]
CLIMATE_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLIMATE_ORDER)}

COUNTRY_CLIMATE: Dict[str, str] = {
    # ---- Tropical (equatorial, tropical monsoon, savanna, Caribbean, Pacific) ----
    # South & Southeast Asia
    "in": "tropical",
    "bd": "tropical",
    "lk": "tropical",
    "mv": "tropical",
    "my": "tropical",
    "sg": "tropical",
    "bn": "tropical",
    "id": "tropical",
    "th": "tropical",
    "vn": "tropical",
    "ph": "tropical",
    "kh": "tropical",
    "la": "tropical",
    "mm": "tropical",
    "tl": "tropical",
    # Sub-Saharan & Island Africa (tropical rainforest, monsoon, savanna, highland)
    "ng": "tropical",
    "gh": "tropical",
    "sn": "tropical",
    "ci": "tropical",
    "cm": "tropical",
    "cd": "tropical",
    "cg": "tropical",
    "ga": "tropical",
    "gq": "tropical",
    "cf": "tropical",
    "bj": "tropical",
    "tg": "tropical",
    "gn": "tropical",
    "gw": "tropical",
    "sl": "tropical",
    "lr": "tropical",
    "gm": "tropical",
    "st": "tropical",
    "et": "tropical",
    "ke": "tropical",
    "tz": "tropical",
    "ug": "tropical",
    "rw": "tropical",
    "bi": "tropical",
    "mz": "tropical",
    "ao": "tropical",
    "zm": "tropical",
    "mw": "tropical",
    "zw": "tropical",
    "mg": "tropical",
    "mu": "tropical",
    "sc": "tropical",
    "km": "tropical",
    "re": "tropical",
    # Mexico, Central America & Caribbean
    "mx": "tropical",
    "gt": "tropical",
    "bz": "tropical",
    "sv": "tropical",
    "hn": "tropical",
    "ni": "tropical",
    "cr": "tropical",
    "pa": "tropical",
    "cu": "tropical",
    "jm": "tropical",
    "ht": "tropical",
    "do": "tropical",
    "pr": "tropical",
    "tt": "tropical",
    "bb": "tropical",
    "bs": "tropical",
    "lc": "tropical",
    "ag": "tropical",
    "gd": "tropical",
    "dm": "tropical",
    "mq": "tropical",
    "gp": "tropical",
    "cw": "tropical",
    "aw": "tropical",
    "ky": "tropical",
    "vc": "tropical",
    "kn": "tropical",
    "vi": "tropical",
    "tc": "tropical",
    # Tropical South America
    "br": "tropical",
    "co": "tropical",
    "ve": "tropical",
    "ec": "tropical",
    "pe": "tropical",
    "bo": "tropical",
    "py": "tropical",
    "gy": "tropical",
    "sr": "tropical",
    "gf": "tropical",
    # Tropical Oceania & Pacific Islands
    "fj": "tropical",
    "ws": "tropical",
    "pg": "tropical",
    "pf": "tropical",
    "to": "tropical",
    "vu": "tropical",
    "nc": "tropical",
    "sb": "tropical",
    "gu": "tropical",
    "ck": "tropical",
    "pw": "tropical",
    "fm": "tropical",

    # ---- Arid (desert, semi-arid steppe, Sahara/Sahel, Arabia, dry Central Asia) ----
    # Middle East & Dry South/Central Asia
    "sa": "arid",
    "ae": "arid",
    "om": "arid",
    "ye": "arid",
    "qa": "arid",
    "bh": "arid",
    "kw": "arid",
    "iq": "arid",
    "jo": "arid",
    "sy": "arid",
    "il": "arid",
    "ps": "arid",
    "ir": "arid",
    "pk": "arid",
    "af": "arid",
    "uz": "arid",
    "tm": "arid",
    # North Africa, Sahel, Horn of Africa & Namib/Kalahari
    "eg": "arid",
    "ly": "arid",
    "dz": "arid",
    "tn": "arid",
    "ma": "arid",
    "sd": "arid",
    "ss": "arid",
    "so": "arid",
    "dj": "arid",
    "er": "arid",
    "td": "arid",
    "ne": "arid",
    "ml": "arid",
    "mr": "arid",
    "bf": "arid",
    "cv": "arid",
    "na": "arid",
    "bw": "arid",

    # ---- Cold (Nordic, subarctic, alpine, Baltic, Himalayan, northern steppe) ----
    "is": "cold",
    "no": "cold",
    "se": "cold",
    "fi": "cold",
    "fo": "cold",
    "gl": "cold",
    "ru": "cold",
    "by": "cold",
    "ee": "cold",
    "lv": "cold",
    "lt": "cold",
    "ca": "cold",
    "mn": "cold",
    "kz": "cold",
    "kg": "cold",
    "tj": "cold",
    "np": "cold",
    "bt": "cold",
    "ch": "cold",
    "at": "cold",
    "li": "cold",
    "ad": "cold",

    # ---- Temperate (4-season continental, oceanic, Mediterranean, East Asia, Southern Cone) ----
    # East Asia
    "cn": "temperate",
    "tw": "temperate",
    "hk": "temperate",
    "mo": "temperate",
    "jp": "temperate",
    "kr": "temperate",
    "kp": "temperate",
    # Europe & Caucasus & Eastern Mediterranean
    "it": "temperate",
    "fr": "temperate",
    "es": "temperate",
    "pt": "temperate",
    "gb": "temperate",
    "ie": "temperate",
    "de": "temperate",
    "nl": "temperate",
    "be": "temperate",
    "dk": "temperate",
    "lu": "temperate",
    "gr": "temperate",
    "cy": "temperate",
    "mt": "temperate",
    "tr": "temperate",
    "lb": "temperate",
    "ua": "temperate",
    "pl": "temperate",
    "cz": "temperate",
    "sk": "temperate",
    "hu": "temperate",
    "ro": "temperate",
    "bg": "temperate",
    "rs": "temperate",
    "hr": "temperate",
    "ba": "temperate",
    "al": "temperate",
    "si": "temperate",
    "me": "temperate",
    "mk": "temperate",
    "md": "temperate",
    "xk": "temperate",
    "ge": "temperate",
    "am": "temperate",
    "az": "temperate",
    "mc": "temperate",
    "sm": "temperate",
    "gi": "temperate",
    "je": "temperate",
    # Americas, Southern Africa & Temperate Oceania
    "us": "temperate",
    "bm": "temperate",
    "ar": "temperate",
    "cl": "temperate",
    "uy": "temperate",
    "za": "temperate",
    "ls": "temperate",
    "sz": "temperate",
    "au": "temperate",
    "nz": "temperate",
}

# Validate all values belong to CLIMATE_ORDER
assert all(v in CLIMATE_TO_IDX for v in COUNTRY_CLIMATE.values()), "Invalid climate label in COUNTRY_CLIMATE"


def get_country_climate(country_id: str) -> str:
    """Return Koppen culinary climate regime for a country ID."""
    if country_id not in COUNTRY_CLIMATE:
        raise KeyError(f"Unknown country_id for climate lookup: {country_id!r}")
    return COUNTRY_CLIMATE[country_id]


def get_country_climate_idx(country_id: str) -> int:
    """Return integer index 0..3 matching CLIMATE_ORDER."""
    return CLIMATE_TO_IDX[get_country_climate(country_id)]


def verify_leaves_coverage(leaves_path: str) -> None:
    """Assert that every country in leaves_v9.json is covered in COUNTRY_CLIMATE."""
    import json
    from pathlib import Path

    leaves = json.loads(Path(leaves_path).read_text(encoding="utf-8"))
    leaf_ids = {lf["id"] for lf in leaves}
    missing = sorted(leaf_ids - set(COUNTRY_CLIMATE.keys()))
    extra = sorted(set(COUNTRY_CLIMATE.keys()) - leaf_ids)
    assert not missing, f"Missing country IDs in COUNTRY_CLIMATE: {missing}"
    assert not extra, f"Extra country IDs in COUNTRY_CLIMATE: {extra}"
    assert len(leaf_ids) == 213, f"Expected 213 countries, found {len(leaf_ids)}"


if __name__ == "__main__":
    from collections import Counter
    from pathlib import Path

    leaves_file = Path(__file__).resolve().parent / "processed_v9_countries" / "leaves_v9.json"
    verify_leaves_coverage(str(leaves_file))
    counts = Counter(COUNTRY_CLIMATE.values())
    print(f"Verified 213/213 countries in COUNTRY_CLIMATE: {dict(counts)}")
