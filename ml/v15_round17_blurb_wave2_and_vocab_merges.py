#!/usr/bin/env python3
"""
FlavorNet-V15 Round 17 Pipeline — High-Precision Filtered Blurb Wave 2 + 6 Vocab Synonym Merges:
  1. Pass 1 (High-Precision Blurb Wave 2 from `ml/external_sources/wiki_blurbs_wave2.json`):
     Strictly enforces all 5 `@critic` `#103` / `@coordinator` `#104` precision rules to accept ONLY
     specific-dish grounded culinary blurbs while rejecting reused generic/ingredient Wikipedia slugs,
     sentence-2/3 fragments, awkward tack-on suffixes, low slug/title overlap, wrong-country mentions,
     and any hygiene/duplication violation:
       - Rule 1: `enwiki` `source_url` slug reused <= 3 times across wave2 AND not a bare ingredient
         or generic food class (includes all 1,024 catalog ingredient names + generic class blocklist).
       - Rule 2: Reject contextless sentence-2/3, pronoun, passive-participle, quote, or meta starts.
       - Rule 3: Reject awkward tack-on dedup suffixes (`; ... featuring`, `featuring <ing>.`,
         `made with <ing>.`, `, with <ing>.`) and truncated/repeated-word/botanical-taxonomy bodies.
       - Rule 4: Require strong lexical/stem overlap between the head of the dish title (before
         `with`/`in`/`over`/`served with`) and the Wikipedia `source_url` slug.
       - Rule 5: Pass ALL expanded `#99`/`#102` strict blurb checks (`32 <= len <= 108`, balanced
         parens, 0 non-Latin, 0 em/en-dashes, 0 dupes across entire catalog, 0 sweet/savory/veg
         conflicts, 0 wrong-country/region mismatches; NEVER overwrite already-clean non-robotic blurbs).
  2. Pass 2 (6 Remaining Active Vocab Synonym Collisions from `#103`):
     Remaps 6 synonym-duplicate vocab slots while keeping `len(atlas["ingredients"]) == 1024`:
       - [584] 'besan flour'      -> [270] 'chickpea flour'
       - [344] 'bread crumbs'     -> [67]  'breadcrumbs'
       - [790] 'coriander powder' -> [138] 'coriander spice'
       - [793] 'cumin powder'     -> [22]  'cumin'
       - [454] 'beetroot'         -> [181] 'beet'
       - [814] 'pepper powder'    -> [9]   'black pepper'
     Adds all 6 aliases to `atlas["synonyms"]`, dedupes per-dish ingredient arrays (asserting all
     dishes >= 3 ingredients), recomputes exact `atlas["ingCounts"]`, and verifies `deadVocabSlots <= 95`.

Usage:
  python3 ml/v15_round17_blurb_wave2_and_vocab_merges.py          # Dry run
  python3 ml/v15_round17_blurb_wave2_and_vocab_merges.py --apply  # Apply changes
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.parse
from collections import Counter
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
MODEL_DIR = ROOT / "app" / "public" / "model"
EXT_DIR = BASE_DIR / "external_sources"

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
)

# Pass 2: exact vocab synonym remaps (old_slot -> canonical_slot)
VOCAB_REMAP: dict[int, int] = {
    584: 270,  # 'besan flour'      -> 'chickpea flour'
    344: 67,   # 'bread crumbs'     -> 'breadcrumbs'
    790: 138,  # 'coriander powder' -> 'coriander spice'
    793: 22,   # 'cumin powder'     -> 'cumin'
    454: 181,  # 'beetroot'         -> 'beet'
    814: 9,    # 'pepper powder'    -> 'black pepper'
}

EXPECTED_SLOTS: dict[int, str] = {
    584: "besan flour",
    270: "chickpea flour",
    344: "bread crumbs",
    67: "breadcrumbs",
    790: "coriander powder",
    138: "coriander spice",
    793: "cumin powder",
    22: "cumin",
    454: "beetroot",
    181: "beet",
    814: "pepper powder",
    9: "black pepper",
}

SYNONYM_ADDITIONS: dict[str, int] = {
    "besan flour": 270,
    "bread crumbs": 67,
    "coriander powder": 138,
    "cumin powder": 22,
    "beetroot": 181,
    "pepper powder": 9,
}

# Rule 1: bare single-ingredient & generic food-class Wikipedia slugs
BARE_GENERIC_SLUGS: set[str] = {
    "chorizo", "paneer", "miso", "spaghetti", "linguine", "pork belly", "sauerkraut",
    "sambal", "tzatziki", "romesco", "smoked salmon", "chowder", "lentil soup",
    "buffalo wing", "mashed potatoes", "mashed potato", "guacamole", "salsa", "hummus",
    "pesto", "tofu", "cheese", "bread", "soup", "salad", "cake", "pie", "curry",
    "pasta", "noodle", "noodles", "rice", "stew", "sauce", "gravy", "sausage", "bacon",
    "ham", "salmon", "tuna", "cod", "shrimp", "prawn", "crab", "lobster", "clam",
    "mussel", "oyster", "squid", "octopus", "chicken", "beef", "pork", "lamb", "duck",
    "egg", "eggs", "potato", "potatoes", "tomato", "tomatoes", "onion", "garlic",
    "chili", "pepper", "bean", "beans", "lentil", "lentils", "chickpea", "peas",
    "corn", "maize", "cabbage", "spinach", "eggplant", "mushroom", "avocado",
    "chocolate", "coffee", "tea", "honey", "caramel", "vanilla", "cinnamon", "coconut",
    "mango", "banana", "apple", "pear", "cherry", "peach", "plum", "strawberry",
    "lemon", "lime", "orange", "peanut", "almond", "walnut", "hazelnut", "pistachio",
    "sesame", "yogurt", "butter", "cream", "milk", "flour", "sugar", "dough", "pastry",
    "flatbread", "dumpling", "pancake", "waffle", "crepe", "omelette", "omelet",
    "fritter", "sandwich", "burger", "pizza", "taco", "burrito", "wrap", "skewer",
    "kebab", "roast", "steak", "cutlet", "meatball", "patty", "cookie", "biscuit",
    "pudding", "custard", "ice cream", "sorbet", "tart", "muffin", "brownie",
    "polenta", "couscous", "quinoa", "barley", "oats", "millet", "cassava", "taro",
    "plantain", "kimchi", "pickles", "relish", "chutney", "jam", "marmalade",
    "caviar", "foie gras", "prosciutto", "pancetta", "salami", "pepperoni", "mortadella",
    "ricotta", "mozzarella", "parmesan", "feta", "brie", "cheddar", "halloumi",
    "andouille", "kielbasa", "bratwurst", "black pudding", "blood sausage",
    "risotto", "paella", "pilaf", "biryani", "gnocchi", "ravioli", "lasagna", "macaroni",
    "fettuccine", "penne", "tagliatelle", "udon", "ramen", "soba", "pho",
    "cucumber salad", "pasta salad", "bean salad", "potato salad", "fruit salad",
    "fish stew", "beef stew", "chicken soup", "vegetable soup", "tomato soup",
    "clotted cream", "chipotle", "farina", "kuchen", "pork steak", "corn tortilla",
    "butter pecan", "garlic bread", "coconut cake", "mushroom soup", "butter cake",
    "hash", "bacon and eggs", "baked beans", "french fries", "scone", "scones",
    "broth", "stock", "syrup", "frosting", "icing", "gratin", "clam sauce",
    "roast turkey", "sugar cake", "christmas cookie", "burrata", "cured fish",
    "biltong", "shredded beef", "spare ribs",
}

# Rule 2: reject contextless sentence-2/3, pronoun, passive-participle, quote, or meta starts
BAD_START_RE = re.compile(
    r"^(?:[\"'`(\[]|Its |There are |There is |Generally |Usually |Typically |Often |The filling |"
    r"They are |It is |It can |It was |It has |It may |As a |Also |Some |Many |Most |"
    r"Sometimes |Long, thin|This meal consists|The dish contains|The dish consisting|"
    r"In addition|However|Although|Because|Since|While|When|Where|After|Before|"
    r"Another |Other |These |Those |Such |Depending |Unlike |Like |Instead |Today|"
    r"Historically|Traditionally, it|At |By |For |From |In |On |To |With |Without |"
    r"Originally |Commonly |Popularly |Once |Every |Each |Both |Either |Neither |"
    r"Not |No |Yes |All |More |Less |Very |During |Through |Within |Between |Among |"
    r"Prepared |Filled |Flavou?red |Made |Served |Cooked |Baked |Fried |Steamed |"
    r"Boiled |Grilled |Roasted |Seasoned |Topped |Garnished |Stuffed |Cut |Sliced |"
    r"Chopped |Mixed |Combined |Consist|Element of |Steak cut |Ribs cut |Milled |Smoke-dried |"
    r"Thick cream |This is |This |A type of |Type of |Kind of |Variety of |Form of |"
    r"Name of |Word for |Term for |Part of |Particular |Topping for |Preparation of |"
    r"Variations |Way of preparing |Later on, |Eaten |The sandwich |"
    r"The (?:meat|bread|term|dough|sauce|broth|soup|stew|cake|pastry|pie|pasta|rice|"
    r"fish|chicken|pork|beef|lamb|vegetables?|ingredients?|mixture|batter|crust|base|"
    r"name|word|origin|origins|history|recipe|first|most|main|best|traditional|classic|"
    r"original|finished|resulting|cooked|dish|meal|food|flavor|flavour|texture|color|colour|dessert)\b)"
)

# Rule 3: reject botanical/taxonomic/etymology/truncated/repeated-word bodies & tack-on dedup suffixes
BAD_BODY_RE = re.compile(
    r"\b(?:the\s+\w+\s+word\s+for|used\s+in\s+other\s+languages|several\s+different\s+types|"
    r"used\s+for\s+seasoning|used\s+as\s+a\s+seasoning|used\s+in\s+cooking|"
    r"element\s+of\s+soul\s+food|cut\s+from\s+the\s+shoulder|cut\s+of\s+(?:beef|pork|meat|lamb)|"
    r"is\s+a\s+term\s+for|refers\s+to|recipe\b|wikipedia|wikibooks|"
    r"belonging\s+to\s+the\s+species|\bspecies\s+[A-Z]|\bgenus\s+[A-Z]|family\s+[A-Z][a-z]+ceae|"
    r"flowering\s+plant|herbaceous|perennial|cultivar|domesticated|cow's\s+milk\s+cheese|"
    r"depending\s+on\s+the\s+(?:countries|country|region|area|cook)|"
    r"known\s+in\s+\w+\s+as|also\s+known\s+as\s*$|either\s+of\s+two\s+types)\b|"
    r"\b([a-z]{2,})\s+\1\b|"
    r"\b(?:it|them|this|that|which|who|and|or|with|from|to|in|on|of|for|by|as|the|a|an|"
    r"other|creamy|sometimes|different|porous|commonly\s+deep|with\s+steamed|refried\s+black)\.$",
    re.I,
)

TACK_ON_RE = re.compile(
    r";\s*[^;]*\bfeaturing\b|"
    r"\bfeaturing\s+[a-z][a-z\s\-]{1,28}\.$|"
    r"\bmade with\b.+\bmade with\b|"
    r",\s*with\s+[a-z][a-z\s\-]{1,24}\.$"
)

WIKI_ARTIFACT_CS_RE = re.compile(
    r"\[[^\]]+\]|\(;|^[a-z,\(;]|[\u0600-\u06FF\u0900-\u097F\u10A0-\u10FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF\u0400-\u04FF]"
)

RECIPE_STEP_OR_MT_RE = re.compile(
    r"\b(preheat\s+(?:the\s+)?oven|bring\s+to\s+a\s+boil|in\s+a\s+large\s+(?:bowl|pot|skillet|pan)|"
    r"stir\s+in\s+the|bake\s+(?:for|at)\s+\d+|cook\s+for\s+\d+\s+min|add\s+the\s+remaining|"
    r"set\s+aside|whisk\s+together|saute\s+until|simmer\s+for\s+\d+|drain\s+and\s+rinse|"
    r"this\s+(?:is\s+a\s+)?(?:time\s+consuming\s+|traditional\s+)?recipe|"
    r"recipe\s+(?:is|makes|serves|was|for|that)|easy\s+to\s+make\s+at\s+home|"
    r"makes\s+a\s+great\s+meal|source:|http:|https:|www\.|click\s+here)\b",
    re.I,
)

MEAT_BLURB_RE = re.compile(
    r"\b(beef|pork|chicken|lamb|mutton|veal|duck|turkey|venison|bacon|ham|prosciutto|pancetta|"
    r"chorizo|sausage|salami|meatball|meatballs|brisket|oxtail|fish|salmon|tuna|cod|shrimp|"
    r"prawn|crab|lobster|clam|mussel|oyster|squid|octopus|anchovy|sardine|herring|mackerel|"
    r"meat|poultry|seafood)\b",
    re.I,
)

GENERIC_TITLE_STOP: set[str] = {
    "dish", "food", "recipe", "style", "cuisine", "traditional", "classic", "authentic",
    "homemade", "easy", "quick", "simple", "best", "spicy", "sweet", "sour", "hot", "cold",
    "fried", "baked", "roasted", "grilled", "steamed", "boiled", "braised", "stewed",
    "stuffed", "smoked", "dried", "fresh", "crispy", "creamy", "rich", "savory",
    "with", "and", "in", "of", "the", "a", "an", "de", "la", "le", "el", "al", "alla", "con",
    "soup", "stew", "salad", "curry", "sauce", "cake", "pie", "bread", "rice", "noodle",
    "noodles", "pasta", "chicken", "beef", "pork", "lamb", "fish", "shrimp", "vegetable",
    "vegetables", "potato", "potatoes", "egg", "eggs", "cheese", "meat", "bean", "beans",
}

REGION_ALLOWED: list[tuple[re.Pattern[str], set[str]]] = [
    (re.compile(r"\bUnited States\b|\bAmerican\b", re.I), {"us", "pr", "gu", "vi", "as", "mp"}),
    (re.compile(r"\bSouth Asian\b", re.I), {"in", "pk", "bd", "lk", "np", "bt", "mv", "af", "mu", "fj", "gy", "tt", "sr"}),
    (re.compile(r"\bSoutheast Asian\b", re.I), {"th", "vn", "id", "my", "sg", "ph", "kh", "la", "mm", "bn", "tl"}),
    (re.compile(r"\bWest African\b", re.I), {"ng", "gh", "sn", "ci", "ml", "bf", "ne", "gn", "sl", "lr", "tg", "bj", "gm", "gw", "cv", "mr"}),
    (re.compile(r"\bEast African\b", re.I), {"ke", "tz", "ug", "et", "er", "so", "dj", "rw", "bi", "ss", "mg", "km", "mu", "sc"}),
    (re.compile(r"\bCentral Asian\b", re.I), {"kz", "uz", "kg", "tj", "tm", "af", "mn", "ru"}),
    (re.compile(r"\bMiddle Eastern\b|\bLevantine\b", re.I), {"lb", "sy", "jo", "ps", "il", "iq", "ir", "tr", "eg", "sa", "ae", "qa", "kw", "bh", "om", "ye", "cy", "am", "az", "ge"}),
    (re.compile(r"\bCaribbean\b", re.I), {"jm", "tt", "bb", "bs", "cu", "do", "ht", "pr", "lc", "vc", "gd", "dm", "ag", "kn", "aw", "cw", "bq", "sx", "gp", "mq", "ky", "tc", "vg", "vi", "ai", "ms", "bm", "bz", "gy", "sr"}),
    (re.compile(r"\bNew Zealand\b", re.I), {"nz", "au", "ck", "nu", "ws", "to", "fj"}),
    (re.compile(r"\bAustralia\b|\bAustralian\b", re.I), {"au", "nz"}),
]


def get_wiki_slug(url: str) -> str:
    if not url or "/wiki/" not in url:
        return ""
    return urllib.parse.unquote(url.split("/wiki/", 1)[1]).replace("_", " ").strip()


def clean_tokens(s: str) -> list[str]:
    s = re.sub(r"\([^)]*\)", " ", fold_ascii(s))
    return re.findall(r"[a-z0-9]{3,}", s)


def slug_overlap_ok(dish_name: str, slug: str, bare_slugs: set[str]) -> tuple[bool, str]:
    sl_clean = re.sub(r"\([^)]*\)", " ", fold_ascii(slug)).strip()
    if sl_clean in bare_slugs:
        return False, "bare_generic_slug"
    if sl_clean.endswith(" cuisine"):
        return False, "cuisine_umbrella"
    # Match primarily against the head of the dish name (before accompaniment phrases like "with ...")
    head_name = re.split(r"\b(?:with|in|over|on|served with)\b", fold_ascii(dish_name), maxsplit=1)[0].strip()
    d_toks = clean_tokens(head_name if len(head_name) >= 4 else dish_name)
    s_toks = clean_tokens(sl_clean)
    if not s_toks:
        return False, "empty_slug"
    d_str = " " + " ".join(d_toks) + " "
    s_str = " ".join(s_toks)
    if len(s_str) >= 5 and f" {s_str} " in d_str:
        return True, "exact_substr"

    def stem(w: str) -> str:
        return re.sub(r"(?:es|s)$", "", w) if len(w) > 4 else w

    d_stems = {stem(t) for t in d_toks}
    s_spec = [t for t in s_toks if t not in GENERIC_TITLE_STOP]
    spec_hits = sum(
        1
        for t in s_spec
        if stem(t) in d_stems or any(t[:5] == dt[:5] for dt in d_toks if len(t) >= 5 and len(dt) >= 5)
    )
    all_hits = sum(1 for t in s_toks if stem(t) in d_stems)
    if s_spec and spec_hits == 0:
        return False, "no_specific_head_overlap"
    if len(s_spec) >= 2 and spec_hits / len(s_spec) < 0.5:
        return False, "low_specific_overlap"
    if not s_spec and all_hits / len(s_toks) < 0.75:
        return False, "generic_low_overlap"
    return True, "tok_overlap"


def main() -> None:
    parser = argparse.ArgumentParser(description="FlavorNet-V15 Round 17 Pipeline")
    parser.add_argument("--apply", action="store_true", help="Write updated atlas.json")
    args = parser.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dishes = atlas["dishes"]
    countries = atlas["countries"]
    ings = atlas["ingredients"]
    c_id_by_idx = [c["id"] for c in countries]

    # Validate vocab slot identities
    for sid, expected_name in EXPECTED_SLOTS.items():
        if ings[sid] != expected_name:
            raise RuntimeError(f"Unexpected vocab slot {sid}: got {ings[sid]!r}, expected {expected_name!r}")

    stats: Counter[str] = Counter()
    rej: Counter[str] = Counter()

    # Build full bare-slug blocklist (explicit generic slugs + all 1,024 catalog ingredients + simple plurals)
    bare_slugs = set(BARE_GENERIC_SLUGS)
    for ing in ings:
        fi = fold_ascii(ing)
        bare_slugs.add(fi)
        bare_slugs.add(fi + "s")

    # Build country contradiction regexes
    country_names_check: list[tuple[str, re.Pattern[str]]] = []
    for c in countries:
        nm = c["name"]
        if len(nm) >= 5 and nm not in ("Georgia", "Jordan", "Guinea", "Niger", "Turkey", "Chile", "China", "Oman"):
            country_names_check.append((c["id"], re.compile(r"\b" + re.escape(nm) + r"\b", re.I)))

    def country_ok(iso: str, blurb: str) -> tuple[bool, str]:
        for cid, rx in country_names_check:
            if cid != iso and rx.search(blurb):
                if (
                    {cid, iso} <= {"au", "nz"}
                    or {cid, iso} <= {"in", "pk", "bd", "lk", "np"}
                    or {cid, iso} <= {"ru", "ua", "by", "pl"}
                ):
                    continue
                return False, "wrong_country"
        for rx, allowed in REGION_ALLOWED:
            if rx.search(blurb) and iso not in allowed:
                return False, "wrong_region"
        return True, "ok"

    # -----------------------------------------------------------------------
    # PASS 1: High-Precision Blurb Wave 2 (`wiki_blurbs_wave2.json`)
    # -----------------------------------------------------------------------
    wb_path = EXT_DIR / "wiki_blurbs_wave2.json"
    wb_data = json.loads(wb_path.read_text(encoding="utf-8"))
    raw_blurbs: dict[str, dict[str, Any]] = wb_data.get("blurbs") or {}

    # Count enwiki slug reuse across wave2 (Rule 1)
    slug_counts: Counter[str] = Counter()
    for ent in raw_blurbs.values():
        if ent.get("source") == "enwiki":
            sl = fold_ascii(get_wiki_slug(str(ent.get("source_url") or "")))
            if sl:
                slug_counts[sl] += 1

    # Index catalog dishes by (iso, folded_name)
    by_key: dict[tuple[str, str], int] = {}
    for i, rec in enumerate(dishes):
        by_key[(c_id_by_idx[rec[1]], fold_ascii(rec[0]))] = i

    existing_blurbs: set[str] = {rec[6] for rec in dishes}
    robotic_before = sum(1 for rec in dishes if ROBOTIC_BLURB_RE.search(rec[6]))
    accepted_samples: list[tuple[str, str, str, str, str]] = []

    for _k, ent in raw_blurbs.items():
        iso = str(ent.get("iso2") or "").lower()
        nm = str(ent.get("name") or "").strip()
        idx = by_key.get((iso, fold_ascii(nm)))
        if idx is None:
            rej["no_dish_match"] += 1
            continue
        rec = dishes[idx]
        if not ROBOTIC_BLURB_RE.search(rec[6]):
            rej["already_non_robotic"] += 1
            continue

        src = str(ent.get("source") or "")
        blurb = str(ent.get("blurb") or "").strip()
        slug = get_wiki_slug(str(ent.get("source_url") or ""))

        # Rule 1 & Rule 4 (enwiki slug reuse <= 3, not bare generic/ingredient, strong head overlap)
        if src == "enwiki":
            slf = fold_ascii(slug)
            if slug_counts[slf] > 3:
                rej["R1_slug_freq_gt3"] += 1
                continue
            ok_sl, why_sl = slug_overlap_ok(rec[0], slug, bare_slugs)
            if not ok_sl:
                rej[f"R4_{why_sl}"] += 1
                continue

        # Rule 2 (no contextless sentence-2/3, pronoun, passive-participle, quote, or meta starts)
        if BAD_START_RE.search(blurb):
            rej["R2_bad_start"] += 1
            continue

        # Rule 3 (no tack-on dedup suffixes, botanical/etymology/truncated/repeated-word bodies)
        if TACK_ON_RE.search(blurb):
            rej["R3_tack_on_suffix"] += 1
            continue
        if BAD_BODY_RE.search(blurb):
            rej["R3_bad_body"] += 1
            continue

        # Rule 5 (strict hygiene, length, country, polarity, veg, uniqueness)
        if len(blurb) < 32 or len(blurb) > 108:
            rej["R5_len_bounds"] += 1
            continue
        if (
            blurb.count("(") != blurb.count(")")
            or NON_LATIN_RE.search(blurb)
            or WIKI_BAD_BLURB_RE.search(blurb)
            or WIKI_ARTIFACT_CS_RE.search(blurb)
            or EM_EN_DASH_RE.search(blurb)
            or CYRILLIC_RE.search(blurb)
            or RECIPE_STEP_OR_MT_RE.search(blurb)
            or ROBOTIC_BLURB_RE.search(blurb)
        ):
            rej["R5_hygiene"] += 1
            continue
        if any(rx.search(blurb) for _lbl, rx in BANNED_BLURB_RES):
            rej["R5_banned_blurb"] += 1
            continue
        if rec[9] == 3 and SWEET_SAVORY_BLURB_RE.search(blurb):
            rej["R5_sweet_savory"] += 1
            continue
        # Guard vegetarian dishes (rec[5] == 1 -> isVegetarian) against meat/seafood blurbs
        if rec[5] == 1 and MEAT_BLURB_RE.search(blurb):
            rej["R5_veg_meat_conflict"] += 1
            continue
        ok_c, why_c = country_ok(iso, blurb)
        if not ok_c:
            rej[f"R5_{why_c}"] += 1
            continue
        if blurb in existing_blurbs:
            rej["R5_duplicate"] += 1
            continue

        # Accept!
        existing_blurbs.discard(rec[6])
        rec[6] = blurb
        existing_blurbs.add(blurb)
        stats["P1_blurbs_upgraded"] += 1
        if ent.get("tier") == 1:
            stats["P1_tier1_upgraded"] += 1
        stats[f"P1_src_{src}"] += 1
        accepted_samples.append((iso, rec[0], src, slug, blurb))

    # Pass 1b: Handcrafted complete sentences replacing the 13 truncated/vague Wikipedia tails caught on audit
    curated_truncation_fixes: dict[tuple[str, str], str] = {
        ("in", "mysore masala dosa"): (
            "South Indian crisp fermented crepe smeared with spicy red garlic chutney and filled with spiced potatoes."
        ),
        ("tw", "taiwanese fried chicken and sweet potato chips"): (
            "Taiwanese street-style crispy five-spice fried chicken bites served alongside golden sweet potato chips."
        ),
        ("my", "kuih seri muka"): (
            "Malaysian two-layered dessert of steamed coconut glutinous rice topped with fragrant pandan custard."
        ),
        ("it", "vitello tonnato on pasta"): (
            "Piedmontese pasta tossed with tender chilled veal slices and a silky caper-studded tuna cream sauce."
        ),
        ("fr", "daube savoyard"): (
            "Savoyard slow-braised beef stew simmered gently in red wine with herbs, garlic, and root vegetables."
        ),
        ("fr", "strawberry parfait with fresh normandy cream"): (
            "Chilled French dessert alternating sweet ripe strawberries with rich whipped Normandy cream."
        ),
        ("gr", "chicken souvlaki pita"): (
            "Greek warm pita bread wrapped around lemon-oregano grilled chicken skewers, crisp vegetables, and tzatziki."
        ),
        ("ro", "cozonac walnut roll"): (
            "Romanian festive sweet braided brioche swirled with aromatic ground walnuts, cocoa, and citrus zest."
        ),
        ("tn", "potato-cilantro tunisian brik with harissa"): (
            "Tunisian crisp fried malsouka pastry stuffed with spiced mashed potato, fresh cilantro, and harissa."
        ),
        ("us", "utica tomato pie"): (
            "Upstate New York bakery-style thick, airy focaccia slab baked under sweet tomato sauce and grated pecorino."
        ),
        ("us", "columbia restaurant cuban sandwich"): (
            "Tampa-style pressed Cuban bread filled with roast pork, ham, salami, Swiss cheese, pickles, and mustard."
        ),
        ("ca", "montreal reuben sandwich"): (
            "Montreal toasted rye sandwich stacked with spiced smoked meat, tangy sauerkraut, melted Swiss, and dressing."
        ),
        ("mx", "panuchos"): (
            "Yucatecan crispy fried corn tortillas stuffed with refried black beans and topped with shredded chicken."
        ),
    }
    for key, clean_b in curated_truncation_fixes.items():
        idx = by_key.get(key)
        if idx is None:
            continue
        if dishes[idx][6] != clean_b:
            existing_blurbs.discard(dishes[idx][6])
            dishes[idx][6] = clean_b
            existing_blurbs.add(clean_b)
            stats["P1b_truncated_fixed"] += 1

    robotic_after = sum(1 for rec in dishes if ROBOTIC_BLURB_RE.search(rec[6]))

    # -----------------------------------------------------------------------
    # PASS 2: Merge 6 Remaining Active Vocab Synonym Collisions
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        old_ings = rec[7]
        if not any(x in VOCAB_REMAP for x in old_ings):
            continue
        new_ings: list[int] = []
        seen: set[int] = set()
        for x in old_ings:
            if x in VOCAB_REMAP:
                target = VOCAB_REMAP[x]
                stats[f"P2_remap_{x}_to_{target}"] += 1
                x = target
            if x not in seen:
                seen.add(x)
                new_ings.append(x)
        if new_ings != old_ings:
            if len(new_ings) < 3:
                raise RuntimeError(f"Dish {i} ({rec[0]}) dropped below 3 ingredients after vocab merge")
            rec[7] = new_ings
            stats["P2_dishes_updated"] += 1

    # Sync synonyms (remap any pointing to old slots + add 6 canonical aliases)
    syns: dict[str, int] = atlas.get("synonyms") or {}
    for k in list(syns.keys()):
        v = syns[k]
        if v in VOCAB_REMAP:
            target = VOCAB_REMAP[v]
            if syns[k] != target:
                syns[k] = target
                stats["P2_syns_remapped"] += 1
    for alias, target in SYNONYM_ADDITIONS.items():
        if syns.get(alias) != target:
            syns[alias] = target
            stats["P2_syns_added"] += 1
    atlas["synonyms"] = syns

    # Recompute exact ingCounts
    new_counts = [0] * len(ings)
    for rec in dishes:
        for idx in rec[7]:
            new_counts[idx] += 1
    if atlas.get("ingCounts") != new_counts:
        atlas["ingCounts"] = new_counts
        stats["P2_ingCounts_synced"] += 1

    dead_slots = sum(1 for c in new_counts if c == 0)
    if dead_slots > 95:
        raise RuntimeError(f"deadVocabSlots={dead_slots} exceeded cap 95!")

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== Round 17 ({mode}) ===")
    for k in sorted(stats.keys()):
        print(f"  {k}: {stats[k]}")
    print(f"  Wave 2 rejections ({sum(rej.values())} total): {dict(rej.most_common())}")
    print(f"  Total dishes: {len(dishes)} | len(ingredients): {len(ings)} | deadVocabSlots: {dead_slots} (<= 95)")
    print(
        f"  Robotic fallback blurbs: {robotic_before} ({robotic_before/len(dishes)*100:.2f}%) -> "
        f"{robotic_after} ({robotic_after/len(dishes)*100:.2f}%)"
    )

    if accepted_samples:
        rng = random.Random(2026)
        sample = rng.sample(accepted_samples, min(15, len(accepted_samples)))
        print("\n--- 15-Dish Random Accepted Sample ---")
        for iso, nm, src, sl, bl in sample:
            print(f"  [{iso}] {nm} ({src}:{sl}) -> {bl}")

    if args.apply:
        atlas_path.write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print("Wrote app/public/model/atlas.json.")


if __name__ == "__main__":
    main()
