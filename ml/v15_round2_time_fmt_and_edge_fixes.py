#!/usr/bin/env python3
"""
FlavorNet-V15 Round 2 Pipeline: Cook-Time De-Clamping, Format Rerouting & Adversarial Edge Fixes
(Pure Python 3 stdlib only; idempotent; operates on app/public/model/atlas.json + dishes.bin)

Implements:
  A. All 5 Adversarial Edge Fixes from Critic #35:
     1. `pigeon peas` false game-bird bitmask (`0x8`) -> clear on 4 dishes, restore veg=1 on meat-free dishes.
     2. `kidney bean` false `veg=0` -> restore veg=1 on meat-free bean/rajma dishes (and set true beef mask on meat chilis).
     3. Veg-qualified `meat_title` (`Potato Rendang`, `Char Siu Style Roasted Eggplant`) -> clear false meat masks.
     4. Strip impossible meat/fish ingredients from 7 desserts (`Frango Mint Cheesecake`, `Whipped Berry Kuerchekh`,
        `Taiga Pine Nut and Berry Dessert`, `Chumbeque`, `Mazamorra con Arroz con Leche`, `Arroz con Leche Venezolano`,
        `Scottish Scones`) + clean 7 bogus veg/chay rows (`Bolo do Caco`, `Sayur Asem`, `Pho Chay`,
        `Bún Bò Huế Chay`, `Lablabi`, `Sorrentinos de Ricota`, `Liechtenstein Käsknöpfle`).
     5. Sync `rec[3]` (`base`) on explicit meat/seafood dishes (`meat_title != 0`) wrongly stuck on `base=5 (Plant-Based)`.
  B. Blueprint #30 Items 1–4:
     1. De-clamp `cookMinutes == 169` (248) & `== 226` (65) on BOTH `atlas.dishes[i][4]` AND `dishes.bin:cook_cal[i]`.
     2. Fix Raw/Salad `>= 40m` (~62 dishes) via two-way split (hot dishes re-tagged out of `fmt=11` keeping time;
        genuine raw/cured/chilled salads & Kulfi capped to 12-28m + `lane=0`).
     3. Fix Slow Braise / Simmer `<= 20m` (~206 dishes): drop tea drinks `Kahwa` & `Kashmiri Kahwa` (updating
        country/kitchen counts & remapping `featuredIds`), reclassify non-braises out of `fmt=10`/`lane=6`,
        and lift genuine curries/stews to realistic 25-45m simmer times.
     4. Reroute ~830 non-Asian `format[9] Wok & Glazed` mislabels (whitelisting genuine non-Asian wok/chifa/teriyaki)
        updating `rec[2]` (`fmt`) ONLY while preserving `rec[10]` (`dishCraft`) so Method `exactLanePct` stays 100%,
        plus fix the 19 remaining shifted-`fmt` rows.

Usage:
  python3 ml/v15_round2_time_fmt_and_edge_fixes.py          # Dry run
  python3 ml/v15_round2_time_fmt_and_edge_fixes.py --apply  # Write atlas.json & dishes.bin
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
MODEL_DIR = ROOT / "app" / "public" / "model"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clean_dataset_v14 import CATS, CAT_IDX, DishesBin, fold_ascii, rebuild_craft_probs

MEAT_PROT_BITS = 0x087F
ASIAN_CONTINENTS = {"asia"}
ASIAN_EXTRA_ISO = {"mn", "kz", "uz", "kg"}

MEAT_ING_STRICT_RE = re.compile(
    r"^(chicken|beef|pork|lamb|mutton|veal|duck|turkey|venison|boar|rabbit|bacon|"
    r"ham|smoked ham|prosciutto|pancetta|chorizo|sausage|salami|andouille|oxtail|"
    r"brisket|white fish|salmon|tuna|cod|shrimp|prawn|crab|lobster|clam|mussel|"
    r"oyster|scallop|calamari|squid|octopus|anchovy|sardine|herring|mackerel|trout|"
    r"arctic char|ground beef|ground pork|ground chicken|pork belly|pork rib|"
    r"beef short rib|chicken wing|chuck|salt pork|lard|tallow|dripping|"
    r"fish sauce|oyster sauce|bonito|katsuobushi|shrimp paste|chicken stock|"
    r"beef stock|pork stock|fish stock|bone broth|chicken broth|beef broth|dashi)$",
    re.I,
)

EXPLICIT_MEAT_TITLE_RE = re.compile(
    r"\b(beef|pork|chicken|lamb|mutton|veal|duck|turkey|goose|venison|boar|rabbit|"
    r"buffalo|bison|bacon|ham|prosciutto|pancetta|chorizo|sausage|salami|nduja|"
    r"brisket|oxtail|short ribs?|steak|fish|salmon|tuna|cod|shrimp|prawn|crab|"
    r"lobster|clam|mussel|oyster|scallop|squid|calamari|octopus|anchovy|sardine)\b",
    re.I,
)

# Genuine non-Asian wok / stir-fry / chifa / teriyaki whitelist (keep fmt=9)
GENUINE_NON_ASIAN_WOK_RE = re.compile(
    r"\b(wok|stir[- ]?fry|stir[- ]?fried|lomo saltado|chaufa|chifa|teriyaki|"
    r"kung pao|sweet and sour|general tso|orange chicken|sesame chicken|"
    r"chow mein|lo mein|pad thai|hibachi|teppanyaki|yakiniku|bulgogi|"
    r"mongolian|moo shu|cashew chicken|beef and broccoli|pepper steak|"
    r"chop suey|egg foo young|fried rice|three cup|san bei|szechuan|sichuan|"
    r"hunan|cantonese|char siu|hoisin)\b",
    re.I,
)

# False slow-prior hijacks at 169m -> active time 15..65m
FALSE_169_QUICK_RE = re.compile(
    r"\b(spring rolls?|lettuce wraps?|wraps?|panini|sandwich(?:es)?|omelettes?|"
    r"omelets?|crepes?|crêpes?|mandarin pancakes?|flatbreads?|pesarattu|vada|"
    r"achaar|achar|sisig|sinigang|pinakbet|ravioli|salads?|slaw|tacos?|burgers?|"
    r"kimbap|gimbap|boiled peanuts|ongsimi|kachori|breast|stir[- ]?fry|skillet|"
    r"crispy lechon|belly roll|noodle soup|soup\b)\b",
    re.I,
)

GENUINE_SLOW_169_BROTH_RE = re.compile(
    r"\b(pho bo|pho ga|phở bò|beef pho|hokkien prawn mee|pot au feu)\b",
    re.I,
)

QUICK_SAUERKRAUT_169_RE = re.compile(
    r"\bsauerkraut\b",
    re.I,
)
GENUINE_SLOW_SAUERKRAUT_RE = re.compile(
    r"\b(choucroute|bigos|stuffed cabbage|golabki|sarma|sarmale|kapustnica)\b",
    re.I,
)

QUICK_KORMA_BOLOGNESE_169_RE = re.compile(
    r"\b(korma|bolognese|massaman|rendang)\b",
    re.I,
)
QUICK_PROTEIN_OR_VEG_RE = re.compile(
    r"\b(veg|vegetable|paneer|tofu|potato|aloo|corn|cauliflower|jackfruit|"
    r"eggplant|broccoli|mushroom|shrimp|prawn|fish|seafood|turkey|chicken|ayam|"
    r"egg|lentil|chickpea|bean)\b",
    re.I,
)

# False slow-prior hijacks at 226m
FALSE_226_QUICK_RE = re.compile(
    r"\b(haleem kebab|veal steak|banh mi|sandwich|sausage\b|potaje|taco|salad|wrap)\b",
    re.I,
)

# True chilled/raw salads & cold plates among Raw/Salad >= 40m
TRUE_CHILLED_SALAD_RE = re.compile(
    r"\b(kulfi|koushui ji|mouthwatering chicken|garlic pork slices|"
    r"soybean sprout|jaengban guksu|cerkes tavugu|circassian.*chicken|"
    r"pancar salatasi|salade lyon|coronation chicken|jewish herring|"
    r"badrijani nigvzit|beans? salads?|prawn cocktail|krautsalat|kelaguen|"
    r"gored gored|solterito|dakos|kisir|renga|nama yuba|cured arctic char|"
    r"sarde in saor|kitfo|ceviche|crudo|tartare|carpaccio|sashimi|poke)\b",
    re.I,
)

# Quick non-simmer / non-braise items among Slow Braise <= 20m
QUICK_DIP_SALAD_MASH_RE = re.compile(
    r"\b(lunu miris|thecha|pajji|sasav|pachi pulusu|pitika|namul|muchim|"
    r"misozuke|kimchi|banchan|chutney|salsa|raita|dip|spread|salad|slaw|"
    r"pickled|pickle|relish|sambal|pachadi|pate|hummus|tzatziki)\b",
    re.I,
)
QUICK_WRAP_NOODLE_EGG_RE = re.compile(
    r"\b(gimbap|kimbap|onigiri|tamago|omelet|omelette|frittata|naengmyeon|"
    r"guksu|noodle|wrap|sandwich|taco|burrito|roll|parotta|paratha|roti|"
    r"dhokla|idli|ukad|chaat|pitha|gajak|barfi|modak|laddu|halwa)\b",
    re.I,
)
QUICK_STIR_POACH_RE = re.compile(
    r"\b(stir[- ]?fr|blanched|poached|cured|scallion and ginger tofu|"
    r"sabzi|brinjal|eggplant|tofu|bharwa|stuffed)\b",
    re.I,
)

CURRY_FMT_RE = re.compile(
    r"\b(curry|masala|korma|vindaloo|mole|goulash|paprikash|stroganoff|"
    r"rendang|gulai|dal|daal|chana|chole|rajma|sambar|rasam|chili|chilli|"
    r"cacciatore|marsala|piccata|fricassee|etouffee|tinga|wat\b|mafe|yassa)\b",
    re.I,
)


def det_range(name: str, lo: int, hi: int, avoid: set[int] | None = None) -> int:
    """Deterministic integer in [lo, hi] seeded by dish name, avoiding specific integers."""
    h = int(hashlib.md5(name.encode("utf-8")).hexdigest()[:8], 16)
    span = max(1, hi - lo + 1)
    val = lo + (h % span)
    if avoid:
        for _ in range(span):
            if val not in avoid:
                return val
            val = lo + ((val - lo + 1) % span)
    return val


def set_cook_mins(rec: list[Any], dbin: DishesBin, idx: int, mins: int) -> bool:
    m = max(5, min(360, int(mins)))
    changed = (rec[4] != m) or (dbin.cook_cal[idx] != m)
    rec[4] = m
    dbin.cook_cal[idx] = m
    return changed


def set_lane(rec: list[Any], dbin: DishesBin, idx: int, lane: int) -> bool:
    changed = (rec[10] != lane)
    if changed:
        rec[10] = lane
        dbin.craft_probs[idx] = rebuild_craft_probs(dbin.craft_probs[idx], lane)
    return changed


def ensure_ing_removed(ing_ids: list[int], ing_to_id: dict[str, int], names: list[str]) -> bool:
    rem = {ing_to_id[nm] for nm in names if nm in ing_to_id}
    new_ids = [k for k in ing_ids if k not in rem]
    if len(new_ids) != len(ing_ids):
        ing_ids[:] = new_ids
        return True
    return False


def ensure_ing_added(ing_ids: list[int], ing_to_id: dict[str, int], names: list[str]) -> bool:
    changed = False
    for nm in names:
        if nm in ing_to_id and ing_to_id[nm] not in ing_ids:
            ing_ids.append(ing_to_id[nm])
            changed = True
    return changed


def infer_base_from_meat_title(meat_title: int) -> int | None:
    if meat_title & 0x03FFF000:  # bits 12..25 seafood
        return 3
    if meat_title & (1 << 8):    # pork
        return 2
    if meat_title & 0x0000000F:  # bits 0..3 poultry
        return 0
    if meat_title & 0x00000EF0:  # bits 4..7, 9..11 beef/veal/lamb/goat/game
        return 1
    return None


def reroute_non_asian_wok_fmt(nf: str, cat: int, lane: int) -> int:
    if cat in (CAT_IDX["noodle_soup"], CAT_IDX["soup_broth"]):
        return 1
    if cat == CAT_IDX["dry_noodle_pasta"]:
        return 2
    if cat == CAT_IDX["dumpling_filled"]:
        return 6
    if cat == CAT_IDX["rice_grain_dish"]:
        return 3
    if cat == CAT_IDX["curry_stew_braise"]:
        return 0 if CURRY_FMT_RE.search(nf) else 10
    if cat == CAT_IDX["flatbread_pizza_pancake"]:
        return 5
    if cat == CAT_IDX["wrap_taco_sandwich"]:
        return 4
    if cat == CAT_IDX["crisp_fried"]:
        return 8
    if cat in (CAT_IDX["raw_cured_seafood"], CAT_IDX["fresh_salad"]):
        return 11
    if cat == CAT_IDX["egg_skillet"]:
        return 13
    if cat == CAT_IDX["dip_small_plate"]:
        return 12
    if cat == CAT_IDX["dessert_sweet"]:
        return 15
    # cat == grilled_roasted_seared (9)
    if lane == 2:
        return 7  # Charred & Grilled (only when truly charred/grilled!)
    if lane == 3:
        return 8  # Crisp & Fried
    if lane == 5:
        return 14  # Baked & Gratin
    if lane == 6:
        return 10  # Slow Braise & Roast
    if lane == 0:
        return 11  # Salad & Fresh
    if re.search(r"\b(bake|baked|gratin|casserole|roast|roasted|stuffed|pie|tart)\b", nf):
        return 14  # Baked & Gratin
    return 13  # Egg & Skillet (pan-seared / skillet main plate; avoids false Charred & Grilled!)


def main() -> None:
    ap = argparse.ArgumentParser(description="FlavorNet-V15 Round 2 Time, Format & Edge Fixes")
    ap.add_argument("--apply", action="store_true", help="Write repaired atlas.json and dishes.bin")
    args = ap.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"

    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)
    dishes: list[list[Any]] = atlas["dishes"]
    ings: list[str] = atlas["ingredients"]
    ing_to_id = {nm.lower(): i for i, nm in enumerate(ings)}
    countries: list[dict[str, Any]] = atlas["countries"]
    kitchens: list[dict[str, Any]] = atlas["kitchens"]
    c_id_by_idx = [c["id"] for c in countries]
    c_cont_by_idx = [c["continent"] for c in countries]
    arch_ids = [a["id"] if isinstance(a, dict) else a for a in atlas["archetypes"]]
    arch_to_idx = {aid: i for i, aid in enumerate(arch_ids)}

    n = len(dishes)
    assert n == dbin.n, f"Length mismatch: atlas={n} dishes.bin={dbin.n}"

    stats: Counter[str] = Counter()
    drop_indices: set[int] = set()

    # -----------------------------------------------------------------------
    # PASS A: All 5 Adversarial Edge Fixes (#35)
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        name = rec[0]
        nf = fold_ascii(name)
        d_ings = [ings[k] for k in rec[7]]
        ing_str = " ".join(d_ings)
        full_text = f"{nf} {ing_str}"

        # A1. Pigeon peas -> false game bird bitmask (0x8 in meat, 0x2 in prot)
        if re.search(r"\bpigeon\s+peas?\b", full_text) and not re.search(r"\b(squab|dove|quail|pheasant|duck|goose)\b", full_text):
            changed = False
            if dbin.meat_all[i] & (1 << 3):
                dbin.meat_all[i] &= ~(1 << 3)
                changed = True
            if dbin.meat_title[i] & (1 << 3):
                dbin.meat_title[i] &= ~(1 << 3)
                changed = True
            if dbin.prot_all[i] & (1 << 1):
                dbin.prot_all[i] &= ~(1 << 1)
                changed = True
            if dbin.prot_title[i] & (1 << 1):
                dbin.prot_title[i] &= ~(1 << 1)
                changed = True
            has_other_meat = (
                dbin.meat_all[i] != 0
                or (dbin.prot_all[i] & MEAT_PROT_BITS) != 0
                or any(MEAT_ING_STRICT_RE.search(x) for x in d_ings)
                or bool(EXPLICIT_MEAT_TITLE_RE.search(nf))
            )
            if not has_other_meat and rec[5] == 0:
                rec[5] = 1
                if rec[3] in (0, 1, 2, 3):
                    rec[3] = 5
                changed = True
            if changed:
                stats["A1_pigeon_pea_fix"] += 1

        # A2. Kidney bean false veg=0 restoration (incl. sweet kidney bean paletas + beef mask for meat/chuck/buffalo chilis)
        if rec[5] == 0 and ("kidney bean" in d_ings or "rajma" in nf):
            if "chuck" in d_ings or "meat" in d_ings or re.search(r"\b(buffalo|bison)\b", nf):
                # True beef/meat chili or stew: set beef bitmask so it isn't flagged as meat-free kidney bean
                changed = False
                if not (dbin.meat_all[i] & (1 << 4)):
                    dbin.meat_all[i] |= (1 << 4)
                    changed = True
                if not (dbin.prot_all[i] & (1 << 2)):
                    dbin.prot_all[i] |= (1 << 2)
                    changed = True
                if rec[3] == 5:
                    rec[3] = 1
                    changed = True
                if changed:
                    stats["A2_meat_chili_mask_sync"] += 1
            elif (
                dbin.meat_all[i] == 0
                and dbin.meat_title[i] == 0
                and (dbin.prot_all[i] & MEAT_PROT_BITS) == 0
                and not any(MEAT_ING_STRICT_RE.search(x) for x in d_ings)
                and not EXPLICIT_MEAT_TITLE_RE.search(nf)
            ):
                rec[5] = 1
                if rec[9] != 3 and rec[3] in (0, 1, 2, 3):
                    rec[3] = 5
                stats["A2_kidney_bean_veg_restore"] += 1

        # A3. Veg-qualified meat_title: Potato Rendang & Char Siu Style Roasted Eggplant
        if nf == "potato rendang":
            changed = False
            if dbin.meat_title[i] or dbin.meat_all[i]:
                dbin.meat_title[i] = 0
                dbin.meat_all[i] = 0
                changed = True
            if (dbin.prot_title[i] & MEAT_PROT_BITS) or (dbin.prot_all[i] & MEAT_PROT_BITS):
                dbin.prot_title[i] &= ~MEAT_PROT_BITS
                dbin.prot_all[i] &= ~MEAT_PROT_BITS
                changed = True
            if rec[5] != 1 or rec[3] != 5:
                rec[5] = 1
                rec[3] = 5
                changed = True
            if changed:
                stats["A3_veg_qualified_meat_title"] += 1
        elif nf == "char siu style roasted eggplant":
            changed = False
            if dbin.meat_title[i] or dbin.meat_all[i]:
                dbin.meat_title[i] = 0
                dbin.meat_all[i] = 0
                changed = True
            if (dbin.prot_title[i] & MEAT_PROT_BITS) or (dbin.prot_all[i] & MEAT_PROT_BITS):
                dbin.prot_title[i] &= ~MEAT_PROT_BITS
                dbin.prot_all[i] &= ~MEAT_PROT_BITS
                changed = True
            if rec[3] != 5:
                rec[3] = 5
                changed = True
            if changed:
                stats["A3_veg_qualified_meat_title"] += 1

        # A4a. Strip impossible meat/fish ingredients from desserts (7 flagged + any strict meat in dessert)
        if rec[9] == 3:
            c_ing = False
            if nf == "frango mint cheesecake":
                c_ing = ensure_ing_removed(rec[7], ing_to_id, ["chicken"])
            elif nf == "whipped berry kuerchekh":
                c_ing = ensure_ing_removed(rec[7], ing_to_id, ["venison", "arctic char"])
            elif nf == "taiga pine nut and berry dessert":
                c_ing = ensure_ing_removed(rec[7], ing_to_id, ["venison"])
            elif nf == "chumbeque":
                c1 = ensure_ing_removed(rec[7], ing_to_id, ["white fish"])
                c2 = ensure_ing_added(rec[7], ing_to_id, ["flour", "sugar"])
                c_ing = c1 or c2
            elif nf in ("mazamorra con arroz con leche", "arroz con leche venezolano"):
                c_ing = ensure_ing_removed(rec[7], ing_to_id, ["white fish"])
            elif nf == "scottish scones":
                c_ing = ensure_ing_removed(rec[7], ing_to_id, ["bacon"])
            else:
                # Guard any remaining dessert with strict meat/fish ing (keeping >= 3 ings)
                bad_ids = [k for k in rec[7] if MEAT_ING_STRICT_RE.search(ings[k]) and ings[k] not in ("lard",)]
                if bad_ids and len(rec[7]) - len(bad_ids) >= 3:
                    rec[7] = [k for k in rec[7] if k not in bad_ids]
                    c_ing = True
            if c_ing:
                stats["A4a_dessert_strip_meat_ing"] += 1

        # A4b. Clean 7 bogus veg/chay rows
        if nf == "bolo do caco":
            c1 = ensure_ing_removed(rec[7], ing_to_id, ["beef"])
            c2 = ensure_ing_added(rec[7], ing_to_id, ["flour"])
            if c1 or c2:
                stats["A4b_clean_veg_chay_row"] += 1
        elif nf == "sayur asem":
            c1 = ensure_ing_removed(rec[7], ing_to_id, ["chicken"])
            c2 = ensure_ing_added(rec[7], ing_to_id, ["corn", "peanut"])
            if c1 or c2:
                stats["A4b_clean_veg_chay_row"] += 1
        elif nf in ("pho chay", "bun bo hue chay"):
            c1 = ensure_ing_removed(rec[7], ing_to_id, ["fish sauce"])
            c2 = ensure_ing_added(rec[7], ing_to_id, ["soy sauce"])
            if c1 or c2:
                stats["A4b_clean_veg_chay_row"] += 1
        elif nf == "lablabi":
            changed = False
            if "tuna" in d_ings:
                if rec[5] != 0:
                    rec[5] = 0
                    changed = True
                if not (dbin.meat_all[i] & (1 << 13)):
                    dbin.meat_all[i] |= (1 << 13)
                    changed = True
                if not (dbin.prot_all[i] & (1 << 5)):
                    dbin.prot_all[i] |= (1 << 5)
                    changed = True
            if changed:
                stats["A4b_clean_veg_chay_row"] += 1
        elif nf == "sorrentinos de ricota":
            c1 = ensure_ing_removed(rec[7], ing_to_id, ["ham"])
            c2 = ensure_ing_added(rec[7], ing_to_id, ["ricotta"])
            if c1 or c2:
                stats["A4b_clean_veg_chay_row"] += 1
        elif nf == "liechtenstein kasknopfle with applesauce":
            if ensure_ing_removed(rec[7], ing_to_id, ["smoked ham"]):
                stats["A4b_clean_veg_chay_row"] += 1

        # A5. Sync rec[3] (base) on explicit meat_title!=0 dishes wrongly stuck on base=5 (Plant-Based)
        if rec[9] != 3 and rec[3] == 5 and dbin.meat_title[i] != 0:
            new_base = infer_base_from_meat_title(dbin.meat_title[i])
            if new_base is not None and new_base != rec[3]:
                rec[3] = new_base
                stats["A5_sync_meat_base_from_plant"] += 1

    # -----------------------------------------------------------------------
    # PASS B0: Reroute Non-Asian format[9] Wok & Glazed (~830) + Fix Shifted-fmt Rows
    #          (Run BEFORE B2/B3 so newly-rerouted fmt=10/11 rows get time-checked in one pass!)
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        name = rec[0]
        nf = fold_ascii(name)
        fmt = rec[2]
        lane = rec[10]
        cat = dbin.cat[i]
        arch = dbin.arch[i]
        cid = c_id_by_idx[rec[1]]
        cont = c_cont_by_idx[rec[1]]

        # 0a. Non-Asian Wok & Glazed (fmt==9) reroute: rec[2] ONLY (preserve rec[10] dishCraft!)
        if fmt == 9 and cont not in ASIAN_CONTINENTS and cid not in ASIAN_EXTRA_ISO:
            if not GENUINE_NON_ASIAN_WOK_RE.search(nf):
                new_fmt = reroute_non_asian_wok_fmt(nf, cat, lane)
                if new_fmt != fmt:
                    rec[2] = new_fmt
                    fmt = new_fmt
                    stats["B4_non_asian_wok_rerouted"] += 1

        # 0b. Fix remaining shifted-fmt rows (including any skillet/baked dish wrongly in fmt=7 Charred & Grilled)
        if fmt == 7 and arch in (arch_to_idx["roasted_meat_poultry"], arch_to_idx["seafood_stew_roast"]):
            if lane == 2:
                dbin.arch[i] = arch_to_idx["grilled_skewer_bbq"]
            else:
                rec[2] = 14 if (lane == 5 or re.search(r"\b(bake|baked|gratin|casserole|roast|roasted|stuffed|pie|tart)\b", nf)) else 13
            stats["B4_remaining_shifted_fmt_fixed"] += 1
        elif fmt == 10 and arch == arch_to_idx["stuffed_pastry_pie"]:
            rec[2] = 6 if cat == CAT_IDX["dumpling_filled"] or re.search(r"\b(samsa|saltena|empanada|samosa)\b", nf) else 14
            stats["B4_remaining_shifted_fmt_fixed"] += 1
        elif fmt == 9 and arch == arch_to_idx["dumpling"]:
            rec[2] = 6
            stats["B4_remaining_shifted_fmt_fixed"] += 1
        elif fmt == 8 and arch == arch_to_idx["flatbread_pizza"]:
            rec[2] = 6 if "kachori" in nf else 5
            stats["B4_remaining_shifted_fmt_fixed"] += 1
        elif fmt == 4 and arch == arch_to_idx["grilled_skewer_bbq"]:
            dbin.arch[i] = arch_to_idx["taco_wrap_roll"]
            if dbin.lineage[i] == 2:
                dbin.lineage[i] = 22  # wrapped_taco_roll
            stats["B4_remaining_shifted_fmt_fixed"] += 1

    # -----------------------------------------------------------------------
    # PASS B1: De-clamp cookMinutes == 169 (248) & == 226 (65) on BOTH rec[4] & cook_cal
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        name = rec[0]
        nf = fold_ascii(name)
        lane = rec[10]
        cat = dbin.cat[i]
        cur_m = dbin.cook_cal[i]

        if cur_m == 169 or rec[4] == 169:
            is_quick = False
            if lane in (0, 1, 2, 3):
                is_quick = True
            elif FALSE_169_QUICK_RE.search(nf) and not GENUINE_SLOW_169_BROTH_RE.search(nf):
                is_quick = True
            elif QUICK_SAUERKRAUT_169_RE.search(nf) and not GENUINE_SLOW_SAUERKRAUT_RE.search(nf):
                is_quick = True
            elif QUICK_KORMA_BOLOGNESE_169_RE.search(nf) and QUICK_PROTEIN_OR_VEG_RE.search(nf):
                is_quick = True
            elif cat in (CAT_IDX["wrap_taco_sandwich"], CAT_IDX["flatbread_pizza_pancake"], CAT_IDX["dumpling_filled"], CAT_IDX["fresh_salad"]):
                is_quick = True

            if is_quick:
                if lane == 0:
                    new_m = det_range(name, 12, 24)
                elif lane == 1:
                    new_m = det_range(name, 20, 42)
                elif lane in (2, 3):
                    new_m = det_range(name, 22, 48)
                elif lane == 4:
                    new_m = det_range(name, 30, 55)
                elif lane == 5:
                    new_m = det_range(name, 30, 62)
                else:
                    new_m = det_range(name, 35, 65)
                if set_cook_mins(rec, dbin, i, new_m):
                    stats["B1_169_false_hijack_fixed"] += 1
            else:
                # Genuine slow braise / roast / yeast bread / bone broth: spread smoothly 145..205m (skip 169)
                new_m = det_range(name, 145, 205, avoid={169})
                if set_cook_mins(rec, dbin, i, new_m):
                    stats["B1_169_genuine_smoothed"] += 1

        elif cur_m == 226 or rec[4] == 226:
            if FALSE_226_QUICK_RE.search(nf) or lane in (0, 2, 3):
                new_m = det_range(name, 25, 65)
                if set_cook_mins(rec, dbin, i, new_m):
                    stats["B1_226_false_hijack_fixed"] += 1
            else:
                # Genuine 3.5h-4.5h slow braise / stock / ferment: spread smoothly 205..275m (skip 226)
                new_m = det_range(name, 205, 275, avoid={226})
                if set_cook_mins(rec, dbin, i, new_m):
                    stats["B1_226_genuine_smoothed"] += 1

    # -----------------------------------------------------------------------
    # PASS B2: Fix Raw/Salad >= 40m (two-way split)
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        name = rec[0]
        nf = fold_ascii(name)
        fmt = rec[2]
        lane = rec[10]
        cat = dbin.cat[i]
        cur_m = dbin.cook_cal[i]

        if not ((lane == 0 or fmt == 11) and cur_m >= 40):
            continue

        if nf == "kulfi":
            if set_cook_mins(rec, dbin, i, 20):
                stats["B2_raw_chilled_capped"] += 1
            continue

        if TRUE_CHILLED_SALAD_RE.search(nf) or "pico de gallo" in nf or (cat in (CAT_IDX["raw_cured_seafood"], CAT_IDX["fresh_salad"]) and not re.search(r"\b(lentils? afghan|macarrones|bavarian style chicken)\b", nf)):
            new_m = det_range(name, 12, 26)
            c1 = set_cook_mins(rec, dbin, i, new_m)
            c2 = set_lane(rec, dbin, i, 0)
            if nf == "jaengban guksu" and rec[2] != 2:
                rec[2] = 2
            if "pico de gallo" in nf and rec[2] != 12:
                rec[2] = 12
            if c1 or c2:
                stats["B2_raw_chilled_capped"] += 1
        else:
            # Hot stew / bake / roast / rice / dumpling wrongly tagged fmt=11 -> re-tag fmt ONLY, keep time & lane!
            if nf == "macarrones con sofrito":
                rec[2] = 2
                dbin.cat[i] = CAT_IDX["dry_noodle_pasta"]
                rec[9] = 1
                dbin.arch[i] = arch_to_idx["dry_pasta"]
            elif "lentils afghan" in nf:
                rec[2] = 0
                dbin.cat[i] = CAT_IDX["curry_stew_braise"]
                rec[9] = 0
                dbin.arch[i] = arch_to_idx["braised_legume_dal"]
            elif nf == "bavarian style chicken":
                rec[2] = 14
                dbin.cat[i] = CAT_IDX["grilled_roasted_seared"]
                rec[9] = 0
                dbin.arch[i] = arch_to_idx["roasted_meat_poultry"]
            elif cat == CAT_IDX["curry_stew_braise"]:
                rec[2] = 0 if CURRY_FMT_RE.search(nf) else 10
            elif cat == CAT_IDX["rice_grain_dish"]:
                rec[2] = 3
            elif cat == CAT_IDX["dumpling_filled"]:
                rec[2] = 14 if re.search(r"\b(pastel|kulebyaka|puff|pie|pasties)\b", nf) else 6
            elif cat == CAT_IDX["wrap_taco_sandwich"]:
                rec[2] = 4
            elif cat == CAT_IDX["dry_noodle_pasta"]:
                rec[2] = 2
            elif re.search(r"\b(tarte flambe|pumpernickel)\b", nf):
                rec[2] = 5
            elif lane == 5:
                rec[2] = 14
            elif lane == 6:
                rec[2] = 10
            elif lane == 4:
                rec[2] = 10 if cat == CAT_IDX["curry_stew_braise"] else 14
            else:
                rec[2] = 7
            stats["B2_hot_dish_retagged_from_salad"] += 1

    # -----------------------------------------------------------------------
    # PASS B3: Fix Slow Braise / Simmer <= 20m + Drop Kahwa tea drinks
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        name = rec[0]
        nf = fold_ascii(name)

        # Drop Kahwa & Kashmiri Kahwa tea drinks (India)
        if nf in ("kahwa", "kashmiri kahwa") and c_id_by_idx[rec[1]] == "in":
            drop_indices.add(i)
            stats["B3_drop_kahwa_tea"] += 1
            continue

        fmt = rec[2]
        lane = rec[10]
        cat = dbin.cat[i]
        cur_m = dbin.cook_cal[i]

        if not ((lane == 6 or fmt == 10) and cur_m <= 20):
            continue

        # 3a. Dessert wrongly in lane=6 or fmt=10 (Chocolate Barfi, Chocolate Modak, Til Gajak)
        if rec[9] == 3 or cat == CAT_IDX["dessert_sweet"] or re.search(r"\b(barfi|modak|gajak|laddu|ladoo|halwa)\b", nf):
            c = False
            if rec[2] == 10:
                rec[2] = 15
                c = True
            if rec[10] == 6:
                c = set_lane(rec, dbin, i, 5) or c
            if c:
                stats["B3_braise_reclassified"] += 1
            continue

        # 3b. Dips, salads, pickles, cold mashes wrongly in fmt=10 or lane=6
        if cat in (CAT_IDX["fresh_salad"], CAT_IDX["raw_cured_seafood"]) or QUICK_DIP_SALAD_MASH_RE.search(nf):
            c = False
            target_fmt = 12 if (cat == CAT_IDX["dip_small_plate"] or re.search(r"\b(lunu miris|thecha|pajji|sasav|pachi pulusu|chutney|salsa|raita|dip|spread|pachadi|pate|hummus|tzatziki)\b", nf)) else 11
            if rec[2] == 10:
                rec[2] = target_fmt
                c = True
            if rec[10] == 6:
                c = set_lane(rec, dbin, i, 0) or c
            if c:
                stats["B3_braise_reclassified"] += 1
            continue

        # 3c. Wraps, noodles, eggs, flatbreads, dumplings, chaat wrongly in fmt=10 or lane=6
        if cat in (CAT_IDX["wrap_taco_sandwich"], CAT_IDX["dry_noodle_pasta"], CAT_IDX["flatbread_pizza_pancake"], CAT_IDX["dumpling_filled"], CAT_IDX["egg_skillet"], CAT_IDX["crisp_fried"], CAT_IDX["dip_small_plate"]) or QUICK_WRAP_NOODLE_EGG_RE.search(nf):
            c = False
            if rec[2] == 10:
                if cat == CAT_IDX["wrap_taco_sandwich"] or re.search(r"\b(gimbap|kimbap|onigiri|wrap|sandwich|taco|burrito|roll)\b", nf):
                    rec[2] = 4
                elif cat == CAT_IDX["dry_noodle_pasta"] or re.search(r"\b(naengmyeon|guksu|noodle)\b", nf):
                    rec[2] = 2
                elif cat == CAT_IDX["flatbread_pizza_pancake"] or re.search(r"\b(parotta|paratha|roti)\b", nf):
                    rec[2] = 5
                elif cat == CAT_IDX["dumpling_filled"] or re.search(r"\b(pitha|chaat|kachori|dumpling)\b", nf):
                    rec[2] = 6
                elif cat == CAT_IDX["egg_skillet"] or re.search(r"\b(tamago|omelet|frittata|dhokla|idli)\b", nf):
                    rec[2] = 13
                elif cat == CAT_IDX["crisp_fried"]:
                    rec[2] = 8
                elif cat == CAT_IDX["dip_small_plate"]:
                    rec[2] = 12
                else:
                    rec[2] = 13
                c = True
            if rec[10] == 6:
                new_ln = 3 if (cat == CAT_IDX["crisp_fried"] or "chaat" in nf or "kachori" in nf) else (0 if re.search(r"\b(naengmyeon|gimbap|kimbap|onigiri)\b", nf) else 1)
                c = set_lane(rec, dbin, i, new_ln) or c
            if c:
                stats["B3_braise_reclassified"] += 1
            continue

        # 3d. Quick stir-fried / seared / poached / blanched plates wrongly in fmt=10
        if rec[2] == 10 and (lane in (0, 2, 3, 4) or (cat == CAT_IDX["grilled_roasted_seared"] and lane != 6) or QUICK_STIR_POACH_RE.search(nf)):
            if cat == CAT_IDX["rice_grain_dish"]:
                rec[2] = 3
            elif cat in (CAT_IDX["soup_broth"], CAT_IDX["noodle_soup"]):
                rec[2] = 1
            elif lane == 0:
                rec[2] = 11
            elif lane == 2:
                rec[2] = 7
            elif lane == 3:
                rec[2] = 8
            elif lane == 5:
                rec[2] = 14
            else:
                rec[2] = 13 if c_cont_by_idx[rec[1]] not in ASIAN_CONTINENTS else 9
            if rec[10] == 6 and QUICK_STIR_POACH_RE.search(nf):
                set_lane(rec, dbin, i, 1)
            stats["B3_braise_reclassified"] += 1
            continue

        # 3e. Genuine curries / stews / braises / rice dishes stuck at <= 20m -> lift to realistic 25..48m
        if cat == CAT_IDX["rice_grain_dish"] or re.search(r"\b(pulao|pilaf|biryani|risotto)\b", nf):
            new_m = det_range(name, 30, 45)
        elif re.search(r"\b(mapo|shrimp|prawn|spinach|egg|tofu|paneer|fish|meen)\b", nf):
            new_m = det_range(name, 25, 34)
        else:
            new_m = det_range(name, 30, 48)
        if set_cook_mins(rec, dbin, i, new_m):
            stats["B3_genuine_braise_time_lifted"] += 1

    # -----------------------------------------------------------------------
    # PASS C: Apply Drops (Kahwa drinks) & Re-sync Counts / featuredIds / ingCounts
    # -----------------------------------------------------------------------
    if drop_indices:
        keep_indices = [i for i in range(n) if i not in drop_indices]
        old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_indices)}
        new_dishes = [dishes[i] for i in keep_indices]
        new_featured = [old_to_new[fid] for fid in atlas.get("featuredIds", []) if fid in old_to_new]
        if args.apply:
            atlas["dishes"] = new_dishes
            atlas["featuredIds"] = new_featured
            dbin.reindex(keep_indices)
            # Re-sync country.dishCount, kitchen.dishCount, and ingCounts
            c_counts = Counter(d[1] for d in new_dishes)
            for idx_c, c_obj in enumerate(countries):
                c_obj["dishCount"] = c_counts[idx_c]
            for idx_k, k_obj in enumerate(kitchens):
                k_obj["dishCount"] = c_counts[idx_k]
            ing_counts = [0] * len(ings)
            for d in new_dishes:
                for k in d[7]:
                    if 0 <= k < len(ing_counts):
                        ing_counts[k] += 1
            atlas["ingCounts"] = ing_counts
    elif args.apply:
        # Refresh ingCounts after ingredient cleanups
        ing_counts = [0] * len(ings)
        for d in dishes:
            for k in d[7]:
                if 0 <= k < len(ing_counts):
                    ing_counts[k] += 1
        atlas["ingCounts"] = ing_counts

    # -----------------------------------------------------------------------
    # Report Summary
    # -----------------------------------------------------------------------
    mode = "APPLY" if args.apply else "DRY-RUN"
    final_n = n - len(drop_indices)
    print(f"=== V15 ROUND 2 FIXES ({mode}) | {n:,} -> {final_n:,} dishes ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:36s}: {v:,}")

    if args.apply:
        atlas_path.write_text(
            json.dumps(atlas, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        dishes_path.write_bytes(dbin.to_bytes())
        print(f"\n✅ Wrote repaired {atlas_path} and {dishes_path}")
    else:
        print("\n(Dry run only — pass --apply to write changes)")


if __name__ == "__main__":
    main()
