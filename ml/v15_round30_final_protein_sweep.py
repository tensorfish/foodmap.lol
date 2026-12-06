#!/usr/bin/env python3
"""
FlavorNet-V15 Round 30 Pipeline — Final Global Sweep of Remaining `meat_all == 0`
National Icons (Caribbean / South America / Oceania / Europe / MENA / Africa / Americas)
+ Last Pure-Veg Chowder:

  1. Pass 1a (Existing Non-Veg Vocab Ingredient `meat_all` Sync):
     - Syncs `meat_all`/`prot_all` on non-veg savory dishes already containing
       `kangaroo` (game/red-meat `1<<10`, `1<<2`, fixing `base` in `(3,5)` -> `1`),
       `hake` (`1<<17`, `1<<5`), `red caviar` / `salmon roe` (`1<<17`, `1<<5`),
       `geoduck` (`1<<21`, `1<<6`), `pigeon` (`1<<3`, `1<<1`).
  2. Pass 1b (Final Global National-Icon Protein Backfill on `veg=0, meat_all == 0` dishes):
     - Backfills canonical active protein vocab ID + syncs `meat_title`/`meat_all`/
       `prot_title`/`prot_all` across ~95–115 unmistakable national classics:
       - Caribbean: `Ackee and Saltfish` (`white fish` + `cod` meat bit `1<<14`),
         `Jamaican Cow Foot` (`beef`), `Chicharron Mofongo` (`pork`),
         `Puerto Rican Salmorejo` (`crab`), `La Bandera Dominicana` (`chicken`),
         `Bahamian/Turks & Caicos/Colombian/US Conch` (`conch` + shellfish mask).
       - South America: Brazil `Pirarucu`/`Pacu`/`Pintado`/`Tambaqui`, Argentina/Chile
         `Pejerrey`/`Caldillo de Congrio`/`Cazuela de Cazon`, Peru `Tiradito de Pejerrey`/
         `Lenguado`, Colombia `Cachama` -> `white fish`; Peru `Trucha` x2 -> `trout`;
         Chile `Centolla` -> `crab`; Peru `Anticuchos` x2, Colombia `Sobrebarriga`/
         `Carne Desmechada`, Venezuela `Arepa con Carne` -> `beef`; Peru `Chancho` -> `pork`,
         `Aji de Gallina`/`Sancocho de Gallina`/`Ensalada de Gallina` -> `chicken`;
         Colombia `Cazuela de Mariscos` x2 -> `shrimp` + `white fish`;
         `Mondongo`/`Menudo`/`Tripe` -> `tripe` + beef mask.
       - Oceania / Asia / Europe / MENA / Africa / North America: Australia `Queensland Duckling`
         (`duck`), `Moreton Bay Bugs` x3 (`lobster`), missing `Kangaroo` rows (`kangaroo`);
         Seychelles `Zourite Curry` (`octopus`); North Korea `Stir-Fried Sundae` (`sausage`);
         Malta `Lampuki Pie`, Spain `Pastel de Cabracho`, Estonia `Fried Smelts`,
         Portugal `Stingray Stew` (`white fish`); Egypt `Renga` (`herring`); Greece
         `Soutzoukakia`/`Pastitsada`, `Pot Roast` dishes, Tanzania `Mishkaki`, Nigeria
         `Cow Leg`, Armenia `Kufta`/`Meat Soup`, US `Jibarito Burgers`, Mexico
         `Red Meat Chili`/`Tijuana Meat Ball Soup`/`Tostadas de pata res`, Pakistan
         `Peshawari Kababs`, Iraq `Assyrian Lula Kebab`, Lebanon `Meat Tarts`, UAE
         `Spiced Minced Meat`, Albania `Meat with Walnuts`, Liver dishes (`veal`/`beef liver`/
         `lamb`/`pork`); US `Boudin Kolaches`/`Scrapple` & Germany `Blaue Zipfel` (`sausage`/`pork`);
         Russia/France/Greece `Caviar`/`Taramosalata` (`caviar`); France `Escargot` (`snail`);
         US `Geoduck` (`geoduck`); Egypt `Hamam Mahshi` (`pigeon`); `Gunkan Sushi` (`salmon roe`);
         `Cioppino`/`Belizean Seafood Soup`/`Seafood Chow Mein` (`shrimp` + `white fish`);
         `Mince Seafood Satay`/`Tampa Sushi Rolls` (`white fish`).
     - Recomputes exact `atlas["ingCounts"]`.
  3. Pass 2 (Last Pure-Veg Chowder):
     - Fixes `mx: Tomatillo, Poblano and Heirloom Bean Chowder` -> `veg=1, base=5 (Plant-Based)`.

Usage:
  python3 ml/v15_round30_final_protein_sweep.py          # Dry run
  python3 ml/v15_round30_final_protein_sweep.py --apply  # Apply changes
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
MODEL_DIR = ROOT / "app" / "public" / "model"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clean_dataset_v14 import DishesBin, fold_ascii

# Pass 2: exact (iso, folded_name) -> target base
PURE_VEG_FIXES: dict[tuple[str, str], int] = {
    ("mx", "tomatillo, poblano and heirloom bean chowder"): 5,
}

# Pass 1a: existing non-veg vocab slots needing meat_all / prot_all sync
# vocab_name -> (meat_bit, prot_bit, optional_fix_base_from_set, target_base)
EXISTING_VOCAB_SYNC: dict[str, tuple[int, int, tuple[int, ...], int | None]] = {
    "kangaroo": (1 << 10, 1 << 2, (3, 5), 1),
    "hake": (1 << 17, 1 << 5, (), None),
    "red caviar": (1 << 17, 1 << 5, (), None),
    "salmon roe": (1 << 17, 1 << 5, (), None),
    "geoduck": (1 << 21, 1 << 6, (0, 5), 3),
    "pigeon": (1 << 3, 1 << 1, (), None),
}

# Multi-protein exact (iso, folded_name) dishes -> (label, [canon_ings], meat_bits, prot_bits, optional_base)
EXACT_DISH_RULES: dict[tuple[str, str], tuple[str, tuple[str, ...], int, int, int | None]] = {
    # Caribbean
    ("jm", "ackee and saltfish"): ("cod_white_fish", ("white fish",), 1 << 14, 1 << 5, 3),
    ("jm", "jamaican cow foot"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("pr", "chicharron mofongo"): ("pork", ("pork",), 1 << 8, 1 << 4, 2),
    ("pr", "puerto rican salmorejo"): ("crab", ("crab",), 1 << 19, 1 << 6, 3),
    ("do", "la bandera dominicana"): ("chicken", ("chicken",), 1 << 0, 1 << 0, 0),
    ("bs", "conch salad with lime, avocado and cilantro"): ("conch", ("conch",), 1 << 21, 1 << 6, 3),
    ("bs", "bahamian steamed conch"): ("conch", ("conch",), 1 << 21, 1 << 6, 3),
    ("tc", "turks and caicos cracked conch"): ("conch", ("conch",), 1 << 21, 1 << 6, 3),
    ("co", "colombian conch fritters"): ("conch", ("conch",), 1 << 21, 1 << 6, 3),
    ("us", "conch fritters scungilli"): ("conch", ("conch",), 1 << 21, 1 << 6, 3),
    # South America — Fish / Trout / Crab / Seafood
    ("br", "pacu a escabeche"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("br", "pirarucu assado"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("br", "pintado ensopado"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("br", "tambaqui cutlet roast"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("br", "pirarucu stew with crispy chestnut pirao"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("ar", "pejerrey asado"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("cl", "caldillo de congrio"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("cl", "cazuela de cazon"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("pe", "tiradito de pejerrey"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("pe", "tiradito de lenguado"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("co", "pickled cachama"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("co", "cachama pickle with patacon"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("co", "cachama breaded in farina"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("pe", "causa rellena con trucha"): ("trout", ("trout",), 1 << 16, 1 << 5, 3),
    ("pe", "tiradito nikkei de trucha"): ("trout", ("trout",), 1 << 16, 1 << 5, 3),
    ("cl", "paquetes de centolla"): ("crab", ("crab",), 1 << 19, 1 << 6, 3),
    ("co", "cazuela de mariscos costena"): ("seafood_combo", ("shrimp", "white fish"), (1 << 18) | (1 << 17), (1 << 6) | (1 << 5), 3),
    ("co", "cazuela de mariscos con arroz"): ("seafood_combo", ("shrimp", "white fish"), (1 << 18) | (1 << 17), (1 << 6) | (1 << 5), 3),
    # South America — Beef / Pork / Chicken / Tripe
    ("pe", "anticuchos de corazon"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("pe", "anticuchos"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("co", "sobrebarriga sudada"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("co", "patacon con carne desmechada"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("ve", "arepa con carne y champinones"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("pe", "pepian de choclo con chancho"): ("pork", ("pork",), 1 << 8, 1 << 4, 2),
    ("pe", "huevo relleno de aji de gallina"): ("chicken", ("chicken",), 1 << 0, 1 << 0, 0),
    ("co", "sancocho de gallina"): ("chicken", ("chicken",), 1 << 0, 1 << 0, 0),
    ("ve", "venezuelan ensalada de gallina"): ("chicken", ("chicken",), 1 << 0, 1 << 0, 0),
    ("it", "tripe di calabria"): ("beef_tripe", ("beef tripe",), 1 << 4, 1 << 2, 1),
    ("mx", "quesadillas de menudo o mondongo"): ("beef_tripe", ("beef tripe",), 1 << 4, 1 << 2, 1),
    ("mx", "sopa de menudo o mondongo"): ("beef_tripe", ("beef tripe",), 1 << 4, 1 << 2, 1),
    ("mx", "sopa de mondongo o menudo"): ("beef_tripe", ("beef tripe",), 1 << 4, 1 << 2, 1),
    ("cr", "costa rican tripe soup"): ("beef_tripe", ("beef tripe",), 1 << 4, 1 << 2, 1),
    ("pe", "cau cau de mondongo"): ("beef_tripe", ("beef tripe",), 1 << 4, 1 << 2, 1),
    ("co", "aji de mondongo"): ("beef_tripe", ("beef tripe",), 1 << 4, 1 << 2, 1),
    # Oceania
    ("au", "queensland duckling"): ("duck", ("duck",), 1 << 1, 1 << 1, 0),
    ("au", "moreton bay bugs"): ("lobster", ("lobster",), 1 << 20, 1 << 6, 3),
    ("au", "salt and pepper moreton bay bugs"): ("lobster", ("lobster",), 1 << 20, 1 << 6, 3),
    ("au", "moreton bay bugs with oregano"): ("lobster", ("lobster",), 1 << 20, 1 << 6, 3),
    ("au", "kangaroo tail soup"): ("kangaroo", ("kangaroo",), 1 << 10, 1 << 2, 1),
    ("au", "kangaroo steaks"): ("kangaroo", ("kangaroo",), 1 << 10, 1 << 2, 1),
    ("au", "hot kangaroo mince"): ("kangaroo", ("kangaroo",), 1 << 10, 1 << 2, 1),
    ("au", "lajamanu kangaroo tail"): ("kangaroo", ("kangaroo",), 1 << 10, 1 << 2, 1),
    ("au", "aussie kangaroo pie"): ("kangaroo", ("kangaroo",), 1 << 10, 1 << 2, 1),
    ("au", "barbecued kangaroo and macadamia salad"): ("kangaroo", ("kangaroo",), 1 << 10, 1 << 2, 1),
    ("au", "kangaroo bites with mango and pineapple"): ("kangaroo", ("kangaroo",), 1 << 10, 1 << 2, 1),
    # Indian Ocean / Asia
    ("sc", "zourite curry"): ("octopus", ("octopus",), 1 << 25, 1 << 6, 3),
    ("kp", "stir-fried sundae"): ("sausage", ("sausage",), 1 << 8, 1 << 4, 2),
    ("jp", "gunkan sushi"): ("salmon_roe", ("salmon roe",), 1 << 17, 1 << 5, 3),
    ("id", "mince seafood satay"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("cn", "seafood chow mein"): ("seafood_combo", ("shrimp", "white fish"), (1 << 18) | (1 << 17), (1 << 6) | (1 << 5), 3),
    ("pk", "peshawari kababs"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    # Europe / MENA / Africa Fish & Seafood
    ("mt", "lampuki pie"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("es", "pastel de cabracho"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("ee", "estonian fried smelts"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("pt", "stingray stew"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    ("eg", "egyptian renga"): ("herring", ("herring",), 1 << 15, 1 << 5, 3),
    ("fr", "caviar with buckwheat crepes and smoked creme fraiche"): ("caviar", ("caviar",), 1 << 17, 1 << 5, 3),
    ("gr", "taramosalata"): ("caviar", ("caviar",), 1 << 17, 1 << 5, 3),
    ("ru", "potato blini with caviar"): ("caviar", ("caviar",), 1 << 17, 1 << 5, 3),
    ("ru", "cornmeal blini with caviar"): ("caviar", ("caviar",), 1 << 17, 1 << 5, 3),
    ("fr", "escargot with wild mushrooms"): ("snail", ("snail",), 1 << 21, 1 << 6, 3),
    ("us", "geoduck fritters"): ("geoduck", ("geoduck",), 1 << 21, 1 << 6, 3),
    ("us", "pacific rim geoduck carpaccio"): ("geoduck", ("geoduck",), 1 << 21, 1 << 6, 3),
    ("us", "southern california cioppino"): ("seafood_combo", ("shrimp", "white fish"), (1 << 18) | (1 << 17), (1 << 6) | (1 << 5), 3),
    ("bz", "belizean seafood soup"): ("seafood_combo", ("shrimp", "white fish"), (1 << 18) | (1 << 17), (1 << 6) | (1 << 5), 3),
    ("us", "tampa sushi rolls"): ("white_fish", ("white fish",), 1 << 17, 1 << 5, 3),
    # Europe / MENA / Africa / Americas Red Meat, Poultry, Pork, Liver
    ("gr", "soutzoukakia smyrneika"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("gr", "pastitsada"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("ro", "romanian pot roast"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("hr", "croatian dalmatian pot roast"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("gb", "newcastle pot roast"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("at", "viennese pot roast"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("gr", "pot roast pastitsio"): ("beef", ("beef",), 1 << 4, 1 << 2, None),
    ("us", "colorado pot roast"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("tz", "mishkaki"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("ng", "peppered cow leg"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("am", "armenian kufta"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("am", "armenian meat soup with bulgur"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("us", "mini jibarito burgers with fried plantains"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("mx", "red meat chili enchiladas"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("mx", "tijuana meat ball soup"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("mx", "tostadas de pata res"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("iq", "assyrian lula kebab"): ("lamb", ("lamb",), 1 << 6, 1 << 3, 1),
    ("lb", "lebanese meat tarts"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("ae", "emirati raqaq bread with spiced minced meat"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    ("al", "albanian meat with walnuts"): ("beef", ("beef",), 1 << 4, 1 << 2, 1),
    # Liver dishes
    ("it", "venetian calf liver"): ("veal", ("veal",), 1 << 5, 1 << 2, 1),
    ("it", "venetian calf liver and onions"): ("veal", ("veal",), 1 << 5, 1 << 2, 1),
    ("it", "liver and onions venetian style"): ("veal", ("veal",), 1 << 5, 1 << 2, 1),
    ("tr", "turkish liver kebabs"): ("lamb", ("lamb",), 1 << 6, 1 << 3, 1),
    ("eg", "kebda eskandarani (alexandrian liver sandwich)"): ("beef_liver", ("beef liver",), 1 << 4, 1 << 2, 1),
    ("bh", "bahraini style liver"): ("beef_liver", ("beef liver",), 1 << 4, 1 << 2, 1),
    ("mz", "xima with cabbage and fried liver"): ("beef_liver", ("beef liver",), 1 << 4, 1 << 2, 1),
    ("no", "norwegian liver pate"): ("beef_liver", ("beef liver",), 1 << 4, 1 << 2, 1),
    ("hr", "north croatian liver dumplings for soup"): ("beef_liver", ("beef liver",), 1 << 4, 1 << 2, 1),
    ("dk", "danish liver pate"): ("pork", ("pork",), 1 << 8, 1 << 4, 2),
    # Sausage / Pork / Game Bird
    ("us", "boudin kolaches"): ("sausage", ("sausage",), 1 << 8, 1 << 4, 2),
    ("de", "blaue zipfel"): ("sausage", ("sausage",), 1 << 8, 1 << 4, 2),
    ("us", "creamed scrapple"): ("pork", ("pork",), 1 << 8, 1 << 4, 2),
    ("us", "tomato scrapple"): ("pork", ("pork",), 1 << 8, 1 << 4, 2),
    ("eg", "hamam mahshi (stuffed pigeon)"): ("pigeon", ("pigeon",), 1 << 3, 1 << 1, 0),
}

# Tiny blurb polish for Gunkan Sushi (had "bringing together sugar"!)
BLURB_OVERRIDES: dict[tuple[str, str], str] = {
    ("jp", "gunkan sushi"): "Japanese sushi bites pairing seasoned short-grain rice and crisp nori with briny salmon roe.",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="FlavorNet-V15 Round 30 Final Global Protein Sweep & Pure-Veg Chowder")
    parser.add_argument("--apply", action="store_true", help="Write updated atlas.json and dishes.bin")
    args = parser.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)

    dishes = atlas["dishes"]
    ings = atlas["ingredients"]
    c_id_by_idx = [c["id"] for c in atlas["countries"]]
    ing_to_idx = {nm: idx for idx, nm in enumerate(ings)}

    # Validate all vocab keys exist
    for _, (_, canon_list, _, _, _) in EXACT_DISH_RULES.items():
        for cname in canon_list:
            assert cname in ing_to_idx, f"Missing vocab ingredient: {cname}"

    stats: Counter[str] = Counter()

    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        fn = fold_ascii(rec[0])
        key = (cid, fn)

        # Pass 2: Fix last pure-veg chowder
        if key in PURE_VEG_FIXES:
            target_base = PURE_VEG_FIXES[key]
            changed = False
            if rec[5] != 1:
                rec[5] = 1
                changed = True
            if rec[3] != target_base:
                rec[3] = target_base
                changed = True
            if dbin.meat_all[i] != 0 or dbin.meat_title[i] != 0:
                dbin.meat_all[i] = 0
                dbin.meat_title[i] = 0
                changed = True
            if changed:
                stats["P2_pure_veg_fixed"] += 1
            continue

        if rec[9] == 3 or rec[5] == 1:
            continue

        # Pass 1a: Sync existing non-veg vocab ingredients (kangaroo, hake, red caviar, salmon roe, geoduck, pigeon)
        m_add = 0
        p_add = 0
        base_fix = None
        for iid in rec[7]:
            spec = EXISTING_VOCAB_SYNC.get(ings[iid].lower())
            if spec:
                mb, pb, from_bases, to_base = spec
                m_add |= mb
                p_add |= pb
                if to_base is not None and rec[3] in from_bases:
                    base_fix = to_base
        if m_add:
            changed = False
            if (m_add & ~dbin.meat_all[i]) or (p_add & ~dbin.prot_all[i]):
                dbin.meat_all[i] |= m_add
                dbin.prot_all[i] |= p_add
                changed = True
            if base_fix is not None and rec[3] != base_fix:
                rec[3] = base_fix
                stats["P1a_base_fixed"] += 1
                changed = True
            if changed:
                stats["P1a_existing_vocab_synced"] += 1

        # Pass 1b: Exact national-icon backfill
        rule = EXACT_DISH_RULES.get(key)
        if rule is not None:
            lbl, canon_list, mbit, pbit, base_override = rule
            changed = False
            for cname in reversed(canon_list):
                cid_ing = ing_to_idx[cname]
                if cid_ing not in rec[7]:
                    rec[7] = [cid_ing] + rec[7]
                    changed = True
            if (mbit & ~dbin.meat_all[i]) or (mbit & ~dbin.meat_title[i]):
                dbin.meat_all[i] |= mbit
                dbin.meat_title[i] |= mbit
                changed = True
            if (pbit & ~dbin.prot_all[i]) or (pbit & ~dbin.prot_title[i]):
                dbin.prot_all[i] |= pbit
                dbin.prot_title[i] |= pbit
                changed = True
            if base_override is not None and rec[3] != base_override:
                rec[3] = base_override
                stats["P1b_base_fixed"] += 1
                changed = True
            if key in BLURB_OVERRIDES and rec[6] != BLURB_OVERRIDES[key]:
                rec[6] = BLURB_OVERRIDES[key]
                stats["P1b_blurb_polished"] += 1
                changed = True
            if changed:
                stats["P1b_world_icons_backfilled"] += 1
                stats[f"P1b_by_{lbl}"] += 1

    # Recompute exact ingCounts
    new_counts = [0] * len(ings)
    for rec in dishes:
        for idx in rec[7]:
            new_counts[idx] += 1
    if atlas.get("ingCounts") != new_counts:
        atlas["ingCounts"] = new_counts
        stats["ingCounts_synced"] += 1

    # Count remaining meat-base (0..3) veg=0 meat_all==0 (excluding stock/sauce/paste/fat/bouillon/dashi/maldive/lard/dripping)
    stock_words = (
        "stock", "broth", "sauce", "paste", "dashi", "lard", "tallow", "fat",
        "bouillon", "demi", "gravy", "belacan", "worcestershire", "maldive fish",
        "bonito", "katsuobushi", "dried shrimp", "bagoong", "patis", "nuoc mam",
        "gelatin", "rennet", "dripping",
    )
    rem_all = 0
    rem_no_stock = 0
    for i, rec in enumerate(dishes):
        if rec[9] != 3 and rec[5] == 0 and rec[3] in (0, 1, 2, 3) and dbin.meat_all[i] == 0:
            rem_all += 1
            inames = [ings[j] for j in rec[7]]
            if not any(any(sw in x for sw in stock_words) for x in inames):
                rem_no_stock += 1

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== Round 30 ({mode}) ===")
    for k in sorted(stats.keys()):
        if not k.startswith("P1b_by_"):
            print(f"  {k}: {stats[k]}")
    by_p = {k.replace("P1b_by_", ""): v for k, v in stats.items() if k.startswith("P1b_by_")}
    if by_p:
        print(f"  P1b_by_protein: {dict(sorted(by_p.items(), key=lambda x: -x[1]))}")
    print(f"  Remaining meat-base (0..3) veg=0 meat_all==0: total={rem_all}, non-stock={rem_no_stock}")
    print(f"  Total dishes: {len(dishes)} | dbin.n: {dbin.n}")

    if args.apply:
        atlas_path.write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        dishes_path.write_bytes(dbin.to_bytes())
        print("Wrote app/public/model/atlas.json and app/public/model/dishes.bin.")


if __name__ == "__main__":
    main()
