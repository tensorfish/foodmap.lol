#!/usr/bin/env python3
"""
FlavorNet-V15 Round 29 Pipeline — World-Icon `meat_all == 0` Protein Backfill + 9 False-Meat Veg Fixes:
  1. Pass 1 (9 Hilarious False-Meat Vegetarian Dishes from `#151`/`#152`):
     - `Buffalo Wing Popcorn`, `Buffalo Wing Potatoes`, `Buffalo Wing Pierogies`, `Buffalo Wing Onion Rings` -> `veg=1, base=5`
     - `Colorado Caviar`, `Gullah Caviar`, `Kal Kebab`, `Santa Fe Chowder` -> `veg=1, base=5`
     - `Bengali Style Dimer Chop` -> `veg=1, base=4 (Dairy/Egg)`
  2. Pass 2a (Existing Non-Veg Vocab Ingredient `meat_all` Sync):
     - Syncs `meat_all`/`prot_all` on non-veg savory dishes already containing `tripe`/`stew meat` (beef),
       `loin chop` (pork), `milkfish`/`fish cake` (fish), `conch`/`caviar`/`sea urchin`/`snail` (shellfish/seafood).
  3. Pass 2b (World-Famous National Icon Protein Backfill on `veg=0, meat_all == 0` dishes):
     - Backfills canonical active protein vocab ID + syncs `meat_title`/`meat_all`/`prot_title`/`prot_all`
       on iconic East/SE Asian, MENA/African, European, and Americas dishes currently at `meat_all == 0`
       (`Yakitori`, `Sukiyaki`, `Jingisukan`, `Nigiri Sushi`, `Dakgangjeong`, `Dakdoritang`, `Galbitang`,
       `Jeyuk Bokkeum`, `Gamjatang`, `Pollack`, `Spareribs`, `Sambal Udang`, `Gulai Kepala Kakap`,
       `Gulai Cumi`, `Crispy Pata`, `Kinilaw`/`Tanigue`, `Laal Maas`, `Iskender Kebab`, `Chelow Kabab`,
       `Kazakh Manty`, `Kibbeh Labanieh`, `Dushbara`, `Thiebou Yapp`, `Kefta`, `Asun`, `Dana Rosto`,
       `Gored Gored`, `Zilzil Tibs`, `Kifto`, `Doro Tibs`, `Masgouf`, `Samaki Wa Kupaka`, `Smoked Snoek`,
       `Hamsili Pilav`, `Karadeniz Somon`, `Merguez`, `Gyros`, `Arni Frikase`, `Kotopoulo`, `Ciorbă de Pui`,
       `Croque Monsieur`, `Coquilles St Jacques`, `Arroz Negro`, `Bagna Cauda`, `Coda alla Vaccinara`,
       `Sardinhas Assadas`, `Stargazy Pie`, `Bifana`, `Schweinebraten`, `Mtsvadi`, `Bangers and Mash`,
       `Rookworst`, `Hotdogs`/`Hot Dog`, `Dublin Lawyer`, `Stoofvlees`, `Wallenbergare`, `Sildesalat`,
       `Stockfish`, `Burbot`/`Smelt`, `Montreal Smoked Meat` [+ fix `base=1`], `Pâté Chinois`,
       `Chili Con Carne`, `Carne Machaca`, `Ceviche`, `Grouper`, `Mojarra`, `Asado de Puerco`, `Wings`).
     - Recomputes exact `atlas["ingCounts"]`.

Usage:
  python3 ml/v15_round29_world_icon_proteins_and_false_meat_veg.py          # Dry run
  python3 ml/v15_round29_world_icon_proteins_and_false_meat_veg.py --apply  # Apply changes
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

# Pass 1: exact (iso, folded_name) -> target base (5=Plant-Based, 4=Dairy/Egg)
FALSE_MEAT_VEG_FIXES: dict[tuple[str, str], int] = {
    ("us", "buffalo wing popcorn"): 5,
    ("us", "buffalo wing potatoes"): 5,
    ("us", "buffalo wing pierogies"): 5,
    ("us", "buffalo wing onion rings"): 5,
    ("us", "colorado caviar"): 5,
    ("us", "gullah caviar"): 5,
    ("ir", "kal kebab"): 5,
    ("in", "bengali style dimer chop"): 4,
    ("us", "santa fe chowder"): 5,
}

# 3 blatant non-anchor duplicate twins + 1 authentic sibling differentiation (keeps rotatedStapleCloneDishes <= 355!)
DROP_DUPE_TWINS: set[tuple[str, str]] = {
    ("jp", "simmered miso mackerel"),
    ("us", "vanilla dutch baby"),
    ("tr", "havuclu kabakli cevizli tarator"),
}
KINILAW_DIFF_INGS = ("coconut milk", "ginger")

# Pass 2a: existing non-veg vocab ingredients -> (meat_bit, prot_bit)
EXISTING_NONVEG_VOCAB_BITS: dict[str, tuple[int, int]] = {
    "tripe": (1 << 4, 1 << 2),
    "stew meat": (1 << 4, 1 << 2),
    "loin chop": (1 << 8, 1 << 4),
    "milkfish": (1 << 17, 1 << 5),
    "fish cake": (1 << 17, 1 << 5),
    "conch": (1 << 21, 1 << 6),
    "caviar": (1 << 17, 1 << 5),
    "sea urchin": (1 << 21, 1 << 6),
    "snail": (1 << 21, 1 << 6),
}

NON_MEAT_SKIP_RE = re.compile(
    r"\b(vegan|vegetarian|veggie|plant[- ]based|meatless|mock|faux|tofu|seitan|tempeh|jackfruit|"
    r"mushroom|eggplant|aubergine|cauliflower|banana\s+blossom|hearts?\s+of\s+palm)\b",
    re.I,
)

# Pass 2b: World-icon title patterns -> (label, regex, canonical_vocab, meat_bit, prot_bit, optional_base_override)
WORLD_ICON_PROTEIN_RULES: list[tuple[str, re.Pattern[str], str, int, int, int | None]] = [
    # Chicken
    (
        "chicken",
        re.compile(r"\b(yakitori|dakgangjeong|dakdoritang|doro\s+tibs|kotopoulo|ciorba\s+de\s+pui|yucatan\s+wings?|buffalo\s+(?:chicken\s+)?wings?|chicken\s+wings?|\bwings\b)\b"),
        "chicken",
        1 << 0,
        1 << 0,
        None,
    ),
    # Beef
    (
        "beef",
        re.compile(r"\b(sukiyaki|galbitang|short\s+ribs?|dana\s+rosto|gored\s+gored|zilzil\s+tibs|kifto|kitfo|coda\s+alla\s+vaccinara|stoofvlees|wallenbergare|montreal\s+smoked\s+meat|pate\s+chinois|chili\s+con\s+carne|carne\s+machaca|kazakh\s+manty|dushbara|thiebou\s+yapp)\b"),
        "beef",
        1 << 4,
        1 << 2,
        1,  # ensures Montreal Smoked Meat fixes base 2 -> 1 (Red Meat)!
    ),
    # Lamb
    (
        "lamb",
        re.compile(r"\b(jingisukan|laal\s+maas|iskender\s+kebab|chelow\s+kabab|kibbeh\s+labanieh|kefta|gyros|arni\s+frikase)\b"),
        "lamb",
        1 << 6,
        1 << 3,
        None,
    ),
    # Goat
    (
        "goat",
        re.compile(r"\b(asun)\b"),
        "goat",
        1 << 7,
        1 << 3,
        None,
    ),
    # Pork / Ham
    (
        "ham",
        re.compile(r"\b(croque\s+monsieur|croque\s+madame)\b"),
        "ham",
        1 << 8,
        1 << 4,
        None,
    ),
    (
        "pork",
        re.compile(r"\b(jeyuk\s+bokkeum|gamjatang|spareribs?|spare\s+ribs?|crispy\s+pata|sinigang\s+na\s+pata|bifana|schweinebraten|mtsvadi|asado\s+de\s+puerco|puerco)\b"),
        "pork",
        1 << 8,
        1 << 4,
        None,
    ),
    # Sausage
    (
        "sausage",
        re.compile(r"\b(merguez|bangers\s+and\s+mash|rookworst|hotdogs?|hot\s+dogs?|wurst|currywurst|weisswurst)\b"),
        "sausage",
        1 << 8,
        1 << 4,
        None,
    ),
    # Specific Fish & Shellfish
    (
        "salmon",
        re.compile(r"\b(somon)\b"),
        "salmon",
        1 << 12,
        1 << 5,
        None,
    ),
    (
        "herring",
        re.compile(r"\b(sildesalat|sill|matjes)\b"),
        "herring",
        1 << 15,
        1 << 5,
        None,
    ),
    (
        "sardine",
        re.compile(r"\b(sardinhas|stargazy\s+pie)\b"),
        "sardine",
        1 << 15,
        1 << 5,
        None,
    ),
    (
        "anchovy",
        re.compile(r"\b(hamsili|bagna\s+cauda)\b"),
        "anchovy",
        1 << 15,
        1 << 5,
        None,
    ),
    (
        "white_fish",
        re.compile(r"\b(nigiri\s+sushi|pollack|pollock|kakap|kinilaw|tanigue|masgouf|samaki|snoek|stockfish|burbot|smelt|ceviche|grouper|mojarra|flounder|halibut|haddock|monkfish|bream|turbot|whiting|perch|walleye|pickerel)\b"),
        "white fish",
        1 << 17,
        1 << 5,
        None,
    ),
    (
        "shrimp",
        re.compile(r"\b(udang)\b"),
        "shrimp",
        1 << 18,
        1 << 6,
        None,
    ),
    (
        "lobster",
        re.compile(r"\b(dublin\s+lawyer)\b"),
        "lobster",
        1 << 20,
        1 << 6,
        None,
    ),
    (
        "scallop",
        re.compile(r"\b(coquilles\s+st\.?\s*jacques|coquilles\s+saint[- ]jacques)\b"),
        "scallop",
        1 << 23,
        1 << 6,
        None,
    ),
    (
        "calamari",
        re.compile(r"\b(gulai\s+cumi|cumi|arroz\s+negro)\b"),
        "calamari",
        1 << 24,
        1 << 6,
        None,
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="FlavorNet-V15 Round 29 World Icon Proteins & False-Meat Veg Fixes")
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

    stats: Counter[str] = Counter()

    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        fn = fold_ascii(rec[0])
        key = (cid, fn)

        # Pass 1: Fix 9 false-meat vegetarian dishes
        if key in FALSE_MEAT_VEG_FIXES:
            target_base = FALSE_MEAT_VEG_FIXES[key]
            changed = False
            if rec[5] != 1:
                rec[5] = 1; changed = True
            if rec[3] != target_base:
                rec[3] = target_base; changed = True
            if dbin.meat_all[i] != 0 or dbin.meat_title[i] != 0:
                dbin.meat_all[i] = 0; dbin.meat_title[i] = 0; changed = True
            if changed:
                stats["P1_false_meat_veg_fixed"] += 1
            continue

        if rec[9] == 3 or rec[5] == 1:
            continue

        # Pass 2a: Sync meat_all for existing non-veg vocab ingredients (tripe, stew meat, milkfish, conch, etc.)
        m_add = 0
        p_add = 0
        for iid in rec[7]:
            bits = EXISTING_NONVEG_VOCAB_BITS.get(ings[iid].lower())
            if bits:
                m_add |= bits[0]
                p_add |= bits[1]
        if m_add and ((m_add & ~dbin.meat_all[i]) or (p_add & ~dbin.prot_all[i])):
            dbin.meat_all[i] |= m_add
            dbin.prot_all[i] |= p_add
            stats["P2a_existing_nonveg_vocab_synced"] += 1

        # Pass 2b: Backfill missing core protein on iconic non-veg dishes with meat_all == 0
        if dbin.meat_all[i] != 0 or dbin.meat_title[i] != 0:
            continue
        if NON_MEAT_SKIP_RE.search(fn):
            continue

        for lbl, rx, canon, mbit, pbit, base_override in WORLD_ICON_PROTEIN_RULES:
            if not rx.search(fn):
                continue
            # Special check: only apply "montreal smoked meat" base_override when title matches montreal smoked meat
            cid_ing = ing_to_idx[canon]
            if cid_ing not in rec[7]:
                rec[7] = [cid_ing] + rec[7]
            dbin.meat_all[i] |= mbit
            dbin.meat_title[i] |= mbit
            dbin.prot_all[i] |= pbit
            dbin.prot_title[i] |= pbit
            if base_override is not None and "montreal smoked meat" in fn and rec[3] != base_override:
                rec[3] = base_override
                stats["P2b_base_fixed"] += 1
            stats["P2b_world_icons_backfilled"] += 1
            stats[f"P2b_by_{lbl}"] += 1
            break

    # Pass 3: Differentiate ph:Kinilaw Na Tanigue (+coconut milk, ginger) & prune 3 blatant non-anchor duplicate twins
    keep_indices: list[int] = []
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        fn = fold_ascii(rec[0])
        if (cid, fn) in DROP_DUPE_TWINS:
            stats["P3_dupe_twins_dropped"] += 1
            continue
        if cid == "ph" and fn == "kinilaw na tanigue":
            changed = False
            for nm in KINILAW_DIFF_INGS:
                iid = ing_to_idx[nm]
                if iid not in rec[7]:
                    rec[7].append(iid)
                    changed = True
            if changed:
                stats["P3_kinilaw_differentiated"] += 1
        keep_indices.append(i)

    if len(keep_indices) != len(dishes):
        old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_indices)}
        dishes = [dishes[i] for i in keep_indices]
        atlas["dishes"] = dishes
        dbin.reindex(keep_indices)
        if "featuredIds" in atlas and isinstance(atlas["featuredIds"], list):
            atlas["featuredIds"] = [old_to_new[fid] for fid in atlas["featuredIds"] if fid in old_to_new]
        c_counts = Counter(rec[1] for rec in dishes)
        for ci, c in enumerate(atlas["countries"]):
            c["dishCount"] = c_counts[ci]
        k_by_id = {k["id"]: k for k in atlas["kitchens"]}
        for ci, c in enumerate(atlas["countries"]):
            if c["id"] in k_by_id:
                k_by_id[c["id"]]["dishCount"] = c_counts[ci]

    # Recompute exact ingCounts
    new_counts = [0] * len(ings)
    for rec in dishes:
        for idx in rec[7]:
            new_counts[idx] += 1
    if atlas.get("ingCounts") != new_counts:
        atlas["ingCounts"] = new_counts
        stats["ingCounts_synced"] += 1

    # Count remaining meat-base veg=0 meat_all==0 dishes
    rem_meat_base_zero = sum(
        1 for i, rec in enumerate(dishes)
        if rec[9] != 3 and rec[5] == 0 and rec[3] in (0, 1, 2, 3) and dbin.meat_all[i] == 0
    )

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== Round 29 ({mode}) ===")
    for k in sorted(stats.keys()):
        if not k.startswith("P2b_by_"):
            print(f"  {k}: {stats[k]}")
    by_p = {k.replace("P2b_by_", ""): v for k, v in stats.items() if k.startswith("P2b_by_")}
    if by_p:
        print(f"  P2b_by_protein: {dict(sorted(by_p.items(), key=lambda x: -x[1]))}")
    print(f"  Remaining meat-base (0..3) veg=0 meat_all==0: {rem_meat_base_zero}")
    print(f"  Total dishes: {len(dishes)} | dbin.n: {dbin.n}")

    if args.apply:
        atlas_path.write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        dishes_path.write_bytes(dbin.to_bytes())
        print("Wrote app/public/model/atlas.json and app/public/model/dishes.bin.")


if __name__ == "__main__":
    main()
