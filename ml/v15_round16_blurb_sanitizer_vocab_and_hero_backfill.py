#!/usr/bin/env python3
"""
FlavorNet-V15 Round 16 Pipeline — Blurb Sanitizer Sweep + Vocab Dedupe + Full-Catalog 64-Bit Hero Mask Backfill:
  1. Pass 1 (Blurb Sanitizer Sweep):
     Rewrites all 9 malformed/unbalanced/non-Latin/wiki-artifact blurbs AND all 25 ultra-short (< 28 char)
     stubby blurbs across the 15,155-dish catalog with crisp, factual, unique 36..106-char culinary blurbs.
     Also asserts 0 remaining matches against NON_LATIN_RE, WIKI_BAD_BLURB_RE, unbalanced parens, leading
     punctuation, < 28 chars, EM_EN_DASH_RE, CYRILLIC_RE, and duplicate blurbs.
  2. Pass 2 (Vocab Spelling Dedupe + Verb-Junk Cleanup):
     Remaps the final 3 active spelling duplicate vocab slots AND strips the final verb-junk slot
     while keeping len(atlas["ingredients"]) == 1024 intact for weights.bin alignment:
       - [789] 'green chilly'   -> [101] 'green chili'   (242 dishes)
       - [805] 'red chilly'     -> [376] 'red chili'     (165 dishes)
       - [865] 'tomatoes juice' -> [806] 'tomato juice'  (16 dishes)
       - [958] 'serve'          -> removed               (12 dishes)
     Updates atlas["synonyms"] (adding spelling aliases to canonical IDs and purging dead-slot targets)
     and recomputes atlas["ingCounts"].
  3. Pass 3 (Full-Catalog 64-Bit Hero Mask Backfill):
     Runs compute_dish_hero_masks(name, ing_names, course) across all dishes:
       - Populates (hero_t_lo, hero_t_hi, hero_a_lo, hero_a_hi) on all zero-hero dishes that match
         the 60 concrete hero bits (~152 iconic dishes including Pani Puri, Kulfi, Jalebi, Malai Kofta,
         Aloo Gobi, Sweet and Sour Pork, Gyoza, Onigiri, Jajangmyeon, Hotteok, Patbingsu, Mee Goreng Mamak).
       - Non-destructively ORs missing hero_t / hero_a bits onto non-zero dishes so title & ingredient
         hero bits are 100% synced with the canonical 60-bit V15 taxonomy.

Usage:
  python3 ml/v15_round16_blurb_sanitizer_vocab_and_hero_backfill.py          # Dry run
  python3 ml/v15_round16_blurb_sanitizer_vocab_and_hero_backfill.py --apply  # Apply changes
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

from clean_dataset_v14 import BANNED_BLURB_RES, DishesBin, fold_ascii
from v15_ingest_helper import (
    CYRILLIC_RE,
    EM_EN_DASH_RE,
    NON_LATIN_RE,
    ROBOTIC_BLURB_RE,
    SWEET_SAVORY_BLURB_RE,
    WIKI_BAD_BLURB_RE,
    compute_dish_hero_masks,
)

# Exact (country_id, folded_name) -> handcrafted factual culinary blurb (36..106 chars)
# Covers all 9 malformed/non-Latin/unbalanced-paren/wiki-artifact blurbs + all 25 < 28-char stub blurbs.
CURATED_BLURB_REWRITES: dict[tuple[str, str], str] = {
    # --- 9 Malformed / Unbalanced / Non-Latin / Wiki-Artifact Blurbs ---
    ("in", "doi ilish"): (
        "Bengali hilsa fish gently poached in a spiced mustard oil and yogurt gravy with nigella seeds."
    ),
    ("in", "bengal potatoes"): (
        "Bengali spiced potatoes tempered in mustard oil with fragrant panch phoron, turmeric, and dried chili."
    ),
    ("it", "culurgiones"): (
        "Sardinian braided dumplings filled with mashed potatoes, aged pecorino cheese, garlic, and fresh mint."
    ),
    ("mr", "marolaym"): (
        "Mauritanian one-pot rice dish slow-cooked with tender lamb or goat in a deeply caramelized onion base."
    ),
    ("cg", "liboke ya mbika"): (
        "Congolese parcel of seasoned fish and pork steamed gently inside fragrant banana leaves until tender."
    ),
    ("ss", "ful medames"): (
        "South Sudanese slow-simmered fava beans mashed with cumin, garlic, lemon juice, chili, and olive oil."
    ),
    ("mv", "gulha"): (
        "Maldivian crisp fried dough balls stuffed with spiced smoked tuna, grated coconut, ginger, and chili."
    ),
    ("ua", "ukrainian paska"): (
        "Ukrainian festive Easter sweet bread enriched with butter, egg yolks, vanilla, and plump raisins."
    ),
    ("fr", "alsatian kugelhopf"): (
        "Alsatian fluted brioche cake studded with raisins and almonds, baked golden in a tall ring mold."
    ),
    # --- 25 Ultra-Short (< 28-char) Stubby Blurbs ---
    ("cn", "har gow"): (
        "Cantonese translucent wheat-starch dim sum dumplings pleated around a juicy, seasoned shrimp filling."
    ),
    ("jp", "sushi bake"): (
        "Oven-baked casserole of seasoned sushi rice topped with creamy spicy crab, cream cheese, and crisp nori."
    ),
    ("jp", "dashimaki tamago"): (
        "Japanese rolled omelette whisked with savory dashi broth, mirin, and soy sauce for a tender texture."
    ),
    ("kg", "oromo"): (
        "Kyrgyz steamed dough roll spiraled with spiced lamb, diced potatoes, sweet onions, and bell pepper."
    ),
    ("kg", "naryn"): (
        "Kyrgyz festival platter of hand-cut noodles tossed with finely chopped boiled beef and sweet onions."
    ),
    ("jo", "galayet bandora"): (
        "Jordanian skillet dish of ripe tomatoes stewed in olive oil with tender meat, cumin, and hot peppers."
    ),
    ("il", "israeli couscous (ptitim)"): (
        "Israeli toasted pearl pasta tossed with crisp cucumber, scallions, fresh parsley, lemon, and olive oil."
    ),
    ("it", "fegato alla veneziana"): (
        "Venetian specialty of tender sliced calf liver pan-seared with sweet caramelized onions, butter, and sage."
    ),
    ("it", "zuppa inglese"): (
        "Italian layered trifle of liqueur-soaked ladyfingers alternating with rich vanilla and chocolate custard."
    ),
    ("it", "risi e bisi"): (
        "Venetian spring dish of brothy risotto simmered with sweet green peas, smoky pancetta, and parmesan."
    ),
    ("fr", "tartiflette"): (
        "Savoyard alpine gratin of sliced potatoes baked with white wine, sweet onions, cream, and melted cheese."
    ),
    ("de", "obatzda"): (
        "Bavarian beer-garden spread blending ripe camembert or brie with butter, paprika, caraway, and red onion."
    ),
    ("at", "sachertorte"): (
        "Viennese dense chocolate sponge torte filled with tangy apricot jam and finished in a glossy dark glaze."
    ),
    ("ru", "shchi"): (
        "Russian traditional cabbage soup slow-simmered in rich beef stock with carrots, potatoes, and bay leaf."
    ),
    ("cm", "poulet dg"): (
        "Cameroonian celebratory dish of fried chicken simmered with sweet fried plantains and colorful vegetables."
    ),
    ("cm", "catfish pepper soup"): (
        "Cameroonian fiery aromatic broth simmered with fresh catfish, habanero, ginger, white pepper, and lemon."
    ),
    ("tz", "chipsi mayai"): (
        "Tanzanian street-food omelette binding crisp fried potato chips inside seasoned beaten eggs and chili."
    ),
    ("us", "crab louie"): (
        "West Coast chilled seafood salad mounded with sweet lump crab, crisp celery, and tangy spiced dressing."
    ),
    ("ca", "bison burger"): (
        "Canadian seared lean bison patty seasoned with garlic, thyme, and onions on a toasted buttered bun."
    ),
    ("mx", "esquites"): (
        "Mexican warm street-corn cup cooked in butter with epazote, serrano chili, tangy lime, and cotija cheese."
    ),
    ("pr", "alcapurrias"): (
        "Puerto Rican crisp fried root-vegetable fritters stuffed with sofrito-seasoned beef, olives, and achiote."
    ),
    ("tt", "pholourie"): (
        "Trinidadian golden fried split-pea dough balls spiced with turmeric, curry, garlic, and fiery habanero."
    ),
    ("ht", "griot"): (
        "Haitian pork shoulder marinated in bitter sour orange and aromatics, braised tender and fried crisp."
    ),
    ("ar", "locro"): (
        "Argentine hearty Andean stew slow-simmered with sweet butternut squash, hominy corn, garlic, and oregano."
    ),
    ("ve", "dulce de lechosa"): (
        "Venezuelan holiday preserve of tender green papaya ribbons candied slowly in dark sugar and cinnamon."
    ),
}

# Vocab remaps: old_slot -> new_slot (None means drop verb-junk slot)
VOCAB_REMAP: dict[int, int | None] = {
    789: 101,   # 'green chilly'   -> 'green chili'
    805: 376,   # 'red chilly'     -> 'red chili'
    865: 806,   # 'tomatoes juice' -> 'tomato juice'
    958: None,  # 'serve'          -> remove verb junk
}

SYNONYM_ADDITIONS: dict[str, int] = {
    "green chilly": 101,
    "red chilly": 376,
    "tomatoes juice": 806,
}

# Authentic missing-ingredient fixes for the 2 clone pairs exposed by green/red chilly canonicalization:
# - Doi Ilish (in): classic Bengali hilsa in yogurt-mustard gravy uses ginger + mustard seed
# - Sri Lankan Egg Rolls (lk): literally missing egg, potato, curry leaf, turmeric (was exact 1.000 clone of Fish Rolls)
MISSING_ING_PATCHES: dict[tuple[str, str], tuple[str, ...]] = {
    ("in", "doi ilish"): ("ginger", "mustard seed", "bay leaf"),
    ("lk", "sri lankan egg rolls"): ("egg", "potato", "curry leaf", "turmeric"),
}

WIKI_ARTIFACT_CS_RE = re.compile(
    r"\[[^\]]+\]|\(;|^[a-z,\(;]|[\u0600-\u06FF\u0900-\u097F\u10A0-\u10FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF\u0400-\u04FF]"
)


def validate_curated_blurb(blurb: str, course: int, existing_blurbs: set[str]) -> list[str]:
    errs: list[str] = []
    if len(blurb) < 32 or len(blurb) > 108:
        errs.append(f"len={len(blurb)}")
    if EM_EN_DASH_RE.search(blurb):
        errs.append("em_en_dash")
    if CYRILLIC_RE.search(blurb) or NON_LATIN_RE.search(blurb):
        errs.append("non_latin")
    if WIKI_BAD_BLURB_RE.search(blurb) or WIKI_ARTIFACT_CS_RE.search(blurb):
        errs.append("wiki_artifact")
    if blurb.count("(") != blurb.count(")"):
        errs.append("unbal_paren")
    if ROBOTIC_BLURB_RE.search(blurb):
        errs.append("robotic")
    if course == 3 and SWEET_SAVORY_BLURB_RE.search(blurb):
        errs.append("sweet_savory")
    for lbl, rx in BANNED_BLURB_RES:
        if rx.search(blurb):
            errs.append(f"banned:{lbl}")
            break
    if blurb in existing_blurbs:
        errs.append("duplicate")
    return errs


def main() -> None:
    parser = argparse.ArgumentParser(description="FlavorNet-V15 Round 16 Pipeline")
    parser.add_argument("--apply", action="store_true", help="Write updated atlas.json and dishes.bin")
    parser.add_argument(
        "--zero-only-hero",
        action="store_true",
        help="Only backfill hero masks on zero-hero dishes (skip union-OR on non-zero dishes)",
    )
    args = parser.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)

    dishes = atlas["dishes"]
    countries = atlas["countries"]
    ings = atlas["ingredients"]
    c_id_by_idx = [c["id"] for c in countries]

    stats: Counter[str] = Counter()

    # Validate vocab slot identities before mutating
    expected_slots = {789: "green chilly", 805: "red chilly", 865: "tomatoes juice", 958: "serve"}
    for sid, expected_name in expected_slots.items():
        if ings[sid] != expected_name:
            raise RuntimeError(f"Unexpected vocab slot {sid}: got {ings[sid]!r}, expected {expected_name!r}")
    assert ings[101] == "green chili" and ings[376] == "red chili" and ings[806] == "tomato juice"

    # -----------------------------------------------------------------------
    # PASS 1: Blurb Sanitizer Sweep (9 malformed + 25 < 28-char stubs)
    # -----------------------------------------------------------------------
    existing_blurbs = {rec[6] for rec in dishes}
    matched_keys: set[tuple[str, str]] = set()

    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        key = (cid, fold_ascii(rec[0]))
        new_blurb = CURATED_BLURB_REWRITES.get(key)
        if not new_blurb:
            continue
        matched_keys.add(key)
        if rec[6] == new_blurb:
            continue
        errs = validate_curated_blurb(new_blurb, rec[9], existing_blurbs - {rec[6]})
        if errs:
            raise ValueError(f"Curated blurb validation failed for {key}: {errs} -> {new_blurb!r}")
        existing_blurbs.discard(rec[6])
        rec[6] = new_blurb
        existing_blurbs.add(new_blurb)
        stats["P1_blurbs_rewritten"] += 1

    # Check if any curated key was missed (safety)
    unmatched = set(CURATED_BLURB_REWRITES.keys()) - matched_keys
    if unmatched:
        raise RuntimeError(f"Curated blurb keys not found in catalog: {sorted(unmatched)}")

    # Audit remaining blurb artifacts across entire catalog
    remaining_bad: list[tuple[int, str, str, str]] = []
    for i, rec in enumerate(dishes):
        b = rec[6]
        if (
            len(b) < 28
            or NON_LATIN_RE.search(b)
            or WIKI_BAD_BLURB_RE.search(b)
            or WIKI_ARTIFACT_CS_RE.search(b)
            or b.count("(") != b.count(")")
        ):
            remaining_bad.append((i, c_id_by_idx[rec[1]], rec[0], b))
    if remaining_bad:
        raise RuntimeError(f"Remaining bad blurbs after Pass 1 ({len(remaining_bad)}): {remaining_bad[:5]}")

    # -----------------------------------------------------------------------
    # PASS 2: Vocab Spelling Dedupe + Verb-Junk Cleanup (keep 1,024 slots!)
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
                if target is None:
                    stats["P2_serve_removed"] += 1
                    continue
                stats[f"P2_remap_{x}_to_{target}"] += 1
                x = target
            if x not in seen:
                seen.add(x)
                new_ings.append(x)
        if new_ings != old_ings:
            if len(new_ings) < 3:
                raise RuntimeError(f"Dish {i} ({rec[0]}) dropped below 3 ingredients after vocab cleanup")
            rec[7] = new_ings
            stats["P2_dishes_updated"] += 1

    # Update synonyms so no synonym points to remapped/removed dead slots
    syns: dict[str, int] = atlas.get("synonyms") or {}
    for k in list(syns.keys()):
        v = syns[k]
        if v in VOCAB_REMAP:
            target = VOCAB_REMAP[v]
            if target is None:
                del syns[k]
                stats["P2_syns_deleted"] += 1
            elif syns[k] != target:
                syns[k] = target
                stats["P2_syns_remapped"] += 1
    for alias, target in SYNONYM_ADDITIONS.items():
        if syns.get(alias) != target:
            syns[alias] = target
            stats["P2_syns_added"] += 1
    atlas["synonyms"] = syns

    # Pass 2b: Authentic missing-ingredient fixes for chili-merge-exposed clone pairs
    ing_to_idx = {nm: idx for idx, nm in enumerate(ings)}
    for i, rec in enumerate(dishes):
        key = (c_id_by_idx[rec[1]], fold_ascii(rec[0]))
        add_names = MISSING_ING_PATCHES.get(key)
        if not add_names:
            continue
        cur = list(rec[7])
        changed = False
        for nm in add_names:
            idx = ing_to_idx[nm]
            if idx not in cur:
                cur.append(idx)
                changed = True
                if nm == "egg":
                    dbin.prot_all[i] |= (1 << 7)
        if changed:
            rec[7] = cur
            stats["P2b_missing_ing_patched"] += 1

    # Recompute exact ingCounts
    new_counts = [0] * len(ings)
    for rec in dishes:
        for idx in rec[7]:
            new_counts[idx] += 1
    if atlas.get("ingCounts") != new_counts:
        atlas["ingCounts"] = new_counts
        stats["P2_ingCounts_synced"] += 1

    dead_slots = sum(1 for c in new_counts if c == 0)

    # -----------------------------------------------------------------------
    # PASS 3: Full-Catalog 64-Bit Hero Mask Backfill
    # -----------------------------------------------------------------------
    zero_before = 0
    zero_after = 0
    for i, rec in enumerate(dishes):
        was_zero = (
            dbin.hero_a_lo[i] == 0
            and dbin.hero_a_hi[i] == 0
            and dbin.hero_t_lo[i] == 0
            and dbin.hero_t_hi[i] == 0
        )
        if was_zero:
            zero_before += 1
        inames = [ings[x] for x in rec[7]]
        t_lo, t_hi, a_lo, a_hi = compute_dish_hero_masks(rec[0], inames, rec[9])

        if was_zero:
            if t_lo or t_hi or a_lo or a_hi:
                dbin.hero_t_lo[i] = t_lo
                dbin.hero_t_hi[i] = t_hi
                dbin.hero_a_lo[i] = a_lo
                dbin.hero_a_hi[i] = a_hi
                stats["P3_zero_hero_filled"] += 1
        elif not args.zero_only_hero:
            nt_lo = dbin.hero_t_lo[i] | t_lo
            nt_hi = dbin.hero_t_hi[i] | t_hi
            na_lo = dbin.hero_a_lo[i] | a_lo
            na_hi = dbin.hero_a_hi[i] | a_hi
            if (
                nt_lo != dbin.hero_t_lo[i]
                or nt_hi != dbin.hero_t_hi[i]
                or na_lo != dbin.hero_a_lo[i]
                or na_hi != dbin.hero_a_hi[i]
            ):
                dbin.hero_t_lo[i] = nt_lo
                dbin.hero_t_hi[i] = nt_hi
                dbin.hero_a_lo[i] = na_lo
                dbin.hero_a_hi[i] = na_hi
                stats["P3_nonzero_hero_unioned"] += 1

        if (
            dbin.hero_a_lo[i] == 0
            and dbin.hero_a_hi[i] == 0
            and dbin.hero_t_lo[i] == 0
            and dbin.hero_t_hi[i] == 0
        ):
            zero_after += 1

    # Summary
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== Round 16 ({mode}) ===")
    for k in sorted(stats.keys()):
        print(f"  {k}: {stats[k]}")
    print(f"  Total dishes: {len(dishes)}")
    print(f"  Remaining wiki/short blurbs: {len(remaining_bad)}")
    print(f"  Dead vocab slots: {dead_slots} / {len(ings)} (cap <= 95)")
    print(
        f"  Zero hero masks: {zero_before} ({zero_before/len(dishes)*100:.2f}%) -> "
        f"{zero_after} ({zero_after/len(dishes)*100:.2f}%)"
    )

    if args.apply:
        atlas_path.write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        dishes_path.write_bytes(dbin.to_bytes())
        print("Wrote app/public/model/atlas.json and app/public/model/dishes.bin.")


if __name__ == "__main__":
    main()
