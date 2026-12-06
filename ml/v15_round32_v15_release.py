#!/usr/bin/env python3
"""
FlavorNet-V15 Round 32 Pipeline — Official V15 Release Milestone (`atlas.v = 15`):
  1. Rewrites the final 15 ultra-terse (<32-char) Wikidata-stub Page-1 blurbs across all 213
     countries (2,556 Page-1 slots) into vivid, authentic 65..104-char culinary descriptions:
     - `pk: Chicken Karahi`, `kr: Samgyeopsal`, `il: Israeli Salad`, `fr: Steak Tartare`,
       `es: Patatas Bravas`, `pt: Arroz de Marisco`, `se: Toast Skagen`,
       `hu: Hortobágyi Palacsinta`, `sn: Thiakry`, `ml: Tigadegena`, `et: Gored Gored`,
       `ht: Soup Joumou`, `br: Farofa`, `ad: Trinxat`, `aw: Pan Bati`.
  2. Bumps `atlas["v"] = 15` (official V15 release marker).

Usage:
  python3 ml/v15_round32_v15_release.py          # Dry run
  python3 ml/v15_round32_v15_release.py --apply  # Apply changes
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
MODEL_DIR = ROOT / "app" / "public" / "model"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clean_dataset_v14 import fold_ascii

FINAL_PAGE1_BLURB_UPGRADES: dict[tuple[str, str], str] = {
    ("pk", "chicken karahi"): (
        "Pakistani wok-seared chicken simmered in a fiery tomato, garlic, cumin, and green chili gravy."
    ),
    ("kr", "samgyeopsal"): (
        "Thick-cut Korean pork belly seared over tabletop heat and eaten with garlic, ssamjang, and sesame oil."
    ),
    ("il", "israeli salad"): (
        "Crisp finely diced Israeli salad of fresh cucumber, ripe tomato, onion, parsley, and fragrant zaatar."
    ),
    ("fr", "steak tartare"): (
        "Classic French finely hand-cut raw beef seasoned with capers, shallots, Dijon mustard, herbs, and egg."
    ),
    ("es", "patatas bravas"): (
        "Crisp golden Spanish fried potato cubes served warm under a bold smoky tomato and cayenne pepper sauce."
    ),
    ("pt", "arroz de marisco"): (
        "Brothy Portuguese coastal rice simmered with mixed seafood, ripe tomato, white wine, garlic, and herbs."
    ),
    ("se", "toast skagen"): (
        "Swedish starter of butter-toasted white bread topped with cold shrimp, dill, lemon, and creme fraiche."
    ),
    ("hu", "hortobagyi palacsinta"): (
        "Savory Hungarian crepes stuffed with tender paprika-spiced veal stew and finished with rich sour cream."
    ),
    ("sn", "thiakry"): (
        "Chilled Senegalese dessert folding steamed millet pearls into sweetened yogurt with vanilla and cinnamon."
    ),
    ("ml", "tigadegena"): (
        "Velvety Malian groundnut stew slow-simmered with chicken, roasted peanut butter, sweet potato, and tomato."
    ),
    ("et", "gored gored"): (
        "Traditional Ethiopian dish of raw cubed beef tossed with spiced clarified butter, fiery berbere, and lime."
    ),
    ("ht", "soup joumou"): (
        "Festive Haitian independence soup of pureed squash slow-simmered with beef, cabbage, pasta, herbs, and lime."
    ),
    ("br", "farofa"): (
        "Savory Brazilian toasted cassava flour sauteed in butter with crisp bacon, sweet onion, and fragrant garlic."
    ),
    ("ad", "trinxat"): (
        "Rustic Andorran Pyrenean skillet cake pan-fried from mashed winter cabbage, potato, garlic, and crisp bacon."
    ),
    ("aw", "pan bati"): (
        "Tender golden Aruban griddle flatbread made from cornmeal and wheat flour, served alongside hearty stews."
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="FlavorNet-V15 Round 32 Official V15 Release Milestone")
    parser.add_argument("--apply", action="store_true", help="Write updated atlas.json")
    args = parser.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dishes = atlas["dishes"]
    c_id_by_idx = [c["id"] for c in atlas["countries"]]

    # Verify all blurbs are clean, unique, and within 45..108 chars
    for k, b in FINAL_PAGE1_BLURB_UPGRADES.items():
        assert 45 <= len(b) <= 108, f"Blurb length out of bounds for {k}: {len(b)}"
        assert "—" not in b and "–" not in b, f"Dash found in {k}"

    stats: Counter[str] = Counter()
    for rec in dishes:
        key = (c_id_by_idx[rec[1]], fold_ascii(rec[0]))
        if key in FINAL_PAGE1_BLURB_UPGRADES:
            new_b = FINAL_PAGE1_BLURB_UPGRADES[key]
            if rec[6] != new_b:
                rec[6] = new_b
                stats["P1_page1_stubs_upgraded"] += 1

    if atlas.get("v") != 15:
        atlas["v"] = 15
        stats["P2_atlas_v_bumped_to_15"] += 1

    # Verify remaining <32-char Page-1 stubs
    by_c: dict[int, list[list]] = {}
    for rec in dishes:
        by_c.setdefault(rec[1], []).append(rec)
    rem_short_p1 = sum(1 for arr in by_c.values() for rec in arr[:12] if len(rec[6]) < 32)

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== Round 32 ({mode}) ===")
    for k in sorted(stats.keys()):
        print(f"  {k}: {stats[k]}")
    print(f"  atlas.v: {atlas['v']}")
    print(f"  Remaining Page-1 (<32-char) stubs: {rem_short_p1}")
    print(f"  Total dishes: {len(dishes)}")

    if args.apply:
        atlas_path.write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print("Wrote app/public/model/atlas.json.")


if __name__ == "__main__":
    main()
