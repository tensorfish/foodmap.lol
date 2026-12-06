#!/usr/bin/env python3
"""
FlavorNet-V15 Round 21 Pipeline (Phase-2 Kickoff) — 9 Blurb Polishes + Foreign-Name Title-Protein Backfill + Trained Dead-Vocab Slot Revival:
  1. Pass 1 (9 Tiny R20 Grammar/Wording Polishes from `#118`):
     - Rewrites the 6 `"savory finish of honey/cinnamon"` blurbs (`#1217, #1448, #1679, #8409, #10362, #12084`)
       to `"warm finish of cinnamon"` / `"sweet glaze of honey"` (matching culinary reality!).
     - Fixes `[9026] Benne Wafers` (`"sweet sweet pastry"` -> `"sweet pastry"`), `[12519] Paila Marina`
       (`"a earthenware bowl"` -> `"an earthenware bowl"`), and `[14671] 'Ota 'ika` (`"a Oceanian dish"` -> `"an Oceanian dish"`).
  2. Pass 2 (Foreign-Name & Dish-Name Title-Protein Backfill into `d[7]`):
     - Scans all non-veg savory (`course != 3`, `veg == 0`) dishes for explicit foreign/culinary protein
       terms missing from `d[7]` (`sauerbraten`, `carne guisada/asada/seca/mechada`, `boeuf`, `manzo`,
       `bulgogi`, `galbi`, `rendang`, `steak`, `bistecca`, `brisket`, `pastrami`, `stroganoff`,
       `mortadella`, `pepperoni`, `carnitas`, `cochinita`, `char siu`, `chashu`, `porchetta`,
       `prosciutto`, `jamon`, `bacon`, `pancetta`, `chorizo`, `kielbasa`, `bratwurst`, `salami`,
       `bacalhau`, `bacalao`, `pescado`, `poisson`, `ikan`, `peixe`, `gambas`, `camarones`, `pulpo`,
       `polpo`, `calamares`, `pollo`, `poulet`, `ayam`, `frango`, `tavuk`, `murgh`, `kuzu`, `gosht`,
       `cordero`, `agneau`, `agnello`, `cabrito`, `canard`, `anatra`, `ente`, etc.).
     - Strictly guards against non-meat titles (`vegan/vegetarian/mock/tofu/mushroom/eggplant/potato rendang`)
       AND skips style-ambiguous words (`char siu`, `rogan josh`, `rendang`, `bulgogi`, `birria`,
       `stroganoff`, `feijoada`) whenever the dish ALREADY contains another concrete meat in `d[7]`
       (e.g. `Chicken Rogan Josh`, `Char Siu Chicken`, `Char Siu Beef & Broccoli`).
     - Prepends the canonical active vocab ID into `d[7]`, syncs `meat_all`/`meat_title`/`prot_all`/`prot_title`
       in `dishes.bin`, and recomputes exact `ingCounts`.
  3. Pass 3 (Zero-Risk Revival of 25+ Already-Trained Dead Vocab Slots -> `deadVocabSlots: 95 -> <= 70`):
     - Links authentic, real-ingredient dead slots that ALREADY have trained `weights.bin` embeddings
       to live dishes whose titles (or explicit ingredient-bearing blurbs) literally name them
       (`annatto`, `yellow curry paste`, `meringue`, `pretzel`, `squid ink`, `tater tot`,
       `caramelized onion`, `key lime`, `root vegetable`, `black cabbage`, `fudge`, `passionfruit`,
       `angelica`, `betel`, `ghost pepper`, `sweet mustard`, `tart cherry`, `black rum`, `green herb`,
       `hickory smoke`, `bone marrow`, `dukkah`, `kipper`, `marlin`, `roasted chili`, `sheep cheese`,
       `shortening`, etc.) — NEVER reviving junk/typo/merged/colliding slots (`sale fino`, `pea`,
       `black-eyed pea`, `green chilly`, `serve`, `besan flour`, etc.).
     - Adds canonical synonyms (`achiote -> annatto`, `bhut jolokia -> ghost pepper`, `cavolo nero -> black cabbage`,
       `bryndza -> sheep cheese`, `maracuja -> passionfruit`), preserves `len(atlas["ingredients"]) == 1024`,
       and recomputes exact `atlas["ingCounts"]`.

Usage:
  python3 ml/v15_round21_foreign_proteins_and_vocab_revival.py          # Dry run
  python3 ml/v15_round21_foreign_proteins_and_vocab_revival.py --apply  # Apply changes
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
from v15_ingest_helper import compute_dish_hero_masks

# Concrete meat/seafood vocab set used to prevent adding pork to "Char Siu Chicken" or lamb to "Chicken Rogan Josh"
ALL_CONCRETE_MEATS: set[str] = {
    "beef", "ground beef", "brisket", "oxtail", "beef short rib", "steak", "veal", "roast beef",
    "corned beef", "pastrami", "bison", "venison", "rabbit", "lamb", "mutton", "goat",
    "pork", "ground pork", "pork belly", "pork rib", "pork shoulder", "pork chop", "bacon",
    "ham", "smoked ham", "prosciutto", "pancetta", "chorizo", "sausage", "salami", "kielbasa",
    "bratwurst", "andouille", "chicken", "ground chicken", "chicken wing", "chicken thigh",
    "chicken breast", "chicken liver", "duck", "turkey", "goose", "white fish", "fish",
    "smoked fish", "dried fish", "salmon", "smoked salmon", "tuna", "trout", "mackerel",
    "sardine", "herring", "anchovy", "shrimp", "dried shrimp", "crab", "king crab", "lobster",
    "clam", "mussel", "oyster", "scallop", "calamari", "octopus", "seafood",
}

NON_MEAT_GUARD = re.compile(
    r"\b(vegan|vegetarian|veggie|plant[- ]based|meatless|mock|faux|tofu|seitan|tempeh|"
    r"jackfruit|potato\s+rendang|mushroom\s+stroganoff|mushroom\s+rendang|cauliflower|eggplant|aubergine)\b",
    re.I,
)

# Foreign-name & culinary dish-name protein specs:
# (label, title_regex, canonical_active_vocab, equiv_set, skip_if_any_meat, meat_bit, prot_bit)
FOREIGN_PROTEIN_SPECS: list[tuple[str, re.Pattern[str], str, set[str], bool, int, int]] = [
    # Explicit unambiguous foreign beef terms
    (
        "beef_foreign",
        re.compile(r"\b(sauerbraten|carne\s+(?:guisada|asada|seca|mechada|molida|en\s+su\s+jugo)|boeuf|manzo|bistecca|entrecote|roast\s+beef|brisket|pastrami|corned\s+beef|osso\s?buco|rindfleisch|rinder\w*|gyudon|bresaola|matambre|lomo\s+saltado|picanha|charque|bife|biltong|rabo\s+de\s+toro|bo\s+kho|pho\s+bo)\b"),
        "beef",
        {"beef", "ground beef", "brisket", "oxtail", "beef short rib", "steak", "veal", "roast beef", "corned beef", "pastrami"},
        False,
        1 << 4,
        1 << 2,
    ),
    # Style-default beef terms (skip if dish already has chicken/pork/lamb/etc.)
    (
        "beef_style",
        re.compile(r"\b(bulgogi|galbi|kalbi|rendang|stroganoff|steak(?!\s+sauce))\b"),
        "beef",
        {"beef", "ground beef", "brisket", "oxtail", "beef short rib", "steak", "veal", "roast beef", "corned beef", "pastrami"},
        True,
        1 << 4,
        1 << 2,
    ),
    # Explicit unambiguous foreign/cured pork terms
    (
        "pork_foreign",
        re.compile(r"\b(mortadella|pepperoni|carnitas|cochinita|chashu|porchetta|prosciutto|jamon|bacon|pancetta|panceta|chorizo|kielbasa|bratwurst|andouille|salami|nduja|guanciale|lardon|lechon|sisig|al\s+pastor|samgyeopsal|tonkatsu|schabowy|cerdo|maiale|porc|schwein|baboy|buta|dwaeji|eisbein|schweinshaxe|salsiccia|linguica|\bham\b(?!\s*burger))\b"),
        "pork",
        {"pork", "ground pork", "pork belly", "pork rib", "pork shoulder", "pork chop", "bacon", "ham", "smoked ham", "prosciutto", "pancetta", "chorizo", "sausage", "salami", "lard"},
        False,
        1 << 8,
        1 << 4,
    ),
    # Style-default pork terms (skip if dish already has chicken/beef/etc., e.g. "Char Siu Chicken")
    (
        "pork_style",
        re.compile(r"\b(char\s+siu(?!\s+style)|feijoada)\b"),
        "pork",
        {"pork", "ground pork", "pork belly", "pork rib", "pork shoulder", "pork chop", "bacon", "ham", "smoked ham", "prosciutto", "pancetta", "chorizo", "sausage", "salami", "lard"},
        True,
        1 << 8,
        1 << 4,
    ),
    # Foreign chicken terms
    (
        "chicken_foreign",
        re.compile(r"\b(pollo|poulet|ayam|frango|tavuk|murgh|murg|oyakodon|coq\s+au\s+vin|dapanji|manok|kurczak|huhn|hahnchen|poussin|capon|galinha|gai\s+yang)\b"),
        "chicken",
        {"chicken", "ground chicken", "chicken wing", "chicken thigh", "chicken breast", "chicken liver", "poultry", "hen"},
        False,
        1 << 0,
        1 << 0,
    ),
    # Foreign lamb terms
    (
        "lamb_foreign",
        re.compile(r"\b(kuzu|gosht|cordero|agneau|agnello|abbacchio|lamm|kleftiko|mechoui|yangrou)\b"),
        "lamb",
        {"lamb", "mutton", "goat", "beef"},
        False,
        1 << 6,
        1 << 3,
    ),
    # Style-default lamb terms (skip if Chicken/Beef Rogan Josh or Beef Birria)
    (
        "lamb_style",
        re.compile(r"\b(rogan\s+josh|birria)\b"),
        "lamb",
        {"lamb", "mutton", "goat", "beef"},
        True,
        1 << 6,
        1 << 3,
    ),
    # Foreign goat terms
    (
        "goat_foreign",
        re.compile(r"\b(cabrito|chivo|capretto|isi\s+ewu)\b"),
        "goat",
        {"goat", "lamb", "mutton"},
        False,
        1 << 7,
        1 << 3,
    ),
    # Foreign duck terms
    (
        "duck_foreign",
        re.compile(r"\b(canard|anatra|ente|pato|bebek|kamo|magret|foie\s+gras)\b"),
        "duck",
        {"duck", "duck breast", "duck fat", "foie gras"},
        False,
        1 << 1,
        1 << 1,
    ),
    # Foreign fish terms
    (
        "fish_foreign",
        re.compile(r"\b(bacalhau|bacalao|baccala|pescado|poisson|ikan|peixe|unagi|saba|maguro|gravlax|gravlaks|lox|boquerones|matjes|kipper)\b"),
        "white fish",
        {"white fish", "fish", "smoked fish", "dried fish", "salmon", "smoked salmon", "tuna", "trout", "mackerel", "sardine", "herring", "anchovy"},
        False,
        1 << 17,
        1 << 5,
    ),
    # Foreign shrimp terms
    (
        "shrimp_foreign",
        re.compile(r"\b(gambas|camaron\w*|camarao|crevettes?|ebi|scampi|langoustine)\b"),
        "shrimp",
        {"shrimp", "dried shrimp"},
        False,
        1 << 18,
        1 << 6,
    ),
    # Foreign octopus terms
    (
        "octopus_foreign",
        re.compile(r"\b(pulpo|polpo|tako|nakji)\b"),
        "octopus",
        {"octopus"},
        False,
        1 << 25,
        1 << 6,
    ),
    # Foreign squid/calamari terms
    (
        "calamari_foreign",
        re.compile(r"\b(calamares|sepia|cuttlefish)\b"),
        "calamari",
        {"calamari"},
        False,
        1 << 24,
        1 << 6,
    ),
]

# Pass 3: Safe zero-risk revival of already-trained dead vocab slots (`weights.bin` has trained weights for all 1,024!)
# Format: (slot_id, expected_name, regex, scope: "title" | "both", allowed_countries_or_None, block_regex_or_None)
DEAD_SLOT_REVIVALS: list[tuple[int, str, re.Pattern[str], str, set[str] | None, re.Pattern[str] | None]] = [
    (342, "annatto", re.compile(r"\b(annatto|achiote)\b"), "both", None, None),
    (357, "yellow curry paste", re.compile(r"\byellow curry\b"), "title", {"th", "my", "sg", "id", "kh", "la", "vn", "mm", "us", "gb", "au"}, None),
    (512, "meringue", re.compile(r"\bmeringues?\b"), "both", None, None),
    (518, "pretzel", re.compile(r"\bpretzels?\b"), "title", None, None),
    (602, "squid ink", re.compile(r"\b(squid ink|cuttlefish ink|nero di seppia|arroz negro)\b"), "both", None, None),
    (645, "tater tot", re.compile(r"\btater tots?\b"), "title", None, None),
    (646, "caramelized onion", re.compile(r"\bcaramelized onions?\b"), "both", None, None),
    (653, "key lime", re.compile(r"\bkey limes?\b"), "title", None, None),
    (659, "root vegetable", re.compile(r"\broot vegetables?\b"), "both", None, None),
    (681, "black cabbage", re.compile(r"\b(black cabbage|cavolo nero|lacinato)\b"), "both", None, None),
    (689, "fudge", re.compile(r"\bfudge\b"), "title", None, None),
    (694, "passionfruit", re.compile(r"\b(passion\s?fruits?|maracuja|maracuya|lilikoi)\b"), "both", None, None),
    (701, "angelica", re.compile(r"\bangelica\b"), "title", None, None),
    (705, "betel", re.compile(r"\bbetel\b"), "title", None, None),
    (713, "ghost pepper", re.compile(r"\b(ghost pepper|bhut jolokia)\b"), "both", None, None),
    (723, "sweet mustard", re.compile(r"\bsweet mustard\b"), "both", None, None),
    (725, "tart cherry", re.compile(r"\b(tart cherr(?:y|ies)|sour cherr(?:y|ies)|albaloo|morello|visne)\b"), "title", None, None),
    (728, "black rum", re.compile(r"\b(black rum|dark rum)\b"), "both", None, None),
    (734, "green herb", re.compile(r"\b(green herbs?|fresh herbs?)\b"), "both", None, None),
    (736, "hickory smoke", re.compile(r"\bhickory\b"), "both", None, None),
    (750, "bone marrow", re.compile(r"\bbone marrow\b"), "both", None, None),
    (753, "dukkah", re.compile(r"\bdukkah\b"), "title", None, None),
    (756, "kipper", re.compile(r"\bkippers?\b"), "title", None, None),
    (760, "marlin", re.compile(r"\bmarlin\b"), "title", None, None),
    (768, "roasted chili", re.compile(r"\broasted chil(?:i|ies|e|es)\b"), "both", None, None),
    (771, "sheep cheese", re.compile(r"\b(sheep(?:'s)?(?: milk)? cheese|bryndza|manchego|ossau)\b"), "both", None, None),
    (949, "shortening", re.compile(r"\bshortening\b"), "both", None, None),
]

REVIVAL_SYNONYMS: dict[str, int] = {
    "achiote": 342,
    "bhut jolokia": 713,
    "cavolo nero": 681,
    "bryndza": 771,
    "maracuja": 694,
    "maracuya": 694,
    "sour cherry": 725,
    "dark rum": 728,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="FlavorNet-V15 Round 21 Pipeline")
    parser.add_argument("--apply", action="store_true", help="Write updated atlas.json and dishes.bin")
    args = parser.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)

    dishes = atlas["dishes"]
    countries = atlas["countries"]
    ings = atlas["ingredients"]
    c_id_by_idx = [c["id"] for c in countries]
    ing_to_idx = {nm: idx for idx, nm in enumerate(ings)}

    # Validate dead-slot IDs match expected names
    for sid, expected_nm, *_ in DEAD_SLOT_REVIVALS:
        if ings[sid] != expected_nm:
            raise RuntimeError(f"Slot {sid} expected {expected_nm!r}, got {ings[sid]!r}")

    stats: Counter[str] = Counter()

    # -----------------------------------------------------------------------
    # PASS 1: 9 Tiny R20 Grammar/Wording Polishes from `#118`
    # -----------------------------------------------------------------------
    existing_blurbs = {rec[6] for rec in dishes}
    for i, rec in enumerate(dishes):
        b = rec[6]
        new_b = b
        if "with a savory finish of honey." in new_b:
            new_b = new_b.replace("with a savory finish of honey.", "with a sweet glaze of honey.")
        elif "with a savory finish of cinnamon." in new_b:
            new_b = new_b.replace("with a savory finish of cinnamon.", "with a warm finish of cinnamon.")
        elif "sweet sweet pastry" in new_b:
            new_b = new_b.replace("sweet sweet pastry", "sweet pastry")
        elif "in a earthenware bowl." in new_b:
            new_b = new_b.replace("in a earthenware bowl.", "in an earthenware bowl.")
        elif "is a Oceanian dish" in new_b:
            new_b = new_b.replace("is a Oceanian dish", "is an Oceanian dish")
        if new_b != b and new_b not in existing_blurbs:
            existing_blurbs.discard(b)
            rec[6] = new_b
            existing_blurbs.add(new_b)
            stats["P1_blurb_polishes"] += 1

    # -----------------------------------------------------------------------
    # PASS 2: Foreign-Name & Dish-Name Title-Protein Backfill into `d[7]`
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        if rec[9] == 3 or rec[5] == 1:
            continue
        nf = fold_ascii(rec[0])
        if NON_MEAT_GUARD.search(nf):
            continue
        cur_names = {ings[x].lower() for x in rec[7]}
        has_any_meat = bool(cur_names & ALL_CONCRETE_MEATS)
        to_prepend: list[int] = []

        for lbl, rx, canon, equiv, skip_if_meat, mbit, pbit in FOREIGN_PROTEIN_SPECS:
            if not rx.search(nf):
                continue
            if cur_names & equiv:
                continue
            if skip_if_meat and has_any_meat:
                continue
            cid_ing = ing_to_idx[canon]
            if cid_ing not in rec[7] and cid_ing not in to_prepend:
                to_prepend.append(cid_ing)
                cur_names.add(canon)
                has_any_meat = True
                dbin.meat_all[i] |= mbit
                dbin.meat_title[i] |= mbit
                dbin.prot_all[i] |= pbit
                dbin.prot_title[i] |= pbit
                stats[f"P2_added_{lbl}"] += 1

        if to_prepend:
            rec[7] = to_prepend + rec[7]
            stats["P2_dishes_foreign_protein_synced"] += 1

    # -----------------------------------------------------------------------
    # PASS 3: Zero-Risk Revival of Already-Trained Dead Vocab Slots
    # -----------------------------------------------------------------------
    revived_slot_hits: Counter[str] = Counter()
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        title_f = fold_ascii(rec[0])
        both_f = fold_ascii(rec[0] + " " + rec[6])
        cur_set = set(rec[7])
        added_here = False

        for sid, nm, rx, scope, allowed_cc, block_rx in DEAD_SLOT_REVIVALS:
            if sid in cur_set:
                continue
            if allowed_cc is not None and cid not in allowed_cc:
                continue
            hay = title_f if scope == "title" else both_f
            if block_rx is not None and block_rx.search(hay):
                continue
            if rx.search(hay):
                # Never add animal ingredients (kipper, marlin, bone marrow, squid ink) to vegetarian dishes or desserts
                if sid in (602, 750, 756, 760) and (rec[5] == 1 or rec[9] == 3):
                    continue
                # Never add fudge/meringue/key lime/tart cherry/black rum to savory main unless title explicitly names it
                if sid in (512, 653, 689, 725) and rec[9] != 3 and scope != "title" and not rx.search(title_f):
                    continue
                rec[7].append(sid)
                cur_set.add(sid)
                added_here = True
                revived_slot_hits[f"{sid}:{nm}"] += 1
                stats["P3_vocab_links_added"] += 1

        if added_here:
            stats["P3_dishes_enriched"] += 1
            # Non-destructively union hero masks if new ingredient triggers a concrete hero bit
            t_lo, t_hi, a_lo, a_hi = compute_dish_hero_masks(rec[0], [ings[x] for x in rec[7]], rec[9])
            if dbin.hero_a_lo[i] == 0 and dbin.hero_a_hi[i] == 0 and (t_lo or t_hi or a_lo or a_hi):
                dbin.hero_t_lo[i] |= t_lo
                dbin.hero_t_hi[i] |= t_hi
                dbin.hero_a_lo[i] |= a_lo
                dbin.hero_a_hi[i] |= a_hi
                stats["P3_zero_hero_filled"] += 1

    # Recompute exact ingCounts
    new_counts = [0] * len(ings)
    for rec in dishes:
        for idx in rec[7]:
            new_counts[idx] += 1
    if atlas.get("ingCounts") != new_counts:
        atlas["ingCounts"] = new_counts
        stats["ingCounts_synced"] += 1

    # Add synonyms ONLY for slots that are now active (count > 0)
    syns: dict[str, int] = atlas.get("synonyms") or {}
    for alias, target_id in REVIVAL_SYNONYMS.items():
        if new_counts[target_id] > 0 and syns.get(alias) != target_id:
            syns[alias] = target_id
            stats["P3_syns_added"] += 1
    atlas["synonyms"] = syns

    dead_after = sum(1 for c in new_counts if c == 0)

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== Round 21 ({mode}) ===")
    for k in sorted(stats.keys()):
        if not k.startswith("P2_added_"):
            print(f"  {k}: {stats[k]}")
    p2_by = {k.replace("P2_added_", ""): v for k, v in stats.items() if k.startswith("P2_added_")}
    if p2_by:
        print(f"  P2_foreign_proteins ({sum(p2_by.values())} total): {dict(sorted(p2_by.items(), key=lambda x: -x[1]))}")
    print(f"  P3_revived_slots ({len(revived_slot_hits)} slots): {dict(revived_slot_hits.most_common())}")
    print(f"  Total dishes: {len(dishes)} | len(ingredients): {len(ings)} | deadVocabSlots: {dead_after}")

    if args.apply:
        atlas_path.write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        dishes_path.write_bytes(dbin.to_bytes())
        print("Wrote app/public/model/atlas.json and app/public/model/dishes.bin.")


if __name__ == "__main__":
    main()
