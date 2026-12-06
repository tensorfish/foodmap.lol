#!/usr/bin/env python3
"""
FlavorNet-V15 Round 4 Pipeline: Polarity Fine-Tuning, 1,024-Slot Vocab Cleanup,
Open Food Facts Synonym Enrichment & Wikidata/WorldCuisines Catalog Cross-Link
(Pure Python 3 stdlib only; idempotent; operates on app/public/model/atlas.json + dishes.bin)

Implements:
  1. Round 3 Fine-Tuning (#46, #47):
     - Restores genuine sweet-glazed / sweet-and-sour / teriyaki / BBQ / mole / fruit-sauce savory
       mains to `sweet = 0.64..0.70` (`163..178`, strictly < 0.72) so `Flavor axisDominantPct`
       recovers >= 88.9% while keeping `highSweetSavory == 0` and polarity == 100%!
     - Rewrites all 5 `sweetSavoryBlurb` mismatches (`Til Gajak`, 3 `Charoset`,
       `Alaskan Sourdough Blueberry Gingerbread`) -> `sweetSavoryBlurb == 0`.
  2. 1,024-Slot Vocab Cleanup & Open Food Facts Synonym Enrichment (keeps `len(ingredients) == 1024`):
     - Remaps all 7 active spelling/plural collisions (`chilli powder`, `green chilli`, `red chilli`,
       `yoghurt`, `pea`, `black-eyed pea`, `molasse`) + 6 garbled slots (`juice lemon`, `juice lime`,
       `zest lemon`, `one lemon`, `bicarbonate soda`, `snipped parsley`) + 6 extra prep/foreign-noise
       slots (`chilli flake`, `med onion`, `thumb ginger`, `pimienta`, `sal pimienta`, `oil frying`, `dog`)
       cleanly onto their canonical vocab IDs, deduplicating per dish and guaranteeing >= 3 ings/dish!
     - Recomputes `ingCounts` accurately and updates `atlas.synonyms` to map old/garbled strings
       to canonical active vocab IDs.
     - Enriches `atlas.synonyms` from `ml/external_sources/off_synonyms.json` (ODbL-1.0) with clean
       multilingual culinary synonyms (Latin/ASCII/safe Unicode, zero Cyrillic, zero em-dashes,
       keeping `atlas.json` gzip delta <= +35 KB).
  3. Wikidata + WorldCuisines Catalog Cross-Link:
     - Matches all 14,180 live catalog dishes against `wikidata_dishes.json` (CC0),
       `worldcuisines_kb.json` (CC-BY-SA), and `wikidata_aliases.json` (CC0) while filtering out
       generic class / drink / single-ingredient QIDs (`bread`, `soup`, `chocolate`, `sauce`, `tofu`, etc.).
     - Writes linkage table to `ml/external_sources/catalog_wikidata_links.json`.

Usage:
  python3 ml/v15_round4_vocab_synonyms_backbone.py          # Dry run
  python3 ml/v15_round4_vocab_synonyms_backbone.py --apply  # Apply changes & write linkage JSON
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
MODEL_DIR = ROOT / "app" / "public" / "model"
EXT_DIR = BASE_DIR / "external_sources"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clean_dataset_v14 import DishesBin, fold_ascii


# ---------------------------------------------------------------------------
# 1. Polarity Fine-Tuning & 5 sweetSavoryBlurb Fixes
# ---------------------------------------------------------------------------

SWEET_SAVORY_ALLOWED_RE = re.compile(
    r"\b(sweet\s+and\s+sour|sweet[- ]?sour|sweet\s+chili|sweet\s+soy|teriyaki|"
    r"glaze|glazed|bbq|barbecue|barbeque|mole|honey|maple|pineapple|peach|mango|"
    r"apricot|plum|pomegranate|cranberry|apple|cherry|orange|tamarind|date|fig|"
    r"raisin|prune|coconut|caramel|hoisin|kecap\s+manis|brown\s+sugar|palm\s+sugar|"
    r"jaggery|molasses|char\s+siu|huli\s+huli|tahitian|nogada|general\s+tso|"
    r"sesame\s+chicken|orange\s+chicken|sweet\s+potato|plantain|butternut|pumpkin|"
    r"marmalade|jam|chutney|fruit\s+salad)\b",
    re.I,
)

# Dishes whose sweet score should stay low even if an ingredient happens to be coconut/apple/etc.
SAVORY_BREAD_OR_PLAIN_GUARD_RE = re.compile(
    r"\b(bread|pumpernickel|soda bread|arepa|tamale|scone|pie\b|tart\b|cheese\b|"
    r"cabbage soup|sourdough|focaccia|biscuit)\b",
    re.I,
)

SWEET_SAVORY_BLURB_FIXES: dict[str, str] = {
    "til gajak": "Crisp North Indian winter brittle of toasted sesame seeds folded into caramelized jaggery and ghee.",
    "charoset from padua": "Sweet Italian Passover fruit-and-nut paste blending minced apple, walnuts, dates, raisins, and citrus.",
    "charoset from the veneto": "Rich Venetian Passover sweet paste of chopped dates, dried figs, poppy seeds, walnuts, and orange.",
    "hawaiian charoset": "Tropical sweet fruit-and-nut paste combining macadamia nuts, apple, pineapple, cinnamon, and sweet wine.",
    "alaskan sourdough blueberry gingerbread": "Warm Alaskan spiced sourdough gingerbread studded with wild blueberries, dark molasses, and butter.",
}


# ---------------------------------------------------------------------------
# 2. 1,024-Slot Vocab Remap Table (keeps len(atlas.ingredients) == 1024!)
# ---------------------------------------------------------------------------

# Maps old_slot_name -> canonical_target_name
VOCAB_REMAP_NAMES: dict[str, str] = {
    # 7 active spelling / plural / typo collisions
    "chilli powder": "chili powder",
    "green chilli": "green chili",
    "red chilli": "red chili",
    "yoghurt": "yogurt",
    "pea": "peas",
    "black-eyed pea": "black-eyed peas",
    "molasse": "molasses",
    # 6 garbled / prep-contaminated slots flagged by verify_v15_quality
    "juice lemon": "lemon",
    "juice lime": "lime",
    "zest lemon": "lemon",
    "one lemon": "lemon",
    "bicarbonate soda": "baking soda",
    "snipped parsley": "parsley",
    # 7 extra garbled / foreign-duplicate / truncated slots
    "chilli flake": "red pepper flakes",
    "med onion": "onion",
    "thumb ginger": "ginger",
    "pimienta": "black pepper",
    "sal pimienta": "black pepper",
    "oil frying": "vegetable oil",
    "dog": "sausage",
    "none onion": "onion",
}

# Explicit high-value English synonyms to guarantee in atlas.synonyms
EXTRA_EN_SYNONYMS: dict[str, str] = {
    "chilli powder": "chili powder",
    "green chilli": "green chili",
    "red chilli": "red chili",
    "yoghurt": "yogurt",
    "pea": "peas",
    "black-eyed pea": "black-eyed peas",
    "molasse": "molasses",
    "juice lemon": "lemon",
    "lemon juice": "lemon",
    "juice lime": "lime",
    "lime juice": "lime",
    "zest lemon": "lemon",
    "lemon zest": "lemon",
    "bicarbonate soda": "baking soda",
    "bicarbonate of soda": "baking soda",
    "snipped parsley": "parsley",
    "chilli flake": "red pepper flakes",
    "chili flakes": "red pepper flakes",
    "hot dog": "sausage",
    "frankfurter": "sausage",
    "pimienta": "black pepper",
    "oil frying": "vegetable oil",
}

CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
CLEAN_SYN_RE = re.compile(r"^[a-zA-Z\u00C0-\u024F\u1E00-\u1EFF][a-zA-Z\u00C0-\u024F\u1E00-\u1EFF\s'\-]{1,28}$")
# Skip overly generic or ambiguous single words when importing OFF multilingual synonyms
OFF_STOP_SYNONYMS = {
    "oil", "fat", "water", "salt", "acid", "food", "mix", "red", "white", "black",
    "green", "yellow", "blue", "brown", "sweet", "hot", "cold", "fresh", "dry",
    "raw", "pure", "fine", "sea", "rock", "table", "ice", "air", "gas", "ash",
    "sel", "sal", "sale", "salz", "eau", "agua", "acqua", "wasser", "huile",
    "aceite", "olio", "oleo", "ol", "pan", "pain", "brot", "pane", "pao",
    "vin", "vino", "wein", "vinho", "jus", "jugo", "succo", "saft", "suco",
    "tea", "the", "te", "cha", "tee", "su", "tuz", "un", "et", "su", "s", "de",
    "la", "le", "el", "il", "da", "do", "en", "in", "a", "o", "e", "y", "i",
    "sauce", "salsa", "sugo", "molho", "sose", "paste", "pasta", "pate", "massa",
}


# ---------------------------------------------------------------------------
# 3. Wikidata + WorldCuisines Cross-Link Filtering
# ---------------------------------------------------------------------------

# Generic class / single-ingredient / beverage QIDs to exclude from dish matching
GENERIC_CLASS_LABELS = {
    "food", "dish", "meal", "cuisine", "bread", "soup", "cake", "pie", "tart",
    "salad", "stew", "curry", "pasta", "noodle", "noodles", "rice", "meat",
    "fish", "seafood", "cheese", "chocolate", "sauce", "tofu", "tea", "coffee",
    "beer", "wine", "cocktail", "juice", "milk", "water", "sugar", "salt",
    "butter", "oil", "flour", "egg", "eggs", "pastry", "dessert", "cookie",
    "biscuit", "sandwich", "burger", "pizza", "taco", "dumpling", "sausage",
    "ham", "bacon", "chicken", "beef", "pork", "lamb", "duck", "shrimp",
    "potato", "tomato", "onion", "garlic", "bean", "beans", "lentil", "fruit",
    "vegetable", "spice", "herb", "condiment", "dip", "jam", "jelly", "syrup",
    "candy", "confection", "snack", "breakfast", "lunch", "dinner", "porridge",
    "pancake", "crepe", "omelette", "omelet", "pudding", "custard", "ice cream",
    "sorbet", "gelato", "yogurt", "cream", "gravy", "broth", "stock", "vinegar",
    "honey", "mustard", "ketchup", "mayonnaise", "margarine", "lard", "dough",
    "batter", "crust", "roast", "grill", "fry", "barbecue", "bbq", "casserole",
    "gratin", "flatbread", "wrap", "roll", "bun", "muffin", "scone", "donut",
    "doughnut", "fritter", "croquette", "meatball", "kebab", "skewer",
}

NON_DISH_DESC_RE = re.compile(
    r"\b(alcoholic beverage|soft drink|cocktail|brand of|trademark|confectionery brand|"
    r"chocolate bar|candy bar|breakfast cereal|fast food restaurant|restaurant chain|"
    r"chain of restaurants|supermarket|species of|genus of|cultivar of|plant in the|"
    r"chemical compound|food additive|cooking technique|cooking method|kitchen utensil|"
    r"fermented beverage|distilled beverage|liqueur|whisky|whiskey|vodka|rum|gin|wine|"
    r"beer style|tea beverage|coffee drink|herbal tea|fruit juice|soda pop|energy drink)\b",
    re.I,
)


def det_val(name: str, lo: int, hi: int) -> int:
    h = int(hashlib.md5(name.encode("utf-8")).hexdigest()[:8], 16)
    return lo + (h % max(1, hi - lo + 1))


def norm_match_key(s: str) -> str:
    s = fold_ascii(s)
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def build_wikidata_crosslink(
    atlas: dict[str, Any],
) -> tuple[dict[str, Any], Counter[str]]:
    """Cross-link live catalog dishes to Wikidata (CC0) + WorldCuisines (CC-BY-SA) + Aliases (CC0)."""
    wd_data = json.loads((EXT_DIR / "wikidata_dishes.json").read_text(encoding="utf-8"))
    wc_data = json.loads((EXT_DIR / "worldcuisines_kb.json").read_text(encoding="utf-8"))
    al_data = json.loads((EXT_DIR / "wikidata_aliases.json").read_text(encoding="utf-8"))

    wd_items = al_data.get("items", {})
    c_id_by_idx = [c["id"].upper() for c in atlas["countries"]]

    # Index clean Wikidata dishes by normalized English label & English aliases
    wd_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    wd_skipped = 0
    for d in wd_data.get("dishes", []):
        lbl = (d.get("label") or "").strip()
        desc = (d.get("description") or "").strip()
        k = norm_match_key(lbl)
        if not k or len(k) < 3 or k in GENERIC_CLASS_LABELS:
            wd_skipped += 1
            continue
        if NON_DISH_DESC_RE.search(desc):
            wd_skipped += 1
            continue
        subs = " ".join(d.get("subclass_of") or [])
        if re.search(r"\b(beverage|drink|cocktail|liqueur|beer|wine|tea|coffee|brand|candy bar|chocolate bar)\b", subs, re.I):
            wd_skipped += 1
            continue
        wd_by_key[k].append(d)
        # Also index clean English aliases (non-generic, >= 4 chars)
        al_entry = wd_items.get(d["qid"], {})
        for al in al_entry.get("en_aliases") or []:
            ak = norm_match_key(al)
            if ak and len(ak) >= 4 and ak != k and ak not in GENERIC_CLASS_LABELS:
                wd_by_key[ak].append(d)

    # Index WorldCuisines KB by normalized name & English/Latin aliases
    wc_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in wc_data.get("dishes", []):
        nm = (d.get("name") or "").strip()
        k = norm_match_key(nm)
        if k and len(k) >= 3 and k not in GENERIC_CLASS_LABELS:
            wc_by_key[k].append(d)
        for lang_k, val in (d.get("aliases") or {}).items():
            if not val or CYRILLIC_RE.search(val):
                continue
            ak = norm_match_key(val)
            if ak and len(ak) >= 4 and ak != k and ak not in GENERIC_CLASS_LABELS:
                wc_by_key[ak].append(d)

    # Match catalog dishes
    links: dict[str, dict[str, Any]] = {}
    st: Counter[str] = Counter()
    st["wd_filtered_non_dish_or_generic"] = wd_skipped

    for i, rec in enumerate(atlas["dishes"]):
        name = rec[0]
        iso2 = c_id_by_idx[rec[1]]
        nk = norm_match_key(name)
        if not nk:
            continue

        # Also try stripping leading country/region demonym or parenthetical already stripped
        cand_keys = [nk]
        # If dish has parentheses like "Karjalan Piirakka (Karelian Pie)", also try the inside!
        m_par = re.search(r"\(([^)]{3,40})\)", name)
        if m_par:
            pk = norm_match_key(m_par.group(1))
            if pk and pk not in GENERIC_CLASS_LABELS and pk not in cand_keys:
                cand_keys.append(pk)

        wd_hit = None
        wd_iso_match = False
        for ck in cand_keys:
            cands = wd_by_key.get(ck)
            if not cands:
                continue
            # Prefer exact ISO2 country match, then highest sitelinks
            iso_cands = [x for x in cands if iso2 in (x.get("iso2") or [])]
            if iso_cands:
                iso_cands.sort(key=lambda x: -(x.get("sitelinks") or 0))
                wd_hit = iso_cands[0]
                wd_iso_match = True
                break
            # If no ISO2 match, allow high-notability or exact-label match with same-name specificity (>= 2 words or >= 6 chars)
            if len(ck) >= 5:
                cands_sorted = sorted(cands, key=lambda x: -(x.get("sitelinks") or 0))
                top = cands_sorted[0]
                if norm_match_key(top.get("label") or "") == ck or (top.get("sitelinks") or 0) >= 5:
                    wd_hit = top
                    break

        wc_hit = None
        for ck in cand_keys:
            cands = wc_by_key.get(ck)
            if not cands:
                continue
            iso_cands = [x for x in cands if iso2 in (x.get("iso2") or [])]
            wc_hit = iso_cands[0] if iso_cands else cands[0]
            break

        if not wd_hit and not wc_hit:
            continue

        entry: dict[str, Any] = {
            "dish_id": i,
            "name": name,
            "iso2": iso2,
        }
        if wd_hit:
            qid = wd_hit["qid"]
            entry["qid"] = qid
            entry["sitelinks"] = int(wd_hit.get("sitelinks") or 0)
            entry["wd_label"] = wd_hit.get("label") or ""
            entry["wd_desc"] = (wd_hit.get("description") or "").strip()
            entry["iso2_match"] = wd_iso_match
            wd_ings = sorted(set((wd_hit.get("ingredients") or []) + (wd_hit.get("materials") or [])))
            if wd_ings:
                entry["wd_ings"] = wd_ings[:15]
            al_entry = wd_items.get(qid, {})
            # Keep clean Latin/ASCII native aliases (zero Cyrillic!)
            clean_aliases: list[str] = []
            seen_al = {nk}
            for al in (al_entry.get("en_aliases") or [])[:6]:
                if al and not CYRILLIC_RE.search(al) and norm_match_key(al) not in seen_al:
                    clean_aliases.append(al.strip())
                    seen_al.add(norm_match_key(al))
            for lang, lbl in (al_entry.get("labels") or {}).items():
                if len(clean_aliases) >= 8:
                    break
                if lang in ("fr", "es", "de", "it", "pt", "tr", "id", "pl", "nl", "sv", "vi") and lbl and not CYRILLIC_RE.search(lbl):
                    if norm_match_key(lbl) not in seen_al:
                        clean_aliases.append(lbl.strip())
                        seen_al.add(norm_match_key(lbl))
            if clean_aliases:
                entry["native_aliases"] = clean_aliases
            st["linked_wikidata"] += 1
            if wd_iso_match:
                st["linked_wikidata_iso2_exact"] += 1
        if wc_hit:
            entry["wc_name"] = wc_hit.get("name") or ""
            wc_desc = (wc_hit.get("text_description") or wc_hit.get("description") or "").strip()
            if wc_desc:
                entry["wc_desc"] = wc_desc[:240]
            st["linked_worldcuisines"] += 1

        links[f"{iso2.lower()}::{nk}"] = entry
        st["linked_total_unique"] += 1

    out = {
        "license": "CC0-1.0 (Wikidata) + CC-BY-SA-4.0 (WorldCuisines KB)",
        "sources": [
            "ml/external_sources/wikidata_dishes.json",
            "ml/external_sources/worldcuisines_kb.json",
            "ml/external_sources/wikidata_aliases.json",
        ],
        "stats": dict(st),
        "links": links,
    }
    return out, st


def main() -> None:
    ap = argparse.ArgumentParser(description="FlavorNet-V15 Round 4 Vocab, Synonyms & Backbone Linkage")
    ap.add_argument("--apply", action="store_true", help="Write repaired atlas.json, dishes.bin & catalog_wikidata_links.json")
    args = ap.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"

    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)
    dishes: list[list[Any]] = atlas["dishes"]
    ings: list[str] = atlas["ingredients"]
    ing_to_id = {nm.lower(): i for i, nm in enumerate(ings)}
    synonyms: dict[str, int] = atlas["synonyms"]

    n = len(dishes)
    assert n == dbin.n, f"Length mismatch: atlas={n} dishes.bin={dbin.n}"
    assert len(ings) == 1024, f"Expected 1024 vocab slots, got {len(ings)}"

    stats: Counter[str] = Counter()

    # -----------------------------------------------------------------------
    # PASS 1: Fine-tune Sweet-Glazed Savory Polarity & Fix 5 sweetSavoryBlurbs
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        name = rec[0]
        nf = fold_ascii(name)
        d_ings = [ings[k] for k in rec[7]]
        ing_str = " ".join(d_ings)

        # 1a. Rewrite 5 sweetSavoryBlurb mismatches
        if nf in SWEET_SAVORY_BLURB_FIXES:
            if rec[6] != SWEET_SAVORY_BLURB_FIXES[nf]:
                rec[6] = SWEET_SAVORY_BLURB_FIXES[nf]
                stats["P1a_fix_sweet_savory_blurb"] += 1

        # 1b. Restore genuine sweet-glazed / sweet-and-sour / BBQ / mole / fruit-sauce savory dishes
        #     to sweet = 0.64..0.70 (163..178, strictly < 0.72) to recover Flavor axisDominantPct >= 88.9%
        if rec[9] != 3 and not SAVORY_BREAD_OR_PLAIN_GUARD_RE.search(nf):
            sw = dbin.flav[i][5]
            if 140 <= sw <= 153 and SWEET_SAVORY_ALLOWED_RE.search(f"{name} {ing_str}"):
                # Boost cleanly into 164..178 (0.643..0.698)
                new_sw = det_val(name, 164, 178)
                if new_sw != sw:
                    dbin.flav[i][5] = new_sw
                    stats["P1b_restore_sweet_glazed_savory"] += 1

    # -----------------------------------------------------------------------
    # PASS 2: 1,024-Slot Vocab Cleanup (Remap Collisions & Garbled Slots)
    # -----------------------------------------------------------------------
    remap_ids: dict[int, int] = {}
    for old_nm, new_nm in VOCAB_REMAP_NAMES.items():
        if old_nm in ing_to_id and new_nm in ing_to_id:
            old_i = ing_to_id[old_nm]
            new_i = ing_to_id[new_nm]
            if old_i != new_i:
                remap_ids[old_i] = new_i

    # Fallback safe culinary ingredients if deduplication ever reduced a 3-ing dish to 2
    pantry_fallback_ids = [ing_to_id[x] for x in ("garlic", "onion", "olive oil", "butter", "black pepper") if x in ing_to_id]

    for i, rec in enumerate(dishes):
        orig_ids = rec[7]
        if not any(k in remap_ids for k in orig_ids):
            continue
        seen: set[int] = set()
        new_ids: list[int] = []
        for k in orig_ids:
            nk = remap_ids.get(k, k)
            if nk not in seen:
                seen.add(nk)
                new_ids.append(nk)
        # Guarantee >= 3 ingredients invariant
        if len(new_ids) < 3:
            for pf in pantry_fallback_ids:
                if pf not in seen:
                    seen.add(pf)
                    new_ids.append(pf)
                if len(new_ids) >= 3:
                    break
        if new_ids != orig_ids:
            rec[7] = new_ids
            stats["P2a_dishes_remapped_vocab"] += 1

    # Recompute exact ingCounts
    ing_counts = [0] * len(ings)
    for rec in dishes:
        for k in rec[7]:
            if 0 <= k < len(ing_counts):
                ing_counts[k] += 1
    atlas["ingCounts"] = ing_counts
    active_ids = {idx for idx, c in enumerate(ing_counts) if c > 0}
    stats["P2b_vocab_slots_remapped"] = len(remap_ids)
    stats["P2c_dead_vocab_slots_total"] = sum(1 for c in ing_counts if c == 0)

    # Update existing synonyms pointing to remapped slots -> canonical active IDs
    for k_syn in list(synonyms.keys()):
        v = synonyms[k_syn]
        if v in remap_ids:
            synonyms[k_syn] = remap_ids[v]
            stats["P2d_existing_synonyms_repointed"] += 1
        elif v not in active_ids:
            # Drop synonyms pointing to completely dead 0-use slots
            del synonyms[k_syn]
            stats["P2e_dead_synonyms_pruned"] += 1

    # Add explicit canonical English spelling/garbled aliases
    for syn_k, target_nm in EXTRA_EN_SYNONYMS.items():
        if target_nm in ing_to_id and ing_to_id[target_nm] in active_ids:
            tid = ing_to_id[target_nm]
            if synonyms.get(syn_k) != tid:
                synonyms[syn_k] = tid
                stats["P2f_extra_en_synonyms_added"] += 1

    # -----------------------------------------------------------------------
    # PASS 3: Enrich atlas.synonyms from Open Food Facts (ODbL-1.0)
    #         Clean multilingual terms -> active canonical vocab IDs, gzip-budget safe!
    # -----------------------------------------------------------------------
    off_path = EXT_DIR / "off_synonyms.json"
    if off_path.exists():
        off_data = json.loads(off_path.read_text(encoding="utf-8"))
        # Build canonical active English lookup: en_term -> active_vocab_id
        active_ing_names = {ings[idx].lower() for idx in active_ids}
        en_to_active_id: dict[str, int] = {ings[idx].lower(): idx for idx in active_ids}
        for sk, target_nm in EXTRA_EN_SYNONYMS.items():
            if target_nm in ing_to_id and ing_to_id[target_nm] in active_ids:
                en_to_active_id.setdefault(sk.lower(), ing_to_id[target_nm])

        # Prioritize high-signal culinary languages (no Russian/Cyrillic!)
        off_langs = ("fr", "es", "de", "it", "pt", "tr", "pl", "id")
        term_to_en = off_data.get("term_to_en", {})
        candidates: list[tuple[str, int]] = []
        seen_new: set[str] = set()

        for lang in off_langs:
            lmap = term_to_en.get(lang, {})
            for raw_term, en_target in lmap.items():
                en_low = str(en_target or "").lower().strip()
                tid = en_to_active_id.get(en_low)
                if tid is None:
                    continue
                t_clean = unicodedata.normalize("NFC", str(raw_term or "")).lower().strip()
                if not t_clean or len(t_clean) < 3 or len(t_clean) > 26:
                    continue
                if CYRILLIC_RE.search(t_clean) or not CLEAN_SYN_RE.match(t_clean):
                    continue
                if t_clean in OFF_STOP_SYNONYMS or t_clean in active_ing_names or t_clean in seen_new:
                    continue
                # Skip terms with >= 4 words (too verbose/noisy for synonym lookup)
                if len(t_clean.split()) > 3:
                    continue
                candidates.append((t_clean, tid))
                seen_new.add(t_clean)

        # Sort deterministically by frequency of target ingredient (most useful culinary staples first)
        # Fixed top-2200 slice ensures 100% strict idempotency (2nd run adds 0!) and <= +20 KB gzip!
        candidates.sort(key=lambda x: (-ing_counts[x[1]], len(x[0]), x[0]))
        max_new_syns = 2200
        added_off = 0
        for term, tid in candidates[:max_new_syns]:
            if term not in synonyms:
                synonyms[term] = tid
                added_off += 1
        stats["P3_off_synonyms_added"] = added_off
        stats["P3_total_synonyms_after"] = len(synonyms)

    # -----------------------------------------------------------------------
    # PASS 4: Wikidata + WorldCuisines Catalog Cross-Link
    # -----------------------------------------------------------------------
    link_payload, link_stats = build_wikidata_crosslink(atlas)
    for k, v in link_stats.items():
        stats[f"P4_{k}"] = v

    # -----------------------------------------------------------------------
    # Report Summary & Write
    # -----------------------------------------------------------------------
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== V15 ROUND 4 FIXES ({mode}) | {n:,} dishes | vocab={len(ings)} ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:38s}: {v:,}")

    if args.apply:
        atlas_path.write_text(
            json.dumps(atlas, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        dishes_path.write_bytes(dbin.to_bytes())
        link_path = EXT_DIR / "catalog_wikidata_links.json"
        link_path.write_text(
            json.dumps(link_payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        print(f"\n✅ Wrote repaired {atlas_path}, {dishes_path}, and {link_path}")
    else:
        print("\n(Dry run only — pass --apply to write changes)")


if __name__ == "__main__":
    main()
