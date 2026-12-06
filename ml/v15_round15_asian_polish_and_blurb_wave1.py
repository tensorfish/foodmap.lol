#!/usr/bin/env python3
"""
FlavorNet-V15 Round 15 Pipeline — Asian Regional Classics Polish + Blurb Upgrade Wave 1:
  1. Patches the 7 CN/KR/JP regional classics from #94/#95 (`Yangrou Paomo`, `Xinjiang Dapanji`,
     `Jeolla Nakji Bokkeum`, `Jeju Gogi-guksu`, `Akita Kiritanpo Nabe`, `Okinawan Goya Champuru`,
     `Xi'an Roujiamo`) — fixing format/lane/course/time AND syncing `meat_title`/`prot_title`.
  2. Blurb Upgrade Wave 1: Applies `ml/external_sources/wikidata_wiki_blurbs.json` (1,156 grounded
     CC0/CC-BY-SA blurbs across 158 countries, incl. 611 Page-1 dishes) to replace robotic fallback
     blurbs (`ROBOTIC_BLURB_RX`) under strict V14+V15 hygiene guardrails (`22 <= len <= 108`,
     0 em/en-dashes, 0 Cyrillic, 0 IPA/fragments, 0 dupes, 0 sweet/savory mismatches, 0 rawAmp/dangling/tautology).

Usage:
  python3 ml/v15_round15_asian_polish_and_blurb_wave1.py          # Dry run
  python3 ml/v15_round15_asian_polish_and_blurb_wave1.py --apply  # Apply changes
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
MODEL_DIR = ROOT / "app" / "public" / "model"
EXT_DIR = BASE_DIR / "external_sources"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clean_dataset_v14 import (
    BANNED_BLURB_RES,
    CAT_IDX,
    DishesBin,
    fold_ascii,
    rebuild_craft_probs,
)
from v15_ingest_helper import (
    CYRILLIC_RE,
    EM_EN_DASH_RE,
    ROBOTIC_BLURB_RE,
    SWEET_SAVORY_BLURB_RE,
)
from v15_round1_p0_fixes import ARCH_IDX, infer_lineage_from_arch

RECIPE_STEP_OR_MT_RE = re.compile(
    r"\b(preheat\s+(?:the\s+)?oven|bring\s+to\s+a\s+boil|in\s+a\s+large\s+(?:bowl|pot|skillet|pan)|"
    r"stir\s+in\s+the|bake\s+(?:for|at)\s+\d+|cook\s+for\s+\d+\s+min|add\s+the\s+remaining|"
    r"set\s+aside|whisk\s+together|saute\s+until|simmer\s+for\s+\d+|drain\s+and\s+rinse|"
    r"this\s+(?:is\s+a\s+)?(?:time\s+consuming\s+|traditional\s+)?recipe|"
    r"recipe\s+(?:is|makes|serves|was|for|that)|easy\s+to\s+make\s+at\s+home|"
    r"makes\s+a\s+great\s+meal|source:|http:|https:|www\.|click\s+here)\b",
    re.I,
)
WIKI_ARTIFACT_RE = re.compile(r"\[[^\]]+\]|\(;|^[a-z]")
DANGLING_END_RE = re.compile(r"\b(and|with|in|of|or|the|a|an|for|to|from|by|as|on|at)\.\s*$", re.I)
SPANISH_PREP_RE = re.compile(r"\b(preparado|servido|hecho|cocinado|envuelto)\b", re.I)
TAUTOLOGY_RE = re.compile(r"\b([a-z]{4,})\s+(?:made\s+(?:with|from)|with)\s+\1\b", re.I)


def clean_external_blurb(raw: str, is_sweet: bool) -> str | None:
    """Strictly sanitize and validate a grounded external blurb against all V14+V15 gates."""
    b = unicodedata.normalize("NFC", str(raw or "")).strip()
    if not b:
        return None
    b = re.sub(r"\(\s*;[^)]*\)", "", b)
    b = re.sub(r"\[[^\]]+\]", "", b)
    b = re.sub(r"\(\s*\)", "", b)
    b = EM_EN_DASH_RE.sub(", ", b)
    b = b.replace("&", "and")
    b = re.sub(r"\s+([,.;:])", r"\1", b)
    b = re.sub(r"\s+", " ", b).strip()
    if not b:
        return None
    if not b.endswith("."):
        b = b.rstrip(",;:-! ") + "."
    if len(b) < 22 or len(b) > 108:
        return None
    if CYRILLIC_RE.search(b) or EM_EN_DASH_RE.search(b):
        return None
    if WIKI_ARTIFACT_RE.search(b):
        return None
    if ROBOTIC_BLURB_RE.search(b):
        return None
    if RECIPE_STEP_OR_MT_RE.search(b):
        return None
    if DANGLING_END_RE.search(b) or SPANISH_PREP_RE.search(b) or TAUTOLOGY_RE.search(b):
        return None
    if is_sweet and SWEET_SAVORY_BLURB_RE.search(b):
        return None
    for _w, rx in BANNED_BLURB_RES:
        if rx.search(b):
            return None
    if "&" in b or "[" in b or "]" in b or "(;" in b:
        return None
    return b


def main() -> None:
    ap = argparse.ArgumentParser(description="FlavorNet-V15 Round 15 Asian Polish & Blurb Upgrade Wave 1")
    ap.add_argument("--apply", action="store_true", help="Write repaired atlas.json and dishes.bin")
    args = ap.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"

    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)
    dishes: list[list[Any]] = atlas["dishes"]
    ings: list[str] = atlas["ingredients"]
    countries: list[dict[str, Any]] = atlas["countries"]
    c_id_by_idx = [c["id"] for c in countries]

    n_orig = len(dishes)
    assert n_orig == dbin.n, f"Length mismatch: atlas={n_orig} dishes.bin={dbin.n}"

    used_blurbs: set[str] = {d[6].strip() for d in dishes}
    stats: Counter[str] = Counter()

    # -----------------------------------------------------------------------
    # PASS 1: Patch 7 Asian Regional Classics from #94/#95 + sync meat_title/prot_title
    # -----------------------------------------------------------------------
    asian_patches: dict[tuple[str, str], dict[str, Any]] = {
        ("cn", "yangrou paomo"): {
            "fmt": 1, "cat": CAT_IDX["soup_broth"], "course": 1, "lane": 4, "mins": 48,
            "arch": ARCH_IDX["clear_soup_broth"], "meat_bit": 1 << 6, "prot_bit": 1 << 3,
        },
        ("cn", "xinjiang dapanji"): {
            "fmt": 0, "cat": CAT_IDX["curry_stew_braise"], "course": 0, "lane": 6, "mins": 55,
            "arch": ARCH_IDX["rich_curry_stew"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
        },
        ("kr", "jeolla nakji bokkeum"): {
            "fmt": 9, "cat": CAT_IDX["grilled_roasted_seared"], "course": 0, "lane": 1, "mins": 18,
            "arch": ARCH_IDX["stir_fry_noodle"], "meat_bit": 1 << 25, "prot_bit": 1 << 6,
        },
        ("kr", "jeju gogi-guksu"): {
            "fmt": 1, "cat": CAT_IDX["noodle_soup"], "course": 1, "lane": 4, "mins": 35,
            "arch": ARCH_IDX["noodle_soup"], "meat_bit": 1 << 8, "prot_bit": 1 << 4,
        },
        ("jp", "akita kiritanpo nabe"): {
            "fmt": 1, "cat": CAT_IDX["soup_broth"], "course": 1, "lane": 4, "mins": 40,
            "arch": ARCH_IDX["clear_soup_broth"], "meat_bit": 1 << 0, "prot_bit": 1 << 0,
        },
        ("jp", "okinawan goya champuru"): {
            "fmt": 9, "cat": CAT_IDX["grilled_roasted_seared"], "course": 0, "lane": 1, "mins": 18,
            "arch": ARCH_IDX["stir_fry_noodle"],
        },
        ("cn", "xi'an roujiamo"): {
            "fmt": 4, "cat": CAT_IDX["wrap_taco_sandwich"], "course": 0, "lane": 1, "mins": 30,
            "arch": ARCH_IDX["taco_wrap_roll"], "meat_bit": 1 << 8, "prot_bit": 1 << 4,
        },
    }

    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])
        spec = asian_patches.get((cid, nf))
        if not spec:
            continue
        changed = False
        if rec[2] != spec["fmt"]:
            rec[2] = spec["fmt"]; changed = True
        if dbin.cat[i] != spec["cat"]:
            dbin.cat[i] = spec["cat"]; changed = True
        if rec[9] != spec["course"]:
            rec[9] = spec["course"]; changed = True
        if rec[10] != spec["lane"]:
            rec[10] = spec["lane"]
            dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], spec["lane"])
            changed = True
        if rec[4] != spec["mins"] or dbin.cook_cal[i] != spec["mins"]:
            rec[4] = spec["mins"]; dbin.cook_cal[i] = spec["mins"]; changed = True
        if dbin.arch[i] != spec["arch"]:
            dbin.arch[i] = spec["arch"]
            dbin.lineage[i] = infer_lineage_from_arch(
                rec[0], rec[6], [ings[k] for k in rec[7]], spec["arch"], rec[2], rec[3], rec[10], rec[9], rec[5]
            )
            changed = True
        if "meat_bit" in spec:
            mb = spec["meat_bit"]
            if (dbin.meat_title[i] & mb) == 0:
                dbin.meat_title[i] |= mb
                dbin.meat_all[i] |= mb
                changed = True
        if "prot_bit" in spec:
            pb = spec["prot_bit"]
            if (dbin.prot_title[i] & pb) == 0:
                dbin.prot_title[i] |= pb
                dbin.prot_all[i] |= pb
                changed = True
        if changed:
            stats["P1_patch_asian_regional"] += 1

    # -----------------------------------------------------------------------
    # PASS 2: Blurb Upgrade Wave 1 (`ml/external_sources/wikidata_wiki_blurbs.json`)
    # -----------------------------------------------------------------------
    wb_data = json.loads((EXT_DIR / "wikidata_wiki_blurbs.json").read_text(encoding="utf-8"))
    raw_blurbs: dict[str, dict[str, Any]] = wb_data.get("blurbs") or {}

    # Build lookup by both exact lowercase key AND folded-ASCII key
    # Priority 1: wikidata_wiki_blurbs.json (1,156 curated CC0/CC-BY-SA summaries)
    blurb_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for _k, entry in raw_blurbs.items():
        iso2 = str(entry.get("iso2") or "").lower()
        nm = str(entry.get("name") or "").strip()
        if not iso2 or not nm:
            continue
        blurb_by_key[(iso2, nm.lower())] = entry
        blurb_by_key[(iso2, fold_ascii(nm))] = entry

    # Priority 2: grounded blurbs from deep-harvest JSON files (for exact country+name matches)
    for fn in (
        "major_cuisines_regional_harvest.json",
        "large_country_regional_harvest.json",
        "wiki_rotated_replacements.json",
        "wiki_micro_territories.json",
        "africa_deep_harvest.json",
        "mena_caucasus_deep_harvest.json",
        "asia_deep_harvest.json",
        "americas_oceania_europe_deep_harvest.json",
    ):
        p = EXT_DIR / fn
        if not p.exists():
            continue
        dh = json.loads(p.read_text(encoding="utf-8")).get("countries") or {}
        for iso_k, ent in dh.items():
            if not isinstance(ent, dict):
                continue
            cid_l = iso_k.lower()
            for item in ent.get("dishes") or []:
                nm = str(item.get("name") or "").strip()
                bl = str(item.get("blurb") or item.get("description") or "").strip()
                if not nm or len(bl) < 24:
                    continue
                k1 = (cid_l, nm.lower())
                k2 = (cid_l, fold_ascii(nm))
                if k1 not in blurb_by_key and k2 not in blurb_by_key:
                    blurb_by_key[k1] = {"blurb": bl, "is_page1": False}
                    blurb_by_key[k2] = {"blurb": bl, "is_page1": False}

    extra_robotic_re = re.compile(r"\bshining with\s+[a-z][a-z\s'\-]+,\s+[a-z][a-z\s'\-]+,?\s+and\s+", re.I)
    robotic_before = sum(1 for d in dishes if ROBOTIC_BLURB_RE.search(d[6]))

    for i, rec in enumerate(dishes):
        cur_b = rec[6].strip()
        if not (ROBOTIC_BLURB_RE.search(cur_b) or extra_robotic_re.search(cur_b)):
            continue  # Never overwrite already-clean non-robotic blurbs!
        cid = c_id_by_idx[rec[1]]
        entry = blurb_by_key.get((cid, rec[0].lower())) or blurb_by_key.get((cid, fold_ascii(rec[0])))
        if not entry:
            continue
        raw_bl = str(entry.get("blurb") or "")
        # Trim cleanly to <= 108 chars if slightly longer
        if len(raw_bl) > 108:
            cut = raw_bl[:105]
            if "." in cut[35:]:
                raw_bl = cut[: cut.rfind(".") + 1]
            else:
                raw_bl = cut.rsplit(" ", 1)[0].rstrip(",;:- ") + "."
        cand = clean_external_blurb(raw_bl, is_sweet=(rec[9] == 3))
        if not cand or cand == cur_b:
            stats["P2_skipped_hygiene"] += 1
            continue
        if cand in used_blurbs:
            stats["P2_skipped_dup"] += 1
            continue

        used_blurbs.discard(cur_b)
        rec[6] = cand
        used_blurbs.add(cand)
        stats["P2_blurbs_upgraded_wave1"] += 1
        if entry.get("is_page1"):
            stats["P2_page1_blurbs_upgraded"] += 1

    robotic_after = sum(1 for d in dishes if ROBOTIC_BLURB_RE.search(d[6]))
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== V15 ROUND 15 FIXES ({mode}) | {n_orig:,} dishes ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:36s}: {v:,}")
    print(f"  Robotic fallback blurbs             : {robotic_before:,} ({100*robotic_before/n_orig:.2f}%) -> {robotic_after:,} ({100*robotic_after/n_orig:.2f}%)")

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
