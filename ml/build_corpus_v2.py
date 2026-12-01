"""
Build the scaled V2 corpus (~600k–900k classified real recipes from 2.26M+ raw recipes
across corbt/all-recipes [2.14M] + our 5 curated datasets) and a museum-grade
~10,000-dish deduplicated world catalog across all 16 kitchens!

Adds open-vocab 128-bucket signed character 3/4-gram hashes (vercel-labs/gpu-lexer synergy)
alongside 580 canonical ingredients + 60 craft tokens -> D_in = 768.

Outputs (into ml/processed_v2/):
  - train_data_v2.npz  (CSR 640-d struct + int8 128-d char-hash + labels + idf + kit_specificity)
  - vocab_v2.json
  - catalog_v2.json
"""

from __future__ import annotations
import collections
import json
import math
import multiprocessing as mp
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pyarrow.parquet as pq

import taxonomy as T
import build_corpus as BC
from char_hash import char_ngram_hash_128

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw"
CORBT_DIR = RAW_DIR / "corbt"
OUT_DIR = BASE_DIR / "processed_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Strict anti-spam filter for catalog curation (keeps 10,000 dishes cookbook-worthy!)
CATALOG_SPAM_TITLE_RE = re.compile(
    r"(?:'S\b|funny|weird|dump\b|crack\b|slutty|marry me|divorce|funeral|sex in a|better than sex|million dollar|lazy|cheater|busy day|5-minute|3-ingredient|2-ingredient|4-ingredient|weight watcher|skinny|diet|ww\b|crock|slow cooker|instant pot|air fryer|microwave|box mix|cake mix|pudding mix|jell-o|jello|cool whip|velveeta|bisquick|oreo|doritos|cheetos|tater tot|rotel|spam\b|stove top|cream of mushroom|cream of chicken|cream of celery|condensed|miracle whip|ranch packet|taco packet|canned|frozen|crescent roll|biscuit dough|pie filling|marshmallow|graham cracker|kool-aid|tang\b|mountain dew|coca-cola|pepsi|dr\.? pepper|sprite|7-up|7up|margarine|oleo|crisco|shortening|hamburger helper|campbell|lipton|knorr|kraft|pillsbury|betty crocker|duncan hines|mrs\.?\s|aunt\s|uncle\s|grandma|grandpa|mama|mom's|dad's|nana|grammy|sis's|patty's|sue's|mary's|bob's|joe's|jim's|deb's|pam's|kim's|ann's|jan's|pat's|kay's|joy's|lou's|dot's|meg's|amy's|liz's|bev's|dee's|lee's|ray's|dan's|ben's|ken's|don's|ron's|tom's|sam's|tim's|max's|mel's|val's|sal's|al's|ed's)",
    re.IGNORECASE,
)

CATALOG_SPAM_ING_RE = re.compile(
    r"(?:cream of (?:mushroom|chicken|celery|broccoli)|velveeta|cool whip|miracle whip|bisquick|cake mix|pudding mix|jell-?o|stove top|tater tot|cheez whiz|condensed .* soup|margarine|oleo|crisco|shortening|ranch dressing mix|onion soup mix|crescent roll|pie filling|canned biscuit|marshmallow)",
    re.IGNORECASE,
)

FOREIGN_CONFLICT = {
    "chinese": re.compile(r"\b(tahini|malaysian|thai|korean|indian|italian|mexican|french|greek|turkish|moroccan|japanese)\b", re.I),
    "japanese": re.compile(r"\b(korean|mexican|italian|indian|thai|tahini|chinese|french|greek|turkish|moroccan)\b", re.I),
    "indian": re.compile(r"\b(thai|chinese|japanese|mexican|italian|korean|french|greek|turkish|moroccan)\b", re.I),
    "thai": re.compile(r"\b(indian|chinese|japanese|mexican|italian|korean|french|greek|turkish|moroccan)\b", re.I),
    "korean": re.compile(r"\b(japanese|chinese|thai|indian|mexican|italian|french|greek|turkish|moroccan)\b", re.I),
    "vietnamese": re.compile(r"\b(thai|indian|chinese|japanese|mexican|italian|korean|french|greek)\b", re.I),
    "italian": re.compile(r"\b(mexican|indian|thai|chinese|japanese|korean|american|turkish|moroccan|greek)\b", re.I),
    "french": re.compile(r"\b(mexican|indian|thai|chinese|japanese|korean|italian|turkish|moroccan|greek)\b", re.I),
    "spanish": re.compile(r"\b(mexican|indian|thai|chinese|japanese|korean|italian|french|greek|turkish)\b", re.I),
    "greek": re.compile(r"\b(mexican|indian|thai|chinese|japanese|korean|italian|french|turkish|moroccan)\b", re.I),
    "mexican": re.compile(r"\b(indian|thai|chinese|japanese|korean|italian|french|shepherd'?s|greek|turkish|moroccan)\b", re.I),
    "latin": re.compile(r"\b(indian|thai|chinese|japanese|korean|italian|french|greek|turkish|moroccan)\b", re.I),
    "levantine": re.compile(r"\b(chinese|japanese|mexican|thai|indian|korean|italian|french)\b", re.I),
    "turkish": re.compile(r"\b(chinese|japanese|mexican|thai|indian|korean|italian|french|greek)\b", re.I),
    "moroccan": re.compile(r"\b(chinese|japanese|mexican|thai|indian|korean|italian|french|greek|turkish)\b", re.I),
}

# Stronger title-case cleanup & possessive rejection
POSSESSIVE_RE = re.compile(
    r"^(?!(?:General Tso|Shepherd|Hunter|Baker|Fisherman|Devil|Puttanesca|Tsao|Tso|Po' ?Boy|Bird|Lamb|Chef|Baker))[A-Za-z]{2,15}'[sS]\s+"
)


def parse_corbt_batch(texts: List[str]) -> List[Tuple]:
    """
    Worker function: parse a batch of corbt/all-recipes strings into compact tuples.
    Returns list of:
      (title, norm_key, k_idx, ings, techs, textures, fmt_idx, base_idx, flavor, cook_mins, veg, is_cat_clean, pop)
    """
    out: List[Tuple] = []
    for txt in texts:
        if not txt or len(txt) < 60:
            continue
        ing_pos = txt.find("\nIngredients:\n")
        if ing_pos < 4 or ing_pos > 90:
            continue
        raw_title = txt[:ing_pos].strip()
        if BC.DRINK_REJECT_RE.search(raw_title):
            continue
        title = BC.clean_title(raw_title)
        if len(title) < 4 or len(title) > 64 or BC.JUNK_TITLE_RE.search(title):
            continue

        dir_pos = txt.find("\nDirections:\n", ing_pos + 14)
        if dir_pos < 0:
            ing_block = txt[ing_pos + 14 :]
            instr = ""
        else:
            ing_block = txt[ing_pos + 14 : dir_pos]
            instr = txt[dir_pos + 13 : dir_pos + 700]

        raw_ings = [ln[2:].strip() if ln.startswith("- ") else ln.strip() for ln in ing_block.splitlines() if ln.strip()]
        if len(raw_ings) < 3 or len(raw_ings) > 28:
            continue

        ings: List[str] = []
        seen: Set[str] = set()
        has_spam_ing = False
        for ri in raw_ings[:22]:
            if not has_spam_ing and CATALOG_SPAM_ING_RE.search(ri):
                has_spam_ing = True
            ci = T.canonicalize_ingredient(ri)
            if ci and ci not in seen:
                seen.add(ci)
                ings.append(ci)
        if len(ings) < 3:
            continue

        # Classify kitchen (corbt has no explicit cuisine column; use title + pantry signature!)
        k_id = BC.classify_kitchen(title, "", ings)
        if k_id is None:
            continue
        k_idx = T.KITCHEN_ID_TO_IDX[k_id]

        techs = T.extract_techniques(title, instr, ings)
        textures = T.extract_textures(title, instr, ings)
        fmt_idx, base_idx = T.classify_format_and_base(title, ings, techs)
        flavor = T.compute_sensory_profile(ings, techs)
        cook_mins = BC.parse_cook_minutes("", instr)
        veg = T.is_vegetarian_dish(title, ings)

        # Catalog eligibility flag (strict cookbook craft check)
        is_cat_clean = (
            not has_spam_ing
            and not CATALOG_SPAM_TITLE_RE.search(raw_title)
            and not CATALOG_SPAM_TITLE_RE.search(title)
            and not POSSESSIVE_RE.search(title)
            and 5 <= len(title) <= 44
            and 2 <= len(title.split()) <= 6
            and not re.search(r"[:;/\\()\[\]\"0-9]", title)
            and not title.lower().startswith(("how to ", "basic ", "master ", "chef ", "quick ", "my ", "real ", "best ", "easy "))
            and 4 <= len(ings) <= 14
        )
        if is_cat_clean:
            fpat = FOREIGN_CONFLICT.get(k_id)
            if fpat and fpat.search(title):
                is_cat_clean = False

        # Base quality score for corbt entries (lower than curated Epicurious/WorldCuisines/AllRecipes)
        pop = 1.15
        if 6 <= len(ings) <= 11:
            pop += 0.55
        if 2 <= len(title.split()) <= 4:
            pop += 0.45
        if len(instr) >= 180:
            pop += 0.25

        out.append((
            title,
            BC.norm_title_key(title),
            k_idx,
            ings,
            techs,
            textures,
            fmt_idx,
            base_idx,
            flavor,
            cook_mins,
            veg,
            is_cat_clean,
            pop,
        ))
    return out


def stream_corbt_shards(n_workers: int = 8) -> List[Tuple]:
    shards = sorted(CORBT_DIR.glob("train_*.parquet"))
    assert len(shards) >= 1, f"No corbt parquet shards found in {CORBT_DIR}"
    print(f"  Streaming {len(shards)} corbt/all-recipes shards across {n_workers} CPU workers ...")

    def batch_iter():
        for spath in shards:
            pf = pq.ParquetFile(spath)
            for batch in pf.iter_batches(batch_size=8192, columns=["input"]):
                yield batch.column(0).to_pylist()

    all_rows: List[Tuple] = []
    # Cap giant American/Italian/Mexican/French tail slightly during streaming so RAM stays super lean
    # while keeping ALL classified recipes from smaller world kitchens (Turkish, Moroccan, Korean, Vietnamese, Thai, Indian, Chinese, Japanese, Greek, Spanish, Latin, Levantine)!
    PER_KIT_TRAIN_CAP = {
        15: 90_000,   # american
        6:  120_000,  # italian
        7:  80_000,   # french
        10: 90_000,   # mexican
    }
    kit_seen = [0] * 16
    raw_batches = 0
    t0 = time.time()

    with mp.Pool(processes=n_workers) as pool:
        for res in pool.imap_unordered(parse_corbt_batch, batch_iter(), chunksize=2):
            raw_batches += 1
            for row in res:
                k_idx = row[2]
                cap = PER_KIT_TRAIN_CAP.get(k_idx, 120_000)
                if kit_seen[k_idx] < cap:
                    all_rows.append(row)
                    kit_seen[k_idx] += 1
                elif row[11] and kit_seen[k_idx] < cap + 8_000:
                    # Keep extra catalog-clean candidates if needed
                    all_rows.append(row)
                    kit_seen[k_idx] += 1
            if raw_batches % 60 == 0:
                print(f"    processed ~{raw_batches * 8192:,} corbt rows -> kept {len(all_rows):,} classified ({time.time()-t0:.1f}s)")

    print(f"  Finished corbt/all-recipes stream: {len(all_rows):,} classified recipes ({time.time()-t0:.1f}s)")
    return all_rows


def main() -> None:
    t_start = time.time()
    print("=== Step 1: Loading 5 curated open datasets (Eitanli, AllRecipes, Epicurious, Food.com, WorldCuisines) ===")
    curated_raw = BC.load_all_raw_recipes()

    # Parse curated records into the exact same compact tuple format
    # Tuple: (title, norm_key, k_idx, ings, techs, textures, fmt_idx, base_idx, flavor, cook_mins, veg, is_cat_clean, pop, desc, source)
    curated_parsed: List[Tuple] = []
    for rec in curated_raw:
        raw_t = rec["title"]
        title = BC.clean_title(raw_t)
        if len(title) < 4 or len(title) > 64 or BC.JUNK_TITLE_RE.search(title):
            continue
        ings: List[str] = []
        seen: Set[str] = set()
        has_spam_ing = False
        for ri in rec["raw_ings"]:
            if not has_spam_ing and CATALOG_SPAM_ING_RE.search(ri):
                has_spam_ing = True
            ci = T.canonicalize_ingredient(ri)
            if ci and ci not in seen:
                seen.add(ci)
                ings.append(ci)
        if len(ings) < 3:
            continue

        k_id = BC.classify_kitchen(title, rec["raw_cuisine"], ings)
        if k_id is None:
            continue
        k_idx = T.KITCHEN_ID_TO_IDX[k_id]
        techs = T.extract_techniques(title, rec["instructions"], ings)
        textures = T.extract_textures(title, rec["instructions"], ings)
        fmt_idx, base_idx = T.classify_format_and_base(title, ings, techs)
        flavor = T.compute_sensory_profile(ings, techs)
        cook_mins = BC.parse_cook_minutes(rec["total_time"], rec["instructions"])
        veg = T.is_vegetarian_dish(title, ings)

        is_cat_clean = (
            not has_spam_ing
            and not CATALOG_SPAM_TITLE_RE.search(raw_t)
            and not CATALOG_SPAM_TITLE_RE.search(title)
            and not POSSESSIVE_RE.search(title)
            and 5 <= len(title) <= 46
            and 1 <= len(title.split()) <= 7
            and not re.search(r"[:;/\\()\[\]\"0-9]", title)
            and not title.lower().startswith(("how to ", "basic ", "master ", "chef ", "quick ", "my "))
            and len(ings) >= 4
        )
        if is_cat_clean:
            fpat = FOREIGN_CONFLICT.get(k_id)
            if fpat and fpat.search(title):
                is_cat_clean = False

        pop = rec["popularity"] + (1.4 if rec["source"] in ("worldcuisines", "epicurious") else 0.7)
        if 6 <= len(ings) <= 11:
            pop += 0.8
        if 2 <= len(title.split()) <= 4:
            pop += 0.7
        curated_parsed.append((
            title, BC.norm_title_key(title), k_idx, ings, techs, textures,
            fmt_idx, base_idx, flavor, cook_mins, veg, is_cat_clean, pop,
            rec["description"], rec["source"],
        ))
    print(f"  Curated 5-dataset classified recipes: {len(curated_parsed):,}")

    print("\n=== Step 2: Streaming 2.14M corbt/all-recipes Parquet shards ===")
    corbt_parsed = stream_corbt_shards(n_workers=8)

    # Combine counts across curated + corbt
    ing_counter: collections.Counter = collections.Counter()
    kit_counts = [0] * 16
    for row in curated_parsed:
        kit_counts[row[2]] += 1
        for ci in row[3]:
            ing_counter[ci] += 1
    for row in corbt_parsed:
        kit_counts[row[2]] += 1
        for ci in row[3]:
            ing_counter[ci] += 1

    total_classified = len(curated_parsed) + len(corbt_parsed)
    print(f"\n  TOTAL CLASSIFIED TRAINING CORPUS: {total_classified:,} real recipes across 16 kitchens!")
    for k in T.KITCHENS:
        print(f"    {k['code']} {k['id']:11s}: {kit_counts[k['index']]:7,d}")

    # -----------------------------------------------------------------------
    # Step 3: Build unified 580-ingredient vocab + IDF + kitchen specificity
    # -----------------------------------------------------------------------
    print("\n=== Step 3: Building 580-ingredient vocab + 60 craft + 128 char-hash (D_in = 768) ===")
    staple_and_anchor_ings: Set[str] = set()
    for k in T.KITCHENS:
        staple_and_anchor_ings.update(k["staples"])
    for anc in BC.ICONIC_ANCHORS:
        staple_and_anchor_ings.update(anc["ings"])

    selected_ings: List[str] = []
    seen_vocab: Set[str] = set()
    for ing in sorted(staple_and_anchor_ings):
        if ing not in seen_vocab and len(ing) >= 2:
            seen_vocab.add(ing)
            selected_ings.append(ing)
    for ing, cnt in ing_counter.most_common(1500):
        if len(selected_ings) >= 580:
            break
        if ing in seen_vocab:
            continue
        if len(ing) < 2 or len(ing) > 24 or re.search(r"[^a-z\s'-]", ing):
            continue
        if ing in {"salt pepper", "salt and pepper", "pepper"}:
            continue
        if cnt < 25:
            break
        seen_vocab.add(ing)
        selected_ings.append(ing)

    assert len(selected_ings) == 580, f"Expected 580 ingredients, got {len(selected_ings)}"
    ing_to_idx = {ing: i for i, ing in enumerate(selected_ings)}
    D_STRUCT = 580 + len(T.TECHNIQUES) + len(T.DISH_FORMATS) + len(T.TEXTURE_CUES)
    assert D_STRUCT == 640

    # Compute IDF & kitchen-specificity over the entire 600k–900k corpus!
    df_counts = np.ones(D_STRUCT, dtype=np.float64)
    kit_ing_counts = np.ones((16, 580), dtype=np.float64) * 1.0
    kit_totals = np.ones(16, dtype=np.float64) * 10.0

    def accum_stats(rows):
        for r in rows:
            ki = r[2]
            kit_totals[ki] += 1.0
            for ci in r[3]:
                idx = ing_to_idx.get(ci)
                if idx is not None:
                    df_counts[idx] += 1.0
                    kit_ing_counts[ki, idx] += 1.0
            for ti in r[4]:
                df_counts[580 + ti] += 1.0
            df_counts[604 + r[6]] += 1.0
            for txi in r[5]:
                df_counts[620 + txi] += 1.0

    accum_stats(curated_parsed)
    accum_stats(corbt_parsed)

    idf = np.log((total_classified + 1.0) / df_counts) + 1.0
    idf[:580] = np.clip(idf[:580], 1.0, 6.0) / 3.2
    idf[580:604] = 0.85
    idf[604:620] = 1.65
    idf[620:640] = 0.75
    idf = idf.astype(np.float32)

    p_ing_global = (df_counts[:580] / (total_classified + 1.0))[None, :]
    p_ing_given_k = kit_ing_counts / kit_totals[:, None]
    kit_specificity = np.log((p_ing_given_k + 1e-4) / (p_ing_global + 1e-4)).astype(np.float32)

    # -----------------------------------------------------------------------
    # Step 4: Curate ~10,000 museum-grade deduplicated world dishes!
    # -----------------------------------------------------------------------
    print("\n=== Step 4: Curating ~10,000 deduplicated world dishes across 16 kitchens ===")
    catalog: List[Dict] = []
    used_keys: Set[Tuple[int, str]] = set()
    used_titles_lower: Set[str] = set()
    featured_ids: List[int] = []
    FEATURED_NAMES = {
        "Butter Chicken", "Cacio e Pepe", "Pad Thai", "Tonkotsu Ramen",
        "Tacos al Pastor", "Mapo Tofu", "Pho Bo", "Chicken Biryani",
        "Coq au Vin", "Bibimbap",
    }

    def add_to_catalog(entry: Dict, is_featured: bool = False) -> bool:
        t_low = entry["name"].lower()
        nk = BC.norm_title_key(entry["name"])
        ki = entry["kitchen_idx"]
        if t_low in used_titles_lower or (ki, nk) in used_keys:
            return False
        v_ings = [ing_to_idx[i] for i in entry["ings"] if i in ing_to_idx]
        if len(v_ings) < 3:
            return False
        dish_id = len(catalog)
        entry["id"] = dish_id
        entry["ing_ids"] = v_ings[:12]
        # Keep raw_ings for open-vocab char-hash encoding while exposing clean vocab ings!
        entry["all_ings"] = entry["ings"][:16]
        entry["ings"] = [selected_ings[idx] for idx in v_ings[:12]]
        catalog.append(entry)
        used_titles_lower.add(t_low)
        used_keys.add((ki, nk))
        if is_featured:
            featured_ids.append(dish_id)
        return True

    # Anchor iconic classics first
    curated_by_nk: Dict[Tuple[int, str], Tuple] = {}
    for r in curated_parsed:
        key = (r[2], r[1])
        if key not in curated_by_nk or r[12] > curated_by_nk[key][12]:
            curated_by_nk[key] = r

    for anc in BC.ICONIC_ANCHORS:
        ki = T.KITCHEN_ID_TO_IDX[anc["kitchen"]]
        nk = BC.norm_title_key(anc["name"])
        matched = curated_by_nk.get((ki, nk))
        tech_idxs = [T.TECH_TO_IDX[tk] for tk in anc["techs"] if tk in T.TECH_TO_IDX]
        fmt_idx, base_idx = T.classify_format_and_base(anc["name"], anc["ings"], tech_idxs)
        textures = T.extract_textures(anc["name"], anc["blurb"], anc["ings"])
        flavor = T.compute_sensory_profile(anc["ings"], tech_idxs)
        merged_ings = list(anc["ings"])
        if matched is not None:
            for ci in matched[3]:
                if ci not in merged_ings and ci in ing_to_idx and len(merged_ings) < 12:
                    merged_ings.append(ci)
        add_to_catalog({
            "name": anc["name"],
            "kitchen_id": anc["kitchen"],
            "kitchen_idx": ki,
            "ings": merged_ings,
            "techs": tech_idxs,
            "textures": textures,
            "fmt_idx": fmt_idx,
            "base_idx": base_idx,
            "flavor": flavor,
            "cook_mins": anc["cook"],
            "veg": T.is_vegetarian_dish(anc["name"], merged_ings),
            "blurb": anc["blurb"],
            "popularity": 10.0,
        }, is_featured=(anc["name"] in FEATURED_NAMES))

    # Gather all catalog-clean candidates per kitchen (prioritizing curated 5 datasets + cleanest corbt!)
    per_kit_cands: List[List[Tuple]] = [[] for _ in range(16)]
    for r in curated_parsed:
        if r[11]:
            per_kit_cands[r[2]].append((r[12], r[0], r[1], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[13]))
    for r in corbt_parsed:
        if r[11]:
            per_kit_cands[r[2]].append((r[12], r[0], r[1], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], ""))

    # Target ~640 dishes per kitchen -> ~10,000 total world dishes!
    PER_KIT_TARGET = 640
    for k in T.KITCHENS:
        ki = k["index"]
        kid = k["id"]
        pool = per_kit_cands[ki]
        pool.sort(key=lambda x: x[0], reverse=True)

        fmt_kept: Dict[int, List[Set[str]]] = collections.defaultdict(list)
        fmt_counts: collections.Counter = collections.Counter()
        added_k = sum(1 for c in catalog if c["kitchen_idx"] == ki)

        # Two passes: first balanced across formats (cap 95/format), then relax to fill target
        for fmt_cap in (95, 260):
            for item in pool:
                if added_k >= PER_KIT_TARGET:
                    break
                pop, title, nk, ings, techs, textures, fmt_idx, base_idx, flavor, cook_mins, veg, desc = item
                if fmt_counts[fmt_idx] >= fmt_cap:
                    continue
                if (ki, nk) in used_keys or title.lower() in used_titles_lower:
                    continue
                v_ings = [i for i in ings if i in ing_to_idx][:12]
                if len(v_ings) < 4:
                    continue
                ing_set = set(v_ings)
                # Fast near-duplicate suppression against recent dishes in same kitchen+format
                is_dup = False
                for prev in fmt_kept[fmt_idx][-110:]:
                    inter = len(ing_set & prev)
                    union = len(ing_set | prev)
                    if union > 0 and (inter / union) >= 0.80:
                        is_dup = True
                        break
                if is_dup:
                    continue

                tech_labels = [T.TECH_LABELS[ti] for ti in techs[:3]]
                fmt_label = T.FORMAT_LABELS[fmt_idx]
                blurb = BC.clean_blurb(desc, title, fmt_label, tech_labels, v_ings, flavor)
                ok = add_to_catalog({
                    "name": title,
                    "kitchen_id": kid,
                    "kitchen_idx": ki,
                    "ings": ings,
                    "techs": techs[:3],
                    "textures": textures,
                    "fmt_idx": fmt_idx,
                    "base_idx": base_idx,
                    "flavor": flavor,
                    "cook_mins": cook_mins,
                    "veg": veg,
                    "blurb": blurb,
                    "popularity": pop,
                })
                if ok:
                    fmt_kept[fmt_idx].append(ing_set)
                    fmt_counts[fmt_idx] += 1
                    added_k += 1

    print(f"  Final curated V2 catalog: {len(catalog):,} distinct world dishes!")
    cat_k_counts = collections.Counter(d["kitchen_idx"] for d in catalog)
    for k in T.KITCHENS:
        print(f"    {k['code']} {k['id']:11s}: {cat_k_counts[k['index']]:4d} dishes")

    # -----------------------------------------------------------------------
    # Step 5: Encode CSR 640-d struct + int8 128-d char-hash for training & catalog
    # -----------------------------------------------------------------------
    print("\n=== Step 5: Encoding CSR struct [640] + int8 open-vocab char-hash [128] ===")
    # Assemble training list (all curated + all streamed corbt + all catalog dishes)
    HASH_MAX = 0.55
    HASH_SCALE = np.float32(HASH_MAX / 127.0)

    def encode_rows(rows_iter, n_expected: int):
        indptr = np.zeros(n_expected + 1, dtype=np.int32)
        indices_list: List[int] = []
        data_list: List[float] = []
        hash_q = np.zeros((n_expected, 128), dtype=np.int8)
        y_k = np.zeros(n_expected, dtype=np.int64)
        y_f = np.zeros((n_expected, 6), dtype=np.float32)
        y_fmt = np.zeros(n_expected, dtype=np.int64)
        y_b = np.zeros(n_expected, dtype=np.int64)

        for i, r in enumerate(rows_iter):
            k_idx, ings, techs, textures, fmt_idx, base_idx, flavor = r
            feats: Dict[int, float] = {}
            for ci in ings:
                idx = ing_to_idx.get(ci)
                if idx is not None:
                    feats[idx] = float(idf[idx])
            for ti in techs:
                f_id = 580 + ti
                feats[f_id] = float(idf[f_id])
            f_fmt = 604 + fmt_idx
            feats[f_fmt] = float(idf[f_fmt])
            for txi in textures:
                f_tx = 620 + txi
                feats[f_tx] = float(idf[f_tx])

            norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
            for k_f in sorted(feats.keys()):
                indices_list.append(k_f)
                data_list.append(feats[k_f] / norm)
            indptr[i + 1] = len(indices_list)

            # Open-vocab 128-d char 3/4-gram hash over ALL canonicalized ingredients (including OOV!)
            hv = char_ngram_hash_128(ings, scale=HASH_MAX)
            hash_q[i] = np.clip(np.round(hv / HASH_SCALE), -127, 127).astype(np.int8)

            y_k[i] = k_idx
            y_f[i] = flavor
            y_fmt[i] = fmt_idx
            y_b[i] = base_idx

        return (
            np.asarray(data_list, dtype=np.float32),
            np.asarray(indices_list, dtype=np.int32),
            indptr,
            hash_q,
            y_k,
            y_f,
            y_fmt,
            y_b,
        )

    def train_iter():
        for r in curated_parsed:
            yield (r[2], r[3], r[4], r[5], r[6], r[7], r[8])
        for r in corbt_parsed:
            yield (r[2], r[3], r[4], r[5], r[6], r[7], r[8])
        for d in catalog:
            yield (d["kitchen_idx"], d["all_ings"], d["techs"], d["textures"], d["fmt_idx"], d["base_idx"], d["flavor"])

    n_train = len(curated_parsed) + len(corbt_parsed) + len(catalog)
    t_enc = time.time()
    tr_data, tr_indices, tr_indptr, tr_hash_q, y_kit, y_flav, y_fmt, y_base = encode_rows(train_iter(), n_train)
    print(f"  Encoded {n_train:,} training recipes in {time.time()-t_enc:.1f}s (CSR nnz={len(tr_data):,})")

    def cat_iter():
        for d in catalog:
            yield (d["kitchen_idx"], d["all_ings"], d["techs"], d["textures"], d["fmt_idx"], d["base_idx"], d["flavor"])

    cat_data, cat_indices, cat_indptr, cat_hash_q, _, _, _, _ = encode_rows(cat_iter(), len(catalog))

    np.savez(
        OUT_DIR / "train_data_v2.npz",
        tr_data=tr_data,
        tr_indices=tr_indices,
        tr_indptr=tr_indptr,
        tr_hash_q=tr_hash_q,
        hash_scale=HASH_SCALE,
        y_kitchen=y_kit,
        y_flavor=y_flav,
        y_format=y_fmt,
        y_base=y_base,
        cat_data=cat_data,
        cat_indices=cat_indices,
        cat_indptr=cat_indptr,
        cat_hash_q=cat_hash_q,
        idf=idf,
        kit_specificity=kit_specificity,
    )

    browser_synonyms = {
        k: ing_to_idx[v]
        for k, v in T.INGREDIENT_SYNONYMS.items()
        if v in ing_to_idx and k != v
    }
    cat_ing_freq = [0] * 580
    for d in catalog:
        for idx in d["ing_ids"]:
            cat_ing_freq[idx] += 1

    with open(OUT_DIR / "vocab_v2.json", "w") as f:
        json.dump({
            "d_in": 768,
            "d_struct": 640,
            "ingredients": selected_ings,
            "ing_counts": cat_ing_freq,
            "techniques": T.TECH_LABELS,
            "tech_keys": T.TECH_KEYS,
            "formats": T.FORMAT_LABELS,
            "format_keys": T.FORMAT_KEYS,
            "bases": T.BASE_LABELS,
            "base_keys": T.BASE_KEYS,
            "textures": T.TEXTURE_KEYS,
            "synonyms": browser_synonyms,
            "featured_ids": featured_ids,
        }, f)

    # Strip temporary all_ings before saving catalog_v2.json
    for d in catalog:
        d.pop("all_ings", None)
    with open(OUT_DIR / "catalog_v2.json", "w") as f:
        json.dump(catalog, f)

    print(f"\n[DONE] Built V2 corpus ({n_train:,} training recipes, {len(catalog):,} catalog dishes) in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
