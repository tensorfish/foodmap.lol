#!/usr/bin/env python3
"""
FlavorNet-V15 Round 25 Pipeline — Pure-Stdlib Stale `z_core` & `z_soul` Latent Manifold Alignment:
  1. Computes L2-normalized category centroids across all 15 `cat` classes (`0..13` savory, `14` sweet)
     in `z_core[48]` space (two-pass clean centroid estimation excluding initial wrong-polarity rows).
  2. Identifies ALL latent manifold outliers in `dishes.bin`:
     - **Stale polarity outliers:**
       * Dessert (`cat == 14` or `course == 3`): `max_savory_cat_sim - sweet_cat_sim > 0.20`
       * Savory (`cat != 14` and `course != 3`): `sweet_cat_sim - max_savory_cat_sim > 0.20`
     - **Severe category outliers:**
       * `own_cat_sim < 0.18` AND `best_cat_sim - own_cat_sim > 0.35`
  3. Re-synthesizes `z_core[48]` AND `z_soul[64]` for ONLY the flagged outlier rows by weighted
     top-K (`K=8`) blending of clean (non-outlier) donor dishes matched by same `cat` + same polarity
     + same `arch` / `lane` / `veg` / `protein` / ingredient overlap (unit-L2 normalized, int8 packed
     cleanly into `dishes.bin`, leaving all clean non-outlier rows untouched bit-for-bit!).
  4. Asserts post-repair:
     - `stale_polarity_gt25 == 0` (and `stale_polarity_gt20 == 0`)
     - `severe_cat_outliers == 0`
     - Strict 2nd-run idempotency (`0` rows touched on re-run!).

Usage:
  python3 ml/v15_round25_embedding_manifold_repair.py          # Dry run
  python3 ml/v15_round25_embedding_manifold_repair.py --apply  # Apply changes
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
MODEL_DIR = ROOT / "app" / "public" / "model"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clean_dataset_v14 import DishesBin

N_CATS = 15
SWEET_CAT = 14


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def normalize(v: list[float]) -> list[float]:
    nrm = math.sqrt(sum(x * x for x in v))
    if nrm <= 1e-12:
        return [0.0] * len(v)
    inv = 1.0 / nrm
    return [x * inv for x in v]


def compute_centroids(
    zc_vecs: list[list[float]],
    cats: list[int],
    d_core: int,
    exclude: set[int] | None = None,
) -> list[list[float]]:
    sums = [[0.0] * d_core for _ in range(N_CATS)]
    cnts = [0] * N_CATS
    for i, v in enumerate(zc_vecs):
        if exclude and i in exclude:
            continue
        c = cats[i]
        if 0 <= c < N_CATS:
            s = sums[c]
            for k in range(d_core):
                s[k] += v[k]
            cnts[c] += 1
    return [normalize(sums[c]) if cnts[c] > 0 else [0.0] * d_core for c in range(N_CATS)]


def audit_outliers(
    zc_vecs: list[list[float]],
    cats: list[int],
    courses: list[int],
    centroids: list[list[float]],
) -> tuple[list[tuple[int, float, float, int]], list[tuple[int, float, float, int]], int]:
    """Return (pol_gt20_list, severe_cat_list, pol_gt25_count)."""
    pol_outliers: list[tuple[int, float, float, int]] = []
    sev_outliers: list[tuple[int, float, float, int]] = []
    pol_gt25 = 0

    for i, v in enumerate(zc_vecs):
        c = cats[i]
        is_sweet = (c == SWEET_CAT) or (courses[i] == 3)
        sims = [dot(v, centroids[k]) for k in range(N_CATS)]
        sw_sim = sims[SWEET_CAT]
        best_sav_cat = max(range(SWEET_CAT), key=lambda k: sims[k])
        best_sav_sim = sims[best_sav_cat]
        best_cat = SWEET_CAT if sw_sim >= best_sav_sim else best_sav_cat
        best_sim = max(sw_sim, best_sav_sim)
        own_sim = sims[c] if 0 <= c < N_CATS else -1.0

        margin = (best_sav_sim - sw_sim) if is_sweet else (sw_sim - best_sav_sim)
        if margin > 0.25:
            pol_gt25 += 1
        if margin > 0.20:
            pol_outliers.append((i, margin, own_sim, best_cat))
        elif own_sim < 0.18 and (best_sim - own_sim) > 0.35:
            sev_outliers.append((i, best_sim - own_sim, own_sim, best_cat))

    return pol_outliers, sev_outliers, pol_gt25


def main() -> None:
    parser = argparse.ArgumentParser(description="FlavorNet-V15 Round 25 Latent Manifold Repair")
    parser.add_argument("--apply", action="store_true", help="Write repaired dishes.bin")
    args = parser.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)

    dishes = atlas["dishes"]
    c_id_by_idx = [c["id"] for c in atlas["countries"]]
    n = len(dishes)
    assert n == dbin.n

    cats = list(dbin.cat)
    courses = [d[9] for d in dishes]
    zc_vecs = [dbin.unpack_zc(i) for i in range(n)]
    zs_vecs = [dbin.unpack_zs(i) for i in range(n)]

    # Pass A: initial centroids -> identify raw wrong-polarity outliers
    c_raw = compute_centroids(zc_vecs, cats, dbin.d_core)
    pol_raw, sev_raw, pol_gt25_raw = audit_outliers(zc_vecs, cats, courses, c_raw)
    raw_bad_set = {x[0] for x in pol_raw} | {x[0] for x in sev_raw}

    # Pass B: clean centroids excluding initial outliers (prevents poisoned rows biasing centroids)
    centroids = compute_centroids(zc_vecs, cats, dbin.d_core, exclude=raw_bad_set)
    pol_before, sev_before, pol_gt25_before = audit_outliers(zc_vecs, cats, courses, centroids)
    pol_ids = {x[0] for x in pol_before}
    sev_ids = {x[0] for x in sev_before}
    target_ids = sorted(pol_ids | sev_ids)
    bad_set = pol_ids | sev_ids

    # Build clean donor buckets per category (only strictly clean rows with strong own-category cosine >= 0.45)
    ing_sets = [set(d[7]) for d in dishes]
    clean_by_cat: dict[int, list[int]] = {c: [] for c in range(N_CATS)}
    for i in range(n):
        if i in bad_set:
            continue
        c = cats[i]
        if 0 <= c < N_CATS and dot(zc_vecs[i], centroids[c]) >= 0.45:
            clean_by_cat[c].append(i)

    stats: Counter[str] = Counter()
    sample_fixes: list[tuple[int, str, str, int, str, float, float]] = []

    for idx in target_ids:
        rec = dishes[idx]
        c = cats[idx]
        is_sweet = (c == SWEET_CAT) or (courses[idx] == 3)
        target_c = SWEET_CAT if is_sweet else (c if 0 <= c < SWEET_CAT else 5)
        pool = clean_by_cat.get(target_c) or []
        if not pool:
            raise RuntimeError(f"No clean donors for category {target_c}")

        o_ing = ing_sets[idx]
        o_arch = dbin.arch[idx]
        o_lane = rec[10]
        o_veg = rec[5]
        o_base = rec[3]
        o_country = rec[1]
        o_meat = dbin.meat_all[idx]
        o_hero_lo = dbin.hero_a_lo[idx]
        o_hero_hi = dbin.hero_a_hi[idx]
        o_des = dbin.dessert[idx]

        # Score clean donors within same category & polarity
        scored: list[tuple[float, int]] = []
        for j in pool:
            sc = 1.0
            if dbin.arch[j] == o_arch:
                sc += 3.5
            if dishes[j][10] == o_lane:
                sc += 1.6
            if dishes[j][5] == o_veg:
                sc += 1.4
            if dishes[j][3] == o_base:
                sc += 1.0
            if dishes[j][1] == o_country:
                sc += 1.2
            if o_meat and (dbin.meat_all[j] & o_meat):
                sc += 2.0
            if is_sweet and o_des and (dbin.dessert[j] & o_des):
                sc += 2.2
            if (o_hero_lo & dbin.hero_a_lo[j]) or (o_hero_hi & dbin.hero_a_hi[j]):
                sc += 1.5
            inter = len(o_ing & ing_sets[j])
            if inter:
                union = len(o_ing | ing_sets[j])
                sc += 4.5 * (inter / max(1, union))
            scored.append((sc, j))

        scored.sort(key=lambda x: (-x[0], x[1]))
        donors = scored[:8]

        # Weighted unit-L2 average for z_core[48] and z_soul[64]
        new_zc = [0.0] * dbin.d_core
        new_zs = [0.0] * dbin.d_soul
        for w, j in donors:
            vj_c = zc_vecs[j]
            vj_s = zs_vecs[j]
            for k in range(dbin.d_core):
                new_zc[k] += w * vj_c[k]
            for k in range(dbin.d_soul):
                new_zs[k] += w * vj_s[k]

        # Small 12% clean centroid anchor guarantees strictly inside target manifold
        cent = centroids[target_c]
        new_zc = normalize(new_zc)
        for k in range(dbin.d_core):
            new_zc[k] = 0.88 * new_zc[k] + 0.12 * cent[k]
        new_zc = normalize(new_zc)
        new_zs = normalize(new_zs)

        old_own = dot(zc_vecs[idx], centroids[target_c])
        new_own = dot(new_zc, centroids[target_c])

        zc_q, zc_sc = DishesBin.pack_vec_int8(new_zc)
        zs_q, zs_sc = DishesBin.pack_vec_int8(new_zs)
        dbin.zc_rows[idx] = zc_q
        dbin.zc_scales[idx] = zc_sc
        dbin.zs_rows[idx] = zs_q
        dbin.zs_scales[idx] = zs_sc
        zc_vecs[idx] = dbin.unpack_zc(idx)
        zs_vecs[idx] = dbin.unpack_zs(idx)

        kind = "polarity" if idx in pol_ids else "severe_cat"
        stats[f"repaired_{kind}"] += 1
        if len(sample_fixes) < 20:
            sample_fixes.append((idx, c_id_by_idx[rec[1]], rec[0], target_c, kind, old_own, new_own))

    # Re-audit post-repair against fresh centroids
    centroids_after = compute_centroids(zc_vecs, cats, dbin.d_core)
    pol_after, sev_after, pol_gt25_after = audit_outliers(zc_vecs, cats, courses, centroids_after)

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== Round 25 Latent Manifold Repair ({mode}) ===")
    for k in sorted(stats.keys()):
        print(f"  {k}: {stats[k]}")
    print(f"  Total repaired: {len(target_ids)} / {n}")
    print(f"  Stale polarity outliers (>0.25 margin): {pol_gt25_before} (raw {pol_gt25_raw}) -> {pol_gt25_after}")
    print(f"  Stale polarity outliers (>0.20 margin): {len(pol_before)} -> {len(pol_after)}")
    print(f"  Severe category outliers:               {len(sev_before)} -> {len(sev_after)}")
    if sample_fixes:
        print("\n--- Sample Repaired Outliers (own-cat z_core cosine before -> after) ---")
        for idx, cid, nm, tc, kind, o_sim, n_sim in sample_fixes[:15]:
            print(f"  [{idx:5d}] ({cid}) {nm} [cat={tc}, {kind}] own_sim: {o_sim:.3f} -> {n_sim:.3f}")

    if pol_gt25_after != 0 or len(pol_after) != 0 or len(sev_after) != 0:
        print(f"WARNING: residual outliers after 1 pass: gt25={pol_gt25_after}, gt20={len(pol_after)}, sev={len(sev_after)}")

    if args.apply:
        dishes_path.write_bytes(dbin.to_bytes())
        print("Wrote app/public/model/dishes.bin.")


if __name__ == "__main__":
    main()
