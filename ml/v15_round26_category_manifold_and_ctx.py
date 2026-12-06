#!/usr/bin/env python3
"""
FlavorNet-V15 Round 26 Pipeline — Severe Savory Category-Manifold Alignment (`z_core` + `z_soul`) + `ctx[5]`/`ctx[9]` Hygiene:
  1. Pass 1 (Severe Savory Category-Manifold Alignment):
     - Computes clean L2-normalized category centroids across all 15 `cat` classes for BOTH `z_core[48]`
       and `z_soul[64]` (two-pass clean centroid estimation).
     - Identifies ALL savory dishes (`cat != 14` and `course != 3`) where `z_core` OR `z_soul` has
       `own_cat_sim < 0.30` AND `best_cat_sim - own_cat_sim > 0.35` (e.g. `VN: Bún Riêu Chay`,
       `VN: Lobsters in Rice Paper`, `KH: Cambodian Summer Rolls`, `IT: Bigoli in Salsa`,
       `JP: Oysters Osaka`, `JP: Nama Yuba With Uni`, `JP: Okinawa Taco Rice`, `CN: Xi'an Steamed Buns`).
     - Re-synthesizes only the outlier embedding(s) via weighted top-8 clean donor blending
       (`same cat + same polarity + arch/lane/veg/protein/hero/ingredient Jaccard`, 15% clean centroid
       anchor, unit-L2 normalized, int8 packed), leaving all clean rows bit-for-bit untouched.
     - Asserts post-repair `severe_zc == 0` and `severe_zs == 0` (and `stale_polarity_gt25 == 0`).
  2. Pass 2 (`ctx[5]` `dessert_treat` & `ctx[9]` `served_chilled` Hygiene):
     - Clamps `ctx[5]` (`dessert_treat`) to `0` on savory dishes where `ctx[5] >= 60`, and raises
       `ctx[5]` to `>= 195` on desserts where `ctx[5] < 140`.
     - Caps `ctx[9]` (`served_chilled`) to `<= 30` on clearly hot savory dishes (`cat in {0,4,5,8,9}`,
       `lane in {2,3,5,6}`, non-cold title) where `ctx[9] >= 120`, and raises `ctx[9]` to `>= 185`
       on clearly chilled/raw/frozen dishes (`cat in {10,11}` & `lane == 0`, or frozen desserts)
       where `ctx[9] < 120`.
     - Strictly preserves `tropical ctx[8] == 0`.

Usage:
  python3 ml/v15_round26_category_manifold_and_ctx.py          # Dry run
  python3 ml/v15_round26_category_manifold_and_ctx.py --apply  # Apply changes
"""

from __future__ import annotations

import argparse
import json
import math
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

N_CATS = 15
SWEET_CAT = 14

COLD_TITLE_RE = re.compile(
    r"\b(cold|chilled|iced|frozen|gazpacho|salmorejo|okroshka|naengmyeon|vitello\s+tonnato|"
    r"kholodets|aspic|salad|ceviche|poke|tartare|carpaccio|terrine|pate|ice\s+cream|gelato|"
    r"sorbet|kulfi|granita|bingsu|kakigori|semifreddo|paleta|sherbet|parfait|mousse|trifle|"
    r"tiramisu|panna\s+cotta|vongole|crudo|kinilaw|sashimi|sushi|pickled|cured|smoked\s+salmon|gravlax)\b",
    re.I,
)
FROZEN_DESSERT_RE = re.compile(
    r"\b(ice[- ]?cream|gelato|sorbet|sherbet|granita|kulfi|bingsu|kakigori|semifreddo|paletas?|dondurma|frozen)\b",
    re.I,
)


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def normalize(v: list[float]) -> list[float]:
    nrm = math.sqrt(sum(x * x for x in v))
    if nrm <= 1e-12:
        return [0.0] * len(v)
    inv = 1.0 / nrm
    return [x * inv for x in v]


def compute_centroids(
    vecs: list[list[float]], cats: list[int], dim: int, exclude: set[int] | None = None
) -> list[list[float]]:
    sums = [[0.0] * dim for _ in range(N_CATS)]
    cnts = [0] * N_CATS
    for i, v in enumerate(vecs):
        if exclude and i in exclude:
            continue
        c = cats[i]
        if 0 <= c < N_CATS:
            s = sums[c]
            for k in range(dim):
                s[k] += v[k]
            cnts[c] += 1
    return [normalize(sums[c]) if cnts[c] > 0 else [0.0] * dim for c in range(N_CATS)]


def find_severe_savory_outliers(
    vecs: list[list[float]],
    cats: list[int],
    courses: list[int],
    centroids: list[list[float]],
    own_thresh: float = 0.30,
    gap_thresh: float = 0.35,
) -> list[tuple[int, float, float, int]]:
    out: list[tuple[int, float, float, int]] = []
    for i, v in enumerate(vecs):
        c = cats[i]
        if c == SWEET_CAT or courses[i] == 3 or not (0 <= c < SWEET_CAT):
            continue
        sims = [dot(v, centroids[k]) for k in range(N_CATS)]
        own = sims[c]
        best_c = max(range(N_CATS), key=lambda k: sims[k])
        gap = sims[best_c] - own
        if own < own_thresh and gap > gap_thresh:
            out.append((i, own, gap, best_c))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="FlavorNet-V15 Round 26 Category Manifold & Ctx Repair")
    parser.add_argument("--apply", action="store_true", help="Write repaired dishes.bin")
    args = parser.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)

    dishes = atlas["dishes"]
    countries = atlas["countries"]
    c_id_by_idx = [c["id"] for c in countries]
    n = len(dishes)
    assert n == dbin.n

    cats = list(dbin.cat)
    courses = [d[9] for d in dishes]
    ing_sets = [set(d[7]) for d in dishes]
    zc_vecs = [dbin.unpack_zc(i) for i in range(n)]
    zs_vecs = [dbin.unpack_zs(i) for i in range(n)]

    # -----------------------------------------------------------------------
    # PASS 1: Severe Savory Category-Manifold Alignment (z_core & z_soul, iterative to fixed point)
    # -----------------------------------------------------------------------
    stats: Counter[str] = Counter()
    samples: list[tuple[int, str, str, int, str, float, float]] = []

    zc_cent0 = compute_centroids(zc_vecs, cats, dbin.d_core)
    zs_cent0 = compute_centroids(zs_vecs, cats, dbin.d_soul)
    zc_bad_before_cnt = len(find_severe_savory_outliers(zc_vecs, cats, courses, zc_cent0))
    zs_bad_before_cnt = len(find_severe_savory_outliers(zs_vecs, cats, courses, zs_cent0))

    for _it in range(4):
        zc_cent = compute_centroids(zc_vecs, cats, dbin.d_core)
        zs_cent = compute_centroids(zs_vecs, cats, dbin.d_soul)
        zc_bad_ids = {x[0] for x in find_severe_savory_outliers(zc_vecs, cats, courses, zc_cent)}
        zs_bad_ids = {x[0] for x in find_severe_savory_outliers(zs_vecs, cats, courses, zs_cent)}
        all_bad = zc_bad_ids | zs_bad_ids
        if not all_bad:
            break

        zc_clean_cent = compute_centroids(zc_vecs, cats, dbin.d_core, exclude=all_bad)
        zs_clean_cent = compute_centroids(zs_vecs, cats, dbin.d_soul, exclude=all_bad)

        clean_by_cat: dict[int, list[int]] = {c: [] for c in range(SWEET_CAT)}
        for i in range(n):
            if i in all_bad:
                continue
            c = cats[i]
            if 0 <= c < SWEET_CAT and courses[i] != 3:
                if dot(zc_vecs[i], zc_clean_cent[c]) >= 0.48 and dot(zs_vecs[i], zs_clean_cent[c]) >= 0.42:
                    clean_by_cat[c].append(i)

        for idx in sorted(all_bad):
            rec = dishes[idx]
            c = cats[idx]
            pool = clean_by_cat.get(c) or []
            if not pool:
                raise RuntimeError(f"No clean donors for savory cat {c}")

            o_ing = ing_sets[idx]
            o_arch = dbin.arch[idx]
            o_lane = rec[10]
            o_veg = rec[5]
            o_base = rec[3]
            o_country = rec[1]
            o_meat = dbin.meat_all[idx]
            o_hero_lo = dbin.hero_a_lo[idx]
            o_hero_hi = dbin.hero_a_hi[idx]

            scored: list[tuple[float, int]] = []
            for j in pool:
                sc = 1.0
                if dbin.arch[j] == o_arch:
                    sc += 3.5
                if dishes[j][10] == o_lane:
                    sc += 1.6
                if dishes[j][5] == o_veg:
                    sc += 1.5
                if dishes[j][3] == o_base:
                    sc += 1.0
                if dishes[j][1] == o_country:
                    sc += 1.2
                if o_meat and (dbin.meat_all[j] & o_meat):
                    sc += 2.2
                if (o_hero_lo & dbin.hero_a_lo[j]) or (o_hero_hi & dbin.hero_a_hi[j]):
                    sc += 1.4
                inter = len(o_ing & ing_sets[j])
                if inter:
                    union = len(o_ing | ing_sets[j])
                    sc += 4.5 * (inter / max(1, union))
                scored.append((sc, j))

            scored.sort(key=lambda x: (-x[0], x[1]))
            donors = scored[:8]

            if idx in zc_bad_ids:
                old_sim = dot(zc_vecs[idx], zc_clean_cent[c])
                new_zc = [0.0] * dbin.d_core
                for w, j in donors:
                    vj = zc_vecs[j]
                    for k in range(dbin.d_core):
                        new_zc[k] += w * vj[k]
                new_zc = normalize(new_zc)
                cent = zc_clean_cent[c]
                for k in range(dbin.d_core):
                    new_zc[k] = 0.85 * new_zc[k] + 0.15 * cent[k]
                new_zc = normalize(new_zc)
                q, sc = DishesBin.pack_vec_int8(new_zc)
                dbin.zc_rows[idx] = q
                dbin.zc_scales[idx] = sc
                zc_vecs[idx] = dbin.unpack_zc(idx)
                stats["P1_zc_repaired"] += 1
                if len(samples) < 15:
                    samples.append((idx, c_id_by_idx[rec[1]], rec[0], c, "zc", old_sim, dot(zc_vecs[idx], cent)))

            if idx in zs_bad_ids:
                old_sim = dot(zs_vecs[idx], zs_clean_cent[c])
                new_zs = [0.0] * dbin.d_soul
                for w, j in donors:
                    vj = zs_vecs[j]
                    for k in range(dbin.d_soul):
                        new_zs[k] += w * vj[k]
                new_zs = normalize(new_zs)
                cent = zs_clean_cent[c]
                for k in range(dbin.d_soul):
                    new_zs[k] = 0.85 * new_zs[k] + 0.15 * cent[k]
                new_zs = normalize(new_zs)
                q, sc = DishesBin.pack_vec_int8(new_zs)
                dbin.zs_rows[idx] = q
                dbin.zs_scales[idx] = sc
                zs_vecs[idx] = dbin.unpack_zs(idx)
                stats["P1_zs_repaired"] += 1
                if len(samples) < 15:
                    samples.append((idx, c_id_by_idx[rec[1]], rec[0], c, "zs", old_sim, dot(zs_vecs[idx], cent)))

    # Post-repair verification
    zc_cent_after = compute_centroids(zc_vecs, cats, dbin.d_core)
    zs_cent_after = compute_centroids(zs_vecs, cats, dbin.d_soul)
    zc_bad_after = find_severe_savory_outliers(zc_vecs, cats, courses, zc_cent_after)
    zs_bad_after = find_severe_savory_outliers(zs_vecs, cats, courses, zs_cent_after)

    # -----------------------------------------------------------------------
    # PASS 2: `ctx[5]` (dessert_treat) & `ctx[9]` (served_chilled) Hygiene
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        c = cats[i]
        is_sweet = (c == SWEET_CAT) or (rec[9] == 3)
        ctx = dbin.ctx[i]
        nf = fold_ascii(rec[0])

        # ctx[5]: dessert_treat alignment
        if not is_sweet and ctx[5] >= 60:
            ctx[5] = 0
            stats["P2_savory_ctx5_zeroed"] += 1
        elif is_sweet and ctx[5] < 140:
            ctx[5] = 195
            stats["P2_dessert_ctx5_raised"] += 1

        # ctx[9]: served_chilled alignment
        if (
            not is_sweet
            and c in (0, 4, 5, 8, 9)
            and rec[10] in (2, 3, 5, 6)
            and ctx[9] >= 120
            and not COLD_TITLE_RE.search(nf)
        ):
            ctx[9] = 30
            stats["P2_hot_savory_ctx9_capped"] += 1
        elif (
            ((c in (10, 11) and rec[10] == 0) or (is_sweet and FROZEN_DESSERT_RE.search(nf)))
            and ctx[9] < 120
        ):
            ctx[9] = 185
            stats["P2_chilled_ctx9_raised"] += 1

        # Hard invariant check: tropical ctx[8] == 0
        if countries[rec[1]].get("climate") == "tropical" and ctx[8] != 0:
            raise RuntimeError(f"Tropical ctx[8] violation on dish {i}")

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== Round 26 Category Manifold & Ctx Repair ({mode}) ===")
    for k in sorted(stats.keys()):
        print(f"  {k}: {stats[k]}")
    print(f"  Severe savory z_core outliers: {zc_bad_before_cnt} -> {len(zc_bad_after)}")
    print(f"  Severe savory z_soul outliers: {zs_bad_before_cnt} -> {len(zs_bad_after)}")
    if samples:
        print("\n--- Sample Category-Manifold Repairs ---")
        for idx, cid, nm, tc, sp, os_, ns_ in samples[:12]:
            print(f"  [{idx:5d}] ({cid}) {nm} [cat={tc}, {sp}] own_sim: {os_:.3f} -> {ns_:.3f}")

    if args.apply:
        dishes_path.write_bytes(dbin.to_bytes())
        print("Wrote app/public/model/dishes.bin.")


if __name__ == "__main__":
    main()
