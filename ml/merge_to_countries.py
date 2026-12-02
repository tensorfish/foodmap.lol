#!/usr/bin/env python3
"""
Merge all 453 sub-regional leaves in `ml/processed_v9/` into the 213 countries
only (`ml/processed_v9_countries/`), recomputing country-level ingredient
specificity (`reg_specificity` [213, 1024]) and catalog specificity (`cat_reg_spec`)
across the full training corpus before retraining FlavorNet-V9.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "processed_v9"
OUT_DIR = BASE_DIR / "processed_v9_countries"
HIER_PATH = BASE_DIR / "WORLD_HIERARCHY_V9.json"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hier = json.loads(HIER_PATH.read_text(encoding="utf-8"))
    old_leaves = json.loads((SRC_DIR / "leaves_v9.json").read_text(encoding="utf-8"))
    vocab = json.loads((SRC_DIR / "vocab_v9.json").read_text(encoding="utf-8"))
    catalog = json.loads((SRC_DIR / "catalog_v9.json").read_text(encoding="utf-8"))
    npz = np.load(SRC_DIR / "train_data_v9.npz")

    countries = hier["countries"]
    n_countries = len(countries)
    country_to_idx = {c["id"]: i for i, c in enumerate(countries)}
    n_ing = len(vocab["ingredients"])

    # Aggregate keywords, signatureIngredients, and iconicDishes from every child leaf into its parent country
    agg_kw = [[] for _ in range(n_countries)]
    agg_sig = [[] for _ in range(n_countries)]
    agg_iconic = [[] for _ in range(n_countries)]

    old_leaf_to_cidx = []
    for lf in old_leaves:
        cid = lf["countryId"]
        cidx = country_to_idx[cid]
        old_leaf_to_cidx.append(cidx)
        agg_kw[cidx].extend(lf.get("keywords") or [])
        agg_sig[cidx].extend(lf.get("signatureIngredients") or [])
        agg_iconic[cidx].extend(lf.get("iconicDishes") or [])

    new_leaves = []
    for cidx, c in enumerate(countries):
        kws = list(dict.fromkeys((c.get("keywords") or []) + agg_kw[cidx]))
        sigs = list(dict.fromkeys((c.get("signatureIngredients") or []) + agg_sig[cidx]))
        icons = list(dict.fromkeys((c.get("iconicDishes") or []) + agg_iconic[cidx]))
        new_leaves.append({
            "id": c["id"],
            "name": c["name"],
            "shortName": c["shortName"],
            "city": c["name"],
            "lat": c["lat"],
            "lon": c["lon"],
            "countryId": c["id"],
            "countryName": c["name"],
            "iso2": c["iso2"],
            "flag": c["flag"],
            "continent": c["continent"],
            "tier": "country",
            "prominence": c.get("prominence", 3),
            "keywords": kws,
            "signatureIngredients": sigs,
            "iconicDishes": icons,
        })

    # Remap training targets: y_region := y_country (exact 0..212!)
    y_country = npz["y_country"].astype(np.int32)
    y_region = y_country.copy()

    # Recompute country-level ingredient specificity reg_specificity [n_countries, n_ing]
    tr_indptr = npz["tr_indptr"]
    tr_indices = npz["tr_indices"]
    n_train = len(y_country)

    country_ing_counts = np.zeros((n_countries, n_ing), dtype=np.float64)
    country_totals = np.ones(n_countries, dtype=np.float64)
    global_ing_counts = np.ones(n_ing, dtype=np.float64)

    for row in range(n_train):
        ci = int(y_country[row])
        country_totals[ci] += 1.0
        s = int(tr_indptr[row])
        e = int(tr_indptr[row + 1])
        for p in range(s, e):
            feat = int(tr_indices[p])
            if feat < n_ing:
                country_ing_counts[ci, feat] += 1.0
                global_ing_counts[feat] += 1.0
            else:
                break

    p_global = (global_ing_counts / (n_train + 1.0))[None, :]
    p_given_c = country_ing_counts / country_totals[:, None]
    reg_specificity = np.log((p_given_c + 1e-4) / (p_global + 1e-4)).astype(np.float32)

    # Remap catalog dishes from sub-region reg_idx -> country index (0..212) and recompute cat_reg_spec
    country_sig_sets = [set(lf["signatureIngredients"]) for lf in new_leaves]
    country_kw_regex = []
    for lf in new_leaves:
        toks = [re.escape(w) for w in lf["keywords"] if isinstance(w, str) and len(w) >= 4][:40]
        toks.append(re.escape(lf["name"]))
        country_kw_regex.append(re.compile(r"\b(?:" + "|".join(toks) + r")\b", re.IGNORECASE))

    cat_reg_spec = np.zeros(len(catalog), dtype=np.float32)
    cat_counts = np.zeros(n_countries, dtype=np.int32)
    for idx_d, d in enumerate(catalog):
        cidx = old_leaf_to_cidx[d["reg_idx"]]
        d["reg_idx"] = cidx
        cat_counts[cidx] += 1

        ing_ids = d.get("ing_ids") or []
        pos_specs = [float(reg_specificity[cidx, iid]) for iid in ing_ids if iid < n_ing and reg_specificity[cidx, iid] > 0]
        mean_spec = math.tanh((sum(pos_specs) / max(1, len(pos_specs))) / 1.8) if pos_specs else 0.0
        sig_hits = len(set(d.get("ings") or []) & country_sig_sets[cidx])
        sig_score = min(1.0, sig_hits / 2.5)
        title_native = 1.0 if country_kw_regex[cidx].search(d["name"]) else 0.0
        cat_reg_spec[idx_d] = float(np.clip(0.45 * title_native + 0.35 * mean_spec + 0.20 * sig_score, 0.0, 1.0))

    # Save updated npz
    out_npz = {k: npz[k] for k in npz.files}
    out_npz["y_region"] = y_region
    out_npz["reg_specificity"] = reg_specificity
    out_npz["cat_reg_spec"] = cat_reg_spec
    np.savez(OUT_DIR / "train_data_v9.npz", **out_npz)

    # Save updated vocab, catalog, leaves
    vocab["n_regions"] = n_countries
    vocab["n_countries"] = n_countries
    (OUT_DIR / "vocab_v9.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "catalog_v9.json").write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "leaves_v9.json").write_text(json.dumps(new_leaves, ensure_ascii=False), encoding="utf-8")

    smallest = sorted(((int(cat_counts[i]), countries[i]["id"]) for i in range(n_countries)))[:8]
    largest = sorted(((int(cat_counts[i]), countries[i]["id"]) for i in range(n_countries)), reverse=True)[:8]
    print(f"[DONE] Merged {len(old_leaves)} leaves -> {n_countries} countries-only in {OUT_DIR}")
    print(f"  Catalog dishes: {len(catalog):,} | Train rows: {n_train:,}")
    print(f"  Smallest countries: {', '.join(f'{c}={n}' for n, c in smallest)}")
    print(f"  Largest countries:  {', '.join(f'{c}={n}' for n, c in largest)}")


if __name__ == "__main__":
    main()
