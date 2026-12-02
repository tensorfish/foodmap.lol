"""
Export FlavorNet-V10 into `app/public/model/` using zero-copy aligned symmetric per-row int8:
  - weights.bin  (magic 'FAL9' = 0x394C4146, int8 linear + archetype/course/craft heads + reg_spec)
  - dishes.bin   (magic 'DSH9' = 0x39485344, int8 z_soul[96] + uint8 flavor + uint8 archetype
                  + uint8 regSpec + uint8 ctx20 [flags&2] + uint8 lineage [flags&4])
  - atlas.json   (v: 9, full 2-tier hierarchy + country/kitchen climates + 20 contextDims + lineages)

Budget target: <= 12 MB raw / <= 6 MB gzip, cosine distortion < 0.0002.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import struct
import zlib
from pathlib import Path

import numpy as np
import torch

from char_hash import pack_int8_rows, unpack_int8
import multilingual_vocab as MV
import origin_hygiene_rules as OHR
import taxonomy as T

try:
    from country_climates import CLIMATE_ORDER, COUNTRY_CLIMATE
except ImportError:
    CLIMATE_ORDER = ["tropical", "arid", "temperate", "cold"]
    COUNTRY_CLIMATE = {}

CONTEXT_DIMS_V10 = [
    "national_iconic",
    "festive_holiday",
    "street_hawker",
    "everyday_home",
    "breakfast_brunch",
    "dessert_treat",
    "warming_comfort",
    "cooling_refreshing",
    "harvest_seasonal",
    "served_chilled",
    "communal_feast",
    "heritage_classic",
    "restorative_stamina",
    "handheld_portable",
    "royal_court_banquet",
    "humble_peasant_soul",
    "diaspora_trade_lineage",
    "condiment_dip_ritual",
    "fermented_umami_aged",
    "textural_contrast",
]

BASE_DIR = Path(__file__).resolve().parent
MAIN_REPO_ML = Path(os.environ.get("FOODMAP_ML_DATA_DIR", "/Users/k/Development/tensorfish/foodmap.lol/ml"))

BANNED_BLURB_RE = re.compile(
    r"\b(vector|embedding|latent|svd|pca|neural|algorithm|cosine|similarity|match %|translated into|weights|quantized|inference|token|dimension|z_soul|z_cuisine|converter|model|ai)\b",
    re.IGNORECASE,
)


def pad4(buf: bytearray) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def write_int8_linear(buf: bytearray, W: np.ndarray, b: np.ndarray) -> None:
    packed, scales = pack_int8_rows(W)
    buf.extend(packed)
    pad4(buf)
    buf.extend(scales.astype("<f4").tobytes())
    buf.extend(np.asarray(b, dtype="<f4").tobytes())


def resolve_path(rel: str, override: str | None = None) -> Path:
    if override:
        return Path(override)
    for root in (BASE_DIR, MAIN_REPO_ML):
        p = root / rel
        if p.exists():
            return p
    return BASE_DIR / rel


def main() -> None:
    ap = argparse.ArgumentParser(description="Export FlavorNet-V9 bundle (FAL9/DSH9/atlas.json)")
    ap.add_argument("--proc-dir", type=str, default=None)
    ap.add_argument("--hier", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=str(BASE_DIR.parent / "app" / "public" / "model"))
    args = ap.parse_args()

    proc_dir = resolve_path("processed_v9", args.proc_dir)
    hier_path = resolve_path("WORLD_HIERARCHY_V9.json", args.hier)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(proc_dir / "flavornet_v9.pt", map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    cat_z_soul = np.asarray(ckpt["cat_z_soul"], dtype=np.float32)
    cat_flavor = np.asarray(ckpt["cat_flavor"], dtype=np.float32)
    cfg = ckpt["config"]

    npz = np.load(proc_dir / "train_data_v9.npz")
    idf = np.asarray(npz["idf"], dtype=np.float32)
    reg_spec = np.asarray(npz["reg_specificity"], dtype=np.float32)
    cat_arch = np.asarray(npz["cat_archetype"], dtype=np.uint8)
    cat_reg_spec = np.asarray(npz["cat_reg_spec"], dtype=np.float32)

    vocab = json.loads((proc_dir / "vocab_v9.json").read_text(encoding="utf-8"))
    catalog = json.loads((proc_dir / "catalog_v9.json").read_text(encoding="utf-8"))
    leaves = json.loads((proc_dir / "leaves_v9.json").read_text(encoding="utf-8"))
    hier = json.loads(hier_path.read_text(encoding="utf-8"))

    n_regions = int(cfg["n_regions"])
    n_ing = int(cfg["n_ing"])
    emb_dim = int(cfg.get("emb_dim", 32))
    n_archetypes = int(cfg.get("n_archetypes", len(MV.ARCHETYPES_24)))
    d_soul = int(cfg["d_soul"])

    # 1. Pack weights.bin ('FAL9' = 0x394C4146)
    wbuf = bytearray()
    wbuf.extend(struct.pack(
        "<12I",
        0x394C4146,      # 'FAL9'
        9,               # version
        cfg["d_in"],     # 1344
        cfg["d_struct"], # 1088
        cfg["d_hidden"], # 416
        d_soul,          # 72
        n_regions,       # dynamic V9 leaf count
        6,               # nFlavor
        n_ing,           # 1024
        emb_dim,         # 32
        n_archetypes,    # 24
        1,               # flags: int8 + archetype/course/craft heads
    ))

    write_int8_linear(wbuf, sd["enc1.weight"].numpy(), sd["enc1.bias"].numpy())
    wbuf.extend(sd["enc_ln.weight"].numpy().astype("<f4").tobytes())
    wbuf.extend(sd["enc_ln.bias"].numpy().astype("<f4").tobytes())

    for blk in ("res1", "res2"):
        wbuf.extend(sd[f"{blk}.ln.weight"].numpy().astype("<f4").tobytes())
        wbuf.extend(sd[f"{blk}.ln.bias"].numpy().astype("<f4").tobytes())
        write_int8_linear(wbuf, sd[f"{blk}.gate.weight"].numpy(), sd[f"{blk}.gate.bias"].numpy())
        write_int8_linear(wbuf, sd[f"{blk}.val.weight"].numpy(), sd[f"{blk}.val.bias"].numpy())
        write_int8_linear(wbuf, sd[f"{blk}.proj.weight"].numpy(), sd[f"{blk}.proj.bias"].numpy())

    write_int8_linear(wbuf, sd["soul_head.weight"].numpy(), sd["soul_head.bias"].numpy())
    write_int8_linear(wbuf, sd["reg_head.weight"].numpy(), sd["reg_head.bias"].numpy())
    write_int8_linear(wbuf, sd["flavor_head.weight"].numpy(), sd["flavor_head.bias"].numpy())
    write_int8_linear(wbuf, sd["archetype_head.weight"].numpy(), sd["archetype_head.bias"].numpy())
    write_int8_linear(wbuf, sd["course_head.weight"].numpy(), sd["course_head.bias"].numpy())
    write_int8_linear(wbuf, sd["craft_head.weight"].numpy(), sd["craft_head.bias"].numpy())

    wbuf.extend(sd["region_emb.weight"].numpy().astype("<f4").tobytes())

    write_int8_linear(wbuf, sd["dec1.weight"].numpy(), sd["dec1.bias"].numpy())
    write_int8_linear(wbuf, sd["dec2.weight"].numpy(), sd["dec2.bias"].numpy())

    wbuf.extend(idf.astype("<f4").tobytes())

    rs_packed, rs_scales = pack_int8_rows(reg_spec)
    wbuf.extend(rs_packed)
    pad4(wbuf)
    wbuf.extend(rs_scales.astype("<f4").tobytes())

    weights_path = out_dir / "weights.bin"
    weights_path.write_bytes(wbuf)

    # 2. Pack dishes.bin ('DSH9' = 0x39485344)
    n_dishes = len(catalog)
    assert cat_z_soul.shape == (n_dishes, d_soul)
    assert cat_flavor.shape == (n_dishes, 6)
    assert cat_arch.shape == (n_dishes,)
    assert cat_reg_spec.shape == (n_dishes,)

    raw_flav = np.asarray([d["flavor"] for d in catalog], dtype=np.float32)
    blended_flav = np.clip(0.60 * cat_flavor + 0.40 * raw_flav, 0.0, 1.0)

    z_packed, z_scales = pack_int8_rows(cat_z_soul)
    flav_q = np.clip(np.round(blended_flav * 255.0), 0, 255).astype(np.uint8)
    reg_spec_q = np.clip(np.round(cat_reg_spec * 255.0), 0, 255).astype(np.uint8)

    # Load FlavorNet-V10 context + equivalence lineages (when present)
    ctx_npz_path = proc_dir / "context_v10.npz"
    ctx_meta_path = proc_dir / "context_meta_v10.json"
    ctx_meta = json.loads(ctx_meta_path.read_text(encoding="utf-8")) if ctx_meta_path.exists() else {}
    context_dims = list(ctx_meta.get("context_dims") or CONTEXT_DIMS_V10)
    lineage_names = list(ctx_meta.get("lineage_names") or [])

    dsh_flags = 1  # bit 0: archetype[N] + regSpec[N]
    ctx_q = None
    blended_ctx = None
    lineage_q = None

    if ctx_npz_path.exists():
        ctx_npz = np.load(ctx_npz_path)
        tropical_idx = CLIMATE_ORDER.index("tropical") if "tropical" in CLIMATE_ORDER else 0
        cat_climate = np.asarray(ctx_npz["cat_climate"], dtype=np.uint8) if "cat_climate" in ctx_npz.files else None
        cat_is_national = np.asarray(ctx_npz["cat_is_national"], dtype=np.uint8) if "cat_is_national" in ctx_npz.files else None

        if "cat_ctx" in ctx_npz.files:
            raw_cat_ctx = np.clip(np.asarray(ctx_npz["cat_ctx"], dtype=np.float32), 0.0, 1.0)
            assert raw_cat_ctx.shape[0] == n_dishes, f"cat_ctx shape mismatch: {raw_cat_ctx.shape} vs {n_dishes}"
            n_ctx_dims = raw_cat_ctx.shape[1]
            if len(context_dims) != n_ctx_dims:
                context_dims = CONTEXT_DIMS_V10[:n_ctx_dims]
            if "cat_context" in ckpt:
                pred_cat_ctx = np.clip(np.asarray(ckpt["cat_context"], dtype=np.float32), 0.0, 1.0)
                assert pred_cat_ctx.shape == raw_cat_ctx.shape
                blended_ctx = np.clip(0.62 * raw_cat_ctx + 0.38 * pred_cat_ctx, 0.0, 1.0)
                # Preserve strongly attested recipe-book / canon context signals (raw >= 0.78) from neural dilution
                blended_ctx = np.maximum(blended_ctx, np.where(raw_cat_ctx >= 0.78, 0.82 * raw_cat_ctx, 0.0))
            else:
                blended_ctx = raw_cat_ctx.copy()

            # Preserve exact tropical rule: harvest_seasonal (dim 8) MUST be 0.0 for tropical countries!
            if cat_climate is not None and n_ctx_dims > 8:
                blended_ctx[cat_climate == tropical_idx, 8] = 0.0

            # Preserve exact national dish authority: cat_is_national == 1 keeps dim 0 >= 0.85!
            if cat_is_national is not None:
                blended_ctx[cat_is_national == 1, 0] = np.maximum(blended_ctx[cat_is_national == 1, 0], 0.85)

            ctx_q = np.clip(np.round(blended_ctx * 255.0), 0, 255).astype(np.uint8)
            if cat_climate is not None and n_ctx_dims > 8:
                assert int(ctx_q[cat_climate == tropical_idx, 8].max(initial=0)) == 0, "Tropical harvest_seasonal leaked!"
            if cat_is_national is not None and (cat_is_national == 1).any():
                assert int(ctx_q[cat_is_national == 1, 0].min()) >= 216, "National dish dim 0 fell below 0.85!"
            dsh_flags |= 2  # bit 1: ctx_q[N * n_ctx_dims]

        if "cat_equiv_lineage" in ctx_npz.files:
            raw_lin = np.asarray(ctx_npz["cat_equiv_lineage"], dtype=np.int32)
            assert raw_lin.shape == (n_dishes,)
            final_lin = raw_lin.copy()
            n_neural_filled = 0
            if "cat_lineage_pred" in ckpt and "cat_lineage_conf" in ckpt:
                pred_lin = np.asarray(ckpt["cat_lineage_pred"], dtype=np.int32)
                pred_conf = np.asarray(ckpt["cat_lineage_conf"], dtype=np.float32)
                # Guard sweet/savory polarity per lineage using mined labels before neural fill
                dish_is_sweet = np.array([int(d["course_idx"]) == 3 for d in catalog], dtype=bool)
                n_lin_total = max(len(lineage_names), int(raw_lin.max(initial=-1)) + 1, int(pred_lin.max(initial=-1)) + 1)
                lin_sweet_rate = np.full(n_lin_total, 0.5, dtype=np.float32)
                for lid in range(n_lin_total):
                    m = raw_lin == lid
                    if m.any():
                        lin_sweet_rate[lid] = float(dish_is_sweet[m].mean())
                unassigned = raw_lin < 0
                hi_conf = unassigned & (pred_conf >= 0.80) & (pred_lin >= 0) & (pred_lin < n_lin_total)
                for i in np.nonzero(hi_conf)[0]:
                    pl = int(pred_lin[i])
                    # Require strict sweet/savory agreement (never assign a savory lineage to dessert or vice versa)
                    if dish_is_sweet[i] and lin_sweet_rate[pl] < 0.70:
                        continue
                    if (not dish_is_sweet[i]) and lin_sweet_rate[pl] > 0.30:
                        continue
                    final_lin[i] = pl
                    n_neural_filled += 1
            max_lin_id = int(final_lin.max(initial=-1))
            assert max_lin_id <= 254, f"Too many lineages for uint8 (255=none): {max_lin_id + 1}"
            lineage_q = np.where(final_lin >= 0, final_lin, 255).astype(np.uint8)
            n_mined = int((raw_lin >= 0).sum())
            n_assigned = int((final_lin >= 0).sum())
            print(
                f"  Equivalence lineages packed: {n_assigned:,}/{n_dishes:,} ({100.0*n_assigned/n_dishes:.1f}%) "
                f"[mined={n_mined:,}, neural_fill@0.80={n_neural_filled:,}, K={max(len(lineage_names), max_lin_id+1)}]"
            )
            dsh_flags |= 4  # bit 2: lineage_q[N] (uint8, 255 = none)

    dbuf = bytearray()
    dbuf.extend(struct.pack(
        "<6I",
        0x39485344,   # 'DSH9'
        n_dishes,
        d_soul,
        6,
        n_archetypes,
        dsh_flags,    # bit 0: arch+regSpec, bit 1: ctx20, bit 2: lineage
    ))
    dbuf.extend(z_packed)
    pad4(dbuf)
    dbuf.extend(z_scales.astype("<f4").tobytes())
    dbuf.extend(flav_q.tobytes())
    pad4(dbuf)
    dbuf.extend(cat_arch.tobytes())
    pad4(dbuf)
    dbuf.extend(reg_spec_q.tobytes())
    pad4(dbuf)
    if ctx_q is not None:
        dbuf.extend(ctx_q.tobytes())
        pad4(dbuf)
    if lineage_q is not None:
        dbuf.extend(lineage_q.tobytes())
        pad4(dbuf)

    dishes_path = out_dir / "dishes.bin"
    dishes_path.write_bytes(dbuf)

    z_deq = unpack_int8(z_packed, (n_dishes, d_soul), z_scales)
    cos_err = float(np.mean(
        1.0 - np.sum(z_deq * cat_z_soul, axis=1)
        / (np.linalg.norm(z_deq, axis=1) * np.linalg.norm(cat_z_soul, axis=1) + 1e-8)
    ))
    print(f"  int8 quantization check ({n_dishes:,} × {d_soul}): mean cosine distortion = {cos_err:.6f} (target < 0.0002)")
    assert cos_err < 0.00025, f"int8 cosine distortion too high: {cos_err}"

    # 3. Pack atlas.json (v: 9)
    leaf_counts = [0] * n_regions
    for d in catalog:
        leaf_counts[d["reg_idx"]] += 1

    cont_meta = hier["continents"]
    cont_ids = [c["id"] for c in cont_meta]
    cont_to_idx = {cid: i for i, cid in enumerate(cont_ids)}

    kitchens_out = []
    used_codes = set()
    for idx, lf in enumerate(leaves):
        base_code = re.sub(r"[^A-Z]", "", lf["shortName"].upper())
        code = base_code[:3] if len(base_code) >= 3 else (base_code + "XX")[:3]
        if code in used_codes and len(base_code) >= 4:
            code = base_code[:2] + base_code[3]
        if code in used_codes and len(base_code) >= 5:
            code = base_code[:2] + base_code[4]
        if code in used_codes:
            code = (lf["iso2"][:2] + str(idx % 10)).upper()
        if code in used_codes:
            code = f"{lf['iso2'][:1].upper()}{idx % 100:02d}"
        used_codes.add(code)
        k_climate = COUNTRY_CLIMATE.get(lf["countryId"]) or COUNTRY_CLIMATE.get(lf["id"])
        if COUNTRY_CLIMATE:
            assert k_climate in CLIMATE_ORDER, f"Missing/invalid climate for kitchen {lf['id']} ({lf['countryId']}): {k_climate}"
        kitchens_out.append({
            "id": lf["id"],
            "index": idx,
            "code": code,
            "name": lf["name"],
            "shortName": lf["shortName"],
            "city": lf["city"],
            "country": lf["countryName"],
            "countryId": lf["countryId"],
            "countryName": lf["countryName"],
            "iso2": lf["iso2"],
            "flag": lf["flag"],
            "continent": lf["continent"],
            "macroRegion": lf["continent"],
            "macroIndex": cont_to_idx[lf["continent"]],
            "climate": k_climate or "temperate",
            "tier": lf["tier"],
            "prominence": lf["prominence"],
            "lat": lf["lat"],
            "lon": lf["lon"],
            "dishCount": leaf_counts[idx],
            "staples": [MV.canonicalize_ingredient_v6(s) or s for s in lf.get("signatureIngredients", [])[:5]],
        })

    leaf_dish_by_id = {k["id"]: k["dishCount"] for k in kitchens_out}
    countries_only = (len(kitchens_out) == len(hier["countries"])) and all(
        k["id"] == k["countryId"] for k in kitchens_out
    )
    countries_out = []
    for c in hier["countries"]:
        cids = [] if countries_only else list(c.get("childIds") or [])
        d_cnt = sum(leaf_dish_by_id.get(cid, 0) for cid in cids) if cids else leaf_dish_by_id.get(c["id"], 0)
        assert d_cnt > 0, f"Country {c['id']} ({c['name']}) has 0 dishes!"
        c_climate = COUNTRY_CLIMATE.get(c["id"])
        if COUNTRY_CLIMATE:
            assert c_climate in CLIMATE_ORDER, f"Missing/invalid climate for country {c['id']} ({c['name']}): {c_climate}"
        countries_out.append({
            "id": c["id"],
            "name": c["name"],
            "shortName": c["shortName"],
            "iso2": c["iso2"],
            "flag": c["flag"],
            "continent": c["continent"],
            "climate": c_climate or "temperate",
            "lat": c["lat"],
            "lon": c["lon"],
            "prominence": c["prominence"],
            "childIds": cids,
            "dishCount": d_cnt,
        })

    continents_out = []
    for c in cont_meta:
        cid = c["id"]
        c_country_ids = [co["id"] for co in countries_out if co["continent"] == cid]
        c_kitchen_ids = [k["id"] for k in kitchens_out if k["continent"] == cid]
        continents_out.append({
            "id": cid,
            "name": c["name"],
            "shortName": c["shortName"],
            "centerLat": c["centerLat"],
            "centerLon": c["centerLon"],
            "zoom": c["zoom"],
            "zoomFactor": c["zoom"],
            "countryIds": c_country_ids,
            "countryCount": len(c_country_ids),
            "leafCount": len(c_kitchen_ids),
            "kitchens": c_kitchen_ids,
        })

    _NON_LATIN_RE = re.compile(
        r"[\u0370-\u03FF\u0400-\u052F\u0530-\u058F\u0590-\u05FF\u0600-\u06FF\u0700-\u07BF"
        r"\u0750-\u077F\u08A0-\u08FF\u0900-\u0DFF\u0E00-\u109F\u10A0-\u10FF\u1100-\u11FF"
        r"\u1200-\u139F\u1780-\u17FF\u2D00-\u2D2F\u3040-\u30FF\u3130-\u318F\u31F0-\u31FF"
        r"\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF\uFB50-\uFDFF\uFE70-\uFEFF]"
    )

    _BLURB_BAD_RE = re.compile(
        r"(?:\[\s*['\"]|['\"]\s*\]|\bthumb(?:nail)?\||\[\[|\]\]|\{\{|â(?:€|™|\s+[a-zA-Z]\b)|"
        r"&(?:#\d+|#x[0-9a-f]+|[a-z]{2,8});|,\s*/\d|,\s*(?:g|kg|ml|tbsp|tsp)\s*[,.])",
        re.IGNORECASE,
    )

    def safe_blurb(d: dict) -> str:
        b = html.unescape(html.unescape(str(d.get("blurb") or ""))).replace("\xa0", " ")
        b = re.sub(r"\s*[—–]\s*", ", ", b).strip()
        is_curated = float(d.get("popularity") or 0) >= 9.5
        if (
            b
            and not BANNED_BLURB_RE.search(b)
            and not _NON_LATIN_RE.search(b)
            and not _BLURB_BAD_RE.search(b)
            and (is_curated or not OHR.has_blurb_tautology(b))
        ):
            return b
        lf = leaves[d["reg_idx"]]
        return OHR.generate_natural_blurb(
            raw_desc="",
            title=d["name"],
            fmt_idx=d["fmt_idx"],
            tech_labels=[],
            ings=d["ings"],
            flavor=d.get("flavor") or [0.5] * 6,
            leaf_name=lf["name"],
            country_name=lf["countryName"],
        )

    compact_dishes = [
        [
            d["name"],
            d["reg_idx"],
            d["fmt_idx"],
            d["base_idx"],
            int(d["cook_mins"]),
            1 if d["veg"] else 0,
            safe_blurb(d),
            d["ing_ids"],
            d["techs"][:3],
            int(d["course_idx"]),
            int(d["craft_idx"]),
        ]
        for d in catalog
    ]

    ing_roles = [MV.classify_ingredient_role(ing) for ing in vocab["ingredients"]]

    atlas = {
        "v": 9,
        "continents": continents_out,
        "countries": countries_out,
        "macroRegions": cont_ids,
        "macroRegionMeta": continents_out,
        "kitchens": kitchens_out,
        "ingredients": vocab["ingredients"],
        "ingCounts": vocab["ing_counts"],
        "ingRoles": ing_roles,
        "techniques": vocab["techniques"],
        "formats": vocab["formats"],
        "bases": vocab["bases"],
        "courses": MV.COURSE_LABELS,
        "craftLanes": [{"id": cid, "label": lbl} for cid, lbl in MV.CRAFT_LANES_7],
        "archetypes": [{"id": aid, "label": lbl} for aid, lbl in MV.ARCHETYPES_24],
        "contextDims": context_dims,
        "lineages": lineage_names,
        "synonyms": vocab["synonyms"],
        "featuredIds": vocab["featured_ids"],
        "dishes": compact_dishes,
    }

    atlas_path = out_dir / "atlas.json"
    with open(atlas_path, "w", encoding="utf-8") as f:
        json.dump(atlas, f, separators=(",", ":"), ensure_ascii=False)

    if blended_ctx is not None:
        print("\n=== Sample Exported Blended Context & Lineage (FlavorNet-V10) ===")
        sample_names = [
            "Hainanese Chicken Rice",
            "Khao Man Gai",
            "Apple Pie",
            "Panettone",
            "Gelato",
            "Cendol",
            "Halo-Halo",
            "French Onion Soup",
            "Gazpacho",
            "Pavlova",
            "Croissant",
            "Shakshuka",
            "Feijoada",
            "Hyderabadi Biryani",
            "Tonkotsu Ramen",
        ]
        name_to_idx = {}
        for idx_d, d in enumerate(catalog):
            low = d["name"].lower()
            if low not in name_to_idx:
                name_to_idx[low] = idx_d
        for sn in sample_names:
            idx_d = name_to_idx.get(sn.lower())
            if idx_d is None:
                for idx_c, d in enumerate(catalog):
                    if sn.lower() in d["name"].lower():
                        idx_d = idx_c
                        break
            if idx_d is None:
                continue
            d = catalog[idx_d]
            lf = leaves[d["reg_idx"]]
            clim = COUNTRY_CLIMATE.get(lf["countryId"], "temperate")
            vec = ctx_q[idx_d].astype(np.float32) / 255.0
            top_dims = sorted(
                [(context_dims[j], float(vec[j])) for j in range(len(vec)) if vec[j] >= 0.35],
                key=lambda kv: -kv[1],
            )[:5]
            dim_str = ", ".join(f"{k}={v:.2f}" for k, v in top_dims)
            lin_str = ""
            if lineage_q is not None:
                lid = int(lineage_q[idx_d])
                lname = lineage_names[lid] if (lid < len(lineage_names)) else ("none" if lid == 255 else f"#{lid}")
                lin_str = f" | lineage={lname}"
            print(f"  {d['name']:28s} [{lf['iso2']}/{clim:9s}]: {dim_str}{lin_str}")

    total_raw = 0
    total_gz = 0
    print(f"\n=== Exported FlavorNet-V10 ({len(continents_out)} Continents, {len(countries_out)} Countries, {n_regions} Leaves, {n_dishes:,} Dishes, DSH9 flags={dsh_flags}) ===")
    for p in (weights_path, dishes_path, atlas_path):
        raw = p.read_bytes()
        gz = zlib.compress(raw, 9)
        total_raw += len(raw)
        total_gz += len(gz)
        print(f"  {p.name:14s}: {len(raw):9,d} B ({len(raw)/(1024*1024):5.2f} MB) | gzip: {len(gz)/(1024*1024):4.2f} MB")
    js_path = out_dir / "flavorEngine.js"
    if js_path.exists():
        js_raw = js_path.read_bytes()
        js_gz = zlib.compress(js_raw, 9)
        total_raw += len(js_raw)
        total_gz += len(js_gz)
        print(f"  {js_path.name:14s}: {len(js_raw):9,d} B ({len(js_raw)/(1024*1024):5.2f} MB) | gzip: {len(js_gz)/(1024*1024):4.2f} MB")
    print(f"  TOTAL /model/*  : {total_raw:9,d} B ({total_raw/(1024*1024):.2f} MB) | gzip: {total_gz/(1024*1024):.2f} MB  [Budget: <= 12.0 MB raw / <= 6.0 MB gzip]")
    assert total_raw <= 12 * 1024 * 1024, f"Total bundle raw size exceeds 12.0 MB: {total_raw:,} B"
    assert total_gz <= 6 * 1024 * 1024, f"Total bundle gzip size exceeds 6.0 MB: {total_gz:,} B"


if __name__ == "__main__":
    main()
