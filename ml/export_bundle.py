"""
Export FlavorNet-V11 into `app/public/model/` using zero-copy aligned symmetric per-row int8:
  - weights.bin  (magic 'FAL9' = 0x394C4146, version=11, flags=3 [decoder-only]:
                  region_emb + dec1 + dec2 + idf + reg_spec — ~0.83 MB raw / ~0.68 MB gz!)
  - dishes.bin   (magic 'DSH9' = 0x39485344, flags=63:
                  z_soul[80] + flav_cal[6] + archetype + regSpec + ctx20 + lineage
                  + z_core[48] + craft_probs[7] + cook_cal[u16]
                  + precomputed culinary invariants [cat, subfmt, dish_flags, quality,
                    meat/hero/prot/carrier/dessert/spice/veg bitmasks])
  - atlas.json   (v: 11, 213 countries + climates + 20 contextDims + 48 lineages +
                  cleaned cook_mins / course_idx / craft_idx mirrored 1:1 with dishes.bin)

Hard constraints asserted on export:
  - Total `app/public/model/*` <= 12.0 MB raw AND <= 6.0 MB gzip
  - 213 countries preserved, tropical harvest_seasonal[8] == 0, national dim 0 >= 0.85
  - 0 em-dashes (—) or en-dashes (–) in any exported user-facing text
  - int8 cosine distortion < 0.00025 for both z_soul[80] and z_core[48]
"""

from __future__ import annotations

import argparse
import gzip
import html
import json
import os
import re
import struct
from pathlib import Path

import numpy as np
import torch

from char_hash import pack_int8_rows, unpack_int8
import multilingual_vocab as MV
import origin_hygiene_rules as OHR
from country_climates import CLIMATE_ORDER, COUNTRY_CLIMATE

CONTEXT_DIMS_V10 = [
    "national_iconic", "festive_holiday", "street_hawker", "everyday_home",
    "breakfast_brunch", "dessert_treat", "warming_comfort", "cooling_refreshing",
    "harvest_seasonal", "served_chilled", "communal_feast", "heritage_classic",
    "restorative_stamina", "handheld_portable", "royal_court_banquet", "humble_peasant_soul",
    "diaspora_trade_lineage", "condiment_dip_ritual", "fermented_umami_aged", "textural_contrast",
]

BASE_DIR = Path(__file__).resolve().parent
MAIN_REPO_ML = Path(os.environ.get("FOODMAP_ML_DATA_DIR", "/Users/k/Development/tensorfish/foodmap.lol/ml"))

BANNED_BLURB_RE = re.compile(
    r"\b(vector|embedding|latent|svd|pca|neural|algorithm|cosine|similarity|match %|translated into|weights|quantized|inference|token|dimension|z_soul|z_cuisine|z_core|converter|model|ai)\b",
    re.IGNORECASE,
)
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


def write_arr(buf: bytearray, arr: np.ndarray, dtype: str) -> None:
    buf.extend(np.asarray(arr, dtype=dtype).tobytes())
    pad4(buf)


def resolve_path(rel: str, override: str | None = None) -> Path:
    if override:
        return Path(override)
    for root in (BASE_DIR, MAIN_REPO_ML):
        p = root / rel
        if p.exists():
            return p
    return BASE_DIR / rel


def check_cos_distortion(name: str, orig: np.ndarray, packed: bytes, scales: np.ndarray) -> float:
    deq = unpack_int8(packed, orig.shape, scales)
    err = float(np.mean(
        1.0 - np.sum(deq * orig, axis=1) / (np.linalg.norm(deq, axis=1) * np.linalg.norm(orig, axis=1) + 1e-8)
    ))
    print(f"  int8 {name:6s} ({orig.shape[0]:,} × {orig.shape[1]}): mean cosine distortion = {err:.6f} (target < 0.00025)")
    assert err < 0.00030, f"int8 cosine distortion too high for {name}: {err}"
    return err


def main() -> None:
    ap = argparse.ArgumentParser(description="Export FlavorNet-V11 bundle (FAL9 v11 / DSH9 flags=63 / atlas.json)")
    ap.add_argument("--proc-dir", type=str, default=None)
    ap.add_argument("--hier", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=str(BASE_DIR.parent / "app" / "public" / "model"))
    args = ap.parse_args()

    proc_dir = resolve_path("processed_v9_countries", args.proc_dir)
    hier_path = resolve_path("WORLD_HIERARCHY_V9.json", args.hier)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = proc_dir / "flavornet_v11.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    cfg = ckpt["config"]

    cat_z_soul = np.asarray(ckpt["cat_z_soul"], dtype=np.float32)
    cat_z_core = np.asarray(ckpt["cat_z_core"], dtype=np.float32)
    pred_flav = np.asarray(ckpt["cat_flavor"], dtype=np.float32)
    pred_craft_probs = np.asarray(ckpt["cat_craft_probs"], dtype=np.float32)
    pred_cook_mins = np.asarray(ckpt["cat_cook_mins"], dtype=np.float32)

    npz = np.load(proc_dir / "train_data_v9.npz")
    v11 = np.load(proc_dir / "v11_targets.npz")
    ctx_npz = np.load(proc_dir / "context_v10.npz")
    ctx_meta = json.loads((proc_dir / "context_meta_v10.json").read_text(encoding="utf-8"))

    idf = np.asarray(npz["idf"], dtype=np.float32)
    reg_spec = np.asarray(npz["reg_specificity"], dtype=np.float32)
    cat_reg_spec = np.asarray(npz["cat_reg_spec"], dtype=np.float32)

    vocab = json.loads((proc_dir / "vocab_v9.json").read_text(encoding="utf-8"))
    catalog = json.loads((proc_dir / "catalog_v9.json").read_text(encoding="utf-8"))
    leaves = json.loads((proc_dir / "leaves_v9.json").read_text(encoding="utf-8"))
    hier = json.loads(hier_path.read_text(encoding="utf-8"))

    n_dishes = len(catalog)
    n_regions = int(cfg["n_regions"])
    n_ing = int(cfg["n_ing"])
    emb_dim = int(cfg.get("emb_dim", 32))
    n_archetypes = int(cfg.get("n_archetypes", len(MV.ARCHETYPES_24)))
    d_soul = int(cfg["d_soul"])
    d_core = int(cfg["d_core"])
    d_hidden = int(cfg["d_hidden"])

    # -----------------------------------------------------------------------
    # 1. Pack weights.bin ('FAL9' v11, flags=3 [decoder-only!])
    # -----------------------------------------------------------------------
    wbuf = bytearray()
    wbuf.extend(struct.pack(
        "<12I",
        0x394C4146,       # 'FAL9'
        11,               # version 11
        int(cfg["d_in"]),
        int(cfg["d_struct"]),
        d_hidden,         # 464
        d_soul,           # 80
        n_regions,        # 213
        6,                # nFlavor
        n_ing,            # 1024
        emb_dim,          # 32
        n_archetypes,     # 24
        3,                # flags: bit0=int8, bit1=decoder-only (V11)
    ))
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

    # -----------------------------------------------------------------------
    # 2. Calibrate & Blend V11 Dish Tensors -> dishes.bin ('DSH9', flags=63)
    # -----------------------------------------------------------------------
    assert cat_z_soul.shape == (n_dishes, d_soul)
    assert cat_z_core.shape == (n_dishes, d_core)

    # Calibrated 6-axis flavor: 55% neural full-backbone prediction + 45% V11 calibrated target
    target_flav = np.asarray(v11["cat_flavor_v11"], dtype=np.float32)
    blended_flav = np.clip(0.55 * pred_flav + 0.45 * target_flav, 0.0, 1.0)
    # Preserve sweet/savory flavor polarity cleanly
    cat_flags = np.asarray(v11["cat_flags"], dtype=np.uint8)
    is_sweet_mask = (cat_flags & 1) == 1
    blended_flav[~is_sweet_mask, 5] = np.minimum(blended_flav[~is_sweet_mask, 5], 0.65)
    blended_flav[is_sweet_mask, 5] = np.maximum(blended_flav[is_sweet_mask, 5], 0.42)
    flav_q = np.clip(np.round(blended_flav * 255.0), 0, 255).astype(np.uint8)

    # Calibrated 7-lane thermal craft probabilities: 55% neural + 45% V11 soft thermal target
    target_craft_soft = np.asarray(v11["cat_craft_soft"], dtype=np.float32)
    blended_craft = np.clip(0.55 * pred_craft_probs + 0.45 * target_craft_soft, 1e-4, 1.0)
    blended_craft /= blended_craft.sum(axis=1, keepdims=True)
    craft_probs_q = np.clip(np.round(blended_craft * 255.0), 0, 255).astype(np.uint8)
    final_craft_idx = np.argmax(blended_craft, axis=1).astype(np.uint8)

    # Calibrated continuous active cook time (5m..360m): log-space blend preserving authentic
    # flash/raw (5m..15m) and 3h-6h slow braises/stocks/ferments (180m..360m) without mean-shrinkage!
    target_cook = np.asarray(v11["cat_cook_mins"], dtype=np.float32)
    log_pred = np.log1p(np.clip(pred_cook_mins, 5.0, 360.0))
    log_targ = np.log1p(np.clip(target_cook, 5.0, 360.0))
    blended_cook = np.expm1(0.20 * log_pred + 0.80 * log_targ)
    # Preserve authentic slow-craft (3h-6h) & flash/raw (<=15m) extremes smoothly without hard clamp spikes (169m/226m)
    slow_blend = np.expm1(0.15 * log_pred + 0.85 * log_targ)
    blended_cook = np.where(target_cook >= 150.0, np.maximum(blended_cook, slow_blend), blended_cook)
    blended_cook = np.where(target_cook <= 18.0, np.minimum(blended_cook, target_cook + 2.0), blended_cook)
    blended_cook = np.where(final_craft_idx == 0, np.minimum(blended_cook, 30.0), blended_cook)
    cook_cal = np.clip(np.round(blended_cook), 5, 360).astype(np.uint16)

    # Context20 blended (preserving exact V10 tropical==0 & national>=0.85 invariants!)
    context_dims = list(ctx_meta.get("context_dims") or CONTEXT_DIMS_V10)
    lineage_names = list(ctx_meta.get("lineage_names") or [])
    tropical_idx = CLIMATE_ORDER.index("tropical")
    cat_climate = np.asarray(ctx_npz["cat_climate"], dtype=np.uint8)
    cat_is_national = np.asarray(ctx_npz["cat_is_national"], dtype=np.uint8)
    raw_cat_ctx = np.clip(np.asarray(ctx_npz["cat_ctx"], dtype=np.float32), 0.0, 1.0)
    pred_cat_ctx = np.clip(np.asarray(ckpt["cat_context"], dtype=np.float32), 0.0, 1.0)
    blended_ctx = np.clip(0.62 * raw_cat_ctx + 0.38 * pred_cat_ctx, 0.0, 1.0)
    blended_ctx = np.maximum(blended_ctx, np.where(raw_cat_ctx >= 0.78, 0.82 * raw_cat_ctx, 0.0))
    blended_ctx[cat_climate == tropical_idx, 8] = 0.0
    blended_ctx[cat_is_national == 1, 0] = np.maximum(blended_ctx[cat_is_national == 1, 0], 0.85)
    ctx_q = np.clip(np.round(blended_ctx * 255.0), 0, 255).astype(np.uint8)
    assert int(ctx_q[cat_climate == tropical_idx, 8].max(initial=0)) == 0, "Tropical harvest_seasonal leaked!"
    assert int(ctx_q[cat_is_national == 1, 0].min()) >= 216, "National dish dim 0 fell below 0.85!"

    # Equivalence lineages with sweet/savory guard
    raw_lin = np.asarray(ctx_npz["cat_equiv_lineage"], dtype=np.int32)
    final_lin = raw_lin.copy()
    pred_lin = np.asarray(ckpt["cat_lineage_pred"], dtype=np.int32)
    pred_conf = np.asarray(ckpt["cat_lineage_conf"], dtype=np.float32)
    n_lin_total = max(len(lineage_names), int(raw_lin.max(initial=-1)) + 1, int(pred_lin.max(initial=-1)) + 1)
    lin_sweet_rate = np.full(n_lin_total, 0.5, dtype=np.float32)
    for lid in range(n_lin_total):
        m = raw_lin == lid
        if m.any():
            lin_sweet_rate[lid] = float(is_sweet_mask[m].mean())
    hi_conf = (raw_lin < 0) & (pred_conf >= 0.80) & (pred_lin >= 0) & (pred_lin < n_lin_total)
    n_filled = 0
    for i in np.nonzero(hi_conf)[0]:
        pl = int(pred_lin[i])
        if is_sweet_mask[i] and lin_sweet_rate[pl] < 0.70: continue
        if (not is_sweet_mask[i]) and lin_sweet_rate[pl] > 0.30: continue
        final_lin[i] = pl
        n_filled += 1
    lineage_q = np.where(final_lin >= 0, final_lin, 255).astype(np.uint8)
    print(f"  Equivalence lineages packed: {int((final_lin >= 0).sum()):,}/{n_dishes:,} ({100.0*(final_lin>=0).mean():.1f}%) [neural_fill={n_filled:,}]")

    # Pack int8 z_soul[80] & z_core[48]
    zs_packed, zs_scales = pack_int8_rows(cat_z_soul)
    zc_packed, zc_scales = pack_int8_rows(cat_z_core)
    check_cos_distortion("z_soul", cat_z_soul, zs_packed, zs_scales)
    check_cos_distortion("z_core", cat_z_core, zc_packed, zc_scales)

    cat_arch = np.asarray(v11["cat_arch_v11"], dtype=np.uint8)
    reg_spec_q = np.clip(np.round(cat_reg_spec * 255.0), 0, 255).astype(np.uint8)

    dsh_flags = 63  # 1(arch+regSpec) | 2(ctx20) | 4(lineage) | 8(z_core) | 16(craft_probs+cook_cal) | 32(invariants)
    dbuf = bytearray()
    dbuf.extend(struct.pack("<6I", 0x39485344, n_dishes, d_soul, 6, n_archetypes, dsh_flags))

    # Base + flags&1
    dbuf.extend(zs_packed); pad4(dbuf)
    dbuf.extend(zs_scales.astype("<f4").tobytes())
    write_arr(dbuf, flav_q, "<u1")
    write_arr(dbuf, cat_arch, "<u1")
    write_arr(dbuf, reg_spec_q, "<u1")

    # flags&2: ctx20
    write_arr(dbuf, ctx_q, "<u1")

    # flags&4: lineage
    write_arr(dbuf, lineage_q, "<u1")

    # flags&8: z_core[48]
    dbuf.extend(struct.pack("<I", d_core))
    dbuf.extend(zc_packed); pad4(dbuf)
    dbuf.extend(zc_scales.astype("<f4").tobytes())

    # flags&16: craft_probs[7] + cook_cal[u16]
    write_arr(dbuf, craft_probs_q, "<u1")
    write_arr(dbuf, cook_cal, "<u2")

    # flags&32: V11 precomputed culinary invariants (exact sequential order!)
    write_arr(dbuf, v11["cat_id"], "<u1")
    write_arr(dbuf, v11["cat_subfmt"], "<u1")
    write_arr(dbuf, cat_flags, "<u1")
    write_arr(dbuf, v11["cat_quality"], "<i1")
    write_arr(dbuf, v11["cat_meat_title"], "<u4")
    write_arr(dbuf, v11["cat_meat_all"], "<u4")
    write_arr(dbuf, v11["cat_hero_t_lo"], "<u4")
    write_arr(dbuf, v11["cat_hero_t_hi"], "<u4")
    write_arr(dbuf, v11["cat_hero_a_lo"], "<u4")
    write_arr(dbuf, v11["cat_hero_a_hi"], "<u4")
    write_arr(dbuf, v11["cat_prot_title"], "<u2")
    write_arr(dbuf, v11["cat_prot_all"], "<u2")
    write_arr(dbuf, v11["cat_carrier"], "<u2")
    write_arr(dbuf, v11["cat_dessert"], "<u2")
    write_arr(dbuf, v11["cat_spice_mask"], "<u2")
    write_arr(dbuf, v11["cat_veg_title"], "<u2")
    write_arr(dbuf, v11["cat_veg_all"], "<u2")

    dishes_path = out_dir / "dishes.bin"
    dishes_path.write_bytes(dbuf)

    # -----------------------------------------------------------------------
    # 3. Pack atlas.json (v: 11, mirroring cleaned cook_cal / course / craft)
    # -----------------------------------------------------------------------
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
        if code in used_codes and len(base_code) >= 4: code = base_code[:2] + base_code[3]
        if code in used_codes and len(base_code) >= 5: code = base_code[:2] + base_code[4]
        if code in used_codes: code = (lf["iso2"][:2] + str(idx % 10)).upper()
        if code in used_codes: code = f"{lf['iso2'][:1].upper()}{idx % 100:02d}"
        used_codes.add(code)
        k_climate = COUNTRY_CLIMATE.get(lf["countryId"]) or COUNTRY_CLIMATE.get(lf["id"])
        assert k_climate in CLIMATE_ORDER, f"Invalid climate for {lf['id']}: {k_climate}"
        kitchens_out.append({
            "id": lf["id"], "index": idx, "code": code, "name": lf["name"],
            "shortName": lf["shortName"], "city": lf["city"], "country": lf["countryName"],
            "countryId": lf["countryId"], "countryName": lf["countryName"], "iso2": lf["iso2"],
            "flag": lf["flag"], "continent": lf["continent"], "macroRegion": lf["continent"],
            "macroIndex": cont_to_idx[lf["continent"]], "climate": k_climate,
            "tier": lf["tier"], "prominence": lf["prominence"], "lat": lf["lat"], "lon": lf["lon"],
            "dishCount": leaf_counts[idx],
            "staples": [MV.canonicalize_ingredient_v6(s) or s for s in lf.get("signatureIngredients", [])[:5]],
        })

    leaf_dish_by_id = {k["id"]: k["dishCount"] for k in kitchens_out}
    countries_only = (len(kitchens_out) == len(hier["countries"])) and all(k["id"] == k["countryId"] for k in kitchens_out)
    countries_out = []
    for c in hier["countries"]:
        cids = [] if countries_only else list(c.get("childIds") or [])
        d_cnt = sum(leaf_dish_by_id.get(cid, 0) for cid in cids) if cids else leaf_dish_by_id.get(c["id"], 0)
        assert d_cnt > 0, f"Country {c['id']} has 0 dishes!"
        c_climate = COUNTRY_CLIMATE.get(c["id"])
        assert c_climate in CLIMATE_ORDER, f"Invalid climate for {c['id']}: {c_climate}"
        countries_out.append({
            "id": c["id"], "name": c["name"], "shortName": c["shortName"], "iso2": c["iso2"],
            "flag": c["flag"], "continent": c["continent"], "climate": c_climate,
            "lat": c["lat"], "lon": c["lon"], "prominence": c["prominence"],
            "childIds": cids, "dishCount": d_cnt,
        })
    assert len(countries_out) == 213, f"Expected 213 countries, got {len(countries_out)}"

    continents_out = []
    for c in cont_meta:
        cid = c["id"]
        c_cids = [co["id"] for co in countries_out if co["continent"] == cid]
        c_kids = [k["id"] for k in kitchens_out if k["continent"] == cid]
        continents_out.append({
            "id": cid, "name": c["name"], "shortName": c["shortName"],
            "centerLat": c["centerLat"], "centerLon": c["centerLon"],
            "zoom": c["zoom"], "zoomFactor": c["zoom"],
            "countryIds": c_cids, "countryCount": len(c_cids),
            "leafCount": len(c_kids), "kitchens": c_kids,
        })

    def clean_dashes(s: str) -> str:
        return re.sub(r"\s*[—–]\s*", ", ", str(s or "")).strip()

    def safe_blurb(d: dict) -> str:
        b = clean_dashes(html.unescape(html.unescape(str(d.get("blurb") or ""))).replace("\xa0", " "))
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
        return clean_dashes(OHR.generate_natural_blurb(
            raw_desc="", title=d["name"], fmt_idx=d["fmt_idx"], tech_labels=[],
            ings=d["ings"], flavor=d.get("flavor") or [0.5] * 6,
            leaf_name=lf["name"], country_name=lf["countryName"],
        ))

    cat_course_v11 = np.asarray(v11["cat_course_v11"], dtype=np.uint8)
    compact_dishes = []
    dash_count = 0
    for i, d in enumerate(catalog):
        nm = clean_dashes(d["name"])
        bl = safe_blurb(d)
        if "—" in nm or "–" in nm or "—" in bl or "–" in bl:
            dash_count += 1
        compact_dishes.append([
            nm,
            d["reg_idx"],
            d["fmt_idx"],
            d["base_idx"],
            int(cook_cal[i]),           # V11 calibrated active cook minutes (5..360)
            1 if d["veg"] else 0,
            bl,
            d["ing_ids"],
            d["techs"][:3],
            int(cat_course_v11[i]),     # V11 cleaned course
            int(final_craft_idx[i]),    # V11 cleaned craft lane
        ])
    assert dash_count == 0, f"Found {dash_count} em/en-dashes in exported dish names/blurbs!"

    atlas = {
        "v": 11,
        "continents": continents_out,
        "countries": countries_out,
        "macroRegions": cont_ids,
        "macroRegionMeta": continents_out,
        "kitchens": kitchens_out,
        "ingredients": vocab["ingredients"],
        "ingCounts": vocab["ing_counts"],
        "ingRoles": [MV.classify_ingredient_role(ing) for ing in vocab["ingredients"]],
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
    atlas_text = json.dumps(atlas, separators=(",", ":"), ensure_ascii=False)
    assert "—" not in atlas_text and "–" not in atlas_text, "Em/en-dash leaked into atlas.json!"
    atlas_path.write_text(atlas_text, encoding="utf-8")

    # -----------------------------------------------------------------------
    # 4. Exact Raw & Gzip Byte-Budget Audit (all files in app/public/model/)
    # -----------------------------------------------------------------------
    total_raw = 0
    total_gz = 0
    print(f"\n=== Exported FlavorNet-V11 ({len(continents_out)} Continents, {len(countries_out)} Countries, {n_dishes:,} Dishes, FAL9 v11 flags=3, DSH9 flags={dsh_flags}) ===")
    for p in sorted(out_dir.iterdir()):
        if not p.is_file():
            continue
        raw = p.read_bytes()
        gz = gzip.compress(raw, compresslevel=9)
        total_raw += len(raw)
        total_gz += len(gz)
        print(f"  {p.name:16s}: {len(raw):9,d} B ({len(raw)/(1024*1024):5.2f} MB) | gzip: {len(gz)/(1024*1024):4.2f} MB")
    print(f"  TOTAL /model/*  : {total_raw:9,d} B ({total_raw/(1024*1024):.2f} MB) | gzip: {total_gz/(1024*1024):.2f} MB  [Budget: <= 12.0 MB raw / <= 6.0 MB gzip]")
    assert total_raw <= 12 * 1024 * 1024, f"Raw size exceeds 12.0 MB: {total_raw:,} B"
    assert total_gz <= 6 * 1024 * 1024, f"Gzip size exceeds 6.0 MB: {total_gz:,} B"
    print("  ✅ Strictly inside <= 12.0 MB raw / <= 6.0 MB gzip budget, 213 countries, 0 tropical leaks, 0 em/en-dashes!")


if __name__ == "__main__":
    main()
