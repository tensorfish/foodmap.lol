"""
Export FlavorNet-V6 (~2.21M params, 8 Continents -> 130 Countries -> 206 Leaf Culinary Regions,
1024 canonical multilingual ingredients + 256-d UTF-8 char hash, 7 craft lanes, 4 courses, ~31k-33k dishes)
into /Users/k/Development/tensorfish/xbookmark/flavor-atlas/app/public/model/ using int6 bit-packing
(strictly <= 10.5 MB raw / <= 6.0 MB gzip!):
  - weights.bin  (magic 'FAL6' = 0x364C4146)
  - dishes.bin   (magic 'DSH6' = 0x36485344)
  - atlas.json   (exact V6 2-tier hierarchy contract: continents[8], countries[130], kitchens[206], dishes[~32k])
"""

from __future__ import annotations
import json
import re
import struct
import zlib
from pathlib import Path

import numpy as np
import torch

import taxonomy as T
import multilingual_vocab as MV
from char_hash import pack_int6_rows, unpack_int6

BASE_DIR = Path(__file__).resolve().parent
PROC_DIR = BASE_DIR / "processed_v6"
OUT_DIR = BASE_DIR.parent / "app" / "public" / "model"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BANNED_BLURB_RE = re.compile(
    r"\b(vector|embedding|latent|svd|pca|neural|algorithm|cosine|similarity|match %|translated into|weights|quantized|inference|token|dimension|z_soul|z_cuisine|converter|model|ai)\b",
    re.IGNORECASE,
)


def pad4(buf: bytearray) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def write_int6_linear(buf: bytearray, W: np.ndarray, b: np.ndarray) -> None:
    packed, scales = pack_int6_rows(W)
    buf.extend(packed)
    pad4(buf)
    buf.extend(scales.astype("<f4").tobytes())
    buf.extend(np.asarray(b, dtype="<f4").tobytes())


def main() -> None:
    ckpt = torch.load(PROC_DIR / "flavornet_v6.pt", map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    cat_z_soul = np.asarray(ckpt["cat_z_soul"], dtype=np.float32)
    cat_flavor = np.asarray(ckpt["cat_flavor"], dtype=np.float32)
    cfg = ckpt["config"]

    npz = np.load(PROC_DIR / "train_data_v6.npz")
    idf = np.asarray(npz["idf"], dtype=np.float32)
    reg_spec = np.asarray(npz["reg_specificity"], dtype=np.float32)

    vocab = json.loads((PROC_DIR / "vocab_v6.json").read_text(encoding="utf-8"))
    catalog = json.loads((PROC_DIR / "catalog_v6.json").read_text(encoding="utf-8"))
    leaves = json.loads((PROC_DIR / "leaves_v6.json").read_text(encoding="utf-8"))
    hier = json.loads((BASE_DIR / "WORLD_HIERARCHY_V6.json").read_text(encoding="utf-8"))
    n_regions = cfg["n_regions"]
    n_ing = cfg["n_ing"]

    # -----------------------------------------------------------------------
    # 1. Pack weights.bin (magic 'FAL6' = 0x364C4146, int6 bit-packed!)
    # -----------------------------------------------------------------------
    wbuf = bytearray()
    wbuf.extend(struct.pack(
        "<9I",
        0x364C4146,  # 'FAL6'
        6,
        cfg["d_in"],
        cfg["d_struct"],
        cfg["d_hidden"],
        cfg["d_soul"],
        n_regions,
        6,
        n_ing,
    ))

    write_int6_linear(wbuf, sd["enc1.weight"].numpy(), sd["enc1.bias"].numpy())
    wbuf.extend(sd["enc_ln.weight"].numpy().astype("<f4").tobytes())
    wbuf.extend(sd["enc_ln.bias"].numpy().astype("<f4").tobytes())

    for blk in ("res1", "res2"):
        wbuf.extend(sd[f"{blk}.ln.weight"].numpy().astype("<f4").tobytes())
        wbuf.extend(sd[f"{blk}.ln.bias"].numpy().astype("<f4").tobytes())
        write_int6_linear(wbuf, sd[f"{blk}.gate.weight"].numpy(), sd[f"{blk}.gate.bias"].numpy())
        write_int6_linear(wbuf, sd[f"{blk}.val.weight"].numpy(), sd[f"{blk}.val.bias"].numpy())
        write_int6_linear(wbuf, sd[f"{blk}.proj.weight"].numpy(), sd[f"{blk}.proj.bias"].numpy())

    write_int6_linear(wbuf, sd["soul_head.weight"].numpy(), sd["soul_head.bias"].numpy())
    write_int6_linear(wbuf, sd["reg_head.weight"].numpy(), sd["reg_head.bias"].numpy())
    write_int6_linear(wbuf, sd["flavor_head.weight"].numpy(), sd["flavor_head.bias"].numpy())

    wbuf.extend(sd["region_emb.weight"].numpy().astype("<f4").tobytes())

    write_int6_linear(wbuf, sd["dec1.weight"].numpy(), sd["dec1.bias"].numpy())
    write_int6_linear(wbuf, sd["dec2.weight"].numpy(), sd["dec2.bias"].numpy())

    wbuf.extend(idf.astype("<f4").tobytes())

    rs_packed, rs_scales = pack_int6_rows(reg_spec)
    wbuf.extend(rs_packed)
    pad4(wbuf)
    wbuf.extend(rs_scales.astype("<f4").tobytes())

    weights_path = OUT_DIR / "weights.bin"
    weights_path.write_bytes(wbuf)

    # -----------------------------------------------------------------------
    # 2. Pack dishes.bin (magic 'DSH6' = 0x36485344, int6 z_soul[72])
    # -----------------------------------------------------------------------
    n_dishes = len(catalog)
    d_soul = cfg["d_soul"]
    assert cat_z_soul.shape == (n_dishes, d_soul), f"Mismatch {cat_z_soul.shape} vs {(n_dishes, d_soul)}"
    assert cat_flavor.shape == (n_dishes, 6)

    raw_flav = np.asarray([d["flavor"] for d in catalog], dtype=np.float32)
    blended_flav = np.clip(0.55 * cat_flavor + 0.45 * raw_flav, 0.0, 1.0)

    z_packed, z_scales = pack_int6_rows(cat_z_soul)
    flav_q = np.clip(np.round(blended_flav * 255.0), 0, 255).astype(np.uint8)

    dbuf = bytearray()
    dbuf.extend(struct.pack("<4I", 0x36485344, n_dishes, d_soul, 6))  # 'DSH6'
    dbuf.extend(z_packed)
    pad4(dbuf)
    dbuf.extend(z_scales.astype("<f4").tobytes())
    dbuf.extend(flav_q.tobytes())
    pad4(dbuf)

    dishes_path = OUT_DIR / "dishes.bin"
    dishes_path.write_bytes(dbuf)

    z_deq = unpack_int6(z_packed, n_dishes * d_soul).reshape(n_dishes, d_soul).astype(np.float32) * z_scales[:, None]
    cos_err = float(np.mean(1.0 - np.sum(z_deq * cat_z_soul, axis=1) / (np.linalg.norm(z_deq, axis=1) * np.linalg.norm(cat_z_soul, axis=1) + 1e-8)))
    print(f"  int6 quantization check ({n_dishes:,} × {d_soul}): mean cosine distortion = {cos_err:.6f}")

    # -----------------------------------------------------------------------
    # 3. Pack atlas.json — Exact V6 Shared Hierarchy Contract (#77):
    #    continents[8], countries[130], kitchens[206], dishes[~32k]
    # -----------------------------------------------------------------------
    leaf_counts = [0] * n_regions
    for d in catalog:
        leaf_counts[d["reg_idx"]] += 1

    cont_meta = hier["continents"]
    cont_ids = [c["id"] for c in cont_meta]
    cont_to_idx = {cid: i for i, cid in enumerate(cont_ids)}
    cont_name_by_id = {c["id"]: c["name"] for c in cont_meta}

    # Build 206 leaf kitchens
    kitchens_out = []
    used_codes = set()
    for idx, lf in enumerate(leaves):
        base_code = re.sub(r"[^A-Z]", "", lf["shortName"].upper())
        code = (base_code[:3] if len(base_code) >= 3 else (base_code + "XX")[:3])
        if code in used_codes and len(base_code) >= 4:
            code = base_code[:2] + base_code[3]
        if code in used_codes and len(base_code) >= 5:
            code = base_code[:2] + base_code[4]
        used_codes.add(code)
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
            "tier": lf["tier"],
            "prominence": lf["prominence"],
            "lat": lf["lat"],
            "lon": lf["lon"],
            "dishCount": leaf_counts[idx],
            "staples": [MV.canonicalize_ingredient_v6(s) or s for s in lf.get("signatureIngredients", [])[:5]],
        })

    # Compute exact dishCount per country (sum of child leaves, or own leaf for single-node countries)
    leaf_dish_by_id = {k["id"]: k["dishCount"] for k in kitchens_out}
    countries_out = []
    for c in hier["countries"]:
        cids = list(c.get("childIds") or [])
        d_cnt = sum(leaf_dish_by_id.get(cid, 0) for cid in cids) if cids else leaf_dish_by_id.get(c["id"], 0)
        assert d_cnt > 0, f"Country {c['id']} ({c['name']}) has 0 dishes!"
        countries_out.append({
            "id": c["id"],
            "name": c["name"],
            "shortName": c["shortName"],
            "iso2": c["iso2"],
            "flag": c["flag"],
            "continent": c["continent"],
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

    def safe_blurb(d: dict) -> str:
        b = d["blurb"]
        if not BANNED_BLURB_RE.search(b):
            return b
        hero = ", ".join(d["ings"][:3])
        return f"{T.FORMAT_LABELS[d['fmt_idx']]} crafted with {hero}."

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

    atlas = {
        "v": 6,
        "continents": continents_out,
        "countries": countries_out,
        "macroRegions": cont_ids,
        "macroRegionMeta": continents_out,
        "kitchens": kitchens_out,
        "ingredients": vocab["ingredients"],
        "ingCounts": vocab["ing_counts"],
        "techniques": vocab["techniques"],
        "formats": vocab["formats"],
        "bases": vocab["bases"],
        "courses": MV.COURSE_LABELS,
        "craftLanes": [{"id": cid, "label": lbl} for cid, lbl in MV.CRAFT_LANES_7],
        "synonyms": vocab["synonyms"],
        "featuredIds": vocab["featured_ids"],
        "dishes": compact_dishes,
    }

    atlas_path = OUT_DIR / "atlas.json"
    with open(atlas_path, "w", encoding="utf-8") as f:
        json.dump(atlas, f, separators=(",", ":"), ensure_ascii=False)

    total_raw = 0
    total_gz = 0
    print(f"\n=== Exported FlavorNet-V6 ({len(continents_out)} Continents, {len(countries_out)} Countries, {n_regions} Leaves, {n_dishes:,} Dishes) ===")
    for p in (weights_path, dishes_path, atlas_path):
        raw = p.read_bytes()
        gz = zlib.compress(raw, 9)
        total_raw += len(raw)
        total_gz += len(gz)
        print(f"  {p.name:14s}: {len(raw):9,d} B ({len(raw)/(1024*1024):5.2f} MB) | gzip: {len(gz)/(1024*1024):4.2f} MB")
    print(f"  SUBTOTAL (no JS): {total_raw:9,d} B ({total_raw/(1024*1024):.2f} MB) | gzip: {total_gz/(1024*1024):.2f} MB  [Budget: <= 10.5 MB raw / <= 6.0 MB gzip]")


if __name__ == "__main__":
    main()
