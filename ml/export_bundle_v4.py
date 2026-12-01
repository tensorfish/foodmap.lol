"""
Export FlavorNet-V4 (~2.36M params, 84 hyper-specific regions across 7 macro-regions with zoom metadata,
960 canonical multilingual ingredients + 256-d UTF-8 char hash, 7 craft lanes, 4 courses, ~22k-25.5k dishes)
into /Users/k/Development/tensorfish/xbookmark/flavor-atlas/app/public/model/ using int6 bit-packing
(strictly <= 9.8 MB raw / ~4.5 MB gzip!):
  - weights.bin  (magic 'FAL4' = 0x344C4146)
  - dishes.bin   (magic 'DSH4' = 0x34485344)
  - atlas.json   (84 regions, 7 macroRegionMeta w/ centerLat/centerLon/zoomFactor, 960 ings, ~24k dishes)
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
PROC_DIR = BASE_DIR / "processed_v4"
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
    ckpt = torch.load(PROC_DIR / "flavornet_v4.pt", map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    cat_z_soul = np.asarray(ckpt["cat_z_soul"], dtype=np.float32)
    cat_flavor = np.asarray(ckpt["cat_flavor"], dtype=np.float32)
    cfg = ckpt["config"]

    npz = np.load(PROC_DIR / "train_data_v4.npz")
    idf = np.asarray(npz["idf"], dtype=np.float32)
    reg_spec = np.asarray(npz["reg_specificity"], dtype=np.float32)

    vocab = json.loads((PROC_DIR / "vocab_v4.json").read_text(encoding="utf-8"))
    catalog = json.loads((PROC_DIR / "catalog_v4.json").read_text(encoding="utf-8"))
    reg_meta = json.loads((BASE_DIR / "REGIONS_80.json").read_text(encoding="utf-8"))
    n_regions = cfg["n_regions"]

    # -----------------------------------------------------------------------
    # 1. Pack weights.bin (magic 'FAL4' = 0x344C4146, int6 bit-packed!)
    # -----------------------------------------------------------------------
    wbuf = bytearray()
    # 36-byte header (9 uint32): magic('FAL4'), version=4, d_in=1280, d_struct=1024, d_hidden=448, d_soul=80, n_regions=84, n_flavor=6, n_ing=960
    wbuf.extend(struct.pack(
        "<9I",
        0x344C4146,  # 'FAL4'
        4,
        cfg["d_in"],
        cfg["d_struct"],
        cfg["d_hidden"],
        cfg["d_soul"],
        n_regions,
        6,
        960,
    ))

    # Encoder Stem
    write_int6_linear(wbuf, sd["enc1.weight"].numpy(), sd["enc1.bias"].numpy())
    wbuf.extend(sd["enc_ln.weight"].numpy().astype("<f4").tobytes())
    wbuf.extend(sd["enc_ln.bias"].numpy().astype("<f4").tobytes())

    # 2x SwiGLU Gated Residual Blocks
    for blk in ("res1", "res2"):
        wbuf.extend(sd[f"{blk}.ln.weight"].numpy().astype("<f4").tobytes())
        wbuf.extend(sd[f"{blk}.ln.bias"].numpy().astype("<f4").tobytes())
        write_int6_linear(wbuf, sd[f"{blk}.gate.weight"].numpy(), sd[f"{blk}.gate.bias"].numpy())
        write_int6_linear(wbuf, sd[f"{blk}.val.weight"].numpy(), sd[f"{blk}.val.bias"].numpy())
        write_int6_linear(wbuf, sd[f"{blk}.proj.weight"].numpy(), sd[f"{blk}.proj.bias"].numpy())

    # Heads
    write_int6_linear(wbuf, sd["soul_head.weight"].numpy(), sd["soul_head.bias"].numpy())
    write_int6_linear(wbuf, sd["reg_head.weight"].numpy(), sd["reg_head.bias"].numpy())
    write_int6_linear(wbuf, sd["flavor_head.weight"].numpy(), sd["flavor_head.bias"].numpy())

    # 84-Region Embeddings (84 x 32 float32)
    wbuf.extend(sd["region_emb.weight"].numpy().astype("<f4").tobytes())

    # Conditional 84-Region Decoder
    write_int6_linear(wbuf, sd["dec1.weight"].numpy(), sd["dec1.bias"].numpy())
    write_int6_linear(wbuf, sd["dec2.weight"].numpy(), sd["dec2.bias"].numpy())

    # IDF weights (1024 float32)
    wbuf.extend(idf.astype("<f4").tobytes())

    # Region pantry specificity (84 x 960 int6 per-region row + 84 float32 scales)
    rs_packed, rs_scales = pack_int6_rows(reg_spec)
    wbuf.extend(rs_packed)
    pad4(wbuf)
    wbuf.extend(rs_scales.astype("<f4").tobytes())

    weights_path = OUT_DIR / "weights.bin"
    weights_path.write_bytes(wbuf)

    # -----------------------------------------------------------------------
    # 2. Pack dishes.bin (magic 'DSH4' = 0x34485344, int6 z_soul[80])
    # -----------------------------------------------------------------------
    n_dishes = len(catalog)
    d_soul = cfg["d_soul"]
    assert cat_z_soul.shape == (n_dishes, d_soul)
    assert cat_flavor.shape == (n_dishes, 6)

    raw_flav = np.asarray([d["flavor"] for d in catalog], dtype=np.float32)
    blended_flav = np.clip(0.55 * cat_flavor + 0.45 * raw_flav, 0.0, 1.0)

    z_packed, z_scales = pack_int6_rows(cat_z_soul)
    flav_q = np.clip(np.round(blended_flav * 255.0), 0, 255).astype(np.uint8)

    dbuf = bytearray()
    dbuf.extend(struct.pack("<4I", 0x34485344, n_dishes, d_soul, 6))  # 'DSH4'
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
    # 3. Pack atlas.json (84 regions + 7 macroRegionMeta w/ zoom + ~24k dishes)
    # -----------------------------------------------------------------------
    reg_counts = [0] * n_regions
    for d in catalog:
        reg_counts[d["reg_idx"]] += 1

    macro_meta = reg_meta["macroRegions"]
    macro_names = [m["name"] for m in macro_meta]
    macro_to_idx = {m: i for i, m in enumerate(macro_names)}

    kitchens_out = []
    used_codes = set()
    for idx, r in enumerate(reg_meta["regions"]):
        base_code = re.sub(r"[^A-Z]", "", r["shortName"].upper())
        code = (base_code[:3] if len(base_code) >= 3 else (base_code + "XX")[:3])
        if code in used_codes and len(base_code) >= 4:
            code = base_code[:2] + base_code[3]
        used_codes.add(code)
        kitchens_out.append({
            "id": r["id"],
            "index": idx,
            "code": code,
            "name": r["name"],
            "shortName": r["shortName"],
            "macroRegion": r["macroRegion"],
            "macroIndex": macro_to_idx[r["macroRegion"]],
            "city": r["city"],
            "country": r["country"],
            "lat": r["lat"],
            "lon": r["lon"],
            "dishCount": reg_counts[idx],
            "staples": [MV.canonicalize_ingredient_v6(s) or s for s in r.get("signatureIngredients", [])[:6]],
        })

    macro_meta_out = []
    for m in macro_meta:
        k_ids = [k["id"] for k in kitchens_out if k["macroRegion"] == m["name"]]
        macro_meta_out.append({
            "id": m["id"],
            "name": m["name"],
            "shortName": m.get("shortName", m["name"].upper()),
            "centerLat": m["centerLat"],
            "centerLon": m["centerLon"],
            "zoomFactor": m["zoomFactor"],
            "zoom": m["zoomFactor"],
            "regionCount": len(k_ids),
            "kitchens": k_ids,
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
        "v": 4,
        "macroRegions": macro_names,
        "macroRegionMeta": macro_meta_out,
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
    print(f"\n=== Exported FlavorNet-V4 ({n_regions} Regions, int6) Bundle to {OUT_DIR} ===")
    for p in (weights_path, dishes_path, atlas_path):
        raw = p.read_bytes()
        gz = zlib.compress(raw, 9)
        total_raw += len(raw)
        total_gz += len(gz)
        print(f"  {p.name:14s}: {len(raw):9,d} B ({len(raw)/(1024*1024):5.2f} MB) | gzip: {len(gz)/(1024*1024):4.2f} MB")
    print(f"  SUBTOTAL (no JS): {total_raw:9,d} B ({total_raw/(1024*1024):.2f} MB) | gzip: {total_gz/(1024*1024):.2f} MB  [Budget: <= 9.8 MB raw]")


if __name__ == "__main__":
    main()
