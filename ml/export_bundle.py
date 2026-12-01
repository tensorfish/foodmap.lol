"""
Quantize FlavorNet-Tiny to int8 and pack the <5 MB browser bundle into
/Users/k/Development/tensorfish/xbookmark/flavor-atlas/app/public/model/:
  - weights.bin  (~293 KB int8 quantized neural weights + IDF + kitchen specificity)
  - dishes.bin   (~239 KB int8 z_soul + uint8 6-axis flavor profiles for ~4,100 dishes)
  - atlas.json   (~0.95 MB compact kitchens, vocab, synonyms, and dish catalog)
"""

from __future__ import annotations
import json
import struct
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

import taxonomy as T

BASE_DIR = Path(__file__).resolve().parent
PROC_DIR = BASE_DIR / "processed"
OUT_DIR = BASE_DIR.parent / "app" / "public" / "model"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def quantize_linear_per_row(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization: W[out, in] -> (int8[out, in], float32[out])."""
    W = np.asarray(W, dtype=np.float32)
    max_abs = np.max(np.abs(W), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    W_q = np.clip(np.round(W / scales[:, None]), -127, 127).astype(np.int8)
    return W_q, scales


def pad4(buf: bytearray) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def write_linear_block(buf: bytearray, W: np.ndarray, b: np.ndarray) -> None:
    W_q, scales = quantize_linear_per_row(W)
    buf.extend(W_q.tobytes())
    pad4(buf)
    buf.extend(scales.astype("<f4").tobytes())
    buf.extend(np.asarray(b, dtype="<f4").tobytes())


def main() -> None:
    ckpt = torch.load(PROC_DIR / "flavornet_tiny.pt", map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    cat_z_soul = np.asarray(ckpt["cat_z_soul"], dtype=np.float32)
    cat_flavor = np.asarray(ckpt["cat_flavor"], dtype=np.float32)
    cfg = ckpt["config"]

    npz = np.load(PROC_DIR / "train_data.npz")
    idf = np.asarray(npz["idf"], dtype=np.float32)
    kit_spec = np.asarray(npz["kit_specificity"], dtype=np.float32)  # [16, 580]

    with open(PROC_DIR / "vocab.json") as f:
        vocab = json.load(f)
    with open(PROC_DIR / "catalog.json") as f:
        catalog = json.load(f)

    # -----------------------------------------------------------------------
    # 1. Pack weights.bin
    # -----------------------------------------------------------------------
    wbuf = bytearray()
    # 32-byte header: magic("FLAV"), version, d_in, d_hidden, d_soul, n_kitchens, n_flavor, reserved
    wbuf.extend(struct.pack(
        "<8I",
        0x56414C46,  # 'FLAV' little-endian
        1,
        cfg["d_in"],
        cfg["d_hidden"],
        cfg["d_soul"],
        cfg["n_kitchens"],
        6,
        0,
    ))

    write_linear_block(wbuf, sd["enc1.weight"].numpy(), sd["enc1.bias"].numpy())
    # LayerNorm gamma, beta (float32)
    wbuf.extend(sd["enc_ln.weight"].numpy().astype("<f4").tobytes())
    wbuf.extend(sd["enc_ln.bias"].numpy().astype("<f4").tobytes())

    write_linear_block(wbuf, sd["soul_head.weight"].numpy(), sd["soul_head.bias"].numpy())
    write_linear_block(wbuf, sd["kit_head.weight"].numpy(), sd["kit_head.bias"].numpy())
    write_linear_block(wbuf, sd["flavor_head.weight"].numpy(), sd["flavor_head.bias"].numpy())

    # Kitchen embedding (16 x 16 float32)
    wbuf.extend(sd["kitchen_emb.weight"].numpy().astype("<f4").tobytes())

    # Conditional Kitchen Decoder
    write_linear_block(wbuf, sd["dec1.weight"].numpy(), sd["dec1.bias"].numpy())
    write_linear_block(wbuf, sd["dec2.weight"].numpy(), sd["dec2.bias"].numpy())

    # IDF weights (640 float32)
    wbuf.extend(idf.astype("<f4").tobytes())

    # Kitchen specificity (16 x 580 int8 + float32 scale)
    ks_max = float(np.max(np.abs(kit_spec))) or 1.0
    ks_scale = np.float32(ks_max / 127.0)
    ks_q = np.clip(np.round(kit_spec / ks_scale), -127, 127).astype(np.int8)
    wbuf.extend(struct.pack("<f", float(ks_scale)))
    wbuf.extend(ks_q.tobytes())
    pad4(wbuf)

    weights_path = OUT_DIR / "weights.bin"
    weights_path.write_bytes(wbuf)

    # -----------------------------------------------------------------------
    # 2. Pack dishes.bin
    # -----------------------------------------------------------------------
    n_dishes = len(catalog)
    d_soul = cfg["d_soul"]
    assert cat_z_soul.shape == (n_dishes, d_soul)
    assert cat_flavor.shape == (n_dishes, 6)

    # Blend 55% neural flavor head + 45% calibrated sensory chemistry target so
    # flavor profiles are both smooth/generalized AND faithful to extreme dishes (e.g. spicy mapo tofu, sweet tiramisu)
    raw_flav = np.asarray([d["flavor"] for d in catalog], dtype=np.float32)
    blended_flav = np.clip(0.55 * cat_flavor + 0.45 * raw_flav, 0.0, 1.0)

    z_q, z_scales = quantize_linear_per_row(cat_z_soul)
    flav_q = np.clip(np.round(blended_flav * 255.0), 0, 255).astype(np.uint8)

    dbuf = bytearray()
    dbuf.extend(struct.pack("<4I", 0x48534944, n_dishes, d_soul, 6))  # 'DISH'
    dbuf.extend(z_q.tobytes())
    pad4(dbuf)
    dbuf.extend(z_scales.astype("<f4").tobytes())
    dbuf.extend(flav_q.tobytes())
    pad4(dbuf)

    dishes_path = OUT_DIR / "dishes.bin"
    dishes_path.write_bytes(dbuf)

    # Verify quantization fidelity
    z_deq = z_q.astype(np.float32) * z_scales[:, None]
    cos_err = float(np.mean(1.0 - np.sum(z_deq * cat_z_soul, axis=1) / (np.linalg.norm(z_deq, axis=1) * np.linalg.norm(cat_z_soul, axis=1) + 1e-8)))
    print(f"  Quantization check: z_soul mean cosine distortion = {cos_err:.6f}")

    # -----------------------------------------------------------------------
    # 3. Pack compact atlas.json
    # -----------------------------------------------------------------------
    kit_counts = [0] * 16
    for d in catalog:
        kit_counts[d["kitchen_idx"]] += 1

    kitchens_out = []
    for k in T.KITCHENS:
        kc = dict(k)
        kc["dishCount"] = kit_counts[k["index"]]
        kitchens_out.append(kc)

    # Compact dish tuples: [name, kIdx, fmtIdx, baseIdx, cookMins, veg01, blurb, ingIds, techIds]
    compact_dishes = [
        [
            d["name"],
            d["kitchen_idx"],
            d["fmt_idx"],
            d["base_idx"],
            int(d["cook_mins"]),
            1 if d["veg"] else 0,
            d["blurb"],
            d["ing_ids"],
            d["techs"][:3],
        ]
        for d in catalog
    ]

    atlas = {
        "v": 1,
        "kitchens": kitchens_out,
        "ingredients": vocab["ingredients"],
        "ingCounts": vocab["ing_counts"],
        "techniques": vocab["techniques"],
        "formats": vocab["formats"],
        "bases": vocab["bases"],
        "synonyms": vocab["synonyms"],
        "featuredIds": vocab["featured_ids"],
        "dishes": compact_dishes,
    }

    atlas_path = OUT_DIR / "atlas.json"
    with open(atlas_path, "w", encoding="utf-8") as f:
        json.dump(atlas, f, separators=(",", ":"), ensure_ascii=False)

    # Byte-size summary
    total_b = weights_path.stat().st_size + dishes_path.stat().st_size + atlas_path.stat().st_size
    print(f"\n=== Exported Model Bundle to {OUT_DIR} ===")
    print(f"  weights.bin : {weights_path.stat().st_size:9,d} bytes ({weights_path.stat().st_size/1024:.1f} KB)")
    print(f"  dishes.bin  : {dishes_path.stat().st_size:9,d} bytes ({dishes_path.stat().st_size/1024:.1f} KB)")
    print(f"  atlas.json  : {atlas_path.stat().st_size:9,d} bytes ({atlas_path.stat().st_size/1024:.1f} KB)")
    print(f"  SUBTOTAL    : {total_b:9,d} bytes ({total_b/(1024*1024):.2f} MB)  [Cap: < 5.00 MB]")


if __name__ == "__main__":
    main()
