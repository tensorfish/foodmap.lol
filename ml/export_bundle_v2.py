"""
Export FlavorNet-V2 using vercel-labs/gpu-lexer int6 bit-packing (4 signed 6-bit
values [-31..+31] packed into 3 bytes = 25% smaller than int8!) into
/Users/k/Development/tensorfish/xbookmark/flavor-atlas/app/public/model/:
  - weights.bin  (magic 'FAL2' = 0x324C4146, ~478 KB raw int6 SwiGLU neural weights)
  - dishes.bin   (magic 'DSH2' = 0x32485344, ~580 KB raw int6 z_soul[64] + uint8 flavor[6] for ~10k dishes)
  - atlas.json   (~1.5–1.9 MB compact 10k-dish culinary catalog)
  TOTAL strictly < 5.0 MB raw (target ~2.5–3.2 MB raw / ~1.2–1.6 MB gzip).
"""

from __future__ import annotations
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import torch

import taxonomy as T
from char_hash import pack_int6_rows, unpack_int6

BASE_DIR = Path(__file__).resolve().parent
PROC_DIR = BASE_DIR / "processed_v2"
OUT_DIR = BASE_DIR.parent / "app" / "public" / "model"
OUT_DIR.mkdir(parents=True, exist_ok=True)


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
    ckpt = torch.load(PROC_DIR / "flavornet_v2.pt", map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    cat_z_soul = np.asarray(ckpt["cat_z_soul"], dtype=np.float32)
    cat_flavor = np.asarray(ckpt["cat_flavor"], dtype=np.float32)
    cfg = ckpt["config"]

    npz = np.load(PROC_DIR / "train_data_v2.npz")
    idf = np.asarray(npz["idf"], dtype=np.float32)
    kit_spec = np.asarray(npz["kit_specificity"], dtype=np.float32)  # [16, 580]

    with open(PROC_DIR / "vocab_v2.json") as f:
        vocab = json.load(f)
    with open(PROC_DIR / "catalog_v2.json") as f:
        catalog = json.load(f)

    # -----------------------------------------------------------------------
    # 1. Pack weights.bin (magic 'FAL2' = 0x324C4146, int6 bit-packed!)
    # -----------------------------------------------------------------------
    wbuf = bytearray()
    # 32-byte header: magic('FAL2'), version=2, d_in=768, d_struct=640, d_hidden=256, d_soul=64, n_kitchens=16, n_flavor=6
    wbuf.extend(struct.pack(
        "<8I",
        0x324C4146,  # 'FAL2' little-endian
        2,
        cfg["d_in"],
        cfg["d_struct"],
        cfg["d_hidden"],
        cfg["d_soul"],
        cfg["n_kitchens"],
        6,
    ))

    # Encoder Stem: enc1 (256 x 768) + enc_ln (256)
    write_int6_linear(wbuf, sd["enc1.weight"].numpy(), sd["enc1.bias"].numpy())
    wbuf.extend(sd["enc_ln.weight"].numpy().astype("<f4").tobytes())
    wbuf.extend(sd["enc_ln.bias"].numpy().astype("<f4").tobytes())

    # SwiGLU Gated Residual Block: res_ln (256) + res_gate/res_val/res_proj (256 x 256)
    wbuf.extend(sd["res_ln.weight"].numpy().astype("<f4").tobytes())
    wbuf.extend(sd["res_ln.bias"].numpy().astype("<f4").tobytes())
    write_int6_linear(wbuf, sd["res_gate.weight"].numpy(), sd["res_gate.bias"].numpy())
    write_int6_linear(wbuf, sd["res_val.weight"].numpy(), sd["res_val.bias"].numpy())
    write_int6_linear(wbuf, sd["res_proj.weight"].numpy(), sd["res_proj.bias"].numpy())

    # Dual Heads + Flavor Head
    write_int6_linear(wbuf, sd["soul_head.weight"].numpy(), sd["soul_head.bias"].numpy())
    write_int6_linear(wbuf, sd["kit_head.weight"].numpy(), sd["kit_head.bias"].numpy())
    write_int6_linear(wbuf, sd["flavor_head.weight"].numpy(), sd["flavor_head.bias"].numpy())

    # Kitchen Embeddings (16 x 16 float32)
    wbuf.extend(sd["kitchen_emb.weight"].numpy().astype("<f4").tobytes())

    # Conditional Kitchen Decoder: dec1 (256 x 80), dec2 (640 x 256)
    write_int6_linear(wbuf, sd["dec1.weight"].numpy(), sd["dec1.bias"].numpy())
    write_int6_linear(wbuf, sd["dec2.weight"].numpy(), sd["dec2.bias"].numpy())

    # IDF weights (640 float32)
    wbuf.extend(idf.astype("<f4").tobytes())

    # Kitchen specificity (16 x 580 int6 per-kitchen row + 16 float32 scales)
    ks_packed, ks_scales = pack_int6_rows(kit_spec)
    wbuf.extend(ks_packed)
    pad4(wbuf)
    wbuf.extend(ks_scales.astype("<f4").tobytes())

    weights_path = OUT_DIR / "weights.bin"
    weights_path.write_bytes(wbuf)

    # -----------------------------------------------------------------------
    # 2. Pack dishes.bin (magic 'DSH2' = 0x32485344, int6 z_soul[64]!)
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
    dbuf.extend(struct.pack("<4I", 0x32485344, n_dishes, d_soul, 6))  # 'DSH2'
    dbuf.extend(z_packed)
    pad4(dbuf)
    dbuf.extend(z_scales.astype("<f4").tobytes())
    dbuf.extend(flav_q.tobytes())
    pad4(dbuf)

    dishes_path = OUT_DIR / "dishes.bin"
    dishes_path.write_bytes(dbuf)

    # Verify int6 quantization fidelity on all ~10,000 z_soul vectors
    z_deq = unpack_int6(z_packed, n_dishes * d_soul).reshape(n_dishes, d_soul).astype(np.float32) * z_scales[:, None]
    cos_err = float(np.mean(1.0 - np.sum(z_deq * cat_z_soul, axis=1) / (np.linalg.norm(z_deq, axis=1) * np.linalg.norm(cat_z_soul, axis=1) + 1e-8)))
    print(f"  int6 quantization check ({n_dishes:,} × {d_soul}): mean cosine distortion = {cos_err:.6f}")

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

    BANNED_BLURB_RE = __import__("re").compile(
        r"\b(vector|embedding|latent|svd|pca|neural|algorithm|cosine|similarity|match %|translated into|weights|quantized|inference|token|dimension|z_soul|z_cuisine|converter|model|ai)\b",
        __import__("re").IGNORECASE,
    )

    def safe_blurb(d: dict) -> str:
        b = d["blurb"]
        if not BANNED_BLURB_RE.search(b):
            return b
        # Replace with clean grounded culinary tasting note
        hero = ", ".join(d["ings"][:3])
        return f"{T.FORMAT_LABELS[d['fmt_idx']]} crafted with {hero}."

    compact_dishes = [
        [
            d["name"],
            d["kitchen_idx"],
            d["fmt_idx"],
            d["base_idx"],
            int(d["cook_mins"]),
            1 if d["veg"] else 0,
            safe_blurb(d),
            d["ing_ids"],
            d["techs"][:3],
        ]
        for d in catalog
    ]

    atlas = {
        "v": 2,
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

    # Size & gzip audit
    total_raw = 0
    total_gz = 0
    print(f"\n=== Exported FlavorNet-V2 (int6) Bundle to {OUT_DIR} ===")
    for p in (weights_path, dishes_path, atlas_path):
        raw = p.read_bytes()
        gz = zlib.compress(raw, 9)
        total_raw += len(raw)
        total_gz += len(gz)
        print(f"  {p.name:14s}: {len(raw):9,d} B ({len(raw)/1024:7.1f} KB) | gzip: {len(gz)/1024:6.1f} KB")
    print(f"  SUBTOTAL (no JS): {total_raw:9,d} B ({total_raw/(1024*1024):.2f} MB) | gzip: {total_gz/(1024*1024):.2f} MB  [Cap: < 5.00 MB]")


if __name__ == "__main__":
    main()
