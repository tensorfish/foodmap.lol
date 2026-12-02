"""
Export FlavorNet-V9 into `app/public/model/` using zero-copy aligned symmetric per-row int8:
  - weights.bin  (magic 'FAL9' = 0x394C4146, int8 linear + archetype/course/craft heads + reg_spec)
  - dishes.bin   (magic 'DSH9' = 0x39485344, int8 z_soul + uint8 flavor + uint8 archetype + uint8 regSpec)
  - atlas.json   (v: 9, full 2-tier hierarchy + 24 archetypes + ingRoles for role-grouped swaps)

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

    dbuf = bytearray()
    dbuf.extend(struct.pack(
        "<6I",
        0x39485344,   # 'DSH9'
        n_dishes,
        d_soul,
        6,
        n_archetypes,
        1,            # flags: includes archetype[N] + regSpec[N]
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

    leaf_dish_by_id = {k["id"]: k["dishCount"] for k in kitchens_out}
    countries_only = (len(kitchens_out) == len(hier["countries"])) and all(
        k["id"] == k["countryId"] for k in kitchens_out
    )
    countries_out = []
    for c in hier["countries"]:
        cids = [] if countries_only else list(c.get("childIds") or [])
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
        "synonyms": vocab["synonyms"],
        "featuredIds": vocab["featured_ids"],
        "dishes": compact_dishes,
    }

    atlas_path = out_dir / "atlas.json"
    with open(atlas_path, "w", encoding="utf-8") as f:
        json.dump(atlas, f, separators=(",", ":"), ensure_ascii=False)

    total_raw = 0
    total_gz = 0
    print(f"\n=== Exported FlavorNet-V9 ({len(continents_out)} Continents, {len(countries_out)} Countries, {n_regions} Leaves, {n_dishes:,} Dishes) ===")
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


if __name__ == "__main__":
    main()
