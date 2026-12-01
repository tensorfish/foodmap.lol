"""
Polish catalog_v2.json (remove remaining appliance/diet/clickbait titles, ensure
classic Cantonese/Hong Kong Chinese sauced chicken dishes are cleanly represented),
re-encode catalog vectors with the already-trained 645k-recipe FlavorNet-V2 model
on MPS (~1s), and update flavornet_v2.pt for export_bundle_v2.py.
"""

from __future__ import annotations
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

import taxonomy as T
from char_hash import char_ngram_hash_128
from train_model_v2 import FlavorNetV2

BASE_DIR = Path(__file__).resolve().parent
PROC_DIR = BASE_DIR / "processed_v2"

EXTRA_SPAM_RE = re.compile(
    r"(?:rice cooker|pressure cooker|low[- ]cal|paleo|whole30|keto|marry[- ]me|shortcut|to[- ]die[- ]for|one[- ]skillet|one[- ]pan|sheet[- ]pan|weeknight|15[- ]minute|20[- ]minute|30[- ]minute|kung wow|general tao|bombay\b|botana|corny\b|perfect chicken|oven baked)",
    re.IGNORECASE,
)

EXTRA_ANCHORS = [
    {
        "name": "Chinese Curry Chicken",
        "kitchen": "chinese",
        "ings": ["chicken", "curry powder", "soy sauce", "shaoxing wine", "coconut milk", "chicken stock", "ginger", "garlic", "onion", "potato", "scallion"],
        "techs": ["sear", "simmer"],
        "cook": 35,
        "blurb": "Hong Kong-style tender chicken and potatoes simmered in a velvety, fragrant golden curry gravy.",
    },
    {
        "name": "Cantonese Tomato Chicken",
        "kitchen": "chinese",
        "ings": ["chicken", "tomato", "soy sauce", "shaoxing wine", "ginger", "garlic", "scallion", "cornstarch", "sesame oil", "sugar"],
        "techs": ["velvet", "stir_fry", "simmer"],
        "cook": 25,
        "blurb": "Velveted chicken simmered with ripe tomatoes, ginger, and savory Shaoxing soy glaze.",
    },
]


def main() -> None:
    with open(PROC_DIR / "vocab_v2.json") as f:
        vocab = json.load(f)
    with open(PROC_DIR / "catalog_v2.json") as f:
        catalog = json.load(f)

    ing_to_idx = {ing: i for i, ing in enumerate(vocab["ingredients"])}
    featured_names = {catalog[i]["name"] for i in vocab["featured_ids"]}

    # 1. Remove remaining clickbait/appliance/diet titles (never removing featured anchors)
    cleaned = []
    seen_names = set()
    removed = 0
    for d in catalog:
        if d["name"] not in featured_names and EXTRA_SPAM_RE.search(d["name"]):
            removed += 1
            continue
        low = d["name"].lower()
        if low in seen_names:
            continue
        seen_names.add(low)
        cleaned.append(d)

    # 2. Ensure classic Chinese sauced chicken dishes exist cleanly
    added = 0
    for anc in EXTRA_ANCHORS:
        if anc["name"].lower() in seen_names:
            continue
        ki = T.KITCHEN_ID_TO_IDX[anc["kitchen"]]
        v_ings = [ing_to_idx[i] for i in anc["ings"] if i in ing_to_idx]
        tech_idxs = [T.TECH_TO_IDX[tk] for tk in anc["techs"] if tk in T.TECH_TO_IDX]
        fmt_idx, base_idx = T.classify_format_and_base(anc["name"], anc["ings"], tech_idxs)
        textures = T.extract_textures(anc["name"], anc["blurb"], anc["ings"])
        flavor = T.compute_sensory_profile(anc["ings"], tech_idxs)
        cleaned.append({
            "name": anc["name"],
            "kitchen_id": anc["kitchen"],
            "kitchen_idx": ki,
            "ings": [vocab["ingredients"][idx] for idx in v_ings[:12]],
            "ing_ids": v_ings[:12],
            "techs": tech_idxs,
            "textures": textures,
            "fmt_idx": fmt_idx,
            "base_idx": base_idx,
            "flavor": flavor,
            "cook_mins": anc["cook"],
            "veg": T.is_vegetarian_dish(anc["name"], anc["ings"]),
            "blurb": anc["blurb"],
            "popularity": 10.0,
        })
        seen_names.add(anc["name"].lower())
        added += 1

    # Re-index IDs & update featured_ids and ing_counts
    new_featured_ids = []
    cat_ing_freq = [0] * 580
    for idx, d in enumerate(cleaned):
        d["id"] = idx
        if d["name"] in featured_names:
            new_featured_ids.append(idx)
        for iid in d["ing_ids"]:
            cat_ing_freq[iid] += 1

    vocab["featured_ids"] = new_featured_ids
    vocab["ing_counts"] = cat_ing_freq

    with open(PROC_DIR / "catalog_v2.json", "w") as f:
        json.dump(cleaned, f)
    with open(PROC_DIR / "vocab_v2.json", "w") as f:
        json.dump(vocab, f)

    print(f"Polished catalog: removed {removed} noisy titles, added {added} classics -> {len(cleaned):,} dishes")

    # 3. Re-encode polished catalog through our trained 645k-recipe FlavorNet-V2 model
    npz = np.load(PROC_DIR / "train_data_v2.npz")
    idf = npz["idf"]
    ckpt = torch.load(PROC_DIR / "flavornet_v2.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = FlavorNetV2(
        d_in=cfg["d_in"], d_struct=cfg["d_struct"], d_hidden=cfg["d_hidden"],
        d_soul=cfg["d_soul"], n_kitchens=cfg["n_kitchens"], n_formats=cfg["n_formats"], n_bases=cfg["n_bases"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    N_cat = len(cleaned)
    X_cat = np.zeros((N_cat, 768), dtype=np.float32)
    for i, d in enumerate(cleaned):
        feats = {}
        for iid in d["ing_ids"]:
            feats[iid] = float(idf[iid])
        for ti in d["techs"]:
            feats[580 + ti] = float(idf[580 + ti])
        feats[604 + d["fmt_idx"]] = float(idf[604 + d["fmt_idx"]])
        for txi in d.get("textures", []):
            feats[620 + txi] = float(idf[620 + txi])
        norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
        for kf, val in feats.items():
            X_cat[i, kf] = val / norm
        X_cat[i, 640:768] = char_ngram_hash_128(d["ings"], scale=0.55)
        tot_n = float(np.linalg.norm(X_cat[i])) or 1.0
        X_cat[i] /= tot_n

    cat_z_list, cat_f_list = [], []
    with torch.no_grad():
        for start in range(0, N_cat, 1024):
            xb = torch.from_numpy(X_cat[start : start + 1024]).to(device)
            _, zs, _, fl = model.encode(xb)
            cat_z_list.append(zs.cpu().numpy())
            cat_f_list.append(fl.cpu().numpy())

    ckpt["cat_z_soul"] = np.concatenate(cat_z_list, axis=0).astype(np.float32)
    ckpt["cat_flavor"] = np.concatenate(cat_f_list, axis=0).astype(np.float32)
    torch.save(ckpt, PROC_DIR / "flavornet_v2.pt")
    print(f"Re-encoded {N_cat:,} dishes on {device} and updated flavornet_v2.pt")


if __name__ == "__main__":
    main()
