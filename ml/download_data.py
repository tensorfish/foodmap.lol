"""Download the 4 verified open recipe datasets into ml/raw/."""

from __future__ import annotations
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests

RAW_DIR = Path(__file__).resolve().parent / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    (
        "eitanli_cuisine.parquet",
        "https://huggingface.co/datasets/Eitanli/cuisine_type/resolve/main/data/train-00000-of-00001-7af569c5aaab294c.parquet",
    ),
    (
        "foodcom_recipes.csv",
        "https://huggingface.co/datasets/AkashPS11/recipes_data_food.com/resolve/main/recipes.csv",
    ),
    (
        "epicurious_13k.csv",
        "https://raw.githubusercontent.com/josephrmartinez/recipe-dataset/main/13k-recipes.csv",
    ),
    (
        "worldcuisines.csv",
        "https://huggingface.co/datasets/worldcuisines/food-kb-v1.1/resolve/main/worldcuisines.csv",
    ),
]


def download_one(filename: str, url: str) -> tuple[str, int, float]:
    out_path = RAW_DIR / filename
    if out_path.exists() and out_path.stat().st_size > 100_000:
        return filename, out_path.stat().st_size, 0.0
    t0 = time.time()
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    os.replace(tmp_path, out_path)
    return filename, out_path.stat().st_size, time.time() - t0


def main() -> None:
    print(f"Downloading 4 verified open datasets into {RAW_DIR} ...")
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download_one, fn, url): fn for fn, url in DATASETS}
        for fut in as_completed(futs):
            fn, sz, dt = fut.result()
            print(f"  [OK] {fn:26s} {sz / (1024 * 1024):6.2f} MB  ({dt:.1f}s)")

    # Quick schema inspection
    import pandas as pd
    print("\n--- Schema & Row Count Inspection ---")
    df1 = pd.read_parquet(RAW_DIR / "eitanli_cuisine.parquet")
    print(f"eitanli_cuisine.parquet: {len(df1):,} rows | cols={list(df1.columns)}")
    if "cuisine_type" in df1.columns:
        print("  cuisine_type top 25:", df1["cuisine_type"].value_counts().head(25).to_dict())
    print("  sample row:", {k: str(v)[:100] for k, v in df1.iloc[0].to_dict().items()})

    df2 = pd.read_csv(RAW_DIR / "foodcom_recipes.csv", low_memory=False)
    print(f"\nfoodcom_recipes.csv: {len(df2):,} rows | cols={list(df2.columns)}")
    print("  sample row:", {k: str(v)[:100] for k, v in df2.iloc[0].to_dict().items()})

    df3 = pd.read_csv(RAW_DIR / "epicurious_13k.csv", low_memory=False)
    print(f"\nepicurious_13k.csv: {len(df3):,} rows | cols={list(df3.columns)}")
    print("  sample row:", {k: str(v)[:100] for k, v in df3.iloc[0].to_dict().items()})

    df4 = pd.read_csv(RAW_DIR / "worldcuisines.csv", low_memory=False)
    print(f"\nworldcuisines.csv: {len(df4):,} rows | cols={list(df4.columns)}")
    print("  sample row:", {k: str(v)[:100] for k, v in df4.iloc[0].to_dict().items()})


if __name__ == "__main__":
    main()
