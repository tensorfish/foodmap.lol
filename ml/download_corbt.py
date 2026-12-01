"""Download the 4 corbt/all-recipes Parquet shards (~807 MB, ~2.14M recipes) into ml/raw/corbt/."""

from __future__ import annotations
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests

OUT_DIR = Path(__file__).resolve().parent / "raw" / "corbt"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SHARDS = [
    ("train_0.parquet", "https://huggingface.co/api/datasets/corbt/all-recipes/parquet/default/train/0.parquet"),
    ("train_1.parquet", "https://huggingface.co/api/datasets/corbt/all-recipes/parquet/default/train/1.parquet"),
    ("train_2.parquet", "https://huggingface.co/api/datasets/corbt/all-recipes/parquet/default/train/2.parquet"),
    ("train_3.parquet", "https://huggingface.co/api/datasets/corbt/all-recipes/parquet/default/train/3.parquet"),
]


def download_shard(fn: str, url: str) -> tuple[str, int, float]:
    dest = OUT_DIR / fn
    if dest.exists() and dest.stat().st_size > 50_000_000:
        return fn, dest.stat().st_size, 0.0
    t0 = time.time()
    part = dest.with_suffix(".parquet.part")
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(part, "wb") as f:
            for chunk in r.iter_content(chunk_size=4 << 20):
                if chunk:
                    f.write(chunk)
    os.replace(part, dest)
    return fn, dest.stat().st_size, time.time() - t0


def main() -> None:
    print(f"Downloading 4 corbt/all-recipes shards into {OUT_DIR} ...")
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download_shard, fn, url): fn for fn, url in SHARDS}
        for fut in as_completed(futs):
            fn, sz, dt = fut.result()
            print(f"  [OK] {fn:16s} {sz / (1024 * 1024):6.1f} MB ({dt:.1f}s)")

    import pyarrow.parquet as pq
    total_rows = 0
    for fn, _ in SHARDS:
        pf = pq.ParquetFile(OUT_DIR / fn)
        total_rows += pf.metadata.num_rows
        if fn == "train_0.parquet":
            print("Schema:", pf.schema_arrow)
            tbl = pf.read_row_group(0).slice(0, 3).to_pydict()
            for i in range(3):
                print(f"  Sample {i}:", {k: str(v[i])[:220] for k, v in tbl.items()})
    print(f"TOTAL corbt/all-recipes rows: {total_rows:,}")


if __name__ == "__main__":
    main()
