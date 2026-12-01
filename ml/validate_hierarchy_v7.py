#!/usr/bin/env python3
"""
Strict validator + spatial-gap benchmark for WORLD_HIERARCHY_V7.json vs WORLD_HIERARCHY_V6.json
against all 1,517 Natural Earth land dots in app/public/js/globeDots.js.
"""
from __future__ import annotations
import json
import math
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
APP_DIR = BASE_DIR.parent / "app" / "public"
V6_PATH = BASE_DIR / "WORLD_HIERARCHY_V6.json"
V7_PATH = BASE_DIR / "WORLD_HIERARCHY_V7.json"
DOTS_PATH = APP_DIR / "js" / "globeDots.js"

GENERIC_STOPWORDS = {
    "chicken", "beef", "pork", "fish", "rice", "soup", "stew", "salad", "cake",
    "bread", "pie", "pasta", "noodles", "curry", "roast", "grilled", "fried",
    "baked", "spicy", "sweet", "sour", "hot", "cold", "meat", "vegetable",
}


def iso2_to_flag(iso2: str) -> str:
    return chr(0x1F1E6 + ord(iso2[0]) - 65) + chr(0x1F1E6 + ord(iso2[1]) - 65)


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


def load_dots() -> list[tuple[float, float]]:
    txt = DOTS_PATH.read_text(encoding="utf-8")
    body = txt.split("Int16Array([")[1].split("])")[0]
    nums = [int(x) for x in re.findall(r"-?\d+", body)]
    assert len(nums) % 2 == 0 and len(nums) > 2000
    return [(nums[i] / 10.0, nums[i + 1] / 10.0) for i in range(0, len(nums), 2)]


def leaf_pins(hier: dict) -> list[tuple[str, str, float, float]]:
    pins = [(r["id"], r["name"], r["lat"], r["lon"]) for r in hier["regions"]]
    for c in hier["countries"]:
        if not c["childIds"]:
            pins.append((c["id"], c["name"], c["lat"], c["lon"]))
    return pins


def main() -> None:
    v6 = json.loads(V6_PATH.read_text(encoding="utf-8"))
    v7 = json.loads(V7_PATH.read_text(encoding="utf-8"))
    errors: list[str] = []

    # 1. Header counts
    if v7.get("version") != 7:
        errors.append(f"Expected version=7, got {v7.get('version')}")
    if v7["continentCount"] != len(v7["continents"]):
        errors.append("continentCount mismatch")
    if v7["countryCount"] != len(v7["countries"]):
        errors.append("countryCount mismatch")
    if v7["subRegionCount"] != len(v7["regions"]):
        errors.append("subRegionCount mismatch")

    cont_ids = {c["id"] for c in v7["continents"]}
    if len(cont_ids) != len(v7["continents"]):
        errors.append("Duplicate continent IDs")

    # 2. Preserve every V6 country & region ID
    v6_cids = {c["id"] for c in v6["countries"]}
    v6_rids = {r["id"] for r in v6["regions"]}
    v7_cids_list = [c["id"] for c in v7["countries"]]
    v7_rids_list = [r["id"] for r in v7["regions"]]
    v7_cids = set(v7_cids_list)
    v7_rids = set(v7_rids_list)

    if len(v7_cids) != len(v7_cids_list):
        errors.append("Duplicate country IDs found!")
    if len(v7_rids) != len(v7_rids_list):
        errors.append("Duplicate region IDs found!")
    if v7_cids & v7_rids:
        errors.append(f"ID collision between countries and regions: {v7_cids & v7_rids}")

    missing_v6_c = v6_cids - v7_cids
    missing_v6_r = v6_rids - v7_rids
    if missing_v6_c:
        errors.append(f"Dropped V6 country IDs: {missing_v6_c}")
    if missing_v6_r:
        errors.append(f"Dropped V6 region IDs: {missing_v6_r}")

    # 3. Validate every country
    seen_iso2: set[str] = set()
    country_by_id = {c["id"]: c for c in v7["countries"]}
    region_by_id = {r["id"]: r for r in v7["regions"]}
    referenced_children: set[str] = set()

    for c in v7["countries"]:
        cid = c["id"]
        iso2 = c.get("iso2", "")
        if not re.fullmatch(r"[A-Z]{2}", iso2):
            errors.append(f"Country {cid}: invalid iso2 '{iso2}'")
        elif iso2 in seen_iso2:
            errors.append(f"Country {cid}: duplicate iso2 '{iso2}'")
        else:
            seen_iso2.add(iso2)
            expected_flag = iso2_to_flag(iso2)
            if c.get("flag") != expected_flag:
                errors.append(f"Country {cid}: flag '{c.get('flag')}' != expected '{expected_flag}'")

        if c.get("continent") not in cont_ids:
            errors.append(f"Country {cid}: invalid continent '{c.get('continent')}'")
        if not (-90.0 <= c.get("lat", 999) <= 90.0 and -180.0 <= c.get("lon", 999) <= 180.0):
            errors.append(f"Country {cid}: invalid lat/lon ({c.get('lat')}, {c.get('lon')})")
        if c.get("prominence") not in (1, 2, 3, 4, 5):
            errors.append(f"Country {cid}: invalid prominence {c.get('prominence')}")

        for field in ("name", "shortName", "keywords", "signatureIngredients", "iconicDishes"):
            if not c.get(field):
                errors.append(f"Country {cid}: missing/empty {field}")

        # Check newly added countries for generic stopword leaks
        if cid not in v6_cids:
            leaks = [kw for kw in c.get("keywords", []) if kw.lower().strip() in GENERIC_STOPWORDS]
            if leaks:
                errors.append(f"New country {cid}: generic stopword keywords {leaks}")

        ch = c.get("childIds", [])
        if len(ch) == 1:
            errors.append(f"Country {cid}: only 1 childId ({ch}); must be 0 or >=2")
        if len(set(ch)) != len(ch):
            errors.append(f"Country {cid}: duplicate childIds")
        for rid in ch:
            if rid not in region_by_id:
                errors.append(f"Country {cid}: unknown childId '{rid}'")
            elif rid in referenced_children:
                errors.append(f"Country {cid}: region '{rid}' referenced by multiple countries")
            else:
                referenced_children.add(rid)

    # 4. Validate every region
    for r in v7["regions"]:
        rid = r["id"]
        pid = r.get("parentCountryId")
        if pid not in country_by_id:
            errors.append(f"Region {rid}: unknown parentCountryId '{pid}'")
        else:
            pc = country_by_id[pid]
            if rid not in pc["childIds"]:
                errors.append(f"Region {rid}: not listed in parent {pid}.childIds")
            if r.get("continent") != pc["continent"]:
                errors.append(f"Region {rid}: continent mismatch with parent {pid}")
            if r.get("iso2") != pc["iso2"]:
                errors.append(f"Region {rid}: iso2 mismatch with parent {pid}")
            if r.get("flag") != pc["flag"]:
                errors.append(f"Region {rid}: flag mismatch with parent {pid}")

        if not (-90.0 <= r.get("lat", 999) <= 90.0 and -180.0 <= r.get("lon", 999) <= 180.0):
            errors.append(f"Region {rid}: invalid lat/lon ({r.get('lat')}, {r.get('lon')})")
        for field in ("name", "shortName", "city", "keywords", "signatureIngredients", "iconicDishes"):
            if not r.get(field):
                errors.append(f"Region {rid}: missing/empty {field}")

        if rid not in v6_rids:
            leaks = [kw for kw in r.get("keywords", []) if kw.lower().strip() in GENERIC_STOPWORDS]
            if leaks:
                errors.append(f"New region {rid}: generic stopword keywords {leaks}")

    if referenced_children != v7_rids:
        errors.append(f"Unreferenced regions: {v7_rids - referenced_children}")

    # 5. Validate continent counts & leafCount
    actual_leaves = len(v7["regions"]) + sum(1 for c in v7["countries"] if not c["childIds"])
    if actual_leaves != v7["leafCount"]:
        errors.append(f"leafCount={v7['leafCount']} != actual {actual_leaves}")
    for cont in v7["continents"]:
        cid = cont["id"]
        cc = sum(1 for c in v7["countries"] if c["continent"] == cid)
        lc = sum(1 for c in v7["countries"] if c["continent"] == cid and not c["childIds"]) + sum(
            1 for r in v7["regions"] if r["continent"] == cid
        )
        if cont["countryCount"] != cc:
            errors.append(f"Continent {cid}: countryCount={cont['countryCount']} != {cc}")
        if cont["leafCount"] != lc:
            errors.append(f"Continent {cid}: leafCount={cont['leafCount']} != {lc}")

    if errors:
        print(f"VALIDATION FAILED ({len(errors)} errors):")
        for e in errors[:40]:
            print("  -", e)
        sys.exit(1)

    print("=== STRUCTURAL VALIDATION PASSED (0 ERRORS) ===")
    print(
        f"  V6 -> V7: {v6['countryCount']} -> {v7['countryCount']} countries (+{v7['countryCount'] - v6['countryCount']}) | "
        f"{v6['subRegionCount']} -> {v7['subRegionCount']} sub-regions (+{v7['subRegionCount'] - v6['subRegionCount']}) | "
        f"{v6['leafCount']} -> {v7['leafCount']} leaves (+{v7['leafCount'] - v6['leafCount']})"
    )
    print(f"  Preserved V6 IDs: {len(v6_cids)}/{len(v6_cids)} countries, {len(v6_rids)}/{len(v6_rids)} regions")
    prom_hist = {p: sum(1 for c in v7["countries"] if c["prominence"] == p) for p in range(1, 6)}
    print(f"  Prominence distribution (1..5): {prom_hist}")

    # 6. Spatial-gap benchmark across ALL 1,517 land dots
    dots = load_dots()
    p6 = leaf_pins(v6)
    p7 = leaf_pins(v7)

    zones = [
        ("GLOBAL (All 1,517 dots)", lambda lat, lon: True),
        ("Siberia & Far East RU", lambda lat, lon: lat >= 50 and (lon >= 60 or lon <= -170)),
        ("Greenland & Arctic NA", lambda lat, lon: lat >= 58 and -169 <= lon <= -20),
        ("Australia (W/C/N/S)", lambda lat, lon: -44 <= lat <= -10 and 112 <= lon <= 155),
        ("Africa (All 54 nations)", lambda lat, lon: -36 <= lat <= 37 and -20 <= lon <= 52),
        ("Western & Northern China", lambda lat, lon: 27 <= lat <= 50 and 75 <= lon <= 135),
        ("Americas (S/C/Carib)", lambda lat, lon: -56 <= lat <= 25 and -118 <= lon <= -34),
        ("Oceania & Pacific Islands", lambda lat, lon: -48 <= lat <= 20 and (lon >= 130 or lon <= -135)),
    ]

    def calc(pins, subset):
        ds = sorted(min(haversine(lat, lon, p[2], p[3]) for p in pins) for lat, lon in subset)
        return (
            ds[-1],
            ds[int(0.95 * len(ds))],
            sum(ds) / len(ds),
            sum(1 for x in ds if x > 1000),
            sum(1 for x in ds if x > 1500),
        )

    print("\n=== SPATIAL-GAP BENCHMARK (1,517 Natural Earth Land Dots) ===")
    print(f"{'Region':26s} | {'Dots':4s} | {'Max km (V6->V7)':17s} | {'P95 km (V6->V7)':17s} | {'Mean (V6->V7)':15s} | {'>1000km':10s} | {'>1500km'}")
    print("-" * 116)
    for label, pred in zones:
        sub = [d for d in dots if pred(d[0], d[1])]
        m6, q6, a6, g6, h6 = calc(p6, sub)
        m7, q7, a7, g7, h7 = calc(p7, sub)
        print(
            f"{label:26s} | {len(sub):4d} | {m6:5.0f} -> {m7:5.0f} km | {q6:5.0f} -> {q7:5.0f} km | "
            f"{a6:4.0f} -> {a7:4.0f} km | {g6:3d} -> {g7:3d} | {h6:3d} -> {h7:3d}"
        )


if __name__ == "__main__":
    main()
