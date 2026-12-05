#!/usr/bin/env python3
"""
FlavorNet-V14 Full-Atlas Cleanup, Deduplication, Misattribution Repair,
Title Hygiene, Staple Backfill, Taxonomy Calibration & Diverse Page-1 Ranking
(app/public/model/atlas.json + app/public/model/dishes.bin)

Combines:
  A. Global systemic rules across all 213 countries:
     - NFKD accent-folded + space-collapsed + sorted-token + transliteration-normalized
       within-country deduplication (pho/phở, borsch/borscht, molokhia/mulukhiyah,
       ful medames/ful mudammas, moin moin/moi moi, biriyani/biryani, tteokbokki/ddukbokki,
       shakshouka/shakshuka, tajine/tagine, houmous/hummus, felafel/falafel, koshari/kushari,
       pao de queijo/pão de queijo, feijoada, coxinha, brigadeiro, choripan, matambre,
       alfajores, egusi, jollof, arancini, cannoli, panettone, lahmacun, kebab, borek/burek, etc.)
     - Global multilingual clickbait / diet / blog-junk / personal-possessive /
       standalone-condiment / drink / fragment / trailing Roman numeral removal
     - Global homograph hijack guard (brazil nut, Spanish para in BR, Egypt Ridge in EG,
       Yukon Gold in CA, Chile Colorado in US, Victoria Sponge in CA, Family Reunion in RE,
       Cayenne in GF, Outback in AU, Hamburg ground-beef in DE, non-Ukrainian Napoleon in UA,
       Western Nougat in IR, Toro in GN, Soya in CM, generic Tilapia in GH, Burgundy Burger in FR,
       Caesar Salad in IT, Persian Polo in CN, Baba Ganoush in MY, etc.)
     - Tighter per-country dish-family caps + hard Page-1 stem diversity in MMR ordering
     - Full V13/V14 savory-pie, archetype, dessert, base, veg & tropical harvest hygiene
  B. Regional Audit Manifest ingestion from:
     - ml/audits/v14_americas.json
     - ml/audits/v14_europe.json
     - ml/audits/v14_asia.json
     - ml/audits/v14_mena_africa.json
     Supporting: drop_ids, reassign_country, rename_clean, missing_staples,
     taxonomy_fixes, and top_canonical.
  C. Strict Safety & Binary Contract Assertions:
     - 100% pure Python stdlib; preserves exact DSH9 flags=63 binary contract
     - Every country >= 6 dishes; country.dishCount & kitchen.dishCount synced
     - All 48 benchmark anchors + verify_model showcase anchors preserved
     - Zero em/en-dashes, zero raw Cyrillic, zero jargon in blurbs, tropical ctx[8] == 0

Usage:
  python3 ml/clean_dataset_v14.py            # Dry run + full diagnostics
  python3 ml/clean_dataset_v14.py --apply    # Write upgraded atlas.json & dishes.bin
"""

from __future__ import annotations

import argparse
import array
import json
import math
import re
import struct
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "app" / "public" / "model"
AUDITS_DIR = ROOT / "ml" / "audits"

MANIFEST_FILES = [
    AUDITS_DIR / "v14_americas.json",
    AUDITS_DIR / "v14_europe.json",
    AUDITS_DIR / "v14_asia.json",
    AUDITS_DIR / "v14_mena_africa.json",
]

CATS = [
    "noodle_soup", "dry_noodle_pasta", "dumpling_filled", "rice_grain_dish",
    "soup_broth", "curry_stew_braise", "flatbread_pizza_pancake", "wrap_taco_sandwich",
    "crisp_fried", "grilled_roasted_seared", "raw_cured_seafood", "fresh_salad",
    "egg_skillet", "dip_small_plate", "dessert_sweet",
]
CAT_IDX = {c: i for i, c in enumerate(CATS)}

# Exact 48 anchors from ml/benchmark_all_planes.mjs + key verifier spot-check anchors.
# We protect ONE best canonical dish ID per anchor so duplicates of an anchor CAN be dropped.
BENCHMARK_ANCHOR_QUERIES = [
    # Curries / Stews / Braises
    "Butter Chicken", "Boeuf Bourguignon", "Beef Rendang", "Moroccan Lamb Tagine",
    "Thai Green Curry Chicken", "Chana Masala", "Dal Makhani", "Feijoada",
    # Noodle Soups & Broths
    "Tonkotsu Ramen", "Pho Bo", "Tom Yum Goong", "French Onion Soup", "Borscht", "Clam Chowder",
    # Dry Noodles & Pasta
    "Pad Thai", "Cacio e Pepe", "Spaghetti Carbonara", "Char Kway Teow", "Dan Dan Noodles",
    # Rice Dishes
    "Hyderabadi Biryani", "Paella Valenciana", "Nasi Goreng", "Bibimbap", "Hong Kong Clay Pot Rice",
    # Dumplings & Stuffed
    "Polish Pierogi Ruskie", "Xiao Long Bao", "Japanese Pork Gyoza", "Empanadas",
    # Grilled / Charred / BBQ
    "Chicken Satay", "Bulgogi", "Peking Duck", "Grilled Octopus", "Carne Asada",
    # Crisp & Fried
    "Tonkatsu Pork", "Fish and Chips", "Falafel", "Korean Fried Chicken",
    # Fresh & Raw / Salads
    "Peruvian Ceviche", "Caesar Salad", "Som Tum", "Gazpacho",
    # Flatbread / Handheld / Vegetarian
    "Margherita Pizza", "Banh Mi", "Shakshuka",
    # Desserts & Frozen Sweets
    "Apple Pie", "Tiramisu", "Chocolate Mousse", "Crème Brûlée",
    # Additional verify_model / QA spot-check anchors
    "Samosa", "Bean and Cheese Burrito", "Tacos al Pastor", "Pavlova",
    "Jollof Rice", "Doro Wat", "Risotto alla Milanese", "Hainanese Chicken Rice",
    "Laksa", "Mapo Tofu", "Khinkali", "Walnut Baklava",
]

BANNED_BLURB_WORDS = [
    "vector", "embedding", "latent", "svd", "pca", "neural", "algorithm",
    "cosine", "similarity", "match %", "translated into", "weights",
    "quantized", "inference", "token", "dimension", "z_soul", "z_cuisine", "converter",
]
BANNED_BLURB_RES = [
    (w, re.compile(rf"\b{re.escape(w)}\b", re.I)) for w in BANNED_BLURB_WORDS
]

# Exact verify_model.mjs guards so we guarantee 0 hits
VERIFY_NON_DISH_RE = re.compile(
    r"\b(frosting|icing|glaze|buttercream|fondant|ganache|spice mix|spice blend|"
    r"seasoning mix|seasoning blend|dry rub|barbecue rub|bbq rub|salad dressing|"
    r"vinaigrette|marinade|simple syrup|smoothie|milkshake|cocktail|margarita|"
    r"mojito|lemonade)\b",
    re.I,
)
VERIFY_NON_DISH_ALLOW_RE = re.compile(
    r"\b(glazed|roast|cake|tart|pie|cookie|brownie|danish|cheesecake|pastry|bun|roll|"
    r"scone|muffin|bread|loaf|chicken|pork|beef|salmon|duck|taco|tilapia|fish|shrimp|"
    r"bites|wings|ribs|steak|tofu|lamb|prawn|noodle|rice|curry|stew|soup|ham|turkey|"
    r"carrot|sweet potato|doughnut|donut)\b",
    re.I,
)
VERIFY_SPAM_RE = re.compile(
    r"\b(keto|ketogenic|low[- ]carb|weight[- ]watchers?|instant[- ]pot|crock[- ]?pot|"
    r"slow[- ]cooker|air[- ]fryer|thermomix|microwave|copycat|fakeaway|dump[- ]and[- ]|"
    r"marry me|how to make|foods? to try|top \d+|mom'?s|outback steakhouse)\b",
    re.I,
)


def fold_ascii(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return (
        s.lower()
        .replace("ı", "i").replace("ł", "l").replace("ø", "o")
        .replace("đ", "d").replace("ð", "d").replace("þ", "th")
        .replace("æ", "ae").replace("œ", "oe").replace("ß", "ss")
        .strip()
    )


def pad4_len(n: int) -> int:
    return (n + 3) & ~3


def write_padded(buf: bytearray, data: bytes) -> None:
    buf.extend(data)
    rem = len(buf) & 3
    if rem:
        buf.extend(b"\x00" * (4 - rem))


# ===========================================================================
# 1. Binary Reader / Writer for DSH9 (flags=63)
# ===========================================================================

class DishesBin:
    def __init__(self, path: Path) -> None:
        raw = path.read_bytes()
        magic, n, d_soul, n_flav, n_arch, flags = struct.unpack_from("<6I", raw, 0)
        assert magic == 0x39485344 and flags == 63, f"Unexpected header: 0x{magic:x} flags={flags}"
        self.n = n
        self.d_soul = d_soul
        self.n_flav = n_flav
        self.n_arch = n_arch
        self.flags = flags

        off = 24

        def take_arr(code: str, count: int, pad: bool = True) -> array.array:
            nonlocal off
            a = array.array(code)
            sz = count * a.itemsize
            a.frombytes(raw[off : off + sz])
            off = pad4_len(off + sz) if pad else off + sz
            return a

        zs_raw = take_arr("b", n * d_soul)
        self.zs_rows = [zs_raw[i * d_soul : (i + 1) * d_soul] for i in range(n)]
        self.zs_scales = list(take_arr("f", n, pad=False))

        flav_raw = take_arr("B", n * n_flav)
        self.flav = [list(flav_raw[i * n_flav : (i + 1) * n_flav]) for i in range(n)]
        self.arch = list(take_arr("B", n))
        self.reg_spec = list(take_arr("B", n))
        ctx_raw = take_arr("B", n * 20)
        self.ctx = [list(ctx_raw[i * 20 : (i + 1) * 20]) for i in range(n)]
        self.lineage = list(take_arr("B", n))

        (d_core,) = struct.unpack_from("<I", raw, off)
        off += 4
        self.d_core = d_core
        zc_raw = take_arr("b", n * d_core)
        self.zc_rows = [zc_raw[i * d_core : (i + 1) * d_core] for i in range(n)]
        self.zc_scales = list(take_arr("f", n, pad=False))

        cp_raw = take_arr("B", n * 7)
        self.craft_probs = [list(cp_raw[i * 7 : (i + 1) * 7]) for i in range(n)]
        self.cook_cal = list(take_arr("H", n))

        self.cat = list(take_arr("B", n))
        self.subfmt = list(take_arr("B", n))
        self.dish_flags = list(take_arr("B", n))
        self.quality = list(take_arr("b", n))
        self.meat_title = list(take_arr("I", n, pad=False))
        self.meat_all = list(take_arr("I", n, pad=False))
        self.hero_t_lo = list(take_arr("I", n, pad=False))
        self.hero_t_hi = list(take_arr("I", n, pad=False))
        self.hero_a_lo = list(take_arr("I", n, pad=False))
        self.hero_a_hi = list(take_arr("I", n, pad=False))
        self.prot_title = list(take_arr("H", n))
        self.prot_all = list(take_arr("H", n))
        self.carrier = list(take_arr("H", n))
        self.dessert = list(take_arr("H", n))
        self.spice_mask = list(take_arr("H", n))
        self.veg_title = list(take_arr("H", n))
        self.veg_all = list(take_arr("H", n))

    def unpack_zs(self, idx: int) -> list[float]:
        sc = self.zs_scales[idx]
        row = self.zs_rows[idx]
        v = [x * sc for x in row]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def unpack_zc(self, idx: int) -> list[float]:
        sc = self.zc_scales[idx]
        row = self.zc_rows[idx]
        v = [x * sc for x in row]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    @staticmethod
    def pack_vec_int8(vec: list[float]) -> tuple[array.array, float]:
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        u = [x / norm for x in vec]
        mx = max((abs(x) for x in u), default=1e-6)
        sc = mx / 127.0 if mx > 1e-8 else 1e-6
        q = array.array("b", [max(-127, min(127, int(round(x / sc)))) for x in u])
        return q, sc

    def append_row(self, row: dict) -> int:
        idx = len(self.arch)
        self.zs_rows.append(row["zs_row"])
        self.zs_scales.append(row["zs_scale"])
        self.flav.append(row["flav"])
        self.arch.append(row["arch"])
        self.reg_spec.append(row["reg_spec"])
        self.ctx.append(row["ctx"])
        self.lineage.append(row["lineage"])
        self.zc_rows.append(row["zc_row"])
        self.zc_scales.append(row["zc_scale"])
        self.craft_probs.append(row["craft_probs"])
        self.cook_cal.append(row["cook_cal"])
        self.cat.append(row["cat"])
        self.subfmt.append(row["subfmt"])
        self.dish_flags.append(row["dish_flags"])
        self.quality.append(row["quality"])
        self.meat_title.append(row["meat_title"])
        self.meat_all.append(row["meat_all"])
        self.hero_t_lo.append(row["hero_t_lo"])
        self.hero_t_hi.append(row["hero_t_hi"])
        self.hero_a_lo.append(row["hero_a_lo"])
        self.hero_a_hi.append(row["hero_a_hi"])
        self.prot_title.append(row["prot_title"])
        self.prot_all.append(row["prot_all"])
        self.carrier.append(row["carrier"])
        self.dessert.append(row["dessert"])
        self.spice_mask.append(row["spice_mask"])
        self.veg_title.append(row["veg_title"])
        self.veg_all.append(row["veg_all"])
        self.n = len(self.arch)
        return idx

    def reindex(self, keep_indices: list[int]) -> None:
        self.zs_rows = [self.zs_rows[i] for i in keep_indices]
        self.zs_scales = [self.zs_scales[i] for i in keep_indices]
        self.flav = [self.flav[i] for i in keep_indices]
        self.arch = [self.arch[i] for i in keep_indices]
        self.reg_spec = [self.reg_spec[i] for i in keep_indices]
        self.ctx = [self.ctx[i] for i in keep_indices]
        self.lineage = [self.lineage[i] for i in keep_indices]
        self.zc_rows = [self.zc_rows[i] for i in keep_indices]
        self.zc_scales = [self.zc_scales[i] for i in keep_indices]
        self.craft_probs = [self.craft_probs[i] for i in keep_indices]
        self.cook_cal = [self.cook_cal[i] for i in keep_indices]
        self.cat = [self.cat[i] for i in keep_indices]
        self.subfmt = [self.subfmt[i] for i in keep_indices]
        self.dish_flags = [self.dish_flags[i] for i in keep_indices]
        self.quality = [self.quality[i] for i in keep_indices]
        self.meat_title = [self.meat_title[i] for i in keep_indices]
        self.meat_all = [self.meat_all[i] for i in keep_indices]
        self.hero_t_lo = [self.hero_t_lo[i] for i in keep_indices]
        self.hero_t_hi = [self.hero_t_hi[i] for i in keep_indices]
        self.hero_a_lo = [self.hero_a_lo[i] for i in keep_indices]
        self.hero_a_hi = [self.hero_a_hi[i] for i in keep_indices]
        self.prot_title = [self.prot_title[i] for i in keep_indices]
        self.prot_all = [self.prot_all[i] for i in keep_indices]
        self.carrier = [self.carrier[i] for i in keep_indices]
        self.dessert = [self.dessert[i] for i in keep_indices]
        self.spice_mask = [self.spice_mask[i] for i in keep_indices]
        self.veg_title = [self.veg_title[i] for i in keep_indices]
        self.veg_all = [self.veg_all[i] for i in keep_indices]
        self.n = len(keep_indices)

    def to_bytes(self) -> bytes:
        n = len(self.arch)
        buf = bytearray()
        buf.extend(struct.pack("<6I", 0x39485344, n, self.d_soul, self.n_flav, self.n_arch, self.flags))

        zs_flat = array.array("b")
        for r in self.zs_rows:
            zs_flat.extend(r)
        write_padded(buf, zs_flat.tobytes())
        buf.extend(array.array("f", self.zs_scales).tobytes())

        flav_flat = array.array("B")
        for r in self.flav:
            flav_flat.extend(r)
        write_padded(buf, flav_flat.tobytes())
        write_padded(buf, array.array("B", self.arch).tobytes())
        write_padded(buf, array.array("B", self.reg_spec).tobytes())

        ctx_flat = array.array("B")
        for r in self.ctx:
            ctx_flat.extend(r)
        write_padded(buf, ctx_flat.tobytes())
        write_padded(buf, array.array("B", self.lineage).tobytes())

        buf.extend(struct.pack("<I", self.d_core))
        zc_flat = array.array("b")
        for r in self.zc_rows:
            zc_flat.extend(r)
        write_padded(buf, zc_flat.tobytes())
        buf.extend(array.array("f", self.zc_scales).tobytes())

        cp_flat = array.array("B")
        for r in self.craft_probs:
            cp_flat.extend(r)
        write_padded(buf, cp_flat.tobytes())
        write_padded(buf, array.array("H", self.cook_cal).tobytes())

        write_padded(buf, array.array("B", self.cat).tobytes())
        write_padded(buf, array.array("B", self.subfmt).tobytes())
        write_padded(buf, array.array("B", self.dish_flags).tobytes())
        write_padded(buf, array.array("b", self.quality).tobytes())
        buf.extend(array.array("I", self.meat_title).tobytes())
        buf.extend(array.array("I", self.meat_all).tobytes())
        buf.extend(array.array("I", self.hero_t_lo).tobytes())
        buf.extend(array.array("I", self.hero_t_hi).tobytes())
        buf.extend(array.array("I", self.hero_a_lo).tobytes())
        buf.extend(array.array("I", self.hero_a_hi).tobytes())
        write_padded(buf, array.array("H", self.prot_title).tobytes())
        write_padded(buf, array.array("H", self.prot_all).tobytes())
        write_padded(buf, array.array("H", self.carrier).tobytes())
        write_padded(buf, array.array("H", self.dessert).tobytes())
        write_padded(buf, array.array("H", self.spice_mask).tobytes())
        write_padded(buf, array.array("H", self.veg_title).tobytes())
        write_padded(buf, array.array("H", self.veg_all).tobytes())
        return bytes(buf)


# ===========================================================================
# 2. V11 Binary Bitmask Inference (for synthesized missing_staples)
# ===========================================================================

PROTEIN_PATTERNS: list[tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(chicken|poulet|pollo|huhn|hahnchen|ayam|tori|murgh|dak|gai|hen|capon|poussin|coq|manok|tavuk|frango|kurczak)\b")),
    (1 << 1, re.compile(r"\b(duck|canard|pato|ente|anatra|kamo|bebek|magret|foie gras|goose|quail|pheasant|pigeon|squab|guinea fowl)\b")),
    (1 << 2, re.compile(r"\b(beef|veal|veau|vitello|kalb|ternera|brisket|oxtail|short ribs?|sirloin|ribeye|filet|boeuf|manzo|rind|gyu|kalbi|galbi|venison|deer|elk|reindeer|bison|osso ?buco|sauerbraten|stroganoff|pastrami|corned beef|rabbit|hare|boar|meatball|meatballs|keema|kibbeh|sucuk|matambre|lomo saltado|picanha|carne seca|charque|bife|churrasco)\b")),
    (1 << 3, re.compile(r"\b(lamb|mutton|goat(?!\s+cheese)|chivo|cabrito|cordero|agneau|agnello|lamm|gosht|kleftiko|haggis|kuzu|isi ewu|rogan josh)\b")),
    (1 << 4, re.compile(r"\b(pork|schwein|cerdo|maiale|porc|schabowy|dwaeji|buta|bacon|ham|prosciutto|pancetta|panceta|chorizo|salami|pepperoni|mortadella|baboy|pork belly|samgyeopsal|carnitas|char siu|tonkatsu|chashu|kielbasa|bratwurst|lardon|jamon|guanciale|nduja|spare ?ribs?|al pastor|cochinita|lechon|sisig|andouille|porchetta|salsiccia|lingui[çc]a|feijoada)\b|(?<!turkey )(?<!chicken )(?<!beef )(?<!lamb )(?<!veal )(?<!vegan )(?<!veggie )(?<!soy )\bsausage\b")),
    (1 << 5, re.compile(r"\b(fish|salmon|saumon|salmone|lachs|lox|gravlax|tuna|thon|tonno|atun|maguro|cod|halibut|trout|sea bass|branzino|bass|snapper|mackerel|sardines?|anchovy|herring|catfish|tilapia|haddock|swordfish|mahi|bacalhau|bacalao|pescado|poisson|ikan|peixe|saba|unagi|eel|flounder|sole|perch|carp|pike|barramundi|pollock|whitefish|monkfish|pomfret|bream|turbot|moqueca)\b")),
    (1 << 6, re.compile(r"\b(shrimp|prawn|prawns|camarao|camaron|gambas|ebi|crab|crabs|lobster|clam|clams|mussel|mussels|oyster|oysters|squid|calamari|octopus|pulpo|polpo|tako|scallop|scallops|crawfish|crayfish|langoustine|scampi|vongole|crevettes?|acaraje|bobo de camarao)\b")),
    (1 << 7, re.compile(r"\b(egg|eggs|omelet|omelette|frittata|shakshuka|quiche|tamago|oyako|huevos|menemen|tortilla espanola)\b")),
    (1 << 8, re.compile(r"\b(tofu|tempeh|seitan)\b")),
    (1 << 9, re.compile(r"\b(lentil|dal|daal|dahl|chickpea|garbanzo|black bean|kidney bean|pinto bean|white bean|cannellini|fava|broad bean|split pea|mung bean|black[- ]?eyed pea|cowpea|hummus|falafel|chana|chole|rajma|ful medames|cassoulet|feijoada|frijoles|feijao|koshari|koshary|harira|mercimek)\b")),
    (1 << 10, re.compile(r"\b(paneer|halloumi|ricotta|mozzarella|burrata|feta|cheddar|parmesan|pecorino|gruyere|brie|queso|queijo|cheese|fontina|raclette|fondue|cacio|catupiry|requeijao|coalho)\b")),
    (1 << 11, re.compile(r"\b(turkey|dinde|pavo|tacchino|pute|hindi)\b")),
]

MEAT_HERO_PATTERNS: list[tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(chicken|poulet|pollo|huhn|hahnchen|ayam|tori|murgh|dak|gai|hen|capon|poussin|coq|manok|tavuk|frango|kurczak)\b")),
    (1 << 1, re.compile(r"\b(duck(?!\s+eggs?)|canard|pato|ente|anatra|kamo|bebek|magret|foie gras)\b")),
    (1 << 2, re.compile(r"\b(turkey|dinde|pavo|tacchino|pute|hindi)\b")),
    (1 << 3, re.compile(r"\b(goose|quail|pheasant|pigeon|squab|guinea fowl)\b")),
    (1 << 4, re.compile(r"\b(beef|brisket|oxtail|short ribs?|sirloin|ribeye|filet|boeuf|carne asada|carne guisada|manzo|rind|gyu|kalbi|galbi|bison|sauerbraten|stroganoff|pastrami|corned beef|sucuk|matambre|bistecca|entrecote|lomo saltado|picanha|carne seca|charque)\b")),
    (1 << 5, re.compile(r"\b(veal|veau|vitello|kalb|ternera|osso ?buco|blanquette de veau)\b")),
    (1 << 6, re.compile(r"\b(lamb|mutton|agneau|cordero|agnello|lamm|kuzu|gosht|kleftiko|haggis)\b")),
    (1 << 7, re.compile(r"\b(goat(?!\s+cheese)|cabrito|chivo|capretto|isi ewu|curry goat)\b")),
    (1 << 8, re.compile(r"\b(pork|schwein|cerdo|maiale|porc|schabowy|dwaeji|buta|bacon|ham|prosciutto|pancetta|chorizo|salami|pepperoni|pork belly|samgyeopsal|carnitas|char siu|tonkatsu|chashu|kielbasa|bratwurst|lardon|jamon|guanciale|nduja|spare ?ribs?|al pastor|cochinita|lechon|sisig|andouille|porchetta|salsiccia|lingui[çc]a)\b|(?<!turkey )(?<!chicken )(?<!beef )(?<!lamb )(?<!veal )(?<!vegan )(?<!veggie )(?<!soy )\bsausage\b")),
    (1 << 9, re.compile(r"\b(rabbit|hare|lapin|conejo|coniglio)\b")),
    (1 << 10, re.compile(r"\b(venison|deer|elk|reindeer|moose)\b")),
    (1 << 11, re.compile(r"\b(wild boar|boar|cinghiale|sanglier)\b")),
    (1 << 12, re.compile(r"\b(salmon|saumon|salmone|lachs|lox|gravlax)\b")),
    (1 << 13, re.compile(r"\b(tuna|thon|tonno|atun|maguro|ahi)\b")),
    (1 << 14, re.compile(r"\b(cod|bacalhau|bacalao|morue|merluzzo|haddock)\b")),
    (1 << 15, re.compile(r"\b(sardines?|sarde|herring|mackerel|saba|kipper|sprat)\b")),
    (1 << 16, re.compile(r"\b(trout|forelle|truite|trota|eel|unagi)\b")),
    (1 << 17, re.compile(r"\b(halibut|flounder|sole|turbot|monkfish|sea bass|branzino|bass|barramundi|snapper|tilapia|catfish|carp|pike|perch|mahi|swordfish|dorade|pomfret|bream|pollock|whitefish)\b")),
    (1 << 18, re.compile(r"\b(shrimp|prawn|prawns|camarao|gambas|camaron|crevettes?|ebi|scampi|langoustine|crawfish|crayfish)\b")),
    (1 << 19, re.compile(r"\b(crab|crabs|crabe|cangrejo|kani)\b")),
    (1 << 20, re.compile(r"\b(lobster|lobsters|homard|langosta)\b")),
    (1 << 21, re.compile(r"\b(clam|clams|vongole|almejas?|cockles?)\b")),
    (1 << 22, re.compile(r"\b(mussel|mussels|moules|cozze|mejillones|midye)\b")),
    (1 << 23, re.compile(r"\b(oyster|oysters|scallop|scallops|hotate)\b")),
    (1 << 24, re.compile(r"\b(squid|calamari|calamares|ika|cuttlefish|sotong)\b")),
    (1 << 25, re.compile(r"\b(octopus|pulpo|polpo|tako|takoyaki|nakji)\b")),
]

CARRIER_PATTERNS: list[tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(rice|risotto|paella|pilaf|pulao|biryani|congee|arroz|donburi|bibimbap|nasi|jollof|khichdi|onigiri|sushi|kimbap|plov|kabsa|mandi|tahdig|baiao|koshari|koshary|couscous)\b")),
    (1 << 1, re.compile(r"\b(noodle|noodles|ramen|pho|udon|soba|laksa|pad thai|chow mein|lo mein|dan dan|vermicelli|pasta|spaghetti|penne|rigatoni|fettuccine|linguine|tagliatelle|lasagna|macaroni|gnocchi|orzo|spatzle|fideua|pancit|mee|mi goreng|japchae|cacio e pepe|carbonara|amatriciana|bolognese)\b")),
    (1 << 2, re.compile(r"\b(soup|broth|ramen|pho|laksa|chowder|bisque|borscht|consomme|gumbo|pozole|sancocho|sinigang|tom yum|caldo|sopa|zuppa|bouillabaisse|miso|jjigae|shorba|corbasi|harira|soto|bak kut teh|menudo|solyanka|zurek|rasam|gazpacho|minestrone)\b")),
    (1 << 3, re.compile(r"\b(curry|stew|braise|braised|ragout|ragu|goulash|tagine|tajine|blanquette|rendang|korma|masala|vindaloo|mole|adobo|bourguignon|cassoulet|feijoada|moqueca|bobo|strogonoff|stroganoff|escondidinho|chili|birria|guiso|estofado|wat|wot|mafe|yassa|paprikash|ghormeh|fesenjan|nihari|haleem|egusi|molokhia)\b")),
    (1 << 4, re.compile(r"\b(pizza|flatbread|naan|roti|paratha|chapati|focaccia|pide|lahmacun|khachapuri|manakish|flammkuchen|galette|crepe|dosa|injera|arepa|pupusa|quesadilla|okonomiyaki|jeon|banh xeo|blini|socca|piadina|lavash|rosti|latke|pancake|tapioca|pao de queijo)\b")),
    (1 << 5, re.compile(r"\b(taco|tacos|burrito|wrap|sandwich|burger|banh mi|shawarma|gyro|gyros|doner|souvlaki|kathi roll|spring roll|summer roll|po boy|cheesesteak|panini|croque|bocadillo|torta|bao|sando|smorrebrod|chivito|choripan|vada pav|fajita|doubles)\b")),
    (1 << 6, re.compile(r"\b(dumpling|gyoza|pierogi|pelmeni|varenyky|momo|manti|khinkali|ravioli|tortellini|xiao long bao|wonton|shumai|samosa|empanada|saltena|pastilla|pasty|calzone|knish|kibbeh|arancini|tamale|dolma|sarma|borek|burek|spanakopita|tourtiere|pot pie|hand pie|pastel|coxinha|empadao)\b")),
    (1 << 7, re.compile(r"\b(grill|grilled|roast|roasted|bbq|barbecue|kebab|kabob|skewer|satay|yakitori|tandoori|tikka|charred|smoked|asado|churrasco|picanha|jerk|suya|nyama choma|steak|chops?|peking duck|bulgogi|galbi|samgyeopsal|teriyaki)\b")),
    (1 << 8, re.compile(r"\b(fried|crispy|crisp|tempura|katsu|tonkatsu|karaage|pakora|bhaji|fritter|croquette|falafel|schnitzel|milanesa|fish and chips|wings|chicharron|beignet|churro|lumpia|egg roll|tostones|calamari|acaraje|pastel|coxinha|bolinho)\b")),
    (1 << 9, re.compile(r"\b(salad|slaw|ceviche|tartare|crudo|carpaccio|poke|sashimi|aguachile|tiradito|kinilaw|kokoda|tabbouleh|fattoush|som tum|larb|caprese|panzanella|nicoise)\b")),
]
FMT_DEFAULT_CARRIER = [
    1 << 3, 1 << 2, 1 << 1, 1 << 0, 1 << 5, 1 << 4, 1 << 6, 1 << 7,
    1 << 8, 1 << 7, (1 << 3) | (1 << 7), 1 << 9, 0, 0, 1 << 7, 0,
]

SPICE_COMBO_PATTERNS: list[tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(chili|chile|chilli|habanero|jalapeno|serrano|cayenne|gochugaru|gochujang|sichuan|mapo|chipotle|harissa|sambal|peri[- ]?peri|scotch bonnet|red pepper flake|chili oil|chili paste|hot sauce|sriracha|aji amarillo|aji panca|poblano|ancho|guajillo|aleppo|malagueta)\b")),
    (1 << 1, re.compile(r"\b(cinnamon|cardamom|clove|nutmeg|star anise|allspice|five spice|saffron|fennel seed|caraway|juniper|anise)\b")),
    (1 << 2, re.compile(r"\b(cumin|coriander|turmeric|fenugreek|garam masala|curry powder|curry paste|tagine|birria|paprikash|rendang|ras el hanout|baharat|berbere|paprika|sumac|za'atar|zaatar|annatto|achiote|mustard seed|togarashi|tandoori|masala|curry leaf|urucum)\b")),
    (1 << 3, re.compile(r"\b(basil|cilantro|mint|parsley|dill|tarragon|thyme|rosemary|oregano|sage|lemongrass|kaffir lime|shiso|scallion|chive|marjoram|epazote|bay leaf|culantro|perilla)\b")),
    (1 << 4, re.compile(r"\b(soy sauce|fish sauce|miso|oyster sauce|gochujang|doenjang|doubanjiang|shrimp paste|belacan|terasi|anchovy|worcestershire|dashi|kombu|bonito|parmesan|pecorino|truffle|kimchi|sauerkraut|tamari|hoisin|kecap manis|shaoxing|nori)\b")),
    (1 << 5, re.compile(r"\b(ginger|galangal|pandan|garlic|shallot|leek)\b")),
    (1 << 6, re.compile(r"\b(butter|ghee|heavy cream|cream|coconut milk|coconut cream|mascarpone|yogurt|creme fraiche|sour cream|buttermilk|bechamel|ricotta|condensed milk)\b")),
    (1 << 7, re.compile(r"\b(lime|lemon|yuzu|vinegar|tamarind|pomegranate|tomato|white wine|red wine|sherry|calamansi|pickle|caper|olive(?!\s+oil))\b")),
    (1 << 8, re.compile(r"\b(smoked|chipotle|bacon|pancetta|chorizo|charred|charcoal|barbecue|bbq|katsuobushi|wood[- ]?fired|roasted)\b")),
    (1 << 9, re.compile(r"\b(honey|brown sugar|mirin|hoisin|teriyaki|kecap manis|palm sugar|maple|apricot|raisin|prune|pomegranate molasses|sweet chili|pineapple|jaggery|molasses|dulce de leche|caramel)\b")),
]

VEG_PRODUCE_PATTERNS: list[tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(potato|potatoes|rosti|latke|gnocchi|aloo|papas|sweet potato|yam|yuca|cassava|manioc|mandioca|taro|plantain)\b")),
    (1 << 1, re.compile(r"\b(eggplant|aubergine|baingan|brinjal|nasu|berenjena|melanzane|baba ghanoush|imam bayildi|caponata|moussaka)\b")),
    (1 << 2, re.compile(r"\b(tomato|tomatoes|pomodoro|marinara|shakshuka|gazpacho|tomate|passata)\b")),
    (1 << 3, re.compile(r"\b(spinach|kale|chard|collard|mustard green|bok choy|saag|palak|watercress|arugula|broccoli|molokhia|jute)\b")),
    (1 << 4, re.compile(r"\b(cabbage|kimchi|sauerkraut|napa|slaw|choucroute|kraut)\b")),
    (1 << 5, re.compile(r"\b(mushroom|mushrooms|shiitake|porcini|chanterelle|portobello|enoki|champignon|funghi|truffle)\b")),
    (1 << 6, re.compile(r"\b(bell pepper|poblano|jalapeno|peppers|capsicum|pimento|chile relleno|piperade|lecso)\b")),
    (1 << 7, re.compile(r"\b(corn|maize|polenta|grits|elote|hominy|tamale|arepa|pupusa|choclo|humita|cachapa|masa|pamonha)\b")),
    (1 << 8, re.compile(r"\b(pumpkin|squash|butternut|zucchini|courgette|kabocha|calabaza|ratatouille)\b")),
    (1 << 9, re.compile(r"\b(cauliflower|daikon|radish|turnip|beet|beetroot|carrot|cenoura|parsnip|celeriac|lotus root)\b")),
    (1 << 10, re.compile(r"\b(leek|artichoke|asparagus|fennel|okra|bamboo shoot|green bean|peas|edamame|cucumber|papaya)\b")),
    (1 << 11, re.compile(r"\b(coconut milk|coconut cream|heavy cream|sour cream|creme fraiche|yogurt|buttermilk|bechamel|korma|alfredo|carbonara|mascarpone)\b")),
    (1 << 12, re.compile(r"\b(peanut|almond|walnut|cashew|pistachio|pine nut|sesame|tahini|hazelnut|pecan|chestnut|satay|mafe|fesenjan|mole|pesto)\b")),
    (1 << 13, re.compile(r"\b(lime|lemon|yuzu|tamarind|pomegranate|mango|pineapple|apple|pear|plum|apricot|fig|date|avocado|olive(?!\s+oil)|caper|passionfruit|maracuja)\b")),
]

DESSERT_FORM_PATTERNS: list[tuple[int, re.Pattern]] = [
    (1 << 14, re.compile(r"\b(arroz con leche|arroz doce|sutlac|kheer|payasam|rice pudding|sticky rice|tapioca|sago|bubur|pulut hitam|firni|biko|mazamorra)\b")),
    (1 << 0, re.compile(r"\b(cakes?|tortes?|gateau|bolo|tarta|cheesecakes?|sponge|chiffon|castella|medovik|tres leches|brownies?|cupcakes?|muffins?|lamingtons?|sachertorte|cuca|kuchen|kek|sharlotka)\b")),
    (1 << 1, re.compile(r"\b(pies?|tarts?|tarte|tartlets?|taart|galettes?|crostata|clafoutis?|cobblers?|crumbles?|strudels?|pastel de nata|egg tarts?|melktert|tarte tatin|key lime|pecan pie|apple pie)\b")),
    (1 << 2, re.compile(r"\b(churros?|donuts?|doughnuts?|beignets?|zeppole|bomboloni|paczki|oliebollen|lokma|loukoumades|jalebi|gulab jamun|puff puff|mandazi|koeksister|picarones|bunuelos?|sopapillas?|malasadas?|fritters?|bolinho de chuva|rabanada|torrijas|hotteok)\b")),
    (1 << 3, re.compile(r"\b(baklava|knafeh|sfogliatell[ae]|cannoli|mille[- ]feuille|croissants?|kouign[- ]amann|danish|galaktoboureko|kataifi|basbousa|eclairs?|profiteroles?|paris[- ]brest|ensaimada)\b")),
    (1 << 4, re.compile(r"\b(puddings?|custards?|flan|creme brulee|panna cotta|mousse|tiramisu|zabaglione|trifle|natillas|crema catalana|leche flan|pudim|quindim|malva|rasmalai|umm ali|om ali|mahalabia|muhallebi|cendol|halo[- ]halo|pave|serradura|budino)\b")),
    (1 << 5, re.compile(r"\b(ice[- ]?cream|gelato|sorbet|granita|kulfi|bingsu|kakigori|semifreddo|affogato|paletas?|falooda|dondurma|bastani)\b")),
    (1 << 6, re.compile(r"\b(cookies?|biscuits?|shortbread|macarons?|macaroons?|biscotti|alfajor|alfajores|polvoron|speculaas|stroopwafel|madeleines?|financiers?|lebkuchen|rugelach|maamoul|melomakarona|kourabiedes|nanaimo|anzac|amaretti|mooncakes?)\b")),
    (1 << 7, re.compile(r"\b(brigadeiros?|beijinho|truffles?|fudge|marzipan|halva|ladoo|barfi|peda|sandesh|rasgulla|mochi|daifuku|dorayaki|taiyaki|tangyuan|kuih|kue|bibingka|puto|cocada|dulce de leche|lokum|pavlova|candy|pacoca)\b")),
    (1 << 8, re.compile(r"\b(pancakes?|waffles?|crepes?|syrnyky|syrniki|aebleskiver|poffertjes|kaiserschmarrn|french toast|scones?|brioche|cinnamon rolls?|kanelbulle|semla|pan dulce|concha|panettone|pandoro|babka|stollen|pulla)\b")),
]
DESSERT_FLAV_PATTERNS: list[tuple[int, re.Pattern]] = [
    (1 << 9, re.compile(r"\b(chocolate|cocoa|cacao|espresso|coffee|mocha|tiramisu|brownies?|brigadeiros?)\b")),
    (1 << 10, re.compile(r"\b(apple|pear|berry|strawberry|blueberry|raspberry|cherry|peach|apricot|plum|lemon|lime|orange|yuzu|fig|date|raisin|cranberry|rhubarb|pumpkin|carrot|cenoura)\b")),
    (1 << 11, re.compile(r"\b(almond|pistachio|walnut|hazelnut|pecan|peanut|cashew|sesame|tahini|marzipan|praline|chestnut)\b")),
    (1 << 12, re.compile(r"\b(cinnamon|cardamom|vanilla|nutmeg|clove|ginger|saffron|rose water|orange blossom|anise|matcha)\b")),
    (1 << 13, re.compile(r"\b(caramel|honey|maple|dulce de leche|condensed milk|mascarpone|ricotta|cream cheese|whipped cream|custard|heavy cream|pudim|flan)\b")),
    (1 << 15, re.compile(r"\b(mango|coconut|banana|plantain|pineapple|passionfruit|maracuja|papaya|pandan|ube|guava|goiaba)\b")),
]


def compute_mask(text: str, patterns: list[tuple[int, re.Pattern]]) -> int:
    m = 0
    for bit, rx in patterns:
        if rx.search(text):
            m |= bit
    return m


def rebuild_craft_probs(old_probs: list[int], new_lane: int) -> list[int]:
    p = [max(2.0, float(v) * 0.45) for v in old_probs]
    p[new_lane] = max(175.0, sum(p) * 1.5)
    tot = sum(p) or 1.0
    out = [max(1, min(255, int(round(255.0 * v / tot)))) for v in p]
    mx_other = max(out[k] for k in range(7) if k != new_lane)
    if out[new_lane] <= mx_other:
        out[new_lane] = min(255, mx_other + 12)
    return out


# ===========================================================================
# 3. Global Homograph Hijack Guard, Title Hygiene & Multilingual Junk Rules
# ===========================================================================

# Authentic dishes trapped in wrong country -> reassign to real home country
GLOBAL_HOMOGRAPH_REASSIGN: list[tuple[str, re.Pattern, str]] = [
    ("it", re.compile(r"\bcaesar\s+salad\b", re.I), "mx"),
    ("us", re.compile(r"\bchiles?\s+colorados?\b", re.I), "mx"),
    ("ca", re.compile(r"\bvictoria\s+sponge\b", re.I), "gb"),
    ("au", re.compile(r"\bvictoria\s+sponge\b", re.I), "gb"),
    ("sc", re.compile(r"\bvictoria\s+sponge\b", re.I), "gb"),
    ("cn", re.compile(r"\b(sabzi|lubia|adas|zereshk|baghali|shirin|albaloo|estamboli)\s+polo\b", re.I), "ir"),
    ("my", re.compile(r"\bbaba\s+g+h?an+ou[sj]h?\b", re.I), "lb"),
    ("my", re.compile(r"\bbaba\s+au\s+rhum\b", re.I), "fr"),
    ("my", re.compile(r"\bsabah\s+kahvalt", re.I), "tr"),
    ("tt", re.compile(r"\broti\s+canai\b", re.I), "my"),
    ("gy", re.compile(r"\broti\s+canai\b", re.I), "my"),
    ("ar", re.compile(r"\bcheese\s+saltena\b|\bsaltenas?\s+bolivian", re.I), "bo"),
    ("eg", re.compile(r"\biraqi\s+basturma\b", re.I), "iq"),
    ("no", re.compile(r"\bbacalao\s+(?:al\s+pil|a\s+la\s+vizcaina)\b", re.I), "es"),
    ("ph", re.compile(r"\bmoro\s+de\s+g(?:u)?andules\b", re.I), "do"),
    ("ua", re.compile(r"\b(?:yaprak|zeytinyagli)\s+sarma\b", re.I), "tr"),
    ("tw", re.compile(r"\bdaifuku\s+mochi\b|\bichigo\s+daifuku\b", re.I), "jp"),
]

# Non-authentic homograph hijacks in specific countries -> drop (respecting safety floor)
GLOBAL_HOMOGRAPH_DROP: list[tuple[str, re.Pattern]] = [
    ("br", re.compile(r"\bbrazil\s+nuts?\b", re.I)),
    ("br", re.compile(r"\bpara\s+(?:ninos|adelgazar|el\s+desayuno|la\s+cena|diabeticos|bajar)\b", re.I)),
    ("eg", re.compile(r"\begypt\s+ridge\b|\b^cone$\b", re.I)),
    ("ca", re.compile(r"\byukon\s+gold\b", re.I)),
    ("re", re.compile(r"\bfamily\s+reunion\b", re.I)),
    ("gf", re.compile(r"\bcayenne\s+(?:pepper|spiced|roasted|chicken|wings|shrimp)\b", re.I)),
    ("au", re.compile(r"\boutback\s+(?:steakhouse|bloomin|alice|kooky|toowoomba)\b", re.I)),
    ("de", re.compile(r"\bhamburg\s+(?:macaroni|soup|casserole|pie|hotdish|stew|gravy|patties)\b", re.I)),
    ("ua", re.compile(r"\b(?:eggplant|peach|tomato|salmon|portobello|mushroom|french|berry|strawberry)\s+napoleons?\b", re.I)),
    ("ir", re.compile(r"\b(?:french|montelimar|peanut|chocolate|christmas|white)\s+nougat\b|\bnougat\s+(?:candy|bars?|fudge)\b", re.I)),
    ("gn", re.compile(r"\b(?:estofado\s+de|rabo\s+de|corno\s+di)\s+toro\b", re.I)),
    ("cm", re.compile(r"\bsoya\s+(?:chicken|wings|methi|chunks?|sauce|pulao|keema|curry|noodles?|tofu)\b", re.I)),
    ("gh", re.compile(r"\b(?:parmesan|lemon\s+garlic|baked|blackened|pan[- ]seared|crispy\s+garlic)\s+tilapia\b", re.I)),
    ("fr", re.compile(r"\bburgundy\s+burgers?\b", re.I)),
    ("my", re.compile(r"\beast\s+coast\s+grill\b", re.I)),
    ("fm", re.compile(r"\bbreadfruit\s+(?:palya|curry|podimas)\b", re.I)),
    ("lc", re.compile(r"\bno[- ]?bakes?\b|\begg\s+bakes?\b", re.I)),
]

# Global multilingual clickbait / diet / blog-junk / gimmick / non-dish filter
GLOBAL_JUNK_TITLE_RE = re.compile(
    r"\b("
    # English diet / appliance / blog gimmick / spam
    r"deconstructed|reduced\s*fat|low\s*fat|low\s*carb|fat[- ]?free|sugar[- ]?free|"
    r"gluten[- ]?free|dairy[- ]?free|keto|ketogenic|skinny|weight\s*watchers?|"
    r"guilt[- ]?free|healthy\s+makeover|slow\s*cooker|crock\s*pot|crockpot|instant\s*pot|"
    r"air\s*fryer|thermomix|microwave|dump\s+cake|dump[- ]and[- ]|copycat|fakeaway|"
    r"no[- ]?bake|naked\s+cake|teeny[- ]?weeny|emergency\s+|lumpy\s+|"
    r"marry\s+me|how\s+to\s+make|foods?\s+to\s+try|top\s+\d+|giveaway|cookoff\s+winner|#rsc|"
    r"ikea\s+swedish|outback\s+steakhouse|crispix|dr\s+pepper|minute\s+rice|chaffle|"
    r"burrito\s+muffin|bologna\s+burrito|tuna\s+poutine|mussel\s+baklava|"
    r"santa\s*fe\s+chicken\s+kiev|caviar\s+chicken\s+kiev|triple\s+cremes?\s+chicken\s+kiev|"
    r"chicken\s+kiev\s+roll[- ]?ups|moose\s+steak\s+sauerbraten|salisbury\s+sauerbraten|"
    r"sauerbraten\s+meat\s*loaf|fish\s+and\s+chips\s+shepherd|barbecue\s+shepherd|"
    r"old\s+amish\s+borscht|chilled\s+orange\s+borscht|borsh,\s*borsch,\s*or\s+borshch|"
    r"bavarian\s+style\s+cube\s+steak|bread\s+pudding\s+carbonara|"
    r"big\s+ole\s+tex[- ]?mex\s+burrito\s+omelet|rolled\s+omelet\s+burrito|"
    r"avocado[- ]suya\s+burger|fruit\s+salad\s+from\s+nigeria|nigerian\s+emergency|"
    r"milfoy\s+lahmacun|quiche\s+lorraine\s+(?:cups|muffins|appetizers|scones|squares|tartlets)|"
    r"crispy\s+bistro\s+fish\s+dinner|lasagna\s+carbonara|clams\s+casino\s+pizza|"
    r"cacio\s+e\s+pepe\s+pasta\s+pie|un[- ]?fried|crustless|chocolate\s+spa?etzle|"
    r"in\s+pudding\s+mold|made\s+with\s+joshinko|egyptian\s+pyramids|"
    # Spanish / Portuguese diet & clickbait
    r"saludables?|integrales?|para\s+adelgazar|sin\s+gluten|sin\s+azucar|vegan[ao]s?|"
    r"asado\s+vegano|paso\s+a\s+paso|excelente\s+receta|muy\s+facil|facil\s+y\s+rapido|"
    r"para\s+ninos|bajo\s+en\s+calorias|"
    # Italian / French diet & shortcut clickbait
    r"senza\s+lievitazione|senza\s+glutine|senza\s+uova|senza\s+burro|ricetta\s+facile|"
    r"facile\s+et\s+rapide|"
    # Turkish blog clickbait
    r"tam\s+olculu|lezzeti\s+olay|pratik\s+|kolay\s+|enfes\s+|nefis\s+|garantili\s+|"
    # Malay blog clickbait
    r"paling\s+sedap|anak[- ]anak\s+pasti\s+suka|kuah\s+pekat\s+berempah|resepi\s+mudah"
    r")\b"
    r"|^basic\s+"
    r"|\b(?:mean\s+chef'?s|mom'?s|grandma'?s|granny'?s|oma'?s|nonna'?s|paula\s+deen|emeril\s+lagasse|frank\s+s\s+redhot|luby\s+s\s+cafeteria|jamie\s+oliver|rachael\s+ray|martha\s+stewart|gordon\s+ramsay|ina\s+garten|bobby\s+flay)\b",
    re.I,
)

# Standalone drinks / pickles / condiments / 1-word non-dish junk
STANDALONE_NON_DISH_RE = re.compile(
    r"^(?:cone|base|sauce|salsa|dip|glaze|frosting|icing|batter|dough|crust|syrup|"
    r"broth|stock|rub|mix|blend|seasoning|marinade|dressing|pickle|pickles|drink|tea|"
    r"juice|smoothie|punch|fizz|frappe|glogg|gluhwein|hot\s+cocoa|chicha|lemonade|"
    r"cocktail|margarita|mojito|milkshake|simple\s+syrup)$"
    r"|\b(?:cucumber\s+pickles?|vegetable\s+pickles?|pickled\s+(?:cucumbers?|onions?|red\s+onions?|radish|jalapenos?|carrots?)|hot\s+cocoa|"
    r"glogg|gluhwein|agua\s+de\s+|te\s+de\s+|salsa\s+para\s+|masa\s+para\s+|base\s+para\s+)\b",
    re.I,
)

# Personal possessives (excluding legitimate culinary names)
CULINARY_POSSESSIVE_ALLOW_RE = re.compile(
    r"\b(shepherd|hunter|huntsman|fisherman|farmer|chef|general\s+tso|bey|sultan|"
    r"king|queen|prince|princess|tsar|czar|emperor|duke|monk|friar|baker|butcher|"
    r"ploughman|plowman|devil|angel|poor\s+man|beggar|cowboy|drover|captain|"
    r"bachelor|widow|bride|mother[- ]in[- ]law|lady|bird|lion|dragon|tiger|phoenix|"
    r"bear|bull|pig|lamb|calf|ox|st\.?\s*\w+|saint\s+\w+|all\s+saints|new\s+year|"
    r"valentine|valentine'?s|haggis|hoppin)\b",
    re.I,
)
POSSESSIVE_PERSONAL_RE = re.compile(r"\b([a-z]{2,18})['’]s\b|\b([a-z]{2,18})\s+s\b", re.I)

TRAILING_ROMAN_RE = re.compile(
    r"\s+(?:version\s+)?(?:I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII|Ii|Iii|Iv|Vi|Vii|Viii|Ix|Xi|Xii|#\d+)\s*$"
)
BROKEN_APOSTROPHE_S_RE = re.compile(r"([A-Za-z])['’]S\b")


def sanitize_title(title: str) -> str:
    t = str(title or "").strip()
    t = t.replace("—", "-").replace("–", "-")
    t = TRAILING_ROMAN_RE.sub("", t).strip()
    t = BROKEN_APOSTROPHE_S_RE.sub(r"\1's", t)
    t = re.sub(r"\s{2,}", " ", t).strip(" ,;:")
    return t


def sanitize_blurb(blurb: str) -> str:
    b = str(blurb or "").strip()
    b = b.replace("—", ", ").replace("–", "-")
    for w, rx in BANNED_BLURB_RES:
        if rx.search(b):
            b = rx.sub("flavor", b)
    # Fix rare dangling preposition endings (e.g. "...is famous for.")
    b = re.sub(r"\b(?:is|are)\s+(?:famous|known|loved|renowned)\s+for\.\s*$", "is celebrated worldwide.", b)
    b = re.sub(r"\s{2,}", " ", b).strip()
    return b


SWEET_SAVORY_BLURB_RE = re.compile(
    r"\b(spiced stew|braised plate|hearty stew|rich stew|savory stew|noodle soup|brothy soup)\b",
    re.I,
)


def fix_sweet_blurb(blurb: str) -> str:
    def _rep(m: re.Match) -> str:
        s = m.group(0)
        return "Traditional sweet" if s[0].isupper() else "traditional sweet"
    return SWEET_SAVORY_BLURB_RE.sub(_rep, blurb)


TRUE_SOUP_RE = re.compile(
    r"\b(soup|broth|chowder|bisque|borscht|borsch|gumbo|pozole|sancocho|sinigang|"
    r"tom\s+yum|tom\s+kha|caldo|sopa|zuppa|potage|bouillabaisse|avgolemono|miso|"
    r"jjigae|tang|shorba|corba|corbasi|harira|soto|bak\s+kut\s+teh|menudo|solyanka|"
    r"ukha|zurek|rasam|gazpacho|salmorejo|minestrone|cullen\s+skink|cacciucco|"
    r"brodetto|chupe|sup\b|tinola|canh|rawon|nabe|shabu|hot\s*pot|laksa|pho|ramen|"
    r"saar|tarator|kholodnik|okroshka|shchi|kapusniak|hernekeitto|lohikeitto|"
    r"waterzooi|congee|jook|asopao|aguadito|locro|aash|ash\s+reshteh|abgoosht|"
    r"dizi|fanesca|cazuela|ajiaco|mondongo|calulu|moqueca|tacaca|vatapa|"
    r"pepper\s*soup|egusi|ogbono|banga|okro|groundnut|light\s+soup|molokhia|"
    r"kharcho|chikhirtma|bozbash|piti|khash|lagman|shurpa|kesme|thukpa|mohinga|"
    r"batchoy|mami|bulalo|nilaga|suam|khao\s+soi|boat\s+noodle|mi\s+quang|hu\s+tieu|"
    r"bun\s+bo|bun\s+rieu|banh\s+canh|udon|soba|ozoni|suimono|tonjiru|kenchinjiru|"
    r"samgyetang|seolleongtang|galbitang|gamjatang|yukgaejang|doenjang|sundubu|"
    r"miyeokguk|tteokguk|gomtang|maeuntang|momguk|gulasz|goulash|halaszle|"
    r"ciorba|supa|borscs|barszcz|kapustnica|cesnecka|kulajda|bramboracka|"
    r"erwtensoep|snert|bouneschlupp|saltibarsciai|seljanka|kalakeitto|kesakeitto|"
    r"frikadeller|vongole|stew|pot[- ]au[- ]feu|garbure|pistou|soupe|consomme)\b",
    re.I,
)


# ===========================================================================
# 4. Canonical Transliteration & Within-Country Deduplication Keys
# ===========================================================================

# Phrase-level transliteration normalizations (applied to NFKD-folded lowercase string)
TRANSLIT_PHRASE_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bborsh(?:ch|t)?\b|\bborsch(?:t|ch)?\b"), "borscht"),
    (re.compile(r"\b(?:mulukhiy+ah?|molokhey+a|molokhiy+a|mloukhiy+e?h?|mloukhia|molokhia)\b"), "molokhia"),
    (re.compile(r"\b(?:ful|foul)\s+(?:medam+es|mudam+as|medam+as|mudam+es)\b"), "ful medames"),
    (re.compile(r"\b(?:moin|moi)[- ]?(?:moin|moi)\b"), "moin moin"),
    (re.compile(r"\b(?:biriyani|briyani|beriani|biryani)\b"), "biryani"),
    (re.compile(r"\b(?:ddukbokki|topokki|teokbokki|duk\s*bok\s*ki|tteokbokki|tteok\s*bokki)\b"), "tteokbokki"),
    (re.compile(r"\b(?:shakshouka|chakchouka|shakshooka|shakshuka)\b"), "shakshuka"),
    (re.compile(r"\btajines?\b|\btagines?\b"), "tagine"),
    (re.compile(r"\b(?:houmous|humus|hommos|hummous|hummus)\b"), "hummus"),
    (re.compile(r"\b(?:felafel|falafel)s?\b"), "falafel"),
    (re.compile(r"\b(?:kushari|koshary|kushary|kosheri|koshari)\b"), "koshari"),
    (re.compile(r"\b(?:paes|pao)\s+de\s+queijo\b"), "pao de queijo"),
    (re.compile(r"\b(?:burek|bourek|boregi|boerek|borek)s?\b"), "borek"),
    (re.compile(r"\b(?:kabab|kabob|kebap|kebob|kebab)s?\b"), "kebab"),
    (re.compile(r"\b(?:cebiche|seviche|ceviche)s?\b"), "ceviche"),
    (re.compile(r"\bphad\s+thai\b"), "pad thai"),
    (re.compile(r"\bsom\s+tam\b"), "som tum"),
    (re.compile(r"\btom\s+yam\b"), "tom yum"),
    (re.compile(r"\b(?:mi|mie)\s+goreng\b"), "mee goreng"),
    (re.compile(r"\b(?:daal|dahl|dal)\b"), "dal"),
    (re.compile(r"\b(?:pulao|pilau|pilav|pilavi|plov|pilaf)\b"), "pilaf"),
    (re.compile(r"\b(?:ghannouj|ghanoush|ghanouj|gannoujh|ganouj|ganoush)\b"), "ganoush"),
    (re.compile(r"\b(?:kunafa|kunafeh|kanafeh|knafe|knafeh)\b"), "knafeh"),
    (re.compile(r"\bbaklawa\b"), "baklava"),
    (re.compile(r"\b(?:shnitzel|snitzel|schnitzel)s?\b"), "schnitzel"),
    (re.compile(r"\b(?:tzaziki|tsatsiki|tzatziki)\b"), "tzatziki"),
    (re.compile(r"\bgulyas\b"), "goulash"),
    (re.compile(r"\bspaetzle\b"), "spatzle"),
    (re.compile(r"\bvareniki\b"), "varenyky"),
    (re.compile(r"\b(?:syrniki|sirniki|syrnyky)\b"), "syrnyky"),
    (re.compile(r"\bposole\b"), "pozole"),
    (re.compile(r"\blasagne\b"), "lasagna"),
    (re.compile(r"\b(?:cheese\s+steak|cheesesteak)s?\b"), "cheesesteak"),
    (re.compile(r"\bosso\s+buco\b"), "ossobuco"),
    (re.compile(r"\bred[- ]red\b"), "redred"),
    (re.compile(r"\b(?:pierogies|perogi|pirogi|pierogi)\b"), "pierogi"),
    (re.compile(r"\b(?:kofte|kefta|kufta|kofta)s?\b"), "kofta"),
    (re.compile(r"\b(?:dolmades|dolmas|dolma)\b"), "dolma"),
    (re.compile(r"\b(?:sarmale|sarmas|sarma)\b"), "sarma"),
    (re.compile(r"\bfesenjoon\b"), "fesenjan"),
    (re.compile(r"\btahdeeg\b"), "tahdig"),
    (re.compile(r"\bhalwa\b"), "halva"),
    (re.compile(r"\bladdu\b"), "ladoo"),
    (re.compile(r"\bburfi\b"), "barfi"),
    (re.compile(r"\bchanna\b"), "chana"),
    (re.compile(r"\b(?:chilli|chile|chili)\b"), "chili"),
    (re.compile(r"\bomelettes?\b|\bomelets?\b"), "omelet"),
    (re.compile(r"\byoghurt\b"), "yogurt"),
    (re.compile(r"\b(?:doughnuts?|donuts?)\b"), "donut"),
    (re.compile(r"\b(?:bbq|barbeque)\b"), "barbecue"),
    (re.compile(r"\b(?:rougaille|rougail)\b"), "rougail"),
    (re.compile(r"\b(?:saltenas?)\b"), "saltena"),
    (re.compile(r"\b(?:alfajores?)\b"), "alfajor"),
    (re.compile(r"\b(?:empanadas?)\b"), "empanada"),
    (re.compile(r"\b(?:coxinhas?)\b"), "coxinha"),
    (re.compile(r"\b(?:brigadeiros?)\b"), "brigadeiro"),
    (re.compile(r"\b(?:pasteis|pastel)\b"), "pastel"),
    (re.compile(r"\b(?:arancino|arancini)\b"), "arancini"),
    (re.compile(r"\b(?:cannolo|cannoli)\b"), "cannoli"),
    (re.compile(r"\b(?:croquetas?|croquettes?)\b"), "croquette"),
    (re.compile(r"\b(?:gyozas?)\b"), "gyoza"),
    (re.compile(r"\b(?:samosas?|sambusas?)\b"), "samosa"),
    (re.compile(r"\b(?:momos?)\b"), "momo"),
    (re.compile(r"\b(?:pupusas?)\b"), "pupusa"),
    (re.compile(r"\b(?:arepas?)\b"), "arepa"),
    (re.compile(r"\b(?:tamales?)\b"), "tamale"),
    (re.compile(r"\b(?:tacos?)\b"), "taco"),
    (re.compile(r"\b(?:burritos?)\b"), "burrito"),
    (re.compile(r"\b(?:enchiladas?)\b"), "enchilada"),
    (re.compile(r"\b(?:quesadillas?)\b"), "quesadilla"),
    (re.compile(r"\b(?:churros?)\b"), "churro"),
    (re.compile(r"\b(?:wot|wat)\b"), "wat"),
    (re.compile(r"\b(?:umm|om)\s+ali\b"), "om ali"),
]

# Demonym / filler stop words stripped ONLY for within-country near-duplicate matching
DEDUP_FILLER_WORDS = {
    "the", "a", "an", "of", "in", "on", "to", "for", "from", "by", "de", "la", "el",
    "las", "los", "le", "les", "du", "des", "di", "da", "do", "das", "dos", "al", "alla",
    "style", "recipe", "easy", "best", "classic", "traditional", "authentic", "homemade",
    "quick", "simple", "original", "real", "perfect", "ultimate", "super", "basic",
    "assorted", "summer", "winter", "spring", "autumn", "favorite", "sedap",
    "giant", "jumbo", "mini", "little", "big", "old", "fashioned",
    "brazilian", "brasileira", "brasileiro", "argentine", "argentinian", "argentino", "argentina",
    "mexican", "mexicano", "mexicana", "peruvian", "colombian", "cuban", "canadian", "american",
    "italian", "italiano", "italiana", "french", "francaise", "german", "spanish", "british",
    "ukrainian", "polish", "russian", "greek", "portuguese", "swedish", "finnish", "hungarian",
    "austrian", "dutch", "belgian", "irish", "czech", "romanian", "georgian", "serbian",
    "croatian", "norwegian", "danish", "swiss", "turkish", "egyptian", "lebanese", "moroccan",
    "persian", "iranian", "israeli", "syrian", "iraqi", "jordanian", "saudi", "yemeni",
    "tunisian", "algerian", "nigerian", "ethiopian", "south", "african", "ghanaian", "kenyan",
    "senegalese", "cameroonian", "tanzanian", "somali", "sudanese", "indian", "chinese",
    "japanese", "korean", "thai", "vietnamese", "indonesian", "malaysian", "malay", "filipino",
    "pakistani", "sri", "lankan", "bangladeshi", "nepali", "singaporean", "taiwanese",
    "australian", "aussie", "fijian", "reunionnais", "reunionese", "reunion",
    "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii",
}


def translit_norm(s: str) -> str:
    t = fold_ascii(s)
    # Remove parenthetical subtitles only for dedup comparison if main title is >= 2 words?
    # Keep full text for phrase matching first
    t = re.sub(r"['’`]", "", t)
    for rx, rep in TRANSLIT_PHRASE_RULES:
        t = rx.sub(rep, t)
    return t


def dedup_keys(name: str) -> tuple[str, str]:
    """Returns (exact_collapsed_key, demonym_stripped_sorted_key) for within-country dedup."""
    tn = translit_norm(name)
    # Strip parenthetical subtitle like "(Brazilian Saffron Chicken & Rice)" ONLY if prefix has >= 4 chars
    base_no_paren = re.sub(r"\s*\([^)]*\)", "", tn).strip()
    if len(re.findall(r"[a-z0-9]+", base_no_paren)) >= 1 and len(base_no_paren) >= 4:
        tn_core = base_no_paren
    else:
        tn_core = tn

    toks_all = re.findall(r"[a-z0-9]+", tn_core)
    exact_collapsed = "".join(toks_all)

    toks_filt = [w for w in toks_all if w not in DEDUP_FILLER_WORDS]
    if not toks_filt:
        toks_filt = toks_all
    # Light singularization on trailing 's' for words > 4 chars (not ending in ss/us/is)
    norm_toks = []
    for w in toks_filt:
        if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is", "as")):
            norm_toks.append(w[:-1])
        else:
            norm_toks.append(w)
    sorted_key = " ".join(sorted(set(norm_toks)))
    return exact_collapsed, sorted_key


# ===========================================================================
# 5. Taxonomy / Archetype / Veg / Base Hygiene Rules (V13 + V14)
# ===========================================================================

SAVORY_PIE_RE = re.compile(
    r"\b(piirakka|karelian\s*pie|karelian\s*past(?:y|ies)|kalakukko|lihapiirakka|pasteija|"
    r"onion\s*pie|spinach\s*pie|meat\s*pie|chicken\s*pie|beef\s*pie|pork\s*pie|fish\s*pie|"
    r"salmon\s*pie|cottage\s*pie|shepherd.?s?\s*pie|pot\s*pie|potpie|tourtiere|empanada|"
    r"borek|burek|khachapuri|pirozhki|pirog\b|knish|past(?:y|ies)|quiche|zwiebelkuchen|"
    r"spanakopita|tiropita|banitsa|gibanica|samosa|fatayer|sambusa|coulibiac|kulebyaka|"
    r"sausage\s*roll|cornish\s*pasty|beef\s*wellington|stromboli|calzone|bierock|runza|"
    r"hand\s*pie|pastel\s*de\s*(?:carne|pollo|choclo|papa|queijo|feira)|empadao|"
    r"cheese\s*pie|sauerkraut\s*pie|potato\s*pie|tomato\s*pie|mushroom\s*pie|leek\s*pie|"
    r"cabbage\s*pie|ossetian\s*cheese\s*pie|khuushuur|elesh\s*meat|"
    r"meat\s*and\s*potato\s*pies?|maultaschen|chebureki)\b",
    re.I,
)
SWEET_PIE_GUARD_RE = re.compile(
    r"\b(apple|cherry|berry|blueberry|strawberry|raspberry|blackberry|peach|pear|plum|"
    r"apricot|rhubarb|pumpkin|pecan|chocolate|lemon|lime|key\s*lime|coconut|banana|"
    r"custard|cream\s*pie|sugar\s*pie|sweet\s*potato\s*pie|mincemeat|caramel|butterscotch|"
    r"toffee|vanilla|meringue|egg\s*tart|cheesecake|ice\s*cream|dessert|salad|pasta|soup|"
    r"pastel\s*de\s*nata|pasteis\s*de\s*nata|pastel\s*de\s*belem)\b",
    re.I,
)
SEAFOOD_RE = re.compile(
    r"\b(fish|salmon|tuna|cod|halibut|trout|bass|snapper|mackerel|sardine|herring|anchov|"
    r"catfish|tilapia|haddock|swordfish|eel|unagi|shrimp|prawn|crab|lobster|clam|mussel|"
    r"oyster|scallop|squid|calamari|octopus|crawfish|crayfish|seafood|pescado|poisson|ikan|"
    r"peixe|camarao|bacalao|bacalhau|mariscos|dashi|bonito|kalakukko|lohi|silakka|muikku|"
    r"kaviar|caviar|roe|mahi|monkfish|bream|turbot|sole|flounder|carp|pike|perch|mullet|"
    r"pomfret|barramundi|skate|cuttlefish|cockle|whelk|abalone|conch|urchin|langoustine|"
    r"scampi|gambas|camaron|crevette|vongole|cozze|moules|pulpo|polpo|ika|ebi|tako|saba|"
    r"maguro|burbot|ceviche|paella|bouillabaisse|cioppino|gumbo|chowder|laksa|sushi|sashimi|"
    r"poke|kedgeree|brandade|taramasalata|takoyaki|okonomiyaki|gravlax|lox|kipper|pollock|"
    r"whiting|hake|smelt|sprat|gurnard|dorade|branzino|wahoo|grouper|walleye|kingfish|"
    r"milkfish|bangus|conger|loach|fish\s*sauce|shrimp\s*paste|belacan|oyster\s*sauce|"
    r"matjes|fisch|moqueca|vatapa|acaraje|bobo\s+de\s+camarao|tambaqui|pirarucu)\b",
    re.I,
)
LEGUME_RE = re.compile(
    r"\b(bean|lentil|chickpea|garbanzo|dal|daal|dhal|chana|rajma|moong|mung|urad|masoor|"
    r"toor|arhar|pea\b|peas|split\s*pea|black[- ]?eyed|fava|broad\s*bean|cannellini|"
    r"kidney\s*bean|pinto|navy\s*bean|black\s*bean|edamame|soybean|lupin|cowpea|feijoada|"
    r"feijao|baiao\s+de\s+dois|tutu\s+de\s+feijao|acaraje|cassoulet|frijol|habichuela|"
    r"alubia|lenteja|ful\s*medames|falafel|hummus|chole|sambar|rasam|lobio|fasol|tofu|"
    r"tempeh|miso|natto|peanut|groundnut|besan|gram\s*flour|hernekeitto|koshari|koshary|"
    r"harira|mercimek|moin\s+moin|akara|red[- ]?red)\b",
    re.I,
)
SWEET_DESSERT_MISLABEL_RE = re.compile(
    r"\b(pulla|korvapuusti|kek\s+pandan|puding\s+sagu|jackfruit\s+sago\s+dessert|"
    r"agar[- ]?agar\s+santan|bika\s+ambon|nyonya\s+pulut\s+inti|kuih\s+(?:lapis|seri|ketayap|ondeh|talam|koci)|"
    r"puff\s*puff|vispipuuro|rote\s+grutze|franzbrotchen|stollen|kyiv\s+cake|"
    r"pudim\s+de\s+leite|bolo\s+de\s+cenoura|quindim|brigadeiro|beijinho|cocada|pacoca|romeu\s+e\s+julieta)\b",
    re.I,
)
MEAT_POULTRY_RE = re.compile(r"\b(chicken|turkey|duck|goose|quail|pheasant|poulet|pollo|ayam|tori|murgh|pato|canard|ente|frango|galinha|wing|wings|drumstick|thigh)\b", re.I)
MEAT_PORK_RE = re.compile(r"\b(pork|bacon|ham|prosciutto|pancetta|guanciale|chorizo|salami|pepperoni|sausage|bratwurst|currywurst|weisswurst|knockwurst|bockwurst|mettwurst|blutwurst|leberwurst|wurst|frankfurter|wiener|hot\s*dog|kielbasa|andouille|carnitas|char\s*siu|tonkatsu|chashu|porchetta|lechon|al\s*pastor|schwein|eisbein|kassler|speck|jamon|lard|babi|baboy|spare\s*ribs|linguica|feijoada|torresmo|samgyeopsal)\b", re.I)
MEAT_RED_RE = re.compile(r"\b(beef|veal|lamb|mutton|goat(?!\s*cheese)|venison|reindeer|elk|boar|rabbit|brisket|oxtail|short\s*ribs?|ribs|steak|ribeye|sirloin|boeuf|manzo|rind|gyu|bulgogi|galbi|kalbi|stroganoff|strogonoff|rendang|sauerbraten|rouladen|cheesesteak|carne\s+asada|carne\s+seca|picanha|charque|gosht|kleftiko|moussaka|kibbeh|khuushuur|poronkaristys|meatball|meatloaf|meat\b|kebab|shawarma|gyros|doner|pastrami|corned\s*beef|schnitzel|klopse|labskaus|haggis|tripe|liver|tongue|shank|chops?)\b", re.I)
VEG_EXPLICIT_RE = re.compile(r"\b(vegan|vegetarian|meatless|plant[- ]based|veggie|tofu|tempeh|seitan|jackfruit|portobello|mushroom\s+schnitzel|mock\s+(?:chicken|duck|beef|pork|meat))\b", re.I)
ANY_MEAT_ING_RE = re.compile(
    r"\b(chicken|beef|pork|lamb|mutton|veal|duck|turkey|goose|quail|rabbit|venison|boar|reindeer|"
    r"goat(?!\s*cheese)|bacon|ham|prosciutto|pancetta|guanciale|chorizo|salami|pepperoni|mortadella|"
    r"sausage|andouille|kielbasa|bratwurst|pastrami|corned\s*beef|meat|brisket|steak|ribs|oxtail|"
    r"tripe|liver|kidney|tongue|lard|tallow|suet|schmaltz|bone\s*broth|chicken\s*stock|chicken\s*broth|"
    r"beef\s*stock|beef\s*broth|pork\s*stock|fish\s*stock|dashi|bonito|katsuobushi|fish\s*sauce|"
    r"oyster\s*sauce|shrimp\s*paste|belacan|terasi|anchov|worcestershire|gelatin|fish|salmon|tuna|"
    r"cod|halibut|trout|bass|snapper|mackerel|sardine|herring|catfish|tilapia|haddock|swordfish|"
    r"eel|unagi|shrimp|prawn|crab|lobster|clam|mussel|oyster|scallop|squid|calamari|octopus|"
    r"crawfish|crayfish|caviar|roe|bottarga|surimi|dried\s*shrimp)\b",
    re.I,
)
VEG_FALSE_POS_ING_RE = re.compile(r"\b(vegan|vegetarian|plant[- ]based|meatless|mock|imitation|mushroom|eggplant|coconut|peanut|almond|soy|tofu|jackfruit|agar)\b", re.I)


# ===========================================================================
# 6. Per-Country Dish-Family Caps & Page-1 Stem Uniqueness
# ===========================================================================

FAMILY_CAPS: list[tuple[str, re.Pattern, int]] = [
    # Iconic single-family tight caps (V14 expanded)
    ("chicken_kiev", re.compile(r"\bchicken\s+kiev\b", re.I), 1),
    ("feijoada", re.compile(r"\bfeijoada\b", re.I), 2),
    ("pao_de_queijo", re.compile(r"\bpao\s+de\s+queijo\b", re.I), 1),
    ("coxinha", re.compile(r"\bcoxinha\b", re.I), 1),
    ("brigadeiro", re.compile(r"\bbrigadeiro\b", re.I), 2),
    ("moqueca", re.compile(r"\bmoqueca\b", re.I), 2),
    ("choripan", re.compile(r"\bchoripan\b", re.I), 1),
    ("alfajor", re.compile(r"\balfajor\b", re.I), 2),
    ("matambre", re.compile(r"\bmatambre\b", re.I), 2),
    ("locro", re.compile(r"\blocro\b", re.I), 2),
    ("milanesa", re.compile(r"\bmilanesa\b", re.I), 2),
    ("molokhia", re.compile(r"\bmolokhia\b", re.I), 2),
    ("ful_medames", re.compile(r"\bful\s+medames\b", re.I), 1),
    ("koshari", re.compile(r"\bkoshari\b", re.I), 2),
    ("mahshi", re.compile(r"\bmahshi\b", re.I), 2),
    ("moin_moin", re.compile(r"\bmoin\s+moin\b", re.I), 1),
    ("egusi", re.compile(r"\begusi\b", re.I), 2),
    ("jollof", re.compile(r"\bjollof\b", re.I), 2),
    ("suya", re.compile(r"\bsuya\b", re.I), 2),
    ("akara", re.compile(r"\bakara\b", re.I), 1),
    ("puff_puff", re.compile(r"\bpuff\s*puff\b", re.I), 1),
    ("red_red", re.compile(r"\bredred\b", re.I), 1),
    ("groundnut_soup", re.compile(r"\bgroundnut\s+soup\b", re.I), 1),
    ("menemen", re.compile(r"\bmenemen\b", re.I), 1),
    ("lahmacun", re.compile(r"\blahmacun\b", re.I), 2),
    ("manti", re.compile(r"\bmanti\b", re.I), 2),
    ("borek", re.compile(r"\bborek\b", re.I), 3),
    ("arancini", re.compile(r"\barancini\b", re.I), 2),
    ("cannoli", re.compile(r"\bcannoli\b", re.I), 2),
    ("panettone", re.compile(r"\bpanettone\b", re.I), 2),
    ("cacio_e_pepe", re.compile(r"\bcacio\s+e\s+pepe\b", re.I), 1),
    ("margherita", re.compile(r"\bmargherita\b", re.I), 1),
    ("carbonara", re.compile(r"\bcarbonara\b", re.I), 2),
    ("tiramisu", re.compile(r"\btiramisu\b", re.I), 2),
    ("tteokbokki", re.compile(r"\btteokbokki\b", re.I), 2),
    ("kimchi_jjigae", re.compile(r"\bkimchi\s+jjigae\b", re.I), 2),
    ("banh_xeo", re.compile(r"\bbanh\s+xeo\b", re.I), 2),
    ("bun_bo_hue", re.compile(r"\bbun\s+bo\s+hue\b", re.I), 2),
    ("mee_goreng", re.compile(r"\bmee\s+goreng\b", re.I), 2),
    ("rougail", re.compile(r"\brougail\b", re.I), 1),
    ("quiche_lorraine", re.compile(r"\bquiche\s+lorraine\b", re.I), 2),
    ("rendang", re.compile(r"\brendang\b", re.I), 3),
    ("laksa", re.compile(r"\blaksa\b", re.I), 3),
    ("nasi_goreng", re.compile(r"\bnasi\s+goreng\b", re.I), 3),
    ("borscht", re.compile(r"\bborscht\b", re.I), 3),
    ("fish_taco", re.compile(r"\bfish\s+taco\b", re.I), 2),
    ("sauerbraten", re.compile(r"\bsauerbraten\b", re.I), 2),
    ("stroganoff", re.compile(r"\bstroganoff\b|\bstrogonoff\b", re.I), 2),
    ("ratatouille", re.compile(r"\bratatouille\b", re.I), 2),
    ("cassoulet", re.compile(r"\bcassoulet\b", re.I), 2),
    ("tarte_tatin", re.compile(r"\btarte\s+tatin\b", re.I), 2),
    ("cheesesteak", re.compile(r"\bcheesesteak\b", re.I), 2),
    ("waldorf_salad", re.compile(r"\bwaldorf\s+salad\b", re.I), 2),
    ("chopped_salad", re.compile(r"\bchopped\s+salad\b", re.I), 2),
    ("key_lime_pie", re.compile(r"\bkey\s+lime\s+pie\b", re.I), 2),
    ("buffalo_wings", re.compile(r"\bbuffalo\s+(?:chicken\s+)?wings\b", re.I), 2),
    ("poutine", re.compile(r"\bpoutine\b", re.I), 2),
    ("baklava", re.compile(r"\bbaklava\b", re.I), 2),
    ("spanakopita", re.compile(r"\bspanakopita\b", re.I), 2),
    ("shepherds_pie", re.compile(r"\bshepherd.?s?\s+pie\b", re.I), 2),
    ("shrimp_grits", re.compile(r"\bshrimp\s+(?:and|&)\s+grits\b", re.I), 2),
    ("clam_chowder", re.compile(r"\bclam\s+chowder\b", re.I), 2),
    ("papaya_salad", re.compile(r"\bpapaya\s+salad\b|\bsom\s+tum\b", re.I), 2),
    ("collard_greens", re.compile(r"\bcollard\s+greens\b", re.I), 2),
    ("swedish_meatballs", re.compile(r"\bswedish\s+meatballs?\b", re.I), 2),
    ("coq_au_vin", re.compile(r"\bcoq\s+au\s+vin\b", re.I), 2),
    ("wild_rice_soup", re.compile(r"\bwild\s+rice\s+soup\b", re.I), 2),
    ("cioppino", re.compile(r"\bcioppino\b", re.I), 2),
    ("french_onion_soup", re.compile(r"\bfrench\s+onion\s+soup\b", re.I), 2),
    ("boeuf_bourguignon", re.compile(r"\b(?:beef|boeuf)\s+bourguignon\b", re.I), 2),
    ("bavarian_cream", re.compile(r"\bbavarian\s+cream\b", re.I), 2),
    ("bavarian_pretzel", re.compile(r"\b(?:bavarian\s+)?pretzels?(?:\s+rolls?)?\b", re.I), 2),
    ("rouladen", re.compile(r"\brouladen\b", re.I), 2),
    ("spatzle", re.compile(r"spatzle|spaetzle", re.I), 2),
    ("schnitzel", re.compile(r"\bschnitzel\b", re.I), 3),
    ("pork_roast_bav", re.compile(r"\b(?:bavarian\s+pork|schweinebraten)\b", re.I), 2),
    ("biryani", re.compile(r"\bbiryani\b", re.I), 5),
    ("paella", re.compile(r"\bpaella\b", re.I), 3),
    ("pierogi", re.compile(r"\bpierogi\b", re.I), 3),
    ("vindaloo", re.compile(r"\bvindaloo\b", re.I), 3),
    ("gumbo", re.compile(r"\bgumbo\b", re.I), 3),
    ("risotto", re.compile(r"\brisotto\b", re.I), 4),
    ("ramen", re.compile(r"\bramen\b", re.I), 4),
    ("bulgogi", re.compile(r"\bbulgogi\b", re.I), 3),
    ("tandoori_chicken", re.compile(r"\btandoori\s+chicken\b", re.I), 2),
    ("pozole", re.compile(r"\bpozole\b", re.I), 3),
    ("chilaquiles", re.compile(r"\bchilaquiles\b", re.I), 3),
    ("birria", re.compile(r"\bbirria\b", re.I), 3),
    ("carnitas", re.compile(r"\bcarnitas\b", re.I), 3),
    ("tacos_al_pastor", re.compile(r"\btaco\s+al\s+pastor\b", re.I), 2),
    ("aguachile", re.compile(r"\baguachile\b", re.I), 3),
    ("yakitori", re.compile(r"\byakitori\b", re.I), 3),
    ("okonomiyaki", re.compile(r"\bokonomiyaki\b", re.I), 2),
    ("tonkatsu", re.compile(r"\btonkatsu\b", re.I), 2),
    ("jambalaya", re.compile(r"\bjambalaya\b", re.I), 2),
    ("cedar_plank_salmon", re.compile(r"\bcedar\s+plank\b", re.I), 2),
    ("texas_brisket", re.compile(r"\bbrisket\b", re.I), 3),
    ("butter_chicken", re.compile(r"\bbutter\s+chicken\b", re.I), 2),
    ("tikka_masala", re.compile(r"\btikka\s+masala\b", re.I), 3),
    ("goulash", re.compile(r"\bgoulash\b", re.I), 3),
    ("shakshuka", re.compile(r"\bshakshuka\b", re.I), 2),
    ("moussaka", re.compile(r"\bmoussaka\b", re.I), 2),
    ("lasagna", re.compile(r"\blasagna\b", re.I), 3),
    ("bibimbap", re.compile(r"\bbibimbap\b", re.I), 3),
    ("pad_thai", re.compile(r"\bpad\s+thai\b", re.I), 2),
    ("pho_bo", re.compile(r"\bpho\b", re.I), 4),
    ("empanada", re.compile(r"\bempanada\b", re.I), 4),
    ("samosa", re.compile(r"\bsamosa\b", re.I), 3),
    ("ceviche", re.compile(r"\bceviche\b", re.I), 4),
    ("wet_burrito", re.compile(r"\bwet\s+burrito\b", re.I), 1),
    ("green_chile_stew", re.compile(r"\bgreen\s+chili\b", re.I), 4),
    ("hummus", re.compile(r"\bhummus\b", re.I), 2),
    ("falafel", re.compile(r"\bfalafel\b", re.I), 2),
    ("tagine", re.compile(r"\btagine\b", re.I), 4),
    ("couscous", re.compile(r"\bcouscous\b", re.I), 3),
    ("baba_ganoush", re.compile(r"\bbaba\s+ganoush\b", re.I), 1),
]

MASHUP_MODIFIER_RE = re.compile(
    r"\b(soup|salad|sandwich|burger|pizza|dip|bites|roll[- ]?ups|muffin|cupcakes?|"
    r"omelet|bake|casserole|skillet|bowl|stromboli|nachos|fries|sliders|waffles?|"
    r"mini|deconstructed|inspired|style|reduced\s*fat|vegetarian\s+wet|with\s+fries|"
    r"cups|dinner|chowder|assorted|teeny)\b",
    re.I,
)
STOP_HEAD_WORDS = DEDUP_FILLER_WORDS | {
    "with", "and", "spicy", "sweet", "creamy", "crispy", "baked", "fried",
    "grilled", "roasted", "fresh", "hot", "cold", "warm", "mini", "old", "new",
    "bavarian", "southern", "northern", "eastern", "western", "central", "coastal",
    "meat", "beef", "pork", "chicken", "lamb", "fish", "shrimp", "vegetable",
    "cheese", "rice", "soup", "stew", "curry", "salad", "cake", "pie", "bread",
    "noodles", "pasta", "sauce", "dish", "plate", "bowl", "pot", "pan",
}

GENERIC_BIGRAM_EXEMPT = {
    "chicken curry", "beef curry", "lamb curry", "fish curry", "pork curry",
    "vegetable curry", "chicken soup", "beef soup", "noodle soup", "fried rice",
    "rice pudding", "apple cake", "chocolate cake", "cheese cake", "potato salad",
    "fruit salad", "green salad", "pork chops", "roast chicken", "grilled chicken",
    "fried chicken", "beef stew", "lamb stew", "pork stew", "fish stew",
    "chicken wings", "spring rolls", "egg rolls", "meat balls", "beef pie",
    "meat pie", "fish stew", "bean stew", "lentil soup", "chicken rice",
}


def get_family_key(cid: str, name_translit: str) -> tuple[str | None, int]:
    for stem, rx, cap in FAMILY_CAPS:
        if rx.search(name_translit):
            return (f"{cid}::{stem}", cap)
    words = [w for w in re.findall(r"[a-z]+", name_translit) if w not in DEDUP_FILLER_WORDS and len(w) > 2]
    if len(words) >= 2:
        bg = " ".join(words[-2:])
        if bg not in GENERIC_BIGRAM_EXEMPT:
            return (f"{cid}::BG:{bg}", 3)
    return (None, 999)


def get_page1_stem(name_translit: str) -> str | None:
    """Returns a distinctive family stem for strict Page-1 duplicate prevention."""
    for stem, rx, _ in FAMILY_CAPS:
        if rx.search(name_translit):
            return stem
    return None


def canonical_dish_score(
    name: str,
    name_fold: str,
    is_featured: bool,
    is_protected: bool,
    quality: int,
    reg_spec: int,
    ctx0: int,
    n_ings: int,
) -> float:
    sc = 0.0
    if is_protected:
        sc += 350.0
    if is_featured:
        sc += 95.0
    sc += quality * 1.0
    sc += (reg_spec / 255.0) * 28.0
    sc += (ctx0 / 255.0) * 32.0
    wc = len(re.findall(r"[a-z0-9]+", name_fold))
    if wc <= 2:
        sc += 24.0
    elif wc == 3:
        sc += 14.0
    elif wc == 4:
        sc += 5.0
    else:
        sc -= min(30.0, (wc - 4) * 5.5)
    if "(" in name:
        sc -= 3.0
    if MASHUP_MODIFIER_RE.search(name_fold) and not is_protected:
        sc -= 14.0
    if re.search(r"['’]s\b|\bstyle\b|\bwith\b|\band\b|\bfrom\b", name_fold):
        sc -= 4.5
    if re.search(r"\b(bavarian|oktoberfest|octoberfest)\b", name_fold):
        sc -= 6.0
    if n_ings >= 5:
        sc += 3.0
    return sc


# ===========================================================================
# 7. Staple Synthesizer (Manifest missing_staples -> atlas rec + DSH9 row)
# ===========================================================================

def synthesize_staple_row(
    spec: dict,
    cidx: int,
    country_climate: str,
    dishes: list,
    dbin: DishesBin,
    ing_to_id: dict[str, int],
    arch_to_idx: dict[str, int],
) -> tuple[list, dict]:
    name = sanitize_title(spec["name"])
    blurb = sanitize_blurb(spec.get("blurb", f"Traditional regional dish of {name}."))
    nf = fold_ascii(name)

    # Resolve ingredients (>= 3 guaranteed)
    raw_ings = spec.get("ings") or []
    ing_ids = []
    for raw_ing in raw_ings:
        k = fold_ascii(raw_ing)
        if k in ing_to_id:
            ing_ids.append(ing_to_id[k])
        else:
            for nm, iid in ing_to_id.items():
                if k == nm or (len(k) >= 4 and (k in nm or nm in k)):
                    ing_ids.append(iid)
                    break
    ing_ids = list(dict.fromkeys(ing_ids))
    ing_set = set(ing_ids)

    # Normalize cat / arch (accept int or string id)
    target_arch = spec["arch"]
    if isinstance(target_arch, str):
        target_arch = arch_to_idx.get(target_arch, 4)
    target_cat = spec["cat"]
    if isinstance(target_cat, str):
        target_cat = CAT_IDX.get(target_cat, 5)
    target_fmt = int(spec.get("fmt", 10))
    target_base = int(spec.get("base", 5))
    target_mins = max(5, min(360, int(spec.get("mins", 35))))
    target_veg = int(spec.get("veg", 0))
    target_course = int(spec.get("course", 0))
    target_lane = int(spec.get("lane", 6))
    target_sweet = 1 if (target_course == 3 or target_cat == 14) else 0
    if target_sweet:
        target_course = 3
        target_cat = 14
    techs = [int(t) for t in (spec.get("techs") or [0])][:4]
    if not techs:
        techs = [0]

    # Find top-8 structural donors
    scored_donors = []
    for i, d in enumerate(dishes):
        d_sweet = dbin.dish_flags[i] & 1
        if d_sweet != target_sweet:
            continue
        sc = 0.0
        if dbin.arch[i] == target_arch:
            sc += 4.2
        if dbin.cat[i] == target_cat:
            sc += 3.6
        if d[1] == cidx:
            sc += 1.6
        if d[5] == target_veg:
            sc += 1.0
        if d[10] == target_lane:
            sc += 1.0
        sh = len(ing_set.intersection(d[7]))
        sc += sh * 1.15
        if sc >= 4.5:
            scored_donors.append((sc, i))

    scored_donors.sort(reverse=True)
    donors = scored_donors[:8] if scored_donors else [(1.0, 0)]

    # Pad ingredients to >= 3 from best donor if needed
    if len(ing_ids) < 3:
        for _, di in donors:
            for iid in dishes[di][7]:
                if iid not in ing_set:
                    ing_ids.append(iid)
                    ing_set.add(iid)
                    if len(ing_ids) >= 4:
                        break
            if len(ing_ids) >= 3:
                break

    # Weighted average z_soul and z_core
    zs_avg = [0.0] * dbin.d_soul
    zc_avg = [0.0] * dbin.d_core
    w_tot = 0.0
    for sc, di in donors:
        w = max(0.5, sc)
        w_tot += w
        zsv = dbin.unpack_zs(di)
        zcv = dbin.unpack_zc(di)
        for j in range(dbin.d_soul):
            zs_avg[j] += w * zsv[j]
        for j in range(dbin.d_core):
            zc_avg[j] += w * zcv[j]
    zs_row, zs_scale = DishesBin.pack_vec_int8([x / w_tot for x in zs_avg])
    zc_row, zc_scale = DishesBin.pack_vec_int8([x / w_tot for x in zc_avg])

    flav_raw = spec.get("flav") or [0.55, 0.25, 0.30, 0.75, 0.45, 0.18]
    flav_q = [max(0, min(255, int(round(float(x) * 255.0)))) for x in flav_raw[:6]]
    cp = rebuild_craft_probs([10] * 7, target_lane)

    # Context vector
    ctx_vec = [0.0] * 20
    for sc, di in donors:
        for j in range(20):
            ctx_vec[j] += sc * (dbin.ctx[di][j] / 255.0)
    ctx_q = [max(0, min(255, int(round((ctx_vec[j] / w_tot) * 255.0)))) for j in range(20)]
    ctx_q[0] = max(ctx_q[0], 225)  # iconic staple boost
    for dim_i, val in spec.get("ctx_boost", {}).items():
        ctx_q[int(dim_i)] = max(ctx_q[int(dim_i)], int(round(float(val) * 255.0)))
    if country_climate == "tropical":
        ctx_q[8] = 0

    # Infer culinary bitmasks accurately from title + ingredients if not explicitly given
    ing_text = " ".join(fold_ascii(x) for x in raw_ings)
    full_text = f"{nf} {ing_text}"

    meat_t = int(spec["meat"]) if "meat" in spec else compute_mask(nf, MEAT_HERO_PATTERNS)
    meat_a = int(spec["meat"]) if "meat" in spec else compute_mask(full_text, MEAT_HERO_PATTERNS)
    prot_t = int(spec["prot"]) if "prot" in spec else compute_mask(nf, PROTEIN_PATTERNS)
    prot_a = int(spec["prot"]) if "prot" in spec else compute_mask(full_text, PROTEIN_PATTERNS)
    if target_veg == 1:
        meat_t = 0
        meat_a = 0
        prot_t &= ~0x087F
        prot_a &= ~0x087F

    if "carrier" in spec:
        carrier = int(spec["carrier"])
    else:
        carrier = compute_mask(full_text, CARRIER_PATTERNS)
        if carrier == 0 and 0 <= target_fmt < len(FMT_DEFAULT_CARRIER):
            carrier = FMT_DEFAULT_CARRIER[target_fmt]

    if "dessert" in spec:
        dessert = int(spec["dessert"])
    elif target_sweet:
        dessert = compute_mask(full_text, DESSERT_FORM_PATTERNS) | compute_mask(full_text, DESSERT_FLAV_PATTERNS)
    else:
        dessert = 0

    spice = int(spec["spice"]) if "spice" in spec else compute_mask(full_text, SPICE_COMBO_PATTERNS)
    veg_t = int(spec["veg_m"]) if "veg_m" in spec else compute_mask(nf, VEG_PRODUCE_PATTERNS)
    veg_a = int(spec["veg_m"]) if "veg_m" in spec else compute_mask(full_text, VEG_PRODUCE_PATTERNS)

    fiery = float(flav_raw[1])
    spice_lvl = 3 if fiery >= 0.55 else (2 if fiery >= 0.35 else (1 if fiery >= 0.16 else 0))
    prep = int(spec.get("prep", 1 if target_lane == 0 else 0))
    d_flags = (target_sweet & 1) | ((0 & 1) << 1) | ((spice_lvl & 3) << 2) | ((prep & 7) << 4) | (1 << 7)

    rec = [
        name,
        cidx,
        target_fmt,
        target_base,
        target_mins,
        target_veg,
        blurb,
        ing_ids,
        techs,
        target_course,
        target_lane,
    ]
    row = {
        "zs_row": zs_row,
        "zs_scale": zs_scale,
        "flav": flav_q,
        "arch": target_arch,
        "reg_spec": 225,
        "ctx": ctx_q,
        "lineage": int(spec.get("lineage", dbin.lineage[donors[0][1]])),
        "zc_row": zc_row,
        "zc_scale": zc_scale,
        "craft_probs": cp,
        "cook_cal": target_mins,
        "cat": target_cat,
        "subfmt": 0,
        "dish_flags": d_flags,
        "quality": 22,
        "meat_title": meat_t & 0xFFFFFFFF,
        "meat_all": meat_a & 0xFFFFFFFF,
        "hero_t_lo": 0,
        "hero_t_hi": 0,
        "hero_a_lo": 0,
        "hero_a_hi": 0,
        "prot_title": prot_t & 0xFFFF,
        "prot_all": prot_a & 0xFFFF,
        "carrier": carrier & 0xFFFF,
        "dessert": dessert & 0xFFFF,
        "spice_mask": spice & 0xFFFF,
        "veg_title": veg_t & 0xFFFF,
        "veg_all": veg_a & 0xFFFF,
    }
    return rec, row


# ===========================================================================
# 8. Diverse Country Ordering (top_canonical + Hard Page-1 Stem Uniqueness MMR)
# ===========================================================================

REGIONAL_TAG_RES: dict[str, list[tuple[str, re.Pattern]]] = {
    "de": [
        ("bavaria", re.compile(r"\b(bavarian|bayrisch|munich|munchen|schweinshaxe|obatzda|oktoberfest|weisswurst|dampfnudel|brezel|pretzel)\b", re.I)),
        ("north", re.compile(r"\b(hamburg|labskaus|fischbrotchen|grunkohl|matjes|franzbrotchen|rote\s+grutze|bremen|kiel|lubeck)\b", re.I)),
        ("berlin_east", re.compile(r"\b(berlin|currywurst|konigsberger|eisbein|senfeier|dresden|stollen|doner|kassler|thuring)\b", re.I)),
        ("swabia_bw", re.compile(r"\b(swabian|maultaschen|spatzle|black\s+forest|schwarzwald|flammkuchen|baden|zwiebelkuchen)\b", re.I)),
        ("rhineland", re.compile(r"\b(rhineland|rhein|cologne|koln|frankfurt|himmel\s+un|sauerbraten|westphal)\b", re.I)),
    ],
    "us": [
        ("south", re.compile(r"\b(southern|gumbo|jambalaya|creole|cajun|grits|biscuits|collard|po\s*boy|lowcountry|nashville|kentucky|georgia|carolina|louisiana)\b", re.I)),
        ("texas_sw", re.compile(r"\b(texas|tex[- ]?mex|brisket|hatch|new\s+mexico|santa\s+fe|chili\s+con\s+carne|fajita|frito\s+pie)\b", re.I)),
        ("pnw_west", re.compile(r"\b(pacific\s+northwest|seattle|oregon|washington|cedar\s+plank|alaska|san\s+francisco|california|cioppino|mission\s+burrito)\b", re.I)),
        ("northeast", re.compile(r"\b(new\s+england|maine|boston|clam\s+chowder|lobster\s+roll|philly|philadelphia|new\s+york|buffalo|maryland|crab\s+cake)\b", re.I)),
        ("midwest", re.compile(r"\b(chicago|detroit|minnesota|wisconsin|michigan|cincinnati|kansas\s+city|st\.?\s+louis|midwest|pasties|hotdish|wild\s+rice)\b", re.I)),
    ],
    "in": [
        ("north", re.compile(r"\b(punjabi|butter\s+chicken|dal\s+makhani|tandoori|naan|rogan\s+josh|kashmiri|lucknowi|awadhi|chole|rajma|palak|paneer|samosa|aloo\s+gobi)\b", re.I)),
        ("south", re.compile(r"\b(dosa|idli|sambar|rasam|chettinad|kerala|malabar|hyderabadi|andhra|tamil|karnataka|uttapam|vada|appam|avial|pongal)\b", re.I)),
        ("west", re.compile(r"\b(goan|vindaloo|xacuti|gujarati|dhokla|thepla|maharashtrian|vada\s+pav|pav\s+bhaji|misal|rajasthani|dal\s+baati|parsi|dhansak)\b", re.I)),
        ("east", re.compile(r"\b(bengali|kolkata|machher|kosha|luchi|rasgulla|sandesh|assam|odia|bihari|litti|momo|shukto|chingri)\b", re.I)),
    ],
    "mx": [
        ("oaxaca", re.compile(r"\b(oaxac|mole\s+negro|tlayuda|tasajo|tetela)\b", re.I)),
        ("yucatan", re.compile(r"\b(yucatan|cochinita\s+pibil|papadzules|sopa\s+de\s+lima|panucho|salbute|poc\s+chuc)\b", re.I)),
        ("baja_north", re.compile(r"\b(baja|ensenada|sonora|sinaloa|aguachile|carne\s+asada|machaca|burrito|cabrito|chihuahua)\b", re.I)),
        ("central_west", re.compile(r"\b(jalisco|birria|pozole|torta\s+ahogada|puebla|chiles\s+en\s+nogada|cdmx|al\s+pastor|chilaquiles|michoacan|carnitas|veracruz|tamal)\b", re.I)),
    ],
    "br": [
        ("bahia_ne", re.compile(r"\b(bahian?|moqueca|acaraje|vatapa|bobo|xinxim|baiao|carne\s+de\s+sol|tapioca|escondidinho|cuscuz)\b", re.I)),
        ("minas_se", re.compile(r"\b(mineir|pao\s+de\s+queijo|feijao\s+tropeiro|tutu|frango\s+com\s+quiabo|feijoada|coxinha|pastel|virado|brigadeiro|pudim)\b", re.I)),
        ("south", re.compile(r"\b(gaucho|picanha|churrasco|arroz\s+carreteiro|barreado|cuca)\b", re.I)),
        ("north_amz", re.compile(r"\b(amazon|paraense|tucupi|tacaca|tambaqui|pirarucu|manicoba)\b", re.I)),
    ],
    "it": [
        ("north", re.compile(r"\b(milanese|risotto|ossobuco|polenta|pesto|ligurian|bolognese|ragu|lasagna|tortellini|tiramisu|vitello|bigoli|panettone)\b", re.I)),
        ("central", re.compile(r"\b(cacio|carbonara|amatriciana|roman|tuscan|ribollita|bistecca|pappa|porchetta|saltimbocca|suppli)\b", re.I)),
        ("south", re.compile(r"\b(neapolitan|napoli|margherita|pizza|sicilian|arancini|cannoli|caponata|parmigiana|sfogliatella|orecchiette|calzone)\b", re.I)),
    ],
}


def detect_subregion_tag(cid: str, name_fold: str) -> str:
    for tag, rx in REGIONAL_TAG_RES.get(cid, ()):
        if rx.search(name_fold):
            return tag
    return "general"


def match_canonical_query(query: str | int, candidates: list[int], dishes: list) -> int | None:
    """Resolve a top_canonical item (title or int ID) to a single dish index in candidates."""
    if isinstance(query, int):
        return query if query in candidates else None
    qf = fold_ascii(query)
    q_exact, q_sorted = dedup_keys(query)

    # 1. Exact folded title match
    for idx in candidates:
        if fold_ascii(dishes[idx][0]) == qf:
            return idx
    # 2. Exact translit collapsed match
    for idx in candidates:
        ex, _ = dedup_keys(dishes[idx][0])
        if ex == q_exact:
            return idx
    # 3. Demonym-stripped sorted key match (prefer shortest title)
    sorted_hits = []
    for idx in candidates:
        _, sk = dedup_keys(dishes[idx][0])
        if sk == q_sorted and q_sorted:
            sorted_hits.append((len(dishes[idx][0]), idx))
    if sorted_hits:
        sorted_hits.sort()
        return sorted_hits[0][1]
    # 4. Word-boundary substring match (only if query is >= 5 chars and unambiguous)
    if len(qf) >= 5:
        q_rx = re.compile(rf"\b{re.escape(qf)}\b")
        sub_hits = []
        for idx in candidates:
            nf = fold_ascii(dishes[idx][0])
            if q_rx.search(nf):
                sub_hits.append((len(nf), idx))
        if sub_hits:
            sub_hits.sort()
            return sub_hits[0][1]
    return None


# Iconic single-dish signature stems & generic head words for strict Page-1 dedup
P1_ICONIC_SIGNATURES = [
    "feijoada", "pao de queijo", "coxinha", "brigadeiro", "moqueca", "acaraje", "vatapa", "farofa", "bobo de camarao", "picanha", "pudim",
    "borscht", "varenyky", "holubtsi", "deruny", "syrnyky", "banosh", "pampushky", "okroshka", "solyanka", "holodets", "kholodets", "kotleta",
    "schnitzel", "sauerbraten", "currywurst", "bratwurst", "spatzle", "kartoffelsalat", "rouladen", "schweinshaxe", "kasespatzle", "stollen", "apfelstrudel", "flammkuchen", "labskaus", "maultaschen",
    "molokhia", "ful medames", "koshari", "taameya", "hawawshi", "mahshi", "fattah", "feteer", "basbousa", "konafa", "kunafa", "om ali",
    "moin moin", "jollof", "egusi", "suya", "akara", "puff puff", "efo riro", "ogbono", "pepper soup", "edikang ikong", "afang", "amala", "ewedu", "kilishi", "ofada",
    "taco al pastor", "chilaquiles", "pozole", "mole poblano", "cochinita pibil", "chile relleno", "chiles en nogada", "tamale", "elote", "esquites", "birria", "carnitas", "barbacoa", "sopes", "huaraches", "tlayuda", "aguachile",
    "choripan", "matambre", "alfajor", "milanesa", "locro", "provoleta", "humita", "carbonada", "asado", "chimichurri", "dulce de leche", "medialunas", "fugazzeta",
    "carbonara", "cacio e pepe", "amatriciana", "lasagna", "tiramisu", "arancini", "cannoli", "panettone", "ossobuco", "saltimbocca", "ribollita", "pappa al pomodoro", "vitello tonnato", "bolognese", "parmigiana", "focaccia", "panna cotta",
    "bouillabaisse", "cassoulet", "ratatouille", "boeuf bourguignon", "coq au vin", "quiche lorraine", "tartiflette", "blanquette", "choucroute", "creme brulee", "tarte tatin", "croque monsieur", "pot au feu", "gratin dauphinois", "galette",
    "paella", "gazpacho", "salmorejo", "fabada", "pulpo a la gallega", "patatas bravas", "tortilla espanola", "pisto", "fideua", "callos", "cochinillo", "migas", "churro", "crema catalana",
    "pierogi", "bigos", "zurek", "barszcz", "golabki", "kotlet schabowy", "placki ziemniaczane", "sernik", "paczki", "makowiec", "zapiekanka", "kopytka",
    "pelmeni", "blini", "stroganoff", "shchi", "ukha", "rassolnik", "coulibiac", "pirozhki", "medovik", "olivier", "shashlik",
    "karjalanpiirakka", "lohikeitto", "kalakukko", "hernekeitto", "korvapuusti", "poronkaristys", "mustikkapiirakka", "vispipuuro", "silakkalaatikko", "kaalikaaryleet",
    "lahmacun", "menemen", "iskender", "manti", "imam bayildi", "hunkar begendi", "karniyarik", "cig kofte", "mercimek", "baklava", "kunefe", "lokma", "gozleme", "pide", "simit", "ali nazik",
    "kibbeh", "tabbouleh", "fattoush", "hummus", "falafel", "shawarma", "manakish", "mujaddara", "shish taouk", "kofta", "baba ganoush", "labneh", "knafeh", "sfiha", "warak enab",
    "tagine", "couscous", "harira", "pastilla", "bastilla", "rfissa", "tanjia", "zaalouk", "msemen", "baghrir", "chebakia", "briouat", "mechoui", "maakouda",
    "doro wat", "kitfo", "shiro", "tibs", "misir wat", "gomen", "injera", "beyaynetu", "dulet", "fitfit", "chechebsa", "kolo",
    "biryani", "butter chicken", "palak paneer", "chana masala", "dal makhani", "rogan josh", "vindaloo", "samosa", "masala dosa", "idli", "vada pav", "pav bhaji", "chole bhature", "gulab jamun", "jalebi", "malai kofta", "tandoori chicken", "pani puri", "aloo gobi", "kheer",
    "peking duck", "mapo tofu", "kung pao", "xiao long bao", "dan dan", "char siu", "hot pot", "zhajiangmian", "jianbing", "chow mein", "wonton", "dongpo", "youtiao", "mooncake", "congee",
    "ramen", "tonkatsu", "okonomiyaki", "takoyaki", "gyoza", "katsudon", "oyakodon", "gyudon", "tempura", "sukiyaki", "shabu shabu", "yakitori", "unagi", "onigiri", "nikujaga", "miso soup", "karaage", "chawanmushi", "mochi", "dorayaki",
    "bibimbap", "bulgogi", "tteokbokki", "japchae", "samgyetang", "kimchi jjigae", "doenjang jjigae", "sundubu jjigae", "galbi", "kalbi", "samgyeopsal", "pajeon", "bingsu", "hotteok", "kimbap", "gimbap", "jjajangmyeon", "jjamppong", "bossam", "jokbal",
    "pad thai", "tom yum", "tom kha", "som tum", "massaman", "panang", "khao soi", "pad see ew", "pad kra pao", "larb", "mango sticky rice", "satay", "boat noodles", "khao pad",
    "pho", "banh mi", "bun bo hue", "banh xeo", "goi cuon", "bun cha", "com tam", "cao lau", "bo kho", "cha gio", "banh cuon", "hu tieu", "mi quang", "ca kho to", "che ba mau",
    "rendang", "nasi goreng", "laksa", "roti canai", "char kway teow", "hainanese chicken", "nasi lemak", "gado gado", "soto ayam", "bakso",
    "ceviche", "lomo saltado", "aji de gallina", "causa", "anticuchos", "papa a la huancaina",
    "fish and chips", "shepherd pie", "cottage pie", "beef wellington", "toad in the hole", "bangers and mash", "cornish pasty", "full english", "sticky toffee", "eton mess", "yorkshire pudding", "scotch egg", "victoria sponge", "tikka masala",
    "gumbo", "jambalaya", "clam chowder", "cheesesteak", "buffalo wings", "mac and cheese", "pulled pork", "brisket", "biscuits and gravy", "shrimp and grits", "crab cake", "lobster roll", "po boy", "reuben", "cobb salad", "key lime pie", "pecan pie", "apple pie", "pumpkin pie", "brownie", "cornbread",
]

P1_GENERIC_HEADS = {
    "chicken", "beef", "pork", "lamb", "fish", "shrimp", "rice", "soup", "stew", "curry",
    "salad", "cake", "pie", "bread", "pasta", "noodles", "noodle", "tacos", "taco", "beans",
    "potatoes", "potato", "corn", "cheese", "egg", "eggs", "sauce", "sausage", "steak",
    "duck", "goat", "crab", "prawn", "prawns", "squid", "tofu", "lentil", "lentils", "tea",
    "roasted", "fried", "grilled", "baked", "braised", "steamed", "stuffed", "smoked", "sweet",
    "meat", "meatballs", "dumplings", "pancakes", "cookies", "pudding", "tart", "roll", "rolls",
    "sandwich", "burger", "pizza", "wrap", "flatbread", "fries", "wings", "ribs",
}

P1_DISTINCT_PAIR_ALLOW = [
    ("sate ayam", "sate lilit"),
    ("gomen wat", "tikil gomen"),
    ("chipa", "chipa guazu"),
    ("kubba hamuth", "kurdish kibbeh"),
    ("fattet makdous", "makdous"),
]

P1_FILLER_TOKENS = DEDUP_FILLER_WORDS | {
    "with", "and", "y", "e", "et", "con", "del", "true", "famous", "popular",
    "amazing", "great", "delicious", "favourite", "special", "extra", "fresh",
    "hot", "warm", "cold", "sweet", "spicy", "crispy", "creamy", "english",
    "scottish", "west", "east", "north", "south", "northern", "southern",
    "eastern", "western", "central",
}


def p1_is_allowed_pair(name_a: str, name_b: str) -> bool:
    a, b = fold_ascii(name_a), fold_ascii(name_b)
    return any((x in a and y in b) or (y in a and x in b) for x, y in P1_DISTINCT_PAIR_ALLOW)


def p1_dish_features(name: str) -> dict[str, Any]:
    tn = translit_norm(name)
    norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", tn)).strip()
    raw_toks = [t for t in norm.split(" ") if t]
    filt_toks = [t for t in raw_toks if t not in P1_FILLER_TOKENS]
    toks = filt_toks if filt_toks else raw_toks
    padded = f" {norm} "
    sigs = [sig for sig in P1_ICONIC_SIGNATURES if f" {sig} " in padded]
    ex, sk = dedup_keys(name)
    return {
        "name": name,
        "tok_set": set(toks),
        "non_gen": [t for t in toks if t not in P1_GENERIC_HEADS],
        "sigs": sigs,
        "exact": ex,
        "collapsed": "".join(toks),
        "sorted": " ".join(sorted(set(toks))),
        "sk": sk,
    }


def p1_collides(fa: dict[str, Any], fb: dict[str, Any]) -> bool:
    """Returns True if two dishes collide on Page 1 (canon/signature/token-subset)."""
    if p1_is_allowed_pair(fa["name"], fb["name"]):
        return False
    if fa["exact"] and fa["exact"] == fb["exact"]:
        return True
    if fa["collapsed"] and fa["collapsed"] == fb["collapsed"]:
        return True
    if len(fa["tok_set"]) >= 2 and fa["sorted"] == fb["sorted"]:
        return True
    if fa["sigs"] and fb["sigs"] and set(fa["sigs"]).intersection(fb["sigs"]):
        return True
    # Strict token-subset check matching verify_v14_quality.mjs
    sa, sb = fa["tok_set"], fb["tok_set"]
    if sa and sb:
        smaller, larger = (sa, sb) if len(sa) <= len(sb) else (sb, sa)
        sm_ng = [t for t in smaller if t not in P1_GENERIC_HEADS]
        if sm_ng and smaller.issubset(larger):
            if len(smaller) >= 2 or (len(sm_ng) == 1 and len(sm_ng[0]) >= 5 and fa["non_gen"] and fb["non_gen"]):
                return True
    return False


def diversify_country_order(
    cid: str,
    indices: list[int],
    scores: dict[int, float],
    dishes: list,
    dbin: DishesBin,
    top_canonical_ids: list[int] | None = None,
) -> list[int]:
    if len(indices) <= 3:
        return sorted(indices, key=lambda i: -scores[i])

    idx_set = set(indices)
    selected: list[int] = []
    selected_set: set[int] = set()
    selected_p1_feats: list[dict[str, Any]] = []

    cat_seen: Counter[int] = Counter()
    arch_seen: Counter[int] = Counter()
    reg_seen: Counter[str] = Counter()
    word_seen: Counter[str] = Counter()
    stem_seen: Counter[str] = Counter()
    bg_seen: Counter[str] = Counter()

    head_words: dict[int, set[str]] = {}
    reg_tags: dict[int, str] = {}
    stems: dict[int, str | None] = {}
    fam_bgs: dict[int, str | None] = {}
    p1_feats: dict[int, dict[str, Any]] = {}

    for i in indices:
        nf = fold_ascii(dishes[i][0])
        tn = translit_norm(dishes[i][0])
        reg_tags[i] = detect_subregion_tag(cid, nf)
        stems[i] = get_page1_stem(tn)
        fk, _ = get_family_key(cid, tn)
        fam_bgs[i] = fk
        head_words[i] = {w for w in re.findall(r"[a-z]+", tn) if w not in STOP_HEAD_WORDS and len(w) > 3}
        p1_feats[i] = p1_dish_features(dishes[i][0])

    # Phase A: Place explicit manifest top_canonical dishes first (enforcing Page-1 stem + token-subset uniqueness!)
    if top_canonical_ids:
        for i in top_canonical_ids:
            if i not in idx_set or i in selected_set:
                continue
            st = stems[i]
            if len(selected) < 15:
                if st and stem_seen[st] >= 1:
                    continue
                if any(p1_collides(p1_feats[i], pf) for pf in selected_p1_feats):
                    continue
            selected.append(i)
            selected_set.add(i)
            if len(selected) <= 15:
                selected_p1_feats.append(p1_feats[i])
            cat_seen[dbin.cat[i]] += 1
            arch_seen[dbin.arch[i]] += 1
            if reg_tags[i] != "general":
                reg_seen[reg_tags[i]] += 1
            if st:
                stem_seen[st] += 1
            if fam_bgs[i]:
                bg_seen[fam_bgs[i]] += 1
            for w in head_words[i]:
                word_seen[w] += 1

    # Phase B: Fill up to 36 diverse Page-1/Page-2 slots via MMR
    remaining = sorted((i for i in indices if i not in selected_set), key=lambda i: -scores[i])
    target_slots = min(36, len(indices))

    while len(selected) < target_slots and remaining:
        step = len(selected)
        best_pos = 0
        best_val = -1e9
        scan_lim = min(len(remaining), 120)
        for pos in range(scan_lim):
            i = remaining[pos]
            val = scores[i]
            if val > 300:
                val = 175.0 + (val - 350.0) * 0.25
            c = dbin.cat[i]
            a = dbin.arch[i]
            rt = reg_tags[i]
            st = stems[i]
            fb = fam_bgs[i]

            val -= cat_seen[c] * 28.0
            val -= arch_seen[a] * 20.0
            if rt != "general":
                val -= reg_seen[rt] * 24.0
            elif cid in REGIONAL_TAG_RES and step < 12:
                val -= 4.0

            # Hard Page-1 stem/signature/token-subset deduplication (first 15 slots!)
            if step < 15:
                if st and stem_seen[st] > 0:
                    val -= 350.0 * stem_seen[st]
                if fb and bg_seen[fb] > 0:
                    val -= 240.0 * bg_seen[fb]
                if any(p1_collides(p1_feats[i], pf) for pf in selected_p1_feats):
                    val -= 500.0
            elif step < 20:
                if st and stem_seen[st] > 0:
                    val -= 80.0 * stem_seen[st]

            hw = head_words[i]
            if hw:
                w_pen = 55.0 if step < 15 else 24.0
                val -= sum(word_seen[w] for w in hw) * w_pen

            if val > best_val:
                best_val = val
                best_pos = pos

        pick = remaining.pop(best_pos)
        selected.append(pick)
        if len(selected) <= 15:
            selected_p1_feats.append(p1_feats[pick])
        cat_seen[dbin.cat[pick]] += 1
        arch_seen[dbin.arch[pick]] += 1
        if reg_tags[pick] != "general":
            reg_seen[reg_tags[pick]] += 1
        if stems[pick]:
            stem_seen[stems[pick]] += 1
        if fam_bgs[pick]:
            bg_seen[fam_bgs[pick]] += 1
        for w in head_words[pick]:
            word_seen[w] += 1

    selected.extend(remaining)
    return selected


def prune_page1_clones(
    ordered: list[int],
    dishes: list,
    protected_anchor_ids: set[int],
    added_indices: set[int],
) -> tuple[list[int], int]:
    """
    Guarantees zero Page-1 (top 15) duplicate stems/token-subsets whenever the country
    has > 6 dishes:
      1. If a non-colliding dish exists at rank >= 15, swap it in.
      2. Otherwise, if len(ordered) > 6 and the colliding clone is not a protected anchor,
         drop the redundant clone (preserving the hard >= 6 country floor!).
    """
    if len(ordered) <= 7:
        return ordered, 0
    feats = {i: p1_dish_features(dishes[i][0]) for i in ordered}
    dropped = 0
    result = list(ordered)

    changed = True
    while changed and len(result) > 6:
        changed = False
        seen_p1: list[dict[str, Any]] = []
        for pos in range(min(15, len(result))):
            idx = result[pos]
            f = feats[idx]
            if any(p1_collides(f, prev) for prev in seen_p1):
                # Try finding a non-colliding replacement after slot 15
                swap_pos = None
                for cand_pos in range(15, len(result)):
                    cf = feats[result[cand_pos]]
                    if not any(p1_collides(cf, prev) for prev in seen_p1):
                        swap_pos = cand_pos
                        break
                if swap_pos is not None:
                    result[pos], result[swap_pos] = result[swap_pos], result[pos]
                    changed = True
                    break
                # No replacement exists -> drop redundant clone if safe (> 6 dishes and not protected anchor)
                if idx not in protected_anchor_ids and idx not in added_indices and len(result) > 6:
                    result.pop(pos)
                    dropped += 1
                    changed = True
                    break
            seen_p1.append(f)
    return result, dropped


# ===========================================================================
# 9. Manifest Loader
# ===========================================================================

def load_manifests(paths: list[Path]) -> dict[str, Any]:
    merged: dict[str, Any] = {
        "loaded_files": [],
        "drop_ids": set(),
        "reassign_country": {},
        "rename_clean": {},
        "top_canonical": {},
        "missing_staples": [],
        "taxonomy_fixes": [],
    }
    for p in paths:
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        merged["loaded_files"].append(p.name)
        for did in data.get("drop_ids", []):
            try:
                merged["drop_ids"].add(int(did))
            except (TypeError, ValueError):
                pass
        for k, v in (data.get("reassign_country") or {}).items():
            try:
                merged["reassign_country"][int(k)] = str(v).strip().lower()
            except (TypeError, ValueError):
                pass
        for k, v in (data.get("rename_clean") or {}).items():
            try:
                merged["rename_clean"][int(k)] = str(v).strip()
            except (TypeError, ValueError):
                pass
        for cid, lst in (data.get("top_canonical") or {}).items():
            c_low = str(cid).strip().lower()
            if isinstance(lst, list) and lst:
                merged["top_canonical"][c_low] = lst
        for sp in data.get("missing_staples") or []:
            if isinstance(sp, dict) and sp.get("name") and sp.get("cid"):
                merged["missing_staples"].append(sp)
        for tf in data.get("taxonomy_fixes") or []:
            if isinstance(tf, dict) and "id" in tf:
                merged["taxonomy_fixes"].append(tf)
    return merged


# ===========================================================================
# 10. Main Pipeline
# ===========================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="FlavorNet-V14 Full-Atlas Cleanup Pipeline")
    ap.add_argument("--apply", action="store_true", help="Write V14 cleaned atlas.json and dishes.bin")
    ap.add_argument("--no-manifests", action="store_true", help="Run global rules only without loading v14_*.json manifests")
    args = ap.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"

    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)
    dishes: list[list] = atlas["dishes"]
    countries: list[dict] = atlas["countries"]
    kitchens: list[dict] = atlas["kitchens"]
    ings: list[str] = atlas["ingredients"]
    ing_to_id = {nm.lower(): i for i, nm in enumerate(ings)}
    country_by_idx = [c["id"] for c in countries]
    country_to_idx = {c["id"]: i for i, c in enumerate(countries)}
    climate_by_idx = [c.get("climate", "temperate") for c in countries]
    arch_ids = [a["id"] if isinstance(a, dict) else a for a in atlas["archetypes"]]
    arch_to_idx = {aid: i for i, aid in enumerate(arch_ids)}
    featured_set = set(atlas.get("featuredIds", []))

    orig_n = len(dishes)
    assert orig_n == dbin.n, f"Length mismatch: atlas={orig_n} dishes.bin={dbin.n}"

    manifests = (
        {"loaded_files": [], "drop_ids": set(), "reassign_country": {}, "rename_clean": {},
         "top_canonical": {}, "missing_staples": [], "taxonomy_fixes": []}
        if args.no_manifests
        else load_manifests(MANIFEST_FILES)
    )
    stats: Counter[str] = Counter()

    # -----------------------------------------------------------------------
    # STEP 1: Country Reassignments (Manifest + Global Homograph Guard)
    # -----------------------------------------------------------------------
    reassigned_ids: set[int] = set()
    for did, target_cid in manifests["reassign_country"].items():
        if 0 <= did < orig_n and target_cid in country_to_idx:
            new_cidx = country_to_idx[target_cid]
            if dishes[did][1] != new_cidx:
                dishes[did][1] = new_cidx
                reassigned_ids.add(did)
                stats["manifest_reassign"] += 1

    for i in range(orig_n):
        if i in reassigned_ids:
            continue
        cid = country_by_idx[dishes[i][1]]
        nf = fold_ascii(dishes[i][0])
        for src_cid, rx, dst_cid in GLOBAL_HOMOGRAPH_REASSIGN:
            if cid == src_cid and dst_cid in country_to_idx and rx.search(nf):
                dishes[i][1] = country_to_idx[dst_cid]
                reassigned_ids.add(i)
                stats["global_homograph_reassign"] += 1
                break

    # -----------------------------------------------------------------------
    # STEP 2: Title Renames (Manifest + Global Sanitization)
    # -----------------------------------------------------------------------
    for did, new_name in manifests["rename_clean"].items():
        if 0 <= did < orig_n and new_name:
            # Never rename a protected benchmark anchor in a way that breaks its search tokens
            clean_nm = sanitize_title(new_name)
            if clean_nm and clean_nm != dishes[did][0]:
                dishes[did][0] = clean_nm
                stats["manifest_rename"] += 1

    for i in range(orig_n):
        old_nm = dishes[i][0]
        new_nm = sanitize_title(old_nm)
        if new_nm and new_nm != old_nm:
            dishes[i][0] = new_nm
            stats["global_title_sanitize"] += 1
        old_blurb = dishes[i][6]
        new_blurb = sanitize_blurb(old_blurb)
        if new_blurb != old_blurb:
            dishes[i][6] = new_blurb
            stats["global_blurb_sanitize"] += 1

    # -----------------------------------------------------------------------
    # STEP 3: Global Taxonomy/Archetype/Dessert/Base/Veg Hygiene + Manifest Fixes
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        name = rec[0]
        nf = fold_ascii(name)
        d_ings = [ings[k] for k in rec[7]]
        ing_str = " ".join(d_ings)
        full_str = f"{nf} {ing_str}"
        is_sweet = bool(dbin.dish_flags[i] & 1)

        # 3a. Savory pies & stuffed pastries
        if SAVORY_PIE_RE.search(nf) and not SWEET_PIE_GUARD_RE.search(nf):
            changed = False
            if is_sweet or rec[9] == 3 or dbin.cat[i] == 14:
                dbin.dish_flags[i] &= ~1
                rec[9] = 0
                dbin.dessert[i] = 0
                is_sweet = False
                changed = True
            if dbin.arch[i] != arch_to_idx["stuffed_pastry_pie"] and not re.search(r"\bquiche\b", nf):
                dbin.arch[i] = arch_to_idx["stuffed_pastry_pie"]
                changed = True
            if dbin.cat[i] != CAT_IDX["dumpling_filled"] and not re.search(r"\bquiche\b", nf):
                dbin.cat[i] = CAT_IDX["dumpling_filled"]
                changed = True
            if rec[2] in (15, 0, 10, 7):
                rec[2] = 6
                changed = True
            if not (dbin.carrier[i] & (1 << 6)):
                dbin.carrier[i] |= (1 << 6)
                changed = True
            if dbin.lineage[i] in (32, 7, 27, 255):
                dbin.lineage[i] = 25
                changed = True
            if changed:
                stats["fix_savory_pie"] += 1

        # 3b. Mislabeled desserts
        if not is_sweet and SWEET_DESSERT_MISLABEL_RE.search(nf):
            dbin.dish_flags[i] |= 1
            rec[9] = 3
            rec[2] = 15
            rec[3] = 7
            dbin.cat[i] = CAT_IDX["dessert_sweet"]
            if re.search(r"sago|agar|vispipuuro|rote\s+grutze|pudim|quindim", nf):
                dbin.arch[i] = arch_to_idx["chilled_custard_pudding"]
            elif re.search(r"puff\s*puff|franzbrotchen", nf):
                dbin.arch[i] = arch_to_idx["sweet_fried_pastry"]
            elif re.search(r"brigadeiro|beijinho|cocada|pacoca", nf):
                dbin.arch[i] = arch_to_idx["cookie_confection"]
            else:
                dbin.arch[i] = arch_to_idx["sweet_cake_tart"]
            if re.search(r"kuih|pulut|bika\s+ambon", nf):
                dbin.lineage[i] = 47
            is_sweet = True
            stats["fix_mislabeled_dessert"] += 1

        # 3c. Vietnamese Bun Cha / Bun Thit Nuong & Currywurst
        if re.search(r"\bbun\s+(?:cha|thit\s+nuong)\b", nf) and dbin.arch[i] == arch_to_idx["stuffed_pastry_pie"]:
            dbin.arch[i] = arch_to_idx["stir_fry_noodle"]
            stats["fix_vn_bun_arch"] += 1
        if re.search(r"\bcurrywurst\b", nf):
            rec[5] = 0
            rec[3] = 2
            rec[2] = 7
            dbin.cat[i] = CAT_IDX["grilled_roasted_seared"]
            dbin.arch[i] = arch_to_idx["grilled_skewer_bbq"]
            dbin.meat_all[i] |= (1 << 8)
            dbin.meat_title[i] |= (1 << 8)
            dbin.prot_all[i] |= (1 << 4)
            dbin.prot_title[i] |= (1 << 4)

        # 3d. False seafood_stew_roast on zero-seafood dishes
        if dbin.arch[i] == arch_to_idx["seafood_stew_roast"] and not SEAFOOD_RE.search(full_str):
            c = dbin.cat[i]
            if is_sweet:
                dbin.arch[i] = arch_to_idx["sweet_cake_tart"]
            elif c == CAT_IDX["dumpling_filled"]:
                dbin.arch[i] = arch_to_idx["stuffed_pastry_pie"]
            elif c == CAT_IDX["curry_stew_braise"]:
                dbin.arch[i] = arch_to_idx["rich_curry_stew"]
            elif c == CAT_IDX["soup_broth"]:
                dbin.arch[i] = arch_to_idx["clear_soup_broth"]
            elif c == CAT_IDX["crisp_fried"] or rec[10] == 3:
                dbin.arch[i] = arch_to_idx["fried_crispy_cutlet"]
            elif c == CAT_IDX["flatbread_pizza_pancake"]:
                dbin.arch[i] = arch_to_idx["flatbread_pizza"]
            elif c == CAT_IDX["wrap_taco_sandwich"]:
                dbin.arch[i] = arch_to_idx["taco_wrap_roll"]
            elif c == CAT_IDX["dip_small_plate"]:
                dbin.arch[i] = arch_to_idx["dip_mezze_spread"]
            elif c == CAT_IDX["fresh_salad"]:
                dbin.arch[i] = arch_to_idx["fresh_salad_slaw"]
            else:
                dbin.arch[i] = arch_to_idx["roasted_meat_poultry"]
            if dbin.lineage[i] == 7:
                dbin.lineage[i] = 43 if rec[5] == 1 else 4
            stats["fix_false_seafood_arch"] += 1

        # 3e. False braised_legume_dal on zero-legume dishes
        if dbin.arch[i] == arch_to_idx["braised_legume_dal"] and not LEGUME_RE.search(full_str):
            if is_sweet:
                dbin.arch[i] = arch_to_idx["sweet_cake_tart"]
            elif re.search(r"\b(fried|crispy|fritter|tempura|pakora)\b", nf) or rec[10] == 3:
                dbin.arch[i] = arch_to_idx["fried_crispy_cutlet"]
                if dbin.cat[i] == CAT_IDX["curry_stew_braise"]:
                    dbin.cat[i] = CAT_IDX["crisp_fried"]
                    rec[2] = 8
            elif re.search(r"\b(egg|telur|omelet|frittata)\b", nf):
                dbin.arch[i] = arch_to_idx["egg_savory_pancake"]
            elif dbin.cat[i] == CAT_IDX["grilled_roasted_seared"]:
                dbin.arch[i] = arch_to_idx["roasted_meat_poultry"]
            else:
                dbin.arch[i] = arch_to_idx["rich_curry_stew"]
            if dbin.lineage[i] == 27:
                dbin.lineage[i] = 43
            stats["fix_false_legume_arch"] += 1

        # 3f. Veg & base consistency
        has_meat_title = bool(
            MEAT_POULTRY_RE.search(nf) or MEAT_PORK_RE.search(nf) or MEAT_RED_RE.search(nf) or SEAFOOD_RE.search(nf)
        ) and not bool(VEG_EXPLICIT_RE.search(nf))
        has_meat_ing = any(ANY_MEAT_ING_RE.search(x) and not VEG_FALSE_POS_ING_RE.search(x) for x in d_ings)
        if rec[5] == 1 and (has_meat_title or has_meat_ing):
            rec[5] = 0
            stats["fix_false_veg_meat"] += 1
        elif rec[5] == 0 and not is_sweet and not has_meat_title and not has_meat_ing:
            if (dbin.prot_all[i] & 0x087F) == 0:
                rec[5] = 1
                dbin.prot_all[i] &= ~0x087F
                dbin.prot_title[i] &= ~0x087F
                dbin.meat_all[i] = 0
                dbin.meat_title[i] = 0
                stats["restore_true_veg"] += 1
        if rec[5] == 0 and rec[3] == 5 and not is_sweet:
            if SEAFOOD_RE.search(full_str):
                rec[3] = 3
            elif MEAT_PORK_RE.search(full_str):
                rec[3] = 2
            elif MEAT_RED_RE.search(full_str):
                rec[3] = 1
            elif MEAT_POULTRY_RE.search(full_str):
                rec[3] = 0
            stats["sync_meat_base"] += 1

    # 3g. Explicit manifest taxonomy_fixes (highest priority)
    for tf in manifests["taxonomy_fixes"]:
        try:
            did = int(tf["id"])
        except (TypeError, ValueError):
            continue
        if not (0 <= did < orig_n):
            continue
        rec = dishes[did]
        if "is_sweet" in tf:
            sw = 1 if int(tf["is_sweet"]) else 0
            if sw:
                dbin.dish_flags[did] |= 1
                rec[9] = 3
                dbin.cat[did] = CAT_IDX["dessert_sweet"]
                if rec[3] != 7:
                    rec[3] = 7
            else:
                dbin.dish_flags[did] &= ~1
                dbin.dessert[did] = 0
                if rec[9] == 3:
                    rec[9] = 0
                if dbin.cat[did] == CAT_IDX["dessert_sweet"]:
                    dbin.cat[did] = CAT_IDX["curry_stew_braise"]
        if "course" in tf:
            rec[9] = int(tf["course"])
            if rec[9] == 3:
                dbin.dish_flags[did] |= 1
                dbin.cat[did] = CAT_IDX["dessert_sweet"]
            else:
                dbin.dish_flags[did] &= ~1
        if "cat" in tf:
            c_val = tf["cat"]
            dbin.cat[did] = CAT_IDX[c_val] if isinstance(c_val, str) and c_val in CAT_IDX else int(c_val)
        if "arch" in tf:
            a_val = tf["arch"]
            dbin.arch[did] = arch_to_idx[a_val] if isinstance(a_val, str) and a_val in arch_to_idx else int(a_val)
        if "base" in tf:
            rec[3] = int(tf["base"])
        if "fmt" in tf:
            rec[2] = int(tf["fmt"])
        if "lane" in tf:
            ln = int(tf["lane"])
            rec[10] = ln
            dbin.craft_probs[did] = rebuild_craft_probs(dbin.craft_probs[did], ln)
        if "lineage" in tf:
            dbin.lineage[did] = int(tf["lineage"])
        if "mins" in tf:
            m = max(5, min(360, int(tf["mins"])))
            rec[4] = m
            dbin.cook_cal[did] = m
        if "veg" in tf:
            v = 1 if int(tf["veg"]) else 0
            rec[5] = v
            if v == 1:
                dbin.prot_all[did] &= ~0x087F
                dbin.prot_title[did] &= ~0x087F
                dbin.meat_all[did] = 0
                dbin.meat_title[did] = 0
        stats["manifest_taxonomy_fix"] += 1

    # 3h. Enforce tropical harvest_seasonal[8] == 0 (after reassignments!)
    for i, rec in enumerate(dishes):
        if climate_by_idx[rec[1]] == "tropical" and dbin.ctx[i][8] != 0:
            dbin.ctx[i][8] = 0
            stats["fix_tropical_ctx8"] += 1

    # -----------------------------------------------------------------------
    # STEP 4: Append Manifest missing_staples (deduped per country)
    # -----------------------------------------------------------------------
    existing_keys_by_country: dict[str, set[str]] = defaultdict(set)
    for i, rec in enumerate(dishes):
        if i in manifests["drop_ids"]:
            continue
        cid = country_by_idx[rec[1]]
        ex, sk = dedup_keys(rec[0])
        existing_keys_by_country[cid].add(ex)
        if sk:
            existing_keys_by_country[cid].add(sk)

    added_indices: set[int] = set()
    for spec in manifests["missing_staples"]:
        cid = str(spec["cid"]).strip().lower()
        if cid not in country_to_idx:
            continue
        nm = sanitize_title(spec["name"])
        if not nm:
            continue
        ex, sk = dedup_keys(nm)
        if ex in existing_keys_by_country[cid] or (sk and sk in existing_keys_by_country[cid]):
            stats["skip_dup_staple"] += 1
            continue
        cidx = country_to_idx[cid]
        rec, row = synthesize_staple_row(
            spec, cidx, climate_by_idx[cidx], dishes, dbin, ing_to_id, arch_to_idx
        )
        dishes.append(rec)
        new_idx = dbin.append_row(row)
        added_indices.add(new_idx)
        featured_set.add(new_idx)
        existing_keys_by_country[cid].add(ex)
        if sk:
            existing_keys_by_country[cid].add(sk)
        stats["added_staples"] += 1

    # -----------------------------------------------------------------------
    # STEP 4a: Post-Staple Course Coherence Sync, Top-12 Taxonomy Polish &
    #          Sweet-Dish Blurb Hygiene (runs on ALL dishes incl. new staples!)
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        cid = country_by_idx[rec[1]]
        nf = fold_ascii(rec[0])
        is_sweet = bool(dbin.dish_flags[i] & 1) or rec[9] == 3 or dbin.cat[i] == CAT_IDX["dessert_sweet"]

        # Exact QA-identified top-12 fixes
        if cid == "in" and nf == "punjabi dal makhani":
            rec[5] = 1
            dbin.prot_all[i] &= ~0x087F
            dbin.prot_title[i] &= ~0x087F
            dbin.meat_all[i] = 0
            dbin.meat_title[i] = 0
            stats["fix_qa_targeted"] += 1
        elif cid == "br" and nf == "coxinha":
            rec[2] = 8   # Crisp & Fried
            rec[9] = 0   # Savory Main
            rec[10] = 3  # crisp
            dbin.cat[i] = CAT_IDX["crisp_fried"]
            dbin.arch[i] = arch_to_idx["fried_crispy_cutlet"]
            dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 3)
            stats["fix_qa_targeted"] += 1
        elif cid == "ua" and nf == "pampushky":
            rec[2] = 5   # Flatbread & Pizza
            rec[9] = 0   # Savory Main
            rec[10] = 5  # baked
            dbin.cat[i] = CAT_IDX["flatbread_pizza_pancake"]
            dbin.arch[i] = arch_to_idx["flatbread_pizza"]
            dbin.craft_probs[i] = rebuild_craft_probs(dbin.craft_probs[i], 5)
            stats["fix_qa_targeted"] += 1

        # Sweet dishes: ensure fmt=15, base=7, cat=14, course=3, and zero savory blurbs
        if is_sweet:
            dbin.dish_flags[i] |= 1
            rec[9] = 3
            rec[2] = 15
            rec[3] = 7
            dbin.cat[i] = CAT_IDX["dessert_sweet"]
            if SWEET_SAVORY_BLURB_RE.search(rec[6]):
                rec[6] = fix_sweet_blurb(rec[6])
                stats["fix_sweet_blurb"] += 1
            continue

        # Fix non-soup dishes mislabeled as cat=soup_broth (4)
        if dbin.cat[i] == CAT_IDX["soup_broth"] and not TRUE_SOUP_RE.search(nf):
            if rec[2] == 11 or re.search(r"\b(salad|salatasi|slaw|muchim|kkakdugi|side\s+dish)\b", nf):
                dbin.cat[i] = CAT_IDX["fresh_salad"]
                rec[9] = 2
                stats["fix_nonsoup_cat"] += 1
            elif re.search(r"\b(tart|pissaladiere|pie|flatbread|pizza)\b", nf):
                dbin.cat[i] = CAT_IDX["flatbread_pizza_pancake"]
                rec[9] = 0
                stats["fix_nonsoup_cat"] += 1
            elif re.search(r"\b(chicken|pork|beef|lamb|duck|meat|fish|salmon|shrimp|koushui|mushidori|cerkes|bollito|coronation)\b", nf):
                dbin.cat[i] = CAT_IDX["grilled_roasted_seared"] if rec[10] in (0, 1, 2, 3) else CAT_IDX["curry_stew_braise"]
                rec[9] = 0
                stats["fix_nonsoup_cat"] += 1
            else:
                dbin.cat[i] = CAT_IDX["curry_stew_braise"]
                rec[9] = 0
                stats["fix_nonsoup_cat"] += 1

        # Sync course coherently with category (restores & boosts Globe coursePct >= 87%+)
        c = dbin.cat[i]
        old_course = rec[9]
        if c in (CAT_IDX["noodle_soup"], CAT_IDX["dry_noodle_pasta"], CAT_IDX["soup_broth"]):
            rec[9] = 1  # Bowl & Soup
        elif c in (CAT_IDX["raw_cured_seafood"], CAT_IDX["fresh_salad"]):
            rec[9] = 2  # Fresh & Small Plate
        elif c in (
            CAT_IDX["dumpling_filled"], CAT_IDX["curry_stew_braise"],
            CAT_IDX["flatbread_pizza_pancake"], CAT_IDX["wrap_taco_sandwich"],
            CAT_IDX["crisp_fried"], CAT_IDX["grilled_roasted_seared"], CAT_IDX["egg_skillet"],
        ):
            rec[9] = 0  # Savory Main
        elif c == CAT_IDX["rice_grain_dish"] and rec[9] == 2:
            rec[9] = 0
        if rec[9] != old_course:
            stats["sync_course_cat"] += 1

    # -----------------------------------------------------------------------
    # STEP 4b: Resolve ONE protected anchor ID per benchmark / verify query
    # (Done AFTER renames & missing_staples so newly added clean icons win
    #  over junk mashups like "Spaghetti Carbonara Pie"!)
    # -----------------------------------------------------------------------
    protected_anchor_ids: set[int] = set()
    anchor_map: dict[str, int] = {}
    all_cur_ids = list(range(len(dishes)))
    non_dropped_ids = [i for i in all_cur_ids if i not in manifests["drop_ids"]]
    for q in BENCHMARK_ANCHOR_QUERIES:
        qf = fold_ascii(q)
        # Prefer non-manifest-dropped exact match, then non-manifest-dropped token-subset,
        # BEFORE falling back to manifest-dropped items!
        exact = [i for i in non_dropped_ids if fold_ascii(dishes[i][0]) == qf]
        if exact:
            best = max(exact, key=lambda i: (i in added_indices, i in featured_set, dbin.quality[i], -len(dishes[i][0])))
            protected_anchor_ids.add(best)
            anchor_map[q] = best
            continue
        q_toks = set(re.findall(r"[a-z0-9]+", qf))
        best_i = None
        best_sc = -1e9
        for i in non_dropped_ids:
            nf = fold_ascii(dishes[i][0])
            toks = set(re.findall(r"[a-z0-9]+", nf))
            if q_toks.issubset(toks):
                sc = (
                    (150 if i in added_indices else 0)
                    + (100 if i in featured_set else 0)
                    + dbin.quality[i]
                    - len(nf) * 0.8
                    - (80 if MASHUP_MODIFIER_RE.search(nf) else 0)
                )
                if sc > best_sc:
                    best_sc = sc
                    best_i = i
        if best_i is None:
            exact_any = [i for i in all_cur_ids if fold_ascii(dishes[i][0]) == qf]
            if exact_any:
                best_i = max(exact_any, key=lambda i: (i in added_indices, i in featured_set, dbin.quality[i], -len(dishes[i][0])))
            else:
                for i in all_cur_ids:
                    nf = fold_ascii(dishes[i][0])
                    toks = set(re.findall(r"[a-z0-9]+", nf))
                    if q_toks.issubset(toks):
                        sc = (100 if i in featured_set else 0) + dbin.quality[i] - len(nf) * 0.8
                        if sc > best_sc:
                            best_sc = sc
                            best_i = i
        if best_i is not None:
            protected_anchor_ids.add(best_i)
            anchor_map[q] = best_i

    # -----------------------------------------------------------------------
    # STEP 5: Country-Level Filtering, Global Dedup, Family Caps & Ordering
    # -----------------------------------------------------------------------
    country_groups: dict[int, list[int]] = defaultdict(list)
    for i, rec in enumerate(dishes):
        country_groups[rec[1]].append(i)

    # Pre-resolve top_canonical target dish IDs per country (from non-manifest-dropped pool)
    top_canonical_by_cidx: dict[int, list[int]] = {}
    top_canonical_id_set: set[int] = set()
    for cid, q_list in manifests["top_canonical"].items():
        if cid not in country_to_idx:
            continue
        cidx = country_to_idx[cid]
        cand = [i for i in country_groups[cidx] if i not in manifests["drop_ids"]]
        matched_ids: list[int] = []
        seen_m: set[int] = set()
        for q in q_list:
            mi = match_canonical_query(q, cand, dishes)
            if mi is not None and mi not in seen_m:
                matched_ids.append(mi)
                seen_m.add(mi)
                top_canonical_id_set.add(mi)
        if matched_ids:
            top_canonical_by_cidx[cidx] = matched_ids

    # Canonical quality scores
    canon_scores: dict[int, float] = {}
    for i, rec in enumerate(dishes):
        nf = fold_ascii(rec[0])
        is_prot = (i in protected_anchor_ids) or (i in added_indices)
        sc = canonical_dish_score(
            rec[0], nf, i in featured_set, is_prot,
            dbin.quality[i], dbin.reg_spec[i], dbin.ctx[i][0], len(rec[7]),
        )
        if i in top_canonical_id_set:
            sc += 110.0
        canon_scores[i] = sc

    keep_by_country: dict[int, list[int]] = {}
    blocked_anchor_drops: list[tuple[int, str]] = []

    for cidx, idxs in country_groups.items():
        cid = country_by_idx[cidx]
        # Hard contract floor: >= 6 for every country (and >= 8 if country started with >= 8)
        hard_floor = min(len(idxs), 6)
        soft_floor = min(len(idxs), 8 if len(idxs) >= 8 else len(idxs))

        # Step 5a: Manifest drop_ids + Global Homograph Drops + Global Junk / Non-Dish / Possessive Drops
        stage1: list[int] = []
        dropped_manifest: list[int] = []
        dropped_global: list[int] = []

        for i in idxs:
            nm = dishes[i][0]
            nf = fold_ascii(nm)
            is_hard_prot = (i in protected_anchor_ids) or (i in added_indices)
            is_top_canon = i in top_canonical_id_set

            # Manifest drop_ids
            if i in manifests["drop_ids"]:
                if is_hard_prot:
                    blocked_anchor_drops.append((i, nm))
                    stage1.append(i)
                else:
                    dropped_manifest.append(i)
                    stats["drop_manifest"] += 1
                continue

            if is_hard_prot:
                stage1.append(i)
                continue

            # Hard verify_model spam / non-dish check (always drop if not hard protected)
            if VERIFY_SPAM_RE.search(nm) or (
                VERIFY_NON_DISH_RE.search(nm) and not VERIFY_NON_DISH_ALLOW_RE.search(nm)
            ):
                dropped_global.append(i)
                stats["drop_verify_spam_nondish"] += 1
                continue

            # Global homograph drops
            if any(scid == cid and rx.search(nf) for scid, rx in GLOBAL_HOMOGRAPH_DROP):
                dropped_global.append(i)
                stats["drop_homograph"] += 1
                continue

            # Global multilingual junk / clickbait / diet / personal possessive / standalone non-dish
            # Only apply if country has comfortable headroom (> 12 dishes) and not explicitly chosen in top_canonical
            if not is_top_canon and len(idxs) > 12:
                if GLOBAL_JUNK_TITLE_RE.search(nf):
                    dropped_global.append(i)
                    stats["drop_global_junk"] += 1
                    continue
                if STANDALONE_NON_DISH_RE.search(nf):
                    dropped_global.append(i)
                    stats["drop_standalone_nondish"] += 1
                    continue
                # Personal possessive check
                if POSSESSIVE_PERSONAL_RE.search(nm) and not CULINARY_POSSESSIVE_ALLOW_RE.search(nm):
                    dropped_global.append(i)
                    stats["drop_possessive"] += 1
                    continue

            stage1.append(i)

        # Step 5b: Global Within-Country Exact + Transliteration + Demonym-Stripped Deduplication
        # Sort descending by canonical score so the best canonical dish wins every cluster!
        stage1_sorted = sorted(stage1, key=lambda i: (-int(i in protected_anchor_ids), -int(i in top_canonical_id_set), -canon_scores[i]))
        deduped: list[int] = []
        dropped_dups: list[int] = []
        seen_exact: set[str] = set()
        seen_sorted: set[str] = set()

        for i in stage1_sorted:
            ex, sk = dedup_keys(dishes[i][0])
            is_hard_prot = (i in protected_anchor_ids) or (i in added_indices)
            if is_hard_prot:
                deduped.append(i)
                if ex:
                    seen_exact.add(ex)
                if sk:
                    seen_sorted.add(sk)
                continue
            if (ex and ex in seen_exact) or (sk and len(sk) >= 4 and sk in seen_sorted):
                dropped_dups.append(i)
                stats["drop_within_country_dup"] += 1
                continue
            deduped.append(i)
            if ex:
                seen_exact.add(ex)
            if sk:
                seen_sorted.add(sk)

        # Step 5c: Tighter Per-Country Dish-Family Caps
        fam_buckets: dict[str, tuple[int, list[int]]] = {}
        ungrouped: list[int] = []
        for i in deduped:
            tn = translit_norm(dishes[i][0])
            fkey, cap = get_family_key(cid, tn)
            if fkey is None:
                ungrouped.append(i)
            else:
                if fkey not in fam_buckets:
                    fam_buckets[fkey] = (cap, [])
                fam_buckets[fkey][1].append(i)

        kept = list(ungrouped)
        dropped_fam: list[int] = []
        for fkey, (cap, members) in fam_buckets.items():
            if len(members) <= cap:
                kept.extend(members)
                continue
            members_sorted = sorted(
                members,
                key=lambda i: (-int(i in protected_anchor_ids), -int(i in top_canonical_id_set), -canon_scores[i]),
            )
            picked: list[int] = []
            for m in members_sorted:
                is_hard_prot = (m in protected_anchor_ids) or (m in added_indices)
                if is_hard_prot:
                    picked.append(m)
                    continue
                if len(picked) >= cap:
                    dropped_fam.append(m)
                    stats["drop_family_cap"] += 1
                    continue
                picked.append(m)
            kept.extend(picked)

        # Step 5d: Safety Floor Enforcement (restore cleanest dropped items if below soft_floor / hard_floor)
        if len(kept) < soft_floor:
            # Prefer restoring family-capped, then dups, then global, then manifest (never spam/verify violations)
            restore_pool = (
                sorted(dropped_fam, key=lambda i: -canon_scores[i])
                + sorted(dropped_dups, key=lambda i: -canon_scores[i])
                + sorted(dropped_global, key=lambda i: -canon_scores[i])
                + sorted(dropped_manifest, key=lambda i: -canon_scores[i])
            )
            need = soft_floor - len(kept)
            restored = 0
            for r in restore_pool:
                if restored >= need:
                    break
                nm = dishes[r][0]
                if VERIFY_SPAM_RE.search(nm) or (VERIFY_NON_DISH_RE.search(nm) and not VERIFY_NON_DISH_ALLOW_RE.search(nm)):
                    continue
                kept.append(r)
                restored += 1
            stats["floor_restored"] += restored

        assert len(kept) >= hard_floor, f"Country {cid} dropped below hard floor {hard_floor}: {len(kept)}"

        # Step 5e: Diverse Page-1 Ordering (top_canonical + Hard Page-1 Stem/Token-Subset MMR)
        ordered = diversify_country_order(
            cid, kept, canon_scores, dishes, dbin, top_canonical_by_cidx.get(cidx)
        )
        # Step 5f: Post-Ordering Page-1 Clone Pruner (guarantees 0 Page-1 token-subset dupes while >= 6 floor)
        ordered, p1_dropped = prune_page1_clones(ordered, dishes, protected_anchor_ids, added_indices)
        stats["drop_p1_clone"] += p1_dropped
        keep_by_country[cidx] = ordered

    # -----------------------------------------------------------------------
    # STEP 6: Reindex atlas.json & dishes.bin + Sync Metadata + Contract Checks
    # -----------------------------------------------------------------------
    final_indices: list[int] = []
    for cidx in range(len(countries)):
        final_indices.extend(keep_by_country.get(cidx, []))

    old_to_new = {old_i: new_i for new_i, old_i in enumerate(final_indices)}
    new_dishes = [dishes[old_i] for old_i in final_indices]
    dbin.reindex(final_indices)

    # Remap featuredIds & add top_canonical / newly added staples
    new_featured = [old_to_new[fid] for fid in atlas.get("featuredIds", []) if fid in old_to_new]
    feat_seen = set(new_featured)
    for old_i in sorted(added_indices):
        ni = old_to_new.get(old_i)
        if ni is not None and ni not in feat_seen:
            new_featured.append(ni)
            feat_seen.add(ni)
    atlas["dishes"] = new_dishes
    atlas["featuredIds"] = new_featured

    # Sync country & kitchen dishCounts
    counts = Counter(d[1] for d in new_dishes)
    for idx, c in enumerate(countries):
        c["dishCount"] = counts[idx]
    for idx, k in enumerate(kitchens):
        k["dishCount"] = counts[idx]

    # Recompute ingCounts
    if "ingCounts" in atlas:
        ing_counts = [0] * len(ings)
        for d in new_dishes:
            for iid in d[7]:
                if 0 <= iid < len(ing_counts):
                    ing_counts[iid] += 1
        atlas["ingCounts"] = ing_counts

    # Strict Contract Assertions
    assert len(new_dishes) == dbin.n, "Final dishes.bin length mismatch"
    min_c_cnt = min(counts[i] for i in range(len(countries)))
    assert min_c_cnt >= 6, f"Country below minimum 6 dishes: min={min_c_cnt}"

    for i, d in enumerate(new_dishes):
        assert len(d[7]) >= 3, f"Dish #{i} ({d[0]}) has < 3 ingredients"
        assert "—" not in d[0] and "–" not in d[0], f"Dash in title: {d[0]}"
        assert "—" not in d[6] and "–" not in d[6], f"Dash in blurb: {d[0]}"
        assert not re.search(r"[\u0400-\u04FF]", d[0]), f"Cyrillic in title: {d[0]}"
        assert not VERIFY_SPAM_RE.search(d[0]), f"Spam title survived: {d[0]}"
        if VERIFY_NON_DISH_RE.search(d[0]) and not VERIFY_NON_DISH_ALLOW_RE.search(d[0]):
            raise AssertionError(f"Non-dish title survived: {d[0]}")
        for w, rx in BANNED_BLURB_RES:
            assert not rx.search(d[6]), f"Banned jargon '{w}' in blurb of {d[0]}"
        if climate_by_idx[d[1]] == "tropical":
            assert dbin.ctx[i][8] == 0, f"Tropical dish #{i} ({d[0]}) has ctx[8]={dbin.ctx[i][8]}"

    # Check all 48 benchmark anchors survived
    missing_anchors = []
    for q in BENCHMARK_ANCHOR_QUERIES[:48]:
        old_id = anchor_map.get(q)
        if old_id is None or old_id not in old_to_new:
            missing_anchors.append(q)
    assert not missing_anchors, f"Missing benchmark anchors after cleanup: {missing_anchors}"

    # Automated Page-1 duplicate-stem check across ALL 213 countries
    p1_dup_warnings = []
    for cidx in range(len(countries)):
        cid = country_by_idx[cidx]
        c_top15 = [d[0] for d in new_dishes if d[1] == cidx][:15]
        seen_st: dict[str, str] = {}
        seen_dk: dict[str, str] = {}
        for nm in c_top15:
            tn = translit_norm(nm)
            st = get_page1_stem(tn)
            ex, sk = dedup_keys(nm)
            if st and st in seen_st:
                p1_dup_warnings.append(f"{cid}: stem '{st}' -> '{seen_st[st]}' & '{nm}'")
            elif st:
                seen_st[st] = nm
            if sk and len(sk) >= 4 and sk in seen_dk:
                p1_dup_warnings.append(f"{cid}: key '{sk}' -> '{seen_dk[sk]}' & '{nm}'")
            elif sk:
                seen_dk[sk] = nm

    # Print diagnostics
    print("=" * 72)
    print("  FlavorNet-V14 Full-Atlas Cleanup Summary")
    print("=" * 72)
    print(f"  Manifests loaded : {manifests['loaded_files'] or '(none — global rules only)'}")
    print(f"  Dishes           : {orig_n:,} -> {len(new_dishes):,} (delta {len(new_dishes) - orig_n:+,})")
    print(f"  Countries        : {len(countries)} (min dishes/country = {min_c_cnt})")
    print(f"  Bench anchors    : 48/48 preserved")
    if blocked_anchor_drops:
        print(f"  Protected skips  : {len(blocked_anchor_drops)} manifest drop_ids blocked (protected anchors): {blocked_anchor_drops[:8]}")
    print("\n  Operation Stats:")
    for k, v in stats.most_common():
        print(f"    {k:28s}: {v:5d}")

    smallest = sorted(((country_by_idx[i], counts[i]) for i in range(len(countries))), key=lambda x: x[1])[:10]
    print(f"\n  Smallest 10 countries: {', '.join(f'{c}={n}' for c, n in smallest)}")
    print(f"  Page-1 duplicate-stem warnings across 213 countries: {len(p1_dup_warnings)}")
    for w in p1_dup_warnings[:15]:
        print(f"    [WARN] {w}")

    sample_cids = ("br", "ar", "us", "mx", "it", "fr", "de", "ua", "tr", "eg", "ng", "in", "cn", "jp", "kr")
    for cid in sample_cids:
        if cid not in country_to_idx:
            continue
        cidx = country_to_idx[cid]
        c_list = [d[0] for d in new_dishes if d[1] == cidx]
        print(f"\n  [{cid.upper()}] ({len(c_list)} dishes) Top 12:")
        for j, nm in enumerate(c_list[:12], 1):
            print(f"    {j:2d}. {nm}")

    if args.apply:
        dishes_path.write_bytes(dbin.to_bytes())
        atlas_path.write_text(json.dumps(atlas, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        print("\n✅ Wrote V14 cleaned app/public/model/dishes.bin and app/public/model/atlas.json")
    else:
        print("\n(Dry run — pass --apply to write changes)")


if __name__ == "__main__":
    main()
