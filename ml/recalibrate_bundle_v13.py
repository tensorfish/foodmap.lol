#!/usr/bin/env python3
"""
FlavorNet-V13 Holistic Dataset Hygiene, Deduplication, Staple Backfill,
Taxonomy Calibration & Diverse Country Ordering (atlas.json + dishes.bin)

Directly addresses real-world user feedback & audit findings:
  1. Dish-Family Deduplication & Recipe-Blog Variant Pruning:
     - Drops gimmick/mashup/diet/personal-possessive blog riffs (e.g. "Santa Fe Chicken Kiev",
       "Moose Steak Sauerbraten", "Open Bean and Veggies Burrito Muffin", "Tuna Poutine",
       "Fish and Chips Shepherd's Pie", "Matcha & Mozzarella Stuffed Zucchini Blossoms")
       when the country has plenty of dishes.
     - Caps per-country dish-family bloat across ALL 213 countries (e.g. 99 Biryanis -> 5,
       92 Stroganoffs -> 3, 84 Paellas -> 4, 80+ Borschts -> 3, 14 Chicken Kievs -> 1,
       36 Sauerbratens -> 2, 10 Fish Tacos -> 2, 75 Pierogis -> 4, 51 Shepherd's Pies -> 2)
       while strictly preserving featured dishes, benchmark anchors, and >= 6 dishes/country.
  2. Curated Missing Staples Backfill:
     - Adds iconic missing everyday classics (Bean & Cheese Burrito, Bean Burrito,
       Lihapiirakka, Jauhelihapasteija, Poronkaristys, Hernekeitto, Holubtsi, Deruny,
       Banosh, Syrnyky, Kholodets, Transcarpathian Bogracz, Nalysnyky, Kapusniak,
       Fischbrotchen, Grunkohl mit Pinkel, Zwiebelkuchen, Eisbein, Himmel un Aad,
       Senfeier, Spargel mit Sauce Hollandaise, Berlin Doner Kebab, Japanese Pork Gyoza,
       Nikuman, Onigiri, Biscuits and Gravy, Seattle Teriyaki Chicken, Texas Smoked Brisket,
       Elote, etc.) with embeddings synthesized from their nearest structural culinary donors.
  3. Taxonomy, Archetype, Dessert & Veg Flag Hygiene:
     - Fixes 100+ mislabeled savory pies/pastries (Karjalan Piirakka, Kalakukko, Finnish
       Onion Pie, Karelian Pasties, Pirozhki, Kulebyaka, Ossetian Cheese Pie, Greek Cheese
       Pie, Upper Michigan Pasties, etc.) to savory stuffed_pastry_pie + dumpling_filled.
     - Fixes ~860 false seafood_stew_roast archetypes on zero-seafood dishes.
     - Fixes ~350 false braised_legume_dal archetypes on zero-legume dishes (incl. moving
       Malaysian/Indonesian desserts like Kek Pandan Gula Melaka / Jackfruit Sago Dessert
       out of curry_stew_braise into dessert_sweet, and Finnish Fried Mushrooms out of dal).
     - Fixes non-English bakery dishes mislabeled as dry_pasta (e.g. Pulla Finlandesi Veloci).
     - Syncs rec[3] (base) and rec[5] (isVegetarian) contradictions.
  4. Diversity-Aware Iconic Country Ordering:
     - Reorders dishes within every country using round-robin diversity across dish
       categories, regional cues, and stems (canonical short-named icons first, variants
       later) so NO country opens with a wall of Bavarian dishes or Borscht/Chicken Kiev.

100% pure Python stdlib; preserves exact DSH9 flags=63 binary contract.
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

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "app" / "public" / "model"

CATS = [
    "noodle_soup", "dry_noodle_pasta", "dumpling_filled", "rice_grain_dish",
    "soup_broth", "curry_stew_braise", "flatbread_pizza_pancake", "wrap_taco_sandwich",
    "crisp_fried", "grilled_roasted_seared", "raw_cured_seafood", "fresh_salad",
    "egg_skillet", "dip_small_plate", "dessert_sweet",
]
CAT_IDX = {c: i for i, c in enumerate(CATS)}

# Protected benchmark & showcase dish names (never drop)
PROTECTED_TITLES_FOLD = {
    "butter chicken", "boeuf bourguignon", "beef rendang", "rendang padang",
    "moroccan lamb tagine", "thai green curry chicken", "chana masala", "dal makhani",
    "feijoada", "feijoada brasileira", "tonkotsu ramen", "pho bo", "tom yum",
    "tom yum goong", "french onion soup", "borscht", "ukrainian borscht", "clam chowder",
    "new england clam chowder", "pad thai", "cacio e pepe", "spaghetti carbonara",
    "char kway teow", "dan dan noodles", "hyderabadi biryani", "hyderabadi dum biryani",
    "paella valenciana", "nasi goreng", "bibimbap", "hong kong clay pot rice",
    "polish pierogi ruskie", "xiao long bao", "japanese pork gyoza", "empanadas",
    "chicken satay", "bulgogi", "peking duck", "grilled octopus", "carne asada",
    "tonkatsu pork", "extra crispy tonkatsu", "fish and chips", "falafel",
    "korean fried chicken", "peruvian ceviche", "caesar salad", "som tum", "gazpacho",
    "margherita pizza", "banh mi", "shakshuka", "apple pie", "tiramisu",
    "chocolate mousse", "creme brulee", "hainanese chicken rice", "risotto alla milanese",
    "chicken biryani", "laksa", "sarawak laksa", "blanquette de veau", "mapo tofu",
    "khinkali", "kartopilis khinkali", "samosa", "philly cheesesteak", "chicken kiev",
    "ukrainian varenyky", "kyiv cake", "schweinshaxe", "obatzda", "bavarian pretzels",
    "currywurst", "konigsberger klopse", "labskaus", "kasespatzle", "flammkuchen",
    "black forest cake", "baja fish tacos", "tacos al pastor", "pozole rojo",
    "cochinita pibil", "chiles en nogada", "oaxacan mole negro", "lohikeitto",
    "kalakukko", "pulla", "karjalan piirakka karelian pie with egg butter",
    "karjalan piirakka (karelian pie)",
    "finnish onion pie", "ratatouille provencale", "cassoulet", "coq au vin",
    "tarte tatin", "beef stroganoff", "st. petersburg beef stroganoff", "shepherd's pie",
    "swedish meatballs", "quebecois poutine", "spanakopita", "walnut baklava",
    "lobster neva", "mussels dijon", "calamari roast", "pork vindaloo",
    "chicken and andouille gumbo", "new orleans creole gumbo", "shrimp and grits",
    "charleston shrimp and grits", "san francisco sourdough clam chowder",
    "san francisco cioppino", "buffalo chicken wings", "florida key lime pie",
    "waldorf salad", "roti canai", "chicken katsu curry", "poulet dijon",
    "creamy tuscan chicken", "pumpkin seed chicken mole", "hokkien pork noodle soup",
    "dombe noodles dombe meat", "chinese dim sum chive buns", "ligurian potato and mint ravioli",
    "spicy chicken bulgogi", "chicken karahi keema", "luosifen", "bicol express",
    "damper", "bhindi kadhi", "chicken sukka", "white cut chicken", "nyonya chap chye",
    "osaka okonomiyaki", "beef rouladen", "baked maultaschen", "rhineland sauerbraten with altbier",
    "cedar plank pacific salmon", "jalisco birria de res", "chilaquiles verdes", "tlayuda oaxaquena",
    "takoyaki", "oyakodon", "zaru soba", "hokkaido soup curry", "yakitori",
}


def fold_ascii(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return (
        s.lower()
        .replace("ı", "i").replace("ł", "l").replace("ø", "o")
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
        def take_bytes(sz: int) -> bytes:
            nonlocal off
            b = raw[off : off + sz]
            off = pad4_len(off + sz)
            return b

        def take_arr(code: str, count: int, pad: bool = True) -> array.array:
            nonlocal off
            a = array.array(code)
            sz = count * a.itemsize
            a.frombytes(raw[off : off + sz])
            off = pad4_len(off + sz) if pad else off + sz
            return a

        # z_soul: int8 [n, d_soul] + float32 [n]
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
# 2. Taxonomy / Archetype / Veg / Base Hygiene Rules
# ===========================================================================

SAVORY_PIE_RE = re.compile(
    r"\b(piirakka|karelian\s*pie|karelian\s*past(?:y|ies)|kalakukko|lihapiirakka|pasteija|"
    r"onion\s*pie|spinach\s*pie|meat\s*pie|chicken\s*pie|beef\s*pie|pork\s*pie|fish\s*pie|"
    r"salmon\s*pie|cottage\s*pie|shepherd.?s?\s*pie|pot\s*pie|potpie|tourtiere|empanada|"
    r"borek|burek|khachapuri|pirozhki|pirog\b|knish|past(?:y|ies)|quiche|zwiebelkuchen|"
    r"spanakopita|tiropita|banitsa|gibanica|samosa|fatayer|sambusa|coulibiac|kulebyaka|"
    r"sausage\s*roll|cornish\s*pasty|beef\s*wellington|stromboli|calzone|bierock|runza|"
    r"hand\s*pie|pastel\s*de\s*(?:carne|pollo|choclo|papa)|cheese\s*pie|sauerkraut\s*pie|"
    r"potato\s*pie|tomato\s*pie|mushroom\s*pie|leek\s*pie|cabbage\s*pie|ossetian\s*cheese\s*pie|"
    r"khuushuur|elesh\s*meat|meat\s*and\s*potato\s*pies?|maultaschen|chebureki)\b",
    re.I,
)
SWEET_PIE_GUARD_RE = re.compile(
    r"\b(apple|cherry|berry|blueberry|strawberry|raspberry|blackberry|peach|pear|plum|"
    r"apricot|rhubarb|pumpkin|pecan|chocolate|lemon|lime|key\s*lime|coconut|banana|"
    r"custard|cream\s*pie|sugar\s*pie|sweet\s*potato\s*pie|mincemeat|caramel|butterscotch|"
    r"toffee|vanilla|meringue|egg\s*tart|cheesecake|ice\s*cream|dessert|salad|pasta|soup)\b",
    re.I,
)
SEAFOOD_RE = re.compile(
    r"\b(fish|salmon|tuna|cod|halibut|trout|bass|snapper|mackerel|sardine|herring|anchov|"
    r"catfish|tilapia|haddock|swordfish|eel|unagi|shrimp|prawn|crab|lobster|clam|mussel|"
    r"oyster|scallop|squid|calamari|octopus|crawfish|crayfish|seafood|pescado|poisson|ikan|"
    r"bacalao|bacalhau|mariscos|dashi|bonito|kalakukko|lohi|silakka|muikku|kaviar|caviar|"
    r"roe|mahi|monkfish|bream|turbot|sole|flounder|carp|pike|perch|mullet|pomfret|barramundi|"
    r"skate|cuttlefish|cockle|whelk|abalone|conch|urchin|langoustine|scampi|gambas|camaron|"
    r"crevette|vongole|cozze|moules|pulpo|polpo|ika|ebi|tako|saba|maguro|burbot|ceviche|"
    r"paella|bouillabaisse|cioppino|gumbo|chowder|laksa|sushi|sashimi|poke|kedgeree|brandade|"
    r"taramasalata|takoyaki|okonomiyaki|gravlax|lox|kipper|pollock|whiting|hake|smelt|sprat|"
    r"gurnard|dorade|branzino|wahoo|grouper|walleye|kingfish|milkfish|bangus|conger|loach|"
    r"fish\s*sauce|shrimp\s*paste|belacan|oyster\s*sauce|matjes|fisch)\b",
    re.I,
)
LEGUME_RE = re.compile(
    r"\b(bean|lentil|chickpea|garbanzo|dal|daal|dhal|chana|rajma|moong|mung|urad|masoor|"
    r"toor|arhar|pea\b|peas|split\s*pea|black[- ]?eyed|fava|broad\s*bean|cannellini|"
    r"kidney\s*bean|pinto|navy\s*bean|black\s*bean|edamame|soybean|lupin|cowpea|feijoada|"
    r"cassoulet|frijol|habichuela|alubia|lenteja|ful\s*medames|falafel|hummus|chole|sambar|"
    r"rasam|lobio|fasol|tofu|tempeh|miso|natto|peanut|groundnut|besan|gram\s*flour|hernekeitto)\b",
    re.I,
)
SWEET_DESSERT_MISLABEL_RE = re.compile(
    r"\b(pulla|korvapuusti|kek\s+pandan|puding\s+sagu|jackfruit\s+sago\s+dessert|"
    r"agar[- ]?agar\s+santan|bika\s+ambon|nyonya\s+pulut\s+inti|kuih\s+(?:lapis|seri|ketayap|ondeh|talam|koci)|"
    r"puff\s*puff|vispipuuro|rote\s+grutze|franzbrotchen|stollen|kyiv\s+cake)\b",
    re.I,
)
MEAT_POULTRY_RE = re.compile(r"\b(chicken|turkey|duck|goose|quail|pheasant|poulet|pollo|ayam|tori|murgh|pato|canard|ente|wing|wings|drumstick|thigh)\b", re.I)
MEAT_PORK_RE = re.compile(r"\b(pork|bacon|ham|prosciutto|pancetta|guanciale|chorizo|salami|pepperoni|sausage|bratwurst|currywurst|weisswurst|knockwurst|bockwurst|mettwurst|blutwurst|leberwurst|wurst|frankfurter|wiener|hot\s*dog|kielbasa|andouille|carnitas|char\s*siu|tonkatsu|chashu|porchetta|lechon|al\s*pastor|schwein|eisbein|kassler|speck|jamon|lard|babi|baboy|spare\s*ribs)\b", re.I)
MEAT_RED_RE = re.compile(r"\b(beef|veal|lamb|mutton|goat(?!\s*cheese)|venison|reindeer|elk|boar|rabbit|brisket|oxtail|short\s*ribs?|ribs|steak|ribeye|sirloin|boeuf|manzo|rind|gyu|bulgogi|galbi|kalbi|stroganoff|rendang|sauerbraten|rouladen|cheesesteak|carne\s+asada|gosht|kleftiko|moussaka|kibbeh|khuushuur|poronkaristys|meatball|meatloaf|meat\b|kebab|shawarma|gyros|doner|pastrami|corned\s*beef|schnitzel|klopse|labskaus|haggis|tripe|liver|tongue|shank|chops?)\b", re.I)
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
# 3. Dish-Family Bloat Detection & Recipe-Blog Junk Filtering
# ===========================================================================

JUNK_BLOG_VARIANT_RE = re.compile(
    r"\b(deconstructed|reduced\s*fat|low\s*fat|low\s*carb|keto|skinny|weight\s*watchers|"
    r"guilt[- ]?free|healthy\s+makeover|slow\s*cooker|crock\s*pot|crockpot|instant\s*pot|"
    r"air\s*fryer|dump\s+cake|copycat|ikea\s+swedish|restaurant\s+beer\s+cheese|"
    r"burrito\s+muffin|bologna\s+burrito|tuna\s+poutine|mussel\s+baklava|"
    r"matcha\s*&\s*mozzarella\s+stuffed\s+zucchini|santa\s*fe\s+chicken\s+kiev|"
    r"caviar\s+chicken\s+kiev|triple\s+cremes?\s+chicken\s+kiev|chicken\s+kiev\s+roll[- ]?ups|"
    r"moose\s+steak\s+sauerbraten|salisbury\s+sauerbraten|sauerbraten\s+meat\s*loaf|"
    r"fish\s+and\s+chips\s+shepherd|barbecue\s+shepherd|old\s+amish\s+borscht|"
    r"chilled\s+orange\s+borscht|borsh,\s*borsch,\s*or\s+borshch|"
    r"bavarian\s+style\s+cube\s+steak|bread\s+pudding\s+carbonara|"
    r"big\s+ole\s+tex[- ]?mex\s+burrito\s+omelet|rolled\s+omelet\s+burrito|"
    r"r\.?'?s\s+beef\s+stroganoff|family\s+style\s+shepherd\s+s\s+pie|"
    r"beetroot\s+borscht\s+ingrid|somma\s+or\s+krut\s+borscht)\b",
    re.I,
)

# Canonical dish family stems -> max variants kept per country
FAMILY_CAPS: list[tuple[str, re.Pattern, int]] = [
    ("chicken_kiev", re.compile(r"\bchicken\s+kiev\b", re.I), 1),
    ("borscht", re.compile(r"\bborsch(?:t|ch)?\b|\bborsh(?:ch)?\b", re.I), 3),
    ("fish_taco", re.compile(r"\bfish\s+tacos?\b", re.I), 2),
    ("sauerbraten", re.compile(r"\bsauerbraten\b", re.I), 2),
    ("stroganoff", re.compile(r"\bstroganoff\b", re.I), 2),
    ("ratatouille", re.compile(r"\bratatouille\b", re.I), 2),
    ("cassoulet", re.compile(r"\bcassoulet\b", re.I), 2),
    ("tarte_tatin", re.compile(r"\btarte\s+tatin\b", re.I), 2),
    ("tiramisu", re.compile(r"\btiramisu\b", re.I), 2),
    ("cheesesteak", re.compile(r"\bcheesesteak\b|\bcheese\s+steak\b", re.I), 2),
    ("waldorf_salad", re.compile(r"\bwaldorf\s+salad\b", re.I), 2),
    ("chopped_salad", re.compile(r"\bchopped\s+salad\b", re.I), 2),
    ("key_lime_pie", re.compile(r"\bkey\s+lime\s+pie\b", re.I), 2),
    ("buffalo_wings", re.compile(r"\bbuffalo\s+(?:chicken\s+)?wings\b", re.I), 2),
    ("poutine", re.compile(r"\bpoutine\b", re.I), 3),
    ("baklava", re.compile(r"\bbaklava\b", re.I), 3),
    ("spanakopita", re.compile(r"\bspanakopita\b", re.I), 2),
    ("shepherds_pie", re.compile(r"\bshepherd.?s?\s+pie\b", re.I), 2),
    ("shrimp_grits", re.compile(r"\bshrimp\s+(?:and|&)\s+grits\b", re.I), 2),
    ("clam_chowder", re.compile(r"\bclam\s+chowder\b", re.I), 3),
    ("papaya_salad", re.compile(r"\bpapaya\s+salad\b|\bsom\s+t[au]m\b", re.I), 3),
    ("collard_greens", re.compile(r"\bcollard\s+greens\b", re.I), 2),
    ("swedish_meatballs", re.compile(r"\bswedish\s+meatballs?\b", re.I), 2),
    ("coq_au_vin", re.compile(r"\bcoq\s+au\s+vin\b", re.I), 2),
    ("wild_rice_soup", re.compile(r"\bwild\s+rice\s+soup\b", re.I), 2),
    ("cioppino", re.compile(r"\bcioppino\b", re.I), 2),
    ("french_onion_soup", re.compile(r"\bfrench\s+onion\s+soup\b", re.I), 2),
    ("boeuf_bourguignon", re.compile(r"\b(?:beef|boeuf)\s+bourguignon\b", re.I), 2),
    ("bavarian_cream", re.compile(r"\bbavarian\s+cream\b", re.I), 2),
    ("bavarian_pretzel", re.compile(r"\b(?:bavarian\s+)?pretzels?(?:\s+rolls?)?\b", re.I), 3),
    ("rouladen", re.compile(r"\brouladen\b", re.I), 2),
    ("spatzle", re.compile(r"\bspatzle\b|\bspaetzle\b", re.I), 3),
    ("schnitzel", re.compile(r"\bschnitzel\b", re.I), 3),
    ("pork_roast_bav", re.compile(r"\b(?:bavarian\s+pork|schweinebraten)\b", re.I), 3),
    ("biryani", re.compile(r"\bbiryani\b", re.I), 6),
    ("paella", re.compile(r"\bpaella\b", re.I), 4),
    ("pierogi", re.compile(r"\bpierogi\b", re.I), 4),
    ("vindaloo", re.compile(r"\bvindaloo\b", re.I), 4),
    ("gumbo", re.compile(r"\bgumbo\b", re.I), 4),
    ("risotto", re.compile(r"\brisotto\b", re.I), 5),
    ("ramen", re.compile(r"\bramen\b", re.I), 5),
    ("feijoada", re.compile(r"\bfeijoada\b", re.I), 3),
    ("bulgogi", re.compile(r"\bbulgogi\b", re.I), 4),
    ("tandoori_chicken", re.compile(r"\btandoori\s+chicken\b", re.I), 3),
    ("pozole", re.compile(r"\bpozole\b|\bposole\b", re.I), 4),
    ("chilaquiles", re.compile(r"\bchilaquiles\b", re.I), 4),
    ("birria", re.compile(r"\bbirria\b", re.I), 4),
    ("carnitas", re.compile(r"\bcarnitas\b", re.I), 4),
    ("tacos_al_pastor", re.compile(r"\btacos?\s+al\s+pastor\b", re.I), 3),
    ("aguachile", re.compile(r"\baguachile\b", re.I), 4),
    ("yakitori", re.compile(r"\byakitori\b", re.I), 4),
    ("okonomiyaki", re.compile(r"\bokonomiyaki\b", re.I), 3),
    ("tonkatsu", re.compile(r"\btonkatsu\b", re.I), 3),
    ("jambalaya", re.compile(r"\bjambalaya\b", re.I), 3),
    ("cedar_plank_salmon", re.compile(r"\bcedar\s+plank\b", re.I), 2),
    ("texas_brisket", re.compile(r"\bbrisket\b", re.I), 4),
    ("butter_chicken", re.compile(r"\bbutter\s+chicken\b", re.I), 3),
    ("tikka_masala", re.compile(r"\btikka\s+masala\b", re.I), 4),
    ("goulash", re.compile(r"\bgoulash\b|\bgulyas\b", re.I), 4),
    ("shakshuka", re.compile(r"\bshaksh[ou]+ka\b", re.I), 3),
    ("moussaka", re.compile(r"\bmoussaka\b", re.I), 3),
    ("lasagna", re.compile(r"\blasagn[ae]\b", re.I), 4),
    ("carbonara", re.compile(r"\bcarbonara\b", re.I), 3),
    ("bibimbap", re.compile(r"\bbibimbap\b", re.I), 4),
    ("pad_thai", re.compile(r"\bpad\s+thai\b", re.I), 3),
    ("pho_bo", re.compile(r"\bpho\b", re.I), 5),
    ("empanada", re.compile(r"\bempanadas?\b", re.I), 5),
    ("samosa", re.compile(r"\bsamosas?\b", re.I), 4),
    ("ceviche", re.compile(r"\bceviche\b|\bcebiche\b", re.I), 5),
    ("wet_burrito", re.compile(r"\bwet\s+burrito\b", re.I), 2),
    ("green_chile_stew", re.compile(r"\bgreen\s+chile\b", re.I), 5),
]

MASHUP_MODIFIER_RE = re.compile(
    r"\b(soup|salad|sandwich|burger|pizza|dip|bites|roll[- ]?ups|muffin|cupcakes?|"
    r"omelet|bake|casserole|skillet|bowl|stromboli|nachos|fries|sliders|waffles?|"
    r"mini|deconstructed|inspired|style|reduced\s*fat|vegetarian\s+wet|with\s+fries)\b",
    re.I,
)
STOP_HEAD_WORDS = {
    "with", "and", "in", "the", "of", "a", "an", "style", "recipe", "easy", "best",
    "classic", "traditional", "authentic", "homemade", "quick", "simple", "spicy",
    "sweet", "creamy", "crispy", "baked", "fried", "grilled", "roasted", "fresh",
    "hot", "cold", "warm", "mini", "old", "new", "german", "bavarian", "ukrainian",
    "finnish", "mexican", "indian", "italian", "french", "chinese", "japanese",
    "american", "southern", "thai", "korean", "turkish", "greek", "spanish",
    "polish", "russian", "original", "real", "perfect", "ultimate", "super",
}


def get_family_key(cid: str, name_fold: str) -> tuple[str | None, int]:
    for stem, rx, cap in FAMILY_CAPS:
        if rx.search(name_fold):
            return (f"{cid}::{stem}", cap)
    # Generic head-bigram fallback to catch any other 5+ clone clusters
    words = [w for w in re.findall(r"[a-z]+", name_fold) if w not in STOP_HEAD_WORDS and len(w) > 2]
    if len(words) >= 2:
        bg = " ".join(words[-2:])
        # Avoid collapsing generic broad words like "chicken curry" or "pork stew" too aggressively
        if bg not in {
            "chicken curry", "beef curry", "lamb curry", "fish curry", "pork curry",
            "vegetable curry", "chicken soup", "beef soup", "noodle soup", "fried rice",
            "rice pudding", "apple cake", "chocolate cake", "cheese cake", "potato salad",
            "fruit salad", "green salad", "pork chops", "roast chicken", "grilled chicken",
            "fried chicken", "beef stew", "lamb stew", "pork stew", "fish stew",
            "chicken wings", "spring rolls", "egg rolls", "meat balls",
        }:
            return (f"{cid}::BG:{bg}", 4)
    return (None, 999)


def canonical_dish_score(
    idx: int,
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
        sc += 500.0
    if is_featured:
        sc += 120.0
    sc += quality * 1.4
    sc += (reg_spec / 255.0) * 28.0
    sc += (ctx0 / 255.0) * 32.0
    wc = len(re.findall(r"[a-z0-9]+", name_fold))
    if wc <= 2:
        sc += 18.0
    elif wc == 3:
        sc += 13.0
    elif wc == 4:
        sc += 6.0
    else:
        sc -= min(28.0, (wc - 4) * 5.0)
    if MASHUP_MODIFIER_RE.search(name_fold):
        # Penalize derivative mashups like "Ratatouille Sandwich" unless the dish itself is naturally a soup/salad
        if not is_protected:
            sc -= 14.0
    if re.search(r"['’]s\b|\bstyle\b|\bwith\b|\band\b|\bfrom\b", name_fold):
        sc -= 4.5
    if re.search(r"\b(bavarian|oktoberfest|octoberfest)\b", name_fold):
        # Don't let "Bavarian X" dominate all of Germany over diverse regional classics
        sc -= 6.0
    if n_ings >= 5:
        sc += 3.0
    return sc


# ===========================================================================
# 4. Curated Missing Staples Backfill Definitions
# ===========================================================================
# Format indices: 0:Curry 1:Soup 2:Noodle/Pasta 3:Rice 4:Taco/Wrap 5:Flatbread
#   6:Dumpling/Filled 7:Charred 8:Crisp/Fried 9:Wok 10:Braise/Roast 11:Salad
#   12:Dip 13:Egg/Skillet 14:Baked/Gratin 15:Pastry/Sweet
# Base indices: 0:Poultry 1:Beef/Lamb 2:Pork 3:Seafood 4:Tofu/Cheese 5:Plant 6:Grain 7:Sweet
# Craft lanes: 0:fresh 1:skillet 2:charred 3:crisp 4:brothy 5:baked 6:simmer
# Courses: 0:Savory Main 1:Bowl & Soup 2:Fresh & Small Plate 3:Sweet & Bakery
# Archetypes: 0:dumpling 1:noodle_soup 2:stir_fry_noodle 3:dry_pasta 4:rich_curry_stew
#   5:clear_soup_broth 6:rice_pilaf_biryani 7:grilled_skewer_bbq 8:roasted_meat_poultry
#   9:fried_crispy_cutlet 10:flatbread_pizza 11:stuffed_pastry_pie 12:raw_cured_ceviche
#   13:fresh_salad_slaw 14:dip_mezze_spread 15:porridge_congee 16:braised_legume_dal
#   17:seafood_stew_roast 18:egg_savory_pancake 19:taco_wrap_roll 20:sweet_cake_tart
#   21:sweet_fried_pastry 22:chilled_custard_pudding 23:cookie_confection

CURATED_STAPLES = [
    # --- USA & Mexico: everyday bean burritos & regional American classics ---
    {
        "name": "Bean and Cheese Burrito",
        "cid": "us",
        "fmt": 4, "base": 5, "mins": 18, "veg": 1, "course": 0, "lane": 1,
        "arch": 19, "cat": 7, "lineage": 22, "carrier": (1 << 5),
        "flav": [0.70, 0.24, 0.20, 0.72, 0.34, 0.14],
        "blurb": "Warm flour tortilla wrapped tight around creamy refried pinto beans and melted cheddar.",
        "ings": ["flour tortilla", "pinto bean", "cheddar", "cumin", "garlic", "onion", "jalapeno", "lime"],
        "techs": [0, 18, 3],
        "prot": (1 << 9) | (1 << 10), "meat": 0,
        "spice": (1 << 2) | (1 << 6), "veg_m": (1 << 11),
        "ctx_boost": {0: 0.85, 2: 0.78, 3: 0.90, 6: 0.72, 13: 0.92, 15: 0.85},
    },
    {
        "name": "Bean Burrito",
        "cid": "mx",
        "fmt": 4, "base": 5, "mins": 20, "veg": 1, "course": 0, "lane": 1,
        "arch": 19, "cat": 7, "lineage": 22, "carrier": (1 << 5),
        "flav": [0.64, 0.32, 0.24, 0.74, 0.40, 0.12],
        "blurb": "Northern Mexican flour tortilla filled with savory stewed frijoles, melted queso, and salsa.",
        "ings": ["flour tortilla", "pinto bean", "queso fresco", "cumin", "garlic", "onion", "tomato", "jalapeno", "cilantro"],
        "techs": [0, 18, 3],
        "prot": (1 << 9) | (1 << 10), "meat": 0,
        "spice": (1 << 0) | (1 << 2), "veg_m": (1 << 2),
        "ctx_boost": {0: 0.82, 2: 0.84, 3: 0.90, 6: 0.74, 13: 0.92, 15: 0.88},
    },
    {
        "name": "Texas Smoked Brisket",
        "cid": "us",
        "fmt": 7, "base": 1, "mins": 300, "veg": 0, "course": 0, "lane": 2,
        "arch": 7, "cat": 9, "lineage": 4, "carrier": (1 << 7),
        "flav": [0.78, 0.24, 0.14, 0.94, 0.48, 0.18],
        "blurb": "Post-oak smoked beef brisket crusted in coarse black pepper with a tender, juicy slice.",
        "ings": ["beef brisket", "black pepper", "garlic", "paprika", "brown sugar", "onion"],
        "techs": [19, 4, 23],
        "prot": (1 << 2), "meat": (1 << 4),
        "spice": (1 << 8), "veg_m": 0,
        "ctx_boost": {0: 0.92, 1: 0.75, 6: 0.80, 10: 0.92, 11: 0.88},
    },
    {
        "name": "Biscuits and Gravy",
        "cid": "us",
        "fmt": 14, "base": 2, "mins": 30, "veg": 0, "course": 0, "lane": 5,
        "arch": 10, "cat": 6, "lineage": 25, "carrier": (1 << 4),
        "flav": [0.88, 0.18, 0.08, 0.82, 0.30, 0.18],
        "blurb": "Flaky Southern buttermilk biscuits smothered in creamy cracked-pepper pork sausage gravy.",
        "ings": ["buttermilk", "butter", "flour", "pork sausage", "milk", "black pepper", "sage"],
        "techs": [5, 0, 3],
        "prot": (1 << 4), "meat": (1 << 8),
        "spice": (1 << 6), "veg_m": 0,
        "ctx_boost": {0: 0.86, 3: 0.86, 4: 0.96, 6: 0.88, 15: 0.86},
    },
    {
        "name": "Seattle Teriyaki Chicken",
        "cid": "us",
        "fmt": 7, "base": 0, "mins": 25, "veg": 0, "course": 0, "lane": 2,
        "arch": 7, "cat": 9, "lineage": 2, "carrier": (1 << 7),
        "flav": [0.52, 0.12, 0.26, 0.82, 0.56, 0.62],
        "blurb": "Pacific Northwest char-grilled chicken thighs lacquered in glossy ginger-garlic soy glaze over rice.",
        "ings": ["chicken thigh", "soy sauce", "mirin", "ginger", "garlic", "brown sugar", "sesame oil", "scallion", "rice"],
        "techs": [6, 12, 14],
        "prot": (1 << 0), "meat": (1 << 0),
        "spice": (1 << 4) | (1 << 5) | (1 << 9), "veg_m": 0,
        "ctx_boost": {0: 0.78, 2: 0.82, 3: 0.88, 16: 0.82},
    },
    {
        "name": "Elote Mexican Street Corn",
        "cid": "mx",
        "fmt": 7, "base": 5, "mins": 18, "veg": 1, "course": 2, "lane": 2,
        "arch": 14, "cat": 13, "lineage": 45, "carrier": (1 << 7),
        "flav": [0.68, 0.44, 0.56, 0.66, 0.44, 0.42],
        "blurb": "Char-grilled sweet corn slathered in lime crema, crumbly cotija cheese, and smoky chile powder.",
        "ings": ["corn", "mayonnaise", "cotija cheese", "lime", "chili powder", "cilantro", "butter"],
        "techs": [6, 19],
        "prot": (1 << 10), "meat": 0,
        "spice": (1 << 0) | (1 << 6) | (1 << 7) | (1 << 8), "veg_m": (1 << 7),
        "ctx_boost": {0: 0.88, 2: 0.96, 13: 0.94, 17: 0.72},
    },
    # --- Finland: iconic savory stuffed pastries & Nordic staples ---
    {
        "name": "Lihapiirakka",
        "cid": "fi",
        "fmt": 6, "base": 1, "mins": 35, "veg": 0, "course": 0, "lane": 3,
        "arch": 11, "cat": 2, "lineage": 21, "carrier": (1 << 6) | (1 << 8),
        "flav": [0.68, 0.14, 0.12, 0.82, 0.34, 0.18],
        "blurb": "Golden Finnish fried yeast-dough hand pie stuffed with savory spiced minced beef and rice.",
        "ings": ["flour", "ground beef", "rice", "onion", "egg", "butter", "milk", "allspice", "black pepper"],
        "techs": [7, 18, 3],
        "prot": (1 << 2) | (1 << 7), "meat": (1 << 4),
        "spice": (1 << 1), "veg_m": 0,
        "ctx_boost": {0: 0.88, 2: 0.92, 6: 0.78, 13: 0.95, 15: 0.86, 19: 0.80},
    },
    {
        "name": "Jauhelihapasteija",
        "cid": "fi",
        "fmt": 6, "base": 1, "mins": 35, "veg": 0, "course": 0, "lane": 5,
        "arch": 11, "cat": 2, "lineage": 25, "carrier": (1 << 6),
        "flav": [0.72, 0.10, 0.12, 0.78, 0.30, 0.16],
        "blurb": "Flaky Finnish baked puff-pastry turnovers filled with seasoned minced meat, rice, and onion.",
        "ings": ["puff pastry", "ground beef", "rice", "onion", "egg", "butter", "allspice", "black pepper"],
        "techs": [5, 18],
        "prot": (1 << 2) | (1 << 7), "meat": (1 << 4),
        "spice": (1 << 1), "veg_m": 0,
        "ctx_boost": {0: 0.78, 1: 0.72, 3: 0.82, 13: 0.88, 19: 0.78},
    },
    {
        "name": "Poronkaristys Sauteed Reindeer",
        "cid": "fi",
        "fmt": 10, "base": 1, "mins": 50, "veg": 0, "course": 0, "lane": 6,
        "arch": 8, "cat": 5, "lineage": 4, "carrier": (1 << 3),
        "flav": [0.70, 0.08, 0.24, 0.88, 0.36, 0.20],
        "blurb": "Lapland thinly shaved reindeer braised in butter and beer, served with mashed potatoes and lingonberries.",
        "ings": ["venison", "butter", "beer", "potato", "black pepper", "onion", "cream", "cranberry"],
        "techs": [1, 3, 0],
        "prot": (1 << 2), "meat": (1 << 10),
        "spice": (1 << 6), "veg_m": (1 << 0),
        "ctx_boost": {0: 0.94, 1: 0.78, 6: 0.92, 11: 0.92},
    },
    {
        "name": "Hernekeitto Finnish Split Pea Soup",
        "cid": "fi",
        "fmt": 1, "base": 2, "mins": 120, "veg": 0, "course": 1, "lane": 6,
        "arch": 16, "cat": 4, "lineage": 27, "carrier": (1 << 2) | (1 << 3),
        "flav": [0.64, 0.14, 0.16, 0.84, 0.36, 0.14],
        "blurb": "Hearty Finnish Thursday split pea soup slow-simmered with smoked ham, onion, marjoram, and mustard.",
        "ings": ["split pea", "ham", "onion", "carrot", "marjoram", "mustard", "black pepper"],
        "techs": [23, 0],
        "prot": (1 << 4) | (1 << 9), "meat": (1 << 8),
        "spice": (1 << 3) | (1 << 8), "veg_m": (1 << 9),
        "ctx_boost": {0: 0.90, 3: 0.90, 6: 0.94, 11: 0.90, 15: 0.88},
    },
    {
        "name": "Makaronilaatikko Finnish Macaroni Casserole",
        "cid": "fi",
        "fmt": 14, "base": 1, "mins": 50, "veg": 0, "course": 0, "lane": 5,
        "arch": 3, "cat": 1, "lineage": 12, "carrier": (1 << 1),
        "flav": [0.72, 0.08, 0.10, 0.80, 0.24, 0.16],
        "blurb": "Beloved Finnish everyday oven casserole of macaroni, browned beef, onion, and savory egg-milk custard.",
        "ings": ["macaroni", "ground beef", "egg", "milk", "onion", "butter", "black pepper", "nutmeg"],
        "techs": [5, 10, 3],
        "prot": (1 << 2) | (1 << 7), "meat": (1 << 4),
        "spice": (1 << 6), "veg_m": 0,
        "ctx_boost": {0: 0.86, 3: 0.96, 6: 0.88, 15: 0.84},
    },
    # --- Ukraine: authentic everyday & regional Ukrainian classics ---
    {
        "name": "Ukrainian Holubtsi",
        "cid": "ua",
        "fmt": 6, "base": 2, "mins": 85, "veg": 0, "course": 0, "lane": 6,
        "arch": 0, "cat": 2, "lineage": 26, "carrier": (1 << 6) | (1 << 3),
        "flav": [0.64, 0.12, 0.34, 0.82, 0.42, 0.22],
        "blurb": "Tender steamed cabbage leaves rolled around pork and rice, slowly braised in tangy tomato-sour cream sauce.",
        "ings": ["cabbage", "ground pork", "rice", "tomato", "onion", "carrot", "sour cream", "dill", "garlic"],
        "techs": [1, 18, 0],
        "prot": (1 << 4), "meat": (1 << 8),
        "spice": (1 << 3) | (1 << 6), "veg_m": (1 << 2) | (1 << 4),
        "ctx_boost": {0: 0.94, 1: 0.85, 3: 0.88, 6: 0.90, 10: 0.86, 11: 0.92},
    },
    {
        "name": "Ukrainian Deruny",
        "cid": "ua",
        "fmt": 8, "base": 5, "mins": 25, "veg": 1, "course": 0, "lane": 3,
        "arch": 9, "cat": 8, "lineage": 24, "carrier": (1 << 4) | (1 << 8),
        "flav": [0.64, 0.08, 0.16, 0.78, 0.30, 0.14],
        "blurb": "Lacy golden-crisp grated potato pancakes pan-fried with onion and served hot with cool sour cream.",
        "ings": ["potato", "onion", "egg", "flour", "sour cream", "garlic", "dill", "black pepper"],
        "techs": [7, 3],
        "prot": (1 << 7), "meat": 0,
        "spice": (1 << 3) | (1 << 6), "veg_m": (1 << 0),
        "ctx_boost": {0: 0.94, 3: 0.92, 6: 0.86, 11: 0.90, 15: 0.90, 19: 0.86},
    },
    {
        "name": "Carpathian Banosh",
        "cid": "ua",
        "fmt": 10, "base": 4, "mins": 30, "veg": 0, "course": 0, "lane": 6,
        "arch": 15, "cat": 3, "lineage": 19, "carrier": (1 << 0),
        "flav": [0.88, 0.08, 0.22, 0.84, 0.34, 0.14],
        "blurb": "Hutsul velvety cornmeal cooked in rich sour cream and crowned with salty sheep bryndza, mushrooms, and crisp pork cracklings.",
        "ings": ["cornmeal", "sour cream", "feta", "bacon", "mushroom", "butter", "onion"],
        "techs": [0, 3],
        "prot": (1 << 4) | (1 << 10), "meat": (1 << 8),
        "spice": (1 << 6) | (1 << 8), "veg_m": (1 << 5) | (1 << 7),
        "ctx_boost": {0: 0.92, 6: 0.94, 11: 0.92, 15: 0.88},
    },
    {
        "name": "Ukrainian Syrnyky",
        "cid": "ua",
        "fmt": 15, "base": 7, "mins": 20, "veg": 1, "course": 3, "lane": 1,
        "arch": 20, "cat": 14, "lineage": 41, "carrier": (1 << 4),
        "flav": [0.74, 0.02, 0.22, 0.28, 0.42, 0.72],
        "blurb": "Plump golden pan-seared farmer's cheese pancakes scented with vanilla and served with sour cream and berry jam.",
        "ings": ["ricotta", "egg", "flour", "sugar", "vanilla", "butter", "sour cream", "raisin"],
        "techs": [3, 7],
        "prot": (1 << 7) | (1 << 10), "meat": 0,
        "spice": (1 << 6), "veg_m": 0, "dessert": (1 << 8) | (1 << 13),
        "ctx_boost": {0: 0.92, 3: 0.92, 4: 0.96, 5: 0.80, 11: 0.88},
    },
    {
        "name": "Ukrainian Kholodets",
        "cid": "ua",
        "fmt": 12, "base": 2, "mins": 240, "veg": 0, "course": 2, "lane": 6,
        "arch": 14, "cat": 13, "lineage": 44, "carrier": (1 << 2),
        "flav": [0.62, 0.18, 0.22, 0.90, 0.46, 0.08],
        "blurb": "Festive chilled savory pork-and-garlic broth aspic studded with tender shredded meat and served with sharp horseradish.",
        "ings": ["pork", "garlic", "carrot", "onion", "bay leaf", "black pepper", "horseradish", "parsley"],
        "techs": [23, 0],
        "prot": (1 << 4), "meat": (1 << 8),
        "spice": (1 << 3), "veg_m": (1 << 9), "prep": 1,
        "ctx_boost": {0: 0.88, 1: 0.96, 9: 0.92, 10: 0.88, 11: 0.92},
    },
    {
        "name": "Transcarpathian Bogracz",
        "cid": "ua",
        "fmt": 0, "base": 1, "mins": 120, "veg": 0, "course": 1, "lane": 6,
        "arch": 4, "cat": 5, "lineage": 14, "carrier": (1 << 2) | (1 << 3),
        "flav": [0.72, 0.56, 0.28, 0.88, 0.64, 0.16],
        "blurb": "Smoky kettle-cooked Carpathian goulash soup of beef, smoked pork, sweet and hot paprika, potatoes, and csipetke dumplings.",
        "ings": ["beef", "bacon", "paprika", "potato", "bell pepper", "tomato", "onion", "garlic", "caraway"],
        "techs": [23, 1, 0],
        "prot": (1 << 2) | (1 << 4), "meat": (1 << 4) | (1 << 8),
        "spice": (1 << 0) | (1 << 2) | (1 << 8), "veg_m": (1 << 0) | (1 << 2) | (1 << 6),
        "ctx_boost": {0: 0.86, 6: 0.94, 10: 0.92, 11: 0.88},
    },
    {
        "name": "Ukrainian Kapusniak",
        "cid": "ua",
        "fmt": 1, "base": 2, "mins": 75, "veg": 0, "course": 1, "lane": 4,
        "arch": 5, "cat": 4, "lineage": 8, "carrier": (1 << 2),
        "flav": [0.54, 0.10, 0.64, 0.82, 0.40, 0.14],
        "blurb": "Tangy traditional Ukrainian sauerkraut and millet soup simmered with pork ribs, root vegetables, and fresh dill.",
        "ings": ["sauerkraut", "pork", "potato", "carrot", "onion", "garlic", "bay leaf", "dill", "sour cream"],
        "techs": [0, 23],
        "prot": (1 << 4), "meat": (1 << 8),
        "spice": (1 << 3) | (1 << 4) | (1 << 7), "veg_m": (1 << 0) | (1 << 4),
        "ctx_boost": {0: 0.88, 3: 0.86, 6: 0.94, 11: 0.90, 18: 0.82},
    },
    {
        "name": "Ukrainian Nalysnyky",
        "cid": "ua",
        "fmt": 5, "base": 4, "mins": 35, "veg": 1, "course": 3, "lane": 1,
        "arch": 20, "cat": 14, "lineage": 24, "carrier": (1 << 4) | (1 << 6),
        "flav": [0.74, 0.02, 0.16, 0.34, 0.36, 0.68],
        "blurb": "Paper-thin lacy Ukrainian crepes folded around sweetened farmer's cheese and baked warm in butter.",
        "ings": ["flour", "milk", "egg", "ricotta", "butter", "sugar", "vanilla", "sour cream"],
        "techs": [3, 18, 5],
        "prot": (1 << 7) | (1 << 10), "meat": 0,
        "spice": (1 << 6), "veg_m": 0, "dessert": (1 << 8) | (1 << 13),
        "ctx_boost": {0: 0.88, 1: 0.78, 3: 0.86, 4: 0.90, 11: 0.88},
    },
    {
        "name": "Ukrainian Okroshka",
        "cid": "ua",
        "fmt": 1, "base": 4, "mins": 20, "veg": 1, "course": 1, "lane": 0,
        "arch": 5, "cat": 4, "lineage": 15, "carrier": (1 << 2) | (1 << 9),
        "flav": [0.34, 0.12, 0.72, 0.62, 0.56, 0.14],
        "blurb": "Refreshing chilled summer soup of diced cucumber, radish, boiled potato, egg, and abundant dill in tangy kefir.",
        "ings": ["cucumber", "radish", "potato", "egg", "dill", "scallion", "yogurt", "sour cream", "mustard"],
        "techs": [17, 10],
        "prot": (1 << 7), "meat": 0,
        "spice": (1 << 3) | (1 << 7), "veg_m": (1 << 0) | (1 << 3), "prep": 1,
        "ctx_boost": {0: 0.86, 3: 0.86, 7: 0.96, 9: 0.96, 11: 0.86},
    },
    {
        "name": "Varenyky with Sour Cherries",
        "cid": "ua",
        "fmt": 6, "base": 7, "mins": 40, "veg": 1, "course": 3, "lane": 4,
        "arch": 0, "cat": 14, "lineage": 20, "carrier": (1 << 6),
        "flav": [0.46, 0.02, 0.66, 0.20, 0.36, 0.74],
        "blurb": "Silky boiled Ukrainian half-moon dumplings bursting with juicy tart cherries, tossed in butter and sour cream.",
        "ings": ["flour", "cherry", "sugar", "butter", "sour cream", "egg"],
        "techs": [10, 18],
        "prot": (1 << 7), "meat": 0,
        "spice": (1 << 7), "veg_m": (1 << 13), "dessert": (1 << 3) | (1 << 10),
        "ctx_boost": {0: 0.92, 3: 0.86, 5: 0.84, 8: 0.82, 11: 0.92},
    },
    # --- Germany: North, Berlin, Rhineland, Swabia, Franconia classics ---
    {
        "name": "Fischbrotchen",
        "cid": "de",
        "fmt": 4, "base": 3, "mins": 10, "veg": 0, "course": 2, "lane": 0,
        "arch": 19, "cat": 7, "lineage": 6, "carrier": (1 << 5),
        "flav": [0.42, 0.12, 0.64, 0.78, 0.36, 0.14],
        "blurb": "Northern German crusty bread roll packed with pickled Matjes herring, crisp raw onion rings, and dill remoulade.",
        "ings": ["herring", "bread", "onion", "pickle", "lettuce", "dill", "mayonnaise", "lemon"],
        "techs": [16, 17],
        "prot": (1 << 5), "meat": (1 << 15),
        "spice": (1 << 3) | (1 << 7), "veg_m": (1 << 3), "prep": 1,
        "ctx_boost": {0: 0.88, 2: 0.94, 7: 0.74, 11: 0.88, 13: 0.96},
    },
    {
        "name": "Grunkohl mit Pinkel",
        "cid": "de",
        "fmt": 10, "base": 2, "mins": 90, "veg": 0, "course": 0, "lane": 6,
        "arch": 4, "cat": 5, "lineage": 14, "carrier": (1 << 3),
        "flav": [0.72, 0.14, 0.18, 0.88, 0.36, 0.14],
        "blurb": "North German winter feast of slow-braised curly kale simmered with smoky oat-groat sausage, cured pork, and mustard.",
        "ings": ["kale", "smoked sausage", "bacon", "onion", "potato", "mustard", "black pepper", "oat"],
        "techs": [1, 23, 0],
        "prot": (1 << 4), "meat": (1 << 8),
        "spice": (1 << 8), "veg_m": (1 << 0) | (1 << 3),
        "ctx_boost": {0: 0.90, 1: 0.76, 6: 0.96, 8: 0.84, 11: 0.92, 15: 0.88},
    },
    {
        "name": "Zwiebelkuchen",
        "cid": "de",
        "fmt": 14, "base": 4, "mins": 60, "veg": 0, "course": 0, "lane": 5,
        "arch": 11, "cat": 2, "lineage": 25, "carrier": (1 << 6) | (1 << 4),
        "flav": [0.76, 0.08, 0.18, 0.82, 0.46, 0.28],
        "blurb": "Autumnal German savory onion pie baked with sweet caramelized onions, smoky speck, caraway seeds, and sour cream custard.",
        "ings": ["onion", "bacon", "sour cream", "egg", "flour", "caraway", "butter", "black pepper"],
        "techs": [5, 3],
        "prot": (1 << 4) | (1 << 7), "meat": (1 << 8),
        "spice": (1 << 2) | (1 << 6) | (1 << 8), "veg_m": 0,
        "ctx_boost": {0: 0.88, 6: 0.86, 8: 0.90, 11: 0.90},
    },
    {
        "name": "Eisbein mit Sauerkraut",
        "cid": "de",
        "fmt": 10, "base": 2, "mins": 150, "veg": 0, "course": 0, "lane": 6,
        "arch": 8, "cat": 5, "lineage": 4, "carrier": (1 << 3) | (1 << 7),
        "flav": [0.80, 0.08, 0.34, 0.90, 0.40, 0.10],
        "blurb": "Berlin classic of cured pork knuckle simmered fall-off-the-bone tender with juniper, bay leaf, tangy sauerkraut, and pea puree.",
        "ings": ["pork", "sauerkraut", "split pea", "onion", "bay leaf", "juniper berry", "black pepper", "potato"],
        "techs": [23, 1, 10],
        "prot": (1 << 4) | (1 << 9), "meat": (1 << 8),
        "spice": (1 << 4) | (1 << 7), "veg_m": (1 << 0) | (1 << 4),
        "ctx_boost": {0: 0.90, 6: 0.94, 10: 0.84, 11: 0.92, 15: 0.86},
    },
    {
        "name": "Himmel un Aad",
        "cid": "de",
        "fmt": 10, "base": 2, "mins": 40, "veg": 0, "course": 0, "lane": 1,
        "arch": 8, "cat": 9, "lineage": 19, "carrier": (1 << 7),
        "flav": [0.76, 0.08, 0.30, 0.82, 0.36, 0.42],
        "blurb": "Rhineland comfort plate pairing velvety potato-and-apple mash with crispy pan-fried blood sausage and golden fried onions.",
        "ings": ["potato", "apple", "sausage", "onion", "butter", "nutmeg", "black pepper", "bacon"],
        "techs": [3, 10, 0],
        "prot": (1 << 4), "meat": (1 << 8),
        "spice": (1 << 1), "veg_m": (1 << 0) | (1 << 13),
        "ctx_boost": {0: 0.86, 6: 0.92, 11: 0.92, 15: 0.90},
    },
    {
        "name": "Spargel mit Sauce Hollandaise",
        "cid": "de",
        "fmt": 10, "base": 5, "mins": 25, "veg": 1, "course": 0, "lane": 4,
        "arch": 14, "cat": 13, "lineage": 43, "carrier": (1 << 9),
        "flav": [0.80, 0.04, 0.34, 0.62, 0.30, 0.24],
        "blurb": "Prized German springtime white asparagus poached tender and draped in silky lemon-butter hollandaise with new potatoes.",
        "ings": ["asparagus", "butter", "egg", "lemon", "potato", "parsley", "white pepper"],
        "techs": [9, 11],
        "prot": (1 << 7), "meat": 0,
        "spice": (1 << 6) | (1 << 7), "veg_m": (1 << 0) | (1 << 10), "prep": 2,
        "ctx_boost": {0: 0.90, 8: 0.96, 11: 0.90},
    },
    {
        "name": "Berlin Doner Kebab",
        "cid": "de",
        "fmt": 4, "base": 1, "mins": 25, "veg": 0, "course": 0, "lane": 2,
        "arch": 19, "cat": 7, "lineage": 22, "carrier": (1 << 5) | (1 << 7),
        "flav": [0.66, 0.34, 0.46, 0.88, 0.68, 0.16],
        "blurb": "Crispy toasted flatbread stuffed with shaved vertical-spit roasted meat, red cabbage, tomato, herbs, and garlic yogurt sauce.",
        "ings": ["lamb", "beef", "flatbread", "yogurt", "garlic", "red cabbage", "tomato", "onion", "cumin", "oregano", "chili flake"],
        "techs": [4, 6, 18],
        "prot": (1 << 2) | (1 << 3), "meat": (1 << 4) | (1 << 6),
        "spice": (1 << 0) | (1 << 2) | (1 << 6), "veg_m": (1 << 2) | (1 << 4),
        "ctx_boost": {0: 0.92, 2: 0.98, 13: 0.98, 16: 0.95},
    },
    {
        "name": "Senfeier",
        "cid": "de",
        "fmt": 13, "base": 4, "mins": 25, "veg": 1, "course": 0, "lane": 6,
        "arch": 18, "cat": 12, "lineage": 30, "carrier": (1 << 3),
        "flav": [0.68, 0.22, 0.44, 0.72, 0.32, 0.18],
        "blurb": "East German weeknight staple of soft-boiled eggs bathed in tangy creamy mustard roux over boiled potatoes.",
        "ings": ["egg", "mustard", "potato", "butter", "flour", "milk", "lemon", "parsley"],
        "techs": [10, 0],
        "prot": (1 << 7), "meat": 0,
        "spice": (1 << 6) | (1 << 7), "veg_m": (1 << 0),
        "ctx_boost": {0: 0.84, 3: 0.94, 6: 0.86, 15: 0.90},
    },
    # --- Japan: iconic missing staples (incl. benchmark anchor Japanese Pork Gyoza!) ---
    {
        "name": "Japanese Pork Gyoza",
        "cid": "jp",
        "fmt": 6, "base": 2, "mins": 25, "veg": 0, "course": 0, "lane": 1,
        "arch": 0, "cat": 2, "lineage": 20, "carrier": (1 << 6),
        "flav": [0.54, 0.20, 0.28, 0.88, 0.62, 0.16],
        "blurb": "Delicate crescent dumplings filled with juicy minced pork, napa cabbage, garlic chives, and ginger, pan-seared crisp then steamed.",
        "ings": ["ground pork", "cabbage", "ginger", "garlic", "scallion", "soy sauce", "sesame oil", "rice vinegar", "flour"],
        "techs": [3, 8, 18],
        "prot": (1 << 4), "meat": (1 << 8),
        "spice": (1 << 4) | (1 << 5), "veg_m": (1 << 4),
        "ctx_boost": {0: 0.94, 2: 0.88, 3: 0.90, 17: 0.88, 19: 0.90},
    },
    {
        "name": "Nikuman",
        "cid": "jp",
        "fmt": 6, "base": 2, "mins": 40, "veg": 0, "course": 0, "lane": 4,
        "arch": 0, "cat": 2, "lineage": 20, "carrier": (1 << 6),
        "flav": [0.58, 0.08, 0.12, 0.84, 0.52, 0.26],
        "blurb": "Pillow-soft Japanese steamed wheat buns enclosing savory ginger-scented pork, shiitake mushroom, and onion filling.",
        "ings": ["ground pork", "flour", "shiitake mushroom", "onion", "ginger", "soy sauce", "sesame oil", "sugar"],
        "techs": [8, 18],
        "prot": (1 << 4), "meat": (1 << 8),
        "spice": (1 << 4) | (1 << 5), "veg_m": (1 << 5),
        "ctx_boost": {0: 0.86, 2: 0.92, 6: 0.88, 13: 0.94},
    },
    {
        "name": "Onigiri",
        "cid": "jp",
        "fmt": 3, "base": 3, "mins": 15, "veg": 0, "course": 2, "lane": 0,
        "arch": 6, "cat": 3, "lineage": 46, "carrier": (1 << 0),
        "flav": [0.28, 0.06, 0.24, 0.78, 0.34, 0.16],
        "blurb": "Hand-pressed triangle of warm short-grain Japanese rice tucked with salted salmon or umeboshi and wrapped in crisp nori.",
        "ings": ["rice", "salmon", "nori", "sesame seed", "soy sauce", "rice vinegar"],
        "techs": [8, 18],
        "prot": (1 << 5), "meat": (1 << 12),
        "spice": (1 << 4), "veg_m": 0,
        "ctx_boost": {0: 0.95, 2: 0.94, 3: 0.96, 13: 0.98},
    },
]


def synthesize_staple_row(
    spec: dict,
    cidx: int,
    country_climate: str,
    dishes: list,
    dbin: DishesBin,
    ing_to_id: dict[str, int],
) -> tuple[list, dict]:
    # Resolve ingredients
    ing_ids = []
    for raw_ing in spec["ings"]:
        k = raw_ing.lower()
        if k in ing_to_id:
            ing_ids.append(ing_to_id[k])
        else:
            # Fuzzy fallback on exact suffix/token
            for nm, iid in ing_to_id.items():
                if k in nm or nm in k:
                    ing_ids.append(iid)
                    break
    ing_ids = list(dict.fromkeys(ing_ids))
    ing_set = set(ing_ids)

    # Find top-8 donor dishes in existing bundle matching archetype/category + ingredients + country
    target_arch = spec["arch"]
    target_cat = spec["cat"]
    target_veg = spec["veg"]
    target_sweet = 1 if spec["course"] == 3 else 0
    scored_donors = []
    for i, d in enumerate(dishes):
        d_sweet = dbin.dish_flags[i] & 1
        if d_sweet != target_sweet:
            continue
        sc = 0.0
        if dbin.arch[i] == target_arch:
            sc += 4.0
        if dbin.cat[i] == target_cat:
            sc += 3.5
        if d[1] == cidx:
            sc += 1.6
        if d[5] == target_veg:
            sc += 1.0
        if d[10] == spec["lane"]:
            sc += 1.0
        sh = len(ing_set.intersection(d[7]))
        sc += sh * 1.15
        if sc >= 5.0:
            scored_donors.append((sc, i))

    scored_donors.sort(reverse=True)
    donors = scored_donors[:8] if scored_donors else [(1.0, 0)]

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

    flav_q = [max(0, min(255, int(round(x * 255.0)))) for x in spec["flav"]]
    cp = rebuild_craft_probs([10] * 7, spec["lane"])

    # Context vector (average donors then apply curated boosts)
    ctx_vec = [0.0] * 20
    for sc, di in donors:
        for j in range(20):
            ctx_vec[j] += sc * (dbin.ctx[di][j] / 255.0)
    ctx_q = [max(0, min(255, int(round((ctx_vec[j] / w_tot) * 255.0)))) for j in range(20)]
    for dim_i, val in spec.get("ctx_boost", {}).items():
        ctx_q[dim_i] = max(ctx_q[dim_i], int(round(val * 255.0)))
    if country_climate == "tropical":
        ctx_q[8] = 0

    fiery = spec["flav"][1]
    spice_lvl = 3 if fiery >= 0.55 else (2 if fiery >= 0.35 else (1 if fiery >= 0.16 else 0))
    prep = spec.get("prep", 0)
    is_cond = 0
    is_feat = 1
    d_flags = (target_sweet & 1) | ((is_cond & 1) << 1) | ((spice_lvl & 3) << 2) | ((prep & 7) << 4) | ((is_feat & 1) << 7)

    rec = [
        spec["name"],
        cidx,
        spec["fmt"],
        spec["base"],
        spec["mins"],
        spec["veg"],
        spec["blurb"],
        ing_ids,
        spec["techs"],
        spec["course"],
        spec["lane"],
    ]
    row = {
        "zs_row": zs_row,
        "zs_scale": zs_scale,
        "flav": flav_q,
        "arch": target_arch,
        "reg_spec": 225,
        "ctx": ctx_q,
        "lineage": spec.get("lineage", 255),
        "zc_row": zc_row,
        "zc_scale": zc_scale,
        "craft_probs": cp,
        "cook_cal": spec["mins"],
        "cat": target_cat,
        "subfmt": 0,
        "dish_flags": d_flags,
        "quality": 22,
        "meat_title": spec.get("meat", 0),
        "meat_all": spec.get("meat", 0),
        "hero_t_lo": 0,
        "hero_t_hi": 0,
        "hero_a_lo": 0,
        "hero_a_hi": 0,
        "prot_title": spec.get("prot", 0),
        "prot_all": spec.get("prot", 0),
        "carrier": spec.get("carrier", 0),
        "dessert": spec.get("dessert", 0),
        "spice_mask": spec.get("spice", 0),
        "veg_title": spec.get("veg_m", 0),
        "veg_all": spec.get("veg_m", 0),
    }
    return rec, row


# ===========================================================================
# 5. Diverse Country Ordering (Interleaves categories, regional cues & stems)
# ===========================================================================

REGIONAL_TAG_RES: dict[str, list[tuple[str, re.Pattern]]] = {
    "de": [
        ("bavaria", re.compile(r"\b(bavarian|bayrisch|munich|munchen|schweinshaxe|obatzda|oktoberfest|octoberfest|weisswurst|dampfnudel|brezel|pretzel)\b", re.I)),
        ("north", re.compile(r"\b(hamburg|labskaus|fischbrotchen|grunkohl|matjes|franzbrotchen|rote\s+grutze|bremen|nord|kiel|lubeck)\b", re.I)),
        ("berlin_east", re.compile(r"\b(berlin|currywurst|konigsberger|eisbein|senfeier|dresden|stollen|doner|kassler|thuring)\b", re.I)),
        ("swabia_bw", re.compile(r"\b(swabian|maultaschen|spatzle|spaetzle|black\s+forest|schwarzwald|flammkuchen|baden|zwiebelkuchen)\b", re.I)),
        ("rhineland", re.compile(r"\b(rhineland|rhein|cologne|koln|frankfurt|himmel\s+un|sauerbraten|westphal)\b", re.I)),
    ],
    "us": [
        ("south", re.compile(r"\b(southern|gumbo|jambalaya|creole|cajun|grits|biscuits|collard|po\s*boy|lowcountry|nashville|kentucky|georgia|carolina|alabama|louisiana|mississippi)\b", re.I)),
        ("texas_sw", re.compile(r"\b(texas|tex[- ]?mex|brisket|hatch|new\s+mexico|santa\s+fe|chili\s+con\s+carne|fajita|frito\s+pie|sonoran)\b", re.I)),
        ("pnw_west", re.compile(r"\b(pacific\s+northwest|pnw|seattle|oregon|washington|cedar\s+plank|alaska|san\s+francisco|california|cioppino|mission\s+burrito|baja)\b", re.I)),
        ("northeast", re.compile(r"\b(new\s+england|maine|boston|clam\s+chowder|lobster\s+roll|philly|philadelphia|new\s+york|buffalo|maryland|crab\s+cake|utica|vermont)\b", re.I)),
        ("midwest", re.compile(r"\b(chicago|detroit|minnesota|wisconsin|michigan|cincinnati|kansas\s+city|st\.?\s+louis|midwest|pasties|hotdish|wild\s+rice)\b", re.I)),
    ],
    "in": [
        ("north", re.compile(r"\b(punjabi|butter\s+chicken|dal\s+makhani|tandoori|naan|rogan\s+josh|kashmiri|lucknowi|awadhi|chole|rajma|palak|paneer|samosa|aloo\s+gobi)\b", re.I)),
        ("south", re.compile(r"\b(dosa|idli|sambar|rasam|chettinad|kerala|malabar|hyderabadi|andhra|tamil|karnataka|uttapam|vada|appam|avial|pongal|bisi\s+bele)\b", re.I)),
        ("west", re.compile(r"\b(goan|vindaloo|xacuti|gujarati|dhokla|thepla|maharashtrian|vada\s+pav|pav\s+bhaji|misal|rajasthani|dal\s+baati|parsi|dhansak)\b", re.I)),
        ("east", re.compile(r"\b(bengali|kolkata|machher|kosha|luchi|rasgulla|sandesh|assam|odia|bihari|litti|momo|shukto|chingri)\b", re.I)),
    ],
    "mx": [
        ("oaxaca", re.compile(r"\b(oaxac|mole\s+negro|tlayuda|tasajo|tetela)\b", re.I)),
        ("yucatan", re.compile(r"\b(yucatan|cochinita\s+pibil|papadzules|sopa\s+de\s+lima|panucho|salbute|poc\s+chuc)\b", re.I)),
        ("baja_north", re.compile(r"\b(baja|ensenada|sonora|sinaloa|aguachile|carne\s+asada|machaca|burrito|cabrito|chihuahua)\b", re.I)),
        ("central_west", re.compile(r"\b(jalisco|birria|pozole|torta\s+ahogada|puebla|chiles\s+en\s+nogada|cdmx|al\s+pastor|chilaquiles|michoacan|carnitas|veracruz|tamal)\b", re.I)),
    ],
}


def detect_subregion_tag(cid: str, name_fold: str) -> str:
    for tag, rx in REGIONAL_TAG_RES.get(cid, ()):
        if rx.search(name_fold):
            return tag
    return "general"


def diversify_country_order(
    cid: str,
    indices: list[int],
    scores: dict[int, float],
    dishes: list,
    dbin: DishesBin,
) -> list[int]:
    if len(indices) <= 3:
        return sorted(indices, key=lambda i: -scores[i])

    # Pre-sort candidates by canonical iconic score
    pool = sorted(indices, key=lambda i: -scores[i])
    selected: list[int] = []
    remaining = list(pool)

    # First 30 slots use greedy MMR-style diversity across category, archetype, regional tag, and head words
    cat_seen = Counter()
    arch_seen = Counter()
    reg_seen = Counter()
    word_seen = Counter()

    head_words = {}
    reg_tags = {}
    for i in remaining:
        nf = fold_ascii(dishes[i][0])
        reg_tags[i] = detect_subregion_tag(cid, nf)
        head_words[i] = {w for w in re.findall(r"[a-z]+", nf) if w not in STOP_HEAD_WORDS and len(w) > 3}

    top_k = min(36, len(remaining))
    for step in range(top_k):
        best_pos = 0
        best_val = -1e9
        # Only examine top 90 remaining candidates for speed
        scan_lim = min(len(remaining), 90)
        for pos in range(scan_lim):
            i = remaining[pos]
            val = scores[i]
            # Normalize extreme protected score bonuses slightly so diversity still mixes categories
            if val > 400:
                val = 180.0 + (val - 500.0) * 0.25
            c = dbin.cat[i]
            a = dbin.arch[i]
            rt = reg_tags[i]
            val -= cat_seen[c] * 26.0
            val -= arch_seen[a] * 18.0
            if rt != "general":
                val -= reg_seen[rt] * 24.0
            elif cid in REGIONAL_TAG_RES and step < 12:
                val -= 4.0
            # Penalize repeating the same main dish word on the first page (e.g. multiple "borscht", "bavarian", "sauerbraten")
            hw = head_words[i]
            if hw:
                val -= sum(word_seen[w] for w in hw) * 22.0
            if val > best_val:
                best_val = val
                best_pos = pos
        pick = remaining.pop(best_pos)
        selected.append(pick)
        cat_seen[dbin.cat[pick]] += 1
        arch_seen[dbin.arch[pick]] += 1
        if reg_tags[pick] != "general":
            reg_seen[reg_tags[pick]] += 1
        for w in head_words[pick]:
            word_seen[w] += 1

    # Append remainder sorted by canonical score
    selected.extend(remaining)
    return selected


# ===========================================================================
# Main Pipeline
# ===========================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="Write V13 upgraded atlas.json and dishes.bin")
    args = ap.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"

    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)
    dishes = atlas["dishes"]
    countries = atlas["countries"]
    kitchens = atlas["kitchens"]
    ings = atlas["ingredients"]
    ing_to_id = {nm.lower(): i for i, nm in enumerate(ings)}
    country_by_idx = [c["id"] for c in countries]
    country_to_idx = {c["id"]: i for i, c in enumerate(countries)}
    arch_ids = [a["id"] if isinstance(a, dict) else a for a in atlas["archetypes"]]
    arch_to_idx = {aid: i for i, aid in enumerate(arch_ids)}
    featured_set = set(atlas.get("featuredIds", []))

    assert len(dishes) == dbin.n
    stats = Counter()

    # -----------------------------------------------------------------------
    # STEP 1: Taxonomy, Archetype, Savory-Pie, Dessert, Base & Veg Fixes
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        name = rec[0]
        nf = fold_ascii(name)
        d_ings = [ings[k] for k in rec[7]]
        ing_str = " ".join(d_ings)
        full_str = f"{nf} {ing_str}"
        is_sweet = bool(dbin.dish_flags[i] & 1)

        # 1a. Mislabeled savory pies & stuffed pastries (Karjalan Piirakka, Kalakukko, Finnish Onion Pie, Pirozhki, Pasties, etc.)
        if "karjalan piirakka" in nf:
            rec[0] = "Karjalan Piirakka (Karelian Pie)"
            nf = fold_ascii(rec[0])
            dbin.quality[i] = max(dbin.quality[i], 22)
            dbin.ctx[i][0] = max(dbin.ctx[i][0], 242)
            featured_set.add(i)
        if SAVORY_PIE_RE.search(nf) and not SWEET_PIE_GUARD_RE.search(nf):
            changed = False
            if is_sweet or rec[9] == 3 or dbin.cat[i] == 14:
                dbin.dish_flags[i] &= ~1  # clear isSweet
                rec[9] = 0                # Savory Main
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
                rec[2] = 6  # Dumpling & Filled
                changed = True
            if not (dbin.carrier[i] & (1 << 6)):
                dbin.carrier[i] |= (1 << 6)
                changed = True
            if dbin.lineage[i] in (32, 7, 27, 255):
                dbin.lineage[i] = 25  # baked_savory_pie_gratin
                changed = True
            if changed:
                stats["fix_savory_pie"] += 1

        # 1b. Non-English / SE-Asian desserts mislabeled as savory curry/pasta (e.g. Pulla Finlandesi Veloci, Kek Pandan, Jackfruit Sago)
        if not is_sweet and SWEET_DESSERT_MISLABEL_RE.search(nf):
            dbin.dish_flags[i] |= 1
            rec[9] = 3   # Sweet & Bakery
            rec[2] = 15  # Pastry & Sweet
            rec[3] = 7   # Sweet & Pastry
            dbin.cat[i] = CAT_IDX["dessert_sweet"]
            dbin.arch[i] = arch_to_idx["sweet_fried_pastry"] if re.search(r"puff\s*puff|franzbrotchen", nf) else arch_to_idx["sweet_cake_tart"]
            if re.search(r"sago|agar|vispipuuro|rote\s+grutze", nf):
                dbin.arch[i] = arch_to_idx["chilled_custard_pudding"]
            if re.search(r"kuih|pulut|bika\s+ambon", nf):
                dbin.lineage[i] = 47  # sweet_chewy_rice_cake_kuih
            is_sweet = True
            stats["fix_mislabeled_dessert"] += 1

        # 1c. Fix Vietnamese Bun Cha / Bun Thit Nuong stuck in stuffed_pastry_pie & Currywurst stuck in Simmered Curry
        if re.search(r"\bbun\s+(?:cha|thit\s+nuong)\b", nf) and dbin.arch[i] == arch_to_idx["stuffed_pastry_pie"]:
            dbin.arch[i] = arch_to_idx["stir_fry_noodle"]
            stats["fix_vn_bun_arch"] += 1
        if re.search(r"\bcurrywurst\b", nf):
            rec[5] = 0
            rec[3] = 2  # Pork
            rec[2] = 7  # Charred & Grilled
            dbin.cat[i] = CAT_IDX["grilled_roasted_seared"]
            dbin.arch[i] = arch_to_idx["grilled_skewer_bbq"]
            dbin.meat_all[i] |= (1 << 8)
            dbin.meat_title[i] |= (1 << 8)
            dbin.prot_all[i] |= (1 << 4)
            dbin.prot_title[i] |= (1 << 4)
            stats["fix_currywurst"] += 1

        # 1d. Fix false seafood_stew_roast on zero-seafood dishes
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
            if dbin.lineage[i] == 7:  # coastal_fish_stew
                dbin.lineage[i] = 43 if rec[5] == 1 else 4
            stats["fix_false_seafood_arch"] += 1

        # 1e. Fix false braised_legume_dal on zero-legume dishes (e.g. Finnish Fried Mushrooms)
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
            if dbin.lineage[i] == 27:  # legume_comfort_stew
                dbin.lineage[i] = 43
            stats["fix_false_legume_arch"] += 1

        # 1f. Sync veg & base contradictions (e.g. Finnish Onion Pie -> veg=1; Moussaka/Crab Cakes/Short Ribs -> veg=0 & base!=Plant-Based)
        has_meat_title = bool(MEAT_POULTRY_RE.search(nf) or MEAT_PORK_RE.search(nf) or MEAT_RED_RE.search(nf) or SEAFOOD_RE.search(nf)) and not bool(VEG_EXPLICIT_RE.search(nf))
        has_meat_ing = any(ANY_MEAT_ING_RE.search(x) and not VEG_FALSE_POS_ING_RE.search(x) for x in d_ings)
        if rec[5] == 1 and (has_meat_title or has_meat_ing):
            rec[5] = 0
            stats["fix_false_veg_meat"] += 1
        elif rec[5] == 0 and not is_sweet and not has_meat_title and not has_meat_ing:
            # Only restore veg=1 if no animal protein bit OR explicitly known meatless savory pie (e.g. Finnish Onion Pie)
            if (dbin.prot_all[i] & 0x087F) == 0 or re.search(r"\bfinnish\s+onion\s+pie\b|\bkarjalan\s+piirakka\b", nf):
                rec[5] = 1
                dbin.prot_all[i] &= ~0x087F
                dbin.prot_title[i] &= ~0x087F
                dbin.meat_all[i] = 0
                dbin.meat_title[i] = 0
                stats["restore_true_veg"] += 1
        if rec[5] == 0 and rec[3] == 5 and not is_sweet:
            # Non-veg dish still carrying base="Plant-Based" (5) -> sync base accurately
            if SEAFOOD_RE.search(full_str):
                rec[3] = 3
            elif MEAT_PORK_RE.search(full_str):
                rec[3] = 2
            elif MEAT_RED_RE.search(full_str):
                rec[3] = 1
            elif MEAT_POULTRY_RE.search(full_str):
                rec[3] = 0
            stats["sync_meat_base"] += 1

    # -----------------------------------------------------------------------
    # STEP 2: Append Curated Missing Staples (skip if exact title exists)
    # -----------------------------------------------------------------------
    existing_fold_by_country = defaultdict(set)
    for rec in dishes:
        existing_fold_by_country[country_by_idx[rec[1]]].add(fold_ascii(rec[0]))

    added_indices: set[int] = set()
    for spec in CURATED_STAPLES:
        cid = spec["cid"]
        nf = fold_ascii(spec["name"])
        if nf in existing_fold_by_country[cid]:
            continue
        cidx = country_to_idx[cid]
        rec, row = synthesize_staple_row(spec, cidx, countries[cidx].get("climate", "temperate"), dishes, dbin, ing_to_id)
        dishes.append(rec)
        new_idx = dbin.append_row(row)
        added_indices.add(new_idx)
        featured_set.add(new_idx)
        existing_fold_by_country[cid].add(nf)
        stats["added_staples"] += 1

    # -----------------------------------------------------------------------
    # STEP 3: Family-Level Deduplication & Recipe-Blog Variant Pruning
    # -----------------------------------------------------------------------
    country_groups: dict[int, list[int]] = defaultdict(list)
    for i, rec in enumerate(dishes):
        country_groups[rec[1]].append(i)

    canon_scores: dict[int, float] = {}
    for i, rec in enumerate(dishes):
        nf = fold_ascii(rec[0])
        is_prot = (nf in PROTECTED_TITLES_FOLD) or (i in added_indices)
        sc = canonical_dish_score(
            i, rec[0], nf, i in featured_set, is_prot,
            dbin.quality[i], dbin.reg_spec[i], dbin.ctx[i][0], len(rec[7]),
        )
        # Keep existing national icons ahead of newly backfilled everyday staples
        if i in added_indices:
            sc -= 35.0
        canon_scores[i] = sc

    keep_by_country: dict[int, list[int]] = {}
    for cidx, idxs in country_groups.items():
        cid = country_by_idx[cidx]
        min_keep = min(len(idxs), max(8, 22 if len(idxs) >= 30 else len(idxs)))

        # Step 3a: Filter obvious recipe-blog gimmicks when country has plenty of dishes
        filtered = []
        dropped_pool = []
        for i in idxs:
            nf = fold_ascii(dishes[i][0])
            is_prot = (nf in PROTECTED_TITLES_FOLD) or (i in featured_set) or (i in added_indices)
            if not is_prot and len(idxs) >= 25 and JUNK_BLOG_VARIANT_RE.search(nf):
                dropped_pool.append(i)
                stats["drop_blog_junk"] += 1
            else:
                filtered.append(i)

        # Step 3b: Group by family stem and cap bloat
        fam_buckets: dict[str, tuple[int, list[int]]] = {}
        ungrouped: list[int] = []
        for i in filtered:
            nf = fold_ascii(dishes[i][0])
            fkey, cap = get_family_key(cid, nf)
            if fkey is None:
                ungrouped.append(i)
            else:
                if fkey not in fam_buckets:
                    fam_buckets[fkey] = (cap, [])
                fam_buckets[fkey][1].append(i)

        kept = list(ungrouped)
        for fkey, (cap, members) in fam_buckets.items():
            if len(members) <= cap:
                kept.extend(members)
                continue
            # Sort members by canonical score; always keep protected/featured + distinct subtypes up to cap
            members_sorted = sorted(members, key=lambda i: -canon_scores[i])
            picked: list[int] = []
            picked_subkeys: set[str] = set()
            for m in members_sorted:
                nf = fold_ascii(dishes[m][0])
                is_prot = (nf in PROTECTED_TITLES_FOLD) or (m in featured_set) or (m in added_indices)
                if is_prot:
                    picked.append(m)
                    continue
                if len(picked) >= cap:
                    dropped_pool.append(m)
                    stats["drop_family_bloat"] += 1
                    continue
                # Avoid keeping two near-identical variants inside the same family
                sub_words = tuple(sorted(w for w in re.findall(r"[a-z]+", nf) if w not in STOP_HEAD_WORDS and len(w) > 2))
                sk = " ".join(sub_words)
                if sk in picked_subkeys:
                    dropped_pool.append(m)
                    stats["drop_family_bloat"] += 1
                    continue
                picked.append(m)
                picked_subkeys.add(sk)
            kept.extend(picked)

        # Safety floor: never shrink a country below min_keep
        if len(kept) < min_keep and dropped_pool:
            dropped_pool.sort(key=lambda i: -canon_scores[i])
            need = min_keep - len(kept)
            kept.extend(dropped_pool[:need])
            stats["floor_restored"] += min(need, len(dropped_pool))

        # Step 4: Diversity-aware iconic ordering within this country!
        keep_by_country[cidx] = diversify_country_order(cid, kept, canon_scores, dishes, dbin)

    # Build final flat dish order: preserve country iteration order so global indexing is clean,
    # and within each country dishes are in diverse iconic order!
    final_indices: list[int] = []
    for cidx in range(len(countries)):
        final_indices.extend(keep_by_country.get(cidx, []))

    old_to_new = {old_i: new_i for new_i, old_i in enumerate(final_indices)}
    new_dishes = [dishes[old_i] for old_i in final_indices]
    dbin.reindex(final_indices)

    # Remap featuredIds & update country/kitchen dishCounts
    new_featured = [old_to_new[fid] for fid in atlas.get("featuredIds", []) if fid in old_to_new]
    # Also include newly added iconic staples in featuredIds if not already
    feat_seen = set(new_featured)
    for old_i in sorted(added_indices):
        ni = old_to_new.get(old_i)
        if ni is not None and ni not in feat_seen:
            new_featured.append(ni)
            feat_seen.add(ni)
    atlas["dishes"] = new_dishes
    atlas["featuredIds"] = new_featured

    counts = Counter(d[1] for d in new_dishes)
    for idx, c in enumerate(countries):
        c["dishCount"] = counts[idx]
    for idx, k in enumerate(kitchens):
        k["dishCount"] = counts[idx]

    # Verify zero em-dashes / en-dashes
    for d in new_dishes:
        if "—" in d[0] or "–" in d[0]:
            d[0] = d[0].replace("—", "-").replace("–", "-")
        if "—" in d[6] or "–" in d[6]:
            d[6] = d[6].replace("—", ", ").replace("–", "-")

    # Print comprehensive diagnostics
    print("=== FlavorNet-V13 Holistic Upgrade Summary ===")
    print(f"  Dishes: {len(final_indices) + stats['drop_blog_junk'] + stats['drop_family_bloat'] - stats['floor_restored'] - stats['added_staples']:,} -> {len(new_dishes):,}")
    for k, v in stats.most_common():
        print(f"  {k:24s}: {v:5d}")

    for cid in ("ua", "de", "fi", "us", "mx", "jp"):
        cidx = country_to_idx[cid]
        c_list = [d[0] for d in new_dishes if d[1] == cidx]
        print(f"\n  [{cid.upper()}] ({len(c_list)} dishes) Top 15:")
        for j, nm in enumerate(c_list[:15], 1):
            print(f"    {j:2d}. {nm}")

    if args.apply:
        dishes_path.write_bytes(dbin.to_bytes())
        atlas_path.write_text(json.dumps(atlas, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        print("\n✅ Wrote V13 upgraded app/public/model/dishes.bin and app/public/model/atlas.json")
    else:
        print("\n(Dry run — pass --apply to write changes)")


if __name__ == "__main__":
    main()
