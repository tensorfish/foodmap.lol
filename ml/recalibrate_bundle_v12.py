#!/usr/bin/env python3
"""
FlavorNet-V12 Holistic Bundle Data Recalibrator (atlas.json + dishes.bin)

Fixes systematic data-quality errors uncovered by the 3-plane ML audit:
  1. Vegetarian Flag Hygiene (rec[5]): fixes ~1,000+ meat/seafood/lard/gelatin/
     belacan/worcestershire dishes falsely marked isVegetarian=true (e.g. Adana
     Kebab, Moussaka, Shepherd's Pie, Pepperoni Roll, Albanian Fried Meatballs,
     Ceviche, Encebollado de Pescado), and restores genuinely meatless dishes
     falsely marked non-veg.
  2. Category (cat_id) & Craft-Lane Synchronization: fixes ~286 dishes whose
     cat_id=fresh_salad disagreed with their cooked craft lane (and fixes true
     salads like Rojak/Karedok/Pad Thai Noodle Salad back into fresh, plus
     iconic dishes like Cacio e Pepe -> skillet, Luosifen -> noodle_soup,
     Bicol Express -> simmer, Damper -> flatbread, Bhindi Kadhi -> curry).
  3. Fiery / Spice Hallucination Damping: clamps neural fiery false-positives
     (>=0.42) on mild dishes that have ZERO chili, hot pepper, spice-heat, or
     cured-spicy cues in either title or ingredients (e.g. Caesar Salad,
     Tonkotsu Ramen, White Cut Chicken, Chicken and Waffles, Nyonya Chap Chye),
     and syncs dishSpiceLvl bits in cat_flags.
  4. Title-Meat Mask Conflict Cleanup: removes false secondary meat bits on
     dishes where a generic dish word (like "sauerbraten") conflicted with an
     explicitly named different meat (like "Sauerbraten Lamb Shanks").

100% pure Python stdlib; preserves exact DSH9 binary schema & byte budgets.
"""

from __future__ import annotations

import argparse
import array
import json
import re
import struct
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "app" / "public" / "model"

LANES = ["fresh", "skillet", "charred", "crisp", "brothy", "baked", "simmer"]
CATS = [
    "noodle_soup", "dry_noodle_pasta", "dumpling_filled", "rice_grain_dish",
    "soup_broth", "curry_stew_braise", "flatbread_pizza_pancake", "wrap_taco_sandwich",
    "crisp_fried", "grilled_roasted_seared", "raw_cured_seafood", "fresh_salad",
    "egg_skillet", "dip_small_plate", "dessert_sweet",
]
CAT_IDX = {c: i for i, c in enumerate(CATS)}


def fold_ascii(s: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", str(s or ""))
        if not unicodedata.combining(ch)
    ).lower().strip()


# --- 1. Vegetarian Hygiene Regexes ---
RE_EXPLICIT_VEG_TITLE = re.compile(
    r"\b(vegan|vegetarian|meatless|plant[- ]based|veggie|mock\s+(?:chicken|duck|beef|pork|meat)|"
    r"tofu\b|tempeh\b|seitan\b|jackfruit\b|cauliflower\b|mushroom\b|eggplant\b|lentil\b|chickpea\b|bean\b)\b",
    re.I,
)

RE_MEAT_TITLE = re.compile(
    r"\b(chicken|poulet|pollo|ayam|tori|murgh|dak|gai|tavuk|frango|hen|capon|poussin|"
    r"beef|brisket|oxtail|short\s*ribs?|sirloin|ribeye|filet|boeuf|carne\s+(?:asada|guisada|molida)|"
    r"chili\s+con\s+carne|manzo|rind|gyu|bulgogi|galbi|kalbi|pastrami|corned\s+beef|bresaola|biltong|"
    r"pork|bacon|ham|prosciutto|pancetta|guanciale|chorizo|salami|pepperoni|mortadella|lardon|"
    r"jamon|nduja|carnitas|char\s*siu|tonkatsu|chashu|porchetta|lechon|al\s*pastor|kielbasa|bratwurst|"
    r"andouille|sausage|salsiccia|bologna|coppa|speck|kassler|schwein|cerdo|maiale|porc|baboy|"
    r"lamb|mutton|agneau|cordero|agnello|lamm|kuzu|gosht|kleftiko|veal|veau|vitello|kalb|ternera|"
    r"duck|canard|pato|ente|anatra|bebek|kamo|foie\s+gras|turkey|dinde|pavo|goose|quail|pheasant|"
    r"pigeon|squab|rabbit|hare|lapin|conejo|venison|deer|elk|reindeer|boar|cinghiale|goat(?!\s*cheese)|cabrito|chivo|"
    r"meatballs?|meatloaf|steak|ribs|spare\s*ribs|tripe|liver|kidney|tongue|bone\s*marrow|lard|"
    r"fish|salmon|saumon|salmone|lachs|lox|gravlax|tuna|thon|tonno|atun|maguro|ahi|cod|bacalhau|bacalao|"
    r"halibut|trout|sea\s*bass|branzino|bass|snapper|mackerel|sardines?|herring|anchov(?:y|ies)|"
    r"catfish|tilapia|haddock|swordfish|mahi|pescado|poisson|ikan|saba|unagi|eel|flounder|sole|"
    r"carp|pike|perch|barramundi|monkfish|pomfret|bream|turbot|whitefish|bottarga|mentaiko|caviar|roe|"
    r"shrimp|prawns?|gambas|camaron|crevettes?|ebi|scampi|langoustine|crawfish|crayfish|"
    r"crabs?|crabe|cangrejo|lobster|homard|langosta|clams?|vongole|almejas?|cockles?|"
    r"mussels?|moules|cozze|oysters?|huitres?|scallops?|hotate|squid|calamari|ika|octopus|pulpo|polpo|tako|"
    r"ceviche|cebiche|tiradito|aguachile|sashimi|poke|belacan|terasi|suya|adana\s*kebab|shepherd'?s?\s*pie|"
    r"cottage\s*pie|philly\s*cheesesteak|cheesesteak|hot\s*dog|hotdog|chicago\s*dog|sloppy\s*joe|burgers?|hamburgers?|"
    r"moussaka|kibbeh|lahmacun|rouladen|stroganoff|bourguignon|osso\s*buco|carbonara|amatriciana)\b",
    re.I,
)

RE_MEAT_ING = re.compile(
    r"\b(chicken|beef|pork|lamb|mutton|veal|duck|turkey|goose|quail|rabbit|venison|boar|goat(?!\s*cheese)|"
    r"bacon|ham|prosciutto|pancetta|guanciale|chorizo|salami|pepperoni|mortadella|sausage|andouille|"
    r"kielbasa|bratwurst|pastrami|corned\s*beef|meat|ground\s*meat|mince|brisket|steak|ribs|oxtail|"
    r"tripe|liver|kidney|tongue|lard|tallow|suet|schmaltz|bone\s*broth|chicken\s*stock|chicken\s*broth|"
    r"beef\s*stock|beef\s*broth|pork\s*stock|fish\s*stock|dashi|bonito|katsuobushi|fish\s*sauce|"
    r"oyster\s*sauce|shrimp\s*paste|belacan|terasi|anchov(?:y|ies)|worcestershire|gelatin|"
    r"fish|salmon|tuna|cod|halibut|trout|bass|snapper|mackerel|sardine|herring|catfish|tilapia|"
    r"haddock|swordfish|eel|unagi|shrimp|prawn|crab|lobster|clam|mussel|oyster|scallop|squid|"
    r"calamari|octopus|crawfish|crayfish|caviar|roe|bottarga|surimi|dried\s*shrimp)\b",
    re.I,
)

RE_VEG_ING_FALSE_POS = re.compile(
    r"\b(vegan|vegetarian|plant[- ]based|meatless|mock|imitation|mushroom|eggplant|coconut|peanut|almond|soy|tofu|jackfruit|agar)\b",
    re.I,
)

# --- 2. Spice / Fiery Calibration Regexes ---
RE_TRUE_CHILI_HEAT = re.compile(
    r"\b(chili|chile|chilli|chily|cayenne|jalapeno|habanero|serrano|poblano|chipotle|ancho|guajillo|"
    r"arbol|scotch\s*bonnet|bird.?s?\s*eye|thai\s*chili|red\s*pepper\s*flake|crushed\s*red\s*pepper|"
    r"chili\s*oil|chili\s*paste|chili\s*powder|chili\s*sauce|hot\s*sauce|sriracha|tabasco|gochugaru|"
    r"gochujang|doubanjiang|sambal|harissa|peri[- ]?peri|piri[- ]?piri|berbere|mitmita|shichimi|"
    r"togarashi|sichuan\s*pepper|szechuan|mapo|vindaloo|phaal|madras|chettinad|laksa|tom\s*yum|"
    r"arrabbiata|diavola|fra\s*diavolo|puttanesca|nduja|chorizo|andouille|cajun|creole|jerk|"
    r"buffalo|nashville\s*hot|spicy|fiery|hot\s*and\s*sour|kimchi|wasabi|horseradish|mustard|"
    r"curry\s*paste|curry\s*powder|garam\s*masala|masala|tandoori|rendang|paprika|smoked\s*paprika|"
    r"black\s*pepper|white\s*pepper|peppercorn|green\s*peppercorn|pink\s*peppercorn|aji\s*amarillo|"
    r"aji\s*panca|rocoto|aleppo|urfa|zhug|zhoug|shatta|laoganma|nam\s*prik|som\s*t[au]m|larb|"
    r"bicol\s*express|pad\s*kra\s*pao|kung\s*pao|dan\s*dan|doro\s*wat|sega\s*wat|egusi|suya|jollof|"
    r"mole|birria|aguachile|ceviche|green\s*curry|red\s*curry|panang|massaman|khao\s*soi)\b",
    re.I,
)

# Dishes with mild-only pepper (e.g., Caesar Salad, Tonkotsu Ramen, Cacio e Pepe, White Cut Chicken)
# that should NOT have high fiery (>= 0.35) unless they explicitly include chili/hot sauce!
RE_STRONG_CHILI_ONLY = re.compile(
    r"\b(chili|chile|chilli|chily|cayenne|jalapeno|habanero|serrano|poblano|chipotle|ancho|guajillo|"
    r"arbol|scotch\s*bonnet|bird.?s?\s*eye|thai\s*chili|red\s*pepper|chili\s*oil|chili\s*paste|"
    r"chili\s*powder|chili\s*sauce|hot\s*sauce|sriracha|tabasco|gochugaru|gochujang|doubanjiang|"
    r"sambal|harissa|peri[- ]?peri|piri[- ]?piri|berbere|shichimi|togarashi|sichuan|szechuan|"
    r"mapo|vindaloo|chettinad|arrabbiata|diavola|nduja|jerk|buffalo|spicy|fiery|hot\s+and\s+sour|"
    r"kimchi|wasabi|horseradish|aji\s*amarillo|aji\s*panca|rocoto|aleppo|zhug|zhoug|shatta|"
    r"nam\s*prik|curry\s*paste|green\s*curry|red\s*curry|panang|tom\s*yum|laksa|rendang|gulai|asam\s*pedas|doro\s*wat|"
    r"suya|bicol\s*express|pad\s*kra\s*pao|kung\s*pao|dan\s*dan|nashville\s*hot|aguachile|paprika|cherry\s*pepper|hot\s*pepper|"
    r"chorizo|andouille|cajun|creole|curry\s*powder|garam\s*masala|masala|tandoori|mole|birria|jollof|baharat|ras\s*el\s*hanout)\b",
    re.I,
)

# --- 3. True Salad & Category Sync Rules ---
RE_TRUE_RAW_SALAD_OVERRIDE = re.compile(
    r"\b(rojak|rujak(?!\s*ayam)(?<!bumbu\s)|karedok|som\s*t[au]m|nam\s*tok|larb|laab|"
    r"pad\s*thai.*salad|cucumber\s*salad|papaya\s*salad|noodle\s*salad|rice\s*salad|"
    r"glass\s*noodle\s*salad|green\s*mango\s*salad|fattoush|tabbouleh|panzanella|caprese)\b",
    re.I,
)

RE_COOKED_NON_SALAD_CAT = [
    (CAT_IDX["noodle_soup"], re.compile(r"\b(ramen|pho|laksa|luosifen|noodle\s*soup|udon\s*soup|soba\s*soup|wonton\s*soup|mi\s*quang|bun\s*bo|hu\s*tieu|khao\s*soi|champon)\b", re.I)),
    (CAT_IDX["soup_broth"], re.compile(r"\b(soup|chowder|bisque|gumbo|pozole|posole|menudo|encebollado|solyanka|rassolnik|booyah|borscht|minestrone|bouillabaisse|cioppino|soto|sinigang|caldo|sopa|zuppa)\b", re.I)),
    (CAT_IDX["flatbread_pizza_pancake"], re.compile(r"\b(pizza|flatbread|focaccia|stromboli|calzone|pide|lahmacun|khachapuri|damper|dutch\s*baby|pancake|crepe|dosa|okonomiyaki|naan|roti|paratha|qutab|piadina|coffin\s*bread)\b", re.I)),
    (CAT_IDX["wrap_taco_sandwich"], re.compile(r"\b(sandwich(?:es)?|burger|hamburger|po[' ]?boy|banh\s*mi|tacos?|burritos?|fajitas?|quesadillas?|chalupas?|enchiladas?|chimichangas?|hot\s*dog|hotdog|sub\b|sloppy\s*joe|wrap|wraps)\b", re.I)),
    (CAT_IDX["dumpling_filled"], re.compile(r"\b(dumpling|gyoza|pierogi|pelmeni|momo|manti|khinkali|xiaolongbao|xiao\s*long\s*bao|wonton|shumai|samosa|empanada|kulebyaka|pot\s*pie|pies?|spanakopita|borek|burek|sarma|golabki|tamale)\b", re.I)),
    (CAT_IDX["dry_noodle_pasta"], re.compile(r"\b(pasta|spaghetti|espaguetis?|linguine|fettuccine|penne|rigatoni|orecchiette|tagliatelle|pappardelle|tortellini|ravioli|gnocchi|lasagn[ae]|carbonara|cacio\s*e\s*pepe|pad\s*thai|chow\s*mein|lo\s*mein|yakisoba|japchae|dan\s*dan|mee\s*goreng|mi\s*goreng|char\s*kway\s*teow)\b", re.I)),
    (CAT_IDX["rice_grain_dish"], re.compile(r"\b(clay\s*pot\s*rice|claypot\s*rice|fried\s*rice|nasi\s*goreng|biryani|paella|risotto|pilaf|pulao|plov|jambalaya|jollof|bibimbap|donburi|butadon|arroz\s+(?:con|de|caldoso)|khichdi|congee|jook)\b", re.I)),
    (CAT_IDX["curry_stew_braise"], re.compile(r"\b(curry|kadhi|masala|stew|braise|braised|goulash|tagine|rendang|adobo|birria|carnitas|bourguignon|cassoulet|feijoada|rouladen|stroganoff|chili\b|chilli\b|baghali\s*ghatogh|bicol\s*express|ratatouille|calabacitas|dal\b|daal\b)\b", re.I)),
    (CAT_IDX["crisp_fried"], re.compile(r"\b(fried\s+(?:chicken|catfish|fish|shrimp|pork|green\s*tomato)|nashville\s*hot\s*chicken|tonkatsu|katsu(?!\s*curry)|schnitzel|karaage|tempura|pakora|fritters?|akara|patatas\s*bravas|falafel|egg\s*rolls?|spring\s*rolls?|lumpia|wings|poppers?)\b", re.I)),
    (CAT_IDX["grilled_roasted_seared"], re.compile(r"\b(blackened|pan[- ]?seared|grilled|roasted|roast\b|baked\b|lobsterbake|meatloaf|pork\s*chops?|steak|satay|kebab|skewer|anticuchos?|bulgogi|galbi|bbq|barbecue|ribs|sausage\s*(?:&|and)\s*peppers|picanha|halibut|salmon|redfish|pork\s*loin)\b", re.I)),
]

# Explicit targeted craft fixes discovered during qualitative audit
EXPLICIT_CRAFT_OVERRIDES = [
    (re.compile(r"\bcacio\s*e\s*pepe\b(?!.*(?:pie|kugel|lasagn|bake|gratin))", re.I), 1, None),  # Quick Skillet
    (re.compile(r"\bbicol\s*express\b", re.I), 6, None),                                         # Slow Simmer
    (re.compile(r"\bluosi\s*fen\b|\bluosifen\b", re.I), 4, None),                                # Brothy & Noodle
    (re.compile(r"\bchicken\s*sukka\b", re.I), 1, None),                                         # Quick Skillet
]

# Meat bits matching build_v11_features.py MEAT_HERO_PATTERNS:
# 0:chicken 1:duck 2:turkey 3:goose/quail 4:beef 5:veal 6:lamb 7:goat 8:pork 9:rabbit 10:venison 11:boar
# 12:salmon 13:tuna 14:cod 15:sardine/mackerel 16:trout/eel 17:whitefish 18:shrimp 19:crab 20:lobster
# 21:clam 22:mussel 23:oyster/scallop 24:squid 25:octopus
EXPLICIT_SPECIES_CLEANUP = [
    # If title explicitly says lamb/turkey/pork/chicken/veal alongside a beef dish name (e.g. "Sauerbraten Lamb Shanks", "Pavo Relleno con Lomo Saltado"), clear implied beef bit!
    (re.compile(r"\b(lamb|mutton)\b", re.I), ~(1 << 4), (1 << 6)),
    (re.compile(r"\b(turkey|pavo|dinde)\b", re.I), ~(1 << 4), (1 << 2)),
    (re.compile(r"\b(chicken|pollo|poulet)\b", re.I), ~(1 << 4), (1 << 0)),
]


def rebuild_craft_probs(old_probs: list[int], old_lane: int, new_lane: int) -> list[int]:
    p = [max(1.0, float(v)) for v in old_probs]
    if old_lane == 0 and new_lane != 0:
        p[0] = min(p[0], 6.0)
    else:
        p[old_lane] *= 0.35
    p[new_lane] = max(p[new_lane], sum(p) * 1.45, 160.0)
    total = sum(p)
    out = [max(1, min(255, int(round(255.0 * v / total)))) for v in p]
    best_other = max(out[k] for k in range(7) if k != new_lane)
    if out[new_lane] <= best_other:
        out[new_lane] = min(255, best_other + 10)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="Write recalibrated atlas.json and dishes.bin")
    args = ap.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"

    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dishes = atlas["dishes"]
    ings = atlas["ingredients"]
    n = len(dishes)

    raw = bytearray(dishes_path.read_bytes())
    magic, n_d, d_soul, n_flav, n_arch, flags = struct.unpack_from("<6I", raw, 0)
    assert magic == 0x39485344 and n_d == n, f"Header mismatch: 0x{magic:x}, n_d={n_d}, n={n}"

    def pad4(o: int) -> int:
        return (o + 3) & ~3

    off = 24
    off = pad4(off + n * d_soul)
    off += n * 4
    flav_off = off
    off = pad4(off + n * n_flav)
    off = pad4(off + n)       # cat_arch
    off = pad4(off + n)       # reg_spec_q
    ctx_off = off
    off = pad4(off + n * 20)  # ctx_q
    off = pad4(off + n)       # lineage_q
    (d_core,) = struct.unpack_from("<I", raw, off)
    off += 4
    off = pad4(off + n * d_core)
    off += n * 4
    craft_off = off
    off = pad4(off + n * 7)
    cook_off = off
    off = pad4(off + n * 2)
    cat_off = off; off = pad4(off + n)
    subfmt_off = off; off = pad4(off + n)
    flags_off = off; off = pad4(off + n)
    quality_off = off; off = pad4(off + n)
    meat_title_off = off; off += n * 4
    meat_all_off = off; off += n * 4
    hero_t_lo_off = off; off += n * 4
    hero_t_hi_off = off; off += n * 4
    hero_a_lo_off = off; off += n * 4
    hero_a_hi_off = off; off += n * 4
    prot_title_off = off; off = pad4(off + n * 2)
    prot_all_off = off; off = pad4(off + n * 2)

    cook_arr = array.array("H")
    cook_arr.frombytes(raw[cook_off : cook_off + n * 2])
    meat_title_arr = array.array("I")
    meat_title_arr.frombytes(raw[meat_title_off : meat_title_off + n * 4])

    stats = Counter()
    samples: dict[str, list[str]] = {}

    def record(key: str, msg: str) -> None:
        stats[key] += 1
        arr = samples.setdefault(key, [])
        if len(arr) < 10:
            arr.append(msg)

    for i, rec in enumerate(dishes):
        name = rec[0]
        n_fold = fold_ascii(name)
        is_sweet = bool(raw[flags_off + i] & 1)
        d_ings = [ings[idx] for idx in rec[7]]
        ing_str = " ".join(d_ings)
        full_str = f"{n_fold} {ing_str}"

        # -------------------------------------------------------------------
        # 1. Vegetarian Flag Hygiene
        # -------------------------------------------------------------------
        old_veg = int(rec[5])
        has_meat_title = bool(RE_MEAT_TITLE.search(n_fold)) and not bool(RE_EXPLICIT_VEG_TITLE.search(n_fold))
        has_meat_ing = any(RE_MEAT_ING.search(x) and not RE_VEG_ING_FALSE_POS.search(x) for x in d_ings)
        if old_veg == 1 and (has_meat_title or has_meat_ing):
            rec[5] = 0
            record("veg_to_meat", f"[{i}] {name}")
        elif old_veg == 0 and not is_sweet and not has_meat_title and not has_meat_ing:
            # Only flip 0 -> 1 when dish has ZERO meat in title, ZERO meat in ingredients, AND ZERO animal protein bit in prot_all
            p_all = struct.unpack_from("<H", raw, prot_all_off + i * 2)[0]
            if (p_all & 0x087F) == 0:
                rec[5] = 1
                record("meat_to_veg", f"[{i}] {name}")

        # -------------------------------------------------------------------
        # 2. Category & Craft Synchronization
        # -------------------------------------------------------------------
        old_cat = int(raw[cat_off + i])
        old_lane = int(rec[10])
        old_probs = list(raw[craft_off + i * 7 : craft_off + (i + 1) * 7])

        # 2a. Explicit high-precision craft overrides (Cacio e Pepe, Bicol Express, Luosifen, Chicken Sukka)
        for rx, target_lane, target_mins in EXPLICIT_CRAFT_OVERRIDES:
            if rx.search(n_fold) and old_lane != target_lane:
                new_probs = rebuild_craft_probs(old_probs, old_lane, target_lane)
                raw[craft_off + i * 7 : craft_off + (i + 1) * 7] = bytes(new_probs)
                rec[10] = target_lane
                old_lane = target_lane
                old_probs = new_probs
                if target_mins is not None:
                    cook_arr[i] = target_mins
                    rec[4] = target_mins
                record("explicit_craft", f"[{i}] {name} -> {LANES[target_lane]}")
                break

        # 2b. True raw salads misclassified as cooked (check head before "with ..." so "Chicken Satay With Cucumber Salad" stays charred!)
        head_fold = re.sub(r"\s+(?:with|served\s+with|accompanied\s+by|alongside|on\s+a\s+bed\s+of|topped\s+with)\b.*$", "", n_fold) or n_fold
        if not is_sweet and old_lane != 0 and RE_TRUE_RAW_SALAD_OVERRIDE.search(head_fold) and not re.search(r"\b(ayam\s*bakar|bumbu\s*rujak|fried\s*papaya|warm)\b", head_fold):
            new_probs = rebuild_craft_probs(old_probs, old_lane, 0)
            raw[craft_off + i * 7 : craft_off + (i + 1) * 7] = bytes(new_probs)
            rec[10] = 0
            old_lane = 0
            if cook_arr[i] > 20:
                cook_arr[i] = 15
                rec[4] = 15
            record("true_salad_to_fresh", f"[{i}] {name}")

        # 2c. Sync cat_id when dish was falsely stuck in fresh_salad (11) or wrong category
        if not is_sweet:
            new_cat = old_cat
            if re.search(r"\bluosifen\b", n_fold):
                new_cat = CAT_IDX["noodle_soup"]
            elif re.search(r"\bcoffin\s*bread\b|\bdamper\b", n_fold):
                new_cat = CAT_IDX["flatbread_pizza_pancake"]
            elif re.search(r"\bkadhi\b", n_fold):
                new_cat = CAT_IDX["curry_stew_braise"]
            elif old_cat == CAT_IDX["fresh_salad"] and old_lane != 0:
                # Cooked dish stuck in fresh_salad category! Re-classify cleanly.
                matched_cat = None
                for c_idx, rx in RE_COOKED_NON_SALAD_CAT:
                    if rx.search(n_fold):
                        matched_cat = c_idx
                        break
                if matched_cat is None:
                    lane_to_cat = {1: 9, 2: 9, 3: 8, 4: 4, 5: 9, 6: 5}
                    matched_cat = lane_to_cat.get(old_lane, 9)
                new_cat = matched_cat
            if new_cat != old_cat:
                raw[cat_off + i] = new_cat
                record("cat_sync", f"[{i}] {name}: {CATS[old_cat]} -> {CATS[new_cat]}")

        # -------------------------------------------------------------------
        # 3. Fiery / Spice Hallucination Damping
        # -------------------------------------------------------------------
        old_fiery_q = int(raw[flav_off + i * 6 + 1])
        old_fiery = old_fiery_q / 255.0
        has_any_spice_heat = bool(RE_TRUE_CHILI_HEAT.search(full_str))
        has_strong_chili = bool(RE_STRONG_CHILI_ONLY.search(full_str))

        new_fiery_q = old_fiery_q
        if not is_sweet:
            if not has_any_spice_heat and old_fiery >= 0.30:
                # Zero chili/pepper/spice evidence anywhere -> cap hallucinated fiery!
                new_fiery_q = min(old_fiery_q, int(round(0.18 * 255)))
                record("fiery_zero_spice_cap", f"[{i}] {name}: {old_fiery:.2f} -> {new_fiery_q/255:.2f}")
            elif not has_strong_chili and old_fiery >= 0.42:
                # Only mild black pepper / mustard / generic ginger -> cap fiery at mild-medium (<= 0.28)
                new_fiery_q = min(old_fiery_q, int(round(0.28 * 255)))
                record("fiery_mild_pepper_cap", f"[{i}] {name}: {old_fiery:.2f} -> {new_fiery_q/255:.2f}")
        else:
            if not has_strong_chili and old_fiery >= 0.22:
                new_fiery_q = min(old_fiery_q, int(round(0.10 * 255)))
                record("fiery_sweet_cap", f"[{i}] {name}: {old_fiery:.2f} -> {new_fiery_q/255:.2f}")

        if new_fiery_q != old_fiery_q:
            raw[flav_off + i * 6 + 1] = new_fiery_q
            # Sync spiceLvl bits (bits 2-3 of cat_flags)
            fl = int(raw[flags_off + i])
            new_sl = 0 if (not has_any_spice_heat and new_fiery_q <= 48) else (1 if new_fiery_q <= 76 else (fl >> 2) & 3)
            raw[flags_off + i] = (fl & ~0x0C) | ((new_sl & 3) << 2)

        # -------------------------------------------------------------------
        # 4. Title-Meat Mask Conflict Cleanup (e.g. Sauerbraten Lamb Shanks)
        # -------------------------------------------------------------------
        old_mt = int(meat_title_arr[i])
        if old_mt & (1 << 4):  # has beef bit
            has_explicit_beef = bool(re.search(r"\b(beef|brisket|oxtail|ribeye|sirloin|boeuf|manzo|rind|gyu|steak)\b", n_fold))
            if not has_explicit_beef:
                for rx, clear_mask, required_bit in EXPLICIT_SPECIES_CLEANUP:
                    if rx.search(n_fold) and (old_mt & required_bit):
                        new_mt = old_mt & clear_mask
                        if new_mt != old_mt:
                            meat_title_arr[i] = new_mt
                            record("meat_mask_clean", f"[{i}] {name}: 0x{old_mt:x} -> 0x{new_mt:x}")
                        break

    print("=== FlavorNet-V12 Bundle Recalibration Summary ===")
    for k, v in stats.most_common():
        print(f"  {k:24s}: {v:5d}")
        for s in samples[k][:6]:
            print(f"      {s}")

    if args.apply:
        raw[cook_off : cook_off + n * 2] = cook_arr.tobytes()
        raw[meat_title_off : meat_title_off + n * 4] = meat_title_arr.tobytes()
        dishes_path.write_bytes(raw)
        atlas_path.write_text(json.dumps(atlas, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        print("\n✅ Wrote V12 recalibrated app/public/model/dishes.bin and app/public/model/atlas.json")
    else:
        print("\n(Dry run — pass --apply to write changes)")


if __name__ == "__main__":
    main()
