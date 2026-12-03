#!/usr/bin/env python3
"""
Recalibrate 7-lane thermal craft classifications (craft_idx & craft_probs) and
outlier active cook times across atlas.json and dishes.bin in app/public/model/.

Fixes systematic V11 classification bugs:
  1. Pickle / Toss Fresh garnish tags pulling hot cooked dishes (e.g. Hong Kong
     Clay Pot Rice, Beef Rouladen, Nashville Hot Chicken, Burgers, Enchiladas,
     Meatloaf, Patatas Bravas, Anticuchos, Xiaolongbao, Jambalaya) into Fresh & Raw.
  2. Side-dish / modifier clauses ("Fried Chicken with Spinach Salad", "Roasted
     Vegetable Clam Chowder", "Tempura Udon Soup", "Waldorf Salad Pie", "Key Lime
     Pie Ice Cream") overriding the dish's true head noun.
  3. Generic stews, claypots, steamed/boiled dishes, and baked vs fried overrides.
  4. Crushed 10-18m cook times on cooked dishes rescued from false Fresh & Raw,
     and inflated 80-230m cook times on quick sandwiches/wraps rescued from Simmer.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import re
import struct
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "app" / "public" / "model"

LANES = ["fresh", "skillet", "charred", "crisp", "brothy", "baked", "simmer"]
LANE_IDX = {name: i for i, name in enumerate(LANES)}

# Technique indices (matching atlas.json["techniques"]):
# 0:Simmer 1:Braise 2:Stir-Fry 3:Sear 4:Roast 5:Bake 6:Grill 7:Crisp-Fry
# 8:Steam 9:Poach 10:Boil 11:Emulsify 12:Glaze 13:Velvet 14:Marinate
# 15:Ferment 16:Pickle 17:Toss Fresh 18:Fold & Wrap 19:Char & Smoke
# 20:Reduce 21:Bloom Spices 22:Whip & Cream 23:Slow Stew
HOT_TECH_MASK = (
    (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) |
    (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 19) | (1 << 23)
)


def fold_ascii(s: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", str(s or ""))
        if not unicodedata.combining(ch)
    ).lower().strip()


# Split off trailing side-dish / garnish clauses so the main dish head governs lane!
RE_SIDE_SPLIT = re.compile(
    r"\s+(?:with|served\s+with|accompanied\s+by|alongside|on\s+a\s+bed\s+of|topped\s+with)\b.*$",
    re.I,
)

# --- High-precision Head-Noun & Thermal-Physics Patterns ---

RE_CHILLED_SWEET = re.compile(
    r"\b(ice\s*cream|icecream|gelato|sorbet|sherbet|granita|shaved\s*ice|bingsu|kakigori|"
    r"cendol|halo[- ]?halo|kulfi|semifreddo|sundae|paletas?|snow\s*cone|falooda|anmitsu|"
    r"tiramisu|mousse|parfait|panna\s*cotta|bavarois|bavarian\s*cream|trifle|posset|"
    r"syllabub|serradura|shrikhand|affogato|no[- ]?bake|chilled\s+(?:cake|pie|tart|pudding)|"
    r"banoffee|nog|eggnog|almond\s*tofu|annindofu)\b",
    re.I,
)
RE_FRIED_SWEET = re.compile(
    r"\b(churros?|donuts?|doughnuts?|beignets?|zeppole|bomboloni|sfin[cg]i|paczki|"
    r"oliebollen|lokma|loukoumades|jalebi|gulab\s*jamun|malpua|puff\s*puff|mandazi|"
    r"koeksister|picarones|bunuelos?|sopapillas?|malasadas?|fritters?|chebakia|"
    r"pisang\s*goreng|turon|hotteok|sel\s*roti|baursak)\b",
    re.I,
)
RE_SIMMER_SWEET = re.compile(
    r"\b(kheer|payasam|rice\s*pudding|arroz\s*con\s*leche|arroz\s*doce|sutlac|sutlaci|"
    r"firni|sheer\s*khurma|halwa|halva|bubur|pengat|kolak|mazamorra|dulce\s*de\s*leche|"
    r"cajeta|poached\s*pear|compote|gajar\s*halwa)\b",
    re.I,
)
RE_SKILLET_SWEET = re.compile(
    r"\b(pancakes?|crepes?|waffles?|french\s*toast|pain\s*perdu|blintz|syrniki|"
    r"poffertjes|kaiserschmarrn|bananas\s*foster)\b",
    re.I,
)

# Genuine Fresh & Raw / Chilled savory head nouns
RE_TRUE_FRESH_HEAD = re.compile(
    r"\b(salads?|salat|ensalada|slaws?|coleslaw|ceviche|cebiche|tiradito|aguachile|"
    r"kinilaw|kilawin|poisson\s*cru|ota\s*ika|kokoda|sashimi|poke|carpaccio|crudo|"
    r"tartare|yukhoe|basashi|tataki|kitfo|kibbeh\s*nayyeh|gravlax|gravadlax|lox|"
    r"stroganina|sugudai|gazpacho|salmorejo|ajoblanco|tarator|cacik|okroshka|"
    r"saltibarsciai|cold\s*borscht|vichyssoise|naengmyeon|hiyashi|zaru\s*soba|"
    r"zarusoba|cold\s*soba|cold\s*noodles?|bibim\s*guksu|kongguksu|liangpi|liang\s*mian|"
    r"som\s*t[au]m|larb|laab|nam\s*tok|yam\s*woon|yum\s*woon|yum\s*mamuang|"
    r"tabbouleh|fattoush|caprese|panzanella|nicoise|waldorf|caesar|kerabu|rojak|"
    r"gado[- ]?gado|pecel|urap|goi\s*cuon|goi\b|summer\s*rolls?|fresh\s*spring\s*rolls?|"
    r"hummus|baba\s*ganoush|mutabbal|labneh|muhammara|taramasalata|skordalia|tapenade|"
    r"guacamole|tzatziki|raita|kosambari|kachumber|kisir|salsa|pico\s*de\s*gallo|"
    r"chutney|relish|kimchi|sauerkraut|achar|atjar|tsukemono|curtido|escabeche|"
    r"giardiniera|pickled\b|maple\s*pickles?|dill\s*pickles?|bread\s*and\s*butter\s*pickles?|"
    r"cured\s+(?:tuna|salmon|fish|herring|mackerel|trout|cod|beef|pork|duck|egg|meat)|"
    r"lettuce|bruschetta|pan\s*con\s*tomate|smashed\s*avo|avocado\s*toast|tartine|smorrebrod|"
    r"sushi|nigiri|maki|chirashi|onigiri|kimbap|gimbap|musubi|california\s*rolls?|"
    r"seattle\s*rolls?|lobster\s*rolls?|crab\s*rolls?|crab\s*louis|herring\s*under|"
    r"deviled\s*eggs?|oysters?\s*(?:on\s*the\s*half|raw|mignonette)?|caviar|biltong|"
    r"smashed\s*cucumber|pai\s*huang\s*gua|sunomono|ohitashi|goma[- ]?ae|namul|"
    r"banchan|oi\s*muchim|kongnamul|chaat|bhel\s*puri|sev\s*puri|dahi\s*puri|"
    r"pani\s*puri|golgappa|papdi|pate|terrine|rillettes|meze|mezze|crudites?|"
    r"antipast[oi]|cheese\s*board|charcuterie|caponata|vitello\s*tonnato|"
    r"remoulade|aioli|chimichurri|zhoug|harissa|nam\s*prik|sambal|dip|spread|"
    r"chilled\s+(?:chicken|tofu|soup|noodle|shrimp|prawn|seafood|lobster|crab)|"
    r"marinated\s+(?:fish|salmon|herring|anchov|mackerel|olive|mushroom|artichoke)|"
    r"cold\s+(?:sesame|peanut|tofu|chicken|poached|soup)|raw\b|lomi\s*salmon|kelaguen)\b",
    re.I,
)

# Dishes that are NEVER Fresh & Raw even if they mention "salad", "pickle", or "fresh"
RE_NEVER_FRESH = re.compile(
    r"\b(clay\s*pot|claypot|stew|soup|chowder|bisque|ramen|pho|laksa|congee|jjigae|"
    r"curry|masala|rouladen|sarma|solyanka|rassolnik|encebollado|booyah|"
    r"meatloaf|casserole|lasagn[ae]|quiche|gratin|stromboli|calzone|pizza|"
    r"pie|pies|cake|cakes|cookie|cookies|brownie|brownies|bread|biscuits?|"
    r"empanadas?|enchiladas?|chimichangas?|burritos?|tacos?|fajitas?|quesadillas?|"
    r"nachos?|chalupas?|burgers?|hamburgers?|hot\s*dogs?|hotdogs?|chicago\s*dog|madison\s*dog|"
    r"sloppy\s*joe|po[' ]?boy|banh\s*mi|meatballs?|pork\s*chops?|dutch\s*baby|"
    r"stuffed\s+(?:potato|pepper|squash|cabbage|eggplant|tomato|chicken|pork|picanha)|"
    r"lobsterbake|blackened|patatas\s*bravas|anticuchos?|xiaolongbao|xiao\s*long\s*bao|"
    r"wonton|dumplings?|egg\s*rolls?|spring\s*rolls?|jambalaya|pilaf|pulao|biryani|"
    r"risotto|paella|arroz\s+(?:con|de|caldoso)|butadon|donburi|scallion\s*pancakes?|"
    r"fritters?|akara|llapingachos|tlacoyos|tigrillo|molotes|queso|calabacitas|"
    r"pasta|spaghetti|espaguetis?|tortellini|paccheri|ravioli|gnocchi|noodle\s*soup|"
    r"orecchiette|tagliatelle|pappardelle|bucatini|rigatoni|fusilli|farfalle|penne|macaroni|cavatelli|strozzapreti|trofie|pizzoccheri|malloreddus|"
    r"kulebyaka|sausage\s*(?:&|and)\s*peppers|boiled\s+.*lobster|steamed\s+(?:crab|clam|mussel|fish|chicken|dumpling)|"
    r"nashville\s*hot\s*chicken|fried\s+(?:chicken|catfish|fish|shrimp|pork|green\s*tomato(?:es)?|rice|noodle)|"
    r"poppers?|wings|chili\b(?!\s*salad)|chilli\b(?!\s*salad))\b",
    re.I,
)

RE_SIMMER_HEAD = re.compile(
    r"\b(clay\s*pot|claypot|stew|stews|ragout|ragu|braise|braised|bourguignon|"
    r"rendang|feijoada|cassoulet|osso\s*buco|goulash|gulyas|porkolt|sauerbraten|"
    r"tagine|tajine|nihari|haleem|rogan\s*josh|vindaloo|butter\s*chicken|"
    r"murgh\s*makhani|tikka\s*masala|korma|massaman|panang|(?:green|red|yellow|thai|indian|coconut|egg|goat|lamb|beef|chicken|pork|fish|shrimp|vegetable|chickpea|lentil|katsu|pakora)\s+curry|"
    r"\bcurry\b(?!.*(?:salad|skewer|wing|snack|puff|powder|paste|laksa|noodle\s*soup))|"
    r"gulai|kari|masak\s*lemak|asam\s*pedas|mole\s*(?:poblano|negro|rojo|verde)?|"
    r"birria|carnitas|cochinita\s*pibil|ropa\s*vieja|pot\s*roast|pot\s*au\s*feu|"
    r"choucroute|bigos|daube|carbonnade|stifado|blanquette|fesenjan|ghormeh\s*sabzi|"
    r"abgoosht|doro\s*wat|sega\s*wat|etouffee|moqueca|bo\s*kho|ca\s*kho|thit\s*kho|"
    r"hong\s*shao|dongpo|adobo|kaldereta|caldereta|kare[- ]?kare|bolognese|"
    r"chili\s*con\s*carne|texas\s*chili|santa\s*fe\s*chili|hot\s*dog\s*chili|"
    r"mafe|egusi|dal\s*makhani|chana\s*masala|rajma|sambar|oxtail|lamb\s*shank|"
    r"short\s*ribs?|biryani|plov|pilaf|pulao|jollof|thieboudienne|risotto|polenta|"
    r"khichdi|jambalaya|arroz\s+(?:con\s+pollo|de\s+marisco|con\s+mariscos|caldoso)|"
    r"rouladen|sarma|sarmale|golabki|stroganoff|paprikash|fricassee|cacciatore|"
    r"kedjenou|kavarma|caldeirada|ofada\s*stew|calabacitas)\b",
    re.I,
)

RE_BROTH_HEAD = re.compile(
    r"\b(soup|soups|chowder|bisque|broth|consomme|ramen|pho|laksa|khao\s*soi|"
    r"champon|tom\s*yum(?!\s+fried\s+rice)|tom\s*kha|sinigang|canh\s*chua|soto|bakso|rawon|"
    r"mohinga|thukpa|laghman|batchoy|hu\s*tieu|mi\s*quang|bun\s*bo|bun\s*rieu|"
    r"minestrone|borscht|bouillabaisse|cioppino|avgolemono|harira|mercimek|"
    r"bak\s*kut\s*teh|pozole|menudo|sancocho|ajiaco|caldo|sopa|zuppa|potage|"
    r"rasam|congee|jook|lugaw|arroz\s*caldo|jjigae|sundubu|samgyetang|seolleongtang|"
    r"galbitang|gamjatang|haejangguk|tinola|bulalo|gumbo|solyanka|rassolnik|"
    r"encebollado|booyah|hainanese\s*chicken|khao\s*man\s*gai|bai\s*qie\s*ji|"
    r"white\s*cut\s*chicken|poule\s*au\s*pot|xiao\s*long\s*bao|xiaolongbao|"
    r"dim\s*sum|har\s*gow|shumai|momo|buuz|steamed\s+(?:chicken|fish|crab|crabs|clam|clams|mussel|mussels|oyster|oysters|shrimp|prawn|dumpling|dumplings|bun|buns|pork|egg|tofu|bass|cod|salmon|snapper)|"
    r"boiled\s+(?:lobster|crab|shrimp|crawfish|crayfish|dumpling|dumplings|peanut|peanuts|pork|beef|chicken|egg|eggs)|"
    r"poached\s+(?:chicken|fish|salmon|cod|egg|eggs|shrimp|pork))\b",
    re.I,
)

RE_BAKED_HEAD = re.compile(
    r"\b(pavlova|croissant|panettone|stollen|brioche|babka|baklava|knafeh|kunafa|"
    r"strudel|tarte|tarts?|pies?|cakes?|cookies?|brownies?|macarons?|eclairs?|"
    r"profiteroles?|madeleines?|scones?|muffins?|focaccia|pizzas?|pide|lahmacun|"
    r"khachapuri|quiche|gratin|lasagn[ae]|pastitsio|moussaka|casserole|wellington|"
    r"peking\s*duck|roast\s+(?:duck|chicken|lamb|pork|beef|turkey|goose|veal|venison)|"
    r"lechon|cochinillo|porchetta|kleftiko|mechoui|char\s*siu|siu\s*yuk|"
    r"meatloaf|stromboli|calzone|spanakopita|borek|burek|tiropita|kulebyaka|"
    r"shepherd'?s?\s*pie|cottage\s*pie|pot\s*pie|en\s*croute|galette|clafoutis|"
    r"cobbler|crumble|souffle|cheesecake|creme\s*brulee|flan|pastel\s*de\s*nata|"
    r"egg\s*tart|dutch\s*baby|lobsterbake|enchiladas?|stuffed\s+(?:potato|pepper|squash|acorn\s*squash|mushroom)|"
    r"biscuits?|cornbread|bread|baguette|pretzel|bagel|sourdough|ciabatta|"
    r"\bbaked\b|oven[- ]?roasted)\b",
    re.I,
)

RE_CHAR_HEAD = re.compile(
    r"\b(satay|sate|yakitori|souvlaki|kebabs?|kabobs?|kababs?|skewers?|anticuchos?|"
    r"shashlik|shish|adana|koft[ae]|suya|brochettes?|churrasco|asado|picanha|"
    r"carne\s*asada|bulgogi|galbi|kalbi|samgyeopsal|jerk\s+(?:chicken|pork|beef|fish|shrimp)|"
    r"tandoori|tikka(?!\s+masala)|pollo\s*a\s*la\s*brasa|inihaw|inasal|ikan\s*bakar|"
    r"ayam\s*bakar|ayam\s*percik|al\s*pastor|smoked\s+(?:brisket|ribs|pork|chicken|turkey|duck|sausage)|"
    r"pulled\s*pork|barbecue|bbq|pork\s*ribs|baby\s*back\s*ribs|spare\s*ribs|"
    r"char[- ]?grilled|flame[- ]?grilled|braai|nyama\s*choma|mishkaki|\bgrilled\b)\b",
    re.I,
)

RE_CRISP_HEAD = re.compile(
    r"\b(tonkatsu|katsu(?!\s+curry)|schnitzel|milanesa|cotoletta|fish\s*and\s*chips|"
    r"karaage|tempura|nashville\s*hot\s*chicken|korean\s*fried|yangnyeom|ayam\s*goreng|"
    r"ayam\s*penyet|crispy\s*pata|fritto\s*misto|pakora(?!\s*curry)|bhaji|samosas?|"
    r"empanadas?|coxinha|arancini|croquettes?|croquetas|korokke|falafel|"
    r"spring\s*rolls?|egg\s*rolls?|lumpia|chimichangas?|calamari|chicharron|"
    r"tostones|patacones|kushikatsu|patatas\s*bravas|fritters?|akara|poppers?|"
    r"fried\s+(?:chicken|catfish|fish|shrimp|prawn|pork|green\s*tomato(?:es)?|oysters?|clams?|tofu|egg|eggs|plantains?|wontons?|dumplings?|calamari|cod|snapper|tilapia|perch|trout)|"
    r"deep[- ]?fried|wings|crispy\s+(?:chicken|pork|duck|fish|tofu|beef|shrimp|potato|skin))\b",
    re.I,
)

RE_SKILLET_HEAD = re.compile(
    r"\b(pad\s*thai|pad\s*see\s*ew|pad\s*kee\s*mao|drunken\s*noodles?|char\s*kway\s*teow|"
    r"chow\s*mein|lo\s*mein|chow\s*fun|yakisoba|yaki\s*udon|mee\s*goreng|mi\s*goreng|"
    r"nasi\s*goreng|fried\s*rice|arroz\s*chaufa|chaufa|khao\s*pad|chahan|yakimeshi|"
    r"japchae|dan\s*dan|zhajiangmian|jajangmyeon|cacio\s*e\s*pepe|carbonara|"
    r"aglio\s*e\s*olio|alfredo|pesto\s*pasta|amatriciana|puttanesca|arrabbiata|"
    r"vodka\s*pasta|tortellini|espaguetis?|paccheri|ravioli|pasta|spaghetti|linguine|fettuccine|penne|"
    r"orecchiette|tagliatelle|pappardelle|bucatini|rigatoni|fusilli|farfalle|macaroni|cavatelli|strozzapreti|trofie|pizzoccheri|malloreddus|"
    r"pad\s*kra\s*pao|thai\s*basil|lomo\s*saltado|kung\s*pao|mongolian\s*beef|"
    r"beef\s*and\s*broccoli|ginger\s*scallion|pepper\s*steak|bokkeum|jeyuk|dakgalbi|"
    r"shakshuka|menemen|omelet|omelette|frittata|huevos|chilaquiles|okonomiyaki|"
    r"jeon|pajeon|banh\s*xeo|dosa|pancakes?|crepes?|scallion\s*pancakes?|"
    r"quesadillas?|fajitas?|tacos?|burritos?|chalupas?|nachos?|burgers?|hamburgers?|"
    r"hot\s*dogs?|hotdogs?|chicago\s*dog|madison\s*dog|sloppy\s*joe|"
    r"sandwich(?:es)?|panini|banh\s*mi|po[' ]?boy|philly\s*sub|"
    r"scampi|al\s*ajillo|piccata|saltimbocca|marsala|paella|bibimbap|butadon|"
    r"stir[- ]?fry|stir[- ]?fried|wok|blackened|pan[- ]?seared|skillet|"
    r"sausage\s*(?:&|and)\s*peppers|pork\s*chops?|meatballs?|llapingachos|tlacoyos|"
    r"tigrillo|molotes|queso|vindaye|khua\s*kling)\b",
    re.I,
)

# Quick-time dishes whose cook times should never be >45m (e.g. sandwiches rescued from simmer!)
RE_QUICK_HANDHELD = re.compile(
    r"\b(sandwich(?:es)?|panini|banh\s*mi(?!\s+bo\s+kho)|hot\s*dogs?|hotdogs?|chicago\s*dog|"
    r"burgers?|hamburgers?|tacos?|quesadillas?|chalupas?|nachos?|po[' ]?boy|wraps?|sub)\b",
    re.I,
)

# Typical median cook time per lane (used ONLY when rescuing a dish whose time was clearly wrong)
LANE_DEFAULT_MINS = [14, 24, 30, 26, 40, 50, 70]


def pick_cooked_lane(
    full_fold: str,
    head_fold: str,
    fmt: int,
    t_mask: int,
    is_sweet: bool,
    old_probs: list[int],
) -> int:
    """Pick the best non-fresh cooked lane (1..6) using head-noun physics + techniques + model prior."""
    if is_sweet:
        if RE_FRIED_SWEET.search(head_fold) or RE_FRIED_SWEET.search(full_fold):
            return LANE_IDX["crisp"]
        if RE_SIMMER_SWEET.search(head_fold) or RE_SIMMER_SWEET.search(full_fold):
            return LANE_IDX["simmer"]
        if RE_SKILLET_SWEET.search(head_fold):
            return LANE_IDX["skillet"]
        return LANE_IDX["baked"]

    # Explicit head-noun overrides in strict precedence order
    # 1. Explicit "Baked ..." or savory pie/quiche/lasagna head overrides inner fillings (e.g. Stroganoff Pies, Baked Buffalo Wings)
    if re.search(r"\b(baked|oven[- ]?baked|pies?|quiche|lasagn[ae]|meatloaf|casserole)\b", head_fold) and not RE_BROTH_HEAD.search(head_fold):
        return LANE_IDX["baked"]

    # 2. Soups / Ramen / Pho / Chowders / Congee / Steamed & Boiled head nouns
    #    (guard against "Tom Yum Fried Rice" or "Clam Chowder Quiche" or "Onion Soup Sandwich")
    if RE_BROTH_HEAD.search(head_fold) and not re.search(
        r"\b(fried\s*rice|quiche|pie|cake|sandwich|salad|burger|taco)\b", head_fold
    ):
        return LANE_IDX["brothy"]

    # 3. Claypots, Stews, Curries, Braises, Rouladen, Sarma, Chili, Jambalaya, Arroz con Pollo
    if RE_SIMMER_HEAD.search(head_fold) and not re.search(
        r"\b(salad|sandwich|burger|taco|quiche|pie|cake|wings|skewer|empanada)\b", head_fold
    ):
        # Dry curry / stir-fry curry exception
        if re.search(r"\b(khua\s*kling|dry\s*curry)\b", head_fold):
            return LANE_IDX["skillet"]
        # Grilled curry skewers
        if re.search(r"\b(grilled|skewers?|on\s+a\s+stick)\b", head_fold):
            return LANE_IDX["charred"]
        return LANE_IDX["simmer"]

    # 4. Crisp & Fried head nouns (Fried Chicken, Fried Catfish, Empanadas, Egg Rolls, Patatas Bravas, Fritters, etc.)
    if RE_CRISP_HEAD.search(head_fold) and not re.search(
        r"\b(fried\s*rice|fried\s*noodle|stir[- ]?fried|nasi\s*goreng|mee\s*goreng|mi\s*goreng|char\s*kway\s*teow)\b",
        head_fold,
    ):
        return LANE_IDX["crisp"]

    # 5. Charred & Grilled head nouns (Anticuchos, Satay, Kebabs, BBQ, Grilled Steak/Chicken, etc.)
    if RE_CHAR_HEAD.search(head_fold) and not re.search(r"\b(casserole|soup|chowder|stew)\b", head_fold):
        return LANE_IDX["charred"]

    # 6. Baked & Roasted head nouns (Meatloaf, Lasagna, Quiche, Pizza, Enchiladas, Pie, Cake, Stuffed Potato/Squash, etc.)
    if RE_BAKED_HEAD.search(head_fold) and not re.search(
        r"\b(stir[- ]?fry|soup|broth|chowder|ramen|pho|laksa|noodle\s*soup)\b", head_fold
    ):
        return LANE_IDX["baked"]

    # 7. Skillet / Wok / Handheld / Pasta head nouns (Burgers, Tacos, Hot Dogs, Sandwiches, Pasta, Stir-Fry, Blackened, etc.)
    if RE_SKILLET_HEAD.search(head_fold):
        return LANE_IDX["skillet"]

    # Technique + format + neural prior fallback strictly across cooked lanes 1..6
    sc = [0.0] * 7
    sc[0] = -1e9
    for k in range(1, 7):
        sc[k] += (old_probs[k] / 255.0) * 0.9

    if t_mask & ((1 << 2) | (1 << 3) | (1 << 13)): sc[1] += 0.95
    if t_mask & (1 << 12): sc[1] += 0.35
    if t_mask & ((1 << 6) | (1 << 19)): sc[2] += 1.05
    if t_mask & (1 << 7): sc[3] += 1.05
    if t_mask & ((1 << 8) | (1 << 9) | (1 << 10)): sc[4] += 0.85
    if t_mask & ((1 << 4) | (1 << 5)): sc[5] += 0.95
    if t_mask & ((1 << 1) | (1 << 23)): sc[6] += 1.05
    if t_mask & ((1 << 0) | (1 << 20)): sc[6] += 0.60; sc[4] += 0.25

    if fmt in (9, 13, 4): sc[1] += 0.55
    elif fmt == 7: sc[2] += 0.65
    elif fmt == 8: sc[3] += 0.65
    elif fmt == 1: sc[4] += 0.80
    elif fmt == 2: sc[1] += 0.45; sc[4] += 0.25
    elif fmt == 3: sc[6] += 0.50; sc[1] += 0.25
    elif fmt in (14, 15, 5): sc[5] += 0.60
    elif fmt == 0: sc[6] += 0.80
    elif fmt == 10: sc[6] += 0.65; sc[5] += 0.30

    return max(range(1, 7), key=lambda k: sc[k])


def classify_dish(
    name: str,
    fmt: int,
    t_mask: int,
    is_sweet: bool,
    old_lane: int,
    old_probs: list[int],
    old_cook: int,
) -> Tuple[int, int, Optional[str]]:
    """Return (new_lane, new_cook_mins, reason_or_None)."""
    full_fold = fold_ascii(name)
    head_fold = RE_SIDE_SPLIT.sub("", full_fold).strip() or full_fold

    # 1. Chilled / Frozen / No-Bake Sweet Override (fixes "Key Lime Pie Ice Cream", "Cheesecake Icecream", "Tiramisu Ice Cream Parfait")
    if is_sweet and RE_CHILLED_SWEET.search(head_fold):
        if old_lane != 0:
            return 0, min(old_cook, 20), "chilled_sweet_head"
        return old_lane, old_cook, None

    # 2. Strict Fresh & Raw Gate: rescue ANY misclassified cooked dish out of lane 0!
    if old_lane == 0:
        is_never = bool(RE_NEVER_FRESH.search(head_fold))
        is_true_fresh = bool(RE_TRUE_FRESH_HEAD.search(head_fold))
        is_chilled_sw = is_sweet and bool(RE_CHILLED_SWEET.search(full_fold))
        has_hot_tech = bool(t_mask & HOT_TECH_MASK)

        # Case A: Head noun explicitly forbids Fresh & Raw (e.g. Clay Pot Rice, Fried Chicken with Salad, Meatloaf, Burger, Enchilada, Rouladen, Pizza, Stew, Soup)
        # Exception: genuine salad/slaw/ceviche/sashimi/poke whose head is literally a salad/cold dish (e.g. "Tortellini Salad a La Vermont", "Chicken and Papaya Salad")
        head_is_salad = bool(
            re.search(
                r"\b(salad|salat|ensalada|slaw|coleslaw|ceviche|sashimi|poke|crudo|tartare|carpaccio|gazpacho|hummus|chutney|pickles?|kimchi|ice\s*cream|gelato|sorbet|parfait|mousse|tiramisu|trifle|sundae)\b",
                head_fold,
            )
        ) and not re.search(r"\b(pie|pies|cake|cakes|soup|stew|sandwich|burger|taco|fried\s+papaya\s+salad|wok\s+fried\s+ahi\s+poke\s+salad)\b", head_fold)
        if is_chilled_sw:
            return old_lane, old_cook, None
        if head_is_salad:
            return old_lane, old_cook, None

        if is_never or (not is_true_fresh and (has_hot_tech or fmt not in (11, 12))):
            new_lane = pick_cooked_lane(full_fold, head_fold, fmt, t_mask, is_sweet, old_probs)
            new_cook = old_cook
            # Rescued from false Fresh & Raw -> un-crush artificially clamped 10-18m cook times
            if re.search(r"\b(clay\s*pot|claypot)\b", full_fold):
                new_cook = max(old_cook, 45)
            elif RE_QUICK_HANDHELD.search(head_fold):
                new_cook = max(15, min(old_cook if old_cook >= 15 else 20, 30))
            elif old_cook <= 22:
                new_cook = max(old_cook, LANE_DEFAULT_MINS[new_lane])
            return new_lane, int(new_cook), "rescued_from_fresh"

        return old_lane, old_cook, None

    # 3. Cross-lane fixes for obvious cooked-lane mismatches!

    # 3a. Claypot dishes in wrong lane
    if re.search(r"\b(clay\s*pot|claypot)\b", head_fold) and old_lane not in (6, 5, 1):
        return 6, max(old_cook, 45), "claypot_to_simmer"

    # 3b. Stews outside simmer/brothy (fixes 100+ stews stuck in crisp/charred/skillet!)
    if re.search(r"\bstew\b", head_fold) and old_lane not in (6, 4):
        return 6, max(old_cook, 60), "stew_to_simmer"

    # 3c. Soups / Chowders / Bisques / Ramen / Pho / Laksa / Congee stuck in baked/charred/crisp/skillet
    if (
        re.search(r"\b(soup|chowder|bisque|ramen|pho|laksa|congee|bouillabaisse|borscht|minestrone|gumbo|pozole|menudo)\b", head_fold)
        and not re.search(r"\b(quiche|pie|cake|sandwich|salad|fried\s*rice|burger|taco)\b", head_fold)
        and old_lane not in (4, 6)
    ):
        return 4, max(old_cook, 25), "soup_to_brothy"

    # 3d. Explicit Boiled / Steamed / Poached dishes stuck in crisp/charred/baked/skillet
    if (
        re.search(r"\b(boiled|steamed|poached)\b", head_fold)
        and not re.search(r"\b(salad|fried|baked|roasted|grilled|bbq|cake|pudding|bread|pie)\b", head_fold)
        and old_lane not in (4, 6)
    ):
        return 4, old_cook, "steam_boil_to_brothy"

    # 3e. Explicit "Baked ..." dishes stuck in crisp (e.g. Baked Buffalo Wings)
    if re.search(r"\bbaked\b", head_fold) and old_lane == 3:
        return 5, old_cook, "baked_over_crisp"

    # 3f. Meatloaf / Casserole / Lasagna / Quiche stuck in non-baked
    if (
        re.search(r"\b(meatloaf|casserole|lasagn[ae]|quiche)\b", head_fold)
        and not re.search(r"\bsoup\b", head_fold)
        and old_lane != 5
    ):
        return 5, max(old_cook, 45), "baked_head_override"

    # 3g. Fried Rice / Stir-Fry Noodles stuck in brothy (e.g. Tom Yum Fried Rice)
    if (
        re.search(r"\b(fried\s*rice|nasi\s*goreng|mee\s*goreng|mi\s*goreng|char\s*kway\s*teow|pad\s*thai|chow\s*mein|lo\s*mein|yakisoba)\b", head_fold)
        and old_lane == 4
    ):
        return 1, old_cook, "stirfry_over_brothy"

    # 3h. Blackened / Pan-Seared dishes stuck in simmer/baked
    if re.search(r"\b(blackened|pan[- ]?seared)\b", head_fold) and old_lane in (5, 6):
        return 1, min(old_cook, 30), "seared_to_skillet"

    # 3i. Sandwiches / Wraps / Burgers stuck in Slow Simmer (e.g. Aegean Island Ham Sandwich 230m!)
    if RE_QUICK_HANDHELD.search(head_fold) and old_lane == 6:
        if not re.search(r"\b(stroganoff|bo\s*kho|stew|soup|chili|pot\s*roast|pulled\s*pork|carnitas|birria|brisket)\b", full_fold):
            return 1, min(old_cook, 25), "sandwich_out_of_simmer"

    # 3j. Salad dishes stuck in charred/crisp/simmer when head actually ends with "salad"
    if (
        re.search(r"\bsalad\b\s*$", head_fold)
        and not re.search(r"\b(fried\s*papaya|warm\s+bacon)\b", head_fold)
        and old_lane in (2, 3, 6)
        and old_cook <= 25
    ):
        return 0, min(old_cook, 20), "salad_head_to_fresh"

    # 3k. Curry head stuck in crisp (e.g. Chicken Katsu Curry, Coconut Egg Curry with Crispy Shallots, Pakora Curry)
    if (
        re.search(r"\bcurry\b", head_fold)
        and not re.search(r"\b(wings|skewers?|snacks?|puffs?|salad)\b", head_fold)
        and old_lane == 3
    ):
        return 6, max(old_cook, 35), "curry_over_crisp"

    return old_lane, old_cook, None


def rebuild_craft_probs(old_probs: list[int], old_lane: int, new_lane: int) -> list[int]:
    """Update quantized 7-lane probability row so argmax == new_lane with realistic distribution."""
    p = [max(1.0, float(v)) for v in old_probs]
    if old_lane == 0 and new_lane != 0:
        # Suppress false Fresh & Raw probability
        p[0] = min(p[0], 6.0)
    else:
        p[old_lane] *= 0.35
    # Make new_lane clearly dominant while preserving secondary soft craft affinity
    p[new_lane] = max(p[new_lane], sum(p) * 1.45, 160.0)
    total = sum(p)
    out = [max(1, min(255, int(round(255.0 * v / total)))) for v in p]
    # Guarantee strict argmax == new_lane
    best_other = max(out[k] for k in range(7) if k != new_lane)
    if out[new_lane] <= best_other:
        out[new_lane] = min(255, best_other + 10)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="Write updated atlas.json and dishes.bin")
    args = ap.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"

    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dishes = atlas["dishes"]
    n = len(dishes)

    raw = bytearray(dishes_path.read_bytes())
    magic, n_d, d_soul, n_flav, n_arch, flags = struct.unpack_from("<6I", raw, 0)
    assert magic == 0x39485344 and n_d == n, f"Header mismatch: 0x{magic:x}, n_d={n_d}, n={n}"

    def pad4(o: int) -> int:
        return (o + 3) & ~3

    off = 24
    off = pad4(off + n * d_soul)
    off += n * 4
    off = pad4(off + n * n_flav)
    off = pad4(off + n)
    off = pad4(off + n)
    off = pad4(off + n * 20)
    off = pad4(off + n)
    (d_core,) = struct.unpack_from("<I", raw, off)
    off += 4
    off = pad4(off + n * d_core)
    off += n * 4
    craft_off = off
    off = pad4(off + n * 7)
    cook_off = off
    off = pad4(off + n * 2)
    off = pad4(off + n)  # cat_id
    off = pad4(off + n)  # cat_subfmt
    flags_off = off

    cook_arr = array.array("H")
    cook_arr.frombytes(raw[cook_off : cook_off + n * 2])

    transitions = Counter()
    reasons = Counter()
    examples: dict[tuple[str, str], list[str]] = {}
    changed = 0

    for i, rec in enumerate(dishes):
        name = rec[0]
        fmt = int(rec[2])
        old_cook = int(cook_arr[i])
        old_lane = int(rec[10])
        is_sweet = bool(raw[flags_off + i] & 1)
        t_mask = 0
        for ti in rec[8]:
            t_mask |= 1 << int(ti)
        old_probs = list(raw[craft_off + i * 7 : craft_off + (i + 1) * 7])

        new_lane, new_cook, reason = classify_dish(
            name=name,
            fmt=fmt,
            t_mask=t_mask,
            is_sweet=is_sweet,
            old_lane=old_lane,
            old_probs=old_probs,
            old_cook=old_cook,
        )

        if new_lane != old_lane or new_cook != old_cook:
            changed += 1
            key = (LANES[old_lane], LANES[new_lane])
            transitions[key] += 1
            reasons[reason or "other"] += 1
            examples.setdefault(key, []).append(f"[{i}] {name} ({old_cook}m -> {new_cook}m, {reason})")

            if args.apply:
                new_probs = rebuild_craft_probs(old_probs, old_lane, new_lane) if new_lane != old_lane else old_probs
                raw[craft_off + i * 7 : craft_off + (i + 1) * 7] = bytes(new_probs)
                cook_arr[i] = new_cook
                rec[4] = new_cook
                rec[10] = new_lane
        elif args.apply:
            # Also guarantee argmax(craft_probs) matches atlas rec[10] on the 8 pre-existing ties
            if max(range(7), key=lambda k: old_probs[k]) != old_lane:
                new_probs = rebuild_craft_probs(old_probs, old_lane, old_lane)
                raw[craft_off + i * 7 : craft_off + (i + 1) * 7] = bytes(new_probs)

    print(f"Total recalibrated dishes: {changed:,} / {n:,} ({100.0 * changed / n:.2f}%)")
    print("\nBy reason:")
    for r, cnt in reasons.most_common():
        print(f"  {r:24s}: {cnt:4d}")

    print("\nBy transition:")
    for (ol, nl), cnt in transitions.most_common():
        print(f"  {ol:8s} -> {nl:8s} : {cnt:4d}")
        for ex in examples[(ol, nl)][:6]:
            print(f"      {ex}")

    if args.apply:
        raw[cook_off : cook_off + n * 2] = cook_arr.tobytes()
        dishes_path.write_bytes(raw)
        atlas_path.write_text(json.dumps(atlas, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        print("\n✅ Wrote updated app/public/model/dishes.bin and app/public/model/atlas.json")
    else:
        print("\n(Dry run — pass --apply to write changes)")


if __name__ == "__main__":
    main()
