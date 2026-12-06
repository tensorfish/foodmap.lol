#!/usr/bin/env python3
"""
FlavorNet-V15 Round 1 P0 Data & Taxonomy Repair Pipeline
(Pure Python 3 stdlib only; idempotent; operates on app/public/model/atlas.json + dishes.bin)

Repairs 4 systemic P0 defects in the live V14 catalog:
  1. Re-classifies corrupted archetypes caused by the stale 8-slot `fmt_idx` bug in
     `ml/multilingual_vocab.py` (especially Slow Braise -> stuffed_pastry_pie,
     Wok & Glazed -> dumpling, Crisp & Fried -> flatbread_pizza, Taco & Wrap ->
     grilled_skewer_bbq, Dumpling -> rich_curry_stew, Charred & Grilled ->
     roasted_meat_poultry, Flatbread -> fried_crispy_cutlet, non-seafood Baked ->
     seafood_stew_roast), repairs the poisoned `baked_savory_pie_gratin` lineage
     (~1,669 dishes) and other shifted lineages, and syncs the `course` field.
  2. Clears false German-Rind beef bitmask (`meat_all/meat_title` bit 4 = 16,
     `prot_all/prot_title` bit 2 = 4) on citrus/melon/cheese/pork `rind` dishes
     and restores `veg=1` on `Suji Halwa Fiji Style with Almonds & Orange Rind`.
  3. Fixes explicit meat/seafood dishes wrongly marked `veg=1` (while strictly
     preserving true vegetarian dishes and benchmark anchors like Caesar Salad,
     and clearing false beef masks on Chanterelle Goulash).
  4. Fixes paneer/cheese/vegetable kofta and vegetarian dishes with mismatched
     meat `base` (`Beef & Lamb` / `Pork` / `Seafood`) or false `veg=0` / protein masks.

Usage:
  python3 ml/v15_round1_p0_fixes.py                  # Dry-run diagnostics
  python3 ml/v15_round1_p0_fixes.py --apply          # Apply fixes to atlas.json & dishes.bin
  python3 ml/v15_round1_p0_fixes.py --apply --sync-rice-course  # Also sync cat=rice_grain_dish -> course=1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
MODEL_DIR = ROOT / "app" / "public" / "model"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clean_dataset_v14 import CATS, CAT_IDX, DishesBin, fold_ascii


# ---------------------------------------------------------------------------
# 1. Fixed Archetype Classifier (aligned 1:1 with ml/taxonomy.py 16 formats & 8 bases)
# ---------------------------------------------------------------------------

ARCHETYPES_24 = [
    "dumpling",                 # 0
    "noodle_soup",              # 1
    "stir_fry_noodle",          # 2
    "dry_pasta",                # 3
    "rich_curry_stew",          # 4
    "clear_soup_broth",         # 5
    "rice_pilaf_biryani",       # 6
    "grilled_skewer_bbq",       # 7
    "roasted_meat_poultry",     # 8
    "fried_crispy_cutlet",      # 9
    "flatbread_pizza",          # 10
    "stuffed_pastry_pie",       # 11
    "raw_cured_ceviche",        # 12
    "fresh_salad_slaw",         # 13
    "dip_mezze_spread",         # 14
    "porridge_congee",          # 15
    "braised_legume_dal",       # 16
    "seafood_stew_roast",       # 17
    "egg_savory_pancake",       # 18
    "taco_wrap_roll",           # 19
    "sweet_cake_tart",          # 20
    "sweet_fried_pastry",       # 21
    "chilled_custard_pudding",  # 22
    "cookie_confection",        # 23
]
ARCH_IDX = {aid: i for i, aid in enumerate(ARCHETYPES_24)}

LEGUME_INGS = {
    "lentil", "red lentil", "yellow lentil", "black lentil", "urad dal", "toor dal",
    "moong dal", "masoor dal", "chana dal", "chickpea", "black bean", "kidney bean",
    "pinto bean", "white bean", "cannellini bean", "fava bean", "split pea", "mung bean",
    "black-eyed pea", "navy bean", "lima bean", "soybean", "dal", "beans", "pea",
}

NOODLE_INGS = {
    "ramen noodle", "rice noodle", "udon", "soba", "egg noodle", "glass noodle", "noodle",
}

PASTA_INGS = {
    "pasta", "parmesan", "pecorino", "ricotta", "mozzarella", "tomato sauce", "spaghetti",
    "penne", "macaroni", "rigatoni", "fettuccine", "linguine", "orecchiette", "tagliatelle",
}

SEAFOOD_TITLE_RE = re.compile(
    r"\b(fish|salmon|tuna|cod|haddock|halibut|trout|bass|branzino|snapper|mackerel|"
    r"sardines?|anchov\w*|herring|catfish|tilapia|eel|unagi|shrimp|prawns?|crabs?|"
    r"lobsters?|clams?|mussels?|oysters?|scallops?|squid|calamari|calamares|sepia|"
    r"octopus|pulpo|polpo|seafood|hilsa|ilish|chingri|camarao|camaron|camarones|"
    r"bacalhau|bacalao|pescado|poisson|peixe|ikan|pomfret|carp|perch|sole|flounder|"
    r"monkfish|bream|turbot|barramundi|pollock|cuttlefish|crawfish|crayfish|"
    r"langoustine|scampi|roe|caviar|bottarga|arctic char|sea urchin|uni|lambi|conch|"
    r"bouillabaisse|cioppino|moqueca|cotriade|clambake|garudhiya|mas huni)\b",
    re.I,
)

SAVORY_PIE_TITLE_RE = re.compile(
    r"\b(empanadas?|empadas?|samosas?|past(?:y|ies)|meat pies?|pot pies?|"
    r"shepherd'?s pie|cottage pie|tourtiere|spanakopita|tiropita|boreks?|bureks?|"
    r"banitsa|gibanica|khachapuri|pirozhki|pirogi|kulebyaka|coulibiac|rybnik|"
    r"kalitki|elesh|vak[- ]balesh|echpochmak|gubadiya|samsas?|sambusas?|khuushuur|"
    r"chebureki|pastilla|bastilla|b'stilla|briouat|quiche|galette|vol[- ]au[- ]vent|"
    r"wellington|en croute|calzones?|stromboli|saltenas?|pastel de choclo|coxinha|"
    r"pastel de feira|hand pies?|sausage rolls?|pepperoni rolls?|knish|kolache|"
    r"curry puffs?|karipap|fataer|fatayer|sfiha|kibbeh|savory pie|savoury pie|"
    r"cheese pie|spinach pie|chicken pie|beef pie|pork pie|fish pie|steak pie|"
    r"pie\b|gratin|casserole|moussaka|pastitsio|clafoutis|tart\b|tarte\b|strudel)\b",
    re.I,
)

# High-precision structural title rules (excluding generic bare-meat catchall)
SWEET_ARCH_RULES: list[tuple[str, re.Pattern]] = [
    ("chilled_custard_pudding", re.compile(
        r"\b(pudding|custard|flan|creme brulee|panna cotta|tiramisu|mousse|gelato|"
        r"ice cream|sorbet|kulfi|kheer|payasam|rasmalai|bingsu|halo[- ]halo|cendol|"
        r"ais kacang|mishti doi|sutlac|sholeh zard|bastani|trifle|parfait|posset|"
        r"zabaglione|clafoutis|cheesecake|rice pudding|bread pudding|malva pudding|"
        r"sticky toffee|leche flan|crema catalana|suspiro|tembleque|mahalabia|"
        r"muhallebi|riz au lait|risalamande|skyr|kuerchekh|pudim|quindim|arroz doce)\b",
        re.I,
    )),
    ("sweet_fried_pastry", re.compile(
        r"\b(churros?|beignets?|donuts?|doughnuts?|jalebi|gulab jamun|lokma|"
        r"loukoumades|zeppole|paczki|bortsoki|baursak|chak[- ]chak|boortsog|"
        r"bunuelos?|sopapillas?|hotteok|taiyaki|pisang goreng|puff puff|chin chin|"
        r"koeksister|vetkoek|malasada|funnel cake|cannoli|sfogliatella|baklava|"
        r"knafeh|kunafa|kunefe|qatayef|strudel|croissant|brioche|danish|eclair|"
        r"profiterole|galette|babka|stollen|kanelbullar|korvapuusti|cardamom bun|"
        r"concha|pan dulce|pasteles? de nata|egg tart|pineapple tart|mooncake|"
        r"kuih|kue|kueh|ondeh|klepon|mochi|daifuku|dorayaki|tangyuan|turon|fritters?)\b",
        re.I,
    )),
    ("cookie_confection", re.compile(
        r"\b(cookies?|biscuits?|shortbread|biscotti|macarons?|brownies?|fudge|"
        r"truffles?|halwa|halva|helva|ladoo|laddu|barfi|burfi|sandesh|rasgulla|"
        r"alfajores|brigadeiro|beijinho|maamoul|lokum|marzipan|pryanik|pastila|"
        r"churchkhela|biscochitos|benne wafer|nanaimo bar|anzac|lamington|scones?|"
        r"muffins?|madeleines?|financiers?|cantucci|speculoos|lebkuchen|pfeffernusse|"
        r"polvoron|mantecados|tuile|palmier|kisses)\b",
        re.I,
    )),
    ("sweet_cake_tart", re.compile(
        r"\b(cakes?|tortes?|tarts?|tarte|pies?|cobbler|crumble|crisp|pavlova|chiffon|"
        r"castella|pandan cake|bibingka|bebinca|basbousa|revani|melktert|milk tart|"
        r"butter tart|sugar pie|shoofly|tres leches|chocoflan|sachertorte|medovik|"
        r"napoleon|sernik|makowiec|kugelhopf|panettone|galaktoboureko|banoffee|kuchen)\b",
        re.I,
    )),
]

SAVORY_ARCH_RULES: list[tuple[str, re.Pattern]] = [
    ("dumpling", re.compile(
        r"\b(dumplings?|gyoza|jiaozi|wontons?|xiao long bao|baozi|bao\b|dim sum|"
        r"shumai|siu mai|har gow|pierogi|pelmeni|vareniki|varenyky|manti|manty|"
        r"khinkali|momos?|buuz|buuzy|berigi|dushbara|chuchvara|ravioli|tortellini|"
        r"agnolotti|gnocchi|knodel|knoedel|maultaschen|koldunai|cepelinai|pyzy|"
        r"kopytka|manduguk|mandu|potstickers?|kreplach|modak|kuzhi paniyaram|"
        r"tamales?|hallaca|humita|pasteles|pamonha|zongzi|banh bot loc|banh bao|"
        r"nikuman|pitha)\b",
        re.I,
    )),
    ("noodle_soup", re.compile(
        r"\b(ramen|pho\b|laksa|khao soi|bun bo|hu tieu|mi quang|cao lau|"
        r"wonton soup|noodle soup|udon soup|soba soup|soto mie|bakso|mami|batchoy|"
        r"lomi|mohinga|ohn no khao swe|thukpa|thenthuk|lagman|laghman|kuksi|"
        r"naengmyeon|kalguksu|jjamppong|lanzhou|guilin rice noodle|luosifen|"
        r"avgolemono orzo|ash reshteh|kishimen)\b",
        re.I,
    )),
    ("stir_fry_noodle", re.compile(
        r"\b(pad thai|pad see ew|drunken noodles?|pad kee mao|chow mein|lo mein|"
        r"char kway teow|hokkien mee|kolo mee|mee goreng|mie goreng|bakmi|pancit|"
        r"bihun|yakisoba|yaki udon|japchae|jajangmyeon|dan dan|zha jiang|zhajiangmian|"
        r"chow fun|singapore noodles|mazemen|abura soba|tsukemen|tsuivan|"
        r"fried noodles?|stir[- ]?fried noodles?|garlic noodles?|sesame noodles?|"
        r"peanut noodles?|cold noodles?|hiyashi|zarusoba)\b",
        re.I,
    )),
    ("dry_pasta", re.compile(
        r"\b(pasta|spaghetti|linguine|fettuccine|penne|rigatoni|bucatini|tagliatelle|"
        r"pappardelle|orecchiette|farfalle|fusilli|macaroni|mac and cheese|ziti|"
        r"lasagn[ae]|cannelloni|manicotti|cacio e pepe|carbonara|amatriciana|"
        r"puttanesca|bolognese|alfredo|arrabbiata|pastitsio|spatzle|spaetzle|"
        r"kasespatzle|fideua|beshbarmak|kesme|noodle kugel|trofie|casarecce)\b",
        re.I,
    )),
    ("raw_cured_ceviche", re.compile(
        r"\b(ceviche|cebiche|tiradito|aguachile|crudo|carpaccio|tartare|sashimi|"
        r"sushi|poke\b|kokoda|ota ika|kinilaw|kilawin|kelaguen|stroganina|sugudai|"
        r"indigirka|gravlax|gravadlax|pickled herring|matjes|kitfo|kibbeh nayyeh|"
        r"yukhoe|nam tok|larb|laab|koi pla|cured salmon|cured fish|raw fish)\b",
        re.I,
    )),
    ("taco_wrap_roll", re.compile(
        r"\b(tacos?|burritos?|quesadillas?|enchiladas?|tostadas?|flautas?|taquitos?|"
        r"chimichangas?|gorditas?|sopes?|tlacoyo|tlayuda|torta\b|arepas?|pupusas?|"
        r"cachapas?|banh mi|goi cuon|summer rolls?|spring rolls?|egg rolls?|lumpia|"
        r"popiah|shawarma|doner|gyros?|kathi rolls?|frankie|murtabak|roti john|"
        r"sandwich(?:es)?|cheesesteak|cubano|medianoche|po'? ?boys?|lobster rolls?|"
        r"reuben|french dip|croque monsieur|croque madame|panini|smorrebrod|"
        r"kimbap|gimbap|onigiri|musubi|burgers?|sliders?|hot dogs?|choripan|"
        r"chivito|doubles|bunny chow|gatsby|sabich|wraps?)\b",
        re.I,
    )),
    ("stuffed_pastry_pie", re.compile(
        r"\b(empanadas?|empadas?|samosas?|past(?:y|ies)|meat pies?|pot pies?|"
        r"shepherd'?s pie|cottage pie|tourtiere|spanakopita|tiropita|boreks?|bureks?|"
        r"banitsa|gibanica|khachapuri|pirozhki|pirogi|kulebyaka|coulibiac|rybnik|"
        r"kalitki|elesh|vak[- ]balesh|echpochmak|gubadiya|samsas?|sambusas?|"
        r"khuushuur|chebureki|pastilla|bastilla|b'stilla|briouat|quiche|galette|"
        r"vol[- ]au[- ]vent|wellington|en croute|calzones?|stromboli|saltenas?|"
        r"pastel de choclo|coxinha|pastel de feira|hand pies?|sausage rolls?|"
        r"pepperoni rolls?|knish|kolache|curry puffs?|karipap|fataer|fatayer|"
        r"sfiha|kibbeh)\b",
        re.I,
    )),
    ("flatbread_pizza", re.compile(
        r"\b(pizzas?|focaccia|flatbreads?|naan|nan bread|parathas?|roti\b|chapati|"
        r"dosas?|uttapam|appam|injera|lahoh|pide|lahmacun|manakish|manoushe|"
        r"gozleme|qutab|lavash|tarte flambee|flammkuchen|piadina|farinata|socca|"
        r"pane carasau|schiacciata|ciabatta|baguette|sourdough|rye bread|soda bread|"
        r"damper|bannock|frybread|msemen|meloui|baghrir|harcha|malawach|jachnun|"
        r"lafa|pita|puri|bhatura|kachori|scallion pancakes?|cong you bing|lefse|"
        r"flatbrod|khobz|bolani|shirmal|taftan|sangak|barbari|garlic bread|thepla|"
        r"kulcha)\b",
        re.I,
    )),
    ("rice_pilaf_biryani", re.compile(
        r"\b(biryani|pulao|pilaf|plov|palau|polao|paella|risotto|jollof|"
        r"thieboudienne|ceebu jen|waakye|machboos|majboos|kabsa|mandi|maqluba|"
        r"mansaf|tahdig|zereshk polo|baghali polo|kabuli pulao|nasi lemak|"
        r"nasi goreng|nasi kerabu|nasi dagang|nasi kandar|nasi uduk|nasi padang|"
        r"nasi katok|hainanese chicken rice|clay\s*pot rice|bibimbap|donburi|"
        r"oyakodon|katsudon|gyudon|unadon|omurice|fried rice|baked rice|jeera rice|"
        r"vegetable rice|chitranna|pakhala|arroz con|arroz chaufa|arroz verde|"
        r"arroz rojo|gallo pinto|casamiento|moros y cristianos|jambalaya|dirty rice|"
        r"hoppin john|pelau|khichdi|pongal|bisi bele bath|pulihora|curd rice|"
        r"lemon rice|khao pad|khao man gai|khao mok|com tam|sticky rice|"
        r"glutinous rice|takikomi|ochazuke|kedgeree|mujadara|riz gras|attieke|"
        r"couscous|fregola)\b",
        re.I,
    )),
    ("porridge_congee", re.compile(
        r"\b(congee|jook|juk|bubur|okayu|lugaw|arroz caldo|grits|polenta|mamaliga|"
        r"ugali|sadza|nshima|pap\b|fufu|banku|kenkey|tuwo|amala|eba|garri|posho|"
        r"nsima|funge|ambuyat|papeda|poi\b|kasha|kulesh|millet porridge|oatmeal|"
        r"porridge|upma|poha|haleem|harees|jareesh|asida|genfo|mangu|mofongo|"
        r"funchi|cou[- ]cou|cornmeal mush|scrapple|goetta)\b",
        re.I,
    )),
    ("egg_savory_pancake", re.compile(
        r"\b(shakshuka|menemen|omelets?|omelettes?|frittatas?|tortilla espanola|"
        r"spanish tortilla|chawanmushi|tamagoyaki|okonomiyaki|takoyaki|jianbing|"
        r"pajeon|kimchijeon|bindaetteok|banh xeo|banh khot|crepes?|blini|syrniki|"
        r"oladyi|boxty|latkes?|draniki|placki|rosti|kaiserschmarrn|kuku sabzi|kuku|"
        r"ojja|huevos|chilaquiles|migas|egg foo young|hangtown fry|scotch eggs?|"
        r"deviled eggs?|cilbir|khagina|akuri|bhurji|egg curry|kaygana|baked eggs?|"
        r"dhokla|idli)\b",
        re.I,
    )),
    ("grilled_skewer_bbq", re.compile(
        r"\b(kebabs?|kabobs?|kababs?|shish|adana|urfa|iskender|koobideh|joojeh|"
        r"shashlik|khorovats|satay|sate|yakitori|skewers?|souvlaki|suya|"
        r"nyama choma|mishkaki|sosaties|brochettes?|anticuchos?|churrasco|asado|"
        r"picanha|al pastor|carne asada|pollo a la brasa|tandoori|tikka(?!\s+masala)|"
        r"seekh|galouti|bulgogi|galbi|kalbi|samgyeopsal|dakgalbi|jerk|peri peri|"
        r"piri piri|ikan bakar|ayam bakar|ayam percik|inihaw|inasal|lechon|"
        r"barbacoa|bbq|barbecue|brisket|burnt ends|pulled pork|ribs|tri[- ]tip|"
        r"pit beef|braai|char[- ]?grilled|smoked|grill(?:ed)?|boti|sekuwa|choila)\b",
        re.I,
    )),
    ("fried_crispy_cutlet", re.compile(
        r"\b(katsu|tonkatsu|karaage|tempura|schnitzel|milanesa|kotlet|pozharsky|"
        r"frikadeller|kottbullar|meatballs?|koftas?|kofte|falafel|pakoras?|pakodi|"
        r"bhajis?|bhajiya|vada|vadai|bhajia|arancini|croquettes?|croquetas|korokke|"
        r"fritters?|acra|accra|acaraje|akara|bolinho|tostones|patacones|alcapurria|"
        r"fried chicken|popcorn chicken|buffalo wings?|wings|korean fried|yangnyeom|"
        r"general tso|orange chicken|sweet and sour|fish and chips|calamari|"
        r"hushpuppies|cheese curds|toasted ravioli|ayam goreng|ikan goreng|"
        r"tempeh goreng|crispy|deep[- ]?fried|onion rings?|dhuska|muthiya|bhujia)\b",
        re.I,
    )),
    ("dip_mezze_spread", re.compile(
        r"\b(hummus|baba ganoush|mutabbal|muhammara|tzatziki|cacik|labneh|"
        r"taramosalata|skordalia|melitzanosalata|tyrokafteri|guacamole|pico de gallo|"
        r"salsa|raita|chutney|sambal|pkhali|badrijani|satsivi|zaalouk|taktouka|"
        r"chermoula|kashke bademjan|mirza ghasemi|mast[- ]o[- ]khiar|borani|"
        r"tapenade|brandade|rillettes|pate|terrine|bruschetta|crostini|"
        r"pan con tomate|caponata|eskalivada|escalivada|ajvar|pindjur|lutenitsa|"
        r"zacusca|obatzda|liptauer|tarator|nam prik|jeow|achard|pikliz|pebre|"
        r"chimichurri|huancaina|causa|banchan|kimchi|tsukemono|pickled|mezze|"
        r"dip|spread|pachadi)\b",
        re.I,
    )),
    ("fresh_salad_slaw", re.compile(
        r"\b(salads?|slaw|coleslaw|som tum|som tam|papaya salad|tabbouleh|fattoush|"
        r"kisir|horiatiki|caprese|panzanella|nicoise|waldorf|cobb|caesar|olivier|"
        r"vinegret|okroshka|gazpacho|salmorejo|ajoblanco|gado[- ]gado|pecel|urap|"
        r"rojak|kerabu|ulaman|laphet|tea leaf salad|kachumber|kosambari|ensalada|"
        r"curtido|chakalaka|solterito|pipirrana|shopska|snezhanka|shirazi|"
        r"shepherd salad|coban|morkovcha|sunomono|goma[- ]ae|namul)\b",
        re.I,
    )),
    ("clear_soup_broth", re.compile(
        r"\b(soup|broth|chowder|bisque|borscht|borsch|barszcz|shchi|solyanka|"
        r"rassolnik|zurek|kharcho|chikhirtma|bozbash|piti|shurpa|shorpo|chorba|"
        r"harira|avgolemono|minestrone|stracciatella|ribollita|pot[- ]au[- ]feu|"
        r"garbure|french onion|vichyssoise|caldo verde|sopa|pozole|menudo|sancocho|"
        r"ajiaco|locro|chupe|caldo|gumbo|tom yum|tom kha|sinigang|tinola|nilaga|"
        r"bulalo|soto|rawon|sop buntut|bak kut teh|samgyetang|seolleongtang|"
        r"galbitang|jjigae|sundubu|doenjang|miso soup|tonjiru|oden|hot pot|shabu|"
        r"suimono|canh chua|molokhia|egusi|pepper soup|groundnut soup|light soup|"
        r"kjotsupa|waterzooi|halaszle|ciorba|tarhana|yayla|ezogelin|mercimek|"
        r"zoni|ozouni|ishikari nabe|yakhni|kadhi)\b",
        re.I,
    )),
    ("braised_legume_dal", re.compile(
        r"\b(dal|daal|dhal|chana|chole|rajma|sambar|rasam|lobio|ful medames|foul|"
        r"feijoada|cassoulet|fabada|cocido|fasolada|pasta e fagioli|chilli? con carne|"
        r"black beans?|pinto beans?|red beans?|baked beans?|lentils?|chickpeas?|"
        r"misir wat|shiro|kik alicha|githeri|maharagwe|moin moin|frijoles|"
        r"charro beans|porotos|menestra|mjaddara|koshari|split pea|pea soup)\b",
        re.I,
    )),
    ("rich_curry_stew", re.compile(
        r"\b(curry|masala|makhani|butter chicken|korma|vindaloo|rogan josh|xacuti|"
        r"chettinad|malabar|avial|saag|palak|kadai|karahi|nihari|qorma|rendang|"
        r"gulai|masak lemak|kari|kapitan|pongteh|buah keluak|opor|semur|kalio|"
        r"massaman|panang|green curry|red curry|yellow curry|jungle curry|adobo|"
        r"kaldereta|caldereta|kare[- ]kare|mechado|afritada|bicol express|laing|"
        r"mole|tinga|birria|cochinita|chile verde|carne adovada|bourguignon|"
        r"coq au vin|blanquette|daube|navarin|osso ?buco|ragu|spezzatino|cacciatore|"
        r"stifado|kleftiko|kokkinisto|tagine|tajine|mrouzia|rfissa|ghormeh|fesenjan|"
        r"khoresh|khoresht|gheimeh|doro wat|wat\b|wot\b|zigni|mafe|maffe|yassa|"
        r"ndole|kedjenou|banga|efo riro|ogbono|bobotie|bredie|potjiekos|goulash|"
        r"gulyas|paprikash|porkolt|stroganoff|bigos|sauerbraten|carbonnade|stamppot|"
        r"irish stew|lancashire hotpot|scouse|cawl|ropa vieja|seco de|estofado|"
        r"carne guisada|vaca atolada|hong shao|red[- ]braised|mapo tofu|nikujaga|"
        r"sukiyaki|bo kho|thit kho|etouffee|stew|braise|braised|ragout|fricassee|"
        r"chasseur|kosha|laal maas|mangsho|salan|dum aloo|bharli|bharwa|erissery|"
        r"undhiyu|posto|tarkari)\b",
        re.I,
    )),
]

LINEAGE_TO_IDX_MAP = {
    "poached_chilled_chicken_lineage": 0,
    "crispy_breaded_cutlet": 1,
    "skewered_charcoal_bbq": 2,
    "roasted_feast_poultry": 3,
    "slow_braised_red_meat": 4,
    "rich_spiced_braised_curry": 5,
    "acid_cured_cold_seafood": 6,
    "coastal_fish_stew": 7,
    "fermented_sour_stew": 8,
    "warming_noodle_broth": 9,
    "cold_noodle_salad": 10,
    "wok_street_noodle": 11,
    "noodle_pasta_creamy_cheesy": 12,
    "noodle_pasta_tomato_ragu": 13,
    "warming_winter_stew_soup": 14,
    "cold_summer_soup": 15,
    "spiced_aromatic_rice_feast": 16,
    "rice_fried_wok": 17,
    "rice_creamy_risotto_paella": 18,
    "porridge_congee_mash": 19,
    "silk_road_dumpling": 20,
    "handheld_fried_pocket": 21,
    "wrapped_taco_roll": 22,
    "savory_topped_flatbread": 23,
    "savory_crepe_pancake": 24,
    "baked_savory_pie_gratin": 25,
    "stuffed_veg_dolma": 26,
    "legume_comfort_stew": 27,
    "herb_fresh_salad": 28,
    "dip_mezze_spread": 29,
    "morning_egg_breakfast": 30,
    "festive_holiday_cake_bread": 31,
    "warm_orchard_fruit_pastry": 32,
    "chilled_tropical_frozen_dessert": 33,
    "creamy_chilled_custard": 34,
    "milk_rice_pudding": 35,
    "fried_sweet_dough": 36,
    "nut_honey_layered_pastry": 37,
    "chocolate_dark_cake": 38,
    "citrus_bright_tart": 39,
    "cookie_tea_biscuit": 40,
    "sweet_breakfast_bakery": 41,
    "wok_glaze_stirfry": 42,
    "roasted_veg_medley": 43,
    "smoked_cured_charcuterie_plate": 44,
    "street_chaat_crispy_snack": 45,
    "steamed_leaf_wrapped": 46,
    "sweet_chewy_rice_cake_kuih": 47,
}


def classify_archetype_v15(
    name: str,
    d_ings: list[str],
    techs: list[int],
    fmt: int,
    base: int,
    course: int,
    craft: int,
    cat: int,
) -> int:
    nf = fold_ascii(name)
    ing_set = set(d_ings)
    tech_set = set(techs)

    # 1. Dessert course -> strictly one of the 4 sweet archetypes (20..23)
    if course == 3 or cat == CAT_IDX["dessert_sweet"]:
        for aid, pat in SWEET_ARCH_RULES:
            if pat.search(nf):
                return ARCH_IDX[aid]
        if craft == 0 or (ing_set & {"heavy cream", "condensed milk", "milk", "egg yolk", "mascarpone"} and 5 not in tech_set):
            return ARCH_IDX["chilled_custard_pudding"]
        if craft == 3 or 7 in tech_set:
            return ARCH_IDX["sweet_fried_pastry"]
        if any(w in nf for w in ("bar", "bite", "ball", "square", "drop", "candy", "sweet")):
            return ARCH_IDX["cookie_confection"]
        return ARCH_IDX["sweet_cake_tart"]

    # 2. High-precision structural title rules
    for aid, pat in SAVORY_ARCH_RULES:
        if pat.search(nf):
            if aid == "dry_pasta" and ("soup" in nf or "broth" in nf):
                return ARCH_IDX["noodle_soup"]
            # Guard: don't let "Charred & Grilled" dishes with a secondary stew word get stolen if fmt==7 & cat==9
            if fmt == 7 and cat == CAT_IDX["grilled_roasted_seared"] and aid in ("rich_curry_stew", "braised_legume_dal"):
                continue
            return ARCH_IDX[aid]

    # 3. Grounded cat-aware + fixed 16-format fallback (no stale 8-slot shift!)
    if cat == CAT_IDX["noodle_soup"]:
        return ARCH_IDX["noodle_soup"]
    if cat == CAT_IDX["dry_noodle_pasta"]:
        if ing_set & PASTA_INGS:
            return ARCH_IDX["dry_pasta"]
        return ARCH_IDX["stir_fry_noodle"]
    if cat == CAT_IDX["dumpling_filled"]:
        if SAVORY_PIE_TITLE_RE.search(nf):
            return ARCH_IDX["stuffed_pastry_pie"]
        return ARCH_IDX["dumpling"]
    if cat == CAT_IDX["rice_grain_dish"]:
        return ARCH_IDX["rice_pilaf_biryani"]
    if cat == CAT_IDX["soup_broth"]:
        if ing_set & NOODLE_INGS:
            return ARCH_IDX["noodle_soup"]
        if base == 3 and SEAFOOD_TITLE_RE.search(nf):
            return ARCH_IDX["seafood_stew_roast"]
        return ARCH_IDX["clear_soup_broth"]
    if cat == CAT_IDX["flatbread_pizza_pancake"]:
        return ARCH_IDX["flatbread_pizza"]
    if cat == CAT_IDX["wrap_taco_sandwich"]:
        return ARCH_IDX["taco_wrap_roll"]
    if cat == CAT_IDX["crisp_fried"]:
        return ARCH_IDX["fried_crispy_cutlet"]
    if cat == CAT_IDX["raw_cured_seafood"]:
        return ARCH_IDX["raw_cured_ceviche"]
    if cat == CAT_IDX["fresh_salad"]:
        return ARCH_IDX["fresh_salad_slaw"]
    if cat == CAT_IDX["egg_skillet"]:
        return ARCH_IDX["egg_savory_pancake"]
    if cat == CAT_IDX["dip_small_plate"]:
        return ARCH_IDX["dip_mezze_spread"]
    if cat == CAT_IDX["curry_stew_braise"]:
        if base == 5 and (ing_set & LEGUME_INGS):
            return ARCH_IDX["braised_legume_dal"]
        if base == 3 and SEAFOOD_TITLE_RE.search(nf):
            return ARCH_IDX["seafood_stew_roast"]
        return ARCH_IDX["rich_curry_stew"]

    # cat == grilled_roasted_seared (9) or fallback -> use fixed fmt_idx (0..15)
    if fmt == 7 or craft == 2:  # Charred & Grilled
        return ARCH_IDX["grilled_skewer_bbq"]
    if fmt == 4:  # Taco & Wrap
        return ARCH_IDX["taco_wrap_roll"]
    if fmt == 5:  # Flatbread & Pizza
        return ARCH_IDX["flatbread_pizza"]
    if fmt == 6:  # Dumpling & Filled
        return ARCH_IDX["dumpling"]
    if fmt == 8 or craft == 3:  # Crisp & Fried
        return ARCH_IDX["fried_crispy_cutlet"]
    if fmt == 9:  # Wok & Glazed
        if base == 3 and SEAFOOD_TITLE_RE.search(nf):
            return ARCH_IDX["seafood_stew_roast"]
        return ARCH_IDX["roasted_meat_poultry"]
    if fmt == 10:  # Slow Braise & Roast
        if base == 5 and (ing_set & LEGUME_INGS):
            return ARCH_IDX["braised_legume_dal"]
        if base == 3 and SEAFOOD_TITLE_RE.search(nf):
            return ARCH_IDX["seafood_stew_roast"]
        if craft == 5:  # baked/roasted
            return ARCH_IDX["roasted_meat_poultry"]
        return ARCH_IDX["rich_curry_stew"]
    if fmt == 14:  # Baked & Gratin
        if SAVORY_PIE_TITLE_RE.search(nf):
            return ARCH_IDX["stuffed_pastry_pie"]
        if base == 3 and SEAFOOD_TITLE_RE.search(nf):
            return ARCH_IDX["seafood_stew_roast"]
        return ARCH_IDX["roasted_meat_poultry"]
    if base == 3 and SEAFOOD_TITLE_RE.search(nf):
        return ARCH_IDX["seafood_stew_roast"]
    return ARCH_IDX["roasted_meat_poultry"]


def infer_lineage_from_arch(
    name: str,
    blurb: str,
    d_ings: list[str],
    arch: int,
    fmt: int,
    base: int,
    craft: int,
    course: int,
    veg: int,
) -> int:
    """Clean structural lineage resolver aligned with ml/build_context_features.py."""
    full_text = f"{fold_ascii(name)} {fold_ascii(blurb)} {' '.join(d_ings)}"
    if course == 3:
        if arch == ARCH_IDX["chilled_custard_pudding"]:
            if re.search(r"\b(ice|frozen|sorbet|sherbet|gelato|coconut|mango|pandan|sago|tapioca|tropical|shaved)\b", full_text):
                return LINEAGE_TO_IDX_MAP["chilled_tropical_frozen_dessert"]
            if re.search(r"\b(rice|arroz|kheer|sutlac|payasam)\b", full_text):
                return LINEAGE_TO_IDX_MAP["milk_rice_pudding"]
            return LINEAGE_TO_IDX_MAP["creamy_chilled_custard"]
        if arch == ARCH_IDX["sweet_fried_pastry"]:
            return LINEAGE_TO_IDX_MAP["fried_sweet_dough"]
        if arch == ARCH_IDX["cookie_confection"]:
            return LINEAGE_TO_IDX_MAP["cookie_tea_biscuit"]
        if re.search(r"\b(chocolate|cocoa|fudge|brownie|mocha)\b", full_text):
            return LINEAGE_TO_IDX_MAP["chocolate_dark_cake"]
        if re.search(r"\b(lemon|lime|orange|citrus|yuzu|passion|berry|strawberry|raspberry)\b", full_text):
            return LINEAGE_TO_IDX_MAP["citrus_bright_tart"]
        if re.search(r"\b(apple|pear|peach|plum|cherry|pumpkin|pecan|apricot|rhubarb|fig|pie|strudel|cobbler|crumble|crisp|tart)\b", full_text):
            return LINEAGE_TO_IDX_MAP["warm_orchard_fruit_pastry"]
        return LINEAGE_TO_IDX_MAP["festive_holiday_cake_bread"]

    if arch == ARCH_IDX["dumpling"]:
        return LINEAGE_TO_IDX_MAP["silk_road_dumpling"]
    if arch == ARCH_IDX["noodle_soup"]:
        return LINEAGE_TO_IDX_MAP["warming_noodle_broth"]
    if arch == ARCH_IDX["stir_fry_noodle"]:
        return LINEAGE_TO_IDX_MAP["wok_street_noodle"]
    if arch == ARCH_IDX["dry_pasta"]:
        if re.search(r"\b(tomato|marinara|ragu|bolognese|meat sauce|lasagna|baked)\b", full_text):
            return LINEAGE_TO_IDX_MAP["noodle_pasta_tomato_ragu"]
        return LINEAGE_TO_IDX_MAP["noodle_pasta_creamy_cheesy"]
    if arch == ARCH_IDX["rich_curry_stew"]:
        if fmt == 0 or re.search(r"\b(curry|masala|coconut milk|turmeric|garam masala|curry paste|korma|vindaloo|rendang|gulai|mole)\b", full_text):
            return LINEAGE_TO_IDX_MAP["rich_spiced_braised_curry"]
        if veg == 1 or base in (4, 5):
            if set(d_ings) & LEGUME_INGS:
                return LINEAGE_TO_IDX_MAP["legume_comfort_stew"]
            return LINEAGE_TO_IDX_MAP["roasted_veg_medley"]
        if base == 0:
            return LINEAGE_TO_IDX_MAP["roasted_feast_poultry"]
        return LINEAGE_TO_IDX_MAP["slow_braised_red_meat"]
    if arch == ARCH_IDX["clear_soup_broth"]:
        if craft == 0 or re.search(r"\b(chilled|cold soup|gazpacho)\b", full_text):
            return LINEAGE_TO_IDX_MAP["cold_summer_soup"]
        return LINEAGE_TO_IDX_MAP["warming_winter_stew_soup"]
    if arch == ARCH_IDX["rice_pilaf_biryani"]:
        if craft == 1 or re.search(r"\b(fried rice|wok|stir fry)\b", full_text):
            return LINEAGE_TO_IDX_MAP["rice_fried_wok"]
        if re.search(r"\b(risotto|paella)\b", full_text):
            return LINEAGE_TO_IDX_MAP["rice_creamy_risotto_paella"]
        return LINEAGE_TO_IDX_MAP["spiced_aromatic_rice_feast"]
    if arch == ARCH_IDX["grilled_skewer_bbq"]:
        return LINEAGE_TO_IDX_MAP["skewered_charcoal_bbq"]
    if arch == ARCH_IDX["roasted_meat_poultry"]:
        if fmt == 9 and craft == 1:
            return LINEAGE_TO_IDX_MAP["wok_glaze_stirfry"]
        if veg == 1 or base in (4, 5):
            return LINEAGE_TO_IDX_MAP["roasted_veg_medley"]
        if base == 0:
            return LINEAGE_TO_IDX_MAP["roasted_feast_poultry"]
        return LINEAGE_TO_IDX_MAP["slow_braised_red_meat"]
    if arch == ARCH_IDX["fried_crispy_cutlet"]:
        return LINEAGE_TO_IDX_MAP["crispy_breaded_cutlet"]
    if arch == ARCH_IDX["flatbread_pizza"]:
        return LINEAGE_TO_IDX_MAP["savory_topped_flatbread"]
    if arch == ARCH_IDX["stuffed_pastry_pie"]:
        if fmt == 6 or craft == 3:
            return LINEAGE_TO_IDX_MAP["handheld_fried_pocket"]
        return LINEAGE_TO_IDX_MAP["baked_savory_pie_gratin"]
    if arch == ARCH_IDX["raw_cured_ceviche"]:
        return LINEAGE_TO_IDX_MAP["acid_cured_cold_seafood"]
    if arch == ARCH_IDX["fresh_salad_slaw"]:
        return LINEAGE_TO_IDX_MAP["herb_fresh_salad"]
    if arch == ARCH_IDX["dip_mezze_spread"]:
        return LINEAGE_TO_IDX_MAP["dip_mezze_spread"]
    if arch == ARCH_IDX["porridge_congee"]:
        return LINEAGE_TO_IDX_MAP["porridge_congee_mash"]
    if arch == ARCH_IDX["braised_legume_dal"]:
        return LINEAGE_TO_IDX_MAP["legume_comfort_stew"]
    if arch == ARCH_IDX["seafood_stew_roast"]:
        if craft == 0:
            return LINEAGE_TO_IDX_MAP["acid_cured_cold_seafood"]
        return LINEAGE_TO_IDX_MAP["coastal_fish_stew"]
    if arch == ARCH_IDX["egg_savory_pancake"]:
        return LINEAGE_TO_IDX_MAP["morning_egg_breakfast"]
    if arch == ARCH_IDX["taco_wrap_roll"]:
        return LINEAGE_TO_IDX_MAP["wrapped_taco_roll"]
    return 255


# ---------------------------------------------------------------------------
# 2. Fixed Rind & Meat/Veg Patterns
# ---------------------------------------------------------------------------

RIND_WORD_RE = re.compile(r"\brinds?\b", re.I)

# Genuine beef/veal/venison patterns WITHOUT bare English "rind"
GENUINE_BEEF_MEAT_RE = re.compile(
    r"\b(beef|brisket|oxtail|short ribs?|sirloin|ribeye|filet|boeuf|carne asada|"
    r"carne guisada|manzo|rindfleisch|rinder\w*|rinds(?:gulasch|braten|rouladen?|"
    r"ragout|suppe|voressen|filet)|gyu|kalbi|galbi|bison|sauerbraten|stroganoff|"
    r"pastrami|corned beef|sucuk|rabo de toro|matambre|bistecca|entrecote|"
    r"lomo saltado)\b|"
    r"(?<!dwaeji )(?<!pork )(?<!chicken )(?<!duck )\bbulgogi\b|"
    r"(?<!lamb )(?<!chicken )(?<!pork )(?<!duck )(?<!tempeh )(?<!tofu )(?<!mushroom )(?<!veg )\brendang\b|"
    r"(?<!pork )(?<!veal )(?<!chicken )(?<!lamb )(?<!mushroom )(?<!chanterelle )(?<!veg )\bgoulash\b|"
    r"(?<!cauliflower )(?<!mushroom )(?<!tofu )(?<!eggplant )(?<!cabbage )(?<!tuna )(?<!salmon )(?<!swordfish )(?<!shark )(?<!halibut )(?<!veal )(?<!pork )(?<!venison )(?<!lamb )\bsteak\b",
    re.I,
)

GENUINE_BEEF_PROT_RE = re.compile(
    r"\b(beef|veal|veau|vitello|kalb|ternera|brisket|oxtail|short ribs?|sirloin|"
    r"ribeye|filet|boeuf|manzo|rindfleisch|rinder\w*|rinds(?:gulasch|braten|rouladen?|"
    r"ragout|suppe|voressen|filet)|gyu|kalbi|galbi|venison|deer|elk|reindeer|bison|"
    r"osso ?buco|sauerbraten|stroganoff|pastrami|corned beef|rabbit|hare|lapin|"
    r"conejo|coniglio|boar|cinghiale|sanglier|meatball|meatballs|keema|kibbeh|"
    r"sucuk|rabo de toro|matambre|lomo saltado|\bmeat\b)\b|"
    r"(?<!dwaeji )(?<!pork )(?<!chicken )(?<!duck )\bbulgogi\b|"
    r"(?<!lamb )(?<!chicken )(?<!pork )(?<!duck )(?<!tempeh )(?<!tofu )(?<!mushroom )(?<!veg )\brendang\b|"
    r"(?<!pork )(?<!veal )(?<!chicken )(?<!lamb )(?<!mushroom )(?<!chanterelle )(?<!veg )\bgoulash\b|"
    r"(?<!cauliflower )(?<!mushroom )(?<!tofu )(?<!eggplant )(?<!cabbage )(?<!tuna )(?<!salmon )(?<!swordfish )(?<!shark )(?<!halibut )(?<!pork )\bsteak\b",
    re.I,
)

# Explicit meat/seafood title detector for veg=1 repair (multilingual, high precision)
EXPLICIT_MEAT_TITLE_SPECS: list[tuple[re.Pattern, int, int, int]] = [
    # (pattern, base_idx, meat_bit, prot_bit)
    (re.compile(r"\b(sepia|calamares|calamari|squid)\b", re.I), 3, 1 << 24, 1 << 6),
    (re.compile(r"\b(camarones?|camarao|shrimp|prawns?|gambas|scampi)\b", re.I), 3, 1 << 18, 1 << 6),
    (re.compile(r"\b(lobsters?|homard|langosta)\b", re.I), 3, 1 << 20, 1 << 6),
    (re.compile(r"\b(arctic char|salmon|tuna|cod|trout|bacalhau|bacalao|haddock|halibut|sardines?|herring|mackerel)\b", re.I), 3, 1 << 16, 1 << 5),
    (re.compile(r"\b(acciughe|anchoas|c'anciova|myeolchi|janssons frestelse|anchovies|anchovy)\b", re.I), 3, 1 << 15, 1 << 5),
    (re.compile(r"\b(sea urchins?|uni\b|lambi|conch|escargots?)\b", re.I), 3, 0, 1 << 6),
    (re.compile(r"\b(cochinita|panceta|pancetta|lomo(?!\s+saltado)|chorizo|speck|lardon|nduja|prosciutto|jamon|guanciale|pork|bacon|carnitas|char siu|chashu|tonkatsu|kielbasa|bratwurst|pepperoni|salami)\b", re.I), 2, 1 << 8, 1 << 4),
    (re.compile(r"\b(rabo de toro|biltong|bresaola|beef|brisket|oxtail|short ribs?|pastrami|boeuf|manzo)\b", re.I), 1, 1 << 4, 1 << 2),
    (re.compile(r"\b(whitetail jerky|venison|deer|reindeer|elk)\b", re.I), 1, 1 << 10, 1 << 2),
    (re.compile(r"\b(lamb|mutton|veal|goat(?!\s+cheese)|cabrito|cordero|agneau|gosht|kleftiko)\b", re.I), 1, 1 << 6, 1 << 3),
    (re.compile(r"\b(chicken|poulet|pollo|duck|turkey|goose|quail)\b", re.I), 0, 1 << 0, 1 << 0),
]

VEG_OVERRIDE_TITLE_RE = re.compile(
    r"\b(vegan|vegetarian|veggie|plant[- ]based|meatless|without meat|no meat|"
    r"tofu|seitan|tempeh|mock|faux|cauliflower|chanterelle|portobello|"
    r"jackfruit|soy|paneer|lentil|chickpea|bean|squash|pumpkin|butternut|"
    r"sweet potato|eggplant|aubergine|walnut)\b",
    re.I,
)

NON_MEAT_COMPOUND_TITLE_RE = re.compile(
    r"\b(hamantaschen|hamburger\s+bun|chicken[- ]of[- ]the[- ]woods|egg\s+roll|"
    r"lomo\s+vegano|oyster\s+mushroom|king\s+oyster|lobster\s+mushroom|"
    r"crabapple|crab\s+apple|beefsteak\s+tomato|duck\s+egg|lamb\s+cake|"
    r"caesar\s+salad|frango\s+mint)\b",
    re.I,
)

TRUE_VEG_FALSE_MASK_RE = re.compile(
    r"\b(chanterelle\s+goulash|kancha\s+peper\s+kofta|sindhi\s+vegetable\s+kofta|"
    r"aloo\s+paneer\s+kebab|rajma\s+galouti\s+kebab|"
    r"suji\s+halwa\s+fiji\s+style\s+with\s+almonds\s*&\s*orange\s+rind)\b",
    re.I,
)

CHEESE_TOFU_RE = re.compile(
    r"\b(paneer|cottage cheese|halloumi|tofu|tempeh|seitan|ricotta|mozzarella|"
    r"feta|cheddar|parmesan|pecorino|gruyere|brie|queso|cheese|fontina)\b",
    re.I,
)

MEAT_PROT_BITS = 0x087F  # bits 0..6 (chicken, duck, beef/veal, lamb/goat, pork, fish, shellfish) + bit 11 (turkey)


def is_shifted_archetype(fmt: int, arch: int, base: int, course: int, lineage: int, name: str) -> bool:
    """Detect whether dish was corrupted by the stale 8-slot fmt_idx bug or dessert/lineage drift."""
    if course == 3 and arch < 20:
        return True
    if course != 3 and arch >= 20:
        return True
    if fmt == 4 and arch == ARCH_IDX["grilled_skewer_bbq"]:
        return True
    if fmt == 5 and arch == ARCH_IDX["fried_crispy_cutlet"]:
        return True
    if fmt == 6 and arch in (ARCH_IDX["rich_curry_stew"], ARCH_IDX["braised_legume_dal"]):
        return True
    if fmt == 7 and arch in (ARCH_IDX["roasted_meat_poultry"], ARCH_IDX["seafood_stew_roast"]):
        return True
    if fmt == 8 and arch == ARCH_IDX["flatbread_pizza"]:
        return True
    if fmt == 9 and arch == ARCH_IDX["dumpling"]:
        return True
    if fmt == 10 and arch == ARCH_IDX["stuffed_pastry_pie"]:
        return True
    if fmt == 14 and arch == ARCH_IDX["seafood_stew_roast"]:
        # Re-check all fmt=14 seafood_stew_roast: keep true seafood, fix non-seafood / rice / pie / soup / pasta
        nf = fold_ascii(name)
        if base != 3 or not SEAFOOD_TITLE_RE.search(nf):
            return True
        if SAVORY_PIE_TITLE_RE.search(nf):
            return True
    # Also repair poisoned baked_savory_pie_gratin lineage (25)
    if lineage == 25:
        if course == 3 or arch != ARCH_IDX["stuffed_pastry_pie"]:
            return True
        if fmt == 10 and not SAVORY_PIE_TITLE_RE.search(fold_ascii(name)):
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="FlavorNet-V15 Round 1 P0 Fixes")
    ap.add_argument("--apply", action="store_true", help="Write repaired atlas.json and dishes.bin")
    ap.add_argument("--no-sync-rice-course", action="store_true", help="Skip syncing cat=rice_grain_dish (3) to course=1")
    args = ap.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"

    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)
    dishes: list[list[Any]] = atlas["dishes"]
    ings: list[str] = atlas["ingredients"]
    n = len(dishes)
    assert n == dbin.n, f"Length mismatch: atlas={n} dishes.bin={dbin.n}"

    stats: Counter[str] = Counter()
    samples: dict[str, list[str]] = {
        "arch": [],
        "lineage": [],
        "rind": [],
        "veg_to_meat": [],
        "kofta_veg_fix": [],
        "course_sync": [],
    }

    # -----------------------------------------------------------------------
    # PASS 1: Clear false German-Rind beef bitmask on citrus/veg/cheese/pork rind
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        nf = fold_ascii(rec[0])
        d_ings = [ings[k] for k in rec[7]]
        full_text = f"{nf} {' '.join(d_ings)}"
        if not RIND_WORD_RE.search(full_text):
            continue

        has_beef_meat = bool(GENUINE_BEEF_MEAT_RE.search(full_text))
        has_beef_prot = bool(GENUINE_BEEF_PROT_RE.search(full_text))
        changed = False

        if not has_beef_meat:
            if dbin.meat_all[i] & (1 << 4):
                dbin.meat_all[i] &= ~(1 << 4)
                changed = True
            if dbin.meat_title[i] & (1 << 4):
                dbin.meat_title[i] &= ~(1 << 4)
                changed = True

        if not has_beef_prot:
            if dbin.prot_all[i] & (1 << 2):
                dbin.prot_all[i] &= ~(1 << 2)
                changed = True
            if dbin.prot_title[i] & (1 << 2):
                dbin.prot_title[i] &= ~(1 << 2)
                changed = True

        # Restore veg=1 on Fiji Orange Rind Suji Halwa (sweet veg dish wrongly marked veg=0)
        if rec[9] == 3 and rec[5] == 0 and "orange rind" in nf and not has_beef_prot and dbin.meat_all[i] == 0:
            rec[5] = 1
            changed = True

        if changed:
            stats["fix_rind_beef_bitmask"] += 1
            if len(samples["rind"]) < 10:
                samples["rind"].append(f"[{i}] {rec[0]}")

    # -----------------------------------------------------------------------
    # PASS 2: Fix explicit meat/seafood wrongly marked veg=1
    #         AND clear false meat masks on genuine veg dishes (Chanterelle Goulash, etc.)
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        nf = fold_ascii(rec[0])
        d_ings = [ings[k] for k in rec[7]]
        course = rec[9]

        # 2a. Explicit genuine veg rescues (false meat bitmask or false veg=0)
        if TRUE_VEG_FALSE_MASK_RE.search(nf):
            changed = False
            if rec[5] != 1:
                rec[5] = 1
                changed = True
            if dbin.meat_all[i] != 0 or dbin.meat_title[i] != 0:
                dbin.meat_all[i] = 0
                dbin.meat_title[i] = 0
                changed = True
            if (dbin.prot_all[i] & MEAT_PROT_BITS) != 0 or (dbin.prot_title[i] & MEAT_PROT_BITS) != 0:
                dbin.prot_all[i] &= ~MEAT_PROT_BITS
                dbin.prot_title[i] &= ~MEAT_PROT_BITS
                changed = True
            if course != 3 and rec[3] in (0, 1, 2, 3):
                rec[3] = 4 if CHEESE_TOFU_RE.search(f"{nf} {' '.join(d_ings)}") else 5
                changed = True
            if changed:
                stats["fix_true_veg_rescue"] += 1
                if len(samples["kofta_veg_fix"]) < 15:
                    samples["kofta_veg_fix"].append(f"[{i}] {rec[0]} -> veg=1 base={atlas['bases'][rec[3]]}")
            continue

        # 2b. Explicit meat/seafood wrongly marked veg=1 (savory only; preserve desserts & Caesar Salad)
        if rec[5] == 1 and course != 3 and not NON_MEAT_COMPOUND_TITLE_RE.search(nf):
            # Check veg override carefully: allow "Roasted Arctic Char With Orange-Lentil Salad" (fish + lentil side!)
            matched_spec = None
            for rx, b_idx, m_bit, p_bit in EXPLICIT_MEAT_TITLE_SPECS:
                if rx.search(nf):
                    matched_spec = (b_idx, m_bit, p_bit)
                    break

            if matched_spec is not None:
                # Only exempt if it's genuinely a meatless substitute (e.g. vegan/tofu/cauliflower/mushroom/mock)
                # NOT when an animal protein is paired with a side vegetable/lentil/bean!
                has_substitute = bool(re.search(
                    r"\b(vegan|vegetarian|veggie|plant[- ]based|meatless|without meat|no meat|mock|faux|"
                    r"seitan|tempeh|jackfruit|cauliflower steak|mushroom steak|tofu steak)\b",
                    nf,
                ))
                if not has_substitute:
                    b_idx, m_bit, p_bit = matched_spec
                    rec[5] = 0
                    rec[3] = b_idx
                    if m_bit:
                        dbin.meat_title[i] |= m_bit
                        dbin.meat_all[i] |= m_bit
                    if p_bit:
                        dbin.prot_title[i] |= p_bit
                        dbin.prot_all[i] |= p_bit
                    stats["fix_meat_marked_veg"] += 1
                    if len(samples["veg_to_meat"]) < 25:
                        samples["veg_to_meat"].append(f"[{i}] {rec[0]} -> veg=0 base={atlas['bases'][b_idx]}")

    # -----------------------------------------------------------------------
    # PASS 3: Fix paneer/cheese/veg kofta & all veg=1 dishes with meat base/masks
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        if rec[5] != 1 or rec[9] == 3:
            continue
        nf = fold_ascii(rec[0])
        d_ings = [ings[k] for k in rec[7]]
        full_text = f"{nf} {' '.join(d_ings)}"
        changed = False

        if rec[3] in (0, 1, 2, 3):
            if CHEESE_TOFU_RE.search(full_text):
                rec[3] = 4  # Tofu & Cheese
            elif dbin.cat[i] in (1, 3, 6) or re.search(r"\b(focaccia|pasta|bread|noodle|rice)\b", nf):
                rec[3] = 6  # Pasta & Grain
            else:
                rec[3] = 5  # Plant-Based
            changed = True

        if dbin.meat_all[i] != 0 or dbin.meat_title[i] != 0:
            dbin.meat_all[i] = 0
            dbin.meat_title[i] = 0
            changed = True

        if (dbin.prot_all[i] & MEAT_PROT_BITS) != 0 or (dbin.prot_title[i] & MEAT_PROT_BITS) != 0:
            dbin.prot_all[i] &= ~MEAT_PROT_BITS
            dbin.prot_title[i] &= ~MEAT_PROT_BITS
            changed = True

        if changed:
            stats["fix_kofta_or_veg_base"] += 1
            if len(samples["kofta_veg_fix"]) < 20:
                samples["kofta_veg_fix"].append(f"[{i}] {rec[0]} -> base={atlas['bases'][rec[3]]}")

    # -----------------------------------------------------------------------
    # PASS 4: Re-classify corrupted archetypes + repair poisoned lineages + sync course
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        name = rec[0]
        fmt = rec[2]
        base = rec[3]
        veg = rec[5]
        blurb = rec[6]
        d_ings = [ings[k] for k in rec[7]]
        techs = rec[8]
        course = rec[9]
        craft = rec[10]
        cat = dbin.cat[i]
        old_arch = dbin.arch[i]
        old_lin = dbin.lineage[i]

        # 4a. Sync course cleanly from cat (guaranteeing noodle_soup/dry_noodle_pasta/soup_broth -> course=1)
        new_course = course
        if cat == CAT_IDX["dessert_sweet"]:
            new_course = 3
        elif cat in (CAT_IDX["noodle_soup"], CAT_IDX["dry_noodle_pasta"], CAT_IDX["soup_broth"]):
            new_course = 1
        elif (not args.no_sync_rice_course) and cat == CAT_IDX["rice_grain_dish"]:
            new_course = 1
        elif cat in (CAT_IDX["raw_cured_seafood"], CAT_IDX["fresh_salad"]):
            new_course = 2
        if new_course != course:
            rec[9] = new_course
            course = new_course
            stats["sync_course"] += 1
            if len(samples["course_sync"]) < 10:
                samples["course_sync"].append(f"[{i}] {name} cat={CATS[cat]} -> course={course}")

        # 4b. Re-classify shifted/corrupted archetypes (preserve valid sweet arch when only lineage==25 is poisoned)
        if is_shifted_archetype(fmt, old_arch, base, course, old_lin, name):
            if course == 3 and old_arch >= 20:
                new_arch = old_arch
            else:
                new_arch = classify_archetype_v15(name, d_ings, techs, fmt, base, course, craft, cat)
            if new_arch != old_arch:
                dbin.arch[i] = new_arch
                stats["fix_archetype"] += 1
                stats[f"fix_arch_fmt{fmt}"] += 1
                if len(samples["arch"]) < 15:
                    samples["arch"].append(
                        f"[{i}] {name} (fmt={fmt}): {ARCHETYPES_24[old_arch]} -> {ARCHETYPES_24[new_arch]}"
                    )

            cur_arch = dbin.arch[i]
            # 4c. Repair ONLY genuinely poisoned lineages (preserve accurate Pass-1/Pass-2 lineages!)
            poisoned_lin = (
                (old_lin == 255)
                or (course == 3 and old_lin < 31)
                or (course != 3 and 31 <= old_lin <= 41)
                or (old_lin == 25 and (course == 3 or cur_arch != ARCH_IDX["stuffed_pastry_pie"]))
                or (old_lin == 20 and old_arch == ARCH_IDX["dumpling"] and cur_arch != ARCH_IDX["dumpling"])
                or (old_lin == 23 and old_arch == ARCH_IDX["flatbread_pizza"] and cur_arch != ARCH_IDX["flatbread_pizza"])
                or (old_lin == 2 and old_arch == ARCH_IDX["grilled_skewer_bbq"] and cur_arch != ARCH_IDX["grilled_skewer_bbq"])
                or (old_lin == 1 and old_arch == ARCH_IDX["fried_crispy_cutlet"] and cur_arch != ARCH_IDX["fried_crispy_cutlet"])
                or (old_lin in (4, 5, 27) and old_arch in (ARCH_IDX["rich_curry_stew"], ARCH_IDX["braised_legume_dal"]) and cur_arch not in (ARCH_IDX["rich_curry_stew"], ARCH_IDX["braised_legume_dal"]))
                or (old_lin in (3, 4, 7) and old_arch in (ARCH_IDX["roasted_meat_poultry"], ARCH_IDX["seafood_stew_roast"]) and cur_arch == ARCH_IDX["grilled_skewer_bbq"])
                or (old_lin == 7 and old_arch == ARCH_IDX["seafood_stew_roast"] and cur_arch != ARCH_IDX["seafood_stew_roast"])
            )
            if poisoned_lin:
                new_lin = infer_lineage_from_arch(name, blurb, d_ings, cur_arch, fmt, base, craft, course, veg)
                if new_lin != old_lin:
                    dbin.lineage[i] = new_lin
                    stats["fix_lineage"] += 1
                    if old_lin == 25:
                        stats["fix_lineage_25"] += 1
                    if len(samples["lineage"]) < 15:
                        old_ln = atlas["lineages"][old_lin] if old_lin < len(atlas["lineages"]) else "none"
                        new_ln = atlas["lineages"][new_lin] if new_lin < len(atlas["lineages"]) else "none"
                        samples["lineage"].append(f"[{i}] {name}: {old_ln} -> {new_ln}")

    # -----------------------------------------------------------------------
    # Report summary
    # -----------------------------------------------------------------------
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== V15 ROUND 1 P0 FIXES ({mode}) | {n:,} dishes ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:28s}: {v:,}")
    for key, lst in samples.items():
        if lst:
            print(f"\nSample {key} changes:")
            for s in lst:
                print(f"  {s}")

    if args.apply:
        atlas_path.write_text(
            json.dumps(atlas, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        dishes_path.write_bytes(dbin.to_bytes())
        print(f"\n✅ Wrote repaired {atlas_path} and {dishes_path}")
    else:
        print("\n(Dry run only — pass --apply to write changes)")


if __name__ == "__main__":
    main()
