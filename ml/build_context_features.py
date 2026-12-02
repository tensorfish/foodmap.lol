#!/usr/bin/env python3
"""
Phase 1 Context, History & Cross-Cultural Equivalence Feature Miner (FlavorNet-V10).

Mines real recipe-book & encyclopedia sources in `ml/raw/` plus culinary history,
climate regimes (`ml/country_climates.py`), national/seasonal/holiday canons,
20-dim context/history/abstract-role vectors, 128-dim semantic cookbook TF-IDF+SVD
embeddings, and 48 fine-grained cross-cultural culinary equivalence lineages across
all 213 countries, 21,605 catalog dishes, and 146,859 training rows.

Outputs:
- `ml/processed_v9_countries/context_v10.npz`:
    tr_ctx            : float32 [n_train, 20]
    cat_ctx           : float32 [n_catalog, 20]
    tr_climate        : uint8   [n_train]
    cat_climate       : uint8   [n_catalog]
    cat_is_national   : uint8   [n_catalog]
    cat_text_svd      : float32 [n_catalog, 128]  (L2-normalized)
    tr_text_svd       : float32 [n_train, 128]    (L2-normalized)
    cat_equiv_lineage : int32   [n_catalog]       (-1 or 0..K-1)
    tr_equiv_lineage  : int32   [n_train]         (-1 or 0..K-1)
- `ml/processed_v9_countries/context_meta_v10.json`
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

csv.field_size_limit(sys.maxsize)

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from country_climates import CLIMATE_ORDER, CLIMATE_TO_IDX, COUNTRY_CLIMATE, verify_leaves_coverage

RAW_DIR = BASE_DIR / "raw"
PROC_DIR = BASE_DIR / "processed_v9_countries"

# ---------------------------------------------------------------------------
# 1. Exact 20-Dim Context, History & Abstract-Role Contract (FlavorNet-V10)
# ---------------------------------------------------------------------------

CONTEXT_DIMS: List[str] = [
    "national_iconic",         # 0
    "festive_holiday",         # 1
    "street_hawker",           # 2
    "everyday_home",           # 3
    "breakfast_brunch",        # 4
    "dessert_treat",           # 5
    "warming_comfort",         # 6
    "cooling_refreshing",      # 7
    "harvest_seasonal",        # 8  (STRICTLY 0.0 for tropical countries!)
    "served_chilled",          # 9
    "communal_feast",          # 10
    "heritage_classic",        # 11
    "restorative_stamina",     # 12
    "handheld_portable",       # 13
    "royal_court_banquet",     # 14
    "humble_peasant_soul",     # 15
    "diaspora_trade_lineage",  # 16
    "condiment_dip_ritual",    # 17
    "fermented_umami_aged",    # 18
    "textural_contrast",       # 19
]
CTX_IDX: Dict[str, int] = {name: i for i, name in enumerate(CONTEXT_DIMS)}

# Semantic phrases associated with each context dim (used to enrich TF-IDF/SVD alignment)
CTX_SEMANTIC_PHRASES: List[str] = [
    "iconic national dish signature heritage flagship",
    "festive holiday celebration festival christmas lunar new year feast",
    "street food hawker market vendor night market casual stall",
    "everyday home cooking family weeknight homestyle household",
    "breakfast brunch morning staple sunrise cafe",
    "dessert sweet treat pastry confection indulgence",
    "warming comfort cozy hearty steaming slow simmered cold weather",
    "cooling refreshing crisp light hot weather summer tropical fresh",
    "autumn harvest orchard spiced squash pumpkin fall seasonal",
    "served chilled cold refrigerated iced frozen refreshing",
    "communal feast shared platter family centerpiece gathering potluck",
    "heritage classic traditional heirloom ancestral time honored",
    "restorative stamina healing hangover cure sick day tonic broth",
    "handheld portable pocket wrapped folded street bite grab go",
    "royal court imperial palace ceremonial banquet wedding regal",
    "humble peasant working class frugal rustic soul food elevated",
    "diaspora trade route silk road maritime colonial cultural fusion",
    "condiment dipping sauce tableside accompaniment salsa chutney",
    "fermented pickled aged cured umami tangy cultured",
    "textural contrast crispy crunchy exterior tender silky interior",
]

# ---------------------------------------------------------------------------
# 2. 48 Fine-Grained Cross-Cultural Culinary Equivalence Lineages
# ---------------------------------------------------------------------------

# Each entry: (lineage_id, course_guard, title_pattern, text_pattern)
# course_guard: "savory" (course_idx != 3), "sweet" (course_idx == 3), or "any"
LINEAGE_SPECS: List[Tuple[str, str, str, str]] = [
    # --- Savory Poultry, Meat & Seafood (0..8) ---
    (
        "poached_chilled_chicken_lineage",
        "savory",
        r"\b(hainanese chicken|khao man gai|com ga|ga luoc|bai qie ji|white cut chicken|koushui ji|mouthwatering chicken|bang bang chicken|zui ji|drunken chicken|coronation chicken|cerkes tavugu|circassian chicken|satsivi|poule au pot|samgyetang|bollito misto|vitello tonnato|chicken salad with|poached chicken|boiled chicken with)\b",
        r"\b(poached chicken|chilled poached chicken|white cut chicken|ginger scallion oil|ginseng chicken|chilled sliced poultry|chicken rice with ginger)\b",
    ),
    (
        "crispy_breaded_cutlet",
        "savory",
        r"\b(tonkatsu|katsu|schnitzel|milanesa|cotoletta|chicken parmigiana|chicken parm|fish and chips|karaage|tempura|fried chicken|korean fried|yangnyeom|ayam goreng|ayam penyet|katsu curry|chicken kiev|pork cutlet|chicken cutlet|cordon bleu|battered fish|crispy pork|akabenzi|akabenz|crispy pata|peixinhos|fritto misto|fried catfish|kushikatsu)\b",
        r"\b(panko|breaded cutlet|deep fried cutlet|golden crisp crust|battered and fried|crispy fried chicken)\b",
    ),
    (
        "skewered_charcoal_bbq",
        "savory",
        r"\b(satay|sate|yakitori|souvlaki|kebab|kabob|kabab|shashlik|shish|adana|iskender|kofta|kofte|suya|brochette|anticucho|churrasco|asado|picanha|carne asada|bulgogi|galbi|kalbi|samgyeopsal|jerk chicken|jerk pork|tandoori|tikka(?!\s+masala)|pollo a la brasa|inihaw|inasal|ikan bakar|ayam bakar|ayam percik|barbecue|bbq|smoked brisket|pork ribs|baby back ribs|spit roasted|pinchos|espada|sosatie|braai|nyama choma|mishkaki|tsukune)\b",
        r"\b(charcoal grill|skewered|flame grilled|wood smoke|barbecue pit|grilled skewer|tandoor)\b",
    ),
    (
        "roasted_feast_poultry",
        "savory",
        r"\b(peking duck|roast duck|duck confit|duck a l orange|roast goose|roast turkey|roast chicken|coq au vin|lechon|cochinillo|suckling pig|prime rib|roast lamb|kleftiko|mechoui|beef wellington|porchetta|char siu|siu yuk|roast pork|rack of lamb|crown roast|kuzu tandir|leg of lamb|butterflied chicken|peri peri chicken|piri piri chicken|pollo asado|poulet roti|herb roasted chicken)\b",
        r"\b(whole roasted|festive roast|crispy skin duck|oven roasted joint|carving centerpiece)\b",
    ),
    (
        "slow_braised_red_meat",
        "savory",
        r"\b(bourguignon|osso buco|goulash|gulyas|porkolt|sauerbraten|rendang|hong shao|red braised|dongpo|birria|carnitas|cochinita pibil|ropa vieja|irish stew|pot roast|pot au feu|cassoulet|tagine|tajine|nihari|rogan josh|bo kho|kaldereta|caldereta|mechado|feijoada|doro wat|sega wat|stroganoff|paprikash|carbonnade|stifado|daube|blanquette|spezzatino|brasato|stracotto|fesenjan|ghormeh sabzi|abgoosht|haleem|korma|oxtail stew|lamb shank|short rib|brisket braise|choucroute|bigos|mole poblano|mole negro|estofado|seco de|carne guisada|pepperpot|igisafuria|luwombo|bobotie)\b",
        r"\b(slow braised|fall off the bone|long simmered meat|wine braised|clay pot stew|fork tender stew)\b",
    ),
    (
        "rich_spiced_braised_curry",
        "savory",
        r"\b(curry|butter chicken|murgh makhani|tikka masala|vindaloo|xacuti|chettinad|madras|jalfrezi|bhuna|dhansak|dopiaz|saag|palak paneer|kadai|karahi|malai kofta|massaman|panang|green curry|red curry|yellow curry|khao soi|gulai|kari|masak lemak|kapitan|pongteh|buah keluak|kare kare|mafe|maffe|egusi|groundnut stew|peanut stew|yassa|bunny chow|cape malay|colombo|sorpotel|pandi curry|korma|chana masala|aloo matar)\b",
        r"\b(aromatic curry|spiced gravy|coconut curry|masala sauce|curry paste|simmered curry)\b",
    ),
    (
        "acid_cured_cold_seafood",
        "savory",
        r"\b(ceviche|cebiche|tiradito|aguachile|kinilaw|kilawin|poisson cru|ota ika|kokoda|sashimi|poke|carpaccio|crudo|gravlax|gravadlax|escabeche|pickled herring|matjes|tartare|tuna tataki|smoked salmon|lox|boquerones|vongole crudo|raw oyster|shrimp cocktail|coctel de camaron)\b",
        r"\b(lime cured|citrus cured|raw fish|vinegar cured|chilled seafood|leche de tigre)\b",
    ),
    (
        "coastal_fish_stew",
        "savory",
        r"\b(bouillabaisse|cioppino|moqueca|caldeirada|zarzuela|cacciucco|brodetto|suquet|cullen skink|clam chowder|seafood chowder|fish chowder|seafood gumbo|ukha|lohikeitto|fish soup|seafood stew|bacalao|bacalhau|chili crab|chilli crab|black pepper crab|fish moilee|goan fish|malvani fish|asam pedas|fish head curry|pindang|ikan kuah|canh chua|sinigang na|shorshe ilish|machher jhol|chepala pulusu|gambas al ajillo|moules marinieres|garlic butter shrimp|camarones|scampi|fish stew|pepper soup)\b",
        r"\b(coastal seafood|fisherman stew|shellfish broth|seafood simmer|poached fish in broth)\b",
    ),
    (
        "fermented_sour_stew",
        "savory",
        r"\b(kimchi jjigae|kimchi stew|doenjang jjigae|budae jjigae|sundubu jjigae|choucroute|sauerkraut|bigos|zurek|borscht|borsch|solyanka|rassolnik|schi|shchi|sinigang|canh chua|asam laksa|tom yum|tom yam|tom kha|adobo|suan cai|sour fish|rasam|sambar|pakhala|axone|tempoyak|khorisa|tarhana|kapusniak|segedinsky)\b",
        r"\b(fermented cabbage|pickled mustard|sour tamarind broth|fermented soybean paste|tangy sour stew)\b",
    ),
    # --- Soups, Noodles & Pasta (9..15) ---
    (
        "warming_noodle_broth",
        "savory",
        r"\b(ramen|tonkotsu|shoyu ramen|miso ramen|pho|bun bo hue|hu tieu|mi quang|cao lau|laksa|curry laksa|sarawak laksa|khao soi|boat noodle|beef noodle soup|lanzhou|wonton noodle|wonton soup|udon|kitsune udon|nabeyaki|soba soup|mohinga|soto mie|bakso|batchoy|mami|thukpa|laghman|ash reshteh|chicken noodle soup|noodle soup|vermicelli soup|kalguksu|jjamppong)\b",
        r"\b(noodle broth|slurp|steaming noodles in broth|aromatic noodle soup|simmered bone broth noodles)\b",
    ),
    (
        "cold_noodle_salad",
        "savory",
        r"\b(naengmyeon|mul naengmyeon|bibim naengmyeon|zaru soba|hiyashi chuka|somen|kongguksu|bibim guksu|liangpi|cold sesame noodle|cold noodle|chilled noodle|bun cha|bun thit nuong|bun bo nam bo|yum woon sen|glass noodle salad|cold soba|soba salad)\b",
        r"\b(chilled noodles|iced broth noodles|cold dipping noodles|refreshing noodle salad)\b",
    ),
    (
        "wok_street_noodle",
        "savory",
        r"\b(pad thai|pad see ew|pad kee mao|drunken noodle|char kway teow|char hor fun|hokkien mee|kolo mee|mee goreng|mie goreng|bami goreng|bakmi|chow mein|lo mein|chow fun|dan dan|zha jiang|zhajiangmian|jajangmyeon|japchae|yakisoba|yaki udon|pancit|bihon|canton|kottu|kothu|mazemen|hakka noodle|singapore noodle|stir fried noodle|fried noodle|pan fried noodle|chili oil noodle|biang biang|scallion oil noodle)\b",
        r"\b(wok hei|wok tossed noodles|street fried noodles|stir fried rice noodles|smoky fried noodles)\b",
    ),
    (
        "noodle_pasta_creamy_cheesy",
        "savory",
        r"\b(cacio e pepe|carbonara|alfredo|mac and cheese|macaroni and cheese|kasespatzle|spatzle|truffle pasta|pesto pasta|trofie al pesto|gnocchi alla|vodka pasta|penne alla vodka|fettuccine|linguine|tagliatelle|tajarin|rigatoni|orecchiette|alla gricia|butter noodles|creamy pasta|cheese pasta|four cheese pasta|quattro formaggi|stroganoff noodle)\b",
        r"\b(emulsified cheese pasta|silky creamy pasta|parmesan butter sauce|al dente pasta)\b",
    ),
    (
        "noodle_pasta_tomato_ragu",
        "savory",
        r"\b(bolognese|ragu|amatriciana|puttanesca|arrabbiata|marinara|lasagna|lasagne|baked ziti|pastitsio|cannelloni|manicotti|spaghetti and meatballs|spaghetti alla|norma|pasta al forno|pomodoro|baked pasta|ziti|ravioli in tomato|penne arrabbiata)\b",
        r"\b(tomato meat sauce|slow simmered ragu|baked pasta layers|bechamel meat pasta)\b",
    ),
    (
        "warming_winter_stew_soup",
        "savory",
        r"\b(french onion soup|onion soup|minestrone|ribollita|pasta e fagioli|corn chowder|lobster bisque|bisque|potato leek|vichyssoise hot|split pea soup|matzo ball|chicken soup|avgolemono|canja|cock a leekie|harira|mercimek|lentil soup|kharcho|khash|sancocho|ajiaco|caldo verde|caldo de|bak kut teh|soto ayam|soto betawi|soto|rawon|pozole|menudo|gumbo|mulligatawny|begova corba|tarator hot|kartoffelsuppe|erwtensoep|snert|goulash soup|halaszle|garbure|soupe a l oignon|tomato soup|broccoli cheddar|butternut squash soup|pumpkin soup|mushroom soup|miso soup|tonjiru|seolleongtang|galbitang|gamjatang|haejangguk|tinola|bulalo|sup kambing|sup buntut|oxtail soup|hot and sour soup|egg drop soup|corn soup|borscht|chicken tortilla soup|black bean soup|tuscan soup)\b",
        r"\b(steaming soup|hearty winter soup|warming broth|comforting bowl of soup|simmered vegetable soup)\b",
    ),
    (
        "cold_summer_soup",
        "savory",
        r"\b(gazpacho|salmorejo|ajoblanco|tarator|okroshka|saltibarsciai|cold borscht|chilled borscht|vichyssoise|chilled cucumber soup|cold melon soup|chilled avocado soup|cold tomato soup|chilled soup|cold soup|cold pea soup)\b",
        r"\b(served ice cold|chilled raw tomato soup|refreshing cold summer soup|cold yogurt cucumber soup)\b",
    ),
    # --- Rice, Grains & Porridge (16..19) ---
    (
        "spiced_aromatic_rice_feast",
        "savory",
        r"\b(biryani|pulao|pulav|pilaf|pilau|plov|palov|kabuli|kabsa|mandi|maqluba|mansaf|tahchin|zereshk polo|baghali polo|sabzi polo|jollof|thieboudienne|ceebu jen|benachin|arroz con pollo|inkoko n umuceri|nasi lemak|nasi kerabu|nasi dagang|nasi kuning|nasi minyak|nasi briyani|nasi kandar|nasi uduk|nasi liwet|nasi padang|jambalaya|gallo pinto|rice and peas|arroz con gandules|moro de|waakye|pabellon|locrio|dirty rice|saffron rice|spiced rice|jeera rice|pulihora|tamarind rice|coconut rice|jadoh|hashweh)\b",
        r"\b(fragrant spiced rice|layered rice feast|aromatic basmati|saffron pilaf|ceremonial rice dish)\b",
    ),
    (
        "rice_fried_wok",
        "savory",
        r"\b(nasi goreng|fried rice|yangzhou|kimchi fried rice|bibimbap|dolsot|omurice|chaufa|arroz chaufa|khao pad|sinangag|pineapple fried rice|claypot rice|bao zai fan|kamameshi|yakimeshi|tacu tacu|arroz frito|chahan)\b",
        r"\b(wok fried rice|crispy rice crust|socarrat|sizzling rice bowl|day old rice stir fry)\b",
    ),
    (
        "rice_creamy_risotto_paella",
        "savory",
        r"\b(risotto|paella|arroz negro|arroz caldoso|arroz de marisco|arroz a banda|fideua|donburi|katsudon|oyakodon|gyudon|tendon|unadon|chirashi|sushi|nigiri|maki|poke bowl|onigirazu|loco moco|hayashi rice|curry rice|taco rice)\b",
        r"\b(arborio rice|bomba rice|creamy stock infused rice|saffron pan rice|japanese rice bowl)\b",
    ),
    (
        "porridge_congee_mash",
        "savory",
        r"\b(congee|jook|zhou|bubur|lugaw|arroz caldo|khichdi|kichdi|pongal|upma|polenta|grits|kasha|mamaliga|colcannon|champ|aligot|stamppot|hutspot|ugali|fufu|nshima|sadza|banku|tuwo|amala|eba|ambuyat|poi|matoke|mofongo|mangu|funchi|cou cou|mashed potato|potato puree|oatmeal savory|juk|dakjuk|zosui|ochazuke|galho|genfo|asida|harees|jareesh|keshkek)\b",
        r"\b(comforting rice porridge|velvety grain mash|staple cornmeal mush|slow simmered porridge)\b",
    ),
    # --- Savory Dumplings, Handhelds, Flatbreads & Pies (20..26) ---
    (
        "silk_road_dumpling",
        "savory",
        r"\b(jiaozi|gyoza|mandu|baozi|xiao long bao|xiaolongbao|shengjian|wonton|dim sum|shumai|siu mai|har gow|momo|buuz|khuushuur|manti|manty|khinkali|pelmeni|vareniki|varenyky|pierogi|ravioli|tortellini|tortelloni|agnolotti|cappelletti|maultaschen|kreplach|knoedel|knodel|gnocchi|dumpling|potsticker|chuchvara|dushbara|shish barak|kibbeh labaniyeh|pitha savory|modak savory|kuzhi paniyaram)\b",
        r"\b(filled dough parcel|pleated dumpling|steamed stuffed dumpling|silk road dumpling|boiled filled pasta)\b",
    ),
    (
        "handheld_fried_pocket",
        "savory",
        r"\b(empanada|samosa|kachori|pastel(?!\s+de\s+nata)|coxinha|brik|borek|bourek|sambusa|sambousek|curry puff|karipap|epok|chebureki|pirozhki|piroshki|samsa|fatayer|jamaican patty|beef patty|cornish pasty|pasty|sausage roll|scotch egg|arancini|suppli|croquette|croquetas|korokke|kibbeh|falafel|acaraje|spring roll|egg roll|lumpia|cha gio|nem ran|popiah|panzerotto|calzone|knish|bolani|baleada|tequeno|saltena|llapingacho|alcapurria|pastelillo|pastelito|gateau piment|bhaji|pakora|medu vada|vada|batata vada|litti|dhuska|sausage kolache)\b",
        r"\b(golden fried pastry pocket|stuffed savory turnover|crispy filled snack|handheld savory pie)\b",
    ),
    (
        "wrapped_taco_roll",
        "savory",
        r"\b(taco|tacos|burrito|quesadilla|torta|enchilada|flauta|taquito|chimichanga|gordita|sope|tlacoyo|arepa|pupusa|banh mi|goi cuon|summer roll|kathi roll|frankie|shawarma|doner|gyro|gyros|souvlaki wrap|falafel wrap|cheesesteak|po boy|po'boy|burger|hamburger|cheeseburger|cubano|cuban sandwich|lobster roll|reuben|pastrami sandwich|croque monsieur|croque madame|panini|tramezzino|sandwich|club sandwich|blt|smorrebrod|kimbap|gimbap|onigiri|musubi|gua bao|roujiamo|doubles|vada pav|dabeli|roti wrap|roti john|wrap|hot dog|choripan|chivito|francesinha|bifana|bocadillo|pepito|sabich|durum|tantuni|muffuletta|french dip|sloppy joe|bahn mi|sando|katsu sando)\b",
        r"\b(handheld sandwich|folded tortilla|street wrap|stuffed crusty roll|eat with hands)\b",
    ),
    (
        "savory_topped_flatbread",
        "savory",
        r"\b(pizza|focaccia|lahmacun|pide|manakish|manaeesh|khachapuri|flammkuchen|tarte flambee|coca|langos|naan|paratha|kulcha|roti canai|roti prata|murtabak|martabak|chapati|injera|lavash|pita|scallion pancake|cong you bing|shaobing|bing|piadina|pinsa|sfincione|farinata|socca|ceci|pane carasau|damper|bannock|frybread|arepa de|cassava bread|bammy|malawah|lahoh|msemen|harcha|bolillo|garlic bread|cheese bread|pao de queijo|chipa|sourdough|baguette|ciabatta|rye bread|soda bread)\b",
        r"\b(hearth flatbread|blistered crust|griddle flatbread|layered flaky flatbread|wood fired pizza)\b",
    ),
    (
        "savory_crepe_pancake",
        "savory",
        r"\b(dosa|masala dosa|uttapam|appam|pesarattu|neer dosa|okonomiyaki|monjayaki|jeon|pajeon|kimchijeon|bindaetteok|banh xeo|banh khot|jianbing|galette bretonne|buckwheat crepe|blini|latke|boxty|rosti|cachapa|tortilla espanola|spanish omelette|egg foo young|oyster omelette|or luak|apam balik savory|hirayachi|farinata|socca|puda|chilla|besan chilla|pancake savory|potato pancake|zucchini fritter|corn fritter|scallion crepe)\b",
        r"\b(crispy savory crepe|griddle pancake|fermented rice lentil crepe|savory batter cake)\b",
    ),
    (
        "baked_savory_pie_gratin",
        "savory",
        r"\b(shepherd s pie|shepherds pie|cottage pie|pot pie|chicken pot pie|tourtiere|steak and kidney|steak and ale|meat pie|quiche|spanakopita|tiropita|banitsa|gibanica|burek|moussaka|tartiflette|gratin|dauphinois|eggplant parmigiana|melanzane alla parmigiana|empanada gallega|pastel de choclo|pastel de papa|chiles rellenos|casserole|strata|timballo|pasticcio|coulibiac|kurnik|janssons frestelse|macaroni pie|fish pie|stamppot baked|en croute|flamiche|tarte a l oignon|torta pasqualina)\b",
        r"\b(oven baked savory pie|golden gratin|baked casserole|pastry crusted meat pie|bubbling cheese crust)\b",
    ),
    (
        "stuffed_veg_dolma",
        "savory",
        r"\b(dolma|dolmades|sarma|sarmale|golabki|halupki|kohlrouladen|stuffed pepper|stuffed bell pepper|stuffed zucchini|stuffed cabbage|stuffed eggplant|stuffed grape|mahshi|imam bayildi|karniyarik|bharli vangi|gutti vankaya|chile relleno|chiles rellenos|stuffed tomato|stuffed squash|stuffed mushroom|kousa mahshi|sheikh el mahshi|yemista|gemista)\b",
        r"\b(stuffed grape leaves|rolled cabbage parcels|hollowed stuffed vegetables|rice herb stuffed)\b",
    ),
    # --- Legumes, Salads, Dips & Morning Breakfast (27..30) ---
    (
        "legume_comfort_stew",
        "savory",
        r"\b(dal|daal|dahl|dhal|tadka|dal makhani|chana masala|chole|rajma|sambar|black bean|pinto bean|red beans and rice|frijoles|enfrijoladas|chili con carne|chili|baked beans|cassoulet|fabada|feijoada|mujadara|ful medames|foul|koshari|kushari|misir wat|shiro|kik alicha|ibiharage|githeri|fasolada|pasta e fagioli|split pea|lentil stew|chickpea stew|garbanzo|cocido|puchero|hoppin john|lobio|pasulj|gravce tavce|tavce gravce|chana ghugni|kadala|undhiyu|dalma|harira)\b",
        r"\b(simmered lentils|creamy spiced beans|slow cooked legumes|hearty bean stew|chickpea curry)\b",
    ),
    (
        "herb_fresh_salad",
        "savory",
        r"\b(som tum|som tam|papaya salad|larb|laab|nam tok|gado gado|rojak|urap|pecel|karedok|kerabu|tabbouleh|tabouli|fattoush|greek salad|horiatiki|caprese|panzanella|nicoise|caesar salad|cobb salad|waldorf|kachumber|kosambari|kachumbari|shopska|olivier|ensalada|kisir|smashed cucumber|sunomono|namasu|coleslaw|slaw|potato salad|kartoffelsalat|waldorf salad|salad|ceviche salad|curtido|pipirrana|ensalada rusa|vinaigrette salad|shuba|herring under)\b",
        r"\b(crisp fresh salad|tossed herbs and citrus|bright crunchy slaw|dressed fresh vegetables)\b",
    ),
    (
        "dip_mezze_spread",
        "savory",
        r"\b(hummus|baba ganoush|mutabbal|tzatziki|labneh|muhammara|guacamole|pico de gallo|salsa|queso dip|tapenade|taramosalata|skordalia|raita|chutney|achar|sambal|bagna cauda|fondue|pimento cheese|obatzda|rillettes|pate|terrine|bruschetta|crostini|caponata|pkhali|ajvar|zaalouk|taktouka|chakalaka|chimichurri|pebre|aji|nuoc cham|nam jim|romesco|aioli|toum|tahini|mezze|meze|banchan|kimchi|namul|tsukemono|pickles|olive tapenade|eggplant dip|spinach dip|artichoke dip)\b",
        r"\b(creamy dip|mezze sharing spread|scoop with flatbread|tableside condiment|small plate starter)\b",
    ),
    (
        "morning_egg_breakfast",
        "savory",
        r"\b(shakshuka|menemen|cilbir|huevos rancheros|huevos divorciados|huevos|chilaquiles|migas|omelette|omelet|frittata|eggs benedict|scrambled egg|poached egg|deviled egg|soft boiled egg|full english|full irish|kedgeree|tamagoyaki|chawanmushi|egg bhurji|ross omelette|silog|tapsilog|longsilog|tosilog|breakfast burrito|breakfast taco|breakfast sandwich|avocado toast|biscuits and gravy|steak and eggs|hash browns|corned beef hash|scotch woodcock|strata|egg strata|khachapuri adjaruli|akuri|egg drop|tea egg|century egg|balut|loco moco)\b",
        r"\b(morning egg skillet|runny yolk|brunch centerpiece|spiced tomato poached eggs|breakfast hash)\b",
    ),
    # --- Sweet, Bakery & Dessert Lineages (31..41, course_idx == 3) ---
    (
        "festive_holiday_cake_bread",
        "sweet",
        r"\b(panettone|pandoro|stollen|buche de noel|yule log|christmas pudding|plum pudding|figgy pudding|fruitcake|fruit cake|lebkuchen|gingerbread|kugelhopf|kouglof|galette des rois|rosca de reyes|roscon|king cake|pan de muerto|colomba|kulich|paska|babka|challah|tsoureki|vasilopita|bolo rei|bejgli|povitica|semla|lussekatter|mooncake|nian gao|kue lapis|lapis legit|spekkoek|bebinca|black cake|rum cake|kransekake|simnel|barmbrack|st honor|panforte|pfeffernusse|christmas cake|holiday cake|new year cake|easter bread|julekake|makowiec|cozonac|potica|kalach)\b",
        r"\b(christmas bread|festive holiday cake|enriched celebration loaf|candied peel holiday|ceremonial sweet bread)\b",
    ),
    (
        "warm_orchard_fruit_pastry",
        "sweet",
        r"\b(apple pie|apfelstrudel|apple strudel|strudel|tarte tatin|apple crisp|apple crumble|apple cobbler|peach cobbler|cherry pie|berry pie|blueberry pie|blackberry pie|pumpkin pie|sweet potato pie|pecan pie|mince pie|mincemeat|rhubarb pie|pear tart|plum cake|zwetschgendatschi|galette|clafoutis|charlotte|treacle tart|bakewell|pineapple tart|nastar|banoffee|fruit tart|fruit pie|fruit cobbler|crumble|crisp|buckles|pandowdy|betty|flaugnarde|torta di mele|sharlotka|vlaai|crostata|linzer torte|fig tart|apricot tart|quince|tarte aux pommes|tarte aux poires|peach pie|strawberry rhubarb)\b",
        r"\b(baked fruit pie|spiced apple filling|flaky pastry fruit tart|warm orchard dessert|caramelized fruit bake)\b",
    ),
    (
        "chilled_tropical_frozen_dessert",
        "sweet",
        r"\b(gelato|sorbet|sorbetto|granita|ice cream|semifreddo|kulfi|falooda|halo halo|cendol|che|ais kacang|abc|bingsu|patbingsu|kakigori|baobing|es campur|es teler|es cendol|tub tim krob|mango sticky rice|mango sago|paleta|raspado|affogato|bastani|buko pandan|shaved ice|frozen yogurt|popsicle|sherbet|gelati|kulfi|dondurma|spumoni|bombe|parfait frozen|icebox cake|frozen pie|chilled mango|coconut jelly|grass jelly|almond jelly|agar|panna cotta tropical|sago gula melaka|bubur cha cha|aiskrim)\b",
        r"\b(churned frozen dessert|shaved ice dessert|chilled tropical sweet|refreshing coconut ice|ice cold dessert)\b",
    ),
    (
        "creamy_chilled_custard",
        "sweet",
        r"\b(tiramisu|panna cotta|creme brulee|creme caramel|flan|leche flan|pudim|cheesecake|tres leches|mousse|chocolate mousse|posset|pavlova|eton mess|trifle|parfait|zabaglione|sabayon|pastel de nata|egg tart|dan tat|custard tart|mahalabia|muhallebi|shrikhand|mishti doi|rasmalai|rasgulla|sandesh|chhena poda|bavarian cream|blancmange|pot de creme|cassata|zuppa inglese|floating island|ile flottante|clotted cream|custard|pudding chilled|crema catalana|natillas|dulce de leche|suspiro|tembleque|haupia|maja blanca|bavarois|charlotte russe|profiterole|eclair|cream puff|choux|mille feuille|napoleon|tiramis)\b",
        r"\b(silky chilled custard|whipped cream meringue|velvety mascarpone|caramelized custard|chilled creamy dessert)\b",
    ),
    (
        "milk_rice_pudding",
        "sweet",
        r"\b(rice pudding|arroz con leche|kheer|payasam|firni|phirni|sheer khurma|seviyan|sutlac|riz au lait|milchreis|risalamande|bread pudding|sticky toffee pudding|double ka meetha|shahi tukda|umm ali|om ali|tapioca pudding|sago pudding|pulut hitam|bubur ketan hitam|champorado|mazamorra|koliva|semolina pudding|grits pudding|indian pudding|malva pudding|self saucing pudding|spotted dick|treacle pudding|butterscotch pudding|banana pudding|bread and butter pudding)\b",
        r"\b(simmered milk pudding|spiced rice pudding|warm comfort pudding|soaked bread pudding|cardamom milk sweet)\b",
    ),
    (
        "fried_sweet_dough",
        "sweet",
        r"\b(churro|churros|beignet|donut|doughnut|paczki|berliner|malasada|zeppole|bomboloni|loukoumades|lokma|jalebi|gulab jamun|malpua|funnel cake|sopapilla|bunuelo|picarones|mandazi|puff puff|koeksister|oliebollen|krapfen|pisang goreng|banana fritter|apple fritter|hotteok|sata andagi|sufganiyot|struffoli|cannoli|chiacchiere|cenci|frappe|angel wings|faworki|chrusciki|rosquillas|pestiños|tulumba|zalabia|awameh|bofrot|mikate|vetkoek sweet|frybread sweet|churro bites|fried dough|fried banana|turon)\b",
        r"\b(golden fried sweet dough|syrup soaked fritter|dusted powdered sugar|crisp hollow pastry|deep fried doughnut)\b",
    ),
    (
        "nut_honey_layered_pastry",
        "sweet",
        r"\b(baklava|kunafa|knafeh|kanafeh|kataifi|kadaifi|galaktoboureko|basbousa|revani|namoura|maamoul|qatayef|halva|halwa|kaju katli|barfi|burfi|ladoo|laddu|mysore pak|pootharekulu|ghevar|turron|marzipan|florentine|praline|nougat|pecan tart|walnut tart|almond tart|frangipane|pistachio cake|baklavas|mille feuille nut|polvoron nut|mazapan|sohan|gaz|pasteli|sesame brittle|chikki|peanut brittle|croquant)\b",
        r"\b(phyllo layers honey|pistachio walnut syrup|rose water cardamom pastry|nutty honey confection)\b",
    ),
    (
        "chocolate_dark_cake",
        "sweet",
        r"\b(sachertorte|black forest|schwarzwalder|chocolate cake|lava cake|molten chocolate|fondant au chocolat|brownie|blondie|opera cake|devil s food|kladdkaka|torta caprese|brigadeiro|chocolate tart|ganache|fudge|chocolate fudge|tiffin|rocky road|mud cake|mud pie|german chocolate|red velvet|chocolate souffle|chocolate marquise|chocolate torte|baci|truffle chocolate|chocolate bark|s mores|smores|mississippi mud|chocotorta|marquesa)\b",
        r"\b(rich dark chocolate|fudgy cocoa cake|decadent chocolate ganache|molten chocolate center)\b",
    ),
    (
        "citrus_bright_tart",
        "sweet",
        r"\b(key lime pie|lime pie|lemon tart|tarte au citron|lemon meringue|lemon bar|lemon drizzle|lemon cake|passionfruit|passion fruit|orange cake|orange olive oil|polenta cake|yuzu|calamansi|strawberry shortcake|victoria sponge|angel food|chiffon cake|pandan cake|pandan chiffon|castella|matcha cake|berry shortcake|raspberry tart|strawberry tart|citrus cake|grapefruit|tangerine cake|blood orange|limoncello cake|amalfi lemon)\b",
        r"\b(zesty lemon curd|bright citrus tart|light sponge cake|tangy berry dessert|airy chiffon)\b",
    ),
    (
        "cookie_tea_biscuit",
        "sweet",
        r"\b(shortbread|biscotti|cantucci|macaron|macaroon|madeleine|financier|alfajor|polvoron|anzac|snickerdoodle|chocolate chip cookie|oatmeal cookie|peanut butter cookie|sugar cookie|gingersnap|speculaas|speculoos|stroopwafel|spritz|linzer cookie|rugelach|hamantaschen|kourabiedes|melomakarona|amaretti|pizzelle|kuih bangkit|nankhatai|fortune cookie|dorayaki|wagashi|yokan|scottish tablet|tablet fudge|toffee|butterscotch|turkish delight|lokum|biscuit|cookie|wafer|tuile|palmier|sable|meringue cookie|brutti ma buoni|baci di dama|vanillekipferl|zimtsterne|springerle|pepparkakor|kletskop|tuiles|chinsuko|pineapple cake)\b",
        r"\b(crisp tea biscuit|buttery shortbread|crisp cookie|bite sized confection|afternoon tea sweet)\b",
    ),
    (
        "sweet_breakfast_bakery",
        "sweet",
        r"\b(croissant|pain au chocolat|brioche|cinnamon roll|cinnamon bun|kanelbulle|cardamom bun|scone|muffin|pancake|waffle|crepe|french toast|pain perdu|kaiserschmarrn|blintz|syrniki|kolache|danish|kouign amann|ensaimada|concha|pan dulce|pandesal|pineapple bun|bolo bao|melonpan|taiyaki|bungeoppang|kaya toast|banana bread|zucchini bread|coffee cake|crumpet|dutch baby|poffertjes|aebleskiver|popovers|sticky bun|monkey bread|granola|bircher muesli|acai bowl|baghrir|apam balik|serabi|martabak manis|eggette|egg waffle|souffle pancake|liege waffle|brussels waffle|beignet morning)\b",
        r"\b(flaky morning pastry|griddle breakfast cake|maple syrup breakfast|morning cafe viennoiserie)\b",
    ),
    # --- Extra High-Value Cross-Cultural Lineages (42..47) ---
    (
        "wok_glaze_stirfry",
        "savory",
        r"\b(kung pao|gong bao|mapo tofu|three cup|san bei|general tso|orange chicken|sweet and sour|sesame chicken|beef and broccoli|pad kra pao|pad krapow|cashew chicken|lomo saltado|teriyaki|ginger scallion|salt and pepper|chili chicken|chili paneer|manchurian|dakgalbi|jeyuk|black pepper beef|mongolian beef|moo shu|twice cooked pork|hui guo rou|yuxiang|stir fry|stir fried|pepper steak|garlic shrimp wok|kaprao|pad prik|la zi ji|chongqing chicken|chicken 65|gobi manchurian|sisig)\b",
        r"\b(high heat wok|glossy stir fry|velveted meat|caramelized wok glaze|seared spicy stir fry)\b",
    ),
    (
        "roasted_veg_medley",
        "savory",
        r"\b(ratatouille|caponata|briami|tourlou|baingan bharta|aloo gobi|aloo posto|palak|saag|undhiyu|avial|pinakbet|pakbet|sukuma wiki|isombe|eggplant curry|aubergine|vegetable tagine|roasted cauliflower|roasted carrot|roasted Brussels|roasted squash|glazed carrot|green bean casserole|collard greens|creamed spinach|braised cabbage|rotkohl|red cabbage|roasted beetroot|gobi|bhindi|okra|bhartha|pisto|samfaina|escalivada|peperonata|ciambotta|caviar d aubergine|eggplant garlic)\b",
        r"\b(braised seasonal vegetables|charred smoky eggplant|simmered greens|herb roasted vegetable medley)\b",
    ),
    (
        "smoked_cured_charcuterie_plate",
        "savory",
        r"\b(pastrami|corned beef|pulled pork|pork belly|eisbein|schweinshaxe|sausage|bratwurst|currywurst|weisswurst|chorizo|kielbasa|longganisa|lap cheong|haggis|black pudding|boudin|andouille|jamon|prosciutto|bresaola|biltong|jerky|bacon|gammon|ham glaze|glazed ham|cassoulet sausage|bangers and mash|toad in the hole|boerewors|merguez|cevapi|cevapcici|pljeskavica|mititei|mici|lukanka|sujuk|sucuk|pastirma|salted pork|tasso|smoked pork|smoked duck)\b",
        r"\b(cured smoked meat|spiced artisan sausage|charcuterie|slow smoked pork|crispy skin knuckle)\b",
    ),
    (
        "street_chaat_crispy_snack",
        "savory",
        r"\b(pani puri|golgappa|bhel puri|sev puri|aloo tikki|papdi chaat|dahi bhalla|dahi puri|chaat|dhokla|khandvi|patatas bravas|tapas|nachos|elote|esquites|tostones|patacones|plantain chips|yuca frita|takoyaki|poutine|loaded fries|french fries|frites|chips|onion rings|hushpuppies|keropok|krupuk|chicharron|pork rinds|calamari|fried squid|buffalo wings|chicken wings|mozzarella sticks|jalapeno poppers|corn dog|tteokbokki|topokki|bhel|pav bhaji|misal pav|sev|farsan|boondi|papadum|poppadom)\b",
        r"\b(crunchy street snack|chaat chutney crunch|crispy fried bar snack|night market bite)\b",
    ),
    (
        "steamed_leaf_wrapped",
        "savory",
        r"\b(tamale|tamales|hallaca|humita|pamonha|zongzi|lo mai gai|otak otak|pepes|botok|bhetki paturi|paturi|karimeen pollichathu|pollichathu|fish amok|amok trey|laulau|pasteles|moi moi|moin moin|kenkey|abolo|luwombo|banh chung|banh tet|en papillote|banana leaf|lotus leaf|corn husk|steamed fish in leaf|khao tom|lemper|lontong)\b",
        r"\b(wrapped in banana leaf|steamed in lotus leaf|corn husk parcel|leaf wrapped aromatic)\b",
    ),
    (
        "sweet_chewy_rice_cake_kuih",
        "sweet",
        r"\b(mochi|daifuku|dango|warabimochi|tteok|songpyeon|injeolmi|yakgwa|kuih|kue|onde onde|klepon|kuih lapis|seri muka|ang ku kueh|putu piring|putu mayam|biko|bibingka|puto|kutsinta|suman|sapin sapin|palitaw|maja|khanom chan|khanom krok|khanom|banh da lon|banh bo|banh troi|tangyuan|modak|pitha|til pitha|kue putu|dadar gulung|wako|sweet rice cake|glutinous rice cake|sticky rice cake|lo mai chi|mango mochi|butter mochi|bibingka)\b",
        r"\b(chewy glutinous rice cake|pandan coconut kuih|steamed sweet rice dumpling|bouncy mochi sweet)\b",
    ),
]

LINEAGE_NAMES: List[str] = [spec[0] for spec in LINEAGE_SPECS]
LINEAGE_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(LINEAGE_NAMES)}
N_LINEAGES = len(LINEAGE_NAMES)

COMPILED_LINEAGES: List[Tuple[int, str, re.Pattern, re.Pattern]] = [
    (
        i,
        guard,
        re.compile(tpat, re.IGNORECASE),
        re.compile(xpat, re.IGNORECASE),
    )
    for i, (_name, guard, tpat, xpat) in enumerate(LINEAGE_SPECS)
]

# ---------------------------------------------------------------------------
# 3. Curated World National Dishes, Seasonal/Holiday & Abstract-History Canon
# ---------------------------------------------------------------------------

# High-precision national/flagship dish regexes (plus leaves_v9 iconicDishes matching!)
NATIONAL_CANON_RE = re.compile(
    r"\b("
    r"hainanese chicken rice|khao man gai|pad thai|tom yum|som tum|massaman|green curry|mango sticky rice|"
    r"pho|banh mi|bun cha|bun bo hue|goi cuon|com ga|banh xeo|banh chung|"
    r"nasi lemak|rendang|laksa|char kway teow|bak kut teh|roti canai|satay|cendol|chili crab|chilli crab|nasi goreng|gado gado|soto ayam|rawon|ayam penyet|"
    r"adobo|sinigang|lechon|halo halo|kare kare|sisig|pancit|lumpia|arroz caldo|"
    r"fish amok|mohinga|larb|laab|ambuyat|"
    r"peking duck|mapo tofu|kung pao|xiao long bao|jiaozi|dim sum|hot pot|char siu|dan dan|bai qie ji|beef noodle soup|mooncake|"
    r"ramen|tonkotsu|sushi|tempura|tonkatsu|okonomiyaki|udon|zaru soba|miso soup|sukiyaki|takoyaki|matcha|"
    r"kimchi jjigae|bibimbap|bulgogi|samgyetang|samgyeopsal|tteokbokki|naengmyeon|japchae|galbi|doenjang jjigae|"
    r"biryani|hyderabadi biryani|butter chicken|murgh makhani|masala dosa|rogan josh|dal makhani|samosa|gulab jamun|tandoori chicken|chole bhature|vada pav|palak paneer|nihari|haleem|shorshe ilish|kottu|momo|dal bhat|ema datshi|kabuli pulao|plov|beshbarmak|buuz|manty|laghman|"
    r"french onion soup|boeuf bourguignon|coq au vin|cassoulet|ratatouille|bouillabaisse|croissant|creme brulee|tarte tatin|quiche lorraine|poule au pot|pot au feu|buche de noel|"
    r"pizza margherita|pizza napoletana|carbonara|cacio e pepe|bolognese|lasagna|risotto|osso buco|tiramisu|gelato|panettone|panna cotta|arancini|vitello tonnato|ribollita|bollito misto|cannoli|"
    r"paella|gazpacho|salmorejo|tortilla espanola|jamon|churros|fabada|patatas bravas|croquetas|bacalhau|pastel de nata|caldo verde|francesinha|"
    r"fish and chips|shepherd s pie|shepherds pie|beef wellington|cornish pasty|roast beef|sticky toffee pudding|mince pie|haggis|cullen skink|irish stew|colcannon|cawl|coronation chicken|"
    r"wiener schnitzel|schnitzel|apfelstrudel|sachertorte|kaiserschmarrn|tafelspitz|sauerbraten|currywurst|bratwurst|stollen|kasespatzle|black forest|fondue|raclette|rosti|"
    r"moules frites|stamppot|stroopwafel|smorrebrod|meatballs|kanelbulle|gravlax|rakfisk|lohikeitto|karjalanpiirakka|hakarl|"
    r"borscht|pelmeni|blini|beef stroganoff|solyanka|okroshka|pierogi|bigos|zurek|goulash|paprikash|sarma|moussaka|souvlaki|tzatziki|spanakopita|baklava|avgolemono|khachapuri|khinkali|satsivi|dolma|cevapi|shopska|burek|mamaliga|"
    r"kebab|iskender|lahmacun|menemen|cerkes tavugu|kunafa|knafeh|hummus|falafel|tabbouleh|shawarma|mansaf|kabsa|mandi|maqluba|fesenjan|ghormeh sabzi|tahdig|shakshuka|koshari|ful medames|tagine|couscous|pastilla|harira|"
    r"jollof|thieboudienne|egusi|suya|mafe|doro wat|injera|nyama choma|ugali|isombe|inkoko n umuceri|akabenzi|nshima|bobotie|bunny chow|braai|peri peri|piri piri|muamba|romazava|dholl puri|"
    r"tacos al pastor|mole poblano|pozole|chilaquiles|tamales|ceviche|lomo saltado|causa|anticucho|feijoada|moqueca|pao de queijo|coxinha|brigadeiro|asado|empanada|milanesa|chivito|pastel de choclo|arepa|bandeja paisa|ajiaco|pabellon|saltena|sopa paraguaya|sancocho|gallo pinto|pupusa|baleada|ropa vieja|jerk chicken|ackee|mofongo|doubles|pepperpot|"
    r"apple pie|pumpkin pie|gumbo|jambalaya|philly cheesesteak|clam chowder|barbecue brisket|buffalo wings|mac and cheese|poutine|tourtiere|butter tart|nanaimo bar|"
    r"pavlova|lamington|meat pie|anzac biscuit|hangi|kokoda|poisson cru|palusami"
    r")\b",
    re.IGNORECASE,
)

# Derivative/fusion words that prevent a remix from being flagged as THE pure national icon
# unless it already has very high popularity (>= 9.0) or exact canonical title match
DERIVATIVE_REMIX_RE = re.compile(
    r"\b(bites|dip|slider|sliders|quesadilla|pizza|pasta|skillet|cheesecake|martini|smoothie|cupcake|muffin|miso|vegan|keto|air fryer|instant pot|slow cooker|crockpot|microwave|5 ingredient|easy|quick|lazy|copycat|hack|inspired|style|fusion|twist|remix|loaded|nachos|ode to|tribute|m\.l\.)\b",
    re.IGNORECASE,
)

# Per-dimension lexical cue patterns (mined from title + blurb + raw recipe-book descriptions/tags/instructions)
DIM_PATTERNS: Dict[int, Tuple[re.Pattern, re.Pattern]] = {
    # (strong_pattern, mild_pattern)
    CTX_IDX["festive_holiday"]: (
        re.compile(
            r"\b(christmas|xmas|holiday|thanksgiving|easter|diwali|eid|ramadan|lunar new year|chinese new year|tet|chuseok|seollal|mid autumn|hanukkah|chanukah|passover|rosh hashanah|new year|carnival|mardi gras|day of the dead|dia de los muertos|epiphany|midsummer|yule|festive|celebration|celebratory|wedding|festival|panettone|pandoro|stollen|buche de noel|mince pie|christmas pudding|fruitcake|lebkuchen|gingerbread|galette des rois|rosca de reyes|king cake|pan de muerto|kulich|paska|mooncake|nian gao|zongzi|banh chung|songpyeon|tteokguk|osechi|gulab jamun|modak|sheer khurma|baklava|knafeh|kunafa|maamoul|qatayef|melomakarona|vasilopita|bolo rei|turron|pumpkin pie|pecan pie|pavlova|bejgli|povitica|semla|lussekatter|kransekake|bebinca|roast goose|roast turkey)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(feast|special occasion|sunday dinner|sunday roast|banquet|ceremonial|anniversary|birthday|party|gathering|winter holiday|spring festival|harvest festival|apple pie|apfelstrudel|tarte tatin|sticky toffee|trifle|tiramisu|cannoli|cassata|mole poblano|tamales|pozole|lechon|hyderabadi biryani|mansaf|kabsa|fesenjan|rendang|doro wat|inkoko|jollof|borscht|vareniki|paczki|kolaczki|challah|babka|latke|matzo ball|kugel|sarma|gibanica)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["street_hawker"]: (
        re.compile(
            r"\b(street food|hawker|night market|food stall|cart|vendor|kopitiam|mamak|izakaya|yatai|pojangmacha|taqueria|dhaba|chaat|street snack|street classic|hainanese chicken rice|khao man gai|pad thai|char kway teow|laksa|satay|roti canai|roti prata|nasi lemak|cendol|halo halo|banh mi|pho|goi cuon|banh xeo|tacos al pastor|elote|esquites|arepa|pupusa|empanada|coxinha|pastel|acaraje|samosa|vada pav|pani puri|pav bhaji|kathi roll|dosa|takoyaki|okonomiyaki|yakitori|ramen|tteokbokki|hotteok|kimbap|jianbing|roujiamo|baozi|gua bao|dan dan|shawarma|doner|falafel|gyro|souvlaki|lahmacun|simit|suya|brochette|akabenzi|bunny chow|doubles|jerk|currywurst|poutine|philly cheesesteak|hot dog|pretzel|churros|beignet|arancini|suppli|fish and chips|kottu|momo|chebureki|samsa|pirozhki|brik|koshari|ful medames)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(street|market|snack|grab and go|fast casual|stall|stand|skewer|taco|wrap|noodle|fritter|dumpling|flatbread|sandwich|burger|kebab|fry|fried|crispy|bento|takeout|takeaway|food truck|bar snack|tapas|pincho)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["everyday_home"]: (
        re.compile(
            r"\b(weeknight|everyday|homestyle|home cooking|home cooked|household|family dinner|comforting home|staple|daily|peasant|mother s|grandma|grandmother|nonna|abuela|mama|simple|quick dinner|one pot|one pan|sheet pan|weekday|budget|humble|classic home|casserole|skillet|meatloaf|mac and cheese|spaghetti|stir fry|fried rice|dal|khichdi|miso soup|nikujaga|congee|adobo|sinigang|gallo pinto|ugali|nshima|isombe|sukuma wiki|shakshuka|pasta e fagioli|minestrone|shepherd s pie|cottage pie|colcannon|stamppot|irish stew|tortilla espanola|bibimbap|kimchi jjigae|doenjang jjigae)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(easy|quick|home|family|comfort|hearty|filling|wholesome|rustic|traditional|classic|soup|stew|curry|rice|pasta|noodles|beans|lentils|roast|bake|baked|skillet)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["breakfast_brunch"]: (
        re.compile(
            r"\b(breakfast|brunch|morning|sunrise|croissant|pain au chocolat|brioche|pancake|waffle|crepe|french toast|eggs benedict|omelette|omelet|frittata|scrambled eggs|shakshuka|menemen|cilbir|huevos rancheros|chilaquiles|migas|congee|jook|bubur ayam|lugaw|arroz caldo|nasi lemak|kaya toast|roti canai|roti prata|masala dosa|idli|medu vada|pongal|upma|poha|paratha|chole bhature|aloo poori|halwa puri|ful medames|taameya|manakish|labneh|simit|khachapuri|syrniki|blini|kasha|oatmeal|porridge|grits|biscuits and gravy|bagel|lox|hash browns|full english|kedgeree|scone|muffin|cinnamon roll|kanelbulle|cardamom bun|kolache|pan con tomate|tamagoyaki|onigiri|ochazuke|jianbing|youtiao|dim sum|banh cuon|tapsilog|longsilog|silog|pandesal|cachapa|gallo pinto|ackee and saltfish|doubles|mandazi|chechebsa|msemen|baghrir|avocado toast|acai bowl|granola|bircher muesli|dutch baby|crumpet|coffee cake|banana bread)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(egg|eggs|bacon|sausage|maple syrup|oats|oat|yogurt|berry|berries|toast|jam|marmalade|coffee|espresso|tea|pastry|bun|roll|biscuit|skillet|hash|morning)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["dessert_treat"]: (
        re.compile(
            r"\b(dessert|sweet treat|cake|pie|tart|pastry|cookie|biscuit|brownie|pudding|custard|gelato|ice cream|sorbet|granita|mousse|tiramisu|panna cotta|pavlova|cheesecake|flan|creme brulee|baklava|knafeh|kunafa|gulab jamun|jalebi|kheer|payasam|kulfi|halo halo|cendol|bingsu|kakigori|mango sticky rice|mochi|kuih|kue|churros|beignet|donut|doughnut|panettone|stollen|strudel|tarte tatin|cobbler|crumble|crisp|macaron|madeleine|cannoli|sfogliatella|pastel de nata|egg tart|alfajor|brigadeiro|trifle|fudge|toffee|truffle|halva|halwa|barfi|ladoo|mooncake|parfait|confection|candy|sweet)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(sweetened|sugar|honey|caramel|chocolate|cocoa|vanilla|syrup|frosting|icing|glaze|whipped cream|meringue|marzipan|jam|compote|praline|ganache|shortbread)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["warming_comfort"]: (
        re.compile(
            r"\b(winter|warming|cozy|comfort|steaming|piping hot|hearty|rich stew|slow braised|slow simmered|slow cooked|cold weather|rainy day|chilly|fireside|french onion soup|pot au feu|cassoulet|bourguignon|coq au vin|tartiflette|raclette|fondue|borscht|solyanka|bigos|zurek|goulash|paprikash|cholent|matzo ball|chowder|gumbo|chili con carne|pot pie|shepherd s pie|cottage pie|irish stew|cawl|cullen skink|cock a leekie|colcannon|stamppot|erwtensoep|sauerbraten|kasespatzle|tafelspitz|ribollita|minestrone|osso buco|polenta|bollito misto|pasta e fagioli|ragu|lasagna|fabada|cocido|caldo verde|feijoada|pozole|menudo|birria|mole|ramen|udon|sukiyaki|shabu shabu|oden|nikujaga|tonjiru|samgyetang|kimchi jjigae|doenjang jjigae|sundubu|galbitang|seolleongtang|gamjatang|budae jjigae|pho|bun bo hue|bo kho|laksa|bak kut teh|soto|rawon|sinigang|bulalo|kare kare|congee|hot pot|mapo tofu|hong shao|dongpo|beef noodle soup|nihari|haleem|rogan josh|dal makhani|sarson da saag|undhiyu|harira|tagine|fesenjan|ash reshteh|abgoosht|mercimek|doro wat|egusi|mafe|pepper soup|sticky toffee|bread pudding|apple pie|apfelstrudel|tarte tatin|kheer|payasam|rice pudding|mulled|spiced cider|hot chocolate)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(soup|stew|braise|braised|simmer|simmered|curry|broth|roast|roasted|baked|gratin|casserole|pie|cobbler|crumble|porridge|risotto|gravy|creamy|velvety|spiced|cinnamon|nutmeg|clove|ginger|garlic|wine|stock|bone broth|noodle soup)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["cooling_refreshing"]: (
        re.compile(
            r"\b(summer|cooling|refreshing|chilled|cold|iced|ice cold|frozen|tropical|hot weather|hot day|heat|shaved ice|gelato|sorbet|granita|semifreddo|ice cream|kulfi|falooda|halo halo|cendol|ais kacang|bingsu|patbingsu|kakigori|baobing|che ba mau|es campur|es teler|tub tim krob|mango sticky rice|mango sago|buko pandan|paleta|raspado|affogato|tiramisu|panna cotta|pavlova|key lime|lemon tart|eton mess|posset|gazpacho|salmorejo|ajoblanco|tarator|okroshka|saltibarsciai|cold borscht|vichyssoise|vitello tonnato|carpaccio|tartare|ceviche|tiradito|aguachile|kinilaw|poke|sashimi|crudo|gravlax|escabeche|zaru soba|hiyashi chuka|somen|naengmyeon|kongguksu|bibim guksu|liangpi|smashed cucumber|bang bang chicken|koushui ji|bai qie ji|zui ji|hainanese chicken rice|khao man gai|com ga|ga luoc|coronation chicken|cerkes tavugu|satsivi|goi cuon|summer roll|som tum|papaya salad|larb|yum woon sen|kachumber|raita|tzatziki|tabbouleh|fattoush|caprese|panzanella|nicoise|gado gado|rojak|urap|pecel|kerabu|pakhala|causa|poisson cru|ota ika|kokoda|watermelon|cucumber|mint|lime|citrus|lassi|aamras|shrikhand)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(salad|slaw|fresh|crisp|bright|zesty|tangy|herbal|light|raw|no bake|refrigerate|chill|chill before serving|serve cold|serve chilled|over ice|lemon|yuzu|calamansi|pineapple|mango|coconut water|passion fruit|strawberry|berry|peach|melon|cilantro|basil|dill|yogurt)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["harvest_seasonal"]: (
        # NOTE: NEVER applied when climate == 'tropical'!
        re.compile(
            r"\b(autumn|fall|harvest|orchard|thanksgiving|oktoberfest|mid autumn|chuseok|apple pie|apfelstrudel|tarte tatin|apple crisp|apple crumble|apple cobbler|pumpkin|butternut squash|acorn squash|kabocha|squash|sweet potato pie|pecan pie|cranberry|chestnut|wild mushroom|porcini|chanterelle|truffle|cider|apple cider|pear tart|plum cake|zwetschgendatschi|quince|pomegranate|persimmon|fig tart|fesenjan|mooncake|songpyeon|raclette|fondue|cassoulet|venison|wild boar|pheasant|duck confit|roast goose|borscht|root vegetable|parsnip|turnip|rutabaga|beetroot|spiced apple|maple|sage|rosemary|mulled|gingerbread|mince pie|stollen)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(apple|pear|plum|fig|walnut|hazelnut|pecan|cinnamon|nutmeg|allspice|clove|cloves|brown sugar|molasses|squash|beet|carrot|leek|cabbage|kale|brussels|mushroom|pork roast|lamb stew|game|hearty|seasonal)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["served_chilled"]: (
        re.compile(
            r"\b(served chilled|serve chilled|served cold|serve cold|ice cold|chilled|refrigerate|refrigerated|freeze|frozen|ice cream|gelato|sorbet|granita|semifreddo|kulfi|halo halo|cendol|ais kacang|bingsu|kakigori|baobing|shaved ice|paleta|raspado|affogato|panna cotta|tiramisu|cheesecake|mousse|parfait|trifle|flan|creme caramel|tres leches|pavlova|posset|gazpacho|salmorejo|ajoblanco|tarator|okroshka|saltibarsciai|cold borscht|vichyssoise|vitello tonnato|carpaccio|tartare|ceviche|tiradito|aguachile|kinilaw|poke|sashimi|crudo|gravlax|escabeche|zaru soba|hiyashi chuka|somen|naengmyeon|kongguksu|liangpi|smashed cucumber|koushui ji|bai qie ji|zui ji|hainanese chicken|khao man gai|coronation chicken|cerkes tavugu|satsivi|goi cuon|summer roll|som tum|raita|tzatziki|tabbouleh|caprese|panzanella|nicoise|causa|olivier|ensalada rusa|herring under|poisson cru|ota ika|kokoda|no bake|set in the fridge|chill for at least|chill until firm|overnight in the refrigerator)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(cold|cool|chilling|fridge|cooler|salad|slaw|dip|hummus|baba ganoush|guacamole|salsa|chutney|pickle|pickled|cured|raw|custard|jelly|agar|pudding|key lime|lemon bar)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["communal_feast"]: (
        re.compile(
            r"\b(communal|shared|sharing|centerpiece|feast|banquet|platter|family style|potluck|crowd|gathering|party|paella|hot pot|shabu shabu|sukiyaki|fondue|raclette|korean bbq|samgyeopsal|asado|churrasco|braai|mansaf|kabsa|mandi|maqluba|plov|biryani|hyderabadi biryani|feijoada|cassoulet|bouillabaisse|cioppino|lowcountry boil|crawfish boil|crab boil|clam bake|pachamanca|curanto|hangi|lovo|umu|lechon|cochinillo|suckling pig|peking duck|roast turkey|roast goose|prime rib|bollito misto|rijsttafel|nasi tumpeng|sadya|thali|wazwan|injera|beyeaynetu|doro wat|jollof|thieboudienne|couscous|tagine|mechoui|mezze|meze|tapas|dim sum|banchan|pavlova|trifle|panettone|rosca de reyes|king cake|lasagna|moussaka|pastitsio|bigos|pozole|tamales|mole poblano|inkoko n umuceri|beshbarmak|pilaf|gumbo|jambalaya)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(serves 6|serves 8|serves 10|serves 12|large pot|whole chicken|whole fish|whole roast|pot|platter|casserole|tray|baking dish|table|guests|celebration|sunday|holiday|family)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["heritage_classic"]: (
        re.compile(
            r"\b(traditional|authentic|heritage|classic|ancient|centuries|century|historic|historical|heirloom|ancestral|iconic|famous|renowned|national|regional|originated|dating back|dynasty|ottoman|mughal|imperial|royal|folk|old world|time honored|signature|beloved|quintessential)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(original|classic|old fashioned|vintage|grandmother|nonna|abuela|regional|local|artisan|handcrafted|slow|fermented|cured|braised)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["restorative_stamina"]: (
        re.compile(
            r"\b(hangover|restorative|healing|sick day|remedy|tonic|medicinal|stamina|nourishing|rejuvenating|invigorating|cure|samgyetang|ginseng|pho|ramen|tonkotsu|congee|jook|bubur|lugaw|arroz caldo|bak kut teh|chicken soup|chicken noodle soup|matzo ball|avgolemono|canja|cock a leekie|solyanka|khash|kharcho|menudo|pozole|chilaquiles|birria|haejangguk|seolleongtang|galbitang|gamjatang|sundubu|nihari|haleem|rasam|khichdi|pepper soup|sancocho|caldo de pollo|caldo de res|aguadito|leche de tigre|poutine|miso soup|ochazuke|zosui|sinigang|tinola|bulalo|soto|tom yum|sup kambing|bone broth|herbal soup|herbal broth)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(broth|clear soup|noodle soup|ginger|garlic|turmeric|lemongrass|peppery|warm broth|porridge|steaming|comforting|hearty|protein rich|late night|midnight)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["handheld_portable"]: (
        re.compile(
            r"\b(handheld|portable|pocket|finger food|eat with hands|taco|tacos|burrito|quesadilla|torta|gordita|sope|tlacoyo|tamale|empanada|arepa|pupusa|cachapa|tequeno|coxinha|pastel|pao de queijo|banh mi|goi cuon|cha gio|spring roll|egg roll|lumpia|samosa|kachori|vada pav|kathi roll|dabeli|pani puri|paratha roll|onigiri|musubi|temaki|taiyaki|takoyaki|baozi|gua bao|roujiamo|jianbing|gyoza|momo|pirozhki|chebureki|samsa|khachapuri|borek|pasty|cornish pasty|sausage roll|scotch egg|pork pie|sandwich|burger|cheesesteak|po boy|hot dog|lobster roll|cubano|panini|piadina|arancini|suppli|calzone|panzerotto|croquette|shawarma|doner|falafel|gyro|souvlaki|lahmacun|pide|manakish|fatayer|kibbeh|satay|brochette|suya|kebab|yakitori|anticucho|doubles|jamaican patty|brik|sambusa|bunny chow|churro|pretzel|bagel|croissant|donut|doughnut|beignet|kimbap|hotteok|bungeoppang|currywurst|bratwurst|smorrebrod|murtabak|curry puff|karipap|siopao|turon)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(wrap|wrapped|rolled|folded|stuffed|skewer|skewered|bun|roll|bread|flatbread|tortilla|pita|cone|bite|bites|fritter|patty|stick|cookie|bar|biscuit|muffin|scone|pastry|tartlet)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["royal_court_banquet"]: (
        re.compile(
            r"\b(royal|imperial|palace|court|mughal|ottoman|emperor|king|queen|sultan|shahi|nawabi|banquet|ceremonial|wedding|coronation|hyderabadi biryani|awadhi|lucknowi|dum pukht|galouti|kakori|mughlai|nihari|korma|wazwan|rogan josh|gushtaba|peking duck|buddha jumps|dongpo|beggar s chicken|eight treasure|kaiseki|osechi|gujeolpan|sinseollo|galbijjim|mole poblano|chiles en nogada|poule au pot|boeuf bourguignon|duck a l orange|coq au vin|beef wellington|tournedos|lobster thermidor|bouillabaisse|osso buco|bollito misto|risotto alla milanese|timballo|mansaf|kabsa|mandi|quzi|ouzi|maqluba|fesenjan|tahchin|baghali polo|zereshk polo|hunkar begendi|iskender|kuzu tandir|begova corba|rendang|nasi tumpeng|rijsttafel|massaman|lechon|kare kare|doro wat|pastilla|bastilla|mechoui|couscous royal|plov|coulibiac|beshbarmak|kleftiko|cochinillo|suckling pig|paella|inkoko n umuceri|tafelspitz|sachertorte|baklava|kunafa|bebinca|ghevar)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(saffron|pistachio|rose water|orange blossom|cardamom|truffle|foie gras|lobster|duck|venison|lamb shank|prime rib|rack of lamb|gold|silver|layered|elaborate|slow roasted|stuffed whole|feast|festive)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["humble_peasant_soul"]: (
        re.compile(
            r"\b(peasant|working class|frugal|humble|rustic|nose to tail|offal|leftover|day old|stale bread|farmers|fishermen|shepherd|poor|soul food|feijoada|cassoulet|ratatouille|pot au feu|bouillabaisse|garbure|cacio e pepe|carbonara|amatriciana|panzanella|ribollita|pappa al pomodoro|pasta e fagioli|polenta|minestrone|caponata|trippa|lampredotto|coda alla vaccinara|gazpacho|salmorejo|migas|fabada|caldo verde|acorda|shepherd s pie|cottage pie|bubble and squeak|toad in the hole|cornish pasty|ploughman|irish stew|colcannon|boxty|cawl|haggis|cullen skink|stamppot|hutspot|erwtensoep|kasespatzle|kartoffelsalat|sauerkraut|bigos|zurek|pierogi|borscht|schi|kasha|okroshka|solyanka|goulash|paprikash|mamaliga|sarma|moussaka|fasolada|briami|koshari|ful medames|mujadara|fattoush|shakshuka|bibimbap|kimchi jjigae|doenjang jjigae|budae jjigae|gukbap|ramen|okonomiyaki|nikujaga|miso soup|congee|mapo tofu|dan dan|fried rice|pho|banh mi|gumbo|jambalaya|red beans and rice|grits|collard greens|hoppin john|chili|biscuits and gravy|chilaquiles|enfrijoladas|pozole|menudo|gallo pinto|pupusa|baleada|pabellon|locro|ajiaco|sancocho|isombe|ugali|nshima|sadza|fufu|sukuma wiki|githeri|matoke|chakalaka|bunny chow|injera|shiro|misir wat|dal|khichdi|pakhala|litti chokha|vada pav|poha|nasi lemak|nasi goreng|gado gado|tempeh|adobo|sisig|sinigang|lugaw|poutine|tourtiere)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(beans|lentil|chickpea|cabbage|potato|root|cornmeal|oats|barley|tripe|oxtail|shank|neck|trotter|belly|hock|ham hock|salt pork|breadcrumbs|pantry|scrap|simple|hearty|country|farmhouse|village)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["diaspora_trade_lineage"]: (
        re.compile(
            r"\b(silk road|spice route|maritime|peranakan|nyonya|creole|cajun|nikkei|chifa|goan|cape malay|indo|diaspora|immigrant|colonial|portuguese|spanish|moorish|persian|chinese|indian|arab|hainanese chicken|khao man gai|com ga|bai qie ji|manti|khinkali|momo|jiaozi|gyoza|mandu|buuz|pierogi|pelmeni|vareniki|ravioli|samosa|samsa|empanada|pastel|brik|borek|curry puff|biryani|pilaf|plov|pulao|paella|jollof|thieboudienne|arroz con pollo|jambalaya|escabeche|ceviche|kinilaw|tiradito|aguachile|tempura|peixinhos|castella|pastel de nata|egg tart|banh mi|pho|ramen|katsu|tonkatsu|schnitzel|milanesa|chicken parmigiana|vindaloo|xacuti|sorpotel|bebinca|laksa|nasi lemak|rendang|satay|nasi goreng|bami goreng|char kway teow|hokkien mee|bak kut teh|cendol|halo halo|pancit|lumpia|adobo|siopao|arroz caldo|tacos al pastor|shawarma|doner|gyro|lomo saltado|feijoada|moqueca|acaraje|gumbo|cioppino|bunny chow|bobotie|doubles|jerk|ackee|piri piri|peri peri|baklava|knafeh|falafel|hummus|dolma|sarma|kofta|kebab|shakshuka|couscous|coronation chicken|tikka masala|balti|kedgeree|mulligatawny|katsu curry|japanese curry|omurice|pastrami|bagel|chop suey|general tso|saimin|loco moco|cerkes tavugu)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(curry|dumpling|pilaf|noodle|fritter|cutlet|flatbread|roti|tamarind|coconut|saffron|star anise|cardamom|cinnamon|clove|chili|tomato|potato|corn|peanut|cashew|fusion|trade|coastal|port)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["condiment_dip_ritual"]: (
        re.compile(
            r"\b(dipping sauce|dipping|dipped|tableside|condiment|accompaniment|served with|chutney|sambal|salsa|nuoc cham|nam jim|chimichurri|salsa verde|raita|tzatziki|hainanese chicken|khao man gai|com ga|bai qie ji|ga luoc|koushui ji|zui ji|bollito misto|satay|goi cuon|spring roll|lumpia|peking duck|hot pot|shabu shabu|sukiyaki|fondue|bagna cauda|korean bbq|samgyeopsal|bulgogi|bossam|ssam|fajitas|banh xeo|bun cha|nem nuong|zaru soba|tsukemen|tempura|gyoza|jiaozi|xiao long bao|dim sum|momo|tostones|yuca frita|churros|masala dosa|idli|medu vada|samosa|pakora|papadum|chaat|pani puri|vada pav|injera|hummus|baba ganoush|muhammara|guacamole|queso|mezze|romesco|asado|picanha|churrasco|fish and chips|buffalo wings|french dip|birria|rojak|gado gado|pecel|nasi lemak|nasi padang|ayam penyet|lechon|crispy pata|inihaw|kinilaw|kare kare|bagoong|ceviche|anticucho|piri piri|suya|yaji|brochette|akabenzi|kachumbari|chakalaka|ambuyat)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(sauce|dip|relish|pickle|pickled|chili oil|ginger scallion|soy vinegar|peanut sauce|garlic sauce|tartar|aioli|mustard|horseradish|gravy|consomme|dressing|drizzle|garnish)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["fermented_umami_aged"]: (
        re.compile(
            r"\b(fermented|fermentation|pickled|pickle|cured|aged|brined|cultured|sourdough|umami|kimchi|doenjang|gochujang|cheonggukjang|saeujeot|miso|natto|shoyu|tamari|katsuobushi|dashi|tsukemono|umeboshi|sake|mirin|koji|doubanjiang|douchi|fermented black bean|shaoxing|chinkiang|stinky tofu|fermented tofu|suan cai|pao cai|zha cai|fish sauce|nuoc mam|nam pla|pla ra|padaek|prahok|belacan|terasi|bagoong|patis|cincalok|budu|tempoyak|tapai|tempeh|kecap manis|taucu|tao jiao|buah keluak|asam|sinigang|adobo|atchara|dosa|idli|appam|dhokla|pakhala|axone|bamboo shoot|gundruk|injera|teff|dawadawa|iru|garri|fufu|kenkey|sauerkraut|choucroute|bigos|zurek|borscht|kvass|rassolnik|solyanka|kefir|smetana|escabeche|gravlax|surstromming|lutefisk|bacalao|anchovy|colatura|bottarga|parmigiano|pecorino|gorgonzola|roquefort|gruyere|raclette|prosciutto|jamon|nduja|preserved lemon|torshi|kashk|labneh|worcestershire|huitlacoche|mole)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(soy sauce|oyster sauce|vinegar|balsamic|sherry|wine|beer|yogurt|buttermilk|sour cream|cheese|parmesan|cheddar|feta|blue cheese|shiitake|mushroom|dried shrimp|dried fish|shrimp paste|tamarind|olive|caper)\b",
            re.IGNORECASE,
        ),
    ),
    CTX_IDX["textural_contrast"]: (
        re.compile(
            r"\b(crispy|crunchy|crackling|crisp|flaky|shattering|caramelized crust|socarrat|tahdig|nurungji|tonkatsu|katsu|tempura|karaage|korokke|takoyaki|okonomiyaki|gyoza|peking duck|siu yuk|roast pork|claypot rice|dolsot bibimbap|korean fried|yangnyeom|hotteok|banh mi|banh xeo|cha gio|samosa|pakora|dosa|pani puri|chaat|papdi|jalebi|ghevar|murtabak|roti canai|pisang goreng|ayam penyet|lechon|crispy pata|sisig|lumpia|turon|halo halo|cendol|chicken parmigiana|schnitzel|milanesa|cotoletta|arancini|suppli|cannoli|sfogliatella|fritto misto|bruschetta|crostini|panzanella|creme brulee|mille feuille|croissant|profiterole|eclair|tarte tatin|duck confit|gratin|french onion soup|croque monsieur|fish and chips|scotch egg|sausage roll|beef wellington|pavlova|eton mess|crumble|crisp|cobbler|apple pie|apfelstrudel|baklava|kunafa|knafeh|kataifi|borek|spanakopita|falafel|kibbeh|churros|croquetas|patatas bravas|paella|pastel de nata|tostada|flauta|taquito|chimichanga|chicharron|tostones|acaraje|coxinha|empanada|akabenzi|akabenz|mandazi|brik|fried chicken|chicken and waffles|buffalo wings|onion rings|hushpuppies|beignet|funnel cake|affogato|baked alaska|s mores)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(crust|crusted|breaded|battered|panko|breadcrumbs|phyllo|puff pastry|shortcrust|pie crust|fried|deep fried|pan fried|seared|charred|toasted|roasted|crunch|nut|nuts|peanut|pistachio|almond|walnut|sesame|crouton|fried shallot|fried onion|meringue|brittle|caramelized|streusel|topping)\b",
            re.IGNORECASE,
        ),
    ),
}

# ---------------------------------------------------------------------------
# 4. Normalization & Raw Recipe-Book Indexers
# ---------------------------------------------------------------------------

_QUALIFIER_RE = re.compile(
    r"\b(authentic|traditional|classic|original|best|ultimate|easy|quick|simple|homemade|"
    r"grandma s|grandmother s|mom s|mama s|nonna s|abuela s|my|our|the|real|true|super|"
    r"delicious|amazing|perfect|famous|favorite|favourite|old fashioned|restaurant style|"
    r"style|recipe|dish)\b",
    re.IGNORECASE,
)

# Generic single-word dish names to exclude from worldcuisines substring matching
_WC_GENERIC_SKIP: Set[str] = {
    "soup", "cake", "bread", "salad", "curry", "stew", "rice", "pasta", "pizza", "noodle",
    "noodles", "chicken", "beef", "pork", "fish", "lamb", "pie", "tart", "cookie", "cookies",
    "pudding", "custard", "roast", "grill", "fried", "baked", "sauce", "dip", "salsa",
    "dumpling", "dumplings", "pancake", "pancakes", "crepe", "crepes", "waffle", "waffles",
    "sandwich", "burger", "taco", "tacos", "wrap", "roll", "rolls", "bun", "buns", "tea",
    "coffee", "juice", "wine", "beer", "cheese", "butter", "cream", "milk", "yogurt",
    "egg", "eggs", "omelette", "omelet", "porridge", "gravy", "broth", "stock", "sausage",
    "ham", "bacon", "steak", "chops", "ribs", "wings", "shrimp", "prawn", "crab", "lobster",
    "chili", "chilli", "pepper", "bean", "beans", "lentil", "lentils", "potato", "potatoes",
    "tomato", "onion", "garlic", "ginger", "apple", "banana", "mango", "coconut", "chocolate",
    "vanilla", "caramel", "honey", "sugar", "pastry", "biscuit", "muffin", "scone", "donut",
    "doughnut", "fritter", "kebab", "skewers", "meatballs", "cutlet", "cutlets", "hash",
    "toast", "jam", "jelly", "pickle", "pickles", "chutney", "relish", "pate", "terrine",
    "mousse", "sorbet", "gelato", "parfait", "trifle", "flan", "fudge", "toffee", "candy",
    "sweet", "sweets", "snack", "snacks", "appetizer", "starter", "entree", "main", "side",
    "dish", "food", "meal", "feast", "plate", "bowl", "pot", "pan", "skillet", "casserole",
    "gratin", "quiche", "risotto", "paella", "biryani", "pilaf", "pulao", "ramen", "udon",
    "soba", "pho", "laksa", "soto", "congee", "dal", "dhal", "naan", "roti", "pita",
    "tortilla", "flatbread", "focaccia", "brioche", "baguette", "sourdough", "bagel", "pretzel",
}


def norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def norm_search_text(s: str) -> str:
    """ASCII-fold accents and convert hyphens/apostrophes to spaces for reliable regex matching."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[-'’`/]+", " ", s)
    return s


def core_key(s: str) -> str:
    k = norm_key(s)
    k = _QUALIFIER_RE.sub(" ", k)
    k = re.sub(r"\s+", " ", k).strip()
    return k


def parse_r_vector(s: str) -> str:
    """Clean Food.com R-style c("Tag1", "Tag2") strings."""
    if not s:
        return ""
    s = str(s)
    if s.startswith("c(") and s.endswith(")"):
        s = s[2:-1]
    return re.sub(r'["\']', "", s)


def parse_json_list_str(s: str) -> str:
    if not s:
        return ""
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            return " ".join(str(x) for x in obj)
        if isinstance(obj, dict):
            return " ".join(str(v) for v in obj.values())
    except Exception:
        pass
    return str(s)


def build_raw_recipe_index(
    cat_keys: Set[str],
    cat_core_keys: Set[str],
) -> Tuple[
    Dict[str, Dict],
    Dict[str, Dict],
    Dict[str, Dict],
    List[str],
    Dict[str, int],
]:
    """
    Mine all raw recipe-book & encyclopedia files in `ml/raw/`.

    Returns:
      exact_idx : norm_key -> aggregated record {texts, tags, ratings, reviews, sources, wc_desc}
      core_idx  : core_key -> aggregated record
      wc_phrase : canonical worldcuisines phrase (len>=5, non-generic) -> {desc, cats, name}
      extra_corpus_docs : list of rich cookbook docs from raw files for TF-IDF/SVD vocabulary
      source_hit_stats  : counts of records indexed per raw source
    """
    def _empty_rec() -> Dict:
        return {
            "texts": [],
            "tags": [],
            "instr": [],
            "ratings": [],
            "reviews": [],
            "sources": set(),
            "wc_desc": "",
        }

    exact_idx: Dict[str, Dict] = {}
    core_idx: Dict[str, Dict] = {}
    wc_phrase: Dict[str, Dict] = {}
    extra_corpus_docs: List[str] = []
    source_stats: Dict[str, int] = Counter()

    def _add(
        title: str,
        source: str,
        text: str = "",
        tags: str = "",
        instr: str = "",
        rating: Optional[float] = None,
        reviews: Optional[float] = None,
        wc_desc: str = "",
        always_store: bool = False,
    ) -> bool:
        nk = norm_key(title)
        ck = core_key(title)
        hit = (nk in cat_keys) or (ck in cat_core_keys) or always_store
        if not hit:
            return False
        for target_dict, k in ((exact_idx, nk), (core_idx, ck)):
            if not k:
                continue
            if not always_store and target_dict is exact_idx and k not in cat_keys:
                continue
            if not always_store and target_dict is core_idx and k not in cat_core_keys:
                continue
            rec = target_dict.get(k)
            if rec is None:
                rec = _empty_rec()
                target_dict[k] = rec
            rec["sources"].add(source)
            if text and len(rec["texts"]) < 4:
                rec["texts"].append(text[:600])
            if tags and len(rec["tags"]) < 4:
                rec["tags"].append(tags[:300])
            if instr and len(rec["instr"]) < 2:
                rec["instr"].append(instr[:450])
            if rating is not None and rating > 0:
                rec["ratings"].append(float(rating))
            if reviews is not None and reviews > 0:
                rec["reviews"].append(float(reviews))
            if wc_desc and not rec["wc_desc"]:
                rec["wc_desc"] = wc_desc[:800]
        return True

    # 1. worldcuisines.csv (all 2,414 canonical world dishes + aliases + Wikipedia descriptions!)
    wc_path = RAW_DIR / "worldcuisines.csv"
    if wc_path.exists():
        with wc_path.open(encoding="utf-8", errors="replace", newline="") as f:
            for r in csv.DictReader(f):
                name = r.get("Name") or ""
                desc = (r.get("Text Description") or "").strip()
                coarse = parse_json_list_str(r.get("Coarse-grained categories") or "")
                fine = parse_json_list_str(r.get("Fine-grained categories") or "")
                tags = f"{coarse} {fine}".strip()
                if desc:
                    extra_corpus_docs.append(f"{name} {tags} {desc}")

                names = [name]
                alias_raw = r.get("Alias") or ""
                if alias_raw:
                    try:
                        al = json.loads(alias_raw)
                        if isinstance(al, dict):
                            names.extend(str(v) for v in al.values())
                        elif isinstance(al, list):
                            names.extend(str(v) for v in al)
                    except Exception:
                        names.extend(alias_raw.split(","))

                for nm in names:
                    nk = norm_key(nm)
                    if not nk:
                        continue
                    _add(nm, "worldcuisines", text=desc, tags=tags, wc_desc=desc, always_store=True)
                    if len(nk) >= 5 and nk not in _WC_GENERIC_SKIP:
                        # Keep longest/richest description per canonical phrase
                        if nk not in wc_phrase or len(desc) > len(wc_phrase[nk]["desc"]):
                            wc_phrase[nk] = {"name": name, "desc": desc[:700], "cats": tags[:200]}
                source_stats["worldcuisines"] += 1

    # 2. scraped_v4 .. scraped_v10_local_en.jsonl
    scraped_files = [
        "scraped_v4.jsonl",
        "scraped_v5.jsonl",
        "scraped_v6.jsonl",
        "scraped_v7.jsonl",
        "scraped_v8_us_ru.jsonl",
        "scraped_v9_east.jsonl",
        "scraped_v9_west.jsonl",
        "scraped_v10_local_en.jsonl",
    ]
    for fname in scraped_files:
        p = RAW_DIR / fname
        if not p.exists():
            continue
        with p.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                title = r.get("title") or ""
                if not title:
                    continue
                desc = " ".join(
                    str(x)
                    for x in (r.get("description") or "", r.get("blurb") or "")
                    if x
                ).strip()
                tags = " ".join(
                    str(x)
                    for x in (
                        r.get("categoryHint") or "",
                        r.get("keywordsHint") or "",
                        r.get("metaTags") or "",
                        r.get("cuisineHint") or "",
                    )
                    if x
                ).strip()
                instr_raw = r.get("instructions") or ""
                if isinstance(instr_raw, list):
                    instr = " ".join(str(x) for x in instr_raw[:6])
                else:
                    instr = str(instr_raw)
                instr = instr[:450]

                if desc or tags:
                    extra_corpus_docs.append(f"{title} {tags} {desc[:300]}")
                if _add(title, fname.replace(".jsonl", ""), text=desc, tags=tags, instr=instr):
                    source_stats[fname] += 1

    # 3. foodcom_recipes.csv
    fc_path = RAW_DIR / "foodcom_recipes.csv"
    if fc_path.exists():
        with fc_path.open(encoding="utf-8", errors="replace", newline="") as f:
            for r in csv.DictReader(f):
                title = (r.get("Name") or "").strip()
                if not title:
                    continue
                desc = (r.get("Description") or "").strip()
                cat_tag = (r.get("RecipeCategory") or "").strip()
                kw_tag = parse_r_vector(r.get("Keywords") or "")
                tags = f"{cat_tag} {kw_tag}".strip()
                instr = parse_r_vector(r.get("RecipeInstructions") or "")[:450]
                try:
                    rating = float(r.get("AggregatedRating") or 0)
                except Exception:
                    rating = 0.0
                try:
                    reviews = float(r.get("ReviewCount") or 0)
                except Exception:
                    reviews = 0.0
                if desc or tags:
                    extra_corpus_docs.append(f"{title} {tags} {desc[:250]}")
                if _add(title, "foodcom", text=desc, tags=tags, instr=instr, rating=rating, reviews=reviews):
                    source_stats["foodcom_recipes.csv"] += 1

    # 4. shengtao_allrecipes.csv
    ar_path = RAW_DIR / "shengtao_allrecipes.csv"
    if ar_path.exists():
        with ar_path.open(encoding="utf-8", errors="replace", newline="") as f:
            for r in csv.DictReader(f):
                title = (r.get("title") or "").strip()
                if not title:
                    continue
                desc = (r.get("description") or "").strip()
                cat_tag = (r.get("category") or "").strip()
                instr = (r.get("directions") or "")[:450]
                try:
                    rating = float(r.get("rating") or 0)
                except Exception:
                    rating = 0.0
                try:
                    reviews = float(r.get("rating_count") or r.get("review_count") or 0)
                except Exception:
                    reviews = 0.0
                if desc and len(extra_corpus_docs) < 55000:
                    extra_corpus_docs.append(f"{title} {cat_tag} {desc[:220]}")
                if _add(title, "allrecipes", text=desc, tags=cat_tag, instr=instr, rating=rating, reviews=reviews):
                    source_stats["shengtao_allrecipes.csv"] += 1

    # 5. epicurious_13k.csv
    ep_path = RAW_DIR / "epicurious_13k.csv"
    if ep_path.exists():
        with ep_path.open(encoding="utf-8", errors="replace", newline="") as f:
            for r in csv.DictReader(f):
                title = (r.get("Title") or "").strip()
                if not title:
                    continue
                instr = (r.get("Instructions") or "")[:450]
                if _add(title, "epicurious", instr=instr):
                    source_stats["epicurious_13k.csv"] += 1

    # 6. eitanli_cuisine.parquet (fast title + instruction match)
    eit_path = RAW_DIR / "eitanli_cuisine.parquet"
    if eit_path.exists():
        try:
            import pyarrow.parquet as pq

            tbl = pq.read_table(eit_path, columns=["recipe", "cuisine_type"])
            recipes = tbl["recipe"].to_pylist()
            cuisines = tbl["cuisine_type"].to_pylist()
            for rec_txt, cui in zip(recipes, cuisines):
                if not rec_txt:
                    continue
                nl = rec_txt.find("\n")
                title = rec_txt[:nl].strip() if nl > 0 else rec_txt[:80].strip()
                nk = norm_key(title)
                ck = core_key(title)
                if nk in cat_keys or ck in cat_core_keys:
                    # Extract the method/instructions tail (last 450 chars often contain "serve chilled"/"simmer"/"bake")
                    tail = rec_txt[-450:] if len(rec_txt) > 450 else rec_txt
                    if _add(title, "eitanli", tags=str(cui or ""), instr=tail):
                        source_stats["eitanli_cuisine.parquet"] += 1
        except Exception as exc:
            print(f"  [warn] skipped eitanli_cuisine.parquet: {exc}", flush=True)

    # 7. curated_anchors.json
    anc_path = BASE_DIR / "curated_anchors.json"
    if anc_path.exists():
        anchors = json.loads(anc_path.read_text(encoding="utf-8"))
        for a in anchors:
            title = a.get("name") or ""
            blurb = a.get("blurb") or ""
            if title and blurb:
                if _add(title, "curated_anchors", text=blurb, always_store=True):
                    source_stats["curated_anchors.json"] += 1

    return exact_idx, core_idx, wc_phrase, extra_corpus_docs, dict(source_stats)


def build_wc_token_matcher(wc_phrase: Dict[str, Dict]) -> Dict[str, List[Tuple[str, Dict]]]:
    """
    Fast inverted index on the first word of every worldcuisines canonical phrase
    so matching any catalog title against 2,400+ canonical world dishes takes <0.2s total!
    """
    by_first: Dict[str, List[Tuple[str, Dict]]] = defaultdict(list)
    for phrase, info in wc_phrase.items():
        toks = phrase.split()
        if not toks:
            continue
        by_first[toks[0]].append((phrase, info))
    # Sort longest phrases first so specific matches win (e.g. "hainanese chicken rice" over "chicken rice")
    for k in by_first:
        by_first[k].sort(key=lambda x: -len(x[0]))
    return by_first


def match_wc_phrase(norm_title: str, by_first: Dict[str, List[Tuple[str, Dict]]]) -> Optional[Dict]:
    toks = norm_title.split()
    padded = f" {norm_title} "
    best: Optional[Tuple[int, Dict]] = None
    seen_first: Set[str] = set()
    for t in toks:
        if t in seen_first:
            continue
        seen_first.add(t)
        cands = by_first.get(t)
        if not cands:
            continue
        for phrase, info in cands:
            if f" {phrase} " in padded:
                if best is None or len(phrase) > best[0]:
                    best = (len(phrase), info)
                break
    return best[1] if best is not None else None


# ---------------------------------------------------------------------------
# 5. Country-Name Stripper for Pure Culinary TF-IDF/SVD Semantics
# ---------------------------------------------------------------------------

def build_country_strip_regex(leaves: List[Dict]) -> re.Pattern:
    """Strip country names & demonyms before TF-IDF/SVD so SVD encodes pure culinary context, not geography."""
    words: Set[str] = set()
    for lf in leaves:
        nm = norm_key(lf["name"])
        if len(nm) >= 4:
            words.add(nm)
        for part in nm.split():
            if len(part) >= 4 and part not in {"east", "west", "north", "south", "central", "island", "islands", "republic", "saint", "united", "states", "kingdom", "new"}:
                words.add(part)
    # Add common demonyms
    demonyms = [
        "indian", "pakistani", "bangladeshi", "sri lankan", "nepali", "nepalese", "bhutanese",
        "afghan", "chinese", "cantonese", "sichuan", "szechuan", "hunan", "taiwanese", "japanese",
        "korean", "mongolian", "malaysian", "malay", "singaporean", "bruneian", "indonesian",
        "javanese", "balinese", "thai", "vietnamese", "filipino", "cambodian", "khmer", "laotian",
        "burmese", "kazakh", "uzbek", "kyrgyz", "turkish", "iranian", "persian", "iraqi", "lebanese",
        "syrian", "jordanian", "palestinian", "israeli", "saudi", "emirati", "yemeni", "omani",
        "italian", "sicilian", "tuscan", "neapolitan", "french", "provencal", "spanish", "catalan",
        "andalusian", "basque", "portuguese", "british", "english", "scottish", "welsh", "irish",
        "german", "bavarian", "austrian", "swiss", "dutch", "belgian", "swedish", "danish",
        "norwegian", "finnish", "icelandic", "greek", "cypriot", "maltese", "russian", "ukrainian",
        "belarusian", "polish", "lithuanian", "latvian", "estonian", "czech", "slovak", "hungarian",
        "romanian", "bulgarian", "serbian", "croatian", "bosnian", "albanian", "georgian", "armenian",
        "azerbaijani", "nigerian", "ghanaian", "senegalese", "ivorian", "malian", "cameroonian",
        "congolese", "ethiopian", "eritrean", "kenyan", "tanzanian", "ugandan", "somali", "sudanese",
        "south african", "zimbabwean", "mozambican", "angolan", "malagasy", "mauritian", "moroccan",
        "algerian", "tunisian", "libyan", "egyptian", "rwandan", "american", "canadian", "mexican",
        "oaxacan", "yucatan", "guatemalan", "salvadoran", "honduran", "costa rican", "panamanian",
        "cuban", "jamaican", "puerto rican", "dominican", "trinidadian", "haitian", "brazilian",
        "argentine", "argentinian", "uruguayan", "chilean", "peruvian", "bolivian", "ecuadorian",
        "colombian", "venezuelan", "paraguayan", "guyanese", "surinamese", "australian", "kiwi",
        "new zealand", "fijian", "samoan", "polynesian", "hawaiian", "cajun", "creole",
    ]
    words.update(demonyms)
    pat = r"\b(?:" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")\b"
    return re.compile(pat, re.IGNORECASE)


# ---------------------------------------------------------------------------
# 6. Ingredient Sets for Structural Context Inference (Train & Catalog)
# ---------------------------------------------------------------------------

def build_ingredient_role_sets(ingredients: List[str]) -> Dict[str, Set[int]]:
    ing_to_idx = {name: i for i, name in enumerate(ingredients)}

    def _ids(names: Iterable[str]) -> Set[int]:
        out: Set[int] = set()
        for nm in names:
            if nm in ing_to_idx:
                out.add(ing_to_idx[nm])
        return out

    return {
        "harvest_spice": _ids([
            "cinnamon", "nutmeg", "cloves", "allspice", "gingerbread spice", "pie spice",
            "apple", "pear", "pumpkin", "butternut squash", "cranberry", "dried cranberry",
            "pecan", "chestnut", "maple syrup", "apple cider", "apple butter", "plum", "fig",
            "dried fig", "pomegranate", "porcini", "wild mushroom", "sage", "sweet potato",
        ]),
        "festive_ing": _ids([
            "saffron", "saffron strand", "cardamom", "cardamom pod", "rose water", "rose petal",
            "orange blossom", "pistachio", "marzipan", "mixed peel", "brandy", "dark rum", "rum",
            "champagne", "kirsch", "bourbon", "madeira wine", "port wine", "sherry", "truffle",
            "cranberry", "dried cranberry", "chestnut", "gingerbread", "gingerbread spice",
            "pearl sugar", "mastic", "duck", "goose", "venison", "lobster", "caviar",
        ]),
        "cooling_ing": _ids([
            "cucumber", "watermelon", "mint", "dried mint", "lime", "lemon", "yuzu", "calamansi",
            "yogurt", "yoghurt", "kefir", "skyr", "mango", "green mango", "pineapple", "papaya",
            "green papaya", "coconut water", "pandan", "tapioca pearl", "passion fruit",
            "passionfruit", "strawberry", "blueberry", "raspberry", "melon", "kiwifruit", "kiwi",
            "gelatin", "mascarpone", "ladyfinger", "avocado", "lettuce", "romaine lettuce",
            "arugula", "watercress", "radish", "jicama", "key lime", "blood orange", "cilantro",
            "thai basil", "shiso", "ricotta", "creme fraiche",
        ]),
        "warming_ing": _ids([
            "beef stock", "chicken stock", "bone broth", "red wine", "burgundy wine", "stout",
            "dark beer", "butter", "heavy cream", "ghee", "lard", "duck fat", "potato",
            "sweet potato", "parsnip", "turnip", "rutabaga", "carrot", "celery", "leek",
            "cabbage", "sauerkraut", "lentil", "red lentil", "chickpea", "black bean",
            "kidney bean", "white bean", "split peas", "barley", "pearl barley", "oxtail",
            "beef short rib", "lamb", "pork belly", "pork hock", "pork knuckle", "ham hock",
            "garam masala", "star anise", "five spice", "cumin", "turmeric", "smoked paprika",
            "ras el hanout", "berbere", "baharat", "miso", "dashi", "curry paste", "red curry paste",
            "massaman curry paste", "coconut milk", "ginger", "garlic", "onion",
        ]),
        "fermented_ing": _ids([
            "kimchi", "miso", "doenjang", "gochujang", "soy sauce", "dark soy sauce", "fish sauce",
            "oyster sauce", "shrimp paste", "belacan", "doubanjiang", "fermented black bean",
            "fermented tofu", "fermented bean paste", "shaoxing wine", "black vinegar",
            "rice vinegar", "balsamic vinegar", "wine vinegar", "apple cider vinegar", "vinegar",
            "coconut vinegar", "malt vinegar", "sauerkraut", "tempeh", "kecap manis",
            "preserved lemon", "pickled ginger", "pickled cucumber", "pickled radish",
            "pickled herring", "pickled daikon", "pickled turnip", "pickle", "anchovy",
            "anchovy sauce", "worcestershire sauce", "worcestershire", "parmesan",
            "parmigiano-reggiano cheese", "pecorino", "gruyere", "blue cheese", "feta",
            "prosciutto", "pancetta", "guanciale", "chorizo", "nduja", "salami", "yogurt",
            "buttermilk", "sour cream", "kefir", "sake", "mirin", "dashi", "katsuobushi",
            "kombu", "tamarind", "kokum", "asam gelugor", "buah keluak", "teff flour", "beer",
            "red wine", "white wine", "sherry", "harissa", "sambal oelek",
        ]),
        "breakfast_ing": _ids([
            "egg", "bacon", "maple syrup", "oats", "oat flour", "steel-cut oat", "buttermilk",
            "coffee", "strong coffee", "banana", "blueberry", "strawberry", "cinnamon", "honey",
            "milk", "yogurt", "cream cheese", "smoked salmon", "croissant", "hash brown",
            "sausage", "ham", "bread", "flour", "baking powder",
        ]),
        "dip_condiment_ing": _ids([
            "tahini", "peanut", "peanut sauce", "peanut butter", "sesame oil", "chili oil",
            "sambal oelek", "sriracha", "hot sauce", "tabasco sauce", "hoisin sauce", "plum sauce",
            "soy sauce", "fish sauce", "rice vinegar", "lime", "ginger", "scallion", "cilantro",
            "mint", "yogurt", "mayonnaise", "dijon mustard", "mustard", "horseradish", "wasabi",
            "yuzu kosho", "harissa", "guacamole", "pico", "picante sauce", "barbecue sauce",
            "bbq sauce", "tonkatsu sauce", "sweet chili", "tamarind", "chutney", "pomegranate molasses",
        ]),
        "royal_ing": _ids([
            "saffron", "saffron strand", "ghee", "cardamom", "cardamom pod", "pistachio", "almond",
            "cashew", "rose water", "orange blossom", "pomegranate", "pomegranate molasses",
            "barberry", "truffle", "duck", "lamb", "lobster", "crab", "king crab", "abalone",
            "sea urchin", "caviar", "red caviar", "venison", "veal", "white wine", "red wine",
            "burgundy wine", "champagne", "brandy", "sherry", "heavy cream", "basmati rice",
            "bomba rice", "arborio rice", "phyllo", "puff pastry",
        ]),
        "peasant_ing": _ids([
            "cabbage", "potato", "onion", "garlic", "carrot", "lentil", "red lentil", "black bean",
            "pinto bean", "kidney bean", "white bean", "chickpea", "fava bean", "broad bean",
            "split peas", "cowpea", "field peas", "cornmeal", "white cornmeal", "yellow cornmeal",
            "oats", "barley", "millet", "buckwheat", "rye flour", "cassava", "plantain", "taro",
            "turnip", "rutabaga", "beet", "kale", "collard", "mustard green", "turnip green",
            "stale bread", "breadcrumbs", "salt pork", "pork belly", "pork hock", "pork trotter",
            "oxtail", "tripe", "beef tripe", "ham hock", "lard", "sauerkraut", "rice",
        ]),
        "crisp_ing": _ids([
            "panko", "breadcrumbs", "bread crumbs", "cornstarch", "tapioca starch", "rice flour",
            "chickpea flour", "phyllo", "puff pastry", "shortcrust pastry", "pie crust", "pie shell",
            "cracker crumb", "graham cracker", "tortilla chip", "crouton", "fried shallot",
            "fried onion", "crispy onion", "meringue", "peanut", "cashew", "almond", "walnut",
            "pistachio", "sesame seed", "pecan", "hazelnut", "pine nut", "wonton", "dumpling wrapper",
        ]),
    }


# ---------------------------------------------------------------------------
# 7. Lineage Classification (Catalog & Training Rows)
# ---------------------------------------------------------------------------

def classify_catalog_lineage(
    dish: Dict,
    raw_text: str,
    climate: str,
) -> int:
    """Assign high-precision cross-cultural equivalence lineage (0..47, or -1 if none)."""
    course = int(dish["course_idx"])
    fmt = int(dish["fmt_idx"])
    craft = int(dish["craft_idx"])
    arch = int(dish["arch_idx"])
    base = int(dish["base_idx"])
    name = norm_search_text(dish["name"])
    blurb = norm_search_text(dish.get("blurb") or "")
    raw_norm = norm_search_text(raw_text[:1000])
    full_text = f"{name} {blurb} {raw_norm}"
    is_sweet = (course == 3)

    # Pass 1: Title match (highest precision — respects exact lineage order!)
    for lid, guard, tpat, _xpat in COMPILED_LINEAGES:
        if guard == "sweet" and not is_sweet:
            continue
        if guard == "savory" and is_sweet:
            continue
        if tpat.search(name):
            # Guard: don't let "Panettone Gelato" land in festive_holiday_cake_bread instead of chilled_tropical_frozen_dessert!
            if lid == LINEAGE_TO_IDX["festive_holiday_cake_bread"] and re.search(
                r"\b(gelato|ice cream|sorbet|granita|tiramisu|parfait|trifle|mousse)\b", name, re.I
            ):
                continue
            return lid

    # Pass 2: Rich cookbook / blurb text match
    for lid, guard, _tpat, xpat in COMPILED_LINEAGES:
        if guard == "sweet" and not is_sweet:
            continue
        if guard == "savory" and is_sweet:
            continue
        if xpat.search(full_text):
            return lid

    # Pass 3: Clean structural archetype + format + craft fallback for crisp canonical buckets
    if is_sweet:
        if arch == 22:  # chilled_custard_pudding
            if re.search(r"\b(ice|frozen|sorbet|sherbet|gelato|coconut|mango|pandan|sago|tapioca|tropical|shaved)\b", full_text, re.I):
                return LINEAGE_TO_IDX["chilled_tropical_frozen_dessert"]
            return LINEAGE_TO_IDX["creamy_chilled_custard"]
        if arch == 21:  # sweet_fried_pastry
            return LINEAGE_TO_IDX["fried_sweet_dough"]
        if arch == 23:  # cookie_confection
            return LINEAGE_TO_IDX["cookie_tea_biscuit"]
        if arch == 20:  # sweet_cake_tart
            if re.search(r"\b(chocolate|cocoa|fudge|brownie|mocha)\b", full_text, re.I):
                return LINEAGE_TO_IDX["chocolate_dark_cake"]
            if re.search(r"\b(lemon|lime|orange|citrus|yuzu|passion|berry|strawberry|raspberry)\b", full_text, re.I):
                return LINEAGE_TO_IDX["citrus_bright_tart"]
            if re.search(r"\b(apple|pear|peach|plum|cherry|pumpkin|pecan|apricot|rhubarb|fig|pie|strudel|cobbler|crumble|crisp|tart)\b", full_text, re.I):
                return LINEAGE_TO_IDX["warm_orchard_fruit_pastry"]
        return -1

    # Savory structural fallback (only high-confidence archetypes!)
    if arch == 0:
        return LINEAGE_TO_IDX["silk_road_dumpling"]
    if arch == 1:
        return LINEAGE_TO_IDX["warming_noodle_broth"]
    if arch == 2:
        return LINEAGE_TO_IDX["wok_street_noodle"]
    if arch == 3:
        if re.search(r"\b(tomato|marinara|ragu|bolognese|meat sauce|lasagna|baked)\b", full_text, re.I):
            return LINEAGE_TO_IDX["noodle_pasta_tomato_ragu"]
        return LINEAGE_TO_IDX["noodle_pasta_creamy_cheesy"]
    if arch == 4:
        if fmt == 0 or re.search(r"\b(curry|masala|coconut milk|turmeric|garam masala|curry paste)\b", full_text, re.I):
            return LINEAGE_TO_IDX["rich_spiced_braised_curry"]
        return LINEAGE_TO_IDX["slow_braised_red_meat"]
    if arch == 5:
        if craft == 0 or re.search(r"\b(chilled|cold soup|gazpacho)\b", full_text, re.I):
            return LINEAGE_TO_IDX["cold_summer_soup"]
        return LINEAGE_TO_IDX["warming_winter_stew_soup"]
    if arch == 6:
        if craft == 1 or re.search(r"\b(fried rice|wok|stir fry)\b", full_text, re.I):
            return LINEAGE_TO_IDX["rice_fried_wok"]
        return LINEAGE_TO_IDX["spiced_aromatic_rice_feast"]
    if arch == 7:
        return LINEAGE_TO_IDX["skewered_charcoal_bbq"]
    if arch == 8:
        if base == 0:
            return LINEAGE_TO_IDX["roasted_feast_poultry"]
        return LINEAGE_TO_IDX["slow_braised_red_meat"]
    if arch == 9:
        return LINEAGE_TO_IDX["crispy_breaded_cutlet"]
    if arch == 10:
        return LINEAGE_TO_IDX["savory_topped_flatbread"]
    if arch == 11:
        if fmt == 6 or craft == 3:
            return LINEAGE_TO_IDX["handheld_fried_pocket"]
        return LINEAGE_TO_IDX["baked_savory_pie_gratin"]
    if arch == 12:
        return LINEAGE_TO_IDX["acid_cured_cold_seafood"]
    if arch == 13:
        return LINEAGE_TO_IDX["herb_fresh_salad"]
    if arch == 14:
        return LINEAGE_TO_IDX["dip_mezze_spread"]
    if arch == 15:
        return LINEAGE_TO_IDX["porridge_congee_mash"]
    if arch == 16:
        return LINEAGE_TO_IDX["legume_comfort_stew"]
    if arch == 17:
        if craft == 0:
            return LINEAGE_TO_IDX["acid_cured_cold_seafood"]
        return LINEAGE_TO_IDX["coastal_fish_stew"]
    if arch == 18:
        return LINEAGE_TO_IDX["morning_egg_breakfast"]
    if arch == 19:
        return LINEAGE_TO_IDX["wrapped_taco_roll"]
    return -1


# ---------------------------------------------------------------------------
# 8. Catalog 20-Dim Context Vector Builder
# ---------------------------------------------------------------------------

def compute_catalog_context(
    dish: Dict,
    country_id: str,
    climate: str,
    iconic_keys: Set[str],
    raw_rec: Optional[Dict],
    wc_hit: Optional[Dict],
    role_sets: Dict[str, Set[int]],
) -> Tuple[np.ndarray, int, int, str]:
    """
    Compute:
      ctx        : float32[20] in [0, 1]
      is_national: 0 or 1
      lineage_id : int (-1 or 0..47)
      raw_text   : combined recipe-book text for TF-IDF/SVD
    """
    ctx = np.zeros(len(CONTEXT_DIMS), dtype=np.float32)

    name = dish["name"]
    nk = norm_key(name)
    ck = core_key(name)
    blurb = dish.get("blurb") or ""
    course = int(dish["course_idx"])
    fmt = int(dish["fmt_idx"])
    base = int(dish["base_idx"])
    craft = int(dish["craft_idx"])
    arch = int(dish["arch_idx"])
    flavor = dish["flavor"]  # [rich, fiery, bright, savory, aromatic, sweet]
    cook_mins = int(dish.get("cook_mins") or 30)
    pop = float(dish.get("popularity") or 3.0)
    techs = set(dish.get("techs") or [])
    textures = set(dish.get("textures") or [])
    ing_ids = set(dish.get("ing_ids") or [])

    # Assemble raw mined recipe-book text
    parts: List[str] = []
    tags_text = ""
    instr_text = ""
    wc_desc = ""
    avg_rating = 0.0
    tot_reviews = 0.0
    n_sources = 0

    if raw_rec is not None:
        n_sources = len(raw_rec["sources"])
        if raw_rec["texts"]:
            parts.extend(raw_rec["texts"])
        if raw_rec["tags"]:
            tags_text = " ".join(raw_rec["tags"])
            parts.append(tags_text)
        if raw_rec["instr"]:
            instr_text = " ".join(raw_rec["instr"])
            parts.append(instr_text)
        if raw_rec["wc_desc"]:
            wc_desc = raw_rec["wc_desc"]
        if raw_rec["ratings"]:
            avg_rating = sum(raw_rec["ratings"]) / len(raw_rec["ratings"])
        if raw_rec["reviews"]:
            tot_reviews = sum(raw_rec["reviews"])

    if wc_hit is not None:
        if not wc_desc:
            wc_desc = wc_hit["desc"]
        parts.append(wc_hit["desc"])
        parts.append(wc_hit["cats"])
        n_sources += 1

    raw_text = " ".join(p for p in parts if p).strip()
    name_norm = norm_search_text(name)
    blurb_norm = norm_search_text(blurb)
    raw_norm = norm_search_text(raw_text[:1200])
    raw_norm_tropical = re.sub(r"\b(winter|summer|autumn|fall)\b", " ", raw_norm) if raw_norm else ""
    title_blurb = f"{name_norm} . {blurb_norm}"

    is_tropical = (climate == "tropical")
    is_cold = (climate == "cold")
    is_arid = (climate == "arid")
    is_sweet = (course == 3)

    # Classify fine-grained equivalence lineage first (it also informs subtle cultural cues!)
    lineage_id = classify_catalog_lineage(dish, raw_text, climate)

    # --- Base structural priors (clean, moderate, calibrated in [0, 1]) ---
    # 3: everyday_home
    ctx[3] = 0.36
    if fmt in (0, 1, 2, 3, 9, 10, 13, 14) and cook_mins <= 75:
        ctx[3] += 0.14
    if craft in (1, 4, 6):
        ctx[3] += 0.08

    # 5: dessert_treat
    if is_sweet:
        ctx[5] = 0.90
        ctx[3] = min(ctx[3], 0.32)
    elif flavor[5] > 0.65 and base == 7:
        ctx[5] = 0.65

    # 6: warming_comfort vs 7: cooling_refreshing vs 9: served_chilled
    if craft in (4, 6) or fmt in (0, 1, 10) or arch in (1, 4, 5, 15, 16):
        ctx[6] += 0.42
        if cook_mins >= 45:
            ctx[6] += 0.14
        if 0 in techs or 1 in techs or 23 in techs:  # simmer, braise, slow stew
            ctx[6] += 0.10
    elif craft == 5 and (is_sweet or arch in (11, 8, 3)):
        ctx[6] += 0.25

    if craft == 0 or fmt in (11, 12) or arch in (12, 13, 14) or 17 in techs:  # fresh, salad, dip, toss fresh
        ctx[7] += 0.48
        ctx[9] += 0.44
        ctx[6] *= 0.25

    if arch == 22:  # chilled_custard_pudding
        ctx[7] += 0.38
        ctx[9] += 0.52
        ctx[6] *= 0.30

    # Flavor modulation of thermal dims
    if flavor[2] >= 0.55 and craft in (0, 1):  # bright & light
        ctx[7] += 0.12
    if flavor[0] >= 0.55 and craft in (4, 5, 6):  # rich & warm
        ctx[6] += 0.12
    if is_cold and ctx[6] >= 0.35:
        ctx[6] += 0.08

    # 13: handheld_portable
    if fmt in (4, 5, 6) or arch in (19, 0, 10) or 12 in textures or 18 in techs:
        ctx[13] += 0.44
    if craft == 3 and arch in (9, 11, 21):
        ctx[13] += 0.22

    # 18: fermented_umami_aged
    ferm_hits = len(ing_ids & role_sets["fermented_ing"])
    if ferm_hits >= 1 or 15 in techs or 16 in techs or 11 in textures:
        ctx[18] += min(0.55, 0.14 * ferm_hits + (0.28 if (15 in techs or 16 in techs) else 0.0) + (0.14 if 11 in textures else 0.0))

    # 19: textural_contrast
    crisp_hits = len(ing_ids & role_sets["crisp_ing"])
    if craft == 3 or 7 in techs or 1 in textures or 9 in textures:
        ctx[19] += 0.36
    if (1 in textures or 9 in textures) and (0 in textures or 14 in textures or 13 in textures):
        ctx[19] += 0.24  # crisp + creamy/silky/saucy = textbook textural contrast!
    if crisp_hits >= 1:
        ctx[19] += min(0.18, 0.09 * crisp_hits)

    # 17: condiment_dip_ritual
    dip_hits = len(ing_ids & role_sets["dip_condiment_ing"])
    if fmt == 12 or arch == 14:
        ctx[17] += 0.45
    elif dip_hits >= 2 and craft in (0, 2, 3):
        ctx[17] += 0.16

    # Ingredient role nudges
    if len(ing_ids & role_sets["cooling_ing"]) >= 2 and craft in (0, 5, 1) and not (fmt in (0, 1, 10)):
        ctx[7] += 0.18
    if len(ing_ids & role_sets["warming_ing"]) >= 2 and craft in (4, 5, 6):
        ctx[6] += 0.14
    if len(ing_ids & role_sets["royal_ing"]) >= 2 and cook_mins >= 45:
        ctx[14] += 0.20
    if len(ing_ids & role_sets["peasant_ing"]) >= 2 and craft in (4, 6) and not is_sweet:
        ctx[15] += 0.18
    if len(ing_ids & role_sets["breakfast_ing"]) >= 2 and (arch == 18 or fmt == 13):
        ctx[4] += 0.30
    if not is_tropical and len(ing_ids & role_sets["harvest_spice"]) >= 2:
        ctx[8] += 0.26

    # --- Lexical & Recipe-Book Mining Across All 20 Dimensions ---
    for d_idx, (strong_re, mild_re) in DIM_PATTERNS.items():
        # CRITICAL TROPICAL CLIMATE RULE: NEVER activate harvest_seasonal for tropical!
        if d_idx == CTX_IDX["harvest_seasonal"] and is_tropical:
            ctx[d_idx] = 0.0
            continue

        # Tropical guard: don't infer Western winter/summer from raw US/UK blog tags alone!
        r_scan = raw_norm_tropical if (is_tropical and d_idx in (CTX_IDX["warming_comfort"], CTX_IDX["cooling_refreshing"])) else raw_norm

        s_title = 1 if strong_re.search(title_blurb) else 0
        s_raw = 1 if (r_scan and strong_re.search(r_scan)) else 0
        m_title = 1 if mild_re.search(title_blurb) else 0
        m_raw = 1 if (r_scan and mild_re.search(r_scan)) else 0

        if s_title:
            ctx[d_idx] = max(ctx[d_idx], 0.78) + 0.10
        elif s_raw:
            ctx[d_idx] = max(ctx[d_idx], 0.62) + 0.08
        elif m_title and m_raw:
            ctx[d_idx] += 0.24
        elif m_title:
            ctx[d_idx] += 0.16
        elif m_raw:
            ctx[d_idx] += 0.10

    # --- Lineage-Specific High-Precision Cultural Reinforcements ---
    if lineage_id >= 0:
        lname = LINEAGE_NAMES[lineage_id]
        if lname == "poached_chilled_chicken_lineage":
            ctx[16] = max(ctx[16], 0.78)  # diaspora_trade_lineage
            ctx[17] = max(ctx[17], 0.84)  # condiment_dip_ritual
            ctx[11] = max(ctx[11], 0.76)  # heritage_classic
            if re.search(r"\b(samgyetang|poule au pot|bollito misto)\b", name, re.I):
                ctx[6] = max(ctx[6], 0.80)
                ctx[12] = max(ctx[12], 0.82)
                ctx[9] = min(ctx[9], 0.15)
            else:
                ctx[7] = max(ctx[7], 0.74)
                ctx[9] = max(ctx[9], 0.78)
                ctx[6] = min(ctx[6], 0.30)
        elif lname == "festive_holiday_cake_bread":
            ctx[1] = max(ctx[1], 0.88)
            ctx[5] = max(ctx[5], 0.90)
            ctx[10] = max(ctx[10], 0.74)
            ctx[11] = max(ctx[11], 0.80)
            if not is_tropical:
                ctx[6] = max(ctx[6], 0.68)
                ctx[8] = max(ctx[8], 0.58)
            ctx[9] = min(ctx[9], 0.18)
            ctx[7] = min(ctx[7], 0.15)
        elif lname == "warm_orchard_fruit_pastry":
            ctx[5] = max(ctx[5], 0.90)
            ctx[6] = max(ctx[6], 0.76)
            ctx[19] = max(ctx[19], 0.72)
            ctx[11] = max(ctx[11], 0.70)
            if not is_tropical:
                ctx[8] = max(ctx[8], 0.82)
            ctx[9] = min(ctx[9], 0.20)
            ctx[7] = min(ctx[7], 0.18)
        elif lname == "chilled_tropical_frozen_dessert":
            ctx[5] = max(ctx[5], 0.92)
            ctx[7] = max(ctx[7], 0.92)
            ctx[9] = max(ctx[9], 0.94)
            ctx[6] = min(ctx[6], 0.06)
            ctx[8] = 0.0
        elif lname == "creamy_chilled_custard":
            ctx[5] = max(ctx[5], 0.90)
            ctx[7] = max(ctx[7], 0.72)
            ctx[9] = max(ctx[9], 0.76)
            ctx[6] = min(ctx[6], 0.20)
            if re.search(r"\b(pavlova|creme brulee|mille feuille|cannoli|profiterole)\b", name, re.I):
                ctx[19] = max(ctx[19], 0.84)
        elif lname == "cold_summer_soup":
            ctx[7] = max(ctx[7], 0.92)
            ctx[9] = max(ctx[9], 0.94)
            ctx[6] = min(ctx[6], 0.05)
            ctx[8] = 0.0
        elif lname == "cold_noodle_salad":
            ctx[7] = max(ctx[7], 0.86)
            ctx[9] = max(ctx[9], 0.88)
            ctx[6] = min(ctx[6], 0.10)
        elif lname == "acid_cured_cold_seafood":
            ctx[7] = max(ctx[7], 0.86)
            ctx[9] = max(ctx[9], 0.90)
            ctx[16] = max(ctx[16], 0.68)
            ctx[6] = min(ctx[6], 0.08)
        elif lname == "warming_winter_stew_soup":
            ctx[6] = max(ctx[6], 0.84)
            ctx[12] = max(ctx[12], 0.56)
            ctx[7] = min(ctx[7], 0.12)
            ctx[9] = min(ctx[9], 0.08)
        elif lname == "warming_noodle_broth":
            ctx[6] = max(ctx[6], 0.84)
            ctx[12] = max(ctx[12], 0.76)
            ctx[2] = max(ctx[2], 0.66)
            ctx[7] = min(ctx[7], 0.10)
            ctx[9] = min(ctx[9], 0.06)
        elif lname == "spiced_aromatic_rice_feast":
            ctx[10] = max(ctx[10], 0.76)
            ctx[16] = max(ctx[16], 0.72)
            ctx[11] = max(ctx[11], 0.72)
        elif lname == "silk_road_dumpling":
            ctx[16] = max(ctx[16], 0.82)
            ctx[17] = max(ctx[17], 0.66)
            ctx[11] = max(ctx[11], 0.70)
        elif lname == "handheld_fried_pocket":
            ctx[13] = max(ctx[13], 0.86)
            ctx[2] = max(ctx[2], 0.74)
            ctx[19] = max(ctx[19], 0.78)
            ctx[16] = max(ctx[16], 0.68)
        elif lname == "wrapped_taco_roll":
            ctx[13] = max(ctx[13], 0.88)
            ctx[2] = max(ctx[2], 0.72)
        elif lname == "crispy_breaded_cutlet":
            ctx[19] = max(ctx[19], 0.88)
            ctx[16] = max(ctx[16], 0.66)
        elif lname == "morning_egg_breakfast":
            ctx[4] = max(ctx[4], 0.84)
            ctx[3] = max(ctx[3], 0.66)
        elif lname == "sweet_breakfast_bakery":
            ctx[4] = max(ctx[4], 0.86)
            ctx[5] = max(ctx[5], 0.64)
        elif lname == "fermented_sour_stew":
            ctx[18] = max(ctx[18], 0.86)
            ctx[6] = max(ctx[6], 0.74)
        elif lname == "legume_comfort_stew":
            ctx[15] = max(ctx[15], 0.78)
            ctx[3] = max(ctx[3], 0.74)
            ctx[6] = max(ctx[6], 0.74)
        elif lname == "porridge_congee_mash":
            ctx[15] = max(ctx[15], 0.76)
            ctx[3] = max(ctx[3], 0.76)
            ctx[6] = max(ctx[6], 0.72)
            ctx[12] = max(ctx[12], 0.64)

    # --- National Iconic (dim 0) & Heritage Classic (dim 11) ---
    is_remix = bool(DERIVATIVE_REMIX_RE.search(name_norm)) and pop < 9.0
    in_country_iconic = (nk in iconic_keys) or (ck in iconic_keys)
    in_national_canon = bool(NATIONAL_CANON_RE.search(name_norm)) and not is_remix
    has_wc_exact = bool(raw_rec and "worldcuisines" in raw_rec["sources"])

    # Compute continuous national_iconic score
    nat_score = 0.08
    if pop >= 9.5:
        nat_score = max(nat_score, 0.88)
    elif pop >= 8.5:
        nat_score = max(nat_score, 0.72)
    elif pop >= 6.5:
        nat_score = max(nat_score, 0.50)
    elif pop >= 5.0:
        nat_score = max(nat_score, 0.34)

    if in_country_iconic:
        nat_score = max(nat_score, 0.88)
    if in_national_canon:
        if pop >= 5.0 or has_wc_exact or len(nk.split()) <= 4:
            nat_score = max(nat_score, 0.86)
        else:
            nat_score = max(nat_score, 0.68)
    if has_wc_exact and not is_remix:
        nat_score = max(nat_score, 0.68)
    if avg_rating >= 4.6 and tot_reviews >= 50 and not is_remix:
        nat_score = min(1.0, nat_score + 0.12)
    if is_remix:
        nat_score = min(nat_score, 0.42)

    ctx[0] = max(ctx[0], nat_score)

    # Binary national flag: high-confidence flagship / national dishes!
    is_national = 1 if (
        (not is_remix)
        and (
            in_country_iconic
            or pop >= 9.5
            or (in_national_canon and (pop >= 5.0 or has_wc_exact or len(nk.split()) <= 3))
        )
    ) else 0
    if is_national:
        ctx[0] = max(ctx[0], 0.88)

    # 11: heritage_classic
    her_score = ctx[11]
    if is_national:
        her_score = max(her_score, 0.82)
    if has_wc_exact or wc_hit is not None:
        her_score = max(her_score, 0.64)
    if pop >= 8.0:
        her_score = max(her_score, 0.70)
    if n_sources >= 2:
        her_score = min(1.0, her_score + 0.10)
    if is_remix:
        her_score = min(her_score, 0.45)
    ctx[11] = her_score

    # --- Thermal mutual consistency (prevent simultaneous high hot + high cold noise) ---
    if ctx[9] >= 0.72 and ctx[7] >= 0.72:
        ctx[6] = min(ctx[6], 0.18)
    elif ctx[6] >= 0.78 and ctx[9] < 0.45:
        ctx[7] = min(ctx[7], 0.20)
        ctx[9] = min(ctx[9], 0.12)

    # --- Strictly enforce savory vs dessert separation ---
    if not is_sweet:
        ctx[5] = min(ctx[5], 0.12)
    else:
        ctx[5] = max(ctx[5], 0.82)

    # --- CRITICAL TROPICAL CLIMATE RULE (hard final clamp!) ---
    if is_tropical:
        ctx[8] = 0.0

    # Arid slight calibration: bright cooling dishes are valued in arid heat
    if is_arid and ctx[7] >= 0.50:
        ctx[7] = min(1.0, ctx[7] + 0.06)

    np.clip(ctx, 0.0, 1.0, out=ctx)
    return ctx, is_national, lineage_id, raw_text


# ---------------------------------------------------------------------------
# 9. Training-Row Context, Lineage & Semantic Text Projection (All 146,859 rows)
# ---------------------------------------------------------------------------

def infer_train_row_features(
    ing_ids: Sequence[int],
    tech_ids: Sequence[int],
    tex_ids: Sequence[int],
    fmt: int,
    base: int,
    course: int,
    craft: int,
    arch: int,
    flavor: np.ndarray,
    log_cook: float,
    climate_idx: int,
    role_sets: Dict[str, Set[int]],
) -> Tuple[np.ndarray, int]:
    """
    Derive clean, non-noisy 20-dim context vector + high-precision equivalence lineage
    for non-catalog training rows directly from their culinary DNA + country climate.
    """
    ctx = np.zeros(len(CONTEXT_DIMS), dtype=np.float32)
    is_tropical = (climate_idx == 0)
    is_cold = (climate_idx == 3)
    is_sweet = (course == 3)

    ing_set = set(ing_ids)
    tech_set = set(tech_ids)
    tex_set = set(tex_ids)
    cook_mins = math.expm1(float(log_cook) * math.log1p(240.0))

    # Everyday home baseline
    ctx[3] = 0.48 if cook_mins <= 75 else 0.36
    ctx[0] = 0.18
    ctx[11] = 0.34

    # Sweet vs savory
    if is_sweet:
        ctx[5] = 0.88
        ctx[3] = 0.28
    else:
        ctx[5] = 0.02

    # Thermal dims: warming (6), cooling (7), harvest (8), chilled (9)
    if craft in (4, 6) or fmt in (0, 1, 10) or arch in (1, 4, 5, 15, 16):
        ctx[6] = 0.64 + (0.14 if cook_mins >= 45 else 0.0) + (0.08 if is_cold else 0.0)
        ctx[7] = 0.08
        ctx[9] = 0.04
    elif craft == 0 or fmt in (11, 12) or arch in (12, 13, 14) or 17 in tech_set:
        ctx[7] = 0.72 + (0.10 if flavor[2] >= 0.45 else 0.0)
        ctx[9] = 0.74
        ctx[6] = 0.08
    elif is_sweet and arch == 22:
        ctx[7] = 0.68
        ctx[9] = 0.76
        ctx[6] = 0.12
    elif is_sweet and (craft == 5 or arch == 20):
        ctx[6] = 0.48
        ctx[7] = 0.18
        ctx[9] = 0.16
    else:
        ctx[6] = 0.36 if flavor[0] >= 0.45 else 0.26
        ctx[7] = 0.30 if flavor[2] >= 0.50 else 0.16
        ctx[9] = 0.12

    # Ingredient-driven signals
    n_harvest = len(ing_set & role_sets["harvest_spice"])
    n_festive = len(ing_set & role_sets["festive_ing"])
    n_cooling = len(ing_set & role_sets["cooling_ing"])
    n_warming = len(ing_set & role_sets["warming_ing"])
    n_ferm = len(ing_set & role_sets["fermented_ing"])
    n_bfast = len(ing_set & role_sets["breakfast_ing"])
    n_dip = len(ing_set & role_sets["dip_condiment_ing"])
    n_royal = len(ing_set & role_sets["royal_ing"])
    n_peasant = len(ing_set & role_sets["peasant_ing"])
    n_crisp = len(ing_set & role_sets["crisp_ing"])

    if not is_tropical and n_harvest >= 2:
        ctx[8] = min(0.82, 0.32 + 0.18 * n_harvest)
        ctx[6] = max(ctx[6], 0.58)
    elif not is_tropical and n_harvest == 1 and (is_sweet or cook_mins >= 45):
        ctx[8] = 0.34

    if n_festive >= 2:
        ctx[1] = min(0.78, 0.34 + 0.16 * n_festive)
        ctx[10] = max(ctx[10], 0.48)
    elif n_festive == 1 and cook_mins >= 60:
        ctx[1] = 0.32

    if n_cooling >= 2 and ctx[6] < 0.55:
        ctx[7] = min(0.88, ctx[7] + 0.16 * n_cooling)
        if is_sweet or craft == 0:
            ctx[9] = min(0.88, ctx[9] + 0.14 * n_cooling)

    if n_warming >= 2 and ctx[9] < 0.50:
        ctx[6] = min(0.88, ctx[6] + 0.10 * n_warming)

    # Street / handheld / breakfast / communal / restorative / royal / peasant / diaspora / dip / ferm / texture
    if fmt in (4, 5, 6) or arch in (0, 2, 7, 9, 10, 19, 21) or 12 in tex_set:
        ctx[2] = max(ctx[2], 0.56)
    if fmt in (4, 5, 6) or arch in (0, 10, 19, 21) or 12 in tex_set or 18 in tech_set:
        ctx[13] = max(ctx[13], 0.68)

    if arch == 18 or fmt == 13 or (n_bfast >= 3 and cook_mins <= 35):
        ctx[4] = max(ctx[4], 0.64 if arch == 18 else 0.48)

    if cook_mins >= 90 or arch in (6, 8):
        ctx[10] = max(ctx[10], 0.44 if cook_mins >= 90 else 0.26)
    elif fmt in (3, 10, 14) or arch in (4, 11, 20):
        ctx[10] = max(ctx[10], 0.16)

    if arch in (1, 5, 15) or fmt == 1:
        ctx[12] = max(ctx[12], 0.58 if arch in (1, 15) else 0.46)

    if n_royal >= 2 and cook_mins >= 45:
        ctx[14] = min(0.78, 0.34 + 0.15 * n_royal)
        ctx[10] = max(ctx[10], 0.58)
    if n_peasant >= 2 and craft in (4, 6) and not is_sweet:
        ctx[15] = min(0.78, 0.36 + 0.14 * n_peasant)
    if arch in (15, 16):
        ctx[15] = max(ctx[15], 0.64)

    if arch in (0, 4, 6, 9, 12, 19):
        ctx[16] = max(ctx[16], 0.44)

    if fmt == 12 or arch == 14:
        ctx[17] = max(ctx[17], 0.72)
    elif n_dip >= 2 and craft in (0, 2, 3):
        ctx[17] = max(ctx[17], 0.46)

    if n_ferm >= 1 or 15 in tech_set or 16 in tech_set or 11 in tex_set:
        ctx[18] = min(0.84, 0.16 * n_ferm + (0.30 if (15 in tech_set or 16 in tech_set) else 0.0) + (0.16 if 11 in tex_set else 0.0))

    if craft == 3 or 7 in tech_set or 1 in tex_set or 9 in tex_set:
        ctx[19] = max(ctx[19], 0.62)
    if (1 in tex_set or 9 in tex_set) and (0 in tex_set or 14 in tex_set or 13 in tex_set):
        ctx[19] = max(ctx[19], 0.78)
    elif n_crisp >= 2:
        ctx[19] = max(ctx[19], 0.46)

    # CRITICAL TROPICAL RULE
    if is_tropical:
        ctx[8] = 0.0
    np.clip(ctx, 0.0, 1.0, out=ctx)

    # High-confidence structural lineage assignment for training rows
    lid = -1
    if is_sweet:
        if arch == 22:
            if n_cooling >= 1:
                lid = LINEAGE_TO_IDX["chilled_tropical_frozen_dessert"]
            else:
                lid = LINEAGE_TO_IDX["creamy_chilled_custard"]
        elif arch == 21:
            lid = LINEAGE_TO_IDX["fried_sweet_dough"]
        elif arch == 23:
            lid = LINEAGE_TO_IDX["cookie_tea_biscuit"]
        elif arch == 20:
            if n_harvest >= 2:
                lid = LINEAGE_TO_IDX["warm_orchard_fruit_pastry"]
            elif n_festive >= 2:
                lid = LINEAGE_TO_IDX["festive_holiday_cake_bread"]
            elif n_cooling >= 2:
                lid = LINEAGE_TO_IDX["citrus_bright_tart"]
    else:
        if arch == 0:
            lid = LINEAGE_TO_IDX["silk_road_dumpling"]
        elif arch == 1:
            lid = LINEAGE_TO_IDX["warming_noodle_broth"]
        elif arch == 2:
            lid = LINEAGE_TO_IDX["wok_street_noodle"]
        elif arch == 3:
            lid = LINEAGE_TO_IDX["noodle_pasta_creamy_cheesy"] if flavor[0] >= 0.55 else LINEAGE_TO_IDX["noodle_pasta_tomato_ragu"]
        elif arch == 4:
            lid = LINEAGE_TO_IDX["rich_spiced_braised_curry"] if fmt == 0 else LINEAGE_TO_IDX["slow_braised_red_meat"]
        elif arch == 5:
            lid = LINEAGE_TO_IDX["cold_summer_soup"] if craft == 0 else LINEAGE_TO_IDX["warming_winter_stew_soup"]
        elif arch == 6:
            lid = LINEAGE_TO_IDX["rice_fried_wok"] if craft == 1 else LINEAGE_TO_IDX["spiced_aromatic_rice_feast"]
        elif arch == 7:
            lid = LINEAGE_TO_IDX["skewered_charcoal_bbq"]
        elif arch == 8:
            lid = LINEAGE_TO_IDX["roasted_feast_poultry"] if base == 0 else LINEAGE_TO_IDX["slow_braised_red_meat"]
        elif arch == 9:
            lid = LINEAGE_TO_IDX["crispy_breaded_cutlet"]
        elif arch == 10:
            lid = LINEAGE_TO_IDX["savory_topped_flatbread"]
        elif arch == 11:
            lid = LINEAGE_TO_IDX["handheld_fried_pocket"] if (fmt == 6 or craft == 3) else LINEAGE_TO_IDX["baked_savory_pie_gratin"]
        elif arch == 12:
            lid = LINEAGE_TO_IDX["acid_cured_cold_seafood"]
        elif arch == 13:
            lid = LINEAGE_TO_IDX["herb_fresh_salad"]
        elif arch == 14:
            lid = LINEAGE_TO_IDX["dip_mezze_spread"]
        elif arch == 15:
            lid = LINEAGE_TO_IDX["porridge_congee_mash"]
        elif arch == 16:
            lid = LINEAGE_TO_IDX["legume_comfort_stew"]
        elif arch == 17:
            lid = LINEAGE_TO_IDX["acid_cured_cold_seafood"] if craft == 0 else LINEAGE_TO_IDX["coastal_fish_stew"]
        elif arch == 18:
            lid = LINEAGE_TO_IDX["morning_egg_breakfast"]
        elif arch == 19:
            lid = LINEAGE_TO_IDX["wrapped_taco_roll"]

    return ctx, lid


# ---------------------------------------------------------------------------
# 10. Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    print("[V10 Context Miner] Loading processed v9 country corpus...", flush=True)

    leaves = json.loads((PROC_DIR / "leaves_v9.json").read_text(encoding="utf-8"))
    catalog = json.loads((PROC_DIR / "catalog_v9.json").read_text(encoding="utf-8"))
    vocab = json.loads((PROC_DIR / "vocab_v9.json").read_text(encoding="utf-8"))
    npz = np.load(PROC_DIR / "train_data_v9.npz")

    verify_leaves_coverage(str(PROC_DIR / "leaves_v9.json"))

    n_countries = len(leaves)
    n_catalog = len(catalog)
    n_train = len(npz["y_country"])
    ingredients: List[str] = vocab["ingredients"]
    techniques: List[str] = vocab["techniques"]
    formats: List[str] = vocab["formats"]
    bases: List[str] = vocab["bases"]
    arch_labels: List[str] = [a["label"] for a in vocab["archetypes"]]
    course_labels = ["savory main", "soup noodle rice bowl", "fresh salad mezze side", "sweet dessert bakery"]
    craft_labels = ["fresh raw chilled", "quick skillet wok", "charred grilled smoky", "crisp fried crunchy", "brothy soup noodle", "baked roasted pastry", "slow simmered braised"]
    tex_labels = [
        "creamy", "crispy", "brothy", "glossy", "tender braised", "charred smoky",
        "bright zesty", "fiery spiced", "chewy bouncy", "flaky baked", "warm spiced",
        "umami deep", "handheld", "saucy comfort", "silky soft", "nutty toasted",
        "herbal fresh", "sweet caramel", "garlicky savory", "cheesy rich",
    ]
    n_ing = len(ingredients)

    # Precompute country climate indices & per-country iconic dish norm keys
    country_climate_idx = np.asarray(
        [CLIMATE_TO_IDX[COUNTRY_CLIMATE[lf["id"]]] for lf in leaves], dtype=np.uint8
    )
    country_climate_str = [COUNTRY_CLIMATE[lf["id"]] for lf in leaves]
    country_iconic_keys: List[Set[str]] = []
    for lf in leaves:
        iset: Set[str] = set()
        for nm in lf.get("iconicDishes") or []:
            nk = norm_key(nm)
            ck = core_key(nm)
            if nk:
                iset.add(nk)
            if ck:
                iset.add(ck)
        country_iconic_keys.append(iset)

    # Mine ALL raw recipe books & encyclopedias
    t1 = time.time()
    cat_keys = {norm_key(d["name"]) for d in catalog}
    cat_core_keys = {core_key(d["name"]) for d in catalog}
    exact_idx, core_idx, wc_phrase, extra_corpus_docs, source_stats = build_raw_recipe_index(
        cat_keys, cat_core_keys
    )
    wc_by_first = build_wc_token_matcher(wc_phrase)
    print(
        f"  Mined raw recipe books in {time.time()-t1:.1f}s: exact_keys={len(exact_idx):,}, "
        f"core_keys={len(core_idx):,}, wc_phrases={len(wc_phrase):,}, extra_docs={len(extra_corpus_docs):,}",
        flush=True,
    )
    print(f"  Raw source hits: {source_stats}", flush=True)

    role_sets = build_ingredient_role_sets(ingredients)
    country_strip_re = build_country_strip_regex(leaves)

    # Build Catalog Context, National Flags, Lineages & Semantic Docs
    t2 = time.time()
    cat_ctx = np.zeros((n_catalog, len(CONTEXT_DIMS)), dtype=np.float32)
    cat_climate = np.zeros(n_catalog, dtype=np.uint8)
    cat_is_national = np.zeros(n_catalog, dtype=np.uint8)
    cat_equiv_lineage = np.full(n_catalog, -1, dtype=np.int32)
    cat_docs: List[str] = []

    direct_raw_hits = 0
    wc_phrase_hits = 0
    any_raw_hits = 0

    for i, d in enumerate(catalog):
        cidx = int(d["reg_idx"])
        cid = leaves[cidx]["id"]
        clim = country_climate_str[cidx]
        cat_climate[i] = country_climate_idx[cidx]

        nk = norm_key(d["name"])
        ck = core_key(d["name"])
        raw_rec = exact_idx.get(nk) or core_idx.get(ck)
        wc_hit = match_wc_phrase(nk, wc_by_first)

        if raw_rec is not None:
            direct_raw_hits += 1
        if wc_hit is not None:
            wc_phrase_hits += 1
        if raw_rec is not None or wc_hit is not None:
            any_raw_hits += 1

        ctx, is_nat, lid, raw_text = compute_catalog_context(
            d, cid, clim, country_iconic_keys[cidx], raw_rec, wc_hit, role_sets
        )
        cat_ctx[i] = ctx
        cat_is_national[i] = is_nat
        cat_equiv_lineage[i] = lid

        # Build rich, country-stripped semantic document for TF-IDF + SVD
        active_ctx_words = " ".join(
            CTX_SEMANTIC_PHRASES[k] for k in range(len(CONTEXT_DIMS)) if ctx[k] >= 0.55
        )
        lin_words = LINEAGE_NAMES[lid].replace("_", " ") if lid >= 0 else ""
        ing_words = " ".join(d.get("ings") or [])
        tech_words = " ".join(techniques[t] for t in (d.get("techs") or []) if 0 <= t < len(techniques))
        tex_words = " ".join(tex_labels[tx] for tx in (d.get("textures") or []) if 0 <= tx < len(tex_labels))
        struct_words = (
            f"{formats[d['fmt_idx']]} {bases[d['base_idx']]} "
            f"{course_labels[d['course_idx']]} {craft_labels[d['craft_idx']]} "
            f"{arch_labels[d['arch_idx']]}"
        )
        doc = (
            f"{d['name']} {d['name']} {d.get('blurb') or ''} "
            f"{raw_text[:700]} {struct_words} {ing_words} {tech_words} {tex_words} "
            f"{lin_words} {active_ctx_words}"
        )
        doc = country_strip_re.sub(" ", doc)
        cat_docs.append(doc)

    print(
        f"  Catalog context computed in {time.time()-t2:.1f}s: "
        f"direct_raw={direct_raw_hits:,} ({100*direct_raw_hits/n_catalog:.1f}%), "
        f"wc_phrase={wc_phrase_hits:,} ({100*wc_phrase_hits/n_catalog:.1f}%), "
        f"any_raw={any_raw_hits:,} ({100*any_raw_hits/n_catalog:.1f}%), "
        f"national={int(cat_is_national.sum()):,}, "
        f"lineage_assigned={int((cat_equiv_lineage >= 0).sum()):,} ({100*(cat_equiv_lineage >= 0).mean():.1f}%)",
        flush=True,
    )

    # Fit TF-IDF (ngram 1..2, max_features 12000, sublinear_tf=True) + TruncatedSVD(128)
    t3 = time.time()
    cleaned_extra = [country_strip_re.sub(" ", doc) for doc in extra_corpus_docs]
    fit_corpus = cat_docs + cleaned_extra
    print(f"  Fitting TfidfVectorizer(12000) + TruncatedSVD(128) on {len(fit_corpus):,} cookbook docs...", flush=True)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=12000,
        sublinear_tf=True,
        min_df=2,
        stop_words="english",
        token_pattern=r"(?u)\b[a-z][a-z]+\b",
    )
    X_fit = vectorizer.fit_transform(fit_corpus)
    svd = TruncatedSVD(n_components=128, random_state=42)
    svd.fit(X_fit)
    explained = float(svd.explained_variance_ratio_.sum())

    cat_tfidf = X_fit[:n_catalog]
    cat_text_svd = normalize(svd.transform(cat_tfidf), norm="l2", axis=1).astype(np.float32)
    print(
        f"  TF-IDF+SVD fit & catalog transform done in {time.time()-t3:.1f}s "
        f"(vocab={len(vectorizer.vocabulary_):,}, 128d explained_var={100*explained:.1f}%)",
        flush=True,
    )

    # Build Training-Row Context, Climate, Lineage & Semantic Text SVD (All 146,859 rows)
    t4 = time.time()
    y_country = npz["y_country"]
    y_format = npz["y_format"]
    y_base = npz["y_base"]
    y_course = npz["y_course"]
    y_craft = npz["y_craft"]
    y_arch = npz["y_archetype"]
    y_flavor = npz["y_flavor"]
    y_log_cook = npz["y_log_cook"]
    tr_indptr = npz["tr_indptr"]
    tr_indices = npz["tr_indices"]
    tr_hash_q = npz["tr_hash_q"]
    cat_hash_q = npz["cat_hash_q"]

    tr_climate = country_climate_idx[y_country].astype(np.uint8)
    tr_ctx = np.zeros((n_train, len(CONTEXT_DIMS)), dtype=np.float32)
    tr_equiv_lineage = np.full(n_train, -1, dtype=np.int32)
    tr_text_svd = np.zeros((n_train, 128), dtype=np.float32)

    # Index catalog dishes by exact hash_q for instant exact inheritance
    cat_hash_map: Dict[bytes, List[int]] = defaultdict(list)
    for ci in range(n_catalog):
        cat_hash_map[cat_hash_q[ci].tobytes()].append(ci)

    exact_tr_matches = 0
    unmatched_rows: List[int] = []
    unmatched_docs: List[str] = []

    for r in range(n_train):
        hk = tr_hash_q[r].tobytes()
        cands = cat_hash_map.get(hk)
        matched_ci = -1
        if cands:
            rc = int(y_country[r])
            rf = int(y_format[r])
            ra = int(y_arch[r])
            for ci in cands:
                if catalog[ci]["reg_idx"] == rc and catalog[ci]["fmt_idx"] == rf:
                    matched_ci = ci
                    break
            if matched_ci < 0:
                for ci in cands:
                    if catalog[ci]["reg_idx"] == rc or (catalog[ci]["fmt_idx"] == rf and catalog[ci]["arch_idx"] == ra):
                        matched_ci = ci
                        break
            if matched_ci < 0:
                matched_ci = cands[0]

        if matched_ci >= 0:
            exact_tr_matches += 1
            tr_ctx[r] = cat_ctx[matched_ci]
            # Preserve exact country climate tropical rule on the training row's country!
            if tr_climate[r] == 0:
                tr_ctx[r, 8] = 0.0
            tr_equiv_lineage[r] = cat_equiv_lineage[matched_ci]
            tr_text_svd[r] = cat_text_svd[matched_ci]
            continue

        # Parse CSR sparse features for row r
        s = int(tr_indptr[r])
        e = int(tr_indptr[r + 1])
        feats = tr_indices[s:e]
        r_ings: List[int] = []
        r_techs: List[int] = []
        r_texs: List[int] = []
        for f_idx in feats:
            fi = int(f_idx)
            if fi < n_ing:
                r_ings.append(fi)
            elif fi < n_ing + 24:
                r_techs.append(fi - n_ing)
            elif n_ing + 40 <= fi < n_ing + 60:
                r_texs.append(fi - (n_ing + 40))

        fmt = int(y_format[r])
        base = int(y_base[r])
        course = int(y_course[r])
        craft = int(y_craft[r])
        arch = int(y_arch[r])
        clim = int(tr_climate[r])
        flav = y_flavor[r]

        ctx_r, lid_r = infer_train_row_features(
            r_ings, r_techs, r_texs, fmt, base, course, craft, arch, flav, float(y_log_cook[r]), clim, role_sets
        )
        tr_ctx[r] = ctx_r
        tr_equiv_lineage[r] = lid_r

        # Synthesize aligned culinary document for TF-IDF + SVD projection
        ing_str = " ".join(ingredients[ii] for ii in r_ings[:14])
        tech_str = " ".join(techniques[ti] for ti in r_techs)
        tex_str = " ".join(tex_labels[tx] for tx in r_texs)
        lin_str = LINEAGE_NAMES[lid_r].replace("_", " ") if lid_r >= 0 else ""
        ctx_str = " ".join(CTX_SEMANTIC_PHRASES[k] for k in range(len(CONTEXT_DIMS)) if ctx_r[k] >= 0.58)
        doc_r = (
            f"{formats[fmt]} {bases[base]} {course_labels[course]} {craft_labels[craft]} "
            f"{arch_labels[arch]} {ing_str} {tech_str} {tex_str} {lin_str} {ctx_str}"
        )
        unmatched_rows.append(r)
        unmatched_docs.append(doc_r)

    if unmatched_docs:
        X_unm = vectorizer.transform(unmatched_docs)
        svd_unm = normalize(svd.transform(X_unm), norm="l2", axis=1).astype(np.float32)
        tr_text_svd[np.asarray(unmatched_rows, dtype=np.int32)] = svd_unm

    print(
        f"  Training rows built in {time.time()-t4:.1f}s: total={n_train:,}, "
        f"exact_cat_matches={exact_tr_matches:,} ({100*exact_tr_matches/n_train:.1f}%), "
        f"tr_lineage_assigned={int((tr_equiv_lineage >= 0).sum()):,} ({100*(tr_equiv_lineage >= 0).mean():.1f}%)",
        flush=True,
    )

    # Strict Integrity Assertions
    assert tr_ctx.shape == (n_train, 20) and tr_ctx.dtype == np.float32
    assert cat_ctx.shape == (n_catalog, 20) and cat_ctx.dtype == np.float32
    assert tr_climate.shape == (n_train,) and tr_climate.dtype == np.uint8
    assert cat_climate.shape == (n_catalog,) and cat_climate.dtype == np.uint8
    assert cat_is_national.shape == (n_catalog,) and cat_is_national.dtype == np.uint8
    assert cat_text_svd.shape == (n_catalog, 128) and cat_text_svd.dtype == np.float32
    assert tr_text_svd.shape == (n_train, 128) and tr_text_svd.dtype == np.float32
    assert cat_equiv_lineage.shape == (n_catalog,) and cat_equiv_lineage.dtype == np.int32
    assert tr_equiv_lineage.shape == (n_train,) and tr_equiv_lineage.dtype == np.int32

    assert np.isfinite(tr_ctx).all() and np.isfinite(cat_ctx).all()
    assert np.isfinite(cat_text_svd).all() and np.isfinite(tr_text_svd).all()
    assert float(cat_ctx[cat_climate == 0, 8].max()) == 0.0, "Tropical catalog dish has nonzero harvest_seasonal!"
    assert float(tr_ctx[tr_climate == 0, 8].max()) == 0.0, "Tropical train row has nonzero harvest_seasonal!"
    assert float(cat_ctx[cat_is_national == 1, 0].min()) >= 0.85, "National dish has dim 0 < 0.85!"

    # Save context_v10.npz
    out_npz_path = PROC_DIR / "context_v10.npz"
    np.savez_compressed(
        out_npz_path,
        tr_ctx=tr_ctx,
        cat_ctx=cat_ctx,
        tr_climate=tr_climate,
        cat_climate=cat_climate,
        cat_is_national=cat_is_national,
        cat_text_svd=cat_text_svd,
        tr_text_svd=tr_text_svd,
        cat_equiv_lineage=cat_equiv_lineage,
        tr_equiv_lineage=tr_equiv_lineage,
    )

    # Sample dishes inspection for metadata & stdout
    sample_queries = [
        "Hainanese Chicken Rice",
        "Khao Man Gai",
        "Apple Pie",
        "Panettone",
        "Gelato",
        "Cendol",
        "Halo Halo",
        "French Onion Soup",
        "Gazpacho",
        "Inkoko n'Umuceri",
        "Pavlova",
        "Samgyetang",
        "Feijoada",
        "Hyderabadi Dum Biryani",
        "Croissant",
        "Shakshuka",
        "Tacos al Pastor",
        "Borscht",
        "Tonkotsu Ramen",
        "Doro Wat",
    ]

    sample_dishes: Dict[str, Dict] = {}
    print("\n=== SAMPLE CONTEXT VECTORS & LINEAGES ===", flush=True)
    for q in sample_queries:
        ql = q.lower()
        # Prefer exact match or highest-popularity non-remix match
        cands = [i for i, d in enumerate(catalog) if ql in d["name"].lower()]
        if not cands:
            continue
        exact_cands = [i for i in cands if norm_key(catalog[i]["name"]) == norm_key(q)]
        if exact_cands:
            best_i = max(exact_cands, key=lambda idx: catalog[idx].get("popularity", 0))
        else:
            # Prefer non-remix, shorter title, higher popularity
            best_i = max(
                cands,
                key=lambda idx: (
                    0 if DERIVATIVE_REMIX_RE.search(catalog[idx]["name"]) else 1,
                    1 if int(cat_is_national[idx]) else 0,
                    float(catalog[idx].get("popularity", 0)),
                    -len(catalog[idx]["name"]),
                ),
            )
        d = catalog[best_i]
        cid = leaves[d["reg_idx"]]["id"]
        clim = CLIMATE_ORDER[int(cat_climate[best_i])]
        lid = int(cat_equiv_lineage[best_i])
        lname = LINEAGE_NAMES[lid] if lid >= 0 else "none"
        vec = {CONTEXT_DIMS[k]: round(float(cat_ctx[best_i, k]), 3) for k in range(len(CONTEXT_DIMS))}
        top_dims = sorted(vec.items(), key=lambda kv: -kv[1])[:6]
        sample_dishes[q] = {
            "id": int(d["id"]),
            "name": d["name"],
            "country": cid,
            "climate": clim,
            "is_national": int(cat_is_national[best_i]),
            "lineage": lname,
            "context": vec,
        }
        top_str = ", ".join(f"{k}={v:.2f}" for k, v in top_dims)
        print(
            f"  {d['name']:42s} [{cid}:{clim:9s}] nat={int(cat_is_national[best_i])} "
            f"lin={lname:30s} | {top_str}",
            flush=True,
        )

    # Lineage coverage summary
    cat_lin_counts = Counter(int(x) for x in cat_equiv_lineage if x >= 0)
    tr_lin_counts = Counter(int(x) for x in tr_equiv_lineage if x >= 0)
    cat_lin_countries: Dict[int, Set[int]] = defaultdict(set)
    for i, lid in enumerate(cat_equiv_lineage):
        if lid >= 0:
            cat_lin_countries[int(lid)].add(int(catalog[i]["reg_idx"]))

    meta = {
        "version": "v10",
        "context_dims": CONTEXT_DIMS,
        "climate_order": CLIMATE_ORDER,
        "lineage_names": LINEAGE_NAMES,
        "n_train": int(n_train),
        "n_catalog": int(n_catalog),
        "n_countries": int(n_countries),
        "n_lineages": int(N_LINEAGES),
        "text_svd_dim": 128,
        "text_svd_explained_variance": round(explained, 4),
        "raw_coverage": {
            "direct_title_matches": int(direct_raw_hits),
            "direct_title_pct": round(100.0 * direct_raw_hits / n_catalog, 2),
            "worldcuisines_phrase_matches": int(wc_phrase_hits),
            "worldcuisines_phrase_pct": round(100.0 * wc_phrase_hits / n_catalog, 2),
            "any_raw_recipe_book_matches": int(any_raw_hits),
            "any_raw_recipe_book_pct": round(100.0 * any_raw_hits / n_catalog, 2),
            "train_exact_catalog_matches": int(exact_tr_matches),
            "train_exact_catalog_pct": round(100.0 * exact_tr_matches / n_train, 2),
            "source_hits": source_stats,
        },
        "national_dishes_count": int(cat_is_national.sum()),
        "tropical_harvest_max_catalog": float(cat_ctx[cat_climate == 0, 8].max()),
        "tropical_harvest_max_train": float(tr_ctx[tr_climate == 0, 8].max()),
        "climate_counts_catalog": {
            CLIMATE_ORDER[c]: int((cat_climate == c).sum()) for c in range(4)
        },
        "context_means_catalog": {
            CONTEXT_DIMS[k]: round(float(cat_ctx[:, k].mean()), 4) for k in range(len(CONTEXT_DIMS))
        },
        "context_means_train": {
            CONTEXT_DIMS[k]: round(float(tr_ctx[:, k].mean()), 4) for k in range(len(CONTEXT_DIMS))
        },
        "lineage_stats": {
            LINEAGE_NAMES[lid]: {
                "catalog_dishes": int(cat_lin_counts.get(lid, 0)),
                "train_rows": int(tr_lin_counts.get(lid, 0)),
                "distinct_countries": len(cat_lin_countries.get(lid, set())),
            }
            for lid in range(N_LINEAGES)
        },
        "sample_dishes": sample_dishes,
    }

    meta_path = PROC_DIR / "context_meta_v10.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    npz_mb = out_npz_path.stat().st_size / (1024 * 1024)
    print(
        f"\n[DONE] Saved {out_npz_path.name} ({npz_mb:.2f} MB) + {meta_path.name} "
        f"in {time.time()-t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
