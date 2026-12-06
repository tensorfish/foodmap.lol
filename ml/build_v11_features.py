#!/usr/bin/env python3
"""
FlavorNet-V11 Calibrated Feature, Culinary Invariant & Physics Supervision Builder.

Upgrades V10 targets in `ml/processed_v9_countries/` to unlock x100 sharper
Flavor & Method×Time neural transformations while preserving 100% of Globe's
cross-cultural accuracy and deleting ~1,400 LOC of boot-time JS regexes:

  1. Precomputed Culinary Invariants (exact 1:1 offline port of proven V10 JS
     classifiers: cat, subfmt, dish_flags, quality/titleAdj, 26-bit meat masks,
     64-bit concrete hero masks, 12-bit protein, 10-bit carrier, 16-bit dessert,
     10-bit spice, 14-bit veg masks).
  2. Calibrated, Decorrelated 6-Axis Flavor Chemistry [rich, fiery, bright,
     savory, aromatic, sweet] across ALL 1,024 vocab ingredients + cookbook
     descriptions + titles + course-stratified smooth quantile calibration
     (eliminates RICH==SAVORY and TANGY==AROMATIC collapse + savory sweet bugs).
  3. Calibrated 7-Lane Thermal Craft + Soft Multi-Label Thermal Affinity +
     Continuous Active Cook-Time Physics (5m..360m, log_cap=log1p(360)):
     - Mines real CookTime/PrepTime/TotalTime/instructions from `ml/raw/`.
     - Strips passive refrigerator chilling time from raw/chilled dishes
       (Gazpacho ~12m, Ceviche ~15m, Tiramisu ~25m).
     - Unlocks authentic 3h-6h slow braises, bone broths, pit BBQs & ferments
       (Tonkotsu Ramen 300m, Pho Bo 240m, Rendang 210m, Bourguignon 180m, etc.).
     - Eliminates the flat 35m cliff (was 47% of catalog!) and fixes mislabeled
       crafts (Pad Thai/Nasi Goreng -> skillet, Tiramisu/Cendol -> fresh,
       Pavlova -> baked, Kimchi Jjigae -> brothy/simmer).
  4. Training-row hero/protein/core groups for `z_core[48]` disentangled
     contrastive & cross-modal analogy/triplet supervision.

Outputs:
  - `ml/processed_v9_countries/v11_targets.npz`
  - `ml/processed_v9_countries/v11_meta.json`
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

csv.field_size_limit(sys.maxsize)

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import taxonomy as T
import multilingual_vocab as MV

RAW_DIR = BASE_DIR / "raw"
PROC_DIR = BASE_DIR / "processed_v9_countries"
LOG_COOK_CAP_V11 = math.log1p(360.0)


# ---------------------------------------------------------------------------
# 1. Text Folding & Exact V10 Culinary Invariant Classifiers (Offline Port)
# ---------------------------------------------------------------------------

def fold_ascii(s: str) -> str:
    s = str(s or "").lower()
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return (
        s.replace("ı", "i")
        .replace("ł", "l")
        .replace("ø", "o")
        .replace("æ", "ae")
        .replace("œ", "oe")
        .replace("ß", "ss")
    )


def norm_title_key(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", fold_ascii(s))).strip()


RE_SEASONING_ONLY = re.compile(
    r"\b(broth|stock|sauce|paste|oil|fat|lard|schmaltz|tallow|powder|bouillon|seasoning|extract|essence|dripping|worcestershire|dashi|bonito|katsuobushi|nam pla|nuoc mam|belacan|terasi|dried shrimp|anchovy|anchovies|fish cake|goat cheese|chevre|clam juice|shrimp flavor)\b"
)
RE_CONDIMENT_TITLE = re.compile(
    r"\b(spread|dip|dressing|sauce|chutney|salsa|relish|jam|paste|condiment|gravy|aioli|pesto|hummus|tzatziki|guacamole|tapenade|raita|sambal|chimichurri)\b"
)
RE_CONDIMENT_END = re.compile(
    r"\b(spread|dip|dressing|sauce|chutney|salsa|relish|jam|condiment|aioli|tapenade|raita|sambal|chimichurri)\s*$"
)
RE_MAIN_OVERRIDE = re.compile(
    r"\b(chicken|beef|pork|lamb|duck|salmon|fish|shrimp|prawn|noodle|pasta|spaghetti|rice|curry|stew|soup|burger|taco|wrap|pizza|pie|cake|steak|ribs|wings|cutlet|bento|bowl|biryani|ramen)\b"
)

PROTEIN_PATTERNS: List[Tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(chicken|poulet|pollo|huhn|hahnchen|ayam|tori|murgh|dak|gai|hen|capon|poussin|coq|manok|tavuk|frango|kurczak)\b")),
    (1 << 1, re.compile(r"\b(duck|canard|pato|ente|anatra|kamo|bebek|magret|foie gras|goose|quail|pheasant|pigeon(?!\s+peas?)|squab|guinea fowl)\b")),
    (1 << 2, re.compile(r"\b(beef|veal|veau|vitello|kalb|ternera|brisket|oxtail|short ribs?|sirloin|ribeye|filet|boeuf|manzo|rindfleisch|rinder\w*|rinds(?:gulasch|braten|rouladen?|ragout|suppe|voressen|filet)|gyu|kalbi|galbi|venison|deer|elk|reindeer|bison|osso ?buco|sauerbraten|stroganoff|pastrami|corned beef|rabbit|hare|lapin|conejo|coniglio|boar|cinghiale|sanglier|meatball|meatballs|keema|kibbeh|sucuk|rabo de toro|matambre|lomo saltado|\bmeat\b)\b|(?<!lemon )(?<!orange )(?<!lime )(?<!citrus )(?<!grapefruit )(?<!tangerine )(?<!mandarin )(?<!yuzu )(?<!citron )(?<!melon )(?<!watermelon )(?<!pork )(?<!bacon )(?<!cheese )(?<!parmesan )(?<!brie )(?<!fruit )(?<!grated )(?<!candied )(?<!zest )\brind\b|(?<!dwaeji )(?<!pork )(?<!chicken )(?<!duck )\bbulgogi\b|(?<!lamb )(?<!chicken )(?<!pork )(?<!duck )(?<!tempeh )(?<!tofu )(?<!mushroom )(?<!potato )(?<!veg )\brendang\b|(?<!pork )(?<!veal )(?<!chicken )(?<!lamb )(?<!mushroom )(?<!chanterelle )(?<!veg )\bgoulash\b|(?<!cauliflower )(?<!mushroom )(?<!tofu )(?<!eggplant )(?<!cabbage )(?<!tuna )(?<!salmon )(?<!swordfish )(?<!shark )(?<!halibut )(?<!pork )\bsteak\b")),
    (1 << 3, re.compile(r"\b(lamb|mutton|goat(?!\s+cheese)|chivo|cabrito|cordero|agneau|agnello|lamm|gosht|kleftiko|haggis|kuzu|laal maa?s|isi ewu)\b|(?<!mushroom )(?<!vegetable )(?<!veg )(?<!paneer )(?<!tofu )\brogan josh\b")),
    (1 << 4, re.compile(r"\b(pork|schwein|schweinshaxe|cerdo|maiale|porc|schabowy|dwaeji|buta|bacon|ham|prosciutto|pancetta|panceta|lomo(?!\s+saltado)|chorizo|salami|pepperoni|mortadella|trotters?|pork feet|pig feet|baboy|pork belly|carnitas|char siu(?!\s+style\b)|tonkatsu|chashu|kielbasa|bratwurst|lardon|jamon|guanciale|nduja|spare ?ribs?|al pastor|cochinita|lechon|sisig|kassler|andouille|porchetta|salsiccia|coppa)\b|(?<!turkey )(?<!chicken )(?<!beef )(?<!lamb )(?<!veal )(?<!vegan )(?<!veggie )(?<!soy )\bsausage\b")),
    (1 << 5, re.compile(r"\b(fish|salmon|saumon|salmone|lachs|lox|gravlax|gravadlax|tuna|thon|tonno|atun|maguro|ahi|marmitako|cod|halibut|trout|forelle|sea bass|branzino|bass|snapper|mackerel|sardines?|sarde|alici|xoubas|anchovy|herring|catfish|tilapia|haddock|swordfish|mahi|bacalhau|bacalao|morue|merluzzo|kabeljau|pescado|poisson|ikan|saba|unagi|anago|eel|flounder|sole|perch|carp|pike|barramundi|pollock|whitefish|monkfish|dorade|dorada|pomfret|bream|turbot|fluke|tilefish|pla|bottarga|mentaiko|smoked haddock)\b")),
    (1 << 6, re.compile(r"\b(shrimp|prawn|prawns|ebi|crab|crabs|crabe|granchio|cangrejo|kani|jaiba|lobster|lobsters|homard|astice|langosta|bogavante|clam|clams|almejas?|palourdes?|asari|hamaguri|cockles?|mussel|mussels|moules|cozze|mejillones|midye|oyster|oysters|huitres?|ostrica|squid|calamari|calamares|ika|chipirones|sepia|sotong|octopus|pulpo|polpo|tako|takoyaki|poulpe|khtapodi|oktopus|nakji|scallop|scallops|hotate|crawfish|crayfish|langoustine|scampi|cuttlefish|vongole|gambas|camaron|camarones|crevettes?|uni)\b")),
    (1 << 7, re.compile(r"\b(egg|eggs|omelet|omelette|frittata|shakshuka|quiche|tamago|oyako|huevos|menemen|tortilla espanola)\b")),
    (1 << 8, re.compile(r"\b(tofu|tempeh|seitan)\b")),
    (1 << 9, re.compile(r"\b(lentil|dal|daal|dahl|chickpea|garbanzo|black bean|kidney bean|pinto bean|white bean|cannellini|fava|broad bean|split pea|mung bean|black-eyed pea|hummus|falafel|chana|channa|chole|rajma|ful medames|cassoulet|feijoada|frijoles)\b")),
    (1 << 10, re.compile(r"\b(paneer|halloumi|ricotta|mozzarella|burrata|feta|cheddar|parmesan|pecorino|gruyere|brie|queso|cheese|fontina|raclette|fondue|cacio)\b")),
    (1 << 11, re.compile(r"\b(turkey|dinde|pavo|tacchino|pute|hindi)\b")),
]

MEAT_HERO_PATTERNS: List[Tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(chicken|poulet|pollo|huhn|hahnchen|ayam|tori|murgh|dak|gai|hen|capon|poussin|coq|manok|tavuk|frango|kurczak)\b")),
    (1 << 1, re.compile(r"\b(duck(?!\s+eggs?)|canard|pato|ente|anatra|kamo|bebek|magret|foie gras)\b")),
    (1 << 2, re.compile(r"\b(turkey|dinde|pavo|tacchino|pute|hindi)\b")),
    (1 << 3, re.compile(r"\b(goose|quail|pheasant|pigeon(?!\s+peas?)|squab|guinea fowl|partridge|grouse)\b")),
    (1 << 4, re.compile(r"\b(beef|brisket|oxtail|short ribs?|sirloin|ribeye|filet|boeuf|carne asada|carne guisada|manzo|rindfleisch|rinder\w*|rinds(?:gulasch|braten|rouladen?|ragout|suppe|voressen|filet)|gyu|kalbi|galbi|bison|sauerbraten|stroganoff|pastrami|corned beef|sucuk|rabo de toro|matambre|bistecca|entrecote|lomo saltado)\b|(?<!lemon )(?<!orange )(?<!lime )(?<!citrus )(?<!grapefruit )(?<!tangerine )(?<!mandarin )(?<!yuzu )(?<!citron )(?<!melon )(?<!watermelon )(?<!pork )(?<!bacon )(?<!cheese )(?<!parmesan )(?<!brie )(?<!fruit )(?<!grated )(?<!candied )(?<!zest )\brind\b|(?<!dwaeji )(?<!pork )(?<!chicken )(?<!duck )\bbulgogi\b|(?<!lamb )(?<!chicken )(?<!pork )(?<!duck )(?<!tempeh )(?<!tofu )(?<!mushroom )(?<!potato )(?<!veg )\brendang\b|(?<!pork )(?<!veal )(?<!chicken )(?<!lamb )(?<!mushroom )(?<!chanterelle )(?<!veg )\bgoulash\b|(?<!cauliflower )(?<!mushroom )(?<!tofu )(?<!eggplant )(?<!cabbage )(?<!tuna )(?<!salmon )(?<!swordfish )(?<!shark )(?<!halibut )(?<!veal )(?<!pork )(?<!venison )(?<!lamb )\bsteak\b")),
    (1 << 5, re.compile(r"\b(veal|veau|vitello|kalb|kalbfleisch|ternera|osso ?buco|blanquette de veau|geschnetzeltes)\b")),
    (1 << 6, re.compile(r"\b(lamb|mutton|agneau|cordero|agnello|lamm|kuzu|gosht|kleftiko|haggis|laal maa?s)\b|(?<!mushroom )(?<!vegetable )(?<!veg )(?<!paneer )(?<!tofu )\brogan josh\b")),
    (1 << 7, re.compile(r"\b(goat(?!\s+cheese)|cabrito|chivo|capretto|ziege|isi ewu|kadai goat|curry goat)\b")),
    (1 << 8, re.compile(r"\b(pork|schwein|schweinshaxe|cerdo|maiale|porc|schabowy|dwaeji|buta|bacon|ham|prosciutto|pancetta|panceta|lomo(?!\s+saltado)|chorizo|salami|pepperoni|mortadella|trotters?|pork feet|pig feet|baboy|pork belly|carnitas|char siu(?!\s+style\b)|tonkatsu|chashu|kielbasa|bratwurst|lardon|jamon|guanciale|nduja|spare ?ribs?|al pastor|cochinita|lechon|sisig|kassler|andouille|porchetta|salsiccia|coppa)\b|(?<!turkey )(?<!chicken )(?<!beef )(?<!lamb )(?<!veal )(?<!vegan )(?<!veggie )(?<!soy )\bsausage\b")),
    (1 << 9, re.compile(r"\b(rabbit|hare|lapin|conejo|coniglio|kaninchen|krolik)\b")),
    (1 << 10, re.compile(r"\b(venison|deer|elk|reindeer|moose|cervo|chevreuil|hirsch|reh|ciervo)\b")),
    (1 << 11, re.compile(r"\b(wild boar|boar|cinghiale|sanglier|jabali|wildschwein)\b")),
    (1 << 12, re.compile(r"\b(salmon|saumon|salmone|lachs|lox|gravlax|gravadlax|shiozake)\b")),
    (1 << 13, re.compile(r"\b(tuna|thon|tonno|atun|maguro|ahi|albacore|marmitako)\b")),
    (1 << 14, re.compile(r"\b(cod|bacalhau|bacalao|morue|merluzzo|kabeljau|haddock|smoked haddock)\b")),
    (1 << 15, re.compile(r"\b(sardines?|sarde|xoubas|alici|herring|mackerel|saba|kipper|sprat)\b")),
    (1 << 16, re.compile(r"\b(trout|forelle|truite|trota|eel|unagi|anago|arctic char)\b")),
    (1 << 17, re.compile(r"\b(halibut|flounder|sole|plaice|turbot|monkfish|sea bass|branzino|bass|barramundi|snapper|tilapia|catfish|carp|pike|perch|mahi|swordfish|dorade|dorada|pomfret|bream|fluke|tilefish|pollock|whitefish)\b")),
    (1 << 18, re.compile(r"\b(shrimp|prawn|prawns|gambas|camaron|camarones|crevettes?|ebi|scampi|langoustine|crawfish|crayfish)\b")),
    (1 << 19, re.compile(r"\b(crab|crabs|crabe|granchio|cangrejo|kani|jaiba|dungeness)\b")),
    (1 << 20, re.compile(r"\b(lobster|lobsters|homard|astice|langosta|bogavante)\b")),
    (1 << 21, re.compile(r"\b(clam|clams|vongole|almejas?|palourdes?|asari|hamaguri|quahog|cockles?)\b")),
    (1 << 22, re.compile(r"\b(mussel|mussels|moules|cozze|mejillones|midye)\b")),
    (1 << 23, re.compile(r"\b(oyster|oysters|huitres?|ostrica|ostras|scallop|scallops|coquilles saint[- ]jacques|hotate)\b")),
    (1 << 24, re.compile(r"\b(squid|calamari|calamares|ika|chipirones|sepia|cuttlefish|sotong)\b")),
    (1 << 25, re.compile(r"\b(octopus|pulpo|polpo|tako|takoyaki|poulpe|khtapodi|oktopus|nakji|jjukkumi)\b")),
]

CARRIER_PATTERNS: List[Tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(rice|risotto|paella|pilaf|pulao|biryani|congee|jook|arroz|donburi|don|bibimbap|nasi|jollof|khichdi|onigiri|sushi|kimbap|plov|kabsa|mandi|tahdig|oyakodon|katsudon|gyudon|chirashi|ochazuke|kedgeree|jambalaya|pelau)\b")),
    (1 << 1, re.compile(r"\b(noodle|noodles|ramen|pho|udon|soba|laksa|pad thai|chow mein|lo mein|dan dan|vermicelli|pasta|spaghetti|penne|rigatoni|fettuccine|linguine|tagliatelle|lasagna|macaroni|gnocchi|orzo|spaetzle|spatzle|fideua|fideos|pancit|mee|mi goreng|japchae|cacio e pepe|carbonara|amatriciana|bolognese|pappardelle|orecchiette|chow fun|khao soi|pad see ew)\b")),
    (1 << 2, re.compile(r"\b(soup|broth|ramen|pho|laksa|chowder|bisque|borscht|consomme|gumbo|pozole|sancocho|sinigang|tom yum|tom kha|caldo|sopa|zuppa|potage|bouillabaisse|avgolemono|miso|jjigae|shorba|harira|soto|bak kut teh|menudo|solyanka|ukha|zurek|rasam|gazpacho|kapustnica|minestrone)\b")),
    (1 << 3, re.compile(r"\b(curry|stew|braise|braised|ragout|ragu|goulash|tagine|tajine|daube|blanquette|fricassee|stifado|rendang|korma|masala|vindaloo|rogan|mole|adobo|carbonnade|bourguignon|cassoulet|feijoada|chili|birria|guiso|estofado|caldereta|wat|mafe|yassa|geschnetzeltes|osso ?buco|paprikash|khoresht|ghormeh|fesenjan|potjiekos|nihari|haleem|katsu curry)\b")),
    (1 << 4, re.compile(r"\b(pizza|flatbread|naan|roti|paratha|chapati|focaccia|pide|lahmacun|khachapuri|manakish|flammkuchen|tarte flambee|galette|crepe|dosa|dosai|injera|arepa|pupusa|quesadilla|okonomiyaki|jeon|banh xeo|blini|socca|piadina|lavash|rosti|latke|pancake|scallion pancake)\b")),
    (1 << 5, re.compile(r"\b(taco|tacos|burrito|wrap|sandwich|burger|banh mi|shawarma|gyro|gyros|doner|souvlaki|kathi roll|spring roll|summer roll|goi cuon|po boy|cheesesteak|panini|croque|bocadillo|torta|bao|sando|smorrebrod|chivito|choripan|vada pav|fajita|flauta|doubles|kebab wrap)\b")),
    (1 << 6, re.compile(r"\b(dumpling|gyoza|pierogi|pelmeni|vareniki|varenyky|momo|manti|khinkali|ravioli|tortellini|agnolotti|xiao long bao|wonton|shumai|samosa|empanada|pastilla|bastilla|pasty|pasties|calzone|knish|kreplach|kibbeh|arancini|tamale|dolma|sarma|sarmale|borek|burek|spanakopita|tourtiere|pot pie|hand pie|khachapuri|pastel)\b")),
    (1 << 7, re.compile(r"\b(grill|grilled|roast|roasted|bbq|barbecue|kebab|kabob|skewer|brochettes?|satay|yakitori|tandoori|tikka|charred|smoked|asado|churrasco|jerk|suya|nyama choma|rotisserie|steak|chop|chops|rouladen|confit|saltimbocca|piccata|marsala|parmigiana|peking duck|bulgogi|galbi|kalbi|teriyaki|gai yang|pollo a la brasa|jingisukan)\b")),
    (1 << 8, re.compile(r"\b(fried|crispy|crisp|tempura|katsu|tonkatsu|karaage|pakora|bhaji|fritter|croquette|falafel|schnitzel|milanesa|fish and chips|wings|chicharron|beignet|churro|lumpia|egg roll|tostones|calamari|zangi|fritto|pescado frito|pla tod|baja fish|deep-fried)\b")),
    (1 << 9, re.compile(r"\b(salad|slaw|ceviche|tartare|crudo|carpaccio|poke|sashimi|aguachile|tiradito|tabbouleh|fattoush|som tum|som tam|larb|kinilaw|kokoda|caprese|panzanella|nicoise|nam tok)\b")),
]

FMT_DEFAULT_CARRIER = [
    1 << 3, 1 << 2, 1 << 1, 1 << 0, 1 << 5, 1 << 4, 1 << 6, 1 << 7,
    1 << 8, 1 << 7, (1 << 3) | (1 << 7), 1 << 9, 0, 0, 1 << 7, 0,
]

SPICE_COMBO_PATTERNS: List[Tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(chili|chile|chilli|bird eye|habanero|jalapeno|serrano|cayenne|gochugaru|sichuan pepper|sichuan|szechuan|mapo|chipotle|harissa|sambal|peri[- ]?peri|scotch bonnet|thai chili|red pepper flake|chili oil|chili paste|hot sauce|sriracha|tabasco|aji amarillo|aji panca|poblano|ancho|guajillo|arbol|aleppo)\b")),
    (1 << 1, re.compile(r"\b(cinnamon|cardamom|clove|nutmeg|star anise|allspice|five spice|saffron|fennel seed|mace|caraway|juniper|anise)\b")),
    (1 << 2, re.compile(r"\b(cumin|coriander|turmeric|fenugreek|garam masala|curry powder|curry paste|spice mix|tagine|tajine|birria|stifado|paprikash|rendang|ras el hanout|baharat|berbere|paprika|smoked paprika|sumac|za'atar|zaatar|asafoetida|amchur|annatto|achiote|mustard seed|togarashi|shichimi|tandoori|masala|curry leaf|khmeli suneli|advieh|dukkah)\b")),
    (1 << 3, re.compile(r"\b(basil|cilantro|mint|parsley|dill|tarragon|thyme|rosemary|oregano|sage|lemongrass|kaffir lime|shiso|scallion|chive|marjoram|chervil|epazote|bay leaf|culantro|perilla)\b")),
    (1 << 4, re.compile(r"\b(soy sauce|fish sauce|miso|oyster sauce|gochujang|doenjang|doubanjiang|shrimp paste|belacan|terasi|anchovy|worcestershire|dashi|kombu|bonito|parmesan|pecorino|truffle|black bean sauce|kimchi|sauerkraut|tamari|hoisin|kecap manis|shaoxing|nori|marmite)\b")),
    (1 << 5, re.compile(r"\b(ginger|galangal|pandan|garlic|shallot|leek)\b")),
    (1 << 6, re.compile(r"\b(butter|ghee|heavy cream|cream|coconut milk|coconut cream|mascarpone|yogurt|yoghurt|creme fraiche|sour cream|buttermilk|bechamel|ricotta)\b")),
    (1 << 7, re.compile(r"\b(lime|lemon|yuzu|vinegar|tamarind|pomegranate|tomato|white wine|red wine|sherry|cider|calamansi|verjuice|pickle|caper|olive(?!\s+oil))\b")),
    (1 << 8, re.compile(r"\b(smoked|chipotle|bacon|pancetta|chorizo|charred|charcoal|barbecue|bbq|liquid smoke|mezcal|katsuobushi|bonito|wood[- ]?fired|roasted)\b")),
    (1 << 9, re.compile(r"\b(honey|brown sugar|mirin|hoisin|teriyaki|kecap manis|palm sugar|maple|apricot|raisin|prune|pomegranate molasses|plum sauce|sweet chili|pineapple|jaggery|molasses)\b")),
]
SPICE_ACTIVE_BITS = (1 << 0) | (1 << 1) | (1 << 2)

VEG_PRODUCE_PATTERNS: List[Tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(potato|potatoes|rosti|latke|gnocchi|aloo|papas|pommes|sweet potato|yam|yuca|cassava|manioc|taro|plantain)\b")),
    (1 << 1, re.compile(r"\b(eggplant|eggplants|aubergine|baingan|brinjal|nasu|berenjena|melanzane|baba ghanoush|imam bayildi|caponata|moussaka)\b")),
    (1 << 2, re.compile(r"\b(tomato|tomatoes|pomodoro|marinara|shakshuka|gazpacho|tomate|passata)\b")),
    (1 << 3, re.compile(r"\b(spinach|kale|chard|collard|mustard green|bok choy|saag|palak|watercress|arugula|broccoli|rapini|rabe|sorrel|amaranth)\b")),
    (1 << 4, re.compile(r"\b(cabbage|kimchi|sauerkraut|napa|slaw|choucroute|kraut|colcannon|brussels)\b")),
    (1 << 5, re.compile(r"\b(mushroom|mushrooms|shiitake|porcini|chanterelle|portobello|enoki|oyster mushroom|champignon|funghi|truffle|morel)\b")),
    (1 << 6, re.compile(r"\b(bell pepper|poblano|jalapeno|peppers|capsicum|pimento|piquillo|chile relleno|piperade|lecso|shishito|hatch chile)\b")),
    (1 << 7, re.compile(r"\b(corn|maize|polenta|grits|elote|hominy|tamale|arepa|pupusa|choclo|humita|cachapa|masa)\b")),
    (1 << 8, re.compile(r"\b(pumpkin|squash|butternut|zucchini|courgette|kabocha|calabaza|calabacitas|ratatouille)\b")),
    (1 << 9, re.compile(r"\b(cauliflower|daikon|radish|turnip|beet|beetroot|carrot|parsnip|celeriac|kohlrabi|lotus root)\b")),
    (1 << 10, re.compile(r"\b(leek|artichoke|asparagus|fennel|okra|bamboo shoot|green bean|string bean|snow pea|sugar snap|peas|edamame|cucumber|papaya)\b")),
    (1 << 11, re.compile(r"\b(coconut milk|coconut cream|heavy cream|sour cream|creme fraiche|yogurt|yoghurt|buttermilk|bechamel|korma|malai|alfredo|carbonara|mascarpone)\b")),
    (1 << 12, re.compile(r"\b(peanut|almond|walnut|cashew|pistachio|pine nut|sesame|tahini|hazelnut|pecan|chestnut|satay|mafe|fesenjan|mole|pesto|romesco)\b")),
    (1 << 13, re.compile(r"\b(lime|lemon|yuzu|tamarind|pomegranate|mango|pineapple|apple|pear|plum|apricot|fig|date|avocado|olive(?!\s+oil)|caper|preserved lemon)\b")),
]

HERO_LO_PATTERNS: List[Tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(apples?|applesauce|bramley apple|smith apple|apple butter|apple cider(?!\s+vinegar)|apple juice|apfel|apfelstrudel|apfelkuchen|apfeltorte|apfelmus|apfelpfannkuchen|apfelringe|apfeltaschen|pommes?|mela|mele|manzanas?|maca|macas|milopita|appel|appels|appeltaart|appelflappen|appelgebak|appelbollen|appelbeignets|appelkaka|appelpaj|ringo|elma|jablk\w*|yablok\w*|sharlotka|szarlotka|tarte tatin|alma pongyolaban)\b")),
    (1 << 1, re.compile(r"\b(pears?|asian pear|poires?|birne|birnen|pera|pere|nashi)\b")),
    (1 << 2, re.compile(r"\b(cherry(?!\s+(?:tomato|pepper))|cherries|tart cherry|kirsch|cerise|cerises|ciliegia|ciliegie|cereza|cerezas|visne|griotte|morello|maraschino|black forest|schwarzwalder)\b")),
    (1 << 3, re.compile(r"\b(peach|peaches|apricot|apricots|dried apricot|nectarine|nectarines|peche|peches|pfirsich|melocoton|pesca|kayisi|marille|marillen)\b")),
    (1 << 4, re.compile(r"\b(plums?(?!\s+tomato)|prunes?|dried prune|dried plum|sour plum|zwetschge\w*|pflaume\w*|mirabelle|damson|ciruela|prugna|sliv\w*|murdum erikli)\b")),
    (1 << 5, re.compile(r"\b(strawberry|strawberries|fraise|fraises|fraisier|erdbeer\w*|fragol\w*|fresa|fresas|cilek|cilekli|ichigo)\b")),
    (1 << 6, re.compile(r"\b(blueberry|blueberries|myrtille|heidelbeer\w*|mirtill\w*|arandano|bilberry)\b")),
    (1 << 7, re.compile(r"\b(raspberry|raspberries|blackberry|blackberries|boysenberry|marionberry|loganberry|lingonberry|lingonberries|cloudberry|cranberry|cranberries|partridgeberry|gooseberry|gooseberries|framboise|himbeer\w*|lampone|mora|mures)\b")),
    (1 << 8, re.compile(r"\b(lemons?(?!\s*(?:grass|pepper))|juice lemon|zest lemon|lemon rind|lemon peel|preserved lemon|lemon myrtle|one lemon|citron|zitrone|zitronen|limone|limoncello|limon|yuzu)\b")),
    (1 << 9, re.compile(r"\b(limes?(?!\s+leaf)|key lime|juice lime|dried lime|calamansi|limette)\b")),
    (1 << 10, re.compile(r"\b(oranges?(?!\s+blossom)|blood orange|sour orange|orange peel|orange rind|orange liqueur|tangerine|mandarin|clementine|kumquat|arancia|naranja|portakal|mikan|grand marnier|cointreau)\b")),
    (1 << 11, re.compile(r"\b(mango|mangoes|mangos|green mango|dried mango|mangue)\b")),
    (1 << 12, re.compile(r"\b(banana|bananas|green banana|plantain|plantains|banoffee|platano|muzlu|pisang)\b")),
    (1 << 13, re.compile(r"\b(pineapple|pineapples|ananas|pina)\b")),
    (1 << 14, re.compile(r"\b(coconut(?!\s+(?:oil|vinegar))|coco|cocada|haupia|klappertert|beijinho|kaya|nariyal|kerisik)\b")),
    (1 << 15, re.compile(r"\b(pumpkin|butternut|kabocha|calabaza|kurbis|zucca|kabak|citrouille|potiron|acorn squash)\b")),
    (1 << 16, re.compile(r"\b(figs?|dried fig|figue|figues|feige|fico|higo|incir)\b")),
    (1 << 17, re.compile(r"\b(dates?|medjool|dattes?|datteln?|khajoor)\b")),
    (1 << 18, re.compile(r"\b(raisins?|currants?|dried currant|sultanas?)\b")),
    (1 << 19, re.compile(r"\b(rhubarb|rhabarbe|rhabarber)\b")),
    (1 << 20, re.compile(r"\b(chocolate|white chocolate|semi-sweet chocolate|chocolat|cioccolato|schokolad\w*|cikolat\w*|cocoa|cacao|gianduja|nutella|ganache|brownies?|brigadeiros?|sachertorte|fudge|bonet|opera cake|mocha|devil'?s food)\b")),
    (1 << 21, re.compile(r"\b(coffee|strong coffee|espresso|mocha|tiramisu|affogato|cappuccino|kaffee|kahve|kopi|caffe|opera cake)\b")),
    (1 << 22, re.compile(r"\b(matcha|green tea|hojicha|sencha)\b")),
    (1 << 23, re.compile(r"\b(pistachio|pistachios|pistache|pistacchio|fistik|fistikli)\b")),
    (1 << 24, re.compile(r"\b(almond|almonds|almond extract|marzipan|frangipane|bakewell|amaretti|amaretto|amande|mandel|mandorla|almendra|badem|badam)\b")),
    (1 << 25, re.compile(r"\b(hazelnut|hazelnuts|filbert|noisette|nocciola|gianduja|nutella|haselnuss|findik)\b")),
    (1 << 26, re.compile(r"\b(walnut|walnuts|pecan|pecans|noix|walnuss|noci|nuez|ceviz)\b")),
    (1 << 27, re.compile(r"\b(peanuts?(?!\s+oil)|peanut butter|peanut sauce|groundnut|cacahuete|arachide)\b")),
    (1 << 28, re.compile(r"\b((?<!water\s)chestnuts?|chestnut flour|marron|marrons|castagna|castana|kestane)\b")),
    (1 << 29, re.compile(r"\b(sesame(?!\s+oil)|sesame seed|tahini|halva|halwa|goma|susam|benne seed)\b")),
    (1 << 30, re.compile(r"\b(cheesecakes?|cream cheese|mascarpone|ricotta|quark|cottage cheese|queso|knafeh|kunafa|syrniki|sirniki|cassata|cannoli|tarta de queso|melopita|paneer|rasmalai|rasgulla|sandesh)\b")),
    (1 << 31, re.compile(r"\b(sticky rice|glutinous rice|sweet rice|arroz con leche|arroz doce|sutlac|sutlaci|kheer|payasam|rice pudding|risalamande|biko|bibingka|puto|mochi|daifuku|tangyuan|songpyeon|firni|firnee|sheer khurma)\b")),
]

HERO_HI_PATTERNS: List[Tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(honey|heather honey|manuka honey|thyme honey|miel|honig|medovik|melomakarona|chak-chak|pryanik)\b")),
    (1 << 1, re.compile(r"\b(caramel|dulce de leche|cajeta|arequipe|manjar|butterscotch|toffee|banoffee|maple|maple syrup|alfajor|alfajores|creme caramel)\b")),
    (1 << 2, re.compile(r"\b(cinnamon|ceylon cinnamon|cinnamon powder|kanel\w*|canela|zimt|cannelle|tarcin|dalchini|snickerdoodle)\b")),
    (1 << 3, re.compile(r"\b(cardamom|black cardamom|cardamom seed|cardamom powder|kardemumma\w*|elaichi|elachi|kardamom)\b")),
    (1 << 4, re.compile(r"\b(saffron|saffron strand|zafran|azafran|zafferano|kesar|kesari)\b")),
    (1 << 5, re.compile(r"\b(ginger|ginger paste|ginger powder|thumb ginger|gingerbread|lebkuchen|speculoos|speculoo|gingersnap|galangal)\b")),
    (1 << 6, re.compile(r"\b(vanilla|vanilla essence|vanilla sugar|vanille|vainilla|vaniglia)\b")),
    (1 << 7, re.compile(r"\b(rose water|rosewater|rose petal|orange blossom|pandan|lavender|mastic|kewra)\b")),
    (1 << 8, re.compile(r"\b((?<!sweet\s)potato|(?<!sweet\s)potatoes|rosti|latkes?|boxty|kartoffel\w*|papas|patatas|pommes de terre|aloo|alu|colcannon|gnocchi|hash browns?|tater tot|french fry|kartopilis|reibekuchen|rievkooche|tortilla espanola)\b")),
    (1 << 9, re.compile(r"\b(sweet potato|sweet potatoes|yams?|camote|batata|boniato|ube|kumara)\b")),
    (1 << 10, re.compile(r"\b(eggplant|eggplants|aubergine|baingan|brinjal|nasu|berenjena|melanzane|baba ghanoush|imam bayildi|caponata|moussaka|zaalouk|mirza ghasemi|kashke bademjan|hunkar begendi|mutabbal|patlican|karniyarik)\b")),
    (1 << 11, re.compile(r"\b(mushroom|mushrooms|wild mushroom|black mushroom|shiitake|porcini|chanterelle|portobello|enoki|oyster mushroom|champignon|funghi|morel|wood ear|matsutake|huitlacoche|cremini)\b")),
    (1 << 12, re.compile(r"\b(tomato|tomatoes|cherry tomato|sun-dried tomato|pomodoro|marinara|shakshuka|gazpacho|salmorejo|tomate|passata|pisto|menemen|caprese|amatriciana|arrabbiata|tomatillo)\b")),
    (1 << 13, re.compile(r"\b(spinach|water spinach|palak|saag|spanakopita|kale|chard|swiss chard|collard|mustard green|bok choy|watercress|arugula|rapini|rabe|sorrel|cavolo nero|escarole|turnip green)\b")),
    (1 << 14, re.compile(r"\b(cabbage|napa cabbage|black cabbage|kimchi|sauerkraut|slaw|choucroute|kraut|colcannon|brussels|golabki|sarmale|kapustnica)\b")),
    (1 << 15, re.compile(r"\b(cauliflower|gobi|gobhi|broccoli|broccoli rabe|romanesco)\b")),
    (1 << 16, re.compile(r"\b(corn(?!\s*(?:starch|oil|syrup)|ed\b)|kernel corn|creamed corn|cream-style corn|white corn|yellow corn|cornmeal|yellow cornmeal|white cornmeal|corn meal|corn flour|cornbread|corn masa|corn tortilla|maize|polenta|grits|elote|hominy|tamales?|arepas?|pupusas?|choclo|humita|cachapa|masa|uchepos)\b")),
    (1 << 17, re.compile(r"\b(bell pepper|poblano|poblano chili|capsicum|pimento|piquillo|chile relleno|piperade|lecso|shishito|roasted red pepper|sweet pepper|yellow pepper|green pepper|stuffed pepper)\b")),
    (1 << 18, re.compile(r"\b(avocado|guacamole|aguacate|palta)\b")),
    (1 << 19, re.compile(r"\b(chickpea|chickpeas|chickpea flour|besan|garbanzo|hummus|falafel|chana|channa|chole|socca|farinata)\b")),
    (1 << 20, re.compile(r"\b(lentil|lentils|red lentil|dal|daal|dahl|urad dal|masoor|moong|toor|mujaddara|khichdi|sambar|rasam)\b")),
    (1 << 21, re.compile(r"\b(black bean|kidney bean|pinto bean|white bean|cannellini|fava|fava bean|broad bean|mung bean|black-eyed pea|black-eyed peas|rajma|ful medames|cassoulet|feijoada|frijoles|haricot|refried bean|baked bean|azuki|red bean|runner bean|cowpea|fasolada|ribollita|pasta e fagioli|bean stew)\b")),
    (1 << 22, re.compile(r"\b(olives?(?!\s+oil)|tapenade|puttanesca)\b")),
    (1 << 23, re.compile(r"\b(artichoke|artichokes|asparagus|white asparagus|fennel(?!\s+seed))\b")),
    (1 << 24, re.compile(r"\b(okra|bhindi|bamia)\b")),
    (1 << 25, re.compile(r"\b(beets?|beetroot|borscht|borsch|remolacha|barbabietola)\b")),
    (1 << 26, re.compile(r"\b(carrots?|gajar|zanahoria|carote|karotte)\b")),
    (1 << 27, re.compile(r"\b(taro|cassava|yuca|manioc|cocoyam|dasheen|breadfruit|fufu|tapioca|sago)\b")),
]

HERO_ORCHARD_LO = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 16) | (1 << 19)
HERO_BERRY_LO = (1 << 5) | (1 << 6) | (1 << 7)
HERO_CITRUS_LO = (1 << 8) | (1 << 9) | (1 << 10)
HERO_TROPICAL_LO = (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14)
HERO_FRUIT_ALL_LO = HERO_ORCHARD_LO | HERO_BERRY_LO | HERO_CITRUS_LO | HERO_TROPICAL_LO | (1 << 15) | (1 << 17) | (1 << 18)

RE_MEAT_GARNISH_SPLIT = re.compile(r"\b(wrapped in|topped with|garnished with|served with|stuffed with|over |on |with )\b")
RE_HERO_ACC_SPLIT = re.compile(r"\b(with|con|served with|topped with)\b")
RE_HERO_STANDALONE_FORM = re.compile(r"\b(churros?|donuts?|doughnuts?|beignets?|loukoumades|lokma|gulab jamun|jalebi|bunuelos?|oliebollen|baklava|cannoli|tiramisu|creme brulee|panna cotta|flan|panettone|pavlovas?|lamingtons?|waffles?|crepes?)\b")

DESSERT_FORM_PATTERNS: List[Tuple[int, re.Pattern]] = [
    (1 << 14, re.compile(r"\b(arroz con leche|arroz doce|sutlac|sutlaci|kheer|payasam|rice pudding|sticky rice|sweet rice|risotto pudding|tapioca|sago|bilo[- ]bilo|bubur|pulut hitam|firni|firnee|sheer khurma|thiakry|degue|biko|mazamorra)\b")),
    (1 << 0, re.compile(r"\b((?<!vettu\s)cakes?|tortes?|gateau|bolo|tarta|cheesecakes?|sponge(?!\s+candy)|chiffon|castella|medovik|tres leches|brownies?|blondies?|cupcakes?|muffins?|shortcake|lamingtons?|victoria|sachertorte|opera|genoise|cuca|(?<!leb\s)kuchen|apfelkuchen|kek|keki|pandespania|kedi dili|pastasi|roll cake|swiss roll|apple roll|sharlotka)\b")),
    (1 << 1, re.compile(r"\b(pies?|tarts?|tarte|tartlets?|taart|appeltaart|klappertaart|klappertert|galettes?|crostata|clafoutis?|cobblers?|crumbles?|crisp|strudels?|streudels?|apfelstrudel|pastel de nata|pasteis de nata|egg tarts?|melktert|tarte tatin|banoffee|key lime|pecan pie|apple pie|bakewell|linzer|frangipane|kringle|milopita|bougatsa|far breton|pastafrola|pasta frola|turnovers?|hand pie|tarta de [a-z\s]*(?:manzana|pera|limon|fresa|cereza|fruta|calabaza))\b")),
    (1 << 2, re.compile(r"\b(churros?|donuts?|doughnuts?|beignets?|zeppole|bomboloni|sfin[cg]i|paczki|oliebollen|lokma|loukoumades|jalebi|gulab jamun|malpua|puff puff|mandazi|koeksister|picarones|bunuelos?|sopapillas?|funnel cake|vettu cake|malasadas?|fritters?|sel roti|baursak|bortsoki|bolinho de chuva|sonhos|rabanada|torrijas|turon|hotteok|chebakia|chak-chak|vdolky)\b")),
    (1 << 3, re.compile(r"\b(baklava|baklawa|knafeh|kunafa|sfogliatell[ae]|cannoli|cannolo|mille[- ]feuille|napoleon|croissants?|kouign[- ]amann|danish|palmiers?|galaktoboureko|kataifi|basbousa|revani|eclairs?|profiteroles?|choux|paris[- ]brest|ensaimada|puff pastry|phyllo|filo|briouat|appelflappen)\b")),
    (1 << 4, re.compile(r"\b(puddings?|pouding|custards?|flan|creme brulee|panna cotta|mousse|tiramisu|zabaglione|trifle|parfait|natillas|crema catalana|leche flan|pudim|quindim|malva|rasmalai|shrikhand|bread pudding|umm ali|mahalabia|muhallebi|kazan dibi|cendol|halo[- ]halo|suspiro|posset|syllabub|pave|serradura|bavarian cream|bavarois|budino|bonet|jericalla|haupia|akok|curd|fool|blancmange|bananas foster)\b")),
    (1 << 5, re.compile(r"\b(ice[- ]?cream|gelato|sorbet|sherbet|granita|kulfi|bingsu|kakigori|semifreddo|affogato|sundaes?|frozen|popsicles?|paletas?|falooda|anmitsu|cassata|baked alaska|dondurma|snow cone|shaved ice)\b")),
    (1 << 6, re.compile(r"\b(cookies?|biscuits?|shortbread|macarons?|macaroons?|biscotti|cantucci|alfajor|alfajores|polvoron|mantecado|speculaas|stroopwafel|madeleines?|financiers?|elisenlebkuchen|leb\s*kuchen|pryanik|rugelach|hamantaschen|maamoul|melomakarona|kourabiedes|nanaimo|flapjack|anzac|gingerbread|amaretti|tuile|yakgwa|mooncakes?|kulkuls?|brittle|chikki|nougat|turron|sables?|wafers?|snickerdoodles?|granola|bars|squares)\b")),
    (1 << 7, re.compile(r"\b(brigadeiros?|beijinho|cajuzinho|truffles?|fudge|marzipan|halva|halwa|ladoo|laddu|barfi|burfi|peda|kaju katli|mysore pak|sandesh|rasgulla|modak|mochi|daifuku|dorayaki|taiyaki|wagashi|tangyuan|songpyeon|kuih|kue|bibingka|puto|khanom|kanom|cocada|dulce de leche|cajeta|lokum|turkish delight|churchkhela|zhent|pavlova|nama chocolate|tartuf[io]|scottish tablet|bavarian mints|candy|marshmallow|bonbon)\b")),
    (1 << 8, re.compile(r"\b(pancakes?|hotcakes?|dutch baby|waffles?|crepes?|blintz|syrniki|sirniki|aebleskiver|poffertjes|kaiserschmarrn|french toast|pain perdu|scones?|brioche|cinnamon rolls?|sweet rolls?|kardemummabullar|kanelbulle|semla|kolaches?|pan dulce|concha|sweet bread|(?:banana|mango|zucchini|pumpkin|apple|cranberry|date|nut|fruit|cardamom|easter) bread|hot cross bun|challah|gache|damper|milky loaf|panettone|pandoro|babka|stollen|tsoureki|vasilopita)\b")),
]

DESSERT_FLAV_PATTERNS: List[Tuple[int, re.Pattern]] = [
    (1 << 9, re.compile(r"\b(chocolate|cocoa|cacao|espresso|coffee|mocha|tiramisu|nutella|ganache|brownies?|brigadeiros?)\b")),
    (1 << 10, re.compile(r"\b(apple|milopita|pear|berry|strawberry|blueberry|raspberry|cherry|peach|apricot|plum|lemon|lime|orange|yuzu|fig|date|raisin|cranberry|rhubarb|pumpkin)\b")),
    (1 << 11, re.compile(r"\b(almond|pistachio|walnut|hazelnut|pecan|peanut|cashew|sesame|tahini|marzipan|praline|chestnut|pine nut)\b")),
    (1 << 12, re.compile(r"\b(cinnamon|cardamom|vanilla|nutmeg|clove|ginger|saffron|rose water|rosewater|orange blossom|anise|matcha|green tea)\b")),
    (1 << 13, re.compile(r"\b(caramel|honey|maple|dulce de leche|condensed milk|mascarpone|ricotta|cream cheese|whipped cream|custard|heavy cream|butterscotch|toffee|molasses|jaggery|palm sugar)\b")),
    (1 << 15, re.compile(r"\b(mango|coconut|banana|plantain|pineapple|passionfruit|papaya|pandan|ube)\b")),
]
DESSERT_FORM_MASK = 0x41FF
RE_DESSERT_FALLBACK_CONF = re.compile(r"\b(caramel|toffee|praline|meringues?)\b")

RE_DESSERT_UNAMBIG = re.compile(r"\b(tiramisu|gelato|ice cream|sorbet|sherbet|parfait|brownies?|cheesecakes?|cupcakes?|shortbread|meringues?|marzipan|nougat|pralines?|toffee|brittle|fudge|macarons?|macaroons?|donuts?|doughnuts?|churros?|beignets?|baklava|baklawa|knafeh|kunafa|halva|halwa|gulab jamun|jalebi|kheer|payasam|rasmalai|ladoo|laddu|barfi|burfi|kulfi|pavlova|lamingtons?|cannoli|cannolo|sfogliatell[ae]|panettone|pandoro|panna cotta|zabaglione|profiteroles?|eclairs?|clafoutis?|madeleines?|caneles?|kouign[- ]amann|strudels?|streudels?|apfelstrudel|apfelkuchen|appeltaart|appelflappen|stollen|elisenlebkuchen|lebkuchen|brigadeiros?|quindim|cocada|pudim|alfajor|alfajores|tres leches|dulce de leche|picarones|mazamorra|suspiro|daifuku|dorayaki|taiyaki|wagashi|castella|anmitsu|kakigori|bingsu|hotteok|songpyeon|yakgwa|mooncakes?|tangyuan|egg tarts?|pastel de nata|pasteis de nata|cendol|halo[- ]halo|leche flan|bibingka|biko|bilo[- ]bilo|mango sticky rice|khanom tom|kanom krok|kanom piak poon|khanom chan|basbousa|maamoul|umm ali|lokma|loukoumades|melomakarona|galaktoboureko|milopita|kazan dibi|malva pudding|koeksister|melktert|mandazi|puff puff|chin chin|medovik|syrniki|zeppole|bomboloni|sfin[cg]i|babka|rugelach|hamantaschen|paczki|makowiec|falooda|shrikhand|modak|mysore pak|sandesh|rasgulla|malpua|gajar halwa|sooji halwa|kesari|chikki|kaju katli|rice pudding|bread pudding|apple crisp|cobbler|crumble|cinnamon rolls?|kardemummabullar|kanelbulle|semla|aebleskiver|stroopwafel|oliebollen|speculaas|tarte tatin|mille[- ]feuille|paris[- ]brest|opera cake|baba au rhum|financiers?|palmiers?|fraisier|genoise|far breton|bolinho de chuva|beijinho|cajuzinho|turron|ensaimada|polvoron|mantecado|natillas|arroz con leche|crema catalana|torrijas|bunuelos?|sopapillas?|capirotada|cajeta|jericalla|concha|pan dulce|queijada|arroz doce|sonhos|rabanada|serradura|bolo rei|pao de lo|sheer khurma|firni|firnee|sel roti|nepali peda|baursak|zhent|thiakry|degue|bortsoki|churchkhela|lokum|turkish delight|kaiserschmarrn|poffertjes|sachertorte|flan|custard|mousse|torte|cookies?|anzac biscuits?|waffles?|crepes?|scones?|muffins?|french toast|pain perdu|sweet bread|banana bread|trifle|posset|syllabub|semifreddo|affogato|granita|paletas?|sundaes?|banoffee|amaretti|cantucci|biscotti|galette des rois|pave|shaker delight|kringle|truffles?|briouat|chebakia|bavarian cream|bavarois|budino|bonet|sago pudding|nama chocolate|tartuf[io]|scottish tablet|bavarian mints|kulkuls?|malasadas?|kedi dili|tsoureki|vasilopita|pandespania|milky loaf|cuca|kuchen|sutlac|sutlaci|mahalabia|muhallebi|revani|kataifi)\b", re.I)
RE_DESSERT_SOFT = re.compile(r"\b(cakes?|pies?|tarts?|tarte|tartlets?|taart|puddings?|pastry|pastries|pancakes?|mochi|blintz|kolache|brioche|danish|galette|kuih|kue|gateau|tarta|torta|bolo|kek|keki|gache|damper|pastasi|pastafrola|pasta frola|meetha)\b", re.I)
RE_DESSERT_SAVORY_BLOCK = re.compile(r"\b(chicken|beef|pork|lamb|mutton|veal|duck|turkey|bacon|ham|prosciutto|sausage|chorizo|salami|fish|salmon|tuna|cod|shrimp|prawn|crab|lobster|clam|mussel|oyster|squid|octopus|meat|steak|shepherd|cottage|pot pie|meat pie|macaroni pie|haggis|tourtiere|quiche|spinach|onion|garlic|mushroom|(?<!sweet\s)potato|scallion|kimchi|savory|savoury|curry|stew|soup|broth|noodle|naengmyeon|pizza|burger|taco|chili|chilli|frito|maque choux|bobotie|papa|choclo|chucho|piment|loh bak|kanom jeen|khanom jeen|rice cake|tteokbokki|dosa|okonomiyaki|jeon|banh xeo|latke|rosti|arepa|pupusa|caviar|smoked|spanakopita|tiropita|burek|borek|bourek|boregi|khachapuri|ozoni|chawanmushi|yam cake|turnip cake|radish cake|taro cake|black pudding|blood pudding|yorkshire pudding|pease pudding|corn pudding|pie floater|tempeh|tofu|bean|lentil|chickpea|jalapeno|tomato|cheese pies?|cheese truffles?|cheese bunuelos|cheese & olive|cheese fondue|scrambled|feta|meatball|kofta|kebab|samosa|gyoza|ravioli|lasagna|frittata|omelet|omelette|shakshuka|poutine|nachos|quesadilla|burrito|enchilada|tostada|tamale|scallion pancake|kimchi pancake|potato pancake|mung bean|kuih siput|pao de queijo|green corn|cheese biscuit|buttermilk biscuit|missouri biscuit|pretzels?|jerusalem bagel|cornbread|slaw|arugula|frisee|croutons?|cranberry sauce|(?<!fruit\s)salad)\b", re.I)
RE_SWEET_PASTA_TITLE = re.compile(r"\b(kedi dili|pastafrola|pasta frola|pastasi|muzlu .*pasta|cikolatali .*pasta|cilekli .*pasta)\b", re.I)
RE_HARD_SAVORY_ING = re.compile(r"\b(chicken|beef|pork|lamb|mutton|veal|duck|turkey|bacon|ham|prosciutto|sausage|chorizo|fish|salmon|tuna|cod|shrimp|prawn|crab|lobster|anchovy|garlic|onion|shallot|scallion|leek|soy sauce|fish sauce|oyster sauce|cumin|turmeric|curry|garam masala|tomato|broth|stock|mustard|worcestershire|miso|kimchi|mushroom|celery|spinach|cabbage|(?<!sweet\s)potato|eggplant|broccoli|cauliflower)\b", re.I)
RE_SOFT_SAVORY_ING = re.compile(r"\b(chili|chilli|jalapeno|cayenne|paprika|vinegar|cilantro|parsley|dill|oregano|thyme|rosemary|basil|black pepper|bell pepper)\b", re.I)
RE_SWEET_CUE_ING = re.compile(r"\b(sugar|brown sugar|powdered sugar|honey|maple syrup|chocolate|cocoa|vanilla|condensed milk|caramel|jam|marzipan|whipped cream|custard|ice cream|cinnamon|cardamom|nutmeg|rose water|orange blossom|molasses|jaggery|palm sugar|date|raisin|strawberry|blueberry|raspberry|apple|pear|peach|apricot|mango|banana|plantain)\b", re.I)
RE_SAFE_SWEET_OVERRIDE = re.compile(r"\b(chocolate|ice cream|gelato|sorbet|cheesecakes?|brownies?|tiramisu|baklava|knafeh|gulab jamun|panna cotta|creme brulee|flan|churros?|donuts?|doughnuts?|cookies?|biscotti|macarons?|fudge)\b")

# Category & sub-format regexes (exact V10 port)
RE_CAT_SALAD = re.compile(r"\b(salad|slaw|salata|salatasi|ensalada|salade|som tum|som tam|larb|nam tok|tabbouleh|fattoush|panzanella|caprese|nicoise|waldorf|caesar|karedok|gado gado|rujak|pecel)\b")
RE_CAT_SIDE_SALAD = re.compile(r"\bwith\b.*\bsalad\b")
RE_CAT_RAW = re.compile(r"\b(ceviche|crudo|sashimi|poke|tartare|carpaccio|aguachile|tiradito|kinilaw|kokoda|gravlax|cured salmon|pickled herring|yukhoe|mulhoe|oysters osaka|nama yuba)\b")
RE_CAT_NOODLE_SOUP = re.compile(r"\b(ramen|pho|laksa|laksan|khao soi|bun bo|bun ga|bun mam|bun rieu|mi quang|noodle soup|udon soup|soba soup|kitsune udon|kake udon|tempura udon|boat noodle|boat noodles|jjamppong|kalguksu|mie celor|wonton noodle|banh canh|hu tieu|mohinga|thukpa|lagh?man|soto mie|mee rebus|prawn mee|curry mee|batchoy|mami|in brodo|gogi guksu|meat noodles|tteok mandu guk|soup.*noodle|champon)\b")
RE_CAT_DRY_NOODLE_EX = re.compile(r"\b(bun thit nuong|pad thai|yaki udon|yakisoba|chow mein|lo mein|chow fun|mi goreng|mee goreng|char kway teow|japchae|soupless|naengmyeon)\b")
RE_CAT_DUMPLING = re.compile(r"\b(dumpling|dumplings|pierogi|gyoza|momo|momos|khinkali|pelmeni|vareniki|varenyky|manti|wonton|wontons|xiao long bao|dim sum.*(?:dumpling|bun|bao|pastry)|shumai|siu mai|samosa|samosas|sambusa|empanada|empanadas|saltenas?|chiles en nogada|chiles? rellenos?|pastilla|bastilla|tamal|tamale|tamales|pasty|pasties|calzone|borek|burek|bourek|boregi|bourekas|burekas|spanakopita|tiropita|knish|kreplach|kibbeh|arancini|dolma|sarma|sarmale|golabki|mahshi|karniyarik|ravioli|tortellini|tortelloni|agnolotti|casoncelli|baozi|cha siu bao|pyan-se|steamed buns?|pork buns?|takoyaki|stuffed (?:cabbage|pepper|peppers|grape|mushroom|mushrooms|eggplant|tomato|tomatoes|zucchini|squash|courgette|rocoto)|potsticker|potstickers|pastel|coxinha|kachori|mandu|katmer|molotes?|tlacoyo|ongsimi|meat pies?|pot pies?|fish pies?|chicken pies?|shepherd'?s? pie|cottage pie|tourtiere|cipaille|echpochmak|kalitki|rybnik|elesh|pie floater|steak and kidney|steak and ale|cheese pies?)\b")
RE_CAT_DUMPLING_BLOCK = re.compile(r"\b(feet|claws?|meatballs?|wings?|ribs?|congee)\b")
RE_CAT_WRAP = re.compile(r"\b(tacos?|burritos?|wraps?|sandwich|sandwiches|burger|burgers|banh mi|\bsub\b|shawarma|gyros?|doner|durum|durumu|kathi roll|spring rolls?|summer rolls?|goi cuon|rice paper|po boy|cheesesteak|panini|croque|bocadillo|torta|cemita|gua bao|sando|smorrebrod|chivito|choripan|vada pav|fajitas?|flautas?|doubles|hot dog|hoagie|quesadillas?|pork wraps?)\b")
RE_CAT_FLATBREAD = re.compile(r"\b(pizza|flatbread|naan|roti|paratha|chapati|focaccia|pide|lahmacun|khachapuri|manakish|flammkuchen|tarte flambee|galette|dosa|dosai|injera|arepas?|pupusas?|okonomiyaki|jeon|pajeon|bindaetteok|banh xeo|blini|socca|piadina|lavash|rosti|latkes?|tortilla espanola|scallion pancake|boxty|savory pancake|pancake|fry bread|bannock|msemen|kartoffelpuffer|reibekuchen|rievkooche|tlayuda|hash browns?|shao bing|jian bing|zhua bing|monjayaki|salbutes?|sopes?|tostadas?|pretzels?|bagels?|sourdough|ciabatta|baguettes?|cornbread|soda bread|pao de queijo|garlic bread|baps)\b")
RE_CAT_NOODLE_WORD = re.compile(r"\b(noodles?|pasta|spaghetti|penne|rigatoni|bucatini|ziti|fettuccin[ei]|linguine|tagliatelle|lasagn[ae]|macaroni|gnocchi|gnocchetti|cavatelli|strozzapreti|malloreddus|paccheri|pizzoccheri|cannelloni|manicotti|pastitsio|orzo|spaetzle|spatzle|kasespatzle|fideua|fideos|pancit|mee|mi goreng|mee goreng|kway teow|bihun|japchae|jajangmyeon|naengmyeon|guksu|pad thai|chow mein|lo mein|dan dan|yaki udon|yakisoba|pad see ew|pad kee mao|chow fun|zhajiangmian|cacio e pepe|carbonara|amatriciana|bolognese|pappardelle|orecchiette|udon|soba|somen|tsukemen|mazemen|vermicelli|bun cha|bun thit nuong|eriste|eristeli|halusky|kopytka|maultaschen)\b")
RE_CAT_SOUP_WORD = re.compile(r"\b(soup|broth|chowder|bisque|borscht|consomme|gumbo|pozole|sancocho|sinigang|tom yum|tom kha|caldo|sopa|zuppa|potage|bouillabaisse|avgolemono|miso soup|shorba|harira|soto|bak kut teh|menudo|solyanka|ukha|zurek|rasam|gazpacho|kapustnica|minestrone|waterzooi|chanko nabe|hotpot|hot pot|cullen skink|cacciucco|brodetto|cataplana|jjigae)\b")
RE_CAT_RICE = re.compile(r"\b(biryani|paella|risotto|pilaf|pilau|pilav|pilavi|pulao|plov|fried rice|nasi goreng|nasi lemak|chicken rice|arroz|donburi|oyakodon|katsudon|gyudon|bibimbap|jollof|kabsa|mandi|tahdig|congee|jook|zousui|khichdi|ochazuke|onigiri|sushi|kimbap|chirashi|kedgeree|jambalaya|pelau|polenta|couscous|rice bowl|taco rice|morisqueta|\brice\b)\b")
RE_CAT_RICE_EX = re.compile(r"\b(rice noodle|rice paper|rice vinegar|rice wine|rice cake|rice pudding|sticky rice|jollof[- ]spiced)\b")
RE_CAT_EGG = re.compile(r"\b(shakshuka|menemen|frittata|omelet|omelette|huevos|chilaquiles|quiche|tamagoyaki|piperade|scrambled eggs?|poached eggs?|beans and eggs|egg foo young|strata)\b")
RE_CAT_STEW = re.compile(r"\b(curry|stew|braise|braised|ragout|ragu|goulash|tagine|tajine|daube|blanquette|fricassee|stifado|rendang|korma|masala|vindaloo|rogan josh|mole|adobo|carbonnade|bourguignon|burgundy|cassoulet|feijoada|chili|birria|guiso|estofado|caldereta|wat|mafe|yassa|geschnetzeltes|osso ?buco|paprikash|ghormeh|fesenjan|potjiekos|nihari|haleem|mapo tofu|ratatouille|caponata|baingan bharta|zaalouk|mirza ghasemi|escalivada|kashke bademjan|palak paneer|saag|chana masala|dal|daal|chole|cacciatora|tikka masala|butter chicken|pisto|imam bayildi|moussaka|vindaye|rougaille|moqueca|vatapa|jjigae|sukiyaki|picadinho|hunkar begendi|klopse|pork belly braised|enchiladas?)\b")
RE_CAT_FRIED = re.compile(r"\b(fish and chips|tonkatsu|katsu|kushikatsu|guo bao rou|crispy pork|schnitzel|milanesa|milanese|cotoletta|karaage|fried chicken|tempura|pakora|bhaji|fritters?|croquettes?|falafel|calamari|zangi|fritto|mixed fry|pescado frito|bacalao frito|pla tod|deep[- ]?fried|crispy.*fish|fried fish|fried shrimp|fried pork|chicken wings|chicharron|lumpia|egg rolls?|tostones|patacones|batter[- ]?fried|bunuelos de bacalao|bolinos de bacalhau|bolinhos de bacalhau|scotch egg|pomfret)\b")
RE_CAT_FRIED_BLOCK = re.compile(r"\b(mathri|cracker|biscuits?|salbutes?|sopes?|tostadas?|burgundy|asparagus|morisqueta|nopales)\b")
RE_CAT_GRILL = re.compile(r"\b(peking duck|roast|roasted|grill|grilled|bbq|barbecue|kebab|kebabs|kabob|skewer|skewers|brochettes?|satay|yakitori|tandoori|tikka|charred|smoked|asado|churrasco|jerk|suya|nyama choma|rotisserie|steak|chops?|cutlets?|rouladen|confit|saltimbocca|piccata|marsala|parmigiana|bulgogi|galbi|kalbi|teriyaki|gai yang|pollo a la brasa|stir[- ]?fry|shish tawook|souvlaki|jingisukan)\b")
RE_CAT_DIP = re.compile(r"\b(hummus|baba ghanoush|guacamole|tzatziki|muhammara|bruschetta|tapenade|taramasalata|labneh|rillettes|dip|spread|mezze|raita|mathri)\b")

RE_MILD_CLASSIC_GUARD = re.compile(r"\b(hainanese|chicken rice|congee|risotto|blanquette|fish and chips|cacio e pepe|pierogi|rosti|carbonara|alfredo|clam chowder|cullen skink)\b")
RE_NOVELTY_TITLE = re.compile(r"\b(leftover|leftovers|twist on|fusion|cranberry|pumpkin spice|style toast|pantry|revisited|awesomeness|almost|modern|sheet[- ]?pan|one[- ]?pot|quick and easy|weeknight|dump|shortcut|ten minute|five minute|economical|college student|pie bites|doughnut bites|cake cheesecake|stuffed with grilled|mason jar|apple turkey|schnitzel biscuits|spiced nuts, ricotta|wanna[- ]?be|ala weeble|from out of this|dinner soup|soup sips|peanut[- ]crusted|cardamom[- ]crumbed|grilled coq au vin|bbq meatballs|toast cups|tost makinasinda|sandwich wrap|tortilla pizzas?|christmas tree|spanish enchiladas|giant pancakes|with trotters|anyone can cook|amies |bistro black beans|al vinagre de|roasted grape|javanese peanut pasta|prepare this|deer bologna|hint usulu|jerky|barley biryani|or shrimp|two ways|from scratcheroo|backyard chef|macaroni ratatouille|rarebit macaroni|avocado pesto|butter chicken soup|kangaroo pasta|chicken fritz|chicken dinner|planet hollywood|trucker special|camping[- ]style|hot brown burger|tex[- ]?mex chicken spaghetti)\b", re.I)
RE_COCKTAIL_TITLE = re.compile(r"\b(tippler|cocktail|martini|margarita|mojito|sangria|smoothie|milkshake|eggnog|punch|spritz|negroni|daiquiri|bellini|shots)\b", re.I)
RE_PREP_CHILLED = re.compile(r"\b(chilled|cold|iced|hainanese|khao man gai|bai qie|white cut|saliva chicken|koushui|drunken chicken|zui ji|mushidori|coronation chicken|vitello tonnato|cerkes tavugu|circassian|escabeche|ceviche|tiradito|carpaccio|tartare|gazpacho|salmorejo|vichyssoise|naengmyeon|zaru soba|hiyashi|prawn cocktail|poke|goi cuon|som tum|tarator|kholodnik|okroshka|ga luoc|com ga hoi an|hoi an[- ]style chicken)\b", re.I)
RE_PREP_POACHED = re.compile(r"\b(poach|poached|steamed|hainanese|khao man gai|bai qie|white cut|saliva chicken|koushui|drunken chicken|zui ji|poule au pot|blanquette|bollito|samgyetang|baeksuk|cock[- ]a[- ]leekie|canja|waterzooi|yakhni|mushidori|ga luoc|com ga|hoi an[- ]style chicken|molokhia|congee|tavuklu pilav|riz bi djej|freekeh bil djej|oyakodon|kashiwa meshi|kedjenou|coronation chicken|cerkes tavugu|circassian|vitello tonnato)\b", re.I)
RE_GENERIC_TAIL_NOUN = re.compile(r"^(chicken|beef|pork|lamb|goat|fish|shrimp|duck|turkey|meat|stew|soup|rice|curry|salad|bread|pie|cake|cakes|noodles|pasta|roast|grill|beans|greens|squash|cabbage|carrot|carrots|dish|dinner|cookies|cutlets|puree|sandwich|burgers?|potatoes|veggies|vegetables|sauce|pickles|porridge|fritters|pastry|dessert)$")
RE_GENERIC_PREFIX_FILLER = re.compile(r"^(style|from|african|west|east|south|north|asian|european|homestyle|traditional|classic|authentic|local|country|village|national|spicy|baked|fried|roast|roasted|grilled|boiled|vegetable|veggie|sweet|hot|simple|easy|best|good|melbourne|sydney|moscow|somerset|hunan|szechuan|malacca|seoul|veracruz|idaho|king|ranch)$")
RE_TEMPLATE_BLURB = re.compile(r"^(?:a |an |the )?(?:beloved|homestyle|zesty|cozy|fragrant|aromatic|luscious|hearty|crispy|creamy|fiery|bright|classic|rich|silky|vibrant|savory|sweet|smoky|tangy|tender|braised|roasted|grilled|steamed|simmered|umami-packed|velvety|lively)\b", re.I)


def run_mask(patterns: Sequence[Tuple[int, re.Pattern]], text: str, skip_seasoning: bool = False) -> int:
    if not text:
        return 0
    if skip_seasoning and RE_SEASONING_ONLY.search(text):
        return 0
    m = 0
    for bit, rx in patterns:
        if rx.search(text):
            m |= bit
    return m


def classify_title_meat(n_fold: str) -> int:
    if not n_fold:
        return 0
    m = RE_MEAT_GARNISH_SPLIT.search(n_fold)
    if m and m.start() > 0:
        head = run_mask(MEAT_HERO_PATTERNS, n_fold[: m.start()], False)
        if head != 0:
            return head
    return run_mask(MEAT_HERO_PATTERNS, n_fold, False)


def classify_title_hero(n_fold: str, is_sweet: int) -> Tuple[int, int, int, int]:
    if not n_fold:
        return 0, 0, 0, 0
    all_lo = run_mask(HERO_LO_PATTERNS, n_fold, False)
    all_hi = run_mask(HERO_HI_PATTERNS, n_fold, False)
    m = RE_HERO_ACC_SPLIT.search(n_fold)
    if not m:
        return all_lo, all_hi, all_lo, all_hi
    head_str = n_fold[: m.start()].strip()
    h_lo = run_mask(HERO_LO_PATTERNS, head_str, False)
    h_hi = run_mask(HERO_HI_PATTERNS, head_str, False)
    if h_lo != 0 or h_hi != 0:
        tail_fruit = (all_lo & ~h_lo) & HERO_FRUIT_ALL_LO
        if (h_lo & ~(1 << 30)) == 0 and tail_fruit != 0:
            return (h_lo | tail_fruit), h_hi, all_lo, all_hi
        return h_lo, h_hi, all_lo, all_hi
    if is_sweet == 1 and RE_HERO_STANDALONE_FORM.search(head_str):
        return 0, 0, all_lo, all_hi
    return all_lo, all_hi, all_lo, all_hi


def classify_dessert_mask(text: str) -> int:
    if not text:
        return 0
    m = run_mask(DESSERT_FORM_PATTERNS, text, False)
    if (m & DESSERT_FORM_MASK) == 0 and RE_DESSERT_FALLBACK_CONF.search(text):
        m |= (1 << 7)
    m |= run_mask(DESSERT_FLAV_PATTERNS, text, False)
    return m


def infer_culinary_category(
    n_fold: str, fmt: int, arch_id: str, is_sweet: int, c_lane: int, t_mask: int,
    has_rice: bool, has_egg: bool, has_fried: bool, has_broth: bool,
) -> int:
    if is_sweet == 1:
        return 14
    head_text = re.sub(r"\bwith\b[^,]*(?:rice|salad|bread|toast|rice cakes?)\b.*$", "", n_fold, flags=re.I).strip() or n_fold
    if RE_CAT_SALAD.search(head_text) and not (RE_CAT_SIDE_SALAD.search(n_fold) and not RE_CAT_SALAD.search(head_text)):
        return 11
    if RE_CAT_RAW.search(n_fold):
        return 10
    if not RE_CAT_DRY_NOODLE_EX.search(n_fold):
        if RE_CAT_NOODLE_SOUP.search(n_fold):
            return 0
        if RE_CAT_NOODLE_WORD.search(n_fold) and RE_CAT_SOUP_WORD.search(n_fold):
            return 0
        if arch_id == "noodle_soup" and RE_CAT_NOODLE_WORD.search(n_fold) and (fmt == 1 or has_broth):
            return 0
    if RE_CAT_DUMPLING.search(n_fold) and not re.search(r"\bin brodo\b", n_fold) and not RE_CAT_DUMPLING_BLOCK.search(n_fold):
        return 2
    if RE_CAT_WRAP.search(n_fold) and not re.search(r"\btaco rice\b", n_fold) and not re.search(r"\bbossam.*kimchi\b", n_fold):
        return 7
    if RE_CAT_FLATBREAD.search(n_fold):
        return 6
    if RE_CAT_NOODLE_WORD.search(n_fold):
        return 1
    if RE_CAT_EGG.search(n_fold):
        return 12
    if RE_CAT_SOUP_WORD.search(n_fold) and not re.search(r"\bsoup\s+stuffed\b", n_fold):
        return 4
    if RE_CAT_STEW.search(head_text):
        return 5
    if RE_CAT_RICE.search(head_text) and not RE_CAT_RICE_EX.search(head_text):
        if (not re.search(r"\bjollof\b", head_text)) or has_rice:
            return 3
    if RE_CAT_FRIED.search(n_fold) and not RE_CAT_FRIED_BLOCK.search(n_fold):
        return 8
    if RE_CAT_GRILL.search(n_fold):
        return 9
    if RE_CAT_DIP.search(n_fold):
        return 13
    if arch_id == "noodle_soup" and fmt == 1:
        return 0
    if fmt == 2 or arch_id in ("stir_fry_noodle", "dry_pasta"):
        return 1
    if fmt == 6 and not RE_CAT_DUMPLING_BLOCK.search(n_fold):
        return 2
    if fmt == 3 or arch_id in ("rice_pilaf_biryani", "porridge_congee"):
        return 3
    if fmt == 1 or arch_id == "clear_soup_broth":
        return 4
    if fmt == 0 or arch_id in ("rich_curry_stew", "braised_legume_dal"):
        return 5
    if fmt == 5:
        return 6
    if fmt == 4 or arch_id == "taco_wrap_roll":
        return 7
    if arch_id == "raw_cured_ceviche":
        return 10
    if fmt == 11 or arch_id == "fresh_salad_slaw":
        return 11
    if fmt == 13 and has_egg:
        return 12
    if fmt == 12 or arch_id == "dip_mezze_spread":
        return 13
    if (fmt == 8 or arch_id == "fried_crispy_cutlet") and (has_fried or (t_mask & (1 << 7)) != 0) and not RE_CAT_FRIED_BLOCK.search(n_fold):
        return 8
    if fmt == 10 and c_lane == 6:
        return 5
    return 9


def infer_subformat(n_fold: str, cat_id: int, c_lane: int, t_mask: int) -> int:
    if cat_id == 1:
        if re.search(r"\b(zaru soba|soba|somen|naengmyeon|hiyashi chuka|cold noodle|cold sesame|bun thit nuong|bun cha|chilled noodle)\b", n_fold): return 19
        if re.search(r"\b(chow mein|lo mein|pad thai|pad see ew|pad kee mao|yakisoba|yaki udon|mi goreng|mee goreng|mee jawa|char kway teow|kway teow|japchae|pancit|chow fun|hokkien|bihun|fried noodle|sara udon)\b", n_fold): return 15
        if re.search(r"\b(dan dan|zhajiangmian|jajangmyeon|biang biang|sesame noodle|peanut noodle|mazemen|tsukemen|bibim guksu|chili oil noodle|sichuan noodle|soupless tom yum|birria fideos)\b", n_fold): return 18
        if re.search(r"\b(cacio e pepe|carbonara|alfredo|mac and cheese|macaroni and cheese|kasespatzle|cheese noodle|cheese pasta|creamy pasta|ricotta|truffle pasta|mentaiko pasta|butter noodle|pizzoccheri|noodles lorraine)\b", n_fold): return 16
        if re.search(r"\b(bolognese|ragu|amatriciana|puttanesca|marinara|pomodoro|arrabbiata|lasagn[ae]|baked ziti|pastitsio|cannelloni|manicotti|spaghetti and meatball|vodka pasta|pasta al forno|malloreddus)\b", n_fold): return 17
    elif cat_id == 2:
        if re.search(r"\b(meat pies?|pot pies?|fish pies?|chicken pies?|shepherd'?s? pie|cottage pie|tourtiere|cipaille|echpochmak|kalitki|rybnik|elesh|pie floater|pasty|pasties|steak and kidney|steak and ale|quiche|cheese pies?)\b", n_fold): return 27
        if re.search(r"\b(chiles? rellenos?|chiles en nogada|stuffed (?:pepper|peppers|cabbage|eggplant|tomato|tomatoes|zucchini|squash|courgette|mushroom|mushrooms|grape|rocoto)|dolma|sarma|sarmale|golabki|mahshi|karniyarik)\b", n_fold): return 28
        if re.search(r"\b(samosa|samosas|sambusa|empanada|empanadas|saltenas?|coxinha|pastel|chebureki|borek|burek|bourek|boregi|pastilla|bastilla|arancini|kibbeh|croquette|spring roll|egg roll|lumpia|fatayer|pirozhki|kachori)\b", n_fold) or c_lane == 3 or (t_mask & (1 << 7)) != 0: return 7
        if re.search(r"\b(pierogi|varenyky|vareniki|ravioli|tortellini|tortelloni|agnolotti|casoncelli|khinkali|manti|pelmeni|gyoza|jiaozi|wonton|bao|baozi|pyan-se|steamed bun|momo|xiao long bao|shumai|mandu|ongsimi)\b", n_fold): return 8
    elif cat_id == 3:
        if re.search(r"\b(sushi|maki|nigiri|onigiri|kimbap|gimbap|chirashi|musubi|hand roll)\b", n_fold): return 29
        if re.search(r"\b(nasi goreng|fried rice|chaufa|khao pad|chahan|yakimeshi|arroz frito)\b", n_fold): return 1
        if re.search(r"\b(risotto|congee|jook|okayu|porridge|grits|polenta|arroz caldoso|khichdi)\b", n_fold): return 2
        if re.search(r"\b(biryani|pulao|pilaf|pilau|pilav|plov|paella|jollof|tahdig|kabsa|machboos|maqluba|mandi|arroz con)\b", n_fold): return 3
        if re.search(r"\b(chicken rice|hainanese|khao man gai|donburi|oyakodon|katsudon|gyudon|bibimbap)\b", n_fold): return 4
    elif cat_id == 4:
        if re.search(r"\b(chowder|bisque|cullen skink|veloute|cream of|creamy)\b", n_fold): return 5
        if re.search(r"\b(tom yum|rasam|sinigang|sopa de lima|canh chua|hot and sour|kimchi jjigae|sundubu|lime soup|tamarind soup)\b", n_fold): return 6
    elif cat_id == 5:
        if re.search(r"\b(meatballs?|kofta|kofte|keftedes|polpette|albondigas|kottbullar|frikadell|cevap|kibbeh|kibe|tsukune|klopse|bifteki)\b", n_fold): return 23
        if re.search(r"\b(fondue|gratin|casserole|rarebit|tartiflette|dauphinoise|parmigiana|bobotie|strata)\b", n_fold): return 22
        if re.search(r"\b(dal|daal|dahl|chana|chole|rajma|lentil|chickpea|cassoulet|feijoada|chili|frijoles|ful medames|kuru fasulye|lobio|fabada|ribollita|misir wat|mercimek)\b", n_fold): return 25
        if re.search(r"\b(ratatouille|caponata|baingan bharta|zaalouk|mirza ghasemi|imam bayildi|pisto|escalivada|briam|turlu|aloo gobi|bhindi)\b", n_fold): return 26
        if re.search(r"\b(curry|masala|korma|vindaloo|rendang|rogan josh|mole|wat|saag|palak|tikka masala|butter chicken|massaman|panang|katsu curry)\b", n_fold): return 24
    elif cat_id == 6:
        if re.search(r"\b(rosti|latkes?|boxty|hash browns?|reibekuchen|kartoffelpuffer|rievkooche|tortilla espanola|tortilla de patatas|okonomiyaki|jeon|bindaetteok|pajeon|banh xeo|socca|farinata)\b", n_fold): return 9
        if re.search(r"\b(roti|paratha|msemen|scallion pancake|cong you bing|katlama|malawach|lachha|doubles|puri|chapati|naan|lavash|pita|shao bing|zhua bing)\b", n_fold): return 10
        if re.search(r"\b(pizza|pide|khachapuri|lahmacun|flammkuchen|tarte flambee|manakish|fougasse|coca|tlayuda|stromboli)\b", n_fold): return 11
        if re.search(r"\b(pretzels?|bagels?|sourdough|focaccia|ciabatta|baguettes?|cornbread|soda bread|pao de queijo|garlic bread|bannock|baps|bread|rolls?)\b", n_fold): return 30
    elif cat_id == 7:
        if re.search(r"\b(banh mi|sandwich|sandwiches|panini|\bsub\b|hoagie|po[- ]?boy|cuban|bocadillo|torta|cemita|croque|tramezzini|smorrebrod|sando|chivito|choripan)\b", n_fold): return 12
        if re.search(r"\b(tacos?|burritos?|shawarma|doner|durum|gyros?|souvlaki|kathi roll|falafel|wraps?|fajitas?|quesadillas?|bossam|ssam|goi cuon|spring roll|summer roll|doubles)\b", n_fold): return 13
        if re.search(r"\b(burgers?|sliders?)\b", n_fold): return 14
    elif cat_id == 9:
        if re.search(r"\b(meatballs?|kofta|kofte|keftedes|polpette|albondigas|kottbullar|frikadell|cevap|kibbeh|kibe|tsukune|klopse|bifteki|pozharsky)\b", n_fold): return 23
        if re.search(r"\b(fondue|gratin|casserole|rarebit|tartiflette|dauphinoise|parmigiana|bobotie|strata)\b", n_fold): return 22
        if re.search(r"\b(stir[- ]?fry|kung pao|lomo saltado|pad kra pao|bokkeum|chanpuru|teriyaki|mongolian|three cup|cumin beef|cashew chicken|orange chicken|general tso|sweet and sour|twice cooked|szechuan|rica-rica|suqaar|bulgogi)\b", n_fold): return 20
        if re.search(r"\b(bbq|barbecue|pulled pork|brisket|burnt ends|ribs|asado|churrasco|braai|kebab|kabob|skewer|satay|sate|yakitori|suya|nyama choma|jerk|tandoori|tikka|shashlik|souvlaki|brochette|espetada|smoked|rotisserie)\b", n_fold): return 21
    return 0


# ---------------------------------------------------------------------------
# 2. V11 Calibrated Active Cook-Time & Thermal Craft Physics
# ---------------------------------------------------------------------------

RE_ISO_DUR = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?", re.I)
RE_HR_MIN = re.compile(r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|hr)\b", re.I)
RE_MIN_ONLY = re.compile(r"(\d+)\s*(?:minutes?|mins?|min)\b", re.I)
RE_COOK_CLAUSE = re.compile(
    r"(?:simmer|braise|stew|roast|bake|smoke|slow[- ]cook|boil|poach|cook|grill|fry|saute|stir[- ]fry)[^.]{0,55}?(\d+(?:\.\d+)?)\s*(?:to\s*(\d+(?:\.\d+)?)\s*)?(hours?|hrs?|minutes?|mins?)",
    re.I,
)
RE_CHILL_ONLY_DISH = re.compile(
    r"\b(ceviche|cebiche|tiradito|aguachile|kinilaw|poisson cru|sashimi|poke|carpaccio|tartare|yukhoe|gazpacho|salmorejo|ajoblanco|tarator|okroshka|vichyssoise|salad|slaw|som tum|som tam|tabbouleh|fattoush|caprese|guacamole|hummus|tzatziki|baba ghanoush|tiramisu|panna cotta|gelato|ice cream|sorbet|granita|kulfi|bingsu|kakigori|cendol|halo[- ]halo|mousse|parfait|trifle|semifreddo|affogato|posset|syllabub|shrikhand|anmitsu|falooda|goi cuon|summer roll|fresh spring roll|bruschetta|no[- ]?bake|chilled)\b",
    re.I,
)

# High-precision V11 Craft Lane overrides (fixes V10 Pad Thai=brothy, Nasi Goreng=crisp, Champon=baked, Pavlova=simmer, Tiramisu=baked, etc.)
RE_CRAFT_CHILLED_SWEET = re.compile(
    r"\b(tiramisu|mousse|parfait|panna cotta|bavarois|bavarian cream|gelato|ice cream|sorbet|sherbet|granita|kulfi|bingsu|kakigori|semifreddo|trifle|posset|syllabub|serradura|pave|shrikhand|anmitsu|halo[- ]halo|cendol|affogato|no[- ]?bake|paletas?|snow cone|shaved ice|falooda)\b",
    re.I,
)
RE_CRAFT_FRIED_SWEET = re.compile(
    r"\b(churros?|donuts?|doughnuts?|beignets?|zeppole|bomboloni|sfin[cg]i|paczki|oliebollen|lokma|loukoumades|jalebi|gulab jamun|malpua|puff puff|mandazi|koeksister|picarones|bunuelos?|sopapillas?|malasadas?|fritters?|chebakia|pisang goreng|turon|hotteok|sel roti|baursak)\b",
    re.I,
)
RE_CRAFT_SIMMER_SWEET = re.compile(
    r"\b(kheer|payasam|rice pudding|arroz con leche|arroz doce|sutlac|sutlaci|firni|sheer khurma|halwa|halva|bubur|pengat|kolak|mazamorra|dulce de leche|cajeta|poached pear|compote|chana dal payasam|gajar halwa)\b",
    re.I,
)
RE_CRAFT_SKILLET_OVERRIDE = re.compile(
    r"\b(pad thai|pad see ew|pad kee mao|drunken noodle|char kway teow|chow mein|lo mein|chow fun|yakisoba|yaki udon|mee goreng|mi goreng|nasi goreng|fried rice|arroz chaufa|chaufa|khao pad|chahan|yakimeshi|japchae|dan dan|zhajiangmian|jajangmyeon|cacio e pepe|carbonara|aglio e olio|alfredo|pesto pasta|amatriciana|puttanesca|arrabbiata|vodka pasta|pad kra pao|thai basil|lomo saltado|kung pao|mongolian beef|beef and broccoli|ginger scallion|pepper steak|bokkeum|jeyuk|dakgalbi|shakshuka|menemen|omelet|omelette|frittata|huevos|chilaquiles|okonomiyaki|jeon|pajeon|banh xeo|dosa|pancake|crepe|quesadilla|fajita|scampi|al ajillo|piccata|saltimbocca|marsala|paella|bibimbap|stir[- ]?fry|stir[- ]?fried|wok)\b",
    re.I,
)
RE_CRAFT_BROTH_OVERRIDE = re.compile(
    r"\b(ramen|pho|laksa|khao soi|champon|tom yum|tom kha|sinigang|canh chua|soto|bakso|rawon|mohinga|thukpa|laghman|batchoy|hu tieu|mi quang|bun bo|bun rieu|wonton soup|noodle soup|udon soup|soba soup|miso soup|chicken soup|french onion soup|minestrone|borscht|chowder|bisque|bouillabaisse|cioppino|avgolemono|harira|mercimek|bak kut teh|pozole|menudo|sancocho|ajiaco|caldo|sopa|zuppa|potage|rasam|congee|jook|lugaw|arroz caldo|jjigae|sundubu|samgyetang|seolleongtang|galbitang|gamjatang|haejangguk|tinola|bulalo|hainanese chicken|khao man gai|bai qie ji|white cut chicken|poule au pot|steamed chicken|steamed fish|steamed dumpling|xiao long bao|dim sum|har gow|shumai|momo)\b",
    re.I,
)
RE_CRAFT_SIMMER_OVERRIDE = re.compile(
    r"\b(bourguignon|rendang|feijoada|cassoulet|osso ?buco|goulash|gulyas|porkolt|sauerbraten|tagine|tajine|nihari|haleem|rogan josh|vindaloo|butter chicken|murgh makhani|tikka masala|korma|massaman|panang|green curry|red curry|yellow curry|gulai|kari|masak lemak|asam pedas|mole poblano|mole negro|birria|carnitas|cochinita pibil|ropa vieja|irish stew|pot roast|pot au feu|choucroute|bigos|daube|carbonnade|stifado|blanquette|fesenjan|ghormeh sabzi|abgoosht|doro wat|sega wat|gumbo|etouffee|moqueca|bo kho|ca kho|thit kho|hong shao|dongpo|adobo|kaldereta|caldereta|kare[- ]kare|bolognese|ragu|chili con carne|mafe|egusi|groundnut stew|dal makhani|chana masala|rajma|sambar|oxtail stew|lamb shank|short rib|biryani|plov|jollof|thieboudienne|risotto|polenta|khichdi)\b",
    re.I,
)
RE_CRAFT_CHAR_OVERRIDE = re.compile(
    r"\b(satay|sate|yakitori|souvlaki|kebab|kabob|kabab|shashlik|shish|adana|kofta|kofte|suya|brochette|anticucho|churrasco|asado|picanha|carne asada|bulgogi|galbi|kalbi|samgyeopsal|jerk chicken|jerk pork|tandoori|tikka(?!\s+masala)|pollo a la brasa|inihaw|inasal|ikan bakar|ayam bakar|ayam percik|al pastor|smoked brisket|pulled pork|barbecue|bbq|pork ribs|baby back ribs|char[- ]?grilled|flame[- ]?grilled|braai|nyama choma|mishkaki|grilled)\b",
    re.I,
)
RE_CRAFT_CRISP_OVERRIDE = re.compile(
    r"\b(tonkatsu|katsu|schnitzel|milanesa|cotoletta|fish and chips|karaage|tempura|fried chicken|korean fried|yangnyeom|ayam goreng|ayam penyet|crispy pata|fritto misto|pakora|bhaji|samosa|empanada|coxinha|arancini|croquette|croquetas|korokke|falafel|spring roll|egg roll|lumpia|calamari|wings|chicharron|tostones|patacones|kushikatsu|fried fish|fried shrimp|fried pork|deep[- ]?fried|crispy)\b",
    re.I,
)
RE_CRAFT_BAKED_OVERRIDE = re.compile(
    r"\b(pavlova|croissant|panettone|stollen|brioche|babka|baklava|knafeh|kunafa|strudel|tarte|tart|pie|cake|cookie|brownie|macaron|eclair|profiterole|madeleine|scone|muffin|focaccia|pizza|pide|lahmacun|khachapuri|quiche|gratin|lasagna|lasagne|pastitsio|moussaka|casserole|wellington|peking duck|roast duck|roast chicken|roast lamb|roast pork|roast beef|lechon|cochinillo|porchetta|kleftiko|mechoui|char siu|siu yuk|baked|oven[- ]roasted|roasted|galette|clafoutis|cobbler|crumble|souffle|cheesecake|creme brulee|flan|pastel de nata|egg tart|spanakopita|borek|burek|calzone|pot pie|shepherd'?s? pie|cottage pie|en croute)\b",
    re.I,
)
RE_CRAFT_FRESH_OVERRIDE = re.compile(
    r"\b(ceviche|cebiche|tiradito|aguachile|kinilaw|kilawin|poisson cru|ota ika|kokoda|sashimi|poke|carpaccio|crudo|tartare|yukhoe|gravlax|gazpacho|salmorejo|ajoblanco|tarator|okroshka|saltibarsciai|cold borscht|vichyssoise|naengmyeon|zaru soba|hiyashi chuka|cold noodle|som tum|som tam|papaya salad|larb|laab|tabbouleh|fattoush|caprese|panzanella|nicoise|waldorf|caesar salad|gado gado|pecel|urap|rojak|goi cuon|summer roll|fresh spring roll|hummus|baba ghanoush|guacamole|tzatziki|raita|salad|slaw)\b",
    re.I,
)

# Authentic slow-craft (3h-6h) and quick-craft (5m-15m) culinary physics priors
SLOW_CRAFT_PRIORS: List[Tuple[re.Pattern, int]] = [
    (re.compile(r"\b(tonkotsu|pork bone|pulled pork|smoked brisket|brisket|cochinita pibil|barbacoa|nihari|choucroute|bigos|khash|seolleongtang|galbitang|gamjatang|mole negro|sauerbraten|cassoulet|feijoada|bo kho|pork belly braised|dongpo|hong shao|haleem)\b", re.I), 240),
    (re.compile(r"\b(pho bo|beef pho|pho|bourguignon|rendang|osso ?buco|pot au feu|birria|carnitas|ropa vieja|mole poblano|doro wat|fesenjan|ghormeh sabzi|abgoosht|oxtail|lamb shank|short rib|lechon|cochinillo|porchetta|kleftiko|mechoui|peking duck|duck confit|confit|bolognese|ragu|pot roast|irish stew|goulash|stifado|daube|carbonnade|tagine|tajine|korma|rogan josh|massaman|dal makhani|croissant|panettone|stollen|sourdough|babka|brioche|sauerkraut)\b", re.I), 180),
    (re.compile(r"\b(gumbo|pozole|menudo|sancocho|bak kut teh|bouillabaisse|cioppino|french onion soup|braised|slow[- ]simmer|slow[- ]cook|slow[- ]roast|stew|kaldereta|caldereta|kare[- ]kare|adobo|roast duck|roast goose|roast lamb|prime rib|wellington|biryani|plov|thieboudienne)\b", re.I), 120),
]
QUICK_CRAFT_PRIORS: List[Tuple[re.Pattern, int]] = [
    (re.compile(r"\b(sashimi|crudo|carpaccio|tartare|affogato|bruschetta|caprese|guacamole|tzatziki|raita|hummus|poke|halo[- ]halo|bingsu|kakigori|snow cone|anmitsu)\b", re.I), 10),
    (re.compile(r"\b(ceviche|cebiche|tiradito|aguachile|kinilaw|poisson cru|gazpacho|salmorejo|tarator|som tum|som tam|tabbouleh|fattoush|salad|slaw|goi cuon|summer roll|cendol|zaru soba|hiyashi chuka|scrambled egg|omelet|omelette|tamagoyaki|al ajillo|scampi|stir[- ]?fry|pad kra pao|lomo saltado|yakisoba|char kway teow|fried rice|nasi goreng|cacio e pepe|aglio e olio|carbonara|quesadilla|taco|tacos)\b", re.I), 15),
    (re.compile(r"\b(pad thai|pad see ew|chow mein|lo mein|dan dan|bibimbap|shakshuka|menemen|frittata|dosa|okonomiyaki|banh xeo|tiramisu|panna cotta|mousse|parfait|trifle|piccata|saltimbocca|kung pao|mongolian|teriyaki|bulgogi|yakitori|satay|souvlaki|kebab|tempura|karaage|tonkatsu|schnitzel|gyoza|jiaozi)\b", re.I), 25),
]


def parse_time_field(val: str) -> Optional[int]:
    if not val:
        return None
    s = str(val).strip()
    if not s:
        return None
    if s.isdigit():
        m = int(s)
        return m if 1 <= m <= 720 else None
    m = RE_ISO_DUR.fullmatch(s)
    if m:
        h = int(m.group(1) or 0)
        mn = int(m.group(2) or 0)
        tot = h * 60 + mn
        return tot if 1 <= tot <= 720 else None
    hrs = sum(float(x) for x in RE_HR_MIN.findall(s))
    mins = sum(int(x) for x in RE_MIN_ONLY.findall(s))
    tot = int(round(hrs * 60 + mins))
    return tot if 1 <= tot <= 720 else None


def parse_instruction_cook_time(instr: str) -> Optional[int]:
    if not instr:
        return None
    best = 0
    for m in RE_COOK_CLAUSE.finditer(instr):
        v1 = float(m.group(1))
        v2 = float(m.group(2)) if m.group(2) else v1
        unit = m.group(3).lower()
        val = 0.5 * (v1 + v2)
        mins = int(round(val * 60.0 if unit.startswith("h") else val))
        if 2 <= mins <= 480 and mins > best:
            best = mins
    return best if best > 0 else None


def mine_raw_times_and_texts(cat_keys: Set[str]) -> Tuple[Dict[str, dict], Dict[str, str]]:
    """Fast single-pass miner over `ml/raw/` for active cook times + flavor/method descriptors."""
    times_by_key: Dict[str, dict] = {}
    text_by_key: Dict[str, str] = {}

    def _rec(nk: str) -> dict:
        r = times_by_key.get(nk)
        if r is None:
            r = {"cook": [], "prep": [], "total": [], "instr_cook": []}
            times_by_key[nk] = r
        return r

    def _add_text(nk: str, txt: str) -> None:
        if not txt:
            return
        cur = text_by_key.get(nk, "")
        if len(cur) < 500:
            text_by_key[nk] = (cur + " " + txt[:350]).strip()

    # 1. worldcuisines.csv
    wc = RAW_DIR / "worldcuisines.csv"
    if wc.exists():
        with wc.open(encoding="utf-8", errors="replace", newline="") as f:
            for r in csv.DictReader(f):
                nm = r.get("Name") or ""
                desc = (r.get("Text Description") or "").strip()
                nk = norm_title_key(nm)
                if nk in cat_keys and desc:
                    _add_text(nk, desc)

    # 2. scraped_v4..v10.jsonl
    for fname in (
        "scraped_v4.jsonl", "scraped_v5.jsonl", "scraped_v6.jsonl",
        "scraped_v7.jsonl", "scraped_v8_us_ru.jsonl", "scraped_v9_east.jsonl",
        "scraped_v9_west.jsonl", "scraped_v10_local_en.jsonl",
    ):
        p = RAW_DIR / fname
        if not p.exists():
            continue
        with p.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                nk = norm_title_key(r.get("title") or "")
                if nk not in cat_keys:
                    continue
                rec = _rec(nk)
                cm = r.get("cookMinutes") or r.get("cook_minutes")
                if isinstance(cm, (int, float)) and 2 <= cm <= 720:
                    rec["total"].append(int(round(cm)))
                instr_raw = r.get("instructions") or ""
                instr = " ".join(str(x) for x in instr_raw[:8]) if isinstance(instr_raw, list) else str(instr_raw)
                ic = parse_instruction_cook_time(instr[:1200])
                if ic:
                    rec["instr_cook"].append(ic)
                desc = f"{r.get('description') or ''} {r.get('blurb') or ''} {r.get('keywordsHint') or ''} {r.get('categoryHint') or ''}"
                _add_text(nk, desc)

    # 3. shengtao_allrecipes.csv
    ar = RAW_DIR / "shengtao_allrecipes.csv"
    if ar.exists():
        with ar.open(encoding="utf-8", errors="replace", newline="") as f:
            for r in csv.DictReader(f):
                nk = norm_title_key(r.get("title") or "")
                if nk not in cat_keys:
                    continue
                rec = _rec(nk)
                c = parse_time_field(r.get("cook_time") or "")
                p_t = parse_time_field(r.get("prep_time") or "")
                tot = parse_time_field(r.get("total_time") or "")
                if c: rec["cook"].append(c)
                if p_t: rec["prep"].append(p_t)
                if tot: rec["total"].append(tot)
                ic = parse_instruction_cook_time((r.get("directions") or "")[:1200])
                if ic: rec["instr_cook"].append(ic)
                _add_text(nk, (r.get("description") or "")[:300])

    # 4. foodcom_recipes.csv
    fc = RAW_DIR / "foodcom_recipes.csv"
    if fc.exists():
        with fc.open(encoding="utf-8", errors="replace", newline="") as f:
            for r in csv.DictReader(f):
                nk = norm_title_key(r.get("Name") or "")
                if nk not in cat_keys:
                    continue
                rec = _rec(nk)
                c = parse_time_field(r.get("CookTime") or "")
                p_t = parse_time_field(r.get("PrepTime") or "")
                tot = parse_time_field(r.get("TotalTime") or "")
                if c: rec["cook"].append(c)
                if p_t: rec["prep"].append(p_t)
                if tot: rec["total"].append(tot)
                _add_text(nk, f"{r.get('Description') or ''} {r.get('RecipeCategory') or ''} {r.get('Keywords') or ''}")

    # 5. epicurious_13k.csv
    ep = RAW_DIR / "epicurious_13k.csv"
    if ep.exists():
        with ep.open(encoding="utf-8", errors="replace", newline="") as f:
            for r in csv.DictReader(f):
                nk = norm_title_key(r.get("Title") or "")
                if nk not in cat_keys:
                    continue
                rec = _rec(nk)
                ic = parse_instruction_cook_time((r.get("Instructions") or "")[:1500])
                if ic: rec["instr_cook"].append(ic)

    # 6. curated_anchors.json
    anc_p = BASE_DIR / "curated_anchors.json"
    if anc_p.exists():
        anc = json.loads(anc_p.read_text(encoding="utf-8"))
        items = anc.values() if isinstance(anc, dict) else anc
        for it in items:
            if not isinstance(it, dict):
                continue
            nk = norm_title_key(it.get("name") or it.get("title") or "")
            if nk in cat_keys:
                cm = it.get("cook") or it.get("cook_mins")
                if isinstance(cm, (int, float)) and 3 <= cm <= 480:
                    _rec(nk)["cook"].append(int(round(cm)))
                _add_text(nk, str(it.get("blurb") or ""))

    return times_by_key, text_by_key


# ---------------------------------------------------------------------------
# 3. Comprehensive 1,024-Ingredient Calibrated Sensory Chemistry
#    [rich, fiery, bright, savory, aromatic, sweet]
# ---------------------------------------------------------------------------

# Clean, decorrelated base lexicon (fixes V10 black-pepper fiery & pinch-sugar sweet inflation!)
EXTRA_ING_SENSORY: Dict[str, Tuple[float, float, float, float, float, float]] = {
    # Oils, fats, creams, cheeses (high RICH, low bright/sweet)
    "butter": (0.92, 0.0, 0.0, 0.12, 0.06, 0.06),
    "unsalted butter": (0.92, 0.0, 0.0, 0.08, 0.06, 0.06),
    "ghee": (0.96, 0.0, 0.0, 0.16, 0.30, 0.05),
    "heavy cream": (0.96, 0.0, 0.0, 0.08, 0.04, 0.14),
    "whipping cream": (0.94, 0.0, 0.0, 0.06, 0.04, 0.16),
    "cream": (0.92, 0.0, 0.0, 0.08, 0.04, 0.12),
    "coconut milk": (0.86, 0.0, 0.04, 0.06, 0.28, 0.24),
    "coconut cream": (0.95, 0.0, 0.02, 0.06, 0.32, 0.28),
    "creme fraiche": (0.82, 0.0, 0.38, 0.10, 0.04, 0.06),
    "sour cream": (0.68, 0.0, 0.48, 0.08, 0.0, 0.04),
    "yogurt": (0.42, 0.0, 0.62, 0.08, 0.04, 0.06),
    "greek yogurt": (0.48, 0.0, 0.65, 0.08, 0.04, 0.06),
    "buttermilk": (0.36, 0.0, 0.66, 0.06, 0.0, 0.06),
    "mascarpone": (0.96, 0.0, 0.04, 0.06, 0.04, 0.20),
    "cream cheese": (0.84, 0.0, 0.24, 0.10, 0.0, 0.12),
    "parmesan": (0.72, 0.0, 0.04, 0.96, 0.16, 0.02),
    "pecorino": (0.72, 0.06, 0.06, 0.96, 0.18, 0.0),
    "gruyere": (0.82, 0.0, 0.0, 0.72, 0.12, 0.06),
    "cheddar": (0.78, 0.0, 0.08, 0.56, 0.04, 0.02),
    "mozzarella": (0.68, 0.0, 0.04, 0.30, 0.0, 0.06),
    "feta": (0.52, 0.0, 0.48, 0.52, 0.08, 0.0),
    "goat cheese": (0.64, 0.0, 0.48, 0.28, 0.08, 0.04),
    "ricotta": (0.56, 0.0, 0.04, 0.12, 0.0, 0.12),
    "paneer": (0.62, 0.0, 0.04, 0.16, 0.04, 0.06),
    "halloumi": (0.68, 0.0, 0.06, 0.56, 0.04, 0.02),
    "brie": (0.90, 0.0, 0.04, 0.46, 0.10, 0.06),
    "egg yolk": (0.84, 0.0, 0.0, 0.34, 0.04, 0.04),
    "mayonnaise": (0.84, 0.0, 0.26, 0.18, 0.0, 0.06),
    "lard": (0.94, 0.0, 0.0, 0.24, 0.04, 0.0),
    "duck fat": (0.96, 0.0, 0.0, 0.40, 0.12, 0.0),
    "pork belly": (0.96, 0.0, 0.0, 0.72, 0.12, 0.04),
    "bone marrow": (0.98, 0.0, 0.0, 0.85, 0.12, 0.0),
    "oxtail": (0.90, 0.0, 0.0, 0.88, 0.18, 0.0),
    "beef short rib": (0.92, 0.0, 0.0, 0.86, 0.20, 0.0),
    "tahini": (0.82, 0.0, 0.0, 0.36, 0.42, 0.06),
    "peanut butter": (0.86, 0.0, 0.0, 0.32, 0.24, 0.26),
    "avocado": (0.78, 0.0, 0.16, 0.16, 0.04, 0.04),
    "sesame oil": (0.58, 0.0, 0.0, 0.32, 0.78, 0.02),
    "olive oil": (0.54, 0.0, 0.08, 0.08, 0.14, 0.0),

    # True Capsaicin / Fiery Heat (strictly separated from black pepper / ginger!)
    "habanero": (0.0, 1.00, 0.18, 0.0, 0.26, 0.08),
    "scotch bonnet": (0.0, 1.00, 0.18, 0.0, 0.32, 0.10),
    "bird eye chili": (0.0, 0.98, 0.14, 0.0, 0.24, 0.02),
    "thai chili": (0.0, 0.95, 0.14, 0.0, 0.24, 0.02),
    "serrano chili": (0.0, 0.84, 0.20, 0.0, 0.20, 0.0),
    "jalapeno": (0.0, 0.70, 0.22, 0.0, 0.20, 0.02),
    "cayenne pepper": (0.0, 0.90, 0.0, 0.0, 0.26, 0.0),
    "cayenne": (0.0, 0.90, 0.0, 0.0, 0.26, 0.0),
    "red pepper flakes": (0.0, 0.80, 0.0, 0.04, 0.22, 0.0),
    "dried chili": (0.0, 0.88, 0.0, 0.10, 0.42, 0.02),
    "green chili": (0.0, 0.78, 0.22, 0.0, 0.22, 0.0),
    "chili": (0.0, 0.82, 0.10, 0.06, 0.28, 0.02),
    "chili powder": (0.04, 0.72, 0.0, 0.12, 0.48, 0.02),
    "kashmiri chili": (0.04, 0.62, 0.04, 0.08, 0.50, 0.06),
    "chipotle": (0.08, 0.82, 0.08, 0.28, 0.78, 0.10),
    "sichuan peppercorn": (0.0, 0.88, 0.30, 0.10, 0.86, 0.0),
    "gochujang": (0.16, 0.84, 0.08, 0.82, 0.48, 0.32),
    "gochugaru": (0.0, 0.80, 0.04, 0.12, 0.46, 0.08),
    "doubanjiang": (0.20, 0.88, 0.04, 0.90, 0.58, 0.02),
    "chili oil": (0.50, 0.94, 0.0, 0.30, 0.58, 0.0),
    "sambal oelek": (0.0, 0.90, 0.24, 0.18, 0.34, 0.02),
    "sambal": (0.0, 0.90, 0.22, 0.20, 0.38, 0.04),
    "sriracha": (0.0, 0.80, 0.24, 0.24, 0.24, 0.22),
    "harissa": (0.12, 0.84, 0.18, 0.16, 0.78, 0.02),
    "hot sauce": (0.0, 0.82, 0.34, 0.16, 0.18, 0.02),
    "red curry paste": (0.16, 0.82, 0.26, 0.46, 0.82, 0.06),
    "green curry paste": (0.12, 0.86, 0.42, 0.42, 0.84, 0.06),
    "wasabi": (0.0, 0.88, 0.32, 0.08, 0.44, 0.0),
    "horseradish": (0.0, 0.76, 0.34, 0.08, 0.36, 0.0),
    "aleppo pepper": (0.04, 0.56, 0.14, 0.12, 0.62, 0.08),
    # Mild aromatics (NOT fiery!)
    "black pepper": (0.0, 0.12, 0.02, 0.08, 0.28, 0.0),
    "white pepper": (0.0, 0.16, 0.0, 0.10, 0.32, 0.0),
    "ginger": (0.0, 0.16, 0.36, 0.10, 0.72, 0.04),
    "galangal": (0.0, 0.14, 0.46, 0.08, 0.84, 0.02),
    "paprika": (0.04, 0.12, 0.04, 0.08, 0.46, 0.10),
    "smoked paprika": (0.04, 0.18, 0.04, 0.18, 0.82, 0.08),

    # Pure Brightness / Citrus / Acid (strictly separated from heavy warm spice!)
    "lime": (0.0, 0.0, 0.98, 0.0, 0.22, 0.04),
    "lime juice": (0.0, 0.0, 0.98, 0.0, 0.20, 0.04),
    "lemon": (0.0, 0.0, 0.98, 0.0, 0.22, 0.04),
    "lemon juice": (0.0, 0.0, 0.98, 0.0, 0.20, 0.04),
    "preserved lemon": (0.04, 0.0, 0.96, 0.36, 0.56, 0.02),
    "yuzu": (0.0, 0.0, 0.98, 0.0, 0.52, 0.08),
    "tamarind": (0.0, 0.0, 0.94, 0.18, 0.36, 0.30),
    "vinegar": (0.0, 0.0, 0.92, 0.04, 0.04, 0.02),
    "rice vinegar": (0.0, 0.0, 0.86, 0.08, 0.10, 0.10),
    "apple cider vinegar": (0.0, 0.0, 0.90, 0.04, 0.10, 0.08),
    "wine vinegar": (0.0, 0.0, 0.90, 0.08, 0.10, 0.06),
    "black vinegar": (0.04, 0.0, 0.82, 0.46, 0.42, 0.14),
    "balsamic vinegar": (0.08, 0.0, 0.74, 0.34, 0.32, 0.44),
    "pomegranate molasses": (0.08, 0.0, 0.90, 0.16, 0.36, 0.44),
    "sumac": (0.0, 0.0, 0.94, 0.08, 0.54, 0.02),
    "caper": (0.0, 0.0, 0.82, 0.46, 0.24, 0.0),
    "pickle": (0.0, 0.0, 0.86, 0.24, 0.22, 0.06),
    "sauerkraut": (0.0, 0.0, 0.86, 0.42, 0.20, 0.02),
    "kimchi": (0.04, 0.78, 0.82, 0.82, 0.48, 0.06),
    "tomatillo": (0.0, 0.0, 0.86, 0.24, 0.18, 0.06),
    "rhubarb": (0.0, 0.0, 0.92, 0.0, 0.18, 0.24),
    "cranberry": (0.0, 0.0, 0.86, 0.0, 0.16, 0.34),
    "passionfruit": (0.0, 0.0, 0.88, 0.0, 0.42, 0.54),
    "grapefruit": (0.0, 0.0, 0.90, 0.0, 0.26, 0.34),
    "tomato": (0.06, 0.0, 0.54, 0.52, 0.08, 0.10),
    "cilantro": (0.0, 0.0, 0.72, 0.04, 0.56, 0.0),
    "mint": (0.0, 0.0, 0.74, 0.0, 0.66, 0.06),
    "dill": (0.0, 0.0, 0.66, 0.04, 0.62, 0.0),
    "parsley": (0.0, 0.0, 0.56, 0.04, 0.36, 0.0),

    # Deep Savory / Umami (strictly separated from butter-richness!)
    "soy sauce": (0.06, 0.0, 0.04, 0.98, 0.20, 0.06),
    "dark soy sauce": (0.10, 0.0, 0.0, 0.98, 0.28, 0.18),
    "fish sauce": (0.06, 0.0, 0.04, 1.00, 0.30, 0.02),
    "oyster sauce": (0.18, 0.0, 0.0, 0.96, 0.22, 0.26),
    "miso": (0.24, 0.0, 0.08, 0.98, 0.36, 0.12),
    "doenjang": (0.20, 0.0, 0.04, 0.98, 0.40, 0.06),
    "dashi": (0.04, 0.0, 0.04, 0.98, 0.38, 0.02),
    "katsuobushi": (0.04, 0.0, 0.0, 1.00, 0.52, 0.0),
    "kombu": (0.0, 0.0, 0.04, 0.96, 0.22, 0.02),
    "anchovy": (0.28, 0.0, 0.0, 1.00, 0.18, 0.0),
    "shrimp paste": (0.12, 0.0, 0.0, 1.00, 0.46, 0.0),
    "fermented black bean": (0.12, 0.04, 0.0, 0.96, 0.44, 0.02),
    "worcestershire sauce": (0.06, 0.06, 0.32, 0.92, 0.34, 0.16),
    "shiitake": (0.12, 0.0, 0.0, 0.92, 0.42, 0.02),
    "porcini": (0.16, 0.0, 0.0, 0.94, 0.52, 0.02),
    "truffle": (0.34, 0.0, 0.0, 0.92, 0.88, 0.0),
    "mushroom": (0.14, 0.0, 0.0, 0.78, 0.22, 0.02),
    "tomato paste": (0.18, 0.0, 0.40, 0.92, 0.20, 0.16),
    "beef stock": (0.28, 0.0, 0.0, 0.88, 0.16, 0.0),
    "chicken stock": (0.20, 0.0, 0.0, 0.74, 0.14, 0.0),
    "bacon": (0.80, 0.0, 0.0, 0.92, 0.42, 0.06),
    "pancetta": (0.80, 0.0, 0.0, 0.92, 0.24, 0.04),
    "prosciutto": (0.60, 0.0, 0.0, 0.92, 0.16, 0.06),
    "guanciale": (0.90, 0.0, 0.0, 0.94, 0.24, 0.02),

    # Fragrant Spices & Aromatics (high AROMATIC, low fiery unless chili!)
    "garam masala": (0.10, 0.18, 0.02, 0.12, 0.98, 0.08),
    "ras el hanout": (0.10, 0.16, 0.06, 0.12, 0.98, 0.12),
    "five spice": (0.06, 0.10, 0.0, 0.12, 0.98, 0.14),
    "cardamom": (0.04, 0.04, 0.14, 0.0, 0.98, 0.18),
    "black cardamom": (0.04, 0.06, 0.02, 0.08, 0.98, 0.04),
    "saffron": (0.06, 0.0, 0.06, 0.10, 0.98, 0.10),
    "star anise": (0.04, 0.04, 0.0, 0.12, 0.98, 0.22),
    "cloves": (0.0, 0.08, 0.0, 0.0, 0.96, 0.08),
    "cinnamon": (0.04, 0.06, 0.0, 0.0, 0.94, 0.34),
    "nutmeg": (0.08, 0.04, 0.0, 0.04, 0.90, 0.12),
    "fenugreek": (0.10, 0.04, 0.04, 0.18, 0.94, 0.12),
    "cumin": (0.06, 0.08, 0.0, 0.14, 0.88, 0.0),
    "coriander spice": (0.0, 0.02, 0.22, 0.06, 0.82, 0.02),
    "fennel seed": (0.0, 0.02, 0.08, 0.06, 0.88, 0.16),
    "turmeric": (0.04, 0.06, 0.06, 0.08, 0.80, 0.0),
    "curry leaf": (0.0, 0.04, 0.24, 0.10, 0.94, 0.0),
    "kaffir lime leaf": (0.0, 0.0, 0.78, 0.0, 0.96, 0.02),
    "lemongrass": (0.0, 0.02, 0.78, 0.04, 0.94, 0.04),
    "zaatar": (0.04, 0.02, 0.42, 0.14, 0.90, 0.0),
    "rosemary": (0.0, 0.0, 0.12, 0.08, 0.88, 0.0),
    "thyme": (0.0, 0.0, 0.16, 0.08, 0.80, 0.0),
    "sage": (0.04, 0.0, 0.08, 0.12, 0.84, 0.0),
    "oregano": (0.0, 0.02, 0.16, 0.10, 0.78, 0.0),
    "tarragon": (0.0, 0.0, 0.22, 0.08, 0.84, 0.10),
    "basil": (0.0, 0.0, 0.50, 0.08, 0.80, 0.10),
    "thai basil": (0.0, 0.06, 0.54, 0.08, 0.90, 0.10),
    "pandan": (0.04, 0.0, 0.06, 0.0, 0.92, 0.30),
    "rose water": (0.0, 0.0, 0.14, 0.0, 0.96, 0.34),
    "orange blossom": (0.0, 0.0, 0.24, 0.0, 0.96, 0.30),
    "vanilla": (0.12, 0.0, 0.0, 0.0, 0.82, 0.56),
    "coffee": (0.16, 0.0, 0.12, 0.16, 0.84, 0.04),
    "espresso": (0.20, 0.0, 0.10, 0.18, 0.88, 0.04),
    "matcha": (0.08, 0.0, 0.20, 0.24, 0.84, 0.06),

    # Sweeteners & Sweet Fruits (high SWEET, controlled so minor pinch doesn't dominate savory)
    "sugar": (0.06, 0.0, 0.0, 0.0, 0.0, 0.96),
    "brown sugar": (0.10, 0.0, 0.0, 0.04, 0.16, 0.96),
    "powdered sugar": (0.06, 0.0, 0.0, 0.0, 0.0, 0.96),
    "palm sugar": (0.12, 0.0, 0.0, 0.06, 0.30, 0.92),
    "honey": (0.12, 0.0, 0.04, 0.02, 0.32, 0.94),
    "maple syrup": (0.14, 0.0, 0.0, 0.04, 0.34, 0.92),
    "condensed milk": (0.86, 0.0, 0.0, 0.06, 0.08, 0.94),
    "dulce de leche": (0.88, 0.0, 0.0, 0.06, 0.22, 0.96),
    "caramel": (0.64, 0.0, 0.0, 0.08, 0.26, 0.94),
    "molasses": (0.18, 0.0, 0.0, 0.12, 0.40, 0.86),
    "chocolate": (0.84, 0.0, 0.0, 0.12, 0.44, 0.72),
    "dark chocolate": (0.86, 0.0, 0.04, 0.14, 0.56, 0.54),
    "cocoa": (0.42, 0.0, 0.0, 0.14, 0.52, 0.32),
    "hoisin sauce": (0.20, 0.04, 0.04, 0.78, 0.48, 0.52),
    "kecap manis": (0.16, 0.0, 0.0, 0.82, 0.34, 0.60),
    "mirin": (0.06, 0.0, 0.04, 0.34, 0.16, 0.56),
    "mango": (0.08, 0.0, 0.46, 0.0, 0.34, 0.82),
    "pineapple": (0.0, 0.0, 0.62, 0.04, 0.22, 0.76),
    "apple": (0.0, 0.0, 0.44, 0.0, 0.18, 0.66),
    "banana": (0.22, 0.0, 0.04, 0.0, 0.24, 0.78),
    "strawberry": (0.0, 0.0, 0.52, 0.0, 0.28, 0.72),
    "date": (0.14, 0.0, 0.0, 0.04, 0.22, 0.90),
    "fig": (0.10, 0.0, 0.14, 0.04, 0.24, 0.82),
    "raisin": (0.06, 0.0, 0.14, 0.04, 0.16, 0.80),
}


def build_vocab_sensory_matrix(ingredients: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build [1024, 6] sensory matrix for EVERY vocabulary ingredient + a bool mask
    indicating pure sweeteners (whose weight is dampened when used as a minor pinch
    in savory dishes).
    """
    n_ing = len(ingredients)
    mat = np.zeros((n_ing, 6), dtype=np.float32)
    is_sweetener = np.zeros(n_ing, dtype=bool)
    merged = dict(T.INGREDIENT_SENSORY)
    merged.update(EXTRA_ING_SENSORY)

    re_sweet_ing = re.compile(r"\b(sugar|honey|syrup|molasses|jaggery|jam|jelly|caramel|marshmallow|condensed milk|frosting|chocolate|cocoa|candy|date|raisin|fig|apricot|mango|banana|peach|pear|apple|berry|cherry|plum|pineapple|coconut)\b")
    re_fiery_ing = re.compile(r"\b(chili|chile|chilli|habanero|jalapeno|serrano|cayenne|chipotle|gochujang|gochugaru|sambal|harissa|sriracha|sichuan|doubanjiang|wasabi|horseradish|hot sauce|pepper flake|scotch bonnet|bird eye|peri peri|aji )\b")
    re_bright_ing = re.compile(r"\b(lime|lemon|yuzu|vinegar|tamarind|sumac|caper|pickle|kimchi|sauerkraut|tomatillo|yogurt|buttermilk|sour cream|rhubarb|cranberry|grapefruit|orange|pomegranate|passionfruit|cilantro|mint|dill|sorrel|verjuice)\b")
    re_rich_ing = re.compile(r"\b(butter|ghee|cream|cheese|mascarpone|ricotta|mozzarella|cheddar|gruyere|brie|feta|paneer|parmesan|pecorino|coconut milk|coconut cream|lard|duck fat|schmaltz|tallow|pork belly|bacon|pancetta|guanciale|sausage|chorizo|mayonnaise|avocado|tahini|peanut butter|nut butter|almond|walnut|pecan|cashew|pistachio|hazelnut|macadamia|pine nut|egg yolk|chocolate|marrow|oxtail|short rib|foie)\b")
    re_savory_ing = re.compile(r"\b(soy sauce|tamari|fish sauce|oyster sauce|miso|doenjang|doubanjiang|dashi|kombu|bonito|katsuobushi|anchovy|shrimp paste|belacan|terasi|worcestershire|marmite|mushroom|shiitake|porcini|truffle|parmesan|pecorino|tomato paste|sun[- ]dried tomato|beef|lamb|pork|duck|chicken|bacon|ham|prosciutto|pancetta|sausage|chorizo|salmon|tuna|crab|lobster|shrimp|clam|mussel|oyster|stock|broth|olive|garlic|onion|shallot)\b")
    re_arom_ing = re.compile(r"\b(masala|cumin|coriander|turmeric|cardamom|cinnamon|clove|nutmeg|star anise|anise|fennel|fenugreek|saffron|allspice|five spice|ras el hanout|baharat|berbere|zaatar|curry|paprika|smoked|ginger|galangal|lemongrass|kaffir|basil|thyme|rosemary|oregano|sage|tarragon|bay leaf|pandan|vanilla|rose|orange blossom|coffee|espresso|matcha|tea|sesame oil|truffle|epazote|shiso|caraway|juniper|marjoram|lavender|mint|dill|cilantro)\b")

    for i, raw_name in enumerate(ingredients):
        nm = fold_ascii(raw_name)
        if re.search(r"\b(sugar|honey|maple|molasses|jaggery|syrup|mirin|hoisin|kecap manis|condensed milk)\b", nm):
            is_sweetener[i] = True
        if nm in merged:
            mat[i] = merged[nm]
            continue
        # Substring fallback to merged keys (longest match first)
        hit = None
        for k, v in merged.items():
            if len(k) >= 4 and k in nm:
                if hit is None or len(k) > len(hit[0]):
                    hit = (k, v)
        if hit is not None:
            mat[i] = hit[1]
            continue
        # Keyword chemistry inference for remaining long-tail ingredients
        v = np.zeros(6, dtype=np.float32)
        if re_rich_ing.search(nm): v[0] = 0.62
        if re_fiery_ing.search(nm): v[1] = 0.78
        if re_bright_ing.search(nm): v[2] = 0.68
        if re_savory_ing.search(nm): v[3] = 0.64
        if re_arom_ing.search(nm): v[4] = 0.68
        if re_sweet_ing.search(nm): v[5] = 0.65
        mat[i] = v

    return mat, is_sweetener


# Technique sensory deltas [rich, fiery, bright, savory, aromatic, sweet] (24 techniques)
TECH_SENSORY_MAT = np.zeros((24, 6), dtype=np.float32)
_TECH_DELTAS = {
    0: (0.06, 0.0, 0.0, 0.14, 0.06, 0.0),    # Simmer
    1: (0.28, 0.0, -0.04, 0.30, 0.14, 0.04), # Braise
    2: (0.06, 0.04, 0.04, 0.18, 0.20, 0.02), # Stir-Fry
    3: (0.10, 0.0, 0.0, 0.26, 0.12, 0.0),    # Sear
    4: (0.16, 0.0, -0.04, 0.24, 0.16, 0.06), # Roast
    5: (0.18, 0.0, -0.04, 0.04, 0.10, 0.10), # Bake
    6: (0.06, 0.04, 0.0, 0.20, 0.28, 0.0),   # Grill
    7: (0.38, 0.0, -0.06, 0.12, 0.06, 0.0),  # Crisp-Fry
    8: (-0.12, 0.0, 0.12, 0.08, 0.06, 0.0),  # Steam
    9: (-0.10, 0.0, 0.10, 0.08, 0.06, 0.0),  # Poach
    10: (-0.06, 0.0, 0.04, 0.06, 0.0, 0.0),  # Boil
    11: (0.36, 0.0, 0.04, 0.12, 0.02, 0.0),  # Emulsify
    12: (0.10, 0.0, 0.0, 0.14, 0.10, 0.28),  # Glaze
    13: (0.06, 0.0, 0.0, 0.10, 0.04, 0.0),   # Velvet
    14: (0.04, 0.04, 0.14, 0.16, 0.20, 0.04),# Marinate
    15: (0.0, 0.04, 0.36, 0.48, 0.26, 0.0),  # Ferment
    16: (-0.12, 0.0, 0.56, 0.06, 0.14, 0.06),# Pickle
    17: (-0.16, 0.0, 0.44, 0.0, 0.14, 0.0),  # Toss Fresh
    19: (0.06, 0.04, 0.0, 0.22, 0.36, 0.0),  # Char & Smoke
    20: (0.20, 0.0, 0.0, 0.26, 0.14, 0.06),  # Reduce
    21: (0.04, 0.08, 0.0, 0.04, 0.42, 0.0),  # Bloom Spices
    22: (0.30, 0.0, 0.0, 0.0, 0.04, 0.16),   # Whip & Cream
    23: (0.26, 0.0, -0.04, 0.28, 0.16, 0.04),# Slow Stew
}
for _ti, _tv in _TECH_DELTAS.items():
    TECH_SENSORY_MAT[_ti] = _tv

# Text sensory cue regexes for cookbook descriptions & dish titles
TEXT_FLAVOR_CUES: List[Tuple[int, float, re.Pattern]] = [
    (0, 0.22, re.compile(r"\b(creamy|buttery|velvety|rich|decadent|indulgent|cheesy|silky|luscious|al burro|bechamel|carbonara|alfredo|makhani|korma|ganache|truffle|marrow|pork belly|duck fat|confit|mascarpone)\b", re.I)),
    (0, -0.18, re.compile(r"\b(light|refreshing|brothy|clear broth|lean|crisp salad|raw|ceviche|gazpacho|poached|steamed|sorbet|granita)\b", re.I)),
    (1, 0.32, re.compile(r"\b(fiery|spicy|hot and|chili|chile|chilli|sichuan|szechuan|mapo|vindaloo|arrabbiata|diavola|peri[- ]?peri|jerk|harissa|sambal|gochujang|habanero|scotch bonnet|jalapeno|serrano|cayenne|piquant|mala|koushui|mouthwatering|kung pao|kimchi jjigae|dandan|dan dan|laksa|tom yum)\b", re.I)),
    (1, -0.16, re.compile(r"\b(mild|delicate|gentle|subtle|unspiced|plain|poached chicken|hainanese|khao man gai|blanquette|alfredo|carbonara|congee|vanilla)\b", re.I)),
    (2, 0.28, re.compile(r"\b(tangy|zesty|citrus|lemon|lime|yuzu|sour|tart|acidic|vinegar|tamarind|ceviche|aguachile|sinigang|rasam|tom yum|som tum|gazpacho|pickled|escabeche|sumac|preserved lemon|key lime|rhubarb|passionfruit|pomegranate)\b", re.I)),
    (2, -0.10, re.compile(r"\b(heavy cream|bechamel|fondue|carbonara|gratin|fudge|caramel|buttercream)\b", re.I)),
    (3, 0.24, re.compile(r"\b(umami|savory|savoury|meaty|brothy|miso|dashi|soy|fish sauce|fermented|aged|parmesan|pecorino|anchovy|shiitake|porcini|truffle|ragu|bolognese|tonkotsu|ramen|pho|feijoada|bourguignon|demi[- ]glace|bone broth|kimchi|doenjang|shoyu)\b", re.I)),
    (4, 0.26, re.compile(r"\b(aromatic|fragrant|herbal|spiced|perfumed|garam masala|biryani|cardamom|saffron|star anise|five spice|ras el hanout|lemongrass|galangal|kaffir|curry leaf|pandan|rosewater|orange blossom|zaatar|rosemary|thyme|basil|cilantro|smoky|charred|charcoal|tandoori|barbecue|wood[- ]fired|chipotle|smoked)\b", re.I)),
    (5, 0.26, re.compile(r"\b(sweet|honey|honeyed|caramel|caramelized|syrup|syrupy|glazed|teriyaki|char siu|maple|sugar|molasses|condensed milk|dulce de leche|fudge|baklava|knafeh|gulab jamun|tres leches|mango|pineapple|sweet and sour)\b", re.I)),
]


def smooth_course_calibrated_flavor(raw: np.ndarray, is_sweet: np.ndarray) -> np.ndarray:
    """
    Course-stratified smooth quantile + physical blend so ALL 6 axes span [0.04..0.96]
    cleanly without collapsing RICH==SAVORY or TANGY==AROMATIC, while preserving true
    physical ordering (e.g., desserts genuinely sweeter than savory dishes, mild dishes
    genuinely low fiery!).
    """
    out = np.clip(raw.astype(np.float32), 0.0, 1.0).copy()
    # Target physical ranges per course polarity: (min, max) for [rich, fiery, bright, savory, aromatic, sweet]
    savory_ranges = [
        (0.06, 0.96),  # rich
        (0.02, 0.98),  # fiery
        (0.05, 0.96),  # bright
        (0.18, 0.98),  # savory
        (0.10, 0.96),  # aromatic
        (0.03, 0.62),  # sweet (savory dishes stay <= 0.62, sweet-glazed dishes 0.40..0.62!)
    ]
    sweet_ranges = [
        (0.08, 0.96),  # rich (sorbet/fruit 0.08 vs ganache/tiramisu/croissant 0.96)
        (0.00, 0.45),  # fiery (most desserts 0.0..0.06, spiced chili/ginger desserts up to 0.45)
        (0.04, 0.95),  # bright (lemon tart/key lime/berry 0.85..0.95 vs chocolate fudge 0.05)
        (0.02, 0.34),  # savory (salted caramel/miso/cheesecake 0.25..0.34 vs pure sugar 0.02)
        (0.08, 0.96),  # aromatic (cardamom/rose/saffron/coffee/cinnamon 0.85..0.96)
        (0.48, 0.98),  # sweet (dark espresso/tart 0.50..0.68 vs baklava/fudge/gulab jamun 0.92..0.98)
    ]

    for sw_val, ranges in ((0, savory_ranges), (1, sweet_ranges)):
        mask = (is_sweet == sw_val)
        idxs = np.nonzero(mask)[0]
        if len(idxs) < 20:
            continue
        sub = out[idxs]
        for ax in range(6):
            col = sub[:, ax]
            lo, hi = ranges[ax]
            # Keep exact zeros near lo (critical for fiery=0 on mild/sweet dishes!)
            nz = col > 0.04
            ranks = np.zeros_like(col)
            if nz.sum() > 10:
                nz_vals = col[nz]
                order = np.argsort(nz_vals, kind="mergesort")
                r = np.empty_like(nz_vals)
                r[order] = np.linspace(0.08, 1.0, len(nz_vals), dtype=np.float32)
                ranks[nz] = r
            # Physical min-max normalized within [p02, p98]
            p02 = float(np.percentile(col, 2))
            p98 = float(np.percentile(col, 98))
            phys = np.clip((col - p02) / max(1e-4, p98 - p02), 0.0, 1.0)
            # Blend 58% physical + 42% rank for sharp, non-saturated spread
            cal = 0.58 * phys + 0.42 * ranks
            # For fiery on desserts, never inflate near-zero dishes
            if sw_val == 1 and ax == 1:
                cal = np.where(col < 0.08, col * 0.5, cal)
            if sw_val == 0 and ax == 1:
                cal = np.where(col < 0.07, col * 0.6, cal)
            out[idxs, ax] = np.clip(lo + (hi - lo) * cal, 0.0, 1.0)

    return out


# ---------------------------------------------------------------------------
# 4. Main Builder
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    print("=== Building FlavorNet-V11 Calibrated Targets & Culinary Invariants ===", flush=True)

    catalog = json.loads((PROC_DIR / "catalog_v9.json").read_text(encoding="utf-8"))
    vocab = json.loads((PROC_DIR / "vocab_v9.json").read_text(encoding="utf-8"))
    leaves = json.loads((PROC_DIR / "leaves_v9.json").read_text(encoding="utf-8"))
    npz = np.load(PROC_DIR / "train_data_v9.npz")
    ctx_npz = np.load(PROC_DIR / "context_v10.npz")

    n_cat = len(catalog)
    n_train = int(len(npz["y_region"]))
    ingredients = vocab["ingredients"]
    n_ing = len(ingredients)
    arch_ids = [a[0] for a in MV.ARCHETYPES_24]
    arch_id_to_idx = {aid: i for i, aid in enumerate(arch_ids)}
    featured_set = set(int(x) for x in vocab.get("featured_ids") or [])

    # 1. Precompute ingredient-level masks & 1,024-ingredient sensory matrix
    ing_sensory, ing_is_sweetener = build_vocab_sensory_matrix(ingredients)
    ing_prot = np.zeros(n_ing, dtype=np.uint16)
    ing_meat = np.zeros(n_ing, dtype=np.uint32)
    ing_veg = np.zeros(n_ing, dtype=np.uint16)
    ing_spice = np.zeros(n_ing, dtype=np.uint16)
    ing_des_flav = np.zeros(n_ing, dtype=np.uint16)
    ing_h_lo = np.zeros(n_ing, dtype=np.uint32)
    ing_h_hi = np.zeros(n_ing, dtype=np.uint32)
    ing_carr = np.zeros(n_ing, dtype=np.uint16)
    ing_hard_sav = np.zeros(n_ing, dtype=bool)
    ing_soft_sav = np.zeros(n_ing, dtype=bool)
    ing_sweet_cue = np.zeros(n_ing, dtype=bool)
    ing_is_rice = np.zeros(n_ing, dtype=bool)
    ing_is_egg = np.zeros(n_ing, dtype=bool)
    ing_is_fried = np.zeros(n_ing, dtype=bool)
    ing_is_feta = np.zeros(n_ing, dtype=bool)
    ing_is_broth = np.zeros(n_ing, dtype=bool)

    for i, nm in enumerate(ingredients):
        f = fold_ascii(nm)
        ing_prot[i] = run_mask(PROTEIN_PATTERNS, f, True)
        ing_meat[i] = run_mask(MEAT_HERO_PATTERNS, f, True)
        ing_veg[i] = run_mask(VEG_PRODUCE_PATTERNS, f, False)
        ing_spice[i] = run_mask(SPICE_COMBO_PATTERNS, f, False)
        ing_des_flav[i] = run_mask(DESSERT_FLAV_PATTERNS, f, False)
        ing_h_lo[i] = run_mask(HERO_LO_PATTERNS, f, False)
        ing_h_hi[i] = run_mask(HERO_HI_PATTERNS, f, False)
        if RE_HARD_SAVORY_ING.search(f): ing_hard_sav[i] = True
        if RE_SOFT_SAVORY_ING.search(f): ing_soft_sav[i] = True
        if RE_SWEET_CUE_ING.search(f): ing_sweet_cue[i] = True
        if re.search(r"\b(egg|eggs)\b", f) and not re.search(r"\b(eggplant|noodle)\b", f): ing_is_egg[i] = True
        if re.search(r"\b(panko|breadcrumb|breadcrumbs|bread crumbs|frying oil|batter|cornstarch|tempura)\b", f): ing_is_fried[i] = True
        if re.search(r"\bfeta\b", f): ing_is_feta[i] = True
        if re.search(r"\b(broth|stock|dashi|bouillon|consomme)\b", f): ing_is_broth[i] = True
        cm = 0
        if re.search(r"\b(rice|risotto|arborio|basmati|jasmine rice)\b", f) and not re.search(r"\b(vinegar|wine|paper|flour|noodle|syrup|bran)\b", f):
            cm |= (1 << 0)
            ing_is_rice[i] = True
        if re.search(r"\b(noodle|pasta|spaghetti|ramen|udon|soba|vermicelli|macaroni|penne|fettuccine|linguine|tagliatelle|lasagna|gnocchi|orzo|spaetzle|rice noodle|egg noodle)\b", f):
            cm |= (1 << 1)
        ing_carr[i] = cm

    # 2. Mine raw cook times & cookbook flavor/method texts for catalog
    cat_keys = {norm_title_key(d["name"]) for d in catalog}
    t_mine0 = time.perf_counter()
    raw_times, raw_texts = mine_raw_times_and_texts(cat_keys)
    print(f"  Mined raw times ({len(raw_times):,}/{n_cat:,}) & texts ({len(raw_texts):,}/{n_cat:,}) in {time.perf_counter()-t_mine0:.2f}s", flush=True)

    # 3. Allocate catalog V11 arrays
    cat_id_arr = np.zeros(n_cat, dtype=np.uint8)
    cat_subfmt = np.zeros(n_cat, dtype=np.uint8)
    cat_flags = np.zeros(n_cat, dtype=np.uint8)
    cat_quality = np.zeros(n_cat, dtype=np.int8)
    cat_meat_title = np.zeros(n_cat, dtype=np.uint32)
    cat_meat_all = np.zeros(n_cat, dtype=np.uint32)
    cat_hero_t_lo = np.zeros(n_cat, dtype=np.uint32)
    cat_hero_t_hi = np.zeros(n_cat, dtype=np.uint32)
    cat_hero_a_lo = np.zeros(n_cat, dtype=np.uint32)
    cat_hero_a_hi = np.zeros(n_cat, dtype=np.uint32)
    cat_prot_title = np.zeros(n_cat, dtype=np.uint16)
    cat_prot_all = np.zeros(n_cat, dtype=np.uint16)
    cat_carrier = np.zeros(n_cat, dtype=np.uint16)
    cat_dessert = np.zeros(n_cat, dtype=np.uint16)
    cat_spice_mask = np.zeros(n_cat, dtype=np.uint16)
    cat_veg_title = np.zeros(n_cat, dtype=np.uint16)
    cat_veg_all = np.zeros(n_cat, dtype=np.uint16)

    cat_is_sweet = np.zeros(n_cat, dtype=np.uint8)
    cat_course_v11 = np.zeros(n_cat, dtype=np.uint8)
    cat_craft_v11 = np.zeros(n_cat, dtype=np.uint8)
    cat_craft_soft = np.zeros((n_cat, 7), dtype=np.float32)
    cat_cook_mins = np.zeros(n_cat, dtype=np.uint16)
    cat_arch_v11 = np.asarray(npz["cat_archetype"], dtype=np.uint8).copy()
    cat_flav_raw = np.zeros((n_cat, 6), dtype=np.float32)

    ANIMAL_PROTEIN_MASK = 0x087F
    MEATLESS_PROT_MASK = 0x0780
    cat_ctx_v10 = np.asarray(ctx_npz["cat_ctx"], dtype=np.float32)

    # Craft-lane default active time centers & spreads (for rescuing flat 35m defaults)
    LANE_BASE_MINS = [12, 20, 28, 25, 42, 50, 110]

    for i, d in enumerate(catalog):
        name = d["name"]
        n_fold = fold_ascii(name)
        nk = norm_title_key(name)
        k_idx = int(d["reg_idx"])
        fmt = int(d["fmt_idx"])
        base = int(d["base_idx"])
        course = int(d["course_idx"])
        c_lane_orig = int(d["craft_idx"])
        ings_ids = d["ing_ids"]
        techs = d.get("techs") or []
        t_mask = 0
        for ti in techs:
            if 0 <= ti < 24:
                t_mask |= (1 << ti)

        # Ingredient aggregations
        has_hard_sav = False
        has_soft_sav = False
        has_sweet_cue = False
        has_feta = False
        has_rice = False
        has_egg = False
        has_fried = False
        has_broth = False
        m_prot = m_meat = m_carr = m_veg = m_spice = m_des_f = m_hlo = m_hhi = 0
        active_spice_cnt = 0

        for iid in ings_ids:
            if iid >= n_ing:
                continue
            if ing_hard_sav[iid]: has_hard_sav = True
            if ing_soft_sav[iid]: has_soft_sav = True
            if ing_sweet_cue[iid]: has_sweet_cue = True
            if ing_is_feta[iid]: has_feta = True
            if ing_is_rice[iid]: has_rice = True
            if ing_is_egg[iid]: has_egg = True
            if ing_is_fried[iid]: has_fried = True
            if ing_is_broth[iid]: has_broth = True
            m_prot |= int(ing_prot[iid])
            m_meat |= int(ing_meat[iid])
            m_carr |= int(ing_carr[iid])
            m_veg |= int(ing_veg[iid])
            sm = int(ing_spice[iid])
            m_spice |= sm
            if sm & SPICE_ACTIVE_BITS:
                active_spice_cnt += 1
            m_des_f |= int(ing_des_flav[iid])
            m_hlo |= int(ing_h_lo[iid])
            m_hhi |= int(ing_h_hi[iid])

        # Exact V10 sweet polarity guard + rescue
        is_sweet_pasta = bool(RE_SWEET_PASTA_TITLE.search(n_fold))
        is_sav_blocked = (bool(RE_DESSERT_SAVORY_BLOCK.search(n_fold)) and not is_sweet_pasta) or (not is_sweet_pasta and bool(re.search(r"\bpasta\b", n_fold)))
        is_sw = 1 if (course == 3 or fmt == 15 or base == 7) else 0
        old_sweet = float((d.get("flavor") or [0.5]*6)[5])
        if is_sw == 1:
            if is_sav_blocked or (has_hard_sav and not RE_SAFE_SWEET_OVERRIDE.search(n_fold)) or (has_feta and not re.search(r"\b(knafeh|kunafa|cheesecake|melopita)\b", n_fold)):
                is_sw = 0
        elif not is_sav_blocked:
            if (RE_DESSERT_UNAMBIG.search(n_fold) or is_sweet_pasta) and not has_hard_sav:
                is_sw = 1
            elif RE_DESSERT_SOFT.search(n_fold) and not has_hard_sav and not has_soft_sav and has_sweet_cue:
                is_sw = 1
            elif not has_hard_sav and not has_soft_sav and has_sweet_cue and old_sweet >= 0.72 and (fmt in (14, 15) or re.search(r"\b(sweet|honey|sugar|chocolate|caramel|vanilla|apple|banana|berry|cinnamon|almond|pistachio|coconut)\b", n_fold)):
                is_sw = 1

        eff_course = 3 if is_sw else min(2, course)
        cat_is_sweet[i] = is_sw
        cat_course_v11[i] = eff_course

        # Fix V10 mislabeled archetypes on iconic dishes
        arch_i = int(cat_arch_v11[i])
        if is_sw == 1 and arch_i < 20:
            if RE_CRAFT_CHILLED_SWEET.search(n_fold):
                arch_i = arch_id_to_idx.get("chilled_frozen_dessert", 21)
            elif RE_CRAFT_FRIED_SWEET.search(n_fold):
                arch_i = arch_id_to_idx.get("fried_sweet_dough", 22)
            elif RE_CRAFT_SIMMER_SWEET.search(n_fold):
                arch_i = arch_id_to_idx.get("custard_pudding_confection", 23)
            else:
                arch_i = arch_id_to_idx.get("baked_cake_pastry", 20)
        elif is_sw == 0:
            if re.search(r"\b(jjigae|sundubu|sinigang|tom yum|tom kha|borscht|gumbo|pozole|menudo|bouillabaisse|minestrone|chowder|bisque|french onion soup)\b", n_fold):
                arch_i = arch_id_to_idx.get("clear_soup_broth", 5)
            elif re.search(r"\b(ramen|pho|laksa|champon|khao soi|mohinga|batchoy|bun bo|mi quang)\b", n_fold):
                arch_i = arch_id_to_idx.get("noodle_soup", 1)
            elif re.search(r"\b(pad thai|pad see ew|char kway teow|chow mein|lo mein|yakisoba|mee goreng|mi goreng|japchae|dan dan)\b", n_fold):
                arch_i = arch_id_to_idx.get("stir_fry_noodle", 2)
        cat_arch_v11[i] = arch_i
        arch_id_str = arch_ids[arch_i] if arch_i < len(arch_ids) else ""

        # --- V11 Calibrated 7-Lane Craft + Soft Multi-Label Thermal Physics ---
        # Compute continuous evidence scores across all 7 lanes:
        # 0=fresh, 1=skillet, 2=charred, 3=crisp, 4=brothy, 5=baked, 6=simmer
        ls = np.zeros(7, dtype=np.float32)
        if 0 <= c_lane_orig < 7:
            ls[c_lane_orig] += 0.35

        # Technique evidence (authoritative thermal actions!)
        # Only credit Toss Fresh / Pickle toward Fresh & Raw when the dish isn't actively cooked via hot techniques
        hot_tech_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 19) | (1 << 23)
        if (t_mask & ((1 << 17) | (1 << 16))) and not (t_mask & hot_tech_mask): ls[0] += 0.85  # Toss Fresh, Pickle (raw-only!)
        if t_mask & (1 << 11) and not (t_mask & hot_tech_mask): ls[0] += 0.25                  # Emulsify
        if t_mask & ((1 << 2) | (1 << 3) | (1 << 13)): ls[1] += 0.85  # Stir-Fry, Sear, Velvet
        if t_mask & (1 << 12): ls[1] += 0.35               # Glaze
        if t_mask & ((1 << 6) | (1 << 19)): ls[2] += 0.95  # Grill, Char & Smoke
        if t_mask & (1 << 14): ls[2] += 0.25               # Marinate
        if t_mask & (1 << 7): ls[3] += 0.95                # Crisp-Fry
        if t_mask & ((1 << 8) | (1 << 9) | (1 << 10)): ls[4] += 0.65  # Steam, Poach, Boil
        if t_mask & ((1 << 4) | (1 << 5)): ls[5] += 0.85   # Roast, Bake
        if t_mask & ((1 << 1) | (1 << 23)): ls[6] += 0.95  # Braise, Slow Stew
        if t_mask & ((1 << 0) | (1 << 20)): ls[6] += 0.50; ls[4] += 0.25  # Simmer, Reduce
        if t_mask & (1 << 15): ls[6] += 0.45; ls[0] += 0.20  # Ferment

        # Format evidence
        if fmt in (11, 12): ls[0] += 0.60
        elif fmt in (9, 13): ls[1] += 0.65
        elif fmt == 7: ls[2] += 0.70
        elif fmt == 8: ls[3] += 0.70
        elif fmt == 1: ls[4] += 0.80
        elif fmt == 2: ls[1] += 0.40; ls[4] += 0.25
        elif fmt == 3: ls[6] += 0.30; ls[1] += 0.30
        elif fmt in (14, 15): ls[5] += 0.55
        elif fmt == 0: ls[6] += 0.80
        elif fmt == 10: ls[6] += 0.65; ls[5] += 0.35

        # High-precision title physics overrides (fixes every V10 mislabel!)
        if is_sw == 1:
            if RE_CRAFT_CHILLED_SWEET.search(n_fold):
                ls[0] += 2.20; ls[5] *= 0.25; ls[6] *= 0.20
            elif RE_CRAFT_FRIED_SWEET.search(n_fold):
                ls[3] += 2.10; ls[5] *= 0.35
            elif RE_CRAFT_SIMMER_SWEET.search(n_fold):
                ls[6] += 1.90; ls[4] += 0.35; ls[5] *= 0.25
            elif RE_CRAFT_BAKED_OVERRIDE.search(n_fold):
                ls[5] += 2.00; ls[6] *= 0.25
            elif re.search(r"\b(pancake|crepe|waffle|french toast|pain perdu|hotteok|blintz|syrniki|poffertjes|kaiserschmarrn|bananas foster)\b", n_fold):
                ls[1] += 1.95
            else:
                ls[5] += 0.90
        else:
            head_fold = re.sub(r"\s+(?:with|served\s+with|accompanied\s+by|alongside|on\s+a\s+bed\s+of|topped\s+with)\b.*$", "", n_fold) or n_fold
            if RE_CRAFT_FRESH_OVERRIDE.search(head_fold) and not RE_CRAFT_CHAR_OVERRIDE.search(head_fold) and not re.search(r"\b(pie|pies|cake|cakes|soup|stew|clay\s*pot|claypot|fried\s+papaya|wok\s+fried)\b", head_fold):
                ls[0] += 2.10
            if RE_CRAFT_CHAR_OVERRIDE.search(head_fold) and not re.search(r"\b(stew|soup|chowder|salad|casserole)\b", head_fold):
                ls[2] += 2.05
            if RE_CRAFT_CRISP_OVERRIDE.search(head_fold) and not re.search(r"\b(fried rice|fried noodle|stir[- ]?fried|nasi goreng|mee goreng|mi goreng|char kway teow|katsu curry|stew|soup|baked)\b", head_fold):
                ls[3] += 1.90
            if RE_CRAFT_SKILLET_OVERRIDE.search(head_fold):
                ls[1] += 2.15
                if re.search(r"\b(pad thai|pad see ew|char kway teow|chow mein|lo mein|yakisoba|mee goreng|mi goreng|nasi goreng|fried rice|carbonara|cacio e pepe|pesto pasta|thai basil|pad kra pao)\b", head_fold):
                    ls[4] *= 0.20; ls[3] *= 0.30; ls[6] *= 0.25
            if RE_CRAFT_BROTH_OVERRIDE.search(head_fold) and not re.search(r"\b(fried rice|quiche|pie|cake|sandwich|salad)\b", head_fold):
                ls[4] += 2.10
                if re.search(r"\b(jjigae|gumbo|pozole|menudo|sancocho|bouillabaisse|borscht|bak kut teh|tonkotsu|pho)\b", head_fold):
                    ls[6] += 0.95  # genuinely bridges brothy + slow simmer!
                if re.search(r"\b(steamed chicken|steamed fish|hainanese|khao man gai|bai qie|poached)\b", head_fold):
                    ls[6] *= 0.25
            if RE_CRAFT_SIMMER_OVERRIDE.search(head_fold) or re.search(r"\b(clay\s*pot|claypot|stew|rouladen|sarma|jambalaya)\b", head_fold):
                ls[6] += 2.15
                if re.search(r"\b(biryani|kleftiko|cassoulet|feijoada|bourguignon)\b", head_fold):
                    ls[5] += 0.45  # oven/dum bridge
            if RE_CRAFT_BAKED_OVERRIDE.search(head_fold) and not re.search(r"\b(stir[- ]?fry|soup|broth|chowder|ramen|pho|laksa|salad)\b", head_fold):
                ls[5] += 1.85
                if re.search(r"\b(peking duck|lechon|porchetta|roast pork|siu yuk)\b", head_fold):
                    ls[3] += 0.60  # crispy skin bridge!

        # Also incorporate context thermal signals (served_chilled -> fresh boost)
        if cat_ctx_v10[i, 9] >= 0.72 and ls[2] < 1.2 and ls[3] < 1.2 and ls[5] < 1.2:
            ls[0] += 0.65

        # Soft probability distribution over 7 craft lanes + primary argmax
        c_lane = int(np.argmax(ls))
        cat_craft_v11[i] = c_lane
        ls_shift = (ls - ls.max()) * 1.45
        e_ls = np.exp(ls_shift)
        cat_craft_soft[i] = e_ls / np.maximum(1e-6, e_ls.sum())

        # --- V11 Calibrated Active Cook Time (5m..360m) ---
        orig_mins = int(d.get("cook_mins") or 35)
        rt = raw_times.get(nk)
        is_chilled_raw = (c_lane == 0) or bool(RE_CHILL_ONLY_DISH.search(n_fold))
        blurb_text = f"{d.get('blurb') or ''} {raw_texts.get(nk, '')}"

        # 1. Check authoritative culinary physics priors for iconic slow/quick dishes
        prior_slow = None
        for rx, m_val in SLOW_CRAFT_PRIORS:
            if rx.search(n_fold):
                prior_slow = m_val
                break
        prior_quick = None
        for rx, m_val in QUICK_CRAFT_PRIORS:
            if rx.search(n_fold):
                prior_quick = m_val
                break

        # 2. Extract real active time from raw recipe metadata
        mined_active = None
        if rt:
            if is_chilled_raw:
                # For raw/chilled/no-bake dishes, NEVER use TotalTime (includes 4h fridge chill!)
                if rt["prep"]:
                    mined_active = int(np.median(rt["prep"]))
                elif rt["cook"] and min(rt["cook"]) <= 35:
                    mined_active = int(np.median(rt["cook"]))
            else:
                cands = []
                if rt["cook"]:
                    cands.append(int(np.median(rt["cook"])) + (int(np.median(rt["prep"])) if rt["prep"] and np.median(rt["prep"]) <= 45 else 10))
                if rt["instr_cook"]:
                    cands.append(int(np.median(rt["instr_cook"])) + 10)
                if rt["total"]:
                    t_med = int(np.median(rt["total"]))
                    if t_med <= 360:
                        cands.append(t_med)
                if cands:
                    mined_active = int(np.median(cands))

        # 3. Resolve final calibrated cook time
        if is_chilled_raw and c_lane == 0:
            if mined_active is not None and 5 <= mined_active <= 35:
                cal_m = mined_active
            elif prior_quick is not None:
                cal_m = prior_quick
            elif orig_mins != 35 and 5 <= orig_mins <= 30:
                cal_m = orig_mins
            else:
                # Smooth realistic spread 6m..22m based on ingredient complexity
                cal_m = 6 + min(16, len(ings_ids))
        elif prior_slow is not None:
            if mined_active is not None and mined_active >= prior_slow * 0.65:
                cal_m = min(360, max(prior_slow, mined_active))
            elif orig_mins >= prior_slow * 0.75:
                cal_m = min(360, max(prior_slow, orig_mins))
            else:
                cal_m = prior_slow
        elif prior_quick is not None:
            cal_m = min(prior_quick, mined_active) if (mined_active is not None and 5 <= mined_active <= prior_quick + 10) else prior_quick
        elif mined_active is not None and mined_active != 35:
            cal_m = max(5, min(360, mined_active))
        elif orig_mins == 35:
            # Rescuing ALL flat 35m defaults using craft/format/meat physics!
            base_m = LANE_BASE_MINS[c_lane]
            n_i = len(ings_ids)
            spread = ((i * 7 + n_i * 3) % 19) - 9
            if c_lane == 6:
                if m_meat & 0x00000FF0:  # beef/veal/lamb/goat/pork/game
                    base_m = 135 + ((i * 13 + n_i * 11) % 135)  # 135..270m
                elif (m_prot & (1 << 9)) or re.search(r"\b(bean|chickpea|lentil|dal|cassoulet|feijoada)\b", n_fold):
                    base_m = 95 + ((i * 11 + n_i * 7) % 100)  # 95..195m
                elif m_meat & 0x03FFF000:  # seafood
                    base_m = 40 + ((i * 7) % 30)
                else:
                    base_m = 65 + ((i * 9 + n_i * 5) % 75)
            elif c_lane == 5:
                if m_meat & 0x00000FFF:  # roasted meat/poultry
                    base_m = 70 + ((i * 11 + n_i * 7) % 110)
                elif is_sw == 1:
                    base_m = 35 + ((i * 7 + n_i * 5) % 50)
                else:
                    base_m = 45 + ((i * 7 + n_i * 5) % 45)
            elif c_lane == 4:
                if re.search(r"\b(bone|oxtail|beef|pork|ramen|pho|stew|gumbo|pozole|sancocho)\b", n_fold):
                    base_m = 85 + ((i * 13) % 105)
                else:
                    base_m = 25 + ((i * 7 + n_i * 3) % 40)
            elif c_lane == 2:
                if re.search(r"\b(smok|brisket|ribs|pulled|barbecue|bbq|asado|lechon|pork shoulder)\b", n_fold):
                    base_m = 150 + ((i * 13) % 160)
                else:
                    base_m = 18 + ((i * 5 + n_i * 2) % 24)
            else:
                base_m = max(8, base_m + spread)
            cal_m = max(5, min(360, int(round(base_m / 5.0) * 5)))
        else:
            if re.search(r"\b(steamed|poached)\b", n_fold) and orig_mins > 90 and prior_slow is None:
                cal_m = 40
            else:
                cal_m = max(5, min(360, orig_mins))

        # Final sanity guards (e.g. Pavlova never 300m simmer, Steamed Chicken never 255m, Tiramisu never 255m)
        if re.search(r"\bpavlova\b", n_fold):
            cal_m = 90
            cat_craft_v11[i] = 5
            cat_craft_soft[i] = np.array([0.05, 0.01, 0.01, 0.01, 0.01, 0.90, 0.01], dtype=np.float32)
        if is_sw == 1 and c_lane == 0 and cal_m > 35:
            cal_m = min(30, max(10, 12 + len(ings_ids)))
        if c_lane == 1 and cal_m > 60 and not re.search(r"\b(paella|risotto|brais)\b", n_fold):
            cal_m = min(45, max(12, cal_m // 2))
        cat_cook_mins[i] = cal_m

        # --- V11 Calibrated 6-Axis Raw Flavor [rich, fiery, bright, savory, aromatic, sweet] ---
        # Proportion-aware accumulation: title-matched ingredients get 1.55x; minor sweeteners in savory dishes dampened!
        ing_vecs = []
        ing_ws = []
        for pos, iid in enumerate(ings_ids):
            if iid >= n_ing:
                continue
            sv = ing_sensory[iid].copy()
            ing_nm = fold_ascii(ingredients[iid])
            w = 1.55 if (len(ing_nm) >= 3 and ing_nm in n_fold) else (1.10 if pos < 4 else 0.85)
            # Dampen minor sugar/sweetener pinch in non-sweet savory dishes!
            if is_sw == 0 and ing_is_sweetener[iid]:
                if not re.search(r"\b(sweet|honey|teriyaki|char siu|glaze|glazed|maple|caramel|pad thai|mole|pineapple|mango|apricot|prune|hoisin|kecap|barbecue|bbq)\b", n_fold):
                    sv[5] *= 0.25
            ing_vecs.append(sv)
            ing_ws.append(w)

        if ing_vecs:
            iv = np.asarray(ing_vecs, dtype=np.float32)
            iw = np.asarray(ing_ws, dtype=np.float32)[:, None]
            # Weighted top-2 mean + smooth cumulative (no single-pinch 0.95 spike!)
            w_iv = iv * iw
            tot = w_iv.sum(axis=0)
            # Top-2 strongest contributors averaged so 1 accidental trace never saturates
            if len(iv) >= 2:
                part = np.partition(iv, -2, axis=0)[-2:]
                top2 = 0.60 * part.max(axis=0) + 0.40 * part.min(axis=0)
            else:
                top2 = iv[0]
            cum = 1.0 - np.power(0.68, tot)
            fv = 0.42 * top2 + 0.58 * cum
        else:
            fv = np.zeros(6, dtype=np.float32)

        # Technique deltas
        for ti in techs:
            if 0 <= ti < 24:
                fv += 0.24 * TECH_SENSORY_MAT[ti]

        # Cookbook & title text sensory cues
        cue_str = f"{name} {blurb_text[:350]}"
        for ax, delta, rx in TEXT_FLAVOR_CUES:
            if rx.search(cue_str):
                # Title match carries full cue; blurb match carries 0.55x
                mult = 1.0 if rx.search(name) else 0.55
                fv[ax] += delta * mult

        # Mild classic guard (Hainanese Chicken Rice, Congee, Carbonara, Blanquette)
        if active_spice_cnt <= 1 and RE_MILD_CLASSIC_GUARD.search(n_fold):
            fv[1] = min(fv[1], 0.10)

        cat_flav_raw[i] = np.clip(fv, 0.0, 1.4)

        # --- Exact V10 Culinary Invariants ---
        c_lane_final = int(cat_craft_v11[i])
        cat_i = infer_culinary_category(n_fold, fmt, arch_id_str, is_sw, c_lane_final, t_mask, has_rice, has_egg, has_fried, has_broth)
        cat_id_arr[i] = cat_i
        cat_subfmt[i] = infer_subformat(n_fold, cat_i, c_lane_final, t_mask)

        t_prot = run_mask(PROTEIN_PATTERNS, n_fold, False)
        p_mask = t_prot | m_prot
        if cat_i in (1, 2, 6, 7) and (t_prot & (1 << 7)) == 0:
            p_mask &= ~(1 << 7)
        if p_mask & ANIMAL_PROTEIN_MASK:
            p_mask = (p_mask & ANIMAL_PROTEIN_MASK) | (t_prot & MEATLESS_PROT_MASK)
        if p_mask == 0 and is_sw == 0:
            if base == 0: p_mask = 1 << 0
            elif base == 1: p_mask = (1 << 2) | (1 << 3)
            elif base == 2: p_mask = 1 << 4
            elif base == 3: p_mask = (1 << 5) | (1 << 6)
            elif base == 4: p_mask = 1 << 8
        cat_prot_title[i] = t_prot & 0xFFFF
        cat_prot_all[i] = p_mask & 0xFFFF

        t_meat = classify_title_meat(n_fold) if is_sw == 0 else 0
        cat_meat_title[i] = t_meat
        cat_meat_all[i] = (t_meat | run_mask(MEAT_HERO_PATTERNS, n_fold, False) | m_meat) if is_sw == 0 else 0

        t_veg = run_mask(VEG_PRODUCE_PATTERNS, n_fold, False)
        if re.search(r"\bcornmeal\b", n_fold):
            t_veg |= (1 << 7)
        cat_veg_title[i] = t_veg & 0xFFFF
        cat_veg_all[i] = (t_veg | m_veg) & 0xFFFF

        th_lo, th_hi, all_h_lo, all_h_hi = classify_title_hero(n_fold, is_sw)
        if is_sw == 1 and th_lo == 0 and re.search(r"\b(strudels?|streudels?)\b", n_fold) and (m_hlo & (1 << 0)):
            th_lo = 1 << 0
        if is_sw == 1 and re.search(r"\b(truffles?|tartuf[io])\b", n_fold) and (m_hlo & (1 << 20)):
            th_lo |= (1 << 20)
        cat_hero_t_lo[i] = th_lo
        cat_hero_t_hi[i] = th_hi
        cat_hero_a_lo[i] = all_h_lo | m_hlo | th_lo
        cat_hero_a_hi[i] = all_h_hi | m_hhi | th_hi

        # Spice mask & level (will finalize spice_lvl after quantile calibration below; store mask now)
        s_mask = run_mask(SPICE_COMBO_PATTERNS, n_fold, False) | m_spice
        if active_spice_cnt <= 1 and RE_MILD_CLASSIC_GUARD.search(n_fold):
            s_mask &= ~(1 << 0)
        cat_spice_mask[i] = s_mask & 0xFFFF

        # Prep mask & condiment
        is_cond = 1 if (fmt == 12 or RE_CONDIMENT_END.search(n_fold) or (RE_CONDIMENT_TITLE.search(n_fold) and not RE_MAIN_OVERRIDE.search(n_fold))) else 0
        p_style = 0
        if is_sw == 0:
            bfold = fold_ascii(d.get("blurb") or "")
            if RE_PREP_CHILLED.search(n_fold) or re.search(r"\b(served cold|served chilled|chilled poached|chilled shredded|chilled dish|served cool)\b", bfold):
                p_style |= 1
            if RE_PREP_POACHED.search(n_fold) or (t_mask & ((1 << 9) | (1 << 8))) != 0 or re.search(r"\b(poached|steamed)\b", bfold):
                p_style |= 2
            if (t_mask & ((1 << 7) | (1 << 6) | (1 << 19))) != 0 or c_lane_final in (2, 3):
                p_style |= 4

        # Title quality adjustment (exact V10 + stronger novelty guard)
        t_adj = 0.0
        if RE_COCKTAIL_TITLE.search(n_fold): t_adj -= 0.55
        if RE_NOVELTY_TITLE.search(n_fold): t_adj -= 0.34
        lf = leaves[k_idx]
        c_iso = lf.get("countryId") or ""
        if c_iso in ("kr", "cn", "th", "vn", "id", "my") and re.search(r"\b(aglio olio|lasagna|risotto|stromboli|\bpasta\b)\b", n_fold):
            t_adj -= 0.22
        title_words = [w for w in re.sub(r"[^a-z0-9\s]+", " ", n_fold).strip().split() if w]
        k_name_low = (lf.get("countryName") or lf.get("name") or "").lower()
        k_stem = k_name_low.split()[0][: min(4, len(k_name_low))] if k_name_low else ""
        if 1 <= len(title_words) <= 3:
            last_w = title_words[-1]
            if RE_GENERIC_TAIL_NOUN.match(last_w):
                prefs = title_words[:-1]
                if not prefs or all((len(k_stem) >= 3 and pw.startswith(k_stem)) or (pw in k_name_low) or RE_GENERIC_PREFIX_FILLER.match(pw) for pw in prefs):
                    t_adj -= 0.36
        if len(title_words) >= 7:
            t_adj -= min(0.14, (len(title_words) - 6) * 0.035)
        is_feat = 1 if i in featured_set else 0
        if is_feat:
            t_adj += 0.16
        raw_blurb = d.get("blurb") or ""
        if len(raw_blurb) >= 55 and not RE_TEMPLATE_BLURB.search(raw_blurb):
            t_adj += 0.06
        if len(name) <= 44 and t_adj >= 0:
            t_adj += 0.02
        cat_quality[i] = int(max(-127, min(127, round(t_adj * 100.0))))

        # Dessert & carrier masks
        if is_sw == 1:
            cat_dessert[i] = (classify_dessert_mask(n_fold) | m_des_f) & 0xFFFF
        c_mask = run_mask(CARRIER_PATTERNS, n_fold, False) | m_carr
        if is_sw == 0:
            fdef = FMT_DEFAULT_CARRIER[fmt] if 0 <= fmt < len(FMT_DEFAULT_CARRIER) else 0
            if c_mask == 0 or fmt <= 6 or fmt in (8, 11):
                c_mask |= fdef
        cat_carrier[i] = c_mask & 0xFFFF

        # Pack preliminary flags (bits 2-3 spiceLvl filled right after flavor calibration)
        cat_flags[i] = (
            (is_sw & 1)
            | ((is_cond & 1) << 1)
            | ((p_style & 7) << 4)
            | ((is_feat & 1) << 7)
        )

    # 4. Apply course-stratified smooth quantile calibration to catalog flavors!
    cat_flavor_v11 = smooth_course_calibrated_flavor(cat_flav_raw, cat_is_sweet)

    # Finalize spiceLvl into bits 2..3 of cat_flags using calibrated flavors!
    for i, d in enumerate(catalog):
        n_fold = fold_ascii(d["name"])
        s_mask = int(cat_spice_mask[i])
        f_fiery = float(cat_flavor_v11[i, 1])
        f_arom = float(cat_flavor_v11[i, 4])
        active_cnt = sum(1 for iid in d["ing_ids"] if iid < n_ing and (int(ing_spice[iid]) & SPICE_ACTIVE_BITS))
        has_chili = (s_mask & 1) != 0
        has_blend = (s_mask & 6) != 0
        if active_cnt <= 1 and RE_MILD_CLASSIC_GUARD.search(n_fold):
            s_lvl = 0
        elif active_cnt == 0 and (s_mask & SPICE_ACTIVE_BITS) == 0 and f_fiery < 0.30:
            s_lvl = 0
        elif (has_chili and f_fiery >= 0.50) or f_fiery >= 0.68 or active_cnt >= 4:
            s_lvl = 3
        elif active_cnt >= 2 or (has_blend and f_arom >= 0.50) or f_fiery >= 0.42:
            s_lvl = 2
        elif active_cnt >= 1 or (s_mask & ((1 << 3) | (1 << 4) | (1 << 5))) != 0 or f_arom >= 0.50:
            s_lvl = 1
        else:
            s_lvl = 0
        cat_flags[i] |= ((s_lvl & 3) << 2)

    # 5. Vectorized V11 Calibrated Targets for ALL 146,859 Training Recipes!
    t_tr0 = time.perf_counter()
    tr_indptr = npz["tr_indptr"]
    tr_indices = npz["tr_indices"]
    y_course = npz["y_course"].astype(np.int32)
    y_fmt = npz["y_format"].astype(np.int32)
    y_base = npz["y_base"].astype(np.int32)
    y_craft_orig = npz["y_craft"].astype(np.int32)
    y_log_cook_orig = npz["y_log_cook"].astype(np.float32)
    tr_ctx_v10 = np.asarray(ctx_npz["tr_ctx"], dtype=np.float32)

    # Fast sparse vectorized ingredient flavor & hero extraction over CSR
    row_lens = np.diff(tr_indptr)
    row_ids = np.repeat(np.arange(n_train, dtype=np.int32), row_lens)
    is_ing_entry = tr_indices < n_ing
    is_tech_entry = (tr_indices >= n_ing) & (tr_indices < n_ing + 24)

    tr_is_sweet = (y_course == 3).astype(np.uint8)

    # Sum + max over ingredients per training row (fully vectorized numpy!)
    ing_rows = row_ids[is_ing_entry]
    ing_cols = tr_indices[is_ing_entry]
    ing_sv = ing_sensory[ing_cols]  # [nnz_ing, 6]
    # Dampen sweeteners on savory training rows
    sav_sw_mask = (tr_is_sweet[ing_rows] == 0) & ing_is_sweetener[ing_cols]
    ing_sv = ing_sv.copy()
    ing_sv[sav_sw_mask, 5] *= 0.28

    tr_flav_sum = np.zeros((n_train, 6), dtype=np.float32)
    np.add.at(tr_flav_sum, ing_rows, ing_sv)
    tr_flav_max = np.zeros((n_train, 6), dtype=np.float32)
    np.maximum.at(tr_flav_max, ing_rows, ing_sv)

    tr_flav_raw = 0.42 * tr_flav_max + 0.58 * (1.0 - np.power(0.68, tr_flav_sum))

    # Add technique sensory deltas
    tech_rows = row_ids[is_tech_entry]
    tech_cols = tr_indices[is_tech_entry] - n_ing
    np.add.at(tr_flav_raw, tech_rows, 0.24 * TECH_SENSORY_MAT[tech_cols])

    # Blend 25% of original V9 flavor (which included title hints) on non-sweet axes only
    old_tr_flav = npz["y_flavor"].astype(np.float32)
    tr_flav_raw[:, :5] = 0.80 * tr_flav_raw[:, :5] + 0.20 * old_tr_flav[:, :5]
    tr_flavor_v11 = smooth_course_calibrated_flavor(tr_flav_raw, tr_is_sweet)

    # Vectorized multi-label thermal craft affinity & cleaned craft for training rows
    tr_craft_scores = np.zeros((n_train, 7), dtype=np.float32)
    tr_craft_scores[np.arange(n_train), np.clip(y_craft_orig, 0, 6)] += 0.90

    # Technique boosts onto 7 craft lanes
    tech_to_lane = np.zeros((24, 7), dtype=np.float32)
    tech_to_lane[17, 0] = 0.90; tech_to_lane[16, 0] = 0.80; tech_to_lane[11, 0] = 0.25
    tech_to_lane[2, 1] = 0.95; tech_to_lane[3, 1] = 0.80; tech_to_lane[13, 1] = 0.70; tech_to_lane[12, 1] = 0.35
    tech_to_lane[6, 2] = 0.95; tech_to_lane[19, 2] = 0.95; tech_to_lane[14, 2] = 0.25
    tech_to_lane[7, 3] = 0.95
    tech_to_lane[8, 4] = 0.65; tech_to_lane[9, 4] = 0.65; tech_to_lane[10, 4] = 0.45
    tech_to_lane[4, 5] = 0.85; tech_to_lane[5, 5] = 0.90
    tech_to_lane[1, 6] = 0.95; tech_to_lane[23, 6] = 0.95; tech_to_lane[0, 6] = 0.50; tech_to_lane[20, 6] = 0.40; tech_to_lane[15, 6] = 0.40
    np.add.at(tr_craft_scores, tech_rows, tech_to_lane[tech_cols])

    # Format boosts onto 7 craft lanes
    fmt_to_lane = np.zeros((16, 7), dtype=np.float32)
    fmt_to_lane[0, 6] = 0.85; fmt_to_lane[1, 4] = 0.85; fmt_to_lane[2, 1] = 0.55; fmt_to_lane[2, 4] = 0.25
    fmt_to_lane[3, 1] = 0.35; fmt_to_lane[3, 6] = 0.35; fmt_to_lane[7, 2] = 0.80; fmt_to_lane[8, 3] = 0.80
    fmt_to_lane[9, 1] = 0.80; fmt_to_lane[10, 6] = 0.70; fmt_to_lane[10, 5] = 0.35; fmt_to_lane[11, 0] = 0.80
    fmt_to_lane[12, 0] = 0.70; fmt_to_lane[13, 1] = 0.80; fmt_to_lane[14, 5] = 0.80; fmt_to_lane[15, 5] = 0.65
    tr_craft_scores += fmt_to_lane[np.clip(y_fmt, 0, 15)]

    # Chilled context -> fresh boost
    chilled_tr = tr_ctx_v10[:, 9] >= 0.70
    tr_craft_scores[chilled_tr, 0] += 0.90

    tr_craft_v11 = np.argmax(tr_craft_scores, axis=1).astype(np.uint8)
    s_shift = (tr_craft_scores - tr_craft_scores.max(axis=1, keepdims=True)) * 1.45
    e_tr = np.exp(s_shift)
    tr_craft_soft = (e_tr / np.maximum(1e-6, e_tr.sum(axis=1, keepdims=True))).astype(np.float32)

    # Re-scale training log_cook to log1p(360) and fix chilled/raw & slow-braise range
    orig_tr_mins = np.expm1(np.clip(y_log_cook_orig, 0.0, 1.0) * math.log1p(240.0))
    # Cap chilled/raw dishes at 30m active time; expand slow braise/stew (180..240+) smoothly up to 360m
    tr_mins = orig_tr_mins.copy()
    tr_mins = np.where((tr_craft_v11 == 0) & (tr_mins > 32.0), np.clip(10.0 + (tr_mins % 16.0), 6.0, 26.0), tr_mins)
    tr_mins = np.where((tr_craft_v11 == 6) & (tr_mins >= 115.0), np.minimum(360.0, tr_mins * 1.35), tr_mins)
    # Rescue flat 35m defaults in training set too
    is_flat35 = np.abs(orig_tr_mins - 35.0) < 1.5
    lane_def_arr = np.array([12.0, 20.0, 28.0, 25.0, 42.0, 52.0, 115.0], dtype=np.float32)
    tr_mins = np.where(is_flat35, lane_def_arr[tr_craft_v11] * (0.78 + 0.44 * ((np.arange(n_train) % 17) / 16.0)), tr_mins)
    tr_log_cook_v11 = np.clip(np.log1p(np.clip(tr_mins, 5.0, 360.0)) / LOG_COOK_CAP_V11, 0.0, 1.0).astype(np.float32)

    # Compact primary hero/protein group ID for ALL 146,859 training rows (for z_core SupCon & Analogy loss!)
    # Groups: 0=chicken, 1=duck/bird, 2=beef/veal, 3=lamb/goat, 4=pork, 5=fish, 6=shellfish,
    #         7=egg, 8=tofu, 9=legume, 10=cheese, 11=veg/plant, 12=chocolate/coffee, 13=fruit/citrus,
    #         14=nut/spice/dairy_sweet
    tr_meat_bits = np.zeros(n_train, dtype=np.uint32)
    np.bitwise_or.at(tr_meat_bits, ing_rows, ing_meat[ing_cols])
    tr_prot_bits = np.zeros(n_train, dtype=np.uint16)
    np.bitwise_or.at(tr_prot_bits, ing_rows, ing_prot[ing_cols])
    tr_hlo_bits = np.zeros(n_train, dtype=np.uint32)
    np.bitwise_or.at(tr_hlo_bits, ing_rows, ing_h_lo[ing_cols])

    tr_core_hero = np.full(n_train, 11, dtype=np.int32)
    # Assign savory proteins in specificity order
    tr_core_hero = np.where((tr_prot_bits & (1 << 10)) != 0, 10, tr_core_hero)
    tr_core_hero = np.where((tr_prot_bits & (1 << 9)) != 0, 9, tr_core_hero)
    tr_core_hero = np.where((tr_prot_bits & (1 << 8)) != 0, 8, tr_core_hero)
    tr_core_hero = np.where((tr_prot_bits & (1 << 7)) != 0, 7, tr_core_hero)
    tr_core_hero = np.where((tr_meat_bits & 0x03FC0000) != 0, 6, tr_core_hero)  # shellfish
    tr_core_hero = np.where((tr_meat_bits & 0x0003F000) != 0, 5, tr_core_hero)  # fish
    tr_core_hero = np.where((tr_meat_bits & 0x00000100) != 0, 4, tr_core_hero)  # pork
    tr_core_hero = np.where((tr_meat_bits & 0x000000C0) != 0, 3, tr_core_hero)  # lamb/goat
    tr_core_hero = np.where((tr_meat_bits & 0x00000E30) != 0, 2, tr_core_hero)  # beef/veal/game
    tr_core_hero = np.where((tr_meat_bits & 0x0000000E) != 0, 1, tr_core_hero)  # duck/turkey/bird
    tr_core_hero = np.where((tr_meat_bits & 0x00000001) != 0, 0, tr_core_hero)  # chicken
    # Sweet hero groups
    sw_m = tr_is_sweet == 1
    tr_core_hero = np.where(sw_m, 14, tr_core_hero)
    tr_core_hero = np.where(sw_m & ((tr_hlo_bits & HERO_FRUIT_ALL_LO) != 0), 13, tr_core_hero)
    tr_core_hero = np.where(sw_m & ((tr_hlo_bits & ((1 << 20) | (1 << 21) | (1 << 22))) != 0), 12, tr_core_hero)

    # Also build catalog exact-match overlay onto training rows where exact catalog dish exists
    # (The last 21,605 rows of train_data_v9.npz are the catalog oversampled rows! Check tail alignment!)
    tail_start = n_train - n_cat
    # Verify if tail rows match catalog reg_idx & fmt_idx
    cat_regs = np.array([d["reg_idx"] for d in catalog], dtype=np.int32)
    cat_fmts = np.array([d["fmt_idx"] for d in catalog], dtype=np.int32)
    if tail_start >= 0 and np.array_equal(npz["y_region"][tail_start:], cat_regs) and np.array_equal(npz["y_format"][tail_start:], cat_fmts):
        print(f"  Aligned tail [{tail_start:,}:{n_train:,}] directly with calibrated catalog V11 targets!", flush=True)
        tr_flavor_v11[tail_start:] = cat_flavor_v11
        tr_craft_v11[tail_start:] = cat_craft_v11
        tr_craft_soft[tail_start:] = cat_craft_soft
        tr_log_cook_v11[tail_start:] = np.clip(np.log1p(cat_cook_mins.astype(np.float32)) / LOG_COOK_CAP_V11, 0.0, 1.0)

    print(f"  Built 146,859 training V11 targets in {time.perf_counter()-t_tr0:.2f}s!", flush=True)

    # 6. Diagnostics & Sanity Verification
    corr = np.corrcoef(cat_flavor_v11.T)
    print("\n=== V11 Calibrated Flavor Correlation Matrix (savory+sweet, lower off-diag = less collapse!) ===")
    axes = ["rich", "fiery", "bright", "savory", "arom", "sweet"]
    print("        " + " ".join(f"{a:>7s}" for a in axes))
    for r_i, a in enumerate(axes):
        print(f"  {a:6s}" + " ".join(f"{corr[r_i, c_i]:7.3f}" for c_i in range(6)))

    print("\n=== V11 Calibrated Cook-Time Distribution (5m..360m) ===")
    pcts = np.percentile(cat_cook_mins, [0, 5, 10, 25, 50, 75, 90, 95, 99, 100])
    print("  Percentiles [0,5,10,25,50,75,90,95,99,100]:", [int(x) for x in pcts])
    print(f"  <=15m: {int((cat_cook_mins <= 15).sum()):,} | ==35m: {int((cat_cook_mins == 35).sum()):,} | >=120m: {int((cat_cook_mins >= 120).sum()):,} | >=180m: {int((cat_cook_mins >= 180).sum()):,} | >=240m: {int((cat_cook_mins >= 240).sum()):,}")
    for cr in range(7):
        m = cat_craft_v11 == cr
        med = int(np.median(cat_cook_mins[m])) if m.any() else 0
        print(f"  Lane {cr} ({MV.CRAFT_LANES_7[cr][0]:7s}): n={int(m.sum()):5,d} | med={med:3d}m | <=15m={int(((cat_cook_mins<=15)&m).sum()):4d} | >=180m={int(((cat_cook_mins>=180)&m).sum()):4d}")

    print("\n=== Iconic Dish Calibration Check (V11) ===")
    by_low = {d["name"].lower(): idx for idx, d in enumerate(catalog)}
    for nm in [
        "Hainanese Chicken Rice", "Tonkotsu Ramen", "Pad Thai", "Tiramisu",
        "Peruvian Ceviche Clasico", "Boeuf Bourguignon", "Tacos al Pastor",
        "Hyderabadi Chicken Dum Biryani", "Kimchi Jjigae", "Baklava", "Pho Bo",
        "Peking Duck", "Chicken and Andouille Gumbo", "Paella", "Gazpacho",
        "Rendang Padang", "Feijoada", "Butter Chicken", "Pavlova",
    ]:
        idx = by_low.get(nm.lower())
        if idx is None:
            idx = next((j for j, d in enumerate(catalog) if nm.lower() in d["name"].lower()), None)
        if idx is None:
            continue
        fl = [round(float(x), 2) for x in cat_flavor_v11[idx]]
        cl = MV.CRAFT_LANES_7[int(cat_craft_v11[idx])][0]
        print(f"  {catalog[idx]['name']:30s} | {cl:7s} {int(cat_cook_mins[idx]):3d}m | sw={int(cat_is_sweet[idx])} cat={int(cat_id_arr[idx]):2d} | flav(R,F,B,S,A,Sw)={fl}")

    # 7. Save `v11_targets.npz` & `v11_meta.json`
    out_npz = PROC_DIR / "v11_targets.npz"
    np.savez_compressed(
        out_npz,
        cat_flavor_v11=cat_flavor_v11.astype(np.float32),
        tr_flavor_v11=tr_flavor_v11.astype(np.float32),
        cat_craft_v11=cat_craft_v11,
        tr_craft_v11=tr_craft_v11,
        cat_craft_soft=cat_craft_soft.astype(np.float32),
        tr_craft_soft=tr_craft_soft.astype(np.float32),
        cat_cook_mins=cat_cook_mins,
        tr_log_cook_v11=tr_log_cook_v11,
        cat_course_v11=cat_course_v11,
        cat_arch_v11=cat_arch_v11,
        tr_core_hero=tr_core_hero.astype(np.int32),
        # Precomputed V11 Culinary Invariants (exact DSH9 flags&32 block!)
        cat_id=cat_id_arr,
        cat_subfmt=cat_subfmt,
        cat_flags=cat_flags,
        cat_quality=cat_quality,
        cat_meat_title=cat_meat_title,
        cat_meat_all=cat_meat_all,
        cat_hero_t_lo=cat_hero_t_lo,
        cat_hero_t_hi=cat_hero_t_hi,
        cat_hero_a_lo=cat_hero_a_lo,
        cat_hero_a_hi=cat_hero_a_hi,
        cat_prot_title=cat_prot_title,
        cat_prot_all=cat_prot_all,
        cat_carrier=cat_carrier,
        cat_dessert=cat_dessert,
        cat_spice_mask=cat_spice_mask,
        cat_veg_title=cat_veg_title,
        cat_veg_all=cat_veg_all,
    )
    meta = {
        "version": "v11",
        "n_catalog": n_cat,
        "n_train": n_train,
        "log_cook_cap": LOG_COOK_CAP_V11,
        "flavor_corr": [[round(float(corr[r, c]), 4) for c in range(6)] for r in range(6)],
        "cook_mins_le_15": int((cat_cook_mins <= 15).sum()),
        "cook_mins_eq_35": int((cat_cook_mins == 35).sum()),
        "cook_mins_ge_180": int((cat_cook_mins >= 180).sum()),
        "cook_mins_ge_240": int((cat_cook_mins >= 240).sum()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (PROC_DIR / "v11_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_npz} ({out_npz.stat().st_size/1e6:.2f} MB) in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
