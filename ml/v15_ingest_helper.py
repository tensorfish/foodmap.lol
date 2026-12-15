#!/usr/bin/env python3
"""
FlavorNet-V15 Shared Dish Ingestion, Classification & DSH9 Synthesis Helper
(Pure Python 3 stdlib only; shared by Rounds 6-21 backfill & enrichment scripts)

Guarantees 100% V15 invariants on every newly added or updated dish:
  - Strictly active non-dead `atlas.ingredients` IDs (>= 4 unique ings for new dishes)
  - Zero drinks / beverages / raw single crops / article titles / spam
  - Zero stale 8-slot fmt bugs, zero non-Asian Wok & Glazed, zero rind/pigeon-pea/kidney-bean bugs
  - Strict 6-way sweet/savory polarity consistency (`dish_flags&1 == course==3 == cat==14 == fmt==15 == base==7 == sweet_arch`)
  - Calibrated flavor polarity (`lowSweetDesserts=0`, `highSweetSavory=0`, `savory < sweet` on desserts)
  - Calibrated cook time (`rec[4] == cook_cal`, never 169/226, raw/fresh < 30m, simmer/braise >= 25m)
  - Unique, crisp <= 108-char blurbs (zero em/en-dashes, zero Cyrillic, zero jargon, zero duplicates)
  - Within-country ingredient clone guard (`Jaccard < 0.72` against existing dishes in country!)
  - Tropical `ctx[8] == 0`, synced `country.dishCount === kitchen.dishCount`, `featuredIds`, `ingCounts`
"""

from __future__ import annotations

import hashlib
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clean_dataset_v14 import (
    BANNED_BLURB_RES,
    CARRIER_PATTERNS,
    CATS,
    CAT_IDX,
    DishesBin,
    FMT_DEFAULT_CARRIER,
    SPICE_COMBO_PATTERNS,
    VEG_PRODUCE_PATTERNS,
    VERIFY_NON_DISH_ALLOW_RE,
    VERIFY_NON_DISH_RE,
    VERIFY_SPAM_RE,
    compute_mask,
    dedup_keys,
    fold_ascii,
    p1_collides,
    p1_dish_features,
    rebuild_craft_probs,
    sanitize_title,
)
from v15_round1_p0_fixes import ARCH_IDX, classify_archetype_v15, infer_lineage_from_arch

ASIAN_CONTINENTS = {"asia"}
MEAT_PROT_BITS = 0x087F

CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
NON_LATIN_RE = re.compile(r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u10A0-\u10FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF\u0E00-\u0E7F\u0590-\u05FF\u0370-\u03FF]")
WIKI_BAD_BLURB_RE = re.compile(r"soft redirect|romanized:|IPA:|pronounced\b|\[[^\]]+\]|\(;|an item made of", re.I)
EM_EN_DASH_RE = re.compile(r"[—–]")

# Strict drink / beverage / article / raw-crop / non-dish rejector
REJECT_TITLE_RE = re.compile(
    r"^\(|\(or\b|\bor\s*\)|"
    r"\b(brewing|lager|beer|ale\b|stout|pilsner|wine|palm wine|mead|cider|rum\b|"
    r"vodka|whisky|whiskey|gin\b|brandy|liqueur|schnapps|cocktail|punch\b|"
    r"emahewu|umcombotsi|dadhii|oshikundu|thobwa|tej\b|tella\b|boza\b|kvass|kvas|"
    r"kumis|koumiss|ayran|doogh|lassi|horchata|chicha|atole|kombucha|kefir|"
    r"buttermilk|milkshake|smoothie|juice|lemonade|limeade|soda\b|cola\b|"
    r"tea\b|chai\b|coffee\b|espresso|latte|cappuccino|tisane|infusion|"
    r"otai|'otai|sorbet|goombay|cuisine of|list of|native cuisine|traditional food|"
    r"food of|dishes of|cooking|recipe|ingredients?|condiment|spice mix|spice blend|"
    r"seasoning|dry rub|marinade|vinaigrette|salad dressing|frosting|icing|"
    r"buttercream|fondant|ganache|simple syrup|syrup\b|margarine|lard\b|tallow|"
    r"flour\b|sugar\b|salt\b|water\b|milk\b|cream\b|oil\b|"
    r"as food\b|also known as\b|dairy product|salting\b|smoking\b|curing\b|"
    r"pickling\b|fermentation\b|bakery\b|butchery\b|chili sauce and paste|peanut butter|"
    r"(?:bolognese|marinara|alfredo|bechamel|hollandaise|tartar|barbecue|bbq|teriyaki|pesto|veloute|bearnaise|remoulade|tomato|garlic|chili|pepper|hot|soy|fish|oyster)\s+sauce\b)\b",
    re.I,
)

# Generic raw-ingredient / non-local Wikipedia link titles to reject on exact folded match
REJECT_EXACT_TITLES = {
    "bean", "beans", "pea", "peas", "relish", "guava", "mango", "banana", "papaya",
    "bell pepper", "chili", "mustard", "ketchup", "mayonnaise", "sauce", "gravy",
    "omelette", "omelet", "pudding", "salad", "soup", "stew", "bread", "rice", "corn",
    "millet", "sorghum", "cassava", "yam", "taro", "plantain", "okra", "spinach",
    "cheese", "butter", "yogurt", "meat", "fish", "seafood", "vegetable", "fruit",
    "pilaf", "biryani", "samosa", "dal", "gumbo", "consomme", "bratwurst", "falafel",
    "ma'amoul", "niter kibbeh", "iru", "egusi", "combo", "saffron rice", "fried plantain",
    "couscous", "beignet", "halva", "injera", "wat", "oxtail stew",
    "dough", "batter", "pastry", "crust", "filling", "topping", "broth", "stock",
    "fudge", "brittle", "chicken curry", "cassava cake", "bolognese sauce",
}

HARD_SAVORY_DESSERT_VETO_INGS = {
    "onion", "red onion", "garlic", "shallot", "scallion", "leek",
    "habanero", "jalapeno", "chili", "red chili", "green chili", "bell pepper",
    "tomato", "tomato paste", "black-eyed peas", "kidney bean", "black bean",
    "white bean", "chickpea", "lentil", "soy sauce", "fish sauce", "oyster sauce",
    "curry powder", "cumin", "turmeric", "paprika", "thyme", "parsley", "cilantro",
    "black pepper", "okra", "eggplant", "cabbage", "spinach", "kale", "mushroom",
}

# Generic Wikidata hypernyms & verb-junk tokens to strip from ingredient arrays
HARVEST_HYPERNYM_INGS = {
    "vegetable", "meat", "fat", "sauce", "green", "nut", "herb", "seafood",
    "soda", "stock", "broth", "cake", "bread", "wheat", "bean", "serve",
}
ALWAYS_SKIP_VOCAB = {"serve"}

REJECT_DESC_RE = re.compile(
    r"\b(alcoholic beverage|fermented drink|fermented beverage|soft drink|traditional drink|"
    r"traditional beverage|refreshing drink|popular drink|herbal tea|spiced tea|milk drink|"
    r"beer brewed|brewed from|distilled spirit|cocktail made|fruit drink|beverage made)\b",
    re.I,
)

# Fixed V15 Meat & Protein Patterns (no bare rind, no pigeon peas, no potato rendang, no char siu style)
V15_PROTEIN_PATTERNS: list[tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(chicken|poulet|pollo|huhn|hahnchen|ayam|tori|murgh|dak|gai|hen|capon|poussin|coq|manok|tavuk|frango|kurczak|dapanji)\b")),
    (1 << 1, re.compile(r"\b(duck(?!\s+eggs?)|canard|pato|ente|anatra|kamo|bebek|magret|foie gras|goose|quail|pheasant|pigeon(?!\s+peas?)|squab|guinea fowl)\b")),
    (1 << 2, re.compile(r"\b(beef|veal|veau|vitello|kalb|ternera|brisket|chuck|oxtail|short ribs?|sirloin|ribeye|filet|boeuf|manzo|rindfleisch|rinder\w*|gyu|kalbi|galbi|venison|deer|elk|reindeer|bison|caribou|kudu|osso ?buco|sauerbraten|stroganoff|pastrami|corned beef|rabbit|hare|boar|meatball|meatballs|keema|kibbeh|sucuk|matambre|lomo saltado|picanha|carne seca|charque|bife|churrasco|biltong|meat)\b")),
    (1 << 3, re.compile(r"\b(lamb|mutton|goat(?!\s+cheese)|chivo|cabrito|cordero|agneau|agnello|lamm|gosht|kleftiko|haggis|kuzu|isi ewu|rogan josh|mechoui|yangrou)\b")),
    (1 << 4, re.compile(r"\b(pork|schwein|cerdo|maiale|porc|schabowy|dwaeji|buta|bacon|ham|smoked ham|prosciutto|pancetta|panceta|chorizo|salami|pepperoni|mortadella|baboy|pork belly|loin chop|samgyeopsal|carnitas|char siu(?!\s+style\b)|tonkatsu|chashu|kielbasa|bratwurst|lardon|jamon|guanciale|nduja|spare ?ribs?|al pastor|cochinita|lechon|sisig|andouille|porchetta|salsiccia|linguica|feijoada|sausage|gogi)\b")),
    (1 << 5, re.compile(r"\b(fish|white fish|smoked fish|dried fish|freshwater fish|seafood|salmon|saumon|salmone|lachs|lox|gravlax|tuna|thon|tonno|atun|maguro|cod|halibut|trout|sea bass|branzino|bass|snapper|mackerel|sardines?|anchovy|herring|catfish|tilapia|haddock|swordfish|mahi|bacalhau|bacalao|pescado|poisson|ikan|peixe|saba|unagi|eel|flounder|sole|perch|carp|pike|barramundi|pollock|whitefish|monkfish|pomfret|bream|turbot|arctic char|moqueca)\b")),
    (1 << 6, re.compile(r"\b(shrimp|dried shrimp|prawn|prawns|camarao|camaron|gambas|ebi|crab|king crab|crabs|lobster|clam|clams|geoduck|mussel|mussels|oyster|oysters|squid|calamari|octopus|pulpo|polpo|tako|nakji|scallop|scallops|crawfish|crayfish|langoustine|scampi|vongole|crevettes?|conch|sea cucumber|lambi)\b")),
    (1 << 7, re.compile(r"\b(egg|eggs|omelet|omelette|frittata|shakshuka|quiche|tamago|oyako|huevos|menemen)\b")),
    (1 << 8, re.compile(r"\b(tofu|tempeh|seitan)\b")),
    (1 << 9, re.compile(r"\b(lentil|dal|daal|dahl|chickpea|garbanzo|black bean|kidney bean|pinto bean|white bean|cannellini|fava|broad bean|split pea|mung bean|black[- ]?eyed peas?|cowpea|pigeon peas?|hummus|falafel|chana|chole|rajma|ful medames|cassoulet|feijoada|frijoles|feijao|koshari|harira|mercimek)\b")),
    (1 << 10, re.compile(r"\b(paneer|halloumi|ricotta|mozzarella|burrata|feta|cheddar|parmesan|pecorino|gruyere|brie|queso|queijo|cheese|fontina|raclette|fondue|cacio|sulguni|cottage cheese|cream cheese|edam cheese)\b")),
    (1 << 11, re.compile(r"\b(turkey|dinde|pavo|tacchino|pute|hindi)\b")),
]

V15_MEAT_HERO_PATTERNS: list[tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(chicken|poulet|pollo|huhn|hahnchen|ayam|tori|murgh|dak|gai|hen|capon|poussin|coq|manok|tavuk|frango|kurczak|dapanji)\b")),
    (1 << 1, re.compile(r"\b(duck(?!\s+eggs?)|canard|pato|ente|anatra|kamo|bebek|magret|foie gras)\b")),
    (1 << 2, re.compile(r"\b(turkey|dinde|pavo|tacchino|pute|hindi)\b")),
    (1 << 3, re.compile(r"\b(goose|quail|pheasant|pigeon(?!\s+peas?)|squab|guinea fowl)\b")),
    (1 << 4, re.compile(r"\b(beef|brisket|chuck|oxtail|short ribs?|sirloin|ribeye|filet|boeuf|carne asada|carne guisada|manzo|rindfleisch|rinder\w*|gyu|kalbi|galbi|bison|sauerbraten|stroganoff|pastrami|corned beef|sucuk|matambre|bistecca|entrecote|lomo saltado|picanha|carne seca|charque|biltong|meat)\b")),
    (1 << 5, re.compile(r"\b(veal|veau|vitello|kalb|ternera|osso ?buco|blanquette de veau)\b")),
    (1 << 6, re.compile(r"\b(lamb|mutton|agneau|cordero|agnello|lamm|kuzu|gosht|kleftiko|haggis|mechoui|yangrou)\b")),
    (1 << 7, re.compile(r"\b(goat(?!\s+cheese)|cabrito|chivo|capretto|isi ewu|curry goat)\b")),
    (1 << 8, re.compile(r"\b(pork|schwein|cerdo|maiale|porc|schabowy|dwaeji|buta|bacon|ham|smoked ham|prosciutto|pancetta|chorizo|salami|pepperoni|pork belly|loin chop|samgyeopsal|carnitas|char siu(?!\s+style\b)|tonkatsu|chashu|kielbasa|bratwurst|lardon|jamon|guanciale|nduja|spare ?ribs?|al pastor|cochinita|lechon|sisig|andouille|porchetta|salsiccia|linguica|sausage|gogi)\b")),
    (1 << 9, re.compile(r"\b(rabbit|hare|lapin|conejo|coniglio)\b")),
    (1 << 10, re.compile(r"\b(venison|deer|elk|reindeer|moose|caribou|kudu)\b")),
    (1 << 11, re.compile(r"\b(wild boar|boar|cinghiale|sanglier)\b")),
    (1 << 12, re.compile(r"\b(salmon|saumon|salmone|lachs|lox|gravlax)\b")),
    (1 << 13, re.compile(r"\b(tuna|thon|tonno|atun|maguro|ahi)\b")),
    (1 << 14, re.compile(r"\b(cod|bacalhau|bacalao|morue|merluzzo|haddock)\b")),
    (1 << 15, re.compile(r"\b(sardines?|herring|mackerel|saba|anchovy|anchovies)\b")),
    (1 << 16, re.compile(r"\b(trout|forelle|truite|trota|eel|unagi|arctic char)\b")),
    (1 << 17, re.compile(r"\b(halibut|flounder|sole|turbot|monkfish|sea bass|branzino|bass|barramundi|snapper|tilapia|catfish|carp|pike|perch|mahi|swordfish|pomfret|bream|white fish|smoked fish|dried fish|freshwater fish|fish|seafood)\b")),
    (1 << 18, re.compile(r"\b(shrimp|dried shrimp|prawn|prawns|gambas|camaron|camarao|crevettes?|ebi|scampi)\b")),
    (1 << 19, re.compile(r"\b(crab|king crab|crabs|crabe|cangrejo)\b")),
    (1 << 20, re.compile(r"\b(lobster|lobsters|homard|langosta)\b")),
    (1 << 21, re.compile(r"\b(clam|clams|geoduck|vongole|almejas?)\b")),
    (1 << 22, re.compile(r"\b(mussel|mussels|moules|cozze)\b")),
    (1 << 23, re.compile(r"\b(oyster|oysters|scallop|scallops)\b")),
    (1 << 24, re.compile(r"\b(squid|calamari|calamares|sepia|cuttlefish)\b")),
    (1 << 25, re.compile(r"\b(octopus|pulpo|polpo|tako|nakji)\b")),
]

# Exact 64-bit concrete hero patterns + dessert form/flavor masks (pure-stdlib port from build_v11_features.py)
HERO_LO_PATTERNS: list[tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(apples?|applesauce|bramley apple|smith apple|apple butter|apple cider(?!\s+vinegar)|apple juice|apfel\w*|pommes?|mela|mele|manzanas?|maca|macas|milopita|appel\w*|ringo|elma|jablk\w*|yablok\w*|sharlotka|szarlotka|tarte tatin)\b")),
    (1 << 1, re.compile(r"\b(pears?|asian pear|poires?|birne|birnen|pera|pere|nashi)\b")),
    (1 << 2, re.compile(r"\b(cherry(?!\s+(?:tomato|pepper))|cherries|tart cherry|kirsch|cerise|cerises|ciliegia|ciliegie|cereza|cerezas|visne|griotte|morello|maraschino|black forest|schwarzwalder)\b")),
    (1 << 3, re.compile(r"\b(peach|peaches|apricot|apricots|dried apricot|nectarine|nectarines|peche|peches|pfirsich|melocoton|pesca|kayisi|marille|marillen)\b")),
    (1 << 4, re.compile(r"\b(plums?(?!\s+tomato)|prunes?|dried prune|dried plum|sour plum|zwetschge\w*|pflaume\w*|mirabelle|damson|ciruela|prugna|sliv\w*)\b")),
    (1 << 5, re.compile(r"\b(strawberry|strawberries|fraise|fraises|fraisier|erdbeer\w*|fragol\w*|fresa|fresas|cilek|cilekli|ichigo)\b")),
    (1 << 6, re.compile(r"\b(blueberry|blueberries|myrtille|heidelbeer\w*|mirtill\w*|arandano|bilberry)\b")),
    (1 << 7, re.compile(r"\b(raspberry|raspberries|blackberry|blackberries|boysenberry|marionberry|loganberry|lingonberry|lingonberries|cloudberry|cranberry|cranberries|gooseberry|gooseberries|framboise|himbeer\w*|lampone|mora|mures)\b")),
    (1 << 8, re.compile(r"\b(lemons?(?!\s*(?:grass|pepper))|juice lemon|zest lemon|lemon rind|lemon peel|preserved lemon|citron|zitrone|zitronen|limone|limoncello|limon|yuzu)\b")),
    (1 << 9, re.compile(r"\b(limes?(?!\s+leaf)|key lime|juice lime|dried lime|calamansi|limette)\b")),
    (1 << 10, re.compile(r"\b(oranges?(?!\s+blossom)|blood orange|sour orange|orange peel|orange rind|tangerine|mandarin|clementine|kumquat|arancia|naranja|portakal|mikan)\b")),
    (1 << 11, re.compile(r"\b(mango|mangoes|mangos|green mango|dried mango|mangue)\b")),
    (1 << 12, re.compile(r"\b(banana|bananas|green banana|plantain|plantains|banoffee|platano|muzlu|pisang)\b")),
    (1 << 13, re.compile(r"\b(pineapple|pineapples|ananas|pina)\b")),
    (1 << 14, re.compile(r"\b(coconut(?!\s+(?:oil|vinegar))|coco|cocada|haupia|klappertert|beijinho|kaya|nariyal|kerisik)\b")),
    (1 << 15, re.compile(r"\b(pumpkin|butternut|kabocha|calabaza|kurbis|zucca|kabak|citrouille|potiron|acorn squash)\b")),
    (1 << 16, re.compile(r"\b(figs?|dried fig|figue|figues|feige|fico|higo|incir)\b")),
    (1 << 17, re.compile(r"\b(dates?|medjool|dattes?|datteln?|khajoor)\b")),
    (1 << 18, re.compile(r"\b(raisins?|currants?|dried currant|sultanas?)\b")),
    (1 << 19, re.compile(r"\b(rhubarb|rhabarbe|rhabarber)\b")),
    (1 << 20, re.compile(r"\b(chocolate|white chocolate|semi-sweet chocolate|chocolat|cioccolato|schokolad\w*|cikolat\w*|cocoa|cacao|gianduja|nutella|ganache|brownies?|brigadeiros?|sachertorte|fudge|bonet|opera cake|mocha)\b")),
    (1 << 21, re.compile(r"\b(coffee|strong coffee|espresso|mocha|tiramisu|affogato|cappuccino|kaffee|kahve|kopi|caffe)\b")),
    (1 << 22, re.compile(r"\b(matcha|green tea|hojicha|sencha)\b")),
    (1 << 23, re.compile(r"\b(pistachio|pistachios|pistache|pistacchio|fistik|fistikli)\b")),
    (1 << 24, re.compile(r"\b(almond|almonds|almond extract|marzipan|frangipane|bakewell|amaretti|amaretto|amande|mandel|mandorla|almendra|badem|badam)\b")),
    (1 << 25, re.compile(r"\b(hazelnut|hazelnuts|filbert|noisette|nocciola|gianduja|nutella|haselnuss|findik)\b")),
    (1 << 26, re.compile(r"\b(walnut|walnuts|pecan|pecans|noix|walnuss|noci|nuez|ceviz)\b")),
    (1 << 27, re.compile(r"\b(peanuts?(?!\s+oil)|peanut butter|peanut sauce|groundnut|cacahuete|arachide)\b")),
    (1 << 28, re.compile(r"\b((?<!water\s)chestnuts?|chestnut flour|marron|marrons|castagna|castana|kestane)\b")),
    (1 << 29, re.compile(r"\b(sesame(?!\s+oil)|sesame seed|tahini|halva|halwa|xalwo|goma|susam|benne seed)\b")),
    (1 << 30, re.compile(r"\b(cheesecakes?|cream cheese|mascarpone|ricotta|quark|cottage cheese|queso|knafeh|kunafa|syrniki|sirniki|cassata|cannoli|tarta de queso|melopita|paneer|rasmalai|rasgulla|sandesh)\b")),
    (1 << 31, re.compile(r"\b(sticky rice|glutinous rice|sweet rice|arroz con leche|arroz doce|sutlac|sutlaci|kheer|payasam|rice pudding|risalamande|biko|bibingka|puto|mochi|daifuku|tangyuan|songpyeon|firni|firnee|sheer khurma)\b")),
]

HERO_HI_PATTERNS: list[tuple[int, re.Pattern]] = [
    (1 << 0, re.compile(r"\b(honey|heather honey|manuka honey|thyme honey|miel|honig|medovik|melomakarona|chak-chak|pryanik)\b")),
    (1 << 1, re.compile(r"\b(caramel|dulce de leche|cajeta|arequipe|manjar|butterscotch|toffee|banoffee|maple|maple syrup|alfajor|alfajores|creme caramel)\b")),
    (1 << 2, re.compile(r"\b(cinnamon|ceylon cinnamon|cinnamon powder|kanel\w*|canela|zimt|cannelle|tarcin|dalchini|snickerdoodle)\b")),
    (1 << 3, re.compile(r"\b(cardamom|black cardamom|cardamom seed|cardamom powder|kardemumma\w*|elaichi|elachi|kardamom)\b")),
    (1 << 4, re.compile(r"\b(saffron|saffron strand|zafran|azafran|zafferano|kesar|kesari)\b")),
    (1 << 5, re.compile(r"\b(ginger|ginger paste|ginger powder|gingerbread|lebkuchen|speculoos|gingersnap|galangal)\b")),
    (1 << 6, re.compile(r"\b(vanilla|vanilla essence|vanilla sugar|vanille|vainilla|vaniglia)\b")),
    (1 << 7, re.compile(r"\b(rose water|rosewater|rose petal|orange blossom|pandan|lavender|mastic|kewra)\b")),
    (1 << 8, re.compile(r"\b((?<!sweet\s)potato|(?<!sweet\s)potatoes|rosti|latkes?|boxty|kartoffel\w*|papas|patatas|pommes de terre|aloo|alu|colcannon|gnocchi|hash browns?|kartopilis|reibekuchen|tortilla espanola)\b")),
    (1 << 9, re.compile(r"\b(sweet potato|sweet potatoes|yams?|camote|batata|boniato|ube|kumara)\b")),
    (1 << 10, re.compile(r"\b(eggplant|eggplants|aubergine|baingan|brinjal|nasu|berenjena|melanzane|baba ghanoush|imam bayildi|caponata|moussaka|zaalouk|mirza ghasemi|kashke bademjan|mutabbal|patlican|karniyarik)\b")),
    (1 << 11, re.compile(r"\b(mushroom|mushrooms|wild mushroom|shiitake|porcini|chanterelle|portobello|enoki|oyster mushroom|champignon|funghi|morel|wood ear|matsutake|huitlacoche|cremini)\b")),
    (1 << 12, re.compile(r"\b(tomato|tomatoes|cherry tomato|sun-dried tomato|pomodoro|marinara|shakshuka|gazpacho|salmorejo|tomate|passata|pisto|menemen|caprese|amatriciana|arrabbiata|tomatillo)\b")),
    (1 << 13, re.compile(r"\b(spinach|water spinach|palak|saag|spanakopita|kale|chard|swiss chard|collard|mustard green|bok choy|watercress|arugula|rapini|rabe|sorrel|cavolo nero|escarole|turnip green)\b")),
    (1 << 14, re.compile(r"\b(cabbage|napa cabbage|black cabbage|kimchi|sauerkraut|slaw|choucroute|kraut|colcannon|brussels|golabki|sarmale|kapustnica)\b")),
    (1 << 15, re.compile(r"\b(cauliflower|gobi|gobhi|broccoli|broccoli rabe|romanesco)\b")),
    (1 << 16, re.compile(r"\b(corn(?!\s*(?:starch|oil|syrup)|ed\b)|kernel corn|creamed corn|white corn|yellow corn|cornmeal|yellow cornmeal|white cornmeal|corn meal|corn flour|cornbread|corn masa|corn tortilla|maize|polenta|grits|elote|hominy|tamales?|arepas?|pupusas?|choclo|humita|cachapa|masa|nshima|sadza|ugali|pap\b|papa\b)\b")),
    (1 << 17, re.compile(r"\b(bell pepper|poblano|poblano chili|capsicum|pimento|piquillo|chile relleno|piperade|lecso|shishito|roasted red pepper|sweet pepper|yellow pepper|green pepper|stuffed pepper)\b")),
    (1 << 18, re.compile(r"\b(avocado|guacamole|aguacate|palta)\b")),
    (1 << 19, re.compile(r"\b(chickpea|chickpeas|chickpea flour|besan|garbanzo|hummus|falafel|chana|channa|chole|socca|farinata)\b")),
    (1 << 20, re.compile(r"\b(lentil|lentils|red lentil|dal|daal|dahl|urad dal|masoor|moong|toor|mujaddara|khichdi|sambar|rasam)\b")),
    (1 << 21, re.compile(r"\b(black bean|kidney bean|pinto bean|white bean|cannellini|fava|fava bean|broad bean|mung bean|black-eyed pea|black-eyed peas|rajma|ful medames|cassoulet|feijoada|frijoles|haricot|refried bean|baked bean|azuki|red bean|runner bean|cowpea|fasolada|ribollita|pasta e fagioli|bean stew)\b")),
    (1 << 22, re.compile(r"\b(olives?(?!\s+oil)|tapenade|puttanesca)\b")),
    (1 << 23, re.compile(r"\b(artichoke|artichokes|asparagus|white asparagus|fennel(?!\s+seed))\b")),
    (1 << 24, re.compile(r"\b(okra|bhindi|bamia|gombo)\b")),
    (1 << 25, re.compile(r"\b(beets?|beetroot|borscht|borsch|remolacha|barbabietola)\b")),
    (1 << 26, re.compile(r"\b(carrots?|gajar|zanahoria|carote|karotte)\b")),
    (1 << 27, re.compile(r"\b(taro|cassava|yuca|manioc|cocoyam|dasheen|breadfruit|fufu|tapioca|sago)\b")),
]

HERO_ORCHARD_LO = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 16) | (1 << 19)
HERO_BERRY_LO = (1 << 5) | (1 << 6) | (1 << 7)
HERO_CITRUS_LO = (1 << 8) | (1 << 9) | (1 << 10)
HERO_TROPICAL_LO = (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14)
HERO_FRUIT_ALL_LO = HERO_ORCHARD_LO | HERO_BERRY_LO | HERO_CITRUS_LO | HERO_TROPICAL_LO | (1 << 15) | (1 << 17) | (1 << 18)
RE_HERO_ACC_SPLIT = re.compile(r"\b(with|con|served with|topped with)\b")
RE_HERO_STANDALONE_FORM = re.compile(r"\b(churros?|donuts?|doughnuts?|beignets?|loukoumades|lokma|gulab jamun|jalebi|bunuelos?|oliebollen|baklava|cannoli|tiramisu|creme brulee|panna cotta|flan|panettone|pavlovas?|lamingtons?|waffles?|crepes?)\b")

DESSERT_FORM_PATTERNS: list[tuple[int, re.Pattern]] = [
    (1 << 14, re.compile(r"\b(arroz con leche|arroz doce|sutlac|sutlaci|kheer|payasam|rice pudding|sticky rice|sweet rice|tapioca|sago|bubur|firni|sheer khurma|thiakry|degue|biko|mazamorra|canjica)\b")),
    (1 << 0, re.compile(r"\b((?<!vettu\s)cakes?|tortes?|gateau|bolo|tarta|cheesecakes?|sponge(?!\s+candy)|chiffon|castella|medovik|tres leches|brownies?|cupcakes?|muffins?|shortcake|lamingtons?|sachertorte|kuchen|sharlotka|bustrengo)\b")),
    (1 << 1, re.compile(r"\b(pies?|tarts?|tarte|tartlets?|taart|galettes?|crostata|clafoutis?|cobblers?|crumbles?|strudels?|pastel de nata|egg tarts?|melktert|tarte tatin|banoffee|turnovers?|hand pie)\b")),
    (1 << 2, re.compile(r"\b(churros?|donuts?|doughnuts?|beignets?|zeppole|bomboloni|paczki|oliebollen|lokma|loukoumades|jalebi|gulab jamun|malpua|puff[- ]?puff|mandazi|mandasi|mikate|makara|vitumbuwa|zitumbuwa|koeksister|picarones|bunuelos?|sopapillas?|fritters?|malasadas?|turon|hotteok|chebakia|chak-chak)\b")),
    (1 << 3, re.compile(r"\b(baklava|baklawa|knafeh|kunafa|sfogliatell[ae]|cannoli|mille[- ]feuille|croissants?|kouign[- ]amann|galaktoboureko|kataifi|basbousa|revani|eclairs?|profiteroles?|puff pastry|phyllo|filo|briouat)\b")),
    (1 << 4, re.compile(r"\b(puddings?|pouding|custards?|flan|creme brulee|panna cotta|mousse|tiramisu|zabaglione|trifle|parfait|natillas|crema catalana|pudim|quindim|malva|rasmalai|umm ali|mahalabia|muhallebi|cendol|halo[- ]halo|serradura|haupia|ladob|bananas? au lait)\b")),
    (1 << 5, re.compile(r"\b(ice[- ]?cream|gelato|sorbet|sherbet|granita|kulfi|bingsu|kakigori|semifreddo|affogato|frozen|paletas?|falooda|dondurma)\b")),
    (1 << 6, re.compile(r"\b(cookies?|biscuits?|shortbread|macarons?|macaroons?|biscotti|alfajor|alfajores|polvoron|speculaas|stroopwafel|madeleines?|pryanik|maamoul|melomakarona|kourabiedes|gingerbread|amaretti|mooncakes?|brittle|chikki|nougat|turron|wafers?|sables?)\b")),
    (1 << 7, re.compile(r"\b(brigadeiros?|beijinho|truffles?|fudge|marzipan|halva|halwa|xalwo|ladoo|laddu|barfi|burfi|peda|sandesh|rasgulla|mochi|daifuku|dorayaki|taiyaki|kuih|kue|bibingka|puto|cocada|dulce de leche|cajeta|lokum|turkish delight|churchkhela|pavlova|candy|bonbon)\b")),
    (1 << 8, re.compile(r"\b(pancakes?|waffles?|crepes?|malawah|blintz|syrniki|aebleskiver|poffertjes|kaiserschmarrn|french toast|pain perdu|scones?|brioche|cinnamon rolls?|sweet rolls?|kanelbulle|semla|kolaches?|pan dulce|concha|sweet bread|banana bread|panettone|babka|stollen|tsoureki|ablo|akpan)\b")),
]

DESSERT_FLAV_PATTERNS: list[tuple[int, re.Pattern]] = [
    (1 << 9, re.compile(r"\b(chocolate|cocoa|cacao|espresso|coffee|mocha|tiramisu|nutella|ganache|brownies?|brigadeiros?)\b")),
    (1 << 10, re.compile(r"\b(apple|pear|berry|strawberry|blueberry|raspberry|cherry|peach|apricot|plum|lemon|lime|orange|yuzu|fig|date|raisin|cranberry|rhubarb|pumpkin)\b")),
    (1 << 11, re.compile(r"\b(almond|pistachio|walnut|hazelnut|pecan|peanut|cashew|sesame|tahini|marzipan|praline|chestnut|pine nut)\b")),
    (1 << 12, re.compile(r"\b(cinnamon|cardamom|vanilla|nutmeg|clove|ginger|saffron|rose water|rosewater|orange blossom|anise|matcha|green tea)\b")),
    (1 << 13, re.compile(r"\b(caramel|honey|maple|dulce de leche|condensed milk|mascarpone|ricotta|cream cheese|whipped cream|custard|heavy cream|butterscotch|toffee|molasses|jaggery|palm sugar)\b")),
    (1 << 15, re.compile(r"\b(mango|coconut|banana|plantain|pineapple|passionfruit|papaya|pandan|ube)\b")),
]
DESSERT_FORM_MASK = 0x41FF
RE_DESSERT_FALLBACK_CONF = re.compile(r"\b(caramel|toffee|praline|meringues?)\b")


# The four remaining high-word bits distinguish staples from incidental
# seasoning. Rice vinegar, bread crumbs and soy sauce aren't staple evidence.
STAPLES = (
    (1 << 28, re.compile(r'\b(?:rice|arroz|nasi|pilaf|pulao|biryani)\b(?! (?:vinegar|wine|flour|noodle|paper|bran))')),
    (1 << 29, re.compile(r'\b(?:noodles?|vermicelli|udon|soba|ramen|spaghetti|pasta)\b')),
    (1 << 30, re.compile(r'\b(?:bread|baguette|pita|naan|flatbread|brioche|sourdough|chapati|roti)\b(?! (?:crumbs?|flour))')),
    (1 << 31, re.compile(r'\b(?:tofu|bean curd|tempeh)\b')),
)


def staple_masks(name, ing_names):
    primary = 0
    for ingredient in ing_names[:3]:
        primary |= compute_mask(ingredient, STAPLES)
    return compute_mask(fold_ascii(name), STAPLES) & primary, primary


def compute_dish_hero_masks(name: str, ing_names: list[str], is_sweet: bool) -> tuple[int, int, int, int]:
    """Compute exact 64-bit (hero_t_lo, hero_t_hi, hero_a_lo, hero_a_hi) matching build_v11_features.py."""
    n_fold = fold_ascii(name)
    ing_text = fold_ascii(" ".join(ing_names))
    all_t_lo = compute_mask(n_fold, HERO_LO_PATTERNS)
    all_t_hi = compute_mask(n_fold, HERO_HI_PATTERNS)
    m = RE_HERO_ACC_SPLIT.search(n_fold)
    if not m:
        th_lo, th_hi = all_t_lo, all_t_hi
    else:
        head_str = n_fold[: m.start()].strip()
        h_lo = compute_mask(head_str, HERO_LO_PATTERNS)
        h_hi = compute_mask(head_str, HERO_HI_PATTERNS)
        if h_lo != 0 or h_hi != 0:
            tail_fruit = (all_t_lo & ~h_lo) & HERO_FRUIT_ALL_LO
            if (h_lo & ~(1 << 30)) == 0 and tail_fruit != 0:
                th_lo, th_hi = (h_lo | tail_fruit), h_hi
            else:
                th_lo, th_hi = h_lo, h_hi
        elif is_sweet and RE_HERO_STANDALONE_FORM.search(head_str):
            th_lo, th_hi = 0, 0
        else:
            th_lo, th_hi = all_t_lo, all_t_hi
    ah_lo = all_t_lo | compute_mask(ing_text, HERO_LO_PATTERNS)
    ah_hi = all_t_hi | compute_mask(ing_text, HERO_HI_PATTERNS)
    if not is_sweet:
        named, primary = staple_masks(name, ing_names)
        th_hi |= named
        ah_hi |= primary
    return th_lo, th_hi, ah_lo, ah_hi


def classify_dessert_mask_v15(name: str, ing_names: list[str], is_sweet: bool) -> int:
    """Compute exact 16-bit dessert form+flavor bitmask matching build_v11_features.py."""
    if not is_sweet:
        return 0
    text = fold_ascii(f"{name} {' '.join(ing_names)}")
    m = compute_mask(text, DESSERT_FORM_PATTERNS)
    if (m & DESSERT_FORM_MASK) == 0 and RE_DESSERT_FALLBACK_CONF.search(text):
        m |= (1 << 7)
    m |= compute_mask(text, DESSERT_FLAV_PATTERNS)
    return m if m != 0 else 1

MEAT_STOCK_OR_SAUCE_INGS = {
    "chicken stock", "beef stock", "pork stock", "fish stock", "bone broth",
    "chicken broth", "beef broth", "fish sauce", "oyster sauce", "shrimp paste",
    "dashi", "katsuobushi", "bonito", "lard", "duck fat", "tallow", "suet",
}

SWEET_TITLE_RE = re.compile(
    r"\b(cake|cakes|tart|tarts|tarte|pie|pies|cookie|cookies|biscuit|biscuits|"
    r"brownie|brownies|mousse|pudding|flan|custard|gelato|ice cream|kulfi|kheer|"
    r"payasam|halwa|halva|helva|xalwo|ladoo|laddu|barfi|burfi|baklava|knafeh|kunafa|"
    r"churro|churros|beignet|beignets|donut|donuts|doughnut|doughnuts|fritter|fritters|"
    r"puff[- ]?puff|mandazi|mandasi|mahamri|mikate|makara|ladob|akpan|canjica|"
    r"koeksister|melktert|malva|kuih|kue|mochi|tiramisu|cannoli|strudel|pavlova|"
    r"brittle|fudge|candy|sweet(?!\s+(?:potato|corn|pepper|bell|chili|basil|onion|pea|pork|soy|sour|and\s+sour|glaze|glazed))|"
    r"dessert|confection|pastry|pastries|brioche|babka|"
    r"stollen|panettone|bunuelo|alfajores|brigadeiro|cocada|arroz doce|bolo\b|"
    r"gateau|torte|syrnyk|makivnyk|medivnyk|paska|cobbler|crumble|compote|"
    r"cheesecake|shortbread|macaron|eclair|profiterole|madeleine|scone|muffin|"
    r"crepe suzette|tarte tatin|clafoutis|basbousa|revani|lokma|jalebi|gulab jamun|"
    r"sandesh|rasgulla|rasmalai|tres leches|pastel de nata|egg tart|mooncake|"
    r"dorayaki|taiyaki|hotteok|bingsu|halo-halo|cendol|turon|bibingka|bebinca)\b",
    re.I,
)

SAVORY_VETO_RE = re.compile(
    r"\b(chicken|beef|pork|lamb|mutton|goat|duck|fish|shrimp|prawn|crab|lobster|"
    r"bacon|ham|sausage|chorizo|meat|pot pie|shepherd|cottage pie|fish pie|"
    r"meat pie|cheese pie|spinach pie|savory|savoury|curry|stew|soup|broth|"
    r"ramen|pho|laksa|rice|pilaf|biryani|paella|risotto|noodle|pasta|taco|"
    r"burrito|sandwich|burger|pizza|flatbread|salad|slaw|ceviche|quiche|empanada|"
    r"samosa|borek|burek|spanakopita|khachapuri|pierogi|dumpling|gyoza|momo|"
    r"crab cake|fish cake|rice cake|taro cake|turnip cake|yam cake|(?<!sweet\s)potato cake|"
    r"tuna|salmon|cod|sardine|anchovy|potato fritter|stuffed|brik\b|pastel\b|"
    r"onion fritter|cod fritter|saltfish|conch fritter|bean fritter|akara|acaraje)\b",
    re.I,
)

SWEET_SAVORY_BLURB_RE = re.compile(
    r"\b(spiced stew|braised plate|hearty stew|rich stew|savory stew|noodle soup|brothy soup)\b",
    re.I,
)

ROBOTIC_BLURB_RE = re.compile(
    r"\b(starring|built around|layered with|packed with|brimming with|bringing together|celebrating|pairing)\s+[a-z][a-z\s'\-]+,\s+[a-z][a-z\s'\-]+,?\s+and\s+",
    re.I,
)


def det_int(seed: str, lo: int, hi: int, avoid: set[int] | None = None) -> int:
    h = int(hashlib.md5(seed.encode("utf-8")).hexdigest()[:8], 16)
    span = max(1, hi - lo + 1)
    v = lo + (h % span)
    if avoid:
        for _ in range(span):
            if v not in avoid:
                return v
            v = lo + ((v - lo + 1) % span)
    return v


def is_rejected_harvest_entry(name: str, blurb: str = "") -> bool:
    nm = (name or "").strip()
    if not nm or len(nm) < 3 or len(nm) > 72:
        return True
    if CYRILLIC_RE.search(nm):
        return True
    nf = fold_ascii(nm)
    if nf in REJECT_EXACT_TITLES:
        return True
    if REJECT_TITLE_RE.search(nm) or REJECT_TITLE_RE.search(nf):
        return True
    if VERIFY_SPAM_RE.search(nf):
        return True
    if VERIFY_NON_DISH_RE.search(nf) and not VERIFY_NON_DISH_ALLOW_RE.search(nf):
        return True
    if blurb and REJECT_DESC_RE.search(fold_ascii(blurb)):
        return True
    return False


def has_same_country_name_overlap(cand_name: str, existing_folded_names: list[str]) -> bool:
    """Reject near-duplicate single-word/short/hyphen-folded variants of an existing dish in the same country."""
    cf = fold_ascii(cand_name)
    c_base = re.sub(r"\([^)]*\)", "", cf).strip()
    c_compact = re.sub(r"[^a-z0-9]", "", c_base)
    c_words = [t for t in re.split(r"[\s']+", c_base) if t]
    c_lead = re.sub(r"[^a-z0-9]", "", c_words[0]) if c_words else ""
    for ef in existing_folded_names:
        e_base = re.sub(r"\([^)]*\)", "", ef).strip()
        e_compact = re.sub(r"[^a-z0-9]", "", e_base)
        e_words = [t for t in re.split(r"[\s']+", e_base) if t]
        if c_base == e_base or (c_compact and c_compact == e_compact):
            return True
        # Catch hyphenated vs non-hyphenated duplicates (e.g. "Blá-Blá de Fruta-Pão" vs "Bláblá")
        if len(c_words) == 1 and len(c_compact) >= 5 and e_compact.startswith(c_compact):
            return True
        if len(e_words) == 1 and len(e_compact) >= 5 and c_compact.startswith(e_compact):
            return True
        # Only treat as single-word dish stem when the base title is ACTUALLY 1 word (not "Tajik Non"!)
        if len(c_words) == 1 and len(c_words[0]) >= 4 and re.search(rf"\b{re.escape(c_words[0])}\b", e_base):
            return True
        if len(e_words) == 1 and len(e_words[0]) >= 4 and re.search(rf"\b{re.escape(e_words[0])}\b", c_base):
            return True
        if len(e_words) == 1 and len(c_lead) >= 5 and c_lead == e_compact:
            return True
    return False


# Generic pan-regional bare titles capped across countries (prefer local dish names!)
CAPPED_BARE_TITLES = {
    "ugali", "fufu", "peppersoup", "pepper soup", "jollof rice", "puff-puff", "puff puff",
    "akara", "mandazi", "kachumbari", "chakalaka", "boerewors", "cachupa", "baba ghanoush",
    "hummus", "shakshuka", "baklava", "kebab", "pilov", "plov", "dolma", "sarma", "empanada",
    "ceviche", "tamale", "arepa", "pupusa", "roti", "soto", "satay", "laksa", "congee",
}


def is_overused_bare_title(name: str, global_bare_counts: Counter[str], max_countries: int = 2) -> bool:
    """Prevent identical pan-regional bare titles (like Ugali x7 or Peppersoup x3) from flooding multiple nations."""
    nf = fold_ascii(name).strip()
    if nf in CAPPED_BARE_TITLES and global_bare_counts[nf] >= max_countries:
        return True
    return False


def has_wikidata_protein_bloat(ing_names: list[str]) -> bool:
    """Detect Wikidata 'possible variants' union bloat (>=3 conflicting animal protein classes)."""
    s = set(ing_names)
    classes = 0
    if s & {"chicken", "duck", "turkey"}:
        classes += 1
    if s & {"beef", "ground beef", "veal", "oxtail", "brisket"}:
        classes += 1
    if s & {"pork", "bacon", "ham", "sausage", "bratwurst", "pork belly", "pork fat"}:
        classes += 1
    if s & {"lamb", "goat"}:
        classes += 1
    if s & {"fish", "white fish", "smoked fish", "dried fish", "salmon", "herring", "tuna", "shrimp", "crab"}:
        classes += 1
    return classes >= 3


def build_active_vocab_lookup(atlas: dict[str, Any]) -> tuple[set[int], dict[str, int]]:
    """Return (active_ids, term_to_active_id) excluding all 0-use dead vocab slots."""
    ings: list[str] = atlas["ingredients"]
    cnts = [0] * len(ings)
    for d in atlas["dishes"]:
        for k in d[7]:
            if 0 <= k < len(cnts):
                cnts[k] += 1
    active_ids = {i for i, c in enumerate(cnts) if c > 0}
    lookup: dict[str, int] = {}
    for i in active_ids:
        lookup[ings[i].lower()] = i
    for syn_k, sid in (atlas.get("synonyms") or {}).items():
        if sid in active_ids:
            lookup.setdefault(syn_k.lower(), sid)
    # Helpful extra food-term bridges for Africa / Asia / LatAm / Oceania harvests
    extra_bridges = {
        "maize": "cornmeal", "maize flour": "cornmeal", "corn flour": "cornmeal",
        "cornmeal": "cornmeal", "millet flour": "millet", "sorghum flour": "sorghum",
        "manioc": "cassava", "yuca": "cassava", "cassava flour": "cassava",
        "cassava leaves": "cassava", "groundnut": "peanut", "groundnuts": "peanut",
        "peanuts": "peanut", "peanut paste": "peanut butter", "red palm oil": "palm oil",
        "plantains": "plantain", "yams": "yam", "sweet potatoes": "sweet potato",
        "cocoyam": "taro", "eddoes": "taro", "dasheen": "taro", "okra": "okra",
        "cowpeas": "black-eyed peas", "cowpea": "black-eyed peas",
        "pigeon pea": "peas", "pigeon peas": "peas",
        "mutton": "lamb", "goat meat": "goat", "beef meat": "beef",
        "dried meat": "beef", "salted fish": "white fish", "saltfish": "white fish",
        "dried fish": "dried fish", "smoked fish": "smoked fish",
        "catfish": "white fish", "tilapia": "white fish", "snapper": "white fish",
        "grouper": "white fish", "barracuda": "white fish", "perch": "white fish",
        "prawns": "shrimp", "shrimps": "shrimp", "chili peppers": "chili",
        "hot pepper": "chili", "scotch bonnet": "habanero", "red pepper": "red chili",
        "bell peppers": "bell pepper", "tomatoes": "tomato", "onions": "onion",
        "scallions": "scallion", "spring onions": "scallion", "shallots": "shallot",
        "cloves": "clove", "coriander": "cilantro", "coriander leaves": "cilantro",
        "coriander seeds": "coriander spice", "cumin seeds": "cumin",
        "black pepper": "black pepper", "cardamom pods": "cardamom",
        "cinnamon stick": "cinnamon", "bay leaves": "bay leaf",
        "curry leaves": "curry leaf", "coconut": "coconut", "coconut cream": "coconut milk",
        "lime juice": "lime", "lemon juice": "lemon", "orange juice": "orange",
        "wheat flour": "flour", "all-purpose flour": "flour", "rice flour": "rice flour",
        "chickpeas": "chickpea", "lentils": "lentil", "red beans": "kidney bean",
        "black beans": "black bean", "beans": "kidney bean", "white beans": "white bean",
        "green beans": "green bean", "spinach": "spinach", "amaranth": "spinach",
        "kale": "kale", "collard greens": "kale", "cabbage": "cabbage",
        "eggplants": "eggplant", "aubergine": "eggplant", "squash": "pumpkin",
        "potatoes": "potato", "carrots": "carrot", "mushrooms": "mushroom",
        "eggs": "egg", "butter": "butter", "clarified butter": "ghee",
        "yogurt": "yogurt", "yoghurt": "yogurt", "curd": "yogurt",
        "heavy cream": "heavy cream", "cream": "heavy cream", "milk": "milk",
        "cheese": "cheese", "cottage cheese": "cottage cheese", "honey": "honey",
        "sugar": "sugar", "brown sugar": "brown sugar", "jaggery": "palm sugar",
        "sesame": "sesame seed", "sesame seeds": "sesame seed", "walnuts": "walnut",
        "almonds": "almond", "cashews": "cashew", "pistachios": "pistachio",
        "raisins": "raisin", "dates": "date", "figs": "fig", "bananas": "banana",
        "mangoes": "mango", "papayas": "papaya", "pineapples": "pineapple",
        "avocados": "avocado", "cucumbers": "cucumber", "olives": "olive",
        "noodles": "noodle", "rice noodles": "rice noodle", "pasta": "pasta",
        "bread": "bread", "flatbread": "bread", "dough": "flour",
    }
    for k, target in extra_bridges.items():
        if target in lookup:
            lookup.setdefault(k, lookup[target])
    return active_ids, lookup


def map_ingredients_to_active_vocab(
    raw_ings: list[str],
    ings: list[str],
    active_ids: set[int],
    lookup: dict[str, int],
    pre_ids: list[int] | None = None,
    strip_hypernyms: bool = False,
) -> tuple[list[int], list[str]]:
    """Map ingredient strings (or pre-mapped IDs) strictly onto active non-dead vocab IDs."""
    out_ids: list[int] = []
    seen: set[int] = set()
    # Canonical collapse for redundant harvest pairs (e.g. corn meal + corn flour -> cornmeal)
    redundant_collapse = {
        "corn meal": "cornmeal", "corn flour": "cornmeal",
        "chili pepper": "chili", "sweet pepper": "bell pepper",
        "peanut oil": "peanut", "tomato sauce": "tomato",
    }

    def _add(iid: int) -> None:
        if iid not in active_ids:
            return
        nm = ings[iid].lower()
        if nm in ALWAYS_SKIP_VOCAB:
            return
        if strip_hypernyms and nm in HARVEST_HYPERNYM_INGS:
            return
        if strip_hypernyms and nm in redundant_collapse:
            canon = lookup.get(redundant_collapse[nm])
            if canon is not None and canon in active_ids:
                iid = canon
        if iid not in seen:
            out_ids.append(iid)
            seen.add(iid)

    if pre_ids:
        for k in pre_ids:
            _add(k)

    for raw in raw_ings or []:
        if not raw:
            continue
        s = fold_ascii(str(raw))
        s = re.sub(r"\([^)]*\)", " ", s)
        s = re.sub(r"[^a-z\s'-]", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        if not s:
            continue
        iid = lookup.get(s)
        if iid is None and s.endswith("s") and len(s) > 3:
            iid = lookup.get(s[:-1])
        if iid is None and s.endswith("es") and len(s) > 4:
            iid = lookup.get(s[:-2])
        if iid is None:
            # Try 2-word / 1-word suffix match
            toks = s.split()
            for k in (2, 1):
                if len(toks) >= k:
                    cand = " ".join(toks[-k:])
                    if cand in lookup:
                        iid = lookup[cand]
                        break
                    if cand.endswith("s") and cand[:-1] in lookup:
                        iid = lookup[cand[:-1]]
                        break
        if iid is not None:
            _add(iid)

    return out_ids[:12], [ings[k] for k in out_ids[:12]]


def sanitize_clean_blurb(
    raw_blurb: str,
    name: str,
    country_name: str,
    fmt_label: str,
    lane: int,
    ing_names: list[str],
    is_sweet: bool,
    used_blurbs: set[str],
) -> str:
    """Produce a clean, unique, <= 108-char culinary blurb with 0 em-dashes, 0 Cyrillic, 0 jargon, 0 Wiki IPA/fragments."""
    b = unicodedata.normalize("NFC", str(raw_blurb or "")).strip()
    # Strip Wikipedia pronunciation parentheticals "(; Afrikaans: [...])" and IPA brackets "[...]"
    b = re.sub(r"\(\s*;[^)]*\)", "", b)
    b = re.sub(r"\[[^\]]+\]", "", b)
    b = re.sub(r"\(\s*\)", "", b)
    b = EM_EN_DASH_RE.sub(", ", b)
    b = CYRILLIC_RE.sub("", b)
    b = re.sub(r"\s+([,.;:])", r"\1", b)
    b = re.sub(r"\s+", " ", b).strip()
    # Reject truncated lowercase/punctuation Wikipedia fragments, unbalanced parens, non-Latin scripts, or Wiki artifacts
    if b and (b[0].islower() or b[0] in ",(;" or re.match(r"^(is|are|was|were|a|an)\s+", b)):
        b = ""
    if b and (b.count("(") != b.count(")") or NON_LATIN_RE.search(b) or WIKI_BAD_BLURB_RE.search(b)):
        b = ""
    if "(;" in b or "[" in b or "]" in b:
        b = ""
    if b and len(b) < 28:
        b = ""
    for _w, rx in BANNED_BLURB_RES:
        if rx.search(b):
            b = ""
            break
    if is_sweet and SWEET_SAVORY_BLURB_RE.search(b):
        b = ""
    if ROBOTIC_BLURB_RE.search(b):
        b = ""
    if re.search(r"\b(recipe|this dish is|is a dish of|is a traditional dish|popular in|also known as|click here|http)\b", b, re.I):
        b = ""
    # Reject wrong-country Wikipedia blurbs (e.g. "Filipino" in GF or "New Caledonia" in VU)
    if b:
        bl_f = fold_ascii(b)
        cn_f = fold_ascii(country_name)
        for foreign_tag in ("filipino", "philippines", "new caledonia", "new caledonian", "vietnamese", "japanese", "korean", "mexican", "indian", "chinese", "italian"):
            if re.search(rf"\b{foreign_tag}\b", bl_f) and foreign_tag[:5] not in cn_f:
                b = ""
                break

    # Trim cleanly to <= 108 chars if valid
    if b and len(b) >= 24:
        if len(b) > 108:
            cut = b[:105]
            if "." in cut[40:]:
                b = cut[: cut.rfind(".") + 1]
            else:
                b = cut.rsplit(" ", 1)[0].rstrip(",;:- ") + "."
        if not b.endswith("."):
            b = b.rstrip(",;:-! ") + "."
        if re.search(r"\b(and|with|in|of|or|the|a|an|for|to|from)\.\s*$", b, re.I):
            b = ""
        if b and len(b) <= 108 and b not in used_blurbs:
            return b

    # Clean non-robotic dish-specific fallback
    boring = {"vegetable oil", "olive oil", "flour", "water", "salt", "black pepper", "sugar", "butter"}
    distinct = [x for x in ing_names if x not in boring]
    chosen = (distinct + [x for x in ing_names if x in boring])[:3]
    if len(chosen) >= 3:
        ing_phrase = f"{chosen[0]}, {chosen[1]}, and {chosen[2]}"
    elif len(chosen) == 2:
        ing_phrase = f"{chosen[0]} and {chosen[1]}"
    else:
        ing_phrase = chosen[0] if chosen else "regional spices"

    lane_verbs = {
        0: "tossed fresh with",
        1: "seared in a hot pan with",
        2: "char-grilled over flame with",
        3: "fried crisp and golden with",
        4: "simmered in aromatic broth with",
        5: "baked golden with",
        6: "slow-simmered until tender with",
    }
    verb = lane_verbs.get(lane, "prepared with")
    if is_sweet:
        noun = "sweet treat" if lane in (0, 3) else "traditional pastry"
        cands = [
            f"Classic {country_name} {noun} made with {ing_phrase}.",
            f"Sweet {country_name} dessert combining {ing_phrase}.",
            f"{name.split('(')[0].strip()}: {country_name} sweet {verb} {ing_phrase}.",
        ]
    else:
        fmt_nouns = {
            "Simmered Curry": "curry", "Soup & Broth": "soup", "Noodles & Pasta": "noodle dish",
            "Rice Dish": "rice dish", "Taco & Wrap": "wrap", "Flatbread & Pizza": "flatbread",
            "Dumpling & Filled": "stuffed pastry", "Charred & Grilled": "grilled dish",
            "Crisp & Fried": "crispy plate", "Wok & Glazed": "stir-fry",
            "Slow Braise & Roast": "braise", "Salad & Fresh": "fresh salad",
            "Dip & Small Plate": "small plate", "Egg & Skillet": "skillet dish",
            "Baked & Gratin": "oven bake",
        }
        noun = fmt_nouns.get(fmt_label, "specialty")
        if fmt_label == "Rice Dish" and re.search(r"\b(porridge|ugali|nshima|sadza|fufu|pap\b|papa\b|polenta|couscous|boule|to\b|millet|sorghum|cornmeal|maize|salamat)\b", fold_ascii(name)):
            noun = "grain porridge"
        cands = [
            f"Traditional {country_name} {noun} {verb} {ing_phrase}.",
            f"Regional {country_name} {noun} featuring {ing_phrase}.",
            f"{name.split('(')[0].strip()}: {country_name} {noun} {verb} {ing_phrase}.",
        ]
    for cand in cands:
        c = re.sub(r"\s+", " ", cand).strip()
        if len(c) > 108:
            short_ing = f"{chosen[0]} and {chosen[1]}" if len(chosen) >= 2 else ing_phrase
            c = f"Traditional {country_name} {noun} {verb} {short_ing}."
        if len(c) <= 108 and c not in used_blurbs:
            return c
    short_nm = name.split("(")[0].strip()[:36]
    return f"{short_nm}: {country_name} dish with {chosen[0] if chosen else 'house spices'}."[:108]


def infer_dish_taxonomy(
    name: str,
    blurb: str,
    ing_names: list[str],
    country_continent: str,
    cid: str,
    hint_category: str = "",
    *,
    preparation: tuple[int, int] | None = None,
    sweet: bool | None = None,
) -> dict[str, Any]:
    """Full V15-clean taxonomy, bitmask, time & flavor inference for a new dish."""
    nf = fold_ascii(name)
    bf = fold_ascii(blurb)
    hc = fold_ascii(hint_category)
    ing_str = " ".join(ing_names)
    ing_set = set(ing_names)
    full_text = f"{nf} {ing_str}"
    # Split trailing "with ..." / "served with ..." side clauses so accompaniments never override head dish craft!
    head_nf = re.split(r"\b(?:served\s+with|topped\s+with|with)\b", nf, maxsplit=1)[0].strip() or nf
    head_bf = re.split(r"\b(?:served\s+with|topped\s+with|alongside|paired\s+with)\b", bf, maxsplit=1)[0].strip() or bf
    title_desc = f"{head_nf} {head_bf} {hc}"

    # 1. Sweet vs Savory polarity (NEVER sweet if real meat/fish OR hard savory aromatics are present!)
    raw_meat_a = compute_mask(full_text, V15_MEAT_HERO_PATTERNS)
    raw_prot_a = compute_mask(full_text, V15_PROTEIN_PATTERNS)
    has_animal_meat = (raw_meat_a != 0) or ((raw_prot_a & MEAT_PROT_BITS) != 0)
    has_hard_savory_ing = bool(ing_set & HARD_SAVORY_DESSERT_VETO_INGS)
    is_sweet = False
    is_explicit_sweet_bake = bool(
        re.search(r"\b(cake|tart|pie|pudding|bolo|cobbler|crisp|clafoutis|galette|strudel|cheesecake)\b", nf)
        and (ing_set & {"sugar", "brown sugar", "honey", "maple syrup"})
        and not has_animal_meat
        and not bool(ing_set & {"onion", "red onion", "garlic", "shallot", "scallion", "habanero", "jalapeno", "chili", "tomato", "soy sauce", "fish sauce", "curry powder", "cumin", "black-eyed peas", "kidney bean"})
    )
    if (
        not has_animal_meat
        and (is_explicit_sweet_bake or not has_hard_savory_ing)
        and ("dessert" in hc or "sweet" in hc or SWEET_TITLE_RE.search(nf))
        and (is_explicit_sweet_bake or not SAVORY_VETO_RE.search(nf))
    ):
        is_sweet = True

    if sweet is not None:
        is_sweet = sweet and not has_animal_meat

    # 2. Meat & protein bitmasks (fixed V15 patterns)
    meat_t = 0 if is_sweet else compute_mask(nf, V15_MEAT_HERO_PATTERNS)
    meat_a = 0 if is_sweet else compute_mask(full_text, V15_MEAT_HERO_PATTERNS)
    prot_t = 0 if is_sweet else compute_mask(nf, V15_PROTEIN_PATTERNS)
    prot_a = 0 if is_sweet else compute_mask(full_text, V15_PROTEIN_PATTERNS)

    has_meat_stock = bool(ing_set & MEAT_STOCK_OR_SAUCE_INGS)
    veg = 1 if (is_sweet or (meat_a == 0 and (prot_a & MEAT_PROT_BITS) == 0 and not has_meat_stock)) else 0
    if veg == 1:
        meat_t = 0
        meat_a = 0
        prot_t &= ~MEAT_PROT_BITS
        prot_a &= ~MEAT_PROT_BITS

    # 3. Primary base (0..7)
    if is_sweet:
        base = 7
    elif (meat_t & 0x03FFF000) or (meat_a & 0x03FFF000) or (prot_a & ((1 << 5) | (1 << 6))):
        base = 3  # Seafood
    elif (meat_t & (1 << 8)) or (meat_a & (1 << 8)) or (prot_a & (1 << 4)):
        base = 2  # Pork
    elif (meat_t & 0x0000000F) or (meat_a & 0x0000000F) or (prot_a & ((1 << 0) | (1 << 1) | (1 << 11))):
        base = 0  # Poultry
    elif (meat_t & 0x00000EF0) or (meat_a & 0x00000EF0) or (prot_a & ((1 << 2) | (1 << 3))):
        base = 1  # Beef & Lamb
    elif prot_a & ((1 << 8) | (1 << 10)):
        base = 4  # Tofu & Cheese
    elif re.search(r"\b(rice|noodle|pasta|bread|flatbread|porridge|couscous|polenta|fufu|ugali|millet|sorghum|cornmeal|oat|barley|wheat|dough)\b", title_desc):
        base = 6  # Pasta & Grain
    else:
        base = 5  # Plant-Based

    # 4. Cat (0..14), Format (0..15), Course (0..3), Lane (0..6), Mins (10..150)
    is_asian = (country_continent in ASIAN_CONTINENTS)
    if is_sweet:
        cat = CAT_IDX["dessert_sweet"]
        fmt = 15
        course = 3
        if re.search(r"\b(fried|fritter|fritters|donut|donuts|doughnut|doughnuts|churro|churros|beignet|beignets|puff[- ]?puff|mandazi|mandasi|mikate|makara|vitumbuwa|zitumbuwa|mahamri|lokma|jalebi|bunuelo|koeksister)\b", title_desc):
            lane = 3
            mins = det_int(name, 20, 32)
        elif re.search(r"\b(chilled|ice cream|gelato|mousse|tiramisu|no-bake|kulfi|degue|thiakry|sorbet)\b", title_desc):
            lane = 0
            mins = det_int(name, 14, 24)
        elif re.search(r"\b(tart|tarte|pie|melktert|cake|bolo|torte|cookie|biscuit|baklava|knafeh|pastry|strudel|bustrengo|scone|muffin|brownie|brioche|babka|stollen|panettone)\b", title_desc):
            lane = 5
            mins = det_int(name, 35, 58)
        elif re.search(r"\b(pudding|custard|flan|kheer|arroz doce|porridge|poached|simmered|ladob|bananas? au lait|halva|halwa|xalwo|canjica|compote)\b", title_desc):
            lane = 6
            mins = det_int(name, 25, 42)
        else:
            lane = 5
            mins = det_int(name, 35, 58)
    elif re.search(r"\b(ramen|pho\b|laksa|noodle soup|udon soup|soba soup|lagman|mohinga|thukpa|khao soi|batchoy|guksu)\b", title_desc):
        cat, fmt, course, lane, mins = CAT_IDX["noodle_soup"], 1, 1, 4, det_int(name, 35, 65)
    # Pasta in a regional broth (e.g. soupe de chalet) is not a dry pasta dish.
    elif hc != "soup" and re.search(r"\b(pasta|spaghetti|noodle|noodles|macaroni|lasagna|vermicelli|chow mein|pad thai|fideua|halushky|spatzle|naengmyeon)\b", title_desc):
        cat, fmt, course = CAT_IDX["dry_noodle_pasta"], 2, 1
        if "naengmyeon" in title_desc or re.search(r"\b(chilled|cold)\s+.*noodle", title_desc):
            lane, mins = 0, det_int(name, 12, 20)
        else:
            lane, mins = (1, det_int(name, 20, 35)) if is_asian else (4, det_int(name, 22, 40))
    elif re.search(r"\b(ceviche|crudo|tartare|carpaccio|sashimi|poke\b|kokoda|ika mata|ota ika|kinilaw|stroganina|gravlax|kitfo|raw fish|pickled herring)\b", title_desc):
        cat, fmt, course, lane, mins = CAT_IDX["raw_cured_seafood"], 11, 2, 0, det_int(name, 12, 22)
    elif re.search(r"\b(salad|slaw|tabbouleh|fattoush|salade|ensalada|insalata|achard|kachumber|smorrebrod)\b", title_desc) or (re.search(r"\bkimchi\b", nf) and not re.search(r"\b(soup|jjigae|stew|pancake|jeon|fried rice|noodle)\b", title_desc)):
        cat, fmt, course, lane, mins = CAT_IDX["fresh_salad"], 11, 2, 0, det_int(name, 10, 22)
    elif re.search(r"\b(soup|broth|chowder|bisque|borscht|borsch|sopa|caldo|shorba|chorba|harira|soto|sinigang|jjigae|potage|gumbo|bouillabaisse|yushka|kapusniak|bograch|nabe\b|paomo)\b", title_desc):
        cat, fmt, course, lane, mins = CAT_IDX["soup_broth"], 1, 1, 4, det_int(name, 35, 75)
    elif re.search(r"\b(biryani|pulao|pilaf|plov|paella|risotto|jollof|thieboudienne|fried rice|nasi|kabsa|mandi|maqluba|rice|porridge|congee|polenta|fufu|ugali|nsima|sadza|banosh|kulish|couscous|attieke|fonio|garri|eba|banku|kenkey|to\b|tuwo)\b", title_desc):
        cat, fmt, course = CAT_IDX["rice_grain_dish"], 3, 1
        lane = 1 if "fried rice" in title_desc else 6
        mins = det_int(name, 25, 50)
    elif re.search(r"\b(dumpling|gyoza|pierogi|pelmeni|vareniki|varenyky|manti|khinkali|momo|samosa|empanada|borek|burek|spanakopita|pasty|meat pie|pot pie|pastilla|tamale|dolma|sarma|holubtsi|stuffed|pastry|turnover|fatayer|sfiha|kibbeh|coxinha|knish)\b", title_desc):
        cat, fmt, course = CAT_IDX["dumpling_filled"], 6, 0
        lane = 3 if re.search(r"\b(fried|samosa|empanada|coxinha|kibbeh)\b", title_desc) else 5
        mins = det_int(name, 30, 55)
    elif re.search(r"\b(taco|burrito|quesadilla|wrap|sandwich|burger|banh mi|shawarma|gyro|doner|arepa|pupusa|panini|roll|roti wrap|kathi)\b", title_desc):
        cat, fmt, course, lane, mins = CAT_IDX["wrap_taco_sandwich"], 4, 0, 1, det_int(name, 18, 35)
    elif re.search(r"\b(pizza|flatbread|naan|paratha|roti|chapati|dosa|injera|lahoh|khachapuri|pide|lahmacun|focaccia|bread|crepe|galette|blini|pancakes?|bindaetteok|jeon\b|nalysnyky|pampushky|kisra|aish|msemen)\b", title_desc):
        cat, fmt, course = CAT_IDX["flatbread_pizza_pancake"], 5, 0
        lane = 1 if re.search(r"\b(pancakes?|bindaetteok|jeon\b|crepe|dosa|blini|injera|lahoh|msemen|paratha|roti|nalysnyky)\b", title_desc) else 5
        mins = det_int(name, 20, 45)
    elif re.search(r"\b(stir[- ]?fri(?:ed)?|stir[- ]?fry|wok|bokkeum|champuru)\b", title_desc):
        cat, fmt, course, lane, mins = CAT_IDX["grilled_roasted_seared"], (9 if is_asian else 13), 0, 1, det_int(name, 16, 26)
    elif re.search(r"\b(frybread|fry bread|fried|crispy|fritter|akara|acaraje|pakora|bhaji|vada|croquette|schnitzel|katsu|tempura|falafel|deruny|latke|tostones|plantain chips|beignet)\b", title_desc):
        cat, fmt, course, lane, mins = CAT_IDX["crisp_fried"], 8, 0, 3, det_int(name, 18, 35)
    elif re.search(r"\b(hummus|baba ganoush|mutabbal|muhammara|tzatziki|guacamole|salsa|dip|spread|pate|chutney|sambal|mezze|tapenade|zaalouk|raita|relish|poutou|hot sauce|pepper sauce|achard)\b", title_desc):
        cat, fmt, course, lane, mins = CAT_IDX["dip_small_plate"], 12, 2, 0, det_int(name, 10, 20)
    elif re.search(r"\b(curry|masala|stew|braise|braised|ragout|ragu|goulash|tagine|tajine|rendang|gulai|adobo|mole|wat\b|mafe|yassa|egusi|moambe|nyembwe|calulu|moqueca|feijoada|cassoulet|dal|daal|chana|rajma|potjie|vereshchaka|pechenia|mataba|molho|mash|bean mash|greens|leaves|salona|thareed|marag|machboos|majboos|harees|madrooba|riha|tacho|minchi|eobok|jjigae|jeongol)\b", title_desc):
        cat = CAT_IDX["curry_stew_braise"]
        fmt = 0 if re.search(r"\b(curry|masala|korma|vindaloo|rendang|gulai|mole|wat\b|mafe|dal|daal|riha)\b", title_desc) else 10
        course, lane, mins = 0, 6, det_int(name, 38, 75)
    elif re.search(r"\b(omelet|omelette|frittata|shakshuka|menemen|scrambled|egg\b|kuku|chilaquiles)\b", title_desc):
        cat, fmt, course, lane, mins = CAT_IDX["egg_skillet"], 13, 0, 1, det_int(name, 15, 28)
    elif re.search(r"\b(grill|grilled|kebab|kabob|cevapi|qebapa|skewer|satay|suya|nyama choma|brochette|bbq|barbecue|charred|tandoori|tikka|asado|churrasco|mechoui|braai|jerk|inihaw|yakitori)\b", title_desc) or re.search(r"\bsmoked\b", head_nf):
        cat, fmt, course, lane, mins = CAT_IDX["grilled_roasted_seared"], 7, 0, 2, det_int(name, 25, 50)
    elif re.search(r"\bsauce\b", title_desc):
        cat, fmt, course, lane, mins = CAT_IDX["curry_stew_braise"], 10, 0, 6, det_int(name, 35, 65)
    elif re.search(r"\b(roast|roasted|baked|bake|gratin|casserole|oven)\b", title_desc):
        cat, fmt, course, lane, mins = CAT_IDX["grilled_roasted_seared"], 14, 0, 5, det_int(name, 38, 70)
    elif is_asian and re.search(r"\b(stir[- ]?fry|wok|glazed|teriyaki|sauteed)\b", title_desc):
        cat, fmt, course, lane, mins = CAT_IDX["grilled_roasted_seared"], 9, 0, 1, det_int(name, 18, 30)
    else:
        if re.search(r"\b(simmered|braised|rich|stew|cream|wine|leaves|greens|bean|beans|lentil|peanut|okra|palm oil|tomato|coconut|squash|mushroom)\b", f"{title_desc} {ing_str}"):
            cat, fmt, course, lane, mins = CAT_IDX["curry_stew_braise"], 10, 0, 6, det_int(name, 35, 60)
        elif re.search(r"\b(fresh|raw|chilled|cold|pickled|cured|marinated)\b", title_desc):
            cat, fmt, course, lane, mins = CAT_IDX["fresh_salad"], 11, 2, 0, det_int(name, 12, 20)
        elif re.search(r"\b(egg|eggs|omelet|frittata|breakfast|skillet)\b", f"{nf} {ing_str}"):
            cat, fmt, course, lane, mins = CAT_IDX["egg_skillet"], 13, 0, 1, det_int(name, 16, 26)
        else:
            cat, fmt, course, lane, mins = CAT_IDX["grilled_roasted_seared"], 14, 0, 5, det_int(name, 30, 50)

    if not is_sweet and re.search(r'\b(samsa|sambusa)\b', nf):
        cat, fmt, course = CAT_IDX['dumpling_filled'], 6, 0

    # 5. Archetype & Lineage (using fixed V15 classifiers + 8-bucket shifted-fmt guard!)
    techs = [5] if lane == 5 else ([7] if lane == 3 else ([6] if lane == 2 else ([17] if lane == 0 else ([3] if lane == 1 else [0]))))
    if preparation is not None:
        lane, technique = preparation
        techs = [technique]
        if lane == 0:
            mins = min(25, mins)
        elif lane == 6:
            mins = max(25, mins)
    arch = classify_archetype_v15(name, ing_names, techs, fmt, base, course, lane, cat)
    shifted_guard = {
        (4, ARCH_IDX["grilled_skewer_bbq"]): ARCH_IDX["taco_wrap_roll"],
        (5, ARCH_IDX["fried_crispy_cutlet"]): ARCH_IDX["flatbread_pizza"],
        (6, ARCH_IDX["rich_curry_stew"]): ARCH_IDX["dumpling"],
        (6, ARCH_IDX["braised_legume_dal"]): ARCH_IDX["dumpling"],
        (7, ARCH_IDX["seafood_stew_roast"]): ARCH_IDX["grilled_skewer_bbq"],
        (7, ARCH_IDX["roasted_meat_poultry"]): ARCH_IDX["grilled_skewer_bbq"],
        (8, ARCH_IDX["flatbread_pizza"]): ARCH_IDX["fried_crispy_cutlet"],
        (9, ARCH_IDX["dumpling"]): ARCH_IDX["stir_fry_noodle"],
        (10, ARCH_IDX["stuffed_pastry_pie"]): ARCH_IDX["rich_curry_stew"],
        (14, ARCH_IDX["seafood_stew_roast"]): ARCH_IDX["roasted_meat_poultry"],
    }
    if (fmt, arch) in shifted_guard:
        arch = shifted_guard[(fmt, arch)]
    lineage = infer_lineage_from_arch(name, blurb, ing_names, arch, fmt, base, lane, course, veg)
    if not is_sweet and re.search(r'\b(samsa|sambusa)\b', nf):
        lineage = 20  # silk_road_dumpling
    elif cat == CAT_IDX['soup_broth'] and lineage == 25:
        lineage = 14  # broth with a pastry garnish, not a baked pie

    # 6. Calibrated 6-axis flavor [rich, fiery, bright, savory, aromatic, sweet]
    has_chili = bool(re.search(r"\b(chili|chile|habanero|jalapeno|cayenne|berbere|harissa|bird eye|red chili|green chili|paprika|pepper flake|curry powder)\b", full_text))
    has_acid = bool(re.search(r"\b(lime|lemon|vinegar|tamarind|tomato|yogurt|sour cream|citrus|orange|mango|pineapple)\b", full_text))
    has_rich = bool(re.search(r"\b(butter|ghee|heavy cream|coconut milk|palm oil|peanut butter|peanut|cheese|sulguni|oil|pork|lamb|duck|egg)\b", full_text))
    has_arom = bool(re.search(r"\b(garlic|ginger|cumin|coriander|cardamom|cinnamon|clove|thyme|basil|cilantro|mint|dill|parsley|lemongrass|turmeric|garam masala|bay leaf|onion|shallot)\b", full_text))

    if is_sweet:
        flav = [
            0.62 if has_rich else 0.42,
            0.05,
            0.34 if has_acid else 0.18,
            0.22,
            0.52 if has_arom else 0.34,
            det_int(name, 68, 86) / 100.0,  # strictly >= 0.68!
        ]
    else:
        flav = [
            0.66 if has_rich else 0.44,
            0.64 if has_chili else 0.16,
            0.62 if has_acid else 0.28,
            0.78 if veg == 0 else 0.64,
            0.66 if has_arom else 0.42,
            0.24 if re.search(r"\b(sweet potato|plantain|pumpkin|coconut|carrot|honey|mango|banana)\b", full_text) else 0.15,
        ]

    return {
        "is_sweet": is_sweet,
        "course": course,
        "cat": cat,
        "fmt": fmt,
        "base": base,
        "veg": veg,
        "lane": lane,
        "mins": mins,
        "arch": arch,
        "lineage": lineage,
        "techs": techs,
        "flav": flav,
        "meat_title": meat_t,
        "meat_all": meat_a,
        "prot_title": prot_t,
        "prot_all": prot_a,
    }


def synthesize_v15_dish(
    atlas: dict[str, Any],
    dbin: DishesBin,
    cidx: int,
    name: str,
    raw_blurb: str,
    ing_ids: list[int],
    used_blurbs: set[str],
    hint_category: str = "",
    *,
    preparation: tuple[int, int] | None = None,
    sweet: bool | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Build an atlas dish record + DSH9 binary row with donor-blended z_soul/z_core/ctx."""
    ings: list[str] = atlas["ingredients"]
    fmts: list[str] = atlas["formats"]
    c_obj = atlas["countries"][cidx]
    ing_names = [ings[k] for k in ing_ids]
    ing_set = set(ing_ids)

    clean_nm = sanitize_title(name) or name.strip()
    tax = infer_dish_taxonomy(clean_nm, raw_blurb, ing_names, c_obj["continent"], c_obj["id"], hint_category,
                              preparation=preparation, sweet=sweet)
    blurb = sanitize_clean_blurb(
        raw_blurb, clean_nm, c_obj["name"], fmts[tax["fmt"]], tax["lane"], ing_names, tax["is_sweet"], used_blurbs
    )
    used_blurbs.add(blurb)

    # Select top-8 structural donors for z_soul / z_core / ctx
    dishes = atlas["dishes"]
    target_sweet = 1 if tax["is_sweet"] else 0
    scored: list[tuple[float, int]] = []
    for i, d in enumerate(dishes):
        if (dbin.dish_flags[i] & 1) != target_sweet:
            continue
        if preparation is not None and dbin.cat[i] != tax['cat']:
            continue
        sc = 0.0
        if dbin.arch[i] == tax["arch"]:
            sc += 4.2
        if dbin.cat[i] == tax["cat"]:
            sc += 3.6
        if d[1] == cidx:
            sc += 1.4
        if d[5] == tax["veg"]:
            sc += 1.0
        if d[10] == tax["lane"]:
            sc += 1.0
        sc += len(ing_set.intersection(d[7])) * 1.15
        if sc >= 4.5:
            scored.append((sc, i))

    scored.sort(reverse=True)
    donors = scored[:8] if scored else [(1.0, 0)]

    zs_avg = [0.0] * dbin.d_soul
    zc_avg = [0.0] * dbin.d_core
    ctx_avg = [0.0] * 20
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
        for j in range(20):
            ctx_avg[j] += w * (dbin.ctx[di][j] / 255.0)

    zs_row, zs_scale = DishesBin.pack_vec_int8([x / w_tot for x in zs_avg])
    zc_row, zc_scale = DishesBin.pack_vec_int8([x / w_tot for x in zc_avg])
    ctx_q = [max(0, min(255, int(round((ctx_avg[j] / w_tot) * 255.0)))) for j in range(20)]
    if c_obj.get("climate") == "tropical":
        ctx_q[8] = 0

    flav_q = [max(0, min(255, int(round(v * 255.0)))) for v in tax["flav"]]
    cp = rebuild_craft_probs([10] * 7, tax["lane"])

    nf = fold_ascii(clean_nm)
    full_text = f"{nf} {' '.join(ing_names)}"
    carrier = compute_mask(full_text, CARRIER_PATTERNS)
    if carrier == 0 and 0 <= tax["fmt"] < len(FMT_DEFAULT_CARRIER):
        carrier = FMT_DEFAULT_CARRIER[tax["fmt"]]
    spice_mask = compute_mask(full_text, SPICE_COMBO_PATTERNS)
    veg_t = compute_mask(nf, VEG_PRODUCE_PATTERNS)
    veg_a = compute_mask(full_text, VEG_PRODUCE_PATTERNS)
    hero_t_lo, hero_t_hi, hero_a_lo, hero_a_hi = compute_dish_hero_masks(clean_nm, ing_names, tax["is_sweet"])
    dessert_mask = classify_dessert_mask_v15(clean_nm, ing_names, tax["is_sweet"])

    dish_flags = 1 if tax["is_sweet"] else 0
    if tax["cat"] == CAT_IDX["dip_small_plate"]:
        dish_flags |= 2

    rec = [
        clean_nm,
        cidx,
        tax["fmt"],
        tax["base"],
        tax["mins"],
        tax["veg"],
        blurb,
        ing_ids,
        tax["techs"],
        tax["course"],
        tax["lane"],
    ]
    row = {
        "zs_row": zs_row,
        "zs_scale": zs_scale,
        "flav": flav_q,
        "arch": tax["arch"],
        "reg_spec": 200,
        "ctx": ctx_q,
        "lineage": tax["lineage"],
        "zc_row": zc_row,
        "zc_scale": zc_scale,
        "craft_probs": cp,
        "cook_cal": tax["mins"],
        "cat": tax["cat"],
        "subfmt": 0,
        "dish_flags": dish_flags,
        "quality": 6,
        "meat_title": tax["meat_title"],
        "meat_all": tax["meat_all"],
        "hero_t_lo": hero_t_lo,
        "hero_t_hi": hero_t_hi,
        "hero_a_lo": hero_a_lo,
        "hero_a_hi": hero_a_hi,
        "prot_title": tax["prot_title"],
        "prot_all": tax["prot_all"],
        "carrier": carrier,
        "dessert": dessert_mask,
        "spice_mask": spice_mask,
        "veg_title": veg_t,
        "veg_all": veg_a,
    }
    return rec, row


def has_ing_clone_collision(ing_ids: list[int], existing_sets: list[set[int]], max_jacc: float = 0.72) -> bool:
    s = set(ing_ids)
    for es in existing_sets:
        uni = len(s | es)
        if uni > 0 and len(s & es) / uni >= max_jacc:
            return True
    return False


def finalize_and_sync_atlas(
    atlas: dict[str, Any],
    dbin: DishesBin,
    drop_indices: set[int] | None = None,
    affected_cidxs: set[int] | None = None,
) -> dict[str, int]:
    """Apply drops, guard Page-1 stem collisions, sync country/kitchen dishCount, featuredIds & ingCounts."""
    dishes: list[list[Any]] = atlas["dishes"]
    n = len(dishes)
    drop_set = drop_indices or set()
    summary = {"dropped": len(drop_set), "p1_swaps": 0}

    keep_indices = [i for i in range(n) if i not in drop_set]
    check_cidxs = set(affected_cidxs or set())
    for di in drop_set:
        check_cidxs.add(dishes[di][1])

    # Page-1 stem collision guard for affected countries (> 15 dishes)
    if check_cidxs:
        by_c_pos: dict[int, list[int]] = defaultdict(list)
        for pos, orig_i in enumerate(keep_indices):
            by_c_pos[dishes[orig_i][1]].append(pos)
        for cidx in check_cidxs:
            c_positions = by_c_pos[cidx]
            if len(c_positions) <= 15:
                continue
            feats = {pos: p1_dish_features(dishes[keep_indices[pos]][0]) for pos in c_positions}
            seen: list[dict[str, Any]] = []
            for rank in range(15):
                pos = c_positions[rank]
                f = feats[pos]
                if any(p1_collides(f, prev) for prev in seen):
                    for cand_rank in range(15, len(c_positions)):
                        cpos = c_positions[cand_rank]
                        cf = feats[cpos]
                        if not any(p1_collides(cf, prev) for prev in seen):
                            keep_indices[pos], keep_indices[cpos] = keep_indices[cpos], keep_indices[pos]
                            f = cf
                            summary["p1_swaps"] += 1
                            break
                seen.append(f)

    if drop_set or summary["p1_swaps"] > 0:
        old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_indices)}
        atlas["dishes"] = [dishes[i] for i in keep_indices]
        atlas["featuredIds"] = [old_to_new[fid] for fid in atlas.get("featuredIds", []) if fid in old_to_new]
        dbin.reindex(keep_indices)

    new_dishes = atlas["dishes"]
    c_counts = Counter(d[1] for d in new_dishes)
    for idx_c, c_obj in enumerate(atlas["countries"]):
        c_obj["dishCount"] = c_counts[idx_c]
    for idx_k, k_obj in enumerate(atlas["kitchens"]):
        k_obj["dishCount"] = c_counts[idx_k]

    ing_counts = [0] * len(atlas["ingredients"])
    for d in new_dishes:
        for k in d[7]:
            if 0 <= k < len(ing_counts):
                ing_counts[k] += 1
    atlas["ingCounts"] = ing_counts
    return summary
