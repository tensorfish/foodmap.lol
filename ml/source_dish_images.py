#!/usr/bin/env python3
"""
Source real, free-licensed food photographs from Wikimedia Commons (via Wikidata P18
and Wikipedia pageimages) for the foodmap.lol catalog.

Zero AI-generated imagery. Every single image is individually verified against
Wikimedia Commons `imageinfo` (`extmetadata`) for:
  - Free reusable license (Public Domain, CC0, CC BY, CC BY-SA, FAL; zero NC/ND/Fair-use)
  - Photographic MIME type (JPEG / PNG / WebP; zero SVG / GIF / PDF / TIFF)
  - Minimum resolution (>= 300x200) and sane aspect ratio (0.55 <= w/h <= 2.6)
  - Non-food / diagram / flag / map / logo / portrait / raw-market / cookbook rejection
  - Commons category hygiene (rejecting License review needed, botany/taxonomy, scans, etc.)
  - Standard Wikimedia 500px thumbnail width (`iiurlwidth=500`) to comply with
    Wikimedia CDN caching policy and prevent 429/400 thumbnail rejections
  - Clean author + license + Commons file attribution stored per dish

Output:
  app/public/data/dish_images.json  (lazy-loaded outside app/public/model/)
  ml/external_sources/wikimedia_image_cache.json (gitignored resumable API cache)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import email.utils
import glob
import gzip
import html
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ML_DIR = ROOT / "ml"
EXT_DIR = ML_DIR / "external_sources"
ATLAS_PATH = ROOT / "app" / "public" / "model" / "atlas.json"
OUT_PATH = ROOT / "app" / "public" / "data" / "dish_images.json"
CACHE_PATH = EXT_DIR / "wikimedia_image_cache.json"

USER_AGENT = "foodmap.lol-image-sourcer/1.1 (https://foodmap.lol; Wikimedia Commons attribution pipeline)"

# Canonical JS-compatible variantId(iso2, name) from app/public/js/identity.js
def variant_id(iso2: str, name: str) -> str:
    title = re.sub(r"\s+", " ", name.strip())
    title = unicodedata.normalize("NFC", title).lower()
    out = []
    for ch in title:
        if ("a" <= ch <= "z") or ("0" <= ch <= "9"):
            out.append(ch)
        elif ch == " ":
            out.append("-")
        else:
            out.append(f"_{ord(ch):x}_")
    return f"v1-{iso2.lower()}-{''.join(out)}"


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    s = s.lower()
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


DEMONYMS = [
    "afghan", "albanian", "algerian", "american", "andorran", "angolan", "antiguan", "argentine",
    "argentinian", "armenian", "aussie", "australian", "austrian", "azerbaijani", "bahamian",
    "bahraini", "bangladeshi", "barbadian", "bajan", "belarusian", "belgian", "belizean", "beninese",
    "bermuda", "bermudian", "bhutanese", "bolivian", "bosnian", "botswanan", "brazilian", "british",
    "english", "scottish", "welsh", "irish", "bruneian", "bulgarian", "burkinabe", "burmese",
    "myanmar", "burundian", "cambodian", "khmer", "cameroonian", "canadian", "cape verdean",
    "central african", "chadian", "chilean", "chinese", "colombian", "comorian", "congolese",
    "costa rican", "croatian", "cuban", "cypriot", "czech", "danish", "djiboutian", "dominican",
    "dutch", "ecuadorian", "egyptian", "salvadoran", "emirati", "equatorial guinean",
    "equatoguinean", "eritrean", "estonian", "ethiopian", "fijian", "finnish", "french", "gabonese",
    "gambian", "georgian", "german", "ghanaian", "greek", "grenadian", "guatemalan", "guinean",
    "guyanese", "haitian", "honduran", "hungarian", "icelandic", "indian", "indonesian", "iranian",
    "persian", "iraqi", "israeli", "italian", "ivorian", "jamaican", "japanese", "jordanian",
    "kazakh", "kenyan", "korean", "kuwaiti", "kyrgyz", "lao", "laotian", "latvian", "lebanese",
    "lesotho", "liberian", "libyan", "lithuanian", "luxembourgish", "macedonian", "malagasy",
    "malawian", "malaysian", "maldivian", "malian", "maltese", "maori", "mauritanian", "mauritian",
    "mexican", "moldovan", "mongolian", "montenegrin", "moroccan", "mozambican", "namibian",
    "nepali", "nepalese", "new zealand", "nicaraguan", "nigerien", "nigerian", "norwegian", "omani",
    "pakistani", "palestinian", "panamanian", "papua new guinean", "png", "paraguayan", "peruvian",
    "filipino", "polish", "portuguese", "puerto rican", "qatari", "romanian", "russian", "rwandan",
    "samoan", "saudi", "senegalese", "serbian", "seychellois", "sierra leonean", "singaporean",
    "slovak", "slovenian", "somali", "south african", "spanish", "sri lankan", "sudanese",
    "surinamese", "swazi", "swedish", "swiss", "syrian", "tahitian", "taiwanese", "tajik",
    "tanzanian", "thai", "togolese", "tongan", "trinidadian", "tunisian", "turkish", "turkmen",
    "ugandan", "ukrainian", "uruguayan", "uzbek", "venezuelan", "vietnamese", "yemeni", "zambian",
    "zimbabwean", "cantonese", "sichuan", "szechuan", "hunan", "shaoxing", "punjabi", "bengali",
    "kerala", "gujarati", "goan", "hyderabadi", "kashmiri", "oaxacan", "yucatecan", "sicilian",
    "neapolitan", "venetian", "roman", "tuscan", "catalan", "basque", "andalusian", "galician",
    "bavarian", "swabian", "alsatian", "provencal", "breton", "norman", "flemish", "walloon",
    "cajun", "creole", "tex mex", "southern", "hawaiian", "okinawan", "kyoto", "osaka", "hokkaido",
    "fukuoka", "tokyo", "seoul", "busan", "cape malay", "javanese", "balinese", "padang",
    "sumatran", "sundanese", "penang", "malacca", "nyonya", "peranakan", "carpathian", "siberian",
    "levantine", "maghrebi", "anatolian", "ottoman", "quebecois", "charleston", "san francisco",
    "maryland", "kansas city", "new england", "seattle", "chicago", "new york", "saint lucian",
    "trini", "torzhok", "kaliningrad", "karelian", "buryat", "dhaka", "pyongyang",
]

TRAILING_DEMONYMS = [
    "mauritanien", "mauritanienne", "comorien", "comorienne", "guyanais", "guyanaise",
    "seychellois", "seychelloise", "centrafricain", "centrafricaine", "ecuatoguineano",
    "ecuatoguineana", "espanol", "espanola", "brasileiro", "brasileira", "uruguayo", "uruguaya",
    "mexicano", "mexicana", "mexicanos", "mexicanas", "argentino", "argentina", "peruano",
    "peruana", "colombiano", "colombiana", "chileno", "chilena", "cubano", "cubana", "venezolano",
    "venezolana", "dominicano", "dominicana", "portugues", "portuguesa", "frances", "francesa",
    "italiano", "italiana", "marocain", "marocaine", "tunisien", "tunisienne", "algerien",
    "algerienne", "senegalais", "senegalaise", "ivoirien", "ivoirienne", "camerounais",
    "camerounaise", "gabonais", "gabonaise", "congolais", "congolaise", "malgache", "libanais",
    "libanaise", "syrien", "syrienne", "guineen", "guineenne", "bissau guineen", "bissau guineenne",
]

DEM_RE = re.compile(r"^(?:" + "|".join(sorted(DEMONYMS, key=len, reverse=True)) + r")\s+", re.I)
TRAILING_DEM_RE = re.compile(
    r"(?<!\ba la)(?<!\balla)(?<!\bde la)(?<!\bde)\s+(?:"
    + "|".join(sorted(TRAILING_DEMONYMS, key=len, reverse=True))
    + r")$",
    re.I,
)

# Foreign geographic/regional qualifiers that should not be silently added in fuzzy matching
FOREIGN_QUALIFIERS = set(DEMONYMS) | {
    "tainan", "armenian", "afghani", "philippine", "kyrgyz", "ashkenazi", "quebec", "madrid",
    "bahrain", "kerala", "azores", "scotch", "iberian", "indian", "caribbean", "british",
}

GENERIC_STOP = {
    "bread", "breads", "rice", "soup", "soups", "stew", "stews", "curry", "curries", "salad",
    "salads", "cake", "cakes", "pie", "pies", "tart", "tarts", "cookie", "cookies", "biscuit",
    "biscuits", "pastry", "pastries", "noodle", "noodles", "pasta", "pastas", "dumpling",
    "dumplings", "pancake", "pancakes", "porridge", "porridges", "omelette", "omelet", "sandwich",
    "sandwiches", "burger", "burgers", "pizza", "pizzas", "sausage", "sausages", "steak", "steaks",
    "roast", "chicken", "beef", "pork", "lamb", "fish", "shrimp", "prawn", "tofu", "bean", "beans",
    "lentil", "lentils", "cheese", "yogurt", "pudding", "puddings", "custard", "custards",
    "ice cream", "sorbet", "fritter", "fritters", "kebab", "kebabs", "skewer", "skewers",
    "flatbread", "flatbreads", "wrap", "wraps", "roll", "rolls", "meatball", "meatballs", "cutlet",
    "cutlets", "broth", "broths", "gravy", "sauce", "sauces", "dip", "dips", "chutney", "salsa",
    "pickle", "pickles", "jam", "tea", "coffee", "juice", "wine", "beer", "milk", "butter", "egg",
    "eggs", "potato", "potatoes", "tomato", "onion", "garlic", "corn", "maize", "apple", "banana",
    "mango", "orange", "dish", "dishes", "food", "foods", "dinner", "lunch", "breakfast", "meal",
    "meals", "snack", "snacks", "dessert", "desserts", "main course", "side dish", "appetizer",
    "entree", "vegetable", "vegetables", "fruit", "fruits", "herb", "herbs", "spice", "spices",
    "fish soup", "chicken soup", "beef stew", "lamb stew", "vegetable soup", "fried rice",
    "fried chicken", "roast chicken", "grilled chicken", "grilled fish", "baked fish", "fried fish",
    "fruit salad", "green salad", "potato salad", "rice pudding", "chocolate cake", "apple pie",
    "cheese pie", "meat pie", "crab cakes", "spring roll", "fried noodles", "beef noodle soup",
    "pork belly", "suckling pig", "cream cheese", "dried lime", "wild rice", "flying fish",
    "onion soup", "fish chowder", "tuna salad",
}

GENERIC_FOOD_TOKENS = GENERIC_STOP | {
    "spicy", "crispy", "fried", "baked", "roasted", "grilled", "steamed", "braised", "poached",
    "chilled", "smoked", "stuffed", "sweet", "sour", "hot", "cold", "fresh", "traditional",
    "classic", "homemade", "style", "with", "and", "from", "slow", "cooked", "spiced", "herb",
    "herbed", "garlic", "ginger", "pepper", "chili", "chilli", "curry", "sauce", "gravy",
    "broth", "bowl", "plate", "dish", "food", "meat", "poultry", "seafood", "vegetable",
    "vegetables", "veggie", "green", "red", "white", "black", "yellow", "golden", "brown",
    "dried", "salted", "cured", "pickled", "fermented", "marinated", "glazed", "aussie",
    "southern", "northern", "eastern", "western", "royal", "street", "pub",
    # Expanded generic/non-English culinary & ingredient stop tokens (P0 #3)
    "pollo", "loaf", "mixed", "bermuda", "masala", "asado", "mince", "squid", "turtle",
    "catfish", "arrowroot", "pate", "salmon", "trout", "pork", "beef", "lamb", "duck", "goat",
    "crab", "shrimp", "prawn", "clam", "mussel", "oyster", "bean", "lentil", "potato",
    "tomato", "onion", "lemon", "lime", "apple", "banana", "coconut", "chocolate", "vanilla",
    "cheese", "butter", "cream", "milk", "egg", "flour", "sugar", "honey", "maple", "basil",
    "mint", "parsley", "cilantro", "roti", "pie", "tart", "cake", "soup", "stew", "salad",
    "rice", "bread", "noodle", "pasta", "fish", "chicken", "carne", "pescado", "cerdo",
    "arroz", "sopa", "torta", "pastel", "queso", "leche", "crema", "salsa", "frito", "frita",
    "asada", "guisado", "guisada", "escabeche", "boule", "bollo", "hornazo", "calamari",
    "tuna", "herring", "sardine", "mackerel", "anchovy", "lobster", "octopus", "scallop",
    "veal", "mutton", "venison", "rabbit", "turkey", "goose", "quail", "bacon", "ham",
    "sausage", "chorizo", "salami", "liver", "tripe", "tongue", "oxtail", "belly", "ribs",
    "wing", "wings", "breast", "thigh", "shank", "loin", "chop", "cutlet", "fillet", "filet",
    "steak", "roast", "ground", "minced", "shredded", "sliced", "diced", "chopped", "wrapped",
    "rolled", "layered", "cabbage", "carrot", "spinach", "kale", "lettuce", "cucumber",
    "eggplant", "aubergine", "zucchini", "squash", "pumpkin", "cassava", "plantain", "taro",
    "corn", "maize", "peas", "chickpea", "chickpeas", "peanut", "peanuts", "almond",
    "almonds", "walnut", "walnuts", "cashew", "pistachio", "sesame", "raisin", "raisins",
    "date", "dates", "mango", "pineapple", "papaya", "orange", "berry", "berries",
    "strawberry", "blueberry", "cherry", "peach", "pear", "plum", "apricot", "grape",
    "grapes", "melon", "watermelon", "avocado", "olive", "olives", "mushroom", "mushrooms",
    "tofu", "noodles", "dumplings", "pancakes", "fritters", "biscuits", "cookies", "cakes",
    "pies", "tarts", "soups", "stews", "salads", "curries", "breads", "rolls", "buns",
    "wraps", "burgers", "sandwiches", "skewers", "kebabs", "meatballs", "puffs", "bars",
    "rings", "chips", "fries", "custard", "pudding", "flan", "porridge", "chowder", "bisque",
    "chutney", "relish", "jelly", "syrup", "vinegar", "wine", "beer", "brandy", "whiskey",
    "cinnamon", "clove", "nutmeg", "cardamom", "cumin", "coriander", "turmeric", "saffron",
    "paprika", "oregano", "thyme", "rosemary", "sage", "dill", "fennel", "anise", "mustard",
    "horseradish", "wasabi", "miso", "tamari", "tamarind", "molasses", "caramel", "oriental",
}

# Broad/homonym Wikipedia redirect targets that must NOT be accepted via indirect en_probe redirects
BROAD_REDIRECT_BLOCK = {
    "harees", "adobo", "cholent", "mole (sauce)", "roti", "kofta", "pilaf", "meatball",
    "steaming", "arrowroot", "kho (cooking technique)", "bread", "rice", "soup", "stew",
    "cake", "pie", "salad", "sauce", "cheese", "flatbread", "rice pudding", "spanish omelette",
    "rum cake", "paratha", "brittle (food)", "samosa", "cassava cake", "tacacho",
}

FOOD_DESC_RE = re.compile(
    r"\b(dish(?:es)?|foods?|soups?|stews?|curr(?:y|ies)|breads?|cakes?|pastr(?:y|ies)|desserts?|"
    r"noodles?|pastas?|rice|salads?|sauces?|meats?|seafood|pies?|tarts?|dumplings?|kebabs?|"
    r"sausages?|cheeses?|sweets?|confections?|snacks?|meals?|cuisines?|porridges?|pancakes?|"
    r"flatbreads?|cookies?|biscuits?|sandwiches?|fritters?|puddings?|custards?|grilled|roasted|"
    r"fried|baked|steamed|braised|fermented|pickles?|condiments?|appetizers?|delicac(?:y|ies)|"
    r"breakfasts?|culinary|street food|cooking method|cooking technique|ramen|sushi|tacos?|"
    r"tamales?|empanadas?|biryani|pilafs?|plov|couscous|tagines?|omelettes?|omelets?|crepes?|"
    r"crêpes?|waffles?|doughnuts?|donuts?|buns?|rolls?|skewers?|cutlets?|meatballs?|chutneys?|"
    r"dips?|spreads?|broths?|chowders?|bisques?|risotto|paella|pizzas?|burgers?|salami|ham|bacon|"
    r"jerky|tofu|tempeh|kimchi|lentils?|dal|beans?|chickpeas?|hummus|falafel|gyoza|pierogi|"
    r"ravioli|lasagna|gnocchi|samosas?|pakoras?|ceviche|poke|sashimi|tartare|tortillas?|arepas?|"
    r"roti|naan|paratha|dosa|idli|soto|laksa|pho|goulash|ragout|fondue|shakshuka|baklava|halva|"
    r"churros?|beignets?|muffins?|scones?|brownies?|cupcakes?|cheesecakes?|flans?|sorbets?|"
    r"gelato|ice cream|fish (?:dish|soup|stew|curry|cake|pie|salad|fry|ball|head|paste|sauce))\b",
    re.I,
)

NON_FOOD_DESC_RE = re.compile(
    r"\b(film|movie|television|tv series|album|song|single by|musical|band|singer|rapper|"
    r"actor|actress|politician|footballer|player|author|writer|painter|village|town|city|"
    r"municipality|commune|district|province|county|river|mountain|island|lake|volcano|"
    r"genus of|species of|order of|family of|class of|suborder of|superfamily of|phylum of|"
    r"clade of|taxon|zoological|botanical|aquaculture|fishery|fisheries|agriculture|"
    r"companion planting|cultivar|moth|beetle|butterfly|bird|spider|snake|lizard|plant in the|"
    r"flowering plant|tree in the|novel|poem|book|magazine|newspaper|company|corporation|"
    r"software|video game|fictional character|mythological|deity|festival|dance|language|"
    r"ethnic group|tribe|surname|given name|airport|railway|station|football club|sports club)\b",
    re.I,
)

NON_FOOD_PAREN_RE = re.compile(
    r"\((?:agriculture|plant|genus|species|fish|animal|mammal|bird|insect|botany|biology|"
    r"zoology|taxonomy|film|movie|song|album|band|novel|book|magazine|newspaper|village|town|"
    r"city|municipality|province|region|country|island|river|mountain|lake|mythology|deity|"
    r"festival|dance|language|people|ethnic|tribe|company|brand|software|game|character|person|"
    r"disambiguation|surname|given name)\b",
    re.I,
)

# Word-bounded non-food / raw / unsuitable filename filter:
# Carefully rescues real food photos like Churchkhela, Boerenkool_stamppot,
# Tempura_by_GinkgoTelegraph, Olla_podrida_...Photographic..., Crossing_the_Bridge,
# Lokma_Galata_Bridge, Song_Fa_Bak_Kut_Teh,_New_Bridge_Rd, Stamp_and_go, and HK dim sum photos.
BAD_FILENAME_RE = re.compile(
    r"(?:"
    r"(?<![a-z])(?:flag[_\s-]of|locator|location[_\s-]map|map[_\s-]of|coat[_\s-]of[_\s-]arms|"
    r"blason|escudo|logo|icon|symbol|emblem|diagram|chart|graph|schema|chemical|molecule|"
    r"formula|coin|banknote|currency|poster|book[_\s-]cover|portrait|headshot|statue|monument|"
    r"facade|storefront|exterior|signboard|menu[_\s-]board|nutrition[_\s-]facts|placeholder|"
    r"no[_\s-]image|replace[_\s-]this|wiki[_\s-]?logo|commons[_\s-]logo|herbarium|botanical|"
    r"illustration|engraving|woodcut|lithograph|caricature|cartoon|gravestone|church|mosque|"
    r"cathedral|temple|street[_\s-]view|skyline|panorama[_\s-]of|aerophoto|satellite|"
    r"time[_\s-]series|aquaculture|siluriformes|companion[_\s-]planting|vendors?|vendeuses?|"
    r"shop[_\s-]in[_\s-]the|being[_\s-]sliced|uncooked|cochinillos|schweinebauch|zizania|zamia|"
    r"peeps|school[_\s-]lunch|at[_\s-]market[_\s-]in|being[_\s-]made[_\s-]in[_\s-]a[_\s-]pan|"
    r"palace[_\s-]grounds)(?![a-z])"
    r"|(?<![a-z])stamp(?![a-z])(?![_\s-]and[_\s-]go)"
    r"|(?<![a-z])femme[_\s-]"
    r"|cutting[_\s-].{1,30}[_\s-]into[_\s-]pieces"
    r"|recipe\.png$"
    r"|cream[_\s-]cheese\.jpg$"
    r"|wikidata.{0,20}birthday"
    r")",
    re.I,
)

# Commons pipe-delimited Categories blocklist (matched per individual category)
BAD_CATEGORY_RE = re.compile(
    r"(?:^|\|)\s*(?:"
    r"License review needed|"
    r"Maps of|Flags of|Coats of arms|Logos of|SVG |Diagrams|Charts|"
    r"Chemical structures|Drawings of|Paintings of|"
    r"(?:\d{4}s )?Cookbooks|Scanned (?:books|pages|documents|cookbooks|recipes)|"
    r"Street vendors|People at work|Portraits of|Portraits$|"
    r"Montages of|Fisheries|Permaculture|Polyculture|"
    r"Three Sisters \(agriculture\)|"
    r"Botany|Taxonomy|Herbarium|Plants of|Flora of|Plants$|"
    r"Packaging|Dried fruit stalls|National School Lunch Program|"
    r"Kanak people|"
    r"Ice cream shops|Ice cream parlors|"
    r"Food packaging|Product packaging"
    r")",
    re.I,
)

ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}

# Curated blocklist for known upstream Wikidata P18 / catalog_wikidata_links / non-food mistakes
BLOCKED_QIDS = {
    "Q109191849",  # Romanian lemon cake -> chocolate cake
    "Q65049504",   # Samoan poi -> Indian mango shake
    "Q1195276",    # Birthday cake -> Wikidata 10th birthday cake in Kerala
}

BLOCKED_VID_QIDS: dict[str, set[str]] = {
    "v1-ec-encebollado": {"Q177564"},         # pico de gallo; lets it fall back to en::Encebollado
    "v1-eg-kishk": {"Q1113301"},              # Kyrgyz kurt
    "v1-gb-welsh-cakes": {"Q29330"},          # Jaffa cakes
    "v1-gb-welsh-cookies": {"Q13266"},        # Dutch cookie tin
    "v1-us-new-england-dinner": {"Q772630"},  # Generic main course rumpsteak
}

BLOCKED_FILES = {
    f.lower()
    for f in (
        "Femme_kanak.jpg",
        "Bakdash_ice-cream_shop_in_the_old_souk_in_Damascus.jpg",
        "A_man_cutting_lerotse_into_pieces_to_be_ready_for_cooking_(Domboshaba_Cultural_2017).jpg",
        "Vendeuses_de_bananes_plantain.jpg",
        "Chimmichurri_vendor_republica_dominicana.jpg",
        "Loomi_at_market_in_Bahrain.JPG",
        "Philly_cream_cheese.jpg",
        "Garden_eggs_being_sliced.jpg",
        "Cochinillos-Mercado_de_la_Cebada.jpg",
        "Schweinebauch-2.jpg",
        "Sushi_bake,_uncooked.jpg",
        "Scripture_cake_recipe.png",
        "Time_series_for_global_aquaculture_of_true_salmon.png",
        "Siluriformes.png",
        "Three_Sisters_companion_planting_technique.jpg",
        "Zizania_palustris_(20150198216).jpg",
        "Zamia_integrifolia_Furnas_2015.jpg",
        "Wikidata's_10th_birthday_cake,_Kerala.jpg",
        "Coconut_cake_garnished_with_Peeps_candy.jpg",
        "Tuna_fish_sandwiches_for_the_National_School_Lunch_Program_(1).jpg",
        "Chocotorta_recipe.png",
    )
}

BLOCKED_VID_FILES: dict[str, set[str]] = {
    vid: {f.lower() for f in files}
    for vid, files in {
        "v1-za-cape-malay-yellow-rice-with-raisins": {"Afghani_lamb_kebab.jpg"},
        "v1-nz-new-zealand-mince-and-cheese-pie": {"Mince_Pie.jpg"},
        "v1-au-salt-and-pepper-squid": {"Red_Wine_&_Stuffed_Squid,_Calamari.jpg"},
        "v1-cu-lech_f3_n-asado": {"7520Santa_Rita_Pampanga_Duman_Festival_31.jpg"},
        "v1-do-pollo-guisado": {"Arroz-con-Pollo.jpg"},
        "v1-pe-escabeche-de-pollo": {"Arroz-con-Pollo.jpg"},
        "v1-mx-oaxacan-mole-negro": {"ChickRedMole.JPG"},
        "v1-mx-escabeche-oriental-de-pollo": {"Trucha_en_escabeche.jpg"},
        "v1-vn-ca-kho-to": {"Thit-kho-tieu-1.jpg"},
        "v1-lc-saint-lucian-roti": {
            "2020-05-08_19_34_28_Chapati_being_made_in_a_pan_in_the_Franklin_Farm_section_of_Oak_Hill,_Fairfax_County,_Virginia.jpg"
        },
        "v1-tt-buss-up-shut-roti": {
            "2020-05-08_19_34_28_Chapati_being_made_in_a_pan_in_the_Franklin_Farm_section_of_Oak_Hill,_Fairfax_County,_Virginia.jpg"
        },
        "v1-ph-chicken-adobo": {"Lomo_en_adobo-2009.jpg"},
        "v1-jo-jordanian-hareesa-_28_sweet-semolina-almond-cake_29_": {"Armenian_Harisa.JPG"},
        "v1-sz-swazi-goat-stew": {"Mangú_with_Veggie_Meat.JPG"},
        "v1-iq-tebit-_28_iraqi-stuffed-spiced-chicken_29_": {"Chol_001.jpg"},
        "v1-ga-gabonese-riz-au-gras-de-libreville-_28_spiced-rice_29_": {"Spiced_Indian_basmati_rice_dish.jpg"},
        "v1-al-albanian-fried-meatballs": {"Soup_with_meatballs-01.jpg"},
        "v1-ro-romanian-lemon-cake": {"Piece_of_chocolate_cake_on_a_white_plate_decorated_with_chocolate_sauce.jpg"},
        "v1-ws-samoan-poi": {"Mango_ka_shake.png"},
        "v1-dk-danish-birthday-cake": {"Wikidata's_10th_birthday_cake,_Kerala.jpg"},
        "v1-lk-sri-lankan-coconut-cake": {"Coconut_cake_garnished_with_Peeps_candy.jpg"},
        "v1-ec-encebollado": {"Salsa_mexicana.jpg"},
        "v1-eg-kishk": {"Fromage_kyrghize.jpg"},
        "v1-je-cabbage-loaf": {"Fool's_Gold_Loaf_(4770435252).jpg"},
        "v1-tc-mixed-fish-fry": {"PinchosAmericanos.jpg"},
        "v1-bm-bermuda-onion-soup": {"Bermuda_Fish_Chowder_at_The_Swizzle_Inn.jpg"},
        "v1-vi-p_e2_t_e9_": {"Paté_chinois.png"},
        "v1-re-beef-masala": {"Chicken_tikka_masala_(cropped).jpg"},
        "v1-se-swedish-meatballs": {"Soup_with_meatballs-01.jpg"},
        "v1-kr-sundae": {"StrawberrySundae.jpg"},
        "v1-td-boule-_28_chadian-millet-porridge-with-beef-sauce_29_": {"Boule_de_campagne_01.jpg"},
    }.items()
}

SITELINK_LANGS = (
    "enwiki", "frwiki", "eswiki", "dewiki", "itwiki", "ptwiki", "idwiki", "jawiki",
    "kowiki", "zhwiki", "zh_yuewiki", "mswiki", "ruwiki", "ukwiki", "snwiki", "arwiki",
    "fawiki", "viwiki", "tkwiki", "plwiki", "nlwiki", "trwiki", "svwiki", "fiwiki",
)


def parse_retry_after(val: str | None) -> float | None:
    if not val:
        return None
    s = val.strip()
    if s.isdigit():
        return max(0.5, min(60.0, float(s)))
    try:
        dt = email.utils.parsedate_to_datetime(s)
        delta = dt.timestamp() - time.time()
        if delta > 0:
            return max(0.5, min(60.0, delta))
    except Exception:
        pass
    return None


def api_get_json(url: str, params: dict, retries: int = 5) -> dict | None:
    full = url + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        if attempt == 0:
            time.sleep(0.06)  # Polite pacing for Wikimedia APIs
        req = urllib.request.Request(full, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                ra = parse_retry_after(e.headers.get("Retry-After") if e.headers else None)
                wait = ra if ra is not None else min(30.0, (2.0 ** attempt) + 0.5)
                time.sleep(wait)
                continue
            return None
        except Exception:
            if attempt < retries - 1:
                time.sleep(1.0 + attempt)
                continue
            return None
    return None


def parse_wiki_url(url: str) -> tuple[str, str] | None:
    m = re.match(r"^https?://([a-z0-9-]+)\.wikipedia\.org/wiki/([^#?]+)", url.strip())
    if not m:
        return None
    lang = m.group(1).lower()
    title = urllib.parse.unquote(m.group(2)).replace("_", " ").strip()
    if not title or ":" in title.split("/")[0] and title.split(":")[0].lower() in (
        "category", "file", "template", "portal", "wikipedia", "special", "help", "list"
    ):
        return None
    if title.lower().startswith("list of "):
        return None
    return (lang, title)


def clean_html_text(raw: str, max_len: int = 48) -> str:
    if not raw:
        return ""
    s = re.sub(r"<[^>]+>", " ", str(raw))
    s = html.unescape(s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""

    # Reject unexpanded MediaWiki templates like {{{photographer}}}
    if "{{{" in s or "}}}" in s:
        return ""

    # Extract username from "No machine-readable author provided. <User> assumed (based on copyright claims)."
    m_nmr = re.search(
        r"No machine-readable author provided\.?\s+(.+?)\s+assumed\s*\(based on copyright claims\)\.?",
        s,
        flags=re.I,
    )
    if m_nmr:
        s = m_nmr.group(1).strip()
    elif re.search(r"No machine-readable author provided", s, flags=re.I):
        return ""

    # Handle derivative work boilerplate: "File.jpg : OrigAuthor derivative work: NewUser"
    m_deriv = re.search(r"\bderivative\s+work\s*:\s*(.+)$", s, flags=re.I)
    if m_deriv:
        cand = m_deriv.group(1).strip()
        if cand:
            s = cand

    # Strip courtesy / notification notes (e.g. "I would appreciate being notified if you use my...")
    s = re.sub(r"(?:^|[.;]\s*)(?:I would appreciate|Please notify|If you use this|Feel free to).*$", "", s, flags=re.I).strip()
    if not s:
        return ""

    # Reject "Transferred from <lang>.wikipedia to Commons..." and camera-only "Own work This photograph..."
    if re.match(r"^(?:Transferred\s+from\s+\S+\s+to\s+Commons|Own\s+work\s+This\s+photograph)", s, flags=re.I):
        return ""

    # Extract author from "I ( <User> ) took this photograph." / "Photo made by <Name> and uploaded..."
    m_itook = re.match(r"^I\s*\(\s*([^)]+?)\s*\)\s+took\s+this\b", s, flags=re.I)
    if m_itook:
        s = m_itook.group(1).strip()
    m_made = re.match(r"^Photo(?:graph)?\s+made\s+by\s+(.+?)\s+and\s+uploaded\b", s, flags=re.I)
    if m_made:
        s = m_made.group(1).strip()

    # Strip EXIF "Camera location ..." suffix
    s = re.sub(r"\s+Camera\s+location\s+.*$", "", s, flags=re.I).strip()

    # Strip Wiki talk/signature timestamps like "-- Xocolatl 16:41, 11 May 2008 (UTC)"
    s = re.sub(r"^[-–—]+\s*", "", s).strip()
    s = re.sub(r"\s+\d{1,2}:\d{2},\s+\d{1,2}\s+[A-Za-z]+\s+\d{4}\s*\(UTC\).*$", "", s, flags=re.I).strip()

    # Strip boilerplate Commons prefixes FIRST (including "The original uploader was ", "Photo taken by ", "This file is a work by ", "Flickr user: ")
    for _ in range(3):
        nxt = re.sub(
            r"^(?:The\s+)?(?:Original\s+uploader\s+was\s+|Photo(?:graph)?\s+taken\s+by\s+|"
            r"Photo(?:graph)?\s+by\s+|Taken\s+by\s+|This\s+file\s+is\s+a\s+work\s+by\s+|"
            r"Image\s+by\s+|Picture\s+by\s+|Uploaded\s+by\s+|Author\s*:\s*|By\s+|"
            r"Flickr(?:\.com)?\s+user\s*:?\s*|(?:w:)?(?:[a-z-]+:)?User:|User\s+|Commons:|File:)",
            "",
            s,
            flags=re.I,
        ).strip()
        if nxt == s:
            break
        s = nxt

    # Extract real username from "me ( ... )" / "MyName ( ... )"
    m_me = re.match(r"^(?:me|myname)\s*\(\s*(.+?)\s*\)\s*$", s, flags=re.I)
    if m_me:
        s = m_me.group(1).strip()

    # Strip inline "original uploader was ..." ONLY after an actual author name (e.g. "Jon Sullivan The original uploader was...")
    s = re.sub(r"(?<=\S)\s+(?:[-–—;,]\s*)?(?:the\s+)?original\s+uploader\s+was\s+.*$", "", s, flags=re.I).strip()

    # Strip interwiki / wiki User: prefixes anywhere (e.g. "w:en:User:Judgej", "ja:User:Hadge", "( User:Hdamm )")
    s = re.sub(r"(?:^|(?<=[\s(/]))(?:w:)?(?:[a-z-]+:)?user:\s*", "", s, flags=re.I).strip()
    s = re.sub(r"(?:^|(?<=[\s(/]))flickr(?:\.com)?\s+user\s*:\s*", "", s, flags=re.I).strip()

    # Strip parenthetical uploader/talk/contribs/flickr boilerplate (allowing inner whitespace; loop for nested parens)
    for _ in range(2):
        nxt = re.sub(
            r"\s*\(\s*(?:talk|contribs|page does not exist|Wikimedia Commons|a\s+flickr\s+user|flickr|"
            r"originally\s+uploaded\s+by[^)]*|as\s+stated\s+by[^)]*|de|en|fr|es|ja)\s*\)",
            "",
            s,
            flags=re.I,
        ).strip()
        if nxt == s:
            break
        s = nxt

    # Normalize spaces immediately inside parentheses: "( Okki )" -> "(Okki)"
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    # Collapse redundant identical parenthetical alias: "Hellahulla (Hellahulla)" -> "Hellahulla"
    m_dup = re.match(r"^(.+?)\s*\(\1\)\s*$", s, flags=re.I)
    if m_dup:
        s = m_dup.group(1).strip()

    # Strip trailing "on/at/of/@ Flickr"
    s = re.sub(r"\s+(?:on|at|of|@)\s+Flickr\.?$", "", s, flags=re.I).strip()

    # Strip "at English Wikipedia", "at German Wikipedia", "at lb.wikipedia", "on en.wikipedia", etc. (including inside parens)
    s = re.sub(
        r"\s+(?:at|on|from)\s+(?:[A-Za-z-]+\s+Wikipedia|[a-z0-9-]+\.wikipedia(?:\.org)?)\b\.?",
        "",
        s,
        flags=re.I,
    ).strip()

    # Handle raw URLs cleanly:
    # 1. "<Name> at https://..." or "<Name> (https://...)" -> keep <Name>
    s = re.sub(r"\s+(?:at|from|via)\s+https?://\S+", "", s, flags=re.I).strip()
    s = re.sub(r"\s*\(https?://[^)]+\)", "", s, flags=re.I).strip()
    # 2. Pure YouTube / Flickr / Instagram URLs -> extract readable handle if human-readable
    if re.match(r"^https?://", s, flags=re.I):
        m_yt = re.search(r"youtube\.com/(@?[A-Za-z0-9._-]+)", s, flags=re.I)
        m_fl = re.search(r"flickr\.com/(?:photos|people)/([^/?#\s]+)", s, flags=re.I)
        m_ig = re.search(r"instagram\.com/([A-Za-z0-9._-]+)", s, flags=re.I)
        if m_yt and m_yt.group(1).lower() not in ("watch", "channel", "user", "c"):
            s = m_yt.group(1).lstrip("@")
        elif m_fl and not re.match(r"^\d+@N\d+$", m_fl.group(1), flags=re.I):
            s = m_fl.group(1)
        elif m_ig and m_ig.group(1).lower() not in ("p", "reel", "explore"):
            s = m_ig.group(1)
        else:
            return ""
    # Strip any remaining inline URLs
    s = re.sub(r"https?://\S+", "", s, flags=re.I).strip()

    # Strip "from <Location>" suffix
    s = re.sub(r"\s+from\s+[A-Z][a-zA-Z\s,]+$", "", s).strip()
    # Strip stray outer quotes and trailing punctuation (do NOT strip ")" off balanced "(alias)"!)
    s = s.strip(" ,;:-–—|/\"'")
    if s.startswith("(") and s.endswith(")") and s.count("(") == 1 and s.count(")") == 1:
        s = s[1:-1].strip()

    # Normalize generic/duplicated unknown placeholders -> "" (caller falls back to Wikimedia Commons)
    low = re.sub(r"\s+", " ", s.lower()).strip()
    if not low or re.match(
        r"^(?:own work|original work|self-photographed|unknown|unknown author|unknown photographer|"
        r"anonymous|none|n/a|not provided|see below|flickr)(?:\s+(?:unknown|author|photographer|anonymous))*$",
        low,
    ):
        return ""
    if "unknown photographer" in low or "unknown author" in low or low == "anonymous":
        return ""

    if len(s) > max_len:
        s = s[: max_len - 1].rstrip(" ,;:-") + "…"
    return s


NC_ND_BLOCK_RE = re.compile(r"\b(?:by-)?n[cd]\b|fair use|copyrighted|non-free|restricted|unknown", re.I)


def normalize_license(raw: str, nonfree_val: str = "") -> str | None:
    if str(nonfree_val or "").strip().lower() in ("true", "1", "yes"):
        return None
    raw = str(raw or "").strip()
    if not raw:
        return None
    low = raw.lower()
    # Strictly block NC, ND, Fair Use, Copyrighted (word-bounded so "Netherlands" / "France" never false-match)
    if NC_ND_BLOCK_RE.search(low):
        return None
    if low.startswith("cc0") or "cc0" in low or "creative commons zero" in low:
        return "CC0"
    if "public domain" in low or low.startswith("pd-") or low == "pd":
        return "Public domain"
    m_sa = re.search(r"cc[\s-]*by[\s-]*sa[\s-]*([0-9]+\.[0-9]+)", low)
    if m_sa:
        return f"CC BY-SA {m_sa.group(1)}"
    m_by = re.search(r"cc[\s-]*by[\s-]*([0-9]+\.[0-9]+)", low)
    if m_by:
        return f"CC BY {m_by.group(1)}"
    if "cc-by-sa" in low or "cc by-sa" in low:
        return "CC BY-SA"
    if "cc-by" in low or "cc by" in low:
        return "CC BY"
    if re.search(r"\bfal\b|free art license", low):
        return "FAL"
    return None


def strip_demonyms(s: str) -> str:
    cur = norm_text(s)
    for _ in range(2):
        nxt = DEM_RE.sub("", cur).strip()
        if not nxt or nxt == cur or nxt in GENERIC_STOP:
            break
        cur = nxt
    nxt = TRAILING_DEM_RE.sub("", cur).strip()
    if nxt and len(nxt) >= 3 and nxt not in GENERIC_STOP:
        cur = nxt
    return cur


WIKI_STOP_WORDS = {
    "a", "an", "the", "of", "and", "with", "in", "on", "de", "la", "le", "les", "du", "des",
    "al", "el", "di", "da", "con", "y", "e", "et", "style", "dish", "food", "recipe",
}

_IE_PLURALS = {
    "cookies", "brownies", "hoagies", "pasties", "smoothies", "veggies", "pies", "pierogies",
    "calories", "conkies",
}


def deplural(w: str) -> str:
    if len(w) <= 3:
        return w
    if w in _IE_PLURALS:
        return w[:-1]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "zes", "oes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def norm_compound_sing(s: str) -> str:
    toks = [deplural(t) for t in s.split() if t]
    return "".join(toks)


# Defining dish format/head nouns that MUST NOT be dropped when matching a dish to a shorter wiki title
DISH_FORMAT_HEADS = {
    "pie", "tart", "tartlet", "soup", "stew", "salad", "pizza", "burger", "hamburger", "cheeseburger",
    "burrito", "wrap", "cake", "cookie", "cupcake", "brownie", "flan", "pasta", "spaghetti", "macaroni",
    "lasagna", "ravioli", "gnocchi", "sandwich", "noodle", "dog", "hotdog", "bar", "dip", "curry", "rice",
    "waffle", "puff", "smorrebrod", "smrrebrd", "sisig", "sinigang", "bistek", "dinakdakan", "nacho",
    "chimichanga", "cheesecake", "ring", "roll", "bun", "bread", "loaf", "pancake", "panqueque", "crepe",
    "dumpling", "taco", "quesadilla", "empanada", "arepa", "tamale", "risotto", "paella", "omelette",
    "omelet", "frittata", "quiche", "pudding", "custard", "mousse", "sorbet", "parfait", "trifle",
    "crumble", "cobbler", "galette", "strudel", "croissant", "muffin", "scone", "biscuit", "cracker",
    "chip", "fry", "hash", "casserole", "gratin", "bake", "skewer", "kebab", "sausage", "meatball",
    "patty", "cutlet", "wing", "rib", "steak", "chowder", "bisque", "broth", "ramen", "pho", "laksa",
    "gumbo", "chili", "goulash", "ragu", "ragout", "tagine", "pilaf", "plov", "biryani", "congee",
    "porridge", "grit", "polenta", "toast", "bruschetta", "crostini", "panini", "slider", "salsa",
    "chutney", "relish", "pesto", "glaze", "frosting", "icing", "syrup", "jam", "jelly", "marmalade",
    "compote", "curd", "sauce", "gravy", "dressing", "butter", "cheese", "gelato", "fudge", "toffee",
    "brittle", "bark", "truffle", "praline", "macaron", "meringue", "doughnut", "donut", "churro",
    "fritter", "pakora", "samosa", "bao", "gyoza", "pierogi", "pelmeni", "vareniki", "momo", "manti",
    "wonton", "sushi", "sashimi", "ceviche", "tartare", "carpaccio", "poke", "bibimbap", "donburi",
    "bowl", "platter", "pate", "terrine", "fondue", "shakshuka", "potpie", "pasty", "calzone",
    "flatbread", "focaccia", "baguette", "bagel", "pretzel", "tortilla", "roti", "naan", "paratha",
    "chapati", "dosa", "idli", "injera", "pita", "blini", "latke", "tempura", "katsu", "udon", "soba",
    "vermicelli", "tostada", "enchilada", "flauta", "gordita", "pupusa", "cachapa", "mofongo",
    "sopa", "tarta", "ensalada", "arroz", "pastel", "torta", "bocadillo", "empanadilla", "helado",
    "pastry", "dessert", "snack", "breadstick", "beignet", "eclair", "profiterole", "cannoli",
    "baklava", "halva", "lokum", "barfi", "ladoo", "gulab", "kheer", "payasam", "kulfi",
}

PRIMARY_PROTEINS = {
    "chicken", "beef", "pork", "lamb", "mutton", "goat", "duck", "turkey", "fish", "salmon", "tuna",
    "trout", "cod", "shrimp", "prawn", "crab", "lobster", "squid", "octopus", "tofu", "egg", "pollo",
    "carne", "pescado", "cerdo",
}

HEAD_SYN_GROUPS = [
    {"cake", "gateau", "torte"},
    {"donut", "doughnut"},
    {"omelet", "omelette"},
    {"fry", "fried", "chip"},
    {"cookie", "biscuit"},
    {"chili", "chilli"},
    {"kebab", "kabob", "kabab"},
    {"pilaf", "pulao", "plov", "pilau"},
]

INGREDIENT_ONLY_FUZZY_BLOCK = {
    "pork belly", "suckling pig", "cream cheese", "dried lime", "wild rice", "flying fish",
    "maple butter", "dulce de leche", "smoked salmon", "pickled herring", "acini di pepe",
    "pimento cheese", "cottage cheese", "chili oil", "yellow rice", "coconut milk", "soy sauce",
    "peanut butter", "olive oil", "arare", "rice cracker", "rice crackers",
}


def has_head_noun(head: str, token_set: set[str]) -> bool:
    if head in token_set:
        return True
    for g in HEAD_SYN_GROUPS:
        if head in g and (g & token_set):
            return True
    return False


def wiki_title_matches_dish(dish_name: str, wiki_title: str) -> bool:
    """Strict culinary matcher: prevents ingredient-only leaks, dropped dish head-nouns, and wrong-country titles."""
    wt_raw = str(wiki_title or "").strip()
    if not wt_raw:
        return False
    wt_low = wt_raw.lower()
    if wt_low.startswith("list of ") or "cuisine" in wt_low:
        return False
    if NON_FOOD_PAREN_RE.search(wt_raw):
        return False

    wt_no_paren = re.sub(r"\s*\([^)]*\)", "", wt_raw).strip()
    wt_full = norm_text(wt_no_paren)
    wt = strip_demonyms(wt_no_paren)
    # Also preserve food-disambiguated parentheticals like "Afghan (biscuit)" or "Hokey pokey (ice cream)"
    wt_with_paren = norm_text(re.sub(r"[()]", " ", wt_raw))
    if not wt or (wt in GENERIC_STOP and wt_with_paren in GENERIC_STOP) or (wt_full in GENERIC_STOP and wt_with_paren == wt_full):
        return False

    dn_full = norm_text(dish_name)
    dn_core = strip_demonyms(dish_name)
    pm = re.search(r"\(([^)]+)\)", dish_name)
    dn_paren_raw = norm_text(pm.group(1)) if pm else ""
    dn_paren = strip_demonyms(pm.group(1)) if pm else ""

    # Exact match on full, demonym-stripped, parenthetical, or singularized compound (e.g. "Fish cakes" == "Fishcake", "Conkies" == "Conkie", "Afghan biscuits" == "Afghan (biscuit)")
    w_cands = [w for w in (wt_full, wt, wt_with_paren) if w]
    for cand in (dn_full, dn_core, dn_paren_raw, dn_paren):
        if not cand:
            continue
        c_ns = cand.replace(" ", "")
        c_sing = norm_compound_sing(cand)
        for w_cand in w_cands:
            if (
                cand == w_cand
                or c_ns == w_cand.replace(" ", "")
                or (len(c_sing) >= 4 and c_sing == norm_compound_sing(w_cand))
            ):
                return True

    # Prefix/subtitle match (e.g., "Koko ya Setswana: Botswanan..." -> "koko ya setswana")
    for sep in (":", " - ", " – ", " — "):
        if sep in dish_name:
            head = strip_demonyms(dish_name.split(sep, 1)[0])
            if head and (head == wt or head.replace(" ", "") == wt.replace(" ", "")):
                return True

    # --- Fuzzy branch: apply strict guards ---
    if wt in INGREDIENT_ONLY_FUZZY_BLOCK or wt_full in INGREDIENT_ONLY_FUZZY_BLOCK:
        return False

    # Prevent sweet butterscotch / date scotch pies from matching savory Scottish "Scotch pie"
    if wt_full == "scotch pie" and ("butter" in dn_full or "date" in dn_full):
        return False

    # Reject if wiki title introduces a foreign/regional qualifier absent from the dish name
    # (e.g., "Puerto Rican Shrimp & Rice" -> "Tainan shrimp rice", "Jordanian Hareesa" -> "Armenian Harisa")
    d_raw_toks = set(dn_full.split())
    w_raw_toks = set(wt_full.split())
    extra_w_raw = w_raw_toks - d_raw_toks
    if any(tok in FOREIGN_QUALIFIERS for tok in extra_w_raw):
        return False

    d_toks = [t for t in dn_core.split() if t not in WIKI_STOP_WORDS and len(t) > 1]
    w_toks = [t for t in wt.split() if t not in WIKI_STOP_WORDS and len(t) > 1]
    if not d_toks or not w_toks:
        return False

    d_norm_set = {deplural(t) for t in d_toks}
    w_norm_set = {deplural(t) for t in w_toks}

    # 1. Trailing English head-noun preservation (before accompaniment prepositions like "with")
    d_pre_with = re.split(r"\b(?:with|con|avec|mit|served)\b", dn_core, maxsplit=1)[0].strip()
    d_pre_toks = [deplural(t) for t in d_pre_with.split() if t not in WIKI_STOP_WORDS and len(t) > 1]
    if d_pre_toks:
        tail = d_pre_toks[-1]
        if tail in DISH_FORMAT_HEADS and not has_head_noun(tail, w_norm_set):
            return False
        # Also prevent "Chicken With Yellow Rice" -> "Yellow rice" (dropping primary protein before "with")
        if d_pre_with != dn_core and tail in PRIMARY_PROTEINS and tail not in w_norm_set:
            return False

    # 2. Leading Romance head-noun preservation (e.g., "Panqueques con Dulce de Leche", "Arepa con Carne Asada")
    lead_toks = [deplural(t) for t in dn_core.split() if len(t) > 1]
    if lead_toks and re.search(r"\b(?:de|con|au|aux|di|alla)\b", dn_core):
        lead = lead_toks[0]
        if lead in DISH_FORMAT_HEADS and not has_head_noun(lead, w_norm_set):
            return False

    # 3. Wiki title trailing head-noun must also be compatible with the dish
    w_pre_with = re.split(r"\b(?:with|con|avec|mit)\b", wt, maxsplit=1)[0].strip()
    w_pre_toks = [deplural(t) for t in w_pre_with.split() if t not in WIKI_STOP_WORDS and len(t) > 1]
    if w_pre_toks:
        w_tail = w_pre_toks[-1]
        if w_tail in DISH_FORMAT_HEADS and not has_head_noun(w_tail, d_norm_set):
            return False

    d_set, w_set = set(d_toks), set(w_toks)
    inter = len(d_set & w_set)
    # Also allow singular/plural match in token overlap
    if inter == 0:
        inter = len(d_norm_set & w_norm_set)
    if inter == 0:
        return False

    # Single-word wiki title on a 3+ word dish is almost always just an ingredient
    if len(w_set) == 1 and len(d_set) >= 3:
        return False

    d_cov = len(d_norm_set & w_norm_set) / len(d_norm_set)
    w_cov = len(d_norm_set & w_norm_set) / len(w_norm_set)
    return d_cov >= 0.65 and w_cov >= 0.65


def build_local_links(atlas: dict) -> tuple[dict[int, str], dict[int, tuple[str, str]], dict[int, str], dict[int, list[str]]]:
    """Return (did -> qid, did -> (lang, wiki_title), did -> tier_tag, did -> extra_en_probe_titles)."""
    countries = atlas["countries"]
    dishes = atlas["dishes"]
    n = len(dishes)

    by_iso_name: dict[str, list[int]] = {}
    vid_by_did: list[str] = []
    for idx, d in enumerate(dishes):
        iso2 = countries[d[1]]["iso2"]
        vid_by_did.append(variant_id(iso2, d[0]))
        by_iso_name.setdefault(f"{iso2.lower()}::{d[0].strip().lower()}", []).append(idx)

    did_qid: dict[int, str] = {}
    did_wiki: dict[int, tuple[str, str]] = {}
    did_tier: dict[int, str] = {}
    did_extra_probes: dict[int, list[str]] = {}

    def qid_allowed(did: int, qid: str | None) -> bool:
        if not qid:
            return False
        if qid in BLOCKED_QIDS:
            return False
        if qid in BLOCKED_VID_QIDS.get(vid_by_did[did], set()):
            return False
        return True

    # Tier 1a: catalog_wikidata_links.json
    cl_path = EXT_DIR / "catalog_wikidata_links.json"
    if cl_path.exists():
        cl = json.loads(cl_path.read_text(encoding="utf-8")).get("links", {})
        for v in cl.values():
            did = v.get("dish_id")
            if did is not None and 0 <= did < n and dishes[did][0].lower() == v.get("name", "").lower():
                qid = v.get("qid")
                if qid_allowed(did, qid):
                    did_qid[did] = qid
                    did_tier[did] = "t1_cl"

    # Tier 1b: verified blurbs (matched strictly by iso2 + name AND wiki title must match the dish)
    for fn in ("wikidata_wiki_blurbs.json", "wiki_blurbs_wave2.json"):
        fp = EXT_DIR / fn
        if not fp.exists():
            continue
        blurbs = json.loads(fp.read_text(encoding="utf-8")).get("blurbs", {})
        for k, v in blurbs.items():
            iso2 = (v.get("iso2") or k.split("::")[0]).lower()
            nm = (v.get("name") or "").strip().lower()
            for did in by_iso_name.get(f"{iso2}::{nm}", []):
                dish_title = dishes[did][0]
                pw = parse_wiki_url(v.get("source_url") or "")
                url_ok = bool(pw and wiki_title_matches_dish(dish_title, pw[1]))
                qid = v.get("qid")
                # Guard blurb QIDs symmetrically against wiki_title_matches_dish when source_url is present
                if qid_allowed(did, qid) and did not in did_qid and (not pw or url_ok):
                    did_qid[did] = qid
                    did_tier.setdefault(did, "t1_blurb")
                if url_ok and did not in did_wiki:
                    did_wiki[did] = pw
                    did_tier.setdefault(did, "t1_blurb")

    # Tier 1c: regional harvest manifests (sorted for determinism)
    harvest_files = sorted(glob.glob(str(EXT_DIR / "*harvest*.json"))) + [
        str(EXT_DIR / "wiki_micro_territories.json"),
        str(EXT_DIR / "wiki_rotated_replacements.json"),
    ]
    for fn in harvest_files:
        fp = Path(fn)
        if not fp.exists():
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        for iso, cobj in (data.get("countries") or {}).items():
            for item in (cobj.get("dishes") or []):
                nm = (item.get("name") or "").strip().lower()
                for did in by_iso_name.get(f"{iso.lower()}::{nm}", []):
                    dish_title = dishes[did][0]
                    qid = item.get("qid")
                    if qid_allowed(did, qid) and did not in did_qid:
                        did_qid[did] = qid
                        did_tier.setdefault(did, "t1_harvest")
                    if did not in did_wiki:
                        for uk in ("source_url", "wiki_url", "url"):
                            pw = parse_wiki_url(item.get(uk) or "")
                            if pw and wiki_title_matches_dish(dish_title, pw[1]):
                                did_wiki[did] = pw
                                did_tier.setdefault(did, "t1_harvest")
                                break

    # Tier 1d: streetFood Wikipedia references
    for k, v in (atlas.get("streetFood") or {}).items():
        did = int(k)
        pw = parse_wiki_url(v.get("source") or "")
        if pw and did not in did_wiki and wiki_title_matches_dish(dishes[did][0], pw[1]):
            did_wiki[did] = pw
            did_tier.setdefault(did, "t1_street")

    # Tier 2: match remaining dishes against wikidata_dishes.json + wikidata_aliases.json + worldcuisines_kb.json
    wd_path = EXT_DIR / "wikidata_dishes.json"
    wa_path = EXT_DIR / "wikidata_aliases.json"
    wc_path = EXT_DIR / "worldcuisines_kb.json"

    if wd_path.exists():
        wd_dishes = json.loads(wd_path.read_text(encoding="utf-8")).get("dishes", [])
        wd_aliases = json.loads(wa_path.read_text(encoding="utf-8")).get("items", {}) if wa_path.exists() else {}

        idx_iso: dict[tuple[str, str], dict] = {}
        idx_global: dict[str, dict] = {}
        wd_by_canon: dict[str, dict] = {}

        def add_best(table, key, item):
            cur = table.get(key)
            if cur is None or item.get("sitelinks", 0) > cur.get("sitelinks", 0):
                table[key] = item

        for item in wd_dishes:
            if not item.get("is_q746549"):
                continue
            qid = item["qid"]
            if qid in BLOCKED_QIDS:
                continue
            isos = [x.lower() for x in (item.get("iso2") or [])]
            names = set()
            if item.get("label"):
                nl = norm_text(item["label"])
                names.add(nl)
                if len(nl) >= 3 and nl not in GENERIC_STOP:
                    add_best(wd_by_canon, nl, item)
            al = wd_aliases.get(qid)
            if isinstance(al, dict):
                for fld in ("aliases", "native_labels", "en_aliases"):
                    for v in (al.get(fld) or []):
                        names.add(norm_text(v))
            elif isinstance(al, list):
                for v in al:
                    names.add(norm_text(v))
            for nm in names:
                if len(nm) < 3 or nm in GENERIC_STOP:
                    continue
                for iso in isos:
                    add_best(idx_iso, (iso, nm), item)
                if item.get("sitelinks", 0) >= 2:
                    add_best(idx_global, nm, item)

        # Build WorldCuisines KB exact alias index -> (Wikidata item | canonical English name)
        wc_iso_qid: dict[tuple[str, str], dict] = {}
        wc_glob_qids: dict[str, set[str]] = {}
        wc_glob_item: dict[str, dict] = {}
        wc_glob_isos: dict[str, set[str]] = {}
        wc_en_fallback: dict[str, set[str]] = {}

        if wc_path.exists():
            wc_dishes = json.loads(wc_path.read_text(encoding="utf-8")).get("dishes", [])
            for wcd in wc_dishes:
                canon_raw = str(wcd.get("name") or "").strip()
                canon_n = norm_text(canon_raw)
                if not canon_n or canon_n in GENERIC_STOP:
                    continue
                wc_isos = [x.lower() for x in (wcd.get("iso2") or []) if x]
                wd_it = wd_by_canon.get(canon_n) or idx_global.get(canon_n)
                if wd_it is None:
                    for wiso in wc_isos:
                        if (wiso, canon_n) in idx_iso:
                            wd_it = idx_iso[(wiso, canon_n)]
                            break

                alias_norms = {canon_n}
                for av in (wcd.get("aliases") or {}).values():
                    an = norm_text(av)
                    if len(an) >= 3 and an not in GENERIC_STOP:
                        alias_norms.add(an)

                for an in alias_norms:
                    if len(an) < 3 or an in GENERIC_STOP:
                        continue
                    if wd_it is not None:
                        for wiso in wc_isos:
                            add_best(wc_iso_qid, (wiso, an), wd_it)
                        wc_glob_qids.setdefault(an, set()).add(wd_it["qid"])
                        add_best(wc_glob_item, an, wd_it)
                        wc_glob_isos.setdefault(an, set()).update(wc_isos)
                    else:
                        wc_en_fallback.setdefault(an, set()).add(canon_raw)

        def dish_candidates_norm(raw: str) -> list[str]:
            paren_m = re.search(r"\(([^)]+)\)", raw)
            paren_raw = norm_text(paren_m.group(1)) if paren_m else ""
            paren_dem = strip_demonyms(paren_m.group(1)) if paren_m else ""
            n1 = norm_text(raw)
            n2 = strip_demonyms(raw)
            cands = []
            for c in (n1, n2, paren_raw, paren_dem):
                if c and c not in cands:
                    cands.append(c)
            # Also before colon/dash subtitle
            for sep in (":", " - ", " – ", " — "):
                if sep in raw:
                    head = strip_demonyms(raw.split(sep, 1)[0])
                    if head and head not in cands:
                        cands.append(head)
            return cands

        for idx, d in enumerate(dishes):
            if idx in did_qid or idx in did_wiki:
                continue
            iso = countries[d[1]]["iso2"].lower()
            raw = d[0]
            cands = dish_candidates_norm(raw)

            matched_item = None
            tier = None
            # 2a. Exact country-scoped Wikidata match
            for c in cands:
                if len(c) >= 3 and c not in GENERIC_STOP and (iso, c) in idx_iso:
                    it = idx_iso[(iso, c)]
                    if qid_allowed(idx, it["qid"]):
                        matched_item = it
                        tier = "t2_iso"
                        break
            # 2b. Exact global Wikidata match (when Wikidata iso2 is empty or includes dish iso)
            if matched_item is None:
                for c in cands:
                    if len(c) >= 5 and c not in GENERIC_STOP and c in idx_global:
                        it = idx_global[c]
                        it_isos = [x.lower() for x in (it.get("iso2") or [])]
                        if qid_allowed(idx, it["qid"]) and (not it_isos or iso in it_isos):
                            matched_item = it
                            tier = "t2_glob"
                            break
            # 2c. WorldCuisines KB exact alias -> Wikidata QID (country-scoped first, then unambiguous global alias)
            if matched_item is None and wc_path.exists():
                for c in cands:
                    if len(c) >= 3 and c not in GENERIC_STOP and (iso, c) in wc_iso_qid:
                        it = wc_iso_qid[(iso, c)]
                        if qid_allowed(idx, it["qid"]):
                            matched_item = it
                            tier = "t2_wc"
                            break
            if matched_item is None and wc_path.exists():
                for c in cands:
                    if len(c) >= 5 and c not in GENERIC_STOP and c in wc_glob_qids:
                        # Only accept unambiguous global alias (maps to a single distinct Wikidata QID)
                        if len(wc_glob_qids[c]) == 1:
                            it = wc_glob_item[c]
                            if qid_allowed(idx, it["qid"]):
                                matched_item = it
                                tier = "t2_wc"
                                break
            if matched_item is not None:
                did_qid[idx] = matched_item["qid"]
                did_tier[idx] = tier
            elif wc_path.exists():
                # Record unambiguous WorldCuisines canonical English name for Stage 2 en_probe
                for c in cands:
                    if len(c) >= 4 and c in wc_en_fallback and len(wc_en_fallback[c]) == 1:
                        did_extra_probes[idx] = [next(iter(wc_en_fallback[c]))]
                        break

        # 2d. Thin-country rescue (< 3 local links): allow leading distinctive native dish name in same country
        #     (e.g. CF:"Maboké River Fish" -> Maboké, SC:"Ladob Bannann" -> Ladob) when not dropping a dish format head noun
        iso_local_counts: dict[str, int] = {}
        for idx, d in enumerate(dishes):
            if idx in did_qid or idx in did_wiki:
                iso_k = countries[d[1]]["iso2"].lower()
                iso_local_counts[iso_k] = iso_local_counts.get(iso_k, 0) + 1
        for idx, d in enumerate(dishes):
            if idx in did_qid or idx in did_wiki:
                continue
            iso = countries[d[1]]["iso2"].lower()
            if iso_local_counts.get(iso, 0) >= 3:
                continue
            raw = d[0]
            dn_core = strip_demonyms(raw)
            n2_toks = dn_core.split()
            if len(n2_toks) < 2:
                continue
            d_pre = re.split(r"\b(?:with|con|avec|mit|served)\b", dn_core, maxsplit=1)[0].strip()
            d_pre_toks = [deplural(t) for t in d_pre.split() if t not in WIKI_STOP_WORDS and len(t) > 1]
            d_tail = d_pre_toks[-1] if d_pre_toks else ""
            if d_tail in DISH_FORMAT_HEADS:
                continue
            lead_tok = n2_toks[0]
            if (
                len(lead_tok) >= 5
                and lead_tok not in GENERIC_FOOD_TOKENS
                and lead_tok not in DISH_FORMAT_HEADS
                and lead_tok not in PRIMARY_PROTEINS
                and lead_tok not in FOREIGN_QUALIFIERS
                and (iso, lead_tok) in idx_iso
            ):
                it = idx_iso[(iso, lead_tok)]
                if qid_allowed(idx, it["qid"]):
                    did_qid[idx] = it["qid"]
                    did_tier[idx] = "t2_iso"
                    iso_local_counts[iso] = iso_local_counts.get(iso, 0) + 1

    return did_qid, did_wiki, did_tier, did_extra_probes


def select_priority_unlinked(atlas: dict, linked_dids: set[int]) -> list[int]:
    """Select high-visibility dishes not yet linked: featuredIds + thin-country top dishes."""
    dishes = atlas["dishes"]
    priority: list[int] = []
    seen: set[int] = set()

    def add(did: int):
        if did not in linked_dids and did not in seen:
            seen.add(did)
            priority.append(did)

    # 1. All featuredIds
    for fid in atlas.get("featuredIds", []):
        add(fid)

    # 2. Group dishes by country; ensure every country gets top dishes checked if under-represented
    by_country: dict[int, list[int]] = {}
    linked_per_country: dict[int, int] = {}
    for did, d in enumerate(dishes):
        cid = d[1]
        by_country.setdefault(cid, []).append(did)
        if did in linked_dids:
            linked_per_country[cid] = linked_per_country.get(cid, 0) + 1

    # Prioritize top iconic dishes across every country (first 8 per country, up to 20 for very thin countries)
    for cid, dids in by_country.items():
        have = linked_per_country.get(cid, 0)
        cap = 20 if have < 3 else (16 if have < 6 else 8)
        for did in dids[:cap]:
            add(did)

    return priority


def candidate_wiki_titles(dish_name: str, extra_titles: list[str] | None = None) -> list[str]:
    """Generate clean sentence-case and exact English Wikipedia lookup titles for a dish."""
    raw = dish_name.strip()
    titles: list[str] = []

    def push(t: str):
        t = re.sub(r"\s+", " ", t).strip(" -–—:,")
        if len(t) < 3 or norm_text(t) in GENERIC_STOP:
            return
        sc = t[0].upper() + t[1:].lower()
        for variant in (sc, t):
            if variant not in titles:
                titles.append(variant)

    # 0. Any unambiguous WorldCuisines canonical English title
    for et in (extra_titles or []):
        push(et)

    # 1. Full title (without parenthetical)
    no_paren = re.sub(r"\s*\([^)]*\)", "", raw).strip()
    push(no_paren)

    # 2. Demonym-stripped title (leading + trailing)
    dem_stripped = no_paren
    for _ in range(2):
        nxt = DEM_RE.sub("", dem_stripped).strip()
        if not nxt or nxt.lower() == dem_stripped.lower():
            break
        dem_stripped = nxt
    dem_stripped = TRAILING_DEM_RE.sub("", dem_stripped).strip()
    if dem_stripped and dem_stripped.lower() != no_paren.lower():
        push(dem_stripped)

    # 3. Parenthetical content (both raw and demonym-stripped)
    pm = re.search(r"\(([^)]+)\)", raw)
    if pm:
        p_txt = pm.group(1).strip()
        push(p_txt)
        p_dem = DEM_RE.sub("", p_txt).strip()
        p_dem = TRAILING_DEM_RE.sub("", p_dem).strip()
        if p_dem and p_dem.lower() != p_txt.lower():
            push(p_dem)

    # 4. Before colon / dash subtitle
    for sep in (" - ", " – ", " — ", ":"):
        if sep in no_paren:
            head = no_paren.split(sep, 1)[0].strip()
            push(head)
            head_dem = DEM_RE.sub("", head).strip()
            head_dem = TRAILING_DEM_RE.sub("", head_dem).strip()
            if head_dem and head_dem.lower() != head.lower():
                push(head_dem)

    return titles[:6]


def batch_chunks(seq: list, size: int):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def evaluate_commons_raw(fn: str, raw: dict) -> dict:
    """Deterministically evaluate a cached raw Commons imageinfo record against all quality & hygiene rules."""
    if raw.get("missing"):
        return {"reject": "missing"}
    canon = str(raw.get("canon_title") or fn)
    mime = str(raw.get("mime") or "").lower()
    w = int(raw.get("w") or 0)
    h = int(raw.get("h") or 0)
    tw = int(raw.get("tw") or w)
    th = int(raw.get("th") or h)
    turl = str(raw.get("turl") or "").split("?", 1)[0]
    cats = str(raw.get("categories") or "")
    lic_raw = str(raw.get("license_raw") or "")
    nonfree = str(raw.get("nonfree") or "")

    fn_norm = fn.strip().replace(" ", "_")
    canon_norm = re.sub(r"^File:", "", canon, flags=re.I).strip().replace(" ", "_")
    if fn_norm.lower() in BLOCKED_FILES or canon_norm.lower() in BLOCKED_FILES:
        return {"reject": "blocked_file"}
    if mime not in ALLOWED_MIMES:
        return {"reject": f"mime:{mime}"}
    if w < 300 or h < 200:
        return {"reject": f"small:{w}x{h}"}
    ar = w / max(1, h)
    if ar < 0.55 or ar > 2.6:
        return {"reject": f"aspect:{ar:.2f}"}
    if BAD_FILENAME_RE.search(fn_norm) or BAD_FILENAME_RE.search(canon_norm):
        return {"reject": "bad_filename"}
    if BAD_CATEGORY_RE.search(cats):
        return {"reject": "bad_category"}
    lic = normalize_license(lic_raw, nonfree)
    if not lic:
        return {"reject": "license"}
    m_rel = re.match(r"^https?://(?:upload|thumb)\.wikimedia\.org/wikipedia/commons/(.+)$", turl)
    if not m_rel:
        return {"reject": "non_commons_url"}
    rel_path = m_rel.group(1)
    if "?" in rel_path or "#" in rel_path or " " in rel_path:
        return {"reject": "malformed_path"}
    parts = rel_path.split("/")
    if rel_path.startswith("thumb/"):
        if len(parts) != 5:
            return {"reject": "malformed_thumb_path"}
        out_w, out_h = tw, th
    else:
        if len(parts) != 3:
            return {"reject": "malformed_orig_path"}
        # MediaWiki returns thumbwidth=500 even for unscaled originals < 500px; use true dimensions!
        out_w, out_h = w, h

    author = clean_html_text(raw.get("artist_raw") or "")
    if not author:
        author = clean_html_text(raw.get("credit_raw") or "")
    if not author:
        author = "Wikimedia Commons"

    return {
        "ok": True,
        "path": rel_path,
        "author": author,
        "license": lic,
        "w": out_w,
        "h": out_h,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Source verified Wikimedia Commons food photos for foodmap.lol")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent Wikimedia API worker threads")
    ap.add_argument("--skip-priority-lookup", action="store_true", help="Skip Stage 2 Wikipedia title lookup")
    args = ap.parse_args()

    atlas = json.loads(ATLAS_PATH.read_text(encoding="utf-8"))
    countries = atlas["countries"]
    dishes = atlas["dishes"]
    n_dishes = len(dishes)

    # Load resumable cache
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    else:
        cache = {}
    cache.setdefault("qid_info", {})      # qid -> {"v": 2, "p18s": [...], "wiki": [lang, title]|None}
    cache.setdefault("wiki_img", {})      # "lang::title" -> filename|None
    cache.setdefault("en_probe", {})      # title -> {"title": str|None, "file": str|None, "desc": str}
    cache.setdefault("en_search", {})     # query -> [{"title": str, "file": str|None, "desc": str}]
    cache.setdefault("commons", {})       # "File..." -> raw_v=2 raw dict + evaluated fields

    def save_cache():
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".wm_cache_", suffix=".tmp", dir=str(CACHE_PATH.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False)
            os.replace(tmp_path, CACHE_PATH)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    print(f"Loaded atlas: {n_dishes:,} dishes across {len(countries)} countries")
    did_qid, did_wiki, did_tier, did_extra_probes = build_local_links(atlas)
    linked_local = set(did_qid) | set(did_wiki)
    print(f"Stage 1 (local): {len(did_qid):,} QIDs, {len(did_wiki):,} Wiki URLs, {len(linked_local):,} unique dishes")

    # Stage 2: Priority English Wikipedia title probe (strictly food-verified + redirect title validated!)
    did_probe_file: dict[int, str] = {}
    if not args.skip_priority_lookup:
        priority_dids = select_priority_unlinked(atlas, linked_local)
        # Also include dishes with unambiguous WorldCuisines English fallback names
        for did in did_extra_probes:
            if did not in linked_local and did not in priority_dids:
                priority_dids.append(did)

        cand_map: dict[int, list[str]] = {}
        titles_needed: set[str] = set()
        for did in priority_dids:
            ts = candidate_wiki_titles(dishes[did][0], did_extra_probes.get(did))
            cand_map[did] = ts
            for t in ts:
                entry = cache["en_probe"].get(t)
                if entry is None:
                    titles_needed.add(t)
                elif "title" not in entry and (entry.get("ok") or entry.get("desc")):
                    # Refresh legacy non-empty en_probe entries so we have resolved redirect title + file
                    titles_needed.add(t)

        print(f"Stage 2 (priority Wikipedia probe): {len(priority_dids):,} dishes, {len(titles_needed):,} titles to fetch/upgrade")
        if titles_needed:
            title_list = sorted(titles_needed)
            chunks = list(batch_chunks(title_list, 50))

            def fetch_en_probe(chunk: list[str]):
                res = api_get_json(
                    "https://en.wikipedia.org/w/api.php",
                    {
                        "action": "query",
                        "format": "json",
                        "redirects": 1,
                        "titles": "|".join(chunk),
                        "prop": "pageimages|description",
                        "piprop": "name",
                        "pilicense": "free",
                    },
                )
                return chunk, res

            done = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                for chunk, res in ex.map(fetch_en_probe, chunks):
                    done += 1
                    if not res or "query" not in res:
                        continue
                    q = res["query"]
                    norm_map = {x["from"]: x["to"] for x in q.get("normalized", [])}
                    redir_map = {x["from"]: x["to"] for x in q.get("redirects", [])}
                    pages_by_title = {}
                    for p in (q.get("pages") or {}).values():
                        if "missing" not in p:
                            pages_by_title[p["title"]] = p
                    for orig in chunk:
                        cur = norm_map.get(orig, orig)
                        cur = redir_map.get(cur, cur)
                        p = pages_by_title.get(cur)
                        if not p:
                            cache["en_probe"][orig] = {"title": None, "file": None, "desc": ""}
                            continue
                        desc = str(p.get("description") or "")
                        fname = p.get("pageimage")
                        # Always store raw title + file + desc so filter updates work deterministically offline
                        cache["en_probe"][orig] = {"title": p.get("title") or cur, "file": fname, "desc": desc}
                    if done % 15 == 0:
                        print(f"  en_probe {done}/{len(chunks)} batches...")
                        save_cache()
            save_cache()

        for did, ts in cand_map.items():
            dish_title = dishes[did][0]
            iso_d = countries[dishes[did][1]]["iso2"]
            vid_d = variant_id(iso_d, dish_title)
            blocked_f = BLOCKED_VID_FILES.get(vid_d, set())
            wc_aliases = did_extra_probes.get(did) or []
            pm_d = re.search(r"\(([^)]+)\)", dish_title)
            paren_norm = norm_text(pm_d.group(1)) if pm_d else ""
            for t in ts:
                info = cache["en_probe"].get(t)
                if not info or not info.get("file"):
                    continue
                fn_cand = info["file"].strip().replace(" ", "_")
                if fn_cand.lower().startswith("file:"):
                    fn_cand = fn_cand[5:]
                if fn_cand.lower() in blocked_f or fn_cand.lower() in BLOCKED_FILES:
                    continue
                desc = str(info.get("desc") or "")
                resolved_title = str(info.get("title") or t)
                if not FOOD_DESC_RE.search(desc) or NON_FOOD_DESC_RE.search(desc):
                    continue
                rt_low = resolved_title.lower()
                if rt_low.startswith("list of ") or "cuisine" in rt_low or NON_FOOD_PAREN_RE.search(resolved_title):
                    continue
                # Validate resolved redirect target against dish title (or unambiguous WorldCuisines canonical alias)
                title_ok = wiki_title_matches_dish(dish_title, resolved_title) or any(
                    wiki_title_matches_dish(wa, resolved_title) for wa in wc_aliases
                )
                if not title_ok:
                    # Allow curated Wikipedia redirects from a specific non-generic dish name
                    # (e.g. "Poronkäristys" -> "Sautéed reindeer", "Patbingsu" -> "Bingsu", "Poisson cru" -> "'Ota 'ika")
                    # while strictly blocking broad/homonym targets and generic English descriptions.
                    if rt_low in BROAD_REDIRECT_BLOCK or "cooking technique" in desc.lower():
                        continue
                    t_norm = norm_text(t)
                    # Skip generic parenthetical descriptions (e.g. "(Spiced Rice)" -> "Pilaf")
                    t_toks = [tok for tok in strip_demonyms(t).split() if tok not in WIKI_STOP_WORDS]
                    if not t_toks:
                        continue
                    all_generic = all(tok in GENERIC_FOOD_TOKENS or tok in FOREIGN_QUALIFIERS for tok in t_toks)
                    if all_generic:
                        continue
                    # If query came solely from parenthetical, require non-generic distinctive native term
                    if paren_norm and t_norm == paren_norm and len(t_toks) >= 2:
                        continue
                    title_ok = True
                if not title_ok:
                    continue
                did_probe_file[did] = fn_cand
                did_tier[did] = "t3_enprobe"
                break
        print(f"Stage 2 resolved {len(did_probe_file):,} food-verified priority dishes")

    # Stage 3a: Batch Wikidata wbgetentities for up to 3 P18 claims + 24-language sitelink fallback
    all_qids = sorted(set(did_qid.values()))
    uncached_qids = [
        q for q in all_qids
        if q not in cache["qid_info"] or cache["qid_info"][q].get("v") != 2
    ]
    print(f"Stage 3a (Wikidata P18+sitelinks): {len(all_qids):,} QIDs ({len(uncached_qids):,} to fetch/upgrade)")
    if uncached_qids:
        chunks = list(batch_chunks(uncached_qids, 50))

        def fetch_wd(chunk: list[str]):
            res = api_get_json(
                "https://www.wikidata.org/w/api.php",
                {
                    "action": "wbgetentities",
                    "format": "json",
                    "ids": "|".join(chunk),
                    "props": "claims|sitelinks",
                },
            )
            return chunk, res

        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for chunk, res in ex.map(fetch_wd, chunks):
                done += 1
                if not res or "entities" not in res:
                    continue
                ents = res["entities"]
                for qid in chunk:
                    ent = ents.get(qid) or {}
                    p18s: list[str] = []
                    claims = ent.get("claims") or {}
                    if "P18" in claims and claims["P18"]:
                        # Preferred rank first, then normal rank; skip deprecated
                        ordered = sorted(
                            (c for c in claims["P18"] if c.get("rank") != "deprecated"),
                            key=lambda c: 0 if c.get("rank") == "preferred" else 1,
                        )
                        for c in ordered:
                            dv = (c.get("mainsnak") or {}).get("datavalue") or {}
                            if dv.get("type") == "string" and dv.get("value"):
                                val = str(dv["value"])
                                if val not in p18s:
                                    p18s.append(val)
                                if len(p18s) >= 3:
                                    break
                    # ALWAYS save sitelink fallback across 24 languages even when P18 exists!
                    wiki_fb = None
                    sl = ent.get("sitelinks") or {}
                    for sk in SITELINK_LANGS:
                        if sk in sl and sl[sk].get("title"):
                            lang = sk[:-4].replace("_", "-")
                            wiki_fb = [lang, sl[sk]["title"]]
                            break
                    cache["qid_info"][qid] = {
                        "v": 2,
                        "p18": p18s[0] if p18s else None,
                        "p18s": p18s,
                        "wiki": wiki_fb,
                    }
                if done % 10 == 0:
                    print(f"  wikidata {done}/{len(chunks)} batches...")
                    save_cache()
        save_cache()

    # Collect Wikipedia titles that need pageimages resolution (direct wiki URLs + ALL used Wikidata fallback sitelinks)
    wiki_by_lang: dict[str, set[str]] = {}
    for did, (lang, title) in did_wiki.items():
        key = f"{lang}::{title}"
        if key not in cache["wiki_img"]:
            wiki_by_lang.setdefault(lang, set()).add(title)
    for qid in all_qids:
        info = cache["qid_info"].get(qid) or {}
        if info.get("wiki"):
            lang, title = info["wiki"]
            key = f"{lang}::{title}"
            if key not in cache["wiki_img"]:
                wiki_by_lang.setdefault(lang, set()).add(title)

    total_wiki_uncached = sum(len(s) for s in wiki_by_lang.values())
    print(f"Stage 3b (Wikipedia pageimages): {total_wiki_uncached:,} uncached titles across {len(wiki_by_lang)} languages")
    if total_wiki_uncached:
        tasks = []
        for lang, tset in sorted(wiki_by_lang.items()):
            for chunk in batch_chunks(sorted(tset), 50):
                tasks.append((lang, chunk))

        def fetch_wp(item: tuple[str, list[str]]):
            lang, chunk = item
            res = api_get_json(
                f"https://{lang}.wikipedia.org/w/api.php",
                {
                    "action": "query",
                    "format": "json",
                    "redirects": 1,
                    "titles": "|".join(chunk),
                    "prop": "pageimages",
                    "piprop": "name",
                    "pilicense": "free",
                },
            )
            return lang, chunk, res

        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for lang, chunk, res in ex.map(fetch_wp, tasks):
                done += 1
                if not res or "query" not in res:
                    continue
                q = res["query"]
                norm_map = {x["from"]: x["to"] for x in q.get("normalized", [])}
                redir_map = {x["from"]: x["to"] for x in q.get("redirects", [])}
                pages_by_title = {}
                for p in (q.get("pages") or {}).values():
                    if "missing" not in p:
                        pages_by_title[p["title"]] = p
                for orig in chunk:
                    cur = norm_map.get(orig, orig)
                    cur = redir_map.get(cur, cur)
                    p = pages_by_title.get(cur)
                    cache["wiki_img"][f"{lang}::{orig}"] = p.get("pageimage") if p else None
                if done % 15 == 0:
                    print(f"  wikipedia {done}/{len(tasks)} batches...")
                    save_cache()
        save_cache()

    # Map each dish -> ordered list of candidate Commons filenames
    dish_candidates: dict[int, list[str]] = {}
    all_files: set[str] = set()

    def add_cand(did: int, fname: str | None):
        if not fname:
            return
        fn = fname.strip().replace(" ", "_")
        if fn.lower().startswith("file:"):
            fn = fn[5:]
        if not fn:
            return
        lst = dish_candidates.setdefault(did, [])
        if fn not in lst:
            lst.append(fn)
            all_files.add(fn)

    for did in range(n_dishes):
        qid = did_qid.get(did)
        if qid:
            qi = cache["qid_info"].get(qid) or {}
            for p18 in (qi.get("p18s") or ([qi["p18"]] if qi.get("p18") else [])):
                add_cand(did, p18)
            if qi.get("wiki"):
                wl, wt = qi["wiki"]
                add_cand(did, cache["wiki_img"].get(f"{wl}::{wt}"))
        if did in did_wiki:
            wl, wt = did_wiki[did]
            add_cand(did, cache["wiki_img"].get(f"{wl}::{wt}"))
        if did in did_probe_file:
            add_cand(did, did_probe_file[did])

    # Stage 4: Batch Wikimedia Commons imageinfo verification (caching raw metadata for deterministic re-eval!)
    commons_eval: dict[str, dict] = {}

    def verify_commons_files(file_set: set[str]):
        uncached = [
            f for f in sorted(file_set)
            if f not in cache["commons"] or cache["commons"][f].get("raw_v") != 2
        ]
        if uncached:
            print(f"  Wikimedia Commons verify: {len(uncached):,} files to fetch/upgrade")
            chunks = list(batch_chunks(uncached, 50))

            def fetch_commons(chunk: list[str]):
                res = api_get_json(
                    "https://commons.wikimedia.org/w/api.php",
                    {
                        "action": "query",
                        "format": "json",
                        "redirects": 1,
                        "titles": "|".join(f"File:{f}" for f in chunk),
                        "prop": "imageinfo",
                        "iiprop": "url|size|mime|extmetadata",
                        "iiurlwidth": 500,
                    },
                )
                return chunk, res

            done = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                for chunk, res in ex.map(fetch_commons, chunks):
                    done += 1
                    if not res or "query" not in res:
                        continue
                    q = res["query"]
                    norm_map = {x["from"]: x["to"] for x in q.get("normalized", [])}
                    redir_map = {x["from"]: x["to"] for x in q.get("redirects", [])}
                    pages_by_title = {}
                    for p in (q.get("pages") or {}).values():
                        if "missing" not in p and p.get("imageinfo"):
                            pages_by_title[p["title"]] = p

                    for fn in chunk:
                        key_t = f"File:{fn}"
                        cur = norm_map.get(key_t, key_t)
                        cur = redir_map.get(cur, cur)
                        p = pages_by_title.get(cur)
                        if not p:
                            cache["commons"][fn] = {"raw_v": 2, "missing": True}
                            continue
                        ii = p["imageinfo"][0]
                        em = ii.get("extmetadata") or {}
                        lic_raw = str((em.get("LicenseShortName") or {}).get("value") or "").strip()
                        if not lic_raw:
                            lic_raw = str((em.get("UsageTerms") or {}).get("value") or "").strip()
                        raw_rec = {
                            "raw_v": 2,
                            "canon_title": cur,
                            "mime": str(ii.get("mime") or "").lower(),
                            "w": int(ii.get("width") or 0),
                            "h": int(ii.get("height") or 0),
                            "tw": int(ii.get("thumbwidth") or ii.get("width") or 0),
                            "th": int(ii.get("thumbheight") or ii.get("height") or 0),
                            "turl": str(ii.get("thumburl") or ii.get("url") or "").split("?", 1)[0],
                            "categories": str((em.get("Categories") or {}).get("value") or ""),
                            "artist_raw": str((em.get("Artist") or {}).get("value") or ""),
                            "credit_raw": str((em.get("Credit") or {}).get("value") or ""),
                            "license_raw": lic_raw,
                            "nonfree": str((em.get("NonFree") or {}).get("value") or ""),
                        }
                        cache["commons"][fn] = raw_rec
                    if done % 15 == 0:
                        print(f"  commons {done}/{len(chunks)} batches...")
                        save_cache()
            save_cache()

        for fn in file_set:
            raw_rec = cache["commons"].get(fn)
            if raw_rec and raw_rec.get("raw_v") == 2:
                commons_eval[fn] = evaluate_commons_raw(fn, raw_rec)
            elif raw_rec:
                commons_eval[fn] = raw_rec

    print(f"Stage 4 (Wikimedia Commons verify): {len(all_files):,} unique files")
    verify_commons_files(all_files)

    # Stage 4b: Targeted Wikipedia search fallback for uncovered featuredIds & thin/missing countries
    def has_verified_photo(did: int) -> bool:
        vid = variant_id(countries[dishes[did][1]]["iso2"], dishes[did][0])
        blocked = BLOCKED_VID_FILES.get(vid, set())
        for fn in dish_candidates.get(did, []):
            if fn.lower() in blocked:
                continue
            info = commons_eval.get(fn)
            if info and info.get("ok"):
                return True
        return False

    verified_per_country: dict[int, int] = {}
    by_country_dids: dict[int, list[int]] = {}
    for did, d in enumerate(dishes):
        cid = d[1]
        by_country_dids.setdefault(cid, []).append(did)
        if has_verified_photo(did):
            verified_per_country[cid] = verified_per_country.get(cid, 0) + 1

    fallback_dids: list[int] = []
    fb_seen: set[int] = set()
    for fid in atlas.get("featuredIds", []):
        if not has_verified_photo(fid) and fid not in fb_seen:
            fb_seen.add(fid)
            fallback_dids.append(fid)
    for cid, dids in by_country_dids.items():
        if verified_per_country.get(cid, 0) < 3:
            cap = 15 if verified_per_country.get(cid, 0) == 0 else 10
            for did in dids[:cap]:
                if not has_verified_photo(did) and did not in fb_seen:
                    fb_seen.add(did)
                    fallback_dids.append(did)

    if fallback_dids and not args.skip_priority_lookup:
        def search_query_for(did: int) -> str:
            raw = dishes[did][0].strip()
            return re.sub(r"\s*\([^)]*\)", "", raw).strip()

        queries_needed = sorted({
            search_query_for(did) for did in fallback_dids
            if search_query_for(did) not in cache["en_search"]
        })
        print(f"Stage 4b (featured & thin-country Wikipedia search): {len(fallback_dids)} dishes ({len(queries_needed)} uncached queries)")

        def fetch_search(q: str):
            res = api_get_json(
                "https://en.wikipedia.org/w/api.php",
                {
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrsearch": q,
                    "gsrlimit": 3,
                    "prop": "pageimages|description",
                    "piprop": "name",
                    "pilicense": "free",
                },
            )
            return q, res

        if queries_needed:
            done = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                for q, res in ex.map(fetch_search, queries_needed):
                    done += 1
                    hits = []
                    if res and "query" in res and "pages" in res["query"]:
                        pages = sorted(res["query"]["pages"].values(), key=lambda p: p.get("index", 999))
                        for p in pages:
                            hits.append({
                                "title": p.get("title", ""),
                                "file": p.get("pageimage"),
                                "desc": str(p.get("description") or ""),
                            })
                    cache["en_search"][q] = hits
                    if done % 50 == 0:
                        print(f"  en_search {done}/{len(queries_needed)}...")
                        save_cache()
            save_cache()

        new_files: set[str] = set()
        fb_matched = 0
        for did in fallback_dids:
            q = search_query_for(did)
            hits = cache["en_search"].get(q) or []
            dish_title = dishes[did][0]
            iso_d = countries[dishes[did][1]]["iso2"]
            vid = variant_id(iso_d, dish_title)
            blocked_f = BLOCKED_VID_FILES.get(vid, set())
            dn_core = strip_demonyms(dish_title)
            dn_toks = {
                t for t in dn_core.split()
                if (len(t) >= 4 or t == "pho") and t not in GENERIC_FOOD_TOKENS and t not in WIKI_STOP_WORDS and t not in FOREIGN_QUALIFIERS
            }
            pm = re.search(r"\(([^)]+)\)", dish_title)
            if pm:
                dn_toks |= {
                    t for t in strip_demonyms(pm.group(1)).split()
                    if (len(t) >= 4 or t == "pho") and t not in GENERIC_FOOD_TOKENS and t not in WIKI_STOP_WORDS and t not in FOREIGN_QUALIFIERS
                }

            # Compute dish trailing format head noun for conflict checking
            d_pre = re.split(r"\b(?:with|con|avec|mit|served)\b", dn_core, maxsplit=1)[0].strip()
            d_pre_toks = [deplural(t) for t in d_pre.split() if t not in WIKI_STOP_WORDS and len(t) > 1]
            d_tail = d_pre_toks[-1] if d_pre_toks else ""

            for h in hits:
                wt = h.get("title", "")
                fn = h.get("file")
                desc = h.get("desc", "")
                if not fn or not wt:
                    continue
                fn_norm = fn.strip().replace(" ", "_")
                if fn_norm.lower().startswith("file:"):
                    fn_norm = fn_norm[5:]
                if fn_norm.lower() in blocked_f or fn_norm.lower() in BLOCKED_FILES:
                    continue
                wt_low = wt.lower()
                if wt_low.startswith("list of ") or "cuisine" in wt_low or NON_FOOD_PAREN_RE.search(wt):
                    continue
                if not FOOD_DESC_RE.search(desc) or NON_FOOD_DESC_RE.search(desc):
                    continue

                # Regional dedicated meat pie article for AU/NZ savory meat pies
                aunz_pie_ok = (
                    iso_d in ("AU", "NZ")
                    and wt == "Meat pie (Australia and New Zealand)"
                    and "pie" in dish_title.lower()
                    and any(k in dish_title.lower() for k in ("meat", "mince", "beef"))
                )

                # Check head-noun compatibility if distinctive token match is used
                wt_no_paren = re.sub(r"\s*\([^)]*\)", "", wt).strip()
                wt_clean = strip_demonyms(wt_no_paren)
                wt_toks = {
                    t for t in wt_clean.split()
                    if (len(t) >= 4 or t == "pho") and t not in GENERIC_FOOD_TOKENS and t not in WIKI_STOP_WORDS and t not in FOREIGN_QUALIFIERS
                }
                # Exact distinctive culinary word overlap only (NO loose 4-char prefix matching!)
                distinctive_hit = bool(dn_toks & wt_toks)
                if distinctive_hit:
                    # Guard against head-noun mismatch (e.g., biscuit/cookie/custard vs cake/pie/soup)
                    w_norm_set = {deplural(t) for t in wt_clean.split() if len(t) > 1}
                    if d_tail in DISH_FORMAT_HEADS and not has_head_noun(d_tail, w_norm_set):
                        # Only allow if wiki title is a single distinctive native dish word (e.g. "Rendang", "Poutine", "Buuz", "Pho")
                        if len(wt_clean.split()) > 1:
                            distinctive_hit = False
                    # Guard against foreign-country mismatch in wiki title
                    w_raw_toks = set(norm_text(wt_no_paren).split())
                    d_raw_toks = set(norm_text(dish_title).split())
                    if any(tok in FOREIGN_QUALIFIERS for tok in (w_raw_toks - d_raw_toks)):
                        distinctive_hit = False

                if aunz_pie_ok or wiki_title_matches_dish(dish_title, wt) or distinctive_hit:
                    add_cand(did, fn_norm)
                    new_files.add(fn_norm)
                    did_tier[did] = "t4_search"
                    fb_matched += 1
                    break

        print(f"Stage 4b matched {fb_matched} fallback dishes ({len(new_files)} candidate files)")
        verify_commons_files(new_files)

    # Stage 5: Assemble compact deterministic manifest keyed by variantId with bounded reuse
    TIER_PRIORITY = {
        "t1_cl": 0,
        "t1_harvest": 1,
        "t1_street": 2,
        "t2_iso": 3,
        "t2_wc": 4,
        "t1_blurb": 5,
        "t2_glob": 6,
        "t3_enprobe": 7,
        "t4_search": 8,
    }
    GENERIC_TIERS = {"t1_blurb", "t2_glob", "t3_enprobe", "t4_search"}
    MAX_REUSE_TOTAL = 8
    MAX_REUSE_GENERIC = 6

    featured_set = set(atlas.get("featuredIds", []))
    licenses_list: list[str] = []
    lic_to_idx: dict[str, int] = {}
    items: dict[str, list] = {}
    tier_counts: dict[str, int] = {}
    country_counts: dict[str, int] = {}
    reject_reasons: dict[str, int] = {}
    path_reuse_counts: dict[str, int] = {}
    reuse_capped = 0

    for fn, info in commons_eval.items():
        if not info.get("ok"):
            r = info.get("reject", "other").split(":")[0]
            reject_reasons[r] = reject_reasons.get(r, 0) + 1

    # Prioritize higher-precision tiers & featured dishes first when allocating under reuse caps
    ordered_dids = sorted(
        dish_candidates.keys(),
        key=lambda did: (
            TIER_PRIORITY.get(did_tier.get(did, "other"), 9),
            0 if did in featured_set else 1,
            did,
        ),
    )

    featured_covered = 0
    for did in ordered_dids:
        cands = dish_candidates[did]
        d = dishes[did]
        iso2 = countries[d[1]]["iso2"]
        vid = variant_id(iso2, d[0])
        blocked_f = BLOCKED_VID_FILES.get(vid, set())
        tier = did_tier.get(did, "other")
        cap = MAX_REUSE_GENERIC if tier in GENERIC_TIERS else MAX_REUSE_TOTAL

        chosen = None
        hit_cap = False
        for fn in cands:
            if fn.lower() in blocked_f:
                continue
            info = commons_eval.get(fn)
            if not info or not info.get("ok"):
                continue
            p = info["path"]
            used = path_reuse_counts.get(p, 0)
            if used >= cap or used >= MAX_REUSE_TOTAL:
                hit_cap = True
                continue
            chosen = info
            break
        if not chosen:
            if hit_cap:
                reuse_capped += 1
            continue

        path_reuse_counts[chosen["path"]] = path_reuse_counts.get(chosen["path"], 0) + 1
        lic = chosen["license"]
        if lic not in lic_to_idx:
            lic_to_idx[lic] = len(licenses_list)
            licenses_list.append(lic)
        author = (chosen.get("author") or "").strip() or "Wikimedia Commons"
        items[vid] = [
            chosen["path"],
            author,
            lic_to_idx[lic],
            chosen["w"],
            chosen["h"],
        ]
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        country_counts[iso2] = country_counts.get(iso2, 0) + 1
        if did in featured_set:
            featured_covered += 1

    # Sort items deterministically by variantId
    manifest = {
        "v": 1,
        "base": "https://upload.wikimedia.org/wikipedia/commons/",
        "commons": "https://commons.wikimedia.org/wiki/File:",
        "licenses": licenses_list,
        "items": dict(sorted(items.items())),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    OUT_PATH.write_bytes(raw_bytes)
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9)

    max_reuse = max(path_reuse_counts.values()) if path_reuse_counts else 0
    uncovered_isos = sorted({c["iso2"] for c in countries} - set(country_counts.keys()))

    print("\n================ SOURCING SUMMARY ================")
    print(f"Verified dish photos:  {len(items):,} / {n_dishes:,} ({100 * len(items) / n_dishes:.1f}%)")
    print(f"Countries covered:     {len(country_counts)} / {len(countries)} (uncovered: {uncovered_isos})")
    print(f"Featured dishes:       {featured_covered} / {len(featured_set)} ({100 * featured_covered / max(1, len(featured_set)):.1f}%)")
    print(f"Manifest size:         {len(raw_bytes) / 1024:.1f} KB raw | {len(gz_bytes) / 1024:.1f} KB gzip")
    print(f"Max image reuse:       {max_reuse} (reuse-capped dishes: {reuse_capped})")
    print(f"By source tier:        {tier_counts}")
    print(f"Licenses:              {licenses_list}")
    print(f"Commons rejections:    {reject_reasons}")
    print(f"Written to:            {OUT_PATH}")


if __name__ == "__main__":
    main()
