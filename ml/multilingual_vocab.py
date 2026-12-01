"""
Flavor Atlas V6 — Multilingual & Sub-Regional Culinary Ontology:
  - Multilingual ingredient canonicalization (Chinese, Japanese, Korean, Malay/Indonesian,
    Regional Indian, Thai/Vietnamese, Italian/French/Spanish, Persian/Levantine/Turkish/Maghrebi,
    West/East African, Regional Mexican/Peruvian/Southern US)
  - Strict Non-Dish Filter (eliminates frostings, icings, spice mixes, dressings, drinks, raw sauces)
  - Accurate 7-Lane Craft Classifier (separates 'baked' from 'simmer'!)
  - Strict 4-Class Course Classifier (prevents dessert <-> savory crossover!)
  - 256-bucket UTF-8 multilingual char 2/3/4-gram FNV-1a hasher (bit-for-bit Python == JS)
"""

from __future__ import annotations
import re
from functools import lru_cache
from typing import Dict, Iterable, List, Set, Tuple
import numpy as np

import taxonomy as T

# ---------------------------------------------------------------------------
# 1. Multilingual & Sub-Regional Ingredient Translations / Synonyms
# ---------------------------------------------------------------------------

MULTILINGUAL_INGREDIENT_MAP: Dict[str, str] = {
    # Chinese (Simplified & Traditional + Pinyin)
    "花椒": "sichuan peppercorn", "红花椒": "sichuan peppercorn", "青花椒": "sichuan peppercorn",
    "豆瓣酱": "doubanjiang", "郫县豆瓣酱": "doubanjiang", "豆瓣": "doubanjiang",
    "生抽": "soy sauce", "酱油": "soy sauce", "醬油": "soy sauce", "老抽": "dark soy sauce",
    "料酒": "shaoxing wine", "绍兴酒": "shaoxing wine", "花雕酒": "shaoxing wine", "黄酒": "shaoxing wine",
    "香油": "sesame oil", "麻油": "sesame oil", "芝麻油": "sesame oil",
    "陈醋": "black vinegar", "镇江香醋": "black vinegar", "香醋": "black vinegar", "米醋": "rice vinegar",
    "蚝油": "oyster sauce", "蠔油": "oyster sauce", "海鲜酱": "hoisin sauce", "甜面酱": "hoisin sauce",
    "豆豉": "fermented black bean", "阳江豆豉": "fermented black bean", "腐乳": "fermented tofu",
    "辣椒油": "chili oil", "红油": "chili oil", "老干妈": "chili oil",
    "干辣椒": "dried chili", "二荆条": "dried chili", "朝天椒": "bird eye chili", "小米椒": "bird eye chili", "泡椒": "pickled chili",
    "八角": "star anise", "大料": "star anise", "桂皮": "cinnamon", "香叶": "bay leaf",
    "草果": "black cardamom", "小茴香": "fennel seed", "五香粉": "five spice", "孜然": "cumin",
    "姜": "ginger", "生姜": "ginger", "老姜": "ginger", "葱": "scallion", "小葱": "scallion", "大葱": "scallion",
    "蒜": "garlic", "大蒜": "garlic", "香菜": "cilantro", "九层塔": "thai basil",
    "豆腐": "tofu", "嫩豆腐": "silken tofu", "内酯豆腐": "silken tofu", "老豆腐": "tofu",
    "五花肉": "pork belly", "猪肉": "pork", "肉末": "ground pork", "排骨": "pork rib", "腊肉": "bacon",
    "牛肉": "beef", "牛腩": "beef", "肥牛": "beef", "羊肉": "lamb",
    "鸡肉": "chicken", "鸡腿": "chicken", "鸡胸肉": "chicken", "鸡翅": "chicken wing", "鸭": "duck",
    "虾": "shrimp", "大虾": "shrimp", "虾仁": "shrimp", "鱼": "white fish", "鲈鱼": "white fish", "草鱼": "white fish",
    "鸡蛋": "egg", "皮蛋": "century egg", "咸蛋黄": "salted egg yolk",
    "香菇": "shiitake", "木耳": "wood ear", "黑木耳": "wood ear", "金针菇": "enoki", "竹笋": "bamboo shoot",
    "白菜": "napa cabbage", "娃娃菜": "napa cabbage", "青菜": "bok choy", "上海青": "bok choy", "空心菜": "water spinach",
    "茄子": "eggplant", "土豆": "potato", "西红柿": "tomato", "番茄": "tomato", "黄瓜": "cucumber", "冬瓜": "winter melon",
    "面条": "egg noodle", "拉面": "ramen noodle", "米粉": "rice noodle", "河粉": "rice noodle", "粉丝": "glass noodle", "年糕": "rice cake",
    "米饭": "rice", "糯米": "glutinous rice", "淀粉": "cornstarch", "生粉": "cornstarch", "面粉": "flour",
    "花生": "peanut", "芝麻": "sesame seed", "芝麻酱": "tahini", "冰糖": "sugar", "白糖": "sugar", "红糖": "brown sugar",
    "shaoxing": "shaoxing wine", "chinkiang": "black vinegar", "chinkiang vinegar": "black vinegar",
    "tianmianjiang": "hoisin sauce", "douchi": "fermented black bean", "laoganma": "chili oil",
    "erjingtiao": "dried chili", "caoguo": "black cardamom", "lap cheong": "chinese sausage",
    "chinese sausage": "chinese sausage", "dried shrimp": "dried shrimp", "dried scallop": "dried scallop",
    "salted duck egg": "salted egg yolk", "salted egg": "salted egg yolk", "century egg": "century egg",
    "pickled mustard greens": "pickled mustard greens", "ya cai": "pickled mustard greens", "zha cai": "pickled mustard greens",
    "sui mi ya cai": "pickled mustard greens", "fermented tofu": "fermented tofu", "water spinach": "water spinach",

    # Japanese
    "醤油": "soy sauce", "しょうゆ": "soy sauce", "薄口醤油": "soy sauce", "みりん": "mirin", "味醂": "mirin",
    "酒": "sake", "料理酒": "sake", "清酒": "sake", "出汁": "dashi", "だし": "dashi", "和風だし": "dashi",
    "味噌": "miso", "白味噌": "miso", "赤味噌": "miso", "合わせ味噌": "miso",
    "鰹節": "katsuobushi", "かつお節": "katsuobushi", "昆布": "kombu", "海苔": "nori", "わかめ": "wakame",
    "ごま油": "sesame oil", "米酢": "rice vinegar", "ポン酢": "ponzu", "柚子": "yuzu", "柚子胡椒": "yuzu kosho",
    "わさび": "wasabi", "七味": "togarashi", "山椒": "sansho pepper", "生姜": "ginger", "にんにく": "garlic",
    "ねぎ": "scallion", "長ねぎ": "scallion", "大葉": "shiso", "しそ": "shiso", "大根": "daikon", "れんこん": "lotus root",
    "ごぼう": "burdock root", "しいたけ": "shiitake", "えのき": "enoki", "しめじ": "mushroom",
    "鶏もも肉": "chicken", "鶏むね肉": "chicken", "豚バラ": "pork belly", "豚肉": "pork", "牛肉": "beef",
    "鮭": "salmon", "まぐろ": "tuna", "えび": "shrimp", "いか": "calamari", "たこ": "octopus",
    "卵": "egg", "木綿豆腐": "tofu", "絹ごし豆腐": "silken tofu", "油揚げ": "fried tofu", "厚揚げ": "fried tofu",
    "うどん": "udon", "そば": "soba", "ラーメン": "ramen noodle", "ご飯": "short-grain rice", "米": "short-grain rice",
    "パン粉": "panko", "片栗粉": "cornstarch", "小麦粉": "flour", "天かす": "tempura batter",
    "yuzu kosho": "yuzu kosho", "yuzukosho": "yuzu kosho", "ponzu": "ponzu", "ponzu sauce": "ponzu",
    "mentaiko": "mentaiko", "cod roe": "mentaiko", "tarako": "mentaiko", "tonkatsu sauce": "tonkatsu sauce",
    "okonomiyaki sauce": "tonkatsu sauce", "kewpie": "mayonnaise", "kewpie mayo": "mayonnaise",
    "sansho": "sansho pepper", "sansho pepper": "sansho pepper", "lotus root": "lotus root",
    "burdock": "burdock root", "gobo": "burdock root", "aburaage": "fried tofu", "konjac": "konjac",
    "shirataki": "konjac", "narutomaki": "fish cake", "kamaboko": "fish cake", "umeboshi": "umeboshi",
    "pickled plum": "umeboshi", "red bean paste": "red bean paste", "anko": "red bean paste", "black sesame": "sesame seed",

    # Korean
    "고추장": "gochujang", "고춧가루": "gochugaru", "된장": "doenjang", "쌈장": "ssamjang",
    "간장": "soy sauce", "국간장": "soy sauce", "참기름": "sesame oil", "들기름": "perilla oil",
    "김치": "kimchi", "마늘": "garlic", "생강": "ginger", "대파": "scallion", "양파": "onion",
    "두부": "tofu", "순두부": "silken tofu", "돼지고기": "pork", "삼겹살": "pork belly", "소고기": "beef",
    "닭고기": "chicken", "떡": "rice cake", "당면": "glass noodle", "멸치": "anchovy", "다시마": "kombu",
    "깻잎": "shiso", "콩나물": "bean sprout", "숙주": "bean sprout", "무": "daikon", "배추": "napa cabbage",
    "ssamjang": "ssamjang", "perilla": "shiso", "perilla leaves": "shiso", "perilla oil": "perilla oil",
    "korean pear": "asian pear", "asian pear": "asian pear", "korean chili": "gochugaru",
    "salted shrimp": "shrimp paste", "saeujeot": "shrimp paste", "fish cake": "fish cake", "eomuk": "fish cake",
    "sweet rice syrup": "corn syrup", "oligosaccharide": "corn syrup", "plum extract": "plum syrup", "maesil": "plum syrup",

    # Malaysia / Nyonya / Kelantan / Sarawak / Singapore / Indonesia
    "belacan": "belacan", "blachan": "belacan", "terasi": "belacan", "malaysian shrimp paste": "belacan",
    "toasted shrimp paste": "belacan", "fermented shrimp paste": "belacan",
    "daun kesum": "laksa leaf", "laksa leaf": "laksa leaf", "laksa leaves": "laksa leaf", "vietnamese coriander": "laksa leaf", "rau ram": "laksa leaf",
    "bunga kantan": "torch ginger", "torch ginger": "torch ginger", "torch ginger flower": "torch ginger", "ginger flower": "torch ginger",
    "buah keluak": "buah keluak", "keluak": "buah keluak", "kluwak": "buah keluak",
    "kerisik": "kerisik", "toasted coconut paste": "kerisik", "toasted grated coconut": "kerisik",
    "buah keras": "candlenut", "kemiri": "candlenut", "candlenut": "candlenut", "candlenuts": "candlenut",
    "pandan": "pandan", "pandan leaf": "pandan", "pandan leaves": "pandan", "daun pandan": "pandan", "screwpine": "pandan",
    "serai": "lemongrass", "lengkuas": "galangal", "blue ginger": "galangal", "kunyit": "turmeric",
    "daun limau purut": "kaffir lime leaf", "daun kunyit": "turmeric leaf", "turmeric leaf": "turmeric leaf", "turmeric leaves": "turmeric leaf",
    "santan": "coconut milk", "gula melaka": "palm sugar", "gula jawa": "palm sugar", "gula aren": "palm sugar",
    "asam jawa": "tamarind", "asam keping": "asam gelugor", "asam gelugor": "asam gelugor",
    "kicap manis": "kecap manis", "kicap pekat": "dark soy sauce", "kicap cair": "soy sauce",
    "cili padi": "bird eye chili", "cili api": "bird eye chili", "cabe rawit": "bird eye chili", "cili boh": "chili paste", "sambal belacan": "sambal oelek",
    "ikan bilis": "dried anchovy", "dried anchovies": "dried anchovy", "dried anchovy": "dried anchovy",
    "udang kering": "dried shrimp", "taucu": "fermented bean paste", "taucheo": "fermented bean paste",
    "fermented soybean paste": "fermented bean paste", "tauhu": "tofu", "tahu": "tofu", "tempe": "tempeh", "tempeh": "tempeh",
    "budu": "fish sauce", "cincalok": "shrimp paste", "tempoyak": "fermented durian", "petai": "stink bean",
    "kangkung": "water spinach", "kangkong": "water spinach", "kacang panjang": "green bean", "taugeh": "bean sprout",
    "bawang merah": "shallot", "bawang putih": "garlic", "halia": "ginger", "daun sup": "celery", "daun bawang": "scallion",
    "limau kasturi": "calamansi", "calamansi": "calamansi", "calamansi lime": "calamansi", "kalamansi": "calamansi",
    "kway teow": "rice noodle", "kuay teow": "rice noodle", "hor fun": "rice noodle", "bihun": "rice noodle", "bee hoon": "rice noodle",
    "mee kuning": "egg noodle", "yellow noodles": "egg noodle", "hokkien noodles": "egg noodle", "kolo mee": "egg noodle",
    "sarawak black pepper": "black pepper", "terung asam": "sour eggplant", "midin": "jungle fern", "laksa paste": "laksa paste",
    "curry powder": "curry powder", "meat curry powder": "curry powder", "fish curry powder": "curry powder",
    "rempah": "rempah spice paste", "bumbu": "rempah spice paste", "daun salam": "bay leaf", "salam leaf": "bay leaf",
    "kaya": "coconut jam", "sago": "tapioca pearl", "cincau": "grass jelly", "roti canai": "flatbread",

    # Regional Indian (North/Mughlai, South Tamil/Kerala, Bengali/East, Goan/West)
    "panch phoron": "panch phoron", "bengali five spice": "panch phoron", "panch puran": "panch phoron",
    "posto": "poppy seed", "khus khus": "poppy seed", "white poppy seeds": "poppy seed", "poppy seeds": "poppy seed",
    "kokum": "kokum", "kokam": "kokum", "malabar tamarind": "kokum", "kudampuli": "kokum",
    "amchur": "amchur", "amchoor": "amchur", "dry mango powder": "amchur", "dried mango powder": "amchur",
    "chaat masala": "chaat masala", "chat masala": "chaat masala", "kala namak": "black salt",
    "sambar powder": "sambar powder", "rasam powder": "sambar powder", "goda masala": "garam masala",
    "pav bhaji masala": "garam masala", "biryani masala": "garam masala", "tandoori masala": "garam masala",
    "kashmiri mirch": "kashmiri chili", "byadgi chili": "kashmiri chili", "guntur chili": "dried chili",
    "toddy vinegar": "coconut vinegar", "coconut vinegar": "coconut vinegar", "goan vinegar": "coconut vinegar",
    "feni": "coconut vinegar", "palm vinegar": "coconut vinegar",
    "mustard oil": "mustard oil", "sarson ka tel": "mustard oil", "kachi ghani": "mustard oil",
    "nigella": "nigella seed", "nigella seeds": "nigella seed", "kalonji": "nigella seed",
    "carom seeds": "ajwain", "ajwain": "ajwain", "carom": "ajwain",
    "fenugreek seeds": "fenugreek seed", "methi seeds": "fenugreek seed",
    "kewra": "rose water", "kewra water": "rose water", "rose water": "rose water", "rosewater": "rose water",
    "khoya": "milk solids", "mawa": "milk solids", "chenna": "paneer", "chhena": "paneer",
    "rava": "semolina", "sooji": "semolina", "suji": "semolina", "semolina": "semolina",
    "poha": "flattened rice", "idli rice": "short-grain rice", "ponni rice": "rice", "sona masoori": "rice",
    "urad dal": "urad dal", "black gram": "urad dal", "toor dal": "lentil", "arhar dal": "lentil",
    "moong dal": "lentil", "masoor dal": "lentil", "chana dal": "chickpea", "rajma": "kidney bean", "kabuli chana": "chickpea",
    "drumstick": "drumstick veg", "moringa": "drumstick veg", "curry leaves": "curry leaf", "kadi patta": "curry leaf",
    "hilsa": "white fish", "ilish": "white fish", "rohu": "white fish", "pomfret": "white fish", "kingfish": "white fish",
    "malai": "heavy cream", "dahi": "yogurt", "atta": "whole wheat flour", "maida": "flour",
    "green mango": "green mango", "raw mango": "green mango", "tamarind extract": "tamarind",

    # Thai / Vietnamese / Filipino
    "krachai": "galangal", "fingerroot": "galangal", "thai eggplant": "eggplant", "pea eggplant": "eggplant",
    "holy basil": "thai basil", "sawtooth coriander": "cilantro", "culantro": "cilantro", "ngo gai": "cilantro",
    "banh pho": "rice noodle", "bun": "rice noodle", "rice vermicelli": "rice noodle", "annatto oil": "achiote paste",
    "annatto seeds": "achiote paste", "mam nem": "fish sauce", "mam tom": "shrimp paste",
    "calamansi juice": "calamansi", "sinigang mix": "tamarind", "bagoong": "shrimp paste", "patis": "fish sauce",
    "cane vinegar": "vinegar", "banana ketchup": "ketchup", "ube": "purple yam", "pandan extract": "pandan",

    # Regional Italian / French / Spanish / Greek / Central Europe
    "guanciale": "guanciale", "nduja": "nduja", "burrata": "burrata", "stracciatella": "burrata",
    "bottarga": "anchovy", "colatura": "anchovy", "taleggio": "fontina", "fontina": "fontina",
    "gorgonzola": "blue cheese", "provolone": "provolone", "asiago": "parmesan", "grana padano": "parmesan",
    "calabrian chili": "calabrian chili", "calabrian chiles": "calabrian chili", "peperoncino": "red pepper flakes",
    "marsala": "marsala", "prosecco": "white wine", "barolo": "red wine", "chianti": "red wine",
    "porcini": "porcini", "dried porcini": "porcini", "truffle": "truffle", "truffle oil": "truffle",
    "radicchio": "radicchio", "fennel": "fennel", "fennel bulb": "fennel", "cannellini": "white bean",
    "herbes de provence": "herbes de provence", "bouquet garni": "thyme", "chervil": "parsley",
    "cognac": "brandy", "armagnac": "brandy", "calvados": "brandy", "brandy": "brandy", "cider": "apple cider",
    "comte": "gruyere", "emmental": "gruyere", "brie": "brie", "camembert": "brie", "roquefort": "blue cheese",
    "lardon": "bacon", "lardons": "bacon", "duck leg": "duck", "foie gras": "duck fat",
    "manchego": "manchego", "jamon": "prosciutto", "jamon serrano": "prosciutto", "jamon iberico": "prosciutto",
    "sobrasada": "chorizo", "morcilla": "blood sausage", "piquillo": "roasted red pepper", "piquillo pepper": "roasted red pepper",
    "sherry wine": "sherry", "oloroso": "sherry", "marcona almond": "almond", "padron pepper": "green pepper",
    "kasseri": "feta", "kefalotyri": "pecorino", "graviera": "gruyere", "mastiha": "cardamom",
    "caraway": "caraway seed", "caraway seeds": "caraway seed", "juniper": "juniper berry", "horseradish": "horseradish",
    "lingonberry": "cranberry", "rye flour": "rye flour", "quark": "sour cream", "smetana": "sour cream",

    # Persian / Levantine / Turkish / Maghrebi / West & East African
    "limoo amani": "dried lime", "dried lime": "dried lime", "black lime": "dried lime", "loomi": "dried lime",
    "zereshk": "barberry", "barberries": "barberry", "barberry": "barberry", "advieh": "ras el hanout",
    "fenugreek herbs": "fenugreek", "ghormeh": "fenugreek", "lavash": "flatbread", "sangak": "flatbread",
    "freekeh": "freekeh", "baharat": "baharat", "seven spice": "baharat", "lebanese seven spice": "baharat",
    "mahlab": "cardamom", "orange blossom water": "orange blossom", "orange flower water": "orange blossom",
    "urfa": "aleppo pepper", "urfa pepper": "aleppo pepper", "pul biber": "aleppo pepper",
    "biber salcasi": "red pepper paste", "red pepper paste": "red pepper paste", "salca": "tomato paste",
    "sujuk": "chorizo", "sucuk": "chorizo", "pastirma": "beef", "yufka": "phyllo", "kataifi": "phyllo",
    "smen": "ghee", "argan oil": "olive oil", "chermoula": "cilantro", "harissa paste": "harissa",
    "berbere": "berbere", "mitmita": "berbere", "niter kibbeh": "ghee", "teff": "teff flour", "teff flour": "teff flour",
    "egusi": "egusi", "melon seeds": "egusi", "red palm oil": "palm oil", "palm oil": "palm oil",
    "scotch bonnet": "habanero", "crayfish": "dried shrimp", "ground crayfish": "dried shrimp",
    "stockfish": "white fish", "cassava": "cassava", "yuca": "cassava", "yam": "sweet potato",
    "locust bean": "fermented black bean", "iru": "fermented black bean", "dawadawa": "fermented black bean",
    "suya spice": "peanut", "yaji": "peanut", "plantain": "plantain", "okra": "okra",

    # Regional Mexican / Peruvian / Caribbean / Cajun-Creole
    "pasilla": "pasilla chili", "pasilla chile": "pasilla chili", "mulato": "ancho chili", "mulato chile": "ancho chili",
    "morita": "chipotle", "morita chile": "chipotle", "cascabel": "dried chili", "chilhuacle": "ancho chili",
    "hoja santa": "hoja santa", "avocado leaf": "bay leaf", "recado rojo": "achiote paste", "recado negro": "achiote paste",
    "quesillo": "oaxaca cheese", "asadero": "oaxaca cheese", "panela": "cotija", "crema mexicana": "sour cream",
    "hominy": "hominy", "tomatillo": "tomatillo", "tomatillos": "tomatillo", "nopales": "cactus", "chayote": "chayote",
    "piloncillo": "palm sugar", "mexican chocolate": "chocolate", "lard": "lard", "manteca": "lard",
    "aji panca": "aji panca", "aji limo": "habanero", "rocoto": "habanero", "huacatay": "mint",
    "choclo": "corn", "cancha": "corn", "purple corn": "corn", "quinoa": "quinoa", "lucuma": "mango",
    # Core Spanish / Italian / French / Turkish / Malay-Indonesian everyday staples
    # Spanish (RecetasDeLaAbuela)
    "pollo": "chicken", "pechuga de pollo": "chicken", "muslos de pollo": "chicken",
    "carne de res": "beef", "ternera": "beef", "carne molida": "ground beef", "carne picada": "ground beef",
    "cerdo": "pork", "lomo de cerdo": "pork", "costillas": "pork rib", "tocino": "bacon", "jamón": "ham",
    "cordero": "lamb", "pescado": "white fish", "camarones": "shrimp", "gambas": "shrimp", "langostinos": "shrimp",
    "atún": "tuna", "salmón": "salmon", "bacalao": "white fish", "pulpo": "octopus", "calamares": "calamari",
    "cebolla": "onion", "cebolla morada": "red onion", "ajo": "garlic", "dientes de ajo": "garlic",
    "tomate": "tomato", "jitomate": "tomato", "tomates": "tomato", "salsa de tomate": "tomato sauce",
    "pimiento": "bell pepper", "pimiento rojo": "bell pepper", "pimiento verde": "bell pepper", "chile": "dried chili",
    "patata": "potato", "patatas": "potato", "papa": "potato", "papas": "potato", "camote": "sweet potato",
    "zanahoria": "carrot", "calabacín": "zucchini", "calabaza": "butternut squash", "berenjena": "eggplant",
    "espinaca": "spinach", "espinacas": "spinach", "champiñones": "mushroom", "setas": "mushroom",
    "arroz": "rice", "frijoles": "black bean", "frijoles negros": "black bean", "garbanzos": "chickpea", "lentejas": "lentil",
    "maíz": "corn", "choclo": "corn", "tortillas": "corn tortilla", "aguacate": "avocado", "palta": "avocado",
    "limón": "lime", "lima": "lime", "naranja": "orange", "cilantro": "cilantro", "perejil": "parsley", "orégano": "oregano",
    "comino": "cumin", "pimentón": "smoked paprika", "azafrán": "saffron", "canela": "cinnamon", "laurel": "bay leaf",
    "aceite de oliva": "olive oil", "aceite": "vegetable oil", "mantequilla": "butter", "manteca": "lard",
    "huevo": "egg", "huevos": "egg", "leche": "milk", "crema": "heavy cream", "nata": "heavy cream",
    "queso": "cheddar", "queso fresco": "cotija", "harina": "flour", "azúcar": "sugar", "miel": "honey",
    "vino blanco": "white wine", "vino tinto": "red wine", "vinagre": "vinegar", "caldo de pollo": "chicken stock",

    # Italian (GialloZafferano)
    "uova": "egg", "uovo": "egg", "tuorli": "egg yolk", "albumi": "egg white",
    "farina": "flour", "zucchero": "sugar", "zucchero a velo": "powdered sugar",
    "latte": "milk", "panna": "heavy cream", "panna fresca": "heavy cream", "burro": "butter",
    "olio extravergine": "olive oil", "olio d'oliva": "olive oil", "olio di oliva": "olive oil",
    "cipolla": "onion", "cipolle": "onion", "scalogno": "shallot", "aglio": "garlic", "prezzemolo": "parsley",
    "basilico": "basil", "rosmarino": "rosemary", "salvia": "sage", "timo": "thyme", "origano": "oregano",
    "pomodoro": "tomato", "pomodori": "tomato", "pomodorini": "cherry tomato", "passata di pomodoro": "tomato sauce", "concentrato di pomodoro": "tomato paste",
    "parmigiano": "parmesan", "parmigiano reggiano": "parmesan", "pecorino": "pecorino", "mozzarella": "mozzarella", "ricotta": "ricotta", "mascarpone": "mascarpone",
    "pancetta": "pancetta", "prosciutto": "prosciutto", "salsiccia": "sausage", "manzo": "beef", "vitello": "beef", "maiale": "pork", "agnello": "lamb",
    "gamberi": "shrimp", "cozze": "mussel", "vongole": "clam", "acciughe": "anchovy", "tonno": "tuna", "salmone": "salmon",
    "patate": "potato", "carote": "carrot", "sedano": "celery", "zucchine": "zucchini", "melanzane": "eggplant", "peperoni": "bell pepper", "funghi": "mushroom", "spinaci": "spinach",
    "ceci": "chickpea", "fagioli": "white bean", "lenticchie": "lentil", "piselli": "peas",
    "riso": "arborio rice", "pasta": "pasta", "spaghetti": "pasta", "penne": "pasta", "rigatoni": "pasta", "gnocchi": "pasta",
    "limone": "lemon", "arancia": "orange", "pepe nero": "black pepper", "peperoncino": "red pepper flakes", "noce moscata": "nutmeg", "cannella": "cinnamon",
    "cioccolato": "chocolate", "cacao": "cocoa", "caffè": "coffee", "vaniglia": "vanilla", "savoiardi": "ladyfinger", "mandorle": "almond", "pinoli": "pine nut", "noci": "walnut", "pistacchi": "pistachio", "lievito": "yeast",

    # French (METRO Chef)
    "poulet": "chicken", "boeuf": "beef", "bœuf": "beef", "veau": "beef", "porc": "pork", "agneau": "lamb", "canard": "duck",
    "saumon": "salmon", "cabillaud": "white fish", "crevettes": "shrimp", "moules": "mussel", "saint-jacques": "scallop",
    "oignon": "onion", "oignons": "onion", "échalote": "shallot", "échalotes": "shallot", "ail": "garlic", "poireau": "leek", "poireaux": "leek",
    "carotte": "carrot", "carottes": "carrot", "céleri": "celery", "champignons": "mushroom", "pommes de terre": "potato", "courgette": "zucchini", "aubergine": "eggplant",
    "beurre": "butter", "crème": "heavy cream", "crème fraîche": "creme fraiche", "lait": "milk", "oeuf": "egg", "oeufs": "egg", "œuf": "egg", "œufs": "egg",
    "farine": "flour", "sucre": "sugar", "miel": "honey", "chocolat": "chocolate", "vanille": "vanilla", "noisette": "hazelnut", "amande": "almond", "amandes": "almond",
    "huile d'olive": "olive oil", "moutarde": "dijon mustard", "vin blanc": "white wine", "vin rouge": "red wine", "vinaigre": "wine vinegar",
    "thym": "thyme", "romarin": "rosemary", "estragon": "tarragon", "persil": "parsley", "ciboulette": "chive", "citron": "lemon",

    # Turkish (turkish-recipes-175K)
    "tavuk": "chicken", "kıyma": "ground beef", "dana": "beef", "et": "beef", "kuzu": "lamb", "balık": "white fish", "karides": "shrimp",
    "soğan": "onion", "sarımsak": "garlic", "domates": "tomato", "salça": "tomato paste", "domates salçası": "tomato paste", "biber salçası": "red pepper paste",
    "biber": "bell pepper", "yeşil biber": "green chili", "kırmızı biber": "paprika", "pul biber": "aleppo pepper", "karabiber": "black pepper", "kimyon": "cumin", "kekik": "oregano", "nane": "mint", "maydanoz": "parsley", "dereotu": "dill", "sumak": "sumac",
    "patates": "potato", "patlıcan": "eggplant", "kabak": "zucchini", "havuç": "carrot", "ıspanak": "spinach", "mantar": "mushroom", "nohut": "chickpea", "mercimek": "lentil", "fasulye": "white bean", "pirinç": "rice", "bulgur": "bulgur",
    "yoğurt": "yogurt", "tereyağı": "butter", "tereyağ": "butter", "zeytinyağı": "olive oil", "sıvı yağ": "vegetable oil", "süt": "milk", "peynir": "feta", "kaşar": "cheddar",
    "yumurta": "egg", "un": "flour", "şeker": "sugar", "limon": "lemon", "ceviz": "walnut", "fıstık": "pistachio", "tarçın": "cinnamon", "yufka": "phyllo", "nar ekşisi": "pomegranate molasses",

    # Malay / Indonesian everyday nouns
    "ayam": "chicken", "daging": "beef", "lembu": "beef", "sapi": "beef", "kambing": "lamb", "udang": "shrimp", "ikan": "white fish", "sotong": "calamari", "ketam": "crab", "kerang": "clam",
    "telur": "egg", "beras": "rice", "nasi": "rice", "tepung": "flour", "tepung gandum": "flour", "tepung beras": "rice flour", "tepung jagung": "cornstarch",
    "gula": "sugar", "kelapa": "coconut", "kelapa parut": "coconut", "minyak": "vegetable oil", "mentega": "butter", "susu": "milk",
    "cili": "dried chili", "cili merah": "dried chili", "cabe": "dried chili", "cabai": "dried chili", "lada hitam": "black pepper", "ketumbar": "coriander spice", "jintan manis": "fennel seed", "jintan putih": "cumin", "kulit kayu manis": "cinnamon", "bunga lawang": "star anise", "buah pelaga": "cardamom", "bunga cengkih": "cloves",
    "kentang": "potato", "ubi": "sweet potato", "singkong": "cassava", "terung": "eggplant", "timun": "cucumber", "kubis": "cabbage", "sawi": "bok choy", "bayam": "spinach", "kacang tanah": "peanut", "limau nipis": "lime", "jeruk nipis": "lime", "bawang": "onion", "bawang besar": "onion", "bawang bombay": "onion", "daun kari": "curry leaf",
    "sazon": "achiote paste", "allspice": "allspice",
    "pimento": "allspice", "callaloo": "spinach", "ackee": "avocado", "saltfish": "white fish", "pigeon peas": "peas",
    "file powder": "file powder", "gumbo file": "file powder", "tasso": "bacon", "tasso ham": "bacon",
    "crawfish": "shrimp", "crayfish": "shrimp", "grits": "cornmeal", "old bay": "paprika", "bourbon": "bourbon",

    # Russian / Ukrainian / Cyrillic (V8)
    "говядина": "beef", "свинина": "pork", "баранина": "lamb", "курица": "chicken", "индейка": "turkey", "рыба": "white fish", "лосось": "salmon", "сельдь": "white fish",
    "картофель": "potato", "картошка": "potato", "свекла": "beet", "свёкла": "beet", "буряк": "beet", "капуста": "cabbage", "квашеная капуста": "sauerkraut",
    "морковь": "carrot", "лук": "onion", "чеснок": "garlic", "помидор": "tomato", "томат": "tomato", "огурец": "cucumber", "перец": "bell pepper", "грибы": "mushroom",
    "сметана": "sour cream", "творог": "ricotta", "кефир": "yogurt", "молоко": "milk", "сливки": "heavy cream", "сливочное масло": "butter", "масло": "butter", "сыр": "cheddar",
    "яйцо": "egg", "яйца": "egg", "мука": "flour", "гречка": "buckwheat", "рис": "rice", "пшено": "millet", "фасоль": "white bean", "горох": "peas",
    "укроп": "dill", "петрушка": "parsley", "кинза": "cilantro", "лавровый лист": "bay leaf", "хрен": "horseradish", "горчица": "dijon mustard", "зира": "cumin", "барбарис": "barberry",
    "сало": "bacon", "колбаса": "sausage", "ветчина": "ham", "мед": "honey", "мёд": "honey", "сахар": "sugar", "уксус": "vinegar", "томатная паста": "tomato paste",

    # Polish / Hungarian / Balkan / Central Asian (V8)
    "kiełbasa": "sausage", "kielbasa": "sausage", "kapusta": "cabbage", "ogórek": "cucumber", "ziemniaki": "potato", "buraki": "beet", "grzyby": "mushroom",
    "śmietana": "sour cream", "twaróg": "ricotta", "majeranek": "marjoram", "koperek": "dill", "kminek": "caraway seed", "żurek": "rye flour",
    "paprika": "paprika", "hungarian paprika": "paprika", "sweet paprika": "paprika", "tejföl": "sour cream", "tejfol": "sour cream", "kolbász": "sausage",
    "ajvar": "roasted red pepper", "kajmak": "creme fraiche", "kaymak": "creme fraiche", "sirene": "feta", "brynza": "feta", "phyllo dough": "phyllo",
    "vegeta": "chicken stock", "savory": "thyme", "lovage": "celery", "sour cherry": "cherry", "plov": "rice", "kurdyuk": "lamb", "qurt": "yogurt",
    "khmeli suneli": "khmeli suneli", "adjika": "harissa", "tkemali": "plum syrup", "sumakh": "sumac", "pomegranate": "pomegranate",

    # Brazilian Portuguese / Argentine / Andean / Colombian / Chilean (V8)
    "frango": "chicken", "carne": "beef", "carne moída": "ground beef", "porco": "pork", "linguiça": "sausage", "linguica": "sausage", "bacon": "bacon",
    "peixe": "white fish", "camarão": "shrimp", "camaroes": "shrimp", "bacalhau": "white fish",
    "feijão": "black bean", "feijao": "black bean", "feijão preto": "black bean", "mandioca": "cassava", "farinha de mandioca": "cassava", "farofa": "cassava",
    "azeite de dendê": "palm oil", "dende oil": "palm oil", "dendê": "palm oil", "leite de coco": "coconut milk", "pimenta malagueta": "bird eye chili", "malagueta": "bird eye chili",
    "queijo coalho": "halloumi", "requeijão": "cream cheese", "leite condensado": "condensed milk", "doce de leite": "dulce de leche", "dulce de leche": "dulce de leche",
    "cebola": "onion", "alho": "garlic", "tomate": "tomato", "pimentão": "bell pepper", "coentro": "cilantro", "salsa": "parsley", "cheiro verde": "scallion", "limão": "lime",
    "batata": "potato", "abóbora": "butternut squash", "quiabo": "okra", "couve": "kale", "milho": "corn", "fubá": "cornmeal", "polvilho": "tapioca starch",
    "chimichurri": "parsley", "yerba mate": "green tea", "aji amarillo": "aji amarillo", "ají amarillo": "aji amarillo", "merkén": "smoked paprika", "merken": "smoked paprika",
    "choclo": "corn", "yuca": "cassava", "plátano": "plantain", "platano": "plantain", "arepa flour": "cornmeal", "masarepa": "cornmeal", "panela": "palm sugar", "hogao": "tomato",

    # African (Kenyan/Swahili, South African/Cape Malay, Cameroonian/Central, Somali, Horn, Sahel) (V8)
    "sukuma wiki": "kale", "collard greens": "kale", "ugali": "cornmeal", "maize meal": "cornmeal", "posho": "cornmeal", "nyama": "beef", "kuku": "chicken",
    "samaki": "white fish", "maziwa": "milk", "nazi": "coconut milk", "pilipili": "bird eye chili", "tangawizi": "ginger", "kitunguu": "onion",
    "cape malay curry": "curry powder", "apricot jam": "apricot", "chutney": "mango", "mrs balls": "mango", "boerewors": "sausage", "biltong": "beef", "rooibos": "tea", "chakalaka": "baked bean",
    "ndole": "spinach", "bitterleaf": "spinach", "bitter leaf": "spinach", "njansa": "peanut", "groundnut": "peanut", "groundnuts": "peanut", "peanut butter": "peanut butter",
    "xawaash": "cumin", "hawaash": "cumin", "basbaas": "green chili", "suqaar": "beef", "canjeero": "flour", "injera": "teff flour", "sambusa": "phyllo",
    "fufu": "cassava", "garri": "cassava", "atiéké": "cassava", "attieke": "cassava", "baobab": "tamarind", "hibiscus": "cranberry", "bissap": "cranberry",
    "peri peri": "bird eye chili", "piri piri": "bird eye chili", "african bird eye": "bird eye chili",

    # North America Regional (Tex-Mex/SW, Pacific NW, Midwest, NY/Mid-Atlantic, Quebecois/Canadian, Hawaiian) (V8)
    "hatch chile": "green chili", "hatch green chile": "green chili", "new mexico chile": "dried chili", "masa harina": "cornmeal", "chorizo": "chorizo",
    "queso": "cheddar", "monterey jack": "cheddar", "pepper jack": "cheddar", "brisket": "beef", "liquid smoke": "smoked paprika",
    "dungeness crab": "crab", "wild salmon": "salmon", "king salmon": "salmon", "chanterelle": "mushroom", "hazelnut": "hazelnut", "sourdough": "bread",
    "cheese curds": "cheddar", "maple syrup": "maple syrup", "tourtiere": "pork", "peameal bacon": "bacon", "wild rice": "rice", "walleye": "white fish",
    "spam": "ham", "macaroni": "pasta", "shoyu": "soy sauce", "furikake": "nori", "macadamia": "macadamia", "macadamia nut": "macadamia", "taro": "sweet potato", "poi": "sweet potato",
    "kalua": "pork", "ahi tuna": "tuna", "ahi": "tuna", "lomi": "salmon", "lilikoi": "passion fruit", "guava": "mango",
}

_NON_ASCII_KEYS_SORTED: List[Tuple[str, str]] = sorted(
    [(k.lower(), v) for k, v in MULTILINGUAL_INGREDIENT_MAP.items() if any(ord(c) > 127 for c in k)],
    key=lambda kv: len(kv[0]),
    reverse=True,
)


def canonicalize_ingredient_v6(raw: str) -> str:
    """Multilingual + sub-regional canonical ingredient normalizer (Cyrillic, CJK, Hangul, Polish, Portuguese, Spanish, Swahili, Malay, Indic)."""
    if not raw:
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    # Fast check for non-ASCII / CJK / Hangul / Cyrillic / accented direct matches
    if any(ord(ch) > 127 for ch in s):
        s_clean = re.sub(r"[\d.,/½¼¾%()（）\[\]【】]+", " ", s.lower()).strip()
        if s_clean in MULTILINGUAL_INGREDIENT_MAP:
            return MULTILINGUAL_INGREDIENT_MAP[s_clean]
        for tok, target in _NON_ASCII_KEYS_SORTED:
            if tok in s_clean:
                return target

    # Check direct lowercase lookup in multilingual map before stripping
    low = re.sub(r"\([^)]*\)", " ", s.lower()).split(",", 1)[0].strip()
    low_clean = re.sub(r"\b\d+(?:[./-]\d+)?\b|[¼½¾⅓⅔⅛⅜⅝⅞]", " ", low)
    low_clean = re.sub(r"[^a-z\s'-]", " ", low_clean)
    low_clean = re.sub(r"\s+", " ", low_clean).strip()
    if low_clean in MULTILINGUAL_INGREDIENT_MAP:
        return MULTILINGUAL_INGREDIENT_MAP[low_clean]

    # Check 2-word and 3-word phrases in multilingual map
    words = [w for w in low_clean.split() if w not in T.MEASUREMENT_WORDS and w not in T.PREP_NOISE_WORDS]
    for k in (3, 2, 1):
        if len(words) >= k:
            for start in range(len(words) - k + 1):
                cand = " ".join(words[start : start + k])
                if cand in MULTILINGUAL_INGREDIENT_MAP:
                    return MULTILINGUAL_INGREDIENT_MAP[cand]

    # Fallback to base English taxonomy canonicalizer + map
    base = T.canonicalize_ingredient(s)
    if not base:
        return ""
    return MULTILINGUAL_INGREDIENT_MAP.get(base, base)


# ---------------------------------------------------------------------------
# 2. Strict Non-Dish Filter (eliminates frostings, spice blends, dressings,
#    sauces-alone, marinades, drinks, syrups, dough-only, etc.)
# ---------------------------------------------------------------------------

NON_DISH_TITLE_RE = re.compile(
    r"(?:"
    r"\b(frosting|icing|buttercream|ganache|glaze|fondant|royal icing|whipped cream|cool whip)\b|"
    r"\b(seasoning|spice mix|spice blend|spice rub|dry rub|masala powder|curry powder|curry paste|chili paste|garam masala|taco seasoning|fajita seasoning|cajun seasoning|italian seasoning|poultry seasoning|ranch mix|rub)\b|"
    r"\b(salad dressing|vinaigrette|dressing|marinade|brine|cure|pickling liquid|simple syrup|syrup|extract|infused oil|chili oil|garlic oil|herb butter|compound butter)\b|"
    r"\b(gravy|barbecue sauce|bbq sauce|hot sauce|dipping sauce|tartar sauce|cocktail sauce|teriyaki sauce|enchilada sauce|pizza sauce|spaghetti sauce|marinara sauce|alfredo sauce|cheese sauce|hollandaise|bearnaise|bechamel|pesto sauce|chimichurri|aioli|mayonnaise|mayo|ketchup|mustard|relish|chutney|jam|jelly|marmalade|preserves|compote|curd|apple butter|peanut butter|almond butter|nutella)\b|"
    r"\b(stock|broth|bone broth|dashi stock|pie crust|pizza dough|pasta dough|bread dough|puff pastry|roux|starter|sourdough starter)\b|"
    r"\b(cocktail|martini|margarita|mojito|daiquiri|negroni|spritz|sangria|smoothie|milkshake|lemonade|iced tea|latte|cappuccino|espresso|punch|eggnog|hot chocolate|cider|mimosa|bellini|bloody mary|whiskey|vodka|rum|gin|tequila|liqueur|wine|beer|juice|agua fresca|lassi|horchata|chai|tea|coffee|drink|beverage|cooler|slush|shake|float|mocktail)\b|"
    r"\b(dog treat|cat treat|pet food|baby food|playdough|play dough|scrub|soap|potpourri)\b|"
    r"(?:sauce$|dressing$|marinade$|frosting$|icing$|glaze$|seasoning$|rub$|mix$|syrup$|broth$|stock$|crust$|dough$|butter$|oil$|paste$|powder$|jam$|jelly$|dip$)"
    r")",
    re.IGNORECASE,
)

# Iconic standalone small-plate dishes/dips that ARE genuine dishes people order & cook
ALLOWED_ICONIC_DIPS = re.compile(
    r"\b(hummus|baba ganoush|guacamole|tzatziki|muhammara|taramosalata|skordalia|labneh|zaalouk|caponata|ratatouille|shakshuka|mapo|dal|sambar|rasam|goulash|chili|curry|soup|ramen|pho|laksa|gumbo|stew|bolognese|ragu|carbonara|cacio|pad thai|biryani|paella|risotto|taco|burrito|enchilada|dumpling|gyoza|samosa|empanada|croissant|tiramisu|baklava|knafeh|cheesecake|tart|pie|cake|cookie|brownie|churro|mochi|gelato|flan|creme brulee|panna cotta|gulab jamun|kheer|rasmalai|kulfi|cendol|ondeh|kuih|kue)\b",
    re.IGNORECASE,
)


def is_non_dish(title: str, ingredients: Iterable[str]) -> bool:
    """Return True if a recipe is a non-dish (frosting, spice mix, plain sauce, dressing, drink, etc.)."""
    t = title.strip()
    if not t:
        return True
    # Allow genuine iconic dishes unless they explicitly end in frosting/icing/seasoning/sauce/mix
    if re.search(r"\b(frosting|icing|buttercream|seasoning|spice mix|spice blend|dry rub|marinade|vinaigrette|salad dressing|simple syrup|cocktail|smoothie|milkshake|lemonade|punch|egg ?nog|dog treat|baby food)\b", t, re.I):
        return True
    if NON_DISH_TITLE_RE.search(t) and not ALLOWED_ICONIC_DIPS.search(t):
        return True
    # Also reject pure 3-ingredient spice mixes / drinks
    ing_set = set(ingredients)
    if len(ing_set) < 3:
        return True
    return False


# ---------------------------------------------------------------------------
# 3. Accurate 4-Class Course & 7-Lane Craft Classifier
#    Fixes V5's baked-tart-in-Slow-Simmer bug completely!
# ---------------------------------------------------------------------------

COURSES = ["savory_main", "soup_noodle_rice", "side_salad_mezze", "dessert_bakery"]
COURSE_LABELS = ["Savory Main", "Bowl & Soup", "Fresh & Small Plate", "Sweet & Bakery"]
COURSE_TO_IDX = {c: i for i, c in enumerate(COURSES)}

CRAFT_LANES_7 = [
    ("fresh", "Fresh & Raw"),
    ("skillet", "Quick Skillet"),
    ("charred", "Charred & Grilled"),
    ("crisp", "Crisp & Fried"),
    ("brothy", "Brothy & Noodle"),
    ("baked", "Baked & Roasted"),
    ("simmer", "Slow Simmer"),
]
CRAFT_ID_TO_IDX = {c[0]: i for i, c in enumerate(CRAFT_LANES_7)}

_BAKE_ROAST_TITLE_RE = re.compile(
    r"\b(bak(?:e|ed|ing)|roast(?:ed|ing)?|tart|tarts|pie|pies|cake|cakes|cookie|cookies|brownie|brownies|pastry|pastries|croissant|brioche|scone|muffin|bread|focaccia|pizza|flatbread|naan|pide|lahmacun|manakish|khachapuri|quiche|gratin|lasagna|lasagne|casserole|galette|strudel|baklava|knafeh|kunafa|cannoli|macaron|eclair|profiterole|madeleine|clafoutis|tarte|cobbler|crumble|crisp|souffle|cheesecake|flan|custard|pudding|tiramisu|panna cotta|creme brulee|shortbread|biscotti|linzer|stollen|babka|challah|empanada|spanakopita|borek|tiropita|calzone|pot pie|shepherd|moussaka|pastitsio|en croute|wellington|parmigiana|baked ziti|kuih|kue|mooncake|egg tart|pineapple tart|pandan cake|chiffon|castella)\b",
    re.IGNORECASE,
)
_CHAR_GRILL_TITLE_RE = re.compile(
    r"\b(grill(?:ed|ing)?|tandoori|tikka(?!\s+masala)|kebab|kabob|kabab|satay|sate|yakitori|skewer|al pastor|carne asada|bulgogi|galbi|kalbi|samgyeopsal|souvlaki|kofta|kofte|adana|shish|churrasco|barbacoa|bbq|barbecue|jerk|peri peri|char(?:red)?|broil(?:ed)?|ikan bakar|ayam bakar|ayam percik|suya|inihaw|inasal|anticucho|pollo a la brasa|smoked|brisket|ribs)\b",
    re.IGNORECASE,
)
_CRISP_FRY_TITLE_RE = re.compile(
    r"\b(katsu|tonkatsu|karaage|tempura|general tso|orange chicken|sweet and sour|sesame chicken|crispy|fried chicken|fried fish|fried shrimp|schnitzel|milanesa|pakora|bhaji|vada|medu vada|samosa|fritter|falafel|arancini|croquette|croquetas|korokke|calamari|fish and chips|popcorn chicken|wings|korean fried|yangnyeom|churro|beignet|tostones|empanada|latke|spring roll|egg roll|lumpia|goreng|ayam goreng|pisang goreng|keropok|cucur|vadai|puri|bhatura|kachori|jalebi|gulab jamun|lokma|loukoumades|zeppole|doughnut|donut)\b",
    re.IGNORECASE,
)
_BROTH_NOODLE_TITLE_RE = re.compile(
    r"\b(soup|ramen|pho|laksa|asam laksa|curry laksa|sarawak laksa|tom yum|tom kha|bouillabaisse|minestrone|chowder|bisque|gumbo|pozole|menudo|soto|bakso|rawon|sinigang|jjigae|sundubu|miso soup|borscht|congee|jook|bubur|udon|soba|wonton|noodle|noodles|pasta|spaghetti|linguine|fettuccine|penne|rigatoni|bucatini|cacio|carbonara|bolognese|ragu|pesto|pad thai|pad see ew|drunken noodle|chow mein|lo mein|char kway teow|hokkien mee|kolo mee|mee goreng|mie goreng|dan dan|zha jiang|jajangmyeon|japchae|yakisoba|mazemen|pancit|bihun|vermicelli|biryani|paella|risotto|bibimbap|fried rice|nasi lemak|nasi goreng|nasi kerabu|nasi dagang|nasi kandar|pilaf|pulao|jambalaya|donburi|oyakodon|katsudon|gyudon|jollof|tahdig|khichdi|rasam|sambar|avgolemono|harira|mercimek|bak kut teh|khao soi|bun bo|hu tieu|mi quang|canh chua|noodle soup)\b",
    re.IGNORECASE,
)
_SKILLET_WOK_TITLE_RE = re.compile(
    r"\b(stir[- ]?fry|stir[- ]?fried|wok|kung pao|three cup|san bei|teriyaki|mongolian|beef and broccoli|cashew chicken|pad kra pao|basil chicken|chili chicken|chili paneer|manchurian|dakgalbi|jeyuk|pepper steak|black pepper|ginger scallion|lomo saltado|salt and pepper|tawa|kadai|karahi|bhurji|shakshuka|menemen|omelet|omelette|frittata|chilaquiles|huevos|migas|pancake|crepe|dosa|uttapam|okonomiyaki|jianbing|scallion pancake|roti canai|paratha|quesadilla|fajita|taco|tacos|banh xeo|pan[- ]?seared|skillet|saute|sauteed|piccata|marsala|scampi|al ajillo|gambas)\b",
    re.IGNORECASE,
)
_FRESH_RAW_TITLE_RE = re.compile(
    r"\b(salad|ceviche|crudo|tartare|carpaccio|sashimi|poke|slaw|som tum|papaya salad|larb|laab|tabbouleh|fattoush|caprese|gazpacho|salmorejo|bruschetta|panzanella|nicoise|aguachile|tiradito|kerabu|ulaman|rojak|gado[- ]gado|pecel|urap|som tam|goi cuon|summer roll|fresh spring roll|hummus|baba ganoush|guacamole|tzatziki|raita|kosambari|kachumber|kisir|cold noodle|naengmyeon|hiyashi|zarusoba|cold soba)\b",
    re.IGNORECASE,
)
_SIMMER_BRAISE_TITLE_RE = re.compile(
    r"\b(curry|masala|makhani|butter chicken|korma|vindaloo|rogan josh|xacuti|chettinad|malabar|avial|stew|braise|braised|rendang|gulai|masak lemak|asam pedas|kari|kapitan|pongteh|buah keluak|adobo|kaldereta|kare[- ]kare|massaman|panang|green curry|red curry|yellow curry|mole|tinga|birria|carnitas|cochinita|bourguignon|coq au vin|osso buco|cassoulet|tagine|tajine|hong shao|red[- ]braised|mapo|dal|daal|chana|chole|palak|saag|nihari|haleem|ghormeh|fesenjan|kleftiko|stifado|fricassee|chasseur|cacciatore|stroganoff|paprikash|goulash|etouffee|feijoada|moqueca|ropa vieja|pot roast|slow[- ]?cooked|simmered|confit|doro wat|egusi soup|mafe|thieboudienne|bo kho|ca kho|thit kho|nikujaga|sukiyaki|oden|chawanmushi|cream stew|hayashi)\b",
    re.IGNORECASE,
)

_DESSERT_TITLE_RE = re.compile(
    r"\b(cake|tiramisu|croissant|tart|pie|cookie|brownie|mousse|pudding|flan|creme brulee|panna cotta|gelato|ice cream|sorbet|mochi|baklava|churro|gulab jamun|kheer|rasmalai|halwa|cheesecake|macaron|eclair|profiterole|donut|doughnut|muffin|scone|fudge|truffle|custard|cobbler|crumble|strudel|cannoli|torte|pavlova|babka|kulfi|mango sticky rice|tres leches|alfajores|kunafa|knafeh|lokma|madeleine|tarte tatin|clafoutis|linzer|stollen|shortbread|biscotti|galette|kuih|kue|ondeh|cendol|ais kacang|pisang goreng|bubur cha cha|bubur pulut|pengat|seri muka|lapis|dodol|kaya|apam balik|putu mayam|payasam|ladoo|barfi|burfi|jalebi|sandesh|rasgulla|mishti doi|bebinca|bibingka|halo[- ]halo|leche flan|turon|cassava cake|mooncake|egg tart|tangyuan|douhua|dorayaki|taiyaki|daifuku|castella|matcha|hotteok|bingsu|yakgwa|pasteles de nata|pastel de nata|crema catalana|churros|brigadeiro|chocoflan|concha|pan dulce|sopapilla|sutlac|revani|helva|basbousa|maamoul|qatayef|sholeh zard|bastani|beignet|banana pudding|key lime|pecan pie|apple pie|pumpkin pie)\b",
    re.IGNORECASE,
)


def classify_course_and_craft(
    title: str,
    ingredients: Iterable[str],
    tech_indices: Iterable[int],
    fmt_idx: int,
    base_idx: int,
) -> Tuple[int, int]:
    """
    Return (course_idx [0..3], craft_lane_idx [0..6]):
      course: 0=savory_main, 1=soup_noodle_rice, 2=side_salad_mezze, 3=dessert_bakery
      craft : 0=fresh, 1=skillet, 2=charred, 3=crisp, 4=brothy, 5=baked, 6=simmer
    """
    t = title.lower()
    ing_set = set(ingredients)
    tech_set = set(tech_indices)

    # 1. Strict Course Classification
    savory_veto = re.search(
        r"\b(chicken|beef|pork|lamb|mutton|duck|fish|shrimp|prawn|crab|lobster|bacon|sausage|chorizo|pot pie|shepherd|cottage pie|scallion pancake|okonomiyaki|crab cake|fish cake|rice cake|tteok|empanada|samosa|quiche|pizza|lasagna|curry|masala|ramen|pho|laksa|taco|burger|sandwich)\b",
        t,
    )
    is_dessert = False
    if fmt_idx == 15 or base_idx == 7:
        is_dessert = True
    elif _DESSERT_TITLE_RE.search(t) and not savory_veto:
        is_dessert = True

    if is_dessert:
        course_idx = COURSE_TO_IDX["dessert_bakery"]
    elif fmt_idx in (1, 2, 3):
        course_idx = COURSE_TO_IDX["soup_noodle_rice"]
    elif fmt_idx in (11, 12):
        course_idx = COURSE_TO_IDX["side_salad_mezze"]
    else:
        course_idx = COURSE_TO_IDX["savory_main"]

    # 2. High-Precision 7-Lane Craft Classification (separates Baked & Roasted from Slow Simmer!)
    # Check unmistakable title cues first
    if _CHAR_GRILL_TITLE_RE.search(t):
        return course_idx, CRAFT_ID_TO_IDX["charred"]
    if _FRESH_RAW_TITLE_RE.search(t):
        return course_idx, CRAFT_ID_TO_IDX["fresh"]
    if _CRISP_FRY_TITLE_RE.search(t):
        return course_idx, CRAFT_ID_TO_IDX["crisp"]
    if _BROTH_NOODLE_TITLE_RE.search(t) and not _BAKE_ROAST_TITLE_RE.search(t):
        return course_idx, CRAFT_ID_TO_IDX["brothy"]
    if _SIMMER_BRAISE_TITLE_RE.search(t):
        return course_idx, CRAFT_ID_TO_IDX["simmer"]
    if _BAKE_ROAST_TITLE_RE.search(t):
        return course_idx, CRAFT_ID_TO_IDX["baked"]
    if _SKILLET_WOK_TITLE_RE.search(t):
        return course_idx, CRAFT_ID_TO_IDX["skillet"]

    # Desserts without fried/fresh/simmer title default to Baked & Roasted (or Fresh if no-bake chilled!)
    if is_dessert:
        if re.search(r"\b(no[- ]?bake|ice cream|gelato|sorbet|mousse|panna cotta|tiramisu|cendol|bingsu|halo|kulfi|parfait|chilled)\b", t):
            return course_idx, CRAFT_ID_TO_IDX["fresh"]
        if T.TECH_TO_IDX["deep_fry"] in tech_set:
            return course_idx, CRAFT_ID_TO_IDX["crisp"]
        if T.TECH_TO_IDX["simmer"] in tech_set and not (T.TECH_TO_IDX["bake"] in tech_set):
            return course_idx, CRAFT_ID_TO_IDX["simmer"]
        return course_idx, CRAFT_ID_TO_IDX["baked"]

    # Technique-grounded fallback (never blindly dumping baked/roasted dishes into simmer!)
    if T.TECH_TO_IDX["grill"] in tech_set or T.TECH_TO_IDX["smoke"] in tech_set:
        return course_idx, CRAFT_ID_TO_IDX["charred"]
    if T.TECH_TO_IDX["deep_fry"] in tech_set:
        return course_idx, CRAFT_ID_TO_IDX["crisp"]
    if T.TECH_TO_IDX["raw_toss"] in tech_set or T.TECH_TO_IDX["pickle"] in tech_set:
        return course_idx, CRAFT_ID_TO_IDX["fresh"]
    if T.TECH_TO_IDX["bake"] in tech_set or T.TECH_TO_IDX["roast"] in tech_set:
        return course_idx, CRAFT_ID_TO_IDX["baked"]
    if T.TECH_TO_IDX["stir_fry"] in tech_set or T.TECH_TO_IDX["sear"] in tech_set or T.TECH_TO_IDX["glaze"] in tech_set:
        return course_idx, CRAFT_ID_TO_IDX["skillet"]
    if fmt_idx in (1, 2, 3):
        return course_idx, CRAFT_ID_TO_IDX["brothy"]
    if T.TECH_TO_IDX["braise"] in tech_set or T.TECH_TO_IDX["simmer"] in tech_set or T.TECH_TO_IDX["slow_simmer"] in tech_set:
        return course_idx, CRAFT_ID_TO_IDX["simmer"]
    return course_idx, CRAFT_ID_TO_IDX["skillet"]


# ---------------------------------------------------------------------------
# 4. 256-Bucket Multilingual UTF-8 Char 2/3/4-Gram FNV-1a Hasher
#    (handles Latin + CJK + Hangul + Devanagari + Arabic bit-for-bit == JS!)
# ---------------------------------------------------------------------------

def fnv1a_32_str(s: str) -> int:
    h = 2166136261
    for ch in s:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return h


@lru_cache(maxsize=65536)
def _token_bucket_delta_256(raw: str) -> Tuple[Tuple[int, ...], Tuple[float, ...]]:
    s = re.sub(r"[\s,.;:!?()\[\]{}\"'/\\|@#$%^&*+=~`<>]+", " ", raw.lower()).strip()
    if not s:
        return (), ()
    has_cjk = any(ord(c) >= 0x3000 for c in s)
    padded = f"^{s}$"
    n = len(padded)
    acc: Dict[int, float] = {}
    # For CJK/Hangul scripts, 2-grams capture meaningful bi-char compounds (花椒, 豆瓣, 味噌, 고추);
    # for Latin/Indic/Arabic scripts, 3- and 4-grams capture crisp roots!
    lens = (2, 3) if has_cjk else (3, 4)
    for gl in lens:
        if n < gl:
            continue
        for i in range(n - gl + 1):
            h = fnv1a_32_str(padded[i : i + gl])
            b = h & 255
            acc[b] = acc.get(b, 0.0) + (1.0 if (h & 256) else -1.0)
    return tuple(acc.keys()), tuple(acc.values())


def char_ngram_hash_256(tokens: Iterable[str], scale: float = 0.55) -> np.ndarray:
    """Hash multilingual ingredient/title tokens into 256 signed L2-normalized buckets."""
    vec = np.zeros(256, dtype=np.float32)
    any_hit = False
    for raw in tokens:
        if not raw:
            continue
        bs, vs = _token_bucket_delta_256(str(raw))
        if bs:
            any_hit = True
            for b, v in zip(bs, vs):
                vec[b] += v
    if any_hit:
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec *= (scale / norm)
    return vec
