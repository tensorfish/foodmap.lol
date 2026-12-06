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

    # V10 Expanded Multilingual Staples (Arabic, Persian, Hebrew, Greek, Georgian, Thai, Vietnamese,
    # Hindi/Bengali, German, Dutch, Nordic, Slavic/Balkan/Romanian, Tagalog/Swahili)
    # Arabic
    "دجاج": "chicken", "لحم بقر": "beef", "لحم ضأن": "lamb", "لحم غنم": "lamb", "لحم مفروم": "ground beef",
    "سمك": "white fish", "روبيان": "shrimp", "جمبري": "shrimp", "بيض": "egg",
    "بصل": "onion", "ثوم": "garlic", "طماطم": "tomato", "بندورة": "tomato", "معجون طماطم": "tomato paste",
    "بطاطس": "potato", "بطاطا": "potato", "جزر": "carrot", "باذنجان": "eggplant", "كوسة": "zucchini",
    "فلفل أخضر": "bell pepper", "فلفل أحمر": "bell pepper", "بقدونس": "parsley", "كزبرة": "cilantro",
    "نعناع": "mint", "شبت": "dill", "سبانخ": "spinach", "بامية": "okra", "ملوخية": "spinach",
    "أرز": "rice", "حمص": "chickpea", "عدس": "lentil", "فول": "fava bean", "برغل": "bulgur", "سميد": "semolina",
    "دقيق": "flour", "طحين": "flour", "زيت زيتون": "olive oil", "زبدة": "butter", "سمن": "ghee",
    "حليب": "milk", "لبن": "yogurt", "زبادي": "yogurt", "جبن": "feta", "جبنة": "feta",
    "ليمون": "lemon", "عصير ليمون": "lemon", "رمان": "pomegranate", "دبس رمان": "pomegranate molasses",
    "طحينة": "tahini", "سمسم": "sesame seed", "كمون": "cumin", "كركم": "turmeric", "قرفة": "cinnamon",
    "هيل": "cardamom", "زعفران": "saffron", "سماق": "sumac", "فلفل أسود": "black pepper",
    "زنجبيل": "ginger", "قرنفل": "cloves", "زعتر": "zaatar", "ورق غار": "bay leaf",
    "سكر": "sugar", "عسل": "honey", "فستق": "pistachio", "جوز": "walnut", "لوز": "almond", "صنوبر": "pine nut", "تمر": "date",

    # Persian / Farsi
    "مرغ": "chicken", "گوشت گوسفند": "lamb", "گوشت چرخ کرده": "ground beef", "گوشت": "beef",
    "ماهی": "white fish", "میگو": "shrimp", "تخم مرغ": "egg",
    "پیاز": "onion", "سیر": "garlic", "گوجه فرنگی": "tomato", "رب گوجه": "tomato paste",
    "سیب زمینی": "potato", "هویج": "carrot", "بادمجان": "eggplant", "کدو": "zucchini",
    "جعفری": "parsley", "گشنیز": "cilantro", "نعنا": "mint", "شوید": "dill", "اسفناج": "spinach", "شنبلیله": "fenugreek",
    "برنج": "rice", "نخود": "chickpea", "لپه": "lentil", "لوبیا": "kidney bean", "عدس": "lentil",
    "زرشک": "barberry", "لیمو عمانی": "dried lime", "آلو": "plum", "گردو": "walnut", "بادام": "almond", "پسته": "pistachio",
    "رب انار": "pomegranate molasses", "زردچوبه": "turmeric", "دارچین": "cinnamon", "هل": "cardamom",
    "روغن زیتون": "olive oil", "کره": "butter", "ماست": "yogurt", "کشک": "yogurt", "شیر": "milk", "آرد": "flour", "شکر": "sugar",

    # Hebrew
    "עוף": "chicken", "בשר בקר": "beef", "טלה": "lamb", "דג": "white fish", "ביצים": "egg", "ביצה": "egg",
    "בצל": "onion", "שום": "garlic", "עגבניות": "tomato", "עגבנייה": "tomato", "רסק עגבניות": "tomato paste",
    "תפוחי אדמה": "potato", "גזר": "carrot", "חציל": "eggplant", "קישוא": "zucchini", "פלפל": "bell pepper",
    "פטרוזיליה": "parsley", "כוסברה": "cilantro", "נענע": "mint", "שמיר": "dill", "תרד": "spinach",
    "אורז": "rice", "חומוס": "chickpea", "עדשים": "lentil", "קמח": "flour", "טחינה": "tahini",
    "שמן זית": "olive oil", "חמאה": "butter", "חלב": "milk", "יוגורט": "yogurt", "גבינה": "feta",
    "לימון": "lemon", "כמון": "cumin", "כורכום": "turmeric", "פפריקה": "paprika", "קינמון": "cinnamon", "סוכר": "sugar", "דבש": "honey",

    # Greek
    "κοτόπουλο": "chicken", "μοσχάρι": "beef", "αρνί": "lamb", "χοιρινό": "pork", "ψάρι": "white fish",
    "γαρίδες": "shrimp", "χταπόδι": "octopus", "καλαμάρι": "calamari", "αυγά": "egg", "αυγό": "egg",
    "κρεμμύδι": "onion", "κρεμμύδια": "onion", "σκόρδο": "garlic", "ντομάτες": "tomato", "ντομάτα": "tomato",
    "πελτές": "tomato paste", "πατάτες": "potato", "καρότο": "carrot", "μελιτζάνα": "eggplant", "μελιτζάνες": "eggplant",
    "κολοκυθάκια": "zucchini", "πιπεριά": "bell pepper", "μαϊντανός": "parsley", "άνηθος": "dill", "δυόσμος": "mint",
    "ρίγανη": "oregano", "σπανάκι": "spinach", "ρύζι": "rice", "ρεβίθια": "chickpea", "φακές": "lentil", "φασόλια": "white bean",
    "ελαιόλαδο": "olive oil", "βούτυρο": "butter", "γάλα": "milk", "γιαούρτι": "yogurt", "φέτα": "feta",
    "αλεύρι": "flour", "λεμόνι": "lemon", "κανέλα": "cinnamon", "κύμινο": "cumin", "μέλι": "honey", "ζάχαρη": "sugar", "καρύδια": "walnut",

    # Georgian
    "ქათამი": "chicken", "საქონლის ხორცი": "beef", "ღორის ხორცი": "pork", "ცხვრის ხორცი": "lamb",
    "თევზი": "white fish", "კვერცხი": "egg", "ხახვი": "onion", "ნიორი": "garlic", "პომიდორი": "tomato",
    "კარტოფილი": "potato", "ბადრიჯანი": "eggplant", "სტაფილო": "carrot", "ქინძი": "cilantro",
    "ოხრახუში": "parsley", "კამა": "dill", "რეჰანი": "basil", "ტარხუნა": "tarragon", "ისპანახი": "spinach",
    "ნიგოზი": "walnut", "ბროწეული": "pomegranate", "ლობიო": "kidney bean", "სულგუნი": "mozzarella", "ყველი": "feta",
    "მაწონი": "yogurt", "კარაქი": "butter", "ფქვილი": "flour", "ძმარი": "vinegar", "ხმელი სუნელი": "khmeli suneli",

    # Thai
    "เนื้อไก่": "chicken", "ไก่": "chicken", "เนื้อหมู": "pork", "หมู": "pork", "เนื้อวัว": "beef",
    "กุ้ง": "shrimp", "ปลาหมึก": "calamari", "ปลา": "white fish", "ไข่ไก่": "egg", "ไข่": "egg",
    "น้ำปลา": "fish sauce", "กะทิ": "coconut milk", "น้ำตาลปี๊บ": "palm sugar", "น้ำมะขามเปียก": "tamarind",
    "น้ำมะนาว": "lime", "มะนาว": "lime", "ตะไคร้": "lemongrass", "ข่า": "galangal", "ใบมะกรูด": "kaffir lime leaf",
    "ใบโหระพา": "thai basil", "ใบกะเพรา": "thai basil", "ผักชี": "cilantro", "ต้นหอม": "scallion",
    "กระเทียม": "garlic", "หอมแดง": "shallot", "พริกขี้หนู": "bird eye chili", "พริกแห้ง": "dried chili", "พริก": "chili",
    "ขมิ้น": "turmeric", "ขิง": "ginger", "กะปิ": "shrimp paste", "ซีอิ๊วขาว": "soy sauce", "ซอสหอยนางรม": "oyster sauce",
    "ข้าวสวย": "rice", "ข้าวเหนียว": "glutinous rice", "เส้นเล็ก": "rice noodle", "วุ้นเส้น": "glass noodle",
    "ถั่วงอก": "bean sprout", "ถั่วลิสง": "peanut", "มะเขือเทศ": "tomato", "มะเขือเปราะ": "eggplant", "เต้าหู้": "tofu",

    # Vietnamese
    "thịt gà": "chicken", "thịt bò": "beef", "thịt heo": "pork", "thịt lợn": "pork", "ba chỉ": "pork belly",
    "tôm": "shrimp", "mực": "calamari", "cá": "white fish", "trứng": "egg", "đậu phụ": "tofu", "đậu hũ": "tofu",
    "nước mắm": "fish sauce", "mắm tôm": "shrimp paste", "nước cốt dừa": "coconut milk", "nước tương": "soy sauce",
    "sả": "lemongrass", "riềng": "galangal", "gừng": "ginger", "nghệ": "turmeric", "tỏi": "garlic",
    "hành tím": "shallot", "hành tây": "onion", "hành lá": "scallion", "rau mùi": "cilantro", "ngò rí": "cilantro",
    "húng quế": "thai basil", "bạc hà": "mint", "thì là": "dill", "ớt": "bird eye chili", "chanh": "lime", "me": "tamarind",
    "bánh phở": "rice noodle", "bún tươi": "rice noodle", "miến": "glass noodle", "gạo nếp": "glutinous rice",
    "giá đỗ": "bean sprout", "đậu phộng": "peanut", "lạc": "peanut", "cà chua": "tomato", "hoa hồi": "star anise", "quế": "cinnamon",

    # Hindi & Bengali
    "चिकन": "chicken", "मटन": "lamb", "मछली": "white fish", "पनीर": "paneer", "अंडा": "egg",
    "प्याज": "onion", "प्याज़": "onion", "लहसुन": "garlic", "अदरक": "ginger", "टमाटर": "tomato",
    "आलू": "potato", "गोभी": "cauliflower", "बैंगन": "eggplant", "भिंडी": "okra", "पालक": "spinach", "मटर": "peas",
    "दाल": "lentil", "चना": "chickpea", "राजमा": "kidney bean", "चावल": "rice", "आटा": "whole wheat flour", "बेसन": "chickpea flour",
    "घी": "ghee", "दही": "yogurt", "दूध": "milk", "सरसों का तेल": "mustard oil", "नारियल": "coconut",
    "हल्दी": "turmeric", "जीरा": "cumin", "धनिया": "cilantro", "गरम मसाला": "garam masala", "लाल मिर्च": "chili",
    "हरी मिर्च": "green chili", "इमली": "tamarind", "नींबू": "lemon", "इलायची": "cardamom", "दालचीनी": "cinnamon", "लौंग": "cloves",
    "পেঁয়াজ": "onion", "রসুন": "garlic", "আদা": "ginger", "টমেটো": "tomato", "আলু": "potato",
    "হলুদ": "turmeric", "জিরা": "cumin", "সরিষার তেল": "mustard oil", "মুরগি": "chicken", "মাছ": "white fish", "চিংড়ি": "shrimp", "ডাল": "lentil",

    # German / Austrian / Swiss
    "hähnchen": "chicken", "hühnerfleisch": "chicken", "rindfleisch": "beef", "kalbfleisch": "beef",
    "schweinefleisch": "pork", "hackfleisch": "ground beef", "lammfleisch": "lamb", "speck": "bacon", "wurst": "sausage",
    "lachs": "salmon", "fisch": "white fish", "garnelen": "shrimp", "eier": "egg",
    "zwiebel": "onion", "zwiebeln": "onion", "knoblauch": "garlic", "kartoffeln": "potato", "kartoffel": "potato",
    "karotten": "carrot", "möhren": "carrot", "tomaten": "tomato", "paprika": "bell pepper", "pilze": "mushroom",
    "champignons": "mushroom", "spinat": "spinach", "lauch": "leek", "kohl": "cabbage", "sauerkraut": "sauerkraut",
    "gurke": "cucumber", "petersilie": "parsley", "schnittlauch": "chive", "dill": "dill", "kümmel": "caraway seed",
    "sahne": "heavy cream", "schlagsahne": "heavy cream", "schmand": "sour cream", "milch": "milk", "käse": "cheddar",
    "mehl": "flour", "zucker": "sugar", "honig": "honey", "essig": "vinegar", "senf": "dijon mustard",
    "weißwein": "white wine", "rotwein": "red wine", "äpfel": "apple", "apfel": "apple", "zimt": "cinnamon", "muskat": "nutmeg",

    # Dutch / Flemish
    "kipfilet": "chicken", "rundvlees": "beef", "varkensvlees": "pork", "gehakt": "ground beef", "spekjes": "bacon",
    "uien": "onion", "knoflook": "garlic", "aardappelen": "potato", "wortel": "carrot", "tomaten": "tomato",
    "prei": "leek", "bloemkool": "cauliflower", "boerenkool": "kale", "boter": "butter", "slagroom": "heavy cream",
    "melk": "milk", "kaas": "cheddar", "bloem": "flour", "suiker": "sugar", "azijn": "vinegar", "mosterd": "dijon mustard",

    # Nordic (Swedish, Norwegian, Danish, Finnish, Icelandic)
    "kyckling": "chicken", "kylling": "chicken", "nötkött": "beef", "fläsk": "pork", "lax": "salmon", "laks": "salmon",
    "torsk": "white fish", "sill": "white fish", "räkor": "shrimp", "reker": "shrimp", "ägg": "egg", "egg": "egg",
    "potatis": "potato", "poteter": "potato", "kartofler": "potato", "peruna": "potato", "lök": "onion", "løk": "onion",
    "sipuli": "onion", "vitlök": "garlic", "hvitløk": "garlic", "valkosipuli": "garlic", "morot": "carrot", "gulrot": "carrot",
    "grädde": "heavy cream", "fløte": "heavy cream", "kerma": "heavy cream", "smör": "butter", "smør": "butter", "voi": "butter",
    "mjölk": "milk", "melk": "milk", "maito": "milk", "mjöl": "flour", "jauho": "flour", "socker": "sugar",
    "lingon": "cranberry", "tyttebær": "cranberry", "kardemumma": "cardamom", "kanel": "cinnamon", "persilja": "parsley", "lohi": "salmon",

    # Ukrainian / Czech / Slovak / Romanian / Bulgarian / Croatian / Hungarian
    "курка": "chicken", "яловичина": "beef", "цибуля": "onion", "часник": "garlic", "картопля": "potato", "морква": "carrot",
    "борошно": "flour", "вершкове масло": "butter", "кріп": "dill",
    "kuřecí": "chicken", "hovězí": "beef", "vepřové": "pork", "brambory": "potato", "cibule": "onion", "česnek": "garlic",
    "mrkev": "carrot", "smetana": "heavy cream", "máslo": "butter", "mouka": "flour", "vejce": "egg", "kmín": "caraway seed",
    "pui": "chicken", "vită": "beef", "porc": "pork", "ceapă": "onion", "usturoi": "garlic", "roșii": "tomato",
    "cartofi": "potato", "morcovi": "carrot", "smântână": "sour cream", "brânză": "feta", "mărar": "dill", "pătrunjel": "parsley", "mălai": "cornmeal",
    "csirke": "chicken", "marhahús": "beef", "sertéshús": "pork", "hagyma": "onion", "fokhagyma": "garlic",
    "burgonya": "potato", "paradicsom": "tomato", "liszt": "flour", "tojás": "egg", "vaj": "butter",
    "пилешко": "chicken", "телешко": "beef", "свинско": "pork", "лук": "onion", "чесън": "garlic", "домати": "tomato",
    "картофи": "potato", "чушки": "bell pepper", "сирене": "feta", "кисело мляко": "yogurt", "магданоз": "parsley", "чубрица": "thyme",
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

    # Technique-grounded fallback (never letting a Pickle/Toss Fresh garnish override hot cooking!)
    if T.TECH_TO_IDX["grill"] in tech_set or T.TECH_TO_IDX["smoke"] in tech_set:
        return course_idx, CRAFT_ID_TO_IDX["charred"]
    if T.TECH_TO_IDX["deep_fry"] in tech_set:
        return course_idx, CRAFT_ID_TO_IDX["crisp"]
    if T.TECH_TO_IDX["bake"] in tech_set or T.TECH_TO_IDX["roast"] in tech_set:
        return course_idx, CRAFT_ID_TO_IDX["baked"]
    if T.TECH_TO_IDX["stir_fry"] in tech_set or T.TECH_TO_IDX["sear"] in tech_set or T.TECH_TO_IDX["glaze"] in tech_set:
        return course_idx, CRAFT_ID_TO_IDX["skillet"]
    if T.TECH_TO_IDX["braise"] in tech_set or T.TECH_TO_IDX["simmer"] in tech_set or T.TECH_TO_IDX["slow_simmer"] in tech_set:
        return course_idx, CRAFT_ID_TO_IDX["simmer"]
    if fmt_idx in (1, 2, 3):
        return course_idx, CRAFT_ID_TO_IDX["brothy"]
    if T.TECH_TO_IDX["raw_toss"] in tech_set or T.TECH_TO_IDX["pickle"] in tech_set:
        return course_idx, CRAFT_ID_TO_IDX["fresh"]
    return course_idx, CRAFT_ID_TO_IDX["skillet"]


# ---------------------------------------------------------------------------
# 4. 24 Global Culinary Archetypes (for Cross-Region Twin Alignment in V9!)
# ---------------------------------------------------------------------------

ARCHETYPES_24: List[Tuple[str, str]] = [
    ("dumpling", "Dumpling & Filled Dough"),
    ("noodle_soup", "Brothy Noodle Soup"),
    ("stir_fry_noodle", "Wok & Pan-Tossed Noodles"),
    ("dry_pasta", "Sauced & Baked Pasta"),
    ("rich_curry_stew", "Rich Curry & Braised Stew"),
    ("clear_soup_broth", "Soup, Broth & Chowder"),
    ("rice_pilaf_biryani", "Pilaf, Biryani & Fried Rice"),
    ("grilled_skewer_bbq", "Grilled Skewer & Smoke BBQ"),
    ("roasted_meat_poultry", "Roasted & Seared Meat"),
    ("fried_crispy_cutlet", "Crisp Fried Cutlet & Fritter"),
    ("flatbread_pizza", "Flatbread, Pizza & Hearth Bread"),
    ("stuffed_pastry_pie", "Savory Pie & Stuffed Pastry"),
    ("raw_cured_ceviche", "Raw, Cured & Ceviche"),
    ("fresh_salad_slaw", "Fresh Salad & Herb Slaw"),
    ("dip_mezze_spread", "Dip, Mezze & Small Plate"),
    ("porridge_congee", "Porridge, Congee & Grits"),
    ("braised_legume_dal", "Dal, Beans & Lentil Stew"),
    ("seafood_stew_roast", "Coastal Seafood & Fish"),
    ("egg_savory_pancake", "Egg Dish & Savory Pancake"),
    ("taco_wrap_roll", "Taco, Wrap & Sandwich"),
    ("sweet_cake_tart", "Cake, Tart & Sweet Pie"),
    ("sweet_fried_pastry", "Fried Sweet & Pastry"),
    ("chilled_custard_pudding", "Custard, Pudding & Frozen Sweet"),
    ("cookie_confection", "Cookie, Biscuit & Confection"),
]
ARCHETYPE_ID_TO_IDX: Dict[str, int] = {aid: i for i, (aid, _) in enumerate(ARCHETYPES_24)}

_ARCH_RULES: List[Tuple[str, re.Pattern]] = [
    # Desserts (checked first when course == dessert_bakery or clear dessert signals)
    ("chilled_custard_pudding", re.compile(
        r"\b(pudding|custard|flan|creme brulee|panna cotta|tiramisu|mousse|gelato|ice cream|sorbet|kulfi|kheer|payasam|rasmalai|bingsu|halo[- ]halo|cendol|ais kacang|mishti doi|sutlac|sholeh zard|bastani|trifle|parfait|posset|zabaglione|clafoutis|cheesecake|rice pudding|bread pudding|malva pudding|sticky toffee|leche flan|crema catalana|suspiro|tembleque|mahalabia|muhallebi|riz au lait|risalamande|skyr|kuerchekh)\b",
        re.I,
    )),
    ("sweet_fried_pastry", re.compile(
        r"\b(churro|churros|beignet|donut|doughnut|jalebi|gulab jamun|lokma|loukoumades|zeppole|paczki|bortsoki|baursak|chak[- ]chak|boortsog|buñuelo|bunuelo|sopapilla|hotteok|taiyaki|pisang goreng|puff puff|chin chin|koeksister|vetkoek|malasada|funnel cake|cannoli|sfogliatella|baklava|knafeh|kunafa|kunefe|qatayef|strudel|croissant|brioche|danish|eclair|profiterole|galette|babka|stollen|kanelbullar|korvapuusti|cardamom bun|concha|pan dulce|pastel de nata|pasteles de nata|egg tart|pineapple tart|mooncake|kuih|kue|kueh|ondeh|klepon|mochi|daifuku|dorayaki|tangyuan|turon)\b",
        re.I,
    )),
    ("cookie_confection", re.compile(
        r"\b(cookie|cookies|biscuit|biscuits|shortbread|biscotti|macaron|brownie|brownies|fudge|truffle|halwa|halva|helva|ladoo|laddu|barfi|burfi|sandesh|rasgulla|alfajores|brigadeiro|beijinho|maamoul|lokum|marzipan|pryanik|pastila|churchkhela|biscochitos|benne wafer|nanaimo bar|anzac|lamington|scone|muffin|madeleine|financiers?|cantucci|speculoos|lebkuchen|pfeffernusse|polvoron|mantecados|tuile|palmier)\b",
        re.I,
    )),
    ("sweet_cake_tart", re.compile(
        r"\b(cake|torte|tart|tarts|tarte|pie|cobbler|crumble|crisp|pavlova|chiffon|castella|pandan cake|bibingka|bebinca|basbousa|revani|melktert|milk tart|butter tart|sugar pie|shoofly|smith island|gooey butter|key lime|pecan pie|apple pie|pumpkin pie|tres leches|chocoflan|sachertorte|medovik|napoleon|sernik|makowiec|kugelhopf|panettone|gers ogaily|galaktoboureko|victoria sponge|banoffee|black forest|schwarzwalder)\b",
        re.I,
    )),
    # Savory Archetypes
    ("dumpling", re.compile(
        r"\b(dumplings?|gyoza|jiaozi|wontons?|xiao long bao|baozi|bao\b|dim sum|shumai|siu mai|har gow|pierogi|pelmeni|vareniki|manti|manty|khinkali|momos?|buuz|buuzy|berigi|dushbara|chuchvara|ravioli|tortellini|agnolotti|gnocchi|knodel|knoedel|maultaschen|koldunai|cepelinai|pyzy|kopytka|manduguk|mandu|potstickers?|kreplach|modak|kuzhi paniyaram|tamales?|hallaca|humita|pasteles|pamonha|zongzi|bánh bột lọc|banh bao)\b",
        re.I,
    )),
    ("noodle_soup", re.compile(
        r"\b(ramen|pho\b|laksa|asam laksa|curry laksa|sarawak laksa|khao soi|bun bo|hu tieu|mi quang|cao lau|wonton soup|noodle soup|udon soup|soba soup|soto mie|bakso|mami|batchoy|lomi|mohinga|ohn no khao swe|thukpa|thenthuk|lagman|laghman|kuksi|naengmyeon|kalguksu|jjamppong|beef noodle soup|dan dan soup|lanzhou|guilin rice noodle|luosifen|chicken noodle soup|avgolemono orzo|ash reshteh)\b",
        re.I,
    )),
    ("stir_fry_noodle", re.compile(
        r"\b(pad thai|pad see ew|drunken noodle|pad kee mao|chow mein|lo mein|char kway teow|hokkien mee|kolo mee|mee goreng|mie goreng|bakmi|pancit|bihun|yakisoba|yaki udon|japchae|jajangmyeon|dan dan|zha jiang|zhajiangmian|chow fun|singapore noodles|mazemen|abura soba|tsukemen|tsuivan|fried noodle|stir[- ]?fried noodle|garlic noodle|sesame noodle|peanut noodle|cold noodle|hiyashi|zarusoba)\b",
        re.I,
    )),
    ("dry_pasta", re.compile(
        r"\b(pasta|spaghetti|linguine|fettuccine|penne|rigatoni|bucatini|tagliatelle|pappardelle|orecchiette|farfalle|fusilli|macaroni|mac and cheese|ziti|lasagn[ae]|cannelloni|manicotti|cacio e pepe|carbonara|amatriciana|puttanesca|bolognese|alfredo|pesto pasta|arrabbiata|pastitsio|spatzle|spaetzle|kasespatzle|fideua|beshbarmak|kesme|noodle kugel|chicken riggies|cincinnati.*chili)\b",
        re.I,
    )),
    ("raw_cured_ceviche", re.compile(
        r"\b(ceviche|cebiche|tiradito|aguachile|crudo|carpaccio|tartare|sashimi|sushi|poke\b|kokoda|ota ika|kinilaw|kilawin|kelaguen|stroganina|sugudai|indigirka|heh\b|gravlax|gravadlax|pickled herring|sill|matjes|kitfo|kibbeh nayyeh|yukhoe|hoe\b|nam tok|larb|laab|koi pla|cured salmon|cured fish|raw fish)\b",
        re.I,
    )),
    ("taco_wrap_roll", re.compile(
        r"\b(tacos?|burritos?|quesadillas?|enchiladas?|tostadas?|flautas?|taquitos?|chimichangas?|gorditas?|sopes?|tlacoyo|tlayuda|torta\b|arepas?|pupusas?|cachapas?|banh mi|goi cuon|summer rolls?|spring rolls?|egg rolls?|lumpia|popiah|shawarma|doner|gyros?|souvlaki wrap|falafel wrap|kathi rolls?|frankie|murtabak|roti john|sandwich(?:es)?|cheesesteak|cubano|medianoche|po'? ?boys?|lobster rolls?|reuben|french dip|beef on weck|hot brown|croque monsieur|croque madame|panini|smorrebrod|bánh cuốn|kimbap|gimbap|onigiri|musubi|burgers?|sliders?|hot dogs?|coney dog|choripan|chivito|doubles|bunny chow|gatsby|vetkoek|wraps?)\b",
        re.I,
    )),
    ("flatbread_pizza", re.compile(
        r"\b(pizzas?|focaccia|flatbreads?|naan|parathas?|roti\b|chapati|dosas?|uttapam|appam|injera|lahoh|khachapuri|pide|lahmacun|manakish|manoushe|gozleme|qutab|lavash|tarte flambee|flammkuchen|piadina|farinata|socca|ceci|pane carasau|schiacciata|ciabatta|baguette|sourdough|rye bread|soda bread|damper|bannock|frybread|msemen|meloui|baghrir|harcha|malawach|jachnun|lafa|pita|puri|bhatura|kachori|roti canai|roti prata|scallion pancakes?|cong you bing|bing\b|lefse|flatbrod|khobz|bolani|shirmal|taftan|sangak|barbari|non\b|garlic bread)\b",
        re.I,
    )),
    ("stuffed_pastry_pie", re.compile(
        r"\b(empanadas?|samosas?|past(?:y|ies)|meat pies?|pot pies?|shepherd'?s pie|cottage pie|tourtiere|spanakopita|tiropita|boreks?|bureks?|banitsa|gibanica|khachapuri|pirozhki|pirogi|kulebyaka|coulibiac|rybnik|kalitki|elesh|vak[- ]balesh|echpochmak|gubadiya|samsa|sambusa|khuushuur|chebureki|pastilla|bastilla|b'stilla|quiche|galette|vol[- ]au[- ]vent|wellington|en croute|calzones?|stromboli|saltenas?|pastel de choclo|coxinha|pastel de feira|hand pies?|sausage rolls?|pepperoni rolls?|knish|kolache|curry puffs?|karipap|fataer|fatayer|sfiha|kibbeh)\b",
        re.I,
    )),
    ("rice_pilaf_biryani", re.compile(
        r"\b(biryani|pulao|pilaf|plov|palau|polao|paella|risotto|jollof|thieboudienne|ceebu jen|waakye|machboos|majboos|kabsa|mandi|maqluba|mansaf|tahdig|zereshk polo|baghali polo|kabuli pulao|uzbek plov|shah plov|nasi lemak|nasi goreng|nasi kerabu|nasi dagang|nasi kandar|nasi uduk|nasi padang|nasi katok|hainanese chicken rice|claypot rice|bibimbap|donburi|oyakodon|katsudon|gyudon|unadon|omurice|fried rice|arroz con|arroz chaufa|arroz caldo|arroz verde|arroz rojo|gallo pinto|casamiento|moros y cristianos|jambalaya|dirty rice|hoppin john|pelau|cook[- ]up rice|khichdi|pongal|bisi bele bath|pulihora|curd rice|lemon rice|khao pad|khao man gai|khao mok|com tam|sticky rice|glutinous rice|takikomi|ochazuke|kedgeree|mujadara|riz gras|acheke|attieke|couscous|fregola)\b",
        re.I,
    )),
    ("porridge_congee", re.compile(
        r"\b(congee|jook|juk|bubur|okayu|lugaw|arroz caldo|grits|polenta|mamaliga|ugali|sadza|nshima|pap\b|fufu|banku|kenkey|tuwo|amala|eba|garri|posho|nsima|funge|ambuyat|papeda|poi\b|kasha|kulesh|millet porridge|oatmeal|porridge|upma|poha|haleem|harees|jareesh|asida|genfo|ga'?at|mangu|mofongo|funchi|cou[- ]cou|cornmeal mush|scrapple|goetta)\b",
        re.I,
    )),
    ("egg_savory_pancake", re.compile(
        r"\b(shakshuka|menemen|omelet|omelette|frittata|tortilla espanola|spanish tortilla|quiche|chawanmushi|tamagoyaki|okonomiyaki|takoyaki|jianbing|pajeon|kimchijeon|bindaetteok|banh xeo|banh khot|crepe|blini|syrniki|oladyi|boxty|latke|draniki|placki|rosti|rösti|kaiserschmarrn|kuku sabzi|kuku|ojja|huevos|chilaquiles|migas|stratta|egg foo young|hangtown fry|scotch egg|deviled egg|cilbir|çılbır|khagina|akuri|bhurji|egg curry|kaygana|socca|farinata|apam)\b",
        re.I,
    )),
    ("grilled_skewer_bbq", re.compile(
        r"\b(kebabs?|kabobs?|kababs?|shish|adana|urfa|iskender|koobideh|joojeh|shashlik|khorovats|satay|sate|yakitori|skewers?|souvlaki|suya|nyama choma|mishkaki|sosaties|brochettes?|anticuchos?|churrasco|asado|picanha|al pastor|carne asada|pollo a la brasa|tandoori|tikka(?!\s+masala)|seekh|galouti|bulgogi|galbi|kalbi|samgyeopsal|dakgalbi|jerk|peri peri|piri piri|ikan bakar|ayam bakar|ayam percik|inihaw|inasal|lechon|barbacoa|bbq|barbecue|brisket|burnt ends|pulled pork|ribs|tri[- ]tip|pit beef|braai|char[- ]?grilled|smoked|grill(?:ed)?)\b",
        re.I,
    )),
    ("fried_crispy_cutlet", re.compile(
        r"\b(katsu|tonkatsu|karaage|tempura|schnitzel|milanesa|kotlet|pozharsky|frikadeller|kottbullar|meatball|kofta|kofte|falafel|pakora|bhaji|vada|vadai|bhajia|arancini|croquette|croquetas|korokke|fritter|acra|accra|acaraje|akara|bolinho|tostones|patacones|alcapurria|kibbeh|fried chicken|popcorn chicken|buffalo wings?|wings|korean fried|yangnyeom|general tso|orange chicken|sweet and sour|fish and chips|calamari|hushpuppies|cheese curds|toasted ravioli|ayam goreng|ikan goreng|tempeh goreng|lumpia|spring roll|egg roll|crispy|deep[- ]?fried|pan[- ]?fried cutlet)\b",
        re.I,
    )),
    ("braised_legume_dal", re.compile(
        r"\b(dal|daal|dhal|chana|chole|rajma|sambar|rasam|lobio|ful medames|foul|falafel|hummus|feijoada|cassoulet|fabada|cocido|fasolada|rib?ollita|pasta e fagioli|chilli? con carne|black bean|pinto bean|red beans|baked beans|lentil|chickpea|misir wat|shiro|kik alicha|githeri|maharagwe|waakye|moin moin|gallo pinto|frijoles|charro beans|porotos|locro|menestra|mjaddara|mujadara|koshari|adash|merdimek|mercimek|split pea|pea soup)\b",
        re.I,
    )),
    ("dip_mezze_spread", re.compile(
        r"\b(hummus|baba ganoush|mutabbal|muhammara|tzatziki|cacik|labneh|taramosalata|skordalia|melitzanosalata|tyrokafteri|guacamole|pico de gallo|salsa|raita|chutney|sambal|pkhali|badrijani|satsivi|zaalouk|taktouka|chermoula|kashke bademjan|mirza ghasemi|mast[- ]o[- ]khiar|borani|tapenade|brandade|rillettes|pate|terrine|bruschetta|crostini|pan con tomate|caponata|eskalivada|escalivada|ajvar|pindjur|lutenitsa|zacusca|obatzda|liptauer|tarator|nam prik|jeow|achard|pikliz|pebre|chimichurri|huancaina|causa|banchan|kimchi|tsukemono|pickled|mezze|dip|spread|pate)\b",
        re.I,
    )),
    ("fresh_salad_slaw", re.compile(
        r"\b(salad|slaw|coleslaw|som tum|som tam|papaya salad|tabbouleh|fattoush|kisir|horiatiki|caprese|panzanella|nicoise|waldorf|cobb|caesar|olivier|vinegret|okroshka|tarator|gazpacho|salmorejo|ajoblanco|gado[- ]gado|pecel|urap|rojak|kerabu|ulaman|laphet|tea leaf salad|kachumber|kosambari|ensalada|curtido|chakalaka|solterito|pipirrana|shopska|snezhanka|shirazi|shepherd salad|coban|morkovcha|sunomono|goma[- ]ae|namul)\b",
        re.I,
    )),
    ("seafood_stew_roast", re.compile(
        r"\b(bouillabaisse|cioppino|moqueca|cazuela de mariscos|zarzuela|suquet|caldeirada|bacalhau|pulpo a la gallega|gambas al ajillo|mussels|moules|clams|clam chowder|she[- ]crab|crab cake|frogmore|lowcountry boil|cullen skink|lohikeitto|ukha|plokkfiskur|fiskesuppe|fish curry|fish stew|fish soup|asam pedas|ikan|prawn|shrimp|lobster|crab|salmon|trout|cod|haddock|sardine|mackerel|anchovy|octopus|squid|calamari|scallop|oyster|barramundi|snapper|tilapia|catfish|seafood|mutabbaq samak|cha ca|ca kho|sinigang na isda|mas huni|garudhiya|peixe|pescado|mariscos)\b",
        re.I,
    )),
    ("clear_soup_broth", re.compile(
        r"\b(soup|broth|chowder|bisque|borscht|borsch|barszcz|shchi|solyanka|rassolnik|zurek|kharcho|chikhirtma|bozbash|piti|shurpa|shorpo|chorba|harira|avgolemono|minestrone|stracciatella|ribollita|pot[- ]au[- ]feu|garbure|french onion|vichyssoise|caldo verde|sopa|pozole|menudo|sancocho|ajiaco|locro|chupe|caldo|gumbo|tom yum|tom kha|sinigang|tinola|nilaga|bulalo|soto|rawon|sop buntut|bak kut teh|samgyetang|seolleongtang|galbitang|jjigae|sundubu|doenjang|miso soup|tonjiru|oden|hot pot|shabu|suimono|canh chua|sup|molokhia|egusi|pepper soup|groundnut soup|light soup|kjotsupa|kara[- ]mun|booyah|burgoo|waterzooi|goulash soup|halaszle|ciorba|tarhana|yayla|ezogelin|mercimek)\b",
        re.I,
    )),
    ("rich_curry_stew", re.compile(
        r"\b(curry|masala|makhani|butter chicken|korma|vindaloo|rogan josh|xacuti|chettinad|malabar|avial|saag|palak|paneer|kadai|karahi|nihari|qorma|rendang|gulai|masak lemak|kari|kapitan|pongteh|buah keluak|opor|semur|kalio|massaman|panang|green curry|red curry|yellow curry|jungle curry|adobo|kaldereta|caldereta|kare[- ]kare|mechado|afritada|bicol express|laing|mole|tinga|birria|cochinita|chile verde|carne adovada|green chile stew|bourguignon|coq au vin|blanquette|daube|navarin|osso ?buco|ragu|spezzatino|cacciatore|stifado|kleftiko|kokkinisto|tagine|tajine|mrouzia|rfissa|ghormeh|fesenjan|khoresh|khoresht|gheimeh|doro wat|wat\b|wot\b|zigni|mafe|maffe|yassa|ndole|kedjenou|banga|efo riro|ogbono|bobotie|bredie|potjiekos|goulash|gulyas|paprikash|porkolt|stroganoff|bigos|sauerbraten|carbonnade|stamppot|irish stew|lancashire hotpot|scouse|cawl|ropa vieja|seco de|estofado|carne guisada|feijoada|vaca atolada|hong shao|red[- ]braised|mapo tofu|nikujaga|sukiyaki|bo kho|thit kho|etouffee|stew|braise|braised|ragout|fricassee|chasseur|casserole)\b",
        re.I,
    )),
    ("roasted_meat_poultry", re.compile(
        r"\b(roast|roasted|steak|chop|chops|tenderloin|sirloin|ribeye|filet|cutlet|escalope|piccata|marsala|saltimbocca|confit|rotisserie|spatchcock|porchetta|schweinshaxe|sauerbraten|rouladen|tafelspitz|meatloaf|bangers|toad in the hole|cochinillo|lechazo|pernil|bistek|lomo saltado|stir[- ]?fry|kung pao|three cup|san bei|teriyaki|mongolian|beef and broccoli|cashew chicken|pad kra pao|chili chicken|manchurian|jeyuk|black pepper beef|ginger scallion|shkmeruli|chakhokhbili|tabaka|musakhan|tibs|dibi|griot|vaca frita|rabo encendido|carne mechada|pork belly|duck breast|lamb shank|leg of lamb|chicken|beef|pork|lamb|duck|turkey|venison|goat|rabbit|veal)\b",
        re.I,
    )),
]

_DESSERT_ARCH_IDS = {"sweet_cake_tart", "sweet_fried_pastry", "chilled_custard_pudding", "cookie_confection"}


def classify_archetype(
    title: str,
    ingredients: Iterable[str],
    tech_indices: Iterable[int],
    fmt_idx: int,
    base_idx: int,
    course_idx: int,
    craft_idx: int,
) -> int:
    """
    Classify dish into one of 24 razor-sharp global culinary archetypes (`ARCHETYPES_24`)
    for supervised cross-country culinary-twin contrastive training and browser ranking.
    """
    t = title.lower()
    is_dessert = (course_idx == COURSE_TO_IDX["dessert_bakery"])
    ing_set = set(ingredients)
    tech_set = set(tech_indices)

    # 1. Dessert course: strictly map to one of the 4 sweet archetypes!
    if is_dessert:
        for aid, pat in _ARCH_RULES[:4]:
            if pat.search(t):
                return ARCHETYPE_ID_TO_IDX[aid]
        if craft_idx == CRAFT_ID_TO_IDX["fresh"] or (ing_set & {"heavy cream", "condensed milk", "milk", "egg yolk", "mascarpone"} and T.TECH_TO_IDX["bake"] not in tech_set):
            return ARCHETYPE_ID_TO_IDX["chilled_custard_pudding"]
        if craft_idx == CRAFT_ID_TO_IDX["crisp"] or T.TECH_TO_IDX["deep_fry"] in tech_set:
            return ARCHETYPE_ID_TO_IDX["sweet_fried_pastry"]
        if any(w in t for w in ("bar", "bite", "ball", "square", "drop", "candy", "sweet")):
            return ARCHETYPE_ID_TO_IDX["cookie_confection"]
        return ARCHETYPE_ID_TO_IDX["sweet_cake_tart"]

    # 2. Savory / bowl / side courses: check all 20 savory archetype patterns in priority order
    for aid, pat in _ARCH_RULES[4:]:
        if pat.search(t):
            # Disambiguate noodle soup vs dry pasta/stir-fry noodle
            if aid == "dry_pasta" and ("soup" in t or "broth" in t):
                return ARCHETYPE_ID_TO_IDX["noodle_soup"]
            return ARCHETYPE_ID_TO_IDX[aid]

    # 3. Grounded fallback using format + base + craft + ingredients
    #    Aligned 1:1 with ml/taxonomy.py DISH_FORMATS (0..15) and PRIMARY_BASES (0..7)
    _legume_ings = {
        "lentil", "red lentil", "yellow lentil", "black lentil", "urad dal", "toor dal",
        "moong dal", "masoor dal", "chana dal", "chickpea", "black bean", "kidney bean",
        "pinto bean", "white bean", "cannellini bean", "fava bean", "split pea", "mung bean",
        "black-eyed pea", "navy bean", "lima bean", "soybean", "dal", "beans",
    }
    if fmt_idx == 0:  # simmered_curry
        if base_idx == 5 and (ing_set & _legume_ings):
            return ARCHETYPE_ID_TO_IDX["braised_legume_dal"]
        return ARCHETYPE_ID_TO_IDX["rich_curry_stew"]
    if fmt_idx == 1:  # soup_broth
        if ing_set & {"ramen noodle", "rice noodle", "udon", "soba", "egg noodle", "glass noodle", "noodle"}:
            return ARCHETYPE_ID_TO_IDX["noodle_soup"]
        if base_idx == 3:  # seafood (PRIMARY_BASES[3])
            return ARCHETYPE_ID_TO_IDX["seafood_stew_roast"]
        return ARCHETYPE_ID_TO_IDX["clear_soup_broth"]
    if fmt_idx == 2:  # noodles_pasta
        if ing_set & {"pasta", "parmesan", "pecorino", "ricotta", "mozzarella", "tomato sauce"}:
            return ARCHETYPE_ID_TO_IDX["dry_pasta"]
        if craft_idx == CRAFT_ID_TO_IDX["brothy"]:
            return ARCHETYPE_ID_TO_IDX["noodle_soup"]
        return ARCHETYPE_ID_TO_IDX["stir_fry_noodle"]
    if fmt_idx == 3:  # rice_bowl
        return ARCHETYPE_ID_TO_IDX["rice_pilaf_biryani"]
    if fmt_idx == 4:  # taco_wrap
        return ARCHETYPE_ID_TO_IDX["taco_wrap_roll"]
    if fmt_idx == 5:  # flatbread_pizza
        return ARCHETYPE_ID_TO_IDX["flatbread_pizza"]
    if fmt_idx == 6:  # dumpling_filled
        return ARCHETYPE_ID_TO_IDX["dumpling"]
    if fmt_idx == 7:  # grilled_skewer
        return ARCHETYPE_ID_TO_IDX["grilled_skewer_bbq"]
    if fmt_idx == 8:  # crisp_fried
        return ARCHETYPE_ID_TO_IDX["fried_crispy_cutlet"]
    if fmt_idx == 9:  # wok_glazed
        if base_idx == 3:  # seafood
            return ARCHETYPE_ID_TO_IDX["seafood_stew_roast"]
        return ARCHETYPE_ID_TO_IDX["roasted_meat_poultry"]
    if fmt_idx == 10:  # slow_braise
        if base_idx == 5 and (ing_set & _legume_ings):
            return ARCHETYPE_ID_TO_IDX["braised_legume_dal"]
        if base_idx == 3:  # seafood
            return ARCHETYPE_ID_TO_IDX["seafood_stew_roast"]
        if craft_idx == CRAFT_ID_TO_IDX["baked"]:
            return ARCHETYPE_ID_TO_IDX["roasted_meat_poultry"]
        return ARCHETYPE_ID_TO_IDX["rich_curry_stew"]
    if fmt_idx == 11:  # salad_fresh
        return ARCHETYPE_ID_TO_IDX["fresh_salad_slaw"]
    if fmt_idx == 12:  # dip_mezze
        return ARCHETYPE_ID_TO_IDX["dip_mezze_spread"]
    if fmt_idx == 13:  # egg_brunch
        return ARCHETYPE_ID_TO_IDX["egg_savory_pancake"]
    if fmt_idx == 14:  # baked_savory
        if re.search(r"\b(pie|pastry|tart|quiche|galette|gratin|casserole|en croute|strudel|bake|pot pie|shepherd|cottage|moussaka|pastitsio|souffle|terrine|timbale|tian|parmigiana)\b", t):
            return ARCHETYPE_ID_TO_IDX["stuffed_pastry_pie"]
        if base_idx == 3:  # seafood
            return ARCHETYPE_ID_TO_IDX["seafood_stew_roast"]
        return ARCHETYPE_ID_TO_IDX["roasted_meat_poultry"]
    if fmt_idx == 15:  # sweet_pastry
        return ARCHETYPE_ID_TO_IDX["sweet_cake_tart"]

    if craft_idx == CRAFT_ID_TO_IDX["charred"]:
        return ARCHETYPE_ID_TO_IDX["grilled_skewer_bbq"]
    if craft_idx == CRAFT_ID_TO_IDX["crisp"]:
        return ARCHETYPE_ID_TO_IDX["fried_crispy_cutlet"]
    if craft_idx == CRAFT_ID_TO_IDX["fresh"]:
        return ARCHETYPE_ID_TO_IDX["fresh_salad_slaw"]
    if craft_idx == CRAFT_ID_TO_IDX["simmer"]:
        return ARCHETYPE_ID_TO_IDX["rich_curry_stew"]
    return ARCHETYPE_ID_TO_IDX["roasted_meat_poultry"]


# ---------------------------------------------------------------------------
# 5. 8 Culinary Ingredient Roles (for Role-Grouped Swaps in flavorEngine.js!)
#    0=pantry/neutral, 1=protein, 2=aromatic/herb, 3=spice/chile,
#    4=acid/citrus, 5=umami/ferment, 6=fat/dairy, 7=starch/veg/sweet
# ---------------------------------------------------------------------------

ING_ROLE_LABELS = [
    "pantry", "protein", "aromatic", "spice", "acid", "umami", "fat_dairy", "starch_veg",
]

_ROLE_PANTRY = {
    "salt", "water", "oil", "vegetable oil", "canola oil", "cooking oil", "black pepper",
    "pepper", "sugar", "flour", "all purpose flour", "baking powder", "baking soda",
    "cornstarch", "ice", "salt pepper", "salt and pepper", "yeast", "breadcrumbs",
    "bread crumbs", "panko", "white pepper", "brown sugar", "powdered sugar",
}
_ROLE_PROTEIN = {
    "chicken", "chicken breast", "chicken thigh", "chicken wing", "beef", "ground beef",
    "beef short rib", "steak", "veal", "pork", "ground pork", "pork belly", "pork rib",
    "bacon", "ham", "prosciutto", "pancetta", "guanciale", "nduja", "chorizo", "andouille",
    "sausage", "chinese sausage", "pepperoni", "salami", "lamb", "mutton", "goat", "duck",
    "turkey", "goose", "venison", "rabbit", "quail", "white fish", "salmon", "tuna", "cod",
    "haddock", "halibut", "snapper", "trout", "sardine", "mackerel", "tilapia", "catfish",
    "shrimp", "prawn", "crab", "lobster", "clam", "mussel", "oyster", "scallop", "calamari",
    "squid", "octopus", "fish cake", "tofu", "silken tofu", "fried tofu", "tempeh", "seitan",
    "paneer", "egg", "egg yolk", "egg white", "century egg", "salted egg yolk", "quail egg",
    "chickpea", "lentil", "urad dal", "black bean", "kidney bean", "pinto bean", "navy bean",
    "white bean", "cannellini bean", "fava bean", "edamame", "mung bean", "soybean",
}
_ROLE_AROMATIC = {
    "garlic", "onion", "red onion", "shallot", "scallion", "leek", "chive", "ginger",
    "galangal", "lemongrass", "kaffir lime leaf", "curry leaf", "pandan", "torch ginger",
    "laksa leaf", "cilantro", "parsley", "basil", "thai basil", "mint", "dill", "thyme",
    "rosemary", "oregano", "sage", "tarragon", "marjoram", "bay leaf", "shiso", "epazote",
    "savory", "fennel", "celery", "lovage", "fenugreek", "rose water", "orange blossom",
    "vanilla", "coffee", "tea", "matcha", "truffle",
}
_ROLE_SPICE = {
    "cumin", "coriander spice", "turmeric", "paprika", "smoked paprika", "cayenne",
    "cayenne pepper", "chili powder", "red pepper flakes", "dried chili", "bird eye chili",
    "jalapeno", "serrano chili", "habanero", "green chili", "chipotle", "ancho chili",
    "guajillo chili", "kashmiri chili", "aleppo pepper", "gochugaru", "togarashi",
    "sichuan peppercorn", "sansho pepper", "garam masala", "curry powder", "curry roux",
    "five spice", "panch phoron", "chaat masala", "sambar powder", "ras el hanout", "zaatar",
    "berbere", "baharat", "harissa", "achiote paste", "rempah spice paste", "laksa paste",
    "red curry paste", "green curry paste", "yellow curry paste", "massaman curry paste",
    "chili paste", "sambal oelek", "chili oil", "cardamom", "black cardamom", "cinnamon",
    "cloves", "star anise", "nutmeg", "mace", "allspice", "fennel seed", "fenugreek seed",
    "mustard seed", "nigella seed", "ajwain", "caraway", "anise", "poppy seed", "saffron",
    "sumac", "juniper berry", "horseradish", "wasabi", "yuzu kosho", "hot sauce", "sriracha",
}
_ROLE_ACID = {
    "lemon", "lime", "calamansi", "yuzu", "preserved lemon", "dried lime", "orange",
    "grapefruit", "tamarind", "kokum", "amchur", "asam gelugor", "green mango", "vinegar",
    "rice vinegar", "black vinegar", "apple cider vinegar", "wine vinegar", "balsamic vinegar",
    "coconut vinegar", "sherry vinegar", "pomegranate molasses", "verjuice", "white wine",
    "red wine", "sherry", "caper", "umeboshi", "pickle", "sauerkraut", "tomatillo",
    "sorrel", "rhubarb", "cranberry", "sour cherry", "passion fruit", "hibiscus",
}
_ROLE_UMAMI = {
    "soy sauce", "dark soy sauce", "kecap manis", "fish sauce", "oyster sauce", "hoisin sauce",
    "miso", "doenjang", "gochujang", "ssamjang", "doubanjiang", "fermented black bean",
    "fermented bean paste", "fermented tofu", "dashi", "katsuobushi", "kombu", "nori",
    "wakame", "shrimp paste", "belacan", "dried shrimp", "dried anchovy", "anchovy",
    "dried scallop", "mentaiko", "buah keluak", "worcestershire", "worcestershire sauce",
    "shaoxing wine", "sake", "mirin", "ponzu", "tonkatsu sauce", "kimchi", "pickled mustard greens",
    "shiitake", "mushroom", "porcini", "wood ear", "enoki", "tomato paste", "sun dried tomato",
    "parmesan", "pecorino", "olive", "marmite", "vegemite", "black salt", "chicken stock",
    "beef stock", "vegetable stock", "fish stock", "ketchup", "fermented durian",
}
_ROLE_FAT_DAIRY = {
    "butter", "ghee", "heavy cream", "cream", "milk", "buttermilk", "condensed milk",
    "evaporated milk", "milk solids", "yogurt", "sour cream", "creme fraiche", "labneh",
    "coconut milk", "coconut cream", "kerisik", "olive oil", "sesame oil", "perilla oil",
    "mustard oil", "peanut oil", "palm oil", "lard", "duck fat", "tallow", "schmaltz",
    "mayonnaise", "tahini", "peanut butter", "cheese", "cheddar", "mozzarella", "gruyere",
    "swiss cheese", "provolone", "fontina", "blue cheese", "feta", "ricotta", "mascarpone",
    "cream cheese", "goat cheese", "burrata", "halloumi", "cotija", "queso fresco", "avocado",
    "candlenut", "cashew", "peanut", "almond", "walnut", "pecan", "pistachio", "hazelnut",
    "pine nut", "macadamia", "sesame seed", "coconut", "chocolate", "cocoa", "cocoa butter",
}


def classify_ingredient_role(ing: str) -> int:
    """Map canonical ingredient string to role 0..7 for role-grouped swaps in flavorEngine.js."""
    s = ing.strip().lower()
    if s in _ROLE_PANTRY:
        return 0
    if s in _ROLE_PROTEIN:
        return 1
    if s in _ROLE_AROMATIC:
        return 2
    if s in _ROLE_SPICE:
        return 3
    if s in _ROLE_ACID:
        return 4
    if s in _ROLE_UMAMI:
        return 5
    if s in _ROLE_FAT_DAIRY:
        return 6
    # Substring heuristics for rare canonical ingredients
    if any(k in s for k in ("chili", "chile", "pepper", "masala", "curry", "spice", "seed", "paprika")):
        return 3
    if any(k in s for k in ("vinegar", "lemon", "lime", "citrus", "tamarind", "sour")):
        return 4
    if any(k in s for k in ("sauce", "paste", "miso", "stock", "broth", "ferment", "mushroom", "kelp")):
        return 5
    if any(k in s for k in ("cheese", "cream", "butter", "milk", "oil", "yogurt", "nut")):
        return 6
    if any(k in s for k in ("chicken", "beef", "pork", "lamb", "fish", "shrimp", "crab", "duck", "meat", "sausage", "bean", "lentil")):
        return 1
    if any(k in s for k in ("leaf", "leaves", "herb", "mint", "basil", "onion", "garlic", "ginger")):
        return 2
    return 7


# ---------------------------------------------------------------------------
# 6. 256-Bucket Multilingual UTF-8 Char 2/3/4-Gram FNV-1a Hasher
#    Delegates to char_hash.py for exact UTF-8 bit-for-bit parity with JS!
# ---------------------------------------------------------------------------

from char_hash import char_ngram_hash_256, fnv1a_32_utf8 as fnv1a_32_str  # noqa: E402,F401
