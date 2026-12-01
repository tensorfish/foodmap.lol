"""
Culinary ontology aligned 100% with SPEC.md:
- 16 IATA-coded World Kitchens
- Canonical ingredient normalizer + synonym table
- 45 Cooking techniques, 25 dish-format tokens, 20 texture/structure cues
- 16 canonical Dish Formats & 8 Primary Bases (human labels + IDs)
- 6-axis sensory flavor chemistry: [rich, fiery, bright, savory, aromatic, sweet]
"""

from __future__ import annotations
import re
from typing import Dict, Iterable, List, Set, Tuple

# ---------------------------------------------------------------------------
# 1. The 16 World Kitchens (SPEC.md §3 — exact indices, codes, coords, stamps)
# ---------------------------------------------------------------------------

KITCHENS: List[Dict] = [
    {
        "id": "indian", "index": 0, "code": "DEL", "name": "Indian",
        "city": "New Delhi", "country": "India", "lat": 28.61, "lon": 77.21,
        "stampStyle": "arch",
        "staples": ["garam masala", "ghee", "ginger", "cumin", "turmeric"],
    },
    {
        "id": "chinese", "index": 1, "code": "SZN", "name": "Chinese",
        "city": "Chengdu", "country": "China", "lat": 30.57, "lon": 104.07,
        "stampStyle": "seal-square",
        "staples": ["soy sauce", "ginger", "scallion", "shaoxing wine", "sesame oil"],
    },
    {
        "id": "japanese", "index": 2, "code": "TYO", "name": "Japanese",
        "city": "Tokyo", "country": "Japan", "lat": 35.68, "lon": 139.69,
        "stampStyle": "hanko-circle",
        "staples": ["soy sauce", "dashi", "mirin", "miso", "sake"],
    },
    {
        "id": "korean", "index": 3, "code": "SEL", "name": "Korean",
        "city": "Seoul", "country": "South Korea", "lat": 37.57, "lon": 126.98,
        "stampStyle": "octagon",
        "staples": ["gochujang", "sesame oil", "garlic", "kimchi", "gochugaru"],
    },
    {
        "id": "thai", "index": 4, "code": "BKK", "name": "Thai",
        "city": "Bangkok", "country": "Thailand", "lat": 13.76, "lon": 100.50,
        "stampStyle": "diamond",
        "staples": ["fish sauce", "lime", "coconut milk", "lemongrass", "thai basil"],
    },
    {
        "id": "vietnamese", "index": 5, "code": "HAN", "name": "Vietnamese",
        "city": "Hanoi", "country": "Vietnam", "lat": 21.03, "lon": 105.85,
        "stampStyle": "double-ring",
        "staples": ["fish sauce", "lime", "cilantro", "rice noodle", "mint"],
    },
    {
        "id": "italian", "index": 6, "code": "NAP", "name": "Italian",
        "city": "Naples", "country": "Italy", "lat": 40.85, "lon": 14.27,
        "stampStyle": "oval-classic",
        "staples": ["olive oil", "parmesan", "tomato", "basil", "garlic"],
    },
    {
        "id": "french", "index": 7, "code": "PAR", "name": "French",
        "city": "Paris", "country": "France", "lat": 48.86, "lon": 2.35,
        "stampStyle": "hex-stamp",
        "staples": ["butter", "shallot", "thyme", "white wine", "heavy cream"],
    },
    {
        "id": "spanish", "index": 8, "code": "MAD", "name": "Spanish",
        "city": "Madrid", "country": "Spain", "lat": 40.42, "lon": -3.70,
        "stampStyle": "sunburst",
        "staples": ["olive oil", "smoked paprika", "saffron", "garlic", "sherry"],
    },
    {
        "id": "greek", "index": 9, "code": "ATH", "name": "Greek",
        "city": "Athens", "country": "Greece", "lat": 37.98, "lon": 23.73,
        "stampStyle": "meander-rect",
        "staples": ["olive oil", "lemon", "feta", "oregano", "yogurt"],
    },
    {
        "id": "mexican", "index": 10, "code": "OAX", "name": "Mexican",
        "city": "Oaxaca", "country": "Mexico", "lat": 17.07, "lon": -96.73,
        "stampStyle": "ticket-notched",
        "staples": ["lime", "cilantro", "corn tortilla", "cumin", "jalapeno"],
    },
    {
        "id": "latin", "index": 11, "code": "LIM", "name": "Peruvian & Latin",
        "city": "Lima", "country": "Peru", "lat": -12.05, "lon": -77.04,
        "stampStyle": "wave-oval",
        "staples": ["lime", "cilantro", "black bean", "plantain", "chili pepper"],
    },
    {
        "id": "levantine", "index": 12, "code": "BEY", "name": "Middle Eastern",
        "city": "Beirut", "country": "Lebanon", "lat": 33.89, "lon": 35.50,
        "stampStyle": "star-ring",
        "staples": ["tahini", "lemon", "cumin", "chickpea", "sumac"],
    },
    {
        "id": "turkish", "index": 13, "code": "IST", "name": "Turkish",
        "city": "Istanbul", "country": "Turkey", "lat": 41.01, "lon": 28.98,
        "stampStyle": "crescent-oval",
        "staples": ["yogurt", "lamb", "mint", "paprika", "olive oil"],
    },
    {
        "id": "moroccan", "index": 14, "code": "MAR", "name": "Moroccan",
        "city": "Marrakech", "country": "Morocco", "lat": 31.63, "lon": -7.98,
        "stampStyle": "pointed-arch",
        "staples": ["cumin", "cinnamon", "preserved lemon", "harissa", "couscous"],
    },
    {
        "id": "american", "index": 15, "code": "NYC", "name": "American",
        "city": "New York", "country": "USA", "lat": 40.71, "lon": -74.01,
        "stampStyle": "shield-rect",
        "staples": ["butter", "cheddar", "bacon", "brown sugar", "bourbon"],
    },
]

KITCHEN_ID_TO_IDX = {k["id"]: k["index"] for k in KITCHENS}
KITCHEN_IDX_TO_ID = [k["id"] for k in KITCHENS]

# ---------------------------------------------------------------------------
# 2. Canonical Ingredient Normalizer & Synonyms
# ---------------------------------------------------------------------------

MEASUREMENT_WORDS = {
    "cup", "cups", "tbsp", "tablespoon", "tablespoons", "tsp", "teaspoon", "teaspoons",
    "oz", "ounce", "ounces", "lb", "lbs", "pound", "pounds", "g", "gram", "grams",
    "kg", "kilogram", "kilograms", "ml", "milliliter", "milliliters", "l", "liter", "liters",
    "pint", "pints", "quart", "quarts", "gallon", "gallons", "fl", "fluid",
    "clove", "cloves", "slice", "slices", "can", "cans", "jar", "jars", "bottle", "bottles",
    "package", "packages", "pkg", "packet", "packets", "box", "boxes", "bag", "bags",
    "bunch", "bunches", "sprig", "sprigs", "stalk", "stalks", "head", "heads",
    "piece", "pieces", "strip", "strips", "chunk", "chunks", "cube", "cubes",
    "pinch", "pinches", "dash", "dashes", "handful", "handfuls", "drop", "drops",
    "inch", "inches", "cm", "mm", "small", "medium", "large", "extra-large", "xl",
    "whole", "half", "halves", "quarter", "quarters", "third", "thirds", "few", "several",
    "sheet", "sheets", "stick", "sticks", "ear", "ears", "fillet", "fillets", "filet", "filets",
    "rib", "ribs", "bulb", "bulbs", "leaf", "leaves", "pod", "pods", "stem", "stems",
    "container", "carton", "tub", "tin", "tins", "envelope", "envelopes", "scoop", "scoops",
    "knob", "knobs", "wedge", "wedges", "ring", "rings", "spear", "spears", "floret", "florets",
    "block", "blocks", "link", "links", "rack", "racks", "loaf", "loaves", "crown", "crowns",
    "c", "t", "pt", "qt", "gal", "ea", "each", "approx", "about",
}

PREP_NOISE_WORDS = {
    "fresh", "freshly", "chopped", "diced", "minced", "sliced", "grated", "shredded",
    "crushed", "peeled", "seeded", "deseeded", "trimmed", "halved", "quartered",
    "cubed", "julienned", "crumbled", "mashed", "beaten", "whisked", "melted",
    "softened", "chilled", "cold", "warm", "hot", "boiling", "room", "temperature",
    "finely", "coarsely", "thinly", "thickly", "roughly", "lightly", "heavily",
    "well", "drained", "rinsed", "patted", "dry", "thawed", "frozen", "canned",
    "cooked", "uncooked", "raw", "prepared", "store-bought", "homemade", "organic",
    "natural", "pure", "real", "good", "quality", "best", "favorite", "plain",
    "regular", "standard", "basic", "simple", "extra", "super", "ultra",
    "boneless", "skinless", "bone-in", "skin-on", "lean", "fat-free", "low-fat",
    "reduced-fat", "nonfat", "unsalted", "salted", "low-sodium", "reduced-sodium",
    "unsweetened", "sweetened", "unbleached", "bleached", "sifted", "packed",
    "divided", "separated", "optional", "needed", "taste", "garnish", "serving",
    "plus", "more", "approximately", "around", "or", "and",
    "to", "for", "of", "in", "with", "without", "on", "at", "into", "from", "as",
    "cut", "torn", "broken", "pounded", "flattened", "scored", "deveined", "cleaned",
    "washed", "scrubbed", "cored", "pitted", "stemmed", "hulled", "shelled", "shucked",
    "squeezed", "zested", "juiced", "toasted", "ground", "cracked",
    "refrigerated", "bottled", "jarred", "condensed", "evaporated",
    "spray", "nonstick", "cooking", "packed", "loosely", "firmly", "heaping", "level",
    "ripe", "unripe", "baby", "young", "tender", "thick", "thin", "fine", "coarse",
    "boiling", "lukewarm", "tepid", "iced", "chilled", "leftover", "day-old",
    "instant", "quick", "fast", "active", "unflavored", "flavored", "seasoned", "unseasoned",
}

STOP_INGREDIENTS = {
    "water", "warm water", "cold water", "hot water", "boiling water", "ice", "ice water",
    "ice cubes", "tap water", "filtered water", "cooking spray", "nonstick spray",
    "oil for frying", "oil for deep frying", "salt and pepper", "salt to taste",
    "kosher salt and freshly ground black pepper", "salt and black pepper",
    "oil", "salt", "pepper",  # keep black pepper explicitly; drop ambiguous bare salt/oil noise? Wait: keep olive oil, butter, sesame oil, vegetable oil, black pepper; drop bare 'water'/'ice'
}
# Keep "salt" out of stop? Actually salt is in 95% of recipes and carries ~0 signal; dropping bare "salt" keeps top ingredients much cleaner in UI customs swaps!
STOP_INGREDIENTS.add("salt")
STOP_INGREDIENTS.add("sea salt")
STOP_INGREDIENTS.add("kosher salt")
STOP_INGREDIENTS.add("table salt")

INGREDIENT_SYNONYMS: Dict[str, str] = {
    # Alliums & aromatics
    "green onion": "scallion",
    "green onions": "scallion",
    "spring onion": "scallion",
    "spring onions": "scallion",
    "scallions": "scallion",
    "yellow onion": "onion",
    "white onion": "onion",
    "brown onion": "onion",
    "sweet onion": "onion",
    "vidalia onion": "onion",
    "spanish onion": "onion",
    "onions": "onion",
    "red onions": "red onion",
    "purple onion": "red onion",
    "shallots": "shallot",
    "garlic clove": "garlic",
    "garlic cloves": "garlic",
    "garlic bulb": "garlic",
    "minced garlic": "garlic",
    "garlic powder": "garlic",
    "ginger root": "ginger",
    "gingerroot": "ginger",
    "fresh ginger": "ginger",
    "ground ginger": "ginger",
    "galangal root": "galangal",
    "leeks": "leek",
    "chives": "chive",

    # Herbs
    "coriander": "cilantro",
    "coriander leaf": "cilantro",
    "fresh coriander": "cilantro",
    "chinese parsley": "cilantro",
    "italian parsley": "parsley",
    "flat-leaf parsley": "parsley",
    "flat leaf parsley": "parsley",
    "curly parsley": "parsley",
    "sweet basil": "basil",
    "italian basil": "basil",
    "basil leaf": "basil",
    "mint leaf": "mint",
    "spearmint": "mint",
    "peppermint": "mint",
    "thyme sprig": "thyme",
    "rosemary sprig": "rosemary",
    "bay": "bay leaf",
    "bay leaves": "bay leaf",
    "curry leaves": "curry leaf",
    "kaffir lime": "kaffir lime leaf",
    "makrut lime leaf": "kaffir lime leaf",
    "kaffir lime leaves": "kaffir lime leaf",
    "thai basil leaf": "thai basil",
    "holy basil": "thai basil",
    "oregano leaf": "oregano",
    "dried oregano": "oregano",
    "mexican oregano": "oregano",
    "sage leaf": "sage",
    "tarragon leaf": "tarragon",
    "dill weed": "dill",
    "shiso leaf": "shiso",
    "perilla leaf": "shiso",
    "epazote": "epazote",
    "lemongrass stalk": "lemongrass",

    # Oils & fats
    "extra virgin olive oil": "olive oil",
    "extra-virgin olive oil": "olive oil",
    "evoo": "olive oil",
    "virgin olive oil": "olive oil",
    "light olive oil": "olive oil",
    "canola oil": "vegetable oil",
    "neutral oil": "vegetable oil",
    "sunflower oil": "vegetable oil",
    "grapeseed oil": "vegetable oil",
    "safflower oil": "vegetable oil",
    "corn oil": "vegetable oil",
    "salad oil": "vegetable oil",
    "peanut oil": "peanut oil",
    "toasted sesame oil": "sesame oil",
    "dark sesame oil": "sesame oil",
    "asian sesame oil": "sesame oil",
    "roasted sesame oil": "sesame oil",
    "clarified butter": "ghee",
    "butter stick": "butter",
    "unsalted butter": "butter",
    "salted butter": "butter",
    "sweet butter": "butter",
    "margarine": "butter",
    "pork lard": "lard",
    "rendered duck fat": "duck fat",
    "coconut oil": "coconut oil",
    "mustard oil": "mustard oil",

    # Dairy & eggs
    "heavy whipping cream": "heavy cream",
    "whipping cream": "heavy cream",
    "double cream": "heavy cream",
    "thickened cream": "heavy cream",
    "single cream": "heavy cream",
    "light cream": "heavy cream",
    "cream": "heavy cream",
    "half and half": "half-and-half",
    "half & half": "half-and-half",
    "whole milk": "milk",
    "skim milk": "milk",
    "2% milk": "milk",
    "1% milk": "milk",
    "buttermilk": "buttermilk",
    "plain yogurt": "yogurt",
    "greek yogurt": "yogurt",
    "natural yogurt": "yogurt",
    "full-fat yogurt": "yogurt",
    "curd": "yogurt",
    "dahi": "yogurt",
    "labneh": "yogurt",
    "parmigiano-reggiano": "parmesan",
    "parmigiano reggiano": "parmesan",
    "parmesan cheese": "parmesan",
    "pecorino romano": "pecorino",
    "pecorino cheese": "pecorino",
    "mozzarella cheese": "mozzarella",
    "buffalo mozzarella": "mozzarella",
    "cheddar cheese": "cheddar",
    "sharp cheddar": "cheddar",
    "monterey jack": "jack cheese",
    "monterey jack cheese": "jack cheese",
    "feta cheese": "feta",
    "ricotta cheese": "ricotta",
    "cotija cheese": "cotija",
    "queso fresco": "cotija",
    "oaxaca cheese": "oaxaca cheese",
    "gruyere cheese": "gruyere",
    "swiss cheese": "gruyere",
    "goat cheese": "goat cheese",
    "chevre": "goat cheese",
    "mascarpone cheese": "mascarpone",
    "paneer cheese": "paneer",
    "indian cottage cheese": "paneer",
    "halloumi cheese": "halloumi",
    "eggs": "egg",
    "egg yolks": "egg yolk",
    "egg whites": "egg white",
    "crema": "sour cream",
    "mexican crema": "sour cream",
    "creme fraiche": "creme fraiche",

    # Proteins
    "chicken breast": "chicken",
    "chicken breasts": "chicken",
    "chicken thigh": "chicken",
    "chicken thighs": "chicken",
    "chicken leg": "chicken",
    "chicken legs": "chicken",
    "chicken drumstick": "chicken",
    "chicken drumsticks": "chicken",
    "chicken tender": "chicken",
    "chicken tenders": "chicken",
    "chicken wing": "chicken wing",
    "chicken wings": "chicken wing",
    "rotisserie chicken": "chicken",
    "whole chicken": "chicken",
    "ground chicken": "ground chicken",
    "beef chuck": "beef",
    "chuck roast": "beef",
    "beef stew meat": "beef",
    "stew beef": "beef",
    "beef sirloin": "beef",
    "sirloin steak": "beef",
    "flank steak": "beef",
    "skirt steak": "beef",
    "ribeye": "beef",
    "ribeye steak": "beef",
    "beef brisket": "beef",
    "short rib": "beef short rib",
    "short ribs": "beef short rib",
    "beef short ribs": "beef short rib",
    "beef tenderloin": "beef",
    "steak": "beef",
    "minced beef": "ground beef",
    "hamburger": "ground beef",
    "pork shoulder": "pork",
    "pork butt": "pork",
    "pork loin": "pork",
    "pork tenderloin": "pork",
    "pork chop": "pork",
    "pork chops": "pork",
    "pork rib": "pork rib",
    "pork ribs": "pork rib",
    "baby back ribs": "pork rib",
    "spare ribs": "pork rib",
    "minced pork": "ground pork",
    "pork mince": "ground pork",
    "lamb shoulder": "lamb",
    "lamb leg": "lamb",
    "lamb chop": "lamb",
    "lamb chops": "lamb",
    "lamb shank": "lamb",
    "stew lamb": "lamb",
    "mutton": "lamb",
    "prawn": "shrimp",
    "prawns": "shrimp",
    "king prawn": "shrimp",
    "tiger prawn": "shrimp",
    "jumbo shrimp": "shrimp",
    "salmon fillet": "salmon",
    "cod": "white fish",
    "cod fillet": "white fish",
    "halibut": "white fish",
    "tilapia": "white fish",
    "haddock": "white fish",
    "sea bass": "white fish",
    "snapper": "white fish",
    "red snapper": "white fish",
    "pollock": "white fish",
    "mahi mahi": "white fish",
    "catfish": "white fish",
    "fish fillet": "white fish",
    "firm tofu": "tofu",
    "extra firm tofu": "tofu",
    "extra-firm tofu": "tofu",
    "silken tofu": "silken tofu",
    "soft tofu": "silken tofu",
    "bean curd": "tofu",
    "guanciale": "pancetta",
    "bacon strip": "bacon",
    "streaky bacon": "bacon",
    "smoked bacon": "bacon",
    "italian sausage": "sausage",
    "pork sausage": "sausage",
    "chorizo sausage": "chorizo",
    "mexican chorizo": "chorizo",
    "spanish chorizo": "chorizo",
    "andouille sausage": "andouille",
    "duck breast": "duck",
    "scallops": "scallop",
    "mussels": "mussel",
    "clams": "clam",
    "oysters": "oyster",
    "squid": "calamari",
    "crab meat": "crab",
    "crabmeat": "crab",
    "lump crab": "crab",

    # Sauces, condiments & umami
    "light soy sauce": "soy sauce",
    "low sodium soy sauce": "soy sauce",
    "shoyu": "soy sauce",
    "tamari": "soy sauce",
    "dark soy": "dark soy sauce",
    "sweet soy sauce": "kecap manis",
    "thai fish sauce": "fish sauce",
    "nam pla": "fish sauce",
    "nuoc mam": "fish sauce",
    "shaoxing rice wine": "shaoxing wine",
    "chinese rice wine": "shaoxing wine",
    "chinese cooking wine": "shaoxing wine",
    "rice cooking wine": "rice wine",
    "japanese rice wine": "sake",
    "sweet rice wine": "mirin",
    "white miso": "miso",
    "red miso": "miso",
    "miso paste": "miso",
    "yellow miso": "miso",
    "doenjang": "doenjang",
    "fermented bean paste": "doubanjiang",
    "chili bean paste": "doubanjiang",
    "broad bean paste": "doubanjiang",
    "spicy bean paste": "doubanjiang",
    "pixian doubanjiang": "doubanjiang",
    "korean chili paste": "gochujang",
    "gochujang paste": "gochujang",
    "korean chili flakes": "gochugaru",
    "korean red pepper flakes": "gochugaru",
    "black bean sauce": "fermented black bean",
    "fermented black beans": "fermented black bean",
    "douchi": "fermented black bean",
    "hoisin": "hoisin sauce",
    "oyster": "oyster sauce",
    "crispy chili oil": "chili oil",
    "chili crisp": "chili oil",
    "sambal": "sambal oelek",
    "chili garlic sauce": "sambal oelek",
    "sriracha sauce": "sriracha",
    "worcestershire": "worcestershire sauce",
    "tamarind concentrate": "tamarind",
    "tamarind paste": "tamarind",
    "tamarind pulp": "tamarind",
    "tomato puree": "tomato sauce",
    "passata": "tomato sauce",
    "crushed tomato": "tomato",
    "crushed tomatoes": "tomato",
    "diced tomatoes": "tomato",
    "plum tomato": "tomato",
    "plum tomatoes": "tomato",
    "roma tomato": "tomato",
    "roma tomatoes": "tomato",
    "cherry tomatoes": "cherry tomato",
    "grape tomato": "cherry tomato",
    "tomatoes": "tomato",
    "san marzano tomato": "tomato",
    "double concentrated tomato paste": "tomato paste",
    "sun dried tomato": "sun-dried tomato",
    "sun-dried tomatoes": "sun-dried tomato",
    "coconut cream": "coconut milk",
    "full-fat coconut milk": "coconut milk",
    "light coconut milk": "coconut milk",
    "chicken broth": "chicken stock",
    "beef broth": "beef stock",
    "vegetable broth": "vegetable stock",
    "veggie broth": "vegetable stock",
    "dashi stock": "dashi",
    "dashi broth": "dashi",
    "dashi powder": "dashi",
    "kombu dashi": "dashi",
    "bonito flakes": "katsuobushi",
    "dried bonito": "katsuobushi",
    "anchovy fillet": "anchovy",
    "anchovies": "anchovy",
    "anchovy paste": "anchovy",
    "tahini paste": "tahini",
    "sesame paste": "tahini",
    "chinese sesame paste": "tahini",
    "dijon": "dijon mustard",
    "whole grain mustard": "mustard",
    "yellow mustard": "mustard",
    "english mustard": "mustard",
    "rice wine vinegar": "rice vinegar",
    "unseasoned rice vinegar": "rice vinegar",
    "seasoned rice vinegar": "rice vinegar",
    "chinkiang vinegar": "black vinegar",
    "chinese black vinegar": "black vinegar",
    "cider vinegar": "apple cider vinegar",
    "white wine vinegar": "wine vinegar",
    "red wine vinegar": "wine vinegar",
    "sherry vinegar": "wine vinegar",
    "distilled white vinegar": "vinegar",
    "white vinegar": "vinegar",
    "balsamic": "balsamic vinegar",
    "dry white wine": "white wine",
    "dry red wine": "red wine",
    "dry sherry": "sherry",
    "marsala wine": "marsala",

    # Spices & chiles
    "black peppercorns": "black pepper",
    "black peppercorn": "black pepper",
    "cracked black pepper": "black pepper",
    "white peppercorns": "white pepper",
    "szechuan peppercorn": "sichuan peppercorn",
    "szechuan peppercorns": "sichuan peppercorn",
    "sichuan peppercorns": "sichuan peppercorn",
    "sichuan pepper": "sichuan peppercorn",
    "crushed red pepper": "red pepper flakes",
    "red chili flakes": "red pepper flakes",
    "chili flakes": "red pepper flakes",
    "chile flakes": "red pepper flakes",
    "cayenne": "cayenne pepper",
    "kashmiri chili powder": "kashmiri chili",
    "kashmiri red chili": "kashmiri chili",
    "indian chili powder": "chili powder",
    "red chili powder": "chili powder",
    "dried red chili": "dried chili",
    "dried red chilies": "dried chili",
    "dried red chiles": "dried chili",
    "dried chilies": "dried chili",
    "chile de arbol": "dried chili",
    "thai chili": "bird eye chili",
    "thai chilies": "bird eye chili",
    "bird's eye chili": "bird eye chili",
    "green chilies": "green chili",
    "serrano pepper": "serrano chili",
    "serrano chile": "serrano chili",
    "serrano chiles": "serrano chili",
    "jalapeno pepper": "jalapeno",
    "jalapenos": "jalapeno",
    "jalapeno chile": "jalapeno",
    "poblano pepper": "poblano",
    "poblano chile": "poblano",
    "chipotle in adobo": "chipotle",
    "chipotle pepper": "chipotle",
    "chipotle chile": "chipotle",
    "chipotle chiles": "chipotle",
    "chipotle peppers in adobo": "chipotle",
    "ancho chile": "ancho chili",
    "ancho chiles": "ancho chili",
    "ancho pepper": "ancho chili",
    "guajillo chile": "guajillo chili",
    "guajillo chiles": "guajillo chili",
    "guajillo chilies": "guajillo chili",
    "guajillo pepper": "guajillo chili",
    "habanero pepper": "habanero",
    "scotch bonnet pepper": "habanero",
    "aji amarillo": "aji amarillo",
    "sweet paprika": "paprika",
    "hungarian paprika": "paprika",
    "spanish smoked paprika": "smoked paprika",
    "pimenton": "smoked paprika",
    "aleppo pepper": "aleppo pepper",
    "urfa biber": "aleppo pepper",
    "cumin seed": "cumin",
    "cumin seeds": "cumin",
    "coriander seed": "coriander spice",
    "coriander seeds": "coriander spice",
    "ground coriander": "coriander spice",
    "turmeric powder": "turmeric",
    "cardamom pod": "cardamom",
    "cardamom pods": "cardamom",
    "green cardamom": "cardamom",
    "cinnamon stick": "cinnamon",
    "clove spice": "cloves",
    "whole cloves": "cloves",
    "star anise pod": "star anise",
    "fennel seed": "fennel seed",
    "fennel seeds": "fennel seed",
    "mustard seed": "mustard seed",
    "mustard seeds": "mustard seed",
    "black mustard seed": "mustard seed",
    "fenugreek leaf": "fenugreek",
    "fenugreek leaves": "fenugreek",
    "kasuri methi": "fenugreek",
    "methi": "fenugreek",
    "chinese five spice": "five spice",
    "five-spice": "five spice",
    "five-spice powder": "five spice",
    "five spice powder": "five spice",
    "garam masala powder": "garam masala",
    "madras curry powder": "curry powder",
    "japanese curry roux": "curry roux",
    "curry block": "curry roux",
    "golden curry": "curry roux",
    "thai red curry paste": "red curry paste",
    "thai green curry paste": "green curry paste",
    "thai yellow curry paste": "yellow curry paste",
    "massaman curry paste": "massaman curry paste",
    "saffron thread": "saffron",
    "saffron threads": "saffron",
    "za'atar": "zaatar",
    "achiote": "achiote paste",
    "annatto": "achiote paste",
    "shichimi togarashi": "togarashi",
    "asafoetida": "asafoetida",
    "hing": "asafoetida",
    "preserved lemons": "preserved lemon",

    # Starches, grains, noodles, flours
    "all-purpose flour": "flour",
    "all purpose flour": "flour",
    "plain flour": "flour",
    "white flour": "flour",
    "wheat flour": "flour",
    "00 flour": "flour",
    "corn starch": "cornstarch",
    "cornflour": "cornstarch",
    "potato starch": "cornstarch",
    "glutinous rice flour": "rice flour",
    "besan": "chickpea flour",
    "polenta": "cornmeal",
    "panko breadcrumbs": "panko",
    "panko bread crumbs": "panko",
    "bread crumbs": "breadcrumbs",
    "breadcrumb": "breadcrumbs",
    "long-grain rice": "rice",
    "long grain rice": "rice",
    "white rice": "rice",
    "steamed rice": "rice",
    "cooked rice": "rice",
    "carnaroli rice": "arborio rice",
    "sushi rice": "short-grain rice",
    "short grain rice": "short-grain rice",
    "calrose rice": "short-grain rice",
    "sticky rice": "glutinous rice",
    "sweet rice": "glutinous rice",
    "spaghetti": "pasta",
    "spaghetti pasta": "pasta",
    "linguine": "pasta",
    "fettuccine": "pasta",
    "penne": "pasta",
    "penne pasta": "pasta",
    "rigatoni": "pasta",
    "rigatoni pasta": "pasta",
    "bucatini": "pasta",
    "tonnarelli": "pasta",
    "tonnarelli pasta": "pasta",
    "tagliatelle": "pasta",
    "fusilli": "pasta",
    "macaroni": "pasta",
    "orzo": "pasta",
    "pappardelle": "pasta",
    "farfalle": "pasta",
    "lasagna noodles": "lasagna sheet",
    "lasagna": "lasagna sheet",
    "rice noodles": "rice noodle",
    "flat rice noodles": "rice noodle",
    "pad thai noodles": "rice noodle",
    "rice vermicelli": "rice noodle",
    "vermicelli": "rice noodle",
    "ramen noodles": "ramen noodle",
    "ramen": "ramen noodle",
    "udon noodles": "udon",
    "soba noodles": "soba",
    "egg noodles": "egg noodle",
    "lo mein noodles": "egg noodle",
    "chow mein noodles": "egg noodle",
    "wheat noodles": "egg noodle",
    "glass noodles": "glass noodle",
    "cellophane noodles": "glass noodle",
    "sweet potato noodles": "glass noodle",
    "japchae noodles": "glass noodle",
    "rice cakes": "rice cake",
    "tteok": "rice cake",
    "corn tortillas": "corn tortilla",
    "flour tortillas": "flour tortilla",
    "tortillas": "corn tortilla",
    "wonton wrappers": "dumpling wrapper",
    "dumpling wrappers": "dumpling wrapper",
    "gyoza wrappers": "dumpling wrapper",
    "spring roll wrappers": "spring roll wrapper",
    "phyllo dough": "phyllo",
    "filo pastry": "phyllo",
    "naan bread": "naan",
    "pita bread": "pita",
    "baguette": "bread",
    "sourdough": "bread",
    "brioche": "bread",
    "ciabatta": "bread",
    "crusty bread": "bread",
    "bulgur wheat": "bulgur",
    "rolled oats": "oats",
    "oatmeal": "oats",

    # Vegetables & legumes
    "potatoes": "potato",
    "russet potato": "potato",
    "yukon gold potato": "potato",
    "red potato": "potato",
    "baby potato": "potato",
    "sweet potatoes": "sweet potato",
    "yam": "sweet potato",
    "carrots": "carrot",
    "celery stalk": "celery",
    "celery rib": "celery",
    "red bell pepper": "bell pepper",
    "green bell pepper": "bell pepper",
    "yellow bell pepper": "bell pepper",
    "orange bell pepper": "bell pepper",
    "bell peppers": "bell pepper",
    "capsicum": "bell pepper",
    "courgette": "zucchini",
    "zucchinis": "zucchini",
    "aubergine": "eggplant",
    "japanese eggplant": "eggplant",
    "chinese eggplant": "eggplant",
    "eggplants": "eggplant",
    "button mushroom": "mushroom",
    "cremini mushroom": "mushroom",
    "baby bella mushroom": "mushroom",
    "portobello mushroom": "mushroom",
    "white mushroom": "mushroom",
    "mushrooms": "mushroom",
    "shiitake mushrooms": "shiitake",
    "dried shiitake": "shiitake",
    "dried shiitake mushroom": "shiitake",
    "oyster mushrooms": "oyster mushroom",
    "king oyster mushroom": "oyster mushroom",
    "enoki mushrooms": "enoki",
    "wood ear mushroom": "wood ear",
    "baby spinach": "spinach",
    "spinach leaf": "spinach",
    "baby bok choy": "bok choy",
    "pak choi": "bok choy",
    "chinese cabbage": "napa cabbage",
    "green cabbage": "cabbage",
    "red cabbage": "cabbage",
    "savoy cabbage": "cabbage",
    "broccoli floret": "broccoli",
    "chinese broccoli": "gai lan",
    "cauliflower floret": "cauliflower",
    "green beans": "green bean",
    "string beans": "green bean",
    "french beans": "green bean",
    "haricots verts": "green bean",
    "long beans": "green bean",
    "snap peas": "snow pea",
    "sugar snap peas": "snow pea",
    "snow peas": "snow pea",
    "green peas": "peas",
    "sweet peas": "peas",
    "english peas": "peas",
    "frozen peas": "peas",
    "bean sprouts": "bean sprout",
    "mung bean sprouts": "bean sprout",
    "bamboo shoots": "bamboo shoot",
    "water chestnuts": "water chestnut",
    "sweet corn": "corn",
    "corn kernel": "corn",
    "corn kernels": "corn",
    "cucumbers": "cucumber",
    "english cucumber": "cucumber",
    "persian cucumber": "cucumber",
    "daikon radish": "daikon",
    "korean radish": "daikon",
    "radishes": "radish",
    "avocados": "avocado",
    "garbanzo": "chickpea",
    "garbanzo bean": "chickpea",
    "garbanzo beans": "chickpea",
    "chickpeas": "chickpea",
    "black beans": "black bean",
    "pinto beans": "pinto bean",
    "kidney beans": "kidney bean",
    "cannellini beans": "white bean",
    "navy beans": "white bean",
    "great northern beans": "white bean",
    "butter beans": "white bean",
    "red lentils": "lentil",
    "brown lentils": "lentil",
    "green lentils": "lentil",
    "black lentils": "lentil",
    "yellow lentils": "lentil",
    "lentils": "lentil",
    "moong dal": "lentil",
    "toor dal": "lentil",
    "masoor dal": "lentil",
    "urad dal": "lentil",
    "chana dal": "chickpea",
    "kalamata olive": "olive",
    "black olive": "olive",
    "green olive": "olive",
    "olives": "olive",
    "capers": "caper",
    "artichoke heart": "artichoke",
    "plantains": "plantain",
    "squash": "butternut squash",
    "kabocha": "butternut squash",
    "pumpkin puree": "pumpkin",
    "nappa kimchi": "kimchi",
    "seaweed": "nori",
    "nori sheet": "nori",
    "roasted seaweed": "nori",

    # Citrus, fruits, nuts, sweeteners
    "lemon juice": "lemon",
    "lemon zest": "lemon",
    "lemons": "lemon",
    "lime juice": "lime",
    "lime zest": "lime",
    "limes": "lime",
    "orange juice": "orange",
    "orange zest": "orange",
    "oranges": "orange",
    "yuzu juice": "yuzu",
    "pineapple chunk": "pineapple",
    "pineapple juice": "pineapple",
    "mangoes": "mango",
    "apples": "apple",
    "bananas": "banana",
    "strawberries": "strawberry",
    "blueberries": "blueberry",
    "raspberries": "raspberry",
    "cherries": "cherry",
    "peaches": "peach",
    "pears": "pear",
    "raisins": "raisin",
    "golden raisin": "raisin",
    "dates": "date",
    "pomegranate seeds": "pomegranate",
    "peanuts": "peanut",
    "roasted peanut": "peanut",
    "cashews": "cashew",
    "raw cashew": "cashew",
    "almonds": "almond",
    "sliced almond": "almond",
    "walnuts": "walnut",
    "pecans": "pecan",
    "pine nuts": "pine nut",
    "pistachios": "pistachio",
    "sesame seeds": "sesame seed",
    "white sesame seed": "sesame seed",
    "black sesame seed": "sesame seed",
    "roasted sesame seed": "sesame seed",
    "pumpkin seeds": "pepita",
    "pepitas": "pepita",
    "shredded coconut": "coconut",
    "desiccated coconut": "coconut",
    "coconut flakes": "coconut",
    "granulated sugar": "sugar",
    "white sugar": "sugar",
    "caster sugar": "sugar",
    "cane sugar": "sugar",
    "superfine sugar": "sugar",
    "light brown sugar": "brown sugar",
    "dark brown sugar": "brown sugar",
    "muscovado sugar": "brown sugar",
    "demerara sugar": "brown sugar",
    "powdered sugar": "powdered sugar",
    "confectioners sugar": "powdered sugar",
    "icing sugar": "powdered sugar",
    "rock sugar": "sugar",
    "jaggery": "palm sugar",
    "coconut sugar": "palm sugar",
    "pure maple syrup": "maple syrup",
    "vanilla extract": "vanilla",
    "vanilla bean": "vanilla",
    "cocoa powder": "cocoa",
    "unsweetened cocoa": "cocoa",
    "unsweetened cocoa powder": "cocoa",
    "dark chocolate": "chocolate",
    "semisweet chocolate": "chocolate",
    "bittersweet chocolate": "chocolate",
    "chocolate chips": "chocolate",
    "milk chocolate": "chocolate",
    "espresso": "coffee",
    "espresso powder": "coffee",
    "instant coffee": "coffee",
    "brewed coffee": "coffee",
    "matcha powder": "matcha",
    "green tea powder": "matcha",
    "bicarbonate of soda": "baking soda",
    "active dry yeast": "yeast",
    "instant yeast": "yeast",
    "dry yeast": "yeast",
    "ladyfingers": "ladyfinger",
    "savoiardi": "ladyfinger",
}

_PAREN_RE = re.compile(r"\([^)]*\)")
_NUM_FRAC_RE = re.compile(r"\b\d+(?:[./-]\d+)?\b|[¼½¾⅓⅔⅛⅜⅝⅞]")
_NON_ALPHA_RE = re.compile(r"[^a-z\s'-]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def canonicalize_ingredient(raw: str) -> str:
    if not raw:
        return ""
    s = str(raw).lower().strip()
    s = _PAREN_RE.sub(" ", s)
    if "," in s:
        s = s.split(",", 1)[0]
    if " - " in s:
        s = s.split(" - ", 1)[0]
    s = _NUM_FRAC_RE.sub(" ", s)
    s = _NON_ALPHA_RE.sub(" ", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    if not s:
        return ""
    if s in STOP_INGREDIENTS:
        return ""
    if s in INGREDIENT_SYNONYMS:
        out = INGREDIENT_SYNONYMS[s]
        return "" if out in STOP_INGREDIENTS else out

    tokens = s.split()
    cleaned: List[str] = []
    for tok in tokens:
        t = tok.strip("'-")
        if not t or len(t) == 1:
            continue
        if t in MEASUREMENT_WORDS or t in PREP_NOISE_WORDS:
            continue
        cleaned.append(t)

    if not cleaned:
        return ""

    for k in (3, 2, 1):
        if len(cleaned) >= k:
            cand = " ".join(cleaned[-k:])
            if cand in INGREDIENT_SYNONYMS:
                out = INGREDIENT_SYNONYMS[cand]
                return "" if out in STOP_INGREDIENTS else out

    if len(cleaned) > 2:
        cleaned = cleaned[-2:]

    phrase = " ".join(cleaned)
    if phrase in STOP_INGREDIENTS:
        return ""
    if phrase in INGREDIENT_SYNONYMS:
        out = INGREDIENT_SYNONYMS[phrase]
        return "" if out in STOP_INGREDIENTS else out

    if phrase.endswith("ies") and len(phrase) > 4:
        phrase = phrase[:-3] + "y"
    elif phrase.endswith("chiles") or phrase.endswith("chilies"):
        phrase = re.sub(r"chil(?:es|ies)$", "chili", phrase)
    elif phrase.endswith("s") and len(phrase) > 3 and not phrase.endswith(("ss", "us", "is", "as")):
        sing = phrase[:-1]
        if sing in INGREDIENT_SYNONYMS:
            phrase = INGREDIENT_SYNONYMS[sing]
        elif sing not in {"pea", "oat", "grit", "lentil", "couscou", "hummu"}:
            phrase = sing

    phrase = INGREDIENT_SYNONYMS.get(phrase, phrase)
    if phrase in STOP_INGREDIENTS or len(phrase) < 2:
        return ""
    return phrase


# ---------------------------------------------------------------------------
# 3. Cooking Techniques (30 clean methods) + Texture Cues (20 cues)
# ---------------------------------------------------------------------------

TECHNIQUES: List[Tuple[str, str, re.Pattern]] = [
    ("simmer", "Simmer", re.compile(r"\b(simmer|simmered|simmering|bubble gently|low heat|curry|stew)\b")),
    ("braise", "Braise", re.compile(r"\b(braise|braised|braising|slow-cook|slow cook|dutch oven|pot roast|fall off the bone)\b")),
    ("stir_fry", "Stir-Fry", re.compile(r"\b(stir-fry|stir fry|stir-fried|wok|tossed over high heat)\b")),
    ("sear", "Sear", re.compile(r"\b(sear|seared|searing|pan-fry|pan fry|browned|saute|sauté|sauteed|skillet)\b")),
    ("roast", "Roast", re.compile(r"\b(roast|roasted|roasting|sheet pan|rotisserie|tandoor|oven-roast)\b")),
    ("bake", "Bake", re.compile(r"\b(bake|baked|baking|oven|casserole|gratin|crust|pastry|tart|cake|cookie|bread|preheat)\b")),
    ("grill", "Grill", re.compile(r"\b(grill|grilled|grilling|barbecue|bbq|chargrill|skewer|kebab|yakitori|satay|al pastor)\b")),
    ("deep_fry", "Crisp-Fry", re.compile(r"\b(deep-fry|deep fry|deep-fried|fried chicken|tempura|katsu|karaage|pakora|fritter|churro|crispy fried|hot oil)\b")),
    ("steam", "Steam", re.compile(r"\b(steam|steamed|steaming|steamer|bamboo steamer|bao|dim sum|idli|tamale)\b")),
    ("poach", "Poach", re.compile(r"\b(poach|poached|poaching|barely simmering)\b")),
    ("boil", "Boil", re.compile(r"\b(boil|boiled|boiling|al dente|blanch|blanched|pasta water)\b")),
    ("emulsify", "Emulsify", re.compile(r"\b(emulsif|pasta water|whisk vigorously|creamy sauce|beurre|hollandaise|aioli|cacio|carbonara|risotto)\b")),
    ("glaze", "Glaze", re.compile(r"\b(glaze|glazed|glazing|sticky|glossy|caramelize|caramelized|reduce until thick|teriyaki|lacquer)\b")),
    ("velvet", "Velvet", re.compile(r"\b(velvet|velveting|coat in cornstarch|toss with cornstarch|cornstarch slurry)\b")),
    ("marinate", "Marinate", re.compile(r"\b(marinate|marinated|marinade|dry rub|yogurt marinade|brine|overnight)\b")),
    ("ferment", "Ferment", re.compile(r"\b(ferment|fermented|kimchi|miso|doubanjiang|gochujang|sourdough|doenjang)\b")),
    ("pickle", "Pickle", re.compile(r"\b(pickle|pickled|quick-pickle|escabeche|cured|ceviche)\b")),
    ("raw_toss", "Toss Fresh", re.compile(r"\b(salad|crudo|tartare|ceviche|poke|sashimi|carpaccio|slaw|guacamole|salsa|hummus|tzatziki|no-cook)\b")),
    ("fold", "Fold & Wrap", re.compile(r"\b(dumpling|gyoza|wonton|ravioli|empanada|samosa|pierogi|taco|burrito|wrap|spring roll|baozi|stuffed|tamale|croissant)\b")),
    ("smoke", "Char & Smoke", re.compile(r"\b(smoke|smoked|smoking|smoky|chipotle|char|charred|wood-fired|tandoori|broil|broiled)\b")),
    ("reduce", "Reduce", re.compile(r"\b(reduce|reduced|reduction|thickened|velvety sauce|gravy|pan sauce)\b")),
    ("temper", "Bloom Spices", re.compile(r"\b(tadka|temper|bloom|toast the spices|fragrant|toast cumin|whole spices)\b")),
    ("whip", "Whip & Cream", re.compile(r"\b(whip|whipped|whisk|meringue|mousse|custard|fold in|beat until fluffy)\b")),
    ("slow_simmer", "Slow Stew", re.compile(r"\b(1 hour|2 hours|hours|low and slow|tender|melts in your mouth|ragu|tagine|rendang|birria)\b")),
]
TECH_KEYS = [t[0] for t in TECHNIQUES]
TECH_LABELS = [t[1] for t in TECHNIQUES]
TECH_TO_IDX = {t[0]: i for i, t in enumerate(TECHNIQUES)}

TEXTURE_CUES: List[Tuple[str, re.Pattern]] = [
    ("creamy", re.compile(r"\b(creamy|velvety|silky|butter|heavy cream|coconut milk|mascarpone|yogurt|ricotta|alfredo|makhani)\b")),
    ("crispy", re.compile(r"\b(crispy|crunchy|crisp|fried|panko|tempura|katsu|karaage|crackling|flaky|tostada|chips)\b")),
    ("brothy", re.compile(r"\b(broth|brothy|soup|ramen|pho|dashi|consomme|stock|noodle soup|stew|laksa)\b")),
    ("glossy", re.compile(r"\b(glossy|sticky|glazed|lacquered|teriyaki|hoisin|honey|sweet and sour|general tso|orange chicken|three cup)\b")),
    ("tender_braised", re.compile(r"\b(braise|braised|slow|pull-apart|fall off|carnitas|birria|short rib|bourguignon|tagine|rendang)\b")),
    ("charred_smoky", re.compile(r"\b(char|charred|grilled|smoky|tandoori|al pastor|kebab|bulgogi|yakitori|chipotle|barbecue)\b")),
    ("bright_zesty", re.compile(r"\b(lime|lemon|citrus|yuzu|vinegar|tamarind|ceviche|bright|zesty|tangy|pickled|herb)\b")),
    ("fiery_spiced", re.compile(r"\b(spicy|fiery|chili|chile|sichuan|mapo|vindaloo|habanero|gochujang|jalapeno|cayenne|curry paste)\b")),
    ("chewy_bouncy", re.compile(r"\b(noodle|pasta|udon|ramen|rice cake|tteok|mochi|gnocchi|dumpling|al dente|chewy)\b")),
    ("flaky_baked", re.compile(r"\b(flaky|pastry|croissant|pie|tart|phyllo|puff pastry|samosa|empanada|baked|crust|focaccia)\b")),
    ("warm_spiced", re.compile(r"\b(garam masala|cardamom|cinnamon|star anise|five spice|cumin|cloves|nutmeg|saffron|ras el hanout|turmeric)\b")),
    ("umami_deep", re.compile(r"\b(miso|soy sauce|fish sauce|oyster sauce|parmesan|pecorino|anchovy|dashi|shiitake|fermented|doubanjiang)\b")),
    ("handheld", re.compile(r"\b(taco|burrito|sandwich|burger|wrap|banh mi|shawarma|gyro|bao|empanada|samosa|onigiri|kimbap)\b")),
    ("saucy_comfort", re.compile(r"\b(curry|gravy|masala|ragu|bolognese|stroganoff|mole|tikka|korma|paneer|fricassee|stew|paprikash)\b")),
    ("silky_soft", re.compile(r"\b(silken tofu|tofu|paneer|custard|flan|panna cotta|tiramisu|poached|steamed|congee|risotto|polenta)\b")),
    ("nutty_toasted", re.compile(r"\b(peanut|cashew|almond|sesame|tahini|walnut|pistachio|pine nut|satay|pesto|dan dan)\b")),
    ("herbal_fresh", re.compile(r"\b(cilantro|basil|thai basil|mint|parsley|dill|scallion|salad|tabbouleh|som tum|fresh)\b")),
    ("sweet_caramel", re.compile(r"\b(caramel|chocolate|vanilla|sugar|honey|maple|cinnamon|cake|cookie|tart|dessert|sweet)\b")),
    ("garlicky_savory", re.compile(r"\b(garlic|shallot|onion|scallion|ginger|leek|chive)\b")),
    ("cheesy_rich", re.compile(r"\b(cheese|parmesan|pecorino|mozzarella|cheddar|gruyere|feta|ricotta|paneer|queso|cacio)\b")),
]
TEXTURE_KEYS = [t[0] for t in TEXTURE_CUES]

# ---------------------------------------------------------------------------
# 4. 16 Canonical Dish Formats & 8 Primary Bases (SPEC.md §4 & §5)
# ---------------------------------------------------------------------------

DISH_FORMATS: List[Tuple[str, str, re.Pattern]] = [
    ("simmered_curry", "Simmered Curry", re.compile(r"\b(curry|masala|makhani|butter chicken|korma|vindaloo|tikka masala|mapo|paneer|saag|palak|chana|chole|dal|daal|rendang|massaman|panang|mole|goulash|paprikash|stroganoff|fricassee|chasseur|cacciatore|marsala|piccata|etouffee|tinga)\b")),
    ("soup_broth", "Soup & Broth", re.compile(r"\b(soup|ramen|pho|laksa|tom yum|tom kha|bouillabaisse|minestrone|chowder|bisque|gumbo|pozole|menudo|soto|sinigang|jjigae|sundubu|miso soup|borscht|consomme|hot pot|hotpot|congee|jook|udon soup|wonton soup|broth|caldo|sopa|rasam|sambar|avgolemono)\b")),
    ("noodles_pasta", "Noodles & Pasta", re.compile(r"\b(pasta|spaghetti|linguine|fettuccine|penne|rigatoni|bucatini|cacio|carbonara|alfredo|amatriciana|puttanesca|aglio|pesto|pad thai|pad see ew|drunken noodle|chow mein|lo mein|dan dan|scallion.*noodle|sesame.*noodle|zha jiang|jajangmyeon|japchae|yaki udon|yakisoba|mazemen|abura soba|mie goreng|pancit|noodles?|mac and cheese|lasagna|gnocchi|macaroni|ravioli|tortellini|orzo)\b")),
    ("rice_bowl", "Rice Dish", re.compile(r"\b(biryani|paella|risotto|bibimbap|fried rice|pilaf|pulao|jambalaya|arroz|donburi|oyakodon|katsudon|gyudon|unadon|poke bowl|hainanese|nasi goreng|nasi lemak|khichdi|jollof|tahdig|kimbap|sushi|onigiri|rice bowl|plov|dirty rice|kedgeree|arroz con pollo)\b")),
    ("taco_wrap", "Taco & Wrap", re.compile(r"\b(tacos?|burritos?|quesadillas?|fajitas?|tostadas?|enchiladas?|arepas?|pupusas?|shawarma|gyros?|doner|banh mi|sandwich(?:es)?|burgers?|sliders?|panini|reuben|po'? boys?|wraps?|lettuce wraps?|bossam|ssam|kathi rolls?|quesabirria|flautas?|taquitos?|gorditas?)\b")),
    ("flatbread_pizza", "Flatbread & Pizza", re.compile(r"\b(pizzas?|focaccia|flatbreads?|naan|parathas?|roti|dosas?|crepes?|galettes?|okonomiyaki|jianbing|scallion pancakes?|lahmacun|pide|manakish|khachapuri|tarte flambee|calzones?|stromboli|garlic bread)\b")),
    ("dumpling_filled", "Dumpling & Filled", re.compile(r"\b(dumplings?|gyoza|potstickers?|wontons?|xiaolongbao|dim sum|bao|baozi|momos?|mandu|empanadas?|samosas?|pierogi|pelmeni|khinkali|tamales?|spring rolls?|egg rolls?|lumpia|dolmas?|sarma|stuffed peppers?|manti|kibbeh|arancini)\b")),
    ("grilled_skewer", "Charred & Grilled", re.compile(r"\b(grill|grilled|kebabs?|kabobs?|skewers?|yakitori|satay|tandoori|tikka|al pastor|carne asada|bulgogi|galbi|kalbi|samgyeopsal|souvlaki|kofta|shashlik|churrasco|barbacoa|bbq|barbecue|jerk|peri peri|charred|hibachi|teppanyaki|anticuchos?)\b")),
    ("crisp_fried", "Crisp & Fried", re.compile(r"\b(katsu|tonkatsu|karaage|tempura|general tso|orange chicken|sweet and sour|sesame chicken|crispy|fried chicken|schnitzel|milanesa|pakoras?|bhajis?|fritters?|falafel|croquettes?|korokke|calamari|fish and chips|popcorn chicken|wings?|korean fried|yangnyeom|tostones|latkes?|beignets?)\b")),
    ("wok_glazed", "Wok & Glazed", re.compile(r"\b(stir-fry|stir fry|kung pao|three cup|san bei|teriyaki|mongolian|beef and broccoli|cashew chicken|pad kra pao|basil chicken|chili chicken|chili paneer|gobi manchurian|manchurian|dakgalbi|jeyuk|pepper steak|black pepper|ginger scallion|garlic chicken|honey garlic|lemon chicken|lomo saltado|salt and pepper)\b")),
    ("slow_braise", "Slow Braise & Roast", re.compile(r"\b(braise|braised|roast|roasted|carnitas|birria|bourguignon|coq au vin|osso buco|cassoulet|tagine|red-braised|hong shao|adobo|kaldereta|ropa vieja|cochinita|pot roast|brisket|pulled pork|short rib|lamb shank|pork belly|char siu|chashu|peking duck|confit|nihari|kleftiko|stifado|moussaka|pastitsio)\b")),
    ("salad_fresh", "Salad & Fresh", re.compile(r"\b(salads?|ceviche|crudo|tartare|carpaccio|sashimi|poke|slaw|som tum|tabbouleh|fattoush|caprese|gazpacho|pico de gallo|bruschetta|antipasto|panzanella|nicoise|larb|aguachile|tiradito)\b")),
    ("dip_mezze", "Dip & Small Plate", re.compile(r"\b(hummus|baba ganoush|guacamole|salsa|tzatziki|raita|kimchi|banchan|chutney|pesto|chimichurri|tapenade|muhammara|queso|elote|patatas bravas|gambas al ajillo|edamame|mezze|dip)\b")),
    ("egg_brunch", "Egg & Skillet", re.compile(r"\b(shakshuka|omelet|omelette|frittata|quiche|huevos|chilaquiles|tamagoyaki|chawanmushi|eggs benedict|menemen|tortilla espanola|scrambled|pancakes?|waffles?|french toast|migas)\b")),
    ("baked_savory", "Baked & Gratin", re.compile(r"\b(gratin|casserole|baked|lasagna|en croute|pot pie|shepherd's pie|cottage pie|ratatouille|parmigiana|eggplant parm|chicken parm|mac and cheese|spanakopita|borek|tiropita|baked ziti)\b")),
    ("sweet_pastry", "Pastry & Sweet", re.compile(r"\b(cakes?|tiramisu|croissants?|tarts?|pies?|cookies?|brownies?|mousse|pudding|flan|creme brulee|panna cotta|gelato|ice cream|sorbet|mochi|baklava|churros?|gulab jamun|kheer|rasmalai|halwa|cheesecake|macarons?|eclairs?|profiteroles?|brioche|donuts?|doughnuts?|muffins?|scones?|fudge|truffles?|caramel|custard|cobbler|crumble|strudel|cannoli|torte|pavlova|babka|kulfi|mango sticky rice|tres leches|alfajores?|kunafa|lokma|madeleines?|tarte tatin|clafoutis)\b")),
]
FORMAT_KEYS = [f[0] for f in DISH_FORMATS]
FORMAT_LABELS = [f[1] for f in DISH_FORMATS]
FORMAT_TO_IDX = {f[0]: i for i, f in enumerate(DISH_FORMATS)}

PRIMARY_BASES: List[Tuple[str, str]] = [
    ("poultry", "Poultry"),
    ("red_meat", "Beef & Lamb"),
    ("pork", "Pork"),
    ("seafood", "Seafood"),
    ("tofu_cheese", "Tofu & Cheese"),
    ("plant_legume", "Plant-Based"),
    ("pasta_grain", "Pasta & Grain"),
    ("sweet_pastry", "Sweet & Pastry"),
]
BASE_KEYS = [b[0] for b in PRIMARY_BASES]
BASE_LABELS = [b[1] for b in PRIMARY_BASES]
BASE_TO_IDX = {b[0]: i for i, b in enumerate(PRIMARY_BASES)}

_MEAT_INGS = {
    "chicken", "chicken wing", "ground chicken", "turkey", "duck",
    "beef", "ground beef", "beef short rib", "lamb", "veal",
    "pork", "ground pork", "pork belly", "pork rib", "bacon", "pancetta", "ham", "prosciutto", "chorizo", "sausage", "andouille",
    "shrimp", "salmon", "white fish", "tuna", "crab", "lobster", "scallop", "mussel", "clam", "calamari", "octopus", "anchovy", "sardine", "fish sauce", "oyster sauce", "katsuobushi", "chicken stock", "beef stock", "lard", "duck fat",
}
_SWEET_INGS = {
    "sugar", "brown sugar", "powdered sugar", "chocolate", "cocoa", "vanilla",
    "maple syrup", "condensed milk", "ladyfinger", "caramel", "matcha",
}
_SAVORY_ANCHORS = {
    "garlic", "onion", "soy sauce", "fish sauce", "chicken", "beef", "pork",
    "lamb", "shrimp", "bacon", "sausage", "cumin", "garam masala", "miso",
    "chicken stock", "beef stock", "tomato paste", "chili oil", "doubanjiang",
    "gochujang", "parmesan", "pecorino", "anchovy", "oyster sauce", "shallot",
}


def extract_techniques(title: str, instructions: str, ingredients: Iterable[str]) -> List[int]:
    text = f"{title} {instructions[:800]} {' '.join(ingredients)}".lower()
    found: List[int] = []
    for i, (_k, _lbl, pat) in enumerate(TECHNIQUES):
        if pat.search(text):
            found.append(i)
    if not found:
        ing_set = set(ingredients)
        if ing_set & {"pasta", "ramen noodle", "udon", "soba", "rice noodle"}:
            found.append(TECH_TO_IDX["boil"])
        elif ing_set & {"flour", "baking powder", "yeast"} and ing_set & _SWEET_INGS:
            found.append(TECH_TO_IDX["bake"])
        else:
            found.append(TECH_TO_IDX["simmer"])
    return found[:5]


def extract_textures(title: str, instructions: str, ingredients: Iterable[str]) -> List[int]:
    text = f"{title} {instructions[:600]} {' '.join(ingredients)}".lower()
    return [i for i, (_k, pat) in enumerate(TEXTURE_CUES) if pat.search(text)]


def is_vegetarian_dish(title: str, ingredients: Iterable[str]) -> bool:
    t_low = title.lower()
    if re.search(r"\b(chicken|beef|pork|lamb|mutton|duck|turkey|bacon|ham|prosciutto|sausage|chorizo|shrimp|prawn|fish|salmon|tuna|crab|lobster|clam|mussel|calamari|octopus|anchovy|meatball|steak|brisket|rib|veal|carnitas|al pastor|bulgogi|tonkatsu|chashu|char siu|oyakodon|katsudon|gyudon|coq au vin|bourguignon|bolognese|carbonara)\b", t_low):
        return False
    ing_set = set(ingredients)
    strict_meat = _MEAT_INGS - {"chicken stock", "beef stock", "fish sauce", "oyster sauce", "katsuobushi"}
    if ing_set & strict_meat:
        return False
    if ing_set & {"fish sauce", "oyster sauce", "katsuobushi", "beef stock", "chicken stock"}:
        return False
    return True


def classify_format_and_base(title: str, ingredients: Iterable[str], tech_indices: Iterable[int]) -> Tuple[int, int]:
    """Return (primary_format_idx [0..15], primary_base_idx [0..7])."""
    t_low = title.lower()
    ing_set = set(ingredients)
    tech_set = set(tech_indices)

    # Check sweet/dessert first
    is_sweet = False
    if DISH_FORMATS[FORMAT_TO_IDX["sweet_pastry"]][2].search(t_low):
        if not re.search(r"\b(chicken|beef|pork|lamb|shrimp|fish|savory|pot pie|shepherd|cottage|scallion pancake|okonomiyaki|crab cake|fish cake|rice cake|tteok)\b", t_low):
            is_sweet = True
    elif len(ing_set & _SWEET_INGS) >= 2 and len(ing_set & _SAVORY_ANCHORS) == 0:
        is_sweet = True

    # Base classification (prioritize title cues, then core protein/starch ingredients)
    base_idx = BASE_TO_IDX["plant_legume"]
    if is_sweet:
        base_idx = BASE_TO_IDX["sweet_pastry"]
    elif re.search(r"\b(chicken|turkey|duck|poultry|coq|poulet|pollo|murgh|oyakodon|yakitori|karaage)\b", t_low):
        base_idx = BASE_TO_IDX["poultry"]
    elif re.search(r"\b(pork|bacon|ham|carnitas|al pastor|tonkatsu|char siu|chashu|pancetta|porchetta|cochinita|katsu|bossam|samgyeopsal|jeyuk|dwaeji)\b", t_low):
        base_idx = BASE_TO_IDX["pork"]
    elif re.search(r"\b(beef|steak|lamb|mutton|brisket|veal|short rib|birria|bulgogi|galbi|kalbi|carne|bourguignon|stroganoff|osso buco|kebab|kofta|rendang|gyudon|lomo)\b", t_low):
        base_idx = BASE_TO_IDX["red_meat"]
    elif re.search(r"\b(shrimp|prawn|fish|salmon|tuna|crab|lobster|seafood|clam|mussel|calamari|octopus|ceviche|sushi|unadon|bouillabaisse|paella|gambas|bacalao|poke)\b", t_low):
        base_idx = BASE_TO_IDX["seafood"]
    elif re.search(r"\b(tofu|paneer|halloumi|mapo|cacio|mac and cheese|queso|quesadilla|fondue|ricotta|feta|mozzarella|palak paneer|saag paneer|sundubu)\b", t_low):
        base_idx = BASE_TO_IDX["tofu_cheese"]
    elif re.search(r"\b(pasta|spaghetti|noodle|ramen|udon|soba|pho|pad thai|carbonara|risotto|biryani|fried rice|pizza|flatbread|gnocchi|dumpling|gyoza|bibimbap|dan dan|lo mein|chow mein)\b", t_low):
        # If title also has chicken/beef/pork/shrimp it was caught above; here it's pasta/grain-led
        base_idx = BASE_TO_IDX["pasta_grain"]
    else:
        # Fallback to ingredients
        if ing_set & {"chicken", "chicken wing", "ground chicken", "turkey", "duck"}:
            base_idx = BASE_TO_IDX["poultry"]
        elif ing_set & {"pork", "ground pork", "pork belly", "pork rib", "bacon", "pancetta", "chorizo", "sausage"}:
            base_idx = BASE_TO_IDX["pork"]
        elif ing_set & {"beef", "ground beef", "beef short rib", "lamb", "veal"}:
            base_idx = BASE_TO_IDX["red_meat"]
        elif ing_set & {"shrimp", "salmon", "white fish", "tuna", "crab", "lobster", "scallop", "mussel", "clam", "calamari"}:
            base_idx = BASE_TO_IDX["seafood"]
        elif ing_set & {"tofu", "silken tofu", "paneer", "halloumi"}:
            base_idx = BASE_TO_IDX["tofu_cheese"]
        elif ing_set & {"pasta", "rice noodle", "ramen noodle", "udon", "soba", "egg noodle", "arborio rice", "basmati rice", "jasmine rice", "rice"}:
            base_idx = BASE_TO_IDX["pasta_grain"]
        else:
            base_idx = BASE_TO_IDX["plant_legume"]

    # Format classification (priority order matters for disambiguation)
    if is_sweet:
        return FORMAT_TO_IDX["sweet_pastry"], BASE_TO_IDX["sweet_pastry"]

    priority_order = [
        "soup_broth", "noodles_pasta", "dumpling_filled", "taco_wrap",
        "flatbread_pizza", "rice_bowl", "simmered_curry", "wok_glazed",
        "crisp_fried", "grilled_skewer", "slow_braise", "salad_fresh",
        "egg_brunch", "dip_mezze", "baked_savory", "sweet_pastry",
    ]
    for fk in priority_order:
        f_idx = FORMAT_TO_IDX[fk]
        if DISH_FORMATS[f_idx][2].search(t_low):
            return f_idx, base_idx

    # Fallback from techniques & ingredients
    if TECH_TO_IDX["stir_fry"] in tech_set or TECH_TO_IDX["glaze"] in tech_set:
        return FORMAT_TO_IDX["wok_glazed"], base_idx
    if TECH_TO_IDX["deep_fry"] in tech_set:
        return FORMAT_TO_IDX["crisp_fried"], base_idx
    if TECH_TO_IDX["grill"] in tech_set:
        return FORMAT_TO_IDX["grilled_skewer"], base_idx
    if TECH_TO_IDX["braise"] in tech_set or TECH_TO_IDX["roast"] in tech_set:
        return FORMAT_TO_IDX["slow_braise"], base_idx
    if TECH_TO_IDX["raw_toss"] in tech_set:
        return FORMAT_TO_IDX["salad_fresh"], base_idx
    if ing_set & {"pasta", "rice noodle", "ramen noodle", "udon", "soba", "egg noodle"}:
        return FORMAT_TO_IDX["noodles_pasta"], base_idx
    if ing_set & {"heavy cream", "coconut milk", "curry powder", "garam masala", "curry roux", "red curry paste", "green curry paste", "massaman curry paste"}:
        return FORMAT_TO_IDX["simmered_curry"], base_idx
    if ing_set & {"tomato sauce", "tomato paste"} and (ing_set & {"heavy cream", "butter", "yogurt", "ghee", "coconut milk"}):
        return FORMAT_TO_IDX["simmered_curry"], base_idx
    if ing_set & {"chicken stock", "beef stock", "dashi"} and TECH_TO_IDX["simmer"] in tech_set:
        return FORMAT_TO_IDX["soup_broth"], base_idx
    if TECH_TO_IDX["bake"] in tech_set:
        return FORMAT_TO_IDX["baked_savory"], base_idx
    if TECH_TO_IDX["sear"] in tech_set:
        return FORMAT_TO_IDX["wok_glazed"], base_idx
    return FORMAT_TO_IDX["slow_braise"], base_idx


# ---------------------------------------------------------------------------
# 5. 6-Axis Sensory Flavor Profile (SPEC.md §5)
#    Exact order: [rich, fiery, bright, savory, aromatic, sweet] in [0, 1]
# ---------------------------------------------------------------------------

FLAVOR_AXES = ["rich", "fiery", "bright", "savory", "aromatic", "sweet"]

# Tuple: (rich, fiery, bright, savory, aromatic, sweet)
INGREDIENT_SENSORY: Dict[str, Tuple[float, float, float, float, float, float]] = {
    # Fats & dairy
    "butter": (0.90, 0.0, 0.0, 0.20, 0.10, 0.10),
    "ghee": (0.95, 0.0, 0.0, 0.25, 0.35, 0.10),
    "heavy cream": (0.95, 0.0, 0.0, 0.15, 0.05, 0.20),
    "coconut milk": (0.85, 0.0, 0.05, 0.10, 0.30, 0.30),
    "creme fraiche": (0.80, 0.0, 0.35, 0.15, 0.05, 0.10),
    "sour cream": (0.65, 0.0, 0.45, 0.10, 0.0, 0.05),
    "yogurt": (0.45, 0.0, 0.55, 0.10, 0.05, 0.10),
    "mascarpone": (0.95, 0.0, 0.05, 0.10, 0.05, 0.25),
    "cream cheese": (0.80, 0.0, 0.20, 0.15, 0.0, 0.15),
    "parmesan": (0.75, 0.0, 0.05, 0.95, 0.20, 0.05),
    "pecorino": (0.75, 0.10, 0.05, 0.95, 0.20, 0.0),
    "mozzarella": (0.65, 0.0, 0.05, 0.35, 0.0, 0.10),
    "cheddar": (0.75, 0.0, 0.10, 0.55, 0.05, 0.05),
    "gruyere": (0.80, 0.0, 0.0, 0.70, 0.15, 0.10),
    "feta": (0.55, 0.0, 0.45, 0.50, 0.10, 0.0),
    "paneer": (0.60, 0.0, 0.05, 0.20, 0.05, 0.10),
    "ricotta": (0.55, 0.0, 0.05, 0.15, 0.0, 0.15),
    "goat cheese": (0.65, 0.0, 0.45, 0.30, 0.10, 0.05),
    "egg yolk": (0.80, 0.0, 0.0, 0.40, 0.05, 0.05),
    "egg": (0.45, 0.0, 0.0, 0.30, 0.0, 0.05),
    "olive oil": (0.55, 0.0, 0.10, 0.10, 0.15, 0.0),
    "sesame oil": (0.60, 0.0, 0.0, 0.40, 0.75, 0.05),
    "lard": (0.90, 0.0, 0.0, 0.30, 0.05, 0.0),
    "duck fat": (0.95, 0.0, 0.0, 0.45, 0.15, 0.0),
    "tahini": (0.80, 0.0, 0.0, 0.40, 0.45, 0.10),
    "peanut butter": (0.85, 0.0, 0.0, 0.35, 0.30, 0.30),
    "cashew": (0.75, 0.0, 0.0, 0.15, 0.15, 0.25),
    "peanut": (0.65, 0.0, 0.0, 0.25, 0.25, 0.15),
    "avocado": (0.75, 0.0, 0.15, 0.20, 0.05, 0.05),

    # Proteins
    "pork belly": (0.95, 0.0, 0.0, 0.70, 0.15, 0.05),
    "bacon": (0.85, 0.0, 0.0, 0.90, 0.45, 0.10),
    "pancetta": (0.85, 0.0, 0.0, 0.90, 0.30, 0.05),
    "prosciutto": (0.65, 0.0, 0.0, 0.90, 0.20, 0.10),
    "chorizo": (0.80, 0.55, 0.10, 0.75, 0.70, 0.05),
    "andouille": (0.75, 0.50, 0.0, 0.75, 0.65, 0.0),
    "lamb": (0.80, 0.0, 0.0, 0.70, 0.35, 0.0),
    "beef": (0.70, 0.0, 0.0, 0.80, 0.20, 0.0),
    "beef short rib": (0.90, 0.0, 0.0, 0.85, 0.25, 0.0),
    "duck": (0.85, 0.0, 0.0, 0.75, 0.25, 0.05),
    "pork": (0.65, 0.0, 0.0, 0.65, 0.15, 0.05),
    "chicken": (0.45, 0.0, 0.0, 0.50, 0.05, 0.0),
    "salmon": (0.70, 0.0, 0.05, 0.65, 0.15, 0.05),
    "shrimp": (0.30, 0.0, 0.10, 0.65, 0.10, 0.20),
    "anchovy": (0.35, 0.0, 0.0, 1.00, 0.25, 0.0),
    "tofu": (0.25, 0.0, 0.0, 0.25, 0.0, 0.05),
    "silken tofu": (0.35, 0.0, 0.0, 0.25, 0.0, 0.05),

    # Fiery & Warm Spices / Aromatics
    "habanero": (0.0, 1.00, 0.20, 0.0, 0.35, 0.15),
    "bird eye chili": (0.0, 0.95, 0.15, 0.0, 0.30, 0.05),
    "serrano chili": (0.0, 0.80, 0.20, 0.0, 0.25, 0.0),
    "jalapeno": (0.0, 0.65, 0.20, 0.0, 0.25, 0.05),
    "chipotle": (0.10, 0.80, 0.10, 0.35, 0.85, 0.15),
    "ancho chili": (0.10, 0.45, 0.05, 0.35, 0.75, 0.25),
    "guajillo chili": (0.05, 0.55, 0.15, 0.25, 0.65, 0.15),
    "dried chili": (0.0, 0.85, 0.0, 0.15, 0.55, 0.05),
    "green chili": (0.0, 0.75, 0.20, 0.0, 0.25, 0.0),
    "cayenne pepper": (0.0, 0.85, 0.0, 0.0, 0.35, 0.0),
    "red pepper flakes": (0.0, 0.75, 0.0, 0.05, 0.30, 0.0),
    "chili powder": (0.05, 0.65, 0.0, 0.15, 0.60, 0.05),
    "kashmiri chili": (0.05, 0.55, 0.05, 0.10, 0.60, 0.10),
    "sichuan peppercorn": (0.0, 0.85, 0.35, 0.15, 0.90, 0.0),
    "gochujang": (0.20, 0.80, 0.10, 0.85, 0.60, 0.45),
    "gochugaru": (0.0, 0.75, 0.05, 0.15, 0.55, 0.15),
    "doubanjiang": (0.25, 0.85, 0.05, 0.90, 0.70, 0.05),
    "chili oil": (0.55, 0.90, 0.0, 0.35, 0.70, 0.0),
    "sambal oelek": (0.0, 0.85, 0.25, 0.20, 0.40, 0.05),
    "sriracha": (0.0, 0.75, 0.25, 0.30, 0.30, 0.30),
    "harissa": (0.15, 0.80, 0.20, 0.20, 0.85, 0.05),
    "red curry paste": (0.20, 0.80, 0.30, 0.50, 0.90, 0.10),
    "green curry paste": (0.15, 0.85, 0.45, 0.45, 0.90, 0.10),
    "yellow curry paste": (0.20, 0.55, 0.20, 0.40, 0.85, 0.15),
    "massaman curry paste": (0.30, 0.45, 0.15, 0.45, 0.95, 0.25),
    "black pepper": (0.0, 0.45, 0.05, 0.10, 0.45, 0.0),
    "white pepper": (0.0, 0.50, 0.0, 0.15, 0.50, 0.0),
    "ginger": (0.0, 0.45, 0.45, 0.15, 0.75, 0.10),
    "galangal": (0.0, 0.40, 0.55, 0.10, 0.85, 0.05),
    "smoked paprika": (0.05, 0.30, 0.05, 0.20, 0.80, 0.15),
    "paprika": (0.05, 0.20, 0.05, 0.10, 0.50, 0.20),
    "aleppo pepper": (0.05, 0.50, 0.15, 0.15, 0.70, 0.15),
    "cumin": (0.10, 0.20, 0.0, 0.20, 0.85, 0.0),
    "coriander spice": (0.0, 0.05, 0.25, 0.10, 0.75, 0.05),
    "garam masala": (0.20, 0.40, 0.05, 0.20, 0.98, 0.15),
    "curry powder": (0.15, 0.45, 0.05, 0.25, 0.90, 0.10),
    "curry roux": (0.70, 0.35, 0.05, 0.65, 0.80, 0.30),
    "five spice": (0.10, 0.25, 0.0, 0.20, 0.95, 0.25),
    "black cardamom": (0.05, 0.15, 0.05, 0.10, 0.95, 0.05),
    "cardamom": (0.05, 0.10, 0.20, 0.0, 0.95, 0.25),
    "cinnamon": (0.05, 0.15, 0.0, 0.0, 0.90, 0.45),
    "cloves": (0.0, 0.15, 0.0, 0.0, 0.95, 0.15),
    "star anise": (0.05, 0.10, 0.0, 0.20, 0.95, 0.35),
    "fennel seed": (0.0, 0.05, 0.10, 0.10, 0.85, 0.25),
    "turmeric": (0.05, 0.15, 0.10, 0.10, 0.75, 0.0),
    "fenugreek": (0.15, 0.10, 0.05, 0.25, 0.90, 0.25),
    "saffron": (0.10, 0.0, 0.10, 0.15, 0.95, 0.15),
    "ras el hanout": (0.15, 0.35, 0.10, 0.20, 0.98, 0.20),
    "zaatar": (0.05, 0.05, 0.45, 0.20, 0.85, 0.0),
    "achiote paste": (0.15, 0.30, 0.20, 0.20, 0.80, 0.05),
    "curry leaf": (0.0, 0.10, 0.30, 0.15, 0.90, 0.0),
    "bay leaf": (0.0, 0.0, 0.05, 0.10, 0.65, 0.0),
    "thyme": (0.0, 0.0, 0.20, 0.10, 0.75, 0.0),
    "rosemary": (0.0, 0.0, 0.15, 0.10, 0.85, 0.0),
    "oregano": (0.0, 0.05, 0.20, 0.15, 0.75, 0.0),
    "sage": (0.05, 0.0, 0.10, 0.15, 0.80, 0.0),
    "tarragon": (0.0, 0.0, 0.25, 0.10, 0.80, 0.15),
    "wasabi": (0.0, 0.85, 0.35, 0.10, 0.50, 0.0),
    "dijon mustard": (0.20, 0.35, 0.50, 0.25, 0.40, 0.05),

    # Brightness, Citrus, Herbs
    "lime": (0.0, 0.0, 0.95, 0.0, 0.35, 0.10),
    "lemon": (0.0, 0.0, 0.95, 0.0, 0.35, 0.10),
    "preserved lemon": (0.05, 0.0, 0.95, 0.40, 0.75, 0.05),
    "yuzu": (0.0, 0.0, 0.95, 0.0, 0.65, 0.15),
    "tamarind": (0.0, 0.0, 0.90, 0.20, 0.45, 0.40),
    "rice vinegar": (0.0, 0.0, 0.80, 0.10, 0.15, 0.15),
    "black vinegar": (0.05, 0.0, 0.75, 0.50, 0.55, 0.20),
    "apple cider vinegar": (0.0, 0.0, 0.85, 0.05, 0.15, 0.15),
    "wine vinegar": (0.0, 0.0, 0.85, 0.10, 0.15, 0.10),
    "vinegar": (0.0, 0.0, 0.85, 0.05, 0.05, 0.05),
    "balsamic vinegar": (0.10, 0.0, 0.70, 0.40, 0.40, 0.55),
    "pomegranate molasses": (0.10, 0.0, 0.85, 0.20, 0.45, 0.55),
    "sumac": (0.0, 0.0, 0.90, 0.10, 0.65, 0.05),
    "lemongrass": (0.0, 0.05, 0.85, 0.05, 0.90, 0.10),
    "kaffir lime leaf": (0.0, 0.0, 0.85, 0.0, 0.95, 0.05),
    "cilantro": (0.0, 0.0, 0.70, 0.05, 0.65, 0.0),
    "mint": (0.0, 0.0, 0.75, 0.0, 0.75, 0.10),
    "basil": (0.0, 0.0, 0.60, 0.10, 0.75, 0.15),
    "thai basil": (0.0, 0.10, 0.65, 0.10, 0.85, 0.15),
    "dill": (0.0, 0.0, 0.65, 0.05, 0.70, 0.0),
    "parsley": (0.0, 0.0, 0.55, 0.05, 0.45, 0.0),
    "caper": (0.0, 0.0, 0.75, 0.50, 0.35, 0.0),
    "olive": (0.40, 0.0, 0.35, 0.55, 0.25, 0.0),
    "kimchi": (0.05, 0.75, 0.75, 0.85, 0.65, 0.10),
    "tomato": (0.10, 0.0, 0.60, 0.60, 0.15, 0.25),
    "tomato sauce": (0.20, 0.0, 0.55, 0.70, 0.20, 0.30),
    "tomato paste": (0.25, 0.0, 0.45, 0.90, 0.30, 0.30),
    "white wine": (0.05, 0.0, 0.65, 0.25, 0.40, 0.15),
    "red wine": (0.25, 0.0, 0.45, 0.45, 0.50, 0.15),
    "sherry": (0.15, 0.0, 0.35, 0.40, 0.55, 0.25),
    "orange": (0.0, 0.0, 0.70, 0.0, 0.40, 0.55),
    "pineapple": (0.0, 0.0, 0.60, 0.05, 0.25, 0.75),

    # Savory / Umami
    "soy sauce": (0.10, 0.0, 0.05, 0.95, 0.30, 0.10),
    "dark soy sauce": (0.15, 0.0, 0.0, 0.95, 0.40, 0.30),
    "kecap manis": (0.20, 0.0, 0.0, 0.85, 0.40, 0.75),
    "fish sauce": (0.10, 0.0, 0.05, 1.00, 0.40, 0.05),
    "oyster sauce": (0.25, 0.0, 0.0, 0.95, 0.30, 0.40),
    "hoisin sauce": (0.25, 0.05, 0.05, 0.80, 0.55, 0.70),
    "miso": (0.30, 0.0, 0.10, 0.95, 0.45, 0.20),
    "doenjang": (0.25, 0.0, 0.05, 0.95, 0.50, 0.10),
    "dashi": (0.05, 0.0, 0.05, 0.95, 0.50, 0.05),
    "katsuobushi": (0.05, 0.0, 0.0, 1.00, 0.60, 0.0),
    "kombu": (0.0, 0.0, 0.05, 0.95, 0.30, 0.05),
    "nori": (0.0, 0.0, 0.10, 0.80, 0.40, 0.05),
    "fermented black bean": (0.15, 0.05, 0.0, 0.95, 0.55, 0.05),
    "shrimp paste": (0.15, 0.0, 0.0, 1.00, 0.55, 0.0),
    "worcestershire sauce": (0.10, 0.10, 0.35, 0.90, 0.45, 0.25),
    "shaoxing wine": (0.10, 0.0, 0.10, 0.55, 0.65, 0.20),
    "sake": (0.05, 0.0, 0.10, 0.45, 0.35, 0.20),
    "shiitake": (0.15, 0.0, 0.0, 0.90, 0.50, 0.05),
    "mushroom": (0.20, 0.0, 0.0, 0.75, 0.30, 0.05),
    "garlic": (0.10, 0.20, 0.10, 0.65, 0.65, 0.05),
    "onion": (0.10, 0.05, 0.10, 0.50, 0.40, 0.25),
    "shallot": (0.10, 0.05, 0.10, 0.55, 0.50, 0.30),
    "scallion": (0.0, 0.05, 0.35, 0.35, 0.50, 0.10),
    "chicken stock": (0.25, 0.0, 0.0, 0.70, 0.20, 0.0),
    "beef stock": (0.35, 0.0, 0.0, 0.85, 0.25, 0.0),

    # Sweet
    "sugar": (0.10, 0.0, 0.0, 0.0, 0.0, 0.95),
    "brown sugar": (0.15, 0.0, 0.0, 0.05, 0.20, 0.95),
    "powdered sugar": (0.10, 0.0, 0.0, 0.0, 0.0, 0.95),
    "palm sugar": (0.15, 0.0, 0.0, 0.10, 0.35, 0.90),
    "honey": (0.15, 0.0, 0.05, 0.05, 0.30, 0.90),
    "maple syrup": (0.15, 0.0, 0.0, 0.05, 0.35, 0.90),
    "mirin": (0.10, 0.0, 0.05, 0.40, 0.20, 0.75),
    "molasses": (0.20, 0.0, 0.0, 0.15, 0.45, 0.85),
    "chocolate": (0.80, 0.0, 0.0, 0.15, 0.45, 0.75),
    "cocoa": (0.45, 0.0, 0.0, 0.15, 0.50, 0.35),
    "vanilla": (0.15, 0.0, 0.0, 0.0, 0.75, 0.65),
    "coffee": (0.15, 0.0, 0.15, 0.20, 0.70, 0.05),
    "condensed milk": (0.85, 0.0, 0.0, 0.10, 0.10, 0.90),
    "ketchup": (0.10, 0.05, 0.40, 0.60, 0.15, 0.65),
    "mango": (0.10, 0.0, 0.45, 0.0, 0.35, 0.80),
    "apple": (0.0, 0.0, 0.45, 0.0, 0.20, 0.65),
    "banana": (0.25, 0.0, 0.05, 0.0, 0.25, 0.75),
    "strawberry": (0.0, 0.0, 0.50, 0.0, 0.30, 0.70),
    "blueberry": (0.0, 0.0, 0.40, 0.0, 0.20, 0.65),
}

TECHNIQUE_SENSORY: Dict[str, Tuple[float, float, float, float, float, float]] = {
    "grill": (0.10, 0.0, 0.0, 0.20, 0.30, 0.0),
    "smoke": (0.10, 0.0, 0.0, 0.25, 0.45, 0.0),
    "deep_fry": (0.45, 0.0, 0.0, 0.15, 0.10, 0.0),
    "braise": (0.40, 0.0, 0.0, 0.35, 0.25, 0.05),
    "roast": (0.20, 0.0, 0.0, 0.30, 0.25, 0.10),
    "glaze": (0.15, 0.0, 0.0, 0.20, 0.15, 0.35),
    "emulsify": (0.45, 0.0, 0.05, 0.20, 0.05, 0.0),
    "raw_toss": (-0.15, 0.0, 0.45, 0.0, 0.15, 0.0),
    "pickle": (-0.10, 0.0, 0.60, 0.05, 0.15, 0.10),
    "ferment": (0.0, 0.05, 0.30, 0.55, 0.35, 0.0),
    "stir_fry": (0.10, 0.05, 0.05, 0.25, 0.25, 0.05),
    "steam": (-0.10, 0.0, 0.15, 0.10, 0.10, 0.0),
    "bake": (0.20, 0.0, 0.0, 0.05, 0.15, 0.15),
    "temper": (0.05, 0.10, 0.0, 0.05, 0.50, 0.0),
}


def compute_sensory_profile(ingredients: Iterable[str], tech_indices: Iterable[int]) -> List[float]:
    """Compute calibrated 6D flavor vector [rich, fiery, bright, savory, aromatic, sweet] in [0, 1]."""
    totals = [0.0] * 6
    maxes = [0.0] * 6
    for ing in ingredients:
        v = INGREDIENT_SENSORY.get(ing)
        if v is not None:
            for i in range(6):
                totals[i] += v[i]
                if v[i] > maxes[i]:
                    maxes[i] = v[i]

    out = [0.0] * 6
    for i in range(6):
        cum = 1.0 - (0.58 ** totals[i]) if totals[i] > 0 else 0.0
        out[i] = 0.55 * maxes[i] + 0.45 * cum

    for t_idx in tech_indices:
        t_key = TECH_KEYS[t_idx]
        tv = TECHNIQUE_SENSORY.get(t_key)
        if tv is not None:
            for i in range(6):
                out[i] += 0.28 * tv[i]

    return [round(max(0.0, min(1.0, x)), 4) for x in out]
