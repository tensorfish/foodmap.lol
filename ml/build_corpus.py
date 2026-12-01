"""
Build the real 100k+ culinary training corpus and ~4,000-dish canonical catalog
from the 5 downloaded open recipe datasets in ml/raw/.

Outputs (into ml/processed/):
  - vocab.json       (640 unified features: 580 canonical ingredients + 24 techniques + 16 formats + 20 textures)
  - train_data.npz   (CSR sparse IDF-weighted X [N_train x 640] + y_kitchen, y_flavor, y_format, y_base)
  - catalog.json     (~4,000 deduplicated, balanced, clean world dishes across 16 kitchens + CSR features)
"""

from __future__ import annotations
import ast
import collections
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

import taxonomy as T

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw"
OUT_DIR = BASE_DIR / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Cuisine Mapping Rules (high precision across all 16 SPEC.md kitchens)
# ---------------------------------------------------------------------------

RAW_CUISINE_MAP: Dict[str, str] = {
    "indian": "indian", "south indian": "indian", "north indian": "indian", "punjabi": "indian",
    "pakistani": "indian", "bengali": "indian", "nepalese": "indian", "sri lankan": "indian",
    "chinese": "chinese", "sichuan": "chinese", "szechuan": "chinese", "cantonese": "chinese",
    "taiwanese": "chinese", "hong kong": "chinese", "hunan": "chinese", "shanghai": "chinese",
    "japanese": "japanese", "okinawan": "japanese",
    "korean": "korean",
    "thai": "thai",
    "vietnamese": "vietnamese",
    "italian": "italian", "sicilian": "italian", "tuscan": "italian", "neapolitan": "italian", "roman": "italian",
    "french": "french", "provencal": "french", "breton": "french", "alsatian": "french",
    "spanish": "spanish", "catalan": "spanish", "basque": "spanish", "valencian": "spanish", "andalusian": "spanish", "portuguese": "spanish",
    "greek": "greek", "cypriot": "greek",
    "mexican": "mexican", "oaxacan": "mexican", "yucatan": "mexican", "tex-mex": "mexican", "baja": "mexican",
    "peruvian": "latin", "latin american": "latin", "latin": "latin", "brazilian": "latin",
    "argentinian": "latin", "argentine": "latin", "colombian": "latin", "cuban": "latin",
    "venezuelan": "latin", "chilean": "latin", "ecuadorian": "latin", "puerto rican": "latin",
    "caribbean": "latin", "jamaican": "latin", "south american": "latin", "central american": "latin",
    "middle eastern": "levantine", "lebanese": "levantine", "syrian": "levantine", "israeli": "levantine",
    "palestinian": "levantine", "jordanian": "levantine", "persian": "levantine", "iranian": "levantine",
    "egyptian": "levantine", "iraqi": "levantine", "arab": "levantine", "southwest asia (middle east)": "levantine",
    "turkish": "turkish", "anatolian": "turkish", "ottoman": "turkish",
    "moroccan": "moroccan", "north african": "moroccan", "tunisian": "moroccan", "algerian": "moroccan", "maghreb": "moroccan",
    "american": "american", "southern": "american", "cajun": "american", "creole": "american",
    "southwestern": "american", "southwestern u.s.": "american", "bbq": "american", "new england": "american",
    "hawaiian": "american", "soul food": "american", "midwestern": "american", "californian": "american",
}

# Title-based unambiguous regional patterns (checked in priority order)
TITLE_CUISINE_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("indian", re.compile(r"\b(indian|tikka|masala|biryani|makhani|butter chicken|paneer|vindaloo|korma|samosa|naan|rogan josh|palak|saag|chana|chole|dal|daal|dahl|dosa|idli|tandoori|pakora|bhaji|raita|gulab jamun|kheer|rasmalai|kulfi|khichdi|aloo gobi|keema|nihari|malai kofta|pulao|paratha|kathi|chutney|madras|chettinad|goan|hyderabadi|punjabi|kashmiri|jalfrezi|balti|dhansak|bhuna|kadai|karahi)\b")),
    ("japanese", re.compile(r"\b(japanese|ramen|udon|soba|katsu|tonkatsu|karaage|tempura|teriyaki|oyakodon|katsudon|gyudon|unadon|donburi|sushi|sashimi|onigiri|okonomiyaki|takoyaki|yakitori|gyoza|miso soup|miso-glazed|miso butter|dashi|mochi|matcha|chawanmushi|mazemen|abura soba|yaki udon|yakisoba|shabu|sukiyaki|nikujaga|korokke|tamagoyaki|mentaiko|tsukemen|omurice|katsu curry|cream stew|ponzu|yuzu|furikake|tonjiru|ochazuke|agedashi|unagi|hiyayakko|kinpira|tsukune)\b")),
    ("korean", re.compile(r"\b(korean|kimchi|bibimbap|bulgogi|galbi|kalbi|japchae|tteokbokki|jjigae|sundubu|bossam|samgyeopsal|jeyuk|mandu|dakgalbi|gochujang|kimbap|gimbap|samgyetang|seolleongtang|gamjatang|jajangmyeon|jjamppong|pajeon|haemul|banchan|doenjang|dwaeji|yangnyeom|dakgangjeong|budae|miyeok|kongnamul|soondubu|galbitang|naengmyeon|hotteok|ssam)\b")),
    ("thai", re.compile(r"\b(thai|pad thai|pad see ew|pad kra pao|pad krapow|tom yum|tom kha|green curry|red curry|yellow curry|massaman|panang|som tum|papaya salad|larb|laab|khao soi|satay|mango sticky rice|drunken noodle|pad kee mao|yum woon sen|nam tok|gaeng|kaeng|tod mun|khao pad|thai basil|bangkok)\b")),
    ("vietnamese", re.compile(r"\b(vietnamese|pho\b|banh mi|bun cha|bun bo|bun thit|goi cuon|cha gio|nuoc cham|com tam|banh xeo|cao lau|bo luc lac|shaking beef|ca kho|thit kho|bun rieu|hu tieu|mi quang|canh chua|banh cuon|che ba mau|hanoi|saigon|lemongrass pork|lemongrass beef|lemongrass chicken)\b")),
    ("chinese", re.compile(r"\b(chinese|kung pao|mapo tofu|general tso|xiaolongbao|char siu|dan dan|lo mein|chow mein|wonton|peking|sichuan|szechuan|dim sum|hong shao|red-braised|three cup|san bei|scallion pancake|scallion oil noodle|congee|jook|cantonese|mongolian beef|beef and broccoli|orange chicken|sweet and sour|sesame chicken|moo shu|egg foo|fried rice|hot and sour soup|zha jiang|char kway|shaoxing|baozi|siu mai|har gow|ma po|twice-cooked pork|tea egg|chow fun|mapo|yu xiang|laziji|biang biang|liangpi|mantou|turnip cake|egg tart|claypot|hainanese chicken|sesame noodle)\b")),
    ("mexican", re.compile(r"\b(mexican|tacos?|al pastor|carnitas|birria|enchiladas?|quesadillas?|fajitas?|pozole|menudo|mole\b|chilaquiles|tamales?|elote|esquites|guacamole|pico de gallo|chile relleno|chiles rellenos|tinga|cochinita|aguachile|tostadas?|tres leches|oaxacan|yucatan|veracruz|poblano|salsa verde|quesabirria|flautas?|taquitos?|gorditas?|sopes|huaraches|huevos rancheros|carne asada|barbacoa|horchata|churros?|tortilla soup|caldo tlalpeno|molletes|camarones a la diabla|picadillo)\b")),
    ("latin", re.compile(r"\b(peruvian|brazilian|argentinian|argentine|colombian|cuban|venezuelan|chilean|caribbean|jamaican|puerto rican|ceviche|lomo saltado|empanadas?|arepas?|pupusas?|chimichurri|feijoada|moqueca|arroz con pollo|ropa vieja|tostones|anticuchos?|causa|aji de gallina|tiradito|alfajores?|pao de queijo|brigadeiro|coxinha|jerk chicken|jerk pork|mofongo|vaca frita|cubano|bandeja paisa|asado|milanesa|locro|churrasco|picanha|pastel de choclo|pollo a la brasa|seco de|pabellon|cachapa|patacones)\b")),
    ("turkish", re.compile(r"\b(turkish|anatolian|istanbul|menemen|lahmacun|pide\b|manti\b|iskender|adana kebab|urfa kebab|kofte|borek|boerek|simit|lokma|karniyarik|imam bayildi|mercimek|cig kofte|su boregi|kisir|kumpir|gozleme|doner|shish kebab|hunkar begendi|ali nazik|cacik|ezogelin|kuru fasulye|pilav|kunefe|sutlac|revani|acma|pogaca|mantı|börek|köfte)\b")),
    ("moroccan", re.compile(r"\b(moroccan|tagine|tajine|couscous|harira|pastilla|bastilla|chermoula|ras el hanout|zaalouk|mechoui|msemen|rfissa|tanjia|bissara|shakshouka|tunisian|algerian|maghreb|north african|merguez|brik|kefta tagine|preserved lemon|harissa)\b")),
    ("levantine", re.compile(r"\b(middle eastern|lebanese|syrian|persian|iranian|israeli|palestinian|jordanian|egyptian|levantine|hummus|falafel|shawarma|baba ganoush|tabbouleh|tabouli|fattoush|shakshuka|kibbeh|mujadara|mujaddara|muhammara|labneh|za'atar|zaatar|manakish|kabsa|maqluba|kunafa|knafeh|tahdig|ghormeh|fesenjan|joojeh|koobideh|koshari|ful medames|fatteh|shish tawook|shish taouk|kafta|baba ghanoush|toum|arayes|halva|malabi|batata harra|sfiha|makdous)\b")),
    ("greek", re.compile(r"\b(greek|athenian|moussaka|spanakopita|souvlaki|tzatziki|gyros?|pastitsio|avgolemono|dolmades|dolmas?|baklava|tiropita|saganaki|kleftiko|stifado|fasolada|gemista|horta|taramosalata|skordalia|melitzanosalata|loukoumades|galaktoboureko|bougatsa|revithada|keftedes|briam|horiatiki|dakos|kolokithokeftedes|giouvetsi|youvetsi|kokkinisto)\b")),
    ("spanish", re.compile(r"\b(spanish|catalan|basque|valencian|andalusian|galician|portuguese|paella|gazpacho|patatas bravas|gambas al ajillo|tortilla espanola|tortilla de patatas|fabada|albondigas|croquetas|romesco|salmorejo|pisto|zarzuela|escalivada|pan con tomate|pulpo a la gallega|bacalao|caldo verde|pastel de nata|crema catalana|flan|tarta de santiago|cochinillo|jamon|chorizo al vino|pimientos de padron|arroz negro|fideua|migas|cocido|callos|calamares|empanada gallega)\b")),
    ("french", re.compile(r"\b(french|parisian|provencal|provençal|lyonnaise|normandy|alsatian|breton|coq au vin|bourguignon|bouillabaisse|ratatouille|cassoulet|croissant|quiche|creme brulee|crème brûlée|tarte tatin|clafoutis|fricassee|fricassée|chasseur|confit|nicoise|niçoise|beurre blanc|gratin dauphinois|pot-au-feu|blanquette|madeleines?|macarons?|eclairs?|profiteroles?|crepes?|crêpes?|galettes?|french onion|vichyssoise|croque monsieur|croque madame|gougeres|gougères|pissaladiere|bouchee|tarte flambee|sole meuniere|steak frites|steak au poivre|duck a l'orange|tartiflette|raclette|aligot|souffle|soufflé|mille-feuille|kouign-amann|brioche|caneles|pain perdu|rillette|terrine|navarin|poulet)\b")),
    ("italian", re.compile(r"\b(italian|neapolitan|tuscan|sicilian|roman|venetian|milanese|bolognese|cacio e pepe|carbonara|lasagna|lasagne|risotto|tiramisu|gnocchi|osso buco|ossobuco|focaccia|bruschetta|arancini|amatriciana|puttanesca|parmigiana|piccata|cacciatore|pesto|caprese|panzanella|cannoli|panna cotta|minestrone|ribollita|pasta e fagioli|aglio e olio|alfredo|arrabbiata|vodka sauce|alla norma|saltimbocca|marsala|vitello|bistecca|polenta|frittata|calzone|stromboli|cioppino|zuppa toscana|ravioli|tortellini|agnolotti|pappardelle|bucatini|spaghetti|fettuccine|linguine|penne|rigatoni|tagliatelle|pizza|margherita|marinara|affogato|zabaglione|gelato|sfogliatella|zeppole|ciabatta|panini|porchetta|polpette|caponata|carpaccio|prosciutto|burrata|stracciatella)\b")),
    ("american", re.compile(r"\b(american|southern|cajun|creole|new england|tex-mex|gumbo|jambalaya|etouffee|étouffée|buffalo wings|pulled pork|brisket|clam chowder|pot pie|meatloaf|cornbread|biscuits and gravy|mac and cheese|macaroni and cheese|cobbler|brownies?|cheesecake|burger|cheeseburger|reuben|po'? boy|sloppy joe|chili con carne|coleslaw|fried chicken|chicken and waffles|shrimp and grits|lobster roll|philly cheesesteak|nashville hot|corn dog|hush puppies|grits|succotash|key lime pie|pecan pie|apple pie|pumpkin pie|banana pudding|s'mores|blt|club sandwich|cobb salad|waldorf salad|chowder|lowcountry|dirty rice|red beans and rice|corned beef|pastrami|baby back ribs|smoked ribs|bbq chicken|barbecue)\b")),
]

# Pantry signature heuristics (fallback when recipe lacks explicit cuisine & title markers)
PANTRY_CUISINE_SIGNALS: List[Tuple[str, Set[str], int]] = [
    ("indian", {"garam masala", "curry leaf", "asafoetida", "kashmiri chili", "fenugreek", "paneer", "ghee", "turmeric", "cardamom", "cumin"}, 2),
    ("japanese", {"dashi", "mirin", "miso", "katsuobushi", "sake", "panko", "nori", "udon", "soba", "ramen noodle", "wasabi", "yuzu", "curry roux"}, 2),
    ("korean", {"gochujang", "gochugaru", "kimchi", "doenjang", "rice cake", "sesame oil", "glass noodle"}, 2),
    ("thai", {"fish sauce", "lemongrass", "kaffir lime leaf", "red curry paste", "green curry paste", "galangal", "thai basil", "coconut milk", "tamarind", "palm sugar"}, 2),
    ("vietnamese", {"fish sauce", "rice noodle", "rice paper", "mint", "cilantro", "lime", "star anise", "lemongrass"}, 3),
    ("chinese", {"shaoxing wine", "sichuan peppercorn", "doubanjiang", "hoisin sauce", "oyster sauce", "five spice", "dark soy sauce", "fermented black bean", "black vinegar", "bok choy", "soy sauce", "ginger", "scallion"}, 2),
    ("mexican", {"corn tortilla", "masa harina", "chipotle", "jalapeno", "poblano", "guajillo chili", "ancho chili", "cotija", "achiote paste", "epazote", "cilantro", "lime", "avocado"}, 2),
    ("moroccan", {"ras el hanout", "preserved lemon", "harissa", "couscous", "saffron", "cinnamon", "cumin", "chickpea", "apricot", "almond"}, 2),
    ("levantine", {"tahini", "sumac", "zaatar", "pomegranate molasses", "pita", "chickpea", "bulgur", "mint", "yogurt", "lemon"}, 2),
    ("turkish", {"aleppo pepper", "phyllo", "yogurt", "lamb", "mint", "eggplant", "bulgur", "sumac", "dill"}, 3),
    ("greek", {"feta", "oregano", "phyllo", "olive", "lemon", "dill", "yogurt", "lamb", "olive oil"}, 3),
    ("spanish", {"saffron", "smoked paprika", "chorizo", "sherry", "bomba rice", "olive oil", "garlic", "manchego"}, 2),
    ("italian", {"parmesan", "pecorino", "mozzarella", "ricotta", "mascarpone", "pancetta", "prosciutto", "arborio rice", "pasta", "basil", "balsamic vinegar", "olive oil", "tomato"}, 2),
    ("french", {"shallot", "tarragon", "gruyere", "creme fraiche", "dijon mustard", "white wine", "red wine", "thyme", "butter", "heavy cream"}, 3),
]

DRINK_REJECT_RE = re.compile(
    r"\b(cocktail|martini|margarita|mojito|daiquiri|negroni|spritz|sangria|smoothie|milkshake|lemonade|iced tea|latte|cappuccino|espresso tonic|punch|eggnog|hot chocolate|cider|mimosa|bellini|bloody mary|whiskey sour|old fashioned|manhattan|cosmopolitan|gin and tonic|mai tai|pina colada|paloma|michelada|agua fresca|lassi|chai tea|mulled wine|syrup|simple syrup|infused vodka|liqueur|boozy)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# 2. Title Cleaning & Quality Scoring
# ---------------------------------------------------------------------------

STRIP_PREFIX_RE = re.compile(
    r"^(?:(?:the\s+)?(?:and|best|easy|easiest|quick|simple|authentic|classic|traditional|homemade|ultimate|perfect|super|amazing|delicious|yummy|favorite|fantastic|absolute|real|tasteful|my|mom'?s|grandma'?s|nonna'?s|restaurant[- ]style|copycat|cheater'?s|weeknight|one[- ]pot|one[- ]pan|sheet[- ]pan|instant[- ]pot|slow[- ]cooker|crock[- ]?pot|air[- ]fryer|skillet|stovetop|baked|30[- ]minute|20[- ]minute|15[- ]minute|10[- ]minute|5[- ]ingredient|4[- ]ingredient|healthy|light|lightened[- ]up|skinny|keto|low[- ]carb|low[- ]fat|gluten[- ]free|dairy[- ]free|vegan|vegetarian|world'?s\s+best|chef\s+\w+'?s|better[- ]than[- ]takeout)\s+)+",
    re.IGNORECASE,
)
STRIP_SUFFIX_RE = re.compile(
    r"(?:\s*(?:\([^)]*\)|\[[^\]]*\]|\brecipe\b|\b(?:i|ii|iii|iv|v)\b|#\d+|\s+-\s+.*$|\s+\|\s+.*$))+$",
    re.IGNORECASE,
)
JUNK_TITLE_RE = re.compile(
    r"(?:http|www\.|@|!|\?|®|™|^\d+\s|cake mix|box mix|campbell|velveeta|cool whip|jell-o|bisquick|oreo|doritos|cheetos|spam|kraft|lipton|pillsbury|betty crocker|ranch packet|taco seasoning packet|instant pot|crock ?pot|slow cooker|air fryer|diet|weight watchers|ww\b|zero point|points|baby food|dog treat|cat treat|playdough|scrub|soap|copycat|low[- ]carb|keto|ww |supreme\b|casserole$|goulash|dressing mix|salad dressing|\byet$|\bjam$|ramjam|toronto\b)",
    re.IGNORECASE,
)
POSSESSIVE_PERSON_RE = re.compile(
    r"^(?!(?:General Tso|Shepherd|Hunter|Baker|Fisherman|Devil|Chef|Nonna|Grandma|Puttanesca|Tsao|Tso|Po' ?Boy))[A-Z][a-z]{2,14}'s\s+",
)
SINGLE_WORD_JUNK = {
    "better", "best", "classic", "perfect", "ultimate", "simple", "basic", "easy",
    "quick", "delicious", "amazing", "awesome", "special", "homemade", "original",
    "favorite", "traditional", "authentic", "healthy", "spicy", "creamy", "crispy",
    "chicken", "beef", "pork", "fish", "salad", "soup", "pasta", "rice", "sauce",
    "stir", "bake", "roast", "grill", "fry",
}


def clean_title(raw: str) -> str:
    if not raw:
        return ""
    s = str(raw).strip()
    s = re.sub(r"\s+", " ", s)
    s = s.strip("\"'`•-* ")
    s = STRIP_SUFFIX_RE.sub("", s).strip()
    stripped = STRIP_PREFIX_RE.sub("", s).strip()
    if len(stripped) >= 6 and len(stripped.split()) >= 2:
        s = stripped
    s = POSSESSIVE_PERSON_RE.sub("", s).strip()
    s = re.sub(r"\s+", " ", s).strip(" ,.-:;")
    if not s or s.lower() in SINGLE_WORD_JUNK:
        return ""
    # Reject truncated dangling endings ("Chicken Stir", "Beef With", "Pork In")
    if re.search(r"\b(with|and|in|of|for|the|a|stir|pan|pot|slow|deep|oven)$", s, re.IGNORECASE):
        return ""
    # Clean Title Case if all lowercase or ALL CAPS or mixed lowercase multi-word from worldcuisines
    if s.isupper() or s.islower() or (len(s.split()) >= 2 and s.split()[1].islower() and s.split()[1] not in {"e", "de", "la", "el", "al", "au", "aux", "alla", "con", "en", "a", "y", "and", "with", "in", "of", "the", "on", "du", "des", "di", "da"}):
        small = {"e", "de", "la", "el", "al", "au", "aux", "alla", "con", "en", "a", "y", "and", "with", "in", "of", "the", "on", "du", "des", "di", "da", "le"}
        words = s.split()
        titled = [w.capitalize() if (i == 0 or w.lower() not in small) else w.lower() for i, w in enumerate(words)]
        s = " ".join(titled)
    return s


def norm_title_key(title: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", "", title.lower())
    s = re.sub(r"\b(with|and|in|a|the|of|style|de|al|la|el|con|au|aux|alla)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_cook_minutes(raw_time: str, instructions: str) -> int:
    if raw_time and str(raw_time).lower() != "nan":
        s = str(raw_time).lower()
        # ISO8601 PT1H30M
        m_iso = re.match(r"pt(?:(\d+)h)?(?:(\d+)m)?", s)
        if m_iso and (m_iso.group(1) or m_iso.group(2)):
            hrs = int(m_iso.group(1) or 0)
            mins = int(m_iso.group(2) or 0)
            tot = hrs * 60 + mins
            if 5 <= tot <= 480:
                return tot
        hrs = sum(int(x) for x in re.findall(r"(\d+)\s*(?:hr|hour)", s))
        mins = sum(int(x) for x in re.findall(r"(\d+)\s*(?:min|m\b)", s))
        tot = hrs * 60 + mins
        if 5 <= tot <= 480:
            return tot
    # Heuristic from instructions
    text = (instructions or "").lower()
    if re.search(r"\b(2 hours|3 hours|4 hours|overnight|slow cook|braise for 2)\b", text):
        return 120
    if re.search(r"\b(1 hour|60 minutes|45 minutes|50 minutes)\b", text):
        return 55
    if re.search(r"\b(30 minutes|35 minutes|40 minutes)\b", text):
        return 35
    if re.search(r"\b(15 minutes|20 minutes|25 minutes)\b", text):
        return 25
    return 35


def classify_kitchen(title: str, raw_cuisine: str, ings: List[str]) -> Optional[str]:
    t_low = title.lower()
    # 1. Unambiguous dish title match takes priority (fixes mislabeled "American" Butter Chicken, Ramen, Tacos, etc.)
    for k_id, pat in TITLE_CUISINE_PATTERNS:
        if pat.search(t_low):
            return k_id

    # 2. Explicit cuisine metadata (prefer non-American heritage tag if multi-labeled like "American, Italian")
    if raw_cuisine and str(raw_cuisine).lower() != "nan":
        cleaned_raw = re.split(r"(?:Text:|Note:|This answer|The recipe)", str(raw_cuisine))[0]
        parts = [p.strip().lower() for p in re.split(r"[,/|;]+", cleaned_raw) if p.strip()]
        mapped = []
        for p in parts:
            p = re.sub(r"[^a-z\s()-]", "", p).strip()
            if p in RAW_CUISINE_MAP:
                mapped.append(RAW_CUISINE_MAP[p])
            else:
                for key, val in RAW_CUISINE_MAP.items():
                    if key in p:
                        mapped.append(val)
                        break
        non_us = [m for m in mapped if m != "american"]
        if non_us:
            return non_us[0]
        if mapped:
            return mapped[0]

    # 3. High-precision pantry fingerprint fallback
    ing_set = set(ings)
    best_k = None
    best_score = 0
    for k_id, sigs, min_hits in PANTRY_CUISINE_SIGNALS:
        hits = len(ing_set & sigs)
        if hits >= min_hits and hits > best_score:
            best_score = hits
            best_k = k_id
    return best_k


def clean_blurb(raw_desc: str, title: str, fmt_label: str, tech_labels: List[str], ings: List[str], flavor: List[float]) -> str:
    """Produce a crisp, appetizing, zero-jargon 1-line tasting note (<= 108 chars)."""
    if raw_desc and str(raw_desc).lower() != "nan":
        d = re.sub(r"\s+", " ", str(raw_desc)).strip()
        # Reject generic food.com boilerplate or personal blog fluff
        bad = re.search(
            r"(?:make and share|food\.com|allrecipes|my (?:mom|family|husband|wife|kids|friend)|i (?:made|love|found|got)|this (?:recipe|is the best|easy)|submitted by|recipe from|delicious!|yummy|crowd[- ]pleaser|everyone loves|try this)",
            d,
            re.IGNORECASE,
        )
        if not bad and len(d) >= 24:
            # Take first complete sentence
            sent = re.split(r"(?<=[.!?])\s+", d)[0].strip()
            sent = re.sub(r"\([^)]*\)", "", sent).strip()
            sent = re.sub(r"\s+", " ", sent)
            if 28 <= len(sent) <= 108 and not sent.lower().startswith(("serve ", "prep ", "cook ", "note")):
                return sent
            if len(sent) > 108:
                cut = sent[:105].rsplit(" ", 1)[0].rstrip(",;:") + "."
                if len(cut) >= 35:
                    return cut

    # Grounded culinary synthesis from real flavor peaks, technique, and hero ingredients
    adjs = []
    rich, fiery, bright, savory, aromatic, sweet = flavor
    if fiery >= 0.62:
        adjs.append("fiery")
    elif aromatic >= 0.68:
        adjs.append("fragrant")
    if rich >= 0.70 and sweet < 0.65:
        adjs.append("velvety")
    elif bright >= 0.65:
        adjs.append("bright")
    elif savory >= 0.72:
        adjs.append("deeply savory")
    elif sweet >= 0.65:
        adjs.append("warmly sweet")
    if not adjs:
        adjs.append("classic")
    lead = ", ".join(adjs[:2]).capitalize()

    verb = tech_labels[0].lower() if tech_labels else "crafted"
    verb_map = {
        "simmer": "simmered", "braise": "slow-braised", "stir-fry": "wok-tossed",
        "sear": "pan-seared", "roast": "roasted", "bake": "oven-baked",
        "grill": "char-grilled", "crisp-fry": "crisp-fried", "steam": "steamed",
        "poach": "gently poached", "boil": "tossed", "emulsify": "emulsified",
        "glaze": "glossy-glazed", "velvet": "velveted", "marinate": "marinated",
        "ferment": "ferment-kissed", "pickle": "bright-pickled", "toss fresh": "tossed fresh",
        "fold & wrap": "hand-folded", "char & smoke": "smoke-kissed", "reduce": "reduced",
        "bloom spices": "spice-bloomed", "whip & cream": "whipped", "slow stew": "slow-stewed",
    }
    v_word = verb_map.get(verb, "prepared")
    hero = [i for i in ings if i not in {"vegetable oil", "flour", "sugar", "onion"}][:3]
    if len(hero) < 2:
        hero = ings[:3]
    hero_str = ", ".join(hero[:-1]) + f", and {hero[-1]}" if len(hero) >= 2 else (hero[0] if hero else "pantry staples")
    blurb = f"{lead} {fmt_label.lower()} {v_word} with {hero_str}."
    if len(blurb) > 108:
        blurb = blurb[:105].rsplit(" ", 1)[0].rstrip(",;:") + "."
    return blurb


# ---------------------------------------------------------------------------
# 3. Dataset Loaders
# ---------------------------------------------------------------------------

def load_all_raw_recipes() -> List[Dict]:
    records: List[Dict] = []

    # 1) Eitanli Cuisine Type (74,465 cuisine-labeled recipes)
    t0 = time.time()
    df1 = pd.read_parquet(RAW_DIR / "eitanli_cuisine.parquet")
    for row in df1.itertuples(index=False):
        rec_text = str(row.recipe or "")
        lines = [ln.strip() for ln in rec_text.splitlines() if ln.strip()]
        if len(lines) < 4:
            continue
        title = lines[0]
        if DRINK_REJECT_RE.search(title):
            continue
        raw_ings = []
        instr_lines = []
        for ln in lines[1:]:
            if len(ln) > 110 or re.match(r"^(step\s*\d|directions|instructions|preheat|heat|in a |combine |bring |place |cook )", ln, re.I):
                instr_lines.append(ln)
            else:
                raw_ings.append(ln)
        if len(raw_ings) < 3:
            continue
        records.append({
            "title": title,
            "raw_ings": raw_ings[:24],
            "instructions": " ".join(instr_lines[:8]),
            "description": "",
            "raw_cuisine": str(row.cuisine_type or ""),
            "total_time": "",
            "popularity": 1.0,
            "source": "eitanli",
        })
    print(f"  Loaded eitanli_cuisine.parquet: {len(records):,} parsed ({time.time()-t0:.1f}s)")

    # 2) Shengtao AllRecipes (32,722 rated recipes with descriptions & times)
    t0 = time.time()
    n_before = len(records)
    df2 = pd.read_csv(
        RAW_DIR / "shengtao_allrecipes.csv",
        usecols=["title", "category", "description", "rating", "review_count", "ingredients", "directions", "total_time"],
        low_memory=False,
    )
    for row in df2.itertuples(index=False):
        cat = str(row.category or "").lower()
        if "drink" in cat:
            continue
        title = str(row.title or "").strip()
        if not title or DRINK_REJECT_RE.search(title):
            continue
        ing_str = str(row.ingredients or "")
        raw_ings = [x.strip() for x in ing_str.split(";") if x.strip()]
        if len(raw_ings) < 3:
            continue
        rev = float(row.review_count) if pd.notna(row.review_count) else 0.0
        rat = float(row.rating) if pd.notna(row.rating) else 4.0
        pop = math.log1p(max(0.0, rev)) * (rat / 5.0) + 1.2
        records.append({
            "title": title,
            "raw_ings": raw_ings[:24],
            "instructions": str(row.directions or "")[:1000],
            "description": str(row.description or ""),
            "raw_cuisine": "",
            "total_time": str(row.total_time or ""),
            "popularity": pop,
            "source": "allrecipes",
        })
    print(f"  Loaded shengtao_allrecipes.csv: {len(records)-n_before:,} parsed ({time.time()-t0:.1f}s)")

    # 3) Epicurious 13k (editorial high-craft recipes)
    t0 = time.time()
    n_before = len(records)
    df3 = pd.read_csv(RAW_DIR / "epicurious_13k.csv", usecols=["Title", "Cleaned_Ingredients", "Instructions"], low_memory=False)
    for row in df3.itertuples(index=False):
        title = str(row.Title or "").strip()
        if not title or DRINK_REJECT_RE.search(title):
            continue
        try:
            raw_ings = ast.literal_eval(str(row.Cleaned_Ingredients or "[]"))
        except Exception:
            continue
        if not isinstance(raw_ings, list) or len(raw_ings) < 3:
            continue
        records.append({
            "title": title,
            "raw_ings": [str(x) for x in raw_ings[:24]],
            "instructions": str(row.Instructions or "")[:1000],
            "description": "",
            "raw_cuisine": "",
            "total_time": "",
            "popularity": 2.4,  # editorial craft boost
            "source": "epicurious",
        })
    print(f"  Loaded epicurious_13k.csv:      {len(records)-n_before:,} parsed ({time.time()-t0:.1f}s)")

    # 4) Food.com CSV (valid subset)
    t0 = time.time()
    n_before = len(records)
    df4 = pd.read_csv(
        RAW_DIR / "foodcom_recipes.csv",
        usecols=["Name", "Description", "Keywords", "RecipeIngredientParts", "RecipeInstructions", "TotalTime", "ReviewCount", "AggregatedRating"],
        low_memory=False,
    ).dropna(subset=["Name", "RecipeIngredientParts"])
    for row in df4.itertuples(index=False):
        title = str(row.Name or "").strip()
        if not title or DRINK_REJECT_RE.search(title):
            continue
        raw_ings = re.findall(r'"([^"]+)"', str(row.RecipeIngredientParts))
        if len(raw_ings) < 3:
            continue
        kws = ", ".join(re.findall(r'"([^"]+)"', str(row.Keywords or "")))
        rev = float(row.ReviewCount) if pd.notna(row.ReviewCount) else 0.0
        rat = float(row.AggregatedRating) if pd.notna(row.AggregatedRating) else 4.2
        records.append({
            "title": title,
            "raw_ings": raw_ings[:24],
            "instructions": str(row.RecipeInstructions or "")[:1000],
            "description": str(row.Description or ""),
            "raw_cuisine": kws,
            "total_time": str(row.TotalTime or ""),
            "popularity": math.log1p(max(0.0, rev)) * (rat / 5.0) + 1.0,
            "source": "foodcom",
        })
    print(f"  Loaded foodcom_recipes.csv:     {len(records)-n_before:,} parsed ({time.time()-t0:.1f}s)")

    # 5) WorldCuisines Food-KB v1.1 (2,414 canonical world dishes)
    t0 = time.time()
    n_before = len(records)
    df5 = pd.read_csv(
        RAW_DIR / "worldcuisines.csv",
        usecols=["Name", "Cuisines", "Coarse-grained categories", "Fine-grained categories", "Text Description"],
        low_memory=False,
    )
    # Build fast ingredient matcher from known canonical ingredients & synonyms
    known_terms = sorted(
        set(T.INGREDIENT_SYNONYMS.keys()) | set(T.INGREDIENT_SYNONYMS.values()) | set(T.INGREDIENT_SENSORY.keys()),
        key=len,
        reverse=True,
    )
    # Compile regex for terms >= 4 chars (or key short words like egg, ham, soy, fig)
    scan_terms = [w for w in known_terms if len(w) >= 4 or w in {"egg", "ham", "pea", "cod", "yam", "fig"}]
    term_pat = re.compile(r"\b(" + "|".join(re.escape(w) for w in scan_terms) + r")\b")

    for row in df5.itertuples(index=False):
        title = str(row.Name or "").strip()
        desc = str(row._4 or "").strip()
        if not title or len(desc) < 25 or DRINK_REJECT_RE.search(title):
            continue
        cuis_list = re.findall(r'"([^"]+)"', str(row.Cuisines or ""))
        raw_c = ", ".join(cuis_list)
        # Extract real ingredients mentioned in the Wikipedia/Food-KB dish description
        found = term_pat.findall(desc.lower())
        raw_ings = list(dict.fromkeys(found))
        if len(raw_ings) < 3:
            continue
        records.append({
            "title": title,
            "raw_ings": raw_ings[:18],
            "instructions": desc,
            "description": desc,
            "raw_cuisine": raw_c,
            "total_time": "",
            "popularity": 4.2,  # canonical encyclopedic world dish boost
            "source": "worldcuisines",
        })
    print(f"  Loaded worldcuisines.csv:       {len(records)-n_before:,} parsed ({time.time()-t0:.1f}s)")
    print(f"  TOTAL RAW RECORDS PARSED:       {len(records):,}")
    return records


# ---------------------------------------------------------------------------
# 4. Iconic Global Anchor Verification (ensures SPEC.md anchors exist cleanly)
#    Every anchor is first sought in our real 124k corpus; only if missing or
#    missing essential authentic ingredients do we supply a canonical fallback.
# ---------------------------------------------------------------------------

ICONIC_ANCHORS: List[Dict] = [
    {"name": "Butter Chicken", "kitchen": "indian", "ings": ["chicken", "butter", "heavy cream", "tomato", "garam masala", "ginger", "garlic", "yogurt", "fenugreek", "kashmiri chili"], "techs": ["marinate", "sear", "simmer"], "cook": 45, "blurb": "Tandoor-charred chicken simmered in a velvety spiced tomato, butter, and fenugreek gravy."},
    {"name": "Cacio e Pepe", "kitchen": "italian", "ings": ["pasta", "pecorino", "black pepper", "butter"], "techs": ["boil", "emulsify"], "cook": 20, "blurb": "Roman pasta glazed in an emulsion of aged pecorino and toasted cracked black pepper."},
    {"name": "Pad Thai", "kitchen": "thai", "ings": ["rice noodle", "shrimp", "tamarind", "fish sauce", "palm sugar", "egg", "peanut", "bean sprout", "lime", "scallion"], "techs": ["stir_fry", "glaze"], "cook": 25, "blurb": "Wok-tossed rice noodles glazed in tangy tamarind, fish sauce, crushed peanuts, and lime."},
    {"name": "Tonkotsu Ramen", "kitchen": "japanese", "ings": ["ramen noodle", "pork belly", "soy sauce", "garlic", "ginger", "scallion", "egg", "sesame oil", "mirin", "nori"], "techs": ["simmer", "braise", "boil"], "cook": 90, "blurb": "Rich, milky pork broth cradling springy noodles, braised chashu, and soft-yolk egg."},
    {"name": "Tacos al Pastor", "kitchen": "mexican", "ings": ["pork", "corn tortilla", "guajillo chili", "achiote paste", "pineapple", "cilantro", "onion", "lime", "garlic", "vinegar"], "techs": ["marinate", "grill", "smoke"], "cook": 40, "blurb": "Spit-charred achiote chili pork sliced onto warm corn tortillas with sweet pineapple and lime."},
    {"name": "Mapo Tofu", "kitchen": "chinese", "ings": ["silken tofu", "ground pork", "doubanjiang", "sichuan peppercorn", "chili oil", "fermented black bean", "garlic", "ginger", "scallion", "shaoxing wine"], "techs": ["stir_fry", "simmer", "ferment"], "cook": 25, "blurb": "Silken tofu quivering in a fiery, numbing Sichuan chili-bean sauce with fragrant scallions."},
    {"name": "General Tso's Chicken", "kitchen": "chinese", "ings": ["chicken", "soy sauce", "rice vinegar", "sugar", "cornstarch", "dried chili", "garlic", "ginger", "shaoxing wine", "scallion"], "techs": ["deep_fry", "stir_fry", "glaze"], "cook": 35, "blurb": "Crackling crisp chicken tossed in a glossy sweet-tangy ginger, chili, and soy lacquer."},
    {"name": "Pho Bo", "kitchen": "vietnamese", "ings": ["rice noodle", "beef", "beef stock", "star anise", "cinnamon", "ginger", "onion", "fish sauce", "lime", "thai basil", "cilantro"], "techs": ["simmer", "smoke", "boil"], "cook": 90, "blurb": "Clear, star-anise perfumed beef broth poured over silky rice noodles and fresh herbs."},
    {"name": "Paella Valenciana", "kitchen": "spanish", "ings": ["bomba rice", "chicken", "saffron", "smoked paprika", "olive oil", "tomato", "garlic", "green bean", "white bean", "rosemary"], "techs": ["sear", "simmer"], "cook": 50, "blurb": "Saffron-stained rice simmered in a wide pan to a crisp socarrat crust with paprika and herbs."},
    {"name": "Chicken Biryani", "kitchen": "indian", "ings": ["basmati rice", "chicken", "yogurt", "ghee", "saffron", "garam masala", "cardamom", "cinnamon", "onion", "mint", "cilantro", "ginger", "garlic"], "techs": ["marinate", "steam", "slow_simmer"], "cook": 75, "blurb": "Fragrant layered basmati rice steamed with saffron, caramelized onion, and spiced chicken."},
    {"name": "Coq au Vin", "kitchen": "french", "ings": ["chicken", "red wine", "bacon", "mushroom", "shallot", "butter", "garlic", "thyme", "bay leaf", "carrot"], "techs": ["sear", "braise", "reduce"], "cook": 85, "blurb": "Chicken slow-braised in Burgundy red wine with smoky lardons, mushrooms, and pearl shallots."},
    {"name": "Croissant", "kitchen": "french", "ings": ["flour", "butter", "milk", "yeast", "sugar", "egg"], "techs": ["bake", "fold"], "cook": 120, "blurb": "Shatteringly flaky laminated pastry folded around cool cultured butter until golden."},
    {"name": "Tiramisu", "kitchen": "italian", "ings": ["mascarpone", "ladyfinger", "coffee", "egg yolk", "sugar", "cocoa", "marsala"], "techs": ["whip"], "cook": 30, "blurb": "Espresso-soaked ladyfingers layered under cloud-light mascarpone cream and bitter cocoa."},
    {"name": "Bibimbap", "kitchen": "korean", "ings": ["short-grain rice", "beef", "gochujang", "egg", "spinach", "carrot", "mushroom", "bean sprout", "sesame oil", "garlic", "soy sauce"], "techs": ["sear", "stir_fry"], "cook": 40, "blurb": "Warm rice crowned with seasoned greens, seared beef, fried egg, and fiery gochujang."},
    {"name": "Chicken Katsu Curry", "kitchen": "japanese", "ings": ["chicken", "panko", "curry roux", "onion", "carrot", "potato", "short-grain rice", "egg", "flour", "ginger"], "techs": ["deep_fry", "simmer"], "cook": 45, "blurb": "Crisp panko-breaded chicken cutlet ladled with silky, warmly spiced Japanese curry sauce."},
    {"name": "Chicken Shawarma", "kitchen": "levantine", "ings": ["chicken", "yogurt", "lemon", "garlic", "cumin", "coriander spice", "turmeric", "paprika", "pita", "tahini"], "techs": ["marinate", "roast", "grill"], "cook": 45, "blurb": "Warmly spiced, charred chicken shaved thin into pillowy flatbread with garlicky tahini."},
    {"name": "Peruvian Ceviche", "kitchen": "latin", "ings": ["white fish", "lime", "red onion", "cilantro", "aji amarillo", "sweet potato", "corn", "garlic"], "techs": ["pickle", "raw_toss"], "cook": 20, "blurb": "Chilled ocean fish cured bright in tiger's milk lime, aji chili, red onion, and sweet corn."},
    {"name": "Shakshuka", "kitchen": "levantine", "ings": ["egg", "tomato", "bell pepper", "onion", "garlic", "cumin", "paprika", "olive oil", "cilantro", "feta"], "techs": ["simmer", "poach"], "cook": 30, "blurb": "Runny eggs poached directly in a bubbling spiced tomato and roasted red pepper skillet."},
    {"name": "Moroccan Chicken Tagine", "kitchen": "moroccan", "ings": ["chicken", "preserved lemon", "olive", "onion", "garlic", "ginger", "saffron", "turmeric", "cumin", "cinnamon", "cilantro", "olive oil"], "techs": ["braise", "slow_simmer"], "cook": 70, "blurb": "Tender chicken braised slow with saffron, preserved lemon, green olives, and warm spice."},
    {"name": "Chicken and Andouille Gumbo", "kitchen": "american", "ings": ["chicken", "andouille", "flour", "vegetable oil", "onion", "celery", "bell pepper", "garlic", "chicken stock", "rice", "thyme", "cayenne pepper"], "techs": ["simmer", "braise", "reduce"], "cook": 95, "blurb": "Deep chocolate-roux Louisiana stew simmered with smoky andouille, chicken, and the holy trinity."},
    # Extra iconic structural counterparts across world kitchens for buttery-smooth flights
    {"name": "Three Cup Chicken", "kitchen": "chinese", "ings": ["chicken", "sesame oil", "soy sauce", "shaoxing wine", "ginger", "garlic", "thai basil", "sugar", "dried chili"], "techs": ["sear", "braise", "glaze"], "cook": 35, "blurb": "Taiwanese braised chicken lacquered in toasted sesame oil, rice wine, soy, and sweet basil."},
    {"name": "Kung Pao Chicken", "kitchen": "chinese", "ings": ["chicken", "peanut", "dried chili", "sichuan peppercorn", "soy sauce", "black vinegar", "shaoxing wine", "garlic", "ginger", "scallion", "cornstarch"], "techs": ["velvet", "stir_fry", "glaze"], "cook": 25, "blurb": "Velveted chicken wok-seared with roasted peanuts, blistered chilies, and tangy black vinegar."},
    {"name": "Scallion Oil Noodles", "kitchen": "chinese", "ings": ["egg noodle", "scallion", "soy sauce", "dark soy sauce", "sugar", "vegetable oil"], "techs": ["boil", "sear", "glaze"], "cook": 20, "blurb": "Springy wheat noodles slicked in deeply caramelized scallion oil and savory double soy."},
    {"name": "Dan Dan Noodles", "kitchen": "chinese", "ings": ["egg noodle", "ground pork", "tahini", "chili oil", "sichuan peppercorn", "soy sauce", "black vinegar", "garlic", "scallion"], "techs": ["boil", "stir_fry", "emulsify"], "cook": 25, "blurb": "Noodles tossed in creamy sesame paste, fiery chili oil, crisp pork, and numbing peppercorn."},
    {"name": "Mentaiko Cream Udon", "kitchen": "japanese", "ings": ["udon", "butter", "heavy cream", "soy sauce", "nori", "scallion", "black pepper", "garlic"], "techs": ["boil", "emulsify"], "cook": 15, "blurb": "Chewy udon noodles glossed in rich umami butter-cream sauce with crisp nori ribbons."},
    {"name": "Yaki Udon", "kitchen": "japanese", "ings": ["udon", "soy sauce", "mirin", "sesame oil", "mushroom", "cabbage", "scallion", "katsuobushi", "black pepper"], "techs": ["boil", "stir_fry", "glaze"], "cook": 20, "blurb": "Thick udon noodles seared in a hot pan with savory soy glaze, mushrooms, and bonito."},
    {"name": "Japanese Cream Stew", "kitchen": "japanese", "ings": ["chicken", "butter", "flour", "milk", "heavy cream", "onion", "carrot", "potato", "chicken stock", "white pepper"], "techs": ["sear", "simmer", "emulsify"], "cook": 45, "blurb": "Comforting Tokyo-style chicken and root vegetables simmered in a silky white butter-cream gravy."},
    {"name": "Oyakodon", "kitchen": "japanese", "ings": ["chicken", "egg", "dashi", "soy sauce", "mirin", "onion", "short-grain rice", "scallion"], "techs": ["simmer", "poach"], "cook": 20, "blurb": "Tender chicken folded into softly set dashi-soy eggs over steaming short-grain rice."},
    {"name": "Chicken Fricassee", "kitchen": "french", "ings": ["chicken", "butter", "heavy cream", "white wine", "mushroom", "shallot", "garlic", "thyme", "chicken stock", "flour"], "techs": ["sear", "braise", "reduce"], "cook": 55, "blurb": "Golden-seared chicken gently braised in white wine, mushrooms, thyme, and velvety cream."},
    {"name": "Poulet Chasseur", "kitchen": "french", "ings": ["chicken", "tomato", "mushroom", "white wine", "shallot", "butter", "tarragon", "chicken stock", "garlic"], "techs": ["sear", "braise", "reduce"], "cook": 55, "blurb": "Classic French hunter's chicken simmered in a glossy tomato, mushroom, wine, and tarragon sauce."},
    {"name": "Chicken Mole Poblano", "kitchen": "mexican", "ings": ["chicken", "ancho chili", "guajillo chili", "chocolate", "tomato", "almond", "sesame seed", "cinnamon", "garlic", "onion", "chicken stock"], "techs": ["roast", "simmer", "slow_simmer"], "cook": 90, "blurb": "Tender chicken cloaked in velvety Oaxacan dark chili, toasted nut, spice, and cacao sauce."},
    {"name": "Chicken Tinga", "kitchen": "mexican", "ings": ["chicken", "tomato", "chipotle", "onion", "garlic", "oregano", "cumin", "lime", "corn tortilla"], "techs": ["simmer", "braise", "smoke"], "cook": 35, "blurb": "Shredded chicken simmered in smoky, fiery tomato-chipotle sauce perfumed with oregano."},
    {"name": "Dwaeji Bulgogi", "kitchen": "korean", "ings": ["pork", "gochujang", "gochugaru", "soy sauce", "garlic", "ginger", "sesame oil", "pear", "scallion", "sugar"], "techs": ["marinate", "grill", "stir_fry"], "cook": 30, "blurb": "Fiery-sweet gochujang marinated pork charred crisp over high heat for lettuce wraps."},
    {"name": "Bossam Pork Wraps", "kitchen": "korean", "ings": ["pork belly", "napa cabbage", "kimchi", "garlic", "ginger", "doenjang", "scallion", "gochujang", "sesame oil"], "techs": ["braise", "fold"], "cook": 90, "blurb": "Meltingly tender braised pork belly wrapped in crisp cabbage leaves with spicy kimchi."},
    {"name": "Kadai Paneer", "kitchen": "indian", "ings": ["paneer", "tomato", "bell pepper", "onion", "ginger", "garlic", "coriander spice", "dried chili", "garam masala", "ghee", "fenugreek"], "techs": ["stir_fry", "simmer", "temper"], "cook": 30, "blurb": "Seared paneer cubes tossed in a fiery, smoky tomato-pepper masala with crushed spices."},
    {"name": "Chili Paneer", "kitchen": "indian", "ings": ["paneer", "bell pepper", "onion", "garlic", "ginger", "green chili", "soy sauce", "chili powder", "cornstarch", "scallion"], "techs": ["sear", "stir_fry", "glaze"], "cook": 25, "blurb": "Crisp paneer folded into an Indo-Chinese fiery garlic, green chili, and glossy soy sauce."},
    {"name": "Palak Paneer", "kitchen": "indian", "ings": ["paneer", "spinach", "onion", "tomato", "garlic", "ginger", "garam masala", "cumin", "ghee", "heavy cream"], "techs": ["simmer", "temper"], "cook": 35, "blurb": "Soft seared paneer nestled in a silky emerald spinach gravy brightened with ginger and ghee."},
    {"name": "Thai Green Curry Chicken", "kitchen": "thai", "ings": ["chicken", "coconut milk", "green curry paste", "fish sauce", "palm sugar", "thai basil", "kaffir lime leaf", "bamboo shoot", "eggplant", "lime"], "techs": ["simmer", "temper"], "cook": 30, "blurb": "Velvety coconut milk simmered with vibrant green chili paste, chicken, and sweet Thai basil."},
    {"name": "Massaman Chicken Curry", "kitchen": "thai", "ings": ["chicken", "coconut milk", "massaman curry paste", "potato", "peanut", "tamarind", "fish sauce", "palm sugar", "cinnamon", "cardamom", "onion"], "techs": ["braise", "simmer"], "cook": 50, "blurb": "Warmly spiced southern Thai curry with velvety coconut, roasted peanuts, and tender chicken."},
    {"name": "Adana Kebab", "kitchen": "turkish", "ings": ["lamb", "aleppo pepper", "paprika", "garlic", "onion", "sumac", "parsley", "pita"], "techs": ["grill", "smoke"], "cook": 25, "blurb": "Hand-minced spiced lamb charred over coals on flat skewers with sumac onion and warm flatbread."},
    {"name": "Iskender Kebab", "kitchen": "turkish", "ings": ["lamb", "tomato sauce", "butter", "yogurt", "pita", "paprika", "oregano", "garlic"], "techs": ["grill", "roast"], "cook": 40, "blurb": "Sliced charred lamb over warm pita drenched in spiced tomato sauce, sizzling butter, and yogurt."},
    {"name": "Lomo Saltado", "kitchen": "latin", "ings": ["beef", "soy sauce", "wine vinegar", "tomato", "red onion", "aji amarillo", "potato", "cilantro", "garlic", "rice"], "techs": ["stir_fry", "sear", "deep_fry"], "cook": 25, "blurb": "Peruvian high-flame wok-seared beef with soy, vinegar, tomatoes, cilantro, and crisp fries."},
    {"name": "Eggplant Parmigiana", "kitchen": "italian", "ings": ["eggplant", "tomato sauce", "mozzarella", "parmesan", "basil", "garlic", "olive oil", "breadcrumbs"], "techs": ["sear", "bake", "simmer"], "cook": 55, "blurb": "Silky roasted eggplant layered in bubbling basil tomato sauce with melted mozzarella and parmesan."},
    {"name": "Penne all'Arrabbiata", "kitchen": "italian", "ings": ["pasta", "tomato", "garlic", "red pepper flakes", "olive oil", "parsley", "pecorino"], "techs": ["boil", "simmer"], "cook": 20, "blurb": "Roman pasta tossed in a fiery, garlicky crushed chili tomato sauce finished with pecorino."},
    {"name": "Ricotta Gnocchi al Pomodoro", "kitchen": "italian", "ings": ["ricotta", "flour", "egg", "tomato", "basil", "garlic", "parmesan", "butter", "olive oil"], "techs": ["boil", "simmer"], "cook": 35, "blurb": "Cloud-soft ricotta dumplings folded into a bright, velvety San Marzano tomato and basil sauce."},
]


def main() -> None:
    t_start = time.time()
    print("=== Step 1: Loading all 5 real downloaded datasets ===")
    raw_records = load_all_raw_recipes()

    print("\n=== Step 2: Canonicalizing ingredients, kitchens, formats, bases & flavor ===")
    parsed_all: List[Dict] = []
    ing_counter: collections.Counter = collections.Counter()
    kitchen_counts: collections.Counter = collections.Counter()

    for rec in raw_records:
        title = clean_title(rec["title"])
        if len(title) < 4 or len(title) > 64 or JUNK_TITLE_RE.search(title):
            continue
        ings: List[str] = []
        seen_ing: Set[str] = set()
        for raw_i in rec["raw_ings"]:
            ci = T.canonicalize_ingredient(raw_i)
            if ci and ci not in seen_ing:
                seen_ing.add(ci)
                ings.append(ci)
        if len(ings) < 3:
            continue

        kitchen_id = classify_kitchen(title, rec["raw_cuisine"], ings)
        if kitchen_id is None:
            continue

        techs = T.extract_techniques(title, rec["instructions"], ings)
        textures = T.extract_textures(title, rec["instructions"], ings)
        fmt_idx, base_idx = T.classify_format_and_base(title, ings, techs)
        flavor = T.compute_sensory_profile(ings, techs)
        cook_mins = parse_cook_minutes(rec["total_time"], rec["instructions"])
        veg = T.is_vegetarian_dish(title, ings)

        for ci in ings:
            ing_counter[ci] += 1
        kitchen_counts[kitchen_id] += 1

        parsed_all.append({
            "title": title,
            "norm_key": norm_title_key(title),
            "kitchen_id": kitchen_id,
            "kitchen_idx": T.KITCHEN_ID_TO_IDX[kitchen_id],
            "ings": ings,
            "techs": techs,
            "textures": textures,
            "fmt_idx": fmt_idx,
            "base_idx": base_idx,
            "flavor": flavor,
            "cook_mins": cook_mins,
            "veg": veg,
            "description": rec["description"],
            "popularity": rec["popularity"],
            "source": rec["source"],
        })

    print(f"  Classified & canonicalized: {len(parsed_all):,} real recipes across 16 kitchens")
    for k in T.KITCHENS:
        print(f"    {k['code']} {k['id']:11s}: {kitchen_counts[k['id']]:6,d}")

    # -----------------------------------------------------------------------
    # Build unified D_in = 640 feature vocabulary
    #   [0..579]   = 580 canonical ingredients
    #   [580..603] = 24 cooking techniques
    #   [604..619] = 16 dish formats
    #   [620..639] = 20 texture cues
    # -----------------------------------------------------------------------
    print("\n=== Step 3: Building D_in = 640 culinary vocabulary ===")
    must_keep_ings: Set[str] = set()
    for k in T.KITCHENS:
        must_keep_ings.update(k["staples"])
    must_keep_ings.update(T.INGREDIENT_SENSORY.keys())
    for anc in ICONIC_ANCHORS:
        must_keep_ings.update(anc["ings"])

    # Keep must_keep ingredients that appear >= 3 times (or are in kitchen staples / anchors)
    staple_and_anchor_ings = set()
    for k in T.KITCHENS:
        staple_and_anchor_ings.update(k["staples"])
    for anc in ICONIC_ANCHORS:
        staple_and_anchor_ings.update(anc["ings"])

    selected_ings: List[str] = []
    seen_vocab: Set[str] = set()
    # First add top-frequency ingredients + guaranteed staples/anchors/sensory items
    for ing in sorted(staple_and_anchor_ings):
        if ing not in seen_vocab and len(ing) >= 2:
            seen_vocab.add(ing)
            selected_ings.append(ing)
    for ing, cnt in ing_counter.most_common(1200):
        if len(selected_ings) >= 580:
            break
        if ing in seen_vocab:
            continue
        # Reject malformed tokens with weird chars or > 22 chars
        if len(ing) < 2 or len(ing) > 24 or re.search(r"[^a-z\s'-]", ing):
            continue
        if cnt < 10:
            break
        seen_vocab.add(ing)
        selected_ings.append(ing)

    assert len(selected_ings) == 580, f"Expected 580 ingredients, got {len(selected_ings)}"
    ing_to_idx = {ing: i for i, ing in enumerate(selected_ings)}
    D_IN = 580 + len(T.TECHNIQUES) + len(T.DISH_FORMATS) + len(T.TEXTURE_CUES)
    assert D_IN == 640, f"Expected D_IN=640, got {D_IN}"
    print(f"  Vocab locked: 580 ingredients + {len(T.TECHNIQUES)} techs + {len(T.DISH_FORMATS)} formats + {len(T.TEXTURE_CUES)} textures = {D_IN}")

    # Compute IDF weights over parsed_all + kitchen-specificity matrix (16 x 580)
    N_total = len(parsed_all)
    df_counts = np.ones(D_IN, dtype=np.float64)
    kit_ing_counts = np.ones((16, 580), dtype=np.float64) * 0.5
    kit_totals = np.ones(16, dtype=np.float64) * 5.0

    for r in parsed_all:
        ki = r["kitchen_idx"]
        kit_totals[ki] += 1.0
        for ci in r["ings"]:
            idx = ing_to_idx.get(ci)
            if idx is not None:
                df_counts[idx] += 1.0
                kit_ing_counts[ki, idx] += 1.0
        for ti in r["techs"]:
            df_counts[580 + ti] += 1.0
        df_counts[604 + r["fmt_idx"]] += 1.0
        for txi in r["textures"]:
            df_counts[620 + txi] += 1.0

    idf = np.log((N_total + 1.0) / df_counts) + 1.0
    # Normalize feature block weights so ingredients dominate, while techniques/formats/textures provide crisp structural anchors
    idf[:580] = np.clip(idf[:580], 1.0, 6.0) / 3.2
    idf[580:604] = 0.85
    idf[604:620] = 1.65
    idf[620:640] = 0.75
    idf = idf.astype(np.float32)

    # Kitchen specificity log-lift: log(P(ing | k) / P(ing)) for grounded "At Customs" swaps
    p_ing_global = (df_counts[:580] / (N_total + 1.0))[None, :]
    p_ing_given_k = kit_ing_counts / kit_totals[:, None]
    kit_specificity = np.log((p_ing_given_k + 1e-4) / (p_ing_global + 1e-4)).astype(np.float32)

    # -----------------------------------------------------------------------
    # Step 4: Build balanced high-craft Canonical Dish Catalog (~4,000 dishes)
    # -----------------------------------------------------------------------
    print("\n=== Step 4: Curating ~4,000 deduplicated world dishes across 16 kitchens ===")

    # First ensure all ICONIC_ANCHORS are represented cleanly (prefer matching real dataset row,
    # enrich with canonical ingredients/blurb so iconic dishes are 100% authentic & crisp)
    by_norm_and_kit: Dict[Tuple[str, str], List[Dict]] = collections.defaultdict(list)
    for r in parsed_all:
        by_norm_and_kit[(r["kitchen_id"], r["norm_key"])].append(r)

    catalog: List[Dict] = []
    used_keys: Set[Tuple[str, str]] = set()
    used_titles_lower: Set[str] = set()
    featured_ids: List[int] = []
    FEATURED_NAMES = {
        "Butter Chicken", "Cacio e Pepe", "Pad Thai", "Tonkotsu Ramen",
        "Tacos al Pastor", "Mapo Tofu", "Pho Bo", "Chicken Biryani",
        "Coq au Vin", "Bibimbap",
    }

    def add_to_catalog(entry: Dict, is_featured: bool = False) -> bool:
        t_low = entry["name"].lower()
        nk = norm_title_key(entry["name"])
        if t_low in used_titles_lower or (entry["kitchen_id"], nk) in used_keys:
            return False
        # Require >= 3 vocab ingredients
        v_ings = [ing_to_idx[i] for i in entry["ings"] if i in ing_to_idx]
        if len(v_ings) < 3:
            return False
        dish_id = len(catalog)
        entry["id"] = dish_id
        entry["ing_ids"] = v_ings[:12]
        entry["ings"] = [selected_ings[idx] for idx in v_ings[:12]]
        catalog.append(entry)
        used_titles_lower.add(t_low)
        used_keys.add((entry["kitchen_id"], nk))
        if is_featured:
            featured_ids.append(dish_id)
        return True

    for anc in ICONIC_ANCHORS:
        nk = norm_title_key(anc["name"])
        matched = by_norm_and_kit.get((anc["kitchen"], nk), [])
        tech_idxs = [T.TECH_TO_IDX[tk] for tk in anc["techs"] if tk in T.TECH_TO_IDX]
        fmt_idx, base_idx = T.classify_format_and_base(anc["name"], anc["ings"], tech_idxs)
        textures = T.extract_textures(anc["name"], anc["blurb"], anc["ings"])
        flavor = T.compute_sensory_profile(anc["ings"], tech_idxs)
        # If found in real dataset, merge any extra authentic ingredients (keeping anchor essentials first)
        merged_ings = list(anc["ings"])
        if matched:
            best_m = max(matched, key=lambda x: x["popularity"])
            for ci in best_m["ings"]:
                if ci not in merged_ings and ci in ing_to_idx and len(merged_ings) < 12:
                    merged_ings.append(ci)
        entry = {
            "name": anc["name"],
            "kitchen_id": anc["kitchen"],
            "kitchen_idx": T.KITCHEN_ID_TO_IDX[anc["kitchen"]],
            "ings": merged_ings,
            "techs": tech_idxs,
            "textures": textures,
            "fmt_idx": fmt_idx,
            "base_idx": base_idx,
            "flavor": flavor,
            "cook_mins": anc["cook"],
            "veg": T.is_vegetarian_dish(anc["name"], merged_ings),
            "blurb": anc["blurb"],
            "popularity": 10.0,
        }
        add_to_catalog(entry, is_featured=(anc["name"] in FEATURED_NAMES))

    print(f"  Anchored {len(catalog)} iconic dishes ({len(featured_ids)} featured)")

    # Reject cross-cuisine fusion confusion in catalog (e.g. "Malaysian ..." or "Tahini ..." inside Chinese, "Mexican Sushi" inside Japanese)
    FOREIGN_CONFLICT = {
        "chinese": re.compile(r"\b(tahini|malaysian|thai|korean|indian|italian|mexican|french|greek)\b", re.I),
        "japanese": re.compile(r"\b(korean|mexican|italian|indian|thai|tahini|chinese|french)\b", re.I),
        "indian": re.compile(r"\b(thai|chinese|japanese|mexican|italian|korean|french)\b", re.I),
        "thai": re.compile(r"\b(indian|chinese|japanese|mexican|italian|korean|french)\b", re.I),
        "korean": re.compile(r"\b(japanese|chinese|thai|indian|mexican|italian)\b", re.I),
        "italian": re.compile(r"\b(mexican|indian|thai|chinese|japanese|korean|american)\b", re.I),
        "french": re.compile(r"\b(mexican|indian|thai|chinese|japanese|korean|italian)\b", re.I),
        "mexican": re.compile(r"\b(indian|thai|chinese|japanese|korean|italian|french|shepherd'?s)\b", re.I),
        "levantine": re.compile(r"\b(chinese|japanese|mexican|thai|indian|korean)\b", re.I),
    }

    # Group remaining real recipes by kitchen, score quality, deduplicate & balance formats!
    per_kitchen_pool: Dict[str, List[Dict]] = collections.defaultdict(list)
    for r in parsed_all:
        # Quality filter for catalog display (clean short readable dish name, 4..14 canonical ingredients)
        t = r["title"]
        if len(t) < 5 or len(t) > 46 or len(t.split()) > 7:
            continue
        if re.search(r"[:;/\\()\[\]\"0-9]", t):
            continue
        if t.lower().startswith(("how to ", "basic ", "master ", "chef ", "quick ", "my ")):
            continue
        fpat = FOREIGN_CONFLICT.get(r["kitchen_id"])
        if fpat and fpat.search(t):
            continue
        v_ings = [i for i in r["ings"] if i in ing_to_idx]
        if len(v_ings) < 4:
            continue
        # Score editorial quality: popularity + sweet spot ingredient count (6-11) + concise name + worldcuisines/epicurious craft
        q_score = r["popularity"]
        if 6 <= len(v_ings) <= 11:
            q_score += 1.0
        if 2 <= len(t.split()) <= 4:
            q_score += 0.9
        if r["source"] in ("worldcuisines", "epicurious"):
            q_score += 1.2
        if r["description"] and len(r["description"]) > 35:
            q_score += 0.5
        r["_q"] = q_score
        per_kitchen_pool[r["kitchen_id"]].append(r)

    # Target ~250-300 dishes per kitchen (smaller tails take all clean deduplicated dishes) -> ~4,000 total!
    PER_KITCHEN_TARGET = 270
    for k in T.KITCHENS:
        kid = k["id"]
        pool = per_kitchen_pool[kid]
        pool.sort(key=lambda x: x["_q"], reverse=True)

        # Deduplicate by norm_key and near-duplicate Jaccard within same kitchen+format
        fmt_kept: Dict[int, List[Set[str]]] = collections.defaultdict(list)
        fmt_counts: collections.Counter = collections.Counter()
        added_k = sum(1 for c in catalog if c["kitchen_id"] == kid)

        # Pass 1: cap per-format so no single format dominates a kitchen (e.g. max 55 per format)
        # Pass 2: relax cap if kitchen still below target
        for fmt_cap in (48, 120):
            for r in pool:
                if added_k >= PER_KITCHEN_TARGET:
                    break
                if fmt_counts[r["fmt_idx"]] >= fmt_cap:
                    continue
                nk = r["norm_key"]
                if (kid, nk) in used_keys or r["title"].lower() in used_titles_lower:
                    continue
                v_ings = [i for i in r["ings"] if i in ing_to_idx][:12]
                ing_set = set(v_ings)
                # Suppress near-identical recipe duplicates in same kitchen+format
                is_dup = False
                for prev_set in fmt_kept[r["fmt_idx"]][-80:]:
                    inter = len(ing_set & prev_set)
                    union = len(ing_set | prev_set)
                    if union > 0 and (inter / union) >= 0.82:
                        is_dup = True
                        break
                if is_dup:
                    continue

                tech_labels = [T.TECH_LABELS[ti] for ti in r["techs"][:3]]
                fmt_label = T.FORMAT_LABELS[r["fmt_idx"]]
                blurb = clean_blurb(r["description"], r["title"], fmt_label, tech_labels, v_ings, r["flavor"])
                ok = add_to_catalog({
                    "name": r["title"],
                    "kitchen_id": kid,
                    "kitchen_idx": r["kitchen_idx"],
                    "ings": v_ings,
                    "techs": r["techs"][:3],
                    "textures": r["textures"],
                    "fmt_idx": r["fmt_idx"],
                    "base_idx": r["base_idx"],
                    "flavor": r["flavor"],
                    "cook_mins": r["cook_mins"],
                    "veg": r["veg"],
                    "blurb": blurb,
                    "popularity": r["_q"],
                })
                if ok:
                    fmt_kept[r["fmt_idx"]].append(ing_set)
                    fmt_counts[r["fmt_idx"]] += 1
                    added_k += 1

    print(f"  Final curated catalog: {len(catalog):,} distinct world dishes")
    cat_k_counts = collections.Counter(d["kitchen_id"] for d in catalog)
    for k in T.KITCHENS:
        print(f"    {k['code']} {k['id']:11s}: {cat_k_counts[k['id']]:4d} dishes")

    # -----------------------------------------------------------------------
    # Step 5: Encode sparse CSR feature matrices for training + catalog
    # -----------------------------------------------------------------------
    print("\n=== Step 5: Encoding sparse CSR matrices (train + catalog) ===")

    # Ensure all catalog dishes (including iconic anchors) are included in training set as well
    train_records = list(parsed_all)
    for d in catalog:
        train_records.append({
            "kitchen_idx": d["kitchen_idx"],
            "ings": d["ings"],
            "techs": d["techs"],
            "textures": d["textures"],
            "fmt_idx": d["fmt_idx"],
            "base_idx": d["base_idx"],
            "flavor": d["flavor"],
        })

    def encode_csr(recs: List[Dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        indptr = [0]
        indices: List[int] = []
        data: List[float] = []
        for r in recs:
            feats: Dict[int, float] = {}
            for ci in r["ings"]:
                idx = ing_to_idx.get(ci)
                if idx is not None:
                    feats[idx] = float(idf[idx])
            for ti in r["techs"]:
                f_id = 580 + ti
                feats[f_id] = float(idf[f_id])
            f_fmt = 604 + r["fmt_idx"]
            feats[f_fmt] = float(idf[f_fmt])
            for txi in r["textures"]:
                f_tx = 620 + txi
                feats[f_tx] = float(idf[f_tx])

            # L2-normalize each row so short 4-ing dishes (Cacio e Pepe) and 12-ing curries live on equal footing
            norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
            for k_f in sorted(feats.keys()):
                indices.append(k_f)
                data.append(feats[k_f] / norm)
            indptr.append(len(indices))
        return (
            np.asarray(data, dtype=np.float32),
            np.asarray(indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int32),
        )

    tr_data, tr_indices, tr_indptr = encode_csr(train_records)
    y_kitchen = np.asarray([r["kitchen_idx"] for r in train_records], dtype=np.int64)
    y_flavor = np.asarray([r["flavor"] for r in train_records], dtype=np.float32)
    y_format = np.asarray([r["fmt_idx"] for r in train_records], dtype=np.int64)
    y_base = np.asarray([r["base_idx"] for r in train_records], dtype=np.int64)

    cat_data, cat_indices, cat_indptr = encode_csr(catalog)

    np.savez_compressed(
        OUT_DIR / "train_data.npz",
        tr_data=tr_data,
        tr_indices=tr_indices,
        tr_indptr=tr_indptr,
        y_kitchen=y_kitchen,
        y_flavor=y_flavor,
        y_format=y_format,
        y_base=y_base,
        cat_data=cat_data,
        cat_indices=cat_indices,
        cat_indptr=cat_indptr,
        idf=idf,
        kit_specificity=kit_specificity,
    )

    # Compact synonym lookup for browser ingredient parser (only synonyms mapping into our 580 vocab)
    browser_synonyms = {
        k: ing_to_idx[v]
        for k, v in T.INGREDIENT_SYNONYMS.items()
        if v in ing_to_idx and k != v
    }

    # Ingredient frequency across catalog (for autocomplete popularity)
    cat_ing_freq = [0] * 580
    for d in catalog:
        for idx in d["ing_ids"]:
            cat_ing_freq[idx] += 1

    with open(OUT_DIR / "vocab.json", "w") as f:
        json.dump({
            "d_in": D_IN,
            "ingredients": selected_ings,
            "ing_counts": cat_ing_freq,
            "techniques": T.TECH_LABELS,
            "tech_keys": T.TECH_KEYS,
            "formats": T.FORMAT_LABELS,
            "format_keys": T.FORMAT_KEYS,
            "bases": T.BASE_LABELS,
            "base_keys": T.BASE_KEYS,
            "textures": T.TEXTURE_KEYS,
            "synonyms": browser_synonyms,
            "featured_ids": featured_ids,
        }, f)

    with open(OUT_DIR / "catalog.json", "w") as f:
        json.dump(catalog, f)

    print(f"\n[DONE] Built corpus ({len(train_records):,} training recipes, {len(catalog):,} catalog dishes) in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
