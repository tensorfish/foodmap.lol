"""
Comprehensive Authenticity & Quality Audit of foodmap.lol atlas.json (V6: 33,780 dishes, 130 countries, 206 leaves)
and raw scraped corpora (scraped_v4/v5/v6.jsonl).

Outputs detailed JSON stats to ml/audit_atlas_v6_results.json and prints a structured summary.
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

BASE_DIR = Path(__file__).resolve().parent
ATLAS_PATH = BASE_DIR.parent / "app" / "public" / "model" / "atlas.json"
HIER_PATH = BASE_DIR / "WORLD_HIERARCHY_V6.json"
RAW_DIR = BASE_DIR / "raw"

# ---------------------------------------------------------------------------
# 1. Spam / Clickbait / Diet / Appliance / Possessive Patterns
# ---------------------------------------------------------------------------

CLICKBAIT_SPEED_RE = re.compile(
    r"\b("
    r"speedy|quick|quickest|easy|easiest|super easy|ultra easy|simple|simplest|"
    r"best ever|world'?s best|best[- ]|ultimate|perfect|to die for|amazing|awesome|"
    r"incredible|insane|killer|crazy good|mouthwatering|scrumptious|yummy|delicious|"
    r"foolproof|no[- ]fail|fail[- ]proof|crowd[- ]pleasing|crowd pleaser|family[- ]favorite|"
    r"weeknight|busy[- ]day|lazy|cheater|shortcut|hack|copycat|fakeaway|knock[- ]off|"
    r"restaurant[- ]style|better than takeout|better than|magic|miracle|heavenly|addictive|"
    r"crack\b|marry me|divorce|funeral|million dollar|dump[- ]and[- ]|dump\b|"
    r"one[- ]pot|one[- ]pan|one[- ]bowl|sheet[- ]pan|skillet[- ]|30[- ]minute|20[- ]minute|"
    r"15[- ]minute|10[- ]minute|5[- ]minute|45[- ]minute|"
    r"2[- ]ingredient|3[- ]ingredient|4[- ]ingredient|5[- ]ingredient|6[- ]ingredient|7[- ]ingredient|"
    r"no[- ]bake|no[- ]cook|make[- ]ahead|freezer[- ]friendly|meal[- ]prep|budget|everyday|"
    r"homemade|from scratch|award[- ]winning|prize[- ]winning|blue ribbon|secret|famous|"
    r"classic\b|traditional\b|authentic\b"
    r")\b",
    re.IGNORECASE,
)

# Strict subset of severe blog-spam (excluding benign adjectives like "classic", "traditional", "authentic", "homemade")
SEVERE_CLICKBAIT_RE = re.compile(
    r"\b("
    r"speedy|quick|quickest|easy|easiest|super easy|simplest|simple\b|"
    r"best ever|world'?s best|\bbest\b|ultimate|perfect|to die for|amazing|awesome|"
    r"incredible|insane|killer|crazy|mouthwatering|scrumptious|yummy|delicious|"
    r"foolproof|no[- ]fail|crowd[- ]pleasing|weeknight|busy[- ]day|lazy|cheater|shortcut|"
    r"copycat|fakeaway|restaurant[- ]style|better than|magic|miracle|heavenly|addictive|"
    r"crack\b|marry me|divorce|funeral|million dollar|dump\b|"
    r"one[- ]pot|one[- ]pan|one[- ]bowl|sheet[- ]pan|"
    r"\d+[- ]minute|\d+[- ]ingredient|five[- ]ingredient|three[- ]ingredient|four[- ]ingredient|"
    r"no[- ]bake|no[- ]cook|make[- ]ahead|freezer|meal[- ]prep|budget|everyday|"
    r"award[- ]winning|prize[- ]winning|blue ribbon|secret|ridiculously|insanely|seriously|literally|truly|actually|actually good"
    r")\b",
    re.IGNORECASE,
)

DIET_BUZZWORD_RE = re.compile(
    r"\b("
    r"keto|ketogenic|low[- ]carb|low[- ]fat|fat[- ]free|sugar[- ]free|gluten[- ]free|"
    r"dairy[- ]free|grain[- ]free|nut[- ]free|egg[- ]free|oil[- ]free|guilt[- ]free|"
    r"skinny|skinnier|skinniest|lighter|lightened|light\b|healthier|healthy|"
    r"weight[- ]watchers?|ww\b|paleo|whole30|whole 30|vegan|plant[- ]based|"
    r"high[- ]protein|low[- ]cal|low[- ]calorie|clean[- ]eating|slimming|slim\b|"
    r"diabetic|detox|macro[- ]friendly|zero[- ]point|points?\b|diet\b|banting|atkins|south beach|mediterranean diet"
    r")\b",
    re.IGNORECASE,
)

APPLIANCE_SHORTCUT_RE = re.compile(
    r"\b("
    r"instant[- ]pot|crock[- ]?pot|slow[- ]cooker|air[- ]fryer|air[- ]fried|"
    r"thermomix|microwave|pressure[- ]cooker|ninja[- ]foodi|bread[- ]machine|"
    r"rice[- ]cooker|electric[- ]skillet|vitamix|box[- ]mix|cake[- ]mix|canned\b|"
    r"rotisserie|leftover|campbell|velveeta|cool whip|bisquick|jell-?o|kraft|"
    r"pillsbury|ranch packet|taco packet|condensed|miracle whip|hamburger helper|"
    r"how to make|how to cook|foods? to try|recipes? to try|top \d+|guide to"
    r")\b",
    re.IGNORECASE,
)

CULINARY_POSSESSIVE_ALLOW = {
    "shepherd", "hunter", "fisherman", "baker", "devil", "general tso", "tso", "tsao",
    "ploughman", "po", "bird", "lamb", "chef", "king", "queen", "emperor", "sultan",
    "monk", "priest", "widow", "peasant", "cowboy", "rancher", "sailor", "butcher",
    "miller", "farmer", "gardener", "woodcutter", "drunkard", "beggar", "old wives",
    "angel", "saint", "st", "lady", "lord", "duke", "duchess", "prince", "princess",
    "earl", "count", "baron", "governor", "captain", "admiral", "colonel", "sgt",
    "maitre", "grandmother", "baba", "babushka", "nonna", "abuela", "oma",
}

POSSESSIVE_PERSONAL_RE = re.compile(
    r"(?:^|\b)(mom'?s|mama'?s|mommy'?s|dad'?s|daddy'?s|grandma'?s|grandpa'?s|nana'?s|grammy'?s|gramma'?s|"
    r"aunt\s+\w+'?s?|uncle\s+\w+'?s?|my\s+|our\s+|his\s+|her\s+|mrs\.?\s+\w+|mr\.?\s+\w+)\b",
    re.IGNORECASE,
)

ANY_POSSESSIVE_RE = re.compile(r"\b([A-Za-z][A-Za-z\-]{1,16})'s\b")

def has_personal_possessive(title: str) -> bool:
    if POSSESSIVE_PERSONAL_RE.search(title):
        return True
    for m in ANY_POSSESSIVE_RE.finditer(title):
        word = m.group(1).lower()
        if word not in CULINARY_POSSESSIVE_ALLOW and not word.endswith("s"):
            # Check if it's a country/region possessive (e.g. "India's", "Chef's")
            return True
    return False

# Generic Western phrasing detector (patterns like "X Chicken Fillets", "Ground Turkey Or Chicken Patties", "Rolled Chicken", "Baked X", etc.)
GENERIC_WESTERN_RE = re.compile(
    r"^("
    r"(?:baked|roasted|grilled|fried|pan[- ]fried|pan[- ]seared|sauteed|broiled|boiled|steamed|"
    r"poached|stuffed|rolled|crispy|creamy|cheesy|spicy|garlic|lemon|honey|butter|mushroom|"
    r"herb|balsamic|mustard|maple|bbq|barbecue|brown sugar|parmesan|cheddar|bacon|ranch|"
    r"cilantro|lime|orange|teriyaki|sesame|ginger|pepper|onion|tomato|spinach|broccoli|"
    r"ground|shredded|pulled|sliced|chopped|diced|glazed|marinated|braised|stewed|smothered|"
    r"loaded|ultimate|simple|easy|quick|speedy|healthy|skinny|skinnier|low[- ]carb|keto)\s+){1,4}"
    r"(?:chicken|turkey|beef|pork|steak|salmon|fish|shrimp|prawns|lamb|meatballs?|patties|burgers?|"
    r"fillets?|breasts?|thighs?|wings?|legs?|chops?|tenderloin|cutlets?|strips?|bites?|nuggets?|"
    r"casserole|bake|skillet|pasta|noodles?|spaghetti|macaroni|salad|soup|stew|chili|curry|"
    r"rice|potatoes?|carrots?|beans?|peas|corn|broccoli|cauliflower|zucchini|squash|vegetables?|"
    r"veggies|mushrooms?|tacos?|wraps?|sandwiches?|sliders?|panini|toast|muffins?|cookies?|"
    r"bars?|brownies?|cake|pie|tart|bread|loaf|rolls?|biscuits?|pancakes?|waffles?|omelette|eggs?|"
    r"dip|spread|sauce|gravy|dressing|marinade|glaze|bowl|platter|medley|mix|combo)"
    r"(?:\s+(?:with|and|or|in)\s+[\w\s]+)?$",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# 2. Foreign Cuisine / Country Explicit Signal Map (for Wrong-Country Leak Detection)
# ---------------------------------------------------------------------------
# Maps explicit demonym / iconic dish regex -> set of allowed countryIds (ISO2 lowercase)
FOREIGN_SIGNALS: List[Tuple[str, re.Pattern, Set[str]]] = [
    ("Italian", re.compile(r"\b(italian|tuscan|sicilian|neapolitan|venetian|roman\b|milanese|bolognese|carbonara|amatriciana|puttanesca|cacio e pepe|alfredo|lasagn[ae]|ravioli|tortellini|gnocchi|risotto|tiramisu|focaccia|ciabatta|bruschetta|caprese|minestrone|osso ?buco|parmigiana|piccata|marsala|saltimbocca|panna cotta|cannoli|arancini|polenta|pesto|marinara|orecchiette|tagliatelle|fettuccine|penne|rigatoni|spaghetti|linguine|ziti|manicotti|calzone|stromboli|frittata|prosciutto|pancetta)\b", re.I), {"it", "us", "ar", "uy", "ch", "mt", "sm"}),
    ("Mexican/Tex-Mex", re.compile(r"\b(mexican|oaxacan|yucatan|veracruz|jalisco|tex[- ]?mex|enchiladas?|quesadillas?|burritos?|fajitas?|chimichangas?|tamales?|chilaquiles|pozole|menudo|carnitas|al pastor|birria|mole negro|mole poblano|guacamole|pico de gallo|huevos rancheros|tostadas?|flautas?|taquitos?|elote|esquites|sopapillas?|tres leches|chili con carne|nachos|tacos?)\b", re.I), {"mx", "us", "gt", "sv", "hn", "bz", "ni", "cr", "pa", "co", "ve", "ec", "pe", "es"}),
    ("Chinese", re.compile(r"\b(chinese|sichuan|szechuan|cantonese|hunan|shanghai|beijing|peking|hakka|dim sum|chow mein|lo mein|kung pao|mapo tofu|char siu|wonton|dumpling|spring roll|egg roll|general tso|orange chicken|sweet and sour|moo shu|dan dan|congee|xiao long bao|jianbing|hot pot|baozi|mantou|fried rice|chow fun|chop suey)\b", re.I), {"cn", "tw", "hk", "sg", "my", "us", "ca", "au", "pe", "mu", "id", "th", "ph", "vn"}),
    ("Japanese", re.compile(r"\b(japanese|tokyo|osaka|kyoto|hokkaido|okinawa|teriyaki|sushi|sashimi|ramen|udon|soba|tempura|tonkatsu|katsu|yakitori|okonomiyaki|takoyaki|gyoza|onigiri|donburi|oyakodon|katsudon|gyudon|matcha|miso soup|nikujaga|sukiyaki|shabu[- ]shabu|karaage|tamagoyaki|chawanmushi|mochi|dorayaki|unagi)\b", re.I), {"jp", "us", "pe", "br"}),
    ("Korean", re.compile(r"\b(korean|seoul|busan|jeju|kimchi|bulgogi|bibimbap|japchae|tteokbokki|samgyeopsal|galbi|kalbi|sundubu|jjigae|doenjang|gochujang|kimbap|gimbap|pajeon|banchan|dakgalbi|samgyetang|bossam|bingsu|hotteok)\b", re.I), {"kr", "kp", "cn", "uz", "kz"}),
    ("Indian", re.compile(r"\b(indian|punjabi|bengali|gujarati|goan|kerala|kashmiri|hyderabadi|chettinad|mughlai|tandoori|tikka masala|butter chicken|vindaloo|korma|rogan josh|saag paneer|palak paneer|chana masala|dal makhani|biryani|samosa|pakora|bhaji|dosa|idli|uttapam|vada|paratha|naan|chapati|roti|gulab jamun|kheer|rasmalai|jalebi|raita|chutney|paneer|khichdi|aloo gobi|malai kofta)\b", re.I), {"in", "pk", "bd", "lk", "np", "bt", "my", "sg", "gb", "za", "tt", "gy", "fj", "mu", "ke", "tz", "ug", "ae"}),
    ("Thai", re.compile(r"\b(thai|bangkok|chiang mai|isan|pad thai|tom yum|tom kha|massaman|panang|green curry|red curry|som tum|larb|laab|pad see ew|pad kra pao|khao soi|satay|mango sticky rice|khao pad)\b", re.I), {"th", "la", "kh", "mm", "my"}),
    ("Vietnamese", re.compile(r"\b(vietnamese|hanoi|saigon|pho bo|pho ga|\bpho\b|banh mi|banh xeo|bun cha|bun bo hue|goi cuon|com tam|cao lau|bo kho|cha ca|nuoc cham)\b", re.I), {"vn", "la", "kh"}),
    ("French", re.compile(r"\b(french|parisian|provencal|lyonnais|alsatian|breton|norman|coq au vin|boeuf bourguignon|beef bourguignon|ratatouille|bouillabaisse|cassoulet|quiche lorraine|quiche|croissant|crepes?|galette|creme brulee|tarte tatin|clafoutis|souffle|vichyssoise|nicoise|croque monsieur|croque madame|pot[- ]au[- ]feu|blanquette|tartiflette|gratin dauphinois|bechamel|hollandaise|bearnaise|madeleines?|macarons?|profiteroles?|eclairs?|mille[- ]feuille|brioche|baguette)\b", re.I), {"fr", "be", "ch", "ca", "us", "ht", "sn", "ci", "mg", "mu", "vn", "lb", "ma", "dz", "tn"}),
    ("Greek", re.compile(r"\b(greek|athenian|cretan|moussaka|pastitsio|spanakopita|tiropita|souvlaki|gyros?|tzatziki|dolmades|avgolemono|stifado|kleftiko|saganaki|fasolada|taramosalata|galaktoboureko|loukoumades|horiatiki)\b", re.I), {"gr", "cy", "tr", "al", "bg"}),
    ("Spanish", re.compile(r"\b(spanish|catalan|basque|andalusian|galician|valencian|paella|gazpacho|salmorejo|tortilla espanola|patatas bravas|croquetas|jamon|fabada|pisto|alb?ndigas|churros|flan|crema catalana|sangria|espeto|pulpo a la gallega)\b", re.I), {"es", "pt", "mx", "ar", "co", "pe", "cl", "cu", "pr", "do", "ve", "uy", "ec", "bo", "py", "gt", "sv", "hn", "cr", "pa", "ph"}),
    ("German/Austrian", re.compile(r"\b(german|bavarian|austrian|viennese|schnitzel|sauerbraten|bratwurst|currywurst|spatzle|spaetzle|knodel|knoedel|pretzel|brezel|sauerkraut|rouladen|kartoffelsalat|apfelstrudel|strudel|sachertorte|kaiserschmarrn|lebkuchen|stollen|black forest cake|schwarzwalder|goulash)\b", re.I), {"de", "at", "ch", "cz", "hu", "pl", "sk", "si", "hr", "us", "br", "ar", "cl", "na"}),
    ("Turkish", re.compile(r"\b(turkish|istanbul|anatolian|iskender|adana kebab|doner|lahmacun|pide|borek|manti|menemen|imam bayildi|karniyarik|mercimek|baklava|kunefe|lokum|simit|gozleme|kisir|cacik|kofte)\b", re.I), {"tr", "cy", "gr", "az", "am", "ge", "bg", "ba", "rs", "al", "lb", "sy", "iq", "uz", "kz", "kg"}),
    ("Moroccan/Maghreb", re.compile(r"\b(moroccan|marrakech|tagine|tajine|harira|pastilla|bastilla|b'stilla|zaalouk|chermoula|ras el hanout|rfissa|msemen|baghrir|merguez|shakshuka|couscous)\b", re.I), {"ma", "dz", "tn", "ly", "il", "eg", "fr", "sn", "ml"}),
    ("Levantine/Arab", re.compile(r"\b(lebanese|syrian|palestinian|jordanian|iraqi|egyptian|hummus|falafel|shawarma|tabbouleh|fattoush|baba ghanoush|kibbeh|kibbe|mujadara|mansaf|maqluba|musakhan|koshari|ful medames|molokhia|knafeh|maamoul|labneh|za'?atar|manakish|kafta|shish taouk)\b", re.I), {"lb", "sy", "ps", "jo", "il", "eg", "iq", "sa", "ae", "ye", "om", "tr", "cy", "ly", "tn", "dz", "ma", "sd"}),
    ("American/US Regional", re.compile(r"\b(american|cajun|creole|tex[- ]?mex|new england|southern[- ]style|philly cheesesteak|buffalo wings?|buffalo chicken|sloppy joes?|mac and cheese|mac 'n' cheese|cornbread|hushpuppies|gumbo|jambalaya|etouffee|po'? ?boy|beignets|clam chowder|lobster roll|key lime pie|pecan pie|pumpkin pie|s'?mores|biscuits and gravy|chicken fried steak|meatloaf|tater tot|corn dog|reuben|cubano|cobbler|banana pudding|coleslaw|baked beans|pulled pork|brisket|ranch)\b", re.I), {"us", "ca", "pr"}),
    ("Russian/Slavic", re.compile(r"\b(russian|siberian|ukrainian|belarusian|borscht|borsch|stroganoff|pelmeni|vareniki|blini|syrniki|solyanka|okroshka|olivier salad|shchi|ukha|pirozhki|pirogi|kasha|kulebyaka|coulibiac|golubtsy|kholodets|medovik|beef stroganoff)\b", re.I), {"ru", "ua", "by", "kz", "uz", "kg", "pl", "lt", "lv", "ee", "ge", "am", "az", "mn", "md"}),
    ("Polish/Central EU", re.compile(r"\b(polish|pierogi|bigos|zurek|barszcz|kielbasa|golabki|placki|paczki|sernik|makowiec|kotlet schabowy|hungarian|paprikash|langos|halaszle|lecso|czech|svickova|trdelnik|kolache)\b", re.I), {"pl", "ua", "by", "cz", "sk", "hu", "lt", "de", "at", "ro"}),
    ("British/Irish", re.compile(r"\b(british|english|scottish|welsh|irish|fish and chips|shepherd'?s pie|cottage pie|bangers and mash|toad in the hole|yorkshire pudding|cornish pasty|beef wellington|tikka masala|scones|sticky toffee|trifle|banoffee|crumble|bubble and squeak|colcannon|boxty|soda bread|haggis|cullen skink|welsh rarebit|shortbread|victoria sponge|eton mess|mince pies?)\b", re.I), {"gb", "ie", "au", "nz", "ca", "us", "za"}),
    ("Ethiopian", re.compile(r"\b(ethiopian|eritrean|doro wat|doro wot|injera|berbere|misir wat|kitfo|tibs|shiro|niter kibbeh|zigni)\b", re.I), {"et", "er", "so", "sd", "ke"}),
    ("West African", re.compile(r"\b(nigerian|ghanaian|senegalese|jollof|egusi|suya|fufu|banku|kenkey|waakye|kelewele|thieboudienne|yassa|mafe|maffe|moin moin|akara|puff puff|chin chin|ndole|eru|attieke|kedjenou|banga|efo riro|ogbono)\b", re.I), {"ng", "gh", "sn", "ci", "ml", "cm", "cd", "bj", "tg", "bf", "gn", "sl", "lr", "gm"}),
    ("Caribbean", re.compile(r"\b(jamaican|cuban|puerto rican|dominican|trinidadian|haitian|jerk chicken|jerk pork|ackee|callaloo|oxtail|mofongo|ropa vieja|picadillo|pernil|arroz con gandules|tostones|mangu|doubles|roti|griot|pikliz|pelau|bake and shark)\b", re.I), {"jm", "cu", "pr", "do", "tt", "ht", "gy", "bz", "bb", "bs", "pa", "cr", "co", "ve"}),
    ("Brazilian", re.compile(r"\b(brazilian|bahian|mineiro|gaucho|feijoada|moqueca|pao de queijo|coxinha|brigadeiro|farofa|acaraje|vatapa|picanha|churrasco|bob? de camarao|tacaca|caipirinha|tapioca|quindim|beijinho|pastel de feira)\b", re.I), {"br", "pt", "uy", "py", "ar"}),
    ("Peruvian", re.compile(r"\b(peruvian|ceviche|lomo saltado|aji de gallina|causa|anticuchos|papa a la huancaina|arroz chaufa|seco de|pachamanca|rocoto relleno|pollo a la brasa|aguadito|tacu tacu|suspiro|pisco)\b", re.I), {"pe", "ec", "bo", "cl", "co", "mx", "pa", "cr"}),
    ("Indonesian/Malay", re.compile(r"\b(indonesian|malaysian|malay|nyonya|peranakan|singaporean|rendang|nasi goreng|nasi lemak|laksa|satay|sate|gado[- ]gado|soto|bakso|mie goreng|char kway teow|bak kut teh|hainanese|ayam percik|nasi kerabu|sambal|martabak|pempek|gudeg|rawon|opor|klepon|kuih|kueh)\b", re.I), {"id", "my", "sg", "bn", "th", "nl", "sr", "za"}),
    ("Filipino", re.compile(r"\b(filipino|tagalog|adobo|sinigang|kare[- ]kare|lechon|lumpia|pancit|sisig|bistek|caldereta|kaldereta|menudo|afritada|tinola|arroz caldo|halo[- ]halo|ube|bibingka|leche flan|longganisa|tocino|dinuguan|laing|bicol express)\b", re.I), {"ph", "gu", "us"}),
    ("Australian/NZ", re.compile(r"\b(australian|aussie|melbourne|sydney|queensland|tasmanian|new zealand|kiwi|lamington|anzac biscuit|pavlova|vegemite|damper|meat pie|chiko roll|fairy bread|tim tam|barramundi|hangi|hokey pokey|kumara|whitebait)\b", re.I), {"au", "nz", "gb"}),
    ("Canadian", re.compile(r"\b(canadian|quebec|quebecois|montreal|toronto|ontario|maritime|alberta|winnipeg|saskatoon|poutine|tourtiere|nanaimo bar|butter tart|peameal|bannock|fricot|rappie pie|split pea soup|maple|cipaille|sugar pie|tarte au sucre)\b", re.I), {"ca", "us"}),
    ("South African", re.compile(r"\b(south african|cape malay|afrikaans|bobotie|boerewors|biltong|chakalaka|bunny chow|malva pudding|koeksisters?|melktert|milk tart|potjiekos|sosaties|vetkoek|braai|pap en|bredie|rooibos|rusks)\b", re.I), {"za", "na", "bw", "zw", "mz", "ls", "sz"}),
    ("Persian/Iranian", re.compile(r"\b(persian|iranian|ghormeh sabzi|fesenjan|tahdig|zereshk polo|khoresh|khoresht|ash reshteh|mirza ghasemi|kashke bademjan|joojeh|koobideh|baghali polo|sholeh zard|saffron rice|dolmeh|kuku sabzi)\b", re.I), {"ir", "af", "az", "iq", "tj", "uz"}),
    ("Nordic", re.compile(r"\b(swedish|danish|norwegian|finnish|icelandic|nordic|scandinavian|gravlax|smorrebrod|frikadeller|kottbullar|janssons|kanelbullar|aebleskiver|risalamande|lutefisk|lefse|farikal|raspeball|karjalanpiirakka|lohikeitto|korvapuusti|skyr|plokkfiskur|hangikjot|kjotsupa|cardamom bun|lingonberry)\b", re.I), {"se", "dk", "no", "fi", "is", "gl", "ee", "lv", "us"}),
    ("Central Asian", re.compile(r"\b(uzbek|kazakh|kyrgyz|tajik|turkmen|mongolian|plov|lagman|laghman|manti|samsa|shashlik|beshbarmak|baursak|kuurdak|shorpo|buuz|khuushuur|tsuivan|boortsog|qurut|non|shurpa)\b", re.I), {"uz", "kz", "kg", "tj", "tm", "mn", "ru", "af", "cn", "az"}),
    ("Georgian/Caucasian", re.compile(r"\b(georgian|armenian|azerbaijani|khachapuri|khinkali|lobio|pkhali|shkmeruli|chakapuli|chakhokhbili|churchkhela|satsivi|badrijani|khorovats|lahmajun|gata|harissa|dolma|dushbara|qutab|shah plov|lavash)\b", re.I), {"ge", "am", "az", "ru", "tr", "ir"}),
]

# Hyper-generic global pantry ingredients that give ZERO regional specificity
GENERIC_PANTRY_INGS = {
    "onion", "garlic", "butter", "sugar", "flour", "egg", "egg white", "egg yolk",
    "milk", "heavy cream", "cream", "water", "salt", "black pepper", "olive oil",
    "vegetable oil", "canola oil", "oil", "chicken", "chicken breast", "chicken thigh",
    "beef", "ground beef", "pork", "ground pork", "turkey", "ground turkey",
    "tomato", "tomato paste", "tomato sauce", "potato", "rice", "white rice",
    "lemon", "lemon juice", "carrot", "celery", "bell pepper", "parsley",
    "bread", "baking powder", "baking soda", "vanilla", "cinnamon", "honey",
    "vinegar", "cheese", "cheddar", "mozzarella", "parmesan", "sour cream",
    "yogurt", "mayonnaise", "mustard", "dijon mustard", "bacon", "sausage",
    "mushroom", "spinach", "cabbage", "corn", "green bean", "pea", "cucumber",
    "lettuce", "apple", "banana", "strawberry", "blueberry", "orange",
    "chicken stock", "beef stock", "vegetable stock", "broth", "stock",
    "white fish", "salmon", "shrimp", "tuna", "lamb", "bread crumbs",
    "cornstarch", "brown sugar", "powdered sugar", "yeast", "oats", "pasta",
    "noodle", "red onion", "green onion", "scallion", "shallot", "ginger",
    "thyme", "rosemary", "oregano", "basil", "bay leaf", "paprika", "cumin",
    "cayenne", "chili powder", "red pepper flakes", "nutmeg", "cloves",
    "soy sauce", "worcestershire", "ketchup", "hot sauce", "lime", "cilantro",
    "mint", "dill", "chive", "peanut", "almond", "walnut", "pecan", "cashew",
    "chocolate", "cocoa", "coffee", "tea", "wine", "red wine", "white wine", "beer",
}

def main() -> None:
    atlas = json.loads(ATLAS_PATH.read_text(encoding="utf-8"))
    hier = json.loads(HIER_PATH.read_text(encoding="utf-8"))

    kitchens = atlas["kitchens"]
    countries = atlas["countries"]
    ingredients = atlas["ingredients"]
    dishes = atlas["dishes"]

    country_by_id = {c["id"]: c for c in hier["countries"]}
    region_by_id = {r["id"]: r for r in hier["regions"]}

    # Build per-leaf keyword & distinctive-ingredient sets
    leaf_kw_regex: Dict[int, re.Pattern] = {}
    leaf_distinct_ings: Dict[int, Set[str]] = {}
    leaf_all_sig_ings: Dict[int, Set[str]] = {}
    leaf_meta: List[Dict] = []

    for idx, k in enumerate(kitchens):
        lid = k["id"]
        cid = k["countryId"]
        c_obj = country_by_id.get(cid, {})
        r_obj = region_by_id.get(lid, {})

        kws: Set[str] = set()
        for src in (r_obj, c_obj):
            for field in ("keywords", "iconicDishes"):
                for w in src.get(field, []) or []:
                    w = w.strip().lower()
                    if len(w) >= 3:
                        kws.add(w)
            for field in ("name", "shortName", "city"):
                v = (src.get(field) or "").strip().lower()
                if len(v) >= 3:
                    for part in re.split(r"[/,&()]+", v):
                        p = part.strip()
                        if len(p) >= 3:
                            kws.add(p)

        # Remove overly generic English food/ingredient words & short ambiguous tokens from regional title keywords
        TOO_GENERIC_KW = {
            "pie", "meat pie", "beef pie", "soup", "stew", "rice", "curry", "bread", "cake", "fish", "beef",
            "pork", "lamb", "roast lamb", "lamb roast", "chicken", "chicken pot", "salad", "mango salad",
            "pasta", "macaroni", "noodle", "noodles", "roast", "grill", "bbq", "barbecue", "fried", "baked",
            "baked eggs", "avocado toast", "smashed avo", "sausage roll", "prawn", "prawns", "prawn cocktail",
            "crab", "king crab", "mud crab", "salmon", "sweet potato", "coconut cream", "coconut milk",
            "cassava", "taro", "tapioca", "polenta", "couscous", "chutney", "maple", "macadamia", "spatchcock",
            "fern", "far east", "non", "api", "pap", "pom", "oka", "umu", "rio", "goa", "hue", "pei", "uae", "usa", "png",
            "sweet", "spicy", "hot", "sour", "tart", "bun", "roll", "tea", "coffee", "wine", "beer", "cheese",
            "sausage", "sausages", "dumpling", "dumplings", "pancake", "pancakes", "fritter", "fritters",
            "pudding", "custard", "jam", "sauce", "dip", "beans", "corn", "potato", "potatoes", "tomato",
            "apple", "berry", "peach", "cherry", "coconut", "mango", "banana", "chili", "pepper", "garlic",
            "ginger", "herb", "meat", "seafood", "shrimp", "lobster", "oyster", "cod", "tuna", "duck",
            "goose", "venison", "rabbit", "goat", "mutton", "scone", "pumpkin scones", "biscuit", "cookie",
            "muffin", "donut", "waffle", "omelette", "crepe", "tacos", "burger", "kebab", "dal", "paneer",
            "red rice", "white rice", "fried rice", "chili cheese", "meatballs", "gravy", "salsa",
            "west", "east", "north", "south", "central", "island", "coastal", "mountain", "tropical",
            "valley", "plain", "plains", "interior", "metro", "city", "town", "royal", "street", "home",
            "style", "classic", "modern", "new", "old", "big", "red", "green", "white", "black", "gold",
            "golden", "blue", "yellow", "brown", "sand", "sea", "lake", "river", "bay", "port", "cape", "gulf", "park",
        }
        kws = {w for w in kws if w not in TOO_GENERIC_KW and len(w) >= 4}

        if kws:
            # Sort longest first for regex alternation
            pat = "|".join(re.escape(w) for w in sorted(kws, key=len, reverse=True))
            leaf_kw_regex[idx] = re.compile(rf"(?<!\w)(?:{pat})(?!\w)", re.IGNORECASE)
        else:
            leaf_kw_regex[idx] = re.compile(r"$^")

        sig_all = set()
        for src in (r_obj, c_obj):
            for s in src.get("signatureIngredients", []) or []:
                sig_all.add(s.strip().lower())
        leaf_all_sig_ings[idx] = sig_all
        leaf_distinct_ings[idx] = {s for s in sig_all if s not in GENERIC_PANTRY_INGS}
        leaf_meta.append({
            "idx": idx,
            "id": lid,
            "name": k["name"],
            "countryId": cid,
            "countryName": k["countryName"],
            "continent": k["continent"],
            "prominence": c_obj.get("prominence", 3),
            "kw_count": len(kws),
            "distinct_sig_ings": sorted(leaf_distinct_ings[idx]),
        })

    # Audit every single dish!
    total_dishes = len(dishes)
    leaf_stats = [
        {
            "total": 0,
            "severe_clickbait": 0,
            "any_clickbait": 0,
            "diet_buzz": 0,
            "appliance": 0,
            "possessive": 0,
            "any_spam": 0,
            "generic_western": 0,
            "foreign_leak": 0,
            "title_native_hit": 0,
            "distinct_ing_hit": 0,
            "authentic": 0,
            "bad_examples": [],
            "leak_examples": [],
            "spam_examples": [],
            "generic_examples": [],
            "good_examples": [],
        }
        for _ in range(len(kitchens))
    ]

    global_counts = collections.Counter()
    leak_matrix = collections.Counter()  # (assigned_country, leaked_cuisine) -> count
    spam_pattern_hits = collections.Counter()

    for d in dishes:
        title, reg_idx, fmt_idx, base_idx, cook_mins, veg, blurb, ing_ids, techs, course_idx, craft_idx = d
        st = leaf_stats[reg_idx]
        st["total"] += 1
        meta = leaf_meta[reg_idx]
        cid = meta["countryId"]

        ing_names = {ingredients[i].lower() for i in ing_ids if 0 <= i < len(ingredients)}

        # Spam checks
        m_sev = SEVERE_CLICKBAIT_RE.search(title)
        m_any_cb = CLICKBAIT_SPEED_RE.search(title)
        m_diet = DIET_BUZZWORD_RE.search(title)
        m_app = APPLIANCE_SHORTCUT_RE.search(title)
        is_poss = has_personal_possessive(title)

        if m_sev:
            st["severe_clickbait"] += 1
            global_counts["severe_clickbait"] += 1
            spam_pattern_hits[f"clickbait:{m_sev.group(0).lower()}"] += 1
        if m_any_cb:
            st["any_clickbait"] += 1
            global_counts["any_clickbait"] += 1
        if m_diet:
            st["diet_buzz"] += 1
            global_counts["diet_buzz"] += 1
            spam_pattern_hits[f"diet:{m_diet.group(0).lower()}"] += 1
        if m_app:
            st["appliance"] += 1
            global_counts["appliance"] += 1
            spam_pattern_hits[f"appliance:{m_app.group(0).lower()}"] += 1
        if is_poss:
            st["possessive"] += 1
            global_counts["possessive"] += 1

        is_spam = bool(m_sev or m_diet or m_app or is_poss)
        if is_spam:
            st["any_spam"] += 1
            global_counts["any_spam"] += 1
            if len(st["spam_examples"]) < 8:
                st["spam_examples"].append(title)

        # Native regional signal check
        has_native_title = bool(leaf_kw_regex[reg_idx].search(title))
        distinct_hits = len(ing_names & leaf_distinct_ings[reg_idx])
        if has_native_title:
            st["title_native_hit"] += 1
            global_counts["title_native_hit"] += 1
        if distinct_hits >= 1:
            st["distinct_ing_hit"] += 1
            global_counts["distinct_ing_hit"] += 1

        # Foreign leak check (only flag if title does NOT match native region AND explicitly matches a foreign cuisine not allowed for this country)
        leaked_cuisines = []
        if not has_native_title:
            for cname, pat, allowed_cids in FOREIGN_SIGNALS:
                if cid not in allowed_cids and pat.search(title):
                    leaked_cuisines.append(cname)
        is_leak = len(leaked_cuisines) > 0
        if is_leak:
            st["foreign_leak"] += 1
            global_counts["foreign_leak"] += 1
            for lc in leaked_cuisines:
                leak_matrix[(f"{meta['countryName']} ({meta['id']})", lc)] += 1
            if len(st["leak_examples"]) < 8:
                st["leak_examples"].append(f"{title} [← {','.join(leaked_cuisines)}]")

        # Generic Western filler check
        is_generic = (not has_native_title) and (not is_leak) and (
            bool(GENERIC_WESTERN_RE.match(title))
            or (distinct_hits == 0 and len(title.split()) <= 5 and not any(ord(c) > 127 for c in title))
        )
        if is_generic:
            st["generic_western"] += 1
            global_counts["generic_western"] += 1
            if len(st["generic_examples"]) < 8:
                st["generic_examples"].append(title)

        # Authentic verdict
        is_authentic = (not is_spam) and (not is_leak) and (has_native_title or distinct_hits >= 2)
        if is_authentic:
            st["authentic"] += 1
            global_counts["authentic"] += 1
            if len(st["good_examples"]) < 5:
                st["good_examples"].append(title)
        elif len(st["bad_examples"]) < 10:
            tag = "LEAK" if is_leak else ("SPAM" if is_spam else "GENERIC")
            st["bad_examples"].append(f"[{tag}] {title}")

    # Compute per-leaf summary records
    leaf_reports = []
    for idx, meta in enumerate(leaf_meta):
        st = leaf_stats[idx]
        n = max(1, st["total"])
        auth_rate = st["authentic"] / n
        title_rate = st["title_native_hit"] / n
        spam_rate = st["any_spam"] / n
        leak_rate = st["foreign_leak"] / n
        gen_rate = st["generic_western"] / n
        # Quality score (0..100): rewards native title + authentic rate, heavily penalizes leaks, spam, and generic filler
        quality_score = max(0.0, min(100.0, (
            55.0 * auth_rate
            + 30.0 * title_rate
            + 15.0 * (st["distinct_ing_hit"] / n)
            - 45.0 * leak_rate
            - 35.0 * spam_rate
            - 25.0 * gen_rate
        )))
        leaf_reports.append({
            **meta,
            "total": st["total"],
            "authentic_count": st["authentic"],
            "authentic_rate": round(auth_rate * 100, 1),
            "title_hit_rate": round(title_rate * 100, 1),
            "distinct_ing_rate": round((st["distinct_ing_hit"] / n) * 100, 1),
            "spam_count": st["any_spam"],
            "spam_rate": round(spam_rate * 100, 1),
            "severe_clickbait": st["severe_clickbait"],
            "diet_buzz": st["diet_buzz"],
            "appliance": st["appliance"],
            "possessive": st["possessive"],
            "leak_count": st["foreign_leak"],
            "leak_rate": round(leak_rate * 100, 1),
            "generic_count": st["generic_western"],
            "generic_rate": round(gen_rate * 100, 1),
            "quality_score": round(quality_score, 1),
            "leak_examples": st["leak_examples"],
            "spam_examples": st["spam_examples"],
            "generic_examples": st["generic_examples"],
            "bad_examples": st["bad_examples"],
            "good_examples": st["good_examples"],
        })

    # Aggregate country-level stats
    country_agg: Dict[str, Dict] = {}
    for lr in leaf_reports:
        cid = lr["countryId"]
        if cid not in country_agg:
            country_agg[cid] = {
                "countryId": cid,
                "countryName": lr["countryName"],
                "continent": lr["continent"],
                "leafCount": 0,
                "total": 0,
                "authentic": 0,
                "title_hit": 0,
                "spam": 0,
                "leak": 0,
                "generic": 0,
                "bad_examples": [],
                "leak_examples": [],
            }
        ca = country_agg[cid]
        ca["leafCount"] += 1
        ca["total"] += lr["total"]
        ca["authentic"] += lr["authentic_count"]
        ca["title_hit"] += round(lr["title_hit_rate"] * lr["total"] / 100)
        ca["spam"] += lr["spam_count"]
        ca["leak"] += lr["leak_count"]
        ca["generic"] += lr["generic_count"]
        for ex in lr["leak_examples"][:3]:
            if len(ca["leak_examples"]) < 6:
                ca["leak_examples"].append(ex)
        for ex in lr["bad_examples"][:3]:
            if len(ca["bad_examples"]) < 6:
                ca["bad_examples"].append(ex)

    country_reports = []
    for cid, ca in country_agg.items():
        n = max(1, ca["total"])
        auth_r = ca["authentic"] / n
        title_r = ca["title_hit"] / n
        spam_r = ca["spam"] / n
        leak_r = ca["leak"] / n
        gen_r = ca["generic"] / n
        q = max(0.0, min(100.0, 55.0 * auth_r + 35.0 * title_r - 45.0 * leak_r - 35.0 * spam_r - 25.0 * gen_r))
        country_reports.append({
            **ca,
            "authentic_rate": round(auth_r * 100, 1),
            "title_hit_rate": round(title_r * 100, 1),
            "spam_rate": round(spam_r * 100, 1),
            "leak_rate": round(leak_r * 100, 1),
            "generic_rate": round(gen_r * 100, 1),
            "quality_score": round(q, 1),
        })

    # Inspect raw scraped JSONLs to identify offending blog sources!
    source_audit: Dict[str, Dict] = {}
    for fname in ("scraped_v4.jsonl", "scraped_v5.jsonl", "scraped_v6.jsonl"):
        p = RAW_DIR / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            src = f"{fname}:{rec.get('source', 'unknown')}"
            if src not in source_audit:
                source_audit[src] = {"total": 0, "spam": 0, "diet": 0, "clickbait": 0, "appliance": 0, "samples": []}
            sa = source_audit[src]
            sa["total"] += 1
            t = str(rec.get("title") or "")
            is_cb = bool(SEVERE_CLICKBAIT_RE.search(t))
            is_d = bool(DIET_BUZZWORD_RE.search(t))
            is_a = bool(APPLIANCE_SHORTCUT_RE.search(t))
            if is_cb:
                sa["clickbait"] += 1
            if is_d:
                sa["diet"] += 1
            if is_a:
                sa["appliance"] += 1
            if is_cb or is_d or is_a:
                sa["spam"] += 1
                if len(sa["samples"]) < 4:
                    sa["samples"].append(t)

    # Sort worst leaves & worst countries
    worst_leaves = sorted(leaf_reports, key=lambda x: (x["quality_score"], x["title_hit_rate"], -x["leak_rate"]))
    worst_countries = sorted(country_reports, key=lambda x: (x["quality_score"], x["title_hit_rate"], -x["leak_rate"]))
    best_leaves = sorted(leaf_reports, key=lambda x: (-x["quality_score"], -x["title_hit_rate"]))

    # Print executive summary
    print(f"=== GLOBAL RECIPE AUTHENTICITY AUDIT (atlas.json V6: {total_dishes:,} dishes, {len(countries)} countries, {len(kitchens)} leaves) ===")
    print(f"  Authentic (native signal & clean): {global_counts['authentic']:,} ({global_counts['authentic']/total_dishes*100:.1f}%)")
    print(f"  Native title match:                {global_counts['title_native_hit']:,} ({global_counts['title_native_hit']/total_dishes*100:.1f}%)")
    print(f"  Distinctive regional ing match:    {global_counts['distinct_ing_hit']:,} ({global_counts['distinct_ing_hit']/total_dishes*100:.1f}%)")
    print(f"  ANY Blog-Spam / Junk title:        {global_counts['any_spam']:,} ({global_counts['any_spam']/total_dishes*100:.1f}%)")
    print(f"    - Severe clickbait/speed:        {global_counts['severe_clickbait']:,}")
    print(f"    - Diet/health buzzwords:         {global_counts['diet_buzz']:,}")
    print(f"    - Appliance/shortcut:            {global_counts['appliance']:,}")
    print(f"    - Personal possessive:           {global_counts['possessive']:,}")
    print(f"  Explicit Foreign-Country Leaks:    {global_counts['foreign_leak']:,} ({global_counts['foreign_leak']/total_dishes*100:.1f}%)")
    print(f"  Generic Western Filler (no sig):   {global_counts['generic_western']:,} ({global_counts['generic_western']/total_dishes*100:.1f}%)")

    print("\n--- TOP 20 SPAM TOKENS STILL LEAKING INTO ATLAS.JSON ---")
    for tok, cnt in spam_pattern_hits.most_common(20):
        print(f"  {tok:30s}: {cnt:5d}")

    print("\n--- TOP 25 WRONG-COUNTRY LEAK PAIRS (Assigned Leaf <- Foreign Cuisine) ---")
    for (leaf_label, foreign_c), cnt in leak_matrix.most_common(25):
        print(f"  {leaf_label:42s} <- {foreign_c:18s}: {cnt:3d}")

    print("\n--- WORST 45 LEAF REGIONS (Ranked by Quality Score) ---")
    for i, lr in enumerate(worst_leaves[:45], 1):
        print(
            f"{i:2d}. {lr['name']:30s} ({lr['id']:22s} | {lr['countryName']:16s}) "
            f"n={lr['total']:3d} Q={lr['quality_score']:4.1f} "
            f"Auth={lr['authentic_rate']:4.1f}% TitleHit={lr['title_hit_rate']:4.1f}% "
            f"Leak={lr['leak_rate']:4.1f}% Spam={lr['spam_rate']:4.1f}% Gen={lr['generic_rate']:4.1f}%"
        )
        exs = (lr["leak_examples"][:2] + lr["spam_examples"][:2] + lr["generic_examples"][:2])[:4]
        if exs:
            print(f"      BAD: {' | '.join(exs)}")

    print("\n--- WORST 25 RAW SCRAPED BLOG SOURCES BY SPAM RATE ---")
    ranked_src = sorted(
        [(k, v, v["spam"] / max(1, v["total"]) * 100) for k, v in source_audit.items() if v["total"] >= 10],
        key=lambda x: -x[2],
    )
    for src, v, rate in ranked_src[:25]:
        print(f"  {src:45s} n={v['total']:4d} spam={v['spam']:3d} ({rate:4.1f}%) [cb={v['clickbait']}, diet={v['diet']}, app={v['appliance']}] e.g. {v['samples'][:2]}")

    print("\n--- TOP 15 BEST-AUTHENTICATED LEAF REGIONS ---")
    for i, lr in enumerate(best_leaves[:15], 1):
        print(
            f"{i:2d}. {lr['name']:30s} ({lr['id']:22s}) n={lr['total']:3d} Q={lr['quality_score']:4.1f} "
            f"Auth={lr['authentic_rate']:4.1f}% TitleHit={lr['title_hit_rate']:4.1f}% Leak={lr['leak_rate']:4.1f}% Spam={lr['spam_rate']:4.1f}%"
        )

    out_path = BASE_DIR / "audit_atlas_v6_results.json"
    out_path.write_text(json.dumps({
        "totalDishes": total_dishes,
        "totalCountries": len(countries),
        "totalLeaves": len(kitchens),
        "globalCounts": dict(global_counts),
        "topSpamTokens": spam_pattern_hits.most_common(40),
        "topLeakPairs": [(k[0], k[1], v) for k, v in leak_matrix.most_common(50)],
        "worstLeaves": worst_leaves[:60],
        "bestLeaves": best_leaves[:20],
        "allLeaves": leaf_reports,
        "worstCountries": worst_countries[:45],
        "rawSourceSpam": [
            {"source": k, **v, "spamRate": round(v["spam"] / max(1, v["total"]) * 100, 1)}
            for k, v, _ in ranked_src
        ],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote full audit data to {out_path}")


if __name__ == "__main__":
    main()
