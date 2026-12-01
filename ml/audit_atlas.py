"""
Independent Authenticity & Quality Auditor for foodmap.lol FlavorNet-V9.
Self-contained (zero legacy imports). Audits `app/public/model/atlas.json`
against `ml/WORLD_HIERARCHY_V9.json` across all continents, countries, and
hyperregional leaf cuisines.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

BASE_DIR = Path(__file__).resolve().parent
MAIN_REPO_ML = Path(os.environ.get("FOODMAP_ML_DATA_DIR", "/Users/k/Development/tensorfish/foodmap.lol/ml"))

# ---------------------------------------------------------------------------
# 1. Canonical Authenticity, Spam, Diet, Appliance & Possessive Rules
# ---------------------------------------------------------------------------

SEVERE_CLICKBAIT_RE = re.compile(
    r"\b("
    r"speedy|quick|quickest|easy|easiest|super easy|ultra easy|simplest|simple\b|"
    r"best ever|world'?s best|\bbest\b|ultimate|perfect|to die for|amazing|awesome|"
    r"incredible|insane|insanely|ridiculously|seriously|literally|truly|actually|"
    r"killer|crazy|mouthwatering|scrumptious|yummy|delicious|"
    r"foolproof|no[- ]fail|fail[- ]proof|crowd[- ]pleasing|crowd pleaser|family[- ]favorite|"
    r"weeknight|busy[- ]day|lazy|cheater|shortcut|hack|"
    r"copycat|fakeaway|knock[- ]off|restaurant[- ]style|better than|magic|miracle|heavenly|addictive|"
    r"crack\b|marry me|divorce|funeral|million dollar|dump[- ]and[- ]|dump\b|"
    r"one[- ]pot|one[- ]pan|one[- ]bowl|sheet[- ]pan|"
    r"\d+[- ]minute|\d+[- ]ingredient|two[- ]ingredient|three[- ]ingredient|four[- ]ingredient|five[- ]ingredient|"
    r"no[- ]bake|no[- ]cook|make[- ]ahead|freezer[- ]friendly|meal[- ]prep|budget|everyday|"
    r"award[- ]winning|prize[- ]winning|blue ribbon|secret"
    r")\b",
    re.IGNORECASE,
)

DIET_BUZZWORD_RE = re.compile(
    r"\b("
    r"keto|ketogenic|low[- ]carb|low[- ]fat|fat[- ]free|sugar[- ]free|gluten[- ]free|"
    r"dairy[- ]free|grain[- ]free|nut[- ]free|egg[- ]free|oil[- ]free|guilt[- ]free|"
    r"skinny|skinnier|skinniest|lighter|lightened|light\b|healthier|healthy|"
    r"weight[- ]watchers?|ww\b|paleo|whole ?30|vegan|plant[- ]based|"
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
    r"how to make|how to cook|foods? to try|recipes? to try|top \d+|guide to|"
    r"outback steakhouse|applebee['’]?s?|olive garden|red lobster|panda express|p\.?f\.?\s*chang['’]?s?|"
    r"starbucks|mcdonald['’]?s?|taco bell|burger king|wendy['’]?s?|chili['’]?s\b|cpk\b|hello\s*fresh|penzeys|weetbix|"
    r"panera|cheesecake factory|cracker barrel|popeyes|chick-?fil-?a|pizza hut|domino['’]?s|dunkin|hatfield"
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
    "maitre", "baba", "babushka", "oma",
}

POSSESSIVE_PERSONAL_RE = re.compile(
    r"(?:^|\b)(mom['’]?s|mom s|mama['’]?s|mommy['’]?s|dad['’]?s|daddy['’]?s|grandma['’]?s|grandmother['’]?s|"
    r"grandpa['’]?s|nana['’]?s|nonna['’]?s|abuela['’]?s|pops['’]?\b|grammy['’]?s|gramma['’]?s|"
    r"aunt\s+\w+['’]?s?|uncle\s+\w+['’]?s?|my\s+|our\s+|his\s+|her\s+|mrs\.?\s+\w+|mr\.?\s+\w+)\b",
    re.IGNORECASE,
)

ANY_POSSESSIVE_RE = re.compile(r"\b([A-Za-z][A-Za-z\-]{1,16})['’]s\b")


def has_personal_possessive(title: str) -> bool:
    if POSSESSIVE_PERSONAL_RE.search(title):
        return True
    for m in ANY_POSSESSIVE_RE.finditer(title):
        word = m.group(1).lower()
        if word not in CULINARY_POSSESSIVE_ALLOW and not word.endswith("s"):
            return True
    return False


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
# 2. Foreign Cuisine Leak Firewall & Muslim-Majority Pork Guard
# ---------------------------------------------------------------------------

FOREIGN_SIGNALS: List[Tuple[str, re.Pattern, Set[str]]] = [
    ("Italian", re.compile(r"\b(italian|tuscan|sicilian|neapolitan|venetian|roman\b|milanese|bolognese|carbonara|amatriciana|puttanesca|cacio e pepe|alfredo|lasagn[ae]|ravioli|tortellini|gnocchi|risotto|tiramisu|focaccia|ciabatta|bruschetta|caprese|minestrone|osso ?buco|parmigiana|piccata|marsala|saltimbocca|panna cotta|cannoli|arancini|polenta|pesto|marinara|orecchiette|tagliatelle|fettuccine|penne|rigatoni|spaghetti|linguine|ziti|manicotti|calzone|stromboli|frittata|prosciutto|pancetta)\b", re.I), {"it", "us", "ar", "uy", "ch", "mt", "sm", "va"}),
    ("Mexican/Tex-Mex", re.compile(r"\b(mexican|oaxacan|yucatan|veracruz|jalisco|tex[- ]?mex|enchiladas?|quesadillas?|burritos?|fajitas?|chimichangas?|tamales?|chilaquiles|pozole|menudo|carnitas|al pastor|birria|mole negro|mole poblano|guacamole|pico de gallo|huevos rancheros|tostadas?|flautas?|taquitos?|elote|esquites|sopapillas?|tres leches|chili con carne|nachos|tacos?)\b", re.I), {"mx", "us", "gt", "sv", "hn", "bz", "ni", "cr", "pa", "co", "ve", "ec", "pe", "es"}),
    ("Chinese", re.compile(r"\b(chinese|sichuan|szechuan|cantonese|hunan|shanghai|beijing|peking|hakka|dim sum|chow mein|lo mein|kung pao|mapo tofu|char siu|wonton|dumpling|spring roll|egg roll|general tso|orange chicken|sweet and sour|moo shu|dan dan|congee|xiao long bao|jianbing|hot pot|baozi|mantou|fried rice|chow fun|chop suey)\b", re.I), {"cn", "tw", "hk", "mo", "sg", "my", "us", "ca", "au", "pe", "mu", "id", "th", "ph", "vn"}),
    ("Japanese", re.compile(r"\b(japanese|tokyo|osaka|kyoto|hokkaido|okinawa|teriyaki|sushi|sashimi|ramen|udon|soba|tempura|tonkatsu|katsu|yakitori|okonomiyaki|takoyaki|gyoza|onigiri|donburi|oyakodon|katsudon|gyudon|matcha|miso soup|nikujaga|sukiyaki|shabu[- ]shabu|karaage|tamagoyaki|chawanmushi|mochi|dorayaki|unagi)\b", re.I), {"jp", "us", "pe", "br", "tw", "hk"}),
    ("Korean", re.compile(r"\b(korean|seoul|busan|jeju|kimchi|bulgogi|bibimbap|japchae|tteokbokki|samgyeopsal|galbi|kalbi|sundubu|jjigae|doenjang|gochujang|kimbap|gimbap|pajeon|banchan|dakgalbi|samgyetang|bossam|bingsu|hotteok)\b", re.I), {"kr", "kp", "cn", "uz", "kz", "ru"}),
    ("Indian", re.compile(r"\b(indian|punjabi|bengali|gujarati|goan|kerala|kashmiri|hyderabadi|chettinad|mughlai|tandoori|tikka masala|butter chicken|vindaloo|korma|rogan josh|saag paneer|palak paneer|chana masala|dal makhani|biryani|samosa|pakora|bhaji|dosa|idli|uttapam|vada|paratha|naan|chapati|roti|gulab jamun|kheer|rasmalai|jalebi|raita|chutney|paneer|khichdi|aloo gobi|malai kofta)\b", re.I), {"in", "pk", "bd", "lk", "np", "bt", "my", "sg", "id", "bn", "gb", "za", "tt", "gy", "sr", "fj", "mu", "re", "ke", "tz", "ug", "ae"}),
    ("Thai", re.compile(r"\b(thai|bangkok|chiang mai|isan|pad thai|tom yum|tom kha|massaman|panang|green curry|red curry|som tum|larb|laab|pad see ew|pad kra pao|khao soi|mango sticky rice|khao pad)\b", re.I), {"th", "la", "kh", "mm", "my"}),
    ("Vietnamese", re.compile(r"\b(vietnamese|hanoi|saigon|pho bo|pho ga|\bpho\b|banh mi|banh xeo|bun cha|bun bo hue|goi cuon|com tam|cao lau|bo kho|cha ca|nuoc cham)\b", re.I), {"vn", "la", "kh"}),
    ("French", re.compile(r"\b(french|parisian|provencal|lyonnais|alsatian|breton|norman|coq au vin|boeuf bourguignon|beef bourguignon|ratatouille|bouillabaisse|cassoulet|quiche lorraine|quiche|croissant|crepes?|galette|creme brulee|tarte tatin|clafoutis|souffle|vichyssoise|nicoise|croque monsieur|croque madame|pot[- ]au[- ]feu|blanquette|tartiflette|gratin dauphinois|bechamel|hollandaise|bearnaise|madeleines?|macarons?|profiteroles?|eclairs?|mille[- ]feuille|brioche|baguette)\b", re.I), {"fr", "be", "ch", "ca", "us", "ht", "sn", "ci", "mg", "mu", "re", "mq", "gp", "pf", "vn", "lb", "ma", "dz", "tn", "lu", "mc"}),
    ("Greek", re.compile(r"\b(greek|athenian|cretan|moussaka|pastitsio|spanakopita|tiropita|souvlaki|gyros?|tzatziki|dolmades|avgolemono|stifado|kleftiko|saganaki|fasolada|taramosalata|galaktoboureko|loukoumades|horiatiki)\b", re.I), {"gr", "cy", "tr", "al", "bg"}),
    ("Spanish", re.compile(r"\b(spanish|catalan|basque|andalusian|galician|valencian|paella|gazpacho|salmorejo|tortilla espanola|patatas bravas|croquetas|jamon|fabada|pisto|alb?ndigas|churros|flan|crema catalana|sangria|espeto|pulpo a la gallega)\b", re.I), {"es", "pt", "mx", "ar", "co", "pe", "cl", "cu", "pr", "do", "ve", "uy", "ec", "bo", "py", "gt", "sv", "hn", "cr", "pa", "ph", "ad"}),
    ("German/Austrian", re.compile(r"\b(german|bavarian|austrian|viennese|schnitzel|sauerbraten|bratwurst|currywurst|spatzle|spaetzle|knodel|knoedel|pretzel|brezel|sauerkraut|rouladen|kartoffelsalat|apfelstrudel|strudel|sachertorte|kaiserschmarrn|lebkuchen|stollen|black forest cake|schwarzwalder|goulash)\b", re.I), {"de", "at", "ch", "cz", "hu", "pl", "sk", "si", "hr", "us", "br", "ar", "cl", "na", "li", "lu"}),
    ("Turkish", re.compile(r"\b(turkish|istanbul|anatolian|iskender|adana kebab|doner|lahmacun|pide|borek|menemen|imam bayildi|karniyarik|mercimek|baklava|kunefe|lokum|simit|gozleme|kisir|cacik|kofte)\b", re.I), {"tr", "cy", "gr", "az", "am", "ge", "bg", "ba", "rs", "al", "lb", "sy", "iq", "uz", "kz", "kg"}),
    ("Moroccan/Maghreb", re.compile(r"\b(moroccan|marrakech|tagine|tajine|harira|pastilla|bastilla|b'stilla|zaalouk|chermoula|ras el hanout|rfissa|msemen|baghrir|merguez|shakshuka|couscous)\b", re.I), {"ma", "dz", "tn", "ly", "il", "eg", "fr", "sn", "ml"}),
    ("Levantine/Arab", re.compile(r"\b(lebanese|syrian|palestinian|jordanian|iraqi|egyptian|hummus|falafel|shawarma|tabbouleh|fattoush|baba ghanoush|kibbeh|kibbe|mujadara|mansaf|maqluba|musakhan|koshari|ful medames|molokhia|knafeh|maamoul|labneh|za'?atar|manakish|kafta|shish taouk)\b", re.I), {"lb", "sy", "ps", "jo", "il", "eg", "iq", "sa", "ae", "ye", "om", "kw", "qa", "bh", "tr", "cy", "ly", "tn", "dz", "ma", "sd"}),
    ("American/US Regional", re.compile(r"\b(american|cajun|creole|tex[- ]?mex|new england|southern[- ]style|philly cheesesteak|buffalo wings?|buffalo chicken|sloppy joes?|mac and cheese|mac 'n' cheese|cornbread|hushpuppies|gumbo|jambalaya|etouffee|po'? ?boy|beignets|clam chowder|lobster roll|key lime pie|pecan pie|pumpkin pie|s'?mores|biscuits and gravy|chicken fried steak|meatloaf|tater tot|corn dog|reuben|cubano|cobbler|banana pudding|coleslaw|baked beans|pulled pork|brisket|ranch)\b", re.I), {"us", "ca", "pr", "bm", "ky"}),
    ("Russian/Slavic", re.compile(r"\b(russian|siberian|ukrainian|belarusian|borscht|borsch|stroganoff|pelmeni|vareniki|blini|syrniki|solyanka|okroshka|olivier salad|shchi|ukha|pirozhki|pirogi|kasha|kulebyaka|coulibiac|golubtsy|kholodets|medovik|beef stroganoff)\b", re.I), {"ru", "ua", "by", "kz", "uz", "kg", "pl", "lt", "lv", "ee", "ge", "am", "az", "mn", "md"}),
    ("Polish/Central EU", re.compile(r"\b(polish|pierogi|bigos|zurek|barszcz|kielbasa|golabki|placki|paczki|sernik|makowiec|kotlet schabowy|hungarian|paprikash|langos|halaszle|lecso|czech|svickova|trdelnik|kolache)\b", re.I), {"pl", "ua", "by", "cz", "sk", "hu", "lt", "de", "at", "ro"}),
    ("British/Irish", re.compile(r"\b(british|english|scottish|welsh|irish|fish and chips|shepherd'?s pie|cottage pie|bangers and mash|toad in the hole|yorkshire pudding|cornish pasty|beef wellington|scones|sticky toffee|trifle|banoffee|crumble|bubble and squeak|colcannon|boxty|soda bread|haggis|cullen skink|welsh rarebit|shortbread|victoria sponge|eton mess|mince pies?)\b", re.I), {"gb", "ie", "au", "nz", "ca", "us", "za", "bm", "ky"}),
    ("Ethiopian", re.compile(r"\b(ethiopian|eritrean|doro wat|doro wot|injera|berbere|misir wat|kitfo|tibs|shiro|niter kibbeh|zigni)\b", re.I), {"et", "er", "so", "sd", "ke"}),
    ("West African", re.compile(r"\b(nigerian|ghanaian|senegalese|jollof|egusi|suya|fufu|banku|kenkey|waakye|kelewele|thieboudienne|yassa|mafe|maffe|moin moin|akara|puff puff|chin chin|ndole|eru|attieke|kedjenou|banga|efo riro|ogbono)\b", re.I), {"ng", "gh", "sn", "ci", "ml", "cm", "cd", "bj", "tg", "bf", "gn", "sl", "lr", "gm"}),
    ("Caribbean", re.compile(r"\b(jamaican|cuban|puerto rican|dominican|trinidadian|haitian|jerk chicken|jerk pork|ackee|callaloo|oxtail|mofongo|ropa vieja|picadillo|pernil|arroz con gandules|tostones|mangu|doubles|buss up shut|dhalpuri|sada roti|griot|pikliz|pelau|bake and shark)\b", re.I), {"jm", "cu", "pr", "do", "tt", "ht", "gy", "bz", "bb", "bs", "pa", "cr", "co", "ve", "mq", "gp", "aw", "cw", "ky", "bm", "gd", "lc", "ag", "dm", "vc", "kn"}),
    ("Brazilian", re.compile(r"\b(brazilian|bahian|mineiro|gaucho|feijoada|moqueca|pao de queijo|coxinha|brigadeiro|farofa|acaraje|vatapa|picanha|churrasco|bob? de camarao|tacaca|caipirinha|tapioca|quindim|beijinho|pastel de feira)\b", re.I), {"br", "pt", "uy", "py", "ar"}),
    ("Peruvian", re.compile(r"\b(peruvian|ceviche|lomo saltado|aji de gallina|causa|anticuchos|papa a la huancaina|arroz chaufa|seco de|pachamanca|rocoto relleno|pollo a la brasa|aguadito|tacu tacu|suspiro|pisco)\b", re.I), {"pe", "ec", "bo", "cl", "co", "mx", "pa", "cr"}),
    ("Indonesian/Malay", re.compile(r"\b(indonesian|malaysian|malay|nyonya|peranakan|singaporean|rendang|nasi goreng|nasi lemak|laksa|satay|sate|gado[- ]gado|soto|bakso|mie goreng|char kway teow|bak kut teh|hainanese|ayam percik|nasi kerabu|sambal|martabak|pempek|gudeg|rawon|opor|klepon|kuih|kueh|roti canai|roti prata|roti jala|roti john)\b", re.I), {"id", "my", "sg", "bn", "th", "nl", "sr", "za"}),
    ("Filipino", re.compile(r"\b(filipino|tagalog|adobo|sinigang|kare[- ]kare|lechon|lumpia|pancit|sisig|bistek|caldereta|kaldereta|afritada|tinola|arroz caldo|halo[- ]halo|ube|bibingka|leche flan|longganisa|tocino|dinuguan|laing|bicol express)\b", re.I), {"ph", "gu", "us"}),
    ("Australian/NZ", re.compile(r"\b(australian|aussie|melbourne|sydney|queensland|tasmanian|new zealand|kiwi|lamington|anzac biscuit|pavlova|vegemite|damper|meat pie|chiko roll|fairy bread|tim tam|barramundi|hangi|hokey pokey|kumara|whitebait)\b", re.I), {"au", "nz", "gb"}),
    ("Canadian", re.compile(r"\b(canadian|quebec|quebecois|montreal|toronto|ontario|maritime|alberta|winnipeg|saskatoon|poutine|tourtiere|nanaimo bar|butter tart|peameal|bannock|fricot|rappie pie|split pea soup|maple|cipaille|sugar pie|tarte au sucre)\b", re.I), {"ca", "us"}),
    ("South African", re.compile(r"\b(south african|cape malay|afrikaans|bobotie|boerewors|biltong|chakalaka|bunny chow|malva pudding|koeksisters?|melktert|milk tart|potjiekos|sosaties|vetkoek|braai|pap en|bredie|rooibos|rusks)\b", re.I), {"za", "na", "bw", "zw", "mz", "ls", "sz"}),
    ("Persian/Iranian", re.compile(r"\b(persian|iranian|ghormeh sabzi|fesenjan|tahdig|zereshk polo|khoresh|khoresht|ash reshteh|mirza ghasemi|kashke bademjan|joojeh|koobideh|baghali polo|sholeh zard|saffron rice|dolmeh|kuku sabzi)\b", re.I), {"ir", "af", "az", "iq", "tj", "uz"}),
    ("Nordic", re.compile(r"\b(swedish|danish|norwegian|finnish|icelandic|nordic|scandinavian|gravlax|smorrebrod|frikadeller|kottbullar|janssons|kanelbullar|aebleskiver|risalamande|lutefisk|lefse|farikal|raspeball|karjalanpiirakka|lohikeitto|korvapuusti|skyr|plokkfiskur|hangikjot|kjotsupa|cardamom bun|lingonberry)\b", re.I), {"se", "dk", "no", "fi", "is", "gl", "fo", "ee", "lv", "us"}),
    ("Central Asian", re.compile(r"\b(uzbek|kazakh|kyrgyz|tajik|turkmen|mongolian|plov|lagman|laghman|manti|samsa|shashlik|beshbarmak|baursak|kuurdak|shorpo|buuz|khuushuur|tsuivan|boortsog|qurut|non|shurpa)\b", re.I), {"uz", "kz", "kg", "tj", "tm", "mn", "ru", "af", "cn", "az", "tr", "am", "ge", "ua"}),
    ("Georgian/Caucasian", re.compile(r"\b(georgian|armenian|azerbaijani|khachapuri|khinkali|lobio|pkhali|shkmeruli|chakapuli|chakhokhbili|churchkhela|satsivi|badrijani|khorovats|lahmajun|gata|dolma|dushbara|qutab|shah plov|lavash)\b", re.I), {"ge", "am", "az", "ru", "tr", "ir"}),
]

# ---------------------------------------------------------------------------
# 2b. Strict Explicit Place-Name Ownership, Homograph Traps & Canonical Dedup
# ---------------------------------------------------------------------------

# Explicit country/territory demonyms & iconic single-country dishes that MUST live only in their home country
EXPLICIT_COUNTRY_OWNERS: List[Tuple[str, re.Pattern, Set[str]]] = [
    ("Singapore", re.compile(r"\bsingapore(?:an)?\b", re.I), {"sg"}),
    ("Hong Kong", re.compile(r"\bhong\s+kong(?:ese)?\b", re.I), {"hk"}),
    ("Macau", re.compile(r"\b(?:macau|macanese)\b", re.I), {"mo"}),
    ("Thai", re.compile(r"\bthai(?:land)?\b", re.I), {"th"}),
    ("Lao", re.compile(r"\b(?:laotian|laos)\b|\blao\b(?!\s+gan\s+ma)", re.I), {"la"}),
    ("Vietnamese", re.compile(r"\bvietnam(?:ese)?\b", re.I), {"vn"}),
    ("Cambodian", re.compile(r"\b(?:cambodian?|khmer)\b", re.I), {"kh"}),
    ("Burmese", re.compile(r"\b(?:burmese|myanmar)\b", re.I), {"mm"}),
    ("Malaysian", re.compile(r"\bmalaysian?\b", re.I), {"my"}),
    ("Indonesian", re.compile(r"\bindonesian?\b", re.I), {"id"}),
    ("Filipino", re.compile(r"\b(?:filipino|philippine)\b", re.I), {"ph"}),
    ("Japanese", re.compile(r"\bjapan(?:ese)?\b", re.I), {"jp"}),
    ("Korean", re.compile(r"\bkorea(?:n)?\b", re.I), {"kr", "kp"}),
    ("Taiwanese", re.compile(r"\btaiwan(?:ese)?\b", re.I), {"tw"}),
    ("Bhutanese/Ema Datshi", re.compile(r"\b(?:bhutanese|ema\s+datshi)\b", re.I), {"bt"}),
    ("Pakistani", re.compile(r"\bpakistani?\b", re.I), {"pk"}),
    ("Sri Lankan", re.compile(r"\bsri\s+lankan?\b", re.I), {"lk"}),
    ("Nepali", re.compile(r"\b(?:nepali|nepalese)\b", re.I), {"np"}),
    ("Bangladeshi", re.compile(r"\bbangladeshi?\b", re.I), {"bd"}),
    ("Afghan", re.compile(r"\bafghan(?:i|istan)?\b", re.I), {"af"}),
    ("Iranian/Persian", re.compile(r"\b(?:iranian?|persian?)\b", re.I), {"ir"}),
    ("Turkish", re.compile(r"\bturkish\b", re.I), {"tr", "cy"}),
    ("Lebanese", re.compile(r"\blebanese\b", re.I), {"lb"}),
    ("Syrian", re.compile(r"\bsyrian?\b", re.I), {"sy"}),
    ("Palestinian", re.compile(r"\bpalestinian?\b", re.I), {"ps"}),
    ("Israeli", re.compile(r"\bisraeli?\b", re.I), {"il"}),
    ("Yemeni", re.compile(r"\byemeni?\b", re.I), {"ye"}),
    ("Moroccan", re.compile(r"\bmoroccan?\b", re.I), {"ma"}),
    ("Tunisian", re.compile(r"\btunisian?\b", re.I), {"tn"}),
    ("Algerian", re.compile(r"\balgerian?\b", re.I), {"dz"}),
    ("Egyptian", re.compile(r"\begyptian?\b", re.I), {"eg"}),
    ("Ethiopian", re.compile(r"\bethiopian?\b", re.I), {"et", "er"}),
    ("Nigerian", re.compile(r"\bnigerian?\b", re.I), {"ng"}),
    ("Ghanaian", re.compile(r"\bghanaian?\b", re.I), {"gh"}),
    ("Senegalese", re.compile(r"\bsenegalese\b", re.I), {"sn"}),
    ("Kenyan", re.compile(r"\bkenyan?\b", re.I), {"ke"}),
    ("Greek", re.compile(r"\bgreek\b", re.I), {"gr", "cy"}),
    ("Polish", re.compile(r"\bpolish\b", re.I), {"pl"}),
    ("Ukrainian", re.compile(r"\bukrainian?\b", re.I), {"ua"}),
    ("Russian", re.compile(r"\brussian?\b", re.I), {"ru"}),
    ("Georgian", re.compile(r"\bgeorgian?\b", re.I), {"ge"}),
    ("Hungarian", re.compile(r"\bhungarian?\b", re.I), {"hu"}),
    ("Swedish", re.compile(r"\bswedish\b", re.I), {"se"}),
    ("Norwegian", re.compile(r"\bnorwegian?\b", re.I), {"no"}),
    ("Finnish", re.compile(r"\bfinnish\b", re.I), {"fi"}),
    ("Icelandic", re.compile(r"\bicelandic?\b", re.I), {"is"}),
    ("Belgian", re.compile(r"\bbelgian?\b", re.I), {"be"}),
    ("Austrian", re.compile(r"\baustrian?\b", re.I), {"at"}),
    ("Scottish", re.compile(r"\bscottish\b", re.I), {"gb"}),
    ("Welsh", re.compile(r"\bwelsh\b", re.I), {"gb"}),
    ("Irish", re.compile(r"\birish\b", re.I), {"ie", "gb"}),
    ("Jamaican", re.compile(r"\bjamaican?\b", re.I), {"jm"}),
    ("Puerto Rican", re.compile(r"\bpuerto\s+rican?\b", re.I), {"pr"}),
    ("Peruvian", re.compile(r"\bperuvian?\b", re.I), {"pe"}),
    ("Brazilian", re.compile(r"\bbrazilian?\b", re.I), {"br"}),
    ("Argentine", re.compile(r"\bargentin(?:e|ian)\b", re.I), {"ar"}),
    ("Colombian", re.compile(r"\bcolombian?\b", re.I), {"co"}),
    ("Chilean", re.compile(r"\bchilean?\b", re.I), {"cl"}),
    ("Venezuelan", re.compile(r"\bvenezuelan?\b", re.I), {"ve"}),
    ("Ecuadorian", re.compile(r"\becuadorian?\b", re.I), {"ec"}),
    ("Australian", re.compile(r"\b(?:australian?|aussie)\b", re.I), {"au"}),
    ("New Zealand", re.compile(r"\bnew\s+zealand\b", re.I), {"nz"}),
    ("New York", re.compile(r"\bnew\s+york\b", re.I), {"us"}),
    ("New Mexico", re.compile(r"\bnew\s+mexic(?:o|an)\b", re.I), {"us"}),
    ("Maryland", re.compile(r"\bmaryland\b", re.I), {"us"}),
    ("Texas", re.compile(r"\b(?:texas|tex[- ]?mex)\b", re.I), {"us"}),
    ("Cajun", re.compile(r"\b(?:cajun|new\s+orleans)\b", re.I), {"us"}),
    ("Hawaiian", re.compile(r"\bhawai(?:i|ian)\b", re.I), {"us"}),
    ("New England", re.compile(r"\bnew\s+england\b", re.I), {"us"}),
    ("Philadelphia", re.compile(r"\b(?:philadelphia|philly)\b", re.I), {"us"}),
    ("Chicago", re.compile(r"\bchicago\b", re.I), {"us"}),
    ("Kansas City", re.compile(r"\bkansas\s+city\b", re.I), {"us"}),
    ("Charleston", re.compile(r"\b(?:charleston|lowcountry)\b", re.I), {"us"}),
]

# Explicit sub-regional names that MUST live only in their true hyperregional leaf
EXPLICIT_LEAF_OWNERS: List[Tuple[str, re.Pattern, Set[str]]] = [
    ("Hiroshima", re.compile(r"\bhiroshima\b", re.I), {"jp_hiroshima_setouchi"}),
    ("Hokkaido/Ishikari", re.compile(r"\b(?:hokkaido|sapporo|ishikari)\b", re.I), {"jp_hokkaido"}),
    ("Okinawa", re.compile(r"\bokinawa(?:n)?\b", re.I), {"jp_okinawa"}),
    ("Nagoya", re.compile(r"\bnagoya\b", re.I), {"jp_nagoya_chubu"}),
    ("Osaka/Kyoto", re.compile(r"\b(?:osaka|kyoto)\b", re.I), {"kansai_kyoto_osaka"}),
    ("Tokyo", re.compile(r"\btokyo\b", re.I), {"kanto_tokyo"}),
    ("Sichuan", re.compile(r"\b(?:sichuan|szechuan|szechwan|chengdu|chongqing)\b", re.I), {"sichuan_chongqing"}),
    ("Hunan", re.compile(r"\bhunan\b", re.I), {"hunan"}),
    ("Yunnan", re.compile(r"\byunnan\b", re.I), {"yunnan"}),
    ("Shanghai", re.compile(r"(?<!lumpiang\s)(?<!lumpia\s)\bshanghai(?:nese)?\b", re.I), {"jiangnan_shanghai"}),
    ("Beijing/Peking", re.compile(r"\b(?:beijing|peking)\b", re.I), {"beijing_shandong"}),
    ("Cantonese", re.compile(r"\bcantonese\b", re.I), {"cn_cantonese", "hk", "mo"}),
    ("Teochew/Chaoshan", re.compile(r"\b(?:teochew|chaoshan)\b", re.I), {"cn_chaoshan", "sg", "penang_north_malay", "johor_south_malay"}),
    ("Hakka", re.compile(r"\bhakka\b", re.I), {"cn_hakka", "tw_taichung_hakka", "penang_north_malay", "sarawak_sabah_borneo"}),
    ("Oaxaca", re.compile(r"\boaxaca(?:n)?\b", re.I), {"oaxacan"}),
    ("Yucatan", re.compile(r"\b(?:yucat[aá]n|yucatecan)\b", re.I), {"yucatecan"}),
    ("Veracruz", re.compile(r"\bveracruz(?:ana)?\b", re.I), {"mx_veracruz"}),
    ("Jalisco", re.compile(r"\b(?:jalisco|guadalajara)\b", re.I), {"mx_jalisco_west"}),
    ("Michoacan", re.compile(r"\bmichoac[aá]n\b", re.I), {"mx_michoacan"}),
    ("Sicily", re.compile(r"\bsicil(?:y|ian|iana)\b", re.I), {"it_sicily"}),
    ("Naples", re.compile(r"\b(?:neapolitan|napoli|napoletana)\b", re.I), {"neapolitan"}),
    ("Sardinia", re.compile(r"\bsardinia(?:n)?\b", re.I), {"it_sardinia"}),
    ("Calabria", re.compile(r"\bcalabria(?:n)?\b", re.I), {"it_calabria"}),
    ("Puglia", re.compile(r"\b(?:pugliese|apulian|puglia)\b", re.I), {"it_puglia"}),
    ("Tuscany", re.compile(r"\b(?:tuscan|toscana|florentine)\b", re.I), {"it_tuscany"}),
    ("Veneto", re.compile(r"\b(?:venetian|veneziana)\b", re.I), {"it_veneto"}),
    ("Bavaria", re.compile(r"\bbavaria(?:n)?\b", re.I), {"de_bavaria"}),
    ("Berlin", re.compile(r"\bberlin(?:er)?\b", re.I), {"de_berlin_brandenburg"}),
    ("Penang", re.compile(r"\bpenang\b", re.I), {"penang_north_malay"}),
    ("Sarawak", re.compile(r"\bsarawak\b", re.I), {"sarawak_sabah_borneo"}),
    ("Kelantan", re.compile(r"\bkelantan\b", re.I), {"kelantan_east_coast"}),
    ("Bicol", re.compile(r"\bbicol\b", re.I), {"ph_bicol"}),
    ("Ilocano", re.compile(r"\b(?:ilocano|ilocos)\b", re.I), {"ph_ilocos_north"}),
    ("Kapampangan", re.compile(r"\b(?:kapampangan|pampanga)\b", re.I), {"ph_pampanga_kapampangan"}),
    ("Andhra/Konaseema", re.compile(r"\b(?:andhra|konaseema|telangana)\b", re.I), {"in_andhra_telangana", "hyderabadi_deccan"}),
    ("Hyderabadi", re.compile(r"\bhyderabad(?:i)?\b", re.I), {"hyderabadi_deccan", "in_andhra_telangana"}),
    ("Kashmiri", re.compile(r"\bkashmir(?:i)?\b", re.I), {"kashmiri"}),
    ("Goan", re.compile(r"\bgoan\b", re.I), {"goan_konkani"}),
    ("Kerala", re.compile(r"\bkerala\b", re.I), {"kerala_malabar"}),
    ("Chettinad", re.compile(r"\bchettinad\b", re.I), {"chettinad_tamil"}),
    ("Bengali", re.compile(r"\bbengal(?:i)?\b", re.I), {"bengali_odia", "bd"}),
    ("New Mexico", re.compile(r"\bnew\s+mexic(?:o|an)\b", re.I), {"us_new_mexico_arizona"}),
    ("Maryland/Chesapeake", re.compile(r"\b(?:maryland|chesapeake|baltimore)\b", re.I), {"us_chesapeake_baltimore"}),
    ("Charleston/Lowcountry", re.compile(r"\b(?:charleston|lowcountry)\b", re.I), {"us_lowcountry_charleston"}),
    ("Philly", re.compile(r"\b(?:philly|philadelphia)\b", re.I), {"us_philadelphia_pa"}),
    ("Kansas City", re.compile(r"\bkansas\s+city\b", re.I), {"us_st_louis_kc"}),
    ("San Francisco", re.compile(r"\bsan\s+francisco\b", re.I), {"us_san_francisco_norcal"}),
    ("Santa Maria", re.compile(r"\bsanta\s+maria\b", re.I), {"us_los_angeles_socal"}),
    ("Kentucky", re.compile(r"\bkentucky\b", re.I), {"us_cincinnati_appalachia"}),
    ("Provence", re.compile(r"\bproven[cç]al(?:e)?\b", re.I), {"provencal"}),
    ("Alsace", re.compile(r"\balsatian\b", re.I), {"fr_alsace"}),
    ("Brittany", re.compile(r"\b(?:breton|brittany)\b", re.I), {"fr_brittany"}),
    ("Normandy", re.compile(r"\bnormand(?:y|ie)?\b", re.I), {"fr_normandy"}),
    ("Basque", re.compile(r"\bbasque\b", re.I), {"es_basque", "fr_southwest_basque"}),
    ("Catalan", re.compile(r"\bcatalan(?:a)?\b", re.I), {"es_catalonia", "ad"}),
    ("Valencia", re.compile(r"\bvalencia(?:n|na)?\b", re.I), {"es_valencia"}),
    ("Galicia", re.compile(r"\bgalicia(?:n)?|gallega\b", re.I), {"es_galicia"}),
    ("Andalusia", re.compile(r"\bandalusia(?:n)?|andaluza\b", re.I), {"es_andalusia"}),
]


def has_place_ownership_conflict(title: str, leaf_id: str, country_id: str) -> bool:
    for _lbl, pat, ok_cids in EXPLICIT_COUNTRY_OWNERS:
        if country_id not in ok_cids and pat.search(title):
            return True
    for _lbl, pat, ok_lids in EXPLICIT_LEAF_OWNERS:
        if leaf_id not in ok_lids and pat.search(title):
            return True
    return False


def has_homograph_trap(title: str, leaf_id: str, country_id: str) -> bool:
    t = title.lower()
    # 1. "Brussels sprouts" is a vegetable, NOT Brussels Belgium cuisine
    if country_id == "be" and re.search(r"\bbrussels?\s+sprouts?\b", t):
        if not re.search(r"\b(belgian|stoemp|waterzooi|carbonnade|witloof)\b", t):
            return True
    # 2. "Chile" (pepper) is NOT Chile the South American country
    if country_id == "cl" and re.search(r"\bchiles?\b", t) and not re.search(r"\bchilean\b", t):
        return True
    # 3. "Turkey" (poultry) is NOT Turkey the country
    if country_id == "tr" and re.search(r"\bturkey\b", t) and not re.search(r"\bturkish\b", t):
        if not re.search(r"\b(kebab|kofte|köfte|borek|börek|pide|manti|lahmacun|urfa|adana|iskender)\b", t):
            return True
    # 4. "Lima beans" is NOT Lima, Peru
    if country_id == "pe" and re.search(r"\blima\s+beans?\b", t):
        return True
    # 5. Mexican "masa harina" / chipotle is NOT Hausa masa in Nigeria
    if country_id == "ng" and re.search(r"\b(masa\s+harina|chipotle|tamale|tortilla|enchilada|taco|burrito)\b", t):
        return True
    # 6. "New Jersey / Jersey Shore / South Jersey" is NOT Jersey (Channel Islands)
    if country_id == "je" and re.search(r"\b(new\s+jersey|jersey\s+shore|south\s+jersey|north\s+jersey|jersey\s+crab|pork\s+roll|taylor\s+ham|diner\s+salad)\b", t):
        return True
    # 7. "Dutch oven" is cookware, NOT Netherlands cuisine
    if country_id == "nl" and re.search(r"\bdutch\s+oven\b", t):
        return True
    # 8. "Java" coffee/cake is NOT Javanese cuisine
    if country_id == "id" and re.search(r"\bjava\b", t) and re.search(r"\b(coffee|mocha|espresso|latte|cake|bread|chocolate|chip|cookie)\b", t):
        return True
    # 9. "Jordan almonds" is NOT Jordan
    if country_id == "jo" and re.search(r"\bjordan\s+almonds?\b", t):
        return True
    # 10. Western "Guinea fowl / Guinea hen" is NOT Guinea
    if country_id in ("gn", "gw", "gq", "pg") and re.search(r"\bguinea\s+(?:fowl|hen|pig)\b", t):
        return True
    # 11. US Georgia (peach/pecan/bourbon/bacon baklava) is NOT country Georgia
    if country_id == "ge" and re.search(r"\b(bourbon|pecan\s+pie|icebox\s+cake|cobbler|southern|bacon)\b", t):
        return True
    # 12. "English muffin pizza" is NOT traditional London cuisine
    if country_id == "gb" and re.search(r"\benglish\s+muffin\b", t):
        return True
    # 13. South Indian Sambar does not belong in Rajasthan/Gujarat or Goa
    if leaf_id in ("rajasthani_gujarati", "goan_konkani") and re.search(r"\bsamb[ha]a?r\b", t):
        return True
    # 14. Generic "Chile Crab" outside Singapore belongs only in Singapore
    if country_id != "sg" and re.search(r"\bchil(?:i|li|e)\s+(?:soft\s+shell\s+)?crabs?\b", t):
        return True
    return False


_CANON_SPELL_MAP = {
    "chilli": "chili", "chillies": "chili", "chilies": "chili", "chiles": "chili", "chile": "chili",
    "crabs": "crab", "shrimps": "shrimp", "prawns": "prawn", "noodles": "noodle", "dumplings": "dumpling",
    "tacos": "taco", "empanadas": "empanada", "pancakes": "pancake", "cakes": "cake", "pies": "pie",
    "cookies": "cookie", "bars": "bar", "rolls": "roll", "buns": "bun", "balls": "ball", "wings": "wing",
    "ribs": "rib", "sandwiches": "sandwich", "burgers": "burger", "beans": "bean", "potatoes": "potato",
    "tomatoes": "tomato", "peppers": "pepper", "mussels": "mussel", "clams": "clam", "oysters": "oyster",
    "eggs": "egg", "skewers": "skewer", "kebabs": "kebab", "kabobs": "kebab", "kababs": "kebab",
    "curries": "curry", "soups": "soup", "stews": "stew", "salads": "salad", "fritters": "fritter",
    "tarts": "tart", "pasties": "pasty", "pastie": "pasty", "rellenos": "relleno",
    "singaporean": "singapore", "malaysian": "malay", "indonesian": "indo", "vietnamese": "viet",
    "japanese": "japan", "korean": "korea", "chinese": "china", "indian": "india", "mexican": "mexico",
    "italian": "italy", "french": "france", "spanish": "spain", "german": "germany", "russian": "russia",
    "polish": "poland", "swedish": "sweden", "turkish": "turkey", "greek": "greece", "moroccan": "morocco",
    "persian": "iran", "iranian": "iran", "filipino": "philippine", "laotian": "lao", "irish": "ireland",
    "scottish": "scotland", "british": "britain", "aussie": "australia", "australian": "australia",
    "satay": "satay", "sate": "satay", "biryani": "biryani", "briyani": "biryani", "beriyani": "biryani",
    "pierogi": "pierogi", "perogi": "pierogi", "pirogi": "pierogi", "bobotie": "bobotie", "babotie": "bobotie",
    "lumpia": "lumpia", "lumpiang": "lumpia", "chowmein": "chow mein", "poboy": "po boy",
    "koora": "kura", "dhal": "dal", "daal": "dal", "dahl": "dal",
}

_CANON_STOP_WORDS = {
    "authentic", "traditional", "classic", "easy", "quick", "best", "homemade", "simple",
    "original", "real", "ultimate", "perfect", "restaurant", "style", "recipe", "recipes",
    "the", "a", "an", "my", "our", "super", "delicious", "flavorful", "crispy", "creamy",
    "rich", "fresh", "famous", "special", "favorite", "favourite", "hawker", "street",
    "home", "house", "world", "great", "good", "hot", "warm", "cold", "sweet", "savory",
    "savoury", "hearty", "healthy", "light", "slow", "cooked", "oven", "baked", "pan",
    "fried", "stir", "deep", "from", "scratch", "with", "and", "in", "of", "for", "two",
    "crowd", "kids", "inspired", "way", "version", "deluxe", "premium", "extra",
    "ii", "iii", "iv", "v", "vi",
}


def canonical_dish_key(title: str) -> str:
    t = title.lower()
    t = re.sub(r"[’'`]", "", t)
    t = re.sub(r"\{[^}]*\}|\([^)]*\)|\[[^\]]*\]", " ", t)
    t = re.sub(r"\bby\s+[a-z0-9_.-]+(?:\s+[a-z0-9_.-]+)?$", "", t)
    t = re.sub(r"\brecipes?\b.*$", "", t)
    t = re.sub(r"\s+[-–—|]\s+.*$", "", t)
    toks = re.findall(r"[a-z]+", t)
    out = []
    for w in toks:
        w = _CANON_SPELL_MAP.get(w, w)
        for sub in w.split():
            if sub not in _CANON_STOP_WORDS:
                out.append(sub)
    return " ".join(out)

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

MUSLIM_MAJORITY_COUNTRIES = {
    "so", "sa", "ye", "om", "kw", "qa", "bh", "ae", "iq", "ir", "af", "pk", "bd",
    "ly", "dz", "tn", "ma", "eg", "sd", "mr", "ne", "td", "km", "dj", "mv", "bn",
    "uz", "kz", "kg", "tj", "tm", "az", "tr", "ps", "jo", "sy", "sn", "gm", "gn",
    "ml", "sl", "bf",
}

MUSLIM_MAJORITY_LEAVES = {
    "ng_north_hausa", "aceh_sumatra", "kelantan_malay", "kelantan_east_coast",
    "cn_xinjiang", "ru_tatarstan_volga", "ru_bashkortostan", "ru_north_caucasus",
    "tz_zanzibar", "zanzibar",
}

PORK_RE = re.compile(
    r"\b(pork|bacon|ham|prosciutto|pancetta|chorizo|lard|salami|pepperoni|gammon|kielbasa|bratwurst|carnitas|al pastor|char siu|tonkatsu|tonkotsu|pulled pork|spare ribs?|baby back|pork belly|pork chop)\b",
    re.IGNORECASE,
)
PORK_INGS = {"pork", "bacon", "ham", "lard", "ground pork", "pork belly", "pork rib", "prosciutto", "pancetta"}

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

CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
NON_LATIN_HEAVY_RE = re.compile(r"[\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\u0600-\u06FF\u0E00-\u0E7F]")


def resolve_hierarchy_path(override: str | None = None) -> Path:
    if override:
        return Path(override)
    for cand in (
        BASE_DIR / "WORLD_HIERARCHY_V9.json",
        MAIN_REPO_ML / "WORLD_HIERARCHY_V9.json",
        BASE_DIR / "WORLD_HIERARCHY_V8.json",
        MAIN_REPO_ML / "WORLD_HIERARCHY_V8.json",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError("Could not locate WORLD_HIERARCHY_V9.json or V8 fallback")


def main() -> None:
    ap = argparse.ArgumentParser(description="Independent authenticity audit of foodmap.lol atlas.json")
    ap.add_argument("--atlas", type=str, default=str(BASE_DIR.parent / "app" / "public" / "model" / "atlas.json"))
    ap.add_argument("--hier", type=str, default=None)
    args = ap.parse_args()

    atlas_path = Path(args.atlas)
    hier_path = resolve_hierarchy_path(args.hier)
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    hier = json.loads(hier_path.read_text(encoding="utf-8"))

    kitchens = atlas["kitchens"]
    countries = atlas["countries"]
    ingredients = atlas["ingredients"]
    dishes = atlas["dishes"]

    country_by_id = {c["id"]: c for c in hier["countries"]}
    region_by_id = {r["id"]: r for r in hier["regions"]}

    leaf_kw_regex: Dict[int, re.Pattern] = {}
    leaf_distinct_ings: Dict[int, Set[str]] = {}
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
                    w = str(w).strip().lower()
                    if len(w) >= 4 and w not in TOO_GENERIC_KW:
                        kws.add(w)
            for field in ("name", "shortName", "city"):
                v = str(src.get(field) or "").strip().lower()
                for part in re.split(r"[/,&()]+", v):
                    p = part.strip()
                    if len(p) >= 4 and p not in TOO_GENERIC_KW:
                        kws.add(p)
        if kws:
            pat = "|".join(re.escape(w) for w in sorted(kws, key=len, reverse=True))
            leaf_kw_regex[idx] = re.compile(rf"(?<!\w)(?:{pat})(?!\w)", re.IGNORECASE)
        else:
            leaf_kw_regex[idx] = re.compile(r"$^")

        sig_all = set()
        for src in (r_obj, c_obj):
            for s in src.get("signatureIngredients", []) or []:
                sig_all.add(str(s).strip().lower())
        leaf_distinct_ings[idx] = {s for s in sig_all if s not in GENERIC_PANTRY_INGS}
        leaf_meta.append({
            "idx": idx,
            "id": lid,
            "name": k["name"],
            "countryId": cid,
            "countryName": k["countryName"],
            "continent": k["continent"],
        })

    total_dishes = len(dishes)
    leaf_stats = [
        {
            "total": 0, "authentic": 0, "title_hit": 0, "distinct_ing": 0,
            "spam": 0, "clickbait": 0, "diet": 0, "appliance": 0, "possessive": 0,
            "leak": 0, "generic": 0, "pork_violation": 0, "cyrillic": 0, "non_latin": 0,
            "spam_ex": [], "leak_ex": [], "gen_ex": [], "samples": [],
        }
        for _ in range(len(kitchens))
    ]
    g = collections.Counter()
    spam_toks = collections.Counter()
    pork_hits = []
    cyrillic_hits = []
    non_latin_hits = []
    leak_hits = []

    for d in dishes:
        title, reg_idx, fmt_idx, base_idx, cook_mins, veg, blurb, ing_ids, techs, course_idx, craft_idx = d[:11]
        st = leaf_stats[reg_idx]
        st["total"] += 1
        if len(st["samples"]) < 6:
            st["samples"].append(title)
        meta = leaf_meta[reg_idx]
        cid = meta["countryId"]
        lid = meta["id"]
        ing_names = {ingredients[i].lower() for i in ing_ids if 0 <= i < len(ingredients)}

        if CYRILLIC_RE.search(title):
            st["cyrillic"] += 1
            g["cyrillic"] += 1
            cyrillic_hits.append((lid, title))
        if NON_LATIN_HEAVY_RE.search(title):
            st["non_latin"] += 1
            g["non_latin"] += 1
            non_latin_hits.append((lid, title))

        m_sev = SEVERE_CLICKBAIT_RE.search(title)
        m_diet = DIET_BUZZWORD_RE.search(title)
        m_app = APPLIANCE_SHORTCUT_RE.search(title)
        is_poss = has_personal_possessive(title)

        if m_sev:
            st["clickbait"] += 1
            g["clickbait"] += 1
            spam_toks[f"cb:{m_sev.group(0).lower()}"] += 1
        if m_diet:
            st["diet"] += 1
            g["diet"] += 1
            spam_toks[f"diet:{m_diet.group(0).lower()}"] += 1
        if m_app:
            st["appliance"] += 1
            g["appliance"] += 1
            spam_toks[f"app:{m_app.group(0).lower()}"] += 1
        if is_poss:
            st["possessive"] += 1
            g["possessive"] += 1
            spam_toks["poss"] += 1

        is_spam = bool(m_sev or m_diet or m_app or is_poss)
        if is_spam:
            st["spam"] += 1
            g["spam"] += 1
            if len(st["spam_ex"]) < 4:
                st["spam_ex"].append(title)

        has_native_title = bool(leaf_kw_regex[reg_idx].search(title))
        distinct_hits = len(ing_names & leaf_distinct_ings[reg_idx])
        if has_native_title:
            st["title_hit"] += 1
            g["title_hit"] += 1
        if distinct_hits >= 1:
            st["distinct_ing"] += 1
            g["distinct_ing"] += 1

        leaked = []
        if not has_native_title:
            for cname, pat, allowed_cids in FOREIGN_SIGNALS:
                if cid not in allowed_cids and pat.search(title):
                    leaked.append(cname)
        is_leak = len(leaked) > 0
        if is_leak:
            st["leak"] += 1
            g["leak"] += 1
            leak_hits.append((lid, title, leaked))
            if len(st["leak_ex"]) < 4:
                st["leak_ex"].append(f"{title} [<-{','.join(leaked)}]")

        is_generic = (not has_native_title) and (not is_leak) and (
            bool(GENERIC_WESTERN_RE.match(title))
            or (distinct_hits == 0 and len(title.split()) <= 5 and not any(ord(c) > 127 for c in title))
        )
        if is_generic:
            st["generic"] += 1
            g["generic"] += 1
            if len(st["gen_ex"]) < 4:
                st["gen_ex"].append(title)

        if lid in MUSLIM_MAJORITY_LEAVES or cid in MUSLIM_MAJORITY_COUNTRIES:
            if PORK_RE.search(title) or bool(ing_names & PORK_INGS):
                st["pork_violation"] += 1
                g["pork_violation"] += 1
                pork_hits.append((lid, title))

        if has_place_ownership_conflict(title, lid, cid):
            g["place_conflict"] += 1
            leak_hits.append((lid, title, ["place_owner"]))
        if has_homograph_trap(title, lid, cid):
            g["homograph"] += 1
            leak_hits.append((lid, title, ["homograph"]))

        is_auth = (not is_spam) and (not is_leak) and (has_native_title or distinct_hits >= 2)
        if is_auth:
            st["authentic"] += 1
            g["authentic"] += 1

    canon_seen = collections.Counter()
    for d in dishes:
        ck = canonical_dish_key(d[0])
        if len(ck) >= 4:
            canon_seen[ck] += 1
    dup_groups = sum(1 for v in canon_seen.values() if v > 1)
    dup_extra = sum(v - 1 for v in canon_seen.values() if v > 1)

    counts = sorted((leaf_stats[i]["total"], leaf_meta[i]["id"], leaf_meta[i]["name"]) for i in range(len(kitchens)))

    print(f"=== INDEPENDENT ATLAS AUDIT (v{atlas.get('v')} | {total_dishes:,} dishes | {len(countries)} countries | {len(kitchens)} leaves) ===")
    print(f"  Hierarchy file:                    {hier_path.name}")
    print(f"  Authentic (native signal & clean): {g['authentic']:,} ({g['authentic']/max(1,total_dishes)*100:.1f}%)")
    print(f"  Native title match:                {g['title_hit']:,} ({g['title_hit']/max(1,total_dishes)*100:.1f}%)")
    print(f"  ANY Blog-Spam / Junk title:        {g['spam']:,} ({g['spam']/max(1,total_dishes)*100:.3f}%)")
    print(f"    - Clickbait={g['clickbait']}, Diet={g['diet']}, Appliance={g['appliance']}, Possessive={g['possessive']}")
    print(f"  Explicit Foreign-Country Leaks:    {g['leak']:,} ({g['leak']/max(1,total_dishes)*100:.3f}%)")
    print(f"  Place-Ownership Conflicts:         {g['place_conflict']:,} | Homograph Traps: {g['homograph']:,}")
    print(f"  Canonical Duplicate Groups:        {dup_groups:,} ({dup_extra:,} extra duplicates)")
    print(f"  Generic Western Filler (no sig):   {g['generic']:,} ({g['generic']/max(1,total_dishes)*100:.2f}%)")
    print(f"  Muslim-majority Pork Violations:   {g['pork_violation']:,}")
    print(f"  Raw Cyrillic Titles:               {g['cyrillic']:,} | Any Non-Latin Titles: {g['non_latin']:,}")
    print(f"  Empty leaves: {sum(1 for c, _, _ in counts if c == 0)} | Min leaf size: {counts[0][0]} ({counts[0][1]})")
    if spam_toks:
        print("  Spam tokens:", spam_toks.most_common(10))
    if leak_hits:
        print("  Leak hits:", leak_hits[:10])
    if pork_hits:
        print("  Pork hits:", pork_hits[:10])
    if non_latin_hits:
        print("  Non-Latin hits:", non_latin_hits[:10])

    # Worst 15 leaves by composite quality score
    ranked = []
    for i, meta in enumerate(leaf_meta):
        st = leaf_stats[i]
        n = max(1, st["total"])
        ar = st["authentic"] / n * 100
        lr = st["leak"] / n * 100
        sr = st["spam"] / n * 100
        gr = st["generic"] / n * 100
        ranked.append((ar - 1.5 * lr - 2.0 * sr - 0.5 * gr, meta, st, ar, lr, sr, gr))
    ranked.sort(key=lambda x: x[0])

    print("\n--- LOWEST-SCORING 15 LEAVES ---")
    for idx_r, (_sc, meta, st, ar, lr, sr, gr) in enumerate(ranked[:15], 1):
        print(f"  {idx_r:2d}. {meta['id']:26s} ({meta['name']:28s}) n={st['total']:3d} Auth={ar:5.1f}% Leak={lr:4.1f}% Spam={sr:4.1f}% Gen={gr:4.1f}%")
        ex = st["leak_ex"][:2] + st["spam_ex"][:2] + st["gen_ex"][:2]
        if ex:
            print(f"        EX: {ex}")


if __name__ == "__main__":
    main()
