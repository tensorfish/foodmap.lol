#!/usr/bin/env python3
"""
foodmap.lol V10 — Local-Language Americas Recipe Harvester
Strictly owns:
  - ml/harvest_local_americas.py
  - ml/raw/local_v10_americas.jsonl

Harvests authentic, real-world regional food recipes written in their LOCAL LANGUAGES
across North America, South America, Central America, and the Caribbean (all 105 leaves
in ml/WORLD_HIERARCHY_V9.json with continent in {north_america, south_america,
caribbean_central}), prioritizing thin leaves (<25 dishes in app/public/model/atlas.json).

5-Stage Polite Multi-Source Architecture:
  Stage 1: somosnlp/RecetasDeLaAbuela (Spanish Latin America, explicit Pais tags,
           precision hyperregional sub-region routing for AR, PE, CO, VE, EC, CL, MX + all ES LatAm).
  Stage 2: Verified Live Spanish Regional JSON-LD/WPRM Recipe Sites across South/Central America
           & Spanish Caribbean (recetas-argentinas.com, cocina-colombiana.com, cocina-ecuatoriana.com,
           laylita.com, recetas-venezolanas.com, cocina-chilena.com, enmicocinahoy.cl,
           recetas-nicaragua.com, recetashonduras.com, cocina-boliviana.com, cocina-cubana.com,
           cocina-uruguaya.com, recetassalvador.com, recetascostarica.com, recetaspanama.com,
           recetas-guatemala.com, recetas-dominicanas.com, cocinadominicana.com,
           recetas-puertorico.com, comedera.com, mexicoenmicocina.com, paulinacocina.net).
  Stage 3: Verified Live Brazilian Portuguese JSON-LD Sites (receiteria.com.br, tudogostoso.com.br,
           receitasnestle.com.br, comidinhasdochef.com, nacozinhadahelo.com.br, cozinhatecnica.com,
           temperando.com) routed into Amazonas/Manaus, Pantanal/Centro-Oeste, Sao Paulo,
           Southern Gaucho, Bahia/Nordeste, Para, Rio/Minas.
  Stage 4: Verified Live French (Martinique, Guadeloupe, French Guiana, Haiti, Quebec, Acadia),
           Dutch (Suriname, Curacao, Aruba), Danish (Greenland), and Anglophone Caribbean / Arctic /
           Cajun recipe sites (tatiemaryse.com, cuisine-creole.com, erableduquebec.ca,
           antilliaans-eten.nl, leukerecepten.nl, uitpaulineskeuken.nl, eefkooktzo.nl,
           francescakookt.nl, keukenliefde.nl, brendakookt.nl, lekkerensimpel.com, kookfans.nl,
           24kitchen.nl, culy.nl, valdemarsro.dk, madensverden.dk, gastromand.dk,
           caribbeanpot.com, alicaspepperpot.com, jehancancook.com, cookingwithria.com,
           africanbites.com, savorythoughts.com, myforkinglife.com, thatgirlcookshealthy.com,
           curiouscuisiniere.com, internationalcuisine.com, tarasmulticulturaltable.com,
           acadianatable.com, realcajunrecipes.com, canadianliving.com).
  Stage 5: Multilingual Wikibooks Cookbook & Local-Language Wikipedia API gap-filler ONLY for
           ultra-thin Americas leaves still below target floor.

Polite crawling: standard User-Agent, per-host rate limiting, never bypasses CAPTCHAs or 403/429.
"""

from __future__ import annotations

import argparse
import ast
import collections
import csv
import html
import io
import json
import re
import sys
import threading
import time
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import requests

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
HIER_PATH = ML_DIR / "WORLD_HIERARCHY_V9.json"
ATLAS_PATH = REPO_ROOT / "app" / "public" / "model" / "atlas.json"
OUT_JSONL = ML_DIR / "raw" / "local_v10_americas.jsonl"

AMERICAS_CONTINENTS = {"north_america", "south_america", "caribbean_central"}

UA = "Mozilla/5.0 (compatible; FoodmapLolHarvester/10.0; +open-culinary-research)"
WIKI_UA = "FoodmapLolHarvester/10.0 (https://foodmap.lol; open-culinary-research) python-requests"
HEADERS = {
    "User-Agent": UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "es-419,es;q=0.9,pt-BR,pt;q=0.9,fr;q=0.8,nl;q=0.8,da;q=0.7,en;q=0.6",
}

# ---------------------------------------------------------------------------
# 1. Per-Host Rate Limiter & Dead-Host Circuit Breaker
# ---------------------------------------------------------------------------

_host_locks: Dict[str, threading.Lock] = {}
_host_locks_guard = threading.Lock()
_host_last_req: Dict[str, float] = {}
_host_blocked: Set[str] = set()
_host_errors: Dict[str, int] = collections.defaultdict(int)


def polite_get(
    session: requests.Session,
    url: str,
    timeout: float = 9.0,
    min_delay: float = 0.25,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Optional[requests.Response]:
    host = urlparse(url).netloc.lower()
    if not host or host in _host_blocked:
        return None
    with _host_locks_guard:
        lock = _host_locks.setdefault(host, threading.Lock())
    with lock:
        if host in _host_blocked:
            return None
        now = time.monotonic()
        wait = min_delay - (now - _host_last_req.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        _host_last_req[host] = time.monotonic()
    try:
        hdrs = dict(HEADERS)
        if extra_headers:
            hdrs.update(extra_headers)
        resp = session.get(url, headers=hdrs, timeout=timeout)
        if resp.status_code in (401, 403, 429):
            _host_blocked.add(host)
            return None
        if resp.status_code != 200:
            return None
        # Skip Cloudflare/CAPTCHA challenge pages immediately
        head = resp.text[:4000].lower()
        if any(sig in head for sig in ("cf-browser-verification", "captcha-delivery", "just a moment...", "g-recaptcha")):
            _host_blocked.add(host)
            return None
        return resp
    except Exception:
        _host_errors[host] += 1
        if _host_errors[host] >= 6:
            _host_blocked.add(host)
        return None


# ---------------------------------------------------------------------------
# 2. Text Normalization, Hygiene & Multilingual Classifiers
# ---------------------------------------------------------------------------

def fold_ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode("ascii").lower()


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", fold_ascii(s))


def strip_html(s: str) -> str:
    txt = re.sub(r"<script[^>]*>.*?</script>", " ", s or "", flags=re.I | re.S)
    txt = re.sub(r"<style[^>]*>.*?</style>", " ", txt, flags=re.I | re.S)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    txt = txt.replace("\u2014", ", ").replace("\u2013", "-").replace("\u00a0", " ")
    txt = re.sub(r"[\u200b-\u200f\ufeff]", "", txt)
    txt = re.sub(r"https?://\S+", "", txt)
    txt = re.sub(r"[\U00010000-\U0010FFFF\u2600-\u27BF]+", "", txt)
    return re.sub(r"\s+", " ", txt).strip()


# Multilingual reject patterns (drinks, non-dishes, clickbait, diet, appliances, listicles)
NON_DISH_RE = re.compile(
    r"\b("
    r"cocktail|coctel|cóctel|smoothie|batido|licuado|milkshake|malteada|lemonade|limonada|"
    r"jugo de|zumo de|suco de|vitamina de|refresco|aguas? frescas?|horchata|chicha morada|"
    r"sangria|sangría|margarita|mojito(?!\s+en\s+coco|\s+criollo|\s+de\s+ajo|\s+verde)|caipirinha|"
    r"daiquiri|piña colada|pina colada|michelada|ponche(?!\s+crema)|café|cafe|coffee|latte|"
    r"infusión|infusion|té de|te de|cha de|chá de|yerba mate|mate cocido|tereré|terere|"
    r"frosting|icing|buttercream|glaseado|cobertura de|chantilly|betún|merengue suizo|"
    r"simple syrup|almíbar|almibar|xarope|sirop de|sirope|"
    r"spice mix|seasoning blend|dry rub|adobo seco|condimento en polvo|sazonador|"
    r"vinaigrette|vinagreta|aderezo|molho para salada|salad dressing|marinada|salmuera|"
    r"baby food|papilla para bebé|dog treats|petisco para cachorro|playdough|"
    r"masa base|masa para pizza|pizza dough|pie crust|masa quebrada|masa de hojaldre|pâte brisée|"
    r"caldo de huesos|bone broth|caldo base|fondo de pollo|fondo oscuro|"
    r"ti[- ]?punch|planteur|rhum arrangé|rhum arrange|shrubb|punch coco|boisson|smoothie|jus de|"
    r"koffie|thee|drankje|likeur|siroop|glazuur|kruidenmix|"
    r"bebida de|chicha andina|pinolillo|atole|champurrado|fruits for black cake|rum-soaked fruits|"
    r"mermelada de paraguaya|tortitas americanas|candy apples|chocoladewafels|millionaires|"
    r"eierkoek|gezonde |brood met rozemarijn|nesquik|nutren|leite moça|leite moca|caldo maggi|"
    r"bolo vulcão|bolo vulcao|scottish skillet|effortless|ultimate |fácil y rápida|facil y rapida|"
    r"receita para festa|receita cremosa|receita fácil|receita facil"
    r")\b",
    re.I,
)

CLICKBAIT_MULTILANG_RE = re.compile(
    r"\b("
    r"top \d+|\d+ recetas|\d+ receitas|\d+ recettes|\d+ recepten|\d+ best|best \d+|"
    r"las mejores|os melhores|les meilleures|de beste|recopilatorio|guía de|guia de|"
    r"cómo limpiar|como limpiar|cómo pelar|como pelar|cómo cortar|como cortar|"
    r"cómo congelar|como congelar|cómo conservar|como conservar|como limpar|como congelar|"
    r"comment conserver|comment congeler|how to store|how to freeze|how to peel|how to cut|"
    r"air[- ]?fryer|freidora de aire|fritadeira elétrica|thermomix|bimby|instant[- ]?pot|"
    r"crock[- ]?pot|slow[- ]?cooker|microondas|micro-ondas|micro-ondes|magnetron|ollas? gm|"
    r"keto|cetogénic|cetogenic|low[- ]?carb|sin gluten|sem glúten|sem gluten|gluten[- ]?free|"
    r"sin azúcar|sem açúcar|sem acucar|sugar[- ]?free|vegano|vegana|vegan|plant[- ]?based|"
    r"light\b|fitness|fit\b|diet\b|dieta|weight watchers|paleo|whole30|detox|adelgazar|"
    r"copycat|fakeaway|marry me|dump cake|box mix|cake mix|campbell|velveeta|cool whip|"
    r"bisquick|pillsbury|kraft|mcdonald|starbucks|taco bell|kfc|subway|burger king|"
    r"en \d+ minutos|em \d+ minutos|in \d+ minutes|\d+[- ]minute|\d+[- ]ingredient|"
    r"súper fácil|super fácil|super facil|muito fácil|muito facil|ultra fácil|rapide et facile|"
    r"snel en makkelijk|heel makkelijk|express\b"
    r")\b",
    re.I,
)

# Foreign non-Americas cuisine leak guard (keep Americas dishes strictly authentic!)
FOREIGN_NON_AMERICAS_RE = re.compile(
    r"\b("
    r"pad thai|tom yum|tom kha|massaman|khao soi|som tum|green curry|red curry|"
    r"sushi|sashimi|ramen|udon|soba|tempura|tonkatsu|yakitori|okonomiyaki|takoyaki|gyoza|onigiri|teriyaki|matcha|miso soup|"
    r"kimchi|bulgogi|bibimbap|japchae|tteokbokki|samgyeopsal|gochujang|kimbap|"
    r"tikka masala|butter chicken|vindaloo|rogan josh|palak paneer|saag paneer|dal makhani|biryani|samosa|dosa|idli|naan|gulab jamun|tandoori|korma|"
    r"pho bo|pho ga|banh mi|banh xeo|bun cha|nuoc cham|"
    r"carbonara|amatriciana|cacio e pepe|tiramisu|tiramisú|risotto|ossobuco|parmigiana|panna cotta|cannoli|arancini|focaccia|bruschetta|minestrone|puttanesca|bolognese|boloñesa|lasaña|lasagna|lasanha|gnocchi|nhoque|ñoquis|ravioli|tortellini|fettuccine|spaghetti|espagueti|macarrones|carbonara|"
    r"paella valenciana|gazpacho andaluz|salmorejo|fabada asturiana|pulpo a la gallega|tortilla española|patatas bravas|cocido madrileño|crema catalana|callos a la madrileña|"
    r"ratatouille|bouillabaisse|cassoulet|boeuf bourguignon|coq au vin|quiche lorraine|croissant|crème brûlée|creme brulee|tarte tatin|tartiflette|gratin dauphinois|croque monsieur|blanquette de veau|pot-au-feu|"
    r"moussaka|musaka|tzatziki|souvlaki|spanakopita|avgolemono|gyros|"
    r"hummus|falafel|shawarma|tabbouleh|tabulé|baba ganoush|shakshuka|baklava|knafeh|mansaf|maqluba|"
    r"tagine|tajine|tajín|harira|couscous marroquí|pastela|chermoula|"
    r"borscht|borsch|pelmeni|vareniki|blini|stroganoff|estrogonofe|strogonoff|pierogi|bigos|goulash|gulash|schnitzel|spaetzle|sauerbraten|sauerkraut|apfelstrudel|sachertorte|"
    r"fish and chips|shepherd'?s pie|cottage pie|yorkshire pudding|beef wellington|haggis|banoffee|sticky toffee|"
    r"jollof|egusi|suya|doro wat|injera|bobotie|bunny chow|khachapuri|khinkali|plov|lagman|"
    r"kung pao|mapo tofu|char siu|dim sum|chow mein|lo mein|xiao long bao|peking duck|pato pekinés|rollitos primavera|cerdo agridulce|"
    r"nasi lemak|laksa|rendang|gado-gado|char kway teow|bak kut teh|sinigang|kare-kare|halo-halo|adobo filipino"
    r")\b",
    re.I,
)

# Exceptions where certain words are authentically local in specific Americas countries
FOREIGN_COUNTRY_ALLOW = {
    "ar": re.compile(r"\b(ñoquis|gnocchi|fideos|tallarines|ravioles|sorrentinos|canelones|milanesa|fugazza|fugazzeta|fainá|faina|pascualina|polenta)\b", re.I),
    "uy": re.compile(r"\b(ñoquis|gnocchi|fainá|faina|pascualina|tallarines|ravioles|capeletis|milanesa|polenta)\b", re.I),
    "br": re.compile(r"\b(nhoque|polenta|esfiha|quibe|kibe|capeletti|agnolotti|cuca|eisbein|marreco)\b", re.I),
    "sr": re.compile(r"\b(roti|masala|bami|nasi|saoto|soto|bara|tjauw min|pitjel|petjel|sambal|saté|sate|ketjap)\b", re.I),
    "gy": re.compile(r"\b(roti|curry|dhal|dal|puri|pholourie|chana|channa|chow mein|fried rice)\b", re.I),
    "tt": re.compile(r"\b(roti|curry|dhal|dal|puri|doubles|channa|aloo|pholourie|geera|buss up shut|saheena|kurma)\b", re.I),
    "pe": re.compile(r"\b(chaufa|tallarín saltado|tallarin saltado|wantán|wantan|chifa|min pao|aeropuerto|kam lu)\b", re.I),
    "ca": re.compile(r"\b(tourtière|tourtiere|tarte au sucre|poutine|cipaille|cretons|ragoût|ragout|soupe aux pois|pâté chinois|pate chinois|pouding chômeur|fèves au lard)\b", re.I),
    "mq": re.compile(r"\b(colombo|accras|acras|boudin|gratin|fricassée|fricassee|blaff|fér?oce|matoutou|blanc[- ]manger|court[- ]bouillon)\b", re.I),
    "gp": re.compile(r"\b(colombo|bokit|accras|acras|dombrés|dombres|boudin|gratin|fricassée|fricassee|blaff|tourment|court[- ]bouillon)\b", re.I),
    "gf": re.compile(r"\b(colombo|bouillon d'awara|pimentade|fricassée|fricassee|blaff|couac|gratin)\b", re.I),
    "ht": re.compile(r"\b(griot|griyo|pikliz|joumou|djon djon|tassot|taso|légume|legim|lambi|bouillon|bouyon|akasan|pen patat|pain patate|diri|sos pwa|poul|pwason)\b", re.I),
    "us": re.compile(r"\b(gumbo|jambalaya|etouffee|étouffée|beignet|po'? ?boy|boudin|crawfish|dirty rice|maque choux|grillades|praline)\b", re.I),
}

LEADING_TITLE_WRAPPER_RE = re.compile(
    r"^(?:"
    r"receta de |receta del |receta de la |receta fácil de |receta tradicional de |receta casera de |"
    r"cómo hacer |como hacer |cómo preparar |como preparar |"
    r"receita de |receita do |receita da |como fazer |aprenda a fazer |"
    r"recette de |recette du |recette de la |recette des |recette d['’]|comment faire |"
    r"recept voor |recept: |zelf maken: |"
    r"opskrift på |opskrift pa |"
    r"how to make |how to cook |recipe for |authentic |traditional |classic |homemade |easy |best "
    r")+",
    re.I,
)

ING_HEADER_RE = re.compile(
    r"^(?:for the |for |para el |para la |para los |para las |para o |para a |para os |para as |"
    r"pour le |pour la |pour les |voor de |voor het |til |ingredientes|ingrédients|ingrediënten|"
    r"ingredienser|ingredients|garnish|topping|guarnición|acompañamiento|acompanhamento|cobertura|"
    r"recheio|relleno|massa|masa|salsa|molho|sauce|marinada|marinade|caldo|calda|decoración|"
    r"opcional|optional|notas|notes|modo de preparo|preparación|préparation|bereiding)\b.*:?$",
    re.I,
)

MEAT_SEAFOOD_RE = re.compile(
    r"\b("
    r"chicken|beef|pork|lamb|goat|duck|turkey|veal|bacon|ham|sausage|chorizo|lard|fish|salmon|"
    r"shrimp|prawn|crab|lobster|conch|octopus|squid|clam|mussel|oyster|cod|tuna|snapper|anchovy|"
    r"caribou|musk ?ox|venison|bison|seal|whale|reindeer|elk|moose|meat|"
    r"pollo|gallina|carne|res|ternera|vacuno|cerdo|puerco|chancho|cochino|cordero|chivo|cabrito|"
    r"pato|pavo|tocino|tocineta|panceta|jamón|jamon|chorizo|longaniza|salchicha|morcilla|manteca|"
    r"chicharrón|chicharron|cecina|charqui|tasajo|pescado|atún|atun|salmón|salmon|bacalao|merluza|"
    r"congrio|corvina|mojarra|trucha|camarón|camaron|camarones|langostino|cangrejo|jaiba|centolla|"
    r"langosta|pulpo|calamar|almeja|mejillón|mejillon|macha|ostión|caracol|mariscos|anchoa|sardina|cuy|alpaca|llama|"
    r"frango|galinha|boi|bife|alcatra|picanha|costela|porco|suíno|suino|lombo|pernil|linguiça|linguica|"
    r"calabresa|presunto|carne seca|charque|carne de sol|peixe|tambaqui|pirarucu|tucunaré|tucunare|"
    r"pintado|pacu|bacalhau|camarão|camarao|siri|caranguejo|lagosta|polvo|lula|marisco|sururu|sardinha|atum|"
    r"poulet|boeuf|bœuf|porc|agneau|cabri|chèvre|canard|dinde|veau|jambon|lardons?|saucisse|boudin|"
    r"poisson|morue|cabillaud|saumon|thon|crevette|ouassou|crabe|langouste|lambi|chatrou|poulpe|calmar|moule|huître|"
    r"kip|kippendij|kipfilet|rundvlees|runder|varkens|lams|geitenvlees|spek|worst|zoutvlees|bakkeljauw|"
    r"vis|zalm|kabeljauw|garnaal|garnalen|krab|kreeft|inktvis|mosselen|"
    r"kylling|oksekød|svinekød|lam|moskusokse|rensdyr|fisk|hellefisk|torsk|laks|ørred|rejer|krabbe|ammassat"
    r")\b",
    re.I,
)


def clean_local_title(raw: str, country_id: str) -> Optional[str]:
    if not raw:
        return None
    t = strip_html(str(raw))
    # Strip Tatie Maryse / blog personal attributions & SEO colon tails
    t = re.sub(r",?\s*(?:selon|de|par)\s+tatie\s+maryse\b.*$", "", t, flags=re.I).strip()
    t = re.sub(r":\s*(?:receita|receta|recette|recept|a classic|the best|easy|how to)\b.*$", "", t, flags=re.I).strip()
    t = re.sub(r"^(?:pr[eé]paration de la |pr[eé]paration du |pr[eé]paration des |la |le |les )(?=[A-ZÀ-ÿ]{2,})", "", t).strip()
    # Split trailing site branding
    t = re.split(r"\s+[|\-]\s+(?:receta|receita|recette|recept|opskrift|recipe|cocina|cozinha|cuisine|blog|tudo ?gostoso|receiteria|nestl[eé]|tatie maryse|paul?ina|laylita|comedera|antilliaans|caribbeanpot|nem\b|nem fiskeret)", t, maxsplit=1, flags=re.I)[0].strip()
    if " | " in t:
        t = t.split(" | ", 1)[0].strip()
    t = LEADING_TITLE_WRAPPER_RE.sub("", t).strip()
    t = re.sub(r"\s*\(?\b(?:receta|receita|recette|recept|opskrift|recipe)s?\b\)?\s*$", "", t, flags=re.I).strip()
    t = re.sub(r"\s*[:!?.]+$", "", t).strip()
    t = re.sub(r"\s+", " ", t).strip()

    # Normalize shouty ALL-CAPS or mixed ALL-CAPS words (e.g. "COLOMBO de PORC", "SHRIMP AND SAUSAGE")
    words = t.split()
    if sum(1 for w in words if len(w) >= 3 and w.isupper()) >= max(1, len(words) // 2):
        t = " ".join(w.capitalize() if i == 0 else (w.lower() if w.isupper() else w) for i, w in enumerate(words))
        t = t[0].upper() + t[1:] if t else t

    if len(t) < 3 or len(t) > 85:
        return None
    if re.match(r"^\d+\s+", t):
        return None
    if NON_DISH_RE.search(t):
        return None
    if CLICKBAIT_MULTILANG_RE.search(t):
        return None
    # Foreign leak guard (respecting authentic country exceptions)
    allow_re = FOREIGN_COUNTRY_ALLOW.get(country_id)
    if FOREIGN_NON_AMERICAS_RE.search(t):
        if not (allow_re and allow_re.search(t)):
            return None
    return t


def parse_raw_ingredient_field(raw_ing: str) -> List[str]:
    """Safely parses either Python-list-literal strings (RecetasDeLaAbuela) or comma/newline lists."""
    s = (raw_ing or "").strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
    return [x.strip() for x in re.split(r"[\n;]+|,(?!\s*\d)", s) if x.strip()]


def clean_local_ingredients(raw_ings: List[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    # Recover if a Python-list-literal was previously split naively across items
    if raw_ings and raw_ings[0].startswith("['") and raw_ings[-1].endswith("']"):
        joined = ", ".join(raw_ings)
        try:
            parsed = ast.literal_eval(joined)
            if isinstance(parsed, list):
                raw_ings = [str(x) for x in parsed]
        except Exception:
            raw_ings = [re.sub(r"^\[?'?|'?\]?$", "", x).strip() for x in raw_ings]
    for item in raw_ings:
        s = strip_html(str(item))
        s = re.sub(r"^\[?'?\s*|\s*'?\]?$", "", s).strip()
        s = re.sub(r"^[\-\*•▪▫◦+>]+\s*", "", s).strip()
        if not s or len(s) < 2 or len(s) > 160:
            continue
        if s.endswith(":") or ING_HEADER_RE.match(s):
            continue
        if re.match(r"^(?:pour (?:une?|le|la|\d+)|para \d+|para (?:la|el) )", s, re.I):
            continue
        if re.search(r"\b(http|www\.|instagram|facebook|youtube|pinterest|suscr[ií]b|inscreva|abonne|nutren|maggi®|leite moça®|nesquik®|nescau®)\b", s, re.I):
            continue
        key = s.lower()
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out[:30]


def make_clean_blurb(desc: str, inst: str, title: str) -> str:
    cand = strip_html(desc) if desc else ""
    # Drop promotional / meta boilerplate
    if not cand or len(cand) < 20 or re.search(r"\b(aprende a preparar|descubre cómo|suscr[ií]bete|leer más|veja como fazer|receita completa|clique aqui|volg ons|kookboek)\b", cand, re.I):
        cand = strip_html(inst) if inst else cand
    if not cand:
        return title
    # Take first 1-2 clean sentences up to 200 chars
    sents = re.split(r"(?<=[.!?])\s+", cand)
    picked = ""
    for s in sents:
        s = s.strip()
        if len(s) < 12:
            continue
        if not picked:
            picked = s
        elif len(picked) + len(s) + 1 <= 200:
            picked = f"{picked} {s}"
        else:
            break
    if not picked:
        picked = cand[:195]
    if len(picked) > 210:
        picked = picked[:207].rsplit(" ", 1)[0].rstrip(",;:") + "."
    return picked


def infer_techniques(title: str, inst: str) -> List[str]:
    blob = fold_ascii(f"{title} {inst[:900]}")
    techs: List[str] = []
    rules = [
        ("grill", r"\b(parrilla|asador|brasa|churrasco|grelh|grill|bbq|smoke|ahumad|boucan|fogo de chao|charcoal|skewer|broil)\b"),
        ("fry", r"\b(frit|freir|frire|fritar|frituur|pan[- ]fry|deep[- ]fry|dorad|crispy|crocant|empaniz|milanesa|bolinho|pastel|bokit|accras|patacon|tostones)\b"),
        ("bake", r"\b(horno|hornead|forno|assar|assado|four|oven|bake|baked|gratin|tarta|tarte|empanada|pastel de|empadao|bolo|torta|pao|pan |quiche|casserole|pom )\b"),
        ("braise", r"\b(estofad|guisad|guiso|stoba|ragout|fricasse|brais|slow[- ]cook|cozido|refogad|moqueca|colombo|seco de|adobo|carne mechada|ropa vieja|asado negro)\b"),
        ("simmer", r"\b(sopa|caldo|caldillo|chupe|cazuela|sancocho|locro|ajiaco|changua|viche|encebollado|saoto|soup|stew|bouillon|hervir|ferver|mijoter|sudderen|simmer|suaasat|callaloo|oil down|pepperpot|gumbo)\b"),
        ("steam", r"\b(vapor|tamal|humita|hallaca|juane|pamonha|curanto|steamed|vapeur|pibil|hoja de platano|bijao)\b"),
        ("raw", r"\b(ceviche|cebiche|aguachile|tiradito|ensalada|salada|salade|salad|crudo|tartare|pikliz|feroce)\b"),
        ("saute", r"\b(saltead|saltado|saute|refogue|revenir|wok|stir[- ]fry|plancha|skillet)\b"),
    ]
    for name, pat in rules:
        if re.search(pat, blob):
            techs.append(name)
    return techs[:3]


def infer_format(title: str, inst: str) -> str:
    t = fold_ascii(title)
    if re.search(r"\b(sopa|caldo|caldillo|chupe|ajiaco|changua|viche|encebollado|saoto|soup|bouillon|callaloo|suaasat|gumbo|chowder|locro|mute|sancocho|blaff|tacaca|inchicapi|pindasoep)\b", t):
        return "soup"
    if re.search(r"\b(guiso|estofado|stoba|colombo|moqueca|bobo|vatapa|seco de|fricassee|ragout|stew|oil down|pepperpot|griot|carne oreada|posta negra|asado negro|ropa vieja|picadillo|barreado|feijoada|manicoba|caribeu)\b", t):
        return "stew"
    if re.search(r"\b(arroz|rice|moksi alesi|diri|baiao|carreteiro|galinhada|chaufa|pelau|cook[- ]?up|jambalaya|moros|moro de|gallo pinto|casado|risoto)\b", t):
        return "rice"
    if re.search(r"\b(ceviche|cebiche|aguachile|ensalada|salada|salade|salad|feroce|solterito|pikliz|curtido)\b", t):
        return "salad"
    if re.search(r"\b(taco|enchilada|quesadilla|tlayuda|panucho|salbute|baleada|pupusa|arepa|cachapa|patacon|gordita|sope|tlacoyo|tostada|burrito|burro|flauta)\b", t):
        return "flatbread"
    if re.search(r"\b(empanada|saltena|pastel|pastechi|coxinha|corviche|carimanola|aborrajado|marranita|accras|bokit|bara|mandoca|tequeno|bolinho|croqueta|fritter|johnny cake|fry jack|touton|bannock|chipa|mbeju|pandebono|almojabana|pao de queijo)\b", t):
        return "snack"
    if re.search(r"\b(tamal|humita|hallaca|juane|pamonha|nacatamal|montuca|corunda|uchepo|ayaka|hayaca|bollo|ducana)\b", t):
        return "dumpling"
    if re.search(r"\b(asado|churrasco|picanha|costela|tambaqui|pacu|cabrito|cordero|carne en vara|mamona|anticucho|pollo a la brasa|poulet boucane|jerk|zarandeado|parrillada)\b", t):
        return "grilled"
    if re.search(r"\b(torta|bolo|pastel de choclo|empadao|pom |casserole|gratin|pie|tarte|flan|pudim|brigadeiro|quindim|alfajor|dulce|doce|mousse|cocada|sagu|ambrosia|cuca|tourment|blanc[- ]manger|bojo|keshi yena|beignet|churro|tres leches|mazamorra|quesillo|bienmesabe|suspiro|kuchen)\b", t):
        if re.search(r"\b(bolo|torta|flan|pudim|brigadeiro|quindim|alfajor|dulce|doce|mousse|cocada|sagu|ambrosia|cuca|tourment|blanc[- ]manger|bojo|beignet|churro|tres leches|mazamorra|quesillo|bienmesabe|suspiro|kuchen|tarte au sucre|butter tart|nanaimo|pie|tart|cake|pudding)\b", t):
            return "dessert"
        return "baked"
    return "main"


def infer_vegetarian(title: str, ings: List[str]) -> Optional[bool]:
    blob = f"{title} " + " ".join(ings)
    if MEAT_SEAFOOD_RE.search(blob):
        return False
    if len(ings) >= 4:
        return True
    return None


ISO_DUR_RE = re.compile(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?", re.I)


def parse_minutes(val: Any) -> Optional[int]:
    if not val:
        return None
    if isinstance(val, (int, float)):
        v = int(val)
        return v if 5 <= v <= 480 else None
    s = str(val).strip()
    # HH:MM format (e.g. RecetasDeLaAbuela)
    m_hm = re.match(r"^(\d{1,2}):(\d{2})$", s)
    if m_hm:
        tot = int(m_hm.group(1)) * 60 + int(m_hm.group(2))
        return tot if 5 <= tot <= 480 else None
    m_iso = ISO_DUR_RE.search(s)
    if m_iso and any(m_iso.groups()):
        tot = int(m_iso.group(1) or 0) * 1440 + int(m_iso.group(2) or 0) * 60 + int(m_iso.group(3) or 0)
        return tot if 5 <= tot <= 480 else None
    m_num = re.search(r"(\d+)\s*(?:min|m\b)", s, re.I)
    if m_num:
        v = int(m_num.group(1))
        return v if 5 <= v <= 480 else None
    return None


# ---------------------------------------------------------------------------
# 3. HTML / JSON-LD / Multilingual Custom Recipe Extractors
# ---------------------------------------------------------------------------

JSONLD_RE = re.compile(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', re.I | re.S)
WPRM_ING_RE = re.compile(r'<li[^>]*class="[^"]*wprm-recipe-ingredient[^"]*"[^>]*>(.*?)</li>', re.I | re.S)
WPRM_INST_RE = re.compile(r'<li[^>]*class="[^"]*wprm-recipe-instruction[^"]*"[^>]*>(.*?)</li>', re.I | re.S)
WPRM_NAME_RE = re.compile(r'<h[1-4][^>]*class="[^"]*wprm-recipe-name[^"]*"[^>]*>(.*?)</h[1-4]>', re.I | re.S)
TASTY_ING_RE = re.compile(r'<div[^>]*class="[^"]*tasty-recipes-ingredients[^"]*"[^>]*>(.*?)</div>', re.I | re.S)
ITEMPROP_ING_RE = re.compile(r'<(?:li|p|span)[^>]*itemprop=["\'](?:recipeIngredient|ingredients)["\'][^>]*>(.*?)</(?:li|p|span)>', re.I | re.S)
LI_RE = re.compile(r'<li[^>]*>(.*?)</li>', re.I | re.S)
H1_RE = re.compile(r'<h1[^>]*>(.*?)</h1>', re.I | re.S)
META_DESC_RE = re.compile(r'<meta[^>]+(?:name=["\']description["\']|property=["\']og:description["\'])[^>]+content=["\']([^"\']+)["\']', re.I)
OG_TITLE_RE = re.compile(r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']', re.I)

# Multilingual heading -> <ul> extractor (es, pt, fr, nl, da, en)
MULTILANG_ING_UL_RE = re.compile(
    r'<(?:h[2-5]|p|div|strong|b)[^>]*>(?:<[^>]+>|\s)*'
    r'(?:ingredients?|ingredientes|ingr[eé]dients?|ingredi[eë]nten|ingredienser)'
    r'[^<]{0,40}(?:<[^>]+>|\s)*</(?:h[2-5]|p|div|strong|b)>'
    r'.{0,600}?<ul[^>]*>(.*?)</ul>',
    re.I | re.S,
)

# Tatie Maryse custom container (<div class="ingredients">...<div class="contenu">...</div>)
TATIE_ING_RE = re.compile(
    r'<div[^>]*class="[^"]*\bingredients\b[^"]*"[^>]*>.*?<div[^>]*class="[^"]*\bcontenu\b[^"]*"[^>]*>(.*?)</div>\s*</div>\s*</div>',
    re.I | re.S,
)


def find_recipe_jsonld(obj: Any) -> Optional[Dict[str, Any]]:
    if isinstance(obj, dict):
        t = obj.get("@type")
        if t == "Recipe" or (isinstance(t, list) and "Recipe" in t):
            if obj.get("name") and obj.get("recipeIngredient"):
                return obj
        if isinstance(obj.get("@graph"), list):
            for node in obj["@graph"]:
                r = find_recipe_jsonld(node)
                if r:
                    return r
        for v in obj.values():
            if isinstance(v, (dict, list)):
                r = find_recipe_jsonld(v)
                if r:
                    return r
    elif isinstance(obj, list):
        for item in obj:
            r = find_recipe_jsonld(item)
            if r:
                return r
    return None


def flatten_instructions(inst: Any) -> str:
    if not inst:
        return ""
    if isinstance(inst, str):
        return strip_html(inst)
    parts: List[str] = []
    if isinstance(inst, list):
        for it in inst:
            if isinstance(it, str):
                parts.append(it)
            elif isinstance(it, dict):
                if isinstance(it.get("text"), str):
                    parts.append(it["text"])
                elif "itemListElement" in it:
                    parts.append(flatten_instructions(it["itemListElement"]))
    elif isinstance(inst, dict):
        if "text" in inst:
            parts.append(str(inst["text"]))
        elif "itemListElement" in inst:
            parts.append(flatten_instructions(inst["itemListElement"]))
    return strip_html(" ".join(parts))


def extract_recipe_from_html(page_html: str, url: str) -> Optional[Dict[str, Any]]:
    # 1. JSON-LD Recipe
    for m in JSONLD_RE.finditer(page_html):
        blob = m.group(1).strip()
        if not blob or "Recipe" not in blob:
            continue
        try:
            data = json.loads(blob)
        except Exception:
            try:
                data = json.loads(re.sub(r"^\s*//.*$", "", blob, flags=re.M).strip())
            except Exception:
                continue
        rec = find_recipe_jsonld(data)
        if rec:
            raw_ings = rec.get("recipeIngredient") or []
            if isinstance(raw_ings, str):
                raw_ings = [x.strip() for x in re.split(r"[\n,;]+", raw_ings) if x.strip()]
            return {
                "name": strip_html(str(rec.get("name") or "")),
                "ingredients": [str(x) for x in raw_ings],
                "description": strip_html(str(rec.get("description") or "")),
                "instructions": flatten_instructions(rec.get("recipeInstructions")),
                "cook_minutes": parse_minutes(rec.get("totalTime")) or parse_minutes(rec.get("cookTime")),
            }

    # 2. WPRM / Tasty / Itemprop / Tatie Maryse / Multilingual Heading-UL fallback
    ings: List[str] = []
    title = ""
    inst = ""

    wprm = WPRM_ING_RE.findall(page_html)
    if len(wprm) >= 4:
        ings = [strip_html(x) for x in wprm]
        mn = WPRM_NAME_RE.search(page_html)
        if mn:
            title = strip_html(mn.group(1))
        inst = " ".join(strip_html(x) for x in WPRM_INST_RE.findall(page_html))

    if len(ings) < 4:
        mt = TASTY_ING_RE.search(page_html)
        if mt:
            cand = [strip_html(x) for x in LI_RE.findall(mt.group(1))]
            if len(cand) >= 4:
                ings = cand

    if len(ings) < 4:
        ip = ITEMPROP_ING_RE.findall(page_html)
        if len(ip) >= 4:
            ings = [strip_html(x) for x in ip]

    # Tatie Maryse custom container (<div class="ingredients">...<div class="contenu">)
    if len(ings) < 4 and "tatiemaryse.com" in url:
        m_tm = re.search(r'<div[^>]*class="[^"]*\bingredients\b[^"]*"[^>]*>.*?<div[^>]*class="[^"]*\bcontenu\b[^"]*"[^>]*>(.*?)<div[^>]*class="[^"]*(?:etapes|preparation|recettes-pub-sous-ingredients)', page_html, re.I | re.S)
        if m_tm:
            blk = m_tm.group(1)
            # Split by <br> and </p>
            lines = [strip_html(x) for x in re.split(r"<br\s*/?>|</p>|</li>", blk, flags=re.I)]
            cand = [
                x for x in lines
                if 3 <= len(x) <= 130
                and not x.startswith("*")
                and not re.match(r"^(?:pour \d+|ingr[eé]dients|fermer|ouvrir)", x, re.I)
            ]
            if len(cand) >= 4:
                ings = cand

    if len(ings) < 4:
        # Multilingual heading -> <ul>
        body = page_html.split("<body", 1)[-1]
        m_ul = MULTILANG_ING_UL_RE.search(body)
        if m_ul:
            cand = [strip_html(x) for x in LI_RE.findall(m_ul.group(1))]
            cand = [x for x in cand if 2 <= len(x) <= 140]
            if 4 <= len(cand) <= 40:
                ings = cand

    if len(ings) < 4:
        return None

    if not title:
        mh = H1_RE.search(page_html)
        if mh:
            title = strip_html(mh.group(1))
    if not title:
        mog = OG_TITLE_RE.search(page_html[:25000])
        if mog:
            title = strip_html(mog.group(1))
    if not title:
        return None

    desc = ""
    md = META_DESC_RE.search(page_html[:25000])
    if md:
        desc = strip_html(md.group(1))

    return {
        "name": title,
        "ingredients": ings,
        "description": desc,
        "instructions": inst[:1200],
        "cook_minutes": None,
    }


def parse_sitemap_urls(
    session: requests.Session,
    sm_url: str,
    depth: int = 0,
    max_sub: int = 12,
    max_urls: int = 12000,
    sub_filter: Optional[re.Pattern] = None,
) -> List[str]:
    resp = polite_get(session, sm_url, timeout=10, min_delay=0.15)
    if not resp:
        return []
    text = resp.text
    if "<urlset" not in text and "<sitemapindex" not in text:
        return []
    locs = re.findall(r"<loc>\s*(https?://[^<\s]+)\s*</loc>", text)
    if "<sitemapindex" in text and depth < 1:
        subs = []
        for u in locs:
            low = u.lower()
            if sub_filter:
                if sub_filter.search(low):
                    subs.append(u)
            elif any(k in low for k in ("post-sitemap", "posts-post", "recipe", "recet", "receit", "recept", "leu_recipe", "sitemap-1", "sitemap-2", "sitemap-3", "sitemap-4", "sitemap-5", "sitemap-6", "sitemap-7", "sitemap-8")):
                subs.append(u)
        if not subs:
            subs = [u for u in locs if not any(b in u.lower() for b in ("category", "tag", "author", "page-sitemap", "video", "image"))][:max_sub]
        out: List[str] = []
        for sub in subs[:max_sub]:
            out.extend(parse_sitemap_urls(session, sub, depth=depth + 1, max_sub=max_sub, max_urls=max_urls))
            if len(out) >= max_urls:
                break
        return out[:max_urls]
    return locs[:max_urls]


# ---------------------------------------------------------------------------
# 4. Americas Hierarchy Loading & Hyperregional Routing Rules
# ---------------------------------------------------------------------------

def load_americas_leaves() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int], Set[str]]:
    hier = json.loads(HIER_PATH.read_text(encoding="utf-8"))
    atlas = json.loads(ATLAS_PATH.read_text(encoding="utf-8"))

    k_idx_to_id = {i: k["id"] for i, k in enumerate(atlas["kitchens"])}
    atlas_counts = collections.Counter(k_idx_to_id[d[1]] for d in atlas["dishes"])
    existing_titles: Set[str] = set()
    for d in atlas["dishes"]:
        existing_titles.add(norm_key(str(d[0])))

    c_by_id = {c["id"]: c for c in hier["countries"]}
    leaves: Dict[str, Dict[str, Any]] = {}

    for c in hier["countries"]:
        if c["continent"] in AMERICAS_CONTINENTS and not c.get("childIds"):
            leaves[c["id"]] = {
                "leaf_id": c["id"],
                "country_id": c["id"].lower(),
                "name": c["name"],
                "continent": c["continent"],
                "cur_count": atlas_counts.get(c["id"], 0),
                "iconic": c.get("iconicDishes", []),
                "keywords": c.get("keywords", []),
            }
    for r in hier.get("regions", []):
        cid = (r.get("parentCountryId") or r.get("countryId") or "").lower()
        cont = r.get("continent") or c_by_id.get(cid, {}).get("continent")
        if cont in AMERICAS_CONTINENTS:
            leaves[r["id"]] = {
                "leaf_id": r["id"],
                "country_id": cid,
                "name": r["name"],
                "continent": cont,
                "cur_count": atlas_counts.get(r["id"], 0),
                "iconic": r.get("iconicDishes", []),
                "keywords": r.get("keywords", []),
            }
    return leaves, dict(atlas_counts), existing_titles


# Sub-region routing rules for multi-leaf Latin American & Brazilian countries
# Order matters: ultra-thin sub-regions are checked FIRST with specific authentic markers!
SUBREGION_RULES: Dict[str, List[Tuple[str, re.Pattern]]] = {
    "ar": [
        ("ar_tierra_del_fuego", re.compile(r"\b(centolla|merluza negra|fueguin|tierra del fuego|ushuaia|patagonic|patagonia|cordero patagonic|cordero al asador|cordero al palo|cordero a la estaca|cazuela de mariscos|cholgas|mejillones|calafate|torta galesa|ruibarbo|trucha patagonica|trucha a la|estofado de cordero|guiso de cordero|empanadas? de cordero|empanadas? de centolla|ciego|capon|guanaco|robalo|abadejo)\b", re.I)),
        ("ar_norte_salta", re.compile(r"\b(salten[ao]|tucuman[ao]|jujen[ao]|catamarquen|santiaguen|norten[ao]|salta|tucuman|jujuy|locro|humita|tamal|tamales|carbonada|api |mazamorra|cayote|quesillo|charqui|charquican|quinua|quinoa|llama|chivito|bollos caseros|tortilla a la parrilla|tortilla santiaguena|empanadilla|anchapi|cazuela de cabrito|guiso de quinoa|sopa majada|tomatican|chanfaina|patasca|guiso de mote|mote con)\b", re.I)),
        ("ar_patagonia_andean", re.compile(r"\b(bariloche|neuquen|chubut|rio negro|mendoza|cuyo|mendocin|ciervo|jabali|ahumad|frambuesa|rosa mosqueta|pinon|pinones|curanto|carne a la olla|pastel de papa|guiso carrero|puchero|asado a la olla|cordero)\b", re.I)),
        ("ar_buenos_aires", re.compile(r".", re.I)),
    ],
    "pe": [
        ("pe_amazon_iquitos", re.compile(r"\b(juane|ninajuane|tacacho|cecina|inchicapi|patarashca|paiche|doncella|chonta|cocona|camu camu|aguaje|timbuche|sarapatera|chaufa amazonic|inguiri|charapita|selva|amazon|iquitos|loreto|pucallpa|tarapoto|ucayali|suri|maduro con queso|platanos? asados? con cecina|caldo de carachama|pango|cazuela de pescado amazonic|arroz con cecina|ceviche de paiche|ceviche de doncella)\b", re.I)),
        ("pe_cusco_andean", re.compile(r"\b(pachamanca|chiri uchu|cuy|alpaca|kapchi|capchi|olluquito|olluco|quinua|quinoa|trucha|choclo con queso|timpu|puchero|chairo|patasca|mondongo|sopa de moron|lawa|tarwi|chocho|mote|oca|huatia|cusco|cuzco|puno|ayacucho|ancash|cajamarca|huancayo|sierra|andin|sopa de quinua|sopa de trigo|caldo de cabeza|caldo de mote|humita|tamal serrano|mazamorra de calabaza|chicharron cusqueno|adobo cusqueno|pepian de choclo|pepian de cuy|cazuela de cordero|sopa a la minuta|chupe de quinua|chupe de habas|solterito de habas|queso frito con choclo)\b", re.I)),
        ("pe_arequipa", re.compile(r"\b(arequip|rocoto relleno|chupe de camarones|ocopa|adobo arequipeno|solterito|escribano|malaya dorada|queso helado|chaque|zarza de|pastel de papa|pastel de tallarin|pebre arequipeno|cauche|cauchi|sopa de chairo|costillar dorado|sango|bunuelos arequipenos|chicharron de chancho|americano arequipeno)\b", re.I)),
        ("pe_lima_coastal", re.compile(r".", re.I)),
    ],
    "co": [
        ("co_santander_llanos", re.compile(r"\b(santander|llaner|llanos|boyaca|bucaramanga|cucuta|villavicencio|mute|pepitoria|cabro|carne oreada|arepa santandereana|arepa de maiz pelao|hormiga|hayaca|mamona|ternera a la llanera|pisillo|tungos|carne a la perra|caldo de costilla|bocadillo veleno|tamal santandereano|masato|changua santandereana|sopa de arroz|pabellon llanero|cachama|bagre en salsa|sancocho de carne salada|carne seca llanera|picada santandereana|pastel de garbanzo|arepa de yuca|caldo de pajarilla|caldo de pescado llanero|chicha de maiz|arroz llanero|envueltos de mazorca)\b", re.I)),
        ("co_pacific_valle", re.compile(r"\b(vallun|cali|calen|pacifico|choco|chocoan|tumaco|buenaventura|cauca|popayan|narino|pastuso|pandebono|pan de bono|aborrajado|marranitas|chuleta valluna|arroz atollado|sancocho de gallina|encocado|piangua|tapao|tapado de pescado|champus|lulada|manjar blanco|cholado|empanada valluna|empanadas? de pipian|pusandao|sancocho de pescado|arroz endiablado|cazuela de mariscos|torta de choclo|tostadas de platano|cuy asado|frito pastuso|locro narinense|helado de paila|carantanta|envuelto de choclo)\b", re.I)),
        ("co_caribbean_cartagena", re.compile(r"\b(costen|cartagena|barranquilla|santa marta|caribe|san andres|monteria|sincelejo|valledupar|posta negra|mote de queso|arepa de huevo|arepa e huevo|carimanola|arroz con coco|arroz de lisa|cayeye|patacon|mojarra|suero costeno|bollo limpio|bollo de mazorca|bollo de yuca|enyucado|cocada|sancocho trifasico|sancocho de bocachico|sancocho de guandu|arroz con chipi|rond[oó]n|rondon|cazuela de camarones|ceviche de camaron|hayaca costena|butifarra|chicharron con bollo|pargo rojo|sierra frita|viuda de pescado|mote de name)\b", re.I)),
        ("co_bogota_cundiboyacense", re.compile(r"\b(bogota|santafere|boyac|cundinamarca|tolima|tolimense|huila|huilense|ajiaco|changua|sobrebarriga|cocido boyacense|almojabana|garulla|tamal tolimense|lechona|cuchuco|mazamorra chiquita|caldo de papa|puchero|merengon|cuajada con melao|arepa boyacense|envueltos|sopa de pan|sopa de cebada|asado huilense|achiras|bizcocho de achira|caldo de ministro|arroz con pollo colombiano)\b", re.I)),
        ("co_antioquia_paisa", re.compile(r".", re.I)),
    ],
    "ve": [
        ("ve_andes_llanos", re.compile(r"\b(andin|merida|tachira|trujillo|llaner|llanos|barinas|apure|guarico|pisca andina|arepa de trigo|arepa andina|carne en vara|trucha|mute andino|mondongo andino|pastelitos andinos|chicha andina|hallaca andina|pisillo|hervido de gallina|sancocho llanero|sancocho de res|curruchete|caldo de papas|acema|pan andino|palo a pique|carne seca|picadillo llanero|sopa de arvejas|sopa de caraotas|ajicero|queso ahumado|dulce de lechosa andino|pastel de yuca|chivo guisado|pabellon llanero|cachapa con queso de mano|arroz con pollo llanero)\b", re.I)),
        ("ve_zulia_maracaibo", re.compile(r"\b(zulian|maracuch|maracaibo|zulia|cabimas|falcon|coro|lara|barquisimeto|patacon|chivo en coco|mojito en coco|mandoca|bollos pelones|tumbarrancho|huevos chimbos|dulce de hicaco|dulce de limonsón|arepa cabimera|tequeyoyo|cazuela zuliana|platano horneado|torta de platano|arroz con coco|escabeche costeno|talkari|tarkari|cazon|empanada de cazon|pastel de chucho|sancocho de pescado|asopado de mariscos|lomo negro|queso palmita|yoyo de platano|arepa tumbada)\b", re.I)),
        ("ve_caracas_central", re.compile(r".", re.I)),
    ],
    "ec": [
        ("ec_amazon_manabi", re.compile(r"\b(manabi|manabita|esmeraldas|esmeralden|amazon|oriente|napo|pastaza|viche|corviche|tonga|encocado|grenoso|cazuela de mariscos|cazuela de pescado|cazuela de camaron|bollo de pescado|maito|ayampaco|caldo de manguera|sal prieta|natilla manabita|hayaca|ceviche de jipijapa|sancocho manabita|tapao|bala de verde|torta de verde|empanada de platano verde|chame|sopa de bolas de verde|seco de gallina criolla|caldo de gallina criolla|camotillo|arroz con camarones|ensumacao|encocao|ceviche de pescado|pescado encocado|chontacuro|tilapia en hoja)\b", re.I)),
        ("ec_guayaquil_coast", re.compile(r"\b(guayaquil|costen|costa|encebollado|bolon de verde|tigrillo|seco de pollo|seco de chivo|seco de carne|arroz con menestra|menestra|ceviche de camaron|ceviche de concha|guatita|caldo de bola|maduro lampreado|empanada de verde|muchines|cangrejada|arroz marinero|arroz con pollo ecuatoriano|patacones|sango de camaron|sango de verde|ceviche mixto|caldo de salchicha|cazuela|bollo|tortilla de verde)\b", re.I)),
        ("ec_quito_sierra", re.compile(r".", re.I)),
    ],
    "cl": [
        ("cl_north_valparaiso", re.compile(r"\b(norte|atacama|tarapaca|arica|iquique|antofagasta|coquimbo|serena|valparaiso|vina del mar|caldillo de congrio|machas a la parmesana|chorrillana|pastel de jaiba|picante de conejo|picante de pollo|picante de guata|kalapurka|calapurca|chairo|chupe de loco|chupe de jaiba|chupe de mariscos|chupe de guatitas|paila marina|mariscal|erizos|piure|congrio|reineta|merluza|jurel|cabrito|chumbeque|papaya|ceviche chileno|empanada de mariscos|empanada de camaron queso|empanada de jaiba|caldillo de pescado|pescado frito|locos con mayonesa|ostiones a la parmesana|almejas a la parmesana|jard[ií]n de mariscos|sopa marinera|arroz con mariscos|quinua nortina|charqui)\b", re.I)),
        ("cl_chiloe_patagonia", re.compile(r"\b(chiloe|chilot|patagonia|magallanes|punta arenas|puerto montt|valdivia|osorno|temuco|araucania|curanto|pulmay|milcao|chapalele|cancato|chochoca|cordero al palo|centolla|chupe de centolla|cazuela de cordero|calafate|murta|kuchen|navajuelas|choritos|salmon ahumado|salmon al horno|estofado de cordero|empanada de centolla|roscas chonchinas|pan amasado chilote|sopa de choritos)\b", re.I)),
        ("cl_santiago_central", re.compile(r".", re.I)),
    ],
    "mx": [
        ("mx_sinaloa_sonora", re.compile(r"\b(sinaloa|sonora|mazatlan|culiacan|hermosillo|aguachile|tacos? gobernador|pescado zarandeado|chilorio|coyotas|carne asada sonorense|machaca sonorense|dogos|burro percheron|gallina pinta|wakabaki|caldo de queso|chimichanga|ceviche sinaloense|marlin ahumado|tacos de marlin|callo de hacha)\b", re.I)),
        ("oaxacan", re.compile(r"\b(oaxaca|oaxaquen|tlayuda|mole negro|mole coloradito|mole amarillo|mole verde|tasajo|tetela|memela|tejate|sopa de guia|chileajo|estofado oaxaqueno|higaditos|enfrijoladas oaxaquenas|empanadas de amarillo|tamales oaxaquenos|quesillo|chapulines|caldo de piedra)\b", re.I)),
        ("yucatecan", re.compile(r"\b(yucatan|yucatec|merida|campeche|cochinita pibil|sopa de lima|panuchos|salbutes|papadzules|poc chuc|relleno negro|queso relleno|tikin xic|tikinxic|mucbipollo|brazo de reina|frijol con puerco|pollo pibil|lomitos de valladolid|escabeche oriental|huevos motulenos|dzik|sikil pak|marquesitas|pan de cazon)\b", re.I)),
        ("mx_michoacan", re.compile(r"\b(michoacan|morelia|patzcuaro|uruapan|carnitas|sopa tarasca|corundas|uchepos|aporreadillo|morisqueta|churipo|atapakua|charales|enchiladas placeras|gaspacho moreliano|chongos zamoranos|olla podrida|birria michoacana)\b", re.I)),
        ("mx_veracruz", re.compile(r"\b(veracruz|jarocho|alvarado|xalapa|huachinango a la veracruzana|pescado a la veracruzana|arroz a la tumbada|chilpachole|picadas|gorditas veracruzanas|zacahuil|vuelve a la vida|camarones al mojo|jaibas rellenas|empanadas de camaron|platanos rellenos|mondongo a la veracruzana|pollo encacahuatado|mole de xico|bocoles)\b", re.I)),
        ("mx_monterrey_norteno", re.compile(r"\b(monterrey|regio|norten|nuevo leon|coahuila|chihuahua|durango|tamaulipas|cabrito|machaca con huevo|asado de puerco|asado de boda|discada|frijoles charros|frijoles puercos|arrachera|cortadillo|caldillo duranguense|carne seca|empalmes|glorias de linares|capirotada nortena|chile con queso)\b", re.I)),
        ("mx_baja", re.compile(r"\b(baja california|ensenada|tijuana|mexicali|la paz|cabos|tacos de pescado|fish tacos|tacos de camaron|ensalada cesar|langosta puerto nuevo|almejas chocolatas|ceviche de lobina|tostada de atun|machaca de mantarraya)\b", re.I)),
        ("mx_jalisco_west", re.compile(r"\b(jalisco|guadalajara|tapatio|tequila|colima|nayarit|birria|torta ahogada|carne en su jugo|pozole rojo|jericalla|tejuino|borrego al pastor|bionico|lonche banado|pacholas|menudo jalisciense|sopa de medula)\b", re.I)),
        ("mx_puebla", re.compile(r"\b(puebla|poblan|mole poblano|chiles en nogada|cemita|tacos arabes|chalupas|molotes|pipian verde|pipian rojo|mole de caderas|huaxmole|rajas poblanas|rajas con crema|tortitas de santa clara|camotes poblanos|rompope|tinga poblana|chanclas poblanas|pelonas)\b", re.I)),
        ("central_cdmx_mexican", re.compile(r".", re.I)),
    ],
    "br": [
        ("br_amazonas_manaus", re.compile(r"\b(manaus|amazonas|amazonense|tambaqui|pirarucu|tucunare|jaraqui|matrinxa|x[- ]?caboquinho|tucuma|cupuacu|uarini|piracui|bodo|caldeirada de peixe|caldeirada amazon|costela de tambaqui|peixe na folha|bolo de macaxeira|mousse de cupuacu|pudim de cupuacu|torta de cupuacu|peixe assado na brasa|farofa de uarini|pirao de peixe)\b", re.I)),
        ("br_pantanal_centro_oeste", re.compile(r"\b(pantanal|pantaneir|centro[- ]?oeste|goias|goian|goiania|cuiaba|cuiaban|mato grosso|pequi|empadao goiano|galinhada|pintado|pacu|mojica|maria isabel|pamonha|chipa|sopa paraguaia|caldo de piranha|caribeu|furrundu|guariroba|buriti|baru|arroz com pequi|frango com pequi|arroz com sua|biscoito de queijo goiano|peixe pintado|pacu assado|farofa de banana|curau de milho|bolo de milho verde|chica doida)\b", re.I)),
        ("br_sao_paulo", re.compile(r"\b(sao paulo|paulista|paulistano|virado a paulista|cuscuz paulista|pastel de feira|coxinha|bauru|mortadela|picadinho|bolinho caipira|beirute|bolinho de chuva|feijoada paulista|sanduiche de pernil|pernil acebolado|fogazza|carne louca|frango a passarinho|bife a parmegiana|bife a role|escondidinho de carne seca|arroz com linguica|farofa de ovo|calabresa acebolada|pastel de carne|pastel de queijo|bolo de fuba cremoso|pudim de leite|brigadeiro|beijinho|cajuzinho|pao de batata|torta de frango|empadao de frango)\b", re.I)),
        ("br_gaucho_south", re.compile(r"\b(gaucho|gaucha|rio grande do sul|porto alegre|parana|paranaense|curitiba|santa catarina|catarinense|florianopolis|sulista|churrasco|picanha|arroz carreteiro|carreteiro|barreado|costela fogo de chao|costela assada|costela no bafo|matambre|entrevero|pinhao|cuca|sagu de vinho|sagu com creme|ambrosia|polenta frita|galeto|capeletti|agnolotti|xis gaucho|chimango|tainha|marreco|carne de onca|pao com bolinho|mocoto|vaca atolada|feijao mexido|farofa de pinhao|torta de pinhao|chimarrao|chimichurri)\b", re.I)),
        ("br_bahia", re.compile(r"\b(bahia|baian|salvador|nordest|pernambuc|recife|ceara|cearense|fortaleza|maranhao|sergipe|alagoas|paraiba|moqueca|bobo de camarao|acaraje|vatapa|caruru|xinxim|abara|casquinha de siri|siri mole|baiao de dois|carne de sol|sarapatel|buchada|cuscuz nordestino|tapioca|bolo de rolo|cartola|cocada|quindim|mungunza|canjica|sururu|arrumadinho|rubacao|bolo de aipim|bolo de mandioca|bolo de macaxeira|escondidinho de carne de sol|arroz de cuxa|peixada cearense|panelada|dobradinha|feijao de corda|farofa de manteiga de garrafa|queijo coalho|pamonha nordestina)\b", re.I)),
        ("br_amazon_para", re.compile(r"\b(paraense|belem|para |pato no tucupi|tacaca|manicoba|tucupi|jambu|vatapa paraense|caruru paraense|unha de caranguejo|acai com peixe|filhote assado|bolo podre|manioc|farinha d'agua|casquinha de caranguejo)\b", re.I)),
        ("br_rio_minas", re.compile(r"\b(mineir|minas gerais|belo horizonte|carioca|rio de janeiro|feijoada|pao de queijo|feijao tropeiro|frango com quiabo|tutu de feijao|vaca atolada|frango ao molho pardo|torresmo|lombo a mineira|costelinha de porco|canjiquinha|bambu|ora[- ]pro[- ]nobis|doce de leite|goiabada|romeu e julieta|broa de fuba|bolo de fuba|bolinho de bacalhau|empada de camarao|file a oswaldo aranha|picadinho carioca|angu|couve a mineira)\b", re.I)),
    ],
}


def route_subregion(country_id: str, title: str, text_blob: str) -> Optional[str]:
    rules = SUBREGION_RULES.get(country_id)
    if not rules:
        return None
    f_title = fold_ascii(title)
    f_blob = fold_ascii(f"{title} {text_blob[:600]}")
    # Prefer title match first so regional dishes aren't misrouted by incidental text
    for lid, pat in rules[:-1]:
        if pat.search(f_title):
            return lid
    for lid, pat in rules[:-1]:
        if pat.search(f_blob):
            return lid
    # Default catch-all only if last rule is wildcard
    if rules[-1][1].pattern == ".":
        return rules[-1][0]
    return None


# ---------------------------------------------------------------------------
# 5. Harvester State & Quota Manager
# ---------------------------------------------------------------------------

class HarvestCollector:
    def __init__(self, leaves: Dict[str, Dict[str, Any]], existing_titles: Set[str]):
        self.leaves = leaves
        self.existing_titles = existing_titles
        self.lock = threading.Lock()
        self.records: List[Dict[str, Any]] = []
        self.seen_urls: Set[str] = set()
        self.seen_leaf_title: Set[Tuple[str, str]] = set()
        self.seen_global_title: Set[str] = set()
        self.per_leaf_added: Dict[str, int] = collections.Counter()

        # Target new recipes per leaf: aggressive for thin leaves (<25), balanced for medium (25-65), modest for rich (65+)
        self.leaf_caps: Dict[str, int] = {}
        for lid, info in leaves.items():
            cur = info["cur_count"]
            if cur < 15:
                self.leaf_caps[lid] = 35
            elif cur < 25:
                self.leaf_caps[lid] = 30
            elif cur < 45:
                self.leaf_caps[lid] = 22
            elif cur < 70:
                self.leaf_caps[lid] = 16
            else:
                self.leaf_caps[lid] = 10

    def needs_more(self, leaf_id: str) -> bool:
        if leaf_id not in self.leaves:
            return False
        with self.lock:
            return self.per_leaf_added[leaf_id] < self.leaf_caps[leaf_id]

    def remaining(self, leaf_id: str) -> int:
        if leaf_id not in self.leaves:
            return 0
        with self.lock:
            return max(0, self.leaf_caps[leaf_id] - self.per_leaf_added[leaf_id])

    def add(
        self,
        title: str,
        ingredients: List[str],
        blurb: str,
        leaf_id: str,
        source_lang: str,
        source_url: str,
        cook_minutes: Optional[int] = None,
        instructions: str = "",
        en_title_hint: Optional[str] = None,
    ) -> bool:
        if leaf_id not in self.leaves:
            return False
        cid = self.leaves[leaf_id]["country_id"]
        cleaned_title = clean_local_title(title, cid)
        if not cleaned_title:
            return False
        cleaned_ings = clean_local_ingredients(ingredients)
        if len(cleaned_ings) < 4:
            return False
        tkey = norm_key(cleaned_title)
        if not tkey or len(tkey) < 3:
            return False

        with self.lock:
            if self.per_leaf_added[leaf_id] >= self.leaf_caps[leaf_id]:
                return False
            if source_url in self.seen_urls:
                return False
            if tkey in self.existing_titles or (leaf_id, tkey) in self.seen_leaf_title:
                return False
            # Avoid exact duplicate title across neighboring countries
            if tkey in self.seen_global_title:
                return False

            dom = urlparse(source_url).netloc.lower().replace("www.", "")
            clean_blurb = make_clean_blurb(blurb, instructions, cleaned_title)
            rec = {
                "title": cleaned_title,
                "en_title_hint": strip_html(en_title_hint) if en_title_hint else None,
                "ingredients": cleaned_ings,
                "blurb": clean_blurb,
                "leaf_id": leaf_id,
                "country_id": cid,
                "source_lang": source_lang,
                "source_url": source_url,
                "source_site": dom,
                "cook_minutes": parse_minutes(cook_minutes),
                "techniques": infer_techniques(cleaned_title, instructions or clean_blurb),
                "format": infer_format(cleaned_title, instructions or clean_blurb),
                "vegetarian": infer_vegetarian(cleaned_title, cleaned_ings),
            }
            self.records.append(rec)
            self.seen_urls.add(source_url)
            self.seen_leaf_title.add((leaf_id, tkey))
            self.seen_global_title.add(tkey)
            self.per_leaf_added[leaf_id] += 1
            return True


# ---------------------------------------------------------------------------
# 6. Stage 1: somosnlp/RecetasDeLaAbuela (Spanish Latin America)
# ---------------------------------------------------------------------------

RDA_ISO3_TO_CC = {
    "MEX": "mx", "PER": "pe", "ARG": "ar", "CHL": "cl", "COL": "co",
    "VEN": "ve", "PRI": "pr", "CUB": "cu", "ECU": "ec", "SLV": "sv",
    "DOM": "do", "GTM": "gt", "URY": "uy", "BOL": "bo", "NIC": "ni",
    "CRI": "cr", "PAN": "pa", "HND": "hn", "PRY": "py",
}


def run_stage1_recetas_abuela(collector: HarvestCollector) -> int:
    print("[Stage 1] Streaming somosnlp/RecetasDeLaAbuela (Spanish Latin America)...", flush=True)
    url = "https://huggingface.co/datasets/somosnlp/RecetasDeLaAbuela/resolve/main/main.csv"
    try:
        resp = requests.get(url, headers={"User-Agent": UA}, timeout=45)
        if resp.status_code != 200:
            print(f"  [Stage 1] HTTP {resp.status_code}, skipping.", flush=True)
            return 0
    except Exception as e:
        print(f"  [Stage 1] Fetch failed: {e}", flush=True)
        return 0

    added = 0
    # Pass 1: prioritize explicit regional/thin-leaf matches before general catch-alls
    rows_by_priority: List[Tuple[int, Dict[str, str], str]] = []
    reader = csv.DictReader(io.StringIO(resp.text))
    for row in reader:
        pais = (row.get("Pais") or "").strip().upper()
        cid = RDA_ISO3_TO_CC.get(pais)
        if not cid:
            continue
        nombre = (row.get("Nombre") or "").strip()
        raw_ing = (row.get("Ingredientes") or "").strip()
        src_url = (row.get("URL") or "").strip()
        if not nombre or not raw_ing or not src_url.startswith("http"):
            continue
        pasos = (row.get("Pasos") or "").strip()
        contexto = (row.get("Contexto") or "").strip()
        cat = (row.get("Categoria") or "").strip()

        if cid in SUBREGION_RULES:
            lid = route_subregion(cid, nombre, f"{cat} {contexto} {pasos[:350]}")
            if not lid:
                continue
        else:
            lid = cid
        if lid not in collector.leaves:
            continue
        prio = collector.leaves[lid]["cur_count"]
        rows_by_priority.append((prio, row, lid))

    # Sort so thinnest leaves and most authentic rows are evaluated first
    rows_by_priority.sort(key=lambda x: x[0])

    for _, row, lid in rows_by_priority:
        if not collector.needs_more(lid):
            continue
        nombre = (row.get("Nombre") or "").strip()
        raw_ing = (row.get("Ingredientes") or "").strip()
        # RecetasDeLaAbuela stores ingredients as Python list literal or comma-separated string
        ings = parse_raw_ingredient_field(raw_ing)
        pasos = (row.get("Pasos") or "").strip()
        contexto = (row.get("Contexto") or "").strip()
        dur = (row.get("Duracion") or row.get("Tiempo") or "").strip()
        src_url = (row.get("URL") or "").strip()
        if collector.add(
            title=nombre,
            ingredients=ings,
            blurb=contexto or pasos[:260],
            leaf_id=lid,
            source_lang="es",
            source_url=src_url,
            cook_minutes=parse_minutes(dur),
            instructions=pasos[:1200],
        ):
            added += 1

    print(f"  [Stage 1] Added {added} authentic Spanish LatAm recipes.", flush=True)
    return added


# ---------------------------------------------------------------------------
# 7. Stage 2: Live Spanish Regional JSON-LD / WPRM Recipe Sites
# ---------------------------------------------------------------------------

# (domain, sitemap_url, country_id_or_None_for_multi, url_recipe_pattern, max_fetch)
SPANISH_REGIONAL_SITES: List[Tuple[str, str, Optional[str], str, int]] = [
    ("recetas-argentinas.com", "https://www.recetas-argentinas.com/sitemap.xml", "ar", r"/recetas/[^/]+/[^/]+$", 90),
    ("cocina-colombiana.com", "https://www.cocina-colombiana.com/sitemap.xml", "co", r"/recetas/[^/]+/[^/]+$", 100),
    ("cocina-ecuatoriana.com", "https://www.cocina-ecuatoriana.com/sitemap.xml", "ec", r"/recetas/[^/]+/[^/]+$", 80),
    ("laylita.com", "https://www.laylita.com/recetas/sitemap_index.xml", "ec", r"/recetas/[a-z0-9-]+/?$", 75),
    ("recetas-venezolanas.com", "https://www.recetas-venezolanas.com/sitemap.xml", "ve", r"/recetas/[^/]+/[^/]+$", 90),
    ("recetavenezolana.com", "https://www.recetavenezolana.com/sitemap.xml", "ve", r"recetavenezolana\.com/[a-z0-9-]+/?$", 65),
    ("cocina-chilena.com", "https://www.cocina-chilena.com/sitemap.xml", "cl", r"/recetas/[^/]+/[^/]+$", 85),
    ("enmicocinahoy.cl", "https://www.enmicocinahoy.cl/sitemap_index.xml", "cl", r"enmicocinahoy\.cl/[a-z0-9-]+/?$", 50),
    ("recetas-nicaragua.com", "https://www.recetas-nicaragua.com/sitemap.xml", "ni", r"/recetas/[^/]+/[^/]+$", 45),
    ("recetashonduras.com", "https://www.recetashonduras.com/sitemap.xml", "hn", r"/recetas/[^/]+/[^/]+$", 40),
    ("cocina-boliviana.com", "https://www.cocina-boliviana.com/sitemap.xml", "bo", r"/recetas/[^/]+/[^/]+$", 35),
    ("cocina-uruguaya.com", "https://www.cocina-uruguaya.com/sitemap.xml", "uy", r"/recetas/[^/]+/[^/]+$", 25),
    ("cocina-cubana.com", "https://www.cocina-cubana.com/sitemap.xml", "cu", r"/recetas/[^/]+/[^/]+$", 25),
    ("recetassalvador.com", "https://www.recetassalvador.com/sitemap.xml", "sv", r"/recetas/[^/]+/[^/]+$", 25),
    ("recetascostarica.com", "https://www.recetascostarica.com/sitemap.xml", "cr", r"/recetas/[^/]+/[^/]+$", 25),
    ("recetaspanama.com", "https://www.recetaspanama.com/sitemap.xml", "pa", r"/recetas/[^/]+/[^/]+$", 30),
    ("recetas-guatemala.com", "https://www.recetas-guatemala.com/sitemap.xml", "gt", r"/recetas/[^/]+/[^/]+$", 25),
    ("recetas-dominicanas.com", "https://www.recetas-dominicanas.com/sitemap.xml", "do", r"/recetas/[^/]+/[^/]+$", 25),
    ("recetas-puertorico.com", "https://www.recetas-puertorico.com/sitemap.xml", "pr", r"/recetas/[^/]+/[^/]+$", 25),
    ("comedera.com", "https://www.comedera.com/sitemap_index.xml", None, r"comedera\.com/[a-z0-9-]+/?$", 140),
]

BAD_ES_SLUG_RE = re.compile(
    r"/(bebidas|cocteles|jugos|batidos|licuados|infusiones|tes|cafes|salsas-y-aderezos|category|tag|author|page|categorias|etiquetas)/|"
    r"(limonada|batido|licuado|jugo-|coctel|smoothie|sangria|michelada|agua-de-|te-de-|cafe-|salsa-para-|aderezo|vinagreta|como-hacer-masa|glaseado)",
    re.I,
)

# Pan-LatAm Spanish matcher for comedera.com -> thin leaves (Peru Amazon/Cusco/Arequipa, Paraguay, Argentina North/Patagonia, Venezuela Zulia/Andes, Colombia Santander/Pacific, Ecuador Manabi, Nicaragua, Honduras)
COMEDERA_LEAF_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("pe_amazon_iquitos", re.compile(r"(juane|tacacho|cecina|inchicapi|patarashca|paiche|cocona|chonta|timbuche|chaufa-amazonic)", re.I)),
    ("pe_cusco_andean", re.compile(r"(pachamanca|chiri-uchu|cuy|alpaca|olluquito|kapchi|chairo|patasca|trucha|quinua|quinoa|huatia|timpu|mondongo-peruano)", re.I)),
    ("pe_arequipa", re.compile(r"(rocoto-relleno|chupe-de-camarones|ocopa|adobo-arequipeno|solterito|escribano|queso-helado|pastel-de-papa)", re.I)),
    ("py", re.compile(r"(paraguay|chipa|mbeju|vori-vori|bori-bori|sopa-paraguaya|pajagua|payagua|kiveve|soyo|pastel-mandio|bife-koygua|mbeyu)", re.I)),
    ("ar_tierra_del_fuego", re.compile(r"(patagoni|cordero-patagonic|centolla|torta-galesa|merluza-negra|cazuela-de-mariscos-argentin)", re.I)),
    ("ar_norte_salta", re.compile(r"(saltena|tucumana|locro|humita|tamales-argentinos|carbonada|api-morado|empanadas-saltenas|empanadas-tucumanas)", re.I)),
    ("co_santander_llanos", re.compile(r"(mute-santandereano|carne-oreada|pepitoria|cabro|ternera-a-la-llanera|mamona|arepa-santandereana|tamal-santandereano)", re.I)),
    ("co_pacific_valle", re.compile(r"(pandebono|aborrajado|marranita|chuleta-valluna|arroz-atollado|sancocho-de-gallina|encocado|champus|lulada)", re.I)),
    ("ve_andes_llanos", re.compile(r"(pisca-andina|arepa-de-trigo|arepa-andina|pastelitos-andinos|carne-en-vara|chicha-andina|hallaca-andina)", re.I)),
    ("ve_zulia_maracaibo", re.compile(r"(patacon-maracucho|patacon-zuliano|chivo-en-coco|mojito-en-coco|mandoca|bollos-pelones|tumbarrancho|huevos-chimbos|tequeyoyo)", re.I)),
    ("ec_amazon_manabi", re.compile(r"(viche|corviche|tonga|encocado|bollo-de-pescado|maito|cazuela-de-pescado|sal-prieta|ecuatorian)", re.I)),
    ("cl_north_valparaiso", re.compile(r"(caldillo-de-congrio|machas-a-la-parmesana|chorrillana|pastel-de-jaiba|paila-marina|mariscal|chupe-de-jaiba|chupe-de-locos|calapurca)", re.I)),
    ("ni", re.compile(r"(nicaragu|vigoron|nacatamal|indio-viejo|gallo-pinto-nicaraguense|baho|vaho|quesillo-nicaraguense|sopa-de-queso|rondon-nicaraguense)", re.I)),
    ("hn", re.compile(r"(hondur|baleada|sopa-de-caracol|pollo-chuco|pollo-con-tajadas|montuca|catrach|tapado-olanchano|sopa-de-capirotadas)", re.I)),
    ("bo", re.compile(r"(bolivi|saltena|sopa-de-mani|silpancho|pique-macho|majadito|fricase-boliviano|chairo|saice|plato-paceno|cuñape|cunape|sonso|masaco)", re.I)),
]


def score_url_for_country(url: str, country_id: str, collector: HarvestCollector) -> Tuple[int, Optional[str]]:
    low = url.lower()
    if BAD_ES_SLUG_RE.search(low):
        return (0, None)
    slug = low.rstrip("/").rsplit("/", 1)[-1].replace("-", " ")
    if country_id in SUBREGION_RULES:
        lid = route_subregion(country_id, slug, slug)
        if not lid or not collector.needs_more(lid):
            return (0, None)
        # Prioritize URLs that explicitly match thin sub-region dish/place markers
        rules = SUBREGION_RULES[country_id]
        explicit_thin = any(pat.search(fold_ascii(slug)) and collector.leaves[r_lid]["cur_count"] < 35 for r_lid, pat in rules[:-1])
        cur = collector.leaves[lid]["cur_count"]
        score = (100 - cur) + (80 if explicit_thin else 0)
        return (score, lid)
    else:
        if not collector.needs_more(country_id):
            return (0, None)
        return (100 - collector.leaves[country_id]["cur_count"], country_id)


def run_stage2_spanish_sites(session: requests.Session, collector: HarvestCollector) -> int:
    print("[Stage 2] Crawling live Spanish regional JSON-LD/WPRM sites...", flush=True)
    fetch_jobs: List[Tuple[int, str, Optional[str], Optional[str]]] = []  # (priority, url, country_id, forced_leaf)

    for dom, sm_url, cid, url_pat, max_fetch in SPANISH_REGIONAL_SITES:
        if cid and cid not in SUBREGION_RULES and not collector.needs_more(cid):
            continue
        urls = parse_sitemap_urls(session, sm_url, max_sub=6, max_urls=5000)
        pat_re = re.compile(url_pat, re.I)
        candidates: List[Tuple[int, str, Optional[str], Optional[str]]] = []

        for u in urls:
            if not pat_re.search(u) or BAD_ES_SLUG_RE.search(u):
                continue
            if cid is None:
                # comedera.com pan-LatAm matching
                for lid, lpat in COMEDERA_LEAF_PATTERNS:
                    if collector.needs_more(lid) and lpat.search(u):
                        prio = 150 - collector.leaves[lid]["cur_count"]
                        candidates.append((prio, u, collector.leaves[lid]["country_id"], lid))
                        break
            else:
                sc, lid = score_url_for_country(u, cid, collector)
                if sc > 0:
                    candidates.append((sc, u, cid, None))

        candidates.sort(key=lambda x: x[0], reverse=True)
        # Keep diversity across subregions instead of only taking one
        picked = candidates[:max_fetch]
        fetch_jobs.extend(picked)
        print(f"  [{dom}] indexed {len(urls)} urls -> queued {len(picked)}", flush=True)

    added = 0

    def process_one(job: Tuple[int, str, Optional[str], Optional[str]]) -> bool:
        _, url, cid, forced_lid = job
        if forced_lid and not collector.needs_more(forced_lid):
            return False
        resp = polite_get(session, url, timeout=9.0, min_delay=0.25)
        if not resp:
            return False
        rec = extract_recipe_from_html(resp.text, url)
        if not rec:
            return False
        if forced_lid:
            lid = forced_lid
        elif cid and cid in SUBREGION_RULES:
            lid = route_subregion(cid, rec["name"], f"{rec['description']} {rec['instructions'][:350]}")
            if not lid:
                return False
        elif cid:
            lid = cid
        else:
            return False
        return collector.add(
            title=rec["name"],
            ingredients=rec["ingredients"],
            blurb=rec["description"],
            leaf_id=lid,
            source_lang="es",
            source_url=url,
            cook_minutes=rec["cook_minutes"],
            instructions=rec["instructions"],
        )

    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(process_one, j) for j in fetch_jobs]
        for fut in as_completed(futs):
            try:
                if fut.result():
                    added += 1
            except Exception:
                pass

    print(f"  [Stage 2] Added {added} live Spanish regional recipes.", flush=True)
    return added


# ---------------------------------------------------------------------------
# 8. Stage 3: Live Brazilian Portuguese JSON-LD Sites (pt)
# ---------------------------------------------------------------------------

BRAZIL_SITES: List[Tuple[str, str, int, Optional[re.Pattern]]] = [
    ("receiteria.com.br", "https://www.receiteria.com.br/sitemap_index.xml", 18, re.compile(r"post-sitemap", re.I)),
    ("comidinhasdochef.com", "https://comidinhasdochef.com/sitemap_index.xml", 8, re.compile(r"post-sitemap", re.I)),
    ("receitasnestle.com.br", "https://www.receitasnestle.com.br/sitemap.xml", 4, None),
    ("nacozinhadahelo.com.br", "https://nacozinhadahelo.com.br/sitemap_index.xml", 4, re.compile(r"post-sitemap", re.I)),
    ("temperando.com", "https://temperando.com/sitemap_index.xml", 4, re.compile(r"post-sitemap", re.I)),
    ("cozinhatecnica.com", "https://cozinhatecnica.com/sitemap_index.xml", 4, re.compile(r"post-sitemap", re.I)),
    ("tudogostoso.com.br", "https://www.tudogostoso.com.br/sitemap.xml", 10, re.compile(r"sitemap-[1-9]\.xml|sitemap-10\.xml", re.I)),
]

BAD_PT_URL_RE = re.compile(
    r"(como-limpar|como-cortar|como-congelar|tipos-de-|diferenca-entre|beneficios-d|airfryer|air-fryer|"
    r"micro-ondas|microondas|low-carb|sem-gluten|vegano|fit-|diet-|suco-de-|vitamina-de-|cha-de-|drink-|coquetel|"
    r"caipirinha|molho-para-|cobertura-de-|chantilly|calda-de-|glace|petisco-para-cachorro)",
    re.I,
)


def run_stage3_brazilian_pt(session: requests.Session, collector: HarvestCollector) -> int:
    print("[Stage 3] Indexing & harvesting Brazilian Portuguese regional sites...", flush=True)
    br_rules = SUBREGION_RULES["br"]
    # Collect matched candidate URLs per Brazilian leaf
    by_leaf: Dict[str, List[str]] = collections.defaultdict(list)
    seen_u: Set[str] = set()

    for dom, sm_url, max_sub, sub_re in BRAZIL_SITES:
        urls = parse_sitemap_urls(session, sm_url, max_sub=max_sub, max_urls=18000, sub_filter=sub_re)
        matched = 0
        for u in urls:
            if u in seen_u or BAD_PT_URL_RE.search(u):
                continue
            low = u.lower()
            if dom == "receiteria.com.br" and "/receita/" not in low:
                continue
            if dom == "receitasnestle.com.br" and "/receitas/" not in low:
                continue
            if dom == "tudogostoso.com.br" and "/receita/" not in low:
                continue
            slug = fold_ascii(low.rstrip("/").rsplit("/", 1)[-1].replace("-", " "))
            for lid, pat in br_rules:
                if pat.search(slug):
                    by_leaf[lid].append(u)
                    seen_u.add(u)
                    matched += 1
                    break
        print(f"  [{dom}] indexed {len(urls)} urls -> {matched} regional BR matches", flush=True)

    # Queue up to 2.5x remaining cap per leaf, prioritizing thin Brazilian leaves
    fetch_jobs: List[Tuple[str, str]] = []
    for lid in ["br_amazonas_manaus", "br_pantanal_centro_oeste", "br_sao_paulo", "br_gaucho_south", "br_bahia", "br_amazon_para", "br_rio_minas"]:
        rem = collector.remaining(lid)
        if rem <= 0:
            continue
        cands = by_leaf.get(lid, [])
        take = cands[: min(len(cands), rem * 3 + 10)]
        for u in take:
            fetch_jobs.append((lid, u))
        print(f"  BR leaf {lid:26s}: {len(cands):4d} cands -> fetching {len(take)}", flush=True)

    added = 0

    def process_pt(job: Tuple[str, str]) -> bool:
        target_lid, url = job
        if not collector.needs_more(target_lid):
            return False
        resp = polite_get(session, url, timeout=9.0, min_delay=0.25)
        if not resp:
            return False
        rec = extract_recipe_from_html(resp.text, url)
        if not rec:
            return False
        # Re-verify best Brazilian leaf using full title + blurb (keep target_lid if it matches)
        routed = route_subregion("br", rec["name"], rec["description"]) or target_lid
        lid = target_lid if collector.needs_more(target_lid) and routed == target_lid else routed
        if not lid or not collector.needs_more(lid):
            lid = target_lid
        return collector.add(
            title=rec["name"],
            ingredients=rec["ingredients"],
            blurb=rec["description"],
            leaf_id=lid,
            source_lang="pt",
            source_url=url,
            cook_minutes=rec["cook_minutes"],
            instructions=rec["instructions"],
        )

    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(process_pt, j) for j in fetch_jobs]
        for fut in as_completed(futs):
            try:
                if fut.result():
                    added += 1
            except Exception:
                pass

    print(f"  [Stage 3] Added {added} authentic Brazilian Portuguese recipes.", flush=True)
    return added


# ---------------------------------------------------------------------------
# 9. Stage 4: French (Antilles/Guyane/Quebec/Haiti), Dutch (Suriname/Curacao/Aruba),
#             Danish (Greenland), & Anglophone Caribbean / Arctic / Cajun
# ---------------------------------------------------------------------------

# Martinique vs Guadeloupe vs Guyane vs Haiti French routing
MQ_GP_GF_HT_RULES: List[Tuple[str, re.Pattern]] = [
    ("gp", re.compile(r"(guadeloup|bokit|dombre|dombres|tourment[- ]d[- ]amour|ouassou|chatrou|cabri|christophine|kassav|cassave|sorbet[- ]coco|blaff|boudin[- ]creole|boudin[- ]blanc|boudin[- ]noir|bebele|b[eé]b[eé]l[eé]|crabe[- ]farci|gratin[- ]de[- ]christophine|colombo[- ]de[- ]cabri|colombo[- ]de[- ]porc|sinobol|fricassee[- ]de[- ]chatrou|accras[- ]de[- ]morue|acras[- ]de[- ]morue|accras[- ]de[- ]crevettes|accras[- ]de[- ]giraumon|banane[- ]pesee|gratin[- ]de[- ]giraumon|tartare[- ]de[- ]daurade|court[- ]bouillon)", re.I)),
    ("mq", re.compile(r"(martiniqu|feroce|matoutou|poulet[- ]boucane|boucane|colombo[- ]de[- ]poulet|colombo[- ]de[- ]poisson|colombo[- ]de[- ]crevettes|colombo[- ]de[- ]lambi|blanc[- ]manger|mont[- ]blanc|banane[- ]jaune|lambi|frikasse|fricassee[- ]de[- ]lambi|fricassee[- ]de[- ]poulet|fricassee[- ]de[- ]porc|trempage|pate[- ]en[- ]pot|soupe[- ]z[- ]habitant|calalou|callaloo|chiquetaille|accras[- ]de[- ]titiri|titiri|gateau[- ]ananas|flan[- ]coco|doucelette|macadam|gratin[- ]d[- ]igname|gratin[- ]de[- ]banane|gratin[- ]de[- ]fruit[- ]a[- ]pain|migans?|migan|boudin[- ]de[- ]lambi|boudin[- ]de[- ]poisson|pate[- ]sale|pain[- ]au[- ]beurre|robinson|amour[- ]cache)", re.I)),
    ("gf", re.compile(r"(guyan|awara|pimentade|couac|colombo[- ]guyanais|blaff[- ]guyanais|fricassee[- ]de[- ]gibier|calou|bouillon[- ]d[- ]awara|pate[- ]creole|tarte[- ]comou|atipa|acoupa|caiman)", re.I)),
    ("ht", re.compile(r"(haiti|ha[iï]ti|griot|griyo|pikliz|joumou|djon[- ]?djon|tassot|taso|legim|legume[- ]haitien|akasan|pain[- ]patate|pen[- ]patat|diri[- ]ak|sos[- ]pwa|kremas|poul[- ]an[- ]sos|pwason[- ]gwo[- ]sel|bouyon[- ]haitien|lambi[- ]haitien|banann[- ]peze|marinad|akra[- ]haitien|mayi[- ]moulen|labouyi|tablet[- ]nwa|dous[- ]makos|tchaka)", re.I)),
]

# Dutch Suriname vs Curacao vs Aruba routing
NL_SURINAME_RE = re.compile(
    r"(surinaam|pom(?:-|\b)|saoto|soto[- ]soep|moksi[- ]alesi|moksi[- ]meti|roti|kousenband|bara(?:-|\b)|bakabana|heri[- ]heri|telo(?:-|\b)|pindasoep|tjauw[- ]min|bojo|fiadoe|pomtajer|zoutvlees|bruine[- ]bonen[- ]met[- ]rijst|pitjel|petjel|masala[- ]kip|kip[- ]masala|kip[- ]kerrie[- ]surinaam|surinaamse[- ]bami|surinaamse[- ]nasi|surinaamse[- ]pastei|surinaamse[- ]kip|bami[- ]surinaam|nasi[- ]surinaam|kokosbrood|cassave[- ]taart|zuurgoed|bakkeljauw[- ]surinaam)",
    re.I,
)
NL_ARUBA_RE = re.compile(
    r"(arub|pastechi|pan[- ]bati|cabrito[- ]stoba|keshi[- ]yena|keri[- ]keri|sopi[- ]di[- ]piska|sopi[- ]di[- ]ostra|calco[- ]stoba|balchi[- ]piska|funchi[- ]hasa|ayaca|bolo[- ]di[- ]pistacho|bolo[- ]di[- ]cashupete|cocada|pan[- ]bollo|stoba[- ]di[- ]karni|piska[- ]hasa|creole[- ]sauce|salsa[- ]crioyo)",
    re.I,
)
NL_CURACAO_RE = re.compile(
    r"(curacao|antilliaans|kabritu[- ]stoba|karni[- ]stoba|galina[- ]stoba|guiambo|giambo|funchi|tutu(?:-|\b)|kala(?:-|\b)|ayaka|sopito|piska[- ]kora|sopi[- ]mondongo|sanger[- ]yena|arepa[- ]di[- ]pampuna|bolo[- ]pretu|bolo[- ]di[- ]glas|stoba|bakkeljauw|pika[- ]siboyo|bami[- ]antilliaans|komkomber[- ]stoba|papaya[- ]stoba|sopi[- ]di[- ]yuwana|sopi[- ]di[- ]karni|karko[- ]stoba|johnny[- ]cake|pan[- ]sera|ko[- ]i[- ]lechi|kokada|tentalaria|cashew[- ]taart|pistache[- ]taart)",
    re.I,
)

# Danish Greenland routing
DA_GREENLAND_RE = re.compile(
    r"(gronland|grønland|suaasat|hellefisk|moskusokse|rensdyr|fjeldorred|fjeldørred|snekrabbe|ammassat|sortebaer|sortebær|kraekkebaer|krækkebær|kvan|rejer|gronlandske[- ]rejer|havkat|torsk|krabbe|laks|vildt|sael|hval)",
    re.I,
)

# Quebec French routing
FR_QUEBEC_RE = re.compile(
    r"(quebec|erable|érablière|cabane[- ]a[- ]sucre|tourtiere|poutine|pate[- ]chinois|pouding[- ]chomeur|tarte[- ]au[- ]sucre|cretons|feves[- ]au[- ]lard|soupe[- ]aux[- ]pois|cipaille|ragout[- ]de[- ]boulettes|ragout[- ]de[- ]pattes|oreilles[- ]de[- ]crisse|sucre[- ]a[- ]la[- ]creme|pets[- ]de[- ]soeur|grand[- ]pere[- ]au[- ]sirop|grands[- ]peres|tarte[- ]aux[- ]bleuets|saumon[- ]a[- ]l[- ]erable|jambon[- ]a[- ]l[- ]erable|galette[- ]de[- ]sarrasin|ploye|fricot|pate[- ]a[- ]la[- ]rapure)",
    re.I,
)

# Anglophone Caribbean & Arctic Canada routing (prioritizing thin leaves!)
EN_AMERICAS_RULES: List[Tuple[str, re.Pattern]] = [
    ("dm", re.compile(r"(dominica(?!n[- ]republic)|crab[- ]backs|ti[- ]ti[- ]ri|sankoche|mountain[- ]chicken|dasheen[- ]soup|breadfruit[- ]oil|dominican[- ]callaloo|bakes[- ]and[- ]saltfish|green[- ]fig[- ]salad|coconut[- ]tablet|provision[- ]soup|agouti)", re.I)),
    ("gd", re.compile(r"(grenad|oil[- ]down|nutmeg[- ]ice[- ]cream|lambie[- ]souse|lambi[- ]souse|grenadian[- ]callaloo|cocoa[- ]tea|bake[- ]and[- ]saltfish|conch[- ]curry|breadfruit[- ]pie|tamarind[- ]balls|spiced[- ]rum[- ]cake)", re.I)),
    ("vc", re.compile(r"(vincent|st[- ]vincent|madongo|arrowroot|roasted[- ]breadfruit|fried[- ]jackfish|tri[- ]tri|vincentian[- ]callaloo|ducana|buljol|pelau[- ]vincent|conch[- ]souse|breadfruit[- ]cou[- ]cou|black[- ]cake)", re.I)),
    ("kn", re.compile(r"(kitts|nevis|goat[- ]water|stewed[- ]saltfish|coconut[- ]dumpling|kittitian|conch[- ]chowder|sugar[- ]cake|black[- ]pudding|johnny[- ]cake|cook[- ]up[- ]rice|spicy[- ]plantain|breadfruit[- ]salad)", re.I)),
    ("ag", re.compile(r"(antigua|barbuda|fungee|fungi[- ]and[- ]pepperpot|ducana|chop[- ]up|antiguan|butter[- ]bread|black[- ]pineapple|conch[- ]water|saltfish[- ]and[- ]chop|seasoned[- ]rice|pepperpot[- ]antigua|souse)", re.I)),
    ("vi", re.compile(r"(virgin[- ]islands|crucian|st[- ]thomas|st[- ]croix|kallaloo|vi[- ]pate|saltfish[- ]pate|beef[- ]pate|conch[- ]in[- ]butter|red[- ]groat|vienna[- ]cake|dumb[- ]bread|guava[- ]tart|fungi[- ]and[- ]boiled[- ]fish|boiled[- ]fish)", re.I)),
    ("ca_nunavut_arctic", re.compile(r"(nunavut|iqaluit|inuit|baffin|arctic[- ]char|palaugaaq|bannock|musk[- ]?ox|caribou|cloudberry|bakeapple|crowberry|maktaaq|arctic[- ]stew|northern[- ]pike|whitefish|elk[- ]stew|venison[- ]stew|labrador[- ]tea)", re.I)),
    ("gl", re.compile(r"(greenland|suaasat|mattak|ammassat|kalaallit|greenlandic|halibut[- ]greenland|crowberry[- ]tart)", re.I)),
    ("ky", re.compile(r"(cayman|heavy[- ]cake|cassava[- ]cake|fish[- ]rundown|conch[- ]stew|conch[- ]fritters|cayman[- ]style[- ]beef|turtle[- ]stew|tortuga[- ]rum|coconut[- ]shrimp)", re.I)),
    ("bz", re.compile(r"(beliz|hudut|fry[- ]jacks|relleno[- ]negro|salbutes|garnaches|boil[- ]up|panades|recado|belizean[- ]rice[- ]and[- ]beans|belizean[- ]stew[- ]chicken|escabeche[- ]belize|cassava[- ]pudding|tamales[- ]belize|gibnut)", re.I)),
    ("bm", re.compile(r"(bermud|fish[- ]chowder|sherry[- ]pepper|cassava[- ]pie|codfish[- ]and[- ]potatoes|shark[- ]hash|johnny[- ]bread|mussel[- ]pie|rum[- ]swizzle[- ]cake|hoppin[- ]john[- ]bermuda)", re.I)),
    ("tc", re.compile(r"(turks|caicos|cracked[- ]conch|conch[- ]salad|conch[- ]fritters|hominy[- ]grits|peas[- ]and[- ]grits|johnny[- ]cake[- ]turks)", re.I)),
    ("bb", re.compile(r"(bajan|barbados|cou[- ]cou|flying[- ]fish|macaroni[- ]pie|pudding[- ]and[- ]souse|saltfish[- ]cakes|conkies|jug[- ]jug|pepperpot[- ]bajan|great[- ]cake|sweet[- ]bread|cassava[- ]pone|fish[- ]cakes)", re.I)),
    ("lc", re.compile(r"(st[- ]lucia|saint[- ]lucia|green[- ]fig[- ]and[- ]saltfish|bouyon|lambi|accra[- ]fritters|cocoa[- ]tea|breadfruit[- ]balls|fig[- ]pie)", re.I)),
    ("bs", re.compile(r"(baham|cracked[- ]conch|conch[- ]salad|conch[- ]fritters|guava[- ]duff|peas[- ]n[- ]rice|bahamian[- ]stew[- ]fish|johnny[- ]cake|souse[- ]bahamian|boiled[- ]fish[- ]grits|rock[- ]lobster)", re.I)),
    ("gy", re.compile(r"(guyan|pepperpot|metemgee|cook[- ]up[- ]rice|pholourie|pine[- ]tart|salara|cassava[- ]pone|bunjal|dhal[- ]puri|black[- ]cake|chow[- ]mein[- ]guyanese|bake[- ]and[- ]saltfish|egg[- ]ball|channa|curry[- ]duck|garlic[- ]pork|black[- ]eye[- ]peas)", re.I)),
    ("ht", re.compile(r"(haiti|griot|pikliz|soup[- ]joumou|djon[- ]djon|tassot|legume|lambi|bouyon|akasan|pain[- ]patate|kremas|sos[- ]pwa|bannann[- ]peze|mayi[- ]moulen|diri[- ]ak|poulet[- ]aux[- ]noix|pwason|dundun|tchaka)", re.I)),
    ("tt", re.compile(r"(trini|trinidad|tobago|doubles|pelau|bake[- ]and[- ]shark|buss[- ]up[- ]shut|paratha[- ]roti|dhalpuri|aloo[- ]pie|saheena|pholourie|geera[- ]pork|geera[- ]chicken|corn[- ]soup|callaloo[- ]trini|crab[- ]and[- ]dumpling|curried[- ]crab|stew[- ]chicken|black[- ]cake|kurma|currants[- ]roll|pastelle|cassava[- ]pone)", re.I)),
    ("ca_maritimes", re.compile(r"(acadian|maritime|newfoundland|nova[- ]scotia|prince[- ]edward|cape[- ]breton|halifax[- ]donair|touton|fricot|rappie[- ]pie|blueberry[- ]grunt|jiggs[- ]dinner|fish[- ]and[- ]brewis|cod[- ]tongues|lobster[- ]roll[- ]nova|ploye|poutine[- ]rapee|hodge[- ]podge|oatcakes)", re.I)),
    ("ca_ontario", re.compile(r"(ontario|toronto|ottawa|butter[- ]tart|peameal[- ]bacon|beavertail|wild[- ]rice[- ]pilaf|wild[- ]rice[- ]soup|muskoka|niagara[- ]peach|maple[- ]butter[- ]tart)", re.I)),
    ("ca_prairies", re.compile(r"(alberta|saskatoon|winnipeg|manitoba|calgary|edmonton|prairie|ginger[- ]beef|honey[- ]dill|bison[- ]chili|bison[- ]burger|bison[- ]stew|saskatoon[- ]berry|flapper[- ]pie|perogy|pierogi[- ]prairie)", re.I)),
    ("ca_bc_vancouver", re.compile(r"(british[- ]columbia|vancouver|victoria|nanaimo[- ]bar|candied[- ]salmon|spot[- ]prawn|west[- ]coast[- ]chowder|cedar[- ]plank[- ]salmon|bc[- ]salmon|dungeness[- ]crab)", re.I)),
    ("ca_yukon_nwt", re.compile(r"(yukon|klondike|yellowknife|northwest[- ]territories|sourdough[- ]bannock|caribou[- ]stew|arctic[- ]grayling|whitefish|elk[- ]chili)", re.I)),
    ("cajun_creole", re.compile(r"(cajun|creole|louisiana|new[- ]orleans|gumbo|jambalaya|etouffee|boudin|crawfish|dirty[- ]rice|maque[- ]choux|grillades|beignet|po[- ]?boy|muffuletta|red[- ]beans[- ]and[- ]rice|sauce[- ]piquante|court[- ]bouillon|andouille|tasso|praline|king[- ]cake|bananas[- ]foster|yakamein|mirliton|calas)", re.I)),
]


def run_stage4_fr_nl_da_en(session: requests.Session, collector: HarvestCollector) -> int:
    print("[Stage 4] Harvesting French (Antilles/Guyane/Quebec/Haiti), Dutch (Suriname/Curacao/Aruba), Danish (Greenland), & Caribbean/Arctic (EN)...", flush=True)
    fetch_jobs: List[Tuple[str, str, str]] = []  # (lang, leaf_id, url)
    seen_u: Set[str] = set()

    # --- 4A. French Antilles & Creole (tatiemaryse.com, cuisine-creole.com) ---
    for dom, sm_url, max_sub in [
        ("tatiemaryse.com", "https://www.tatiemaryse.com/sitemap_index.xml", 4),
        ("cuisine-creole.com", "https://www.cuisine-creole.com/sitemap_index.xml", 3),
    ]:
        urls = parse_sitemap_urls(session, sm_url, max_sub=max_sub, max_urls=3000, sub_filter=re.compile(r"post-sitemap", re.I))
        q_cnt = 0
        # Balance gp and mq across general Antilles recipes (e.g. tatiemaryse is Martinique-based, cuisine-creole spans Guadeloupe/Martinique/Guyane/Haiti)
        toggle_idx = 0
        for u in urls:
            if u in seen_u or re.search(r"(concours|atelier|boutique|fans|blog|interview|livre|agenda|portrait|punch|rhum|cocktail|sirop|jus-de-|smoothie|planteur|ti-punch|shrubb)", u, re.I):
                continue
            slug = fold_ascii(u.rstrip("/").rsplit("/", 1)[-1])
            matched_lid = None
            for lid, pat in MQ_GP_GF_HT_RULES:
                if pat.search(slug):
                    matched_lid = lid
                    break
            if not matched_lid:
                # Both sites are authentic French Antillean recipe blogs; route remaining clear savory/sweet recipe slugs to mq/gp
                if any(w in slug for w in ("poulet", "poisson", "morue", "crevette", "crabe", "porc", "banane", "igname", "giraumon", "christophine", "patate-douce", "coco", "mangue", "ananas", "goyave", "colombo", "accras", "acras", "gratin", "soupe", "boudin", "gateau", "tarte", "flan", "salade", "riz", "haricot", "pois", "bouillon", "fricass")):
                    matched_lid = "mq" if (dom == "tatiemaryse.com" and toggle_idx % 3 != 0) else "gp"
                    toggle_idx += 1
            if matched_lid and collector.needs_more(matched_lid):
                fetch_jobs.append(("fr", matched_lid, u))
                seen_u.add(u)
                q_cnt += 1
                if q_cnt >= 110:
                    break
        print(f"  [fr:{dom}] indexed {len(urls)} -> queued {q_cnt}", flush=True)

    # --- 4B. Quebec French (erableduquebec.ca, coupdepouce.com, pratico-pratiques.com, lesrecettesdecaty.com) ---
    for dom, sm_url, max_sub in [
        ("erableduquebec.ca", "https://erableduquebec.ca/sitemap_index.xml", 3),
        ("lesrecettesdecaty.com", "https://www.lesrecettesdecaty.com/sitemap_index.xml", 3),
    ]:
        if not collector.needs_more("ca_quebec") and not collector.needs_more("ca_maritimes"):
            break
        urls = parse_sitemap_urls(session, sm_url, max_sub=max_sub, max_urls=3000)
        q_cnt = 0
        for u in urls:
            if u in seen_u or "/recettes/" not in u.lower() and dom == "erableduquebec.ca":
                continue
            if FR_QUEBEC_RE.search(fold_ascii(u)):
                lid = "ca_maritimes" if re.search(r"(ploye|fricot|rapure|acadi)", u, re.I) else "ca_quebec"
                if collector.needs_more(lid):
                    fetch_jobs.append(("fr", lid, u))
                    seen_u.add(u)
                    q_cnt += 1
                    if q_cnt >= 28:
                        break
        print(f"  [fr:{dom}] indexed {len(urls)} -> queued {q_cnt}", flush=True)

    # --- 4C. Dutch Curacao, Aruba & Suriname ---
    # 1) antilliaans-eten.nl (dedicated Curacao / Aruba in Dutch!)
    ant_urls = parse_sitemap_urls(session, "https://www.antilliaans-eten.nl/sitemap_index.xml", max_sub=3, max_urls=1500, sub_filter=re.compile(r"post-sitemap", re.I))
    ant_q = 0
    for i, u in enumerate(ant_urls):
        if u in seen_u or re.search(r"(cocktail|drank|likeur|smoothie|kookboek|video|nieuws|winactie|webshop|product)", u, re.I):
            continue
        slug = fold_ascii(u)
        if NL_SURINAME_RE.search(slug) and "surinaam" in slug:
            lid = "sr"
        elif NL_ARUBA_RE.search(slug) and ("arub" in slug or i % 2 == 0):
            lid = "aw"
        else:
            lid = "cw" if i % 2 == 1 else "aw"
        if collector.needs_more(lid):
            fetch_jobs.append(("nl", lid, u))
            seen_u.add(u)
            ant_q += 1
            if ant_q >= 140:
                break
    print(f"  [nl:antilliaans-eten.nl] indexed {len(ant_urls)} -> queued {ant_q}", flush=True)

    # 2) Major Dutch recipe sites for Suriname (sr), Curacao (cw), Aruba (aw)
    for dom, sm_url, max_sub, sub_re in [
        ("leukerecepten.nl", "https://www.leukerecepten.nl/sitemap_index.xml", 8, re.compile(r"leu_recipe|post-sitemap", re.I)),
        ("uitpaulineskeuken.nl", "https://uitpaulineskeuken.nl/sitemap_index.xml", 6, re.compile(r"post-sitemap", re.I)),
        ("eefkooktzo.nl", "https://www.eefkooktzo.nl/sitemap_index.xml", 5, re.compile(r"post-sitemap", re.I)),
        ("francescakookt.nl", "https://www.francescakookt.nl/sitemap_index.xml", 5, re.compile(r"post-sitemap", re.I)),
        ("keukenliefde.nl", "https://keukenliefde.nl/sitemap_index.xml", 5, re.compile(r"post-sitemap", re.I)),
        ("brendakookt.nl", "https://brendakookt.nl/sitemap_index.xml", 5, re.compile(r"post-sitemap", re.I)),
        ("lekkerensimpel.com", "https://www.lekkerensimpel.com/sitemap_index.xml", 5, re.compile(r"post-sitemap", re.I)),
        ("kookfans.nl", "https://www.kookfans.nl/sitemap_index.xml", 6, re.compile(r"post-sitemap", re.I)),
        ("24kitchen.nl", "https://www.24kitchen.nl/sitemap.xml", 5, re.compile(r"recept|recipe|sitemap", re.I)),
        ("culy.nl", "https://www.culy.nl/sitemap_index.xml", 5, re.compile(r"post-sitemap", re.I)),
    ]:
        urls = parse_sitemap_urls(session, sm_url, max_sub=max_sub, max_urls=8000, sub_filter=sub_re)
        q_cnt = 0
        for u in urls:
            if u in seen_u or re.search(r"(pompoen|pomodoro|pomegranate|cocktail|smoothie|siroop)", u, re.I):
                continue
            slug = fold_ascii(u.rstrip("/").rsplit("/", 1)[-1])
            lid = None
            if NL_SURINAME_RE.search(slug):
                lid = "sr"
            elif NL_CURACAO_RE.search(slug):
                lid = "cw" if collector.remaining("cw") >= collector.remaining("aw") else "aw"
            elif NL_ARUBA_RE.search(slug):
                lid = "aw"
            if lid and collector.needs_more(lid):
                fetch_jobs.append(("nl", lid, u))
                seen_u.add(u)
                q_cnt += 1
                if q_cnt >= 35:
                    break
        print(f"  [nl:{dom}] indexed {len(urls)} -> queued {q_cnt}", flush=True)

    # --- 4D. Danish Greenland (gl) ---
    for dom, sm_url, max_sub in [
        ("valdemarsro.dk", "https://www.valdemarsro.dk/sitemap_index.xml", 4),
        ("madensverden.dk", "https://madensverden.dk/sitemap_index.xml", 4),
        ("gastromand.dk", "https://gastromand.dk/sitemap_index.xml", 4),
        ("louiogbearnaisen.dk", "https://louiogbearnaisen.dk/sitemap_index.xml", 3),
    ]:
        urls = parse_sitemap_urls(session, sm_url, max_sub=max_sub, max_urls=6000, sub_filter=re.compile(r"post-sitemap|recipe", re.I))
        q_cnt = 0
        for u in urls:
            if u in seen_u:
                continue
            slug = fold_ascii(u.rstrip("/").rsplit("/", 1)[-1])
            if re.search(r"(gronland|suaasat|hellefisk|moskusokse|rensdyr|fjeldorred|snekrabbe|ammassat|sortebaer|kraekkebaer|kvan|gronlandske-rejer|havkat|krabbesalat|rejemad|rejesuppe|fiskesuppe)", slug):
                fetch_jobs.append(("da", "gl", u))
                seen_u.add(u)
                q_cnt += 1
                if q_cnt >= 16:
                    break
        print(f"  [da:{dom}] indexed {len(urls)} -> queued {q_cnt}", flush=True)

    # --- 4E. Anglophone Caribbean, Arctic Canada, Greenland (en), Cajun ---
    EN_SITES = [
        ("caribbeanpot.com", "https://caribbeanpot.com/sitemap_index.xml", 4),
        ("alicaspepperpot.com", "https://www.alicaspepperpot.com/sitemap_index.xml", 3),
        ("jehancancook.com", "https://www.jehancancook.com/sitemap_index.xml", 3),
        ("cookingwithria.com", "https://www.cookingwithria.com/sitemap_index.xml", 3),
        ("africanbites.com", "https://www.africanbites.com/sitemap_index.xml", 4),
        ("savorythoughts.com", "https://www.savorythoughts.com/sitemap_index.xml", 3),
        ("myforkinglife.com", "https://www.myforkinglife.com/sitemap_index.xml", 3),
        ("thatgirlcookshealthy.com", "https://thatgirlcookshealthy.com/sitemap_index.xml", 3),
        ("curiouscuisiniere.com", "https://www.curiouscuisiniere.com/sitemap_index.xml", 4),
        ("internationalcuisine.com", "https://www.internationalcuisine.com/sitemap_index.xml", 3),
        ("tarasmulticulturaltable.com", "https://tarasmulticulturaltable.com/sitemap_index.xml", 4),
        ("acadianatable.com", "https://acadianatable.com/sitemap_index.xml", 3),
        ("realcajunrecipes.com", "https://www.realcajunrecipes.com/sitemap.xml", 3),
        ("canadianliving.com", "https://www.canadianliving.com/sitemap.xml", 4),
    ]
    en_by_leaf: Dict[str, List[str]] = collections.defaultdict(list)
    for dom, sm_url, max_sub in EN_SITES:
        urls = parse_sitemap_urls(session, sm_url, max_sub=max_sub, max_urls=6000, sub_filter=re.compile(r"post-sitemap|recipe|sitemap", re.I))
        m_cnt = 0
        for u in urls:
            if u in seen_u or re.search(r"(cocktail|punch|smoothie|drink|juice|tea|coffee|syrup|frosting|icing|rub-|seasoning-mix|roundup|best-\d+|top-\d+)", u, re.I):
                continue
            slug = fold_ascii(u.rstrip("/").rsplit("/", 1)[-1])
            for lid, pat in EN_AMERICAS_RULES:
                if collector.needs_more(lid) and pat.search(slug):
                    en_by_leaf[lid].append(u)
                    seen_u.add(u)
                    m_cnt += 1
                    break
        print(f"  [en:{dom}] indexed {len(urls)} -> {m_cnt} matched", flush=True)

    for lid, cands in en_by_leaf.items():
        rem = collector.remaining(lid)
        if rem <= 0:
            continue
        for u in cands[: min(len(cands), rem * 2 + 8)]:
            fetch_jobs.append(("en", lid, u))

    print(f"  [Stage 4] Total queued URLs: {len(fetch_jobs)}", flush=True)
    added = 0

    def process_s4(job: Tuple[str, str, str]) -> bool:
        lang, lid, url = job
        if not collector.needs_more(lid):
            return False
        resp = polite_get(session, url, timeout=9.0, min_delay=0.25)
        if not resp:
            return False
        rec = extract_recipe_from_html(resp.text, url)
        if not rec:
            return False
        # For Dutch Greenland / Suriname / Antillean / French Antilles, double check no off-topic leak
        if lang == "nl" and lid == "sr":
            if not NL_SURINAME_RE.search(fold_ascii(f"{rec['name']} {url}")):
                return False
        return collector.add(
            title=rec["name"],
            ingredients=rec["ingredients"],
            blurb=rec["description"],
            leaf_id=lid,
            source_lang=lang,
            source_url=url,
            cook_minutes=rec["cook_minutes"],
            instructions=rec["instructions"],
        )

    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(process_s4, j) for j in fetch_jobs]
        for fut in as_completed(futs):
            try:
                if fut.result():
                    added += 1
            except Exception:
                pass

    print(f"  [Stage 4] Added {added} live FR/NL/DA/EN regional recipes.", flush=True)
    return added


# ---------------------------------------------------------------------------
# 10. Stage 5: Multilingual Wikibooks & Wikipedia Culinary API Gap-Filler
#     (ONLY for ultra-thin Americas leaves still < 12 new recipes)
# ---------------------------------------------------------------------------

LEAF_WIKI_QUERIES: Dict[str, Tuple[str, List[str]]] = {
    "gl": ("da", ["Suaasat", "Grønlandsk mad", "Hellefisk", "Moskusokse", "Ammassat", "Mattak", "Fjeldørred", "Rensdyr", "Kalaallit", "Grønlandske rejer"]),
    "ca_nunavut_arctic": ("en", ["Inuit cuisine", "Arctic char", "Bannock (Indigenous American food)", "Muskox", "Caribou", "Cloudberry", "Muktuk", "Akutaq", "Pemmican", "Labrador tea"]),
    "dm": ("en", ["Dominica cuisine", "Callaloo", "Crab back", "Breadfruit", "Mountain chicken", "Johnnycake", "Saltfish", "Sancocho", "Titiwi", "Dasheen"]),
    "gd": ("en", ["Oil down", "Grenadian cuisine", "Callaloo", "Nutmeg", "Lambie souse", "Saltfish", "Breadfruit", "Bakes", "Cocoa tea", "Roti"]),
    "vc": ("en", ["Cuisine of Saint Vincent and the Grenadines", "Roasted breadfruit", "Arrowroot", "Callaloo", "Ducana", "Tri-tri", "Buljol", "Pelau"]),
    "kn": ("en", ["Cuisine of Saint Kitts and Nevis", "Goat water", "Saltfish", "Johnnycake", "Conch chowder", "Cook-up rice", "Black pudding", "Sugar cake"]),
    "ag": ("en", ["Antigua and Barbuda cuisine", "Fungee", "Pepperpot", "Ducana", "Goat water", "Saltfish", "Conch", "Antiguan black pineapple"]),
    "vi": ("en", ["Cuisine of the United States Virgin Islands", "Kallaloo", "Fungi", "Pâté", "Johnnycake", "Red groat", "Vienna cake", "Conch", "Dumb bread"]),
    "sr": ("nl", ["Surinaamse keuken", "Pom (gerecht)", "Saoto", "Moksi alesi", "Heri heri", "Bakabana", "Bara (gerecht)", "Telo", "Bojo", "Fiadoe", "Pindasoep", "Tjauw min", "Roti (Suriname)"]),
    "aw": ("nl", ["Keshi yena", "Pastechi", "Pan bati", "Stoba", "Funchi", "Ayaka", "Arubaanse keuken", "Keri keri"]),
    "cw": ("nl", ["Antilliaanse keuken", "Keshi yena", "Kabritu stoba", "Karni stoba", "Guiambo", "Funchi", "Tutu (gerecht)", "Kala (gerecht)", "Ayaka", "Sopito", "Bolo pretu", "Sanger yena"]),
    "mq": ("fr", ["Cuisine martiniquaise", "Colombo (plat)", "Poulet boucané", "Féroce d'avocat", "Matoutou", "Accra de morue", "Boudin créole", "Blanc-manger coco", "Pâté en pot", "Trempage", "Macadam (plat)"]),
    "gp": ("fr", ["Cuisine guadeloupéenne", "Bokit", "Colombo (plat)", "Dombrés", "Tourment d'amour", "Blaff de poissons", "Boudin créole", "Bébélé", "Fricassée de chatrou", "Ouassou", "Kassav"]),
    "gf": ("fr", ["Cuisine guyanaise", "Bouillon d'awara", "Pimentade", "Colombo", "Couac", "Blaff", "Fricassée", "Calalou", "Atipa", "Pâté créole"]),
    "ht": ("fr", ["Cuisine haïtienne", "Griot (cuisine)", "Soupe joumou", "Djon djon", "Pikliz", "Tassot", "Légume haïtien", "Pain patate", "Akasan", "Tchaka", "Lambi"]),
    "br_amazonas_manaus": ("pt", ["Culinária do Amazonas", "Tambaqui", "Pirarucu de casaca", "Tacacá", "X-Caboquinho", "Caldeirada", "Jaraqui", "Cupuaçu", "Tucunaré", "Farinha de Uarini", "Bolo de macaxeira", "Tucupi"]),
    "br_pantanal_centro_oeste": ("pt", ["Culinária de Goiás", "Culinária de Mato Grosso", "Arroz com pequi", "Empadão goiano", "Mojica de pintado", "Maria Isabel (prato)", "Galinhada", "Chipa", "Sopa paraguaia", "Caldo de piranha", "Caribéu", "Furrundu", "Pamonha", "Pacu"]),
    "br_sao_paulo": ("pt", ["Culinária de São Paulo", "Virado à paulista", "Cuscuz paulista", "Pastel (culinária)", "Coxinha", "Bauru (sanduíche)", "Bolinho caipira", "Beirute (sanduíche)", "Picadinho", "Pão na chapa", "Bolinho de chuva", "Carne louca"]),
    "br_gaucho_south": ("pt", ["Culinária do Rio Grande do Sul", "Arroz carreteiro", "Barreado", "Churrasco", "Entrevero de pinhão", "Cuca (bolo)", "Sagu (sobremesa)", "Matambre", "Galeto ao primo canto", "Carne de onça", "Xis (sanduíche)", "Chimango"]),
    "ar_tierra_del_fuego": ("es", ["Gastronomía de la Patagonia", "Centolla", "Cordero patagónico", "Merluza negra", "Curanto", "Torta galesa", "Cazuela de mariscos", "Calafate", "Trucha"]),
    "ar_norte_salta": ("es", ["Empanada salteña", "Empanada tucumana", "Locro", "Humita", "Tamal", "Carbonada", "Mazamorra", "Quesillo", "Api", "Patasca", "Chairo"]),
    "co_santander_llanos": ("es", ["Mute santandereano", "Ternera a la llanera", "Carne oreada", "Pepitoria", "Arepa santandereana", "Hormiga culona", "Hayaca", "Pisillo", "Bocadillo veleño", "Tamal santandereano"]),
    "ec_amazon_manabi": ("es", ["Viche", "Corviche", "Tonga (gastronomía)", "Encocado", "Bollo de pescado", "Maito", "Ayampaco", "Cazuela de mariscos", "Sal prieta", "Caldo de manguera"]),
    "ve_andes_llanos": ("es", ["Pisca andina", "Arepa de trigo", "Carne en vara", "Pastelitos andinos", "Chicha andina", "Mute", "Pisillo", "Hervido", "Curruchete"]),
    "ve_zulia_maracaibo": ("es", ["Patacón", "Chivo en coco", "Mojito en coco", "Mandoca", "Bollos pelones", "Tumbarrancho", "Huevos chimbos", "Arepa cabimera", "Tequeyoyo", "Torta de plátano"]),
    "cl_north_valparaiso": ("es", ["Caldillo de congrio", "Machas a la parmesana", "Chorrillana", "Pastel de jaiba", "Calapurca", "Paila marina", "Mariscal (gastronomía)", "Chupe de locos", "Chumbeque", "Picante de conejo"]),
    "pe_amazon_iquitos": ("es", ["Juane", "Tacacho con cecina", "Inchicapi", "Patarashca", "Timbuche", "Sarapatera", "Paiche", "Ensalada de chonta", "Ninajuane", "Ceviche de paiche"]),
    "pe_cusco_andean": ("es", ["Pachamanca", "Chiri Uchu", "Cuy chactado", "Olluquito con charqui", "Kapchi", "Chairo", "Patasca", "Timpu", "Trucha frita", "Choclo con queso", "Sopa de quinua"]),
    "py": ("es", ["Sopa paraguaya", "Chipa", "Chipa guasú", "Vori vori", "Mbejú", "Payaguá mascada", "Kivevé", "Soyo", "Bife koygua", "Pastel mandi'o", "Gastronomía de Paraguay"]),
}


def extract_wiki_ingredients_and_blurb(wikitext: str, extract_txt: str, lang: str) -> Tuple[List[str], str]:
    ings: List[str] = []
    # 1. Look for Infobox main_ingredient / ingredientes / ingrédients / ingrediënten
    m_inf = re.search(
        r"\|\s*(?:main_ingredient|ingredientes?|ingr[eé]dients?|ingredi[eë]nten|ingredienser|principais[_ ]ingredientes|ingredientes[_ ]principales)\s*=\s*(.+?)(?:\n\||\n\}\})",
        wikitext,
        re.I | re.S,
    )
    if m_inf:
        raw = m_inf.group(1)
        raw = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", raw)
        raw = re.sub(r"\{\{[^}]+\}\}", " ", raw)
        raw = re.sub(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>|<br\s*/?>", ",", raw, flags=re.I | re.S)
        raw = re.sub(r"''+", "", raw)
        parts = [strip_html(x).strip(" *•-") for x in re.split(r"[,;\n•*]+", raw)]
        for p in parts:
            if 2 <= len(p) <= 65 and not re.search(r"^(y|e|et|en|og|and|con|com|avec|met|med|de|o|a)$", p, re.I):
                ings.append(p)

    # 2. Look for Wikibooks / Wikipedia Ingredients section bullet list
    if len(ings) < 4:
        m_sec = re.search(
            r"==+\s*(?:Ingredients?|Ingredientes|Ingr[eé]dients?|Ingredi[eë]nten|Ingredienser)\s*==+(.*?)(?:\n==|\Z)",
            wikitext,
            re.I | re.S,
        )
        if m_sec:
            for line in m_sec.group(1).splitlines():
                line = line.strip()
                if line.startswith(("*", "-")):
                    s = re.sub(r"^\*+\s*|\-\s*", "", line)
                    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", s)
                    s = re.sub(r"\{\{[^}]+\}\}", "", s)
                    s = re.sub(r"''+", "", s)
                    s = strip_html(s)
                    if 2 <= len(s) <= 100:
                        ings.append(s)

    # 3. Also check preparation / description sentences for explicit ingredient enumerations ("se prepara con ...", "feito com ...", "préparé avec ...", "bestaat uit ...")
    if len(ings) < 4 and extract_txt:
        m_prep = re.search(
            r"(?:se prepara con|elaborado con|hecho con|hecha con|a base de|lleva|consta de|"
            r"feito com|feita com|preparado com|preparada com|à base de|leva |"
            r"préparé avec|préparée avec|composé de|composée de|à base de|fait avec|"
            r"bestaat uit|gemaakt van|bereid met|ingrediënten zijn|"
            r"laves af|består af|tilberedes med|"
            r"made with|made from|prepared with|consists of|contains)\s+([^.]{15,240})\.",
            extract_txt,
            re.I,
        )
        if m_prep:
            chunk = m_prep.group(1)
            parts = re.split(r",\s*|\s+(?:y|e|et|en|og|and|o|ou|or)\s+", chunk)
            for p in parts:
                p = strip_html(p).strip(" .,;:")
                if 2 <= len(p) <= 55 and len(p.split()) <= 5:
                    ings.append(p)

    # Deduplicate ingredients
    out_ings = clean_local_ingredients(ings)
    blurb = make_clean_blurb(extract_txt[:350], "", "")
    return out_ings, blurb


def fetch_wiki_page(session: requests.Session, lang: str, project: str, title: str) -> Optional[Dict[str, Any]]:
    api = f"https://{lang}.{project}.org/w/api.php"
    params = {
        "action": "query",
        "titles": title,
        "redirects": 1,
        "prop": "revisions|extracts|langlinks|info",
        "rvprop": "content",
        "rvslots": "main",
        "exintro": 1,
        "explaintext": 1,
        "lllang": "en",
        "inprop": "url",
        "format": "json",
    }
    try:
        time.sleep(0.15)
        r = session.get(api, params=params, headers={"User-Agent": WIKI_UA}, timeout=9.0)
        if r.status_code != 200:
            return None
        pages = r.json().get("query", {}).get("pages", {})
        for pid, p in pages.items():
            if int(pid) < 0:
                continue
            revs = p.get("revisions") or []
            wt = ""
            if revs:
                wt = (revs[0].get("slots", {}).get("main", {}).get("*") or revs[0].get("*") or "")
            en_hint = None
            for ll in p.get("langlinks") or []:
                if ll.get("lang") == "en":
                    en_hint = ll.get("*")
                    break
            return {
                "title": p.get("title") or title,
                "url": p.get("fullurl") or f"https://{lang}.{project}.org/wiki/{title.replace(' ', '_')}",
                "wikitext": wt,
                "extract": p.get("extract") or "",
                "en_hint": en_hint,
            }
    except Exception:
        return None
    return None


def search_wikibooks_and_wiki(session: requests.Session, lang: str, project: str, query: str, limit: int = 5) -> List[str]:
    api = f"https://{lang}.{project}.org/w/api.php"
    try:
        time.sleep(0.15)
        r = session.get(
            api,
            params={"action": "query", "list": "search", "srsearch": query, "srlimit": limit, "format": "json"},
            headers={"User-Agent": WIKI_UA},
            timeout=9.0,
        )
        if r.status_code != 200:
            return []
        return [x["title"] for x in r.json().get("query", {}).get("search", [])]
    except Exception:
        return []


def run_stage5_wiki_gap_filler(session: requests.Session, collector: HarvestCollector) -> int:
    print("[Stage 5] Multilingual Wikibooks & Wikipedia gap-filler for thin leaves...", flush=True)
    added = 0

    for lid, (lang, queries) in LEAF_WIKI_QUERIES.items():
        if lid not in collector.leaves:
            continue
        # Only fill leaves that still have < 14 new recipes or < 25 total projected
        projected = collector.leaves[lid]["cur_count"] + collector.per_leaf_added[lid]
        if collector.per_leaf_added[lid] >= 14 and projected >= 32:
            continue

        print(f"  [Wiki:{lang}] gap-filling {lid} (cur={collector.leaves[lid]['cur_count']}, added={collector.per_leaf_added[lid]})", flush=True)

        # 1. Try Wikibooks Cookbook first (full real recipe pages!)
        wb_prefix = {"es": "Artes culinarias/Recetas/", "pt": "Livro de receitas/", "fr": "Livre de cuisine/", "nl": "Kookboek/", "en": "Cookbook:", "da": "Kogebog/"}.get(lang, "")
        for q in queries[:6]:
            if collector.per_leaf_added[lid] >= 18:
                break
            if wb_prefix:
                hits = search_wikibooks_and_wiki(session, lang, "wikibooks", f"{wb_prefix} {q}", limit=3)
                for h in hits:
                    if not h.lower().startswith(wb_prefix.lower().split("/")[0].split(":")[0]):
                        continue
                    page = fetch_wiki_page(session, lang, "wikibooks", h)
                    if not page:
                        continue
                    ings, blurb = extract_wiki_ingredients_and_blurb(page["wikitext"], page["extract"], lang)
                    clean_t = h.split("/")[-1].split(":")[-1].strip()
                    if len(ings) >= 4:
                        if collector.add(
                            title=clean_t,
                            ingredients=ings,
                            blurb=blurb,
                            leaf_id=lid,
                            source_lang=lang,
                            source_url=page["url"],
                            en_title_hint=page["en_hint"],
                        ):
                            added += 1

        # 2. Try local-language Wikipedia articles for iconic dish names (real culinary infoboxes/ingredients)
        for q in queries:
            if collector.per_leaf_added[lid] >= 20:
                break
            if re.search(r"^(Culinária|Gastronomía|Cuisine|Antilliaanse|Surinaamse|Arubaanse|Grønlandsk)", q, re.I):
                continue
            page = fetch_wiki_page(session, lang, "wikipedia", q)
            if not page or not page["wikitext"]:
                # Search wikipedia for exact dish title
                hits = search_wikibooks_and_wiki(session, lang, "wikipedia", q, limit=2)
                if hits:
                    page = fetch_wiki_page(session, lang, "wikipedia", hits[0])
            if not page or not page["wikitext"]:
                continue
            # Ensure article is actually about food/dish (not a city/fish species without recipe)
            wt_low = page["wikitext"][:3000].lower()
            if not any(k in wt_low for k in ("infobox food", "infobox prepared food", "ficha de gastronomía", "ficha de alimento", "info/culinária", "info/alimento", "infobox mets", "infobox gerechten", "infoboks mad", "ingredient", "ingrédient", "ingrediënt", "gastronom", "culinári", "plat ", "gerecht", "plato ", "prato ", "rezept", "ret ", "dish", "soup", "stew")):
                continue
            ings, blurb = extract_wiki_ingredients_and_blurb(page["wikitext"], page["extract"], lang)
            clean_t = re.sub(r"\s*\([^)]*\)\s*$", "", page["title"]).strip()
            if len(ings) >= 4:
                if collector.add(
                    title=clean_t,
                    ingredients=ings,
                    blurb=blurb,
                    leaf_id=lid,
                    source_lang=lang,
                    source_url=page["url"],
                    en_title_hint=page["en_hint"],
                ):
                    added += 1

    print(f"  [Stage 5] Added {added} multilingual Wikibooks/Wikipedia recipes.", flush=True)
    return added


# ---------------------------------------------------------------------------
# 11. Main Entrypoint & Summary Audit
# ---------------------------------------------------------------------------

# Explicit cross-country demonym rerouting so no dish lands in the wrong island/country
EXPLICIT_AMERICAS_REMAP: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b(st\.?\s*lucian?|saint\s+lucia)\b", re.I), "lc"),
    (re.compile(r"\b(trini|trinidad(?:ian)?|tobago)\b", re.I), "tt"),
    (re.compile(r"\b(dominican\s+mangu|mang[uú]|moro\s+de\s+guandules|dominicana|dominicano)\b", re.I), "do"),
    (re.compile(r"\b(salvadore[ñn][ao]s?|pupusas?)\b", re.I), "sv"),
    (re.compile(r"\b(ha[iï]ti(?:an|aan|en|enne)?|pikliz|griot|joumou|djon\s*djon)\b", re.I), "ht"),
    (re.compile(r"\b(jamaican?|ackee)\b", re.I), "jm"),
    (re.compile(r"\b(bajan|barbadian|barbados|cou[- ]?cou)\b", re.I), "bb"),
    (re.compile(r"\b(guyanese|guyana|metemgee)\b", re.I), "gy"),
    (re.compile(r"\b(bahamian|bahamas|guava\s+duff)\b", re.I), "bs"),
    (re.compile(r"\b(belizean|belize|hudut)\b", re.I), "bz"),
    (re.compile(r"\b(bermudian|bermuda)\b", re.I), "bm"),
    (re.compile(r"\b(surinaam|surinamese)\b", re.I), "sr"),
    (re.compile(r"\b(puerto\s+rican|puertorrique[ñn]|boricua|mofongo)\b", re.I), "pr"),
    (re.compile(r"\b(cuban[ao]?|ropa\s+vieja|moros\s+y\s+cristianos)\b", re.I), "cu"),
    (re.compile(r"\b(guadeloup[eé]en|bokit|dombr[eé]s|tourment\s+d['’]amour)\b", re.I), "gp"),
    (re.compile(r"\b(martiniquais|f[eé]roce\s+d['’]avocat|matoutou)\b", re.I), "mq"),
]

# Non-regional generic dishes on Antillean Dutch blogs that shouldn't dilute aw/cw
GENERIC_NL_DROP_RE = re.compile(
    r"\b(candy\s+apples|chocoladewafels|millionaires|rozemarijn|eierkoek|appeltaart|pannenkoek|"
    r"brownie|cheesecake|cupcake|muffin|tiramisu|lasagne|risotto|pasta\s+met|spaghetti|pizza\s+margherita|"
    r"pinda\s+bonbons|rum\s+truffels|chocolade\s+truffels|kerststol|speculaas|pepernoten|oliebollen)\b",
    re.I,
)


def remap_if_explicit_country(title: str, leaf_id: str, leaves: Dict[str, Dict[str, Any]]) -> str:
    for pat, target_lid in EXPLICIT_AMERICAS_REMAP:
        if pat.search(title) and target_lid in leaves:
            return target_lid
    return leaf_id


def run_clean_and_topup(session: requests.Session, leaves: Dict[str, Dict[str, Any]], existing_titles: Set[str]) -> None:
    """Fast polish pass: cleans existing JSONL records in place & tops up thin Brazilian/Arctic leaves."""
    print("[Clean+TopUp] Sanitizing existing records in ml/raw/local_v10_americas.jsonl...", flush=True)
    collector = HarvestCollector(leaves, existing_titles)
    raw_lines = [json.loads(line) for line in OUT_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = 0
    dropped = 0
    for r in raw_lines:
        title = r.get("title") or ""
        lid = remap_if_explicit_country(title, r.get("leaf_id") or "", leaves)
        if r.get("source_lang") == "nl" and lid in ("aw", "cw") and GENERIC_NL_DROP_RE.search(title):
            dropped += 1
            continue
        # Drop Nestlé brand-promo recipes with heavy brand product names
        if r.get("source_site") == "receitasnestle.com.br" and re.search(r"\b(moça|moca|nesquik|nescau|maggi|nutren|ninho|nestl[eé]|vulcão|vulcao|copinho|80 unidades)\b", title, re.I):
            dropped += 1
            continue
        ok = collector.add(
            title=title,
            ingredients=r.get("ingredients") or [],
            blurb=r.get("blurb") or "",
            leaf_id=lid,
            source_lang=r.get("source_lang") or "es",
            source_url=r.get("source_url") or "",
            cook_minutes=r.get("cook_minutes"),
            instructions="",
            en_title_hint=r.get("en_title_hint"),
        )
        if ok:
            kept += 1
        else:
            dropped += 1
    print(f"  Cleaned existing records: kept={kept}, dropped={dropped}", flush=True)

    # Top up Brazilian leaves (especially br_bahia, br_gaucho_south, br_amazonas_manaus, br_sao_paulo, br_pantanal_centro_oeste, br_rio_minas)
    # using clean non-Nestlé Brazilian sites (tudogostoso, comidinhasdochef, nacozinhadahelo, cozinhatecnica, temperando)
    clean_br_sites = [
        ("tudogostoso.com.br", "https://www.tudogostoso.com.br/sitemap.xml", 12, re.compile(r"sitemap-(?:[1-9]|1[0-2])\.xml", re.I)),
        ("comidinhasdochef.com", "https://comidinhasdochef.com/sitemap_index.xml", 8, re.compile(r"post-sitemap", re.I)),
        ("nacozinhadahelo.com.br", "https://nacozinhadahelo.com.br/sitemap_index.xml", 4, re.compile(r"post-sitemap", re.I)),
        ("cozinhatecnica.com", "https://cozinhatecnica.com/sitemap_index.xml", 4, re.compile(r"post-sitemap", re.I)),
    ]
    br_rules = SUBREGION_RULES["br"]
    by_leaf: Dict[str, List[str]] = collections.defaultdict(list)
    for dom, sm_url, max_sub, sub_re in clean_br_sites:
        urls = parse_sitemap_urls(session, sm_url, max_sub=max_sub, max_urls=18000, sub_filter=sub_re)
        for u in urls:
            if u in collector.seen_urls or BAD_PT_URL_RE.search(u):
                continue
            low = u.lower()
            if dom == "tudogostoso.com.br" and "/receita/" not in low:
                continue
            slug = fold_ascii(low.rstrip("/").rsplit("/", 1)[-1].replace("-", " "))
            for lid, pat in br_rules:
                if collector.needs_more(lid) and pat.search(slug):
                    by_leaf[lid].append(u)
                    break

    br_jobs: List[Tuple[str, str]] = []
    for lid in ["br_bahia", "br_gaucho_south", "br_amazonas_manaus", "br_pantanal_centro_oeste", "br_sao_paulo", "br_amazon_para", "br_rio_minas"]:
        rem = collector.remaining(lid)
        if rem <= 0:
            continue
        cands = by_leaf.get(lid, [])
        take = cands[: min(len(cands), rem * 3 + 6)]
        for u in take:
            br_jobs.append((lid, u))
        print(f"  [TopUp BR] {lid:26s}: rem={rem:2d}, fetching {len(take)}", flush=True)

    br_added = 0

    def fetch_br(job: Tuple[str, str]) -> bool:
        target_lid, url = job
        if not collector.needs_more(target_lid):
            return False
        resp = polite_get(session, url, timeout=8.0, min_delay=0.22)
        if not resp:
            return False
        rec = extract_recipe_from_html(resp.text, url)
        if not rec:
            return False
        return collector.add(
            title=rec["name"],
            ingredients=rec["ingredients"],
            blurb=rec["description"],
            leaf_id=target_lid,
            source_lang="pt",
            source_url=url,
            cook_minutes=rec["cook_minutes"],
            instructions=rec["instructions"],
        )

    with ThreadPoolExecutor(max_workers=10) as ex:
        for fut in as_completed([ex.submit(fetch_br, j) for j in br_jobs]):
            try:
                if fut.result():
                    br_added += 1
            except Exception:
                pass
    print(f"  [TopUp BR] Added {br_added} clean Brazilian Portuguese recipes.", flush=True)

    # Top up ca_nunavut_arctic & gl from CanadianLiving + Wikipedia/Wikibooks
    arctic_added = 0
    for lid, (lang, extra_qs) in [
        ("ca_nunavut_arctic", ("en", ["Arctic char", "Caribou stew", "Muskox", "Cloudberry", "Inuit bannock", "Muktuk", "Akutaq", "Bakeapple", "Labrador tea", "Suaasat"])),
        ("br_bahia", ("pt", ["Moqueca baiana", "Acarajé", "Vatapá", "Bobó de camarão", "Caruru", "Xinxim de galinha", "Abará", "Baião de dois", "Bolo de rolo", "Sarapatel", "Buchada de bode"])),
    ]:
        if collector.remaining(lid) <= 0:
            continue
        for q in extra_qs:
            if not collector.needs_more(lid):
                break
            page = fetch_wiki_page(session, lang, "wikipedia", q)
            if not page or not page["wikitext"]:
                continue
            ings, blurb = extract_wiki_ingredients_and_blurb(page["wikitext"], page["extract"], lang)
            clean_t = re.sub(r"\s*\([^)]*\)\s*$", "", page["title"]).strip()
            if len(ings) >= 4:
                if collector.add(
                    title=clean_t,
                    ingredients=ings,
                    blurb=blurb,
                    leaf_id=lid,
                    source_lang=lang,
                    source_url=page["url"],
                    en_title_hint=page["en_hint"],
                ):
                    arctic_added += 1
    # Also fetch Arctic Char / Caribou / Cloudberry / Bannock recipes from canadianliving.com & acadianatable.com
    if collector.remaining("ca_nunavut_arctic") > 0:
        for sm_url in ["https://www.canadianliving.com/sitemap.xml", "https://acadianatable.com/sitemap_index.xml"]:
            urls = parse_sitemap_urls(session, sm_url, max_sub=4, max_urls=6000)
            for u in urls:
                if not collector.needs_more("ca_nunavut_arctic"):
                    break
                if u in collector.seen_urls:
                    continue
                if re.search(r"(arctic[- ]char|bannock|caribou|cloudberry|bakeapple|venison|elk|wild[- ]salmon|whitefish|blueberry[- ]grunt|crowberry)", u, re.I):
                    resp = polite_get(session, u, timeout=8.0, min_delay=0.2)
                    if not resp:
                        continue
                    rec = extract_recipe_from_html(resp.text, u)
                    if rec and collector.add(
                        title=rec["name"],
                        ingredients=rec["ingredients"],
                        blurb=rec["description"],
                        leaf_id="ca_nunavut_arctic",
                        source_lang="en",
                        source_url=u,
                        cook_minutes=rec["cook_minutes"],
                        instructions=rec["instructions"],
                    ):
                        arctic_added += 1
    print(f"  [TopUp Arctic+Wiki] Added {arctic_added} recipes.", flush=True)

    # Write polished JSONL
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for rec in collector.records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    lang_counts = collections.Counter(r["source_lang"] for r in collector.records)
    leaf_counts = collections.Counter(r["leaf_id"] for r in collector.records)
    print("\n================ POLISHED HARVEST SUMMARY ================")
    print(f"Total records: {len(collector.records)}")
    print(f"Leaves covered: {len(leaf_counts)} / {len(leaves)}")
    print(f"Languages: {dict(lang_counts.most_common())}")
    print("\nThin leaves (<25 in atlas) coverage:")
    for lid, info in sorted(leaves.items(), key=lambda kv: (kv[1]["cur_count"], kv[0])):
        if info["cur_count"] < 25:
            print(f"  {lid:28s} cur={info['cur_count']:2d} + new={leaf_counts.get(lid, 0):2d} -> proj={info['cur_count'] + leaf_counts.get(lid, 0):2d} ({info['name']})")
    print("==========================================================\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-and-topup", action="store_true", help="Clean existing JSONL & top up thin leaves")
    args = parser.parse_args()

    t0 = time.time()
    leaves, atlas_counts, existing_titles = load_americas_leaves()
    print(f"Loaded {len(leaves)} Americas leaves ({sum(1 for x in leaves.values() if x['cur_count'] < 25)} thin <25 dishes). Existing atlas titles: {len(existing_titles)}.", flush=True)

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=20, pool_maxsize=20)
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    if args.clean_and_topup and OUT_JSONL.exists():
        run_clean_and_topup(session, leaves, existing_titles)
        return

    collector = HarvestCollector(leaves, existing_titles)

    # Run all 5 stages
    s1 = run_stage1_recetas_abuela(collector)
    s2 = run_stage2_spanish_sites(session, collector)
    s3 = run_stage3_brazilian_pt(session, collector)
    s4 = run_stage4_fr_nl_da_en(session, collector)
    s5 = run_stage5_wiki_gap_filler(session, collector)

    # Write JSONL output
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for rec in collector.records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    elapsed = time.time() - t0
    lang_counts = collections.Counter(r["source_lang"] for r in collector.records)
    site_counts = collections.Counter(r["source_site"] for r in collector.records)
    leaf_counts = collections.Counter(r["leaf_id"] for r in collector.records)

    print("\n================ HARVEST SUMMARY ================")
    print(f"Output: {OUT_JSONL}")
    print(f"Total records: {len(collector.records)} (S1={s1}, S2={s2}, S3={s3}, S4={s4}, S5={s5}) in {elapsed:.1f}s")
    print(f"Leaves covered: {len(leaf_counts)} / {len(leaves)}")
    print(f"Languages: {dict(lang_counts.most_common())}")
    print(f"Top 15 sites: {site_counts.most_common(15)}")
    print("\nThin leaves (<25 in atlas) coverage:")
    for lid, info in sorted(leaves.items(), key=lambda kv: (kv[1]["cur_count"], kv[0])):
        if info["cur_count"] < 25:
            print(f"  {lid:28s} cur={info['cur_count']:2d} + new={leaf_counts.get(lid, 0):2d} -> proj={info['cur_count'] + leaf_counts.get(lid, 0):2d} ({info['name']})")
    print("=================================================\n", flush=True)


if __name__ == "__main__":
    main()
