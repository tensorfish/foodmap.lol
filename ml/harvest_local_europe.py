"""
foodmap.lol V10 — Local-Language European Hyperregional Recipe Harvester
Strictly owns:
  - ml/harvest_local_europe.py
  - ml/raw/local_v10_europe.jsonl

4-Stage Polite Multi-Source Architecture (100% live-fetched real recipes in local languages):
  Stage 1: Direct Native-Language Search Portals (JSON-LD & clean HTML microdata)
           - gutekueche.ch (de), marmiton.org (fr), giallozafferano.it (it),
             toprecepty.cz (cs), varecha.pravda.sk (sk), nosalty.hu (hu),
             recepti.gotvach.bg (bg), coolinarika.com (hr/sr/bs/me)
  Stage 2: Native Regional Kitchen Category Crawls
           - povarenok.ru (ru — Bashkir, Belarusian, Buryat, Kalmyk, Komi, Tatar,
             Ural, Caucasus, Moldovan, Baltic, Georgian, Armenian, Azeri, Ukrainian, Russian)
           - iamcook.ru (ru — Belarus, Ossetia, Tatarstan, Moldova, Caucasus, Azerbaijan, Baltics)
           - kulinaria.ge (ka — Georgian regional recipes)
  Stage 3: High-Yield Local-Language XML Sitemap Crawlers (25+ live-verified sites)
           - aniagotuje.pl (pl), klopotenko.com (uk), receptes.cat (ca), errezetak.eus (eu),
             recetasderechupete.com (es), teleculinaria.pt (pt), gaumenfreundin.de (de),
             emmikochteinfach.de (de), ichkoche.at (de), kachen.lu (fr/de),
             hervecuisine.com (fr), undejeunerdesoleil.com (fr), lauralaurentiu.ro (ro),
             jamilacuisine.ro (ro), kulinarno-joana.com (bg), argiro.gr (el),
             madameginger.com (el), bosanskikuhar.ba (bs), domacirecepti.net (sr),
             sezahrana.mk (mk), recetagatimi.com (sq), jernejkitchen.com (sl),
             koket.se (sv), matprat.no (no), valdemarsro.dk (da), valio.fi (fi),
             kotikokki.net (fi), vinotek.is (is), leukerecepten.nl (nl),
             dagelijksekost.vrt.be (nl), njam.tv (nl), beatosvirtuve.lt (lt),
             cetrassezonas.lv (lv), evdar.az (az), xohanoc.am (hy), bbc.co.uk/food (en)
  Stage 4: Native-Language Wikibooks Cookbooks + Local-Language Wikipedia MediaWiki API
           (with interwiki English `en_title_hint` via `langlinks`, prioritizing thin leaves!)

Output JSONL schema (one recipe per line):
  {
    "title": "<original local-language title>",
    "en_title_hint": "<optional English name if known from interwiki/page>",
    "ingredients": ["<original local-language ingredient strings>"],
    "blurb": "<short local-language description>",
    "leaf_id": "<valid leaf id from WORLD_HIERARCHY_V9.json>",
    "country_id": "<iso2>",
    "source_lang": "<BCP-47 lang code>",
    "source_url": "<url>",
    "source_site": "<domain>",
    "cook_minutes": <int or null>,
    "techniques": ["<optional>"],
    "format": "<optional>",
    "vegetarian": <bool or null>
  }
"""

from __future__ import annotations

import argparse
import collections
import gzip
import html
import json
import re
import sys
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote, quote_plus, unquote, urljoin, urlparse

import requests

ML_DIR = Path(__file__).resolve().parent
REPO_DIR = ML_DIR.parent
HIER_PATH = ML_DIR / "WORLD_HIERARCHY_V9.json"
ATLAS_PATH = REPO_DIR / "app" / "public" / "model" / "atlas.json"
OUT_JSONL = ML_DIR / "raw" / "local_v10_europe.jsonl"

UA = "Mozilla/5.0 (compatible; FoodmapLolHarvester/10.0; +open-culinary-research)"
WIKI_UA = "FoodmapLolHarvester/10.0 (https://foodmap.lol; open-culinary-research) python-requests"
HEADERS = {
    "User-Agent": UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "*",
}

# ---------------------------------------------------------------------------
# 1. Polite Per-Host Rate Limiter & Circuit Breaker
# ---------------------------------------------------------------------------

class PoliteFetcher:
    def __init__(self, min_delay: float = 0.25, timeout: float = 6.5):
        self.min_delay = min_delay
        self.timeout = timeout
        self._lock = threading.Lock()
        self._host_sems: Dict[str, threading.Semaphore] = {}
        self._host_time_locks: Dict[str, threading.Lock] = {}
        self._host_last: Dict[str, float] = {}
        self._host_blocks: Dict[str, int] = collections.Counter()
        self._dead_hosts: Set[str] = set()
        self._local = threading.local()

    def _session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = requests.Session()
            s.headers.update(HEADERS)
            self._local.session = s
        return s

    def _get_host_sync(self, host: str) -> Tuple[threading.Semaphore, threading.Lock]:
        with self._lock:
            sem = self._host_sems.get(host)
            if sem is None:
                sem = threading.Semaphore(2)
                self._host_sems[host] = sem
            tlk = self._host_time_locks.get(host)
            if tlk is None:
                tlk = threading.Lock()
                self._host_time_locks[host] = tlk
            return sem, tlk

    def is_dead(self, host: str) -> bool:
        return host in self._dead_hosts

    def get(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Optional[requests.Response]:
        host = urlparse(url).netloc.lower()
        if not host or self.is_dead(host):
            return None
        sem, tlk = self._get_host_sync(host)
        with sem:
            if self.is_dead(host):
                return None
            with tlk:
                now = time.monotonic()
                last = self._host_last.get(host, 0.0)
                wait = self.min_delay - (now - last)
                if wait > 0:
                    time.sleep(wait)
                self._host_last[host] = time.monotonic()
            try:
                resp = self._session().get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=timeout or self.timeout,
                    allow_redirects=True,
                )
            except Exception:
                return None
        if resp.status_code in (401, 403, 429, 503):
            with self._lock:
                self._host_blocks[host] += 1
                if self._host_blocks[host] >= 4:
                    self._dead_hosts.add(host)
            return None
        if resp.status_code != 200:
            return None
        # Never bypass CAPTCHA / Cloudflare / bot challenge
        head = resp.text[:4000].lower()
        if any(
            sig in head
            for sig in (
                "cf-turnstile",
                "g-recaptcha",
                "hcaptcha",
                "checking your browser",
                "verify you are human",
                "just a moment...",
                "access denied",
            )
        ):
            with self._lock:
                self._dead_hosts.add(host)
            return None
        return resp

    def get_xml(self, url: str) -> str:
        resp = self.get(url, timeout=12.0)
        if not resp:
            return ""
        if url.endswith(".gz") or resp.content[:2] == b"\x1f\x8b":
            try:
                return gzip.decompress(resp.content).decode("utf-8", errors="ignore")
            except Exception:
                return ""
        return resp.text


# ---------------------------------------------------------------------------
# 2. Multilingual Cleaning, Extraction & Authenticity Guardrails
# ---------------------------------------------------------------------------

JSONLD_RE = re.compile(
    r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
    re.I | re.S,
)
ISO_DUR_RE = re.compile(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?", re.I)
LI_RE = re.compile(r"<li[^>]*>(.*?)</li>", re.I | re.S)
H1_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.I | re.S)
META_DESC_RE = re.compile(
    r'<meta[^>]+(?:name=["\']description["\']|property=["\']og:description["\'])[^>]+content=["\']([^"\']{15,500})["\']',
    re.I,
)
META_DESC_REV_RE = re.compile(
    r'<meta[^>]+content=["\']([^"\']{15,500})["\'][^>]+(?:name=["\']description["\']|property=["\']og:description["\'])',
    re.I,
)
HTML_LANG_RE = re.compile(r'<html[^>]+lang=["\']([a-zA-Z]{2,3})(?:[-_][a-zA-Z0-9]+)?["\']', re.I)
ITEMPROP_ING_RE = re.compile(
    r'<(?:li|p|span|div|tr)[^>]*itemprop=["\'](?:recipeIngredient|ingredients)["\'][^>]*>(.*?)</(?:li|p|span|div|tr)>',
    re.I | re.S,
)
WPRM_ING_RE = re.compile(r'<li[^>]*class="[^"]*wprm-recipe-ingredient[^"]*"[^>]*>(.*?)</li>', re.I | re.S)
TASTY_ING_RE = re.compile(r'<div[^>]*class="[^"]*tasty-recipes-ingredients[^"]*"[^>]*>(.*?)</div>', re.I | re.S)
POVARENOK_ING_RE = re.compile(r'<li[^>]*itemprop=["\']recipeIngredient["\'][^>]*>(.*?)</li>', re.I | re.S)
RUSSIANFOOD_ING_TR_RE = re.compile(r'<tr[^>]*class="[^"]*ingr_tr[^"]*"[^>]*>(.*?)</tr>', re.I | re.S)
RUSSIANFOOD_ING_TBL_RE = re.compile(r'<table[^>]*class="[^"]*ingr[^"]*"[^>]*>(.*?)</table>', re.I | re.S)
TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.I | re.S)
MULTILINGUAL_ING_HEAD_RE = re.compile(
    r"<(?:h[2-5]|p|div|strong|b)[^>]*>(?:<[^>]+>|\s)*"
    r"(?:ingredients?|zutaten|ingr[eé]dients?|ingredienti|ingredientes|sk[łl]adniki|"
    r"ингредиенты|інгредієнти|состав|sastojci|состојки|p[ëe]rb[ëe]r[ëe]sit|t[əe]rkibi|"
    r"բաղադրիչներ|ინგრედიენტები|sast[āa]vda[ļl]as|ingredientai|koostisosad|ainekset|"
    r"ingredienser|ingredi[ëe]nten|suroviny|hozz[áa]val[óo]k|ingrediente|продукти|"
    r"υλικ[άα]|osagaiak|ingredienser|hr[áa]efni)"
    r"[^<]{0,40}(?:<[^>]+>|\s)*</(?:h[2-5]|p|div|strong|b)>.*?(?:<ul[^>]*>(.*?)</ul>)",
    re.I | re.S,
)

# Non-food / roundup / spice-mix / frosting / drink rejection across European languages
BAD_TITLE_RE = re.compile(
    r"\b("
    r"frosting|icing|buttercream|fondant|spice mix|seasoning blend|dry rub|"
    r"salad dressing|vinaigrette|simple syrup|smoothie|milkshake|cocktail|margarita|martini|sangria|"
    r"lemonade|dog treats|baby food|how to store|meal prep|roundup|collection|"
    r"top \d+|best \d+|\d+ best|\d+ recipes|\d+ rezepte|\d+ recettes|\d+ ricette|\d+ recetas|\d+ рецептов|"
    r"рецепты с фото|подборка|лучших рецептов|меню на|заготовки на зиму|"
    r"приправа|смесь специй|глазурь|крем для торта|маринад для|коктейль|смузи|лимонад|"
    r"gewürzmischung|glasur|zuckerguss|zuckerglasur|marinade|salatdressing|"
    r"glaçage|mélange d'épices|sirop de|boisson|"
    r"glassa|sciroppo|bevanda|condimento|"
    r"glaseado|mezcla de especias|batido|bebida|"
    r"mieszanka przypraw|lukier|polewa|koktajl|napój|"
    r"fűszerkeverék|máz|koktél|turmix|"
    r"kořenící směs|poleva|koktejl|"
    r"amestec de condimente|glazură|băutură"
    r")\b",
    re.I,
)
BAD_URL_RE = re.compile(
    r"/(about|contact|privacy|terms|disclaimer|author|search|shop|store|tag|category|kategorie|"
    r"categorie|categoria|kategoria|video|podcast|newsletter|login|register|cart|checkout|"
    r"roundup|collection|best-\d+|top-\d+|how-to-|guide|travel|news|blog/|tips|savjeti|"
    r"namirnice|saveti|zdravlje|dieta|keto-|vegan-guide|domashni-sredstva|saxta-)",
    re.I,
)

ING_HEADER_RE = re.compile(
    r"^(for the |for |für |pour |per |para |do |для |на |за |za |për |üçün |"
    r"garnish|topping|sauce|marinade|filling|dough|crust|glaze|serving|optional|"
    r"ingredients|zutaten|ingrédients|ingredienti|ingredientes|składniki|ингредиенты|інгредієнти|"
    r"соус|тесто|начинка|для теста|для начинки|для соуса|для подачи|украшение|"
    r"teig|füllung|belag|garnitur|pâte|garniture|impasto|ripieno|masa|relleno|ciasto|farsz)\b.*:?$",
    re.I,
)

HALAL_LEAVES = {"az", "ru_tatarstan_volga", "ru_bashkortostan", "ua_crimea_tatar", "ru_caucasus_black_sea"}
PORK_MULTILINGUAL_RE = re.compile(
    r"\b(pork|bacon|ham|prosciutto|pancetta|lard|chorizo|salami|speck|lardon|guanciale|"
    r"свинин\w*|свино\w*|бекон\w*|ветчин\w*|сало\b|грудинк\w* свин\w*|шпик\w*|копчен\w* ребр\w*|"
    r"donuz|domuz|schwein\w*|porc|jambon|maiale|cerdo|wieprzow\w*)\b",
    re.I,
)

MEAT_RE = re.compile(
    r"\b(beef|pork|chicken|lamb|mutton|veal|duck|goose|turkey|rabbit|venison|boar|sausage|bacon|ham|fish|salmon|cod|trout|herring|tuna|shrimp|prawn|crab|lobster|mussel|clam|squid|octopus|anchovy|sardine|eel|carp|meat|liver|tripe|bone broth|chicken stock|beef stock|"
    r"rind\w*|schwein\w*|hähnchen|huhn|hühner|lamm|kalb|ente|gans|pute|kaninchen|hirsch|reh|wildschwein|wurst|speck|schinken|fisch|lachs|kabeljau|forelle|hering|garnele|krabbe|muschel|fleisch|"
    r"bœuf|boeuf|porc|poulet|agneau|veau|canard|oie|dinde|lapin|sanglier|saucisse|lard|jambon|poisson|saumon|morue|cabillaud|truite|hareng|crevette|moule|viande|volaille|charcuterie|"
    r"manzo|maiale|pollo|agnello|vitello|anatra|coniglio|cinghiale|salsiccia|pancetta|prosciutto|guanciale|pesce|salmone|baccalà|merluzzo|trota|tonno|gamber\w*|cozze|vongole|polpo|acciug\w*|sarde|carne|"
    r"ternera|cerdo|pollo|cordero|pato|conejo|chorizo|jamón|morcilla|salchicha|pescado|bacalao|merluza|salmón|atún|gambas|langostinos|mejillones|pulpo|calamar|carne|"
    r"wołowin\w*|wieprzow\w*|kurczak\w*|jagnięcin\w*|cielęcin\w*|kaczk\w*|kiełbas\w*|boczek|szynk\w*|ryb\w*|śledź|śledzi\w*|łosoś|dorsz|karp|mięs\w*|"
    r"говядин\w*|свинин\w*|куриц\w*|курин\w*|баранин\w*|телятин\w*|утк\w*|гус\w*|индейк\w*|кролик\w*|оленин\w*|конин\w*|колбас\w*|бекон|ветчин\w*|сало|рыб\w*|лосос\w*|семг\w*|треск\w*|сельд\w*|сельди|щук\w*|осетр\w*|краб\w*|креветк\w*|кальмар\w*|мяс\w*|фарш\w*|"
    r"яловичин\w*|свинин\w*|курк\w*|куряч\w*|баранин\w*|ковбас\w*|риб\w*|оселед\w*|м'яс\w*|"
    r"hovězí|vepřov\w*|kuřecí|jehněčí|klobás\w*|slanina|šunka|ryb\w*|maso|"
    r"marha|sertés|csirke|bárány|kolbász|szalonna|sonka|hal\b|hús|"
    r"vită|porc|pui|miel|cârnați|slănină|șuncă|pește|carne|"
    r"телешк\w*|свинск\w*|пилешк\w*|агнешк\w*|риб\w*|мес\w*|кайма|"
    r"μοσχάρ\w*|χοιριν\w*|κοτόπουλ\w*|αρνί\w*|ψάρι\w*|γαρίδ\w*|κρέας|κιμά|"
    r"govedin\w*|svinjetin\w*|piletin\w*|janjetin\w*|jagnjetin\w*|teletin\w*|kobasic\w*|slanina|pršut|rib\w*|meso|"
    r"nötkött|fläsk|kyckling|lamm|kalv|renkött|korv|lax|torsk|sill|räkor|kräftor|kött|fisk|"
    r"oksekød|svinekød|kylling|lam|kalv|flæsk|pølse|laks|torsk|sild|rejer|kød|fisk|"
    r"storfe|svin|kylling|lam|reinsdyr|pølse|laks|torsk|sild|reker|kjøtt|fisk|"
    r"naudanliha|sianliha|kana|broileri|lammas|poro|makkara|lohi|silakka|kala|liha|"
    r"rundvlees|varkensvlees|kip|lam|kalf|worst|spek|ham|zalm|kabeljauw|haring|mosselen|garnalen|vis|vlees|"
    r"ət\b|mal əti|quzu|toyuq|balıq|ქათმ\w*|საქონლის|ღორის|ცხვრის|თევზ\w*|ხორც\w*|միս|հավ|ձուկ)\b",
    re.I,
)


def strip_tags(s: str) -> str:
    txt = re.sub(r"<script[^>]*>.*?</script>", " ", s or "", flags=re.I | re.S)
    txt = re.sub(r"<style[^>]*>.*?</style>", " ", txt, flags=re.I | re.S)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    txt = re.sub(r"[\u200b-\u200f\ufeff\r\n\t]+", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def fold_ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode("ascii").lower()


def norm_key(s: str) -> str:
    # Keep unicode letters/digits for accurate non-Latin dedup too
    cleaned = re.sub(r"[^\w]+", "", (s or "").lower(), flags=re.U)
    return cleaned


def clean_local_title(raw: str) -> Optional[str]:
    if not raw:
        return None
    t = strip_tags(str(raw))
    # Remove hashtags, emojis
    t = re.sub(r"#\S+", "", t)
    t = re.sub(r"[\U00010000-\U0010FFFF\u2600-\u27BF]+", "", t)
    # Strip trailing site names after pipe or separator
    t = re.split(
        r"\s+[|»«]\s+|\s+[-–—]\s+(?:Rezept|Recette|Ricetta|Receta|Przepis|Рецепт|Рецепты|Recept|Recepty|Opskrift|Oppskrift|Resepti|Receptas|Receptes|Retsept|Συνταγή|Rețetă|Рецепта|GuteKueche|Marmiton|GialloZafferano|Nosalty|TopRecepty|Varecha|Gotvach|Coolinarika|Povarenok|AniaGotuje|BBC Food|Wikipedia|Wikibooks)",
        t,
        maxsplit=1,
        flags=re.I,
    )[0].strip()
    # Strip common "Recipe for / Rezept für / Recette de / Рецепт ..." prefixes
    t = re.sub(
        r"^(?:rezept(?:\s+für)?|recette(?:\s+de|\s+du|\s+des|\s+d')?|ricetta(?:\s+del|\s+della|\s+di)?|"
        r"receta(?:\s+de)?|receita(?:\s+de)?|przepis(?:\s+na)?|рецепт(?:\s+приготовления)?|"
        r"рецепт\s+страви|recept(?:\s+na|\s+za)?|opskrift(?:\s+på)?|oppskrift(?:\s+på)?|"
        r"rețetă(?:\s+de)?|συνταγή(?:\s+για)?|how to make|recipe for)\s*[:\-–—]?\s+",
        "",
        t,
        flags=re.I,
    ).strip()
    # Strip trailing "(Rezept)", "(fotorecept)", "(videorecept)", "- рецепт с фото"
    t = re.sub(
        r"\s*(?:\((?:foto|video)?recept\)|-\s*рецепт.*|\(\s*рецепт\s*\)|-\s*rezept\b.*|\(\s*rezept\s*\)|"
        r"-\s*ricetta\b.*|-\s*recette\b.*|-\s*receta\b.*|-\s*przepis\b.*)\s*$",
        "",
        t,
        flags=re.I,
    ).strip()
    t = re.sub(r"\s*[:!?.]+$", "", t).strip()
    t = re.sub(r"\s+", " ", t).strip()

    if len(t) < 3 or len(t) > 95:
        return None
    if re.match(r"^\d+\s+", t):
        return None
    if BAD_TITLE_RE.search(t):
        return None
    # Reject Wikipedia/Wikibooks meta pages
    if any(
        bad in t.lower()
        for bad in (
            "категория:",
            "список ",
            "источники",
            "кухня ",
            "gastronomie",
            "cuisine de",
            "küche",
            "cucina ",
            "list of",
            "category:",
            "template:",
        )
    ):
        return None
    return t


def clean_local_ingredients(raw_ings: List[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for item in raw_ings:
        s = strip_tags(str(item))
        s = re.sub(r"^[\-\*•▪▫◦–—·]+\s*", "", s).strip()
        s = re.sub(r"\s+", " ", s)
        if not s or len(s) < 2 or len(s) > 150:
            continue
        if s.endswith(":") or ING_HEADER_RE.match(s):
            continue
        # Reject pure URLs or boilerplate
        if "http://" in s or "https://" in s or "www." in s:
            continue
        k = s.lower()
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out[:32]


def clean_blurb(raw: str, title: str = "") -> str:
    s = strip_tags(raw or "")
    s = re.sub(r"https?://\S+", "", s)
    s = s.replace("—", ", ").replace("–", "-")
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > 260:
        # Cut cleanly at sentence boundary if possible
        cut = s[:250]
        m = re.search(r"^(.{70,245}[.!?])\s", cut)
        s = m.group(1) if m else (cut.rsplit(" ", 1)[0] + ".")
    return s


def parse_iso_minutes(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        v = int(val)
        return v if 3 <= v <= 480 else None
    s = str(val).strip()
    if s.isdigit():
        v = int(s)
        return v if 3 <= v <= 480 else None
    m = ISO_DUR_RE.search(s)
    if not m:
        return None
    total = int(m.group(1) or 0) * 1440 + int(m.group(2) or 0) * 60 + int(m.group(3) or 0)
    return total if 3 <= total <= 480 else None


def infer_techniques_and_format(title: str, blurb: str, ings: List[str]) -> Tuple[List[str], str, bool]:
    blob = f"{title} {blurb}".lower()
    techs: List[str] = []
    if re.search(r"bak|oven|roast|ofen|backen|braten|four|rôti|forno|horno|forn|piecz|печ|запек|духовк|pečen|süt|cuptor|φούρν|ugn|ovn|uuni", blob):
        techs.append("baked")
    if re.search(r"grill|char|bbq|skew|kebab|shashlik|mtsvadi|khorovats|rostilj|roštilj|gril|мангал|шашлык|жарен.*угл|από.*κάρβουν", blob):
        techs.append("grilled")
    if re.search(r"fry|fried|fritt|pan|skillet|pfann|poêl|frit|frittat|smaż|жар|сковород|prž|stekt|paist", blob):
        techs.append("pan-fried")
    if re.search(r"stew|brais|simmer|ragout|ragù|goulash|gulyás|pörkölt|schmor|mijot|estofad|guisad|gulasz|туш|рагу|томл|tocan", blob):
        techs.append("braised")
    if re.search(r"boil|poach|steam|soup|broth|suppe|soupe|zuppa|sopa|zupa|суп|уха|борщ|щи|вар|пар|чорба|ciorb|σούπ|soppa|keitto", blob):
        techs.append("simmered")
    if re.search(r"ferment|pickl|cure|smoke|räucher|fumé|affumic|ahumad|wędz|копч|кваш|марин|солен|røkt|gravad|ræst", blob):
        techs.append("cured")
    if not techs:
        techs.append("simmered")

    fmt = "main"
    if re.search(r"soup|broth|chowder|suppe|soupe|velouté|potage|zuppa|minestr|sopa|caldo|zupa|barszcz|żurek|kwaśnica|суп|уха|борщ|щи|солянк|окрошк|рассольник|юшка|polévka|leves|ciorb|zeamă|чорба|σούπ|soppa|keitto|súpa|zupa|sriuba", blob):
        fmt = "soup"
    elif re.search(r"salad|salat|salade|insalata|ensalada|sałatk|салат|salát|salată|σαλάτ|sallad|salaatti", blob):
        fmt = "salad"
    elif re.search(r"cake|tart|pie|pastry|cookie|biscuit|strudel|pudding|dessert|sweet|torte|kuchen|nockerl|gâteau|tarte|crème|torta|dolce|cannoli|tiramis|pastel|postre|ciasto|sernik|pączk|торт|пирог сладк|пряник|сырник|пастил|чак-чак|koláč|sütemény|plăcintă|cozonac|баница|γλυκ|tårta|kaka|kake|kage|kakku|taart", blob):
        fmt = "pastry"
    elif re.search(r"bread|bun|roll|flatbread|focaccia|brioche|brot|pain|pane|pan\b|chleb|хлеб|пирог|пирожк|хачапури|кубдари|хычин|чуду|эчпочмак|бэлиш|блин|оладь|драник|калiтк|шаньг|лепешк|құймақ|qutab|leib|brød|bröd|leipä|brauð", blob):
        fmt = "bread"
    elif re.search(r"dumpling|pierogi|pelmeni|vareniki|varenyky|khinkali|manti|buuzy|pozy|berigi|knödel|knöpfle|spätzle|maultaschen|žlikrofi|štruklji|kolduny|kartacze|cepelinai|halušky|пельмен|вареник|хинкал|буузы|позы|посикунчик|манты|дюшбар|колдун|кнедл", blob):
        fmt = "dumpling"
    elif re.search(r"pasta|noodle|spaghetti|tagliatelle|risotto|polenta|gnocchi|ravioli|lasagn|orecchiette|trofie|pizzoccheri|culurgiones|fregola|лапш|кукси|плов|plov|paella|arroz", blob):
        fmt = "grain_pasta"
    elif re.search(r"stew|goulash|ragout|cassoulet|pot-au-feu|cozido|fabada|cocido|bigos|sarma|dolma|pörkölt|paprikash|gulasz|рагу|азу|жаркое|мачанка|бешбармак|хашлама|чахохбили|лобио|бограч|тавче|гуляш|kalops|fårikål|stamppot", blob):
        fmt = "stew"

    full_text = f"{title} " + " ".join(ings)
    is_veg = not bool(MEAT_RE.search(full_text))
    return techs[:3], fmt, is_veg


def find_recipe_jsonld(obj: Any) -> Optional[Dict[str, Any]]:
    if isinstance(obj, dict):
        t = obj.get("@type")
        if t == "Recipe" or (isinstance(t, list) and "Recipe" in t):
            return obj
        if "@graph" in obj:
            res = find_recipe_jsonld(obj["@graph"])
            if res:
                return res
        for v in obj.values():
            if isinstance(v, (dict, list)):
                res = find_recipe_jsonld(v)
                if res:
                    return res
    elif isinstance(obj, list):
        for item in obj:
            res = find_recipe_jsonld(item)
            if res:
                return res
    return None


def extract_recipe_from_html(
    page_html: str,
    url: str,
    default_lang: str,
) -> Optional[Dict[str, Any]]:
    # 1. Try JSON-LD Recipe first
    rec_ld = None
    for m in JSONLD_RE.finditer(page_html):
        raw = m.group(1).strip()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except Exception:
            try:
                data = json.loads(re.sub(r"[\x00-\x1f]+", " ", raw))
            except Exception:
                continue
        found = find_recipe_jsonld(data)
        if found:
            rec_ld = found
            break

    title = ""
    raw_ings: List[str] = []
    blurb = ""
    cook_minutes: Optional[int] = None

    if rec_ld:
        title = str(rec_ld.get("name") or "")
        ing_field = rec_ld.get("recipeIngredient") or rec_ld.get("ingredients") or []
        if isinstance(ing_field, str):
            raw_ings = [x for x in re.split(r"[\n;•]+", ing_field) if x.strip()]
        elif isinstance(ing_field, list):
            raw_ings = [str(x) for x in ing_field]
        blurb = str(rec_ld.get("description") or "")
        cook_minutes = (
            parse_iso_minutes(rec_ld.get("totalTime"))
            or parse_iso_minutes(rec_ld.get("cookTime"))
            or parse_iso_minutes(rec_ld.get("prepTime"))
        )

    # 2. Fallback / supplement for sites using microdata (povarenok.ru, etc.), russianfood.com tables, or WP plugins
    if len(raw_ings) < 3:
        m_ip = ITEMPROP_ING_RE.findall(page_html)
        if len(m_ip) >= 3:
            raw_ings = m_ip
        else:
            m_rf = RUSSIANFOOD_ING_TR_RE.findall(page_html)
            if len(m_rf) >= 3:
                raw_ings = [x for x in m_rf if "Продукты" not in x and "Ингредиенты" not in x]
            else:
                m_rft = RUSSIANFOOD_ING_TBL_RE.search(page_html)
                if m_rft:
                    raw_ings = [x for x in TR_RE.findall(m_rft.group(1)) if "Продукты" not in x and "Ингредиенты" not in x]
                else:
                    m_wp = WPRM_ING_RE.findall(page_html)
                    if len(m_wp) >= 3:
                        raw_ings = m_wp
                    else:
                        m_ts = TASTY_ING_RE.search(page_html)
                        if m_ts:
                            raw_ings = LI_RE.findall(m_ts.group(1))
                        else:
                            m_hd = MULTILINGUAL_ING_HEAD_RE.search(page_html)
                            if m_hd:
                                raw_ings = LI_RE.findall(m_hd.group(1))

    if not title:
        m_h1 = H1_RE.search(page_html)
        if m_h1:
            title = strip_tags(m_h1.group(1))

    if not blurb:
        m_d = META_DESC_RE.search(page_html) or META_DESC_REV_RE.search(page_html)
        if m_d:
            blurb = m_d.group(1)

    clean_t = clean_local_title(title)
    if not clean_t:
        return None
    ings = clean_local_ingredients(raw_ings)
    if len(ings) < 3:
        return None

    blurb_clean = clean_blurb(blurb, clean_t)
    if not blurb_clean or len(blurb_clean) < 12:
        # Build minimal factual local-language summary from the fetched ingredients
        blurb_clean = f"{clean_t}: " + ", ".join(ings[:5]) + "."

    # Detect lang from <html lang="..."> if sensible, else default_lang
    lang = default_lang
    m_lang = HTML_LANG_RE.search(page_html[:1500])
    if m_lang:
        detected = m_lang.group(1).lower()
        if detected in (
            "fr", "it", "es", "ca", "eu", "gl", "pt", "de", "nl", "sv", "no", "nb", "nn",
            "da", "fi", "is", "fo", "pl", "cs", "sk", "hu", "ro", "bg", "el", "hr", "sr",
            "bs", "sl", "mk", "sq", "lt", "lv", "et", "uk", "ru", "be", "ka", "hy", "az",
            "lb", "mt", "en",
        ):
            if detected in ("nb", "nn"):
                detected = "no"
            # Trust default_lang if site declares 'en' on a non-English local site
            if detected != "en" or default_lang == "en":
                lang = detected

    techs, fmt, is_veg = infer_techniques_and_format(clean_t, blurb_clean, ings)
    domain = urlparse(url).netloc.lower().removeprefix("www.")

    return {
        "title": clean_t,
        "en_title_hint": "",
        "ingredients": ings,
        "blurb": blurb_clean,
        "source_lang": lang,
        "source_url": url,
        "source_site": domain,
        "cook_minutes": cook_minutes,
        "techniques": techs,
        "format": fmt,
        "vegetarian": is_veg,
    }


# ---------------------------------------------------------------------------
# 3. European Hierarchy Loader & Leaf-Targeted Native Search Queries
# ---------------------------------------------------------------------------

def load_europe_leaves() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int]]:
    with open(HIER_PATH, encoding="utf-8") as f:
        hier = json.load(f)
    k_counts: Dict[str, int] = {}
    if ATLAS_PATH.exists():
        with open(ATLAS_PATH, encoding="utf-8") as f:
            atlas = json.load(f)
        k_counts = {k["id"]: int(k.get("dishCount", 0)) for k in atlas.get("kitchens", [])}

    leaves: Dict[str, Dict[str, Any]] = {}
    for c in hier["countries"]:
        if not c.get("childIds") and c.get("continent") == "europe":
            leaves[c["id"]] = c
    for r in hier.get("regions", []):
        if r.get("continent") == "europe":
            leaves[r["id"]] = r
    return leaves, k_counts


# Curated local-language search queries per portal -> (leaf_id, query, optional_en_hint)
# Prioritizing ALL 48 thin European leaves (<25 dishes) + hyperregional gems across Europe!

PORTAL_SEARCH_PLAN: Dict[str, List[Tuple[str, str, str]]] = {
    # German / Austrian / Swiss / Liechtenstein (gutekueche.ch -> clean JSON-LD!)
    "gutekueche_ch": [
        # Thin leaves first: at_styria_carinthia, at_tyrol_salzburg, de_franconia, li, ch_graubunden_valais, ch_ticino
        ("at_styria_carinthia", "steirische kürbiskernsuppe", "Styrian Pumpkin Seed Soup"),
        ("at_styria_carinthia", "backhendl", "Styrian Backhendl"),
        ("at_styria_carinthia", "kärntner kasnudeln", "Carinthian Cheese Dumplings"),
        ("at_styria_carinthia", "käferbohnensalat", "Styrian Runner Bean Salad"),
        ("at_styria_carinthia", "reindling", "Carinthian Reindling Cake"),
        ("at_styria_carinthia", "wurzelfleisch", "Styrian Root-Vegetable Pork"),
        ("at_styria_carinthia", "verhackert", "Styrian Verhackert Spread"),
        ("at_styria_carinthia", "sterz", "Styrian Buckwheat Sterz"),
        ("at_styria_carinthia", "steirisch", ""),
        ("at_tyrol_salzburg", "tiroler gröstl", "Tyrolean Grostl"),
        ("at_tyrol_salzburg", "salzburger nockerl", "Salzburg Nockerl"),
        ("at_tyrol_salzburg", "kaspressknödel", "Tyrolean Cheese Dumplings"),
        ("at_tyrol_salzburg", "speckknödel", "Tyrolean Bacon Dumplings"),
        ("at_tyrol_salzburg", "schlutzkrapfen", "Tyrolean Spinach Ravioli"),
        ("at_tyrol_salzburg", "spinatknödel", "Tyrolean Spinach Dumplings"),
        ("at_tyrol_salzburg", "kasnocken", "Pinzgauer Cheese Spaetzle"),
        ("at_tyrol_salzburg", "kiachl", "Tyrolean Kiachl Doughnuts"),
        ("at_tyrol_salzburg", "tiroler", ""),
        ("de_franconia", "schäufele", "Franconian Pork Shoulder"),
        ("de_franconia", "nürnberger bratwurst", "Nuremberg Sausages"),
        ("de_franconia", "blaue zipfel", "Franconian Vinegar Sausages"),
        ("de_franconia", "elisenlebkuchen", "Nuremberg Gingerbread"),
        ("de_franconia", "krenfleisch", "Franconian Horseradish Beef"),
        ("de_franconia", "bamberger zwiebel", "Bamberg Stuffed Onion"),
        ("de_franconia", "fränkisch", ""),
        ("li", "käsknöpfle", "Liechtenstein Cheese Spaetzle"),
        ("li", "ribel", "Liechtenstein Cornmeal Ribel"),
        ("li", "kratzete", "Shredded Pancake Kratzete"),
        ("li", "zwiebelkuchen", "Alpine Onion Tart"),
        ("li", "kasknödel", "Alpine Cheese Dumplings"),
        ("li", "rieble", "Cornmeal Porridge"),
        ("ch_graubunden_valais", "capuns", "Graubunden Capuns"),
        ("ch_graubunden_valais", "pizokel", "Graubunden Buckwheat Pizokel"),
        ("ch_graubunden_valais", "bündner gerstensuppe", "Graubunden Barley Soup"),
        ("ch_graubunden_valais", "bündner nusstorte", "Graubunden Walnut Tart"),
        ("ch_graubunden_valais", "maluns", "Graubunden Grated Potatoes"),
        ("ch_graubunden_valais", "walliser cholera", "Valais Cholera Pie"),
        ("ch_graubunden_valais", "raclette", "Valais Raclette"),
        ("ch_graubunden_valais", "bündner", ""),
        ("ch_ticino", "tessiner", ""),
        ("ch_ticino", "polenta", "Ticino Polenta"),
        ("ch_ticino", "luganighe", "Ticino Luganighe Sausage"),
        ("ch_ticino", "torta di pane", "Ticino Bread Cake"),
        ("ch_zurich_bern", "zürcher geschnetzeltes", "Zurich Veal in Cream"),
        ("ch_zurich_bern", "rösti", "Bernese Rosti"),
        ("ch_zurich_bern", "berner platte", "Bernese Meat Platter"),
        ("ch_zurich_bern", "älplermagronen", "Alpine Macaroni"),
        ("de_saxony_thuringia", "thüringer klöße", "Thuringian Potato Dumplings"),
        ("de_saxony_thuringia", "sauerbraten", "Saxon Sauerbraten"),
        ("de_saxony_thuringia", "stollen", "Dresden Stollen"),
        ("de_saxony_thuringia", "eierschecke", "Saxon Eierschecke Cake"),
        ("de_saxony_thuringia", "leipziger allerlei", "Leipzig Vegetable Medley"),
        ("de_berlin_brandenburg", "currywurst", "Berlin Currywurst"),
        ("de_berlin_brandenburg", "eisbein", "Berlin Pork Knuckle"),
        ("de_berlin_brandenburg", "königsberger klopse", "Konigsberg Meatballs"),
        ("de_berlin_brandenburg", "berliner pfannkuchen", "Berlin Jelly Doughnuts"),
        ("de_hamburg_north", "labskaus", "Hamburg Labskaus"),
        ("de_hamburg_north", "franzbrötchen", "Hamburg Cinnamon Pastry"),
        ("de_hamburg_north", "birnen bohnen speck", "Hamburg Pear Bean Bacon Stew"),
        ("de_rhineland_hesse", "himmel und äd", "Rhineland Apple Potato Mash"),
        ("de_rhineland_hesse", "grüne soße", "Frankfurt Green Sauce"),
        ("de_rhineland_hesse", "handkäse", "Hesse Marinated Cheese"),
        ("de_swabia_baden", "maultaschen", "Swabian Maultaschen"),
        ("de_swabia_baden", "käsespätzle", "Swabian Cheese Spaetzle"),
        ("de_swabia_baden", "schwarzwälder kirschtorte", "Black Forest Cake"),
        ("de_bavaria", "schweinshaxe", "Bavarian Pork Knuckle"),
        ("de_bavaria", "obatzda", "Bavarian Beer Cheese Spread"),
        ("de_bavaria", "dampfnudeln", "Bavarian Steamed Dumplings"),
        ("at_vienna", "tafelspitz", "Viennese Boiled Beef"),
        ("at_vienna", "kaiserschmarrn", "Viennese Shredded Pancake"),
        ("at_vienna", "sachertorte", "Viennese Sachertorte"),
        ("at_vienna", "zwiebelrostbraten", "Viennese Onion Roast Beef"),
    ],
    # French / Corsica / Wallonia / Luxembourg / Monaco / Channel Islands / Romandy (marmiton.org -> clean JSON-LD!)
    "marmiton": [
        ("fr_corsica", "veau aux olives corse", "Corsican Veal with Olives"),
        ("fr_corsica", "civet de sanglier corse", "Corsican Wild Boar Stew"),
        ("fr_corsica", "fiadone", "Corsican Brocciu Cheesecake"),
        ("fr_corsica", "cannelloni brocciu", "Corsican Brocciu Cannelloni"),
        ("fr_corsica", "migliacci", "Corsican Cheese Galettes"),
        ("fr_corsica", "storzapreti", "Corsican Brocciu Dumplings"),
        ("fr_corsica", "canistrelli", "Corsican Anise Biscuits"),
        ("fr_corsica", "aziminu", "Corsican Fish Soup"),
        ("fr_corsica", "soupe corse", "Corsican Bean Soup"),
        ("fr_corsica", "pulenda", "Corsican Chestnut Polenta"),
        ("be_wallonia_ardennes", "boulets a la liegeoise", "Liege Meatballs"),
        ("be_wallonia_ardennes", "gaufre de liege", "Liege Pearl Sugar Waffle"),
        ("be_wallonia_ardennes", "salade liegeoise", "Warm Liege Green Bean Salad"),
        ("be_wallonia_ardennes", "tarte au riz", "Verviers Rice Tart"),
        ("be_wallonia_ardennes", "tarte au sucre belge", "Belgian Sugar Tart"),
        ("be_wallonia_ardennes", "flamiche dinant", "Dinant Cheese Tart"),
        ("be_wallonia_ardennes", "civet de marcassin", "Ardennes Wild Boar Stew"),
        ("be_wallonia_ardennes", "cougnou", "Walloon Christmas Brioche"),
        ("be_wallonia_ardennes", "carbonnade", "Belgian Beer Beef Stew"),
        ("lu", "judd mat gaardebounen", "Luxembourg Smoked Pork & Broad Beans"),
        ("lu", "gromperekichelcher", "Luxembourg Potato Fritters"),
        ("lu", "bouneschlupp", "Luxembourg Green Bean Soup"),
        ("lu", "kniddelen", "Luxembourg Flour Dumplings"),
        ("lu", "quetschentaart", "Luxembourg Plum Tart"),
        ("lu", "bouchée à la reine", "Luxembourg Vol-au-Vent"),
        ("mc", "barbajuan", "Monegasque Swiss Chard Fritters"),
        ("mc", "stocafi", "Monegasque Braised Stockfish"),
        ("mc", "fougasse monégasque", "Monegasque Anise Fougasse"),
        ("mc", "socca", "Chickpea Flatbread Socca"),
        ("mc", "pissaladiere", "Caramelized Onion Anchovy Tart"),
        ("je", "merveilles jersey", "Jersey Wonders"),
        ("je", "gache guernesey", "Guernsey Fruit Bread"),
        ("je", "congre soupe", "Channel Islands Conger Soup"),
        ("ch_romandy_geneva", "papet vaudois", "Vaud Leek Potato Stew"),
        ("ch_romandy_geneva", "fondue moitie moitie", "Swiss Half-and-Half Fondue"),
        ("ch_romandy_geneva", "malakoff", "Vaud Fried Cheese Beignets"),
        ("ch_romandy_geneva", "longeole", "Geneva Fennel Pork Sausage"),
        ("ch_romandy_geneva", "tarte au vin cuit", "Vaud Pear Syrup Tart"),
        ("be_brussels", "moules frites", "Brussels Mussels and Fries"),
        ("be_brussels", "gaufre de bruxelles", "Brussels Crispy Waffle"),
        ("be_brussels", "stoemp", "Brussels Mashed Potato Stew"),
        ("be_brussels", "chicons au gratin", "Belgian Endive Ham Gratin"),
        ("be_flanders", "waterzooi", "Ghent Creamy Waterzooi"),
        ("be_flanders", "carbonnade flamande", "Flemish Beef Beer Stew"),
        ("be_flanders", "anguilles au vert", "Flemish Eels in Green Herb Sauce"),
        ("fr_brittany", "kouign amann", "Breton Caramelized Butter Pastry"),
        ("fr_brittany", "galette bretonne", "Breton Buckwheat Galette"),
        ("fr_brittany", "far breton", "Breton Prune Custard Cake"),
        ("fr_brittany", "kig ha farz", "Breton Pork & Buckwheat Stew"),
        ("fr_brittany", "cotriade", "Breton Fish Stew"),
        ("fr_normandy", "poulet vallee d auge", "Normandy Cider Cream Chicken"),
        ("fr_normandy", "teurgoule", "Normandy Cinnamon Rice Pudding"),
        ("fr_normandy", "tripes a la mode de caen", "Caen Cider Braised Tripe"),
        ("fr_savoie_alpine", "tartiflette", "Savoyard Reblochon Potato Bake"),
        ("fr_savoie_alpine", "croziflette", "Savoyard Buckwheat Pasta Bake"),
        ("fr_savoie_alpine", "diots au vin blanc", "Savoyard White Wine Sausages"),
        ("fr_alsace", "choucroute garnie", "Alsatian Sauerkraut & Charcuterie"),
        ("fr_alsace", "baeckeoffe", "Alsatian Three-Meat Casserole"),
        ("fr_alsace", "flammekueche", "Alsatian Tarte Flambee"),
        ("fr_alsace", "kougelhopf", "Alsatian Brioche Bundt"),
        ("fr_lyon_burgundy", "quenelles de brochet", "Lyon Pike Quenelles"),
        ("fr_lyon_burgundy", "oeufs en meurette", "Burgundy Red Wine Poached Eggs"),
        ("fr_lyon_burgundy", "gougères", "Burgundy Cheese Puffs"),
        ("fr_southwest_basque", "cassoulet", "Toulouse Duck & Bean Cassoulet"),
        ("fr_southwest_basque", "axoa de veau", "Basque Spiced Veal Stew"),
        ("fr_southwest_basque", "garbure", "Gascon Cabbage Duck Soup"),
        ("fr_southwest_basque", "gateau basque", "Basque Custard Cake"),
        ("provencal", "bouillabaisse", "Marseille Fish Stew"),
        ("provencal", "daube provencale", "Provencal Beef Wine Stew"),
        ("provencal", "aioli provencal", "Provencal Garlic Aioli Platter"),
        ("fr_paris", "soupe a l oignon", "Parisian French Onion Soup"),
        ("fr_paris", "blanquette de veau", "Classic Veal Blanquette"),
        ("fr_paris", "paris brest", "Paris-Brest Praline Choux"),
    ],
    # Italian / Ticino / San Marino / Malta (giallozafferano.it -> clean JSON-LD!)
    "giallo": [
        ("ch_ticino", "brasato al merlot", "Ticino Merlot Braised Beef"),
        ("ch_ticino", "torta di pane", "Ticino Chocolate Bread Cake"),
        ("ch_ticino", "polenta e funghi", "Ticino Polenta with Mushrooms"),
        ("ch_ticino", "risotto ai funghi porcini", "Porcini Mushroom Risotto"),
        ("ch_ticino", "busecca", "Alpine Tripe and Bean Soup"),
        ("ch_ticino", "polenta concia", "Alpine Cheesy Polenta"),
        ("sm", "piadina romagnola", "Sammarinese Piada Flatbread"),
        ("sm", "fagioli con le cotiche", "Beans with Pork Rind"),
        ("sm", "passatelli in brodo", "Breadcrumb Pasta in Broth"),
        ("sm", "strozzapreti", "Hand-Rolled Strozzapreti"),
        ("sm", "bustrengo", "Sammarinese Fruit Cornmeal Cake"),
        ("sm", "nidi di rondine", "Baked Ham Cheese Pasta Rolls"),
        ("mt", "coniglio alla maltese", "Maltese Rabbit Stew"),
        ("mt", "pastizzi", "Maltese Ricotta Pastizzi"),
        ("mt", "timballo", "Maltese Baked Timpana"),
        ("mt", "zuppa di pesce", "Maltese Fish Soup"),
        ("it_calabria", "nduja", "Calabrian Nduja Pasta"),
        ("it_calabria", "pesce spada alla ghiotta", "Calabrian Swordfish"),
        ("it_calabria", "melanzane ripiene alla calabrese", "Calabrian Stuffed Eggplant"),
        ("it_calabria", "pitta mpigliata", "Calabrian Spiced Nut Pastry"),
        ("it_liguria", "trofie al pesto", "Ligurian Trofie al Pesto"),
        ("it_liguria", "focaccia genovese", "Genoese Olive Oil Focaccia"),
        ("it_liguria", "farinata di ceci", "Ligurian Chickpea Farinata"),
        ("it_liguria", "pansoti salsa di noci", "Ligurian Pansoti in Walnut Sauce"),
        ("it_puglia", "orecchiette cime di rapa", "Puglian Orecchiette & Broccoli Rabe"),
        ("it_puglia", "spaghetti all assassina", "Bari Charred Chili Pasta"),
        ("it_puglia", "tiella barese", "Bari Rice Potato Mussel Bake"),
        ("it_puglia", "panzerotti pugliesi", "Puglian Fried Panzerotti"),
        ("it_sardinia", "culurgiones", "Sardinian Potato Mint Pasta"),
        ("it_sardinia", "fregola con arselle", "Sardinian Semolina with Clams"),
        ("it_sardinia", "seadas", "Sardinian Honey Cheese Pastries"),
        ("it_sardinia", "malloreddus alla campidanese", "Sardinian Saffron Sausage Pasta"),
        ("it_sicily", "pasta alla norma", "Sicilian Fried Eggplant Pasta"),
        ("it_sicily", "caponata siciliana", "Sicilian Sweet-Sour Eggplant"),
        ("it_sicily", "arancini siciliani", "Sicilian Saffron Rice Balls"),
        ("it_sicily", "sarde a beccafico", "Sicilian Stuffed Sardines"),
        ("it_tuscany", "ribollita", "Tuscan Kale Bread Soup"),
        ("it_tuscany", "pappa al pomodoro", "Tuscan Tomato Bread Soup"),
        ("it_tuscany", "peposo", "Tuscan Black Pepper Beef Stew"),
        ("it_veneto", "baccala mantecato", "Venetian Whipped Salt Cod"),
        ("it_veneto", "sarde in saor", "Venetian Sweet-Sour Sardines"),
        ("it_veneto", "risi e bisi", "Venetian Rice and Peas"),
        ("it_piedmont", "agnolotti del plin", "Piedmontese Stuffed Pasta"),
        ("it_piedmont", "bagna cauda", "Piedmontese Garlic Anchovy Dip"),
        ("it_piedmont", "vitello tonnato", "Piedmontese Veal Tuna Sauce"),
        ("it_lombardy", "pizzoccheri alla valtellinese", "Valtellina Buckwheat Pasta"),
        ("it_lombardy", "risotto alla milanese", "Milanese Saffron Risotto"),
        ("it_lombardy", "cassoeula", "Lombard Cabbage Pork Stew"),
        ("it_rome_lazio", "cacio e pepe", "Roman Cacio e Pepe"),
        ("it_rome_lazio", "saltimbocca alla romana", "Roman Prosciutto Sage Veal"),
        ("it_rome_lazio", "suppli al telefono", "Roman Fried Rice Croquettes"),
        ("emilia_romagna", "tortellini in brodo", "Bolognese Tortellini in Broth"),
        ("emilia_romagna", "gnocco fritto", "Modena Fried Dough Pillows"),
        ("emilia_romagna", "erbazzone", "Reggio Emilia Chard Pie"),
        ("neapolitan", "pasta e patate alla napoletana", "Neapolitan Pasta and Potatoes"),
        ("neapolitan", "genovese napoletana", "Neapolitan Slow Onion Beef Pasta"),
        ("neapolitan", "sfogliatelle", "Neapolitan Flaky Ricotta Pastry"),
    ],
    # Czech (toprecepty.cz)
    "toprecepty": [
        ("cz", "svíčková na smetaně", "Czech Marinated Beef Cream Sauce"),
        ("cz", "vepřo knedlo zelo", "Czech Roast Pork Dumplings Kraut"),
        ("cz", "kulajda", "Czech Dill Mushroom Potato Soup"),
        ("cz", "česnečka", "Czech Garlic Soup"),
        ("cz", "bramboráky", "Czech Garlic Potato Pancakes"),
        ("cz", "guláš", "Czech Beef Goulash"),
        ("cz", "smažený sýr", "Czech Fried Cheese"),
        ("cz", "ovocné knedlíky", "Czech Fruit Dumplings"),
        ("cz", "koprová omáčka", "Czech Dill Cream Sauce"),
        ("cz", "rajská omáčka", "Czech Spiced Tomato Beef"),
        ("cz", "trdelník", "Czech Chimney Cake"),
        ("cz", "koláče", "Czech Kolache Pastries"),
        ("cz", "utopenci", "Czech Pickled Sausages"),
        ("cz", "zelňačka", "Czech Sauerkraut Sausage Soup"),
    ],
    # Slovak (varecha.pravda.sk -> clean JSON-LD!)
    "varecha": [
        ("sk", "bryndzové halušky", "Slovak Sheep Cheese Dumplings"),
        ("sk", "kapustnica", "Slovak Sauerkraut Soup"),
        ("sk", "lokše", "Slovak Potato Flatbreads"),
        ("sk", "bryndzové pirohy", "Slovak Sheep Cheese Pierogi"),
        ("sk", "segedínsky guláš", "Slovak Sauerkraut Pork Goulash"),
        ("sk", "demikát", "Slovak Bryndza Cheese Soup"),
        ("sk", "zemiakové placky", "Slovak Potato Pancakes"),
        ("sk", "parené buchty", "Slovak Steamed Jam Buns"),
        ("sk", "šúľance s makom", "Slovak Poppy Seed Potato Dumplings"),
        ("sk", "strúhaný tvarohový koláč", "Slovak Grated Curd Cake"),
        ("sk", "žinčica", "Slovak Shepherd Soup"),
        ("sk", "fazuľová polievka", "Slovak Bean Soup"),
        ("sk", "plnená paprika", "Slovak Stuffed Peppers"),
        ("sk", "rezeň", "Slovak Cutlet"),
    ],
    # Hungarian (nosalty.hu)
    "nosalty": [
        ("hu", "gulyásleves", "Hungarian Goulash Soup"),
        ("hu", "paprikás csirke", "Hungarian Chicken Paprikash"),
        ("hu", "lángos", "Hungarian Fried Flatbread"),
        ("hu", "halászlé", "Hungarian Fisherman Soup"),
        ("hu", "töltött káposzta", "Hungarian Stuffed Cabbage"),
        ("hu", "lecsó", "Hungarian Pepper Tomato Stew"),
        ("hu", "hortobágyi palacsinta", "Hungarian Meat Crepes"),
        ("hu", "rakott krumpli", "Hungarian Layered Potato Casserole"),
        ("hu", "somlói galuska", "Hungarian Trifle Dessert"),
        ("hu", "túrós csusza", "Hungarian Curd Cheese Noodles"),
        ("hu", "kürtőskalács", "Hungarian Chimney Cake"),
        ("hu", "dobos torta", "Hungarian Dobos Torte"),
        ("hu", "marhapörkölt", "Hungarian Beef Porkolt"),
        ("hu", "főzelék", "Hungarian Thickened Vegetable Stew"),
    ],
    # Bulgarian (recepti.gotvach.bg -> clean JSON-LD!)
    "gotvach": [
        ("bg", "баница", "Bulgarian Banitsa Cheese Pastry"),
        ("bg", "таратор", "Bulgarian Cold Cucumber Soup"),
        ("bg", "шопска салата", "Bulgarian Shopska Salad"),
        ("bg", "каварма", "Bulgarian Clay-Pot Kavarma"),
        ("bg", "гювеч", "Bulgarian Clay-Pot Gyuvech"),
        ("bg", "мусака", "Bulgarian Potato Moussaka"),
        ("bg", "шкембе чорба", "Bulgarian Tripe Soup"),
        ("bg", "боб чорба", "Bulgarian Bean Soup"),
        ("bg", "пълнени чушки", "Bulgarian Stuffed Peppers"),
        ("bg", "капама", "Bansko Slow-Cooked Kapama"),
        ("bg", "пататник", "Rhodope Potato Patatnik"),
        ("bg", "миш маш", "Bulgarian Pepper Egg Mish-Mash"),
        ("bg", "кебапчета", "Bulgarian Grilled Kebapche"),
        ("bg", "мекици", "Bulgarian Fried Dough Mekitsi"),
    ],
    # Croatian / Bosnian / Montenegrin / Serbian (coolinarika.com -> clean JSON-LD!)
    "coolinarika": [
        ("me", "njeguški odrezak", "Montenegrin Njeguski Steak"),
        ("me", "kačamak crnogorski", "Montenegrin Kacamak"),
        ("me", "cicvara", "Montenegrin Cornmeal Cheese Cicvara"),
        ("me", "brav u mlijeku", "Montenegrin Milk-Braised Lamb"),
        ("me", "priganice", "Montenegrin Fried Dough Priganice"),
        ("me", "krap na skadarski", "Lake Skadar Carp"),
        ("me", "raštan", "Montenegrin Collard Greens Stew"),
        ("me", "buzara", "Adriatic Mussels Buzara"),
        ("me", "crni rižot", "Adriatic Black Squid Risotto"),
        ("me", "popara", "Montenegrin Bread & Kajmak Mash"),
        ("ba", "begova čorba", "Bosnian Bey's Soup"),
        ("ba", "bosanski lonac", "Bosnian Clay-Pot Stew"),
        ("ba", "sogan dolma", "Bosnian Stuffed Onions"),
        ("ba", "klepe", "Bosnian Meat Dumplings"),
        ("ba", "tufahije", "Bosnian Poached Walnut Apples"),
        ("ba", "zeljanica", "Bosnian Spinach Burek"),
        ("ba", "sirnica", "Bosnian Cheese Pita"),
        ("ba", "ćevapi somun", "Sarajevo Cevapi in Somun"),
        ("ba", "hurmašice", "Bosnian Syrup Pastries"),
        ("hr", "dalmatinska pašticada", "Dalmatian Braised Beef"),
        ("hr", "zagorski štrukli", "Zagreb Baked Cheese Strukli"),
        ("hr", "soparnik", "Dalmatian Swiss Chard Pie"),
        ("hr", "gregada", "Hvar Island Fish Stew"),
        ("hr", "istarski fuži tartufi", "Istrian Truffle Pasta"),
        ("hr", "brudet", "Dalmatian Fisherman Stew"),
        ("hr", "fritule", "Croatian Mini Doughnuts"),
        ("hr", "rožata", "Dubrovnik Caramel Custard"),
        ("rs", "prebranac", "Serbian Baked Beans"),
        ("rs", "karađorđeva šnicla", "Serbian Stuffed Cutlet"),
        ("rs", "gibanica", "Serbian Layered Cheese Pie"),
        ("rs", "proja", "Serbian Cornbread"),
        ("rs", "sarma", "Serbian Stuffed Cabbage"),
        ("rs", "mućkalica", "Leskovac Grilled Pork Stew"),
        ("rs", "pljeskavica", "Serbian Spiced Burger"),
    ],
}

# Stage 2: Native Regional Kitchen Categories on povarenok.ru & iamcook.ru (ru)
POVARENOK_KITCHENS: List[Tuple[str, str, int, int]] = [
    # (leaf_id, kitchen_url, max_pages, max_recipes)
    ("ru_bashkortostan", "https://www.povarenok.ru/recipes/kitchen/123/", 4, 18),
    ("by", "https://www.povarenok.ru/recipes/kitchen/91/", 4, 20),
    ("ru_siberia_far_east", "https://www.povarenok.ru/recipes/kitchen/92/", 4, 18),  # Buryat
    ("ru_astrakhan_kalmykia", "https://www.povarenok.ru/recipes/kitchen/96/", 4, 18),  # Kalmyk
    ("ru_karelia_pomor", "https://www.povarenok.ru/recipes/kitchen/97/", 4, 16),  # Komi / North
    ("ru_tatarstan_volga", "https://www.povarenok.ru/recipes/kitchen/115/", 4, 20),  # Tatar
    ("ru_ural_west_siberia", "https://www.povarenok.ru/recipes/kitchen/114/", 4, 18),  # Ural
    ("ru_caucasus_black_sea", "https://www.povarenok.ru/recipes/kitchen/94/", 3, 16),  # North Caucasus
    ("md", "https://www.povarenok.ru/recipes/kitchen/100/", 3, 18),  # Moldovan
    ("lv", "https://www.povarenok.ru/recipes/kitchen/98/", 3, 14),  # Latvian
    ("lt", "https://www.povarenok.ru/recipes/kitchen/99/", 2, 10),  # Lithuanian
    ("ee", "https://www.povarenok.ru/recipes/kitchen/105/", 3, 12),  # Estonian
    ("az", "https://www.povarenok.ru/recipes/kitchen/89/", 3, 14),  # Azerbaijani
    ("am", "https://www.povarenok.ru/recipes/kitchen/90/", 2, 10),  # Armenian
    ("ge_imereti_west", "https://www.povarenok.ru/recipes/kitchen/88/", 3, 12),  # Abkhaz/West Georgia
    ("ge_tbilisi_kakheti", "https://www.povarenok.ru/recipes/kitchen/93/", 2, 12),  # Georgian
]

# Stage 3: Sitemap-based Local-Language Crawlers
# Each entry: (site_name, lang, sitemap_url, url_filter_re, leaf_rules, default_leaf, max_fetch)
# leaf_rules: list of (leaf_id, regex_pattern_on_url_or_slug)
SITEMAP_SOURCES: List[Tuple[str, str, str, str, List[Tuple[str, str]], Optional[str], int]] = [
    # Poland (4 hyperregions, prioritizing thin leaves pl_gdansk_podlasie, pl_silesia_greater, pl_krakow_lesser)
    (
        "aniagotuje.pl",
        "pl",
        "https://aniagotuje.pl/sitemap.xml",
        r"/przepis/",
        [
            ("pl_gdansk_podlasie", r"babka-ziemniaczana|kartacz|cepelin|kiszka|sledz|kaszub|podlas|sekacz|koldun|bliny|kartoflak|zupa-rybna"),
            ("pl_silesia_greater", r"kluski-slask|rolad|modra-kapust|czerwona-kapust|rogal.*marcin|pyry|gzik|wodzionk|makowk|slask|poznan|kaczka-z-jablk|czernin|szagowk|plyndz"),
            ("pl_krakow_lesser", r"obwarzan|oscyp|kwasnic|maczank|zapiekank|sernik-krakow|pierogi-rusk|zurek|placki-ziemniaczan|galicyj|goralsk|moskol|proziak"),
            ("pl_warsaw_masovia", r"flaki|pyzy|bigos|golabk|paczki|kotlet-schabow|barszcz|chłodnik|chlodnik|fawork|makowiec|kopytk|leniw|mizeria|ogorkowa|pomidorowa|rosol"),
        ],
        "pl_warsaw_masovia",
        65,
    ),
    # Ukraine (4 hyperregions, prioritizing thin leaf ua_galicia_lviv)
    (
        "klopotenko.com",
        "uk",
        "https://klopotenko.com/sitemap_index.xml",
        r"klopotenko\.com/[a-z0-9-]+/?$",
        [
            ("ua_galicia_lviv", r"banosh|bograch|bogracz|syrnyk|lviv|karpat|hutsul|halych|machank|yushk|kremzlyk|plyatsok|kulesh|hryb|makivnyk|bigos|knedl|deruny|zavivanets"),
            ("ua_odesa_black_sea", r"forshmak|odes|ikra|baklazhan|bychk|tyulk|midii|brynza|mamalyg|shakshuk|tsimes|farsh"),
            ("ua_crimea_tatar", r"cheburek|yantyk|samsa|plov|lagman|shurpa|manty|baklava|pahlava|krym|tatar|dolma|kebab"),
            ("ua_kyiv_central", r"borsch|borshch|varenyk|pampushk|kyiv|kotlet|holubts|syrnyky|okroshk|kapusniak|soliank|kholodets|uzvar|nalysnyk|grechanyk|verhuny|shpuldr"),
        ],
        "ua_kyiv_central",
        65,
    ),
    # Catalonia & Andorra in Catalan!
    (
        "receptes.cat",
        "ca",
        "https://www.receptes.cat/sitemap.xml",
        r"/recepta\d*/",
        [
            ("ad", r"trinxat|escudella|canelons|cargols|truita-de|conill|coca-masegada|torrij|sopa-de-ceba|formatge|muntanya|andorra|civet|senglar"),
            ("es_valencia", r"paella|fideua|arros-al-forn|arros-a-banda|arros-negre|all-i-pebre|orxata|farton|esgarrat|bunyols"),
            ("es_catalonia", r"escalivada|suquet|fricando|esqueixada|crema-catalana|calcot|romesco|samfaina|xato|botifarra|mar-i-muntanya|coca-de|panellets|mel-i-mato|bacalla-a-la-llauna|mandonguilles-amb-sipia|faves-a-la-catalana"),
        ],
        "es_catalonia",
        55,
    ),
    # Basque Country in Euskara!
    (
        "errezetak.eus",
        "eu",
        "https://errezetak.eus/sitemap.xml",
        r"errezetak\.eus/",
        [
            ("es_basque", r"bakailao|marmitako|txipiroi|kokotxa|piper|txangurro|porrusalda|talo|pantxineta|gazta|legatz|hegaluze|txuleton|pintxo|tortilla|kroket|indabak|zurrukutuna|goxua"),
        ],
        "es_basque",
        30,
    ),
    # Spain (prioritizing thin leaves es_canary_islands, gi, es_galicia)
    (
        "recetasderechupete.com",
        "es",
        "https://www.abc.es/recetasderechupete/sitemap_index.xml",
        r"/recetasderechupete/",
        [
            ("es_canary_islands", r"papas-arrugadas|mojo-picon|mojo-verde|gofio|sancocho-canario|ropa-vieja|rancho-canario|almogrote|conejo-en-salmorejo|bienmesabe|quesillo|escaldon|canari"),
            ("gi", r"calentita|panissa|torta-de-acelgas|fideos-al-horno|rolitos|hornazo|gibraltar"),
            ("es_galicia", r"pulpo-a-la-gallega|pulpo-a-feira|empanada-gallega|caldo-gallego|lacon-con-grelos|tarta-de-santiago|zamburinas|pimientos-de-padron|merluza-a-la-gallega|filloas|vieiras|galleg"),
            ("es_asturias", r"fabada|cachopo|pastel-de-cabracho|pote-asturiano|arroz-con-leche|bollos-prenaos|pixin|sidra|casadielles|asturian"),
            ("es_valencia", r"paella-valenciana|arroz-al-horno|arroz-a-banda|arroz-negro|fideua|all-i-pebre|esgarraet|horchata|fartons|valencian"),
            ("es_andalusia", r"gazpacho|salmorejo|flamenquin|rabo-de-toro|pescaito|espeto|ajo-blanco|ajoblanco|migas|pipirrana|bienmesabe|pestiños|andaluz"),
            ("es_basque", r"bacalao-al-pil-pil|marmitako|chipirones-en-su-tinta|tarta-de-queso|kokotxas|txangurro|porrusalda|alubias-de-tolosa|vasc"),
            ("es_castile_madrid", r"cocido-madrileno|callos-a-la-madrilena|tortilla-de-patatas|patatas-bravas|cochinillo|cordero-asado|pisto-manchego|sopa-castellana|torrijas|churros"),
        ],
        None,
        65,
    ),
    # Portugal (prioritizing thin leaf pt_azores, plus pt_lisbon_south, pt_porto_north, pt_madeira)
    (
        "teleculinaria.pt",
        "pt",
        "https://www.teleculinaria.pt/sitemap_index.xml",
        r"teleculinaria\.pt/(?:receitas/)?[a-z0-9-]+/?$",
        [
            ("pt_azores", r"acores|acorian|furnas|alcatra|lapas|bolo-levedo|queijadas-da-vila|espirito-santo|polvo-guisado|caldeirada|torresmos|inhame|dona-amelia|cracas"),
            ("pt_madeira", r"madeira|madeirens|espetada|espada-com-banana|bolo-do-caco|milho-frito|carne-de-vinha|sopa-de-trigo|bolo-de-mel|poncha"),
            ("pt_porto_north", r"francesinha|caldo-verde|tripas|bacalhau-a-gomes|rojoes|arroz-de-sarrabulho|posta-mirandesa|alheira|papas-de-sarrabulho|pao-de-lo|bacalhau-a-braga|porto|minho"),
            ("pt_lisbon_south", r"pasteis-de-nata|bacalhau-a-bras|ameijoas|cataplana|acorda|migas|carne-de-porco-a-alentejana|sardinhas|arroz-de-marisco|arroz-de-pato|feijoada|cozido-a-portuguesa|polvo-a-lagareiro|alentej|algarv"),
        ],
        "pt_lisbon_south",
        55,
    ),
    # Austria & Germany sitemaps (prioritizing thin leaves at_styria_carinthia, at_tyrol_salzburg, de_franconia)
    (
        "gaumenfreundin.de",
        "de",
        "https://www.gaumenfreundin.de/post-sitemap.xml",
        r"gaumenfreundin\.de/",
        [
            ("at_styria_carinthia", r"kuerbiskern|backhendl|kasnudel|kaeferbohne|reindling|steirisch|kaernt"),
            ("at_tyrol_salzburg", r"groestl|kaspress|speckknoedel|spinatknoedel|schlutzkrapfen|nockerl|tirol|salzburg"),
            ("de_franconia", r"schaeufele|nuernberg|blaue-zipfel|lebkuchen|krenfleisch|fraenkisch|kartoffelkloesse"),
            ("de_saxony_thuringia", r"thueringer|sauerbraten|stollen|eierschecke|soljanka|senfeier|leipzig"),
            ("de_berlin_brandenburg", r"currywurst|koenigsberger|eisbein|boulette|buletten|kartoffelsuppe"),
            ("de_hamburg_north", r"labskaus|franzbroetchen|fischbroetchen|gruenkohl|matjes|krabben|hamburger"),
            ("de_rhineland_hesse", r"gruene-sosse|handkaese|reibekuchen|himmel-und|flammkuchen|saumagen|zwiebelkuchen"),
            ("de_swabia_baden", r"maultaschen|kaesespaetzle|spaetzle|schwarzwaelder|linsen-mit|schupfnudel|flaedlesuppe"),
            ("de_bavaria", r"schweinshaxe|obatzda|weisswurst|dampfnudel|semmelknoedel|leberkaese|bayerisch|kaiserschmarrn"),
            ("at_vienna", r"wiener-schnitzel|tafelspitz|gulasch|apfelstrudel|germknoedel|marillenknoedel|palatschinken|zwiebelrostbraten"),
        ],
        None,
        55,
    ),
    (
        "emmikochteinfach.de",
        "de",
        "https://emmikochteinfach.de/sitemap_index.xml",
        r"emmikochteinfach\.de/",
        [
            ("at_styria_carinthia", r"kuerbis|backhendl|steirisch|kasnudel"),
            ("at_tyrol_salzburg", r"groestl|kaspress|speckknoedel|spinatknoedel|tirol"),
            ("de_franconia", r"schaeufele|nuernberg|lebkuchen|kloesse|fraenkisch|schweinebraten"),
            ("de_saxony_thuringia", r"thueringer|stollen|senfeier|soljanka|eierschecke|kohlroulade"),
            ("de_berlin_brandenburg", r"koenigsberger|currywurst|frikadellen|buletten|kartoffelsalat"),
            ("de_hamburg_north", r"gruenkohl|labskaus|matjes|franzbroetchen|fischsuppe"),
            ("de_rhineland_hesse", r"sauerbraten|reibekuchen|gruene-sosse|zwiebelkuchen|hessen"),
            ("de_swabia_baden", r"maultaschen|kaesespaetzle|spaetzle|schupfnudel|schwarzwaelder|linsen"),
            ("de_bavaria", r"obatzda|semmelknoedel|dampfnudel|schweinebraten|brezel|bayerisch"),
            ("at_vienna", r"schnitzel|kaiserschmarrn|apfelstrudel|gulasch|tafelspitz|palatschinken"),
        ],
        None,
        45,
    ),
    # Luxembourg!
    (
        "kachen.lu",
        "fr",
        "https://kachen.lu/sitemap_index.xml",
        r"kachen\.lu/",
        [
            ("lu", r"judd|gaardebounen|gromperekichelcher|bouneschlupp|kniddelen|quetschentaart|riesling|kachkeis|paschteit|kuddelfleck|traipen|f-rell|stollen|tarte|soupe|gratin|ragout|poulet|porc|poisson|veloute"),
        ],
        "lu",
        25,
    ),
    # Romania & Moldova!
    (
        "lauralaurentiu.ro",
        "ro",
        "https://lauralaurentiu.ro/sitemap_index.xml",
        r"lauralaurentiu\.ro/retete-culinare/",
        [
            ("md", r"placint|mamalig|zeama|coltunas|baba-neagra|invartit|sarmale-moldov|tochitura-moldov|poale-n-brau|alivenci|pastrama|moldov"),
            ("ro", r"sarmale|mici|mititei|ciorba|papanasi|cozonac|tocana|drob|salata-de-vinete|zacusca|ardei-umpluti|fasole-batuta|varza-a-la-cluj|tochitura|bulz|mucenici|ghiveci|ostropel|chiftelute"),
        ],
        "ro",
        50,
    ),
    (
        "jamilacuisine.ro",
        "ro",
        "https://jamilacuisine.ro/sitemap_index.xml",
        r"jamilacuisine\.ro/",
        [
            ("md", r"placint|poale-n-brau|mamalig|coltunas|baba-neagra|zeama|tochitura|moldov"),
            ("ro", r"sarmale|ciorba|papanasi|cozonac|mici|zacusca|ardei-umpluti|salata-de-vinete|ostropel|tocanita|fasole|varza|bulz|mucenici"),
        ],
        "ro",
        30,
    ),
    # Bulgaria (sitemap backup)
    (
        "kulinarno-joana.com",
        "bg",
        "https://www.kulinarno-joana.com/sitemap.xml",
        r"kulinarno-joana\.com/\d{4}/",
        [
            ("bg", r"banitsa|banica|tarator|gyuvech|kavarma|kapama|patatnik|musaka|sarmi|shkembe|bob|chorba|kozunak|tikvenik|mekici|tutmanik|kachamak|kyopol|lyutenitsa"),
        ],
        "bg",
        25,
    ),
    # Greece & Cyprus!
    (
        "argiro.gr",
        "el",
        "https://www.argiro.gr/sitemap_index.xml",
        r"/recipe/",
        [
            ("cy", r"halloumi|xaloumi|seftal|sheftal|afelia|koupepia|kleftiko|kolokasi|pourgouri|flaoun|mahalepi|kypriak|cypr|tava"),
            ("gr_crete", r"dakos|ntakos|gamopilafo|kalitsounia|sfakian|antikristo|staka|skioufichta|tsigariasto|kritik|chorta|marathopit|boureki|apaki"),
            ("gr_aegean_cyclades", r"fava|tomatokeftedes|revithada|kakavia|karpouzopita|ladenia|skordalia|kalamarakia|chtapodi|santorin|siphn|naxos|mykon|kyklad"),
            ("gr_ionian_epirus", r"pastitsada|sofrito|bourdeto|bianco|patsa|pita|kreatopita|batsaria|kerkyr|epir|ipeir|gianniot|kefalon"),
            ("gr_thessaloniki_macedonia", r"bougatsa|trigona|tsoureki|soutzoukakia|politiki|giouvetsi|kavourmas|thessalonik|makedon|florin|kasseri|prasopita"),
            ("gr_athens_attica", r"mousaka|pastitsio|spanakopita|tiropita|gemista|stifado|fasolada|avgolemono|giouvarlakia|souvlaki|tzatziki|dolmadakia|galaktoboureko|loukoumades|imam|briam|papoutsakia"),
        ],
        "gr_athens_attica",
        70,
    ),
    # Bosnia & Herzegovina!
    (
        "bosanskikuhar.ba",
        "bs",
        "https://bosanskikuhar.ba/sitemap_index.xml",
        r"bosanskikuhar\.ba/",
        [
            ("ba", r"burek|sirnica|zeljanica|krompirusa|begova|lonac|cevapi|sogan|dolma|klepe|tufahij|hurmasic|baklava|tulumba|kljukusa|bamija|japrak|pita|corba|hadzijski|kalja|satara|tarhana|somun|lepinj"),
        ],
        "ba",
        30,
    ),
    # Serbia & Montenegro!
    (
        "domacirecepti.net",
        "sr",
        "https://domacirecepti.net/sitemap_index.xml",
        r"domacirecepti\.net/",
        [
            ("me", r"njegus|kacamak|cicvara|priganic|rastan|popara|buzara|crni-rizot|brav|krap"),
            ("ba", r"begova|bosanski|sogan|klepe|tufahij|hurmasic|zeljanic|sirnic|kljukus|burek"),
            ("rs", r"prebranac|gibanica|proja|sarma|muckalica|pljeskavica|karadjordjeva|pasulj|ajvar|podvarak|paprikas|djuvec|musaka|corba|punjene-paprike|ustipci|krofne|vanilice|lenja-pita"),
        ],
        "rs",
        45,
    ),
    # North Macedonia!
    (
        "sezahrana.mk",
        "mk",
        "https://sezahrana.mk/post-sitemap.xml",
        r"sezahrana\.mk/",
        [
            ("mk", r"tavce|gravce|pastrmajlija|selsko-meso|ajvar|pindzur|turli-tava|shopska|sarma|polneti|piperki|burek|zelnik|maznik|banica|pita|corba|musaka|tava|kompir|baklava|tulumba|mekici|tarator|makalo|gjomleze|ohrid"),
        ],
        "mk",
        35,
    ),
    # Albania & Kosovo!
    (
        "recetagatimi.com",
        "sq",
        "https://recetagatimi.com/sitemap.xml",
        r"/receta/",
        [
            ("xk", r"flija|fli\b|qebap|speca-me-maz|mantija|pita|samun|suxhuk|prizren|kosov|pasul|pite-me|lecenik"),
            ("al", r"tave-kosi|fergese|byrek|burek|qofte|speca-te-mbushur|tasqebap|japrak|sarma|bakllava|trilece|revani|petulla|lakror|grosh|fasule|jahni|pispili|tave-dheu|tave-krapi|sheqerpare|ballokume"),
        ],
        "al",
        40,
    ),
    # Slovenia!
    (
        "jernejkitchen.com",
        "en",
        "https://jernejkitchen.com/sitemap.xml",
        r"/recipes/",
        [
            ("si", r"zlikrofi|potica|struklji|jota|gibanica|bograc|kremna-rezina|krempita|ricet|goulash|gulas|kranjska|zganci|krofi|flancati|sarma|filane-paprike|pehtran|orehova|ajda|buckwheat|polenta|sauerkraut|dumpling|strudel|stew|soup"),
        ],
        None,
        25,
    ),
    # Sweden (3 hyperregions, prioritizing thin leaf se_skane_west!)
    (
        "koket.se",
        "sv",
        "https://www.koket.se/sitemap.xml",
        r"koket\.se/[a-z0-9-]+$",
        [
            ("se_skane_west", r"rakmacka|raksmorgas|aggakaka|skansk|kalops|fisksoppa|kroppkakor|applekaka|kraft|hummer|goteborg|bohus|spettekaka|sill|raggmunk|wallenbergare"),
            ("se_norrland_lapland", r"vasterbotten|renskav|ren\b|hjortron|palt|pitepalt|tunnbrod|norrland|suovas|kalix|lojrom|alg|roding"),
            ("se_stockholm_central", r"kottbullar|toast-skagen|janssons|kanelbullar|semla|prinsesstarta|biff-rydberg|gravlax|pyttipanna|artsoppa|flygande-jacob|smorgastarta|kladdkaka|kardemummabullar"),
        ],
        None,
        55,
    ),
    # Norway
    (
        "matprat.no",
        "no",
        "https://www.matprat.no/sitemap.xml",
        r"/oppskrifter/",
        [
            ("no", r"farikal|fiskesuppe|kjottkaker|raspeball|komle|pinnekjott|ribbe|lapskaus|klippfisk|bacalao|lefse|vafler|skoleboller|kransekake|gravet|rømmegrøt|rommegrot|fiskegrateng|finnbiff|sodd|brennsnut|kjøttkaker|fårikål"),
        ],
        "no",
        35,
    ),
    # Denmark & Faroe Islands
    (
        "valdemarsro.dk",
        "da",
        "https://www.valdemarsro.dk/post-sitemap.xml",
        r"valdemarsro\.dk/",
        [
            ("fo", r"faeroe|faro|lammesuppe|fiskefrikadeller|rabarbergrød|torsk|laks|lammekølle"),
            ("dk", r"smorrebrod|frikadeller|stegt-flaesk|flaeskesteg|aebleskiver|risalamande|tarteletter|karbonader|boller-i-karry|mørbradgryde|morbradgryde|biksemad|brunsviger|kanelsnegle|rugbrod|leverpostej|stjerneskud|hakkebof|forloren-hare"),
        ],
        "dk",
        35,
    ),
    # Finland
    (
        "valio.fi",
        "fi",
        "https://www.valio.fi/sitemap.xml",
        r"/reseptit/",
        [
            ("fi", r"lohikeitto|karjalanpiirakka|karjalanpaisti|korvapuusti|hernekeitto|kalakukko|poronkaristys|makaronilaatikko|kaalikaaryleet|mustikkapiirakka|laskiaispulla|pulla|silakkalaatikko|vispipuuro|riisipuuro|leipajuusto|pyttipannu"),
        ],
        "fi",
        35,
    ),
    # Iceland
    (
        "vinotek.is",
        "is",
        "https://vinotek.is/sitemap_index.xml",
        r"vinotek\.is/",
        [
            ("is", r"kjotsupa|plokkfiskur|fiskisupa|lamb|humarsupa|bleikja|thorskur|rugbraud|skyr|kleinur|pönnukökur|ponnukokur|flatkaka|kjor|hangikjot|silungur|gravlax|supa|fiskur"),
        ],
        "is",
        30,
    ),
    # Netherlands
    (
        "leukerecepten.nl",
        "nl",
        "https://www.leukerecepten.nl/sitemap_index.xml",
        r"/recepten/",
        [
            ("nl", r"stamppot|snert|erwtensoep|hutspot|boerenkool|zuurkool|bitterballen|kroketten|hachee|draadjesvlees|appeltaart|poffertjes|pannenkoeken|oliebollen|speculaas|kibbeling|zalm|mosselen|witlof|balkenbrij"),
        ],
        "nl",
        35,
    ),
    # Flanders & Brussels in Dutch!
    (
        "dagelijksekost.vrt.be",
        "nl",
        "https://dagelijksekost.vrt.be/sitemap.xml",
        r"/gerechten/",
        [
            ("be_flanders", r"waterzooi|stoofvlees|stoverij|paling-in-t-groen|garnaalkroketten|vol-au-vent|witloof|asperges-op-vlaamse|gentse|vlaamse|hutsepot|frikandon|balletjes-in-tomatensaus|mattentaart|rijsttaart"),
            ("be_brussels", r"mosselen|stoemp|brusselse-wafels|wafels|kriek|konijn-met-pruimen|witloofrolletjes|blinde-vinken|filet-americain"),
        ],
        "be_flanders",
        40,
    ),
    # Lithuania
    (
        "beatosvirtuve.lt",
        "lt",
        "https://www.beatosvirtuve.lt/sitemap_index.xml",
        r"/(?:recipes|blogas)/",
        [
            ("lt", r"cepelinai|saltibarsciai|kugelis|bulviniai|blynai|koldunai|balandeliai|tinginys|sakotis|vedarai|kibinai|barsciai|kotletai|silke|varsk|grybu|sriuba|pyragas"),
        ],
        "lt",
        35,
    ),
    # Latvia (thin leaf lv=14!)
    (
        "cetrassezonas.lv",
        "lv",
        "https://www.cetrassezonas.lv/sitemap_index.xml",
        r"/receptes/",
        [
            ("lv", r"zirni|piragi|spekrausi|sklandrausis|auksta-zupa|rupjmaize|kotletes|frikadel|rasols|biezu-zupa|solanka|skabkapost|pankukas|siers|silke|lasis|zupa|biezpien|kartupel|gulas"),
        ],
        "lv",
        35,
    ),
    # Azerbaijan (thin leaf az=23!)
    (
        "evdar.az",
        "az",
        "https://evdar.az/sitemap_index.xml",
        r"evdar\.az/",
        [
            ("az", r"plov|qutab|dusbere|dushbere|levengi|lavangi|piti|dovga|dolma|kebab|kabab|bozbash|bozbas|kufte|kufta|xengel|khengel|pahlava|paxlava|sekerbura|shekerbura|qogal|badambura|sac|buglama|fisincan|kuku|sorba|shorba|qovurma|tava"),
        ],
        "az",
        35,
    ),
    # Armenia
    (
        "xohanoc.am",
        "hy",
        "https://xohanoc.am/sitemap.xml",
        r"xohanoc\.am/(?:recipes|recipe|baxadratomser|utestner|\d)",
        [
            ("am", r".+"),
        ],
        "am",
        30,
    ),
    # UK & Ireland & Channel Islands (prioritizing thin leaves je=8, gb_northern_ireland=26)
    (
        "bbc.co.uk",
        "en",
        "https://www.bbc.co.uk/food/sitemap.xml",
        r"/food/recipes/",
        [
            ("je", r"jersey|guernsey|bean_crock|gache|black_butter|ormer|channel_island|conger"),
            ("gb_northern_ireland", r"ulster|champ|soda_farl|potato_bread|wheaten|boxty|fifteens|irish_stew|barmbrack|colcannon|coddle"),
            ("uk_scotland", r"haggis|cullen_skink|cranachan|scotch_broth|stovies|bridie|cock_a_leekie|shortbread|clootie|lorne|rumbledethumps"),
            ("uk_wales", r"cawl|welsh_rarebit|welsh_cake|bara_brith|glamorgan|laverbread|crempog|lobscouse"),
            ("gb_cornwall_southwest", r"cornish|pasty|stargazy|saffron_bun|devon|somerset|dorset|clotted_cream|heva"),
            ("gb_yorkshire_north", r"yorkshire|lancashire_hotpot|parkin|panackelty|singin_hinnie|scouse|bakewell|kendal|stottie|pease_pudding"),
            ("gb_london_southeast", r"beef_wellington|pie_and_mash|toad_in_the_hole|shepherds_pie|cottage_pie|fish_and_chips|sticky_toffee|eton_mess|jellied_eels|bubble_and_squeak"),
            ("ie", r"guinness_stew|dublin_coddle|colcannon|boxty|soda_bread|barmbrack|irish_coffee|smoked_salmon|seafood_chowder"),
        ],
        None,
        55,
    ),
]

# Stage 4: Local-Language Wikibooks & Wikipedia Culinary Queries (especially for ALL 48 thin leaves!)
# Format: (leaf_id, wiki_lang, [list of native-language dish titles/queries])
WIKI_LOCAL_QUERIES: List[Tuple[str, str, List[str]]] = [
    # Ultra-thin Russian hyperregions (currently 6-24 dishes!)
    ("ru_altai_tuva", "ru", ["Талкан", "Боорсок", "Хушур", "Кара-мун", "Хан (блюдо)", "Курут", "Быштак", "Арбин", "Чокпек", "Тарасун", "Кан (блюдо)", "Алтайская кухня", "Тувинская кухня"]),
    ("ru_astrakhan_kalmykia", "ru", ["Бёрики", "Джомба", "Борцоки", "Махан (суп)", "Дотур", "Астраханская уха", "Балык", "Нардек", "Калмыцкий чай", "Калмыцкая кухня", "Вобла"]),
    ("ru_bashkortostan", "ru", ["Бешбармак", "Элеш", "Вак-бэлиш", "Чак-чак", "Губадия", "Казылык", "Кыстыбый", "Курут", "Бишбармак", "Талкан", "Баурсак", "Зур бэлиш"]),
    ("ru_central_siberia", "ru", ["Сугудай", "Строганина", "Пельмени", "Уха", "Грибная икра", "Сибирские пельмени", "Шаньга", "Курник", "Кедровые орехи", "Муксун"]),
    ("ru_don_kuban_south", "ru", ["Донская уха", "Кубанский борщ", "Кулеш", "Вареники с вишней", "Казачий кулеш", "Сальник", "Раки варёные", "Наршараб", "Кавардак", "Затируха"]),
    ("ru_golden_ring_tula", "ru", ["Пожарские котлеты", "Тульский пряник", "Белёвская пастила", "Муромский калач", "Гурьевская каша", "Окрошка", "Ботвинья", "Щи", "Рассольник", "Тюря", "Кулебяка", "Расстегай"]),
    ("ru_kamchatka_chukotka", "ru", ["Тельное", "Юкола", "Копальхен", "Камчатский краб", "Красная икра", "Уха", "Строганина", "Калья", "Рыбник", "Корюшка"]),
    ("ru_karelia_pomor", "ru", ["Калитки", "Лохикейтто", "Каларуока", "Рыбник", "Козули", "Сканцы", "Морошка", "Поморская уха", "Шаньга", "Кулебяка с рыбой", "Карельская кухня"]),
    ("ru_primorye_far_east", "ru", ["Пян-се", "Скоблянка", "Трепанг", "Папоротник орляк", "Гребешок", "Птичье молоко", "Хе (блюдо)", "Салат из морской капусты", "Кальмары фаршированные"]),
    ("ru_siberia_far_east", "ru", ["Буузы", "Позы", "Сагудай", "Саламат", "Шулэн", "Бухлёр", "Омуль", "Боовы", "Хушуур", "Цуйван", "Бурятская кухня"]),
    ("ru_tatarstan_volga", "ru", ["Эчпочмак", "Зур бэлиш", "Азу по-татарски", "Кыстыбый", "Чак-чак", "Губадия", "Перемяч", "Токмач", "Кош теле", "Талкыш калеве", "Элеш", "Шурпа"]),
    ("ru_ural_west_siberia", "ru", ["Посикунчики", "Шаньга", "Пельмени", "Черёмуховый торт", "Курник", "Окрошка", "Солянка", "Рыбник", "Кулебяка", "Уральская кухня"]),
    ("ru_yakutia_sakha", "ru", ["Салат Индигирка", "Строганина", "Кёрчэх", "Саламат", "Хаан (блюдо)", "Ойогос", "Якутские лепёшки", "Быырпах", "Карась жареный", "Якутская кухня"]),
    ("ru_caucasus_black_sea", "ru", ["Осетинские пироги", "Хычин", "Чуду", "Хинкал", "Жижиг-галнаш", "Гедлибже", "Чепалгаш", "Курзе", "Урбеч", "Шашлык", "Люля-кебаб", "Лывжа"]),
    ("ru_kaliningrad_baltic", "ru", ["Кёнигсбергские клопсы", "Кёнигсбергский марципан", "Строганина из пеламиды", "Уха из угря", "Копчёный угорь", "Шпроты", "Флек (суп)", "Клопсы"]),
    ("ru_sakhalin_kurils", "ru", ["Кукси", "Хе (блюдо)", "Пян-се", "Морковь по-корейски", "Папоротник орляк", "Салат из лопуха", "Кимчи", "Чапче", "Сахалинская кухня"]),
    ("ru_st_petersburg", "ru", ["Корюшка", "Пышки", "Кулебяка", "Рассольник ленинградский", "Сельдь под шубой", "Бефстроганов", "Блины с икрой", "Форшмак", "Винегрет", "Гурьевская каша"]),
    ("ru_moscow_central", "ru", ["Солянка", "Щи", "Борщ", "Бефстроганов", "Кулебяка", "Расстегай", "Блины", "Сырники", "Оливье", "Холодец", "Голубцы"]),
    # Belarus (by=6!) — Belarusian & Russian Wikipedia!
    ("by", "be", ["Дранікі", "Мачанка", "Бабка (страва)", "Калдуны", "Халаднік", "Верашчака", "Клёцкі", "Жур", "Крупнік", "Пячыста", "Цыбрыкі", "Наліснікі", "Зацірка"]),
    ("by", "ru", ["Драники", "Мачанка", "Картофельная бабка", "Колдуны", "Холодник", "Верещака", "Крупник (суп)", "Жур (суп)", "Зразы", "Цыбрики"]),
    # Faroe Islands (fo=6!) — Faroese & Danish Wikipedia!
    ("fo", "fo", ["Ræst", "Skerpikjøt", "Ræstur fiskur", "Garnatálg", "Knettir", "Fiskakøkur", "Rabarbugreytur", "Tvøst og spik", "Ræst kjøt", "Turrur fiskur"]),
    ("fo", "da", ["Skerpikjøt", "Ræst", "Færøsk mad", "Knettir", "Plokkfiskur", "Klippfisk", "Rabarbergrød", "Fiskefrikadeller", "Lammesuppe"]),
    # Georgia (ge_svaneti_highlands=6, ge_imereti_west=18, ge_tbilisi_kakheti=30, ge_adjara_black_sea=77) — Georgian Wikipedia!
    ("ge_svaneti_highlands", "ka", ["კუბდარი", "თაშმიჯაბი", "ჭვიშტარი", "სვანური მარილი", "ფეტვრაალ", "ხინკალი", "ხაბიზგინა", "მჭადი", "ფხლოვანა", "შქმერული"]),
    ("ge_imereti_west", "ka", ["იმერული ხაჭაპური", "მეგრული ხაჭაპური", "ელარჯი", "ღომი", "საცივი", "გებჟალია", "კუჭმაჭი", "ხარჩო", "შქმერული", "ბაჟე", "ფხალი", "ჭვიშტარი"]),
    ("ge_tbilisi_kakheti", "ka", ["ხინკალი", "მწვადი", "ჩაქაფული", "ჩახოხბილი", "ლობიო", "ოჯახური", "ჩიხირთმა", "ბადრიჯანი ნიგვზით", "ჩურჩხელა", "ხაშლამა", "ტოლმა"]),
    ("ge_adjara_black_sea", "ka", ["აჭარული ხაჭაპური", "აჩმა", "ბორანო", "სინორი", "კაიმაღი", "ჩირბული", "ფახლავა", "მალახტო"]),
    # Also Russian Wikipedia backup for Svaneti/Imereti (very rich Georgian cuisine articles with full ingredient lists!)
    ("ge_svaneti_highlands", "ru", ["Кубдари", "Ташмиджаби", "Чвиштари", "Сванская соль", "Хабизгина", "Мчади"]),
    ("ge_imereti_west", "ru", ["Эларджи", "Гоми", "Сациви", "Гебжалия", "Кучмачи", "Шкмерули", "Баже", "Харчо", "Пхали"]),
    # Liechtenstein (li=6!)
    ("li", "de", ["Käsknöpfle", "Ribel", "Hafalaab", "Kratzete", "Sura Kees", "Käsespätzle", "Schupfnudel", "Zwiebelkuchen", "Apfelküchle", "Riebel"]),
    # Montenegro (me=6!)
    ("me", "sr", ["Његушки пршут", "Качамак", "Цицвара", "Приганице", "Раштан", "Попара", "Брав у млијеку", "Бузара", "Црни рижото", "Његушки стејк", "Јапрак"]),
    ("me", "hr", ["Kačamak", "Cicvara", "Buzara", "Crni rižot", "Popara", "Priganice", "Raštika", "Njeguški pršut"]),
    # North Macedonia (mk=6!)
    ("mk", "mk", ["Тавче гравче", "Пастрмајлија", "Селско месо", "Ајвар", "Пинџур", "Турли тава", "Шопска салата", "Сарма", "Охридска пастрмка", "Зелник", "Мазник", "Ѓомлезе", "Таратор", "Макало"]),
    # Kosovo (xk=6!) & Albania (al=27)
    ("xk", "sq", ["Flija", "Qebapa", "Speca me mazë", "Pite", "Mantija", "Suxhuk", "Samun", "Pasul", "Leçenik", "Tavë Prizreni", "Burek"]),
    ("al", "sq", ["Tavë kosi", "Fërgesë", "Byrek", "Qofte", "Lakror", "Ballokume", "Petulla", "Japrak", "Tavë krapi", "Tarator", "Pispili"]),
    # Channel Islands (je=8!)
    ("je", "fr", ["Bean crock", "Gâche de Guernesey", "Merveilles de Jersey", "Beurre noir de Jersey", "Ormeau", "Pomme de terre Jersey Royal", "Soupe de congre"]),
    ("je", "en", ["Jersey bean crock", "Guernsey gâche", "Jersey wonders", "Black butter", "Ormer", "Jersey Royal", "Conger soup", "Gâche mêlée"]),
    # Moldova (md=9!)
    ("md", "ro", ["Mămăligă", "Plăcintă", "Zeamă (supă)", "Sarmale", "Colțunași", "Babă neagră", "Mititei", "Tochitură", "Alivenci", "Brânză de burduf", "Poale-n brâu", "Învârtită"]),
    # Luxembourg (lu=10!)
    ("lu", "lb", ["Judd mat Gaardebounen", "Gromperekichelcher", "Bouneschlupp", "Kniddelen", "Rieslingspaschtéit", "Quetschentaart", "Kachkéis", "Kuddelfleck", "Träipen", "Boxemännchen", "F'rell am Rèisleck"]),
    ("lu", "fr", ["Judd mat Gaardebounen", "Gromperekichelcher", "Bouneschlupp", "Kniddelen", "Rieslingspaschtéit", "Quetschentaart", "Kachkéis"]),
    # Andorra (ad=11!)
    ("ad", "ca", ["Escudella i carn d'olla", "Trinxat", "Canelons", "Cargols a la llauna", "Coca masegada", "Truita de riu", "Civet de senglar", "Conill amb cargols", "Sopa de farigola", "Crema catalana"]),
    # Gibraltar (gi=13!)
    ("gi", "es", ["Calentita", "Panissa", "Torta de acelgas", "Rosto", "Hornazo", "Rolitos", "Fideos al horno", "Japonés (dulce)", "Profiteroles", "Gazpacho"]),
    # Slovenia (si=13!)
    ("si", "sl", ["Idrijski žlikrofi", "Kranjska klobasa", "Potica", "Štruklji", "Jota", "Prekmurska gibanica", "Bograč", "Kremna rezina", "Ričet", "Ajdovi žganci", "Matevž", "Belokranjska pogača", "Prleška tünka"]),
    # Bosnia (ba=14!)
    ("ba", "bs", ["Ćevapi", "Burek", "Begova čorba", "Sogan-dolma", "Bosanski lonac", "Klepe", "Tufahija", "Zeljanica", "Sirnica", "Kljukuša", "Hurmašice", "Japrak"]),
    # Latvia (lv=14!)
    ("lv", "lv", ["Pelēkie zirņi ar speķi", "Speķrauši", "Sklandrausis", "Aukstā zupa", "Rupjmaizes kārtojums", "Frikadeļu zupa", "Rasols", "Biešu zupa", "Kāpostu zupa", "Pankūkas", "Jāņu siers"]),
    # Estonia (ee=36)
    ("ee", "et", ["Mulgikapsad", "Mulgipuder", "Verivorst", "Kama", "Kiluvõileib", "Kringel", "Vastlakukkel", "Rosolje", "Hernesupp", "Seljanka", "Kohuke", "Kapsarullid", "Sült"]),
    # Lithuania (lt=40)
    ("lt", "lt", ["Cepelinai", "Šaltibarščiai", "Kugelis", "Vėdarai", "Šakotis", "Kibinai", "Balandėliai", "Tinginys", "Žemaičių blynai", "Skilandis", "Koldūnai"]),
    # Azerbaijan (az=23!)
    ("az", "az", ["Şah plov", "Qutab", "Düşbərə", "Ləvəngi", "Piti", "Dovğa", "Dolma", "Lülə kabab", "Bozbaş", "Küftə bozbaş", "Xəngəl", "Şəkərbura", "Paxlava", "Kükü", "Qovurma"]),
    # Armenia (am=62)
    ("am", "hy", ["Խորոված", "Մանթի", "Ժենգյալով հաց", "Տոլմա", "Հարիսա", "Խաշ", "Սպաս", "Գաթա", "Ղափամա", "Բաստուրմա", "Լահմաջո", "Քյուֆթա"]),
    # Malta (mt=46)
    ("mt", "mt", ["Stuffat tal-fenek", "Pastizzi", "Timpana", "Aljotta", "Bragioli", "Lampuki", "Kapunata", "Imqaret", "Ftira", "Bigilla", "Qassatat"]),
    # Cyprus (cy=46)
    ("cy", "el", ["Χαλλούμι", "Σεφταλιά", "Αφέλια", "Κουπέπια", "Κλέφτικο", "Κολοκάσι", "Φλαούνα", "Τραχανάς", "Μαχαλεπί", "Πουρέκια", "Σούβλα"]),
    # Corsica (fr_corsica=15!)
    ("fr_corsica", "fr", ["Veau aux olives", "Civet de sanglier", "Fiadone", "Brocciu", "Pulenda", "Aziminu", "Migliacci", "Storzapreti", "Canistrelli", "Figatellu", "Soupe corse"]),
    # Azores (pt_azores=12!)
    ("pt_azores", "pt", ["Cozido das Furnas", "Alcatra", "Bolo lêvedo", "Queijadas da Vila", "Lapas grelhadas", "Polvo guisado", "Sopa do Espírito Santo", "Massa sovada", "Dona Amélia"]),
    # Canary Islands (es_canary_islands=22!)
    ("es_canary_islands", "es", ["Papas arrugadas", "Mojo (salsa)", "Gofio escaldado", "Sancocho canario", "Ropa vieja", "Rancho canario", "Almogrote", "Conejo en salmorejo", "Bienmesabe", "Quesillo"]),
    # Wallonia (be_wallonia_ardennes=10!)
    ("be_wallonia_ardennes", "fr", ["Boulets à la liégeoise", "Gaufre de Liège", "Salade liégeoise", "Tarte au riz", "Flamiche dinantaise", "Cougnou", "Tarte au sucre", "Civet de marcassin", "Jambon d'Ardenne"]),
    # Poland thin leaves
    ("pl_gdansk_podlasie", "pl", ["Babka ziemniaczana", "Kartacze", "Kiszka ziemniaczana", "Sękacz", "Pierekaczewnik", "Śledź po kaszubsku", "Kołduny", "Bliny"]),
    ("pl_silesia_greater", "pl", ["Kluski śląskie", "Rolada śląska", "Modra kapusta", "Rogal świętomarciński", "Pyry z gzikiem", "Wodzionka", "Makówki", "Krupniok", "Czernina"]),
    ("pl_krakow_lesser", "pl", ["Obwarzanek krakowski", "Oscypek", "Kwaśnica", "Maczanka krakowska", "Pierogi ruskie", "Zapiekanka", "Sernik krakowski", "Żurek", "Moskole"]),
    # Ukraine thin leaf
    ("ua_galicia_lviv", "uk", ["Банош", "Бограч", "Львівський сирник", "Мачанка", "Грибна юшка", "Кремзлики", "Пляцок", "Деруни", "Вареники", "Голубці"]),
    # Sweden thin leaf
    ("se_skane_west", "sv", ["Räksmörgås", "Äggakaka", "Skånsk kalops", "Kroppkakor", "Spettekaka", "Fisksoppa", "Kräftskiva", "Skånsk äppelkaka", "Raggmunk"]),
    # Monaco & San Marino
    ("mc", "fr", ["Barbajuan", "Stocafi", "Fougasse monégasque", "Socca", "Pissaladière", "Pan bagnat", "Brandade de morue"]),
    ("sm", "it", ["Torta Tre Monti", "Piadina", "Bustrengo", "Passatelli", "Strozzapreti", "Cappelletti", "Fagioli con le cotiche", "Nidi di rondine"]),
]


# ---------------------------------------------------------------------------
# 4. Stage Implementations
# ---------------------------------------------------------------------------

def search_portal_urls(fetcher: PoliteFetcher, portal: str, query: str) -> List[str]:
    q_enc = quote_plus(query)
    q_path = quote(query.replace(" ", "-"))
    urls: List[str] = []
    if portal == "gutekueche_ch":
        r = fetcher.get(f"https://www.gutekueche.ch/suche?s={q_enc}")
        if r:
            hits = re.findall(r'href="(/[^"\']+-rezept-\d+|https://www\.gutekueche\.ch/[^"\']+-rezept-\d+)"', r.text)
            urls = [urljoin("https://www.gutekueche.ch", h) for h in hits]
    elif portal == "marmiton":
        r = fetcher.get(f"https://www.marmiton.org/recettes/recherche.aspx?aqt={q_enc}")
        if r:
            hits = re.findall(r'href="(https://www\.marmiton\.org/recettes/recette_[^"\']+\.aspx|/recettes/recette_[^"\']+\.aspx)"', r.text)
            urls = [urljoin("https://www.marmiton.org", h) for h in hits]
    elif portal == "giallo":
        r = fetcher.get(f"https://www.giallozafferano.it/ricerca-ricette/{quote(query)}/")
        if r:
            urls = re.findall(r'https://ricette\.giallozafferano\.it/[A-Za-z0-9_-]+\.html', r.text)
    elif portal == "toprecepty":
        r = fetcher.get(f"https://www.toprecepty.cz/vyhledavani.php?hledat={q_enc}")
        if r:
            hits = re.findall(r'href="(/recept/\d+-[^"\']+/|https://www\.toprecepty\.cz/recept/\d+-[^"\']+/)"', r.text)
            urls = [urljoin("https://www.toprecepty.cz", h) for h in hits]
    elif portal == "varecha":
        r = fetcher.get(f"https://varecha.pravda.sk/vyhladavanie/?q={q_enc}")
        if r:
            hits = re.findall(r'href="(/recepty/[^"\']+-recept\.html|https://varecha\.pravda\.sk/recepty/[^"\']+-recept\.html)"', r.text)
            urls = [urljoin("https://varecha.pravda.sk", h) for h in hits]
    elif portal == "nosalty":
        r = fetcher.get(f"https://www.nosalty.hu/kereses/recept/{quote(query)}")
        if r:
            hits = re.findall(r'href="(/recept/[a-z0-9-]+)"', r.text)
            urls = [urljoin("https://www.nosalty.hu", h) for h in hits if len(h) > 10]
    elif portal == "gotvach":
        r = fetcher.get(f"https://recepti.gotvach.bg/?kw={q_enc}")
        if r:
            urls = re.findall(r'https://recepti\.gotvach\.bg/r-\d+-[^"\'\s<>]+', r.text)
    elif portal == "coolinarika":
        r = fetcher.get(f"https://www.coolinarika.com/pretrazivanje/?upit={q_enc}")
        if r:
            hits = re.findall(r'href="(/recept/[a-z0-9-]+-[a-f0-9-]{36})"', r.text)
            urls = [urljoin("https://www.coolinarika.com", h) for h in hits]
    return list(dict.fromkeys(u for u in urls if not BAD_URL_RE.search(u)))


PORTAL_LANG = {
    "gutekueche_ch": "de",
    "marmiton": "fr",
    "giallo": "it",
    "toprecepty": "cs",
    "varecha": "sk",
    "nosalty": "hu",
    "gotvach": "bg",
    "coolinarika": "hr",
}


def fetch_sitemap_urls(fetcher: PoliteFetcher, sitemap_url: str, max_sub: int = 4) -> List[str]:
    xml = fetcher.get_xml(sitemap_url)
    if not xml:
        return []
    locs = re.findall(r"<loc>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</loc>", xml)
    if "<sitemapindex" in xml[:2500]:
        # Prefer recipe/post sitemaps
        preferred = [
            u
            for u in locs
            if any(
                k in u.lower()
                for k in ("recipe", "recept", "ricett", "receit", "rezept", "gerecht", "post-sitemap", "wp-sitemap-posts")
            )
            and not any(bad in u.lower() for bad in ("tag", "category", "author", "page-sitemap", "video", "image"))
        ]
        chosen = (preferred or locs)[:max_sub]
        all_urls: List[str] = []
        for sub in chosen:
            sub_xml = fetcher.get_xml(sub.strip())
            if sub_xml:
                all_urls.extend(re.findall(r"<loc>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</loc>", sub_xml))
        return all_urls
    return locs


# Local-language Wikipedia / Wikibooks Extractor
INFOBOX_ING_KEYS = re.compile(
    r"^\s*\|\s*(?:main_ingredient|ingredients?|minor_ingredient|основные\s*ингредиенты|ингредиенты|"
    r"основные\s*компоненты|возможные\s*компоненты|компоненты|состав|"
    r"інгредієнти|складники|склад|інгрэдыенты|асноўныя\s*інгрэдыенты|асноўныя\s*кампаненты|"
    r"zutaten|hauptzutaten|ingrédients?|ingredienti|ingredientes|składniki|suroviny|összetevők|ingrediente|съставки|"
    r"υλικά|sastojci|состојки|përbërësit|tərkibi|ბաղադրիչები|ინგრედიენტები|բաղադրիչներ|"
    r"ingredienser|ingrediënten|ainekset|hráefni|sastāvdaļas|ingredientai|koostisosad|osagaiak)"
    r"\s*=\s*(.+)$",
    re.I | re.M,
)

WIKI_ING_SECTION_RE = re.compile(
    r"==+\s*(?:Ingredients?|Zutaten|Ingrédients?|Ingredienti|Ingredientes|Składniki|"
    r"Ингредиенты|Інгредієнти|Состав|Приготовление|Приготування|Sastojci|Состојки|"
    r"Përbërësit|Tərkibi|ინგრედიენტები|Բաղադրիչներ|Ingredienser|Ingrediënten|Ainekset|"
    r"Suroviny|Hozzávalók|Ingrediente|Продукти|Υλικά|Osagaiak|Sastāvdaļas|Ingredientai|Koostisosad)\s*==+\s*\n(.*?)(?:\n==|\Z)",
    re.I | re.S,
)


def strip_wikitext(s: str) -> str:
    txt = s or ""
    txt = re.sub(r"<ref[^>]*>.*?</ref>", " ", txt, flags=re.S | re.I)
    txt = re.sub(r"<ref[^/]*/>", " ", txt, flags=re.I)
    txt = re.sub(r"<!--.*?-->", " ", txt, flags=re.S)
    # Unwrap [[target|label]] -> label, [[target]] -> target
    txt = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", txt)
    # Remove file/image links and templates
    txt = re.sub(r"\{\{[^{}]*\}\}", " ", txt)
    txt = re.sub(r"\{\{[^{}]*\}\}", " ", txt)
    txt = re.sub(r"'''?", "", txt)
    txt = re.sub(r"<br\s*/?>", ", ", txt, flags=re.I)
    txt = strip_tags(txt)
    return re.sub(r"\s+", " ", txt).strip()


def extract_ingredients_from_wikitext(wikitext: str) -> List[str]:
    ings: List[str] = []
    # 1. Check Wikibooks / section bullet list
    m_sec = WIKI_ING_SECTION_RE.search(wikitext)
    if m_sec:
        block = m_sec.group(1)
        bullets = re.findall(r"^[*#]\s*(.+)$", block, re.M)
        for b in bullets[:25]:
            s = strip_wikitext(b)
            if 2 <= len(s) <= 120:
                ings.append(s)

    # 2. Check Infobox main_ingredient / ingredients fields
    if len(ings) < 3:
        for m in INFOBOX_ING_KEYS.finditer(wikitext[:6000]):
            val = m.group(1)
            # Also grab continuation lines starting with * or , if multi-line
            val_clean = strip_wikitext(val)
            parts = re.split(r"[,;•/\n]+|\s+и\s+|\s+і\s+|\s+und\s+|\s+et\s+|\s+e\s+|\s+y\s+|\s+i\s+|\s+and\s+|\s+og\s+|\s+och\s+|\s+ja\s+", val_clean)
            for p in parts:
                p = p.strip(" .:-–—()[]")
                if 2 <= len(p) <= 60 and not p.isdigit():
                    ings.append(p)

    return clean_local_ingredients(ings)


def fetch_wiki_article(
    fetcher: PoliteFetcher,
    lang: str,
    query: str,
    project: str = "wikipedia",
) -> Optional[Dict[str, Any]]:
    api = f"https://{lang}.{project}.org/w/api.php"
    wiki_headers = {"User-Agent": WIKI_UA}
    # First resolve exact or top search title
    r_s = fetcher.get(
        api,
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": 2,
            "format": "json",
        },
        headers=wiki_headers,
        timeout=8.0,
    )
    if not r_s:
        return None
    try:
        hits = r_s.json().get("query", {}).get("search", [])
    except Exception:
        return None
    if not hits:
        return None

    for hit in hits[:2]:
        page_title = hit.get("title", "")
        if not page_title:
            continue
        r_p = fetcher.get(
            api,
            params={
                "action": "query",
                "titles": page_title,
                "prop": "revisions|extracts|langlinks|info",
                "rvprop": "content",
                "rvslots": "main",
                "exintro": 1,
                "explaintext": 1,
                "exsentences": 2,
                "lllang": "en",
                "inprop": "url",
                "redirects": 1,
                "format": "json",
            },
            headers=wiki_headers,
            timeout=9.0,
        )
        if not r_p:
            continue
        try:
            pages = r_p.json().get("query", {}).get("pages", {})
        except Exception:
            continue
        for page in pages.values():
            if "missing" in page:
                continue
            revs = page.get("revisions", [])
            if not revs:
                continue
            wikitext = revs[0].get("slots", {}).get("main", {}).get("*", "") or revs[0].get("*", "")
            if not wikitext:
                continue
            ings = extract_ingredients_from_wikitext(wikitext)
            if len(ings) < 3:
                continue
            raw_title = page.get("title", "")
            # Strip Wikibooks prefix like "Kochbuch/ " or "Livre de cuisine/"
            if "/" in raw_title:
                raw_title = raw_title.rsplit("/", 1)[-1].strip()
            # Strip disambiguation parens like "Махан (суп)"
            raw_title = re.sub(r"\s*\([^)]{1,30}\)\s*$", "", raw_title).strip()
            clean_t = clean_local_title(raw_title)
            if not clean_t:
                continue
            en_hint = ""
            lls = page.get("langlinks", [])
            if lls and isinstance(lls, list):
                en_hint = re.sub(r"\s*\([^)]{1,30}\)\s*$", "", str(lls[0].get("*", ""))).strip()
            extract = clean_blurb(page.get("extract", ""), clean_t)
            if not extract or len(extract) < 15:
                extract = f"{clean_t}: " + ", ".join(ings[:5]) + "."
            full_url = page.get("fullurl") or f"https://{lang}.{project}.org/wiki/{quote(page.get('title', '').replace(' ', '_'))}"
            techs, fmt, is_veg = infer_techniques_and_format(clean_t, extract, ings)
            return {
                "title": clean_t,
                "en_title_hint": en_hint,
                "ingredients": ings,
                "blurb": extract,
                "source_lang": lang,
                "source_url": full_url,
                "source_site": f"{lang}.{project}.org",
                "cook_minutes": None,
                "techniques": techs,
                "format": fmt,
                "vegetarian": is_veg,
            }
    return None


# ---------------------------------------------------------------------------
# 5. Main Orchestrator
# ---------------------------------------------------------------------------

class EuropeanHarvester:
    def __init__(self, max_per_leaf_thin: int = 20, max_per_leaf_full: int = 8):
        self.leaves, self.atlas_counts = load_europe_leaves()
        self.max_per_leaf_thin = max_per_leaf_thin
        self.max_per_leaf_full = max_per_leaf_full
        self.fetcher = PoliteFetcher(min_delay=0.25, timeout=6.5)
        self._lock = threading.Lock()
        self.records: List[Dict[str, Any]] = []
        self.seen_urls: Set[str] = set()
        self.seen_leaf_titles: Set[Tuple[str, str]] = set()
        self.seen_global_titles: Set[str] = set()
        self.leaf_counts: collections.Counter = collections.Counter()
        self.lang_counts: collections.Counter = collections.Counter()
        self.site_counts: collections.Counter = collections.Counter()

    def leaf_cap(self, leaf_id: str) -> int:
        cnt = self.atlas_counts.get(leaf_id, 0)
        if cnt < 25:
            return self.max_per_leaf_thin
        if cnt < 50:
            return 12
        return self.max_per_leaf_full

    def leaf_needs_more(self, leaf_id: str) -> bool:
        return self.leaf_counts[leaf_id] < self.leaf_cap(leaf_id)

    def add_record(self, rec: Dict[str, Any], leaf_id: str, en_hint: str = "") -> bool:
        if leaf_id not in self.leaves:
            return False
        leaf = self.leaves[leaf_id]
        country_id = str(leaf.get("countryId") or leaf.get("iso2", "")).lower()

        # Pork firewall for Muslim-majority leaves
        if leaf_id in HALAL_LEAVES:
            blob = rec["title"] + " " + " ".join(rec["ingredients"])
            if PORK_MULTILINGUAL_RE.search(blob):
                return False

        title_k = norm_key(rec["title"])
        if len(title_k) < 3:
            return False

        with self._lock:
            if self.leaf_counts[leaf_id] >= self.leaf_cap(leaf_id):
                return False
            if rec["source_url"] in self.seen_urls:
                return False
            if (leaf_id, title_k) in self.seen_leaf_titles:
                return False
            # Avoid exact duplicate titles across different leaves too
            if title_k in self.seen_global_titles:
                return False

            final_rec = {
                "title": rec["title"],
                "en_title_hint": rec.get("en_title_hint") or en_hint or "",
                "ingredients": rec["ingredients"],
                "blurb": rec["blurb"],
                "leaf_id": leaf_id,
                "country_id": country_id,
                "source_lang": rec["source_lang"],
                "source_url": rec["source_url"],
                "source_site": rec["source_site"],
                "cook_minutes": rec.get("cook_minutes"),
                "techniques": rec.get("techniques") or [],
                "format": rec.get("format") or "main",
                "vegetarian": rec.get("vegetarian"),
            }
            self.records.append(final_rec)
            self.seen_urls.add(rec["source_url"])
            self.seen_leaf_titles.add((leaf_id, title_k))
            self.seen_global_titles.add(title_k)
            self.leaf_counts[leaf_id] += 1
            self.lang_counts[final_rec["source_lang"]] += 1
            self.site_counts[final_rec["source_site"]] += 1
            if len(self.records) % 100 == 0:
                print(
                    f"  [progress] {len(self.records)} recipes | {len(self.leaf_counts)} leaves | {len(self.lang_counts)} langs",
                    flush=True,
                )
            return True

    def run_stage1_portals(self) -> None:
        print("\n=== Stage 1: Direct Native-Language Search Portals ===", flush=True)
        # Round-robin interleave tasks across portals so all 8 domains work in parallel!
        portal_queues = {
            p: [(p, lid, q, eh) for lid, q, eh in items if lid in self.leaves]
            for p, items in PORTAL_SEARCH_PLAN.items()
        }
        tasks: List[Tuple[str, str, str, str]] = []
        max_len = max((len(v) for v in portal_queues.values()), default=0)
        for i in range(max_len):
            for p in portal_queues:
                if i < len(portal_queues[p]):
                    tasks.append(portal_queues[p][i])

        def worker(task: Tuple[str, str, str, str]) -> int:
            portal, leaf_id, query, en_hint = task
            if not self.leaf_needs_more(leaf_id):
                return 0
            urls = search_portal_urls(self.fetcher, portal, query)
            if not urls:
                return 0
            added = 0
            lang = PORTAL_LANG[portal]
            # Refine language for coolinarika per leaf
            if portal == "coolinarika":
                lang = {"ba": "bs", "me": "sr", "rs": "sr", "hr": "hr"}.get(leaf_id, "hr")
            # Take top 2-3 recipes per query for diversity
            per_query_cap = 3 if self.atlas_counts.get(leaf_id, 0) < 25 else 2
            for u in urls[:4]:
                if added >= per_query_cap or not self.leaf_needs_more(leaf_id):
                    break
                if u in self.seen_urls:
                    continue
                resp = self.fetcher.get(u)
                if not resp:
                    continue
                rec = extract_recipe_from_html(resp.text, u, lang)
                if rec and self.add_record(rec, leaf_id, en_hint=en_hint):
                    added += 1
            return added

        with ThreadPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(worker, t) for t in tasks]
            for f in as_completed(futs):
                _ = f.result()

        print(f"Stage 1 done: {len(self.records)} total records across {len(self.leaf_counts)} leaves", flush=True)

    def run_stage2_povarenok_and_caucasus(self) -> None:
        print("\n=== Stage 2: Native Regional Kitchen Categories (povarenok.ru, iamcook.ru, kulinaria.ge) ===", flush=True)

        def crawl_povarenok(item: Tuple[str, str, int, int]) -> int:
            leaf_id, base_url, max_pages, max_recs = item
            if leaf_id not in self.leaves or not self.leaf_needs_more(leaf_id):
                return 0
            rec_urls: List[str] = []
            for pg in range(1, max_pages + 1):
                url = base_url if pg == 1 else f"{base_url}~{pg}/"
                r = self.fetcher.get(url)
                if not r:
                    break
                found = re.findall(r"https://www\.povarenok\.ru/recipes/show/\d+/", r.text)
                for u in found:
                    if u not in rec_urls:
                        rec_urls.append(u)
                if len(rec_urls) >= max_recs * 2:
                    break
            added = 0
            for u in rec_urls:
                if added >= max_recs or not self.leaf_needs_more(leaf_id):
                    break
                if u in self.seen_urls:
                    continue
                r = self.fetcher.get(u)
                if not r:
                    continue
                rec = extract_recipe_from_html(r.text, u, "ru")
                if rec and self.add_record(rec, leaf_id):
                    added += 1
            return added

        # Also crawl iamcook.ru/country/ pages for thin leaves
        IAMCOOK_COUNTRIES = [
            ("by", "https://www.iamcook.ru/country/belorussia", 14),
            ("ru_caucasus_black_sea", "https://www.iamcook.ru/country/osetia", 14),
            ("ru_tatarstan_volga", "https://www.iamcook.ru/country/tatar", 14),
            ("md", "https://www.iamcook.ru/country/moldavia", 14),
            ("az", "https://www.iamcook.ru/country/azerbaijan", 12),
            ("lv", "https://www.iamcook.ru/country/latvia", 10),
            ("ee", "https://www.iamcook.ru/country/estonia", 10),
            ("ge_imereti_west", "https://www.iamcook.ru/country/georgia", 10),
        ]

        def crawl_iamcook(item: Tuple[str, str, int]) -> int:
            leaf_id, url, max_recs = item
            if leaf_id not in self.leaves or not self.leaf_needs_more(leaf_id):
                return 0
            r = self.fetcher.get(url)
            if not r:
                return 0
            hits = list(dict.fromkeys(re.findall(r'href="(/showrecipe/\d+)"', r.text)))
            added = 0
            for h in hits[: max_recs * 2]:
                if added >= max_recs or not self.leaf_needs_more(leaf_id):
                    break
                ru = urljoin("https://www.iamcook.ru", h)
                if ru in self.seen_urls:
                    continue
                rp = self.fetcher.get(ru)
                if not rp:
                    continue
                rec = extract_recipe_from_html(rp.text, ru, "ru")
                if rec and self.add_record(rec, leaf_id):
                    added += 1
            return added

        # Also crawl kulinaria.ge Georgian categories
        def crawl_kulinaria_ge() -> int:
            r = self.fetcher.get("https://kulinaria.ge/receptebi/")
            if not r:
                return 0
            cat_links = list(dict.fromkeys(re.findall(r'href="(/receptebi/cat/[^"]+)"', r.text)))
            rec_links: List[str] = list(dict.fromkeys(re.findall(r'href="(/receptebi/[^"/]+-\d+/)"', r.text)))
            for cl in cat_links[:6]:
                rc = self.fetcher.get(urljoin("https://kulinaria.ge", cl))
                if rc:
                    for rl in re.findall(r'href="(/receptebi/[^"/]+-\d+/)"', rc.text):
                        if rl not in rec_links:
                            rec_links.append(rl)
            added = 0
            for rl in rec_links[:40]:
                u = urljoin("https://kulinaria.ge", rl)
                if u in self.seen_urls:
                    continue
                rp = self.fetcher.get(u)
                if not rp:
                    continue
                rec = extract_recipe_from_html(rp.text, u, "ka")
                if not rec:
                    continue
                t = rec["title"].lower()
                if any(k in t for k in ("კუბდარ", "თაშმიჯაბ", "ჭვიშტარ", "სვან")):
                    lid = "ge_svaneti_highlands"
                elif any(k in t for k in ("აჭარ", "აჩმა", "ბორანო", "სინორ")):
                    lid = "ge_adjara_black_sea"
                elif any(k in t for k in ("იმერ", "მეგრ", "ელარჯ", "ღომ", "საცივ", "გებჟალ", "კუჭმაჭ", "შქმერ", "ხარჩო")):
                    lid = "ge_imereti_west"
                else:
                    lid = "ge_tbilisi_kakheti"
                if self.add_record(rec, lid):
                    added += 1
            return added

        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(crawl_povarenok, item) for item in POVARENOK_KITCHENS]
            futs.extend(ex.submit(crawl_iamcook, item) for item in IAMCOOK_COUNTRIES)
            futs.append(ex.submit(crawl_kulinaria_ge))
            for f in as_completed(futs):
                _ = f.result()

        print(f"Stage 2 done: {len(self.records)} total records across {len(self.leaf_counts)} leaves", flush=True)

    def run_stage3_sitemaps(self) -> None:
        print("\n=== Stage 3: Local-Language XML Sitemap Crawlers ===", flush=True)

        def crawl_one_sitemap(
            cfg: Tuple[str, str, str, str, List[Tuple[str, str]], Optional[str], int]
        ) -> Tuple[str, int]:
            site_name, lang, sm_url, url_filter, leaf_rules, default_leaf, max_fetch = cfg
            urls = fetch_sitemap_urls(self.fetcher, sm_url, max_sub=4)
            if not urls:
                return (site_name, 0)

            url_re = re.compile(url_filter, re.I)
            compiled_rules = [(lid, re.compile(pat, re.I)) for lid, pat in leaf_rules if lid in self.leaves]

            # Match URLs to leaves, prioritizing thin leaves first!
            buckets: Dict[str, List[str]] = collections.defaultdict(list)
            fallback_pool: List[str] = []
            for raw_u in urls:
                u = raw_u.strip()
                if not url_re.search(u) or BAD_URL_RE.search(u):
                    continue
                slug = fold_ascii(unquote(urlparse(u).path))
                matched = False
                for lid, pat in compiled_rules:
                    if pat.search(slug) or pat.search(unquote(u).lower()):
                        buckets[lid].append(u)
                        matched = True
                        break
                if not matched and default_leaf and default_leaf in self.leaves:
                    fallback_pool.append(u)

            # Build prioritized fetch queue: thin leaves first, round-robin across matched leaves
            ordered_leaves = sorted(
                buckets.keys(),
                key=lambda lid: (self.atlas_counts.get(lid, 0), self.leaf_counts[lid]),
            )
            queue: List[Tuple[str, str]] = []
            # Take up to 16 candidates per thin leaf, 8 per normal leaf
            for lid in ordered_leaves:
                take = 18 if self.atlas_counts.get(lid, 0) < 25 else 10
                for u in buckets[lid][:take]:
                    queue.append((lid, u))
            if default_leaf and len(queue) < max_fetch:
                need = max_fetch - len(queue)
                step = max(1, len(fallback_pool) // max(1, need))
                for u in fallback_pool[::step][:need]:
                    queue.append((default_leaf, u))

            added = 0
            fetched = 0
            for lid, u in queue:
                if fetched >= max_fetch or added >= max_fetch:
                    break
                if not self.leaf_needs_more(lid):
                    continue
                if u in self.seen_urls:
                    continue
                fetched += 1
                r = self.fetcher.get(u)
                if not r:
                    continue
                rec = extract_recipe_from_html(r.text, u, lang)
                if rec and self.add_record(rec, lid):
                    added += 1
            return (site_name, added)

        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(crawl_one_sitemap, cfg) for cfg in SITEMAP_SOURCES]
            for f in as_completed(futs):
                name, cnt = f.result()
                if cnt > 0:
                    print(f"  [sitemap] {name:24s} -> +{cnt} recipes", flush=True)

        print(f"Stage 3 done: {len(self.records)} total records across {len(self.leaf_counts)} leaves", flush=True)

    def run_stage4_wikibooks_and_wikipedia(self) -> None:
        print("\n=== Stage 4: Local-Language Wikibooks & Wikipedia (Thin-Leaf Gap Filler) ===", flush=True)

        # 4A: Curated local-language Wikipedia queries for all thin leaves & rare territories
        tasks: List[Tuple[str, str, str]] = []
        for leaf_id, wlang, queries in WIKI_LOCAL_QUERIES:
            if leaf_id not in self.leaves:
                continue
            for q in queries:
                tasks.append((leaf_id, wlang, q))

        def wiki_worker(task: Tuple[str, str, str]) -> int:
            leaf_id, wlang, query = task
            # Only fill leaves still below a healthy local-language floor
            floor = 18 if self.atlas_counts.get(leaf_id, 0) < 25 else 8
            if self.leaf_counts[leaf_id] >= floor:
                return 0
            # Try Wikibooks first for languages with active cookbooks, then Wikipedia
            rec = None
            if wlang in ("de", "fr", "it", "es", "pt", "nl", "pl", "ru", "sv", "hu", "fi", "uk", "ca", "eu"):
                rec = fetch_wiki_article(self.fetcher, wlang, query, project="wikibooks")
            if not rec:
                rec = fetch_wiki_article(self.fetcher, wlang, query, project="wikipedia")
            if rec and self.add_record(rec, leaf_id):
                return 1
            return 0

        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(wiki_worker, t) for t in tasks]
            for f in as_completed(futs):
                _ = f.result()

        # 4B: Second pass — any European leaf STILL with < 4 harvested records, search its iconicDishes on local Wikipedia!
        COUNTRY_TO_WIKILANG = {
            "at": "de", "de": "de", "li": "de", "ch": "de", "lu": "lb",
            "fr": "fr", "mc": "fr", "be": "fr", "je": "fr",
            "it": "it", "sm": "it", "mt": "mt",
            "es": "es", "ad": "ca", "gi": "es", "pt": "pt",
            "nl": "nl", "gb": "en", "ie": "en",
            "se": "sv", "no": "no", "dk": "da", "fo": "fo", "fi": "fi", "is": "is",
            "pl": "pl", "cz": "cs", "sk": "sk", "hu": "hu",
            "ro": "ro", "md": "ro", "bg": "bg",
            "gr": "el", "cy": "el",
            "hr": "hr", "rs": "sr", "ba": "bs", "me": "sr", "si": "sl", "mk": "mk", "al": "sq", "xk": "sq",
            "lt": "lt", "lv": "lv", "ee": "et",
            "ua": "uk", "by": "be", "ru": "ru",
            "ge": "ka", "am": "hy", "az": "az",
        }
        LEAF_WIKILANG_OVERRIDE = {
            "ch_romandy_geneva": "fr",
            "ch_ticino": "it",
            "be_flanders": "nl",
            "es_catalonia": "ca",
            "es_basque": "eu",
        }

        fallback_tasks: List[Tuple[str, str, str]] = []
        for leaf_id, leaf in self.leaves.items():
            if self.leaf_counts[leaf_id] >= 5:
                continue
            cid = str(leaf.get("countryId", "")).lower()
            wlang = LEAF_WIKILANG_OVERRIDE.get(leaf_id) or COUNTRY_TO_WIKILANG.get(cid, "en")
            for dish in leaf.get("iconicDishes", [])[:8]:
                clean_q = re.sub(r"\([^)]*\)", "", dish).strip()
                fallback_tasks.append((leaf_id, wlang, clean_q))
                if wlang in ("fo", "lb", "mt", "be"):
                    # Also try secondary regional Wikipedia (da/de/it/ru)
                    sec = {"fo": "da", "lb": "de", "mt": "it", "be": "ru"}[wlang]
                    fallback_tasks.append((leaf_id, sec, clean_q))

        if fallback_tasks:
            print(f"  Stage 4B fallback sweep: {len(fallback_tasks)} queries for leaves < 5 records", flush=True)
            with ThreadPoolExecutor(max_workers=10) as ex:
                futs = [ex.submit(wiki_worker, t) for t in fallback_tasks]
                for f in as_completed(futs):
                    _ = f.result()

        print(f"Stage 4 done: {len(self.records)} total records across {len(self.leaf_counts)} leaves", flush=True)

    def load_existing(self, in_path: Path) -> int:
        if not in_path.exists():
            return 0
        loaded = 0
        with open(in_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                lid = rec.get("leaf_id", "")
                if lid not in self.leaves:
                    continue
                tk = norm_key(rec.get("title", ""))
                self.records.append(rec)
                self.seen_urls.add(rec.get("source_url", ""))
                self.seen_leaf_titles.add((lid, tk))
                self.seen_global_titles.add(tk)
                self.leaf_counts[lid] += 1
                self.lang_counts[rec.get("source_lang", "")] += 1
                self.site_counts[rec.get("source_site", "")] += 1
                loaded += 1
        print(f"Loaded {loaded} existing records across {len(self.leaf_counts)} leaves", flush=True)
        return loaded

    def run_stage5_gap_filler(self) -> None:
        print("\n=== Stage 5: Targeted Gap-Filler (Russian Regions, Italy, Ukraine, Croatia, Iceland, Baltics, Caucasus, Gibraltar) ===", flush=True)

        # 5A. russianfood.com search for all Russian hyperregions + Crimea + Adjara/Svaneti
        RUSSIANFOOD_QUERIES: List[Tuple[str, str, str]] = [
            # ru_altai_tuva (cnt=6)
            ("ru_altai_tuva", "боорсок", "Tuvan Boortsog"),
            ("ru_altai_tuva", "баурсак", "Altai Fried Dough"),
            ("ru_altai_tuva", "хушур", "Tuvan Crispy Khuushuur"),
            ("ru_altai_tuva", "оленина", "Altai Venison"),
            ("ru_altai_tuva", "облепиховый пирог", "Altai Sea Buckthorn Tart"),
            ("ru_altai_tuva", "кедровые орехи", "Altai Pine Nut Dish"),
            ("ru_altai_tuva", "гречневая каша с медом", "Altai Buckwheat Porridge"),
            ("ru_altai_tuva", "шурпа из баранины", "Tuvan Mutton Broth"),
            # ru_central_siberia (cnt=6)
            ("ru_central_siberia", "сугудай", "Yenisei Fish Sugudai"),
            ("ru_central_siberia", "сибирские пельмени", "Siberian Pelmeni"),
            ("ru_central_siberia", "сибирский борщ", "Siberian Borscht"),
            ("ru_central_siberia", "хариус", "Baked Yenisei Grayling"),
            ("ru_central_siberia", "пельмени с грибами", "Taiga Wild Mushroom Pelmeni"),
            ("ru_central_siberia", "уха из осетра", "Yenisei Sturgeon Ukha"),
            ("ru_central_siberia", "грибная икра", "Siberian Forest Mushroom Caviar"),
            # ru_don_kuban_south (cnt=6)
            ("ru_don_kuban_south", "донская уха", "Don River Tomato Ukha"),
            ("ru_don_kuban_south", "кубанский борщ", "Kuban Red Borscht"),
            ("ru_don_kuban_south", "кулеш", "Cossack Millet Kulesh"),
            ("ru_don_kuban_south", "фаршированный карп", "Don Stuffed Carp"),
            ("ru_don_kuban_south", "вареные раки", "Don Boiled Crayfish"),
            ("ru_don_kuban_south", "вареники с вишней", "Kuban Sour Cherry Vareniki"),
            ("ru_don_kuban_south", "кавардак", "Cossack Beef Stew"),
            # ru_golden_ring_tula (cnt=6)
            ("ru_golden_ring_tula", "пожарские котлеты", "Torzhok Pozharsky Cutlets"),
            ("ru_golden_ring_tula", "тульский пряник", "Tula Stamped Pryanik"),
            ("ru_golden_ring_tula", "пастила яблочная", "Belevskaya Apple Pastila"),
            ("ru_golden_ring_tula", "гурьевская каша", "Guriev Caramelized Porridge"),
            ("ru_golden_ring_tula", "калач", "Murom Kalach Bread"),
            ("ru_golden_ring_tula", "ботвинья", "Golden Ring Cold Herb Soup"),
            ("ru_golden_ring_tula", "расстегай", "Russian Open-Top Fish Pie"),
            # ru_kamchatka_chukotka (cnt=6)
            ("ru_kamchatka_chukotka", "тельное", "Kamchatka Salmon Telnoe"),
            ("ru_kamchatka_chukotka", "камчатский краб", "Kamchatka King Crab"),
            ("ru_kamchatka_chukotka", "тройная уха", "Triple-Fish Kamchatka Ukha"),
            ("ru_kamchatka_chukotka", "блины с красной икрой", "Kamchatka Red Caviar Blini"),
            ("ru_kamchatka_chukotka", "гребешки", "Baked Kamchatka Scallops"),
            ("ru_kamchatka_chukotka", "лосось запеченный", "Kamchatka Baked Wild Salmon"),
            ("ru_kamchatka_chukotka", "нерка", "Kamchatka Sockeye Salmon"),
            # ru_primorye_far_east (cnt=6)
            ("ru_primorye_far_east", "пян-се", "Vladivostok Pyan-Se Buns"),
            ("ru_primorye_far_east", "скоблянка", "Far East Skoblyanka"),
            ("ru_primorye_far_east", "папоротник", "Primorye Bracken Fern Stir-Fry"),
            ("ru_primorye_far_east", "кальмары по-корейски", "Vladivostok Spicy Squid"),
            ("ru_primorye_far_east", "салат с крабом", "Far East King Crab Salad"),
            ("ru_primorye_far_east", "птичье молоко", "Primorye Bird's Milk Cake"),
            ("ru_primorye_far_east", "морская капуста салат", "Primorye Kelp Salad"),
            # ru_yakutia_sakha (cnt=6)
            ("ru_yakutia_sakha", "индигирка", "Yakut Indigirka Fish Salad"),
            ("ru_yakutia_sakha", "строганина", "Arctic Frozen Stroganina"),
            ("ru_yakutia_sakha", "саламат", "Yakut Salamat Porridge"),
            ("ru_yakutia_sakha", "карась жареный", "Yakut Fried Crucian Carp"),
            ("ru_yakutia_sakha", "якутские лепешки", "Yakut Flatbreads"),
            ("ru_yakutia_sakha", "брусничный десерт", "Yakut Lingonberry Cream"),
            ("ru_yakutia_sakha", "уха из чира", "Sakha Whitefish Ukha"),
            # ru_kaliningrad_baltic (cnt=15)
            ("ru_kaliningrad_baltic", "кенигсбергские клопсы", "Konigsberger Klopse"),
            ("ru_kaliningrad_baltic", "марципан", "Konigsberg Marzipan"),
            ("ru_kaliningrad_baltic", "шпроты", "Baltic Sprat Rye Toast"),
            ("ru_kaliningrad_baltic", "камбала", "Baltic Flounder"),
            ("ru_kaliningrad_baltic", "уха из угря", "Kaliningrad Eel Soup"),
            ("ru_kaliningrad_baltic", "клопсы", "Konigsberg Caper Meatballs"),
            # ru_sakhalin_kurils (cnt=20)
            ("ru_sakhalin_kurils", "кукси", "Koryo-Saram Cold Kuksi Noodles"),
            ("ru_sakhalin_kurils", "хе из рыбы", "Sakhalin Fish Heh"),
            ("ru_sakhalin_kurils", "морковь по-корейски", "Spiced Korean Carrot Morkovcha"),
            ("ru_sakhalin_kurils", "кимчи", "Sakhalin Kimchi"),
            ("ru_sakhalin_kurils", "хе из кальмаров", "Sakhalin Spicy Squid Heh"),
            ("ru_sakhalin_kurils", "фунчоза", "Sakhalin Glass Noodle Salad"),
            # ru_st_petersburg (cnt=24)
            ("ru_st_petersburg", "корюшка", "Fried Neva Koryushka Smelt"),
            ("ru_st_petersburg", "пышки", "St. Petersburg Pyshki"),
            ("ru_st_petersburg", "кулебяка", "Salmon Coulibiac"),
            ("ru_st_petersburg", "рассольник ленинградский", "Leningrad Rassolnik"),
            ("ru_st_petersburg", "сельдь под шубой", "Herring Under a Fur Coat"),
            ("ru_st_petersburg", "бефстроганов", "St. Petersburg Beef Stroganoff"),
            # ru_moscow_central
            ("ru_moscow_central", "солянка мясная", "Moscow Meat Solyanka"),
            ("ru_moscow_central", "щи из квашеной капусты", "Russian Sauerkraut Shchi"),
            ("ru_moscow_central", "сырники", "Russian Farmer Cheese Syrniki"),
            ("ru_moscow_central", "окрошка на квасе", "Russian Kvass Okroshka"),
            ("ru_moscow_central", "холодец", "Russian Meat Aspic Kholodets"),
            # ua_crimea_tatar
            ("ua_crimea_tatar", "чебуреки", "Crimean Tatar Chebureki"),
            ("ua_crimea_tatar", "янтык", "Crimean Griddled Yantykh"),
            ("ua_crimea_tatar", "лагман", "Crimean Tatar Lagman"),
            ("ua_crimea_tatar", "шурпа", "Crimean Lamb Shurpa"),
            ("ua_crimea_tatar", "самса", "Crimean Tatar Samsa"),
            ("ua_crimea_tatar", "пахлава крымская", "Crimean Honey Baklava"),
            # ge_adjara_black_sea & ge_svaneti_highlands
            ("ge_adjara_black_sea", "хачапури по-аджарски", "Adjaruli Khachapuri"),
            ("ge_adjara_black_sea", "ачма", "Adjarian Layered Cheese Achma"),
            ("ge_adjara_black_sea", "чирбули", "Adjarian Walnut Egg Chirbuli"),
            ("ge_adjara_black_sea", "борано", "Adjarian Melted Cheese Borano"),
            ("ge_svaneti_highlands", "кубдари", "Svanetian Meat Pie Kubdari"),
            ("ge_svaneti_highlands", "чвиштари", "Svanetian Cheese Cornbread Chvishtari"),
            ("ge_svaneti_highlands", "ташмиджаби", "Svanetian Cheesy Potato Mash"),
            ("ge_svaneti_highlands", "мчади", "Georgian Cornbread Mchadi"),
        ]

        def rf_worker(item: Tuple[str, str, str]) -> int:
            lid, query, en_hint = item
            if lid not in self.leaves or not self.leaf_needs_more(lid):
                return 0
            r = self.fetcher.get(
                "https://www.russianfood.com/search/simple/index.php",
                params={"ssgrtype": "bytype", "sskw_title": query},
            )
            if not r:
                return 0
            rids = list(dict.fromkeys(re.findall(r"/recipes/recipe\.php\?rid=\d+", r.text)))
            added = 0
            cap = 3 if self.atlas_counts.get(lid, 0) < 25 else 2
            for path in rids[:5]:
                if added >= cap or not self.leaf_needs_more(lid):
                    break
                u = urljoin("https://www.russianfood.com", path)
                if u in self.seen_urls:
                    continue
                rp = self.fetcher.get(u)
                if not rp:
                    continue
                rec = extract_recipe_from_html(rp.text, u, "ru")
                if rec and self.add_record(rec, lid, en_hint=en_hint):
                    added += 1
            return added

        # 5B. Uncovered Italian regions on giallozafferano.it (fresh session, polite pace)
        ITALY_GAP = [
            ("it_sicily", "pasta alla norma", "Sicilian Pasta alla Norma"),
            ("it_sicily", "caponata siciliana", "Sicilian Eggplant Caponata"),
            ("it_sicily", "arancini di riso", "Sicilian Saffron Arancini"),
            ("it_sicily", "cannoli siciliani", "Sicilian Ricotta Cannoli"),
            ("it_tuscany", "ribollita", "Tuscan Ribollita Soup"),
            ("it_tuscany", "pappa al pomodoro", "Tuscan Tomato Bread Soup"),
            ("it_tuscany", "peposo", "Tuscan Black Pepper Beef"),
            ("it_tuscany", "cantucci", "Tuscan Almond Biscotti"),
            ("it_veneto", "baccala mantecato", "Venetian Whipped Salt Cod"),
            ("it_veneto", "sarde in saor", "Venetian Sweet-Sour Sardines"),
            ("it_veneto", "risi e bisi", "Venetian Rice and Peas"),
            ("it_veneto", "tiramisu", "Veneto Classic Tiramisu"),
            ("it_piedmont", "agnolotti", "Piedmontese Agnolotti"),
            ("it_piedmont", "bagna cauda", "Piedmontese Bagna Cauda"),
            ("it_piedmont", "vitello tonnato", "Piedmontese Vitello Tonnato"),
            ("it_piedmont", "brasato al barolo", "Piedmontese Barolo Beef"),
            ("it_lombardy", "pizzoccheri", "Valtellina Buckwheat Pizzoccheri"),
            ("it_lombardy", "risotto alla milanese", "Milanese Saffron Risotto"),
            ("it_lombardy", "ossobuco alla milanese", "Milanese Ossobuco"),
            ("it_lombardy", "cotoletta alla milanese", "Milanese Veal Cutlet"),
            ("it_rome_lazio", "cacio e pepe", "Roman Cacio e Pepe"),
            ("it_rome_lazio", "carbonara", "Roman Spaghetti alla Carbonara"),
            ("it_rome_lazio", "amatriciana", "Roman Bucatini all'Amatriciana"),
            ("it_rome_lazio", "saltimbocca alla romana", "Roman Saltimbocca"),
            ("emilia_romagna", "tortellini in brodo", "Bolognese Tortellini in Broth"),
            ("emilia_romagna", "ragu alla bolognese", "Bolognese Tagliatelle Ragu"),
            ("emilia_romagna", "gnocco fritto", "Modena Fried Dough Pillows"),
            ("emilia_romagna", "erbazzone", "Reggio Emilia Chard Pie"),
            ("neapolitan", "pasta e patate", "Neapolitan Pasta and Potatoes"),
            ("neapolitan", "pizza margherita", "Neapolitan Margherita Pizza"),
            ("neapolitan", "parmigiana di melanzane", "Neapolitan Eggplant Parmigiana"),
            ("neapolitan", "sfogliatelle", "Neapolitan Sfogliatelle"),
        ]

        def it_worker(item: Tuple[str, str, str]) -> int:
            lid, query, en_hint = item
            if lid not in self.leaves or not self.leaf_needs_more(lid):
                return 0
            urls = search_portal_urls(self.fetcher, "giallo", query)
            added = 0
            for u in urls[:3]:
                if added >= 2 or not self.leaf_needs_more(lid):
                    break
                if u in self.seen_urls:
                    continue
                rp = self.fetcher.get(u)
                if not rp:
                    continue
                rec = extract_recipe_from_html(rp.text, u, "it")
                if rec and self.add_record(rec, lid, en_hint=en_hint):
                    added += 1
            return added

        # 5C. New verified gap-filler sitemaps: Ukraine (shuba.life), Croatia (volim-meso.hr, recepti.hr),
        #     Iceland (alberteldar.com), Estonia (retseptisahtel.ee), Latvia (lindasvirtuve.lv)
        EXTRA_SITEMAPS: List[Tuple[str, str, str, str, List[Tuple[str, str]], Optional[str], int]] = [
            (
                "shuba.life",
                "uk",
                "https://shuba.life/sitemap.xml",
                r"/recipes/",
                [
                    ("ua_galicia_lviv", r"banosh|bograch|sirnik|syrnyk|lviv|karpat|hutsul|yushk|derun|plyatsok|kulesh|hrib|makivnyk|bigos|knedl"),
                    ("ua_odesa_black_sea", r"forshmak|odes|ikra|baklazhan|midii|brynza|mamalyg|tsimes|bichk"),
                    ("ua_crimea_tatar", r"cheburek|yantik|samsa|plov|lagman|shurpa|manti|pahlav|krim|tatar|dolma"),
                    ("ua_kyiv_central", r"borsh|varenik|pampushk|kotlet|golubts|okroshk|kapusnyak|solyank|holodets|zrazi|nalisnik"),
                ],
                "ua_kyiv_central",
                45,
            ),
            (
                "volim-meso.hr",
                "hr",
                "https://www.volim-meso.hr/sitemap_index.xml",
                r"volim-meso\.hr/[a-z0-9-]+/?$",
                [
                    ("hr", r"pasticad|strukl|sarma|gulas|peka|cobanac|cevapi|pljeskavic|burek|kolacic|svinjetin|junetin|janjetin|teletin|kobasic|brudet|rizot|salat|juha|varivo|kotlovin|kulen|prsut|dalmatin|istarsk|slavonsk|zagorsk"),
                ],
                "hr",
                25,
            ),
            (
                "alberteldar.com",
                "is",
                "https://alberteldar.com/sitemap_index.xml",
                r"alberteldar\.com/",
                [
                    ("is", r"supa|fisk|lamb|plokkfisk|kjotsup|bleikj|thorsk|skyr|klein|braud|kaka|ponnukok|humar|lax|silung|grautur|bollur|pottr|steik"),
                ],
                "is",
                28,
            ),
            (
                "retseptisahtel.ee",
                "et",
                "https://retseptisahtel.ee/sitemap_index.xml",
                r"retseptisahtel\.ee/[a-z0-9-]+/?$",
                [
                    ("et", r"mulgi|verivorst|kama|kilu|kringel|vastla|rosolje|hernesupp|seljanka|kapsa|supp|pirukas|kook|kartul|lobi|heering|lohe|kala|sealiha|pajaroog"),
                ],
                "et",
                25,
            ),
            (
                "lindasvirtuve.lv",
                "lv",
                "https://lindasvirtuve.lv/sitemap_index.xml",
                r"lindasvirtuve\.lv/",
                [
                    ("lv", r"zirn|pirag|sklandraus|auksta-zupa|rupjmaiz|kotlet|frikadel|rasol|biesu|kapost|pankuk|siers|silk|lasis|zupa|biezpien|kartupel|gulas"),
                ],
                "lv",
                25,
            ),
        ]

        # Note: retseptisahtel.ee maps to leaf_id "ee" (Estonia)! Fix leaf_id above cleanly:
        EXTRA_SITEMAPS[3] = (
            "retseptisahtel.ee",
            "et",
            "https://retseptisahtel.ee/sitemap_index.xml",
            r"retseptisahtel\.ee/[a-z0-9-]+/?$",
            [
                ("ee", r"mulgi|verivorst|kama|kilu|kringel|vastla|rosolje|hernesupp|seljanka|kapsa|supp|pirukas|kook|kartul|heering|lohe|kala|sealiha|pajaroog"),
            ],
            "ee",
            25,
        )

        def sm_worker(cfg: Tuple[str, str, str, str, List[Tuple[str, str]], Optional[str], int]) -> Tuple[str, int]:
            site_name, lang, sm_url, url_filter, leaf_rules, default_leaf, max_fetch = cfg
            urls = fetch_sitemap_urls(self.fetcher, sm_url, max_sub=4)
            if not urls:
                return (site_name, 0)
            url_re = re.compile(url_filter, re.I)
            compiled_rules = [(lid, re.compile(pat, re.I)) for lid, pat in leaf_rules if lid in self.leaves]
            buckets: Dict[str, List[str]] = collections.defaultdict(list)
            fallback_pool: List[str] = []
            for raw_u in urls:
                u = raw_u.strip()
                if not url_re.search(u) or BAD_URL_RE.search(u):
                    continue
                slug = fold_ascii(unquote(urlparse(u).path))
                matched = False
                for lid, pat in compiled_rules:
                    if pat.search(slug) or pat.search(unquote(u).lower()):
                        buckets[lid].append(u)
                        matched = True
                        break
                if not matched and default_leaf and default_leaf in self.leaves:
                    fallback_pool.append(u)
            queue: List[Tuple[str, str]] = []
            for lid in sorted(buckets.keys(), key=lambda x: self.atlas_counts.get(x, 0)):
                for u in buckets[lid][:16]:
                    queue.append((lid, u))
            if default_leaf and len(queue) < max_fetch:
                need = max_fetch - len(queue)
                step = max(1, len(fallback_pool) // max(1, need))
                for u in fallback_pool[::step][:need]:
                    queue.append((default_leaf, u))
            added = 0
            fetched = 0
            for lid, u in queue:
                if fetched >= max_fetch or added >= max_fetch:
                    break
                if not self.leaf_needs_more(lid) or u in self.seen_urls:
                    continue
                fetched += 1
                r = self.fetcher.get(u)
                if not r:
                    continue
                rec = extract_recipe_from_html(r.text, u, lang)
                if rec and self.add_record(rec, lid):
                    added += 1
            return (site_name, added)

        # 5D. Gibraltar Spanish/local + Lithuanian delfi.lt/receptai + improved Wikipedia for any remaining uncovered leaves
        def crawl_delfi_lt() -> int:
            if not self.leaf_needs_more("lt"):
                return 0
            r = self.fetcher.get("https://www.delfi.lt/receptai")
            if not r:
                return 0
            links = list(dict.fromkeys(re.findall(r'https://www\.delfi\.lt/receptai/[a-z0-9-]+-\d+', r.text)))
            added = 0
            for u in links[:20]:
                if not self.leaf_needs_more("lt") or u in self.seen_urls:
                    continue
                rp = self.fetcher.get(u)
                if not rp:
                    continue
                rec = extract_recipe_from_html(rp.text, u, "lt")
                if rec and self.add_record(rec, "lt"):
                    added += 1
            return added

        def crawl_gibraltar_es() -> int:
            if not self.leaf_needs_more("gi"):
                return 0
            added = 0
            # Search recetasgratis.net & marmiton.org (panisse/socca/calentita) & es.wikipedia.org
            for q, en_h in [
                ("faina de garbanzos", "Gibraltar Calentita Chickpea Bake"),
                ("panisse", "Gibraltar Fried Panissa"),
                ("torta de acelgas", "Gibraltar Swiss Chard Pie"),
                ("fideos al horno", "Gibraltar Baked Pasta"),
                ("hornazo", "Gibraltar Bollos de Hornasso"),
            ]:
                if not self.leaf_needs_more("gi"):
                    break
                # Try Spanish Wikipedia & French marmiton (for calentita/panisse/torta de acelgas)
                rec = fetch_wiki_article(self.fetcher, "es", q, project="wikipedia")
                if rec and self.add_record(rec, "gi", en_hint=en_h):
                    added += 1
            # Also try marmiton for calentita & panisse (authentic Mediterranean/Gibraltar heritage dishes)
            for q, en_h in [("calentita", "Gibraltar Calentita"), ("panisse", "Gibraltar Panissa")]:
                if not self.leaf_needs_more("gi"):
                    break
                for u in search_portal_urls(self.fetcher, "marmiton", q)[:2]:
                    if u in self.seen_urls:
                        continue
                    rp = self.fetcher.get(u)
                    if not rp:
                        continue
                    rec = extract_recipe_from_html(rp.text, u, "fr")
                    if rec and self.add_record(rec, "gi", en_hint=en_h):
                        added += 1
            return added

        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(rf_worker, item) for item in RUSSIANFOOD_QUERIES]
            futs.extend(ex.submit(it_worker, item) for item in ITALY_GAP)
            futs.extend(ex.submit(sm_worker, cfg) for cfg in EXTRA_SITEMAPS)
            futs.append(ex.submit(crawl_delfi_lt))
            futs.append(ex.submit(crawl_gibraltar_es))
            for f in as_completed(futs):
                res = f.result()
                if isinstance(res, tuple) and res[1] > 0:
                    print(f"  [gap-sitemap] {res[0]:22s} -> +{res[1]} recipes", flush=True)

        # 5E. Re-run improved Wikipedia infobox sweep ONLY for leaves still < 3 records
        still_thin = [lid for lid in self.leaves if self.leaf_counts[lid] < 3]
        if still_thin:
            print(f"  Stage 5E improved Wikipedia sweep for {len(still_thin)} leaves < 3: {still_thin}", flush=True)
            thin_set = set(still_thin)
            w_tasks = [(lid, wl, q) for lid, wl, qs in WIKI_LOCAL_QUERIES if lid in thin_set for q in qs]

            def w2(t: Tuple[str, str, str]) -> int:
                lid, wl, q = t
                if self.leaf_counts[lid] >= 6:
                    return 0
                rec = fetch_wiki_article(self.fetcher, wl, q, project="wikipedia")
                if rec and self.add_record(rec, lid):
                    return 1
                return 0

            with ThreadPoolExecutor(max_workers=10) as ex:
                for f in as_completed([ex.submit(w2, t) for t in w_tasks]):
                    _ = f.result()

        print(f"Stage 5 done: {len(self.records)} total records across {len(self.leaf_counts)} leaves", flush=True)

    def run_stage6_polish(self) -> None:
        print("\n=== Stage 6: Final Polish (Drop Sidebar Noise + Cover Last 5 Leaves to 130/130) ===", flush=True)
        # Remove known JS-sidebar off-topic entries from coolinarika.com
        OFF_TOPIC_RE = re.compile(r"\b(banana bred|kornfleks hrpice|studentski wok)\b", re.I)
        before = len(self.records)
        kept = []
        for r in self.records:
            if r.get("source_site") == "coolinarika.com" and OFF_TOPIC_RE.search(r.get("title", "")):
                continue
            kept.append(r)
        if len(kept) != before:
            self.records = kept
            self.leaf_counts = collections.Counter(r["leaf_id"] for r in self.records)
            self.lang_counts = collections.Counter(r["source_lang"] for r in self.records)
            self.site_counts = collections.Counter(r["source_site"] for r in self.records)
            print(f"  Removed {before - len(kept)} off-topic sidebar entries", flush=True)

        # 6A. povarenok.ru kitchens for hr (124), is (122), ru_moscow_central (101), ge_adjara_black_sea (93)
        POLISH_POVARENOK = [
            ("hr", "https://www.povarenok.ru/recipes/kitchen/124/", 2, 10, None),
            ("is", "https://www.povarenok.ru/recipes/kitchen/122/", 2, 10, None),
            ("ru_moscow_central", "https://www.povarenok.ru/recipes/kitchen/101/", 2, 10, None),
            ("ge_adjara_black_sea", "https://www.povarenok.ru/recipes/kitchen/93/", 4, 8, re.compile(r"аджар|ачма|борано|чирбул|хачапур", re.I)),
        ]
        for lid, base_url, max_pg, max_rec, title_filter in POLISH_POVARENOK:
            if lid not in self.leaves or not self.leaf_needs_more(lid):
                continue
            urls: List[str] = []
            for pg in range(1, max_pg + 1):
                u = base_url if pg == 1 else f"{base_url}~{pg}/"
                r = self.fetcher.get(u)
                if not r:
                    break
                for m in re.findall(r"https://www\.povarenok\.ru/recipes/show/\d+/", r.text):
                    if m not in urls:
                        urls.append(m)
            added = 0
            for u in urls:
                if added >= max_rec or not self.leaf_needs_more(lid):
                    break
                if u in self.seen_urls:
                    continue
                rp = self.fetcher.get(u)
                if not rp:
                    continue
                rec = extract_recipe_from_html(rp.text, u, "ru")
                if not rec:
                    continue
                if title_filter and not title_filter.search(rec["title"]):
                    continue
                if self.add_record(rec, lid):
                    added += 1
            print(f"  [polish-povarenok] {lid:22s} -> +{added}", flush=True)

        # 6B. Kaliningrad (ru_kaliningrad_baltic) via gutekueche.ch (Königsberger Klopse/Marzipan/Fleck/Aalsuppe/Sprotten) + russianfood.com
        KAL_DE = [
            ("ru_kaliningrad_baltic", "königsberger klopse", "Konigsberger Klopse in Caper Sauce"),
            ("ru_kaliningrad_baltic", "marzipan", "Konigsberg Baked Marzipan"),
            ("ru_kaliningrad_baltic", "heringssalat", "Baltic Herring Salad"),
            ("ru_kaliningrad_baltic", "scholle", "Baltic Pan-Fried Flounder"),
            ("ru_kaliningrad_baltic", "fischsuppe", "Baltic Amber Fish Soup"),
        ]
        kal_added = 0
        for lid, q, eh in KAL_DE:
            if not self.leaf_needs_more(lid):
                break
            for u in search_portal_urls(self.fetcher, "gutekueche_ch", q)[:2]:
                if u in self.seen_urls:
                    continue
                rp = self.fetcher.get(u)
                if not rp:
                    continue
                rec = extract_recipe_from_html(rp.text, u, "de")
                if rec and self.add_record(rec, lid, en_hint=eh):
                    kal_added += 1
        print(f"  [polish-kaliningrad] ru_kaliningrad_baltic -> +{kal_added}", flush=True)

        # 6C. Native Wikipedia in hr, is, ka, de for authentic native-language titles on hr/is/ge_adjara_black_sea/ru_kaliningrad_baltic/fo
        POLISH_WIKI = [
            ("hr", "hr", ["Pašticada", "Zagorski štrukli", "Soparnik", "Brudet", "Gregada", "Fritule", "Rožata", "Čobanac"]),
            ("is", "is", ["Plokkfiskur", "Kjötsúpa", "Hangikjöt", "Rúgbrauð", "Kleinur", "Skyr", "Flatkaka"]),
            ("ge_adjara_black_sea", "ka", ["აჭარული ხაჭაპური", "აჩმა", "ბორანო", "სინორი", "ჩირბული"]),
            ("ru_kaliningrad_baltic", "de", ["Königsberger Klopse", "Königsberger Fleck", "Königsberger Marzipan"]),
            ("fo", "da", ["Færøsk mad", "Knettir", "Skerpikjøt", "Ræst"]),
        ]
        for lid, wl, qs in POLISH_WIKI:
            for q in qs:
                if not self.leaf_needs_more(lid):
                    break
                rec = fetch_wiki_article(self.fetcher, wl, q, project="wikipedia")
                if rec:
                    self.add_record(rec, lid)

        print(f"Stage 6 done: {len(self.records)} total records across {len(self.leaf_counts)} leaves", flush=True)

    def write_output(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Sort stably by leaf_id, source_lang, title
        sorted_recs = sorted(self.records, key=lambda r: (r["leaf_id"], r["source_lang"], r["title"]))
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in sorted_recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        thin_leaves = [lid for lid in self.leaves if self.atlas_counts.get(lid, 0) < 25]
        thin_covered = [lid for lid in thin_leaves if self.leaf_counts[lid] > 0]
        thin_total = sum(self.leaf_counts[lid] for lid in thin_leaves)

        print("\n================ HARVEST SUMMARY ================", flush=True)
        print(f"Output file:        {out_path}", flush=True)
        print(f"Total recipes:      {len(sorted_recs)}", flush=True)
        print(f"Leaves covered:     {len(self.leaf_counts)} / {len(self.leaves)}", flush=True)
        print(f"Thin leaves (<25):  {len(thin_covered)} / {len(thin_leaves)} ({thin_total} recipes)", flush=True)
        print(f"Languages ({len(self.lang_counts)}):    {dict(self.lang_counts.most_common())}", flush=True)
        print(f"Top 15 sites:       {dict(self.site_counts.most_common(15))}", flush=True)
        missing = sorted(lid for lid in self.leaves if self.leaf_counts[lid] == 0)
        if missing:
            print(f"Uncovered leaves ({len(missing)}): {missing}", flush=True)
        print("=================================================", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest local-language European recipes for foodmap.lol V10")
    parser.add_argument("--out", type=Path, default=OUT_JSONL)
    parser.add_argument("--max-thin", type=int, default=20)
    parser.add_argument("--max-full", type=int, default=8)
    parser.add_argument("--supplement", action="store_true", help="Load existing JSONL and run Stage 5 gap-filler only")
    parser.add_argument("--polish", action="store_true", help="Load existing JSONL and run Stage 6 polish only")
    args = parser.parse_args()

    t0 = time.time()
    harvester = EuropeanHarvester(max_per_leaf_thin=args.max_thin, max_per_leaf_full=args.max_full)
    if args.polish:
        harvester.load_existing(args.out)
        harvester.run_stage6_polish()
    elif args.supplement:
        harvester.load_existing(args.out)
        harvester.run_stage5_gap_filler()
        harvester.run_stage6_polish()
    else:
        harvester.run_stage1_portals()
        harvester.run_stage2_povarenok_and_caucasus()
        harvester.run_stage3_sitemaps()
        harvester.run_stage4_wikibooks_and_wikipedia()
        harvester.run_stage5_gap_filler()
        harvester.run_stage6_polish()
    harvester.write_output(args.out)
    print(f"Elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
