#!/usr/bin/env python3
"""
foodmap.lol V10 — Local-Language Regional Recipe Harvester (MENA & Africa)

Owns:
  - ml/harvest_local_mena_africa.py
  - ml/raw/local_v10_mena_africa.jsonl

Harvests authentic, real-world regional food recipes written in their LOCAL LANGUAGES
across the Middle East, North Africa, and Sub-Saharan Africa (all 95 leaves in
ml/WORLD_HIERARCHY_V9.json with continent in {'middle_east', 'africa'}),
prioritizing thin leaves (<25 dishes in app/public/model/atlas.json).

Languages harvested from verified live public sources:
  - ar (Arabic): elwasfa.com (WP REST + JSON-LD), ar.wikibooks.org (Cookbook), ar.wikipedia.org
  - fa (Persian/Farsi): cookpad.com/ir (JSON-LD)
  - tr (Turkish): mmkocak/turkish-recipes-175K (HuggingFace JSONL)
  - he (Hebrew): Wissotsky/HebrewRecipes (HuggingFace Parquet JSON-LD)
  - fr (French for Francophone Africa, Maghreb & Indian Ocean):
       cookpad.com/fr (JSON-LD), marmiton.org (JSON-LD), fr.wikipedia.org
  - pt (Portuguese for Lusophone Africa): cookpad.com/pt & cookpad.com/br (JSON-LD), pt.wikipedia.org
  - es (Spanish for Equatorial Guinea): cookpad.com/es (JSON-LD)
  - sw (Swahili for East Africa): malkiawajiko.food.blog (WP.com REST),
       mapishiclassic.blogspot.com (Blogger), sw.wikipedia.org
  - af (Afrikaans for Southern Africa): novanews.co.za/rooirose (WP REST),
       boerekos-resepte.blogspot.com, af.wikipedia.org
  - am, so, ha, yo, mg (Amharic, Somali, Hausa, Yoruba, Malagasy):
       local-language Wikipedia MediaWiki API (full wikitext/extracts, >=4 real extracted ingredients)

Polite HTTP etiquette:
  - Clean User-Agent, streaming byte-capped fetches, timeout=(4, 8),
    per-host pacing (>=250ms), graceful skip on 401/403/404/429/503,
    zero CAPTCHA/auth bypass.
"""

from __future__ import annotations

import collections
import concurrent.futures
import html
import io
import json
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote, urlparse

import pandas as pd
import requests

ML_DIR = Path(__file__).resolve().parent
REPO_DIR = ML_DIR.parent
HIER_PATH = ML_DIR / "WORLD_HIERARCHY_V9.json"
ATLAS_PATH = REPO_DIR / "app" / "public" / "model" / "atlas.json"
OUT_JSONL = ML_DIR / "raw" / "local_v10_mena_africa.jsonl"

BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36"
)
WIKI_UA = "FoodmapCulinaryResearch/1.0 (https://foodmap.lol; research@foodmap.lol)"

HEADERS = {
    "User-Agent": BROWSER_UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ar,fa,tr,he,fr,pt,es,sw,af,en;q=0.8",
}
WIKI_HEADERS = {"User-Agent": WIKI_UA, "Accept": "application/json"}

_host_locks: Dict[str, threading.Lock] = collections.defaultdict(threading.Lock)
_host_last_req: Dict[str, float] = {}
_host_blocked: Dict[str, int] = collections.Counter()
_meta_lock = threading.Lock()


def polite_get(
    session: requests.Session,
    url: str,
    headers: Optional[Dict[str, str]] = None,
    timeout: Tuple[float, float] = (4.0, 8.0),
    max_bytes: int = 2_000_000,
    min_delay: float = 0.25,
) -> Tuple[int, str, str]:
    host = urlparse(url).netloc.lower()
    if _host_blocked.get(host, 0) >= 6:
        return 429, "", url

    with _meta_lock:
        lock = _host_locks[host]
    with lock:
        now = time.monotonic()
        last = _host_last_req.get(host, 0.0)
        wait = min_delay - (now - last)
        if wait > 0:
            time.sleep(wait)
        _host_last_req[host] = time.monotonic()

    try:
        r = session.get(
            url,
            headers=headers or HEADERS,
            timeout=timeout,
            allow_redirects=True,
            stream=True,
        )
        status = r.status_code
        final_url = r.url
        if status in (401, 403, 429, 503):
            r.close()
            _host_blocked[host] += 1
            return status, "", final_url
        if status != 200:
            r.close()
            return status, "", final_url
        chunks: List[bytes] = []
        total = 0
        for ch in r.iter_content(chunk_size=65536):
            if not ch:
                continue
            chunks.append(ch)
            total += len(ch)
            if total >= max_bytes:
                break
        r.close()
        raw = b"".join(chunks)
        enc = r.encoding or "utf-8"
        try:
            text = raw.decode(enc, errors="ignore")
        except Exception:
            text = raw.decode("utf-8", errors="ignore")
        low_head = text[:2000].lower()
        if "just a moment" in low_head and ("cloudflare" in low_head or "cf-browser-verification" in low_head):
            _host_blocked[host] += 3
            return 403, "", final_url
        return status, text, final_url
    except Exception:
        return 0, "", url


def load_mena_africa_hierarchy() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int]]:
    hier = json.loads(HIER_PATH.read_text(encoding="utf-8"))
    atlas = json.loads(ATLAS_PATH.read_text(encoding="utf-8"))
    atlas_counts = {k["id"]: int(k.get("dishCount", 0)) for k in atlas.get("kitchens", [])}
    regions = {r["id"]: r for r in hier.get("regions", [])}

    leaves: Dict[str, Dict[str, Any]] = {}
    for c in hier.get("countries", []):
        if c.get("continent") not in ("middle_east", "africa"):
            continue
        cid = c["id"].lower()
        iso2 = c.get("iso2", cid.upper()).lower()
        if c.get("childIds"):
            for rid in c["childIds"]:
                r = regions[rid]
                leaves[rid] = {
                    "leaf_id": rid,
                    "country_id": cid,
                    "iso2": iso2,
                    "continent": c["continent"],
                    "name": r["name"],
                    "country_name": c["name"],
                    "atlas_count": atlas_counts.get(rid, 0),
                }
        else:
            leaves[cid] = {
                "leaf_id": cid,
                "country_id": cid,
                "iso2": iso2,
                "continent": c["continent"],
                "name": c["name"],
                "country_name": c["name"],
                "atlas_count": atlas_counts.get(cid, 0),
            }
    return leaves, atlas_counts


# ---------------------------------------------------------------------------
# Strict Authenticity, Muslim Pork Guard & Cleaning Helpers
# ---------------------------------------------------------------------------

MUSLIM_COUNTRIES: Set[str] = {
    "ir", "tr", "sa", "ae", "kw", "qa", "bh", "om", "ye", "iq", "jo", "sy", "ps",
    "eg", "sd", "ly", "tn", "dz", "ma", "mr", "so", "dj", "km", "gm", "sn", "ml",
    "ne", "gn", "td", "bf", "sl",
}
MUSLIM_LEAF_IDS: Set[str] = {"ng_north_hausa", "et_harar_east", "tz_zanzibar", "za_cape_malay"}

MULTILINGUAL_PORK_RE = re.compile(
    r"(?:"
    r"\b(?:pork|bacon|ham|prosciutto|pancetta|lard|lardon|lardons|porc|jambon|"
    r"saucisson|charcuterie|porco|presunto|toucinho|cerdo|jam[oó]n|tocino|"
    r"domuz|vark|spek|varkvleis|nguruwe|henakisoa|kisoa)\b|"
    r"خنزير|لحم\s+الخنزير|بيكون|خوک|گوشت\s+خوک|חזיר|בייקון"
    r")",
    re.IGNORECASE,
)

NON_DISH_SPAM_RE = re.compile(
    r"(?:"
    r"\b(?:shampoo|skincare|skin care|hair mask|face mask|horoscope|zodiac|signo|"
    r"detergent|cleaning|soap|candle|playdough|dog treat|cat food|baby food|"
    r"cocktail|smoothie|milkshake|lemonade|mojito|margarita|sangria|espresso|latte|"
    r"frosting|icing|buttercream|fondant|spice mix|seasoning blend|marinade|brine|"
    r"kosblik|idees|wenke|supermodel|top\s+\d+|best\s+\d+|"
    r"fahamu|dondoo|sababu|faida\s+za|siri\s+za|mambo\s+\d+|hatua\s+muhimu|"
    r"comment\s+choisir|comment\s+conserver|top\s+des|meilleures\s+recettes)\b|"
    r"مرطب\s+للبشرة|تفتيح\s+البشرة|ماسكات|ماسك\s+للشعر|تطويل\s+الشعر|تخسيس|رجيم\s+قاسي|"
    r"برج\s+العقرب|تفسير\s+الأحلام|علاج\s+القشرة|تنظيف\s+البشرة|للبشرة|للشعر|"
    r"سموثي|عصير\s+طبيعي|كوكتيل|شاي\s+بالنعناع|قهوة\s+عربية|"
    r"رژیم\s+لاغری|ماسک\s+صورت|تقویت\s+مو|"
    r"nasıl\s+saklanır|nasıl\s+temizlenir|diyet\s+listesi|detoks\s+suyu|"
    r"boisson\s+détox|masque\s+visage|soin\s+cheveux"
    r")",
    re.IGNORECASE,
)

# Generic words that must NEVER count as the sole regional relevance match
GENERIC_QUERY_WORDS: Set[str] = {
    "poulet", "boeuf", "poisson", "viande", "sauce", "riz", "soupe", "salade", "gateau",
    "pain", "crepe", "beignet", "tarte", "feuille", "feuilles", "banane", "bananes",
    "manioc", "patate", "haricots", "ragout", "grille", "grillee", "frit", "frite",
    "boule", "gras", "coco", "vanille", "piment", "brochettes", "facile", "recette",
    "pollo", "pescado", "salsa", "sopa", "arroz", "platano", "horno", "picante", "brasa",
    "frango", "galinha", "peixe", "caldo", "bolo", "oleo", "palma", "feijao", "banana",
    "carne", "marisco", "camarao", "dجاج", "دجاج", "لحم", "لحمة", "سمك", "أرز", "رز",
    "طاجين", "طاجن", "شوربة", "شربة", "سلطة", "خبز", "فطير", "مرق", "مرقة", "عصيدة",
    "ماهی", "مرغ", "گوشت", "پلو", "خورش", "خورشت", "آش", "کوفته", "کباب", "دلمه",
    "potjie", "bredie", "pastei", "koek", "brood", "sous", "vleis", "pampoen",
}

MEAT_RE = re.compile(
    r"(?:"
    r"\b(?:chicken|beef|lamb|mutton|goat|veal|duck|turkey|fish|salmon|tuna|shrimp|prawn|"
    r"crab|lobster|squid|octopus|meat|sausage|anchov|sardine|mackerel|tilapia|catfish|"
    r"poulet|boeuf|bœuf|agneau|mouton|veau|canard|poisson|crevette|thon|sardine|morue|"
    r"viande|saucisse|poulpe|calamar|langouste|cabri|chèvre|zébu|crabe|dinde|"
    r"frango|galinha|carne|vaca|boi|borrego|cabrito|peixe|camarão|atum|bacalhau|polvo|peru|"
    r"pollo|res|ternera|cordero|pescado|camarón|marisco|atún|"
    r"et\b|tavuk|kıyma|dana|kuzu|balık|hamsi|karides|sucuk|pastırma|köfte|ciğer|sakatat|"
    r"kuku|nyama|samaki|dagaa|pweza|kamba|mbuzi|ng'ombe|"
    r"hoender|bees|lam|skaap|vis|wors|boerewors|biltong|wild|kudu|springbok|vleis|spek|"
    r"hilib|digaag|kalluun|nama|kifi|ẹran|ẹja|hena|omby|trondro)\b|"
    r"دجاج|لحم|لحمة|غنم|ضاني|بقر|عجل|سمك|جمبري|روبيان|كبدة|سجق|مفروم|تونة|سردين|سبيط|حمام|بط|كفتة|كباب|شاورما|"
    r"مرغ|گوشت|ماهی|میگو|گوسفند|گوساله|بره|چرخ\s*کرده|تن\s*ماهی|کالباس|سوسیس|کباب|جگر|"
    r"עוף|בקר|בשר|כבש|טלה|דג|דגים|טונה|סלמון|הודו|נקניק|קציצות|"
    r"ዶሮ|ሥጋ|በሬ|ዓሣ"
    r")",
    re.IGNORECASE,
)

TECHNIQUE_RULES: List[Tuple[str, re.Pattern]] = [
    ("grilled", re.compile(r"\b(grill|grillé|brais[eé]|brochette|grelhado|asado|brasa|ızgara|mangal|braai|choma|mishkaki|suya|tsire)\b|مشوي|شواء|شوي|کباب|גריל|צלוי", re.I)),
    ("roasted", re.compile(r"\b(roast|rôti|four|forno|horno|fırın|fırında|oond|rooster)\b|بالفرن|فرن|محمر|بتנור|בתנור", re.I)),
    ("fried", re.compile(r"\b(fri[et]s?|frit|frito|kızart|tava|kaanga|kukaanga|akara|alloco)\b|مقلي|قلي|سرخ\s*کرده|מטוגן", re.I)),
    ("braised", re.compile(r"\b(mijot|ragoût|tajine|tagine|daube|estufado|guisado|potjie|bredie|stew|yahni|güveç|wat|wot|zigni)\b|طاجن|طاجين|خورش|خورشت|مطبوخ|תבשיל|קדירה|ወጥ", re.I)),
    ("steamed", re.compile(r"\b(vapeur|couscous|vapor|buhar|steamed|dambu|dambou|matoke|chikwangue|moin)\b|على البخار|كسكس|کسکس|بخارپز|מאודה", re.I)),
    ("baked", re.compile(r"\b(bake|cuire au four|pâte|tarte|gâteau|bolo|pastel|börek|pide|ekmek|gebak|tert|koek)\b|مخبوز|فطير|كعك|كيك|نان|מאפה|אפוי|עוגה", re.I)),
    ("simmered", re.compile(r"\b(soupe|bouillon|potage|caldo|sopa|çorba|mchuzi|supu|sop|curry|cari|caril|sauce|miyar|ọbẹ̀)\b|شوربة|مرق|مرقة|ملاح|آش|سوپ|מרק", re.I)),
    ("raw", re.compile(r"\b(salade|salada|ensalada|salata|slaai|kachumbari|ceviche|tartare|kitfo)\b|سلطة|سالاد|סלט|ክትፎ", re.I)),
]

FORMAT_RULES: List[Tuple[str, re.Pattern]] = [
    ("soup", re.compile(r"\b(soupe|potage|bouillon|harira|chorba|jari|caldo|sopa|çorba|supu|sop|pepesup|fah-fah|miyar|ọbẹ̀)\b|شوربة|شربة|حريرة|آش|سوپ|מרק", re.I)),
    ("stew", re.compile(r"\b(tajine|tagine|mafé|mafe|moambe|moambé|muamba|ndolé|ndole|kedjenou|romazava|ravitoto|calulu|cachupa|daube|cari|caril|potjie|bredie|bobotie|ragoût|stew|güveç|yahni|mchuzi|matapa|tigadèguèna|wat|zigni|seswaa|domoda|nyembwe|isombe)\b|طاجن|طاجين|ملاح|صالونة|مرقة|مرق|خورش|خورشت|قلیه|آبگوشت|תבשיל|חמין|חריימה|ወጥ", re.I)),
    ("rice", re.compile(r"\b(riz|thiéboudienne|thieboudienne|tchep|yassa|pilao|pilau|biriani|briani|arroz|pilav|polo|wali|jollof|benachin|skoudehkaris|bariis|vary)\b|كبسة|مجبوس|مندي|صيادية|كشري|برياني|زربيان|مقلوبة|سليق|أرز|رز|پلو|چلو|אורז|מג'דרה", re.I)),
    ("salad", re.compile(r"\b(salade|salada|ensalada|salata|slaai|taboulé|fattoush|zaalouk|mechoui|kachumbari|abacha)\b|سلطة|تبولة|فتوش|زعلوك|سالاد|סלט", re.I)),
    ("bread", re.compile(r"\b(pain|galette|crêpe|beignet|msemen|baghrir|lahoh|laxox|canjeero|injera|chapati|mandazi|maandazi|vetkoek|roosterkoek|pide|börek|lahmacun|gözleme|ekmek|poğaça|pita|challah|jachnun|malawach|bourekas|masa|muufo|kocho)\b|خبز|فطير|مسمن|بغرير|مناقيش|مطبق|عرايس|كسرة|قراصة|تميس|نان|חלה|פיתה|ג'חנון|מלאווח|בורקס|እንጀራ|ቆጮ", re.I)),
    ("grill", re.compile(r"\b(kebab|kebap|brochette|suya|tsire|kilishi|mishkaki|sosatie|boerewors|nyama choma|grill|grelhado|asado|köfte|adana|urfa|kapana|tibs)\b|كباب|كفتة|مشوي|شواء|مشكاك|تكة|جوجه|کباب|שיפוד|על האש|ጥብስ", re.I)),
    ("dessert", re.compile(r"\b(gâteau|tarte|pudding|poeding|melktert|koeksister|baklava|künefe|sütlaç|helva|halwa|xalwo|katmer|lokma|bolo|cocada|ladob|koba|mofo|assida|makroud|chebakia|crème|beignet|mikate|vitumbua|turrón|buñuelos)\b|حلى|حلوى|كنافة|بقلاوة|بسبوسة|أم علي|لقيمات|عصيدة|شله زرد|فالوده|رنگینک|עוגה|מלבי|סופגני|מופלטה", re.I)),
]


def strip_tags(raw: str) -> str:
    if not raw:
        return ""
    s = html.unescape(str(raw))
    s = re.sub(r"<script[^>]*>.*?</script>", " ", s, flags=re.I | re.S)
    s = re.sub(r"<style[^>]*>.*?</style>", " ", s, flags=re.I | re.S)
    s = re.sub(r"<[^>]+>", " ", s)
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", s)
    # Strip emoji/pictographs AND regional indicator flag pairs so titles/ingredients stay crisp
    s = re.sub(r"[\U0001F1E0-\U0001F1FF\U0001F300-\U0001FAFF\U00002600-\U000027BF]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def norm_ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()


def parse_iso_minutes(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        v = int(val)
        return v if 5 <= v <= 480 else None
    s = str(val).strip().upper()
    if not s:
        return None
    if s.isdigit():
        v = int(s)
        return v if 5 <= v <= 480 else None
    m = re.match(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?", s)
    if m:
        days = int(m.group(1) or 0)
        hrs = int(m.group(2) or 0)
        mins = int(m.group(3) or 0)
        total = days * 1440 + hrs * 60 + mins
        if 5 <= total <= 480:
            return total
    m2 = re.search(r"(\d+)\s*(?:min|mn|dakika|dk|دقيقة|دقائق|دقیقه|דקות|dak)", s, re.I)
    if m2:
        v = int(m2.group(1))
        if 5 <= v <= 480:
            return v
    return None


def infer_techniques(title: str, blurb: str, instructions: str = "") -> List[str]:
    blob = f"{title} {blurb} {instructions[:500]}"
    out = [name for name, pat in TECHNIQUE_RULES if pat.search(blob)]
    return out[:3]


def infer_format(title: str, blurb: str) -> Optional[str]:
    blob = f"{title} {blurb}"
    for name, pat in FORMAT_RULES:
        if pat.search(blob):
            return name
    return None


def infer_vegetarian(title: str, ingredients: List[str]) -> Optional[bool]:
    blob = f"{title} {' '.join(ingredients)}"
    return False if MEAT_RE.search(blob) else True


def clean_ingredient_list(raw_ings: Any) -> List[str]:
    if isinstance(raw_ings, str):
        raw_ings = [x for x in re.split(r"[\n\r]+", raw_ings) if x.strip()]
    if not isinstance(raw_ings, list):
        return []
    out: List[str] = []
    seen: Set[str] = set()
    for item in raw_ings:
        s = strip_tags(str(item or ""))
        # Strip ONLY leading bullet symbols (preserve numeric quantities like "2 cups", "250 g", "1/2 كوب"!)
        s = re.sub(r"^[\s\-•*▪▫‣·□▢☐✓✔➤➔]+", "", s).strip()
        s = re.sub(r"\s+", " ", s).strip()
        if not s or len(s) < 2 or len(s) > 160:
            continue
        if s.endswith(":") and len(s) < 40:
            continue
        if re.match(r"^(?:مكونات|المكونات|المقادير|مواد\s+لازم|מצרכים|המצרכים|malzemeler|ingrédients|ingredientes|mahitaji|viungo|bestanddele)\s*:?$", s, re.I):
            continue
        # Reject full narrative sentences posing as ingredients
        if len(s.split()) > 22:
            continue
        sl = s.lower()
        if sl not in seen:
            seen.add(sl)
            out.append(s)
    return out[:30]


def clean_local_title(raw: str) -> Optional[str]:
    t = strip_tags(raw)
    if not t:
        return None
    for sep in (" | ", " - ", " — ", " – ", " • ", " :: "):
        if sep in t:
            left = t.split(sep, 1)[0].strip()
            if len(left) >= 3:
                t = left
    # Strip ": la meilleure recette" clickbait suffix on French sites
    t = re.sub(r"\s*:\s*(?:la\s+meilleure|recette\s+facile|la\s+vraie|comment\s+faire).*$", "", t, flags=re.I).strip()
    t = re.sub(
        r"^(?:طريقة\s+عمل\s+|طريقة\s+تحضير\s+|وصفة\s+|عمل\s+|"
        r"طرز\s+تهیه\s+|آموزش\s+پخت\s+|دستور\s+پخت\s+|"
        r"מתכון\s+ל|איך\s+מכינים\s+|"
        r"recette\s+(?:de\s+|du\s+|de\s+la\s+|des\s+|d['’])?|"
        r"receita\s+(?:de\s+|do\s+|da\s+)?|"
        r"receta\s+(?:de\s+)?|"
        r"jinsi\s+ya\s+kupika\s+|jinsi\s+ya\s+kutengeneza\s+|mapishi\s+ya\s+)",
        "",
        t,
        flags=re.I,
    ).strip()
    t = re.sub(r"\s*(?:tarifi|tarifleri|recette|receita|receta)\s*$", "", t, flags=re.I).strip()
    t = re.sub(r"\s*[-–—]?\s*recipe\s+by\s+.*$", "", t, flags=re.I).strip()
    t = re.sub(r"\s*\(Hazırlara Taş Çıkartacak[^)]*\)", "", t, flags=re.I).strip()
    t = re.sub(r"\s+", " ", t).strip(" -–—:|•,!?\"'")
    if len(t) < 2 or len(t) > 90:
        return None
    if NON_DISH_SPAM_RE.search(t):
        return None
    return t


def extract_jsonld_recipe(page_html: str) -> Optional[Dict[str, Any]]:
    for m in re.finditer(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', page_html, re.I | re.S):
        raw = m.group(1).strip()
        if "Recipe" not in raw:
            continue
        try:
            data = json.loads(raw)
        except Exception:
            try:
                data = json.loads(re.sub(r"[\x00-\x1f]", " ", raw))
            except Exception:
                continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            obj = stack.pop(0)
            if isinstance(obj, list):
                stack.extend(obj)
                continue
            if not isinstance(obj, dict):
                continue
            if "@graph" in obj and isinstance(obj["@graph"], list):
                stack.extend(obj["@graph"])
            t = obj.get("@type")
            types = t if isinstance(t, list) else [t]
            if any(str(x).lower().endswith("recipe") for x in types if x):
                return obj
    return None


def is_muslim_leaf(leaf_id: str, country_id: str) -> bool:
    return country_id.lower() in MUSLIM_COUNTRIES or leaf_id.lower() in MUSLIM_LEAF_IDS


def distinctive_query_tokens(query: str) -> List[str]:
    """Return non-generic tokens from a query that MUST appear in a matched recipe's title/slug/keywords."""
    toks = [w.strip() for w in re.split(r"[\s'\-/]+", query) if len(w.strip()) >= 3]
    out = []
    for t in toks:
        ta = norm_ascii(t)
        if t.lower() in GENERIC_QUERY_WORDS or ta in GENERIC_QUERY_WORDS:
            continue
        if len(t) >= 3:
            out.append(t)
    return out or toks


def matches_distinctive(blob: str, query: str) -> bool:
    """Require at least one distinctive non-generic token from the query to appear in blob."""
    dist = distinctive_query_tokens(query)
    if not dist:
        return True
    blob_low = blob.lower()
    blob_asc = norm_ascii(blob)
    for tok in dist:
        tl = tok.lower()
        ta = norm_ascii(tok)
        if tl in blob_low:
            return True
        if len(ta) >= 4 and ta in blob_asc:
            return True
    return False


# ---------------------------------------------------------------------------
# Collector with Deduplication, Quality Gates & Thin-Leaf Priority Caps
# ---------------------------------------------------------------------------

class LocalHarvestCollector:
    def __init__(self, leaves: Dict[str, Dict[str, Any]]) -> None:
        self.leaves = leaves
        self.lock = threading.Lock()
        self.records: List[Dict[str, Any]] = []
        self.seen_urls: Set[str] = set()
        self.seen_leaf_titles: Set[Tuple[str, str]] = set()
        self.seen_global_titles: Set[str] = set()
        self.leaf_counts: collections.Counter = collections.Counter()
        self.lang_counts: collections.Counter = collections.Counter()
        self.site_counts: collections.Counter = collections.Counter()

    def cap_for_leaf(self, leaf_id: str) -> int:
        atlas_cnt = self.leaves[leaf_id]["atlas_count"]
        if atlas_cnt < 15:
            return 35
        if atlas_cnt < 25:
            return 28
        if atlas_cnt < 50:
            return 22
        return 18

    def leaf_full(self, leaf_id: str) -> bool:
        with self.lock:
            return self.leaf_counts[leaf_id] >= self.cap_for_leaf(leaf_id)

    def add(
        self,
        *,
        title: str,
        ingredients: List[str],
        blurb: str,
        leaf_id: str,
        source_lang: str,
        source_url: str,
        en_title_hint: Optional[str] = None,
        cook_minutes: Optional[int] = None,
        instructions: str = "",
    ) -> bool:
        if leaf_id not in self.leaves:
            return False
        country_id = self.leaves[leaf_id]["country_id"]

        clean_t = clean_local_title(title)
        if not clean_t:
            return False
        clean_ings = clean_ingredient_list(ingredients)
        if len(clean_ings) < 4:
            return False

        if is_muslim_leaf(leaf_id, country_id):
            if MULTILINGUAL_PORK_RE.search(clean_t) or any(MULTILINGUAL_PORK_RE.search(i) for i in clean_ings):
                return False

        clean_b = strip_tags(blurb)[:280]
        if NON_DISH_SPAM_RE.search(clean_b):
            return False
        if not clean_b or len(clean_b) < 8:
            clean_b = clean_t

        norm_t = re.sub(r"\W+", "", clean_t.lower())
        if len(norm_t) < 2:
            return False

        domain = urlparse(source_url).netloc.lower().replace("www.", "")
        if not domain:
            return False

        rec = {
            "title": clean_t,
            "en_title_hint": strip_tags(en_title_hint)[:90] if en_title_hint else None,
            "ingredients": clean_ings,
            "blurb": clean_b,
            "leaf_id": leaf_id,
            "country_id": country_id,
            "source_lang": source_lang,
            "source_url": source_url,
            "source_site": domain,
            "cook_minutes": cook_minutes if (cook_minutes and 5 <= cook_minutes <= 480) else None,
            "techniques": infer_techniques(clean_t, clean_b, instructions),
            "format": infer_format(clean_t, clean_b),
            "vegetarian": infer_vegetarian(clean_t, clean_ings),
        }

        with self.lock:
            if self.leaf_counts[leaf_id] >= self.cap_for_leaf(leaf_id):
                return False
            if source_url in self.seen_urls:
                return False
            if (leaf_id, norm_t) in self.seen_leaf_titles:
                return False
            if norm_t in self.seen_global_titles:
                return False
            self.seen_urls.add(source_url)
            self.seen_leaf_titles.add((leaf_id, norm_t))
            self.seen_global_titles.add(norm_t)
            self.leaf_counts[leaf_id] += 1
            self.lang_counts[source_lang] += 1
            self.site_counts[domain] += 1
            self.records.append(rec)
            return True


# ---------------------------------------------------------------------------
# MODULE 1: Turkish (tr) from HuggingFace mmkocak/turkish-recipes-175K
# ---------------------------------------------------------------------------

TURKISH_LEAF_RULES: List[Tuple[str, List[Tuple[str, str]]]] = [
    ("tr_black_sea_trabzon", [
        ("hamsi tava", "Pan-Fried Black Sea Anchovies"),
        ("hamsili pilav", "Black Sea Anchovy Rice"),
        ("hamsi buğulama", "Steamed Black Sea Anchovies"),
        ("hamsi kuşu", "Stuffed Fried Black Sea Anchovies"),
        ("hamsi", "Black Sea Anchovy Dish"),
        ("kuymak", "Black Sea Cornmeal Cheese Fondue"),
        ("muhlama", "Black Sea Cornmeal Cheese Fondue"),
        ("mıhlama", "Black Sea Cornmeal Cheese Fondue"),
        ("kara lahana", "Black Sea Collard Greens"),
        ("karalahana", "Black Sea Collard Greens"),
        ("laz böreği", "Laz Sweet Custard Pastry"),
        ("akçaabat", "Akcaabat Grilled Meatballs"),
        ("trabzon", "Trabzon Specialty"),
        ("mısır ekmeği", "Black Sea Cornbread"),
        ("turşu kavurma", "Black Sea Sauteed Pickled Beans"),
        ("kaygana", "Black Sea Herb Omelet Crepe"),
        ("hamsiköy", "Hamsikoy Baked Rice Pudding"),
        ("pezik", "Black Sea Chard Dish"),
    ]),
    ("tr_central_anatolia", [
        ("etli ekmek", "Konya Spiced Meat Flatbread"),
        ("etliekmek", "Konya Spiced Meat Flatbread"),
        ("kayseri mantı", "Kayseri Tiny Meat Dumplings"),
        ("mantı", "Anatolian Manti Dumplings"),
        ("yağlama", "Kayseri Layered Flatbread & Meat"),
        ("testi kebabı", "Cappadocian Clay Pot Kebab"),
        ("arabaşı", "Central Anatolian Chicken Soup & Dough"),
        ("bamya çorbası", "Konya Dried Okra Soup"),
        ("tirit", "Konya Bread & Lamb Broth"),
        ("çibörek", "Eskisehir Fried Meat Pastry"),
        ("çiğ börek", "Eskisehir Fried Meat Pastry"),
        ("ankara tava", "Ankara Lamb & Orzo Pilaf"),
        ("keşkek", "Anatolian Slow-Cooked Wheat & Meat"),
        ("tarhana çorbası", "Anatolian Fermented Tarhana Soup"),
        ("fırın kebabı", "Konya Slow-Roasted Lamb Kebab"),
        ("höşmerim", "Anatolian Cheese Halva"),
        ("saç kavurma", "Anatolian Griddle Lamb"),
        ("su böreği", "Layered Boiled Cheese Borek"),
        ("gözleme", "Anatolian Griddle Flatbread"),
    ]),
    ("tr_aegean_izmir", [
        ("izmir köfte", "Izmir Baked Meatballs & Potatoes"),
        ("boyoz", "Izmir Flaky Sephardi Pastry"),
        ("kumru", "Izmir Warm Sesame Sandwich"),
        ("zeytinyağlı enginar", "Aegean Olive Oil Braised Artichokes"),
        ("şevketi bostan", "Aegean Blessed Thistle Lamb Stew"),
        ("kabak çiçeği dolması", "Aegean Stuffed Zucchini Blossoms"),
        ("mücver", "Aegean Zucchini Fritters"),
        ("çökertme kebabı", "Bodrum Crispy Potato Beef Kebab"),
        ("zeytinyağlı bakla", "Aegean Olive Oil Broad Beans"),
        ("börülce", "Aegean Black-Eyed Pea Salad"),
        ("radika", "Aegean Dandelion Greens"),
        ("ege", "Aegean Specialty"),
        ("enginar", "Aegean Artichoke Dish"),
        ("zeytinyağlı taze fasulye", "Aegean Olive Oil Green Beans"),
        ("zeytinyağlı pırasa", "Aegean Olive Oil Leeks"),
        ("lokma", "Izmir Fried Syrup Doughnuts"),
    ]),
    ("tr_hatay_antakya", [
        ("tepsi kebabı", "Hatay Tray Kebab"),
        ("kağıt kebabı", "Antakya Parchment Kebab"),
        ("künefe", "Hatay Crispy Cheese Kunefe"),
        ("fellah köftesi", "Antakya Garlic Bulgur Dumplings"),
        ("belen tava", "Hatay Belen Clay-Dish Lamb"),
        ("biberli ekmek", "Antakya Red Pepper Flatbread"),
        ("oruk", "Hatay Stuffed Bulgur Kibbeh"),
        ("babagannuş", "Hatay Smoky Eggplant Salad"),
        ("muhammara", "Antakya Roasted Pepper Walnut Dip"),
        ("humus", "Hatay Warm Chickpea Hummus"),
        ("hatay", "Hatay Specialty"),
        ("antakya", "Antakya Specialty"),
        ("ekşi aşı", "Hatay Sour Pomegranate Soup"),
        ("aşur", "Hatay Spiced Wheat & Lamb"),
        ("sini kebabı", "Hatay Spiced Tray Kebab"),
    ]),
    ("tr_gaziantep_southeast", [
        ("yuvalama", "Gaziantep Yogurt & Meatball Soup"),
        ("beyran", "Gaziantep Spicy Lamb Neck Soup"),
        ("ali nazik", "Gaziantep Smoked Eggplant & Lamb"),
        ("alinazik", "Gaziantep Smoked Eggplant & Lamb"),
        ("lahmacun", "Southeastern Spiced Meat Flatbread"),
        ("içli köfte", "Gaziantep Stuffed Bulgur Kibbeh"),
        ("katmer", "Gaziantep Pistachio Clotted Cream Pastry"),
        ("baklava", "Gaziantep Pistachio Baklava"),
        ("adana kebap", "Adana Hand-Minced Spiced Kebab"),
        ("adana kebabı", "Adana Hand-Minced Spiced Kebab"),
        ("urfa kebap", "Urfa Spiced Lamb Kebab"),
        ("çiğ köfte", "Urfa Spiced Bulgur Kofte"),
        ("analı kızlı", "Southeastern Stuffed Bulgur Soup"),
        ("patlıcan kebabı", "Gaziantep Eggplant Kebab"),
        ("gaziantep", "Gaziantep Specialty"),
        ("antep", "Gaziantep Specialty"),
        ("şiveydiz", "Gaziantep Green Garlic Yogurt Stew"),
        ("kısır", "Southeastern Spiced Bulgur Salad"),
        ("lebeniye", "Southeastern Yogurt Meatball Soup"),
    ]),
    ("tr_istanbul", [
        ("hünkar beğendi", "Ottoman Lamb over Smoked Eggplant Puree"),
        ("imam bayıldı", "Istanbul Olive Oil Stuffed Eggplant"),
        ("karnıyarık", "Istanbul Minced-Meat Stuffed Eggplant"),
        ("iskender", "Bursa & Marmara Yogurt Butter Kebab"),
        ("ıslak hamburger", "Istanbul Garlic Tomato Steamed Burger"),
        ("balık ekmek", "Istanbul Grilled Mackerel Sandwich"),
        ("kumpir", "Istanbul Loaded Baked Potato"),
        ("menemen", "Turkish Scrambled Eggs with Tomato & Pepper"),
        ("mercimek çorbası", "Turkish Red Lentil Soup"),
        ("kuru fasulye", "Istanbul White Bean Stew"),
        ("zeytinyağlı yaprak sarma", "Istanbul Olive Oil Stuffed Grape Leaves"),
        ("güllaç", "Ottoman Rosewater Milk Pastry"),
        ("aşure", "Ottoman Noah's Pudding"),
        ("fırın sütlaç", "Istanbul Baked Rice Pudding"),
        ("simit", "Istanbul Sesame Crust Ring Bread"),
        ("paçanga böreği", "Istanbul Crispy Pastirma Borek"),
        ("midye dolma", "Istanbul Spiced Rice Stuffed Mussels"),
    ]),
]


def harvest_turkish_hf(collector: LocalHarvestCollector) -> None:
    url = "https://huggingface.co/datasets/mmkocak/turkish-recipes-175K/resolve/main/data/validation.jsonl"
    print("[tr] Streaming mmkocak/turkish-recipes-175K validation.jsonl...", flush=True)
    added = 0
    try:
        r = requests.get(url, headers={"User-Agent": BROWSER_UA}, timeout=(8, 25), stream=True)
        if r.status_code != 200:
            return
        for idx, line in enumerate(r.iter_lines(decode_unicode=True)):
            if not line:
                continue
            if all(collector.leaf_full(lid) for lid, _ in TURKISH_LEAF_RULES):
                break
            try:
                row = json.loads(line)
            except Exception:
                continue
            title = str(row.get("title") or "").strip()
            if not title:
                continue
            t_low = title.lower()
            matched_leaf = None
            en_hint = None
            for lid, kws in TURKISH_LEAF_RULES:
                if collector.leaf_full(lid):
                    continue
                for kw, hint in kws:
                    if kw in t_low:
                        matched_leaf = lid
                        en_hint = hint
                        break
                if matched_leaf:
                    break
            if not matched_leaf:
                continue
            ings = row.get("ingredients") or []
            if isinstance(ings, str):
                ings = [x.strip() for x in re.split(r"[\n,;]+", ings) if x.strip()]
            desc = str(row.get("description") or "").strip()
            inst = row.get("instructions") or ""
            if isinstance(inst, list):
                inst = " ".join(str(x) for x in inst)
            src_url = str(row.get("url") or f"https://huggingface.co/datasets/mmkocak/turkish-recipes-175K#row-{idx}")
            cook_m = parse_iso_minutes(row.get("cook_time") or row.get("total_time"))
            if collector.add(
                title=title,
                en_title_hint=en_hint,
                ingredients=ings,
                blurb=desc or title,
                leaf_id=matched_leaf,
                source_lang="tr",
                source_url=src_url,
                cook_minutes=cook_m,
                instructions=str(inst),
            ):
                added += 1
        r.close()
    except Exception as e:
        print(f"[tr] Error: {e}", flush=True)
    print(f"[tr] Added {added} Turkish recipes", flush=True)


# ---------------------------------------------------------------------------
# MODULE 2: Hebrew (he) from HuggingFace Wissotsky/HebrewRecipes
# ---------------------------------------------------------------------------

HEBREW_ISRAELI_KWS: List[Tuple[str, str]] = [
    ("שקשוקה", "Israeli Shakshuka"),
    ("חומוס", "Israeli Hummus"),
    ("פלאפל", "Israeli Falafel"),
    ("סביח", "Israeli Sabich"),
    ("ג'חנון", "Yemenite-Israeli Jachnun"),
    ("מלאווח", "Yemenite-Israeli Malawach"),
    ("חריימה", "Libyan-Israeli Chraime Spicy Fish"),
    ("מעורב ירושלמי", "Jerusalem Mixed Grill"),
    ("פתיתים", "Israeli Ptitim Toasted Couscous"),
    ("קובה", "Israeli Kubbeh"),
    ("חמין", "Shabbat Cholent Slow Stew"),
    ("מג'דרה", "Levantine-Israeli Mujaddara"),
    ("בורקס", "Israeli Bourekas"),
    ("עראייס", "Grilled Stuffed Pita Arayes"),
    ("מטבוחה", "Moroccan-Israeli Matbucha"),
    ("מלבי", "Israeli Rosewater Malabi Pudding"),
    ("מופלטה", "Moroccan-Israeli Mufleta"),
    ("חלה", "Braided Shabbat Challah"),
    ("שניצל", "Israeli Crispy Schnitzel"),
    ("סלט ישראלי", "Israeli Chopped Salad"),
    ("כרובית צלויה", "Israeli Whole Roasted Cauliflower"),
    ("זעתר", "Za'atar Flatbread"),
    ("פיתה", "Israeli Pita Bread"),
    ("ספינג'", "Moroccan-Israeli Sfenj"),
    ("כנאפה", "Levantine-Israeli Knafeh"),
    ("מפרום", "Tripolitan-Israeli Mafrum Stuffed Potatoes"),
    ("טבית", "Iraqi-Israeli Tebit Spiced Chicken & Rice"),
    ("סמבוסק", "Israeli Chickpea Sambusak"),
]


def harvest_hebrew_hf(collector: LocalHarvestCollector) -> None:
    url = "https://huggingface.co/datasets/Wissotsky/HebrewRecipes/resolve/main/recipes.parquet"
    print("[he] Downloading Wissotsky/HebrewRecipes parquet...", flush=True)
    added = 0
    try:
        r = requests.get(url, headers={"User-Agent": BROWSER_UA}, timeout=(8, 30))
        if r.status_code != 200:
            return
        df = pd.read_parquet(io.BytesIO(r.content))
        for _, row in df.iterrows():
            if collector.leaf_full("il"):
                break
            jl_raw = row.get("json_ld")
            if not jl_raw or not isinstance(jl_raw, str):
                continue
            try:
                obj = json.loads(jl_raw)
            except Exception:
                continue
            if isinstance(obj, list):
                obj = next((x for x in obj if isinstance(x, dict) and "Recipe" in str(x.get("@type", ""))), None)
            if not isinstance(obj, dict):
                continue
            name = str(obj.get("name") or row.get("title") or "").strip()
            if not name:
                continue
            matched_hint = None
            for kw, hint in HEBREW_ISRAELI_KWS:
                if kw in name:
                    matched_hint = hint
                    break
            if not matched_hint:
                continue
            ings = obj.get("recipeIngredient") or []
            desc = str(obj.get("description") or "").strip()
            inst = obj.get("recipeInstructions") or ""
            if isinstance(inst, list):
                inst = " ".join(str(x.get("text", x) if isinstance(x, dict) else x) for x in inst)
            cook_m = parse_iso_minutes(obj.get("totalTime") or obj.get("cookTime"))
            src_url = str(row.get("url") or "https://www.hashulchan.co.il/")
            if collector.add(
                title=name,
                en_title_hint=matched_hint,
                ingredients=ings,
                blurb=desc or name,
                leaf_id="il",
                source_lang="he",
                source_url=src_url,
                cook_minutes=cook_m,
                instructions=str(inst),
            ):
                added += 1
    except Exception as e:
        print(f"[he] Error: {e}", flush=True)
    print(f"[he] Added {added} Hebrew recipes for Israel (il)", flush=True)


# ---------------------------------------------------------------------------
# MODULE 3: Persian / Farsi (fa) from Cookpad Iran (JSON-LD)
# ---------------------------------------------------------------------------

PERSIAN_QUERIES: List[Tuple[str, str, str]] = [
    ("ir_south_bandari", "قلیه ماهی", "Ghalieh Mahi Tamarind Fish Stew"),
    ("ir_south_bandari", "قلیه میگو", "Ghalieh Meygoo Tamarind Shrimp Stew"),
    ("ir_south_bandari", "میگو پلو", "Bushehri Spiced Shrimp Rice"),
    ("ir_south_bandari", "هواری ماهی", "Bandari Hawari Spiced Fish Rice"),
    ("ir_south_bandari", "هواری میگو", "Bandari Hawari Shrimp Rice"),
    ("ir_south_bandari", "سمبوسه اهوازی", "Ahvaz Crispy Sambooseh"),
    ("ir_south_bandari", "سوسیس بندری", "Bandari Spicy Sausage & Onion"),
    ("ir_south_bandari", "دوپیازه میگو", "Southern Spiced Shrimp Dopiazeh"),
    ("ir_south_bandari", "ماهی شکم پر جنوبی", "Southern Stuffed Gulf Fish"),
    ("ir_south_bandari", "رنگینک", "Southern Spiced Date & Walnut Sweet"),
    ("ir_south_bandari", "فلافل آبادانی", "Abadan Spiced Falafel"),
    ("ir_south_bandari", "مجبوس ماهی", "Southern Gulf Fish Machboos"),
    ("ir_south_bandari", "پودینی کوسه", "Bandari Spiced Fish Mash"),
    ("ir_south_bandari", "لخ لاخ", "Bushehri Spiced Fish Rice"),
    ("ir_gilan_mazandaran", "میرزا قاسمی", "Mirza Ghasemi Smoked Eggplant & Egg"),
    ("ir_gilan_mazandaran", "باقلا قاتق", "Baghali Ghatogh Dill Lima Bean Stew"),
    ("ir_gilan_mazandaran", "ترش تره", "Torshe Tareh Gilaki Sour Herb Stew"),
    ("ir_gilan_mazandaran", "زیتون پرورده", "Zeytoon Parvardeh Walnut Pomegranate Olives"),
    ("ir_gilan_mazandaran", "مرغ ترش", "Morgh-e Torsh Gilaki Sour Herb Chicken"),
    ("ir_gilan_mazandaran", "کباب ترش", "Kebab Torsh Pomegranate Walnut Beef"),
    ("ir_gilan_mazandaran", "اناربیج", "Anarbij Gilaki Walnut Meatball Stew"),
    ("ir_gilan_mazandaran", "واویشکا", "Vavishka Rasht Spiced Meat Skillet"),
    ("ir_gilan_mazandaran", "کال کباب", "Kal Kabab Gilaki Eggplant Walnut Dip"),
    ("ir_gilan_mazandaran", "سیرابیج", "Sirabij Gilaki Garlic Greens Omelet"),
    ("ir_gilan_mazandaran", "اکبر جوجه", "Akbar Joojeh Mazandaran Fried Chicken"),
    ("ir_gilan_mazandaran", "نازخاتون", "Naz Khatoon Mazandaran Herb Eggplant Relish"),
    ("ir_gilan_mazandaran", "آلو مسما", "Aloo Mosamma Gilaki Plum Chicken Stew"),
    ("ir_gilan_mazandaran", "شامی رودباری", "Shami Roudbari Gilaki Herb Cutlets"),
    ("ir_fars_shiraz", "کلم پلو شیرازی", "Kalam Polo Shirazi Cabbage Herb Rice"),
    ("ir_fars_shiraz", "بریانی اصفهان", "Isfahan Beryani Spiced Roasted Lamb"),
    ("ir_fars_shiraz", "خورش ماست", "Isfahan Khoresh Mast Saffron Yogurt"),
    ("ir_fars_shiraz", "سالاد شیرازی", "Shirazi Salad"),
    ("ir_fars_shiraz", "فالوده شیرازی", "Faloodeh Shirazi Rosewater Sorbet"),
    ("ir_fars_shiraz", "آش سبزی شیرازی", "Shirazi Ash-e Sabzi Herb Porridge"),
    ("ir_fars_shiraz", "شکر پلو شیرازی", "Shekar Polo Shirazi Saffron Sweet Rice"),
    ("ir_fars_shiraz", "قنبر پلو", "Ghanbar Polo Shirazi Walnut Raisin Rice"),
    ("ir_fars_shiraz", "دوپیازه آلو شیرازی", "Shirazi Spiced Potato Dopiazeh"),
    ("ir_fars_shiraz", "حلیم بادمجان اصفهان", "Isfahan Halim Bademjan Eggplant Lentil Mash"),
    ("ir_fars_shiraz", "کوفته هلو", "Shirazi Stuffed Carrot Meatballs"),
    ("ir_fars_shiraz", "یخنی نخود", "Shirazi Chickpea Lamb Broth"),
    ("ir_azerbaijan_tabriz", "کوفته تبریزی", "Koofteh Tabrizi Giant Stuffed Meatballs"),
    ("ir_azerbaijan_tabriz", "آش دوغ اردبیل", "Ardabil Ash-e Doogh Yogurt Herb Soup"),
    ("ir_azerbaijan_tabriz", "پیچاق قیمه", "Ardabil Pichagh Gheimeh Almond Stew"),
    ("ir_azerbaijan_tabriz", "دلمه برگ مو تبریزی", "Tabrizi Stuffed Grape Leaves"),
    ("ir_azerbaijan_tabriz", "قرابیه تبریزی", "Tabrizi Almond Pistachio Cookies"),
    ("ir_azerbaijan_tabriz", "تاس کباب تبریزی", "Tabrizi Layered Lamb & Quince Stew"),
    ("ir_azerbaijan_tabriz", "آش اوماج", "Azerbaijani Umaj Flour-Drop Soup"),
    ("ir_tehran_central", "قورمه سبزی", "Ghormeh Sabzi Persian Herb Stew"),
    ("ir_tehran_central", "فسنجان", "Khoresh-e Fesenjan Walnut Pomegranate Stew"),
    ("ir_tehran_central", "زرشک پلو با مرغ", "Zereshk Polo Barberry Saffron Chicken Rice"),
    ("ir_tehran_central", "ته چین مرغ", "Tahchin Crispy Saffron Yogurt Rice Cake"),
    ("ir_tehran_central", "قیمه بادمجان", "Gheimeh Bademjan Split Pea Eggplant Stew"),
    ("ir_tehran_central", "باقالی پلو با ماهیچه", "Baghali Polo Dill Broad Bean Lamb Shank"),
    ("ir_tehran_central", "کشک بادمجان", "Kashke Bademjan Eggplant Whey Dip"),
    ("ir_tehran_central", "شله زرد", "Sholeh Zard Saffron Rice Pudding"),
]


def harvest_cookpad_search(
    session: requests.Session,
    collector: LocalHarvestCollector,
    base_search_url: str,
    link_pattern: str,
    queries: List[Tuple[str, str, str]],
    source_lang: str,
    max_per_query: int = 3,
    label: str = "cookpad",
) -> None:
    print(f"[{label}] Running {len(queries)} queries ({source_lang})...", flush=True)
    added = 0
    seen_recipe_urls: Set[str] = set()
    link_re = re.compile(link_pattern)

    for leaf_id, query, en_hint in queries:
        if collector.leaf_full(leaf_id):
            continue
        url = base_search_url.format(q=quote(query))
        st, page, _ = polite_get(session, url, min_delay=0.25)
        if st != 200 or not page:
            continue
        links = []
        for m in link_re.findall(page):
            full = m if m.startswith("http") else "https://cookpad.com" + m
            if full not in seen_recipe_urls:
                seen_recipe_urls.add(full)
                links.append(full)
        got_for_q = 0
        for rec_url in links[: max_per_query + 4]:
            if got_for_q >= max_per_query or collector.leaf_full(leaf_id):
                break
            rst, rhtml, final_u = polite_get(session, rec_url, min_delay=0.25)
            if rst != 200 or not rhtml:
                continue
            obj = extract_jsonld_recipe(rhtml)
            if not obj:
                continue
            name = str(obj.get("name") or "").strip()
            desc = str(obj.get("description") or "").strip()
            kws = str(obj.get("keywords") or "")
            # STRICT distinctive token gate so generic dishes never leak into thin leaves
            if not matches_distinctive(f"{name} {kws} {desc[:180]}", query):
                continue
            ings = obj.get("recipeIngredient") or []
            inst = obj.get("recipeInstructions") or ""
            if isinstance(inst, list):
                inst = " ".join(str(x.get("text", x) if isinstance(x, dict) else x) for x in inst)
            cook_m = parse_iso_minutes(obj.get("totalTime") or obj.get("cookTime") or obj.get("prepTime"))
            if collector.add(
                title=name,
                en_title_hint=en_hint,
                ingredients=ings,
                blurb=desc or name,
                leaf_id=leaf_id,
                source_lang=source_lang,
                source_url=final_u,
                cook_minutes=cook_m,
                instructions=str(inst),
            ):
                added += 1
                got_for_q += 1
    print(f"[{label}] Added {added} {source_lang} recipes", flush=True)


# ---------------------------------------------------------------------------
# MODULE 4: Arabic (ar) from elwasfa.com (WP REST API + JSON-LD)
# ---------------------------------------------------------------------------

ARABIC_ELWASFA_QUERIES: List[Tuple[str, str, str]] = [
    ("bh", "بحريني", "Bahraini Dish"),
    ("bh", "مجبوس بحريني", "Bahraini Machboos"),
    ("bh", "محمر بحريني", "Bahraini Sweet Date Rice"),
    ("bh", "حلوى بحرينية", "Bahraini Saffron Halwa"),
    ("bh", "قوزي بحريني", "Bahraini Stuffed Roast Lamb"),
    ("bh", "تكة بحرينية", "Bahraini Black-Lime Tikka"),
    ("bh", "مهياوة", "Bahraini Mahyawa Flatbread"),
    ("kw", "كويتي", "Kuwaiti Dish"),
    ("kw", "مجبوس كويتي", "Kuwaiti Chicken Machboos"),
    ("kw", "مطبق زبيدي", "Kuwaiti Mutabbaq Samak Spiced Fish Rice"),
    ("kw", "مربين", "Kuwaiti Murabyan Shrimp Rice"),
    ("kw", "قبوط", "Kuwaiti Gabout Stuffed Dumpling Stew"),
    ("kw", "قرص عقيلي", "Kuwaiti Gers Ogaily Saffron Cardamom Cake"),
    ("kw", "مموش", "Kuwaiti Mumawash Lentil Rice"),
    ("kw", "جريش كويتي", "Kuwaiti Cracked Wheat Jireesh"),
    ("qa", "قطري", "Qatari Dish"),
    ("qa", "مجبوس قطري", "Qatari Lamb Majboos"),
    ("qa", "مضروبة", "Qatari Madrouba Spiced Chicken Porridge"),
    ("qa", "بلاليط", "Qatari Balaleet Saffron Vermicelli"),
    ("qa", "ثريد", "Qatari Thareed Bread & Lamb Stew"),
    ("qa", "صالونة", "Qatari Salona Spiced Stew"),
    ("qa", "لقيمات", "Qatari Luqaimat Date Syrup Dumplings"),
    ("sa_hijaz_jeddah", "سليق", "Hijazi Creamy Milk Rice Saleeg"),
    ("sa_hijaz_jeddah", "مطبق حجازي", "Hijazi Crispy Stuffed Mutabbaq"),
    ("sa_hijaz_jeddah", "رز بخاري", "Hijazi Bukhari Spiced Carrot Rice"),
    ("sa_hijaz_jeddah", "منتو", "Jeddah Steamed Mantu Dumplings"),
    ("sa_hijaz_jeddah", "يغمش", "Hijazi Baked Yaghmush Meat Pastries"),
    ("sa_hijaz_jeddah", "معصوب", "Hijazi Masoub Banana Flatbread Mash"),
    ("sa_hijaz_jeddah", "فرموزا", "Hijazi Baked Formoza Meat Pies"),
    ("sa_hijaz_jeddah", "صيادية", "Red Sea Sayadiyah Fish & Rice"),
    ("sa_hijaz_jeddah", "تميس", "Hijazi Tameez Flatbread"),
    ("sa_asir_eastern", "عريكة", "Asiri Areeka Whole-Wheat Honey Mash"),
    ("sa_asir_eastern", "حنيذ", "Southern Saudi Slow-Roasted Haneeth"),
    ("sa_asir_eastern", "مضبي", "Asir Stone-Grilled Chicken Madhbi"),
    ("sa_asir_eastern", "عصيدة جنوبية", "Asiri Asida Porridge"),
    ("sa_asir_eastern", "رز حساوي", "Al-Hasa Red Hassawi Rice"),
    ("sa_asir_eastern", "مشغوثة", "Asir Highland Mashghoutha"),
    ("sa_asir_eastern", "مبثوث", "Southern Saudi Mabthouth"),
    ("sa_najd_riyadh", "كبسة سعودية", "Saudi Najdi Kabsa"),
    ("sa_najd_riyadh", "جريش", "Najdi Spiced Cracked Wheat Jareesh"),
    ("sa_najd_riyadh", "مطازيز", "Najdi Matazeez Dumpling Lamb Stew"),
    ("sa_najd_riyadh", "مرقوق", "Najdi Marqooq Flatbread Vegetable Stew"),
    ("sa_najd_riyadh", "قرصان", "Najdi Qursan Layered Crisp Bread"),
    ("sa_najd_riyadh", "كليجا", "Qassim Spiced Date Kleija Cookies"),
    ("sa_najd_riyadh", "حنيني", "Najdi Hanini Date & Wheat Mash"),
    ("ae", "إماراتي", "Emirati Dish"),
    ("ae", "اماراتي", "Emirati Dish"),
    ("ae", "هريس", "Emirati Slow-Cooked Wheat Harees"),
    ("ae", "مجبوس إماراتي", "Emirati Chicken Machboos"),
    ("ae", "خبيصة", "Emirati Khabeesa Saffron Semolina"),
    ("ae", "خبز رقاق", "Emirati Crispy Regag Flatbread"),
    ("ae", "خبز جباب", "Emirati Chebab Saffron Pancakes"),
    ("ae", "خمير", "Emirati Khameer Date Flatbread"),
    ("om", "عماني", "Omani Dish"),
    ("om", "شواء عماني", "Omani Underground Spiced Lamb Shuwa"),
    ("om", "قبولي", "Omani Qabuli Spiced Rice"),
    ("om", "حلوى عمانية", "Omani Saffron Rosewater Halwa"),
    ("om", "عرسية", "Omani Arsiya Mashed Chicken Rice"),
    ("om", "مشكاك", "Omani Spiced Beef Skewers Mishkak"),
    ("ye", "يمني", "Yemeni Dish"),
    ("ye", "مندي", "Yemeni Smoked Mandi Rice"),
    ("ye", "سلتة", "Yemeni Bubbling Saltah Fenugreek Stew"),
    ("ye", "فحسة", "Yemeni Shredded Lamb Fahsa"),
    ("ye", "زربيان", "Adeni Zurbiyan Spiced Rice"),
    ("ye", "بنت الصحن", "Yemeni Bint al-Sahn Honey Pastry"),
    ("ye", "شفوت", "Yemeni Shafout Yogurt Flatbread"),
    ("eg_alexandria_med", "اسكندراني", "Alexandrian Dish"),
    ("eg_alexandria_med", "كبدة اسكندراني", "Alexandrian Spiced Beef Liver"),
    ("eg_alexandria_med", "سجق اسكندراني", "Alexandrian Spiced Sausage Skillet"),
    ("eg_alexandria_med", "حواوشي اسكندراني", "Alexandrian Stuffed Meat Bread Hawawshi"),
    ("eg_alexandria_med", "كشري اسكندراني", "Alexandrian Yellow Lentil Koshari"),
    ("eg_alexandria_med", "سمك سنجاري", "Mediterranean Singari Roasted Fish"),
    ("eg_alexandria_med", "طاجن سبيط", "Alexandrian Clay-Pot Calamari"),
    ("eg_alexandria_med", "فطير اسكندراني", "Alexandrian Stuffed Flaky Pie"),
    ("eg_upper_nubia", "صعيدي", "Upper Egyptian Dish"),
    ("eg_upper_nubia", "ويكة", "Upper Egyptian Sun-Dried Okra Weka"),
    ("eg_upper_nubia", "كشك صعيدي", "Upper Egyptian Fermented Wheat Kishk"),
    ("eg_upper_nubia", "عيش شمسي", "Upper Egyptian Sun-Baked Bread"),
    ("eg_upper_nubia", "فطير مشلتت", "Egyptian Layered Feteer Meshaltet"),
    ("eg_upper_nubia", "مخروطة", "Upper Egyptian Hand-Cut Noodles Makhrouta"),
    ("eg_upper_nubia", "فريك", "Upper Egyptian Clay-Pot Freekeh"),
    ("eg_cairo_delta", "كشري مصري", "Cairo Egyptian Koshari"),
    ("eg_cairo_delta", "ملوخية مصرية", "Egyptian Garlic Coriander Molokhia"),
    ("eg_cairo_delta", "فتة مصرية", "Egyptian Garlic Vinegar Lamb Fatteh"),
    ("eg_cairo_delta", "حمام محشي", "Egyptian Freekeh-Stuffed Pigeon"),
    ("eg_cairo_delta", "أم علي", "Egyptian Om Ali Bread Pudding"),
    ("sd", "سوداني", "Sudanese Dish"),
    ("sd", "سودانية", "Sudanese Dish"),
    ("sd", "ملاح", "Sudanese Mullah Stew"),
    ("sd", "قراصة", "Sudanese Gurasa Flatbread"),
    ("sd", "أقاشي", "Sudanese Spiced Peanut Grilled Beef Agashe"),
    ("sd", "شية", "Sudanese Charcoal-Grilled Lamb Shaya"),
    ("sd", "كمونية", "Sudanese Spiced Tripe Stew Kamounia"),
    ("sd", "مديدة", "Sudanese Warm Spiced Porridge Madida"),
    ("jo", "أردني", "Jordanian Dish"),
    ("jo", "منسف", "Jordanian Lamb Mansaf with Jameed"),
    ("jo", "قلاية بندورة", "Jordanian Sauteed Tomato Galayet Bandora"),
    ("jo", "عرايس", "Jordanian Grilled Spiced Pita Arayes"),
    ("jo", "زرب", "Jordanian Bedouin Underground Zarb"),
    ("jo", "رشوف", "Jordanian Rashouf Lentil Jameed Soup"),
    ("jo", "مكمورة", "Northern Jordanian Layered Chicken Makmoura"),
    ("iq", "عراقي", "Iraqi Dish"),
    ("iq", "دولمة عراقية", "Iraqi Stuffed Vegetable Dolma"),
    ("iq", "مسكوف", "Iraqi Grilled Carp Masgouf"),
    ("iq", "تمن باقلاء", "Iraqi Dill Broad Bean Rice"),
    ("iq", "كبة موصلية", "Mosul Flat Stuffed Bulgur Kibbeh"),
    ("iq", "تشريب", "Iraqi Bread & Lamb Broth Tashreeb"),
    ("iq", "قيمة نجفية", "Najafi Chickpea & Lamb Qeema"),
    ("iq", "كبة حلب", "Iraqi Crispy Rice Kibbeh"),
    ("sy", "سوري", "Syrian Dish"),
    ("sy", "حراق اصبعه", "Damascene Lentil Pasta Harak Osbao"),
    ("sy", "شاكرية", "Syrian Yogurt Lamb Shakriyeh"),
    ("sy", "كبة حلبية", "Aleppo Stuffed Kibbeh"),
    ("sy", "شيش برك", "Syrian Yogurt Meat Dumplings Shish Barak"),
    ("ps", "فلسطيني", "Palestinian Dish"),
    ("ps", "مسخن", "Palestinian Sumac Roast Chicken Musakhan"),
    ("ps", "مقلوبة", "Palestinian Upside-Down Maqluba"),
    ("ps", "مفتول", "Palestinian Hand-Rolled Maftoul Couscous"),
    ("ps", "سماقية", "Gaza Sumac & Chard Stew Sumaghiyeh"),
    ("ps", "قدرة خليلية", "Hebron Spiced Chickpea Lamb Rice Qidreh"),
    ("lb", "لبناني", "Lebanese Dish"),
    ("lb", "كبة نية", "Lebanese Raw Spiced Kibbeh Nayyeh"),
    ("lb", "مغربية", "Lebanese Pearl Couscous Moghrabieh"),
    ("lb", "تبولة", "Lebanese Parsley Bulgur Tabbouleh"),
    ("lb", "فتوش", "Lebanese Crispy Pita Salad Fattoush"),
    ("ly", "ليبي", "Libyan Dish"),
    ("ly", "ليبية", "Libyan Dish"),
    ("ly", "مبكبكة", "Libyan Spiced One-Pot Pasta Mbakbaka"),
    ("ly", "بازين", "Libyan Barley Dough & Lamb Bazeen"),
    ("ly", "عصبان", "Libyan Stuffed Sausage Usban"),
    ("ly", "رشدة", "Libyan Steamed Noodle & Chickpea Rishda"),
    ("ly", "مبطن", "Libyan Stuffed Fried Potato Mbattan"),
    ("tn_sfax_djerba", "روز جربي", "Djerbian Steamed Spiced Rice"),
    ("tn_sfax_djerba", "شرمولة", "Sfaxian Raisin Onion Fish Charmoula"),
    ("tn_sfax_djerba", "زقوقو", "Tunisian Aleppo Pine Nut Pudding"),
    ("tn_tunis_north", "لبلابي", "Tunisian Chickpea Harissa Soup Lablabi"),
    ("tn_tunis_north", "بريك تونسي", "Tunisian Crispy Egg & Tuna Brik"),
    ("tn_tunis_north", "كفتاجي", "Tunisian Fried Vegetable Kafteji"),
    ("tn_tunis_north", "عجة بالمرقاز", "Tunisian Merguez Egg Ojja"),
    ("dz_oran_constantine", "شخشوخة", "Constantine Chakhchoukha Flatbread Stew"),
    ("dz_oran_constantine", "تريدة", "Constantine Trida Square Pasta"),
    ("dz_oran_constantine", "كارانتيكا", "Oran Chickpea Flour Flan Karantika"),
    ("dz_oran_constantine", "تليتلي", "Constantine Tlitli Orzo Chicken Stew"),
    ("dz_algiers_kabylie", "جزائري", "Algerian Dish"),
    ("dz_algiers_kabylie", "رشتة", "Algiers Handmade Noodle Rechta"),
    ("dz_algiers_kabylie", "مثوم", "Algiers Garlic Meatball Mtewem"),
    ("dz_algiers_kabylie", "شربة فريك", "Algerian Green Wheat Chorba Frik"),
    ("dz_algiers_kabylie", "محاجب", "Algerian Stuffed Semolina Flatbread Mahjouba"),
    ("ma_tangier_rif", "بيصارة", "Northern Moroccan Fava Bean Bissara"),
    ("ma_tangier_rif", "كالينتي", "Tangier Chickpea Flour Kalinti"),
    ("ma_tangier_rif", "سردين مغربي", "Tangier Spiced Sardine Tagine"),
    ("ma_marrakech_atlas", "طنجية", "Marrakech Clay-Urn Lamb Tangia"),
    ("ma_marrakech_atlas", "تفاية", "Moroccan Caramelized Onion Couscous Tfaya"),
    ("ma_fez_imperial", "بسطيلة", "Fez Sweet-Savory Chicken Pastilla"),
    ("ma_fez_imperial", "رفيسة", "Moroccan Fenugreek Chicken Rfissa"),
    ("ma_casablanca_coastal", "حريرة مغربية", "Moroccan Chickpea Lentil Harira"),
    ("ma_casablanca_coastal", "زعلوك", "Moroccan Smoky Eggplant Zaalouk"),
    ("ma_casablanca_coastal", "مسمن", "Moroccan Flaky Square Flatbread Msemen"),
]


def harvest_elwasfa_arabic(session: requests.Session, collector: LocalHarvestCollector) -> None:
    print(f"[ar/elwasfa] Running {len(ARABIC_ELWASFA_QUERIES)} Arabic queries...", flush=True)
    added = 0
    seen_post_ids: Set[int] = set()

    for leaf_id, query, en_hint in ARABIC_ELWASFA_QUERIES:
        if collector.leaf_full(leaf_id):
            continue
        api_url = f"https://elwasfa.com/wp-json/wp/v2/posts?search={quote(query)}&per_page=8"
        st, txt, _ = polite_get(session, api_url, min_delay=0.25)
        if st != 200 or not txt or not txt.strip().startswith("["):
            continue
        try:
            posts = json.loads(txt)
        except Exception:
            continue
        got_for_q = 0
        for p in posts:
            if got_for_q >= 4 or collector.leaf_full(leaf_id):
                break
            pid = p.get("id")
            if pid in seen_post_ids:
                continue
            seen_post_ids.add(pid)
            link = p.get("link") or ""
            raw_title = strip_tags((p.get("title") or {}).get("rendered", ""))
            excerpt = strip_tags((p.get("excerpt") or {}).get("rendered", ""))
            if not link or not raw_title or NON_DISH_SPAM_RE.search(raw_title):
                continue
            if not matches_distinctive(f"{raw_title} {excerpt}", query):
                continue

            pst, phtml, final_u = polite_get(session, link, min_delay=0.25)
            if pst != 200 or not phtml:
                continue
            obj = extract_jsonld_recipe(phtml)
            if not obj:
                continue
            name = str(obj.get("name") or raw_title).strip()
            if not matches_distinctive(f"{name} {raw_title}", query):
                continue
            ings = obj.get("recipeIngredient") or []
            desc = str(obj.get("description") or excerpt or name).strip()
            inst = obj.get("recipeInstructions") or ""
            if isinstance(inst, list):
                inst = " ".join(str(x.get("text", x) if isinstance(x, dict) else x) for x in inst)
            cook_m = parse_iso_minutes(obj.get("totalTime") or obj.get("cookTime"))
            if collector.add(
                title=name,
                en_title_hint=en_hint,
                ingredients=ings,
                blurb=desc,
                leaf_id=leaf_id,
                source_lang="ar",
                source_url=final_u,
                cook_minutes=cook_m,
                instructions=str(inst),
            ):
                added += 1
                got_for_q += 1
    print(f"[ar/elwasfa] Added {added} Arabic recipes", flush=True)


# ---------------------------------------------------------------------------
# MODULE 5: French (fr) for Francophone Africa, Maghreb & Indian Ocean
# ---------------------------------------------------------------------------

FRENCH_AFRICA_QUERIES: List[Tuple[str, str, str]] = [
    ("bf", "burkina", "Burkinabe Dish"),
    ("bf", "babenda", "Burkinabe Babenda Greens & Rice"),
    ("bf", "bicyclette", "Burkinabe Grilled Farm Chicken"),
    ("bf", "riz gras burkinabé", "Burkinabe Spiced Tomato Rice"),
    ("bj", "bénin", "Beninese Dish"),
    ("bj", "béninois", "Beninese Dish"),
    ("bj", "amiwo", "Beninese Red Cornmeal Paste Amiwo"),
    ("bj", "wassa wassa", "Beninese Yam Couscous Wassa-Wassa"),
    ("bj", "gboma", "Beninese Nightshade Leaf Sauce"),
    ("bj", "crincrin", "Beninese Jute Leaf Sauce"),
    ("bj", "dakouin", "Beninese Fish & Cornmeal Stew"),
    ("bj", "atassi", "Beninese Rice & Black-Eyed Peas Atassi"),
    ("bj", "ablo", "Beninese Steamed Corn Cakes Ablo"),
    ("tg", "togolais", "Togolese Dish"),
    ("tg", "ayimolou", "Togolese Rice & Beans Ayimolou"),
    ("tg", "djenkoumé", "Togolese Tomato Cornmeal Djenkoume"),
    ("tg", "koklo", "Togolese Grilled Spiced Chicken"),
    ("tg", "adémé", "Togolese Ademe Jute Leaf Sauce"),
    ("tg", "akoumé", "Togolese Cornmeal Paste Akoume"),
    ("ne", "niger", "Nigerien Dish"),
    ("ne", "nigérien", "Nigerien Dish"),
    ("ne", "dambou", "Nigerien Steamed Millet & Moringa Dambou"),
    ("ne", "kilishi", "Nigerien Spiced Dried Beef Kilishi"),
    ("ne", "fakouhoy", "Nigerien & Songhai Jute Leaf Stew"),
    ("ga", "gabon", "Gabonese Dish"),
    ("ga", "gabonais", "Gabonese Dish"),
    ("ga", "nyembwe", "Gabonese Palm-Nut Chicken Nyembwe"),
    ("ga", "odika", "Gabonese Wild Mango Odika Sauce"),
    ("ga", "atanga", "Gabonese Roasted Safou Bush Butter"),
    ("ga", "folong", "Gabonese Amaranth Greens"),
    ("cg", "maboké", "Congolese Banana-Leaf Steamed Fish Maboke"),
    ("cg", "saka saka", "Congolese Cassava Leaf Stew Saka-Saka"),
    ("cg", "chikwangue", "Congolese Steamed Cassava Chikwangue"),
    ("cg", "madesu", "Congolese White Bean Stew Madesu"),
    ("cd", "congolais", "DR Congo Dish"),
    ("cd", "moambe", "Congolese Palm-Nut Poulet Moambe"),
    ("cd", "pondu", "Congolese Cassava Leaf Pondu"),
    ("cd", "liboke", "Congolese Banana-Leaf Fish Liboke"),
    ("cd", "fumbwa", "Congolese Wild Gnetum Greens Fumbwa"),
    ("cd", "mikate", "Congolese Fried Dough Mikate"),
    ("cd", "makayabu", "Congolese Salted Fish Makayabu"),
    ("cf", "centrafrique", "Central African Dish"),
    ("cf", "gozo", "Central African Cassava Paste Gozo"),
    ("cf", "kanda", "Central African Spiced Meatballs Kanda"),
    ("gn", "guinée", "Guinean Dish"),
    ("gn", "guinéen", "Guinean Dish"),
    ("gn", "kansiyé", "Guinean Peanut & Chili Beef Kansiye"),
    ("gn", "fonio", "Guinean Steamed Fonio Grain"),
    ("mr", "mauritanie", "Mauritanian Dish"),
    ("mr", "mauritanien", "Mauritanian Dish"),
    ("td", "tchad", "Chadian Dish"),
    ("td", "tchadien", "Chadian Dish"),
    ("td", "daraba", "Chadian Okra & Peanut Stew Daraba"),
    ("ci", "ivoirien", "Ivorian Dish"),
    ("ci", "kedjenou", "Ivorian Slow-Cooked Chicken Kedjenou"),
    ("ci", "attiéké", "Ivorian Fermented Cassava Attieke"),
    ("ci", "alloco", "Ivorian Fried Sweet Plantain Alloco"),
    ("ci", "garba", "Ivorian Tuna & Attieke Garba"),
    ("ci", "graine", "Ivorian Palm-Nut Sauce Graine"),
    ("ci", "foutou", "Ivorian Pounded Plantain Foutou"),
    ("ci", "placali", "Ivorian Cassava Paste Placali"),
    ("ml", "malien", "Malian Dish"),
    ("ml", "tigadèguèna", "Malian Peanut Stew Tigadegena"),
    ("ml", "tiga deguena", "Malian Peanut Stew Tigadegena"),
    ("ml", "fakoye", "Timbuktu Malian Fakoye Stew"),
    ("ml", "djouka", "Malian Fonio & Peanut Djouka"),
    ("ml", "dégué", "Malian Millet Yogurt Dessert Degue"),
    ("sn", "sénégalais", "Senegalese Dish"),
    ("sn", "thiéboudienne", "Senegalese Fish & Rice Thieboudienne"),
    ("sn", "yassa", "Senegalese Onion Lemon Chicken Yassa"),
    ("sn", "mafé", "Senegalese Peanut Stew Mafe"),
    ("sn", "soupou kandja", "Senegalese Okra Palm-Oil Soupou Kandja"),
    ("sn", "pastels", "Senegalese Tuna Pastels"),
    ("sn", "thiakry", "Senegalese Sweet Millet Couscous Thiakry"),
    ("cm", "camerounais", "Cameroonian Dish"),
    ("cm", "ndolé", "Cameroonian Bitterleaf Peanut Ndole"),
    ("cm", "poulet dg", "Cameroonian Plantain Chicken DG"),
    ("cm", "koki", "Cameroonian Steamed Black-Eyed Pea Koki"),
    ("cm", "mbongo", "Cameroonian Black Spice Fish Stew"),
    ("cm", "okok", "Cameroonian Palm-Nut Gnetum Greens Okok"),
    ("km", "comores", "Comorian Dish"),
    ("km", "comorien", "Comorian Dish"),
    ("km", "mtsolola", "Comorian Plantain & Coconut Fish Mtsolola"),
    ("km", "mataba", "Comorian Coconut Cassava Leaves Mataba"),
    ("km", "mkatra", "Comorian Sesame Coconut Bread"),
    ("dj", "djibouti", "Djiboutian Dish"),
    ("dj", "skoudehkaris", "Djiboutian Spiced Lamb & Rice Skoudehkaris"),
    ("dj", "lahoh", "Djiboutian Spongy Flatbread Lahoh"),
    ("bi", "burundi", "Burundian Dish"),
    ("bi", "isombe", "Burundian Cassava Leaf & Peanut Isombe"),
    ("rw", "rwanda", "Rwandan Dish"),
    ("rw", "igisafuria", "Rwandan One-Pot Chicken & Plantain Igisafuria"),
    ("rw", "agatogo", "Rwandan Stewed Plantain & Beef Agatogo"),
    ("mu", "mauricien", "Mauritian Dish"),
    ("mu", "dholl puri", "Mauritian Split-Pea Flatbread Dholl Puri"),
    ("mu", "mine frite", "Mauritian Stir-Fried Noodles Mine Frite"),
    ("mu", "bol renversé", "Mauritian Upside-Down Bowl Bol Renverse"),
    ("mu", "vindaye", "Mauritian Mustard Turmeric Fish Vindaye"),
    ("mu", "gâteau piment", "Mauritian Chili Split-Pea Fritters"),
    ("mu", "briani", "Mauritian Spiced Biryani"),
    ("sc", "seychelles", "Seychellois Dish"),
    ("sc", "seychellois", "Seychellois Dish"),
    ("sc", "zourit", "Seychellois Coconut Octopus Curry"),
    ("sc", "ladob", "Seychellois Sweet Plantain & Coconut Ladob"),
    ("mg", "malgache", "Malagasy Dish"),
    ("mg", "romazava", "Malagasy Zebu & Bred Greens Broth Romazava"),
    ("mg", "ravitoto", "Malagasy Pounded Cassava Leaves Ravitoto"),
    ("mg", "vary amin'anana", "Malagasy Rice & Greens Porridge"),
    ("mg", "mofo gasy", "Malagasy Sweet Rice Cakes Mofo Gasy"),
    ("mg", "akoho", "Malagasy Coconut Chicken"),
    ("mg", "koba", "Malagasy Banana Peanut Steamed Cake Koba"),
    ("re", "réunionnais", "Reunionese Dish"),
    ("re", "rougail saucisse", "Reunionese Smoked Sausage Rougail"),
    ("re", "cari poulet", "Reunionese Turmeric Chicken Cari"),
    ("re", "massalé", "Reunionese Spiced Goat Massale"),
    ("re", "bonbon piment", "Reunionese Spiced Bean Fritters"),
    ("re", "bouchons réunionnais", "Reunionese Steamed Pork Dumplings"),
    ("dz_oran_constantine", "chakhchoukha", "Constantine Flatbread Lamb Chakhchoukha"),
    ("dz_oran_constantine", "trida", "Constantine Square Pasta Trida"),
    ("dz_oran_constantine", "tlitli", "Constantine Orzo Chicken Tlitli"),
    ("dz_oran_constantine", "garantita", "Oran Chickpea Flour Flan Garantita"),
    ("dz_oran_constantine", "oranaise", "Oran Spiced Dish"),
    ("dz_algiers_kabylie", "algérien", "Algerian Dish"),
    ("dz_algiers_kabylie", "rechta", "Algiers Handmade Noodle Rechta"),
    ("dz_algiers_kabylie", "mtewem", "Algiers Garlic Meatball Mtewem"),
    ("dz_algiers_kabylie", "chorba frik", "Algerian Green Wheat Chorba Frik"),
    ("dz_algiers_kabylie", "mahjouba", "Algerian Stuffed Flatbread Mahjouba"),
    ("tn_sfax_djerba", "djerbien", "Djerbian Steamed Spiced Rice"),
    ("tn_sfax_djerba", "jerbi", "Djerbian Steamed Spiced Rice"),
    ("tn_sfax_djerba", "zgougou", "Tunisian Aleppo Pine Nut Pudding"),
    ("tn_sfax_djerba", "kamounia", "Tunisian Cumin Beef Kamounia"),
    ("ma_tangier_rif", "kalinti", "Tangier Chickpea Flour Kalinti"),
    ("ma_tangier_rif", "bissara", "Northern Moroccan Fava Bean Bissara"),
    ("ma_marrakech_atlas", "marrakech", "Marrakech Dish"),
    ("ma_marrakech_atlas", "tanjia", "Marrakech Clay-Urn Lamb Tangia"),
    ("ma_fez_imperial", "pastilla", "Fez Sweet-Savory Chicken Pastilla"),
    ("ma_fez_imperial", "rfissa", "Moroccan Fenugreek Chicken Rfissa"),
    ("et_tigray_amhara", "doro wat", "Ethiopian Berbere Chicken Doro Wat"),
    ("et_tigray_amhara", "éthiopien", "Ethiopian Dish"),
    ("et_addis_shewa", "injera", "Ethiopian Fermented Teff Flatbread Injera"),
    ("et_harar_east", "misir wat", "Ethiopian Spiced Red Lentil Misir Wat"),
    ("er", "zigni", "Eritrean Berbere Beef Stew Zigni"),
    ("gm", "domoda", "Gambian Peanut Stew Domoda"),
    ("gm", "benachin", "Gambian One-Pot Spiced Rice Benachin"),
    ("gh", "kelewele", "Ghanaian Spiced Fried Plantain Kelewele"),
    ("gh", "waakye", "Ghanaian Rice & Beans Waakye"),
    ("ng_igbo_southeast", "egusi", "Nigerian Melon Seed Soup Egusi"),
    ("ng_lagos_yoruba", "jollof", "West African Spiced Jollof Rice"),
    ("ug", "matoke", "Ugandan Steamed Plantain Matoke"),
    ("bw", "seswaa", "Botswanan Pounded Slow-Cooked Beef Seswaa"),
]


def harvest_marmiton_fr(session: requests.Session, collector: LocalHarvestCollector) -> None:
    print(f"[fr/marmiton] Running {len(FRENCH_AFRICA_QUERIES)} French queries on Marmiton...", flush=True)
    added = 0
    seen_urls: Set[str] = set()
    link_re = re.compile(r'href=["\'](/recettes/recette_[^"\']+\.aspx)["\']')

    for leaf_id, query, en_hint in FRENCH_AFRICA_QUERIES:
        if collector.leaf_full(leaf_id):
            continue
        search_url = f"https://www.marmiton.org/recettes/recherche.aspx?aqt={quote(query)}"
        st, page, _ = polite_get(session, search_url, min_delay=0.25)
        if st != 200 or not page:
            continue
        links = []
        for path in link_re.findall(page):
            full = "https://www.marmiton.org" + path
            if full not in seen_urls:
                seen_urls.add(full)
                links.append(full)
        got = 0
        for rec_url in links[:6]:
            if got >= 3 or collector.leaf_full(leaf_id):
                break
            # Fast URL slug filter first to skip obvious Marmiton sidebar/popular recipes!
            slug_part = rec_url.split("/recette_")[-1].replace("-", " ").replace("_", " ")
            pst, phtml, final_u = polite_get(session, rec_url, min_delay=0.25)
            if pst != 200 or not phtml:
                continue
            obj = extract_jsonld_recipe(phtml)
            if not obj:
                continue
            name = str(obj.get("name") or "").strip()
            desc = str(obj.get("description") or "").strip()
            kws = str(obj.get("keywords") or "")
            # STRICT distinctive token check on title + URL slug + keywords!
            if not matches_distinctive(f"{name} {slug_part} {kws}", query):
                continue
            ings = obj.get("recipeIngredient") or []
            inst = obj.get("recipeInstructions") or ""
            if isinstance(inst, list):
                inst = " ".join(str(x.get("text", x) if isinstance(x, dict) else x) for x in inst)
            cook_m = parse_iso_minutes(obj.get("totalTime") or obj.get("cookTime"))
            if collector.add(
                title=name,
                en_title_hint=en_hint,
                ingredients=ings,
                blurb=desc or name,
                leaf_id=leaf_id,
                source_lang="fr",
                source_url=final_u,
                cook_minutes=cook_m,
                instructions=str(inst),
            ):
                added += 1
                got += 1
    print(f"[fr/marmiton] Added {added} French recipes", flush=True)


# ---------------------------------------------------------------------------
# MODULE 6: Portuguese (pt) & MODULE 7: Spanish (es)
# ---------------------------------------------------------------------------

PORTUGUESE_AFRICA_QUERIES: List[Tuple[str, str, str]] = [
    ("ao", "muamba", "Angolan Palm-Nut Chicken Muamba"),
    ("ao", "moamba", "Angolan Palm-Nut Chicken Muamba"),
    ("ao", "calulu angolano", "Angolan Fish & Okra Calulu"),
    ("ao", "mufete", "Angolan Grilled Fish & Bean Mufete"),
    ("ao", "funge", "Angolan Cassava Flour Funge"),
    ("ao", "ginguba", "Angolan Peanut Chicken Stew"),
    ("ao", "kizaca", "Angolan Cassava Leaf Kizaca"),
    ("ao", "cocada amarela", "Angolan Spiced Egg Yolk Cocada"),
    ("ao", "angolano", "Angolan Dish"),
    ("cv", "cachupa", "Cape Verdean Slow-Simmered Cachupa"),
    ("cv", "pastel com diabo", "Cape Verdean Spicy Tuna Plantain Pastry"),
    ("cv", "xerém", "Cape Verdean Cornmeal Xerem"),
    ("cv", "djagacida", "Cape Verdean Bean & Cornmeal Djagacida"),
    ("cv", "cabo verde", "Cape Verdean Dish"),
    ("gw", "mancarra", "Guinea-Bissau Peanut Stew Caldo de Mancarra"),
    ("gw", "chabéu", "Guinea-Bissau Palm-Nut Stew Caldo de Chabeu"),
    ("gw", "cafriela", "Guinea-Bissau Grilled Lime Chicken Cafriela"),
    ("gw", "guiné bissau", "Guinea-Bissau Dish"),
    ("st", "calulu", "Sao Tomean Fish & Herb Calulu"),
    ("st", "são tomé", "Sao Tomean Dish"),
    ("st", "molho no fogo", "Sao Tomean Spicy Fish Stew"),
    ("st", "izaquente", "Sao Tomean Breadfruit Seed Stew"),
    ("mz", "zambeziana", "Mozambican Coconut Lime Grilled Chicken"),
    ("mz", "matapa", "Mozambican Cassava Leaf Peanut Matapa"),
    ("mz", "moçambique", "Mozambican Dish"),
    ("mz", "chamussas", "Mozambican Spiced Samosas"),
    ("mz", "mucapata", "Mozambican Coconut Rice & Bean Mucapata"),
    ("mz", "badjias", "Mozambican Black-Eyed Pea Fritters Badjias"),
    ("mz", "xima", "Mozambican Maize Porridge Xima"),
]

SPANISH_GQ_QUERIES: List[Tuple[str, str, str]] = [
    ("gq", "guinea ecuatorial", "Equatoguinean Dish"),
    ("gq", "pepesup", "Equatoguinean Spicy Fish Pepesup"),
    ("gq", "bambucha", "Equatoguinean Cassava Leaf Bambucha"),
    ("gq", "cacahuete pollo", "Equatoguinean Peanut Chicken Stew"),
    ("gq", "akwadu", "Equatoguinean Baked Banana & Coconut Akwadu"),
    ("gq", "yuca pescado", "Equatoguinean Grilled Fish & Cassava"),
]


# ---------------------------------------------------------------------------
# MODULE 8: Swahili (sw) from Malkia wa Jiko & Mapishi Classic
# ---------------------------------------------------------------------------

SWAHILI_LEAF_MAP: List[Tuple[str, List[str]]] = [
    ("tz_zanzibar", ["urojo", "zanzibar", "pweza", "biriani", "mkate wa sinia", "mkate wa ufuta", "vibibi", "visheti", "kachori", "katlesi", "kuku wa kupaka", "ndizi za nazi", "muhogo wa nazi", "mahamri", "viazi vya karai"]),
    ("ke", ["githeri", "mukimo", "nyama choma", "sukuma wiki", "mandazi", "chapati", "matumbo", "ugali", "maharagwe", "pilau ya nyama", "pilau ya kuku", "mbaazi", "sambusa", "bhajia"]),
    ("ug", ["matoke", "ndizi nyama", "ndizi za nyama", "maharage ya nazi", "rolex", "luwombo", "samaki wa kupaka", "mchuzi wa karanga"]),
    ("tz_mainland", ["dagaa", "wali wa nazi", "mchuzi wa samaki", "mchuzi wa kuku", "mchuzi wa nyama", "mishkaki", "makande", "ugali", "pilau", "vitumbua", "maandazi", "supu", "chipsi mayai", "ndizi", "kunde", "maharage", "mboga", "samaki", "kuku", "nyama", "wali"]),
]


def extract_swahili_ingredients(html_body: str) -> List[str]:
    text = re.sub(r"<(?:br|p|li|div|tr)[^>]*>", "\n", html_body, flags=re.I)
    text = strip_tags(text.replace("\n", " ||NL|| "))
    lines = [l.strip() for l in text.split("||NL||") if l.strip()]

    ings: List[str] = []
    in_ing = False
    for line in lines:
        low = line.lower()
        if re.match(r"^(?:mahitaji|viungo|vipimo|vifaa|vitu vinavyohitajika|ingredients)\b", low):
            in_ing = True
            if ":" in line and len(line.split(":", 1)[1].strip()) > 6:
                for p in re.split(r"[,;]+", line.split(":", 1)[1]):
                    if 2 <= len(p.strip()) <= 100:
                        ings.append(p.strip())
            continue
        if in_ing:
            if re.match(r"^(?:jinsi|maandalizi|namna|hatua|njia|maelekezo|method|directions|utayarishaji|pika|anza)\b", low):
                break
            if len(line) > 115 or len(line.split()) > 16:
                if len(ings) >= 4:
                    break
                continue
            if 2 <= len(line) <= 115:
                ings.append(line)
                if len(ings) >= 22:
                    break
    return ings


def assign_swahili_leaf(title: str, body_text: str, collector: LocalHarvestCollector) -> str:
    blob = f"{title} {body_text[:400]}".lower()
    for lid, kws in SWAHILI_LEAF_MAP:
        if any(k in blob for k in kws):
            if not collector.leaf_full(lid):
                return lid
    for fallback in ("tz_mainland", "ug", "ke", "tz_zanzibar"):
        if not collector.leaf_full(fallback):
            return fallback
    return "tz_mainland"


def harvest_swahili_sites(session: requests.Session, collector: LocalHarvestCollector) -> None:
    print("[sw] Harvesting Swahili recipes from malkiawajiko.food.blog & mapishiclassic.blogspot.com...", flush=True)
    added = 0

    for page_num in range(1, 4):
        api_url = f"https://public-api.wordpress.com/wp/v2/sites/malkiawajiko.food.blog/posts?per_page=50&page={page_num}"
        st, txt, _ = polite_get(session, api_url, min_delay=0.3)
        if st != 200 or not txt or not txt.strip().startswith("["):
            break
        try:
            posts = json.loads(txt)
        except Exception:
            break
        if not posts:
            break
        for p in posts:
            raw_title = strip_tags((p.get("title") or {}).get("rendered", ""))
            content = (p.get("content") or {}).get("rendered", "")
            link = p.get("link") or ""
            if not raw_title or not content or not link:
                continue
            if NON_DISH_SPAM_RE.search(raw_title):
                continue
            if not re.search(r"\b(mahitaji|viungo|vipimo)\b", content, re.I):
                continue
            ings = extract_swahili_ingredients(content)
            if len(ings) < 4:
                continue
            excerpt = strip_tags((p.get("excerpt") or {}).get("rendered", ""))
            lid = assign_swahili_leaf(raw_title, excerpt, collector)
            if collector.add(
                title=raw_title,
                ingredients=ings,
                blurb=excerpt or raw_title,
                leaf_id=lid,
                source_lang="sw",
                source_url=link,
                instructions=strip_tags(content)[:600],
            ):
                added += 1

    st, sm, _ = polite_get(session, "https://mapishiclassic.blogspot.com/sitemap.xml", min_delay=0.3)
    if st == 200 and sm:
        urls = re.findall(r"<loc>([^<]+)</loc>", sm)
        for u in urls[:75]:
            pst, phtml, final_u = polite_get(session, u, min_delay=0.25)
            if pst != 200 or not phtml:
                continue
            m_t = re.search(r"<h3[^>]*post-title[^>]*>(.*?)</h3>", phtml, re.I | re.S) or re.search(r"<title>(.*?)</title>", phtml, re.I | re.S)
            raw_title = strip_tags(m_t.group(1)) if m_t else ""
            raw_title = re.sub(r"\s*\([^)]*\)\s*$", "", raw_title).strip()
            m_b = re.search(r"post-body[^>]*>(.*?)<div[^>]*post-footer", phtml, re.I | re.S)
            body = m_b.group(1) if m_b else phtml
            ings = extract_swahili_ingredients(body)
            if len(ings) < 4:
                continue
            lid = assign_swahili_leaf(raw_title, strip_tags(body)[:400], collector)
            if collector.add(
                title=raw_title,
                ingredients=ings,
                blurb=strip_tags(body)[:240] or raw_title,
                leaf_id=lid,
                source_lang="sw",
                source_url=final_u,
                instructions=strip_tags(body)[:600],
            ):
                added += 1

    print(f"[sw] Added {added} Swahili recipes", flush=True)


# ---------------------------------------------------------------------------
# MODULE 9: Afrikaans (af) from Rooi Rose WP REST + Boerekos Blog
# ---------------------------------------------------------------------------

AFRIKAANS_QUERIES: List[Tuple[str, str, str]] = [
    ("na", "wildspastei", "Namibian Venison Pie"),
    ("na", "kudu", "Namibian Kudu Stew"),
    ("na", "springbok", "Namibian Springbok Bredie"),
    ("na", "potjiekos", "Namibian Cast-Iron Potjiekos"),
    ("na", "roosterkoek", "Namibian Fire-Grilled Roosterkoek"),
    ("na", "biltong", "Namibian Spiced Biltong Dish"),
    ("na", "braaibroodjie", "Southern African Grilled Cheese Sandwich"),
    ("bw", "seswaa", "Botswanan Pounded Beef Stew"),
    ("bw", "mieliepap", "Southern African Maize Pap & Relish"),
    ("bw", "beesstert", "Southern African Oxtail Potjie"),
    ("ls", "forel", "Lesotho Highland Trout"),
    ("ls", "stampmielies", "Southern African Samp & Beans"),
    ("sz", "pampoen", "Southern African Spiced Pumpkin & Greens"),
    ("zw", "boerewors", "Southern African Spiced Sausage Stew"),
    ("za_joburg_braai", "chakalaka", "South African Spicy Chakalaka Relish"),
    ("za_joburg_braai", "vetkoek", "South African Fried Dough Vetkoek"),
    ("za_joburg_braai", "skilpadjies", "South African Lamb Liver Skilpadjies"),
    ("za_joburg_braai", "malvapoeding", "South African Apricot Malva Pudding"),
    ("za_joburg_braai", "melktert", "South African Cinnamon Milk Tart"),
    ("za_joburg_braai", "koeksisters", "South African Braided Syrup Koeksisters"),
    ("za_joburg_braai", "hoenderpastei", "South African Spiced Chicken Pie"),
    ("za_joburg_braai", "pampoenkoekies", "South African Cinnamon Pumpkin Fritters"),
    ("za_cape_malay", "bobotie", "Cape Malay Spiced Curried Bobotie"),
    ("za_cape_malay", "waterblommetjiebredie", "Cape Waterblommetjie Lamb Bredie"),
    ("za_cape_malay", "tamatiebredie", "Cape Malay Tomato Lamb Bredie"),
    ("za_cape_malay", "kerrievis", "Cape Malay Pickled Curried Fish"),
    ("za_cape_malay", "sosaties", "Cape Malay Apricot Lamb Sosaties"),
    ("za_cape_malay", "denningvleis", "Cape Malay Tamarind Lamb Denningvleis"),
]


def extract_afrikaans_ingredients(html_body: str) -> List[str]:
    text = re.sub(r"<(?:br|p|li|div|tr)[^>]*>", "\n", html_body, flags=re.I)
    text = strip_tags(text.replace("\n", " ||NL|| "))
    lines = [l.strip() for l in text.split("||NL||") if l.strip()]

    ings: List[str] = []
    in_ing = False
    for line in lines:
        low = line.lower()
        if re.match(r"^(?:bestanddele|jy benodig|benodigdhede|vulsel|deeg|sous)\b", low):
            in_ing = True
            continue
        if in_ing:
            if re.match(r"^(?:metode|aanwysings|bereiding|stappe|so maak jy|voorbereiding|wenk)\b", low):
                break
            if len(line) > 120 or len(line.split()) > 18:
                if len(ings) >= 4:
                    break
                continue
            if 2 <= len(line) <= 120:
                ings.append(line)
                if len(ings) >= 22:
                    break
    return ings


def harvest_afrikaans_sites(session: requests.Session, collector: LocalHarvestCollector) -> None:
    print(f"[af] Harvesting Afrikaans recipes from Rooi Rose WP REST ({len(AFRIKAANS_QUERIES)} queries)...", flush=True)
    added = 0
    seen_ids: Set[int] = set()

    for leaf_id, query, en_hint in AFRIKAANS_QUERIES:
        if collector.leaf_full(leaf_id):
            continue
        api_url = f"https://www.rooirose.co.za/wp-json/wp/v2/posts?search={quote(query)}&per_page=6"
        st, txt, _ = polite_get(session, api_url, min_delay=0.25)
        if st != 200 or not txt or not txt.strip().startswith("["):
            continue
        try:
            posts = json.loads(txt)
        except Exception:
            continue
        got = 0
        for p in posts:
            if got >= 3 or collector.leaf_full(leaf_id):
                break
            pid = p.get("id")
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            raw_title = strip_tags((p.get("title") or {}).get("rendered", ""))
            content = (p.get("content") or {}).get("rendered", "")
            link = p.get("link") or ""
            if not raw_title or not content or not link:
                continue
            if NON_DISH_SPAM_RE.search(raw_title) or re.search(r"\b\d+\s+(?:maniere|resepte|idees|braaibroodjies)\b", raw_title, re.I):
                continue
            if not matches_distinctive(raw_title, query):
                continue
            if "bestanddele" not in content.lower():
                continue
            ings = extract_afrikaans_ingredients(content)
            if len(ings) < 4:
                continue
            excerpt = strip_tags((p.get("excerpt") or {}).get("rendered", ""))
            if collector.add(
                title=raw_title,
                en_title_hint=en_hint,
                ingredients=ings,
                blurb=excerpt or raw_title,
                leaf_id=leaf_id,
                source_lang="af",
                source_url=link,
                instructions=strip_tags(content)[:600],
            ):
                added += 1
                got += 1

    st, sm, _ = polite_get(session, "https://boerekos-resepte.blogspot.com/sitemap.xml", min_delay=0.3)
    if st == 200 and sm:
        for u in re.findall(r"<loc>([^<]+)</loc>", sm)[:22]:
            pst, phtml, final_u = polite_get(session, u, min_delay=0.25)
            if pst != 200 or "bestanddele" not in phtml.lower():
                continue
            m_t = re.search(r"<h3[^>]*post-title[^>]*>(.*?)</h3>", phtml, re.I | re.S)
            raw_title = strip_tags(m_t.group(1)) if m_t else ""
            m_b = re.search(r"post-body[^>]*>(.*?)<div[^>]*post-footer", phtml, re.I | re.S)
            body = m_b.group(1) if m_b else ""
            ings = extract_afrikaans_ingredients(body)
            if len(ings) < 4 or not raw_title:
                continue
            lid = "za_cape_malay" if any(k in raw_title.lower() for k in ("bobotie", "bredie", "kerrie", "sosatie")) else "za_joburg_braai"
            if collector.add(
                title=raw_title,
                ingredients=ings,
                blurb=strip_tags(body)[:220] or raw_title,
                leaf_id=lid,
                source_lang="af",
                source_url=final_u,
            ):
                added += 1

    print(f"[af] Added {added} Afrikaans recipes", flush=True)


# ---------------------------------------------------------------------------
# MODULE 10: Local-Language Wikibooks & Wikipedia (Full Wikitext Batch!)
#            Fixes MediaWiki exlimit=1 bug by fetching prop=revisions&rvslots=main!
# ---------------------------------------------------------------------------

AR_WIKIBOOKS_LEAF_MAP: List[Tuple[str, List[str]]] = [
    ("eg_cairo_delta", ["كشري", "ملوخية", "طعمية", "فول", "أم علي", "بسبوسة", "مسقعة", "فتة"]),
    ("lb", ["تبولة", "فتوش", "حمص", "متبل", "كبة", "مجدرة", "بابا غنوج", "شاورما", "فلافل", "مناقيش"]),
    ("sy", ["شيش برك", "محمرة", "شاكرية", "يبرق", "حراق"]),
    ("jo", ["منسف", "مقلوبة", "عرايس", "قلاية"]),
    ("ps", ["مسخن", "كنافة", "مفتول"]),
    ("iq", ["دولمة", "مسكوف", "قوزي", "تشريب"]),
    ("sa_najd_riyadh", ["كبسة", "جريش", "مرقوق", "مطازيز", "سليق"]),
    ("ye", ["مندي", "سلتة", "زربيان", "بنت الصحن"]),
    ("ma_fez_imperial", ["طاجين", "كسكس", "حريرة", "بسطيلة", "مغربي", "زعلوك", "مسمن", "بغرير"]),
    ("dz_algiers_kabylie", ["شربة فريك", "جزائري", "بوراك", "شخشوخة", "مثوم"]),
    ("tn_tunis_north", ["تونسي", "بريك", "لبلابي", "شكشوكة"]),
    ("sd", ["سوداني", "ملاح", "كسرة", "قراصة"]),
    ("ly", ["ليبي", "بازين", "مبكبكة"]),
]

# Authentic local-language Wikipedia articles covering ALL zero/thin leaves + indigenous languages!
WIKI_LOCAL_DISHES: List[Tuple[str, str, str, str, List[str]]] = [
    # Amharic (am) — Ethiopia & Eritrea
    ("am", "et_addis_shewa", "እንጀራ", "Injera Fermented Teff Flatbread", ["ጤፍ", "ውሃ", "እርሾ", "ዱቄት", "ገብስ", "ስንዴ", "ማሽላ", "በቆሎ"]),
    ("am", "et_addis_shewa", "ዶሮ ወጥ", "Doro Wat Berbere Chicken Stew", ["ዶሮ", "በርበሬ", "ሽንኩርት", "ቅቤ", "እንቁላል", "ነጭ ሽንኩርት", "ዝንጅብል", "ጨው", "ኮረሪማ", "ሎሚ"]),
    ("am", "et_gurage_south", "ክትፎ", "Gurage Kitfo Spiced Minced Beef", ["ሥጋ", "ቅቤ", "ሚጥሚጣ", "ኮረሪማ", "አይብ", "ጎመን", "ጨው", "በሬ", "ቆጮ"]),
    ("am", "et_tigray_amhara", "ሽሮ", "Shiro Spiced Chickpea Stew", ["ሽምብራ", "አተር", "በርበሬ", "ሽንኩርት", "ነጭ ሽንኩርት", "ዘይት", "ቅቤ", "ጨው", "ዝንጅብል"]),
    ("am", "et_tigray_amhara", "ገንፎ", "Genfo Highland Barley Porridge", ["ገብስ", "ዱቄት", "ቅቤ", "በርበሬ", "ውሃ", "ጨው", "እርጎ", "ስንዴ"]),
    ("am", "et_harar_east", "ወጥ", "Ethiopian Spiced Wat Stew", ["በርበሬ", "ሽንኩርት", "ቅቤ", "ሥጋ", "ዶሮ", "ምስር", "ነጭ ሽንኩርት", "ዝንጅብል", "ጨው"]),
    # Somali (so) — Somalia & Djibouti
    ("so", "so", "Canjeero", "Somali Spongy Flatbread Canjeero", ["bur", "sonkor", "cusbo", "biyo", "khamiir", "saliid", "masago", "subag", "galley"]),
    ("so", "so", "Bariis", "Somali Spiced Rice Bariis Iskukaris", ["bariis", "hilib", "basal", "toon", "yaanyo", "xawaash", "saliid", "qorfe", "heyl", "cusbo", "baradho", "sabiib", "biyo"]),
    ("so", "so", "Sambuus", "Somali Spiced Meat Sambusa", ["bur", "hilib", "basal", "toon", "basbaas", "saliid", "cusbo", "xawaash", "kabsar"]),
    ("so", "so", "Xalwo", "Somali Spiced Saffron Halwo", ["sonkor", "subag", "saliid", "heyl", "biyo", "lawska", "qorfe", "nishaa", "loos"]),
    ("so", "dj", "Laxox", "Djiboutian Spongy Flatbread Lahoh", ["bur", "masago", "biyo", "cusbo", "khamiir", "subag", "malab", "sonkor"]),
    # Hausa (ha) — Northern Nigeria & Niger
    ("ha", "ng_north_hausa", "Tuwon shinkafa", "Hausa Mashed Rice Tuwo Shinkafa", ["shinkafa", "ruwa", "gishiri", "miya", "kuka", "taushe", "nama"]),
    ("ha", "ng_north_hausa", "Miyar taushe", "Hausa Pumpkin & Peanut Soup", ["kabewa", "gyada", "nama", "albasa", "tumatir", "attarugu", "man ja", "daddawa", "alayyahu", "gishiri"]),
    ("ha", "ng_north_hausa", "Miyar kuka", "Hausa Baobab Leaf Soup", ["kuka", "nama", "kifi", "daddawa", "man ja", "albasa", "yaji", "gishiri", "kanwa", "ruwa"]),
    ("ha", "ng_north_hausa", "Masa", "Hausa Fermented Rice Cakes Masa", ["shinkafa", "yisti", "sukari", "gishiri", "mai", "albasa", "kanwa", "ruwa", "gero"]),
    ("ha", "ng_north_hausa", "Kilishi", "Hausa Spiced Dried Beef Kilishi", ["nama", "gyada", "yaji", "citta", "kaninfari", "albasa", "gishiri", "tafarnuwa", "barkono"]),
    ("ha", "ng_north_hausa", "Fura da nono", "Hausa Millet Balls & Fermented Milk", ["gero", "nono", "citta", "kaninfari", "barkono", "sukari", "ruwa", "madara"]),
    ("ha", "ng_north_hausa", "Suya", "Hausa Spiced Beef Skewers Suya", ["nama", "gyada", "yaji", "citta", "albasa", "mai", "gishiri", "tumatir", "barkono"]),
    ("ha", "ne", "Dambu", "Nigerien & Hausa Steamed Millet Dambu", ["gero", "zogale", "gyada", "albasa", "mai", "gishiri", "barkono", "tumatir", "shinkafa"]),
    # Yoruba (yo) — Lagos/Yoruba & Benin
    ("yo", "ng_lagos_yoruba", "Àmàlà", "Yoruba Yam Flour Amala", ["elubo", "iṣu", "omi", "ewedu", "gbegiri", "epo pupa", "ata", "iyọ", "paki"]),
    ("yo", "ng_lagos_yoruba", "Ẹ̀fọ́ rírò", "Yoruba Rich Spinach Stew Efo Riro", ["ẹfọ", "epo pupa", "ata", "àlùbọ́sà", "ẹja", "ẹran", "irú", "iyọ", "tòmátì"]),
    ("yo", "ng_lagos_yoruba", "Mọ́ín-mọ́ín", "Yoruba Steamed Bean Pudding Moin-Moin", ["ẹ̀wà", "ata", "àlùbọ́sà", "epo", "ẹja", "ẹyin", "iyọ", "omi"]),
    ("yo", "ng_lagos_yoruba", "Àkàrà", "Yoruba Black-Eyed Pea Fritters Akara", ["ẹ̀wà", "ata", "àlùbọ́sà", "epo", "iyọ", "omi"]),
    ("yo", "ng_igbo_southeast", "Ọbẹ̀ ẹ̀gúsí", "Nigerian Melon Seed Soup Egusi", ["ẹ̀gúsí", "epo pupa", "ẹfọ", "ẹran", "ẹja", "ata", "àlùbọ́sà", "irú", "iyọ"]),
    # Malagasy (mg) — Madagascar
    ("mg", "mg", "Romazava", "Malagasy Beef & Greens Broth Romazava", ["hena", "omby", "anana", "voatabia", "tongolo", "sakamalaho", "sira", "rano", "anamalao"]),
    ("mg", "mg", "Ravitoto", "Malagasy Pounded Cassava Leaves Ravitoto", ["ravitoto", "henakisoa", "hena", "tongolo gasy", "tongolo", "sira", "rano", "menaka", "voanio"]),
    ("mg", "mg", "Mofo gasy", "Malagasy Sweet Rice Cakes Mofo Gasy", ["vary", "lafarinina", "siramamy", "rano", "masirasira", "menaka", "sira", "voanio"]),
    ("mg", "mg", "Vary amin'anana", "Malagasy Rice & Greens Porridge", ["vary", "anana", "hena", "voatabia", "tongolo", "sakamalaho", "sira", "rano", "menaka"]),
    # French Wikipedia for ultra-thin African leaves (Ethiopia, Eritrea, Somalia, Burundi, Zambia, Malawi, South Sudan, Sierra Leone, Liberia, Guinea-Bissau)
    ("fr", "et_gurage_south", "Kitfo", "Gurage Spiced Minced Beef Kitfo", ["bœuf", "beurre", "mitmita", "cardamome", "fromage", "chou", "kocho", "épices", "piment"]),
    ("fr", "et_harar_east", "Wat (plat)", "Ethiopian Spiced Berbere Stew Wat", ["poulet", "bœuf", "berbéré", "oignon", "beurre", "ail", "gingembre", "lentilles", "œuf"]),
    ("fr", "et_tigray_amhara", "Shiro (plat)", "Ethiopian Spiced Chickpea Shiro", ["pois chiches", "oignon", "ail", "berbéré", "gingembre", "tomate", "huile", "beurre", "fèves"]),
    ("fr", "et_addis_shewa", "Injera", "Ethiopian Fermented Teff Flatbread Injera", ["teff", "eau", "farine", "sorgho", "orge", "blé", "levain", "sel"]),
    ("fr", "er", "Zigni", "Eritrean Berbere Beef Stew Zigni", ["bœuf", "berbéré", "oignon", "tomate", "ail", "beurre", "gingembre", "huile", "cardamome"]),
    ("fr", "so", "Canjeero", "Somali Fermented Flatbread Canjeero", ["farine", "sorgho", "maïs", "eau", "sucre", "levure", "sel", "huile", "beurre"]),
    ("fr", "so", "Bariis iskukaris", "Somali Spiced Rice Bariis Iskukaris", ["riz", "viande", "oignon", "ail", "tomate", "cardamome", "cannelle", "cumin", "clou de girofle", "raisins"]),
    ("fr", "zm", "Nshima", "Zambian Maize Porridge Nshima", ["maïs", "farine", "eau", "sel", "légumes", "poisson", "viande", "haricots", "tomate"]),
    ("fr", "mw", "Nsima", "Malawian Maize Porridge Nsima", ["maïs", "farine", "eau", "sel", "poisson", "haricots", "légumes", "tomate", "arachide"]),
    ("fr", "bi", "Isombe", "Burundian Cassava Leaf & Peanut Isombe", ["feuilles de manioc", "arachide", "huile de palme", "oignon", "ail", "tomate", "aubergine", "sel", "poisson"]),
    ("fr", "ss", "Kisra", "South Sudanese Fermented Sorghum Kisra", ["sorgho", "farine", "eau", "sel", "mil", "levain", "blé", "gombo"]),
    ("fr", "sd", "Asida", "Sudanese Sorghum Porridge Asida", ["sorgho", "farine", "eau", "sel", "beurre", "miel", "viande", "tomate", "gombo"]),
    ("fr", "sl", "Sauce feuille de manioc", "Sierra Leonean Cassava Leaf Plasas", ["feuilles de manioc", "huile de palme", "arachide", "poisson", "viande", "oignon", "piment", "sel"]),
    ("fr", "lr", "Riz wolof", "West African Spiced Jollof Rice", ["riz", "tomate", "oignon", "piment", "huile", "ail", "gingembre", "poulet", "poivron"]),
    ("fr", "ng_igbo_southeast", "Soupe egusi", "Nigerian Melon Seed Soup Egusi", ["egusi", "huile de palme", "épinards", "viande", "poisson", "oignon", "piment", "crevettes", "sel"]),
    ("fr", "ng_north_hausa", "Suya", "Northern Nigerian Spiced Beef Suya", ["bœuf", "arachide", "gingembre", "piment", "ail", "oignon", "clou de girofle", "sel", "huile"]),
    ("fr", "gh", "Waakye", "Ghanaian Rice & Beans Waakye", ["riz", "haricots", "sorgho", "sel", "eau", "tomate", "oignon", "piment", "banane plantain"]),
    ("fr", "gh", "Banku", "Ghanaian Fermented Corn & Cassava Banku", ["maïs", "manioc", "eau", "sel", "poisson", "piment", "tomate", "oignon"]),
    ("fr", "zw", "Sadza", "Zimbabwean Maize Sadza", ["maïs", "farine", "eau", "sel", "viande", "légumes", "tomate", "oignon", "chou"]),
    ("fr", "bw", "Seswaa", "Botswanan Pounded Slow-Cooked Beef Seswaa", ["bœuf", "chèvre", "sel", "eau", "oignon", "poivre", "maïs", "légumes"]),
    # Portuguese Wikipedia for Lusophone Africa thin leaves (gw, cv, st, ao, mz)
    ("pt", "gw", "Caldo de mancarra", "Guinea-Bissau Peanut Stew Caldo de Mancarra", ["amendoim", "frango", "galinha", "cebola", "alho", "tomate", "limão", "malagueta", "sal", "óleo de palma", "arroz"]),
    ("pt", "gw", "Caldo de chabéu", "Guinea-Bissau Palm-Nut Stew Caldo de Chabeu", ["óleo de palma", "dendê", "frango", "carne", "peixe", "cebola", "alho", "quiabo", "malagueta", "sal", "arroz"]),
    ("pt", "cv", "Cachupa", "Cape Verdean Slow-Simmered Cachupa", ["milho", "feijão", "mandioca", "batata-doce", "couve", "cebola", "alho", "peixe", "carne", "louro", "azeite"]),
    ("pt", "cv", "Xerém", "Cape Verdean Cornmeal Xerem", ["milho", "água", "sal", "manteiga", "leite de coco", "cebola", "carne", "peixe", "azeite"]),
    ("pt", "st", "Calulu", "Sao Tomean Fish & Herb Calulu", ["peixe", "óleo de palma", "quiabo", "cebola", "alho", "tomate", "beringela", "folhas", "malagueta", "sal"]),
    ("pt", "ao", "Muamba de galinha", "Angolan Palm-Nut Chicken Muamba", ["galinha", "frango", "óleo de palma", "dendê", "quiabo", "cebola", "alho", "gindungo", "abóbora", "sal"]),
    ("pt", "ao", "Mufete", "Angolan Grilled Fish & Bean Mufete", ["peixe", "feijão", "óleo de palma", "mandioca", "batata-doce", "banana-pão", "cebola", "vinagre", "limão"]),
    ("pt", "mz", "Matapa", "Mozambican Cassava Leaf Peanut Matapa", ["folhas de mandioca", "amendoim", "leite de coco", "camarão", "caranguejo", "alho", "cebola", "sal"]),
    # Arabic Wikipedia for ultra-thin Arab leaves (bh, kw, qa, sd, ss, sa_hijaz_jeddah, sa_asir_eastern, om)
    ("ar", "bh", "محمر (طعام)", "Bahraini Sweet Date Rice Muhammar", ["أرز", "تمر", "دبس", "سكر", "هيل", "زعفران", "سمن", "سمك", "ماء ورد"]),
    ("ar", "bh", "مجبوس", "Gulf Spiced Rice Machboos", ["أرز", "دجاج", "لحم", "بصل", "ثوم", "طماطم", "لومي", "هيل", "قرفة", "قرنفل", "كركم"]),
    ("ar", "kw", "مطبق سمك", "Kuwaiti Spiced Fish Rice Mutabbaq Samak", ["سمك", "زبيدي", "أرز", "بصل", "ثوم", "لومي", "كركم", "بهارات", "كزبرة", "زبيب"]),
    ("ar", "kw", "مربين", "Kuwaiti Spiced Shrimp Rice Murabyan", ["روبيان", "جمبري", "أرز", "بصل", "ثوم", "لومي", "كزبرة", "شبت", "بهارات", "كركم"]),
    ("ar", "qa", "مضروبة", "Qatari Spiced Chicken Porridge Madrouba", ["أرز", "دجاج", "بصل", "ثوم", "طماطم", "لومي", "كركم", "سمن", "كزبرة", "بهارات"]),
    ("ar", "sd", "ملاح الويكة", "Sudanese Dried Okra Stew Mullah Weka", ["بامية", "ويكة", "لحم", "بصل", "ثوم", "طماطم", "كزبرة", "ملح", "زيت"]),
    ("ar", "sd", "كسرة (خبز)", "Sudanese Fermented Sorghum Flatbread Kisra", ["ذرة", "دقيق", "ماء", "ملح", "خميرة", "ملاح"]),
    ("ar", "ss", "عصيدة", "Sudanese & South Sudanese Sorghum Asida", ["دقيق", "ذرة", "ماء", "ملح", "سمن", "عسل", "ملاح", "لحم"]),
    ("ar", "sa_hijaz_jeddah", "سليق", "Hijazi Creamy Milk Rice Saleeg", ["أرز", "دجاج", "حليب", "سمن", "مستكة", "هيل", "ملح", "فلفل"]),
    ("ar", "sa_hijaz_jeddah", "مطبق", "Hijazi Crispy Stuffed Mutabbaq", ["دقيق", "لحم", "كراث", "بيض", "طماطم", "بصل", "ملح", "زيت", "بهارات"]),
    ("ar", "sa_asir_eastern", "عريكة", "Asiri Whole-Wheat Honey Mash Areeka", ["دقيق", "بر", "تمر", "سمن", "عسل", "ماء", "ملح"]),
    ("ar", "sa_asir_eastern", "حنيذ", "Southern Saudi Slow-Roasted Lamb Haneeth", ["لحم", "مرخ", "ملح", "بهارات", "أرز", "بصل", "هيل", "قرفة"]),
    ("ar", "om", "شواء عماني", "Omani Underground Spiced Lamb Shuwa", ["لحم", "ثوم", "خل", "تمر", "كمون", "كزبرة", "فلفل", "قرنفل", "هيل", "ملح", "أوراق الموز"]),
    ("ar", "om", "حلوى عمانية", "Omani Saffron Rosewater Halwa", ["سكر", "نشا", "ماء ورد", "زعفران", "هيل", "سمن", "مكسرات", "لوز"]),
    ("ar", "mr", "ثييبودين", "Mauritanian & Senegalese Fish & Rice Thieboudienne", ["سمك", "أرز", "طماطم", "بصل", "ثوم", "جزر", "ملفوف", "زيت", "فلفل"]),
]


def clean_wikitext_intro(wt: str) -> str:
    intro = wt.split("==")[0]
    intro = re.sub(r"\{\{[^}]*\}\}", " ", intro, flags=re.S)
    intro = re.sub(r"\{\{[^}]*\}\}", " ", intro, flags=re.S)
    intro = re.sub(r"\[\[(?:File|Image|ملف|صورة|Fichier|Ficheiro):[^\]]+\]\]", " ", intro, flags=re.I)
    intro = re.sub(r"\[\[([^|\]]+\|)?([^\]]+)\]\]", r"\2", intro)
    intro = re.sub(r"<ref[^>]*>.*?</ref>", " ", intro, flags=re.S | re.I)
    intro = re.sub(r"<[^>]+>", " ", intro)
    intro = re.sub(r"'''?", "", intro)
    intro = re.sub(r"\s+", " ", intro).strip()
    return intro


def harvest_wikimedia_local(session: requests.Session, collector: LocalHarvestCollector) -> None:
    print("[wiki] Harvesting Arabic Wikibooks & local-language Wikipedia dishes (full wikitext)...", flush=True)
    added = 0

    # 1. Arabic Wikibooks Cookbook
    st, txt, _ = polite_get(
        session,
        "https://ar.wikibooks.org/w/api.php?action=query&list=categorymembers"
        "&cmtitle=" + quote("تصنيف:كتاب_الطبخ") + "&cmlimit=120&cmnamespace=0&format=json",
        headers=WIKI_HEADERS,
        min_delay=0.3,
    )
    if st == 200 and txt:
        try:
            members = json.loads(txt).get("query", {}).get("categorymembers", [])
            titles = [m["title"] for m in members if m["title"].startswith("كتاب الطبخ/")][:80]
            for i in range(0, len(titles), 15):
                batch = titles[i : i + 15]
                q_url = (
                    "https://ar.wikibooks.org/w/api.php?action=query&prop=revisions&rvprop=content&rvslots=main"
                    "&titles=" + quote("|".join(batch)) + "&format=json"
                )
                bst, btxt, _ = polite_get(session, q_url, headers=WIKI_HEADERS, min_delay=0.35)
                if bst != 200 or not btxt:
                    continue
                pages = json.loads(btxt).get("query", {}).get("pages", {})
                for p in pages.values():
                    full_title = p.get("title", "")
                    dish_name = full_title.replace("كتاب الطبخ/", "").strip()
                    revs = p.get("revisions") or []
                    if not revs or not dish_name:
                        continue
                    wikitext = revs[0].get("slots", {}).get("main", {}).get("*", "") or revs[0].get("*", "")
                    m_sec = re.search(r"==\s*(?:المقادير|المكونات)\s*==(.*?)(?:==|$)", wikitext, re.S)
                    if not m_sec:
                        continue
                    raw_lines = [
                        re.sub(r"\[\[([^|\]]+\|)?([^\]]+)\]\]", r"\2", ln.lstrip("*#-• ").strip())
                        for ln in m_sec.group(1).splitlines()
                        if ln.strip().startswith(("*", "-", "#"))
                    ]
                    raw_lines = [re.sub(r"'''?", "", x).strip() for x in raw_lines if len(x.strip()) >= 2]
                    if len(raw_lines) < 4:
                        continue
                    lid = None
                    blob = f"{dish_name} {wikitext[:400]}"
                    for cand_lid, kws in AR_WIKIBOOKS_LEAF_MAP:
                        if any(k in blob for k in kws):
                            lid = cand_lid
                            break
                    if not lid:
                        continue
                    page_url = "https://ar.wikibooks.org/wiki/" + quote(full_title.replace(" ", "_"))
                    intro = clean_wikitext_intro(wikitext)
                    if collector.add(
                        title=dish_name,
                        ingredients=raw_lines,
                        blurb=intro[:240] or dish_name,
                        leaf_id=lid,
                        source_lang="ar",
                        source_url=page_url,
                        instructions=wikitext[:600],
                    ):
                        added += 1
        except Exception as e:
            print(f"[wiki/ar_wikibooks] Err: {e}", flush=True)

    # 2. Local-language Wikipedias using prop=revisions&rvslots=main (returns FULL text for ALL pages in batch!)
    by_lang: Dict[str, List[Tuple[str, str, str, List[str]]]] = collections.defaultdict(list)
    for lang, lid, page_title, en_hint, lex in WIKI_LOCAL_DISHES:
        by_lang[lang].append((lid, page_title, en_hint, lex))

    for lang, items in by_lang.items():
        # Batch up to 12 titles per request so responses stay small and fast
        for i in range(0, len(items), 12):
            batch = items[i : i + 12]
            titles_str = "|".join(x[1] for x in batch)
            api_url = (
                f"https://{lang}.wikipedia.org/w/api.php?action=query&prop=revisions|langlinks"
                f"&rvprop=content&rvslots=main&lllang=en&lllimit=50&redirects=1&titles={quote(titles_str)}&format=json"
            )
            st, txt, _ = polite_get(session, api_url, headers=WIKI_HEADERS, min_delay=0.35, max_bytes=3_000_000)
            if st != 200 or not txt:
                continue
            try:
                data = json.loads(txt).get("query", {})
                pages = data.get("pages", {})
                norm_map = {n["to"]: n["from"] for n in data.get("normalized", [])}
                redir_map = {r["to"]: r["from"] for r in data.get("redirects", [])}
                item_by_title = {x[1]: x for x in batch}
                for p in pages.values():
                    if p.get("missing") is not None:
                        continue
                    revs = p.get("revisions") or []
                    if not revs:
                        continue
                    wt = revs[0].get("slots", {}).get("main", {}).get("*", "") or revs[0].get("*", "")
                    if not wt:
                        continue
                    ptitle = p.get("title", "")
                    orig = redir_map.get(ptitle, ptitle)
                    orig = norm_map.get(orig, orig)
                    info = item_by_title.get(ptitle) or item_by_title.get(orig)
                    if not info:
                        continue
                    lid, _, en_hint, lex = info
                    ll = p.get("langlinks") or []
                    en_from_wiki = ll[0].get("*") if ll else en_hint
                    wt_low = wt.lower()
                    found_ings = [tok for tok in lex if tok.lower() in wt_low]
                    if len(found_ings) < 4:
                        continue
                    intro = clean_wikitext_intro(wt)
                    clean_title = re.sub(r"\s*\([^)]*\)\s*$", "", ptitle).strip()
                    page_url = f"https://{lang}.wikipedia.org/wiki/" + quote(ptitle.replace(" ", "_"))
                    if collector.add(
                        title=clean_title,
                        en_title_hint=en_from_wiki or en_hint,
                        ingredients=found_ings,
                        blurb=intro[:250] or clean_title,
                        leaf_id=lid,
                        source_lang=lang,
                        source_url=page_url,
                        instructions=intro[:600],
                    ):
                        added += 1
            except Exception as e:
                print(f"[wiki/{lang}] Err: {e}", flush=True)

    print(f"[wiki] Added {added} Wikimedia local-language recipes", flush=True)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

GAP_FILL_WIKI_DISHES: List[Tuple[str, str, str, str, List[str]]] = [
    # Remaining 12 zero-hit thin leaves: er, zw, na, mw, rw, bi, mr, bf, tg, sl, cf, ls
    ("fr", "bf", "Babenda", "Burkinabe Babenda Greens & Rice", ["riz", "arachide", "soumbala", "feuilles", "poisson", "oseille", "oignon", "piment", "sel", "eau"]),
    ("fr", "bf", "Tô (plat)", "Burkinabe Millet Porridge To", ["mil", "sorgho", "maïs", "farine", "eau", "gombo", "arachide", "oseille", "tomate", "viande"]),
    ("fr", "bf", "Riz gras", "Burkinabe Spiced Tomato Rice", ["riz", "tomate", "oignon", "huile", "viande", "poulet", "carotte", "chou", "ail", "piment", "sel"]),
    ("fr", "tg", "Fufu", "Togolese Pounded Yam & Plantain Fufu", ["igname", "manioc", "banane plantain", "eau", "sauce", "arachide", "palme", "poisson", "viande", "piment"]),
    ("fr", "tg", "Ayimolou", "Togolese Rice & Black-Eyed Peas Ayimolou", ["riz", "haricots", "huile", "oignon", "tomate", "piment", "poisson", "sel", "eau"]),
    ("fr", "tg", "Akoumé", "Togolese Cornmeal Paste Akoume", ["maïs", "farine", "eau", "sel", "gombo", "adémé", "poisson", "huile de palme", "piment"]),
    ("fr", "mr", "Méchoui", "Mauritanian Slow-Roasted Lamb Mechoui", ["mouton", "agneau", "beurre", "sel", "cumin", "ail", "épices", "huile", "poivre"]),
    ("fr", "mr", "Thiakry", "Mauritanian & West African Sweet Millet Couscous", ["mil", "yaourt", "lait", "sucre", "vanille", "muscade", "beurre", "raisins"]),
    ("fr", "rw", "Matoke", "Rwandan & East African Steamed Plantain Matoke", ["banane", "plantain", "tomate", "oignon", "ail", "viande", "arachide", "huile", "sel", "piment"]),
    ("fr", "rw", "Ugali", "Rwandan Maize Porridge Ugali", ["maïs", "farine", "eau", "sel", "légumes", "viande", "poisson", "haricots", "manioc"]),
    ("fr", "bi", "Bugali", "Burundian Cassava & Maize Paste Bugali", ["manioc", "maïs", "farine", "eau", "haricots", "poisson", "légumes", "sel", "banane"]),
    ("fr", "bi", "Saka-saka", "Burundian & Central African Cassava Leaf Stew", ["feuilles de manioc", "huile de palme", "arachide", "oignon", "ail", "poisson", "sel", "piment", "aubergine"]),
    ("fr", "cf", "Maboké", "Central African Banana-Leaf Steamed Fish Maboke", ["poisson", "feuilles", "oignon", "tomate", "piment", "ail", "huile", "sel", "manioc", "citron"]),
    ("fr", "cf", "Koko (plat)", "Central African Gnetum Leaf & Peanut Stew Koko", ["feuilles", "arachide", "huile de palme", "poisson", "viande", "oignon", "sel", "piment", "eau"]),
    ("fr", "sl", "Riz jollof", "Sierra Leonean Spiced Jollof Rice", ["riz", "tomate", "oignon", "piment", "huile", "ail", "gingembre", "poulet", "poivron", "sel"]),
    ("fr", "sl", "Soupe d'arachide", "Sierra Leonean Groundnut Soup", ["arachide", "poulet", "viande", "tomate", "oignon", "piment", "ail", "gingembre", "huile", "sel"]),
    ("fr", "er", "Himbasha", "Eritrean Spiced Wheel Bread Himbasha", ["farine", "blé", "cardamome", "sucre", "levure", "eau", "huile", "sel", "raisins", "beurre"]),
    ("fr", "er", "Ga'at", "Eritrean Highland Barley Porridge Ga'at", ["orge", "farine", "eau", "beurre", "berbéré", "yaourt", "sel", "blé"]),
    ("fr", "mw", "Kondowole", "Malawian Cassava Flour Paste Kondowole", ["manioc", "farine", "eau", "poisson", "sel", "légumes", "tomate", "oignon"]),
    ("fr", "mw", "Chambo", "Malawian Grilled Lake Tilapia Chambo", ["poisson", "tilapia", "citron", "sel", "huile", "tomate", "oignon", "maïs", "piment"]),
    ("fr", "zw", "Biltong", "Southern African Spiced Cured Beef Biltong", ["bœuf", "viande", "sel", "vinaigre", "coriandre", "poivre", "sucre", "épices"]),
    ("fr", "zw", "Chakalaka", "Southern African Spicy Vegetable Chakalaka", ["tomate", "oignon", "carotte", "poivron", "piment", "haricots", "curry", "ail", "gingembre", "huile"]),
    ("fr", "ls", "Pap (plat)", "Lesotho & Southern African Maize Pap", ["maïs", "farine", "eau", "sel", "tomate", "oignon", "viande", "légumes", "épinards"]),
    ("af", "na", "Biltong", "Namibian Spiced Cured Beef Biltong", ["vleis", "bees", "wild", "sout", "asyn", "koljander", "peper", "suiker", "speserye"]),
    ("af", "na", "Potjiekos", "Namibian Cast-Iron Potjiekos Stew", ["vleis", "groente", "aartappels", "wortels", "uie", "knoffel", "wyn", "speserye", "sout", "peper"]),
    ("af", "na", "Boerewors", "Namibian & Southern African Spiced Sausage", ["bees", "skaap", "koljander", "naeltjies", "neutmuskaat", "sout", "peper", "asyn", "vleis"]),
    ("af", "na", "Melktert", "Namibian & South African Cinnamon Milk Tart", ["melk", "meel", "suiker", "eiers", "botter", "kaneel", "sout", "vanielje"]),
    ("af", "ls", "Mieliepap", "Lesotho & Southern African Maize Pap", ["mieliemeel", "water", "sout", "botter", "melk", "tamatie", "uie", "vleis"]),
    ("af", "zw", "Bobotie", "Southern African Spiced Curried Bobotie", ["maalvleis", "kerrie", "uie", "brood", "melk", "eiers", "blatjang", "rosyne", "borrie", "lourierblare"]),
    ("sw", "rw", "Ugali", "Rwandan & East African Maize Ugali", ["unga", "mahindi", "maji", "chumvi", "mboga", "nyama", "samaki", "maharagwe"]),
    ("sw", "bi", "Pilau", "East African Spiced Pilau Rice", ["mchele", "nyama", "kitunguu", "saumu", "tangawizi", "mdalasini", "iliki", "karafuu", "mafuta", "chumvi"]),
    ("sw", "bi", "Chapati", "East African Layered Flatbread Chapati", ["unga", "ngano", "maji", "mafuta", "chumvi", "samli", "sukari"]),
    ("sw", "rw", "Ndizi", "East African Stewed Plantains", ["ndizi", "nyama", "nyanya", "kitunguu", "mafuta", "chumvi", "nazi", "maji"]),
    ("ar", "er", "إنجيرا", "Eritrean & Ethiopian Fermented Flatbread Injera", ["تيف", "دقيق", "ماء", "ملح", "خميرة", "ذرة", "شعير", "قمح"]),
    ("ar", "mr", "كسكس", "Mauritanian & Maghrebi Steamed Couscous", ["سميد", "قمح", "لحم", "بصل", "جزر", "حمص", "زيت", "ملح", "فلفل", "كركم"]),
    ("ar", "bh", "قوزي", "Bahraini & Gulf Stuffed Roast Lamb Qoozi", ["لحم", "خروف", "أرز", "بصل", "ثوم", "هيل", "قرفة", "زعفران", "زبيب", "لوز", "بيض"]),
    ("ar", "kw", "هريس", "Kuwaiti & Gulf Slow-Cooked Wheat Harees", ["قمح", "حب", "لحم", "دجاج", "سمن", "ملح", "ماء", "قرفة", "سكر"]),
    ("ar", "qa", "ثريد", "Qatari & Gulf Bread & Lamb Broth Thareed", ["خبز", "رقاق", "لحم", "بصل", "طماطم", "بطاطا", "قرع", "لومي", "بهارات", "ملح"]),
    ("ar", "sd", "قراصة", "Sudanese Soft Wheat Flatbread Gurasa", ["دقيق", "قمح", "ماء", "ملح", "خميرة", "زيت", "لحم", "ملاح"]),
    ("ar", "ss", "بامية", "South Sudanese & Nile Okra Stew", ["بامية", "لحم", "بصل", "ثوم", "طماطم", "كزبرة", "زيت", "ملح", "فلفل"]),
    ("pt", "cv", "Pastel com o diabo dentro", "Cape Verdean Spicy Tuna Plantain Pastry", ["batata-doce", "farinha", "milho", "atum", "peixe", "cebola", "tomate", "alho", "malagueta", "azeite", "óleo"]),
    ("pt", "st", "Feijoada", "Sao Tomean & Lusophone Bean Stew", ["feijão", "carne", "cebola", "alho", "tomate", "louro", "azeite", "óleo de palma", "sal", "arroz"]),
    ("pt", "gw", "Cafriela", "Guinea-Bissau Grilled Lime Chicken Cafriela", ["frango", "galinha", "limão", "cebola", "alho", "malagueta", "óleo", "sal", "arroz", "pimenta"]),
]


def run_gap_fill(leaves: Dict[str, Dict[str, Any]]) -> None:
    t0 = time.monotonic()
    collector = LocalHarvestCollector(leaves)
    # 1. Reload existing JSONL records cleanly (re-applying upgraded title/ingredient sanitizers)
    if OUT_JSONL.exists():
        for ln in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            collector.add(
                title=r.get("title", ""),
                en_title_hint=r.get("en_title_hint"),
                ingredients=r.get("ingredients") or [],
                blurb=r.get("blurb", ""),
                leaf_id=r.get("leaf_id", ""),
                source_lang=r.get("source_lang", ""),
                source_url=r.get("source_url", ""),
                cook_minutes=r.get("cook_minutes"),
            )
    before = len(collector.records)
    print(f"[gap-fill] Loaded & polished {before} existing records ({len(collector.leaf_counts)} leaves).", flush=True)

    # 2. Fetch GAP_FILL_WIKI_DISHES via full-wikitext MediaWiki API batching
    sess = requests.Session()
    by_lang: Dict[str, List[Tuple[str, str, str, List[str]]]] = collections.defaultdict(list)
    for lang, lid, page_title, en_hint, lex in GAP_FILL_WIKI_DISHES:
        by_lang[lang].append((lid, page_title, en_hint, lex))

    added_wiki = 0
    for lang, items in by_lang.items():
        for i in range(0, len(items), 12):
            batch = items[i : i + 12]
            titles_str = "|".join(x[1] for x in batch)
            api_url = (
                f"https://{lang}.wikipedia.org/w/api.php?action=query&prop=revisions|langlinks"
                f"&rvprop=content&rvslots=main&lllang=en&lllimit=50&redirects=1&titles={quote(titles_str)}&format=json"
            )
            st, txt, _ = polite_get(sess, api_url, headers=WIKI_HEADERS, min_delay=0.35, max_bytes=3_000_000)
            if st != 200 or not txt:
                continue
            try:
                data = json.loads(txt).get("query", {})
                pages = data.get("pages", {})
                norm_map = {n["to"]: n["from"] for n in data.get("normalized", [])}
                redir_map = {r["to"]: r["from"] for r in data.get("redirects", [])}
                item_by_title = {x[1]: x for x in batch}
                for p in pages.values():
                    if p.get("missing") is not None:
                        continue
                    revs = p.get("revisions") or []
                    if not revs:
                        continue
                    wt = revs[0].get("slots", {}).get("main", {}).get("*", "") or revs[0].get("*", "")
                    if not wt:
                        continue
                    ptitle = p.get("title", "")
                    orig = redir_map.get(ptitle, ptitle)
                    orig = norm_map.get(orig, orig)
                    info = item_by_title.get(ptitle) or item_by_title.get(orig)
                    if not info:
                        continue
                    lid, _, en_hint, lex = info
                    ll = p.get("langlinks") or []
                    en_from_wiki = ll[0].get("*") if ll else en_hint
                    wt_low = wt.lower()
                    found_ings = [tok for tok in lex if tok.lower() in wt_low]
                    if len(found_ings) < 4:
                        continue
                    intro = clean_wikitext_intro(wt)
                    clean_title = re.sub(r"\s*\([^)]*\)\s*$", "", ptitle).strip()
                    page_url = f"https://{lang}.wikipedia.org/wiki/" + quote(ptitle.replace(" ", "_"))
                    if collector.add(
                        title=clean_title,
                        en_title_hint=en_from_wiki or en_hint,
                        ingredients=found_ings,
                        blurb=intro[:250] or clean_title,
                        leaf_id=lid,
                        source_lang=lang,
                        source_url=page_url,
                        instructions=intro[:600],
                    ):
                        added_wiki += 1
            except Exception as e:
                print(f"[gap-fill/wiki/{lang}] Err: {e}", flush=True)
    sess.close()

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for rec in collector.records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    thin_leaves = [lid for lid, meta in leaves.items() if meta["atlas_count"] < 25]
    covered_thin = sum(1 for lid in thin_leaves if collector.leaf_counts.get(lid, 0) > 0)
    missing_thin = [lid for lid in thin_leaves if collector.leaf_counts.get(lid, 0) == 0]
    print(f"[gap-fill] Added {added_wiki} new gap-fill recipes in {time.monotonic() - t0:.1f}s")
    print(f"[gap-fill] Total recipes:  {len(collector.records)}")
    print(f"[gap-fill] Leaves covered: {len(collector.leaf_counts)} / {len(leaves)}")
    print(f"[gap-fill] Thin covered:   {covered_thin} / {len(thin_leaves)}")
    print(f"[gap-fill] By language:    {dict(collector.lang_counts.most_common())}")
    if missing_thin:
        print(f"[gap-fill] Remaining zero-hit thin leaves ({len(missing_thin)}): {missing_thin}")


def main() -> None:
    import sys as _sys
    leaves, _ = load_mena_africa_hierarchy()
    if "--gap-fill" in _sys.argv:
        run_gap_fill(leaves)
        return
    t0 = time.monotonic()
    thin_leaves = [lid for lid, meta in leaves.items() if meta["atlas_count"] < 25]
    print(f"Loaded {len(leaves)} MENA & Africa leaves ({len(thin_leaves)} thin leaves <25 dishes).", flush=True)

    collector = LocalHarvestCollector(leaves)

    def run_task(fn, *args, **kwargs):
        sess = requests.Session()
        try:
            fn(sess, *args, **kwargs)
        finally:
            sess.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=9) as ex:
        futs = [
            ex.submit(harvest_turkish_hf, collector),
            ex.submit(harvest_hebrew_hf, collector),
            ex.submit(run_task, harvest_elwasfa_arabic, collector),
            ex.submit(
                run_task,
                harvest_cookpad_search,
                collector,
                "https://cookpad.com/ir/" + quote("جستجو") + "/{q}",
                r'href=["\'](/ir/[^"\']*/\d+[^"\']*)["\']',
                PERSIAN_QUERIES,
                "fa",
                3,
                "fa/cookpad_ir",
            ),
            ex.submit(
                run_task,
                harvest_cookpad_search,
                collector,
                "https://cookpad.com/fr/recherche/{q}",
                r'href=["\'](/fr/recettes/\d+[^"\']*)["\']',
                FRENCH_AFRICA_QUERIES,
                "fr",
                3,
                "fr/cookpad_fr",
            ),
            ex.submit(run_task, harvest_marmiton_fr, collector),
            ex.submit(
                run_task,
                harvest_cookpad_search,
                collector,
                "https://cookpad.com/pt/busca/{q}",
                r'href=["\'](/pt/receitas/\d+[^"\']*)["\']',
                PORTUGUESE_AFRICA_QUERIES,
                "pt",
                4,
                "pt/cookpad_pt",
            ),
            ex.submit(
                run_task,
                harvest_cookpad_search,
                collector,
                "https://cookpad.com/br/busca/{q}",
                r'href=["\'](/br/receitas/\d+[^"\']*)["\']',
                PORTUGUESE_AFRICA_QUERIES,
                "pt",
                3,
                "pt/cookpad_br",
            ),
            ex.submit(
                run_task,
                harvest_cookpad_search,
                collector,
                "https://cookpad.com/es/buscar/{q}",
                r'href=["\'](/es/recetas/\d+[^"\']*)["\']',
                SPANISH_GQ_QUERIES,
                "es",
                4,
                "es/cookpad_es",
            ),
            ex.submit(run_task, harvest_swahili_sites, collector),
            ex.submit(run_task, harvest_afrikaans_sites, collector),
            ex.submit(run_task, harvest_wikimedia_local, collector),
        ]
        for fut in concurrent.futures.as_completed(futs):
            try:
                fut.result()
            except Exception as e:
                print(f"[worker error] {e}", flush=True)

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for rec in collector.records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    elapsed = time.monotonic() - t0
    covered_leaves = len(collector.leaf_counts)
    covered_thin = sum(1 for lid in thin_leaves if collector.leaf_counts.get(lid, 0) > 0)
    print("\n================ HARVEST SUMMARY (MENA & AFRICA) ================")
    print(f"Elapsed:        {elapsed:.1f}s")
    print(f"Total recipes:  {len(collector.records)}")
    print(f"Leaves covered: {covered_leaves} / {len(leaves)}")
    print(f"Thin covered:   {covered_thin} / {len(thin_leaves)} (<25 dishes in atlas)")
    print(f"By language:    {dict(collector.lang_counts.most_common())}")
    print(f"Top sites:      {dict(collector.site_counts.most_common(12))}")
    missing_thin = [lid for lid in thin_leaves if collector.leaf_counts.get(lid, 0) == 0]
    if missing_thin:
        print(f"Zero-hit thin leaves ({len(missing_thin)}): {missing_thin}")
    print(f"Output written: {OUT_JSONL}")


if __name__ == "__main__":
    main()
