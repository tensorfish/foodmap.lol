#!/usr/bin/env python3
"""
foodmap.lol V10 — Authentic Local-Language Recipe Harvester (Asia & Oceania)

Harvests genuine, real-world regional recipes written in their ORIGINAL LOCAL LANGUAGES
across Asia and Oceania (all 123 leaves in WORLD_HIERARCHY_V9.json with continent
in {"asia", "oceania"}), prioritizing thin leaves (<25 dishes in app/public/model/atlas.json).

Verified open/public local-language sources (HTTP 200, zero CAPTCHA/auth bypass):
  1. Japan (ja): MAFF "うちの郷土料理" (47 prefectures -> all 8 Japan V9 leaves) + sirogohan.com
  2. China / Taiwan / HK / Macau (zh, zh-TW, zh-HK):
     - XiaChuFang Recipe Corpus (streaming HuggingFace JSONL -> all 17 China leaves + HK/MO/TW)
     - iCook.tw (JSON-LD search in Traditional Chinese -> Taiwan 4 leaves, HK, Macau, China thin leaves)
  3. Korea & North Korea (ko): 10000recipe.com (JSON-LD Hangul search -> kp + all 5 KR leaves)
  4. Thailand (th): Wongnai open search API + JSON-LD -> all 4 Thailand leaves
  5. Vietnam (vi): huongnghiepaau.com & beptruong.edu.vn & monngonmoingay.com -> all 5 Vietnam leaves
  6. Indonesia & Timor-Leste (id): LorthGyu/indonesian-recipes (HF) + resepkoki.id -> all 4 ID leaves + tl
  7. Malaysia / Brunei / Singapore (ms): malaysia-ai/resepichenom (HF) + rasa.my -> all 5 MY leaves + bn + sg
  8. South Asia (hi, kn, ta, mr, bn, dv, ur, en):
     - nishamadhulika.com (Hindi pure recipes -> India regional leaves + np)
     - hebbarskitchen.com (/hi/, /kn/, /ta/) -> Hindi/Kannada/Tamil JSON-LD
     - madhurasrecipe.com (Marathi/Maharashtrian) + banglarrannaghor.com (Bengali/Bangladesh)
     - lonumedhu.com (Maldives Dhivehi dv + Maldivian regional recipes -> mv)
  9. Central Asia & Mongolia (uz, ru):
     - zira.uz (Uzbek JSON-LD -> uz)
     - iamcook.ru & povar.ru (Russian-language Central Asia -> kg, tj, kz, uz, tm, mn)
 10. Philippines (tl / en-PH): panlasangpinoy.com, kawalingpinoy.com, foxyfolksy.com (thin regional PH leaves)
 11. Oceania & Rare Asia Thin Leaves (fr, pt, en-AU, en-NZ, en):
     - marmiton.org (French JSON-LD -> pf French Polynesia, nc New Caledonia, vu Vanuatu)
     - chelsea.co.nz (NZ JSON-LD -> nz_south_otago, nz_north_auckland)
     - womensweeklyfood.com.au & recipetineats.com & sbs.com.au (AU regional + Pacific/rare Asia)
     - internationalcuisine.com & grantourismotravels.com & hsaba.com (thin Pacific & Asia leaves)

Output: ml/raw/local_v10_asia_oceania.jsonl
"""

from __future__ import annotations

import collections
import concurrent.futures
import html
import json
import os
import re
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import quote, quote_plus, urljoin, urlparse

import requests

ML_DIR = Path(__file__).resolve().parent
REPO_DIR = ML_DIR.parent
HIER_PATH = ML_DIR / "WORLD_HIERARCHY_V9.json"
ATLAS_PATH = REPO_DIR / "app" / "public" / "model" / "atlas.json"
OUT_PATH = ML_DIR / "raw" / "local_v10_asia_oceania.jsonl"

UA = "Mozilla/5.0 (compatible; FoodmapLolHarvester/10.0; +open-culinary-research)"
HEADERS = {
    "User-Agent": UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ja,zh-CN,zh-TW,ko,th,vi,id,ms,hi,ru,fr,en;q=0.8",
}

# Per-host polite pacing (seconds between requests to the same domain)
HOST_LOCKS: Dict[str, threading.Lock] = {}
HOST_LAST_TS: Dict[str, float] = {}
HOST_GUARD = threading.Lock()


def polite_wait(url: str, min_gap: float = 0.22) -> None:
    host = urlparse(url).netloc.lower()
    with HOST_GUARD:
        lk = HOST_LOCKS.get(host)
        if lk is None:
            lk = threading.Lock()
            HOST_LOCKS[host] = lk
    with lk:
        now = time.monotonic()
        last = HOST_LAST_TS.get(host, 0.0)
        wait = min_gap - (now - last)
        if wait > 0:
            time.sleep(wait)
        HOST_LAST_TS[host] = time.monotonic()


def safe_get(
    session: requests.Session,
    url: str,
    timeout: Tuple[float, float] = (5.0, 9.0),
    max_bytes: int = 2_200_000,
    encoding: Optional[str] = "utf-8",
    min_gap: float = 0.22,
) -> Tuple[int, str, str]:
    polite_wait(url, min_gap=min_gap)
    try:
        r = session.get(
            url,
            headers=HEADERS,
            timeout=timeout,
            allow_redirects=True,
            stream=True,
        )
        status = r.status_code
        final_url = r.url
        if status != 200:
            r.close()
            return status, "", final_url
        chunks: List[bytes] = []
        total = 0
        for chunk in r.iter_content(chunk_size=65536):
            if not chunk:
                continue
            chunks.append(chunk)
            total += len(chunk)
            if total >= max_bytes:
                break
        r.close()
        raw = b"".join(chunks)
        enc = encoding or r.encoding or "utf-8"
        try:
            text = raw.decode(enc, errors="ignore")
        except Exception:
            text = raw.decode("utf-8", errors="ignore")
        # Detect Cloudflare / CAPTCHA challenge pages -> skip politely
        low_head = text[:4000].lower()
        if ("cf-browser-verification" in low_head or "just a moment..." in low_head) and "cloudflare" in low_head:
            return 403, "", final_url
        return status, text, final_url
    except Exception:
        return 0, "", url


# ---------------------------------------------------------------------------
# Text Cleaning, Validation & Schema Helpers
# ---------------------------------------------------------------------------

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\u00ad]")
DASH_RE = re.compile(r"[—–]+")

NON_DISH_RE = re.compile(
    r"(?:\b(?:frosting|icing|buttercream|fondant|spice mix|seasoning blend|curry powder|"
    r"garam masala powder|simple syrup|dog treats?|baby food|playdough|how to store|"
    r"how to freeze|meal plan|grocery list|top \d+|best \d+|\d+ best|\d+ cách|\d+ makanan|"
    r"\d+ jenis|\d+ tips|khasiat|manfaat|cara menyimpan|việc làm|tuyển dụng|học phí|"
    r"cơ hội việc làm|tin tức|review|chuyên đề|khóa học|lớp học|học nấu ăn|"
    r"mai tai|cocktail|smoothie|milkshake|margarita|martini|mojito|sangria|lemonade|"
    r"ti'? punch|planteur|pryanikdan uy|gingerbread house|coke float)\b|"
    r"レシピ\d+選|まとめ|保存方法|切り方|下処理|選び方|ランキング|"
    r"วิธีเลือก|วิธีเก็บ|ประโยชน์ของ|สรรพคุณ)",
    re.I,
)

MUSLIM_COUNTRIES: Set[str] = {"pk", "bd", "bn", "mv", "uz", "kz", "kg", "tj", "tm", "af"}
MUSLIM_LEAVES: Set[str] = {
    "cn_xinjiang", "padang_sumatran", "kelantan_east_coast", "negeri_sembilan_minang",
    "ph_mindanao_moro", "kashmiri", "awadhi_mughlai", "hyderabadi_deccan", "in_old_delhi",
    "pk_punjab_lahore", "pk_sindh_karachi", "pk_kpk_peshawar", "pk_balochistan_gilgit",
    "bd", "bn", "mv", "uz", "kz", "kg", "tj", "tm", "af",
}

PORK_MULTILINGUAL_RE = re.compile(
    r"(?:\b(?:pork|bacon|ham|lard|prosciutto|pancetta|chorizo|babi|babinya|char siu|chashu|tonkotsu|bagnet|lechon)\b|"
    r"猪肉|豬肉|五花肉|猪排|豬排|猪蹄|排骨|腊肉|培根|火腿|猪油|豚肉|豚バラ|豚ロース|ベーコン|ハム|"
    r"돼지|삼겹살|목살|항정살|베이컨|свинин|сало|бекон|ветчин|خنزير|سور کا گوشت|หมู|สามชั้น|thịt heo|thịt lợn|sườn heo|ba chỉ)",
    re.I,
)

MEAT_SEAFOOD_RE = re.compile(
    r"(?:\b(?:chicken|beef|pork|lamb|mutton|duck|goat|turkey|veal|venison|kangaroo|rabbit|"
    r"fish|salmon|tuna|shrimp|prawn|prawns|crab|lobster|squid|octopus|oyster|clam|mussel|"
    r"anchovy|anchovies|sardine|mackerel|snapper|barramundi|whiting|bacon|ham|sausage|meat|"
    r"ayam|daging|ikan|udang|cumi|sotong|kerang|ketam|kepiting|kambing|lembu|sapi|bebek|itik|"
    r"babi|belacan|terasi|petis|ikan bilis|katsuobushi|dashi|bonito|oyster sauce|fish sauce|"
    r"gà|bò|heo|lợn|cá|tôm|mực|cua|vịt|nước mắm|mắm tôm|mắm ruốc|dầu hào|"
    r"manok|baboy|baka|isda|hipon|pusit|alimango|bagoong|patis|"
    r"poulet|boeuf|bœuf|porc|agneau|veau|canard|poisson|thon|saumon|crevette|crabe|moule|huître|"
    r"говядин|баранин|свинин|куриц|курин|индейк|утк|рыб|кревет|мяс|фарш|колбас|сало|конин|"
    r"go'sht|mol go'shti|qo'y go'shti|tovuq|baliq|qiyma|"
    r"চিকেন|মাংস|মাছ|ইলিশ|চিংড়ি|মুরগি|গরু|খাসি|মটন|"
    r"चिकन|मटन|मछली|अंडा|मीट|झींगा)\b|"
    r"鸡|雞|鸭|鴨|鹅|鵝|猪|豬|牛|羊|肉|鱼|魚|虾|蝦|蟹|贝|貝|蛤|蚝|蠔|鱿|魷|鲍|鮑|排骨|培根|火腿|腊|臘|海鲜|海鮮|干贝|瑶柱|虾皮|虾米|蚝油|鱼露|"
    r"鶏|豚|牛|羊|肉|魚|鮭|鯖|鮪|鰹|鮪|海老|えび|エビ|蟹|かに|カニ|貝|帆立|いか|イカ|たこ|タコ|牡蠣|あさり|しじみ|しらす|ちりめん|かつお節|鰹節|煮干し|だしの素|鶏ガラ|オイスターソース|ナンプラー|魚醤|ベーコン|ハム|ソーセージ|"
    r"닭|돼지|소고기|쇠고기|양고기|오리|고기|생선|어묵|멸치|새우|오징어|낙지|문어|조개|전복|굴|갈치|고등어|참치|명란|젓갈|액젓|굴소스|베이컨|햄|"
    r"ไก่|หมู|เนื้อ|เป็ด|ปลา|กุ้ง|หมึก|ปู|หอย|น้ำปลา|กะปิ|ปลาร้า|ซอสหอยนางรม|น้ำมันหอย)",
    re.I,
)


def strip_tags(s: str) -> str:
    if not s:
        return ""
    s = html.unescape(html.unescape(str(s)))
    s = TAG_RE.sub(" ", s)
    s = ZERO_WIDTH_RE.sub("", s)
    s = DASH_RE.sub(", ", s)
    s = WS_RE.sub(" ", s).strip()
    return s


def clean_title(s: str) -> str:
    s = strip_tags(s)
    s = unicodedata.normalize("NFKC", s)
    # Strip trailing site brand after | or :: or spaced -
    for sep in (" | ", " :: ", "｜", " » "):
        if sep in s:
            left = s.split(sep, 1)[0].strip()
            if len(left) >= 2:
                s = left
    # Strip iCook " by Author" suffix
    s = re.sub(r"\s+by\s+\S.*$", "", s, flags=re.I)
    # Strip Uzbek "Videoretsept:" prefix
    s = re.sub(r"^(?:Videoretsept|Видеорецепт)\s*:\s*", "", s, flags=re.I)
    # Extract clean Thai dish name inside quotes for Wongnai titles: วิธีทำ “ผัดไทย” ... -> ผัดไทย
    m_th_q = re.search(r'^[วิธีทําวิธีทำสูตร]+\s*[“"「]([^”"」]{2,45})[”"」]', s)
    if m_th_q:
        s = m_th_q.group(1).strip()
    s = re.sub(r"\s*[\(\[（【]\s*(?:動画あり|レシピ|recipe|video|видео|фото)\s*[\)\]）】]\s*$", "", s, flags=re.I)
    s = re.sub(r"^(?:วิธีทํา|วิธีทำ|สูตร|สูตรทำ|cách làm|cách nấu|resep|resepi|cara membuat|рецепт)\s+", "", s, flags=re.I)
    # Strip decorative Korean emoticons / tildes
    s = re.sub(r"[~^*♡♥★☆!]{2,}", " ", s)
    s = s.strip(" \"'“”‘’「」『』【】-:,;!?~•·")
    # Fix unbalanced trailing open/close parens ONLY if mismatched
    if s.count("(") > s.count(")"):
        s = re.sub(r"\s*\([^)]*$", "", s).strip()
    elif s.count(")") > s.count("("):
        s = s.rstrip(")").strip()
    s = WS_RE.sub(" ", s).strip()
    return s


def clean_blurb(s: str, max_len: int = 240) -> str:
    s = strip_tags(s)
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"#\S+", "", s)
    s = WS_RE.sub(" ", s).strip()
    if len(s) > max_len:
        cut = s[:max_len]
        for sep in ("。", ".", "!", "?", "、", ","):
            idx = cut.rfind(sep)
            if idx >= max_len // 2:
                cut = cut[: idx + 1]
                break
        s = cut.strip()
    return s


def clean_ingredients_list(raw: Any) -> List[str]:
    if isinstance(raw, str):
        raw = re.split(r"[\n\r;•▪]+", raw)
    if not isinstance(raw, list):
        return []
    out: List[str] = []
    seen: Set[str] = set()
    for item in raw:
        s = strip_tags(str(item or ""))
        s = unicodedata.normalize("NFKC", s)
        # Strip only bullet chars or explicit numbered list prefixes like "1. " or "2) " (NEVER strip amounts like "1/2 cup" or "100g"!)
        s = re.sub(r"^[\s\-•*▪▫‣·□▢☐✓●○◆◇►▶]+", "", s).strip()
        s = re.sub(r"^\d+[.)、．]\s+", "", s).strip()
        s = WS_RE.sub(" ", s).strip()
        if not s or len(s) < 2 or len(s) > 160:
            continue
        if s.endswith((":", "：")) and len(s) < 35:
            continue
        if re.match(r"^(?:bahan|bumbu|saus|pelengkap|topping|bahan utama|nguyên liệu|gia vị|ส่วนผสม|เครื่องปรุง|材料|調味料|재료|양념|ингредиенты|для |for the |ingredients?)\b[:：\s]*$", s, re.I):
            continue
        if re.match(r"^(?:กันเลย|มาดู|พร้อมแล้ว|ไปดู)", s):
            continue
        key = s.lower()
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out[:35]


def parse_iso_minutes(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        v = int(val)
        return max(5, min(480, v)) if v > 0 else None
    s = str(val).strip()
    if not s:
        return None
    # ISO 8601 duration PT1H30M
    m = re.match(r"^P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?", s, re.I)
    if m and any(m.groups()):
        days = int(m.group(1) or 0)
        hrs = int(m.group(2) or 0)
        mins = int(m.group(3) or 0)
        tot = days * 1440 + hrs * 60 + mins
        if tot > 0:
            return max(5, min(480, tot))
    # Plain minutes or hours in local text
    mh = re.search(r"(\d+)\s*(?:h|hr|hour|jam|giờ|ชั่วโมง|時間|시간|час)", s, re.I)
    mm = re.search(r"(\d+)\s*(?:m|min|menit|minit|phút|นาที|分|분|мин)", s, re.I)
    tot = (int(mh.group(1)) * 60 if mh else 0) + (int(mm.group(1)) if mm else 0)
    if tot > 0:
        return max(5, min(480, tot))
    if s.isdigit():
        v = int(s)
        if 1 <= v <= 600:
            return max(5, min(480, v))
    return None


def infer_vegetarian(title: str, ingredients: List[str]) -> Optional[bool]:
    blob = title + " " + " ".join(ingredients)
    if MEAT_SEAFOOD_RE.search(blob):
        return False
    return None


def infer_techniques(text: str) -> List[str]:
    low = text.lower()
    techs: List[str] = []
    checks = [
        ("stir-fry", r"(?:stir[- ]?fry|炒|볶|ผัด|xào|tumis|goreng)"),
        ("braise", r"(?:braise|红烧|焖|炖|煮込み|조림|찜|ตุ๋น|พะโล้|kho|om|ungkep|rendang|тушен|туш)"),
        ("steam", r"(?:steam|蒸|蒸し|찜|นึ่ง|hấp|kukus|на пару|манты)"),
        ("grill", r"(?:grill|char|烤|焼き|구이|ย่าง|nướng|bakar|panggang|шашлык|гриль)"),
        ("simmer", r"(?:simmer|soup|broth|汤|湯|汁|鍋|국|찌개|탕|แกง|ต้ม|canh|lẩu|súp|soto|gulai|sup|суп|шурпа)"),
        ("deep-fry", r"(?:deep[- ]?fry|炸|揚げ|튀김|ทอด|chiên|rán|goreng)"),
        ("bake", r"(?:bake|roast|oven|烘|焙|オーブン|오븐|อบ|nướng lò|panggang|выпеч|запек|духовк)"),
        ("raw", r"(?:raw|salad|ceviche|生|刺身|회|ยำ|ส้มตำ|ลาบ|gỏi|nộm|lalap|urap|cru|салат)"),
    ]
    for name, pat in checks:
        if re.search(pat, low):
            techs.append(name)
    return techs[:3]


def infer_format(text: str) -> str:
    low = text.lower()
    checks = [
        ("noodles", r"(?:noodle|ramen|udon|soba|pho|phở|bún|mì|mi |mie|mee|laksa|面|麵|粉|米线|米線|粿条|国수|국수|냉면|라면|ก๋วยเตี๋ยว|ข้าวซอย|ขนมจีน|лапш|лагман)"),
        ("soup", r"(?:soup|broth|stew|curry|汤|湯|汁|鍋|국|찌개|탕|แกง|ต้ม|canh|lẩu|súp|soto|sup|суп|шурпа|сорпа|garudhiya)"),
        ("rice", r"(?:rice|biryani|pulao|plov|pilaf|congee|porridge|donburi|饭|飯|粥|丼|밥|죽|ข้าว|cơm|cháo|nasi|bubur|плов|шавля)"),
        ("dumpling", r"(?:dumpling|gyoza|momo|manti|manty|buuz|wonton|bao|bun|饺|餃|包|烧麦|雲吞|만두|송편|bánh bao|bánh bột lọc|манты|самса|пельмен|хушур)"),
        ("flatbread", r"(?:bread|flatbread|roti|naan|paratha|pancake|crepe|饼|餅|전|빈대떡|bánh xèo|bánh cuốn|лепешк|кульча|чебурек|баурсак|damper)"),
        ("salad", r"(?:salad|slaw|ceviche|ยำ|ส้มตำ|ลาบ|gỏi|nộm|lawar|urap|gado|pecel|kerabu|poisson cru|ika mata|салат)"),
        ("dessert", r"(?:cake|tart|pie|pudding|sweet|dessert|cookie|biscuit|mochi|kuih|kue|chè|ขนม|餅|糕|甜|糖|떡|과자|pavlova|slice|десерт|халва|торт)"),
    ]
    for fmt, pat in checks:
        if re.search(pat, low):
            return fmt
    return "dish"


# ---------------------------------------------------------------------------
# Generic Schema.org JSON-LD & Microdata Extractor
# ---------------------------------------------------------------------------

JSONLD_RE = re.compile(r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', re.I | re.S)


def _find_recipe_node(obj: Any) -> Optional[Dict[str, Any]]:
    if isinstance(obj, dict):
        t = obj.get("@type")
        if (isinstance(t, str) and "recipe" in t.lower()) or (
            isinstance(t, list) and any("recipe" in str(x).lower() for x in t)
        ):
            if obj.get("recipeIngredient") or obj.get("ingredients"):
                return obj
        for v in obj.values():
            res = _find_recipe_node(v)
            if res:
                return res
    elif isinstance(obj, list):
        for item in obj:
            res = _find_recipe_node(item)
            if res:
                return res
    return None


def extract_jsonld_recipe(page_html: str) -> Optional[Dict[str, Any]]:
    for block in JSONLD_RE.findall(page_html):
        if "recipeIngredient" not in block and "ingredients" not in block:
            continue
        cleaned = block.strip()
        try:
            data = json.loads(cleaned)
        except Exception:
            # Handle occasional unescaped control chars
            try:
                data = json.loads(re.sub(r"[\x00-\x1f]+", " ", cleaned))
            except Exception:
                continue
        node = _find_recipe_node(data)
        if node:
            ings = node.get("recipeIngredient") or node.get("ingredients") or []
            if isinstance(ings, str):
                # Wongnai & similar sites embed full Thai text in recipeIngredient;
                # slice between วัตถุดิบ/ส่วนผสม and วิธีทำ if present.
                s_ing = ings
                m_w = re.search(r"(?:วัตถุดิบ|ส่วนผสม)(.*?)(?:วิธีทำ|ขั้นตอน|$)", s_ing, re.S)
                if m_w:
                    s_ing = m_w.group(1)
                raw_lines = [ln.strip() for ln in re.split(r"[\n\r]+", s_ing) if ln.strip()]
                # Drop intro/header lines without measurements or too long
                ings = [
                    ln for ln in raw_lines
                    if 2 <= len(ln) <= 95
                    and not ln.startswith(("วัตถุดิบ", "ส่วนผสม", "วิธีทำ", "เมนู", "“", '"'))
                    and ln not in ("ตามชอบ",)
                ]
            if isinstance(ings, list) and len(ings) >= 3:
                desc = node.get("description") or ""
                if isinstance(desc, list):
                    desc = " ".join(str(x) for x in desc)
                return {
                    "title": str(node.get("name") or ""),
                    "ingredients": ings,
                    "blurb": str(desc),
                    "cook_minutes": parse_iso_minutes(node.get("totalTime") or node.get("cookTime") or node.get("prepTime")),
                    "cuisine": str(node.get("recipeCuisine") or ""),
                    "category": str(node.get("recipeCategory") or ""),
                }
    return None


def extract_microdata_recipe(page_html: str) -> Optional[Dict[str, Any]]:
    ings_raw = re.findall(
        r'itemprop=["\'](?:recipeIngredient|ingredients)["\'][^>]*>(.*?)</(?:li|span|div|p|dd|tr)>',
        page_html,
        re.I | re.S,
    )
    ings = clean_ingredients_list(ings_raw)
    if len(ings) < 4:
        return None
    title = ""
    m_h1 = re.search(r"<h1[^>]*>(.*?)</h1>", page_html, re.I | re.S)
    if m_h1:
        title = strip_tags(m_h1.group(1))
    if not title:
        m_n = re.search(r'itemprop=["\']name["\'][^>]*>(.*?)</', page_html, re.I | re.S)
        if m_n:
            title = strip_tags(m_n.group(1))
    blurb = ""
    m_d = re.search(r'itemprop=["\']description["\'][^>]*>(.*?)</(?:p|div|span)>', page_html, re.I | re.S)
    if m_d:
        blurb = strip_tags(m_d.group(1))
    if not blurb:
        m_md = re.search(r'<meta[^>]+name=["\']description["\'][^>]+content=["\']([^"\']+)["\']', page_html, re.I)
        if m_md:
            blurb = strip_tags(m_md.group(1))
    return {
        "title": title,
        "ingredients": ings,
        "blurb": blurb,
        "cook_minutes": None,
    }


def extract_meta_description(page_html: str) -> str:
    m = re.search(r'<meta[^>]+(?:name|property)=["\'](?:description|og:description)["\'][^>]+content=["\']([^"\']+)["\']', page_html, re.I)
    if m:
        return clean_blurb(m.group(1))
    m2 = re.search(r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:name|property)=["\'](?:description|og:description)["\']', page_html, re.I)
    if m2:
        return clean_blurb(m2.group(1))
    return ""


# ---------------------------------------------------------------------------
# Collector with Caps, Validation & Deduplication
# ---------------------------------------------------------------------------

class HarvestStore:
    def __init__(self) -> None:
        hier = json.loads(HIER_PATH.read_text(encoding="utf-8"))
        atlas = json.loads(ATLAS_PATH.read_text(encoding="utf-8"))

        idx_to_id = {i: k["id"] for i, k in enumerate(atlas["kitchens"])}
        self.atlas_counts: Dict[str, int] = collections.Counter(
            idx_to_id.get(d[1], "") for d in atlas["dishes"]
        )

        self.valid_leaves: Dict[str, str] = {}  # leaf_id -> country_id (lowercase iso2)
        self.leaf_names: Dict[str, str] = {}
        regions = {r["id"]: r for r in hier.get("regions", [])}
        for c in hier["countries"]:
            if c["continent"] not in ("asia", "oceania"):
                continue
            cid = c["id"].lower()
            if not c.get("childIds"):
                self.valid_leaves[cid] = cid
                self.leaf_names[cid] = c["name"]
            else:
                for rid in c["childIds"]:
                    self.valid_leaves[rid] = cid
                    self.leaf_names[rid] = regions.get(rid, {}).get("name", rid)

        # Load already-seen URLs from v9 scrapes so we don't duplicate old English pages
        self.seen_urls: Set[str] = set()
        for fn in ("scraped_v9_east.jsonl", "scraped_v9_west.jsonl"):
            p = ML_DIR / "raw" / fn
            if p.exists():
                for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not ln.strip():
                        continue
                    try:
                        u = json.loads(ln).get("url", "")
                        if u:
                            self.seen_urls.add(u)
                    except Exception:
                        pass

        self.seen_keys: Set[Tuple[str, str]] = set()
        self.records: List[Dict[str, Any]] = []
        self.leaf_harvested: collections.Counter = collections.Counter()
        self.lang_counts: collections.Counter = collections.Counter()
        self.site_counts: collections.Counter = collections.Counter()
        self.lock = threading.Lock()

    def leaf_cap(self, leaf_id: str) -> int:
        existing = self.atlas_counts.get(leaf_id, 0)
        if existing < 15:
            return 32
        if existing < 25:
            return 26
        if existing < 55:
            return 16
        return 10

    def needs_more(self, leaf_id: str) -> bool:
        if leaf_id not in self.valid_leaves:
            return False
        with self.lock:
            return self.leaf_harvested[leaf_id] < self.leaf_cap(leaf_id)

    def add(
        self,
        *,
        title: str,
        ingredients: Any,
        blurb: str,
        leaf_id: str,
        source_lang: str,
        source_url: str,
        source_site: Optional[str] = None,
        en_title_hint: str = "",
        cook_minutes: Optional[int] = None,
        force_cap: Optional[int] = None,
    ) -> bool:
        if leaf_id not in self.valid_leaves:
            return False
        country_id = self.valid_leaves[leaf_id]

        t = clean_title(title)
        if not t or len(t) < 2 or len(t) > 90:
            return False
        if NON_DISH_RE.search(t):
            return False

        ings = clean_ingredients_list(ingredients)
        if len(ings) < 4:
            return False

        # Muslim-majority pork guard
        if country_id in MUSLIM_COUNTRIES or leaf_id in MUSLIM_LEAVES:
            if PORK_MULTILINGUAL_RE.search(t) or any(PORK_MULTILINGUAL_RE.search(i) for i in ings):
                return False

        b = clean_blurb(blurb)
        if not b:
            b = f"{t}: {', '.join(ings[:4])}."
            b = clean_blurb(b)

        site = source_site or urlparse(source_url).netloc.lower().removeprefix("www.")
        norm_key = (re.sub(r"\W+", "", t.lower()), leaf_id)

        with self.lock:
            cap = force_cap if force_cap is not None else self.leaf_cap(leaf_id)
            if self.leaf_harvested[leaf_id] >= cap:
                return False
            if source_url and source_url in self.seen_urls:
                return False
            if norm_key in self.seen_keys:
                return False

            rec = {
                "title": t,
                "en_title_hint": clean_title(en_title_hint) if en_title_hint else "",
                "ingredients": ings,
                "blurb": b,
                "leaf_id": leaf_id,
                "country_id": country_id,
                "source_lang": source_lang,
                "source_url": source_url,
                "source_site": site,
                "cook_minutes": parse_iso_minutes(cook_minutes),
                "techniques": infer_techniques(t + " " + b),
                "format": infer_format(t + " " + b),
                "vegetarian": infer_vegetarian(t, ings),
            }
            self.records.append(rec)
            if source_url:
                self.seen_urls.add(source_url)
            self.seen_keys.add(norm_key)
            self.leaf_harvested[leaf_id] += 1
            self.lang_counts[source_lang] += 1
            self.site_counts[site] += 1
            return True

    def load_existing(self, path: Path) -> int:
        if not path.exists():
            return 0
        loaded = 0
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            lid = rec.get("leaf_id", "")
            t = rec.get("title", "")
            u = rec.get("source_url", "")
            if lid not in self.valid_leaves or not t:
                continue
            norm_key = (re.sub(r"\W+", "", t.lower()), lid)
            self.records.append(rec)
            if u:
                self.seen_urls.add(u)
            self.seen_keys.add(norm_key)
            self.leaf_harvested[lid] += 1
            self.lang_counts[rec.get("source_lang", "")] += 1
            self.site_counts[rec.get("source_site", "")] += 1
            loaded += 1
        return loaded

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for rec in self.records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# MODULE 1: Japan (ja) — MAFF "うちの郷土料理" (47 prefectures -> all 8 JP leaves)
# ---------------------------------------------------------------------------

MAFF_PREF_TO_LEAF: Dict[str, str] = {
    "hokkaido": "jp_hokkaido",
    "aomori": "jp_tohoku", "iwate": "jp_tohoku", "miyagi": "jp_tohoku",
    "akita": "jp_tohoku", "yamagata": "jp_tohoku", "fukushima": "jp_tohoku",
    "aichi": "jp_nagoya_chubu", "gifu": "jp_nagoya_chubu", "mie": "jp_nagoya_chubu",
    "shizuoka": "jp_nagoya_chubu", "nagano": "jp_nagoya_chubu", "niigata": "jp_nagoya_chubu",
    "toyama": "jp_nagoya_chubu", "ishikawa": "jp_nagoya_chubu", "fukui": "jp_nagoya_chubu",
    "yamanashi": "jp_nagoya_chubu",
    "hiroshima": "jp_hiroshima_setouchi", "okayama": "jp_hiroshima_setouchi",
    "yamaguchi": "jp_hiroshima_setouchi", "ehime": "jp_hiroshima_setouchi",
    "kagawa": "jp_hiroshima_setouchi", "tokushima": "jp_hiroshima_setouchi",
    "kochi": "jp_hiroshima_setouchi", "shimane": "jp_hiroshima_setouchi",
    "tottori": "jp_hiroshima_setouchi",
    "fukuoka": "jp_kyushu_fukuoka", "saga": "jp_kyushu_fukuoka",
    "nagasaki": "jp_kyushu_fukuoka", "kumamoto": "jp_kyushu_fukuoka",
    "oita": "jp_kyushu_fukuoka", "miyazaki": "jp_kyushu_fukuoka",
    "kagoshima": "jp_kyushu_fukuoka",
    "okinawa": "jp_okinawa",
    "osaka": "kansai_kyoto_osaka", "kyoto": "kansai_kyoto_osaka",
    "hyogo": "kansai_kyoto_osaka", "nara": "kansai_kyoto_osaka",
    "shiga": "kansai_kyoto_osaka", "wakayama": "kansai_kyoto_osaka",
    "tokyo": "kanto_tokyo", "kanagawa": "kanto_tokyo", "chiba": "kanto_tokyo",
    "saitama": "kanto_tokyo", "ibaraki": "kanto_tokyo", "tochigi": "kanto_tokyo",
    "gunma": "kanto_tokyo",
}


def harvest_japan_maff(store: HarvestStore) -> int:
    print("[M1] Harvesting Japan MAFF うちの郷土料理 (ja)...", flush=True)
    sess = requests.Session()
    added = 0
    # Prioritize thin Japan leaves first
    prefs = [
        "aichi", "gifu", "mie", "shizuoka", "nagano", "ishikawa", "niigata", "toyama",
        "hiroshima", "okayama", "kagawa", "ehime", "kochi", "yamaguchi", "tokushima",
        "aomori", "iwate", "miyagi", "akita", "yamagata", "fukushima",
        "hokkaido", "okinawa",
        "fukuoka", "nagasaki", "kumamoto", "kagoshima", "oita", "miyazaki",
        "kyoto", "osaka", "hyogo", "nara",
        "tokyo", "kanagawa", "chiba",
    ]
    menu_jobs: List[Tuple[str, str]] = []
    seen_menu: Set[str] = set()
    for pref in prefs:
        lid = MAFF_PREF_TO_LEAF[pref]
        if not store.needs_more(lid):
            continue
        area_url = f"https://www.maff.go.jp/j/keikaku/syokubunka/k_ryouri/search_menu/area/{pref}.html"
        st, txt, _ = safe_get(sess, area_url, encoding="utf-8", min_gap=0.15)
        if st != 200:
            continue
        links = re.findall(r'href=["\'](\.\./menu/[^"\']+\.html)["\']', txt)
        count_for_pref = 0
        for rel in links:
            full = urljoin(area_url, rel)
            if full in seen_menu:
                continue
            seen_menu.add(full)
            menu_jobs.append((full, lid))
            count_for_pref += 1
            if count_for_pref >= 8:
                break

    def fetch_maff_page(job: Tuple[str, str]) -> int:
        url, lid = job
        if not store.needs_more(lid):
            return 0
        st, txt, _ = safe_get(sess, url, encoding="utf-8", min_gap=0.15)
        if st != 200:
            return 0
        m_h1 = re.search(r"<h1[^>]*>(.*?)</h1>", txt, re.S)
        if not m_h1:
            return 0
        raw_h1 = strip_tags(m_h1.group(1))
        # MAFF H1 format: "豚丼 北海道" -> remove trailing prefecture name
        title = re.sub(r"\s+\S+[都道府県]$", "", raw_h1).strip()
        if not title:
            title = raw_h1

        # Extract ingredients from 材料 section (dt/dd or tr/td)
        ings: List[str] = []
        m_sec = re.search(r"<h[234][^>]*>[^<]*材料[^<]*</h[234]>(.*?)(?:<h[234][^>]*>[^<]*作り方|</section>)", txt, re.S)
        if m_sec:
            sec = m_sec.group(1)
            # Pair dt+dd or th+td or li
            pairs = re.findall(r"<dt[^>]*>(.*?)</dt>\s*<dd[^>]*>(.*?)</dd>", sec, re.S)
            if pairs:
                for k, v in pairs:
                    ks, vs = strip_tags(k), strip_tags(v)
                    if ks:
                        ings.append(f"{ks} {vs}".strip())
            else:
                rows = re.findall(r"<tr[^>]*>(.*?)</tr>", sec, re.S)
                for row in rows:
                    cells = [strip_tags(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.S)]
                    cells = [c for c in cells if c]
                    if cells:
                        ings.append(" ".join(cells))
            if not ings:
                lis = re.findall(r"<li[^>]*>(.*?)</li>", sec, re.S)
                ings = [strip_tags(x) for x in lis]

        if len(ings) < 4:
            return 0

        # Extract blurb from 歴史・由来 or meta description
        blurb = ""
        m_hist = re.search(r"<h[234][^>]*>[^<]*(?:歴史|由来|特徴)[^<]*</h[234]>\s*<p[^>]*>(.*?)</p>", txt, re.S)
        if m_hist:
            blurb = strip_tags(m_hist.group(1))
        if not blurb:
            blurb = extract_meta_description(txt)

        # Slug hint e.g. butadon_hokkaido.html -> Butadon
        slug = Path(urlparse(url).path).stem
        slug_hint = re.sub(r"_[a-z]+$", "", slug).replace("_", " ").title()
        ok = store.add(
            title=title,
            en_title_hint=slug_hint if len(slug_hint) >= 3 else "",
            ingredients=ings,
            blurb=blurb,
            leaf_id=lid,
            source_lang="ja",
            source_url=url,
            source_site="maff.go.jp",
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(fetch_maff_page, menu_jobs):
            added += res
    print(f"  [M1] MAFF Japan added: {added}", flush=True)
    return added


# ---------------------------------------------------------------------------
# MODULE 2: China / Taiwan / HK / Macau (zh, zh-TW)
#   - 2A: XiaChuFang HuggingFace streaming corpus (zh)
#   - 2B: iCook.tw live search JSON-LD (zh-TW)
# ---------------------------------------------------------------------------

CHINA_ZH_RULES: List[Tuple[str, List[str]]] = [
    # Thin China leaves FIRST!
    ("cn_guangxi", ["螺蛳粉", "桂林米粉", "啤酒鱼", "老友粉", "柠檬鸭", "荔浦芋", "酸笋", "纸包鸡", "恭城油茶", "玉林牛巴", "田螺酿", "广西", "桂林", "柳州", "南宁"]),
    ("cn_guizhou", ["酸汤鱼", "丝娃娃", "肠旺面", "花溪牛肉粉", "豆腐圆子", "恋爱豆腐果", "遵义羊肉粉", "折耳根", "鱼腥草", "怪噜饭", "贵阳", "贵州", "黔味", "苗家"]),
    ("cn_inner_mongolia", ["手把肉", "莜面窝窝", "焙子", "呼和浩特烧麦", "烤羊腿", "羊杂碎", "内蒙", "内蒙古", "奶皮子", "咸奶茶", "拔丝奶豆腐", "焖面", "羊蝎子"]),
    ("cn_shanxi", ["刀削面", "过油肉", "平遥牛肉", "猫耳朵", "栲栳栳", "莜面栲栳栳", "碗托", "剔尖", "揪片", "沾片子", "山西", "太原", "晋菜", "头脑", "油泼扯面"]),
    ("cn_manchuria_harbin", ["锅包肉", "地三鲜", "小鸡炖蘑菇", "猪肉炖粉条", "杀猪菜", "东北乱炖", "溜肉段", "酸菜白肉", "铁锅炖", "烤冷面", "尖椒干豆腐", "东北大拉皮", "东北", "哈尔滨", "得莫利"]),
    ("yunnan", ["过桥米线", "汽锅鸡", "小锅米线", "牛肝菌", "傣味", "宣威火腿", "饵块", "饵丝", "鲜花饼", "破酥包", "菠萝饭", "烤乳扇", "大救驾", "酸木瓜", "云南", "昆明", "版纳"]),
    ("cn_chaoshan", ["潮汕", "潮州", "汕头", "蚝烙", "粿条", "普宁豆酱", "沙茶牛肉", "卤鹅", "鱼饭", "反沙芋头", "护国菜", "砂锅粥", "牛肉丸"]),
    ("cn_shaanxi", ["肉夹馍", "羊肉泡馍", "油泼面", "陕西凉皮", "臊子面", "biangbiang", "葫芦鸡", "甑糕", "岐山", "水盆羊肉", "麻食", "搅团", "西安", "陕西", "关中"]),
    ("cn_tibet", ["酥油茶", "糌粑", "藏面", "牦牛肉", "青稞", "西藏", "藏式", "甜茶"]),
    ("cn_xinjiang", ["大盘鸡", "手抓饭", "烤包子", "拉条子", "新疆拌面", "缸子肉", "椒麻鸡", "新疆炒米粉", "馕坑肉", "丁丁炒面", "新疆", "维吾尔", "囊包肉"]),
    ("cn_fujian", ["佛跳墙", "荔枝肉", "沙茶面", "姜母鸭", "土笋冻", "沙县拌面", "肉燕", "鼎边糊", "醉排骨", "海蛎煎", "闽南", "福建", "福州", "厦门", "芋泥"]),
    ("cn_hakka", ["梅菜扣肉", "酿豆腐", "盐焗鸡", "客家小炒", "酿苦瓜", "客家擂茶", "算盘子", "客家", "腌面", "猪肚鸡", "艾粄"]),
    ("tw_taichung_hakka", ["客家小炒", "梅干扣肉", "粄条", "姜丝大肠", "台中", "太阳饼", "肉圆"]),
    ("tw_tainan_south", ["担仔面", "虱目鱼", "鳝鱼意面", "碗粿", "棺材板", "台南", "米糕"]),
    ("tw_taipei_north", ["台式卤肉饭", "三杯鸡", "台湾牛肉面", "蚵仔面线", "盐酥鸡", "割包", "台式", "台湾"]),
    ("hk", ["港式", "香港", "叉烧", "菠萝包", "煲仔饭", "干炒牛河", "云吞面", "避风塘", "杨枝甘露", "西多士", "虾饺", "车仔面"]),
    ("mo", ["澳门", "葡式蛋挞", "猪扒包", "葡国鸡", "木糠布丁", "水蟹粥"]),
    ("hunan", ["剁椒鱼头", "辣椒炒肉", "毛氏红烧肉", "长沙臭豆腐", "口味虾", "东安鸡", "农家小炒肉", "外婆菜", "擂辣椒", "永州血鸭", "糖油粑粑", "湘菜", "湖南"]),
    ("sichuan_chongqing", ["麻婆豆腐", "宫保鸡丁", "回锅肉", "水煮肉片", "水煮鱼", "鱼香肉丝", "夫妻肺片", "口水鸡", "担担面", "毛血旺", "酸菜鱼", "重庆小面", "辣子鸡", "川菜", "四川", "重庆"]),
    ("cn_cantonese", ["白切鸡", "烧鹅", "肠粉", "广式", "广东", "顺德", "老火靓汤", "艇仔粥", "蜜汁叉烧", "豉汁排骨", "煲仔", "啫啫"]),
    ("jiangnan_shanghai", ["红烧肉", "糖醋排骨", "松鼠桂鱼", "东坡肉", "西湖醋鱼", "龙井虾仁", "腌笃鲜", "葱油拌面", "生煎包", "小笼包", "四喜烤麸", "响油鳝糊", "本帮", "上海", "苏帮", "杭帮"]),
    ("beijing_shandong", ["京酱肉丝", "炸酱面", "北京烤鸭", "爆肚", "糖醋鲤鱼", "九转大肠", "葱烧海参", "油爆双脆", "德州扒鸡", "鲁菜", "老北京", "卤煮"]),
]


def harvest_china_xiachufang(store: HarvestStore) -> int:
    print("[M2A] Streaming XiaChuFang Chinese corpus (zh)...", flush=True)
    url = "https://huggingface.co/datasets/xzm1999/XiaChuFang_Recipe_Corpus/resolve/main/recipe_corpus_full.json"
    added = 0
    scanned = 0
    max_scan = 85000
    try:
        r = requests.get(url, headers=HEADERS, stream=True, timeout=(8, 30))
        if r.status_code != 200:
            print(f"  [M2A] HTTP {r.status_code}", flush=True)
            return 0
        for raw_line in r.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            scanned += 1
            if scanned > max_scan:
                break
            try:
                obj = json.loads(raw_line)
            except Exception:
                continue
            name = str(obj.get("name") or obj.get("dish") or "").strip()
            if not name or len(name) < 2 or len(name) > 45:
                continue
            # Must contain Chinese characters
            if not re.search(r"[\u4e00-\u9fff]", name):
                continue
            # Match against regional Chinese leaves
            matched_leaf = None
            for lid, kws in CHINA_ZH_RULES:
                if not store.needs_more(lid):
                    continue
                for kw in kws:
                    if kw in name:
                        matched_leaf = lid
                        break
                if matched_leaf:
                    break
            if not matched_leaf:
                continue
            ings = obj.get("recipeIngredient") or []
            if not isinstance(ings, list) or len(ings) < 4:
                continue
            desc = str(obj.get("description") or "").strip()
            if not desc:
                insts = obj.get("recipeInstructions") or []
                if isinstance(insts, list) and insts:
                    desc = str(insts[0])
            ok = store.add(
                title=name,
                ingredients=ings,
                blurb=desc,
                leaf_id=matched_leaf,
                source_lang="zh",
                source_url=f"https://huggingface.co/datasets/xzm1999/XiaChuFang_Recipe_Corpus#row-{scanned}",
                source_site="xiachufang.com",
            )
            if ok:
                added += 1
            if added >= 320:
                break
        r.close()
    except Exception as e:
        print(f"  [M2A] XiaChuFang stream ended early: {e}", flush=True)
    print(f"  [M2A] XiaChuFang scanned={scanned} added={added}", flush=True)
    return added


ICOOK_QUERIES: List[Tuple[str, str]] = [
    # Thin Taiwan leaves
    ("tw_taichung_hakka", "客家小炒"),
    ("tw_taichung_hakka", "梅干扣肉"),
    ("tw_taichung_hakka", "客家粄條"),
    ("tw_taichung_hakka", "薑絲大腸"),
    ("tw_taichung_hakka", "客家鹹湯圓"),
    ("tw_taichung_hakka", "台中肉圓"),
    ("tw_taichung_hakka", "客家菜包"),
    ("tw_taichung_hakka", "福菜肉片湯"),
    ("tw_taichung_hakka", "客家封肉"),
    ("tw_taichung_hakka", "桔醬白斬雞"),
    ("tw_tainan_south", "台南擔仔麵"),
    ("tw_tainan_south", "虱目魚粥"),
    ("tw_tainan_south", "台南牛肉湯"),
    ("tw_tainan_south", "鱔魚意麵"),
    ("tw_tainan_south", "台南碗粿"),
    ("tw_tainan_south", "棺材板"),
    ("tw_tainan_south", "蝦捲"),
    ("tw_tainan_south", "土魠魚羹"),
    ("tw_tainan_south", "南部米糕"),
    ("tw_east_indigenous", "馬告烤雞"),
    ("tw_east_indigenous", "竹筒飯"),
    ("tw_east_indigenous", "剝皮辣椒雞湯"),
    ("tw_east_indigenous", "刺蔥煎蛋"),
    ("tw_east_indigenous", "樹豆排骨湯"),
    ("tw_east_indigenous", "紅藜飯"),
    ("tw_taipei_north", "紅燒牛肉麵"),
    ("tw_taipei_north", "古早味滷肉飯"),
    ("tw_taipei_north", "三杯雞"),
    ("tw_taipei_north", "蚵仔麵線"),
    ("tw_taipei_north", "刈包"),
    # HK & Macau
    ("hk", "港式叉燒"),
    ("hk", "乾炒牛河"),
    ("hk", "煲仔飯"),
    ("hk", "避風塘炒蟹"),
    ("hk", "港式雲吞麵"),
    ("mo", "澳門葡國雞"),
    ("mo", "豬扒包"),
    ("mo", "木糠布甸"),
    ("mo", "免治豬肉飯"),
    # Thin China leaves boost (Traditional Chinese)
    ("cn_guangxi", "螺螄粉"),
    ("cn_guangxi", "桂林米粉"),
    ("cn_guizhou", "貴州酸湯魚"),
    ("cn_shanxi", "山西刀削麵"),
    ("cn_inner_mongolia", "手把羊肉"),
    ("cn_manchuria_harbin", "東北鍋包肉"),
    ("yunnan", "雲南汽鍋雞"),
    ("yunnan", "過橋米線"),
    ("cn_chaoshan", "潮汕砂鍋粥"),
]


def harvest_icook_tw(store: HarvestStore) -> int:
    print("[M2B] Harvesting iCook.tw (zh-TW)...", flush=True)
    sess = requests.Session()
    added = 0
    jobs: List[Tuple[str, str]] = []
    seen_u: Set[str] = set()
    for lid, q in ICOOK_QUERIES:
        if not store.needs_more(lid):
            continue
        s_url = f"https://icook.tw/search/{quote(q)}/"
        st, txt, _ = safe_get(sess, s_url, min_gap=0.25)
        if st != 200:
            continue
        links = list(dict.fromkeys(re.findall(r'href=["\'](/recipes/\d+)["\']', txt)))
        for rel in links[:3]:
            full = "https://icook.tw" + rel
            if full not in seen_u:
                seen_u.add(full)
                jobs.append((full, lid))

    def fetch_one(job: Tuple[str, str]) -> int:
        url, lid = job
        if not store.needs_more(lid):
            return 0
        st, txt, _ = safe_get(sess, url, min_gap=0.25)
        if st != 200:
            return 0
        rec = extract_jsonld_recipe(txt)
        if not rec:
            return 0
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"] or extract_meta_description(txt),
            leaf_id=lid,
            source_lang="zh-TW",
            source_url=url,
            source_site="icook.tw",
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for res in ex.map(fetch_one, jobs):
            added += res
    print(f"  [M2B] iCook.tw added: {added}", flush=True)
    return added


# ---------------------------------------------------------------------------
# MODULE 3: Korea & North Korea (ko) — 10000recipe.com (JSON-LD)
# ---------------------------------------------------------------------------

KOREA_10000_QUERIES: List[Tuple[str, str]] = [
    # North Korea (kp) — thin!
    ("kp", "평양냉면"), ("kp", "어복쟁반"), ("kp", "평양온반"), ("kp", "함흥냉면"),
    ("kp", "아바이순대"), ("kp", "녹두지짐"), ("kp", "두부밥"), ("kp", "가자미식해"),
    ("kp", "개성보쌈김치"), ("kp", "초계탕"), ("kp", "조랭이떡국"), ("kp", "개성무찜"),
    # Busan & Gyeongsang — thin!
    ("kr_busan_gyeongsang", "부산 돼지국밥"), ("kr_busan_gyeongsang", "밀면"),
    ("kr_busan_gyeongsang", "낙곱새"), ("kr_busan_gyeongsang", "안동찜닭"),
    ("kr_busan_gyeongsang", "동래파전"), ("kr_busan_gyeongsang", "부산어묵탕"),
    ("kr_busan_gyeongsang", "납작만두"), ("kr_busan_gyeongsang", "진주비빔밥"),
    ("kr_busan_gyeongsang", "충무김밥"), ("kr_busan_gyeongsang", "포항 물회"),
    ("kr_busan_gyeongsang", "씨앗호떡"), ("kr_busan_gyeongsang", "대구 따로국밥"),
    # Jeju — thin!
    ("kr_jeju", "제주 고기국수"), ("kr_jeju", "갈치조림"), ("kr_jeju", "전복죽"),
    ("kr_jeju", "제주 몸국"), ("kr_jeju", "제주 빙떡"), ("kr_jeju", "오메기떡"),
    ("kr_jeju", "성게미역국"), ("kr_jeju", "옥돔구이"), ("kr_jeju", "제주 두루치기"),
    ("kr_jeju", "자리물회"), ("kr_jeju", "보말칼국수"), ("kr_jeju", "돔베고기"),
    # Gangwon — thin!
    ("kr_gangwon", "춘천 닭갈비"), ("kr_gangwon", "막국수"), ("kr_gangwon", "초당순두부"),
    ("kr_gangwon", "감자옹심이"), ("kr_gangwon", "오징어순대"), ("kr_gangwon", "황태구이"),
    ("kr_gangwon", "곤드레밥"), ("kr_gangwon", "메밀전병"), ("kr_gangwon", "장칼국수"),
    ("kr_gangwon", "황태해장국"), ("kr_gangwon", "감자전"), ("kr_gangwon", "섭국"),
    # Jeolla & Jeonju — thin!
    ("kr_jeolla_jeonju", "전주비빔밥"), ("kr_jeolla_jeonju", "전주 콩나물국밥"),
    ("kr_jeolla_jeonju", "담양 떡갈비"), ("kr_jeolla_jeonju", "돌산갓김치"),
    ("kr_jeolla_jeonju", "꼬막비빔밥"), ("kr_jeolla_jeonju", "바지락죽"),
    ("kr_jeolla_jeonju", "광주 오리탕"), ("kr_jeolla_jeonju", "육전"),
    ("kr_jeolla_jeonju", "홍어무침"), ("kr_jeolla_jeonju", "팥칼국수"),
    # Seoul
    ("seoul_gyeonggi", "설렁탕"), ("seoul_gyeonggi", "소갈비찜"),
    ("seoul_gyeonggi", "부대찌개"), ("seoul_gyeonggi", "삼계탕"),
    ("seoul_gyeonggi", "육개장"), ("seoul_gyeonggi", "잡채"),
]


def harvest_korea_10000(store: HarvestStore) -> int:
    print("[M3] Harvesting Korea 10000recipe.com (ko)...", flush=True)
    sess = requests.Session()
    added = 0
    jobs: List[Tuple[str, str]] = []
    seen_u: Set[str] = set()
    for lid, q in KOREA_10000_QUERIES:
        if not store.needs_more(lid):
            continue
        s_url = f"https://www.10000recipe.com/recipe/list.html?q={quote_plus(q)}"
        st, txt, _ = safe_get(sess, s_url, min_gap=0.2)
        if st != 200:
            continue
        links = list(dict.fromkeys(re.findall(r'href=["\'](/recipe/\d+)["\']', txt)))
        for rel in links[:3]:
            full = "https://www.10000recipe.com" + rel
            if full not in seen_u:
                seen_u.add(full)
                jobs.append((full, lid))

    def fetch_one(job: Tuple[str, str]) -> int:
        url, lid = job
        if not store.needs_more(lid):
            return 0
        st, txt, _ = safe_get(sess, url, min_gap=0.2)
        if st != 200:
            return 0
        rec = extract_jsonld_recipe(txt)
        if not rec:
            return 0
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"] or extract_meta_description(txt),
            leaf_id=lid,
            source_lang="ko",
            source_url=url,
            source_site="10000recipe.com",
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(fetch_one, jobs):
            added += res
    print(f"  [M3] 10000recipe.com added: {added}", flush=True)
    return added


# ---------------------------------------------------------------------------
# MODULE 4: Thailand (th) — Wongnai open search API + JSON-LD
# ---------------------------------------------------------------------------

THAI_WONGNAI_QUERIES: List[Tuple[str, str]] = [
    ("northern_lanna_thai", "ข้าวซอย"), ("northern_lanna_thai", "แกงฮังเล"),
    ("northern_lanna_thai", "น้ำพริกอ่อง"), ("northern_lanna_thai", "น้ำพริกหนุ่ม"),
    ("northern_lanna_thai", "ขนมจีนน้ำเงี้ยว"), ("northern_lanna_thai", "ไส้อั่ว"),
    ("northern_lanna_thai", "แกงโฮะ"), ("northern_lanna_thai", "ลาบคั่ว"),
    ("northern_lanna_thai", "แกงแค"), ("northern_lanna_thai", "ตำขนุน"),
    ("southern_thai", "แกงไตปลา"), ("southern_thai", "คั่วกลิ้ง"),
    ("southern_thai", "แกงเหลือง"), ("southern_thai", "ข้าวยำปักษ์ใต้"),
    ("southern_thai", "หมูฮ้อง"), ("southern_thai", "ใบเหลียงผัดไข่"),
    ("southern_thai", "ไก่ทอดหาดใหญ่"), ("southern_thai", "ผัดสะตอกุ้ง"),
    ("southern_thai", "ขนมจีนน้ำยาปู"), ("southern_thai", "แกงส้มใต้"),
    ("isan_thai", "ส้มตำปูปลาร้า"), ("isan_thai", "ลาบหมู"),
    ("isan_thai", "น้ำตกหมู"), ("isan_thai", "แกงอ่อม"),
    ("isan_thai", "ซุปหน่อไม้"), ("isan_thai", "ต้มแซ่บกระดูกอ่อน"),
    ("isan_thai", "แจ่วฮ้อน"), ("isan_thai", "ไส้กรอกอีสาน"),
    ("central_thai", "ต้มยำกุ้ง"), ("central_thai", "แกงเขียวหวาน"),
    ("central_thai", "ผัดไทย"), ("central_thai", "พะแนง"),
    ("central_thai", "แกงมัสมั่น"), ("central_thai", "ข้าวคลุกกะปิ"),
    ("central_thai", "ห่อหมกปลา"), ("central_thai", "ทอดมันปลากราย"),
    ("central_thai", "ต้มข่าไก่"), ("central_thai", "ข้าวเหนียวมะม่วง"),
]


def harvest_thailand_wongnai(store: HarvestStore) -> int:
    print("[M4] Harvesting Thailand Wongnai (th)...", flush=True)
    sess = requests.Session()
    added = 0
    jobs: List[Tuple[str, str, str]] = []  # (url, leaf_id, short_desc)
    seen_u: Set[str] = set()
    for lid, q in THAI_WONGNAI_QUERIES:
        if not store.needs_more(lid):
            continue
        api_url = f"https://www.wongnai.com/_api/recipes.json?q={quote_plus(q)}&page.size=4"
        st, txt, _ = safe_get(sess, api_url, min_gap=0.25)
        if st != 200:
            continue
        try:
            data = json.loads(txt)
            ents = data.get("page", {}).get("entities", [])
        except Exception:
            continue
        for ent in ents[:3]:
            rel = ent.get("articleUrl") or ent.get("link") or ""
            if not rel:
                continue
            full = rel if rel.startswith("http") else f"https://www.wongnai.com/{rel.lstrip('/')}"
            if full not in seen_u:
                seen_u.add(full)
                jobs.append((full, lid, str(ent.get("shortDescription") or "")))

    def fetch_one(job: Tuple[str, str, str]) -> int:
        url, lid, short_desc = job
        if not store.needs_more(lid):
            return 0
        st, txt, _ = safe_get(sess, url, min_gap=0.25)
        if st != 200:
            return 0
        rec = extract_jsonld_recipe(txt)
        if not rec:
            return 0
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"] or short_desc or extract_meta_description(txt),
            leaf_id=lid,
            source_lang="th",
            source_url=url,
            source_site="wongnai.com",
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for res in ex.map(fetch_one, jobs):
            added += res
    print(f"  [M4] Wongnai Thailand added: {added}", flush=True)
    return added


# ---------------------------------------------------------------------------
# MODULE 5: Vietnam (vi) — huongnghiepaau.com & beptruong.edu.vn
# ---------------------------------------------------------------------------

VIETNAM_RULES: List[Tuple[str, List[str]]] = [
    ("vn_hue_imperial", ["bún bò huế", "bun-bo-hue", "cơm hến", "com-hen", "bánh bèo", "banh-beo", "bánh bột lọc", "banh-bot-loc", "bánh nậm", "banh-nam", "bánh khoái", "banh-khoai", "bánh ít ram", "banh-it-ram", "chè hạt sen", "che-hat-sen", "vả trộn", "nem lụi", "nem-lui", "bánh ram ít", "mè xửng", "bánh ép", "tôm chua", "huế", "-hue-"]),
    ("vn_mekong_delta", ["canh chua cá lóc", "canh-chua-ca-loc", "lẩu mắm", "lau-mam", "bún mắm", "bun-mam", "hủ tiếu mỹ tho", "hu-tieu-my-tho", "cá kho tộ", "ca-kho-to", "bánh xèo miền tây", "banh-xeo-mien-tay", "bánh cống", "banh-cong", "bún cá châu đốc", "bun-ca-chau-doc", "bánh tét", "cá lóc nướng trui", "lẩu cá linh", "bông điên điển", "hủ tiếu sa đéc", "bánh pía", "bánh tằm bì", "miền tây", "mien-tay", "cần thơ", "bến tre", "an giang", "bạc liêu"]),
    ("vn_hoian_central", ["cao lầu", "cao-lau", "mì quảng", "mi-quang", "bánh đập", "banh-dap", "bánh tráng cuốn thịt heo", "cơm gà hội an", "com-ga-hoi-an", "bún chả cá đà nẵng", "bun-cha-ca-da-nang", "bánh xèo miền trung", "bánh căn", "bánh hỏi", "bún mắm nêm", "hội an", "hoi-an", "đà nẵng", "da-nang", "quảng nam", "miền trung", "nha trang", "phan thiết"]),
    ("northern_vietnamese", ["phở bò", "pho-bo", "phở gà", "pho-ga", "bún chả", "bun-cha", "chả cá lã vọng", "cha-ca-la-vong", "bún thang", "bun-thang", "bánh cuốn", "banh-cuon", "bún đậu mắm tôm", "bun-dau-mam-tom", "bún riêu cua", "bun-rieu", "bún ốc", "bun-oc", "xôi xéo", "chả cốm", "nem rán", "hà nội", "ha-noi", "miền bắc"]),
    ("southern_vietnamese", ["cơm tấm", "com-tam", "bánh mì thịt", "gỏi cuốn", "goi-cuon", "hủ tiếu nam vang", "hu-tieu-nam-vang", "bò kho", "bo-kho", "bánh tráng trộn", "bánh khọt", "banh-khot", "bún thịt nướng", "bun-thit-nuong", "sài gòn", "sai-gon"]),
]


def extract_vi_html_recipe(page_html: str) -> Optional[Dict[str, Any]]:
    rec = extract_jsonld_recipe(page_html)
    if rec:
        return rec
    m_h1 = re.search(r"<h1[^>]*>(.*?)</h1>", page_html, re.I | re.S)
    if not m_h1:
        return None
    title = strip_tags(m_h1.group(1))
    # Find Nguyên liệu section and extract <li> items
    m_sec = re.search(r"(?:Nguyên liệu|Chuẩn bị nguyên liệu).*?(<ul[^>]*>.*?</ul>)", page_html, re.I | re.S)
    if not m_sec:
        return None
    lis = re.findall(r"<li[^>]*>(.*?)</li>", m_sec.group(1), re.I | re.S)
    ings = clean_ingredients_list(lis)
    if len(ings) < 4:
        return None
    return {
        "title": title,
        "ingredients": ings,
        "blurb": extract_meta_description(page_html),
        "cook_minutes": None,
    }


def harvest_vietnam(store: HarvestStore) -> int:
    print("[M5] Harvesting Vietnam (vi) via huongnghiepaau.com & beptruong.edu.vn...", flush=True)
    sess = requests.Session()
    added = 0
    sitemaps = [
        "https://www.huongnghiepaau.com/post-sitemap.xml",
        "https://www.huongnghiepaau.com/post-sitemap2.xml",
        "https://www.huongnghiepaau.com/post-sitemap3.xml",
        "https://beptruong.edu.vn/post-sitemap.xml",
        "https://beptruong.edu.vn/post-sitemap2.xml",
    ]
    jobs: List[Tuple[str, str]] = []
    seen_u: Set[str] = set()
    for sm in sitemaps:
        st, txt, _ = safe_get(sess, sm, min_gap=0.2)
        if st != 200:
            continue
        locs = re.findall(r"<loc>([^<]+)</loc>", txt)
        for u in locs:
            ul = u.lower()
            if u in seen_u:
                continue
            if any(bad in ul for bad in ("tuyen-dung", "viec-lam", "hoc-phi", "khoa-hoc", "tin-tuc", "nghe-bep")):
                continue
            for lid, kws in VIETNAM_RULES:
                if not store.needs_more(lid):
                    continue
                if any(kw in ul for kw in kws if kw.isascii()):
                    seen_u.add(u)
                    jobs.append((u, lid))
                    break

    # Prioritize thin Vietnam leaves
    jobs.sort(key=lambda x: store.atlas_counts.get(x[1], 0))

    def fetch_one(job: Tuple[str, str]) -> int:
        url, lid = job
        if not store.needs_more(lid):
            return 0
        st, txt, _ = safe_get(sess, url, min_gap=0.2)
        if st != 200:
            return 0
        rec = extract_vi_html_recipe(txt)
        if not rec:
            return 0
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"],
            leaf_id=lid,
            source_lang="vi",
            source_url=url,
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(fetch_one, jobs[:240]):
            added += res
    print(f"  [M5] Vietnam added: {added}", flush=True)
    return added


# ---------------------------------------------------------------------------
# MODULE 6: Indonesia (id) + Malaysia / Brunei / Singapore (ms)
# ---------------------------------------------------------------------------

INDO_RULES: List[Tuple[str, List[str]]] = [
    ("tl", ["timor", "batar daan", "sabuko", "se'i", "sei sapi", "sei babi", "jagung bose", "catemak", "ikan kuah asam kupang", "kolo"]),
    ("id_sulawesi_maluku", ["makassar", "manado", "minahasa", "gorontalo", "toraja", "ambon", "maluku", "papua", "coto", "konro", "pallubasa", "sop saudara", "tinutuan", "bubur manado", "rica-rica", "rica rica", "woku", "cakalang", "papeda", "dabu-dabu", "dabu dabu", "paniki", "kapurung", "barobbo", "pisang epe", "jalangkote", "kaledo", "binte biluhuta", "ikan kuah kuning", "kohu-kohu", "colo-colo", "halua kenari", "lalampa", "klappertaart", "brenebon"]),
    ("balinese_east_indo", ["bali", "lombok", "sasak", "sumbawa", "flores", "betutu", "sate lilit", "lawar", "babi guling", "sambal matah", "taliwang", "plecing", "beberuk", "jaje", "laklak", "tipat", "serombotan", "nasi jinggo", "sate rembiga", "ares"]),
    ("padang_sumatran", ["padang", "minang", "aceh", "medan", "palembang", "batak", "lampung", "bengkulu", "jambi", "riau", "rendang", "dendeng", "balado", "gulai", "soto padang", "pempek", "tekwan", "mie aceh", "arsik", "saksang", "bika ambon", "martabak har", "lontong sayur padang", "kalio", "asam padeh", "pindang patin", "tempoyak", "mie gomak", "soto medan", "ayam tangkap"]),
    ("javanese_sundanese", ["jawa", "sunda", "betawi", "jogja", "solo", "surabaya", "semarang", "bandung", "cirebon", "madura", "rawon", "gudeg", "soto lamongan", "soto betawi", "gado-gado", "gado gado", "pecel", "karedok", "nasi liwet", "empal gentong", "tahu tek", "rujak cingur", "garang asem", "bakso", "klepon", "getuk", "serabi", "nasi uduk", "ketoprak", "seblak", "batagor", "siomay", "lumpia semarang", "tongseng", "tengkleng", "opor", "sayur asem", "sayur lodeh", "sate madura", "sate maranggi"]),
]


def harvest_indonesia(store: HarvestStore) -> int:
    print("[M6A] Harvesting Indonesia (id) via LorthGyu HF + resepkoki.id...", flush=True)
    sess = requests.Session()
    added = 0

    # 1. HuggingFace LorthGyu/indonesian-recipes (304 clean Indonesian recipes)
    hf_url = "https://huggingface.co/datasets/LorthGyu/indonesian-recipes/resolve/main/data/train.jsonl"
    st, txt, _ = safe_get(sess, hf_url, max_bytes=4_000_000, min_gap=0.1)
    if st == 200:
        for i, line in enumerate(txt.splitlines()):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            name = str(obj.get("name") or "").strip()
            ings = obj.get("ingredients") or []
            if not name or len(ings) < 4:
                continue
            blob = (name + " " + " ".join(str(x) for x in ings)).lower()
            lid = None
            for cand, kws in INDO_RULES:
                if any(kw in blob for kw in kws):
                    lid = cand
                    break
            if not lid:
                lid = "javanese_sundanese"
            if not store.needs_more(lid):
                continue
            steps = obj.get("steps") or []
            blurb = str(steps[0]) if isinstance(steps, list) and steps else ""
            if store.add(
                title=name,
                ingredients=ings,
                blurb=blurb,
                leaf_id=lid,
                source_lang="id",
                source_url=f"https://huggingface.co/datasets/LorthGyu/indonesian-recipes#id-{obj.get('id', i)}",
                source_site="huggingface.co/LorthGyu",
            ):
                added += 1

    # 2. resepkoki.id sitemap prioritizing thin id_sulawesi_maluku, tl, balinese_east_indo
    st, sm_txt, _ = safe_get(sess, "https://resepkoki.id/post-sitemap.xml", max_bytes=3_000_000, min_gap=0.2)
    jobs: List[Tuple[str, str]] = []
    seen_u: Set[str] = set()
    if st == 200:
        locs = re.findall(r"<loc>([^<]+)</loc>", sm_txt)
        for u in locs:
            ul = u.lower()
            if u in seen_u or any(b in ul for b in ("tips-", "manfaat-", "khasiat-", "jenis-", "cara-menyimpan")):
                continue
            for lid, kws in INDO_RULES:
                if not store.needs_more(lid):
                    continue
                if any(kw.replace(" ", "-") in ul or kw in ul.replace("-", " ") for kw in kws):
                    seen_u.add(u)
                    jobs.append((u, lid))
                    break

    # Also query resepkoki.id WordPress search for thin Sulawesi/Maluku/Papua & Timor dishes!
    for lid, q in [
        ("id_sulawesi_maluku", "coto makassar"), ("id_sulawesi_maluku", "konro"),
        ("id_sulawesi_maluku", "tinutuan"), ("id_sulawesi_maluku", "ayam woku"),
        ("id_sulawesi_maluku", "cakalang fufu"), ("id_sulawesi_maluku", "papeda"),
        ("id_sulawesi_maluku", "pallubasa"), ("id_sulawesi_maluku", "ikan kuah kuning"),
        ("id_sulawesi_maluku", "ayam rica rica"), ("id_sulawesi_maluku", "sambal dabu dabu"),
        ("id_sulawesi_maluku", "sop saudara"), ("id_sulawesi_maluku", "kapurung"),
        ("id_sulawesi_maluku", "jalangkote"), ("id_sulawesi_maluku", "pisang epe"),
        ("tl", "sei sapi"), ("tl", "jagung bose"), ("tl", "ikan kuah asam"), ("tl", "timor"),
    ]:
        if not store.needs_more(lid):
            continue
        st2, stxt, _ = safe_get(sess, f"https://resepkoki.id/?s={quote_plus(q)}", min_gap=0.25)
        if st2 == 200:
            links = list(dict.fromkeys(re.findall(r'href=["\'](https://resepkoki\.id/resep[^"\']+/|https://resepkoki\.id/cara-membuat[^"\']+/)["\']', stxt)))
            for u in links[:3]:
                if u not in seen_u:
                    seen_u.add(u)
                    jobs.append((u, lid))

    jobs.sort(key=lambda x: store.atlas_counts.get(x[1], 0))

    def fetch_rk(job: Tuple[str, str]) -> int:
        url, lid = job
        if not store.needs_more(lid):
            return 0
        st3, ptxt, _ = safe_get(sess, url, min_gap=0.22)
        if st3 != 200:
            return 0
        rec = extract_jsonld_recipe(ptxt)
        if not rec:
            m_h1 = re.search(r"<h1[^>]*>(.*?)</h1>", ptxt, re.I | re.S)
            if not m_h1:
                return 0
            title = strip_tags(m_h1.group(1))
            m_b = re.search(r"(?:Bahan[- ]bahan|Bahan Utama|Bahan:).*?(<ul[^>]*>.*?</ul>)", ptxt, re.I | re.S)
            if not m_b:
                return 0
            lis = re.findall(r"<li[^>]*>(.*?)</li>", m_b.group(1), re.I | re.S)
            ings = clean_ingredients_list(lis)
            if len(ings) < 4:
                return 0
            rec = {"title": title, "ingredients": ings, "blurb": extract_meta_description(ptxt), "cook_minutes": None}
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"] or extract_meta_description(ptxt),
            leaf_id=lid,
            source_lang="id",
            source_url=url,
            source_site="resepkoki.id",
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for res in ex.map(fetch_rk, jobs[:140]):
            added += res
    print(f"  [M6A] Indonesia added: {added}", flush=True)
    return added


MALAY_RULES: List[Tuple[str, List[str]]] = [
    ("bn", ["ambuyat", "nasi katok", "kelupis", "hati buyah", "pais ikan", "pais daging", "soto brunei", "penyaram", "belutak", "brunei", "pulut panggang", "kuih jala", "kuih cincin"]),
    ("sarawak_sabah_borneo", ["sarawak", "sabah", "borneo", "laksa sarawak", "mee kolok", "kolo mee", "pansuh", "pansoh", "linut", "hinava", "tuhau", "umai", "kek lapis sarawak", "midin", "nasi aruk", "mee jawa sarawak", "sinalau", "bambangan", "latok", "bosou", "manok", "terung asam", "dabai"]),
    ("negeri_sembilan_minang", ["negeri sembilan", "nogori", "masak lemak cili api", "daging salai", "itik salai", "keli salai", "rendang minang", "rendang maman", "tempoyak daun kayu", "apam johol", "lemak cili api", "gulai lemak cili padi"]),
    ("kelantan_east_coast", ["kelantan", "terengganu", "pahang", "nasi kerabu", "nasi dagang", "ayam percik", "laksam", "keropok lekor", "sata", "budu", "solok lada", "akok", "lompat tikam", "gulai kawah", "nasi tumpang", "patin tempoyak", "ikan patin", "singgang", "colek"]),
    ("penang_north_malay", ["penang", "pulau pinang", "kedah", "perlis", "perak", "asam laksa", "laksa penang", "nasi kandar", "pasembur", "char kuey teow", "mee udang", "mee sotong", "rojak mamak", "kari kepala ikan", "rendang tok", "laksa utara", "nasi ulam", "peknga", "gulai nangka"]),
    ("melaka_nyonya", ["nyonya", "melaka", "peranakan", "asam pedas", "pongteh", "buah keluak", "laksa nyonya", "pai tee", "otak-otak", "cencalok", "kuih koci", "onde-onde", "kuih lapis", "seri muka", "bengka", "popiah", "mee siam"]),
    ("sg", ["singapura", "singapore", "nasi ayam hainan", "chili crab", "ketam cili", "laksa katong", "kaya toast", "mee rebus", "rojak singapore", "sup tulang merah", "murtabak"]),
]


def harvest_malay(store: HarvestStore) -> int:
    print("[M6B] Harvesting Malay (ms) via ResepiCheNom HF + rasa.my...", flush=True)
    sess = requests.Session()
    added = 0

    # 1. HuggingFace malaysia-ai/resepichenom.com-multiturn (501 authentic Malay recipes!)
    hf_url = "https://huggingface.co/datasets/malaysia-ai/resepichenom.com-multiturn/resolve/main/resepichenom.com"
    st, txt, _ = safe_get(sess, hf_url, max_bytes=3_000_000, min_gap=0.1)
    if st == 200:
        try:
            items = json.loads(txt)
        except Exception:
            items = []
        for idx, obj in enumerate(items):
            if not isinstance(obj, dict):
                continue
            title = str(obj.get("title") or "").strip()
            ings = obj.get("bahan") or obj.get("ingredients") or []
            if not title or not isinstance(ings, list) or len(ings) < 4:
                continue
            blob = (title + " " + " ".join(str(x) for x in ings)).lower()
            lid = None
            for cand, kws in MALAY_RULES:
                if any(kw in blob for kw in kws):
                    lid = cand
                    break
            if not lid:
                continue
            if not store.needs_more(lid):
                continue
            cook_m = parse_iso_minutes(obj.get("Masa Memasak") or obj.get("Masa Penyediaan"))
            cara = obj.get("cara") or []
            blurb = str(cara[0]) if isinstance(cara, list) and cara else ""
            if store.add(
                title=title,
                ingredients=ings,
                blurb=blurb,
                leaf_id=lid,
                source_lang="ms",
                source_url=f"https://huggingface.co/datasets/malaysia-ai/resepichenom.com-multiturn#rec-{idx}",
                source_site="resepichenom.com",
                cook_minutes=cook_m,
            ):
                added += 1

    # 2. rasa.my WordPress search for thin bn, sarawak_sabah_borneo, negeri_sembilan_minang
    rasa_queries = [
        ("bn", "ambuyat"), ("bn", "nasi katok"), ("bn", "kelupis"), ("bn", "pais ikan"),
        ("bn", "kuih penyaram"), ("bn", "brunei"), ("bn", "hati buyah"), ("bn", "pulut panggang"),
        ("sarawak_sabah_borneo", "laksa sarawak"), ("sarawak_sabah_borneo", "mee kolok"),
        ("sarawak_sabah_borneo", "ayam pansuh"), ("sarawak_sabah_borneo", "umai sarawak"),
        ("sarawak_sabah_borneo", "kek lapis sarawak"), ("sarawak_sabah_borneo", "hinava sabah"),
        ("sarawak_sabah_borneo", "tuhau"), ("sarawak_sabah_borneo", "mee jawa sarawak"),
        ("sarawak_sabah_borneo", "midin"), ("sarawak_sabah_borneo", "terung asam"),
        ("negeri_sembilan_minang", "daging salai masak lemak"), ("negeri_sembilan_minang", "itik salai"),
        ("negeri_sembilan_minang", "rendang maman"), ("negeri_sembilan_minang", "masak lemak cili api"),
        ("negeri_sembilan_minang", "tempoyak daun kayu"), ("negeri_sembilan_minang", "apam johol"),
    ]
    jobs: List[Tuple[str, str]] = []
    seen_u: Set[str] = set()
    for lid, q in rasa_queries:
        if not store.needs_more(lid):
            continue
        st2, stxt, _ = safe_get(sess, f"https://www.rasa.my/?s={quote_plus(q)}", min_gap=0.25)
        if st2 != 200:
            continue
        links = list(dict.fromkeys(re.findall(r'href=["\'](https://www\.rasa\.my/[a-z0-9\-]+/)["\']', stxt)))
        for u in links[:4]:
            ul = u.lower()
            if u not in seen_u and any(k in ul for k in ("resipi", "resepi", "cara-", "laksa", "salai", "masak", "rendang", "ambuyat", "katok", "kelupis", "pais", "penyaram", "pansuh", "kolok", "umai", "hinava", "tuhau", "apam", "tempoyak", "midin", "terung")):
                seen_u.add(u)
                jobs.append((u, lid))

    def fetch_rasa(job: Tuple[str, str]) -> int:
        url, lid = job
        if not store.needs_more(lid):
            return 0
        st3, ptxt, _ = safe_get(sess, url, min_gap=0.22)
        if st3 != 200:
            return 0
        rec = extract_jsonld_recipe(ptxt)
        if not rec:
            body = ptxt.split("<body", 1)[-1]
            m_h1 = re.search(r"<h1[^>]*>(.*?)</h1>", body, re.I | re.S)
            if not m_h1:
                return 0
            title = strip_tags(m_h1.group(1))
            ings: List[str] = []
            m_b = re.search(r"(?:BAHAN[- ]BAHAN|Bahan[- ]bahan)[^<]{0,60}</[^>]+>(.*?)(?:CARA\s+MEMASAK|Cara\s+memasak|Cara\s+Membuat|CARA\s+PENYEDIAAN|</article>)", body, re.I | re.S)
            if m_b:
                sec = m_b.group(1)
                lis = re.findall(r"<li[^>]*>(.*?)</li>", sec, re.I | re.S)
                if len(lis) >= 4:
                    ings = clean_ingredients_list(lis)
                else:
                    ps = re.findall(r"<p[^>]*>(.*?)</p>", sec, re.I | re.S)
                    raw_lines: List[str] = []
                    for p in ps:
                        raw_lines.extend(re.split(r"<br\s*/?>", p))
                    ings = clean_ingredients_list(raw_lines)
            if len(ings) < 4:
                return 0
            rec = {"title": title, "ingredients": ings, "blurb": extract_meta_description(ptxt), "cook_minutes": None}
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"] or extract_meta_description(ptxt),
            leaf_id=lid,
            source_lang="ms",
            source_url=url,
            source_site="rasa.my",
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for res in ex.map(fetch_rasa, jobs[:80]):
            added += res
    print(f"  [M6B] Malay added: {added}", flush=True)
    return added


# ---------------------------------------------------------------------------
# MODULE 7: South Asia (hi, kn, ta, bn, mr, dv)
# ---------------------------------------------------------------------------

INDIA_HI_RULES: List[Tuple[str, List[str]]] = [
    ("in_bihar_jharkhand", ["litti", "chokha", "thekua", "sattu", "khaja", "pitha", "dal-pitha", "ghughni", "bihari", "malpua", "dhuska", "chura", "लिट्टी", "ठेकुआ", "सत्तू", "बिहारी"]),
    ("rajasthani_gujarati", ["dal-bati", "bati", "gatte", "gatta", "ker-sangri", "dhokla", "thepla", "khandvi", "undhiyu", "fafda", "handvo", "khakhra", "kadhi", "mirchi-vada", "pyaz-kachori", "ghevar", "churma", "rajasthani", "gujarati", "ढोकला", "थेपला", "खांडवी", "बाटी", "गट्टे"]),
    ("bengali_odia", ["bengali", "rasgulla", "sandesh", "shukto", "alur-dom", "luchi", "cholar-dal", "khichuri", "begun-bhaja", "pitha", "patishapta", "mishti-doi", "payesh", "posto", "odia", "dalma", "rasmalai", "रसगुल्ला", "संदेश", "बंगाली", "पोस्तो"]),
    ("maharashtrian_malvani", ["vada-pav", "misal", "puran-poli", "poha", "kanda-poha", "sabudana", "thalipeeth", "modak", "pav-bhaji", "bharli-vangi", "pithla", "zunka", "batata-vada", "kothimbir", "maharashtrian", "पुरण पोली", "मिसळ", "मोदक", "थालीपीठ"]),
    ("chettinad_tamil", ["sambar", "rasam", "dosa", "idli", "pongal", "uttapam", "medu-vada", "chettinad", "avial", "kootu", "poriyal", "vathal", "adhirasam", "murukku", "सांभर", "रसम", "डोसा", "इडली", "पोंगल"]),
    ("kerala_malabar", ["appam", "puttu", "idiyappam", "aviyal", "olan", "thoran", "pachadi", "payasam", "parotta", "malabar", "kerala", "अप्पम", "पुट्टू", "केरल"]),
    ("in_andhra_telangana", ["pesarattu", "pulihora", "gongura", "gutti-vankaya", "andhra", "upma", "punugulu", "bobbatlu", "पेशरट्टू", "आंध्रा"]),
    ("in_mangalore_coorg", ["neer-dosa", "bisi-bele", "akki-rotti", "ragi-mudde", "mysore-pak", "mangalore", "udupi", "holige", "rava-idli", "मैसूर", "मंगलोर"]),
    ("kashmiri", ["kashmiri", "dum-aloo", "rajma", "nadru", "modur-pulav", "kahwa", "haak", "कश्मीरी", "दम आलू"]),
    ("awadhi_mughlai", ["lucknowi", "awadhi", "mughlai", "shahi-paneer", "malai-kofta", "navratan", "sheermal", "shahi-tukda", "bedmi", "मुगलई", "शाही पनीर", "लखनवी"]),
    ("punjabi_delhi", ["chole", "bhature", "sarson", "makki", "dal-makhani", "paneer-tikka", "aloo-paratha", "kadai-paneer", "amritsari", "kulcha", "rajma-chawal", "punjabi", "छोले", "भटूरे", "सरसों", "दाल मखनी", "पंजाबी"]),
    ("np", ["momo", "momos", "thukpa", "sel-roti", "nepali", "मोमो", "थुकपा"]),
]


def harvest_hindi_nisha(store: HarvestStore) -> int:
    print("[M7A] Harvesting Hindi nishamadhulika.com (hi)...", flush=True)
    sess = requests.Session()
    added = 0
    st, txt, _ = safe_get(sess, "https://nishamadhulika.com/sitemap.xml", max_bytes=3_000_000, min_gap=0.2)
    if st != 200:
        return 0
    locs = re.findall(r"<loc>(https://nishamadhulika\.com/\d+-[^<]+\.html)</loc>", txt)
    jobs: List[Tuple[str, str]] = []
    seen_u: Set[str] = set()
    for u in locs:
        ul = u.lower()
        if u in seen_u:
            continue
        for lid, kws in INDIA_HI_RULES:
            if not store.needs_more(lid):
                continue
            if any(kw in ul for kw in kws if kw.isascii()):
                seen_u.add(u)
                jobs.append((u, lid))
                break

    jobs.sort(key=lambda x: store.atlas_counts.get(x[1], 0))

    def fetch_nisha(job: Tuple[str, str]) -> int:
        url, lid = job
        if not store.needs_more(lid):
            return 0
        st2, ptxt, _ = safe_get(sess, url, min_gap=0.2)
        if st2 != 200:
            return 0
        m_h1 = re.search(r"<h1[^>]*>(.*?)</h1>", ptxt, re.I | re.S)
        if not m_h1:
            return 0
        raw_t = strip_tags(m_h1.group(1))
        # Take Hindi part before - if overly long
        title = raw_t.split(" - ")[0].split("|")[0].strip()
        if not re.search(r"[\u0900-\u097F]", title):
            return 0
        # Extract table/list after आवश्यक सामग्री
        ings: List[str] = []
        m_sec = re.search(r"आवश्यक सामग्री.*?(?:<table[^>]*>(.*?)</table>|<ul[^>]*>(.*?)</ul>)", ptxt, re.I | re.S)
        if m_sec:
            if m_sec.group(1):
                for row in re.findall(r"<tr[^>]*>(.*?)</tr>", m_sec.group(1), re.I | re.S):
                    cells = [strip_tags(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.I | re.S)]
                    cells = [c for c in cells if c and c not in ("सामग्री", "मात्रा", "Ingredients", "Quantity")]
                    if cells:
                        ings.append(" ".join(cells))
            elif m_sec.group(2):
                ings = [strip_tags(x) for x in re.findall(r"<li[^>]*>(.*?)</li>", m_sec.group(2), re.I | re.S)]
        if len(ings) < 4:
            return 0
        # English hint from URL slug e.g. 1234-litti-chokha-recipe.html
        slug = Path(urlparse(url).path).stem
        slug = re.sub(r"^\d+-", "", slug)
        slug = re.sub(r"-recipe(?:-in-hindi)?$", "", slug).replace("-", " ").title()
        ok = store.add(
            title=title,
            en_title_hint=slug,
            ingredients=ings,
            blurb=extract_meta_description(ptxt),
            leaf_id=lid,
            source_lang="hi",
            source_url=url,
            source_site="nishamadhulika.com",
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for res in ex.map(fetch_nisha, jobs[:140]):
            added += res
    print(f"  [M7A] Hindi nishamadhulika added: {added}", flush=True)
    return added


def harvest_hebbars_indic(store: HarvestStore) -> int:
    print("[M7B] Harvesting Hebbars Kitchen (kn/hi)...", flush=True)
    sess = requests.Session()
    added = 0
    cat_pages = [
        ("kn", "in_mangalore_coorg", "https://hebbarskitchen.com/kn/recipes/south-indian-dosa-recipes-kn/"),
        ("kn", "in_mangalore_coorg", "https://hebbarskitchen.com/kn/recipes/south-indian-idli-recipes-kn/"),
        ("kn", "in_mangalore_coorg", "https://hebbarskitchen.com/kn/recipes/breakfast-recipes/"),
        ("hi", "punjabi_delhi", "https://hebbarskitchen.com/hi/recipes/breakfast-recipes-hi/"),
        ("hi", "chettinad_tamil", "https://hebbarskitchen.com/hi/recipes/south-indian-idli-recipes-hi/"),
    ]
    jobs: List[Tuple[str, str, str]] = []
    seen_u: Set[str] = set()
    for lang, lid, curl in cat_pages:
        st, txt, _ = safe_get(sess, curl, min_gap=0.25)
        if st != 200:
            continue
        links = list(dict.fromkeys(re.findall(rf'href=["\'](https://hebbarskitchen\.com/{lang}/[a-z0-9\-]+-recipe[^"\']*/)["\']', txt)))
        for u in links[:12]:
            if u not in seen_u:
                seen_u.add(u)
                jobs.append((u, lang, lid))

    def fetch_hb(job: Tuple[str, str, str]) -> int:
        url, lang, default_lid = job
        st2, ptxt, _ = safe_get(sess, url, min_gap=0.25)
        if st2 != 200:
            return 0
        rec = extract_jsonld_recipe(ptxt)
        if not rec:
            return 0
        # Split bilingual title "ವೆಜ್ ... | veg ..." -> native title + en_title_hint
        raw_t = rec["title"]
        en_hint = ""
        if "|" in raw_t:
            parts = [p.strip() for p in raw_t.split("|", 1)]
            native_t, en_hint = parts[0], parts[1]
        else:
            native_t = raw_t
        lid = default_lid
        ul = url.lower()
        for cand, kws in INDIA_HI_RULES:
            if any(kw in ul for kw in kws if kw.isascii()) and store.needs_more(cand):
                lid = cand
                break
        if not store.needs_more(lid):
            return 0
        ok = store.add(
            title=native_t,
            en_title_hint=en_hint,
            ingredients=rec["ingredients"],
            blurb=rec["blurb"],
            leaf_id=lid,
            source_lang=lang,
            source_url=url,
            source_site="hebbarskitchen.com",
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(fetch_hb, jobs[:40]):
            added += res
    print(f"  [M7B] Hebbars Indic added: {added}", flush=True)
    return added


def harvest_bangladesh_and_maldives(store: HarvestStore) -> int:
    print("[M7C] Harvesting Bangladesh (bn/en-BD) & Maldives (dv/en-MV)...", flush=True)
    sess = requests.Session()
    added = 0

    # 1. Banglar Rannaghor (Bangladesh thin leaf `bd` + `bengali_odia`)
    st, sm_txt, _ = safe_get(sess, "https://www.banglarrannaghor.com/blog-posts-sitemap.xml", min_gap=0.2)
    if st == 200:
        locs = re.findall(r"<loc>(https://www\.banglarrannaghor\.com/post/[^<]+)</loc>", sm_txt)
        bd_kws = ("ilish", "hilsa", "bhuna", "khichuri", "kacchi", "morog", "polao", "tehari", "pitha", "chingri", "bhorta", "shorshe", "chotpoti", "fuchka", "kala-bhuna", "haleem", "rezala", "korma", "shutki", "bengali", "dhaka", "panta", "roshogolla", "payesh", "malpua", "aloor-dom", "begun", "mach", "maach", "fish", "mutton", "beef")
        bd_urls = [u for u in locs if any(k in u.lower() for k in bd_kws)][:35]

        def fetch_bd(url: str) -> int:
            lid = "bd" if store.needs_more("bd") else "bengali_odia"
            if not store.needs_more(lid):
                return 0
            st2, ptxt, _ = safe_get(sess, url, min_gap=0.22)
            if st2 != 200:
                return 0
            rec = extract_jsonld_recipe(ptxt)
            if not rec:
                return 0
            ok = store.add(
                title=rec["title"],
                ingredients=rec["ingredients"],
                blurb=rec["blurb"] or extract_meta_description(ptxt),
                leaf_id=lid,
                source_lang="bn",
                source_url=url,
                source_site="banglarrannaghor.com",
                cook_minutes=rec.get("cook_minutes"),
            )
            return 1 if ok else 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            for res in ex.map(fetch_bd, bd_urls):
                added += res

    # 2. Maldives — lonumedhu.com (authentic Maldivian dishes in Dhivehi dv AND English!)
    mv_queries = [
        "mas-huni", "garudhiya", "rihaakuru", "fihunu-mas", "bis-keemiya", "kulhi-boakibaa",
        "bajiya", "gulha", "kavaabu", "theluli-mas", "kukulhu-riha", "mas-riha", "valhomas",
        "huni-roshi", "masroshi", "saagu-bondibaiy", "dhonkeyo-kajuru", "miruhulee-boava",
        "boshi-mashuni", "kirugarudhiya", "disc-mas", "kandu-kukulhu", "mashuni", "boakibaa",
        "bondibaiy", "hedhikaa", "riha", "roshi", "maldivian", "dhivehi",
    ]
    mv_links: List[Tuple[str, str]] = []  # (url, lang)
    seen_mv: Set[str] = set()
    # Scan first 12 pages of /recipes-in-dhivehi and /recipes for genuine Maldivian dish slugs
    for base, lang in [
        ("https://lonumedhu.com/recipes-in-dhivehi", "dv"),
        ("https://lonumedhu.com/recipes", "en-MV"),
    ]:
        for pg in range(0, 14):
            purl = f"{base}?page={pg}" if pg > 0 else base
            st2, ptxt, _ = safe_get(sess, purl, min_gap=0.2)
            if st2 != 200:
                break
            found = list(dict.fromkeys(re.findall(r'href=["\'](/content/[^"\']+)["\']', ptxt)))
            for rel in found:
                rl = rel.lower()
                if any(k in rl for k in mv_queries):
                    full = "https://lonumedhu.com" + rel
                    if full not in seen_mv:
                        seen_mv.add(full)
                        mv_links.append((full, lang))
            if len(mv_links) >= 40:
                break

    def fetch_mv(job: Tuple[str, str]) -> int:
        url, lang = job
        if not store.needs_more("mv"):
            return 0
        st2, ptxt, _ = safe_get(sess, url, min_gap=0.22)
        if st2 != 200:
            return 0
        m_h1 = re.search(r"<h1[^>]*>(.*?)</h1>", ptxt, re.I | re.S)
        if not m_h1:
            return 0
        title = strip_tags(m_h1.group(1))
        # Extract ingredients list (Lonumedhu uses <p> lines between ބޭނުންވާ ތަކެތި / Ingredients and ހަދާނެ ގޮތް / Instructions)
        ings: List[str] = []
        body = ptxt.split("<body", 1)[-1]
        m_dv = re.search(r"(?:ބޭނުންވާ\s*ތަކެތި|Ingredients)\s*:?\s*</[^>]+>(.*?)(?:ހަދާނެ\s*ގޮތް|Instructions|Method|Directions|</article>)", body, re.I | re.S)
        if m_dv:
            sec = m_dv.group(1)
            lis = re.findall(r"<li[^>]*>(.*?)</li>", sec, re.I | re.S)
            if len(lis) >= 4:
                ings = [strip_tags(x) for x in lis]
            else:
                ps = re.findall(r"<p[^>]*>(.*?)</p>", sec, re.I | re.S)
                raw_lines: List[str] = []
                for p in ps:
                    raw_lines.extend(re.split(r"<br\s*/?>", p))
                ings = [strip_tags(x) for x in raw_lines if len(strip_tags(x)) <= 90]
        if len(ings) < 4:
            for ul in re.findall(r"<ul[^>]*>(.*?)</ul>", body, re.I | re.S):
                cand = clean_ingredients_list(re.findall(r"<li[^>]*>(.*?)</li>", ul, re.I | re.S))
                if 4 <= len(cand) <= 30 and not any("home" in c.lower() or "recipes" in c.lower() for c in cand[:3]):
                    ings = cand
                    break
        if len(ings) < 4:
            return 0
        slug = Path(urlparse(url).path).stem.replace("-recipe-dhivehi", "").replace("-recipe", "").replace("-", " ").title()
        has_dv = bool(re.search(r"[\u0780-\u07BF]", title))
        ok = store.add(
            title=title,
            en_title_hint=slug if has_dv else "",
            ingredients=ings,
            blurb=extract_meta_description(ptxt),
            leaf_id="mv",
            source_lang="dv" if has_dv else "en-MV",
            source_url=url,
            source_site="lonumedhu.com",
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for res in ex.map(fetch_mv, mv_links[:40]):
            added += res
    print(f"  [M7C] Bangladesh + Maldives added: {added}", flush=True)
    return added


# ---------------------------------------------------------------------------
# MODULE 8: Central Asia & Mongolia (uz, ru) — zira.uz, iamcook.ru, povar.ru
# ---------------------------------------------------------------------------

def harvest_central_asia_mongolia(store: HarvestStore) -> int:
    print("[M8] Harvesting Central Asia & Mongolia (uz, ru) via zira.uz, iamcook.ru, povar.ru...", flush=True)
    sess = requests.Session()
    added = 0

    # 1. zira.uz (Uzbek `uz` JSON-LD!)
    st, txt, _ = safe_get(sess, "https://zira.uz/uz/", min_gap=0.25)
    uz_urls: List[str] = []
    if st == 200:
        uz_urls = list(dict.fromkeys(re.findall(r'href=["\'](https://zira\.uz/uz/recipe/[^"\']+)["\']', txt)))
    # Also Uzbek national category on zira.uz
    for cat in ("https://zira.uz/uz/category/milliy-taomlar/", "https://zira.uz/uz/category/asosiy-taomlar/", "https://zira.uz/uz/category/shorvalar/"):
        st2, ctxt, _ = safe_get(sess, cat, min_gap=0.25)
        if st2 == 200:
            uz_urls.extend(re.findall(r'href=["\'](https://zira\.uz/uz/recipe/[^"\']+)["\']', ctxt))
    uz_urls = list(dict.fromkeys(uz_urls))[:35]

    def fetch_zira(url: str) -> int:
        if not store.needs_more("uz"):
            return 0
        st2, ptxt, _ = safe_get(sess, url, min_gap=0.22)
        if st2 != 200:
            return 0
        rec = extract_jsonld_recipe(ptxt)
        if not rec:
            return 0
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"] or extract_meta_description(ptxt),
            leaf_id="uz",
            source_lang="uz",
            source_url=url,
            source_site="zira.uz",
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for res in ex.map(fetch_zira, uz_urls):
            added += res

    # 2. povar.ru (Schema.org Microdata `itemprop="recipeIngredient"` in Russian for kg, tj, kz, uz, mn!)
    povar_cats = [
        ("kg", "https://povar.ru/list/kirgizskaya/"),
        ("tj", "https://povar.ru/list/tadzhikskaya/"),
        ("kz", "https://povar.ru/list/kazahskaya/"),
        ("uz", "https://povar.ru/list/uzbekskaya/"),
        ("mn", "https://povar.ru/list/mongolskaya/"),
    ]
    povar_jobs: List[Tuple[str, str]] = []
    seen_p: Set[str] = set()
    for lid, curl in povar_cats:
        if not store.needs_more(lid):
            continue
        st2, ctxt, _ = safe_get(sess, curl, min_gap=0.25)
        if st2 != 200:
            continue
        links = list(dict.fromkeys(re.findall(r'href=["\'](/recipes/[^"\']+\.html)["\']', ctxt)))
        for rel in links[:32]:
            full = "https://povar.ru" + rel
            if full not in seen_p:
                seen_p.add(full)
                povar_jobs.append((full, lid))

    def fetch_povar(job: Tuple[str, str]) -> int:
        url, lid = job
        if not store.needs_more(lid):
            return 0
        st2, ptxt, _ = safe_get(sess, url, min_gap=0.22)
        if st2 != 200:
            return 0
        rec = extract_jsonld_recipe(ptxt) or extract_microdata_recipe(ptxt)
        if not rec:
            return 0
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"] or extract_meta_description(ptxt),
            leaf_id=lid,
            source_lang="ru",
            source_url=url,
            source_site="povar.ru",
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for res in ex.map(fetch_povar, povar_jobs):
            added += res

    # 3. iamcook.ru (kg, tj, kz, tm, mn, uz!)
    iamcook_cats = [
        ("tm", "https://www.iamcook.ru/search?q=%D1%82%D1%83%D1%80%D0%BA%D0%BC%D0%B5%D0%BD%D1%81%D0%BA"),
        ("tm", "https://www.iamcook.ru/search?q=%D0%B8%D1%88%D0%BB%D0%B5%D0%BA%D0%BB%D0%B8"),
        ("tm", "https://www.iamcook.ru/search?q=%D0%B4%D0%BE%D0%B3%D1%80%D0%B0%D0%BC%D0%B0"),
        ("tm", "https://www.iamcook.ru/search?q=%D1%84%D0%B8%D1%82%D1%87%D0%B8"),
        ("tm", "https://www.iamcook.ru/search?q=%D1%87%D0%BE%D1%80%D0%B1%D0%B0"),
        ("tm", "https://www.iamcook.ru/search?q=%D0%B3%D1%83%D1%82%D0%B0%D0%BF"),
        ("kg", "https://www.iamcook.ru/country/kyrgyzstan"),
        ("tj", "https://www.iamcook.ru/country/tajikistan"),
        ("kz", "https://www.iamcook.ru/country/kazakhstan"),
        ("mn", "https://www.iamcook.ru/country/mongolia"),
        ("uz", "https://www.iamcook.ru/country/uzbekistan"),
    ]
    ic_jobs: List[Tuple[str, str]] = []
    seen_ic: Set[str] = set()
    for lid, curl in iamcook_cats:
        if not store.needs_more(lid):
            continue
        st2, ctxt, _ = safe_get(sess, curl, min_gap=0.25)
        if st2 != 200:
            continue
        links = list(dict.fromkeys(re.findall(r'href=["\'](/showrecipe/\d+)["\']', ctxt)))
        for rel in links[:22]:
            full = "https://www.iamcook.ru" + rel
            if full not in seen_ic:
                seen_ic.add(full)
                ic_jobs.append((full, lid))

    def fetch_iamcook(job: Tuple[str, str]) -> int:
        url, lid = job
        if not store.needs_more(lid):
            return 0
        st2, ptxt, _ = safe_get(sess, url, min_gap=0.22)
        if st2 != 200:
            return 0
        rec = extract_jsonld_recipe(ptxt)
        if not rec:
            m_h1 = re.search(r"<h1[^>]*>(.*?)</h1>", ptxt, re.I | re.S)
            if not m_h1:
                return 0
            title = strip_tags(m_h1.group(1))
            raw_ings = re.findall(r'class="[^"]*ingredient[^"]*"[^>]*>(.*?)</(?:p|div|li|span)>', ptxt, re.I | re.S)
            if not raw_ings:
                raw_ings = re.findall(r'class="[^"]*ingr[^"]*"[^>]*>(.*?)</(?:p|div|li|span)>', ptxt, re.I | re.S)
            ings = [x for x in clean_ingredients_list(raw_ings) if "поиск рецептов" not in x.lower() and not x.lower().startswith("ингредиенты")]
            if len(ings) < 4:
                return 0
            rec = {"title": title, "ingredients": ings, "blurb": extract_meta_description(ptxt), "cook_minutes": None}
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"] or extract_meta_description(ptxt),
            leaf_id=lid,
            source_lang="ru",
            source_url=url,
            source_site="iamcook.ru",
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for res in ex.map(fetch_iamcook, ic_jobs):
            added += res

    print(f"  [M8] Central Asia + Mongolia added: {added}", flush=True)
    return added


# ---------------------------------------------------------------------------
# MODULE 9: Philippines Thin Regional Leaves (tl / en-PH)
# ---------------------------------------------------------------------------

PH_RULES: List[Tuple[str, List[str]]] = [
    ("ph_ilocos_north", ["bagnet", "pinakbet", "pakbet", "dinengdeng", "inabraw", "igado", "vigan", "ilocos", "ilocano", "poqui", "dinardaraan", "sinanglaw", "pinapaitan", "papaitan", "kaleskes", "miki", "tupig", "pinikpikan", "etag", "kiniing", "longganisa"]),
    ("ph_visayas_cebu", ["cebu", "lechon", "inasal", "bacolod", "batchoy", "la-paz", "pancit-molo", "humba", "ngo-hiong", "pochero", "laswa", "kansi", "cansi", "kbl", "kadyos", "binakol", "kinilaw", "sutukil", "bam-i", "bam-e", "balbacua", "linarang", "larang", "piaya", "visayan", "iloilo"]),
    ("ph_mindanao_moro", ["tiyula", "piaparan", "pyanggang", "kulma", "curacha", "satti", "pastil", "sinuglaw", "mindanao", "maranao", "tausug", "zamboanga", "davao", "beef-rendang", "randang", "kagikit", "bakareta", "locon", "palapa"]),
    ("ph_bicol", ["bicol", "laing", "pinangat", "kinunot", "kandingga", "sinantolan", "ginataang", "tinutungang", "kinalas"]),
    ("ph_pampanga_kapampangan", ["sisig", "tocino", "bringhe", "morcon", "pampanga", "kapampangan", "betute", "tibok", "buro", "asado-matua", "estofado", "kare-kare"]),
]


def harvest_philippines(store: HarvestStore) -> int:
    print("[M9] Harvesting Philippines regional (tl/en-PH) via panlasangpinoy, kawalingpinoy, foxyfolksy...", flush=True)
    sess = requests.Session()
    added = 0
    sitemaps = [
        "https://panlasangpinoy.com/post-sitemap.xml",
        "https://panlasangpinoy.com/post-sitemap2.xml",
        "https://www.kawalingpinoy.com/post-sitemap.xml",
        "https://www.kawalingpinoy.com/post-sitemap2.xml",
        "https://www.foxyfolksy.com/post-sitemap.xml",
    ]
    jobs: List[Tuple[str, str]] = []
    seen_u: Set[str] = set()
    for sm in sitemaps:
        st, txt, _ = safe_get(sess, sm, max_bytes=3_000_000, min_gap=0.2)
        if st != 200:
            continue
        for u in re.findall(r"<loc>([^<]+)</loc>", txt):
            ul = u.lower()
            if u in seen_u:
                continue
            for lid, kws in PH_RULES:
                if not store.needs_more(lid):
                    continue
                if any(kw in ul for kw in kws):
                    seen_u.add(u)
                    jobs.append((u, lid))
                    break

    jobs.sort(key=lambda x: store.atlas_counts.get(x[1], 0))

    def fetch_ph(job: Tuple[str, str]) -> int:
        url, lid = job
        if not store.needs_more(lid):
            return 0
        st2, ptxt, _ = safe_get(sess, url, min_gap=0.22)
        if st2 != 200:
            return 0
        rec = extract_jsonld_recipe(ptxt)
        if not rec:
            return 0
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"] or extract_meta_description(ptxt),
            leaf_id=lid,
            source_lang="tl",
            source_url=url,
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(fetch_ph, jobs[:140]):
            added += res
    print(f"  [M9] Philippines added: {added}", flush=True)
    return added


# ---------------------------------------------------------------------------
# MODULE 10: Oceania & Pacific + Rare Thin Asia Leaves (fr, en-AU, en-NZ, en)
#   - 10A: Marmiton French JSON-LD -> pf (French Polynesia), nc (New Caledonia), vu (Vanuatu)
#   - 10B: Chelsea NZ JSON-LD -> nz_south_otago, nz_north_auckland
#   - 10C: WomensWeeklyFood AU + RecipeTinEats + InternationalCuisine -> au_* + Pacific/Asia thin leaves
# ---------------------------------------------------------------------------

def harvest_french_pacific(store: HarvestStore) -> int:
    print("[M10A] Harvesting French Pacific (fr) via marmiton.org...", flush=True)
    sess = requests.Session()
    added = 0
    queries = [
        ("pf", "tahitienne"), ("pf", "tahiti"), ("pf", "polynesien"),
        ("pf", "poulet fafa"), ("pf", "po'e banane"), ("pf", "poe tahitien"),
        ("pf", "maa tinito"), ("pf", "firi firi"), ("pf", "poisson cru lait coco"),
        ("nc", "caledonienne"), ("nc", "caledonien"), ("nc", "bougna"),
        ("nc", "salade tahitienne"), ("nc", "achards caledonien"), ("nc", "cerf"),
        ("nc", "crevettes coco vanille"), ("nc", "igname lait de coco"),
        ("vu", "vanuatu"), ("vu", "laplap"), ("vu", "tuluk"), ("vu", "taro lait coco"),
    ]
    jobs: List[Tuple[str, str]] = []
    seen_u: Set[str] = set()
    for lid, q in queries:
        if not store.needs_more(lid):
            continue
        st, txt, _ = safe_get(sess, f"https://www.marmiton.org/recettes/recherche.aspx?aqt={quote_plus(q)}", min_gap=0.3)
        if st != 200:
            continue
        links = list(dict.fromkeys(re.findall(r'href=["\'](/recettes/recette_[^"\']+\.aspx)["\']', txt)))
        for rel in links[:5]:
            full = "https://www.marmiton.org" + rel
            if full not in seen_u:
                seen_u.add(full)
                jobs.append((full, lid))

    def fetch_m(job: Tuple[str, str]) -> int:
        url, lid = job
        if not store.needs_more(lid):
            return 0
        st2, ptxt, _ = safe_get(sess, url, min_gap=0.28)
        if st2 != 200:
            return 0
        rec = extract_jsonld_recipe(ptxt)
        if not rec:
            return 0
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"] or extract_meta_description(ptxt),
            leaf_id=lid,
            source_lang="fr",
            source_url=url,
            source_site="marmiton.org",
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(fetch_m, jobs[:80]):
            added += res
    print(f"  [M10A] French Pacific added: {added}", flush=True)
    return added


def harvest_nz_chelsea(store: HarvestStore) -> int:
    print("[M10B] Harvesting New Zealand (en-NZ) via chelsea.co.nz...", flush=True)
    sess = requests.Session()
    added = 0
    st, txt, _ = safe_get(sess, "https://www.chelsea.co.nz/sitemap.xml", max_bytes=3_000_000, min_gap=0.2)
    if st != 200:
        return 0
    locs = re.findall(r"<loc>(https://www\.chelsea\.co\.nz/recipes/browse-recipes/[^<]+)</loc>", txt)
    south_kws = ("cheese-roll", "southland", "otago", "bluff", "oyster", "whitebait", "venison", "swede", "central-otago", "apricot", "cherry", "salmon", "mutton", "lamb-shank", "steak-and-cheese", "mince-pie", "savoury-pie", "hokey-pokey", "ginger-crunch", "afghan", "lolly-cake", "louise-cake", "oamaru", "dunedin", "crayfish", "blue-cod", "mussel-fritter", "potato-top")
    north_kws = ("kumara", "feijoa", "pavlova", "anzac", "rewena", "hangi", "boil-up", "paua", "kina", "snapper", "kiwi", "manuka", "tamarillo", "mussel", "colonial-goose", "bacon-and-egg-pie", "ambrosia", "weka", "paraoa")
    jobs: List[Tuple[str, str]] = []
    seen_u: Set[str] = set()
    for u in locs:
        ul = u.lower()
        if u in seen_u:
            continue
        if any(k in ul for k in south_kws) and store.needs_more("nz_south_otago"):
            seen_u.add(u)
            jobs.append((u, "nz_south_otago"))
        elif any(k in ul for k in north_kws) and store.needs_more("nz_north_auckland"):
            seen_u.add(u)
            jobs.append((u, "nz_north_auckland"))

    def fetch_nz(job: Tuple[str, str]) -> int:
        url, lid = job
        if not store.needs_more(lid):
            return 0
        st2, ptxt, _ = safe_get(sess, url, min_gap=0.2)
        if st2 != 200:
            return 0
        rec = extract_jsonld_recipe(ptxt)
        if not rec:
            return 0
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"] or extract_meta_description(ptxt),
            leaf_id=lid,
            source_lang="en-NZ",
            source_url=url,
            source_site="chelsea.co.nz",
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for res in ex.map(fetch_nz, jobs[:70]):
            added += res
    print(f"  [M10B] NZ Chelsea added: {added}", flush=True)
    return added


AU_RULES: List[Tuple[str, List[str]]] = [
    ("au_adelaide_sa", ["adelaide", "barossa", "pie-floater", "king-george-whiting", "whiting", "coffin-bay", "quandong", "shiraz-braised", "fritz", "frog-cake", "kitchener-bun", "south-australian", "blue-swimmer-crab", "garfish", "clare-valley", "mclaren-vale", "oyster-kilpatrick", "pea-and-ham-soup"]),
    ("au_darwin_nt", ["barramundi", "mud-crab", "darwin", "laksa", "kakadu-plum", "buffalo", "crocodile", "mango-chutney", "prawn-laksa", "tropical-mango", "nt-", "top-end", "green-papaya-salad", "chilli-mud-crab"]),
    ("au_perth_wa", ["rock-lobster", "marron", "dhufish", "fremantle", "margaret-river", "manjimup", "truffle", "western-australian", "abrolhos", "scallop", "crayfish", "exmouth-prawn", "blue-manna", "perth", "king-prawn"]),
    ("au_queensland", ["queensland", "moreton-bay-bug", "macadamia", "pumpkin-scone", "coral-trout", "banana-bread", "pineapple", "passionfruit", "lamington", "mango", "spanner-crab", "prawn-cocktail", "gold-coast", "brisbane", "cairns", "bowen-mango"]),
    ("au_red_centre_outback", ["damper", "saltbush", "kangaroo", "wattleseed", "bush-tomato", "pepperberry", "emu", "billy-tea", "outback", "campfire", "bunya-nut", "lemon-myrtle", "finger-lime", "macadamia-damper", "warrigal-greens", "quandong"]),
    ("au_melbourne_vic", ["melbourne", "victoria", "dim-sim", "south-melbourne", "parma", "parmigiana", "flat-white", "smashed-avo", "souvlaki", "gippsland", "yarra-valley", "mornington", "yabby"]),
    ("au_sydney_nsw", ["sydney", "rock-oyster", "meat-pie", "sausage-roll", "pavlova", "chiko", "balmain-bug", "kingfish", "anzac", "vanilla-slice", "neenish-tart", "chicken-schnitzel"]),
    ("au_tasmania_outback", ["tasmanian", "scallop-pie", "leatherwood", "huon", "curried-scallop", "abalone", "wallaby", "apple-isle", "bruney-island"]),
]

IC_THIN_MAP: List[Tuple[str, List[str]]] = [
    ("bt", ["bhutan", "ema-datshi", "phaksha", "kewa-datshi", "jasha"]),
    ("bn", ["brunei", "ambuyat", "nasi-katok"]),
    ("tl", ["timor", "batar-daan", "ikan-sabuko", "tukir", "budu"]),
    ("mv", ["maldives", "maldivian", "mas-huni", "garudhiya", "fihunu"]),
    ("kg", ["kyrgyz", "ashlan", "beshbarmak", "kuurdak", "oromo"]),
    ("tj", ["tajik", "qurutob", "shakarob", "osh-palov"]),
    ("tm", ["turkmen", "dograma", "ishlekli", "gutap"]),
    ("kz", ["kazakh", "baursak", "shorpa"]),
    ("uz", ["uzbek", "plov", "samsa", "lagman"]),
    ("mn", ["mongol", "buuz", "khuushuur", "tsuivan", "khorkhog"]),
    ("kp", ["north-korea", "pyongyang", "naengmyeon"]),
    ("ck", ["cook-island", "ika-mata", "rukau", "poke-banana"]),
    ("pg", ["papua", "new-guinea", "mumu", "kaukau", "saksak"]),
    ("pw", ["palau", "tinola", "taro-rosti", "tama"]),
    ("sb", ["solomon-island", "poi", "cassava-pudding", "ulun"]),
    ("to", ["tonga", "ota-ika", "lu-pulu", "faikakai", "otai"]),
    ("vu", ["vanuatu", "laplap", "tuluk", "simboro"]),
    ("fm", ["micronesia", "marshallese", "kiribati", "nauru", "tuvalu", "pohnpei", "chuuk", "breadfruit"]),
    ("fj", ["fiji", "kokoda", "lovo", "palusami", "rourou"]),
    ("ws", ["samoa", "oka-ia", "palusami", "pani-popo", "faausi", "sapasui"]),
    ("nc", ["new-caledonia", "bougna"]),
    ("pf", ["french-polynesia", "tahiti", "poisson-cru", "fafa"]),
    ("gu", ["guam", "chamorro", "kelaguen", "finadene", "red-rice", "tinaktak"]),
    ("kh", ["cambodia", "khmer", "amok", "lok-lak", "nom-banh-chok"]),
    ("la", ["laos", "lao-", "laotian", "or-lam", "khao-piak", "tam-mak-hoong"]),
    ("mm", ["myanmar", "burmese", "mohinga", "laphet", "shan-noodle", "ohn-no"]),
    ("np", ["nepal", "momo", "dal-bhat", "sel-roti", "choila", "gundruk"]),
    ("in_nagaland", ["nagaland", "naga-pork", "axone", "bamboo-shoot-pork"]),
    ("in_assam_northeast", ["assam", "masor-tenga", "khar", "pitha"]),
]


def harvest_oceania_and_thin_world(store: HarvestStore) -> int:
    print("[M10C] Harvesting Australia regional (en-AU) & thin Pacific/Asia leaves...", flush=True)
    sess = requests.Session()
    added = 0

    # 1. InternationalCuisine.com (all post sitemaps -> 60+ thin Pacific & Asia countries with JSON-LD!)
    ic_jobs: List[Tuple[str, str]] = []
    seen_u: Set[str] = set()
    for sm in (
        "https://www.internationalcuisine.com/post-sitemap.xml",
        "https://www.internationalcuisine.com/post-sitemap2.xml",
        "https://www.internationalcuisine.com/post-sitemap3.xml",
    ):
        st, txt, _ = safe_get(sess, sm, max_bytes=3_000_000, min_gap=0.2)
        if st != 200:
            continue
        for u in re.findall(r"<loc>([^<]+)</loc>", txt):
            ul = u.lower()
            if u in seen_u:
                continue
            for lid, kws in IC_THIN_MAP:
                if not store.needs_more(lid):
                    continue
                if any(kw in ul for kw in kws):
                    seen_u.add(u)
                    ic_jobs.append((u, lid))
                    break

    # 2. GranTurismoTravels (Cambodia, Laos, Vietnam, Thailand, Malaysia, Indonesia) + Hsaba (Myanmar)
    for sm, forced_lid in [
        ("https://hsaba.com/post-sitemap.xml", "mm"),
        ("https://www.grantourismotravels.com/post-sitemap.xml", None),
    ]:
        st, txt, _ = safe_get(sess, sm, max_bytes=2_500_000, min_gap=0.2)
        if st != 200:
            continue
        for u in re.findall(r"<loc>([^<]+)</loc>", txt):
            ul = u.lower()
            if u in seen_u:
                continue
            if forced_lid:
                if store.needs_more(forced_lid) and any(k in ul for k in ("curry", "salad", "noodle", "mohinga", "soup", "rice", "fish", "pork", "chicken", "burmese", "shan", "tea-leaf", "laphet")):
                    seen_u.add(u)
                    ic_jobs.append((u, forced_lid))
            else:
                for lid, kws in IC_THIN_MAP:
                    if store.needs_more(lid) and any(kw in ul for kw in kws):
                        seen_u.add(u)
                        ic_jobs.append((u, lid))
                        break

    # 3. WomensWeeklyFood AU + RecipeTinEats -> thin Australia leaves!
    for sm in (
        "https://www.womensweeklyfood.com.au/post-sitemap.xml",
        "https://www.womensweeklyfood.com.au/post-sitemap2.xml",
        "https://www.womensweeklyfood.com.au/post-sitemap3.xml",
        "https://www.recipetineats.com/post-sitemap.xml",
        "https://www.recipetineats.com/post-sitemap2.xml",
    ):
        st, txt, _ = safe_get(sess, sm, max_bytes=3_000_000, min_gap=0.2)
        if st != 200:
            continue
        for u in re.findall(r"<loc>([^<]+)</loc>", txt):
            ul = u.lower()
            if u in seen_u:
                continue
            for lid, kws in AU_RULES:
                if not store.needs_more(lid):
                    continue
                if any(kw in ul for kw in kws):
                    seen_u.add(u)
                    ic_jobs.append((u, lid))
                    break

    ic_jobs.sort(key=lambda x: store.atlas_counts.get(x[1], 0))

    def fetch_ic(job: Tuple[str, str]) -> int:
        url, lid = job
        if not store.needs_more(lid):
            return 0
        st2, ptxt, _ = safe_get(sess, url, min_gap=0.22)
        if st2 != 200:
            return 0
        rec = extract_jsonld_recipe(ptxt) or extract_microdata_recipe(ptxt)
        if not rec:
            return 0
        lang = "en-AU" if lid.startswith("au_") else ("en-NZ" if lid.startswith("nz_") else "en")
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"] or extract_meta_description(ptxt),
            leaf_id=lid,
            source_lang=lang,
            source_url=url,
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(fetch_ic, ic_jobs[:260]):
            added += res
    print(f"  [M10C] Oceania + thin world added: {added}", flush=True)
    return added


# ---------------------------------------------------------------------------
# MODULE 11: Local-Language Wikibooks Cookbook (ja, zh, id, fr, pt, ko, vi, ru)
#   Only extracts pages with REAL structured ingredient lists (>=4 items)
# ---------------------------------------------------------------------------

def harvest_wikibooks_local(store: HarvestStore) -> int:
    print("[M11] Harvesting local-language Wikibooks Cookbook (fr/pt/id/ja/zh)...", flush=True)
    sess = requests.Session()
    added = 0

    # Targeted queries on native Wikibooks (real cookbook recipes with ingredients!)
    wb_targets = [
        ("fr", "pf", ["tahitien", "poisson cru", "fafa", "polynésien"]),
        ("fr", "nc", ["bougna", "calédonien"]),
        ("fr", "kh", ["amok", "cambodgien", "lok lak"]),
        ("fr", "la", ["laotien", "larb"]),
        ("fr", "vn_hue_imperial", ["bun bo hue", "hué"]),
        ("pt", "tl", ["timor", "timorense", "batar daan"]),
        ("pt", "mo", ["macau", "macaense", "minchi", "galinha à portuguesa", "serradura"]),
        ("id", "id_sulawesi_maluku", ["coto makassar", "papeda", "tinutuan", "rica-rica", "woku", "konro"]),
        ("id", "balinese_east_indo", ["betutu", "lawar", "sate lilit", "taliwang", "plecing"]),
    ]

    for lang, lid, queries in wb_targets:
        if not store.needs_more(lid):
            continue
        for q in queries:
            api = f"https://{lang}.wikibooks.org/w/api.php?action=query&list=search&srsearch={quote_plus(q)}&srlimit=6&format=json"
            st, txt, _ = safe_get(sess, api, min_gap=0.2)
            if st != 200:
                continue
            try:
                hits = json.loads(txt).get("query", {}).get("search", [])
            except Exception:
                continue
            for h in hits:
                ptitle = h.get("title", "")
                if not ptitle:
                    continue
                # Fetch wikitext
                api2 = f"https://{lang}.wikibooks.org/w/api.php?action=query&prop=revisions&rvprop=content&titles={quote_plus(ptitle)}&format=json"
                st2, txt2, _ = safe_get(sess, api2, min_gap=0.2)
                if st2 != 200:
                    continue
                try:
                    pages = json.loads(txt2).get("query", {}).get("pages", {})
                    wikitext = ""
                    for p in pages.values():
                        revs = p.get("revisions", [])
                        if revs:
                            wikitext = revs[0].get("*", "")
                except Exception:
                    continue
                if not wikitext:
                    continue
                # Extract bullet lines under Ingredients section
                m_sec = re.search(r"==\s*(?:Ingrédients|Ingredientes|Bahan(?:-bahan)?|材料|재료)\s*==(.*?)(?:\n==|$)", wikitext, re.I | re.S)
                if not m_sec:
                    continue
                bullets = re.findall(r"^\*+\s*(.+)$", m_sec.group(1), re.M)
                # Strip wiki link markup [[a|b]] -> b
                cleaned_b = [re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", b).replace("'''", "").replace("''", "") for b in bullets]
                ings = clean_ingredients_list(cleaned_b)
                if len(ings) < 4:
                    continue
                # Clean page title (strip "Livre de cuisine/" or "Livro de receitas/" or "Resep/")
                dish_t = ptitle.split("/")[-1].strip()
                url = f"https://{lang}.wikibooks.org/wiki/{quote(ptitle.replace(' ', '_'))}"
                if store.add(
                    title=dish_t,
                    ingredients=ings,
                    blurb=f"{dish_t} ({', '.join(ings[:4])}).",
                    leaf_id=lid,
                    source_lang=lang,
                    source_url=url,
                    source_site=f"{lang}.wikibooks.org",
                ):
                    added += 1
    print(f"  [M11] Wikibooks local added: {added}", flush=True)
    return added


# ---------------------------------------------------------------------------
# MODULE 12 (Pass 2 Boosters): SBS Food (AU/Pacific/rare Asia), KFoods (PK),
#   MadhurasRecipe (Marathi mr), PadhusKitchen (Tamil Nadu), Archana (Nagaland/Bhutan/Assam)
# ---------------------------------------------------------------------------

def harvest_sbs_thin_boost(store: HarvestStore) -> int:
    print("[M12A] Harvesting SBS Food monthly sitemaps for thin AU/Pacific/Asia leaves...", flush=True)
    sess = requests.Session()
    added = 0
    st, txt, _ = safe_get(sess, "https://www.sbs.com.au/food/sitemap-recipe.xml", max_bytes=3_000_000, min_gap=0.2)
    if st != 200:
        return 0
    monthly = re.findall(r"<loc>(https://www\.sbs\.com\.au/food/sitemap-recipe-\d{4}-\d{2}\.xml)</loc>", txt)
    # Take ~48 diverse monthly sitemaps (most recent + spread across years)
    chosen = monthly[-36:] + monthly[::6][:16]
    chosen = list(dict.fromkeys(chosen))

    sbs_rules: List[Tuple[str, List[str]]] = [
        ("au_red_centre_outback", ["damper", "kangaroo", "saltbush", "wattleseed", "bush-tomato", "pepperberry", "lemon-myrtle", "finger-lime", "emu", "bunya", "warrigal", "quandong", "outback", "native-thyme", "macadamia-damper"]),
        ("au_adelaide_sa", ["adelaide", "barossa", "whiting", "pie-floater", "coffin-bay", "shiraz-braised", "frog-cake", "south-australian", "blue-swimmer-crab", "garfish"]),
        ("au_perth_wa", ["marron", "dhufish", "rock-lobster", "fremantle", "margaret-river", "manjimup", "truffle", "western-australian", "abrolhos", "crayfish"]),
        ("au_darwin_nt", ["barramundi", "mud-crab", "darwin", "kakadu", "crocodile", "buffalo", "top-end"]),
        ("au_queensland", ["moreton-bay", "macadamia", "coral-trout", "pumpkin-scone", "queensland", "spanner-crab", "lamington"]),
        ("nz_south_otago", ["cheese-roll", "southland", "otago", "whitebait", "bluff-oyster", "venison", "hokey-pokey", "afghan-biscuit", "lolly-cake", "blue-cod"]),
        ("ck", ["ika-mata", "cook-island", "rukau"]),
        ("to", ["tongan", "tonga", "ota-ika", "lu-pulu", "otai"]),
        ("pg", ["papua", "new-guinea", "mumu", "kaukau"]),
        ("vu", ["vanuatu", "laplap", "tuluk"]),
        ("fj", ["fijian", "fiji", "kokoda", "palusami", "lovo", "rourou"]),
        ("ws", ["samoan", "samoa", "oka-ia", "pani-popo", "sapasui", "faausi"]),
        ("pw", ["palau", "palauan"]),
        ("sb", ["solomon-island"]),
        ("fm", ["micronesia", "breadfruit", "pohnpei", "marshallese", "kiribati"]),
        ("pf", ["tahitian", "tahiti", "poisson-cru", "fafa", "polynesian"]),
        ("nc", ["caledonian", "bougna"]),
        ("in_nagaland", ["naga", "nagaland", "axone", "bamboo-shoot-pork", "bhut-jolokia"]),
        ("in_assam_northeast", ["assam", "assamese", "masor-tenga", "manipuri", "mizo", "sikkimese"]),
        ("bt", ["bhutan", "bhutanese", "ema-datshi", "phaksha", "datshi"]),
        ("bn", ["brunei", "ambuyat", "nasi-katok"]),
        ("tl", ["timor", "timorese", "batar-daan", "sabuko"]),
        ("tm", ["turkmen", "dograma", "ishlekli"]),
        ("pk_balochistan_gilgit", ["balochi", "sajji", "dumpukht", "chapshuro", "hunza", "gilgit", "rosh"]),
        ("sarawak_sabah_borneo", ["sarawak", "sabah", "kolo-mee", "hinava", "umai", "pansuh"]),
        ("ph_mindanao_moro", ["mindanao", "tiyula", "piaparan", "maranao", "tausug", "curacha", "zamboanga"]),
    ]

    jobs: List[Tuple[str, str]] = []
    seen_u: Set[str] = set()

    def scan_sm(sm_url: str) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        st2, stxt, _ = safe_get(sess, sm_url, min_gap=0.15)
        if st2 != 200:
            return out
        for u in re.findall(r"<loc>(https://www\.sbs\.com\.au/food/recipe/[^<]+)</loc>", stxt):
            ul = u.lower()
            for lid, kws in sbs_rules:
                if not store.needs_more(lid):
                    continue
                if any(kw in ul for kw in kws):
                    out.append((u, lid))
                    break
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for batch in ex.map(scan_sm, chosen):
            for u, lid in batch:
                if u not in seen_u:
                    seen_u.add(u)
                    jobs.append((u, lid))

    jobs.sort(key=lambda x: store.atlas_counts.get(x[1], 0))

    def fetch_sbs(job: Tuple[str, str]) -> int:
        url, lid = job
        if not store.needs_more(lid):
            return 0
        st2, ptxt, _ = safe_get(sess, url, min_gap=0.2)
        if st2 != 200:
            return 0
        rec = extract_jsonld_recipe(ptxt)
        if not rec:
            return 0
        lang = "en-AU" if lid.startswith("au_") else ("en-NZ" if lid.startswith("nz_") else "en")
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"] or extract_meta_description(ptxt),
            leaf_id=lid,
            source_lang=lang,
            source_url=url,
            source_site="sbs.com.au",
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(fetch_sbs, jobs[:160]):
            added += res
    print(f"  [M12A] SBS Food thin boost added: {added}", flush=True)
    return added


def harvest_pakistan_kfoods(store: HarvestStore) -> int:
    print("[M12B] Harvesting Pakistan thin leaves (pk_balochistan_gilgit, pk_kpk_peshawar, pk_sindh_karachi) via kfoods.com...", flush=True)
    sess = requests.Session()
    added = 0
    pk_queries = [
        ("pk_balochistan_gilgit", "balochi sajji"),
        ("pk_balochistan_gilgit", "balochi"),
        ("pk_balochistan_gilgit", "dumpukht"),
        ("pk_balochistan_gilgit", "namkeen rosh"),
        ("pk_balochistan_gilgit", "rosh"),
        ("pk_balochistan_gilgit", "khaddi"),
        ("pk_balochistan_gilgit", "landhi"),
        ("pk_balochistan_gilgit", "chapshuro"),
        ("pk_kpk_peshawar", "peshawari"),
        ("pk_kpk_peshawar", "chapli kabab"),
        ("pk_kpk_peshawar", "shinwari"),
        ("pk_sindh_karachi", "sindhi biryani"),
        ("pk_sindh_karachi", "sindhi curry"),
        ("pk_punjab_lahore", "lahori chargha"),
    ]
    jobs: List[Tuple[str, str]] = []
    seen_u: Set[str] = set()
    for lid, q in pk_queries:
        if not store.needs_more(lid):
            continue
        st, txt, _ = safe_get(sess, f"https://kfoods.com/recipes/search?q={quote_plus(q)}", min_gap=0.25)
        if st != 200:
            st, txt, _ = safe_get(sess, f"https://www.kfoods.com/recipes/search.aspx?s={quote_plus(q)}", min_gap=0.25)
        if st != 200:
            continue
        links = list(dict.fromkeys(re.findall(r'href=["\'](https?://(?:www\.)?kfoods\.com/recipes/[^"\']+_rid\d+|/recipes/[^"\']+_rid\d+)["\']', txt)))
        for rel in links[:6]:
            full = rel if rel.startswith("http") else "https://www.kfoods.com" + rel
            if full not in seen_u:
                seen_u.add(full)
                jobs.append((full, lid))

    def fetch_kf(job: Tuple[str, str]) -> int:
        url, lid = job
        if not store.needs_more(lid):
            return 0
        st2, ptxt, _ = safe_get(sess, url, min_gap=0.22)
        if st2 != 200:
            return 0
        rec = extract_jsonld_recipe(ptxt)
        if not rec:
            return 0
        # Filter out unrelated Western dishes returned by search
        tl = rec["title"].lower()
        if any(w in tl for w in ("burger", "pizza", "pasta", "brownie", "cupcake", "pancake")):
            return 0
        has_ur = bool(re.search(r"[\u0600-\u06FF]", rec["title"]))
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"] or extract_meta_description(ptxt),
            leaf_id=lid,
            source_lang="ur" if has_ur else "en-PK",
            source_url=url,
            source_site="kfoods.com",
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for res in ex.map(fetch_kf, jobs[:70]):
            added += res
    print(f"  [M12B] Pakistan KFoods added: {added}", flush=True)
    return added


def harvest_south_asia_extra(store: HarvestStore) -> int:
    print("[M12C] Harvesting Nagaland, Bhutan, Marathi (mr), Tamil (ta) via archanaskitchen & madhurasrecipe & padhuskitchen...", flush=True)
    sess = requests.Session()
    added = 0
    jobs: List[Tuple[str, str, str]] = []  # (url, lid, lang)
    seen_u: Set[str] = set()

    # 1. Archana's Kitchen sitemap for thin Nagaland, Assam, Bhutan, Balochistan, Bihar, Sri Lanka
    st, sm_txt, _ = safe_get(sess, "https://www.archanaskitchen.com/sitemap.xml", max_bytes=3_500_000, min_gap=0.2)
    if st == 200:
        ak_rules = [
            ("in_nagaland", ["naga-", "nagaland", "axone", "akhuni", "bamboo-shoot", "king-chilli", "bhut-jolokia", "smoked-pork"]),
            ("in_assam_northeast", ["assam", "masor-tenga", "khar-", "manipuri", "mizo", "sikkim", "meghalaya", "tripura", "arunachal"]),
            ("bt", ["bhutan", "ema-datshi", "kewa-datshi", "shamu-datshi", "phaksha", "jasha"]),
            ("pk_balochistan_gilgit", ["balochi", "sajji", "dumpukht", "rosh", "peshawari", "shinwari"]),
            ("lk_jaffna_north", ["jaffna", "sri-lankan-crab", "odiyal", "kool"]),
            ("bd", ["bangladeshi", "dhaka", "kacchi-biryani", "kala-bhuna", "morog-polao"]),
        ]
        for u in re.findall(r"<loc>([^<]+)</loc>", sm_txt):
            ul = u.lower()
            if u in seen_u:
                continue
            for lid, kws in ak_rules:
                if not store.needs_more(lid):
                    continue
                if any(kw in ul for kw in kws):
                    seen_u.add(u)
                    jobs.append((u, lid, "en-IN"))
                    break

    # 2. MadhurasRecipe (Marathi `mr` / Maharashtrian)
    st, m_txt, _ = safe_get(sess, "https://madhurasrecipe.com/post-sitemap.xml", max_bytes=2_500_000, min_gap=0.2)
    if st == 200 and store.needs_more("maharashtrian_malvani"):
        mr_kws = ("puran", "misal", "modak", "thalipeeth", "vada-pav", "zunka", "pithla", "bharli", "kothimbir", "sabudana", "solkadhi", "malvani", "kolhapuri", "bhakri", "ukadiche", "shrikhand", "amti", "usal", "pohe", "poha")
        for u in re.findall(r"<loc>([^<]+)</loc>", m_txt):
            ul = u.lower()
            if u not in seen_u and any(k in ul for k in mr_kws):
                seen_u.add(u)
                jobs.append((u, "maharashtrian_malvani", "mr"))
                if len(jobs) >= 120:
                    break

    # 3. PadhusKitchen (Tamil Nadu `chettinad_tamil` & `lk_jaffna_north`)
    st, p_txt, _ = safe_get(sess, "https://www.padhuskitchen.com/post-sitemap.xml", max_bytes=2_500_000, min_gap=0.2)
    if st == 200 and store.needs_more("chettinad_tamil"):
        ta_kws = ("chettinad", "kuzhambu", "rasam", "sambar", "pongal", "kootu", "poriyal", "vathal", "adhirasam", "paniyaram", "adai", "sundal", "avial", "mor-kuzhambu", "kara-kuzhambu")
        for u in re.findall(r"<loc>([^<]+)</loc>", p_txt):
            ul = u.lower()
            if u not in seen_u and any(k in ul for k in ta_kws):
                seen_u.add(u)
                jobs.append((u, "chettinad_tamil", "ta"))
                if len(jobs) >= 160:
                    break

    jobs.sort(key=lambda x: store.atlas_counts.get(x[1], 0))

    def fetch_sa(job: Tuple[str, str, str]) -> int:
        url, lid, lang = job
        if not store.needs_more(lid):
            return 0
        st2, ptxt, _ = safe_get(sess, url, min_gap=0.22)
        if st2 != 200:
            return 0
        rec = extract_jsonld_recipe(ptxt) or extract_microdata_recipe(ptxt)
        if not rec:
            return 0
        ok = store.add(
            title=rec["title"],
            ingredients=rec["ingredients"],
            blurb=rec["blurb"] or extract_meta_description(ptxt),
            leaf_id=lid,
            source_lang=lang,
            source_url=url,
            cook_minutes=rec.get("cook_minutes"),
        )
        return 1 if ok else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(fetch_sa, jobs[:140]):
            added += res
    print(f"  [M12C] South Asia extra added: {added}", flush=True)
    return added


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def polish_existing_jsonl(path: Path) -> None:
    """Clean & tighten every record in OUT_PATH with updated title/ingredient/non-dish rules."""
    if not path.exists():
        return
    store = HarvestStore()
    raw_lines = [ln for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    kept = 0
    dropped = 0
    for ln in raw_lines:
        try:
            rec = json.loads(ln)
        except Exception:
            dropped += 1
            continue
        t = clean_title(rec.get("title", ""))
        if not t or NON_DISH_RE.search(t):
            dropped += 1
            continue
        ings = clean_ingredients_list(rec.get("ingredients", []))
        # Drop Vietnam cooking-school nav menus / business articles masquerading as recipes
        if any(bad in i.lower() for i in ings for bad in ("chuyên đề", "khóa học", "mở quán", "chi phí", "kinh doanh", "lớp học", "tuyển sinh")):
            dropped += 1
            continue
        if any(bad in t.lower() for bad in ("thu hút khách", "mở quán", "kinh doanh", "chi phí", "tuyển sinh", "học viên", "đào tạo")):
            dropped += 1
            continue
        # Drop non-Maldivian foreign dishes from lonumedhu.com
        if rec.get("leaf_id") == "mv" and any(bad in (rec.get("source_url", "") + " " + rec.get("en_title_hint", "")).lower() for bad in ("london-cake", "thai-green", "pasta", "pizza", "brownie", "lasagna", "tiramisu", "cheesecake", "ramen", "sushi", "vanilla-juice")):
            dropped += 1
            continue
        # Fix stripped fraction slash at start like "/2 cup" -> "1/2 cup", "/4 tsp" -> "1/4 tsp"
        fixed_ings: List[str] = []
        for ing in ings:
            ing = re.sub(r"^[⁄/](\d)", r"1/\1", ing)
            ing = re.sub(r"^,\s*", "", ing)
            if len(ing) >= 2:
                fixed_ings.append(ing)
        if len(fixed_ings) < 4:
            dropped += 1
            continue
        hint = clean_title(rec.get("en_title_hint", ""))
        # Drop pure numeric/junk hints like "42 3"
        if hint and not re.search(r"[A-Za-z]{3,}", hint):
            hint = ""
        # Strip trailing "in kannada" / "in hindi" from Hebbars hints
        hint = re.sub(r"\s+in\s+(?:kannada|hindi|tamil|marathi|telugu|malayalam|bengali)\s*$", "", hint, flags=re.I).strip()
        ok = store.add(
            title=t,
            en_title_hint=hint,
            ingredients=fixed_ings,
            blurb=clean_blurb(rec.get("blurb", "")),
            leaf_id=rec["leaf_id"],
            source_lang=rec["source_lang"],
            source_url=rec["source_url"],
            source_site=rec.get("source_site"),
            cook_minutes=rec.get("cook_minutes"),
            force_cap=50,
        )
        if ok:
            kept += 1
        else:
            dropped += 1

    # Mini-fetch for Cook Islands (ck) via internationalcuisine.com search + en.wikibooks.org
    sess = requests.Session()
    if store.leaf_harvested.get("ck", 0) < 3:
        for q in ("cook islands", "ika mata", "rukau"):
            st, txt, _ = safe_get(sess, f"https://www.internationalcuisine.com/?s={quote_plus(q)}", min_gap=0.25)
            if st == 200:
                links = list(dict.fromkeys(re.findall(r'href=["\'](https://www\.internationalcuisine\.com/[a-z0-9\-]+/)["\']', txt)))
                for u in links[:6]:
                    ul = u.lower()
                    if any(k in ul for k in ("cook-island", "ika-mata", "rukau", "poke", "arrowroot", "pawpaw")):
                        st2, ptxt, _ = safe_get(sess, u, min_gap=0.25)
                        if st2 == 200:
                            rec = extract_jsonld_recipe(ptxt)
                            if rec:
                                store.add(
                                    title=rec["title"],
                                    ingredients=rec["ingredients"],
                                    blurb=rec["blurb"] or extract_meta_description(ptxt),
                                    leaf_id="ck",
                                    source_lang="en",
                                    source_url=u,
                                    cook_minutes=rec.get("cook_minutes"),
                                )

    store.save(path)
    thin_hit = sum(1 for lid in store.leaf_harvested if store.atlas_counts.get(lid, 0) < 25)
    thin_tot = sum(1 for lid in store.valid_leaves if store.atlas_counts.get(lid, 0) < 25)
    print(f"[CLEAN] Polished {len(raw_lines)} -> {len(store.records)} kept ({dropped} dropped)", flush=True)
    print(f"Leaves covered        : {len(store.leaf_harvested)} / {len(store.valid_leaves)}", flush=True)
    print(f"Thin leaves (<25) hit : {thin_hit} / {thin_tot}", flush=True)
    print(f"Languages ({len(store.lang_counts)}): {dict(store.lang_counts.most_common())}", flush=True)


def main() -> None:
    if "--clean" in sys.argv:
        polish_existing_jsonl(OUT_PATH)
        return
    t0 = time.time()
    pass2_only = "--pass2" in sys.argv
    store = HarvestStore()
    if pass2_only:
        prev = store.load_existing(OUT_PATH)
        print(f"[PASS 2] Loaded {prev} existing recipes from {OUT_PATH}", flush=True)
    else:
        print(
            f"Loaded {len(store.valid_leaves)} Asia & Oceania leaves "
            f"({sum(1 for lid in store.valid_leaves if store.atlas_counts.get(lid, 0) < 25)} thin <25). "
            f"Already-seen v9 URLs: {len(store.seen_urls)}",
            flush=True,
        )

    if pass2_only:
        modules: List[Callable[[HarvestStore], int]] = [
            harvest_thailand_wongnai,
            harvest_malay,
            harvest_bangladesh_and_maldives,
            harvest_sbs_thin_boost,
            harvest_pakistan_kfoods,
            harvest_south_asia_extra,
        ]
    else:
        modules = [
            harvest_japan_maff,
            harvest_china_xiachufang,
            harvest_icook_tw,
            harvest_korea_10000,
            harvest_thailand_wongnai,
            harvest_vietnam,
            harvest_indonesia,
            harvest_malay,
            harvest_hindi_nisha,
            harvest_hebbars_indic,
            harvest_bangladesh_and_maldives,
            harvest_central_asia_mongolia,
            harvest_philippines,
            harvest_french_pacific,
            harvest_nz_chelsea,
            harvest_oceania_and_thin_world,
            harvest_wikibooks_local,
            harvest_sbs_thin_boost,
            harvest_pakistan_kfoods,
            harvest_south_asia_extra,
        ]

    # Run independent regional modules concurrently (4 at a time to stay super fast & polite)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fn, store) for fn in modules]
        for fut in concurrent.futures.as_completed(futs):
            try:
                fut.result()
            except Exception as e:
                print(f"  [ERR] module failed: {e}", flush=True)

    store.save(OUT_PATH)
    elapsed = time.time() - t0
    print("\n================ HARVEST SUMMARY ================", flush=True)
    print(f"Total recipes written : {len(store.records)}", flush=True)
    print(f"Leaves covered        : {len(store.leaf_harvested)} / {len(store.valid_leaves)}", flush=True)
    thin_hit = sum(1 for lid in store.leaf_harvested if store.atlas_counts.get(lid, 0) < 25)
    thin_tot = sum(1 for lid in store.valid_leaves if store.atlas_counts.get(lid, 0) < 25)
    print(f"Thin leaves (<25) hit : {thin_hit} / {thin_tot}", flush=True)
    print(f"Languages ({len(store.lang_counts)}): {dict(store.lang_counts.most_common())}", flush=True)
    print(f"Sites ({len(store.site_counts)}): {dict(store.site_counts.most_common(25))}", flush=True)
    print(f"Elapsed               : {elapsed:.1f}s", flush=True)
    print(f"Output                : {OUT_PATH}", flush=True)

    # Print thin leaves still missing or <5 harvested
    missing_thin = [
        (store.atlas_counts.get(lid, 0), lid, store.leaf_harvested.get(lid, 0), store.leaf_names[lid])
        for lid in store.valid_leaves
        if store.atlas_counts.get(lid, 0) < 25 and store.leaf_harvested.get(lid, 0) < 5
    ]
    missing_thin.sort()
    if missing_thin:
        print(f"\nThin leaves with <5 new recipes ({len(missing_thin)}):", flush=True)
        for cur, lid, got, nm in missing_thin:
            print(f"  atlas={cur:2d} new={got:2d} | {lid:28s} | {nm}", flush=True)


if __name__ == "__main__":
    main()
