"""
Polite HTTP-200 & JSON-LD / Clean-HTML Verification Probe for SCRAPE_MANIFEST_V7.json.
Checks sitemaps (sitemap_index.xml / post-sitemap.xml / sitemap.xml), samples 1-2 recipe pages
for Schema.org Recipe JSON-LD or structured HTML, checks Wikibooks MediaWiki categories, and
verifies HuggingFace dataset URLs via HEAD requests.
Never bypasses 403/429/CAPTCHA; skips any blocked host cleanly.
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

UA = "Mozilla/5.0 (compatible; FlavorAtlasHarvester/7.0; +open-culinary-research)"
TIMEOUT = 10

CANDIDATE_SITES: List[Dict] = [
    # --- TIER 1: GLOBAL "COOK EVERY COUNTRY" ENCYCLOPEDIC BLOGS (ALL ~195 COUNTRIES!) ---
    {"id": "196_flavors", "name": "196 Flavors (Global 195-Country Encyclopedia)", "base": "https://www.196flavors.com", "tier": "encyclopedic", "regions": ["ALL_195"]},
    {"id": "international_cuisine", "name": "International Cuisine (195+ Countries)", "base": "https://www.internationalcuisine.com", "tier": "encyclopedic", "regions": ["ALL_195"]},
    {"id": "global_table_adventure", "name": "Global Table Adventure (195 Countries)", "base": "https://globaltableadventure.com", "tier": "encyclopedic", "regions": ["ALL_195"]},
    {"id": "curious_cuisiniere", "name": "Curious Cuisiniere (Global Country Atlas)", "base": "https://www.curiouscuisiniere.com", "tier": "encyclopedic", "regions": ["ALL_195"]},
    {"id": "foreign_fork", "name": "The Foreign Fork (Cook Every Country)", "base": "https://foreignfork.com", "tier": "encyclopedic", "regions": ["ALL_195"]},
    {"id": "taras_multicultural_table", "name": "Tara's Multicultural Table (Global Authentic)", "base": "https://tarasmulticulturaltable.com", "tier": "encyclopedic", "regions": ["ALL_195"]},
    {"id": "a_kitchen_hoors_adventures", "name": "A Kitchen Hoor's Adventures (World Cuisines)", "base": "https://www.akitchenhoorsadventures.com", "tier": "encyclopedic", "regions": ["ALL_195"]},
    {"id": "daring_gourmet", "name": "The Daring Gourmet (World Authentic Classics)", "base": "https://www.daringgourmet.com", "tier": "encyclopedic", "regions": ["ALL_195"]},
    {"id": "tasteatlas", "name": "TasteAtlas (World Dishes)", "base": "https://www.tasteatlas.com", "tier": "encyclopedic", "regions": ["ALL_195"]},
    {"id": "travel_food_atlas", "name": "Travel Food Atlas (Global Dishes)", "base": "https://travelfoodatlas.com", "tier": "encyclopedic", "regions": ["ALL_195"]},
    {"id": "whats4eats", "name": "Whats4Eats (World Country Recipes)", "base": "https://www.whats4eats.com", "tier": "encyclopedic", "regions": ["ALL_195"]},
    {"id": "global_kitchen_travels", "name": "Global Kitchen Travels (World Recipes)", "base": "https://globalkitchentravels.com", "tier": "encyclopedic", "regions": ["ALL_195"]},
    {"id": "where_is_my_spoon", "name": "Where Is My Spoon (Romania, Balkans, Eastern EU & World)", "base": "https://whereismyspoon.co", "tier": "encyclopedic", "regions": ["ro", "ba", "rs", "hr", "bg", "al", "hu", "de", "at", "md", "si", "me", "mk"]},
    {"id": "mission_food", "name": "Mission: Food (Armenia, Central Asia, Baltics, Balkans & World)", "base": "https://www.mission-food.com", "tier": "encyclopedic", "regions": ["am", "ge", "az", "uz", "kz", "kg", "lv", "lt", "ee", "pl", "ua", "by", "ba", "rs"]},

    # --- TIER 2: AFRICA (WEST, CENTRAL, SOUTHERN, EAST, HORN, ISLANDS, NORTH) ---
    {"id": "african_bites", "name": "Immaculate Bites / African Bites (Africa & Caribbean)", "base": "https://www.africanbites.com", "tier": "regional", "regions": ["cm", "ng", "gh", "sn", "ke", "tz", "za", "jm", "tt", "bb", "ht", "gy"]},
    {"id": "chef_lolas_kitchen", "name": "Chef Lola's Kitchen (West & East Africa)", "base": "https://cheflolaskitchen.com", "tier": "regional", "regions": ["ng", "gh", "sn", "ci", "cm", "ke", "tz", "ug", "et", "za", "zw"]},
    {"id": "precious_core", "name": "Precious Core (Cameroon, Central & West Africa)", "base": "https://www.preciouscore.com", "tier": "regional", "regions": ["cm", "cd", "cg", "ga", "ng", "sn", "ci", "bj", "tg"]},
    {"id": "sisi_jemimah", "name": "Sisi Jemimah (Authentic Nigerian Regional)", "base": "https://sisijemimah.com", "tier": "regional", "regions": ["ng_lagos_yoruba", "ng_north_hausa", "ng_igbo_southeast", "ng"]},
    {"id": "all_nigerian_recipes", "name": "All Nigerian Recipes (Igbo, Yoruba, Hausa)", "base": "https://www.allnigerianrecipes.com", "tier": "regional", "regions": ["ng_lagos_yoruba", "ng_north_hausa", "ng_igbo_southeast", "ng"]},
    {"id": "ginger_and_sea_salt", "name": "Ginger and Sea Salt (Ghana & West Africa)", "base": "https://gingerandseasalt.com", "tier": "regional", "regions": ["gh", "ng", "sn", "ci", "tg", "bj", "ml", "bf"]},
    {"id": "yummy_medley", "name": "Yummy Medley (Pan-African)", "base": "https://www.yummymedley.com", "tier": "regional", "regions": ["ng", "gh", "sn", "et", "ke", "tz", "cm", "za", "ug", "zw"]},
    {"id": "swahili_food", "name": "Swahili Food (Kenya, Tanzania, Zanzibar, Comoros)", "base": "https://swahilifood.com", "tier": "regional", "regions": ["ke", "tz", "ug", "so", "km", "mg", "mu"]},
    {"id": "kaluhis_kitchen", "name": "Kaluhi's Kitchen (Kenya & East Africa)", "base": "https://www.kaluhiskitchen.com", "tier": "regional", "regions": ["ke", "tz", "ug", "rw", "bi"]},
    {"id": "xawaash", "name": "Xawaash (Somalia, Djibouti & Horn of Africa)", "base": "https://xawaash.com", "tier": "regional", "regions": ["so", "dj", "et", "er", "ke"]},
    {"id": "drizzle_and_dip", "name": "Drizzle and Dip (South Africa & Southern Africa)", "base": "https://drizzleanddip.com", "tier": "regional", "regions": ["za", "za_cape_malay", "za_joburg_braai", "na", "bw", "zw"]},
    {"id": "taste_of_maroc", "name": "Taste of Maroc (Morocco & Maghreb)", "base": "https://tasteofmaroc.com", "tier": "regional", "regions": ["ma", "dz", "tn", "ly", "mr"]},
    {"id": "amiras_pantry", "name": "Amira's Pantry (Egypt, Libya, North Africa & Levant)", "base": "https://amiraspantry.com", "tier": "regional", "regions": ["eg", "ly", "sd", "ma", "dz", "tn", "lb", "ps", "jo", "sy", "iq", "ye", "sa"]},
    {"id": "cuizine_maurice", "name": "Cuizine Maurice (Mauritius, Seychelles, Réunion)", "base": "https://www.cuizine-maurice.com", "tier": "regional", "regions": ["mu", "sc", "mg", "km"]},
    {"id": "african_food_network", "name": "African Food Network (All 54 African Countries)", "base": "https://africanfoodnetwork.com", "tier": "regional", "regions": ["ng", "gh", "ke", "za", "et", "sn", "cm", "cd", "ug", "tz", "zw", "zm", "mw", "bw", "na", "rw", "ao", "mz", "lr", "sl", "gn", "ml", "bf", "bj", "tg", "gm"]},

    # --- TIER 3: SIBERIA, RUSSIA, CENTRAL ASIA, MONGOLIA, BALTICS, BALKANS, CAUCASUS, ARCTIC ---
    {"id": "peters_food_adventures", "name": "Peter's Food Adventures (Siberia, Russia, Central Asia)", "base": "https://petersfoodadventures.com", "tier": "regional", "regions": ["ru_siberia_far_east", "ru_moscow_central", "ru_tatarstan_volga", "kz", "uz", "kg", "mn", "ua", "by"]},
    {"id": "vikalinka", "name": "Vikalinka (Siberia & Russia)", "base": "https://vikalinka.com", "tier": "regional", "regions": ["ru_siberia_far_east", "ru_moscow_central", "ru_st_petersburg", "ru_tatarstan_volga", "ua", "by"]},
    {"id": "olgas_flavor_factory", "name": "Olga's Flavor Factory (Belarus, Russia, Ukraine)", "base": "https://www.olgasflavorfactory.com", "tier": "regional", "regions": ["by", "ru", "ua", "kz", "uz"]},
    {"id": "momsdish", "name": "Momsdish (Ukraine, Russia, Belarus, Central Asia)", "base": "https://momsdish.com", "tier": "regional", "regions": ["ua", "by", "ru", "uz", "kz", "md", "ge"]},
    {"id": "balkan_lunch_box", "name": "Balkan Lunch Box (Bosnia, Serbia, Croatia, Montenegro, Slovenia, North Macedonia)", "base": "https://balkanlunchbox.com", "tier": "regional", "regions": ["ba", "rs", "hr", "me", "si", "mk", "al", "xk", "bg"]},
    {"id": "chasing_the_donkey", "name": "Chasing The Donkey (Balkans & Adriatic)", "base": "https://www.chasingthedonkey.com", "tier": "regional", "regions": ["hr", "ba", "rs", "me", "si", "mk", "al"]},
    {"id": "my_albanian_food", "name": "My Albanian Food (Albania & Kosovo)", "base": "https://www.myalbanianfood.com", "tier": "regional", "regions": ["al", "xk", "mk", "me"]},
    {"id": "az_cookbook", "name": "AZ Cookbook (Azerbaijan, Caucasus & Central Asia)", "base": "https://azcookbook.com", "tier": "regional", "regions": ["az", "ge", "am", "uz", "kz", "kg", "tm", "tj", "ru_caucasus_black_sea"]},
    {"id": "georgian_recipes", "name": "Georgian Recipes (Georgia & Caucasus)", "base": "https://georgianrecipes.net", "tier": "regional", "regions": ["ge", "am", "az", "ru_caucasus_black_sea"]},
    {"id": "the_armenian_kitchen", "name": "The Armenian Kitchen (Armenia & Caucasus)", "base": "https://thearmeniankitchen.com", "tier": "regional", "regions": ["am", "ge", "az"]},
    {"id": "arctic_grub", "name": "Arctic Grub (Norway, Arctic, Sámi & Far North)", "base": "https://www.arcticgrub.com", "tier": "regional", "regions": ["no", "is", "gl", "fo", "se", "fi"]},
    {"id": "true_north_kitchen", "name": "True North Kitchen (Nordic, Iceland, Baltic)", "base": "https://truenorthkitchen.com", "tier": "regional", "regions": ["se", "no", "dk", "fi", "is", "gl", "fo"]},
    {"id": "iceland_food_centre", "name": "Iceland Food Centre (Iceland & North Atlantic)", "base": "https://icelandfoodcentre.com", "tier": "regional", "regions": ["is", "fo", "gl"]},
    {"id": "nami_nami", "name": "Nami-Nami (Estonia, Latvia, Lithuania, Nordic)", "base": "https://nami-nami.blogspot.com", "tier": "regional", "regions": ["ee", "lv", "lt", "fi", "se"]},
    {"id": "the_spruce_eats", "name": "The Spruce Eats (Global Regional)", "base": "https://www.thespruceeats.com", "tier": "encyclopedic", "regions": ["ALL_195"]},
    {"id": "slovak_cooking", "name": "Slovak Cooking (Slovakia & Czechia)", "base": "https://www.slovakcooking.com", "tier": "regional", "regions": ["sk", "cz", "hu", "pl"]},
    {"id": "cook_like_czechs", "name": "Cook Like Czechs (Czechia, Slovakia, Austria)", "base": "https://www.cooklikeczechs.com", "tier": "regional", "regions": ["cz", "sk", "at"]},
    {"id": "lil_vienna", "name": "LilVienna (Austria & Central Europe)", "base": "https://www.lilvienna.com", "tier": "regional", "regions": ["at", "de", "ch", "hu", "cz", "si"]},
    {"id": "apron_and_whisk", "name": "Apron & Whisk (Malta & Mediterranean)", "base": "https://apronandwhisk.com", "tier": "regional", "regions": ["mt", "cy", "it", "gr"]},

    # --- TIER 4: AUSTRALIA, NEW ZEALAND & PACIFIC ISLANDS ---
    {"id": "sbs_food_au", "name": "SBS Food Australia (Australia, Pacific & World Authentic)", "base": "https://www.sbs.com.au/food", "tier": "encyclopedic", "regions": ["au", "au_sydney_nsw", "au_melbourne_vic", "au_queensland", "au_tasmania_outback", "nz", "fj", "ws", "pg", "to", "pf", "ALL_195"]},
    {"id": "edmonds_nz", "name": "Edmonds Cooking (Classic New Zealand)", "base": "https://edmondscooking.co.nz", "tier": "regional", "regions": ["nz"]},
    {"id": "chelsea_nz", "name": "Chelsea Sugar NZ (New Zealand Classics)", "base": "https://www.chelsea.co.nz", "tier": "regional", "regions": ["nz"]},
    {"id": "vjcooks_nz", "name": "VJ Cooks (New Zealand)", "base": "https://vjcooks.com", "tier": "regional", "regions": ["nz", "au"]},
    {"id": "onolicious_hawaii", "name": "Onolicious Hawaii (Hawaii & Polynesia)", "base": "https://onolicioushawaii.com", "tier": "regional", "regions": ["hawaiian_pacific", "ws", "to", "pf", "ck", "fj"]},
    {"id": "keeping_it_relle", "name": "Keeping It Relle (Hawaii & Pacific)", "base": "https://keepingitrelle.com", "tier": "regional", "regions": ["hawaiian_pacific", "ws", "to", "gu"]},
    {"id": "annies_chamorro_kitchen", "name": "Annie's Chamorro Kitchen (Guam & Micronesia)", "base": "https://www.annieschamorrokitchen.com", "tier": "regional", "regions": ["gu", "ph", "ws", "fj"]},
    {"id": "that_fiji_taste", "name": "That Fiji Taste (Fiji & South Pacific)", "base": "https://thatfijitaste.com", "tier": "regional", "regions": ["fj", "ws", "to", "vu", "pg"]},
    {"id": "wandercooks_au", "name": "Wander Cooks (Australia, Adelaide/SA & Asia-Pacific)", "base": "https://www.wandercooks.com", "tier": "regional", "regions": ["au", "au_tasmania_outback", "au_sydney_nsw", "au_melbourne_vic", "nz"]},

    # --- TIER 5: AMERICAS, CARIBBEAN, GUIANAS, URUGUAY, PARAGUAY, BOLIVIA, CHILE, CANADA ---
    {"id": "jehan_can_cook", "name": "Jehan Can Cook (Guyana, Suriname & Caribbean)", "base": "https://www.jehancancook.com", "tier": "regional", "regions": ["gy", "sr", "tt", "bb", "jm", "bs"]},
    {"id": "alicas_pepperpot", "name": "Alica's Pepperpot (Guyana, Suriname, Trinidad & Caribbean)", "base": "https://www.alicaspepperpot.com", "tier": "regional", "regions": ["gy", "sr", "tt", "bb", "jm"]},
    {"id": "metemgee", "name": "Metemgee (Guyana & Caribbean)", "base": "https://metemgee.com", "tier": "regional", "regions": ["gy", "sr", "tt", "bb"]},
    {"id": "caribbean_pot", "name": "CaribbeanPot (Trinidad, Barbados, Bahamas, Lesser Antilles, Guyana, Jamaica)", "base": "https://caribbeanpot.com", "tier": "regional", "regions": ["tt", "bb", "bs", "jm", "gy", "ht", "do", "cu", "pr", "bz"]},
    {"id": "dominican_cooking", "name": "Dominican Cooking (Dominican Republic)", "base": "https://www.dominicancooking.com", "tier": "regional", "regions": ["do", "pr", "cu", "ht"]},
    {"id": "savory_thoughts", "name": "Savory Thoughts (Haiti & Caribbean)", "base": "https://www.savorythoughts.com", "tier": "regional", "regions": ["ht", "do", "jm", "tt"]},
    {"id": "chipa_by_the_dozen", "name": "Chipa by the Dozen (Paraguay, Uruguay, Bolivia, Argentina, Chile)", "base": "https://chipabythedozen.com", "tier": "regional", "regions": ["py", "uy", "bo", "ar", "cl", "ar_patagonia_andean", "ar_buenos_aires"]},
    {"id": "chilean_food_and_garden", "name": "Chilean Food & Garden (Chile & Patagonia)", "base": "https://www.chileanfoodandgarden.com", "tier": "regional", "regions": ["cl", "ar_patagonia_andean", "uy", "bo"]},
    {"id": "brazilian_kitchen_abroad", "name": "Brazilian Kitchen Abroad (São Paulo, Minas, Bahia, Amazon, Gaucho)", "base": "https://braziliankitchenabroad.com", "tier": "regional", "regions": ["br_sao_paulo", "br_rio_minas", "br_bahia", "br_gaucho_south", "br_amazon_para"]},
    {"id": "olivias_cuisine", "name": "Olivia's Cuisine (Brazil Regional)", "base": "https://www.oliviascuisine.com", "tier": "regional", "regions": ["br_sao_paulo", "br_rio_minas", "br_bahia", "br_gaucho_south", "br_amazon_para"]},
    {"id": "rock_recipes_ca", "name": "Rock Recipes (Newfoundland, Maritimes & Canada)", "base": "https://www.rockrecipes.com", "tier": "regional", "regions": ["ca_maritimes", "ca_ontario", "ca_quebec", "ca_prairies", "ca_bc_vancouver"]},
    {"id": "seasons_and_suppers_ca", "name": "Seasons and Suppers (Ontario, Quebec, Prairies, BC, Maritimes)", "base": "https://www.seasonsandsuppers.ca", "tier": "regional", "regions": ["ca_ontario", "ca_quebec", "ca_maritimes", "ca_prairies", "ca_bc_vancouver"]},
    {"id": "amigofoods_latam", "name": "Belize / Central America (Growing Up Bilingual)", "base": "https://growingupbilingual.com", "tier": "regional", "regions": ["gt", "sv", "hn", "bz", "cr", "pa", "ni", "mx"]},
    {"id": "muy_delish", "name": "Muy Delish (Central America & Mexico)", "base": "https://www.muydelish.com", "tier": "regional", "regions": ["sv", "gt", "hn", "cr", "pa", "mx"]},

    # --- TIER 6: HIMALAYA, TIBET, BHUTAN, SEA RARE, MIDDLE EAST GULF ---
    {"id": "yowangdu_tibet", "name": "YoWangdu (Tibet & Himalayan)", "base": "https://www.yowangdu.com", "tier": "regional", "regions": ["tibet", "bt", "np", "cn"]},
    {"id": "saengs_kitchen", "name": "Saeng's Kitchen (Laos & Isan)", "base": "https://saengskitchen.com", "tier": "regional", "regions": ["la", "isan_thai", "kh"]},
    {"id": "the_matbakh", "name": "The Matbakh (Kuwait, Bahrain, Qatar, Oman, Yemen, Saudi, UAE)", "base": "https://thematbakh.com", "tier": "regional", "regions": ["kw", "bh", "qa", "om", "ye", "sa", "ae", "iq", "ps", "jo"]},
    {"id": "cardamom_and_tea", "name": "Cardamom and Tea (Iraq, Levant, Persian Gulf)", "base": "https://cardamomandtea.com", "tier": "regional", "regions": ["iq", "kw", "bh", "qa", "lb", "sy", "ir"]},
    {"id": "fufus_kitchen", "name": "Fufu's Kitchen (Palestine, Jordan, Gulf, Egypt)", "base": "https://www.fufuskitchen.com", "tier": "regional", "regions": ["ps", "jo", "lb", "sy", "eg", "sa", "kw", "qa", "bh", "ye"]},
    {"id": "heidi_swanson_bhutan", "name": "Druk Asia / Bhutan Recipes (Taste of Bhutan)", "base": "https://www.drukasia.com", "tier": "regional", "regions": ["bt"]},
    {"id": "hsaba_myanmar", "name": "Hsaba (Myanmar / Burmese)", "base": "https://hsaba.com", "tier": "regional", "regions": ["mm"]},
    {"id": "grantourismo_kh", "name": "Khmer / Cambodian (Khatiya Korner)", "base": "https://www.khatiyakorner.com", "tier": "regional", "regions": ["kh", "la", "vn"]},
]


def fetch_url(url: str, max_bytes: int = 120_000) -> Tuple[int, str, str]:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,application/xml,application/json;q=0.9,*/*;q=0.8"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            code = getattr(resp, "status", 200)
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read(max_bytes)
            return code, ctype, raw.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, "", ""
    except Exception:
        return 0, "", ""


def extract_locs(xml_text: str, limit: int = 25) -> List[str]:
    locs = re.findall(r"<loc>\s*(https?://[^<\s]+)\s*</loc>", xml_text)
    return locs[:limit]


def has_recipe_jsonld(html: str) -> bool:
    for m in re.finditer(r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', html, re.S | re.I):
        blk = m.group(1)
        if re.search(r'"@type"\s*:\s*(?:"Recipe"|\[[^\]]*"Recipe")', blk):
            return True
    return False


def has_clean_recipe_html(html: str) -> bool:
    low = html.lower()
    return ("wprm-recipe" in low) or ("tasty-recipes" in low) or ("recipe-ingredients" in low) or ("itemprop=\"recipeingredient\"" in low) or ("class=\"ingredients" in low)


def probe_site(site: Dict) -> Dict:
    base = site["base"].rstrip("/")
    res = {
        **site,
        "httpStatus": 0,
        "sitemapIndex": None,
        "verifiedPostSitemap": None,
        "sampleRecipeUrl": None,
        "hasJsonLd": False,
        "hasCleanHtml": False,
        "verified": False,
    }
    # Try common sitemap paths
    sitemap_candidates = [
        f"{base}/sitemap_index.xml",
        f"{base}/wp-sitemap.xml",
        f"{base}/sitemap.xml",
        f"{base}/post-sitemap.xml",
        f"{base}/post-sitemap1.xml",
    ]
    post_sm = None
    sm_idx = None
    sample_urls: List[str] = []

    for sm_url in sitemap_candidates:
        code, _, body = fetch_url(sm_url, max_bytes=160_000)
        if code == 200 and "<loc>" in body:
            sm_idx = sm_url
            locs = extract_locs(body, limit=40)
            if any(u.endswith(".xml") for u in locs[:10]):
                # It's a sitemap index -> pick best post/recipe sitemap
                picked = None
                for u in locs:
                    ul = u.lower()
                    if any(k in ul for k in ("post-sitemap", "recipe-sitemap", "posts-post", "recipe", "sitemap1", "sitemap-1")):
                        picked = u
                        break
                if not picked:
                    picked = next((u for u in locs if u.endswith(".xml")), None)
                if picked:
                    c2, _, b2 = fetch_url(picked, max_bytes=160_000)
                    if c2 == 200 and "<loc>" in b2:
                        post_sm = picked
                        sample_urls = extract_locs(b2, limit=30)
            else:
                post_sm = sm_url
                sample_urls = locs
            break

    # Pick 2-3 likely recipe URLs from sitemap (skip homepage/about/contact/category/privacy)
    skip_pat = re.compile(r"/(about|contact|privacy|terms|disclaimer|shop|store|cart|author|tag|category|page|wp-content|feed)/?$|\.(jpg|png|pdf|webp)$", re.I)
    recipe_cands = [u for u in sample_urls if u.rstrip("/") != base and not skip_pat.search(u)]
    # Prefer URLs mentioning recipe/dish or deeper slugs
    recipe_cands.sort(key=lambda u: (0 if any(k in u.lower() for k in ("recipe", "soup", "stew", "chicken", "rice", "bread", "cake", "curry", "beef", "fish", "lamb", "pork")) else 1, -len(u)))

    checked = 0
    for rurl in recipe_cands[:4]:
        c3, _, h3 = fetch_url(rurl, max_bytes=220_000)
        if c3 == 200:
            checked += 1
            jld = has_recipe_jsonld(h3)
            chtml = has_clean_recipe_html(h3)
            if jld or chtml:
                res["httpStatus"] = 200
                res["sitemapIndex"] = sm_idx
                res["verifiedPostSitemap"] = post_sm
                res["sampleRecipeUrl"] = rurl
                res["hasJsonLd"] = jld
                res["hasCleanHtml"] = chtml
                res["verified"] = True
                return res

    # Fallback: check homepage directly if no sitemap
    if not res["verified"]:
        c0, _, h0 = fetch_url(base, max_bytes=120_000)
        res["httpStatus"] = c0
        if sm_idx:
            res["sitemapIndex"] = sm_idx
            res["verifiedPostSitemap"] = post_sm
    return res


def check_wikibooks_categories(cats: List[str]) -> List[Dict]:
    out = []
    # Batch check via MediaWiki API
    for cat in cats:
        q = urllib.parse.quote(cat)
        url = f"https://en.wikibooks.org/w/api.php?action=query&list=categorymembers&cmtitle={q}&cmlimit=50&format=json"
        code, _, body = fetch_url(url, max_bytes=80_000)
        if code == 200:
            try:
                data = json.loads(body)
                members = data.get("query", {}).get("categorymembers", [])
                recipes = [m["title"] for m in members if m.get("title", "").startswith("Cookbook:")]
                if len(recipes) >= 1:
                    out.append({"category": cat, "countSample": len(recipes), "sample": recipes[:3]})
            except Exception:
                pass
    return out


def check_hf_datasets(urls: List[Dict]) -> List[Dict]:
    out = []
    for item in urls:
        req = urllib.request.Request(item["url"], method="HEAD", headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                code = getattr(resp, "status", 200)
                if code in (200, 302):
                    out.append({**item, "httpStatus": code, "verified": True})
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 307):
                out.append({**item, "httpStatus": e.code, "verified": True})
            else:
                out.append({**item, "httpStatus": e.code, "verified": False})
        except Exception:
            out.append({**item, "httpStatus": 0, "verified": False})
    return out


def main() -> None:
    print(f"Probing {len(CANDIDATE_SITES)} candidate global/regional recipe sites concurrently ...")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        for r in ex.map(probe_site, CANDIDATE_SITES):
            results.append(r)

    verified = [r for r in results if r["verified"]]
    failed = [r for r in results if not r["verified"]]
    print(f"\nVERIFIED SITES: {len(verified)} / {len(results)}")
    for r in verified:
        fmt = "JSON-LD" if r["hasJsonLd"] else "CleanHTML"
        print(f"  [OK {fmt:9s}] {r['id']:28s} | sm={r['verifiedPostSitemap']} | ex={r['sampleRecipeUrl'][:75]}")
    print(f"\nSKIPPED/FAILED SITES: {len(failed)}")
    for r in failed:
        print(f"  [SKIP {r['httpStatus']:3d}] {r['id']:28s} | sm={r['sitemapIndex']}")

    # Probe Wikibooks rare-country categories
    wb_cats = [
        "Category:Greenlandic recipes", "Category:Icelandic recipes", "Category:Faroese recipes",
        "Category:Mongolian recipes", "Category:Kazakh recipes", "Category:Uzbek recipes",
        "Category:Kyrgyz recipes", "Category:Tajik recipes", "Category:Turkmen recipes",
        "Category:Bhutanese recipes", "Category:Tibetan recipes", "Category:Nepalese recipes",
        "Category:Burmese recipes", "Category:Cambodian recipes", "Category:Laotian recipes",
        "Category:Papua New Guinean recipes", "Category:Fijian recipes", "Category:Samoan recipes",
        "Category:Polynesian recipes", "Category:Pacific Island recipes", "Category:Australian recipes",
        "Category:New Zealand recipes", "Category:Canadian recipes", "Category:Russian recipes",
        "Category:Siberian recipes", "Category:Belarusian recipes", "Category:Latvian recipes",
        "Category:Lithuanian recipes", "Category:Estonian recipes", "Category:Slovak recipes",
        "Category:Slovenian recipes", "Category:Bosnian recipes", "Category:Serbian recipes",
        "Category:Croatian recipes", "Category:Albanian recipes", "Category:Moldovan recipes",
        "Category:Maltese recipes", "Category:Romanian recipes", "Category:Austrian recipes",
        "Category:African recipes", "Category:West African recipes", "Category:East African recipes",
        "Category:South African recipes", "Category:Southern African recipes", "Category:North African recipes",
        "Category:Nigerian recipes", "Category:Ghanaian recipes", "Category:Senegalese recipes",
        "Category:Kenyan recipes", "Category:Ethiopian recipes", "Category:Eritrean recipes",
        "Category:Somali recipes", "Category:Sudanese recipes", "Category:Libyan recipes",
        "Category:Tunisian recipes", "Category:Algerian recipes", "Category:Egyptian recipes",
        "Category:Ugandan recipes", "Category:Tanzanian recipes", "Category:Zimbabwean recipes",
        "Category:Namibian recipes", "Category:Cameroonian recipes", "Category:Congolese recipes",
        "Category:Angolan recipes", "Category:Mozambican recipes", "Category:Malagasy recipes",
        "Category:Mauritian recipes", "Category:Ivorian recipes", "Category:Malian recipes",
        "Category:Uruguayan recipes", "Category:Paraguayan recipes", "Category:Bolivian recipes",
        "Category:Chilean recipes", "Category:Guyanese recipes", "Category:Surinamese recipes",
        "Category:Belizean recipes", "Category:Haitian recipes", "Category:Dominican recipes",
        "Category:Panamanian recipes", "Category:Salvadoran recipes", "Category:Honduran recipes",
        "Category:Barbadian recipes", "Category:Bahamian recipes", "Category:Trinidadian recipes",
        "Category:Caribbean recipes", "Category:Brazilian recipes", "Category:Argentine recipes",
        "Category:Iraqi recipes", "Category:Yemeni recipes", "Category:Omani recipes",
        "Category:Kuwaiti recipes", "Category:Palestinian recipes", "Category:Armenian recipes",
        "Category:Azerbaijani recipes", "Category:Georgian recipes",
    ]
    print(f"\nProbing {len(wb_cats)} Wikibooks Cookbook MediaWiki categories ...")
    wb_ok = check_wikibooks_categories(wb_cats)
    print(f"VERIFIED WIKIBOOKS CATEGORIES: {len(wb_ok)} / {len(wb_cats)}")
    for w in wb_ok[:20]:
        print(f"  [WB {w['countSample']:2d}] {w['category']:36s} e.g. {w['sample'][:2]}")

    # Verify HuggingFace multilingual datasets
    hf_cands = [
        {"id": "wikibooks_cookbook_parsed", "url": "https://huggingface.co/datasets/gossminn/wikibooks-cookbook/resolve/main/recipes_parsed.mini.json", "coverage": "Global country-tagged Wikibooks recipes (3,895 parsed)"},
        {"id": "brazilian_remy_receitas", "url": "https://huggingface.co/datasets/davileal0702/remy-receitas/resolve/main/receitas_remy.parquet", "coverage": "Brazilian Portuguese 84.8k (São Paulo, Minas, Bahia, Amazon, Gaucho, Portugal)"},
        {"id": "russian_povarenok_10k", "url": "https://huggingface.co/datasets/dim/povarenok_10k/resolve/main/data/train-00000-of-00001-d556c1a92c3b2e70.parquet", "coverage": "Russian Cyrillic 10k (Siberia, Tatarstan, Moscow, St. Petersburg, Caucasus, Central Asia, Belarus, Ukraine)"},
        {"id": "spanish_abuela", "url": "https://huggingface.co/datasets/somosnlp/RecetasDeLaAbuela/resolve/main/main.csv", "coverage": "Pais-tagged Spanish 20.2k (Uruguay, Paraguay, Bolivia, Chile, Argentina, Peru, Colombia, Venezuela, Central America, Caribbean, Spain)"},
        {"id": "world_cuisines_vqa", "url": "https://huggingface.co/datasets/worldcuisines/food-kb/resolve/main/README.md", "coverage": "WorldCuisines global multilingual dish knowledge base across 100+ countries"},
        {"id": "marmiton_french", "url": "https://huggingface.co/datasets/marmiton/recipes/resolve/main/README.md", "coverage": "French & Francophone (France, Quebec, Belgium, Switzerland, Maghreb, West Africa)"},
    ]
    hf_res = check_hf_datasets(hf_cands)
    print("\nHF DATASETS:")
    for h in hf_res:
        print(f"  [{h['httpStatus']}] {h['id']:28s} verified={h['verified']}")

    out_path = Path(__file__).resolve().parent / "verify_sources_v7_results.json"
    out_path.write_text(json.dumps({"sites": verified, "failed": failed, "wikibooks": wb_ok, "hf": hf_res}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved probe results to {out_path}")


if __name__ == "__main__":
    main()
