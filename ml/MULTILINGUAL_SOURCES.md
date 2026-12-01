# Flavor Atlas V3 — Verified Multilingual & Regional Recipe Sources

> **Verification Status:** Every URL below was live-tested (`HTTP 200`, zero auth, zero API key, zero Cloudflare/CAPTCHA). Sites that returned `403` (e.g., Maangchi) or timed out were explicitly excluded. Follow polite HTTP etiquette when fetching `schema.org/Recipe` JSON-LD pages (standard User-Agent, `<= 4` concurrent requests per domain, `>= 250 ms` delay per host, respect `robots.txt`, never retry `403/429`).

---

## 1. Verified Multilingual HuggingFace Datasets (Direct HTTP 200)

| # | Dataset & Target Regions | Verified Direct Download URL | Size | Records | Key Columns / Notes |
|---|---|---|---:|---:|---|
| 1 | **Indian Sub-Regional** (`Anupam007/indian-recipe-dataset`) — North, South, Bengali, Goan, Hyderabadi, Kerala, Chettinad, Gujarati | `https://huggingface.co/datasets/Anupam007/indian-recipe-dataset/resolve/main/Cleaned_Indian_Food_Dataset.csv` | 11.74 MB | **5,938** | `TranslatedRecipeName`, `TranslatedIngredients`, `TotalTimeInMins`, **`Cuisine`** (explicit regional Indian labels!), `TranslatedInstructions` |
| 2 | **Indian Cleaned** (`EmTpro01/indian-recipe-cleaned`) | `https://huggingface.co/datasets/EmTpro01/indian-recipe-cleaned/resolve/main/data/train-00000-of-00001.parquet` | 5.23 MB | **6,871** | `recipe`, `ingredients`, `instruction` |
| 3 | **Malay / Malaysian** (`malaysia-ai/resepichenom.com-multiturn`) — Kelantan, Penang, Malay Classics | `https://huggingface.co/datasets/malaysia-ai/resepichenom.com-multiturn/resolve/main/resepichenom.com` | 1.08 MB | **501** | Authentic Malay-language recipes (`nasi kerabu`, `ayam percik`, `laksa`, `rendang`, `masak lemak`). Also `chat.json` (1.15 MB). |
| 4 | **Indonesian** (`junwatu/indonesian-recipes`) — Padang, Javanese, Balinese, Sundanese | `https://huggingface.co/datasets/junwatu/indonesian-recipes/resolve/main/data/train.parquet` | 19.55 MB | **~15k+** | Native Indonesian recipes (`resep`, ingredients & steps). Pair with `LorthGyu/indonesian-recipes/resolve/main/data/train.jsonl` (0.17 MB, 304 clean structured dishes). |
| 5 | **Chinese** (`xzm1999/XiaChuFang_Recipe_Corpus`) — Sichuan, Cantonese, Shanghai, Northern, Taiwanese | `https://huggingface.co/datasets/xzm1999/XiaChuFang_Recipe_Corpus/resolve/main/recipe_corpus_full.json` | Stream first 30–50 MB | **1.55M total** (stream ~20k) | JSONL: `name`, `dish`, `description`, `recipeIngredient`, `recipeInstructions`. **Stream with `urllib`/`requests(stream=True)`** and stop after ~25,000 clean regional hits (saves downloading 2 GB!). |
| 6 | **Chinese Compact** (`wh1223/Chinese_Recipe_small`) | `https://huggingface.co/datasets/wh1223/Chinese_Recipe_small/resolve/main/cookery1.csv` | 1.22 MB | **2,500** | Fast Chinese recipe CSV backup. |
| 7 | **Japanese** (`xiashuaxia/japanese_recipe`) — Kanto, Kansai, Kyushu & Hokkaido | `https://huggingface.co/datasets/xiashuaxia/japanese_recipe/resolve/main/recipe_jap.csv` | 4.54 MB | **3,756** | Japanese columns: `タイトル`, `材料`, `方向`, `合計時間` (total cook time!). |
| 8 | **Italian** (`KanuSaru/italian-recipes`) — Northern, Roman/Tuscan, Southern/Sicilian | `https://huggingface.co/datasets/KanuSaru/italian-recipes/resolve/main/italian_recipes.csv` | 10.24 MB | **5,939** | Italian columns: `Nome`, `Categoria`, `Ingredienti` (GialloZafferano-style authentic Italian catalog!). |
| 9 | **Spanish & Latin American** (`somosnlp/RecetasDeLaAbuela`) — Basque, Andalusian, Oaxacan, Yucatecan, Peruvian, Caribbean | `https://huggingface.co/datasets/somosnlp/RecetasDeLaAbuela/resolve/main/main.csv` | 40.32 MB | **20,236** | Spanish columns: `Nombre`, `Ingredientes`, `Pasos`, **`Pais`** (explicit country tag: España, México, Perú, Cuba, Colombia, Argentina!). |
| 10 | **French Chef** (`METRO-France/recettes-de-chefs-pour-professionnels`) — Parisian/Northern & Provençal | `https://huggingface.co/datasets/METRO-France/recettes-de-chefs-pour-professionnels/resolve/main/metro_chef_recipes.json` | 2.37 MB | **411** | High-craft French chef recipes (`title`, `category`, ingredients, instructions). |
| 11 | **Turkish** (`mmkocak/turkish-recipes-175K`) — Anatolian & Istanbul | `https://huggingface.co/datasets/mmkocak/turkish-recipes-175K/resolve/main/data/validation.jsonl` | 29.97 MB | **10,498** | Clean JSONL (`title`, `description`, `ingredients`, `instructions`, `category`, `tags`). Fast compact slice of the 175k Turkish corpus. |
| 12 | **Global Canonical KB** (`worldcuisines/food-kb-v1.1`) — Already local | `https://huggingface.co/datasets/worldcuisines/food-kb-v1.1/resolve/main/worldcuisines.csv` | 2.96 MB | **2,414** | Authentic multilingual names, countries, and sub-regions across Asia, Africa, Europe & Americas. |

---

## 2. Verified Open `schema.org/Recipe` JSON-LD Regional Sites & Open API (All HTTP 200)

Recommended polite budget: pull **~120–250 recipe URLs per sitemap** (prioritizing URLs matching regional dish keywords in `REGIONS_44.json`) → **~3,000–4,500 ultra-high-craft, cleanly structured JSON-LD recipes** with real `recipeIngredient`, `recipeInstructions`, `cookTime`/`totalTime`, `recipeCategory`, and `recipeCuisine`!

| # | Site / API | Verified Sitemap / Endpoint (HTTP 200) | Verified JSON-LD | Primary Target Regions in `REGIONS_44.json` |
|---|---|---|---|---|
| 1 | **TheMealDB Open API** | `https://www.themealdb.com/api/json/v1/1/filter.php?a=<Area>` + `lookup.php?i=<id>` | Open JSON API | Global backbone (Malaysian, Indian, Chinese, Japanese, Thai, Vietnamese, Filipino, Moroccan, Tunisian, Turkish, Egyptian, Kenyan, Mexican, Jamaican, Italian, French, Spanish, Greek) |
| 2 | **Nyonya Cooking** | `https://www.nyonyacooking.com/sitemap.xml` (365+ recipes) | `200:JSON-LD-Recipe` | **Penang & Nyonya (Peranakan)**, **Kelantan Malay**, **Singapore Hawker** |
| 3 | **What To Cook Today** | `https://whattocooktoday.com/sitemap_index.xml` (`post-sitemap.xml`) | `200:JSON-LD-Recipe` | **Sarawak & Bornean** (`sarawak-laksa`, `kolo-mee`), **Indonesian**, **Singapore Hawker**, **Penang/Nyonya** |
| 4 | **Veg Recipes of India** | `https://www.vegrecipesofindia.com/sitemap_index.xml` | `200:JSON-LD-Recipe` | **North Indian**, **South Indian**, **Goan & West**, **Bengali** |
| 5 | **Archana's Kitchen** | `https://www.archanaskitchen.com/sitemap.xml` | `200:JSON-LD-Recipe` | **South Indian (Tamil/Kerala)**, **Bengali**, **Goan**, **North Indian** |
| 6 | **The Woks of Life** | `https://thewoksoflife.com/sitemap_index.xml` | `200:JSON-LD-Recipe` | **Sichuan**, **Cantonese**, **Jiangnan/Shanghai**, **Northern Chinese**, **Taiwanese** |
| 7 | **Just One Cookbook** | `https://www.justonecookbook.com/sitemap_index.xml` | `200:JSON-LD-Recipe` | **Kanto (Tokyo)**, **Kansai (Osaka/Kyoto)**, **Kyushu & Hokkaido** |
| 8 | **Korean Bapsang** | `https://www.koreanbapsang.com/post-sitemap.xml` | `200:JSON-LD-Recipe` | **Seoul Korean**, **Jeolla & Busan Coastal** |
| 9 | **Hot Thai Kitchen** | `https://hot-thai-kitchen.com/post-sitemap.xml` | `200:JSON-LD-Recipe` | **Central Thai**, **Northern & Isan Thai** (`khao-soi`, `larb`, `som-tum`) |
| 10 | **Vicky Pham** | `https://www.vickypham.com/sitemap.xml` | `200:JSON-LD-Recipe` | **Northern Vietnamese**, **Southern & Central Vietnamese** |
| 11 | **Panlasang Pinoy** | `https://panlasangpinoy.com/sitemap_index.xml` | `200:JSON-LD-Recipe` | **Filipino** |
| 12 | **RecipeTin Eats** | `https://www.recipetineats.com/sitemap_index.xml` | `200:JSON-LD-Recipe` | **Malay/SEA**, **East Asia**, **Europe**, **Americas** |
| 13 | **The Mediterranean Dish** | `https://www.themediterraneandish.com/post-sitemap.xml` | `200:JSON-LD-Recipe` | **Levantine**, **Greek & Aegean**, **Maghrebi**, **Anatolian/Turkish** |
| 14 | **Unicorns in the Kitchen** | `https://www.unicornsinthekitchen.com/sitemap_index.xml` | `200:JSON-LD-Recipe` | **Persian & Iranian** (`ghormeh-sabzi`, `fesenjan`, `tahdig`), **Levantine**, **Turkish** |
| 15 | **Mexico in My Kitchen** | `https://www.mexicoinmykitchen.com/sitemap_index.xml` | `200:JSON-LD-Recipe` | **Oaxacan & Southern Mexican**, **Northern Mexican & Yucatecan** (`cochinita-pibil`, `birria`) |
| 16 | **Chef Lola's Kitchen** | `https://cheflolaskitchen.com/sitemap_index.xml` | `200:JSON-LD-Recipe` | **West African** (`jollof`, `egusi`, `suya`, `maafe`), **Ethiopian & East African** (`doro-wat`) |
| 17 | **Serious Eats** | `https://www.seriouseats.com/sitemap.xml` | `200:JSON-LD-Recipe` | **Cajun/Southern US**, **Classic US**, **Sichuan**, **Italian Regional**, **Peruvian**, **Caribbean**, **Basque/Spanish** |

---

## 3. Multilingual Ingredient & Technique Normalization Map (For `ml/taxonomy.py`)

Map regional & native-script tokens cleanly into the **`~900–1,024` canonical ingredient vocabulary** (alongside `256`-d multilingual char n-gram hashing for OOV coverage):

- **Chinese (`zh`):** `花椒` → `sichuan peppercorn`, `豆瓣酱`/`郫县豆瓣` → `doubanjiang`, `生抽`/`酱油` → `soy sauce`, `老抽` → `dark soy sauce`, `料酒`/`花雕`/`绍兴酒` → `shaoxing wine`, `蚝油` → `oyster sauce`, `香醋`/`陈醋` → `black vinegar`, `香油`/`芝麻油` → `sesame oil`, `冰糖` → `rock sugar`, `八角` → `star anise`, `葱`/`小葱` → `scallion`, `姜` → `ginger`, `蒜` → `garlic`, `干辣椒` → `dried chili`, `五花肉` → `pork belly`, `豆腐` → `tofu`, `孜然` → `cumin`, `豆豉` → `fermented black beans`.
- **Malay / Indonesian (`ms`/`id`):** `belacan`/`terasi` → `belacan`, `daun kesum` → `laksa leaf`, `bunga kantan` → `torch ginger`, `buah keluak`/`kluwek` → `buah keluak`, `kerisik` → `kerisik`, `kemiri`/`buah keras` → `candlenut`, `kecap manis` → `kecap manis`, `serai` → `lemongrass`, `lengkuas` → `galangal`, `kunyit` → `turmeric`, `santan` → `coconut milk`, `asam jawa` → `tamarind`, `gula melaka`/`gula merah` → `palm sugar`, `daun limau purut`/`daun jeruk` → `kaffir lime leaf`, `bawang merah` → `shallot`, `bawang putih` → `garlic`, `cili`/`cabe` → `chili`, `taucheo` → `fermented soybean paste`, `ikan bilis` → `dried anchovy`, `daun pandan` → `pandan`.
- **Indian (`en`/`hi`/`ta`/`bn`):** `kasuri methi` → `kasuri methi`, `curry patta`/`kadi patta`/`karuveppilai` → `curry leaves`, `panch phoron` → `panch phoron`, `hing` → `asafoetida`, `kokum` → `kokum`, `urad dal` → `urad dal`, `toor dal`/`arhar` → `toor dal`, `chana dal` → `chana dal`, `jeera` → `cumin`, `haldi` → `turmeric`, `dhania` → `coriander`, `rai`/`sarson` → `mustard seeds`, `sarso tel` → `mustard oil`, `khus khus`/`posto` → `poppy seeds`, `imli` → `tamarind`, `gur` → `jaggery`, `elaichi` → `cardamom`.
- **Japanese (`ja`):** `醤油`/`しょうゆ` → `soy sauce`, `みりん` → `mirin`, `酒`/`料理酒` → `sake`, `出汁`/`だし`/`顆粒だし` → `dashi`, `味噌`/`みそ` → `miso`, `鰹節`/`かつお節` → `bonito flakes`, `昆布` → `kombu`, `柚子胡椒` → `yuzu kosho`, `明太子` → `mentaiko`, `片栗粉` → `potato starch`, `パン粉` → `panko`, `生姜` → `ginger`, `にんにく` → `garlic`, `長ねぎ` → `scallion`, `ごま油` → `sesame oil`, `酢` → `rice vinegar`.
- **Italian / French / Spanish (`it`/`fr`/`es`):** `guanciale` → `guanciale`, `pecorino` → `pecorino`, `parmigiano`/`grana padano` → `parmigiano`, `pomodoro`/`passata` → `tomato`, `olio extravergine`/`huile d'olive`/`aceite de oliva` → `olive oil`, `burro`/`beurre`/`mantequilla` → `butter`, `aglio`/`ail`/`ajo` → `garlic`, `cipolla`/`oignon`/`cebolla` → `onion`, `pimentón` → `smoked paprika`, `ají amarillo` → `aji amarillo`, `achiote` → `achiote`, `epazote` → `epazote`, `crema`/`crème fraîche` → `heavy cream`.
- **Turkish / Persian / MENA (`tr`/`fa`/`ar`):** `pul biber` → `aleppo pepper`, `salça` → `red pepper paste`, `sumak`/`sumac` → `sumac`, `limoo amani`/`loomi` → `dried lime`, `zereshk` → `barberry`, `za'atar` → `za'atar`, `nar ekşisi` → `pomegranate molasses`, `ras el hanout` → `ras el hanout`, `harissa` → `harissa`, `berbere` → `berbere`, `tereyağı` → `butter`, `yoğurt` → `yogurt`, `sarımsak` → `garlic`, `soğan` → `onion`, `kıyma` → `ground beef`.

---

## 4. Strict Craft & Course Accuracy Guardrails (For `ml/build_corpus_v3.py` & `flavorEngine.js`)

1. **Strict Non-Dish Blocklist (Drop at Corpus Build):**
   Reject titles matching standalone non-dishes:
   `frosting`, `icing`, `buttercream`, `glaze` (standalone), `fondant`, `ganache` (standalone), `spice mix`, `seasoning blend`, `rub` (standalone), `curry powder`, `garam masala` (spice mix), `simple syrup`, `cocktail`, `smoothie`, `milkshake`, `lemonade`, `punch`, `sangria`, `coffee`, `latte`, `tea`, `margarita`, `martini`, `dressing` (standalone), `vinaigrette`, `marinade`, `brine`, `stock`, `bone broth` (unless named soup like Pho/Ramen), `baby food`, `dog treats`, `playdough`, `pie crust` (standalone dough), `pizza dough` (standalone).
2. **Strict Course Coherence (`course` enum stored per dish):**
   Classify every dish into one of **`3` hard courses** (`savory_main`, `savory_side_soup_snack`, `sweet_pastry`) and enforce in `translateCraft` / `translatePalate` / `translateRegion` / `translatePantry`:
   - A `sweet_pastry` dish (e.g., *Linzer Tarts*, *Tiramisu*, *Pecan Pie*, *Baklava*, *Knafeh*, *Basque Cheesecake*) **ONLY** transforms to `sweet_pastry` dishes (never savory curries, never standalone frostings!).
   - A `savory_main` dish (e.g., *Butter Chicken*, *Mapo Tofu*, *Cacio e Pepe*, *Tacos al Pastor*) **NEVER** collapses into a dessert or frosting!
3. **Accurate Craft Lanes (Separating Baking/Roasting from Slow Simmer!):**
   Upgrade the `03 CRAFT` method lanes from ambiguous overlap to **6 crisp, non-overlapping culinary methods** parsed directly from **instructions + title** (NOT just dish format!):
   1. `RAW & BRIGHT` (`raw`, `ceviche`, `salad`, `crudo`, `carpaccio`, `tartare`, `pickle`, `toss fresh`, `no-cook`)
   2. `BROTHY & STEAMED` (`soup`, `broth`, `ramen`, `pho`, `laksa`, `steam`, `poach`, `congee`, `dashi`)
   3. `WOK & PAN-SEARED` (`stir-fry`, `wok`, `saute`, `pan-fry`, `seared`, `skillet`, `emulsify`, `pasta`)
   4. `CHARRED & GRILLED` (`grill`, `char`, `tandoor`, `skewer`, `kebab`, `satay`, `yakitori`, `broil`, `smoke`, `bbq`, `blackened`)
   5. `BAKED & ROASTED` (`bake`, `oven`, `roast`, `tart`, `pie`, `gratin`, `pizza`, `quiche`, `pastry`, `bread`, `sheet-pan`) — **fixes *Linzer Tarts* & roasted dishes landing in `Slow Simmer`!**
   6. `SLOW SIMMER & BRAISE` (`simmer`, `braise`, `curry`, `stew`, `tagine`, `rendang`, `ragu`, `mole`, `gumbo`, `confit`, `slow-cook`)
4. **Target Budget (`~8–10 MB` raw / `~3.5–5 MB` gzip):**
   - `~8,000–12,000` curated, deduplicated, course-clean dishes evenly spanning all **44 regions** (`>= 120–300` authentic dishes per region!).
   - `FlavorNet-V3`: wider `1,280`-dim input (`~1,024` canonical multilingual ingredients/techniques + `256` char n-grams), `256`-dim hidden, `64`-dim disentangled `z_soul`, `44`-region conditional decoder + `6`-lane Craft head + `3`-course head, quantized cleanly to `int8` (~`1.2 MB` `weights.bin`, ~`0.7 MB` `dishes.bin`, ~`5.5–7.0 MB` `atlas.json` → **~`7.5–9.0 MB` raw / `~3.5–4.5 MB` gzip**!).
