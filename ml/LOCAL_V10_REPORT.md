# Local-Language V10 Sanitization & English Translation Report

- **Output JSONL**: `ml/raw/scraped_v10_local_en.jsonl`
- **Runtime**: 4.3s
- **Self-Audit Errors**: 0 (0 non-Latin leakage, 0 em/en-dashes, 0 HTML/control chars, 0 duplicates, 0 place/homograph conflicts)

## Overall Funnel

| Stage | Count |
|---|---:|
| Raw fetched across 4 shards | 4,556 |
| Rejected in Stage A (structure/HTML/listicle/stub/leaf) | 23 |
| Rejected in Stage B (title/non-dish/foreign/place/pork/vocab) | 1,171 |
| Deduplicated vs existing `catalog_v9.json` | 233 |
| Deduplicated intra-batch (exact + near-dup) | 115 |
| **Translated & Kept (final spotless English)** | **3,014** |
| Kept with >= 4 `vocab_v9` canonical ingredients | 2,831 (93.9%) |
| Unique V9 leaves boosted | 388 / 453 (167 thin leaves with <25 existing dishes) |

## Breakdown by Regional Shard

| Shard | Raw | Stage A Rej | Stage B Rej | Dup (v9) | Dup (Batch) | Kept |
|---|---:|---:|---:|---:|---:|---:|
| `local_v10_asia_oceania.jsonl` | 1,407 | 13 | 417 | 76 | 30 | **871** |
| `local_v10_europe.jsonl` | 1,177 | 8 | 303 | 79 | 25 | **762** |
| `local_v10_mena_africa.jsonl` | 806 | 0 | 170 | 51 | 30 | **555** |
| `local_v10_americas.jsonl` | 1,166 | 2 | 281 | 27 | 30 | **826** |

## Breakdown by Continent

| Continent | Kept Dishes | Leaves Covered |
|---|---:|---:|
| europe | 762 | 128 |
| asia | 759 | 84 |
| south_america | 453 | 35 |
| africa | 301 | 58 |
| caribbean_central | 283 | 26 |
| middle_east | 254 | 26 |
| oceania | 112 | 15 |
| north_america | 90 | 16 |

## Breakdown by Source Language (Top 40)

| Lang | Raw | Stage A Rej | Stage B Rej | Dup (v9) | Dup (Batch) | Kept |
|---|---:|---:|---:|---:|---:|---:|
| `es` | 706 | 2 | 155 | 11 | 12 | **526** |
| `fr` | 477 | 0 | 100 | 42 | 20 | **315** |
| `ru` | 353 | 0 | 79 | 8 | 9 | **257** |
| `zh` | 319 | 0 | 110 | 4 | 7 | **198** |
| `en` | 289 | 2 | 58 | 32 | 11 | **186** |
| `pt` | 257 | 0 | 84 | 4 | 9 | **160** |
| `ar` | 178 | 0 | 29 | 12 | 5 | **132** |
| `ja` | 120 | 0 | 10 | 4 | 0 | **106** |
| `fa` | 127 | 0 | 17 | 2 | 8 | **100** |
| `de` | 148 | 0 | 38 | 11 | 4 | **95** |
| `ko` | 157 | 8 | 60 | 4 | 5 | **80** |
| `tr` | 116 | 0 | 35 | 6 | 2 | **73** |
| `nl` | 107 | 0 | 32 | 0 | 2 | **73** |
| `it` | 115 | 0 | 14 | 29 | 2 | **70** |
| `en-au` | 99 | 0 | 38 | 2 | 3 | **56** |
| `sw` | 87 | 0 | 26 | 3 | 2 | **56** |
| `pl` | 64 | 0 | 10 | 2 | 1 | **51** |
| `tl` | 64 | 0 | 7 | 7 | 1 | **49** |
| `id` | 71 | 0 | 13 | 14 | 0 | **44** |
| `el` | 48 | 7 | 12 | 0 | 1 | **28** |
| `zh-tw` | 38 | 0 | 9 | 1 | 0 | **28** |
| `hi` | 71 | 0 | 40 | 3 | 4 | **24** |
| `th` | 41 | 0 | 15 | 2 | 0 | **24** |
| `ms` | 35 | 0 | 8 | 4 | 0 | **23** |
| `bn` | 29 | 1 | 5 | 0 | 0 | **23** |
| `sv` | 32 | 0 | 13 | 0 | 0 | **19** |
| `ca` | 25 | 1 | 4 | 3 | 0 | **17** |
| `kn` | 24 | 0 | 6 | 1 | 0 | **17** |
| `bs` | 18 | 0 | 3 | 0 | 0 | **15** |
| `en-in` | 30 | 0 | 3 | 12 | 2 | **13** |
| `uk` | 28 | 0 | 15 | 0 | 0 | **13** |
| `dv` | 19 | 0 | 5 | 0 | 1 | **13** |
| `af` | 23 | 0 | 7 | 2 | 2 | **12** |
| `he` | 18 | 0 | 7 | 0 | 0 | **11** |
| `vi` | 44 | 2 | 33 | 0 | 0 | **9** |
| `uz` | 15 | 0 | 6 | 0 | 0 | **9** |
| `sk` | 12 | 0 | 3 | 0 | 0 | **9** |
| `da` | 14 | 0 | 5 | 1 | 0 | **8** |
| `mk` | 18 | 0 | 10 | 0 | 1 | **7** |
| `en-nz` | 14 | 0 | 5 | 2 | 0 | **7** |

## Top Rejection & Deduplication Reasons

| Reason | Count |
|---|---:|
| `dup_existing_catalog_v9` | 233 |
| `too_few_canonical_ingredients` | 215 |
| `foreign_cuisine_conflict` | 137 |
| `non_dish_filter` | 134 |
| `title_length` | 127 |
| `banned_clickbait_diet_appliance` | 102 |
| `dup_intra_batch` | 92 |
| `spam_ingredient` | 59 |
| `drink_reject` | 58 |
| `garbled_or_fragment_title` | 52 |
| `place_ownership_conflict` | 51 |
| `generic_western_filler` | 50 |
| `junk_title` | 47 |
| `spice_or_condiment_only` | 40 |
| `personal_possessive` | 38 |
| `near_dup_intra_batch` | 23 |
| `too_few_cleaned_ingredients` | 17 |
| `dangling_tail_title` | 17 |
| `pure_condiment` | 14 |
| `foreign_iconic_conflict` | 7 |
| `single_word_junk` | 6 |
| `foreign_pizza_conflict` | 6 |
| `empty_raw_title` | 5 |
| `empty_title` | 5 |
| `too_few_vocab_ingredients` | 4 |

## Top 20 Thin Leaves Boosted (<25 Existing Dishes)

| Leaf ID | Existing (`catalog_v9`) | Added (V10 Local) |
|---|---:|---:|
| `mq` | 6 | +28 |
| `tj` | 6 | +27 |
| `ec_amazon_manabi` | 6 | +27 |
| `pe_cusco_andean` | 18 | +27 |
| `ir_gilan_mazandaran` | 7 | +26 |
| `gp` | 6 | +25 |
| `ar_norte_salta` | 9 | +25 |
| `ni` | 15 | +25 |
| `br_sao_paulo` | 6 | +24 |
| `cn_manchuria_harbin` | 8 | +24 |
| `br_gaucho_south` | 8 | +23 |
| `jp_nagoya_chubu` | 18 | +23 |
| `jp_hiroshima_setouchi` | 19 | +23 |
| `ir_south_bandari` | 6 | +22 |
| `br_amazonas_manaus` | 6 | +22 |
| `sr` | 6 | +22 |
| `cw` | 13 | +22 |
| `id_sulawesi_maluku` | 7 | +21 |
| `kz` | 9 | +21 |
| `bd` | 22 | +21 |

## Sample Before / After Translations

| Lang | Leaf | Original Title | Clean English Title | Canonical English Ingredients | English Blurb |
|---|---|---|---|---|---|
| `ar` | `bh` | ثريد اللحم البحريني | **Bahraini Meat Porridge** | meat, onion, potato, garlic, ginger, turmeric | A beloved Bahrain favorite where meat, potato, and ginger come alive with warmly spiced flair. |
| `ar` | `kw` | قرص عقيلي | **Qirs Aqili** | flour, rose water, saffron, egg, sugar, cardamom | Home-style Kuwait baked dish pairing rose water, saffron, and cardamom with a warmly spiced finish. |
| `bg` | `bg` | Бобена яхния с тиква и чорисо | **Bean Stew with Pumpkin and Chorizo** | cumin, onion, pumpkin, rice, white bean, red bean | Fragrant, zesty Bulgaria savory specialty simmered with cumin and pumpkin. |
| `bg` | `bg` | Лозови сарми с телешко, боровинки и бадеми | **Grape Sarmi with Veal, Blueberries and Almonds** | olive oil, shallot, beef, rice, vegetable stock, cumin | Winding grape vines can be quite a tedious and time-consuming task. |
| `bs` | `ba` | Kako se pravi domaća tarhana – od sušenja do kuh | **Tarhana** | flour, yogurt, red onion, tomato, carrot, yeast | Homemade tarhana is a traditional soup rich in nutrients and good for cold days. |
| `bs` | `ba` | Teleća supa sa rezancima – Domaća čorba za svaki | **Veal Soup with Noodles** | veal, carrot, parsley, celery, onion, garlic | A beloved Bosnia favorite where veal, carrot, and parsley come alive with warmly spiced flair. |
| `de` | `at_styria_carinthia` | Kürbis-Curry – cremig mit Kokosmilch | **Pumpkin Curry** | pumpkin, coconut milk, vegetable stock, bell pepper, carrot, onion | Fragrant, zesty Styria & Carinthia curry simmered with pumpkin and coconut milk. |
| `dv` | `mv` | ސްޓްރޯބެރީ ބިސްކަޓް ޕުޑިންގް | **Strawberry Biscuit Pudding** | heavy cream, powdered sugar, vanilla essence, milk, strawberry | Warmly sweet Maldives dessert whipped with heavy cream and vanilla essence. |
| `dv` | `mv` | ޗަނާ ދާލް ރިހަ | **Chana Dal Riha** | chickpea, onion, tomato, garlic, ginger, rice | Fragrant, warmly sweet Maldives curry simmered with chickpea and tomato. |
| `el` | `cy` | Αρνί κλέφτικο στη λαδόκολλα | **Lamb Kleftiko** | lamb, rosemary, garlic, olive oil | Fragrant, velvety Cyprus savory specialty simmered with lamb and rosemary. |
| `el` | `cy` | Κοτόπουλο κλέφτικο γεμιστό στη λαδόκολλα | **Chicken Kleftiko Stuffed in Parchment Paper** | chicken, olive oil, mustard, lemon, oregano, thyme | Kleftiko chicken on parchment paper. |
| `en` | `ag` | Chicken Souse Pronounced “Sowse” | **Chicken Souse** | chicken, lime, habanero, allspice, bay leaf, black pepper | Fiery, zesty Antigua & Barbuda savory specialty simmered with chicken and lime. |
| `en-au` | `au_red_centre_outback` | Warrigal greens and ricotta ‘sausage’ rolls | **Warrigal Greens and Ricotta Sausage Rolls** | puff pastry, egg, spinach, ricotta, parmesan, black pepper | Vibrant Red Centre table classic where puff pastry, spinach, and ricotta shine in a velvety baked dish. |
| `en-in` | `pk_balochistan_gilgit` | पेशावरी छोले रेसिपी - Peshawari Chole | **Peshawari Chole** | chickpea, onion, tomato, green chili, ginger, garlic | Fiery, zesty Balochistan curry reduced with chickpea and tomato. |
| `en-in` | `in_nagaland` | वेरुसेनेगा सांबर रेसिपी - Verusenaga Sambar Reci | **Verusenaga Sambar** | cumin, onion, sambar powder, tamarind, cilantro, tomato | Home-style Nagaland soup pairing cumin, sambar powder, and tamarind with a bright, citrusy finish. |
| `fa` | `ir_south_bandari` | قلیه ماهی با تون ماهی | **Ghalieh Mahi Tuna Stew** | fenugreek, white fish, tomato, onion, garlic | Fragrant Southern Iran savory specialty simmered with fenugreek and white fish. |
| `fa` | `ir_south_bandari` | قلیه تن ماهی | **Ghalieh Tuna Stew** | cilantro, fenugreek, onion, garlic, tomato paste, date | Fragrant, zesty Southern Iran savory specialty simmered with cilantro and fenugreek. |
| `fr` | `sn` | 83 • Poulet Yassa revisité | **Chicken Yassa Revisited** | rice, garlic, ginger, parsley, dijon mustard, chicken stock | Classic Senegal comfort, a soup simmered with rice, ginger, and parsley and bright local character. |
| `fr` | `sn` | ⭐⭐⭐ Yassa de Fanta | **Yassa de Fanta** | chicken, wine vinegar, dijon mustard, rice, cassava, onion | Zesty Senegal savory specialty simmered with chicken and wine vinegar. |
| `he` | `il` | סינייה עוף וזעתר | **Siniye Chicken and Thyme** | chicken, zaatar, garlic, olive oil, lemon | Fragrant, zesty Israel savory specialty simmered with chicken and zaatar. |
| `he` | `il` | פארידה עם מנגולד וגרגירי חומוס | **Farida with Swiss Chard and Chickpeas** | chickpea, olive oil, onion, bell pepper, cumin, garlic | Fragrant, deeply savory Israel savory specialty simmered with chickpea and bell pepper. |
| `hi` | `in_bihar_jharkhand` | सूजी पीठा | **Semolina Pitha** | milk, sugar, almond, cardamom, ghee, pistachio | Fragrant, warmly sweet Bihar & Jharkhand savory specialty simmered with almond and cardamom. |
| `hi` | `in_bihar_jharkhand` | मीठा और नमकीन सत्तू | **Sweet and Salty Sattu** | chickpea flour, lemon, sugar, mint, green chili, cumin | Fragrant, zesty Bihar & Jharkhand savory specialty simmered with chickpea flour and lemon. |
| `ja` | `jp_nagoya_chubu` | あらめと落花生の煮付 | **Boiled Arame and Peanuts** | peanut, sugar, soy sauce, mirin | Deeply savory Nagoya & Chubu savory specialty simmered with peanut and soy sauce. |
| `ja` | `jp_nagoya_chubu` | ふろふき大根 | **Furofuki Radish** | daikon, miso, mirin, ginger, sesame seed, sugar | Fragrant, deeply savory Nagoya & Chubu soup simmered with daikon and miso. |
| `ka` | `ge_imereti_west` | ბაჟე | **Bagh** | walnut, garlic, cilantro, bell pepper, pomegranate | A beloved Imereti favorite where walnut, cilantro, and bell pepper come alive with cozy, balanced flair. |
| `ka` | `ge_imereti_west` | იმერული ხაჭაპური | **Imeretian Khachapuri** | butter, flour, egg, yeast, sugar, feta | Home-style Imereti flatbread pairing butter, egg, and yeast with a cozy, balanced finish. |
| `kn` | `chettinad_tamil` | ಮೊಳಕೆ ಕಾಳಿನ ದೋಸೆ ರೆಸಿಪಿ | **Sprouts Kale Dosa** | cilantro, ginger, chili, cumin, olive oil | Fragrant Tamil Nadu flatbread simmered with cilantro and ginger. |
| `kn` | `chettinad_tamil` | ಜೋಳದ ದೋಸೆ ರೆಸಿಪಿ | **Corn Dosa** | cornmeal, onion, cilantro, curry, chili, cumin | Fragrant Tamil Nadu flatbread simmered with cornmeal and cilantro. |
| `ko` | `kp` | 평양냉면 집에서만들기 | **Pyongyang Naengmyeon** | lettuce, daikon, cucumber, egg | Hearty North Korea savory specialty simmered with lettuce and daikon. |
| `ko` | `kp` | 귀한 손님을 위한 이북음식, 어복쟁반 | **North Korean Food, Fish Belly Tray** | beef, bok choy, napa cabbage, mugwort, oyster, shiitake | A beloved North Korea favorite where beef, bok choy, and napa cabbage come alive with warmly spiced flair. |
| `mk` | `mk` | Динстани копани со компири и моркови | **Stewed Cabbage with Potatoes and Carrots** | carrot, potato, parsley, onion, ketchup, butter | Velvety North Macedonia savory specialty simmered with carrot and potato. |
| `mk` | `mk` | Едноставен ролат со јагоди | **Strawberry Roll** | flour, baking powder, egg, sugar, vanilla | Warmly sweet, fragrant North Macedonia dessert simmered with baking powder and egg. |
| `nl` | `sr` | Colombo curry met kokos roti’s en limoen-sperzie | **Colombo Curry with Coconut Rotis and Lime-Green Beans** | coconut milk, flour, coconut, red onion, vegetable oil, curry | Fragrant, velvety Suriname curry simmered with coconut milk and coconut. |
| `ru` | `kg` | Сусамыр | **Susamyr** | onion, butter, sour cream, flour, cheddar, bell pepper | Velvety Kyrgyzstan savory specialty simmered with sour cream and cheddar. |
| `ru` | `kg` | Бешбармак с картошкой | **Beshbarmak with Potatoes** | meat, potato, flour, egg, onion, bell pepper | Home-style Kyrgyzstan savory specialty pairing meat, potato, and bell pepper with a cozy, balanced finish. |
