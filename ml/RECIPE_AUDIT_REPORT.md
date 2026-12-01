# Global Recipe Authenticity & Quality Audit Report (`atlas.json` V6 → V7)

**Audited Artifact:** `/Users/k/Development/tensorfish/foodmap.lol/app/public/model/atlas.json` (`33,780` dishes · `130` countries · `206` leaf regions) + `/Users/k/Development/tensorfish/foodmap.lol/ml/raw*/` (`scraped_v4/v5/v6.jsonl`, `raw_v3/`, `raw_v5/`, `corbt/all-recipes` 2.14M)  
**Audit Script:** `/Users/k/Development/tensorfish/foodmap.lol/ml/audit_atlas_v6.py` → full JSON breakdown in `/Users/k/Development/tensorfish/foodmap.lol/ml/audit_atlas_v6_results.json`  
**Reviewer:** `@recipe-reviewer`

---

## 1. Executive Summary

| Metric (across all `33,780` dishes / `206` leaves / `130` countries) | Count | Share |
|---|---:|---:|
| **Genuinely Authentic** (native regional title OR ≥2 distinctive regional ingredients, zero spam/leaks) | **14,103** | **41.7%** |
| Native Regional Title Match (excluding generic English food words) | 12,641 | 37.4% |
| Distinctive Non-Generic Regional Ingredient Match (≥1) | 10,959 | 32.4% |
| **Generic Western Filler** (zero regional title signal, zero distinctive native ingredients) | **11,366** | **33.6%** |
| **Explicit Wrong-Country Foreign Leaks** (title names a *different* country/iconic foreign dish) | **1,844** | **5.5%** |
| **Blog-Spam / Clickbait / Diet / Appliance / Listicle / Possessive Titles** | **702** | **2.1%** |
| — Severe Clickbait / Speed / Superlatives (`Easy`, `Quick`, `Speedy`, `Best`, `Awesome`, `To Die For`, `No Bake`, `Heavenly`, `Make-Ahead`) | 372 | 1.1% |
| — Diet / Health Buzzwords (`Vegan`, `Paleo`, `Light`, `Healthier`, `Healthy`, `Skinnier`, `Diabetic`, `Low-Cal`, `Protein-Packed`) | 168 | 0.5% |
| — Appliance / Shortcut / Listicle (`How To Make`, `Pressure Cooker`, `Leftover`, `Bread Machine`, `Rice Cooker`, `Thermomix`, `Foods to try`) | 149 | 0.4% |
| — Personal Possessives (`Mom S ...`, `My Way`, `Our Favorite`, `Mr. ...`) | 24 | 0.1% |

### Leaf-Region Authenticity Distribution (`206` leaves)
- **`< 10%` authentic (CRITICAL — virtually 100% filler/leaks):** **28 leaves**
- **`10–25%` authentic (SEVERE):** **37 leaves**
- **`25–50%` authentic (NEEDS CLEANUP):** **60 leaves**
- **`50–75%` authentic (GOOD):** **53 leaves**
- **`≥ 75%` authentic (GOLD STANDARD):** **28 leaves** (led by Iraq `97.4%`, Oman `96.2%`, Gaziantep `94.2%`, Southern Thai `93.0%`, Saudi Arabia `91.8%`, Georgia `88.2%`, Central Thai `88.2%`)

### Continent Breakdown
| Continent | Leaves | Dishes | Authentic % | Foreign Leak % | Spam % | Generic Filler % |
|---|---:|---:|---:|---:|---:|---:|
| **Oceania** | 8 | 1,383 | **24.9%** | **8.4%** | 2.2% | 40.9% |
| **Africa** | 28 | 4,305 | **30.5%** | **8.8%** | 2.2% | 35.0% |
| **South America** | 17 | 2,986 | **32.0%** | **8.1%** | 2.1% | **44.0%** |
| **Central & Caribbean** | 11 | 1,787 | **37.8%** | 6.0% | 1.5% | 42.1% |
| **Europe** | 54 | 9,212 | **40.0%** | 5.2% | 1.9% | 38.3% |
| **North America** | 18 | 3,280 | **48.0%** | 1.5% | **3.1%** | 33.9% |
| **Asia** | 57 | 8,981 | **51.0%** | 4.7% | 1.8% | 23.6% |
| **Middle East** | 13 | 1,846 | **52.7%** | 3.2% | 2.7% | 25.0% |

---

## 2. Root-Cause Forensics (Why V6 Leaked 11,366 Filler Dishes & 1,844 Wrong-Country Dishes)

Inspecting `ml/build_corpus_v6.py` and `ml/WORLD_HIERARCHY_V6.json` uncovered **four exact engineering bugs** responsible for >95% of all bad dishes:

### Bug 1 — The `corbt` Pantry-Staple Fallback (`build_corpus_v6.py:332–366`)
```python
if not scores:
    ...
    for li, cnt in ing_leaf_counts.items():
        if cnt >= 3: cand_pool.add(li)
...
sc += sig_hits * 1.05
if best_li >= 0 and best_sc >= 3.15: return best_li
```
When a generic American recipe from 2.14M `corbt/all-recipes` has **zero** regional title keywords and **zero** cuisine tag, any leaf whose `signatureIngredients` contains universal Western pantry staples (`onion`, `garlic`, `potato`, `carrot`, `beef`, `lamb`, `butter`, `milk`, `wheat flour`, `tomato paste`, `pasta`, `olive oil`) scores `3..5 × 1.05 = 3.15..5.25` and silently absorbs hundreds of American casseroles!
- **Mongolia (`mn`)** has `signatureIngredients = ['lamb', 'beef', 'wheat flour', 'onion', 'garlic', 'black pepper', 'carrot', 'potato', 'milk', 'butter']` → flooded with 154 `corbt` dishes (`Ham and Potato Soup`, `Creamy Au Gratin Potatoes`, `Broccoli Cheese Soup`, `Actually Delicious Turkey Burgers`, `Restaurant-Style Coleslaw`) → **0.6% authentic**!
- **Kyrgyzstan (`kg`)** & **Kazakhstan (`kz`)** → **0.0% authentic** (`Pennsylvania Coal Region Barbecue`, `Sloppy Joe Sandwiches`, `Cheesy Ranch Potato Bake`, `Easier Chicken Marsala`)!
- **Libya (`ly`)** has `['tomato paste', 'pasta', 'olive oil', 'garlic']` → flooded with **28 Italian pasta recipes** (`Penne with Italian Sausage`, `Broccoli Garlic Angel Hair Pasta`, `Macaroni And Broccoli`)!

### Bug 2 — Poison Generic Keywords in `WORLD_HIERARCHY_V6.json`
Single-word or generic English food terms placed inside `keywords` acted as giant vacuum cleaners over 2.14M `corbt` titles (scoring `+4.5..+4.8` with zero regional context):
| Leaf | Poison Keyword(s) in `WORLD_HIERARCHY_V6.json` | Resulting Contamination in `atlas.json` |
|---|---|---|
| **Papua New Guinea (`pg`)** | `sweet potato`, `coconut cream`, `taro`, `chicken pot` | **154 of 155 dishes (99.4%!)** are American `Sweet Potato Pie`, `Sweet Potato Brownie`, `Louisiana Sweet Potato Pancakes`, `Coconut Cream Pie`! |
| **Siberia (`ru_siberia_far_east`)** | `crab`, `fern`, `far east` | Flooded with `Chesapeake Crab Ball Appetizer`, `Crab Cakes`, `Crab Rangoon`, `Crab Quiche`, `Maple Salmon` (only **6.7% authentic**)! |
| **Sydney (`au_sydney_nsw`)** | `prawn`, `beef pie`, `sausage roll`, `avocado toast` | Flooded with `Prawn Arrabiata`, `Prawn Pesto Pizza`, `Prawn Bhuna`, `Prawn Puri`, `Prawn Keropok` (**14.4% foreign leaks**)! |
| **Melbourne (`au_melbourne_vic`)** | `baked eggs`, `lamb roast`, `sausage sizzle` | Flooded with `Speedy Mushroom Chicken Fillets`, `Rolled Chicken`, `Omelet in a Bag`, `Paleo Baked Eggs in Avocado`, `Philly-Style Chicken Cheese Steak`, `Chicken Tetrazzini` (**6.7% authentic**)! |
| **Fiji (`fj`)** | `cassava` | Flooded with `Liberian Cassava Leaf Soup`, `Bibingkang Cassava`, `Pizza Crust With Cassava Flour`, `Cassava Flour Chocolate Mayonnaise Cake`! |
| **Romania (`ro`)** | `polenta` | **50 Italian polenta/pasta leaks (33.5% leak rate!)**! |
| **Iceland (`is`)** | `lamb` | Flooded with `Irish-Style Lamb Stew`, `Indian Curried Lamb`, `& Easy Lamb Sausage Rolls` (**6.5% authentic**)! |
| **Canada (`ca`)** | `maple` | Hijacked `Maple Salmon`, `Maple Barbecue Grilled Chicken` across regions! |
| **Uzbekistan (`uz`), Bolivia (`bo`), Guyana (`gy`), South Africa (`za_joburg_braai`), Samoa (`ws`)** | 3-letter ambiguous tokens: `non`, `api`, `pom`, `pap`, `oka`, `umu`, `eru`, `zyr`, `rio`, `goa` | False word matches (`non-dairy`, `pap`, etc.) + `corbt` filler! |

### Bug 3 — Blind Multi-Country Blog `target_hints` Injection (`build_corpus_v6.py:351–364`)
`if li in t_idxs: sc += 2.6` and `if t_idxs and best_li in t_idxs and best_sc >= 2.6: return best_li` forced **every** generic recipe from lifestyle/multi-cuisine blogs (`bestrecipes.com.au`, `bakeplaysmile.com`, `lowcarbafrica.com`, `recipetineats.com`, `simply-delicious-food.com`, `letthebakingbegin.com`, `mommyshomecooking.com`) straight into target countries even when the recipe was foreign or generic:
- `letthebakingbegin.com` → `"Copycat Cheesecake Factory BBQ Ranch Chicken Salad"`
- `lowcarbafrica.com` (`44.2%` spam rate!) → `"Cauliflower Jollof Rice (Nigerian Jollof Rice - Keto Version)"`
- `tea_for_turmeric` (`57.4%` spam!), `mommys_home_cooking` (`43.0%`), `simply_recipes` (`29.4%`), `easy_and_delish` (`25.8%`), `simply_delicious_sa` (`25.0%`), `bake_play_smile_au` (`21.9%`), `what_to_cook_today` (`21.8%`), `island_smile` (`20.0%`).

### Bug 4 — Gaps in `CATALOG_SPAM_TITLE_RE` & Missing `FOREIGN_CONFLICT`
1. `build_corpus_v6.py` never ran `FOREIGN_CONFLICT`! So `"Speedy Chinese Lo Mein"` landed in **Haiti (`ht`)**, `"To Die For Garlic Feta Pate"` landed in **Punjabi Delhi (`punjabi_delhi`)**, and `"White Chili with Ground Turkey"` landed in **Northern Nigeria (`ng_north_hausa`)**.
2. `BC2.CATALOG_SPAM_TITLE_RE` missed `easy` (80 hits), `quick` (38), `how to make` (37), `simple` (32), `pressure cooker` (31), `best` (31), `vegan` (30), `paleo` (26), `light` (22), `awesome` (21), `leftover` (18), `healthier` (17), `delicious` (14), `bread machine` (14), `healthy` (13), `no bake` (13), `heavenly` (11), `make-ahead` (9), `rice cooker` (9), `thermomix` (9), `speedy` (4), `skinnier` (1 — `skinny` missed `skinnier`!), `to die for` (5), `Mom S` (apostrophe stripped to space, bypassing `mom's`!), and listicles (`Top South African Foods to try`).

---

## 3. Worst 40 Leaf Regions Ranked for Immediate V7 Cleanup & Fresh Harvesting

| Rank | Leaf ID | Region / Country | Dishes | Quality | Auth % | Native Title % | Leak % | Spam % | Generic % | Concrete Bad Examples Caught in `atlas.json` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `kg` | Kyrgyzstan | 155 | 0.0 | **0.0%** | 0.0% | 11.0% | 1.3% | 77.4% | `Pennsylvania Coal Region Barbecue`, `Sloppy Joe Sandwiches`, `Beef Tamales`, `All-American Burgers` |
| 2 | `kz` | Kazakhstan | 155 | 0.0 | **0.0%** | 0.0% | 10.3% | 4.5% | 83.2% | `Cheesy Ranch Potato Bake`, `Easier Chicken Marsala`, `How To Cook a Turkey`, `Toddler Muffins` |
| 3 | `bt` | Bhutan | 155 | 0.0 | **0.6%** | 0.6% | 12.3% | 1.3% | 80.0% | `Chinese Pork Chops`, `Pork Chop Suey`, `Pork Chops Ala Easy`, `Easy Vegetarian Pasta` |
| 4 | `lv` | Latvia | 155 | 0.0 | **0.6%** | 0.6% | 7.7% | 3.2% | 83.9% | `Healthier Baked Ziti`, `Crema Vichyssoise`, `Bacon and Potato Soup`, `Ever Tuna Salad` |
| 5 | `mn` | Mongolia | 155 | 0.0 | **0.6%** | 1.3% | 12.3% | 6.5% | 80.6% | `Ham and Potato Soup`, `Actually Delicious Turkey Burgers`, `Restaurant-Style Coleslaw`, `Batter Fruit Cobbler` |
| 6 | `pg` | Papua New Guinea | 155 | 6.3 | **0.6%** | 0.6% | 11.0% | 1.9% | 8.4%* | `Sweet Potato Pie VII`, `Addictive Sweet Potato Burritos`, `Louisiana Sweet Potato Pancakes`, `Coconut Cream Pie` (*99% hijacked via `sweet potato`*) |
| 7 | `ba` | Bosnia & Herzegovina | 155 | 0.0 | **1.9%** | 1.9% | 9.0% | 1.9% | 86.5% | `Buffalo Chicken Stuffed Pepers`, `Brioche Stuffing`, `Chicken Salad My Way`, `Detox Salad` |
| 8 | `uy` | Uruguay | 155 | 0.0 | **1.9%** | 1.9% | 8.4% | 5.2% | 83.2% | `Artichoke & Spinach Dip Restaurant Style`, `Tantalizingly Tangy Meatloaf`, `Italian Style Meatloaf` |
| 9 | `br_sao_paulo` | São Paulo (Brazil) | 195 | 0.0 | **2.6%** | 2.6% | **25.6%** | 2.1% | 61.5% | `Italian Bread Using a Bread Machine`, `Meatloaf With A Bite`, `Leftover Mashed Potato Pancakes` |
| 10 | `uz` | Uzbekistan | 195 | 0.0 | **2.6%** | 2.6% | 12.3% | 2.6% | 72.8% | `Chinese Chicken Fried Rice`, `Chicken Tortilla Soup`, `Refried Beans Without the Refry`, `Paleo Chili` |
| 11 | `ug` | Uganda | 155 | 0.0 | **3.2%** | 3.2% | **23.2%** | 0.6% | 65.8% | `Cheeseburger Meatloaf`, `Sweet Russian Cabbage Soup`, `Salisbury Steak with Mushrooms`, `& Easy Chicken Cutlet` |
| 12 | `by` | Belarus | 155 | 0.0 | **3.2%** | 3.2% | 17.4% | 3.2% | 67.1% | `Peppered Shrimp Alfredo`, `Chicken Fettuccini Alfredo`, `Super-Delicious Zuppa Toscana` |
| 13 | `ci` | Ivory Coast | 155 | 0.0 | **3.9%** | 2.6% | 11.0% | 1.3% | 51.0% | `West Indian Curried Chicken`, `Basil Chicken over Angel Hair`, `Healthier Honey-Sesame Chicken`, `Rice Cooker Chicken` |
| 14 | `py` | Paraguay | 155 | 0.0 | **3.9%** | 3.9% | 14.8% | 3.2% | 67.1% | `To Die For Blueberry Muffins`, `Brown Sugar Meatloaf`, `Easy Meatloaf`, `Fluffy Pancakes` |
| 15 | `sk` | Slovakia | 155 | 0.0 | **4.5%** | 4.5% | 5.8% | 0.0% | 76.1% | `Oven French Fries`, `Breakfast Quiche Pie`, `Man-Lovin' Potatoes`, `Oven Roasted Parmesan Potatoes` |
| 16 | `al` | Albania | 155 | 0.0 | **5.2%** | 3.9% | **20.6%** | 3.2% | 34.8% | `Italian Calzones`, `Ziti with Sausage`, `Tomates Rellenos Light`, `Spaghetti with No-Cook Tomato Sauce` |
| 17 | `zw` | Zimbabwe | 155 | 0.0 | **5.2%** | 3.9% | 14.2% | 1.3% | 59.4% | `Beef and Bean Chimichangas`, `Rigatoni al Segreto`, `Quick Delicious Chili`, `Crazy Spicy Chicken` |
| 18 | `ru_tatarstan_volga` | Tatarstan & Volga | 195 | 0.0 | **6.2%** | 6.2% | 8.7% | 2.6% | 72.3% | `Italian Cream Cheese and Ricotta Cheesecake`, `Creamy Mushroom Meatloaf`, `Steakhouse Wheat Bread for the Bread Machine` |
| 19 | `is` | Iceland | 155 | 0.0 | **6.5%** | 6.5% | 7.7% | 1.3% | 56.1% | `Irish-Style Lamb Stew`, `Indian Curried Lamb`, `& Easy Lamb Sausage Rolls`, `Heavenly Lamb Shanks` |
| 20 | `rs` | Serbia | 155 | 0.0 | **6.5%** | 6.5% | 11.6% | 2.6% | 76.8% | `Our Favorite Meatloaf`, `Italian Style Sausage`, `Really Awesome Chili`, `Meat Pie` |
| 21 | `au_melbourne_vic` | Melbourne & Victoria | 195 | 0.0 | **6.7%** | 6.7% | 13.8% | **5.1%** | 67.2% | `Speedy Mushroom Chicken Fillets`, `Rolled Chicken`, `Omelet in a Bag`, `Paleo Baked Eggs in Avocado`, `Philly-Style Chicken Cheese Steak` |
| 22 | `ru_siberia_far_east` | Siberia & Far East | 195 | 0.0 | **6.7%** | 6.7% | 13.3% | 1.5% | 71.8% | `Chesapeake Crab Ball Appetizer`, `Crab Rangoon`, `Maple Salmon`, `Lighter Chicken Fettuccine Alfredo`, `Awesome Ham Pasta Salad` |
| 23 | `er` | Eritrea | 155 | 0.0 | **7.1%** | 5.8% | **19.4%** | 1.3% | 69.0% | `Spaghetti Squash with Beef and Veggies`, `Japanese Tofu Salad`, `Chipotle-Spiced Vegan Chili` |
| 24 | `mt` | Malta | 155 | 0.0 | **7.1%** | 7.1% | 6.5% | 1.9% | 63.9% | `Maple Barbecue Grilled Chicken`, `South Beach Meatloaf`, `Pressure Cooker` (literally 2 words!) |
| 25 | `mu` | Mauritius | 155 | 0.0 | **7.1%** | 2.6% | 1.3% | 2.6% | 25.8% | Generic tropical/coconut filler without Mauritian dishes (`Dholl Puri`, `Rougaille`, `Gateaux Piments`) |
| 26 | `br_amazon_para` | Amazon & Pará | 195 | 0.0 | **8.2%** | 8.7% | **30.8%** | 2.6% | 50.3% | `Quiche de Puerros y Champinones`, `Croquetas de Calabacin`, `Sandwich de Pollo al Limon Light` |
| 27 | `mz` | Mozambique | 155 | 0.0 | **8.4%** | 8.4% | 12.3% | 3.2% | 69.7% | `Linguine with Scampi`, `Scrumptious Shrimp Scampi Linguine`, `Paleo Spicy Shrimp Stir-Fry` |
| 28 | `do` | Dominican Republic | 155 | 0.0 | **9.0%** | 9.0% | 12.9% | 3.2% | 65.2% | `Linguine with Cajun-Spiced Shrimp`, `Mini Chicken and Mango Tostadas`, `Filetes de Pollo Light` |
| 29 | `ly` | Libya | 155 | 0.0 | **10.3%** | 5.8% | **19.4%** | 4.5% | 41.9% | `Penne with Italian Sausage`, `Broccoli Garlic Angel Hair Pasta`, `The Best and Easiest Spaghetti`, `Diabetic Colorful Pasta Salad` |
| 30 | `br_gaucho_south` | Southern Gaucho | 195 | 0.0 | **10.3%** | 10.3% | 12.8% | 1.5% | 68.2% | `Tacu Tacu con Salame`, `Beef Taquitos`, `Easy Shrimp`, `Diabetic Dinner` |
| 31 | `au_sydney_nsw` | Sydney & NSW | 195 | 0.0 | **10.8%** | 9.7% | 14.4% | 0.5% | 65.1% | `Prawn Arrabiata`, `Prawn Pesto Pizza`, `Prawn Bhuna`, `Prawn Puri`, `Veggie Chicken Nuggets` |
| 32 | `so` | Somalia | 155 | 0.0 | **11.0%** | 6.5% | 12.9% | 1.3% | 58.1% | `Indian Style Basmati Rice`, `Lamb Biryani`, `Chicken Shwarma, My Way`, `Everyday Shredded Pork Filling` (pork in Somalia!) |
| 33 | `pa` | Panama | 155 | 0.0 | **11.6%** | 11.6% | 7.1% | 1.3% | 65.2% | `Italian Chicken`, `Ziti Chicken Salad`, `Leftover Chicken And Noodles`, `My Company` |
| 34 | `at` | Austria | 195 | 0.0 | **11.8%** | 11.8% | 5.6% | 2.6% | 63.6% | `Apple Crumble Pie`, `French Toast Stars`, `Awesome Egg Salad with a Kick`, `Make-Ahead Sour Cream Coffee Cake` |
| 35 | `sn` | Senegal | 195 | 0.0 | **12.3%** | 12.3% | 10.3% | 2.6% | 63.1% | `Turkey and Quinoa Meatloaf`, `Thanksgiving Leftover Wontons with Cranberry Salsa`, `Vegan Coleslaw` |
| 36 | `ke` | Kenya | 195 | 0.0 | **12.8%** | 11.8% | 13.3% | 4.1% | 43.6% | `Fresh Guacamole`, `Yummy Guacamole`, `Shrimp Tacos`, `Paleo Salsa`, `Goddess Guacamole` |
| 37 | `sv` | El Salvador | 195 | 0.0 | **12.8%** | 12.8% | 6.2% | 0.5% | 71.8% | `Pizza Prosciutto Casera`, `Quiche de Tomate`, `Make Ahead Cabbage Salad` |
| 38 | `ng_north_hausa` | Northern Nigeria | 195 | 0.0 | **13.3%** | 13.8% | 11.3% | 4.1% | 65.6% | `White Chili with Ground Turkey`, `Spaghetti Squash`, `Easy Guacamole`, `Spicy Vegan Potato Curry` |
| 39 | `fj` | Fiji | 98 | 15.8 | **14.3%** | 14.3% | 5.1% | 3.1% | 15.3%* | `Liberian Cassava Leaf Soup`, `Bibingkang Cassava`, `Pizza Crust With Cassava Flour`, `Tuna Pasta` |
| 40 | `ro` | Romania | 155 | 0.0 | **18.7%** | 18.7% | **33.5%** | 0.0% | 36.8% | 50 Italian polenta/pasta leaks (`Polenta Pizza`, `Creamy Parmesan Polenta`, `Italian Sausage Polenta`) |

*(Also critical at ranks 41–45: `hn` Honduras `13.5%`, `mg` Madagascar `13.6%`, `lt` Lithuania `14.2%`, `ca_ontario` Ontario `14.9%`, `ht` Haiti `15.5%`, `bo` Bolivia `16.8%`, `ws` Samoa `16.8%`, `shaanxi_xinjiang` `18.5%`, `kyushu_okinawa` `19.5%`, `hu` Hungary `21.0%`, `za_joburg_braai` `23.5%`, `tz` Tanzania `24.1%`.)*

---

## 4. Mandatory V7 Title Sanitization & Authenticity Scoring Rules (`build_corpus_v7.py`)

`@ml-engineer` MUST enforce all **six** rules below in `build_corpus_v7.py` (both for catalog curation AND for `corbt` / blog training ingestion):

### Rule 1 — Hard-Reject Clickbait, Diet, Appliance, Possessive, & Listicle Titles
Apply on **BOTH** `raw_title` (before stripping!) AND cleaned `title`, rejecting any recipe matching:
```python
V7_BANNED_TITLE_RE = re.compile(
    r"(?:\b("
    # Clickbait / speed / hype / blog filler
    r"speedy|quick|quickest|easy|easiest|simple|simplest|best|best[- ]ever|world'?s[- ]best|"
    r"ultimate|perfect|to die for|amazing|awesome|incredible|insane|insanely|ridiculously|"
    r"killer|crazy|mouthwatering|scrumptious|yummy|delicious|foolproof|no[- ]fail|fail[- ]proof|"
    r"crowd[- ]pleas\w*|family[- ]favorite|weeknight|busy[- ]day|lazy|cheater|shortcut|hack|"
    r"copycat|fakeaway|knock[- ]?off|restaurant[- ]style|better than|magic|miracle|heavenly|"
    r"addictive|crack|marry me|divorce|funeral|million dollar|dump|one[- ]pot|one[- ]pan|"
    r"one[- ]bowl|sheet[- ]pan|no[- ]bake|no[- ]cook|make[- ]ahead|freezer|meal[- ]prep|"
    r"budget|everyday|award[- ]winning|prize[- ]winning|blue ribbon|secret|seriously|literally|"
    r"actually|yummy|tasty|super[- ]delicious|man[- ]lovin|toddler|cafeteria|my company|"
    r"\d+[- ]minute|\d+[- ]ingredient|(?:two|three|four|five|six|seven)[- ]ingredient|"
    # Diet / health buzzwords
    r"keto|ketogenic|low[- ]carb|low[- ]fat|fat[- ]free|sugar[- ]free|gluten[- ]free|"
    r"dairy[- ]free|grain[- ]free|nut[- ]free|egg[- ]free|oil[- ]free|guilt[- ]free|"
    r"skinn(?:y|ier|iest)|light(?:er|ened)?|health(?:y|ier|iest)|weight[- ]watchers?|ww|"
    r"paleo|whole ?30|vegan|plant[- ]based|high[- ]protein|protein[- ]packed|low[- ]cal(?:orie)?|"
    r"clean[- ]eating|slim(?:ming)?|diabetic|detox|macro[- ]friendly|zero[- ]point|points|"
    r"diet|banting|atkins|south beach|"
    # Appliances / packaged shortcuts / listicles
    r"instant[- ]pot|crock[- ]?pot|slow[- ]cooker|air[- ]fryer|air[- ]fried|thermomix|"
    r"microwave|pressure[- ]cooker|ninja[- ]foodi|bread[- ]machine|rice[- ]cooker|"
    r"electric[- ]skillet|vitamix|box[- ]mix|cake[- ]mix|pudding[- ]mix|jell-?o|cool whip|"
    r"velveeta|bisquick|oreo|doritos|cheetos|tater tot|rotel|stove top|condensed|"
    r"miracle whip|ranch packet|taco packet|canned|frozen|rotisserie|leftover|campbell|"
    r"lipton|kraft|pillsbury|betty crocker|hamburger helper|"
    r"how to make|how to cook|foods? to try|recipes? to try|top \d+|guide to|recipe roundup|"
    # Possessives / personal names (including mangled "Mom S")
    r"mom'?s|mom s|mama'?s|mommy'?s|dad'?s|daddy'?s|grandma'?s|grandpa'?s|nana'?s|grammy'?s|"
    r"aunt|uncle|my way|our favorite|mrs\.?|mr\.?"
    r")\b|^my\s+|^our\s+|^his\s+|^her\s+|^[&\-\|])",
    re.IGNORECASE,
)
```
- **Clean-strip vs Hard-Reject distinction:** For high-value authentic regional blogs (e.g., `"Easy Venezuelan Tequeños Recipe"`, `"Best Ever Om Ali (Egyptian Bread Pudding)"`), ONLY strip leading `Easy / Best Ever / Authentic / Traditional / Classic / Homemade` **if and only if** the remaining title still contains a verified **native regional keyword/dish name** AND contains **zero** diet/appliance/shortcut/possessive terms! For `corbt` or generic titles, **hard-reject immediately** (never strip `"Speedy Mushroom Chicken Fillets"` into `"Mushroom Chicken Fillets"`).

### Rule 2 — DELETE the `corbt` Generic Pantry-Staple Fallback (`if not scores: ing_leaf_counts >= 3`)
- **NEVER** classify a `corbt` recipe into any country/leaf based solely on ingredient overlap!
- A `corbt` recipe MUST match an **explicit, non-generic regional keyword** (demonym, city, native dish name, or country name) in its title to enter any leaf!
- **Better to have 25–60 genuinely authentic dishes in Mongolia, Kyrgyzstan, Fiji, or Greenland than 155 dishes of which 150 are American potato soup and Sweet Potato Pie!** (Lower per-leaf catalog targets gracefully when authentic supply is smaller — do NOT pad with generic filler!)

### Rule 3 — Poison-Keyword Firewall on `WORLD_HIERARCHY_V7.json`
Before building `_LATIN_KW_NORM`, automatically filter out:
1. Any Latin keyword with length `< 4` (except explicit curated native dish allowlist: `pho`, `dal`, `dosa`, `fufu`, `ugali`, `suya`, `plov`, `buuz`, `mumu`, `lovo`, `sate`, `soto`, `kueh`, `roti`, `naan`, `boba`, `miso`, `udon`, `soba`, `pide`, `manti`, `bazin`, `asida`, `griot`, `roti`, `jollof`, `egusi`, `mole`, `pozole`). Ban ambiguous short words (`non`, `api`, `pap`, `pom`, `oka`, `umu`, `eru`, `zyr`, `rio`, `goa`, `hue`, `pei`, `uae`, `usa`, `png`, `uk`).
2. Any generic single/two-word English food/ingredient term (`sweet potato`, `coconut cream`, `cassava`, `taro`, `crab`, `prawn`, `lamb`, `roast lamb`, `maple`, `polenta`, `tapioca`, `pasta`, `macaroni`, `baked eggs`, `avocado toast`, `sausage roll`, `beef pie`, `chicken pot`, `mango salad`, `macadamia`, `pumpkin scones`, `meat pie`, `chutney`, `curry`, `stew`, `soup`, `pie`, `cake`, `bread`, `rice`, `fern`, `far east`). Require compound cultural phrases instead (e.g. `"PNG Pork Mumu"`, `"Fijian Kokoda"`, `"Sydney Rock Oysters"`, `"Siberian Pelmeni"`, `"Icelandic Kjotsupa"`, `"Romanian Mamaliga"`).

### Rule 4 — Strict Target-Hint Gate for Scraped Blogs (No Blind `+2.6` Assignment!)
Replace the V6 `t_idxs` blanket bonus with a **two-tier blog trust model**:
- **Tier A — Single-Country / Country-Tagged Encyclopedic Sources** (e.g., *196 Flavors*, *Global Table Adventure*, *International Cuisine*, *Curious Cuisiniere*, *Foreign Fork*, *Tara's Multicultural Table*, *Wikibooks Cookbook Category*, *RecetasDeLaAbuela* `Pais` column):
  - Extract the **exact country/region from the recipe URL slug, breadcrumb, `recipeCuisine` JSON-LD field, or tag**, NOT from a 60-country site-wide list!
  - Still run Rule 1 (anti-spam) and Rule 5 (foreign-conflict check).
- **Tier B — Lifestyle / Broad Regional Blogs** (e.g., `bestrecipes.com.au`, `recipetineats.com`, `bakeplaysmile.com`, `simply-delicious-food.com`, `letthebakingbegin.com`, `natashaskitchen.com`, `lowcarbafrica.com`):
  - **DO NOT** allow `t_idxs` alone to pass classification (`best_sc >= 2.6`)!
  - Require **either** a native regional/country keyword in `title` / `recipeCuisine` / URL slug **OR** `≥ 2` **non-generic** distinctive regional ingredients (excluding `GENERIC_PANTRY_INGS`) AND zero foreign-cuisine conflicts!
  - Drop `lowcarbafrica.com` from V7 (44% keto/low-carb spam) or filter strictly to non-keto traditional dishes with clean titles.

### Rule 5 — Mandatory Cross-Country Foreign-Conflict Firewall (All 195 Countries)
Before accepting `(dish, assigned_country_id)`, check `FOREIGN_SIGNALS` (the 32-cuisine explicit demonym + iconic dish matrix in `audit_atlas_v6.py`).
- If `title` explicitly contains a foreign cuisine demonym or unmistakable foreign dish (e.g. `Italian`, `Penne`, `Ziti`, `Alfredo`, `Chimichanga`, `Guacamole`, `Taco`, `Lo Mein`, `Pad Thai`, `Biryani`, `Sloppy Joe`, `Meatloaf`, `Cheeseburger`, `Buffalo Chicken`, `Quiche`, `Gnocchi`, `Falafel`, `Gochujang`) AND `assigned_country_id` is NOT in that cuisine's `allowed_country_ids` AND `title` does NOT explicitly contain the assigned country's own demonym/name (so genuine fusion like `"Peruvian Arroz Chaufa"` or `"Kenyan Swahili Biryani"` still passes!):
  → **REJECT assignment to that leaf** (re-route to the true country or drop).
- Also add **dietary/cultural sanity guard** for Muslim-majority leaves (`so`, `sa`, `ye`, `om`, `kw`, `qa`, `bh`, `ae`, `iq`, `ir`, `af`, `pk`, `bd`, `ly`, `dz`, `tn`, `ma`, `eg`, `sd`, `mr`, `ne`, `td`, `km`, `dj`, `mv`, `bn`, `uz`, `kz`, `kg`, `tj`, `tm`, `az`, `ba`, `al`, `tr`, `ps`, `jo`, `sy`, `ng_north_hausa`, `aceh_sumatra`, `kelantan_malay`): never assign generic Western pork/bacon/ham dishes (`Everyday Shredded Pork Filling` in Somalia!) unless explicitly named as a verified local minority dish.

### Rule 6 — Authenticity Quality Score & Tiered Catalog Sorting
Compute `auth_score` for every candidate dish in `build_corpus_v7.py`:
- `+5.0` Curated Iconic Anchor / Encyclopedic Country-Tagged Dish
- `+4.0` Native regional dish name or country demonym in `title`
- `+2.5` Exact country match in JSON-LD `recipeCuisine` / URL category / `Pais` tag
- `+1.2` per **distinctive** (non-pantry) signature ingredient match (capped at `+3.6`)
- `-10.0` (HARD REJECT) any `V7_BANNED_TITLE_RE` hit or `FOREIGN_CONFLICT` hit or generic-Western-only title (`GENERIC_WESTERN_RE`) in a non-US/UK/CA/AU/NZ leaf!
- **Catalog Admission Floor:** Require `auth_score >= 4.0` for EVERY catalog dish! Sort each leaf's catalog by `(auth_score DESC, popularity DESC)` so the top-ranked dishes surfaced on the globe are ALWAYS authentic national/regional classics.

---

## 5. Companion Deliverables & Live V7 Verification Addendum
- **Audit Script:** `/Users/k/Development/tensorfish/foodmap.lol/ml/audit_atlas_v6.py`
- **Full Machine-Readable Audit Data:** `/Users/k/Development/tensorfish/foodmap.lol/ml/audit_atlas_v6_results.json`
- **Live-Verified V7 Global Harvest Manifest:** `/Users/k/Development/tensorfish/foodmap.lol/ml/SCRAPE_MANIFEST_V7.json`
  - **62 live HTTP-200 verified web recipe sources** (`41` Schema.org JSON-LD + `21` clean HTML): **12 global 195-country encyclopedias** (*TasteAtlas*, *196 Flavors*, *International Cuisine*, *Global Table Adventure*, *Curious Cuisiniere*, *The Foreign Fork*, *Tara's Multicultural Table*, *The Daring Gourmet*, *Travel Food Atlas*, *Global Kitchen Travels*, *Cooking The Globe*, *A Kitchen Hoor's Adventures*) + **50 regional specialist sites** covering Africa, Siberia/Central Asia/Mongolia/Baltics/Balkans/Caucasus/Arctic, Oceania/Pacific/Australia/NZ, Americas/Caribbean/Guianas/Canada, and Middle East Gulf/Laos.
  - **78 live Wikibooks Cookbook MediaWiki categories** (including 26 African country categories like Chad, Gambia, Liberia, Libya, Malawi, Rwanda, Togo, Zambia, Zimbabwe, plus Mongolia, Albania, Estonia, Lithuania, Serbia, Slovenia, Suriname) + **5 live HTTP-200 HuggingFace corpora**.
  - **Explicitly dropped 5 noisy/blocked V6 blogs:** `low_carb_africa` (`44.2%` keto spam), `best_recipes_au` (HTTP 403 + generic leaks), `bake_play_smile_au` (`21.9%` spam), `simply_delicious_za` (`25.0%` spam), `let_the_baking_begin_ru` (`18.6%` spam).
- **V7 Hierarchy Poison-Keyword Check (`ml/WORLD_HIERARCHY_V7.json`):** Because `WORLD_HIERARCHY_V7.json` preserved all V6 nodes verbatim, **42 inherited V6 nodes** still contain poison keywords (`pg: ['png','chicken pot','taro','sweet potato','coconut cream']`, `ru_siberia_far_east: ['far east','fern','crab']`, `au_sydney_nsw: ['prawn','avocado toast','sausage roll','beef pie']`, `au_melbourne_vic: ['baked eggs','lamb roast']`, `fj: ['cassava']`, `ro: ['polenta']`, `is: ['lamb']`, `ca: ['maple']`, `uz: ['non']`, `bo: ['api']`, `gy/sr: ['pom']`, `za_joburg_braai: ['pap']`, `ws: ['oka','umu','taro']`). Rule 3's load-time Poison-Keyword Firewall in `build_corpus_v7.py` neutralizes all 42 automatically!
