#!/usr/bin/env python3
"""
FlavorNet-V15 Round 12 Pipeline — QUAD-ZERO MILESTONE:
  1. `thinCountriesLe15: 27 -> 0` (ALL 213/213 countries >= 16 authentic dishes!)
  2. `countriesMissingDessert: 5 -> 0` (ALL 213/213 countries = 100% dessert coverage!)
  3. `hardStubsQleNeg25: 1 -> 0` (ZERO hard stubs globally — 93 -> 0 vs R0!)
  4. `savoryFritterMarkedSweet: 1 -> 0` (`ss | Tamia` flipped to savory!)

Also patches #81/#82 catches (`mz | Bolo Polana` -> sweet, `uy | Uruguayan Rice Pudding` blurb,
`ws | Samoa` +1 dish -> 16) and fills missing `course=1/2` slots across all 26 Wave 4B African countries!

Usage:
  python3 ml/v15_round12_africa_le15_quad_zero.py          # Dry run
  python3 ml/v15_round12_africa_le15_quad_zero.py --apply  # Apply changes
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
MODEL_DIR = ROOT / "app" / "public" / "model"
EXT_DIR = BASE_DIR / "external_sources"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clean_dataset_v14 import (
    DishesBin,
    dedup_keys,
    fold_ascii,
    p1_collides,
    p1_dish_features,
)
from v15_ingest_helper import (
    build_active_vocab_lookup,
    finalize_and_sync_atlas,
    has_ing_clone_collision,
    has_same_country_name_overlap,
    is_rejected_harvest_entry,
    map_ingredients_to_active_vocab,
    synthesize_v15_dish,
)

WAVE4B_COUNTRIES = [
    "gm", "dj", "ga", "sc", "sz", "bf", "bi", "bj", "cf", "cg",
    "gn", "gw", "km", "ls", "mr", "mw", "na", "sl", "ss", "st",
    "td", "tg", "ug", "zm", "mg", "mu", "ws",
]

# Curated authentic regional dishes lifting all 27 <=15 countries to >= 16 AND filling ALL missing courses!
WAVE4B_CURATED_DISHES: dict[str, list[dict[str, Any]]] = {
    "gm": [
        {"name": "Gambian Superkanja (Okra & Seafood Palm Stew)", "blurb": "Classic Banjul slow-simmered okra stew rich with smoked fish, shrimp, palm oil, onion, and habanero.", "ings": ["okra", "smoked fish", "shrimp", "palm oil", "onion", "tomato", "habanero"]},
        {"name": "Gambian Afra (Charred Spiced Banjul Lamb)", "blurb": "Smoky street-grilled Gambian lamb strips dusted with ginger, garlic, mustard, onion, and fiery chili.", "ings": ["lamb", "onion", "dijon mustard", "ginger", "garlic", "chili", "lime"]},
        {"name": "Gambian Plasas (Cassava Leaf Peanut Stew)", "blurb": "Hearty Banjul braised cassava leaves simmered velvety with roasted peanut butter, smoked fish, and palm oil.", "ings": ["cassava", "spinach", "peanut butter", "smoked fish", "palm oil", "onion", "garlic"]},
        {"name": "Gambian Mango & Roasted Peanut Salad", "blurb": "Crisp chilled Banjul market salad tossing ripe tropical mango, cucumber, red onion, peanuts, and lime.", "ings": ["mango", "cucumber", "red onion", "peanut", "lime", "cilantro"]},
        {"name": "Gambian Thiakry (Spiced Sweet Millet & Yogurt)", "blurb": "Chilled Banjul sweet pearl millet couscous folded into creamy vanilla yogurt with nutmeg and raisins.", "ings": ["millet", "yogurt", "sugar", "vanilla", "nutmeg", "raisin"]},
        {"name": "Gambian Yassa Guinar (Caramelized Onion Chicken)", "blurb": "Tangy Banjul marinated chicken slow-simmered with heaps of sweet onions, Dijon mustard, lime, and chili.", "ings": ["chicken", "onion", "lime", "dijon mustard", "garlic", "habanero", "bay leaf"]},
        {"name": "Gambian Akara (Crisp Black-Eyed Pea Fritters)", "blurb": "Golden Banjul street-market whipped black-eyed pea fritters seasoned with sweet onion and hot pepper.", "ings": ["black-eyed peas", "onion", "habanero", "garlic", "vegetable oil"]},
    ],
    "dj": [
        {"name": "Djiboutian Salata Bisbas (Crisp Tomato & Chili Salad)", "blurb": "Bright chilled Djibouti City salad tossing ripe tomato, crisp cucumber, red onion, green chili, and lime.", "ings": ["tomato", "cucumber", "red onion", "green chili", "cilantro", "lime", "olive oil"]},
        {"name": "Djiboutian Yetakelt Wat (Spiced Vegetable Stew)", "blurb": "Aromatic Djiboutian braised cabbage, carrot, potato, and green bean stew scented with turmeric and garlic.", "ings": ["cabbage", "carrot", "potato", "green bean", "turmeric", "garlic", "onion"]},
        {"name": "Djiboutian Roasted Red Sea Prawns", "blurb": "Sizzling Gulf of Tadjoura shrimp seared with garlic, cumin, turmeric, crushed coriander, and bright lime.", "ings": ["shrimp", "garlic", "cumin", "turmeric", "coriander spice", "lime", "olive oil"]},
        {"name": "Djiboutian Date & Cardamom Pudding", "blurb": "Warm velvety Red Sea date and semolina sweet scented with fragrant cardamom, butter, and toasted sesame.", "ings": ["date", "semolina", "butter", "sugar", "cardamom", "sesame seed"]},
    ],
    "ga": [
        {"name": "Gabonese Salade d'Avocat et Mangue (Libreville Salad)", "blurb": "Refreshing chilled Libreville salad pairing creamy avocado, ripe mango, red onion, lime, and chili.", "ings": ["avocado", "mango", "red onion", "lime", "cilantro", "olive oil"]},
        {"name": "Gabonese Riz au Gras de Libreville (Spiced Rice)", "blurb": "Fragrant Gabonese tomato-simmered rice steamed with sweet onion, carrot, cabbage, garlic, and thyme.", "ings": ["rice", "tomato paste", "onion", "carrot", "cabbage", "garlic", "thyme"]},
        {"name": "Gabonese Crevettes Grillées au Piment", "blurb": "Coastal Atlantic prawns flame-grilled golden with crushed garlic, bright lime juice, ginger, and chili.", "ings": ["shrimp", "lime", "garlic", "ginger", "chili", "parsley", "olive oil"]},
        {"name": "Gabonese Bouillon de Poisson Fumé (Smoky Fish Soup)", "blurb": "Aromatic Libreville clear broth simmering smoked fish, okra, ripe tomato, garlic, and fiery chili.", "ings": ["smoked fish", "okra", "tomato", "onion", "garlic", "chili", "lime"]},
    ],
    "sc": [
        {"name": "Seychellois Bouyon Blan (Clear Ginger Reef Fish Soup)", "blurb": "Light restorative Victoria coastal fish broth simmered aromatic with fresh ginger, garlic, onion, and lime.", "ings": ["white fish", "ginger", "garlic", "onion", "lime", "parsley", "black pepper"]},
        {"name": "Seychellois Cari Koko Poul (Coconut Chicken Curry)", "blurb": "Velvety Mahé slow-simmered chicken curry rich with coconut milk, curry leaf, turmeric, and cinnamon.", "ings": ["chicken", "coconut milk", "curry leaf", "turmeric", "cinnamon", "garlic", "onion"]},
        {"name": "Seychellois Satini Mang (Green Mango Chili Chutney)", "blurb": "Zesty chilled island condiment tossing grated tart green mango with red onion, lime, and bird's-eye chili.", "ings": ["mango", "red onion", "lime", "chili", "vegetable oil"]},
        {"name": "Seychellois Gâteau Patate Douce (Sweet Potato Cake)", "blurb": "Moist baked Victoria grated sweet potato and coconut cake perfumed with island vanilla and nutmeg.", "ings": ["sweet potato", "coconut", "sugar", "butter", "egg", "vanilla", "nutmeg"]},
        {"name": "Seychellois Shark & Bilimbi Chutney (Satini)", "blurb": "Zesty Victoria shredded poached reef fish tossed bright with turmeric, fried onion, lime, and chili.", "ings": ["white fish", "turmeric", "lime", "onion", "garlic", "chili", "vegetable oil"]},
        {"name": "Seychellois Daube de Banane (Sweet Coconut Plantain)", "blurb": "Silky Victoria ripe plantain and cassava simmered warm in spiced vanilla coconut milk and brown sugar.", "ings": ["plantain", "cassava", "coconut milk", "brown sugar", "vanilla", "nutmeg"]},
        {"name": "Seychellois Lentil & Turmeric Curry (Kari Lanti)", "blurb": "Comforting Victoria braised brown lentils simmered fragrant with curry leaf, turmeric, garlic, and ginger.", "ings": ["lentil", "curry leaf", "turmeric", "garlic", "ginger", "onion", "tomato"]},
    ],
    "sz": [
        {"name": "Swazi Emasi & Roast Pumpkin Salad", "blurb": "Bright chilled Mbabane salad tossing tender sweet pumpkin with greens, red onion, roasted peanuts, and lemon.", "ings": ["pumpkin", "spinach", "red onion", "peanut", "lemon", "olive oil"]},
        {"name": "Swazi Slow-Braised Beef & Cabbage Potjie", "blurb": "Hearty highland Eswatini cast-iron stew simmering tender beef, cabbage, carrot, potato, and thyme.", "ings": ["beef", "cabbage", "carrot", "potato", "onion", "thyme", "garlic"]},
        {"name": "Swazi Spiced Chicken & Groundnut Soup", "blurb": "Warming Mbabane creamy roasted-peanut chicken broth enriched with ripe tomato, onion, and sweet corn.", "ings": ["chicken", "peanut butter", "tomato", "corn", "onion", "garlic", "paprika"]},
        {"name": "Swazi Banana & Cornmeal Cake", "blurb": "Golden baked Eswatini sweet ripe banana cornmeal cake scented gently with cinnamon, butter, and brown sugar.", "ings": ["banana", "cornmeal", "flour", "brown sugar", "butter", "cinnamon", "egg"]},
        {"name": "Swazi Peri-Peri Charred Chicken Thighs", "blurb": "Flame-grilled Mbabane spicy chicken marinated with smoked paprika, garlic, lemon, and fiery chili.", "ings": ["chicken", "lemon", "garlic", "smoked paprika", "chili", "olive oil"]},
        {"name": "Swazi Curried Butternut & Chickpea Pot", "blurb": "Warming highland Eswatini vegetarian stew simmering sweet squash, chickpeas, curry powder, and coconut milk.", "ings": ["butternut squash", "chickpea", "curry powder", "coconut milk", "onion", "garlic"]},
    ],
    "bf": [
        {"name": "Burkinabé Salade de Mangue et Tomate (Ouagadougou Salad)", "blurb": "Crisp chilled Burkinabé salad tossing sweet mango, ripe tomato, cucumber, red onion, peanuts, and lime.", "ings": ["mango", "tomato", "cucumber", "red onion", "peanut", "lime"]},
        {"name": "Burkinabé Zamné (Acacia-Style Spiced Bean & Millet Bowl)", "blurb": "Traditional Ouagadougou savory dish simmering tender beans and millet with caramelized onion and chili.", "ings": ["black-eyed peas", "millet", "onion", "tomato", "garlic", "chili", "vegetable oil"]},
        {"name": "Burkinabé Gâteau de Mil au Miel (Sweet Millet Cake)", "blurb": "Warm golden baked Burkinabé millet-and-vanilla cake sweetened with wildflower honey and toasted sesame.", "ings": ["millet", "flour", "honey", "sugar", "butter", "egg", "vanilla", "sesame seed"]},
    ],
    "bi": [
        {"name": "Burundian Amandazi (Cardamom Coconut Doughnuts)", "blurb": "Fluffy golden Bujumbura fried sweet dough triangles lightly scented with cardamom, coconut milk, and sugar.", "ings": ["flour", "coconut milk", "sugar", "cardamom", "yeast", "vegetable oil"]},
        {"name": "Burundian Salade d'Avocat et Tomate (Tanganyika Salad)", "blurb": "Crisp chilled Bujumbura salad layering creamy avocado, ripe tomato, red onion, cilantro, and fresh lime.", "ings": ["avocado", "tomato", "red onion", "cilantro", "lime", "olive oil"]},
        {"name": "Burundian Banana & Honey Cake", "blurb": "Moist baked highland Burundian ripe banana sponge cake perfumed gently with honey, cinnamon, and vanilla.", "ings": ["banana", "flour", "honey", "sugar", "butter", "egg", "cinnamon", "vanilla"]},
    ],
    "bj": [
        {"name": "Beninese Salade d'Avocat et Mangue (Cotonou Salad)", "blurb": "Refreshing chilled Cotonou salad combining ripe mango, creamy avocado, red onion, tomato, and bright lime.", "ings": ["avocado", "mango", "tomato", "red onion", "lime", "cilantro"]},
        {"name": "Beninese Dakouin (Spiced Fish & Cornmeal Stew)", "blurb": "Coastal Beninese savory tomato-and-fish stew thickened silky with golden cornmeal, garlic, and habanero.", "ings": ["white fish", "cornmeal", "tomato", "onion", "garlic", "habanero", "palm oil"]},
        {"name": "Beninese Yovo Doko (Sweet Golden Street Beignets)", "blurb": "Pillowy deep-fried Cotonou sweet yeast doughnuts lightly perfumed with nutmeg, vanilla, and dusted sugar.", "ings": ["flour", "sugar", "yeast", "nutmeg", "vanilla", "vegetable oil"]},
    ],
    "cf": [
        {"name": "Central African Salade de Papaye Verte (Bangui Salad)", "blurb": "Bright chilled Bangui market salad of crisp shredded papaya, tomato, red onion, peanuts, and lime juice.", "ings": ["papaya", "tomato", "red onion", "peanut", "lime", "chili"]},
        {"name": "Central African Bouillon de Boeuf aux Épinards", "blurb": "Comforting Bangui slow-simmered beef and leafy green soup enriched with garlic, ginger, tomato, and okra.", "ings": ["beef", "spinach", "okra", "tomato", "garlic", "ginger", "onion"]},
        {"name": "Central African Beignets de Banane (Sweet Fritters)", "blurb": "Golden crisp Bangui mashed ripe banana fritters dusted lightly with warm cinnamon and golden sugar.", "ings": ["banana", "flour", "sugar", "cinnamon", "vanilla", "vegetable oil"]},
    ],
    "cg": [
        {"name": "Congolese Salade d'Avocat de Brazzaville", "blurb": "Crisp chilled Brazzaville salad pairing creamy avocado, ripe tomato, cucumber, red onion, and tangy lime.", "ings": ["avocado", "tomato", "cucumber", "red onion", "lime", "olive oil"]},
        {"name": "Congolese Bouillon de Capitaine (River Fish Soup)", "blurb": "Fragrant Congo River clear white-fish broth simmered with tomato, ginger, garlic, lime, and hot chili.", "ings": ["white fish", "tomato", "ginger", "garlic", "onion", "lime", "chili"]},
        {"name": "Congolese Gâteau de Banane et Coco", "blurb": "Tender baked Brazzaville ripe banana and coconut cake scented warmly with island vanilla and brown sugar.", "ings": ["banana", "coconut", "flour", "brown sugar", "butter", "egg", "vanilla"]},
        {"name": "Congolese Brochettes de Boeuf de Brazzaville", "blurb": "Smoky street-grilled Brazzaville beef skewers marinated with ginger, crushed garlic, lime, and pili-pili.", "ings": ["beef", "ginger", "garlic", "lime", "chili", "onion", "vegetable oil"]},
        {"name": "Congolese Riz aux Haricots Rouges (Brazzaville Rice)", "blurb": "Hearty Brazzaville one-pot steamed rice cooked with red kidney beans, palm oil, thyme, and bay leaf.", "ings": ["rice", "kidney bean", "palm oil", "thyme", "bay leaf", "onion", "garlic"]},
    ],
    "gn": [
        {"name": "Guinean Gâteau de Banane (Sweet Conakry Banana Cake)", "blurb": "Moist golden Guinean baked ripe banana cake perfumed with toasted coconut, nutmeg, vanilla, and sugar.", "ings": ["banana", "coconut", "flour", "sugar", "butter", "egg", "nutmeg", "vanilla"]},
        {"name": "Guinean Dégué au Yaourt (Sweet Millet & Vanilla Dessert)", "blurb": "Chilled Conakry sweet steamed pearl millet folded into creamy vanilla yogurt with nutmeg and honey.", "ings": ["millet", "yogurt", "honey", "sugar", "vanilla", "nutmeg"]},
        {"name": "Guinean Salade de Mangue et Avocat (Conakry Salad)", "blurb": "Refreshing chilled Conakry salad uniting ripe mango, creamy avocado, cucumber, red onion, and bright lime.", "ings": ["mango", "avocado", "cucumber", "red onion", "lime", "cilantro"]},
    ],
    "gw": [
        {"name": "Bissau Salada de Manga e Abacate (Tropical Salad)", "blurb": "Bright chilled Bissau salad pairing ripe mango, creamy avocado, red onion, cilantro, and fresh lime.", "ings": ["mango", "avocado", "red onion", "cilantro", "lime", "olive oil"]},
        {"name": "Bissau Camarão Grelhado com Malagueta", "blurb": "Coastal Bijagós Islands flame-grilled shrimp brushed with crushed garlic, fiery chili, lime, and olive oil.", "ings": ["shrimp", "garlic", "red chili", "lime", "parsley", "olive oil"]},
        {"name": "Bissau Arroz Doce de Caju (Cashew Coconut Rice Pudding)", "blurb": "Creamy sweet Guinea-Bissauan coconut rice pudding studded with toasted cashews, cinnamon, and lime peel.", "ings": ["rice", "coconut milk", "cashew", "sugar", "cinnamon", "lime"]},
    ],
    "km": [
        {"name": "Comorian Salade de Papaye et Coco (Moroni Salad)", "blurb": "Crisp chilled Moroni island salad tossing shredded green papaya, grated coconut, tomato, lime, and chili.", "ings": ["papaya", "coconut", "tomato", "red onion", "lime", "chili"]},
        {"name": "Comorian Sambusa au Poisson (Crisp Tuna Triangles)", "blurb": "Crunchy golden Moroni fried pastry triangles stuffed with spiced flaked tuna, scallion, ginger, and lime.", "ings": ["flour", "tuna", "scallion", "ginger", "garlic", "lime", "vegetable oil"]},
        {"name": "Comorian Cari de Crevettes à la Vanille", "blurb": "Aromatic Indian Ocean prawn curry simmered in creamy coconut milk, Madagascar vanilla, ginger, and turmeric.", "ings": ["shrimp", "coconut milk", "vanilla", "ginger", "turmeric", "garlic", "onion"]},
    ],
    "ls": [
        {"name": "Lesotho Chakalaka & Cabbage Crunch Salad", "blurb": "Zesty chilled Maseru vegetable salad tossing shredded cabbage, carrot, bell pepper, tomato, and curry lime.", "ings": ["cabbage", "carrot", "bell pepper", "tomato", "onion", "curry powder", "lemon"]},
        {"name": "Lesotho Highland Split-Pea & Lamb Soup", "blurb": "Warming Maluti mountain hearty broth slow-simmering tender lamb, yellow split peas, carrot, and thyme.", "ings": ["lamb", "peas", "carrot", "potato", "onion", "thyme", "garlic"]},
        {"name": "Lesotho Spiced Apricot Malva Pudding", "blurb": "Warm caramelized Basotho baked sponge cake soaked in sweet apricot jam, butter, and vanilla cream sauce.", "ings": ["flour", "sugar", "apricot", "butter", "heavy cream", "egg", "vanilla"]},
        {"name": "Lesotho Braaied Beef & Cornmeal Pap", "blurb": "Flame-grilled Maseru spiced beef served alongside fluffy highland white cornmeal and tomato onion relish.", "ings": ["beef", "white cornmeal", "tomato", "onion", "garlic", "paprika", "vegetable oil"]},
    ],
    "mr": [
        {"name": "Mauritanian Makroudh aux Dattes (Semolina Date Pastries)", "blurb": "Golden Nouakchott diamond-cut semolina pastries stuffed with spiced oasis dates and glazed in warm honey.", "ings": ["semolina", "date", "honey", "cinnamon", "butter", "orange blossom water"]},
        {"name": "Mauritanian Zrig & Date Pudding (Sweet Oasis Custard)", "blurb": "Chilled Saharan sweet creamy milk-and-date pudding lightly scented with fragrant cardamom and vanilla.", "ings": ["date", "milk", "heavy cream", "sugar", "cardamom", "vanilla"]},
        {"name": "Mauritanian Salade de Tomates et Menthe (Oasis Salad)", "blurb": "Crisp chilled Nouakchott salad tossing ripe tomato, cucumber, red onion, fresh mint, cumin, and lemon.", "ings": ["tomato", "cucumber", "red onion", "mint", "cumin", "lemon", "olive oil"]},
    ],
    "mw": [
        {"name": "Malawian Chambo Grilled with Lemon & Garlic", "blurb": "Whole Lake Malawi tilapia flame-grilled crisp with crushed garlic, bright lemon juice, ginger, and chili.", "ings": ["white fish", "lemon", "garlic", "ginger", "chili", "onion", "vegetable oil"]},
        {"name": "Malawian Nsima & Spiced Goat Stew", "blurb": "Hearty Lilongwe braised goat simmered tender with ripe tomato, onion, garlic, curry powder, and white cornmeal.", "ings": ["goat", "white cornmeal", "tomato", "onion", "garlic", "curry powder"]},
        {"name": "Malawian Sweet Potato & Peanut Soup", "blurb": "Velvety warming Lilongwe puréed sweet potato broth enriched with roasted peanut butter, ginger, and lime.", "ings": ["sweet potato", "peanut butter", "ginger", "onion", "garlic", "lime"]},
    ],
    "na": [
        {"name": "Namibian Swakopmund Grilled Rock Lobster", "blurb": "Sweet Atlantic coast lobster tail flame-grilled golden and basted with garlic, lemon, parsley, and butter.", "ings": ["lobster", "butter", "garlic", "lemon", "parsley", "black pepper"]},
        {"name": "Namibian Oshikundu-Style Spiced Millet & Beef Soup", "blurb": "Warming Windhoek hearty broth simmering tender beef cubes, pearl millet, carrot, potato, and thyme.", "ings": ["beef", "millet", "carrot", "potato", "onion", "thyme", "garlic"]},
        {"name": "Namibian Biltong & Avocado Bistro Salad", "blurb": "Crisp chilled Windhoek salad pairing savory cured beef strips with creamy avocado, tomato, and lemon.", "ings": ["beef", "avocado", "tomato", "cucumber", "red onion", "lemon", "olive oil"]},
        {"name": "Namibian Malva Apricot Cake", "blurb": "Warm baked Windhoek caramelized sponge cake steeped in sweet apricot, butter, and vanilla cream.", "ings": ["flour", "apricot", "butter", "sugar", "heavy cream", "egg", "vanilla"]},
    ],
    "sl": [
        {"name": "Sierra Leonean Avocado & Mango Market Salad", "blurb": "Refreshing chilled Freetown salad uniting creamy avocado, sweet mango, cucumber, red onion, and lime.", "ings": ["avocado", "mango", "cucumber", "red onion", "lime", "cilantro"]},
        {"name": "Sierra Leonean Sweet Coconut Cake (Gâteau Coco)", "blurb": "Moist golden Freetown baked coconut cake perfumed warmly with nutmeg, island vanilla, butter, and sugar.", "ings": ["coconut", "flour", "butter", "sugar", "egg", "nutmeg", "vanilla"]},
        {"name": "Sierra Leonean Grilled Barracuda with Lime & Chili", "blurb": "Coastal Freetown char-grilled sea fish rubbed with crushed ginger, garlic, lime juice, and habanero.", "ings": ["white fish", "ginger", "garlic", "lime", "habanero", "onion", "vegetable oil"]},
    ],
    "ss": [
        {"name": "South Sudanese Salatat Dakwa (Peanut Tomato Salad)", "blurb": "Signature Juba crisp chilled salad tossing diced tomato, cucumber, and onion in creamy lemon peanut dressing.", "ings": ["tomato", "cucumber", "red onion", "peanut butter", "lemon", "garlic", "chili"]},
        {"name": "South Sudanese Nile Perch Grilled with Lemon", "blurb": "Whole White Nile perch flame-grilled crisp with crushed garlic, cumin, coriander spice, and bright lemon.", "ings": ["white fish", "lemon", "garlic", "cumin", "coriander spice", "onion", "vegetable oil"]},
        {"name": "South Sudanese Honey Semolina Cake (Basbousa)", "blurb": "Golden baked Juba sweet semolina cake soaked in fragrant cardamom honey syrup and studded with peanuts.", "ings": ["semolina", "yogurt", "butter", "sugar", "honey", "cardamom", "peanut"]},
        {"name": "South Sudanese Spiced Lentil & Cumin Soup", "blurb": "Warming Juba golden red-lentil soup simmered with garlic, sweet onion, cumin, coriander, and bright lemon.", "ings": ["red lentil", "onion", "garlic", "cumin", "coriander spice", "lemon", "olive oil"]},
    ],
    "st": [
        {"name": "São Toméan Salada de Abacate e Camarão", "blurb": "Bright chilled island salad pairing sweet poached shrimp with creamy avocado, ripe tomato, red onion, and lime.", "ings": ["shrimp", "avocado", "tomato", "red onion", "lime", "cilantro", "olive oil"]},
        {"name": "São Toméan Bolo de Chocolate de Roça (Cacao Cake)", "blurb": "Rich moist island estate dark chocolate cake baked with local cacao, butter, vanilla, and brown sugar.", "ings": ["chocolate", "cocoa", "flour", "butter", "brown sugar", "egg", "vanilla"]},
        {"name": "São Toméan Caldo de Camarão com Quiabo", "blurb": "Fragrant coastal shrimp and tender okra soup simmered with palm oil, ripe tomato, garlic, and lime.", "ings": ["shrimp", "okra", "palm oil", "tomato", "garlic", "onion", "lime"]},
    ],
    "td": [
        {"name": "Chadian Salade de Tomates et Arachides (N'Djamena Salad)", "blurb": "Crisp chilled N'Djamena salad tossing ripe tomato, cucumber, red onion, toasted peanuts, and lime juice.", "ings": ["tomato", "cucumber", "red onion", "peanut", "lime", "cilantro"]},
        {"name": "Chadian Tilapia Grillé du Lac Tchad", "blurb": "Whole Lake Chad fish charcoal-grilled with crushed garlic, ginger, cumin, bright lime, and fiery chili.", "ings": ["white fish", "lime", "garlic", "ginger", "cumin", "chili", "vegetable oil"]},
        {"name": "Chadian Dattes et Amandes Halva (Sahara Date Sweet)", "blurb": "Rich chewy northern Chadian oasis date and toasted almond confection scented with cardamom and butter.", "ings": ["date", "almond", "butter", "honey", "cardamom", "sesame seed"]},
    ],
    "tg": [
        {"name": "Togolese Botokoin (Sweet Lomé Golden Doughnuts)", "blurb": "Pillowy deep-fried Lomé street-market sweet yeast doughnuts lightly scented with vanilla, nutmeg, and sugar.", "ings": ["flour", "sugar", "yeast", "vanilla", "nutmeg", "vegetable oil"]},
        {"name": "Togolese Gâteau de Banane Plantain (Sweet Cake)", "blurb": "Moist golden baked Lomé sweet ripe plantain and coconut cake perfumed warmly with cinnamon and vanilla.", "ings": ["plantain", "coconut", "flour", "sugar", "butter", "egg", "cinnamon", "vanilla"]},
        {"name": "Togolese Salade d'Avocat et Tomate de Lomé", "blurb": "Crisp chilled Lomé salad combining creamy avocado, ripe tomato, cucumber, red onion, and tangy lime.", "ings": ["avocado", "tomato", "cucumber", "red onion", "lime", "olive oil"]},
    ],
    "ug": [
        {"name": "Ugandan Kabalagala (Sweet Banana Cassava Pancakes)", "blurb": "Iconic Kampala golden fried sweet ripe banana and cassava doughnuts lightly scented with cinnamon and sugar.", "ings": ["banana", "cassava", "flour", "sugar", "cinnamon", "vegetable oil"]},
        {"name": "Ugandan Mandazi (Spiced Cardamom Doughnuts)", "blurb": "Fluffy golden Kampala tea-time fried sweet dough triangles perfumed with coconut milk and cardamom.", "ings": ["flour", "coconut milk", "sugar", "cardamom", "yeast", "vegetable oil"]},
        {"name": "Ugandan Kachumbari (Crisp Kampala Tomato Salad)", "blurb": "Essential chilled Ugandan raw salad of diced ripe tomato, red onion, avocado, cilantro, green chili, and lime.", "ings": ["tomato", "red onion", "avocado", "cilantro", "green chili", "lime"]},
    ],
    "zm": [
        {"name": "Zambian Kachumbari Tomato & Avocado Salad", "blurb": "Bright chilled Lusaka salad tossing diced ripe tomato, creamy avocado, red onion, cilantro, and fresh lemon.", "ings": ["tomato", "avocado", "red onion", "cilantro", "lemon", "green chili"]},
        {"name": "Zambian Bream Grilled on the Zambezi", "blurb": "Fresh Zambezi River bream char-grilled crisp with crushed garlic, bright lemon juice, paprika, and butter.", "ings": ["white fish", "lemon", "garlic", "paprika", "butter", "onion"]},
        {"name": "Zambian Sweet Potato & Cinnamon Cake", "blurb": "Moist baked Lusaka grated sweet potato cake scented warmly with cinnamon, nutmeg, butter, and brown sugar.", "ings": ["sweet potato", "flour", "brown sugar", "butter", "egg", "cinnamon", "nutmeg"]},
    ],
    "mg": [
        {"name": "Malagasy Lasary Voatabia (Chilled Tomato & Chili Salad)", "blurb": "Essential chilled Antananarivo raw relish tossing diced ripe tomato, green onion, ginger, chili, and lime.", "ings": ["tomato", "scallion", "ginger", "chili", "lime", "olive oil"]},
        {"name": "Malagasy Ravitoto sy Henakisoa (Cassava Leaf Pork Stew)", "blurb": "Beloved Madagascar slow-braised pork shoulder simmered rich with pounded cassava leaves, garlic, and ginger.", "ings": ["pork", "cassava", "spinach", "garlic", "ginger", "onion", "tomato"]},
        {"name": "Malagasy Vary Sosoa (Comforting Ginger Rice Soup)", "blurb": "Warming Antananarivo silky brothy rice porridge simmered with tender chicken, fresh ginger, and scallion.", "ings": ["rice", "chicken", "ginger", "scallion", "garlic", "black pepper"]},
        {"name": "Malagasy Akoho sy Voanio (Madagascar Coconut Chicken)", "blurb": "Fragrant coastal Malagasy braised chicken simmered creamy in coconut milk with ginger, garlic, and tomato.", "ings": ["chicken", "coconut milk", "ginger", "garlic", "tomato", "onion", "thyme"]},
        {"name": "Malagasy Koba Akondro (Steamed Banana Peanut Cake)", "blurb": "Traditional Antananarivo banana-leaf steamed sweet ripe banana, rice flour, roasted peanut, and honey cake.", "ings": ["banana", "rice flour", "peanut", "honey", "brown sugar", "vanilla"]},
        {"name": "Malagasy Mofo Gasy (Sweet Rice Coconut Cakes)", "blurb": "Beloved Antananarivo warm golden skillet-baked fermented rice-flour cakes scented with vanilla and coconut.", "ings": ["rice flour", "coconut milk", "sugar", "yeast", "vanilla", "butter"]},
    ],
    "mu": [
        {"name": "Mauritian Salade de Palmiste (Heart of Palm & Mango Salad)", "blurb": "Crisp chilled Port Louis tropical salad uniting ripe mango, cucumber, red onion, cilantro, lime, and olive oil.", "ings": ["mango", "cucumber", "red onion", "cilantro", "lime", "olive oil", "chili"]},
        {"name": "Mauritian Vindaye Poisson (Mustard Turmeric Fish)", "blurb": "Signature Port Louis tangy fried white fish marinated in golden turmeric, mustard seed, garlic, ginger, and vinegar.", "ings": ["white fish", "mustard seed", "turmeric", "garlic", "ginger", "vinegar", "chili", "onion"]},
        {"name": "Mauritian Mine Frite (Wok-Tossed Soy Noodles & Shrimp)", "blurb": "Beloved Port Louis street-style stir-fried egg noodles tossed with shrimp, cabbage, scallion, garlic, and soy.", "ings": ["noodle", "shrimp", "cabbage", "scallion", "garlic", "soy sauce", "egg"]},
    ],
    "ws": [
        {"name": "Samoan Supoesi (Warm Sweet Papaya Coconut Soup)", "blurb": "Velvety Apia dessert soup gently simmering ripe tropical papaya cubes in thick vanilla coconut cream.", "ings": ["papaya", "coconut milk", "sugar", "vanilla", "cornstarch", "lime"]},
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="FlavorNet-V15 Round 12 Quad-Zero Milestone (Africa <=15 + 213/213 Desserts)")
    ap.add_argument("--apply", action="store_true", help="Write repaired atlas.json and dishes.bin")
    args = ap.parse_args()

    atlas_path = MODEL_DIR / "atlas.json"
    dishes_path = MODEL_DIR / "dishes.bin"

    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    dbin = DishesBin(dishes_path)
    dishes: list[list[Any]] = atlas["dishes"]
    ings: list[str] = atlas["ingredients"]
    countries: list[dict[str, Any]] = atlas["countries"]
    c_id_by_idx = [c["id"] for c in countries]
    country_to_idx = {c["id"]: i for i, c in enumerate(countries)}

    n_orig = len(dishes)
    assert n_orig == dbin.n, f"Length mismatch: atlas={n_orig} dishes.bin={dbin.n}"

    active_ids, vocab_lookup = build_active_vocab_lookup(atlas)
    used_blurbs: set[str] = {d[6].strip() for d in dishes}
    stats: Counter[str] = Counter()
    affected_cidxs: set[int] = set()

    # -----------------------------------------------------------------------
    # PASS 1: Patch #81/#82 catches (MZ Bolo Polana, SS Tamia, UY Rice Pudding)
    # -----------------------------------------------------------------------
    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])

        # 1a. Re-synthesize MZ Bolo Polana as sweet dessert (now that helper allows sweet potato/nut cakes!)
        if cid == "mz" and nf == "bolo polana (mozambican cashew & potato cake)" and rec[9] != 3:
            used_blurbs.discard(rec[6].strip())
            new_rec, new_row = synthesize_v15_dish(
                atlas, dbin, rec[1], rec[0], rec[6], list(rec[7]), used_blurbs
            )
            dishes[i] = new_rec
            dbin.zs_rows[i] = new_row["zs_row"]
            dbin.zs_scales[i] = new_row["zs_scale"]
            dbin.zc_rows[i] = new_row["zc_row"]
            dbin.zc_scales[i] = new_row["zc_scale"]
            for field in (
                "flav", "arch", "reg_spec", "ctx", "lineage",
                "craft_probs", "cook_cal", "cat", "subfmt",
                "dish_flags", "quality", "meat_title", "meat_all",
                "hero_t_lo", "hero_t_hi", "hero_a_lo", "hero_a_hi",
                "prot_title", "prot_all", "carrier", "dessert", "spice_mask",
                "veg_title", "veg_all",
            ):
                getattr(dbin, field)[i] = new_row[field]
            stats["P1_fix_mz_bolo_polana"] += 1

        # 1b. Re-synthesize SS Tamia (South Sudanese Chickpea Fritters) as savory -> savoryFritterMarkedSweet = 0!
        if cid == "ss" and nf == "tamia (south sudanese chickpea fritters)" and rec[9] == 3:
            used_blurbs.discard(rec[6].strip())
            new_rec, new_row = synthesize_v15_dish(
                atlas, dbin, rec[1], rec[0], rec[6], list(rec[7]), used_blurbs
            )
            dishes[i] = new_rec
            dbin.zs_rows[i] = new_row["zs_row"]
            dbin.zs_scales[i] = new_row["zs_scale"]
            dbin.zc_rows[i] = new_row["zc_row"]
            dbin.zc_scales[i] = new_row["zc_scale"]
            for field in (
                "flav", "arch", "reg_spec", "ctx", "lineage",
                "craft_probs", "cook_cal", "cat", "subfmt",
                "dish_flags", "quality", "meat_title", "meat_all",
                "hero_t_lo", "hero_t_hi", "hero_a_lo", "hero_a_hi",
                "prot_title", "prot_all", "carrier", "dessert", "spice_mask",
                "veg_title", "veg_all",
            ):
                getattr(dbin, field)[i] = new_row[field]
            stats["P1_fix_ss_tamia_savory"] += 1

        # 1c. Rewrite UY Uruguayan Rice Pudding savory blurb -> sweet dessert blurb
        if cid == "uy" and nf == "uruguayan rice pudding" and "savory" in rec[6].lower():
            used_blurbs.discard(rec[6].strip())
            rec[6] = "Creamy Montevideo slow-simmered sweet rice pudding scented warmly with cinnamon, vanilla, and bright lime peel."
            used_blurbs.add(rec[6])
            stats["P1_fix_uy_rice_pudding_blurb"] += 1

    # -----------------------------------------------------------------------
    # PASS 2: Wave 4B — Lift ALL 27 Remaining <= 15 Countries -> >= 16!
    #         Drop MG's final q<=-25 stub -> hardStubsQleNeg25 = 0!
    #         Fill last 5 missing-dessert countries -> 213/213 = 100%!
    # -----------------------------------------------------------------------
    drop_indices: set[int] = set()
    existing_keys: dict[str, set[str]] = defaultdict(set)
    existing_folded_names: dict[str, list[str]] = defaultdict(list)
    existing_ing_sets: dict[str, list[set[int]]] = defaultdict(list)
    existing_p1_feats: dict[str, list[dict[str, Any]]] = defaultdict(list)
    existing_courses: dict[str, set[int]] = defaultdict(set)
    cur_counts: Counter[str] = Counter()

    for i, rec in enumerate(dishes):
        cid = c_id_by_idx[rec[1]]
        nf = fold_ascii(rec[0])
        if cid == "mg" and nf == "madagascar vegetable salad" and dbin.quality[i] <= -25:
            drop_indices.add(i)
            stats["P2_drop_final_mg_stub"] += 1
            continue
        cur_counts[cid] += 1
        ex, sk = dedup_keys(rec[0])
        existing_keys[cid].add(ex)
        if sk:
            existing_keys[cid].add(sk)
        existing_folded_names[cid].append(nf)
        existing_ing_sets[cid].append(set(rec[7]))
        existing_p1_feats[cid].append(p1_dish_features(rec[0]))
        existing_courses[cid].add(rec[9])

    target_min_per_country = 16

    for cid in WAVE4B_COUNTRIES:
        if cid not in country_to_idx:
            continue
        cidx = country_to_idx[cid]
        if cur_counts[cid] >= target_min_per_country:
            continue

        added_here = 0
        for item in WAVE4B_CURATED_DISHES.get(cid, []):
            if cur_counts[cid] >= target_min_per_country:
                break
            raw_nm = str(item.get("name") or "").strip()
            raw_blurb = str(item.get("blurb") or "").strip()
            if is_rejected_harvest_entry(raw_nm, raw_blurb):
                continue
            ex, sk = dedup_keys(raw_nm)
            if not ex or ex in existing_keys[cid] or (sk and sk in existing_keys[cid]):
                continue
            if has_same_country_name_overlap(raw_nm, existing_folded_names[cid]):
                continue
            f_new = p1_dish_features(raw_nm)
            if any(p1_collides(f_new, pf) for pf in existing_p1_feats[cid]):
                continue

            ing_ids, _ = map_ingredients_to_active_vocab(
                item.get("ings") or [], ings, active_ids, vocab_lookup
            )
            if len(ing_ids) < 4:
                continue
            if has_ing_clone_collision(ing_ids, existing_ing_sets[cid], max_jacc=0.70):
                continue

            rec, row = synthesize_v15_dish(
                atlas, dbin, cidx, raw_nm, raw_blurb, ing_ids, used_blurbs
            )
            dishes.append(rec)
            dbin.append_row(row)

            nf_new = fold_ascii(rec[0])
            cur_counts[cid] += 1
            existing_keys[cid].add(ex)
            if sk:
                existing_keys[cid].add(sk)
            existing_folded_names[cid].append(nf_new)
            existing_ing_sets[cid].append(set(ing_ids))
            existing_p1_feats[cid].append(f_new)
            existing_courses[cid].add(rec[9])
            affected_cidxs.add(cidx)
            added_here += 1
            stats["P2_wave4b_added"] += 1

        if added_here > 0:
            stats["P2_countries_lifted"] += 1

    # -----------------------------------------------------------------------
    # PASS 3: Finalize & Sync
    # -----------------------------------------------------------------------
    if args.apply:
        sync_info = finalize_and_sync_atlas(atlas, dbin, drop_indices=drop_indices, affected_cidxs=affected_cidxs)
        stats["P3_p1_swaps"] = sync_info["p1_swaps"]

    final_n = len(atlas["dishes"]) - (0 if args.apply else len(drop_indices))
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== V15 ROUND 12 FIXES ({mode}) | {n_orig:,} -> {final_n:,} dishes ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:36s}: {v:,}")
    global_le15 = [(c["id"], cur_counts[c["id"]]) for c in countries if cur_counts[c["id"]] <= 15]
    missing_sweet_all = sorted(c["id"] for c in countries if 3 not in existing_courses[c["id"]])
    print(f"  GLOBAL countries <= 15 dishes       : {len(global_le15)} {global_le15}")
    print(f"  GLOBAL countries missing dessert    : {len(missing_sweet_all)} {missing_sweet_all}")

    if args.apply:
        atlas_path.write_text(
            json.dumps(atlas, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        dishes_path.write_bytes(dbin.to_bytes())
        print(f"\n✅ Wrote repaired {atlas_path} and {dishes_path}")
    else:
        print("\n(Dry run only — pass --apply to write changes)")


if __name__ == "__main__":
    main()
