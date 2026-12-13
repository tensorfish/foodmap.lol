#!/usr/bin/env python3
"""Review V15 diet, ingredient and dish-family repairs; pass --apply to update the local bundle."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from clean_dataset_v14 import (
    CAT_IDX, FMT_DEFAULT_CARRIER, SPICE_COMBO_PATTERNS, VEG_PRODUCE_PATTERNS,
    DishesBin, compute_mask, fold_ascii, rebuild_craft_probs,
)
from v15_ingest_helper import (
    MEAT_PROT_BITS, MEAT_STOCK_OR_SAUCE_INGS, V15_MEAT_HERO_PATTERNS, V15_PROTEIN_PATTERNS,
    classify_dessert_mask_v15, compute_dish_hero_masks,
)
from v15_round26_category_manifold_and_ctx import compute_centroids, dot, normalize

MODEL_DIR = Path(__file__).resolve().parents[1] / 'app/public/model'

# Match whole vocabulary entries, never fragments of dish names (e.g. lamb cake,
# coconut meat, goat cheese, kidney beans). Stocks, fats and gelatine affect diet
# even when they are not the primary protein and must not change a dessert's base.
ANIMAL_DERIVATIVES = MEAT_STOCK_OR_SAUCE_INGS | {
    'gelatin', 'belacan', 'pork fat', 'tail fat', 'anchovy sauce', 'beef dripping',
    'worcestershire', 'worcestershire sauce', 'au jus', 'squid ink',
}
# Vocabulary omitted by the V15 protein regexes, mapped to existing DSH9 groups.
PROTEIN_GROUP = {
    'suckling pig': 'pork', 'chicharron': 'pork', 'chourico': 'sausage',
    'whitebait': 'fish', 'mentaiko': 'fish', 'milkfish': 'fish', 'kipper': 'herring',
    'hake': 'white fish', 'whiting': 'white fish', 'rockfish': 'fish', 'marlin': 'fish',
    'caviar': 'fish', 'red caviar': 'fish', 'sea urchin': 'seafood', 'abalone': 'seafood',
    'cockle': 'clam', 'kangaroo': 'venison', 'tri-tip': 'beef', 'tripe': 'beef',
    # Standard Worcestershire contains anchovies unless explicitly substituted.
    'worcestershire sauce': 'anchovy', 'worcestershire': 'anchovy',
}
CHOCOLATE = re.compile(r'\b(chocolate|cocoa|cacao)\b', re.I)
DAIRY = re.compile(r'cheese|cream|milk|butter|yogurt|parmigiano|parmesan|pecorino|mozzarella|ricotta|burrata|cheddar|gruyere|provolone|feta|fontina|mascarpone|brie|gouda')

# Specific missing ingredients supported by the title or description. Use the
# generic meat slot when no species is specified, not a union of possible meats.
MISSING = {
    'caribou': ['in Caribou Bhajee'],
    'meat': ['pk Sindhi Biryani', 'pk Sindhi Pulao', 'kr Japchae', 'it Pasta alla Genovese',
             'gr Giouvetsi', 'ru Skoblyanka', 'cl Chorrillana', 'bo Ají de Lentejas',
             'gy Pepperpot on Christmas Morning', 'tr Kagit Kebabi'],
    'beef': ['us Pipikaula', 'cl Churrasco a Lo Pobre', 'cl Churrasco, Chilean', 'ec Ecuadorian Churrasco',
             'co Arepa de Huevo', 'gr Grecian Skillet Rib Eyes', 'mx Prime Rib Tacos', 'mx Bistec Con Chiles Verdes',
             'us Grilled Soy-Tamarind Denver Steaks', 'es Pot Roast Seville', 'us Pennsylvania Dutch Pot Roast',
             'ca Calgary Pot Roast'],
    'ground beef': ['us Philly Dill Cheeseburger'],
    'tri-tip': ['us Southwestern Tri-Tip Roast', 'us Hoisin-Marinated Tri-Tip Roast',
                'us Harissa-Crusted Tri-Tip Roast', 'us Original Santa Maria Style BBQ'],
    'pork': ['ee Mulgipuder', 'us North Carolina Chopped Bbq', 'dm Breadfruit Oil Down with Pigtail and Dasheen Bush Leaves'],
    'pork rib': ['ky Cayman Brac Baby Backs'],
    'ham': ['ca Soupe aux Pois'],
    'blood sausage': ['kn Black Pudding with Caramelized Onion'],
    'sausage': ['be Green Cabbage Stoemp With Sausages', 'es Pintxos de Salchicha con Salsa de Yoghurt',
                'us Chicago Corn Dogs Bites', 'us Chicago Style Corn Dog', 'us Philly Frank', 'je Guernsey Bean Jar'],
    'chicken': ['mx Sour-Orange Yucatan Chickens', 'mx Cornish Game Hens Acapulco', 'bb Bajan Roast Game Hens'],
    'kangaroo': ['au Kangaroo Tail and Chickpea Soup'],
    'pigeon': ['bs Bahamas Dove'],
    'geoduck': ['us Pan-Asian Geoduck Scaloppine', 'us Geoduck and Mushroom Salad'],
    'white fish': ['pt Alentejo Bread Codfish Soup', 'pt Algarve Oven-Baked Codfish With Cauliflower',
                   'us Cajun Blackened Redfish', 've Margariteno Style Dogfish'],
    'smoked fish': ['us Truro Smoked Bluefish Pate'],
    'shrimp': ['my Pasembur', 'us Sc Frogmore Stew'],
    'crab': ['es Txangurro a la Donostiarra'],
    'mackerel': ['jm Jamaican Rundown'],
    'gelatin': ['de Bavarian Cream'],
    'beef stock': ['fr French Onion Soup', 'pl Barszcz Czerwony'],
}

# V15 profiles: format, category, archetype, lineage, course, craft, techniques.
# The atlas has a single shared hearth-bread/flatbread category, not a bread-only one.
BREAD = (5, 'flatbread_pizza_pancake', 'flatbread_pizza', 'savory_topped_flatbread', 0, 5, (15, 5))
GRIDDLE = (5, 'flatbread_pizza_pancake', 'flatbread_pizza', 'savory_crepe_pancake', 0, 1, (3,))
POCKET = (6, 'dumpling_filled', 'stuffed_pastry_pie', 'baked_savory_pie_gratin', 0, 5, (18, 5))
ROLL = (4, 'wrap_taco_sandwich', 'taco_wrap_roll', 'wrapped_taco_roll', 0, 1, (18,))
CRISP = (8, 'crisp_fried', 'fried_crispy_cutlet', 'street_chaat_crispy_snack', 0, 3, (7,))
CURRY = (0, 'curry_stew_braise', 'rich_curry_stew', 'rich_spiced_braised_curry', 0, 6, (21, 0))
DIP = (12, 'dip_small_plate', 'dip_mezze_spread', 'dip_mezze_spread', 2, 0, (11,))
SALAD = (11, 'fresh_salad', 'fresh_salad_slaw', 'herb_fresh_salad', 2, 0, (17,))
RICE = (3, 'rice_grain_dish', 'rice_pilaf_biryani', 'spiced_aromatic_rice_feast', 1, 6, (0, 8))
SOUP = (1, 'soup_broth', 'clear_soup_broth', 'warming_winter_stew_soup', 1, 4, (0,))
SWEET_BREAD = (15, 'dessert_sweet', 'sweet_cake_tart', 'sweet_breakfast_bakery', 3, 5, (15, 5))
CONFECTION = (15, 'dessert_sweet', 'cookie_confection', 'cookie_tea_biscuit', 3, 0, (22, 18))
FRIED_SWEET = (15, 'dessert_sweet', 'sweet_fried_pastry', 'fried_sweet_dough', 3, 3, (7,))


def repair(atlas, db):
    rows = atlas['dishes']
    if atlas['v'] != 15 or db.n != len(rows):
        raise ValueError('Expected an aligned V15 atlas and dishes.bin')
    countries = [c['id'] for c in atlas['countries']]
    names = atlas['ingredients']
    vocab = {name: i for i, name in enumerate(names) if atlas['ingCounts'][i]}
    keys = {f'{countries[d[1]]} {d[0]}': i for i, d in enumerate(rows)}
    arch = {x['id']: i for i, x in enumerate(atlas['archetypes'])}
    lineage = {x: i for i, x in enumerate(atlas['lineages'])}
    changed_cat = {}
    ingredients_changed = set()
    stats = Counter()

    def change(key, profile=None, *, base=None, add=(), remove=(), blurb=None, minutes=None,
               lane=None, tech=None, family=None, veg=None):
        i = keys[key]
        d = rows[i]
        if profile:
            fmt, cat, archetype, lin, course, craft, techniques = profile
            if db.cat[i] != CAT_IDX[cat]:
                changed_cat[i] = db.cat[i]
                db.cat[i] = CAT_IDX[cat]
                db.subfmt[i] = 0  # old category-specific subtype no longer applies
            if d[9] != 3 and course == 3:
                base = 7
                db.flav[i][5] = round(0.72 * 255)
                db.flav[i][3] = round(0.22 * 255)
                db.ctx[i][5] = round(0.9 * 255)
            db.arch[i] = arch[archetype]
            d[2], d[9] = fmt, course
            db.dish_flags[i] = (db.dish_flags[i] & ~3) | (course == 3) | (2 if profile == DIP else 0)
            db.carrier[i] = FMT_DEFAULT_CARRIER[fmt]
            family = family or lin
            lane = craft if lane is None else lane
            tech = tech or techniques
        if family:
            db.lineage[i] = lineage[family]
        if lane is not None and d[10] != lane:
            d[10] = lane
            db.craft_probs[i] = rebuild_craft_probs(db.craft_probs[i], lane)
        if tech:
            d[8] = list(tech)
        if minutes is not None:
            d[4] = db.cook_cal[i] = minutes
        if base is not None:
            d[3] = base
        if blurb:
            d[6] = blurb
        if veg is not None:
            d[5] = veg
        if add or remove:
            ids = [j for j in d[7] if names[j] not in remove]
            for x in add:
                if vocab[x] not in ids:
                    ids.append(vocab[x])
            if ids != d[7]:
                d[7] = ids
                ingredients_changed.add(i)

    for food, entries in MISSING.items():
        for key in entries:
            change(key, add=(food,))
    for key in keys:
        if 'soppressata' in key.lower():
            change(key, add=('salami',))
    change('ru Rassolnik', SOUP, add=('meat', 'pearl barley', 'pickled cucumber'), remove=('cucumber',))
    change('ru Skoblyanka', add=('potato', 'mushroom'))
    change('es Txangurro a la Donostiarra', add=('onion', 'leek'), family='coastal_fish_stew')
    change('pt Alentejo Bread Codfish Soup', add=('bread',), blurb='Portuguese garlic and cilantro broth poured over bread and flaked salt cod, topped with egg.')
    change('jm Jamaican Rundown', family='coastal_fish_stew')
    change('je Guernsey Bean Jar', (10, 'curry_stew_braise', 'braised_legume_dal', 'legume_comfort_stew', 0, 6, (23,)),
           add=('pork',), blurb='Slow-cooked Channel Islands haricot beans with pork, sausage, onion and bay leaf.')
    change('us Truro Smoked Bluefish Pate', DIP, blurb='A Cape Cod spread of smoked bluefish, cream cheese, lemon and horseradish.')
    change('us Cajun Blackened Redfish', (13, 'grilled_roasted_seared', 'seafood_stew_roast', 'wok_glaze_stirfry', 0, 1, (3,)),
           blurb='Louisiana redfish seared in a hot skillet with butter, cayenne, garlic and black pepper.')
    change('mx Cornish Game Hens Acapulco', (14, 'grilled_roasted_seared', 'roasted_meat_poultry', 'roasted_feast_poultry', 0, 5, (4,)))
    change('nz Whitebait Fritters', CRISP, minutes=25,
           blurb='New Zealand whitebait folded into a light egg batter and fried in small, crisp-edged rounds.')
    change('us Chicago Corn Dogs Bites', CRISP, add=('sausage',))
    change('us Chicago Style Corn Dog', CRISP, add=('sausage', 'cornmeal'), blurb='A cornmeal-battered sausage fried until golden and served with mustard and sport peppers.')
    change('us Philly Dill Cheeseburger', ROLL, lane=2, tech=(6, 18), add=('bread',))
    change('us Vegetarian Cincinnati Chili', blurb='Kidney bean chili over pasta. The listed Worcestershire sauce may contain anchovies.')
    change('fr French Onion Soup', SOUP, tech=(3, 0, 5),
           blurb='Caramelized onions simmered in beef stock and white wine under a crust of toasted bread and Gruyère.')
    change('dz Chlada Felfel (Algerian Roasted Pepper Salad)', SALAD, tech=(19, 17), minutes=30)
    change('in Unni Appam', FRIED_SWEET, add=('rice', 'sesame seed'))
    change('in Baked Palak Ki Mathri',
           (14, 'crisp_fried', 'fried_crispy_cutlet', 'street_chaat_crispy_snack', 2, 5, (5,)),
           blurb='Crisp Indian spinach crackers made from flour and semolina, seasoned with ajwain and baked with ghee.')
    change('ba Tarhana', SOUP, tech=(15, 0), family='fermented_sour_stew')
    change('il Sambusk Stuffed with Feta Cheese and Eggplant', POCKET,
           blurb='Small baked yeast dough pockets filled with eggplant, feta, bell pepper and zaatar.')
    change('hr Croatian Salenjaci', (15, 'dessert_sweet', 'sweet_cake_tart', 'nut_honey_layered_pastry', 3, 5, (18, 5)),
           blurb='Flaky Croatian pastries made with a rich pork-fat dough and filled with walnuts.')
    change('th Grilled Thai Curry Beef Roll', ROLL, lane=2, tech=(6, 18),
           blurb='Thai curry-marinated beef grilled and rolled with rice noodles, carrot and crisp cucumber.')
    change('in Samosa', add=('flour', 'potato', 'peas', 'onion'), blurb='Crisp triangular pastry filled with spiced potato, peas and onion, fried until golden.')
    change('in Awadhi Style Kathal Ke Kebab', add=('green jackfruit',))
    change('jm Jamaican Red Peas Soup Without Meat', blurb='Jamaican kidney bean soup simmered with coconut milk, root vegetables, thyme and dumplings.')
    change('bh Muhammar', RICE, blurb='Bahraini sweet rice perfumed with cardamom, saffron and rose water and enriched with ghee.')
    change('de Berliner', FRIED_SWEET, add=('vegetable oil',), blurb='A round yeast doughnut fried in oil, filled with raspberry jam and dusted with sugar.')
    change('fr Migliacci', BREAD, base=4, add=('goat cheese',), remove=('goat',), veg=1,
           blurb='Corsican yeasted flatbreads baked with fresh goat cheese, milk and egg.')
    change('mc Monegasque Fougasse', SWEET_BREAD, remove=('beef',), veg=1,
           blurb='Monaco’s sweet festive bread scented with orange blossom and anise and decorated with almonds.')
    change('us Meatless Chicken Fried Steak', CRISP, base=5, veg=1,
           blurb='A meatless mushroom cutlet seasoned with thyme and cayenne, breaded and fried until crisp.')
    for key in ['in Rajasthani Hare Chana Halwa', 'de Frankfurter Kranz', 'us Frango Mint Pie', 'us Frango Mint Dessert']:
        change(key, veg=1)
    change('de Frankfurter Kranz', family='festive_holiday_cake_bread')
    for key in ['us Frango Mint Pie', 'us Frango Mint Dessert', 'us Frango Mint Cheesecake']:
        change(key, add=('chocolate', 'mint'), family='chocolate_dark_cake')

    for title, text in {
        'jp Hokkaido Milk Rolls': 'Soft Japanese bread rolls baked from yeasted dough enriched with milk, cream, egg and butter.',
        'jp Hokkaido Milk Bread': 'A soft Japanese milk loaf with a fine, feathery crumb and a golden crust.',
        'kg Gokaya': 'A soft Kyrgyz yeast bread enriched with butter and lightly sweetened with sugar.',
        'it Tortano': 'A Neapolitan ring of savory bread rolled around cured meats and black pepper.',
        'it Treccia Salata': 'Italian braided bread made with yeast and potato dough, zucchini and eggplant.',
        'it Pane Pugliese': 'Rustic Puglian yeast bread with a crisp crust and airy crumb.',
        'it Schiacciatine Alle Verdure e Fiori di Zucca Ripieni': 'Small Italian flatbreads with vegetables, cheese and anchovies.',
        'fr Salted Kougelhopf': 'Alsatian savory ring bread made with a rich yeast dough, bacon and walnuts.',
        'be Flamiche with Maroilles': 'A northern yeast-dough tart baked with Maroilles cheese and crème fraîche.',
        'ru Ural Potato Vatrushki': 'Small open Russian buns with a buttery potato filling baked into the center.',
        'by Smazhenka': 'Belarusian open-faced bread baked with sausage, mushrooms, tomato and melted cheese.',
        'lt Lithuanian Challah': 'Soft braided Lithuanian yeast bread enriched with eggs and butter.',
        'cz Bohemian Houska': 'A braided Bohemian bread roll with milk, butter, raisins and lemon zest.',
        'ge Kubdari': 'A Georgian bread filled with spiced beef, pork, onion and cilantro and baked until golden.',
        'am Armenian Bread Matnakash': 'A traditional Armenian leavened loaf with a ridged golden crust and soft crumb.',
        'cu Cuban Rolls': 'Golden Cuban bread rolls made from lightly sweetened yeast dough with butter.',
        'qa Cheese Bites': 'Small Qatari baked yeast rolls with feta and yogurt in the dough.',
    }.items():
        change(title, BREAD, blurb=text, base=6 if rows[keys[title]][3] == 5 else None)
    change('jp Hokkaido Milky Loaf', SWEET_BREAD, blurb='A lightly sweet Japanese bakery loaf enriched with milk, egg and cream.')
    for key in ['ge Khachapuri Adjaruli', 'ge Imeruli Khachapuri', 'ge Osuri Khachapuri', 'ge Svaneti Khachapuri']:
        change(key, BREAD, base=4)
    change('km Mkatra Foutra', GRIDDLE, base=6, tech=(15, 3), add=('sesame seed',),
           blurb='Comorian coconut milk flatbread sprinkled with sesame and cooked on a hot griddle.')
    change('be Flamiche with Maroilles', add=('cheese',))
    change('gb Scottish Oatcakes', BREAD, base=6, tech=(5,))
    change('us North Carolina Sour Cream Corn Bread', BREAD, base=6, tech=(5,), add=('sour cream',))
    change('ca Montreal Cheese Bagels', BREAD, base=6, tech=(5,))
    change('np Tingmo', BREAD, base=6, lane=4, tech=(18, 8), family='steamed_leaf_wrapped')
    change('it Ligurian Focaccia', BREAD)
    change('es Catalan Tomato Bread with Spanish Anchovies',
           (5, 'flatbread_pizza_pancake', 'flatbread_pizza', 'savory_topped_flatbread', 2, 2, (6,)),
           blurb='Grilled Catalan bread rubbed with garlic and ripe tomato, drizzled with olive oil and topped with anchovies.')
    change('fr French Onion Tart Pissaladiere', BREAD, base=6, tech=(3, 5),
           blurb='Niçoise flatbread baked with sweet caramelized onions, anchovies and olives.')
    for key, text in {
        'in Stuffed Palak Paneer Paratha': 'Indian whole-wheat griddle bread stuffed with spinach, paneer and cumin.',
        'in Pal Appam': 'A lacy rice flour pancake cooked from fermented batter with a soft center and crisp edges.',
        'in Pesarattu': 'A South Indian griddle crepe of ground mung beans, rice, ginger and green chili.',
        'lk Sri Lankan Hoppers': 'Bowl-shaped Sri Lankan pancakes made from fermented rice flour and coconut milk batter.',
        'it Tigelle Montanare': 'Small round Italian yeast breads cooked between hot plates until lightly browned.',
        'it Crescentine O Tigelle': 'Thick Emilian griddle breads with milk and olive oil in the yeasted dough.',
        'no Lefse': 'Thin Norwegian potato flatbread rolled out with flour and lard and cooked on a griddle.',
        'no Cream Lefse': 'Norwegian griddle flatbread enriched with cream, butter and eggs.',
        'no Norwegian Potato Lefse': 'Soft Norwegian potato flatbread rolled thin and browned on a hot griddle.',
        'no Lefse with Lingonberry Cream Cheese': 'Soft potato flatbread cooked on a griddle and spread with tart berry cream cheese.',
        'ru Blini with Caviar': 'Small Russian buttermilk pancakes topped with salmon roe, cream and dill.',
        'ru Potato Blini with Caviar': 'Tender potato pancakes topped with caviar and a little horseradish cream.',
    }.items():
        change(key, GRIDDLE, blurb=text)
    change('it Tigelle Montanare', add=('flour',))
    change('in Pesarattu', add=('mung bean',))
    for key in ['vn Banh Xeo', 'vn Bánh Khọt', 'gb Scottish Crumpets', 'nl Spinach Poffertjes', 'bt Khule (Bhutanese Buckwheat Griddle Pancakes)']:
        change(key, GRIDDLE)
    for key, text in {
        'in Paneer Bread Balls': 'Baked bread balls stuffed with potato, paneer, cumin and garam masala.',
        'in Bread Filled with Potato Curry': 'Indian bread filled with spiced potato and lentil curry, brightened with dried mango.',
        'in Achari Paneer Mini Bread Bowl With Cheesy Twist': 'Small bread bowls filled with spiced paneer, peppers and melted mozzarella.',
        'tw Taiwan Coffin Bread': 'A Tainan bread box with a crisp lid enclosing a creamy chicken and mushroom filling.',
    }.items():
        change(key, POCKET, add=('bread',), blurb=text)
    for key, text in {
        'pk Bun Kabab': 'A spiced beef patty tucked into a soft bun with onions, chilies and fresh herbs.',
        'cn Chinese Pork Belly Bun': 'Soy-braised pork belly seasoned with star anise and ginger and served inside a soft bun.',
        'cn Braised Pork Belly Bun': 'A soft bun filled with soy-braised pork belly, garlic, shallot and cilantro.',
        'us Dungeness Crab Roll': 'Sweet Dungeness crab with celery and lemon tucked into a soft bread roll.',
        'us Connecticut Lobster Rolls': 'Warm lobster tossed with butter and lemon and served in a toasted split roll.',
        'us Lobster & Shrimp Rolls': 'A seafood sandwich filled with lobster and shrimp, fresh herbs and lime.',
        'mx Pambazo': 'A chili-dipped Mexican sandwich filled with potato, chorizo, lettuce and crumbled cheese.',
        'mc Pan Bagnat': 'A pressed Niçoise sandwich of tomato, olives, anchovies and olive oil in crusty bread.',
    }.items():
        change(key, ROLL, blurb=text, add=('bread',), lane=6 if key.startswith('cn ') else 1,
               tech=(1, 18) if key.startswith('cn ') else (18,))
    change('cn Beef Roll', ROLL, lane=6, tech=(1, 18), add=('flour',),
           blurb='Chinese flatbread wrapped around sliced braised beef and scallions.')
    change('tw Taiwanese Beef Rolls', ROLL, lane=6, tech=(1, 18), add=('flour',),
           blurb='Taiwanese scallion pancakes rolled up with soy-braised beef and aromatic spices.')
    for key, text in {
        'us Seattle Roll': 'A chilled sushi roll with salmon, rice, cucumber, avocado and cream cheese.',
        'us Spicy Seattle Tuna Rolls': 'Tuna sushi rolls with short-grain rice, nori, sesame and fiery chili.',
        'ru Cucumber Roll with Salmon Roe': 'Thin ribbons of cucumber wrapped around salmon, crème fraîche and salmon roe.',
    }.items():
        change(key, ROLL, lane=0, minutes=25, blurb=text)
    for key, text in {
        'lv Piragi Latvian Bacon Rolls': 'Small Latvian yeast rolls baked around a filling of bacon, ham and onion.',
        'cz Ham And Cheese Kolache Pockets': 'Czech yeast dough pockets enclosing ham and cheddar, baked until golden.',
        'us Houston Ham And Cheese Kolaches': 'Texan breakfast rolls filled with ham and Gruyère and baked until golden.',
        'md Moldovan Placintas': 'Traditional Moldovan pastry pockets enclosing a soft ricotta and egg filling.',
        'ar Cheese Roll with Mussels': 'Patagonian yeast dough rolled around mussels and cheese and seasoned with oregano.',
    }.items():
        change(key, POCKET, blurb=text)
    for key, text in {
        'se Swedish Cardamom Braids': 'Swedish sweet braided yeast bread scented with cardamom and cinnamon.',
        'sk Slovak Nut Roll': 'A Slovak sweet yeast loaf rolled around a rich nut filling.',
        'md Moldavian Buns': 'Soft Moldovan yeast buns filled with ricotta, raisins and fragrant orange.',
        'gb Devonshire Splits': 'Tender Devon bread rolls split open and filled with cream, then dusted with sugar.',
    }.items():
        change(key, SWEET_BREAD, blurb=text)
    change('de Berlin Buns', FRIED_SWEET, blurb='Soft German fried buns made from yeast dough enriched with butter, milk and egg.')
    change('cz Kynute Knedliky', (6, 'dumpling_filled', 'dumpling', 'silk_road_dumpling', 0, 4, (10,)),
           blurb='Czech yeast-raised dumplings made with flour, milk and egg and gently boiled until fluffy.')
    for key, text in {
        'lk Sri Lankan Fish Rolls': 'Breaded Sri Lankan rolls stuffed with tuna, leek, carrot and chili, fried until golden.',
        'it Panzerotti di Ricotta e Mozzarella': 'Fried Italian yeast dough pockets filled with ricotta, mozzarella and pecorino.',
        'hu Potato Lángos': 'Hungarian fried potato flatbread with a golden crust, rubbed with garlic.',
        'in Sweet Potato Fries': 'Sweet potato fries seasoned with cumin, cardamom and garam masala.',
        'us Garlic Fries': 'Golden potato fries tossed with garlic, thyme and black pepper.',
        'fr Duck Fat Fries': 'Potato fries cooked in duck fat and finished with truffle.',
        'us Pimento Cheese Chili Fries': 'Crisp fries topped with creamy pimento cheese, jalapeño and chili.',
        'gy Guyanese Pholourie': 'Golden split pea fritters seasoned with garlic, turmeric and habanero.',
        'gy Guyanese Bara': 'Guyanese fried split pea bread with scallion, turmeric and fresh herbs.',
        'tt Saltfish Buljol Saheena Bites': 'Fried Trinidadian spinach and split pea bites served with seasoned saltfish.',
        'dk Danish Breaded Pork Patties': 'Breaded Danish pork patties fried in butter until crisp and golden.',
        'co Cachama Breaded in Fariña': 'Colombian fish coated in cassava meal and fried until crisp.',
        'gq Tortilla de Yuca Frita': 'A fried cassava and egg cake with onion and a crisp golden edge.',
    }.items():
        change(key, CRISP, minutes=30, blurb=text)
    change('tt Pholourie', CRISP, add=('split peas',), minutes=30)
    change('es Tortillitas de camarones', CRISP)
    change('in Monaco Biscuit Canapes', DIP, minutes=15, tech=(17,), blurb='Indian canapés of crisp biscuits topped with cucumber, carrot, cheese and chaat masala.')
    change('us Green Goddess', DIP, minutes=12, blurb='A creamy American dressing of mayonnaise, anchovies, parsley, tarragon and chives.')
    change('us Green Goddess Avocado', DIP, minutes=15, blurb='Creamy avocado dressing blended with anchovies, lemon, garlic, parsley and tarragon.')
    change('us Green Goddess Green Beans', SALAD, minutes=22, tech=(10, 17), blurb='Tender green beans tossed in a creamy parsley, anchovy and lemon dressing.')
    change('fr Black Olive Tapenade', DIP, minutes=15)
    change('jp Kyoto Style Okra with Mashed Tofu', SALAD, minutes=18, tech=(10, 17),
           blurb='Blanched okra tossed gently with mashed silken tofu, sesame and soy sauce.')
    change('jp Hijiki Rice', RICE, blurb='Japanese rice steamed with hijiki seaweed, shiitake, carrot, soy sauce and mirin.')
    for key in ['th Chiang Mai Noodles', 'th Chiang Mai Beef Noodles']:
        change(key, (1, 'noodle_soup', 'noodle_soup', 'warming_noodle_broth', 1, 4, (0, 10)), add=('egg noodle',))
    change('in Paneer Kofta Curry', CURRY, tech=(7, 21, 0), blurb='Fried paneer dumplings simmered in an aromatic yogurt curry with ginger and garam masala.')
    change('in Paneer Gassi', CURRY, blurb='A coastal Indian curry of paneer simmered with coconut milk, coriander, cumin and curry leaves.')
    change('de Thüringer Rostbratwurst', (7, 'grilled_roasted_seared', 'grilled_skewer_bbq', 'skewered_charcoal_bbq', 0, 2, (6,)),
           blurb='Thuringian pork sausage seasoned with caraway, marjoram and garlic, grilled and served with mustard.')
    change('ru St. Petersburg Pork Chops', family='wok_glaze_stirfry')
    change("us Calabacitas Guisada'", (13, 'grilled_roasted_seared', 'roasted_meat_poultry', 'roasted_veg_medley', 0, 1, (3, 0)),
           blurb='Zucchini cooked gently with onion, garlic and tomato in a skillet and finished with cheddar.')
    change('de Käsespätzle', base=4, tech=(10, 3), blurb='Tender German egg noodles tossed with melted Gruyère and topped with browned onions.')
    for key in keys:
        if 'Beshbarmak' in key:
            change(key, (2, 'dry_noodle_pasta', 'dry_pasta', 'warming_noodle_broth', 1, 4, (0, 10)), add=('noodle',))

    for key, text in {
        'ca Nanaimo Bars': 'Chilled no-bake bars with a cocoa, walnut and coconut crumb base, creamy filling and chocolate top.',
        'ca Nanaimo Bar': 'A no-bake British Columbia confection with a nutty coconut base, vanilla cream and chocolate top.',
        'ca Mint Nanaimo Bars': 'No-bake Canadian bars with a crumb base, mint cream and a firm chocolate topping.',
        'ca Cherry Nanaimo Bars': 'Chilled Canadian bars with a cocoa-coconut base, cherry filling and a chocolate topping.',
    }.items():
        change(key, CONFECTION, minutes=30, blurb=text)
    change('ca Mint Nanaimo Bars', add=('mint',))
    change('ee Estonian Kohuke (Chocolate-Glazed Vanilla Curd Bar)', CONFECTION)
    change('br Cupuaçu Mousse with Chocolate', remove=('pasta',), blurb='Airy Brazilian mousse of tart cupuaçu pulp and whipped cream finished with rich chocolate.')
    change('br Mousse de Cupuaçu', remove=('cocoa',), tech=(22,), blurb='A chilled Brazilian fruit mousse made from tangy cupuaçu pulp, milk and cream.')
    change('br Brigadeiro', add=('condensed milk',), remove=('milk',))
    change('mx Mole Poblano', blurb='A rich Mexican sauce of dried ancho and pasilla chilies, tomatoes, spices and cocoa.')
    change('hu Dobos Torte', add=('caramel',), family='chocolate_dark_cake')
    change('at Vienna Chocolate Bars', family='chocolate_dark_cake')
    change('be Chocolate Terrine With Speculoos', family='creamy_chilled_custard', lane=0, minutes=30, tech=(18, 22),
           blurb='A chilled Belgian chocolate terrine with crunchy speculoos biscuits and warm cinnamon.')
    change('us Cincinnati Chili Dogs with Chocolate', ROLL, add=('sausage', 'bread'), lane=6, tech=(0, 18),
           blurb='Hot dogs nestled in buns and topped with Cincinnati beef chili scented with cinnamon and chocolate.')
    change('gt Rellenitos de Plátano', FRIED_SWEET, blurb='Sweet mashed plantains filled with black beans, chocolate and cinnamon, then fried until golden.')
    for key, text in {
        'it Panettone': 'A tall Italian holiday bread enriched with butter, egg yolks, vanilla and orange.',
        'it Sfogliatelle Facili': 'Flaky Italian pastries with a sweet milk and egg yolk filling scented with lemon.',
        'it Pastiera Alle Nocciole e Cacao': 'An Italian tart filled with cocoa, ricotta, chocolate and hazelnuts.',
        'es Tarta de Queso y Pistachos': 'Spanish cheese tart with cream, egg and crunchy pistachios.',
        'us Hawaiian Napoleon': 'Pineapple and coconut cream fill sheets of crisp puff pastry finished with chocolate.',
    }.items():
        change(key, remove=('pasta',), tech=(5,), blurb=text)
    change('it Pastiera Alle Nocciole e Cacao', add=('hazelnut',))
    change('es Tarta de Queso y Pistachos', add=('pistachio',), lane=5, family='nut_honey_layered_pastry')
    change('us Hawaiian Napoleon', add=('puff pastry',))

    masks = {}
    for j, name in enumerate(names):
        term = PROTEIN_GROUP.get(name, name)
        meat = compute_mask(term, V15_MEAT_HERO_PATTERNS)
        protein = compute_mask(term, V15_PROTEIN_PATTERNS) & MEAT_PROT_BITS
        if meat or protein or name in ANIMAL_DERIVATIVES or name == 'snail':
            masks[j] = meat, protein
    chocolate_ids = {j for j, name in enumerate(names) if CHOCOLATE.search(name)}
    for i, d in enumerate(rows):
        if chocolate_ids.isdisjoint(d[7]):
            match = CHOCOLATE.search(d[0]) or CHOCOLATE.search(d[6])
            if match:
                key = f'{countries[d[1]]} {d[0]}'
                change(key, add=('chocolate' if match[0].lower() == 'chocolate' else 'cocoa',))
                stats['missing chocolate/cocoa'] += 1
        conflict = d[5] and any(j in masks for j in d[7])
        if conflict:
            d[5] = 0
            stats['vegetarian conflicts'] += 1
        if d[5]:
            db.meat_title[i] = db.meat_all[i] = 0
            db.prot_title[i] &= ~MEAT_PROT_BITS
            db.prot_all[i] &= ~MEAT_PROT_BITS
        elif i in ingredients_changed or conflict:
            for j in d[7]:
                if j not in masks:
                    continue
                meat, prot = masks[j]
                db.meat_all[i] |= meat
                db.prot_all[i] |= prot
                if names[j] in d[0].lower() and names[j] not in ANIMAL_DERIVATIVES:
                    db.meat_title[i] |= meat
                    db.prot_title[i] |= prot
            if d[3] == 5 and db.prot_all[i] & MEAT_PROT_BITS:
                protein = db.prot_all[i]
                d[3] = 3 if protein & 0x60 else 2 if protein & 0x10 else 1 if protein & 0xC else 0
        if db.lineage[i] == lineage['noodle_pasta_creamy_cheesy']:
            foods = [names[j] for j in d[7]]
            if not any(DAIRY.search(x) for x in foods):
                if db.cat[i] == CAT_IDX['dry_noodle_pasta'] and ('ragu' in d[0].lower() or any('tomato' in x for x in foods)):
                    db.lineage[i] = lineage['noodle_pasta_tomato_ragu']
                else:
                    db.lineage[i] = 255  # no supported lineage, not a claim of cream or cheese
                stats['unsupported dairy lineages'] += 1
        if i in ingredients_changed or i in changed_cat:
            foods = [names[j] for j in d[7]]
            sweet = d[9] == 3
            full_text = fold_ascii(' '.join([d[0], *foods]))
            db.hero_t_lo[i], db.hero_t_hi[i], db.hero_a_lo[i], db.hero_a_hi[i] = compute_dish_hero_masks(d[0], foods, sweet)
            db.dessert[i] = classify_dessert_mask_v15(d[0], foods, sweet)
            db.spice_mask[i] = compute_mask(full_text, SPICE_COMBO_PATTERNS)
            db.veg_all[i] = compute_mask(full_text, VEG_PRODUCE_PATTERNS)
            if sweet:
                db.carrier[i] = 0
    counts = [0] * len(names)
    for d in rows:
        for j in d[7]:
            counts[j] += 1
    atlas['ingCounts'] = counts
    stats['ingredient lists'] = len(ingredients_changed)
    stats['categories'] = len(changed_cat)
    if changed_cat:
        realign_categories(db, changed_cat)
    return stats


def realign_categories(db, changed_cat):
    # Retain each dish's residual rather than copying another recipe's vector.
    # Only move rows whose actual category changed, in both DSH9 spaces.
    for unpack, rows, scales, dim in [(db.unpack_zc, db.zc_rows, db.zc_scales, db.d_core),
                                     (db.unpack_zs, db.zs_rows, db.zs_scales, db.d_soul)]:
        vectors = [unpack(i) for i in range(db.n)]
        centers = compute_centroids(vectors, db.cat, dim, exclude=changed_cat.keys())
        for i, old in changed_cat.items():
            v = vectors[i]
            src, dest = centers[old], centers[db.cat[i]]
            projection = max(0, dot(v, src))
            moved = normalize([x - projection * a + b for x, a, b in zip(v, src, dest)])
            rows[i], scales[i] = DishesBin.pack_vec_int8(moved)


def save(atlas, db):
    binary = db.to_bytes()
    (MODEL_DIR / 'atlas.json').write_text(json.dumps(atlas, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    (MODEL_DIR / 'dishes.bin').write_bytes(binary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    atlas_path = MODEL_DIR / 'atlas.json'
    binary_path = MODEL_DIR / 'dishes.bin'
    atlas = json.loads(atlas_path.read_text(encoding='utf-8'))
    db = DishesBin(binary_path)
    stats = repair(atlas, db)
    print('APPLY' if args.apply else 'DRY RUN', dict(stats))
    if args.apply:
        save(atlas, db)


if __name__ == '__main__':
    main()
