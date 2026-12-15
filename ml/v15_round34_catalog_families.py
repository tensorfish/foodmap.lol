#!/usr/bin/env python3
"""Review V15 bread, pastry and course corrections; --apply updates the local bundle."""
import argparse
import json
from collections import Counter

from v15_round33_catalog_repairs import (
    BREAD, CAT_IDX, CONFECTION, DishesBin, FMT_DEFAULT_CARRIER, MEAT_PROT_BITS,
    MODEL_DIR, POCKET, SPICE_COMBO_PATTERNS, SWEET_BREAD, VEG_PRODUCE_PATTERNS,
    classify_dessert_mask_v15, compute_dish_hero_masks, compute_mask, fold_ascii,
    realign_categories, rebuild_craft_probs, save,
)

# Reviewed recipes only: bread in stuffing, fish cakes and meat loaves are not bakery items.
LOAVES = (
    'pk Quetta Stone-Baked Kaak Bread',
    'pk Peshwari Nan Bread',
    'tw Taiwanese Green Onion Bread',
    "ps Ka'ak al-Quds (Jerusalem Sesame Bread)",
    'gb Potato Bread',
    'at Vienna Rolls',
    'dk Danish Rye Bread',
    'fi Finnish Rye Bread Rings',
    'fi Finnish Wheat Rolls',
    'cy Halloumi Bread',
    'cz Czech Rye Bread',
    'cz Plecovník Czech Sausage Bread',
    'cz Czech Veka White Bread',
    'cz Rohlíky Czech Bread Rolls',
    'bg Bulgarian Cheese Bread',
    'et Ethiopian Honey Bread',
    'et Ethiopian Lightly Spiced Bread',
    'ao Angolan Corn And Rice Bread',
    'eg Egyptian Mahlab Bread',
    'us Anadama Bread',
    'us Walnut-Sage Anadama Bread',
    'us No Knead Anadama Bread',
    'ca Nova Scotia Oatmeal Bread',
    'mx Cemita Buns',
    'tm Chorek Clay-Oven Bread',
)
QUICK_BREADS = (
    'it Tuscan Flat Bread with Red Onions and Gorgonzola',
    'fr Breton Olive Biscuits',
    'gb Welsh Cheese And Bacon Muffins',
    'gr Savory Feta Spinach and Sweet Red Pepper Muffins',
    'us Brooklyn Biscuits',
    'us Missouri Biscuits',
    'us South Carolina Spoon Bread',
    'us Eastern North Carolina Cheese Biscuits',
    'mv Maldivian Flat Bread',
)
FILLED = (
    'pk Hunza Pie',
    'lk Sri Lankan Fish Buns',
    'lk Curried Meat Buns',
    'tw Black Pepper Buns',
    'lb Lebanese Meat Tarts',
    'sy Syrian Lamb Pies',
    'sy Syrian Olive Pastries',
    'it Naples Easter Pie',
    'it Potato and Zucchini Erbazzone Tart With Pesto',
    'fr Alsatian Tart',
    'fr Alsatian Cheese Tart',
    'fr Alsatian Onion Tart',
    'fr Alsatian Pork And Zucchini Tart',
    'fr Radish and Smoked Salmon Tart',
    'fr Alsatian Potato and Bacon Tart',
    'fr Alsatian Shrimp And Dill Tart',
    'fr Alsatian Beef And Mushroom Tart',
    'es Basque Pie',
    'gb Haggis Pie',
    'gb Welsh Vegetable Pie',
    'gb Yorkshire Pie',
    'gb Scottish Sausage Rolls',
    'gb Beef Yorkshire Pie',
    'gb Welsh Chipple And Bacon Pie',
    'ch Cholera Pie',
    'ch Swiss Alpine Pie',
    'dk Danish Sausage Rolls',
    'gr Macedonian Cheese Pastry Turnovers',
    'gr Greek Pumpkin Tart with Phyllo & Feta',
    'ru Yeast Pies with Cabbage',
    'ru Baked Smoked Eel Pie',
    'bg Savory Cheese Pastry',
    'tn Tunisian Tuna Tart',
    'li Juicy Onion Tart with Puff Pastry',
)
SWEET_LOAVES = (
    'lk Sri Lankan Kimbula Buns',
    'gb Welsh Saffron Bread',
    'gb Yorkshire Sticky Fruit Buns',
    'be Belgium Verviers Bread',
    'no Jule Kake Norwegian Christmas Bread',
    'sk Paska Slovak Easter Bread',
    'am Armenian Easter Bread',
)
QUICK_SWEETS = (
    'gb Liverpool Bun Loaf',
    'be Belgium Loaf',
    'ug Ugandan Pineapple Nut Bread',
    'lr Liberian Rice Bread',
    'bb Bajan Coconut Bread',
    'mv Foni Boakibaa (Maldivian Sweet Coconut Rice Cake)',
)
RICE_CAKES = (
    'tw Osmanthus Rice Cake',
    'tw Mint Rice Cake',
    'tw Steamed Rice Cake',
)


def repair(atlas, db):
    rows = atlas['dishes']
    if atlas['v'] != 15 or len(rows) != db.n:
        raise ValueError('Expected aligned V15 records')
    countries = [c['id'] for c in atlas['countries']]
    keys = {f'{countries[d[1]]} {d[0]}': i for i, d in enumerate(rows)}
    names = atlas['ingredients']
    vocab = {name: i for i, name in enumerate(names) if atlas['ingCounts'][i]}
    arch = {x['id']: i for i, x in enumerate(atlas['archetypes'])}
    lineage = {x: i for i, x in enumerate(atlas['lineages'])}
    changed = {}
    stats = Counter()

    def set_food(key, profile, *, base=None, text=None, add=(), remove=()):
        i = keys[key]
        d = rows[i]
        fmt, category, archetype, family, course, lane, techniques = profile
        sweet = course == 3
        if db.cat[i] != CAT_IDX[category]:
            changed[i] = db.cat[i]
            db.cat[i] = CAT_IDX[category]
            db.subfmt[i] = 0
        if d[9] != course and (sweet or d[9] == 3):
            db.ctx[i][5] = 220 if sweet else 12
            db.flav[i][5] = 184 if sweet else 48
            db.flav[i][3] = 56 if sweet else 145
            stats['course polarity'] += 1
        db.arch[i] = arch[archetype]
        db.lineage[i] = lineage[family] if family else 255
        db.carrier[i] = FMT_DEFAULT_CARRIER[fmt]
        db.dish_flags[i] = (db.dish_flags[i] & ~3) | sweet
        d[2], d[8], d[9] = fmt, list(techniques), course
        if d[10] != lane:
            d[10] = lane
            db.craft_probs[i] = rebuild_craft_probs(db.craft_probs[i], lane)
        if sweet:
            d[3] = 7
        elif base is not None:
            d[3] = base
        if text:
            d[6] = text
        if remove or add:
            foods = [j for j in d[7] if names[j] not in remove]
            for name in add:
                if vocab[name] not in foods:
                    foods.append(vocab[name])
            if foods != d[7]:
                for j in d[7]:
                    atlas['ingCounts'][j] -= 1
                for j in foods:
                    atlas['ingCounts'][j] += 1
                d[7] = foods
        ingredients = [names[j] for j in d[7]]
        full = fold_ascii(' '.join([d[0], *ingredients]))
        db.spice_mask[i] = compute_mask(full, SPICE_COMBO_PATTERNS)
        db.veg_all[i] = compute_mask(full, VEG_PRODUCE_PATTERNS)
        db.hero_t_lo[i], db.hero_t_hi[i], db.hero_a_lo[i], db.hero_a_hi[i] = compute_dish_hero_masks(
            d[0], ingredients, sweet)
        db.dessert[i] = classify_dessert_mask_v15(d[0], ingredients, sweet)

    set_food('cn Chinese Spring Rolls', (*POCKET[:3], 'handheld_fried_pocket', 0, 3, (2, 18, 7)),
             text='Thin wrappers enclose stir-fried pork, shiitake, cabbage and carrots before frying until crisp.')
    set_food('tr Hamsi Tava', (8, 'crisp_fried', 'fried_crispy_cutlet', None, 0, 3, (7,)),
             text='Black Sea anchovies dusted with cornmeal and fried until crisp, served with lemon.')
    set_food('bd Sylheti Onion and Rice Fritters',
             (8, 'crisp_fried', 'fried_crispy_cutlet', 'street_chaat_crispy_snack', 0, 3, (7,)),
             text='Onion and rice fritters seasoned with turmeric and panch phoron, fried until crisp.')
    set_food('gr Fava of Santorini',
             (12, 'dip_small_plate', 'dip_mezze_spread', 'dip_mezze_spread', 2, 6, (0,)),
             text='Santorini’s yellow split peas soften into a smooth spread with onion, thyme and olive oil.')
    for key in LOAVES:
        set_food(key, BREAD)
    for key in QUICK_BREADS:
        set_food(key, (*BREAD[:6], (5,)))
    for key in FILLED:
        # A shared pastry archetype does not imply a gratin or a fried pocket.
        family = POCKET[3] if db.lineage[keys[key]] == lineage[POCKET[3]] else None
        set_food(key, (*POCKET[:3], family, *POCKET[4:]))
    for key in SWEET_LOAVES:
        family = 'festive_holiday_cake_bread' if 'Christmas' in key or 'Easter' in key else SWEET_BREAD[3]
        set_food(key, (*SWEET_BREAD[:3], family, *SWEET_BREAD[4:]))
    for key in QUICK_SWEETS:
        set_food(key, (*SWEET_BREAD[:6], (5,)), add=('rice flour',) if key == 'lr Liberian Rice Bread' else ())
    for key in RICE_CAKES:
        set_food(key, (*SWEET_BREAD[:3], 'sweet_chewy_rice_cake_kuih', 3, 4, (15, 8)),
                 remove=('rice noodle',), add=('rice flour',))

    # Frango is the mint chocolate here, not Portuguese poultry.
    cookie = 'us Frango Mint Shortbread Cookies'
    set_food(cookie, (*CONFECTION[:5], 5, (5,)), remove=('chicken',), add=('mint', 'chocolate'),
             text='Buttery pecan shortbread cookies with a mint chocolate center and a dusting of powdered sugar.')
    i = keys[cookie]
    rows[i][5] = 1
    db.meat_title[i] = db.meat_all[i] = 0
    db.prot_title[i] &= ~MEAT_PROT_BITS
    db.prot_all[i] &= ~MEAT_PROT_BITS
    set_food('my Kek Pandan Gula Melaka', (*SWEET_BREAD[:6], (5,)), remove=('garlic',),
             text='Malaysian pandan cake with coconut milk and the caramel sweetness of palm sugar.')
    set_food('to Vai Siaine (Tongan Warm Banana Coconut Soup)',
             (15, 'dessert_sweet', 'chilled_custard_pudding', None, 3, 4, (0,)))
    set_food('bf Gonré (Burkinabé Steamed Bean Cakes)',
             (6, 'dumpling_filled', 'dumpling', 'steamed_leaf_wrapped', 0, 4, (18, 8)), base=5)
    set_food('sl Fry-Fry Sweet Plantain and Beans',
             (8, 'crisp_fried', 'fried_crispy_cutlet', 'street_chaat_crispy_snack', 0, 3, (0, 7)), base=5)
    set_food('bh Bahraini Samboosa (Spiced Vegetable Pastries)',
             (*POCKET[:3], 'handheld_fried_pocket', 0, 3, (18, 7)), base=5)
    set_food('se Smörgåstårta', (4, 'wrap_taco_sandwich', 'taco_wrap_roll', None, 0, 0, (18,)),
             add=('bread',), text='Swedish sandwich cake layered with bread, cream cheese, smoked salmon, eggs and cucumber.')
    # Assembly with ready-to-eat smoked salmon and bread, not a two-hour braise.
    i = keys['se Smörgåstårta']
    rows[i][4] = db.cook_cal[i] = 35

    for key, text in {
        'cn Lamb Spine Hotpot': 'Lamb spine simmered in a hotpot with black cardamom, nutmeg and fennel.',
        'ph Ginataang Munggo at Baboy': 'Filipino mung beans simmered with pork belly, coconut milk, tomatoes and spinach.',
        'us Santa Fe Sweet Potato Soup': 'Sweet potatoes simmered in vegetable stock with serrano chili, bell pepper and oregano.',
        'au Scrambled Eggs with Truffle': 'Soft eggs gently scrambled with butter and cream, finished with truffle and black pepper.',
        'tr Tuzlu Lokma': 'Turkish salted dough bites fried in oil until crisp outside and fluffy within.',
        'at Vienna Rolls': 'Soft Austrian bread rolls enriched with butter, milk and egg and baked until golden.',
        'lk Sri Lankan Fish Buns': 'Baked Sri Lankan buns filled with spiced mackerel, potatoes, onion and green chili.',
        'ru Baked Smoked Eel Pie': 'A baked Russian pie filled with smoked eel, mussels, potatoes, carrots and leeks.',
        'lk Sri Lankan Kimbula Buns': 'Long Sri Lankan buns with a soft milk dough and a crunchy coating of sugar.',
        'be Belgium Verviers Bread': 'Sweet Belgian yeast bread enriched with butter, milk, eggs and sugar.',
        'lr Liberian Rice Bread': 'A moist Liberian rice flour loaf sweetened with ripe bananas and applesauce.',
        'tw Osmanthus Rice Cake': 'Soft steamed Taiwanese rice cakes scented with osmanthus and lightly sweetened with sugar.',
        'tw Mint Rice Cake': 'Mint perfumes these lightly sweetened Taiwanese steamed rice flour cakes.',
        'tw Steamed Rice Cake': 'A sweet Taiwanese steamed rice cake studded with dried cranberries.',
    }.items():
        rows[keys[key]][6] = text
    rows[keys['au Scrambled Eggs with Truffle']][8] = [3]

    # Unsupported is preferable to recommending a seafood stew for Ras Malai
    # or chocolate cake for pumpernickel. Do not infer a subtype from sweetness.
    sweet_families = {lineage[x] for x in (
        'festive_holiday_cake_bread', 'warm_orchard_fruit_pastry', 'chilled_tropical_frozen_dessert',
        'creamy_chilled_custard', 'milk_rice_pudding', 'fried_sweet_dough', 'nut_honey_layered_pastry',
        'chocolate_dark_cake', 'citrus_bright_tart', 'cookie_tea_biscuit', 'sweet_breakfast_bakery',
        'sweet_chewy_rice_cake_kuih')}
    for i, d in enumerate(rows):
        if db.lineage[i] != 255 and (db.lineage[i] in sweet_families) != (d[9] == 3):
            db.lineage[i] = 255
            stats['unsupported lineages'] += 1
        if d[9] == 3:
            db.carrier[i] = 0
    if changed:
        realign_categories(db, changed)
    stats['categories'] = len(changed)
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    atlas = json.loads((MODEL_DIR / 'atlas.json').read_text(encoding='utf-8'))
    db = DishesBin(MODEL_DIR / 'dishes.bin')
    print('APPLY' if args.apply else 'DRY RUN', dict(repair(atlas, db)))
    if args.apply:
        save(atlas, db)
