"""Repair soup records in place and append reviewed regional variants without reindexing."""
import argparse
import json

from v15_ingest_helper import (
    DishesBin, SPICE_COMBO_PATTERNS, VEG_PRODUCE_PATTERNS, compute_dish_hero_masks,
    compute_mask, finalize_and_sync_atlas, infer_dish_taxonomy, synthesize_v15_dish,
)
from v15_round33_catalog_repairs import MODEL_DIR, save


# These lists describe the served bowls, not just the rempah (spice paste).
# https://guide.michelin.com/en/article/features/328-katong-laksa
# https://www.singaporeanmalaysianrecipes.com/laksa
LAKSA = {
    'Singapore Katong Laksa': (
        'Short rice noodles, shrimp, fish cakes and cockles in a coconut broth fragrant with laksa leaf.',
        ['rice noodle', 'coconut milk', 'shrimp', 'fish cake', 'clam', 'dried shrimp', 'laksa leaf',
         'lemongrass', 'galangal', 'dried chili', 'shallot', 'candlenut']),
    'Singaporean Laksa': (
        'Spicy coconut broth coats rice noodles and shrimp, with lemongrass, galangal and dried shrimp in the paste.',
        ['rice noodle', 'coconut milk', 'shrimp', 'dried shrimp', 'dried chili', 'candlenut',
         'garlic', 'shallot', 'lemongrass', 'galangal', 'turmeric', 'belacan']),
}

# Principal ingredients in the atlas vocabulary. The Lake Geneva fish is pike;
# crayfish and nettles have no vocabulary entries, so name them in the blurbs.
SWISS_SOUPS = (
    # https://www.gaultmillau.ch/fr/recettes/bouillabaisse-lemanique-336295
    ('Bouillabaisse lémanique', 120,
     'Lake Geneva pike and crayfish simmer in a fennel and saffron broth served with rouille.',
     ['freshwater fish', 'fennel', 'tomato', 'leek', 'onion', 'white wine', 'saffron',
      'turmeric', 'olive oil', 'garlic', 'potato', 'red chili'], [0, 20, 11]),
    # https://fribourg.ch/en/terroir-fribourg/recipes/chalet-soup/ (bacon variation)
    ('Soupe de Chalet au Lard', 60,
     'Fribourg chalet soup combines short pasta, potatoes, nettles and bacon in a creamy Gruyère broth.',
     ['pasta', 'potato', 'milk', 'heavy cream', 'gruyere', 'spinach', 'onion', 'bacon'], [0, 10]),
)


def update(atlas, db):
    dishes = atlas['dishes']
    ids = {country['id']: i for i, country in enumerate(atlas['countries'])}
    indices = {(d[1], d[0]): i for i, d in enumerate(dishes)}
    vocab = {name: i for i, name in enumerate(atlas['ingredients'])}
    sg, ch = ids['sg'], ids['ch']
    for name, (blurb, foods) in LAKSA.items():
        i = indices[sg, name]
        dish = dishes[i]
        dish[6:9] = [blurb, [vocab[f] for f in foods], [0, 10]]
        # Preserve the trained noodle-soup embeddings and remaining flavor axes.
        tax = infer_dish_taxonomy(name, blurb, foods, atlas['countries'][sg]['continent'], 'sg', '')
        db.meat_all[i], db.prot_all[i] = tax['meat_all'], tax['prot_all']
        db.flav[i][0] = round(255 * tax['flav'][0])
        db.hero_t_lo[i], db.hero_t_hi[i], db.hero_a_lo[i], db.hero_a_hi[i] = compute_dish_hero_masks(name, foods, False)
        text = ' '.join(foods)
        db.spice_mask[i] = compute_mask(text, SPICE_COMBO_PATTERNS)
        db.veg_all[i] = compute_mask(text, VEG_PRODUCE_PATTERNS)

    used = {d[6] for d in dishes}
    for name, minutes, blurb, foods, techniques in SWISS_SOUPS:
        if (ch, name) in indices:
            continue
        dish, row = synthesize_v15_dish(atlas, db, ch, name, blurb, [vocab[f] for f in foods],
                                        used, 'soup', preparation=(4, 0), sweet=False)
        dish[4] = row['cook_cal'] = minutes
        dish[6], dish[8] = blurb, techniques
        dishes.append(dish)
        db.append_row(row)
    finalize_and_sync_atlas(atlas, db)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    atlas = json.loads((MODEL_DIR / 'atlas.json').read_text(encoding='utf8'))
    db = DishesBin(MODEL_DIR / 'dishes.bin')
    before = db.n
    update(atlas, db)
    print(f'{db.n - before} appended; {db.n} total')
    if args.apply:
        save(atlas, db)
