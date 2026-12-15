"""Merge street-food evidence by country and title. Never reorder deployed rows."""
import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from v15_ingest_helper import (build_active_vocab_lookup, finalize_and_sync_atlas,
                               has_ing_clone_collision, staple_masks, synthesize_v15_dish)
from v15_round33_catalog_repairs import ANIMAL_DERIVATIVES, DishesBin, MODEL_DIR, save
from v15_round34_catalog_families import repair
from v15_round26_category_manifold_and_ctx import compute_centroids, find_severe_savory_outliers, normalize

ROOT = Path(__file__).parent / 'street_food'
METHOD = {'fry': (3, 7), 'grill': (2, 6), 'bake': (5, 5), 'steam': (4, 8),
          'boil': (4, 10), 'stew': (6, 23), 'raw': (0, 17), 'stir-fry': (1, 2), 'roast': (5, 4)}
HINT = {'fry': 'fried', 'grill': 'grilled', 'stir-fry': 'stir fry', 'roast': 'roasted', 'bake': 'baked'}


def key(s):
    return ''.join(c for c in unicodedata.normalize('NFKD', s.casefold()) if c.isalnum())


def load(file):
    return json.loads(file.read_text(encoding='utf8'))


def merge(atlas, db):
    dishes = atlas['dishes']
    kitchens = atlas['kitchens']
    guides = load(ROOT / 'guides.json')
    ids = {k['id']: i for i, k in enumerate(kitchens)}
    if ids.keys() != guides.keys() or db.n != len(dishes):
        raise ValueError('Unscreened country or misaligned bundle')
    names = {}
    recipes = defaultdict(list)
    for i, (name, k, *_) in enumerate(dishes):
        country = kitchens[k]['id']
        names.setdefault((country, key(name)), []).append(i)
        recipes[country].append(set(dishes[i][7]))
    tags = atlas.setdefault('streetFood', {})
    atlas['streetRegions'] = {g['adjective'].lower(): c for c, g in guides.items()
                              if g['adjective'] not in ('Congolese', 'Korean', 'Virgin Islands')}
    active, vocab = build_active_vocab_lookup(atlas)
    used = {d[6] for d in dishes}
    pending = []
    initial = len(dishes)

    def tag(i, place, source, aliases=()):
        if urlsplit(source).scheme != 'https' or not urlsplit(source).hostname or not place.strip():
            raise ValueError((source, place))
        item = tags.setdefault(str(i), {'place': place, 'source': source})
        for alias in aliases:
            if key(alias) != key(dishes[i][0]) and alias not in item.get('aliases', []):
                item.setdefault('aliases', []).append(alias)
        db.ctx[i][2] = 255

    for path in sorted(ROOT.glob('*.json')):
        if path.stem in ('guides', 'global_index', 'coverage'):
            continue
        for food in load(path):
            country, name = food['country'], food['name'].strip()
            k = ids[country]
            if atlas['countries'][k]['id'] != country:
                raise ValueError(country)
            aliases = list(food.get('aliases', []))
            if not re.search('[a-z]', key(name)):
                romanized = next(alias for alias in aliases if re.search('[a-z]', key(alias)))
                aliases.remove(romanized)
                aliases.append(name)
                name = romanized
            matches = names.get((country, key(name)), [])
            if not matches:
                matches = sorted({i for alias in aliases for i in names.get((country, key(alias)), [])})
            if len(matches) > 1:
                exact = [i for i in matches if dishes[i][0] == name]
                if not exact:
                    pending.append([country, name, 'ambiguous title'])
                    continue
                matches = exact
            if matches:
                tag(matches[0], food['place'], food['source'], [name, *aliases])
                continue
            method = food['method']
            desc = food['description'].strip()
            ingredients = []
            for raw in food['ingredients']:
                term = raw.lower().strip()
                idx = vocab.get(term)
                if idx is None and term.endswith('s'):
                    idx = vocab.get(term[:-1])
                if idx in active and idx not in ingredients:
                    ingredients.append(idx)
            if not ingredients or (len(ingredients) < 3 and len(ingredients) != len(food['ingredients'])) or len(ingredients) * 2 < len(food['ingredients']):
                pending.append([country, name, 'ingredient coverage'])
                continue
            if has_ing_clone_collision(ingredients, recipes[country], 0.75):
                pending.append([country, name, 'ingredient overlap'])
                continue
            if desc in used or len(desc) < 28 or re.search('[—–\u0400-\u04ff]', name + desc):
                pending.append([country, name, 'description review'])
                continue
            rec, row = synthesize_v15_dish(atlas, db, k, name, desc, ingredients, used,
                                           HINT.get(method, method), preparation=METHOD[method], sweet=food['sweet'])
            if bool(row['dessert']) != food['sweet'] or rec[0] != name:
                pending.append([country, name, 'title or course conflict'])
                continue
            rec[5] = int(rec[5] and food['vegetarian'] and not any(atlas['ingredients'][j] in ANIMAL_DERIVATIVES for j in ingredients))
            rec[6] = desc
            used.add(desc)
            i = len(dishes)
            dishes.append(rec)
            db.append_row(row)
            recipes[country].append(set(ingredients))
            for title in {key(t) for t in [name, *aliases]}:
                names.setdefault((country, title), []).append(i)
            tag(i, food['place'], food['source'], aliases)
            if len(ingredients) < 3:
                tags[str(i)]['ingredientCount'] = len(food['ingredients'])

    for country, guide in guides.items():
        for prefix, domain in [('', 'en.wikivoyage.org'), ('cuisine', 'en.wikipedia.org')]:
            for name in guide.get('cuisineMatches' if prefix else 'matches', []):
                rev = guide['cuisineRevision' if prefix else 'revision']
                i, = [j for j in names[country, key(name)] if dishes[j][0] == name]
                tag(i, kitchens[ids[country]]['name'], f'https://{domain}/wiki/Special:PermanentLink/{rev}')
    index = load(ROOT / 'global_index.json')
    for food in index['entries']:
        for country in food['countries']:
            matches = names.get((country, key(food['name'])), [])
            if len(matches) == 1:
                tag(matches[0], kitchens[ids[country]]['name'], index['source'])
    finalize_and_sync_atlas(atlas, db)
    repair(atlas, db)
    # Backfill older variants using the same feature definition as new dishes.
    for i, dish in enumerate(dishes[:initial]):
        if dish[9] != 3:
            named, primary = staple_masks(dish[0], [atlas['ingredients'][j] for j in dish[7][:3]])
            db.hero_t_hi[i] = (db.hero_t_hi[i] & 0x0fffffff) | named
            db.hero_a_hi[i] = (db.hero_a_hi[i] & 0x0fffffff) | primary
    # New dishes shift the category means even for unchanged recipes.
    courses = [dish[9] for dish in dishes]
    for unpack, vectors, scales, dim in (
            (db.unpack_zs, db.zs_rows, db.zs_scales, db.d_soul),
            (db.unpack_zc, db.zc_rows, db.zc_scales, db.d_core)):
        space = [unpack(i) for i in range(db.n)]
        centers = compute_centroids(space, db.cat, dim)
        for i, *_ in find_severe_savory_outliers(space, db.cat, courses, centers):
            center = centers[db.cat[i]]
            aligned = normalize([x + y * 0.5 for x, y in zip(space[i], center)])
            vectors[i], scales[i] = DishesBin.pack_vec_int8(aligned)
    coverage = {c: {'country': kitchens[k]['name'], 'dishes': [], 'review': []} for c, k in ids.items()}
    for index in sorted(map(int, tags)):
        d = dishes[index]
        coverage[kitchens[d[1]]['id']]['dishes'].append(d[0])
    for country, name, reason in pending:
        coverage[country]['review'].append({'name': name, 'reason': reason})
    print(f'{len(dishes)-initial} appended; {len(dishes)} total; {len(tags)} street foods; '
          f'{sum(bool(v["dishes"]) for v in coverage.values())} countries with evidence; {len(pending)} held')
    for item in pending:
        print(*item)
    return coverage


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--base', type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    atlas = load(args.base / 'atlas.json')
    db = DishesBin(args.base / 'dishes.bin')
    report = merge(atlas, db)
    if args.apply:
        save(atlas, db)
        (ROOT / 'coverage.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
