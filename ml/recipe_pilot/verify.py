"""Audit staged data only. Pass --sources to recheck the upstream evidence."""

import argparse
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import quote
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
WIKIS = {'az': 'az.wikibooks', 'ci': 'fr.wikibooks', 'lv': 'lv.wikipedia'}
LICENSE = 'CC BY-SA 4.0'
LICENSE_URL = 'https://creativecommons.org/licenses/by-sa/4.0/'


def require(condition, error):
    if not condition:
        raise ValueError(error)


def key(value):
    # Screening only. Never use a folded title as an identity or merge key.
    value = value.casefold().translate(str.maketrans('ıə', 'ie'))
    return ''.join(c for c in unicodedata.normalize('NFKD', value) if c.isalnum())


def fetch(url):
    request = Request(url, headers={'User-Agent': 'Foodmap/1.0 (https://foodmap.lol; recipe pilot)'})
    with urlopen(request, timeout=20) as response:
        return response.read().decode('utf-8')


class PageText(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.text = []
        self.feed(html.partition('id="mw-content-text"')[2].partition('class="printfooter"')[0])
        self.close()

    def handle_data(self, data):
        self.text.append(data)


def check_wiki(row, live):
    source = row['source']
    wiki = WIKIS[row['country']]
    page = source['title'].replace(' ', '_')
    title = quote(page, safe='/:')
    base = f'https://{wiki}.org'
    revision = source['revision']
    require(source['pageId'].isdigit() and revision.isdigit() and
            row['id'] == wiki.replace('.', '') + '-' + source['pageId'] and
            source['language'] == wiki.split('.')[0] and source['title'].endswith(row['originalTitle']) and
            source['url'] == f'{base}/wiki/{title}' and
            source['permalink'] == f'{base}/w/index.php?title={title}&oldid={revision}',
            f"{row['id']}: inconsistent page or revision")
    if not live:
        return
    # Check the public page against the pinned edition; never silently accept a newer revision.
    html = fetch(source['url'])
    for field, value in [('wgArticleId', source['pageId']), ('wgRevisionId', revision)]:
        require(re.search(rf'"{field}":{value}\b', html), f"{page}: {field} changed; review the permalink")
    require(LICENSE_URL in html and source['originEvidence'] in html, f'{page}: license or origin missing')
    body = key(' '.join(PageText(html).text))
    for phrase in [source['methodEvidence'], *(i['evidence'] for i in row['ingredients'])]:
        require(key(phrase) in body, f'{page}: no evidence for {phrase!r}')


def check_unitools(source, adopted, excluded, live):
    revision = source['revision']
    require(re.fullmatch('[a-f0-9]{40}', revision) and source['url'] == 'https://theunitools.com/en/data' and
            source['permalink'] == f'https://raw.githubusercontent.com/farcrak/unitools-recipes/{revision}/unitools-recipes-v1.json',
            'Unpinned UniTools release')
    records = {row['record']: row for row in excluded}
    for row in adopted:
        original = row['source']
        slug = original['record']
        require(row['id'] == 'unitools-' + slug and original['language'] == 'en' and
                original['originEvidence'] == row['country'].upper() and
                all(original[k] == v for k, v in source.items()), f'{slug}: inconsistent attribution')
        records[slug] = row
    require(len(records) == len(excluded) + len(adopted) == 10,
            'Expected a decision for each of the ten distinct pilot records in UniTools 2.0.0')
    if not live:
        return
    release = json.loads(fetch(source['permalink']))
    require(release['license'] == LICENSE and release['licenseUrl'] == LICENSE_URL and
            release['attribution'] in source['attribution'], 'Check UniTools license')
    recipes = {r['slug']: r for r in release['recipes'] if r['country'].lower() in WIKIS}
    require(records.keys() == recipes.keys(), 'Not all UniTools records accounted for')
    for slug, row in records.items():
        recipe = recipes[slug]
        require(row['country'] == recipe['country'].lower() and row['originalTitle'] == recipe['nativeName'],
                f'{slug}: country or native name mismatch')
        if 'ingredients' not in row:
            continue
        require(row['servings'] == recipe['baseServings'] and
                any(row['source']['methodEvidence'] in step['text']['en'] for step in recipe['steps']),
                f'{slug}: servings or method mismatch')
        for staged, raw in zip(row['ingredients'], recipe['ingredients'], strict=True):
            unit = None if raw['unit'] == 'toTaste' else raw['unit']
            require((staged['evidence'], staged['name'], staged['quantity'], staged['unit']) ==
                    (raw['id'], raw['name']['en'].lower(), raw['quantity'], unit),
                    f"{slug}: check {staged['name']}")


def main(live):
    rows = json.loads((ROOT / 'candidates.json').read_text(encoding='utf-8'))
    exclusions = json.loads((ROOT / 'excluded.json').read_text(encoding='utf-8'))
    atlas = json.loads((ROOT.parents[1] / 'app/public/model/atlas.json').read_bytes())
    catalog = {(atlas['kitchens'][d[1]]['countryId'], d[0]) for d in atlas['dishes']}
    excluded = exclusions['excluded']
    # Display titles can wrap the native title in a country prefix and English gloss.
    # The reviewed aliases also catch cross-language pairs such as Şah plov / Azeri Shah Pilaf.
    names = {key(title) for _, title in catalog}
    names.update(key(r['originalTitle']) for r in excluded if 'atlasTitle' in r)
    local_titles = {c: [key(name) for country, name in catalog if country == c] for c in WIKIS}
    require(Counter(r['country'] for r in rows) == {c: 4 for c in WIKIS}, 'Expected four records per country')
    candidates = {r['id']: r for r in rows}
    require(len(candidates) == len(rows), 'Duplicate candidate ID')
    adopted = []
    for row in rows:
        label, country = row['id'], row['country']
        review, source = row['review'], row['source']
        require(review['status'] == 'pending_native_review' and review['notes'].strip(), f'{label}: review required')
        require(source['license'] == LICENSE and source['licenseUrl'] == LICENSE_URL and
                all(source[k].strip() for k in ('author', 'attribution', 'changes', 'title', 'originEvidence', 'methodEvidence')),
                f'{label}: missing source evidence')
        require(row['description'].strip() and row['ingredients'] and row['techniques'] and
                all(t.strip() for t in row['techniques']), f'{label}: incomplete recipe')
        titles = {key(row['name']), key(row['originalTitle'])}
        require(all(titles) and not names.intersection(titles) and
                not any(title in existing for title in titles for existing in local_titles[country]),
                f'{label}: duplicate or missing title')
        names.update(titles)
        for title in review['atlasMatches']:
            require((country, title) in catalog, f'{label}: stale related variant: {title}')
        for ingredient in row['ingredients']:
            qty, unit = ingredient['quantity'], ingredient['unit']
            require(ingredient['name'].strip() and ingredient['evidence'].strip() and
                    ((qty is None and unit is None) or (type(qty) in (int, float) and qty > 0 and unit.strip())),
                    f'{label}: invalid ingredient {ingredient}')
        flags = {'missing_servings': row['servings'] is None,
                 'missing_quantities': any(i['quantity'] is None for i in row['ingredients']),
                 'related_atlas_variant': bool(review['atlasMatches'])}
        for flag, needed in flags.items():
            require((flag in review['flags']) == needed, f'{label}: inconsistent {flag}')
        if 'record' in source:
            adopted.append(row)
        else:
            check_wiki(row, live)
    for row in excluded:
        if 'atlasTitle' in row:
            matched = (row['country'], row['atlasTitle']) in catalog
        else:
            other = candidates[row['candidateId']]
            matched = other['country'] == row['country'] and key(other['originalTitle']) == key(row['originalTitle'])
        require(matched, f"{row['record']}: stale duplicate decision")
        require('unitools-' + row['record'] not in candidates, f"{row['record']}: duplicate reintroduced")
    check_unitools(exclusions['source'], adopted, excluded, live)
    print(f"{len(rows)} pending native review; {len(excluded)} duplicates excluded; "
          f"{len(atlas['dishes'])} atlas titles screened; upstream evidence {'checked' if live else 'not fetched'}.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', action='store_true', help='Fetch and check the cited Wikimedia and UniTools records')
    main(parser.parse_args().sources)
