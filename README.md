# foodmap.lol

Explore **15,977 dishes** across **213 countries and territories** using an in-browser culinary matching model.

## Search and discovery

Search by dish, country or ingredient. Try `chocolate Mexico`, `spicy noodles`, `comfort food` or `like biryani`. Select **View on globe** to see matches by country, then open a country to browse the filtered dishes. **Clear** exits discovery. With a dish selected, search for a country to compare without changing the original dish.

**Veg** filters for vegetarian entries. A `vegan` search uses a smaller list reviewed against the catalog, not every vegetarian dish. Ingredients and preparations vary by kitchen; confirm dietary requirements directly. Use the comparison card to flag a poor match or incorrect ingredients, or request a missing dish from an empty search.

Saved dishes and shared links distinguish regional variants, including dishes with identical titles. Existing numeric browser saves migrate when the model loads. Shared comparison links preserve the **Veg** filter.

## Street food

Select **Street food** or try `Malaysian hawker food`, `street food in Ghana`, `South American street food` or `vegetarian street food India`. Use **View on globe** to browse by country. Dish details and country guides link to the reported stall, market, festival or street-food reference. A location indicates where a food is sold, not exclusive national origin. Ingredients describe one preparation, not a verified recipe or allergen guarantee.

`ml/street_food/coverage.json` lists included foods and held candidates by country. The regional source records contain original descriptions, ingredients, methods and links. `guides.json` records country screening; `global_index.json` is adapted from [Wikipedia contributors, List of street foods](https://en.wikipedia.org/w/index.php?title=List_of_street_foods&oldid=1390395536) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Broad regional associations are not automatically assigned to individual countries.

To review additional records, run `python3 ml/v15_round35_street_food.py` before applying with `--apply`. Keep existing row IDs stable, update the telemetry bound after appending, regenerate country pages with `node ml/build_seo_and_study.mjs`, and run `node --test ml/verify_street_food.mjs`.

## International recipe review

`ml/recipe_pilot/candidates.json` is an offline review queue for Azerbaijan, Côte d’Ivoire and Latvia, not published catalog data. Run `python3 ml/recipe_pilot/verify.py` to validate source records, then `node ml/review_pilot.mjs` to see unmatched ingredients, synonym substitutions and potential same-country duplicates. Ingredient overlap is a review signal, not proof of equivalence.

Before publication, a reviewer familiar with the regional cuisine must verify the original revision, English ingredient names, quantities, units, technique, allergens, dietary claims and regional attribution. Resolve duplicate candidates against the specific country variant. Keep the source, author, license and change notice with any adaptation. Do not import images or assume their license matches the text.

## Dish photographs

Real dish photographs are sourced from Wikimedia Commons via verified Wikidata (`P18`) and Wikipedia (`pageimages`) entity links using `python3 ml/source_dish_images.py`. No images are AI-generated. Every image is individually verified against Commons `imageinfo` (`extmetadata`) for a free reusable license (`CC0`, `Public domain`, `CC BY`, `CC BY-SA`, or `FAL`), photographic MIME type, minimum resolution, aspect ratio, and Wikimedia's standard `500px` thumbnail width.

The compact manifest lives outside the core model bundle at `app/public/data/dish_images.json` (keyed by stable `variantId`) and loads lazily in the background after boot so the 3D globe and neural model stay unaffected. Photos appear only in the dish spec sheet, the active comparison card, the place drawer's similar-dish card, and dish SEO pages, with author and Commons license links; dishes without a verified photo render cleanly without placeholders. Run `node --test ml/verify_dish_images.mjs` to audit schema, `variantId` parity, licenses, and thumbnail compliance.

## Instruments

- **Globe** — Full-screen 3D dot-matrix Earth with vector coastlines & country borders, progressive zoom disclosure (countries when zoomed out, states & major culinary cities when zoomed in), country flags, unmistakable origin/destination dish callouts, and single-row `World → Continent → Country` drill-down navigation.
- **Flavor** — Live 60fps polar taste compass with true culinary opposites (`Spicy ↔ Sweet`, `Rich ↔ Tangy`, `Savory ↔ Aromatic`).
- **Method** — 7-lane preparation technique × cook-time blueprint matrix.

## Run Locally

Zero external runtime dependencies required:

```bash
# Node.js
node app/server.mjs

# or Python 3
python3 app/server.py
```

Open http://localhost:4400.

## Structure

- `app/public/` — Static web application and exported in-browser model bundle (`app/public/model/{atlas.json,weights.bin,dishes.bin,flavorEngine.js,search.js}`).
- `app/server.mjs`, `app/server.py` — Zero-dependency gzip-enabled static servers.
- `ml/` — Global 2-tier culinary taxonomy (`WORLD_HIERARCHY_V6.json`), regional scraper manifests, PyTorch MPS training scripts, and int6 bit-packed model exporter.
