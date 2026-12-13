# foodmap.lol

Explore **15,209 dishes** across **213 countries and territories** using an in-browser culinary matching model.

## Search and discovery

Search by dish, country or ingredient. Try `chocolate Mexico`, `spicy noodles`, `comfort food` or `like biryani`. Select **View on globe** to see matches by country, then open a country to browse the filtered dishes. **Clear** exits discovery. With a dish selected, search for a country to compare without changing the original dish.

**Veg** filters for vegetarian entries. A `vegan` search uses a smaller list reviewed against the catalog, not every vegetarian dish. Ingredients and preparations vary by kitchen; confirm dietary requirements directly. Use the comparison card to flag a poor match or incorrect ingredients, or request a missing dish from an empty search.

Saved dishes and shared links distinguish regional variants, including dishes with identical titles. Existing numeric browser saves migrate when the model loads. Shared comparison links preserve the **Veg** filter.

## International recipe review

`ml/recipe_pilot/candidates.json` is an offline review queue for Azerbaijan, Côte d’Ivoire and Latvia, not published catalog data. Run `python3 ml/recipe_pilot/verify.py` to validate source records, then `node ml/review_pilot.mjs` to see unmatched ingredients, synonym substitutions and potential same-country duplicates. Ingredient overlap is a review signal, not proof of equivalence.

Before publication, a reviewer familiar with the regional cuisine must verify the original revision, English ingredient names, quantities, units, technique, allergens, dietary claims and regional attribution. Resolve duplicate candidates against the specific country variant. Keep the source, author, license and change notice with any adaptation. Do not import images or assume their license matches the text.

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
