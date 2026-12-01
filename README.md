# foodmap.lol

An interactive world culinary steering instrument covering **23,309 strictly-authentic dishes** across **8 continents**, **195 countries**, and **316 regional & city cuisines** (including 23 US and 18 Russian regional specialties), powered by an in-browser quantized neural recipe model (`FlavorNet-V8`, 4.2 MB gzipped).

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

- `app/public/` — Static web application and exported in-browser model bundle (`app/public/model/{atlas.json,weights.bin,dishes.bin,flavorEngine.js}`).
- `app/server.mjs`, `app/server.py` — Zero-dependency gzip-enabled static servers.
- `ml/` — Global 2-tier culinary taxonomy (`WORLD_HIERARCHY_V6.json`), regional scraper manifests, PyTorch MPS training scripts, and int6 bit-packed model exporter.
