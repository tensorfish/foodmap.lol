# Flavor Atlas — Product, UX & `<5 MB` Neural Architecture Specification

> **North Star:** Turn world culinary exploration into a tactile, offline-first instrument with the physical craft, typographic precision, and effortless delight of **Flighty** (Apple Design Award winner)—backed by a **real, pre-trained `<5 MB` neural recipe model** running 100% locally in the browser.

---

## 1. Flighty Design Deconstruction → Culinary Design Laws

Why does **Flighty** feel 100x better than typical apps? It refuses to treat complex information as a form, dashboard, or settings panel. Instead, it anchors the entire experience in two physical, universally understood artifacts (**the Departure Board / Boarding Pass** and **the Passport / Route Map**) and makes every state *"boringly obvious"*.

| Flighty Pillar | How Flighty Does It | How Flavor Atlas Translates It |
|---|---|---|
| **Physical Metaphor** | Boarding passes, perforated stubs, departure boards, glowing 3D route arcs, custom passport stamps. | **World Kitchen Map + Tasting Boarding Pass + Kitchen Passport.** Picking a dish and tapping another kitchen draws a glowing great-circle route arc (`DEL ───▶ TYO`) and springs open a perforated Tasting Ticket showing what travels and what swaps at customs. |
| **Zero Cognitive Load** | 15 context-aware states; shows *only* what matters right now. Never dumps raw API fields. | **One spatial canvas, 3 whisper-clean lenses** (Cross-Kitchen, Pantry, Craving). Zero sliders stacks, zero SaaS cards, zero modals blocking the map. |
| **Typography & Tabular Discipline** | System-first neo-grotesque headers + tabular monospace for airport codes (`JFK`, `LHR`), gates, and countdowns. | Crisp geometric sans (`Inter` / `-apple-system`) for dish names & tasting notes; tabular monospace (`JetBrains Mono` / `SF Mono`, `tabular-nums`) for 3-letter IATA-style kitchen codes (`DEL`, `TYO`, `OAX`), distances (`5,840 km`), and cook times (`35 min`). |
| **Obsidian Night + Crisp Paper** | Deep layered OLED blacks (`#090A0D` / `#12141A`) with subtle hairline elevation and disciplined semantic accents—plus crisp editorial Light Mode. | **Obsidian Cabin** (default dark) + **Archival Paper** (light toggle). Restraint: warm Saffron Amber (`#F5A623`) reserved for active routes; Herb Green (`#34D399`) for pantry matches; no rainbow noise. |
| **Collectible Emotional Delight** | **Flighty Passport** turns routes into vintage ink stamps & lifetime kilometers flown. | **Kitchen Passport** permanently etches flown routes onto your map and stamps bespoke geometric customs seals (`DEL → TYO`) with your tasted dishes and total culinary km traveled (persisted in `localStorage`). |
| **Offline-First Snappiness** | Instant state transitions, zero spinners, weighted spring physics, subtle haptic/detent feedback. | `<5 MB` neural model loads once in `<100 ms`; every route, pantry lookup, and craving drift runs locally in `<3 ms` with spring-choreographed transitions and optional subtle Web Audio mechanical ticks. |

### Strict Zero-Jargon Mandate (Hard Ban List)
The UI must **NEVER** display ML, math, or converter jargon anywhere in visible text, labels, tooltips, or placeholders:
- **BANNED WORDS:** `vector`, `embedding`, `latent`, `SVD`, `PCA`, `neural`, `AI`, `model`, `algorithm`, `cosine`, `similarity`, `match %`, `94%`, `score`, `translated into`, `DNA`, `weights`, `quantized`, `inference`, `token`, `dimension`, `z_soul`, `z_cuisine`, `converter`.
- **USE INSTEAD:**
  - `In a Japanese Kitchen` / `DEL → TYO` (instead of "Translated into Japanese")
  - `Direct Kin`, `Close Cousin`, `Kindred Spirit` + a 3-bar tactile signal pip (instead of "92% Match")
  - `What Travels` (instead of "Preserved latent features")
  - `At Customs` — *Left Behind* → *Picked Up* (instead of "Ingredient vector delta")
  - `What's on your counter?` (instead of "Enter ingredient tokens")
  - `Offline Atlas · 4,000+ Dishes` tucked discreetly inside the Passport info footer (instead of "Neural model loaded: 2.8 MB").

---

## 2. Verified Open Recipe Datasets (Zero Auth / Direct HTTP 200)

All URLs below were verified live with `HTTP 200` and require **no Kaggle login, no HuggingFace token, and no API key**. Together they download ~118 MB total and yield **~120,000+ real recipes** plus **2,414 canonical world dishes** with global regional metadata.

| # | Dataset | Verified Direct Download URL | Size | Records | Role in Pipeline |
|---|---|---|---|---|---|
| 1 | **Eitanli Cuisine Type** (HF Parquet) | `https://huggingface.co/datasets/Eitanli/cuisine_type/resolve/main/data/train-00000-of-00001-7af569c5aaab294c.parquet` | 54.31 MB | **74,465** | **Primary cuisine-labeled training backbone.** Full recipes with explicit `cuisine_type` tags across world kitchens. |
| 2 | **Food.com Recipes** (`AkashPS11`, HF CSV) | `https://huggingface.co/datasets/AkashPS11/recipes_data_food.com/resolve/main/recipes.csv` | 34.07 MB | **~30k+** | **Structured ingredients & ratings.** Pre-parsed `RecipeIngredientParts`, `Keywords` (cuisine/method tags), `AggregatedRating`, `ReviewCount`, `CookTime`, `Calories/Fat/Sugar/Protein`, `RecipeInstructions`. |
| 3 | **Epicurious 13k Recipes** (GitHub Raw CSV) | `https://raw.githubusercontent.com/josephrmartinez/recipe-dataset/main/13k-recipes.csv` | 26.60 MB | **13,501** | **High-craft culinary catalog enrichment.** Clean editorial dish names, refined techniques, and well-written ingredient lists. |
| 4 | **WorldCuisines Food-KB v1.1** (HF CSV) | `https://huggingface.co/datasets/worldcuisines/food-kb-v1.1/resolve/main/worldcuisines.csv` | 2.96 MB | **2,414** | **Global authenticity & regional anchor.** Authentic dish names, multilingual aliases, coarse/fine categories, countries, regions, and descriptions (essential for non-Western coverage). |
| 5 | *(Optional Expansion)* **Food.com Parsed 490k** (`Karo8870`, HF CSV) | `https://huggingface.co/datasets/Karo8870/food.com-parsed-dataset/resolve/main/parsed_recipes.csv` | 682.74 MB | **490,457** | Optional larger Food.com mirror if `@ml-engineer` wants deeper coverage of rare regional dishes (Datasets 1–4 are already plenty for a sharp 3,500–5,000 dish catalog + 100k+ training set). |

> **Catalog Quality Note for `@ml-engineer`:** Deduplicate aggressively by normalized canonical name + ingredient Jaccard similarity, filter out junk titles (`"Mom's Easy Crockpot Thing #2"`, `"Low-Fat Diet Mix"`), prioritize high-review/well-formed authentic dishes, and verify that famous culinary anchors (**Butter Chicken, Cacio e Pepe, Pad Thai, Ramen, Tacos al Pastor, Mapo Tofu, General Tso's Chicken, Pho, Paella, Biryani, Coq au Vin, Croissant, Tiramisu, Bibimbap, Chicken Katsu Curry, Shawarma, Ceviche, Shakshuka, Tagine, Gumbo**) are cleanly represented with authentic ingredients and methods.

---

## 3. The 16 World Kitchens (Geographic & Visual Atlas)

Every kitchen has a 3-letter IATA-style code, culinary hub city, exact coordinates for the Flighty World Map, signature stamp motif, and core pantry markers:

| Idx | `id` | `code` | `name` | `city` | `country` | `lat` | `lon` | `stampStyle` |
|---:|---|---|---|---|---|---:|---:|---|
| 0 | `indian` | `DEL` | Indian | New Delhi | India | 28.61 | 77.21 | `arch` |
| 1 | `chinese` | `SZN` | Chinese | Chengdu | China | 30.57 | 104.07 | `seal-square` |
| 2 | `japanese` | `TYO` | Japanese | Tokyo | Japan | 35.68 | 139.69 | `hanko-circle` |
| 3 | `korean` | `SEL` | Korean | Seoul | South Korea | 37.57 | 126.98 | `octagon` |
| 4 | `thai` | `BKK` | Thai | Bangkok | Thailand | 13.76 | 100.50 | `diamond` |
| 5 | `vietnamese` | `HAN` | Vietnamese | Hanoi | Vietnam | 21.03 | 105.85 | `double-ring` |
| 6 | `italian` | `NAP` | Italian | Naples | Italy | 40.85 | 14.27 | `oval-classic` |
| 7 | `french` | `PAR` | French | Paris | France | 48.86 | 2.35 | `hex-stamp` |
| 8 | `spanish` | `MAD` | Spanish | Madrid | Spain | 40.42 | -3.70 | `sunburst` |
| 9 | `greek` | `ATH` | Greek | Athens | Greece | 37.98 | 23.73 | `meander-rect` |
| 10 | `mexican` | `OAX` | Mexican | Oaxaca | Mexico | 17.07 | -96.73 | `ticket-notched` |
| 11 | `latin` | `LIM` | Peruvian & Latin | Lima | Peru | -12.05 | -77.04 | `wave-oval` |
| 12 | `levantine` | `BEY` | Middle Eastern | Beirut | Lebanon | 33.89 | 35.50 | `star-ring` |
| 13 | `turkish` | `IST` | Turkish | Istanbul | Turkey | 41.01 | 28.98 | `crescent-oval` |
| 14 | `moroccan` | `MAR` | Moroccan | Marrakech | Morocco | 31.63 | -7.98 | `pointed-arch` |
| 15 | `american` | `NYC` | American | New York | USA | 40.71 | -74.01 | `shield-rect` |

---

## 4. `<5 MB` In-Browser Neural Architecture (Disentangled Soul + Kitchen Model)

### Why Disentanglement Is Essential
Naive bag-of-ingredients embeddings fail at cross-kitchen exploration: `"Butter Chicken"` is dominated by Indian aromatics (`garam masala`, `fenugreek`, `cardamom`), so nearest neighbors in a single vector space return other Indian curries or weird spice-collision dishes instead of true structural counterparts like **Chicken Katsu Curry** (`TYO`), **Three-Cup / Kung Pao / General Tso's Chicken** (`SZN`), **Chicken Fricassée / Poulet Chasseur** (`PAR`), or **Pollo en Mole / Chicken Tinga** (`OAX`).

### Model Architecture (`FlavorNet-Tiny`, trained on ~80k–120k real recipes)
1. **Unified Culinary Vocabulary (`D_in = 640`, IDF-weighted sparse input `x`):**
   - `~550` canonical ingredients (normalized synonyms: e.g., `scallions → green onion`, `cilantro/coriander leaf → cilantro`, `heavy whipping cream → heavy cream`, `shoyu → soy sauce`)
   - `~45` canonical cooking techniques parsed from instructions/titles (`simmer`, `braise`, `stir-fry`, `deep-fry`, `roast`, `grill`, `steam`, `poach`, `sear`, `bake`, `emulsify`, `velvet`, `ferment`, `marinate`, `smoke`, `stew`, `glaze`, `char`, `broil`, `cure/raw`, etc.)
   - `~25` dish format tokens (`curry/gravy`, `noodle`, `pasta`, `soup/broth`, `dumpling`, `flatbread/taco`, `rice-dish`, `stir-fry`, `roast/grill`, `salad`, `pastry/dessert`, `skewer`, `stew/braise`, `sandwich/bun`, `dip/condiment`, `pancake/crepe`, `egg-dish`, `pizza/pie`, etc.)
   - `~20` texture/structure cues (`creamy`, `crispy`, `silky`, `brothy`, `sticky-glazed`, `tender-braised`, `flaky`, `chewy`, `bright-acid`, `smoky`, etc.)

2. **Neural Forward Graph (PyTorch/MPS training → `int8` Browser Inference):**
   ```text
   Input x (sparse D_in = 640)
      │
      ▼  Linear(640 → 192) + LayerNorm + GELU
      h (192)
      ├──▶ Soul Head:    Linear(192 → 48) + L2Norm  ──▶ z_soul (48-d, cuisine-invariant)
      │        ├──▶ Flavor Head:  Linear(48 → 6) + Sigmoid  ──▶ [rich, fiery, bright, savory, aromatic, sweet]
      │        ├──▶ Format Head:  Linear(48 → 16)           ──▶ dish format logits (training aux)
      │        ├──▶ Base Head:    Linear(48 → 8)            ──▶ primary protein/base logits (training aux)
      │        └──▶ [GRL(λ)] ──▶  Linear(48 → 16)           ──▶ adversarial kitchen classifier (forces invariance!)
      │
      └──▶ Kitchen Head: Linear(192 → 16)           ──▶ z_kitchen logits (16 world kitchens)

   Conditional Kitchen Decoder (used in training + live cross-kitchen scoring):
      [z_soul (48) ⊕ E_kitchen[k] (16)] ──▶ Linear(64 → 192) + GELU ──▶ Linear(192 → 640) ──▶ x_hat(k)
   ```

3. **Training Losses (Jointly Optimized):**
   - `L_recon`: Weighted BCEWithLogits reconstructing full `x` from `[z_soul, E_kitchen[y_kit]]` (gives `E_kitchen` the job of modeling regional pantry staples while `z_soul` learns universal structure, technique, protein, and sauce body).
   - `L_kitchen`: Cross-entropy on `z_kitchen` predicting true kitchen `y_kit` (powers live fridge-ingredient → kitchen glow!).
   - `L_adv`: Gradient Reversal Layer (`λ` annealed `0.0 → 0.35`) preventing `z_soul` from encoding kitchen identity!
   - `L_aux`: Supervised losses on 6-axis flavor targets (weakly labeled from nutrition + curated taste lexicon + cooking methods), dish format (16 classes), and primary base (8 classes: `poultry`, `red-meat`, `pork`, `seafood`, `tofu-legume`, `vegetable`, `grain-noodle`, `sweet-pastry`).

4. **Live Browser Inference Algorithms (`<3 ms` total):**
   - **Cross-Kitchen Route (`flyDish(originId, targetKitchenId)`):**
     1. Retrieve `z_soul(origin)` (dequantized from `int8`). If optional mood nudge is active, apply gentle step in flavor-gradient direction and re-normalize.
     2. Run Conditional Decoder in browser: `p_target = sigmoid(Dec([z_soul(origin), E_kitchen[targetKitchenId]]))` (`<0.4 ms`!).
     3. Score every candidate dish `j` in `targetKitchenId`:
        `S(j) = 0.58 * dot(z_soul[origin], z_soul[j]) + 0.24 * overlap(p_target, x[j]) + 0.12 * format_affinity(origin, j) + 0.06 * base_affinity(origin, j)`
     4. Apply diversity re-ranking (MMR / Jaccard name+ingredient suppression) so top 4 results (`primary` + 3 `alternates`) are genuinely distinct dishes.
     5. Generate grounded human explanations (`whatTravels` from shared techniques/format/texture/flavor peaks; `customsSwap.leaving` from origin ingredients with high origin-kitchen specificity not in destination; `customsSwap.arriving` from destination ingredients with high target-kitchen specificity not in origin; `customsSwap.kept` from literal shared ingredients).
   - **Freeform Pantry Discovery (`explorePantry(ingredients)`):**
     1. Map user strings → canonical vocab IDs (exact + stem + synonym map built into `atlas.json`) → sparse vector `x`.
     2. Run live neural Encoder in browser: `x → h → (z_soul, z_kitchen, flavor)` (`<0.5 ms`!).
     3. `kitchenGlow` = calibrated softmax/temperature blend of `z_kitchen` + top-dish concentration per kitchen.
     4. Score catalog dishes combining exact pantry recall (`|have| / |query|`), pantry precision (`|have| / |dish_key_ings|`), and neural `dot(z_soul, z_soul[j])`.
   - **Tasting Compass / Mood Drift (`exploreMood(moodVector)`):**
     - Score dishes by smooth RBF / cosine proximity on the neural 6-axis flavor profile `[rich, fiery, bright, savory, aromatic, sweet]` (optionally anchored near `baseDishId`'s `z_soul`), emitting live `kitchenGlow` + top dishes across the world.

5. **Strict `<5.0 MB` Bundle Budget (`app/public/model/`):**
   | File | Contents | Quantization / Format | Target Size (Raw) |
   |---|---|---|---:|
   | `weights.bin` | `W_enc1`, `W_soul`, `W_kit`, `W_flavor`, `E_kitchen`, `W_dec1`, `W_dec2`, biases & scales | `int8` symmetric per-row + `float32` scales | **~285 KB** |
   | `dishes.bin` | `N = 4,000` dish `z_soul` (`48 × int8`) + 6-axis `flavor` (`6 × uint8`) | Packed binary `Int8Array` / `Uint8Array` | **~216 KB** |
   | `atlas.json` | 16 kitchens, 640 vocab + synonyms, kitchen-specificity weights, featured IDs, 4,000 compact dish records (title, kitchen, format, base, cookMins, 1-line blurb, ing IDs, tech IDs, vegetarian flag) | Compact minified JSON (columnar or short keys) | **~1.5 – 2.2 MB** |
   | `flavorEngine.js` | Zero-dependency ES module (binary parser, int8 matmul, encoder/decoder, search, customs diff, haversine) | Pure ESM JS | **~20 KB** |
   | **TOTAL** | Entire `app/public/model/` directory | **Hard Cap: `< 5.0 MB` raw** | **`~2.0 – 2.8 MB` raw** (~0.8 MB gzip) |

---

## 5. Frozen JavaScript API Contract (`app/public/model/flavorEngine.js`)

`@ml-engineer` implements this exact ES Module interface; `@ui-artisan` builds directly against it.

```js
// ES Module import from the frontend:
import { loadFlavorEngine } from '/model/flavorEngine.js';

const engine = await loadFlavorEngine('/model');
```

### Type Definitions & Methods

```ts
interface Kitchen {
  id: string;           // e.g. 'japanese'
  index: number;        // 0..15
  code: string;         // 3-letter IATA code: 'TYO'
  name: string;         // 'Japanese'
  city: string;         // 'Tokyo'
  country: string;      // 'Japan'
  lat: number;          // 35.68
  lon: number;          // 139.69
  stampStyle: string;   // e.g. 'hanko-circle'
  dishCount: number;    // count in catalog
  staples: string[];    // 5 signature pantry items, e.g. ['soy sauce', 'dashi', 'mirin', 'miso', 'ginger']
}

interface FlavorProfile {
  rich: number;         // 0..1 (light & crisp ↔ silky, creamy, buttery)
  fiery: number;        // 0..1 (mild ↔ chili/peppercorn heat)
  bright: number;       // 0..1 (mellow ↔ citrus, vinegar, fresh herbs)
  savory: number;       // 0..1 (delicate ↔ deep umami, roasted, fermented)
  aromatic: number;     // 0..1 (simple ↔ warm spice, fragrant aromatics)
  sweet: number;        // 0..1 (dry/savory ↔ caramelized, sweet-glazed, dessert)
}

interface Dish {
  id: number;
  name: string;             // Clean title: "Butter Chicken"
  kitchenId: string;        // 'indian'
  kitchenCode: string;      // 'DEL'
  kitchenName: string;      // 'Indian'
  city: string;             // 'New Delhi'
  format: string;           // Human label: "Simmered Curry", "Noodles", "Flatbread", "Soup & Broth", etc.
  base: string;             // "Poultry", "Seafood", "Plant-Based", "Pasta & Grain", etc.
  cookMinutes: number;      // e.g. 40
  blurb: string;            // Concise 1-line evocative culinary note (<= 110 chars)
  ingredients: string[];    // 6–12 clean canonical ingredient names
  techniques: string[];     // 1–3 clean method verbs, e.g. ["Simmer", "Marinate", "Roast"]
  flavor: FlavorProfile;
  isVegetarian: boolean;
}

interface RouteDestination {
  dish: Dish;
  kinshipLabel: 'Direct Kin' | 'Close Cousin' | 'Kindred Spirit' | 'Scenic Detour';
  kinshipTier: 1 | 2 | 3 | 4;  // 1 = strongest (3-bar full), 2 = 2-bar, 3 = 1-bar, 4 = exploratory
  whatTravels: string[];       // 3–4 short craft phrases (e.g. "Velvety spiced gravy", "Tender poultry")
  customsSwap: {
    leaving: string[];         // 2–3 origin pantry items dropped
    arriving: string[];        // 2–3 destination pantry items stepping in
    kept: string[];            // 1–4 shared core ingredients
  };
}

interface FlightRoute {
  origin: Dish;
  targetKitchen: Kitchen;
  distanceKm: number;          // Real great-circle distance between hub cities
  primary: RouteDestination;
  alternates: RouteDestination[]; // 3 distinct alternate dishes in targetKitchen
}

interface EngineAPI {
  getStats(): { dishCount: number; kitchenCount: number; ingredientCount: number; bundleBytes: number };
  getKitchens(): Kitchen[];
  getKitchen(kitchenId: string): Kitchen | null;
  getFeaturedDishes(): Dish[]; // 8-10 iconic global anchors guaranteed in catalog
  getDish(id: number): Dish | null;
  searchDishes(query: string, opts?: { kitchenId?: string; vegetarianOnly?: boolean; limit?: number }): Dish[];
  getIngredients(query?: string, limit?: number): Array<{ name: string; count: number; popular: boolean }>;

  // 1. Cross-Kitchen Route (primary Flighty experience)
  flyDish(
    dishId: number,
    targetKitchenId: string,
    opts?: { mood?: Partial<FlavorProfile>; vegetarianOnly?: boolean; limit?: number }
  ): FlightRoute;

  // Computes top-1 preview for ALL 15 destination kitchens in <5ms (powers live map pins & hover cards)
  getAllKitchenRoutes(
    dishId: number,
    opts?: { mood?: Partial<FlavorProfile>; vegetarianOnly?: boolean }
  ): Record<string, { dish: Dish; kinshipTier: 1 | 2 | 3 | 4; kinshipLabel: string; distanceKm: number }>;

  // 2. Pantry / Fridge live neural encoder
  explorePantry(
    ingredients: string[],
    opts?: { kitchenId?: string; vegetarianOnly?: boolean; limit?: number }
  ): {
    recognized: string[];
    unrecognized: string[];
    kitchenGlow: Array<{ kitchenId: string; code: string; name: string; strength: number }>;
    dishes: Array<{ dish: Dish; have: string[]; need: string[]; affinityTier: 1 | 2 | 3 }>;
  };

  // 3. Tasting Compass / Craving Drift
  exploreMood(
    mood: Partial<FlavorProfile>,
    opts?: { kitchenId?: string; baseDishId?: number; vegetarianOnly?: boolean; limit?: number }
  ): {
    kitchenGlow: Array<{ kitchenId: string; code: string; name: string; strength: number }>;
    dishes: Array<{ dish: Dish; highlights: string[] }>;
  };
}
```

---

## 6. Flighty-Grade UX & Interaction Specification (`app/`)

### Core Layout: One Serene Spatial Stage (No Clutter, Zero Scroll Traps)

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  [ ✦ Flavor Atlas ]   ( Search any dish… ⌘K )   [ Route | Pantry | Craving ] │
│                                                 [ 🛂 Passport · 3 ]  [ ◐ ]   │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   ┌───────────────────────────┐            ·  PAR ──╮                        │
│   │  TASTING BOARDING PASS    │         NAP         │     ╭──▶ TYO           │
│   │  ───────────────────────  │                     ╰── DEL                  │
│   │  DEL  ──────────▶  TYO    │     OAX                      BKK             │
│   │  New Delhi         Tokyo  │                                              │
│   │  5,840 km · Direct Kin ███│                  [ Interactive World         │
│   │  ( Perforated Tear Line ) │                    Kitchen Map with          │
│   │                           │                    Glowing Great-Circle      │
│   │  Butter Chicken  ──▶      │                    Route Arcs & Stamps ]     │
│   │  Chicken Katsu Curry      │                                              │
│   │  "Crisp breaded chicken   │                                              │
│   │   folded into warm..."    │                                              │
│   │                           │                                              │
│   │  WHAT TRAVELS             │                                              │
│   │  • Rich spiced gravy      │                                              │
│   │  • Tender poultry         │                                              │
│   │                           │                                              │
│   │  AT CUSTOMS               │                                              │
│   │  − garam masala, cream    │                                              │
│   │  + curry roux, dashi      │                                              │
│   │                           │                                              │
│   │  [ 🛂 Stamp Passport ]    │                                              │
│   │  [ Depart from here → ]   │                                              │
│   │                           │                                              │
│   │  CONNECTING DISHES IN TYO │                                              │
│   │  · Oyakodon               │                                              │
│   │  · Miso Butter Chicken    │                                              │
│   │  · Teriyaki Chicken       │                                              │
│   └───────────────────────────┘                                              │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐  │
│  │  DEPARTURE STRIP:  [DEL] [SZN] [TYO●] [SEL] [BKK] [HAN] [NAP] [PAR] …  │  │
│  └────────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────────┘
```

### First-2-Seconds Magic (Cold Open Choreography)
1. **Immediate Arrival — No Empty State, No Onboarding Modal:**
   - The app opens directly onto an active, living route: **Butter Chicken (`DEL`) → Chicken Katsu Curry (`TYO`)** (or the user's last saved route if returning).
   - Within 150 ms of load, the saffron-amber great-circle arc traces across the Obsidian World Map from `DEL` to `TYO` with a luminous traveling pulse, and the Tasting Boarding Pass settles into place with a smooth spring.
   - Right at the top of the Boarding Pass is a subtle, 1-click **"Try:"** quick-board row of 6 iconic dishes (`Butter Chicken`, `Cacio e Pepe`, `Tacos al Pastor`, `Mapo Tofu`, `Pad Thai`, `Biryani`) plus the universal `⌘K` search bar so anyone immediately gets the magic in a single click.

### The 3 Effortless Lenses (Top Segmented Capsule)
1. **Route (Cross-Kitchen — Default):**
   - **Map Interaction:** Every one of the 16 kitchens is a crisp airport-beacon pin on the custom minimalist SVG world map (with real world continent silhouettes, subtle lat/lon graticule, and zero third-party map tiles or API keys!).
   - Hovering any kitchen pin previews its destination dish name right on the map (`PAR · Poulet Chasseur`, `OAX · Chicken Mole`, `SZN · Kung Pao Chicken`).
   - Clicking any kitchen pin OR any chip in the bottom **Destination Departure Strip** immediately arcs the flight path to that kitchen and flips the Tasting Boarding Pass (`<3 ms` compute, `420 ms` spring arc animation).
   - **Perforated Boarding Pass Card:**
     - Real semi-circular ticket notches on left/right borders with a hairline dashed perforation separating the **Flight Header** (`DEL → TYO`, city names, `5,840 km`, 3-bar kinship pip + `Direct Kin`) from the **Dish Reveal** (origin → destination title, 1-line evocative blurb, cook time, method pills, expandable full ingredient list).
     - **What Travels:** 3–4 crisp tactile pills describing shared craft & body.
     - **At Customs:** Clean two-row ledger (`Leaving DEL` with subtle strike/amber dot vs. `Arriving TYO` with crisp emerald/gold dot) + `Shared` strip.
     - **Chain-Fly ("Depart from here →"):** Promotes the destination dish to the new origin (`TYO`) and keeps the previous route faintly traced as a pale dotted history trail on the globe—letting users organically hop `DEL → TYO → PAR → OAX` in seconds!
     - **Stamp Passport (`🛂`):** Triggers a celebratory physical **Passport Stamp thump** micro-animation (`scale 1.55 → 1.0`, slight rotation, subtle Web Audio ink-stamp thud if sound enabled), increments the Passport badge, and permanently solidifies that route arc in your personal Atlas.
     - **Vegetarian Filter Pill (`🌿`):** One subtle toggle on the pass to keep routes plant-based without adding clutter.

2. **Pantry ("What's on your counter?"):**
   - The left floating sheet smoothly morphs into a sleek **Departure Board** while the World Map remains fully visible and alive!
   - Clean ingredient input with live autocomplete + 12 tactile one-tap seasonal ingredient chips (`chicken`, `garlic`, `ginger`, `tomato`, `tofu`, `miso`, `coconut milk`, `lime`, `chili`, `butter`, `mushroom`, `pasta`).
   - Every chip added runs `engine.explorePantry()` live in `<2 ms`:
     - **The World Map lights up**—kitchens with strong affinity pulse warmly in amber/emerald proportional to `kitchenGlow.strength`. Click any glowing kitchen on the map to filter the board to that kitchen!
     - **Departure Board Rows** (Flighty's unmistakable tabular alignment):
       `[TYO]`  **Miso Ginger Ramen**   ·  *Have 3/4* · `needs: dashi, noodles`  · `25m`
     - Clicking any row immediately opens that dish on the **Route** lens so you can inspect it or fly it to another kitchen!

3. **Craving ("Follow a Mood"):**
   - **Zero slider stacks!** Instead, two ultra-tactile controls inside the floating panel:
     - **6 One-Tap Craving Presets:** `Silky & Rich`, `Fiery & Bold`, `Bright & Lively`, `Smoky & Deep`, `Warm & Spiced`, `Crisp & Sweet`.
     - **Interactive Tasting Compass:** A sleek dark circular radar/compass disc (`200×200 px`) with four human cardinal directions (`BRIGHT` top, `RICH` bottom, `DELICATE` left, `FIERY` right) and a glowing draggable glass puck. Dragging the puck smoothly updates the World Map glow and the live Departure Board at 60fps!
   - Clicking any dish row opens it on the **Route** lens.

4. **Kitchen Passport Overlay (Flighty Passport Moment):**
   - Triggered by the top-right `Passport · N` pill. Slides open as a tactile dark-obsidian (or linen-cream in light mode) **Physical Passport Booklet** with subtle embossed header & gold foil accent:
     - **Lifetime Stats Strip (Tabular Mono):** `KITCHENS (e.g. 5 / 16)` · `ROUTES FLOWN` · `KM TRAVELED` · `STAMPED DISHES`.
     - **Bespoke SVG Customs Stamps Grid:** Every stamped route renders an authentic geometric passport ink stamp (matching each kitchen's `stampStyle`: `hanko-circle`, `seal-square`, `arch`, `octagon`, `hex-stamp`, etc.) slightly rotated (`-8°` to `+7°`) with kitchen code, dish name, and date.
     - **Saved Flight Log:** Clickable itinerary of stamped routes—clicking any entry closes the passport and re-flies that exact route!
     - **Subtle Sound Toggle + Offline Status Footer:** `Offline Atlas · 4,000+ Dishes · Zero Cloud Calls` + optional tactile audio toggle (`Muted` / `Tactile Ticks`).

---

## 7. Design Tokens (Color, Type, Elevation, Motion)

```css
/* Obsidian Cabin (Default Dark Theme) */
:root, [data-theme="dark"] {
  --bg-canvas: #08090C;
  --bg-ocean: #0B0D12;
  --bg-land: #151922;
  --stroke-coast: #252B3A;
  --stroke-grid: rgba(255, 255, 255, 0.035);

  --surface-pass: rgba(17, 20, 27, 0.88);
  --surface-elevated: #1A1E28;
  --surface-pill: rgba(255, 255, 255, 0.06);
  --surface-pill-hover: rgba(255, 255, 255, 0.11);
  --border-hairline: rgba(255, 255, 255, 0.09);
  --border-specular: rgba(255, 255, 255, 0.16);

  --ink-primary: #F5F7FA;
  --ink-secondary: #9CA3B5;
  --ink-muted: #62697C;

  --accent-route: #F5A623;       /* Flighty Route Amber / Saffron */
  --accent-route-glow: rgba(245, 166, 35, 0.35);
  --accent-emerald: #34D399;     /* Direct Kin / Pantry Have */
  --accent-ember: #F97316;       /* Leaving / Heat */
  --accent-cobalt: #60A5FA;      /* Passport Stamp Ink */
  --shadow-pass: 0 24px 64px rgba(0, 0, 0, 0.55), 0 1px 0 rgba(255, 255, 255, 0.08) inset;
}

/* Archival Paper (Light Theme) */
[data-theme="light"] {
  --bg-canvas: #F5F2EB;
  --bg-ocean: #EFECE3;
  --bg-land: #E3DEC9;
  --stroke-coast: #C9C2AE;
  --stroke-grid: rgba(15, 23, 42, 0.05);

  --surface-pass: rgba(255, 255, 255, 0.92);
  --surface-elevated: #FFFFFF;
  --surface-pill: rgba(15, 23, 42, 0.05);
  --surface-pill-hover: rgba(15, 23, 42, 0.09);
  --border-hairline: rgba(15, 23, 42, 0.09);
  --border-specular: rgba(255, 255, 255, 0.9);

  --ink-primary: #111318;
  --ink-secondary: #525866;
  --ink-muted: #848B9B;

  --accent-route: #D97706;
  --accent-route-glow: rgba(217, 119, 6, 0.28);
  --accent-emerald: #059669;
  --accent-ember: #EA580C;
  --accent-cobalt: #2563EB;
  --shadow-pass: 0 20px 50px rgba(15, 23, 42, 0.10), 0 1px 0 rgba(255, 255, 255, 0.9) inset;
}
```

- **Spring Curves:** `--ease-spring: cubic-bezier(0.22, 1, 0.36, 1)` (420 ms for route arc draw, 280 ms for ticket transitions, 180 ms for micro-taps).
- **World Map Geometry:** Pure self-contained lightweight SVG Natural Earth simplified landmass paths (~15 KB inline SVG) using equirectangular projection (`x = (lon + 180) / 360 * W`, `y = (90 - lat) / 180 * H`, cropped nicely to `lat -52..72` so Eurasia, Americas, Africa, and Asia-Pacific fill the viewport handsomely!). Zero external map tiles, 100% offline-instant!

---

## 8. Directory Structure & Ownership

```text
/Users/k/Development/tensorfish/xbookmark/flavor-atlas/
├── SPEC.md                        # (@researcher) This specification
├── ml/                            # (@ml-engineer) Data download, training, quantization, verification
│   ├── download_data.py           # Pulls verified open datasets into ml/raw/ (gitignored)
│   ├── build_corpus.py            # Canonicalizes ingredients, techniques, formats, 16 kitchens, 3.5k-5k dishes
│   ├── train_model.py             # Trains disentangled FlavorNet-Tiny (z_soul ⊥ z_kitchen + decoder)
│   ├── export_bundle.py           # int8 quantization + packs weights.bin, dishes.bin, atlas.json (<5 MB)
│   └── verify_model.mjs           # Node ESM verification: byte-size audit + 10+ cross-kitchen & pantry tests
└── app/                           # (@ui-artisan, except app/public/model/ owned by @ml-engineer)
    ├── server.mjs                 # Clean zero-dep Node static server on http://127.0.0.1:4400 (with gzip + MIME)
    └── public/
        ├── index.html             # Semantic shell + Inter/JetBrains Mono fonts (with system fallback)
        ├── styles.css             # Obsidian/Paper tokens, perforated boarding pass, passport stamps, motion
        ├── app.js                 # State, Route/Pantry/Craving controllers, Passport localStorage, Web Audio ticks
        ├── map.js                 # Minimalist World Kitchen SVG map, great-circle arcs, pulsing pins, tooltips
        ├── stamps.js              # Bespoke geometric SVG passport stamp generator (16 unique kitchen motifs)
        └── model/                 # (@ml-engineer) Strictly <5.0 MB total!
            ├── flavorEngine.js    # Zero-dep browser ESM inference engine matching Section 5 contract
            ├── weights.bin        # int8 quantized neural model weights
            ├── dishes.bin         # int8 dish z_soul + uint8 flavor profiles
            └── atlas.json         # Kitchens, vocab, compact 3.5k-5k dish catalog
```

---

## 9. Acceptance Bar & Verification Checklist

1. **Model Authenticity & Size (`@ml-engineer`):**
   - Trained on real downloaded datasets (Section 2), zero toy 20-dish hardcoding.
   - Total raw byte size of `app/public/model/` strictly **`< 5,000,000` bytes** (aim `2.0–3.2 MB`).
   - Live browser/Node verification proves high-craft, non-repetitive cross-kitchen transformations for:
     - `Butter Chicken` → `Japanese`, `Chinese`, `French`, `Mexican`, `Thai`
     - `Cacio e Pepe` → `Japanese`, `Chinese`
     - `Tacos al Pastor` → `Korean`, `Middle Eastern`
     - `Mapo Tofu` → `Indian`, `Italian`
     - Live freeform pantry queries (e.g., `["chicken", "ginger", "soy sauce"]`, `["tomato", "garlic", "basil", "olive oil"]`, `["coconut milk", "lime", "chili", "shrimp"]`).
2. **Flighty-Grade Craft & Zero Jargon (`@ui-artisan`):**
   - Running cleanly at `http://127.0.0.1:4400`, zero console errors, zero 404s.
   - Instant visual delight in `<2 seconds` with active glowing route arc on the World Kitchen Map + perforated Tasting Boarding Pass.
   - Zero banned AI/ML jargon anywhere in rendered DOM.
   - Both **Obsidian Night** (default) and **Archival Paper** (light) themes look crisp and editorial.
   - Full interactive flow works end-to-end against real `flavorEngine.js`: Cross-Kitchen routing, Chain-Flying ("Depart from here"), Pantry live discovery, Tasting Compass craving drift, and stamping/re-flying routes in the Kitchen Passport.
