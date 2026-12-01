# Flavor Atlas V2 — Fog-of-War 2D Taste Field Specification

> **Product Thesis:** Exploring 4,122 world dishes should feel like sweeping a warm lantern across an uncharted spice-and-flavor landscape with one thumb—calm, tactile, immediate, and directly reactive right where your attention already is. Zero aviation gimmicks, zero side-panel mutations, zero AI/ML jargon.

---

## 1. Research Synthesis: What Actually Makes Apple App of the Year & ADA Winners Feel Iconic

Studying recent Apple App of the Year & Apple Design Award winners—**How We Feel**, **Crouton**, **Not Boring**, **Gentler Streak**, **Halide**, **Kino**, **Endel**, **Things**, and **Bear**—reveals six universal craft laws that transcend any single app's skin or metaphor:

| Principle | Where It Shines | Concrete Rule for Flavor Atlas V2 |
|---|---|---|
| **1. Direct Manipulation at the Point of Attention** | *How We Feel* (fluid 2D Mood Meter), *Halide/Kino* (direct drag gestures), *Things* (continuous drag-insert). | **Feedback lives ON the canvas inside your clearing, never hidden in a detached sidebar or off-screen footer.** Dragging your thumb reveals dishes immediately around the lantern beam. |
| **2. Solve Thumb Occlusion Geometrically** | *How We Feel* (bubble physics expanding above thumb), *iOS Loupe* (vertical cursor offset), *Halide* (thumb-zone handles). | On touch devices, the **lantern focal beam floats `+72 px` above the thumb contact point** (tethered by a soft translucent thumb dot). Your finger acts as the lantern handle—it *never* covers a single dish title. |
| **3. Atmospheric Calm Over Visual Noise** | *Endel* (single breathing surface), *Bear* (generous whitespace + typographic restraint), *Gentler Streak* (warm, empathetic tone). | Never dump 4,122 cluttered dots onto the screen. A **living Fog of War** conceals the field behind warm painterly mist; faint breathing embers hint at dish density while only the **5–7 dishes inside your lantern** crystallize into crisp typography—and softly dissolve back into fog as you leave. |
| **4. Spatial Memory + Fluid Morphing** | *How We Feel* (continuous spectrum morphing), *Things* (spring layout choreography). | Swapping X or Y axes doesn't cut to a new page—**the same 4,122-dish world physically glides along spring curves (`520 ms`)** into a brand-new culinary geography under your lantern. |
| **5. Progressive Disclosure (Two Depths Only)** | *Crouton* (only the current cooking step; tap inline for details), *Kino* (clean viewfinder, pro controls one tap away). | **Depth 0 (Canvas):** Ambient fog + 5–7 bloomed dishes inside the lantern. **Depth 1 (Tasting Sheet):** Tap any bloomed dish to lift a calm, magazine-clean recipe card (ingredients, methods, kinship bridge, and one-tap *"Explore kin of this dish"*). No nested menus or modal mazes. |
| **6. Sensory Weight & Editorial Warmth** | *Not Boring* (weighted motion + micro-sound), *Crouton* (appetizing, human kitchen warmth), *Bear* (editorial craft). | Pair an appetizing editorial serif (`Fraunces`) with clean humanist sans (`Inter`), subtle spring inertia on the lantern, soft micro-detents when focus shifts between dishes (optional/muted-safe Web Audio + `navigator.vibrate(4)` where supported), and two culinary themes: **Warm Hearth** (candlelit espresso) and **Linen Paper** (sunlit ceramic). |

### Strict Language & Aesthetic Rules
- **BANNED — Zero AI/ML Jargon:** `vector`, `embedding`, `latent`, `SVD`, `PCA`, `neural`, `AI`, `model`, `algorithm`, `cosine`, `similarity`, `match %`, `94%`, `score`, `translated into`, `DNA`, `weights`, `quantized`, `inference`, `token`, `dimension`, `z_soul`, `z_cuisine`.
- **BANNED — Zero Aviation/Travel-App Tropes:** No world map, no IATA codes (`DEL`, `SZN`, `TYO`), no boarding passes, no flight arcs, no passports, no stamps, no kilometers, no customs checkpoints.
- **USE INSTEAD — Warm Culinary Language:**
  - Kitchen names in plain English: `Indian`, `Chinese`, `Japanese`, `Korean`, `Thai`, `Vietnamese`, `Italian`, `French`, `Spanish`, `Greek`, `Mexican`, `Peruvian & Latin`, `Middle Eastern`, `Turkish`, `Moroccan`, `American`.
  - Kinship language: `Direct Kin`, `Close Cousin`, `Kindred Spirit`, `Fresh Departure`.
  - Bridge language: `What Stays` (shared craft & texture), `Swaps Out` → `Steps In` (pantry shift).
  - Pantry language: `On Your Counter`, `Have 3 of 3`, `Add: miso, scallion`.

---

## 2. Core Experience: The Fog-of-War 2D Taste Field

### Spatial Architecture (Full-Bleed Canvas on Mobile `390×844` & Desktop `1440×900`)

```text
┌──────────────────────────────────────────────────────────┐
│  [ All Kitchens ▾ ]   [ 🔍 Dish or pantry… ]    [ ♡ ][ ◐ ]│  ← Whisper-thin floating top pills
│                                                          │
│                     FIERY & BOLD  ⇅                      │  ← Tappable Y-axis edge label
│                                                          │
│                 ·     ·          ·                       │  ← Faint embers beneath warm fog
│                      ╭──────────────╮                    │
│                    ╭─╯  Mapo Tofu   ╰─╮                  │
│     LIGHT        ╭─╯    Chinese · 25m ╰─╮      SILKY     │  ← Active Lantern Clearing
│    & CRISP  ⇄   │ ★ General Tso's      │   ⇄  & RICH    │    (5–7 non-overlapping dishes
│                 │   Chinese · 30m      │                 │     bloom directly in the beam;
│                  ╰─╮  Kung Pao       ╭─╯                 │     closest dish shows whisper!)
│                    ╰─╮   ··· ⊙ ···  ╭─╯                  │  ← Soft thumb tether (touch only)
│                      ╰──────────────╯                    │
│                 ·             ·       ·                  │
│                                                          │
│                    GENTLE & MILD                         │  ← Bottom Y-axis pole
│                                                          │
│  [ Taste ] [ Craft ] [ Sweet/Savory ] [ 🌿 Veg ]         │  ← Compact floating lens bar
└──────────────────────────────────────────────────────────┘
```

### How the Fog-of-War Lantern Works (Exact Physics & Ergonomics)

1. **The Living Fog Layer (HTML5 Canvas / Layered CSS+Canvas at 60fps):**
   - Full-viewport (`100dvw × 100dvh`, `touch-action: none` on the field so mobile dragging never scrolls or rubber-bands the page!).
   - Subtle four-corner atmospheric watercolor gradient that shifts softly with the active X/Y axes (e.g., *Light & Crisp* = cool sage/citrus tint; *Silky & Rich* = warm saffron/butter tint; *Fiery & Bold* = ember terracotta tint; *Gentle & Mild* = calm slate/cream tint — always restrained at 6–12% tint so readability is effortless).
   - Beneath the fog sit ~450–800 tiny, slow-breathing **culinary embers** representing the true distribution of the active dish pool (all 4,122 dishes, or all 270 dishes in the selected kitchen). They are NOT clickable scatter dots—they are atmospheric fireflies that tell your eye *"there is rich territory over there"* and smoothly flow across the screen when you swap axes!
   - An opaque-to-translucent **radial fog mask** covers the field except inside the **Lantern Beam** (`R = 148 px` on mobile, `R = 205 px` on desktop), which casts a warm, soft-feathered golden clearing with a subtle inner candlelight ring.

2. **Solving Thumb Occlusion (Mobile vs. Desktop):**
   - **Touch (`pointerType === 'touch'`):**
     - Touch down anywhere on the field: a soft `22 px` translucent **thumb anchor ring** rests under your thumb, while the **Lantern Beam Center smoothly offsets `72 px` straight ABOVE your thumb** (progressively easing the offset down to `20 px` only as your thumb approaches the top 15% of the canvas so the beam can still reach the top edge!).
     - Result: As you glide your thumb comfortably in the lower/middle ergonomic zone, the glowing clearing sweeps cleanly *above* your thumb where your eyes naturally look. Zero blocked labels!
     - **Lifting your thumb:** The lantern **stays parked** right where you left it! That means you can sweep with your thumb to find an intriguing cluster, lift your thumb, and effortlessly tap any of the 5–7 illuminated dishes right there in the clearing!
   - **Desktop (`pointerType === 'mouse'` / `'pen'`):**
     - Moving the pointer glides the lantern smoothly with gentle spring lag (`lerp = 0.22`) unless **locked** by clicking empty space (or simply moving over a bloomed dish chip, which gently dampens lantern drift so clicking a bloomed dish is effortless and never runs away from your cursor!).
     - Clicking/tapping a bloomed dish opens its **Tasting Sheet**.

3. **Organic Dish Bloom & Fog-Return Choreography:**
   - Every animation frame during movement (throttled cleanly to `queryField` in `< 0.7 ms`), the engine returns **5–7 spatially spaced dishes** inside the lantern radius (`minSpacing` guarantees zero overlapping pills!).
   - **Radial Emergence:** Each dish's opacity (`0 → 1`), scale (`0.84 → 1.0`), and blur (`3px → 0px`) map smoothly to its normalized distance from the lantern center.
   - **Focal Promotion:** The single dish closest to the lantern focal point softly elevates into the **Focused Dish**—displaying its title in `Fraunces` serif, kitchen name + cook time (`Chinese · 30m`), and a crisp 1-line tasting whisper (or when an Anchor Dish is active, its kinship pill `Direct Kin` + brief swap hint `− garam masala → + soy, ginger`) right on the canvas!
   - **Memory Trail (True Fog of War):** When a dish leaves the lantern radius, it does NOT snap out abruptly—it lingers for `480 ms` as a softening, desaturating ghost fading back into the warm mist.
   - **First-2-Seconds Cold Open:** The app opens with the lantern gently parked near an appetizing warm-rich crossroads (around `x = 0.62, y = 0.56`) so 6 real iconic dishes are already illuminated on frame 1, with a whisper-quiet 1-line hint (`Drag to sweep the lantern · Tap any dish to taste`) that dissolves permanently after the user's first drag!

---

## 3. Swappable 2-Axis Planes ("The Great Rearrangement")

Every single axis below is **100% backed by real data** from `FlavorNet-Tiny` (`atlas.json` + `dishes.bin` + `weights.bin`, staying at `~1.2 MB` raw / `0.7 MB` gzip!) and verified by `@ml-engineer` to have 219–483 unique values and low inter-axis correlation (`|r| < 0.35`).

### The 9 Model-Backed Culinary Axes

| Axis ID | Low Pole (`0.0`) | High Pole (`1.0`) | Short Name | Model Signal | Available |
|---|---|---|---|---|---|
| `richness` | `Light & Crisp` | `Silky & Rich` | Richness | Neural `rich - bright` (459 uniq) | Always |
| `heat` | `Gentle & Mild` | `Fiery & Bold` | Heat | Neural `fiery` (219 uniq) | Always |
| `savory_sweet` | `Sweet & Caramel` | `Deeply Savory` | Savory | Neural `savory - sweet` (398 uniq) | Always |
| `spice` | `Pure & Simple` | `Warmly Spiced` | Spice | Neural `aromatic` (231 uniq) | Always |
| `brightness` | `Mellow & Warm` | `Bright & Zesty` | Brightness | Neural `bright` (248 uniq) | Always |
| `effort` | `Quick Weeknight` | `Slow Ritual` | Pace | `log(cookMinutes)` + ingredient/technique layers (483 uniq) | Always |
| `texture` | `Brothy & Tender` | `Crisp & Charred` | Texture | Real `z_soul` projection (soup/braise ↔ crisp/grill) | Always |
| `kinship` | `Farther Afield` | `Direct Kin` | Kinship | Live `z_soul` + conditional kitchen decoder score to Anchor | When Anchor active |
| `pantry_shift` | `Familiar Pantry` | `New Pantry` | Pantry Shift | Real shared-ingredient vs regional pantry swap distance | When Anchor active |

### 4 Curated 2-Axis Presets (1-Tap Bottom Pill Bar) + Independent X/Y Axis Swapping
1. **Taste** *(Default)*: `X = richness` (`Light & Crisp ↔ Silky & Rich`), `Y = heat` (`Gentle & Mild ↔ Fiery & Bold`)
2. **Craft**: `X = effort` (`Quick Weeknight ↔ Slow Ritual`), `Y = texture` (`Brothy & Tender ↔ Crisp & Charred`)
3. **Balance**: `X = savory_sweet` (`Sweet & Caramel ↔ Deeply Savory`), `Y = spice` (`Pure & Simple ↔ Warmly Spiced`)
4. **Kinship** *(Auto-engages when a user anchors a dish like Butter Chicken!)*: `X = kinship` (`Farther Afield ↔ Direct Kin`), `Y = heat` (`Gentle & Mild ↔ Fiery & Bold`)

**Independent Axis Cycling:**
- Tapping the **horizontal axis edge label** (`LIGHT & CRISP ⇄ SILKY & RICH`) opens a tiny tactile popover right beside the edge to choose ANY of the available axes for X (if you pick the axis currently on Y, X and Y cleanly swap!).
- Tapping the **vertical axis edge label** (`GENTLE & MILD ⇅ FIERY & BOLD`) picks ANY axis for Y.
- **Smooth Morph Animation:** Whenever X or Y changes, both the ambient fog embers and the visible dishes **glide smoothly over `520 ms` (`cubic-bezier(0.22, 1, 0.36, 1)`)** to their newly projected positions, while the lantern gently re-focuses on what enters its clearing!

---

## 4. Native Cross-Kitchen Discovery & Counter Pantry (Zero Sidebars)

All three culinary superpowers work natively inside the **single Fog-of-War 2D canvas**:

### A. Kitchen Filter (`All Kitchens ▾` Top-Left Pill)
- Tap to open a clean floating horizontal ribbon of the 16 kitchens (*All Kitchens, Indian, Chinese, Japanese, Korean, Thai, Vietnamese, Italian, French, Spanish, Greek, Mexican, Peruvian & Latin, Middle Eastern, Turkish, Moroccan, American*).
- Picking a kitchen (e.g., **Chinese**) immediately reshapes the fog field to that kitchen's 270 dishes (quantile-normalized within the active pool so even a single kitchen fills 100% of the canvas gracefully!).

### B. Dish Anchor — *"Like Butter Chicken, in Chinese…"* (Seamless Neural Exploration)
- **Two natural entry points:**
  1. Tap the top Search pill (`🔍 Dish or pantry…`) and select any dish (including 6 quick-pick iconic anchors right at the top: *Butter Chicken*, *Cacio e Pepe*, *Tacos al Pastor*, *Mapo Tofu*, *Pad Thai*, *Tonkotsu Ramen*), **OR**
  2. Tap any dish you uncover in the fog → in its Tasting Sheet, tap **"Explore kin of this dish"**.
- **What happens immediately on the canvas:**
  - A compact, removable **Anchor Pill** appears gently below the top bar: `Anchored to Butter Chicken (Indian)  [ × ]` alongside a 1-tap kitchen switcher (`in Chinese ▾` or `Any Kitchen ▾`).
  - The canvas automatically morphs into the **Kinship Field** (`X: Farther Afield ↔ Direct Kin`, `Y: Gentle & Mild ↔ Fiery & Bold`), and the lantern glides softly to `(x = 0.86, y = 0.52)` — right into the **Direct Kin** heartland!
  - Directly inside the warm clearing bloom Butter Chicken's truest Chinese kin (*Chinese Curry Chicken*, *General Tso's Chicken*, *Sweet & Sour Chicken*, *Kung Pao Chicken*) — sweep **up** for fierier Chinese kin, sweep **down** for gentler silkier kin, or swap Y to `effort` (`Quick Weeknight ↔ Slow Ritual`) or `pantry_shift` (`Familiar Pantry ↔ New Pantry`)!
  - Right beneath the Focused Dish inside the clearing (and expanded in the Tasting Sheet) sits the real neural bridge:
    - **What Stays:** `Velvety simmer · Tender poultry · Warm spice`
    - **Swaps:** `− garam masala, fenugreek` → `+ soy sauce, ginger, scallion`
  - Tap **"Chain from here"** on *Chinese Curry Chicken* inside its Tasting Sheet to promote it as the new anchor and jump into *French* or *Mexican* next!

### C. Counter Pantry ("What's on your counter?")
- Inside the same clean top Search overlay (`🔍 Dish or pantry…`), a clean toggle tab lets you pick **2–5 ingredients** (`chicken`, `ginger`, `lime`, `miso`, `tomato`, `tofu`, `garlic`, `coconut milk`, `chili`, `butter`, `pasta`, `mushroom`, etc.) — or just type comma-separated ingredients directly!
- Once selected, a removable **Pantry Pill** (`Pantry: chicken, ginger, lime  [ × ]`) sits cleanly under the top bar and filters/weights the 2D Fog-of-War canvas so **every dish you illuminate with your lantern is cookable with your counter ingredients**, displaying `Have 3/3` (or `Needs: soy sauce, scallion`) right on the bloomed canvas chip!

### D. Tasting Sheet (Depth 1 — Tap Any Bloomed Dish)
- Clean, calm bottom sheet (mobile) / floating centered culinary card (desktop), styled like *Crouton* meets *Bear*:
  - Dish title in editorial `Fraunces` serif, kitchen + dish style (`Chinese · Wok & Glazed · 30 min`), evocative 1-line description.
  - **If Anchored:** Clean **Culinary Bridge** card (`Direct Kin` · *What Stays* chips · *Swaps Out* → *Steps In* ingredients).
  - **Ingredients** (clean tactile pill grid; highlights ingredients you already have if Pantry is active!) and **Techniques** (`Marinate · Sear · Simmer`).
  - **Tasting Profile:** 4 whisper-clean horizontal hairline bars (`Richness`, `Heat`, `Brightness`, `Spice` — purely visual craft, no percentages!).
  - **Two crisp actions:**
    1. **`Explore kin of this dish`** (anchors this dish on the canvas and lets you jump to any kitchen!)
    2. **`Save to Table` (`♡`)** (bookmarks to a calm local `Saved Table` drawer persisted in `localStorage`).

---

## 5. Visual & Typographic System (Warm Hearth + Linen Paper)

```css
/* Warm Hearth (Default Dark — Candlelit Bistro / Cast Iron) */
:root, [data-theme="dark"] {
  --bg-field: #110F0D;
  --bg-fog: rgba(17, 15, 13, 0.88);
  --lantern-core: rgba(246, 196, 126, 0.17);
  --lantern-ring: rgba(246, 196, 126, 0.34);

  --surface-glass: rgba(26, 23, 20, 0.82);
  --surface-card: #1C1815;
  --surface-pill: rgba(255, 248, 238, 0.07);
  --surface-pill-hover: rgba(255, 248, 238, 0.13);
  --border-hairline: rgba(255, 244, 230, 0.10);
  --border-focus: rgba(246, 196, 126, 0.48);

  --ink-primary: #F7F2EA;
  --ink-secondary: #B4AA9D;
  --ink-muted: #766D62;

  --accent-warm: #F0B35B;        /* Saffron Honey — lantern & active focus */
  --accent-herb: #6CC49B;        /* Sage Herb — pantry match & arriving */
  --accent-ember: #E87A54;       /* Terracotta Chili — fiery & swaps out */
  --accent-plum: #B794D8;        /* Fig Plum — kinship anchor */

  /* Subtle 4-corner quadrant watercolor mist (blended softly on canvas) */
  --quad-nw: rgba(232, 122, 84, 0.11);   /* Fiery + Light */
  --quad-ne: rgba(240, 179, 91, 0.13);   /* Fiery + Rich */
  --quad-sw: rgba(108, 196, 155, 0.10);  /* Gentle + Light */
  --quad-se: rgba(183, 148, 216, 0.09);  /* Gentle + Rich */
}

/* Linen Paper (Light — Sunlit Cookbook / Ceramic) */
[data-theme="light"] {
  --bg-field: #F4EFE6;
  --bg-fog: rgba(244, 239, 230, 0.86);
  --lantern-core: rgba(255, 253, 248, 0.72);
  --lantern-ring: rgba(201, 132, 46, 0.30);

  --surface-glass: rgba(255, 252, 247, 0.86);
  --surface-card: #FFFDF9;
  --surface-pill: rgba(31, 25, 20, 0.055);
  --surface-pill-hover: rgba(31, 25, 20, 0.10);
  --border-hairline: rgba(31, 25, 20, 0.09);
  --border-focus: rgba(196, 122, 34, 0.45);

  --ink-primary: #1F1915;
  --ink-secondary: #5E554C;
  --ink-muted: #93897E;

  --accent-warm: #C67822;
  --accent-herb: #2D8A62;
  --accent-ember: #C95531;
  --accent-plum: #7D5BA6;

  --quad-nw: rgba(201, 85, 49, 0.09);
  --quad-ne: rgba(198, 120, 34, 0.10);
  --quad-sw: rgba(45, 138, 98, 0.09);
  --quad-se: rgba(125, 91, 166, 0.08);
}
```

- **Typography:**
  - Editorial Display / Dish Titles: `'Fraunces', Georgia, 'Times New Roman', serif` (optical sizing, warm humanist curves, `-0.015em` tracking).
  - UI / Axis Labels / Metadata: `'Inter', -apple-system, BlinkMacSystemFont, sans-serif` (`tabular-nums` for cook minutes and counts).
  - Edge Axis Labels: `11px` uppercase tracked `+0.12em` semi-bold in `--ink-muted` (brightening to `--accent-warm` on hover/tap).

---

## 6. Frozen V2 Engine API Contract (`app/public/model/flavorEngine.js`)

`@ml-engineer` extends `flavorEngine.js` while keeping total `/model/*` strictly **`< 5 MB`** (expected `~1.22 MB` raw / `~0.70 MB` gzip) and preserving existing V1 methods for backward compatibility.

### New V2 Methods

```ts
interface AxisDef {
  id: 'richness' | 'heat' | 'savory_sweet' | 'spice' | 'brightness' | 'effort' | 'texture' | 'kinship' | 'pantry_shift';
  shortName: string;       // e.g. 'Richness'
  lowLabel: string;        // e.g. 'Light & Crisp'
  highLabel: string;       // e.g. 'Silky & Rich'
  requiresAnchor: boolean; // true only for 'kinship' and 'pantry_shift'
}

interface FieldPreset {
  id: 'taste' | 'craft' | 'balance' | 'kinship';
  label: string;           // 'Taste', 'Craft', 'Balance', 'Kinship'
  xAxis: AxisDef['id'];
  yAxis: AxisDef['id'];
  requiresAnchor: boolean;
}

interface FieldQueryOpts {
  xAxis: AxisDef['id'];
  yAxis: AxisDef['id'];
  x: number;               // Lantern focal X in [0, 1] (0 = left/low, 1 = right/high)
  y: number;               // Lantern focal Y in [0, 1] (0 = bottom/low, 1 = top/high)
  radius?: number;         // Normalized lantern radius (default 0.22)
  kitchenId?: string | null; // Optional filter to 1 of 16 kitchens (null = All Kitchens)
  anchorId?: number | null;  // Optional anchor dish ID (enables kinship/pantry_shift + bridge notes)
  pantry?: string[];         // Optional counter ingredients (filters/boosts dishes with overlap)
  vegOnly?: boolean;         // Optional vegetarian filter
  limit?: number;            // Max bloomed dishes returned (default 6, ideal 5–7)
  minSpacing?: number;       // Minimum normalized distance between returned dishes (default 0.085) to prevent overlap!
}

interface BloomedDish {
  dish: Dish;              // Full Dish object (id, name, kitchenId, kitchenName, format, base, cookMinutes, blurb, ingredients, techniques, flavor, isVegetarian)
  x: number;               // Quantile-normalized X in [0.06, 0.94]
  y: number;               // Quantile-normalized Y in [0.06, 0.94]
  dist: number;            // Euclidean distance from lantern focal point (x, y)
  focusWeight: number;     // Smooth falloff 1.0 (at center) → 0.0 (at radius edge)
  isPrimary: boolean;      // True for the single closest dish to the lantern center
  // Present whenever anchorId != null:
  relation?: {
    kinshipLabel: 'Direct Kin' | 'Close Cousin' | 'Kindred Spirit' | 'Fresh Departure';
    kinshipTier: 1 | 2 | 3 | 4;
    whatStays: string[];   // 2–3 concise phrases (e.g. ["Velvety simmer", "Tender poultry"])
    leaving: string[];     // 2–3 origin pantry items swapped out
    arriving: string[];    // 2–3 destination pantry items stepping in
    kept: string[];        // 1–4 shared core ingredients
  };
  // Present whenever pantry.length > 0:
  pantryMatch?: {
    have: string[];
    need: string[];        // 1–3 key missing ingredients
  };
}

interface FieldQueryResult {
  activeCount: number;     // Total dishes currently in the active pool (e.g., 4122 or 270)
  xAxis: AxisDef;
  yAxis: AxisDef;
  dishes: BloomedDish[];   // 5–7 spatially well-separated dishes inside/near lantern
  primary: BloomedDish | null; // Convenience ref to dishes[0]
}

interface BackdropPoint {
  id: number;
  x: number;               // Same quantile-normalized [0.06, 0.94] space as queryField!
  y: number;
  kitchenIndex: number;
  weight: number;          // 0.3..1.0 subtle ember brightness (boosted for kinship/pantry/iconic dishes)
}

// --- V2 Engine Methods to Add ---
engine.getAxes(opts?: { hasAnchor?: boolean }): AxisDef[];
engine.getFieldPresets(opts?: { hasAnchor?: boolean }): FieldPreset[];

// Returns deterministic, cached normalized (x, y) ember coordinates for ambient fog rendering (<0.8 ms).
// Because dish IDs stay stable across axis swaps, the UI can smoothly interpolate every ember from old (x,y) → new (x,y)!
engine.getFieldBackdrop(opts: {
  xAxis: AxisDef['id'];
  yAxis: AxisDef['id'];
  kitchenId?: string | null;
  anchorId?: number | null;
  pantry?: string[];
  vegOnly?: boolean;
  maxPoints?: number;      // Default 420 (sampled deterministically by ID so embers glide cleanly on axis swaps!)
}): {
  activeCount: number;
  points: BackdropPoint[];
  suggestedLantern?: { x: number; y: number }; // e.g., when anchor+kitchen set, aims smoothly at Direct Kin cluster!
};

// <1 ms spatial lantern query for 60fps dragging
engine.queryField(opts: FieldQueryOpts): FieldQueryResult;

// Exact grounded culinary bridge between any anchor dish and any inspected dish
engine.getDishRelation(anchorId: number, targetId: number): BloomedDish['relation'];
```

### Crucial Mathematical Detail for `@ml-engineer` (Smooth Spread & Zero Clumping)
1. **Pool-Relative Quantile Normalization (`[0.06, 0.94]`):**
   - For any active pool (`kitchenId`, `vegOnly`, `pantry`), compute rank-normalized coordinates `u ∈ [0.06, 0.94]` for each requested axis, using a deterministic tiny hash-based tie-breaker (`±0.002` from dish `id`) so ties never stack on the same pixel and coordinates are 100% stable across frames!
   - Cache the projected `Float32Array` per `(poolKey, axisId)` so dragging at 60fps performs **zero re-sorting** (`< 0.5 ms` per `queryField` call!).
2. **Non-Overlapping Greedy Spatial Selection (`minSpacing`):**
   - Sort candidate dishes within `radius` (or fallback nearest if user drags into an ultra-sparse edge) by distance to `(x, y)` (with a gentle `12%` tie-bias toward well-known/featured/high-affinity dishes so famous classics shine cleanly!).
   - Greedily select up to `limit` (default `6`) dishes such that each selected dish is at least `minSpacing` (default `0.09` normalized units) away from previously selected dishes. That guarantees the UI never gets ugly piled-up overlapping dish cards!
3. **Deterministic Ember Sampling for Axis Morphs:**
   - In `getFieldBackdrop`, select the same deterministic subset of dish IDs for a given filter pool regardless of `xAxis`/`yAxis` (e.g., stride/hash order with featured dishes always included). That way, when the user swaps `X` or `Y`, the UI maps `point.id` from old `(x, y)` → new `(x, y)` and animates every ember smoothly across the canvas!
4. **Anchor Quality Check (`Butter Chicken` → `Chinese`):**
   - When `anchorId = Butter Chicken (0)` and `kitchenId = 'chinese'` on the **Kinship Field** (`xAxis = 'kinship'`, `yAxis = 'heat'`), `suggestedLantern` points right to the top Chinese kin (`x ≈ 0.88`, `y ≈ 0.52`), and `queryField` at that spot surfaces unmistakable Chinese kin (*Chinese Curry Chicken*, *General Tso's Chicken*, *Sweet & Sour Chicken*, *Kung Pao Chicken*) with crisp `whatStays`, `leaving`, `arriving`!

---

## 7. Acceptance Bar & Verification Checklist (V2)

1. **Zero Regression on Model Craft (`@ml-engineer`):**
   - Total `/app/public/model/` strictly `< 5.0 MB` (target `~1.22 MB` raw / `~0.70 MB` gzip).
   - `node ml/verify_model.mjs` passes all 9 axes distribution checks (`min ≥ 0.05`, `max ≤ 0.95`, uniform quadrant coverage), `< 1 ms` `queryField` latency, non-overlapping spacing invariant, and authentic `Butter Chicken → Chinese/Japanese/French/Mexican` kinship + swap bridges.
2. **Thumb-First Direct Manipulation & Polish (`@ui-artisan`):**
   - Verified visually at BOTH **Mobile (`390×844`)** and **Desktop (`1440×900`)** on `http://127.0.0.1:4400`, zero console errors, zero 404s.
   - Touch drag moves lantern **above** the thumb (zero occlusion); lifting thumb leaves lantern parked so tapping bloomed dishes works effortlessly; drifting away dissolves dishes back into warm fog.
   - Swapping X or Y axes (both via presets and via tapping the edge labels) visibly morphs the dishes and embers into a new culinary geography.
   - Anchoring *Butter Chicken* + selecting *Chinese* smoothly switches to the Kinship Field and reveals real Chinese kin right inside the lantern clearing with `What Stays` / `Swaps Out` → `Steps In` visible right where your eyes are.
   - Zero aviation/airport UI elements, zero side panels hiding feedback, zero AI/ML jargon anywhere in the rendered DOM.
   - Both **Warm Hearth** (dark) and **Linen Paper** (light) themes feel serene, appetizing, and award-worthy.
