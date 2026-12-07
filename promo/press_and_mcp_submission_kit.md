# Foodmap.lol — MCP Directory Submission & Tier-1 Press Pitch Kit

Everything below is ready to copy-paste once `main` finishes deploying (`https://foodmap.lol/mcp`, `/connect/`, `/study/`, `/cuisine/`, `/privacy/`, `/terms/`).

---

## 1. OpenAI ChatGPT App Directory Submission (`platform.openai.com/plugins`)

- **App Name:** `Foodmap.lol — World Culinary Atlas`
- **Short Description (<= 80 chars):** `Translate any dish across 213 countries, shift flavors, and remix cooking methods.`
- **Full Description:**
  > Explore 15,209 authentic dishes across all 213 countries and territories. Translate any dish into its closest culinary twin in another nation (e.g., Butter Chicken → Japan, Samosa → Finland, Tonkotsu Ramen → Korea), shift any dish along the Flavor Compass (spicier, tangier, sweeter, richer, lighter), remix cooking methods & cook times, or search 4,174 multilingual & CJK ingredient synonyms. Every answer links directly into the interactive 3D Globe at foodmap.lol.
- **Remote MCP Server URL:** `https://foodmap.lol/mcp`
- **Transport:** Streamable HTTP (JSON-RPC 2.0)
- **Authentication:** `None` (public read-only server; all 5 tools declare `readOnlyHint: true`)
- **Privacy Policy URL:** `https://foodmap.lol/privacy/`
- **Terms of Use URL:** `https://foodmap.lol/terms/`
- **Support / Documentation URL:** `https://foodmap.lol/connect/`
- **Test Prompts for OpenAI Reviewers:**
  1. `Translate Butter Chicken to Japan and Ethiopia using Foodmap.`
  2. `Find the closest Finnish equivalent to Samosa.`
  3. `Make Boeuf Bourguignon into a 20-minute weeknight skillet dish.`
  4. `Search for vegetarian dishes containing 花椒 (Sichuan peppercorn).`
  5. `Build an authentic 4-course dinner menu from Bhutan.`

---

## 2. Meta Muse Connector Platform Submission (`platform.muse.ai`)

- **Connection Type:** `Existing MCP`
- **Connector Name:** `Foodmap.lol`
- **Endpoint URL:** `https://foodmap.lol/mcp`
- **Authentication:** `None / Public Read-Only` (`/.well-known/oauth-authorization-server` returns clean `404` JSON; invalid JSON returns strict JSON-RPC `-32700`).
- **Category:** Food & Drink / Travel / Reference
- **Documentation URL:** `https://foodmap.lol/connect/`
- **Privacy Policy URL:** `https://foodmap.lol/privacy/`
- **Terms of Service URL:** `https://foodmap.lol/terms/`
- **Test Instructions for Meta Reviewers:** No login or credentials required. Call `tools/list` then test `translate_dish_to_country({"dishName": "Tonkotsu Ramen", "targetCountry": "South Korea"})` and `explore_country_cuisine({"country": "Bhutan", "course": "dessert"})`.

---

## 3. Free MCP Directories (Submit in 2 Minutes Each)

Paste `https://foodmap.lol/mcp` and `https://foodmap.lol/connect/` into:
- **Official MCP Registry** (`registry.modelcontextprotocol.io`)
- **Smithery** (`smithery.ai`)
- **Glama** (`glama.ai/mcp`)
- **PulseMCP** (`pulsemcp.com/servers`)
- **Awesome MCP Servers** PR on GitHub

---

## 4. Journalist Pitch Emails (Data Journalism Angle — Real Dofollow Editorial Coverage)

> **Tip:** Send short, plain-text emails (no attachments, no press-release fluff) directly to editors/writers at **Gastro Obscura**, **Kottke.org** (`jason@kottke.org`), **FlowingData** (`nathan@flowingdata.com`), **Serious Eats**, **Eater**, **Lifehacker**, and **NYT Cooking** tips.

### Subject Line Options
- `We mapped 15,209 dishes across all 213 countries — Comoros & the Cook Islands are 61.5% culinary twins across 15,572 km`
- `Interactive 3D food globe + 213×213 world cuisine similarity study (free, zero login)`
- `Data story: Which two countries on opposite sides of Earth share the most culinary DNA?`

### Email Body (Copy-Paste & Personalize First Line)
> Hi [Name],
>
> I built an interactive 3D culinary atlas called **Foodmap.lol** (https://foodmap.lol) that maps **15,209 authentic dishes across all 213 countries** so you can click any dish — say Samosa, Ramen, or Butter Chicken — and fly it to any other country to see its closest local culinary twin (plus what ingredients stay and swap).
>
> We just ran a **213×213 World Cuisine Similarity Study** across all 22,578 country pairs (https://foodmap.lol/study/), and a few findings jumped out:
> - **Longest-distance surprise twins:** Comoros and the Cook Islands share **61.5%** pantry similarity despite being **15,572 km** apart (and Comoros ↔ Vanuatu hit **61.6%** across **13,121 km**).
> - **Historical & rainforest bridges:** Gabon ↔ French Guiana (**60.9%**, 7,213 km) and Iran ↔ Morocco (**60.1%**, 5,642 km) cluster tightly across oceans.
> - **Most singular cuisines on Earth:** North Korea (**19.6%** avg global overlap), South Korea (**23.4%**), and Bhutan (**24.5%**) have the most chemically distinct pantries of any nations.
> - **Cross-border dish twins:** Tonkotsu Ramen → Korea's *Jeju Gogi-guksu*; Polish Pierogi Ruskie → Bhutan's *Hoentay* buckwheat dumplings; Butter Chicken → Gabon's *Poulet Nyembwé*.
>
> Everything is free, runs locally in the browser in <0.2ms, and uses open-licensed datasets (Wikidata CC0, WorldCuisines CC BY-SA, Open Food Facts ODbL). Happy to export raw CSVs or custom country pairs if you'd like to cover it!
>
> Best,
> [Your Name]
> https://foodmap.lol | https://foodmap.lol/study/

---

## 5. Community Launch Posts (Post From Your Real Account!)

### Hacker News (`Show HN`)
- **Title:** `Show HN: Foodmap.lol – 15,209 dishes across 213 countries in a 3.8MB browser neural engine + MCP`
- **URL:** `https://foodmap.lol`
- **First Comment:**
  > Hey HN! I built Foodmap.lol — an interactive 3D culinary globe where you pick any of 15,209 dishes across all 213 countries and translate it to any other nation (e.g., Samosa → Finland gives *Lihapiirakka* / *Karjalan Piirakka*; Tonkotsu Ramen → Korea gives *Jeju Gogi-guksu*), shift it along a Flavor Compass, or remix cooking technique & time.
  >
  > Tech notes you might find interesting:
  > - Zero backend ML inference: the entire 15,209-dish catalog + int8 quantized embeddings (`FAL9`/`DSH9`) is **3.80 MB gzipped** and runs in the browser at **~0.12 ms/frame**.
  > - Built a 213×213 world cuisine similarity study from the vectors: https://foodmap.lol/study/ (Comoros ↔ Cook Islands hit 61.5% similarity across 15,572 km; Korea & Bhutan are the most singular cuisines on Earth).
  > - Exposed the exact same engine as a free public read-only Streamable HTTP MCP server at `https://foodmap.lol/mcp` (docs: https://foodmap.lol/connect/) for ChatGPT, Meta Muse, Claude, and Cursor.
  >
  > Would love feedback on your home country's Page-1 dishes — we spent 32 automated critique rounds purging scraped junk and lifting all 213 countries to >=16 authentic dishes across all 4 courses!

### Reddit (`r/InternetIsBeautiful` & `r/cooking`)
- **Title:** `I mapped 15,209 authentic dishes across all 213 countries so you can fly any dish to another country and see its local culinary twin`
- **Link:** `https://foodmap.lol`
- **Comment:** Mention the 213×213 similarity study (`https://foodmap.lol/study/`), share 3 fun pairs (`Samosa → Finland`, `Tonkotsu Ramen → Korea`, `Butter Chicken → Gabon`), and invite people to check their home country and drop missing dishes via the feedback button!

### Reddit (`r/DataIsBeautiful`)
- **Title:** `[OC] We computed a 213×213 culinary similarity matrix across 15,209 authentic world dishes — Comoros & Cook Islands (15,572 km apart) share 61.5% pantry DNA`
- **Post:** Screenshot of the `/study/` similarity table + interactive link (`https://foodmap.lol/study/`) + methodology comment citing Wikidata CC0, WorldCuisines CC BY-SA, and Open Food Facts ODbL.

---

## 6. Next Step for Google Rankings (Google Search Console — 2 Minutes)
1. Open [Google Search Console](https://search.google.com/search-console) → Add property `foodmap.lol`.
2. Submit `https://foodmap.lol/sitemap.xml` (**719 canonical pages**: `/`, `/study/`, `/connect/`, `/cuisine/`, all **213 country guides**, and **500 iconic dish comparison pages**).
3. Request indexing on `/`, `/study/`, and `/connect/` immediately.
