# Show HN

**Title:** Show HN: Foodmap.lol – 15,977 dishes across 213 countries in a browser neural engine + MCP server

**URL:** https://foodmap.lol

**First comment (post immediately after submitting):**

> Hey HN! I built Foodmap.lol — an interactive 3D culinary globe where you pick any of 15,977 dishes across all 213 countries and translate it to any other nation, e.g. Samosa → Finland gives *Karjalan Piirakka*, Tonkotsu Ramen → South Korea gives *Jeju Gogi-guksu*, Butter Chicken → Japan gives *Chicken Katsu Curry*. You can also shift a dish along a Flavor Compass (Spicy ↔ Sweet, Rich ↔ Tangy, Savory ↔ Aromatic) and remix cooking technique and time.
>
> Tech notes:
> - Zero backend ML inference: the catalog and quantized model run entirely in the browser, with a 60fps flavor compass and a dot-matrix 3D Earth.
> - From the same vectors I computed a 213×213 World Cuisine Similarity Study — all 22,578 country pairs: https://foodmap.lol/study/ — Spain ↔ Chile are 64.1% pantry-similar across 10,702 km; Comoros ↔ Cook Islands 63.4% across 15,572 km; North Korea is the most singular cuisine on Earth (20.1% average overlap).
> - The engine is also exposed as a free, public, read-only Streamable HTTP MCP server at `https://foodmap.lol/mcp` (docs: https://foodmap.lol/connect/) for ChatGPT, Meta Muse, Claude, and Cursor.
>
> Would love feedback on your home country's dishes — check the country guides at https://foodmap.lol/cuisine/ and flag a poor match or request a missing dish from the site itself.
