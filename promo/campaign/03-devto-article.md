# Dev.to / Hashnode article — publish as-is (adapt front-matter per platform)

**Title:** Comoros and the Cook Islands share 63.4% of their pantry DNA. I computed culinary similarity for all 213 countries.

**Tags:** data, food, javascript, webdev

---

Every cuisine is a pantry. A pantry is a set of ingredients. And a set of ingredients can be compared.

That is the whole idea behind the 213×213 World Cuisine Similarity Study: take 15,977 dishes across all 213 countries and territories, turn each country's cuisine into a vector of what its dishes actually use, and measure every pair — all 22,578 of them. The result is a similarity matrix that turns out to be a surprisingly good map of history, trade, and geography.

## The unsurprising neighbours

The closest pairs are the ones you would guess. Vanuatu and the Solomon Islands are 83.7% similar (coconut milk, taro, banana). India and Pakistan: 80.8%. Malaysia and Indonesia: 79.2%. Geography writes most of the matrix.

## The distant twins

The interesting pairs are the ones geography should have kept apart:

- **Spain ↔ Chile — 64.1%, 10,702 km apart.** Shared: white wine, bell pepper, smoked paprika. Colonial trade routes, frozen into a pantry.
- **Comoros ↔ Cook Islands — 63.4%, 15,572 km apart.** Shared: coconut milk, lime, breadfruit. Two Indian Ocean / Pacific island food cultures converging on the same tropical pantry.
- **Comoros ↔ Vanuatu — 61.7%, 13,121 km.** Same story, further out.
- **Spain ↔ Mexico — 62.1%, 9,032 km.** Chorizo, olive oil, tomato.

These are not "cuisines that influence each other". They are independent food cultures that arrived at the same ingredient set — because the same climate, the same crops, and the same trade winds wrote them.

## The most singular cuisines on Earth

Flip the matrix and the outliers are the cuisines that share the least with everyone else:

- **North Korea — 20.1% average global overlap** (closest: South Korea)
- **South Korea — 24.4%** (closest: North Korea)
- **Bhutan — 25.0%** (closest: Nepal)
- **Liechtenstein — 24.8%** (closest: Switzerland)

Korea's fermented, chili-forward pantry and Bhutan's chilli-cheese world are genuinely distinctive — the data agrees with what food writers have said for decades, but now with a number attached.

## What this is for

The study is the data layer of [Foodmap.lol](https://foodmap.lol) — an interactive 3D globe where you can pick any dish and see its closest twin in another country. Samosa in Finland is Karjalan Piirakka. Tonkotsu Ramen in South Korea is Jeju Gogi-guksu. Butter Chicken in Japan is Chicken Katsu Curry. The engine runs entirely in the browser, and the same model is exposed as a free MCP server at `https://foodmap.lol/mcp` if you want to ask an LLM about it.

If your country's dishes look wrong, tell the site — there is a flag button on every match, and the catalog is built from that feedback.

**Explore the full study:** https://foodmap.lol/study/ · **Globe:** https://foodmap.lol · **MCP docs:** https://foodmap.lol/connect/
