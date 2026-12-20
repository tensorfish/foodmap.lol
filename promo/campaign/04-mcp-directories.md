# MCP directory submissions — Foodmap.lol

Endpoint: `https://foodmap.lol/mcp` · Transport: Streamable HTTP (JSON-RPC 2.0) · Auth: none (public, read-only) · Docs: https://foodmap.lol/connect/

## Shared fields (copy into every form)

- **Name:** Foodmap.lol — World Culinary Atlas
- **Short description (≤80 chars):** Translate any dish across 213 countries, shift flavors, and remix cooking methods.
- **Long description:** Explore 15,977 authentic dishes across all 213 countries and territories. Translate any dish into its closest culinary twin in another nation (e.g. Butter Chicken → Japan: Chicken Katsu Curry; Samosa → Finland: Karjalan Piirakka; Tonkotsu Ramen → South Korea: Jeju Gogi-guksu), shift any dish along the Flavor Compass (spicier, tangier, sweeter, richer, lighter), remix cooking methods and cook times, or search thousands of multilingual ingredient synonyms. Every answer deep-links into the interactive 3D globe at foodmap.lol.
- **Category:** Food & Drink / Travel / Reference
- **Privacy:** https://foodmap.lol/privacy/ · **Terms:** https://foodmap.lol/terms/
- **Test prompts:**
  1. `Translate Butter Chicken to Japan and Ethiopia using Foodmap.`
  2. `Find the closest Finnish equivalent to Samosa.`
  3. `Make Boeuf Bourguignon into a 20-minute weeknight skillet dish.`
  4. `Build an authentic 4-course dinner menu from Bhutan.`

## Where to submit

| Directory | URL | Notes |
|-----------|-----|-------|
| Official MCP Registry | registry.modelcontextprotocol.io | Requires GitHub login |
| Glama | glama.ai/mcp | Paste endpoint + docs URL |
| Smithery | smithery.ai | Paste endpoint; set auth = none |
| PulseMCP | pulsemcp.com/servers | Paste endpoint + description |
| Awesome MCP Servers (GitHub PR) | github.com/punkpeye/awesome-mcp-servers | PR body below |
| OpenAI ChatGPT App Directory | platform.openai.com/plugins | Use shared fields; test prompts above |
| Meta Muse Connectors | platform.muse.ai | Connection type: Existing MCP |

## Awesome MCP Servers PR

**Title:** Add Foodmap.lol — world culinary atlas MCP server

**Body:**

> Adds Foodmap.lol, a free public read-only Streamable HTTP MCP server (`https://foodmap.lol/mcp`) that translates any dish across 213 countries (15,977 dishes), with flavor shifting and cooking-method remixing. Docs: https://foodmap.lol/connect/

**Entry (alphabetical, under Food):**

```markdown
- [Foodmap.lol](https://foodmap.lol/connect/) - Translate any dish across 213 countries and 15,977 dishes; flavor compass and cooking-method remixing. Free, public, read-only MCP server.
```

## Verify before submitting

```bash
curl -s -X POST https://foodmap.lol/mcp -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}' | head -c 300
# expect: tools including translate_dish_to_country
```
