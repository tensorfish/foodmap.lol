# foodmap.lol Live & Trending Worker

The `foodmap-live` API Worker serves `foodmap.lol/api/*` and `/mcp`. The separate `foodmap-lol` Worker hosts the frontend (`app/public/`) on the custom domain.

- **Presence & Live Feed:** SQLite-backed Durable Object (`LiveHub`) with WebSocket Hibernation (`$0` idle duration cost).
- **Analytics & Trending:** UTC daily counts in Cloudflare D1, normally flushed every 30s.
- **Scale & Cost Safety:** Coalesced 2s broadcasts, a dish activity feed without search text, and automatic overflow fallback to 5s edge-cached `/api/live/snapshot`.

## Analytics and privacy

`POST /api/t` accepts bounded, origin-checked JSON. A 204 means LiveHub queued the counters, not that the browser can guarantee delivery. A 400 indicates invalid input; 503 indicates ingestion failed. Monitor `analytics_ingest_failed` and `analytics_flush_failed` in Worker logs. Failed D1 writes retry from durable snapshots. Keep `analytics_flush` with the daily tables; it records the last committed batch per hub to prevent duplicate counts after a lost acknowledgement.

- `search_outcome_daily`: one settled attempt, not every keystroke. `search_outcome` records a normalized query, source (`typed`, `chip`, `place`), vegetarian flag, outcome (`selected`, `miss`, `abandoned`, `reformulated`, `browse`, `compare`), result bucket (`0`, `1`, `2-5`, `6-10`, `11+`) and one-based rank or zero for no selection. Search text is filtered before sending and checked again by the Worker; single-letter terms, numbers, links, email addresses and terms over 48 characters are excluded. Use this table, not `query_daily`, to measure the mix of recorded outcomes.
- `search_geo_report`: Cloudflare country, outcome and version only, with at least five actions per daily cell. Use this view rather than publishing small cells from `search_geo_daily`. No query, client-supplied location, visitor ID or session ID is used in this breakdown.
- `match_response_daily`: `match_response` counts `compare`, `accepted`, `good`, `bad`, `ingredients` and `country` by origin and target catalog IDs and plane (`globe`, `palate`, `craft`). It does not increment `pair_daily`.
- Both new event types require `version: "v16-atlas15"` (ranking release and catalog). Keep the shared validation module `app/public/js/telemetry.js`, its dish ID bounds and the deployed catalog in sync. No search outcome or match response is broadcast.
- `dish_daily` and `pair_daily` still count selections/saves and translations. `query_daily` counts ranked selections and misses, including legacy clients sending `select` with a query or `miss`. New clients omit the query on `select` and send no separate miss. Do not add the two search tables together. Public trending requires at least `MIN_QUERY_HITS` successful selections (floor 5); misses never help a term qualify. Counts are actions, not unique people. Only exact catalog names (dish, ingredient or country) and reviewed food terms can appear as popular searches. The live feed and trending dish labels come from the bundled `app/public/model/atlas.json`, not client text. Redeploy the Worker alongside any catalog change.


## Automatic CI/CD (GitHub Actions)

[.github/workflows/deploy-worker.yml](../.github/workflows/deploy-worker.yml) automatically tests, applies D1 migrations, and deploys the Worker on pushes to `main` touching `worker/**`, shared telemetry validation or model JavaScript (or via **Run workflow** in GitHub Actions).

### One-Time GitHub Setup

1. Create a Cloudflare API Token (**My Profile → API Tokens → Create Custom Token**) with:
   - **Account → Workers Scripts: Edit**
   - **Account → D1: Edit**
   - **Zone → Workers Routes: Edit** (scoped to `foodmap.lol`)
2. Add two secrets in GitHub (**Repo → Settings → Secrets and variables → Actions**):
   - `CLOUDFLARE_API_TOKEN` — the token created above
   - `CLOUDFLARE_ACCOUNT_ID` — your Cloudflare Account ID (from the Cloudflare dashboard sidebar)
   - *(Optional)* `CLOUDFLARE_D1_DATABASE_ID` — if omitted, the workflow automatically looks up (or creates on first run) the `foodmap-analytics` D1 database!
3. Run the **Deploy Cloudflare Worker** workflow once from the **Actions** tab (or push a change under `worker/`).

## Replaying searches locally

Run from the repository root with a read-only Cloudflare session. The pipe keeps raw terms out of the terminal and repository.

```sh
cf d1 query 89261730-c7c2-4828-b8d0-c5ab11a0aa9d \
  --sql 'SELECT query, SUM(hits) AS n, SUM(zero_results) AS z FROM query_daily GROUP BY query' \
  | jq '.[0].results' | node ml/replay_search.mjs
```

`nowWithHits` counts historical missed events whose text returns a result today. `alternativesOnly` is a subset of `stillEmpty`; suggestions are not direct matches. This measures availability, not relevance or conversion. Legacy rows do not contain the original filter state or visitor country.

## Manual Deploy (Optional)

For upgrades, use the existing database. Apply all migrations through `0003_outcomes.sql` **before** deploying `foodmap-live`, then publish the matching frontend bundle to `foodmap-lol` (including `js/identity.js`, `js/telemetry.js` and `model/search.js`). Deploy both when the shared validators change.

Run from `worker/`:

```bash
# 1. Authenticate with Cloudflare
npx wrangler login

# 2. First installation only: create the D1 database
npx wrangler d1 create foodmap-analytics
# -> Copy the printed `database_id` into worker/wrangler.toml

# 3. Apply pending migrations
npx wrangler d1 migrations apply foodmap-analytics --remote

# 4. Deploy the Worker (auto-binds foodmap.lol/api/*)
npx wrangler deploy
```

### Recommended Cloudflare Dashboard Guardrails

1. **WAF Rate Limiting Rule** (Security → WAF → Rate limiting rules):
   - Match: `URI Path equals /api/t`
   - Limit: `30 requests per 1 minute` per IP → `Block`
2. **Billing Alerts** (if on the \$5/mo Workers Paid plan):
   - Notifications → Add → Usage Based Billing for Workers / Durable Objects / D1.

## Scale-Up Knobs (`worker/wrangler.toml`)

- **Free Plan (\$0 hard cap):** Keep `MAX_WS_CLIENTS = "500"`, `SHARD_COUNT = "1"`. Overflow visitors seamlessly switch to the 5s edge-cached `/api/live/snapshot`.
- **Paid Plan (\$5/mo base):** Bump `MAX_WS_CLIENTS = "1200"`.
- **Viral Spike (Stage 2):** Bump `SHARD_COUNT = "8"` (or `"16"`) and redeploy—no frontend changes needed.

## Run Unit Tests Locally

From the repository root with Node 24 or later (in-memory SQLite, no Cloudflare credentials required):

```bash
npm --prefix worker test
```

To exercise the migration separately against local Wrangler storage, run `npm run migrate:local` from `worker/`.
