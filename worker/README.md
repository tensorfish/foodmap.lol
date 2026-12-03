# foodmap.lol Live & Trending Worker

Companion Cloudflare Worker mounted at `foodmap.lol/api/*` alongside your existing Cloudflare Pages site (`app/public/`).

- **Presence & Live Feed:** SQLite-backed Durable Object (`LiveHub`) with WebSocket Hibernation (`$0` idle duration cost).
- **Analytics & Trending:** Daily rollup buckets in Cloudflare D1 (`dish_daily`, `query_daily`, `pair_daily`), flushed in batches every 30s.
- **Scale & Cost Safety:** Coalesced 2s broadcasts, catalog-only live feed (never broadcasts raw free-text search queries), automatic overflow fallback to 5s edge-cached `/api/live/snapshot`.

## 5-Minute Deploy

Run from `worker/`:

```bash
# 1. Authenticate with Cloudflare
npx wrangler login

# 2. Create the D1 database
npx wrangler d1 create foodmap-analytics
# -> Copy the printed `database_id` into worker/wrangler.toml

# 3. Apply the schema migration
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

```bash
node --test worker/test/worker.test.mjs
```
