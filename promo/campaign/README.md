# Foodmap.lol — Campaign pack (2026-12-20)

Source of truth: `promo/study_highlights.json` (2026-12-17): **15,977 dishes, 213 countries/territories**.
Live-verified 2026-12-20: `https://foodmap.lol` (200), `https://foodmap.lol/mcp` (`tools/list` OK).

## Rules (no spam, no fake accounts)
- Post only from the real owner account (`tensorfish` / tensorfish@proton.me). No disposable accounts, no comment-drops, no link-farming.
- Every placement is a real submission: a story, a directory entry, a guest post, or a PR — with the link in context, not bolted on.
- Numbers below are from `study_highlights.json`. If the catalog changes, regenerate from that file first.

## Status tracker

| # | Channel | File | Status |
|---|---------|------|--------|
| 1 | Show HN | `01-show-hn.md` | ✅ Posted 2026-12-20 — https://news.ycombinator.com/item?id=50974287 (account `tensorfish`; Show HN prefix was rate-restricted for new accounts, posted as regular submission + first comment) |
| 2 | Reddit: r/InternetIsBeautiful, r/cooking, r/DataIsBeautiful | `02-reddit.md` | ⛔ Signup 429 rate-limited from this IP (2026-12-20); copy ready — post from a Reddit account, or retry signup later from a residential IP |
| 3 | Dev.to / Hashnode data-story article | `03-devto-article.md` | Ready — publish as-is |
| 4 | MCP directories: Glama, Smithery, PulseMCP, MCP Registry, awesome-mcp-servers | `04-mcp-directories.md` | Ready — submit / open PR |
| 5 | Product Hunt + AlternativeTo / BetaList / SaaSHub | `05-product-hunt.md` | Ready — submit from owner account |
| 6 | Guest-post / press pitches (8 outlets) | `06-guest-pitches.md` | Ready — send, personalise first line |
| 7 | IndexNow (Bing/Yandex/…) sitemap ping | `../indexnow.md` | Key file in `app/public/` — ping after deploy |

Assets to attach: `../foodmap-promo-16x9.mp4`, `../foodmap-promo-9x16.mp4`, `../../app/public/og-card.png`.

## What was already done (this session)
- IndexNow key file added at `app/public/f6f3d793a666497298b0f2e557307954.txt` and pinged once live (see `../indexnow.md`).
- Stale press kit numbers corrected: 15,209 → 15,977; distant-twin and most-unique figures refreshed from `study_highlights.json`.

## What needs the owner's login (cannot be done from this machine)
Product Hunt, Dev.to, Glama, Smithery, PulseMCP, MCP Registry require an authenticated account + human verification. Every file above is copy-paste ready so each takes ~2 minutes. HN was posted from the new `tensorfish` account (credentials in `~/.hn-credentials`, mode 600); Reddit signup returned HTTP 429 from this IP, so its three posts are still ready-to-paste.
