-- foodmap.lol D1 User Feedback Schema (stored alongside analytics in foodmap-analytics)
-- Apply locally:  npx wrangler d1 migrations apply foodmap-analytics --local
-- Apply remote:   npx wrangler d1 migrations apply foodmap-analytics --remote

CREATE TABLE IF NOT EXISTS feedback (
  id              INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at      INTEGER NOT NULL,             -- epoch ms
  day             TEXT NOT NULL,                -- YYYY-MM-DD (UTC)
  kind            TEXT NOT NULL DEFAULT 'general', -- 'missing_dish' | 'bad_match' | 'wrong_country' | 'idea' | 'general'
  rating          INTEGER NOT NULL DEFAULT 0,   -- 0 = omitted, 1..5 optional rating
  message         TEXT NOT NULL,                -- sanitized text (5..600 chars)
  context_dish    TEXT NOT NULL DEFAULT '',     -- active dish name when submitted
  context_country TEXT NOT NULL DEFAULT '',     -- active country / compared countries
  context_plane   TEXT NOT NULL DEFAULT '',     -- 'globe' | 'palate' | 'craft'
  context_query   TEXT NOT NULL DEFAULT '',     -- recent search query (sanitized)
  viewer_iso      TEXT NOT NULL DEFAULT '',     -- CF country ISO2 (no raw IP stored)
  client_hash     TEXT NOT NULL DEFAULT '',     -- daily salted SHA-256 of IP for rate-limiting
  msg_hash        TEXT NOT NULL DEFAULT ''      -- SHA-256 of normalized message for spam dedup
);

CREATE INDEX IF NOT EXISTS idx_feedback_created ON feedback(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_feedback_day_client ON feedback(day, client_hash);
CREATE INDEX IF NOT EXISTS idx_feedback_day_msg ON feedback(day, msg_hash);
