-- foodmap.lol D1 Analytics Schema (Daily Rollup Buckets)
-- Apply locally:  npx wrangler d1 migrations apply foodmap-analytics --local
-- Apply remote:   npx wrangler d1 migrations apply foodmap-analytics --remote

-- 1. Dish interactions rolled up per UTC day
CREATE TABLE IF NOT EXISTS dish_daily (
  day       TEXT NOT NULL,               -- YYYY-MM-DD (UTC)
  dish_key  TEXT NOT NULL,               -- stable slug e.g. 'jp:tonkotsu-ramen'
  dish_name TEXT NOT NULL,
  country   TEXT NOT NULL DEFAULT '',
  kitchen   TEXT NOT NULL DEFAULT '',
  iso2      TEXT NOT NULL DEFAULT '',
  selects   INTEGER NOT NULL DEFAULT 0,
  saves     INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (day, dish_key)
);

CREATE INDEX IF NOT EXISTS idx_dish_daily_day ON dish_daily(day);

-- 2. Normalized search queries & zero-result misses per UTC day
CREATE TABLE IF NOT EXISTS query_daily (
  day          TEXT NOT NULL,            -- YYYY-MM-DD (UTC)
  query        TEXT NOT NULL,            -- trimmed, lowercased, <= 48 chars
  hits         INTEGER NOT NULL DEFAULT 0,
  zero_results INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (day, query)
);

CREATE INDEX IF NOT EXISTS idx_query_daily_day ON query_daily(day);

-- 3. Origin -> destination culinary translation pairs per UTC day
CREATE TABLE IF NOT EXISTS pair_daily (
  day      TEXT NOT NULL,                -- YYYY-MM-DD (UTC)
  from_iso TEXT NOT NULL,                -- ISO2 or region code
  to_iso   TEXT NOT NULL,
  hits     INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (day, from_iso, to_iso)
);

CREATE INDEX IF NOT EXISTS idx_pair_daily_day ON pair_daily(day);
