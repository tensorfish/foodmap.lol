-- UTC daily counts. Never add viewer geography to a query-bearing table.
CREATE TABLE IF NOT EXISTS search_outcome_daily (
  day           TEXT NOT NULL,
  version       TEXT NOT NULL,
  query         TEXT NOT NULL,
  outcome       TEXT NOT NULL,
  source        TEXT NOT NULL,
  veg_only      INTEGER NOT NULL,
  result_bucket TEXT NOT NULL,
  selected_rank INTEGER NOT NULL,
  hits          INTEGER NOT NULL,
  PRIMARY KEY (day, version, query, outcome, source, veg_only, result_bucket, selected_rank)
);

CREATE TABLE IF NOT EXISTS search_geo_daily (
  day        TEXT NOT NULL,
  version    TEXT NOT NULL,
  viewer_iso TEXT NOT NULL,
  outcome    TEXT NOT NULL,
  hits       INTEGER NOT NULL,
  PRIMARY KEY (day, version, viewer_iso, outcome)
);

CREATE VIEW IF NOT EXISTS search_geo_report AS
  SELECT day, version, viewer_iso, outcome, hits FROM search_geo_daily WHERE hits >= 5;

CREATE TABLE IF NOT EXISTS match_response_daily (
  day       TEXT NOT NULL,
  version   TEXT NOT NULL,
  origin_id INTEGER NOT NULL,
  dish_id   INTEGER NOT NULL,
  action    TEXT NOT NULL,
  plane     TEXT NOT NULL,
  hits      INTEGER NOT NULL,
  PRIMARY KEY (day, version, origin_id, dish_id, action, plane)
);

-- One high-water mark per Durable Object, not per visitor or event.
CREATE TABLE IF NOT EXISTS analytics_flush (
  hub      TEXT PRIMARY KEY,
  sequence INTEGER NOT NULL
);
