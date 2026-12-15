-- Week 11: Cloud ETL Capstone

-- Query 1: Verify raw weather records

SELECT
    COUNT(*) AS total_raw_records,
    MAX(loaded_at) AS latest_loaded_at
FROM weather_raw;

-- Query 1 Results:
-- total_raw_records: 366
-- latest_loaded_at: 2026-12-02 15:54:58.164589+00

-- Query 2: Verify enriched weather records


SELECT
    COUNT(*) AS total_enriched_records,
    MAX(enriched_at) AS latest_enriched_at,
    ROUND(
        100.0 * (
            SELECT COUNT(*)
            FROM weather_enriched
            WHERE good_for_running = TRUE
        ) / NULLIF(COUNT(*), 0),
        1
    ) AS percent_good_for_running
FROM weather_enriched;

-- Query 2 Results:
-- total_enriched_records: 366
-- latest_enriched_at: 2026-12-05 01:48:30.067705+00
-- percent_good_for_running: 41.8


-- Verification observations

-- 1. Do the timestamps reflect the most recent
--    pipeline execution? Why or why not?

-- No, the timestamps do not reflect the most recent
-- pipeline execution on December 13, 2026.
-- The raw records already existed, and the upsert
-- operation did not update their loaded_at timestamps.
-- The transform task skipped previously enriched
-- records, so no new enriched_at timestamps were
-- generated.


-- 2. Is the percentage of days classified as
--    good for running reasonable for Charlotte?

-- Yes, 41.8% appears reasonable because Charlotte
-- experiences hot summers, cold winter days, and
-- periods of rain throughout the year. These weather
-- conditions can reduce the number of days classified
-- as favorable for outdoor running.