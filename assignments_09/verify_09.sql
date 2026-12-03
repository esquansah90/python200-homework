-- Week 9 SQL Verification

-- Query 1

SELECT
    COUNT(*) AS total_rows,
    MIN(date) AS earliest_date,
    MAX(date) AS latest_date
FROM weather_raw;

-- Query 1 Results:
-- total_rows: 366
-- earliest_date: 2023-01-01
-- latest_date: 2026-11-29

-- Query 2

SELECT COUNT(*) AS missing_rows
FROM weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum IS NULL
   OR wind_speed_10m_max IS NULL;

-- Query 2 Results:
-- missing_rows: 0

-- Final Verification Summary:
-- The SQL results match the Python verification results.
-- The table contains 366 records, with the earliest date
-- being 2023-01-01 and the latest date being 2026-11-29.
--
-- We expected 365 historical weather records for 2023.
-- The additional record is the test record inserted
-- during the warmup assignment on 2026-11-29.
--
-- No records contain missing weather measurements.
-- The verification confirms that the pipeline successfully
-- extracted, transformed, and loaded the weather data.