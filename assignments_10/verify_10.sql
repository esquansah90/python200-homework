-- Week 10: SQL Verification

-- Query 1: Identify unprocessed weather records

SELECT r.date
FROM weather_raw AS r
LEFT JOIN weather_enriched AS e
    ON r.date = e.date
WHERE e.date IS NULL
ORDER BY r.date;

-- Results before transformation:
-- Total unprocessed records: 366
-- First date: 2023-01-01
-- Last date: 2026-11-29

-- Results after transformation:
-- Total unprocessed records: 0
-- First date: N/A
-- Last date: N/A

-- Query 2: Count days by running classification

SELECT
    good_for_running,
    COUNT(*) AS total_days
FROM weather_enriched
GROUP BY good_for_running
ORDER BY good_for_running DESC;

-- Query 2 results:
-- Good for running: 153
-- Not good for running: 213
-- Total records: 366

-- SQL Verification Summary:

-- Query 1 returned 366 unprocessed records before the
-- transformation and zero records after the transformation.
-- This confirms that every raw weather record has a
-- corresponding enriched record. Incremental processing
-- prevents these records from being processed again.

-- Query 2 returned 153 days classified as good for running
-- and 213 days classified as not good for running.
-- These results match the Python verification results,
-- confirming that the classification data was stored correctly.