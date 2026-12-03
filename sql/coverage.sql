-- how much of each day was actually collected. one day has 144 ten minute samples.
-- the first and last day of the file are only partly there by construction, so they are left out.

CREATE OR REPLACE TABLE data_range AS
SELECT CAST(MIN(ts) AS DATE) AS first_day,
       CAST(MAX(ts) AS DATE) AS end_day,  -- last (partial) day, everything before it is observed
       -- first Monday from which whole weeks are available
       CAST(date_trunc('week', MIN(ts) - INTERVAL 1 MICROSECOND) AS DATE) + 7 AS first_full_week
FROM obs;

CREATE OR REPLACE TABLE daily_coverage AS
WITH days AS (
    SELECT CAST(d AS DATE) AS day
    FROM data_range, generate_series(first_day + 1, end_day - 1, INTERVAL 1 DAY) AS t(d)
),
slots AS (
    SELECT CAST(ts AS DATE) AS day, COUNT(DISTINCT time_bucket(INTERVAL 10 MINUTE, ts)) AS slots
    FROM obs
    GROUP BY 1
)
SELECT day, COALESCE(slots, 0) AS slots
FROM days LEFT JOIN slots USING (day)
ORDER BY day;

-- a collection gap = 3 or more days in a row with less than 12 hours of samples (72 slots).
-- shorter holes are left in: in a simulation, losing 1-2 days of a 28 day window moved the
-- churn rate by less than 0.6 points (see notebook 1)
CREATE OR REPLACE TABLE gaps AS
WITH low AS (
    -- consecutive days get the same grp value
    SELECT day, day - CAST(ROW_NUMBER() OVER (ORDER BY day) AS INTEGER) AS grp
    FROM daily_coverage
    WHERE slots < 72
)
SELECT MIN(day) AS gap_start, MAX(day) AS gap_end, COUNT(*) AS n_days
FROM low
GROUP BY grp
HAVING COUNT(*) >= 3
ORDER BY gap_start;
