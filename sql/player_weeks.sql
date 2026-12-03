-- one row per (player, week) where the player was seen at least once. weeks start on Monday.
-- churn_N = not seen at all in the N days after the snapshot week. N is a whole number of weeks,
-- so it is enough to look at the player's next active week.

CREATE OR REPLACE TABLE active_weeks AS
SELECT player_id, CAST(date_trunc('week', ts) AS DATE) AS week, COUNT(*) AS n_samples
FROM obs
GROUP BY 1, 2;

CREATE OR REPLACE TABLE week_flags AS
WITH weeks AS (SELECT DISTINCT week FROM active_weeks)
SELECT w.week,
       w.week < r.first_full_week + 28 AS is_warmup,  -- no 4 weeks of history yet
       EXISTS (SELECT 1 FROM gaps g WHERE g.gap_start <= w.week + 6 AND g.gap_end >= w.week) AS gap_in_week,
       -- the label window is [week + 7, week + 7 + N). it has to be fully observed
       w.week + 7 + 14 <= r.end_day AS known_14,
       w.week + 7 + 28 <= r.end_day AS known_28,
       w.week + 7 + 56 <= r.end_day AS known_56,
       EXISTS (SELECT 1 FROM gaps g WHERE g.gap_start < w.week + 7 + 14 AND g.gap_end >= w.week + 7) AS gap_14,
       EXISTS (SELECT 1 FROM gaps g WHERE g.gap_start < w.week + 7 + 28 AND g.gap_end >= w.week + 7) AS gap_28,
       EXISTS (SELECT 1 FROM gaps g WHERE g.gap_start < w.week + 7 + 56 AND g.gap_end >= w.week + 7) AS gap_56
FROM weeks w, data_range r;

CREATE OR REPLACE TABLE player_weeks_all AS
WITH nxt AS (
    SELECT player_id, week, n_samples,
           LEAD(week) OVER (PARTITION BY player_id ORDER BY week) AS next_week
    FROM active_weeks
)
SELECT n.player_id, n.week, n.n_samples,
       CAST(COALESCE(n.next_week - n.week > 14, TRUE) AS INTEGER) AS churn_14,
       CAST(COALESCE(n.next_week - n.week > 28, TRUE) AS INTEGER) AS churn_28,
       CAST(COALESCE(n.next_week - n.week > 56, TRUE) AS INTEGER) AS churn_56,
       f.is_warmup, f.gap_in_week,
       f.known_14 AND NOT f.gap_14 AND NOT f.is_warmup AND NOT f.gap_in_week AS use_14,
       f.known_28 AND NOT f.gap_28 AND NOT f.is_warmup AND NOT f.gap_in_week AS use_28,
       f.known_56 AND NOT f.gap_56 AND NOT f.is_warmup AND NOT f.gap_in_week AS use_56,
       f.known_28, f.gap_28
FROM nxt n
JOIN week_flags f USING (week)
ORDER BY n.week, n.player_id;
