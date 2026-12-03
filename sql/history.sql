-- features that need earlier weeks. weeks without any sample have no row, so a window over the
-- week date (not over row numbers) counts them as zero.

CREATE OR REPLACE TABLE player_history AS
WITH gained AS (
    SELECT *,
           -- compared with the end of the previous active week, drops are clipped to 0
           GREATEST(level_last - COALESCE(LAG(level_last) OVER (PARTITION BY player_id ORDER BY week), level_first), 0)
               AS levels_gained
    FROM week_activity
)
SELECT player_id, week,
       SUM(minutes) OVER last4 AS minutes_4w,                 -- this week and the 3 before
       COALESCE(SUM(minutes) OVER prev4, 0) / 4.0 AS minutes_prev4_avg,  -- the 4 weeks before this one
       COUNT(*) OVER prev4 AS weeks_active_prev4,
       levels_gained,
       SUM(levels_gained) OVER last4 AS levels_gained_4w,
       SUM(guild_changes) OVER last4 AS guild_changes_4w
FROM gained
WINDOW last4 AS (PARTITION BY player_id ORDER BY week RANGE BETWEEN INTERVAL 21 DAYS PRECEDING AND CURRENT ROW),
       prev4 AS (PARTITION BY player_id ORDER BY week RANGE BETWEEN INTERVAL 28 DAYS PRECEDING AND INTERVAL 7 DAYS PRECEDING);

CREATE OR REPLACE TABLE guild_size AS
SELECT guild, week, COUNT(*) AS guild_size
FROM week_activity
WHERE guild IS NOT NULL
GROUP BY guild, week;

-- guild churn rate from the past only.
-- the label of week v needs the 28 days after it, so it is closed at v + 35. I use weeks with
-- v <= w - 35 for a snapshot of week w: that is one week more than needed, because whether a window
-- touches a collection gap can depend on a couple of days after the window.
CREATE OR REPLACE TABLE closed_labels AS
SELECT a.guild, p.week, p.churn_28
FROM player_weeks_all p
JOIN week_activity a USING (player_id, week)
WHERE p.use_28;

CREATE OR REPLACE TABLE guild_cum AS
WITH per_week AS (
    SELECT guild, week, COUNT(*) AS n, SUM(churn_28) AS churned
    FROM closed_labels
    WHERE guild IS NOT NULL
    GROUP BY guild, week
)
SELECT guild, week,
       SUM(n) OVER (PARTITION BY guild ORDER BY week) AS cum_n,
       SUM(churned) OVER (PARTITION BY guild ORDER BY week) AS cum_churned
FROM per_week;

CREATE OR REPLACE TABLE global_cum AS
WITH per_week AS (
    SELECT week, COUNT(*) AS n, SUM(churn_28) AS churned
    FROM closed_labels
    GROUP BY week
)
SELECT week,
       SUM(churned) OVER (ORDER BY week) / SUM(n) OVER (ORDER BY week) AS global_rate
FROM per_week;
