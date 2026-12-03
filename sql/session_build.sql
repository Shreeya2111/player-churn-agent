-- sessions and per-week activity. everything here only looks at samples inside the week
-- (or the sample right before, for guild changes).

CREATE OR REPLACE TABLE steps AS
SELECT player_id, ts, guild, level, zone,
       CAST(date_trunc('week', ts) AS DATE) AS week,
       LAG(ts) OVER w AS prev_ts,
       LAG(guild) OVER w AS prev_guild
FROM obs
WINDOW w AS (PARTITION BY player_id ORDER BY ts);

-- a session = samples at most 20 minutes apart. sessions are cut at the week border
CREATE OR REPLACE TABLE sessions AS
WITH marked AS (
    SELECT player_id, week, ts,
           CASE WHEN ts - LAG(ts) OVER (PARTITION BY player_id, week ORDER BY ts) <= INTERVAL 20 MINUTE
                THEN 0 ELSE 1 END AS is_start
    FROM steps
),
numbered AS (
    SELECT *, SUM(is_start) OVER (PARTITION BY player_id, week ORDER BY ts) AS session_no
    FROM marked
)
SELECT player_id, week, session_no, MIN(ts) AS start_ts, MAX(ts) AS end_ts
FROM numbered
GROUP BY player_id, week, session_no;

CREATE OR REPLACE TABLE session_week AS
WITH gaps_between AS (
    SELECT player_id, week,
           epoch(start_ts - LAG(end_ts) OVER (PARTITION BY player_id, week ORDER BY session_no)) / 3600 AS gap_hours
    FROM sessions
)
SELECT player_id, week,
       COUNT(*) AS n_sessions,
       MAX(gap_hours) AS longest_gap_hours  -- NULL if there is only one session
FROM gaps_between
GROUP BY player_id, week;

CREATE OR REPLACE TABLE week_activity AS
SELECT player_id, week,
       10 * COUNT(*) AS minutes,  -- one sample = about 10 minutes online
       COUNT(DISTINCT CAST(ts AS DATE)) AS active_days,
       -- time left between the last sample and Sunday midnight
       epoch(CAST(week + 7 AS TIMESTAMP) - MAX(ts)) / 86400 AS days_since_last_seen,
       AVG(CAST(hour(ts) >= 18 AS INTEGER)) AS evening_share,
       AVG(CAST(hour(ts) < 6 AS INTEGER)) AS night_share,
       MAX(level) AS level,
       arg_min(level, ts) AS level_first,
       arg_max(level, ts) AS level_last,
       arg_max_null(guild, ts) AS guild,  -- guild at the last sample, NULL = none
       COUNT(*) FILTER (WHERE prev_ts IS NOT NULL AND guild IS DISTINCT FROM prev_guild) AS guild_changes,
       COUNT(DISTINCT zone) AS n_zones,
       AVG(CASE WHEN zone IS NULL THEN NULL
                WHEN zone IN ('Orgrimmar', 'Undercity', 'Thunder Bluff', 'Silvermoon City', 'Shattrath City',
                              'Dalaran', 'Ironforge', 'Stormwind City', 'The Exodar', '達納蘇斯') THEN 1 ELSE 0 END) AS city_share
FROM steps
GROUP BY player_id, week;

DROP TABLE steps;
