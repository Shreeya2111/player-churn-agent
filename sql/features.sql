-- final table, one row per player-week. only churn / use_28 look into the future.
-- guild churn rate is smoothed towards the overall rate: (churned + 20 * overall) / (n + 20)

CREATE OR REPLACE TABLE features AS
WITH base AS (
    SELECT a.*, CAST(a.week - 35 AS DATE) AS label_cutoff
    FROM week_activity a
),
rates AS (
    SELECT b.player_id, b.week,
           CASE WHEN b.guild IS NOT NULL
                THEN (COALESCE(g.cum_churned, 0) + 20 * o.global_rate) / (COALESCE(g.cum_n, 0) + 20)
           END AS guild_churn_rate
    FROM base b
    ASOF LEFT JOIN guild_cum g ON b.guild = g.guild AND b.label_cutoff >= g.week
    ASOF LEFT JOIN global_cum o ON b.label_cutoff >= o.week
)
SELECT p.player_id, p.week, p.churn_28 AS churn, p.use_28,

       -- activity
       s.n_sessions,
       a.minutes,
       a.active_days,
       a.days_since_last_seen,
       s.longest_gap_hours,
       h.minutes_4w,
       a.minutes - h.minutes_prev4_avg AS minutes_trend,
       h.weeks_active_prev4,
       p.week + 7 - CAST(c.first_seen AS DATE) AS tenure_days,
       a.evening_share,
       a.night_share,

       -- progress. level cap: 60, 70 from 2007-04-03, 80 from 2008-11-18 (the expansion releases)
       a.level,
       h.levels_gained,
       h.levels_gained_4w,
       CAST(a.level >= CASE WHEN p.week + 6 >= DATE '2008-11-18' THEN 80
                            WHEN p.week + 6 >= DATE '2007-04-03' THEN 70
                            ELSE 60 END AS INTEGER) AS at_max_level,

       -- social
       CAST(a.guild IS NOT NULL AS INTEGER) AS in_guild,
       COALESCE(z.guild_size, 0) AS guild_size,
       h.guild_changes_4w,
       r.guild_churn_rate,

       -- exploration
       a.n_zones,
       a.city_share,

       -- context
       CAST(c.race AS VARCHAR) AS race,
       CAST(c.class AS VARCHAR) AS class,
       week(p.week) AS week_of_year,
       CAST(p.week >= DATE '2008-11-17' AS INTEGER) AS wotlk_launch
FROM player_weeks_all p
JOIN week_activity a USING (player_id, week)
JOIN session_week s USING (player_id, week)
JOIN player_history h USING (player_id, week)
JOIN rates r USING (player_id, week)
JOIN characters c USING (player_id)
LEFT JOIN guild_size z ON a.guild = z.guild AND a.week = z.week
ORDER BY p.week, p.player_id;
