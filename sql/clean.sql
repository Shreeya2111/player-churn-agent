-- cleaned observations. what is removed or changed (counts are in notebook 1):
--   * rows where race or class is not a real value (a few ids have broken strings there)
--   * exact duplicate rows
--   * one raw player_id sometimes shows up with a different race or class. a character cannot change
--     class and (in these years) not race either, so it must be another character with the same id.
--     each (id, race, class) gets its own player_id. the first one seen keeps the raw id, later ones
--     get raw id + 100000, + 200000, ... only the order of first appearance is used for this.
--   * zone values that are numbers or "unknown" become NULL

CREATE OR REPLACE TABLE dedup AS
SELECT DISTINCT player_id AS raw_id, guild, level, race, class, "where" AS zone, datetime AS ts
FROM raw
WHERE CAST(race AS VARCHAR) IN ('Orc', 'Tauren', 'Troll', 'Undead', 'Blood Elf')
  AND CAST(class AS VARCHAR) IN ('Warrior', 'Paladin', 'Hunter', 'Rogue', 'Priest',
                                 'Death Knight', 'Shaman', 'Mage', 'Warlock', 'Druid');

CREATE OR REPLACE TABLE characters AS
SELECT raw_id, race, class,
       CAST(raw_id + 100000 * (ROW_NUMBER() OVER (PARTITION BY raw_id ORDER BY MIN(ts), CAST(race AS VARCHAR),
            CAST(class AS VARCHAR)) - 1) AS INTEGER) AS player_id,
       MIN(ts) AS first_seen
FROM dedup
GROUP BY raw_id, race, class;

CREATE OR REPLACE TABLE obs AS
SELECT c.player_id,
       d.ts,
       CAST(d.guild AS INTEGER) AS guild,  -- NULL = no guild
       d.level,
       CASE WHEN regexp_matches(CAST(d.zone AS VARCHAR), '^[0-9]') OR CAST(d.zone AS VARCHAR) = '未知' THEN NULL
            ELSE CAST(d.zone AS VARCHAR) END AS zone
FROM dedup d
JOIN characters c ON d.raw_id = c.raw_id AND d.race = c.race AND d.class = c.class
ORDER BY c.player_id, d.ts;

DROP TABLE dedup;
