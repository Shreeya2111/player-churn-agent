# the functions the agent can call. every one returns a small dict that can be turned into json.
# the docstrings are shown to the language model, so they are written for it.
import json
import os
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

import model as M
from helpers import MODEL_DIR, PROC_DIR, RES_DIR, ROOT, TIME_PROXIES

MAX_ROWS = 20
SQL_TIMEOUT = 10  # seconds
ALLOWED_TABLES = {"player_weeks", "predictions", "players"}
BANNED_FUNCTIONS = {"getenv", "current_setting", "getvariable", "which_secret", "current_query"}
UNSEEN_WARNING = ("The model never saw characters above level 70 or Death Knights during training "
                  "(they only appear after the training period), so scores for them are not reliable.")


# a TypedDict here was turned into a schema where all five keys were required, so the model had to fill
# every key (with "*"), and an unknown key like "level" was silently dropped. this class fixes both
class Segment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    week: str | None = None
    class_: str | None = Field(None, alias="class")  # "class" is a python keyword
    race: str | None = None
    level_band: str | None = None
    guild: str | None = None


def data_dir():
    return Path(os.environ.get("CHURN_DATA_DIR", PROC_DIR))


def model_dir():
    return Path(os.environ.get("CHURN_MODEL_DIR", MODEL_DIR))


def results_dir():
    return Path(os.environ.get("CHURN_RESULTS_DIR", RES_DIR))


def log_dir():
    return Path(os.environ.get("CHURN_LOG_DIR", ROOT / "logs"))


def connect():
    # read only, and no access to files or the network from inside a query
    return duckdb.connect(str(data_dir() / "agent.duckdb"), read_only=True,
                          config={"enable_external_access": False, "memory_limit": "2GB", "threads": 4})


def rows_of(con, sql, params=None):
    return [{k: clean(v) for k, v in r.items()} for r in con.execute(sql, params or []).df().to_dict("records")]


def clean(v):
    # make one value safe for json
    if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return str(v)[:10]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), 4)
    return str(v)[:200]


# ---------- sql guard ----------

def walk(node):
    # every dict inside the parsed query
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from walk(v)


def check_sql(con, query):
    # returns None if the query is allowed, otherwise the reason it is not
    try:
        statements = duckdb.extract_statements(query)
    except duckdb.Error as e:
        return f"could not parse the query: {str(e)[:150]}"
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        return "only a single SELECT statement is allowed"
    tree = json.loads(con.execute("SELECT json_serialize_sql(?::VARCHAR)", [query]).fetchone()[0])
    if tree.get("error"):
        return "only a plain SELECT statement is allowed"

    nodes = list(walk(tree))
    cte_names = {entry["key"].lower() for n in nodes if "cte_map" in n for entry in n["cte_map"]["map"]}
    system = {r[0].lower() for r in con.execute("SELECT view_name FROM duckdb_views() WHERE internal").fetchall()}
    if cte_names & system:
        return "a WITH name may not be the name of a system view"
    for n in nodes:
        kind = n.get("type")
        if kind == "TABLE_FUNCTION":
            return "table functions (reading files and so on) are not allowed"
        if kind == "SHOW_REF":
            return "SHOW and DESCRIBE are not allowed"
        if kind == "BASE_TABLE":
            name = n.get("table_name", "").lower()
            if n.get("schema_name") or n.get("catalog_name") or name not in ALLOWED_TABLES | cte_names:
                return f"table '{name}' is not available, use only {sorted(ALLOWED_TABLES)}"
        if str(n.get("function_name", "")).lower() in BANNED_FUNCTIONS:
            return f"function '{n['function_name']}' is not allowed"
    return None


def log_query(query, error):
    log_dir().mkdir(parents=True, exist_ok=True)
    line = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "query": query, "error": error}
    with open(log_dir() / "sql_queries.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")


def run_sql(query: str) -> dict:
    """Run one read-only SELECT query (DuckDB SQL) and return at most 20 rows.

    Only these tables exist:
    player_weeks(player_id, week DATE (a Monday), race, class, level, level_band, minutes, n_sessions,
      active_days, days_since_last_seen, weeks_active_prev4, minutes_trend, tenure_days, in_guild BOOLEAN,
      churned (1 = not seen in the next 28 days, 0 = seen again, NULL = unknown), collection_gap BOOLEAN)
    predictions(player_id, week, risk (calibrated probability of churn), period ('training' or 'after_training'))
    players(player_id, race, class, first_seen_week, last_seen_week, weeks_seen, max_level)

    A player_id is one anonymised game character. Races: Blood Elf, Orc, Tauren, Troll, Undead.
    level_band: '1-20', '21-40', '41-60', '61-70', '71-80'. Prefer aggregates over listing rows.

    The only argument is called "query" (one string, not "queries" and not a list).

    Args:
        query: a single SELECT statement.
    """
    with connect() as con:
        error = check_sql(con, query)
        if error:
            log_query(query, error)
            return {"error": error}
        capped = f"SELECT * FROM (\n{query.strip().rstrip(';')}\n) AS capped LIMIT {MAX_ROWS + 1}"
        timer = threading.Timer(SQL_TIMEOUT, con.interrupt)
        timer.start()
        try:
            rows = rows_of(con, capped)
        except duckdb.InterruptException:
            error = f"query took more than {SQL_TIMEOUT} seconds and was stopped"
        except duckdb.Error as e:
            error = str(e).split("\n")[0][:300]
        finally:
            timer.cancel()
    log_query(query, error)
    if error:
        return {"error": error}
    out = {"rows": rows[:MAX_ROWS], "row_count": min(len(rows), MAX_ROWS), "truncated": len(rows) > MAX_ROWS}
    if any(r.get("class") == "Death Knight" or (r.get("level") or 0) > 70 or r.get("level_band") == "71-80"
           for r in out["rows"]) or any(w in query.lower() for w in ["death knight", "71-80"]):
        out["warning"] = UNSEEN_WARNING
    return out


# ---------- helpers for the other tools ----------

def latest_week(con):
    return str(con.execute("SELECT MAX(week) FROM player_weeks").fetchone()[0])


def monday(text):
    try:
        d = date.fromisoformat(str(text)[:10])
    except ValueError:
        raise ValueError(f"'{str(text)[:20]}' is not a date, use 'YYYY-MM-DD'")
    return str(d - timedelta(days=d.weekday()))


def week_info(con, week):
    # None if there is no data for the week, otherwise notes about it
    n, gap, known = con.execute("SELECT COUNT(*), BOOL_OR(collection_gap), COUNT(churned) FROM player_weeks WHERE week = ?",
                                [week]).fetchone()
    if n == 0:
        return None
    notes = []
    if gap:
        notes.append("data collection had a gap in this week, activity is under-counted")
    if known == 0:
        notes.append("the outcome (who churned) is not known for this week")
    period = con.execute("SELECT ANY_VALUE(period) FROM predictions WHERE week = ?", [week]).fetchone()[0]
    if period == "training":
        notes.append("this week was used for training, so its scores look better than they would on new data")
    return notes


def no_week(con, week):
    first = str(con.execute("SELECT MIN(week) FROM player_weeks").fetchone()[0])
    return {"error": f"no data for the week of {week}. weeks run from {first} to {latest_week(con)}"}


CHOICES = {
    "class": ["Death Knight", "Druid", "Hunter", "Mage", "Paladin", "Priest", "Rogue", "Shaman", "Warlock", "Warrior"],
    "race": ["Blood Elf", "Orc", "Tauren", "Troll", "Undead"],
    "level_band": ["1-20", "21-40", "41-60", "61-70", "71-80"],
    "guild": ["in a guild", "no guild"],
}


def churn_risk(segment: Segment, top_k: int = 10) -> dict:
    """Highest-risk characters in one week, optionally filtered to a segment.

    The arguments are called "segment" and "top_k". The only keys allowed inside segment are
    week, class, race, level_band and guild. Leave a key out to not filter on it, never pass "*" or "all".

    Args:
        segment: filters, all optional. week: a date 'YYYY-MM-DD' (default: latest complete week in the data).
            class: e.g. 'Mage'. race: e.g. 'Orc'. level_band: '1-20', '21-40', '41-60', '61-70' or '71-80'.
            guild: 'in a guild' or 'no guild'.
        top_k: how many characters to list, at most 20.
    """
    if isinstance(segment, BaseModel):  # the agent passes the checked object, tests pass a dict
        segment = segment.model_dump(by_alias=True, exclude_none=True)
    segment = dict(segment or {})
    unknown = set(segment) - set(CHOICES) - {"week"}
    if unknown:
        return {"error": f"unknown filter {sorted(unknown)}, use week, class, race, level_band, guild"}
    with connect() as con:
        week = monday(segment.get("week") or latest_week(con))
        notes = week_info(con, week)
        if notes is None:
            return no_week(con, week)
        where, params = ["w.week = ?"], [week]
        for key in ["class", "race", "level_band", "guild"]:
            if not segment.get(key):
                continue
            match = [c for c in CHOICES[key] if c.lower() == str(segment[key]).lower()]
            if not match:
                return {"error": f"{key} must be one of {CHOICES[key]}"}
            segment[key] = match[0]
            if key == "guild":
                where.append(f"w.in_guild = {match[0] == 'in a guild'}")
            else:
                where.append(f'w."{key}" = ?')
                params.append(match[0])
        source = f"FROM player_weeks w JOIN predictions p USING (player_id, week) WHERE {' AND '.join(where)}"
        summary = rows_of(con, f"SELECT COUNT(*) AS characters, AVG(p.risk) AS mean_risk, "
                               f"AVG(w.churned) AS actual_churn_rate {source}", params)[0]
        top_k = max(1, min(int(top_k), MAX_ROWS))
        top = rows_of(con, f"SELECT w.player_id, p.risk, w.class, w.race, w.level, w.weeks_active_prev4, "
                           f"w.active_days, w.days_since_last_seen {source} "
                           f"ORDER BY p.risk DESC, w.player_id LIMIT {top_k}", params)
    out = {"week": week, "filters": {k: v for k, v in segment.items() if k != "week"}, **summary, "top": top, "notes": notes}
    if (segment.get("class") == "Death Knight" or segment.get("level_band") == "71-80"
            or any(r["class"] == "Death Knight" or r["level"] > 70 for r in top)):
        out["warning"] = UNSEEN_WARNING
    return out


FEATURE_WORDS = {
    "n_sessions": "play sessions this week",
    "minutes": "minutes played this week",
    "active_days": "days active this week",
    "days_since_last_seen": "days between the last sighting and the end of the week",
    "longest_gap_hours": "longest break between sessions this week (hours)",
    "minutes_4w": "minutes played in the last 4 weeks",
    "minutes_trend": "change in minutes compared with the previous 4 week average",
    "weeks_active_prev4": "weeks active out of the previous 4",
    "tenure_days": "days since the character was first seen",
    "evening_share": "share of play in the evening",
    "night_share": "share of play at night",
    "level": "character level",
    "levels_gained": "levels gained this week",
    "levels_gained_4w": "levels gained in the last 4 weeks",
    "at_max_level": "at the maximum level (1 = yes)",
    "in_guild": "in a guild (1 = yes)",
    "guild_size": "active members of the guild this week",
    "guild_changes_4w": "guild changes in the last 4 weeks",
    "guild_churn_rate": "past churn rate of the guild",
    "n_zones": "different zones visited this week",
    "city_share": "share of time spent in cities",
    "week_of_year": "calendar week",
    "wotlk_launch": "expansion launch period",
    "race": "race",
    "class": "class",
}


def score_one(player_id, week):
    # one row of model inputs, its risk and the contribution of each feature. None if not found
    # TODO: the parquet file is searched on every call, a table with an index would be better for a busy API
    with duckdb.connect() as con:
        row = con.execute("SELECT * FROM read_parquet(?) WHERE player_id = ? AND CAST(week AS DATE) = CAST(? AS DATE)",
                          [str(data_dir() / "features_all.parquet"), int(player_id), week]).df()
    if row.empty:
        return None
    bundle, info = load_model()
    return row.iloc[0], float(M.predict_risk(bundle, row)[0]), M.contributions(bundle, row).iloc[0], info


_models = {}


def load_model():
    folder = model_dir()
    if folder not in _models:
        _models[folder] = M.load(folder)
    return _models[folder]


def explain_player(player_id: int, week: str) -> dict:
    """Churn risk of one character in one week, the main reasons for it (SHAP) and recent activity.

    The arguments are called "player_id" and "week".

    Args:
        player_id: anonymised character id.
        week: a date 'YYYY-MM-DD' inside the week.
    """
    week = monday(week)
    found = score_one(player_id, week)
    if found is None:
        return {"error": f"character {player_id} was not seen in the week of {week}"}
    row, risk, contrib, info = found
    reasons = []
    for feature in contrib.abs().sort_values(ascending=False).index[:5]:
        reasons.append({"feature": feature, "meaning": FEATURE_WORDS[feature], "value": clean(row[feature]),
                        "effect": "raises risk" if contrib[feature] > 0 else "lowers risk",
                        "strength_log_odds": round(float(contrib[feature]), 3),
                        "time_proxy": feature in TIME_PROXIES})
    with connect() as con:
        notes = week_info(con, week)
        average = con.execute("SELECT AVG(risk) FROM predictions WHERE week = ?", [week]).fetchone()[0]
        outcome = con.execute("SELECT churned FROM player_weeks WHERE player_id = ? AND week = ?",
                              [int(player_id), week]).fetchone()[0]
    out = {"player_id": int(player_id), "week": week, "risk": round(risk, 4), "average_risk_that_week": clean(average),
           "above_threshold": bool(risk >= info["threshold"]), "top_reasons": reasons,
           "activity": {k: clean(row[k]) for k in ["class", "race", "level", "minutes", "n_sessions", "active_days",
                                                   "weeks_active_prev4", "days_since_last_seen", "tenure_days", "in_guild"]},
           "what_happened": None if outcome is None else ("not seen in the next 28 days" if outcome else "seen again within 28 days"),
           "notes": notes}
    if row["class"] == "Death Knight" or row["level"] > 70:
        out["warning"] = UNSEEN_WARNING
    return out


def segment_report(by: str, week: str) -> dict:
    """Number of characters, mean predicted risk and actual churn rate for each segment in one week.

    The arguments are called "by" and "week".

    Args:
        by: 'race', 'class', 'level_band' or 'guild'.
        week: a date 'YYYY-MM-DD' inside the week.
    """
    columns = {"race": "race", "class": '"class"', "level_band": "level_band",
               "guild": "CASE WHEN in_guild THEN 'in a guild' ELSE 'no guild' END"}
    if by not in columns:
        return {"error": f"by must be one of {sorted(columns)}"}
    week = monday(week)
    with connect() as con:
        notes = week_info(con, week)
        if notes is None:
            return no_week(con, week)
        rows = rows_of(con, f"SELECT {columns[by]} AS segment, COUNT(*) AS characters, AVG(p.risk) AS mean_risk, "
                            "AVG(w.churned) AS actual_churn_rate FROM player_weeks w JOIN predictions p USING (player_id, week) "
                            f"WHERE w.week = ? GROUP BY 1 ORDER BY 1 LIMIT {MAX_ROWS}", [week])
        overall = rows_of(con, "SELECT COUNT(*) AS characters, AVG(p.risk) AS mean_risk, AVG(w.churned) AS actual_churn_rate "
                               "FROM player_weeks w JOIN predictions p USING (player_id, week) WHERE w.week = ?", [week])[0]
    out = {"week": week, "by": by, "segments": rows, "overall": overall, "notes": notes}
    if any(r["segment"] in ("Death Knight", "71-80") for r in rows):
        out["warning"] = UNSEEN_WARNING
    return out


RETENTION_WEEKS = [1, 2, 3, 4, 6, 8, 12, 16, 20, 26, 39, 52]


def retention_curve(cohort_start: str, cohort_end: str) -> dict:
    """Weekly retention of characters first seen between two dates: the share active again k weeks after their first week.

    The arguments are called "cohort_start" and "cohort_end".

    Args:
        cohort_start: 'YYYY-MM-DD', first day of the range in which characters were first seen.
        cohort_end: 'YYYY-MM-DD', last day of that range.
    """
    start, end = monday(cohort_start), monday(cohort_end)
    with connect() as con:
        size = con.execute("SELECT COUNT(*) FROM players WHERE first_seen_week BETWEEN ? AND ?", [start, end]).fetchone()[0]
        if size == 0:
            return {"error": f"no characters were first seen in the weeks {start} to {end}"}
        ks = ", ".join(f"({k})" for k in RETENTION_WEEKS)
        # a week with a collection gap (or no data at all) is not used for anyone
        rows = rows_of(con, f"""
            WITH cohort AS (SELECT player_id, first_seen_week FROM players WHERE first_seen_week BETWEEN ? AND ?),
            good AS (SELECT week FROM player_weeks GROUP BY week HAVING NOT BOOL_OR(collection_gap)),
            k(weeks_later) AS (VALUES {ks})
            SELECT k.weeks_later, COUNT(*) AS characters_measured, AVG(CAST(w.player_id IS NOT NULL AS INTEGER)) AS retention
            FROM cohort c
            CROSS JOIN k
            JOIN good g ON g.week = c.first_seen_week + 7 * k.weeks_later
            LEFT JOIN player_weeks w ON w.player_id = c.player_id AND w.week = g.week
            GROUP BY k.weeks_later ORDER BY k.weeks_later""", [start, end])
    notes = ["weeks with collection gaps and weeks past the end of the data are left out"]
    if start < "2006-02-01":
        notes.append("the data starts in January 2006, so many characters 'first seen' then are older players")
    return {"first_seen_weeks": [start, end], "cohort_size": int(size), "curve": rows, "notes": notes}


def model_card() -> dict:
    """What the model is, how good it is (also per level band), its limitations and the bias findings.
    Use this for any question about model quality. It takes no arguments."""
    _, info = load_model()
    res = json.loads((results_dir() / "model_results.json").read_text())
    fair = json.loads((results_dir() / "fairness_results.json").read_text())
    r4 = lambda d, keys: {k: clean(d[k]) for k in keys}
    cal = res["calibration"]["test"]
    keys = ["pr_auc", "roc_auc", "brier", "mean_predicted", "actual"]
    engaged = res["engaged_slice"]["results"]["lightgbm (calibrated), all test weeks"]
    gaps = [{"compare": g["dimension"], "metric": g["metric"], "higher": g["high_group"], "lower": g["low_group"],
             "gap": clean(g["gap"]), "interval_95": [clean(g["ci_low"]), clean(g["ci_high"])]}
            for g in fair["calibrated"]["gaps"] if g["metric"] in ("fpr", "recall")]
    mit = fair["mitigation"]["overall"]
    flood = cal["calibrated, without flood weeks"]
    bands = [{"level_band": g["group"], "rows": g["rows"], "actual_churn_rate": clean(g["churn_rate"]),
              "recall": clean(g["recall"]), "false_positive_rate": clean(g["fpr"]),
              "note": None if g["compared"] else "too few churners to compare, and not seen in training"}
             for g in fair["calibrated"]["groups"] if g["dimension"] == "level_band"]
    return {
        "model": f"{info['model']} with sigmoid calibration",
        "predicts": f"probability that a character seen in a week is {info['label']} (inactive, not necessarily quit)",
        "training_weeks": info["train_weeks"], "test_weeks": info["test_weeks"],
        "test_base_churn_rate": clean(info["test_base_rate"]),
        "pr_auc_headline": {"all_test_weeks": clean(cal["calibrated, all test weeks"]["pr_auc"]),
                            "without_two_unusual_weeks_of_october_2008": clean(flood["pr_auc"]),
                            "base_rate_all_test_weeks": clean(cal["calibrated, all test weeks"]["actual"]),
                            "base_rate_without_those_weeks": clean(flood["actual"])},
        "test_metrics": r4(cal["calibrated, all test weeks"], keys),
        "test_metrics_without_two_unusual_weeks_of_october_2008": r4(cal["calibrated, without flood weeks"], keys),
        "engaged_characters_only_(active_at_least_3_of_previous_4_weeks)": r4(engaged, ["rows", "base_rate", "pr_auc", "roc_auc", "lift10"]),
        "at_decision_threshold": r4(res["at_threshold_calibrated"], ["threshold", "recall", "precision", "false_positive_rate"]),
        "top_drivers": [{"feature": FEATURE_WORDS[f], "share": clean(s), "time_proxy": bool(p)} for f, _, s, p in res["shap"][:5]],
        "by_level_band_at_decision_threshold": bands,
        "bias_largest_gaps_between_groups": gaps,
        "bias_mitigation_tried": {"method": f"reweighing by {fair['mitigation_dimension']} (not used in the final model)",
                                  "pr_auc_before": clean(mit["pr_auc"]["before"]), "pr_auc_after": clean(mit["pr_auc"]["after"])},
        "limitations": [
            UNSEEN_WARNING,
            "The expansion launch flag was never seen in training either.",
            "Calibration was added after the over-prediction had been seen on the test set.",
            "The engaged-only numbers were also added after seeing test results.",
            "One realm, one faction, 2006 to 2008. The data is historical, not live.",
            "The model flags low level characters and characters without a guild much more often.",
        ],
    }


TOOLS = [run_sql, churn_risk, explain_player, segment_report, retention_curve, model_card]
