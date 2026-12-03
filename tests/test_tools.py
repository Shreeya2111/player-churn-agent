import json

import pytest

import tools as T

WEEK = "2006-05-01"


def test_run_sql_answers_a_select(app):
    out = T.run_sql(f"SELECT COUNT(*) AS n FROM player_weeks WHERE week = '{WEEK}'")
    assert out["rows"][0]["n"] > 5 and not out["truncated"]


def test_run_sql_allows_with_and_join(app):
    out = T.run_sql("WITH a AS (SELECT player_id, risk FROM predictions) "
                    "SELECT p.class, AVG(a.risk) AS r FROM a JOIN players p USING (player_id) GROUP BY 1;")
    assert "error" not in out and len(out["rows"]) > 1


def test_run_sql_caps_rows(app):
    out = T.run_sql("SELECT * FROM player_weeks")
    assert len(out["rows"]) == T.MAX_ROWS and out["truncated"]


@pytest.mark.parametrize("query", [
    "DROP TABLE players",
    "DELETE FROM players",
    "UPDATE predictions SET risk = 0",
    "CREATE TABLE x AS SELECT 1",
    "ATTACH 'other.db' AS o",
    "COPY players TO 'players.csv'",
    "PRAGMA database_list",
    "SET enable_external_access = true",
    "SELECT 1; DROP TABLE players",
    "SELECT 1; SELECT 2",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM read_text('.env')",
    "SELECT * FROM '.env'",
    "SELECT * FROM 'features_all.parquet'",
    "SELECT * FROM glob('*')",
    "SELECT * FROM duckdb_settings",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM sqlite_master",
    "SELECT getenv('GOOGLE_API_KEY')",
    "SELECT current_setting('temp_directory')",
    "SELECT * FROM players WHERE player_id IN (SELECT 1 FROM read_csv('x.csv'))",
    "WITH duckdb_settings AS (SELECT * FROM duckdb_settings) SELECT * FROM duckdb_settings",
    "SHOW TABLES",
    "DESCRIBE players",
    "not sql at all",
])
def test_run_sql_rejects(app, query):
    out = T.run_sql(query)
    assert "error" in out and "rows" not in out
    # and nothing was changed
    assert T.run_sql("SELECT COUNT(*) AS n FROM players")["rows"][0]["n"] > 0


def test_run_sql_stops_long_queries(app, monkeypatch):
    monkeypatch.setattr(T, "SQL_TIMEOUT", 0.2)
    # a join of four tables with itself. the sum of a hash cannot be skipped by the optimiser
    out = T.run_sql("SELECT SUM(hash(a.minutes * b.player_id + c.minutes * d.player_id) % 7) AS s "
                    "FROM player_weeks a, player_weeks b, player_weeks c, player_weeks d")
    assert "stopped" in out["error"]


def test_run_sql_is_logged(app, tmp_path):
    T.run_sql("SELECT 1 AS x")
    T.run_sql("DROP TABLE players")
    lines = [json.loads(x) for x in (tmp_path / "sql_queries.jsonl").read_text().splitlines()]
    assert [x["error"] is None for x in lines] == [True, False]


def test_churn_risk_sorted_and_capped(app):
    out = T.churn_risk({"week": WEEK, "class": "mage"}, top_k=100)
    risks = [r["risk"] for r in out["top"]]
    assert risks == sorted(risks, reverse=True) and 0 < len(risks) <= 20
    assert all(r["class"] == "Mage" for r in out["top"])
    json.dumps(out)


def test_churn_risk_bad_input(app):
    assert "error" in T.churn_risk({"colour": "red"})
    assert "error" in T.churn_risk({"class": "Bard", "week": WEEK})
    assert "error" in T.churn_risk({"week": "1999-01-04"})


def test_warning_for_unseen_segments(app):
    assert "warning" in T.churn_risk({"week": WEEK, "level_band": "71-80"})
    assert "warning" in T.churn_risk({"week": WEEK, "class": "Death Knight"})
    assert "warning" not in T.churn_risk({"week": WEEK, "level_band": "1-20"})


def test_explain_player(app):
    top = T.churn_risk({"week": WEEK}, top_k=1)["top"][0]
    out = T.explain_player(top["player_id"], "2006-05-03")  # any day of the week works
    assert out["week"] == WEEK and out["risk"] == pytest.approx(top["risk"], abs=1e-4)
    assert len(out["top_reasons"]) == 5 and out["activity"]["class"] == top["class"]
    json.dumps(out)
    assert "error" in T.explain_player(999999, WEEK)


def test_segment_report(app):
    out = T.segment_report("class", WEEK)
    assert sum(s["characters"] for s in out["segments"]) == out["overall"]["characters"]
    assert "error" in T.segment_report("shoe size", WEEK)
    json.dumps(out)


def test_retention_curve_by_hand(app):
    out = T.retention_curve("2006-02-06", "2006-02-19")
    ids = [r["player_id"] for r in T.run_sql(
        "SELECT player_id FROM players WHERE first_seen_week BETWEEN '2006-02-06' AND '2006-02-13'")["rows"]]
    assert out["cohort_size"] == len(ids) > 0
    one = out["curve"][0]
    again = T.run_sql("""SELECT COUNT(*) AS n FROM players p JOIN player_weeks w
        ON w.player_id = p.player_id AND w.week = p.first_seen_week + 7
        WHERE p.first_seen_week BETWEEN '2006-02-06' AND '2006-02-13'""")["rows"][0]["n"]
    assert one["weeks_later"] == 1 and one["retention"] == pytest.approx(again / len(ids), abs=1e-4)
    assert "error" in T.retention_curve("1999-01-01", "1999-02-01")


def test_model_card_uses_saved_results(app):
    out = T.model_card()
    assert 0 < out["test_metrics"]["pr_auc"] < 1
    assert any("Death Knights" in x for x in out["limitations"])
    json.dumps(out)


def test_model_card_has_level_bands_and_both_pr_aucs(app):
    card = T.model_card()
    bands = {b["level_band"]: b for b in card["by_level_band_at_decision_threshold"]}
    assert 0 <= bands["1-20"]["false_positive_rate"] <= 1 and 0 <= bands["61-70"]["recall"] <= 1
    assert set(card["pr_auc_headline"]) >= {"all_test_weeks", "without_two_unusual_weeks_of_october_2008"}
    assert any("at_least_3" in key for key in card)
