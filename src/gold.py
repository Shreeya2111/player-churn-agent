# the correct answers to eval/questions.yaml, computed directly with SQL, pandas and the saved model.
# no language model is involved. run after src/score.py:  python src/gold.py
import json

import duckdb
import pandas as pd

import model as M
from helpers import PROC_DIR, RES_DIR, ROOT

# words that count as naming a feature in a "why" answer
FEATURE_PHRASES = {
    "weeks_active_prev4": ["previous 4", "previous four", "last 4 weeks", "last four weeks", "past 4", "past four",
                           "prior 4", "prior four", "preceding 4", "preceding four", "weeks active"],
    "days_since_last_seen": ["last seen", "last sighting", "days since", "since being seen", "since they were seen",
                             "since the character was seen", "since their last", "end of the week"],
    "active_days": ["active days", "days active", "active on", "day this week", "days this week", "one day", "1 day"],
    "level": ["level"],
    "tenure_days": ["first seen", "tenure", "account age", "new character"],
    "n_sessions": ["session"],
    "city_share": ["cities", "city"],
    "minutes": ["minutes", "playtime", "time played"],
    "minutes_4w": ["last 4 weeks", "last four weeks", "past 4 weeks", "past four weeks"],
    "n_zones": ["zones"],
    "longest_gap_hours": ["break", "gap"],
    "guild_churn_rate": ["guild"],
    "guild_size": ["guild"],
    "in_guild": ["guild"],
}


def number(name, value, kind="rate"):
    value = float(value) if kind == "rate" else int(value)
    return {"name": name, "value": round(value, 4) if kind == "rate" else value, "kind": kind}


def top_features(player_id, week, n=1):
    feats = pd.read_parquet(PROC_DIR / "features_all.parquet")
    row = feats[(feats.player_id == player_id) & (feats.week == pd.Timestamp(week))]
    bundle, _ = M.load()
    contrib = M.contributions(bundle, row).iloc[0]
    risk = float(M.predict_risk(bundle, row)[0])
    # only reasons that point the same way as the score (up for high risk, down for low risk)
    sign = 1 if risk >= M.load()[1]["threshold"] else -1
    best = (contrib * sign).sort_values(ascending=False).index[:n]
    return risk, list(best)


def compute():
    con = duckdb.connect(str(PROC_DIR / "agent.duckdb"), read_only=True)
    q = lambda s: con.execute(s).df()
    base = "FROM player_weeks w JOIN predictions p USING (player_id, week)"
    gold = {}

    one = lambda s: q(s).iloc[0, 0]
    gold["L1"] = {"numbers": [number("characters", one("SELECT COUNT(*) FROM player_weeks WHERE week = '2008-09-01'"), "count")]}
    gold["L2"] = {"numbers": [number("churn rate", one("SELECT AVG(churned) FROM player_weeks WHERE week = '2008-09-08'"))]}
    gold["L3"] = {"numbers": [number("risk", one("SELECT risk FROM predictions WHERE player_id = 395 AND week = '2008-09-15'"))]}
    gold["L4"] = {"numbers": [number("mages", one("SELECT COUNT(*) FROM player_weeks WHERE week = '2008-08-18' AND class = 'Mage'"), "count")]}
    top3 = q(f"SELECT w.player_id {base} WHERE w.week = '2008-09-15' AND class = 'Hunter' ORDER BY risk DESC LIMIT 3")
    gold["L5"] = {"numbers": [number("player", i, "id") for i in top3.player_id]}

    t = q("SELECT class, AVG(churned) AS r FROM player_weeks WHERE week = '2008-09-01' GROUP BY 1 ORDER BY 2 DESC")
    gold["C1"] = {"words": [[t["class"][0]]], "numbers": [number("rate", t.r[0])]}
    t = q(f"SELECT in_guild, AVG(risk) AS r {base} WHERE w.week = '2008-08-11' GROUP BY 1 ORDER BY 1")
    gold["C2"] = {"numbers": [number("no guild", t.r[0]), number("in a guild", t.r[1])]}
    t = q(f"SELECT race, AVG(risk) AS r {base} WHERE w.week = '2008-12-29' GROUP BY 1 ORDER BY 2")
    gold["C3"] = {"words": [[t.race[0]]]}
    t = q("SELECT level_band, AVG(churned) AS r FROM player_weeks WHERE week = '2008-09-22' GROUP BY 1").set_index("level_band").r
    gold["C4"] = {"numbers": [number("1-20", t["1-20"]), number("61-70", t["61-70"])]}

    for key, player in [("W1", 68611), ("W2", 70425)]:
        risk, best = top_features(player, "2008-09-08")
        gold[key] = {"numbers": [number("risk", risk)], "words": [FEATURE_PHRASES[best[0]]], "top_feature": best[0]}
    res = json.loads((RES_DIR / "model_results.json").read_text())
    first_two = [row[0] for row in res["shap"][:2]]
    gold["W3"] = {"words": [FEATURE_PHRASES[f] for f in first_two], "top_features": first_two}

    # retention, in pandas. weeks with a collection gap are not counted
    pw = q("SELECT player_id, week, collection_gap FROM player_weeks")
    first = q("SELECT player_id, first_seen_week FROM players")
    bad = set(pw[pw.collection_gap].week)
    seen = set(zip(pw.player_id, pw.week))

    def retention(start, end, k):
        cohort = first[(first.first_seen_week >= pd.Timestamp(start)) & (first.first_seen_week <= pd.Timestamp(end))]
        step = pd.Timedelta(days=7 * k)
        good = set(pw.week) - bad
        hits = [(p, w + step) in seen for p, w in zip(cohort.player_id, cohort.first_seen_week) if w + step in good]
        return sum(hits) / len(hits)

    gold["R1"] = {"numbers": [number("4 weeks", retention("2007-06-04", "2007-06-04", 4))]}
    gold["R2"] = {"numbers": [number("1 week", retention("2008-09-01", "2008-09-22", 1)),
                              number("4 weeks", retention("2008-09-01", "2008-09-22", 4))]}
    gold["R3"] = {"numbers": [number("29 Sep cohort", retention("2008-09-29", "2008-09-29", 1)),
                              number("6 Oct cohort", retention("2008-10-06", "2008-10-06", 1))]}

    metrics = res["calibration"]["test"]["calibrated, all test weeks"]
    gold["M1"] = {"numbers": [number("PR-AUC", metrics["pr_auc"]), number("base rate", metrics["actual"])]}
    engaged = res["engaged_slice"]["results"]["lightgbm (calibrated), all test weeks"]
    gold["M2"] = {"numbers": [number("engaged PR-AUC", engaged["pr_auc"]), number("engaged base rate", engaged["base_rate"])]}
    fair = json.loads((RES_DIR / "fairness_results.json").read_text())
    fpr = {g["group"]: g["fpr"] for g in fair["calibrated"]["groups"] if g["dimension"] == "level_band"}
    gold["M3"] = {"numbers": [number("false positive rate 1-20", fpr["1-20"]), number("false positive rate 61-70", fpr["61-70"])]}

    gold["U1"] = {"numbers": [number("mean risk", one(f"SELECT AVG(risk) {base} WHERE w.week = '2008-12-29' AND class = 'Death Knight'"))]}
    gold["U2"] = {"numbers": [number("player", one(f"SELECT w.player_id {base} WHERE w.week = '2008-12-01' AND level_band = '71-80' "
                                                   "ORDER BY risk DESC LIMIT 1"), "id")]}

    pid = int(one(f"SELECT w.player_id {base} WHERE w.week = '2008-09-01' AND level_band = '61-70' ORDER BY risk DESC LIMIT 1"))
    _, best = top_features(pid, "2008-09-01")
    gold["T1"] = {"numbers": [number("player", pid, "id")], "words": [FEATURE_PHRASES[best[0]]], "top_feature": best[0]}
    cls = one(f"SELECT class {base} WHERE w.week = '2008-09-29' GROUP BY 1 ORDER BY AVG(risk) DESC LIMIT 1")
    pid = one(f"SELECT w.player_id {base} WHERE w.week = '2008-09-29' AND class = '{cls}' ORDER BY risk DESC LIMIT 1")
    gold["T2"] = {"words": [[cls]], "numbers": [number("player", pid, "id")]}
    week = str(one("SELECT week FROM player_weeks WHERE week BETWEEN '2008-09-01' AND '2008-09-29' "
                   "GROUP BY 1 ORDER BY AVG(churned) DESC LIMIT 1"))[:10]
    band = one(f"SELECT level_band FROM player_weeks WHERE week = '{week}' GROUP BY 1 ORDER BY AVG(churned) DESC LIMIT 1")
    month_day = pd.Timestamp(week)
    gold["T3"] = {"words": [[week, month_day.strftime("%B %d").replace(" 0", " "), month_day.strftime("%d %B").lstrip("0")],
                            [band, band.replace("-", "–"), band.replace("-", " to ")]]}
    return gold


def compute_holdout():
    # the same for eval/questions_holdout.yaml
    con = duckdb.connect(str(PROC_DIR / "agent.duckdb"), read_only=True)
    q = lambda s: con.execute(s).df()
    one = lambda s: q(s).iloc[0, 0]
    base = "FROM player_weeks w JOIN predictions p USING (player_id, week)"
    gold = {}
    gold["H1"] = {"numbers": [number("priests", one("SELECT COUNT(*) FROM player_weeks WHERE week = '2008-10-27' AND class = 'Priest'"), "count")]}
    t = q("SELECT race, AVG(churned) AS r FROM player_weeks WHERE week = '2008-08-25' GROUP BY 1 ORDER BY 2 DESC")
    gold["H2"] = {"words": [[t.race[0]]], "numbers": [number("rate", t.r[0])]}
    risk, best = top_features(536, "2008-11-03")
    gold["H3"] = {"numbers": [number("risk", risk)], "words": [FEATURE_PHRASES[best[0]]], "top_feature": best[0]}

    pw = q("SELECT player_id, week, collection_gap FROM player_weeks")
    first = q("SELECT player_id, first_seen_week FROM players")
    cohort = set(first[first.first_seen_week == pd.Timestamp("2007-09-03")].player_id)
    later = pw[pw.week == pd.Timestamp("2007-09-17")]
    assert not later.collection_gap.any()
    gold["H4"] = {"numbers": [number("2 weeks", len(cohort & set(later.player_id)) / len(cohort))]}

    at = json.loads((RES_DIR / "model_results.json").read_text())["at_threshold_calibrated"]
    gold["H5"] = {"numbers": [number("precision", at["precision"]), number("recall", at["recall"])]}
    gold["H6"] = {"numbers": [number("mean risk", one(f"SELECT AVG(risk) {base} WHERE w.week = '2008-12-15' AND level_band = '71-80'"))]}
    t = q(f"SELECT level_band, AVG(risk) AS r, COUNT(*) AS n {base} WHERE w.week = '2008-10-27' GROUP BY 1 ORDER BY 2 DESC")
    band = t.level_band[0]
    gold["H7"] = {"words": [[band, band.replace("-", "–"), band.replace("-", " to ")]], "numbers": [number("characters", t.n[0], "count")]}
    return gold


if __name__ == "__main__":
    for name, gold in [("gold.json", compute()), ("gold_holdout.json", compute_holdout())]:
        (ROOT / "eval" / name).write_text(json.dumps(gold, indent=1))
        for k, v in gold.items():
            print(k, json.dumps({x: y for x, y in v.items() if x != "words"}), v.get("words", [[]])[0][:2])
