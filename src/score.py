# scores every player-week with the saved model and writes what the agent and the API read:
#   agent.duckdb          three tables only: player_weeks, predictions, players
#   features_all.parquet  model inputs per player-week, for explanations
# usage: python src/score.py   (after make_data.py and notebook 2)
import duckdb
import pandas as pd

import model as M
from helpers import DB_FILE, MODEL_DIR, PROC_DIR


def level_band(level):
    return pd.cut(level, [0, 20, 40, 60, 70, 80], labels=["1-20", "21-40", "41-60", "61-70", "71-80"]).astype(str)


def score(db_file=DB_FILE, out_dir=PROC_DIR, model_dir=MODEL_DIR):
    bundle, info = M.load(model_dir)
    with duckdb.connect(str(db_file), read_only=True) as con:
        # the last week of the file is not complete, so it is left out
        feats = con.execute("SELECT f.* FROM features f, data_range r WHERE f.week + 7 <= r.end_day "
                            "ORDER BY f.week, f.player_id").df()
        flags = con.execute("SELECT week, gap_in_week FROM week_flags").df()
        players = con.execute("""
            SELECT c.player_id, CAST(c.race AS VARCHAR) AS race, CAST(c.class AS VARCHAR) AS class,
                   MIN(a.week) AS first_seen_week, MAX(a.week) AS last_seen_week,
                   COUNT(*) AS weeks_seen, MAX(a.level) AS max_level
            FROM characters c
            JOIN week_activity a USING (player_id)
            GROUP BY ALL ORDER BY c.player_id""").df()
    feats["week"] = pd.to_datetime(feats.week)
    flags["week"] = pd.to_datetime(flags.week)
    feats = feats.merge(flags, on="week", how="left")

    pw = feats[["player_id", "week", "race", "class", "level", "minutes", "n_sessions", "active_days",
                "days_since_last_seen", "weeks_active_prev4", "minutes_trend", "tenure_days"]].copy()
    pw.insert(5, "level_band", level_band(pw.level))
    pw["in_guild"] = feats.in_guild.astype(bool)
    # the outcome is only given where the label is trustworthy
    pw["churned"] = feats.churn.where(feats.use_28).astype("Int8")
    pw["collection_gap"] = feats.gap_in_week.astype(bool)

    train_end = pd.Timestamp(info["train_weeks"][1])
    preds = feats[["player_id", "week"]].copy()
    preds["risk"] = M.predict_risk(bundle, feats)
    # scores on weeks the model was trained on look better than they would for new data
    preds["period"] = (feats.week <= train_end).map({True: "training", False: "after_training"})

    out_dir.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out_dir / "features_all.parquet", index=False)
    target = out_dir / "agent.duckdb"
    target.unlink(missing_ok=True)
    with duckdb.connect(str(target)) as con:
        for name, frame in [("player_weeks", pw), ("predictions", preds), ("players", players)]:
            con.register("frame", frame)
            dates = [c for c in frame.columns if c.endswith("week")]
            select = ", ".join(f'CAST("{c}" AS DATE) AS "{c}"' if c in dates else f'"{c}"' for c in frame.columns)
            con.execute(f"CREATE TABLE {name} AS SELECT {select} FROM frame")
            con.unregister("frame")
            print(name, len(frame))


if __name__ == "__main__":
    score()
