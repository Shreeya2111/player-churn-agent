import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
sys.path.append(str(Path(__file__).resolve().parent))
from helpers import DB_FILE, RAW_FILE, SEED  # noqa: E402
from make_data import connect, run_sql  # noqa: E402
from make_fixture import make_raw  # noqa: E402
from slow_features import slow_guild, slow_row, week_guilds  # noqa: E402

LABEL_COLS = ["churn", "use_28"]  # these look into the future by definition


def build_from(df, folder, name):
    path = folder / f"{name}.parquet"
    df.to_parquet(path, index=False)
    con = connect(path)
    run_sql(con)
    return con


def table(con, name):
    return con.execute(f"SELECT * FROM {name}").df()


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    return build_from(make_raw(), tmp_path_factory.mktemp("small"), "raw")


def compare(con, rows):
    # rows: (player_id, week) pairs to check against the slow version
    feats = table_rows(con, rows)
    guilds = week_guilds(con.execute("SELECT player_id, ts, guild FROM obs").df())
    labels = table(con, "player_weeks_all")
    ids = sorted({int(p) for p, _ in rows})
    obs = con.execute(f"SELECT * FROM obs WHERE player_id IN ({','.join(map(str, ids))})").df()
    n_rates = 0
    for (pid, week), sql in zip(rows, feats):
        mine = obs[obs.player_id == pid]
        ref = slow_row(mine, week)
        g = guilds[(guilds.player_id == pid) & (guilds.week == week)].guild.iloc[0]
        ref["guild_size"], ref["guild_churn_rate"] = slow_guild(guilds, labels, None if pd.isna(g) else int(g), week)
        n_rates += ref["guild_churn_rate"] is not None
        for col, expected in ref.items():
            got = sql[col]
            if expected is None:
                assert pd.isna(got), (pid, week, col, got)
            else:
                assert got == pytest.approx(expected, abs=1e-6), (pid, week, col, got, expected)
    return n_rates


def table_rows(con, rows):
    out = []
    for pid, week in rows:
        r = con.execute("SELECT * FROM features WHERE player_id = ? AND week = ?", [int(pid), week.date()]).df()
        assert len(r) == 1
        out.append(r.iloc[0])
    return out


def sample_rows(con, n):
    keys = con.execute("SELECT player_id, week FROM features ORDER BY week, player_id").df()
    keys = keys.sample(n, random_state=SEED)
    return [(r.player_id, pd.Timestamp(r.week)) for r in keys.itertuples()]


def test_one_row_per_player_week(small):
    n, keys, expected = small.execute(
        "SELECT (SELECT COUNT(*) FROM features), (SELECT COUNT(DISTINCT (player_id, week)) FROM features), "
        "(SELECT COUNT(DISTINCT (player_id, date_trunc('week', ts))) FROM obs)").fetchone()
    assert n == keys == expected


def test_sql_matches_slow_python(small):
    n_rates = compare(small, sample_rows(small, 120))
    assert n_rates > 20  # the guild history part was really exercised


def test_changing_the_future_does_not_change_earlier_rows(tmp_path):
    cut = pd.Timestamp("2006-07-03")  # a Monday
    raw = make_raw()
    changed = raw.copy()
    later = changed.datetime >= cut
    changed.loc[later, "level"] = 60
    changed.loc[later, "guild"] = 3.0
    changed.loc[later, "where"] = "Shattrath City"
    # half of the other characters also disappear
    changed = changed[~(later & (changed.player_id % 2 == 0))]

    a = table(build_from(raw, tmp_path, "a"), "features")
    b = table(build_from(changed, tmp_path, "b"), "features")

    def before(f):
        f = f[pd.to_datetime(f.week) + pd.Timedelta(days=7) <= cut]
        return f.drop(columns=LABEL_COLS).sort_values(["week", "player_id"]).reset_index(drop=True)

    pd.testing.assert_frame_equal(before(a), before(b))
    assert before(a).guild_churn_rate.notna().sum() > 50
    # and the change really did something
    assert len(a) != len(b)


def test_guild_rate_only_uses_closed_windows(small):
    # no history yet: the first week with a closed label is the first usable week + 5 weeks
    first_use = small.execute("SELECT MIN(week) FROM player_weeks_all WHERE use_28").fetchone()[0]
    first_rate = small.execute("SELECT MIN(week) FROM features WHERE guild_churn_rate IS NOT NULL").fetchone()[0]
    assert (first_rate - first_use).days == 35


# ---------- real data, skipped when it is not there ----------
needs_data = pytest.mark.skipif(not (RAW_FILE.exists() and DB_FILE.exists()),
                                reason="needs data/raw and python src/make_data.py")


@pytest.fixture(scope="module")
def real():
    import duckdb
    con = duckdb.connect(str(DB_FILE), read_only=True)
    yield con
    con.close()


@needs_data
def test_real_one_row_per_player_week(real):
    n, keys = real.execute("SELECT COUNT(*), COUNT(DISTINCT (player_id, week)) FROM features").fetchone()
    assert n == keys
    assert n == real.execute("SELECT COUNT(*) FROM player_weeks_all").fetchone()[0]


@needs_data
def test_real_labels_checked_from_raw_file(real):
    # recompute the label of some player-weeks straight from the raw file, without the SQL tables.
    # only ids that have a single race and class, so that player_id == the raw id
    keys = real.execute(
        "SELECT player_id, week, churn FROM features f WHERE use_28 AND player_id < 100000 "
        "AND NOT EXISTS (SELECT 1 FROM characters c WHERE c.raw_id = f.player_id AND c.player_id <> f.player_id) "
        "ORDER BY week, player_id").df()
    keys = pd.concat([keys[keys.churn == 1].sample(10, random_state=SEED), keys[keys.churn == 0].sample(10, random_state=SEED)])
    raw = pd.read_parquet(RAW_FILE, columns=["player_id", "datetime"],
                          filters=[("player_id", "in", [int(i) for i in keys.player_id])])
    for r in keys.itertuples():
        t = raw[raw.player_id == r.player_id].datetime
        week_end = pd.Timestamp(r.week) + pd.Timedelta(days=7)
        seen_again = ((t >= week_end) & (t < week_end + pd.Timedelta(days=28))).any()
        assert r.churn == int(not seen_again), (r.player_id, r.week)


@needs_data
def test_real_sql_matches_slow_python(real):
    assert compare(real, sample_rows(real, 40)) > 5


@needs_data
def test_real_features_have_no_impossible_values(real):
    bad = real.execute("SELECT COUNT(*) FROM features WHERE minutes <= 0 OR active_days NOT BETWEEN 1 AND 7 "
                       "OR days_since_last_seen NOT BETWEEN 0 AND 7 OR evening_share NOT BETWEEN 0 AND 1 "
                       "OR guild_churn_rate NOT BETWEEN 0 AND 1 OR minutes_4w < minutes").fetchone()[0]
    assert bad == 0
    assert np.isfinite(real.execute("SELECT AVG(minutes_trend) FROM features").fetchone()[0])
