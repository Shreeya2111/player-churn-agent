import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from make_data import connect, run_sql  # noqa: E402

T = pd.Timestamp


def write_raw(path):
    # player 900 is online every day at 12:00 so that every day is "collected", except an outage of 4 days.
    # 2006-01-02 is a Monday
    rows = []

    def seen(pid, when, race="Orc", cls="Mage", guild=None, level=10, zone="Durotar"):
        rows.append(dict(player_id=pid, guild=guild, level=level, race=race, **{"class": cls},
                         where=zone, datetime=T(when)))

    outage = pd.date_range("2006-05-01", "2006-05-04")
    for day in pd.date_range("2006-01-02", "2006-07-30"):
        if day in outage:
            continue
        for k in range(80):  # 80 samples = a day counts as collected
            seen(900, day + pd.Timedelta(minutes=10 * k))

    seen(1, "2006-02-06 10:00")  # week of 02-06
    seen(1, "2006-03-12 23:00")  # Sunday of week 03-06, exactly 4 weeks later -> not churned
    seen(2, "2006-02-06 10:00")
    seen(2, "2006-03-13 00:00")  # week 03-13, 5 weeks later -> churned at 28 days, not at 56
    seen(3, "2006-02-06 10:00")
    seen(3, "2006-02-06 10:00")  # exact duplicate row
    seen(4, "2006-02-06 10:00")
    seen(4, "2006-02-20 10:00", race="Undead", cls="Rogue")  # same id, other character
    seen(5, "2006-02-06 10:00", race="5人")  # broken row
    pd.DataFrame(rows).to_parquet(path)


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    path = tmp_path_factory.mktemp("raw") / "mini.parquet"
    write_raw(path)
    c = connect(path)
    run_sql(c)
    return c


def row(con, pid, week):
    return con.execute("SELECT * FROM player_weeks_all WHERE player_id = ? AND week = ?", [pid, week]).df().iloc[0]


def test_one_row_per_player_week(con):
    n, d = con.execute("SELECT COUNT(*), COUNT(DISTINCT (player_id, week)) FROM player_weeks_all").fetchone()
    assert n == d


def test_labels_by_hand(con):
    assert row(con, 1, "2006-02-06").churn_28 == 0
    assert row(con, 1, "2006-02-06").churn_14 == 1
    assert row(con, 2, "2006-02-06").churn_28 == 1
    assert row(con, 2, "2006-02-06").churn_56 == 0
    assert row(con, 3, "2006-02-06").churn_28 == 1


def test_cleaning(con):
    assert con.execute("SELECT COUNT(*) FROM obs WHERE player_id = 3").fetchone()[0] == 1
    assert con.execute("SELECT COUNT(*) FROM obs WHERE player_id = 5").fetchone()[0] == 0
    ids = con.execute("SELECT player_id FROM characters WHERE raw_id = 4 ORDER BY 1").df().player_id.tolist()
    assert ids == [4, 100004]


def test_gap_and_exclusions(con):
    gaps = con.execute("SELECT * FROM gaps").df()
    assert len(gaps) == 1 and gaps.n_days.iloc[0] == 4
    use = dict(con.execute("SELECT week, use_28 FROM player_weeks_all WHERE player_id = 900").fetchall())
    use = {str(k): v for k, v in use.items()}
    assert not use["2006-01-23"]  # warm up
    assert use["2006-01-30"]
    assert use["2006-03-27"]      # label window 04-03 .. 04-30 ends the day before the outage
    assert not use["2006-04-03"]  # label window touches 05-01
    assert not use["2006-05-01"]  # the outage is in the snapshot week itself
    assert use["2006-05-08"]
    # data ends 07-30 (partial day), so the last usable label window ends before it
    assert use["2006-06-19"]
    assert not use["2006-06-26"]
