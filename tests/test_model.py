import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
import model as M  # noqa: E402
from helpers import (CAT_LEVELS, NUM_COLS, TEST_START, bootstrap_players, lift_at,  # noqa: E402
                     time_folds, time_split)


def fake_features(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 50, n).astype(float) for c in NUM_COLS})
    for c, levels in CAT_LEVELS.items():
        df[c] = rng.choice(levels, n)
    df.loc[::7, "guild_churn_rate"] = np.nan
    df["churn"] = (rng.random(n) < 0.1 + 0.5 * (df.active_days < 10)).astype(int)
    df["week"] = pd.Timestamp("2007-01-01") + pd.to_timedelta(7 * rng.integers(0, 100, n), unit="D")
    df["player_id"] = rng.integers(0, 300, n)
    return df.sort_values("week").reset_index(drop=True)


def test_time_split_leaves_a_28_day_gap():
    train, test = time_split(fake_features())
    assert test.week.min() >= TEST_START
    # the label window of the last training week ends before the first test week starts
    assert train.week.max() + pd.Timedelta(days=7 + 28) <= TEST_START


def test_folds_only_train_on_closed_labels():
    train, _ = time_split(fake_features())
    folds = time_folds(train)
    assert len(folds) == 5
    for tr, va in folds:
        assert train.week.iloc[tr].max() + pd.Timedelta(days=35) <= train.week.iloc[va].min()


def test_lift_with_ties():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    assert lift_at(y, np.linspace(1, 0, 10)) == pytest.approx(5.0)  # top row is a churner, base rate 0.2
    assert lift_at(y, np.zeros(10)) == pytest.approx(1.0)  # all tied: no better than random


@pytest.mark.parametrize("name, params", [("lightgbm", dict(n_estimators=20, num_leaves=7)),
                                          ("logistic regression", dict(C=1.0))])
def test_contributions_add_up_to_the_score(name, params):
    df = fake_features()
    bundle = M.fit(name, params, df)
    part = df.head(50)
    risk = M.predict_risk(bundle, part)
    total = M.contributions(bundle, part).sum(axis=1)
    # log-odds minus the sum of contributions is the same base value on every row
    base = np.log(risk / (1 - risk)) - total.values
    assert np.ptp(base) < 1e-6


def test_bootstrap_keeps_players_together():
    players = pd.Series([1, 1, 1, 2, 2, 3])
    for w in bootstrap_players(players, lambda w: w, n_boot=20):
        assert w[0] == w[1] == w[2] and w[3] == w[4]


def test_calibration_keeps_the_ranking_and_fixes_the_mean():
    rng = np.random.default_rng(42)
    true = rng.uniform(0.02, 0.6, 20000)
    y = (rng.random(len(true)) < true).astype(int)
    too_high = M.calibrate(true, (1.0, 0.8))  # scores pushed up
    fixed = M.calibrate(too_high, M.fit_sigmoid(too_high, y))
    assert (np.argsort(too_high, kind="stable") == np.argsort(fixed, kind="stable")).all()
    assert too_high.mean() - y.mean() > 0.1
    assert fixed.mean() == pytest.approx(y.mean(), abs=1e-3)


def test_contributions_match_calibrated_score():
    df = fake_features()
    bundle = M.fit("lightgbm", dict(n_estimators=20, num_leaves=7), df)
    bundle["calibrator"] = (0.8, -0.5)
    part = df.head(50)
    base = M.log_odds(M.predict_risk(bundle, part)) - M.contributions(bundle, part).sum(axis=1).values
    assert np.ptp(base) < 1e-6
