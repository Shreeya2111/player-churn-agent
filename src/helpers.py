import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "wow-full.parquet"
PROC_DIR = ROOT / "data" / "processed"
DB_FILE = PROC_DIR / "churn.duckdb"
SQL_DIR = ROOT / "sql"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
RES_DIR = ROOT / "reports" / "results"

SEED = 42
CHURN_DAYS = 28

# wording that counts as saying the data cannot answer, used by the grader and the API log
REFUSAL = re.compile(r"data can(no|')t answer|data cannot answer|can(no|')t answer (this|that)|not (available|included|contained|recorded) "
                     r"in the data|data (does|do) not (include|contain|have)|data doesn't (include|contain|have)", re.I)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)

# time split (decided before any model was trained, see notebook 1)
TEST_START = pd.Timestamp("2008-08-04")
# a training week must have its label window closed before the test starts: week + 7 + 28 days
LABEL_CLOSED = pd.Timedelta(days=7 + CHURN_DAYS)
# the two weeks with the flood of new characters, test metrics are also reported without them
FLOOD_WEEKS = [pd.Timestamp("2008-10-06"), pd.Timestamp("2008-10-13")]

NUM_COLS = [
    "n_sessions", "minutes", "active_days", "days_since_last_seen", "longest_gap_hours", "minutes_4w",
    "minutes_trend", "weeks_active_prev4", "tenure_days", "evening_share", "night_share",
    "level", "levels_gained", "levels_gained_4w", "at_max_level",
    "in_guild", "guild_size", "guild_changes_4w", "guild_churn_rate",
    "n_zones", "city_share", "week_of_year", "wotlk_launch",
]
CAT_COLS = ["race", "class"]
FEATURES = NUM_COLS + CAT_COLS
CAT_LEVELS = {
    "race": ["Blood Elf", "Orc", "Tauren", "Troll", "Undead"],
    "class": ["Death Knight", "Druid", "Hunter", "Mage", "Paladin", "Priest", "Rogue", "Shaman", "Warlock", "Warrior"],
}
# features that can tell the model *when* a row is from, not only how the player behaves
TIME_PROXIES = {
    "tenure_days": "can only be large late in the data",
    "week_of_year": "calendar",
    "wotlk_launch": "calendar",
    "guild_churn_rate": "carries the churn level of earlier months",
    "guild_size": "follows how busy the realm is",
    "level": "the level cap rises with each expansion",
    "at_max_level": "the level cap rises with each expansion",
}


def load_features(db_file=DB_FILE):
    import duckdb  # only needed here

    with duckdb.connect(str(db_file), read_only=True) as con:
        df = con.execute("SELECT * FROM features WHERE use_28 ORDER BY week, player_id").df()
    df["week"] = pd.to_datetime(df.week)
    return df


def time_split(df):
    train = df[df.week + LABEL_CLOSED <= TEST_START]
    test = df[df.week >= TEST_START]
    return train.reset_index(drop=True), test.reset_index(drop=True)


def time_folds(train, n_folds=5, weeks_per_fold=10):
    # expanding window: validate on blocks of 10 weeks at the end of the training data,
    # train on everything whose label was already closed when the block starts
    weeks = np.sort(train.week.unique())[-n_folds * weeks_per_fold:]
    folds = []
    for block in np.split(weeks, n_folds):
        tr = np.flatnonzero(train.week + LABEL_CLOSED <= block[0])
        va = np.flatnonzero(train.week.isin(block))
        folds.append((tr, va))
    return folds


def lift_at(y, p, share=0.10):
    # churn rate in the top share of scores divided by the overall rate. rows tied at the cut
    # count with their average, so the order of tied rows does not matter
    y, p = np.asarray(y, float), np.asarray(p, float)
    k = int(round(share * len(y)))
    cut = np.sort(p)[::-1][k - 1]
    above, tied = p > cut, p == cut
    hits = y[above].sum() + (k - above.sum()) * y[tied].mean()
    return hits / k / y.mean()


def eval_probs(y, p):
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "lift10": float(lift_at(y, p)),
    }


def cost_at_threshold(y, p, t, cost_fn, cost_fp):
    y, flag = np.asarray(y), np.asarray(p) >= t
    return cost_fn * int((~flag & (y == 1)).sum()) + cost_fp * int((flag & (y == 0)).sum())


def bootstrap_players(players, stat, n_boot=500, seed=SEED):
    # the weeks of one player are not independent, so whole players are resampled.
    # stat gets one weight per row (how often the row's player was drawn)
    rng = np.random.default_rng(seed)
    codes, uniques = pd.factorize(players)
    out = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques))
        out.append(stat(counts[codes]))
    return np.array(out)


def psi(reference, current, bins=10):
    # population stability index. bins are the deciles of the reference values
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    shares = lambda x: np.clip(np.bincount(np.searchsorted(edges, x), minlength=len(edges) + 1) / len(x), 1e-4, None)
    e, a = shares(reference), shares(current)
    return float(np.sum((a - e) * np.log(a / e)))
