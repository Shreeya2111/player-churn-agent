# writes a small made up version of the raw parquet file (same columns), so the tests can run without
# the real data. one filler character is always online, so that only the planned outage is a gap.
# by hand: python tests/make_fixture.py some_file.parquet
import sys

import numpy as np
import pandas as pd

RACES = ["Orc", "Tauren", "Troll", "Undead", "Blood Elf"]
CLASSES = ["Warrior", "Mage", "Hunter", "Priest"]
ZONES = ["Orgrimmar", "Durotar", "The Barrens", "Undercity", "Nagrand", None]


def make_raw(n_players=60, n_weeks=40, seed=42):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2006-01-02")  # a Monday
    outage = set(pd.date_range("2006-06-05", "2006-06-08"))
    rows = []

    def add(pid, ts, guild, level, race, cls, zone):
        if ts.normalize() not in outage:
            rows.append((pid, guild, level, race, cls, zone, ts))

    for day in range(n_weeks * 7):
        for k in range(75):
            add(1, start + pd.Timedelta(days=day, minutes=10 * k), 7, 60, "Orc", "Warrior", "Orgrimmar")

    for pid in range(2, n_players + 2):
        race, cls = RACES[rng.integers(len(RACES))], CLASSES[rng.integers(len(CLASSES))]
        first = int(rng.integers(0, n_weeks - 8))
        last = int(rng.integers(first + 1, n_weeks + 1))
        level = int(rng.integers(1, 40))
        guild = None if rng.random() < 0.4 else int(rng.integers(1, 5))
        for week in range(first, last):
            if rng.random() < 0.3:  # a week off
                continue
            if rng.random() < 0.1:
                guild = None if rng.random() < 0.3 else int(rng.integers(1, 5))
            for _ in range(int(rng.integers(1, 4))):
                t = start + pd.Timedelta(weeks=week, days=int(rng.integers(7)), minutes=int(rng.integers(0, 1380)))
                for k in range(int(rng.integers(1, 7))):
                    level = min(60, level + int(rng.random() < 0.08))
                    step = pd.Timedelta(minutes=10 * k, seconds=int(rng.integers(30)))
                    add(pid, t + step, guild, level, race, cls, ZONES[rng.integers(len(ZONES))])

    df = pd.DataFrame(rows, columns=["player_id", "guild", "level", "race", "class", "where", "datetime"])
    df = df.drop_duplicates(["player_id", "datetime"])
    df["guild"] = df.guild.astype("float")
    return df


if __name__ == "__main__":
    make_raw().to_parquet(sys.argv[1], index=False)
