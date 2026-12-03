# runs the sql files on the raw parquet file and saves everything to data/processed/churn.duckdb
# usage: python src/make_data.py
from pathlib import Path

import duckdb

from helpers import DB_FILE, RAW_FILE, SQL_DIR

SQL_FILES = [
    "clean.sql",
    "coverage.sql",
    "player_weeks.sql",
    "session_build.sql",
    "history.sql",
    "features.sql",
]


def connect(raw_file, db_file=":memory:"):
    con = duckdb.connect(str(db_file))
    # a view, so the raw file is only read when a query needs it
    con.execute(f"CREATE OR REPLACE TEMP VIEW raw AS SELECT * FROM read_parquet('{Path(raw_file).as_posix()}')")
    return con


def run_sql(con, files=SQL_FILES):
    for f in files:
        con.execute((SQL_DIR / f).read_text())


def build(raw_file=RAW_FILE, db_file=DB_FILE):
    db_file = Path(db_file)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    db_file.unlink(missing_ok=True)
    con = connect(raw_file, db_file)
    run_sql(con)
    return con


if __name__ == "__main__":
    con = build()
    for t in ["obs", "daily_coverage", "gaps", "player_weeks_all", "features"]:
        print(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
    con.close()
