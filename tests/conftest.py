import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "src"))
sys.path.append(str(HERE))


@pytest.fixture(scope="session")
def synthetic_app(tmp_path_factory):
    # made up data, a tiny model and the agent database, so tools can be tested without the real files
    import duckdb

    import model as M
    from make_data import build
    from make_fixture import make_raw
    from score import score

    folder = tmp_path_factory.mktemp("app")
    make_raw().to_parquet(folder / "raw.parquet", index=False)
    build(folder / "raw.parquet", folder / "churn.duckdb").close()
    with duckdb.connect(str(folder / "churn.duckdb"), read_only=True) as con:
        train = con.execute("SELECT * FROM features WHERE use_28").df()
    bundle = M.fit("lightgbm", dict(n_estimators=20, num_leaves=7, min_child_samples=5), train)
    bundle["calibrator"] = (1.0, 0.0)
    info = {"version": "test", "model": "lightgbm", "threshold": 0.3, "label": "not seen in the 28 days after the snapshot week",
            "train_weeks": ["2006-01-30", "2006-06-26"], "test_weeks": ["2006-08-07", "2006-09-04"], "test_base_rate": 0.2}
    M.save(bundle, info, folder / "models")
    score(folder / "churn.duckdb", folder, folder / "models")
    return folder


@pytest.fixture
def app(synthetic_app, monkeypatch, tmp_path):
    monkeypatch.setenv("CHURN_DATA_DIR", str(synthetic_app))
    monkeypatch.setenv("CHURN_MODEL_DIR", str(synthetic_app / "models"))
    monkeypatch.setenv("CHURN_LOG_DIR", str(tmp_path))
    return synthetic_app
