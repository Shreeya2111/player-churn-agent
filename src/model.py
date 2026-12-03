# the two models, how to score with a saved one, and the per-feature contributions (SHAP)
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from helpers import CAT_COLS, CAT_LEVELS, FEATURES, MODEL_DIR, NUM_COLS, SEED

# skewed counts get log1p in the logistic regression
LOG_COLS = ["n_sessions", "minutes", "longest_gap_hours", "minutes_4w", "tenure_days", "levels_gained",
            "levels_gained_4w", "guild_size", "guild_changes_4w", "n_zones"]
LGB_FIXED = dict(subsample=0.8, subsample_freq=1, random_state=SEED, deterministic=True,
                 force_row_wise=True, n_jobs=8, verbose=-1)


def make_X(df):
    X = df[FEATURES].copy()
    X[NUM_COLS] = X[NUM_COLS].astype(float)
    for c in CAT_COLS:
        X[c] = pd.Categorical(X[c], categories=CAT_LEVELS[c])
    return X


def make_lr(C=1.0, class_weight=None):
    impute = lambda: SimpleImputer(strategy="median", add_indicator=True)
    prep = ColumnTransformer([
        ("log", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("imp", impute()), ("scale", StandardScaler())]), LOG_COLS),
        ("num", Pipeline([("imp", impute()), ("scale", StandardScaler())]),
         [c for c in NUM_COLS if c not in LOG_COLS]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
    return Pipeline([("prep", prep), ("lr", LogisticRegression(C=C, class_weight=class_weight, max_iter=2000))])


def fit(name, params, df, sample_weight=None):
    X, y = make_X(df), df.churn.values
    if name == "lightgbm":
        est = lgb.LGBMClassifier(**params, **LGB_FIXED).fit(X, y, sample_weight=sample_weight)
        return {"name": name, "est": est, "params": params}
    est = make_lr(**params).fit(X, y, lr__sample_weight=sample_weight)
    mean_z = est.named_steps["prep"].transform(X).mean(axis=0)  # needed for the contributions
    return {"name": name, "est": est, "params": params, "mean_z": mean_z}


def log_odds(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def fit_sigmoid(p, y):
    # sigmoid (Platt) calibration: a logistic regression with one input, the log-odds of the score.
    # returns (slope, intercept). C is huge so that there is practically no penalty
    lr = LogisticRegression(C=1e10, max_iter=1000).fit(log_odds(p).reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def calibrate(p, calibrator):
    a, b = calibrator
    return 1 / (1 + np.exp(-(a * log_odds(p) + b)))


def predict_raw(bundle, df):
    return bundle["est"].predict_proba(make_X(df))[:, 1]


def predict_risk(bundle, df):
    # calibrated if the bundle has a calibrator
    p = predict_raw(bundle, df)
    return calibrate(p, bundle["calibrator"]) if "calibrator" in bundle else p


def contributions(bundle, df):
    # SHAP values in log-odds, one column per original feature.
    # LightGBM has TreeSHAP built in (pred_contrib). for the linear model the SHAP value of a
    # column is coefficient * (value - training mean), summed over the columns of one feature
    X = make_X(df)
    # calibration multiplies the log-odds by the slope, so the contributions are scaled the same way
    slope = bundle["calibrator"][0] if "calibrator" in bundle else 1.0
    if bundle["name"] == "lightgbm":
        values = bundle["est"].predict_proba(X, pred_contrib=True)[:, :-1]
        return pd.DataFrame(slope * values, columns=FEATURES, index=df.index)
    prep, lr = bundle["est"].named_steps["prep"], bundle["est"].named_steps["lr"]
    values = (prep.transform(X) - bundle["mean_z"]) * lr.coef_[0]
    out = pd.DataFrame(0.0, columns=FEATURES, index=df.index)
    for i, name in enumerate(prep.get_feature_names_out()):
        short = name.split("__", 1)[1].replace("missingindicator_", "")
        feature = next(f for f in sorted(FEATURES, key=len, reverse=True) if short == f or short.startswith(f + "_"))
        out[feature] += slope * values[:, i]
    return out


def save(bundle, info, folder=MODEL_DIR):
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, folder / "model.joblib")
    (folder / "model_info.json").write_text(json.dumps(info, indent=1))


def load(folder=MODEL_DIR):
    bundle = joblib.load(folder / "model.joblib")
    info = json.loads((folder / "model_info.json").read_text())
    return bundle, info
