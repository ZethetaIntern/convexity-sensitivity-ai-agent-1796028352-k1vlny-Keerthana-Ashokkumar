"""ML bond-price models (Day 8): Random Forest, XGBoost, Neural Network.

Design (no leakage):
* A synthetic universe of N bonds (random coupon / maturity / yield) is generated; every bond is
  repriced exactly (dirty price per 100 face) at several yield levels. Rows of one bond are never
  split across train / validation / test (GroupShuffleSplit on BondID) - the brief flags random
  row-level splits as an automatic disqualifier.
* The real 300-bond portfolio is a completely separate *external hold-out* - never used in fitting.
* Features (brief): coupon_rate, maturity, yield_rate, duration, convexity ; target: price.
* Scaler is fitted on the training rows only.
"""
from __future__ import annotations

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from . import config as C
from .bond_pricing import bond_price, convexity, modified_duration
from .plotstyle import PALETTE, plt, save

FEATURES = ["coupon_rate", "maturity", "yield_rate", "duration", "convexity"]
SHOCKS_BPS = (-200, -100, -50, 0, 50, 100, 200)


def features_for(coupon, years, y) -> list:
    return [coupon, years, y, modified_duration(100, coupon, y, years), convexity(100, coupon, y, years)]


def build_universe(n_bonds: int = 4000, seed: int = C.SEED, shocks_bps=SHOCKS_BPS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    coupon = rng.uniform(0.005, 0.125, n_bonds)
    years = np.exp(rng.uniform(np.log(0.75), np.log(38), n_bonds))     # more short/medium bonds, like the book
    y0 = rng.uniform(0.012, 0.12, n_bonds)
    rows = []
    for i in range(n_bonds):
        for s in shocks_bps:
            y = max(y0[i] + s / 1e4, 0.005)
            rows.append([i, coupon[i], years[i], y, s, *features_for(coupon[i], years[i], y)[3:], bond_price(100, coupon[i], y, years[i])])
    return pd.DataFrame(rows, columns=["BondID", "coupon_rate", "maturity", "yield_rate", "shock_bps", "duration", "convexity", "price"])


def portfolio_holdout(pf: pd.DataFrame, shocks_bps=SHOCKS_BPS) -> pd.DataFrame:
    rows = []
    for b in pf.itertuples(index=False):
        for s in shocks_bps:
            y = max(b.YieldToMaturity + s / 1e4, 0.005)
            rows.append([b.BondID, b.CouponRate, b.YearsToMaturity, y, s, *features_for(b.CouponRate, b.YearsToMaturity, y)[3:],
                         bond_price(100, b.CouponRate, y, b.YearsToMaturity)])
    return pd.DataFrame(rows, columns=["BondID", "coupon_rate", "maturity", "yield_rate", "shock_bps", "duration", "convexity", "price"])


def split_by_bond(df: pd.DataFrame, seed: int = C.SEED):
    """80/20 split by bond, plus a validation fold carved out of the training bonds (for early stopping / ensemble weights)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, te_idx = next(gss.split(df, groups=df["BondID"]))
    train, test = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    a, v = next(gss2.split(train, groups=train["BondID"]))
    assert set(train.iloc[a]["BondID"]).isdisjoint(train.iloc[v]["BondID"]) and set(train["BondID"]).isdisjoint(test["BondID"])
    return train, test, a, v


def metrics(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))), "MAE": float(mean_absolute_error(y, p)), "R2": float(r2_score(y, p)),
            "MAPE": float(np.mean(np.abs((y - p) / y)) * 100)}


def build_nn(n_features: int, dropout: float = 0.2):
    """128-64-32-1 network. dropout=0.2 is the brief's specification; dropout=0 is the tuned variant."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(C.SEED)
    m = tf.keras.Sequential([
        tf.keras.layers.Input((n_features,)),
        tf.keras.layers.Dense(128, activation="relu"), tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(64, activation="relu"), tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1)])
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    return m


class MLSuite:
    """Holds the three fitted models + scaler and gives a common ``predict`` interface."""

    def __init__(self):
        self.scaler = StandardScaler(); self.rf = None; self.xgb = None; self.nn = None; self.nn_tuned = None; self.y_mu = 0.0; self.y_sd = 1.0
        self.weights = {"rf": 1 / 4, "xgb": 1 / 4, "nn": 1 / 4, "nn_tuned": 1 / 4}

    def predict(self, X: pd.DataFrame, which: str) -> np.ndarray:
        if which == "rf":
            return self.rf.predict(X[FEATURES].values)
        if which == "xgb":
            return self.xgb.predict(X[FEATURES].values)
        if which == "nn":
            return self.nn.predict(self.scaler.transform(X[FEATURES].values), verbose=0).ravel() * self.y_sd + self.y_mu
        if which == "nn_tuned":
            return self.nn_tuned.predict(self.scaler.transform(X[FEATURES].values), verbose=0).ravel() * self.y_sd + self.y_mu
        if which == "ensemble":
            return sum(self.weights[k] * self.predict(X, k) for k in ("rf", "xgb", "nn", "nn_tuned"))
        raise ValueError(which)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler, folder / "scaler.joblib"); joblib.dump(self.rf, folder / "rf.joblib", compress=3)
        self.xgb.save_model(folder / "xgb.json"); self.nn.save(folder / "nn.keras"); self.nn_tuned.save(folder / "nn_tuned.keras")
        (folder / "ensemble_weights.json").write_text(json.dumps({**self.weights, "_y_mu": self.y_mu, "_y_sd": self.y_sd}))

    @classmethod
    def load(cls, folder: Path) -> "MLSuite":
        import tensorflow as tf
        s = cls(); s.scaler = joblib.load(folder / "scaler.joblib"); s.rf = joblib.load(folder / "rf.joblib")
        s.xgb = XGBRegressor(); s.xgb.load_model(folder / "xgb.json"); s.nn = tf.keras.models.load_model(folder / "nn.keras"); s.nn_tuned = tf.keras.models.load_model(folder / "nn_tuned.keras")
        w = json.loads((folder / "ensemble_weights.json").read_text()); s.y_mu, s.y_sd = w.pop("_y_mu"), w.pop("_y_sd"); s.weights = w
        return s


def train_all(pf: pd.DataFrame, n_bonds: int = 4000, seed: int = C.SEED, verbose: bool = True) -> dict:
    uni = build_universe(n_bonds, seed)
    train, test, ia, iv = split_by_bond(uni, seed)
    ext = portfolio_holdout(pf)
    suite = MLSuite()
    Xtr, ytr = train[FEATURES], train["price"].values
    suite.scaler.fit(Xtr.values)                                   # train rows only

    suite.rf = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1).fit(Xtr.values, ytr)
    suite.xgb = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                             random_state=seed, early_stopping_rounds=10, n_jobs=2)
    suite.xgb.fit(Xtr.iloc[ia].values, ytr[ia], eval_set=[(Xtr.iloc[iv].values, ytr[iv])], verbose=False)

    import tensorflow as tf
    suite.y_mu, suite.y_sd = float(ytr.mean()), float(ytr.std())
    suite.nn = build_nn(len(FEATURES))
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    hist = suite.nn.fit(suite.scaler.transform(Xtr.iloc[ia].values), (ytr[ia] - suite.y_mu) / suite.y_sd,
                        validation_data=(suite.scaler.transform(Xtr.iloc[iv].values), (ytr[iv] - suite.y_mu) / suite.y_sd),
                        epochs=300, batch_size=128, callbacks=[es], verbose=0)

    suite.nn_tuned = build_nn(len(FEATURES), dropout=0.0)
    cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
           tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-5)]
    hist2 = suite.nn_tuned.fit(suite.scaler.transform(Xtr.iloc[ia].values), (ytr[ia] - suite.y_mu) / suite.y_sd,
                               validation_data=(suite.scaler.transform(Xtr.iloc[iv].values), (ytr[iv] - suite.y_mu) / suite.y_sd),
                               epochs=300, batch_size=128, callbacks=cbs, verbose=0)

    # ensemble weights from validation RMSE (inverse-MSE) - test set untouched
    val = train.iloc[iv]
    inv = {k: 1.0 / metrics(val["price"], suite.predict(val, k))["RMSE"] ** 2 for k in ("rf", "xgb", "nn", "nn_tuned")}
    suite.weights = {k: v / sum(inv.values()) for k, v in inv.items()}

    rows = []
    for name in ("rf", "xgb", "nn", "nn_tuned", "ensemble"):
        m_test = metrics(test["price"], suite.predict(test, name)); m_ext = metrics(ext["price"], suite.predict(ext, name))
        rows.append({"model": {"rf": "Random Forest (100 trees)", "xgb": "XGBoost (200 rounds, depth 4)", "nn": "Neural Net 128-64-32 (brief spec, dropout 0.2)", "nn_tuned": "Neural Net 128-64-32 (tuned, no dropout)", "ensemble": "Weighted ensemble"}[name],
                     "key": name, "test_RMSE": m_test["RMSE"], "test_MAE": m_test["MAE"], "test_R2": m_test["R2"], "test_MAPE_%": m_test["MAPE"],
                     "portfolio_holdout_RMSE": m_ext["RMSE"], "portfolio_holdout_MAE": m_ext["MAE"], "portfolio_holdout_R2": m_ext["R2"], "portfolio_holdout_MAPE_%": m_ext["MAPE"]})
    res = pd.DataFrame(rows)

    # 5-fold grouped cross-validation for the two sklearn-compatible models (robustness)
    gkf = GroupKFold(n_splits=5)
    cv = {}
    for name, est in (("rf", RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1)),
                      ("xgb", XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=2))):
        sc = cross_val_score(est, uni[FEATURES].values, uni["price"].values, groups=uni["BondID"], cv=gkf, scoring="neg_root_mean_squared_error")
        cv[name] = (-sc.mean(), sc.std())
    res["cv5_RMSE_mean"] = res["key"].map(lambda k: cv.get(k, (np.nan, np.nan))[0]); res["cv5_RMSE_std"] = res["key"].map(lambda k: cv.get(k, (np.nan, np.nan))[1])
    res["n_train_rows"] = len(train); res["n_test_rows"] = len(test); res["n_train_bonds"] = train["BondID"].nunique(); res["n_test_bonds"] = test["BondID"].nunique()
    res["nn_epochs_run"] = res["key"].map({"nn": len(hist.history["loss"]), "nn_tuned": len(hist2.history["loss"])})
    return {"suite": suite, "results": res, "train": train, "test": test, "val": val, "external": ext, "history": hist.history, "history_tuned": hist2.history, "universe": uni}


def feature_importance(suite: MLSuite) -> pd.DataFrame:
    return pd.DataFrame({"feature": FEATURES, "RandomForest": suite.rf.feature_importances_, "XGBoost": suite.xgb.feature_importances_})


def chart_importance(imp: pd.DataFrame, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, color in zip(axes, ("RandomForest", "XGBoost"), (PALETTE["navy"], PALETTE["teal"])):
        d = imp.sort_values(col); ax.barh(d["feature"], d[col], color=color); ax.set_title(f"{col} feature importance")
    save(fig, path)


def chart_model_compare(res: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.4)); x = np.arange(len(res)); w = 0.38
    b1 = ax.bar(x - w / 2, res["test_RMSE"], w, color=PALETTE["navy"], label="held-out bonds (20%)")
    b2 = ax.bar(x + w / 2, res["portfolio_holdout_RMSE"], w, color=PALETTE["amber"], label="actual 300-bond portfolio")
    ax.bar_label(b1, fmt="%.2f", fontsize=8); ax.bar_label(b2, fmt="%.2f", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(["RF", "XGBoost", "NN\n(spec)", "NN\n(tuned)", "Ensemble"], fontsize=8); ax.set_ylabel("RMSE (price points per 100 face)")
    ax.axhline(0.5, color=PALETTE["red"], ls="--", lw=1); ax.text(4.4, 0.52, "game target 0.50", color=PALETTE["red"], fontsize=8, ha="right")
    ax.set_title("Bond price prediction error by model"); ax.legend()
    save(fig, path)


def chart_nn_history(h: dict, path, h2: dict | None = None) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4)); ax.plot(h["loss"], label="spec: train", color=PALETTE["navy"]); ax.plot(h["val_loss"], label="spec: validation", color=PALETTE["red"])
    if h2 is not None:
        ax.plot(h2["loss"], label="tuned: train", color=PALETTE["teal"]); ax.plot(h2["val_loss"], label="tuned: validation", color=PALETTE["amber"])
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("MSE (log)"); ax.set_title("Neural network training curve"); ax.legend()
    save(fig, path)
