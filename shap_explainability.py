"""SHAP explainability for the best ML model (Day 8).

Tree models (RF / XGBoost) use ``shap.TreeExplainer``; the neural network uses the model-agnostic
permutation explainer. The "best" model is the one with the lowest held-out-bond RMSE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from . import config as C
from .ml_models import FEATURES, MLSuite
from .plotstyle import plt, save


def best_model_key(results: pd.DataFrame) -> str:
    r = results[results["key"] != "ensemble"].sort_values("test_RMSE")
    return str(r.iloc[0]["key"])


def shap_values_for(suite: MLSuite, key: str, X: pd.DataFrame, background: pd.DataFrame):
    if key in ("rf", "xgb"):
        model = suite.rf if key == "rf" else suite.xgb
        ex = shap.TreeExplainer(model)
        sv = ex.shap_values(X[FEATURES].values, check_additivity=False)
        return np.asarray(sv), ex.expected_value
    f = lambda a: suite.predict(pd.DataFrame(a, columns=FEATURES), key)
    ex = shap.Explainer(f, background[FEATURES].values, algorithm="permutation", seed=C.SEED)
    e = ex(X[FEATURES].values, max_evals=2 * len(FEATURES) + 1)
    return e.values, float(np.mean(e.base_values))


def run(suite: MLSuite, results: pd.DataFrame, test: pd.DataFrame, chart_dir, n_explain: int = 600, extra_key: str | None = "xgb") -> dict:
    rng = np.random.default_rng(C.SEED)
    sample = test.iloc[rng.choice(len(test), size=min(n_explain, len(test)), replace=False)].reset_index(drop=True)
    bg = test.iloc[rng.choice(len(test), size=100, replace=False)]
    out = {}
    keys = [best_model_key(results)]
    if extra_key and extra_key not in keys:
        keys.append(extra_key)
    for key in keys:
        sv, base = shap_values_for(suite, key, sample, bg)
        imp = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(sv).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
        imp["share_%"] = imp["mean_abs_shap"] / imp["mean_abs_shap"].sum() * 100
        out[key] = {"importance": imp, "base_value": float(np.ravel(base)[0])}
        Xs = sample[FEATURES]
        shap.summary_plot(sv, Xs, show=False, plot_size=(8, 4.2)); plt.title(f"SHAP summary - {key}"); save(plt.gcf(), chart_dir / f"shap_summary_{key}.png")
        shap.summary_plot(sv, Xs, plot_type="bar", show=False, plot_size=(7, 3.6)); save(plt.gcf(), chart_dir / f"shap_bar_{key}.png")
        for feat in ("yield_rate", "maturity"):
            shap.dependence_plot(feat, sv, Xs, show=False, interaction_index=None); fig = plt.gcf(); fig.set_size_inches(6, 4); plt.title(f"SHAP dependence - {feat} ({key})")
            save(fig, chart_dir / f"shap_dependence_{feat}_{key}.png")
    out["best_key"] = keys[0]
    return out
