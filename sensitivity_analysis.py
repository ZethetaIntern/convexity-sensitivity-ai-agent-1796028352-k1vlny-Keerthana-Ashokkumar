"""ML vs analytical sensitivity analysis (Day 9).

For 51 parallel yield perturbations (-200bp ... +200bp in 8bp steps) we compare, for the
reference bonds and the whole portfolio, the % price change predicted by
(a) each ML model, (b) duration + convexity, and (c) exact repricing (the truth).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .bond_pricing import bond_price, convexity, modified_duration
from .ml_models import FEATURES, MLSuite, features_for
from .plotstyle import PALETTE, plt, save

SHOCKS = np.linspace(-200, 200, 51)          # 8bp steps
MODELS = ["rf", "xgb", "nn", "nn_tuned", "ensemble"]
LABELS = {"rf": "Random Forest", "xgb": "XGBoost", "nn": "NN (spec)", "nn_tuned": "NN (tuned)", "ensemble": "Ensemble"}

REFERENCE_BONDS = {
    "7.26% GOI 2033 (9y, YTM 7.35%)": (0.0726, 9.0, 0.0735),
    "AAA corp 8.5% 3y (YTM 8.2%)": (0.085, 3.0, 0.082),
    "6.10% GOI 2054 (30y, YTM 7.20%)": (0.061, 30.0, 0.072),
}


def _frame(c, years, y_levels):
    return pd.DataFrame([features_for(c, years, y) for y in y_levels],
                        columns=["coupon_rate", "maturity", "yield_rate", "duration", "convexity"]).assign(
        coupon_rate=c, maturity=years)


def bond_sensitivity(suite: MLSuite, coupon: float, years: float, y0: float) -> pd.DataFrame:
    ys = np.maximum(y0 + SHOCKS / 1e4, 0.005)
    X = _frame(coupon, years, np.r_[y0, ys])
    base_row, shocked = X.iloc[[0]], X.iloc[1:]
    p0 = bond_price(100, coupon, y0, years)
    D, Cv = modified_duration(100, coupon, y0, years), convexity(100, coupon, y0, years)
    dy = SHOCKS / 1e4
    out = pd.DataFrame({"shock_bps": SHOCKS,
                        "true_pct": [(bond_price(100, coupon, y, years) / p0 - 1) * 100 for y in ys],
                        "dur_only_pct": -D * dy * 100, "dur_conv_pct": (-D * dy + 0.5 * Cv * dy ** 2) * 100})
    for m in MODELS:
        out[f"{m}_pct"] = (suite.predict(shocked, m) / suite.predict(base_row, m)[0] - 1) * 100
    return out


def portfolio_sensitivity(suite: MLSuite, pf: pd.DataFrame) -> pd.DataFrame:
    """MV-weighted portfolio % P&L for each shock (ML bond-by-bond, then aggregated)."""
    from .portfolio_analytics import full_reprice_parallel, portfolio_metrics
    w = (pf["MarketValue_INR"] / pf["MarketValue_INR"].sum()).values
    pm = portfolio_metrics(pf, "calc")
    rows = {s: [] for s in MODELS}
    base = pd.DataFrame([features_for(b.CouponRate, b.YearsToMaturity, b.YieldToMaturity) for b in pf.itertuples(index=False)], columns=FEATURES)
    base_pred = {m: suite.predict(base, m) for m in MODELS}
    for s in SHOCKS:
        X = pd.DataFrame([features_for(b.CouponRate, b.YearsToMaturity, max(b.YieldToMaturity + s / 1e4, 0.005)) for b in pf.itertuples(index=False)], columns=FEATURES)
        for m in MODELS:
            rows[m].append(float(w @ (suite.predict(X, m) / base_pred[m] - 1)) * 100)
    dy = SHOCKS / 1e4
    out = pd.DataFrame({"shock_bps": SHOCKS,
                        "true_pct": [full_reprice_parallel(pf, s) / pm["total_mv_inr"] * 100 for s in SHOCKS],
                        "dur_only_pct": -pm["mod_duration"] * dy * 100,
                        "dur_conv_pct": (-pm["mod_duration"] * dy + 0.5 * pm["convexity"] * dy ** 2) * 100})
    for m in MODELS:
        out[f"{m}_pct"] = rows[m]
    return out


def error_summary(df: pd.DataFrame) -> pd.DataFrame:
    """RMSE (percentage points of price change) vs truth by shock band."""
    bands = {"|dy| <= 50bp": 50, "50 < |dy| <= 100bp": 100, "100 < |dy| <= 200bp": 200}
    rows = []
    lo = -1
    for name, hi in bands.items():
        m = (df["shock_bps"].abs() > lo) & (df["shock_bps"].abs() <= hi); lo = hi
        r = {"band": name, "n": int(m.sum())}
        for c in ["dur_only", "dur_conv"] + MODELS:
            r[LABELS.get(c, "Duration only" if c == "dur_only" else "Duration + convexity")] = float(np.sqrt(np.mean((df.loc[m, f"{c}_pct"] - df.loc[m, "true_pct"]) ** 2)))
        rows.append(r)
    m = df["shock_bps"].abs() > 0
    r = {"band": "all shocks", "n": int(m.sum())}
    for c in ["dur_only", "dur_conv"] + MODELS:
        r[LABELS.get(c, "Duration only" if c == "dur_only" else "Duration + convexity")] = float(np.sqrt(np.mean((df.loc[m, f"{c}_pct"] - df.loc[m, "true_pct"]) ** 2)))
    rows.append(r)
    return pd.DataFrame(rows)


def crossover(df: pd.DataFrame, model: str = "ensemble") -> float | None:
    """Smallest |shock| from which the ML model's error is below the D+C error for ALL larger shocks (else None)."""
    d = df.copy(); d["a"] = d["shock_bps"].abs()
    d["ml_err"] = (d[f"{model}_pct"] - d["true_pct"]).abs(); d["dc_err"] = (d["dur_conv_pct"] - d["true_pct"]).abs()
    g = d.groupby("a")[["ml_err", "dc_err"]].mean().sort_index()
    better = (g["ml_err"] < g["dc_err"]).values
    for i in range(len(g)):
        if better[i:].all():
            return float(g.index[i])
    return None


def chart_ml_vs_analytical(df: pd.DataFrame, path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    ax.plot(df["shock_bps"], df["true_pct"], color="k", lw=2.4, label="full repricing (truth)")
    ax.plot(df["shock_bps"], df["dur_only_pct"], color=PALETTE["red"], ls="--", label="duration only")
    ax.plot(df["shock_bps"], df["dur_conv_pct"], color=PALETTE["teal"], ls="-.", label="duration + convexity")
    for m, col in zip(("rf", "xgb", "nn_tuned"), (PALETTE["navy"], PALETTE["amber"], PALETTE["purple"])):
        ax.plot(df["shock_bps"], df[f"{m}_pct"], color=col, lw=1, alpha=0.9, label=LABELS[m])
    ax.set_xlabel("parallel yield shock (bp)"); ax.set_ylabel("price change (%)"); ax.set_title(title); ax.legend(fontsize=7)
    ax = axes[1]
    ax.plot(df["shock_bps"], df["dur_only_pct"] - df["true_pct"], color=PALETTE["red"], ls="--", label="duration only")
    ax.plot(df["shock_bps"], df["dur_conv_pct"] - df["true_pct"], color=PALETTE["teal"], ls="-.", label="duration + convexity")
    for m, col in zip(("rf", "xgb", "nn_tuned", "ensemble"), (PALETTE["navy"], PALETTE["amber"], PALETTE["purple"], PALETTE["green"])):
        ax.plot(df["shock_bps"], df[f"{m}_pct"] - df["true_pct"], color=col, lw=1, label=LABELS[m])
    ax.axhline(0, color="k", lw=0.6); ax.set_xlabel("parallel yield shock (bp)"); ax.set_ylabel("error vs truth (pp)"); ax.set_title("Where do the methods diverge?"); ax.legend(fontsize=7)
    save(fig, path)
