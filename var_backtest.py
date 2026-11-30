"""VaR back-testing: Kupiec proportion-of-failures test and the Basel traffic-light zones.

Two complementary tests are provided (and clearly labelled in the report):

A. **Historical (real data, low power):** the supplied history has only 22 curve-to-curve changes.
   Each change is applied to today's portfolio (full repricing) and compared with the model VaR
   scaled to the elapsed time ``sqrt(days/365)``.
B. **Simulated (high power, synthetic):** 1,500 business days of fat-tailed, volatility-clustered
   yield changes; rolling 250-day Historical-Simulation VaR and EWMA-parametric VaR are
   back-tested, including the Basel zone for 99% VaR over the last 250 days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from . import data_loader as D
from .key_rate_duration import NODES
from .monte_carlo import BondRiskMC, _CashflowPanel
from .plotstyle import PALETTE, plt, save


def kupiec_pof(breaches: int, n: int, conf: float) -> dict:
    """Kupiec (1995) POF likelihood-ratio test, H0: breach probability = 1 - conf."""
    p = 1.0 - conf
    x = breaches
    if n == 0:
        return {"breaches": x, "n": n, "expected": np.nan, "LR": np.nan, "p_value": np.nan, "reject_H0_5pct": False}
    pi = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = 0.0 if x in (0, n) else (n - x) * np.log(1 - pi) + x * np.log(pi)
    if x == 0:
        ll1 = n * np.log(1.0)
    lr = -2.0 * (ll0 - ll1)
    pv = 1.0 - stats.chi2.cdf(lr, 1)
    return {"breaches": x, "n": n, "expected": n * p, "breach_rate": pi, "LR": float(lr), "p_value": float(pv), "reject_H0_5pct": bool(pv < 0.05)}


def basel_zone(breaches_99_over_250: int) -> str:
    return "Green" if breaches_99_over_250 <= 4 else ("Yellow" if breaches_99_over_250 <= 9 else "Red")


# ------------------------------------------------------------------------------ A. historical
def historical_backtest(pf: pd.DataFrame, mc3: BondRiskMC) -> tuple[pd.DataFrame, pd.DataFrame]:
    wide = D.yield_curve_wide()
    dates = wide.index
    panel = _CashflowPanel(pf)
    mv = pf["MarketValue_INR"].values.astype(float)
    tenors = wide.columns.values.astype(float)
    node_chg = np.vstack([np.interp(NODES, tenors, wide.iloc[i + 1].values - wide.iloc[i].values) for i in range(len(wide) - 1)])
    pnl = panel.pnl_matrix(node_chg, mv).sum(axis=1)
    days = np.array([(dates[i + 1] - dates[i]).days for i in range(len(dates) - 1)])
    var95_ann, var99_ann = mc3.parametric_var(.95), mc3.parametric_var(.99)
    frame = pd.DataFrame({"from": dates[:-1], "to": dates[1:], "days": days, "pnl": pnl,
                          "VaR95": -var95_ann * np.sqrt(days / 365), "VaR99": -var99_ann * np.sqrt(days / 365)})
    frame["breach95"] = frame["pnl"] < frame["VaR95"]; frame["breach99"] = frame["pnl"] < frame["VaR99"]
    tests = pd.DataFrame([{"confidence": c, **kupiec_pof(int(frame[f"breach{int(c*100)}"].sum()), len(frame), c)} for c in (.95, .99)])
    return frame, tests


# ------------------------------------------------------------------------------ B. simulated
def simulate_daily_yield_changes(n_days: int = 1500, seed: int = C.SEED, base_vol: float = 0.0006) -> np.ndarray:
    """Student-t(5) innovations with GARCH(1,1)-style clustering; daily parallel yield change (decimal)."""
    rng = np.random.default_rng(seed)
    omega, alpha, beta = base_vol ** 2 * 0.05, 0.08, 0.87
    var = base_vol ** 2; out = np.empty(n_days)
    for t in range(n_days):
        z = rng.standard_t(5) / np.sqrt(5 / 3)
        out[t] = np.sqrt(var) * z
        var = omega + alpha * out[t] ** 2 + beta * var
    return out


def simulated_backtest(port_dur: float, port_conv: float, mv: float, n_days: int = 1500, window: int = 250, seed: int = C.SEED):
    dy = simulate_daily_yield_changes(n_days, seed)
    pnl = -port_dur * dy * mv + 0.5 * port_conv * dy ** 2 * mv
    recs = []
    lam = 0.94; ew_var = np.var(dy[:window])
    for t in range(window, n_days):
        hist = pnl[t - window:t]
        hs95, hs99 = np.percentile(hist, 5), np.percentile(hist, 1)
        ew_var = lam * ew_var + (1 - lam) * dy[t - 1] ** 2
        sd = port_dur * mv * np.sqrt(ew_var)
        recs.append((t, pnl[t], hs95, hs99, -stats.norm.ppf(.95) * sd, -stats.norm.ppf(.99) * sd))
    f = pd.DataFrame(recs, columns=["t", "pnl", "HS_VaR95", "HS_VaR99", "EWMA_VaR95", "EWMA_VaR99"])
    rows = []
    for model, pre in (("Historical simulation (250d)", "HS"), ("EWMA parametric (lambda 0.94)", "EWMA")):
        for c in (.95, .99):
            b = int((f["pnl"] < f[f"{pre}_VaR{int(c*100)}"]).sum())
            k = kupiec_pof(b, len(f), c)
            last = f.tail(250); b250 = int((last["pnl"] < last[f"{pre}_VaR99"]).sum())
            rows.append({"model": model, "confidence": c, **k, "basel_zone_99_last250": basel_zone(b250) if c == .99 else "", "breaches_last250_99": b250 if c == .99 else np.nan})
    return f, pd.DataFrame(rows)


def chart_backtest(f: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(f["t"], f["pnl"] / 1e3, color=PALETTE["grey"], lw=0.6, label="daily P&L")
    ax.plot(f["t"], f["HS_VaR99"] / 1e3, color=PALETTE["red"], lw=1.2, label="HS VaR 99%")
    ax.plot(f["t"], f["EWMA_VaR99"] / 1e3, color=PALETTE["navy"], lw=1.2, label="EWMA VaR 99%")
    b = f["pnl"] < f["EWMA_VaR99"]
    ax.scatter(f.loc[b, "t"], f.loc[b, "pnl"] / 1e3, color=PALETTE["amber"], s=14, zorder=3, label="EWMA 99% breach")
    ax.set_xlabel("business day"); ax.set_ylabel("P&L (INR '000)"); ax.set_title("Back-test on simulated fat-tailed history (synthetic)"); ax.legend(ncol=4, fontsize=8)
    save(fig, path)
