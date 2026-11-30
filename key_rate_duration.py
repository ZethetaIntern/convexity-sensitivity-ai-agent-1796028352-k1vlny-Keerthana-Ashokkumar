"""Key Rate Duration (Day 4) - exact bump-and-reprice on 10 tenor nodes.

Method: a 1bp *triangular* shock is applied at node i (piece-wise linear weight, 1 at the node and
0 at neighbouring nodes, flat beyond the first/last node) to the discount rate of every cash
flow, so the weights of all nodes sum to 1 at every maturity. Hence sum_i KRD_i == modified
duration (to first order), which is the check required by the brief (within 1%).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .bond_pricing import cash_flows
from .plotstyle import PALETTE, plt, save

NODES = np.array(C.KRD_TENORS, dtype=float)


def node_weights(t_years: np.ndarray) -> np.ndarray:
    """Triangular weights, shape (len(t), n_nodes); rows sum to 1."""
    t = np.atleast_1d(np.asarray(t_years, dtype=float))
    eye = np.eye(len(NODES))
    return np.column_stack([np.interp(t, NODES, eye[i]) for i in range(len(NODES))])


def shifts_from_nodes(t_years: np.ndarray, node_shifts: np.ndarray) -> np.ndarray:
    """Interpolate node shifts (decimal) to arbitrary maturities (flat extrapolation)."""
    return np.interp(t_years, NODES, node_shifts)


def _price_with_shift(face, c, y, years, freq, node_shifts) -> float:
    tau, cf = cash_flows(face, c, years, freq)
    s = shifts_from_nodes(tau / freq, node_shifts)
    r = (y + s) / freq
    if len(tau) == 1:
        return float(cf[0] / (1 + tau[0] * r[0]))
    return float(np.sum(cf / (1 + r) ** tau))


def key_rate_duration(face, coupon_rate, ytm, years, freq=2, bump=1e-4) -> np.ndarray:
    """Vector of 10 KRDs (in years): KRD_i = -(P_bumped_i - P_base) / (P_base * bump)."""
    zeros = np.zeros(len(NODES))
    p0 = _price_with_shift(face, coupon_rate, ytm, years, freq, zeros)
    out = np.empty(len(NODES))
    for i in range(len(NODES)):
        up = zeros.copy(); up[i] = bump
        dn = zeros.copy(); dn[i] = -bump
        out[i] = -(_price_with_shift(face, coupon_rate, ytm, years, freq, up)
                   - _price_with_shift(face, coupon_rate, ytm, years, freq, dn)) / (2 * p0 * bump)
    return out


def bond_krd_matrix(pf: pd.DataFrame) -> pd.DataFrame:
    rows = [key_rate_duration(b.FaceValue, b.CouponRate, b.YieldToMaturity, b.YearsToMaturity, b.CouponFrequency)
            for b in pf.itertuples(index=False)]
    return pd.DataFrame(rows, columns=C.KRD_LABELS, index=pf["BondID"].values)


def portfolio_krd(pf: pd.DataFrame, krd_bonds: pd.DataFrame | None = None) -> pd.Series:
    """Market-value-weighted KRD vector of the whole portfolio (years)."""
    krd_bonds = bond_krd_matrix(pf) if krd_bonds is None else krd_bonds
    w = (pf["MarketValue_INR"] / pf["MarketValue_INR"].sum()).values
    return pd.Series(w @ krd_bonds.values, index=C.KRD_LABELS, name="KRD")


def krd_check(pf: pd.DataFrame, krd_total: pd.Series, mod_dur_col: str = "ModDur_calc") -> dict:
    w = pf["MarketValue_INR"] / pf["MarketValue_INR"].sum()
    mod = float((w * pf[mod_dur_col]).sum())
    s = float(krd_total.sum())
    return {"sum_krd": s, "portfolio_mod_dur": mod, "abs_diff": abs(s - mod), "rel_diff_pct": abs(s - mod) / mod * 100,
            "within_1pct": abs(s - mod) / mod < 0.01}


def krd_heatmap_matrix(pf: pd.DataFrame, krd_bonds: pd.DataFrame, by: str = "CreditRating") -> pd.DataFrame:
    """Contribution (years) to portfolio duration by group x tenor node."""
    w = (pf["MarketValue_INR"] / pf["MarketValue_INR"].sum()).values
    weighted = krd_bonds.mul(w, axis=0)
    weighted[by] = pf[by].values
    m = weighted.groupby(by).sum()
    if by == "CreditRating":
        m = m.reindex([r for r in C.RATING_ORDER if r in m.index])
    return m


def classify_shape(krd_total: pd.Series) -> dict:
    """Barbell / bullet / ladder classification from the KRD profile."""
    k = krd_total / krd_total.sum()
    short = float(k[["3M", "6M", "1Y", "2Y"]].sum())
    belly = float(k[["3Y", "5Y", "7Y"]].sum())
    long_ = float(k[["10Y", "20Y", "30Y"]].sum())
    if belly > 0.45:
        label = "Bullet (belly-concentrated)"
    elif short + long_ > 0.75 and belly < 0.25:
        label = "Barbell"
    else:
        label = "Ladder (spread across the curve)"
    return {"short_share": short, "belly_share": belly, "long_share": long_, "classification": label,
            "largest_bucket": k.idxmax(), "largest_bucket_share": float(k.max())}


# ---------------------------------------------------------------------------------------------
def krd_scenario_pnl(pf: pd.DataFrame, krd_total: pd.Series, node_shifts_bps: dict | np.ndarray) -> dict:
    """First-order P&L (INR) = - sum_i KRD_i x shift_i x MV, plus a parallel-convexity term."""
    mv = pf["MarketValue_INR"].sum()
    if isinstance(node_shifts_bps, dict):
        shifts = np.interp(NODES, sorted(node_shifts_bps), [node_shifts_bps[k] for k in sorted(node_shifts_bps)])
    else:
        shifts = np.asarray(node_shifts_bps, dtype=float)
    dy = shifts / 1e4
    linear = float(-(krd_total.values * dy).sum() * mv)
    w = pf["MarketValue_INR"] / mv
    conv = float((w * pf["Convexity_calc"]).sum())
    avg_shift = float((krd_total.values * dy).sum() / krd_total.sum())  # duration-weighted equivalent parallel move
    conv_term = 0.5 * conv * avg_shift ** 2 * mv
    return {"shifts_bps": shifts, "pnl_linear_krd": linear, "pnl_convexity_adj": conv_term,
            "pnl_total": linear + conv_term, "equiv_parallel_bps": avg_shift * 1e4}


def steepening_scenarios(pf: pd.DataFrame, krd_total: pd.Series) -> pd.DataFrame:
    scen = {
        "Day-4 brief: short +50bp / long +25bp (2Y: +50, 10Y+: +25)": {0.25: 50, 2: 50, 10: 25, 30: 25},
        "A6.2 steepener: 2Y +50 / 10Y +100 / 30Y +75": {0.25: 50, 2: 50, 10: 100, 30: 75},
        "Inversion: short +100 / long -25": {0.25: 100, 2: 100, 10: -25, 30: -25},
        "Parallel +50": {0.25: 50, 30: 50},
    }
    rows = []
    mv = pf["MarketValue_INR"].sum()
    for name, s in scen.items():
        r = krd_scenario_pnl(pf, krd_total, s)
        rows.append({"scenario": name, "equiv_parallel_bps": r["equiv_parallel_bps"], "PnL_KRD_linear_INR": r["pnl_linear_krd"],
                     "PnL_conv_adj_INR": r["pnl_convexity_adj"], "PnL_total_INR": r["pnl_total"],
                     "PnL_pct": r["pnl_total"] / mv * 100})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
def plot_krd_bar(krd_total: pd.Series, path) -> None:
    fig, ax = plt.subplots()
    bars = ax.bar(krd_total.index, krd_total.values, color=PALETTE["navy"])
    ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_title("Portfolio key rate durations (years per 1.00 yield move at each node)")
    ax.set_ylabel("KRD (years)"); ax.set_xlabel("Tenor node")
    save(fig, path)


def plot_krd_heatmap(m: pd.DataFrame, path) -> None:
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(9, 4.2))
    sns.heatmap(m, annot=True, fmt=".2f", cmap="Blues", cbar_kws={"label": "contribution to portfolio duration (yrs)"}, ax=ax)
    ax.set_title("KRD heatmap - rating x tenor"); ax.set_xlabel("Tenor node"); ax.set_ylabel("Credit rating")
    ax.grid(False)
    save(fig, path)
