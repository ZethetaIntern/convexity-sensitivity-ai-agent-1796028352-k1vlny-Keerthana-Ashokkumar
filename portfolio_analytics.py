"""Portfolio-level aggregation, contribution analysis and price-impact calculator (Days 2-3)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import data_loader as D
from .plotstyle import CYCLE, PALETTE, plt, save


def prepare(pf: pd.DataFrame | None = None) -> pd.DataFrame:
    pf = D.load_portfolio() if pf is None else pf
    pf = D.recompute_bond_analytics(pf)
    pf["Weight"] = pf["MarketValue_INR"] / pf["MarketValue_INR"].sum()
    return pf


def portfolio_metrics(pf: pd.DataFrame, source: str = "calc") -> dict:
    """MV-weighted ModDur & Convexity, total DV01 (INR) - ``source`` = 'calc' (exact) or 'supplied'."""
    mv = pf["MarketValue_INR"].sum()
    w = pf["MarketValue_INR"] / mv
    if source == "calc":
        d, c, dv = pf["ModDur_calc"], pf["Convexity_calc"], pf["DV01_INR_calc"].sum()
        mac = pf["MacDur_calc"]
    else:
        d, c, dv = pf["ModifiedDuration"], pf["Convexity"], pf["DV01_INR_supplied"].sum()
        mac = pf["MacaulayDuration"]
    return {"source": source, "total_mv_inr": mv, "mod_duration": float((w * d).sum()),
            "mac_duration": float((w * mac).sum()), "convexity": float((w * c).sum()),
            "dv01_inr": float(dv), "dv01_check_dur_x_mv": float((w * d).sum() * mv / 1e4),
            "wtd_ytm": float((w * pf["YieldToMaturity"]).sum()), "wtd_maturity": float((w * pf["YearsToMaturity"]).sum()),
            "n_bonds": len(pf)}


def contribution_by(pf: pd.DataFrame, col: str, source: str = "calc") -> pd.DataFrame:
    d = "ModDur_calc" if source == "calc" else "ModifiedDuration"
    c = "Convexity_calc" if source == "calc" else "Convexity"
    dv = "DV01_INR_calc" if source == "calc" else "DV01_INR_supplied"
    g = pf.assign(_dc=pf["Weight"] * pf[d], _cc=pf["Weight"] * pf[c]).groupby(col).agg(
        n_bonds=("BondID", "count"), MV_INR=("MarketValue_INR", "sum"), Weight=("Weight", "sum"),
        DurContribution=("_dc", "sum"), ConvContribution=("_cc", "sum"), DV01_INR=(dv, "sum"))
    g["DurShare_%"] = g["DurContribution"] / g["DurContribution"].sum() * 100
    g["DV01Share_%"] = g["DV01_INR"] / g["DV01_INR"].sum() * 100
    g["AvgModDur"] = g["DurContribution"] / g["Weight"]
    return g.reset_index()


def summary_stats_by(pf: pd.DataFrame, col: str) -> pd.DataFrame:
    """Day 2: min/max/mean/median of duration, convexity and DV01 by a grouping column."""
    parts = []
    for metric, name in [("ModDur_calc", "ModDur"), ("Convexity_calc", "Convexity"), ("DV01_calc", "DV01_per100")]:
        s = pf.groupby(col)[metric].agg(["min", "max", "mean", "median"])
        s.columns = pd.MultiIndex.from_product([[name], s.columns])
        parts.append(s)
    return pd.concat(parts, axis=1)


def price_impact(pf: pd.DataFrame, dy_bps: float, source: str = "calc") -> dict:
    """P&L = -ModDur*dy*MV + 0.5*Conv*dy^2*MV (parallel shift, same for all bonds)."""
    m = portfolio_metrics(pf, source)
    dy = dy_bps / 1e4
    dur = -m["mod_duration"] * dy * m["total_mv_inr"]
    conv = 0.5 * m["convexity"] * dy ** 2 * m["total_mv_inr"]
    return {"dy_bps": dy_bps, "pnl_duration": dur, "pnl_convexity": conv, "pnl_total": dur + conv,
            "pnl_pct": (dur + conv) / m["total_mv_inr"] * 100, "convexity_share_of_move_%": abs(conv / (dur + conv)) * 100 if dur + conv else 0.0}


def price_impact_table(pf: pd.DataFrame, shifts=(-300, -200, -100, -50, -25, 25, 50, 100, 200, 300), source="calc") -> pd.DataFrame:
    return pd.DataFrame([price_impact(pf, s, source) for s in shifts])


def full_reprice_parallel(pf: pd.DataFrame, dy_bps: float) -> float:
    """Exact repricing P&L (INR) for a parallel shift, bond by bond (benchmark for the D+C approximation)."""
    from .bond_pricing import bond_price
    dy = dy_bps / 1e4
    pnl = 0.0
    for b in pf.itertuples(index=False):
        a = (b.FaceValue, b.CouponRate, b.YearsToMaturity, b.CouponFrequency)
        p0 = bond_price(b.FaceValue, b.CouponRate, b.YieldToMaturity, b.YearsToMaturity, b.CouponFrequency)
        p1 = bond_price(b.FaceValue, b.CouponRate, max(b.YieldToMaturity + dy, 1e-4), b.YearsToMaturity, b.CouponFrequency)
        pnl += b.MarketValue_INR * (p1 / p0 - 1.0)
    return pnl


def approximation_error_table(pf: pd.DataFrame, shifts=(-300, -200, -100, -50, 50, 100, 200, 300)) -> pd.DataFrame:
    rows = []
    for s in shifts:
        pi = price_impact(pf, s)
        dur_only = pi["pnl_duration"]
        full = full_reprice_parallel(pf, s)
        rows.append({"shift_bps": s, "PnL_duration_only": dur_only, "PnL_dur_conv": pi["pnl_total"], "PnL_full_reprice": full,
                     "err_dur_only_%": (dur_only - full) / abs(full) * 100, "err_dur_conv_%": (pi["pnl_total"] - full) / abs(full) * 100})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
def chart_duration_pie(contrib: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5))
    df = contrib.sort_values("DurContribution", ascending=False)
    ax.pie(df["DurContribution"], labels=df["CreditRating"], autopct="%1.1f%%", colors=CYCLE, startangle=90,
           wedgeprops={"edgecolor": "white"})
    ax.set_title("Duration contribution by credit rating"); ax.grid(False)
    save(fig, path)


def chart_dv01_by_currency(contrib: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots()
    df = contrib.sort_values("DV01_INR", ascending=False)
    bars = ax.bar(df["Currency"], df["DV01_INR"], color=PALETTE["teal"])
    ax.bar_label(bars, labels=[f"{v:,.0f}" for v in df["DV01_INR"]], fontsize=8, padding=2)
    ax.set_title("Portfolio DV01 by currency (INR per 1bp, FX-converted)"); ax.set_ylabel("DV01 (INR)")
    save(fig, path)


def chart_sector_bucket(sector: pd.DataFrame, bucket: pd.DataFrame, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    s = sector.sort_values("DurContribution")
    axes[0].barh(s["Sector"], s["DurContribution"], color=PALETTE["navy"]); axes[0].set_title("Duration contribution by sector")
    axes[0].set_xlabel("years")
    b = bucket.set_index("KeyRateBucket").reindex([x for x in C.BUCKET_ORDER if x in set(bucket["KeyRateBucket"])]).reset_index()
    axes[1].bar(b["KeyRateBucket"], b["DurContribution"], color=PALETTE["amber"]); axes[1].set_title("Duration contribution by maturity bucket")
    axes[1].tick_params(axis="x", rotation=45)
    save(fig, path)


def chart_price_impact(pf: pd.DataFrame, path) -> None:
    shifts = np.arange(-300, 301, 10)
    full = np.array([full_reprice_parallel(pf, s) for s in shifts]) / 1e6
    dur = np.array([price_impact(pf, s)["pnl_duration"] for s in shifts]) / 1e6
    dc = np.array([price_impact(pf, s)["pnl_total"] for s in shifts]) / 1e6
    fig, ax = plt.subplots()
    ax.plot(shifts, full, color=PALETTE["navy"], lw=2.2, label="Full repricing")
    ax.plot(shifts, dur, color=PALETTE["red"], ls="--", label="Duration only")
    ax.plot(shifts, dc, color=PALETTE["teal"], ls="-.", label="Duration + convexity")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("parallel yield shift (bps)"); ax.set_ylabel("portfolio P&L (INR million)")
    ax.set_title("Price-impact calculator: approximation vs full repricing"); ax.legend()
    save(fig, path)
