"""Data loading and data-quality checks for the three provided CSV files."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .bond_pricing import (accrued_interest, bond_price, convexity, dv01, macaulay_duration,
                           modified_duration)


def load_portfolio(path=None) -> pd.DataFrame:
    df = pd.read_csv(path or C.PORTFOLIO_CSV, parse_dates=["IssueDate", "MaturityDate", "ValuationDate"])
    # implied FX rate (local ccy -> INR) from the supplied market values
    df["FX_to_INR"] = (df["MarketValue_INR"] / df["MarketValue_LocalCcy"]).round(2)
    return df


def load_yield_curve(path=None) -> pd.DataFrame:
    """Load the curve history. One curve date (2024-05-30) appears twice - keep the last quote."""
    df = pd.read_csv(path or C.YIELD_CURVE_CSV, parse_dates=["CurveDate"])
    df = df.drop_duplicates(subset=["CurveDate", "Tenor_Years"], keep="last").reset_index(drop=True)
    return df


def yield_curve_wide(df: pd.DataFrame | None = None, col: str = "Yield") -> pd.DataFrame:
    df = load_yield_curve() if df is None else df
    return df.pivot(index="CurveDate", columns="Tenor_Years", values=col).sort_index()


def load_mc(path=None) -> pd.DataFrame:
    return pd.read_csv(path or C.MC_CSV)


def recompute_bond_analytics(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute price/duration/convexity/DV01 for every bond from first principles.

    Columns with suffix ``_calc`` are added; supplied columns are untouched so that both can be
    compared (``reconcile_with_supplied``).
    """
    out = df.copy()
    rows = []
    for b in out.itertuples(index=False):
        args = (b.FaceValue, b.CouponRate, b.YieldToMaturity, b.YearsToMaturity, b.CouponFrequency)
        p = bond_price(*args)
        rows.append((p, p - accrued_interest(b.FaceValue, b.CouponRate, b.YearsToMaturity, b.CouponFrequency),
                     macaulay_duration(*args), modified_duration(*args), convexity(*args), dv01(*args)))
    cols = ["DirtyPrice_calc", "CleanPrice_calc", "MacDur_calc", "ModDur_calc", "Convexity_calc", "DV01_calc"]
    out[cols] = pd.DataFrame(rows, columns=cols, index=out.index)
    out["DV01_INR_calc"] = out["DV01_calc"] * out["Quantity"] / out["FaceValue"] * out["FX_to_INR"]
    out["DV01_INR_supplied"] = out["DV01_Per100Face"] * out["Quantity"] / 100 * out["FX_to_INR"]
    return out


def reconcile_with_supplied(df: pd.DataFrame) -> pd.DataFrame:
    """Summary of differences between supplied and recomputed analytics (relative error)."""
    pairs = [("ModifiedDuration", "ModDur_calc"), ("MacaulayDuration", "MacDur_calc"),
             ("Convexity", "Convexity_calc"), ("DirtyPrice", "DirtyPrice_calc"),
             ("CleanPrice", "CleanPrice_calc")]
    rows = []
    for sup, calc in pairs:
        rel = (df[sup] - df[calc]) / df[calc]
        rows.append({"metric": sup, "mean_rel_diff_%": rel.mean() * 100, "mean_abs_rel_diff_%": rel.abs().mean() * 100,
                     "max_abs_rel_diff_%": rel.abs().max() * 100,
                     "corr": np.corrcoef(df[sup], df[calc])[0, 1]})
    return pd.DataFrame(rows)


def data_quality_report(pf: pd.DataFrame, yc: pd.DataFrame, mc: pd.DataFrame) -> pd.DataFrame:
    """Issues found in the supplied data. Each row: dataset, check, result, severity, treatment."""
    raw_yc = pd.read_csv(C.YIELD_CURVE_CSV)
    dup_dates = raw_yc.groupby("CurveDate").size()
    dup_dates = dup_dates[dup_dates > 11].index.tolist()
    mv = pf["MarketValue_INR"].sum()
    port_dur_sup = (pf["ModifiedDuration"] * pf["MarketValue_INR"]).sum() / mv
    calc = recompute_bond_analytics(pf)
    port_dur_calc = (calc["ModDur_calc"] * pf["MarketValue_INR"]).sum() / mv
    dv01_sup_naive = (pf["DV01_Per100Face"] * pf["Quantity"] / 100).sum()
    dv01_sup_fx = calc["DV01_INR_supplied"].sum()
    twist_corr = mc[["ParallelShift_bps", "TwistFactor_bps", "ButterflyFactor_bps"]].corr()
    d_dur = mc["PnL_DurationEffect_INR"] / (-(port_dur_sup) * mc["ParallelShift_bps"] / 1e4 * mv)
    rows = [
        ("portfolio", "total market value (INR)", f"{mv:,.0f} = INR {mv/1e7:.2f} crore", "HIGH",
         "Brief says INR 3,200+ crore; file is ~1000x smaller. All results are reported on the file's scale."),
        ("portfolio", "bonds / duplicates / nulls", f"{len(pf)} bonds, {pf['BondID'].duplicated().sum()} duplicate IDs, "
         f"only CallDate null ({pf['CallDate'].isna().sum()} non-callable)", "OK", "none"),
        ("portfolio", "supplied vs exact duration", f"portfolio ModDur supplied {port_dur_sup:.3f} vs exact {port_dur_calc:.3f}",
         "MEDIUM", "Supplied duration/convexity is biased low for bonds < 5y (up to -45%). Exact values used as primary; supplied kept for reconciliation."),
        ("portfolio", "DV01 aggregation across currencies", f"naive sum(DV01 x Qty/100) = {dv01_sup_naive:,.0f} vs FX-converted {dv01_sup_fx:,.0f}",
         "HIGH", "Brief's DAX formula ignores FX; DV01 converted to INR with implied FX (USD 83.5, GBP 105.2, EUR 90.8, AUD 54.3, JPY 0.56)."),
        ("portfolio", "PriceChange_Up/Dn columns", "'Up' = price up (yield DOWN). Positive for Up100bps.", "LOW",
         "Relabelled as PriceChange_YieldDown/Up in the Power BI model."),
        ("portfolio", "KeyRateBucket", f"{pf['KeyRateBucket'].nunique()} maturity buckets vs 10 KRD tenors in brief", "LOW",
         "Exact KRD computed on 10 tenors; supplied buckets kept for contribution analysis."),
        ("portfolio", "foreign-currency bonds", f"{(pf['Currency']!='INR').sum()} bonds ({(pf.loc[pf['Currency']!='INR','MarketValue_INR'].sum()/mv):.1%} of MV)",
         "MEDIUM", "Same INR-curve shock applied to all bonds (no foreign curves/FX risk supplied) - documented simplification."),
        ("yield_curve", "duplicate curve date", f"{dup_dates} quoted twice (22 extra rows)", "MEDIUM", "Kept last quote."),
        ("yield_curve", "date regularity", f"{yc['CurveDate'].nunique()} curve dates, irregular (e.g. 2023-02-06, 2024-02-01)", "LOW",
         "Treated as ~monthly observations."),
        ("yield_curve", "Yield vs ZeroRate", "ZeroRate is not a clean bootstrap of Yield (random differences up to ~±100 bp)", "MEDIUM",
         "Own bootstrap implemented in yield_curve.py and compared."),
        ("yield_curve", "curve noise", f"cross-sectional noise ≈ {yc.pivot(index='CurveDate', columns='Tenor_Years', values='Yield').iloc[-1].std()*1e4:.0f} bp around a gently rising curve",
         "MEDIUM", "Nelson-Siegel/Svensson R² on a single day is therefore modest; also fitted on the average curve."),
        ("mc_scenarios", "factor correlation", f"corr(parallel,twist) = {twist_corr.iloc[0,1]:.2f}, (parallel,fly) = {twist_corr.iloc[0,2]:.2f}, (twist,fly) = {twist_corr.iloc[1,2]:.2f}",
         "MEDIUM", "Brief requires -0.3 / 0.1 / 0.2. Own Cholesky engine regenerates correlated scenarios."),
        ("mc_scenarios", "twist/butterfly in P&L", f"P&L = parallel only (duration-effect / parallel-formula ratio mean {d_dur.mean():.4f})", "HIGH",
         "File ignores twist & butterfly in P&L; own 3-factor KRD engine fixes this."),
        ("mc_scenarios", "VaR_Contribution column", "equals |PnL_Total| (identical for every scenario)", "LOW",
         "Not a true VaR contribution; Euler component VaR computed separately."),
    ]
    return pd.DataFrame(rows, columns=["dataset", "check", "finding", "severity", "treatment"])
