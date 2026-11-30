"""Generates the Power BI assets from one definition list so the .dax file, the measure dictionary and the
expected-value check table can never drift apart.

    python powerbi/build_powerbi_assets.py     (run after python -m src.run_all)

Outputs (in powerbi/):
    BondRiskLab_Measures.dax         - all measures, grouped by display folder, ready to paste (Modeling > New measure)
    BondRiskLab_Measures.tsv         - Name / Folder / Format / Expression (for Tabular Editor bulk import)
    Measure_Dictionary.csv           - name, folder, description, Python expected value where defined
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import config as C
from src import portfolio_analytics as PA
from src import key_rate_duration as K

pf = PA.prepare()
m = PA.portfolio_metrics(pf, "calc"); ms = PA.portfolio_metrics(pf, "supplied")
mcs = pd.read_csv(C.TABLE_DIR / "mc_scenarios_3factor.csv")
full = mcs["PnL_FullReprice_INR"]
v95, v99 = np.percentile(full, 5), np.percentile(full, 1)
cv95 = full[full <= v95].mean()
kt = K.portfolio_krd(pf)

# (folder, name, dax, format, description, expected python value or None)
M = []


def add(folder, name, dax, fmt, desc, exp=None):
    M.append((folder, name, dax.strip(), fmt, desc, exp))


F1 = "1 Portfolio"
add(F1, "Portfolio Market Value", "SUM ( Bonds[MarketValue_INR] )", "#,##0", "Total market value in INR (file scale = INR 3.2 crore).", m["total_mv_inr"])
add(F1, "Bond Count", "COUNTROWS ( Bonds )", "#,##0", "Number of bonds in the current filter context.", 300)
add(F1, "Portfolio Mod Duration", "DIVIDE ( SUMX ( Bonds, Bonds[MarketValue_INR] * Bonds[ModDur_calc] ), [Portfolio Market Value] )", "0.00", "MV-weighted modified duration from first-principles analytics.", m["mod_duration"])
add(F1, "Portfolio Mac Duration", "DIVIDE ( SUMX ( Bonds, Bonds[MarketValue_INR] * Bonds[MacDur_calc] ), [Portfolio Market Value] )", "0.00", "MV-weighted Macaulay duration.", m["mac_duration"])
add(F1, "Portfolio Convexity", "DIVIDE ( SUMX ( Bonds, Bonds[MarketValue_INR] * Bonds[Convexity_calc] ), [Portfolio Market Value] )", "0.0", "MV-weighted convexity (years squared).", m["convexity"])
add(F1, "Portfolio DV01 INR", "SUM ( Bonds[DV01_INR_calc] )", "#,##0", "INR price change per 1bp parallel move; FX-converted (the brief's formula ignores FX).", m["dv01_inr"])
add(F1, "Portfolio Mod Duration (Supplied)", "DIVIDE ( SUMX ( Bonds, Bonds[MarketValue_INR] * Bonds[ModifiedDuration] ), [Portfolio Market Value] )", "0.00", "Same, using the duration column supplied in the CSV.", ms["mod_duration"])
add(F1, "Portfolio Convexity (Supplied)", "DIVIDE ( SUMX ( Bonds, Bonds[MarketValue_INR] * Bonds[Convexity] ), [Portfolio Market Value] )", "0.0", "Same, using the supplied convexity.", ms["convexity"])
add(F1, "Duration Gap Supplied vs Exact", "[Portfolio Mod Duration (Supplied)] - [Portfolio Mod Duration]", "0.000", "Data-quality KPI: supplied minus exact portfolio duration.", ms["mod_duration"] - m["mod_duration"])
add(F1, "Weighted YTM", "DIVIDE ( SUMX ( Bonds, Bonds[MarketValue_INR] * Bonds[YieldToMaturity] ), [Portfolio Market Value] )", "0.00%", "MV-weighted yield to maturity.", m["wtd_ytm"])
add(F1, "Weighted Maturity", "DIVIDE ( SUMX ( Bonds, Bonds[MarketValue_INR] * Bonds[YearsToMaturity] ), [Portfolio Market Value] )", "0.0", "MV-weighted years to maturity.", m["wtd_maturity"])
add(F1, "Weighted Coupon", "DIVIDE ( SUMX ( Bonds, Bonds[MarketValue_INR] * Bonds[CouponRate] ), [Portfolio Market Value] )", "0.00%", "MV-weighted coupon rate.", float((pf['Weight'] * pf['CouponRate']).sum()))
add(F1, "Callable Bond Count", "CALCULATE ( [Bond Count], Bonds[IsCallable] = TRUE () )", "#,##0", "Bonds with an embedded call option (can show negative convexity).", int(pf['IsCallable'].sum()))

F2 = "2 Contribution"
add(F2, "Duration Contribution", "SUMX ( Bonds, Bonds[Weight] * Bonds[ModDur_calc] )", "0.000", "Years of portfolio duration contributed by the selected bonds (weights fixed to the total portfolio).", m["mod_duration"])
add(F2, "Duration Share %", "DIVIDE ( [Duration Contribution], CALCULATE ( [Duration Contribution], ALLSELECTED ( Bonds ) ) )", "0.0%", "Share of duration risk within the current slicer selection.", 1.0)
add(F2, "Convexity Contribution", "SUMX ( Bonds, Bonds[Weight] * Bonds[Convexity_calc] )", "0.00", "Convexity contributed by the selected bonds.", m["convexity"])
add(F2, "DV01 Share %", "DIVIDE ( [Portfolio DV01 INR], CALCULATE ( [Portfolio DV01 INR], ALLSELECTED ( Bonds ) ) )", "0.0%", "Share of DV01 within the slicer selection.", 1.0)
add(F2, "MV Share %", "DIVIDE ( [Portfolio Market Value], CALCULATE ( [Portfolio Market Value], ALLSELECTED ( Bonds ) ) )", "0.0%", "Market-value weight of the selection.", 1.0)
add(F2, "Duration Rank by Rating", "RANKX ( ALLSELECTED ( DimRating[RatingKey] ), [Duration Contribution], , DESC, DENSE )", "0", "Rank of each credit rating by duration contribution.")
add(F2, "Sector HHI", "SUMX ( VALUES ( Bonds[Sector] ), POWER ( DIVIDE ( [Portfolio Market Value], CALCULATE ( [Portfolio Market Value], ALL ( Bonds ) ) ), 2 ) )", "0.000", "Herfindahl index of sector concentration (1 = single sector).", float((pf.groupby('Sector')['Weight'].sum() ** 2).sum()))
add(F2, "Top Rating Share", "MAXX ( VALUES ( Bonds[CreditRating] ), DIVIDE ( CALCULATE ( [Portfolio Market Value] ), CALCULATE ( [Portfolio Market Value], ALL ( Bonds ) ) ) )", "0.0%", "Market-value share of the largest rating bucket.", float(pf.groupby('CreditRating')['Weight'].sum().max()))

F3 = "3 Price Impact"
add(F3, "Shock (bps)", "SELECTEDVALUE ( Shock[ShockBps], 0 )", "0", "What-if parameter: parallel yield shock chosen on the slicer (table Shock = GENERATESERIES(-300, 300, 10)).", 0)
add(F3, "Duration PnL at Shock", "- [Portfolio Mod Duration] * ( [Shock (bps)] / 10000 ) * [Portfolio Market Value]", "#,##0", "Linear (duration) P&L for the selected shock.", 0)
add(F3, "Convexity PnL at Shock", "0.5 * [Portfolio Convexity] * POWER ( [Shock (bps)] / 10000, 2 ) * [Portfolio Market Value]", "#,##0", "Second-order (convexity) P&L; always >= 0 for positive convexity.", 0)
add(F3, "Total PnL at Shock", "[Duration PnL at Shock] + [Convexity PnL at Shock]", "#,##0", "Duration + convexity approximation.", 0)
add(F3, "Total PnL % at Shock", "DIVIDE ( [Total PnL at Shock], [Portfolio Market Value] )", "0.00%", "Approximate % change in portfolio value.", 0)
add(F3, "Convexity Share of Move", "DIVIDE ( ABS ( [Convexity PnL at Shock] ), ABS ( [Total PnL at Shock] ) )", "0.0%", "How much of the move is convexity - grows with shock size.", 0)
add(F3, "Full Reprice PnL (Selected Stress)", "SUM ( StressScenarios[PnL_full_reprice] )", "#,##0", "Exact repricing P&L of the stress scenario(s) in context (table StressScenarios).", float(pd.read_csv(C.TABLE_DIR / 'stress_test_matrix.csv')['PnL_full_reprice'].sum()))
add(F3, "Approximation Error (Selected Stress)", "SUM ( StressScenarios[PnL_dur_conv_parallel_only] ) - SUM ( StressScenarios[PnL_full_reprice] )", "#,##0", "Duration+convexity (parallel only) minus exact: shows what ignoring twist/butterfly costs.", float((pd.read_csv(C.TABLE_DIR / 'stress_test_matrix.csv')['PnL_dur_conv_parallel_only'] - pd.read_csv(C.TABLE_DIR / 'stress_test_matrix.csv')['PnL_full_reprice']).sum()))

F4 = "4 Monte Carlo"
add(F4, "Scenario Count", "COUNTROWS ( MCScenarios )", "#,##0", "Number of Monte Carlo scenarios in context.", len(mcs))
add(F4, "Mean Scenario PnL", "AVERAGE ( MCScenarios[PnL_FullReprice_INR] )", "#,##0", "Average P&L across scenarios.", float(full.mean()))
add(F4, "PnL Std Dev", "STDEV.S ( MCScenarios[PnL_FullReprice_INR] )", "#,##0", "Standard deviation of scenario P&L.", float(full.std(ddof=1)))
add(F4, "VaR 95", "- PERCENTILEX.INC ( MCScenarios, MCScenarios[PnL_FullReprice_INR], 0.05 )", "#,##0", "95% Value-at-Risk (loss shown positive), 1-year horizon, full repricing, 3-factor correlated scenarios.", float(-v95))
add(F4, "VaR 99", "- PERCENTILEX.INC ( MCScenarios, MCScenarios[PnL_FullReprice_INR], 0.01 )", "#,##0", "99% Value-at-Risk.", float(-v99))
add(F4, "CVaR 95", """VAR Cut = PERCENTILEX.INC ( MCScenarios, MCScenarios[PnL_FullReprice_INR], 0.05 )
RETURN - AVERAGEX ( FILTER ( MCScenarios, MCScenarios[PnL_FullReprice_INR] <= Cut ), MCScenarios[PnL_FullReprice_INR] )""", "#,##0", "Expected shortfall: average loss in the worst 5% of scenarios.", float(-cv95))
add(F4, "CVaR 99", """VAR Cut = PERCENTILEX.INC ( MCScenarios, MCScenarios[PnL_FullReprice_INR], 0.01 )
RETURN - AVERAGEX ( FILTER ( MCScenarios, MCScenarios[PnL_FullReprice_INR] <= Cut ), MCScenarios[PnL_FullReprice_INR] )""", "#,##0", "Expected shortfall at 99%.", float(-full[full <= v99].mean()))
add(F4, "VaR 95 % of MV", "DIVIDE ( [VaR 95], [Portfolio Market Value] )", "0.00%", "VaR as a share of portfolio value.", float(-v95 / m["total_mv_inr"]))
add(F4, "VaR 99 % of MV", "DIVIDE ( [VaR 99], [Portfolio Market Value] )", "0.00%", "99% VaR as a share of value.", float(-v99 / m["total_mv_inr"]))
add(F4, "Max Scenario Loss", "- MIN ( MCScenarios[PnL_FullReprice_INR] )", "#,##0", "Worst simulated loss.", float(-full.min()))
add(F4, "Max Scenario Gain", "MAX ( MCScenarios[PnL_FullReprice_INR] )", "#,##0", "Best simulated gain.", float(full.max()))
add(F4, "Probability of Loss", "DIVIDE ( COUNTROWS ( FILTER ( MCScenarios, MCScenarios[PnL_FullReprice_INR] < 0 ) ), [Scenario Count] )", "0.0%", "Share of scenarios with negative P&L.", float((full < 0).mean()))
add(F4, "VaR 95 (Duration+Convexity, parallel only)", "- PERCENTILEX.INC ( MCScenarios, MCScenarios[PnL_DurConv_INR], 0.05 )", "#,##0", "VaR if only the parallel factor is modelled.", float(-np.percentile(mcs['PnL_DurConv_INR'], 5)))
add(F4, "VaR 95 (KRD)", "- PERCENTILEX.INC ( MCScenarios, MCScenarios[PnL_KRD_INR], 0.05 )", "#,##0", "VaR from the key-rate-duration linear P&L.", float(-np.percentile(mcs['PnL_KRD_INR'], 5)))
add(F4, "Parallel Vol (annual)", "0.01", "0.00%", "Annual parallel-shift volatility assumption (100bp) used by the parametric VaR.", 0.01)
add(F4, "Parametric VaR 95", "1.6448536 * [Portfolio Mod Duration] * [Parallel Vol (annual)] * [Portfolio Market Value]", "#,##0", "Delta-normal VaR: z x ModDur x sigma x MV.", float(1.6448536269514722 * m['mod_duration'] * 0.01 * m['total_mv_inr']))
add(F4, "Convexity Cushion at VaR 95", "[Parametric VaR 95] - [VaR 95]", "#,##0", "How much smaller the simulated loss is than the linear (delta-normal) loss.", float(1.6448536269514722 * m['mod_duration'] * 0.01 * m['total_mv_inr'] + v95))
add(F4, "VaR Limit % of MV", "0.07", "0.0%", "Illustrative policy limit (editable).", 0.07)
add(F4, "VaR Limit Status", 'IF ( [VaR 95 % of MV] > [VaR Limit % of MV], "BREACH", "OK" )', "@", "Traffic light used on the dashboard cards.", "OK" if -v95 / m["total_mv_inr"] <= 0.07 else "BREACH")
add(F4, "Risk Health Score", "MAX ( 0, 100 - 100 * DIVIDE ( [VaR 95 % of MV], [VaR Limit % of MV] ) * 0.8 )", "0", "Gamified 0-100 score: 100 = no risk, ~20 = at limit. Used by the Bond Risk Lab.", float(max(0, 100 - 100 * (-v95 / m['total_mv_inr']) / 0.07 * 0.8)))

F5 = "5 Key Rate Duration"
add(F5, "Total KRD", "SUM ( PortfolioKRD[KRD_Years] )", "0.000", "Sum of the 10 key-rate durations (= portfolio modified duration within 1%).", float(kt.sum()))
add(F5, "KRD Share %", "DIVIDE ( SUM ( PortfolioKRD[KRD_Years] ), CALCULATE ( SUM ( PortfolioKRD[KRD_Years] ), ALL ( PortfolioKRD ) ) )", "0.0%", "Share of duration risk at the tenor in context.", 1.0)
add(F5, "Key Rate DV01 INR", "SUM ( PortfolioKRD[KRD_Years] ) * [Portfolio Market Value] / 10000", "#,##0", "INR per bp for a 1bp move at the tenor in context.", float(kt.sum() * m['total_mv_inr'] / 1e4))
add(F5, "KRD Contribution (heatmap)", "SUM ( KRDHeatmap[KRD_Contribution] )", "0.00", "Rating x tenor heatmap value.", float(kt.sum()))
add(F5, "Short End Share (<=2Y)", "DIVIDE ( CALCULATE ( SUM ( PortfolioKRD[KRD_Years] ), DimTenor[Tenor_Years] <= 2 ), [Total KRD] )", "0.0%", "Share of KRD in 3M-2Y.", float(kt[['3M', '6M', '1Y', '2Y']].sum() / kt.sum()))
add(F5, "Long End Share (>=10Y)", "DIVIDE ( CALCULATE ( SUM ( PortfolioKRD[KRD_Years] ), DimTenor[Tenor_Years] >= 10 ), [Total KRD] )", "0.0%", "Share of KRD in 10Y-30Y.", float(kt[['10Y', '20Y', '30Y']].sum() / kt.sum()))
add(F5, "Hedge Notional for DV01 Target", "DIVIDE ( [Portfolio DV01 INR] * 0.9, 0.0008 )", "#,##0", "Rough 10Y pay-fixed swap notional for a 90% DV01 reduction (swap DV01 ~ 0.0008 INR/INR notional per bp). See agent.hedge() for the exact version.")

F6 = "6 Yield Curve"
add(F6, "Latest Curve Date", "MAX ( YieldCurve[CurveDate] )", "yyyy-mm-dd", "Most recent curve date in context.")
add(F6, "Average Yield", "AVERAGE ( YieldCurve[Yield] )", "0.00%", "Average par yield for the tenor/date in context.")
add(F6, "Yield 10Y", "CALCULATE ( AVERAGE ( YieldCurve[Yield] ), YieldCurve[Tenor_Years] = 10 )", "0.00%", "10-year yield in context.")
add(F6, "Slope 10Y-2Y (bp)", "( CALCULATE ( AVERAGE ( YieldCurve[Yield] ), YieldCurve[Tenor_Years] = 10 ) - CALCULATE ( AVERAGE ( YieldCurve[Yield] ), YieldCurve[Tenor_Years] = 2 ) ) * 10000", "0", "Curve slope.")
add(F6, "Slope 10Y-3M (bp)", "( CALCULATE ( AVERAGE ( YieldCurve[Yield] ), YieldCurve[Tenor_Years] = 10 ) - CALCULATE ( AVERAGE ( YieldCurve[Yield] ), YieldCurve[Tenor_Years] = 0.25 ) ) * 10000", "0", "Curve slope vs the money-market end.")
add(F6, "Curve Shape", 'VAR s = [Slope 10Y-3M (bp)] RETURN IF ( s > 15, "Normal", IF ( s < -15, "Inverted", "Flat" ) )', "@", "Text label for the curve shape.")
add(F6, "Yield Change vs Previous Curve (bp)", """VAR cur = MAX ( YieldCurve[CurveDate] )
VAR prev = CALCULATE ( MAX ( YieldCurve[CurveDate] ), FILTER ( ALL ( YieldCurve[CurveDate] ), YieldCurve[CurveDate] < cur ) )
RETURN ( [Average Yield] - CALCULATE ( [Average Yield], YieldCurve[CurveDate] = prev ) ) * 10000""", "0.0", "Change in the average yield versus the previous curve date (irregular spacing).")
add(F6, "NS R2 (latest)", "CALCULATE ( MAX ( YieldCurveFits[NS_R2] ), YieldCurveFits[CurveDate] = MAX ( YieldCurveFits[CurveDate] ) )", "0.000", "Nelson-Siegel R-squared on the latest curve date.")
add(F6, "NS RMSE bp (avg)", "AVERAGE ( YieldCurveFits[NS_RMSE_bp] )", "0.0", "Average Nelson-Siegel RMSE across the 23 dates.")

F7 = "7 Machine Learning"
add(F7, "Best Model RMSE", 'MINX ( FILTER ( MLResults, MLResults[key] <> "ensemble" ), MLResults[test_RMSE] )', "0.000", "Lowest held-out-bond RMSE among single models.", float(pd.read_csv(C.TABLE_DIR / 'ml_model_comparison.csv').query("key != 'ensemble'")['test_RMSE'].min()))
add(F7, "Best Model Name", 'MINX ( TOPN ( 1, FILTER ( MLResults, MLResults[key] <> "ensemble" ), MLResults[test_RMSE], ASC ), MLResults[model] )', "@", "Name of the best single model.")
add(F7, "ML Mean Abs Error vs Truth (pp)", "AVERAGEX ( MLSensitivity, ABS ( MLSensitivity[ensemble_pct] - MLSensitivity[true_pct] ) )", "0.000", "Average absolute error of the ensemble price-change forecast (percentage points).")
add(F7, "Duration+Convexity Mean Abs Error (pp)", "AVERAGEX ( MLSensitivity, ABS ( MLSensitivity[dur_conv_pct] - MLSensitivity[true_pct] ) )", "0.000", "Same for the analytical approximation.")
add(F7, "Duration-only Mean Abs Error (pp)", "AVERAGEX ( MLSensitivity, ABS ( MLSensitivity[dur_only_pct] - MLSensitivity[true_pct] ) )", "0.000", "Same for duration only.")
add(F7, "Convexity Benefit (pp)", "[Duration-only Mean Abs Error (pp)] - [Duration+Convexity Mean Abs Error (pp)]", "0.000", "Accuracy gained by adding convexity.")
add(F7, "Feature Importance", "SUM ( MLFeatureImportance[Importance] )", "0.0%", "Importance of the feature in context (use feature on the axis, Model as legend).")


def write():
    out = ROOT / "powerbi"
    lines = ["// BondRiskLab_Measures.dax - generated by powerbi/build_powerbi_assets.py", "// Tables expected: Bonds, MCScenarios, YieldCurve, YieldCurveFits, PortfolioKRD, KRDHeatmap, StressScenarios, MLResults,",
             "// MLSensitivity, MLFeatureImportance, DimRating, DimTenor, DimSector, DimCurrency, DimBucket and the what-if table Shock.",
             "// Create the what-if table first:   Shock = GENERATESERIES ( -300, 300, 10 )   then add column  ShockBps = [Value]", "// In Power BI add each measure with Modeling > New measure (or bulk-import the .tsv with Tabular Editor).", ""]
    cur = None
    for folder, name, dax, fmt, desc, exp in M:
        if folder != cur:
            lines += ["", f"// ============================== {folder} ==============================", ""]; cur = folder
        lines.append(f"// {desc}")
        body = dax.replace("\n", "\n    ")
        lines.append(f"{name} =\n    {body}\n")
    (out / "BondRiskLab_Measures.dax").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame([{"Name": n, "DisplayFolder": f, "FormatString": fmt, "Expression": d.replace("\n", " ")} for f, n, d, fmt, _, _ in M]).to_csv(out / "BondRiskLab_Measures.tsv", sep="\t", index=False)
    cs = ["// Tabular Editor 2/3 C# script - creates table _Measures and all measures (run with the model open).",
          'var t = Model.Tables.Contains("_Measures") ? Model.Tables["_Measures"] : Model.AddCalculatedTable("_Measures", "ROW(\\"x\\", 1)");', ""]
    esc = lambda x: x.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    for f, n, d, fmt, desc, e in M:
        cs.append(f'{{ var m = t.AddMeasure("{esc(n)}", "{esc(d)}"); m.FormatString = "{esc(fmt)}"; m.DisplayFolder = "{esc(f)}"; m.Description = "{esc(desc)}"; }}')
    (out / "TabularEditor_AddMeasures.cs").write_text("\n".join(cs), encoding="utf-8")
    dic = pd.DataFrame([{"measure": n, "folder": f, "description": desc, "format": fmt, "python_expected_value": e} for f, n, d, fmt, desc, e in M])
    dic.to_csv(out / "Measure_Dictionary.csv", index=False)
    print(len(M), "measures written")


if __name__ == "__main__":
    write()
