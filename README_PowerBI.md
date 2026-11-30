# Power BI build guide – Bond Risk Lab dashboard

> **Status:** this package contains the *data model inputs* (16 CSVs in `powerbi/data/`), **72 tested-by-design DAX measures** (`BondRiskLab_Measures.dax`) and this guide. A native `.pbix` cannot be produced outside Power BI Desktop (Windows), so you assemble it in ~45 minutes by following the steps below. Nothing in the DAX has been executed inside Power BI; every measure has a Python-computed *expected value* in `Measure_Dictionary.csv` so you can verify the numbers on screen.

## 1. Import the tables (Home → Get data → Text/CSV)

| CSV file | Table name in Power BI | Rows | Role |
|---|---|---|---|
| `Bonds.csv` | **Bonds** | 300 | Fact – one row per bond (supplied + recomputed analytics, KRD columns) |
| `MCScenarios.csv` | **MCScenarios** | 1,000 | Fact – correlated 3-factor Monte Carlo (own engine) |
| `MCScenarios_Provided.csv` | MCScenarios_Provided | 1,000 | The scenario file you were given (reference only) |
| `YieldCurve.csv` | **YieldCurve** | 253 | Curve history (duplicate date removed) |
| `YieldCurveFits.csv` | **YieldCurveFits** | 23 | Nelson-Siegel / Svensson parameters per date |
| `PortfolioKRD.csv` | **PortfolioKRD** | 10 | Portfolio key-rate durations |
| `KRDHeatmap.csv` | **KRDHeatmap** | 70 | Rating × tenor KRD contribution |
| `StressScenarios.csv` | **StressScenarios** | 8 | Stress-test matrix |
| `MLResults.csv` | **MLResults** | 5 | Model metrics |
| `MLSensitivity.csv` | **MLSensitivity** | 51 | ML vs analytical price change per shock |
| `MLFeatureImportance.csv` | **MLFeatureImportance** | 10 | RF / XGBoost importances |
| `DimRating.csv`, `DimSector.csv`, `DimCurrency.csv`, `DimBucket.csv`, `DimTenor.csv` | DimRating, DimSector, DimCurrency, DimBucket, DimTenor | small | Dimensions (rating sort order etc.) |

In **Power Query** set data types: dates (`CurveDate`, `IssueDate`, `MaturityDate`, `ValuationDate`) → Date; `IsCallable`, `IsPutable`, `IsFloatingRate` → True/False; all `*_INR`, yields, durations → Decimal number. Set **Sort by column**: `DimRating[RatingKey]` by `RatingSort`, `DimBucket[BucketKey]` by `BucketSort`, `DimTenor[TenorLabel]` by `TenorSort`.

## 2. Relationships (Model view)

| From (many) | To (one) | Cardinality |
|---|---|---|
| `Bonds[RatingKey]` | `DimRating[RatingKey]` | many-to-one, single |
| `Bonds[SectorKey]` | `DimSector[SectorKey]` | many-to-one |
| `Bonds[CurrencyKey]` | `DimCurrency[CurrencyKey]` | many-to-one |
| `Bonds[BucketKey]` | `DimBucket[BucketKey]` | many-to-one |
| `PortfolioKRD[TenorLabel]` | `DimTenor[TenorLabel]` | many-to-one |
| `KRDHeatmap[TenorLabel]` | `DimTenor[TenorLabel]` | many-to-one |
| `KRDHeatmap[CreditRating]` | `DimRating[RatingKey]` | many-to-one |

`MCScenarios`, `YieldCurve`, `StressScenarios`, `MLResults`, `MLSensitivity` stay unrelated (measures use their own table).

## 3. Create the what-if parameter and measures

1. Modeling → **New table**: `Shock = GENERATESERIES ( -300, 300, 10 )`, then rename the column to `ShockBps`; add a slicer on it.
2. Add the 72 measures: either paste from `BondRiskLab_Measures.dax` (Modeling → New measure, one at a time) **or** open Tabular Editor 2 (free) → *Advanced Scripting* → paste `TabularEditor_AddMeasures.cs` → Run. Measures land in a `_Measures` table with display folders and format strings.
3. Verify against `Measure_Dictionary.csv` (column `python_expected_value`): Market Value 32,059,346 · Mod Duration 4.34 · Convexity 45.2 · DV01 14,084 · VaR 95 ≈ 2.12 m · VaR 99 ≈ 2.97 m · CVaR 95 ≈ 2.63 m (1,000-scenario file, see dictionary for exact values).

## 4. Report pages (5 pages + tooltip)

| Page | Visuals |
|---|---|
| **1 Executive Summary** | Cards: Portfolio Market Value, Mod Duration, Convexity, DV01, VaR 95, VaR Limit Status, Risk Health Score · Donut: Duration Share % by `DimRating` · Clustered bar: DV01 by `DimCurrency` · Slicers: Rating, Sector, Currency |
| **2 Convexity & Price Impact** | What-if slicer `Shock` · Cards: Duration PnL, Convexity PnL, Total PnL, Convexity Share of Move · Line chart: `MLSensitivity` x = `shock_bps`; y = `true_pct`, `dur_only_pct`, `dur_conv_pct` · Table of `StressScenarios` with Full Reprice vs Approximation Error |
| **3 Key Rate Duration** | Column chart `PortfolioKRD` (x TenorLabel, y KRD_Years) · Matrix heatmap `KRDHeatmap` (rows CreditRating, cols TenorLabel, values KRD Contribution (heatmap), conditional formatting) · Cards: Short End Share, Long End Share |
| **4 Monte Carlo & VaR** | Histogram (column chart on binned `PnL_FullReprice_INR`) · Cards VaR 95/99, CVaR 95/99, Max Loss, Probability of Loss · Bar: VaR 95 (full) vs (Duration+Convexity) vs (KRD) vs Parametric VaR 95 · Scatter: ParallelShift_bps vs PnL_FullReprice_INR |
| **5 Yield Curve & ML** | Line chart of `YieldCurve` (x Tenor_Years, legend CurveDate, latest dates highlighted) · Cards: Curve Shape, Slope 10Y-2Y, NS R2 (latest) · Clustered bar `MLResults` (test_RMSE, portfolio_holdout_RMSE by model) · Bar `MLFeatureImportance` |

**Theme:** navy `#1F3A5F`, teal `#2A9D8F`, amber `#E9A23B`, red `#C8553D`; use red only for BREACH / losses. Use *Bookmarks* + button for a “Reset filters” action and add alt-text to every visual.

## 5. Row-level security (optional, advanced requirement)

Modeling → Manage roles → role **“IG only”** on `Bonds`: `Bonds[CreditRating] IN { "SOV", "AAA", "AA+", "AA", "AA-" }`. Test with *View as*.

## 6. Data caveats you should state on the dashboard
* Portfolio MV is **INR 3.2 crore** in the file (the brief says INR 3,200 crore) – all INR figures are on the file’s scale.
* Both `ModDur_calc` (exact) and `ModifiedDuration` (supplied) are loaded. Measures use the exact one; `Duration Gap Supplied vs Exact` shows the 0.14-year difference.
* `PxChg_YieldDown100` etc. are the supplied `PriceChange_Up100bps` columns relabelled (“Up” meant *price* up).
