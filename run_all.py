"""Run the complete pipeline: python -m src.run_all [--retrain]

Produces every table / chart / Power-BI CSV / results.json used by the report and the dashboards.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from . import config as C
from . import data_loader as D
from . import key_rate_duration as K
from . import ml_models as ML
from . import monte_carlo as M
from . import portfolio_analytics as PA
from . import sensitivity_analysis as SA
from . import shap_explainability as SH
from . import var_backtest as VB
from . import yield_curve as Y
from .agent import ConvexityAgent


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> None:
    df.to_csv(C.TABLE_DIR / f"{name}.csv", index=index)


def main(retrain: bool = False) -> dict:
    C.ensure_dirs()
    R: dict = {}
    pf = PA.prepare()
    yc, mcf = D.load_yield_curve(), D.load_mc()

    # ---------------- Day 0/1: data quality ----------------
    dq = D.data_quality_report(D.load_portfolio(), yc, mcf); save_table(dq, "data_quality_report")
    rec = D.reconcile_with_supplied(pf); save_table(rec, "reconciliation_supplied_vs_exact")
    R["data_quality"] = dq.to_dict("records"); R["reconciliation"] = rec.to_dict("records")

    # ---------------- Day 2-3: portfolio analytics ----------------
    log("portfolio analytics")
    R["metrics_calc"] = PA.portfolio_metrics(pf, "calc"); R["metrics_supplied"] = PA.portfolio_metrics(pf, "supplied")
    bd = {c: PA.contribution_by(pf, c) for c in ("CreditRating", "Sector", "Currency", "KeyRateBucket")}
    for k, v in bd.items():
        save_table(v, f"contribution_by_{k}")
    for col in ("CreditRating", "Sector"):
        save_table(PA.summary_stats_by(pf, col), f"summary_stats_by_{col}", index=True)
    save_table(PA.price_impact_table(pf), "price_impact_table")
    ae = PA.approximation_error_table(pf); save_table(ae, "approximation_error_table")
    PA.chart_duration_pie(bd["CreditRating"], C.CHART_DIR / "01_duration_contribution_pie.png")
    PA.chart_dv01_by_currency(bd["Currency"], C.CHART_DIR / "02_dv01_by_currency.png")
    PA.chart_sector_bucket(bd["Sector"], bd["KeyRateBucket"], C.CHART_DIR / "03_sector_bucket_duration.png")
    PA.chart_price_impact(pf, C.CHART_DIR / "04_price_impact_calculator.png")
    R["approx_error"] = ae.to_dict("records")
    R["perpetual"] = [{"y": y, "mac": 1 + 1 / y, "mod": 1 / y, "conv": 2 / y ** 2, "conv_impact_100bp_%": 0.5 * 2 / y ** 2 * 1e-4 * 100} for y in (.06, .08, .10, .12, .15, .20)]

    # ---------------- Day 4: KRD ----------------
    log("key rate duration")
    kb = K.bond_krd_matrix(pf); kt = K.portfolio_krd(pf, kb)
    R["krd"] = kt.to_dict(); R["krd_check"] = K.krd_check(pf, kt); R["krd_shape"] = K.classify_shape(kt)
    heat = K.krd_heatmap_matrix(pf, kb, "CreditRating"); save_table(heat, "krd_heatmap_rating_x_tenor", index=True)
    st = K.steepening_scenarios(pf, kt); save_table(st, "krd_scenarios"); R["krd_scenarios"] = st.to_dict("records")
    K.plot_krd_bar(kt, C.CHART_DIR / "05_krd_bar.png"); K.plot_krd_heatmap(heat, C.CHART_DIR / "06_krd_heatmap.png")

    # ---------------- Day 5-6: Monte Carlo ----------------
    log("monte carlo")
    cmp_tbl, mc1, mc3 = M.compare_models(pf); save_table(cmp_tbl, "mc_var_comparison"); R["mc_compare"] = cmp_tbl.to_dict("records")
    R["mc_summary_3f"] = mc3.summary("full"); R["mc_summary_parallel"] = mc1.summary("full")
    R["mc_summary_dc"] = mc1.summary("dur_conv")
    # large run + parametric validation (Day 14)
    big = M.BondRiskMC(pf, 20000).generate_scenarios(); big.compute_all()
    pv_rows = []
    for conf in (.95, .99):
        pv_rows.append({"confidence": conf, "parametric_delta_normal": big.parametric_var(conf), "MC_linear_only(dur)": -np.percentile(big.pnl["dur_only"], (1 - conf) * 100),
                        "MC_dur+conv": -big.var(conf, "dur_conv"), "MC_full_reprice": -big.var(conf, "full")})
    pv = pd.DataFrame(pv_rows); pv["diff_linear_vs_param_%"] = (pv["MC_linear_only(dur)"] / pv["parametric_delta_normal"] - 1) * 100
    pv["diff_full_vs_param_%"] = (pv["MC_full_reprice"] / pv["parametric_delta_normal"] - 1) * 100
    save_table(pv, "var_parametric_vs_mc"); R["var_param_vs_mc"] = pv.to_dict("records")
    tv = M.twist_vol_sensitivity(pf); save_table(tv, "twist_vol_sensitivity"); R["twist_sens"] = tv.to_dict("records")
    ext = M.extreme_scenarios(mc3); save_table(ext, "extreme_scenarios")
    R["extreme"] = {"n": len(ext), "rmse_dur_only": float(np.sqrt((ext["err_dur_only"] ** 2).mean())), "rmse_dur_conv": float(np.sqrt((ext["err_dur_conv"] ** 2).mean())),
                    "mean_err_dur_only": float(ext["err_dur_only"].mean()), "mean_err_dur_conv": float(ext["err_dur_conv"].mean())}
    stress = M.stress_test_matrix(pf); save_table(stress, "stress_test_matrix"); R["stress"] = stress.to_dict("records")
    for dim in ("CreditRating", "Sector", "Currency"):
        save_table(mc3.component_es(dim), f"component_es_{dim}")
    R["component_es_rating"] = mc3.component_es("CreditRating").to_dict("records")
    M.chart_pnl_distribution(mc1, C.CHART_DIR / "07_mc_parallel_pnl_distribution.png", title="Parallel-only Monte Carlo P&L (1,000 scenarios)")
    M.chart_pnl_distribution(mc3, C.CHART_DIR / "08_mc_3factor_pnl_distribution.png", title="3-factor correlated Monte Carlo P&L (1,000 scenarios)")
    M.chart_qq(mc3, C.CHART_DIR / "09_mc_qq_plot.png"); M.chart_scatter(mc3, C.CHART_DIR / "10_mc_pnl_vs_yield_change.png")
    M.chart_dur_vs_conv(ext, C.CHART_DIR / "11_extreme_duration_vs_convexity.png"); M.chart_var_compare(cmp_tbl, C.CHART_DIR / "12_var_parallel_vs_3factor.png")
    M.chart_twist_sensitivity(tv, C.CHART_DIR / "13_twist_vol_sensitivity.png")
    scen = mc3.to_frame(); save_table(scen, "mc_scenarios_3factor")
    # comparison with the supplied scenario file
    f = mcf; R["provided_mc"] = {"VaR95": float(-np.percentile(f["PnL_Total_INR"], 5)), "VaR99": float(-np.percentile(f["PnL_Total_INR"], 1)),
                                 "CVaR95": float(-f.loc[f["PnL_Total_INR"] <= np.percentile(f["PnL_Total_INR"], 5), "PnL_Total_INR"].mean()),
                                 "parallel_std_bps": float(f["ParallelShift_bps"].std()), "twist_std_bps": float(f["TwistFactor_bps"].std()), "fly_std_bps": float(f["ButterflyFactor_bps"].std())}

    # ---------------- Day 8-9: ML ----------------
    log("machine learning (cached if models exist)")
    mdir = C.MODEL_DIR
    have = all((mdir / n).exists() for n in ("scaler.joblib", "rf.joblib", "xgb.json", "nn.keras", "nn_tuned.keras")) and (C.TABLE_DIR / "ml_model_comparison.csv").exists()
    if retrain or not have:
        out = ML.train_all(pf, n_bonds=6000); suite, res = out["suite"], out["results"]
        suite.save(mdir); save_table(res, "ml_model_comparison"); test = out["test"]
        ML.chart_nn_history(out["history"], C.CHART_DIR / "16_nn_training_curve.png", out["history_tuned"])
        test.assign(**{f"pred_{k}": suite.predict(test, k) for k in ("rf", "xgb", "nn", "nn_tuned", "ensemble")}).sample(2000, random_state=C.SEED).to_csv(C.TABLE_DIR / "ml_test_predictions_sample.csv", index=False)
    else:
        suite = ML.MLSuite.load(mdir); res = pd.read_csv(C.TABLE_DIR / "ml_model_comparison.csv")
        _, test, _, _ = ML.split_by_bond(ML.build_universe(6000))
    R["ml_results"] = res.to_dict("records"); R["ml_weights"] = suite.weights
    imp = ML.feature_importance(suite); save_table(imp, "ml_feature_importance"); R["ml_importance"] = imp.to_dict("records")
    ML.chart_importance(imp, C.CHART_DIR / "14_feature_importance.png"); ML.chart_model_compare(res, C.CHART_DIR / "15_model_comparison.png")
    log("shap")
    sh = SH.run(suite, res, test, C.CHART_DIR)
    R["shap_best"] = sh["best_key"]; R["shap"] = {k: v["importance"].to_dict("records") for k, v in sh.items() if k != "best_key"}
    log("sensitivity (ML vs analytical)")
    port_sens = SA.portfolio_sensitivity(suite, pf); save_table(port_sens, "ml_sensitivity_portfolio")
    SA.chart_ml_vs_analytical(port_sens, C.CHART_DIR / "17_ml_vs_analytical_portfolio.png", "Portfolio: ML vs analytical price change")
    es = SA.error_summary(port_sens); save_table(es, "ml_sensitivity_error_summary"); R["ml_sens_errors"] = es.to_dict("records")
    R["ml_crossover_bps"] = {m: SA.crossover(port_sens, m) for m in SA.MODELS}
    bond_tables = {}
    for i, (name, (c, yrs, y0)) in enumerate(SA.REFERENCE_BONDS.items()):
        bt = SA.bond_sensitivity(suite, c, yrs, y0); bond_tables[name] = bt; save_table(bt.assign(bond=name), f"ml_sensitivity_bond_{i + 1}")
        SA.chart_ml_vs_analytical(bt, C.CHART_DIR / f"18_ml_vs_analytical_bond_{i + 1}.png", name)
        R.setdefault("ml_sens_bond_errors", {})[name] = SA.error_summary(bt).to_dict("records")

    # ---------------- Day 10: yield curve ----------------
    log("yield curve")
    yr = Y.run_analysis()
    save_table(yr["all_fits"], "yield_curve_fits_by_date"); save_table(yr["forwards_fitted"], "forward_rates_fitted"); save_table(yr["forwards_raw"], "forward_rates_raw")
    save_table(yr["zero_fitted"], "zero_curve_bootstrap_fitted"); save_table(yr["zero_raw"], "zero_curve_bootstrap_raw")
    Y.chart_fit(yr, C.CHART_DIR / "19_yield_curve_fit_latest.png", "latest"); Y.chart_fit(yr, C.CHART_DIR / "20_yield_curve_fit_average.png", "average")
    Y.chart_evolution(yr, C.CHART_DIR / "21_yield_curve_evolution.png"); Y.chart_forwards(yr, C.CHART_DIR / "22_forward_curve.png"); Y.chart_params(yr, C.CHART_DIR / "23_ns_parameters_over_time.png")
    R["yield"] = {k: {a: b for a, b in yr[k].items() if a != "x"} for k in ("ns_latest", "sv_latest", "ns_average", "sv_average")}
    R["yield"]["fit_stats_all_dates"] = yr["all_fits"][["NS_R2", "SV_R2", "NS_RMSE_bp", "SV_RMSE_bp"]].describe().to_dict()
    R["yield"].update({"forwards": yr["forwards_fitted"].to_dict("records"), "shape_latest": yr["shape_latest"], "interpretation": Y.interpretation(yr),
                       "bootstrap_check_max_err_bp": yr["bootstrap_check_max_err_bp"]})

    # ---------------- Day 14: back-test ----------------
    log("backtest")
    hist, hist_tests = VB.historical_backtest(pf, mc3); save_table(hist, "backtest_historical"); save_table(hist_tests, "backtest_historical_kupiec")
    sim, sim_tests = VB.simulated_backtest(mc3.port_dur, mc3.port_conv, mc3.total_mv); save_table(sim_tests, "backtest_simulated_kupiec")
    VB.chart_backtest(sim, C.CHART_DIR / "24_backtest_simulated.png")
    R["backtest_hist"] = hist_tests.to_dict("records"); R["backtest_sim"] = sim_tests.to_dict("records")
    R["hist_realised_pnl"] = {"min": float(hist["pnl"].min()), "max": float(hist["pnl"].max()), "std": float(hist["pnl"].std())}

    # ---------------- Agent ----------------
    log("agent brief")
    ag = ConvexityAgent(pf)
    (C.OUT_DIR / "agent_risk_brief.md").write_text(ag.daily_brief(), encoding="utf-8")
    save_table(ag.limit_check(), "agent_limit_check"); R["limits"] = ag.limit_check().to_dict("records"); hh = ag.hedge(0.9)
    R["hedge90"] = {k: (float(v) if not isinstance(v, (pd.Series, str)) else (v.to_dict() if isinstance(v, pd.Series) else v)) for k, v in hh.items()}

    # ---------------- Power BI exports ----------------
    log("power bi exports")
    export_powerbi(pf, kb, mc3, scen, yr, res, port_sens, stress, bd)

    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, (pd.Timestamp,)):
            return str(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    (C.OUT_DIR / "results.json").write_text(json.dumps(R, indent=1, default=default), encoding="utf-8")
    log("done")
    return R


def export_powerbi(pf, kb, mc3, scen, yr, ml_res, port_sens, stress, bd) -> None:
    out = C.POWERBI_DIR; out.mkdir(parents=True, exist_ok=True)
    bonds = pf.copy()
    bonds = bonds.rename(columns={"PriceChange_Up50bps": "PxChg_YieldDown50", "PriceChange_Dn50bps": "PxChg_YieldUp50", "PriceChange_Up100bps": "PxChg_YieldDown100",
                                  "PriceChange_Dn100bps": "PxChg_YieldUp100", "PriceChange_Up200bps": "PxChg_YieldDown200", "PriceChange_Dn200bps": "PxChg_YieldUp200"})
    bonds["RatingKey"] = bonds["CreditRating"]; bonds["SectorKey"] = bonds["Sector"]; bonds["CurrencyKey"] = bonds["Currency"]; bonds["BucketKey"] = bonds["KeyRateBucket"]
    for c in C.KRD_LABELS:
        bonds[f"KRD_{c}"] = kb[c].values
    for c in ("IssueDate", "MaturityDate", "ValuationDate"):
        bonds[c] = pd.to_datetime(bonds[c]).dt.strftime("%Y-%m-%d")
    bonds.to_csv(out / "Bonds.csv", index=False)
    rating_rank = {r: i + 1 for i, r in enumerate(C.RATING_ORDER)}
    pd.DataFrame({"RatingKey": C.RATING_ORDER, "RatingSort": range(1, len(C.RATING_ORDER) + 1), "RatingGroup": ["Sovereign"] + ["Investment grade - AAA/AA"] * 4 + ["Investment grade - A"] * 2}).to_csv(out / "DimRating.csv", index=False)
    pd.DataFrame({"SectorKey": sorted(pf["Sector"].unique())}).to_csv(out / "DimSector.csv", index=False)
    fx = pf.groupby("Currency")["FX_to_INR"].first().reset_index().rename(columns={"Currency": "CurrencyKey", "FX_to_INR": "FX_to_INR"}); fx.to_csv(out / "DimCurrency.csv", index=False)
    pd.DataFrame({"BucketKey": C.BUCKET_ORDER, "BucketSort": range(1, len(C.BUCKET_ORDER) + 1)}).to_csv(out / "DimBucket.csv", index=False)
    pd.DataFrame({"TenorLabel": C.KRD_LABELS, "Tenor_Years": C.KRD_TENORS, "TenorSort": range(1, 11)}).to_csv(out / "DimTenor.csv", index=False)
    scen.to_csv(out / "MCScenarios.csv", index=False)
    D.load_mc().to_csv(out / "MCScenarios_Provided.csv", index=False)
    yc = D.load_yield_curve(); yc["CurveDate"] = yc["CurveDate"].dt.strftime("%Y-%m-%d"); yc.to_csv(out / "YieldCurve.csv", index=False)
    f = yr["all_fits"].copy(); f["CurveDate"] = f["CurveDate"].dt.strftime("%Y-%m-%d"); f.to_csv(out / "YieldCurveFits.csv", index=False)
    ml_res.to_csv(out / "MLResults.csv", index=False); port_sens.to_csv(out / "MLSensitivity.csv", index=False)
    stress.to_csv(out / "StressScenarios.csv", index=False)
    pd.read_csv(C.TABLE_DIR / "krd_heatmap_rating_x_tenor.csv").melt(id_vars="CreditRating", var_name="TenorLabel", value_name="KRD_Contribution").to_csv(out / "KRDHeatmap.csv", index=False)
    pd.DataFrame({"TenorLabel": C.KRD_LABELS, "KRD_Years": K.portfolio_krd(pf, kb).values}).to_csv(out / "PortfolioKRD.csv", index=False)
    pd.read_csv(C.TABLE_DIR / "ml_feature_importance.csv").melt(id_vars="feature", var_name="Model", value_name="Importance").to_csv(out / "MLFeatureImportance.csv", index=False)


if __name__ == "__main__":
    main(retrain="--retrain" in sys.argv)
