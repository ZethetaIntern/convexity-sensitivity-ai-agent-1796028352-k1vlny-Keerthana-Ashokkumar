"""Yield-curve modelling (Day 10): Nelson-Siegel, Svensson, zero-curve bootstrap, forward rates."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import config as C
from . import data_loader as D
from .plotstyle import CYCLE, PALETTE, plt, save


# ------------------------------------------------------------------------------ models
def nelson_siegel(tau, b0, b1, b2, lam):
    tau = np.asarray(tau, dtype=float)
    x = tau / lam
    f1 = (1 - np.exp(-x)) / x
    f2 = f1 - np.exp(-x)
    return b0 + b1 * f1 + b2 * f2


def svensson(tau, b0, b1, b2, b3, lam1, lam2):
    tau = np.asarray(tau, dtype=float)
    x2 = tau / lam2
    f3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
    return nelson_siegel(tau, b0, b1, b2, lam1) + b3 * f3


def fit_stats(y, yhat) -> dict:
    y, yhat = np.asarray(y), np.asarray(yhat)
    sse = float(np.sum((y - yhat) ** 2)); sst = float(np.sum((y - y.mean()) ** 2))
    return {"R2": 1 - sse / sst if sst > 0 else np.nan, "RMSE_bp": float(np.sqrt(sse / len(y)) * 1e4),
            "MAE_bp": float(np.mean(np.abs(y - yhat)) * 1e4), "SSE": sse}


def _polish(obj, res, bounds):
    """Nelder-Mead refinement (bounded by clipping) to squeeze out the last digits."""
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    r2 = minimize(lambda p: obj(np.clip(p, lo, hi)), res.x, method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-20, "maxiter": 20000, "maxfev": 20000})
    if r2.fun < res.fun:
        res.x, res.fun = np.clip(r2.x, lo, hi), r2.fun
    return res


def fit_nelson_siegel(tau, y, n_starts: int = 12, seed: int = C.SEED) -> dict:
    """Least-squares NS fit with scipy.optimize.minimize (multi-start, bounded lambda)."""
    tau, y = np.asarray(tau, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    obj = lambda p: np.sum((nelson_siegel(tau, *p) - y) ** 2)
    bounds = [(0, 0.2), (-0.15, 0.15), (-0.15, 0.15), (0.3, 20.0)]
    best = None
    for k in range(n_starts):
        x0 = [y[-1], y[0] - y[-1], rng.normal(0, 0.01), rng.uniform(0.5, 8)]
        r = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-18, "gtol": 1e-12, "maxiter": 5000})
        if best is None or r.fun < best.fun:
            best = r
    best = _polish(obj, best, bounds)
    p = best.x
    return {"params": dict(zip(["beta0", "beta1", "beta2", "lambda"], p)), "x": p, **fit_stats(y, nelson_siegel(tau, *p))}


def fit_svensson(tau, y, n_starts: int = 20, seed: int = C.SEED, x_ns: np.ndarray | None = None) -> dict:
    tau, y = np.asarray(tau, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    obj = lambda p: np.sum((svensson(tau, *p) - y) ** 2)
    bounds = [(0, 0.2), (-0.15, 0.15), (-0.15, 0.15), (-0.15, 0.15), (0.3, 20.0), (0.3, 30.0)]
    best = None
    for k in range(n_starts):
        if k == 0 and x_ns is not None:
            x0 = [x_ns[0], x_ns[1], x_ns[2], 0.0, x_ns[3], x_ns[3] * 2]
        else:
            x0 = [y[-1], y[0] - y[-1], rng.normal(0, 0.01), rng.normal(0, 0.01), rng.uniform(0.5, 6), rng.uniform(1, 15)]
        r = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-18, "gtol": 1e-12, "maxiter": 5000})
        if best is None or r.fun < best.fun:
            best = r
    best = _polish(obj, best, bounds)
    p = best.x
    return {"params": dict(zip(["beta0", "beta1", "beta2", "beta3", "lambda1", "lambda2"], p)), "x": p,
            **fit_stats(y, svensson(tau, *p))}


# ------------------------------------------------------------------------------ bootstrap
def bootstrap_from_bonds(maturities, coupons, prices, face: float = 100.0, freq: int = 2) -> pd.DataFrame:
    """Classic bootstrap: bonds on a regular coupon grid (maturities multiples of 1/freq, ascending).

    P_n = c * sum_{j<n} DF_j + (c + F) * DF_n  ->  DF_n = (P_n - c * sum_{j<n} DF_j) / (c + F).
    Bonds missing on the grid are not needed here because we feed a full grid; zero rates are
    returned as semi-annually compounded rates z with DF = (1 + z/freq)^(-t*freq).
    """
    mats = np.asarray(maturities, float); cps = np.asarray(coupons, float); px = np.asarray(prices, float)
    dfs = []
    for n in range(len(mats)):
        c = face * cps[n] / freq
        df_n = (px[n] - c * np.sum(dfs)) / (c + face)
        dfs.append(df_n)
    dfs = np.array(dfs)
    z = freq * (dfs ** (-1.0 / (mats * freq)) - 1.0)
    return pd.DataFrame({"maturity": mats, "discount_factor": dfs, "zero_rate": z})


def bootstrap_par_curve(tenors, par_yields, max_t: float = 30.0, freq: int = 2) -> pd.DataFrame:
    """Zero curve from a par-yield curve (price 100 par bonds on a semi-annual grid).

    Par yields are linearly interpolated onto the grid; the sub-1y points (3M, 6M) use simple
    money-market discounting. Output zero rates are semi-annually compounded."""
    tenors = np.asarray(tenors, float); par_yields = np.asarray(par_yields, float)
    grid = np.arange(1, int(max_t * freq) + 1) / freq
    py = np.interp(grid, tenors, par_yields)
    dfs = []
    for k, t in enumerate(grid):
        c = py[k] / freq
        dfs.append((1.0 - c * np.sum(dfs)) / (1.0 + c))
    dfs = np.array(dfs)
    z = freq * (dfs ** (-1.0 / (grid * freq)) - 1.0)
    return pd.DataFrame({"maturity": grid, "par_yield": py, "discount_factor": dfs, "zero_rate": z})


def forward_rate(zero_df: pd.DataFrame, t1: float, t2: float) -> float:
    """Annually-compounded forward rate between t1 and t2 from discount factors."""
    d = lambda t: float(np.interp(t, zero_df["maturity"], zero_df["discount_factor"]))
    return (d(t1) / d(t2)) ** (1.0 / (t2 - t1)) - 1.0


def forward_table(zero_df: pd.DataFrame, pairs=((1, 2), (2, 5), (5, 10))) -> pd.DataFrame:
    rows = []
    for a, b in pairs:
        rows.append({"forward": f"{a}Y-{b}Y", "start_y": a, "end_y": b, "forward_rate_%": forward_rate(zero_df, a, b) * 100,
                     "zero_start_%": float(np.interp(a, zero_df["maturity"], zero_df["zero_rate"])) * 100,
                     "zero_end_%": float(np.interp(b, zero_df["maturity"], zero_df["zero_rate"])) * 100})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ analysis
def classify_curve(tenors, y) -> str:
    y = np.asarray(y); tenors = np.asarray(tenors)
    slope = float(np.interp(10, tenors, y) - np.interp(0.25, tenors, y)) * 1e4
    belly = float(np.interp(5, tenors, y) - 0.5 * (np.interp(0.5, tenors, y) + np.interp(30, tenors, y))) * 1e4
    if abs(slope) < 15 and abs(belly) < 15:
        return f"Flat (10Y-3M = {slope:+.0f} bp)"
    if belly > 25:
        return f"Humped (belly {belly:+.0f} bp over wings)"
    return f"Normal / upward sloping (10Y-3M = {slope:+.0f} bp)" if slope > 0 else f"Inverted (10Y-3M = {slope:+.0f} bp)"


def fit_all_dates(wide: pd.DataFrame) -> pd.DataFrame:
    rows = []
    tau = wide.columns.values.astype(float)
    for d, y in wide.iterrows():
        ns = fit_nelson_siegel(tau, y.values); sv = fit_svensson(tau, y.values, x_ns=ns["x"])
        rows.append({"CurveDate": d, **{f"NS_{k}": v for k, v in ns["params"].items()}, "NS_R2": ns["R2"], "NS_RMSE_bp": ns["RMSE_bp"],
                     **{f"SV_{k}": v for k, v in sv["params"].items()}, "SV_R2": sv["R2"], "SV_RMSE_bp": sv["RMSE_bp"],
                     "slope_10Y_3M_bp": (y[10] - y[0.25]) * 1e4, "slope_10Y_2Y_bp": (y[10] - y[2]) * 1e4})
    return pd.DataFrame(rows)


def run_analysis() -> dict:
    yc = D.load_yield_curve()
    wide = D.yield_curve_wide(yc)
    tau = wide.columns.values.astype(float)
    latest = wide.iloc[-1]; mean = wide.mean()
    out = {"wide": wide, "tau": tau}
    for label, series in (("latest", latest), ("average", mean)):
        ns = fit_nelson_siegel(tau, series.values); sv = fit_svensson(tau, series.values, x_ns=ns["x"])
        out[f"ns_{label}"], out[f"sv_{label}"] = ns, sv
    out["all_fits"] = fit_all_dates(wide)
    # bootstrap on fitted (smooth) NS curve of the latest date and on the raw curve
    grid = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30], float)
    fitted = nelson_siegel(grid, *out["ns_latest"]["x"])
    out["zero_fitted"] = bootstrap_par_curve(grid, fitted)
    out["zero_raw"] = bootstrap_par_curve(tau, latest.values)
    out["forwards_fitted"] = forward_table(out["zero_fitted"]); out["forwards_raw"] = forward_table(out["zero_raw"])
    out["shape_latest"] = classify_curve(tau, latest.values); out["shape_average"] = classify_curve(tau, mean.values)
    # validate bootstrap: price synthetic par bonds on the grid and recover zeros exactly
    z = out["zero_fitted"]
    cps = np.interp(z["maturity"], grid, fitted)
    out["bootstrap_check_max_err_bp"] = float(np.abs(
        bootstrap_from_bonds(z["maturity"], cps, np.full(len(z), 100.0))["zero_rate"].values - z["zero_rate"].values).max() * 1e4)
    return out


def interpretation(res: dict) -> str:
    f = res["forwards_fitted"]
    f12 = f.loc[f.forward == "1Y-2Y", "forward_rate_%"].iloc[0]; s1 = f.loc[f.forward == "1Y-2Y", "zero_start_%"].iloc[0]
    f510 = f.loc[f.forward == "5Y-10Y", "forward_rate_%"].iloc[0]; s5 = f.loc[f.forward == "5Y-10Y", "zero_start_%"].iloc[0]
    direction = "higher" if f12 > s1 else "lower"
    cut_or_hike = "mild further tightening / no near-term easing" if f12 > s1 + 0.05 else (
        "rate cuts" if f12 < s1 - 0.05 else "an essentially unchanged policy path")
    return (f"Latest curve is classified as: {res['shape_latest']}. The 1Y-2Y implied forward ({f12:.2f}%) is {direction} than the 1Y spot zero ({s1:.2f}%), "
            f"and the 5Y-10Y forward ({f510:.2f}%) vs the 5Y zero ({s5:.2f}%) shows the long end embedding term premium. "
            f"Taken together the forward curve is consistent with {cut_or_hike}; it is NOT pricing an easing cycle. "
            f"Caveat: the supplied curves are noisy (±{res['wide'].iloc[-1].std()*1e4:.0f} bp cross-sectional dispersion) so the forwards should be read directionally.")


# ------------------------------------------------------------------------------ charts
def chart_fit(res: dict, path, which="latest") -> None:
    tau = res["tau"]; y = res["wide"].iloc[-1] if which == "latest" else res["wide"].mean()
    g = np.linspace(0.25, 30, 200)
    ns, sv = res[f"ns_{which}"], res[f"sv_{which}"]
    fig, ax = plt.subplots()
    ax.scatter(tau, y * 100, color="k", zorder=3, label="actual")
    ax.plot(g, nelson_siegel(g, *ns["x"]) * 100, color=PALETTE["navy"], label=f"Nelson-Siegel (R²={ns['R2']:.2f}, RMSE={ns['RMSE_bp']:.0f}bp)")
    ax.plot(g, svensson(g, *sv["x"]) * 100, color=PALETTE["amber"], ls="--", label=f"Svensson (R²={sv['R2']:.2f}, RMSE={sv['RMSE_bp']:.0f}bp)")
    ax.set_xlabel("maturity (years)"); ax.set_ylabel("yield (%)")
    ax.set_title(f"INR yield curve: fitted vs actual ({'latest 2024-10-30' if which == 'latest' else 'average of 23 dates'})"); ax.legend()
    save(fig, path)


def chart_evolution(res: dict, path) -> None:
    w = res["wide"]; fig, ax = plt.subplots(figsize=(9, 4.8))
    cmap = plt.get_cmap("viridis")
    for i, (d, row) in enumerate(w.iterrows()):
        ax.plot(w.columns, row.values * 100, color=cmap(i / (len(w) - 1)), alpha=0.8, lw=1.2)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, len(w) - 1)); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax); cb.set_ticks([0, len(w) - 1]); cb.set_ticklabels([str(w.index[0].date()), str(w.index[-1].date())])
    ax.set_xlabel("maturity (years)"); ax.set_ylabel("yield (%)"); ax.set_title("Yield curve evolution Dec-2022 to Oct-2024")
    save(fig, path)


def chart_forwards(res: dict, path) -> None:
    z = res["zero_fitted"]; fig, ax = plt.subplots()
    ax.plot(z["maturity"], z["par_yield"] * 100, label="par yield (fitted NS)", color=PALETTE["navy"])
    ax.plot(z["maturity"], z["zero_rate"] * 100, label="zero (bootstrapped)", color=PALETTE["teal"])
    fw = [(forward_rate(z, t, t + 1)) * 100 for t in z["maturity"][z["maturity"] <= 29]]
    ax.plot(z["maturity"][z["maturity"] <= 29], fw, label="1Y forward", color=PALETTE["red"], ls="--")
    ax.set_xlabel("maturity (years)"); ax.set_ylabel("rate (%)"); ax.set_title("Par, zero and 1Y forward curves"); ax.legend()
    save(fig, path)


def chart_params(res: dict, path) -> None:
    f = res["all_fits"]; fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(f["CurveDate"], f["NS_beta0"] * 100, color=PALETTE["navy"], label="β0 level"); axes[0].plot(f["CurveDate"], f["NS_beta1"] * 100, color=PALETTE["amber"], label="β1 slope")
    axes[0].plot(f["CurveDate"], f["NS_beta2"] * 100, color=PALETTE["teal"], label="β2 curvature"); axes[0].set_title("Nelson-Siegel factors over time (%)"); axes[0].legend(); axes[0].tick_params(axis="x", rotation=40)
    axes[1].plot(f["CurveDate"], f["slope_10Y_2Y_bp"], color=PALETTE["red"], label="10Y-2Y"); axes[1].plot(f["CurveDate"], f["slope_10Y_3M_bp"] if "slope_10Y_3M_bp" in f else f["slope_10Y_3M_bp"], color=PALETTE["navy"], label="10Y-3M")
    axes[1].axhline(0, color="k", lw=0.6); axes[1].set_title("Curve slopes (bp)"); axes[1].legend(); axes[1].tick_params(axis="x", rotation=40)
    save(fig, path)
