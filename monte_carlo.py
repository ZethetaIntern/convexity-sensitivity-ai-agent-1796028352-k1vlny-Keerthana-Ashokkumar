"""Monte Carlo engine for yield-curve scenarios (Days 5-6).

``BondRiskMC`` generates correlated parallel / twist / butterfly factor scenarios (Cholesky) and
values the portfolio three ways:

* ``dur_conv``  - duration + convexity approximation on the parallel factor (brief's class, Day 5)
* ``krd``       - key-rate-duration linear P&L on the full curve move + parallel convexity term (Day 6)
* ``full``      - exact repricing of every bond on every scenario (benchmark)

Factor definitions (decimal yield changes at each key-rate node tau_i):
    shift_i = parallel + twist * L_twist(tau_i) + butterfly * L_fly(tau_i)
    L_twist: -1 at 3M, 0 at 5Y, +1 at 30Y (piece-wise linear)   -> +twist = steepening
    L_fly  : +1 at 5Y (belly), -1 at the wings                   -> +fly   = belly up / wings down
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .bond_pricing import cash_flows
from .key_rate_duration import NODES, node_weights
from .plotstyle import PALETTE, plt, save

PIVOT = 5.0


def twist_loading(nodes: np.ndarray = NODES) -> np.ndarray:
    n = np.asarray(nodes, dtype=float)
    return np.where(n >= PIVOT, (n - PIVOT) / (n.max() - PIVOT), (n - PIVOT) / (PIVOT - n.min()))


def fly_loading(nodes: np.ndarray = NODES) -> np.ndarray:
    return 1.0 - 2.0 * np.abs(twist_loading(nodes))


def factor_node_shifts(parallel, twist, butterfly) -> np.ndarray:
    """(S,) factor arrays (decimal) -> (S, 10) key-rate node shifts (decimal)."""
    p, t, b = (np.atleast_1d(np.asarray(x, dtype=float)) for x in (parallel, twist, butterfly))
    return p[:, None] + t[:, None] * twist_loading()[None, :] + b[:, None] * fly_loading()[None, :]


class _CashflowPanel:
    """Padded cash-flow matrices for vectorised full repricing."""

    def __init__(self, pf: pd.DataFrame):
        rows = [cash_flows(b.FaceValue, b.CouponRate, b.YearsToMaturity, b.CouponFrequency) for b in pf.itertuples(index=False)]
        k = max(len(t) for t, _ in rows)
        B = len(rows)
        self.tau = np.ones((B, k)); self.cf = np.zeros((B, k)); self.mask = np.zeros((B, k), dtype=bool)
        for i, (t, c) in enumerate(rows):
            self.tau[i, :len(t)] = t; self.cf[i, :len(c)] = c; self.mask[i, :len(t)] = True
        self.freq = pf["CouponFrequency"].values.astype(float)[:, None]
        self.y = pf["YieldToMaturity"].values[:, None]
        self.w = node_weights(self.tau.ravel() / np.repeat(self.freq.ravel(), k)).reshape(B, k, len(NODES))
        self.p0 = self._price(np.zeros((1, len(NODES))))[0]

    def _price(self, node_shifts: np.ndarray, chunk: int = 100) -> np.ndarray:
        """(S, 10) node shifts -> (S, B) dirty prices per face."""
        out = []
        for s in range(0, len(node_shifts), chunk):
            ns = node_shifts[s:s + chunk]
            shift = np.einsum("sn,bkn->sbk", ns, self.w)
            r = (self.y[None] + shift) / self.freq[None]
            pv = self.cf[None] / (1.0 + r) ** self.tau[None]
            out.append((pv * self.mask[None]).sum(axis=2))
        return np.vstack(out)

    def pnl_matrix(self, node_shifts: np.ndarray, mv: np.ndarray) -> np.ndarray:
        """(S, B) P&L in INR per bond for each scenario."""
        return mv[None, :] * (self._price(node_shifts) / self.p0[None, :] - 1.0)


class BondRiskMC:
    def __init__(self, portfolio_df: pd.DataFrame, n_sims: int = 1000, seed: int = C.SEED):
        self.pf = portfolio_df.reset_index(drop=True)
        self.n = int(n_sims)
        self.seed = seed
        self.mv = self.pf["MarketValue_INR"].values.astype(float)
        self.total_mv = float(self.mv.sum())
        w = self.mv / self.total_mv
        self.port_dur = float((w * self.pf["ModDur_calc"]).sum())
        self.port_conv = float((w * self.pf["Convexity_calc"]).sum())
        self._panel = None
        self.krd = None
        self.pnl: dict[str, np.ndarray] = {}
        self.bond_pnl: np.ndarray | None = None

    # -------------------------------------------------------------------- scenarios
    def generate_scenarios(self, vol_p=C.VOL_PARALLEL, vol_t=C.VOL_TWIST, vol_b=C.VOL_BUTTERFLY,
                           corr=None, dist: str = "normal", df_t: int = 5, parallel_only: bool = False):
        """Correlated factor draws via Cholesky. Vols are annual 1-sigma in decimal (0.01 = 100bps)."""
        rng = np.random.default_rng(self.seed)
        corr = np.array(C.FACTOR_CORR if corr is None else corr, dtype=float)
        L = np.linalg.cholesky(corr)
        if dist == "t":  # fat tails, rescaled to unit variance
            z = rng.standard_t(df_t, size=(self.n, 3)) / np.sqrt(df_t / (df_t - 2))
        else:
            z = rng.standard_normal((self.n, 3))
        f = z @ L.T * np.array([vol_p, vol_t, vol_b])
        if parallel_only:
            f[:, 1:] = 0.0
        self.parallel, self.twist, self.butterfly = f[:, 0], f[:, 1], f[:, 2]
        self.vols = (vol_p, vol_t, vol_b)
        self.corr = corr
        self.pnl, self.bond_pnl = {}, None
        return self

    def node_shifts(self) -> np.ndarray:
        return factor_node_shifts(self.parallel, self.twist, self.butterfly)

    # -------------------------------------------------------------------- P&L
    def _ensure_panel(self):
        if self._panel is None:
            self._panel = _CashflowPanel(self.pf)
        if self.krd is None:
            from .key_rate_duration import bond_krd_matrix, portfolio_krd
            self.krd_bonds = bond_krd_matrix(self.pf)
            self.krd = portfolio_krd(self.pf, self.krd_bonds).values

    def compute_pnl(self, method: str = "full") -> np.ndarray:
        if method == "dur_conv":
            dy = self.parallel
            pnl = -self.port_dur * dy * self.total_mv + 0.5 * self.port_conv * dy ** 2 * self.total_mv
            self.pnl["dur_only"] = -self.port_dur * dy * self.total_mv
            self.pnl["convexity_effect"] = 0.5 * self.port_conv * dy ** 2 * self.total_mv
        elif method == "krd":
            self._ensure_panel()
            ns = self.node_shifts()
            lin = -(ns @ self.krd) * self.total_mv
            equiv = (ns @ self.krd) / self.krd.sum()
            pnl = lin + 0.5 * self.port_conv * equiv ** 2 * self.total_mv
        elif method == "full":
            self._ensure_panel()
            self.bond_pnl = self._panel.pnl_matrix(self.node_shifts(), self.mv)
            pnl = self.bond_pnl.sum(axis=1)
        else:
            raise ValueError(method)
        self.pnl[method] = pnl
        return pnl

    def compute_all(self):
        for m in ("dur_conv", "krd", "full"):
            self.compute_pnl(m)
        return self

    # -------------------------------------------------------------------- risk measures
    def var(self, conf: float = 0.95, method: str = "full") -> float:
        """VaR as a (negative) P&L percentile, like the brief's class; use ``-var`` for loss."""
        return float(np.percentile(self.pnl[method], (1 - conf) * 100))

    def cvar(self, conf: float = 0.95, method: str = "full") -> float:
        x = self.pnl[method]
        v = np.percentile(x, (1 - conf) * 100)
        return float(x[x <= v].mean())

    def summary(self, method: str = "full") -> dict:
        x = self.pnl[method]
        return {"method": method, "n_sims": self.n, "mean_pnl": float(x.mean()), "std_pnl": float(x.std(ddof=1)),
                "VaR95": -self.var(.95, method), "VaR99": -self.var(.99, method),
                "CVaR95": -self.cvar(.95, method), "CVaR99": -self.cvar(.99, method),
                "max_loss": float(-x.min()), "max_gain": float(x.max()),
                "VaR95_pct_mv": -self.var(.95, method) / self.total_mv * 100, "VaR99_pct_mv": -self.var(.99, method) / self.total_mv * 100,
                "skew": float(stats.skew(x)), "excess_kurtosis": float(stats.kurtosis(x))}

    # -------------------------------------------------------------------- analytical benchmarks
    def parametric_var(self, conf: float = 0.95, three_factor: bool = True) -> float:
        """Delta-normal VaR (loss, INR) on the annual factor vols."""
        z = stats.norm.ppf(conf)
        vp, vt, vb = self.vols
        if not three_factor:
            return z * self.total_mv * self.port_dur * vp
        self._ensure_panel()
        a = np.array([self.krd.sum(), self.krd @ twist_loading(), self.krd @ fly_loading()])
        cov = self.corr * np.outer([vp, vt, vb], [vp, vt, vb])
        return float(z * self.total_mv * np.sqrt(a @ cov @ a))

    def component_es(self, group_col: str, conf: float = 0.95) -> pd.DataFrame:
        """Expected-shortfall contribution by group (additive; sums to portfolio CVaR)."""
        if self.bond_pnl is None:
            self.compute_pnl("full")
        tot = self.bond_pnl.sum(axis=1)
        tail = tot <= np.percentile(tot, (1 - conf) * 100)
        contrib = -self.bond_pnl[tail].mean(axis=0)
        df = pd.DataFrame({group_col: self.pf[group_col].values, "ES_contrib": contrib}).groupby(group_col, as_index=False).sum()
        df["share_%"] = df["ES_contrib"] / df["ES_contrib"].sum() * 100
        return df.sort_values("ES_contrib", ascending=False)

    def to_frame(self) -> pd.DataFrame:
        full = self.pnl.get("full", self.compute_pnl("full"))
        dc = self.pnl.get("dur_conv", self.compute_pnl("dur_conv"))
        return pd.DataFrame({
            "ScenarioID": np.arange(1, self.n + 1), "ParallelShift_bps": self.parallel * 1e4, "TwistFactor_bps": self.twist * 1e4,
            "ButterflyFactor_bps": self.butterfly * 1e4, "PnL_DurationEffect_INR": self.pnl["dur_only"],
            "PnL_ConvexityEffect_INR": self.pnl["convexity_effect"], "PnL_DurConv_INR": dc,
            "PnL_KRD_INR": self.pnl.get("krd", self.compute_pnl("krd")), "PnL_FullReprice_INR": full,
            "PnL_Pct": full / self.total_mv * 100})


# ---------------------------------------------------------------------------------------------
# Experiments required by the brief
# ---------------------------------------------------------------------------------------------
def compare_models(pf: pd.DataFrame, n: int = 1000, seed: int = C.SEED) -> tuple[pd.DataFrame, BondRiskMC, BondRiskMC]:
    """Parallel-only vs 3-factor correlated model (Day 6)."""
    mc1 = BondRiskMC(pf, n, seed).generate_scenarios(parallel_only=True, corr=np.eye(3)); mc1.compute_all()
    mc3 = BondRiskMC(pf, n, seed).generate_scenarios(); mc3.compute_all()
    rows = []
    for label, mc, tf in (("Parallel-only (full repricing)", mc1, False), ("3-factor correlated (full repricing)", mc3, True)):
        s = mc.summary("full")
        rows.append({"model": label, "VaR95": s["VaR95"], "VaR99": s["VaR99"], "CVaR95": s["CVaR95"], "CVaR99": s["CVaR99"],
                     "max_loss": s["max_loss"], "max_gain": s["max_gain"], "parametric_VaR95": mc.parametric_var(.95, tf),
                     "parametric_VaR99": mc.parametric_var(.99, tf)})
    s = mc3.summary("dur_conv")
    rows.append({"model": "Parallel-factor D+C on 3-factor scenarios (ignores twist/fly)", "VaR95": s["VaR95"], "VaR99": s["VaR99"],
                 "CVaR95": s["CVaR95"], "CVaR99": s["CVaR99"], "max_loss": s["max_loss"], "max_gain": s["max_gain"],
                 "parametric_VaR95": mc3.parametric_var(.95, False), "parametric_VaR99": mc3.parametric_var(.99, False)})
    s = mc3.summary("krd")
    rows.append({"model": "KRD-linear + convexity on 3-factor scenarios", "VaR95": s["VaR95"], "VaR99": s["VaR99"], "CVaR95": s["CVaR95"],
                 "CVaR99": s["CVaR99"], "max_loss": s["max_loss"], "max_gain": s["max_gain"],
                 "parametric_VaR95": mc3.parametric_var(.95, True), "parametric_VaR99": mc3.parametric_var(.99, True)})
    return pd.DataFrame(rows), mc1, mc3


def twist_vol_sensitivity(pf: pd.DataFrame, twist_vols_bps=(3, 5, 7, 10, 20, 30, 50, 75, 100), n: int = 5000, seed: int = C.SEED) -> pd.DataFrame:
    rows = []
    for tv in twist_vols_bps:
        mc = BondRiskMC(pf, n, seed).generate_scenarios(vol_t=tv / 1e4); mc.compute_pnl("full")
        s = mc.summary("full")
        rows.append({"twist_vol_bps": tv, "VaR95": s["VaR95"], "VaR99": s["VaR99"], "CVaR95": s["CVaR95"], "parametric_VaR95": mc.parametric_var(.95)})
    return pd.DataFrame(rows)


def extreme_scenarios(mc: BondRiskMC, threshold_bps: float = 150) -> pd.DataFrame:
    """Duration-only vs duration+convexity vs full repricing for |parallel| > threshold."""
    mc.compute_all()
    m = np.abs(mc.parallel * 1e4) > threshold_bps
    d = pd.DataFrame({"parallel_bps": mc.parallel[m] * 1e4, "dur_only": mc.pnl["dur_only"][m], "dur_conv": mc.pnl["dur_conv"][m],
                      "full": mc.pnl["full"][m]})
    d["err_dur_only"] = d["dur_only"] - d["full"]; d["err_dur_conv"] = d["dur_conv"] - d["full"]
    return d.sort_values("parallel_bps")


STRESS_MATRIX = [  # Part A6.3: (name, parallel bp, twist bp, butterfly bp)
    ("Base Case", 0, 0, 0), ("RBI Hike (Expected)", 25, 0, 0), ("RBI Surprise Hike", 50, -20, 5),
    ("Global Risk-Off", 75, 30, -10), ("Dovish Pivot", -75, -20, 5), ("Credit Crisis", 100, 50, -20),
    ("Stagflation", 150, 25, 10), ("Black Swan", 300, 75, -30)]


def stress_test_matrix(pf: pd.DataFrame) -> pd.DataFrame:
    mc = BondRiskMC(pf, 1)
    mc._ensure_panel()
    rows = []
    for name, p, t, b in STRESS_MATRIX:
        ns = factor_node_shifts([p / 1e4], [t / 1e4], [b / 1e4])
        full = mc._panel.pnl_matrix(ns, mc.mv).sum()
        lin = -(ns @ mc.krd)[0] * mc.total_mv
        dc = -mc.port_dur * p / 1e4 * mc.total_mv + 0.5 * mc.port_conv * (p / 1e4) ** 2 * mc.total_mv
        rows.append({"scenario": name, "parallel_bps": p, "twist_bps": t, "butterfly_bps": b, "PnL_dur_conv_parallel_only": dc,
                     "PnL_KRD_linear": lin, "PnL_full_reprice": full, "PnL_pct": full / mc.total_mv * 100})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------------------------
def chart_pnl_distribution(mc: BondRiskMC, path, method="full", title="Monte Carlo P&L distribution") -> None:
    x = mc.pnl[method] / 1e6
    fig, ax = plt.subplots()
    ax.hist(x, bins=50, color=PALETTE["navy"], alpha=0.85, edgecolor="white")
    for conf, col in ((.95, PALETTE["amber"]), (.99, PALETTE["red"])):
        v = mc.var(conf, method) / 1e6
        ax.axvline(v, color=col, lw=2, ls="--", label=f"VaR {int(conf*100)}% = {abs(v):.2f}m")
    ax.axvline(-mc.cvar(.95, method) / -1e6 if False else mc.cvar(.95, method) / 1e6, color=PALETTE["purple"], lw=2, ls=":",
               label=f"CVaR 95% = {abs(mc.cvar(.95, method))/1e6:.2f}m")
    ax.set_xlabel("scenario P&L (INR million)"); ax.set_ylabel("frequency"); ax.set_title(title); ax.legend()
    save(fig, path)


def chart_qq(mc: BondRiskMC, path, method="full") -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5))
    (osm, osr), (slope, intercept, r) = stats.probplot(mc.pnl[method], dist="norm")
    ax.scatter(osm, osr / 1e6, s=8, color=PALETTE["navy"]); ax.plot(osm, (slope * osm + intercept) / 1e6, color=PALETTE["red"])
    ax.set_title(f"QQ plot of P&L vs normal (R = {r:.3f})"); ax.set_xlabel("theoretical quantiles"); ax.set_ylabel("P&L (INR m)")
    save(fig, path)


def chart_scatter(mc: BondRiskMC, path) -> None:
    fig, ax = plt.subplots()
    ax.scatter(mc.parallel * 1e4, mc.pnl["full"] / 1e6, s=8, alpha=0.5, color=PALETTE["teal"], label="full repricing")
    xs = np.linspace(mc.parallel.min(), mc.parallel.max(), 100)
    ax.plot(xs * 1e4, (-mc.port_dur * xs + 0.5 * mc.port_conv * xs ** 2) * mc.total_mv / 1e6, color=PALETTE["red"], label="duration + convexity")
    ax.set_xlabel("parallel shift (bps)"); ax.set_ylabel("P&L (INR m)"); ax.set_title("P&L vs parallel yield change"); ax.legend()
    save(fig, path)


def chart_dur_vs_conv(ext: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots()
    ax.scatter(ext["parallel_bps"], ext["err_dur_only"] / 1e6, s=14, color=PALETTE["red"], label="duration only")
    ax.scatter(ext["parallel_bps"], ext["err_dur_conv"] / 1e6, s=14, color=PALETTE["teal"], label="duration + convexity")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("parallel shift (bps), |shift| > 150"); ax.set_ylabel("approximation error vs full repricing (INR m)")
    ax.set_title("Extreme scenarios: why convexity matters"); ax.legend()
    save(fig, path)


def chart_var_compare(tbl: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    t = tbl.iloc[:2]
    x = np.arange(len(t)); w = 0.2
    for i, (col, lab) in enumerate((("VaR95", "VaR 95%"), ("VaR99", "VaR 99%"), ("CVaR95", "CVaR 95%"), ("CVaR99", "CVaR 99%"))):
        b = ax.bar(x + (i - 1.5) * w, t[col] / 1e6, w, label=lab); ax.bar_label(b, fmt="%.2f", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(["Parallel-only", "3-factor correlated"]); ax.set_ylabel("loss (INR m)")
    ax.set_title("Parallel-only vs 3-factor Monte Carlo risk"); ax.legend(ncol=4)
    save(fig, path)


def chart_twist_sensitivity(s: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots()
    ax.plot(s["twist_vol_bps"], s["VaR95"] / 1e6, marker="o", color=PALETTE["navy"], label="MC VaR 95%")
    ax.plot(s["twist_vol_bps"], s["VaR99"] / 1e6, marker="o", color=PALETTE["red"], label="MC VaR 99%")
    ax.plot(s["twist_vol_bps"], s["parametric_VaR95"] / 1e6, ls="--", color=PALETTE["grey"], label="parametric VaR 95%")
    ax.set_xlabel("twist volatility (bps, annual)"); ax.set_ylabel("loss (INR m)"); ax.set_title("VaR sensitivity to twist volatility"); ax.legend()
    save(fig, path)
