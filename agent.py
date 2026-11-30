"""ConvexityAgent - the "AI agent" front-end of the project.

It is a tool-using, rule-based analyst: it parses a question (e.g. "what happens if RBI hikes 75 bps?",
"steepening", "VaR", "hedge 90% of DV01"), calls the analytics tools (pricing, KRD, Monte Carlo,
hedging, ML sensitivity) and answers with numbers + plain-language commentary.
No external API or key is needed (nothing secret can be leaked), and every number is reproducible.

CLI:  python -m src.agent "what if yields rise 100 bps?"      |   python -m src.agent --brief
"""
from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd

from . import config as C
from . import portfolio_analytics as PA
from .key_rate_duration import bond_krd_matrix, key_rate_duration, portfolio_krd
from .monte_carlo import BondRiskMC, factor_node_shifts

# Illustrative policy limits (editable) expressed as % of portfolio market value
LIMITS = {"VaR95_pct_mv": 7.0, "VaR99_pct_mv": 10.0, "DV01_bp_of_mv": 4.5, "max_single_bucket_krd_share_pct": 30.0}


class ConvexityAgent:
    def __init__(self, pf: pd.DataFrame | None = None, n_sims: int = 5000):
        self.pf = PA.prepare() if pf is None else pf
        self.m = PA.portfolio_metrics(self.pf, "calc")
        self.krd_bonds = bond_krd_matrix(self.pf)
        self.krd = portfolio_krd(self.pf, self.krd_bonds)
        self.mc = BondRiskMC(self.pf, n_sims).generate_scenarios(); self.mc.compute_all()

    # ---------------------------------------------------------------- tools
    def tool_snapshot(self) -> str:
        m = self.m
        return (f"**Portfolio snapshot** - MV INR {m['total_mv_inr']:,.0f} ({m['n_bonds']} bonds), modified duration {m['mod_duration']:.2f}y, "
                f"convexity {m['convexity']:.1f}, DV01 INR {m['dv01_inr']:,.0f}/bp, weighted YTM {m['wtd_ytm']:.2%}.")

    def tool_parallel(self, bps: float) -> str:
        p = PA.price_impact(self.pf, bps); full = PA.full_reprice_parallel(self.pf, bps)
        why = ("convexity cushions the loss" if bps > 0 else "convexity adds to the gain") if abs(bps) >= 50 else "convexity is negligible for such a small move"
        return (f"**Parallel {bps:+.0f} bp** - duration effect INR {p['pnl_duration']:,.0f}, convexity effect INR {p['pnl_convexity']:,.0f}, "
                f"total INR {p['pnl_total']:,.0f} ({p['pnl_pct']:+.2f}%). Exact repricing: INR {full:,.0f} ({full / self.m['total_mv_inr'] * 100:+.2f}%). "
                f"Duration-only would be off by INR {p['pnl_duration'] - full:,.0f}; {why}.")

    def tool_curve(self, name: str) -> str:
        presets = {"steepen": (0, 50, 0), "flatten": (0, -50, 0), "invert": (50, -75, 0), "butterfly": (0, 0, 30)}
        p, t, b = presets[name]
        ns = factor_node_shifts([p / 1e4], [t / 1e4], [b / 1e4])
        lin = float(-(ns @ self.krd.values)[0] * self.m["total_mv_inr"])
        full = float(self.mc._panel.pnl_matrix(ns, self.mc.mv).sum()) if self.mc._panel is not None else lin
        return (f"**{name.capitalize()} (parallel {p:+d}, twist {t:+d}, butterfly {b:+d} bp)** - KRD P&L INR {lin:,.0f}, exact repricing INR {full:,.0f} "
                f"({full / self.m['total_mv_inr'] * 100:+.2f}%). Portfolio KRD profile is {self._shape()}; a single duration number cannot see this.")

    def _shape(self) -> str:
        from .key_rate_duration import classify_shape
        s = classify_shape(self.krd)
        return f"{s['classification'].lower()} (short {s['short_share']:.0%}, belly {s['belly_share']:.0%}, long {s['long_share']:.0%})"

    def tool_var(self) -> str:
        s = self.mc.summary("full"); pv = self.mc.parametric_var(.95)
        return (f"**Monte Carlo risk ({self.mc.n:,} correlated 3-factor scenarios, 1-year horizon)** - VaR95 INR {s['VaR95']:,.0f} ({s['VaR95_pct_mv']:.1f}% of MV), "
                f"VaR99 INR {s['VaR99']:,.0f}, CVaR95 INR {s['CVaR95']:,.0f}, CVaR99 INR {s['CVaR99']:,.0f}. Parametric (delta-normal) VaR95 = INR {pv:,.0f}; "
                f"the MC figure is lower by {(pv - s['VaR95']) / pv:.1%} because positive convexity cushions losses.")

    def hedge(self, reduction: float = 0.9, tenor: float = 10.0) -> dict:
        port_kr = self.krd.values * self.m["total_mv_inr"] * 1e-4        # INR per bp at each node
        c = float(np.interp(tenor, [3, 5, 7, 10], [0.0715, 0.0725, 0.0740, 0.0760]))  # approx par swap rate (curve data)
        krd_sw = key_rate_duration(100, c, c, tenor)
        notional = reduction * port_kr.sum() / (krd_sw.sum() * 1e-4)
        resid = port_kr - notional * krd_sw * 1e-4
        return {"notional": notional, "swap_rate": c, "dv01_before": port_kr.sum(), "dv01_after": resid.sum(),
                "residual_krd_dv01": pd.Series(resid, index=C.KRD_LABELS), "max_residual_node": C.KRD_LABELS[int(np.abs(resid).argmax())],
                "gross_key_rate_risk_after": float(np.abs(resid).sum())}

    def tool_hedge(self, reduction: float = 0.9) -> str:
        h = self.hedge(reduction)
        return (f"**Hedge ({reduction:.0%} DV01 reduction with a {10}Y pay-fixed swap)** - notional INR {h['notional']:,.0f} at ~{h['swap_rate']:.2%}. DV01 falls from INR {h['dv01_before']:,.0f} to "
                f"INR {h['dv01_after']:,.0f}. A single 10Y hedge leaves curve risk: the largest residual key-rate DV01 is at {h['max_residual_node']} "
                f"and gross residual key-rate risk is INR {h['gross_key_rate_risk_after']:,.0f}/bp, so add a 20Y/3Y overlay if curve limits are tight.")

    def tool_convexity(self) -> str:
        m = self.m; tops = self.pf.assign(c=self.pf["Weight"] * self.pf["Convexity_calc"]).sort_values("c", ascending=False).head(3)
        return (f"**Convexity** - portfolio convexity {m['convexity']:.1f}. It adds INR {0.5 * m['convexity'] * 0.01 ** 2 * m['total_mv_inr']:,.0f} to a 100bp move "
                f"({0.5 * m['convexity'] * 0.01 ** 2 * 100:.2f}% of MV). Top convexity contributors: " + ", ".join(f"{b.BondID} ({b.Issuer}, {b.YearsToMaturity:.0f}y)" for b in tops.itertuples()) + ". "
                f"{int(self.pf['IsCallable'].sum())} callable bonds can show negative convexity when yields fall below the coupon.")

    def limit_check(self) -> pd.DataFrame:
        s = self.mc.summary("full"); k = self.krd / self.krd.sum() * 100
        rows = [("VaR95 % of MV", s["VaR95_pct_mv"], LIMITS["VaR95_pct_mv"]), ("VaR99 % of MV", s["VaR99_pct_mv"], LIMITS["VaR99_pct_mv"]),
                ("DV01 (bp of MV)", self.m["dv01_inr"] / self.m["total_mv_inr"] * 1e4, LIMITS["DV01_bp_of_mv"]),
                ("Largest KRD bucket share %", float(k.max()), LIMITS["max_single_bucket_krd_share_pct"])]
        return pd.DataFrame([{"metric": n, "value": v, "limit": l, "status": "BREACH" if v > l else "OK"} for n, v, l in rows])

    # ---------------------------------------------------------------- language layer
    def ask(self, question: str) -> str:
        q = question.lower()
        m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(?:bps|bp|basis)", q)
        out = []
        for key in ("steepen", "flatten", "invert", "butterfly"):
            if key in q:
                out.append(self.tool_curve(key))
        if m:
            bps = float(m.group(1))
            if bps > 0 and re.search(r"cut|fall|drop|rally|decline|lower|down", q) and not m.group(1).startswith("+"):
                bps = -bps
            out.append(self.tool_parallel(bps))
        if "hedge" in q:
            pct = re.search(r"(\d+)\s*%", q); out.append(self.tool_hedge(int(pct.group(1)) / 100 if pct else 0.9))
        if re.search(r"\bvar\b|cvar|shortfall|risk", q):
            out.append(self.tool_var())
        if "convex" in q:
            out.append(self.tool_convexity())
        if not out:
            out = [self.tool_snapshot(), "Try: 'yields rise 100 bps', 'steepening', 'VaR', 'hedge 90%', 'convexity'."]
        return "\n\n".join(out)

    def daily_brief(self) -> str:
        lim = self.limit_check()
        lines = ["# Daily Fixed-Income Risk Brief (auto-generated by ConvexityAgent)", "", self.tool_snapshot(), "",
                 "## Risk limits (illustrative, editable in agent.LIMITS)", lim.round(2).to_markdown(index=False), "",
                 "## Stress tests", self.tool_parallel(+50), "", self.tool_parallel(+100), "", self.tool_parallel(-100), "",
                 self.tool_curve("steepen"), "", self.tool_curve("flatten"), "", "## Tail risk", self.tool_var(), "", "## Convexity", self.tool_convexity(), "",
                 "## Recommended action", self.tool_hedge(0.5)]
        return "\n".join(lines)


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    agent = ConvexityAgent()
    if argv and argv[0] == "--brief":
        print(agent.daily_brief())
    else:
        print(agent.ask(" ".join(argv) if argv else "snapshot"))


if __name__ == "__main__":
    main()
