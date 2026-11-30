"""Central configuration: paths (no hard-coded absolute paths), seeds and constants.

All paths are derived from the location of this file, or can be overridden with the
environment variables ``BRL_DATA_DIR`` and ``BRL_OUT_DIR``.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("BRL_DATA_DIR", ROOT / "data"))
OUT_DIR = Path(os.environ.get("BRL_OUT_DIR", ROOT / "outputs"))
CHART_DIR = OUT_DIR / "charts"
TABLE_DIR = OUT_DIR / "tables"
MODEL_DIR = OUT_DIR / "models"
POWERBI_DIR = ROOT / "powerbi" / "data"

PORTFOLIO_CSV = DATA_DIR / "bond_portfolio_data.csv"
YIELD_CURVE_CSV = DATA_DIR / "yield_curve_history.csv"
MC_CSV = DATA_DIR / "monte_carlo_scenarios.csv"

SEED = 42

# The 10 key-rate tenor points used for KRD (Day 4 of the brief)
KRD_TENORS = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0]
KRD_LABELS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]

# Standard 11 INR curve tenors (Part A5.2)
CURVE_TENORS = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30]

# Z-scores used for parametric VaR
Z95 = 1.6448536269514722
Z99 = 2.3263478740408408

# Annual 1-sigma yield-factor volatilities (decimal) - match the brief and the provided MC file
VOL_PARALLEL = 0.0100   # 100 bps
VOL_TWIST = 0.0050      # 50 bps
VOL_BUTTERFLY = 0.0030  # 30 bps

# Correlation structure required by Day 6 of the brief
FACTOR_CORR = [
    [1.0, -0.3, 0.1],
    [-0.3, 1.0, 0.2],
    [0.1, 0.2, 1.0],
]

RATING_ORDER = ["SOV", "AAA", "AA+", "AA", "AA-", "A+", "A"]
BUCKET_ORDER = ["0-1Y", "1-2Y", "2-3Y", "3-5Y", "5-7Y", "7-10Y", "10-15Y", "15-20Y", "20Y+"]


def ensure_dirs() -> None:
    for d in (OUT_DIR, CHART_DIR, TABLE_DIR, MODEL_DIR, POWERBI_DIR):
        d.mkdir(parents=True, exist_ok=True)
