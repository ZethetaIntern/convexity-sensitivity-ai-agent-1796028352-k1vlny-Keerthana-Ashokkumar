# Bond Risk Lab – game design
Open `game/bond_risk_lab.html` (no install, works offline). Progress is stored in the browser only.

| Level | Skill | Scoring |
|---|---|---|
| 1 Parallel shock | estimate ΔP/P = −D·Δy | up to 100 pts by accuracy |
| 2 Convexity | see where convexity matters (> 0.2 % of MV at ≈ ±94 bp) | 100 pts |
| 3 Curve twist | combine parallel/twist/butterfly using KRD to reach a P&L target | 120 pts |
| 4 Hedge | cut DV01 ≥ 80 % with a 10Y swap; observe residual key-rate risk | 80–120 pts |
| 5 Risk officer | limit checks (VaR, DV01, KRD share) | 30 pts per correct answer |

Badges: First prediction, Duration Detective, Convexity Cushion, Curve Surfer, Hedge Master, Risk Officer, Lab Graduate.
Numbers are taken from the pipeline output; the level-4 swap profile is a simplified 10Y-only approximation (the agent uses the full KRD profile).
