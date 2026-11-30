# Methodology

## 1. Bond maths
Price = Σ CF_t / (1+y/m)^(m·t) with fractional first period; accrued = coupon × elapsed fraction.
Macaulay D = Σ t·PV_t / P; modified D = D/(1+y/m); convexity = Σ t(t+1)·PV_t / (P(1+y/m)²); DV01 = ModD × P / 10,000.
Price change ≈ −D·Δy + ½·C·Δy². Callable bonds: price = min(price-to-maturity, price-to-call) giving negative convexity near the call.

## 2. Key rate duration
Nodes 3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 20Y, 30Y; triangular 1 bp bump per node; KRD_k = −ΔP/(P·Δy). Portfolio KRD is value-weighted; ΣKRD ≈ modified duration.

## 3. Monte Carlo
Factors: parallel σ=100 bp, twist σ=50 bp (−1 at 3M, 0 at 5Y, +1 at 30Y), butterfly σ=30 bp (+1 at 5Y, −1 wings); correlations (−0.3, 0.1, 0.2) via Cholesky. VaR/CVaR from the empirical P&L distribution; component ES by rating/sector/currency; delta-normal VaR for comparison.

## 4. ML
Features: coupon, yield, maturity, frequency, rating, shock etc. Target: % price change. Models: RF(100), XGBoost(200, depth 4), NN 128-64-32 (spec with dropout 0.2 and a tuned no-dropout variant), inverse-MSE weighted ensemble. SHAP for explainability. ML-vs-analytical sensitivity over −200…+200 bp.

## 5. Yield curve
Nelson-Siegel and Svensson via scipy with polish; par-curve bootstrap; forward rates; shape classification.

## 6. Backtesting
Kupiec POF test and Basel traffic light; historical (22 obs) and simulated fat-tail series.

## 7. Known limitations
See README "Honest caveats".
