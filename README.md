# Convexity Sensitivity AI Agent – Project 1B (Bond Risk Lab)

## Project Overview

Bond Risk Lab is a fixed-income risk analytics project designed for a 300-bond multi-currency portfolio. It analyzes bond duration, convexity, DV01, key-rate duration, Monte Carlo VaR/CVaR, machine-learning sensitivity, yield-curve fitting and portfolio risk.

## Key Features

- Bond Duration and Convexity Analysis
- DV01 and Interest Rate Sensitivity
- Key-Rate Duration Analysis
- Three-Factor Monte Carlo Simulation
- Value at Risk (VaR) and Conditional VaR (CVaR)
- Machine Learning Models:
  - Random Forest
  - XGBoost
  - Neural Network
- Yield Curve Fitting:
  - Nelson-Siegel
  - Svensson
- VaR Backtesting
- Rule-Based AI Risk Agent
- Excel Validation Workbook
- R Statistical Analysis
- Power BI Dashboard Assets
- Bond Risk Lab Training Game

## Headline Results

| Metric | Result |
|---|---:|
| Portfolio Market Value | INR 32.06 million |
| Modified Duration | 4.34 years |
| Convexity | 45.2 |
| DV01 | INR 14,084 per bp |
| +100 bp Exact Repricing | -4.12% |
| Monte Carlo VaR 95% | INR 2.12 million |
| Monte Carlo VaR 99% | INR 2.97 million |
| Nelson-Siegel R² | 0.964 |

## Technologies Used

- Python
- R Programming
- Microsoft Excel
- Microsoft Power BI
- Machine Learning
- Monte Carlo Simulation
- Financial Risk Analytics

## Project Setup – Windows

### 1. Clone the repository

```bash
git clone https://github.com/Keerthana-Ashokkumar/convexity-sensitivity-ai-agent.git
```

### 2. Open the project folder

```bash
cd convexity-sensitivity-ai-agent
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Input Data

Input CSV files are confidential and are not committed to GitHub.

Place the required input CSV files inside the `data/` folder before running the project.

## Honest Project Limitations

- The project dataset portfolio value is INR 3.21 crore, while the original project brief refers to INR 3,200+ crore.
- Supplied duration and convexity values differ from exact recomputed values.
- Not all machine-learning models achieve the target RMSE.
- Historical VaR backtesting contains only 22 observations.
- R scripts use fallback models when certain packages are unavailable.
- DAX measures have not yet been executed and validated inside Power BI.
- The native Power BI `.pbix` dashboard must be created using Power BI Desktop.

## Project Objective

The objective of Bond Risk Lab is to build an integrated fixed-income risk analytics platform combining financial mathematics, Monte Carlo simulation, machine learning, yield-curve modelling, risk monitoring and interactive visualization.

## Author

Keerthana Ashokkumar

## Project

Convexity Sensitivity AI Agent – Project 1B (Bond Risk Lab)
