# Forecasting Daily SENSEX Returns with the Box-Jenkins Method

A full Box-Jenkins analysis of the **S&P BSE SENSEX**, 1 Jan 2015 – 29 Dec 2017 (743 trading days, 742 daily returns): identification, unit-root testing, estimation of 30 ARIMA models, residual diagnostics, volatility modelling and out-of-sample forecasting against a random walk.

EC 602 Time Series Econometrics for Economic Analysis-I · IIT Bombay · Prof. Aditi Chaubal · Group C (6 members, listed below)

## Key findings

| Step | Result |
| --- | --- |
| Stationarity | ADF in all three forms: log SENSEX has a unit root (τ = −0.31, p = 0.92 with drift); returns are stationary (τ = −12.1, p < 0.001). So **d = 1**. Zivot-Andrews finds no break that changes this. |
| Identification | Returns are close to white noise: no ACF or PACF spike crosses the ±0.072 band. Seven one-day shocks with \|z\| > 3, the largest −6.12% on 24 Aug 2015. |
| Estimation | 30 models, p ≤ 5, q ≤ 4. AIC and HQ pick ARMA(1,1); SIC picks white noise. |
| Selected model | **ARIMA(1,1,1) with drift** for log SENSEX: φ₁ = −0.739 (t = −6.5), θ₁ = −0.815 in Box-Jenkins sign convention (t = 8.2). LR test vs white noise p = 0.0095. Over-fitting checks (2,1) and (1,2) add nothing. |
| Diagnostics | Residuals pass Ljung-Box and Box-Pierce at K = 10, 20 and T/4 = 185 (LB p = 0.059 at K = 185). Breusch-Pagan and White find nothing, but **ARCH-LM does** (p = 0.010 at 5 lags, p < 0.001 at 10): volatility clusters. A **GARCH(1,1)-t** (α + β = 0.994) removes it. Residuals have fat tails (excess kurtosis 4.2). |
| Forecasting | One-step RMSE is lower than the random walk in every comparison: in-sample 0.8597 vs 0.8656, 80/20 test 0.5581 vs 0.5599, 70/30 test 0.5573 vs 0.5596. But the gain is only 0.3–0.7% and **not significant** (Diebold-Mariano p = 0.76 and 0.59). |

**Conclusion.** The daily return is nearly unpredictable, consistent with weak-form market efficiency. What *is* predictable is volatility, which the GARCH step captures.

| Raw data and breaks | Out-of-sample forecasts |
| --- | --- |
| ![Raw data](output/Fig1_raw_data.png) | ![Forecasts](output/Fig4_forecasts.png) |

| ACF / PACF | Residual diagnostics |
| --- | --- |
| ![ACF PACF](output/Fig2_acf_pacf.png) | ![Residuals](output/Fig3_residual_diagnostics.png) |

## Reproduce

```bash
pip install -r requirements.txt
python sensex_box_jenkins.py data/BSE_SENSEX_daily_2015_2017.csv output
```

Runs in about 20 seconds and regenerates every figure, table and test statistic in `output/`. Every number in the report is also stored in `output/results.json`.

## Repository layout

```
sensex_box_jenkins.py            all seven Box-Jenkins steps, commented call by call
data/BSE_SENSEX_daily_2015_2017.csv  raw daily index values, exported unchanged from BSE
output/                          figures, ARIMA grids, forecasts, results_log.txt, results.json
report/                          5-page project report (.docx and .pdf)
```

## Notes on conventions

- Notation follows Box, Jenkins, Reinsel & Ljung (2015): z_t = 100·ln(SENSEX_t), and θ(B) = 1 − θ₁B. statsmodels writes θ(B) = 1 + θ₁B, so it prints +0.815 for the same coefficient; the script reports both.
- Choosing the model on the 80% training sample alone gives the same ARIMA(1,1,1).

## Group C

Shreyansh Tripathi (24B0726), Sachin Budania (24B3005), Kartik Patni (24B3026), Siddharth Mungee (23B0739), Kartik Padiya (23B2438), Aastha Maliwal (23B2459).

## Data source

BSE India, [Index Archive Data](https://www.bseindia.com/indices/IndexArchiveData.html), S&P BSE SENSEX, daily, 01/01/2015 – 31/12/2017.

## References

- Box, G. E. P., Jenkins, G. M., Reinsel, G. C. & Ljung, G. M. (2015). *Time Series Analysis: Forecasting and Control*, 5th ed. Wiley.
- Harris, R. & Sollis, R. (2003). *Applied Time Series Modelling and Forecasting*. Wiley.
- Diebold, F. X. & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics* 13(3).
