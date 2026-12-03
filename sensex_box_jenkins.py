"""
=====================================================================================
 GROUP C  |  SENSEX RETURNS (DAILY, 2015-2017)  |  BOX-JENKINS FORECASTING
 Command file  -  Python 3
 Libraries: pandas, numpy, scipy, statsmodels, arch, matplotlib
-------------------------------------------------------------------------------------
 HOW TO RUN
     pip install pandas numpy scipy statsmodels arch matplotlib
     python Command_File_SENSEX_BoxJenkins.py  [raw_csv]  [output_folder]
 Defaults: raw_csv = Raw_Data_BSE_SENSEX_Daily_01012015_31122017.csv
           output_folder = Output
 Raw data: S&P BSE SENSEX daily index values, 01/01/2015 - 31/12/2017, downloaded
           from the official BSE website (Indices > Historical Data / Index Archive,
           https://www.bseindia.com/indices/IndexArchiveData.html), CSV unchanged.

 The script follows the 7 Box-Jenkins steps of the course:
   Step 1  Raw data      : plot, transform (log, returns), point & structural breaks
   Step 2  Identification: ACF / PACF  ->  "tentative" model
   Step 3  Stationarity  : ADF test, three specifications (none / drift / trend)
   Step 4  Estimation    : ARIMA(p,d,q), max p = 5, max q = 4, d in {0,1};
                           information criteria; t-tests of the estimates
   Step 5  Model selection
   Step 6  Error diagnostics: residual plot & ACF, Box-Pierce & Ljung-Box (K = T/4),
                           Breusch-Pagan, White, ARCH-LM, GARCH(1,1)
   Step 7  Forecasting   : in-sample (all data) and out-of-sample (train 80% /
                           test 20%; robustness 70/30), MSE & RMSE vs random walk
 Notation follows Box, Jenkins, Reinsel & Ljung (2015), "Time Series Analysis:
 Forecasting and Control":  z_t = 100*ln(SENSEX_t),  w_t = (1 - B) z_t = daily return (%),
 B = backshift operator,  a_t = white-noise shocks,  ARIMA(p,d,q):
     phi(B) (1 - B)^d (z_t - drift) = theta(B) a_t,
     phi(B) = 1 - phi_1 B - ... - phi_p B^p,   theta(B) = 1 - theta_1 B - ... - theta_q B^q.
 NOTE: statsmodels writes theta(B) = 1 + theta_1 B + ..., so its MA coefficients have the
 opposite sign to the Box-Jenkins theta's; the script reports both.
 Every function call is preceded by a note on its specification and arguments.
=====================================================================================
"""
import os
import sys
import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")                      # draw figures to files (no screen needed)
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, acf, pacf, zivot_andrews
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import (acorr_ljungbox, het_breuschpagan,
                                          het_white, het_arch)
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from arch import arch_model

warnings.filterwarnings("ignore")          # silence optimiser start-value messages

# ----------------------------------------------------------------------------- settings
RAW = sys.argv[1] if len(sys.argv) > 1 else "Raw_Data_BSE_SENSEX_Daily_01012015_31122017.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "Output"
os.makedirs(OUT, exist_ok=True)

MAX_P, MAX_Q = 5, 4          # rule of thumb for the ARIMA search (Step 4)
TRAIN_SHARE = 0.80           # out-of-sample split: 80% train / 20% test (Step 7)
ROBUST_SHARE = 0.70          # robustness split: 70% train / 30% test
Z_POINT = 3.0                # point break = |standardised return| > 3
ALPHA = 0.05                 # significance level used for all decisions

LOG_LINES = []


def log(*args):
    """Print a line and keep it for Output/results_log.txt."""
    line = " ".join(str(a) for a in args)
    print(line)
    LOG_LINES.append(line)


# Figure style (report uses Times New Roman; Liberation Serif is its metric twin)
INK, ACCENT, GREY = "#1f2a44", "#c0392b", "#8a8f98"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e3e5e8", "grid.linewidth": 0.6, "lines.linewidth": 1.0,
    "savefig.dpi": 300, "savefig.bbox": "tight"})


def grey_bands(axes):
    """Recolour the confidence band that plot_acf / plot_pacf draw."""
    from matplotlib.collections import PolyCollection
    for a in axes:
        for c in a.collections:
            if isinstance(c, PolyCollection):
                c.set_facecolor(GREY)
                c.set_alpha(0.22)


R = {}   # every number used in the report is stored here -> Output/results.json

# =====================================================================================
# STEP 1 : RAW DATA  (plot, transform, point breaks, structural breaks)
# =====================================================================================
log("=" * 80, "\nSTEP 1: RAW DATA\n" + "=" * 80)
# pd.read_csv(path): reads the BSE CSV (columns Date, Open, High, Low, Close, ...)
raw = pd.read_csv(RAW)
raw.columns = [c.strip() for c in raw.columns]
# pd.to_datetime(x, format="%d-%B-%Y"): BSE writes dates as "1-January-2015"
raw["Date"] = pd.to_datetime(raw["Date"].astype(str).str.strip(), format="%d-%B-%Y")
raw = raw.sort_values("Date").set_index("Date")
P = pd.to_numeric(raw["Close"].astype(str).str.replace(",", ""), errors="coerce").dropna()

# Transform: z_t = 100*ln(P_t)  (log stabilises the variance of the level),
#            r_t = z_t - z_{t-1} = 100*ln(P_t/P_{t-1})  (daily log return, in %;
#            written w_t in the report, following Box-Jenkins)
z = 100 * np.log(P)
r = z.diff().dropna().rename("r")
T_levels, T = len(P), len(r)          # T~ = T - d with d = 1  ->  T = number of returns
R["data"] = {"n_prices": T_levels, "n_returns": T, "first": str(P.index[0].date()),
             "first_return": str(r.index[0].date()),
             "last": str(P.index[-1].date()), "P_first": float(P.iloc[0]),
             "P_last": float(P.iloc[-1]), "P_min": float(P.min()),
             "P_min_date": str(P.idxmin().date()), "P_max": float(P.max()),
             "P_max_date": str(P.idxmax().date()),
             "weekend_sessions": [str(d.date()) for d in P.index[P.index.dayofweek >= 5]]}
# stats.jarque_bera(x): JB = n/6*(S^2 + K^2/4) ~ chi2(2) under normality
jb = stats.jarque_bera(r)
R["desc"] = {"mean": float(r.mean()), "sd": float(r.std()), "min": float(r.min()),
             "min_date": str(r.idxmin().date()), "max": float(r.max()),
             "max_date": str(r.idxmax().date()), "skew": float(stats.skew(r)),
             "exkurt": float(stats.kurtosis(r)), "jb": float(jb[0]), "jb_p": float(jb[1]),
             "t_mean": float(r.mean() / (r.std() / np.sqrt(T)))}
log(f"Prices: {T_levels} trading days {R['data']['first']} .. {R['data']['last']}; "
    f"returns T = {T}")
log("Return summary:", {k: round(v, 4) if isinstance(v, float) else v for k, v in R["desc"].items()})

# --- Point breaks: one-day outliers, |r_t - mean| / sd > 3
zscore = (r - r.mean()) / r.std()
pb = pd.DataFrame({"return_pct": r[zscore.abs() > Z_POINT], "z": zscore[zscore.abs() > Z_POINT]})
pb.to_csv(f"{OUT}/step1_point_breaks.csv")
R["point_breaks"] = [{"date": str(d.date()), "r": float(v.return_pct), "z": float(v.z)}
                     for d, v in pb.iterrows()]
log("Point breaks (|z| > 3):\n" + pb.round(3).to_string())

# --- Structural break in the level: Zivot-Andrews unit-root test with one break
# zivot_andrews(x, trim, maxlag, regression, autolag)
#   x          : series tested (log SENSEX)
#   trim=0.15  : break searched in the middle 70% of the sample
#   regression : 'c' = break in intercept, 't' = break in trend, 'ct' = both
#   autolag    : lag length of the test regression chosen by AIC
#   returns (statistic, p-value, critical values, lags used, break index)
R["za"] = {}
for spec in ("c", "t", "ct"):
    za = zivot_andrews(z, trim=0.15, maxlag=None, regression=spec, autolag="AIC")
    R["za"][spec] = {"stat": float(za[0]), "p": float(za[1]), "cv5": float(za[2]["5%"]),
                     "cv1": float(za[2]["1%"]), "lags": int(za[3]),
                     "break_date": str(z.index[za[4]].date())}
    log(f"Zivot-Andrews ({spec}): stat {za[0]:.3f}  p {za[1]:.3f}  5% cv {za[2]['5%']:.2f}  "
        f"break {z.index[za[4]].date()}")
brk = pd.Timestamp(R["za"]["ct"]["break_date"])

# --- Structural break in the returns at that date
#   (i)  Chow test for a shift in the mean: OLS r_t = a + b*D_t, D_t = 1 after the break
#        sm.OLS(y, X).fit(): least squares; t-test of b  (F = t^2 with 1 restriction)
D = (r.index >= brk).astype(float)
chow = sm.OLS(r.values, sm.add_constant(D)).fit()
#   (ii) Brown-Forsythe (Levene, centre = median) test of equal variance before/after
#        stats.levene(sample1, sample2, center='median')
bf = stats.levene(r[r.index < brk], r[r.index >= brk], center="median")
R["break_returns"] = {"date": str(brk.date()),
                      "mean_before": float(r[r.index < brk].mean()),
                      "mean_after": float(r[r.index >= brk].mean()),
                      "chow_F": float(chow.tvalues[1] ** 2), "chow_p": float(chow.pvalues[1]),
                      "sd_before": float(r[r.index < brk].std()),
                      "sd_after": float(r[r.index >= brk].std()),
                      "bf_stat": float(bf.statistic), "bf_p": float(bf.pvalue)}
log("Break in returns at", brk.date(), {k: round(v, 4) if isinstance(v, float) else v
                                        for k, v in R["break_returns"].items()})

# --- Figure 1: level and returns
n_train = int(round(TRAIN_SHARE * T))
test_start = r.index[n_train]
fig, ax = plt.subplots(2, 1, figsize=(6.6, 3.25), sharex=True)
ax[0].plot(P.index, P.values, color=INK)
ax[0].axvline(brk, color=ACCENT, ls="--", lw=0.9)
ax[0].text(brk, P.max() * 0.985, " Zivot-Andrews break", color=ACCENT, fontsize=7.5, va="top")
ax[0].set_title("(a) S&P BSE SENSEX, daily close")
ax[0].set_ylabel("Index points")
ax[1].plot(r.index, r.values, color=INK, lw=0.6)
for k in (-1, 1):
    ax[1].axhline(r.mean() + k * Z_POINT * r.std(), color=GREY, ls=":", lw=0.9)
ax[1].scatter(pb.index, pb.return_pct, s=14, facecolor="none", edgecolor=ACCENT, lw=1,
              zorder=3, label="Point breaks (|z| > 3)")
ax[1].axvspan(test_start, r.index[-1], color=GREY, alpha=0.15, lw=0)
ax[1].set_ylim(r.min() - 0.6, r.max() + 1.5)
ax[1].text(test_start, r.max() + 1.35, " test sample (last 20%)", color="#555", fontsize=7.5, va="top")
ax[1].set_title("(b) Daily return  w$_t$ = $\\nabla$z$_t$ = 100·Δln(SENSEX$_t$), with ±3 s.d. limits")
ax[1].set_ylabel("%")
ax[1].legend(loc="lower center", bbox_to_anchor=(0.62, 0.0), frameon=False)
fig.tight_layout()
fig.savefig(f"{OUT}/Fig1_raw_data.png")
plt.close(fig)

# =====================================================================================
# STEP 2 : IDENTIFYING A "TENTATIVE" MODEL  (ACF and PACF)
# =====================================================================================
log("=" * 80, "\nSTEP 2: ACF / PACF\n" + "=" * 80)
# acf(x, nlags, fft=False)        : sample autocorrelations r_k, k = 1..nlags
# pacf(x, nlags, method="ywm")    : partial autocorrelations (Yule-Walker, MLE scaling)
NL = 20
band = 1.96 / np.sqrt(T)                        # approximate 95% limits, +/- 1.96/sqrt(T)
R["acf_r"] = acf(r, nlags=NL, fft=False)[1:].tolist()
R["pacf_r"] = pacf(r, nlags=NL, method="ywm")[1:].tolist()
R["acf_z"] = acf(z, nlags=NL, fft=False)[1:].tolist()
R["pacf_z"] = pacf(z, nlags=NL, method="ywm")[1:].tolist()
R["band"] = float(band)
R["n_acf_outside"] = int(np.sum(np.abs(R["acf_r"]) > band))
R["n_pacf_outside"] = int(np.sum(np.abs(R["pacf_r"]) > band))
log("ACF  r (1..8):", np.round(R["acf_r"][:8], 3), " band +/-", round(band, 3))
log("PACF r (1..8):", np.round(R["pacf_r"][:8], 3))
log("ACF  z (1..5):", np.round(R["acf_z"][:5], 3), " PACF z(1):", round(R["pacf_z"][0], 3))

# plot_acf / plot_pacf(x, lags, zero=False, alpha=0.05, bartlett_confint=False)
#   zero=False            : do not draw the trivial lag-0 value
#   bartlett_confint=False: constant +/- 1.96/sqrt(T) band (white-noise limits)
fig, ax = plt.subplots(2, 2, figsize=(6.6, 3.3))
plot_acf(z, lags=NL, zero=False, ax=ax[0, 0], alpha=0.05, bartlett_confint=False,
         color=INK, vlines_kwargs={"colors": INK})
plot_pacf(z, lags=NL, zero=False, ax=ax[0, 1], alpha=0.05, method="ywm",
          color=INK, vlines_kwargs={"colors": INK})
plot_acf(r, lags=NL, zero=False, ax=ax[1, 0], alpha=0.05, bartlett_confint=False,
         color=INK, vlines_kwargs={"colors": INK})
plot_pacf(r, lags=NL, zero=False, ax=ax[1, 1], alpha=0.05, method="ywm",
          color=INK, vlines_kwargs={"colors": INK})
ax[0, 0].set_title("(a) ACF of log SENSEX")
ax[0, 1].set_title("(b) PACF of log SENSEX")
ax[1, 0].set_title("(c) ACF of returns")
ax[1, 1].set_title("(d) PACF of returns")
for a in ax[0]:
    a.set_ylim(-0.25, 1.05)
for a in ax[1]:
    a.set_ylim(-0.15, 0.15)
    a.set_xlabel("Lag (trading days)")
grey_bands(ax.ravel())
fig.tight_layout()
fig.savefig(f"{OUT}/Fig2_acf_pacf.png")
plt.close(fig)

# Portmanteau tests on the raw returns (is the series itself white noise?)
K = T // 4                                      # K = T/4 as in the course notes
R["K"] = int(K)
q_raw = {}
for L in (10, 20, K):
    t = acorr_ljungbox(r, lags=[L], boxpierce=True, return_df=True).iloc[0]
    q_raw[int(L)] = {"LB": float(t.lb_stat), "LB_p": float(t.lb_pvalue),
                     "BP": float(t.bp_stat), "BP_p": float(t.bp_pvalue)}
R["q_returns"] = q_raw
log("Q-tests on returns:", {k: {a: round(b, 3) for a, b in v.items()} for k, v in q_raw.items()})

# =====================================================================================
# STEP 3 : STATIONARITY  (Augmented Dickey-Fuller test)
# =====================================================================================
log("=" * 80, "\nSTEP 3: ADF TESTS\n" + "=" * 80)
# ADF regression:  dy_t = a + b*t + gamma*y_{t-1} + sum_{i=1..k} c_i*dy_{t-i} + e_t
#   gamma = rho - 1;  test statistic tau = (rho_hat - 1)/SE(rho_hat) = gamma_hat/SE(gamma_hat)
#   H0: rho = 1 (unit root, non-stationary)   H1: |rho| < 1 (stationary)
# adfuller(x, maxlag=None, regression, autolag="AIC")
#   regression : "n" = none, "c" = intercept/drift only, "ct" = intercept and trend
#   maxlag=None: maximum lag 12*(T/100)^(1/4) (Schwert rule); autolag="AIC" picks k
#   returns (tau, MacKinnon p-value, lags used, nobs, critical values, best IC)
R["adf"] = []
R["adf_maxlag"] = int(np.ceil(12.0 * (T / 100.0) ** 0.25))   # Schwert rule used by adfuller
for name, series in (("log SENSEX", z), ("Returns", r)):
    for spec, label in (("n", "None"), ("c", "Intercept (drift)"), ("ct", "Intercept and trend")):
        o = adfuller(series, maxlag=None, regression=spec, autolag="AIC")
        R["adf"].append({"series": name, "spec": label, "tau": float(o[0]), "p": float(o[1]),
                         "lags": int(o[2]), "cv1": float(o[4]["1%"]), "cv5": float(o[4]["5%"]),
                         "cv10": float(o[4]["10%"]), "stationary": bool(o[1] < ALPHA)})
        log(f"ADF {name:10s} {label:20s} tau {o[0]:8.3f}  p {o[1]:.4f}  lags {o[2]:2d}  "
            f"5% cv {o[4]['5%']:.2f}")
# Decision on d: log SENSEX non-stationary in all specifications, first difference
# (returns) stationary in all -> d = 1 for log SENSEX  <=>  d = 0 for the returns.
d_level = 0 if all(a["stationary"] for a in R["adf"] if a["series"] == "log SENSEX") else 1
R["d"] = d_level
log("Order of integration of log SENSEX: d =", d_level)

# =====================================================================================
# STEP 4 : ESTIMATION  (ARIMA grid, information criteria, t-tests)
# =====================================================================================
log("=" * 80, "\nSTEP 4: ESTIMATION\n" + "=" * 80)
# ARIMA(endog, order=(p,d,q), trend)
#   endog : the returns r_t (= first difference of 100*ln SENSEX, so this is an
#           ARIMA(p,1,q) for log SENSEX, written as ARMA(p,q) for r_t)
#   order : (p, 0, q) with p = 0..5, q = 0..4
#   trend : "c" adds a constant = mean return mu (drift of log SENSEX)
#   model :  (1 - phi_1 L - ... - phi_p L^p)(r_t - mu) = (1 + theta_1 L + ... + theta_q L^q) e_t
# .fit(method_kwargs={"maxiter": 1000}): exact Gaussian maximum likelihood (Kalman
#   filter); returns params, bse (standard errors), tvalues (= estimate / SE), pvalues,
#   llf, aic, bic (= SIC), hqic.
#   AIC = -2lnL + 2k,  SIC = -2lnL + k lnT,  HQ = -2lnL + 2k ln(lnT),  k = no. of parameters


def fit_arma(x, p, q):
    return ARIMA(np.asarray(x), order=(p, 0, q), trend="c").fit(method_kwargs={"maxiter": 1000})


def names_of(p, q):
    return ["const"] + [f"ar.L{i}" for i in range(1, p + 1)] + \
           [f"ma.L{i}" for i in range(1, q + 1)] + ["sigma2"]


def grid_search(x, label):
    rows, fits = [], {}
    Kx = len(x) // 4
    for p in range(MAX_P + 1):
        for q in range(MAX_Q + 1):
            m = fit_arma(x, p, q)
            fits[(p, q)] = m
            conv = bool(m.mle_retvals.get("converged", True)) if m.mle_retvals else True
            arma_p = m.pvalues[1:1 + p + q]
            lb = acorr_ljungbox(m.resid, lags=[Kx], boxpierce=True, model_df=p + q,
                                return_df=True).iloc[0]
            rows.append({"p": p, "q": q, "k": p + q + 2, "logL": m.llf, "AIC": m.aic,
                         "SIC": m.bic, "HQ": m.hqic, "converged": conv,
                         "max_p_value_ARMA_terms": float(np.max(arma_p)) if p + q else np.nan,
                         f"LB_K{Kx}_p": float(lb.lb_pvalue), f"BP_K{Kx}_p": float(lb.bp_pvalue),
                         "min_AR_root_modulus": float(np.min(np.abs(m.arroots))) if p else np.nan,
                         "min_MA_root_modulus": float(np.min(np.abs(m.maroots))) if q else np.nan})
    g = pd.DataFrame(rows)
    g.to_csv(f"{OUT}/step4_arima_grid_{label}.csv", index=False)
    ok = g[g.converged]
    best = {ic: tuple(int(v) for v in ok.loc[ok[ic].idxmin(), ["p", "q"]]) for ic in ("AIC", "SIC", "HQ")}
    return g, fits, best


grid, fits, best = grid_search(r, "full_sample")
R["grid_n"] = int(len(grid))
R["grid_nonconverged"] = grid.loc[~grid.converged, ["p", "q"]].values.tolist()
R["best_ic"] = {k: list(v) for k, v in best.items()}
R["grid_top"] = {ic: grid[grid.converged].sort_values(ic).head(5)[["p", "q", "AIC", "SIC", "HQ"]]
                 .round(3).to_dict("records") for ic in ("AIC", "SIC", "HQ")}
log(f"Estimated {len(grid)} ARMA(p,q) models for r_t; best by IC:", best)
for ic in ("AIC", "SIC", "HQ"):
    log(f"Top 5 by {ic}:\n" + grid[grid.converged].sort_values(ic).head(5).round(3).to_string(index=False))

# d = 0 for log SENSEX is ruled out: an AR(1) in levels has its root on the unit circle
lev = ARIMA(np.asarray(z), order=(1, 0, 0), trend="c").fit()
R["levels_ar1_phi"] = float(lev.params[1])
log("AR(1) fitted to log SENSEX (d = 0): phi =", round(lev.params[1], 5))

# Detailed estimates for the shortlisted (tentative) models
SHORT = list(dict.fromkeys([(0, 0), (1, 0), (0, 1), (1, 1)] + list(best.values())))
R["models"] = {}
R["lbK_short"] = {}
for (p, q) in SHORT:
    m = fits[(p, q)]
    R["lbK_short"][f"{p},{q}"] = float(acorr_ljungbox(m.resid, lags=[K], model_df=p + q,
                                                      return_df=True).iloc[0].lb_pvalue)
    nm = names_of(p, q)
    R["models"][f"{p},{q}"] = {
        "p": p, "q": q, "logL": float(m.llf), "AIC": float(m.aic), "SIC": float(m.bic),
        "HQ": float(m.hqic),
        "coef": dict(zip(nm, m.params.tolist())), "se": dict(zip(nm, m.bse.tolist())),
        "t": dict(zip(nm, m.tvalues.tolist())), "pval": dict(zip(nm, m.pvalues.tolist())),
        "ar_roots": np.abs(m.arroots).tolist() if p else [],
        "ma_roots": np.abs(m.maroots).tolist() if q else [],
        "theta_BJ": [-float(m.params[1 + p + j]) for j in range(q)]}
    log(f"ARMA({p},{q}): " + "  ".join(f"{a}={b:.4f} (t={c:.2f})" for a, b, c in
                                       zip(nm, m.params, m.tvalues)))

# =====================================================================================
# STEP 5 : MODEL SELECTION
# =====================================================================================
log("=" * 80, "\nSTEP 5: MODEL SELECTION\n" + "=" * 80)
# Rule (fixed before looking at forecasts): take the order chosen by most of the three
# criteria (ties -> SIC), then require (i) every ARMA coefficient significant at 5%
# (t-test) and (ii) white-noise residuals (Ljung-Box, K = T/4).  If a check fails,
# move to the next model in SIC order that passes both.
votes = pd.Series([best["AIC"], best["SIC"], best["HQ"]]).value_counts()
first = votes.index[0] if votes.iloc[0] >= 2 else best["SIC"]
cand_order = [first] + [tuple(int(v) for v in x) for x in
                        grid[grid.converged].sort_values("SIC")[["p", "q"]].values
                        if tuple(int(v) for v in x) != first]


def passes(pq):
    p, q = pq
    m = fits[pq]
    sig = (p + q == 0) or bool(np.all(m.pvalues[1:1 + p + q] < ALPHA))
    lbp = acorr_ljungbox(m.resid, lags=[K], model_df=p + q, return_df=True).iloc[0].lb_pvalue
    return sig and lbp > ALPHA, sig, float(lbp)


checks = {}
for pq in cand_order:
    ok_, sig_, lbp_ = passes(pq)
    checks[f"{pq[0]},{pq[1]}"] = {"coefs_significant": sig_, "LB_K_p": lbp_}
    if ok_:
        FP, FQ = pq
        break
R["selection"] = {"votes": {f"{a[0]},{a[1]}": int(b) for a, b in votes.items()},
                  "checked": checks, "final": [FP, FQ]}
final = fits[(FP, FQ)]
FNAME = f"ARIMA({FP},1,{FQ})"
log("IC votes:", R["selection"]["votes"], "| checks:", checks)
log(f"Selected: ARMA({FP},{FQ}) for returns  =  {FNAME} with drift for log SENSEX")
R["final_bj"] = {"mu": float(final.params[0]),
                 "phi": [float(x) for x in final.params[1:1 + FP]],
                 "theta_BJ": [-float(x) for x in final.params[1 + FP:1 + FP + FQ]],
                 "sigma2_a": float(final.params[-1])}
log("Box-Jenkins form:", R["final_bj"])

# Likelihood-ratio test of the selected model against white noise ARMA(0,0)
lr = 2 * (final.llf - fits[(0, 0)].llf)
R["lr_vs_wn"] = {"LR": float(lr), "df": FP + FQ,
                 "p": float(stats.chi2.sf(lr, FP + FQ)) if FP + FQ else None}
log("LR test vs white noise:", R["lr_vs_wn"])

# Theoretical ACF implied by the fitted model, compared with the sample ACF
# ArmaProcess(ar=[1, -phi_1, ...], ma=[1, +theta_1(statsmodels sign), ...]).acf(lags)
from statsmodels.tsa.arima_process import ArmaProcess
arp = ArmaProcess(ar=np.r_[1, -final.params[1:1 + FP]], ma=np.r_[1, final.params[1 + FP:1 + FP + FQ]])
R["implied_acf"] = arp.acf(lags=7)[1:].tolist()
log("Implied ACF (lags 1-6):", np.round(R["implied_acf"], 3), " sample:", np.round(R["acf_r"][:6], 3))

# Over-fitting check (Box et al.): add one AR or one MA term to the selected model;
# the extra coefficient should be insignificant if the model is adequate
R["overfit"] = {}
for (p_, q_) in ((FP + 1, FQ), (FP, FQ + 1)):
    if p_ <= MAX_P and q_ <= MAX_Q:
        m_ = fits[(p_, q_)]
        extra = (1 + p_ - 1) if p_ > FP else (1 + p_ + q_ - 1)   # index of the added term
        R["overfit"][f"{p_},{q_}"] = {"term": names_of(p_, q_)[extra],
                                      "coef": float(m_.params[extra]), "t": float(m_.tvalues[extra]),
                                      "p": float(m_.pvalues[extra]), "SIC": float(m_.bic), "AIC": float(m_.aic)}
log("Over-fitting check:", R["overfit"])

# Robustness 1: does the training sample alone (80%) pick the same order?
g80, fits80, best80 = grid_search(r.iloc[:n_train], "train80")
R["best_ic_train80"] = {k: list(v) for k, v in best80.items()}
log("Best by IC on the 80% training sample:", best80)

# Robustness 2: point breaks as impulse dummies (exog) -> are phi, theta stable?
#   ARIMA(endog, exog=dummies, order, trend): regression with ARMA errors
dum = pd.DataFrame({d.date(): (r.index == d).astype(float) for d in pb.index}, index=r.index)
md = ARIMA(r.values, exog=dum.values, order=(FP, 0, FQ), trend="c").fit(method_kwargs={"maxiter": 1000})
R["dummies_model"] = {"coef": dict(zip(["const"] + [str(c) for c in dum.columns] +
                                       names_of(FP, FQ)[1:], md.params.tolist())),
                      "pval": md.pvalues.tolist()}
log("With point-break dummies:", {k: round(v, 4) for k, v in R["dummies_model"]["coef"].items()
                                  if k.startswith(("ar", "ma", "const"))})

# =====================================================================================
# STEP 6 : ERROR DIAGNOSTICS
# =====================================================================================
log("=" * 80, "\nSTEP 6: ERROR DIAGNOSTICS\n" + "=" * 80)
e = pd.Series(final.resid, index=r.index, name="e")
# (a) Autocorrelation: portmanteau tests on the residuals
#   Box-Pierce : Q  = T~ * sum_{k=1..K} r_k(e)^2                   ~ chi2(K - p - q)
#   Ljung-Box  : Q~ = T~(T~+2) * sum_{k=1..K} r_k(e)^2 / (T~ - k)    ~ chi2(K - p - q)
#   H0: no autocorrelation up to lag K;  T~ = T - d,  K = T/4
# acorr_ljungbox(x, lags=[K], boxpierce=True, model_df=p+q, return_df=True)
#   boxpierce=True : also report the Box-Pierce statistic
#   model_df=p+q   : degrees of freedom K - p - q
R["diag"] = {"Q": {}}
for L in (10, 20, K):
    t = acorr_ljungbox(e, lags=[L], boxpierce=True, model_df=FP + FQ, return_df=True).iloc[0]
    R["diag"]["Q"][int(L)] = {"df": int(L - FP - FQ), "LB": float(t.lb_stat), "LB_p": float(t.lb_pvalue),
                              "BP": float(t.bp_stat), "BP_p": float(t.bp_pvalue)}
log("Residual Q-tests:", R["diag"]["Q"])
R["diag"]["acf_e"] = acf(e, nlags=NL, fft=False)[1:].tolist()

# (b) Heteroscedasticity  H0: homoscedastic errors,  H1: heteroscedastic
#   Regressors of the auxiliary regression = the model's own regressors:
#   1, r_{t-1..t-p}, e_{t-1..t-q}   (for ARMA(1,1): 1, r_{t-1}, e_{t-1})
#   het_breuschpagan(resid, exog_het, robust=True): LM = n*R^2 of e^2 on exog_het
#       (Koenker's studentised version, valid without normality) ~ chi2(no. regressors)
#   het_white(resid, exog): adds squares and cross-products of the regressors
#   het_arch(resid, nlags): ARCH-LM, e_t^2 on e_{t-1..t-nlags}^2 ~ chi2(nlags)
lagX = pd.concat([r.shift(i).rename(f"r_l{i}") for i in range(1, max(FP, 1) + 1)] +
                 [e.shift(j).rename(f"e_l{j}") for j in range(1, FQ + 1)], axis=1)
okx = lagX.notna().all(axis=1)
Xh = sm.add_constant(lagX[okx].values)
bp = het_breuschpagan(e[okx].values, Xh, robust=True)
wh = het_white(e[okx].values, Xh)
a5, a10 = het_arch(e.values, nlags=5), het_arch(e.values, nlags=10)
jbe = stats.jarque_bera(e)
R["diag"]["het"] = {"regressors": list(lagX.columns),
                    "BP_LM": float(bp[0]), "BP_p": float(bp[1]), "BP_df": int(Xh.shape[1] - 1),
                    "White_LM": float(wh[0]), "White_p": float(wh[1]),
                    "White_df": int(Xh.shape[1] - 1 + (Xh.shape[1] - 1) * Xh.shape[1] // 2),
                    "ARCH5_LM": float(a5[0]), "ARCH5_p": float(a5[1]),
                    "ARCH10_LM": float(a10[0]), "ARCH10_p": float(a10[1]),
                    "JB": float(jbe[0]), "JB_p": float(jbe[1]),
                    "skew": float(stats.skew(e)), "exkurt": float(stats.kurtosis(e))}
log("Heteroscedasticity / normality:", {k: (round(v, 4) if isinstance(v, float) else v)
                                        for k, v in R["diag"]["het"].items()})

# (c) GARCH(1,1) on the residuals:  e_t = s_t*u_t,  s_t^2 = w + a*e_{t-1}^2 + b*s_{t-1}^2
# arch_model(y, mean="Zero", vol="GARCH", p=1, q=1, dist="t")
#   mean="Zero" : the ARMA mean is already removed (two-step estimation)
#   p=1, q=1    : one ARCH (alpha) and one GARCH (beta) lag
#   dist="t"    : Student-t errors for the fat tails;  .fit(disp="off") = quiet MLE
gm = arch_model(e.values, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
u = gm.std_resid
R["garch"] = {"omega": float(gm.params["omega"]), "alpha": float(gm.params["alpha[1]"]),
              "beta": float(gm.params["beta[1]"]), "nu": float(gm.params["nu"]),
              "t_alpha": float(gm.tvalues["alpha[1]"]), "t_beta": float(gm.tvalues["beta[1]"]),
              "persistence": float(gm.params["alpha[1]"] + gm.params["beta[1]"]),
              "ARCH5_p_std": float(het_arch(u, nlags=5)[1]),
              "ARCH10_p_std": float(het_arch(u, nlags=10)[1])}
log("GARCH(1,1)-t on residuals:", {k: round(v, 4) for k, v in R["garch"].items()})

# Figure 3: residual diagnostics
fig = plt.figure(figsize=(6.6, 3.35))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
a0 = fig.add_subplot(gs[0, :])
a0.plot(e.index, e.values, color=INK, lw=0.6)
a0.plot(e.index, 2 * gm.conditional_volatility, color=ACCENT, lw=0.8, label="±2 × GARCH(1,1) s.d.")
a0.plot(e.index, -2 * gm.conditional_volatility, color=ACCENT, lw=0.8)
a0.set_title(f"(a) Residuals â$_t$ of {FNAME}")
a0.set_ylabel("%")
a0.legend(loc="lower right", frameon=False)
a1, a2, a3 = (fig.add_subplot(gs[1, i]) for i in range(3))
plot_acf(e, lags=NL, zero=False, ax=a1, alpha=0.05, bartlett_confint=False,
         color=INK, vlines_kwargs={"colors": INK})
a1.set_title("(b) ACF of residuals")
a1.set_ylim(-0.15, 0.15)
plot_acf(e ** 2, lags=NL, zero=False, ax=a2, alpha=0.05, bartlett_confint=False,
         color=INK, vlines_kwargs={"colors": INK})
a2.set_title("(c) ACF of squared residuals")
a2.set_ylim(-0.15, 0.3)
for a in (a1, a2):
    a.set_xlabel("Lag")
grey_bands([a1, a2])
(osm, osr), (sl, ic, _) = stats.probplot(e / e.std(), dist="norm")
a3.scatter(osm, osr, s=4, color=INK)
a3.plot(osm, sl * osm + ic, color=ACCENT, lw=1)
a3.set_title("(d) Normal Q-Q plot")
a3.set_xlabel("Theoretical")
a3.set_ylabel("Sample")
fig.tight_layout()
fig.savefig(f"{OUT}/Fig3_residual_diagnostics.png")
plt.close(fig)

# =====================================================================================
# STEP 7 : FORECASTING  (in-sample and out-of-sample, accuracy vs random walk model)
# =====================================================================================
log("=" * 80, "\nSTEP 7: FORECASTING\n" + "=" * 80)
# Forecast error e_t(l) = z_{t+l} - z_hat_t(l) at lead time l = 1 (one day), z = 100 ln SENSEX.
# MSE = (1/n) sum e_t(h)^2,  RMSE = sqrt(MSE).  Because z_{t+1} - z_hat_t(1) = r_{t+1} - r_hat_{t+1},
# errors for log SENSEX equal errors for the returns (in %).
# Random walk model (RWM): z_hat_t(1) = z_t, i.e. forecast return 0 and tomorrow's SENSEX = today's.
# Other benchmarks: random walk with drift (forecast = mean return, = ARIMA(0,1,0) with drift)
#                   and the naive forecast for returns (r_hat_{t+1} = r_t).


def acc(f, y):
    err = np.asarray(y) - np.asarray(f)
    return {"MSE": float(np.mean(err ** 2)), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAE": float(np.mean(np.abs(err)))}


def dm_test(e1, e2, h=1):
    """Diebold-Mariano test, squared-error loss, Harvey-Leybourne-Newbold correction.
    H0: equal accuracy.  Negative statistic -> forecast 1 more accurate."""
    d_ = np.asarray(e1) ** 2 - np.asarray(e2) ** 2
    n_ = len(d_)
    stat = d_.mean() / np.sqrt(((d_ - d_.mean()) ** 2).mean() / n_)
    stat *= np.sqrt((n_ + 1 - 2 * h + h * (h - 1) / n_) / n_)
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n_ - 1))


# ---- 7a. In-sample: model estimated on all data; fittedvalues = one-step-ahead predictions
ins = {FNAME: acc(final.fittedvalues, r),
       "Random walk with drift": acc(np.full(T, r.mean()), r),
       "Random walk (RWM)": acc(np.zeros(T), r),
       "Naive returns (r_t)": acc(r.shift(1).fillna(0).values, r)}
R["insample"] = ins
log("In-sample accuracy:", {k: round(v["RMSE"], 5) for k, v in ins.items()})


def out_of_sample(share, tag):
    n_tr = int(round(share * T))
    tr, te = r.iloc[:n_tr], r.iloc[n_tr:]
    m_tr = fit_arma(tr, FP, FQ)                       # re-estimate on the training sample only
    # ARIMA(all data).filter(params): run the Kalman filter over the full sample with the
    # training-sample parameters held fixed; get_prediction(start, end) with dynamic=False
    # gives one-step-ahead forecasts that use the actual data up to t
    filt = ARIMA(r.values, order=(FP, 0, FQ), trend="c").filter(m_tr.params)
    pr = filt.get_prediction(start=n_tr, end=T - 1)
    f_m = pd.Series(pr.predicted_mean, index=te.index)
    ci = pr.conf_int(alpha=0.05)
    f_rw = pd.Series(0.0, index=te.index)
    f_dr = pd.Series(tr.mean(), index=te.index)
    f_nv = r.shift(1).reindex(te.index)
    out = {"n_train": n_tr, "n_test": len(te), "train_end": str(tr.index[-1].date()),
           "test_start": str(te.index[0].date()), "test_end": str(te.index[-1].date()),
           "params_train": dict(zip(names_of(FP, FQ), m_tr.params.tolist())),
           "pval_train": dict(zip(names_of(FP, FQ), m_tr.pvalues.tolist())),
           "test_mean": float(te.mean()), "test_sd": float(te.std()),
           "train_sd": float(tr.std()), "share_up_days": float((te > 0).mean())}
    acc_r = {FNAME: acc(f_m, te), "Random walk with drift": acc(f_dr, te),
             "Random walk (RWM)": acc(f_rw, te), "Naive returns (r_t)": acc(f_nv, te)}
    # in index points: P_hat_{t+1} = P_t * exp(r_hat_{t+1}/100);  RWM: P_hat_{t+1} = P_t
    Pp, Pa = P.shift(1).reindex(te.index), P.reindex(te.index)
    for k_, f_ in ((FNAME, f_m), ("Random walk with drift", f_dr),
                   ("Random walk (RWM)", f_rw), ("Naive returns (r_t)", f_nv)):
        acc_r[k_]["RMSE_points"] = acc(Pp * np.exp(f_ / 100), Pa)["RMSE"]
        acc_r[k_]["ratio_to_RWM"] = acc_r[k_]["RMSE"] / acc_r["Random walk (RWM)"]["RMSE"] \
            if "Random walk (RWM)" in acc_r and "RMSE" in acc_r["Random walk (RWM)"] else None
        acc_r[k_]["hit_rate"] = float((np.sign(f_) == np.sign(te)).mean()) if np.any(f_ != 0) else None
    for k_ in acc_r:
        acc_r[k_]["ratio_to_RWM"] = acc_r[k_]["RMSE"] / acc_r["Random walk (RWM)"]["RMSE"]
    out["accuracy"] = acc_r
    out["dm_vs_RWM"] = {k_: dm_test(te - f_, te - f_rw) for k_, f_ in
                        ((FNAME, f_m), ("Random walk with drift", f_dr), ("Naive returns (r_t)", f_nv))}
    out["coverage95"] = float(((te.values >= ci[:, 0]) & (te.values <= ci[:, 1])).mean())
    out["rwm_beaten"] = bool(acc_r["Random walk (RWM)"]["RMSE"] > acc_r[FNAME]["RMSE"])
    # dynamic (multi-step) forecasts from the end of the training sample, h = 1..n_test
    dyn = m_tr.get_forecast(steps=len(te))
    out["dynamic_RMSE"] = acc(dyn.predicted_mean, te)["RMSE"]
    out["dynamic_first5"] = dyn.predicted_mean[:5].tolist()
    pd.DataFrame({"actual_r": te, "forecast_" + FNAME: f_m, "lower95": ci[:, 0], "upper95": ci[:, 1],
                  "RWM": f_rw, "RW_drift": f_dr, "naive": f_nv, "actual_SENSEX": Pa,
                  "forecast_SENSEX_model": Pp * np.exp(f_m / 100), "forecast_SENSEX_RWM": Pp}
                 ).to_csv(f"{OUT}/step7_forecasts_test_{tag}.csv")
    return out, f_m, f_rw, ci, te


oos, f_m, f_rw, ci80, te80 = out_of_sample(TRAIN_SHARE, "80_20")
oos70, *_ = out_of_sample(ROBUST_SHARE, "70_30")
R["oos80"], R["oos70"] = oos, oos70
for tag, o in (("80/20", oos), ("70/30", oos70)):
    log(f"Out-of-sample {tag}: train to {o['train_end']} (n={o['n_train']}), test "
        f"{o['test_start']}..{o['test_end']} (n={o['n_test']})")
    for k_, v in o["accuracy"].items():
        log(f"   {k_:24s} RMSE {v['RMSE']:.5f}  MAE {v['MAE']:.5f}  RMSE(points) {v['RMSE_points']:.2f}"
            f"  ratio {v['ratio_to_RWM']:.4f}")
    log("   DM vs RWM:", {k_: (round(a, 3), round(b, 3)) for k_, (a, b) in o["dm_vs_RWM"].items()},
        "| RMSE_RWM > RMSE_model:", o["rwm_beaten"])

# Figure 4: out-of-sample (80/20)
fig, ax = plt.subplots(2, 1, figsize=(6.6, 3.05), sharex=True, gridspec_kw={"hspace": 0.75})
ax[0].fill_between(te80.index, ci80[:, 0], ci80[:, 1], color=GREY, alpha=0.25, lw=0, label="95% interval")
ax[0].plot(te80.index, te80.values, color=INK, lw=0.8, label="Actual return")
ax[0].plot(te80.index, f_m.values, color=ACCENT, lw=1.2, label=f"{FNAME} one-step forecast")
ax[0].axhline(0, color="#555", lw=0.6, ls="--", label="RWM forecast (0)")
ax[0].set_ylim(min(te80.min(), ci80[:, 0].min()) - 0.3, max(te80.max(), ci80[:, 1].max()) + 0.3)
ax[0].set_ylabel("%")
ax[0].set_title("(a) Test sample: actual returns and one-step-ahead forecasts ẑ$_t$(1) − z$_t$")
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4, frameon=False)
csd = np.cumsum((te80 - f_rw) ** 2 - (te80 - f_m) ** 2)
R["cum_gap"] = {"peak_date": str(csd.idxmax().date()), "peak": float(csd.max()),
                "trough_date": str(csd.idxmin().date()), "trough": float(csd.min()),
                "end": float(csd.iloc[-1])}
stretch = te80[(te80.index > csd.idxmax()) & (te80.index <= csd.idxmin())]
R["cum_gap"]["stretch_days"] = int(len(stretch))
R["cum_gap"]["stretch_wrong_sign"] = int((np.sign(f_m.reindex(stretch.index)) != np.sign(stretch)).sum())
ax[1].plot(te80.index, csd.values, color=INK, lw=1.1)
ax[1].axhline(0, color=GREY, lw=0.8)
ax[1].set_ylabel("%$^2$")
ax[1].set_title(f"(b) Cumulative [e$_t$(1)$^2$ of RWM − e$_t$(1)$^2$ of {FNAME}]; rising = model better")
fig.autofmt_xdate()
fig.savefig(f"{OUT}/Fig4_forecasts.png")
plt.close(fig)

# ----------------------------------------------------------------------------- save
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


with open(f"{OUT}/results.json", "w") as fh:
    json.dump(clean(R), fh, indent=1)
pd.DataFrame({"SENSEX_close": P, "z_100lnP": z, "r_return_pct": r}).to_csv(f"{OUT}/sensex_transformed.csv")
with open(f"{OUT}/results_log.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(LOG_LINES))
log("\nAll outputs written to", OUT)
