"""Strategy backtest with pluggable risk models.

Everything except the covariance matrix is the baseline notebook's code, executed as-is from
`systematic_equity_strategy.ipynb` (data prep, FF5 alphas, features, ML ensemble, PyPortfolioOpt optimiser,
transaction costs, metrics). Alpha predictions are computed once and cached, so every risk model is run on
exactly the same alphas -> the only difference between runs is the covariance matrix.
"""
import os
import time
from typing import Callable, Dict

import json
import numpy as np
import pandas as pd

from .config import DATA_DIR, PROJECT_ROOT
from .data import load_cov_parquet

BASELINE_NB = PROJECT_ROOT / "systematic_equity_strategy.ipynb"
# definition / data-prep cells of the baseline notebook (no plotting, no backtest run)
DEF_CELLS = [3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 16, 17, 18, 19, 21, 22, 24, 26, 28, 32]
STRATEGIES = ["max_sharpe", "target_risk", "target_return"]
BT_DIR = DATA_DIR / "backtest"


def load_baseline_namespace(verbose: bool = False) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    cells = json.load(open(BASELINE_NB))["cells"]
    ns: dict = {}
    cwd = os.getcwd()
    os.chdir(PROJECT_ROOT)                          # the notebook reads data/ relative to the project root
    try:
        for i in DEF_CELLS:
            src = "".join(cells[i]["source"])
            if not verbose:
                src = "import builtins as _b\nprint = lambda *a, **k: None\n" + src + "\nprint = _b.print\n"
            exec(compile(src, f"baseline_cell_{i}", "exec"), ns)
    finally:
        os.chdir(cwd)
    return ns


def backtest_dates(ns: dict, start: str = "2018-11-01") -> pd.DatetimeIndex:
    cfg, all_dates = ns["CONFIG"], ns["weekly_returns"].index
    min_start_idx = cfg.training_lookback_weeks + cfg.ff_regression_window + 10
    start_idx = max(all_dates.get_indexer([pd.Timestamp(start)], method="bfill")[0], min_start_idx)
    return all_dates[start_idx:-1]


def compute_alphas(ns: dict, start: str = "2018-11-01", cache: bool = True) -> pd.DataFrame:
    """Step 1 of the baseline run_backtest (ML ensemble alpha, fallback raw FF alpha, cross-sectional z-score)."""
    f = BT_DIR / f"alphas_{start}.parquet"
    if cache and f.exists():
        return pd.read_parquet(f)
    cfg = ns["CONFIG"]
    predictor = ns["MLAlphaPredictor"]()
    feats, target, alpha_est = ns["tech_features_zscore"], ns["target_alpha_zscore"], ns["alpha_estimates"]
    rows = {}
    dates = backtest_dates(ns, start)
    t0 = time.time()
    for i, dt in enumerate(dates):
        X_train, y_train, _ = ns["prepare_ml_data"](feats, target, dt, cfg.training_lookback_weeks)
        X_pred, stocks, _ = ns["prepare_prediction_data"](feats, dt)
        if X_train is not None and X_pred is not None and len(X_train) >= cfg.min_training_samples:
            predictor.fit(X_train, y_train)
            a = pd.Series(predictor.predict(X_pred)["ensemble"], index=stocks)
        else:
            a = alpha_est.loc[dt].dropna() if dt in alpha_est.index else pd.Series(dtype=float)
        if len(a) > 0:
            a = (a - a.mean()) / a.std()
        rows[dt] = a
        if i % 10 == 0:
            print(f"alpha {i+1}/{len(dates)} {dt.date()}  ({time.time()-t0:.0f}s)")
    out = pd.DataFrame(rows).T
    BT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(f)
    return out


# --------------------------------------------------------------------------- risk models

def cov_baseline(ns: dict) -> Callable:
    """Exactly the notebook's build_covariance_matrix on the last 52 weekly returns.

    NB: the notebook calls risk_models.CovarianceShrinkage(returns) without returns_data=True, so PyPortfolioOpt
    treats returns as prices, produces NaN/inf and raises -> the code ALWAYS falls back to its manual shrinkage
    0.8 * sample cov + 0.2 * diag (verified on all 108 backtest weeks). We keep it as-is (= the baseline)."""
    wr = ns["weekly_returns"]
    return lambda dt: ns["build_covariance_matrix"](wr.loc[:dt].iloc[-52:], shrinkage=0.2)


def cov_lw_fixed(ns: dict) -> Callable:
    """What the notebook intended: Ledoit-Wolf on the last 52 weekly *returns* (returns_data=True), weekly scale."""
    from pypfopt import risk_models
    wr = ns["weekly_returns"]

    def f(dt):
        clean = wr.loc[:dt].iloc[-52:].dropna(axis=1, how="any")
        return risk_models.CovarianceShrinkage(clean, returns_data=True, frequency=1).ledoit_wolf()
    return f


def cov_from_daily_parquet(name: str, horizon_days: int = 5) -> Callable:
    """Per-day covariance saved by the diffusion pipeline at daily decision dates -> weekly (x5).

    At week-end dt we use the matrix stamped at the last trading day <= dt (built only from data <= that day).
    """
    C, dates, tickers = load_cov_parquet(name)
    dates = pd.DatetimeIndex(dates)

    def f(dt):
        i = dates.searchsorted(pd.Timestamp(dt), side="right") - 1
        if i < 0 or (pd.Timestamp(dt) - dates[i]).days > 7:
            return pd.DataFrame()
        return pd.DataFrame(C[i] * horizon_days, index=tickers, columns=tickers)
    return f


def cov_lw_daily(daily_returns: pd.DataFrame, window: int = 252, horizon_days: int = 5) -> Callable:
    from sklearn.covariance import LedoitWolf

    def f(dt):
        X = daily_returns.loc[:dt].iloc[-window:]
        return pd.DataFrame(LedoitWolf().fit(X.values).covariance_ * horizon_days, index=X.columns, columns=X.columns)
    return f


# --------------------------------------------------------------------------- backtest loop

def run_backtest_with_cov(ns: dict, alphas: pd.DataFrame, cov_fn: Callable, label: str = "") -> Dict[str, pd.DataFrame]:
    """Steps 2-4 of the baseline run_backtest with a pluggable covariance."""
    cfg, wr, ffw = ns["CONFIG"], ns["weekly_returns"], ns["ff_weekly"]
    opt = ns["PortfolioOptimizer"](cfg, ns["sector_map"])
    results = {s: [] for s in STRATEGIES}
    prev_w = {s: pd.Series(dtype=float) for s in STRATEGIES}
    next_rets = wr.shift(-1)
    t0 = time.time()
    for i, dt in enumerate(alphas.index):
        rf_weekly = ffw.loc[dt, "RF"] if dt in ffw.index else 0.0
        a = alphas.loc[dt].dropna()
        cov = cov_fn(dt)
        if cov.empty or len(a) < cfg.min_stocks:
            for s in STRATEGIES:
                results[s].append({"date": dt, "return": 0.0, "turnover": 0.0, "cost": 0.0})
            continue
        new_w = {"max_sharpe": opt.optimize_max_sharpe(a, cov, rf_weekly),
                 "target_risk": opt.optimize_target_risk(a, cov),
                 "target_return": opt.optimize_target_return(a, cov)}
        r_next = next_rets.loc[dt]
        for s in STRATEGIES:
            w = new_w[s]
            if w.empty:
                results[s].append({"date": dt, "return": 0.0, "turnover": 0.0, "cost": 0.0})
                continue
            cost = ns["compute_transaction_cost"](prev_w[s], w, cfg.cost_bps)
            turnover = w.abs().sum() if prev_w[s].empty else (w - prev_w[s].reindex(w.index, fill_value=0)).abs().sum()
            results[s].append({"date": dt, "return": ns["compute_portfolio_return"](w, r_next, cost),
                               "turnover": turnover, "cost": cost})
            prev_w[s] = w
        if i % 25 == 0:
            print(f"[{label}] week {i+1}/{len(alphas)} {dt.date()} ({time.time()-t0:.0f}s)")
    out = {}
    for s in STRATEGIES:
        df = pd.DataFrame(results[s]).set_index("date")
        df["equity"] = (1 + df["return"]).cumprod()
        out[s] = df
    return out


# --------------------------------------------------------------------------- significance

def sharpe_diff_test(r_a: pd.Series, r_b: pd.Series):
    """Jobson-Korkie test with Memmel (2003) correction: H0 Sharpe(a) = Sharpe(b). Returns (z, p)."""
    from scipy import stats
    a, b = r_a.values, r_b.values
    T = len(a)
    ma, mb, sa, sb = a.mean(), b.mean(), a.std(ddof=1), b.std(ddof=1)
    rho = np.corrcoef(a, b)[0, 1]
    sra, srb = ma / sa, mb / sb
    theta = (2 - 2 * rho + 0.5 * (sra ** 2 + srb ** 2) - sra * srb * (1 + rho ** 2)) / T
    z = (sra - srb) / np.sqrt(theta) if theta > 0 else np.nan
    return z, 2 * (1 - stats.norm.cdf(abs(z)))


def paired_return_test(r_a: pd.Series, r_b: pd.Series, lags: int = 4):
    """Newey-West t-test on the weekly return difference a - b."""
    from .evaluate import dm_test
    t, p = dm_test(-r_a.values, -r_b.values, lags)    # loss = -return; returned t > 0 means a earns more
    return -t, p
