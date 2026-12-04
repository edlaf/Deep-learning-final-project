"""Baseline estimators, forecast metrics vs next-week realized covariance, Diebold-Mariano tests."""
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf

from .features import MatrixDataset
from .transforms import cov_to_vol_corr, fisher_z, nearest_corr, vol_corr_to_cov


def _repair_cov(C: np.ndarray, vol_floor: float) -> np.ndarray:
    vol, R = cov_to_vol_corr(C.astype(np.float64), vol_floor)
    return vol_corr_to_cov(vol, nearest_corr(R))


PREV = "previous week 5d (= noisy input)"
STRAT = "strategy cov as coded (52w, 0.8 sample + 0.2 diag)"
LW52 = "LW 52w weekly (strategy)"     # what the notebook *intends* (its pypfopt LW call always fails, see backtest.py)


def baseline_covs(ds: MatrixDataset, d_idx: np.ndarray) -> Dict[str, np.ndarray]:
    """Raw (un-repaired) estimators available at the close of decision day d (per-day covariance scale)."""
    R, cfg = ds.rets, ds.cfg
    out = {PREV: [], "realized 20d": [], "realized 63d": [],
           "LW 252d daily": [], LW52: [], STRAT: []}
    for d in d_idx:
        out[PREV].append(ds.C5[d].astype(np.float64))
        for w in (20, 63):
            X = R[d - w + 1 : d + 1]
            out[f"realized {w}d"].append(X.T @ X / w)
        out["LW 252d daily"].append(LedoitWolf().fit(R[d - 251 : d + 1]).covariance_)
        # the baseline strategy: Ledoit-Wolf on the last 52 weekly returns, rescaled to per-day
        W = R[max(0, d - 52 * 5 + 1) : d + 1]
        W = W[len(W) % 5 :].reshape(-1, 5, R.shape[1])
        wk = np.prod(1 + W, axis=1) - 1
        out[LW52].append(LedoitWolf().fit(wk).covariance_ / 5.0)
        # what the baseline notebook actually uses (pypfopt LW fails on returns -> manual fallback)
        sc = np.cov(wk.T, ddof=1)
        out[STRAT].append((0.8 * sc + 0.2 * np.diag(np.diag(sc)) + 1e-6 * np.eye(len(sc))) / 5.0)
    return {k: np.stack(v) for k, v in out.items()}


def forecast_metrics(C_hat: np.ndarray, S: np.ndarray, vol_floor: float = 1e-3, clip: float = 0.995) -> pd.DataFrame:
    """Per-date losses of C_hat (B,n,n) vs next-week realized covariance S (B,n,n).

    L2 losses (z-MSE, log-vol MSE, MAE) use the raw estimate; QLIKE / GMV need an invertible matrix so they
    use the PSD-repaired one (eigenvalue clipping of the correlation; ~no-op for full-rank estimators).
    """
    n = S.shape[-1]
    iu = np.triu_indices(n, 1)
    vh, Rh = cov_to_vol_corr(C_hat.astype(np.float64), vol_floor)
    vs, Rs = cov_to_vol_corr(S.astype(np.float64), vol_floor)
    z_mse = ((fisher_z(Rh, clip) - fisher_z(Rs, clip))[:, iu[0], iu[1]] ** 2).mean(-1)
    corr_mae = np.abs(Rh - Rs)[:, iu[0], iu[1]].mean(-1)
    lv_mse = ((np.log(vh) - np.log(vs)) ** 2).mean(-1)
    # QLIKE: (log det C + tr(C^-1 S)) / n   (consistent loss for covariance forecasts with noisy proxies)
    C_hat = vol_corr_to_cov(vh, nearest_corr(Rh))
    sign, logdet = np.linalg.slogdet(C_hat)
    tr = np.einsum("bii->b", np.linalg.solve(C_hat, S))
    qlike = (logdet + tr) / n
    # global-minimum-variance portfolio built with C_hat, realised (annualised) vol next week
    ones = np.ones((len(C_hat), n, 1))
    w = np.linalg.solve(C_hat, ones)[..., 0]
    w = w / w.sum(-1, keepdims=True)
    gmv_var = np.einsum("bi,bij,bj->b", w, S, w)
    return pd.DataFrame({"corr z-MSE": z_mse, "corr MAE": corr_mae, "log-vol MSE": lv_mse,
                         "QLIKE": qlike, "GMV var": gmv_var})


def summarize(per_date: Dict[str, pd.DataFrame], ref: str, prev: str = PREV, mean_name: str = None,
              rows_sel=None, lags: int = 10) -> pd.DataFrame:
    """Mean losses + out-of-sample R2 (1 - L2 loss / L2 loss of a benchmark) + Diebold-Mariano t-stats.

    R2 vs prev : benchmark = previous week's matrix ('valeur d'avant', random walk)
    R2 vs mean : benchmark = unconditional train-period mean matrix (classic OOS R2)
    DM t < -2  : significantly lower loss than the benchmark (Newey-West, `lags` lags: targets overlap 5 days)
    """
    sel = (lambda df: df) if rows_sel is None else (lambda df: df.iloc[rows_sel])
    pdd = {k: sel(v) for k, v in per_date.items()}
    rows = []
    for name, df in pdd.items():
        m = df.mean()
        r = {"corr z-MSE": m["corr z-MSE"],
             "R2 corr vs prev": 1 - m["corr z-MSE"] / pdd[prev]["corr z-MSE"].mean(),
             "log-vol MSE": m["log-vol MSE"],
             "R2 vol vs prev": 1 - m["log-vol MSE"] / pdd[prev]["log-vol MSE"].mean()}
        if mean_name is not None:
            r["R2 corr vs mean"] = 1 - m["corr z-MSE"] / pdd[mean_name]["corr z-MSE"].mean()
            r["R2 vol vs mean"] = 1 - m["log-vol MSE"] / pdd[mean_name]["log-vol MSE"].mean()
        r["corr MAE"] = m["corr MAE"]
        r["QLIKE"] = m["QLIKE"]
        r["GMV vol (ann.)"] = np.sqrt(m["GMV var"] * 252)
        r["DM t vs prev (corr z-MSE)"] = np.nan if name == prev else dm_test(df["corr z-MSE"].values, pdd[prev]["corr z-MSE"].values, lags)[0]
        r["DM t vs ref (corr z-MSE)"] = np.nan if name == ref else dm_test(df["corr z-MSE"].values, pdd[ref]["corr z-MSE"].values, lags)[0]
        r["DM t vs ref (QLIKE)"] = np.nan if name == ref else dm_test(df["QLIKE"].values, pdd[ref]["QLIKE"].values, lags)[0]
        r["name"] = name
        rows.append(r)
    return pd.DataFrame(rows).set_index("name")


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, lags: int = 10):
    """Diebold-Mariano with Newey-West variance. t < 0  <=> model a has lower loss than b."""
    d = loss_a - loss_b
    T = len(d)
    dc = d - d.mean()
    gamma0 = dc @ dc / T
    var = gamma0 + 2 * sum((1 - l / (lags + 1)) * (dc[l:] @ dc[:-l] / T) for l in range(1, lags + 1))
    t = d.mean() / np.sqrt(var / T)
    return t, 2 * (1 - stats.t.cdf(abs(t), df=T - 1))


# --------------------------------------------------------------------------- calibration (fit on validation only)

def postprocess(C: np.ndarray, alpha: float = 0.0, k: float = 1.0, vol_floor: float = 1e-3) -> np.ndarray:
    """Shrink the correlation towards identity by alpha, PSD-repair, and scale the covariance by k."""
    vol, R = cov_to_vol_corr(C.astype(np.float64), vol_floor)
    n = R.shape[-1]
    R = nearest_corr((1 - alpha) * R + alpha * np.eye(n))
    return k * vol_corr_to_cov(vol, R)


def qlike_optimal_scale(C: np.ndarray, S: np.ndarray) -> float:
    """argmin_k mean_t QLIKE(k C_t, S_t) = mean_t tr(C_t^-1 S_t) / n   (closed form).

    Fixes the Jensen bias of a log-vol regression: exp(E[log s]) underestimates sqrt(E[s^2]).
    """
    n = C.shape[-1]
    return float(np.mean(np.einsum("bii->b", np.linalg.solve(C, S)) / n))


def calibrate(C_val: np.ndarray, S_val: np.ndarray, alphas=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)):
    """Grid over shrinkage alpha; for each, closed-form vol scale k; pick (alpha, k) with the lowest val QLIKE."""
    rows = []
    for a in alphas:
        Ca = postprocess(C_val, a)
        k = qlike_optimal_scale(Ca, S_val)
        m = forecast_metrics(Ca * k, S_val).mean()
        rows.append({"alpha": a, "k": k, "val QLIKE": m["QLIKE"], "val GMV vol": np.sqrt(m["GMV var"] * 252),
                     "val corr z-MSE": m["corr z-MSE"]})
    tab = pd.DataFrame(rows)
    best = tab.loc[tab["val QLIKE"].idxmin()]
    return float(best["alpha"]), float(best["k"]), tab
