"""Builds model inputs / targets.

For a decision day d (close of day d):
  * noisy input  : realized covariance of the last 5 trading days (d-4..d)      -> known at d
  * target       : realized covariance of the next 5 trading days (d+1..d+5)    -> future
  * image inputs : 5d / 20d / 63d / 252d realized matrices + differences (5d-252d, 20d-252d)
  * history      : the 5d matrices of the last `history_weeks` non-overlapping weeks (temporal attention)
  * global feats : FF5 factor returns / vols, top-10 eigenvalues of rolling correlation matrices, ...

Each matrix is turned into an n x n 'image': off-diagonal = arctanh(rho) (Fisher z),
diagonal = standardised log-vol.
"""
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

from .config import Config
from .data import FF_COLS, daily_returns, load_universe_prices, order_stocks, realized_cov, save_cov_parquet
from .transforms import cov_to_vol_corr, fisher_z, to_image


@dataclass
class MatrixDataset:
    cfg: Config
    dates: pd.DatetimeIndex
    tickers: List[str]
    sectors: List[str]
    rets: np.ndarray                    # (D, n) daily returns
    C5: np.ndarray                      # (D, n, n) 5-day realized cov (per-day scale)
    imgs: Dict[int, np.ndarray]         # window -> (D, n, n) images
    glob: np.ndarray                    # (D, G) standardised global features
    glob_names: List[str]
    lv_mean: float
    lv_std: float
    idx: Dict[str, np.ndarray] = field(default_factory=dict)       # train / val / test decision days (daily)
    eval_idx: Dict[str, np.ndarray] = field(default_factory=dict)  # val / test week-end decision days
    base_lv: np.ndarray = None          # (D, n) std. log-vol of the base estimator (Ledoit-Wolf 252d), if cfg.base
    base_R: np.ndarray = None           # (D, n, n) its correlation
    base_C: np.ndarray = None           # (D, n, n) its covariance (per-day scale)
    stock_X: np.ndarray = None          # (D, n, F) alpha stock features (cross-sectional rank-gauss), if extra_inputs
    icorr: np.ndarray = None            # (D, 3, n, n) idio correlations 21d / 63d / 252d, if extra_inputs

    @property
    def n(self) -> int:
        return len(self.tickers)

    def target_index(self, d):
        return np.asarray(d) + self.cfg.week_window

    def history_index(self, d):
        """(len(d), L) day indices of past non-overlapping weekly windows, oldest first."""
        L, w = self.cfg.history_weeks, self.cfg.week_window
        offs = np.arange(L - 1, -1, -1) * w
        return np.asarray(d)[:, None] - offs[None, :]


def _top_eigs(R: np.ndarray, k: int) -> np.ndarray:
    w = np.linalg.eigvalsh(R)[..., ::-1][..., :k]
    return w / R.shape[-1]


def build_dataset(cfg: Config, save_parquet: bool = True, verbose: bool = True) -> MatrixDataset:
    panel, sector_map, ff = load_universe_prices(cfg)
    rets_df = daily_returns(panel)
    tickers = order_stocks(rets_df, sector_map, cfg)
    rets_df = rets_df[tickers]
    dates = rets_df.index
    R = rets_df.values.astype(np.float64)
    D, n = R.shape
    if verbose:
        print(f"Daily returns: {D} days x {n} stocks ({dates[0].date()} -> {dates[-1].date()})")

    # ---------------- realized covariance matrices ----------------
    C5 = realized_cov(R, cfg.week_window)
    if save_parquet:
        save_cov_parquet(C5, dates, tickers, name=f"realized_{cfg.week_window}d")
        if verbose:
            print(f"Saved daily {cfg.week_window}d realized covariances to parquet")

    tr_mask = dates <= pd.Timestamp(cfg.train_end)
    vol5, _ = cov_to_vol_corr(np.nan_to_num(C5[tr_mask & ~np.isnan(C5[:, 0, 0])]), cfg.vol_floor)
    lv_mean, lv_std = float(np.log(vol5).mean()), float(np.log(vol5).std())

    imgs, glob_parts, glob_names = {}, [], []
    for w in (cfg.week_window,) + tuple(cfg.roll_windows):
        C = C5 if w == cfg.week_window else realized_cov(R, w)
        valid = ~np.isnan(C[:, 0, 0])
        img = np.full((D, n, n), np.nan, dtype=np.float32)
        vol, corr = cov_to_vol_corr(C[valid].astype(np.float64), cfg.vol_floor)
        lv = (np.log(vol) - lv_mean) / lv_std
        img[valid] = to_image(lv, fisher_z(corr, cfg.corr_clip)).astype(np.float32)
        imgs[w] = img

        # global features from this window
        eig = np.full((D, cfg.n_eig), np.nan)
        eig[valid] = _top_eigs(corr, cfg.n_eig)
        iu = np.triu_indices(n, 1)
        avg_corr = np.full(D, np.nan); avg_corr[valid] = corr[:, iu[0], iu[1]].mean(-1)
        lv_mu = np.full(D, np.nan); lv_mu[valid] = lv.mean(-1)
        lv_sd = np.full(D, np.nan); lv_sd[valid] = lv.std(-1)
        glob_parts += [eig, avg_corr[:, None], lv_mu[:, None], lv_sd[:, None]]
        glob_names += [f"eig{k+1}_{w}d" for k in range(cfg.n_eig)] + [f"avg_corr_{w}d", f"mean_logvol_{w}d", f"disp_logvol_{w}d"]
        del C, vol, corr

    # FF5 factor features (only data <= d)
    ffd = ff.reindex(dates).fillna(0.0)[FF_COLS]
    for name, frame in [
        ("ret_5d", ffd.rolling(5).sum()),
        ("ret_20d", ffd.rolling(20).sum()),
        ("vol_5d", ffd.rolling(5).std()),
        ("vol_20d", ffd.rolling(20).std()),
        ("vol_63d", ffd.rolling(63).std()),
    ]:
        glob_parts.append(frame.values)
        glob_names += [f"{c}_{name}" for c in FF_COLS]
    glob = np.concatenate(glob_parts, axis=1).astype(np.float64)

    # ---------------- splits ----------------
    L, w5 = cfg.history_weeks, cfg.week_window
    first = max(max(cfg.roll_windows) - 1, (L - 1) * w5 + w5 - 1)
    days = np.arange(first, D - w5)
    t_dates = dates[days + w5]          # last day of the target window
    d_dates = dates[days]
    idx = {
        "train": days[t_dates <= pd.Timestamp(cfg.train_end)],
        "val": days[(d_dates > pd.Timestamp(cfg.train_end)) & (t_dates <= pd.Timestamp(cfg.val_end))],
        "test": days[d_dates >= pd.Timestamp(cfg.test_start)],
    }
    # week-end decision days (last trading day of each W-FRI week) = rebalancing days of the strategy
    wk = pd.Series(np.arange(D), index=dates).groupby(dates.to_period("W-FRI")).max().values
    eval_idx = {k: np.intersect1d(v, wk) for k, v in idx.items()}

    # standardise global features with train statistics
    mu = np.nanmean(glob[idx["train"]], axis=0)
    sd = np.nanstd(glob[idx["train"]], axis=0) + 1e-8
    glob = np.nan_to_num((glob - mu) / sd).astype(np.float32)

    sectors = [sector_map.get(t, "Unknown") for t in tickers]
    ds = MatrixDataset(cfg, dates, tickers, sectors, R, C5, imgs, glob, glob_names, lv_mean, lv_std, idx, eval_idx)
    if cfg.base == "lw252":
        from sklearn.covariance import LedoitWolf
        base_C = np.full((D, n, n), np.nan, dtype=np.float32)
        for d in range(251, D):                          # Ledoit-Wolf on days d-251..d only
            base_C[d] = LedoitWolf().fit(R[d - 251 : d + 1]).covariance_
        ok = ~np.isnan(base_C[:, 0, 0])
        vol, corr = cov_to_vol_corr(base_C[ok].astype(np.float64), cfg.vol_floor)
        lv = (np.log(vol) - lv_mean) / lv_std
        ds.base_C = base_C
        ds.base_lv = np.zeros((D, n), dtype=np.float32); ds.base_lv[ok] = lv
        ds.base_R = np.tile(np.eye(n, dtype=np.float32), (D, 1, 1)); ds.base_R[ok] = corr
        ds.imgs["lw"] = np.zeros((D, n, n), dtype=np.float32)
        ds.imgs["lw"][ok] = to_image(lv, fisher_z(corr, cfg.corr_clip))
        if verbose:
            print("Ledoit-Wolf 252d base matrices computed")
    if cfg.extra_inputs:
        # same inputs as the alpha model (all computed from data <= d), re-ordered to this module's tickers
        from ..alpha.config import AlphaConfig
        from ..alpha.dataset import load_alpha_data
        ad = load_alpha_data(AlphaConfig(feature_set="v2", feat_transform="rankgauss", drop_redundant=False,
                                         mkt_clip=5.0, corr_input="idio_multi"), verbose=False)
        ti = np.array([ad.tickers.index(t) for t in tickers])
        di = ad.dates.get_indexer(dates); okd = di >= 0
        Xa = ad.X[:, :, ad.feat_idx]
        ds.stock_X = np.zeros((D, n, Xa.shape[-1]), dtype=np.float32)
        ds.stock_X[okd] = Xa[di[okd]][:, ti]
        ds.icorr = np.zeros((D, 3, n, n), dtype=np.float32)
        ds.icorr[okd] = ad.corr[di[okd]][:, :, ti][:, :, :, ti]
        Ma = np.zeros((D, ad.M.shape[1]), dtype=np.float32); Ma[okd] = ad.M[di[okd]]
        ds.glob = np.concatenate([ds.glob, Ma], axis=1)
        ds.glob_names = list(ds.glob_names) + [f"alpha_mkt_{k}" for k in range(ad.M.shape[1])]
        cfg.n_stock_feat = Xa.shape[-1]
        del ad, Xa
        if verbose:
            print(f"extra inputs: {cfg.n_stock_feat} stock features, 3 idio correlation windows, {Ma.shape[1]} market features")
    if verbose:
        for k in idx:
            print(f"{k:5s}: {len(idx[k]):5d} daily samples, {len(eval_idx[k]):4d} week-end samples "
                  f"({dates[idx[k][0]].date()} -> {dates[idx[k][-1]].date()})")
        print(f"Global features: {glob.shape[1]}")
    return ds
