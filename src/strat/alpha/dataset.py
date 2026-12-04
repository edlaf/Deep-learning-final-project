"""Loads the saved alpha data into dense arrays and builds (date-batch) tensors."""
import json
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from .config import DATA_DIR, AlphaConfig
from .data_build import load_matrices

# the original 63 features (old checkpoints use exactly these)
V1_FEATURES = ['ret_1d', 'ret_5d', 'ret_20d', 'ret_60d', 'ret_120d', 'ret_252d', 'mom_12_1', 'dist_ma_5', 'dist_ma_10', 'dist_ma_20', 'dist_ma_50', 'dist_ma_100', 'dist_ma_200', 'p_to_high_252', 'p_to_low_252', 'rsi_14', 'macd_norm', 'bb_pos_20', 'vol_5d', 'vol_20d', 'vol_60d', 'vol_252d', 'vol_ratio_5_60', 'downvol_60', 'skew_60', 'kurt_60', 'max_ret_20', 'min_ret_20', 'parkinson_vol_20', 'hl_range_5', 'overnight_ret_5', 'intraday_ret_5', 'overnight_ret_20', 'intraday_ret_20', 'log_dvol_20', 'volume_z_5_60', 'amihud_20', 'div_yield_252', 'ff_alpha_ann', 'beta_mkt', 'beta_smb', 'beta_hml', 'beta_rmw', 'beta_cma', 'ff_r2_252', 'idio_ret_1d', 'idio_ret_5d', 'idio_ret_20d', 'idio_ret_60d', 'idio_ret_120d', 'idio_mom_12_1', 'idio_vol_63d', 'idio_vol_252d', 'idio_share_63', 'sys_ret_5d', 'sys_ret_20d', 'ret_20d_sector_rel', 'ret_60d_sector_rel', 'idio_ret_20d_sector_rel', 'mean_corr_raw_63', 'mean_corr_idio_63', 'market_mode_loading', 'idio_centrality']

# features computed on the raw-return correlation matrix (removed when cfg.corr_input == "idio")
RAW_CORR_FEATURES = ["mean_corr_raw_63", "market_mode_loading"]
RAW_CORR_MARKET = ["top_eig_share_raw_63", "avg_corr_raw_63"]

# one feature of each pair with |corr| > 0.9 on the training set (the idio / sector-relative versions are kept)
REDUNDANT = ["ret_1d", "ret_5d", "dist_ma_10", "ret_20d", "ret_60d", "dist_ma_100", "ret_252d", "vol_60d", "vol_252d",
             "ff_alpha_ann", "idio_ret_20d_sector_rel", "mean_corr_raw_63"]


@dataclass
class AlphaData:
    cfg: AlphaConfig
    dates: pd.DatetimeIndex
    tickers: List[str]
    sector_ids: np.ndarray        # (N,)
    sector_names: List[str]
    feat_names: List[str]
    X: np.ndarray                 # (D, N, F) cross-sectionally z-scored, clipped, NaN -> 0
    M: np.ndarray                 # (D, G) market features, standardised with train stats
    corr: np.ndarray              # (D, 2, N, N) idio / raw 63d correlations (0 where unavailable)
    y: np.ndarray                 # (D, N) target / y_scale  (NaN where missing)
    fwd: np.ndarray               # (D, N) forward idio return (horizon)
    trail: np.ndarray             # (D, N) trailing mean scaled to horizon (known at t)
    fwd_ret: np.ndarray           # (D, N) forward raw return (horizon)
    y_scale: float
    idx: Dict[str, np.ndarray] = field(default_factory=dict)
    week_idx: Dict[str, np.ndarray] = field(default_factory=dict)
    feat_idx: np.ndarray = None   # features fed to the network (X keeps all of them for the benchmarks)

    @property
    def n(self):
        return len(self.tickers)

    @property
    def n_feat(self):
        return len(self.feat_idx)

    def token_index(self, d: np.ndarray) -> np.ndarray:
        L, s = self.cfg.n_time_tokens, self.cfg.time_stride
        return np.asarray(d)[:, None] - (np.arange(L - 1, -1, -1) * s)[None, :]

    def batch(self, d: np.ndarray, device) -> Dict[str, torch.Tensor]:
        d = np.asarray(d)
        Xt = self.X[self.token_index(d)][..., self.feat_idx].transpose(0, 2, 1, 3)   # (B, N, L, F)
        eye = np.broadcast_to(np.eye(self.n, dtype=np.float32), (len(d), 1, self.n, self.n))
        if self.cfg.corr_input == "idio_multi":           # [21d, 63d, 252d, 21d-63d, 63d-252d]
            c3 = self.corr[d]
            c = np.concatenate([c3, c3[:, 0:1] - c3[:, 1:2], c3[:, 1:2] - c3[:, 2:3]], axis=1)
        else:
            c = self.corr[d][:, :1] if self.cfg.corr_input == "idio" else self.corr[d]
        corr = np.concatenate([c, eye], axis=1)                             # (B, 3 or 2, N, N)
        y = self.y[d]
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
        out = {"X": to(Xt), "corr": to(corr), "mkt": to(self.M[d]), "y": to(np.nan_to_num(y)),
               "mask": to(~np.isnan(y))}
        if self.cfg.consensus:
            # past targets: token k (k = 0 oldest .. L-1 = decision date) is at date t - (L-1-k)*stride;
            # its target spans the next `horizon` days -> known at the close of t iff (L-1-k)*stride >= horizon
            L, s, h = self.cfg.n_time_tokens, self.cfg.time_stride, self.cfg.horizon
            lag = (np.arange(L - 1, -1, -1) * s)
            Yt = self.y[self.token_index(d)].transpose(0, 2, 1)             # (B, N, L)
            known = np.isfinite(Yt) & (lag >= h + self.cfg.ctx_gap)[None, None, :]
            out["ytok"] = to(np.where(known, np.clip(np.nan_to_num(Yt), -5, 5), 0.0))
            out["yknown"] = to(known)
        return out


def load_alpha_data(cfg: AlphaConfig, verbose: bool = True) -> AlphaData:
    meta = json.loads((DATA_DIR / "meta.json").read_text())
    tickers = meta["tickers"]
    feats = pd.read_parquet(DATA_DIR / "features.parquet")
    feat_names = [c for c in feats.columns if c != "sector"]
    dates = feats.index.get_level_values("date").unique().sort_values()
    D, N = len(dates), len(tickers)

    def to_cube(df: pd.DataFrame, cols) -> np.ndarray:
        full = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
        return df.reindex(full)[cols].values.reshape(D, N, len(cols)).astype(np.float32)

    X = to_cube(feats, feat_names)
    # cross-sectional z-score per date & feature (uses only that date's cross-section -> no look-ahead)
    mu = np.nanmean(X, axis=1, keepdims=True)
    sd = np.nanstd(X, axis=1, keepdims=True)
    if cfg.feat_transform == "rankgauss":
        from scipy.stats import norm, rankdata
        r = rankdata(X, axis=1, nan_policy="omit")                          # per date & feature, NaN stay NaN
        cnt = np.isfinite(X).sum(1, keepdims=True)
        X = norm.ppf((r - 0.5) / np.maximum(cnt, 1))
    else:
        X = np.clip((X - mu) / np.where(sd > 0, sd, np.nan), -cfg.feat_clip, cfg.feat_clip)
    X = np.nan_to_num(X).astype(np.float32)

    tg = pd.read_parquet(DATA_DIR / "targets.parquet")
    h = cfg.horizon
    T = to_cube(tg, [f"target_{h}d", f"fwd_idio_{h}d", f"trail_mean_{h}d", f"fwd_ret_{h}d"])
    target, fwd, trail, fwd_ret = (T[..., k] for k in range(4))
    if cfg.target_kind == "ml_alpha":          # baseline ML target; the forecast is the prediction itself
        target = to_cube(tg, [f"ml_alpha_{h}d"])[..., 0]
        trail = np.zeros_like(trail)
    elif cfg.target_kind == "ml_alpha_dm":     # ML target minus its trailing mean; forecast = prediction + trail
        Tm = to_cube(tg, [f"ml_target_{h}d", f"ml_trail_{h}d"])
        target, trail = Tm[..., 0], Tm[..., 1]

    M = pd.read_parquet(DATA_DIR / "market_features.parquet").reindex(dates)
    if cfg.corr_input in ("idio", "idio_multi"):
        M = M.drop(columns=[c for c in RAW_CORR_MARKET if c in M.columns])

    names = ([f"idio_corr_{w}d" for w in (21, 63, 252)] if cfg.corr_input == "idio_multi"
             else [f"idio_corr_{cfg.corr_window}d", f"raw_corr_{cfg.corr_window}d"])
    corr = np.zeros((D, len(names), N, N), dtype=np.float32)
    for k, name in enumerate(names):
        C, cd, ct = load_matrices(name)
        assert ct == tickers
        corr[dates.get_indexer(cd), k] = C

    # ---- splits on decision dates ----
    L, s = cfg.n_time_tokens, cfg.time_stride
    first = max((L - 1) * s, int(np.argmax(corr[:, 0, 0, 1] != 0)), dates.searchsorted(pd.Timestamp(cfg.train_start)))
    days = np.arange(first, D - h)
    days = days[np.isfinite(target[days]).mean(1) > 0.9]
    t_end = dates[np.minimum(days + h, D - 1)]
    dd = dates[days]
    idx = {"train": days[t_end <= pd.Timestamp(cfg.train_end)],
           "val": days[(dd > pd.Timestamp(cfg.train_end)) & (t_end <= pd.Timestamp(cfg.val_end))],
           "test": days[dd >= pd.Timestamp(cfg.test_start)]}
    wk = pd.Series(np.arange(D), index=dates).groupby(dates.to_period("W-FRI")).max().values
    week_idx = {k: np.intersect1d(v, wk) for k, v in idx.items()}

    tr = idx["train"]
    Mv = M.values.astype(np.float64)
    mmu, msd = np.nanmean(Mv[tr], 0), np.nanstd(Mv[tr], 0) + 1e-8
    M = np.nan_to_num((Mv - mmu) / msd).astype(np.float32)
    if cfg.mkt_clip > 0:
        M = np.clip(M, -cfg.mkt_clip, cfg.mkt_clip)
    if cfg.target_xs_demean:
        target = target - np.nanmean(target, axis=1, keepdims=True)
    y_scale = float(np.nanstd(target[tr]))

    sector_names = sorted(set(meta["sectors"]))
    sector_ids = np.array([sector_names.index(s_) for s_ in meta["sectors"]])
    ad = AlphaData(cfg, dates, tickers, sector_ids, sector_names, feat_names, X, M, corr, target / y_scale,
                   fwd, trail, fwd_ret, y_scale, idx, week_idx)
    drop = set(REDUNDANT) if cfg.drop_redundant else set()
    if cfg.corr_input in ("idio", "idio_multi"):
        drop |= set(RAW_CORR_FEATURES)
    keep = set(V1_FEATURES) if cfg.feature_set == "v1" else set(feat_names)
    ad.feat_idx = np.array([k for k, f in enumerate(feat_names) if f in keep and f not in drop])
    if verbose:
        print(f"X {X.shape} | market {M.shape} | corr {corr.shape} | target std {y_scale:.4f} (h={h}d)")
        for k in idx:
            print(f"{k:5s}: {len(idx[k]):5d} days ({len(week_idx[k])} week-ends)  "
                  f"{dates[idx[k][0]].date()} -> {dates[idx[k][-1]].date()}")
    return ad
