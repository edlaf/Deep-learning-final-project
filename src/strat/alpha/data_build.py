"""Builds the alpha dataset: idiosyncratic returns, idio / raw correlation matrices, ~70 stock features,
market features and targets. Every value stamped at day t uses information available at the close of t only.

Outputs (src/strat/alpha/data/):
    features.parquet          long  (date, ticker) -> sector + stock features
    market_features.parquet   wide  date -> market / regime features
    returns.parquet           wide  date x ticker daily price returns
    idio_returns.parquet      wide  date x ticker daily FF5 residual returns  eps_t = r_t - rf_t - beta_{t-1}' f_t
    targets.parquet           long  (date, ticker) -> fwd idio returns, trailing means, targets (h = 1, 5)
    matrices/{idio,raw}_corr_63d/<year>.parquet   daily 63d correlation matrices (strict upper triangle)
    meta.json                 tickers (sector/cluster order), sectors, feature names
"""
import json
import time
from typing import Dict

import numpy as np
import pandas as pd

from ..corr_matrix_filtering.data import FF_COLS, load_ff_daily, order_stocks
from .config import DATA_DIR, MAT_DIR, PROJECT_ROOT, AlphaConfig


# --------------------------------------------------------------------------- raw panels

def load_panels(cfg: AlphaConfig):
    raw = pd.read_parquet(PROJECT_ROOT / "data" / "sp500_prices_with_metadata.parquet")
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw[(raw["date"] >= cfg.start_date) & (raw["date"] <= cfg.end_date)]
    ff = load_ff_daily(cfg)
    raw = raw[raw["date"].isin(set(ff.index))]

    adj = raw.pivot_table(index="date", columns="ticker", values="adj_close").ffill(limit=5)
    valid = adj.columns[adj.notna().sum() >= int(len(adj) * 0.8)]
    pre = raw[(raw["date"] < cfg.universe_selection_end) & raw["ticker"].isin(valid)]
    dv = (pre["close_unadj"] * pre["volume"]).groupby(pre["ticker"]).mean()      # same rule as the baseline
    tickers = sorted(dv.nlargest(cfg.universe_top_n).index)
    raw = raw[raw["ticker"].isin(tickers)]

    piv = lambda col: raw.pivot_table(index="date", columns="ticker", values=col).reindex(index=adj.index, columns=tickers)
    panels = {"adj": adj[tickers], "open": piv("open"), "high": piv("high"), "low": piv("low"),
              "unadj": piv("close_unadj"), "volume": piv("volume"),
              "div": piv("dividends").fillna(0.0)}
    meta = pd.read_csv(PROJECT_ROOT / "data" / "sp500_metadata.csv").set_index("ticker")["sector"].to_dict()
    return panels, ff.reindex(adj.index).fillna(0.0), meta


# --------------------------------------------------------------------------- FF5 rolling regression

def rolling_ff5(re: pd.DataFrame, F: pd.DataFrame, W: int):
    """Rolling OLS re_i = a + b' f over the window [t-W+1, t] for all stocks at once (cumulative sums).

    Returns betas (D, 6, N) [intercept + 5 betas], R2 (D, N); NaN unless the full window is observed.
    """
    D, N = re.shape
    X = np.column_stack([np.ones(D), F.values])                       # (D, 6)
    Y = re.values
    ok = ~np.isnan(Y)
    Y0 = np.where(ok, Y, 0.0)
    cs = lambda a: np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)])
    win = lambda c: c[W:] - c[:-W]                                     # sums over windows ending at t = W-1..D-1
    Sxx = win(cs(X[:, :, None] * X[:, None, :]))                       # (D-W+1, 6, 6)
    Sxy = win(cs(X[:, :, None] * Y0[:, None, :]))                      # (D-W+1, 6, N)
    Syy = win(cs(Y0 ** 2))
    Sy = win(cs(Y0))
    cnt = win(cs(ok.astype(float)))
    B = np.linalg.solve(Sxx, Sxy)                                      # (D-W+1, 6, N)
    sse = Syy - np.einsum("tkn,tkn->tn", B, Sxy)
    sst = Syy - Sy ** 2 / W
    r2 = 1 - sse / np.maximum(sst, 1e-12)
    full = cnt >= W
    B = np.where(full[:, None, :], B, np.nan)
    r2 = np.where(full, r2, np.nan)
    betas = np.full((D, 6, N), np.nan); betas[W - 1:] = B
    R2 = np.full((D, N), np.nan); R2[W - 1:] = r2
    return betas, R2


# --------------------------------------------------------------------------- matrices

def rolling_corr(E: np.ndarray, W: int) -> np.ndarray:
    """(D, N, N) correlation of the last W rows (NaN -> 0, zero-variance rows -> 0 correlation)."""
    D, N = E.shape
    E = np.nan_to_num(E)
    out = np.full((D, N, N), np.nan, dtype=np.float32)
    for t in range(W - 1, D):
        X = E[t - W + 1 : t + 1]
        X = X - X.mean(0)
        sd = np.sqrt((X ** 2).sum(0))
        sd = np.where(sd > 0, sd, np.inf)
        C = (X.T @ X) / np.outer(sd, sd)
        np.fill_diagonal(C, 1.0)
        out[t] = C
    return out


def save_matrices(M: np.ndarray, dates: pd.DatetimeIndex, tickers: list, name: str):
    out = MAT_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    iu = np.triu_indices(len(tickers), 1)
    keep = ~np.isnan(M[:, 0, 0])
    df = pd.DataFrame(M[keep][:, iu[0], iu[1]].astype(np.float32), index=pd.DatetimeIndex(dates[keep], name="date"),
                      columns=[f"{tickers[i]}|{tickers[j]}" for i, j in zip(*iu)])
    for y, part in df.groupby(df.index.year):
        part.to_parquet(out / f"{y}.parquet")
    (out / "tickers.json").write_text(json.dumps(tickers))


def load_matrices(name: str):
    d = MAT_DIR / name
    tickers = json.loads((d / "tickers.json").read_text())
    df = pd.concat([pd.read_parquet(p) for p in sorted(d.glob("*.parquet"))]).sort_index()
    n = len(tickers)
    iu = np.triu_indices(n, 1)
    M = np.zeros((len(df), n, n), dtype=np.float32)
    M[:, iu[0], iu[1]] = df.values
    M[:, iu[1], iu[0]] = df.values
    M[:, np.arange(n), np.arange(n)] = 1.0
    return M, df.index, tickers


# --------------------------------------------------------------------------- features

def _rsi(p: pd.DataFrame, w: int = 14) -> pd.DataFrame:
    d = p.diff()
    up = d.clip(lower=0).rolling(w).mean()
    dn = (-d.clip(upper=0)).rolling(w).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _sector_relative(x: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    return x - x.T.groupby(sectors).transform("mean").T


def build(cfg: AlphaConfig = AlphaConfig(), verbose: bool = True) -> Dict[str, object]:
    t0 = time.time()
    log = (lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a)) if verbose else (lambda *a: None)
    P, ff, sector_map = load_panels(cfg)
    adj, op, hi, lo, unadj, vol, div = (P[k] for k in ["adj", "open", "high", "low", "unadj", "volume", "div"])
    r = adj.pct_change(fill_method=None)
    log(f"panels {adj.shape}, {adj.index[0].date()} -> {adj.index[-1].date()}")

    # stock order: sector, then hierarchical clustering on training data (same as the covariance module)
    tickers = order_stocks(r.loc[r.dropna().index.min():].fillna(0.0), sector_map, cfg)
    adj, op, hi, lo, unadj, vol, div, r = (x[tickers] for x in (adj, op, hi, lo, unadj, vol, div, r))
    sectors = pd.Series({t: sector_map.get(t, "Unknown") for t in tickers})
    dates = adj.index

    # ---- FF5 residuals (betas at t-1 -> no look-ahead in eps_t) ----
    re = r.sub(ff["RF"], axis=0)
    betas, R2 = rolling_ff5(re, ff[FF_COLS], cfg.beta_window)
    b_prev = np.concatenate([np.full((1, 6, len(tickers)), np.nan), betas[:-1]])
    sys_ret = np.einsum("tkn,tk->tn", b_prev[:, 1:, :], ff[FF_COLS].values)
    eps = pd.DataFrame(re.values - sys_ret, index=dates, columns=tickers)
    sys_ret = pd.DataFrame(sys_ret, index=dates, columns=tickers)
    log("FF5 rolling regression done")

    F: Dict[str, pd.DataFrame] = {}
    # momentum / reversal
    for k in [1, 5, 20, 60, 120, 252]:
        F[f"ret_{k}d"] = adj.pct_change(k, fill_method=None)
    F["mom_12_1"] = adj.shift(21) / adj.shift(252) - 1
    # price vs moving averages: (P - MA_k) / P
    for k in [5, 10, 20, 50, 100, 200]:
        F[f"dist_ma_{k}"] = (adj - adj.rolling(k).mean()) / adj
    F["p_to_high_252"] = adj / adj.rolling(252).max() - 1
    F["p_to_low_252"] = adj / adj.rolling(252).min() - 1
    F["rsi_14"] = _rsi(adj, 14)
    e12, e26 = adj.ewm(span=12, adjust=False).mean(), adj.ewm(span=26, adjust=False).mean()
    macd = e12 - e26
    F["macd_norm"] = (macd - macd.ewm(span=9, adjust=False).mean()) / adj
    m20, s20 = adj.rolling(20).mean(), adj.rolling(20).std()
    F["bb_pos_20"] = (adj - m20) / (2 * s20).replace(0, np.nan)
    # volatility / distribution
    for k in [5, 20, 60, 252]:
        F[f"vol_{k}d"] = r.rolling(k).std()
    F["vol_ratio_5_60"] = F["vol_5d"] / F["vol_60d"]
    F["downvol_60"] = np.sqrt((r.clip(upper=0) ** 2).rolling(60).mean())
    F["skew_60"] = r.rolling(60).skew()
    F["kurt_60"] = r.rolling(60).kurt()
    F["max_ret_20"] = r.rolling(20).max()
    F["min_ret_20"] = r.rolling(20).min()
    F["parkinson_vol_20"] = np.sqrt((np.log(hi / lo) ** 2).rolling(20).mean() / (4 * np.log(2)))
    F["hl_range_5"] = ((hi - lo) / adj).rolling(5).mean()
    # overnight / intraday (OHLC are split-adjusted like adj_close)
    on, intra = op / adj.shift(1) - 1, adj / op - 1
    for k in [5, 20]:
        F[f"overnight_ret_{k}"] = on.rolling(k).sum()
        F[f"intraday_ret_{k}"] = intra.rolling(k).sum()
    # liquidity (adj price x split-adjusted volume = dollar volume)
    dvol = adj * vol
    F["log_dvol_20"] = np.log(dvol.rolling(20).mean())
    F["volume_z_5_60"] = np.log(vol.rolling(5).mean() / vol.rolling(60).mean())
    F["amihud_20"] = (r.abs() / dvol.replace(0, np.nan)).rolling(20).mean() * 1e9
    F["div_yield_252"] = div.rolling(252).sum() / unadj
    # factor exposures / idiosyncratic features
    for j, c in enumerate(["alpha"] + FF_COLS):
        name = "ff_alpha_ann" if c == "alpha" else f"beta_{c.lower().replace('-rf', '')}"
        F[name] = pd.DataFrame(betas[:, j, :] * (252 if c == "alpha" else 1), index=dates, columns=tickers)
    F["ff_r2_252"] = pd.DataFrame(R2, index=dates, columns=tickers)
    for k in [1, 5, 20, 60, 120]:
        F[f"idio_ret_{k}d"] = eps.rolling(k).sum()
    F["idio_mom_12_1"] = eps.shift(21).rolling(231).sum()
    for k in [63, 252]:
        F[f"idio_vol_{k}d"] = eps.rolling(k).std()
    F["idio_share_63"] = eps.rolling(63).var() / r.rolling(63).var()
    for k in [5, 20]:
        F[f"sys_ret_{k}d"] = sys_ret.rolling(k).sum()           # projection of returns on the factors
    # sector-relative
    for k in ["ret_20d", "ret_60d", "idio_ret_20d"]:
        F[f"{k}_sector_rel"] = _sector_relative(F[k], sectors)
    # ---- features of the baseline ML model, at its weekly horizons (all trailing windows) ----
    F["ret_10d"] = adj.pct_change(10, fill_method=None)                          # rev_2w
    F["vol_130d"] = r.rolling(130).std()                                         # vol_26w
    F["vol_change_20_60"] = F["vol_20d"] / F["vol_60d"]                          # vol_4w / vol_12w
    r5 = adj.pct_change(5, fill_method=None)                                     # weekly returns on the daily grid
    a = np.stack([r5.shift(5 * k).values for k in range(12)])                    # weeks t, t-1, ..., t-11
    b = np.stack([r5.shift(5 * (k + 1)).values for k in range(12)])              # their previous weeks
    am, bm = np.nanmean(a, 0), np.nanmean(b, 0)
    num = np.nanmean((a - am) * (b - bm), 0)
    F["ret_autocorr_12w"] = pd.DataFrame(num / (np.nanstd(a, 0) * np.nanstd(b, 0)), index=dates, columns=tickers)
    F["rsi_70"] = _rsi(adj, 70)                                                  # rsi_14 on weekly prices
    m100, s100 = adj.rolling(100).mean(), adj.rolling(100).std()
    F["bb_pos_100"] = (adj - m100) / (2 * s100).replace(0, np.nan)               # bollinger 20 weeks
    e60, e130 = adj.ewm(span=60, adjust=False).mean(), adj.ewm(span=130, adjust=False).mean()
    macd_w = e60 - e130
    F["macd_wk"] = (macd_w - macd_w.ewm(span=45, adjust=False).mean()) / adj     # macd 12/26/9 weeks
    log(f"{len(F)} price / factor features")

    # ---- correlation matrices + per-stock structure features ----
    C_idio = rolling_corr(eps.values, cfg.corr_window)
    C_raw = rolling_corr(r.values, cfg.corr_window)
    save_matrices(C_idio, dates, tickers, f"idio_corr_{cfg.corr_window}d")
    save_matrices(C_raw, dates, tickers, f"raw_corr_{cfg.corr_window}d")
    log("correlation matrices saved")
    n = len(tickers)
    ok = ~np.isnan(C_raw[:, 0, 0])
    off = lambda C: (C.sum(-1) - 1) / (n - 1)
    mc_raw = np.full((len(dates), n), np.nan); mc_raw[ok] = off(C_raw[ok])
    mc_idio = np.full((len(dates), n), np.nan); mc_idio[ok] = off(C_idio[ok])
    w_raw, V_raw = np.linalg.eigh(C_raw[ok].astype(np.float64))
    load = V_raw[:, :, -1] * np.sign(V_raw[:, :, -1].sum(-1, keepdims=True))
    mkt_mode = np.full((len(dates), n), np.nan); mkt_mode[ok] = load * np.sqrt(n)
    _, V_id = np.linalg.eigh(np.abs(C_idio[ok]).astype(np.float64))
    cent = np.full((len(dates), n), np.nan); cent[ok] = np.abs(V_id[:, :, -1]) * np.sqrt(n)
    for name, a in [("mean_corr_raw_63", mc_raw), ("mean_corr_idio_63", mc_idio),
                    ("market_mode_loading", mkt_mode), ("idio_centrality", cent)]:
        F[name] = pd.DataFrame(a, index=dates, columns=tickers)

    # ---- multi-horizon IDIO correlation matrices (21d / 252d) and matrix - longer-horizon matrix features ----
    C_id = {63: C_idio}
    for W in (21, 252):
        C_id[W] = rolling_corr(eps.values, W)
        save_matrices(C_id[W], dates, tickers, f"idio_corr_{W}d")
    ok_all = ~np.isnan(C_id[252][:, 0, 0]) & ~np.isnan(C_id[21][:, 0, 0]) & ok
    mc = {}
    for W in (21, 252):
        mc[W] = np.full((len(dates), n), np.nan); mc[W][ok_all] = off(C_id[W][ok_all])
        F[f"mean_corr_idio_{W}"] = pd.DataFrame(mc[W], index=dates, columns=tickers)
    mc[63] = mc_idio
    F["d_mean_corr_idio_21_63"] = F["mean_corr_idio_21"] - F["mean_corr_idio_63"]
    F["d_mean_corr_idio_63_252"] = F["mean_corr_idio_63"] - F["mean_corr_idio_252"]
    # how much each stock's idio correlation row moved: ||C_short[i] - C_long[i]|| / sqrt(n)
    for a_, b_ in [(21, 63), (63, 252)]:
        v = np.full((len(dates), n), np.nan)
        v[ok_all] = np.sqrt(((C_id[a_][ok_all] - C_id[b_][ok_all]) ** 2).sum(-1) / n)
        F[f"corr_row_change_idio_{a_}_{b_}"] = pd.DataFrame(v, index=dates, columns=tickers)
    # centrality on the long-horizon idio matrix and its change
    c252 = np.full((len(dates), n), np.nan)
    _, V252 = np.linalg.eigh(np.abs(C_id[252][ok_all]).astype(np.float64))
    c252[ok_all] = np.abs(V252[:, :, -1]) * np.sqrt(n)
    F["idio_centrality_252"] = pd.DataFrame(c252, index=dates, columns=tickers)
    F["d_idio_centrality_63_252"] = F["idio_centrality"] - F["idio_centrality_252"]
    del V252

    # ---- market / regime features (one row per date) ----
    mkt = ff["Mkt-RF"] + ff["RF"]
    M = pd.DataFrame(index=dates)
    for k in [5, 20, 60]:
        M[f"mkt_ret_{k}d"] = mkt.rolling(k).sum()
    for k in [20, 60]:
        M[f"mkt_vol_{k}d"] = mkt.rolling(k).std()
    for c in ["SMB", "HML", "RMW", "CMA"]:
        M[f"{c}_ret_20d"] = ff[c].rolling(20).sum()
    top_share = np.full(len(dates), np.nan); top_share[ok] = w_raw[:, -1] / n
    M["top_eig_share_raw_63"] = top_share
    M["avg_corr_raw_63"] = np.nanmean(mc_raw, axis=1)
    M["avg_corr_idio_63"] = np.nanmean(mc_idio, axis=1)
    for W in (21, 252):
        M[f"avg_corr_idio_{W}"] = np.nanmean(mc[W], axis=1)
    M["d_avg_corr_idio_21_252"] = M["avg_corr_idio_21"] - M["avg_corr_idio_252"]
    w_id = np.full(len(dates), np.nan); w_id[ok] = np.linalg.eigvalsh(C_idio[ok].astype(np.float64))[:, -1] / n
    M["top_eig_share_idio_63"] = w_id
    fro = np.full(len(dates), np.nan)
    fro[ok_all] = np.sqrt(((C_id[63][ok_all] - C_id[252][ok_all]) ** 2).sum((-1, -2))) / n
    M["corr_change_idio_63_252"] = fro
    M["xs_dispersion_ret_20"] = F["ret_20d"].std(axis=1)
    M["avg_idio_vol_63"] = F["idio_vol_63d"].mean(axis=1)

    # ---- targets: fwd idio return minus its trailing mean (predicted days excluded) ----
    T = {}
    for h in sorted({1, cfg.horizon}):
        fwd = eps.rolling(h).sum().shift(-h)                    # sum of eps_{t+1..t+h}
        trail = h * eps.rolling(cfg.demean_window).mean()       # uses eps_{t-W+1..t} only
        T[f"fwd_idio_{h}d"] = fwd
        T[f"trail_mean_{h}d"] = trail
        T[f"target_{h}d"] = fwd - trail
        T[f"fwd_ret_{h}d"] = adj.shift(-h) / adj - 1
        # the baseline ML target: the rolling FF alpha estimated h days later (window ends at t+h)
        T[f"ml_alpha_{h}d"] = F["ff_alpha_ann"].shift(-h)
        # ... minus its own trailing mean (alpha estimates at t-W+1..t, all known at t; predicted day excluded)
        T[f"ml_trail_{h}d"] = F["ff_alpha_ann"].rolling(cfg.demean_window).mean()
        T[f"ml_target_{h}d"] = T[f"ml_alpha_{h}d"] - T[f"ml_trail_{h}d"]

    # ---- save ----
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    long = lambda d: pd.concat({k: v.stack(future_stack=True) for k, v in d.items()}, axis=1).astype(np.float32)
    feats = long(F)
    feats.index.names = ["date", "ticker"]
    feats.insert(0, "sector", feats.index.get_level_values("ticker").map(sectors))
    feats.to_parquet(DATA_DIR / "features.parquet")
    tg = long(T); tg.index.names = ["date", "ticker"]
    tg.to_parquet(DATA_DIR / "targets.parquet")
    M.astype(np.float32).to_parquet(DATA_DIR / "market_features.parquet")
    r.to_parquet(DATA_DIR / "returns.parquet")
    eps.to_parquet(DATA_DIR / "idio_returns.parquet")
    (DATA_DIR / "meta.json").write_text(json.dumps({
        "tickers": tickers, "sectors": sectors.tolist(), "stock_features": list(F), "market_features": list(M.columns),
        "targets": list(T), "horizon": cfg.horizon, "demean_window": cfg.demean_window}, indent=1))
    log(f"saved: features {feats.shape}, targets {tg.shape}, market {M.shape}")
    return {"features": feats, "targets": tg, "market": M, "tickers": tickers}


if __name__ == "__main__":
    build()
