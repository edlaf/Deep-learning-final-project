"""Data loading (same universe rules as the baseline notebook) and daily covariance matrices.

Every matrix stamped at day d only uses returns of days <= d (no forward bias).
"""
import json
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from .config import COV_DIR, RAW_DATA_DIR, Config
from .transforms import triu_flat, untriu_flat

FF_COLS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]


def load_ff_daily(cfg: Config) -> pd.DataFrame:
    ff = pd.read_csv(RAW_DATA_DIR / "FamaFrench_5_Factors_daily_returns.csv")
    ff["date"] = pd.to_datetime(ff["Date"].astype(str), format="%Y%m%d")
    ff = ff.drop(columns="Date").set_index("date")
    ff = ff / 100.0
    return ff.loc[cfg.start_date:cfg.end_date]


def load_universe_prices(cfg: Config) -> Tuple[pd.DataFrame, Dict[str, str], pd.DataFrame]:
    """Daily adj-close panel for the top-N universe, sector map, daily FF5 factors."""
    prices = pd.read_parquet(RAW_DATA_DIR / "sp500_prices_with_metadata.parquet")
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices[(prices["date"] >= cfg.start_date) & (prices["date"] <= cfg.end_date)]
    ff = load_ff_daily(cfg)
    prices = prices[prices["date"].isin(set(ff.index))]

    panel = prices.pivot_table(index="date", columns="ticker", values="adj_close").ffill(limit=5)
    valid = panel.columns[panel.notna().sum() >= int(len(panel) * cfg.min_coverage)]

    pre = prices[(prices["date"] < cfg.universe_selection_end) & prices["ticker"].isin(valid)]
    dollar_vol = (pre["close_unadj"] * pre["volume"]).groupby(pre["ticker"]).mean()
    top = set(dollar_vol.nlargest(cfg.universe_top_n).index)
    panel = panel[[c for c in panel.columns if c in top]]

    meta = pd.read_csv(RAW_DATA_DIR / "sp500_metadata.csv")
    sector_map = meta.set_index("ticker")["sector"].to_dict()
    return panel, sector_map, ff


def daily_returns(panel: pd.DataFrame) -> pd.DataFrame:
    """Daily simple returns starting the day after every stock has a price; residual gaps -> 0."""
    first_full = panel.apply(lambda s: s.first_valid_index()).max()
    rets = panel.pct_change(fill_method=None).loc[first_full:].iloc[1:]
    return rets.fillna(0.0)


def order_stocks(rets: pd.DataFrame, sector_map: Dict[str, str], cfg: Config) -> list:
    """Order stocks by sector, then by hierarchical clustering inside each sector.

    Uses training-period data only. Gives the correlation 'image' block structure so that
    convolutions see meaningful neighbourhoods.
    """
    train = rets.loc[: cfg.train_end]
    order = []
    sectors = pd.Series({t: sector_map.get(t, "Unknown") for t in rets.columns})
    for sec in sorted(sectors.unique()):
        names = sectors[sectors == sec].index.tolist()
        if len(names) <= 2:
            order += sorted(names)
            continue
        corr = train[names].corr().values
        dist = np.sqrt(np.clip(0.5 * (1 - corr), 0, None))
        np.fill_diagonal(dist, 0)
        Z = linkage(squareform(dist, checks=False), method="average")
        order += [names[i] for i in leaves_list(Z)]
    return order


def realized_cov(R: np.ndarray, window: int) -> np.ndarray:
    """Rolling realized (non-demeaned) covariance, per-day scale: sum_{s=d-w+1..d} r_s r_s' / w.

    out[d] uses returns of days d-w+1..d only. First w-1 entries are NaN.
    """
    D, n = R.shape
    out = np.full((D, n, n), np.nan, dtype=np.float32)
    for d in range(window - 1, D):
        X = R[d - window + 1 : d + 1]
        out[d] = (X.T @ X) / window
    return out


# ---------------------------------------------------------------- parquet I/O

def save_cov_parquet(C: np.ndarray, dates: pd.DatetimeIndex, tickers: list, name: str = "realized_5d") -> None:
    """Save daily matrices as parquet, one file per year; columns = upper triangle 'TICKER_i|TICKER_j'."""
    out_dir = COV_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(tickers)
    iu = np.triu_indices(n)
    cols = [f"{tickers[i]}|{tickers[j]}" for i, j in zip(*iu)]
    keep = ~np.isnan(C[:, 0, 0])
    flat = triu_flat(C[keep]).astype(np.float32)
    df = pd.DataFrame(flat, index=pd.DatetimeIndex(dates[keep], name="date"), columns=cols)
    for year, part in df.groupby(df.index.year):
        part.to_parquet(out_dir / f"{year}.parquet")
    (out_dir / "tickers.json").write_text(json.dumps(tickers))


def load_cov_parquet(name: str = "realized_5d") -> Tuple[np.ndarray, pd.DatetimeIndex, list]:
    in_dir = COV_DIR / name
    tickers = json.loads((in_dir / "tickers.json").read_text())
    df = pd.concat([pd.read_parquet(p) for p in sorted(in_dir.glob("*.parquet"))]).sort_index()
    return untriu_flat(df.values, len(tickers)), df.index, tickers
