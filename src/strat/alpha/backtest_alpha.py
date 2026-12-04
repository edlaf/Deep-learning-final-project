"""Backtest the DL alpha (consensus + Qwen, last epoch, no selection) with the baseline strategy machinery.

    python -m src.strat.alpha.backtest_alpha
Alphas = cross-sectional z-score of the forecast of the next-5-day idio return at each rebalancing date.
"""
import numpy as np
import pandas as pd
import torch

from src.strat.corr_matrix_filtering import backtest as bt
from src.strat.corr_matrix_filtering.evaluate import dm_test  # noqa: F401  (used by bt tests)

from .config import CKPT_DIR, FIG_DIR, AlphaConfig
from .dataset import load_alpha_data
from .models import AlphaNet
from .train import get_device, predict

pd.set_option("display.width", 250)
TAG, EPOCH = "all_cons_qwen", 19


def dl_alphas(dates: pd.DatetimeIndex, tag: str = TAG, epoch: int = EPOCH) -> pd.DataFrame:
    ck = torch.load(CKPT_DIR / "epochs" / f"alpha_{tag}_ep{epoch:02d}.pt", map_location="cpu", weights_only=False)
    c = AlphaConfig(**{k: v for k, v in ck["cfg"].items() if k in AlphaConfig.__dataclass_fields__})
    data = load_alpha_data(c, verbose=False)
    dev = get_device(c)
    m = AlphaNet(c, data.n_feat, data.M.shape[-1], len(data.sector_names)).to(dev)
    m.load_state_dict(ck["model"])
    di = np.array([data.dates.searchsorted(dt, side="right") - 1 for dt in dates])   # last trading day <= dt
    fc = predict(m, data, di, dev) + data.trail[di]
    A = pd.DataFrame(fc, index=dates, columns=data.tickers)
    return A.sub(A.mean(1), axis=0).div(A.std(1), axis=0)


def perf(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    return {"CAGR": eq.iloc[-1] ** (52 / len(r)) - 1, "Vol": r.std() * np.sqrt(52),
            "Sharpe": r.mean() / r.std() * np.sqrt(52), "MaxDD": (eq / eq.cummax() - 1).min()}


def wf_alphas(name: str, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Walk-forward forecasts (data/wf_<name>.parquet) at the last trading day <= each rebalancing date, z-scored."""
    from .config import DATA_DIR
    fc = pd.read_parquet(DATA_DIR / f"wf_{name}.parquet")
    A = fc.reindex(fc.index[fc.index.searchsorted(dates, side="right") - 1])
    A.index = dates
    return A.sub(A.mean(1), axis=0).div(A.std(1), axis=0)


def tails(A: pd.DataFrame, q: float) -> pd.DataFrame:
    """Keep the top q and bottom q of each date's cross-section, set the middle to 0."""
    hi, lo = A.quantile(1 - q, axis=1), A.quantile(q, axis=1)
    keep = A.ge(hi, axis=0) | A.le(lo, axis=0)
    return A.where(keep | A.isna(), 0.0)


def weekly_ic(A: pd.DataFrame, data) -> tuple:
    """Rank IC of a weekly alpha vs the next-5-day idio return (same yardstick for every alpha)."""
    from scipy import stats
    ics = []
    for dt in A.index:
        di = data.dates.searchsorted(dt, side="right") - 1
        a, f = A.loc[dt].reindex(data.tickers).values, data.fwd[di]
        ok = np.isfinite(a) & np.isfinite(f)
        if ok.sum() > 10:
            ics.append(stats.spearmanr(a[ok], f[ok])[0])
    ics = np.array(ics)
    return ics.mean(), ics.mean() / ics.std() * np.sqrt(len(ics))


if __name__ == "__main__":
    import sys
    ns = bt.load_baseline_namespace()
    base_a = bt.compute_alphas(ns)
    args = sys.argv[1:]
    q = None
    if "--tails" in args:
        k = args.index("--tails"); q = float(args[k + 1]); args = args[:k] + args[k + 2:]
    names = args
    alphas = {"baseline ML alpha": base_a}
    for n in names:                                  # "ckpt:<tag>" = DL checkpoint (last epoch), else walk-forward
        if n.startswith("ckpt:"):
            alphas[n[5:]] = dl_alphas(base_a.index, n[5:], 19).reindex(columns=base_a.columns)
        else:
            alphas[n] = wf_alphas(n, base_a.index).reindex(columns=base_a.columns)
    if q is not None:                                # add top/bottom-q versions of every alpha
        for k in list(alphas):
            alphas[f"{k} | top/bottom {int(q * 100)}%"] = tails(alphas[k], q)
    data = load_alpha_data(AlphaConfig(), verbose=False)
    print("weekly rank IC vs next-5-day idio return (107 rebalancing dates):")
    for k, A in alphas.items():
        m, t = weekly_ic(A, data)
        c = np.nanmean([np.corrcoef(A.loc[d].fillna(0), base_a.loc[d].fillna(0))[0, 1] for d in base_a.index])
        print(f"  {k:28s} IC {m:+.4f} (t {t:+.2f})   corr with baseline ML alpha {c:+.2f}")
    covs = {"baseline cov": bt.cov_baseline(ns), "v3 LW k=10": bt.cov_from_daily_parquet("diffusion_v3")}
    from src.strat.corr_matrix_filtering.config import COV_DIR
    for nm in ["diffusion_v3x", "diffusion_v3x_k5", "diffusion_v3x_k3"]:   # covariance with the alpha inputs
        if (COV_DIR / nm).exists():
            covs[nm.replace("diffusion_", "") + " (alpha inputs)"] = bt.cov_from_daily_parquet(nm)
    res, rows = {}, []
    for an, A in alphas.items():
        for cn, cf in covs.items():
            out = bt.run_backtest_with_cov(ns, A, cf, label=f"{an} | {cn}")
            for s, df in out.items():
                res[(an, cn, s)] = df["return"]
    for (an, cn, s), r in res.items():
        z, p = bt.sharpe_diff_test(r, res[("baseline ML alpha", "baseline cov", s)])
        t, pt = bt.paired_return_test(r, res[("baseline ML alpha", "baseline cov", s)])
        rows.append({"strategy": s, "alpha": an, "cov": cn, **perf(r), "JK z vs baseline": z, "p": p,
                     "NW t ret diff": t, "p ret": pt})
    T = pd.DataFrame(rows).sort_values(["strategy", "Sharpe"], ascending=[True, False])
    T.to_csv(FIG_DIR / "backtest_alpha_vs_ml.csv", index=False)
    print(T.round(4).to_string(index=False))
