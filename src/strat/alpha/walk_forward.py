"""Walk-forward training of the alpha model over the test period (as the baseline ML, which refits every week
on the last 2 years).

    python -m src.strat.alpha.walk_forward <run> [<run> ...]

At each refit date R (every `every` trading days from the test start) a fresh model is trained, with fixed
hyper-parameters and a fixed number of epochs (no validation, no selection), on the decision days d such that
  * d + horizon <= R  (the target of d is fully realised at the close of R -> no look-ahead), and
  * d >= R - window   (rolling window; window=None -> expanding from 2004).
It then predicts every decision day in [R, next refit). Predictions are saved to data/wf_<run>.parquet.

Signal post-processing (alpha = prediction - rolling mean of the stock's own past predictions, the current
prediction excluded): saved to data/wf_<run>_dm.parquet. Walk-forward predictions start PRE days before the test
so that the rolling mean is available from the first test day.
"""
import sys
import time

import numpy as np
import pandas as pd

from .config import DATA_DIR, FIG_DIR, AlphaConfig
from .dataset import load_alpha_data
from .run_train import QWEN, SMALL
from .train import evaluate, get_device, predict, train_model

BASE = dict(feature_set="v2", feat_transform="rankgauss", drop_redundant=False, mkt_clip=5.0, target_xs_demean=True,
            input_norm=True, dropout=0.2, epochs=10, **SMALL)
CONS = dict(consensus=True, ctx_gap=5)
WF_RUNS = {
    # name: (config overrides, rolling window in trading days or None = expanding, refit every n trading days)
    "wf_small_idio_2y": (dict(), 504, 20),
    "wf_small_ml_2y": (dict(target_kind="ml_alpha"), 504, 20),
    "wf_consqwen_ml_2y": (dict(target_kind="ml_alpha", **CONS, **QWEN), 504, 20),
    # ML target, loss on pred - rolling mean of the past 4 weekly predictions (pred excluded) - real
    "wf_small_ml_rp_2y": (dict(target_kind="ml_alpha", loss_rollpred=4), 504, 20),
    "wf_consqwen_idio_2y": (dict(**CONS, **QWEN), 504, 20),
    "wf_small_idio_exp": (dict(), None, 63),
}
PRED_WINDOW = 60          # rolling window of the prediction mean (trading days)
PRE = 80                  # predictions start PRE trading days before the test start


def rank_ic(S: np.ndarray, data, d: np.ndarray):
    from scipy import stats
    ic = []
    for i, t in enumerate(d):
        ok = np.isfinite(S[i]) & np.isfinite(data.fwd[t])
        ic.append(stats.spearmanr(S[i][ok], data.fwd[t][ok])[0] if ok.sum() > 10 else np.nan)
    ic = np.array(ic); ic = ic[np.isfinite(ic)]
    return ic.mean(), ic.mean() / ic.std() * np.sqrt(len(ic) / 5)      # /5: overlapping 5-day targets


def run(name: str):
    over, window, every = WF_RUNS[name]
    cfg = AlphaConfig(**{**BASE, **over})
    data = load_alpha_data(cfg, verbose=False)
    dev = get_device(cfg)
    D, h = len(data.dates), cfg.horizon
    first = data.idx["train"][0]
    valid = np.arange(first, D - h)
    valid = valid[np.isfinite(data.y[valid]).mean(1) > 0.9]           # decision days with a usable target
    test = data.idx["test"]
    span = np.arange(test[0] - PRE, test[-1] + 1)                       # warm-up days (val period) + test
    refits = span[::every]
    preds, t0 = [], time.time()
    for j, r in enumerate(refits):
        lo = first if window is None else r - window
        tr = valid[(valid + h <= r) & (valid >= lo)]                    # targets realised by the close of r
        model, _ = train_model(data, cfg, dev, verbose=False, train_idx=tr, do_val=False)
        nxt = refits[j + 1] if j + 1 < len(refits) else span[-1] + 1
        pd_days = span[(span >= r) & (span < nxt)]
        preds.append((pd_days, predict(model, data, pd_days, dev)))
        print(f"[{name}] refit {j+1}/{len(refits)} at {data.dates[r].date()}: {len(tr)} train days "
              f"({data.dates[tr[0]].date()} -> {data.dates[tr[-1]].date()}), last target ends "
              f"{data.dates[tr[-1] + h].date()}  {time.time()-t0:.0f}s", flush=True)
    d = np.concatenate([p[0] for p in preds])
    P = np.concatenate([p[1] for p in preds])
    fc = pd.DataFrame(P + data.trail[d], index=data.dates[d], columns=data.tickers)   # the forecast
    # alpha = prediction - rolling mean of the past predictions of the same stock (current one excluded)
    dm = fc - fc.rolling(PRED_WINDOW, min_periods=PRED_WINDOW).mean().shift(1)
    fc.to_parquet(DATA_DIR / f"wf_{name}.parquet")
    dm.to_parquet(DATA_DIR / f"wf_{name}_dm.parquet")
    te = np.isin(d, test); wk = np.isin(d, data.week_idx["test"])
    row = {"run": name}
    for lab, S in [("pred", fc.values), ("pred - rolling pred", dm.values)]:
        a, ta = rank_ic(S[te], data, d[te]); w, tw = rank_ic(S[wk], data, d[wk])
        row.update({f"IC {lab}": a, f"t {lab}": ta, f"IC wk {lab}": w})
        print(f"[{name}] TEST {lab:20s}: IC {a:+.4f} (t {ta:+.2f}) | week-ends IC {w:+.4f}", flush=True)
    f = FIG_DIR / "walk_forward_ic.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    pd.concat([old[old.get("run", pd.Series(dtype=str)) != name] if len(old) else old, pd.DataFrame([row])]).to_csv(f, index=False)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
