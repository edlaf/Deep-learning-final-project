"""v3: diffusion on top of Ledoit-Wolf 252d (learned per-date convex mix LW <-> diffusion), frozen v2 autoencoder.

    python -m src.strat.corr_matrix_filtering.run_v3
"""
import sys

import numpy as np
import pandas as pd

from .config import CKPT_DIR, Config
from .data import save_cov_parquet
from .evaluate import PREV, STRAT, baseline_covs, calibrate, forecast_metrics, postprocess, qlike_optimal_scale, summarize
from .features import build_dataset
from .train import get_device, load_checkpoint, predict_images, save_checkpoint, train_autoencoder, train_diffusion
from .transforms import image_to_cov

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
# usage: run_v3 [k]   k = rank of B in R = normalise(B B^T + D); k=10 reuses the frozen v2 autoencoder,
# any other k retrains the autoencoder with a k-factor head (B is n x k, B B^T is still n x n)
K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
TAG = "v3" if K == 10 else f"v3_k{K}"
cfg = Config(run_name=TAG, head="factor", n_factors=K, lambda_qlike=1.0, lambda_gmv=0.25, base="lw252",
             compare_optimizers=False)
ds = build_dataset(cfg, save_parquet=False)
dev = get_device(cfg)
if K == 10:
    ae, _, _ = load_checkpoint(ds, Config(run_name="v2", head="factor", lambda_qlike=1.0, lambda_gmv=0.25), dev,
                               name="v2_corr_diffusion")
else:
    ae = train_autoencoder(ds, cfg, dev)
    ae = ae[0] if isinstance(ae, tuple) else ae
model, diff, hist = train_diffusion(ds, ae, cfg, dev)
save_checkpoint(ae, model, cfg, ds, name=f"{TAG}_corr_diffusion")
pd.DataFrame(hist).to_csv(CKPT_DIR / f"{TAG}_history.csv", index=False)

to_covs = lambda P: np.stack([image_to_cov(M.astype(np.float64), ds.lv_mean, ds.lv_std, repair=False)[0] for M in P])
raw, S, gates = {}, {}, {}
for s in ["val", "test"]:
    d = ds.idx[s]
    raw[s] = {f"{TAG} one-step": to_covs(predict_images(model, ae, diff, ds, d, cfg, dev, mode="onestep", bs=64))}
    raw[s].update(baseline_covs(ds, d))
    S[s] = ds.C5[d + cfg.week_window].astype(np.float64)
a, k, _ = calibrate(raw["val"][f"{TAG} one-step"], S["val"])
calib = {f"{TAG} one-step": (a, k)}
for name in [STRAT, "LW 252d daily"]:
    calib[name] = (0.0, qlike_optimal_scale(postprocess(raw["val"][name], 0.0), S["val"]))
print("calibration", calib)
for s in ["val", "test"]:
    e = dict(raw[s])
    for name, (aa, kk) in calib.items():
        e[f"{name} | cal"] = postprocess(raw[s][name], aa, kk)
    per = {n: forecast_metrics(v, S[s]) for n, v in e.items()}
    wk = np.where(np.isin(ds.idx[s], ds.eval_idx[s]))[0]
    t = summarize(per, "LW 252d daily | cal", PREV, None, rows_sel=wk).sort_values("QLIKE")
    print(f"\n=== {s.upper()} week-ends (DM vs LW 252d calibrated) ===")
    print(t.round(4).to_string())
    t.to_csv(f"src/strat/corr_matrix_filtering/figures/metrics_{TAG}_{s}.csv")

aa, kk = calib[f"{TAG} one-step"]
Cs = np.concatenate([postprocess(raw[s][f"{TAG} one-step"], aa, kk) for s in ["val", "test"]])
save_cov_parquet(Cs, ds.dates[np.concatenate([ds.idx[s] for s in ["val", "test"]])], ds.tickers, name=f"diffusion_{TAG}")
print("saved", TAG)
