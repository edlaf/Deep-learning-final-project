"""Evaluate every saved alpha checkpoint (each with its own input preprocessing) + benchmarks on val and test.

    python -m src.strat.alpha.eval_runs
"""
import numpy as np
import pandas as pd
import torch

from .config import CKPT_DIR, FIG_DIR, AlphaConfig
from .dataset import load_alpha_data
from .models import AlphaNet, count_params
from .train import evaluate, get_device, predict, ridge_baseline

DATA_KEYS = ["feat_transform", "drop_redundant", "mkt_clip", "target_xs_demean"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)


def metrics(p, data, split):
    d = data.idx[split]; wk = np.isin(d, data.week_idx[split])
    a = evaluate(p, data, d); w = evaluate(p[wk], data, d[wk], week_only=True)
    return {"IC": a["IC fwd"], "t": a["IC fwd t(NW)"], "IC wk": w["IC fwd"], "t wk": w["IC fwd t(NW)"],
            "LS 5d wk": w["LS decile (per period)"], "LS t wk": w["LS t(NW)"]}


if __name__ == "__main__":
    dev = get_device(AlphaConfig())
    cache, rows, preds = {}, {}, {}
    base = load_alpha_data(AlphaConfig(), verbose=False)
    fi = {f: k for k, f in enumerate(base.feat_names)}
    rp, ra = ridge_baseline(base)
    for s in ["val", "test"]:
        d = base.idx[s]
        rows[(s, "reversal (-ret_5d)")] = metrics(-base.X[d][..., fi["ret_5d"]] * 1e-2 - base.trail[d], base, s)
        rows[(s, f"ridge (a={ra})")] = metrics(rp(d), base, s)
    for f in sorted(CKPT_DIR.glob("alpha_*.pt")):
        tag = f.stem[6:]
        ck = torch.load(f, map_location="cpu", weights_only=False)
        c = AlphaConfig(**{k: v for k, v in ck["cfg"].items() if k in AlphaConfig.__dataclass_fields__})
        key = tuple(getattr(c, k) for k in DATA_KEYS)
        if key not in cache:
            cache[key] = load_alpha_data(c, verbose=False)
        data = cache[key]
        m = AlphaNet(c, data.n_feat, data.M.shape[-1], len(data.sector_names)).to(dev)
        m.load_state_dict(ck["model"])
        for s in ["val", "test"]:
            p = predict(m, data, data.idx[s], dev)
            preds[(s, tag)] = p
            rows[(s, tag)] = {**metrics(p, data, s), "params": count_params(m), "select": c.select_on}
    T = pd.DataFrame(rows).T
    T.to_csv(FIG_DIR / "alpha_runs_val_test.csv")
    J = T.loc["val"].join(T.loc["test"], lsuffix=" val", rsuffix=" test")
    cols = ["IC val", "t val", "IC wk val", "IC test", "t test", "IC wk test", "t wk test", "LS 5d wk test", "LS t wk test", "params val", "select val"]
    print(J[cols].sort_values("IC val", ascending=False).to_string(float_format=lambda x: f"{x:.4f}"))
    # ensemble of the deep models (mean of cross-sectional ranks), all on the base data cube
    for group, tags in [("ensemble small (4)", ["small_do20", "small_do40", "small_qwen_do20", "small_qwen_do40"]),
                        ("ensemble all DL", sorted({t for (_, t) in preds}))]:
        for s in ["val", "test"]:
            d = base.idx[s]
            r = np.mean([pd.DataFrame(preds[(s, t)] + base.trail[d]).rank(axis=1).values for t in tags], 0)
            r = (r - np.nanmean(r, 1, keepdims=True)) / (np.nanstd(r, 1, keepdims=True) + 1e-9) * 1e-3 - base.trail[d]
            print(group, s, {k: round(v, 4) for k, v in metrics(r, base, s).items()})
