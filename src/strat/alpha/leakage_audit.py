"""Look-ahead (forward-bias) audit of the alpha pipeline.

    python -m src.strat.alpha.leakage_audit

1. Future-perturbation test: every raw input (prices, OHLC, volume, dividends, FF factors) strictly after T0 is
   replaced by noise and the whole dataset is rebuilt in a temp folder. All features / market features /
   correlation matrices / trailing means stamped <= T0 must be bit-identical; targets stamped <= T0 - h too.
2. Model test: changing the model inputs of days > d must not change the prediction at d.
3. Univariate IC scan: a feature with an implausibly large IC vs the forward idio return flags leakage.
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import data_build as db
from .config import CKPT_DIR, DATA_DIR, AlphaConfig

T0 = pd.Timestamp("2017-06-30")      # inside the validation period (after train_end -> stock ordering unchanged)


def perturbation_test(cfg: AlphaConfig) -> bool:
    orig_load = db.load_panels

    def perturbed_load(c):
        P, ff, sec = orig_load(c)
        rng = np.random.default_rng(0)
        fut = P["adj"].index > T0
        for k in ["adj", "open", "high", "low", "unadj", "volume", "div"]:
            x = P[k].copy()
            x.loc[fut] = x.loc[fut].values * np.exp(rng.normal(0, 0.05, x.loc[fut].shape))
            P[k] = x
        ff = ff.copy()
        ff.loc[ff.index > T0] = rng.normal(0, 0.01, ff.loc[ff.index > T0].shape)
        return P, ff, sec

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        saved = (db.DATA_DIR, db.MAT_DIR, db.load_panels)
        db.DATA_DIR, db.MAT_DIR, db.load_panels = tmp, tmp / "matrices", perturbed_load
        try:
            db.build(cfg, verbose=False)
        finally:
            db.DATA_DIR, db.MAT_DIR, db.load_panels = saved
        ok = True
        for name, idx_level in [("features.parquet", True), ("market_features.parquet", False)]:
            a = pd.read_parquet(DATA_DIR / name)
            b = pd.read_parquet(tmp / name)
            da = a.index.get_level_values(0) if idx_level else a.index
            db_ = b.index.get_level_values(0) if idx_level else b.index
            a, b = a[da <= T0], b[db_ <= T0]
            num = a.select_dtypes("number").columns
            same = np.array_equal(a[num].values, b[num].values, equal_nan=True)
            # and the features right after T0 do change (the test has power)
            print(f"  {name:25s} identical up to T0: {same}")
            ok &= same
        for m in ["idio_corr_63d", "raw_corr_63d"]:
            a = pd.concat([pd.read_parquet(p) for p in sorted((DATA_DIR / "matrices" / m).glob("*.parquet"))])
            b = pd.concat([pd.read_parquet(p) for p in sorted((tmp / "matrices" / m).glob("*.parquet"))])
            same = np.array_equal(a[a.index <= T0].values, b[b.index <= T0].values, equal_nan=True)
            print(f"  {m:25s} identical up to T0: {same}")
            ok &= same
        a, b = pd.read_parquet(DATA_DIR / "targets.parquet"), pd.read_parquet(tmp / "targets.parquet")
        dates = a.index.get_level_values(0).unique().sort_values()
        cut = dates[dates.get_loc(T0) - cfg.horizon]           # targets need returns up to t + h <= T0
        for col in a.columns:
            lim = T0 if col.startswith("trail") else cut
            sa, sb = a[col][a.index.get_level_values(0) <= lim], b[col][b.index.get_level_values(0) <= lim]
            same = np.array_equal(sa.values, sb.values, equal_nan=True)
            ok &= same
            if not same:
                print(f"  targets.{col} differs before {lim.date()}!")
        print(f"  targets (fwd up to T0-h, trailing means up to T0) identical: {ok}")
        # power check: something after T0 must differ
        fa = pd.read_parquet(DATA_DIR / "features.parquet"); fb = pd.read_parquet(tmp / "features.parquet")
        after = fa.index.get_level_values(0) > T0
        num = fa.select_dtypes("number").columns
        print(f"  (power) features after T0 differ: {not np.array_equal(fa[num].values[after], fb[num].values[after], equal_nan=True)}")
    return ok


def model_test(cfg: AlphaConfig, tag: str = "main") -> bool:
    from .dataset import load_alpha_data
    from .models import AlphaNet
    from .train import get_device, predict
    f = CKPT_DIR / f"alpha_{tag}.pt"
    if not f.exists():
        print("  no checkpoint, skipped"); return True
    ck = torch.load(f, map_location="cpu", weights_only=False)
    c = AlphaConfig(**{k: v for k, v in ck["cfg"].items() if k in AlphaConfig.__dataclass_fields__})
    data = load_alpha_data(c, verbose=False)
    dev = get_device(c)
    m = AlphaNet(c, data.n_feat, data.M.shape[-1], len(data.sector_names)).to(dev)
    m.load_state_dict(ck["model"])
    rng = np.random.default_rng(1)
    X0, C0, M0, Y0 = data.X.copy(), data.corr.copy(), data.M.copy(), data.y.copy()
    ok = True
    for di in data.idx["val"][[100, 400, 700]]:   # one date at a time, from the original inputs
        p0 = predict(m, data, np.array([di]), dev)
        data.X[di + 1 :] = rng.normal(size=data.X[di + 1 :].shape).astype(np.float32)   # scramble days > d
        data.corr[di + 1 :] = 0.0
        data.M[di + 1 :] = 0.0
        h = c.horizon                                # targets stamped > d - h are not realised at the close of d
        data.y[di - h + 1 :] = rng.normal(size=data.y[di - h + 1 :].shape).astype(np.float32)
        p1 = predict(m, data, np.array([di]), dev)
        # and the same date inside a batch with other dates (no cross-date mixing in the network)
        p2 = predict(m, data, np.array([di - 300, di, di - 7]), dev)[1:2]
        same = np.allclose(p0, p1, atol=1e-5) and np.allclose(p0, p2, atol=1e-5)
        print(f"  {data.dates[di].date()}: prediction unchanged with future inputs scrambled / batched with other dates: {same}")
        ok &= same
        data.X[:], data.corr[:], data.M[:], data.y[:] = X0, C0, M0, Y0
    # power: scrambling the *past* inputs of d must change the prediction
    di = data.idx["val"][400]
    p0 = predict(m, data, np.array([di]), dev)
    data.X[di] = rng.normal(size=data.X[di].shape).astype(np.float32)
    print(f"  (power) prediction changes when day-d inputs are scrambled: {not np.allclose(p0, predict(m, data, np.array([di]), dev), atol=1e-5)}")
    data.X[:] = X0
    return ok


def ic_scan(cfg: AlphaConfig, thresh: float = 0.06):
    f = pd.read_parquet(DATA_DIR / "features.parquet").drop(columns="sector")
    t = pd.read_parquet(DATA_DIR / "targets.parquet")[f"fwd_idio_{cfg.horizon}d"]
    J = f.join(t, how="inner")
    J = J[(J.index.get_level_values(0) >= cfg.train_start) & (J.index.get_level_values(0) <= cfg.train_end)]
    dates = J.index.get_level_values(0).unique()[:: cfg.horizon]
    J = J[J.index.get_level_values(0).isin(dates)]
    r = J.groupby(level=0).rank()
    tgt = r.pop(f"fwd_idio_{cfg.horizon}d")
    ic = r.apply(lambda c: c.groupby(level=0).corr(tgt).mean())
    ic = ic.sort_values(key=np.abs, ascending=False)
    print("  top |IC| features vs fwd idio return (train, non-overlapping):")
    print(ic.head(8).round(4).to_string())
    flagged = ic[ic.abs() > thresh]
    print(f"  features with |IC| > {thresh}: {list(flagged.index) or 'none'}")
    return flagged.empty


if __name__ == "__main__":
    cfg = AlphaConfig()
    print("1) future-perturbation test (T0 =", T0.date(), ")")
    a = perturbation_test(cfg)
    print("2) model test")
    b = model_test(cfg)
    print("3) univariate IC scan")
    c = ic_scan(cfg)
    print("\nALL CHECKS PASSED" if (a and b and c) else "\nSOME CHECK FAILED")
