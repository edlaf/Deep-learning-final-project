"""Direct conditional factor covariance model (~10k parameters), no diffusion.

    python -m src.strat.corr_matrix_filtering.factor_model [k] [horizon]

At the close of day d, for every stock i (all inputs use data <= d):
  * its alpha features (76, cross-sectional rank-gauss), realized log-vols 5/20/63/252d, Ledoit-Wolf 252d log-vol
  * its rows of the Ledoit-Wolf 252d correlation and of the idio 63d / 252d correlations (who it co-moves with)
  * + market features (broadcast)
-> small token per stock -> 2 x [inter-stock MLA attention -> MLP] (dropout 0.4 everywhere, incl. 40% input dropout)
-> per stock: b_i in R^k, d_i > 0, standardised log-vol
   R = normalise(B B^T + diag(d))   (PSD correlation by construction), Sigma = diag(vol) R diag(vol)
Target: realized covariance of the next `horizon` days (21 by default: a 5-day realized matrix of 100 stocks has
rank <= 5). Loss: L2 on arctanh(correlations) + L2 on standardised log-vol (= log-variance up to an affine map).
The (Jensen) bias of the log loss is removed by the vol scale k calibrated on validation, as for the other models.
Evaluation is against the NEXT-WEEK realized covariance (the strategy's holding period), like every other model.
"""
import copy
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..alpha.models import MLAttention
from .config import CKPT_DIR, Config
from .data import realized_cov, save_cov_parquet
from .evaluate import PREV, STRAT, baseline_covs, calibrate, forecast_metrics, postprocess, qlike_optimal_scale, summarize
from .features import build_dataset
from .optim import WarmupCosine
from .train import get_device
from .transforms import cov_to_vol_corr, fisher_z, vol_corr_to_cov

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)


class AxialCorrEncoder(nn.Module):
    """Correlation matrices (B, C, n, n) -> dilated CNN -> attention along rows, then along columns (Qwen gated
    attention + QK-norm) -> pooled over columns -> per-stock embedding (B, n, 2c)."""

    def __init__(self, cin: int, c: int = 8, dropout: float = 0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, c, 3, padding=1), nn.GroupNorm(2, c), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=2, dilation=2), nn.GroupNorm(2, c), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=4, dilation=4), nn.GroupNorm(2, c), nn.GELU())
        mk = lambda: MLAttention(c, n_heads=2, head_dim=4, kv_latent=4, q_latent=4, kind="softmax", dropout=dropout,
                                 gated=True, qk_norm=True)
        self.n_row, self.row_att = nn.LayerNorm(c), mk()
        self.n_col, self.col_att = nn.LayerNorm(c), mk()
        self.drop = nn.Dropout(dropout)

    def forward(self, M):
        B, _, n, _ = M.shape
        x = self.net(M).permute(0, 2, 3, 1)                                  # (B, n, n, c): cell (i, j)
        c = x.shape[-1]
        x = x + self.drop(self.row_att(self.n_row(x).reshape(B * n, n, c))).view(B, n, n, c)     # along each row
        xt = x.transpose(1, 2)
        xt = xt + self.drop(self.col_att(self.n_col(xt).reshape(B * n, n, c))).view(B, n, n, c)  # along each column
        x = xt.transpose(1, 2)
        return torch.cat([x.mean(2), x.amax(2)], -1)                         # pool over columns -> (B, n, 2c)


class FactorCovNet(nn.Module):
    def __init__(self, n: int, n_feat: int, n_glob: int, k: int = 10, d: int = 16, n_blocks: int = 2,
                 dropout: float = 0.4, row_dim: int = 4, spec_floor: float = 0.02, input_dropout: float = 0.4,
                 arch: str = "simple"):
        super().__init__()
        self.input_dropout, self.arch = input_dropout, arch
        qwen = dict(gated=True, qk_norm=True) if arch == "axial" else {}
        self.k, self.spec_floor = k, spec_floor
        self.feat = nn.Sequential(nn.LayerNorm(n_feat), nn.Linear(n_feat, d))
        if arch == "axial":     # CNN + row / column Qwen attention on the matrices
            self.corr_enc = AxialCorrEncoder(5, 8, dropout)
            self.merge = nn.Linear(d + 16, d)
        else:                   # shared linear projection of each correlation row
            self.rows = nn.Linear(n, row_dim)
            self.merge = nn.Linear(d + 3 * row_dim, d)
        self.glob = nn.Linear(n_glob, d)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(nn.ModuleDict({
                "n1": nn.LayerNorm(d), "att": MLAttention(d, 4, 4, 8, 8, "softmax", dropout, **qwen),
                "n2": nn.LayerNorm(d), "mlp": nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout),
                                                            nn.Linear(2 * d, d))}))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, k + 2))

    def forward(self, x, rows, glob, base_lv):
        """x (B,n,F); rows (B,3,n,n); glob (B,G); base_lv (B,n) -> (std log-vol (B,n), correlation (B,n,n))."""
        if self.training and self.input_dropout > 0:     # drop whole input features / correlation rows per stock
            p = self.input_dropout
            x = x * (torch.rand(x.shape, device=x.device) > p).float() / (1 - p)
            m = (torch.rand(rows.shape[:3] + (1,), device=x.device) > p).float()
            if self.arch == "axial":                     # keep the matrices symmetric: drop row i and column i
                m = m * m.transpose(-1, -2)
            rows = rows * m / (1 - p)
        if self.arch == "axial":
            eye = torch.eye(rows.shape[-1], device=rows.device).expand(rows.shape[0], 1, -1, -1)
            r = self.corr_enc(torch.cat([rows, rows[:, 1:2] - rows[:, 2:3], eye], 1))
        else:
            r = self.rows(rows).permute(0, 2, 1, 3).flatten(2)              # (B, n, 3*row_dim)
        h = self.merge(torch.cat([self.feat(x), r], -1)) + self.glob(glob)[:, None, :]
        h = self.drop(h)
        for blk in self.blocks:
            h = h + self.drop(blk["att"](blk["n1"](h)))                     # attention across stocks
            h = h + self.drop(blk["mlp"](blk["n2"](h)))
        out = self.head(h)
        b, dd, lv = out[..., : self.k], F.softplus(out[..., self.k]) + self.spec_floor, out[..., self.k + 1]
        C = b @ b.transpose(-1, -2) + torch.diag_embed(dd)
        s = torch.sqrt(torch.diagonal(C, dim1=-2, dim2=-1))
        return base_lv + lv, C / (s[..., :, None] * s[..., None, :])        # log-vol as a residual on Ledoit-Wolf


def prepare(cfg: Config, horizon: int):
    ds = build_dataset(cfg, save_parquet=False)
    D, n = ds.rets.shape
    T = realized_cov(ds.rets, horizon)                                       # T[t] uses returns t-h+1..t
    tgt_lv = np.full((D, n), np.nan, dtype=np.float32)
    tgt_z = np.full((D, n, n), np.nan, dtype=np.float32)
    ok = np.arange(D - horizon)
    vol, corr = cov_to_vol_corr(T[ok + horizon].astype(np.float64), cfg.vol_floor)   # days d+1..d+h
    tgt_lv[ok] = (np.log(vol) - ds.lv_mean) / ds.lv_std
    tgt_z[ok] = fisher_z(corr, cfg.corr_clip)
    del T
    z = lambda C: fisher_z(np.clip(C, -1, 1), cfg.corr_clip).astype(np.float32)
    rows = np.stack([z(ds.base_R), z(ds.icorr[:, 1]), z(ds.icorr[:, 2])], axis=1)      # LW, idio 63, idio 252
    lv_hist = np.stack([np.diagonal(ds.imgs[w], axis1=-2, axis2=-1) for w in (5, 20, 63, 252)], -1)
    X = np.concatenate([ds.stock_X, np.nan_to_num(lv_hist), ds.base_lv[..., None]], -1).astype(np.float32)
    end_ok = lambda idx, last: idx[(idx + horizon < D) & (ds.dates[np.minimum(idx + horizon, D - 1)] <= pd.Timestamp(last))]
    idx = {"train": end_ok(ds.idx["train"], cfg.train_end), "val": end_ok(ds.idx["val"], cfg.val_end),
           "test": ds.idx["test"]}
    return ds, X, rows, tgt_lv, tgt_z, idx


def run(k: int = 10, horizon: int = 21, epochs: int = 40, lr: float = 1e-3, wd: float = 0.05, bs: int = 16,
        patience: int = 8, seed: int = 0, arch: str = "simple"):
    tag = f"factor_direct_k{k}_h{horizon}" + ("" if arch == "simple" else f"_{arch}")
    cfg = Config(run_name=tag, head="factor", n_factors=k, base="lw252", extra_inputs=True, compare_optimizers=False)
    ds, X, rows, tgt_lv, tgt_z, idx = prepare(cfg, horizon)
    dev = get_device(cfg)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = FactorCovNet(ds.n, X.shape[-1], ds.glob.shape[1], k, arch=arch).to(dev)
    print(f"[{tag}] params {sum(p.numel() for p in model.parameters()):,} | train {len(idx['train'])} val {len(idx['val'])} test {len(idx['test'])} days")
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)
    iu = np.triu_indices(ds.n, 1)

    def batch(d):
        return to(X[d]), to(rows[d]), to(ds.glob[d]), to(ds.base_lv[d])

    def loss_fn(lv, R, d):
        z = torch.atanh(R.clamp(-0.999, 0.999))[:, iu[0], iu[1]]
        return F.mse_loss(z, to(tgt_z[d][:, iu[0], iu[1]])) + F.mse_loss(lv, to(tgt_lv[d]))

    @torch.no_grad()
    def predict(d_idx):
        model.eval(); out = []
        for i in range(0, len(d_idx), 64):
            d = d_idx[i : i + 64]
            lv, R = model(*batch(d))
            out.append((lv.cpu().numpy(), R.cpu().numpy()))
        lv = np.concatenate([o[0] for o in out]); R = np.concatenate([o[1] for o in out])
        vol = np.exp(lv.astype(np.float64) * ds.lv_std + ds.lv_mean)
        return vol_corr_to_cov(vol, R.astype(np.float64)), lv, R

    def val_loss():
        model.eval(); ls = []
        with torch.no_grad():
            for i in range(0, len(idx["val"]), 64):
                d = idx["val"][i : i + 64]
                ls.append(loss_fn(*model(*batch(d)), d).item() * len(d))
        return sum(ls) / len(idx["val"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]                                               # used by WarmupCosine
    steps_ep = int(np.ceil(len(idx["train"]) / bs))
    sched = WarmupCosine(opt, epochs * steps_ep, 0.05, 0.05)
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(epochs):
        t0 = time.time(); model.train(); tr = []
        for d in np.array_split(rng.permutation(idx["train"]), steps_ep):
            loss = loss_fn(*model(*batch(d)), d)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tr.append(loss.item())
        vl = val_loss()
        hist.append({"epoch": ep, "train": np.mean(tr), "val": vl})
        print(f"[{tag}] ep {ep:2d} train {np.mean(tr):.4f} val {vl:.4f}  {time.time()-t0:.0f}s", flush=True)
        if vl < best - 1e-5:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "k": k, "horizon": horizon}, CKPT_DIR / f"{tag}.pt")
    pd.DataFrame(hist).to_csv(CKPT_DIR / f"{tag}_history.csv", index=False)

    # ---- evaluation vs next-week realized covariance, calibrated on validation (same protocol as the others) ----
    name = f"factor direct (k={k}, h={horizon}, {arch})"
    raw, S = {}, {}
    for s in ["val", "test"]:
        d = ds.idx[s]
        raw[s] = {name: predict(d)[0]}
        raw[s].update(baseline_covs(ds, d))
        S[s] = ds.C5[d + cfg.week_window].astype(np.float64)
    a, kk, _ = calibrate(raw["val"][name], S["val"])
    calib = {name: (a, kk)}
    for nm in [STRAT, "LW 252d daily"]:
        calib[nm] = (0.0, qlike_optimal_scale(postprocess(raw["val"][nm], 0.0), S["val"]))
    print("calibration", {k_: (a_, round(b_, 3)) for k_, (a_, b_) in calib.items()})
    for s in ["val", "test"]:
        e = dict(raw[s])
        for nm, (aa, kc) in calib.items():
            e[f"{nm} | cal"] = postprocess(raw[s][nm], aa, kc)
        per = {nm: forecast_metrics(v, S[s]) for nm, v in e.items()}
        wk = np.where(np.isin(ds.idx[s], ds.eval_idx[s]))[0]
        t = summarize(per, "LW 252d daily | cal", PREV, None, rows_sel=wk).sort_values("QLIKE")
        cols = ["QLIKE", "corr z-MSE", "log-vol MSE", "GMV vol (ann.)", "DM t vs ref (QLIKE)", "DM t vs ref (corr z-MSE)"]
        print(f"\n=== {s.upper()} week-ends (DM vs LW 252d calibrated) ===")
        print(t[[c for c in cols if c in t.columns]].round(4).to_string())
        t.to_csv(f"src/strat/corr_matrix_filtering/figures/metrics_{tag}_{s}.csv")
    aa, kc = calib[name]
    dd = np.concatenate([ds.idx[s] for s in ["val", "test"]])
    Cs = np.concatenate([postprocess(raw[s][name], aa, kc) for s in ["val", "test"]])
    save_cov_parquet(Cs, ds.dates[dd], ds.tickers, name=tag)
    print("saved", tag)


if __name__ == "__main__":
    a = sys.argv[1:]
    run(k=int(a[0]) if a else 10, horizon=int(a[1]) if len(a) > 1 else 21, arch=a[2] if len(a) > 2 else "simple")
