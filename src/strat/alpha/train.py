"""Training (masked Huber, AdamW + warm-up / cosine) and evaluation (IC, R2 vs rolling mean, long-short)."""
import copy
import time
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats

from ..corr_matrix_filtering.optim import WarmupCosine, build_optimizer
from .config import CKPT_DIR, AlphaConfig
from .dataset import AlphaData
from .models import AlphaNet


def get_device(cfg: AlphaConfig) -> torch.device:
    if cfg.device != "auto":
        return torch.device(cfg.device)
    return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def masked_huber(pred, y, mask, delta):
    l = F.huber_loss(pred, y, reduction="none", delta=delta)
    return (l * mask).sum() / mask.sum().clamp(min=1)


def _rollpred_days(d: np.ndarray, cfg) -> np.ndarray:
    """(K+1)*B decision days: d, then d - s, ..., d - K s (block-major)."""
    return np.concatenate([np.asarray(d) - k * cfg.rollpred_stride for k in range(cfg.loss_rollpred + 1)])


def _rollpred_signal(out: torch.Tensor, cfg) -> torch.Tensor:
    """out (K+1)*B x N -> pred_t - mean(past preds), shape B x N."""
    o = out.view(cfg.loss_rollpred + 1, -1, out.shape[-1])
    return o[0] - o[1:].mean(0)


@torch.no_grad()
def predict(model: AlphaNet, data: AlphaData, d_idx: np.ndarray, device, bs: int = 32) -> np.ndarray:
    """Returns the model output in target units (target = fwd idio - trailing mean)."""
    model.eval()
    sec = torch.as_tensor(data.sector_ids, device=device)
    out = []
    for i in range(0, len(d_idx), bs):
        b = data.batch(d_idx[i : i + bs], device)
        if model.cfg.loss_rollpred > 0:
            dd = d_idx[i : i + bs]
            b = data.batch(_rollpred_days(dd, model.cfg), device)
            o = (model(b["X"], b["corr"], b["mkt"], sec, b["ytok"], b["yknown"])[..., -1] if model.cfg.consensus
                 else model(b["X"], b["corr"], b["mkt"], sec))
            out.append(_rollpred_signal(o, model.cfg).cpu().numpy())
        elif model.cfg.consensus:                        # inference: all known past targets visible
            out.append(model(b["X"], b["corr"], b["mkt"], sec, b["ytok"], b["yknown"])[..., -1].cpu().numpy())
        else:
            out.append(model(b["X"], b["corr"], b["mkt"], sec).cpu().numpy())
    return np.concatenate(out) * data.y_scale


def train_model(data: AlphaData, cfg: AlphaConfig, device, verbose=True, tag: str = None, train_idx=None,
                do_val: bool = True, init_state=None):
    """train_idx: decision days to train on (default data.idx['train']); do_val=False: fixed epochs, no
    validation / selection, the last epoch is returned (walk-forward). init_state: warm start."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = AlphaNet(cfg, data.n_feat, data.M.shape[-1], len(data.sector_names)).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)
    tr_idx = data.idx["train"] if train_idx is None else np.asarray(train_idx)
    opt, split = build_optimizer(model, "adamw", cfg.lr, 0.0, cfg.weight_decay)
    steps = cfg.epochs * int(np.ceil(len(tr_idx) / cfg.batch_dates))
    sched = WarmupCosine(opt, steps, cfg.warmup_frac, cfg.min_lr_frac)
    sec = torch.as_tensor(data.sector_ids, device=device)
    hist, best, best_state, bad = [], np.inf, None, 0
    for ep in range(cfg.epochs):
        t0 = time.time()
        model.train()
        tr = []
        for i, d in enumerate(np.array_split(rng.permutation(tr_idx), steps // cfg.epochs)):
            if cfg.loss_rollpred > 0:
                # loss on pred_t - rolling mean of the past predictions (pred_t excluded) - real
                b = data.batch(_rollpred_days(d, cfg), device)
                B = len(d)
                if cfg.consensus:      # + hide a share of the known past targets and predict them too
                    hide = b["yknown"] * (torch.rand_like(b["yknown"]) < cfg.ctx_mask).float()
                    o = model(b["X"], b["corr"], b["mkt"], sec, b["ytok"], b["yknown"] - hide)
                    sig = _rollpred_signal(o[..., -1], cfg)
                    loss = masked_huber(sig, b["y"][:B], b["mask"][:B], cfg.huber_delta)
                    if hide.sum() > 0:
                        loss = loss + cfg.aux_weight * masked_huber(o, b["ytok"], hide, cfg.huber_delta)
                else:
                    sig = _rollpred_signal(model(b["X"], b["corr"], b["mkt"], sec), cfg)
                    loss = masked_huber(sig, b["y"][:B], b["mask"][:B], cfg.huber_delta)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
                tr.append(loss.item())
                continue
            b = data.batch(d, device)
            if cfg.consensus:
                # hide a random share of the known past targets; predict them + the current target
                hide = b["yknown"] * (torch.rand_like(b["yknown"]) < cfg.ctx_mask).float()
                out = model(b["X"], b["corr"], b["mkt"], sec, b["ytok"], b["yknown"] - hide)
                loss = masked_huber(out[..., -1], b["y"], b["mask"], cfg.huber_delta)
                if hide.sum() > 0:
                    loss = loss + cfg.aux_weight * masked_huber(out, b["ytok"], hide, cfg.huber_delta)
            else:
                loss = masked_huber(model(b["X"], b["corr"], b["mkt"], sec), b["y"], b["mask"], cfg.huber_delta)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tr.append(loss.item())
        # validation
        if not do_val:
            if verbose:
                print(f"ep {ep:2d} train {np.mean(tr):.4f}  {time.time()-t0:.0f}s")
            continue
        vd = data.idx["val"]
        p = predict(model, data, vd, device)
        m = evaluate(p, data, vd)
        y = np.nan_to_num(data.y[vd]); mask = ~np.isnan(data.y[vd])
        vl = float((F.huber_loss(torch.tensor(p / data.y_scale), torch.tensor(y), reduction="none", delta=cfg.huber_delta).numpy() * mask).sum() / mask.sum())
        row = {"epoch": ep, "train_loss": np.mean(tr), "val_loss": vl, **{f"val_{k}": v for k, v in m.items()}}
        if cfg.keep_all:                                  # test metrics every epoch + every epoch's weights saved
            td = data.idx["test"]; pt = predict(model, data, td, device); wk = np.isin(td, data.week_idx["test"])
            mt, mw = evaluate(pt, data, td), evaluate(pt[wk], data, td[wk], week_only=True)
            row.update({f"test_{k}": v for k, v in mt.items()})
            row.update({"test_IC wk": mw["IC fwd"], "test_IC wk t": mw["IC fwd t(NW)"], "test_LS wk": mw["LS decile (per period)"]})
            if tag:
                from .config import CKPT_DIR
                (CKPT_DIR / "epochs").mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, CKPT_DIR / "epochs" / f"alpha_{tag}_ep{ep:02d}.pt")
        hist.append(row)
        if verbose:
            print(f"ep {ep:2d} train {np.mean(tr):.4f} val {vl:.4f} | val IC(fwd) {m['IC fwd']:.4f} "
                  f"IC(target) {m['IC target']:.4f} R2 vs roll-mean {m['R2 vs rolling mean']:.4f}"
                  + (f" | TEST IC {row['test_IC fwd']:.4f} (t {row['test_IC fwd t(NW)']:.2f}) IC wk {row['test_IC wk']:.4f}" if cfg.keep_all else "")
                  + f"  {time.time()-t0:.0f}s")
        crit = vl if cfg.select_on == "loss" else -m["IC fwd"]
        if crit < best - 1e-6:
            best, best_state, bad = crit, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience and not cfg.keep_all:
                break
    if do_val:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


# --------------------------------------------------------------------------- evaluation

def _nw_tstat(x: np.ndarray, lags: int) -> float:
    x = x[np.isfinite(x)]
    T = len(x); xc = x - x.mean()
    var = xc @ xc / T + 2 * sum((1 - l / (lags + 1)) * (xc[l:] @ xc[:-l] / T) for l in range(1, lags + 1))
    return float(x.mean() / np.sqrt(var / T))


def evaluate(pred_target: np.ndarray, data: AlphaData, d_idx: np.ndarray, week_only: bool = False) -> Dict[str, float]:
    """pred_target (B, N) in target units. Forecast of the forward idio return = pred + trailing mean."""
    y = data.y[d_idx] * data.y_scale
    fwd, trail = data.fwd[d_idx], data.trail[d_idx]
    fc = pred_target + trail
    ic_f, ic_t, ls = [], [], []
    for t in range(len(d_idx)):
        ok = np.isfinite(fwd[t]) & np.isfinite(fc[t])
        if ok.sum() < 20:
            ic_f.append(np.nan); ic_t.append(np.nan); ls.append(np.nan); continue
        ic_f.append(stats.spearmanr(fc[t, ok], fwd[t, ok])[0])
        ic_t.append(stats.spearmanr(pred_target[t, ok], y[t, ok])[0])
        q = np.quantile(fc[t, ok], [0.1, 0.9])
        ls.append(fwd[t, ok][fc[t, ok] >= q[1]].mean() - fwd[t, ok][fc[t, ok] <= q[0]].mean())
    ic_f, ic_t, ls = map(np.array, (ic_f, ic_t, ls))
    ok = np.isfinite(y)
    sse, sst = np.nansum((pred_target - y)[ok] ** 2), np.nansum(y[ok] ** 2)
    okf = np.isfinite(fwd) & np.isfinite(fc)
    h = data.cfg.horizon
    lags = 1 if week_only else 2 * h
    per_year = 52 if week_only else 252 / h
    return {
        "IC fwd": np.nanmean(ic_f), "IC fwd t(NW)": _nw_tstat(ic_f, lags), "ICIR fwd (ann.)": np.nanmean(ic_f) / np.nanstd(ic_f) * np.sqrt(per_year),
        "IC target": np.nanmean(ic_t),
        "R2 vs rolling mean": 1 - sse / sst,                               # target space: benchmark = predict 0
        "R2 fwd vs zero": 1 - np.sum((fc - fwd)[okf] ** 2) / np.sum(fwd[okf] ** 2),
        "LS decile (per period)": np.nanmean(ls), "LS t(NW)": _nw_tstat(ls, lags),
        "hit rate (sign fwd)": float(np.mean(np.sign(fc[okf]) == np.sign(fwd[okf]))),
    }


def ridge_baseline(data: AlphaData, alphas=(1.0, 10.0, 100.0, 1000.0)):
    """Linear benchmark on the same current-date features (+ market), same target; alpha picked on validation."""
    from sklearn.linear_model import Ridge

    def xy(d):
        X = np.concatenate([data.X[d], np.repeat(data.M[d][:, None, :], data.n, 1)], -1).reshape(-1, data.X.shape[-1] + data.M.shape[-1])
        y = data.y[d].reshape(-1)
        return X, y

    Xtr, ytr = xy(data.idx["train"]); ok = np.isfinite(ytr)
    best = None
    for a in alphas:
        m = Ridge(alpha=a).fit(Xtr[ok], ytr[ok])
        Xv, _ = xy(data.idx["val"])
        ic = evaluate(m.predict(Xv).reshape(len(data.idx["val"]), data.n) * data.y_scale, data, data.idx["val"])["IC fwd"]
        if best is None or ic > best[0]:
            best = (ic, a, m)
    m = best[2]
    pred = lambda d: m.predict(xy(d)[0]).reshape(len(d), data.n) * data.y_scale
    return pred, best[1]


def save_checkpoint(model, cfg, name):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, CKPT_DIR / f"{name}.pt")
