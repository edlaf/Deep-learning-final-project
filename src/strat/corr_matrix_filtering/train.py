"""Training: (1) matrix autoencoder, (2) latent diffusion denoiser. Plus inference helpers."""
import copy
import time
from typing import Dict

import numpy as np
import torch

from .config import CKPT_DIR, Config
from .diffusion import LatentDiffusion, full_loss, loss_from_parts, matrix_loss, parts_to_image
from .features import MatrixDataset
from .models import CorrDiffusionModel, MatrixAutoencoder
from .optim import WarmupCosine, build_optimizer

# first / last layers stay on AdamW when Muon is used
AE_EDGES = ("encoder.net.0.", "encoder.net.8.", "decoder.10.")
DIFF_EDGES = ("cond.img_cnn.net.0.", "cond.hist_cnn.0.", "cond.glob_mlp.0.", "unet.inp.", "unet.out.", "unet.t_mlp.0.")


def get_device(cfg: Config) -> torch.device:
    if cfg.device != "auto":
        return torch.device(cfg.device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_batch(ds: MatrixDataset, d: np.ndarray, device) -> Dict[str, torch.Tensor]:
    w = ds.cfg.week_window
    windows = (w,) + tuple(ds.cfg.roll_windows)
    imgs = np.stack([ds.imgs[k][d] for k in windows], axis=1)
    hist = ds.imgs[w][ds.history_index(d)]
    tgt = ds.imgs[w][ds.target_index(d)][:, None]
    S = ds.C5[ds.target_index(d)] * 1e4                       # next-week realized cov, per-day, in %^2
    to = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
    out = {"imgs": to(imgs), "hist": to(hist), "glob": to(ds.glob[d]), "target": to(tgt), "S": to(S)}
    if ds.stock_X is not None:
        ic = ds.icorr[d]
        out["sx"] = to(ds.stock_X[d])
        out["icorr"] = to(np.concatenate([ic, ic[:, 0:1] - ic[:, 1:2], ic[:, 1:2] - ic[:, 2:3]], axis=1))
    if ds.base_R is not None:
        out["imgs"] = to(np.concatenate([imgs, ds.imgs["lw"][d][:, None]], axis=1))
        out["base_lv"], out["base_R"] = to(ds.base_lv[d]), to(ds.base_R[d])
    return out


def _batches(idx: np.ndarray, bs: int, shuffle: bool, rng):
    idx = rng.permutation(idx) if shuffle else idx
    for i in range(0, len(idx), bs):
        yield idx[i : i + bs]


# --------------------------------------------------------------------------- autoencoder

def train_autoencoder(ds: MatrixDataset, cfg: Config, device, verbose=True):
    seed_all(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    ae = MatrixAutoencoder(cfg, ds.n).to(device)
    opt, split = build_optimizer(ae, cfg.optimizer, cfg.ae_lr, cfg.muon_lr, cfg.weight_decay, AE_EDGES)
    steps = cfg.ae_epochs * int(np.ceil(len(ds.idx["train"]) / cfg.batch_size))
    sched = WarmupCosine(opt, steps, cfg.warmup_frac, cfg.min_lr_frac)
    if verbose:
        print(f"[AE] optimizer={cfg.optimizer} params: {split}")
    hist, best, best_state, bad = [], np.inf, None, 0
    for ep in range(cfg.ae_epochs):
        t0 = time.time()
        ae.train()
        tr = []
        for d in _batches(ds.idx["train"], cfg.batch_size, True, rng):
            b = make_batch(ds, d, device)
            loss, _ = full_loss(ae, ae.encode(b["target"]), b["target"], b["S"], cfg, ds.lv_mean, ds.lv_std)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tr.append(loss.item())
        va = evaluate_ae(ae, ds, ds.idx["val"], cfg, device)
        hist.append({"epoch": ep, "train": np.mean(tr), **{f"val_{k}": v for k, v in va.items()}})
        if verbose:
            print(f"[AE] ep {ep:3d}  train {np.mean(tr):.4f}  val {va['loss']:.4f} "
                  f"(corr-z {va['off']:.4f}, logvol {va['diag']:.4f}, qlike {va['qlike']:.4f}, gmv {va['gmv']:.4f})  {time.time()-t0:.1f}s")
        if va["loss"] < best - 1e-5:
            best, best_state, bad = va["loss"], copy.deepcopy(ae.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    ae.load_state_dict(best_state)
    # normalise latent to unit std (as in latent diffusion) using train targets
    with torch.no_grad():
        ae.eval()
        zs = [ae.encode(make_batch(ds, d, device)["target"]) for d in _batches(ds.idx["train"], 128, False, rng)]
        ae.latent_scale.fill_(torch.cat(zs).std().item())
    return ae, hist


@torch.no_grad()
def evaluate_ae(ae, ds, idx, cfg, device):
    ae.eval()
    out = {"loss": [], "off": [], "diag": [], "qlike": [], "gmv": []}
    for d in _batches(idx, 128, False, None):
        b = make_batch(ds, d, device)
        l, parts = full_loss(ae, ae.encode(b["target"]), b["target"], b["S"], cfg, ds.lv_mean, ds.lv_std)
        for k, v in zip(out, (l, parts["off"], parts["diag"], parts["qlike"], parts["gmv"])):
            out[k].append(v.item() * len(d))
    return {k: float(np.sum(v) / len(idx)) for k, v in out.items()}


# --------------------------------------------------------------------------- diffusion

def diffusion_step_loss(model, ae, diff, batch, cfg, ds_stats, train=True):
    M = batch["target"]
    with torch.no_grad():
        z0 = ae.encode(M)
    B = z0.shape[0]
    t = torch.randint(0, diff.T, (B,), device=z0.device)
    eps = torch.randn_like(z0)
    z_t = diff.q_sample(z0, t, eps)
    cond = model.cond(batch["imgs"], batch["hist"], batch["glob"], batch.get("sx"), batch.get("icorr"))
    z0_hat = model(z_t, t, cond)
    l_lat = torch.mean((z0_hat - z0) ** 2)
    if model.has_base:                                   # v3: mix the decoded matrix with Ledoit-Wolf 252d
        lv, R = ae.decode_parts(z0_hat)
        lv, R = model.mix(lv, R, cond, batch["base_lv"], batch["base_R"])
        l_mat, p = loss_from_parts(lv, R, M, batch["S"], cfg, ds_stats[0], ds_stats[1])
    else:
        l_mat, p = full_loss(ae, z0_hat, M, batch["S"], cfg, ds_stats[0], ds_stats[1])
    return l_lat + cfg.lambda_matrix * l_mat, l_lat.detach(), p["off"], p["diag"], p["qlike"], p["gmv"]


def train_diffusion(ds: MatrixDataset, ae, cfg: Config, device, optimizer: str = None, verbose=True):
    seed_all(cfg.seed + 1)
    rng = np.random.default_rng(cfg.seed + 1)
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    model = CorrDiffusionModel(cfg, ds.n, ds.glob.shape[1]).to(device)
    diff = LatentDiffusion(cfg.diffusion_steps, device)
    kind = optimizer or cfg.optimizer
    opt, split = build_optimizer(model, kind, cfg.diff_lr, cfg.muon_lr, cfg.weight_decay, DIFF_EDGES)
    steps = cfg.diff_epochs * int(np.ceil(len(ds.idx["train"]) / cfg.batch_size))
    sched = WarmupCosine(opt, steps, cfg.warmup_frac, cfg.min_lr_frac)
    r2_days = ds.idx["val"][:: cfg.val_r2_every]
    if verbose:
        print(f"[DIFF] optimizer={kind} params: {split}")
    hist, best, best_state, bad = [], np.inf, None, 0
    for ep in range(cfg.diff_epochs):
        t0 = time.time()
        model.train()
        tr = []
        for d in _batches(ds.idx["train"], cfg.batch_size, True, rng):
            loss, *_ = diffusion_step_loss(model, ae, diff, make_batch(ds, d, device), cfg, (ds.lv_mean, ds.lv_std))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tr.append(loss.item())
        # validation: fixed seed so the noise/t draws are comparable across epochs
        model.eval()
        torch.manual_seed(1234)
        va = {"loss": 0.0, "lat": 0.0, "off": 0.0, "diag": 0.0, "qlike": 0.0, "gmv": 0.0}
        with torch.no_grad():
            for d in _batches(ds.idx["val"], 128, False, None):
                vals = diffusion_step_loss(model, ae, diff, make_batch(ds, d, device), cfg, (ds.lv_mean, ds.lv_std), train=False)
                for k, v in zip(va, vals):
                    va[k] += v.item() * len(d)
        va = {k: v / len(ds.idx["val"]) for k, v in va.items()}
        # out-of-sample R2 of the deterministic one-step prediction vs 'previous week' (persistence)
        P = predict_images(model, ae, diff, ds, r2_days, cfg, device, mode="onestep", bs=64)
        r2 = image_r2(P, ds.imgs[ds.cfg.week_window][r2_days + ds.cfg.week_window], ds.imgs[ds.cfg.week_window][r2_days])
        model.train()
        hist.append({"epoch": ep, "train": np.mean(tr), **{f"val_{k}": v for k, v in va.items()}, **{f"val_{k}": v for k, v in r2.items()}})
        if verbose:
            print(f"[DIFF] ep {ep:3d}  train {np.mean(tr):.4f}  val {va['loss']:.4f} "
                  f"(corr-z {va['off']:.4f}, logvol {va['diag']:.4f}, qlike {va['qlike']:.4f}, gmv {va['gmv']:.4f})  "
                  f"R2 vs prev: corr {r2['R2_corr_vs_prev']:.3f} vol {r2['R2_vol_vs_prev']:.3f}  {time.time()-t0:.1f}s")
        if va["loss"] < best - 1e-5:
            best, best_state, bad = va["loss"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, diff, hist


# --------------------------------------------------------------------------- inference

@torch.no_grad()
def predict_images(model, ae, diff, ds, d_idx, cfg, device, n_samples=16, mode="sample", seed=0, bs=16):
    """Filtered matrix images for decision days d_idx.

    mode='sample'  : average of `n_samples` DDIM samples, averaged in (arctanh rho, log-vol) space
                     -> Monte-Carlo estimate of the posterior mean E[next-week matrix | inputs]
    mode='onestep' : single x0-prediction from the fully-noised step with z_T = 0 (deterministic)
    """
    model.eval(); ae.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    out = []
    for d in _batches(np.asarray(d_idx), bs, False, None):
        b = make_batch(ds, d, device)
        cmap, gemb = model.cond(b["imgs"], b["hist"], b["glob"], b.get("sx"), b.get("icorr"))
        B = len(d)
        shape = (B, cfg.latent_ch, *cmap.shape[-2:])
        def final_image(z, cond, rep=1):
            if not getattr(model, "has_base", False):
                return ae.decode(z)
            lv, R = ae.decode_parts(z)
            lv, R = model.mix(lv, R, cond, b["base_lv"].repeat_interleave(rep, 0), b["base_R"].repeat_interleave(rep, 0))
            return parts_to_image(lv, R)

        if mode == "onestep":
            t = torch.full((B,), diff.T - 1, device=device, dtype=torch.long)
            A = final_image(model(torch.zeros(shape, device=device), t, (cmap, gemb)), (cmap, gemb))
        else:
            K = n_samples
            cond = (cmap.repeat_interleave(K, 0), gemb.repeat_interleave(K, 0))
            z = diff.sample(model, cond, (B * K,) + shape[1:], generator=g)
            A = final_image(z, cond, K).view(B, K, 1, ds.n, ds.n).mean(1)
        out.append(A[:, 0].float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def ae_reconstruct_targets(ae, ds, d_idx, device):
    ae.eval()
    out = []
    for d in _batches(np.asarray(d_idx), 64, False, None):
        out.append(ae(make_batch(ds, d, device)["target"])[:, 0].cpu().numpy())
    return np.concatenate(out)


def image_r2(pred: np.ndarray, target: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    """R2 = 1 - SSE(pred) / SSE(ref) in loss space (arctanh rho off-diagonal, std. log-vol diagonal)."""
    n = target.shape[-1]
    iu = np.triu_indices(n, 1)
    dg = np.arange(n)
    sse = lambda a, sel: float((((a - target)[:, sel[0], sel[1]]) ** 2).sum())
    return {"R2_corr_vs_prev": 1 - sse(pred, iu) / sse(ref, iu),
            "R2_vol_vs_prev": 1 - sse(pred, (dg, dg)) / sse(ref, (dg, dg))}


def save_checkpoint(ae, model, cfg, ds, name="corr_diffusion"):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"ae": ae.state_dict(), "model": model.state_dict(), "cfg": cfg.__dict__,
                "lv_mean": ds.lv_mean, "lv_std": ds.lv_std, "tickers": ds.tickers}, CKPT_DIR / f"{name}.pt")


def load_checkpoint(ds, cfg, device, name="corr_diffusion"):
    ck = torch.load(CKPT_DIR / f"{name}.pt", map_location=device, weights_only=False)
    ae = MatrixAutoencoder(cfg, ds.n).to(device)
    ae.load_state_dict(ck["ae"])
    model = CorrDiffusionModel(cfg, ds.n, ds.glob.shape[1]).to(device)
    model.load_state_dict(ck["model"])
    return ae, model, LatentDiffusion(cfg.diffusion_steps, device)
