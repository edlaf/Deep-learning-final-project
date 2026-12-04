"""Gaussian diffusion in latent space: cosine schedule, x0-prediction, DDIM sampler (20 steps)."""
import math

import torch
import torch.nn.functional as F


def cosine_alpha_bar(T: int, s: float = 0.008) -> torch.Tensor:
    t = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = (f / f[0])[1:]
    return ab.clamp(1e-4, 0.9999).float()      # ab[k] for step k = 0..T-1 (k = T-1 is ~pure noise)


def matrix_loss(A_hat: torch.Tensor, M: torch.Tensor, w_diag: float = 1.0):
    """Loss on the n(n+1)/2 free entries.

    off-diagonal: MSE in arctanh space (Fisher z)  -> A_hat is arctanh(rho_hat) since rho_hat = tanh(A_hat)
    diagonal    : MSE on standardised log-vol
    """
    n = M.shape[-1]
    iu = torch.triu_indices(n, n, 1, device=M.device)
    off = F.mse_loss(A_hat[..., iu[0], iu[1]], M[..., iu[0], iu[1]])
    dg = F.mse_loss(torch.diagonal(A_hat, dim1=-2, dim2=-1), torch.diagonal(M, dim1=-2, dim2=-1))
    return off + w_diag * dg, off.detach(), dg.detach()


class LatentDiffusion:
    def __init__(self, T: int, device):
        self.T = T
        self.ab = cosine_alpha_bar(T).to(device)

    def q_sample(self, z0, t, eps):
        a = self.ab[t].view(-1, 1, 1, 1)
        return a.sqrt() * z0 + (1 - a).sqrt() * eps

    @torch.no_grad()
    def sample(self, model, cond, shape, generator=None, eta: float = 0.0):
        """DDIM sampling from pure noise with an x0-predicting model. cond is pre-computed once."""
        device = self.ab.device
        z = torch.randn(shape, device=device, generator=generator)
        B = shape[0]
        for k in range(self.T - 1, -1, -1):
            t = torch.full((B,), k, device=device, dtype=torch.long)
            z0_hat = model(z, t, cond)
            if k == 0:
                z = z0_hat
                break
            a_t, a_prev = self.ab[k], self.ab[k - 1]
            eps_hat = (z - a_t.sqrt() * z0_hat) / (1 - a_t).sqrt()
            sigma = eta * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).sqrt()
            noise = torch.randn(shape, device=device, generator=generator) if eta > 0 else 0.0
            z = a_prev.sqrt() * z0_hat + (1 - a_prev - sigma ** 2).clamp(min=0).sqrt() * eps_hat + sigma * noise
        return z


def covariance_losses(lv_std: torch.Tensor, R: torch.Tensor, S: torch.Tensor, lv_mean: float, lv_scale: float):
    """QLIKE and GMV losses of the decoded covariance Sigma = D R D vs next-week realized covariance S.

    lv_std (B, n) standardised log-vol, R (B, n, n) PSD correlation, S (B, n, n) realized cov (per-day, in %^2).
    QLIKE = (log det Sigma + tr(Sigma^-1 S)) / n      -> punishes badly-conditioned / too-small Sigma
    GMV   = w' S w / mean(diag S),  w = Sigma^-1 1 / 1' Sigma^-1 1   (realised variance of the min-var portfolio)
    """
    n = R.shape[-1]
    v = torch.exp(lv_std * lv_scale + lv_mean) * 100.0                 # daily vol in %
    eye = torch.eye(n, device=R.device)
    L = torch.linalg.cholesky(R + 1e-4 * eye)
    St = S / (v[..., :, None] * v[..., None, :])
    tr = torch.diagonal(torch.cholesky_solve(St, L), dim1=-2, dim2=-1).sum(-1)
    logdet = 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1) + 2 * torch.log(v).sum(-1)
    qlike = (logdet + tr) / n
    y = torch.cholesky_solve((1.0 / v)[..., None], L)[..., 0] / v      # Sigma^-1 1
    w = y / y.sum(-1, keepdim=True)
    gmv = torch.einsum("bi,bij,bj->b", w, S, w) / torch.diagonal(S, dim1=-2, dim2=-1).mean(-1)
    return qlike.mean(), gmv.mean()


def parts_to_image(lv: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """(std log-vol, correlation) -> loss-space image (B,1,n,n): arctanh(rho) off-diagonal, log-vol on the diagonal."""
    A = torch.atanh(R.clamp(-0.999, 0.999))
    A = A - torch.diag_embed(torch.diagonal(A, dim1=-2, dim2=-1)) + torch.diag_embed(lv)
    return A[:, None]


def loss_from_parts(lv, R, M, S, cfg, lv_mean: float, lv_scale: float):
    A = parts_to_image(lv, R)
    l2, off, dg = matrix_loss(A, M, cfg.w_diag)
    total = l2
    q = g = torch.zeros((), device=A.device)
    if cfg.lambda_qlike > 0 or cfg.lambda_gmv > 0:
        q, g = covariance_losses(lv, R, S, lv_mean, lv_scale)
        total = total + cfg.lambda_qlike * q + cfg.lambda_gmv * g
    return total, {"off": off, "diag": dg, "qlike": q.detach(), "gmv": g.detach()}


def full_loss(ae, z, M, S, cfg, lv_mean: float, lv_scale: float):
    """L2 (arctanh rho, log-vol) on the decoded image + optional QLIKE / GMV on the decoded covariance."""
    A, lv, R = ae.decode_all(z)
    l2, off, dg = matrix_loss(A, M, cfg.w_diag)
    total = l2
    q = g = torch.zeros((), device=A.device)
    if cfg.lambda_qlike > 0 or cfg.lambda_gmv > 0:
        q, g = covariance_losses(lv, R, S, lv_mean, lv_scale)
        total = total + cfg.lambda_qlike * q + cfg.lambda_gmv * g
    return total, {"off": off, "diag": dg, "qlike": q.detach(), "gmv": g.detach()}
