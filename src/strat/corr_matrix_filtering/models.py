"""Latent diffusion model for correlation / covariance filtering.

Pieces
------
* MLALaplaceAttention : multi-head attention with DeepSeek-style Multi-head Latent Attention
  (queries and keys/values go through a small low-rank latent before being expanded per head)
  and the MEGA Laplace attention function instead of softmax.
* MatrixAutoencoder    : CNN that treats the (Fisher-z corr / log-vol) matrix as an image, compresses it
  to a small latent (latent_ch x 25 x 25) and decodes back to a symmetric matrix. Only the n(n+1)/2
  upper-triangle entries are free (output is symmetrised), off-diagonal goes through tanh -> rho.
* ConditionEncoder     : CNN over the input matrices (5d/20d/63d/252d + differences) + temporal attention
  over the last weekly matrices + MLP over global features (FF5, eigenvalues...).
* LatentUNet           : small U-Net denoiser on the latent, shared across the 20 diffusion steps
  (step given as input), with axial (row / column) MLA-Laplace attention.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config

# --------------------------------------------------------------------------- attention

_MU = math.sqrt(0.5)
_SIGMA = math.sqrt(1.0 / (4.0 * math.pi))


def laplace_attention_fn(x: torch.Tensor) -> torch.Tensor:
    """MEGA (Ma et al., 2022) Laplace attention function: 0.5 * (1 + erf((x - mu) / (sigma * sqrt(2))))."""
    return 0.5 * (1.0 + torch.erf((x - _MU) / (_SIGMA * math.sqrt(2.0))))


class MLALaplaceAttention(nn.Module):
    """Multi-head attention with low-rank latent Q / KV projections (DeepSeek MLA) + Laplace scores."""

    def __init__(self, dim: int, n_heads: int = 4, head_dim: int = 8, kv_latent: int = 16,
                 q_latent: int = 16, kind: str = "laplace", dropout: float = 0.0):
        super().__init__()
        self.h, self.dh, self.kind = n_heads, head_dim, kind
        inner = n_heads * head_dim
        self.q_down = nn.Linear(dim, q_latent, bias=False)
        self.q_norm = nn.LayerNorm(q_latent)
        self.q_up = nn.Linear(q_latent, inner, bias=False)
        self.kv_down = nn.Linear(dim, kv_latent, bias=False)    # shared compressed KV latent
        self.kv_norm = nn.LayerNorm(kv_latent)
        self.k_up = nn.Linear(kv_latent, inner, bias=False)
        self.v_up = nn.Linear(kv_latent, inner, bias=False)
        self.out = nn.Linear(inner, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, context: torch.Tensor = None) -> torch.Tensor:
        ctx = x if context is None else context
        B, Lq, _ = x.shape
        Lk = ctx.shape[1]
        q = self.q_up(self.q_norm(self.q_down(x))).view(B, Lq, self.h, self.dh).transpose(1, 2)
        c = self.kv_norm(self.kv_down(ctx))
        k = self.k_up(c).view(B, Lk, self.h, self.dh).transpose(1, 2)
        v = self.v_up(c).view(B, Lk, self.h, self.dh).transpose(1, 2)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        if self.kind == "laplace":
            a = laplace_attention_fn(s)
            a = a / (a.sum(-1, keepdim=True) + 1e-6)
        else:
            a = s.softmax(-1)
        o = (self.drop(a) @ v).transpose(1, 2).reshape(B, Lq, self.h * self.dh)
        return self.out(o)


class AttnBlock(nn.Module):
    """Pre-norm attention + small MLP."""

    def __init__(self, dim: int, cfg: Config):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = MLALaplaceAttention(dim, cfg.n_heads, cfg.head_dim, cfg.kv_latent, cfg.q_latent,
                                        cfg.attention_kind, cfg.dropout)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x, context=None):
        x = x + self.attn(self.n1(x), None if context is None else self.n1(context))
        return x + self.mlp(self.n2(x))


class AxialAttention2D(nn.Module):
    """Attention across columns (within each row) then across rows (within each column), shared weights.

    Sharing the weights makes the block treat rows and columns the same way, which suits symmetric matrices.
    """

    def __init__(self, ch: int, cfg: Config):
        super().__init__()
        self.block = AttnBlock(ch, cfg)

    def forward(self, x):
        B, C, H, W = x.shape
        t = x.permute(0, 2, 3, 1).reshape(B * H, W, C)                 # tokens = columns
        t = self.block(t).view(B, H, W, C)
        t = t.permute(0, 2, 1, 3).reshape(B * W, H, C)                 # tokens = rows
        t = self.block(t).view(B, W, H, C).permute(0, 3, 2, 1)
        return t.contiguous()


class TemporalAttention(nn.Module):
    """Per-location attention over the last L weekly latent maps; query = current week."""

    def __init__(self, ch: int, L: int, cfg: Config):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(L, ch))
        nn.init.normal_(self.pos, std=0.02)
        self.block = AttnBlock(ch, cfg)

    def forward(self, h):  # h (B, L, C, H, W)
        B, L, C, H, W = h.shape
        t = h.permute(0, 3, 4, 1, 2).reshape(B * H * W, L, C) + self.pos
        q = self.block(t[:, -1:, :], context=t)                         # (BHW, 1, C)
        return q.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()


# --------------------------------------------------------------------------- conv blocks

def _gn(ch):
    return nn.GroupNorm(8 if ch % 8 == 0 else 4, ch)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, emb_dim: int = 0, dropout: float = 0.0):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = _gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.film = nn.Linear(emb_dim, 2 * cout) if emb_dim else None
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb=None):
        h = self.c1(F.silu(self.n1(x)))
        h = self.n2(h)
        if self.film is not None and emb is not None:
            scale, shift = self.film(emb)[:, :, None, None].chunk(2, dim=1)
            h = h * (1 + scale) + shift
        h = self.c2(self.drop(F.silu(h)))
        return h + self.skip(x)


class MatrixCNN(nn.Module):
    """Image encoder 100x100 -> 25x25 (two stride-2 downsamplings)."""

    def __init__(self, cin: int, chans, cout: int):
        super().__init__()
        c1, c2, c3 = chans
        self.net = nn.Sequential(
            nn.Conv2d(cin, c1, 3, padding=1), ResBlock(c1, c1),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1), ResBlock(c2, c2),
            nn.Conv2d(c2, c3, 3, stride=2, padding=1), ResBlock(c3, c3),
            _gn(c3), nn.SiLU(), nn.Conv2d(c3, cout, 1),
        )

    def forward(self, x):
        return self.net(x)


def diag_mask(n: int, device) -> torch.Tensor:
    return torch.eye(n, device=device)[None, None]


def symmetrize(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (x + x.transpose(-1, -2))


# --------------------------------------------------------------------------- autoencoder

class MatrixAutoencoder(nn.Module):
    """Target matrix image (1 x n x n) <-> latent (latent_ch x n/4 x n/4)."""

    def __init__(self, cfg: Config, n: int):
        super().__init__()
        self.n = n
        self.encoder = MatrixCNN(2, cfg.enc_channels, cfg.latent_ch)
        c1, c2, c3 = cfg.enc_channels
        self.decoder = nn.Sequential(
            nn.Conv2d(cfg.latent_ch, c3, 3, padding=1), ResBlock(c3, c3),
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c3, c2, 3, padding=1), ResBlock(c2, c2),
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c2, c1, 3, padding=1), ResBlock(c1, c1),
            _gn(c1), nn.SiLU(), nn.Conv2d(c1, 1, 3, padding=1),
        )
        self.register_buffer("latent_scale", torch.ones(1))
        self.head = cfg.head
        if cfg.head == "factor":
            # R = normalise(B B' + diag(d)): per-stock loadings b_i (k factors) + specific variance d_i > floor
            # -> symmetric PSD correlation by construction, min eigenvalue >= min_i d_i / (|b_i|^2 + d_i)
            self.diag_head = nn.Conv2d(c1, 1, 1)
            self.factor_head = nn.Sequential(nn.Linear(3 * c1, 2 * c1), nn.SiLU(), nn.Linear(2 * c1, cfg.n_factors + 1))
            self.spec_floor = cfg.spec_floor

    def encode(self, M):  # M (B, 1, n, n) -> normalised latent
        x = torch.cat([M, diag_mask(self.n, M.device).expand_as(M)], dim=1)
        return self.encoder(x) / self.latent_scale

    def decode_parts(self, z):
        """-> (std. log-vol (B, n), correlation R (B, n, n))."""
        z = z * self.latent_scale
        if self.head == "factor":
            F_ = self.decoder[:-1](z)                                        # (B, c1, n, n) features
            lv = torch.diagonal(self.diag_head(F_)[:, 0], dim1=-2, dim2=-1)
            h = torch.cat([F_.mean(-1), F_.mean(-2), torch.diagonal(F_, dim1=-2, dim2=-1)], dim=1)  # (B, 3c1, n)
            out = self.factor_head(h.transpose(1, 2))                       # (B, n, k+1)
            b, d = out[..., :-1], F.softplus(out[..., -1]) + self.spec_floor
            C = b @ b.transpose(-1, -2) + torch.diag_embed(d)
            s = torch.sqrt(torch.diagonal(C, dim1=-2, dim2=-1))
            R = C / (s[..., :, None] * s[..., None, :])
            return lv, R
        A = symmetrize(self.decoder(z))[:, 0]
        lv = torch.diagonal(A, dim1=-2, dim2=-1)
        R = torch.tanh(A)
        R = R - torch.diag_embed(torch.diagonal(R, dim1=-2, dim2=-1)) + torch.eye(self.n, device=z.device)
        return lv, R

    def decode_all(self, z):
        """-> (image A (B,1,n,n), std. log-vol (B,n), correlation R (B,n,n)) with a single decoder pass."""
        if self.head == "factor":
            lv, R = self.decode_parts(z)
            A = torch.atanh(R.clamp(-0.999, 0.999))
            A = A - torch.diag_embed(torch.diagonal(A, dim1=-2, dim2=-1)) + torch.diag_embed(lv)
            return A[:, None], lv, R
        A = symmetrize(self.decoder(z * self.latent_scale))
        lv = torch.diagonal(A[:, 0], dim1=-2, dim2=-1)
        R = torch.tanh(A[:, 0])
        R = R - torch.diag_embed(torch.diagonal(R, dim1=-2, dim2=-1)) + torch.eye(self.n, device=z.device)
        return A, lv, R

    def decode(self, z):
        """Image (B, 1, n, n): diag = std. log-vol, off-diag = arctanh(rho)  (the space of the L2 loss).

        'free' head: the decoder output A itself (rho = tanh(A), tanh last layer).
        'factor' head: arctanh of the factor-model correlation (clamped at |rho| < 0.999).
        """
        if self.head == "factor":
            lv, R = self.decode_parts(z)
            A = torch.atanh(R.clamp(-0.999, 0.999))
            A = A - torch.diag_embed(torch.diagonal(A, dim1=-2, dim2=-1)) + torch.diag_embed(lv)
            return A[:, None]
        A = self.decoder(z * self.latent_scale)
        return symmetrize(A)

    @staticmethod
    def corr_from(A):
        return torch.tanh(A)

    def forward(self, M):
        return self.decode(self.encode(M))


# --------------------------------------------------------------------------- conditioning

class ConditionEncoder(nn.Module):
    """Inputs at decision day d -> (cond map 25x25, global embedding)."""

    N_IMG_CH = 7   # 5d, 20d, 63d, 252d, 5d-252d, 20d-252d, diag mask

    def __init__(self, cfg: Config, n: int, n_glob: int):
        super().__init__()
        self.n = n
        self.has_base = cfg.base != "none"
        self.extra = cfg.extra_inputs
        extra_ch = 0
        if self.extra:          # stock features -> symmetric pair maps; idio corr 21/63/252 + 2 differences
            self.sx_norm = nn.LayerNorm(cfg.n_stock_feat)
            self.sx_proj = nn.Linear(cfg.n_stock_feat, 2 * cfg.pair_maps)
            extra_ch = 5 + 2 * cfg.pair_maps
        self.img_cnn = MatrixCNN(self.N_IMG_CH + 2 * self.has_base + extra_ch, cfg.enc_channels, cfg.cond_ch)
        # cheap patchify CNN for the L history matrices (4x4 patches -> 25x25), then one residual conv block
        self.hist_cnn = nn.Sequential(nn.Conv2d(2, cfg.hist_ch, 4, stride=4), ResBlock(cfg.hist_ch, cfg.hist_ch))
        self.temporal = TemporalAttention(cfg.hist_ch, cfg.history_weeks, cfg)
        self.fuse = nn.Conv2d(cfg.cond_ch + cfg.hist_ch, cfg.cond_ch, 1)
        self.glob_mlp = nn.Sequential(nn.Linear(n_glob, cfg.emb_dim), nn.SiLU(), nn.Dropout(cfg.dropout),
                                      nn.Linear(cfg.emb_dim, cfg.emb_dim))

    def forward(self, imgs, hist, glob, sx=None, icorr=None):
        """imgs (B, 4, n, n) [5d,20d,63d,252d]; hist (B, L, n, n); glob (B, G)."""
        B = imgs.shape[0]
        m = diag_mask(self.n, imgs.device).expand(B, 1, self.n, self.n)
        parts = [imgs, imgs[:, 0:1] - imgs[:, 3:4], imgs[:, 1:2] - imgs[:, 3:4], m]
        if self.has_base:                                   # imgs[:, 4] = Ledoit-Wolf 252d image
            parts.insert(3, imgs[:, 0:1] - imgs[:, 4:5])
        if self.extra:
            u, v = self.sx_proj(self.sx_norm(sx)).chunk(2, dim=-1)                 # (B, n, k) each
            uu = (u[:, :, None, :] * u[:, None, :, :]).permute(0, 3, 1, 2)          # u_i u_j
            vv = (v[:, :, None, :] + v[:, None, :, :]).permute(0, 3, 1, 2)          # v_i + v_j
            parts += [icorr, uu, vv]
        x = torch.cat(parts, dim=1)
        c_img = self.img_cnn(x)
        L = hist.shape[1]
        h = torch.stack([hist, m.expand(B, L, self.n, self.n)], dim=2).flatten(0, 1)   # (B*L, 2, n, n)
        h = self.hist_cnn(h).view(B, L, -1, *c_img.shape[-2:])
        c_hist = self.temporal(h)
        return self.fuse(torch.cat([c_img, c_hist], dim=1)), self.glob_mlp(glob)


# --------------------------------------------------------------------------- denoiser

def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], dim=-1)


class LatentUNet(nn.Module):
    """x0-prediction denoiser on the latent (latent_ch x 25 x 25); same network for every diffusion step."""

    def __init__(self, cfg: Config):
        super().__init__()
        c1, c2 = cfg.unet_channels
        E = cfg.emb_dim
        self.E = E
        self.t_mlp = nn.Sequential(nn.Linear(E, E), nn.SiLU(), nn.Linear(E, E))
        self.inp = nn.Conv2d(cfg.latent_ch + cfg.cond_ch, c1, 3, padding=1)
        self.down_block = ResBlock(c1, c1, E, cfg.dropout)
        self.down_attn = AxialAttention2D(c1, cfg)
        self.down = nn.Conv2d(c1, c2, 3, stride=2, padding=1)                  # 25 -> 13
        self.mid1 = ResBlock(c2, c2, E, cfg.dropout)
        self.mid_attn = AxialAttention2D(c2, cfg)
        self.mid2 = ResBlock(c2, c2, E, cfg.dropout)
        self.up_conv = nn.Conv2d(c2, c1, 3, padding=1)
        self.up_block = ResBlock(2 * c1, c1, E, cfg.dropout)
        self.out = nn.Sequential(_gn(c1), nn.SiLU(), nn.Conv2d(c1, cfg.latent_ch, 3, padding=1))

    def forward(self, z_t, t, cond_map, glob_emb):
        emb = self.t_mlp(timestep_embedding(t, self.E)) + glob_emb
        h = self.inp(torch.cat([z_t, cond_map], dim=1))
        h1 = self.down_attn(self.down_block(h, emb))
        h = self.down(h1)
        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)
        h = F.interpolate(h, size=h1.shape[-2:], mode="nearest")
        h = self.up_block(torch.cat([self.up_conv(h), h1], dim=1), emb)
        return self.out(h)


class CorrDiffusionModel(nn.Module):
    def __init__(self, cfg: Config, n: int, n_glob: int):
        super().__init__()
        self.cond = ConditionEncoder(cfg, n, n_glob)
        self.unet = LatentUNet(cfg)
        self.has_base = cfg.base != "none"
        if self.has_base:
            # per-date gates g = (g_corr, g_vol) in (0,1): output = (1-g) * Ledoit-Wolf + g * diffusion.
            # Convex mix of PSD correlations -> PSD. Initialised at g ~ 0.1 (start close to Ledoit-Wolf).
            self.gate = nn.Sequential(nn.Linear(cfg.emb_dim + cfg.cond_ch, 32), nn.SiLU(), nn.Linear(32, 2))
            nn.init.zeros_(self.gate[2].weight)
            nn.init.constant_(self.gate[2].bias, -2.2)

    def gates(self, cond):
        cmap, gemb = cond
        return torch.sigmoid(self.gate(torch.cat([gemb, cmap.mean((-1, -2))], dim=-1)))

    def mix(self, lv, R, cond, base_lv, base_R):
        g = self.gates(cond)
        gc, gv = g[:, 0, None, None], g[:, 1, None]
        return (1 - gv) * base_lv + gv * lv, (1 - gc) * base_R + gc * R

    def forward(self, z_t, t, cond):
        cond_map, glob_emb = cond
        return self.unet(z_t, t, cond_map, glob_emb)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
