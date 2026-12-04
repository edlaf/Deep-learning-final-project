"""Alpha network.

Per decision date t and stock i:
  * structure token : CNN over the stock-ordered idio / raw correlation matrices (an image), pooled over columns
                      -> one small embedding per stock
  * time tokens     : the stock's features at the last `n_time_tokens` dates (stride `time_stride`), each projected
                      to a small dimension by a linear layer (with feature dropout)
  * + sector embedding + market-regime embedding
Then `n_blocks` x [intra-stock attention (across the stock's tokens) -> inter-stock attention (across the 100
stocks, per token position) -> position-wise linear MLP], dropout 0.4. Readout from the current-date token.

Attention = multi-head with DeepSeek-style latent (low-rank) Q / KV projections (MLA) and a choice of score
function: softmax, laplace (MEGA), sigmoid (with -log n bias), relu2, topk (sparse), diff (Differential Transformer), or
mixed (each head of the same layer uses its own score function). The type can alternate from block to block.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AlphaConfig

_MU, _SIGMA = math.sqrt(0.5), math.sqrt(1.0 / (4.0 * math.pi))


class MLAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, head_dim: int, kv_latent: int, q_latent: int, kind: str = "softmax",
                 dropout: float = 0.0, head_kinds=("softmax", "laplace", "sigmoid", "relu2"), topk: int = 10,
                 gated: bool = False, qk_norm: bool = False):
        super().__init__()
        self.h, self.dh, self.kind, self.topk = n_heads, head_dim, kind, topk
        # Qwen tricks: element-wise sigmoid output gate (Gated Attention, Qwen3-Next) and QK RMSNorm (Qwen3)
        self.gate = nn.Linear(dim, n_heads * head_dim) if gated else None
        self.qn = nn.RMSNorm(head_dim) if qk_norm else nn.Identity()
        self.kn = nn.RMSNorm(head_dim) if qk_norm else nn.Identity()
        if kind == "mixed":
            self.head_kinds = [head_kinds[i % len(head_kinds)] for i in range(n_heads)]
        mult = 2 if kind == "diff" else 1               # diff attention uses two query / key sets
        inner = n_heads * head_dim
        self.q_down, self.q_norm = nn.Linear(dim, q_latent, bias=False), nn.LayerNorm(q_latent)
        self.q_up = nn.Linear(q_latent, mult * inner, bias=False)
        self.kv_down, self.kv_norm = nn.Linear(dim, kv_latent, bias=False), nn.LayerNorm(kv_latent)
        self.k_up = nn.Linear(kv_latent, mult * inner, bias=False)
        self.v_up = nn.Linear(kv_latent, inner, bias=False)
        self.out = nn.Linear(inner, dim)
        self.drop = nn.Dropout(dropout)
        if kind == "diff":
            self.lam_init = 0.8
            self.lam = nn.Parameter(torch.zeros(n_heads))           # lambda = lam_init * sigmoid-ish reparam
            self.head_norm = nn.GroupNorm(n_heads, inner)

    def _scores_to_weights(self, s: torch.Tensor, kind: str = None) -> torch.Tensor:
        kind = kind or self.kind
        Lk = s.shape[-1]
        if kind == "mixed":                                                # one score function per head
            return torch.cat([self._scores_to_weights(s[:, i : i + 1], k) for i, k in enumerate(self.head_kinds)], dim=1)
        if kind == "softmax":
            return s.softmax(-1)
        if kind == "laplace":
            a = 0.5 * (1.0 + torch.erf((s - _MU) / (_SIGMA * math.sqrt(2.0))))
            return a / (a.sum(-1, keepdim=True) + 1e-6)
        if kind == "sigmoid":
            return torch.sigmoid(s - math.log(Lk))
        if kind == "topk":                                                 # sparse: keep the k best keys per query
            k = min(self.topk, Lk)
            thr = s.topk(k, dim=-1).values[..., -1:]
            return s.masked_fill(s < thr, float("-inf")).softmax(-1)
        if kind == "relu2":
            return F.relu(s) ** 2 / Lk
        raise ValueError(kind)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        q = self.q_up(self.q_norm(self.q_down(x)))
        c = self.kv_norm(self.kv_down(x))
        k, v = self.k_up(c), self.v_up(c)
        split = lambda t, m: t.view(B, L, m * self.h, self.dh).transpose(1, 2)
        v = split(v, 1)
        if self.kind == "diff":
            q, k = self.qn(split(q, 2)), self.kn(split(k, 2))
            s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)            # (B, 2h, L, L)
            a1, a2 = s[:, : self.h].softmax(-1), s[:, self.h :].softmax(-1)
            lam = self.lam_init * torch.sigmoid(self.lam)[None, :, None, None] * 2
            o = (self.drop(a1 - lam * a2) @ v)                             # (B, h, L, dh)
            o = o.transpose(1, 2).reshape(B * L, self.h * self.dh)
            o = self.head_norm(o).view(B, L, -1) * (1 - self.lam_init)
            return self.out(self._gate(o, x))
        q, k = self.qn(split(q, 1)), self.kn(split(k, 1))
        a = self._scores_to_weights((q @ k.transpose(-1, -2)) / math.sqrt(self.dh))
        o = (self.drop(a) @ v).transpose(1, 2).reshape(B, L, self.h * self.dh)
        return self.out(self._gate(o, x))

    def _gate(self, o, x):
        return o if self.gate is None else o * torch.sigmoid(self.gate(x))


class Block(nn.Module):
    """intra-stock attention -> inter-stock attention -> linear MLP (pre-norm residuals)."""

    def __init__(self, cfg: AlphaConfig, j: int = 0):
        super().__init__()
        d = cfg.d_model
        pick = lambda k: k if isinstance(k, str) else k[j % len(k)]       # alternate types across blocks
        self.kinds = (pick(cfg.intra_attention), pick(cfg.inter_attention))
        mk = lambda kind, k: MLAttention(d, cfg.n_heads, cfg.head_dim, cfg.kv_latent, cfg.q_latent, kind, cfg.dropout,
                                         cfg.head_kinds, k, cfg.gated_attn, cfg.qk_norm)
        self.n1, self.intra = nn.LayerNorm(d), mk(self.kinds[0], cfg.topk_intra)
        self.n2, self.inter = nn.LayerNorm(d), mk(self.kinds[1], cfg.topk)
        self.n3 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):                                   # x (B, N, T, d)
        B, N, T, d = x.shape
        h = x.reshape(B * N, T, d)
        h = h + self.drop(self.intra(self.n1(h)))                          # across the stock's own tokens
        h = h.view(B, N, T, d).transpose(1, 2).reshape(B * T, N, d)
        h = h + self.drop(self.inter(self.n2(h)))                          # across stocks, same token position
        h = h.view(B, T, N, d).transpose(1, 2)
        return h + self.drop(self.mlp(self.n3(h)))


class CorrCNN(nn.Module):
    """(B, 3, N, N) [idio corr, raw corr, diag mask] -> (B, N, d): dilated convs at full resolution, column pooling."""

    def __init__(self, c: int, d: int, norm: bool = False, in_ch: int = 3):
        super().__init__()
        gn = (lambda: nn.GroupNorm(min(4, c), c)) if norm else (lambda: nn.Identity())
        layers = [nn.Conv2d(in_ch, c, 3, padding=1), gn(), nn.GELU(),
                  nn.Conv2d(c, c, 3, padding=2, dilation=2), gn(), nn.GELU(),
                  nn.Conv2d(c, c, 3, padding=4, dilation=4), gn(), nn.GELU()]
        if not norm:                                     # keep the old module indices (old checkpoints load)
            layers = [l for l in layers if not isinstance(l, nn.Identity)]
        self.net = nn.Sequential(*layers)
        self.proj = nn.Sequential(nn.Linear(2 * c, d), nn.LayerNorm(d)) if norm else nn.Linear(2 * c, d)

    def forward(self, M):
        h = self.net(M)                                                   # (B, c, N, N)
        pooled = torch.cat([h.mean(-1), h.amax(-1)], dim=1)               # pool over columns -> (B, 2c, N)
        return self.proj(pooled.transpose(1, 2))


class AlphaNet(nn.Module):
    def __init__(self, cfg: AlphaConfig, n_feat: int, n_market: int, n_sectors: int):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.feat_proj = nn.Linear(n_feat, d)                              # "features -> small dim" linear layer
        self.time_pos = nn.Parameter(torch.zeros(cfg.n_time_tokens + 1, d))
        nn.init.normal_(self.time_pos, std=0.02)
        self.sector_emb = nn.Embedding(n_sectors, d)
        self.market = nn.Sequential(nn.Linear(n_market, d), nn.GELU(), nn.Linear(d, d))
        self.cnn = CorrCNN(cfg.cnn_channels, d, cfg.input_norm, {"idio": 2, "idio_multi": 6}.get(cfg.corr_input, 3))
        # input_norm: every branch enters at a comparable scale (features LN'd, sector embedding small)
        self.feat_norm = nn.LayerNorm(d) if cfg.input_norm else nn.Identity()
        if cfg.input_norm:
            nn.init.normal_(self.sector_emb.weight, std=0.1)
        self.in_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg, j) for j in range(cfg.n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        if cfg.consensus:
            self.y_proj = nn.Linear(2, d)                # (past target value, known flag) -> added to the token

    def forward(self, X, corr, mkt, sector, ytok=None, yvis=None):
        """X (B, N, L, F) features; corr (B, 3, N, N); mkt (B, G); sector (N,) long -> (B, N) prediction."""
        B, N, L, Fd = X.shape
        if self.training and self.cfg.feat_dropout > 0:                   # drop whole features per stock
            keep = (torch.rand(B, N, 1, Fd, device=X.device) > self.cfg.feat_dropout).float()
            X = X * keep / (1 - self.cfg.feat_dropout)
        tok = self.feat_norm(self.feat_proj(X))                            # (B, N, L, d)
        if self.cfg.consensus:                                             # yvis: targets visible to the model
            tok = tok + self.y_proj(torch.stack([ytok * yvis, yvis], dim=-1))
        struct = self.cnn(corr)[:, :, None, :]                             # (B, N, 1, d)
        x = torch.cat([struct, tok], dim=2) + self.time_pos
        x = x + self.sector_emb(sector)[None, :, None, :] + self.market(mkt)[:, None, None, :]
        x = self.in_drop(x)
        for blk in self.blocks:
            x = blk(x)
        if self.cfg.consensus:
            return self.head(x[:, :, 1:, :])[..., 0]                       # (B, N, L): every time token
        return self.head(x[:, :, -1, :])[..., 0]                           # current-date token


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
