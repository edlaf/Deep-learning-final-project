"""Optimisers: Muon (hidden weight matrices) + AdamW (everything else), decoupled weight decay,
linear-warmup + cosine learning-rate schedule (stepped every batch)."""
import math
from typing import List

import torch
from torch.optim import Optimizer


def newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate orthogonalisation U V^T of G (Keller Jordan's quintic Newton-Schulz iteration)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if transposed else X


class Muon(Optimizer):
    """MomentUm Orthogonalized by Newton-schulz. Conv kernels are flattened to (out, in*k*k)."""

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                                      weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.reshape(p.shape[0], -1)
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.mul_(group["momentum"]).add_(g)
                g = g.add(buf, alpha=group["momentum"]) if group["nesterov"] else buf
                u = newton_schulz5(g, group["ns_steps"])
                u = u * math.sqrt(max(1.0, g.shape[0] / g.shape[1]))
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(u.view_as(p).to(p.dtype), alpha=-group["lr"])


class MultiOptimizer:
    """Thin wrapper so several optimisers behave like one (zero_grad / step / param_groups)."""

    def __init__(self, opts: List[Optimizer]):
        self.opts = opts

    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.opts:
            o.step()


def _is_edge(name: str, edge_prefixes) -> bool:
    return any(name.startswith(p) for p in edge_prefixes)


def build_optimizer(model: torch.nn.Module, kind: str, lr_adam: float, lr_muon: float,
                    weight_decay: float, edge_prefixes=()):
    """kind='adamw': AdamW everywhere (decay only on >=2D weights).
    kind='muon' : Muon on hidden >=2D weights, AdamW on biases / norms / embeddings / first & last layers."""
    muon_p, decay_p, no_decay_p = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and kind == "muon" and not _is_edge(name, edge_prefixes) and min(p.shape[0], p[0].numel()) > 1:
            muon_p.append(p)
        elif p.ndim >= 2 and "pos" not in name:
            decay_p.append(p)
        else:
            no_decay_p.append(p)
    adam = torch.optim.AdamW([{"params": decay_p, "weight_decay": weight_decay},
                              {"params": no_decay_p, "weight_decay": 0.0}], lr=lr_adam, betas=(0.9, 0.95))
    opts = [adam]
    if muon_p:
        opts.append(Muon(muon_p, lr=lr_muon, weight_decay=weight_decay))
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    return MultiOptimizer(opts), {"muon": sum(p.numel() for p in muon_p),
                                  "adamw": sum(p.numel() for p in decay_p + no_decay_p)}


class WarmupCosine:
    """lr = base_lr * warmup(step) then cosine decay to min_frac * base_lr. Call .step() every batch."""

    def __init__(self, opt: MultiOptimizer, total_steps: int, warmup_frac: float = 0.05, min_frac: float = 0.05):
        self.opt, self.total = opt, max(1, total_steps)
        self.warm = max(1, int(warmup_frac * total_steps))
        self.min_frac, self.t = min_frac, 0
        self._apply()

    def factor(self):
        if self.t < self.warm:
            return (self.t + 1) / self.warm
        prog = min(1.0, (self.t - self.warm) / max(1, self.total - self.warm))
        return self.min_frac + (1 - self.min_frac) * 0.5 * (1 + math.cos(math.pi * prog))

    def _apply(self):
        f = self.factor()
        for g in self.opt.param_groups:
            g["lr"] = g["base_lr"] * f

    def step(self):
        self.t += 1
        self._apply()
