"""From-scratch fair graph-training baselines on the retained graph G_R.

Purpose
-------
Reviewer objection (M2): the comparison set contains only FairGU and our own
FGU-R, while full-graph fair-training methods (FairGNN / FairAC / FairSIN) are
excluded by a prose argument and never given numbers.  This module trains those
methods *from scratch on G_R* (the post-deletion retained graph), which is the
"retrain from scratch" route our paper already names in Sect. 3.1.3, and so
supplies the missing rows without changing the task setting.

Status of the implementations
-----------------------------
* FairGNN  official code: https://github.com/EnyanDai/FairGNN  (TensorFlow 1.x)
* FairAC   official code: https://github.com/donglgcn/FairAC   (PyTorch)
* FairSIN  official code: https://github.com/BUPT-GAMMA/FairSIN (PyTorch)

The FairGNN reference implementation is TensorFlow 1.x and cannot run on our
PyTorch 2.11 stack; therefore all three objectives are re-instantiated inside
one PyTorch training stack so that they share the backbone, the optimizer and
the data contract.  Results are reported as a *from-scratch re-training
reference*, never as a reproduction of the original paper numbers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# graph utilities
# --------------------------------------------------------------------------- #
def normalized_adj(edge_index: torch.Tensor, n: int, device) -> torch.sparse.Tensor:
    """Symmetric normalised adjacency with self-loops (GCN convention).

    ``edge_index[0]`` is the source, ``edge_index[1]`` the target.
    """
    loop = torch.arange(n, device=device)
    src = torch.cat([edge_index[0], loop])
    dst = torch.cat([edge_index[1], loop])
    deg = torch.bincount(dst, minlength=n).float()
    dinv = deg.pow(-0.5)
    dinv[~torch.isfinite(dinv)] = 0.0
    w = dinv[src] * dinv[dst]
    idx = torch.stack([src, dst])
    return torch.sparse_coo_tensor(idx, w, (n, n), device=device).coalesce()


def degrees(edge_index: torch.Tensor, n: int) -> torch.Tensor:
    """Undirected degree, self-loops excluded."""
    ones = torch.ones(edge_index.shape[1], device=edge_index.device)
    d = torch.zeros(n, device=edge_index.device)
    d.index_add_(0, edge_index[0], ones)
    d.index_add_(0, edge_index[1], ones)
    return d


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lambd * g, None


def grad_reverse(x, lambd=1.0):
    return _GradReverse.apply(x, lambd)


# --------------------------------------------------------------------------- #
# backbone
# --------------------------------------------------------------------------- #
class GCNEncoder(nn.Module):
    """Two-layer GCN, hidden 64, dropout 0.5 (same capacity as the paper's backend)."""

    def __init__(self, in_dim, hidden=64, out_dim=64, dropout=0.5):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x, adj):
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(torch.sparse.mm(adj, self.lin1(h)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return torch.sparse.mm(adj, self.lin2(h))


class ClsHead(nn.Module):
    def __init__(self, dim, n_cls=2):
        super().__init__()
        self.fc = nn.Linear(dim, n_cls)

    def forward(self, z):
        return self.fc(z)


class SensHead(nn.Module):
    """Sensitive-attribute classifier used adversarially against the encoder."""

    def __init__(self, dim, n_sens=2, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, n_sens)
        )

    def forward(self, z):
        return self.net(z)


# --------------------------------------------------------------------------- #
# methods
# --------------------------------------------------------------------------- #
@dataclass
class MethodConfig:
    name: str = "FairGNN"
    hidden: int = 64
    dropout: float = 0.5
    epochs: int = 1000
    lr: float = 5e-3
    weight_decay: float = 1e-6
    adv_lambda: float = 1.0
    cov_lambda: float = 1.0
    dp_lambda: float = 1.0
    orth_lambda: float = 1.0
    eval_every: int = 10
    # checkpoint rule: maximise (val_bacc - tradeoff * val_sp), both in [0,1]
    tradeoff: float = 0.5
    seed: int = 0
    extra: dict = field(default_factory=dict)


class Model(nn.Module):
    """Backbone shared by all three objectives.

    FairSIN keeps two disentangled channels; the other methods use a single
    embedding and emulate the second channel with a detached copy so that the
    interface (``encode`` -> list of channels) stays uniform.
    """

    def __init__(self, cfg: MethodConfig, in_dim: int, split_channel: bool):
        super().__init__()
        self.cfg = cfg
        self.split = split_channel
        out_dim = cfg.hidden
        self.encoder = GCNEncoder(in_dim, cfg.hidden, out_dim, cfg.dropout)
        self.cls = ClsHead(out_dim if not split_channel else out_dim // 2)
        self.sens = SensHead(out_dim if not split_channel else out_dim // 2)

    def encode(self, x, adj):
        z = self.encoder(x, adj)
        if self.split:
            half = z.shape[1] // 2
            return z, z[:, :half], z[:, half:]
        return z, z, z

    def forward(self, x, adj):
        z, z_fair, z_sens = self.encode(x, adj)
        logits = self.cls(z if not self.split else z_fair)
        s_logits_fair = self.sens(z_fair if not self.split else z_fair) if self.split else None
        s_logits_sens = self.sens(z_sens) if self.split else self.sens(z)
        return logits, z, z_fair, z_sens, s_logits_sens, s_logits_fair


def _covariance_penalty(s_prob: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """FairGNN covariance constraint |cov(s_hat, y)| on labelled nodes."""
    mu_s = s_prob.mean()
    mu_y = y.mean()
    return ((s_prob - mu_s) * (y - mu_y)).mean().abs()


def compute_loss(cfg: MethodConfig, model: Model, batch, train_idx):
    """batch: dict with x, adj, y, s, degree."""
    x, adj = batch["x"], batch["adj"]
    y_all, s_all, deg = batch["y"], batch["s"], batch["degree"]

    logits, z, z_fair, z_sens, s_logits_sens, s_logits_fair = model(x, adj)
    y, s = y_all[train_idx], s_all[train_idx]
    loss_cls = F.cross_entropy(logits[train_idx], y)

    if cfg.name == "GCN":
        return loss_cls, {"cls": loss_cls.item()}

    # adversarial sensitive-attribute branch: encoder minimises, head maximises
    z_for_adv = z_fair if cfg.name == "FairSIN" else z
    s_logits_adv = model.sens(grad_reverse(z_for_adv, 1.0))
    loss_adv = F.cross_entropy(s_logits_adv[train_idx], s)

    # the discriminator itself is trained on the un-reversed embedding
    s_logits_true = model.sens(z_for_adv.detach())
    loss_disc = F.cross_entropy(s_logits_true[train_idx], s)

    parts = {"cls": loss_cls.item(), "adv": loss_adv.item()}
    loss = loss_cls + cfg.adv_lambda * loss_adv + loss_disc

    if cfg.name == "FairGNN":
        s_prob = torch.softmax(s_logits_true, dim=1)[:, 1]
        cov = _covariance_penalty(s_prob[train_idx], y.float())
        loss = loss + cfg.cov_lambda * cov
        parts["cov"] = cov.item()

    elif cfg.name == "FairAC":
        # fairness-aware contribution: weight nodes by inverse degree so that
        # hub nodes cannot dominate the parity term (FairAC's core idea,
        # approximated here because the official contribution estimator relies
        # on a second-order influence computation we do not re-derive).
        w = (1.0 / (deg[train_idx].clamp(min=1.0)))
        w = w / w.mean()
        pos = torch.sigmoid(logits[train_idx, 1])
        rate = []
        for g in (0, 1):
            m = (s == g)
            rate.append((w[m] * pos[m]).sum() / w[m].sum().clamp(min=1e-6))
        dp = (rate[0] - rate[1]).abs()
        loss = loss + cfg.dp_lambda * dp
        parts["dp"] = dp.item()

    elif cfg.name == "FairSIN":
        # sensitive information neutralisation: keep the fair channel orthogonal
        # to the sensitive channel and let the discriminator read only the latter
        zf = z_fair - z_fair.mean(0, keepdim=True)
        zs = z_sens - z_sens.mean(0, keepdim=True)
        orth = (zf * zs).mean(0).abs().mean()
        loss = loss + cfg.orth_lambda * orth
        parts["orth"] = orth.item()

    return loss, parts


@torch.no_grad()
def predict_proba(model: Model, x, adj) -> torch.Tensor:
    logits, *_ = model(x, adj)
    return torch.softmax(logits, dim=1)[:, 1]
