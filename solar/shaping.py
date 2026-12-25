"""Appendices A, G and H. No online evaluation enters this module."""

import math
from collections import deque

import numpy as np
import torch


class Plateau:
    def __init__(self, seed, mode="bootstrap", window=3, alpha=0.05, draws=1000):
        self.mode, self.window, self.alpha, self.draws = mode, window, alpha, draws
        self.rng = np.random.default_rng(seed)
        self.recent = deque(maxlen=window)
        self.streak = 0

    def update(self, returns):
        x = np.asarray(returns, dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite evaluation")
        p, gap, active = None, None, False
        if self.recent:
            d = x - max(self.recent, key=np.mean)
            gap = float(d.mean())
            if self.mode == "bootstrap":
                # Upper tail under a centered null, relative to the observed statistic.
                boot = self.rng.choice(d - gap, size=(self.draws, len(d)), replace=True)
                p = float((boot.mean(1) >= gap).mean())
                self.streak = self.streak + 1 if p > self.alpha else 0
                active = self.streak >= self.window
            else:
                active = gap <= float(self.mode)
        self.recent.append(x.copy())
        return dict(active=active, p=p, gap=gap, streak=self.streak, proxy=float(x.mean()))


def features(s, n, a):
    """State-only proxies for agreement, proximity and action diversity."""
    stride = 4 if a - 6 in (3, 6, 8) and s.shape[-1] == n * (4 + a) + (a - 6) * 3 else 7
    allies = s[:, : n * stride].reshape(-1, n, stride)
    alive = (allies[..., 0] > 0.02).float()
    xy = allies[..., 2:4]
    last = s[:, -n * a :].reshape(-1, n, a) * alive[..., None]
    count = last.sum(1)
    total = count.sum(-1)
    align = (count * (count - 1)).sum(-1) / (total * (total - 1)).clamp_min(1)
    pairs = alive[:, :, None] * alive[:, None, :]
    dist = (xy[:, :, None] - xy[:, None, :]).norm(dim=-1)
    n_live = alive.sum(-1)
    mean_dist = (pairs * dist).sum((1, 2)) / (n_live * (n_live - 1)).clamp_min(1)
    proximity = (-mean_dist).exp() * (n_live > 1)
    freq = count / total.clamp_min(1)[:, None]
    entropy = -(freq * freq.clamp_min(1.0e-8).log()).sum(-1) / math.log(n)
    return torch.stack([align, proximity, entropy], -1)


def shaping_basis(s, sn, done, u, n, a, mode="exp", gamma=0.99, lam=0.1, kappa=1.0):
    if mode == "random":
        u = u[torch.randperm(len(u), device=u.device)]
    if mode == "hard":
        weight = lam * (u <= 0.5)
    elif mode == "none":
        weight = torch.ones_like(u)
    elif mode in ("exp", "random"):
        weight = lam * torch.exp(-kappa * u)
    else:
        raise ValueError(mode)
    return weight[:, None] * (gamma * (~done)[:, None] * features(sn, n, a) - features(s, n, a))


def ars_update(w, directions, scores, sigma=0.05, lr=0.02, top=2):
    """Eq. 40. Each row of scores is a matched (+, -) pair."""
    idx = scores.amax(1).topk(top).indices
    scale = scores.std(unbiased=False) + 1.0e-8
    diff = (scores[idx, 0] - scores[idx, 1]) / (2 * sigma * scale)
    return (w + lr * (diff[:, None] * directions[idx]).mean(0)).clamp(0, 1)
