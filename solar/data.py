"""Whole-episode train, gate and held-out calibration splits."""

from typing import NamedTuple

import numpy as np
import torch

from .datasets import dataset_digest


class Frame(NamedTuple):
    s: torch.Tensor
    o: torch.Tensor
    a: torch.Tensor
    prev_r: torch.Tensor


class Data:
    def __init__(self, path, device, sparse=False):
        self.digest = dataset_digest(path)
        with np.load(path, allow_pickle=False) as arrays:
            for k in ("s", "o", "a", "r", "legal", "done", "win"):
                setattr(self, k, torch.from_numpy(arrays[k]).to(device))
        self.device = device
        self.a = self.a.long()
        self.s, self.o, self.r = self.s.float(), self.o.float(), self.r.float()
        if sparse:
            self.r = self.win.float()
        self.start = self.done.roll(1)
        self.prev_r = self.r.roll(1) * (~self.start)
        self.N, self.A = self.legal.shape[1:]
        self.dims = (self.s.size(1), self.o.size(2), self.N, self.A)
        starts = self.start.nonzero().flatten().cpu().numpy()
        split = np.random.default_rng(2026).permutation(len(starts))
        n = max(1, int(0.025 * len(starts)))
        labels = np.zeros(len(starts), dtype="int8")
        labels[split[:n]], labels[split[n : 2 * n]] = 1, 2
        idx = torch.as_tensor(np.repeat(labels, np.diff(np.r_[starts, len(self.r)])), device=device)
        self.train, self.val, self.test = [(idx == i).nonzero().flatten() for i in range(3)]

    def sample(self, size):
        return self.train[torch.randint(len(self.train), (size,), device=self.device)]

    def previous(self, i):
        j = i - 1
        return Frame(self.s[j], self.o[j], self.a[j], self.prev_r[j]), ~self.start[i]

    def frame(self, i):
        return Frame(self.s[i], self.o[i], self.a[i], self.prev_r[i])

    def next(self, i):
        # Last logged transition has no next observation. Its targets are masked.
        return i + (~self.done[i]).long()
