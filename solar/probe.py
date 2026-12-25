"""Short, disposable adaptation of each ARS candidate using matched model data."""

import copy

import torch
from torch.nn import functional as F

from .agent import Batch
from .runtime import Steps
from .shaping import ars_update


class Probe:
    def __init__(self, agent, data, graph, steps):
        self.actor, self.q = copy.deepcopy(agent.actor), copy.deepcopy(agent.q)
        self.target = agent.target
        self.params = list(self.q.parameters()) + list(self.actor.parameters())
        self.opt = torch.optim.Adam(self.params, lr=3e-4, fused=graph, capturable=graph)
        self.w = torch.zeros(3, device=data.device)
        self.ids, self.choices = agent.ids, agent.choices
        self.size = min(250, steps)
        if steps % self.size:
            raise ValueError("adaptation budget must be divisible by 250 when >250")
        self.steps = steps
        self.rows = torch.arange(self.size, device=data.device)
        self.run = Steps(self.gradient, graph)
        self.buf = None

    def gradient(self):
        # Deterministic actor/critic surrogate on the same simulated samples for
        # every direction. The target critic and other agents' sampled actions are fixed.
        b = self.buf
        self.opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            peer = self.actor(b.on, b.ln).argmax(-1)
            y = b.r + b.basis @ self.w + 0.99 * (~b.done) * self.target(b.sn, peer)
            mask = self.rows[:, None] % len(self.ids) == self.ids
            joint = torch.where(mask[:, None, :], self.choices[None, :, None], b.a[:, None, :])
            values = self.q(b.s, joint)
        td = F.mse_loss(self.q(b.s, b.a), y)
        local = (self.actor(b.o, b.legal) * mask[:, :, None]).sum(1)
        loss = td - (local.softmax(-1) * values).sum(1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 10.0)
        self.opt.step()
        return loss.detach()

    def adapt(self, agent, sim, batch, candidate):
        # Reset ALL optimizer state, including the Adam step count, for each probe.
        with torch.no_grad():
            torch._foreach_copy_(self.params, agent.params)
            for state in self.opt.state.values():
                for value in state.values():
                    value.zero_()
            self.w.copy_(candidate)
        if self.buf is None:
            self.buf = Batch(*(x[: self.size].clone() for x in batch))
        for start in range(0, self.steps, self.size):
            for dst, src in zip(self.buf, batch):
                dst.copy_(src[start : start + self.size])
            self.run()
        return sim.score(self.actor)

    def update(self, agent, sim, batch, w, mask, generator):
        if len(batch.s) < self.steps:
            raise ValueError("Increase --rollouts for the requested ARS horizon")
        directions = torch.randn(4, 3, device=w.device, generator=generator) * mask
        scores = []
        for direction in directions:
            for sign in [1, -1]:
                candidate = (w + sign * 0.05 * direction).clamp(0, 1) * mask
                scores.append(self.adapt(agent, sim, batch, candidate))
        results = torch.stack(scores).view(4, 2)
        return ars_update(w, directions, results) * mask, results
