import torch

from .agent import Batch, sample
from .data import Frame
from .shaping import shaping_basis
from .world import predict


def legal_from_obs(obs, n_actions):
    """Recover the standard SMAC v1 mask from observation features."""
    enemies = n_actions - 6
    homogeneous = obs.size(-1) == 4 + enemies * 5 + (obs.size(1) - 1) * 5 + 1
    stride = 5 if homogeneous else 8
    health = obs[..., -1 if homogeneous else -4]
    alive = health > 0.03
    return torch.cat(
        [
            ~alive[..., None],
            alive[..., None],
            (obs[..., :4] > 0.5) & alive[..., None],
            (obs[..., 4 : 4 + enemies * stride : stride] > 0.5) & alive[..., None],
        ],
        -1,
    )


class Simulator:
    def __init__(self, data, models, scale, seed, throttle, kappa, horizon=5):
        self.d, self.models, self.scale = data, models, scale
        self.throttle, self.kappa, self.horizon = throttle, kappa, horizon
        # Fixed start transitions and fixed random variates across all checkpoints.
        rng = torch.Generator(device=data.device).manual_seed(seed + 3000)
        self.starts = data.val[
            torch.randperm(len(data.val), device=data.device, generator=rng)[:288]
        ]
        self.noise = (
            -torch.empty(horizon, len(self.starts), data.N, data.A, device=data.device)
            .exponential_(generator=rng)
            .log()
        )

    @torch.no_grad()
    def run(self, actor, starts, noise=None):
        d = self.d
        prev, valid = d.previous(starts)
        s, o, legal, last = d.s[starts], d.o[starts], d.legal[starts], d.prev_r[starts]
        remaining = torch.ones_like(last)
        returns = torch.zeros_like(last)
        wins = torch.zeros_like(last)
        trust = torch.zeros_like(last)
        batches, keep = [], []
        for t in range(self.horizon):
            a = sample(actor(o, legal), None if noise is None else noise[t])
            cur = Frame(s, o, a, last)
            sn, on, r, outcome, u = predict(self.models, prev, valid, cur)
            sn, on = sn.clamp(-1, 1), on.clamp(-1, 1)
            u = u / self.scale
            r = r.clamp_min(0)
            ln = legal_from_obs(on, d.A)
            if noise is None:
                done = torch.rand_like(r) > outcome[:, 0]
                basis = shaping_basis(
                    s, sn, done, u, d.N, d.A, mode=self.throttle, kappa=self.kappa
                )
                batches.append(Batch(s, o, legal, a, r, done, sn, on, ln, basis))
                keep.append(remaining.bool())
                remaining = remaining * (~done)
            else:
                returns += remaining * r
                wins += remaining * outcome[:, 2]
                trust += remaining * u
                remaining = remaining * outcome[:, 0]
            s, o, legal, last = sn, on, ln, r
            prev, valid = cur, torch.ones_like(valid)
        if noise is not None:
            return returns, wins, trust / self.horizon
        idx = torch.cat(keep).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), device=d.device)]
        return Batch(*(torch.cat(lst)[idx] for lst in zip(*batches)))

    def generate(self, actor, size):
        return self.run(actor, self.d.sample(size))

    def gate(self, actor):
        return self.run(actor, self.starts[:32], self.noise[:, :32])[0].cpu().numpy()

    def score(self, actor):
        _, wins, u = self.run(actor, self.starts[32:], self.noise[:, 32:])
        trusted = u <= 0.5
        return (wins * trusted).sum() / trusted.sum().clamp_min(1)
