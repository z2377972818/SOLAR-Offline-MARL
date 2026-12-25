"""Decentralized shared actor and centralized nonlinear joint CQL critic."""

import copy
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


def mlp(d, out):
    return nn.Sequential(
        nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, out)
    )


class Actor(nn.Module):
    def __init__(self, dims):
        super().__init__()
        _, obs_dim, n, a = dims
        self.net = mlp(obs_dim + n, a)
        self.register_buffer("identity", torch.eye(n))

    def forward(self, o, mask):
        x = torch.cat([o, self.identity.expand(len(o), -1, -1)], dim=-1)
        return self.net(x).masked_fill(~mask, -1.0e9)


class Critic(nn.Module):
    def __init__(self, dims):
        super().__init__()
        s, _, n, a = dims
        self.net = mlp(s + n * a, 1)
        self.register_buffer("onehot", torch.eye(a))

    def forward(self, s, a):
        x = self.onehot[a].flatten(-2)
        if a.ndim == 3:
            s = s[:, None, :].expand(-1, a.size(1), -1)
        return self.net(torch.cat([s, x], -1)).squeeze(-1)


def sample(logits, noise=None):
    if noise is None:
        noise = -torch.empty_like(logits).exponential_().log()
    return (logits + noise).argmax(-1)


class Batch(NamedTuple):
    s: torch.Tensor
    o: torch.Tensor
    legal: torch.Tensor
    a: torch.Tensor
    r: torch.Tensor
    done: torch.Tensor
    sn: torch.Tensor
    on: torch.Tensor
    ln: torch.Tensor
    basis: torch.Tensor


def real(data, size):
    i = data.sample(size)
    j = data.next(i)
    return Batch(
        data.s[i],
        data.o[i],
        data.legal[i],
        data.a[i],
        data.r[i],
        data.done[i],
        data.s[j],
        data.o[j],
        data.legal[j],
        data.s.new_zeros((size, 3)),
    )


class Replay:
    """Fixed-address buffer for CUDA graph replay. Refresh with the current policy."""

    def __init__(self, tensors):
        self.tensors = tensors
        self.capacity = len(tensors.s)
        self.length = torch.tensor(self.capacity, device=tensors.s.device)

    def fill(self, tensors):
        count = min(len(tensors.s), self.capacity)
        if count == 0:
            raise ValueError("empty model buffer")
        for dst, src in zip(self.tensors, tensors):
            dst[:count].copy_(src[:count])
        self.length.fill_(count)

    def sample(self, size):
        i = (torch.rand(size, device=self.length.device) * self.length).long()
        return Batch(*(x[i] for x in self.tensors))


def cql_penalty(candidate_values, observed_value, temperature=1.0):
    """Temperature applies only to log-mean-exp in training. Units remain Q."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("CQL temperature must be finite and positive")
    log_count = math.log(candidate_values.shape[-1])
    if temperature == 1.0:
        return (candidate_values.logsumexp(-1) - log_count - observed_value).mean()
    lme = (candidate_values / temperature).logsumexp(-1) - log_count
    return (temperature * lme - observed_value).mean()


def negative_cost(proposed_q, policy_draws):
    # Only the uniform part of the proposal. Leave recorded / policy values untouched.
    uniform_q = proposed_q[:, 1 + policy_draws :]
    return uniform_q.clamp_max(0.0).square().mean()


class Agent:
    def __init__(
        self,
        data,
        graph,
        alpha=1.0,
        entropy=0.01,
        bc=0.0,
        lr=3e-4,
        temperature=1.0,
        policy_draws=4,
        negative_penalty=0.0,
    ):
        if (
            policy_draws not in (2, 3, 4)
            or not math.isfinite(negative_penalty)
            or negative_penalty < 0
        ):
            raise ValueError("invalid proposal count or regularization coefficient")
        self.policy_draws = policy_draws
        self.negative_penalty = negative_penalty
        self.temperature = temperature
        self.actor = Actor(data.dims).to(data.device)
        self.q = Critic(data.dims).to(data.device)
        self.target = copy.deepcopy(self.q).requires_grad_(False)
        self.n, self.a = data.N, data.A
        self.device = data.device
        self.params = list(self.q.parameters()) + list(self.actor.parameters())
        self.opt = torch.optim.Adam(self.params, lr=lr, capturable=graph, fused=graph)
        self.alpha, self.entropy, self.bc = alpha, entropy, bc
        self.ids = torch.arange(self.n, device=data.device)
        self.choices = torch.arange(self.a, device=data.device)

    def objective(self, b, nr, weights):
        # Real basis vectors are always zero. Terminal transitions do not bootstrap.
        with torch.no_grad():
            next_a = sample(self.actor(b.on, b.ln))
            y = b.r + b.basis @ weights + 0.99 * (~b.done) * self.target(b.sn, next_a)
        logits = self.actor(b.o, b.legal)
        with torch.no_grad():
            # One recorded joint action, K policy draws and 9-K uniform draws.
            pi = sample(logits[:nr, None].expand(-1, self.policy_draws, -1, -1))
            uni = torch.rand((nr, 9 - self.policy_draws, self.n, self.a), device=self.device)
            uni = uni.masked_fill(~b.legal[:nr, None], -1).argmax(-1)
            proposal = torch.cat([b.a[:nr, None], pi, uni], 1)
        q = self.q(b.s, b.a)
        td = (q - y).square().mean()
        proposed_q = self.q(b.s[:nr], proposal)
        cql = cql_penalty(proposed_q, q[:nr], self.temperature)
        if self.negative_penalty:
            cql = cql + self.negative_penalty * negative_cost(proposed_q, self.policy_draws)
        # Conditional expectation over one uniformly sampled agent's complete action
        # set, holding peers at a joint policy sample. A stochastic CTDE gradient.
        with torch.no_grad():
            idx = torch.randint(self.n, (len(b.s),), device=self.device)
            replace = idx[:, None] == self.ids
            joint = torch.where(
                replace[:, None, :], self.choices[None, :, None], sample(logits)[:, None, :]
            )
            values = self.q(b.s, joint)
        local = (logits * replace[:, :, None]).sum(1)
        logp = local.log_softmax(-1)
        probs = logp.exp()
        advantage = values - (values * probs.detach()).sum(-1, keepdim=True)
        actor = -(probs * (advantage - self.entropy * logp)).sum(-1).mean()
        if self.bc:
            actor = actor + self.bc * F.cross_entropy(logits[:nr].flatten(0, 1), b.a[:nr].flatten())
        return td, cql, actor

    def step(self, data, replay, weights, batch=256, simulated=64):
        nr = batch - simulated
        b = real(data, nr)
        if simulated:
            b = Batch(*(torch.cat([x, y]) for x, y in zip(b, replay.sample(simulated))))
        self.opt.zero_grad(set_to_none=True)
        td, cql, actor = self.objective(b, nr, weights)
        (td + self.alpha * cql + actor).backward()
        nn.utils.clip_grad_norm_(self.params, 10.0)
        self.opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.q.parameters()), 0.005)
        return torch.stack([td.detach(), cql.detach(), actor.detach()])

    @torch.no_grad()
    def diagnostics(self, data):
        i = data.test[:4096]
        logits = self.actor(data.o[i], data.legal[i])
        a = data.a[i]
        valid = a != 0
        correct = (logits.argmax(-1) == a)[valid].float().mean()
        uniform = torch.rand((len(i), 10, self.n, self.a), device=self.device)
        random_a = uniform.masked_fill(~data.legal[i, None], -1).argmax(-1)
        gap = self.q(data.s[i], a) - self.q(data.s[i], random_a).mean(-1)
        return dict(
            action_acc=correct.item(),
            q_gap=gap.mean().item(),
            gap_positive=(gap > 0).float().mean().item(),
        )
