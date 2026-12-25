"""Two-frame block-causal Transformer. Each time block sees all concurrent agents."""

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width))
        self.out = nn.Linear(width, width)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.ReLU(), nn.Linear(4 * width, width)
        )

    def forward(self, x, mask):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        return x + self.ffn(x)


class World(nn.Module):
    def __init__(self, dims, width=128, layers=4, heads=4):
        super().__init__()
        S, obs_dim, N, A = dims
        self.N, self.A, self.body = N, A, S - N * A
        self.agent = nn.Sequential(
            nn.Linear(obs_dim + A, width), nn.ReLU(), nn.Linear(width, width)
        )
        self.state = nn.Linear(S + 1, width)
        self.register_buffer("actions", torch.eye(A))
        self.position = nn.Parameter(0.02 * torch.randn(1, 2, N + 1, width))
        time = torch.arange(2).repeat_interleave(N + 1)
        self.register_buffer("mask", time[:, None] >= time[None, :])
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.obs_head = nn.Linear(width, obs_dim)
        self.shared = nn.Linear(width, self.body + 4)

    def forward(self, prev, valid, now):
        s, o, a, r = (torch.stack(pair, 1) for pair in zip(prev, now))
        # r is the PREVIOUS reward only. The current reward is a prediction target.
        g = self.state(torch.cat([s, r.unsqueeze(-1)], -1)).unsqueeze(2)
        agents = self.agent(torch.cat([o, self.actions[a]], -1))
        x = torch.cat([g, agents], 2) + self.position
        x = torch.cat([x[:, 0] * valid[:, None, None], x[:, 1]], 1)
        for block in self.blocks:
            x = block(x, self.mask)
        x = self.norm(x[:, -self.N - 1 :])
        h = self.shared(x[:, 0]).float()
        # SMAC's final state fields encode the known preceding joint action.
        state = torch.cat(
            [now.s[:, : self.body] + h[:, : self.body], self.actions[now.a].flatten(1)], -1
        )
        return state, now.o + self.obs_head(x[:, 1:]).float(), h[:, -4], h[:, -3:]

    def loss(self, data, i):
        s, o, r, logits = self(*data.previous(i), data.frame(i))
        j = data.next(i)
        alive = (~data.done[i]).float()
        state = ((s - data.s[j]).square().mean(-1) * alive).mean()
        obs = ((o - data.o[j]).square().mean(-1).sum(-1) * alive).mean()
        reward = (r - data.r[i]).square().mean()
        # No next observation was logged at terminals. Train a separate outcome head.
        outcome = F.cross_entropy(logits, data.done[i].long() + data.win[i].long())
        return torch.stack([state, obs, reward, outcome])


@torch.no_grad()
def predict(models, previous, valid, now):
    """Eq. 38 in a shared coordinate system (the predicted physical state)."""
    with torch.autocast(device_type=now.s.device.type, dtype=torch.bfloat16, enabled=now.s.is_cuda):
        out = [m(previous, valid, now) for m in models]
    states, observations, rewards, logits = map(torch.stack, zip(*out))
    mean = states.mean(0)
    u = (states - mean).square().sum(-1).mean(0)
    return mean, observations.mean(0), rewards.mean(0), logits.softmax(-1).mean(0), u


def spearman(x, y):
    def ranks(v):
        _, inv, counts = torch.unique(
            v.double(), sorted=True, return_counts=True, return_inverse=True
        )
        return (counts.cumsum(0).double() - 0.5 * counts)[inv]

    return torch.corrcoef(torch.stack([ranks(x), ranks(y)]))[0, 1].item()


@torch.no_grad()
def evaluate(models, data):
    def metrics(i):
        s, o, r, prob, u = predict(models, *data.previous(i), data.frame(i))
        j = data.next(i)
        return torch.stack(
            [
                u,
                (s - data.s[j]).square().sum(-1),
                (o - data.o[j]).square().mean((1, 2)),
                (r - data.r[i]).square(),
                (prob[:, 2] - data.win[i].float()).square(),
                data.done[i].float(),
            ],
            1,
        )

    def gather(idx):
        return torch.cat([metrics(i) for i in idx.split(512)]).cpu()

    val = gather(data.val)
    scale = val[val[:, 5] == 0, 0].quantile(0.95).item()
    held = gather(data.test)
    u, err, obs, rew, win, _ = held[held[:, 5] == 0].T
    return dict(
        scale=max(1.0e-8, scale),
        spearman=spearman(u, err),
        n=len(err),
        state_mse=err.mean().item() / data.dims[0],
        obs_mse=obs.mean().item(),
        reward_rmse=held[:, 3].mean().sqrt().item(),
        win_brier=held[:, 4].mean().item(),
    )


def load_world(folder, device):
    meta = torch.load(folder / "ensemble.pt", map_location="cpu", weights_only=True)
    worlds = []
    for k in range(meta["count"]):
        net = World(meta["dims"]).to(device)
        net.load_state_dict(
            torch.load(folder / f"member{k}.pt", map_location=device, weights_only=True)
        )
        worlds.append(net.eval().requires_grad_(False))
    return worlds, meta
