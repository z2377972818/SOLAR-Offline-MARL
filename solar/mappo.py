"""CPU MAPPO behavior policy training and fixed-policy SMAC collection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .agent import Actor, mlp
from .datasets import MAP, MAPPO_DIR, sha
from .mappo_data import DIMS, FIELDS, LIMIT, validate
from .runtime import log, save

POLICY = "solar-smac-mappo-v1"


@torch.no_grad()
def episode(env, actor):
    """Record the state, observations and legal mask *before* each action."""
    obs, state = env.reset()
    rows = []
    for _ in range(LIMIT):
        obs = np.array(obs, dtype=np.float32)
        state = np.array(state, dtype=np.float32)
        legal = np.asarray(env.get_avail_actions(), dtype=bool)
        logits = actor(torch.from_numpy(obs)[None], torch.from_numpy(legal)[None])[0]
        actions = Categorical(logits=logits).sample().numpy()
        reward, done, info = env.step(actions.tolist())
        if "battle_won" not in info:
            raise RuntimeError("SMAC did not return a valid transition")
        rows.append(
            (
                state,
                obs,
                actions,
                legal,
                reward,
                done,
                info["battle_won"],
                info.get("episode_limit", False),
            )
        )
        if done:
            data = {
                k: np.asarray(values, dtype=dtype)
                for (k, (_, dtype)), values in zip(FIELDS.items(), zip(*rows), strict=True)
            }
            validate(data)
            return data
        obs, state = env.get_obs(), env.get_state()
    raise RuntimeError("SMAC did not terminate at the episode limit")


def advantages(reward, done, value, gamma=0.99, lam=0.95):
    """Finite-horizon GAE. A win, loss or time limit ends the return."""
    result = torch.empty_like(reward)
    last = following = 0.0
    for t in reversed(range(len(reward))):
        if done[t]:
            last = following = 0.0
        delta = reward[t] + gamma * following - value[t]
        result[t] = last = delta + gamma * lam * last
        following = value[t]
    return result


def update(actor, critic, optimizer, batch, epochs=10):
    """Shared decentralized policy, centralized team value and per-agent PPO ratios."""
    states, obs, mask, actions, rewards, done = (
        torch.from_numpy(batch[key]) for key in ("s", "o", "legal", "a", "r", "done")
    )
    with torch.no_grad():
        # All episodes in the batch were sampled with this exact policy.
        old_logp = Categorical(logits=actor(obs, mask)).log_prob(actions)
        values = critic(states).squeeze(-1)
        adv = advantages(rewards, done, values)
        returns = values + adv
        adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
    active = mask.sum(-1) > 1
    for _ in range(epochs):
        for i in torch.randperm(len(states)).split(256):
            dist = Categorical(logits=actor(obs[i], mask[i]))
            ratio = (dist.log_prob(actions[i]) - old_logp[i]).exp()
            gain = torch.minimum(ratio * adv[i, None], ratio.clamp(0.8, 1.2) * adv[i, None])
            # Dead agents have only a forced no-op. They carry no policy gradient.
            valid = active[i]
            policy_loss = -((gain + 0.01 * dist.entropy()) * valid).sum() / valid.sum().clamp_min(1)
            value_loss = (critic(states[i]).squeeze(-1) - returns[i]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            (policy_loss + 0.5 * value_loss).backward()
            for model in (actor, critic):
                nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()


def join(episodes):
    return {key: np.concatenate([ep[key] for ep in episodes]) for key in FIELDS}


def train(env, args):
    actor, critic = Actor(DIMS), mlp(DIMS[0], 1)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=3e-4, eps=1e-5)
    steps = 0
    save_at = args.save_every
    while steps < args.steps:
        batch = join([episode(env, actor) for _ in range(args.batch_episodes)])
        steps += len(batch["r"])
        update(actor, critic, optimizer, batch)
        log(
            args.out / "train.jsonl",
            steps=steps,
            wins=int(batch["win"].sum()),
            episodes=args.batch_episodes,
            mean_return=float(batch["r"].sum() / args.batch_episodes),
        )
        if steps >= save_at or steps >= args.steps:
            name = "actor.pt" if steps >= args.steps else f"actor_{steps}.pt"
            save(
                dict(format=POLICY, map=MAP, seed=args.seed, steps=steps, actor=actor.state_dict()),
                args.out / name,
            )
            save_at = (steps // args.save_every + 1) * args.save_every


def collect(env, args):
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if source.get("format") != POLICY or source.get("map") != MAP:
        raise ValueError("Expected a checkpoint from solar.mappo train on 5m_vs_6m")
    actor = Actor(DIMS).eval()
    actor.load_state_dict(source["actor"])
    parts, pending = [], []
    steps = wins = count = buffered = 0
    while steps < args.steps:
        ep = episode(env, actor)
        pending.append(ep)
        steps += len(ep["r"])
        buffered += len(ep["r"])
        wins += int(ep["win"][-1])
        count += 1
        if buffered >= 4096 or steps >= args.steps:
            path = args.out / f"part-{len(parts):04d}.npz"
            np.savez_compressed(path, **join(pending))
            parts.append(dict(file=path.name, steps=buffered, sha256=sha(path)))
            pending.clear()
            buffered = 0
            print(f"{steps} transitions, {count} episodes, {wins} wins", flush=True)
    manifest = dict(
        algorithm="MAPPO",
        map=MAP,
        difficulty="7",
        step_mul=8,
        policy_sha256=sha(args.checkpoint),
        policy_seed=source["seed"],
        policy_steps=source["steps"],
        collection_seed=args.seed,
        steps=steps,
        episodes=count,
        wins=wins,
        shards=parts,
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--batch-episodes", type=int, default=16)
    fit.add_argument("--save-every", type=int, default=50_000)
    record = commands.add_parser("collect")
    record.add_argument(
        "--checkpoint",
        type=Path,
        default=MAPPO_DIR / "behavior/actor.pt",
        help="Frozen MAPPO actor (default: %(default)s)",
    )
    for command, seed, folder in ((fit, 101, "behavior"), (record, 202, "raw")):
        command.add_argument("--steps", type=int, required=True)
        command.add_argument("--seed", type=int, default=seed)
        command.add_argument(
            "--out",
            default=MAPPO_DIR / folder,
            type=Path,
            help="New output directory (default: %(default)s)",
        )
    args = parser.parse_args()
    if min(args.steps, getattr(args, "batch_episodes", 1), getattr(args, "save_every", 1)) < 1:
        parser.error("Step counts and batch sizes must be positive")
    from smac.env import StarCraft2Env

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    env = StarCraft2Env(
        map_name=MAP, difficulty="7", step_mul=8, seed=args.seed, continuing_episode=True
    )
    try:
        info = env.get_env_info()
        if tuple(
            info[k] for k in ("state_shape", "obs_shape", "n_agents", "n_actions", "episode_limit")
        ) != (*DIMS, LIMIT):
            raise ValueError("Incompatible SMAC map or feature dimensions")
        (train if args.command == "train" else collect)(env, args)
    finally:
        env.close()


if __name__ == "__main__":
    main()
