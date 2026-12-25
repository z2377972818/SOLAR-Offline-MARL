"""Offline training only. Real SMAC evaluation is a separate process."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from .agent import Agent, Replay
from .data import Data
from .datasets import MAPPO_DATA, MAPPO_DIR
from .probe import Probe
from .runtime import Steps, log, save, setup
from .shaping import Plateau
from .simulate import Simulator
from .world import load_world


def train(args, data, models, scale, seed):
    setup(seed, args.device)
    folder = args.out / args.variant / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    config = json.loads(json.dumps(vars(args), default=str)) | dict(
        seed=seed, data_sha256=data.digest
    )
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    logs = folder / "train.jsonl"
    graph = not args.no_graph and args.device == "cuda"
    sim = None
    agent = Agent(
        data,
        graph,
        args.cql,
        args.entropy,
        args.bc,
        temperature=args.cql_temperature,
        policy_draws=args.policy_draws,
        negative_penalty=args.negative_penalty,
    )
    gate = Plateau(seed, mode=args.gate)
    mode = args.variant
    adapt = mode not in ("no_wm", "no_ars", "static")
    mask = torch.tensor(
        dict(c=[1, 0, 0], d=[0, 1, 0], e=[0, 0, 1]).get(mode, [1, 1, 1]),
        dtype=torch.float32,
        device=data.device,
    )
    weights = torch.zeros(3, device=data.device)
    w = 0.1 * mask
    rng = torch.Generator(device=data.device).manual_seed(seed + 101)
    if adapt:
        probe = Probe(agent, data, graph, args.fast)
    if models:
        sim = Simulator(data, models, scale, seed, args.throttle, args.kappa)
    replay = None
    train_step = Steps(
        lambda: agent.step(data, replay, weights, 256, args.simulated if sim else 0), graph
    )
    started = time.monotonic()
    active = False
    for step in range(0, args.steps, args.refresh):
        checkpoint = step % args.interval == 0
        record = {}
        if sim:
            if checkpoint:
                record = gate.update(sim.gate(agent.actor))
                active = record["active"]
            batch = sim.generate(agent.actor, args.rollouts)
            if replay is None:
                replay = Replay(batch)
            else:
                replay.fill(batch)
            if checkpoint:
                if active and adapt:
                    w, scores = probe.update(agent, sim, batch, w, mask, rng)
                    record["ars_scores"] = scores.tolist()
                weights.copy_(w if (adapt and active) or mode == "static" else w * 0.0)
                delta = batch.basis @ weights
                record.update(
                    weights=w.tolist(),
                    effective=weights.tolist(),
                    abs_shaping=delta.abs().mean().item(),
                    model_r=batch.r.mean().item(),
                )
        for current in range(step + 1, min(step + args.refresh, args.steps) + 1):
            losses = train_step()
            if current in (100, 1000):
                log(
                    logs,
                    step=current,
                    loss=losses.tolist(),
                    seconds=round(time.monotonic() - started, 2),
                )
        if checkpoint:
            log(logs, gate_at=step, **record)
        if current % args.interval == 0 or current == args.steps:
            log(
                logs,
                step=current,
                loss=losses.tolist(),
                **agent.diagnostics(data),
                seconds=round(time.monotonic() - started, 2),
            )
            if current in (args.interval, 50000, 100000, 250000, args.steps):
                save(
                    dict(
                        actor=agent.actor.state_dict(), dims=data.dims, step=current, config=config
                    ),
                    folder / f"actor_{current}.pt",
                )
    save(
        dict(q=agent.q.state_dict(), target=agent.target.state_dict(), weights=w),
        folder / "critic.pt",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(MAPPO_DATA), help="Offline dataset (default: %(default)s)")
    p.add_argument(
        "--world",
        type=Path,
        default=MAPPO_DIR / "world",
        help="Ensemble directory (default: %(default)s)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=MAPPO_DIR / "training",
        help="Run directory (default: %(default)s)",
    )
    p.add_argument(
        "--variant", default="solar", choices=["solar", "no_ars", "no_wm", "static", "c", "d", "e"]
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[6001])
    p.add_argument("--steps", type=int, default=500000)
    p.add_argument("--interval", type=int, default=10000)
    p.add_argument("--refresh", type=int, default=2000)
    p.add_argument("--rollouts", type=int, default=2048)
    p.add_argument("--simulated", type=int, default=64)
    p.add_argument("--fast", type=int, default=5000)
    p.add_argument("--throttle", choices=["exp", "hard", "random", "none"], default="exp")
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--gate", choices=["bootstrap", "0.01", "0.05"], default="bootstrap")
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--bc", type=float, default=0.0)
    p.add_argument("--policy-draws", type=int, choices=[2, 3, 4], default=4)
    p.add_argument("--negative-penalty", type=float, default=0.0)
    # Eq. 15 corresponds to 1.0. For a temperature sweep, try 1.0 to 1.74.
    p.add_argument(
        "--cql-temperature",
        type=float,
        default=1.0,
        help="CQL temperature (default: %(default)s). Suggested sweep: 1.0 to 1.74.",
    )
    p.add_argument("--cql", type=float, default=1.0)
    p.add_argument("--sparse", action="store_true")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--no-graph", action="store_true")
    args = p.parse_args()
    if min(args.steps, args.refresh, args.interval, args.rollouts, args.fast) < 1:
        p.error("Step counts and rollout counts must be positive")
    if args.interval % args.refresh or not 0 < args.simulated < 256:
        p.error("--interval must be divisible by --refresh and --simulated must be 1 to 255")
    if len(args.seeds) != len(set(args.seeds)):
        p.error("Please specify distinct training seeds")
    for seed in args.seeds:
        folder = args.out / args.variant / f"seed{seed}"
        if folder.exists():
            p.error(f"Choose a fresh output location. Already exists: {folder}")
    setup(args.seeds[0], args.device)
    data = Data(args.data, args.device, args.sparse)
    models, scale = [], None
    if args.variant != "no_wm":
        models, meta = load_world(args.world, args.device)
        assert meta["dims"] == data.dims and args.sparse == meta["config"]["sparse"]
        if "data_sha256" in meta:
            if meta["data_sha256"] != data.digest:
                p.error("The world models were pretrained on a different dataset. Check --world.")
        elif Path(args.data).name != Path(meta["config"]["data"]).name:
            p.error("The training data filename does not match the legacy world models.")
        scale = meta["scale"]
    for seed in args.seeds:
        if args.device == "cuda":
            torch.cuda.synchronize()
        train(args, data, models, scale, seed)
        gc.collect()


if __name__ == "__main__":
    main()
