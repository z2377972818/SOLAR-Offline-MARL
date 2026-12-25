import argparse
import json
import time
from pathlib import Path

import torch

from .data import Data
from .datasets import MAPPO_DATA, MAPPO_DIR
from .runtime import Steps, log, save, setup
from .world import World, evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(MAPPO_DATA), help="Offline dataset (default: %(default)s)")
    p.add_argument(
        "--out",
        type=Path,
        default=MAPPO_DIR / "world",
        help="Ensemble directory (default: %(default)s)",
    )
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--members", type=int, default=5)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--sparse", action="store_true")
    args = p.parse_args()
    if min(args.steps, args.batch) < 1 or args.members < 2:
        p.error("Set positive steps and batch size and use at least two ensemble members")
    if args.out.exists() and any(args.out.iterdir()):
        p.error(f"Choose an empty --out directory: {args.out}")
    setup(args.seed, args.device)
    graph = args.device == "cuda" and not args.no_graph
    data = Data(args.data, args.device, args.sparse)
    args.out.mkdir(parents=True, exist_ok=True)
    members = []
    for k in range(args.members):
        torch.manual_seed(args.seed + k)
        model = World(data.dims).to(args.device)
        path = args.out / f"member{k}.pt"
        opt = torch.optim.Adam(model.parameters(), lr=0.0003, capturable=graph, fused=graph)

        def step(opt=opt, model=model):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=args.device, dtype=torch.bfloat16, enabled=args.device == "cuda"
            ):
                v = model.loss(data, data.sample(args.batch))
                loss = v[0] + v[1] + 0.1 * v[2] + 0.1 * v[3]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            return v.detach()

        run = Steps(step, graph)
        start = time.monotonic()
        for i in range(1, args.steps + 1):
            v = run()
            if i in (1, 100, args.steps) or i % 1000 == 0:
                log(
                    args.out / "pretrain.jsonl",
                    member=k,
                    step=i,
                    losses=v.tolist(),
                    seconds=round(time.monotonic() - start, 2),
                )
        del run, opt, step
        save(model.state_dict(), path)
        members.append(model.eval().requires_grad_(False))
    result = evaluate(members, data)
    log(args.out / "pretrain.jsonl", **result)
    meta = dict(
        count=len(members),
        dims=data.dims,
        data_sha256=data.digest,
        config=vars(args) | dict(out=str(args.out)),
        **result,
    )
    save(meta, args.out / "ensemble.pt")
    (args.out / "ensemble.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
