"""Run SOLAR Figure 3 from model parameters and held-out transitions on CPU."""

import argparse
import os
from pathlib import Path


def main():
    # Avoid using a large thread pool for small matrix products on shared machines.
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "2")

    from plot import render
    from solar.datasets import MAPPO_DIR, MAPPO_PANEL, check_panel
    from solar.figure3 import critics, evaluate, trained_critics
    from summarize import ROOT, build

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, help="Held-out panel matching the selected critics")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--critics", type=Path, default=ROOT / "data/critics.npz")
    source.add_argument(
        "--trained",
        type=Path,
        nargs="?",
        const=MAPPO_DIR / "training/solar",
        help="Evaluate new critics (default folder: local/mappo/training/solar)",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    fresh = args.trained is not None
    panel = args.panel or (MAPPO_PANEL if fresh else ROOT / "data/panel.npz")
    if fresh:
        check_panel(args.trained, panel)
    out = args.out or ROOT / "outputs" / ("retrained" if fresh else "figure3")
    if out.resolve() in {
        ROOT.resolve(),
        (ROOT / "data").resolve(),
        (ROOT / "figures").resolve(),
        (ROOT / "results").resolve(),
    }:
        parser.error("Choose a separate output folder to keep reference files intact.")
    path = out / "q_values.csv"
    models = trained_critics(args.trained) if fresh else critics(args.critics)
    evaluate(panel, models, path)
    groups = build(path, out / "results", fresh=fresh)
    render(groups, out, fresh=fresh)
    print("Figure saved to", out / "figure3.pdf")


if __name__ == "__main__":
    main()
