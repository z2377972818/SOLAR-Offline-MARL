"""Recompute every plotted quantity from the released Q estimates with Python 3.9+."""

import csv
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "q_values.csv"
OUT = ROOT / "results"
TARGET = 13.600
# Mean of x-y for the 200 vector markers in the published right panel.
REFERENCE = 13.687247548800606
GROUPS = {5: REFERENCE, 10: TARGET, 30: TARGET, 100: None}


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def load(path=DATA, *, fresh=False):
    runs = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(int(row[name]) for name in ("transition", "episode", "timestep"))
            state_map = runs.setdefault(int(row["seed"]), {})
            if key in state_map:
                raise ValueError(f"Duplicate record at {key}")
            x = float(row["q_in"])
            ood = [float(row[f"q_ood_{i}"]) for i in range(1, 11)]
            if not all(math.isfinite(v) for v in [x, *ood]):
                raise ValueError(f"Non-finite estimate at {key}")
            y = st.mean(ood)
            if not (
                math.isclose(y, float(row["q_ood_mean"]), abs_tol=1e-9)
                and math.isclose(x - y, float(row["gap"]), abs_tol=1e-9)
            ):
                raise ValueError(f"Recorded average or difference is inconsistent at {key}")
            state_map[key] = (x, y)
    if not runs:
        raise ValueError("No measured predictions")
    if not fresh and sorted(runs) != list(range(6001, 6101)):
        raise ValueError("Expected all 100 seeds from 6001 to 6100")
    keys = sorted(runs[min(runs)])
    if len(keys) != 200 or len({k[0] for k in keys}) != 200:
        raise ValueError("Expected 200 distinct transition IDs")
    if any(sorted(panel) != keys for panel in runs.values()):
        raise ValueError("The transitions differ across seeds")
    return runs, keys


def rank_runs(runs):
    gaps = {seed: st.mean(x - y for x, y in panel.values()) for seed, panel in runs.items()}

    def ranks(target):
        order = sorted(gaps, key=lambda s: (abs(gaps[s] - target), s))
        return {s: i for i, s in enumerate(order, 1)}

    by_target, by_paper = ranks(TARGET), ranks(REFERENCE)
    rows = []
    for seed in sorted(gaps):
        gap = gaps[seed]
        n = len(runs[seed])
        rows.append(
            dict(
                seed=seed,
                mean_gap=gap,
                rank_to_13_600=by_target[seed],
                rank_to_paper=by_paper[seed],
                distance_to_13_600=abs(gap - TARGET),
                distance_to_paper=abs(gap - REFERENCE),
                below_pct=100 * sum(x > y for x, y in runs[seed].values()) / n,
            )
        )
    return rows


def aggregate(runs, keys, summary_rows, target):
    n = len(summary_rows)
    seeds = [r["seed"] for r in summary_rows]
    gaps = [r["mean_gap"] for r in summary_rows]
    g = st.mean(gaps)
    coords = []
    for key in keys:
        xs, ys = zip(*(runs[s][key] for s in seeds))
        x, y = st.mean(xs), st.mean(ys)
        coords.append(
            dict(
                n=n,
                transition=key[0],
                episode=key[1],
                timestep=key[2],
                q_in=x,
                q_ood_mean=y,
                gap=x - y,
                sd_in=st.stdev(xs) if n > 1 else None,
                sd_ood=st.stdev(ys) if n > 1 else None,
            )
        )
    if not math.isclose(st.mean(r["gap"] for r in coords), g, abs_tol=1e-9):
        raise ValueError("Mean gap cannot be recovered from plotted points")
    stats = dict(
        n=n,
        group="all runs" if target is None else "nearest of 100",
        selection_target=target,
        gap=g,
        sample_sd=st.stdev(gaps) if n > 1 else None,
        min_gap=min(gaps),
        max_gap=max(gaps),
        median_gap=st.median(gaps),
        abs_error_vs_paper=abs(g - REFERENCE),
        relative_error_vs_paper_pct=100 * abs(g - REFERENCE) / abs(REFERENCE),
        mean_below_pct=st.mean(r["below_pct"] for r in summary_rows),
        below_after_averaging_pct=100 * sum(r["gap"] > 0 for r in coords) / len(coords),
    )
    return stats, coords


def build(path=DATA, out=OUT, *, fresh=False):
    runs, keys = load(path, fresh=fresh)
    ranking = rank_runs(runs)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "seed_ranking.csv", ranking)
    groups = []
    panels = {len(runs): None} if fresh else GROUPS
    for n, target in panels.items():
        if target is None:
            chosen = ranking
        else:
            chosen = sorted(ranking, key=lambda r: (abs(r["mean_gap"] - target), r["seed"]))[:n]
        groups.append(aggregate(runs, keys, chosen, target))
    write_csv(out / "summary.csv", [s for s, _ in groups])
    write_csv(out / "coordinates.csv", [p for _, points in groups for p in points])
    for s, _ in groups:
        sd = "n/a" if s["sample_sd"] is None else f"{s['sample_sd']:.6f}"
        print(f"{s['group']:10s} n={s['n']:3d}  gap={s['gap']:.6f}  SD={sd}")
    return groups


if __name__ == "__main__":
    build()
