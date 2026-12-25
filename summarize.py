"""Recompute every plotted quantity from the released Q estimates with Python 3.9+."""

import csv
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "q_values.csv"
OUT = ROOT / "results"
PANEL_SIZES = (3, 10, 30, 100)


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


def seed_groups(seed_ids, *, fresh=False):
    """Fix membership from numeric IDs alone, independent of measurements and file order."""
    seeds = sorted(seed_ids)
    if fresh:
        return [seeds]
    return [seeds[:n] for n in PANEL_SIZES]


def seed_stats(runs):
    rows = {}
    for seed in sorted(runs):
        pairs = runs[seed].values()
        rows[seed] = dict(
            seed=seed,
            mean_gap=st.mean(x - y for x, y in pairs),
            below_pct=100 * sum(x > y for x, y in pairs) / len(pairs),
        )
    return rows


def aggregate(runs, keys, seeds, stats_by_seed):
    n = len(seeds)
    gaps = [stats_by_seed[s]["mean_gap"] for s in seeds]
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
        group="all runs" if n == len(runs) else "first seeds",
        first_seed=seeds[0],
        last_seed=seeds[-1],
        gap=g,
        sample_sd=st.stdev(gaps) if n > 1 else None,
        min_gap=min(gaps),
        max_gap=max(gaps),
        median_gap=st.median(gaps),
        mean_below_pct=st.mean(stats_by_seed[s]["below_pct"] for s in seeds),
        below_after_averaging_pct=100 * sum(r["gap"] > 0 for r in coords) / len(coords),
    )
    return stats, coords


def build(path=DATA, out=OUT, *, fresh=False):
    runs, keys = load(path, fresh=fresh)
    panels = seed_groups(runs.keys(), fresh=fresh)
    stats_by_seed = seed_stats(runs)
    groups = [aggregate(runs, keys, seeds, stats_by_seed) for seeds in panels]
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "seed_stats.csv", list(stats_by_seed.values()))
    write_csv(out / "summary.csv", [s for s, _ in groups])
    write_csv(out / "coordinates.csv", [p for _, points in groups for p in points])
    for s, _ in groups:
        sd = "n/a" if s["sample_sd"] is None else f"{s['sample_sd']:.6f}"
        print(f"{s['group']:10s} n={s['n']:3d}  gap={s['gap']:.6f}  SD={sd}")
    return groups


if __name__ == "__main__":
    build()
