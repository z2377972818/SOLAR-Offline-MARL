# Data and methods

This repository covers the Figure 3 Q-value analysis for SOLAR on SMAC v1, `5m_vs_6m Medium`. The [paper](https://openreview.net/pdf?id=aa0XMDcCQb) describes the experiment in Section 4.4. We use public [OG-MARL Core](https://huggingface.co/datasets/InstaDeepAI/og-marl/tree/27331779156da99d2c7b06d8427702928428ee6d/core/smac_v1) trajectories collected with QMIX. The paper describes MAPPO collection. Our exploratory configuration used CQL temperature 1.74 after earlier comparisons with the published plot. Differences in sampling and configuration limit comparisons to the original results.

## From predictions to a panel

The same 200 held-out transitions from 182 episodes are shared across 100 training seeds, 6001–6100. The runs share the offline data and pretrained world models. For each seed we evaluated the final critic at 500,000 training steps. Unseen legal joint actions were drawn with replacement, excluding actions already recorded for the same exact state. The same ten draws for each transition were used across seeds.

For seed s and transition i, the gap is

```text
gap[s,i] = q_in[s,i] − mean(q_ood_1[s,i], …, q_ood_10[s,i])
score[s] = mean of gap[s,i] over the 200 transitions
```

We calculate sample SD over the per-seed scores, with denominator n − 1. It measures variation across training seeds conditional on the same data and world models. The 20,000 rows do not represent 20,000 independent trials.

## How the groups were formed

All panels use the same 100 training runs. We ranked individual runs by the absolute distance of their unrounded mean Q gap from a specified value, breaking ties by ascending seed ID.

| Panel | Runs included | Ranking column in the [seed file](results/seed_ranking.csv) |
|---|---|---|
| 5 | Five closest to the published figure estimate of 13.68724755 | `rank_to_paper` ≤ 5 |
| 10 | Ten closest to 13.600 | `rank_to_13_600` ≤ 10 |
| 30 | Thirty closest to 13.600 | `rank_to_13_600` ≤ 30 |
| 100 | All runs | All rows |

The five-run target changed from 13.600 to the paper estimate after we saw the initial results. The original five had a mean gap of 13.652 with sample SD 0.025. The revised five have a mean gap of 13.675 with sample SD 0.034. Selecting on the outcome narrows the observed spread. Use all 100 runs to estimate training variability (13.523 ± 2.656).

The paper estimate is the mean of x minus y over 200 vector markers in the published right panel. Relative deviation is the absolute difference between each group mean and that estimate divided by the estimate, expressed as a percentage. Matching a mean does not establish agreement in the scatter distribution or policy win rates.

## Data dictionary

| File | Unit | Contents |
|---|---|---|
| [q_values.csv](data/q_values.csv) | One seed and transition | Seed ID, transition ID, episode index, timestep, logged Q, unseen-action mean, gap and all ten unseen-action Q values |
| [seed_ranking.csv](results/seed_ranking.csv) | One seed | Mean gap, both ranks and distances, and percentage below the diagonal |
| [coordinates.csv](results/coordinates.csv) | One transition in one panel | Group size, averaged x and y coordinates, their difference and per-coordinate sample SDs |
| [summary.csv](results/summary.csv) | One panel | Group mean, sample SD, range, median, deviations and two below-diagonal percentages |

The red dashed line denotes y = x. Plots use x limits −5.5 to 17 and y limits −33 to 13, so all markers are visible. The percentage below the line depends on the order of aggregation. For the full set, `mean_below_pct` is 99.14% over individual predictions. After averaging coordinates by transition, `below_after_averaging_pct` is 99.50% (199/200).

## Rebuild

Use Python 3.9 or newer. Run `python summarize.py` to rebuild the tables with the standard library. To regenerate the images and PDF, run `python -m pip install -r requirements.txt` and then `python plot.py`. The release covers recorded Q values, statistical summaries and plotting code. Training and environment evaluation are outside its scope.

[Back to the figures](README.md)
