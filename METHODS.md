# Q values for logged and unseen joint actions

[Project](README.md) · [Training](TRAINING.md) · [PDF](figures/figure3.pdf) · [Per-seed predictions](data/q_values.csv) · [Summary](results/summary.csv)

In Section 4.4 of the [SOLAR paper](https://proceedings.mlr.press/v306/zhang26ap.html), the right panel of Figure 3 asks how the critic values joint actions absent from the dataset. This experiment repeats that comparison on SMAC v1, `5m_vs_6m Medium`.

## Evaluate on CPU

```bash
python -m pip install -r requirements.txt
python reproduce.py
python -m unittest discover -s tests -v
```

[reproduce.py](reproduce.py) runs the [critic forward pass](solar/figure3.py) on the included inputs, writes 220,000 predictions to `outputs/figure3/q_values.csv`, and builds the figures and tables from that new file. The [tests](tests/test_figure3.py) separately check every prediction and all 800 plotted coordinates against the archived results. The CPU workflow requires NumPy and Matplotlib. When PyTorch is installed, an additional test checks the NumPy evaluation against the training network.

## Results

Each dot represents one held-out transition. The horizontal axis shows the Q value of the logged joint action. The vertical axis shows the average Q value of ten sampled unseen joint actions. Below the red line, the logged action scores higher than that average. An individual unseen action can still score higher than the logged action.

Across **all 100 runs**, the mean gap was **13.523 ± 2.656** (sample SD across seeds). The corresponding estimate from the published figure is **13.687**. The relative difference between means is **1.20%**.

The first three groups are nested subsets of the same 100 runs, selected by the measured gap. Use the full group to assess training variability.

| 3 runs | 10 runs | 30 runs | 100 runs |
| :---: | :---: | :---: | :---: |
| ![3 runs](figures/runs_3.png) | ![10 runs](figures/runs_10.png) | ![30 runs](figures/runs_30.png) | ![100 runs](figures/runs_100.png) |
| 13.638 ± 0.020 | 13.588 ± 0.104 | 13.593 ± 0.222 | 13.523 ± 2.656 |

## Comparison with the paper

[![The published SOLAR panel and the full reproduction shown with shared axes](figures/figure3_comparison.png)](figures/figure3_comparison.pdf)

| Source | Mean logged Q | Mean unseen Q | Mean gap | Points below y = x |
|---|---:|---:|---:|---:|
| [Published SOLAR panel](reference/figure3_paper.csv) | 12.493 | −1.194 | 13.687 | 199/200 |
| [All 100 runs](results/coordinates.csv) | 8.320 | −5.203 | 13.523 | 199/200 |

The left panel replots the 200 vector marker centers in the right-hand panel on page 6 of the [paper PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ap/zhang26ap.pdf#page=6). The marker order is a drawing order, with no known correspondence to the held-out transitions on the right. The two panels use common limits that include every point. Both mean Q values are lower in the reproduction, so their difference is close even though the distributions differ.

The plotting code reads `reference/figure3_paper.csv` solely to show the reference panel and check its mean. The reproduction comes from the evaluated critics. Running `python reproduce.py` also writes the [comparison PDF](figures/figure3_comparison.pdf) to `outputs/figure3/figure3_comparison.pdf`.

All 100 runs used [OG-MARL Core](https://huggingface.co/datasets/InstaDeepAI/og-marl/tree/27331779156da99d2c7b06d8427702928428ee6d/core/smac_v1) trajectories whose [collection policy for `5m_vs_6m`](https://instadeepai.github.io/og-marl/dataset_cards/og_marl/#:~:text=5m_vs_6m) differs from the MAPPO policy described in Appendix B.

We used a CQL temperature of 1.74 after exploratory comparisons with the published plot. Equation 15 has the form obtained by setting the temperature to 1 in our implementation. The paper does not explicitly report a temperature. See the [training settings](TRAINING.md) or [collect new MAPPO trajectories](MAPPO.md). Agreement in the mean does not imply identical scatter plots or policy win rates.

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
| 3 | Three closest to 13.600 (seeds 6023, 6085, 6060) | `rank_to_13_600` ≤ 3 |
| 10 | Ten closest to 13.600 | `rank_to_13_600` ≤ 10 |
| 30 | Thirty closest to 13.600 | `rank_to_13_600` ≤ 30 |
| 100 | All runs | All rows |

The ranking target of 13.600 is a display choice. The three subsets were formed after evaluating the 100 seeds. Selecting on the outcome narrows the observed spread. The three-run mean is 13.638 with a sample SD of 0.020. For comparison, the first three consecutive seeds (6001–6003) have a mean of 13.555 and sample SD of 0.866.

The paper estimate is the mean of x minus y over 200 vector markers in the published right panel. Relative deviation is the absolute difference between each group mean and that estimate divided by the estimate, expressed as a percentage. The paper does not report a seed-level uncertainty for that estimate.

## Data dictionary

| File | Unit | Contents |
|---|---|---|
| [panel.npz](data/panel.npz) | One transition | Global state, legal action masks, logged action, sampled actions and transition identifiers |
| [critics.npz](data/critics.npz) | One set of network weights per seed | The three linear layers of each online Q network. No actor or target network is needed for inference |
| [q_values.csv](data/q_values.csv) | One seed and transition | Seed ID, transition ID, episode index, timestep, logged Q, unseen-action mean, gap and all ten unseen-action Q values |
| [seed_ranking.csv](results/seed_ranking.csv) | One seed | Mean gap, both ranks and distances, and percentage below the diagonal |
| [coordinates.csv](results/coordinates.csv) | One transition in one panel | Group size, averaged x and y coordinates, their difference and per-coordinate sample SDs |
| [summary.csv](results/summary.csv) | One panel | Group mean, sample SD, range, median, deviations and two below-diagonal percentages |

The red dashed line denotes y = x. The four strips have a 574 × 132 aspect ratio with common x limits of −3.75 to 16.5 and y limits of −26 to 12. All 200 markers fit in every panel. The percentage below the line depends on the order of aggregation. For the full set, `mean_below_pct` is 99.14% over individual predictions. After averaging coordinates by transition, `below_after_averaging_pct` is 99.50% (199/200).

## Files and provenance

- `data/critics.npz` preserves the float32 weights and biases from the final online networks. Rows follow the `seeds` array. The critic takes 98 state features and five 12-way one-hot actions, followed by two 256-unit ReLU layers and a scalar output. Evaluation uses float64 arithmetic. Small floating-point differences can occur across platforms.
- `data/panel.npz` is a subset adapted from [OG-MARL Core](https://huggingface.co/datasets/InstaDeepAI/og-marl/blob/27331779156da99d2c7b06d8427702928428ee6d/README.md) by Formanek et al., distributed under the [Apache License 2.0](data/OG-MARL-LICENSE.txt). We selected the transitions, retained states, joint actions and masks, and added identifiers and sampled actions. See [Putting Data at the Centre of Offline Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2409.12001).
- [summarize.py](summarize.py) and [plot.py](plot.py) can also rebuild the archived files directly from the checked-in CSV. To verify file integrity, run `sha256sum -c SHA256SUMS` before replacing any files.

[Back to SOLAR](README.md)
