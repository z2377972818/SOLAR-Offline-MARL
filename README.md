<div align="center">

# SOLAR for Offline MARL

### Plateau-Triggered Potential Shaping under World-Model Uncertainty

[![Paper at PMLR](assets/pmlr.svg)](https://proceedings.mlr.press/v306/zhang26ap.html)
[![ICML 2026 poster](assets/icml.svg)](https://icml.cc/virtual/2026/poster/63046)
[![Paper PDF](assets/pdf.svg)](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ap/zhang26ap.pdf)
[![Python 3.11+](assets/python.svg)](requirements.txt)

[Overview](#overview) · [Quick start](#quick-start) · [Training](TRAINING.md) · [Figure 3](#figure-3) · [Citation](#citation)

</div>

<p align="center"><img src="assets/solar.png" width="100%" alt="SOLAR framework with a multi-agent Transformer world model, policy rollouts and adaptive reward shaping."></p>
<p align="center"><sub>Figure 2 from <a href="https://proceedings.mlr.press/v306/zhang26ap.html">the ICML 2026 paper</a>. The world model simulates how agents interact and provides feedback for reward shaping.</sub></p>

## Overview

**When should an offline multi-agent learner change its reward signal?** SOLAR uses a learned world model to check whether the team is still improving. When progress stalls, it adds a potential-based reward to simulated transitions. The less the models agree on the next state, the weaker this signal becomes.

| Stage | How it works | Code |
|---|---|---|
| **Simulate** | Learn team dynamics from offline trajectories and roll out the current policy. | [World model](solar/world.py) · [Rollouts](solar/simulate.py) |
| **Evaluate** | Compare the policy with recent checkpoints using a paired bootstrap test. | [Plateau detection](solar/shaping.py) |
| **Shape** | Adapt the potential and scale its contribution by model uncertainty. | [Adaptation](solar/probe.py) · [Shaping](solar/shaping.py) |
| **Learn** | Train decentralized actors and a conservative joint critic on real and simulated transitions. | [Agent](solar/agent.py) · [Training loop](solar/train.py) |

The paper studies win rates, learning dynamics, value estimation and component ablations on SMAC. This release includes the training and evaluation pipeline for the **Figure 3 Q-value experiment** on `5m_vs_6m Medium`.

## Quick start

Run the 100 archived OG-MARL Core critics on CPU with Python 3.11+. The evaluation uses the included states and actions and requires no game client.

```bash
git clone https://github.com/z2377972818/SOLAR-Offline-MARL.git
cd SOLAR-Offline-MARL
python -m pip install -r requirements.txt
python reproduce.py
```

Open `outputs/figure3/figure3.pdf` for the four panels. [New SOLAR training](TRAINING.md) defaults to [MAPPO trajectories](MAPPO.md) and a CQL temperature of 1.0.

## Figure 3

| 3 runs | 10 runs | 30 runs | 100 runs |
| :---: | :---: | :---: | :---: |
| ![3 runs](figures/runs_3.png) | ![10 runs](figures/runs_10.png) | ![30 runs](figures/runs_30.png) | ![100 runs](figures/runs_100.png) |
| 13.555 ± 0.866 | 12.939 ± 1.100 | 13.305 ± 1.207 | 13.523 ± 2.656 |

Mean Q gap ± sample SD. Each panel uses the [first N seeds in numerical order](METHODS.md#how-the-groups-were-formed), starting at 6001. **All 100 runs** form the primary result.

[PDF](figures/figure3.pdf) · [Paper comparison](METHODS.md#comparison-with-the-paper) · [Data](data/q_values.csv)

## Citation

[ICML 2026 proceedings](https://proceedings.mlr.press/v306/zhang26ap.html) · [BibTeX](CITATION.bib) · [Citation metadata](CITATION.cff)
