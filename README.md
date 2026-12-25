<div align="center">

# SOLAR for Offline MARL

### Plateau-Triggered Potential Shaping under World-Model Uncertainty

[![Paper at PMLR](assets/pmlr.svg)](https://proceedings.mlr.press/v306/zhang26ap.html)
[![ICML 2026 poster](assets/icml.svg)](https://icml.cc/virtual/2026/poster/63046)
[![Paper PDF](assets/pdf.svg)](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26ap/zhang26ap.pdf)
[![Python 3.11+](assets/python.svg)](requirements.txt)

[Overview](#overview) · [Quick start](#quick-start) · [Training](TRAINING.md) · [Figure 3](#figure-3-comparison) · [Citation](#citation)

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

Run the released critics on CPU with Python 3.11+. The evaluation uses the included states and actions and requires no game client.

```bash
git clone https://github.com/z2377972818/SOLAR-Offline-MARL.git
cd SOLAR-Offline-MARL
python -m pip install -r requirements.txt
python reproduce.py
```

Open `outputs/figure3/figure3_comparison.pdf` to compare the runs with the paper, or [train from scratch](TRAINING.md) using OG-MARL.

## Figure 3 comparison

[![Left, SOLAR points digitized from Figure 3. Right, mean coordinates over all 100 runs on 5m_vs_6m Medium. Both panels use the same axes.](figures/figure3_comparison.png)](figures/figure3_comparison.pdf)

The left panel uses coordinates extracted from the paper. The right averages all 100 runs per transition. The mean Q gaps differ by **1.20%**, with a wider spread of unseen-action Q values in the reproduction.

[All four groups and protocol](METHODS.md) · [PDF](figures/figure3_comparison.pdf) · [Results](results/summary.csv)

## Citation

[ICML 2026 proceedings](https://proceedings.mlr.press/v306/zhang26ap.html) · [BibTeX](CITATION.bib) · [Citation metadata](CITATION.cff)
