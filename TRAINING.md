# Training SOLAR on SMAC

[Project](README.md) · [Q-value experiment](METHODS.md) · [Paper](https://proceedings.mlr.press/v306/zhang26ap.html)

Use this guide to train new critics for the right panel of Figure 3. To evaluate the included 100 critics, run `python reproduce.py` directly. Both workflows use recorded data and run without a StarCraft II installation. To collect new trajectories in SMAC, follow the separate [MAPPO guide](MAPPO.md).

## 1. Prepare the offline data

Use Python 3.11 or 3.12 in a fresh environment. Run the commands from the repository root. For GPU training install the [PyTorch build](https://pytorch.org/get-started/locally/) matching your CUDA environment.

```bash
python -m pip install -r requirements-training.txt
python scripts/prepare.py
python -m solar.holdout
```

[prepare.py](scripts/prepare.py) downloads the [OG-MARL Core SMAC v1 archive](https://huggingface.co/datasets/InstaDeepAI/og-marl/tree/27331779156da99d2c7b06d8427702928428ee6d/core/smac_v1) for `5m_vs_6m` (about 2 GB), verifies its SHA-256 and converts the Medium split. To reuse a download, place `5m_vs_6m.zip` in `local/cache/`. Allow at least 6 GB of disk space for preprocessing.

| Output | Contents |
|---|---|
| `data/5m_vs_6m_Medium.npz` | 996,856 transitions from 39,284 whole episodes |
| `local/panel.npz` | 200 test transitions, their recorded actions and ten sampled joint actions per transition |
| `local/sample.json` | Split size, sampling seeds and file digests |

The [episode split](solar/data.py) uses seed 2026 for 37,320 training, 982 validation and 982 test episodes. The [sampler](solar/holdout.py) draws legal joint actions with replacement using seed 4400. It rejects actions logged anywhere for the identical state. Seed 4401 selects the 200 transitions without replacement. To check that the panel matches the one shipped here, run

```bash
python -c "import numpy as np; a=np.load('data/panel.npz'); b=np.load('local/panel.npz'); np.testing.assert_equal(dict(a),dict(b))"
```

## 2. Train the world models and one policy

```bash
python -m solar.pretrain --members 5 --steps 8000 --seed 100
python -m solar.train --seeds 6001 --steps 500000 --cql-temperature 1.74
```

The first command pretrains five Transformer world models in `local/world/`. The second trains one seed under `local/training/solar/seed6001/`. Each seed directory contains the configuration, training log and checkpoints. Use a fresh output directory for each new experiment.

| Setting | Value used for this release |
|---|---|
| Ensemble | Seeds 100–104, 8,000 updates each, 256 transitions per batch |
| Simulated evaluation | Every 10,000 updates, 32 fixed starting points, five-step rollouts |
| Plateau test | 1,000 bootstrap draws, three consecutive checks, significance level 0.05 |
| Model replay | Refreshed every 2,000 updates from 2,048 starts |
| Critic update | 192 real and 64 simulated transitions, discount 0.99, learning rate 0.0003 |
| Conservative penalty | Weight 1, one logged action, four policy samples and five uniform legal samples |
| Evaluation | Final online critic after 500,000 updates |

The original runs in this repository used Python 3.12, PyTorch 2.9.1 and H100 GPUs. The dataset, world models and action draws were shared across the 100 runs. New training can vary with hardware, libraries and stochastic updates. The training loop never reads the paper coordinates, the Q-value CSV or the subset targets.

The [released OG-MARL Core experiment](METHODS.md#comparison-with-the-paper) uses a CQL temperature of 1.74 chosen during exploratory comparisons. For a separate comparison with the temperature implicit in Equation 15, pass `--cql-temperature 1.0 --out local/t1`. The dataset still differs from the MAPPO collection described in Appendix B.

## 3. Evaluate your checkpoints

```bash
python reproduce.py --trained local/training/solar --panel local/panel.npz
```

This reads every `seed*/critic.pt` in that directory and writes the measured Q values, summary and figure to `outputs/retrained/`. The plot includes all supplied seeds. A single training run has no between-seed standard deviation. Use `--out` to keep different evaluations separate.

For the full set of 100 training seeds, reuse the same ensemble and run the following commands in Bash. This performs 50 million policy and critic updates.

```bash
python -m solar.train --seeds {6001..6100} --out local/full
python reproduce.py --trained local/full/solar --panel local/panel.npz --out outputs/full
```

<details>
<summary>Short CPU check of the training loop</summary>

After preparing the dataset, these commands exercise pretraining, offline updates, checkpoint loading and plotting with a reduced budget. Use the resulting files only to check that the pipeline runs.

```bash
python -m solar.pretrain --device cpu --steps 2 --members 2 --out local/smoke/world
python -m solar.train --device cpu --world local/smoke/world --out local/smoke/train \
  --seeds 6001 --steps 8 --interval 2 --refresh 2 --rollouts 128 --fast 32
python reproduce.py --trained local/smoke/train/solar --panel local/panel.npz --out outputs/smoke
```

</details>
