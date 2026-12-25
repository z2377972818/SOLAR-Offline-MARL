# Training SOLAR on SMAC

[Project](README.md) · [MAPPO collection](MAPPO.md) · [Archived Figure 3](METHODS.md)

New SOLAR runs use MAPPO trajectories on `5m_vs_6m` and CQL temperature **1.0** by default. To evaluate the 100 archived OG-MARL Core critics directly, use `python reproduce.py`. Those results retain their [original settings](METHODS.md#comparison-with-the-paper).

## Train on MAPPO trajectories

Run commands from the repository root. Use Python 3.11 and install the [PyTorch build](https://pytorch.org/get-started/locally/) for your machine. Prepare the dataset once, either by [collecting new trajectories](MAPPO.md) or by importing a collection with its `manifest.json` and NPZ shards in `local/mappo/raw/`. Only online collection needs StarCraft II.

```bash
python -m pip install -r requirements-training.txt
python scripts/prepare.py
```

Skip the import if the collection guide already produced `local/mappo/dataset/5m_vs_6m_MAPPO.npz` and its JSON metadata. The importer checks complete episodes, action masks, terminal flags and file hashes. Missing MAPPO data will stop the run. Quality depends on the behavior policy and should be measured on a separate pilot.

```bash
python -m solar.holdout
python -m solar.pretrain
python -m solar.train --seeds 6001
python reproduce.py --trained
```

| Stage | Default output |
|---|---|
| Import | `local/mappo/dataset/5m_vs_6m_MAPPO.npz` and its metadata |
| Test panel | `local/mappo/panel/panel.npz` and `sample.json` |
| World models | `local/mappo/world/` |
| Offline training | `local/mappo/training/solar/seed6001/` |
| Evaluation | `outputs/retrained/figure3.pdf` and the measured Q values |

The [episode split](solar/data.py) uses seed 2026 and reserves 2.5% of whole episodes each for validation and testing, rounded down. The [sampler](solar/holdout.py) draws ten legal joint actions with replacement using seed 4400 and rejects actions logged for the identical state. Seed 4401 selects 200 eligible transitions without replacement. The world model, critic and panel record the dataset digest so the evaluation can detect mixed inputs.

## Training settings

| Setting | Default |
|---|---|
| Ensemble | Seeds 100–104, 8,000 updates per model, batch size 256 |
| Simulated evaluation | Every 10,000 updates, 32 starting points, five-step rollouts |
| Plateau test | 1,000 bootstrap draws, three consecutive checks, significance level 0.05 |
| Model replay | Refreshed every 2,000 updates from 2,048 starts |
| Critic | 192 real and 64 simulated transitions, discount 0.99, learning rate 0.0003 |
| CQL | Temperature 1.0, weight 1.0, one recorded action, four policy samples and five uniform legal samples |
| Evaluation | Final online critic after 500,000 updates |

The default temperature gives the log-mean-exp expression in Equation 15. The paper does not report a separate temperature parameter. For an optional sweep, try `--cql-temperature` values from 1.0 to 1.74, using a separate `--out` for each run.

To train several seeds together, specify them after `--seeds`. The evaluation uses every seed in the supplied directory. Standard deviation requires at least two seeds.

```bash
python -m solar.train --seeds 6001 6002 6003 --out local/mappo/three
python reproduce.py --trained local/mappo/three/solar --out outputs/three
```

<details>
<summary>Short CPU check on prepared MAPPO data</summary>

After importing data and running `python -m solar.holdout`, use this reduced budget to verify the pipeline.

```bash
python -m solar.pretrain --device cpu --steps 2 --members 2 --out local/smoke/world
python -m solar.train --device cpu --world local/smoke/world --out local/smoke/train \
  --seeds 6001 --steps 8 --interval 2 --refresh 2 --rollouts 128 --fast 32
python reproduce.py --trained local/smoke/train/solar --out outputs/smoke
```

</details>

## Archived experiment

The 100 released critics share one five-model ensemble and use the [OG-MARL Core SMAC v1 Medium split](https://huggingface.co/datasets/InstaDeepAI/og-marl/tree/27331779156da99d2c7b06d8427702928428ee6d/core/smac_v1). These runs used temperature 1.74. The original training environment used Python 3.12, PyTorch 2.9.1 and H100 GPUs. New runs can differ due to stochastic training and hardware.

<details>
<summary>Recover the archived sampling panel or retrain with the archived settings</summary>

The [archive importer](scripts/prepare_archive.py) downloads about 2 GB and checks the archive SHA-256. The split contains 996,856 transitions across 37,320 training, 982 validation and 982 test episodes.

```bash
python scripts/prepare_archive.py --out local/archive/dataset
DATA=local/archive/dataset/5m_vs_6m_Medium.npz
python -m solar.holdout --data "$DATA" --out local/archive/panel
python -c "import numpy as np; np.testing.assert_equal(dict(np.load('data/panel.npz')), dict(np.load('local/archive/panel/panel.npz')))"
```

To retrain one critic with the archived configuration, use separate directories and set the temperature explicitly. To train the full cohort in Bash, replace `--seeds 6001` with `--seeds {6001..6100}`.

```bash
python -m solar.pretrain --data "$DATA" --out local/archive/world
python -m solar.train --data "$DATA" --world local/archive/world \
  --out local/archive/training --seeds 6001 --cql-temperature 1.74
python reproduce.py --trained local/archive/training/solar \
  --panel local/archive/panel/panel.npz --out outputs/archive
```

</details>
