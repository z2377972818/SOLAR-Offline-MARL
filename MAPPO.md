# Collect new SMAC trajectories with MAPPO

[Project](README.md) · [Offline training](TRAINING.md) · [Released results](METHODS.md)

This optional workflow follows the data collection idea in [Appendix B](https://proceedings.mlr.press/v306/zhang26ap.html). Train a behavior policy, freeze one checkpoint, then record whole episodes on `5m_vs_6m`. The published repository figures and the 100 included critics use the [OG-MARL Core dataset](METHODS.md#comparison-with-the-paper). The commands below create a separate experiment.

## Environment

Run the commands from the repository root. Only online behavior training and collection need the game. Use a licensed StarCraft II Linux client and install the [SMAC v1 maps](https://github.com/oxwhirl/smac#installation). The collector was checked with Python 3.11, PyTorch 2.7.1 and StarCraft II 4.10 (Base75689).

```bash
export SC2PATH=/path/to/StarCraftII
python -m pip install -r requirements-mappo.txt
```

## Train a behavior policy

```bash
python -m solar.mappo train --steps 1000000 --save-every 50000 \
  --seed 101 --out local/mappo/behavior
```

The [CPU implementation](solar/mappo.py) uses a shared feedforward actor with local observations, agent identities and legal action masks. The centralized value function reads the global state. Each update uses 16 complete on-policy episodes, per-agent clipped probability ratios and generalized advantage estimation. The discount is 0.99, GAE parameter 0.95, clipping range 0.2 and entropy coefficient 0.01. A time limit ends the finite-horizon return. These are implementation choices for this collector.

Training writes intermediate `actor_<steps>.pt` files, a final `actor.pt` and a batch log. The actual step count can exceed the budget to finish the batch. The collector expects checkpoints from this trainer. Use a new output directory for each run.

## Record and import episodes

For a short pilot, set `POLICY` to a candidate snapshot and record a separate sample. Check the win fraction in the manifest or the import summary. Appendix B describes Medium as typically 40–60% wins. Training duration alone does not establish the quality. Select the policy on a pilot, freeze it, then collect the main dataset with a different seed. Report the measured win rate and keep the losses and timeouts.

```bash
POLICY=local/mappo/behavior/actor.pt
python -m solar.mappo collect --checkpoint "$POLICY" --steps 16000 \
  --seed 201 --out local/mappo/pilot
python -m solar.mappo_data local/mappo/pilot --out local/mappo/pilot_data
```

After choosing the policy, set `POLICY` to that checkpoint and run

```bash
python -m solar.mappo collect --checkpoint "$POLICY" --steps 1000000 \
  --seed 202 --out local/mappo/raw
python -m solar.mappo_data local/mappo/raw --out local/mappo/dataset
```

The collector samples legal actions from the fixed policy at difficulty 7 with step multiplier 8. Each archive ends at an episode boundary. The manifest records the actor digest, policy and collection seeds, transition counts, outcomes and file digests. To import an existing collection from this tool, point [the importer](solar/mappo_data.py) at its directory containing `manifest.json` and the corresponding NPZ files.

The importer checks hashes, dimensions, action legality, previous-action features and episode boundaries. It writes `5m_vs_6m_MAPPO.npz` and a JSON record of the source and observed win rate. There is no automatic quality label. The existing data and checkpoints remain unchanged.

## Train SOLAR on the new data

Use one data file for the split, ensemble and offline training. Pass its matching panel and newly trained critics to the plot command. As in the [training guide](TRAINING.md), the full offline training examples default to CUDA. For a short CPU check, use the reduced budgets in that guide with these data and output paths.

```bash
DATA=local/mappo/dataset/5m_vs_6m_MAPPO.npz
python -m solar.holdout --data "$DATA" --out local/mappo/panel
python -m solar.pretrain --data "$DATA" --out local/mappo/world
python -m solar.train --data "$DATA" --world local/mappo/world \
  --out local/mappo/training --seeds 6001 --cql-temperature 1.0
python reproduce.py --trained local/mappo/training/solar \
  --panel local/mappo/panel/panel.npz --out outputs/mappo
```

The temperature 1.0 here recovers the mathematical form of Equation 15. For a controlled comparison with the released training configuration, keep the temperature at 1.74 and change only the dataset. Use separate result directories to distinguish the two settings.
