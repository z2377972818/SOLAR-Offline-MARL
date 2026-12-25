"""Evaluate the SOLAR critic on recorded and unseen joint actions, using NumPy."""

import csv
from pathlib import Path

import numpy as np

SEEDS = np.arange(6001, 6101)
KEYS = ("transition", "episode", "timestep")
LAYERS = (0, 2, 4)


def load_panel(path):
    with np.load(path, allow_pickle=False) as data:
        states, legal = data["state"], data["legal"]
        keys = np.column_stack([data[k] for k in KEYS])
        actions = np.concatenate([data["logged"][:, None], data["ood"]], axis=1)
    if keys.shape != (200, 3) or len(np.unique(keys[:, 0])) != 200:
        raise ValueError("Expected 200 distinct transitions")
    if states.shape != (200, 98) or not np.isfinite(states).all():
        raise ValueError("Invalid global states")
    if actions.shape != (200, 11, 5) or legal.shape != (200, 5, 12):
        raise ValueError("Unexpected joint-action dimensions")
    if not np.issubdtype(actions.dtype, np.integer) or actions.min() < 0 or actions.max() >= 12:
        raise ValueError("Invalid action index")
    if not np.take_along_axis(legal[:, None], actions[..., None], axis=-1).all():
        raise ValueError("Illegal action in the panel")
    if (actions[:, :1] == actions[:, 1:]).all(axis=-1).any():
        raise ValueError("Unseen sample repeats the logged joint action")
    return keys, states, actions


def features(states, actions):
    """Match the input of the centralized critic for all 11 actions per state."""
    repeated = np.broadcast_to(states[:, None], (*actions.shape[:2], states.shape[-1]))
    one_hot = np.eye(12)[actions].reshape(*actions.shape[:2], -1)
    return np.concatenate([repeated, one_hot], axis=2)


def predict(x, weights):
    """Apply the two hidden ReLU layers and the linear output head in float64."""
    values = x.reshape(-1, x.shape[-1])
    for layer in LAYERS:
        w = weights[f"net.{layer}.weight"].astype(np.float64)
        b = weights[f"net.{layer}.bias"]
        values = values @ w.T + b
        if layer != LAYERS[-1]:
            np.maximum(values, 0, out=values)
    q = values.reshape(x.shape[:2])
    if not np.isfinite(q).all():
        raise ValueError("Non-finite critic output")
    return q


def critics(path):
    """Each array is stacked along the seed dimension, in training seed order."""
    with np.load(path, allow_pickle=False) as archive:
        seeds = archive["seeds"]
        params = {name: archive[name] for name in archive.files if name != "seeds"}
    if not np.array_equal(seeds, SEEDS):
        raise ValueError("Expected seeds 6001 through 6100, in order")
    for layer, shape in zip(LAYERS, [(256, 158), (256, 256), (1, 256)]):
        for key, dims in [("weight", shape), ("bias", shape[:1])]:
            name = f"net.{layer}.{key}"
            if params[name].shape != (len(seeds), *dims):
                raise ValueError(f"Unexpected dimensions for {name}")
    for i, seed in enumerate(seeds):
        yield int(seed), {key: value[i] for key, value in params.items()}


def evaluate(panel, models, destination):
    """Write every unmodified prediction. No previously computed Q values are read."""
    keys, states, actions = load_panel(panel)
    inputs = features(states, actions)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".partial")
    with temporary.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["seed", *KEYS, "q_in", "q_ood_mean", "gap", *(f"q_ood_{j}" for j in range(1, 11))]
        )
        for seed, weights in models:
            q = predict(inputs, weights)
            means = q[:, 1:].mean(axis=1)
            for key, row, y in zip(keys, q, means):
                writer.writerow([seed, *key, row[0], y, row[0] - y, *row[1:]])
    temporary.replace(destination)


def trained_critics(directory):
    """Load every completed seed from a local output folder using the training model."""
    import torch

    from .agent import Critic

    folders = [path for path in directory.glob("seed*") if path.is_dir()]
    if not folders:
        raise FileNotFoundError(f"No seed folders in {directory}")
    model = Critic((98, 55, 5, 12))
    for folder in sorted(folders, key=lambda p: int(p.name[4:])):
        seed = int(folder.name[4:])
        checkpoint = torch.load(folder / "critic.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["q"], strict=True)
        yield (
            seed,
            {
                name: param.numpy()
                for name, param in model.state_dict().items()
                if name.startswith("net.")
            },
        )
