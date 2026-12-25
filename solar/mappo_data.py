"""Read complete MAPPO episodes from SMAC v1 and export a separate SOLAR dataset."""

import argparse
import json
from pathlib import Path

import numpy as np

from .datasets import MAP, MAPPO_DATA, MAPPO_DIR, sha

DIMS = (98, 55, 5, 12)
LIMIT = 70
FIELDS = {
    "s": ((98,), np.float32),
    "o": ((5, 55), np.float32),
    "a": ((5,), np.int32),
    "legal": ((5, 12), bool),
    "r": ((), np.float32),
    "done": ((), bool),
    "win": ((), bool),
    "timeout": ((), bool),
}


def validate(data):
    """Validate the raw data before converting dtypes or joining shards."""
    if not set(FIELDS).issubset(data):
        raise ValueError("Missing one or more SMAC fields")
    size = len(data["done"])
    for name, (shape, dtype) in FIELDS.items():
        values = data[name]
        if values.shape != (size, *shape) or values.dtype != np.dtype(dtype):
            raise ValueError(f"Unexpected shape or dtype for {name}")
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {name}")
    done, win, timeout = data["done"], data["win"], data["timeout"]
    if not size or not done[-1] or ((win | timeout) & ~done).any() or (win & timeout).any():
        raise ValueError("Expected whole episodes with mutually exclusive terminal flags")
    lengths = np.diff(np.r_[-1, np.flatnonzero(done)])
    if (lengths > LIMIT).any() or (lengths[timeout[done]] != LIMIT).any():
        raise ValueError("Invalid SMAC episode length or timeout")
    a = data["a"]
    if (
        (a < 0).any()
        or (a >= 12).any()
        or not np.take_along_axis(data["legal"], a[..., None], -1).all()
    ):
        raise ValueError("Out-of-range or illegal joint action")
    # The last 60 features are SMAC's one-hot encoding of the previous joint action.
    history = data["s"][:, -60:].reshape(size, 5, 12)
    if history[np.roll(done, 1)].any():
        raise ValueError("Nonzero action history at episode start")
    continuing = ~done[:-1]
    if not np.array_equal(
        history[1:][continuing], np.eye(12, dtype=np.float32)[a[:-1][continuing]]
    ):
        raise ValueError("Inconsistent previous action or episode boundary")


def export(source, out):
    manifest_path = source / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Collect episodes with python -m solar.mappo collect "
            "or pass the directory containing your MAPPO collection. See MAPPO.md."
        )
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("map") != MAP or manifest.get("algorithm") != "MAPPO":
        raise ValueError("Expected a MAPPO collection on 5m_vs_6m")
    policy_hash = manifest.get("policy_sha256", "")
    if len(policy_hash) != 64 or any(c not in "0123456789abcdef" for c in policy_hash):
        raise ValueError("Expected the SHA-256 of the fixed MAPPO policy")
    parts = manifest["shards"]
    if not parts or len({part["file"] for part in parts}) != len(parts):
        raise ValueError("Missing or duplicate shards")
    if any(not isinstance(p["steps"], int) or p["steps"] < 1 for p in parts):
        raise ValueError("Expected positive shard sizes")
    total = sum(part["steps"] for part in parts)
    if total != manifest["steps"] or total < 1:
        raise ValueError("Unexpected transition count")
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    arrays = {k: np.empty((total, *shape), dtype) for k, (shape, dtype) in FIELDS.items()}
    offset = 0
    for part in parts:
        path = source / part["file"]
        if path.name != part["file"] or path.suffix != ".npz" or sha(path) != part["sha256"]:
            raise ValueError(f"Invalid shard or digest: {path}")
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        validate(data)
        count = len(data["done"])
        if count != part["steps"]:
            raise ValueError(f"Transition count mismatch: {path}")
        for key in arrays:
            arrays[key][offset : offset + count] = data[key]
        offset += count
    episodes, wins = int(arrays["done"].sum()), int(arrays["win"].sum())
    if (episodes, wins) != (manifest["episodes"], manifest["wins"]):
        raise ValueError("Episode or win count mismatch")
    out.mkdir(parents=True, exist_ok=False)
    target = out / MAPPO_DATA.name
    np.savez(target, **arrays)
    metadata = dict(manifest, win_rate=wins / episodes, dataset_sha256=sha(target))
    target.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"{target}: {total} transitions, {episodes} episodes, {wins} wins")
    return target


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "source",
        type=Path,
        nargs="?",
        default=MAPPO_DIR / "raw",
        help="MAPPO collection directory containing manifest.json and raw shards",
    )
    parser.add_argument("--out", type=Path, default=MAPPO_DATA.parent, help="New dataset directory")
    args = parser.parse_args()
    export(args.source, args.out)


if __name__ == "__main__":
    main()
