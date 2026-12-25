"""Recover the fixed evaluation panel from the original dataset."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import Data


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def sample_actions(states, actions, legal, indices, rng):
    """Uniform draws with replacement. Reject all exact logged (state,action) pairs."""

    # No quantization. Canonicalize negative zeros before comparing state bytes.
    def key(x):
        return (x + np.float32(0)).tobytes()

    known = {key(states[i]): set() for i in indices}
    for row, action in zip(states, actions):
        group = known.get(key(row))
        if group is not None:
            group.add(action.tobytes())
    mask = legal[indices]
    new = np.empty((len(indices), 10, actions.shape[1]), dtype=actions.dtype)
    blocked = [known[key(states[i])] for i in indices]
    available = mask.sum(-1).prod(-1) - np.array(list(map(len, blocked)))
    rows, cols = np.where(np.broadcast_to((available > 0)[:, None], new.shape[:2]))
    for _ in range(2000):
        if len(rows) == 0:
            break
        noise = rng.random(mask[rows].shape, dtype="float32")
        draws = np.where(mask[rows], noise, -1.0).argmax(-1).astype(actions.dtype)
        collision = np.fromiter(
            (a.tobytes() in blocked[r] for a, r in zip(draws, rows)), bool, len(rows)
        )
        new[rows, cols] = draws
        rows, cols = rows[collision], cols[collision]
    if len(rows):
        raise RuntimeError("Rejection sampler did not finish")
    ok = available > 0
    assert np.take_along_axis(mask[ok, None], new[ok, ..., None], -1).all()
    assert (new[ok] != actions[indices[ok], None]).any(-1).all()
    return ok, new[ok], available[ok]


def prepare(data_path, root, seed):
    d = Data(data_path, "cpu")
    idx = d.test.numpy()
    rng = np.random.default_rng(seed)
    usable, ood, available = sample_actions(d.s.numpy(), d.a.numpy(), d.legal.numpy(), idx, rng)
    eligible = idx[usable]
    if len(eligible) < 200:
        raise ValueError(
            f"Only {len(eligible)} eligible test transitions. Collect more whole episodes "
            "to sample the 200 distinct transitions required for Figure 3."
        )
    selected = np.random.default_rng(seed + 1).choice(len(eligible), 200, replace=False)
    show = np.zeros(len(eligible), dtype=bool)
    show[selected] = True
    offsets = d.start.nonzero().flatten().numpy()
    ep = np.searchsorted(offsets, eligible, side="right") - 1
    # Preserve transition order so every seed evaluates the same (state, actions) pairs.
    chosen = eligible[show]
    np.savez_compressed(
        root / "panel.npz",
        state=d.s[chosen].numpy(),
        legal=d.legal[chosen].numpy(),
        logged=d.a[chosen].numpy(),
        ood=ood[show],
        transition=chosen,
        episode=ep[show],
        timestep=chosen - offsets[ep[show]],
    )
    meta = dict(
        data=Path(data_path).name,
        data_sha256=sha(data_path),
        test_episodes=len(set(ep)),
        test_transitions=len(idx),
        eligible=len(eligible),
        excluded=int((~usable).sum()),
        sample_seed=seed + 1,
        action_seed=seed,
        plotted=int(show.sum()),
        panel_sha256=sha(root / "panel.npz"),
    )
    print(meta, flush=True)
    (root / "sample.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/5m_vs_6m_Medium.npz"))
    p.add_argument("--out", type=Path, default=Path("local"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prepare(args.data, args.out, 4400)
