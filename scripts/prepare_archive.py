"""Export whole SMAC episodes from OG-MARL Core, with a pinned upstream revision."""

import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import tensorstore as ts

ROOT = Path(__file__).resolve().parents[1]
REV = "27331779156da99d2c7b06d8427702928428ee6d"
BASE = f"https://huggingface.co/datasets/InstaDeepAI/og-marl/resolve/{REV}/core/smac_v1"
ARCHIVE_SHA256 = "a87997f805a0a4a646accbbb273f856fc04f859e2ed2a03c4aaa6d41c585c125"


def convert(folder, output):
    def read(key):
        return ts.open(
            {
                "driver": "zarr",
                "kvstore": {
                    "driver": "ocdbt",
                    "base": folder.resolve().as_uri() + "/",
                    "path": key + "/",
                },
            }
        ).result()

    n = int(read("vault_index")[0].read().result())

    def get(name):
        return read(name + ".")[0, :n].read().result()

    terminal, timeout = get("terminals").astype(bool), get("truncations").astype(bool)
    done = (terminal | timeout).all(-1)
    # The vault can end part way through an episode. Never join it to a new episode.
    ends = np.flatnonzero(done)
    size = int(ends[-1]) + 1
    starts = np.r_[0, ends[:-1] + 1]
    r, a = get("rewards")[:size], get("actions")[:size].astype("int32")
    assert np.allclose(r, r[:, :1])
    r = r[:, 0]
    legal = get("infos.legals")[:size].astype(bool)
    assert np.take_along_axis(legal, a[..., None], axis=-1).all()
    s, o = get("infos.state")[:size], get("observations")[:size]
    assert np.isfinite(s).all() and np.isfinite(o).all() and np.isfinite(r).all()
    tail = s[:, -a.shape[1] * legal.shape[-1] :].reshape(legal.shape)
    assert not tail[starts].any()
    assert np.take_along_axis(tail[1:], a[:-1, :, None], -1)[~done[: size - 1]].all()
    # Standard positive SMAC rewards sum to 20 on a win. Check separation below.
    returns = np.add.reduceat(r, starts)
    wins = np.isclose(returns, 20.0, atol=1e-3)
    win = np.zeros(size, dtype=bool)
    win[ends] = wins
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        s=s,
        o=o,
        a=a,
        legal=legal,
        r=r,
        done=done[:size],
        win=win,
        timeout=timeout[:size].all(-1),
    )
    meta = dict(
        source=BASE,
        archive=folder.parent.stem,
        quality=folder.name,
        transitions=size,
        dropped_tail=n - size,
        episodes=len(ends),
        timeout_count=int(timeout[:size].all(-1).sum()),
        average_length=size / len(ends),
        win_fraction_from_return=float(wins.mean()),
        reward_zero_fraction=float((r == 0).mean()),
        return_quantiles=np.quantile(returns, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        s_dim=s.shape[1],
        o_dim=o.shape[2],
        agents=a.shape[1],
        actions=legal.shape[-1],
    )
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=ROOT / "local/cache")
    p.add_argument("--out", type=Path, default=ROOT / "data")
    args = p.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    archive = args.cache / "5m_vs_6m.zip"
    if not archive.exists():
        partial = archive.with_suffix(".partial")
        print("Downloading the OG-MARL Core 5m_vs_6m archive (~2 GB)", flush=True)
        urllib.request.urlretrieve(f"{BASE}/{archive.name}", partial)
    else:
        partial = archive
    digest = hashlib.sha256()
    with partial.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f"Unexpected SHA256 for {partial}")
    if partial != archive:
        partial.replace(archive)
    name = "5m_vs_6m.vlt/Medium/"
    with zipfile.ZipFile(archive) as z:
        z.extractall(args.cache, [x for x in z.namelist() if x.startswith(name)])
    convert(args.cache / name, args.out / "5m_vs_6m_Medium.npz")
