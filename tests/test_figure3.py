"""Independent checks of the model inputs, raw estimates and groups."""

import csv
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

from solar.figure3 import critics, evaluate, features, load_panel, predict
from summarize import ROOT, build, seed_groups

PANEL = ROOT / "data/panel.npz"
CRITICS = ROOT / "data/critics.npz"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class Figure3Test(unittest.TestCase):
    def test_recorded_and_unseen(self):
        keys, state, actions = load_panel(PANEL)
        self.assertEqual(len(set(keys[:, 1])), 182)
        x = features(state, actions)
        self.assertEqual(x.shape, (200, 11, 158))
        np.testing.assert_array_equal(x[:, 0, :98], state)
        one_hot = x[:, :, 98:].reshape(200, 11, 5, 12)
        np.testing.assert_array_equal(one_hot.argmax(-1), actions)
        np.testing.assert_array_equal(one_hot.sum(-1), 1)

    def test_critic_depends_on_weights(self):
        _, states, actions = load_panel(PANEL)
        _, weights = next(critics(CRITICS))
        x = features(states[:3], actions[:3])
        q = predict(x, weights)
        weights["net.4.bias"] = weights["net.4.bias"].astype(float) + 1
        np.testing.assert_allclose(predict(x, weights), q + 1, atol=1e-10, rtol=0)

    def test_training_critic_matches_numpy(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("Install requirements-training.txt to compare PyTorch and NumPy")
        from solar.agent import Critic

        _, state, actions = load_panel(PANEL)
        _, weights = next(critics(CRITICS))
        critic = Critic((98, 55, 5, 12))
        critic.load_state_dict(
            {"onehot": torch.eye(12), **{k: torch.from_numpy(v) for k, v in weights.items()}}
        )
        with torch.inference_mode():
            expected = critic.double().eval()(
                torch.from_numpy(state).double(), torch.from_numpy(actions)
            )
        np.testing.assert_allclose(
            predict(features(state, actions), weights), expected.numpy(), rtol=0, atol=1e-9
        )

    def test_seed_groups_use_numeric_ids(self):
        expected = [list(range(6001, 6001 + n)) for n in (3, 10, 30, 100)]
        self.assertEqual(seed_groups(range(6100, 6000, -1)), expected)
        self.assertEqual(seed_groups([14, 9, 20, 8], fresh=True), [[8, 9, 14, 20]])

    def test_extreme_scores_do_not_change_membership(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            path = out / "input.csv"
            # Reverse row order and assign very large, distinct gaps to the two end seeds.
            with (ROOT / "data/q_values.csv").open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            for row in rows:
                if row["seed"] in ("6001", "6100"):
                    gap = 1000 if row["seed"] == "6001" else -1000
                    row["gap"] = str(gap)
                    row["q_in"] = str(float(row["q_ood_mean"]) + gap)
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=reader.fieldnames)
                writer.writeheader()
                writer.writerows(reversed(rows))
            with redirect_stdout(StringIO()):
                groups = build(path, out)
            for stats, _ in groups:
                self.assertAlmostEqual(stats["max_gap"], 1000)
                self.assertEqual(stats["min_gap"] < -999, stats["n"] == 100)

    def test_all_predictions_and_coordinates(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            fresh = out / "q_values.csv"
            evaluate(PANEL, critics(CRITICS), fresh)
            expected = np.loadtxt(ROOT / "data/q_values.csv", skiprows=1, delimiter=",")
            values = np.loadtxt(fresh, skiprows=1, delimiter=",")
            self.assertEqual(values.shape, (20000, 17))
            np.testing.assert_array_equal(values[:, :4], expected[:, :4])
            np.testing.assert_allclose(values[:, 4:], expected[:, 4:], atol=1e-9, rtol=0)

            groups = build(fresh, out)
            self.assertEqual([s["n"] for s, _ in groups], [3, 10, 30, 100])
            cube = values.reshape(100, 200, 17)
            np.testing.assert_array_equal(cube[:, 0, 0], np.arange(6001, 6101))
            x = cube[:, :, 4]
            y = cube[:, :, 7:].mean(axis=2)
            scores = (x - y).mean(axis=1)
            for summary, points in groups:
                n = summary["n"]
                self.assertEqual((summary["first_seed"], summary["last_seed"]), (6001, 6000 + n))
                self.assertAlmostEqual(summary["gap"], scores[:n].mean())
                self.assertAlmostEqual(summary["sample_sd"], scores[:n].std(ddof=1))
                expected_xy = np.column_stack((x[:n].mean(axis=0), y[:n].mean(axis=0)))
                plotted = [(p["q_in"], p["q_ood_mean"]) for p in points]
                np.testing.assert_allclose(plotted, expected_xy, rtol=0, atol=1e-9)
            for name in ["coordinates.csv", "seed_stats.csv", "summary.csv"]:
                current = read(out / name)
                reference = read(ROOT / "results" / name)
                self.assertEqual(len(current), len(reference))
                for row, ref in zip(current, reference):
                    self.assertEqual(row.keys(), ref.keys())
                    for field, value in ref.items():
                        if field == "group" or not value:
                            self.assertEqual(row[field], value)
                        else:
                            self.assertAlmostEqual(float(row[field]), float(value), delta=1e-9)


if __name__ == "__main__":
    unittest.main()
