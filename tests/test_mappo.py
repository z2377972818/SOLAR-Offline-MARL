"""Check the optional collection path with a deterministic environment, without SC2."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from solar import mappo
    from solar.data import Data
    from solar.mappo_data import DIMS, export, validate


class ToyEpisodes:
    """Five agents, two legal choices, alternating terminal outcomes."""

    def __init__(self):
        self.count = 0

    def reset(self):
        self.count += 1
        self.t = 0
        self.previous = np.zeros(60, dtype=np.float32)
        return self.get_obs(), self.get_state()

    def get_obs(self):
        return np.full((5, 55), self.t / 45, dtype=np.float32)

    def get_state(self):
        return np.concatenate((np.zeros(38, dtype=np.float32), self.previous))

    def get_avail_actions(self):
        mask = np.zeros((5, 12), dtype=bool)
        mask[:, 1:3] = True
        return mask

    def step(self, actions):
        if not np.isin(actions, [1, 2]).all():
            raise AssertionError("An unavailable action was chosen")
        self.t += 1
        self.previous = np.eye(12, dtype=np.float32)[actions].flatten()
        done = self.t == 45
        win = done and self.count % 2 == 0
        return float(win), done, {"battle_won": win}


@unittest.skipIf(torch is None, "Install PyTorch for MAPPO tests")
class TestCollection(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        torch.manual_seed(77)

    def test_gae_resets_between_episodes(self):
        done = torch.tensor([False, True, True])
        advantage = mappo.advantages(
            torch.tensor([1.0, 2.0, 5.0]), done, torch.tensor([0.5, 0.75, 1.0]), gamma=1.0, lam=1.0
        )
        torch.testing.assert_close(advantage, torch.tensor([2.5, 1.25, 4.0]))

    def test_train_collect_import(self):
        # 270 transitions exercises a full PPO minibatch plus a partial one.
        args = SimpleNamespace(out=self.root, steps=260, batch_episodes=6, save_every=1000, seed=77)
        initial = mappo.Actor(DIMS).state_dict()
        torch.manual_seed(77)
        mappo.train(ToyEpisodes(), args)
        args.checkpoint = self.root / "actor.pt"
        weights = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        self.assertFalse(torch.equal(initial["net.0.weight"], weights["actor"]["net.0.weight"]))
        args.out = self.root / "raw"
        args.out.mkdir()
        args.steps = 280
        mappo.collect(ToyEpisodes(), args)
        output = export(args.out, self.root / "prepared")
        meta = json.loads(output.with_suffix(".json").read_text())
        self.assertEqual((meta["steps"], meta["episodes"], meta["wins"]), (315, 7, 3))
        self.assertEqual(meta["policy_steps"], 270)
        d = Data(output, "cpu")
        self.assertEqual(d.dims, DIMS)
        self.assertEqual((len(d.train), len(d.val), len(d.test)), (225, 45, 45))
        with self.assertRaises(FileExistsError):
            export(args.out, output.parent)
        shard = next(args.out.glob("*.npz"))
        shard.write_bytes(shard.read_bytes() + b"extra")
        with self.assertRaisesRegex(ValueError, "digest"):
            export(args.out, self.root / "bad")

    def test_reject_wrong_actor(self):
        ck = self.root / "wrong.pt"
        torch.save(dict(actor={}), ck)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            mappo.collect(ToyEpisodes(), SimpleNamespace(checkpoint=ck))

    def test_validation(self):
        original = mappo.episode(ToyEpisodes(), mappo.Actor(DIMS))
        for key, index, value in [
            ("done", -1, False),
            ("win", 0, True),
            ("a", (0, 0), 0),
            ("s", (2, -1), 2.0),
            ("timeout", -1, True),
            ("r", 1, np.nan),
        ]:
            with self.subTest(key=key):
                changed = {k: v.copy() for k, v in original.items()}
                changed[key][index] = value
                with self.assertRaises(ValueError):
                    validate(changed)


if __name__ == "__main__":
    unittest.main()
