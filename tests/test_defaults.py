"""Training and evaluation must agree on the source dataset and temperature."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from solar.datasets import MAPPO_DATA, MAPPO_DIR, MAPPO_PANEL, check_panel, dataset_digest, sha

try:
    import torch
except ModuleNotFoundError:
    torch = None


class DatasetChecks(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_default_dataset_needs_matching_manifest(self):
        data = self.root / MAPPO_DATA.name
        data.write_bytes(b"sample")
        with self.assertRaises(FileNotFoundError):
            dataset_digest(data)
        config = dict(map="5m_vs_6m", algorithm="MAPPO", dataset_sha256=sha(data))
        data.with_suffix(".json").write_text(json.dumps(config))
        self.assertEqual(dataset_digest(data), config["dataset_sha256"])
        data.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "do not match"):
            dataset_digest(data)

    def test_panel_source_and_contents(self):
        folder = self.root / "seed6001"
        folder.mkdir()
        path = folder / "config.json"
        path.write_text(json.dumps({"data_sha256": "first"}))
        panel = self.root / "panel.npz"
        panel.write_bytes(b"sample")
        source = dict(data_sha256="first", panel_sha256=sha(panel))
        panel.with_name("sample.json").write_text(json.dumps(source))
        check_panel(self.root, panel)
        panel.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "differ"):
            check_panel(self.root, panel)
        panel.write_bytes(b"sample")
        path.write_text(json.dumps({"data_sha256": "second"}))
        with self.assertRaisesRegex(ValueError, "differ"):
            check_panel(self.root, panel)

    @unittest.skipIf(torch is None, "Install PyTorch to check the training CLI")
    def test_training_cli(self):
        from solar import train
        from solar.agent import cql_penalty

        for extra, expected in [([], 1.0), (["--cql-temperature", "1.74"], 1.74)]:
            with (
                patch("sys.argv", ["train", "--device", "cpu", *extra]),
                patch("solar.train.setup"),
                patch("solar.train.Data") as dataset,
                patch("solar.train.load_world") as load,
                patch("solar.train.train") as fit,
                patch("pathlib.Path.exists", return_value=False),
            ):
                dataset.return_value.dims = (98, 55, 5, 12)
                dataset.return_value.digest = "same"
                load.return_value = (
                    [],
                    dict(
                        dims=(98, 55, 5, 12),
                        config={"sparse": False},
                        data_sha256="same",
                        scale=1.0,
                    ),
                )
                train.main()
                args = fit.call_args.args[0]
                self.assertEqual(Path(args.data), MAPPO_DATA)
                self.assertEqual(args.world, MAPPO_DIR / "world")
                self.assertEqual(args.out, MAPPO_DIR / "training")
                self.assertEqual(args.cql_temperature, expected)
                self.assertEqual(args.cql, 1.0)
                candidates = torch.tensor([[1.2, -0.3, 0.8], [0.2, 0.9, 0.7]], dtype=torch.float64)
                observed = torch.tensor([0.5, 0.2], dtype=torch.float64)
                direct = expected * (candidates / expected).exp().mean(-1).log() - observed
                actual = cql_penalty(candidates, observed, args.cql_temperature)
                torch.testing.assert_close(actual, direct.mean())

    def test_saved_and_new_critics_use_different_panels(self):
        from reproduce import main
        from summarize import ROOT

        for extra, panel in [([], ROOT / "data/panel.npz"), (["--trained"], MAPPO_PANEL)]:
            with (
                patch("sys.argv", ["reproduce.py", *extra]),
                patch("solar.datasets.check_panel") as check,
                patch("solar.figure3.evaluate") as evaluate,
                patch("summarize.build"),
                patch("plot.render"),
            ):
                main()
                self.assertEqual(evaluate.call_args.args[0], panel)
                if extra:
                    check.assert_called_once_with(MAPPO_DIR / "training/solar", MAPPO_PANEL)
                else:
                    check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
