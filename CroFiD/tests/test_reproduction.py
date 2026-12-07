import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo import choose_settings
from reproduction import FIXED, load_manifest, load_arrays, verify_inputs, collect_results, write_json, sha

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from api import build, resolve_device


class ReproductionTests(unittest.TestCase):
    def test_complete_inventory(self):
        configs = load_manifest(ROOT / "data/datasets")["configs"]
        self.assertEqual(len(choose_settings(configs)), 55)
        self.assertEqual(5 * len(choose_settings(configs)), 275)
        self.assertEqual(len({c["dataset"] for c in configs}), 11)
        self.assertEqual(len(choose_settings(configs, datasets=["CCV"])), 6)
        self.assertEqual(len(choose_settings(configs, settings=[54, 0, 0])), 2)
        with self.assertRaises(ValueError):
            choose_settings(configs, datasets=["missing"])

    def test_named_dataset_inputs(self):
        data_dir = ROOT / "data/datasets"
        manifest = load_manifest(data_dir)
        self.assertEqual(verify_inputs(data_dir, manifest["configs"]), 101)
        expected = {"Scene15", "CCV", "Mfeat", "MSRCv1", "100Leaves", "AVE", "Lostnew", "MSRC2new", "WhichDog", "YahooNews50", "YahooNews100"}
        self.assertEqual(set(manifest["dataset_names"]), expected)
        self.assertEqual({p.name for p in data_dir.iterdir() if p.is_dir()}, expected)
        for config in manifest["configs"]:
            views, mask, truth = load_arrays(data_dir, config)
            self.assertEqual([view.shape[1] for view in views], config["dimensions"])
            self.assertEqual(len(truth), config["n"])
            self.assertEqual(mask.shape, (config["n"], config["classes"]))
            self.assertTrue(all(path.startswith(config["dataset"] + "/") for path in config["paths"].values()))

    def test_empty_results_are_not_complete(self):
        configs = load_manifest(ROOT / "data/datasets")["configs"][:1]
        with tempfile.TemporaryDirectory() as folder:
            result = collect_results(Path(folder), configs)
            self.assertEqual(result["completed_folds"], 0)
            self.assertEqual(result["completed_settings"], 0)
            self.assertEqual(result["expected_folds"], 5)

    def test_paper_time_fields_are_fold_means(self):
        config = load_manifest(ROOT / "data/datasets")["configs"][0]
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            for fold in range(1, 6):
                directory = output / "folds" / f"s00_f{fold}"
                directory.mkdir(parents=True)
                confidence = np.array([[1., 0.], [0., 1.]])
                np.savez_compressed(directory / "predictions.npz", prediction=np.array([0, 1]),
                                    truth=np.array([0, 1]), confidence=confidence)
                record = dict(setting=config, fold=fold, model_seed=42 + fold, correct=2,
                              n_train=8, n_test=2, accuracy=1., train_seconds=float(fold),
                              test_seconds=fold / 10., peak_gpu_bytes=0,
                              environment=dict(device="cuda:0", gpu="synthetic statistics fixture"))
                write_json(directory / "result.json", record)
                write_json(directory / "receipt.json", {name: sha(directory / name)
                           for name in ["result.json", "predictions.npz"]})
            result = collect_results(output, [config])
            summary = result["summaries"][0]
            self.assertEqual(result["completed_folds"], 5)
            self.assertEqual(summary["train_mean_seconds"], 3.)
            self.assertEqual(summary["train_sum_seconds"], 15.)
            self.assertAlmostEqual(summary["train_sd_seconds"], math.sqrt(2.5))
            self.assertAlmostEqual(summary["test_mean_seconds"], .3)
            self.assertAlmostEqual(summary["test_sum_seconds"], 1.5)
            self.assertAlmostEqual(summary["test_sd_seconds"], math.sqrt(.025))


@unittest.skipUnless(HAS_TORCH, "Install the documented PyTorch dependency")
class APIValidationTests(unittest.TestCase):
    def test_requires_cuda_device(self):
        for device in ["cpu", "meta"]:
            with self.subTest(device=device), self.assertRaises(ValueError):
                resolve_device(device)

    def test_requires_available_cuda(self):
        with patch("api.torch.cuda.is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                build()

    def test_cuda_device_selection(self):
        with patch("api.torch.cuda.is_available", return_value=True), patch("api.torch.cuda.device_count", return_value=2):
            self.assertEqual(str(resolve_device("cuda")), "cuda:0")
            self.assertEqual(str(resolve_device("cuda:1")), "cuda:1")
            with self.assertRaises(ValueError):
                resolve_device("cuda:2")

    def test_fixed_configuration_and_input_validation(self):
        with patch("api.resolve_device", return_value=torch.device("cuda:0")):
            model = build()
            self.assertEqual((model.group_count, model.k, model.rank_multiplier, model.rounds), (5, 1, 64, 15))
            self.assertEqual(FIXED["network_epochs"], 10)
            with self.assertRaises(ValueError):
                build(k=0)
            with self.assertRaises(ValueError):
                model.fit([np.ones((3, 2))], np.zeros((3, 2)))
            with self.assertRaises(RuntimeError):
                model.predict_proba([np.ones((3, 2))])

    def test_cuda_and_serialization(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA integration check requires an available device")
        from smoke_test import run
        self.assertTrue(run("cuda:0")["passed"])


if __name__ == "__main__":
    unittest.main()
