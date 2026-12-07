"""Small synthetic check; its scores are not paper dataset results."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
import argparse, json, tempfile
from pathlib import Path
import numpy as np
import torch
from api import build, load_predictor


def run(device="cuda:0"):
    torch.set_num_threads(1)
    rng = np.random.default_rng(2026)
    views = [rng.normal(size=(80, 7)), rng.normal(size=(80, 5))]
    truth = np.arange(80) % 4
    candidates = np.eye(4, dtype=bool)[truth] | (rng.random((80, 4)) < .3)
    model = build(seed=43, device=device).fit([x[:60] for x in views], candidates[:60])
    query = [x[60:] for x in views]
    probabilities = model.predict_proba(query)
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(1), 1)
    assert np.allclose(model.soft_labels_.sum(1), 1) and not model.soft_labels_[~candidates[:60]].any()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.npz"
        model.save_predictor(path)
        restored = load_predictor(path, device=device)
        error = float(np.max(np.abs(probabilities - restored.predict_proba(query))))
        assert error < 1e-12
    report = dict(passed=True, kind="synthetic_only", device=str(model.device),
                  gpu=torch.cuda.get_device_name(model.device),
                  fixed_k=model.k, fixed_Omega=model.group_count, fixed_rank_multiplier=model.rank_multiplier,
                  serialization_probability_error=error)
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args().device)
