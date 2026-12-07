"""CUDA-first public API for the fixed-parameter CroFiD reproduction artifact."""
from pathlib import Path
import numpy as np
import torch
import crofid_cuda as backend


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def resolve_device(device="cuda:0"):
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("A CUDA device is required, for example cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install CUDA-enabled PyTorch and check the NVIDIA driver.")
    index = 0 if device.index is None else device.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is not available")
    return torch.device("cuda", index)


class CroFiD:
    def __init__(self, rounds=15, seed=42, k=1, *, network_epochs=10,
                 group_count=5, rank_multiplier=64, device="cuda:0"):
        self.rounds = _positive(rounds, "rounds")
        self.k = _positive(k, "k")
        self.network_epochs = _positive(network_epochs, "network_epochs")
        self.group_count = _positive(group_count, "group_count")
        self.rank_multiplier = _positive(rank_multiplier, "rank_multiplier")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        self.seed = int(seed)
        self.device = resolve_device(device)

    def fit(self, views, candidates):
        mask = np.asarray(candidates)
        if (mask.ndim != 2 or min(mask.shape) < 1 or not np.isin(mask, [0, 1]).all()
                or not mask.any(axis=1).all() or not views):
            raise ValueError("Expected aligned views and a nonempty binary candidate matrix")
        arrays = [np.asarray(x) for x in views]
        if any(x.ndim != 2 or x.shape[0] != len(mask) or x.shape[1] < 1
               or not np.isfinite(x).all() for x in arrays):
            raise ValueError("Training views must be finite, nonempty matrices with aligned rows")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.no_grad():
            self._model = backend.fit(arrays, mask, seed=self.seed, device=str(self.device),
                                      epochs=self.network_epochs, k=self.k, rounds=self.rounds,
                                      group_count=self.group_count, rank_multiplier=self.rank_multiplier)
        return self

    def _fitted(self):
        if not hasattr(self, "_model"):
            raise RuntimeError("Fit or load a model before prediction")

    def predict_proba(self, views):
        self._fitted()
        arrays = [np.asarray(x) for x in views]
        if len(arrays) != len(self._model.views) or not arrays:
            raise ValueError("Supply the same ordered views used for fitting")
        n = len(arrays[0])
        if any(x.ndim != 2 or x.shape != (n, len(v.center)) or not np.isfinite(x).all()
               for x, v in zip(arrays, self._model.views)):
            raise ValueError("Invalid query dimensions or values")
        with torch.no_grad():
            return self._model.predict(arrays)

    def predict(self, views):
        return self.predict_proba(views).argmax(axis=1)

    def view_weights(self):
        self._fitted()
        return self._model.fit["weights"].detach().cpu().numpy().copy()

    def __getattr__(self, name):
        names = {"weights_": "weights", "coefficients_": "coefficients",
                 "soft_labels_": "soft_labels", "external_evidence_": "external_evidence",
                 "group_weights_": "group_weights", "group_id_": "group_id",
                 "adaptation_trace_": "adaptation_trace", "kernel_diagnostics_": "kernel_diagnostics"}
        if name in names:
            self._fitted()
            value = self._model.fit[names[name]]
            return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
        raise AttributeError(name)

    def save_predictor(self, path):
        """Save the fitted feature transforms and classifier, without pickle."""
        self._fitted()
        values = dict(format=np.array("crofid_cuda_predictor_1"),
                      n_views=np.array(len(self._model.views)),
                      weights=self.view_weights(), coefficients=self.coefficients_)
        for i, view in enumerate(self._model.views):
            for key in ["center", "scale", "w1", "w2", "length_squared", "reference"]:
                value = getattr(view, key)
                values[f"{key}_{i}"] = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
        with Path(path).open("wb") as handle:
            np.savez_compressed(handle, **values)


def build(rounds=15, seed=42, k=1, *, network_epochs=10,
          group_count=5, rank_multiplier=64, device="cuda:0"):
    return CroFiD(rounds, seed, k, network_epochs=network_epochs,
                  group_count=group_count, rank_multiplier=rank_multiplier, device=device)


def load_predictor(path, *, device="cuda:0"):
    model = build(device=device)
    with np.load(path, allow_pickle=False) as data:
        if data["format"].item() != "crofid_cuda_predictor_1":
            raise ValueError("Unsupported predictor format")
        views = []
        for i in range(int(data["n_views"])):
            values = {key: data[f"{key}_{i}"].copy() for key in ["center", "scale", "w1", "w2", "reference"]}
            for key in ["w1", "w2", "reference"]:
                values[key] = backend.tensor(values[key], model.device)
            values["length_squared"] = float(data[f"length_squared_{i}"])
            views.append(backend.View(**values))
        model._model = backend.Model(views, {key: backend.tensor(data[key].copy(), model.device)
                                           for key in ["weights", "coefficients"]})
    return model
