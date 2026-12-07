"""Shared data, protocol and output utilities. No training occurs on import."""
from pathlib import Path
import csv, hashlib, json, statistics
import numpy as np

ROOT = Path(__file__).resolve().parent
FIXED = dict(group_count=5, k=1, rank_multiplier=64, network_epochs=10, rounds=15)
OUTER_SEED = 42
FOLDS = 5


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_manifest(data_dir):
    manifest = json.loads((Path(data_dir) / "manifest.json").read_text(encoding="utf-8"))
    configs = manifest["configs"]
    if manifest.get("schema_version") != 2 or len(configs) != 55 or {c["id"] for c in configs} != set(range(55)):
        raise ValueError("Expected all 55 registered settings")
    for config in configs:
        if set(config["files"]) != set(config["paths"]):
            raise ValueError("Dataset names, paths and hashes must align")
        if any(Path(path).parts[0] != config["dataset"] for path in config["paths"].values()):
            raise ValueError("Each input must belong to its named dataset directory")
    return manifest


def input_path(data_dir, relative):
    root = Path(data_dir).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("A dataset path must remain inside the data directory")
    return path


def verify_inputs(data_dir, configs):
    inputs = {}
    for config in configs:
        for name, digest in config["files"].items():
            relative = config["paths"][name]
            if relative in inputs and inputs[relative] != digest:
                raise ValueError("Conflicting hashes for a shared dataset file")
            inputs[relative] = digest
    for relative, digest in sorted(inputs.items()):
        path = input_path(data_dir, relative)
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"Missing or modified data array: {path}")
    return len(inputs)


def load_arrays(data_dir, config):
    arrays = {name: np.load(input_path(data_dir, config["paths"][name]), allow_pickle=False)
              for name in config["files"]}
    truth, mask = arrays["true_labels.npy"], arrays["partialY.npy"]
    views = [arrays[f"view{i}.npy"] for i in range(1, config["views"] + 1)]
    if (truth.ndim != 1 or len(truth) != config["n"] or mask.shape != (len(truth), config["classes"])
            or not np.issubdtype(truth.dtype, np.integer)
            or not np.isin(mask, [0, 1]).all() or not mask.any(axis=1).all()
            or truth.min() < 0 or truth.max() >= mask.shape[1]
            or not mask[np.arange(len(truth)), truth].all()):
        raise ValueError("Invalid registered labels or candidates")
    for x, width in zip(views, config["dimensions"]):
        if x.shape != (len(truth), width) or not np.isfinite(x).all():
            raise ValueError("Invalid registered view dimensions or values")
    return views, mask, truth


def source_hashes():
    return {name: sha(ROOT / name) for name in ["api.py", "crofid_cuda.py", "demo.py",
                                                "fold_worker.py", "reproduction.py"]}


def write_csv(path, rows):
    if not rows:
        return
    temporary = Path(path).with_suffix(".csv.tmp")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def collect_results(output, configs, *, verify=True):
    """Re-score newly saved predictions and summarize five independently timed folds."""
    output = Path(output)
    folds, summaries = [], []
    selected = {c["id"] for c in configs}
    for cid in sorted(selected):
        for fold in range(1, 6):
            directory = output / "folds" / f"s{cid:02d}_f{fold}"
            if not (directory / "receipt.json").exists():
                continue
            if verify:
                for name, digest in json.loads((directory / "receipt.json").read_text()).items():
                    if Path(name).name != name or sha(directory / name) != digest:
                        raise ValueError("Result receipt mismatch")
            record = json.loads((directory / "result.json").read_text())
            correct = record["correct"]
            if verify:
                with np.load(directory / "predictions.npz", allow_pickle=False) as p:
                    correct = int(np.count_nonzero(p["prediction"] == p["truth"]))
                    if (correct != record["correct"] or not np.array_equal(p["prediction"], p["confidence"].argmax(1))
                            or not np.isfinite(p["confidence"]).all() or not np.allclose(p["confidence"].sum(1), 1)):
                        raise ValueError("Saved prediction scoring mismatch")
            c = record["setting"]
            folds.append(dict(setting_id=cid, dataset=c["dataset"], table=c["table"],
                              r=c.get("r", ""), p=c.get("p", ""), views=c["views"], fold=fold,
                              model_seed=record["model_seed"], accuracy_percent=100 * correct / record["n_test"],
                              correct=correct, n_train=record["n_train"], n_test=record["n_test"],
                              train_seconds=record["train_seconds"], test_seconds=record["test_seconds"],
                              device=record["environment"]["device"], gpu=record["environment"]["gpu"],
                              peak_gpu_bytes=record["peak_gpu_bytes"]))
        rows = [r for r in folds if r["setting_id"] == cid]
        if len(rows) == 5:
            def values(key): return [r[key] for r in rows]
            c = next(c for c in configs if c["id"] == cid)
            summaries.append(dict(setting_id=cid, dataset=c["dataset"], table=c["table"],
                                  r=c.get("r", ""), p=c.get("p", ""), views=c["views"], folds=5,
                                  accuracy_mean_percent=statistics.mean(values("accuracy_percent")),
                                  accuracy_sd_percent=statistics.stdev(values("accuracy_percent")),
                                  train_mean_seconds=statistics.mean(values("train_seconds")),
                                  train_sd_seconds=statistics.stdev(values("train_seconds")),
                                  train_sum_seconds=sum(values("train_seconds")),
                                  test_mean_seconds=statistics.mean(values("test_seconds")),
                                  test_sd_seconds=statistics.stdev(values("test_seconds")),
                                  test_sum_seconds=sum(values("test_seconds"))))
    write_csv(output / "folds.csv", folds)
    write_csv(output / "summary.csv", summaries)
    result = dict(completed_folds=len(folds), expected_folds=len(configs) * 5,
                  completed_settings=len(summaries), expected_settings=len(configs),
                  summaries=summaries)
    write_json(output / "summary.json", result)
    return result
