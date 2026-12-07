"""Isolated end-to-end fit for one registered setting and one outer fold."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
from pathlib import Path
import argparse, importlib.metadata, json, platform, time, warnings
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from api import build, resolve_device
from reproduction import ROOT, FIXED, OUTER_SEED, write_json, sha, load_manifest, load_arrays, source_hashes


def run(args):
    output = Path(args.output).resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    if protocol["source_sha256"] != source_hashes() or protocol["fixed_parameters"] != FIXED:
        raise ValueError("Source or fixed parameters changed during the run")
    manifest = load_manifest(args.data_dir)
    if sha(Path(args.data_dir) / "manifest.json") != protocol["manifest_sha256"]:
        raise ValueError("Data manifest changed during the run")
    setting = next(c for c in manifest["configs"] if c["id"] == args.setting)
    directory = output / "folds" / f"s{args.setting:02d}_f{args.fold}"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "receipt.json").exists():
        return
    views, candidates, truth = load_arrays(args.data_dir, setting)
    with warnings.catch_warnings(record=True) as caught:
        train_ids, test_ids = list(StratifiedKFold(5, shuffle=True, random_state=OUTER_SEED)
                                  .split(np.zeros(len(truth)), truth))[args.fold - 1]
    train = [x[train_ids] for x in views]
    query = [x[test_ids] for x in views]
    mask = candidates[train_ids]
    device = resolve_device(args.device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_seed = OUTER_SEED + args.fold
    model = build(seed=model_seed, device=str(device), **FIXED)
    warm = torch.eye(8, dtype=torch.float64, device=device)
    torch.linalg.cholesky(warm)
    del warm
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    model.fit(train, mask)
    torch.cuda.synchronize(device)
    train_seconds = time.perf_counter() - start
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    confidence = model.predict_proba(query)
    torch.cuda.synchronize(device)
    test_seconds = time.perf_counter() - start
    prediction = confidence.argmax(axis=1)
    if not np.isfinite(confidence).all() or (confidence < 0).any() or not np.allclose(confidence.sum(1), 1):
        raise ArithmeticError("Invalid query probabilities")
    soft = model.soft_labels_
    if not np.allclose(soft.sum(1), 1) or soft[~mask.astype(bool)].any():
        raise ArithmeticError("Candidate-simplex constraint failed")
    np.savez_compressed(directory / "splits.npz", outer_train=train_ids, outer_test=test_ids)
    np.savez_compressed(directory / "predictions.npz", index=test_ids, truth=truth[test_ids],
                        prediction=prediction, confidence=confidence, soft_labels=soft,
                        group_id=model.group_id_, view_weights=model.view_weights())
    write_json(directory / "kernel_diagnostics.json", model.kernel_diagnostics_)
    write_json(directory / "adaptation_trace.json", model.adaptation_trace_)
    correct = int(np.count_nonzero(prediction == truth[test_ids]))
    environment = dict(device=str(device), gpu=torch.cuda.get_device_name(device),
                       python=platform.python_version(), platform=platform.platform(),
                       versions={name: importlib.metadata.version(name) for name in ["numpy", "scipy", "scikit-learn", "torch"]},
                       cuda_runtime=torch.version.cuda, dtype="float64", tf32=False,
                       torch_threads=torch.get_num_threads())
    result = dict(setting=setting, fold=args.fold, model_seed=model_seed, fixed_parameters=FIXED,
                  outer_seed=OUTER_SEED, n_train=len(train_ids), n_test=len(test_ids), correct=correct,
                  accuracy=correct / len(test_ids), train_seconds=train_seconds, test_seconds=test_seconds,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(device),
                  environment=environment,
                  source_sha256=protocol["source_sha256"], protocol_sha256=sha(output / "protocol.json"),
                  data_sha256=setting["files"], split_warnings=[str(w.message) for w in caught])
    write_json(directory / "result.json", result)
    names = ["splits.npz", "predictions.npz", "kernel_diagnostics.json", "adaptation_trace.json", "result.json"]
    write_json(directory / "receipt.json", {name: sha(directory / name) for name in names})
    print(json.dumps(dict(setting=args.setting, dataset=setting["dataset"], fold=args.fold,
                          accuracy_percent=100 * result["accuracy"], train_seconds=train_seconds,
                          test_seconds=test_seconds)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", type=int, required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True)
    run(parser.parse_args())
