"""One-command reproduction of all 55 settings / 275 fits. See README.md."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
from pathlib import Path
import argparse, concurrent.futures, datetime, json, queue, subprocess, sys, threading, uuid
from reproduction import ROOT, FIXED, OUTER_SEED, FOLDS, load_manifest, verify_inputs, source_hashes, write_json, sha, collect_results


def choose_settings(configs, datasets=None, settings=None):
    if datasets is not None:
        unknown = set(datasets) - {c["dataset"] for c in configs}
        if unknown:
            raise ValueError(f"Unknown datasets: {sorted(unknown)}")
        selected = [c for c in configs if c["dataset"] in datasets]
    elif settings is not None:
        if set(settings) - {c["id"] for c in configs}:
            raise ValueError("Setting IDs must be between 0 and 54")
        selected = [c for c in configs if c["id"] in settings]
    else:
        selected = list(configs)
    if not selected:
        raise ValueError("Select at least one registered setting")
    return selected


def run(args):
    if args.smoke_test:
        return subprocess.call([sys.executable, str(ROOT / "smoke_test.py"), "--device", args.devices[0]])
    data_dir = args.data_dir.resolve()
    manifest = load_manifest(data_dir)
    existing = None
    if args.resume:
        output = args.resume.resolve()
        existing = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
        if args.settings is None and args.datasets is None:
            args.settings = existing["setting_ids"]
    selected = choose_settings(manifest["configs"], args.datasets, args.settings)
    count = verify_inputs(data_dir, selected)
    print(f"Verified {count} input arrays; selected {len(selected)} settings, {len(selected) * FOLDS} fits.", flush=True)
    if args.validate_only:
        print("Dataset inventory passed. No training was run.")
        return 0
    from api import resolve_device
    devices = [str(resolve_device(d)) for d in args.devices]
    if len(set(devices)) != len(devices):
        raise ValueError("Each device may appear once; one fit per device is allowed")
    protocol = dict(artifact="CroFiD CUDA fixed-parameter reproduction", fixed_parameters=FIXED,
                    other_fixed_parameters=dict(lambda_quantile=.9, J0=5, J=2, learning_rate=.001),
                    outer_folds=FOLDS, outer_seed=OUTER_SEED, model_seeds=[43, 44, 45, 46, 47],
                    view_seed_rule="model_seed + 1009 * (one_based_view_index)",
                    source_sha256=source_hashes(), manifest_sha256=sha(data_dir / "manifest.json"),
                    setting_ids=[c["id"] for c in selected], devices=devices,
                    timing="CUDA-synchronized full fit and full predict_proba wall time; excludes imports, I/O, hashing, splitting, output serialization and scoring",
                    concurrency="One isolated fold process per device; no trained-model or fitted-kernel reuse between folds")
    if existing:
        for key in ["fixed_parameters", "outer_folds", "outer_seed", "model_seeds", "source_sha256", "manifest_sha256", "setting_ids"]:
            if existing[key] != protocol[key]:
                raise ValueError(f"Cannot resume: {key} differs from the original run")
        protocol = existing
        print("Resuming: completed folds and their measured times are retained.", flush=True)
    else:
        if args.output:
            output = args.output.resolve()
            if output.exists() and any(output.iterdir()):
                raise FileExistsError("Use an empty output directory, or --resume for an existing run")
        else:
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            output = ROOT / "data/results" / (stamp + "_" + uuid.uuid4().hex[:6])
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "protocol.json", protocol)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    pending = queue.Queue()
    for config in selected:
        for fold in range(1, 6):
            if not (output / "folds" / f"s{config['id']:02d}_f{fold}" / "receipt.json").exists():
                pending.put((config, fold))
    print(f"Output: {output}\nPending fits: {pending.qsize()}; devices: {', '.join(devices)}", flush=True)
    stop, lock, failures = threading.Event(), threading.Lock(), []
    def device_loop(device):
        while not stop.is_set():
            try:
                config, fold = pending.get_nowait()
            except queue.Empty:
                return
            log = logs / f"s{config['id']:02d}_f{fold}.log"
            command = [sys.executable, "-u", str(ROOT / "fold_worker.py"), "--setting", str(config["id"]),
                       "--fold", str(fold), "--data-dir", str(data_dir), "--output", str(output), "--device", device]
            with log.open("ab") as handle:
                status = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT).returncode
            with lock:
                if status:
                    failures.append(dict(setting=config["id"], fold=fold, log=str(log), exit_code=status))
                    stop.set()
                    print(f"Failed setting {config['id']} fold {fold}; inspect {log}", flush=True)
                else:
                    print(f"Completed {config['dataset']} setting {config['id']} fold {fold} on {device}", flush=True)
                collect_results(output, selected, verify=False)
            pending.task_done()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(device_loop, devices))
    result = collect_results(output, selected)
    if failures:
        write_json(output / "failures.json", failures)
        return 1
    if result["completed_folds"] != result["expected_folds"]:
        raise RuntimeError("Incomplete result set; see the output directory")
    print(f"Finished {result['completed_settings']} settings / {result['completed_folds']} fits.", flush=True)
    print(f"Summary: {output / 'summary.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--datasets", nargs="+", help="Registered names; omit to run all 11 datasets / 55 settings")
    group.add_argument("--settings", nargs="+", type=int, help="Registered IDs 0..54; each selected setting runs all five folds")
    parser.add_argument("--devices", nargs="+", default=["cuda:0"], help="CUDA devices, for example cuda:0 or cuda:0 cuda:1")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/datasets")
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--output", type=Path, help="An empty result directory; default is a fresh data/results run")
    outputs.add_argument("--resume", type=Path, help="Resume incomplete folds after validating protocol and source hashes")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validate-only", action="store_true", help="Verify arrays and inventory without training")
    modes.add_argument("--smoke-test", action="store_true", help="Synthetic API, serialization and device check only")
    sys.exit(run(parser.parse_args()))
