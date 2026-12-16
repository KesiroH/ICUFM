#!/usr/bin/env python3
"""Run all main-comparison models on the shared public patient partitions."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v30_config import (  # noqa: E402
    LOG_ROOT, OUTPUT_ROOT, PRETRAIN_CHECKPOINT, REPO_ROOT, SEED, SPLIT_ROOT,
    build_downstream_units, unit_to_dict,
)


PYTHON_BIN = Path(
    os.environ.get("ICUFM_PYTHON_BIN")
    or os.environ.get("EHRFM_PYTHON_BIN", sys.executable)
)
TORCHRUN_BIN = Path(
    os.environ.get("ICUFM_TORCHRUN_BIN")
    or os.environ.get("EHRFM_TORCHRUN_BIN", PYTHON_BIN.with_name("torchrun"))
)
CPU_MODELS = frozenset({"mlp", "logreg"})
NN_MODELS = frozenset({"ehrfm", "gru", "transformer"})


def sha256_file(path, block_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def patient_partitions(unit):
    return SPLIT_ROOT / f"{unit.database}_patient_partitions_seed{SEED}.pkl"


def data_path(unit):
    return (REPO_ROOT / unit.data_relpath).resolve()


def command_for(unit, gpus, nproc, batch_size=32):
    save_base = OUTPUT_ROOT / ".staging" / unit.unit_id.replace("/", "__")
    common = [
        "--dataset", unit.dataset, "--data_path", str(data_path(unit)),
        "--seed", str(unit.seed), "--few_shot_ratio", "1.0",
        "--save_dir", str(save_base), "--public_max_tokens", "1024",
        "--public_patient_partitions", str(patient_partitions(unit)),
    ]
    if unit.landmark_hours is not None:
        common.extend(("--public_landmark_hours", str(unit.landmark_hours)))

    if unit.model in CPU_MODELS:
        return [
            str(PYTHON_BIN), str(REPO_ROOT / "main_classicml_renmin.py"),
            "--model", unit.model, *common, "--feature_mode", "count",
            "--min_support", "10", "--min_items", "5",
            "--max_tokens", "1024",
        ], {"CUDA_VISIBLE_DEVICES": ""}, save_base

    command = [
        str(TORCHRUN_BIN), "--nproc_per_node", str(nproc),
        "--master_port", str(40000 + zlib.crc32(unit.unit_id.encode()) % 1000),
        str(REPO_ROOT / "main_finetune_renmin.py"),
        "--model", unit.model, *common, "--batch_size", str(batch_size),
        "--epochs", "25", "--freeze_epochs", "15",
        "--optimizer", "adamw", "--weight_decay", "0.01",
        "--grad_clip", "1.0", "--early_stop_patience", "5",
        "--dropout", "0.3", "--attn_dropout", "0.1",
        "--label_smoothing", "0.1", "--max_len", "1024",
    ]
    if unit.model == "ehrfm":
        command.extend((
            "--train", str(PRETRAIN_CHECKPOINT), "--lr", "0.0001",
            "--d_model", "256", "--num_layers", "12",
            "--num_heads", "8",
        ))
    elif unit.model == "gru":
        command.extend(("--lr", "0.0005", "--d_model", "32",
                        "--gru_layers", "1"))
    elif unit.model == "transformer":
        command.extend(("--lr", "0.0001", "--d_model", "32",
                        "--num_layers", "2", "--num_heads", "4"))
    else:
        raise ValueError(unit.model)
    return command, {
        "CUDA_VISIBLE_DEVICES": gpus,
        "ICUFM_EMBED_MODEL_PATH": str(REPO_ROOT / "Qwen3-Embedding-0.6B"),
        "EHRFM_EMBED_MODEL_PATH": str(REPO_ROOT / "Qwen3-Embedding-0.6B"),
    }, save_base


def staging_leaf(unit, save_base):
    return Path(save_base) / unit.dataset / unit.model / str(unit.seed)


def required_files(unit):
    if unit.model in CPU_MODELS:
        return ("training.log", f"{unit.model}_model.pkl",
                "feature_names.json", "params.json")
    return ("training.log", "checkpoint-prc.pth", "checkpoint-last.pth")


def destination(unit):
    return OUTPUT_ROOT / unit.output_relpath


def complete_marker_valid(unit):
    target = destination(unit)
    marker = target / "complete.json"
    if not marker.is_file():
        return False
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
        if payload.get("data_sha256") != sha256_file(data_path(unit)):
            return False
        if payload.get("patient_partitions_sha256") != sha256_file(
            patient_partitions(unit)
        ):
            return False
        if unit.model == "ehrfm" and payload.get("pretrain_checkpoint_sha256") != sha256_file(
            PRETRAIN_CHECKPOINT
        ):
            return False
        return all(
            (target / name).is_file()
            and payload.get("files", {}).get(name) == sha256_file(target / name)
            for name in required_files(unit)
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def promote(unit, source, command, environment):
    target = destination(unit)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        archive = OUTPUT_ROOT / "incomplete_archive" / (
            unit.unit_id.replace("/", "__") + f"__{int(time.time())}"
        )
        archive.parent.mkdir(parents=True, exist_ok=True)
        os.replace(target, archive)
    os.replace(source, target)
    code_files = [REPO_ROOT / "dataset/pretrain_mortality.py"]
    if unit.model in CPU_MODELS:
        code_files.extend((
            REPO_ROOT / "main_classicml_renmin.py",
            REPO_ROOT / "models/count_features.py",
            REPO_ROOT / "models/tabular_features.py",
        ))
    else:
        code_files.extend((
            REPO_ROOT / "main_finetune_renmin.py",
            REPO_ROOT / "dataset/dataloader.py",
        ))
    atomic_json(target / "complete.json", {
        "schema_version": 1, "status": "complete",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "unit": unit_to_dict(unit), "command": command,
        "environment": environment,
        "data_sha256": sha256_file(data_path(unit)),
        "patient_partitions_sha256": sha256_file(patient_partitions(unit)),
        "pretrain_checkpoint_sha256": (
            sha256_file(PRETRAIN_CHECKPOINT) if unit.model == "ehrfm" else None
        ),
        "files": {name: sha256_file(target / name) for name in required_files(unit)},
        "code_sha256": {
            str(path.relative_to(REPO_ROOT)): sha256_file(path)
            for path in code_files
        },
    })


def run_unit(unit, gpus, nproc, batch_size):
    if complete_marker_valid(unit):
        print(f"SKIP {unit.unit_id}", flush=True)
        return True
    command, overrides, save_base = command_for(
        unit, gpus, nproc, batch_size
    )
    leaf = staging_leaf(unit, save_base)
    if Path(save_base).exists():
        archive = OUTPUT_ROOT / "incomplete_archive" / (
            unit.unit_id.replace("/", "__") + f"_staging__{int(time.time())}"
        )
        archive.parent.mkdir(parents=True, exist_ok=True)
        os.replace(save_base, archive)
    environment = os.environ.copy()
    environment.update(overrides)
    log_path = LOG_ROOT / f"downstream_{unit.unit_id.replace('/', '__')}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"START {unit.unit_id}", flush=True)
    with log_path.open("a", encoding="utf-8") as handle:
        completed = subprocess.run(
            command, cwd=REPO_ROOT, env=environment, stdout=handle,
            stderr=subprocess.STDOUT, check=False,
        )
    if completed.returncode or not all((leaf / name).is_file() for name in required_files(unit)):
        print(f"FAIL {unit.unit_id} rc={completed.returncode}", flush=True)
        return False
    promote(unit, leaf, command, overrides)
    try:
        Path(save_base).rmdir()
    except OSError:
        pass
    print(f"DONE {unit.unit_id}", flush=True)
    return True


def write_manifest(units, gpus, nproc, batch_size):
    if not PRETRAIN_CHECKPOINT.is_file():
        raise FileNotFoundError(f"Missing formal pretraining checkpoint: {PRETRAIN_CHECKPOINT}")
    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": SEED, "units": [unit_to_dict(unit) for unit in units],
        "pretrain_checkpoint": str(PRETRAIN_CHECKPOINT),
        "pretrain_checkpoint_sha256": sha256_file(PRETRAIN_CHECKPOINT),
        "split_manifest_sha256": sha256_file(SPLIT_ROOT / "split_manifest.json"),
        "gpus": gpus, "nproc": nproc, "batch_size_per_rank": batch_size,
    }
    atomic_json(OUTPUT_ROOT / "downstream_manifest.json", payload)


def parse_args():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--status", action="store_true")
    action.add_argument("--run", action="store_true")
    parser.add_argument("--only-dataset")
    parser.add_argument("--only-model", choices=tuple(NN_MODELS | CPU_MODELS))
    parser.add_argument("--gpus", default=os.environ.get("GPUS", "1,3,4,5"))
    parser.add_argument("--nproc", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cpu-jobs", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    units = build_downstream_units()
    if args.only_dataset:
        units = [unit for unit in units if unit.dataset == args.only_dataset]
    if args.only_model:
        units = [unit for unit in units if unit.model == args.only_model]
    if not units:
        raise ValueError("No matching downstream units")
    if args.dry_run:
        for unit in units:
            command, _, _ = command_for(unit, args.gpus, args.nproc, args.batch_size)
            print(f"[DRY] {unit.unit_id}: {' '.join(command)}")
        return 0
    if args.status:
        completed = sum(complete_marker_valid(unit) for unit in units)
        print(json.dumps({
            "selected": len(units), "complete": completed,
            "missing": len(units) - completed,
        }, indent=2))
        return 0
    write_manifest(build_downstream_units(), args.gpus, args.nproc, args.batch_size)
    cpu_units = [unit for unit in units if unit.model in CPU_MODELS]
    gpu_units = [unit for unit in units if unit.model in NN_MODELS]
    failures = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, args.cpu_jobs)
    ) as executor:
        futures = {
            executor.submit(
                run_unit, unit, args.gpus, args.nproc, args.batch_size
            ): unit for unit in cpu_units
        }
        for unit in gpu_units:
            if not run_unit(unit, args.gpus, args.nproc, args.batch_size):
                failures.append(unit.unit_id)
        for future, unit in futures.items():
            if not future.result():
                failures.append(unit.unit_id)
    atomic_json(OUTPUT_ROOT / "downstream_status.json", {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "selected": len(units), "failures": failures,
    })
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
