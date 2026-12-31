#!/usr/bin/env python3
"""Build compact caches and run joint pretraining with seed 67736."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v30_config import (  # noqa: E402
    CACHE_ROOT, CANONICAL_DATA, LOG_ROOT, OUTPUT_ROOT, PRETRAIN_ROOT, SEED,
    SPLIT_ROOT, VOCAB_PATH, WINDOW_BY_DATABASE,
)


PYTHON_BIN = Path(
    os.environ.get("ICUFM_PYTHON_BIN")
    or os.environ.get("EHRFM_PYTHON_BIN", sys.executable)
)
TORCHRUN_BIN = Path(
    os.environ.get("ICUFM_TORCHRUN_BIN")
    or os.environ.get("EHRFM_TORCHRUN_BIN", PYTHON_BIN.with_name("torchrun"))
)
PRETRAIN_LEAF = PRETRAIN_ROOT / f"all/{SEED}"
STAGING_BASE = OUTPUT_ROOT / ".staging/pretraining_semantic_grouped_no_untimed_icd"
STAGING_LEAF = STAGING_BASE / f"all/{SEED}"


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


def partition_path(database):
    return SPLIT_ROOT / f"{database}_patient_partitions_seed{SEED}.pkl"


def cache_path(database):
    return CACHE_ROOT / f"{database}_w{WINDOW_BY_DATABASE[database]}.pth"


def cache_command(database):
    return [
        str(PYTHON_BIN), str(REPO_ROOT / "ehrfm_pretrain/build_split_cache_v30.py"),
        "--database", database,
        "--data-path", str(REPO_ROOT / CANONICAL_DATA[database]),
        "--patient-partitions", str(partition_path(database)),
        "--window", str(WINDOW_BY_DATABASE[database]),
        "--max-len", "1024",
        "--output", str(cache_path(database)),
    ]


def pretrain_command(gpus, nproc, batch_size, resume=None):
    gpu_ids = [item.strip() for item in gpus.split(",") if item.strip()]
    if nproc <= 0 or batch_size <= 0:
        raise ValueError("nproc and per-rank batch size must be positive integers")
    if len(gpu_ids) != nproc:
        raise ValueError(
            f"Visible GPU count must equal nproc; actual {len(gpu_ids)} != {nproc}"
        )
    command = [
        str(TORCHRUN_BIN), "--nproc_per_node", str(nproc),
        "--master_port", "39130",
        str(REPO_ROOT / "ehrfm_pretrain/main_pretrain.py"),
        "--dataset", "all", "--epochs", "50",
        "--lr", "0.0002", "--seed", str(SEED),
        "--batch_size", str(batch_size), "--dropout", "0.1",
        "--embed_size", "1024", "--d_model", "256",
        "--num_layers", "12", "--num_heads", "8",
        "--max_len", "1024", "--augment_ratio", "0.25",
        "--cat_mask_ratio", "0.25", "--cat_loss_weight", "0.25",
        "--block_mask_ratio", "0.25", "--window", "336",
        "--cache_mimiciii", str(cache_path("mimiciii")),
        "--cache_mimiciv", str(cache_path("mimiciv")),
        "--cache_eicu", str(cache_path("eicu")),
        "--early_stop_patience", "0",
        "--vocab_path", str(VOCAB_PATH),
        "--save_dir", str(STAGING_BASE),
    ]
    if resume is not None:
        command.extend(("--resume", str(resume)))
    return command, {
        "CUDA_VISIBLE_DEVICES": gpus,
        "ICUFM_EMBED_MODEL_PATH": str(REPO_ROOT / "Qwen3-Embedding-0.6B"),
        "EHRFM_EMBED_MODEL_PATH": str(REPO_ROOT / "Qwen3-Embedding-0.6B"),
    }


def cache_is_valid(database):
    path = cache_path(database)
    sidecar = path.with_suffix(".json")
    if not (path.is_file() and sidecar.is_file() and partition_path(database).is_file()):
        return False
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        return (
            payload.get("seed") == SEED
            and payload.get("cache_sha256") == sha256_file(path)
            and payload.get("patient_partitions_sha256")
            == sha256_file(partition_path(database))
            and payload.get("data_sha256")
            == sha256_file(REPO_ROOT / CANONICAL_DATA[database])
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def checkpoint_is_valid(path, expected_epoch=None):
    path = Path(path)
    if not path.is_file():
        return False
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    if expected_epoch is not None and int(payload.get("epoch", -1)) != expected_epoch:
        return False
    args = payload.get("args") or {}
    return (
        int(args.get("seed", -1)) == SEED
        and int(args.get("epochs", -1)) == 50
        and float(args.get("block_mask_ratio", -1)) == 0.25
        and float(args.get("cat_loss_weight", -1)) == 0.25
    )


def pretraining_is_complete():
    marker = PRETRAIN_LEAF / "complete.json"
    best = PRETRAIN_LEAF / "checkpoint-best.pth"
    last = PRETRAIN_LEAF / "checkpoint-last.pth"
    if not (marker.is_file() and checkpoint_is_valid(best)
            and checkpoint_is_valid(last, expected_epoch=50)):
        return False
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
        return (
            payload.get("files", {}).get("checkpoint-best.pth") == sha256_file(best)
            and payload.get("files", {}).get("checkpoint-last.pth") == sha256_file(last)
        )
    except (OSError, json.JSONDecodeError):
        return False


def write_run_manifest(gpus, nproc, batch_size):
    split_manifest = SPLIT_ROOT / "split_manifest.json"
    filter_manifests = {
        database: (REPO_ROOT / CANONICAL_DATA[database]).with_suffix(
            ".manifest.json"
        )
        for database in ("mimiciii", "mimiciv")
    }
    command, environment = pretrain_command(gpus, nproc, batch_size)
    inputs = {
        str(path): sha256_file(REPO_ROOT / path)
        for path in CANONICAL_DATA.values()
    }
    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "v3.0_public_split67736",
        "purpose": (
            "Globally remove 2594 cross-release matched patients from MIMIC-III; remove untimed ICD tokens from MIMIC-III/IV; "
            "all three databases share pretraining/downstream "
            "seed-67736 explicit patient partitions."
        ),
        "split_seed": SEED, "pretraining_seed": SEED,
        "downstream_seed": SEED,
        "mimiciii_excluded_patients": 2594,
        "input_sha256": inputs,
        "split_manifest_sha256": sha256_file(split_manifest),
        "untimed_icd_filter_manifest_sha256": {
            database: sha256_file(path)
            for database, path in filter_manifests.items()
        },
        "pretraining": {
            "corpus": ["MIMIC-III", "MIMIC-IV", "eICU"],
            "representation": "semantic",
            "masking": "timestamp-grouped",
            "epochs": 50, "optimizer": "Adam",
            "learning_rate": 0.0002,
            "world_size": nproc,
            "batch_size_per_rank": batch_size,
            "global_batch_size": nproc * batch_size,
            "command": command, "environment": environment,
            "official_checkpoint_rule": "minimum validation reconstruction loss",
        },
        "time_origin_policy": (
            "The frozen protocol uses hospital-admission reference times for MIMIC-III and MIMIC-IV, and "
            "native ICU-admission offsets for eICU, without constructing an extra eICU 48h landmark cohort."
        ),
        "code_sha256": {
            str(path.relative_to(REPO_ROOT)): sha256_file(path)
            for path in (
                REPO_ROOT / "ehrfm_pretrain/main_pretrain.py",
                REPO_ROOT / "ehrfm_pretrain/build_split_cache_v30.py",
                REPO_ROOT / "ehrfm_pretrain/dataset/dataloader.py",
                REPO_ROOT / "ehrfm_pretrain/models/ehrfm.py",
                REPO_ROOT / "dataset/pretrain_mortality.py",
                REPO_ROOT / "renmin_more_time.py",
                SCRIPT_DIR / "v30_config.py",
                SCRIPT_DIR / "pretrain_v3.0.py",
            )
        },
    }
    atomic_json(OUTPUT_ROOT / "run_manifest.json", payload)
    return payload


def run_logged(command, cwd, environment, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        completed = subprocess.run(
            command, cwd=cwd, env=environment, stdout=handle,
            stderr=subprocess.STDOUT, check=False,
        )
    return completed.returncode


def promote_pretraining(command, environment, nproc, batch_size):
    if not checkpoint_is_valid(STAGING_LEAF / "checkpoint-last.pth", expected_epoch=50):
        raise RuntimeError("Pretraining did not produce a valid epoch-50 checkpoint-last.pth")
    if not checkpoint_is_valid(STAGING_LEAF / "checkpoint-best.pth"):
        raise RuntimeError("Pretraining did not produce a valid checkpoint-best.pth")
    if PRETRAIN_LEAF.exists():
        archive = OUTPUT_ROOT / "incomplete_archive" / (
            f"pretraining_semantic_grouped_no_untimed_icd_{int(time.time())}"
        )
        archive.parent.mkdir(parents=True, exist_ok=True)
        os.replace(PRETRAIN_LEAF, archive)
    PRETRAIN_LEAF.parent.mkdir(parents=True, exist_ok=True)
    os.replace(STAGING_LEAF, PRETRAIN_LEAF)
    split_manifest = SPLIT_ROOT / "split_manifest.json"
    cache_sidecars = {
        database: cache_path(database).with_suffix(".json")
        for database in ("mimiciii", "mimiciv", "eicu")
    }
    files = {
        name: sha256_file(PRETRAIN_LEAF / name)
        for name in ("training.log", "checkpoint-best.pth", "checkpoint-last.pth")
    }
    best_payload = torch.load(
        PRETRAIN_LEAF / "checkpoint-best.pth", map_location="cpu",
        weights_only=False,
    )
    last_payload = torch.load(
        PRETRAIN_LEAF / "checkpoint-last.pth", map_location="cpu",
        weights_only=False,
    )
    atomic_json(PRETRAIN_LEAF / "complete.json", {
        "schema_version": 1, "status": "complete",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "seed": SEED, "epochs": 50,
        "best_validation_epoch": int(best_payload["epoch"]),
        "optimizer_steps": int(last_payload["optimizer_steps"]),
        "processed_events_per_rank": int(last_payload["processed_events_per_rank"]),
        "world_size": nproc,
        "batch_size_per_rank": batch_size,
        "global_batch_size": nproc * batch_size,
        "split_manifest_sha256": sha256_file(split_manifest),
        "cache_sidecar_sha256": {
            database: sha256_file(path) for database, path in cache_sidecars.items()
        },
        "command": command, "environment": environment,
        "files": files,
    })
    for directory in (STAGING_BASE, STAGING_BASE.parent):
        try:
            directory.rmdir()
        except OSError:
            pass


def parse_args():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--status", action="store_true")
    action.add_argument("--run", action="store_true")
    parser.add_argument("--segment", choices=("cache", "pretraining", "all"),
                        default="all")
    parser.add_argument("--gpus", default=os.environ.get("GPUS", "1,3,4,5"))
    parser.add_argument("--nproc", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main():
    args = parse_args()
    databases = ("mimiciii", "mimiciv", "eicu")
    command, overrides = pretrain_command(
        args.gpus, args.nproc, args.batch_size
    )
    if args.dry_run:
        if args.segment in {"cache", "all"}:
            for database in databases:
                print(f"[DRY][CACHE] {database}: {' '.join(cache_command(database))}")
        if args.segment in {"pretraining", "all"}:
            print(f"[DRY][PRETRAIN] {' '.join(command)}")
        return 0
    if args.status:
        print(json.dumps({
            "caches": {database: cache_is_valid(database) for database in databases},
            "pretraining_complete": pretraining_is_complete(),
            "staging_epoch": (
                int(torch.load(
                    STAGING_LEAF / "checkpoint-last.pth", map_location="cpu",
                    weights_only=False,
                ).get("epoch", -1))
                if (STAGING_LEAF / "checkpoint-last.pth").is_file() else None
            ),
        }, indent=2))
        return 0

    split_manifest = SPLIT_ROOT / "split_manifest.json"
    if not split_manifest.is_file():
        raise FileNotFoundError("Missing seed-67736 split_manifest.json")
    write_run_manifest(args.gpus, args.nproc, args.batch_size)
    environment = os.environ.copy()
    if args.segment in {"cache", "all"}:
        for database in databases:
            if cache_is_valid(database):
                print(f"SKIP cache {database}", flush=True)
                continue
            rc = run_logged(
                cache_command(database), REPO_ROOT, environment,
                LOG_ROOT / f"cache_{database}.log",
            )
            if rc or not cache_is_valid(database):
                raise RuntimeError(f"Cache construction failed: {database}, rc={rc}")
            print(f"DONE cache {database}", flush=True)
    if args.segment in {"pretraining", "all"}:
        invalid = [database for database in databases if not cache_is_valid(database)]
        if invalid:
            raise RuntimeError(f"Cache identity check failed: {invalid}")
        if pretraining_is_complete():
            print("SKIP completed pretraining", flush=True)
            return 0
        resume_path = STAGING_LEAF / "checkpoint-last.pth"
        can_resume = checkpoint_is_valid(resume_path)
        if STAGING_LEAF.exists() and not can_resume:
            archive = OUTPUT_ROOT / "incomplete_archive" / (
                f"pretraining_staging_{int(time.time())}"
            )
            archive.parent.mkdir(parents=True, exist_ok=True)
            os.replace(STAGING_LEAF, archive)
        if can_resume:
            command, overrides = pretrain_command(
                args.gpus, args.nproc, args.batch_size, resume=resume_path
            )
            print(f"RESUME pretraining from {resume_path}", flush=True)
        run_environment = environment.copy()
        run_environment.update(overrides)
        rc = run_logged(
            command, REPO_ROOT, run_environment,
            LOG_ROOT / "pretraining_semantic_grouped_no_untimed_icd.log",
        )
        if rc:
            raise RuntimeError(f"Pretraining failed: rc={rc}")
        promote_pretraining(command, overrides, args.nproc, args.batch_size)
        print(f"DONE pretraining {PRETRAIN_LEAF}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
