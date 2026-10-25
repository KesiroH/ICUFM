"""Validate a completed pretraining run and publish its table manifest."""

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from cache_manifest import summarize_cache


COMPLETE_RE = re.compile(
    r"Training complete\. Best val loss: (?P<val>[0-9.]+) "
    r"\(epoch (?P<epoch>[0-9]+), value (?P<value>[0-9.]+), "
    r"cat (?P<cat>[0-9.]+)\)"
)
EXPECTED_TABLE_COUNTS = {
    "patients": 100971,
    "icu_stays": 144289,
    "events": 245641370,
    "window_hours": 336,
}
EXPECTED_DATASET_COUNTS = {
    "mimiciii": {"patients": 35613, "icu_stays": 49856, "events": 59746906},
    "mimiciv": {"patients": 65358, "icu_stays": 94433, "events": 185894464},
}
EXPECTED_COMMAND_OPTIONS = {
    "--dataset": "mimiciii_mimiciv",
    "--window": "336",
    "--lr": "2e-4",
    "--cat_loss_weight": "0.25",
    "--block_mask_ratio": "0.25",
    "--cat_mask_ratio": "0.25",
    "--augment_ratio": "0.25",
    "--epochs": "50",
    "--batch_size": "32",
    "--seed": "3407",
    "--early_stop_patience": "10",
}


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"artifact does not exist: {path}")
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def load_json(path: Path | str) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def atomic_write_json(path: Path | str, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=path.name + ".tmp.", dir=path.parent, text=True
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _require_file_hash(record: dict[str, Any], description: str) -> None:
    path = Path(record.get("path", ""))
    if not path.is_file() or sha256_file(path) != record.get("sha256"):
        raise ValueError(f"{description} hash mismatch")


def _validate_cache_record(name: str, record: dict[str, Any], expected_events: int) -> None:
    _require_file_hash(record, f"cache provenance for {name}")
    try:
        actual = summarize_cache(record["path"])
    except Exception as exc:
        raise ValueError(f"cache payload cannot be loaded for {name}") from exc
    for key in ("path", "bytes", "sha256", "splits", "total_samples", "total_events"):
        if actual.get(key) != record.get(key):
            raise ValueError(f"cache payload summary mismatch for {name}: {key}")
    splits = record.get("splits", {})
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError(f"cache provenance has incomplete splits for {name}")
    total_events = 0
    for split_name, split in splits.items():
        if int(split.get("samples", 0)) <= 0:
            raise ValueError(f"cache split is empty: {name}/{split_name}")
        minimum = int(split.get("min_length", 0))
        maximum = int(split.get("max_length", 0))
        if minimum < 1 or maximum > 1024 or minimum > maximum:
            raise ValueError(f"cache split length is invalid: {name}/{split_name}")
        total_events += int(split.get("events", 0))
    if total_events != expected_events or int(record.get("total_events", 0)) != expected_events:
        raise ValueError(f"cache event count mismatch for {name}")


def preflight(dataset_provenance_path: Path | str, cache_provenance_path: Path | str) -> None:
    dataset = load_json(dataset_provenance_path)
    cache = load_json(cache_provenance_path)
    counts = dataset.get("table_counts", {})
    if counts != EXPECTED_TABLE_COUNTS:
        raise ValueError("dataset provenance table counts do not match the approved dataset")
    if dataset.get("dataset_counts") != EXPECTED_DATASET_COUNTS:
        raise ValueError("dataset provenance per-dataset counts do not match the approved dataset")
    if dataset.get("counts") != {
        "source_patients": 38207, "removed_patients": 2594,
        "output_patients": 35613,
    }:
        raise ValueError("dataset provenance does not remove exactly 2594 MIMIC-III patients")
    if cache.get("window_hours") != 336 or cache.get("max_length") != 1024:
        raise ValueError("cache provenance must use window=336 and max_length=1024")
    if cache.get("dataset_patients") != 100971:
        raise ValueError("cache provenance patient count does not match the approved dataset")
    if cache.get("table_counts") != counts or cache.get("dataset_counts") != EXPECTED_DATASET_COUNTS:
        raise ValueError("cache provenance dataset counts do not match derivative provenance")
    caches = cache.get("caches", {})
    if set(caches) != {"mimiciii", "mimiciv"}:
        raise ValueError("cache provenance must contain MIMIC-III and MIMIC-IV")
    for name, record in caches.items():
        _validate_cache_record(name, record, EXPECTED_DATASET_COUNTS[name]["events"])

    binding = cache.get("dataset_binding", {})
    outputs = dataset.get("outputs", {})
    inputs = dataset.get("inputs", {})
    expected_binding = {
        "mimiciii_pkl_sha256": outputs.get("pkl", {}).get("sha256"),
        "mimiciii_index_sha256": outputs.get("index", {}).get("sha256"),
        "mimiciv_pkl_sha256": inputs.get("mimiciv_pkl", {}).get("sha256"),
        "mimiciv_index_sha256": inputs.get("mimiciv_index", {}).get("sha256"),
    }
    for description, record in (
        ("audited MIMIC-III derivative pickle", outputs.get("pkl", {})),
        ("audited MIMIC-III derivative index", outputs.get("index", {})),
        ("audited MIMIC-IV source pickle", inputs.get("mimiciv_pkl", {})),
        ("audited MIMIC-IV source index", inputs.get("mimiciv_index", {})),
    ):
        _require_file_hash(record, description)
    if binding.get("mimiciii_pkl_sha256") != expected_binding["mimiciii_pkl_sha256"]:
        raise ValueError("cache is not bound to the audited MIMIC-III derivative pickle")
    if binding != expected_binding:
        raise ValueError("cache dataset binding does not match audited source hashes")

    build_path = Path(cache.get("mimiciii_build_provenance_path", ""))
    build = load_json(build_path)
    if build.get("window_hours") != 336 or build.get("max_length") != 1024:
        raise ValueError("MIMIC-III cache build settings do not match the approved run")
    build_inputs = build.get("inputs", {})
    if (
        build_inputs.get("data_pkl", {}).get("sha256") != expected_binding["mimiciii_pkl_sha256"]
        or build_inputs.get("data_index", {}).get("sha256") != expected_binding["mimiciii_index_sha256"]
    ):
        raise ValueError("MIMIC-III cache build is not bound to derivative inputs")
    if build.get("cache", {}).get("sha256") != caches["mimiciii"].get("sha256"):
        raise ValueError("MIMIC-III cache build hash does not match joint provenance")


def _command_option(command: list[str], option: str) -> str:
    if command.count(option) != 1:
        raise ValueError(f"formal command must contain exactly one {option}")
    index = command.index(option)
    if index + 1 >= len(command):
        raise ValueError(f"formal command has no value for {option}")
    return command[index + 1]


def _validate_formal_command(
    command: list[str], gpu_count: int, *, cache_provenance_path: Path | str,
    vocab_path: Path | str, metrics_path: Path | str, checkpoint_path: Path | str,
) -> None:
    if not isinstance(command, list) or not all(isinstance(value, str) for value in command):
        raise ValueError("formal command metadata is invalid")
    for option, expected in EXPECTED_COMMAND_OPTIONS.items():
        if _command_option(command, option) != expected:
            raise ValueError(f"formal command has an invalid {option}")
    if gpu_count != 4 or "--nproc_per_node=4" not in command:
        raise ValueError("formal command must use exactly four DDP ranks")
    if "CUDA_VISIBLE_DEVICES=4,5,6,7" not in command:
        raise ValueError("formal command must use GPUs 4,5,6,7")
    expected_paths = {
        "--split_cache_dir": Path(cache_provenance_path).resolve().parent,
        "--vocab_path": Path(vocab_path).resolve(),
        "--run_metrics_path": Path(metrics_path).resolve(),
        "--save_dir": Path(checkpoint_path).resolve().parents[2],
    }
    for option, expected in expected_paths.items():
        if Path(_command_option(command, option)).resolve() != expected:
            raise ValueError(f"formal command has an invalid {option}")


def _load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError("checkpoint cannot be loaded") from exc
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict) or not checkpoint["model"]:
        raise ValueError("checkpoint has no model state")
    if not isinstance(checkpoint.get("config"), dict) or int(checkpoint.get("epoch", 0)) <= 0:
        raise ValueError("checkpoint metadata is invalid")
    expected_config = {
        "embed_size": 1024, "hidden_size": 256, "num_layers": 12,
        "num_heads": 8, "max_len": 1024, "dropout": 0.1,
    }
    if checkpoint["config"] != expected_config:
        raise ValueError("checkpoint config does not match the formal run")
    return checkpoint


def record_start(path: Path | str, gpu_count: int, command: list[str]) -> None:
    atomic_write_json(path, {
        "command": command,
        "gpu_count": int(gpu_count),
        "started_epoch_seconds": time.time(),
    })


def record_end(path: Path | str) -> None:
    payload = load_json(path)
    payload["ended_epoch_seconds"] = time.time()
    atomic_write_json(path, payload)


def finalize_manifest(
    *,
    log_path: Path | str,
    checkpoint_path: Path | str,
    metrics_path: Path | str,
    dataset_provenance_path: Path | str,
    cache_provenance_path: Path | str,
    rc_path: Path | str,
    vocab_path: Path | str,
    command_path: Path | str,
    output_path: Path | str,
) -> dict[str, Any]:
    output_path = Path(output_path)
    preflight(dataset_provenance_path, cache_provenance_path)
    if not Path(rc_path).is_file():
        raise FileNotFoundError(f"run status does not exist: {rc_path}")
    raw_rc = Path(rc_path).read_text(encoding="ascii").strip()
    try:
        rc = int(raw_rc)
    except ValueError as exc:
        raise ValueError(f"invalid run exit status: {raw_rc}") from exc
    if rc != 0:
        raise ValueError(f"nonzero exit status: {rc}")

    log_path = Path(log_path)
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    matches = list(COMPLETE_RE.finditer(log_text))
    if len(matches) != 1:
        raise ValueError("expected exactly one Training complete record")
    match = matches[0]
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint_path}")

    checkpoint = _load_checkpoint(checkpoint_path)
    metrics = load_json(metrics_path)
    if metrics.get("status") != "complete":
        raise ValueError("metrics are not complete")
    optimization = metrics.get("optimization", {})
    for key in ("completed_epochs", "optimizer_steps", "processed_events"):
        if int(optimization.get(key, 0)) <= 0:
            raise ValueError(f"metrics field is not positive: {key}")
    configuration = metrics.get("configuration", {})
    if (
        configuration.get("requested_epochs") != 50
        or configuration.get("world_size") != 4
        or configuration.get("batch_size_per_rank") != 32
    ):
        raise ValueError("metrics configuration does not match the formal run")
    completed_epochs = int(optimization["completed_epochs"])
    train_steps = int(configuration.get("train_loader_steps_per_rank", 0))
    if train_steps <= 0 or int(optimization["optimizer_steps"]) != train_steps * completed_epochs:
        raise ValueError("optimizer-step metrics do not reconcile with completed epochs")

    dataset = load_json(dataset_provenance_path)
    counts = dataset.get("table_counts", {})
    if counts.get("patients") != 100971:
        raise ValueError("dataset patient count is not 100971")
    command = load_json(command_path)
    started = float(command["started_epoch_seconds"])
    ended = float(command["ended_epoch_seconds"])
    gpu_count = int(command["gpu_count"])
    command_list = command.get("command", [])
    _validate_formal_command(
        command_list, gpu_count, cache_provenance_path=cache_provenance_path,
        vocab_path=vocab_path, metrics_path=metrics_path,
        checkpoint_path=checkpoint_path,
    )
    if ended <= started or gpu_count <= 0:
        raise ValueError("invalid run timing metadata")
    elapsed_seconds = ended - started
    metric_results = metrics.get("results", {})
    best_epoch = int(metric_results.get("best_epoch", 0))
    if int(match.group("epoch")) != best_epoch or int(checkpoint["epoch"]) != best_epoch:
        raise ValueError("checkpoint epoch does not match log and metrics best epoch")
    for key, group in (
        ("best_val_loss", "val"),
        ("best_value_loss", "value"),
        ("best_cat_loss", "cat"),
    ):
        if round(float(metric_results.get(key, float("nan"))), 4) != float(match.group(group)):
            raise ValueError(f"metrics {key} does not match the completion log")

    artifacts = {
        "checkpoint": file_record(checkpoint_path),
        "training_log": file_record(log_path),
        "run_metrics": file_record(metrics_path),
        "dataset_provenance": file_record(dataset_provenance_path),
        "cache_provenance": file_record(cache_provenance_path),
        "vocabulary": file_record(vocab_path),
        "command_metadata": file_record(command_path),
    }
    manifest = {
        "schema_version": 1,
        "status": "complete",
        "table": {
            "patients": int(counts["patients"]),
            "icu_stays": int(counts["icu_stays"]),
            "events": int(counts["events"]),
            "optimization_steps": int(optimization["optimizer_steps"]),
            "events_processed_during_optimization": int(optimization["processed_events"]),
            "independent_pretraining_runs": 1,
            "accelerator_hours": elapsed_seconds / 3600.0 * gpu_count,
        },
        "timing": {
            "started_epoch_seconds": started,
            "ended_epoch_seconds": ended,
            "elapsed_seconds": elapsed_seconds,
            "gpu_count": gpu_count,
            "accelerator_hours_formula": "elapsed_seconds / 3600 * gpu_count",
        },
        "results": {
            "best_val_loss": float(match.group("val")),
            "best_epoch": int(match.group("epoch")),
            "best_value_loss": float(match.group("value")),
            "best_cat_loss": float(match.group("cat")),
            "completed_epochs": int(optimization["completed_epochs"]),
        },
        "definitions": metrics.get("definitions", {}),
        "command": command_list,
        "artifacts": artifacts,
    }
    atomic_write_json(output_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="action", required=True)

    preflight_parser = subparsers.add_parser("preflight")
    preflight_parser.add_argument("--dataset-provenance", required=True)
    preflight_parser.add_argument("--cache-provenance", required=True)

    start_parser = subparsers.add_parser("record-start")
    start_parser.add_argument("--output", required=True)
    start_parser.add_argument("--gpu-count", required=True, type=int)
    start_parser.add_argument("command", nargs=argparse.REMAINDER)

    end_parser = subparsers.add_parser("record-end")
    end_parser.add_argument("--path", required=True)

    final_parser = subparsers.add_parser("finalize")
    for option in (
        "log_path", "checkpoint_path", "metrics_path",
        "dataset_provenance_path", "cache_provenance_path", "rc_path",
        "vocab_path", "command_path", "output_path",
    ):
        final_parser.add_argument("--" + option.replace("_", "-"), required=True)

    args = parser.parse_args()
    if args.action == "preflight":
        preflight(args.dataset_provenance, args.cache_provenance)
    elif args.action == "record-start":
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        record_start(args.output, args.gpu_count, command)
    elif args.action == "record-end":
        record_end(args.path)
    else:
        manifest = finalize_manifest(
            log_path=args.log_path, checkpoint_path=args.checkpoint_path,
            metrics_path=args.metrics_path,
            dataset_provenance_path=args.dataset_provenance_path,
            cache_provenance_path=args.cache_provenance_path, rc_path=args.rc_path,
            vocab_path=args.vocab_path, command_path=args.command_path,
            output_path=args.output_path,
        )
        print(json.dumps(manifest["table"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
