#!/usr/bin/env python3
"""Replay best-validation checkpoints and strictly audit all three public test cohorts."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for path in (SCRIPT_DIR, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dataset.pretrain_mortality import (  # noqa: E402
    build_public_test_metadata, load_pretrain_mortality_common,
)
from models.count_features import CountFeatureExtractor  # noqa: E402
from renmin_more_time import (  # noqa: E402
    _filter_min_items, _get_lab_bin_funcs_from_split, _select_fewshot_folds,
)
from utils.prediction_artifacts import (  # noqa: E402
    PredictionIdentity, PredictionTable, atomic_write_json, load_prediction_table,
    sha256_file, validate_prediction_identity,
)
from v30_config import (  # noqa: E402
    CACHE_ROOT, OUTPUT_ROOT, REPO_ROOT, SEED, SPLIT_ROOT, build_downstream_units,
)


PYTHON_BIN = Path(
    os.environ.get("ICUFM_PYTHON_BIN")
    or os.environ.get("EHRFM_PYTHON_BIN", sys.executable)
)
NN_MODELS = frozenset({"ehrfm", "gru", "transformer"})


def patient_partitions(unit):
    return SPLIT_ROOT / f"{unit.database}_patient_partitions_seed{SEED}.pkl"


def loader_kwargs(unit):
    return {
        "landmark_hours": unit.landmark_hours,
        "max_tokens": 1024,
        "patient_partitions_path": str(patient_partitions(unit)),
    }


def common_inputs(unit):
    return load_pretrain_mortality_common(
        str(REPO_ROOT / unit.data_relpath), unit.seed, **loader_kwargs(unit)
    )


def expected_identity(unit):
    x, y, names, _, _, test_indices, _ = common_inputs(unit)
    sample_ids, cluster_ids = build_public_test_metadata(
        x, names, test_indices, min_items=5
    )
    labels = np.asarray([y[int(index)][0] for index in sample_ids], dtype=np.int64)
    return PredictionIdentity(labels, sample_ids, cluster_ids)


def run_dir(unit):
    return OUTPUT_ROOT / unit.output_relpath


def source_model_path(unit):
    name = ("checkpoint-prc.pth" if unit.model in NN_MODELS
            else f"{unit.model}_model.pkl")
    return run_dir(unit) / name


def existing_prediction_is_current(path, unit):
    path = Path(path)
    metadata_path = path.with_suffix(".json")
    if not (path.is_file() and metadata_path.is_file()
            and source_model_path(unit).is_file()):
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return (
            metadata.get("unit_id") == unit.unit_id
            and metadata.get("source_model_sha256")
            == sha256_file(source_model_path(unit))
            and metadata.get("patient_partitions_sha256")
            == sha256_file(patient_partitions(unit))
        )
    except (OSError, json.JSONDecodeError):
        return False


def replay_command(unit, destination, gpu):
    directory = run_dir(unit)
    command = [
        str(PYTHON_BIN), str(REPO_ROOT / "main_finetune_renmin.py"),
        "--only_test", str(directory / "checkpoint-prc.pth"),
        "--log_dir", str(directory), "--prediction_output", str(destination),
        "--dataset", unit.dataset, "--data_path",
        str((REPO_ROOT / unit.data_relpath).resolve()),
        "--model", unit.model, "--seed", str(unit.seed),
        "--few_shot_ratio", "1.0", "--batch_size", "32",
        "--dropout", "0.3", "--attn_dropout", "0.1",
        "--label_smoothing", "0.1", "--max_len", "1024",
        "--public_max_tokens", "1024",
        "--public_patient_partitions", str(patient_partitions(unit)),
    ]
    if unit.landmark_hours is not None:
        command.extend(("--public_landmark_hours", str(unit.landmark_hours)))
    if unit.model == "ehrfm":
        command.extend(("--d_model", "256", "--num_layers", "12",
                        "--num_heads", "8"))
    elif unit.model == "gru":
        command.extend(("--d_model", "32", "--gru_layers", "1"))
    elif unit.model == "transformer":
        command.extend(("--d_model", "32", "--num_layers", "2",
                        "--num_heads", "4"))
    else:
        raise ValueError(unit.model)
    return command, {
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "ICUFM_EMBED_MODEL_PATH": str(REPO_ROOT / "Qwen3-Embedding-0.6B"),
        "EHRFM_EMBED_MODEL_PATH": str(REPO_ROOT / "Qwen3-Embedding-0.6B"),
    }


def classic_prediction(unit):
    x, y, names, train_indices, val_indices, test_indices, folds = common_inputs(unit)
    lab_bin_funcs = _get_lab_bin_funcs_from_split(x, train_indices)
    extractor = CountFeatureExtractor(
        lab_bin_funcs, min_support=10, max_tokens=1024, include_global=True
    )
    selected = _select_fewshot_folds(folds, 1.0)
    selected, val_indices, test_indices = _filter_min_items(
        x, [selected, val_indices, test_indices], 5
    )
    extractor.build_feature_space([x[index] for index in selected])
    saved_names = json.loads(
        (run_dir(unit) / "feature_names.json").read_text(encoding="utf-8")
    )
    if list(extractor.feature_names) != list(saved_names):
        raise ValueError(f"Feature space differs: {unit.unit_id}")
    with (run_dir(unit) / f"{unit.model}_model.pkl").open("rb") as handle:
        bundle = pickle.load(handle)
    labels = np.asarray([y[index][0] for index in test_indices], dtype=np.int64)
    constant = bundle.get("constant_")
    if constant is None:
        matrix = extractor.to_matrix([x[index] for index in test_indices])
        transformed = bundle["preprocessor"].transform(matrix)
        classifier = bundle["clf"]
        classes = list(classifier.classes_)
        scores = classifier.predict_proba(transformed)[:, classes.index(1)]
    else:
        scores = np.full(len(labels), float(constant), dtype=np.float64)
    sample_ids, cluster_ids = build_public_test_metadata(
        x, names, test_indices, min_items=5
    )
    return PredictionTable(labels, scores, sample_ids, cluster_ids)


def save_prediction(path, table, metadata):
    path = Path(path)
    temporary = path.with_name(f"{path.stem}.tmp.{os.getpid()}.npz")
    try:
        np.savez_compressed(
            temporary, labels=table.labels, scores=table.scores,
            sample_ids=table.sample_ids, cluster_ids=table.cluster_ids,
        )
        os.replace(temporary, path)
        atomic_write_json(path.with_suffix(".json"), metadata)
    finally:
        temporary.unlink(missing_ok=True)


def update_complete_marker(unit, prediction_path):
    marker = run_dir(unit) / "complete.json"
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload.setdefault("files", {})["test_predictions.npz"] = sha256_file(
        prediction_path
    )
    payload["files"]["test_predictions.json"] = sha256_file(
        prediction_path.with_suffix(".json")
    )
    payload["prediction_status"] = "validated_best_validation_replay"
    atomic_write_json(marker, payload)


def replay_unit(unit, gpu):
    destination = run_dir(unit) / "test_predictions.npz"
    identity = expected_identity(unit)
    if existing_prediction_is_current(destination, unit):
        table = load_prediction_table(destination)
        validate_prediction_identity(table, identity)
        update_complete_marker(unit, destination)
        return table
    if unit.model in NN_MODELS:
        temporary = run_dir(unit) / f"test_predictions.replay.{os.getpid()}.npz"
        command, overrides = replay_command(unit, temporary, gpu)
        environment = os.environ.copy()
        environment.update(overrides)
        completed = subprocess.run(
            command, cwd=REPO_ROOT, env=environment, check=False
        )
        if completed.returncode:
            raise RuntimeError(f"Replay failed: {unit.unit_id}, rc={completed.returncode}")
        table = load_prediction_table(temporary)
        backend = json.loads(temporary.with_suffix(".json").read_text())
        temporary.unlink()
        temporary.with_suffix(".json").unlink()
    else:
        table = classic_prediction(unit)
        backend = {}
    validate_prediction_identity(table, identity)
    metadata = {
        "schema_version": 1, "unit_id": unit.unit_id,
        "dataset": unit.dataset, "model": unit.model,
        "train_seed": unit.seed, "landmark_hours": unit.landmark_hours,
        "max_tokens": 1024,
        "data_sha256": sha256_file(REPO_ROOT / unit.data_relpath),
        "patient_partitions_sha256": sha256_file(patient_partitions(unit)),
        "source_model_sha256": sha256_file(source_model_path(unit)),
        "n_samples": len(table.labels),
        "n_clusters": len(np.unique(table.cluster_ids)),
        "n_positive": int(table.labels.sum()),
        "replayed_at": datetime.now(timezone.utc).isoformat(),
        "backend": backend,
    }
    save_prediction(destination, table, metadata)
    update_complete_marker(unit, destination)
    return table


def audit_alignment(units):
    rows = []
    for dataset in tuple(dict.fromkeys(unit.dataset for unit in units)):
        selected = [unit for unit in units if unit.dataset == dataset]
        tables = {
            unit.unit_id: load_prediction_table(
                run_dir(unit) / "test_predictions.npz"
            ) for unit in selected
        }
        reference = next(iter(tables.values()))
        for unit_id, table in list(tables.items())[1:]:
            for field in ("labels", "sample_ids", "cluster_ids"):
                if not np.array_equal(getattr(reference, field), getattr(table, field)):
                    raise ValueError(f"{dataset}: {unit_id} {field} are not aligned")
        rows.append({
            "dataset": dataset, "models": len(tables),
            "test_stays": len(reference.labels),
            "patient_clusters": len(np.unique(reference.cluster_ids)),
            "positive_stays": int(reference.labels.sum()),
        })
    return rows


def audit_split_isolation(units):
    rows = []
    exemplar_by_database = {unit.database: unit for unit in units}
    for database, unit in exemplar_by_database.items():
        with (REPO_ROOT / unit.data_relpath).open("rb") as handle:
            data = pickle.load(handle)
        subject_names = [str(value) for value in data["name"]]
        with patient_partitions(unit).open("rb") as handle:
            partitions = pickle.load(handle)["partitions"]
        sets = {
            role: {subject_names[int(index)] for index in indices}
            for role, indices in partitions.items()
        }
        intersections = {
            "train_validation": len(sets["train"] & sets["validation"]),
            "train_test": len(sets["train"] & sets["test"]),
            "validation_test": len(sets["validation"] & sets["test"]),
        }
        if any(intersections.values()):
            raise ValueError(f"{database} patient isolation failed: {intersections}")
        cache_sidecar = CACHE_ROOT / (
            f"{database}_w{48 if database == 'eicu' else 336}.json"
        )
        cache = json.loads(cache_sidecar.read_text(encoding="utf-8"))
        if cache["patient_partitions_sha256"] != sha256_file(
            patient_partitions(unit)
        ):
            raise ValueError(f"{database} pretraining cache is not bound to downstream partitions")
        rows.append({
            "database": database,
            "train_patients": len(sets["train"]),
            "validation_patients": len(sets["validation"]),
            "test_patients": len(sets["test"]),
            **intersections,
            "cache_and_downstream_partition_sha256_equal": True,
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", action="store_true")
    action.add_argument("--audit-only", action="store_true")
    parser.add_argument("--gpu", default="7")
    parser.add_argument("--only-unit")
    args = parser.parse_args()
    units = [
        unit for unit in build_downstream_units()
        if not args.only_unit or unit.unit_id == args.only_unit
    ]
    if not units:
        raise ValueError("Unknown downstream unit")
    if args.run:
        for index, unit in enumerate(units, 1):
            replay_unit(unit, args.gpu)
            print(f"[{index}/{len(units)}] VALID {unit.unit_id}", flush=True)
    if not args.only_unit:
        alignment = audit_alignment(units)
        isolation = audit_split_isolation(units)
        atomic_write_json(OUTPUT_ROOT / "replay_audit.json", {
            "prediction_alignment": alignment,
            "split_isolation": isolation,
        })
        print(json.dumps({
            "predictions": len(units), "aligned_cohorts": len(alignment),
            "isolated_databases": len(isolation),
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
