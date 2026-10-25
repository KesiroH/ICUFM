#!/usr/bin/env python3
"""Create the permanently deduplicated MIMIC-III artifact and shared seed-67736 patient partitions."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for path in (SCRIPT_DIR, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from renmin_more_time import _compute_patient_level_split  # noqa: E402
from v30_config import (  # noqa: E402
    CANONICAL_DATA, DEDUP_DATA, EXCLUSION_COUNT, EXCLUSION_LIST, EXCLUSION_PAIRS,
    OUTPUT_ROOT, SEED, SOURCE_DATA, SPLIT_ROOT, WINDOW_BY_DATABASE,
)
from clean_untimed_icd import clean_database  # noqa: E402


PATIENT_ALIGNED_KEYS = ("x", "y", "name", "offsets", "death_hours")
PRE_FILTER_SPLIT_ROOT = OUTPUT_ROOT / "patient_splits"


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


def read_exclusion_inputs():
    exclusion_path = REPO_ROOT / EXCLUSION_LIST
    pairs_path = REPO_ROOT / EXCLUSION_PAIRS
    subject_ids = [
        line.strip()
        for line in exclusion_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(subject_ids) != EXCLUSION_COUNT or len(set(subject_ids)) != EXCLUSION_COUNT:
        raise ValueError("MIMIC-III exclusions must contain exactly 2594 unique patient IDs")
    with pairs_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != EXCLUSION_COUNT:
        raise ValueError("Cross-release pair table must contain exactly 2594 rows")
    left = [row["mimiciii_subject_id"] for row in rows]
    right = [row["mimiciv_subject_id"] for row in rows]
    if set(left) != set(subject_ids):
        raise ValueError("MIMIC-III patient sets differ between exclusions and the pair table")
    if len(set(left)) != EXCLUSION_COUNT or len(set(right)) != EXCLUSION_COUNT:
        raise ValueError("Cross-release pairs are not one-to-one")
    if {row["decision"] for row in rows} != {"high_confidence"}:
        raise ValueError("Pair table contains non-high_confidence records")
    return set(subject_ids), {
        "subject_ids_sha256": sha256_file(exclusion_path),
        "pairs_sha256": sha256_file(pairs_path),
    }


def patient_counts(data):
    return {
        "patients": len(data["x"]),
        "icu_stays": sum(len(stays) for stays in data["x"]),
        "events": sum(len(stay) for stays in data["x"] for stay in stays),
    }


def deduplicate_mimiciii(force=False):
    source = REPO_ROOT / SOURCE_DATA["mimiciii"]
    destination = REPO_ROOT / DEDUP_DATA["mimiciii"]
    manifest_path = destination.with_suffix(".manifest.json")
    excluded, exclusion_hashes = read_exclusion_inputs()
    source_hash = sha256_file(source)

    if destination.is_file() and manifest_path.is_file() and not force:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        current = {
            "source_sha256": source_hash,
            "exclusion_subject_ids_sha256": exclusion_hashes["subject_ids_sha256"],
            "output_sha256": sha256_file(destination),
        }
        if all(manifest.get(key) == value for key, value in current.items()):
            print(f"Reusing verified deduplicated artifact: {destination}", flush=True)
            return manifest
        raise ValueError("Existing deduplicated artifact differs from the source/exclusions; explicit --force is required")

    print(f"Loading MIMIC-III source artifact: {source}", flush=True)
    with source.open("rb") as handle:
        data = pickle.load(handle)
    names = [str(value) for value in data.get("name", ())]
    if len(names) != len(data["x"]):
        raise ValueError("MIMIC-III artifact lacks patient-level name")
    present = excluded & set(names)
    if present != excluded:
        raise ValueError(f"Exclusion list has {len(excluded - present)} IDs absent from the source artifact")
    keep = np.asarray([name not in excluded for name in names], dtype=bool)
    if int((~keep).sum()) != EXCLUSION_COUNT:
        raise AssertionError("Actual excluded patient count is not 2594")
    source_counts = patient_counts(data)

    filtered = dict(data)
    for key in PATIENT_ALIGNED_KEYS:
        if key not in data:
            continue
        values = data[key]
        if len(values) != len(names):
            raise ValueError(f"Patient-level field {key} differs in length from name")
        if isinstance(values, np.ndarray):
            filtered[key] = values[keep]
        else:
            filtered[key] = [value for value, retain in zip(values, keep) if retain]

    metadata = dict(filtered.get("metadata") or {})
    metadata["cross_release_deduplication"] = {
        "status": "mimiciii_matches_removed_globally",
        "removed_mimiciii_patients": EXCLUSION_COUNT,
        "retained_release": "MIMIC-IV",
        "subject_ids_sha256": exclusion_hashes["subject_ids_sha256"],
        "pairs_sha256": exclusion_hashes["pairs_sha256"],
    }
    filtered["metadata"] = metadata
    retained_names = {str(value) for value in filtered["name"]}
    if excluded & retained_names:
        raise AssertionError("Excluded patients remain after deduplication")
    if len(filtered["x"]) != len(data["x"]) - EXCLUSION_COUNT:
        raise AssertionError("Patient counts do not reconcile after deduplication")
    output_counts = patient_counts(filtered)

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.tmp.{os.getpid()}")
    print(f"Atomically writing deduplicated artifact: {destination}", flush=True)
    try:
        with temporary.open("wb") as handle:
            pickle.dump(filtered, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()

    output_hash = sha256_file(destination)
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_path": str(SOURCE_DATA["mimiciii"]),
        "source_sha256": source_hash,
        "output_path": str(DEDUP_DATA["mimiciii"]),
        "output_sha256": output_hash,
        "exclusion_subject_ids_path": str(EXCLUSION_LIST),
        "exclusion_subject_ids_sha256": exclusion_hashes["subject_ids_sha256"],
        "exclusion_pairs_sha256": exclusion_hashes["pairs_sha256"],
        "excluded_patients": EXCLUSION_COUNT,
        "source_counts": source_counts,
        "output_counts": output_counts,
        "excluded_ids_remaining": 0,
        "policy": (
            "All new pretraining, downstream training, validation, and testing use this deduplicated artifact; "
            "the original is retained for historical audit only."
        ),
    }
    atomic_json(manifest_path, manifest)
    del data, filtered
    gc.collect()
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return manifest


def patient_level_labels(data):
    labels = []
    for patient_labels in data["y"]:
        mortality = any(int(stay[1]) for stay in patient_labels)
        labels.append([int(mortality), 0, 0, 0])
    return labels


def build_split_for_database(database):
    data_path = REPO_ROOT / CANONICAL_DATA[database]
    print(f"Building {database} seed-{SEED} patient partitions", flush=True)
    with data_path.open("rb") as handle:
        data = pickle.load(handle)
    names = [str(value) for value in data.get("name", ())]
    if len(names) != len(data["x"]):
        raise ValueError(f"{database} name and x have different lengths")
    labels = patient_level_labels(data)
    synthetic_names = [f"{name}_0" for name in names]
    train, validation, test = _compute_patient_level_split(
        labels, synthetic_names, SEED, stratify_labels=(0, 1, 2, 3)
    )
    partitions = {
        "train": np.asarray(train, dtype=np.int64),
        "validation": np.asarray(validation, dtype=np.int64),
        "test": np.asarray(test, dtype=np.int64),
    }
    sets = {key: set(value.tolist()) for key, value in partitions.items()}
    if any(sets[a] & sets[b] for a, b in (
        ("train", "validation"), ("train", "test"),
        ("validation", "test"),
    )):
        raise AssertionError(f"{database} patient partitions overlap")
    if set().union(*sets.values()) != set(range(len(names))):
        raise AssertionError(f"{database} patient partitions do not cover all patients")

    SPLIT_ROOT.mkdir(parents=True, exist_ok=True)
    index_path = SPLIT_ROOT / f"{database}_patient_partitions_seed{SEED}.pkl"
    temporary = index_path.with_name(f"{index_path.name}.tmp.{os.getpid()}")
    split_payload = {
        "schema_version": 1,
        "database": database,
        "seed": SEED,
        "n_patients": len(names),
        "data_sha256": sha256_file(data_path),
        "subject_order_sha256": hashlib.sha256(
            "\n".join(names).encode("utf-8")
        ).hexdigest(),
        "partitions": partitions,
    }
    try:
        with temporary.open("wb") as handle:
            pickle.dump(split_payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, index_path)
    finally:
        if temporary.exists():
            temporary.unlink()

    outcome = {}
    for split, indices in partitions.items():
        positive_patients = sum(labels[int(index)][0] for index in indices)
        stays = sum(len(data["x"][int(index)]) for index in indices)
        outcome[split] = {
            "patients": len(indices),
            "positive_patients": int(positive_patients),
            "icu_stays_before_task_filter": int(stays),
        }
    result = {
        "database": database,
        "seed": SEED,
        "algorithm": (
            "renmin_more_time._compute_patient_level_split; patient-level "
            "mortality OR; iterative stratification 80/10/10"
        ),
        "data_path": str(CANONICAL_DATA[database]),
        "data_sha256": sha256_file(data_path),
        "index_path": str(index_path.relative_to(REPO_ROOT)),
        "index_sha256": sha256_file(index_path),
        "window_hours_for_pretraining": WINDOW_BY_DATABASE[database],
        "partitions": outcome,
        "membership_sha256": {
            split: hashlib.sha256(indices.tobytes()).hexdigest()
            for split, indices in partitions.items()
        },
        "pairwise_patient_intersections": {
            "train_validation": 0, "train_test": 0, "validation_test": 0,
        },
    }
    del data
    gc.collect()
    return result


def build_all_splits():
    results = [build_split_for_database(database) for database in (
        "mimiciii", "mimiciv", "eicu"
    )]
    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "contract": (
            "Self-supervised pretraining uses only training patients within each database; downstream tasks reuse identical "
            "train/validation/test patient membership."
        ),
        "databases": results,
    }
    atomic_json(SPLIT_ROOT / "split_manifest.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return payload


def rebind_existing_splits():
    """Keep seed-67736 member arrays unchanged and bind them to the cleaned data bytes."""
    source_manifest_path = PRE_FILTER_SPLIT_ROOT / "split_manifest.json"
    if not source_manifest_path.is_file():
        raise FileNotFoundError("Missing pre-cleaning seed-67736 partition manifest")
    source_manifest = json.loads(
        source_manifest_path.read_text(encoding="utf-8")
    )
    source_rows = {
        row["database"]: row for row in source_manifest["databases"]
    }
    results = []
    SPLIT_ROOT.mkdir(parents=True, exist_ok=True)
    for database in ("mimiciii", "mimiciv", "eicu"):
        old_path = PRE_FILTER_SPLIT_ROOT / (
            f"{database}_patient_partitions_seed{SEED}.pkl"
        )
        with old_path.open("rb") as handle:
            old_payload = pickle.load(handle)
        data_path = REPO_ROOT / CANONICAL_DATA[database]
        with data_path.open("rb") as handle:
            data = pickle.load(handle)
        names = [str(value) for value in data.get("name", ())]
        order_hash = hashlib.sha256(
            "\n".join(names).encode("utf-8")
        ).hexdigest()
        if old_payload.get("seed") != SEED:
            raise ValueError(f"{database} original partition seed is not {SEED}")
        if old_payload.get("n_patients") != len(names):
            raise ValueError(f"{database} patient count changed during cleaning")
        if old_payload.get("subject_order_sha256") != order_hash:
            raise ValueError(f"{database} patient order changed during cleaning")
        partitions = {
            role: np.asarray(values, dtype=np.int64).copy()
            for role, values in old_payload["partitions"].items()
        }
        membership = {
            role: hashlib.sha256(values.tobytes()).hexdigest()
            for role, values in partitions.items()
        }
        if membership != source_rows[database]["membership_sha256"]:
            raise ValueError(f"{database} original partition-membership hash differs")
        sets = {role: set(values.tolist()) for role, values in partitions.items()}
        if any(sets[left] & sets[right] for left, right in (
            ("train", "validation"), ("train", "test"),
            ("validation", "test"),
        )):
            raise ValueError(f"{database} original partitions are not mutually disjoint")
        if set().union(*sets.values()) != set(range(len(names))):
            raise ValueError(f"{database} original partitions do not cover all patients")
        data_hash = sha256_file(data_path)
        payload = dict(old_payload)
        payload.update({
            "data_sha256": data_hash,
            "subject_order_sha256": order_hash,
            "partitions": partitions,
            "rebound_from": str(old_path.relative_to(REPO_ROOT)),
            "membership_preserved": True,
        })
        new_path = SPLIT_ROOT / (
            f"{database}_patient_partitions_seed{SEED}.pkl"
        )
        temporary = new_path.with_name(f"{new_path.name}.tmp.{os.getpid()}")
        try:
            with temporary.open("wb") as handle:
                pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary, new_path)
        finally:
            temporary.unlink(missing_ok=True)
        labels = patient_level_labels(data)
        outcome = {}
        for role, indices in partitions.items():
            outcome[role] = {
                "patients": len(indices),
                "positive_patients": int(sum(
                    labels[int(index)][0] for index in indices
                )),
                "icu_stays_before_task_filter": int(sum(
                    len(data["x"][int(index)]) for index in indices
                )),
            }
        results.append({
            "database": database, "seed": SEED,
            "algorithm": source_rows[database]["algorithm"],
            "data_path": str(CANONICAL_DATA[database]),
            "data_sha256": data_hash,
            "index_path": str(new_path.relative_to(REPO_ROOT)),
            "index_sha256": sha256_file(new_path),
            "window_hours_for_pretraining": WINDOW_BY_DATABASE[database],
            "partitions": outcome,
            "membership_sha256": membership,
            "membership_sha256_equal_to_pre_filter": True,
            "pairwise_patient_intersections": {
                "train_validation": 0, "train_test": 0,
                "validation_test": 0,
            },
        })
        del data
        gc.collect()
    payload = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "contract": (
            "After removing all untimed ICD tokens, pretraining and downstream tasks retain exactly "
            "the pre-cleaning seed-67736 patient member arrays; only data paths and hashes change."
        ),
        "pre_filter_split_manifest_sha256": sha256_file(source_manifest_path),
        "databases": results,
    }
    atomic_json(SPLIT_ROOT / "split_manifest.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-dedup", action="store_true")
    parser.add_argument("--dedup-only", action="store_true")
    parser.add_argument("--splits-only", action="store_true")
    parser.add_argument("--force-untimed-filter", action="store_true")
    args = parser.parse_args()
    if args.dedup_only and args.splits_only:
        parser.error("--dedup-only and --splits-only are mutually exclusive")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if not args.splits_only:
        deduplicate_mimiciii(force=args.force_dedup)
        clean_database("mimiciii", force=args.force_untimed_filter)
        clean_database("mimiciv", force=args.force_untimed_filter)
    if not args.dedup_only:
        missing = [
            str(CANONICAL_DATA[database])
            for database in ("mimiciii", "mimiciv", "eicu")
            if not (REPO_ROOT / CANONICAL_DATA[database]).is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Missing canonical cleaned artifacts: {missing}")
        rebind_existing_splits()


if __name__ == "__main__":
    main()
