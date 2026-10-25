"""Build compact pretraining caches from explicit seed-67736 patient partitions.

Do not recompute or slice membership: train/validation/test use the same
partition artifact. Fit numerical bins on training patients only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from dataset.dataloader import CustomDataset, get_lab_bin_funcs, save_split_cache
from dataset.compact_input import (
    _build_lab_values_v3, _build_v3_split, _build_vocab_v3,
)


def sha256_file(path, block_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def subject_order_sha256(names):
    return hashlib.sha256(
        "\n".join(str(value) for value in names).encode("utf-8")
    ).hexdigest()


def validate_partitions(payload, data, database, data_sha256):
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported patient-partition schema_version")
    if payload.get("database") != database:
        raise ValueError("Patient-partition database identity does not match")
    if payload.get("seed") != 67736:
        raise ValueError("Patient-partition seed must be 67736")
    if payload.get("n_patients") != len(data["x"]):
        raise ValueError("Patient-partition count differs from the data artifact")
    if payload.get("data_sha256") != data_sha256:
        raise ValueError("Patient-partition bound data SHA-256 does not match")
    names = data.get("name")
    if names is None or payload.get("subject_order_sha256") != subject_order_sha256(names):
        raise ValueError("Patient-partition bound patient order does not match")

    partitions = payload.get("partitions") or {}
    if set(partitions) != {"train", "validation", "test"}:
        raise ValueError("Patient partitions must contain train/validation/test")
    arrays = {
        key: np.asarray(value, dtype=np.int64)
        for key, value in partitions.items()
    }
    sets = {key: set(value.tolist()) for key, value in arrays.items()}
    if any(sets[left] & sets[right] for left, right in (
        ("train", "validation"), ("train", "test"),
        ("validation", "test"),
    )):
        raise ValueError("Patient partitions are not mutually disjoint")
    if set().union(*sets.values()) != set(range(len(data["x"]))):
        raise ValueError("Patient partitions do not cover the complete artifact")
    return arrays


def atomic_save_cache(path, datasets):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        save_split_cache(temporary, datasets)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", required=True,
                        choices=("mimiciii", "mimiciv", "eicu"))
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--patient-partitions", type=Path, required=True)
    parser.add_argument("--window", type=int, required=True)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.window <= 0 or args.max_len <= 0:
        parser.error("--window and --max-len must be positive integers")

    data_sha256 = sha256_file(args.data_path)
    partition_sha256 = sha256_file(args.patient_partitions)
    sidecar = args.output.with_suffix(".json")
    if args.output.is_file() and sidecar.is_file():
        current = json.loads(sidecar.read_text(encoding="utf-8"))
        if (current.get("data_sha256") == data_sha256
                and current.get("patient_partitions_sha256") == partition_sha256
                and current.get("cache_sha256") == sha256_file(args.output)):
            print(f"Reusing verified cache: {args.output}", flush=True)
            return
        raise ValueError("Existing cache does not match the current data or patient partitions")

    print(f"Loading {args.database} data: {args.data_path}", flush=True)
    with args.data_path.open("rb") as handle:
        data = pickle.load(handle)
    with args.patient_partitions.open("rb") as handle:
        partition_payload = pickle.load(handle)
    partitions = validate_partitions(
        partition_payload, data, args.database, data_sha256
    )
    x, y = data["x"], data["y"]

    lab_values = _build_lab_values_v3(x, partitions["train"])
    lab_bin_funcs = get_lab_bin_funcs(lab_values)
    del lab_values

    def label_fn(patient_index, stay_index, window_index):
        del window_index
        return y[patient_index][stay_index][1]

    datasets = []
    for role in ("train", "validation", "test"):
        split = _build_v3_split(
            x, partitions[role], lab_bin_funcs, label_fn, args.window
        )
        dataset = CustomDataset(split, pretrain=True)
        print(f"Encoding {role}: stays={len(split)}", flush=True)
        dataset.codify(args.max_len)
        datasets.append(dataset)

    atomic_save_cache(args.output, datasets)
    cache_sha256 = sha256_file(args.output)
    split_rows = {}
    for role, patient_indices, dataset in zip(
        ("train", "validation", "test"),
        (partitions["train"], partitions["validation"], partitions["test"]),
        datasets,
    ):
        split_rows[role] = {
            "patients": int(len(patient_indices)),
            "chunks": int(len(dataset.data)),
            "events": int(sum(int(record["length"]) for record in dataset.data)),
            "patient_membership_sha256": hashlib.sha256(
                patient_indices.tobytes()
            ).hexdigest(),
        }
    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "database": args.database,
        "data_path": str(args.data_path),
        "data_sha256": data_sha256,
        "patient_partitions_path": str(args.patient_partitions),
        "patient_partitions_sha256": partition_sha256,
        "seed": 67736,
        "window_hours": args.window,
        "max_len": args.max_len,
        "numerical_bins_fitted_from": "train patients only",
        "cache_path": str(args.output),
        "cache_sha256": cache_sha256,
        "splits": split_rows,
    }
    temporary = sidecar.with_name(f"{sidecar.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, sidecar)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
