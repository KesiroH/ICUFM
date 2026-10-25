"""Helpers for explicit split-cache inputs and cache provenance."""

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_data_dir(
    data_pkl: Path | str | None,
    data_index: Path | str | None,
    root: Path | str,
) -> Path:
    if (data_pkl is None) != (data_index is None):
        raise ValueError("--data_pkl and --data_index must be supplied together")
    if data_pkl is None:
        raise ValueError("explicit data paths must be supplied together")
    data_pkl = Path(data_pkl).resolve()
    data_index = Path(data_index).resolve()
    if not data_pkl.is_file() or not data_index.is_file():
        raise FileNotFoundError("explicit pickle and index inputs must exist")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    links = {
        root / "quads_data_v3.pkl": data_pkl,
        root / "data_index.pkl": data_index,
    }
    for link, target in links.items():
        if link.is_symlink():
            if link.resolve() != target:
                raise FileExistsError(f"conflicting input link: {link}")
            continue
        if link.exists():
            raise FileExistsError(f"conflicting input path: {link}")
        link.symlink_to(target)
    return root


def _summarize_split(name: str, record: dict[str, Any]) -> dict[str, int]:
    data = record.get("data")
    if not isinstance(data, list) or not data:
        raise ValueError(f"{name} split is empty")
    lengths = []
    for item in data:
        length = int(item.get("length", 0))
        if length <= 0:
            raise ValueError(f"{name} split contains an invalid length")
        lengths.append(length)
    return {
        "samples": len(data),
        "events": sum(lengths),
        "min_length": min(lengths),
        "max_length": max(lengths),
    }


def summarize_cache(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, list) or len(payload) != 3:
        raise ValueError("cache must contain exactly three splits")
    split_names = ("train", "validation", "test")
    splits = {
        name: _summarize_split(name, record)
        for name, record in zip(split_names, payload)
    }
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "splits": splits,
        "total_samples": sum(value["samples"] for value in splits.values()),
        "total_events": sum(value["events"] for value in splits.values()),
    }


def file_record(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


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


def build_cache_provenance(
    *, cache_path: Path | str, dataset: str, window: int, max_len: int,
    data_pkl: Path | str | None = None, data_index: Path | str | None = None,
    data_dir: Path | str | None = None,
) -> dict[str, Any]:
    inputs: dict[str, Any] = {}
    if data_pkl is not None and data_index is not None:
        inputs["data_pkl"] = file_record(data_pkl)
        inputs["data_index"] = file_record(data_index)
    elif data_dir is not None:
        inputs["data_dir"] = str(Path(data_dir).resolve())
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "window_hours": int(window),
        "max_length": int(max_len),
        "inputs": inputs,
        "cache": summarize_cache(cache_path),
    }


def build_joint_cache_provenance(
    *, mimiciii: dict[str, Any], mimiciv: dict[str, Any],
    dataset_provenance: dict[str, Any], window: int, max_len: int,
) -> dict[str, Any]:
    caches = {"mimiciii": mimiciii, "mimiciv": mimiciv}
    dataset_counts = dataset_provenance.get("dataset_counts", {})
    table_counts = dataset_provenance.get("table_counts", {})
    inputs = dataset_provenance.get("inputs", {})
    outputs = dataset_provenance.get("outputs", {})
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "window_hours": int(window),
        "max_length": int(max_len),
        "dataset_patients": int(
            table_counts.get("patients", 0)
        ),
        "dataset_counts": dataset_counts,
        "table_counts": table_counts,
        "dataset_binding": {
            "mimiciii_pkl_sha256": outputs.get("pkl", {}).get("sha256"),
            "mimiciii_index_sha256": outputs.get("index", {}).get("sha256"),
            "mimiciv_pkl_sha256": inputs.get("mimiciv_pkl", {}).get("sha256"),
            "mimiciv_index_sha256": inputs.get("mimiciv_index", {}).get("sha256"),
        },
        "caches": caches,
        "total_train_samples": sum(
            record["splits"]["train"]["samples"] for record in caches.values()
        ),
        "total_train_events": sum(
            record["splits"]["train"]["events"] for record in caches.values()
        ),
    }
