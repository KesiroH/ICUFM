#!/usr/bin/env python3
"""Recount aggregate cohort/input statistics without training or replacing performance results.

Use fixed patient partitions and bound compact caches for inventories, current
loader cohorts, timestamp structure, and deterministic sampler exposure. Without
ICU-origin/death-time provenance, describe loader filtering rather than claiming
independent verification of an ICU 48-hour landmark."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import tempfile

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
VERSION = "v3_preview"
SEED = 67736
ROLES = ("train", "validation", "test")
STAGES = (
    "before_task_filters",
    "current_loader_eligible_before_min_inputs",
    "current_loader_after_min_inputs",
)


def sha256_file(path):
    """Hash original bytes without writing patient-level content to the report."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path, content):
    """Atomically replace a statistics file using a same-directory temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, payload):
    atomic_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def write_csv(path, rows):
    """Write fixed field and row ordering for reproducible comparisons."""
    import io
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, output.getvalue())


def validate_partitions(payload, names, data_hash):
    """Validate existing partition binding, disjointness, and coverage without resplitting."""
    names = [str(value) for value in names]
    if len(names) != len(set(names)):
        raise ValueError("Patient identifiers are not unique")
    if payload.get("schema_version") != 1 or payload.get("seed") != SEED:
        raise ValueError("Require seed-67736 schema-1 explicit patient partitions")
    if payload.get("n_patients") != len(names):
        raise ValueError("Patient count differs from the partitions")
    if payload.get("data_sha256") != data_hash:
        raise ValueError("Partition-bound data hash differs")
    order_hash = hashlib.sha256("\n".join(names).encode()).hexdigest()
    if payload.get("subject_order_sha256") != order_hash:
        raise ValueError("Patient order differs from the partitions")
    raw = payload.get("partitions") or {}
    if set(raw) != set(ROLES):
        raise ValueError("Missing train/validation/test partitions")
    parts = {role: np.asarray(raw[role], dtype=np.int64) for role in ROLES}
    for values in parts.values():
        if values.ndim != 1 or len(values) != len(set(values.tolist())):
            raise ValueError("Partition indices have duplicates or incorrect dimensions")
    merged = np.concatenate(list(parts.values()))
    if len(merged) != len(names) or set(merged.tolist()) != set(range(len(names))):
        raise ValueError("Partitions must be mutually disjoint and cover all patients")
    return parts


def retained_input_count(events, window_hours=None, max_tokens=1024):
    """Count inputs using the same window/length limits as the current public loader."""
    if window_hours is None:
        count = len(events)
    else:
        count = sum(0 <= float(event[0]) < window_hours for event in events)
    return min(count, max_tokens)


class CohortCounter:
    """Accumulate stay counts, patient sets, and externally reported membership digests separately."""

    def __init__(self):
        self.patients = set()
        self.positive_patients = set()
        self.stays = self.positive_stays = self.events = 0
        self.digest = hashlib.sha256()

    def add(self, patient, stay_index, positive, event_count):
        self.patients.add(patient)
        if positive:
            self.positive_patients.add(patient)
        self.stays += 1
        self.positive_stays += positive
        self.events += event_count
        identity = json.dumps([str(patient), int(stay_index), int(positive)],
                              ensure_ascii=True, separators=(",", ":"))
        self.digest.update((identity + "\n").encode())

    def values(self):
        return {
            "patients": len(self.patients), "icu_stays": self.stays,
            "positive_stays": self.positive_stays,
            "positive_patients": len(self.positive_patients),
            "prevalence": self.positive_stays / self.stays if self.stays else 0.0,
            "retained_event_positions": self.events,
        }


def cohort_counts(data, parts, database):
    """Recount before-filter and current-loader cohorts within fixed patient partitions."""
    x, y, names = data["x"], data["y"], [str(v) for v in data["name"]]
    if not (len(x) == len(y) == len(names)):
        raise ValueError("Top-level patient fields are not aligned")
    role_of = {int(i): role for role, values in parts.items() for i in values}
    counters = {(stage, role): CohortCounter()
                for stage in STAGES for role in (*ROLES, "all")}
    window = None if database == "eicu" else 48.0
    metadata = data.get("metadata") or {}
    verified = (window is not None
                and metadata.get("time_origin") == "icu_admission"
                and metadata.get("landmark_duration") == "icu_outtime_minus_intime"
                and metadata.get("mortality_time") == "deathtime_minus_intime"
                and "death_hours" in data)
    
    rule = ("first_48h_artifact_without_landmark" if window is None
            else "stored_duration_ge_48h_then_input_window")
    for i, patient in enumerate(names):
        if len(x[i]) != len(y[i]):
            raise ValueError("Stays and outcomes are not aligned; refuse silent truncation")
        role = role_of[i]
        for j, (events, outcome) in enumerate(zip(x[i], y[i])):
            positive = int(outcome[1])
            if positive not in (0, 1):
                raise ValueError("Outcome is not a binary label")
            for r in (role, "all"):
                counters[(STAGES[0], r)].add(patient, j, positive, len(events))
            duration = outcome[0]
            eligible = window is None or (
                duration is not None and float(duration) >= window)
            if not eligible:
                continue
            count = retained_input_count(events, window)
            for r in (role, "all"):
                counters[(STAGES[1], r)].add(patient, j, positive, count)
                if count >= 5:
                    counters[(STAGES[2], r)].add(patient, j, positive, count)
    rows, identities = [], {}
    for stage in STAGES:
        for role in (*ROLES, "all"):
            counter = counters[(stage, role)]
            rows.append({
                "data_version": VERSION, "database": database,
                "filter_stage": stage, "split": role, "seed": SEED,
                **counter.values(),
                "eligibility_rule": "none" if stage == STAGES[0] else rule,
                "icu_landmark_metadata_available": bool(verified),
            })
            identities[f"{stage}/{role}"] = counter.digest.hexdigest()
        combined = counters[(stage, "all")].values()
        for key in ("patients", "icu_stays", "positive_stays", "positive_patients"):
            if combined[key] != sum(counters[(stage, r)].values()[key] for r in ROLES):
                raise ValueError(f"Partition totals do not reconcile: {stage}/{key}")
    return rows, {"icu_landmark_metadata_available": bool(verified),
                  "time_origin": metadata.get("time_origin", "not_recorded"),
                  "death_hours_present": "death_hours" in data,
                  "eligibility_rule": rule, "membership_sha256": identities}


def histogram_quantile(histogram, q):
    """Compute the linear percentile equivalent to expanding integer frequencies."""
    if not histogram:
        return None
    pairs = sorted(histogram.items())
    total = sum(int(count) for _, count in pairs)
    position = (total - 1) * q
    low, high = math.floor(position), math.ceil(position)
    found, cumulative = {}, 0
    for value, count in pairs:
        next_count = cumulative + count
        for rank in {low, high}:
            if cumulative <= rank < next_count:
                found[rank] = value
        cumulative = next_count
        if len(found) == len({low, high}):
            break
    return float(found[low] + (found[high] - found[low]) * (position - low))


def timestamp_counts(records):
    """Group timestamps within training chunks using the model masking unit."""
    histogram = Counter()
    lengths = np.empty(len(records), dtype=np.int64)
    for index, record in enumerate(records):
        length = int(record["length"])
        times = np.asarray(record["time"])
        if times.ndim != 1 or len(times) != length or not 0 < length <= 1024:
            raise ValueError("Cache time/length fields differ")
        if not np.isfinite(times).all():
            raise ValueError("Cache contains nonfinite times")
        _, counts = np.unique(times, return_counts=True)
        histogram.update(counts.tolist())
        lengths[index] = length
    multi = {k: v for k, v in histogram.items() if k > 1}
    groups = sum(histogram.values())
    multi_groups = sum(multi.values())
    events = int(lengths.sum())
    if events != sum(k * v for k, v in histogram.items()):
        raise ValueError("Timestamp groups and event counts do not reconcile")
    return {
        "training_chunks": len(records), "retained_event_positions": events,
        "timestamp_groups": groups, "multi_event_timestamp_groups": multi_groups,
        "multi_event_timestamp_percent": 100 * multi_groups / groups if groups else 0,
        "events_per_multi_timestamp_median": histogram_quantile(multi, .5),
        "events_per_multi_timestamp_q1": histogram_quantile(multi, .25),
        "events_per_multi_timestamp_q3": histogram_quantile(multi, .75),
    }, lengths


def sampler_schedule(lengths, epochs=50, world_size=4, per_rank_batch=32):
    """Replay sampler indices to calculate planned exposure, not measured completed-training logs."""
    n = len(lengths)
    kept = (n // world_size) * world_size
    steps_per_epoch = math.ceil((kept // world_size) / per_rank_batch)
    events = 0
    for epoch in range(epochs):
        generator = torch.Generator().manual_seed(SEED + epoch)
        order = torch.randperm(n, generator=generator).numpy()[:kept]
        events += int(lengths[order].sum())
    return {"epochs": epochs, "optimizer_steps": epochs * steps_per_epoch,
            "processed_chunks": epochs * kept,
            "processed_event_positions": events}


def release_memory():
    """Release temporary Python memory while processing large artifacts sequentially."""
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def recount_database(database, spec, root):
    paths = {key: root / spec[key] for key in ("data", "partitions", "cache")}
    sidecar = paths["cache"].with_suffix(".json")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    hashes = {key: sha256_file(path) for key, path in paths.items()}
    for key, field in (("data", "data_sha256"),
                       ("partitions", "patient_partitions_sha256"),
                       ("cache", "cache_sha256")):
        if hashes[key] != metadata[field]:
            raise ValueError(f"{database} {key} differs from the cache binding")
    print(f"Statistics {spec['database']}: reading data and fixed partitions", flush=True)
    with paths["data"].open("rb") as handle:
        data = pickle.load(handle)
    with paths["partitions"].open("rb") as handle:
        payload = pickle.load(handle)
    parts = validate_partitions(payload, data["name"], hashes["data"])
    for role in ROLES:
        member_hash = hashlib.sha256(parts[role].tobytes()).hexdigest()
        if member_hash != metadata["splits"][role]["patient_membership_sha256"]:
            raise ValueError("Pretraining cache and downstream patient membership differ")
    if database == "mimiciii":
        exclusion = root / "reusable_exclusion_list/mimiciii_excluded_2594_subject_ids.txt"
        excluded = set(exclusion.read_text().splitlines())
        if len(excluded) != 2594 or excluded & set(map(str, data["name"])):
            raise ValueError("MIMIC-III global deduplication check failed")
    cohorts, cohort_audit = cohort_counts(data, parts, database)
    del data, payload, parts
    release_memory()
    print(f"Statistics {spec['database']}: reading training-cache timestamps", flush=True)
    cache = torch.load(paths["cache"], map_location="cpu", weights_only=False)
    for role, split in zip(ROLES, cache):
        recorded = metadata["splits"][role]
        if len(split["data"]) != recorded["chunks"]:
            raise ValueError(f"{role} chunk count differs from the sidecar")
        if sum(int(r["length"]) for r in split["data"]) != recorded["events"]:
            raise ValueError(f"{role} event count differs from the sidecar")
    timestamp, lengths = timestamp_counts(cache[0]["data"])
    timestamp = {"data_version": VERSION, "database": database,
                 "database_label": spec["database"], "seed": SEED,
                 "window_hours": spec["window_hours"],
                 "scope": "training_chunks_after_window_before_masking", **timestamp}
    exposure = sampler_schedule(lengths)
    del cache, lengths
    release_memory()
    audit = {
        "data_version": VERSION, "database": database,
        "paths": {key: str(path.relative_to(root)) for key, path in paths.items()},
        "sha256": hashes, "shared_patient_partitions_verified": True,
        "cohort_rules": cohort_audit,
    }
    return cohorts, timestamp, exposure, audit

