#!/usr/bin/env python3
"""Remove categorical ICD positions without source timestamps from full-window MIMIC artifacts."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
RULES = {
    "mimiciii": {
        "source": Path("pretrain_data/mimic3_336h_dedup2594.pkl"),
        "destination": Path(
            "pretrain_data/mimic3_336h_dedup2594_no_untimed_icd.pkl"
        ),
        "features": frozenset(("Diagnosis", "Procedure")),
        "expected_removed": 94052,
    },
    "mimiciv": {
        "source": Path("pretrain_data/mimic4_336h.pkl"),
        "destination": Path("pretrain_data/mimic4_336h_no_untimed_icd.pkl"),
        "features": frozenset(("Diagnosis",)),
        "expected_removed": 94409,
    },
}


def sha256_file(path, block_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def counts(data):
    return {
        "patients": len(data["x"]),
        "icu_stays": sum(len(stays) for stays in data["x"]),
        "events": sum(len(stay) for stays in data["x"] for stay in stays),
    }


def aligned_field_digest(data, key):
    """Verify that cleaning preserves patient order, labels, and aligned auxiliary arrays."""
    if key not in data:
        return None
    return hashlib.sha256(
        pickle.dumps(data[key], protocol=pickle.HIGHEST_PROTOCOL)
    ).hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def validate_existing(destination, manifest_path, source_hash, rule):
    if not (destination.is_file() and manifest_path.is_file()):
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "source_sha256": source_hash,
        "output_sha256": sha256_file(destination),
        "removed_events": rule["expected_removed"],
        "remaining_forbidden_events": 0,
    }
    if all(manifest.get(key) == value for key, value in expected.items()):
        return manifest
    raise ValueError(f"Existing cleaned artifact identity conflict: {destination}")


def clean_database(database, force=False):
    rule = RULES[database]
    source = REPO_ROOT / rule["source"]
    destination = REPO_ROOT / rule["destination"]
    manifest_path = destination.with_suffix(".manifest.json")
    source_hash = sha256_file(source)
    if not force:
        existing = validate_existing(
            destination, manifest_path, source_hash, rule
        )
        if existing is not None:
            print(f"Reusing verified cleaned artifact: {destination}", flush=True)
            return existing

    print(f"Loading {database}: {source}", flush=True)
    with source.open("rb") as handle:
        data = pickle.load(handle)
    before = counts(data)
    aligned_keys = tuple(
        key for key in ("y", "name", "offsets", "death_hours")
        if key in data
    )
    before_digests = {
        key: aligned_field_digest(data, key) for key in aligned_keys
    }

    removed_by_feature = {}
    removed = 0
    affected_patients = 0
    affected_stays = 0
    cleaned_x = []
    for patient_stays in data["x"]:
        patient_affected = False
        cleaned_stays = []
        for stay in patient_stays:
            forbidden = [event for event in stay
                         if event[1] in rule["features"]]
            nonzero = [event for event in forbidden if float(event[0]) != 0.0]
            if nonzero:
                raise ValueError(
                    f"{database} candidate untimed fields contain nonzero time; refusing incorrect removal: "
                    f"feature={nonzero[0][1]!r}, time={nonzero[0][0]!r}"
                )
            if forbidden:
                affected_stays += 1
                patient_affected = True
                removed += len(forbidden)
                for event in forbidden:
                    feature = str(event[1])
                    removed_by_feature[feature] = removed_by_feature.get(feature, 0) + 1
            cleaned_stay = [event for event in stay
                            if event[1] not in rule["features"]]
            if not cleaned_stay:
                raise ValueError(f"{database} cleaning produced an empty stay; refusing output")
            cleaned_stays.append(cleaned_stay)
        affected_patients += int(patient_affected)
        cleaned_x.append(cleaned_stays)

    if removed != rule["expected_removed"]:
        raise ValueError(
            f"{database} removed-position count is incorrect: {removed} != "
            f"{rule['expected_removed']}"
        )
    cleaned = dict(data)
    cleaned["x"] = cleaned_x
    metadata = dict(cleaned.get("metadata") or {})
    metadata["untimed_icd_filter"] = {
        "status": "removed_globally_before_pretraining_and_downstream",
        "source_tables": (
            ["DIAGNOSES_ICD", "PROCEDURES_ICD"]
            if database == "mimiciii" else ["diagnoses_icd"]
        ),
        "removed_features": sorted(rule["features"]),
        "removed_events": removed,
        "scope": "all retained events in the complete artifact",
    }
    cleaned["metadata"] = metadata
    after = counts(cleaned)
    if before["patients"] != after["patients"]:
        raise AssertionError("Cleaning changed the patient count")
    if before["icu_stays"] != after["icu_stays"]:
        raise AssertionError("Cleaning changed the stay count")
    if before["events"] - after["events"] != removed:
        raise AssertionError("Before/after event counts do not reconcile")
    remaining = sum(
        event[1] in rule["features"]
        for patient_stays in cleaned["x"]
        for stay in patient_stays
        for event in stay
    )
    if remaining:
        raise AssertionError("Forbidden events remain after cleaning")
    after_digests = {
        key: aligned_field_digest(cleaned, key) for key in aligned_keys
    }
    if before_digests != after_digests:
        raise AssertionError("Cleaning changed labels, patient order, or auxiliary arrays")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.tmp.{os.getpid()}")
    print(f"Atomically writing: {destination}", flush=True)
    try:
        with temporary.open("wb") as handle:
            pickle.dump(cleaned, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    output_hash = sha256_file(destination)
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "database": database,
        "source_path": str(rule["source"]),
        "source_sha256": source_hash,
        "output_path": str(rule["destination"]),
        "output_sha256": output_hash,
        "removed_features": sorted(rule["features"]),
        "removed_events": removed,
        "removed_by_feature": removed_by_feature,
        "affected_patients": affected_patients,
        "affected_stays": affected_stays,
        "remaining_forbidden_events": 0,
        "before_counts": before,
        "after_counts": after,
        "aligned_field_sha256": after_digests,
        "patient_and_stay_order_preserved": True,
        "labels_preserved": True,
        "policy": (
            "Use this artifact for both pretraining and public downstream tasks; forbidden tokens are absent from both."
        ),
    }
    atomic_json(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    del data, cleaned, cleaned_x
    gc.collect()
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", choices=("mimiciii", "mimiciv", "all"),
                        default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    databases = ("mimiciii", "mimiciv") if args.database == "all" else (args.database,)
    for database in databases:
        clean_database(database, force=args.force)


if __name__ == "__main__":
    main()
