#!/usr/bin/env python3
"""Audit that untimed ICD tokens are absent from both pretraining and downstream inputs."""

from __future__ import annotations

import gc
import json
import pickle
import sys
from pathlib import Path

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for path in (SCRIPT_DIR, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dataset.pretrain_mortality import load_pretrain_mortality_common  # noqa: E402
from v30_config import CACHE_ROOT, CANONICAL_DATA, OUTPUT_ROOT, SEED, SPLIT_ROOT  # noqa: E402


RULES = {
    "mimiciii": {"features": {"Diagnosis", "Procedure"}, "expected": 94052},
    "mimiciv": {"features": {"Diagnosis"}, "expected": 94409},
}


def partition_path(database):
    return SPLIT_ROOT / f"{database}_patient_partitions_seed{SEED}.pkl"


def audit_database(database):
    rule = RULES[database]
    data_path = REPO_ROOT / CANONICAL_DATA[database]
    manifest_path = data_path.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["removed_events"] != rule["expected"]:
        raise ValueError(f"{database} manifest removal count is incorrect")
    if manifest["remaining_forbidden_events"] != 0:
        raise ValueError(f"{database} manifest reports remaining forbidden events")

    with data_path.open("rb") as handle:
        data = pickle.load(handle)
    remaining_artifact = sum(
        event[1] in rule["features"]
        for patient_stays in data["x"]
        for stay in patient_stays
        for event in stay
    )
    if remaining_artifact:
        raise ValueError(f"{database} cleaned artifact still has {remaining_artifact} forbidden positions")
    del data
    gc.collect()

    cache_path = CACHE_ROOT / f"{database}_w336.pth"
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    cache_forbidden = {}
    for role, record in zip(("train", "validation", "test"), cache):
        present = sorted(set(record["lab_strings"]) & rule["features"])
        cache_forbidden[role] = present
        if present:
            raise ValueError(f"{database} pretraining cache {role} still contains {present}")
    del cache
    gc.collect()

    x, y, names, train, validation, test, folds = load_pretrain_mortality_common(
        str(data_path), SEED, landmark_hours=48.0, max_tokens=1024,
        patient_partitions_path=str(partition_path(database)),
    )
    downstream = {}
    for role, indices in (("train", train), ("validation", validation),
                          ("test", test)):
        forbidden = sum(
            event[1] in rule["features"]
            for index in indices for event in x[index]
        )
        downstream[role] = {
            "stays_before_min_items": len(indices),
            "forbidden_events": forbidden,
        }
        if forbidden:
            raise ValueError(f"{database} downstream {role} still contains forbidden positions")

    return {
        "database": database,
        "data_path": str(CANONICAL_DATA[database]),
        "removed_events": manifest["removed_events"],
        "remaining_in_artifact": remaining_artifact,
        "remaining_in_pretraining_cache": cache_forbidden,
        "remaining_in_downstream_48h_view": downstream,
        "patient_and_stay_order_preserved": manifest["patient_and_stay_order_preserved"],
        "labels_preserved": manifest["labels_preserved"],
    }


def main():
    rows = [audit_database(database) for database in ("mimiciii", "mimiciv")]
    split_manifest = json.loads(
        (SPLIT_ROOT / "split_manifest.json").read_text(encoding="utf-8")
    )
    if not all(row["membership_sha256_equal_to_pre_filter"]
               for row in split_manifest["databases"]):
        raise ValueError("Partition membership changed in at least one database")
    units = __import__("v30_config").build_downstream_units()
    stale = [unit.unit_id for unit in units
             if unit.database in RULES
             and "no_untimed_icd" not in unit.data_relpath]
    if stale:
        raise ValueError(f"Downstream units still reference old artifacts: {stale}")
    payload = {
        "schema_version": 1, "status": "PASS",
        "seed": SEED,
        "split_membership_preserved_for_all_databases": True,
        "databases": rows,
        "downstream_min_items_effect": json.loads((
            OUTPUT_ROOT / "downstream_cohort_change_after_untimed_icd_filter.json"
        ).read_text(encoding="utf-8")),
    }
    path = OUTPUT_ROOT / "untimed_icd_filter_audit.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
