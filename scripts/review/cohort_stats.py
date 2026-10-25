#!/usr/bin/env python3
"""Recount aggregate cohorts/input structure from authorized local artifacts and a registry.

Reuse recount_database without reading old performance tables or training.
The statistics_inputs mapping contains database/data/partitions/cache/window_hours
for mimiciii, mimiciv, and eicu. Paths are relative to --root; cache JSON sidecars
are required. The MIMIC-III exclusion list remains private. Outputs omit patient
IDs, sample labels, and predictions; sampler summaries describe planned exposure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


SOURCE_ROOT = Path(__file__).resolve().parents[2]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from scripts.review.cohort_statistics import (  # noqa: E402
    SEED, STAGES, recount_database, write_csv, write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="Authorized local data and partition/cache root")
    parser.add_argument("--registry", type=Path, required=True,
                        help="Local JSON registry containing statistics_inputs")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New aggregate-statistics directory; refuse to overwrite")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.output_dir.exists():
        parser.error("Output directory already exists; choose a new directory")
    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    specs = registry.get("statistics_inputs")
    if not isinstance(specs, dict):
        parser.error("Registry requires a statistics_inputs object")
    databases = ("mimiciii", "mimiciv", "eicu")
    for database in databases:
        if not isinstance(specs.get(database), dict):
            parser.error(f"Registry lacks {database} configuration")
        missing = set(("database", "data", "partitions", "cache", "window_hours")) - set(specs[database])
        if missing:
            parser.error(f"{database} configuration lacks fields: {sorted(missing)}")
        for key in ("data", "partitions", "cache"):
            path = (root / specs[database][key]).resolve()
            if not path.is_relative_to(root):
                parser.error(f"{database} {key} path must lie within --root")

    cohorts, timestamps, schedules, audit = [], [], [], []
    for database in databases:
        counts, timestamp, exposure, provenance = recount_database(
            database, specs[database], root)
        cohorts.extend(counts)
        timestamps.append(timestamp)
        schedules.append({
            "database": database, "seed": SEED,
            "scope": "deterministic_sampler_schedule_not_training_completion",
            "world_size": 4, "per_rank_batch": 32, **exposure,
        })
        audit.append({
            "database": database, "source_sha256": provenance["sha256"],
            "shared_patient_partitions_verified": provenance["shared_patient_partitions_verified"],
            "cohort_rules": provenance["cohort_rules"],
        })

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "public_cohort_flow.csv", cohorts)
    write_csv(output / "public_outcome_inventory_before_task_filters.csv",
              [row for row in cohorts if row["filter_stage"] == STAGES[0]])
    write_csv(output / "pretraining_timestamp_structure.csv", timestamps)
    write_csv(output / "pretraining_sampler_schedule_by_database.csv", schedules)
    write_json(output / "statistics_audit.json", {
        "schema_version": 1, "seed": SEED,
        "scope": "aggregate_cohort_and_input_statistics_only",
        "performance_recomputed": False,
        "prediction_identity_verified": False,
        "databases": audit,
    })
    print(f"Generated aggregate statistics: {output}")


if __name__ == "__main__":
    main()
