#!/usr/bin/env python3
"""Build three-outcome patient partitions, 80 folds, and anonymous acceptance counts without training or overwriting."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import pickle
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import renmin_more_time as R  # noqa: E402


SEED = 67736
BUDGET_FOLDS = (1, 2, 4, 8, 16, 80)
TASKS = ("renmin_mortality_time", "renmin_crrt_time", "renmin_delayed_weaning_time")


def count_row(names, indices, labels, *, task, split, stage, budget=""):
    """Export aggregate counts only, not patient or stay identifiers."""
    positive = sum(int(labels[i]) for i in indices)
    return {
        "data_version": R.RENMIN_SPLIT_PROTOCOL, "split_protocol": R.RENMIN_SPLIT_PROTOCOL,
        "task": task, "split": split, "filter_stage": stage,
        "label_budget": budget, "patients": len({R._patient_of(names[i]) for i in indices}),
        "icu_stays": len(indices), "positive_stays": positive,
        "prevalence": positive / len(indices) if indices else 0.0,
    }


def filter_current_tasks(data_path, names, payload, counts, labels):
    """Reuse actual task eligibility/onvent labels for counts without training or bin fitting."""
    partitions = [payload["train"], payload["validation"], payload["test"]]
    cohorts, budgets = [], []
    for task in TASKS:
        all_groups = partitions + payload["folds"]
        if task == "renmin_delayed_weaning_time":
            keep, overrides = R._delayed_onvent_cohort_and_labels(data_path, window_hours=48.0)
            eligible = [[i for i in group if keep[i]] for group in all_groups]
            outcome = [overrides.get(i, 0) for i in range(len(names))]
        else:
            key = "mortality" if task == "renmin_mortality_time" else "crrt"
            eligible = R._filter_landmark(data_path, key, all_groups, window_hours=48.0)
            label_index = 0 if key == "mortality" else 1
            outcome = [int(row[label_index]) for row in labels]
        final = [[i for i in group if counts[i] >= 5] for group in eligible]
        for groups, stage in ((eligible, "task_eligible_before_min_inputs"),
                              (final, "after_min_inputs")):
            for role, indices in zip(("train", "validation", "test"), groups[:3]):
                cohorts.append(count_row(names, indices, outcome, task=task,
                                         split=role, stage=stage))
        previous = set()
        for k in BUDGET_FOLDS:
            selected = [i for fold in final[3:3+k] for i in fold]
            if not previous <= set(selected):
                raise AssertionError("Label budgets are not nested prefixes of patient folds")
            previous = set(selected)
            budgets.append(count_row(
                names, selected, outcome, task=task, split="train", stage="after_min_inputs",
                budget="100%" if k == 80 else f"{k}%"))
        if previous != set(final[0]):
            raise AssertionError("The 100% label budget does not cover all eligible training stays")
    return cohorts, budgets




def prepare(data_path, output_dir, seed=SEED, n_folds=80, include_task_counts=True):
    """Convert a trusted local PKL to private patient-partition JSON; require a new output directory."""
    data_path, output_dir = Path(data_path).resolve(), Path(output_dir).resolve()
    if seed != SEED or n_folds != 80:
        raise ValueError("This release requires seed 67736 and 80 patient folds")
    if output_dir.exists():
        raise FileExistsError("Output directory exists; use a new directory without overwriting artifacts")
    if data_path == output_dir or data_path in output_dir.parents:
        raise ValueError("Output directory cannot be inside the source-file path")
    digest = R._sha256_file(data_path)
    
    with data_path.open("rb") as handle:
        data = pickle.load(handle)
    labels = data["y"]
    names = data["names"]
    if len(data["x"]) != len(names):
        raise ValueError("Hospital x, y, and names must have matching sample counts")
    payload = R.build_patient3_partitions(labels, names, seed, n_folds)
    payload["data_sha256"] = digest
    repeated = R.build_patient3_partitions(labels, names, seed, n_folds)
    if any(payload[key] != repeated[key]
           for key in ("train", "validation", "test", "folds", "identity_sha256")):
        raise AssertionError("Same-seed three-outcome patient artifacts are nondeterministic")
    audit = R.validate_patient_partitions(names, payload["train"], payload["validation"],
                                         payload["test"], payload["folds"], n_folds)
    folds = []
    for fold_id, indices in enumerate(payload["folds"]):
        positive_patients = []
        for label_index in R.STRATIFY_LABELS:
            positive_patients.append(len({R._patient_of(names[i]) for i in indices if labels[i][label_index]}))
        folds.append({"fold": fold_id + 1,
                      "patients": len({R._patient_of(names[i]) for i in indices}),
                      "stays": len(indices), "positive_patients_by_outcome": positive_patients})
    
    input_counts = [sum(1 for q in R._iter_atomic_quads(quads) if q[0] < 48.0)
                    for quads in data["x"]] if include_task_counts else []
    del data
    gc.collect()
    cohorts, budgets = (filter_current_tasks(str(data_path), names, payload, input_counts, labels)
                        if include_task_counts else ([], []))
    if R._sha256_file(data_path) != digest:
        raise RuntimeError("Source PKL changed during construction; canceling output")
    report = {"data_version": R.RENMIN_SPLIT_PROTOCOL, "protocol": R.RENMIN_SPLIT_PROTOCOL,
              "generated_at": datetime.now(timezone.utc).isoformat(),
              "status": "PASS_PATIENT3_PARTITIONS_AND_FOLDS",
              "stratify_labels": list(R.STRATIFY_LABELS),
              "stratify_outcomes": list(R.STRATIFY_OUTCOMES),
              "data_sha256": digest, "identity_sha256": payload["identity_sha256"],
              **audit, "deterministic_rebuild": True,
              "performance_recomputed": False,
              "fold_counts": folds}
    output_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
    partition_path = output_dir / "partitions.json"
    R._atomic_write_json(partition_path, payload)
    R.load_explicit_partitions(partition_path, data_path, seed, len(names), n_folds,
                               names=names, y=labels, require_patient_folds=True)
    report["partition_file_sha256"] = R._sha256_file(partition_path)
    R._atomic_write_json(output_dir / "audit.json", report)
    R._atomic_write_json(output_dir / "task_cohorts.json", cohorts)
    R._atomic_write_json(output_dir / "label_budget_counts.json", budgets)
    return {k: v for k, v in report.items() if k != "fold_counts"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=ROOT / "data/renmin/renmin_v2.4.pkl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runtime/review/renmin_patient3_v2")
    parser.add_argument("--skip-task-counts", action="store_true",
                        help="Build/validate only partitions/folds, without clinical task-cohort counts")
    args = parser.parse_args()
    result = prepare(args.data_path, args.output_dir, include_task_counts=not args.skip_task_counts)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
