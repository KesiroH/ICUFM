#!/usr/bin/env python3
"""Generate absolute metrics and paired patient-cluster bootstrap reports for the three public databases."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for path in (SCRIPT_DIR, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from utils.bootstrap import bootstrap_cohort, binary_metrics, load_prediction_table
from v30_config import (  # noqa: E402
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, OUTPUT_ROOT, SEED,
    build_downstream_units,
)




def prediction_path(unit):
    return OUTPUT_ROOT / unit.output_relpath / "test_predictions.npz"


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def build_rows(n_boot=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    units = build_downstream_units()
    tables = {
        unit.unit_id: load_prediction_table(prediction_path(unit))
        for unit in units
    }
    absolute, paired, cohorts = [], [], []
    for dataset in tuple(dict.fromkeys(unit.dataset for unit in units)):
        selected = [unit for unit in units if unit.dataset == dataset]
        cohort_tables = {unit.unit_id: tables[unit.unit_id] for unit in selected}
        ehrfm = next(unit for unit in selected if unit.model == "ehrfm")
        pairs = [
            (f"ehrfm-{baseline}", ehrfm.unit_id,
             next(unit for unit in selected if unit.model == baseline).unit_id)
            for baseline in ("gru", "transformer", "mlp", "logreg")
        ]
        result = bootstrap_cohort(
            cohort_tables, pairs, n_boot=n_boot, seed=seed
        )
        reference = tables[ehrfm.unit_id]
        cohorts.append({
            "dataset": dataset,
            "patient_clusters": len(np.unique(reference.cluster_ids)),
            "test_stays": len(reference.labels),
            "positive_stays": int(reference.labels.sum()),
            "prevalence": float(reference.labels.mean()),
        })
        for unit in selected:
            point = binary_metrics(
                tables[unit.unit_id].labels, tables[unit.unit_id].scores
            )
            interval = result["models"][unit.unit_id]
            absolute.append({
                "unit_id": unit.unit_id, "dataset": dataset,
                "model": unit.model, "auprc": point["auprc"],
                "auprc_low": interval["auprc"]["low"],
                "auprc_high": interval["auprc"]["high"],
                "auroc": point["auroc"],
                "auroc_low": interval["auroc"]["low"],
                "auroc_high": interval["auroc"]["high"],
                "train_seed": unit.seed, "bootstrap_seed": seed,
                "valid_bootstraps": n_boot,
            })
        for pair_name, target_id, comparator_id in pairs:
            for metric in ("auprc", "auroc"):
                interval = result["differences"][pair_name][metric]
                paired.append({
                    "dataset": dataset, "contrast": pair_name,
                    "target_unit": target_id,
                    "comparator_unit": comparator_id,
                    "metric": metric, "delta": interval["point"],
                    "delta_low": interval["low"],
                    "delta_high": interval["high"],
                    "valid_bootstraps": n_boot, "bootstrap_seed": seed,
                })
    if len(absolute) != 15 or len(paired) != 24 or len(cohorts) != 3:
        raise AssertionError("Report row counts violate the 15/24/3 contract")
    return absolute, paired, cohorts


def fmt(row, metric):
    return (
        f"{row[metric]:.4f} [{row[metric + '_low']:.4f}, "
        f"{row[metric + '_high']:.4f}]"
    )


def render(absolute, paired, cohorts):
    lines = [
        "# v3.0 split-aligned public mortality results", "",
        "MIMIC-III permanently excludes 2,594 cross-release matched patients. "
        "Pretraining and downstream adaptation share the same seed-67736 patient "
        "partitions. Intervals use 2,000 patient-cluster percentile bootstrap "
        "replicates with seed 3407.", "",
        "## Test cohorts", "",
        "| Dataset | Patients | ICU stays | Positive stays | Prevalence |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in cohorts:
        lines.append(
            f"| {row['dataset']} | {row['patient_clusters']:,} | "
            f"{row['test_stays']:,} | {row['positive_stays']:,} | "
            f"{100 * row['prevalence']:.2f}% |"
        )
    lines.extend((
        "", "## Absolute metrics", "",
        "| Dataset | Model | AUPRC (95% CI) | AUROC (95% CI) |",
        "|---|---|---:|---:|",
    ))
    for row in absolute:
        lines.append(
            f"| {row['dataset']} | {row['model']} | {fmt(row, 'auprc')} | "
            f"{fmt(row, 'auroc')} |"
        )
    lines.extend((
        "", "## Paired EHRFM differences", "",
        "| Dataset | Contrast | Metric | Difference (95% CI) |",
        "|---|---|---|---:|",
    ))
    for row in paired:
        lines.append(
            f"| {row['dataset']} | {row['contrast']} | "
            f"{row['metric'].upper()} | {row['delta']:.4f} "
            f"[{row['delta_low']:.4f}, {row['delta_high']:.4f}] |"
        )
    lines.extend((
        "", "## Interpretation boundary", "",
        "Confidence intervals condition on one fixed pretraining run and one "
        "fixed downstream run per model. They quantify held-out-patient sampling "
        "uncertainty and do not include training-seed variability. The current "
        "public input artifacts still lack a complete independently verifiable "
        "ICU-admission-time provenance sidecar; this version resolves patient "
        "deduplication and pretraining/downstream isolation only.",
    ))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    absolute, paired, cohorts = build_rows(args.replicates, args.seed)
    report_dir = OUTPUT_ROOT / "reports"
    write_csv(report_dir / "absolute_metrics_ci95.csv", absolute)
    write_csv(report_dir / "paired_differences_ci95.csv", paired)
    write_csv(report_dir / "test_cohorts.csv", cohorts)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "tables.md").write_text(
        render(absolute, paired, cohorts), encoding="utf-8"
    )
    (report_dir / "bootstrap_config.json").write_text(
        json.dumps({
            "replicates": args.replicates, "seed": args.seed,
            "sampling_unit": "patient cluster with replacement",
            "common_resamples_within_cohort": True,
            "training_uncertainty": "excluded; fixed seed 67736",
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }, indent=2) + "\n", encoding="utf-8",
    )
    print(
        f"report: absolute={len(absolute)} paired={len(paired)} "
        f"cohorts={len(cohorts)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
