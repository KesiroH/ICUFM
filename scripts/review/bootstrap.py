#!/usr/bin/env python3
"""Compute patient-cluster bootstrap summaries from a private local prediction manifest.

Manifest schema: cohorts entries contain cohort_id, model-name-to-NPZ tables,
and pairs of [pair_id,target_model,comparator_model]. NPZ paths are relative to
the manifest and require labels/scores/sample_ids/cluster_ids. Keep manifests
and patient-level derivatives in authorized environments. This adapter reuses
the existing metrics and resampling rules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


SOURCE_ROOT = Path(__file__).resolve().parents[2]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from utils.bootstrap import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, bootstrap_cohort, load_prediction_table,
)


def summarize_manifest(manifest_path, replicates=BOOTSTRAP_REPLICATES,
                       seed=BOOTSTRAP_SEED):
    """Use one common set of patient-cluster draws for all models within each test cohort."""
    if replicates <= 0:
        raise ValueError("replicates must be a positive integer")
    manifest_path = Path(manifest_path).resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Manifest must be a JSON object")
    cohorts = payload.get("cohorts")
    if not isinstance(cohorts, list) or not cohorts:
        raise ValueError("cohorts must be a nonempty array")
    rows, seen = [], set()
    for spec in cohorts:
        if not isinstance(spec, dict):
            raise ValueError("Each cohort must be an object")
        cohort_id = spec.get("cohort_id")
        if not isinstance(cohort_id, str) or not cohort_id or cohort_id in seen:
            raise ValueError("cohort_id must be a unique nonempty string")
        seen.add(cohort_id)
        paths = spec.get("tables")
        if not isinstance(paths, dict) or not paths:
            raise ValueError("tables must be a nonempty mapping from model names to NPZ paths")
        if any(not isinstance(name, str) or not name
               or not isinstance(path, str) or not path
               for name, path in paths.items()):
            raise ValueError("Model names and NPZ paths must be nonempty strings")
        pairs = spec.get("pairs", [])
        if not isinstance(pairs, list):
            raise ValueError("pairs must be an array")
        pair_ids = set()
        for pair in pairs:
            if (not isinstance(pair, list) or len(pair) != 3
                    or any(not isinstance(value, str) or not value for value in pair)):
                raise ValueError("Each pair must be [pair_id, target_model, comparator_model]")
            if pair[0] in pair_ids:
                raise ValueError("Duplicate pair_id within one cohort")
            pair_ids.add(pair[0])
        tables = {
            name: load_prediction_table(manifest_path.parent / path)
            for name, path in paths.items()
        }
        result = bootstrap_cohort(tables, pairs, n_boot=replicates, seed=seed)
        rows.append({"cohort_id": cohort_id, **result})
    return {
        "schema_version": 1,
        "analysis": {
            "replicates": replicates, "seed": seed,
            "sampling_unit": "patient_cluster_with_replacement",
            "cluster_multiplicity": "preserved",
            "common_resamples_within_test_cohort": True,
            "auprc": "sklearn_auc_of_precision_recall_curve",
            "ci": "percentile_2.5_97.5",
            "paired_difference": "target_minus_comparator",
            "training_seed_uncertainty": "excluded_fixed_model",
            "multiple_comparison_correction": "none_pointwise_intervals",
        },
        "cohorts": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="New aggregate JSON output; refuse to overwrite existing results")
    parser.add_argument("--replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new filename")
    result = summarize_manifest(args.manifest, args.replicates, args.seed)
    content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(content)
    print(f"Generated aggregate results: {args.output}")


if __name__ == "__main__":
    main()
