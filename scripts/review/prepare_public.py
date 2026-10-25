#!/usr/bin/env python3
"""Rebuild public deduplication, untimed-ICD cleaning, and unchanged-member partitions; preview by default."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    steps = [
        "Authorized users must supply canonical datasets and reviewed 2594-patient exclusions/pairs; the recovered matcher and export_mimic_exclusions.py provide the source-level handoff.",
        "Call the original deduplicate_mimiciii to remove matched patients globally from MIMIC-III.",
        "Call the original build_all_splits on the deduplicated datasets before untimed-ICD cleaning, using seed 67736.",
        "Call the original clean_database to remove untimed MIMIC-III Diagnosis/Procedure and MIMIC-IV Diagnosis positions.",
        "Call the original rebind_existing_splits to preserve patient order/membership while binding the cleaned data.",
        "Then use run_experiment.py --unit cache/<database> --run to build pretraining caches.",
    ]
    for number, step in enumerate(steps, 1):
        print(f"{number}. {step}", flush=True)
    if not args.run:
        return 0
    directory = ROOT / "scripts/v3.0_public_split67736"
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location("review_v30_prepare", directory / "prepare_v3.0.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    required = [ROOT / value for value in module.SOURCE_DATA.values()]
    required += [ROOT / module.EXCLUSION_LIST, ROOT / module.EXCLUSION_PAIRS]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing authorized inputs:\n" + "\n".join(missing))
    module.deduplicate_mimiciii()
    old_root = module.PRE_FILTER_SPLIT_ROOT
    old_manifest = old_root / "split_manifest.json"
    if not old_manifest.is_file():
        if old_root.exists() and any(old_root.iterdir()):
            raise FileExistsError("Incomplete pre-cleaning partition directory; inspect manually or use a new EHRFM_V30_OUTPUT_ROOT")
        canonical_data = module.CANONICAL_DATA
        canonical_root = module.SPLIT_ROOT
        try:
            
            module.CANONICAL_DATA = dict(module.DEDUP_DATA)
            module.SPLIT_ROOT = old_root
            module.build_all_splits()
        finally:
            module.CANONICAL_DATA = canonical_data
            module.SPLIT_ROOT = canonical_root
    else:
        manifest = json.loads(old_manifest.read_text(encoding="utf-8"))
        if manifest.get("seed") != 67736:
            raise ValueError("Existing pre-cleaning partition seed is not 67736")
        rows = {row["database"]: row for row in manifest["databases"]}
        for database, path in module.DEDUP_DATA.items():
            if rows[database]["data_sha256"] != module.sha256_file(ROOT / path):
                raise ValueError(f"Existing {database} pre-cleaning partitions do not match the source artifact")
    for database in ("mimiciii", "mimiciv"):
        module.clean_database(database)
    module.rebind_existing_splits()
    print("Current public partitions are prepared; no models trained or performance results generated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
