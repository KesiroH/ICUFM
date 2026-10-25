#!/usr/bin/env python3
"""Export approved matcher rows to the existing public-preparation interface.

Preview only unless --run is explicit. This adapter changes no matching,
filtering, partition, caching, or training algorithm and never unpickles data.
Generated identifiers and provenance are private patient-level derivatives.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
COMPONENT = ROOT / "source_components/mimic336/ehrfm_pretrain"
EXCLUSION_COUNT = 2594
NORMALIZATION_VERSION = "mimic-cross-version-v1"
INPUT_KEYS = ("mimiciii_pkl", "mimiciii_index", "mimiciv_pkl", "mimiciv_index")
FILTER_SHA256 = "6c2b018fff9f2c68c3b8a3b7831e7ed48135c9e619f29663cee1317b1fa37710"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_filter():
    """Use the supplied validator verbatim, without importing training code."""
    path = COMPONENT / "filter_mimiciii_overlaps.py"
    if sha256_file(path) != FILTER_SHA256:
        raise ValueError("Supplied exclusion validator has changed; re-audit the component")
    name = "ehrfm_supplied_mimic336_filter"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def export_exclusions(matches, match_summary, input_paths, output_dir, *, expected_count=EXCLUSION_COUNT):
    """Validate/copy accepted rows; expected_count is injectable only for tests.

    The CLI always requires 2594 for compatibility with the unchanged study
    preparation code. Source hashes verify supplied input identity, not that a
    historical paper run produced the rows. The original match_summary does
    not hash its output CSV, so this is not an authenticity certification.
    """
    matches, match_summary, output = Path(matches), Path(match_summary), Path(output_dir)
    if output.exists():
        raise FileExistsError("Refusing to replace an existing exclusion directory")
    if set(input_paths) != set(INPUT_KEYS):
        raise ValueError("Both source PKLs and both source indices must be supplied")
    if expected_count <= 0:
        raise ValueError("Expected count must be positive")
    # Pin the exact CSV/JSON bytes consumed, so a concurrent edit cannot make
    # the published files and their provenance disagree.
    before_matches = sha256_file(matches)
    before_summary = sha256_file(match_summary)
    summary = json.loads(match_summary.read_text(encoding="utf-8"))
    if summary.get("normalization_version") != NORMALIZATION_VERSION:
        raise ValueError("Matching normalization version differs from the supplied source")
    if summary.get("mode") != "report_only_no_patient_data_written":
        raise ValueError("Expected the original report-only matching summary")
    if summary.get("counts", {}).get("proposed_exclusions") != expected_count:
        raise ValueError("Matching summary exclusion count is not the study-required count")
    input_hashes = {}
    for key in INPUT_KEYS:
        digest = sha256_file(input_paths[key])
        if summary.get("inputs", {}).get(key, {}).get("sha256") != digest:
            raise ValueError("Source hash differs from matching summary: " + key)
        input_hashes[key] = digest
    exclusions = source_filter().load_approved_exclusions(matches, expected_count=expected_count)
    for row in exclusions:
        if min(row.mimiciii_index, row.mimiciv_index) < 0:
            raise ValueError("Patient indices must be non-negative")
        for subject in (row.mimiciii_subject_id, row.mimiciv_subject_id):
            if not subject.strip() or any(char in subject for char in "\r\n"):
                raise ValueError("Blank or multiline patient identifier")
    if before_matches != sha256_file(matches) or before_summary != sha256_file(match_summary):
        raise ValueError("Matching artifacts changed during validation")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ehrfm-exclusions-", dir=output.parent) as temporary:
        stage = Path(temporary) / "complete"
        stage.mkdir()
        ids = stage / "mimiciii_excluded_2594_subject_ids.txt"
        pairs = stage / "mimiciii_excluded_2594_pairs.csv"
        ids.write_text("\n".join(row.mimiciii_subject_id for row in exclusions) + "\n", encoding="utf-8")
        shutil.copyfile(matches, pairs)
        if sha256_file(pairs) != before_matches:
            raise ValueError("Matching CSV changed during export")
        provenance = {
            "schema_version": 1,
            "normalization_version": NORMALIZATION_VERSION,
            "excluded_patients": len(exclusions),
            "source_input_sha256": input_hashes,
            "matches_sha256": before_matches,
            "match_summary_sha256": before_summary,
            "matcher_source_sha256": sha256_file(COMPONENT / "match_mimic_patients.py"),
            "validator_source_sha256": FILTER_SHA256,
            "subject_ids_sha256": sha256_file(ids),
            "pairs_sha256": sha256_file(pairs),
            "source_data_unpickled": False,
            "partitions_or_models_created": False,
            "result_authentication": "not_established_by_this_export",
            "privacy": "Identifiers, pair tables and this sidecar stay in the authorized environment",
        }
        (stage / "matching_export_provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError("Exclusion directory appeared during export; refusing replacement")
        os.rename(stage, output)
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--match-summary", type=Path, required=True)
    for key in INPUT_KEYS:
        parser.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reusable_exclusion_list")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true", help="Export a reviewed selection; never trains or modifies source data")
    action.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.run:
        print("Preview only: validate original matching/input hashes and export exactly 2594 reviewed pairs.")
        print("No inputs read or outputs written. Use --run only after reviewing the selection in the authorized environment.")
        return 0
    try:
        result = export_exclusions(args.matches, args.match_summary,
                                   {key: getattr(args, key) for key in INPUT_KEYS}, args.output_dir)
    except (OSError, ValueError, KeyError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(json.dumps({"status": "EXPORTED", "excluded_patients": result["excluded_patients"],
                      "source_data_changed": False, "models_trained": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
