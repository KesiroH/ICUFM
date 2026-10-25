"""Create an audited MIMIC-III derivative from approved overlap matches."""

import argparse
import csv
import hashlib
import json
import os
import pickle
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


PATIENT_FIELDS = {"x", "y", "name", "offsets"}
REQUIRED_CSV_FIELDS = {
    "mimiciii_subject_id",
    "mimiciv_subject_id",
    "mimiciii_index",
    "mimiciv_index",
    "decision",
}


@dataclass(frozen=True)
class Exclusion:
    mimiciii_index: int
    mimiciv_index: int
    mimiciii_subject_id: str
    mimiciv_subject_id: str


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_approved_exclusions(
    csv_path: Path | str, expected_count: int = 2594
) -> list[Exclusion]:
    with Path(csv_path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_CSV_FIELDS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing exclusion CSV fields: {sorted(missing)}")
        raw_rows = list(reader)

    if len(raw_rows) != expected_count:
        raise ValueError(f"expected {expected_count} exclusions, found {len(raw_rows)}")

    exclusions = []
    seen_indices: set[int] = set()
    seen_left_ids: set[str] = set()
    seen_right_ids: set[str] = set()
    seen_right_indices: set[int] = set()
    for line_number, row in enumerate(raw_rows, start=2):
        if row["decision"] != "high_confidence":
            raise ValueError(f"row {line_number} is not high_confidence")
        try:
            left_index = int(row["mimiciii_index"])
            right_index = int(row["mimiciv_index"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"row {line_number} has a non-integer patient index") from exc
        left_id = str(row["mimiciii_subject_id"])
        right_id = str(row["mimiciv_subject_id"])
        if left_index in seen_indices:
            raise ValueError(f"duplicate MIMIC-III index: {left_index}")
        if left_id in seen_left_ids:
            raise ValueError(f"duplicate MIMIC-III subject ID: {left_id}")
        if right_id in seen_right_ids:
            raise ValueError(f"duplicate MIMIC-IV subject ID: {right_id}")
        if right_index in seen_right_indices:
            raise ValueError(f"duplicate MIMIC-IV index: {right_index}")
        seen_indices.add(left_index)
        seen_left_ids.add(left_id)
        seen_right_ids.add(right_id)
        seen_right_indices.add(right_index)
        exclusions.append(Exclusion(left_index, right_index, left_id, right_id))
    return exclusions


def _is_patient_aligned(value: Any, patient_count: int) -> bool:
    if isinstance(value, (str, bytes, dict)):
        return False
    try:
        return len(value) == patient_count
    except TypeError:
        return False


def _validate_source_index(source_index: Sequence[int], patient_count: int) -> list[int]:
    index = [int(value) for value in source_index]
    if len(index) != patient_count or set(index) != set(range(patient_count)):
        raise ValueError("source index is not a complete permutation")
    return index


def validate_filtered_data(
    data: dict[str, Any], output_index: Sequence[int], expected_patients: int
) -> None:
    missing = PATIENT_FIELDS - set(data)
    if missing:
        raise ValueError(f"filtered data is missing fields: {sorted(missing)}")
    for field in PATIENT_FIELDS:
        if len(data[field]) != expected_patients:
            raise ValueError(
                f"filtered field {field} has {len(data[field])} patients; "
                f"expected {expected_patients}"
            )
    index = [int(value) for value in output_index]
    if len(index) != expected_patients or set(index) != set(range(expected_patients)):
        raise ValueError("filtered index is not a complete permutation")
    names = [str(value) for value in data["name"]]
    if len(names) != len(set(names)):
        raise ValueError("filtered subject IDs are not unique")


def count_dataset(data: dict[str, Any], window: int) -> dict[str, int]:
    patients = len(data["x"])
    stays = 0
    events = 0
    for patient in data["x"]:
        stays += len(patient)
        for stay in patient:
            events += sum(float(event[0]) < window for event in stay)
    return {"patients": patients, "icu_stays": stays, "events": events}


def filter_patient_data(
    data: dict[str, Any],
    source_index: Sequence[int],
    exclusions: Sequence[Exclusion],
) -> tuple[dict[str, Any], list[int], dict[str, int]]:
    missing = PATIENT_FIELDS - set(data)
    if missing:
        raise ValueError(f"source data is missing fields: {sorted(missing)}")
    patient_count = len(data["x"])
    for field in PATIENT_FIELDS:
        if len(data[field]) != patient_count:
            raise ValueError(f"source patient field {field} is not aligned")
    index = _validate_source_index(source_index, patient_count)
    for key, value in data.items():
        if key not in PATIENT_FIELDS and _is_patient_aligned(value, patient_count):
            raise ValueError(f"ambiguous patient-aligned field: {key}")

    removed: set[int] = set()
    for exclusion in exclusions:
        position = int(exclusion.mimiciii_index)
        if position < 0 or position >= patient_count:
            raise ValueError(f"MIMIC-III index out of range: {position}")
        source_id = str(data["name"][position])
        if source_id != str(exclusion.mimiciii_subject_id):
            raise ValueError(
                f"subject ID mismatch at index {position}: "
                f"source={source_id}, report={exclusion.mimiciii_subject_id}"
            )
        if position in removed:
            raise ValueError(f"duplicate MIMIC-III index: {position}")
        removed.add(position)

    survivors = [position for position in range(patient_count) if position not in removed]
    old_to_new = {old: new for new, old in enumerate(survivors)}
    filtered: dict[str, Any] = {}
    for key, value in data.items():
        if key in PATIENT_FIELDS:
            filtered[key] = [value[position] for position in survivors]
        else:
            filtered[key] = value
    output_index = [old_to_new[position] for position in index if position in old_to_new]
    stats = {
        "source_patients": patient_count,
        "removed_patients": len(removed),
        "output_patients": len(survivors),
    }
    validate_filtered_data(filtered, output_index, len(survivors))
    return filtered, output_index, stats


def _atomic_pickle(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=path.name + ".tmp.", dir=path.parent
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=path.name + ".tmp.", dir=path.parent, text=True
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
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


def _file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _load_existing_provenance(
    provenance_path: Path, output_pkl: Path, output_index: Path,
    inputs: dict[str, dict[str, Any]], exclusion_signature: list[dict[str, Any]],
) -> dict[str, Any] | None:
    present = [path.exists() for path in (output_pkl, output_index, provenance_path)]
    if not any(present):
        return None
    if not all(present):
        raise FileExistsError("conflicting output artifacts already exist")
    try:
        with provenance_path.open(encoding="utf-8") as handle:
            provenance = json.load(handle)
    except Exception as exc:
        raise FileExistsError("conflicting output provenance already exists") from exc
    if provenance.get("inputs") != inputs or provenance.get("exclusions") != exclusion_signature:
        raise FileExistsError("conflicting output provenance already exists")
    outputs = provenance.get("outputs", {})
    if (
        outputs.get("pkl", {}).get("sha256") != sha256_file(output_pkl)
        or outputs.get("index", {}).get("sha256") != sha256_file(output_index)
    ):
        raise FileExistsError("conflicting output hashes already exist")
    return provenance


def publish_filtered_artifacts(
    *,
    source_pkl: Path | str,
    source_index: Path | str,
    exclusions: Sequence[Exclusion],
    output_pkl: Path | str,
    output_index: Path | str,
    provenance_path: Path | str,
    expected_source_hashes: dict[str, str],
    extra_inputs: dict[str, dict[str, Any]] | None = None,
    mimiciv_counts: dict[str, int] | None = None,
    window: int = 336,
) -> dict[str, Any]:
    source_pkl = Path(source_pkl)
    source_index = Path(source_index)
    output_pkl = Path(output_pkl)
    output_index = Path(output_index)
    provenance_path = Path(provenance_path)
    inputs = {
        "mimiciii_pkl": _file_record(source_pkl),
        "mimiciii_index": _file_record(source_index),
    }
    if extra_inputs:
        inputs.update(extra_inputs)
    for key in ("mimiciii_pkl", "mimiciii_index"):
        expected = expected_source_hashes.get(key)
        if not expected or inputs[key]["sha256"] != expected:
            raise ValueError(f"source hash mismatch for {key}")
    exclusion_signature = [
        {
            "mimiciii_index": row.mimiciii_index,
            "mimiciv_index": row.mimiciv_index,
            "mimiciii_subject_id": row.mimiciii_subject_id,
            "mimiciv_subject_id": row.mimiciv_subject_id,
        }
        for row in exclusions
    ]
    existing = _load_existing_provenance(
        provenance_path, output_pkl, output_index, inputs, exclusion_signature
    )
    if existing is not None:
        return existing

    with source_pkl.open("rb") as handle:
        data = pickle.load(handle)
    with source_index.open("rb") as handle:
        patient_index = pickle.load(handle)
    filtered, remapped_index, counts = filter_patient_data(
        data, patient_index, exclusions
    )
    _atomic_pickle(output_pkl, filtered)
    try:
        _atomic_pickle(output_index, remapped_index)
        with output_pkl.open("rb") as handle:
            reopened_data = pickle.load(handle)
        with output_index.open("rb") as handle:
            reopened_index = pickle.load(handle)
        validate_filtered_data(
            reopened_data, reopened_index, counts["output_patients"]
        )
        for key in ("mimiciii_pkl", "mimiciii_index"):
            path = source_pkl if key == "mimiciii_pkl" else source_index
            if sha256_file(path) != inputs[key]["sha256"]:
                raise RuntimeError(f"source changed while filtering: {key}")
        provenance = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "inputs": inputs,
            "exclusions": exclusion_signature,
            "counts": counts,
            "outputs": {
                "pkl": _file_record(output_pkl),
                "index": _file_record(output_index),
            },
        }
        if mimiciv_counts is not None:
            mimiciii_counts = count_dataset(reopened_data, window)
            normalized_mimiciv_counts = {
                "patients": int(mimiciv_counts["patients"]),
                "icu_stays": int(
                    mimiciv_counts.get("icu_stays", mimiciv_counts.get("stays"))
                ),
                "events": int(mimiciv_counts["events"]),
            }
            provenance["dataset_counts"] = {
                "mimiciii": mimiciii_counts,
                "mimiciv": normalized_mimiciv_counts,
            }
            provenance["table_counts"] = {
                key: mimiciii_counts[key] + normalized_mimiciv_counts[key]
                for key in ("patients", "icu_stays", "events")
            }
            provenance["table_counts"]["window_hours"] = int(window)
        _atomic_json(provenance_path, provenance)
        return provenance
    except Exception:
        for path in (output_pkl, output_index):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        raise


def _audit_records(summary_path: Path) -> dict[str, dict[str, Any]]:
    with summary_path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    inputs = summary.get("inputs", {})
    required = {"mimiciii_pkl", "mimiciii_index", "mimiciv_pkl", "mimiciv_index"}
    if required - set(inputs):
        raise ValueError("match summary is missing audited input hashes")
    return inputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-pkl", required=True, type=Path)
    parser.add_argument("--source-index", required=True, type=Path)
    parser.add_argument("--mimiciv-pkl", required=True, type=Path)
    parser.add_argument("--mimiciv-index", required=True, type=Path)
    parser.add_argument("--exclusions-csv", required=True, type=Path)
    parser.add_argument("--match-summary", required=True, type=Path)
    parser.add_argument("--output-pkl", required=True, type=Path)
    parser.add_argument("--output-index", required=True, type=Path)
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--expected-count", type=int, default=2594)
    args = parser.parse_args()

    with args.match_summary.open(encoding="utf-8") as handle:
        match_summary = json.load(handle)
    audit = match_summary.get("inputs", {})
    if {"mimiciii_pkl", "mimiciii_index", "mimiciv_pkl", "mimiciv_index"} - set(audit):
        raise ValueError("match summary is missing audited input hashes")
    actual_paths = {
        "mimiciii_pkl": args.source_pkl,
        "mimiciii_index": args.source_index,
        "mimiciv_pkl": args.mimiciv_pkl,
        "mimiciv_index": args.mimiciv_index,
    }
    records = {key: _file_record(path) for key, path in actual_paths.items()}
    for key, record in records.items():
        if record["sha256"] != audit[key]["sha256"]:
            raise ValueError(f"source hash mismatch for {key}")
    exclusions = load_approved_exclusions(
        args.exclusions_csv, expected_count=args.expected_count
    )
    provenance = publish_filtered_artifacts(
        source_pkl=args.source_pkl,
        source_index=args.source_index,
        exclusions=exclusions,
        output_pkl=args.output_pkl,
        output_index=args.output_index,
        provenance_path=args.provenance,
        expected_source_hashes={
            "mimiciii_pkl": audit["mimiciii_pkl"]["sha256"],
            "mimiciii_index": audit["mimiciii_index"]["sha256"],
        },
        extra_inputs={
            "mimiciv_pkl": records["mimiciv_pkl"],
            "mimiciv_index": records["mimiciv_index"],
            "exclusions_csv": _file_record(args.exclusions_csv),
            "match_summary": _file_record(args.match_summary),
        },
        mimiciv_counts=match_summary["dataset_counts"]["mimiciv"],
        window=336,
    )
    print(json.dumps(provenance["counts"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
