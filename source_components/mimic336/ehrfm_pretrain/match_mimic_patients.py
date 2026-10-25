#!/usr/bin/env python3
"""Conservative, report-only MIMIC-III/MIMIC-IV patient matcher."""

from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import re
import statistics
import tempfile
import time
from typing import Any


NORMALIZATION_VERSION = "mimic-cross-version-v1"
CATEGORY_FEATURES = {"diagnosis", "procedure", "drug"}

_ALIASES = {
    "hr": "heart_rate",
    "heart_rate": "heart_rate",
    "rr": "respiratory_rate",
    "respiratory_rate": "respiratory_rate",
    "sbp": "systolic_blood_pressure",
    "non_invasive_blood_pressure_systolic": "systolic_blood_pressure",
    "arterial_blood_pressure_systolic": "systolic_blood_pressure",
    "dbp": "diastolic_blood_pressure",
    "non_invasive_blood_pressure_diastolic": "diastolic_blood_pressure",
    "arterial_blood_pressure_diastolic": "diastolic_blood_pressure",
    "mbp": "mean_blood_pressure",
    "non_invasive_blood_pressure_mean": "mean_blood_pressure",
    "arterial_blood_pressure_mean": "mean_blood_pressure",
    "o2_saturation": "oxygen_saturation",
    "o2_saturation_pulseoxymetry": "oxygen_saturation",
    "spo2": "oxygen_saturation",
    "temperature_fahrenheit": "temperature",
    "temperature_celsius": "temperature",
    "platelet_count": "platelet_count",
    "platelets": "platelet_count",
    "hgb": "hemoglobin",
    "hemoglobin": "hemoglobin",
    "creatinine_blood": "creatinine",
    "bun": "bun",
    "blood_urea_nitrogen": "bun",
}


def _slug(value: Any) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower())).strip("_")


def normalize_feature(name: Any) -> str:
    slug = _slug(name)
    return _ALIASES.get(slug, slug)


def normalize_category(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def normalize_unit(feature: str, value: Any, unit: Any) -> tuple[float, str]:
    numeric = float(value)
    normalized = _slug(unit) if unit not in (None, "") else ""
    fahrenheit_units = {"degf", "f", "degree_f", "degrees_f", "fahrenheit"}
    celsius_units = {"degc", "c", "degree_c", "degrees_c", "celsius"}
    if normalize_feature(feature) == "temperature" and normalized in fahrenheit_units:
        return (numeric - 32.0) * 5.0 / 9.0, "c"
    if normalize_feature(feature) == "temperature" and normalized in celsius_units:
        return numeric, "c"
    return numeric, normalized


@dataclass(frozen=True)
class PatientSignature:
    subject_id: Any
    source_index: int
    gender: int | None
    age: float | None
    stay_count: int
    mortality: tuple[int | None, ...]
    los: tuple[float | None, ...]
    offsets: tuple[float | None, ...]
    categories: dict[str, frozenset[str]]
    numeric: dict[tuple[int, str, str], tuple[float, ...]]
    numeric_features: frozenset[str]
    event_count: int


@dataclass(frozen=True)
class GateResult:
    compatible: bool
    complete: bool
    missing: tuple[str, ...]
    failed: tuple[str, ...]


@dataclass
class AnchorIndex:
    signatures: list[PatientSignature]
    category: dict[tuple[str, str], set[int]]
    numeric: dict[tuple[str, int], set[int]]
    hard_core: dict[tuple[Any, ...], set[int]]


@dataclass(frozen=True)
class MatchScore:
    static_score: float
    outcome_score: float
    categorical_score: float
    numeric_score: float
    coverage_score: float
    combined_score: float
    shared_category_tokens: int
    shared_numeric_points: int

    def component_values(self) -> tuple[float, ...]:
        return (
            self.static_score, self.outcome_score, self.categorical_score,
            self.numeric_score, self.coverage_score, self.combined_score,
        )


@dataclass(frozen=True)
class Thresholds:
    combined: float
    categorical: float
    numeric: float
    coverage: float
    margin: float
    null_max: float


_NUMERIC_BUCKET_WIDTH = {
    "heart_rate": 5.0,
    "respiratory_rate": 2.0,
    "systolic_blood_pressure": 5.0,
    "diastolic_blood_pressure": 5.0,
    "mean_blood_pressure": 5.0,
    "oxygen_saturation": 2.0,
    "temperature": 0.5,
    "glucose": 10.0,
    "sodium": 2.0,
    "potassium": 0.25,
    "creatinine": 0.2,
    "bun": 5.0,
    "wbc": 2.0,
    "hemoglobin": 1.0,
    "platelet_count": 20.0,
    "lactate": 0.5,
    "inr": 0.2,
    "pt": 2.0,
    "ptt": 5.0,
}


def _label_parts(label: Any) -> tuple[float | None, int | None]:
    if isinstance(label, (list, tuple)):
        los = label[0] if len(label) > 0 else None
        mortality = label[1] if len(label) > 1 else None
    else:
        los, mortality = None, label
    try:
        los = float(los) if los is not None else None
    except (TypeError, ValueError):
        los = None
    try:
        mortality = int(mortality) if mortality is not None else None
    except (TypeError, ValueError):
        mortality = None
    return los, mortality


def summarize_patient(
    x: list[list[tuple]], y: list[Any], offsets: list[Any], subject_id: Any,
    source_index: int = -1,
) -> PatientSignature:
    categories: dict[str, set[str]] = {key: set() for key in CATEGORY_FEATURES}
    values: dict[tuple[int, str, str], list[float]] = defaultdict(list)
    gender = None
    age = None
    event_count = 0

    for stay in x:
        for time, raw_feature, raw_value, raw_unit in stay:
            event_count += 1
            feature = normalize_feature(raw_feature)
            if feature == "gender" and int(time) == 0:
                try:
                    gender = int(float(raw_value))
                except (TypeError, ValueError):
                    pass
                continue
            if feature == "age" and int(time) == 0:
                try:
                    age = float(raw_value)
                except (TypeError, ValueError):
                    pass
                continue
            if feature in CATEGORY_FEATURES:
                category = normalize_category(raw_value)
                if category:
                    categories[feature].add(category)
                continue
            if feature not in _NUMERIC_BUCKET_WIDTH:
                continue
            try:
                numeric, unit = normalize_unit(feature, raw_value, raw_unit)
            except (TypeError, ValueError):
                continue
            if math.isfinite(numeric):
                values[(int(time) // 6, feature, unit)].append(numeric)

    numeric = {key: (float(statistics.median(vals)),) for key, vals in values.items()}
    parts = [_label_parts(label) for label in y]
    normalized_offsets = []
    for value in offsets:
        try:
            normalized_offsets.append(float(value))
        except (TypeError, ValueError):
            normalized_offsets.append(None)
    return PatientSignature(
        subject_id=subject_id,
        source_index=source_index,
        gender=gender,
        age=age,
        stay_count=len(x),
        mortality=tuple(part[1] for part in parts),
        los=tuple(part[0] for part in parts),
        offsets=tuple(normalized_offsets),
        categories={key: frozenset(vals) for key, vals in categories.items()},
        numeric=numeric,
        numeric_features=frozenset(key[1] for key in numeric),
        event_count=event_count,
    )


def validate_dataset(data: dict[str, Any], index: Any) -> None:
    required = ("x", "y", "name", "offsets")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"missing dataset keys: {missing}")
    lengths = {key: len(data[key]) for key in required}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"patient arrays are not aligned: {lengths}")
    size = lengths["x"]
    if len(set(data["name"])) != size:
        raise ValueError("subject IDs are not unique")
    normalized_index = [int(value) for value in index]
    if len(normalized_index) != size or set(normalized_index) != set(range(size)):
        raise ValueError("data index is not a complete permutation")


def hard_fields_compatible(left: PatientSignature, right: PatientSignature) -> GateResult:
    missing: list[str] = []
    failed: list[str] = []
    if left.gender is None or right.gender is None:
        missing.append("gender")
    elif left.gender != right.gender:
        failed.append("gender")
    if left.age is None or right.age is None:
        missing.append("age")
    elif abs(left.age - right.age) > 1.0:
        failed.append("age")
    if left.stay_count != right.stay_count:
        failed.append("stay_count")
    if len(left.mortality) != len(right.mortality) or any(
        a is not None and b is not None and a != b for a, b in zip(left.mortality, right.mortality)
    ):
        failed.append("mortality")
    elif any(a is None or b is None for a, b in zip(left.mortality, right.mortality)):
        missing.append("mortality")
    if len(left.los) != len(right.los) or any(
        a is not None and b is not None and abs(a - b) > 24.0 for a, b in zip(left.los, right.los)
    ):
        failed.append("los")
    elif any(a is None or b is None for a, b in zip(left.los, right.los)):
        missing.append("los")
    return GateResult(not failed, not failed and not missing, tuple(missing), tuple(failed))


def _patient_numeric_anchors(signature: PatientSignature) -> set[tuple[str, int]]:
    per_feature: dict[str, list[float]] = defaultdict(list)
    for (_, feature, _), summary in signature.numeric.items():
        if feature in _NUMERIC_BUCKET_WIDTH:
            per_feature[feature].append(summary[0])
    anchors = set()
    for feature, values in per_feature.items():
        median = float(statistics.median(values))
        anchors.add((feature, int(round(median / _NUMERIC_BUCKET_WIDTH[feature]))))
    return anchors


def build_anchor_index(
    signatures: list[PatientSignature], max_category_df: int | None = None,
) -> AnchorIndex:
    category_all: dict[tuple[str, str], set[int]] = defaultdict(set)
    numeric: dict[tuple[str, int], set[int]] = defaultdict(set)
    hard_core: dict[tuple[Any, ...], set[int]] = defaultdict(set)
    for idx, signature in enumerate(signatures):
        hard_core[(signature.gender, signature.stay_count, signature.mortality)].add(idx)
        for family, tokens in signature.categories.items():
            for token in tokens:
                category_all[(family, token)].add(idx)
        for anchor in _patient_numeric_anchors(signature):
            numeric[anchor].add(idx)
    if max_category_df is None:
        max_category_df = max(2, int(math.ceil(len(signatures) * 0.001)))
    category = {key: value for key, value in category_all.items() if len(value) <= max_category_df}
    return AnchorIndex(signatures, category, dict(numeric), dict(hard_core))


def generate_candidates(
    left_signatures: list[PatientSignature], right_anchor_index: AnchorIndex,
) -> dict[int, set[int]]:
    output: dict[int, set[int]] = {}
    for left_idx, left in enumerate(left_signatures):
        core_candidates = right_anchor_index.hard_core.get(
            (left.gender, left.stay_count, left.mortality), set()
        )
        category_candidates: set[int] = set()
        for family, tokens in left.categories.items():
            for token in tokens:
                category_candidates.update(
                    right_anchor_index.category.get((family, token), set()) & core_candidates
                )
        # Numeric trajectories confirm a clinically anchored candidate; they do
        # not generate candidates alone because common vital-sign buckets create
        # millions of non-specific pairs and cannot satisfy the required second
        # independent (categorical) clinical family.
        anchored = category_candidates
        output[left_idx] = {
            right_idx for right_idx in anchored
            if hard_fields_compatible(left, right_anchor_index.signatures[right_idx]).compatible
        }
    return output


def _mean(parts: list[float]) -> float:
    return sum(parts) / len(parts) if parts else 0.0


def _weighted_jaccard(
    left: set[str] | frozenset[str], right: set[str] | frozenset[str],
    weights: dict[str, float],
) -> float:
    union = left | right
    if not union:
        return 0.0
    intersection = left & right
    numerator = sum(weights.get(token, 1.0) for token in intersection)
    denominator = sum(weights.get(token, 1.0) for token in union)
    return numerator / denominator if denominator else 0.0


def score_pair(
    left: PatientSignature, right: PatientSignature,
    token_weights: dict[str, float], scales: dict[str, float],
) -> MatchScore:
    static_parts = [1.0 if left.stay_count == right.stay_count else 0.0]
    if left.gender is not None and right.gender is not None:
        static_parts.append(1.0 if left.gender == right.gender else 0.0)
    if left.age is not None and right.age is not None:
        static_parts.append(max(0.0, 1.0 - abs(left.age - right.age) / 2.0))
    outcome_parts = []
    for a, b in zip(left.mortality, right.mortality):
        if a is not None and b is not None:
            outcome_parts.append(1.0 if a == b else 0.0)
    for a, b in zip(left.los, right.los):
        if a is not None and b is not None:
            outcome_parts.append(max(0.0, 1.0 - abs(a - b) / 24.0))
    if len(left.offsets) == len(right.offsets) and len(left.offsets) > 1:
        for a, b in zip(left.offsets[1:], right.offsets[1:]):
            if a is not None and b is not None:
                outcome_parts.append(max(0.0, 1.0 - abs(a - b) / 48.0))

    categorical_parts = []
    shared_category_tokens = 0
    for family in sorted(CATEGORY_FEATURES):
        a = left.categories.get(family, frozenset())
        b = right.categories.get(family, frozenset())
        if a or b:
            categorical_parts.append(_weighted_jaccard(a, b, token_weights))
            shared_category_tokens += len(a & b)

    numeric_parts = []
    for key in left.numeric.keys() & right.numeric.keys():
        feature = key[1]
        scale = max(float(scales.get(feature, _NUMERIC_BUCKET_WIDTH.get(feature, 1.0))), 1e-9)
        delta = abs(left.numeric[key][0] - right.numeric[key][0])
        numeric_parts.append(math.exp(-delta / scale))
    numeric_score = _mean(numeric_parts)
    shared_features = left.numeric_features & right.numeric_features
    clinical_families = int(shared_category_tokens > 0) + int(len(shared_features) >= 3)
    coverage_score = min(
        1.0,
        0.45 * min(shared_category_tokens / 3.0, 1.0)
        + 0.35 * min(len(shared_features) / 6.0, 1.0)
        + 0.20 * min(len(numeric_parts) / 12.0, 1.0),
    )
    static_score = _mean(static_parts)
    outcome_score = _mean(outcome_parts)
    categorical_score = _mean(categorical_parts)
    combined = (
        0.15 * static_score + 0.20 * outcome_score
        + 0.25 * categorical_score + 0.30 * numeric_score
        + 0.10 * coverage_score
    )
    # Missing an entire independent clinical family must visibly depress the score.
    if clinical_families < 2:
        combined *= 0.85
    return MatchScore(
        static_score, outcome_score, categorical_score, numeric_score,
        coverage_score, max(0.0, min(1.0, combined)), shared_category_tokens,
        len(numeric_parts),
    )


def rank_matches(rows: list[dict[str, Any]]) -> None:
    by_left: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_right: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_left[int(row["mimiciii_index"])].append(row)
        by_right[int(row["mimiciv_index"])].append(row)
    for group, rank_key, margin_key in (
        (by_left, "rank_for_mimiciii", "margin_for_mimiciii"),
        (by_right, "rank_for_mimiciv", "margin_for_mimiciv"),
    ):
        for candidates in group.values():
            candidates.sort(key=lambda row: (-float(row["combined_score"]), int(row["mimiciv_index"]), int(row["mimiciii_index"])))
            second = float(candidates[1]["combined_score"]) if len(candidates) > 1 else 0.0
            for rank, row in enumerate(candidates, 1):
                row[rank_key] = rank
                row[margin_key] = float(row["combined_score"]) - second if rank == 1 else 0.0


def calibrate_thresholds(rows: list[dict[str, Any]], negative_controls: list[float]) -> Thresholds:
    null_max = max((float(value) for value in negative_controls), default=0.0)
    # Floors are deliberately stringent. Empirical null controls may only raise them.
    return Thresholds(
        combined=max(0.90, min(0.98, null_max + 0.10)),
        categorical=0.60,
        numeric=0.80,
        coverage=0.60,
        margin=0.08,
        null_max=null_max,
    )


def classify_matches(rows: list[dict[str, Any]], thresholds: Thresholds) -> None:
    for row in rows:
        failures = []
        if not row.get("hard_complete", False): failures.append("incomplete_hard_evidence")
        if row.get("rank_for_mimiciii") != 1 or row.get("rank_for_mimiciv") != 1:
            failures.append("not_mutual_best")
        if float(row.get("margin_for_mimiciii", 0.0)) < thresholds.margin:
            failures.append("mimiciii_margin")
        if float(row.get("margin_for_mimiciv", 0.0)) < thresholds.margin:
            failures.append("mimiciv_margin")
        if float(row["combined_score"]) < thresholds.combined: failures.append("combined_score")
        if float(row["categorical_score"]) < thresholds.categorical: failures.append("categorical_score")
        if float(row["numeric_score"]) < thresholds.numeric: failures.append("numeric_score")
        if float(row["coverage_score"]) < thresholds.coverage: failures.append("coverage_score")
        row["decision"] = "high_confidence" if not failures else "review"
        row["failed_gates"] = ";".join(failures)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _load_signatures(pkl_path: Path, index_path: Path, label: str) -> tuple[list[PatientSignature], dict[str, int]]:
    print(f"Loading {label}: {pkl_path}", flush=True)
    with pkl_path.open("rb") as handle:
        data = pickle.load(handle)
    with index_path.open("rb") as handle:
        index = pickle.load(handle)
    validate_dataset(data, index)
    signatures = []
    events = stays = 0
    for patient_idx, (x, y, offsets, subject_id) in enumerate(
        zip(data["x"], data["y"], data["offsets"], data["name"])
    ):
        signature = summarize_patient(x, y, offsets, subject_id, patient_idx)
        signatures.append(signature)
        events += signature.event_count
        stays += signature.stay_count
        if patient_idx and patient_idx % 10000 == 0:
            print(f"  summarized {patient_idx:,} {label} patients", flush=True)
    counts = {"patients": len(signatures), "stays": stays, "events": events}
    del data, index
    gc.collect()
    return signatures, counts


def save_signature_cache(
    cache_path: str | Path, signatures: list[PatientSignature], counts: dict[str, int],
    source_path: str | Path,
) -> None:
    cache_path = Path(cache_path)
    source_path = Path(source_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = []
    for signature in signatures:
        serialized.append({
            "subject_id": signature.subject_id,
            "source_index": signature.source_index,
            "gender": signature.gender,
            "age": signature.age,
            "stay_count": signature.stay_count,
            "mortality": signature.mortality,
            "los": signature.los,
            "offsets": signature.offsets,
            "categories": {key: tuple(sorted(value)) for key, value in signature.categories.items()},
            "numeric": signature.numeric,
            "numeric_features": tuple(sorted(signature.numeric_features)),
            "event_count": signature.event_count,
        })
    payload = {
        "normalization_version": NORMALIZATION_VERSION,
        "source_path": str(source_path.resolve()),
        "source_sha256": _sha256(source_path),
        "counts": counts,
        "signatures": serialized,
    }
    fd, temporary = tempfile.mkstemp(prefix=cache_path.name + ".", suffix=".tmp", dir=cache_path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, cache_path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def load_signature_cache(
    cache_path: str | Path, source_path: str | Path,
) -> tuple[list[PatientSignature], dict[str, int]]:
    cache_path = Path(cache_path)
    source_path = Path(source_path)
    with cache_path.open("rb") as handle:
        payload = pickle.load(handle)
    if payload.get("normalization_version") != NORMALIZATION_VERSION:
        raise ValueError("signature cache normalization version mismatch")
    if payload.get("source_sha256") != _sha256(source_path):
        raise ValueError("signature cache source hash mismatch")
    signatures = []
    for record in payload["signatures"]:
        if isinstance(record, PatientSignature):
            signatures.append(record)
            continue
        signatures.append(PatientSignature(
            subject_id=record["subject_id"], source_index=record["source_index"],
            gender=record["gender"], age=record["age"], stay_count=record["stay_count"],
            mortality=tuple(record["mortality"]), los=tuple(record["los"]),
            offsets=tuple(record["offsets"]),
            categories={key: frozenset(value) for key, value in record["categories"].items()},
            numeric=dict(record["numeric"]),
            numeric_features=frozenset(record["numeric_features"]),
            event_count=record["event_count"],
        ))
    return signatures, payload["counts"]


def prepare_signature_cache(
    pkl_path: str | Path, index_path: str | Path, label: str, cache_path: str | Path,
) -> dict[str, int]:
    signatures, counts = _load_signatures(Path(pkl_path), Path(index_path), label)
    save_signature_cache(cache_path, signatures, counts, pkl_path)
    return counts


def _token_weights(left: list[PatientSignature], right: list[PatientSignature]) -> dict[str, float]:
    document_frequency: dict[str, int] = defaultdict(int)
    total = len(left) + len(right)
    for signature in left + right:
        tokens = set().union(*signature.categories.values())
        for token in tokens:
            document_frequency[token] += 1
    return {
        token: 1.0 + math.log((total + 1.0) / (frequency + 1.0))
        for token, frequency in document_frequency.items()
    }


def _negative_controls(
    left: list[PatientSignature], right: list[PatientSignature],
    weights: dict[str, float], scales: dict[str, float], limit: int = 2000,
) -> list[float]:
    scores = []
    if not right:
        return scores
    stride = 7919
    for idx, signature in enumerate(left):
        candidate = right[(idx * stride + 17) % len(right)]
        if hard_fields_compatible(signature, candidate).compatible:
            continue
        scores.append(score_pair(signature, candidate, weights, scales).combined_score)
        if len(scores) >= limit:
            break
    return scores


REPORT_FIELDS = [
    "mimiciii_subject_id", "mimiciv_subject_id", "mimiciii_index", "mimiciv_index",
    "static_score", "outcome_score", "categorical_score", "numeric_score",
    "coverage_score", "combined_score", "shared_category_tokens",
    "shared_numeric_points", "hard_complete", "hard_missing", "rank_for_mimiciii",
    "rank_for_mimiciv", "margin_for_mimiciii", "margin_for_mimiciv", "decision",
    "failed_gates",
]


def run_matching(
    mimiciii_pkl: str | Path, mimiciii_index: str | Path,
    mimiciv_pkl: str | Path, mimiciv_index: str | Path,
    report_dir: str | Path,
) -> dict[str, Any]:
    started = time.time()
    paths = {
        "mimiciii_pkl": Path(mimiciii_pkl), "mimiciii_index": Path(mimiciii_index),
        "mimiciv_pkl": Path(mimiciv_pkl), "mimiciv_index": Path(mimiciv_index),
    }
    report_dir = Path(report_dir)
    before_hashes = {key: _sha256(path) for key, path in paths.items()}
    right, right_counts = _load_signatures(paths["mimiciv_pkl"], paths["mimiciv_index"], "MIMIC-IV")
    right_index = build_anchor_index(right)
    left, left_counts = _load_signatures(paths["mimiciii_pkl"], paths["mimiciii_index"], "MIMIC-III")
    candidates = generate_candidates(left, right_index)
    weights = _token_weights(left, right)
    scales = dict(_NUMERIC_BUCKET_WIDTH)
    rows: list[dict[str, Any]] = []
    for left_idx, right_indices in candidates.items():
        for right_idx in sorted(right_indices):
            gate = hard_fields_compatible(left[left_idx], right[right_idx])
            score = score_pair(left[left_idx], right[right_idx], weights, scales)
            rows.append({
                "mimiciii_subject_id": left[left_idx].subject_id,
                "mimiciv_subject_id": right[right_idx].subject_id,
                "mimiciii_index": left_idx, "mimiciv_index": right_idx,
                "static_score": score.static_score, "outcome_score": score.outcome_score,
                "categorical_score": score.categorical_score,
                "numeric_score": score.numeric_score, "coverage_score": score.coverage_score,
                "combined_score": score.combined_score,
                "shared_category_tokens": score.shared_category_tokens,
                "shared_numeric_points": score.shared_numeric_points,
                "hard_complete": gate.complete, "hard_missing": ";".join(gate.missing),
            })
    rank_matches(rows)
    controls = _negative_controls(left, right, weights, scales)
    thresholds = calibrate_thresholds(rows, controls)
    classify_matches(rows, thresholds)
    rows.sort(key=lambda row: (-float(row["combined_score"]), int(row["mimiciii_index"]), int(row["mimiciv_index"])))
    high = [row for row in rows if row["decision"] == "high_confidence"]
    review = [row for row in rows if row["decision"] == "review"]
    counts = {
        "mimiciii_patients": left_counts["patients"],
        "mimiciv_patients": right_counts["patients"],
        "generated_pairs": sum(len(values) for values in candidates.values()),
        "scored_pairs": len(rows),
        "mimiciii_patients_with_candidates": sum(bool(values) for values in candidates.values()),
        "mutual_best_pairs": sum(
            row.get("rank_for_mimiciii") == 1 and row.get("rank_for_mimiciv") == 1 for row in rows
        ),
        "proposed_exclusions": len(high),
        "review_pairs": len(review),
    }
    score_values = sorted(float(row["combined_score"]) for row in rows)
    def percentile(q: float) -> float | None:
        if not score_values:
            return None
        return score_values[min(len(score_values) - 1, int(q * (len(score_values) - 1)))]
    after_hashes = {key: _sha256(path) for key, path in paths.items()}
    if before_hashes != after_hashes:
        raise RuntimeError("source hashes changed during report-only matching")
    summary = {
        "mode": "report_only_no_patient_data_written",
        "normalization_version": NORMALIZATION_VERSION,
        "inputs": {key: {"path": str(paths[key]), "sha256": before_hashes[key], "bytes": paths[key].stat().st_size} for key in paths},
        "dataset_counts": {"mimiciii": left_counts, "mimiciv": right_counts},
        "counts": counts,
        "thresholds": thresholds.__dict__,
        "negative_controls": {"count": len(controls), "max": max(controls) if controls else None},
        "combined_score_distribution": {"min": percentile(0), "p50": percentile(.5), "p90": percentile(.9), "p99": percentile(.99), "p999": percentile(.999), "max": percentile(1)},
        "elapsed_seconds": time.time() - started,
        "approval_required_before_filtering": True,
    }
    _atomic_write_csv(report_dir / "all_candidate_matches.csv", rows, REPORT_FIELDS)
    _atomic_write_csv(report_dir / "high_confidence_matches.csv", high, REPORT_FIELDS)
    _atomic_write_csv(report_dir / "review_candidates.csv", review, REPORT_FIELDS)
    _atomic_write_text(report_dir / "match_summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    markdown = f"""# MIMIC Cross-Version Match Report

Mode: **report only**. No patient was removed and no PKL/index/cache was created.

## Counts

| Metric | Count |
|---|---:|
| MIMIC-III patients | {counts['mimiciii_patients']:,} |
| MIMIC-IV patients | {counts['mimiciv_patients']:,} |
| Scored candidate pairs | {counts['scored_pairs']:,} |
| MIMIC-III patients with candidates | {counts['mimiciii_patients_with_candidates']:,} |
| Mutual-best pairs | {counts['mutual_best_pairs']:,} |
| Proposed high-confidence exclusions | {counts['proposed_exclusions']:,} |
| Review-only pairs | {counts['review_pairs']:,} |

The complete pair table is `all_candidate_matches.csv`. Proposed exclusions remain
unchanged in the source data until explicit user approval. This heuristic matcher
does not provide the official non-overlap guarantee.
"""
    _atomic_write_text(report_dir / "match_report.md", markdown)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-cache", choices=("mimiciii", "mimiciv"))
    parser.add_argument("--pkl")
    parser.add_argument("--index")
    parser.add_argument("--signature-cache")
    parser.add_argument("--mimiciii-pkl")
    parser.add_argument("--mimiciii-index")
    parser.add_argument("--mimiciv-pkl")
    parser.add_argument("--mimiciv-index")
    parser.add_argument("--mimiciii-signatures")
    parser.add_argument("--mimiciv-signatures")
    parser.add_argument("--report-dir")
    args = parser.parse_args()
    if args.prepare_cache:
        if not all((args.pkl, args.index, args.signature_cache)):
            parser.error("--prepare-cache requires --pkl, --index, and --signature-cache")
        counts = prepare_signature_cache(
            args.pkl, args.index, args.prepare_cache.upper(), args.signature_cache
        )
        print(json.dumps(counts, indent=2), flush=True)
        return
    required = (args.mimiciii_pkl, args.mimiciii_index, args.mimiciv_pkl,
                args.mimiciv_index, args.report_dir)
    if not all(required):
        parser.error("matching requires both PKLs, both indices, and --report-dir")
    if args.mimiciii_signatures and args.mimiciv_signatures:
        # Temporarily substitute the expensive scan with hash-bound compact caches.
        original_loader = globals()["_load_signatures"]
        def cached_loader(pkl_path: Path, index_path: Path, label: str):
            cache = args.mimiciii_signatures if "III" in label else args.mimiciv_signatures
            return load_signature_cache(cache, pkl_path)
        globals()["_load_signatures"] = cached_loader
        try:
            summary = run_matching(
                args.mimiciii_pkl, args.mimiciii_index, args.mimiciv_pkl,
                args.mimiciv_index, args.report_dir,
            )
        finally:
            globals()["_load_signatures"] = original_loader
    else:
        summary = run_matching(
            args.mimiciii_pkl, args.mimiciii_index, args.mimiciv_pkl, args.mimiciv_index,
            args.report_dir,
        )
    print(json.dumps(summary["counts"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
