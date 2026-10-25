"""Prediction-identity validation and atomic metadata writing for the current experiments."""
from pathlib import Path
from dataclasses import dataclass
import hashlib
import json
import os
import numpy as np

def _one_dimensional(name: str, values, dtype) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return array


@dataclass(frozen=True)
class PredictionIdentity:
    """Anonymous canonical test-cohort identity without prediction scores."""

    labels: np.ndarray
    sample_ids: np.ndarray
    cluster_ids: np.ndarray

    def __post_init__(self):
        arrays = {
            "labels": _one_dimensional("labels", self.labels, np.int64),
            "sample_ids": _one_dimensional(
                "sample_ids", self.sample_ids, np.int64
            ),
            "cluster_ids": _one_dimensional(
                "cluster_ids", self.cluster_ids, np.int64
            ),
        }
        if len({len(value) for value in arrays.values()}) != 1:
            raise ValueError("Prediction identity arrays have different lengths")
        if not set(np.unique(arrays["labels"])).issubset({0, 1}):
            raise ValueError("labels must be binary 0/1")
        for name, value in arrays.items():
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class PredictionTable:
    """Anonymous stay-level probabilities from one fixed trained model."""

    labels: np.ndarray
    scores: np.ndarray
    sample_ids: np.ndarray
    cluster_ids: np.ndarray

    def __post_init__(self):
        identity = PredictionIdentity(
            self.labels, self.sample_ids, self.cluster_ids
        )
        scores = _one_dimensional("scores", self.scores, np.float64)
        if len(scores) != len(identity.labels):
            raise ValueError("scores and prediction identity have different lengths")
        if not np.all(np.isfinite(scores)):
            raise ValueError("scores contain nonfinite values")
        if np.any(scores < 0.0) or np.any(scores > 1.0):
            raise ValueError("scores must be in [0,1]")
        object.__setattr__(self, "labels", identity.labels)
        object.__setattr__(self, "sample_ids", identity.sample_ids)
        object.__setattr__(self, "cluster_ids", identity.cluster_ids)
        object.__setattr__(self, "scores", scores)


def sha256_file(path: Path) -> str:
    """Stream a file SHA-256."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_prediction_table(path: Path) -> PredictionTable:
    """Read and strictly validate the four aligned prediction arrays."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as saved:
        expected = {"scores", "labels", "sample_ids", "cluster_ids"}
        actual = set(saved.files)
        if actual != expected:
            raise ValueError(
                f"Prediction fields violate the schema: expected={sorted(expected)} "
                f"actual={sorted(actual)}"
            )
        return PredictionTable(
            labels=saved["labels"],
            scores=saved["scores"],
            sample_ids=saved["sample_ids"],
            cluster_ids=saved["cluster_ids"],
        )


def validate_prediction_identity(
    table: PredictionTable, expected: PredictionIdentity
) -> None:
    """Require identical labels, stay IDs, and patient clusters before paired analysis."""
    for field in ("labels", "sample_ids", "cluster_ids"):
        if not np.array_equal(getattr(table, field), getattr(expected, field)):
            raise ValueError(f"Prediction artifact {field} differs from the canonical test cohort")


def atomic_write_json(path: Path, payload: dict) -> None:
    """Atomically replace JSON using a same-directory temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()

