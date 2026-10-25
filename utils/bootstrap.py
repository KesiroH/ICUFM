"""Shared paired patient-cluster bootstrap; no legacy experiment matrix."""
from dataclasses import dataclass
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 3407
METRICS = ("auprc", "auroc")

@dataclass(frozen=True)
class PredictionTable:
    labels: np.ndarray
    scores: np.ndarray
    sample_ids: np.ndarray
    cluster_ids: np.ndarray

    def __post_init__(self):
        arrays = {
            "labels": np.asarray(self.labels, dtype=np.int64),
            "scores": np.asarray(self.scores, dtype=np.float64),
            "sample_ids": np.asarray(self.sample_ids, dtype=np.int64),
            "cluster_ids": np.asarray(self.cluster_ids, dtype=np.int64),
        }
        if any(value.ndim != 1 for value in arrays.values()):
            raise ValueError("Prediction arrays must be one-dimensional")
        if len({len(value) for value in arrays.values()}) != 1:
            raise ValueError("Prediction arrays have different lengths")
        if not set(np.unique(arrays["labels"])).issubset({0, 1}):
            raise ValueError("labels must be 0/1")
        if (not np.all(np.isfinite(arrays["scores"]))
                or np.any(arrays["scores"] < 0)
                or np.any(arrays["scores"] > 1)):
            raise ValueError("scores must be finite values in [0,1]")
        for name, value in arrays.items():
            object.__setattr__(self, name, value)


def load_prediction_table(path):
    with np.load(path, allow_pickle=False) as saved:
        expected = {"labels", "scores", "sample_ids", "cluster_ids"}
        if set(saved.files) != expected:
            raise ValueError(f"Prediction fields violate the schema: {path}")
        return PredictionTable(**{name: saved[name] for name in expected})


def binary_metrics(labels, scores):
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("labels and scores must be equally sized one-dimensional arrays")
    if np.unique(labels).size != 2:
        raise ValueError("AUROC/AUPRC require both positive and negative classes")
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {
        "auprc": float(auc(recall, precision)),
        "auroc": float(roc_auc_score(labels, scores)),
    }


def validate_aligned_tables(tables):
    if not tables:
        raise ValueError("Comparison group cannot be empty")
    reference = next(iter(tables.values()))
    for name, table in list(tables.items())[1:]:
        for field in ("labels", "sample_ids", "cluster_ids"):
            if not np.array_equal(getattr(reference, field), getattr(table, field)):
                raise ValueError(f"Prediction table {name}: {field} are not aligned")


def resample_cluster_rows(cluster_ids, sampled_clusters, cluster_rows=None):
    """Concatenate all stays in sampled-cluster order, preserving repeated selections."""
    cluster_ids = np.asarray(cluster_ids)
    sampled_clusters = np.asarray(sampled_clusters)
    if cluster_rows is None:
        cluster_rows = {
            cluster: np.flatnonzero(cluster_ids == cluster)
            for cluster in np.unique(cluster_ids)
        }
    if sampled_clusters.size == 0:
        raise ValueError("sampled_clusters cannot be empty")
    missing = [cluster for cluster in sampled_clusters
               if cluster not in cluster_rows]
    if missing:
        raise ValueError(f"Unknown patient cluster in resampling: {missing[0]}")
    return np.concatenate([cluster_rows[cluster]
                           for cluster in sampled_clusters])


def _interval(point, draws):
    low, high = np.percentile(np.asarray(draws), [2.5, 97.5])
    return {"point": float(point), "low": float(low), "high": float(high)}


def bootstrap_cohort(tables, pairs, n_boot=2000, seed=3407):
    """Generate one common set of patient-cluster resamples for a test cohort."""
    if n_boot <= 0:
        raise ValueError("n_boot must be a positive integer")
    validate_aligned_tables(tables)
    reference = next(iter(tables.values()))
    clusters = np.unique(reference.cluster_ids)
    if clusters.size == 0:
        raise ValueError("Test cohort has no patient clusters")
    for pair_id, target, comparator in pairs:
        if target not in tables or comparator not in tables:
            raise ValueError(f"Pair {pair_id} references an unknown unit")
    points = {
        name: binary_metrics(table.labels, table.scores)
        for name, table in tables.items()
    }
    draws = {
        name: {metric: [] for metric in METRICS}
        for name in tables
    }
    cluster_rows = {
        cluster: np.flatnonzero(reference.cluster_ids == cluster)
        for cluster in clusters
    }
    rng = np.random.default_rng(seed)
    valid = attempts = 0
    while valid < n_boot and attempts < n_boot * 10:
        attempts += 1
        sampled = rng.choice(clusters, len(clusters), replace=True)
        rows = resample_cluster_rows(
            reference.cluster_ids, sampled, cluster_rows=cluster_rows
        )
        if np.unique(reference.labels[rows]).size != 2:
            continue
        for name, table in tables.items():
            values = binary_metrics(table.labels[rows], table.scores[rows])
            for metric in METRICS:
                draws[name][metric].append(values[metric])
        valid += 1
    if valid != n_boot:
        raise RuntimeError(
            f"After {attempts} attempts, obtained only {valid}/{n_boot} valid bootstrap draws"
        )
    models = {
        name: {
            metric: _interval(points[name][metric], draws[name][metric])
            for metric in METRICS
        }
        for name in tables
    }
    differences = {}
    for pair_id, target, comparator in pairs:
        differences[pair_id] = {}
        for metric in METRICS:
            delta_draws = (
                np.asarray(draws[target][metric])
                - np.asarray(draws[comparator][metric])
            )
            differences[pair_id][metric] = _interval(
                points[target][metric] - points[comparator][metric],
                delta_draws,
            )
    return {"models": models, "differences": differences,
            "valid_bootstraps": valid}

