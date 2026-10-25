"""Public-database in-hospital mortality loaders.

Canonical PKLs contain name/offsets/x/y aligned by patient, with x[patient]
listing ICU stays and y[patient][stay] containing duration and mortality.
Each downstream sample is one stay. Reuse patient-level train/validation/test
membership and training-only numerical bins. Public tasks use all labels,
not stay-level label-budget folds. The classic loader returns the same
seven-item interface as the hospital loader."""
import hashlib
import pickle
from pathlib import Path

import numpy as np

from renmin_more_time import (
    N_FOLDS,
    _build_full_split,
    _build_vocab_from_data,
    _compute_patient_level_split,
    _get_lab_bin_funcs_from_split,
    _select_fewshot_folds,
)
from dataset.dataloader import CustomDataset


PUBLIC_MORTALITY_DATASETS = frozenset({
    "mimiciii_mortality", "mimiciv_mortality", "eicu_mortality"
})
ICU_ADMISSION_TIME_ORIGIN = "icu_admission"


def validate_public_artifact_metadata(data, path, required_time_origin=None):
    """Optionally validate the public artifact time origin; legacy calls do not enable this gate."""
    if required_time_origin is None:
        return
    metadata = data.get("metadata")
    actual = metadata.get("time_origin") if isinstance(metadata, dict) else None
    if actual != required_time_origin:
        raise ValueError(
            f"Incorrect public artifact time origin: {path}; "
            f"required {required_time_origin!r}, actual {actual!r}"
        )
    if required_time_origin == ICU_ADMISSION_TIME_ORIGIN:
        assignment = metadata.get("event_assignment")
        if assignment != "stay_id_or_hadm_interval":
            raise ValueError(
                f"Public artifact lacks ICU-stay event-attribution provenance: {path}; "
                f"event_assignment={assignment!r}"
            )
        if metadata.get("landmark_duration") != "icu_outtime_minus_intime":
            raise ValueError(
                f"Public artifact lacks ICU-stay follow-up-duration provenance: {path}"
            )
        if metadata.get("mortality_time") != "deathtime_minus_intime":
            raise ValueError(
                f"Public artifact lacks ICU-relative death-time provenance: {path}"
            )
        if (metadata.get("categorical_aggregation")
                != "one_atomic_concept_per_hour_coarse_type"):
            raise ValueError(
                f"Public artifact lacks atomic-category aggregation provenance: {path}"
            )


def public_mortality_loader_kwargs(
    dataset, landmark_hours=None, max_tokens=None, exclusion_subject_ids_path=None,
    required_time_origin=None, patient_partitions_path=None,
):
    """Validate public-mortality CLI options and build loader keyword arguments."""
    values = (landmark_hours, max_tokens, exclusion_subject_ids_path,
              required_time_origin, patient_partitions_path)
    if dataset not in PUBLIC_MORTALITY_DATASETS and any(
        value is not None for value in values
    ):
        raise ValueError("Public cohort options only support public mortality datasets")
    result = {
        "landmark_hours": landmark_hours,
        "max_tokens": max_tokens,
        "exclusion_subject_ids_path": exclusion_subject_ids_path,
    }
    if required_time_origin is not None:
        result["required_time_origin"] = required_time_origin
    if patient_partitions_path is not None:
        result["patient_partitions_path"] = patient_partitions_path
    return result


def build_public_test_metadata(flat_x, flat_names, test_indices, min_items=5):
    """Construct sample and patient-cluster IDs aligned with _build_full_split."""
    kept = [int(i) for i in test_indices if len(flat_x[i]) >= min_items]
    patient_keys = [str(flat_names[i]).rsplit("_", 1)[0] for i in kept]
    key_to_cluster = {
        key: cluster_id
        for cluster_id, key in enumerate(dict.fromkeys(patient_keys))
    }
    return (
        np.asarray(kept, dtype=np.int64),
        np.asarray(
            [key_to_cluster[key] for key in patient_keys], dtype=np.int64
        ),
    )


def _load_excluded_subject_ids(path):
    """Read one subject ID per line; return an empty set if no path is configured."""
    if path is None:
        return set()
    values = {
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if not values:
        raise ValueError("Exclusion list is empty")
    return values


def _prepare_public_events(events, landmark_hours=None, max_tokens=None):
    """Filter to the fixed window, sort by time, and keep the earliest max_tokens events."""
    prepared = list(events)
    if landmark_hours is not None:
        prepared = [
            event for event in prepared
            if 0 <= float(event[0]) < landmark_hours
        ]
    if landmark_hours is not None or max_tokens is not None:
        prepared.sort(key=lambda event: float(event[0]))
    if max_tokens is not None:
        prepared = prepared[:max_tokens]
    return prepared


def _load_explicit_patient_partitions(path, subject_names, seed):
    """Read explicit patient-order-bound train/validation/test partitions."""
    with Path(path).open("rb") as handle:
        payload = pickle.load(handle)
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported explicit patient-partition schema_version")
    if int(payload.get("seed", -1)) != int(seed):
        raise ValueError("Explicit patient-partition seed differs from the run seed")
    if int(payload.get("n_patients", -1)) != len(subject_names):
        raise ValueError("Explicit partition patient count differs from the data artifact")
    order_hash = hashlib.sha256(
        "\n".join(str(value) for value in subject_names).encode("utf-8")
    ).hexdigest()
    if payload.get("subject_order_sha256") != order_hash:
        raise ValueError("Explicit partition patient order does not match")
    partitions = payload.get("partitions") or {}
    if set(partitions) != {"train", "validation", "test"}:
        raise ValueError("Explicit patient partitions must contain train/validation/test")
    arrays = {
        role: np.asarray(partitions[role], dtype=np.int64)
        for role in ("train", "validation", "test")
    }
    sets = {role: set(values.tolist()) for role, values in arrays.items()}
    if any(sets[left] & sets[right] for left, right in (
        ("train", "validation"), ("train", "test"),
        ("validation", "test"),
    )):
        raise ValueError("Explicit patient partitions are not mutually disjoint")
    if set().union(*sets.values()) != set(range(len(subject_names))):
        raise ValueError("Explicit patient partitions do not cover the complete artifact")
    return arrays


def load_pretrain_mortality_common(
    data_path,
    seed,
    exclusion_subject_ids_path=None,
    landmark_hours=None,
    max_tokens=None,
    required_time_origin=None,
    patient_partitions_path=None,
):
    """Load canonical public data into (x, y4, names, train, validation, test, folds).

All sample arrays are stay-level. y4 stores [mortality,0,0,0]; names combine
the patient and stay index using the original patient-ID extraction convention."""
    if patient_partitions_path is None:
        raise ValueError("Current public datasets require explicit patient partitions via patient_partitions_path")
    if exclusion_subject_ids_path is not None:
        raise ValueError("Current public datasets are globally deduplicated before fixed partitioning; runtime exclusions are unsupported")
    with open(data_path, "rb") as f:
        d = pickle.load(f)
    validate_public_artifact_metadata(
        d, data_path, required_time_origin=required_time_origin
    )
    x, y = d["x"], d["y"]
    subject_names = d.get("name", list(range(len(x))))
    if len(subject_names) != len(x):
        raise ValueError("Patient counts in name and x differ")
    if landmark_hours is not None and landmark_hours <= 0:
        raise ValueError("landmark_hours must be positive")
    if max_tokens is not None and max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")

    excluded = _load_excluded_subject_ids(exclusion_subject_ids_path)
    if excluded and patient_partitions_path is not None:
        raise ValueError("Explicit partitions cannot be combined with runtime patient exclusions")
    available = {str(subject) for subject in subject_names}
    unmatched = excluded - available
    if unmatched:
        raise ValueError(f"Exclusion list has {len(unmatched)} subject IDs absent from current data")

    explicit = (
        _load_explicit_patient_partitions(
            patient_partitions_path, subject_names, seed
        )
        if patient_partitions_path is not None else None
    )
    flat_x, flat_y4, flat_names, flat_durations, flat_death_hours = [], [], [], [], []
    patient_flat_indices = [[] for _ in subject_names]
    death_hours_nested = d.get("death_hours")
    if required_time_origin == ICU_ADMISSION_TIME_ORIGIN:
        if death_hours_nested is None or len(death_hours_nested) != len(x):
            raise ValueError("ICU-admission artifact lacks patient-aligned death_hours")
    n_mismatch = 0
    for i in range(len(x)):
        subject = str(subject_names[i])
        if subject in excluded:
            x[i] = None
            y[i] = None
            continue
        if len(y[i]) != len(x[i]):
            n_mismatch += 1
        if death_hours_nested is not None and len(death_hours_nested[i]) != len(x[i]):
            raise ValueError(f"death_hours and x are not aligned by stay: patient_index={i}")
        for j in range(min(len(x[i]), len(y[i]))):
            prepared = _prepare_public_events(
                x[i][j], landmark_hours=landmark_hours, max_tokens=max_tokens
            )
            
            x[i][j] = prepared
            flat_x.append(prepared)
            flat_y4.append([int(y[i][j][1]), 0, 0, 0])
            flat_names.append(f"{subject}_{j}")
            flat_durations.append(y[i][j][0])
            flat_death_hours.append(
                None if death_hours_nested is None else death_hours_nested[i][j]
            )
            patient_flat_indices[i].append(len(flat_x) - 1)
    if n_mismatch:
        print(f"[pretrain_mortality] WARN: {n_mismatch} patients with "
              f"len(y)!=len(x), truncated to min")

    def expand(patient_indices):
        return sorted(stay_index for patient_index in patient_indices
                      for stay_index in patient_flat_indices[int(patient_index)])
    train_indices = expand(explicit["train"])
    val_indices = expand(explicit["validation"])
    test_indices = expand(explicit["test"])
    
    folds = [list(train_indices)]
    if landmark_hours is not None:
        keep = {
            i for i, duration in enumerate(flat_durations)
            if (duration is not None and float(duration) >= landmark_hours
                and not (
                    required_time_origin == ICU_ADMISSION_TIME_ORIGIN
                    and flat_y4[i][0] == 1
                    and (flat_death_hours[i] is None
                         or float(flat_death_hours[i]) < landmark_hours)
                ))
        }
        train_indices = [i for i in train_indices if i in keep]
        val_indices = [i for i in val_indices if i in keep]
        test_indices = [i for i in test_indices if i in keep]
        folds = [[i for i in fold if i in keep] for fold in folds]
    return flat_x, flat_y4, flat_names, train_indices, val_indices, test_indices, folds


def load_pretrain_mortality(
    data_path,
    few_shot_ratio=1.0,
    seed=42,
    pretrain=False,
    exclusion_subject_ids_path=None,
    landmark_hours=None,
    max_tokens=None,
    required_time_origin=None,
    patient_partitions_path=None,
):
    """Return train/validation/test CustomDataset objects and the vocabulary for neural models."""
    if few_shot_ratio != 1.0:
        raise ValueError("Current public tasks use all labels; legacy stay-level few-shot budgets are unavailable")
    (flat_x, flat_y4, flat_names, train_indices, val_indices, test_indices,
     folds) = load_pretrain_mortality_common(
        data_path, seed,
        exclusion_subject_ids_path=exclusion_subject_ids_path,
        landmark_hours=landmark_hours,
        max_tokens=max_tokens,
        required_time_origin=required_time_origin,
        patient_partitions_path=patient_partitions_path,
    )

    y_copy = [yi[0] for yi in flat_y4]
    vocab = _build_vocab_from_data(flat_x)
    lab_bin_funcs = _get_lab_bin_funcs_from_split(flat_x, train_indices)

    selected = _select_fewshot_folds(folds, few_shot_ratio)
    train_data, _ = _build_full_split(flat_x, y_copy, selected, lab_bin_funcs)
    val_data, _ = _build_full_split(flat_x, y_copy, val_indices, lab_bin_funcs)
    test_data, _ = _build_full_split(flat_x, y_copy, test_indices, lab_bin_funcs)
    print(f"[pretrain_mortality] {data_path}: samples={len(flat_x)} "
          f"train {len(train_data)} / val {len(val_data)} / test {len(test_data)} "
          f"(few_shot_ratio={few_shot_ratio}, seed={seed})")

    test_dataset = CustomDataset(test_data, pretrain)
    test_dataset.sample_ids, test_dataset.cluster_ids = build_public_test_metadata(
        flat_x, flat_names, test_indices
    )
    return (CustomDataset(train_data, pretrain),
            CustomDataset(val_data, pretrain),
            test_dataset,
            vocab)
