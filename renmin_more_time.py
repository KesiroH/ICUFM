import os
import pickle
import time
import hashlib
import json
from numbers import Integral
from dataset.dataloader import CustomDataset, get_lab_bin_funcs
from collections import defaultdict
import random
import numpy as np
from skmultilearn.model_selection import IterativeStratification



# Hospital y columns are [die, crrt, delayed].
STRATIFY_LABELS = [0, 1, 2]
STRATIFY_OUTCOMES = ("in-hospital mortality", "CRRT initiation", "delayed liberation")
RENMIN_SPLIT_PROTOCOL = "v3_patient3_hospital_mortality_v2"
RENMIN_SPLIT_SCHEMA = 3


N_FOLDS = 80
# Original category identities; see docs/CHINESE_SCHEMA.md for English meanings.
CATEGORICAL_FEATURES = frozenset(("手术", "诊断", "药物", "process", "diagnose", "drug",
                                  "Drug", "Procedure", "Diagnosis"))  
RENMIN_CATEGORICAL_FEATURES = frozenset(("手术", "诊断", "药物"))


def _is_categorical_event(feature, unit):
    """Recognize the original coarse categorical names with unit=None; treat other events as numerical/static inputs."""
    return feature in CATEGORICAL_FEATURES and unit is None


def _categorical_value_atoms(value):
    """Split historical +-joined categorical values into nonempty atomic names, preserving order."""
    return [atom.strip() for atom in str(value).split("+") if atom.strip()]


def _iter_atomic_quads(quads):
    """Yield downstream quads, expanding composite categories into separate same-timestamp positions."""
    for time_value, feature, value, unit in quads:
        if feature in RENMIN_CATEGORICAL_FEATURES and unit is None:
            for atom in _categorical_value_atoms(value):
                yield (time_value, feature, atom, unit)
        else:
            yield (time_value, feature, value, unit)


def materialize_atomic_quads(quads):
    """Materialize a new event list using the current atomic categorical convention."""
    return list(_iter_atomic_quads(quads))


def _build_vocab_from_data(x):
    """Build the shared hospital vocabulary from the supplied full dataset.

Include coarse feature/unit names, +-split atomic categorical names, and
numerical feature/unit names for the existing tokenizer representation."""
    vocab = []
    for i in range(len(x)):
        for time, feature, value, unit in _iter_atomic_quads(x[i]):
            is_event = _is_categorical_event(feature, unit)
            
            lab_str = feature + " " + unit if unit is not None else feature
            vocab.append(lab_str)
            
            if is_event:
                vocab.append(str(value))
    return list(set(vocab))


def _patient_of(name):
    """Recover the patient identifier by removing the final underscore suffix from a stay name."""
    return str(name).rsplit("_", 1)[0]


def _ddp_info():
    """Return (rank, world_size, distributed); use (0,1,False) without an initialized process group."""
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size(), True
    except Exception:
        pass
    return 0, 1, False


def _atomic_write_pickle(target, obj):
    """Atomically replace a pickle via a same-directory temporary file; safe for the existing DDP write pattern."""
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = "{}.tmp.{}.{}".format(target, os.getpid(), int(time.time() * 1e6))
    try:
        with open(tmp, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, target)  
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _split_cache_path(data_path, seed, n_folds):
    """Use a separate JSON cache for the three-outcome patient protocol, without overwriting old stay folds."""
    pkl_stem = os.path.splitext(os.path.basename(data_path))[0]
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(data_path)),
                             ".split_cache_patient3_v2")
    return os.path.join(cache_dir, f"{pkl_stem}_seed{seed}_nf{n_folds}.json")


def _atomic_write_json(target, obj):
    """Atomically write private index JSON; the caller enforces rank-zero writing and barriers."""
    target = os.fspath(target)
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    temporary = f"{target}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(obj, handle, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False)
            handle.write("\n")
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def _stratification_targets(y, stratify_labels=None):
    """Validate three binary hospital labels or explicitly selected public stratification columns."""
    indices = tuple(STRATIFY_LABELS if stratify_labels is None else stratify_labels)
    try:
        values = np.asarray(y)
    except (TypeError, ValueError) as exc:
        raise ValueError("Hospital y must contain exactly three columns [die, crrt, delayed]") from exc
    if stratify_labels is None and (values.ndim != 2 or values.shape[1] != 3):
        raise ValueError("Hospital y must contain exactly three columns [die, crrt, delayed]")
    if (values.ndim != 2 or not indices or len(set(indices)) != len(indices)
            or any(not isinstance(i, Integral) or isinstance(i, bool)
                   or i < 0 or i >= values.shape[1] for i in indices)):
        raise ValueError("Stratification columns do not match the input schema")
    selected = values[:, indices]
    if not np.isin(selected, (0, 1)).all():
        raise ValueError("Stratification labels must be nonmissing binary values")
    return selected.astype(np.int32)


def _split_identity_sha256(y, names):
    """Bind sample order, patient membership, and three outcomes using hashes without exporting patient IDs."""
    targets = _stratification_targets(y)
    if len(targets) != len(names):
        raise ValueError("Labels and sample names have different lengths")
    encoded = json.dumps([str(name) for name in names], ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(encoded)
    digest.update(b"\0")
    digest.update(targets.astype(np.uint8).tobytes())
    return digest.hexdigest()


def _checked_stay_indices(values, n_samples, role):
    """Reject out-of-range, duplicate, boolean, or floating indices rather than coercing artifact errors."""
    if not isinstance(values, (list, tuple, np.ndarray)):
        raise ValueError(f"{role} must be an index sequence")
    if any(not isinstance(i, Integral) or isinstance(i, (bool, np.bool_))
           or i < 0 or i >= n_samples for i in values):
        raise ValueError(f"{role} contains invalid or out-of-range indices")
    result = [int(i) for i in values]
    if len(result) != len(set(result)):
        raise ValueError(f"{role} contains duplicate indices")
    return result


def validate_patient_partitions(names, train, validation, test, folds, n_folds):
    """Validate patient-level split/fold disjointness and complete stay coverage; return anonymous summaries only."""
    n_samples = len(names)
    if len(set(map(str, names))) != n_samples:
        raise ValueError("Sample names are not unique; cannot bind patient partitions")
    roles = {
        role: _checked_stay_indices(values, n_samples, role)
        for role, values in (("train", train), ("validation", validation),
                             ("test", test))
    }
    sets = {role: set(values) for role, values in roles.items()}
    if sum(map(len, sets.values())) != len(set().union(*sets.values())):
        raise ValueError("train/validation/test are not mutually disjoint")
    if set().union(*sets.values()) != set(range(n_samples)):
        raise ValueError("train/validation/test do not cover all samples")
    patient_roles = defaultdict(set)
    patient_counts = {}
    for role, indices in roles.items():
        patients = {_patient_of(names[i]) for i in indices}
        patient_counts[role] = len(patients)
        for patient in patients:
            patient_roles[patient].add(role)
    if any(len(values) != 1 for values in patient_roles.values()):
        raise ValueError("Patients cross train/validation/test partitions")
    if not isinstance(folds, (list, tuple)) or len(folds) != n_folds:
        raise ValueError("Incorrect patient-fold count")
    patient_folds = defaultdict(set)
    flat = []
    for fold_id, values in enumerate(folds):
        indices = _checked_stay_indices(values, n_samples, "fold")
        flat.extend(indices)
        for i in indices:
            patient_folds[_patient_of(names[i])].add(fold_id)
    if len(flat) != len(set(flat)) or set(flat) != sets["train"]:
        raise ValueError("Patient folds do not cover training stays exactly once")
    if any(len(values) != 1 for values in patient_folds.values()):
        raise ValueError("A training patient crosses multiple folds")
    return {"n_samples": n_samples, "n_patients": len(patient_roles),
            "n_folds": n_folds, "partition_patients": patient_counts,
            "partition_stays": {k: len(v) for k, v in roles.items()},
            "cross_partition_patients": 0, "cross_fold_patients": 0}


def _sha256_file(path, block_size=8 * 1024 * 1024):
    """Stream an artifact SHA-256 for fixed-partition binding across machines."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def load_explicit_partitions(path, data_path, seed, n_samples,
                             n_folds=N_FOLDS, *, names=None, y=None,
                             require_patient_folds=False):
    """Read data-hash-bound partitions under the current three-outcome patient protocol.

Accept only the current patient-level JSON, not legacy four-label/stay-fold artifacts."""
    if not os.fspath(path).endswith(".json"):
        raise ValueError("Current Renmin protocol rejects legacy pickle partitions; use three-outcome patient JSON")
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Explicit partitions must be a dictionary artifact")
    schema = payload.get("schema_version")
    if schema != RENMIN_SPLIT_SCHEMA:
        raise ValueError("Unsupported Renmin explicit-partition schema_version")
    if require_patient_folds and schema != RENMIN_SPLIT_SCHEMA:
        raise ValueError("Current Renmin protocol rejects legacy four-label/stay folds; generate three-outcome patient partitions")
    if int(payload.get("seed", -1)) != int(seed):
        raise ValueError("Renmin explicit-partition seed does not match")
    if int(payload.get("n_samples", -1)) != int(n_samples):
        raise ValueError("Renmin explicit-partition sample count does not match")
    if int(payload.get("n_folds", -1)) != int(n_folds):
        raise ValueError("Renmin explicit-partition fold count does not match")
    if payload.get("data_sha256") != _sha256_file(data_path):
        raise ValueError("Renmin explicit-partition data SHA-256 does not match")
    required = ("train", "validation", "test", "folds")
    if any(key not in payload for key in required):
        raise ValueError("Renmin explicit partitions have missing fields")
    train = _checked_stay_indices(payload["train"], n_samples, "train")
    validation = _checked_stay_indices(payload["validation"], n_samples, "validation")
    test = _checked_stay_indices(payload["test"], n_samples, "test")
    folds = [_checked_stay_indices(fold, n_samples, "fold")
             for fold in payload["folds"]]
    if len(folds) != n_folds:
        raise ValueError("Incorrect Renmin explicit-fold count")
    sets = [set(train), set(validation), set(test)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError("Renmin explicit train/validation/test are not mutually disjoint")
    if set().union(*sets) != set(range(n_samples)):
        raise ValueError("Renmin explicit partitions do not cover all samples")
    flat_folds = [value for fold in folds for value in fold]
    if len(flat_folds) != len(train) or set(flat_folds) != sets[0]:
        raise ValueError("Renmin explicit few-shot folds do not exactly cover train")
    if len(flat_folds) != len(set(flat_folds)):
        raise ValueError("Renmin explicit few-shot folds contain duplicate samples")
    if schema == RENMIN_SPLIT_SCHEMA:
        if names is None or y is None or len(names) != n_samples:
            raise ValueError("Three-outcome patient artifacts must bind current names and y")
        if not _patient3_protocol_matches(payload):
            raise ValueError("Three-outcome patient artifact protocol/label schema differs")
        if payload.get("identity_sha256") != _split_identity_sha256(y, names):
            raise ValueError("Three-outcome patient artifact sample-order/label hash differs")
        validate_patient_partitions(names, train, validation, test, folds, n_folds)
    return train, validation, test, folds


def _patient3_protocol_matches(metadata):
    """Check split unit, fold unit, and all three stratification labels within the same schema."""
    return (metadata.get("protocol") == RENMIN_SPLIT_PROTOCOL
            and metadata.get("stratify_labels") == STRATIFY_LABELS
            and metadata.get("stratify_outcomes") == list(STRATIFY_OUTCOMES)
            and metadata.get("split_unit") == "patient"
            and metadata.get("fold_unit") == "patient")


def _cache_valid(obj, n_samples, pkl_mtime, n_folds, *, seed, names,
                 identity_sha256, data_sha256):
    if not isinstance(obj, dict):
        return False
    m = obj.get("meta", {})
    valid = (isinstance(m, dict) and m.get("n_samples") == n_samples
            and m.get("pkl_mtime") == pkl_mtime
            and m.get("n_folds") == n_folds
            and m.get("seed") == seed
            and m.get("identity_sha256") == identity_sha256
            and m.get("data_sha256") == data_sha256
            and m.get("schema_version") == RENMIN_SPLIT_SCHEMA
            and _patient3_protocol_matches(m)
            and isinstance(obj.get("folds"), list)
            and len(obj["folds"]) == n_folds)
    if not valid:
        return False
    try:
        validate_patient_partitions(names, obj["train"], obj["val"], obj["test"],
                                    obj["folds"], n_folds)
    except (KeyError, TypeError, ValueError):
        return False
    return True


def _compute_patient_level_split(y, names, seed, stratify_labels=None):
    """Stratify on the patient-level OR of the three outcomes without splitting patients.

Shuffle patients by seed, use five-fold IterativeStratification (four folds train),
and divide the fifth fold into validation/test. Expand back to sorted stay indices."""
    y_arr = _stratification_targets(y, stratify_labels)
    if len(y_arr) != len(names):
        raise ValueError("Labels and sample names have different lengths")
    pat_to_stays = defaultdict(list)
    for i, nm in enumerate(names):
        pat_to_stays[_patient_of(nm)].append(i)
    patients = list(pat_to_stays.keys())
    n_pat = len(patients)

    pat_labels = np.zeros((n_pat, y_arr.shape[1]), dtype=np.int32)
    for pi, p in enumerate(patients):
        pat_labels[pi] = (y_arr[pat_to_stays[p]].sum(axis=0) > 0).astype(np.int32)

    rng = np.random.default_rng(seed)
    order = np.arange(n_pat)
    rng.shuffle(order)
    pat_shuffled = pat_labels[order]

    
    
    np.random.seed(seed)
    strat5 = IterativeStratification(
        n_splits=5, order=1, sample_distribution_per_fold=[0.2] * 5)
    fold_pat = []
    for _, test_idx in strat5.split(np.arange(n_pat), pat_shuffled):
        fold_pat.append(order[test_idx])

    strat2 = IterativeStratification(
        n_splits=2, order=1, sample_distribution_per_fold=[0.5, 0.5])
    val_sub, test_sub = next(strat2.split(fold_pat[4], pat_labels[fold_pat[4]]))

    train_pat = np.concatenate(fold_pat[:4])
    val_pat = fold_pat[4][val_sub]
    test_pat = fold_pat[4][test_sub]

    def expand(pat_idx_arr):
        out = []
        for pi in pat_idx_arr:
            out.extend(pat_to_stays[patients[pi]])
        return sorted(out)

    return expand(train_pat), expand(val_pat), expand(test_pat)


def _compute_fewshot_folds(y, train_indices, seed, n_folds, *, names,
                           stratify_labels=None):
    """Stratify training patients by three OR-aggregated labels, then expand all their stays without splitting patients."""
    targets = _stratification_targets(y, stratify_labels)
    if len(names) != len(targets):
        raise ValueError("Labels and sample names have different lengths")
    train = _checked_stay_indices(train_indices, len(names), "train")
    patient_stays = defaultdict(list)
    for i in sorted(train):
        patient_stays[_patient_of(names[i])].append(i)
    groups = list(patient_stays.values())
    if (not isinstance(n_folds, Integral) or isinstance(n_folds, bool)
            or n_folds < 2 or len(groups) < n_folds):
        raise ValueError("Patient folds require at least two folds and at least as many training patients")
    patient_labels = np.array([
        (targets[indices].sum(axis=0) > 0).astype(np.int32)
        for indices in groups
    ])
    order = np.arange(len(groups))
    np.random.default_rng(seed).shuffle(order)
    np.random.seed(seed)
    stratifier = IterativeStratification(
        n_splits=n_folds, order=1,
        sample_distribution_per_fold=[1.0 / n_folds] * n_folds)
    folds = []
    for _, held_out in stratifier.split(np.arange(len(groups)), patient_labels[order]):
        folds.append(sorted(i for pi in order[held_out] for i in groups[int(pi)]))
    return folds


def build_patient3_partitions(y, names, seed, n_folds=N_FOLDS):
    """Build verifiable three-outcome patient partitions/folds without changing source PKLs or historical artifacts."""
    train, validation, test = _compute_patient_level_split(y, names, seed)
    folds = _compute_fewshot_folds(y, train, seed, n_folds, names=names)
    validate_patient_partitions(names, train, validation, test, folds, n_folds)
    return {
        "schema_version": RENMIN_SPLIT_SCHEMA, "protocol": RENMIN_SPLIT_PROTOCOL,
        "data_version": RENMIN_SPLIT_PROTOCOL, "seed": int(seed), "n_samples": len(names),
        "n_folds": int(n_folds), "split_unit": "patient", "fold_unit": "patient",
        "stratify_labels": list(STRATIFY_LABELS),
        "stratify_outcomes": list(STRATIFY_OUTCOMES),
        "identity_sha256": _split_identity_sha256(y, names),
        "train": train, "validation": validation, "test": test, "folds": folds,
    }


def renmin_split_contract(y, names, train, validation, test, folds, seed, ratio, *,
                           data_path, ventilation_path=None):
    """Bind checkpoints and predictions to hospital inputs, patient partitions, and label budgets."""
    indices = {"train": train, "validation": validation, "test": test, "folds": folds}
    encoded = json.dumps(indices, sort_keys=True, separators=(",", ":")).encode()
    contract = {"schema_version": RENMIN_SPLIT_SCHEMA,
            "protocol": RENMIN_SPLIT_PROTOCOL, "seed": int(seed),
            "data_sha256": _sha256_file(data_path),
            "identity_sha256": _split_identity_sha256(y, names),
            "partition_indices_sha256": hashlib.sha256(encoded).hexdigest(),
            "few_shot_ratio": 1.0 if ratio is None else float(ratio)}
    if ventilation_path is not None:
        contract["ventilation_sha256"] = _sha256_file(ventilation_path)
    return contract


def validate_renmin_checkpoint_contract(checkpoint, expected):
    """Allow evaluation only with a checkpoint bound to the current patient partition and label budget."""
    if expected is not None and checkpoint.get("renmin_split_contract") != expected:
        raise ValueError("Checkpoint is not bound to the current hospital inputs, three-outcome patient partition, and label budget")


def _select_fewshot_folds(folds, few_shot_ratio, n_folds=None):
    """Select the nested union of the first k training-patient folds.

k=round(ratio*n_folds), clipped to [1,n_folds]; ratio>=1 uses all training data."""
    if n_folds is None:
        n_folds = len(folds)
    if few_shot_ratio is None or few_shot_ratio >= 1.0:
        return [i for f in folds for i in f]
    k = int(round(few_shot_ratio * n_folds))
    k = max(1, min(k, len(folds)))
    return [i for f in folds[:k] for i in f]


def _load_data_common(data_path, seed, partitions_path=None):
    """Load hospital data with deterministic patient partitions and nested training folds.

Return (x,y,names,train,validation,test,folds). Aggregate three outcomes by
patient OR before stratification. Use the private patient3 JSON cache; rank zero
constructs and atomically writes it, barriers synchronize distributed readers."""
    
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    x, y, names = data["x"], data["y"], data["names"]
    n_samples = len(x)
    targets = _stratification_targets(y)
    if len(targets) != n_samples or len(names) != n_samples:
        raise ValueError("Hospital x, y, and names must have matching sample counts")
    if partitions_path is not None:
        train_indices, val_indices, test_indices, folds = \
            load_explicit_partitions(
                partitions_path, data_path, seed, n_samples, N_FOLDS,
                names=names, y=y, require_patient_folds=True,
            )
        return (x, y, names, train_indices, val_indices, test_indices,
                folds)
    pkl_mtime = os.path.getmtime(data_path)
    cache_file = _split_cache_path(data_path, seed, N_FOLDS)
    identity_sha256 = _split_identity_sha256(y, names)
    data_sha256 = _sha256_file(data_path)
    rank, world_size, is_dist = _ddp_info()

    def _load_valid():
        if not os.path.exists(cache_file):
            return None
        try:
            with open(cache_file, encoding="utf-8") as f:
                obj = json.load(f)
        except Exception:
            return None
        return obj if _cache_valid(
            obj, n_samples, pkl_mtime, N_FOLDS, seed=seed, names=names,
            identity_sha256=identity_sha256, data_sha256=data_sha256) else None

    def _compute():
        payload = build_patient3_partitions(y, names, seed, N_FOLDS)
        return {"train": payload["train"], "val": payload["validation"],
                "test": payload["test"], "folds": payload["folds"],
                "meta": {**{k: v for k, v in payload.items()
                             if k not in ("train", "validation", "test", "folds")},
                         "pkl_mtime": pkl_mtime, "data_sha256": data_sha256}}

    cache = _load_valid() if rank == 0 or not is_dist else None
    if is_dist:
        if rank == 0 and cache is None:
            cache = _compute()
            _atomic_write_json(cache_file, cache)
        import torch.distributed as dist
        
        dist.barrier()
        if rank != 0:
            cache = _load_valid()
            if cache is None:
                raise RuntimeError("Cannot read a valid three-outcome patient cache after rank-zero synchronization")
    elif cache is None:
        cache = _compute()
        _atomic_write_json(cache_file, cache)

    train_indices = cache["train"]
    val_indices = cache["val"]
    test_indices = cache["test"]
    folds = cache["folds"]

    if rank == 0:
        print(f"[split seed={seed} protocol={RENMIN_SPLIT_PROTOCOL}] patient-level stratified  "
              f"Train {len(train_indices)} / Val {len(val_indices)} / Test {len(test_indices)}  "
              f"| three-outcome patient-level fewshot folds={len(folds)}")
    return x, y, names, train_indices, val_indices, test_indices, folds


def _get_lab_bin_funcs_from_split(x, train_indices, max_time=None):
    """Fit numerical bins from training events only, excluding categorical events.

If max_time is supplied, use only t<max_time, matching downstream truncation."""
    lab_values = {}
    for i in train_indices:
        for j in range(len(x[i])):
            time, feature, value, unit = x[i][j]
            if max_time is not None and time >= max_time:
                continue
            is_event = _is_categorical_event(feature, unit)
            if is_event:
                continue
            lab = feature + " " + unit if unit is not None and unit != "" else feature
            try:
                lab_values.setdefault(lab, []).append(float(value))
            except (ValueError, TypeError):
                pass
    return get_lab_bin_funcs(lab_values)


def _build_full_split(x, y_copy, indices, lab_bin_funcs, min_items=5, max_time=None):
    """Build numerical and atomic categorical input sequences without modifying x.

Categorical events use the original coarse keys and unit=None; +-joined values
expand into same-time positions with the coarse lab, atomic name, and a zero
placeholder value. Numerical inputs use feature/unit keys, bin indices, and no
category name; -1 denotes missing values. Keep t<max_time when set and apply
min_items after truncation. Each output has time/lab/value/cat_value_name/labels."""
    filtered_count = 0
    data_list = []
    for idx in indices:
        items = x[idx]
        if max_time is not None:
            items = [q for q in items if q[0] < max_time]
        items = list(_iter_atomic_quads(items))
        if len(items) < min_items:
            filtered_count += 1
            continue
        labs = []
        binned_values = []
        cat_value_names = []
        for j in range(len(items)):
            time, feature, value, unit = items[j]
            is_event = _is_categorical_event(feature, unit)
            if is_event:
                lab = feature
                binned_values.append(0)              # placeholder
                cat_value_names.append(str(value))     
            else:
                lab = feature + " " + unit if unit is not None and unit != "" else feature
                fn = lab_bin_funcs.get(lab)
                try:
                    raw = None if value is None else float(value)
                except (ValueError, TypeError):
                    raw = None
                
                binned_values.append(-1 if (fn is None or raw is None) else fn(raw))
                cat_value_names.append(None)           
            labs.append(lab)
        data_list.append({
            "time": [items[j][0] for j in range(len(items))],
            "lab": labs,
            "value": binned_values,
            "cat_value_name": cat_value_names,
            "labels": y_copy[idx],
        })
    return data_list, filtered_count


# =============================================================================

# =============================================================================


def _filter_landmark(data_path, task, indices_lists, window_hours=48.0):
    """Apply the fixed-window risk-set filter for one target outcome.

Require known ICU discharge and duration>=window_hours. Mortality requires no
death strictly before the landmark; CRRT requires no treatment strictly before
it (positive labels without event timing are conservatively excluded). Do not
exclude other outcomes. Events exactly at the landmark are retained. Missing
optional fields fall back to available conditions for synthetic inputs. Apply
the filter to each provided index list, including training-budget folds."""
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    n = len(data["names"])
    death_steps = data.get("death_time_steps", [None] * n)
    crrt_time_steps = data.get("crrt_time_steps", [None] * n)
    icu_in = data.get("icu_intime", [None] * n)
    icu_out = data.get("icu_outtime", [None] * n)
    y_all = data.get("y", [None] * n)

    def _keep(i):
        in_t, out_t = icu_in[i], icu_out[i]
        if in_t is None or out_t is None:
            return False  
        if (out_t - in_t).total_seconds() / 3600.0 < window_hours:
            return False  
        if task == "mortality":
            ds = death_steps[i]
            if ds is not None and float(ds[1]) < window_hours:
                return False  
        elif task == "crrt":
            first_start = crrt_time_steps[i]
            if first_start is not None:
                if float(first_start[1]) < window_hours:
                    return False  
            elif y_all[i] is not None and y_all[i][1] == 1:
                return False  
        return True

    return [[i for i in idxs if _keep(i)] for idxs in indices_lists]


def _filter_min_items(x, indices_lists, min_items=5):
    """Apply the same post-truncation minimum event count to neural and tabular cohorts.

Filter each provided index list independently; the current threshold is five."""
    return [[i for i in idxs if len(x[i]) >= min_items] for idxs in indices_lists]


def _truncate_quads(quads, max_time):
    """Return a new list containing only events with t<max_time; keep source PKLs unchanged."""
    if max_time is None:
        return quads
    return [q for q in quads if q[0] < max_time]


def _build_test_metadata(x, names, test_indices, max_time=None, min_items=5):
    """Build sample and patient-cluster IDs aligned with max_time/min_items filtering.

sample_ids are retained global stay indices; cluster_ids follow patient first
appearance under the original patient-ID extraction convention."""
    kept = []
    for i in test_indices:
        items = x[i] if max_time is None else [q for q in x[i] if q[0] < max_time]
        if sum(1 for _ in _iter_atomic_quads(items)) >= min_items:
            kept.append(int(i))
    keys = [_patient_of(names[i]) for i in kept]
    key_to_cluster = {k: c for c, k in enumerate(dict.fromkeys(keys))}
    return (np.asarray(kept, dtype=np.int64),
            np.asarray([key_to_cluster[k] for k in keys], dtype=np.int64))


def load_renmin_mortality_more(
    data_path='data/renmin/renmin_v2.4.pkl',
    few_shot_ratio=1.0,
    seed=67736,
    landmark_48h=False,
    landmark_hours=None,
    partitions_path=None,
):
    """Load the current 48-hour task under the three-outcome patient partition and nested-budget protocol."""
    if seed != 67736 or landmark_hours not in (None, 48.0):
        raise ValueError("Current hospital experiments require seed 67736 and a 48h window")
    x, y, names, train_indices, val_indices, test_indices, folds = \
        _load_data_common(data_path, seed, partitions_path=partitions_path)
    split_contract = renmin_split_contract(
        y, names, train_indices, val_indices, test_indices, folds, seed, few_shot_ratio,
        data_path=data_path)
    win = 48.0
    max_time = None
    if win is not None:
        filtered = _filter_landmark(
            data_path, "mortality",
            [train_indices, val_indices, test_indices] + list(folds),
            window_hours=win)
        train_indices, val_indices, test_indices = filtered[0], filtered[1], filtered[2]
        folds = filtered[3:]
        max_time = win
        print(f"[mortality] landmark_{win:g}h: train {len(train_indices)} / "
              f"val {len(val_indices)} / test {len(test_indices)} "
              f"(truncate events at t<{win:g}h)")

    y_copy = [yi[0] for yi in y]

    vocab = _build_vocab_from_data(x)
    lab_bin_funcs = _get_lab_bin_funcs_from_split(x, train_indices, max_time=max_time)

    selected_indices = _select_fewshot_folds(folds, few_shot_ratio)
    train_data, train_filtered = _build_full_split(x, y_copy, selected_indices, lab_bin_funcs,
                                                   max_time=max_time)

    val_data, val_filtered = _build_full_split(x, y_copy, val_indices, lab_bin_funcs,
                                               max_time=max_time)
    test_data, test_filtered = _build_full_split(x, y_copy, test_indices, lab_bin_funcs,
                                                 max_time=max_time)

    print(f"[Full data] Filter condition: entries < 5 per sample")
    print(f"[Full data] Split (after filtering) - Train: {len(train_data)} ({train_filtered} filtered), Val: {len(val_data)} ({val_filtered} filtered), Test: {len(test_data)} ({test_filtered} filtered)")

    test_dataset = CustomDataset(test_data)
    test_dataset.renmin_split_contract = split_contract
    
    test_dataset.sample_ids, test_dataset.cluster_ids = _build_test_metadata(
        x, names, test_indices, max_time=max_time)
    return CustomDataset(train_data), CustomDataset(val_data), test_dataset, vocab


# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------


def load_renmin_crrt_time(
    data_path='data/renmin/renmin_v2.4.pkl',
    few_shot_ratio=1.0,
    seed=67736,
    landmark_48h=False,
    landmark_hours=None,
    partitions_path=None,
):
    """Load the current 48-hour task under the three-outcome patient partition and nested-budget protocol."""
    if seed != 67736 or landmark_hours not in (None, 48.0):
        raise ValueError("Current hospital experiments require seed 67736 and a 48h window")
    x, y, names, train_indices, val_indices, test_indices, folds = \
        _load_data_common(data_path, seed, partitions_path=partitions_path)
    split_contract = renmin_split_contract(
        y, names, train_indices, val_indices, test_indices, folds, seed, few_shot_ratio,
        data_path=data_path)
    win = 48.0
    max_time = None
    if win is not None:
        filtered = _filter_landmark(
            data_path, "crrt",
            [train_indices, val_indices, test_indices] + list(folds),
            window_hours=win)
        train_indices, val_indices, test_indices = filtered[0], filtered[1], filtered[2]
        folds = filtered[3:]
        max_time = win
        print(f"[crrt] landmark_{win:g}h: train {len(train_indices)} / "
              f"val {len(val_indices)} / test {len(test_indices)} "
              f"(truncate events at t<{win:g}h)")
    y_copy = [yi[1] for yi in y]
    vocab = _build_vocab_from_data(x)
    lab_bin_funcs = _get_lab_bin_funcs_from_split(x, train_indices, max_time=max_time)
    selected_indices = _select_fewshot_folds(folds, few_shot_ratio)
    train_data, train_filtered = _build_full_split(x, y_copy, selected_indices, lab_bin_funcs,
                                                   max_time=max_time)
    val_data, val_filtered = _build_full_split(x, y_copy, val_indices, lab_bin_funcs,
                                               max_time=max_time)
    test_data, test_filtered = _build_full_split(x, y_copy, test_indices, lab_bin_funcs,
                                                 max_time=max_time)
    print(f"[crrt] Filter condition: entries < 5 per sample")
    print(f"[crrt] Split (after filtering) - Train: {len(train_data)} ({train_filtered} filtered), Val: {len(val_data)} ({val_filtered} filtered), Test: {len(test_data)} ({test_filtered} filtered)")
    test_dataset = CustomDataset(test_data)
    test_dataset.renmin_split_contract = split_contract
    test_dataset.sample_ids, test_dataset.cluster_ids = _build_test_metadata(
        x, names, test_indices, max_time=max_time)
    return CustomDataset(train_data), CustomDataset(val_data), test_dataset, vocab


def _vent_intervals_sidecar_path(data_path):
    """Locate vent_intervals_{data_filename}.pkl beside the canonical hospital data.

It contains stay_id -> [(start_h,end_h),...] relative to ICU admission, built
from the original order/nursing sources by data/renmin/build_vent_intervals.py."""
    stem = os.path.splitext(os.path.basename(data_path))[0]
    return os.path.join(os.path.dirname(os.path.abspath(data_path)),
                        f"vent_intervals_{stem}.pkl")


def _delayed_onvent_cohort_and_labels(data_path, window_hours=48.0,
                                      threshold_hours=168.0):
    """Build the on-ventilation landmark cohort and delayed-liberation labels.

Require known ICU duration>=window_hours, an interval with start<=window<end,
and an outcome still unresolved (first ventilation start + threshold > window).
Positive means last end - first start >= threshold, unlike the compatibility
PKL label using strict >. Return a keep mask and labels. Missing ventilation
intervals exclude the stay; a missing sidecar raises an error."""
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    names = data["names"]
    n = len(names)
    icu_in = data.get("icu_intime", [None] * n)
    icu_out = data.get("icu_outtime", [None] * n)
    sidecar = _vent_intervals_sidecar_path(data_path)
    if not os.path.exists(sidecar):
        raise FileNotFoundError(
            f"Ventilation-interval sidecar is missing: {sidecar}"
            f" (first run data/renmin/build_vent_intervals.py)")
    with open(sidecar, 'rb') as f:
        iv = pickle.load(f)
    keep_mask = [False] * n
    labels = {}
    for i, nm in enumerate(names):
        in_t, out_t = icu_in[i], icu_out[i]
        if in_t is None or out_t is None:
            continue
        if (out_t - in_t).total_seconds() / 3600.0 < window_hours:
            continue
        intervals = iv.get(nm)
        if not intervals:
            continue
        fs = min(s for s, e in intervals)
        le = max(e for s, e in intervals)
        if not any(s <= window_hours < e for s, e in intervals):
            continue
        if fs + threshold_hours <= window_hours:
            continue
        keep_mask[i] = True
        labels[i] = 1 if (le - fs) >= threshold_hours else 0
    return keep_mask, labels


def load_renmin_delayed_weaning_time(
    data_path='data/renmin/renmin_v2.4.pkl',
    few_shot_ratio=1.0,
    seed=67736,
    landmark_48h=False,
    landmark_hours=None,
    delayed_onvent=True,
    partitions_path=None,
):
    """Load the current 48-hour task under the three-outcome patient partition and nested-budget protocol."""
    if seed != 67736 or landmark_hours not in (None, 48.0):
        raise ValueError("Current hospital experiments require seed 67736 and a 48h window")
    x, y, names, train_indices, val_indices, test_indices, folds = \
        _load_data_common(data_path, seed, partitions_path=partitions_path)
    split_contract = renmin_split_contract(
        y, names, train_indices, val_indices, test_indices, folds, seed, few_shot_ratio,
        data_path=data_path, ventilation_path=_vent_intervals_sidecar_path(data_path))
    win = 48.0
    if not delayed_onvent:
        raise ValueError("Current delayed-liberation tasks require the onvent cohort at 48h")
    max_time = win
    keep_mask, onvent_labels = _delayed_onvent_cohort_and_labels(data_path, window_hours=win)
    train_indices = [i for i in train_indices if keep_mask[i]]
    val_indices = [i for i in val_indices if keep_mask[i]]
    test_indices = [i for i in test_indices if keep_mask[i]]
    folds = [[i for i in f if keep_mask[i]] for f in folds]
    y_copy = [onvent_labels.get(i, 0) for i in range(len(y))]
    vocab = _build_vocab_from_data(x)
    lab_bin_funcs = _get_lab_bin_funcs_from_split(x, train_indices, max_time=max_time)
    selected_indices = _select_fewshot_folds(folds, few_shot_ratio)
    train_data, train_filtered = _build_full_split(x, y_copy, selected_indices, lab_bin_funcs,
                                                   max_time=max_time)
    val_data, val_filtered = _build_full_split(x, y_copy, val_indices, lab_bin_funcs,
                                               max_time=max_time)
    test_data, test_filtered = _build_full_split(x, y_copy, test_indices, lab_bin_funcs,
                                                 max_time=max_time)
    print(f"[delayed_weaning] Filter condition: entries < 5 per sample")
    print(f"[delayed_weaning] Split (after filtering) - Train: {len(train_data)} ({train_filtered} filtered), Val: {len(val_data)} ({val_filtered} filtered), Test: {len(test_data)} ({test_filtered} filtered)")
    test_dataset = CustomDataset(test_data)
    test_dataset.renmin_split_contract = split_contract
    test_dataset.sample_ids, test_dataset.cluster_ids = _build_test_metadata(
        x, names, test_indices, max_time=max_time)
    return CustomDataset(train_data), CustomDataset(val_data), test_dataset, vocab
