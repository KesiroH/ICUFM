"""Train/evaluate CPU logistic-regression and MLP baselines.

Reuse the neural pipeline patient partitions, nested patient label-budget folds,
and binary metrics. Outputs use {save_dir}/{dataset}/{model}/{seed}/.
Current experiments require seed 67736, explicit current public partitions,
and the current three-outcome hospital protocol. See the root README and
scripts/review/README.md for runnable commands and input prerequisites."""
import argparse
import importlib.util
import json
import logging
import os






if importlib.util.find_spec("torch") is None:
    import sys
    import types
    for _mod in ("torch", "torch.distributed", "torch.nn", "torch.nn.functional"):
        sys.modules[_mod] = types.ModuleType(_mod)
    
    
    sys.modules["torch"].Tensor = type("Tensor", (), {})
    _stub = types.ModuleType("dataset.dataloader")
    for _name in ("CustomDataset", "get_lab_bin_funcs"):
        setattr(_stub, _name, None)
    sys.modules["dataset.dataloader"] = _stub

from renmin_more_time import (
    _load_data_common,
    renmin_split_contract,
    _select_fewshot_folds,
    _filter_landmark,
    _filter_min_items,
    _get_lab_bin_funcs_from_split,
    _truncate_quads,
    _delayed_onvent_cohort_and_labels,
    _vent_intervals_sidecar_path,
    _stratification_targets,
    materialize_atomic_quads,
)
from models.count_features import CountFeatureExtractor
from models.logreg_baseline import LogRegBaseline
from models.mlp_baseline import MLPBaseline
from utils.metrics import print_metrics_binary
from utils.utils import init_logging
from dataset.pretrain_mortality import public_mortality_loader_kwargs

MODEL_CLASSES = {
    "logreg": LogRegBaseline,
    "mlp": MLPBaseline,
}


DATASET_LABEL_INDEX = {
    "renmin_mortality_time": 0,
    "renmin_crrt_time": 1,
    "renmin_delayed_weaning_time": 2,
    
    "mimiciii_mortality": 0,
    "mimiciv_mortality": 0,
    "eicu_mortality": 0,
}



PRETRAIN_MORTALITY_DATASETS = frozenset(
    ("mimiciii_mortality", "mimiciv_mortality", "eicu_mortality"))



DATASET_LANDMARK_TASK = {
    "renmin_mortality_time": "mortality",
    "renmin_crrt_time": "crrt",
    "renmin_delayed_weaning_time": "delayed",
}


def _with_delayed_onvent_labels(y, onvent_labels):
    """Retain mortality and CRRT while replacing delayed-liberation labels at the landmark."""
    _stratification_targets(y)
    current = [[yi[0], yi[1], onvent_labels.get(i, 0)]
               for i, yi in enumerate(y)]
    _stratification_targets(current)
    return current


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        choices=list(MODEL_CLASSES))
    parser.add_argument("--dataset", type=str, default="renmin_mortality_time",
                        choices=list(DATASET_LABEL_INDEX))
    parser.add_argument("--data_path", type=str, default="./data/renmin/renmin_v2.4.pkl")
    parser.add_argument("--public_landmark_hours", type=float, default=None,
                        help="Public mortality risk-set/event window in hours; disabled by default")
    parser.add_argument("--public_max_tokens", type=int, default=None,
                        help="Keep the earliest N public mortality events; disabled by default")
    parser.add_argument("--public_exclusion_subject_ids", type=str, default=None,
                        help="Public mortality patient exclusion list; disabled by default")
    parser.add_argument("--public_required_time_origin", type=str, default=None,
                        choices=["icu_admission"],
                        help="Public mortality artifact time-origin gate; disabled by default")
    parser.add_argument("--public_patient_partitions", type=str, default=None,
                        help="Explicit public mortality patient partitions; required for current public tasks")
    parser.add_argument("--renmin_partitions", type=str, default=None,
                        help="Renmin three-outcome patient partitions/80-fold JSON; generate by seed when absent, reject legacy stay folds")
    parser.add_argument("--seed", type=int, default=67736)
    parser.add_argument("--few_shot_ratio", type=float, default=1.0)
    parser.add_argument("--save_dir", type=str, default="./export")
    parser.add_argument("--min_support", type=int, default=10,
                        help="Minimum training-stay support for a feature column")
    parser.add_argument("--landmark_48h", action="store_true",
                        help="Fixed-window landmark cohort: require ICU duration>=48h and no target outcome "
                             "before the landmark; keep input events with t<48h "
                             "(only renmin_mortality_time / renmin_crrt_time; "
                             "equivalent to --landmark_hours 48, using the neural entrypoint definition)")
    parser.add_argument("--landmark_hours", type=float, default=None,
                        help="Landmark hours (currently only 48); enables filtering, "
                             "and takes precedence over --landmark_48h")
    parser.add_argument("--feature_mode", type=str, default="count",
                        choices=["count"],
                        help="Use only counts from training-fitted decile bins")
    parser.add_argument("--min_items", type=int, default=5,
                        help="Drop stays with fewer than N quads (0 disables; use "
                             "5 to match the neural _build_full_split pipeline)")
    parser.add_argument("--max_tokens", type=int, default=1024,
                        help="Count only the first N quads per stay (None disables; "
                             "use 1024 to match neural max_len)")
    parser.add_argument("--delayed_onvent", action="store_true",
                        help="Delayed-liberation onvent cohort: retain stays still on "
                             "invasive ventilation with unresolved outcome at the landmark; label span>=168h. "
                             "Requires --landmark_48h/--landmark_hours and only "
                             "applies to renmin_delayed_weaning_time; disabled by default")
    args = parser.parse_args()
    if args.seed != 67736:
        parser.error("Current experiments require seed 67736")
    if args.dataset.startswith("renmin_"):
        if args.landmark_hours not in (None, 48.0):
            parser.error("Current hospital experiments require the 48-hour landmark")
        args.landmark_hours = 48.0
        if args.dataset == "renmin_delayed_weaning_time":
            args.delayed_onvent = True
    else:
        if args.public_patient_partitions is None:
            parser.error("Public tasks require current explicit --public_patient_partitions")
        if args.few_shot_ratio != 1.0:
            parser.error("Public tasks use all training labels")
        args.public_max_tokens = 1024
        args.public_landmark_hours = None if args.dataset == "eicu_mortality" else 48.0
    if args.public_exclusion_subject_ids is not None or args.public_required_time_origin is not None:
        parser.error("Current public experiments require prepared deduplicated/cleaned inputs and fixed partitions; legacy runtime exclusion/ICU-origin experiments are unsupported")


    win = args.landmark_hours if args.landmark_hours is not None \
        else (48.0 if args.landmark_48h else None)
    if win is not None and win <= 0:
        parser.error("--landmark_hours must be positive (hours)")
    if args.public_landmark_hours is not None and args.public_landmark_hours <= 0:
        parser.error("--public_landmark_hours must be positive (hours)")
    if args.public_max_tokens is not None and args.public_max_tokens <= 0:
        parser.error("--public_max_tokens must be a positive integer")
    if win is not None and args.dataset not in DATASET_LANDMARK_TASK:
        raise Exception("--landmark_48h/--landmark_hours only support renmin_mortality_time / "
                        "renmin_crrt_time / renmin_delayed_weaning_time")
    if args.delayed_onvent and (win is None or args.dataset != "renmin_delayed_weaning_time"):
        parser.error("--delayed_onvent requires --landmark_48h/--landmark_hours "
                     "and applies only to renmin_delayed_weaning_time")

    args.save_dir = os.path.join(args.save_dir, args.dataset, args.model,
                                 str(args.seed))
    os.makedirs(args.save_dir, exist_ok=True)
    logger = logging.getLogger()
    init_logging(logger, args.save_dir)
    logging.info(json.dumps(vars(args), indent=4))

    
    if args.dataset in PRETRAIN_MORTALITY_DATASETS:
        from dataset.pretrain_mortality import load_pretrain_mortality_common
        public_loader_kwargs = public_mortality_loader_kwargs(
            args.dataset, args.public_landmark_hours, args.public_max_tokens,
            args.public_exclusion_subject_ids, args.public_required_time_origin,
            args.public_patient_partitions,
        )
        x, y, names, train_indices, val_indices, test_indices, folds = \
            load_pretrain_mortality_common(
                args.data_path, args.seed, **public_loader_kwargs
            )
    else:
        public_mortality_loader_kwargs(
            args.dataset, args.public_landmark_hours, args.public_max_tokens,
            args.public_exclusion_subject_ids, args.public_required_time_origin,
            args.public_patient_partitions,
        )
        x, y, names, train_indices, val_indices, test_indices, folds = \
            _load_data_common(
                args.data_path, args.seed,
                partitions_path=args.renmin_partitions,
            )
        args.renmin_split_contract = renmin_split_contract(
            y, names, train_indices, val_indices, test_indices, folds,
            args.seed, args.few_shot_ratio, data_path=args.data_path,
            ventilation_path=(_vent_intervals_sidecar_path(args.data_path)
                             if args.dataset == "renmin_delayed_weaning_time" else None))
        with open(os.path.join(args.save_dir, "renmin_split_contract.json"),
                  "w", encoding="utf-8") as handle:
            json.dump(args.renmin_split_contract, handle, ensure_ascii=False, indent=2)
    label_idx = DATASET_LABEL_INDEX[args.dataset]
    if win is not None:
        
        
        if args.delayed_onvent:
            
            
            keep_mask, onvent_labels = _delayed_onvent_cohort_and_labels(
                args.data_path, window_hours=win)
            train_indices = [i for i in train_indices if keep_mask[i]]
            val_indices = [i for i in val_indices if keep_mask[i]]
            test_indices = [i for i in test_indices if keep_mask[i]]
            folds = [[i for i in f if keep_mask[i]] for f in folds]
            y = _with_delayed_onvent_labels(y, onvent_labels)
            logging.info(f"delayed_onvent landmark_{win:g}h: train {len(train_indices)} / "
                         f"val {len(val_indices)} / test {len(test_indices)}")
        else:
            filtered = _filter_landmark(
                args.data_path, DATASET_LANDMARK_TASK[args.dataset],
                [train_indices, val_indices, test_indices] + list(folds),
                window_hours=win)
            train_indices, val_indices, test_indices = filtered[0], filtered[1], filtered[2]
            folds = filtered[3:]
            logging.info(f"landmark_{win:g}h ({DATASET_LANDMARK_TASK[args.dataset]}): "
                         f"train {len(train_indices)} / val {len(val_indices)} / "
                         f"test {len(test_indices)}")
        
        
        x = [_truncate_quads(qs, win) for qs in x]
    if args.dataset not in PRETRAIN_MORTALITY_DATASETS:
        
        
        x = [materialize_atomic_quads(quads) for quads in x]
    selected = _select_fewshot_folds(folds, args.few_shot_ratio)
    logging.info(f"few_shot_ratio={args.few_shot_ratio} -> train stays {len(selected)}"
                 f" / val {len(val_indices)} / test {len(test_indices)}")
    if args.min_items > 0:
        
        selected, val_indices, test_indices = _filter_min_items(
            x, [selected, val_indices, test_indices], args.min_items)
        logging.info(f"min_items={args.min_items} -> train stays {len(selected)}"
                     f" / val {len(val_indices)} / test {len(test_indices)}")

    x_train = [x[i] for i in selected]
    y_train = [y[i][label_idx] for i in selected]
    x_val = [x[i] for i in val_indices]
    y_val = [y[i][label_idx] for i in val_indices]
    x_test = [x[i] for i in test_indices]
    y_test = [y[i][label_idx] for i in test_indices]

    lab_bin_funcs = _get_lab_bin_funcs_from_split(x, train_indices)
    extractor = CountFeatureExtractor(lab_bin_funcs, min_support=args.min_support,
                                      max_tokens=args.max_tokens, include_global=True)
    model = MODEL_CLASSES[args.model](seed=args.seed, min_support=args.min_support,
                                      extractor=extractor)
    logging.info(f"model={args.model} feature_mode={args.feature_mode}: "
                 f"feature space building & training ... "
                 f"(min_support={args.min_support})")
    model.fit(x_train, y_train, x_val, y_val)
    logging.info(f"n_features={len(model.feature_names)}")
    if args.model == "mlp":
        logging.info(f"best_epoch={model.best_epoch_}, "
                     f"epochs_ran={len(model.val_auprc_curve_)}")

    probs = model.predict_proba(x_test)
    print_metrics_binary(y_test, probs, True)
    
    
    from sklearn.metrics import log_loss
    logging.info("Test Loss %.4f" % log_loss(y_test, probs, labels=[0, 1]))

    model.save(args.save_dir)
    logging.info(f"saved to {args.save_dir}")


if __name__ == "__main__":
    main()
