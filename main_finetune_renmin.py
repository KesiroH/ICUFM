import argparse
import hashlib
import json
import os
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import (
    DataLoader,
    DistributedSampler,
    RandomSampler,
    SequentialSampler,
)
from collections import OrderedDict

from dataset.pretrain_mortality import (
    load_pretrain_mortality,
    public_mortality_loader_kwargs,
)

from renmin_more_time import (
    validate_renmin_checkpoint_contract,
    load_renmin_mortality_more as load_renmin_mortality_time,
    load_renmin_crrt_time, load_renmin_delayed_weaning_time,
)
from dataset.tokenizer import Tokenizer
from dataset.dataloader import collate_fn, MergedDataLoaderIterator
from dataset.identifier_tokenizer import (
    IdentifierDownstreamDataset, identifier_downstream_collate,
    inventory_from_datasets, inventory_from_renmin_pickle,
)
from models.ehrfm import BertForClassification, BertConfig
from models.ehrfm_identifier import (
    IdentifierForClassification, freeze_identifier_backbone_for_target,
)
from ehrfm_pretrain.dataset.identifier import DatabaseIdentifierVocab
from models.gru_baseline import GRUForClassification
from models.transformer_baseline import TransformerForClassification
from utils.utils import set_seed, distributed_init, init_logging
from utils.metrics import print_metrics_binary, print_metrics_multilabel, print_metrics_lengthofstay


DEFAULT_DATA_PATH = "./data/renmin/renmin_v2.4.pkl"
PUBLIC_DEFAULT_DATA = {
    "mimiciii": "pretrain_data/mimic3_336h_dedup2594_no_untimed_icd.pkl",
    "mimiciii_mortality": "pretrain_data/mimic3_336h_dedup2594_no_untimed_icd.pkl",
    "mimiciv": "pretrain_data/mimic4_336h_no_untimed_icd.pkl",
    "mimiciv_mortality": "pretrain_data/mimic4_336h_no_untimed_icd.pkl",
    "eicu": "pretrain_data/eicu_48h.pkl",
    "eicu_mortality": "pretrain_data/eicu_48h.pkl",
}


def resolve_public_data_path(dataset, configured_path):
    """Prefer explicit paths; retain the canonical public mapping when --data_path is omitted."""
    if configured_path != DEFAULT_DATA_PATH:
        return configured_path
    return PUBLIC_DEFAULT_DATA.get(dataset, configured_path)


def resolve_vocab_configuration(
    representation, dataset, data_path, configured_path=None
):
    """Resolve vocabularies only for semantic inputs; identifiers do not load Qwen vocabularies."""
    if representation != "semantic":
        return None, None
    if configured_path is not None:
        return configured_path, (
            "pre-existing cached file"
            if os.path.exists(configured_path)
            else "Qwen3-generated (on-the-fly)"
        )
    if "renmin" in dataset:
        local_vocab_dir = "./vocab"
        os.makedirs(local_vocab_dir, exist_ok=True)
        digest = hashlib.sha256()
        with open(data_path, "rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        vocab_name = (
            os.path.splitext(os.path.basename(data_path))[0]
            + "-" + digest.hexdigest() + "-atomic-vocab.bin"
        )
        vocab_path = os.path.join(local_vocab_dir, vocab_name)
        source = ("pre-existing cached file" if os.path.exists(vocab_path)
                  else "Qwen3-generated (on-the-fly)")
        return vocab_path, source
    vocab_path = os.path.join("vocab", f"{dataset}-vocab.bin")
    source = ("pre-existing cached file" if os.path.exists(vocab_path)
              else "none (will fail)")
    return vocab_path, source


def validate_initial_checkpoint_contract(checkpoint, expected):
    """Validate hospital classification inputs while allowing pretraining backbones."""
    if expected is None:
        return
    saved_args = checkpoint.get("args") or {}
    if not isinstance(saved_args, dict):
        saved_args = vars(saved_args) if hasattr(saved_args, "__dict__") else {}
    keys = (str(name).removeprefix("module.") for name in checkpoint.get("model", {}))
    classification_source = any(
        name.startswith(("classification_head.", "classifier.")) for name in keys)
    if ("renmin_split_contract" in checkpoint or classification_source
            or str(saved_args.get("dataset", "")).startswith("renmin")):
        validate_renmin_checkpoint_contract(checkpoint, expected)


def write_prediction_artifact(
    output_path, logits, labels, dataset, args, checkpoint_path
):
    """Export aligned anonymous test predictions and patient-cluster bootstrap metadata."""
    output_path = Path(output_path)
    sample_ids = np.asarray(
        getattr(dataset, "sample_ids", []), dtype=np.int64
    )
    cluster_ids = np.asarray(
        getattr(dataset, "cluster_ids", []), dtype=np.int64
    )
    labels_np = labels.detach().cpu().numpy().astype(np.int64)
    scores = torch.softmax(logits.detach().cpu(), dim=1)[:, 1].numpy()
    if len(sample_ids) != len(labels_np) or len(cluster_ids) != len(labels_np):
        raise ValueError(
            f"Prediction count differs from anonymous metadata: predictions={len(labels_np)} "
            f"sample_ids={len(sample_ids)} cluster_ids={len(cluster_ids)}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        scores=scores,
        labels=labels_np,
        sample_ids=sample_ids,
        cluster_ids=cluster_ids,
    )
    metadata = {
        "dataset": args.dataset,
        "seed": int(args.seed),
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "n_samples": int(len(labels_np)),
        "n_clusters": int(len(np.unique(cluster_ids))),
    }
    if getattr(args, "renmin_split_contract", None) is not None:
        metadata["renmin_split_contract"] = args.renmin_split_contract
    output_path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def test(args, checkpoint_path, test_dataloader):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    validate_renmin_checkpoint_contract(
        checkpoint, getattr(args, "renmin_split_contract", None))
    save_epoch = checkpoint["epoch"]
    log(logger, "last saved model is in epoch {}".format(save_epoch))
    new_state_dict = OrderedDict()
    has_module_prefix = any(k.startswith("module.") for k in checkpoint["model"])
    for k, v in checkpoint["model"].items():
        name = k[7:] if has_module_prefix else k
        new_state_dict[name] = v
    
    
    
    target = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    target.load_state_dict(new_state_dict, strict=False)
    
    
    model.eval()
    if args.inference_benchmark_output is not None:
        benchmark_inference(args, model, test_dataloader)
    test_loss = 0
    preds_all = []
    labels_all = []
    permutation_changes = []
    permutation_cosines = []
    permutation_rng = None
    if args.permutation_output is not None:
        from utils.permutation import (
            permute_within_timestamps, summarize_permutation_results,
        )
        permutation_rng = np.random.default_rng(args.permutation_seed)
    with torch.no_grad():
        for batch in test_dataloader:
            for key in batch:
                batch[key] = batch[key].cuda()
            if permutation_rng is not None:
                preds, pooled = model(**batch, return_hiddens=True)
                base_probabilities = torch.softmax(preds, dim=1)[:, 1]
                for _ in range(args.permutation_repetitions):
                    permuted = permute_within_timestamps(batch, permutation_rng)
                    changed, changed_pooled = model(
                        **permuted, return_hiddens=True
                    )
                    permutation_changes.extend((
                        torch.softmax(changed, dim=1)[:, 1] - base_probabilities
                    ).abs().cpu().tolist())
                    permutation_cosines.extend(
                        torch.nn.functional.cosine_similarity(
                            pooled, changed_pooled, dim=1
                        ).cpu().tolist()
                    )
            else:
                preds = model(**batch)
            loss = criterion(preds, batch["labels"])
            if args.distributed:
                dist.all_reduce(loss, op=dist.ReduceOp.SUM)
                test_loss += loss.item() * batch["time"].shape[0] / args.world_size
                gathered_preds = (
                    [torch.zeros_like(preds) for _ in range(args.world_size)]
                    if args.rank == 0
                    else None
                )
                dist.gather(preds, gathered_preds, dst=0)
                gathered_labels = (
                    [torch.zeros_like(batch["labels"]) for _ in range(args.world_size)]
                    if args.rank == 0
                    else None
                )
                dist.gather(batch["labels"], gathered_labels, dst=0)
                if args.rank == 0:
                    preds_all.append(torch.cat(gathered_preds).cpu())
                    labels_all.append(torch.cat(gathered_labels).cpu())
            else:
                test_loss += loss.item() * batch["time"].shape[0]
                preds_all.append(preds.cpu())
                labels_all.append(batch["labels"].cpu())
    if args.rank == 0:
        labels = torch.cat(labels_all)
        logits = torch.cat(preds_all)
        print_metrics(labels, logits, True)
        if args.prediction_output is not None:
            write_prediction_artifact(
                args.prediction_output,
                logits,
                labels,
                test_dataloader.dataset,
                args,
                checkpoint_path,
            )
        if args.permutation_output is not None:
            summary = summarize_permutation_results(
                permutation_changes, permutation_cosines
            )
            summary.update({
                "dataset": args.dataset,
                "test_stays": int(len(labels)),
                "repetitions_per_stay": int(args.permutation_repetitions),
                "seed": int(args.permutation_seed),
            })
            output_path = Path(args.permutation_output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    log(logger, "Test Loss %.4f" % (test_loss / len(test_dataset)))


def benchmark_inference(args, benchmark_model, dataloader):
    """Benchmark inference on the loaded best-validation model."""
    benchmark_model.eval()
    if (not torch.cuda.is_available()
            or "RTX 4090" not in torch.cuda.get_device_name(0)):
        raise RuntimeError("Inference benchmark requires one RTX 4090")
    iterator = iter(dataloader)
    with torch.no_grad():
        for _ in range(args.benchmark_warmup_batches):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(dataloader)
                batch = next(iterator)
            batch = {key: value.cuda() for key, value in batch.items()}
            benchmark_model(**batch)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    traversals = []
    total_samples = 0
    with torch.no_grad():
        for _ in range(args.benchmark_repeats):
            started = time.perf_counter()
            samples = 0
            for batch in dataloader:
                batch = {key: value.cuda() for key, value in batch.items()}
                benchmark_model(**batch)
                samples += int(batch["time"].shape[0])
            torch.cuda.synchronize()
            traversals.append(time.perf_counter() - started)
            total_samples = samples
    latencies = [seconds / total_samples for seconds in traversals]
    throughputs = [total_samples / seconds for seconds in traversals]

    def summary(values):
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        return {"median": float(median), "q1": float(q1), "q3": float(q3)}

    payload = {
        "dataset": args.dataset, "batch_size": args.batch_size,
        "warmup_batches": args.benchmark_warmup_batches,
        "repeats": args.benchmark_repeats, "test_stays": total_samples,
        "latency_seconds_per_stay": summary(latencies),
        "throughput_stays_per_second": summary(throughputs),
        "traversal_seconds": traversals,
        "gpu": torch.cuda.get_device_name(0),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30,
    }
    path = Path(args.inference_benchmark_output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def log(logger, msg):
    if logger is not None:
        logger.info(msg)


def build_param_groups(named_params, weight_decay):
    """Exempt bias, LayerNorm, one-dimensional parameters, and embedding tables from decay.

Filter by requires_grad so the same helper supports frozen and unfrozen phases."""
    decay, no_decay = [], []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "embed" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default="renmin_mortality_time",
        choices=['mimiciii_mortality', 'mimiciv_mortality', 'eicu_mortality', 'renmin_mortality_time', 'renmin_crrt_time', 'renmin_delayed_weaning_time'],
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--train", type=str, default=None,
                           help="Training: full path to the pretrained checkpoint; "
                                "legacy default export/all/{model}/{seed}/checkpoint-mse.pth")
    mode_group.add_argument("--only_test", type=str, default=None,
                           help="Test-only: full checkpoint path; skip training")
    parser.add_argument("--log_dir", type=str, default=None,
                       help="Log directory for only_test; "
                            "defaults to the checkpoint directory")
    parser.add_argument(
        "--prediction_output",
        type=str,
        default=None,
        help="Single-process only_test: export anonymous test predictions as NPZ and JSON",
    )
    parser.add_argument("--permutation_output", type=str, default=None)
    parser.add_argument("--permutation_repetitions", type=int, default=10)
    parser.add_argument("--permutation_seed", type=int, default=3407)
    parser.add_argument("--resource_benchmark_output", type=str, default=None)
    parser.add_argument("--inference_benchmark_output", type=str, default=None)
    parser.add_argument("--benchmark_warmup_batches", type=int, default=100)
    parser.add_argument("--benchmark_repeats", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--freeze_epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=67736)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--attn_dropout", type=float, default=0.0,
                        help="Attention dropout (default 0.0 retains the original behavior)")
    parser.add_argument("--embed_size", type=int, default=1024)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=12)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--few_shot_ratio", type=float, default=1.0)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--model", type=str, default="ehrfm",
                        choices=["ehrfm", "gru", "transformer"],
    )
    parser.add_argument("--representation", choices=("semantic", "identifier"),
                        default="semantic")
    parser.add_argument("--identifier_namespace", type=str, default=None)
    parser.add_argument("--gru_layers", type=int, default=2,
                        help="GRU layer count (only for --model gru)")
    parser.add_argument("--save_model", type=bool, default=True)
    parser.add_argument("--save_dir", type=str, default="./export")
    parser.add_argument("--local-rank", type=int, default=0)
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--public_landmark_hours", type=float, default=None,
                        help="Public mortality risk-set/event window in hours; disabled by default")
    parser.add_argument("--public_max_tokens", type=int, default=None,
                        help="Keep the earliest N events by time in the public mortality loader; disabled by default")
    parser.add_argument("--public_exclusion_subject_ids", type=str, default=None,
                        help="Public mortality exclusion list, one subject ID per line; disabled by default")
    parser.add_argument("--public_required_time_origin", type=str, default=None,
                        choices=["icu_admission"],
                        help="Public mortality artifact time-origin gate; disabled by default")
    parser.add_argument("--public_patient_partitions", type=str, default=None,
                        help="Explicit public mortality patient partitions; required for current public tasks")
    parser.add_argument("--renmin_partitions", type=str, default=None,
                        help="Renmin three-outcome patient partitions/80-fold JSON; generate by seed when absent, reject legacy stay folds")
    parser.add_argument("--vocab_path", type=str, default=None,
                        help="Explicit Qwen semantic cache path; otherwise retain the dataset default")

    
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw"],
                        help="Optimizer; adamw applies --weight_decay")
    parser.add_argument("--weight_decay", type=float, default=0.0,
                        help="Weight decay on 2D weights, excluding bias/LayerNorm/embeddings")
    parser.add_argument("--grad_clip", type=float, default=0.0,
                        help="Maximum gradient norm; <=0 disables clipping")
    parser.add_argument("--label_smoothing", type=float, default=0.0,
                        help="CrossEntropyLoss label smoothing")
    parser.add_argument("--early_stop_patience", type=int, default=0,
                        help="Unfrozen-phase early-stop patience in validation epochs; 0 disables")
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0,
                        help="Minimum validation improvement for early stopping")
    parser.add_argument("--landmark_48h", action="store_true",
                        help="Fixed-window landmark cohort: require ICU duration>=48h and no target outcome "
                             "before the landmark; keep input events with t<48h "
                             "(only renmin_mortality_time / renmin_crrt_time / "
                             "renmin_delayed_weaning_time; equivalent to --landmark_hours 48; "
                             "current hospital tasks require 48h)")
    parser.add_argument("--landmark_hours", type=float, default=None,
                        help="Landmark hours (currently only 48); enables "
                             "cohort filtering and event truncation to t<window without modifying PKLs; "
                             "takes precedence over --landmark_48h; only renmin_mortality_time / "
                             "renmin_crrt_time / renmin_delayed_weaning_time are supported")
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

    benchmark_started = time.perf_counter()
    for name in ("permutation_repetitions", "benchmark_warmup_batches",
                 "benchmark_repeats"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be a positive integer")

    
    if args.train is None and args.only_test is None:
        args.train = f"export/all/{args.model}/{args.seed}/checkpoint-mse.pth"

    if args.landmark_hours is not None and args.landmark_hours <= 0:
        parser.error("--landmark_hours must be positive (hours)")
    if args.public_landmark_hours is not None and args.public_landmark_hours <= 0:
        parser.error("--public_landmark_hours must be positive (hours)")
    if args.public_max_tokens is not None and args.public_max_tokens <= 0:
        parser.error("--public_max_tokens must be a positive integer")

    
    if args.model in ("gru", "transformer") and args.train is not None:
        print(f"Warning: --model {args.model} is trained from scratch; ignoring --train {args.train}")
        args.train = None

    
    if args.train is not None:
        if args.log_dir is not None:
            print("Warning: --log_dir is only used in --only_test mode, ignoring.")
            args.log_dir = None

    
    if args.only_test is not None:
        if args.log_dir is None:
            args.log_dir = os.path.dirname(args.only_test)

    set_seed(args.seed)
    distributed_init(args)
    if args.resource_benchmark_output is not None and args.distributed:
        parser.error("Resource benchmark supports only a single process")
    if args.prediction_output is not None:
        if args.only_test is None:
            parser.error("--prediction_output requires --only_test")
        if args.distributed:
            parser.error("--prediction_output supports only single-process testing")
    args.save_dir = os.path.join(args.save_dir, args.dataset, args.model, str(args.seed))

    
    if args.only_test is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_filename = f"{args.dataset}_onlytest.log"
        if args.rank == 0:
            logger = logging.getLogger()
            init_logging(logger, args.log_dir, log_filename=log_filename)
        else:
            logger = None
    else:
        if args.rank == 0 and args.save_model and not os.path.exists(args.save_dir):
            os.makedirs(args.save_dir, exist_ok=True)
        if args.rank == 0:
            logger = logging.getLogger()
            init_logging(logger, args.save_dir if args.save_model else None)
        else:
            logger = None

    args.epochs = min(int(args.epochs / args.few_shot_ratio), args.epochs * 3)
    args.freeze_epochs = min(int(args.freeze_epochs / args.few_shot_ratio), args.freeze_epochs * 3)
    log(logger, json.dumps(vars(args), indent=4))
    
    public_loader_kwargs = public_mortality_loader_kwargs(
        args.dataset, args.public_landmark_hours, args.public_max_tokens,
        args.public_exclusion_subject_ids, args.public_required_time_origin,
        args.public_patient_partitions,
    )
    public_data_path = resolve_public_data_path(args.dataset, args.data_path)
    if args.landmark_48h and args.dataset not in (
            "renmin_mortality_time", "renmin_crrt_time", "renmin_delayed_weaning_time"):
        raise Exception("--landmark_48h only supports renmin_mortality_time / "
                        "renmin_crrt_time / renmin_delayed_weaning_time")
    if args.dataset in ("mimiciii_mortality", "mimiciv_mortality", "eicu_mortality"):
        if args.public_patient_partitions is None:
            parser.error("Public tasks require current explicit --public_patient_partitions")
        if args.few_shot_ratio != 1.0:
            parser.error("Public tasks use all labels; patient-level label budgets apply only to the three hospital tasks")
        train_dataset, val_dataset, test_dataset, vocab = load_pretrain_mortality(
            public_data_path, few_shot_ratio=args.few_shot_ratio,
            seed=args.seed, **public_loader_kwargs)
    else:
        loaders = {
            "renmin_mortality_time": load_renmin_mortality_time,
            "renmin_crrt_time": load_renmin_crrt_time,
            "renmin_delayed_weaning_time": load_renmin_delayed_weaning_time,
        }
        options = dict(data_path=args.data_path, few_shot_ratio=args.few_shot_ratio,
                       seed=args.seed, landmark_48h=args.landmark_48h,
                       landmark_hours=args.landmark_hours,
                       partitions_path=args.renmin_partitions)
        if args.dataset == "renmin_delayed_weaning_time":
            options["delayed_onvent"] = args.delayed_onvent
        train_dataset, val_dataset, test_dataset, vocab = loaders[args.dataset](**options)
    args.num_class = 2
    log(logger, "Dataset Loaded.")
    args.renmin_split_contract = getattr(test_dataset, "renmin_split_contract", None)

    identifier_vocab = None
    target_identifier_start = None
    if args.representation == "identifier":
        source_checkpoint = args.only_test or args.train
        checkpoint_metadata = torch.load(
            source_checkpoint, map_location="cpu", weights_only=False
        )
        payload = checkpoint_metadata.get("identifier_vocab")
        if payload is None:
            raise ValueError("Identifier checkpoint lacks vocabulary metadata")
        identifier_vocab = DatabaseIdentifierVocab.from_dict(payload)
        namespace = args.identifier_namespace or (
            "renmin" if "renmin" in args.dataset else {
                "mimiciii_mortality": "mimiciii",
                "mimiciv_mortality": "mimiciv",
                "eicu_mortality": "eicu",
            }[args.dataset]
        )
        if namespace not in identifier_vocab.databases:
            target_identifier_start = identifier_vocab.size
            if namespace == "renmin":
                labs, concepts = inventory_from_renmin_pickle(args.data_path)
            else:
                labs, concepts = inventory_from_datasets(
                    train_dataset, val_dataset, test_dataset
                )
            identifier_vocab = identifier_vocab.with_namespace(
                namespace, labs, concepts
            )
        else:
            labs, concepts = inventory_from_datasets(
                train_dataset, val_dataset, test_dataset
            )
            original_size = identifier_vocab.size
            identifier_vocab = identifier_vocab.extended_namespace(
                namespace, labs, concepts
            )
            if identifier_vocab.size > original_size:
                target_identifier_start = original_size
        train_dataset = IdentifierDownstreamDataset(
            train_dataset, identifier_vocab, namespace, args.max_len
        )
        val_dataset = IdentifierDownstreamDataset(
            val_dataset, identifier_vocab, namespace, args.max_len
        )
        test_dataset = IdentifierDownstreamDataset(
            test_dataset, identifier_vocab, namespace, args.max_len
        )
        use_collate_fn = identifier_downstream_collate
        del checkpoint_metadata
    else:
        vocab_path, vocab_source = resolve_vocab_configuration(
            args.representation, args.dataset, args.data_path, args.vocab_path
        )
        log(logger, f"Vocab path: {vocab_path}  |  Source: {vocab_source}")
        tokenizer = Tokenizer(vocab=vocab, vocab_path=vocab_path)
        train_dataset.prepare(tokenizer, max_length=args.max_len)
        val_dataset.prepare(tokenizer, max_length=args.max_len)
        test_dataset.prepare(tokenizer, max_length=args.max_len)
        use_collate_fn = collate_fn
    if args.distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=args.world_size,
            rank=args.rank,
            shuffle=True,
            drop_last=True,
            seed=args.seed,
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=args.world_size,
            rank=args.rank,
            shuffle=False,
            drop_last=False,
        )
        test_sampler = DistributedSampler(
            test_dataset,
            num_replicas=args.world_size,
            rank=args.rank,
            shuffle=False,
            drop_last=False,
        )
    else:
        train_sampler = RandomSampler(train_dataset)
        val_sampler = SequentialSampler(val_dataset)
        test_sampler = SequentialSampler(test_dataset)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        collate_fn=use_collate_fn,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        sampler=val_sampler,
        collate_fn=use_collate_fn,
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        sampler=test_sampler,
        collate_fn=use_collate_fn,
    )

    if args.representation == "identifier":
        model = IdentifierForClassification(BertConfig(
            embed_size=args.d_model,
            hidden_size=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            max_len=args.max_len,
            dropout=args.dropout,
            attn_dropout=args.attn_dropout,
            use_time=True,
        ), identifier_vocab.size, output_dim=args.num_class).cuda()
    elif args.model.split("_")[0] == "ehrfm":
        model = BertForClassification(BertConfig(
            embed_size=args.embed_size,
            hidden_size=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            max_len=args.max_len,
            dropout=args.dropout,
            attn_dropout=args.attn_dropout,
            use_time=True,
        ), output_dim=args.num_class).cuda()

    elif args.model == "transformer":
        
        model = TransformerForClassification(BertConfig(
            embed_size=args.embed_size,
            hidden_size=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            max_len=args.max_len,
            dropout=args.dropout,
            attn_dropout=args.attn_dropout,
            use_time=True,
        ), output_dim=args.num_class).cuda()

    elif args.model == "gru":
        
        model = GRUForClassification(BertConfig(
            embed_size=args.embed_size,
            hidden_size=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            max_len=args.max_len,
            dropout=args.dropout,
            attn_dropout=args.attn_dropout,
            use_time=True,
        ), num_layers=args.gru_layers, output_dim=args.num_class).cuda()

    
    if args.only_test is not None:
        checkpoint_path = args.only_test
    else:
        checkpoint_path = args.train

    
    if args.train is not None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        validate_initial_checkpoint_contract(
            checkpoint, getattr(args, "renmin_split_contract", None))
        new_state_dict = OrderedDict()
        has_module_prefix = any(k.startswith("module.") for k in checkpoint["model"])
        for k, v in checkpoint["model"].items():
            name = k[7:] if has_module_prefix else k
            new_state_dict[name] = v
        save_epoch = checkpoint["epoch"] if "epoch" in checkpoint else 0
        if args.representation == "identifier":
            remapped = OrderedDict(
                (name, value) for name, value in new_state_dict.items()
                if name.startswith("bert.embed.")
                or name.startswith("bert.layers.")
            )
            existing = model.state_dict()
            for name, value in remapped.items():
                if (name == "bert.embed.identifier_embedding.weight"
                        and value.shape[0] < existing[name].shape[0]):
                    existing[name][:value.shape[0]].copy_(value)
                elif name in existing and existing[name].shape == value.shape:
                    existing[name].copy_(value)
            model.load_state_dict(existing)
        else:
            model.load_state_dict(new_state_dict, strict=False)
        del checkpoint, new_state_dict
        torch.cuda.empty_cache()
        log(logger, f"Loaded checkpoint from: {checkpoint_path}")
        log(logger, "last saved model is in epoch {}".format(save_epoch))
        if hasattr(model.bert.embed, "mask_embedding"):
            model.bert.embed.mask_embedding.requires_grad = False

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.gpu],
            output_device=args.gpu,
            find_unused_parameters=True,
        )

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    if 'phenotyping' in args.dataset:
        criterion = torch.nn.BCEWithLogitsLoss()
        print_metrics = print_metrics_multilabel
        save_metric = 'auroc'
    elif 'lengthofstay' in args.dataset:
        print_metrics = print_metrics_lengthofstay
        save_metric = 'auroc'
    else:
        print_metrics = print_metrics_binary
        save_metric = 'auprc'
        # save_metric = 'auroc'

    # if args.distributed:
    #     model.load_state_dict(checkpoint["model"], strict=False)
    # else:
    #     new_state_dict = OrderedDict()
    #     for k, v in checkpoint["model"].items():
    #         name = k[7:] if k.startswith("module.") else k  # Remove 'module.' prefix
    #         new_state_dict[name] = v
    #     model.load_state_dict(new_state_dict, strict=False)

    
    
    raw_model = model.module if args.distributed else model
    freeze_backbone = args.train is not None and hasattr(raw_model, "bert")
    target_row_hook = None
    if freeze_backbone:
        if args.distributed:
            dist.barrier()
        if args.representation == "identifier" and target_identifier_start is not None:
            target_row_hook = freeze_identifier_backbone_for_target(
                raw_model, target_identifier_start
            )
        else:
            for param in raw_model.bert.parameters():
                param.requires_grad = False
        raw_model.bert.embed.mask_embedding.requires_grad = False
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(logger, f"Model params: total={n_params / 1e6:.2f}M, trainable={n_trainable / 1e6:.2f}M")
    opt_cls = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    optimizer = opt_cls(build_param_groups(model.named_parameters(), args.weight_decay), lr=args.lr)

    if args.only_test is not None:
        log(logger, "=== ONLY TEST MODE: skipping training ===")
        log(logger, f"Loading checkpoint from: {args.only_test}")
        test(args, args.only_test, test_dataloader)
    else:
        best_auc = 0
        best_prc = 0
        best_mse = 100
        best_metric_es = 0
        epochs_no_improve = 0
        for i in range(1, args.epochs + 1):
            if freeze_backbone and i == args.freeze_epochs + 1:
                if target_row_hook is not None:
                    target_row_hook.remove()
                    target_row_hook = None
                if args.distributed:
                    dist.barrier()
                    for param in model.module.parameters():
                        param.requires_grad = True
                    model.module.bert.embed.mask_embedding.requires_grad = False
                else:
                    for param in model.parameters():
                        param.requires_grad = True
                    model.bert.embed.mask_embedding.requires_grad = False
                optimizer = opt_cls(build_param_groups(model.named_parameters(), args.weight_decay), lr=args.lr * 0.1)
                if args.distributed:
                    dist.barrier()
                
                best_metric_es = best_prc
                epochs_no_improve = 0
            train_loss = 0
            val_loss = 0
            model.train()
            for step, batch in enumerate(train_dataloader, 1):
                for key in batch:
                    batch[key] = batch[key].cuda()
                preds = model(**batch)
                loss = criterion(preds, batch["labels"])
                optimizer.zero_grad()
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                if args.distributed:
                    dist.all_reduce(loss, op=dist.ReduceOp.SUM)
                    train_loss += loss.item() * batch["time"].shape[0] / args.world_size
                else:
                    train_loss += loss.item() * batch["time"].shape[0]

            model.eval()
            preds_all = []
            labels_all = []
            with torch.no_grad():
                for batch in val_dataloader:
                    for key in batch:
                        batch[key] = batch[key].cuda()
                    preds = model(**batch)
                    loss = criterion(preds, batch["labels"])
                    if args.distributed:
                        dist.all_reduce(loss, op=dist.ReduceOp.SUM)
                        val_loss += loss.item() * batch["time"].shape[0] / args.world_size
                        gathered_preds = (
                            [torch.zeros_like(preds) for _ in range(args.world_size)]
                            if args.rank == 0
                            else None
                        )
                        dist.gather(preds, gathered_preds, dst=0)
                        gathered_labels = (
                            [
                                torch.zeros_like(batch["labels"])
                                for _ in range(args.world_size)
                            ]
                            if args.rank == 0
                            else None
                        )
                        dist.gather(batch["labels"], gathered_labels, dst=0)
                        if args.rank == 0:
                            preds_all.append(torch.cat(gathered_preds).cpu())
                            labels_all.append(torch.cat(gathered_labels).cpu())
                    else:
                        val_loss += loss.item() * batch["time"].shape[0]
                        preds_all.append(preds.cpu())
                        labels_all.append(batch["labels"].cpu())
            if args.rank == 0:
                metrics = print_metrics(torch.cat(labels_all), torch.cat(preds_all), True)
            log(
                logger,
                "Epoch %d: Train Loss %.4f, Valid Loss %.4f"
                % (i, train_loss / len(train_dataset), val_loss / len(val_dataset)),
        )
            if save_metric != "mse":
                if args.rank == 0:
                    if metrics[save_metric] > best_prc:
                        best_prc = metrics[save_metric]
                        state = {
                            "model": model.state_dict(),
                            "epoch": i,
                        }
                        if args.renmin_split_contract is not None:
                            state["renmin_split_contract"] = args.renmin_split_contract
                        if identifier_vocab is not None:
                            state["identifier_vocab"] = identifier_vocab.to_dict()
                        log(
                            logger,
                            f"----- Save best model - {save_metric}: %.4f -----"
                            % metrics[save_metric],
                        )
                        torch.save(state, os.path.join(args.save_dir, "checkpoint-prc.pth"))
            else:
                if args.rank == 0:
                    if metrics[save_metric] < best_mse:
                        best_mse = metrics[save_metric]
                        state = {
                            "model": model.state_dict(),
                            "epoch": i,
                        }
                        if args.renmin_split_contract is not None:
                            state["renmin_split_contract"] = args.renmin_split_contract
                        log(
                            logger,
                            f"----- Save best model - {save_metric}: %.4f -----"
                            % metrics[save_metric],
                        )
                        torch.save(state, os.path.join(args.save_dir, "checkpoint-prc.pth"))

            
            stop_flag = torch.zeros(1, device="cuda")
            if args.early_stop_patience > 0 and i > args.freeze_epochs and save_metric != "mse":
                if args.rank == 0:
                    if metrics[save_metric] > best_metric_es + args.early_stop_min_delta:
                        best_metric_es = metrics[save_metric]
                        epochs_no_improve = 0
                    else:
                        epochs_no_improve += 1
                    if epochs_no_improve >= args.early_stop_patience:
                        stop_flag[0] = 1.0
                if args.distributed:
                    dist.broadcast(stop_flag, src=0)
                if stop_flag.item() == 1.0:
                    log(logger, f"----- Early stop at epoch {i} (no improve {epochs_no_improve}) -----")
                    break

        if args.distributed:
            dist.barrier()

    if args.only_test is not None:
        pass
    else:
        if args.distributed:
            dist.barrier()
        
        if args.rank == 0:
            last_state = {
                "model": model.state_dict(),
                "epoch": args.epochs,
            }
            if args.renmin_split_contract is not None:
                last_state["renmin_split_contract"] = args.renmin_split_contract
            if identifier_vocab is not None:
                last_state["identifier_vocab"] = identifier_vocab.to_dict()
            torch.save(last_state, os.path.join(args.save_dir, "checkpoint-last.pth"))
            log(logger, f"----- Save last model (epoch {args.epochs}) -----")
        prc_ckpt = os.path.join(args.save_dir, "checkpoint-prc.pth")
        if os.path.exists(prc_ckpt):
            test(args, prc_ckpt, test_dataloader)
        else:
            log(logger, f"Warning: {prc_ckpt} not found, skipping test inference.")

    if args.resource_benchmark_output is not None and args.rank == 0:
        torch.cuda.synchronize()
        payload = {
            "dataset": args.dataset,
            "elapsed_seconds": time.perf_counter() - benchmark_started,
            "gpu": torch.cuda.get_device_name(0),
            "batch_size": args.batch_size,
            "epochs_requested": args.epochs,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30,
        }
        path = Path(args.resource_benchmark_output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
