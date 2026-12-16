"""
ICUFM Pretraining with Cosine Distance Categorical MLM.

Usage:
  # Single dataset
  python main_pretrain.py --dataset mimiciv_mortality --cat_mask_ratio 0.25

  # All datasets joint pretraining
  python main_pretrain.py --dataset all --cat_mask_ratio 0.25

  # MIMIC-III + MIMIC-IV joint pretraining (no eICU)
  python main_pretrain.py --dataset mimiciii_mimiciv --cat_mask_ratio 0.25

  # Multi-GPU
  torchrun --nproc_per_node=2 main_pretrain.py --dataset all --cat_mask_ratio 0.25
"""

import argparse
import json
import os
import logging
import random
from collections import OrderedDict

import numpy as np
import torch
import torch.distributed as dist
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler, SequentialSampler
from functools import partial

from dataset.tokenizer import Tokenizer
from dataset.dataloader import (
    collate_fn, MergedDataLoaderIterator, load_split_cache,
    ReferenceTruncatedDistributedSampler,
)
from dataset.identifier import (
    DatabaseIdentifierVocab, IdentifierDatasetView, identifier_collate_fn,
)
from models.ehrfm import BertForPretraining, BertConfig
from models.ehrfm_identifier import IdentifierForPretraining
from utils.utils import set_seed, distributed_init, init_logging


def _get_lr_lambda(step, *, num_warmup, num_total):
    if step < num_warmup:
        return float(step) / float(max(1, num_warmup))
    return max(0.0, float(num_total - step) / float(max(1, num_total - num_warmup)))


def log(logger, msg):
    if logger is not None:
        logger.info(msg)


def _model_state_for_load(model, state_dict):
    """Normalize checkpoint state keys for the current DDP wrapping."""
    target_has_module = isinstance(
        model, torch.nn.parallel.DistributedDataParallel
    )
    source_has_module = any(key.startswith("module.") for key in state_dict)
    if target_has_module == source_has_module:
        return state_dict
    if source_has_module:
        return OrderedDict(
            (key[7:] if key.startswith("module.") else key, value)
            for key, value in state_dict.items()
        )
    return OrderedDict((f"module.{key}", value) for key, value in state_dict.items())


def _local_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.random.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(),
    }


def _restore_local_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state(state["torch_cuda"])


def _gather_rank_states(args, local_state):
    if not args.distributed:
        return [local_state]
    gathered = [None for _ in range(args.world_size)]
    dist.all_gather_object(gathered, local_state)
    return gathered


LOADERS = {
    "mimiciii_mortality": "mimiciii",
    "mimiciv_mortality": "mimiciv",
    "eicu_mortality": "eicu",
}
JOINT_PRETRAIN_LOADERS = {
    "all": ["mimiciii", "mimiciv", "eicu"],
    "mimiciii_mimiciv": ["mimiciii", "mimiciv"],
}

def _call_pretrain_loader(database, args):
    """Read only verified compact caches bound to the current seed-67736 partitions."""
    import hashlib
    from pathlib import Path
    cache = getattr(args, "cache_" + database)
    if cache is None:
        raise ValueError(f"Current explicit patient-partition cache is required via --cache_{database}")
    path = Path(cache)
    metadata = json.loads(path.with_suffix(".json").read_text())
    if metadata.get("seed") != 67736 or metadata.get("database") != database:
        raise ValueError("Cache is not bound to the current seed-67736 patient partitions")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if metadata.get("cache_sha256") != digest.hexdigest():
        raise ValueError("Cache SHA-256 differs from its provenance record")
    train, validation, test = load_split_cache(path)
    return train, validation, test, []


def main():
    parser = argparse.ArgumentParser(description="ICUFM Pretraining")
    parser.add_argument("--dataset", type=str, default="all",
                        choices=list(LOADERS.keys()) + list(JOINT_PRETRAIN_LOADERS.keys()))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=67736)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--embed_size", type=int, default=1024)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=12)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--augment_ratio", type=float, default=0.25)
    parser.add_argument("--cat_mask_ratio", type=float, default=0.25)
    parser.add_argument("--cat_loss_weight", type=float, default=0.25)
    parser.add_argument("--block_mask_ratio", type=float, default=0.25,
                        help="Whole-timestamp block masking ratio; >0 replaces independent value/cat masking")
    parser.add_argument("--window", type=int, default=336,
                        help="Hours of events kept per stay when building samples")
    parser.add_argument("--cache_mimiciii", type=str, default=None)
    parser.add_argument("--cache_mimiciv", type=str, default=None)
    parser.add_argument("--cache_eicu", type=str, default=None)
    parser.add_argument("--early_stop_patience", type=int, default=0,
                        help="Stop training if val loss does not improve for N epochs (0 = disabled)")
    parser.add_argument("--representation", choices=("semantic", "identifier"),
                        default="semantic")
    parser.add_argument("--mask_strategy",
                        choices=("grouped", "eventwise_matched"),
                        default="grouped")
    parser.add_argument("--reference_world_size", type=int, default=4,
                        help="Reference world size for sampler truncation and preserved data exposure")
    parser.add_argument("--vocab_path", type=str, default=None,
                        help="Explicit semantic cache path; defaults to vocab/<dataset>-v3-vocab.bin")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint-last.pth at a complete epoch boundary")
    parser.add_argument("--save_dir", type=str, default="./export/")
    parser.add_argument("--local-rank", type=int, default=0)
    args = parser.parse_args()
    if args.seed != 67736:
        parser.error("Current pretraining requires seed 67736")
    if args.block_mask_ratio != 0.25:
        parser.error("Current grouped/matched-eventwise target ratio is fixed at 0.25")

    set_seed(args.seed)
    distributed_init(args)

    args.save_dir = os.path.join(args.save_dir, args.dataset, str(args.seed))
    if args.rank == 0 and not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    logger = None
    if args.rank == 0:
        logger = logging.getLogger()
        init_logging(logger, args.save_dir)
    log(logger, json.dumps(vars(args), indent=2))

    # ---- Load datasets ----
    def _load_one(load_fn):
        """Rank-serialized loader call: ranks load one at a time to cap the host
        RAM peak (the 336h pkls materialize as tens of GB of Python objects)."""
        if not args.distributed:
            return _call_pretrain_loader(load_fn, args)
        out = None
        for r in range(args.world_size):
            if args.rank == r:
                out = _call_pretrain_loader(load_fn, args)
            dist.barrier()
        return out

    if args.dataset in JOINT_PRETRAIN_LOADERS:
        train_datasets, val_datasets, test_datasets, vocabs = [], [], [], []
        for load_fn in JOINT_PRETRAIN_LOADERS[args.dataset]:
            tr, va, te, voc = _load_one(load_fn)
            train_datasets.append(tr)
            val_datasets.append(va)
            test_datasets.append(te)
            vocabs += voc
        vocab = list(set(vocabs))
    else:
        load_fn = LOADERS[args.dataset]
        train_dataset, val_dataset, test_dataset, vocab = _load_one(load_fn)

    log(logger, "Datasets loaded.")

    # ---- Prepare datasets ----
    if args.dataset in JOINT_PRETRAIN_LOADERS:
        database_names = ("mimiciii", "mimiciv", "eicu")[:len(train_datasets)]
        identifier_vocab = None
        if args.representation == "identifier":
            for ds_list in (train_datasets, val_datasets, test_datasets):
                for ds in ds_list:
                    if not ds._codified:
                        ds.codify(args.max_len)
            identifier_vocab = DatabaseIdentifierVocab.from_inventories({
                database: {
                    "labs": sorted(set().union(*(
                        split._lab_strings for split in splits
                    ))),
                    "concepts": sorted(set().union(*(
                        split._cat_strings for split in splits
                    ))),
                }
                for database, splits in zip(
                    database_names,
                    zip(train_datasets, val_datasets, test_datasets),
                )
            })
            def identifier_views(ds_list):
                return [IdentifierDatasetView(
                    ds, identifier_vocab, database,
                    args.mask_strategy or "grouped",
                    args.block_mask_ratio or 0.25,
                ) for database, ds in zip(database_names, ds_list)]
            train_datasets = identifier_views(train_datasets)
            val_datasets = identifier_views(val_datasets)
            test_datasets = identifier_views(test_datasets)
            use_collate_fn = identifier_collate_fn
        else:
            vocab_path = (args.vocab_path or
                          os.path.join("vocab", f"{args.dataset}-v3-vocab.bin"))
            tokenizer = Tokenizer(vocab=vocab, vocab_path=vocab_path)
            for ds_list in (train_datasets, val_datasets, test_datasets):
                for ds in ds_list:
                    ds.prepare(
                        tokenizer, args.augment_ratio, args.max_len,
                        args.cat_mask_ratio, args.block_mask_ratio,
                        mask_strategy=args.mask_strategy,
                    )
            use_collate_fn = collate_fn

        def make_loaders(ds_list, shuffle):
            if args.distributed:
                samplers = [ReferenceTruncatedDistributedSampler(
                    ds, num_replicas=args.world_size, rank=args.rank,
                    reference_replicas=args.reference_world_size,
                    shuffle=shuffle, seed=args.seed, drop_last=True,
                ) for ds in ds_list]
            else:
                samplers = [RandomSampler(ds) if shuffle else SequentialSampler(ds) for ds in ds_list]
            return [DataLoader(ds, batch_size=args.batch_size, sampler=s,
                               collate_fn=use_collate_fn)
                    for ds, s in zip(ds_list, samplers)]

        train_dataloader = MergedDataLoaderIterator(make_loaders(train_datasets, True), shuffle=True)
        val_dataloader = MergedDataLoaderIterator(make_loaders(val_datasets, False))
        total_train = sum(len(ds) for ds in train_datasets)
        total_val = sum(len(ds) for ds in val_datasets)
    else:
        if args.representation != "semantic":
            raise ValueError("Identifier pretraining supports only the joint all corpus")
        identifier_vocab = None
        vocab_path = (args.vocab_path or
                      os.path.join("vocab", f"{args.dataset}-v3-vocab.bin"))
        tokenizer = Tokenizer(vocab=vocab, vocab_path=vocab_path)
        train_dataset.prepare(tokenizer, args.augment_ratio, args.max_len,
                              args.cat_mask_ratio, args.block_mask_ratio,
                              mask_strategy=args.mask_strategy)
        val_dataset.prepare(tokenizer, args.augment_ratio, args.max_len, args.cat_mask_ratio,
                            args.block_mask_ratio, mask_strategy=args.mask_strategy)
        test_dataset.prepare(tokenizer, args.augment_ratio, args.max_len, args.cat_mask_ratio,
                             args.block_mask_ratio, mask_strategy=args.mask_strategy)

        if args.distributed:
            train_sampler = ReferenceTruncatedDistributedSampler(
                train_dataset, num_replicas=args.world_size, rank=args.rank,
                reference_replicas=args.reference_world_size,
                shuffle=True, seed=args.seed, drop_last=True)
            val_sampler = ReferenceTruncatedDistributedSampler(
                val_dataset, num_replicas=args.world_size, rank=args.rank,
                reference_replicas=args.reference_world_size,
                shuffle=False, seed=args.seed, drop_last=True)
        else:
            train_sampler = RandomSampler(train_dataset)
            val_sampler = SequentialSampler(val_dataset)

        train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size,
                                      sampler=train_sampler, collate_fn=collate_fn)
        val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size,
                                    sampler=val_sampler, collate_fn=collate_fn)
        total_train = len(train_dataset)
        total_val = len(val_dataset)

    log(logger, f"Train samples: {total_train}, Val samples: {total_val}")

    # ---- Model ----
    config = BertConfig(
        embed_size=args.embed_size,
        hidden_size=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        max_len=args.max_len,
        dropout=args.dropout,
    )
    if args.representation == "identifier":
        model = IdentifierForPretraining(
            config, identifier_vocab, cat_loss_weight=args.cat_loss_weight
        ).cuda()
    else:
        model = BertForPretraining(
            config, cat_loss_weight=args.cat_loss_weight
        ).cuda()

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], output_device=args.rank, find_unused_parameters=True)

    optimizer = torch.optim.Adam(model.parameters(), args.lr)
    total_steps = len(train_dataloader) * args.epochs
    lr_scheduler = LambdaLR(optimizer, partial(
        _get_lr_lambda, num_warmup=int(total_steps * 0.1), num_total=total_steps))

    log(logger, f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # ---- Training loop ----
    best_val_loss = float('inf')
    best_epoch = 0
    best_val_value = 0.0
    best_val_cat = 0.0
    epochs_no_improve = 0
    processed_events = 0
    start_epoch = 1
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        saved_args = checkpoint.get("args") or {}
        identity_fields = (
            "dataset", "epochs", "lr", "seed", "batch_size",
            "d_model", "num_layers", "num_heads", "max_len",
            "cat_loss_weight", "block_mask_ratio", "window",
            "representation", "mask_strategy", "reference_world_size",
            "cache_mimiciii", "cache_mimiciv", "cache_eicu",
        )
        mismatches = {
            field: (saved_args.get(field), getattr(args, field))
            for field in identity_fields
            if saved_args.get(field) != getattr(args, field)
        }
        if mismatches:
            raise ValueError(f"Resume parameter identity differs: {mismatches}")
        if int(checkpoint.get("world_size", args.world_size)) != args.world_size:
            raise ValueError("Resume requires the original world size")
        model.load_state_dict(
            _model_state_for_load(model, checkpoint["model"]), strict=True
        )
        optimizer.load_state_dict(checkpoint["optimizer"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_loss = float(checkpoint["best_val_loss"])
        best_epoch = int(checkpoint["best_epoch"])
        best_val_value = float(checkpoint["best_val_value"])
        best_val_cat = float(checkpoint["best_val_cat"])
        epochs_no_improve = int(checkpoint["epochs_no_improve"])
        processed_by_rank = checkpoint.get("processed_events_by_rank")
        if processed_by_rank is None or len(processed_by_rank) != args.world_size:
            raise ValueError("Resume checkpoint lacks per-rank event counts")
        processed_events = int(processed_by_rank[args.rank])
        rng_by_rank = checkpoint.get("rng_by_rank")
        if rng_by_rank is None or len(rng_by_rank) != args.world_size:
            raise ValueError("Resume checkpoint lacks per-rank RNG states")
        _restore_local_rng_state(rng_by_rank[args.rank])
        log(logger, f"Resumed from {args.resume} at epoch {start_epoch}")
        del checkpoint
    if start_epoch > args.epochs:
        log(logger, "Checkpoint already reached requested epochs.")
        return

    for epoch in range(start_epoch, args.epochs + 1):
        if args.distributed:
            loaders = (train_dataloader.dataloaders
                       if hasattr(train_dataloader, "dataloaders")
                       else [train_dataloader])
            for loader in loaders:
                if hasattr(loader.sampler, "set_epoch"):
                    loader.sampler.set_epoch(epoch - 1)
        model.train()
        train_loss = 0.0
        train_val_loss = 0.0
        train_cat_loss = 0.0

        for step, batch in enumerate(train_dataloader, 1):
            for key in batch:
                batch[key] = batch[key].cuda()

            optimizer.zero_grad()
            loss, value_logits, cat_loss = model(**batch)
            loss.backward()
            optimizer.step()
            lr_scheduler.step()

            bs = batch["time"].size(0)
            processed_events += int(batch["length"].sum().item())
            if args.distributed:
                dist.all_reduce(loss, op=dist.ReduceOp.SUM)
                dist.all_reduce(cat_loss, op=dist.ReduceOp.SUM)
                train_loss += loss.item() * bs / args.world_size
                train_cat_loss += cat_loss.item() * bs / args.world_size
            else:
                train_loss += loss.item() * bs
                train_cat_loss += cat_loss.item() * bs

        # ---- Validation ----
        model.eval()
        val_loss = 0.0
        val_cat_loss = 0.0
        with torch.no_grad():
            for batch in val_dataloader:
                for key in batch:
                    batch[key] = batch[key].cuda()
                loss, _, cat_loss = model(**batch)
                bs = batch["time"].size(0)
                if args.distributed:
                    dist.all_reduce(loss, op=dist.ReduceOp.SUM)
                    dist.all_reduce(cat_loss, op=dist.ReduceOp.SUM)
                    val_loss += loss.item() * bs / args.world_size
                    val_cat_loss += cat_loss.item() * bs / args.world_size
                else:
                    val_loss += loss.item() * bs
                    val_cat_loss += cat_loss.item() * bs

        avg_train = train_loss / total_train
        avg_val = val_loss / total_val
        avg_train_cat = train_cat_loss / total_train
        avg_val_cat = val_cat_loss / total_val
        # Weight-independent numerical-MLM component: total - cw * cat
        avg_train_value = avg_train - args.cat_loss_weight * avg_train_cat
        avg_val_value = avg_val - args.cat_loss_weight * avg_val_cat

        log(logger,
            f"Epoch {epoch:3d}: "
            f"Train Loss {avg_train:.4f} (value {avg_train_value:.4f}, cat {avg_train_cat:.4f}), "
            f"Val Loss {avg_val:.4f} (value {avg_val_value:.4f}, cat {avg_val_cat:.4f})")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_epoch = epoch
            best_val_value = avg_val_value
            best_val_cat = avg_val_cat
            epochs_no_improve = 0
            if args.rank == 0:
                state = {
                    "model": model.state_dict(), "epoch": epoch,
                    "config": vars(config), "args": vars(args),
                    "optimizer_steps": epoch * len(train_dataloader),
                    "processed_events_per_rank": processed_events,
                    "parameter_count": sum(p.numel() for p in model.parameters()),
                }
                if identifier_vocab is not None:
                    state["identifier_vocab"] = identifier_vocab.to_dict()
                log(logger, f"  -> Save best model (val_loss={avg_val:.4f})")
                torch.save(state, os.path.join(args.save_dir, "checkpoint-best.pth"))
        else:
            epochs_no_improve += 1

        if args.distributed:
            dist.barrier()

        should_stop = (args.early_stop_patience > 0
                       and epochs_no_improve >= args.early_stop_patience)

        rank_states = _gather_rank_states(args, {
            "rng": _local_rng_state(),
            "processed_events": processed_events,
        })
        if args.rank == 0:
            state = {
                "model": model.state_dict(), "epoch": epoch,
                "config": vars(config), "args": vars(args),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "optimizer_steps": epoch * len(train_dataloader),
                "processed_events_per_rank": processed_events,
                "processed_events_by_rank": [
                    value["processed_events"] for value in rank_states
                ],
                "rng_by_rank": [value["rng"] for value in rank_states],
                "world_size": args.world_size,
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "best_val_value": best_val_value,
                "best_val_cat": best_val_cat,
                "epochs_no_improve": epochs_no_improve,
                "parameter_count": sum(p.numel() for p in model.parameters()),
            }
            if identifier_vocab is not None:
                state["identifier_vocab"] = identifier_vocab.to_dict()
            torch.save(state, os.path.join(args.save_dir, "checkpoint-last.pth"))
        if should_stop:
            log(logger, f"Early stopping at epoch {epoch} "
                        f"(no val improvement for {epochs_no_improve} epochs, best epoch {best_epoch})")
            break

    log(logger, f"Training complete. Best val loss: {best_val_loss:.4f} "
                f"(epoch {best_epoch}, value {best_val_value:.4f}, cat {best_val_cat:.4f})")


if __name__ == "__main__":
    main()
