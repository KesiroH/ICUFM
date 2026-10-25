"""
EHRFM Pretraining with Cosine Distance Categorical MLM.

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
import torch
import torch.distributed as dist
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler, SequentialSampler
from functools import partial

from dataset.mimiciii import load_mimiciii_mortality, load_mimiciii_los, load_mimiciii_readmission
from dataset.mimiciv import load_mimiciv_mortality, load_mimiciv_los, load_mimiciv_readmission
from dataset.eicu import load_eicu_mortality, load_eicu_los, load_eicu_readmission
from dataset.tokenizer import Tokenizer
from dataset.dataloader import collate_fn, MergedDataLoaderIterator, load_split_cache
from models.ehrfm import BertForPretraining, BertConfig
from utils.utils import set_seed, distributed_init, init_logging
from pretrain_accounting import (
    TrainingCounters,
    build_run_metrics,
    resolve_vocab_path,
    write_run_metrics,
)


def _get_lr_lambda(step, *, num_warmup, num_total):
    if step < num_warmup:
        return float(step) / float(max(1, num_warmup))
    return max(0.0, float(num_total - step) / float(max(1, num_total - num_warmup)))


def log(logger, msg):
    if logger is not None:
        logger.info(msg)


LOADERS = {
    "mimiciii_mortality": load_mimiciii_mortality,
    "mimiciii_los": load_mimiciii_los,
    "mimiciii_readmission": load_mimiciii_readmission,
    "mimiciv_mortality": load_mimiciv_mortality,
    "mimiciv_los": load_mimiciv_los,
    "mimiciv_readmission": load_mimiciv_readmission,
    "eicu_mortality": load_eicu_mortality,
    "eicu_los": load_eicu_los,
    "eicu_readmission": load_eicu_readmission,
}

JOINT_PRETRAIN_LOADERS = {
    "all": [
        load_mimiciii_mortality,
        load_mimiciv_mortality,
        load_eicu_mortality,
    ],
    "mimiciii_mimiciv": [
        load_mimiciii_mortality,
        load_mimiciv_mortality,
    ],
}


def _call_pretrain_loader(load_fn, args):
    """Call a mortality loader with window / 336h data_dir overrides from args.
    When a compact split cache exists (--split_cache_dir), load it instead of
    the raw pkl (avoids the ~50G/rank Python-object peak of the 336h builds)."""
    cache_keys = {
        load_mimiciii_mortality: "mimiciii",
        load_mimiciv_mortality: "mimiciv",
        load_eicu_mortality: "eicu",
    }
    if args.split_cache_dir and load_fn in cache_keys:
        cache_path = os.path.join(args.split_cache_dir,
                                  f"{cache_keys[load_fn]}_w{args.window}.pth")
        if os.path.exists(cache_path):
            log_msg = f"Loading split cache: {cache_path}"
            print(log_msg, flush=True)
            train_ds, val_ds, test_ds = load_split_cache(cache_path)
            return train_ds, val_ds, test_ds, []
    kwargs = {"pretrain": True, "window": args.window}
    if args.data_root_336:
        if load_fn is load_mimiciii_mortality:
            kwargs["data_dir"] = os.path.join(args.data_root_336, "MIMIC-III")
        elif load_fn is load_mimiciv_mortality:
            kwargs["data_dir"] = os.path.join(args.data_root_336, "MIMIC-IV")
    return load_fn(**kwargs)


def main():
    parser = argparse.ArgumentParser(description="EHRFM Pretraining")
    parser.add_argument("--dataset", type=str, default="all",
                        choices=list(LOADERS.keys()) + list(JOINT_PRETRAIN_LOADERS.keys()))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--embed_size", type=int, default=1024)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=12)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--augment_ratio", type=float, default=0.25)
    parser.add_argument("--cat_mask_ratio", type=float, default=0.25)
    parser.add_argument("--cat_loss_weight", type=float, default=1.0)
    parser.add_argument("--block_mask_ratio", type=float, default=0.0,
                        help="Whole-timestamp block masking ratio; >0 replaces independent value/cat masking")
    parser.add_argument("--window", type=int, default=48,
                        help="Hours of events kept per stay when building samples")
    parser.add_argument("--data_root_336", type=str, default=None,
                        help="If set, load MIMIC-III/IV pkls from <root>/{MIMIC-III,MIMIC-IV} (336h builds)")
    parser.add_argument("--split_cache_dir", type=str, default=None,
                        help="If set, load pre-codified splits from <dir>/<ds>_w<window>.pth when present")
    parser.add_argument("--vocab_path", type=str, default=None,
                        help="Optional tokenizer vocabulary-cache path override")
    parser.add_argument("--run_metrics_path", type=str, default=None,
                        help="Optional rank-0 JSON path for exact training accounting")
    parser.add_argument("--early_stop_patience", type=int, default=0,
                        help="Stop training if val loss does not improve for N epochs (0 = disabled)")
    parser.add_argument("--save_dir", type=str, default="./export/")
    parser.add_argument("--local-rank", type=int, default=0)
    args = parser.parse_args()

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

    # ---- Tokenizer ----
    vocab_path = resolve_vocab_path(args.dataset, args.vocab_path)
    tokenizer = Tokenizer(vocab=vocab, vocab_path=vocab_path)

    # ---- Prepare datasets ----
    if args.dataset in JOINT_PRETRAIN_LOADERS:
        for ds_list in [train_datasets, val_datasets, test_datasets]:
            for ds in ds_list:
                ds.prepare(tokenizer, args.augment_ratio, args.max_len, args.cat_mask_ratio,
                           block_mask_ratio=args.block_mask_ratio)

        def make_loaders(ds_list, shuffle):
            if args.distributed:
                samplers = [DistributedSampler(ds, num_replicas=args.world_size, rank=args.rank,
                                               shuffle=shuffle, drop_last=True) for ds in ds_list]
            else:
                samplers = [RandomSampler(ds) if shuffle else SequentialSampler(ds) for ds in ds_list]
            return [DataLoader(ds, batch_size=args.batch_size, sampler=s, collate_fn=collate_fn)
                    for ds, s in zip(ds_list, samplers)]

        train_dataloader = MergedDataLoaderIterator(make_loaders(train_datasets, True), shuffle=True)
        val_dataloader = MergedDataLoaderIterator(make_loaders(val_datasets, False))
        total_train = sum(len(ds) for ds in train_datasets)
        total_val = sum(len(ds) for ds in val_datasets)
    else:
        train_dataset.prepare(tokenizer, args.augment_ratio, args.max_len, args.cat_mask_ratio,
                              block_mask_ratio=args.block_mask_ratio)
        val_dataset.prepare(tokenizer, args.augment_ratio, args.max_len, args.cat_mask_ratio,
                            block_mask_ratio=args.block_mask_ratio)
        test_dataset.prepare(tokenizer, args.augment_ratio, args.max_len, args.cat_mask_ratio,
                             block_mask_ratio=args.block_mask_ratio)

        if args.distributed:
            train_sampler = DistributedSampler(train_dataset, num_replicas=args.world_size,
                                               rank=args.rank, shuffle=True, drop_last=True)
            val_sampler = DistributedSampler(val_dataset, num_replicas=args.world_size,
                                             rank=args.rank, shuffle=False, drop_last=True)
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
    model = BertForPretraining(config, cat_loss_weight=args.cat_loss_weight).cuda()

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], output_device=args.rank, find_unused_parameters=True)

    optimizer = torch.optim.Adam(model.parameters(), args.lr)
    total_steps = len(train_dataloader) * args.epochs
    lr_scheduler = LambdaLR(optimizer, partial(
        _get_lr_lambda, num_warmup=int(total_steps * 0.1), num_total=total_steps))

    log(logger, f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # ---- Training loop ----
    counters = TrainingCounters()
    metrics_path = args.run_metrics_path
    best_val_loss = float('inf')
    best_epoch = 0
    best_val_value = 0.0
    best_val_cat = 0.0
    epochs_no_improve = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_val_loss = 0.0
        train_cat_loss = 0.0

        for step, batch in enumerate(train_dataloader, 1):
            counters.observe_batch(batch["length"])
            for key in batch:
                batch[key] = batch[key].cuda()

            optimizer.zero_grad()
            loss, value_logits, cat_loss = model(**batch)
            loss.backward()
            optimizer.step()
            lr_scheduler.step()

            bs = batch["time"].size(0)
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
        epoch_events = torch.tensor(
            counters.local_epoch_events, dtype=torch.long, device="cuda"
        )
        if args.distributed:
            dist.all_reduce(epoch_events, op=dist.ReduceOp.SUM)
        counters.complete_epoch(int(epoch_events.item()))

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
                state = {"model": model.state_dict(), "epoch": epoch, "config": vars(config)}
                log(logger, f"  -> Save best model (val_loss={avg_val:.4f})")
                torch.save(state, os.path.join(args.save_dir, "checkpoint-best.pth"))
        else:
            epochs_no_improve += 1

        if args.distributed:
            dist.barrier()

        if args.rank == 0 and metrics_path is not None:
            write_run_metrics(metrics_path, build_run_metrics(
                counters=counters, requested_epochs=args.epochs,
                train_loader_steps=len(train_dataloader), world_size=args.world_size,
                batch_size=args.batch_size, status="running",
                results={
                    "last_completed_epoch": epoch,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "best_value_loss": best_val_value,
                    "best_cat_loss": best_val_cat,
                },
            ))

        if args.early_stop_patience > 0 and epochs_no_improve >= args.early_stop_patience:
            log(logger, f"Early stopping at epoch {epoch} "
                        f"(no val improvement for {epochs_no_improve} epochs, best epoch {best_epoch})")
            break

    log(logger, f"Training complete. Best val loss: {best_val_loss:.4f} "
                f"(epoch {best_epoch}, value {best_val_value:.4f}, cat {best_val_cat:.4f})")
    if args.rank == 0 and metrics_path is not None:
        write_run_metrics(metrics_path, build_run_metrics(
            counters=counters, requested_epochs=args.epochs,
            train_loader_steps=len(train_dataloader), world_size=args.world_size,
            batch_size=args.batch_size, status="complete",
            results={
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "best_value_loss": best_val_value,
                "best_cat_loss": best_val_cat,
            },
        ))


if __name__ == "__main__":
    main()
