"""Build compact split caches for pretraining (one dataset per invocation).

Runs the expensive pkl load + coded-array conversion in a SINGLE process that
exits afterwards (fully releasing host RAM). Training ranks then load the
compact cache via load_split_cache (~array bytes only).

Usage:
  python build_split_cache.py --dataset mimiciv --window 336 \
      --data_dir /home/huyuntian_intern/training_0614/ehrfm_pretrain/data/MIMIC-IV
"""

import argparse
import os
from pathlib import Path

from dataset.mimiciii import load_mimiciii_mortality
from dataset.mimiciv import load_mimiciv_mortality
from dataset.eicu import load_eicu_mortality
from dataset.dataloader import save_split_cache
from cache_manifest import (
    atomic_write_json,
    build_cache_provenance,
    prepare_data_dir,
)

LOADERS = {
    "mimiciii": load_mimiciii_mortality,
    "mimiciv": load_mimiciv_mortality,
    "eicu": load_eicu_mortality,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=list(LOADERS))
    parser.add_argument("--window", type=int, default=336)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--data_pkl", type=Path, default=None)
    parser.add_argument("--data_index", type=Path, default=None)
    parser.add_argument("--provenance_path", type=Path, default=None)
    parser.add_argument("--out_dir", type=str, default="./cache_splits")
    args = parser.parse_args()
    if (args.data_pkl is None) != (args.data_index is None):
        parser.error("--data_pkl and --data_index must be supplied together")
    if args.data_dir and args.data_pkl:
        parser.error("use either --data_dir or explicit --data_pkl/--data_index")

    out_path = os.path.join(args.out_dir, f"{args.dataset}_w{args.window}.pth")
    print(f"Building {args.dataset} window={args.window}h -> {out_path}", flush=True)

    kwargs = {"pretrain": True, "window": args.window}
    loader_data_dir = args.data_dir
    if args.data_pkl:
        input_root = Path(args.out_dir) / ".inputs" / args.dataset
        loader_data_dir = str(prepare_data_dir(
            args.data_pkl, args.data_index, input_root
        ))
    if loader_data_dir:
        kwargs["data_dir"] = loader_data_dir
    train_ds, val_ds, test_ds, _ = LOADERS[args.dataset](**kwargs)

    for name, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
        print(f"Codifying {name} ({len(ds.data)} stays)...", flush=True)
        ds.codify(args.max_len)

    save_split_cache(out_path, [train_ds, val_ds, test_ds])
    size_gb = os.path.getsize(out_path) / 1e9
    print(f"Saved {out_path} ({size_gb:.2f} GB)", flush=True)
    if args.provenance_path:
        provenance = build_cache_provenance(
            cache_path=out_path,
            dataset=args.dataset,
            window=args.window,
            max_len=args.max_len,
            data_pkl=args.data_pkl,
            data_index=args.data_index,
            data_dir=args.data_dir,
        )
        atomic_write_json(args.provenance_path, provenance)
        print(f"Saved provenance: {args.provenance_path}", flush=True)


if __name__ == "__main__":
    main()
