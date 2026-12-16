#!/usr/bin/env python3
"""Read archived experiment configurations; invoke the original entrypoints only with explicit --run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def resolve(root, value):
    """Bind relative input paths to the package root."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def display_path(value, root):
    """Hide host-specific parent directories in the command preview only."""
    path = Path(value)
    if not path.is_absolute():
        return str(value)
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return "<external>/" + path.name


def format_command_preview(command, environment, root):
    """Keep the executed argv intact; redact the printed local paths."""
    interpreter = Path(command[0]).name
    visible_command = [interpreter] + [display_path(value, root) for value in command[1:]]
    visible_environment = [f"{key}={display_path(value, root)}"
                           for key, value in environment.items()]
    return shlex.join(["env"] + visible_environment + visible_command)


def load_plan(path):
    """Read the complete experiment plan without patient data."""
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if plan["schema_version"] != 1:
        raise ValueError("Unsupported experiment-plan version")
    return plan


def units_by_id(plan):
    """Expose preparation, three cache units, and the archived experiment matrix."""
    units = {unit["unit_id"]: unit for unit in (
        plan["pretraining_units"] + plan["downstream_units"])}
    for name in ("prepare/public", "prepare/renmin",
                 "cache/mimiciii", "cache/mimiciv", "cache/eicu"):
        units[name] = {"unit_id": name, "status": "preparation_only"}
    return units


def add_parameters(command, parameters):
    """Translate only explicitly declared entrypoint parameters; do not infer research rules."""
    for key, value in parameters.items():
        command.extend(("--" + key, str(value)))


def build_command(unit, plan, args):
    """Build argv, environment additions, and input requirements without accessing clinical data by default."""
    root = args.root.resolve()
    runtime = resolve(root, args.output_root or plan["paths"]["runtime_root"])
    qwen = resolve(root, args.qwen_model or os.environ.get("ICUFM_EMBED_MODEL_PATH")
                   or os.environ.get("EHRFM_EMBED_MODEL_PATH")
                   or plan["paths"]["qwen_model"])
    renmin_data = resolve(root, args.renmin_data or plan["paths"]["renmin_data"])
    renmin_partitions = resolve(root, args.renmin_partitions or
                               str(runtime / "renmin_patient3_v2/partitions.json"))
    split_root = resolve(root, args.public_split_root or
                         "export/v3.0_public_split67736/patient_splits_no_untimed_icd")
    cache_root = resolve(root, args.cache_root or str(runtime / "cache/pretraining"))
    caches = {db: resolve(root, getattr(args, "cache_" + db) or str(
        cache_root / (db + ("_w48.pth" if db == "eicu" else "_w336.pth"))))
        for db in ("mimiciii", "mimiciv", "eicu")}
    environment = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(root),
                   "ICUFM_EMBED_MODEL_PATH": str(qwen),
                   "EHRFM_EMBED_MODEL_PATH": str(qwen)}
    required = []
    cache_sidecars = []
    unit_id = unit["unit_id"]
    if args.evaluate and not unit_id.startswith("downstream/"):
        raise ValueError("--evaluate is only for downstream neural networks; it cannot start preparation or pretraining")
    if unit_id == "prepare/public":
        command = [args.python, str(root / "scripts/review/prepare_public.py"), "--run"]
        required = [("Preparation script", Path(command[1]))]
        return command, environment, required, None, cache_sidecars
    if unit_id == "prepare/renmin":
        command = [args.python, str(root / "scripts/review/prepare_renmin_partitions.py"),
                   "--data-path", str(renmin_data), "--output-dir",
                   str(renmin_partitions.parent)]
        required = [("Renmin source data", renmin_data), ("Ventilation-interval sidecar",
                    renmin_data.with_name("vent_intervals_" + renmin_data.name))]
        if renmin_partitions.name != "partitions.json":
            raise ValueError("Generated Renmin partition filename must be partitions.json")
        return command, environment, required, renmin_partitions.parent, cache_sidecars
    if unit_id.startswith("cache/"):
        database = unit_id.split("/")[1]
        data_config = next(value for value in plan["public_datasets"].values()
                           if value["database"] == database)
        data = resolve(root, getattr(args, "data_" + database) or data_config["data"])
        partitions = split_root / f"{database}_patient_partitions_seed67736.pkl"
        command = [args.python, str(root / "ehrfm_pretrain/build_split_cache_v30.py"),
                   "--database", database, "--data-path", str(data),
                   "--patient-partitions", str(partitions), "--window",
                   str(data_config["window"]), "--max-len", "1024",
                   "--output", str(caches[database])]
        required = [("Public database artifact", data), ("Public patient partitions", partitions)]
        return command, environment, required, None, cache_sidecars

    gpu_ids = [value for value in args.gpus.split(",") if value.strip()]
    nproc = len(gpu_ids)
    if not nproc or len(set(gpu_ids)) != nproc:
        raise ValueError("--gpus must contain distinct GPU IDs")
    environment["CUDA_VISIBLE_DEVICES"] = args.gpus
    launcher = [args.python, "-m", "torch.distributed.run", "--standalone",
                "--nproc_per_node", str(nproc)]
    if unit_id.startswith("pretrain/"):
        if 128 % nproc:
            raise ValueError("Global batch is fixed at 128; GPU count must divide 128")
        corpus = unit["corpus"]
        dataset = {"mimic3": "mimiciii_mortality", "mimic34": "mimiciii_mimiciv",
                   "all": "all"}[corpus]
        stage = runtime / "pretraining" / unit["arm"] / corpus
        command = launcher + [str(root / "ehrfm_pretrain/main_pretrain.py"),
                              "--dataset", dataset, "--seed", "67736",
                              "--batch_size", str(128 // nproc)]
        params = plan["pretraining_parameters"]
        add_parameters(command, {key: params[key] for key in (
            "epochs", "lr", "dropout", "embed_size", "d_model", "num_layers",
            "num_heads", "max_len", "augment_ratio", "cat_mask_ratio",
            "cat_loss_weight", "block_mask_ratio", "window",
            "early_stop_patience", "reference_world_size")})
        add_parameters(command, {"representation": unit["representation"],
                                 "mask_strategy": unit["mask_strategy"],
                                 "save_dir": stage})
        for database in (("mimiciii",) if corpus == "mimic3" else
                         ("mimiciii", "mimiciv") if corpus == "mimic34" else
                         ("mimiciii", "mimiciv", "eicu")):
            add_parameters(command, {"cache_" + database: caches[database]})
            required.append(("Training cache", caches[database]))
            required.append(("Cache provenance record", caches[database].with_suffix(".json")))
            cache_sidecars.append((database, caches[database]))
        if unit["representation"] == "semantic":
            add_parameters(command, {"vocab_path": runtime / "vocab/pretrain_semantic.bin"})
            required.append(("Local Qwen directory", qwen))
        return command, environment, required, stage / dataset / "67736", cache_sidecars

    dataset, model = unit["dataset"], unit["model"]
    common = {"dataset": dataset, "model": model, "seed": unit["train_seed"],
              "few_shot_ratio": unit["few_shot_ratio"]}
    stage = runtime / "downstream" / unit_id.removeprefix("downstream/")
    common["save_dir"] = stage
    if dataset in plan["public_datasets"]:
        cfg = plan["public_datasets"][dataset]
        data = resolve(root, getattr(args, "data_" + cfg["database"]) or cfg["data"])
        partitions = split_root / f"{cfg['database']}_patient_partitions_seed67736.pkl"
        common.update(data_path=data, public_patient_partitions=partitions, public_max_tokens=1024)
        if cfg["landmark_hours"] is not None:
            common["public_landmark_hours"] = cfg["landmark_hours"]
    else:
        data, partitions = renmin_data, renmin_partitions
        common.update(data_path=data, renmin_partitions=partitions, landmark_hours=48)
        if unit["delayed_onvent"]:
            required.append(("Ventilation-interval sidecar", data.with_name("vent_intervals_" + data.name)))
    required += [("Data artifact", data), ("Explicit patient partitions", partitions)]
    output = stage / dataset / model / str(unit["train_seed"])
    if model in {"mlp", "logreg"}:
        if args.evaluate:
            raise ValueError("Use the retained replay code for MLP/LR; this --evaluate entrypoint supports only neural networks")
        environment["CUDA_VISIBLE_DEVICES"] = ""
        command = [args.python, str(root / "main_classicml_renmin.py")]
        add_parameters(command, common)
        add_parameters(command, {key: plan["count_features"][key] for key in
                                 ("feature_mode", "min_support", "min_items", "max_tokens")})
    else:
        command = ([args.python] if args.evaluate else launcher) + [str(root / "main_finetune_renmin.py")]
        add_parameters(command, common)
        params = plan["downstream_parameters"]
        add_parameters(command, {key: params[key] for key in (
            "epochs", "freeze_epochs", "optimizer", "weight_decay", "grad_clip",
            "early_stop_patience", "dropout", "attn_dropout", "label_smoothing",
            "max_len")})
        add_parameters(command, {"batch_size": params["batch_size_per_rank"]})
        add_parameters(command, plan["model_parameters"][model])
        if args.evaluate:
            if nproc != 1:
                raise ValueError("--evaluate prediction export requires one GPU; pass --gpus 0")
            checkpoint = resolve(root, args.checkpoint or str(output / "checkpoint-prc.pth"))
            evaluation = runtime / "evaluation" / unit_id.removeprefix("downstream/")
            add_parameters(command, {"only_test": checkpoint, "log_dir": evaluation,
                                     "prediction_output": evaluation / "test_predictions.npz"})
            output = evaluation
            required.append(("Downstream best-validation checkpoint", checkpoint))
        elif model == "ehrfm":
            name = unit["checkpoint_name"]
            arm = name if name in {"identifier_grouped", "semantic_eventwise"} else "semantic_grouped"
            corpus = name if name in {"mimic3", "mimic34", "all"} else "all"
            punit = next(value for value in plan["pretraining_units"]
                         if value["arm"] == arm and value["corpus"] == corpus)
            pretrain_dataset = {"mimic3": "mimiciii_mortality", "mimic34": "mimiciii_mimiciv", "all": "all"}[corpus]
            checkpoint = resolve(root, args.checkpoint or str(runtime / "pretraining" / arm /
                                 corpus / pretrain_dataset / "67736" / punit["official_checkpoint"]))
            add_parameters(command, {"train": checkpoint})
            required.append(("Pretraining checkpoint", checkpoint))
        if unit["arm"] == "identifier_grouped":
            add_parameters(command, {"representation": "identifier"})
        else:
            add_parameters(command, {"vocab_path": runtime / "vocab" / f"{dataset}.bin"})
            required.append(("Local Qwen directory", qwen))
    if unit["delayed_onvent"]:
        command.append("--delayed_onvent")
    return command, environment, required, output, cache_sidecars


def sha256_file(path):
    """Check cache/provenance binding only when pretraining is explicitly requested."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_inputs(required, output, cache_sidecars, display_root=ROOT):
    """Reject missing inputs, old-seed caches, and outputs that could overwrite an existing run."""
    missing = [f"{label}: {display_path(path, display_root)}"
               for label, path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing inputs (not included in the public package):\n" + "\n".join(missing))
    if output is not None and output.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing experiment directory: {display_path(output, display_root)}; choose a new --output-root")
    for database, cache in cache_sidecars:
        metadata = json.loads(cache.with_suffix(".json").read_text(encoding="utf-8"))
        if metadata.get("seed") != 67736 or metadata.get("database") != database:
            raise ValueError(
                f"Cache is not a current seed-67736 {database} artifact: {display_path(cache, display_root)}")
        if metadata.get("cache_sha256") != sha256_file(cache):
            raise ValueError(f"Cache integrity check failed: {display_path(cache, display_root)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--unit", help="Full unit_id from --list; each --run executes one unit")
    parser.add_argument("--list", action="store_true", help="List all preparation and experiment units")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="Print the plan only (default)")
    action.add_argument("--run", action="store_true", help="Validate inputs and invoke the original entrypoint; training may be lengthy")
    parser.add_argument("--evaluate", action="store_true", help="Single-GPU best-validation neural inference and private prediction export")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--gpus", default="0,1,2,3")
    for option in ("output-root", "qwen-model", "renmin-data", "renmin-partitions",
                   "public-split-root", "cache-root", "checkpoint",
                   "cache-mimiciii", "cache-mimiciv", "cache-eicu",
                   "data-mimiciii", "data-mimiciv", "data-eicu"):
        parser.add_argument("--" + option)
    args = parser.parse_args()
    try:
        plan = load_plan(args.config or args.root / "configs/experiment_plan.json")
        units = units_by_id(plan)
        if args.list:
            for unit_id, unit in units.items():
                print(unit_id + "\t" + unit["status"])
            return 0
        if not args.unit or args.unit not in units:
            parser.error("Use --list and pass the complete --unit identifier")
        command, environment, required, output, sidecars = build_command(units[args.unit], plan, args)
        print("ICUFM: command preview; pass --run to execute.", flush=True)
        print("cwd=. (package root; host-specific paths hidden in this preview)", flush=True)
        print(format_command_preview(command, environment, args.root.resolve()), flush=True)
        if not args.run:
            return 0
        validate_inputs(required, output, sidecars, display_root=args.root.resolve())
        return subprocess.run(command, cwd=args.root.resolve(), env=os.environ | environment, check=False).returncode
    except OSError as error:
        if error.filename is not None:
            detail = error.strerror or type(error).__name__
            print(f"{detail}: {display_path(error.filename, args.root.resolve())}", file=sys.stderr)
        else:
            print(str(error), file=sys.stderr)
        return 2
    except (ValueError, KeyError) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
