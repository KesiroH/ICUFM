#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1

PYTHON_BIN="${PYTHON_BIN:-/home/huyuntian_intern/work/cache/conda/envs/medtrain/bin/python}"
TORCHRUN_BIN="${TORCHRUN_BIN:-/home/huyuntian_intern/work/cache/conda/envs/medtrain/bin/torchrun}"
GPUS="4,5,6,7"
NPROC=4
MASTER_PORT="${MASTER_PORT:-29841}"
EPOCHS=50

RUN_NAME="mimiciii_mimiciv_non_overlap_336h_lr2e-4_cw0.25"
CACHE_DIR="${CACHE_DIR:-$SCRIPT_DIR/cache_splits_mimiciii_non_overlap_mimiciv_336h}"
DATASET_PROVENANCE="${DATASET_PROVENANCE:-/home/huyuntian_intern/training_0614/ehrfm_pretrain/data/MIMIC-III/mimic3_336h_non_overlap_provenance.json}"
CACHE_PROVENANCE="${CACHE_PROVENANCE:-$CACHE_DIR/provenance.json}"
SOURCE_VOCAB="${SOURCE_VOCAB:-/home/huyuntian_intern/work/ehrfm_sft/ehrfm_pretrain/vocab/all-v3-vocab.bin}"
VOCAB_PATH="${VOCAB_PATH:-$SCRIPT_DIR/vocab/mimiciii_mimiciv_non_overlap_336h-v3-vocab.bin}"
EXPORT_ROOT="${EXPORT_ROOT:-$SCRIPT_DIR/export/pretrain_table/$RUN_NAME}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs_pretrain_table/$RUN_NAME}"
LOG_FILE="$LOG_DIR/training.log"
METRICS_PATH="$LOG_DIR/run-metrics.json"
RC_PATH="$LOG_DIR/run.rc"
COMMAND_PATH="$LOG_DIR/command.json"
MANIFEST_PATH="$LOG_DIR/manifest.json"
CHECKPOINT_PATH="$EXPORT_ROOT/mimiciii_mimiciv/3407/checkpoint-best.pth"

cmd=(env CUDA_VISIBLE_DEVICES="$GPUS" "$TORCHRUN_BIN"
    --nproc_per_node="$NPROC" --master_port="$MASTER_PORT"
    main_pretrain.py
    --dataset mimiciii_mimiciv
    --window 336
    --lr 2e-4
    --cat_loss_weight 0.25
    --block_mask_ratio 0.25
    --cat_mask_ratio 0.25
    --augment_ratio 0.25
    --epochs "$EPOCHS"
    --batch_size 32
    --seed 3407
    --early_stop_patience 10
    --split_cache_dir "$CACHE_DIR"
    --vocab_path "$VOCAB_PATH"
    --run_metrics_path "$METRICS_PATH"
    --save_dir "$EXPORT_ROOT")

if [ "$DRY_RUN" = "1" ]; then
    echo "[DRY] ${cmd[*]}"
    exit 0
fi

"$PYTHON_BIN" finalize_pretrain_manifest.py preflight \
    --dataset-provenance "$DATASET_PROVENANCE" \
    --cache-provenance "$CACHE_PROVENANCE"

if [ -f "$MANIFEST_PATH" ]; then
    echo "Completed manifest already exists: $MANIFEST_PATH"
    exit 0
fi
if [ -e "$LOG_FILE" ] || [ -e "$RC_PATH" ] || [ -e "$CHECKPOINT_PATH" ]; then
    echo "Refusing to overwrite incomplete or conflicting run artifacts" >&2
    exit 2
fi
if [ ! -f "$SOURCE_VOCAB" ]; then
    echo "Source vocabulary does not exist: $SOURCE_VOCAB" >&2
    exit 2
fi
mkdir -p "$LOG_DIR" "$(dirname "$VOCAB_PATH")" "$EXPORT_ROOT"
if [ ! -f "$VOCAB_PATH" ]; then
    cp "$SOURCE_VOCAB" "$VOCAB_PATH"
fi

"$PYTHON_BIN" finalize_pretrain_manifest.py record-start \
    --output "$COMMAND_PATH" --gpu-count "$NPROC" -- "${cmd[@]}"

set +e
"${cmd[@]}" 2>&1 | tee "$LOG_FILE"
rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$rc" > "$RC_PATH"
"$PYTHON_BIN" finalize_pretrain_manifest.py record-end --path "$COMMAND_PATH"

if [ "$rc" -ne 0 ]; then
    echo "Training failed with exit status $rc" >&2
    exit "$rc"
fi

"$PYTHON_BIN" finalize_pretrain_manifest.py finalize \
    --log-path "$LOG_FILE" \
    --checkpoint-path "$CHECKPOINT_PATH" \
    --metrics-path "$METRICS_PATH" \
    --dataset-provenance-path "$DATASET_PROVENANCE" \
    --cache-provenance-path "$CACHE_PROVENANCE" \
    --rc-path "$RC_PATH" \
    --vocab-path "$VOCAB_PATH" \
    --command-path "$COMMAND_PATH" \
    --output-path "$MANIFEST_PATH"
