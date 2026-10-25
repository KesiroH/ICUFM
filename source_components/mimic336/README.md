# Standalone MIMIC 336-hour component

This directory contains patient matching, MIMIC-III overlap filtering, compact-cache construction, standalone pretraining, and synthetic tests. For the study's shared-partition workflow, use the root experiment runner and [matching handoff](../../docs/MIMIC336_INTEGRATION.md) instead. The two cache/partition contracts are not interchangeable.

## Requirements and inputs

Install the repository dependencies. Direct component dependencies are listed in [requirements.txt](requirements.txt). Training requires CUDA; the distributed path uses NCCL. FlashAttention is optional.

Prepare canonical 336-hour event PKLs and their aligned patient-index files. The full official-raw-table-to-336-hour producer is not included. No clinical inputs, matching tables, caches, vocabularies, or weights are distributed.

The component tokenizer expects Qwen resources inside its `ehrfm_pretrain/` directory tree. Place `Qwen3-Embedding-0.6B/` there, or set `EHRFM_EMBED_MODEL_PATH` to another existing model directory within that tree. Paths or symlinks resolving outside it are ignored by this implementation.

## Match, filter, and cache

Enter the component's `ehrfm_pretrain/` directory and configure existing inputs and a new output location:

```bash
cd source_components/mimic336/ehrfm_pretrain
M336_DATA_ROOT=/path/to/canonical_336h_data
M336_OUTPUT_ROOT=/path/to/new_component_outputs
mkdir -p $M336_OUTPUT_ROOT
python match_mimic_patients.py --mimiciii-pkl $M336_DATA_ROOT/mimic3_336h.pkl --mimiciii-index $M336_DATA_ROOT/mimic3_data_index.pkl --mimiciv-pkl $M336_DATA_ROOT/mimic4_336h.pkl --mimiciv-index $M336_DATA_ROOT/mimic4_data_index.pkl --report-dir $M336_OUTPUT_ROOT/matching
python filter_mimiciii_overlaps.py --source-pkl $M336_DATA_ROOT/mimic3_336h.pkl --source-index $M336_DATA_ROOT/mimic3_data_index.pkl --mimiciv-pkl $M336_DATA_ROOT/mimic4_336h.pkl --mimiciv-index $M336_DATA_ROOT/mimic4_data_index.pkl --exclusions-csv $M336_OUTPUT_ROOT/matching/high_confidence_matches.csv --match-summary $M336_OUTPUT_ROOT/matching/match_summary.json --output-pkl $M336_OUTPUT_ROOT/mimic3_336h_non_overlap.pkl --output-index $M336_OUTPUT_ROOT/mimic3_data_index_non_overlap.pkl --provenance $M336_OUTPUT_ROOT/mimic3_non_overlap_provenance.json --expected-count 2594
python build_split_cache.py --dataset mimiciii --window 336 --max_len 1024 --data_pkl $M336_OUTPUT_ROOT/mimic3_336h_non_overlap.pkl --data_index $M336_OUTPUT_ROOT/mimic3_data_index_non_overlap.pkl --out_dir $M336_OUTPUT_ROOT/cache_splits --provenance_path $M336_OUTPUT_ROOT/mimiciii_cache_provenance.json
python build_split_cache.py --dataset mimiciv --window 336 --max_len 1024 --data_pkl $M336_DATA_ROOT/mimic4_336h.pkl --data_index $M336_DATA_ROOT/mimic4_data_index.pkl --out_dir $M336_OUTPUT_ROOT/cache_splits --provenance_path $M336_OUTPUT_ROOT/mimiciv_cache_provenance.json
```

Use paths without spaces for these shell examples, or quote the expanded paths. Review accepted matches before filtering. The 2594-patient check is study-specific; matching does not guarantee that count for arbitrary input cohorts. Source PKL/index order must remain identical between matching and filtering. Generated matching/provenance files contain patient-level information and must not be committed.

## Standalone pretraining

After constructing both caches and configuring the embedding model or complete vocabulary:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 main_pretrain.py --dataset mimiciii_mimiciv --window 336 --max_len 1024 --epochs 50 --batch_size 32 --seed 3407 --lr 2e-4 --cat_loss_weight 0.25 --cat_mask_ratio 0.25 --block_mask_ratio 0.25 --augment_ratio 0.25 --early_stop_patience 10 --split_cache_dir $M336_OUTPUT_ROOT/cache_splits --vocab_path $M336_OUTPUT_ROOT/vocab/mimiciii_mimiciv-v3-vocab.bin --save_dir $M336_OUTPUT_ROOT/export
```

Specify `mimiciii_mimiciv` and `336` explicitly; the entrypoint defaults to `all` and 48 hours. Verify both cache inputs before training: a missing cache can trigger a fallback to source PKLs. This direct entrypoint does not enforce the shell helper's external provenance checks.

`run_mimiciii_mimiciv_non_overlap_336h.sh` is an additional study-specific helper. It uses a fixed four-rank configuration and expects source indices, data/vocabulary paths, and joint provenance. Individual cache provenance files are not substitutes for the required joint provenance; the helper is not a general raw-data-to-results entrypoint.

## Tests

Run from this component's `ehrfm_pretrain/` directory:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -B -m unittest discover -s tests -p 'test_*.py' -v
```

These are synthetic tests; they do not run clinical matching, training, or inference.
