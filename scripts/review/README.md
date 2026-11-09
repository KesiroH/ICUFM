# Experiment command reference

Run from the repository root after installing the dependencies. `configs/experiment_plan.json` defines the pretraining, downstream, and statistical settings. Partition/training seed is 67736; bootstrap/permutation seed is 3407.

## Discover and preview

```bash
python -B scripts/review/run_experiment.py --help
python -B scripts/review/run_experiment.py --list
python -B scripts/review/run_experiment.py --unit pretrain/semantic_grouped/all --dry-run
python -B scripts/review/run_experiment.py --unit downstream/main/renmin/renmin_delayed_weaning_time/1%/ehrfm --dry-run
```

Previews do not load clinical data or start training. External paths are shortened in the preview; use actual paths when executing. Only `--run` starts work.

## Preparation and training

Configure the canonical inputs described in [INPUT_FORMAT.md](../../docs/INPUT_FORMAT.md). Follow [the MIMIC matching workflow](../../docs/MIMIC336_INTEGRATION.md) to export reviewed exclusions.

Hospital labels are exactly `[die, crrt, delayed]`, representing in-hospital mortality, CRRT initiation, and delayed liberation. Hospital partitions use schema 3 and protocol `v3_patient3_hospital_mortality_v2`; their default location is `runtime/review/renmin_patient3_v2/partitions.json`.

Run the configured preparation and training units:

```bash
python -B scripts/review/run_experiment.py --unit prepare/public --run
python -B scripts/review/run_experiment.py --unit cache/mimiciii --run
python -B scripts/review/run_experiment.py --unit cache/mimiciv --run
python -B scripts/review/run_experiment.py --unit cache/eicu --run
python -B scripts/review/run_experiment.py --unit prepare/renmin --run
python -B scripts/review/run_experiment.py --unit pretrain/semantic_grouped/all --qwen-model /path/to/Qwen3-Embedding-0.6B --gpus 0,1,2,3 --run
python -B scripts/review/run_experiment.py --unit downstream/main/public/mimiciii_mortality/ehrfm/all --qwen-model /path/to/Qwen3-Embedding-0.6B --run
```

Preparation enforces the study's matching and cleaning checks, including 2594 accepted cross-release pairs; these are not relaxed for arbitrary input cohorts. Do not reuse the standalone component's sliced-index caches in the main workflow.

## Paths and GPU configuration

| Option | Purpose |
| --- | --- |
| `--public-split-root` | Public patient partitions |
| `--cache-root` | Compact-cache root |
| `--cache-mimiciii`, `--cache-mimiciv`, `--cache-eicu` | Individual cache paths |
| `--renmin-data`, `--renmin-partitions` | Hospital inputs and patient partitions |
| `--output-root` | Run-specific output directory |
| `--qwen-model` | Local Qwen embedding-model directory |
| `--checkpoint` | Compatible initialization/evaluation checkpoint |
| `--gpus` | Comma-separated GPU indices |

Pretraining global batch is 128; the rank count must divide it. Downstream batch is 32 per rank. Use a fresh output root for independent runs.

## Inference and statistics

```bash
python -B scripts/review/run_experiment.py --unit downstream/main/renmin/renmin_mortality_time/100%/ehrfm --evaluate --gpus 0 --qwen-model /path/to/Qwen3-Embedding-0.6B --run
python -B scripts/review/bootstrap.py --manifest /path/to/predictions_manifest.json --output /path/to/new_bootstrap_summary.json
python -B scripts/review/cohort_stats.py --root . --registry configs/statistics_inputs.json --output-dir runtime/review/new_statistics
```

Evaluation requires a compatible best-validation checkpoint trained on the same current partitions. MLP/LR model training and saving are implemented; the hospital classic-model unified prediction replay is not connected. The bootstrap manifest schema is described in the input documentation.

For within-timestamp permutation, use `main_finetune_renmin.py --only_test` with `--permutation_output`, `--permutation_repetitions 10`, `--permutation_seed 3407`, and matching task/model/partition arguments. See its `--help` for the full interface. Keep all patient-level outputs in the authorized analysis environment.
