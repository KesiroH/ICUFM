# EHRFM

EHRFM implements electronic health record foundation-model pretraining, downstream clinical prediction, and comparisons with Transformer, GRU, MLP, and logistic-regression baselines. The repository includes patient matching, patient-level partitions, label-budget experiments, checkpoint inference, and bootstrap/permutation analysis.

## 1. Install

Use Linux with a CUDA-capable GPU for training. The environment configuration specifies Python 3.11.15; the neural-network implementation uses PyTorch 2.5.1 with CUDA 12.4.

```bash
git clone https://github.com/KesiroH/EHRFM.git
cd EHRFM
conda env create -f environment.yml
conda activate ehrfm-review
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt -c requirements-lock.txt
```

The environment YAML installs Python and pip; run both pip commands to install the project dependencies. Use `requirements-lock.txt` as constraints with `-c`, not as a standalone requirements file. Hospital Excel processing uses `python-calamine`.

## 2. Configure data and embeddings

Clinical data, patient-level derived files, and trained EHRFM checkpoints are not included. Obtain access to [MIMIC-III 1.4](https://physionet.org/content/mimiciii/1.4/), [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/), and [eICU 2.0](https://physionet.org/content/eicu-crd/2.0/) separately under their access requirements. Hospital inputs require the institution's authorization.

Hospital outcomes are in-hospital mortality, CRRT initiation, and delayed liberation. Hospital inputs contain exactly three label columns `[die, crrt, delayed]`; mortality covers the same hospital admission, including deaths after ICU discharge. Input events and the 48-hour landmark remain anchored to ICU admission.

The main workflow expects these canonical inputs:

| Input | Default location |
| --- | --- |
| MIMIC-III 336-hour event data | `pretrain_data/mimic3_336h.pkl` |
| MIMIC-IV 336-hour event data | `pretrain_data/mimic4_336h.pkl` |
| eICU 48-hour event data | `pretrain_data/eicu_48h.pkl` |
| Hospital events and labels | `data/renmin/renmin_v2.4.pkl` |
| Hospital ventilation intervals | `data/renmin/vent_intervals_renmin_v2.4.pkl` |

See [input schemas](docs/INPUT_FORMAT.md) and [data preparation](docs/PREPROCESSING_HANDOFF.md) before constructing inputs. The MIMIC raw-table-to-336-hour producer is not included; the matching and cache tools consume already constructed event files. The eICU builder's output also requires conversion to the canonical interface.

Obtain [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) separately under its own licence:

```bash
huggingface-cli download Qwen/Qwen3-Embedding-0.6B --revision c54f2e6e80b2d7b7de06f51cec4959f6b3e03418 --local-dir Qwen3-Embedding-0.6B
export EHRFM_EMBED_MODEL_PATH=$PWD/Qwen3-Embedding-0.6B
```

Pass `--qwen-model /path/to/Qwen3-Embedding-0.6B` to the main runner when using another location.

## 3. Inspect the experiment plan

Run commands from the repository root. The main runner previews commands by default; only `--run` executes them.

```bash
python -B scripts/review/run_experiment.py --help
python -B scripts/review/run_experiment.py --list
python -B scripts/review/run_experiment.py --unit prepare/public --dry-run
python -B scripts/review/run_experiment.py --unit pretrain/semantic_grouped/all --dry-run
```

The experiment matrix is defined in [configs/experiment_plan.json](configs/experiment_plan.json). The study workflow uses shared patient partitions with seed 67736. Hospital label budgets use the first 1/2/4/8/16/80 training folds, corresponding to 1/2/4/8/16/100%.

## 4. Prepare partitions and caches

For the public cohorts, first generate and review the cross-release matching outputs using the [MIMIC matching workflow](docs/MIMIC336_INTEGRATION.md). Export its accepted pairs to the main exclusion-list interface. Start from the original canonical inputs: do not supply an already excluded MIMIC-III file and apply the exclusion a second time.

After all required inputs are present:

```bash
python -B scripts/review/run_experiment.py --unit prepare/public --run
python -B scripts/review/run_experiment.py --unit cache/mimiciii --run
python -B scripts/review/run_experiment.py --unit cache/mimiciv --run
python -B scripts/review/run_experiment.py --unit cache/eicu --run
python -B scripts/review/run_experiment.py --unit prepare/renmin --run
```

The hospital preparation command additionally requires the hospital canonical file and the authorized time-correction configuration described in the input documentation.

Hospital patient partitions use schema 3 and protocol `v3_patient3_hospital_mortality_v2`, with output under `runtime/review/renmin_patient3_v2/`. The input SHA-256 binds partitions, checkpoint contracts, and default semantic vocabulary cache names.

Delayed-liberation checkpoint contracts also include the ventilation-interval sidecar SHA-256. Hospital classification checkpoints must match the selected inputs and partition/budget contract; pretraining backbones can initialize downstream training.

## 5. Pretrain and train downstream models

```bash
python -B scripts/review/run_experiment.py --unit pretrain/semantic_grouped/all --qwen-model ./Qwen3-Embedding-0.6B --gpus 0,1,2,3 --run
python -B scripts/review/run_experiment.py --unit downstream/main/public/mimiciii_mortality/ehrfm/all --qwen-model ./Qwen3-Embedding-0.6B --run
python -B scripts/review/run_experiment.py --unit downstream/main/renmin/renmin_mortality_time/100%/ehrfm --qwen-model ./Qwen3-Embedding-0.6B --run
python -B scripts/review/run_experiment.py --unit downstream/main/renmin/renmin_mortality_time/100%/logreg --run
```

Use `--list` to select other datasets, outcomes, budgets, or baselines. Pretraining fixes the global batch at 128, so its GPU count must divide 128. Downstream training uses batch 32 per rank; pass `--gpus 0,1,2,3,4,5` for six downstream ranks. Do not use six ranks for fixed-global-batch-128 pretraining.

Outputs default to `runtime/review/`. Select a new `--output-root` for independent runs. Use `--checkpoint` only with a checkpoint matching the selected model, pretraining arm, and partition contract.

## 6. Evaluate and compute uncertainty

Evaluate the best-validation neural checkpoint on the same patient partitions:

```bash
python -B scripts/review/run_experiment.py --unit downstream/main/renmin/renmin_mortality_time/100%/ehrfm --evaluate --gpus 0 --qwen-model ./Qwen3-Embedding-0.6B --run
python -B scripts/review/bootstrap.py --manifest /path/to/predictions_manifest.json --output /path/to/new_bootstrap_summary.json
```

Prediction files must share the same sample identities, patient-cluster identities, and labels before paired comparison. See [prediction and manifest schemas](docs/INPUT_FORMAT.md) and the [command reference](scripts/review/README.md). Hospital MLP/logistic-regression training is implemented, but its unified prediction-replay bridge is not included.

## 7. Run synthetic checks

```bash
python -B verify_release.py
PYTHONPATH=. python -B -m unittest discover -s tests -p 'test_*.py'
cd source_components/mimic336/ehrfm_pretrain
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s tests -p 'test_*.py'
```

Run the component tests from their own directory because their `dataset` modules differ from the main workflow. DDP tests need local port binding. Synthetic tests do not reproduce clinical results. Run the source-inventory check before adding local data, model files, or generated outputs.

## Documentation

- [Project structure](docs/PROJECT_STRUCTURE.md)
- [Input formats](docs/INPUT_FORMAT.md)
- [Cohort and outcome definitions](docs/CURRENT_COHORTS.md)
- [MIMIC matching and main-workflow handoff](docs/MIMIC336_INTEGRATION.md)
- [Standalone MIMIC component](source_components/mimic336/README.md)
- [Chinese clinical field names](docs/CHINESE_SCHEMA.md)

The main workflow and the standalone MIMIC component use different partition/cache contracts; do not interchange their caches or training defaults. Keep clinical inputs, matching tables, predictions, model weights, and generated outputs outside source-control commits. Third-party dependencies and embedding models remain subject to their own licences; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
