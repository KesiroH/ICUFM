# MIMIC matching and workflow handoff

The standalone component contains cross-release patient matching, MIMIC-III overlap filtering, event loaders, compact-cache construction, pretraining, and synthetic tests. It consumes already constructed 336-hour event files, not official raw MIMIC tables.

## Choose the correct workflow

| Path | Partitions and training configuration |
| --- | --- |
| Main workflow: `scripts/review/run_experiment.py` | Explicit shared patient partitions; seed 67736; post-cleaning, partition-bound caches; semantic/identifier/matched-eventwise controls |
| Standalone component: `source_components/mimic336/ehrfm_pretrain/` | Reads an index permutation and slices 80/10/10 membership; standalone shell runner uses seed 3407; different cache and CLI contracts |

Do not replace the main workflow's partitions or caches with those of the standalone component. Its pre-cleaning event-count checks also use a different stage of processing from the main cleaned analytical cohort.

## Match and export for the main workflow

Start from the repository root. Set the index paths to the files aligned with the original canonical inputs, and use a new matching-output directory.

```bash
M336_REPORT_DIR=/path/to/new_matching_output
M336_III_INDEX=/path/to/mimic3_data_index.pkl
M336_IV_INDEX=/path/to/mimic4_data_index.pkl
python -B source_components/mimic336/ehrfm_pretrain/match_mimic_patients.py --mimiciii-pkl pretrain_data/mimic3_336h.pkl --mimiciii-index $M336_III_INDEX --mimiciv-pkl pretrain_data/mimic4_336h.pkl --mimiciv-index $M336_IV_INDEX --report-dir $M336_REPORT_DIR
python -B scripts/review/export_mimic_exclusions.py --matches $M336_REPORT_DIR/high_confidence_matches.csv --match-summary $M336_REPORT_DIR/match_summary.json --mimiciii-pkl pretrain_data/mimic3_336h.pkl --mimiciii-index $M336_III_INDEX --mimiciv-pkl pretrain_data/mimic4_336h.pkl --mimiciv-index $M336_IV_INDEX --dry-run
```

Matching writes patient identifiers and pair tables. Review them before replacing the exporter's `--dry-run` with `--run`. The exporter enforces 2594 one-to-one high-confidence pairs and validates the four input hashes. It copies the accepted pair CSV and writes the exclusion list and export sidecar to a new `reusable_exclusion_list/` directory; it refuses to overwrite existing output directories.

The exporter does not unpickle clinical data, filter patients, build partitions, or train models. Matching summary/input hashes support input consistency, not authentication of any historical result.

Continue with the main workflow:

```bash
python -B scripts/review/run_experiment.py --unit prepare/public --dry-run
python -B scripts/review/run_experiment.py --unit cache/mimiciii --dry-run
python -B scripts/review/run_experiment.py --unit cache/mimiciv --dry-run
```

Use `--run` only after configuring all required canonical inputs, including eICU. Apply exclusion exactly once to the original MIMIC-III canonical input; do not feed an already filtered component derivative into main preparation.

## Test the interfaces

```bash
python -B -m unittest discover -s tests -p 'test_mimic336_integration.py' -v
cd source_components/mimic336/ehrfm_pretrain
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s tests -p 'test_*.py' -v
```

Run component tests from their own directory to resolve their own `dataset` modules. See the [component instructions](../source_components/mimic336/README.md) for its separate filtering/cache/training commands.
