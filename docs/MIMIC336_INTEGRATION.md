# MIMIC matching and workflow handoff

`source_components/mimic336/` provides conservative cross-release patient matching (`match_mimic_patients.py`), MIMIC-III overlap-exclusion validation/filtering (`filter_mimiciii_overlaps.py`), and synthetic regression tests. It consumes already constructed 336-hour canonical event files, not official raw MIMIC tables.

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

Use `--run` only after configuring all required canonical inputs, including eICU. Apply exclusion exactly once to the original MIMIC-III canonical input; do not feed an already filtered derivative into main preparation.

## Test the interfaces

```bash
python -B -m unittest discover -s tests -p 'test_mimic336_integration.py' -v
cd source_components/mimic336/ehrfm_pretrain
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s tests -p 'test_*.py' -v
```

Run the component tests from their own directory to resolve local imports. See the [component instructions](../source_components/mimic336/README.md) for direct matching and overlap-filtering commands.
