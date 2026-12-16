# MIMIC 336-hour matching and overlap-filtering component

This directory contains conservative cross-release MIMIC-III/MIMIC-IV patient matching (`match_mimic_patients.py`), audited MIMIC-III overlap filtering/validation (`filter_mimiciii_overlaps.py`), and synthetic tests. For the main ICUFM experiment workflow and exclusion-list handoff, see [MIMIC336_INTEGRATION.md](../../docs/MIMIC336_INTEGRATION.md).

## Requirements and inputs

The matching and overlap-validation modules use only the Python standard library (Python >= 3.10); see [requirements.txt](requirements.txt).

Prepare canonical 336-hour event PKLs and their aligned patient-index files. The full official-raw-table-to-336-hour producer is not included. No clinical inputs, matching tables, or patient identifiers are distributed.

## Match and filter

Enter the component's `ehrfm_pretrain/` directory and configure existing inputs and a new output location:

```bash
cd source_components/mimic336/ehrfm_pretrain
M336_DATA_ROOT=/path/to/canonical_336h_data
M336_OUTPUT_ROOT=/path/to/new_component_outputs
mkdir -p $M336_OUTPUT_ROOT
python match_mimic_patients.py --mimiciii-pkl $M336_DATA_ROOT/mimic3_336h.pkl --mimiciii-index $M336_DATA_ROOT/mimic3_data_index.pkl --mimiciv-pkl $M336_DATA_ROOT/mimic4_336h.pkl --mimiciv-index $M336_DATA_ROOT/mimic4_data_index.pkl --report-dir $M336_OUTPUT_ROOT/matching
python filter_mimiciii_overlaps.py --source-pkl $M336_DATA_ROOT/mimic3_336h.pkl --source-index $M336_DATA_ROOT/mimic3_data_index.pkl --mimiciv-pkl $M336_DATA_ROOT/mimic4_336h.pkl --mimiciv-index $M336_DATA_ROOT/mimic4_data_index.pkl --exclusions-csv $M336_OUTPUT_ROOT/matching/high_confidence_matches.csv --match-summary $M336_OUTPUT_ROOT/matching/match_summary.json --output-pkl $M336_OUTPUT_ROOT/mimic3_336h_non_overlap.pkl --output-index $M336_OUTPUT_ROOT/mimic3_data_index_non_overlap.pkl --provenance $M336_OUTPUT_ROOT/mimic3_non_overlap_provenance.json --expected-count 2594
```

Use paths without spaces for these shell examples, or quote the expanded paths. Review accepted matches before exporting or filtering. To feed the main ICUFM workflow (`scripts/review/run_experiment.py`), export reviewed matches from `match_mimic_patients.py` using `scripts/review/export_mimic_exclusions.py` rather than passing an already filtered PKL into main preparation. The 2594-patient check is study-specific; matching does not guarantee that count for arbitrary input cohorts. Source PKL/index order must remain identical between matching and filtering. Generated matching/provenance files contain patient-level information and must not be committed.

## Tests

Run from this component's `ehrfm_pretrain/` directory:

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s tests -p 'test_*.py' -v
```

These are synthetic tests; they do not run clinical matching, training, or inference.
