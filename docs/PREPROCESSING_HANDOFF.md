# Data preparation and prerequisites

## MIMIC inputs

The matching, cleaning, and cache code consumes canonical event files covering the first 336 hours after hospital admission. The repository does not include the complete producer that converts official MIMIC-III 1.4 and MIMIC-IV 3.1 raw tables into these files. Do not substitute a 48-hour extractor by changing only its window constant.

To supply compatible canonical files, preserve the study's field/item selection, units, categorical values, cohort filters, hospital-admission time origin, window boundaries, and label definitions. The expected `x / y / name / offsets` interface is described in [INPUT_FORMAT.md](INPUT_FORMAT.md).

Once canonical files and matching index files are available:

1. Run the cross-release matcher on the original canonical files and their aligned indices.
2. Review the accepted pair table and export the main workflow's exclusion ID list and pair CSV.
3. Run main-workflow preparation to apply exclusion, create seed-67736 patient partitions, clean untimed ICD events, and preserve the same patient membership.
4. Build the partition-bound compact caches before pretraining.

Exact commands and the distinction from the standalone component are in [MIMIC336_INTEGRATION.md](MIMIC336_INTEGRATION.md). The fixed 2594-pair check is a study-specific validation condition, not a guarantee for arbitrary inputs. Keep matching tables, signatures, identifiers, and generated provenance outside source control.

## eICU inputs

`data/eICU/build_eicu.py` reads `data/eICU/eICU/raw/` and writes `data/eICU/eICU/quads_data_v3.pkl`. A conversion to the canonical `pretrain_data/eicu_48h.pkl` interface is required separately; the existing builder's output is not automatically interchangeable with that file.

## Hospital inputs

Use the original authorized Excel schemas and correction values. Follow the hospital construction commands in the input-format documentation, then run `prepare/renmin` through the main experiment runner. Preserve patient-level partitioning, outcome semantics, and the ventilation sidecar. The repository does not grant access to hospital records.

## Evaluation prerequisites

Training, checkpoint inference, and statistical comparison must refer to the same inputs, partitions, and task definitions. Hospital MLP/LR training and model saving are provided, but their unified prediction-replay bridge is not connected. Source checks and synthetic tests do not replace full clinical workflow execution.
