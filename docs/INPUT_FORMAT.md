# Input formats

Events have the form `(time_hours, feature_name, value, unit)`. Numerical values use training-fitted decile bins. Categorical events have `unit=None` and a concept-string value. Clinical inputs and patient-level derived files are not distributed.

## Public canonical files

Top-level `x / y / name / offsets` are patient-aligned. `x[patient][stay]` is an event sequence; `y[patient][stay]` includes duration and in-hospital mortality at positions 0/1. `name` stores patient identifiers and `offsets` the relative admission times among a patient's stays. Preserve source metadata and time origins.

Default inputs are `pretrain_data/mimic3_336h.pkl`, `pretrain_data/mimic4_336h.pkl`, and `pretrain_data/eicu_48h.pkl`. MIMIC-III and MIMIC-IV event times are relative to hospital admission, and their duration field stores hospital length of stay. eICU event times are relative to ICU admission. The full official-MIMIC-table-to-336-hour producer is not included.

Preparation requires `reusable_exclusion_list/mimiciii_excluded_2594_subject_ids.txt` and `mimiciii_excluded_2594_pairs.csv`. Generate reviewed matching outputs with `source_components/mimic336/ehrfm_pretrain/match_mimic_patients.py`, then export them with `scripts/review/export_mimic_exclusions.py`. The exporter checks one-to-one high-confidence matches, the study count, and the four source hashes; it previews by default and refuses existing output directories. See [matching instructions](MIMIC336_INTEGRATION.md).

Apply global exclusion only once to the original canonical MIMIC-III input. Main-workflow schema-1 partitions bind source hashes, patient order, and seed 67736; its compact caches reuse those members.

The eICU builder reads `data/eICU/eICU/raw/` and writes `data/eICU/eICU/quads_data_v3.pkl`. Its conversion to the required canonical `pretrain_data/eicu_48h.pkl` interface must be supplied separately.

## Hospital canonical file

Top-level `x / y / names / icu_intime / icu_outtime / death_time_steps / crrt_events / crrt_time_steps` are stay-aligned. Labels are exactly `[die, crrt, delayed]`: in-hospital mortality, CRRT initiation, and delayed liberation at columns 0/1/2. All three columns participate in patient-level stratification. A patient's stays always share one partition and training fold.

In-hospital mortality is determined by the death-information record associated with the same patient and visit. A valid death time gives 1, no death record gives 0, and a death record with no parseable time gives a missing label. Death times are not bounded by ICU discharge; their offsets remain relative to ICU admission.

Hospital partitions use schema 3 and protocol `v3_patient3_hospital_mortality_v2`. Partitions and checkpoint contracts bind the canonical input SHA-256, label/sample identity, patient partitions, and label budget. Default semantic vocabulary caches include the canonical input SHA-256 in their filename.

Delayed-liberation checkpoint contracts additionally bind the ventilation-interval sidecar SHA-256, which determines the landmark cohort and labels.

The canonical path is `data/renmin/renmin_v2.4.pkl`; the ventilation sidecar is `vent_intervals_renmin_v2.4.pkl` beside it. Hospital Excel files belong in `data/renmin/raw/`. Preserve their original Chinese filename prefixes, column names, keywords, and category keys; see [CHINESE_SCHEMA.md](CHINESE_SCHEMA.md).

Set `ICUFM_INTIME_REPAIRS_PATH` to the authorized correction JSON. It must contain exactly the top-level fields `schema_version=1` and `repairs`; `repairs` must contain exactly one correction with `stay_id / old_intime / new_intime`. Times must be parseable timezone-naive strings. Actual correction values must come from the authorized source records; an empty repair list is rejected.

```bash
export ICUFM_INTIME_REPAIRS_PATH=/path/to/renmin_intime_repairs.json
python -B data/renmin/process_data.py --window full
python -B data/renmin/process_label.py
python -B data/renmin/align.py --x_path data/renmin/x_data_full.pkl --out data/renmin/renmin_v2.4.pkl --impute_out_last_event
python -B data/renmin/build_vent_intervals.py
```

## Predictions and statistical manifests

Each prediction NPZ must contain exactly the equal-length one-dimensional numerical arrays `labels / scores / sample_ids / cluster_ids`. Labels are binary, scores are positive-class probabilities, sample IDs identify stays, and cluster IDs identify patients. Compared models must use identical sample/label ordering. These remain patient-level derived files even when the identifiers are integer aliases.

The bootstrap JSON contains a `cohorts` array. Each entry has a unique `cohort_id`, a `tables` mapping from model name to NPZ path, and `pairs` of `[pair_id, target_model, comparator_model]`. Paths are relative to the manifest. Shared seeds and sample counts alone do not establish identity alignment.

`configs/statistics_inputs.json` provides relative-path defaults without patient data. Adjust them to the authorized analysis environment. Cache sidecars bind data, partitions, and cache hashes; do not substitute manuscript summary values for model predictions.
