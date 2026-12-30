# Current cohort protocol

## Public databases

| Database | Canonical input | Pretraining window | Downstream task |
| --- | --- | --- | --- |
| MIMIC-III v1.4 | mimic3_336h_dedup2594_no_untimed_icd.pkl | First 336 h after hospital admission | Hospital stay duration ≥48 h; inputs from the first 48 h after hospital admission predict in-hospital mortality |
| MIMIC-IV v3.1 | mimic4_336h_no_untimed_icd.pkl | First 336 h after hospital admission | Same definition |
| eICU v2.0 | eicu_48h.pkl | At most 48h after ICU admission | In-hospital mortality; no extra survival/continued-ICU-through-48h requirement |

Globally exclude 2594 cross-release matched patients from MIMIC-III before partitioning and retain MIMIC-IV records. Build shared seed-67736 patient partitions, remove the specified untimed ICD events, and rebind the same members to cleaned data. Pretraining and downstream use these explicit approximately 80/10/10 patient partitions; no patient crosses partitions. Public tasks use all labels, not stay-budget folds. Minimum inputs: 5 events; maximum: 1024.

For MIMIC-III and MIMIC-IV, hospital admission is the time origin for both windows; the unit of analysis remains the ICU stay. The public runner uses the event times and hospital-stay duration stored in the input and does not apply a separate early-death exclusion.

## Hospital

The canonical input is `data/renmin/renmin_v2.4.pkl` with exactly three label columns `[die, crrt, delayed]`. The partition protocol is `v3_patient3_hospital_mortality_v2`, schema 3, with seed 67736. Columns 0/1/2 participate in three-outcome patient-OR stratification. Training patients are assigned to 80 mutually exclusive folds. Budgets use the first 1/2/4/8/16/80 folds, keeping all stays of a patient together.

| Task | Definition |
| --- | --- |
| In-hospital mortality | Death during the same hospital admission, including after ICU discharge; ICU duration >=48h, no death before 48h; input t<48h relative to ICU admission |
| CRRT initiation | ICU duration >=48h, no target CRRT before 48h; input t<48h |
| Delayed liberation | ICU duration >=48h, invasively ventilated with unresolved outcome at 48h; positive when ventilation span >=168h; input t<48h |

Fit bins on the full eligible task training partition only, then keep them fixed across budgets, validation, and test. Hospital checkpoints encode the canonical input hash and partition/budget contract, validated at final evaluation. Results are in the article/Supplementary Information, not this source package.
