# Current cohort protocol

## Public databases

| Database | Canonical input | Pretraining window | Downstream task |
| --- | --- | --- | --- |
| MIMIC-III v1.4 | mimic3_336h_dedup2594_no_untimed_icd.pkl | First 336h after hospital admission | Hospital duration >=48h; first 48h inputs predict in-hospital mortality |
| MIMIC-IV v3.1 | mimic4_336h_no_untimed_icd.pkl | First 336h after hospital admission | Same definition |
| eICU v2.0 | eicu_48h.pkl | At most 48h after ICU admission | In-hospital mortality; no extra survival/continued-ICU-through-48h requirement |

Globally exclude 2594 cross-release matched patients from MIMIC-III before partitioning and retain MIMIC-IV records. Build shared seed-67736 patient partitions, remove the specified untimed ICD events, and rebind the same members to cleaned data. Pretraining and downstream use these explicit approximately 80/10/10 patient partitions; no patient crosses partitions. Public tasks use all labels, not stay-budget folds. Minimum inputs: 5 events; maximum: 1024.

## Hospital

The canonical filename `data/renmin/renmin_v2.4.pkl` is an input interface, not retention of a v2.4 experiment. The current partition protocol is `v3_preview_patient3_v1` with seed 67736. Only source label columns 0/2/3 participate in three-outcome patient-OR stratification. Training patients are assigned to 80 mutually exclusive folds. Budgets use the first 1/2/4/8/16/80 folds, keeping all stays of a patient together.

| Task | Definition |
| --- | --- |
| ICU mortality | ICU duration >=48h, no death before 48h; input t<48h |
| CRRT initiation | ICU duration >=48h, no target CRRT before 48h; input t<48h |
| Delayed liberation | ICU duration >=48h, invasively ventilated with unresolved outcome at 48h; positive when ventilation span >=168h; input t<48h |

Fit bins on the full eligible task training partition only, then keep them fixed across budgets, validation, and test. Hospital checkpoints encode the partition/budget contract, validated at final evaluation; old four-label/stay-fold artifacts are rejected. Results are in the article/Supplementary Information, not this source package.
