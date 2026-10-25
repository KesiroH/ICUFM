# Original Chinese schema and clinical tokens

Only runtime strings that must remain compatible with the original hospital inputs, clinical matching rules, category/semantic identities, or synthetic schema-regression fixtures retain Chinese text. Explanations are English. The English column is documentation, **not an alternative accepted input name**. No patient records are included here.

Do not replace these strings with their English explanations: column lookup, filename-prefix selection, label/leakage matching, categorical detection, feature names, or Qwen vocabulary inputs could change. Tests retain matching Chinese tokens to exercise the original interface. Unicode escaping is not used to hide or translate the original schema.

## Source Excel filenames and prefixes

Files are supplied privately under `data/renmin/raw/`. Exact filename matching or prefix-based selection is defined in `data/renmin/common.py`; no Excel files are bundled.

| Original string | English explanation |
| --- | --- |
| `非隐私信息.就诊基本信息.住院病案首页.重症监护.xlsx` | ICU cohort table from the inpatient record front page |
| `非隐私信息.就诊基本信息.死亡信息.xlsx` | Death-information table |
| `非隐私信息.就诊基本信息.药物医嘱.非药物医嘱` | Non-drug order filename prefix |
| `非隐私信息.就诊基本信息.重症护理记录.重症护理事件记录` | Intensive-care nursing-event filename prefix |
| `非隐私信息.就诊基本信息.生命体征.生命体征` | Vital-sign filename prefix |
| `非隐私信息.就诊基本信息.检验报告基本信息.检验报告明细信息.药敏检验结果` | Laboratory-report detail filename prefix, including the original susceptibility-result suffix |
| `非隐私信息.就诊基本信息.住院病案首页.手术` | Surgery/procedure filename prefix |
| `非隐私信息.就诊基本信息.药物医嘱.药物医嘱` | Medication-order filename prefix |
| `非隐私信息.就诊基本信息.诊断信息` | Diagnosis-information filename prefix |

These source names contain a provider-defined wording about nonprivate information. Retaining a filename does not certify that its clinical contents are deidentified or publicly redistributable.

## Source columns and helper keys

| Original string | English explanation |
| --- | --- |
| `患者编号` | Patient identifier; values remain private |
| `当前命中就诊次数/命中就诊总次数` | Original current-hit visit counter/total-hit visit counter field, used with patient ID to construct stay IDs |
| `进重症监护室时间` | ICU admission time |
| `出重症监护室时间` | ICU discharge time |
| `年龄（岁）` | Age in years; also the unchanged static-feature identity |
| `性别` | Gender; also an unchanged static-feature identity |
| `住院次数` | Admission count; also an unchanged static-feature identity |
| `死亡时间` | Death time |
| `医嘱名称` | Order name |
| `医嘱开始时间` | Order start time |
| `医嘱停止时间` | Order stop time |
| `护理事件` | Nursing-event column and original lookup key |
| `结果` | Nursing-event result column |
| `结果包含` | Internal matching-configuration key meaning “result contains” |
| `重症护理事件记录.时间` | Intensive-care nursing-event timestamp |
| `体征记录项目名称` | Vital-sign item name |
| `体征记录单位` | Vital-sign unit |
| `体征记录数值` | Vital-sign numerical value |
| `实际测量时间` | Actual measurement time |
| `检验子项中文名` | Original laboratory subitem name |
| `检验子项单位` | Laboratory subitem unit |
| `检验子项结果数值` | Laboratory subitem numerical result |
| `采集时间` | Sample collection time |
| `手术及操作名称` | Surgery/procedure name |
| `手术及操作日期` | Surgery/procedure date |
| `诊断名称` | Diagnosis name |
| `诊断日期` | Diagnosis date |
| `数据来源` | Source-system/type indicator |
| `药物通用名` | Generic medication name |

## Original values, categories, and normalization terms

| Original string | English explanation |
| --- | --- |
| `男性` | Original accepted male value |
| `女性` | Original accepted female value |
| `手术` | Surgery/procedure coarse category; preserve its category ID and semantic identity |
| `诊断` | Diagnosis coarse category; preserve its category ID and semantic identity |
| `药物` | Medication coarse category; preserve its category ID and semantic identity |
| `病理检查报告` | Pathology-report source excluded by the original diagnosis-cleaning rule |
| `病案首页` | Inpatient-record-front-page source suffix removed only under the original bracket-cleaning rule |
| `葡萄糖` | Glucose; original generic-name normalization input |
| `葡萄糖注射液` | Glucose injection; original normalization output |

Category keys recur in `dataset/dataloader.py`, `renmin_more_time.py`, `models/tabular_features.py`, the hospital builder, and count-feature fixtures. English categorical aliases already present in those modules are not replacements for the original keys.

## Label and nursing matching terms

These are original literal substring/equality checks, not newly proposed definitions. Compatibility plasma labeling remains in the source schema but is not used for current three-outcome stratification. The current delayed-liberation onvent definition is described in `CURRENT_COHORTS.md`.

| Original string | English explanation |
| --- | --- |
| `血浆置换` | Plasma exchange |
| `滤过` | Filtration substring used in the original CRRT order rule |
| `连续性肾脏替代治疗` | Continuous renal replacement therapy |
| `有创呼吸机辅助通气` | Invasive ventilator-assisted ventilation |
| `呼吸机(小时(含氧气))` | Original ventilator hourly-order wording, including oxygen |
| `有创无创通气` | Original nursing-event value for invasive/noninvasive ventilation |
| `有创` | Literal invasive-ventilation substring in the original result-matching rule |

## Leakage-filter vocabulary

Preserve the exact original token list and ordering, including repeated tokens across configured groups. The explanations do not broaden/narrow matching. A clinical translation is not evidence that a new English keyword would select the same records.

| Original string | English explanation |
| --- | --- |
| `连续性肾脏替代` | Continuous renal replacement substring |
| `血液滤过` | Hemofiltration |
| `血液透析` | Hemodialysis |
| `血液净化` | Blood purification |
| `血滤` | Abbreviated hemofiltration term |
| `透析滤过` | Hemodiafiltration substring |
| `血液灌流` | Hemoperfusion |
| `人工肝` | Artificial liver support |
| `透析` | Dialysis substring |
| `枸橼酸钠抗凝剂` | Sodium-citrate anticoagulant |
| `呼吸机` | Ventilator |
| `机械通气` | Mechanical ventilation |
| `有创通气` | Invasive ventilation |
| `无创通气` | Noninvasive ventilation |
| `气管插管` | Tracheal intubation |
| `气管切开` | Tracheostomy |
| `通气` | Ventilation substring |
| `萘莫司他` | Nafamostat |
| `股静脉穿刺置管术` | Femoral-vein catheterization |

The same filter also includes the plasma-exchange term above and the English token `CRRT`. These are not patient observations or evidence of a completed experiment.

## Synthetic fixture tokens and derived feature keys

The following literals appear only in hand-constructed regression examples, not private patient files. Keep them to test the unchanged Chinese categorical/numerical interface.

| Original string | English explanation |
| --- | --- |
| `心率` | Synthetic heart-rate feature |
| `次/分` | Beats/counts per minute |
| `白细胞` | Synthetic white-blood-cell feature |
| `多巴胺` | Synthetic dopamine medication |
| `阑尾切除` | Synthetic appendectomy event |
| `稀有药` | Synthetic rare-medication name |
| `男` | Synthetic male value used to test a nonnumerical input |
| `心率 次/分` | Joined numerical feature/unit identity |
| `cnt__心率 次/分__bin0` | Bin-zero count-column identity for the synthetic heart-rate input |
| `event__药物=多巴胺` | Medication-event count-column identity |
| `event__手术=阑尾切除` | Surgery-event count-column identity |
| `药物__count` | Medication coarse-category total column |
| `手术__count` | Surgery coarse-category total column |
| `event__药物=稀有药` | Rare-medication column tested for support-based exclusion |
| `cnt__性别` | Nonnumerical gender prefix tested for absence of numerical bins |
