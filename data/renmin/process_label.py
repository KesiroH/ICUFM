"""Read hospital label-source Excel files and write y_data.pkl.

The compatibility labels are die, plasma, crrt, and delayed. Use the full ICU
window and original clinical matching rules from common.py. Missing discharge
can make the mortality label None, to be handled by alignment. The original
delayed label uses ventilation span >7 days; downstream onvent labeling is
separately defined. Only labels 0/2/3 enter the current stratification.
See docs/CHINESE_SCHEMA.md for preserved Chinese fields and matching terms.

Run from the package root:
  python -B data/renmin/process_label.py
Output: data/renmin/y_data.pkl with stay-level label data and source descriptions."""
import os

import common


def _patient(sid):
    return str(sid).rsplit("_", 1)[0]


def _print_label_stats(y_dict):
    n_stay = len(y_dict)
    n_patient = len({_patient(s) for s in y_dict})
    print("\n" + "=" * 60)
    print("  Label counts (stays / patients)")
    print("=" * 60)
    print(f"  Cohort totals: stay_id={n_stay:,}  patient={n_patient:,}")
    any_pos = set()
    for key in common.LABEL_ORDER:
        pos = [s for s, v in y_dict.items() if v[key] == 1]
        none = [s for s, v in y_dict.items() if v[key] is None]
        any_pos.update(pos)
        pos_pat = len({_patient(s) for s in pos})
        line = (f"  [{key:<8}] positive stay_id={len(pos):>6,} "
                f"({len(pos)/n_stay*100:>5.2f}%)  patient={pos_pat:>6,}")
        if none:
            line += f"   None(to be excluded by alignment)={len(none):,}"
        print(line)
    any_pat = len({_patient(s) for s in any_pos})
    print(f"  Any positive: stay_id={len(any_pos):,}  patient={any_pat:,}")
    print("=" * 60)


def main():
    rec = common.ProcessingRecord()
    schema = common.SourceSchema()
    SECTION = "Y(process_label.py)"

    print("Loading the original ICU cohort table ...")
    cohort = common.load_cohort(rec=rec)
    schema.add(SECTION, common.COHORT_FILE,
               ["患者编号", "当前命中就诊次数/命中就诊总次数",
                "进重症监护室时间", "出重症监护室时间", "年龄（岁）", "性别", "住院次数"],
               "stay_id / ICU window")

    print("Reading death information ...")
    death = common.read_single_table(common.DEATH_FILE)
    schema.add(SECTION, common.DEATH_FILE,
               ["患者编号", "当前命中就诊次数/命中就诊总次数", "死亡时间"], "die")

    print("Reading non-drug orders, prefiltered by original label keywords ...", flush=True)
    
    non_drug_keywords = (common.LABEL_KEYWORDS["plasma"]
                         + common.LABEL_KEYWORDS["crrt"]
                         + common.LABEL_KEYWORDS["invasive"])
    non_drug = common.read_prefixed_tables(
        common.NON_DRUG_PREFIX,
        usecols=["患者编号", "当前命中就诊次数/命中就诊总次数",
                 "医嘱名称", "医嘱开始时间", "医嘱停止时间"],
        conditions=[("医嘱名称", "contains_any", non_drug_keywords)])
    schema.add(SECTION, common.NON_DRUG_PREFIX + " (*).xlsx",
               ["患者编号", "当前命中就诊次数/命中就诊总次数",
                "医嘱名称", "医嘱开始时间", "医嘱停止时间"],
               "plasma / crrt / delayed (order source)")

    print("Reading nursing events, filtered for invasive ventilation ...", flush=True)
    nursing = common.read_prefixed_tables(
        common.NURSING_PREFIX,
        usecols=["患者编号", "当前命中就诊次数/命中就诊总次数",
                 "护理事件", "结果", "重症护理事件记录.时间"],
        conditions=[("护理事件", "eq", common.NURSING_INVASIVE["护理事件"]),
                    ("结果", "contains", common.NURSING_INVASIVE["结果包含"])])
    schema.add(SECTION, common.NURSING_PREFIX + " (*).xlsx",
               ["患者编号", "当前命中就诊次数/命中就诊总次数",
                "护理事件", "结果", "重症护理事件记录.时间"],
               "delayed (nursing source)")

    print("Computing die / plasma / crrt / delayed labels ...")
    die = common.compute_die_labels(cohort, death)
    plasma = common.compute_treatment_label(non_drug, cohort, common.LABEL_KEYWORDS["plasma"])
    crrt = common.compute_treatment_label(non_drug, cohort, common.LABEL_KEYWORDS["crrt"])
    delayed = common.compute_delayed_label(non_drug, nursing, cohort)

    print("Computing death and CRRT event times ...")
    death_time_steps = common.compute_death_time_steps(cohort, death)
    crrt_events = common.compute_crrt_time_steps(non_drug, cohort)
    crrt_time_steps = common.compute_treatment_event_steps(
        non_drug, cohort, common.LABEL_KEYWORDS["crrt"])

    y_dict = {
        sid: {
            "die": die.get(sid),
            "plasma": plasma.get(sid, 0),
            "crrt": crrt.get(sid, 0),
            "delayed": delayed.get(sid, 0),
        }
        for sid in cohort["stay_id"]
    }

    _print_label_stats(y_dict)

    out_path = os.path.join(common.CACHE_DIR, "y_data.pkl")
    common.save_pkl({
        "data": y_dict,
        "death_time_steps": death_time_steps,
        "crrt_events": crrt_events,
        "crrt_time_steps": crrt_time_steps,
        "sources": schema.entries,
    }, out_path)
    print(f"\nSaved y_data.pkl: {out_path}  ({len(y_dict):,} stay_id)")

    rec.print_report()


if __name__ == "__main__":
    main()
