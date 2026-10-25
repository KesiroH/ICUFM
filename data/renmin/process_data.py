"""Read hospital feature Excel files and aggregate events into 0.1-hour buckets.

Default --window 48 keeps [ICU admission, admission+48h); --window full uses
the full ICU window, with no upper bound when discharge is missing. Numerical
values in a bucket are averaged; categorical names are deduplicated and joined
with +. Static events are age, gender, and admission count at t=0. Numerical
features use min patient sampling rate 0.1, categorical features 0.0005.
Original Chinese fields, category keys, and clinical matching strings are
retained; English explanations are in docs/CHINESE_SCHEMA.md.

Run from the package root:
  python -B data/renmin/process_data.py --window full
Output: data/renmin/x_data_full.pkl (default 48h mode: x_data.pkl)."""
import argparse
import os
from collections import defaultdict

import common

WINDOW_HOURS = 48
NUMERIC_MIN_RATE = 0.1      
CATEGORICAL_MIN_RATE = 0.0005  


def _patient(sid):
    return str(sid).rsplit("_", 1)[0]


def _merge_quads(x_dict, quads_by_stay):
    for sid, quads in quads_by_stay.items():
        x_dict[sid].extend(quads)


def _log_category(rec, name, raw_df, quads_by_stay, leak_removed=None,
                  window_hours=WINDOW_HOURS):
    label = (f"Window [0,{window_hours}h) + 0.1h buckets" if window_hours is not None
             else "full ICU window + 0.1h buckets")
    rec.start(name, raw_df, criteria=label)
    n_quads = sum(len(v) for v in quads_by_stay.values())
    covered = [s for s, v in quads_by_stay.items() if v]
    rec.note(name, "quad count", f"{n_quads:,}")
    rec.note(name, "covered stay_id", f"{len(covered):,}")
    rec.note(name, "covered patients", f"{len({_patient(s) for s in covered}):,}")
    if leak_removed is not None:
        rec.note(name, "removed leakage rows", f"{leak_removed:,}")


def _drop_leakage(df):
    """Drop categorical names matching the original leakage keywords; return filtered rows and removal count."""
    if not len(df):
        return df, 0
    mask = df["_name"].map(common.is_leakage_name)
    return df[~mask].copy(), int(mask.sum())


def _print_x_stats(x_dict, cohort):
    n_stay = len(x_dict)
    total_quads = sum(len(v) for v in x_dict.values())
    dyn = [s for s, q in x_dict.items()
           if any(t[1] not in common.STATIC_FEATURE_NAMES for t in q)]
    print("\n" + "=" * 60)
    print("  X summary")
    print("=" * 60)
    print(f"  Cohort stays: {len(cohort):,}")
    print(f"  Stays with X: {n_stay:,}  (with dynamic events: {len(dyn):,})")
    print(f"  Total quads: {total_quads:,}  mean/stay: {total_quads/max(n_stay,1):.1f}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Clean X features in a fixed 48h or full ICU window")
    parser.add_argument("--window", choices=["48", "full"], default="48",
                        help="48=first 48h after ICU admission (default); full=entire ICU stay, bounded by discharge")
    parser.add_argument("--out", default=None,
                        help="Output PKL path (default x_data.pkl; full mode x_data_full.pkl)")
    args = parser.parse_args()
    window_hours = WINDOW_HOURS if args.window == "48" else None
    out_name = args.out or os.path.join(
        common.CACHE_DIR, "x_data.pkl" if args.window == "48" else "x_data_full.pkl")
    print(f"Window mode: {args.window}  Output: {out_name}")

    rec = common.ProcessingRecord()
    schema = common.SourceSchema()
    SECTION = "X(process_data.py)"

    print("Loading the original ICU cohort table ...")
    cohort = common.load_cohort(rec=rec)
    schema.add(SECTION, common.COHORT_FILE,
               ["患者编号", "当前命中就诊次数/命中就诊总次数",
                "进重症监护室时间", "出重症监护室时间", "年龄（岁）", "性别", "住院次数"],
               "stay_id / window anchor / static features")

    x_dict = defaultdict(list)

    
    _merge_quads(x_dict, common.build_static_quads(cohort))

    
    print("Reading vital signs from matching files ...", flush=True)
    vital = common.read_prefixed_tables(
        common.VITAL_PREFIX,
        usecols=["患者编号", "当前命中就诊次数/命中就诊总次数",
                 "体征记录项目名称", "体征记录单位", "体征记录数值", "实际测量时间"])
    vital_quads = common.aggregate_numeric_quads(
        vital, cohort, time_col="实际测量时间",
        feature_col="体征记录项目名称", unit_col="体征记录单位", value_col="体征记录数值",
        window_hours=window_hours, min_sampling_rate=NUMERIC_MIN_RATE)
    _merge_quads(x_dict, vital_quads)
    _log_category(rec, "vital signs", vital, vital_quads, window_hours=window_hours)
    schema.add(SECTION, common.VITAL_PREFIX + " (*).xlsx",
               ["体征记录项目名称", "体征记录单位", "体征记录数值", "实际测量时间"],
               "numerical features (sampling rate >=10%)")

    
    print("Reading laboratory tables ...", flush=True)
    lab = common.read_prefixed_tables(
        common.LAB_PREFIX,
        usecols=["患者编号", "当前命中就诊次数/命中就诊总次数",
                 "检验子项中文名", "检验子项单位", "检验子项结果数值", "采集时间"])
    lab_quads = common.aggregate_numeric_quads(
        lab, cohort, time_col="采集时间",
        feature_col="检验子项中文名", unit_col="检验子项单位", value_col="检验子项结果数值",
        window_hours=window_hours, min_sampling_rate=NUMERIC_MIN_RATE)
    _merge_quads(x_dict, lab_quads)
    _log_category(rec, "laboratory", lab, lab_quads, window_hours=window_hours)
    schema.add(SECTION, common.LAB_PREFIX + " (*).xlsx",
               ["检验子项中文名", "检验子项单位", "检验子项结果数值", "采集时间"],
               "numerical features (sampling rate >=10%)")

    
    print("Reading surgery tables ...", flush=True)
    surg = common.read_prefixed_tables(
        common.SURGERY_PREFIX,
        usecols=["患者编号", "当前命中就诊次数/命中就诊总次数", "手术及操作名称", "手术及操作日期"])
    surg_leak = 0
    if len(surg):
        surg["_name"] = surg["手术及操作名称"].astype(str).str.strip()
        surg = surg[surg["_name"].ne("") & surg["手术及操作名称"].notna()]
        surg, surg_leak = _drop_leakage(surg)   
    surg_quads = common.aggregate_categorical_quads(
        surg, cohort, time_col="手术及操作日期", name_col="_name",
        category="手术", window_hours=window_hours,
        min_sampling_rate=CATEGORICAL_MIN_RATE) if len(surg) else {}
    _merge_quads(x_dict, surg_quads)
    _log_category(rec, "手术", surg, surg_quads, leak_removed=surg_leak,
                  window_hours=window_hours)
    schema.add(SECTION, common.SURGERY_PREFIX + " (*).xlsx",
               ["手术及操作名称", "手术及操作日期"], "categorical surgery features; leakage names removed")

    
    print("Reading diagnosis tables ...", flush=True)
    diag = common.read_prefixed_tables(
        common.DIAGNOSIS_PREFIX,
        usecols=["患者编号", "当前命中就诊次数/命中就诊总次数",
                 "诊断名称", "诊断日期", "数据来源"])
    diag_leak = 0
    diag_path_removed = 0
    if len(diag):
        
        before = len(diag)
        diag = diag[diag["数据来源"] != common.DIAG_NOISE_SOURCE]
        diag_path_removed = before - len(diag)
        
        diag["_name"] = diag["诊断名称"].apply(common.clean_diagnosis_name)
        diag = diag[diag["_name"].notna()]
        diag, diag_leak = _drop_leakage(diag)   
    diag_quads = common.aggregate_categorical_quads(
        diag, cohort, time_col="诊断日期", name_col="_name",
        category="诊断", window_hours=window_hours,
        min_sampling_rate=CATEGORICAL_MIN_RATE) if len(diag) else {}
    _merge_quads(x_dict, diag_quads)
    _log_category(rec, "诊断", diag, diag_quads, leak_removed=diag_leak,
                  window_hours=window_hours)
    rec.note("诊断", "removed pathology-source rows", f"{diag_path_removed:,}")
    schema.add(SECTION, common.DIAGNOSIS_PREFIX + " (*).xlsx",
               ["诊断名称", "诊断日期", "数据来源"],
               "categorical diagnosis features; exclude pathology/composite entries, strip noise brackets, length<=50, remove leakage")

    
    print("Reading medication tables ...", flush=True)
    drug = common.read_prefixed_tables(
        common.DRUG_PREFIX,
        usecols=["患者编号", "当前命中就诊次数/命中就诊总次数", "药物通用名", "医嘱开始时间"])
    drug_leak = 0
    if len(drug):
        drug["_name"] = drug["药物通用名"].apply(common.clean_drug_generic_name)
        drug = drug[drug["_name"].notna()]
        drug, drug_leak = _drop_leakage(drug)   
    drug_quads = common.aggregate_categorical_quads(
        drug, cohort, time_col="医嘱开始时间", name_col="_name",
        category="药物", window_hours=window_hours,
        min_sampling_rate=CATEGORICAL_MIN_RATE) if len(drug) else {}
    _merge_quads(x_dict, drug_quads)
    _log_category(rec, "药物", drug, drug_quads, leak_removed=drug_leak,
                  window_hours=window_hours)
    schema.add(SECTION, common.DRUG_PREFIX + " (*).xlsx",
               ["药物通用名", "医嘱开始时间"], "categorical medication features; leakage names removed")

    
    x_out = {sid: sorted(quads, key=lambda q: q[0]) for sid, quads in x_dict.items()}

    _print_x_stats(x_out, cohort)

    out_path = out_name
    common.save_pkl({"data": x_out, "sources": schema.entries}, out_path)
    print(f"\nSaved X data: {out_path}  ({len(x_out):,} stay_id)")

    rec.print_report()


if __name__ == "__main__":
    main()
