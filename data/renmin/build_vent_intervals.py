#!/usr/bin/env python
"""Build {data_directory}/vent_intervals_{data_filename}.pkl.

Each stay maps to [(start_h, end_h), ...], relative to ICU admission.
Use the same two sources as compute_delayed_label: invasive-ventilation orders
with nonmissing, unequal start/stop times, and matching nursing events expanded
to one-hour intervals. Starts must satisfy the original ICU-window filter.
Original Chinese source fields and matching terms are intentional; see
docs/CHINESE_SCHEMA.md for English explanations.

Usage from the package root:
  python -B data/renmin/build_vent_intervals.py [data_path]
Default data_path: data/renmin/renmin_v2.4.pkl."""
import os
import pickle
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def build_vent_intervals(data_path):
    # Original source/matching strings are explained in docs/CHINESE_SCHEMA.md.
    with open(data_path, "rb") as f:
        d = pickle.load(f)
    names, intime, outtime = d["names"], d["icu_intime"], d["icu_outtime"]
    intime_map = dict(zip(names, intime))
    outtime_map = dict(zip(names, outtime))
    sid_set = set(names)

    
    non_drug = common.read_prefixed_tables(
        common.NON_DRUG_PREFIX,
        usecols=["患者编号", "当前命中就诊次数/命中就诊总次数",
                 "医嘱名称", "医嘱开始时间", "医嘱停止时间"],
        conditions=[("医嘱名称", "contains_any",
                     common.LABEL_KEYWORDS["plasma"] + common.LABEL_KEYWORDS["crrt"]
                     + common.LABEL_KEYWORDS["invasive"])])
    nursing = common.read_prefixed_tables(
        common.NURSING_PREFIX,
        usecols=["患者编号", "当前命中就诊次数/命中就诊总次数",
                 "护理事件", "结果", "重症护理事件记录.时间"],
        conditions=[("护理事件", "eq", common.NURSING_INVASIVE["护理事件"]),
                    ("结果", "contains", common.NURSING_INVASIVE["结果包含"])])

    nd = common.filter_by_keywords(non_drug.copy(), "医嘱名称",
                                   common.LABEL_KEYWORDS["invasive"])
    nd[common.ORDER_START_COL] = pd.to_datetime(nd[common.ORDER_START_COL], errors="coerce")
    nd[common.ORDER_STOP_COL] = pd.to_datetime(nd[common.ORDER_STOP_COL], errors="coerce")
    nursing[common.NURSING_TIME_COL] = pd.to_datetime(
        nursing[common.NURSING_TIME_COL], errors="coerce")

    def rel(sid, t):
        return (t - intime_map[sid]).total_seconds() / 3600.0

    iv = {}
    for sid, s, e in zip(nd["stay_id"], nd[common.ORDER_START_COL],
                         nd[common.ORDER_STOP_COL]):
        if sid not in sid_set or pd.isna(s) or pd.isna(e) or s == e:
            continue
        it, ot = intime_map[sid], outtime_map[sid]
        if s < it:
            continue
        if ot is not None and not pd.isna(ot) and s > ot:
            continue
        iv.setdefault(sid, []).append((rel(sid, s), rel(sid, e)))
    for sid, t in zip(nursing["stay_id"], nursing[common.NURSING_TIME_COL]):
        if sid not in sid_set or pd.isna(t):
            continue
        it, ot = intime_map[sid], outtime_map[sid]
        if t < it:
            continue
        if ot is not None and not pd.isna(ot) and t > ot:
            continue
        h = rel(sid, t)
        iv.setdefault(sid, []).append((h, h + 1.0))

    out = {nm: iv[nm] for nm in names if nm in iv}
    stem = os.path.splitext(os.path.basename(data_path))[0]
    target = os.path.join(os.path.dirname(os.path.abspath(data_path)),
                          f"vent_intervals_{stem}.pkl")
    with open(target, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Wrote sidecar: {target} ({len(out)} stays with ventilation intervals)")
    return target


if __name__ == "__main__":
    build_vent_intervals(sys.argv[1] if len(sys.argv) > 1
                         else "data/renmin/renmin_v2.4.pkl")
