"""Shared Renmin ICU preprocessing: cohort loading, stay IDs, ICU windows,
0.1-hour aggregation, records/stays/patients processing reports, PKL I/O,
and source-schema descriptions. Original Chinese input fields and clinical
matching terms are intentional; see docs/CHINESE_SCHEMA.md."""
import hashlib
import math
import os
import pickle
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

EXCEL_ENGINE = "calamine"  # Requires python-calamine; do not substitute another engine.
READ_JOBS = 4  # Parallel Excel-reader processes.

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(SCRIPT_DIR, "raw")
CACHE_DIR = SCRIPT_DIR
# Original hospital filenames/columns: see docs/CHINESE_SCHEMA.md for English meanings.
COHORT_FILE = "非隐私信息.就诊基本信息.住院病案首页.重症监护.xlsx"
DEATH_FILE = "非隐私信息.就诊基本信息.死亡信息.xlsx"
NON_DRUG_PREFIX = "非隐私信息.就诊基本信息.药物医嘱.非药物医嘱"
NURSING_PREFIX = "非隐私信息.就诊基本信息.重症护理记录.重症护理事件记录"
VITAL_PREFIX = "非隐私信息.就诊基本信息.生命体征.生命体征"
LAB_PREFIX = "非隐私信息.就诊基本信息.检验报告基本信息.检验报告明细信息.药敏检验结果"
SURGERY_PREFIX = "非隐私信息.就诊基本信息.住院病案首页.手术"
DRUG_PREFIX = "非隐私信息.就诊基本信息.药物医嘱.药物医嘱"
DIAGNOSIS_PREFIX = "非隐私信息.就诊基本信息.诊断信息"

STAY_ID_PATIENT_COL = "患者编号"
STAY_ID_VISIT_COL = "当前命中就诊次数/命中就诊总次数"

ICU_IN_COL = "进重症监护室时间"
ICU_OUT_COL = "出重症监护室时间"

COHORT_REQUIRED_COLS = [ICU_IN_COL, "年龄（岁）", "性别", "住院次数"]
VALID_GENDERS = ["男性", "女性"]
MAX_AGE = 140  


def _load_intime_repairs():
    """Read the original controlled ICU-admission-time repair; fail if it is absent."""
    import json

    path = os.environ.get("ICUFM_INTIME_REPAIRS_PATH") or os.environ.get("EHRFM_INTIME_REPAIRS_PATH")
    if not path:
        raise RuntimeError(
            "Hospital preprocessing requires the original controlled ICU-admission-time repair. "
            "Set ICUFM_INTIME_REPAIRS_PATH; patient identifiers/times are not included in this package."
        )
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        raise RuntimeError("Cannot read the controlled ICU-admission-time repair JSON.") from None
    if not isinstance(payload, dict) or set(payload) != {"schema_version", "repairs"}:
        raise ValueError("Repair JSON must contain only schema_version and repairs.")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("Unsupported repair JSON schema_version.")
    rows = payload["repairs"]
    if not isinstance(rows, list) or len(rows) != 1:
        raise ValueError("The original repair table must contain exactly one record; an empty table is not a replacement.")
    repairs = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"stay_id", "old_intime", "new_intime"}:
            raise ValueError("Each repair must contain only stay_id, old_intime, and new_intime.")
        sid = row["stay_id"]
        if not isinstance(sid, str) or not sid.strip() or sid != sid.strip():
            raise ValueError("Repair stay_id must be nonempty with no surrounding whitespace.")
        if sid in repairs:
            raise ValueError("Duplicate repair stay_id.")
        if not all(isinstance(row[k], str) and row[k].strip() for k in ("old_intime", "new_intime")):
            raise ValueError("Repair times must be nonempty strings.")
        try:
            old_in = pd.Timestamp(row["old_intime"])
            new_in = pd.Timestamp(row["new_intime"])
        except (ValueError, TypeError, OverflowError):
            raise ValueError("Cannot parse repair time.") from None
        if pd.isna(old_in) or pd.isna(new_in) or old_in.tz is not None or new_in.tz is not None:
            raise ValueError("Repair times must be valid timezone-naive timestamps.")
        if old_in == new_in:
            raise ValueError("Old and new repair times must differ.")
        repairs[sid] = (old_in, new_in)
    return repairs


class _ControlledIntimeRepairs:
    """Load clinical configuration lazily so --help and static checks need no patient data."""

    def items(self):
        return _load_intime_repairs().items()


INTIME_REPAIRS = _ControlledIntimeRepairs()


def _read_one_file(args):
    """Read, filter, and select columns from one Excel file in a pickleable worker.

args = (path, usecols, conditions). Conditions are (column, operator, value),
where operator is eq, contains, or contains_any."""
    path, usecols, conditions = args
    df = pd.read_excel(path, engine=EXCEL_ENGINE)
    df.columns = df.columns.str.strip()
    for col, op, val in conditions or []:
        if col not in df.columns:
            return df.iloc[0:0]
        if op == "eq":
            df = df[df[col] == val]
        elif op == "contains":
            df = df[df[col].astype(str).str.contains(val, na=False)]
        elif op == "contains_any":
            s = df[col].fillna("").astype(str)
            df = df[s.apply(lambda x: any(k in x for k in val))]
    if usecols:
        keep = [c for c in usecols if c in df.columns]
        df = df[keep]
    return df.reset_index(drop=True)


def _prefix_files(prefix, raw_dir):
    return sorted(
        os.path.join(raw_dir, f) for f in os.listdir(raw_dir)
        if f.startswith(prefix) and f.endswith(".xlsx")
    )


def _cache_path(prefix, usecols, conditions, cache_dir):
    key = repr((prefix, usecols, conditions))
    h = hashlib.md5(key.encode("utf-8")).hexdigest()[:10]
    return os.path.join(cache_dir, f"_cache_{h}.feather")


def read_prefixed_tables(prefix, raw_dir=RAW_DIR, usecols=None, conditions=None,
                         cache_dir=CACHE_DIR, use_cache=True, n_jobs=READ_JOBS):
    """Read matching Excel files in parallel, filter rows, select columns, and build stay IDs.

Cache the result as Feather using prefix/usecols/conditions as the key.
Reuse a cache only when it is at least as new as every source file."""
    files = _prefix_files(prefix, raw_dir)
    if not files:
        return pd.DataFrame()

    cache_path = _cache_path(prefix, usecols, conditions, cache_dir)
    if use_cache and os.path.exists(cache_path):
        newest_src = max(os.path.getmtime(f) for f in files)
        if os.path.getmtime(cache_path) >= newest_src:
            return pd.read_feather(cache_path)

    tasks = [(f, usecols, conditions) for f in files]
    if n_jobs and n_jobs > 1 and len(files) > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            frames = list(ex.map(_read_one_file, tasks))
    else:
        frames = [_read_one_file(t) for t in tasks]

    frames = [d for d in frames if len(d)]
    if not frames:
        df = pd.DataFrame()
    else:
        df = pd.concat(frames, ignore_index=True)
        df.columns = df.columns.str.strip()
        df["stay_id"] = build_stay_id(df)

    if use_cache:
        try:
            df.to_feather(cache_path)
        except Exception:
            pass
    return df


def read_single_table(filename, raw_dir=RAW_DIR):
    """Read one Excel table with calamine, strip column names, and construct stay IDs."""
    df = pd.read_excel(os.path.join(raw_dir, filename), engine=EXCEL_ENGINE)
    df.columns = df.columns.str.strip()
    df["stay_id"] = build_stay_id(df)
    return df


def load_cohort(raw_dir=RAW_DIR, rec=None):
    """Load and clean the ICU cohort from the original hospital source table."""
    df = pd.read_excel(os.path.join(raw_dir, COHORT_FILE), engine=EXCEL_ENGINE)
    return clean_cohort(df, rec=rec)


def save_pkl(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


class SourceSchema:
    """Record each script source table, selected columns, and their purpose."""

    def __init__(self):
        self.entries = []  # (section, table, columns(list), usage)

    def add(self, section, table, columns, usage):
        self.entries.append((section, table, list(columns), usage))

    def to_markdown(self):
        lines = ["# Source-schema report\n"]
        sections = {}
        for section, table, columns, usage in self.entries:
            sections.setdefault(section, []).append((table, columns, usage))
        for section, rows in sections.items():
            lines.append(f"\n## {section}\n")
            lines.append("| Excel table | Columns | Purpose |")
            lines.append("|---|---|---|")
            for table, columns, usage in rows:
                lines.append(f"| {table} | {', '.join(columns)} | {usage} |")
        return "\n".join(lines) + "\n"

    def dump_markdown(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_markdown())


def clean_cohort(df, rec=None):
    """Clean the original ICU cohort without changing the source schema.

Strip column names; retain the two original valid gender values. Parse ICU
admission/discharge timestamps with coercion. Require admission time, age,
gender, and admission count, but not discharge time. Keep age <= MAX_AGE
(140); construct stay IDs and retain the first duplicate. Apply controlled
admission-time repairs only when the old value matches. Reject known discharge
times before admission, but retain missing discharge times. Optional rec
records removed rows at records/stays/patients granularities."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    if rec is not None:
        rec.start("cohort", df, criteria=COHORT_FILE)

    gender_mask = df["性别"].isin(VALID_GENDERS)
    if rec is not None:
        rec.add_filter("cohort", "invalid gender", df[~gender_mask], "gender in the two original male/female values")
    df = df[gender_mask]

    df[ICU_IN_COL] = pd.to_datetime(df[ICU_IN_COL], errors="coerce")
    df[ICU_OUT_COL] = pd.to_datetime(df[ICU_OUT_COL], errors="coerce")

    kept = df.dropna(subset=COHORT_REQUIRED_COLS)
    if rec is not None:
        rec.add_filter("cohort", "missing required columns", df.loc[~df.index.isin(kept.index)],
                       "nonmissing ICU admission/age/gender/admission count")
    df = kept

    age = pd.to_numeric(df["年龄（岁）"], errors="coerce")
    age_mask = age.notna() & (age <= MAX_AGE)
    if rec is not None:
        rec.add_filter("cohort", "age>140", df[~age_mask], f"age<={MAX_AGE}")
    df = df[age_mask]

    df["stay_id"] = build_stay_id(df)
    deduped = df.drop_duplicates(subset="stay_id", keep="first")
    if rec is not None:
        rec.add_filter("cohort", "duplicate stay_id", df.loc[~df.index.isin(deduped.index)],
                       "keep first")
    df = deduped

    
    for sid, (old_in, new_in) in INTIME_REPAIRS.items():
        mask = df["stay_id"].eq(sid) & df[ICU_IN_COL].eq(old_in)
        if mask.any():
            df.loc[mask, ICU_IN_COL] = new_in

    both_present = df[ICU_OUT_COL].notna()
    invalid_order = both_present & (df[ICU_OUT_COL] < df[ICU_IN_COL])
    if rec is not None:
        rec.add_filter("cohort", "ICU discharge before admission", df[invalid_order], "ICU discharge >= admission")
    df = df[~invalid_order].reset_index(drop=True)

    if rec is not None:
        rec.set_final("cohort", df)
    return df


def build_stay_id(df):
    """Combine the patient identifier and visit-counter fields with an underscore.

Return a Series with the original DataFrame index; see docs/CHINESE_SCHEMA.md."""
    return (
        df[STAY_ID_PATIENT_COL].astype(str)
        + "_"
        + df[STAY_ID_VISIT_COL].astype(str)
    )


def filter_by_icu_window(df, time_col, cohort, window_hours=None):
    """Filter time_col to the original inclusive ICU window.

Require nonmissing event/admission times and event >= admission. With a finite
window require event <= admission + window_hours; otherwise use discharge as
the upper bound if known. Drop temporary ICU columns and reset the index."""
    if df is None or len(df) == 0:
        return df

    df = df.copy()
    cols = cohort[["stay_id", ICU_IN_COL, ICU_OUT_COL]]
    df = df.merge(cols, on="stay_id", how="left")
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")

    in_t = df[ICU_IN_COL]
    out_t = df[ICU_OUT_COL]
    keep = df[time_col].notna() & in_t.notna() & (df[time_col] >= in_t)
    if window_hours is not None:
        keep &= df[time_col] <= in_t + pd.Timedelta(hours=window_hours)
    else:
        keep &= ~(out_t.notna() & (df[time_col] > out_t))

    df = df[keep].drop(columns=[ICU_IN_COL, ICU_OUT_COL])
    return df.reset_index(drop=True)


def merge_intervals(intervals):
    """Merge overlapping or touching intervals after sorting by start; preserve gaps."""
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda x: x[0])
    merged = [intervals[0]]
    for start, stop in intervals[1:]:
        last_start, last_stop = merged[-1]
        if start <= last_stop:
            merged[-1] = (last_start, max(last_stop, stop))
        else:
            merged.append((start, stop))
    return merged


def bucket_time(event_time, icu_start, granularity_h=0.1):
    """Return the 0.1-hour bucket start relative to ICU admission."""
    delta_hours = (event_time - icu_start) / pd.Timedelta(hours=1)
    return to_bucket(delta_hours, granularity_h)


DEATH_TIME_COL = "死亡时间"  # Death time; preserve the original input key.


# Original order/nursing matching terms; translating them changes labels.
LABEL_KEYWORDS = {
    "crrt": ["滤过", "连续性肾脏替代治疗"],
    "invasive": ["有创呼吸机辅助通气", "呼吸机(小时(含氧气))"],
}

NURSING_INVASIVE = {"护理事件": "有创无创通气", "结果包含": "有创"}
DELAYED_THRESHOLD_DAYS = 7
ORDER_START_COL = "医嘱开始时间"
ORDER_STOP_COL = "医嘱停止时间"
ORDER_NAME_COL = "医嘱名称"
NURSING_EVENT_COL = "护理事件"
NURSING_RESULT_COL = "结果"
NURSING_TIME_COL = "重症护理事件记录.时间"


def filter_by_keywords(df, col, keywords):
    """Keep rows containing any literal keyword in the selected column; handle missing values."""
    if df is None or len(df) == 0 or not keywords:
        return df
    mask = df[col].fillna("").astype(str).apply(
        lambda x: any(kw in x for kw in keywords)
    )
    return df[mask]


def compute_treatment_label(non_drug_orders, cohort, keywords, time_col=ORDER_START_COL):
    """Return stay-level CRRT labels using order keywords and the full ICU window."""
    labels = {sid: 0 for sid in cohort["stay_id"]}
    if non_drug_orders is None or len(non_drug_orders) == 0:
        return labels

    df = non_drug_orders.copy()
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = filter_by_icu_window(df, time_col, cohort, window_hours=None)
    df = filter_by_keywords(df, ORDER_NAME_COL, keywords)
    for sid in set(df["stay_id"].unique()):
        if sid in labels:
            labels[sid] = 1
    return labels


def _earliest_deaths_by_stay(death_df):
    """Return the earliest valid death time matched by patient and hospital visit.

Retain a NaT entry when a visit has death records but no parseable death time."""
    if death_df is None or len(death_df) == 0:
        return {}
    death = death_df.copy()
    death[DEATH_TIME_COL] = pd.to_datetime(
        death[DEATH_TIME_COL], errors="coerce", format="mixed")
    return death.groupby("stay_id")[DEATH_TIME_COL].min().to_dict()


def compute_die_labels(cohort, death_df):
    """Return in-hospital mortality labels as 0, 1, or None.

No death record for the same hospital visit gives 0. A valid death time for
that visit gives 1; death records with no parseable time give None."""
    earliest = _earliest_deaths_by_stay(death_df)

    labels = {}
    for sid in cohort["stay_id"]:
        if sid not in earliest:
            labels[sid] = 0
        elif pd.notna(earliest[sid]):
            labels[sid] = 1
        else:
            labels[sid] = None
    return labels


def compute_death_time_steps(cohort, death_df):
    """Return in-hospital death times and 0.1-hour offsets from ICU admission.

Use the earliest valid death time for the same hospital visit, including
death after ICU discharge. Offsets may be negative. Without a valid death
or ICU-admission time, return None."""
    earliest = _earliest_deaths_by_stay(death_df)

    icu_in_map = dict(zip(cohort["stay_id"], cohort[ICU_IN_COL]))

    result = {}
    for sid in cohort["stay_id"]:
        if sid not in earliest:
            result[sid] = None
            continue
        dt = earliest[sid]
        icu_in = icu_in_map.get(sid)
        if pd.notna(dt) and pd.notna(icu_in):
            delta_hours = (dt - icu_in) / pd.Timedelta(hours=1)
            step = to_bucket(delta_hours, 0.1)
            result[sid] = (dt, step)
        else:
            result[sid] = None
    return result


def compute_crrt_time_steps(non_drug_orders, cohort):
    """Return all CRRT event intervals and 0.1-hour start/end bucket times per stay.

Apply the original CRRT order keywords and full ICU window. Require nonmissing
start and stop with stop >= start. Stays without CRRT have an empty list."""
    from collections import defaultdict

    result = {sid: [] for sid in cohort["stay_id"]}
    if non_drug_orders is None or len(non_drug_orders) == 0:
        return result

    df = non_drug_orders.copy()
    df[ORDER_START_COL] = pd.to_datetime(df[ORDER_START_COL], errors="coerce")
    df[ORDER_STOP_COL] = pd.to_datetime(df[ORDER_STOP_COL], errors="coerce")

    
    df = filter_by_keywords(df, ORDER_NAME_COL, LABEL_KEYWORDS["crrt"])

    
    df = filter_by_icu_window(df, ORDER_START_COL, cohort, window_hours=None)

    
    df = df[df[ORDER_START_COL].notna() & df[ORDER_STOP_COL].notna()]

    icu_in_map = dict(zip(cohort["stay_id"], cohort[ICU_IN_COL]))

    events_by_stay = defaultdict(list)
    for _, row in df.iterrows():
        sid = row["stay_id"]
        start_dt = row[ORDER_START_COL]
        end_dt = row[ORDER_STOP_COL]
        if end_dt < start_dt:
            continue
        if sid not in icu_in_map:
            continue
        delta_start = (start_dt - icu_in_map[sid]) / pd.Timedelta(hours=1)
        delta_end = (end_dt - icu_in_map[sid]) / pd.Timedelta(hours=1)
        start_step = to_bucket(delta_start, 0.1)
        end_step = to_bucket(delta_end, 0.1)
        events_by_stay[sid].append((start_dt, end_dt, start_step, end_step))

    for sid, events in events_by_stay.items():
        if sid in result:
            result[sid] = sorted(events, key=lambda x: x[0])  

    return result


def compute_treatment_event_steps(non_drug_orders, cohort, keywords, time_col=ORDER_START_COL):
    """Return the first keyword-matched treatment time and its 0.1-hour bucket.

Use the full ICU window without requiring a stop time, matching the treatment
label definition. This differs from the duration-oriented CRRT interval helper."""
    result = {sid: None for sid in cohort["stay_id"]}
    if non_drug_orders is None or len(non_drug_orders) == 0:
        return result

    df = non_drug_orders.copy()
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = filter_by_icu_window(df, time_col, cohort, window_hours=None)
    df = filter_by_keywords(df, ORDER_NAME_COL, keywords)
    if len(df) == 0:
        return result

    icu_in_map = dict(zip(cohort["stay_id"], cohort[ICU_IN_COL]))
    for sid, sub in df.groupby("stay_id"):
        if sid not in result:
            continue
        first_dt = sub[time_col].min()
        delta_hours = (first_dt - icu_in_map[sid]) / pd.Timedelta(hours=1)
        result[sid] = (first_dt, to_bucket(delta_hours, 0.1))
    return result




# Preserve the original clinical leakage vocabulary and duplicate entries.
# English meanings and matching-role explanations are in docs/CHINESE_SCHEMA.md.
LEAKAGE_KEYWORDS = [
    
    "连续性肾脏替代", "CRRT", "血液滤过", "血液透析", "血液净化", "血滤",
    "透析滤过", "血液灌流", "人工肝", "透析",
    
    
    "枸橼酸钠抗凝剂",
    
    "呼吸机", "机械通气", "有创通气", "无创通气", "气管插管", "气管切开", "通气",
    
    
    
    
    "枸橼酸钠抗凝剂", "萘莫司他", "股静脉穿刺置管术",
]


def is_leakage_name(name):
    """Test categorical feature names against the original outcome-leakage keywords; handle missing values."""
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return False
    s = str(name)
    return any(k in s for k in LEAKAGE_KEYWORDS)



DIAG_NOISE_SOURCE = "病理检查报告"   
DIAG_MAX_LEN = 50                    
DIAG_SOURCE_SUFFIX = ["病案首页"]    
_DIAG_SYMBOL_ONLY = re.compile(r"^[+\-/＋－±\s]+$")  


def _strip_noise_brackets(s):
    """Remove only source-suffix or symbol-only brackets; preserve clinically meaningful bracketed text."""
    def repl(m):
        inner = m.group(1)
        if any(w in inner for w in DIAG_SOURCE_SUFFIX):
            return ""
        if _DIAG_SYMBOL_ONLY.match(inner):
            return ""
        return m.group(0)
    s = re.sub(r'（([^（）]*)）', repl, s)
    s = re.sub(r'\(([^()]*)\)', repl, s)
    s = re.sub(r'【([^【】]*)】', repl, s)
    s = re.sub(r'\[([^\[\]]*)\]', repl, s)
    return s


def clean_diagnosis_name(name):
    """Clean diagnoses: reject missing values, numbered composite lists, empty text, and names longer than 50.

Strip only source-noise brackets; preserve the original clinical string rules."""
    if pd.isna(name):
        return None
    s = str(name)
    if re.search(r'\d、', s):          
        return None
    s = _strip_noise_brackets(s).strip()
    if not s:
        return None
    if len(s) > DIAG_MAX_LEN:
        return None
    return s


def clean_drug_generic_name(name):
    """Take the generic name before the first space/symbol and apply the original glucose-name normalization."""
    if pd.isna(name):
        return None
    s = str(name).strip()
    if not s:
        return None
    match = re.search(r'[\s（）()【】[\]＜＞<>，《》,:：;；、·/\\|]', s)
    if match:
        s = s[:match.start()]
    s = s.strip()
    if s == "葡萄糖":
        s = "葡萄糖注射液"
    return s if s else None


def filter_by_sampling_rate(df, feature_cols, min_rate):
    """Keep feature combinations present in at least min_rate of patients with records.

Prefer the original patient column; otherwise derive patient IDs from stay IDs.
Repeated stays of one patient count once."""
    if df is None or len(df) == 0:
        return df
    feature_cols = list(feature_cols)
    df = df.copy()
    if STAY_ID_PATIENT_COL in df.columns:
        df["_patient"] = df[STAY_ID_PATIENT_COL].astype(str)
    else:
        df["_patient"] = df["stay_id"].map(lambda s: str(s).rsplit("_", 1)[0])
    total_patients = df["_patient"].nunique()
    if total_patients == 0:
        return df.drop(columns=["_patient"])
    pair_patient = df.drop_duplicates(subset=["_patient"] + feature_cols)
    counts = (
        pair_patient.groupby(feature_cols)["_patient"].nunique()
        .reset_index(name="_n")
    )
    counts["_rate"] = counts["_n"] / total_patients
    keep = counts[counts["_rate"] >= min_rate][feature_cols]
    return df.drop(columns=["_patient"]).merge(keep, on=feature_cols, how="inner")


def _attach_bucket(df, time_col, cohort, window_hours, granularity_h):
    """Attach ICU times, filter events, and compute 0.1-hour buckets.

A finite window retains [0, window_hours). The full ICU window uses event >=
admission and, when known, event <= discharge; missing discharge has no upper bound."""
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.merge(cohort[["stay_id", ICU_IN_COL, ICU_OUT_COL]], on="stay_id", how="left")
    delta = (df[time_col] - df[ICU_IN_COL]) / pd.Timedelta(hours=1)
    keep = (
        df[time_col].notna()
        & df[ICU_IN_COL].notna()
        & (delta >= 0)
    )
    if window_hours is not None:
        keep &= delta < window_hours
    else:
        keep &= ~(df[ICU_OUT_COL].notna() & (df[time_col] > df[ICU_OUT_COL]))
    df = df[keep].copy()
    delta = delta[keep]
    k = np.floor(np.round(delta / granularity_h, 9))
    df["bucket"] = (k * granularity_h).round(1)
    return df.drop(columns=[ICU_IN_COL, ICU_OUT_COL])


def aggregate_numeric_quads(df, cohort, time_col, feature_col, unit_col, value_col,
                            window_hours=48, granularity_h=0.1, min_sampling_rate=None):
    """Average numerical values per stay, bucket, feature, and unit.

Apply the existing within-window sampling-rate filter when requested.
Return stay_id -> time-sorted (bucket, feature, mean, unit) events."""
    result = {}
    if df is None or len(df) == 0:
        return result
    df = _attach_bucket(df, time_col, cohort, window_hours, granularity_h)
    if len(df) == 0:
        return result
    if min_sampling_rate is not None:
        df = filter_by_sampling_rate(df, [feature_col, unit_col], min_sampling_rate)
        if len(df) == 0:
            return result
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[value_col])
    if len(df) == 0:
        return result

    grouped = (
        df.groupby(["stay_id", "bucket", feature_col, unit_col], dropna=False)[value_col]
        .mean()
        .reset_index()
        .sort_values(["stay_id", "bucket", feature_col])
    )
    for sid, sub in grouped.groupby("stay_id"):
        result[sid] = [
            (float(r["bucket"]), r[feature_col], float(r[value_col]), r[unit_col])
            for _, r in sub.iterrows()
        ]
    return result


def aggregate_categorical_quads(df, cohort, time_col, name_col, category,
                                window_hours=48, granularity_h=0.1, min_sampling_rate=None):
    """Join distinct categorical names within each stay/bucket using +, preserving order.

Apply the existing patient-level sampling-rate rule when requested.
Return stay_id -> (bucket, category, joined_names, None) events."""
    result = {}
    if df is None or len(df) == 0:
        return result
    df = _attach_bucket(df, time_col, cohort, window_hours, granularity_h)
    df = df[df[name_col].notna()]
    if len(df) == 0:
        return result
    if min_sampling_rate is not None:
        df = filter_by_sampling_rate(df, [name_col], min_sampling_rate)
        if len(df) == 0:
            return result

    df = df.sort_values(["stay_id", "bucket"])
    for sid, sub in df.groupby("stay_id"):
        quads = []
        for bucket, g in sub.groupby("bucket"):
            names = list(dict.fromkeys(g[name_col].astype(str)))
            quads.append((float(bucket), category, "+".join(names), None))
        result[sid] = quads
    return result


def compute_delayed_label(non_drug_orders, nursing_events, cohort,
                          threshold_days=DELAYED_THRESHOLD_DAYS):
    """Build the original delayed-liberation label from merged order and nursing intervals.

Return 1 when last end minus first start is strictly greater than threshold_days.
Order intervals use original invasive-ventilation terms; matching nursing events
form one-hour intervals. Filter interval starts to the full ICU window."""
    labels = {sid: 0 for sid in cohort["stay_id"]}
    intervals_by_stay = defaultdict(list)

    if non_drug_orders is not None and len(non_drug_orders) > 0:
        df = non_drug_orders.copy()
        df[ORDER_START_COL] = pd.to_datetime(df[ORDER_START_COL], errors="coerce")
        df[ORDER_STOP_COL] = pd.to_datetime(df[ORDER_STOP_COL], errors="coerce")
        df = filter_by_keywords(df, ORDER_NAME_COL, LABEL_KEYWORDS["invasive"])
        df = filter_by_icu_window(df, ORDER_START_COL, cohort, window_hours=None)
        for _, r in df.iterrows():
            s, e = r[ORDER_START_COL], r[ORDER_STOP_COL]
            if pd.isna(s) or pd.isna(e) or s == e:
                continue
            intervals_by_stay[r["stay_id"]].append((s, e))

    if nursing_events is not None and len(nursing_events) > 0:
        df = nursing_events.copy()
        df[NURSING_TIME_COL] = pd.to_datetime(df[NURSING_TIME_COL], errors="coerce")
        df = df[df[NURSING_EVENT_COL] == NURSING_INVASIVE["护理事件"]]
        df = df[df[NURSING_RESULT_COL].astype(str).str.contains(
            NURSING_INVASIVE["结果包含"], na=False)]
        df = filter_by_icu_window(df, NURSING_TIME_COL, cohort, window_hours=None)
        for _, r in df.iterrows():
            s = r[NURSING_TIME_COL]
            if pd.isna(s):
                continue
            intervals_by_stay[r["stay_id"]].append((s, s + pd.Timedelta(hours=1)))

    threshold = pd.Timedelta(days=threshold_days)
    for sid, intervals in intervals_by_stay.items():
        if sid not in labels or not intervals:
            continue
        merged = merge_intervals(intervals)
        if merged and (merged[-1][1] - merged[0][0]) > threshold:
            labels[sid] = 1
    return labels


STATIC_FEATURE_NAMES = {"年龄（岁）", "性别", "住院次数"}
LABEL_ORDER = ("die", "crrt", "delayed")
AGE_COL = "年龄（岁）"
GENDER_COL = "性别"
STAY_COUNT_COL = "住院次数"


def build_static_quads(cohort):
    """Return t=0 static events for age, gender (male=1/female=0), and admission count; unit=None."""
    result = {}
    for _, row in cohort.iterrows():
        sex = 1.0 if row[GENDER_COL] == "男性" else 0.0
        result[row["stay_id"]] = [
            (0.0, AGE_COL, float(row[AGE_COL]), None),
            (0.0, GENDER_COL, sex, None),
            (0.0, STAY_COUNT_COL, float(row[STAY_COUNT_COL]), None),
        ]
    return result


def _none_if_nat(v):
    return None if v is None or pd.isna(v) else v


def align_samples(x_dict, y_dict, cohort, label_order=LABEL_ORDER):
    """Align x/y and reject unmatched entries, stays without dynamic input, and missing labels.

Require exactly die, crrt, delayed for each hospital label dictionary. Values
must be binary or missing. Return names, x, three integer labels in that
order, ICU times, and drop counts."""
    if tuple(label_order) != LABEL_ORDER:
        raise ValueError("Hospital label order must be die, crrt, delayed.")
    for labels in y_dict.values():
        if not isinstance(labels, dict) or set(labels) != set(LABEL_ORDER):
            raise ValueError("Hospital labels must contain exactly die, crrt, delayed.")
        for value in labels.values():
            if value is None or value is pd.NA or value is pd.NaT:
                continue
            if not isinstance(value, (int, float, np.integer, np.floating, np.bool_)):
                raise ValueError("Hospital label values must be binary or missing.")
            if not pd.isna(value) and value not in (0, 1):
                raise ValueError("Hospital label values must be binary or missing.")

    icu_in = dict(zip(cohort["stay_id"], cohort[ICU_IN_COL]))
    icu_out = dict(zip(cohort["stay_id"], cohort[ICU_OUT_COL]))

    drops = {"only_x": 0, "only_y": 0, "empty_x": 0, "label_missing": 0}
    names, xs, ys, ins, outs = [], [], [], [], []

    for sid in sorted(set(x_dict) | set(y_dict)):
        in_x, in_y = sid in x_dict, sid in y_dict
        if in_x and not in_y:
            drops["only_x"] += 1
            continue
        if in_y and not in_x:
            drops["only_y"] += 1
            continue

        quads = x_dict[sid]
        dynamic = [q for q in quads if q[1] not in STATIC_FEATURE_NAMES]
        if not dynamic:
            drops["empty_x"] += 1
            continue

        vals = [y_dict[sid][k] for k in LABEL_ORDER]
        if any(pd.isna(v) for v in vals):
            drops["label_missing"] += 1
            continue

        names.append(sid)
        xs.append(quads)
        ys.append([int(v) for v in vals])
        ins.append(icu_in.get(sid))
        outs.append(_none_if_nat(icu_out.get(sid)))

    return {
        "names": names, "x": xs, "y": ys,
        "icu_intime": ins, "icu_outtime": outs, "drops": drops,
    }


def count_granularities(df):
    """Count records, distinct stays, and distinct patients.

Use the original patient/visit columns when available, otherwise derive patient
IDs from stay IDs by removing the final underscore suffix."""
    records = len(df)
    if "stay_id" in df.columns:
        stays = df["stay_id"]
    elif STAY_ID_PATIENT_COL in df.columns and STAY_ID_VISIT_COL in df.columns:
        stays = build_stay_id(df)
    else:
        return (records, None, None)

    n_stay = stays.nunique()
    if STAY_ID_PATIENT_COL in df.columns:
        n_patient = df[STAY_ID_PATIENT_COL].nunique()
    else:
        n_patient = stays.map(lambda s: str(s).rsplit("_", 1)[0]).nunique()
    return (records, n_stay, n_patient)


class ProcessingRecord:
    """Record each processing stage as input, removals, and output at records/stays/patients granularities."""

    def __init__(self):
        self.stages = {}

    def start(self, stage, df, criteria=""):
        self.stages[stage] = {
            "criteria": criteria,
            "entry": count_granularities(df),
            "filters": [],
            "final": None,
            "notes": {},
        }

    def add_filter(self, stage, reason, removed, rule=""):
        """Register removed DataFrame rows or an explicit (records, stays, patients) triple."""
        cnt = removed if isinstance(removed, tuple) else count_granularities(removed)
        self.stages[stage]["filters"].append(
            {"reason": reason, "removed": cnt, "rule": rule}
        )

    def set_final(self, stage, df):
        self.stages[stage]["final"] = count_granularities(df)

    def note(self, stage, key, value):
        self.stages[stage]["notes"][key] = value

    @staticmethod
    def _fmt(triple):
        if triple is None:
            return "       -        -        -"
        r, s, p = triple
        def cell(v):
            return "        -" if v is None else f"{v:>9,}"
        return f"{cell(r)}{cell(s)}{cell(p)}"

    def print_report(self):
        print("\n" + "=" * 64)
        print("  Processing funnel (records / stay_id / patient)")
        print("=" * 64)
        header = f"{'':<28}{'records':>9}{'stay_id':>9}{'patient':>9}"
        for stage, d in self.stages.items():
            print(f"\nStage:{stage}" + (f"  [{d['criteria']}]" if d["criteria"] else ""))
            print(header)
            print(f"  {'input':<26}{self._fmt(d['entry'])}")
            for f in d["filters"]:
                label = f"  - {f['reason']}"
                neg = tuple(-v if v is not None else None for v in f["removed"])
                print(f"{label:<28}{self._fmt(neg)}"
                      + (f"   ({f['rule']})" if f["rule"] else ""))
            print(f"  {'output':<26}{self._fmt(d['final'])}")
            for k, v in d["notes"].items():
                print(f"    · {k}: {v}")
        print("=" * 64)


def to_bucket(delta_hours, granularity_h=0.1):
    """Return the start of the granularity_h bucket (default 0.1 hour).

Round the quotient to nine decimals before floor to avoid binary floating-point
errors such as 0.3 / 0.1 falling just below three."""
    k = math.floor(round(delta_hours / granularity_h, 9))
    return round(k * granularity_h, 1)
