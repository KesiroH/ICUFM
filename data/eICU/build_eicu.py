#!/usr/bin/env python3
"""
Build eICU quads_data_v3.pkl from raw CSVs.

Raw data needed in data/eICU/eICU/raw/:
  - patient_full.csv or patient.csv.gz   (core: patient demographics, stay info)
  - lab.csv                              (numerical: lab results)
  - nurseCharting.csv                    (numerical: vital signs)
  - diagnosis.csv.gz                     (categorical: diagnoses)
  - treatment.csv.gz                     (categorical: procedures/treatments)
  - medication.csv.gz                    (categorical: drugs)

Output format (v3):
  Numerical:   (hours, "Heart Rate", 80.0, "bpm")
  Categorical: (hours, "Diagnosis", "sepsis", None)

Usage (from the package root):
  python -B data/eICU/build_eicu.py

The retained builder writes data/eICU/eICU/quads_data_v3.pkl and data_index.pkl.
The handoff to pretrain_data/eicu_48h.pkl still needs to be confirmed; the
documented paths above describe the existing code without changing its rules.
"""

import gzip
import csv
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

RAW_DIR = os.path.join(os.path.dirname(__file__), "eICU", "raw")
OUT_DIR = os.path.join(os.path.dirname(__file__), "eICU")
WINDOW = 48
WINDOW_MIN = WINDOW * 60  # eICU offsets are in minutes
FREQ_THRESHOLD = 0.01
MIN_FEATURES = 20


def read_gz_csv(path):
    with gzip.open(path, "rt") as f:
        yield from csv.DictReader(f)


def build_patient_table():
    print("Step 1: Reading patient table...")
    # Try full CSV first, then gz
    full_path = os.path.join(RAW_DIR, "patient_full.csv")
    gz_path = os.path.join(RAW_DIR, "patient.csv.gz")
    if os.path.exists(full_path):
        patients = pd.read_csv(full_path, low_memory=False)
    elif os.path.exists(gz_path):
        patients = pd.read_csv(gz_path, low_memory=False)
    else:
        raise FileNotFoundError("No patient file found")

    patients = patients.dropna(subset=["patientunitstayid", "uniquepid"]).copy()
    patients["patientunitstayid"] = patients["patientunitstayid"].astype(int)

    # Mortality: hospitaldischargestatus == "Expired"
    patients["mortality"] = (patients["hospitaldischargestatus"] == "Expired").astype(int)

    # Discharge offset (hours)
    patients["unitdischargeoffset"] = pd.to_numeric(patients["unitdischargeoffset"], errors="coerce")

    # Gender
    patients["gender_val"] = patients["gender"].map({"Male": 1, "Female": 0}).fillna(0)

    # Age
    patients["age_val"] = pd.to_numeric(patients["age"].replace("> 89", "90"), errors="coerce")

    print(f"  Patients: {len(patients)}")
    return patients


def load_numeric_events(patients):
    print("Step 2: Numeric events (lab + nurseCharting)")
    valid_stays = set(patients["patientunitstayid"].values)
    chunks = []

    # Lab events
    lab_path = os.path.join(RAW_DIR, "lab.csv")
    if os.path.exists(lab_path):
        print(f"  Reading {lab_path} (chunked)...")
        for i, chunk in enumerate(pd.read_csv(lab_path, chunksize=500_000, low_memory=False), 1):
            chunk = chunk.dropna(subset=["patientunitstayid", "labresult", "labname", "labresultoffset"]).copy()
            chunk["patientunitstayid"] = chunk["patientunitstayid"].astype(int)
            chunk = chunk[chunk["patientunitstayid"].isin(valid_stays)]
            chunk["offset_min"] = pd.to_numeric(chunk["labresultoffset"], errors="coerce")
            chunk.dropna(subset=["offset_min"], inplace=True)
            chunk = chunk[(chunk["offset_min"] >= 0) & (chunk["offset_min"] < WINDOW_MIN)]
            chunk["hours"] = (chunk["offset_min"] / 60.0).astype(int)
            chunk["value"] = pd.to_numeric(chunk["labresult"], errors="coerce")
            chunk.dropna(subset=["value"], inplace=True)
            chunk["feature"] = chunk["labname"].astype(str)
            chunk["unit"] = chunk.get("labmeasurenamesystem", pd.Series("")).fillna("")
            chunks.append(chunk[["patientunitstayid", "hours", "feature", "value", "unit"]])
            if i % 5 == 0:
                print(f"    lab chunk {i}, {sum(len(c) for c in chunks)} rows")

    # NurseCharting (vital signs)
    nc_path = os.path.join(RAW_DIR, "nurseCharting.csv")
    if os.path.exists(nc_path):
        print(f"  Reading {nc_path} (chunked)...")
        for i, chunk in enumerate(pd.read_csv(nc_path, chunksize=500_000, low_memory=False), 1):
            chunk = chunk.dropna(subset=["patientunitstayid", "nursingchartvalue",
                                         "nursingchartcelltypevallabel", "nursingchartoffset"]).copy()
            chunk["patientunitstayid"] = chunk["patientunitstayid"].astype(int)
            chunk = chunk[chunk["patientunitstayid"].isin(valid_stays)]
            chunk["offset_min"] = pd.to_numeric(chunk["nursingchartoffset"], errors="coerce")
            chunk.dropna(subset=["offset_min"], inplace=True)
            chunk = chunk[(chunk["offset_min"] >= 0) & (chunk["offset_min"] < WINDOW_MIN)]
            chunk["hours"] = (chunk["offset_min"] / 60.0).astype(int)
            chunk["value"] = pd.to_numeric(chunk["nursingchartvalue"], errors="coerce")
            chunk.dropna(subset=["value"], inplace=True)
            chunk["feature"] = chunk["nursingchartcelltypevallabel"].astype(str)
            chunk["unit"] = ""
            chunks.append(chunk[["patientunitstayid", "hours", "feature", "value", "unit"]])
            if i % 10 == 0:
                print(f"    nc chunk {i}, {sum(len(c) for c in chunks)} rows")

    events = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    print(f"  Total numeric: {len(events)}")

    # Frequency filter
    if not events.empty:
        events["_key"] = events["feature"] + "|" + events["unit"]
        total_stays = events["patientunitstayid"].nunique()
        pair_stays = events.drop_duplicates(subset=["patientunitstayid", "_key"]).groupby("_key")["patientunitstayid"].nunique()
        keep = set(pair_stays[pair_stays / total_stays >= FREQ_THRESHOLD].index)
        before = events["_key"].nunique()
        events = events[events["_key"].isin(keep)].drop(columns=["_key"])
        print(f"  Feature-unit: {before} -> {len(keep)}, events: {len(events)}")

    return events


def load_categorical_events(patients):
    print("Step 3: Categorical events")
    valid_stays = set(patients["patientunitstayid"].values)
    cat_events = defaultdict(list)

    # Diagnoses
    diag_path = os.path.join(RAW_DIR, "diagnosis.csv.gz")
    n_diag = 0
    if os.path.exists(diag_path):
        for row in read_gz_csv(diag_path):
            sid = int(row["patientunitstayid"])
            if sid not in valid_stays:
                continue
            diag_str = row.get("diagnosisstring", "").strip()
            if not diag_str:
                continue
            try:
                offset_h = float(row["diagnosisoffset"]) / 60.0
            except (ValueError, KeyError):
                continue
            if 0 <= offset_h < WINDOW:
                cat_events[sid].append((int(offset_h), "Diagnosis", diag_str, None))
                n_diag += 1
    print(f"  Diagnoses: {n_diag}")

    # Treatments -> Procedure
    treat_path = os.path.join(RAW_DIR, "treatment.csv.gz")
    n_proc = 0
    if os.path.exists(treat_path):
        for row in read_gz_csv(treat_path):
            sid = int(row["patientunitstayid"])
            if sid not in valid_stays:
                continue
            treat_str = row.get("treatmentstring", "").strip()
            if not treat_str:
                continue
            try:
                offset_h = float(row["treatmentoffset"]) / 60.0
            except (ValueError, KeyError):
                continue
            if 0 <= offset_h < WINDOW:
                cat_events[sid].append((int(offset_h), "Procedure", treat_str, None))
                n_proc += 1
    print(f"  Procedures: {n_proc}")

    # Medications -> Drug
    med_path = os.path.join(RAW_DIR, "medication.csv.gz")
    n_drug = 0
    if os.path.exists(med_path):
        for row in read_gz_csv(med_path):
            sid = int(row["patientunitstayid"])
            if sid not in valid_stays:
                continue
            drug = row.get("drugname", "").strip()
            if not drug:
                continue
            try:
                offset_h = float(row["drugstartoffset"]) / 60.0
            except (ValueError, KeyError):
                continue
            if 0 <= offset_h < WINDOW:
                cat_events[sid].append((int(offset_h), "Drug", drug, None))
                n_drug += 1
    print(f"  Drugs: {n_drug}")

    for sid in cat_events:
        cat_events[sid] = sorted(set(cat_events[sid]), key=lambda e: (e[0], e[1], e[2]))
    return dict(cat_events)


def assemble_quads(patients, events, cat_events):
    print("Step 4: Assembling quads...")
    events_by_stay = defaultdict(list)
    if not events.empty:
        for _, r in events.iterrows():
            u = str(r["unit"]) if r["unit"] and r["unit"] != "" else None
            events_by_stay[int(r["patientunitstayid"])].append(
                (int(r["hours"]), str(r["feature"]), float(r["value"]), u))

    # Group by uniquepid (patient)
    X, Y, NAMES, OFFSETS = [], [], [], []
    for upid, grp in tqdm(patients.groupby("uniquepid"), desc="Patients"):
        grp = grp.sort_values("unitvisitnumber")
        px, py, poff = [], [], []
        for _, stay in grp.iterrows():
            sid = int(stay["patientunitstayid"])
            quads = []
            quads.append((0, "gender", float(stay["gender_val"]), None))
            if pd.notna(stay["age_val"]) and stay["age_val"] > 0:
                quads.append((0, "age", float(stay["age_val"]), None))

            quads.extend(events_by_stay.get(sid, []))
            quads.extend(cat_events.get(sid, []))

            # Deduplicate and average numeric duplicates
            grouped = {}
            for h, feat, val, unit in quads:
                grouped.setdefault((h, feat), []).append((val, unit))
            averaged = []
            for (h, feat), vus in grouped.items():
                vals = [v for v, _ in vus]
                units = [u for _, u in vus if u]
                rep_u = units[0] if units else None
                if all(isinstance(v, (int, float)) for v in vals):
                    averaged.append((h, feat, sum(vals) / len(vals), rep_u))
                else:
                    averaged.append((h, feat, vus[0][0], rep_u))
            averaged.sort(key=lambda e: (e[0], str(e[1])))

            if len({f for _, f, _, _ in averaged}) < MIN_FEATURES:
                continue
            px.append(averaged[:10000])

            disch_min = stay.get("unitdischargeoffset")
            disch_h = int(disch_min / 60.0) if pd.notna(disch_min) else None
            py.append((disch_h, int(stay["mortality"])))
            poff.append(0)  # eICU doesn't have absolute admit time

        if px:
            NAMES.append(upid)
            X.append(px)
            Y.append(py)
            OFFSETS.append(poff)

    print(f"  Patients: {len(X)}, Stays: {sum(len(p) for p in X)}")
    return X, Y, NAMES, OFFSETS


def main():
    patients = build_patient_table()
    events = load_numeric_events(patients)
    cat_events = load_categorical_events(patients)
    X, Y, NAMES, OFFSETS = assemble_quads(patients, events, cat_events)

    out_path = os.path.join(OUT_DIR, "quads_data_v3.pkl")
    with open(out_path, "wb") as f:
        pickle.dump({"x": X, "y": Y, "name": NAMES, "offsets": OFFSETS}, f)
    print(f"Saved {out_path}")

    idx = np.arange(len(X))
    np.random.seed(42)
    np.random.shuffle(idx)
    with open(os.path.join(OUT_DIR, "data_index.pkl"), "wb") as f:
        pickle.dump(idx, f)
    print("Saved data_index.pkl")


if __name__ == "__main__":
    main()
