"""Align x_data.pkl and y_data.pkl, reject invalid stays, and write the training PKL and source-schema report.

Reject stays with an unmatched x/y entry, only static events, or missing labels.
Dynamic events beyond --max_event_hours (default 8760 hours) are removed;
stays left without dynamic input are rejected. Controlled ICU-admission-time
repairs reanchor dynamic events before filtering; static t=0 events are unchanged.
With --impute_out_last_event, missing ICU discharge times are inferred from the
last dynamic event and mortality labels/time steps are recomputed.

Output keys: x, y=[die,plasma,crrt,delayed], names, icu_intime, icu_outtime,
death_time_steps, crrt_events, crrt_time_steps, and unset train/val/test indices.
Run process_data.py and process_label.py first. From the package root:
  python -B data/renmin/align.py --x_path data/renmin/x_data_full.pkl \
      --out data/renmin/renmin_v2.4.pkl --impute_out_last_event"""
import argparse
import os

import pandas as pd

import common

X_PATH = os.path.join(common.CACHE_DIR, "x_data.pkl")
Y_PATH = os.path.join(common.CACHE_DIR, "y_data.pkl")
OUT_PATH = os.path.join(common.CACHE_DIR, "final_data.pkl")
SCHEMA_PATH = os.path.join(common.CACHE_DIR, "source_schema.md")


def _patient(sid):
    return str(sid).rsplit("_", 1)[0]


def _drop_absurd_events(x_data, max_hours):
    """Remove dynamic events beyond max_hours; leave static t=0 events unchanged.

Return (filtered x_data, removed-event count). None or nonpositive limits
disable this check. Alignment rejects stays with no remaining dynamic events."""
    if not max_hours or max_hours <= 0:
        return x_data, 0
    dropped = 0
    out = {}
    for sid, quads in x_data.items():
        kept = [q for q in quads
                if q[1] in common.STATIC_FEATURE_NAMES or q[0] <= max_hours]
        dropped += len(quads) - len(kept)
        out[sid] = kept
    return out, dropped


def _reanchor_repaired_stays(x_data):
    """Shift repaired stays from the old ICU-admission anchor to the new anchor.

Subtract the admission-time change from dynamic event hours and drop negative
times. Static events stay at t=0. Skip stays already anchored to the corrected
time when applying the shift would put the latest dynamic time below zero.
Return the data, number of reanchored stays, and number of removed events."""
    n_stay = 0
    n_drop = 0
    for sid, (old_in, new_in) in common.INTIME_REPAIRS.items():
        quads = x_data.get(sid)
        if not quads:
            continue
        shift = (new_in - old_in) / pd.Timedelta(hours=1)
        if shift == 0:
            continue
        dyn = [q[0] for q in quads if q[1] not in common.STATIC_FEATURE_NAMES]
        if not dyn or max(dyn) - shift < 0:
            continue  
        kept = []
        for t, feat, val, unit in quads:
            if feat in common.STATIC_FEATURE_NAMES:
                kept.append((t, feat, val, unit))
                continue
            t2 = t - shift
            if t2 >= 0:
                kept.append((t2, feat, val, unit))
        n_drop += len(quads) - len(kept)
        x_data[sid] = kept  
        n_stay += 1
    return x_data, n_stay, n_drop


def _impute_out_times(x_data, cohort):
    """Infer missing ICU discharge times from the last dynamic event.

Return stay_id -> inferred datetime only for stays with dynamic input;
empty stays are not imputed and are subsequently rejected during alignment."""
    icu_in = dict(zip(cohort["stay_id"], cohort[common.ICU_IN_COL]))
    icu_out = dict(zip(cohort["stay_id"], cohort[common.ICU_OUT_COL]))
    imputed = {}
    for sid, quads in x_data.items():
        out_t = icu_out.get(sid)
        if out_t is not None and not pd.isna(out_t):
            continue
        in_t = icu_in.get(sid)
        if in_t is None or pd.isna(in_t):
            continue
        dyn = [q[0] for q in quads if q[1] not in common.STATIC_FEATURE_NAMES]
        if dyn:
            
            
            imputed[sid] = (in_t + pd.Timedelta(hours=max(dyn))).round("s")
    return imputed


def _print_align_report(aligned, x_data, y_data):
    drops = aligned["drops"]
    print("\n" + "=" * 60)
    print("  Alignment funnel")
    print("=" * 60)
    print(f"  x_data stay_id: {len(x_data):,}")
    print(f"  y_data stay_id: {len(y_data):,}")
    for reason, key in [("x without y", "only_x"), ("y without x", "only_y"),
                        ("x has only static events", "empty_x"), ("missing labels (including die=None)", "label_missing")]:
        print(f"  - {reason}: -{drops[key]:,}")
    print(f"  Final samples: {len(aligned['names']):,}")
    print("=" * 60)


def _print_label_distribution(aligned):
    names, ys = aligned["names"], aligned["y"]
    n = len(names)
    if n == 0:
        print("  (no samples)")
        return
    patients = {_patient(s) for s in names}
    print("\n" + "=" * 60)
    print("  Final label counts (stays / patients)")
    print("=" * 60)
    print(f"  Samples: stay_id={n:,}  patient={len(patients):,}")
    for i, key in enumerate(common.LABEL_ORDER):
        pos_idx = [j for j in range(n) if ys[j][i] == 1]
        pos_pat = len({_patient(names[j]) for j in pos_idx})
        print(f"  [{key:<8}] positive stay_id={len(pos_idx):>6,} "
              f"({len(pos_idx)/n*100:>5.2f}%)  patient={pos_pat:>6,}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Align x/y, reject invalid stays, and write the canonical training PKL")
    parser.add_argument("--x_path", default=X_PATH, help="Input x_data PKL path")
    parser.add_argument("--y_path", default=Y_PATH, help="Input y_data PKL path")
    parser.add_argument("--out", default=OUT_PATH, help="Output canonical PKL path")
    parser.add_argument("--schema_out", default=SCHEMA_PATH, help="Output source-schema report path")
    parser.add_argument("--impute_out_last_event", action="store_true",
                        help="Infer missing ICU discharge from the last dynamic event and recompute "
                             "die/death_time_steps; previously undefined mortality becomes "
                             "0/1. Stays with known discharge are unchanged.")
    parser.add_argument("--max_event_hours", type=float, default=8760.0,
                        help="Maximum dynamic-event time in hours (default 8760); remove later events "
                             "caused by source timestamp errors. No effect on valid 48h artifacts; 0 disables.")
    args = parser.parse_args()

    print("Loading x/y ...")
    x_pkl = common.load_pkl(args.x_path)
    y_pkl = common.load_pkl(args.y_path)
    x_data, y_data = x_pkl["data"], y_pkl["data"]
    death_time_steps_src = y_pkl.get("death_time_steps", {})
    crrt_events_src = y_pkl.get("crrt_events", {})
    crrt_time_steps_src = y_pkl.get("crrt_time_steps", {})

    print("Loading ICU admission/discharge times ...")
    cohort = common.load_cohort()

    
    
    cohort_sids = set(cohort["stay_id"])
    nx, ny = len(x_data), len(y_data)
    x_data = {s: q for s, q in x_data.items() if s in cohort_sids}
    y_data = {s: v for s, v in y_data.items() if s in cohort_sids}
    if len(x_data) != nx or len(y_data) != ny:
        print(f"Cohort restriction: x {nx:,}→{len(x_data):,}  y {ny:,}→{len(y_data):,}")

    
    
    x_data, n_reanchor, n_reanchor_drop = _reanchor_repaired_stays(x_data)
    if n_reanchor:
        print(f"ICU-admission repair: reanchored {n_reanchor} stays,"
              f" removed shifted t<0 events: {n_reanchor_drop:,} events")

    
    
    x_data, n_absurd = _drop_absurd_events(x_data, args.max_event_hours)
    if n_absurd:
        print(f"Timestamp sanity filter: remove dynamic events with t>{args.max_event_hours:.0f}h: "
              f"{n_absurd:,} events")

    if args.impute_out_last_event:
        imputed = _impute_out_times(x_data, cohort)
        print(f"Missing ICU discharge inferred from last dynamic event: {len(imputed):,} stay")
        cohort = cohort.copy()
        out_idx = cohort.set_index("stay_id")
        for sid, out_t in imputed.items():
            out_idx.loc[sid, common.ICU_OUT_COL] = out_t
        cohort = out_idx.reset_index()
        
        
        death = common.read_single_table(common.DEATH_FILE)
        die_new = common.compute_die_labels(cohort, death)
        death_time_steps_src = common.compute_death_time_steps(cohort, death)
        changed = 0
        for sid, v in y_data.items():
            new_die = die_new.get(sid)
            if new_die is not None and v.get("die") != new_die:
                changed += 1
            if new_die is not None:
                v["die"] = new_die
        print(f"Recomputed die: {changed:,} changed stay labels (None->0/1)")

    aligned = common.align_samples(x_data, y_data, cohort)

    _print_align_report(aligned, x_data, y_data)
    _print_label_distribution(aligned)

    final = {
        "x": aligned["x"],
        "y": aligned["y"],
        "names": aligned["names"],
        "icu_intime": aligned["icu_intime"],
        "icu_outtime": aligned["icu_outtime"],
        "death_time_steps": [death_time_steps_src.get(name) for name in aligned["names"]],
        "crrt_events": [crrt_events_src.get(name, []) for name in aligned["names"]],
        "crrt_time_steps": [crrt_time_steps_src.get(name) for name in aligned["names"]],
        "train_indices": None,
        "val_indices": None,
        "test_indices": None,
    }
    common.save_pkl(final, args.out)
    print(f"\nSaved canonical data: {args.out}  ({len(final['names']):,} samples)")

    
    schema = common.SourceSchema()
    schema.entries = list(x_pkl.get("sources", [])) + list(y_pkl.get("sources", []))
    schema.dump_markdown(args.schema_out)
    print(f"Saved source-schema report: {args.schema_out}")


if __name__ == "__main__":
    main()
