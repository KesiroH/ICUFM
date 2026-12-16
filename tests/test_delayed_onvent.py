"""Regress on-ventilation landmark eligibility and >=168-hour labels.

Synthetic PKLs/sidecars check each boundary. The optional authorized-data
anchor retains the historical manual expectation of 3886 stays and 1748
positives; it requires explicit ICUFM_RUN_AUTHORIZED_DATA_TESTS=1 and local data.
Run from the package root: PYTHONPATH=. python -B tests/test_delayed_onvent.py."""
import os
import pickle
import tempfile
import unittest
from datetime import datetime, timedelta

from renmin_more_time import (
    _delayed_onvent_cohort_and_labels,
    _vent_intervals_sidecar_path,
)

_T0 = datetime(2024, 1, 1, 0, 0, 0)


def _dt(h):
    return _T0 + timedelta(hours=h)



CASES = [
    
    ("a_1", _dt(0), _dt(100), [(10, 60)], True, 0),          
    ("b_1", _dt(0), _dt(300), [(5, 200)], True, 1),          # span 195h >= 168
    ("c_1", _dt(0), _dt(300), [(5, 30)], False, None),       
    ("d_1", _dt(0), _dt(30), [(0, 60)], False, None),        # ICU<48h
    ("e_1", _dt(0), _dt(300), None, False, None),            
    ("f_1", _dt(0), _dt(500), [(0, 100), (150, 400)], True, 1),  
    ("g_1", _dt(0), _dt(300), [(10, 178)], True, 1),         
    ("h_1", _dt(0), _dt(300), [(10, 177.9)], True, 0),       # span 167.9 < 168
    ("i_1", _dt(0), _dt(300), [(-130, 60)], False, None),    
    ("j_1", _dt(0), None, [(10, 60)], False, None),          
]


def _write_fixture(tmpdir):
    pkl_path = os.path.join(tmpdir, "synthetic_v24.pkl")
    names, icu_in, icu_out = [], [], []
    iv = {}
    for nm, it, ot, intervals, _keep, _lab in CASES:
        names.append(nm)
        icu_in.append(it)
        icu_out.append(ot)
        if intervals:
            iv[nm] = intervals
    with open(pkl_path, "wb") as f:
        pickle.dump({"names": names, "icu_intime": icu_in, "icu_outtime": icu_out,
                     "x": [[] for _ in names], "y": [[0, 0, 0] for _ in names]}, f)
    with open(_vent_intervals_sidecar_path(pkl_path), "wb") as f:
        pickle.dump(iv, f)
    return pkl_path, names


class TestDelayedOnventCohort(unittest.TestCase):
    def test_cohort_and_labels_synthetic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pkl_path, names = _write_fixture(tmpdir)
            keep_mask, labels = _delayed_onvent_cohort_and_labels(pkl_path)
            for i, (nm, _it, _ot, _iv, exp_keep, exp_lab) in enumerate(CASES):
                self.assertEqual(keep_mask[i], exp_keep, f"{nm} eligibility mismatch")
                if exp_keep:
                    self.assertEqual(labels[i], exp_lab, f"{nm} label mismatch")

    def test_missing_sidecar_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pkl_path = os.path.join(tmpdir, "bare.pkl")
            with open(pkl_path, "wb") as f:
                pickle.dump({"names": ["a_1"], "icu_intime": [_dt(0)],
                             "icu_outtime": [_dt(100)]}, f)
            with self.assertRaises(FileNotFoundError):
                _delayed_onvent_cohort_and_labels(pkl_path)

    @unittest.skipUnless(
        (
            os.environ.get("ICUFM_RUN_AUTHORIZED_DATA_TESTS") == "1"
            or os.environ.get("EHRFM_RUN_AUTHORIZED_DATA_TESTS") == "1"
        )
        and os.path.exists("data/renmin/renmin_v2.4.pkl")
        and os.path.exists("data/renmin/vent_intervals_renmin_v2.4.pkl"),
        "Authorized-data checks are disabled or local inputs unavailable")
    def test_real_data_anchor(self):
        """Check the historical authorized-data cohort-size/positive-count anchor."""
        keep_mask, labels = _delayed_onvent_cohort_and_labels(
            "data/renmin/renmin_v2.4.pkl")
        self.assertEqual(sum(keep_mask), 3886)
        self.assertEqual(sum(labels.values()), 1748)


if __name__ == "__main__":
    unittest.main()
