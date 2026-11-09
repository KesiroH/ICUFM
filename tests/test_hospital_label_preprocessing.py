"""Synthetic hospital three-label, mortality, and alignment checks; no torch required."""

import contextlib
import importlib.util
import io
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "renmin"
ANCHOR = pd.Timestamp("2024-01-01 00:00:00")


def _load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, SOURCE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COMMON = _load_module("hospital_label_common_test", "common.py")
with patch.dict(sys.modules, {"common": COMMON}), patch.object(sys, "path", list(sys.path)):
    LABELS = _load_module("hospital_process_label_test", "process_label.py")
    ALIGN = _load_module("hospital_alignment_test", "align.py")
    VENT = _load_module("hospital_vent_intervals_test", "build_vent_intervals.py")


def cohort(*names, missing_out=False):
    return pd.DataFrame({
        "stay_id": list(names),
        COMMON.ICU_IN_COL: [ANCHOR] * len(names),
        COMMON.ICU_OUT_COL: [pd.NaT if missing_out else ANCHOR + pd.Timedelta(hours=200)] * len(names),
    })


def deaths(*rows):
    return pd.DataFrame(rows, columns=["stay_id", COMMON.DEATH_TIME_COL])


def dynamic_events():
    return [(0.0, COMMON.AGE_COL, 60.0, None), (12.0, "synthetic-lab", 1.0, "unit")]


class InHospitalMortalityTests(unittest.TestCase):
    def test_death_during_icu_stay_is_positive(self):
        data = deaths(("synthetic-a_1", ANCHOR + pd.Timedelta(hours=72)))
        source = cohort("synthetic-a_1")
        self.assertEqual(COMMON.compute_die_labels(source, data), {"synthetic-a_1": 1})
        self.assertEqual(COMMON.compute_death_time_steps(source, data)["synthetic-a_1"][1], 72.0)

    def test_death_after_icu_discharge_in_same_visit_is_positive(self):
        event = ANCHOR + pd.Timedelta(hours=240.07)
        source = cohort("synthetic-a_1")
        data = deaths(("synthetic-a_1", event))
        self.assertEqual(COMMON.compute_die_labels(source, data), {"synthetic-a_1": 1})
        self.assertEqual(COMMON.compute_death_time_steps(source, data)["synthetic-a_1"],
                         (event, 240.0))

    def test_patient_and_visit_fields_determine_the_match(self):
        visits = pd.DataFrame({
            COMMON.STAY_ID_PATIENT_COL: ["synthetic-patient", "synthetic-patient"],
            COMMON.STAY_ID_VISIT_COL: ["1/2", "2/2"],
        })
        ids = COMMON.build_stay_id(visits).tolist()
        data = deaths((ids[1], ANCHOR + pd.Timedelta(hours=240)))
        source = cohort(*ids)
        self.assertEqual(COMMON.compute_die_labels(source, data), {ids[0]: 0, ids[1]: 1})
        self.assertIsNone(COMMON.compute_death_time_steps(source, data)[ids[0]])

    def test_other_visit_death_does_not_label_current_visit(self):
        source = cohort("synthetic-a_1")
        data = deaths(("synthetic-a_2", ANCHOR + pd.Timedelta(hours=72)))
        self.assertEqual(COMMON.compute_die_labels(source, data), {"synthetic-a_1": 0})
        self.assertEqual(COMMON.compute_death_time_steps(source, data), {"synthetic-a_1": None})

    def test_no_death_records_gives_zero(self):
        source = cohort("synthetic-a_1", "synthetic-b_1")
        for data in (deaths(), None):
            with self.subTest(data_is_none=data is None):
                self.assertEqual(COMMON.compute_die_labels(source, data),
                                 {"synthetic-a_1": 0, "synthetic-b_1": 0})
                self.assertTrue(all(v is None for v in
                                    COMMON.compute_death_time_steps(source, data).values()))

    def test_record_with_only_invalid_death_times_is_missing(self):
        source = cohort("synthetic-a_1")
        data = deaths(("synthetic-a_1", "not-a-date"), ("synthetic-a_1", ""))
        self.assertEqual(COMMON.compute_die_labels(source, data), {"synthetic-a_1": None})
        self.assertEqual(COMMON.compute_death_time_steps(source, data), {"synthetic-a_1": None})

    def test_duplicate_death_rows_use_earliest_valid_time(self):
        source = cohort("synthetic-a_1")
        data = deaths(("synthetic-a_1", "2024-01-11T00:00:00"),
                      ("synthetic-a_1", "invalid"),
                      ("synthetic-a_1", "2024/01/01 06:00:00"))
        before = data.copy(deep=True)
        self.assertEqual(COMMON.compute_die_labels(source, data), {"synthetic-a_1": 1})
        self.assertEqual(COMMON.compute_death_time_steps(source, data)["synthetic-a_1"],
                         (ANCHOR + pd.Timedelta(hours=6), 6.0))
        pd.testing.assert_frame_equal(data, before)

    def test_missing_icu_discharge_does_not_change_death_label_or_offset(self):
        event = ANCHOR + pd.Timedelta(hours=240)
        data = deaths(("synthetic-a_1", event))
        complete = cohort("synthetic-a_1")
        missing = cohort("synthetic-a_1", missing_out=True)
        self.assertEqual(COMMON.compute_die_labels(complete, data),
                         COMMON.compute_die_labels(missing, data))
        self.assertEqual(COMMON.compute_death_time_steps(complete, data),
                         COMMON.compute_death_time_steps(missing, data))
        without_out_column = missing.drop(columns=[COMMON.ICU_OUT_COL])
        self.assertEqual(COMMON.compute_die_labels(without_out_column, data), {"synthetic-a_1": 1})

    def test_death_before_icu_admission_preserves_negative_offset(self):
        event = ANCHOR - pd.Timedelta(hours=1.01)
        data = deaths(("synthetic-a_1", event))
        source = cohort("synthetic-a_1")
        self.assertEqual(COMMON.compute_die_labels(source, data), {"synthetic-a_1": 1})
        self.assertEqual(COMMON.compute_death_time_steps(source, data)["synthetic-a_1"],
                         (event, -1.1))


class ThreeLabelAlignmentTests(unittest.TestCase):
    def test_exact_three_label_order_is_used(self):
        self.assertEqual(COMMON.LABEL_ORDER, ("die", "crrt", "delayed"))
        result = COMMON.align_samples(
            {"synthetic-a_1": dynamic_events()},
            {"synthetic-a_1": {"delayed": np.int64(1), "crrt": 0.0, "die": True}},
            cohort("synthetic-a_1"))
        self.assertEqual(result["names"], ["synthetic-a_1"])
        self.assertEqual(result["y"], [[1, 0, 1]])
        self.assertTrue(all(type(value) is int for value in result["y"][0]))

    def test_missing_values_are_excluded(self):
        for missing in (None, float("nan"), pd.NA, pd.NaT):
            with self.subTest(missing=str(missing)):
                result = COMMON.align_samples(
                    {"synthetic-a_1": dynamic_events()},
                    {"synthetic-a_1": {"die": missing, "crrt": 0, "delayed": 0}},
                    cohort("synthetic-a_1"))
                self.assertEqual(result["y"], [])
                self.assertEqual(result["drops"]["label_missing"], 1)

    def test_invalid_label_keys_and_four_value_rows_are_rejected(self):
        bad_rows = [
            {"die": 0, "crrt": 0, "delayed": 0, "extra": 0},
            {"die": 0, "crrt": 0},
            [0, 0, 0, 0],
        ]
        for row in bad_rows:
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "exactly die, crrt, delayed"):
                COMMON.align_samples({"synthetic-a_1": dynamic_events()},
                                     {"synthetic-a_1": row}, cohort("synthetic-a_1"))

    def test_nonbinary_or_nonnumeric_values_are_rejected(self):
        for value in (-1, 2, 0.5, np.inf, "1", [], 1 + 0j):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "binary or missing"):
                COMMON.align_samples(
                    {"synthetic-a_1": dynamic_events()},
                    {"synthetic-a_1": {"die": value, "crrt": 0, "delayed": 0}},
                    cohort("synthetic-a_1"))

    def test_alternative_label_order_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "label order"):
            COMMON.align_samples({}, {}, cohort(), label_order=("die", "delayed", "crrt"))

    def test_unmatched_and_static_only_drop_counts_are_preserved(self):
        result = COMMON.align_samples(
            {"synthetic-x_1": dynamic_events(),
             "synthetic-static_1": [(0.0, COMMON.AGE_COL, 60.0, None)]},
            {"synthetic-y_1": {"die": 0, "crrt": 0, "delayed": 0},
             "synthetic-static_1": {"die": 0, "crrt": 0, "delayed": 0}},
            cohort("synthetic-x_1", "synthetic-y_1", "synthetic-static_1"))
        self.assertEqual(result["drops"],
                         {"only_x": 1, "only_y": 1, "empty_x": 1, "label_missing": 0})
        self.assertEqual(result["names"], [])

    def test_crrt_and_ventilation_matching_rules_remain(self):
        self.assertEqual(set(COMMON.LABEL_KEYWORDS), {"crrt", "invasive"})
        self.assertEqual(len(set(COMMON.LEAKAGE_KEYWORDS)), 20)
        for name in ("CRRT", "连续性肾脏替代治疗", "人工肝", "机械通气", "气管插管"):
            self.assertTrue(COMMON.is_leakage_name(name), name)
        self.assertFalse(COMMON.is_leakage_name("synthetic-diagnosis"))


class HospitalEntrypointTests(unittest.TestCase):
    def test_process_label_generates_three_labels_and_crrt_time_without_stop(self):
        source = cohort("synthetic-a_1", "synthetic-b_1", "synthetic-c_1")
        data = deaths(("synthetic-a_1", ANCHOR + pd.Timedelta(hours=240)),
                      ("synthetic-b_1", "invalid"))
        orders = pd.DataFrame([
            {"stay_id": "synthetic-a_1", COMMON.ORDER_NAME_COL: "连续性肾脏替代治疗",
             COMMON.ORDER_START_COL: ANCHOR + pd.Timedelta(hours=16), COMMON.ORDER_STOP_COL: pd.NaT},
            {"stay_id": "synthetic-a_1", COMMON.ORDER_NAME_COL: "有创呼吸机辅助通气",
             COMMON.ORDER_START_COL: ANCHOR + pd.Timedelta(hours=4),
             COMMON.ORDER_STOP_COL: ANCHOR + pd.Timedelta(hours=196)},
        ])
        with patch.object(COMMON, "load_cohort", return_value=source), \
                patch.object(COMMON, "read_single_table", return_value=data), \
                patch.object(COMMON, "read_prefixed_tables", side_effect=[orders, pd.DataFrame()]) as read, \
                patch.object(COMMON, "save_pkl") as save, contextlib.redirect_stdout(io.StringIO()):
            LABELS.main()
        result = save.call_args.args[0]
        self.assertEqual(result["data"]["synthetic-a_1"], {"die": 1, "crrt": 1, "delayed": 1})
        self.assertEqual(result["data"]["synthetic-b_1"], {"die": None, "crrt": 0, "delayed": 0})
        self.assertEqual(result["data"]["synthetic-c_1"], {"die": 0, "crrt": 0, "delayed": 0})
        self.assertTrue(all(set(row) == set(COMMON.LABEL_ORDER) for row in result["data"].values()))
        self.assertEqual(result["crrt_events"]["synthetic-a_1"], [])
        self.assertEqual(result["crrt_time_steps"]["synthetic-a_1"][1], 16.0)
        self.assertEqual(read.call_args_list[0].kwargs["conditions"][0][2],
                         COMMON.LABEL_KEYWORDS["crrt"] + COMMON.LABEL_KEYWORDS["invasive"])

    def test_alignment_imputation_does_not_recompute_mortality(self):
        sid = "synthetic-a_1"
        event = ANCHOR + pd.Timedelta(hours=240)
        payloads = [
            {"data": {sid: dynamic_events()}, "sources": []},
            {"data": {sid: {"die": 1, "crrt": 0, "delayed": 0}},
             "death_time_steps": {sid: (event, 240.0)}, "sources": []},
        ]
        outputs = []
        for impute in (False, True):
            argv = ["align.py"] + (["--impute_out_last_event"] if impute else [])
            with patch.object(sys, "argv", argv), \
                    patch.object(COMMON, "load_pkl", side_effect=payloads), \
                    patch.object(COMMON, "load_cohort", return_value=cohort(sid, missing_out=True)), \
                    patch.object(COMMON, "INTIME_REPAIRS", {}), \
                    patch.object(COMMON, "read_single_table") as read_death, \
                    patch.object(COMMON, "compute_die_labels") as compute_die, \
                    patch.object(COMMON, "compute_death_time_steps") as compute_steps, \
                    patch.object(COMMON, "save_pkl") as save, \
                    patch.object(COMMON.SourceSchema, "dump_markdown"), \
                    contextlib.redirect_stdout(io.StringIO()):
                ALIGN.main()
            read_death.assert_not_called()
            compute_die.assert_not_called()
            compute_steps.assert_not_called()
            outputs.append(save.call_args.args[0])
        self.assertEqual(outputs[0]["y"], [[1, 0, 0]])
        self.assertEqual(outputs[0]["y"], outputs[1]["y"])
        self.assertEqual(outputs[0]["death_time_steps"], outputs[1]["death_time_steps"])
        self.assertEqual(outputs[0]["icu_outtime"], [None])
        self.assertEqual(outputs[1]["icu_outtime"], [ANCHOR + pd.Timedelta(hours=12)])

    def test_ventilation_sidecar_uses_current_keyword_configuration(self):
        sid = "synthetic-a_1"
        orders = pd.DataFrame([
            {"stay_id": sid, COMMON.ORDER_NAME_COL: "有创呼吸机辅助通气",
             COMMON.ORDER_START_COL: ANCHOR + pd.Timedelta(hours=1),
             COMMON.ORDER_STOP_COL: ANCHOR + pd.Timedelta(hours=8)},
        ])
        nursing = pd.DataFrame([
            {"stay_id": sid, COMMON.NURSING_TIME_COL: ANCHOR + pd.Timedelta(hours=4)},
        ])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "synthetic.pkl"
            with path.open("wb") as handle:
                pickle.dump({"names": [sid], "icu_intime": [ANCHOR],
                             "icu_outtime": [ANCHOR + pd.Timedelta(hours=200)]}, handle)
            with patch.object(COMMON, "read_prefixed_tables", side_effect=[orders, nursing]) as read, \
                    contextlib.redirect_stdout(io.StringIO()):
                output = VENT.build_vent_intervals(str(path))
            with open(output, "rb") as handle:
                self.assertEqual(pickle.load(handle), {sid: [(1.0, 8.0), (4.0, 5.0)]})
        self.assertEqual(read.call_args_list[0].kwargs["conditions"][0][2],
                         COMMON.LABEL_KEYWORDS["crrt"] + COMMON.LABEL_KEYWORDS["invasive"])


if __name__ == "__main__":
    unittest.main()
