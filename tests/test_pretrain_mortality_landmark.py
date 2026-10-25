"""Check public mortality exclusions, landmark windows, and token truncation."""

import hashlib
import pickle
import tempfile
import unittest
from pathlib import Path

from dataset.pretrain_mortality import load_pretrain_mortality_common
from dataset.pretrain_mortality import public_mortality_loader_kwargs


def _event(time, value):
    return (time, "lab", float(value), "u")


class TestPublicMortalityLandmark(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.data_path = root / "public.pkl"
        self.exclusion_path = root / "exclude.txt"

        names, x, y = [], [], []
        for patient in range(120):
            subject = str(1000 + patient)
            names.append(subject)
            
            events = [
                _event(12, patient * 10 + 2),
                _event(-1, patient * 10 + 0),
                _event(2, patient * 10 + 1),
                _event(47.5, patient * 10 + 3),
                _event(48, patient * 10 + 4),
            ]
            x.append([events])
            
            duration = 24 if patient == 1 else 72
            y.append([(duration, int(patient % 5 == 0))])
        with self.data_path.open("wb") as handle:
            pickle.dump({"name": names, "x": x, "y": y}, handle)
        self.exclusion_path.write_text("1000\n", encoding="utf-8")
        self.partition_path = root / "partitions.pkl"
        with self.partition_path.open("wb") as handle:
            pickle.dump({
                "schema_version": 1, "seed": 67736, "n_patients": len(names),
                "subject_order_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
                "partitions": {"train": list(range(96)),
                               "validation": list(range(96, 108)),
                               "test": list(range(108, 120))},
            }, handle)

    def tearDown(self):
        self.tmp.cleanup()

    def test_fixed_partitions_landmark_and_time_ordered_cap(self):
        result = load_pretrain_mortality_common(
            self.data_path,
            seed=67736,
            patient_partitions_path=self.partition_path,
            landmark_hours=48,
            max_tokens=2,
        )
        x, y, names, train, val, test, folds = result

        
        self.assertEqual(len(x), 120)
        kept = sorted(train + val + test)
        self.assertEqual(len(kept), 119)
        self.assertEqual(sum(len(fold) for fold in folds), len(train))

        
        for index in kept:
            self.assertEqual([event[0] for event in x[index]], [2, 12])

        patient_sets = [
            {names[index].rsplit("_", 1)[0] for index in split}
            for split in (train, val, test)
        ]
        self.assertFalse(patient_sets[0] & patient_sets[1])
        self.assertFalse(patient_sets[0] & patient_sets[2])
        self.assertFalse(patient_sets[1] & patient_sets[2])

    def test_missing_current_partitions_is_rejected(self):
        self.exclusion_path.write_text("does-not-exist\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "require explicit patient partitions"):
            load_pretrain_mortality_common(
                self.data_path,
                seed=67736,
                exclusion_subject_ids_path=self.exclusion_path,
                landmark_hours=48,
                max_tokens=1024,
            )

    def test_cli_values_are_forwarded_only_to_public_mortality(self):
        kwargs = public_mortality_loader_kwargs(
            "mimiciii_mortality", 48, 1024, "exclude.txt"
        )
        self.assertEqual(kwargs, {
            "landmark_hours": 48,
            "max_tokens": 1024,
            "exclusion_subject_ids_path": "exclude.txt",
        })
        self.assertEqual(
            public_mortality_loader_kwargs(
                "mimiciv_mortality", 48, 1024, None
            ),
            {
                "landmark_hours": 48,
                "max_tokens": 1024,
                "exclusion_subject_ids_path": None,
            },
        )
        with self.assertRaisesRegex(ValueError, "only support public mortality"):
            public_mortality_loader_kwargs(
                "renmin_mortality_time", 48, 1024, None
            )

if __name__ == "__main__":
    unittest.main()
