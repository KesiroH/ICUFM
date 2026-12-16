"""Immutable configuration for the current shared public-patient-partition experiments."""

import os
from dataclasses import asdict, dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SEED = 67736
BOOTSTRAP_SEED = 3407
BOOTSTRAP_REPLICATES = 2000
EXCLUSION_COUNT = 2594
EXCLUSION_LIST = Path(
    "reusable_exclusion_list/mimiciii_excluded_2594_subject_ids.txt"
)
EXCLUSION_PAIRS = Path(
    "reusable_exclusion_list/mimiciii_excluded_2594_pairs.csv"
)
SOURCE_DATA = {
    "mimiciii": Path("pretrain_data/mimic3_336h.pkl"),
    "mimiciv": Path("pretrain_data/mimic4_336h.pkl"),
    "eicu": Path("pretrain_data/eicu_48h.pkl"),
}
DEDUP_DATA = {
    "mimiciii": Path("pretrain_data/mimic3_336h_dedup2594.pkl"),
    "mimiciv": SOURCE_DATA["mimiciv"],
    "eicu": SOURCE_DATA["eicu"],
}
CANONICAL_DATA = {
    "mimiciii": Path(
        "pretrain_data/mimic3_336h_dedup2594_no_untimed_icd.pkl"
    ),
    "mimiciv": Path("pretrain_data/mimic4_336h_no_untimed_icd.pkl"),
    "eicu": SOURCE_DATA["eicu"],
}
DATASET_BY_DATABASE = {
    "mimiciii": "mimiciii_mortality",
    "mimiciv": "mimiciv_mortality",
    "eicu": "eicu_mortality",
}
WINDOW_BY_DATABASE = {"mimiciii": 336, "mimiciv": 336, "eicu": 48}
LANDMARK_BY_DATABASE = {"mimiciii": 48.0, "mimiciv": 48.0, "eicu": None}
MODELS = ("ehrfm", "gru", "transformer", "mlp", "logreg")
OUTPUT_ROOT = Path(
    os.environ.get("ICUFM_V30_OUTPUT_ROOT")
    or os.environ.get(
        "EHRFM_V30_OUTPUT_ROOT",
        REPO_ROOT / "export/v3.0_public_split67736",
    )
).resolve()
LOG_ROOT = Path(
    os.environ.get("ICUFM_V30_LOG_ROOT")
    or os.environ.get(
        "EHRFM_V30_LOG_ROOT",
        REPO_ROOT / "logs/logs_v3.0_public_split67736",
    )
).resolve()
SPLIT_ROOT = OUTPUT_ROOT / "patient_splits_no_untimed_icd"
CACHE_ROOT = OUTPUT_ROOT / "cache_splits_no_untimed_icd"
PRETRAIN_ROOT = OUTPUT_ROOT / "pretraining/semantic_grouped_no_untimed_icd"
PRETRAIN_CHECKPOINT = PRETRAIN_ROOT / f"all/{SEED}/checkpoint-best.pth"
VOCAB_PATH = Path(
    os.environ.get("ICUFM_V30_VOCAB_PATH")
    or os.environ.get(
        "EHRFM_V30_VOCAB_PATH",
        REPO_ROOT / "runtime/review/vocab/pretrain_semantic.bin",
    )
).resolve()


@dataclass(frozen=True)
class DownstreamUnit:
    database: str
    dataset: str
    model: str
    data_relpath: str
    landmark_hours: float | None
    seed: int = SEED

    @property
    def unit_id(self):
        return f"{self.dataset}/{self.model}"

    @property
    def output_relpath(self):
        return f"downstream/{self.dataset}/{self.model}/{self.seed}"


def build_downstream_units():
    units = []
    for database in ("mimiciii", "mimiciv", "eicu"):
        units.extend(DownstreamUnit(
            database=database,
            dataset=DATASET_BY_DATABASE[database],
            model=model,
            data_relpath=str(CANONICAL_DATA[database]),
            landmark_hours=LANDMARK_BY_DATABASE[database],
        ) for model in MODELS)
    if len(units) != 15 or len({unit.unit_id for unit in units}) != 15:
        raise AssertionError("The downstream matrix must contain 15 unique units")
    return units


def unit_to_dict(unit):
    return asdict(unit) | {
        "unit_id": unit.unit_id,
        "output_relpath": unit.output_relpath,
    }
