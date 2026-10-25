"""Downstream adapters for database-specific identifier vocabularies."""

from __future__ import annotations

import torch
import pickle
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from ehrfm_pretrain.dataset.identifier import DatabaseIdentifierVocab
from renmin_more_time import _iter_atomic_quads, _is_categorical_event


def inventory_from_datasets(*datasets):
    labs, concepts = set(), set()
    for dataset in datasets:
        for record in dataset.data:
            labs.update(record["lab"])
            concepts.update(value for value in record.get("cat_value_name", [])
                            if value is not None)
    return sorted(labs), sorted(concepts)


def inventory_from_renmin_pickle(data_path):
    """Collect identifier vocabulary entries from the canonical hospital PKL."""
    with open(data_path, "rb") as handle:
        data = pickle.load(handle)
    labs, concepts = set(), set()
    for stay in data["x"]:
        for _, feature, value, unit in _iter_atomic_quads(stay):
            if _is_categorical_event(feature, unit):
                labs.add(str(feature))
                concepts.add(str(value))
            else:
                labs.add(str(feature) + (" " + str(unit)
                                         if unit is not None and str(unit) else ""))
    return sorted(labs), sorted(concepts)


class IdentifierDownstreamDataset(Dataset):
    def __init__(self, dataset, vocab, namespace, max_length=1024):
        self.data = dataset.data
        self.vocab = vocab
        self.namespace = namespace
        self.max_length = int(max_length)
        for attribute in ("sample_ids", "cluster_ids"):
            if hasattr(dataset, attribute):
                setattr(self, attribute, getattr(dataset, attribute))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        record = self.data[index]
        length = min(len(record["time"]), self.max_length)
        labs = record["lab"][:length]
        concepts = record.get("cat_value_name", [None] * length)[:length]
        return {
            "time": torch.tensor(record["time"][:length], dtype=torch.float32),
            "lab_ids": torch.tensor([
                self.vocab.lab_id(self.namespace, token) for token in labs
            ], dtype=torch.long),
            "value": torch.tensor(record["value"][:length], dtype=torch.long),
            "concept_ids": torch.tensor([
                0 if token is None else self.vocab.concept_id(self.namespace, token)
                for token in concepts
            ], dtype=torch.long),
            "length": length,
            "labels": int(record["labels"]),
        }


def identifier_downstream_collate(features):
    batch = {}
    for key in features[0]:
        values = [feature[key] for feature in features]
        if key in {"time", "lab_ids", "value", "concept_ids"}:
            batch[key] = pad_sequence(values, batch_first=True)
        else:
            batch[key] = torch.tensor(values)
    return batch
