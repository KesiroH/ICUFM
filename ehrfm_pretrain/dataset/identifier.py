"""Database-specific identifier vocabularies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

try:
    from .dataloader import (
        select_grouped_targets, select_matched_eventwise_targets,
    )
except ImportError:
    from dataset.dataloader import (
        select_grouped_targets, select_matched_eventwise_targets,
    )


@dataclass(frozen=True)
class _Namespace:
    lab_start: int
    lab_tokens: tuple[str, ...]
    concept_start: int
    concept_tokens: tuple[str, ...]


class DatabaseIdentifierVocab:
    """Assign disjoint global ID ranges to each database and input channel."""

    PAD_ID = 0

    def __init__(self, namespaces):
        self._namespaces = dict(namespaces)
        self._lab_lookup = {}
        self._concept_lookup = {}
        for database, namespace in self._namespaces.items():
            self._lab_lookup[database] = {
                token: namespace.lab_start + offset
                for offset, token in enumerate(namespace.lab_tokens)
            }
            self._concept_lookup[database] = {
                token: namespace.concept_start + offset
                for offset, token in enumerate(namespace.concept_tokens)
            }
        self._size = self._base_size()

    def _base_size(self):
        last = 1
        for namespace in self._namespaces.values():
            last = max(last, namespace.lab_start + len(namespace.lab_tokens),
                       namespace.concept_start + len(namespace.concept_tokens))
        return last

    @classmethod
    def from_inventories(cls, inventories):
        cursor = 1
        namespaces = {}
        for database in sorted(inventories):
            lab_tokens = tuple(sorted(set(inventories[database]["labs"])))
            concept_tokens = tuple(sorted(set(inventories[database]["concepts"])))
            lab_start = cursor
            cursor += len(lab_tokens)
            concept_start = cursor
            cursor += len(concept_tokens)
            namespaces[database] = _Namespace(
                lab_start, lab_tokens, concept_start, concept_tokens
            )
        return cls(namespaces)

    def with_namespace(self, database, labs, concepts):
        inventories = self.to_inventories()
        inventories[database] = {"labs": list(labs), "concepts": list(concepts)}
        return type(self).from_inventories(inventories)

    def extended_namespace(self, database, labs, concepts):
        """Preserve existing IDs and append new downstream strings to the global vocabulary."""
        if database not in self._namespaces:
            raise KeyError(f"Unknown database namespace: {database}")
        result = type(self)(self._namespaces)
        result._lab_lookup = {key: dict(value)
                              for key, value in self._lab_lookup.items()}
        result._concept_lookup = {key: dict(value)
                                  for key, value in self._concept_lookup.items()}
        cursor = self.size
        for token in sorted(set(labs) - set(result._lab_lookup[database])):
            result._lab_lookup[database][token] = cursor
            cursor += 1
        for token in sorted(set(concepts) - set(result._concept_lookup[database])):
            result._concept_lookup[database][token] = cursor
            cursor += 1
        result._size = cursor
        return result

    def to_inventories(self):
        return {
            database: {
                "labs": list(namespace.lab_tokens),
                "concepts": list(namespace.concept_tokens),
            }
            for database, namespace in self._namespaces.items()
        }

    def to_dict(self):
        return {
            "namespaces": self.to_inventories(),
            "lab_ids": self._lab_lookup,
            "concept_ids": self._concept_lookup,
            "size": self.size,
        }

    @classmethod
    def from_dict(cls, payload):
        result = cls.from_inventories(payload["namespaces"])
        if "lab_ids" in payload and "concept_ids" in payload:
            result._lab_lookup = {
                database: {token: int(index) for token, index in values.items()}
                for database, values in payload["lab_ids"].items()
            }
            result._concept_lookup = {
                database: {token: int(index) for token, index in values.items()}
                for database, values in payload["concept_ids"].items()
            }
            result._size = int(payload["size"])
        return result

    @property
    def databases(self):
        return tuple(sorted(self._namespaces))

    @property
    def size(self):
        return self._size

    def lab_id(self, database, token):
        return self._lab_lookup[database][token]

    def concept_id(self, database, token):
        return self._concept_lookup[database][token]

    def concept_slice(self, database):
        namespace = self._namespaces[database]
        return namespace.concept_start, len(namespace.concept_tokens)

    def concept_size(self, database):
        return self.concept_slice(database)[1]


class IdentifierDatasetView(Dataset):
    """Map compact semantic splits to database-specific IDs without copying event arrays."""

    def __init__(self, dataset, vocab, database, mask_strategy, mask_ratio=0.25):
        if not getattr(dataset, "_codified", False):
            raise ValueError("IdentifierDatasetView requires a codified dataset")
        self.dataset = dataset
        self.vocab = vocab
        self.database = database
        self.database_index = vocab.databases.index(database)
        self.mask_strategy = mask_strategy
        self.mask_ratio = float(mask_ratio)
        self._lab_ids = torch.tensor([
            vocab.lab_id(database, token) for token in dataset._lab_strings
        ], dtype=torch.long)
        self._concept_ids = torch.tensor(
            [0] + [vocab.concept_id(database, token)
                   for token in dataset._cat_strings], dtype=torch.long
        )
        categorical_types = {"Diagnosis", "Procedure", "Drug"}
        self._categorical_labs = torch.tensor([
            token in categorical_types for token in dataset._lab_strings
        ], dtype=torch.bool)

    def __len__(self):
        return len(self.dataset.data)

    def __getitem__(self, index):
        record = self.dataset.data[index]
        lab_codes = torch.from_numpy(record["lab_code"]).long()
        cat_codes = torch.from_numpy(record["cat_code"]).long()
        time = torch.from_numpy(record["time"])
        value = torch.from_numpy(record["value"]).long()
        categorical = self._categorical_labs[lab_codes].numpy()
        selector = (select_grouped_targets if self.mask_strategy == "grouped"
                    else select_matched_eventwise_targets)
        value_mask, cat_pred_mask = selector(
            time.numpy(), categorical, self.mask_ratio, np.random
        )
        return {
            "time": time,
            "lab_ids": self._lab_ids[lab_codes],
            "value": value,
            "concept_ids": self._concept_ids[cat_codes],
            "database_id": self.database_index,
            "value_mask": torch.tensor(value_mask, dtype=torch.bool),
            "cat_pred_mask": torch.tensor(cat_pred_mask, dtype=torch.bool),
            "length": int(record["length"]),
            "labels": record.get("labels", 0),
        }


def identifier_collate_fn(features):
    """Assemble an identifier-pretraining batch."""
    padded = {"time", "lab_ids", "value", "concept_ids",
              "value_mask", "cat_pred_mask"}
    batch = {}
    for key in features[0]:
        values = [feature[key] for feature in features]
        if key in padded:
            batch[key] = pad_sequence(values, batch_first=True)
        else:
            batch[key] = torch.tensor(values)
    return batch
