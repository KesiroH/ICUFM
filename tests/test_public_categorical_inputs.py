"""Regress public categorical-event inputs to downstream models."""

import unittest

import torch

from dataset.dataloader import CustomDataset
from models.count_features import CountFeatureExtractor


class _TokenizerStub:
    embed_dim = 3

    def __init__(self):
        self.vocab_dict = {
            "Diagnosis": torch.tensor([1.0, 0.0, 0.0]),
            "Procedure": torch.tensor([0.0, 1.0, 0.0]),
            "Drug": torch.tensor([0.0, 0.0, 1.0]),
            "sepsis": torch.tensor([1.0, 1.0, 0.0]),
            "dialysis": torch.tensor([0.0, 1.0, 1.0]),
            "norepinephrine": torch.tensor([1.0, 0.0, 1.0]),
        }

    def encode(self, texts):
        return [self.vocab_dict[text] for text in texts]


class TestPublicCategoricalInputs(unittest.TestCase):
    def test_neural_input_marks_public_concepts_as_categorical(self):
        dataset = CustomDataset([{
            "time": [0.0, 1.0, 2.0],
            "lab": ["Diagnosis", "Procedure", "Drug"],
            "value": [0, 0, 0],
            "cat_value_name": ["sepsis", "dialysis", "norepinephrine"],
            "labels": 1,
        }])
        dataset.prepare(_TokenizerStub(), max_length=1024)

        item = dataset[0]

        self.assertEqual(item["cat_type"].tolist(), [1, 2, 3])
        self.assertTrue(torch.equal(
            item["cat_value_raw"],
            torch.tensor([[1.0, 1.0, 0.0],
                          [0.0, 1.0, 1.0],
                          [1.0, 0.0, 1.0]]),
        ))

    def test_count_features_keep_public_categorical_concepts(self):
        quads = [[
            (0.0, "Diagnosis", "sepsis", None),
            (0.0, "Procedure", "dialysis", None),
            (1.0, "Drug", "norepinephrine", None),
        ]]
        extractor = CountFeatureExtractor({}, min_support=1, include_global=True)

        columns = extractor.build_feature_space(quads)
        matrix = extractor.to_matrix(quads)

        for name in (
            "event__Diagnosis=sepsis",
            "event__Procedure=dialysis",
            "event__Drug=norepinephrine",
            "Diagnosis__count",
            "Procedure__count",
            "Drug__count",
        ):
            self.assertIn(name, columns)
            self.assertEqual(matrix[0, columns.index(name)], 1.0)
        self.assertEqual(matrix[0, columns.index("global__n_event")], 3.0)


if __name__ == "__main__":
    unittest.main()
