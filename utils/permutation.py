"""Audit event-order permutations within identical timestamps."""

from __future__ import annotations

import numpy as np
import torch


TOKEN_KEYS = (
    "time", "lab", "value", "cat_type", "cat_value_raw", "is_event",
    "lab_ids", "concept_ids",
)


def permute_within_timestamps(batch, rng):
    """Permute all token attributes together only among valid positions sharing a timestamp."""
    output = {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    for row, length_value in enumerate(batch["length"]):
        length = int(length_value)
        times = batch["time"][row, :length].detach().cpu().numpy()
        permutation = np.arange(length)
        for timestamp in np.unique(times):
            positions = np.flatnonzero(times == timestamp)
            permutation[positions] = rng.permutation(positions)
        index = torch.tensor(permutation, device=batch["time"].device)
        for key in TOKEN_KEYS:
            if key in output:
                output[key][row, :length] = batch[key][row, index]
    return output


def summarize_permutation_results(probability_changes, cosine_similarities):
    probability_changes = np.asarray(probability_changes, dtype=float)
    cosine_similarities = np.asarray(cosine_similarities, dtype=float)
    pq = np.percentile(probability_changes, [25, 50, 75, 99])
    cq = np.percentile(cosine_similarities, [25, 50, 75])
    return {
        "probability_median": float(pq[1]),
        "probability_q1": float(pq[0]),
        "probability_q3": float(pq[2]),
        "probability_p99": float(pq[3]),
        "probability_max": float(probability_changes.max()),
        "cosine_median": float(cq[1]),
        "cosine_q1": float(cq[0]),
        "cosine_q3": float(cq[2]),
        "cosine_min": float(cosine_similarities.min()),
    }
