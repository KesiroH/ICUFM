"""Exact optimizer-step and non-padding event accounting for pretraining."""

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def resolve_vocab_path(dataset: str, override: str | None) -> str:
    return override or os.path.join("vocab", f"{dataset}-v3-vocab.bin")


@dataclass
class TrainingCounters:
    optimizer_steps: int = 0
    processed_events: int = 0
    completed_epochs: int = 0
    local_epoch_events: int = 0

    def observe_batch(self, lengths: Any) -> None:
        self.optimizer_steps += 1
        self.local_epoch_events += int(lengths.sum().item())

    def complete_epoch(self, global_processed_events: int) -> None:
        self.processed_events += int(global_processed_events)
        self.completed_epochs += 1
        self.local_epoch_events = 0


def build_run_metrics(
    *,
    counters: TrainingCounters,
    requested_epochs: int,
    train_loader_steps: int,
    world_size: int,
    batch_size: int,
    status: str,
    results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "configuration": {
            "requested_epochs": int(requested_epochs),
            "train_loader_steps_per_rank": int(train_loader_steps),
            "world_size": int(world_size),
            "batch_size_per_rank": int(batch_size),
        },
        "optimization": {
            "completed_epochs": int(counters.completed_epochs),
            "optimizer_steps": int(counters.optimizer_steps),
            "processed_events": int(counters.processed_events),
        },
        "definitions": {
            "optimizer_steps": (
                "Actual optimizer updates executed by each synchronized DDP rank; "
                "not multiplied by world size."
            ),
            "processed_events": (
                "Sum of non-padding clinical event lengths across disjoint DDP "
                "samples and completed epochs; padding and CLS are excluded."
            ),
        },
    }
    if results is not None:
        payload["results"] = results
    return payload


def write_run_metrics(path: Path | str, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=path.name + ".tmp.", dir=path.parent, text=True
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
