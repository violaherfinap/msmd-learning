"""Model registry: maps a task/config id to a checkpoint on disk."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

STATUS_READY = "ready"
STATUS_PENDING = "pending"


@dataclass(frozen=True)
class ModelEntry:
    task: str
    config_id: str
    label: str
    path: Path | None
    status: str = STATUS_READY
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return self.status == STATUS_READY and self.path is not None and self.path.exists()


def load_registry(path: str | Path) -> dict[str, list[ModelEntry]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    registry: dict[str, list[ModelEntry]] = {}
    base = Path(path).resolve().parent
    for task, entries in payload.items():
        resolved: list[ModelEntry] = []
        for entry in entries:
            raw_path = entry.get("path")
            checkpoint = (base / raw_path) if raw_path else None
            resolved.append(
                ModelEntry(
                    task=task,
                    config_id=str(entry.get("config_id") or entry.get("id") or ""),
                    label=str(entry.get("label", "")),
                    path=checkpoint,
                    status=str(entry.get("status", STATUS_READY)),
                    note=str(entry.get("note", "")),
                    extra={
                        key: value
                        for key, value in entry.items()
                        if key
                        not in {"config_id", "id", "label", "path", "status", "note"}
                    },
                )
            )
        registry[task] = resolved
    return registry


def get_entry(registry: dict[str, list[ModelEntry]], task: str, config_id: str) -> ModelEntry:
    for entry in registry.get(task, []):
        if entry.config_id == config_id:
            if not entry.available:
                raise LookupError(
                    f"Checkpoint {task}/{config_id} belum tersedia "
                    f"(status={entry.status})."
                )
            return entry
    raise KeyError(f"Konfigurasi tidak dikenal: {task}/{config_id}")
