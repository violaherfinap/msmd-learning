"""Pre-compute Task 1 embeddings for every ready configuration.

The first ranking request for a checkpoint must embed all noteheads and windows
(~1 minute on CPU). Doing it once during setup keeps the demo responsive.

    python scripts/warmup_embeddings.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.inference import DemoStore, Task1Engine, Task2Engine
from src.msmd_models import get_entry, load_registry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--processed-dir",
        default=str(
            ROOT / "deploy" / "assets" / "demo"
            if (ROOT / "deploy" / "assets" / "demo" / "windows_test.parquet").exists()
            else ROOT / "data" / "demo_processed"
        ),
    )
    parser.add_argument("--registry", default=str(ROOT / "deploy" / "assets" / "model_registry.json"))
    args = parser.parse_args()

    store = DemoStore(args.processed_dir, split="test")
    registry = load_registry(args.registry)
    window_id = str(store.windows.iloc[0]["window_id"])
    error_id = str(store.task2_windows.iloc[0]["error_id"])

    for entry in registry["task1"]:
        if not entry.available:
            continue
        started = time.perf_counter()
        engine = Task1Engine(store, entry.path)
        engine.notehead_embeddings
        engine.window_embeddings
        engine.rank(window_id, scope="page", top_k=3)
        print(
            f"task1 {entry.config_id}: {time.perf_counter() - started:.1f}s",
            flush=True,
        )

    for entry in registry["task2"]:
        if not entry.available:
            continue
        started = time.perf_counter()
        Task2Engine(store, entry.path).classify(error_id)
        print(
            f"task2 {entry.config_id}: {time.perf_counter() - started:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
