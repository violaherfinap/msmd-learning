"""Command-line smoke test for the deployment prototype.

Examples
--------
    python -m deploy.cli --list
    python -m deploy.cli --window <window_id> --config C3 --scope page
    python -m deploy.cli --error <error_id> --config C4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.inference import DemoStore, Task1Engine, Task2Engine
from src.msmd_models import get_entry, load_registry

DEFAULT_PROCESSED = ROOT / "data" / "demo_processed"
DEFAULT_REGISTRY = ROOT / "deploy" / "assets" / "model_registry.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED))
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    parser.add_argument("--split", default="test")
    parser.add_argument("--config", default="C1", help="Config id Task 1/2")
    parser.add_argument("--window", help="window_id untuk Task 1")
    parser.add_argument("--error", help="error_id untuk Task 2")
    parser.add_argument("--scope", default="page", choices=["page", "five", "full"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--list", action="store_true", help="Tampilkan isi demo store")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    store = DemoStore(args.processed_dir, split=args.split)
    registry = load_registry(args.registry)

    if args.list:
        print(
            json.dumps(
                {
                    "split": store.split,
                    "pages": len(store.pages),
                    "systems": len(store.systems),
                    "noteheads": len(store.noteheads),
                    "windows": len(store.windows),
                    "error_windows": len(store.task2_windows),
                    "pieces": sorted(store.pages["piece"].unique().tolist()),
                    "noteheads_per_page": store.pages.set_index("page_id")[
                        "n_systems"
                    ].to_dict(),
                    "task1_ready": [
                        entry.config_id for entry in registry["task1"] if entry.available
                    ],
                    "task2_ready": [
                        entry.config_id for entry in registry["task2"] if entry.available
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    if args.window:
        entry = get_entry(registry, "task1", args.config)
        started = time.perf_counter()
        engine = Task1Engine(store, entry.path, device=args.device)
        result = engine.rank(args.window, scope=args.scope, top_k=args.top_k)
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        result["config"] = args.config
        result["run_id"] = engine.run_id
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    if args.error:
        entry = get_entry(registry, "task2", args.config)
        started = time.perf_counter()
        engine = Task2Engine(store, entry.path, device=args.device)
        result = engine.classify(args.error)
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        result["config"] = args.config
        result["run_id"] = engine.run_id
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    first = store.windows.iloc[0]
    first_error = store.task2_windows.iloc[0]
    print(
        json.dumps(
            {
                "hint": "Gunakan --window / --error / --list",
                "example_window_id": str(first["window_id"]),
                "example_error_id": str(first_error["error_id"]),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
