"""Quick Task 1 sanity check on the demo split.

Ranks systems within the query page for a random sample of windows and reports
Page R@1 / MRR per configuration. This is a deployment sanity check, not the
full-test evaluation reported in the thesis.

    python scripts/eval_demo_quick.py --sample 200
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.inference import DemoStore, Task1Engine
from src.msmd_models import embed_audio_rows, get_entry, load_registry, project_cca


def rank_for_rows(engine: Task1Engine, rows: np.ndarray) -> np.ndarray:
    model = engine.model
    cca = model.cca
    hidden = embed_audio_rows(
        model.audio,
        engine.store.root / f"audio_windows_{engine.store.split}.npy",
        rows,
        batch_size=128,
        device=engine.device,
    ).to(engine.device)
    if cca is not None:
        queries = project_cca(hidden, cca.mean2, cca.V).cpu()
    else:
        queries = torch.nn.functional.normalize(hidden, dim=1).cpu()

    noteheads = engine.store.noteheads.sort_values("crop_row")
    crop_rows = noteheads["crop_row"].to_numpy(dtype=np.int64)
    position = {int(row): index for index, row in enumerate(crop_rows)}
    score_matrix = (engine.notehead_embeddings @ queries.T).numpy()

    systems = engine.store.systems.set_index("system_id")
    ranks = []
    for column, row_index in enumerate(rows):
        window = engine.store.windows.iloc[row_index]
        page_systems = engine.store.systems[
            engine.store.systems["page_id"] == window["page_id"]
        ]["system_id"].tolist()
        scores = {}
        for system_id in page_systems:
            members = engine.store._system_noteheads.get(system_id, [])
            indices = [position[int(member)] for member in members if int(member) in position]
            if indices:
                scores[system_id] = float(score_matrix[indices, column].max())
        true_system = engine.store.notehead_system.get(window["notehead_id"])
        if true_system not in scores:
            continue
        ordered = sorted(scores.values(), reverse=True)
        rank = ordered.index(scores[true_system]) + 1
        ranks.append(rank)
    return np.asarray(ranks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", default=str(ROOT / "data" / "demo_processed"))
    parser.add_argument("--registry", default=str(ROOT / "deploy" / "assets" / "model_registry.json"))
    parser.add_argument("--configs", nargs="+", default=["C1", "C2", "C3", "C4"])
    parser.add_argument("--sample", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", default=None, help="Bagikan cache embedding")
    args = parser.parse_args()

    store = DemoStore(args.processed_dir, split="test")
    registry = load_registry(args.registry)

    rng = np.random.default_rng(args.seed)
    n = min(args.sample, len(store.windows))
    sampled = np.sort(rng.choice(len(store.windows), size=n, replace=False))

    summary = {}
    for config_id in args.configs:
        entry = get_entry(registry, "task1", config_id)
        engine = Task1Engine(store, entry.path, cache_dir=args.cache_dir)
        ranks = rank_for_rows(engine, sampled)
        summary[config_id] = {
            "n": int(len(ranks)),
            "page_r1": round(float((ranks == 1).mean() * 100), 2),
            "page_mrr": round(float((1.0 / ranks).mean() * 100), 2),
        }
        print(config_id, summary[config_id], flush=True)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
