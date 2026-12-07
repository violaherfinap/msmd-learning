"""Export a small, offline demo bundle from ``data/demo_processed``.

The full demo split still contains thousands of audio windows (most of them are
not used by the UI).  This script keeps every score candidate but only the
windows and error variants that the gallery shows, and rewrites the row indices
so the bundle is self-contained.

Output: ``deploy/assets/demo`` plus ``deploy/assets/pages``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "demo_processed"
TARGET = ROOT / "deploy" / "assets" / "demo"
PAGES = ROOT / "deploy" / "assets" / "pages"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.audio import render_bundle_audio  # noqa: E402

COPY_FILES = [
    "noteheads_test.parquet",
    "notehead_systems_test.parquet",
    "systems_test.parquet",
    "pages_test.parquet",
    "score_crops_test.npy",
    "task2_class_map.json",
    "norm_stats.json",
    "system_bars.json",
]


def pick_windows(windows: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Spread the gallery across pages and pieces, one window per pitch."""
    pages = list(dict.fromkeys(windows["page_id"].tolist()))
    per_page = max(1, -(-limit // max(1, len(pages))))
    rows: list[int] = []
    for page_id in pages:
        taken: set[int] = set()
        for index, row in windows[windows["page_id"] == page_id].iterrows():
            pitch = int(row["pitch"])
            if pitch in taken:
                continue
            taken.add(pitch)
            rows.append(index)
            if len(taken) >= per_page or len(rows) >= limit:
                break
        if len(rows) >= limit:
            break
    return windows.loc[rows].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--target", default=str(TARGET))
    args = parser.parse_args()

    source = Path(args.source)
    target = Path(args.target)
    pages_dir = target.parent / "pages"

    target.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)

    windows = pd.read_parquet(source / "windows_test.parquet")
    selected = pick_windows(windows, args.limit)
    old_rows = selected["window_row"].to_numpy(dtype=np.int64)

    audio = np.load(source / "audio_windows_test.npy", mmap_mode="r")
    audio_subset = np.asarray(audio[old_rows])

    windows_out = selected.reset_index(drop=True)
    windows_out["window_row"] = np.arange(len(windows_out), dtype=np.int64)
    windows_out.to_parquet(target / "windows_test.parquet", index=False)
    np.save(target / "audio_windows_test.npy", audio_subset)

    task2 = pd.read_parquet(source / "task2_windows_test.parquet")
    keep_windows = set(windows_out["window_id"])
    task2_out = task2[task2["source_window_id"].isin(keep_windows)].copy()
    error_rows = task2_out["error_row"].to_numpy(dtype=np.int64)
    errors = np.load(source / "error_windows_test.npy", mmap_mode="r")
    errors_subset = np.asarray(errors[error_rows])

    task2_out = task2_out.reset_index(drop=True)
    task2_out["error_row"] = np.arange(len(task2_out), dtype=np.int64)
    task2_out.to_parquet(target / "task2_windows_test.parquet", index=False)
    np.save(target / "error_windows_test.npy", errors_subset)

    pairs = pd.read_parquet(source / "pairs_system_test.parquet")
    pairs_out = pairs[pairs["window_id"].isin(keep_windows)].copy()
    row_map = dict(zip(windows_out["window_id"], windows_out["window_row"]))
    pairs_out["window_row"] = pairs_out["window_id"].map(row_map).astype(np.int64)
    pairs_out.to_parquet(target / "pairs_system_test.parquet", index=False)

    for name in COPY_FILES:
        src = source / name
        if src.exists():
            shutil.copy2(src, target / name)

    pages = pd.read_parquet(source / "pages_test.parquet")
    copied = 0
    for row in pages.itertuples():
        src = ROOT / str(row.image_path)
        if src.exists():
            shutil.copy2(src, pages_dir / f"{row.page_id}.png")
            copied += 1

    audio = render_bundle_audio(target, ROOT / "msmd_aug_v1-1_no-audio")

    summary = {
        "windows": int(len(windows_out)),
        "error_windows": int(len(task2_out)),
        "pages": int(copied),
        "pieces": sorted(windows_out["piece"].unique().tolist()),
        "audio_clips": audio["clips"],
        "audio_mb": audio["size_mb"],
        "size_mb": round(
            sum(path.stat().st_size for path in target.rglob("*") if path.is_file())
            / (1024 * 1024),
            1,
        ),
    }
    (target / "export_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
