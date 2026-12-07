"""Compute per-bin audio spectrogram normalization stats from train data.

The preprocessing pipeline consumes ``norm_stats.json`` but historically the
file was produced outside the repository. This script regenerates the audio
``spec_mean`` / ``spec_std`` from the *training* performances only, using a
streaming accumulator so it never holds the full spectrogram set in memory.

Layout expected on disk (matching ``src/msmd_preprocess/core.py``)::

    <raw_dir>/<piece>/performances/<perf_name>/features/<perf_name>.flac_spec.npy

Each array is ``[spec_bins, frames]``; statistics are accumulated per bin over
all frames of all train performances.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve(path_value: str | Path, base: Path = REPO_ROOT) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else base / path


def load_config(path: Path | None) -> dict:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def spec_path(raw_dir: Path, piece: str, perf_name: str) -> Path:
    return (
        raw_dir
        / piece
        / "performances"
        / perf_name
        / "features"
        / f"{perf_name}.flac_spec.npy"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--performances", type=Path, default=None)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--spec-bins", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process at most N train performances (dry-run).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    performances_path = args.performances or resolve(
        config.get("subset_performances", "data/subset_performances_full.csv")
    )
    raw_dir = args.raw_dir or resolve(config.get("raw_dir", "msmd_aug_v1-1_no-audio"))
    out_path = args.out or resolve(
        config.get("norm_stats", "data/processed/norm_stats_full.json")
    )
    spec_bins = args.spec_bins or int(config.get("spec_bins", 92))
    fps = args.fps or int(config.get("fps", 20))

    if not performances_path.exists():
        raise SystemExit(f"Performances file not found: {performances_path}")
    if not raw_dir.exists():
        raise SystemExit(f"Raw dir not found: {raw_dir}")

    perfs = pd.read_csv(performances_path)
    if "split" in perfs.columns:
        perfs = perfs[perfs["split"] == "train"]
    perfs = perfs.drop_duplicates("perf_name")
    if args.limit > 0:
        perfs = perfs.head(args.limit)
    if perfs.empty:
        raise SystemExit("No train performances found.")

    total = np.zeros(spec_bins, dtype=np.float64)
    total_sq = np.zeros(spec_bins, dtype=np.float64)
    frame_count = np.zeros(spec_bins, dtype=np.int64)
    used = 0
    missing = 0

    for index, row in enumerate(perfs.to_dict("records"), start=1):
        piece = str(row["piece"])
        perf_name = str(row["perf_name"])
        path = spec_path(raw_dir, piece, perf_name)
        if not path.exists():
            missing += 1
            continue
        array = np.load(path, mmap_mode="r")
        if array.ndim != 2:
            missing += 1
            continue
        if array.shape[0] != spec_bins and array.shape[1] == spec_bins:
            array = array.T
        if array.shape[0] != spec_bins:
            raise SystemExit(
                f"Unexpected spec shape {array.shape} for {path}; "
                f"expected ({spec_bins}, frames)."
            )
        block = np.asarray(array, dtype=np.float64)
        total += block.sum(axis=1)
        total_sq += np.square(block).sum(axis=1)
        frame_count += block.shape[1]
        used += 1
        if index % 25 == 0 or index == len(perfs):
            print(f"[{index}/{len(perfs)}] performances={used} missing={missing}")

    if used == 0:
        raise SystemExit("No readable train spectrograms were found.")

    counts = np.maximum(frame_count, 1)
    mean = total / counts
    variance = np.maximum(total_sq / counts - mean * mean, 0.0)
    std = np.sqrt(variance)
    std = np.where(std < 1e-8, 1.0, std)

    image_block = {
        "transform": "pad",
        "size": 384,
        "mean": 0.943015992641449,
        "std": 0.14174215495586395,
    }
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(existing.get("image"), dict):
                image_block = existing["image"]
        except (json.JSONDecodeError, OSError):
            pass

    payload = {
        "image": image_block,
        "audio": {
            "normalization": "per-bin",
            "segment_frames": 100,
            "fps": fps,
            "spec_mean": mean.astype(float).tolist(),
            "spec_std": std.astype(float).tolist(),
        },
        "split": "group_by_work_group",
        "source": "train_full_recomputed",
        "n_performances": int(used),
        "n_missing": int(missing),
        "n_frames_per_bin": frame_count.astype(int).tolist(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} (performances={used}, missing={missing})")


if __name__ == "__main__":
    main()
