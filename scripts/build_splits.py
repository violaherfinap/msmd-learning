"""Build full-dataset split files from the raw MSMD inventory.

The repository ships with a hand-curated 25-piece subset. This script derives
a full 70/15/15 split over every complete piece with MuNG annotations and
writes three CSVs compatible with ``src/msmd_preprocess``.

Split unit is ``work_group``. Because the inventory does not carry an explicit
work identifier, ``work_group`` is derived from the piece name as
``<composer>__<collection>`` so movements/performances of the same work never
leak across splits.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INVENTORY = REPO_ROOT / "data" / "processed" / "dataset_inventory.parquet"
DEFAULT_PERFORMANCES = REPO_ROOT / "data" / "processed" / "dataset_performances.parquet"
DEFAULT_OUT_DIR = REPO_ROOT / "data"
SPLITS = ("train", "val", "test")


def piece_metadata(piece: str) -> dict[str, str]:
    tokens = str(piece).split("__")
    composer = tokens[0] if tokens else str(piece)
    collection = tokens[1] if len(tokens) > 1 else ""
    work_group = f"{composer}__{collection}" if collection else composer
    return {
        "piece": str(piece),
        "composer": composer,
        "collection": collection,
        "work_group": work_group,
    }


def parse_performance_name(piece: str, perf_name: str) -> tuple[float | None, str]:
    """Best-effort parse of ``tempo`` and ``soundfont`` from a performance name."""
    # Works for both the original ``<piece>_tempo-...`` names and the shortened
    # ``tempo-...`` names produced by ``scripts/shorten_msmd_paths.py``.
    marker = "tempo-"
    index = perf_name.find(marker)
    rest = perf_name[index + len(marker):] if index >= 0 else ""
    tempo_raw, _, soundfont = rest.partition("_")
    try:
        tempo = float(tempo_raw) if tempo_raw else None
    except ValueError:
        tempo = None
    return tempo, soundfont


def assign_splits(
    groups: dict[str, list[str]],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, str]:
    """Assign whole work groups to splits with target piece ratios."""
    total_pieces = sum(len(pieces) for pieces in groups.values())
    targets = {split: ratios[split] * total_pieces for split in SPLITS}
    assigned = {split: 0 for split in SPLITS}
    piece_split: dict[str, str] = {}

    rng = pd.Series(sorted(groups))
    rng = rng.sample(frac=1.0, random_state=seed)
    ordered_groups = [groups[name] for name in rng]

    for pieces in ordered_groups:
        size = len(pieces)
        # Fill the split that is furthest below its target after assignment.
        split = max(
            SPLITS,
            key=lambda name: targets[name] - assigned[name] - 0.5 * size,
        )
        for piece in pieces:
            piece_split[piece] = split
        assigned[split] += size

    return piece_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--performances", type=Path, default=DEFAULT_PERFORMANCES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument(
        "--include-incomplete",
        action="store_true",
        help="Keep pieces that are not marked complete (not recommended).",
    )
    args = parser.parse_args()

    ratios = {"train": args.train, "val": args.val, "test": args.test}
    ratio_sum = sum(ratios.values())
    if abs(ratio_sum - 1.0) > 1e-6:
        raise SystemExit(f"Split ratios must sum to 1.0, got {ratio_sum}")
    if not args.inventory.exists():
        raise SystemExit(f"Inventory not found: {args.inventory}")
    if not args.performances.exists():
        raise SystemExit(f"Performances not found: {args.performances}")

    inventory = pd.read_parquet(args.inventory)
    performances = pd.read_parquet(args.performances)

    pieces = inventory.copy()
    if not args.include_incomplete and "status" in pieces.columns:
        pieces = pieces[pieces["status"] == "complete"]
    if "has_mung" in pieces.columns:
        pieces = pieces[pieces["has_mung"].astype(bool)]
    pieces = pieces.drop_duplicates("piece")

    meta = pd.DataFrame([piece_metadata(piece) for piece in pieces["piece"]])
    groups: dict[str, list[str]] = {}
    for row in meta.to_dict("records"):
        groups.setdefault(row["work_group"], []).append(row["piece"])

    piece_split = assign_splits(groups, ratios, args.seed)
    meta["split"] = meta["piece"].map(piece_split)
    if meta["split"].isna().any():
        raise SystemExit("Some pieces were not assigned to a split.")

    perfs = performances.copy()
    perfs = perfs[perfs["piece"].isin(set(meta["piece"]))]
    if "status" in perfs.columns:
        perfs = perfs[perfs["status"] == "complete"]

    work_group_of = meta.set_index("piece")["work_group"].to_dict()
    split_of = meta.set_index("piece")["split"].to_dict()
    perf_rows = []
    for row in perfs.to_dict("records"):
        piece = str(row["piece"])
        perf_name = str(row["perf_name"])
        tempo, soundfont = parse_performance_name(piece, perf_name)
        perf_rows.append(
            {
                "piece": piece,
                "work_group": work_group_of[piece],
                "perf_name": perf_name,
                "tempo": tempo,
                "soundfont": soundfont,
                "features_dir": "",
                "split": split_of[piece],
            }
        )
    perf_frame = pd.DataFrame(perf_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pieces_path = args.out_dir / "subset_pieces_full.csv"
    perfs_path = args.out_dir / "subset_performances_full.csv"
    splits_path = args.out_dir / "splits_full.csv"

    meta[["piece", "composer", "collection", "work_group", "split"]].to_csv(
        pieces_path, index=False
    )
    perf_frame.to_csv(perfs_path, index=False)
    meta[["piece", "work_group", "split"]].to_csv(splits_path, index=False)

    per_split = {
        split: {
            "work_groups": int(
                meta.loc[meta["split"] == split, "work_group"].nunique()
            ),
            "pieces": int((meta["split"] == split).sum()),
            "performances": int((perf_frame["split"] == split).sum()),
        }
        for split in SPLITS
    }
    # Leakage guard: a work group must appear in exactly one split.
    leakage = (
        meta.groupby("work_group")["split"].nunique().gt(1).sum()
    )
    if leakage:
        raise SystemExit(f"{leakage} work groups span multiple splits.")

    summary = {
        "seed": args.seed,
        "ratios": ratios,
        "total_pieces": int(len(meta)),
        "total_work_groups": int(meta["work_group"].nunique()),
        "total_performances": int(len(perf_frame)),
        "splits": per_split,
        "outputs": {
            "pieces": str(pieces_path),
            "performances": str(perfs_path),
            "splits": str(splits_path),
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
