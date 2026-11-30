"""Build a small, self-contained demo subset from the full-dataset split.

The deployment prototype only needs a handful of pieces: two test pieces for the
demo gallery, plus enough train pieces to build the Task 2 pitch template bank
and the normalization statistics.

Outputs (all under ``data/demo`` unless configured otherwise):
    subset_pieces.csv
    subset_performances.csv
    splits.csv

Run once, then:
    python scripts/run_preprocessing.py --stage all --config configs/preprocess_demo.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "msmd_aug_v1-1_no-audio"

DEFAULT_TEST_PIECES = [
    "AdamA__giselle__giselle",
    "BeethovenLv__O2__LVB_Sonate_02no1_3",
    "SchumannR__O15__SchumannOp15No01",
    "MussorgskyM__pictures-at-an-exhibition__catacombae",
    "VerdiG__Traviata_16__Traviata_16",
]


def count_pages(piece: str) -> int:
    scores = RAW_DIR / piece / "scores"
    if not scores.is_dir():
        return 0
    return sum(1 for _ in scores.glob("*/img/*.png"))


def pick_train_pieces(
    splits: pd.DataFrame, n: int, max_pages: int = 1, exclude: set[str] | None = None
) -> list[str]:
    """Pick pieces round-robin across composers so templates are not single-style."""
    train = splits[splits["split"] == "train"].sort_values("piece")
    exclude = exclude or set()
    by_composer: dict[str, list[tuple[str, str]]] = {}
    for piece, group in zip(train["piece"], train["work_group"]):
        if piece in exclude:
            continue
        composer = piece.split("__")[0]
        by_composer.setdefault(composer, []).append((piece, group))

    chosen: list[str] = []
    seen_groups: set[str] = set()
    composers = sorted(by_composer)
    cursor = {composer: 0 for composer in composers}
    while len(chosen) < n and any(cursor[c] < len(by_composer[c]) for c in composers):
        for composer in composers:
            if len(chosen) >= n:
                break
            queue = by_composer[composer]
            while cursor[composer] < len(queue):
                piece, group = queue[cursor[composer]]
                cursor[composer] += 1
                if group in seen_groups:
                    continue
                pages = count_pages(piece)
                if pages == 0 or pages > max_pages:
                    continue
                chosen.append(piece)
                seen_groups.add(group)
                break
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-pieces", type=int, default=24)
    parser.add_argument("--max-train-pages", type=int, default=1)
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "demo"))
    parser.add_argument("--test-pieces", nargs="+", default=DEFAULT_TEST_PIECES)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = pd.read_csv(ROOT / "data" / "splits_full.csv")
    pieces = pd.read_csv(ROOT / "data" / "subset_pieces_full.csv")
    perfs = pd.read_csv(ROOT / "data" / "subset_performances_full.csv")

    # Nama performance pada split penuh sudah dipendekkan untuk batas path
    # Windows. Kembalikan ke nama asli agar cocok dengan dataset mentah lokal.
    rename_map = pd.read_csv(ROOT / "data" / "processed" / "perf_rename_map.csv")
    name_map = dict(
        zip(
            zip(rename_map["piece"], rename_map["perf_new"]),
            rename_map["perf_old"],
        )
    )
    perfs["perf_name"] = [
        name_map.get((piece, perf), perf)
        for piece, perf in zip(perfs["piece"], perfs["perf_name"])
    ]

    test_set = set(args.test_pieces)
    missing = test_set - set(splits.loc[splits["split"] == "test", "piece"])
    if missing:
        raise SystemExit(f"Bukan piece test pada splits_full.csv: {sorted(missing)}")

    train_chosen = pick_train_pieces(splits, args.train_pieces, args.max_train_pages)
    if len(train_chosen) < args.train_pieces:
        print(
            f"Peringatan: hanya {len(train_chosen)} piece train yang memenuhi syarat "
            f"(diminta {args.train_pieces})."
        )
    val_chosen = pick_train_pieces(
        splits, 2, args.max_train_pages, exclude=set(train_chosen)
    )
    selected = train_chosen + val_chosen + list(args.test_pieces)

    keep = set(selected)
    demo_pieces = pieces[pieces["piece"].isin(keep)].copy()
    demo_perfs = perfs[perfs["piece"].isin(keep)].copy()
    demo_splits = splits[splits["piece"].isin(keep)].copy()

    # Promosikan piece terpilih menjadi test, sisanya train/val sesuai peran.
    demo_splits.loc[demo_splits["piece"].isin(test_set), "split"] = "test"
    demo_splits.loc[demo_splits["piece"].isin(val_chosen), "split"] = "val"
    demo_splits.loc[demo_splits["piece"].isin(train_chosen), "split"] = "train"

    order = {piece: index for index, piece in enumerate(selected)}
    demo_pieces["_order"] = demo_pieces["piece"].map(order)
    demo_perfs["_order"] = demo_perfs["piece"].map(order)
    demo_splits["_order"] = demo_splits["piece"].map(order)

    demo_pieces = demo_pieces.sort_values("_order").drop(columns="_order")
    demo_perfs = demo_perfs.sort_values(["piece", "perf_name"]).drop(columns="_order")
    demo_splits = demo_splits.sort_values("_order").drop(columns="_order")

    demo_pieces.to_csv(out_dir / "subset_pieces.csv", index=False)
    demo_perfs.to_csv(out_dir / "subset_performances.csv", index=False)
    demo_splits.to_csv(out_dir / "splits.csv", index=False)

    print(f"Demo subset  : {out_dir}")
    print(f"Train pieces : {len(train_chosen)}")
    print(f"Test pieces  : {len(args.test_pieces)} -> {args.test_pieces}")
    print(f"Performances : {len(demo_perfs)}")
    print(f"Pages        : {sum(count_pages(p) for p in selected)}")


if __name__ == "__main__":
    main()
