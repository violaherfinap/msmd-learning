"""Shorten raw MSMD paths so every Kaggle ZIP entry stays under the 248-byte limit.

The raw MSMD layout repeats the piece name inside every performance name::

    <piece>/performances/<piece>_tempo-XXXX_<soundfont>/features/<piece>_tempo-XXXX_<soundfont>.flac_spec.npy

Kaggle rejects ZIP entries longer than 248 bytes. This script builds a new tree
(the source is only read, never modified) where:

* performance folders/files are renamed to the ``tempo-XXXX_<soundfont>``
  suffix (unique within a piece),
* the single score folder of each piece is renamed to ``s0`` (then ``s1``...),
* every MuNG ``DataItem`` key that starts with an old performance name is
  rewritten to the new name (all suffixes, not just the ones the loader reads),
* unchanged payload files are hard-linked to save disk, and only MuNG XMLs are
  physically rewritten.

A rename map is written so the transformation is fully traceable.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.msmd_preprocess.paths import long_path  # noqa: E402

FEATURE_HINT = ".flac"
BOM = b"\xef\xbb\xbf"


def list_dirs(path: str | Path) -> list[str]:
    path = Path(path)
    if not path.is_dir():
        return []
    with os.scandir(long_path(path)) as entries:
        return sorted(entry.name for entry in entries if entry.is_dir())


def list_files(path: str | Path) -> list[str]:
    path = Path(path)
    if not path.is_dir():
        return []
    with os.scandir(long_path(path)) as entries:
        return sorted(entry.name for entry in entries if entry.is_file())


def short_perf_name(perf_name: str) -> str:
    marker = "_tempo-"
    index = perf_name.find(marker)
    if index < 0:
        raise ValueError(
            f"Performance folder has no '{marker}' marker: {perf_name!r}"
        )
    # Keep the leading ``tempo-`` so ``build_splits.parse_performance_name`` can
    # still recover tempo and soundfont from the shortened name.
    return perf_name[index + 1:]


def plan_piece(piece_dir: Path) -> dict:
    perfs: list[tuple[str, str]] = []
    perf_dir = piece_dir / "performances"
    for old in list_dirs(perf_dir):
        perfs.append((old, short_perf_name(old)))
    new_names = [new for _, new in perfs]
    if len(new_names) != len(set(new_names)):
        raise ValueError(f"Duplicate short performance names in {piece_dir.name}")

    score_dir = piece_dir / "scores"
    scores = [(old, f"s{index}") for index, old in enumerate(list_dirs(score_dir))]
    return {"perfs": perfs, "scores": scores}


def _link_or_copy(src: Path, dst: Path, copy_files: bool) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if copy_files:
        shutil.copy2(long_path(src), dst)
        return "copy"
    try:
        os.link(long_path(src), dst)
        return "link"
    except OSError:
        shutil.copy2(long_path(src), dst)
        return "copy"


def rewrite_mung(text: str, mapping: dict[str, str]) -> tuple[str, int]:
    if not mapping:
        return text, 0
    keys = sorted(mapping, key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(key) for key in keys))
    count = 0

    def _replace(match: re.Match) -> str:
        nonlocal count
        count += 1
        return mapping[match.group(0)]

    return pattern.sub(_replace, text), count


def build_tree(
    src: Path,
    tree: Path,
    copy_files: bool,
    overwrite: bool,
) -> dict:
    if tree.exists():
        if not overwrite:
            raise SystemExit(
                f"Destination already exists: {tree}. Re-run with --overwrite."
            )
        shutil.rmtree(tree)
    tree.mkdir(parents=True)

    map_rows: list[dict[str, str]] = []
    stats = {
        "pieces": 0,
        "performances": 0,
        "score_dirs": 0,
        "xml_rewritten": 0,
        "key_replacements": 0,
        "linked": 0,
        "copied": 0,
        "skipped_unused": 0,
    }

    pieces = list_dirs(src)
    for piece_index, piece in enumerate(pieces, start=1):
        piece_dir = src / piece
        plan = plan_piece(piece_dir)
        dst_piece = tree / piece
        dst_piece.mkdir(parents=True, exist_ok=True)
        perf_map = {old: new for old, new in plan["perfs"]}

        # Piece-root files (meta.yml, .ly, .midi, .norm.ly, .pdf).
        for name in list_files(piece_dir):
            mode = _link_or_copy(piece_dir / name, dst_piece / name, copy_files)
            stats["linked" if mode == "link" else "copied"] += 1

        # Scores: rename the folder, hard-link payload, rewrite MuNG XML.
        src_scores = piece_dir / "scores"
        for old_score, new_score in plan["scores"]:
            src_score = src_scores / old_score
            dst_score = dst_piece / "scores" / new_score
            dst_score.mkdir(parents=True, exist_ok=True)
            for name in list_files(src_score):
                mode = _link_or_copy(src_score / name, dst_score / name, copy_files)
                stats["linked" if mode == "link" else "copied"] += 1
            for sub in ("img", "coords"):
                for name in list_files(src_score / sub):
                    mode = _link_or_copy(
                        src_score / sub / name, dst_score / sub / name, copy_files
                    )
                    stats["linked" if mode == "link" else "copied"] += 1
            for name in list_files(src_score / "mung"):
                src_xml = src_score / "mung" / name
                dst_xml = dst_score / "mung" / name
                dst_xml.parent.mkdir(parents=True, exist_ok=True)
                raw = src_xml.read_bytes()
                has_bom = raw.startswith(BOM)
                text = raw.decode("utf-8-sig")
                text, replaced = rewrite_mung(text, perf_map)
                output = text.encode("utf-8")
                if has_bom:
                    output = BOM + output
                dst_xml.write_bytes(output)
                stats["xml_rewritten"] += 1
                stats["key_replacements"] += replaced

        # Performances: rename folder, feature files and the raw .midi file.
        src_perfs = piece_dir / "performances"
        for old_perf, new_perf in plan["perfs"]:
            src_perf = src_perfs / old_perf
            dst_perf = dst_piece / "performances" / new_perf
            dst_perf.mkdir(parents=True, exist_ok=True)
            for name in list_files(src_perf):
                new_name = name
                if name.startswith(old_perf):
                    new_name = new_perf + name[len(old_perf):]
                mode = _link_or_copy(src_perf / name, dst_perf / new_name, copy_files)
                stats["linked" if mode == "link" else "copied"] += 1
            for name in list_files(src_perf / "features"):
                new_name = name
                if name.startswith(old_perf):
                    new_name = new_perf + name[len(old_perf):]
                mode = _link_or_copy(
                    src_perf / "features" / name,
                    dst_perf / "features" / new_name,
                    copy_files,
                )
                stats["linked" if mode == "link" else "copied"] += 1
            map_rows.append(
                {
                    "piece": piece,
                    "perf_old": old_perf,
                    "perf_new": new_perf,
                    "score_old": plan["scores"][0][0] if plan["scores"] else "",
                    "score_new": plan["scores"][0][1] if plan["scores"] else "",
                }
            )
            stats["performances"] += 1

        stats["pieces"] += 1
        stats["score_dirs"] += len(plan["scores"])
        if piece_index % 50 == 0:
            print(f"[{piece_index}/{len(pieces)}] {piece}", flush=True)

    stats["map_rows"] = map_rows
    return stats


def measure_max(root: Path, arc_root: str, limit: int) -> dict:
    root = Path(root).resolve()
    worst = 0
    worst_name = ""
    offenders = 0
    total = 0
    for dirpath, _, filenames in os.walk(long_path(root)):
        for name in filenames:
            path = Path(dirpath) / name
            rel = path.relative_to(root).as_posix()
            arc = f"{arc_root}/{rel}"
            size = len(arc.encode("utf-8"))
            total += 1
            if size > limit:
                offenders += 1
            if size > worst:
                worst = size
                worst_name = arc
    return {
        "files": total,
        "max_bytes": worst,
        "max_entry": worst_name,
        "over_limit": offenders,
    }


def write_map(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["piece", "perf_old", "perf_new", "score_old", "score_new"],
        )
        writer.writeheader()
        writer.writerows(rows)


def build_zip(tree: Path, zip_path: Path, arc_root: str, limit: int, compress: bool) -> dict:
    tree = Path(tree).resolve()
    zip_path = Path(zip_path).resolve()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    mode = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    written = 0
    worst = 0
    worst_name = ""
    with zipfile.ZipFile(zip_path, "w", compression=mode, allowZip64=True) as zf:
        for dirpath, _, filenames in os.walk(long_path(tree)):
            for name in sorted(filenames):
                path = Path(dirpath) / name
                rel = path.relative_to(tree).as_posix()
                arc = f"{arc_root}/{rel}"
                size = len(arc.encode("utf-8"))
                if size > limit:
                    raise SystemExit(f"ZIP entry still too long ({size}): {arc}")
                if size > worst:
                    worst = size
                    worst_name = arc
                zf.write(path, arcname=arc)
                written += 1
                if written % 5000 == 0:
                    print(f"  zipped {written} files...", flush=True)
    return {
        "files": written,
        "max_bytes": worst,
        "max_entry": worst_name,
        "zip_bytes": zip_path.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        default=ROOT / "data" / "msmd_aug_v1-1_no-audio",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=ROOT / "dist",
        help="Parent folder for the shortened tree.",
    )
    parser.add_argument("--root-name", default="msmd", help="Archive root folder name.")
    parser.add_argument("--limit", type=int, default=248)
    parser.add_argument("--copy", action="store_true", help="Copy files instead of hard-linking.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--zip-out", type=Path, default=None)
    parser.add_argument("--compress", action="store_true", help="Deflate ZIP entries.")
    parser.add_argument(
        "--zip-only",
        action="store_true",
        help="Zip an existing --dst/--root-name tree and skip rebuilding it.",
    )
    parser.add_argument(
        "--map-out",
        type=Path,
        default=ROOT / "data" / "processed" / "perf_rename_map.csv",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=ROOT / "data" / "processed" / "shorten_paths_report.json",
    )
    args = parser.parse_args()

    src = args.src.resolve()
    if not src.is_dir():
        raise SystemExit(f"Source not found: {src}")
    tree = (args.dst / args.root_name).resolve()

    print(f"Source : {src}")
    print(f"Tree   : {tree}")

    if args.zip_only:
        if not tree.is_dir():
            raise SystemExit(f"Tree not found: {tree}")
        if args.zip_out is None:
            raise SystemExit("--zip-only requires --zip-out")
        after = measure_max(tree, args.root_name, args.limit)
        print(
            f"After  : files={after['files']} max={after['max_bytes']} bytes "
            f"over_limit={after['over_limit']}"
        )
        if after["over_limit"]:
            raise SystemExit(
                f"{after['over_limit']} entries still exceed {args.limit} bytes; aborting."
            )
        print(f"Zipping to {args.zip_out} ...")
        zip_report = build_zip(
            tree, args.zip_out, args.root_name, args.limit, args.compress
        )
        report = {
            "tree": str(tree),
            "root_name": args.root_name,
            "limit_bytes": args.limit,
            "after": after,
            "zip": zip_report,
            "zip_only": True,
        }
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"Zip    : files={zip_report['files']} max={zip_report['max_bytes']} "
            f"bytes size={zip_report['zip_bytes'] / 1e9:.2f} GB"
        )
        print("Report :", args.report_out)
        return

    before = measure_max(src, src.name, args.limit)
    print(
        f"Before : files={before['files']} max={before['max_bytes']} bytes "
        f"over_limit={before['over_limit']}"
    )

    stats = build_tree(src, tree, copy_files=args.copy, overwrite=args.overwrite)
    map_rows = stats.pop("map_rows")
    write_map(map_rows, args.map_out)

    after = measure_max(tree, args.root_name, args.limit)
    print(
        f"After  : files={after['files']} max={after['max_bytes']} bytes "
        f"over_limit={after['over_limit']}"
    )
    print("         worst entry:", after["max_entry"])
    if after["over_limit"]:
        raise SystemExit(
            f"{after['over_limit']} entries still exceed {args.limit} bytes; aborting."
        )

    zip_report = None
    if args.zip_out is not None:
        print(f"Zipping to {args.zip_out} ...")
        zip_report = build_zip(
            tree, args.zip_out, args.root_name, args.limit, args.compress
        )
        print(
            f"Zip    : files={zip_report['files']} max={zip_report['max_bytes']} "
            f"bytes size={zip_report['zip_bytes'] / 1e9:.2f} GB"
        )

    report = {
        "source": str(src),
        "tree": str(tree),
        "root_name": args.root_name,
        "limit_bytes": args.limit,
        "before": before,
        "after": after,
        "zip": zip_report,
        "stats": stats,
        "map_csv": str(args.map_out),
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Report :", args.report_out)
    print(json.dumps({k: v for k, v in report.items() if k != "stats"}, indent=2))


if __name__ == "__main__":
    main()
