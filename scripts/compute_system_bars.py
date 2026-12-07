"""Estimate measure (bar) numbers for each system from the page image.

MuNG in MSMD augmented v1.1 only contains noteheads and staves, so measure
boundaries are not annotated. Barlines are detected as near-full-height vertical
dark runs inside each system (or grand-staff pair of staves), then bars are
numbered cumulatively per piece in reading order.

Output: ``deploy/assets/demo/system_bars.json`` plus optional debug overlays.

    python scripts/compute_system_bars.py --debug
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEMO = ROOT / "deploy" / "assets" / "demo"
PAGES_DIR = ROOT / "deploy" / "assets" / "pages"

# Printed measure numbers at the start of each system group, read from the page
# images. They anchor the numbering; barline detection fills the final group.
ANCHORS: dict[str, list[int]] = {
    "AdamA__giselle__giselle__p01": [1, 9, 19, 29],
    "AdamA__giselle__giselle__p02": [39],
    "BeethovenLv__O2__LVB_Sonate_02no1_3__p01": [1, 8, 17, 26, 32, 39],
    "BeethovenLv__O2__LVB_Sonate_02no1_3__p02": [47, 53, 59, 67],
    "SchumannR__O15__SchumannOp15No01__p01": [1, 6, 11, 17],
    "MussorgskyM__pictures-at-an-exhibition__catacombae__p01": [1, 8, 16, 24],
    "VerdiG__Traviata_16__Traviata_16__p01": [1, 10, 20, 26],
    "VerdiG__Traviata_16__Traviata_16__p02": [34, 43, 51, 57, 66],
}


def load_gray(page_row: pd.Series) -> np.ndarray:
    bundled = PAGES_DIR / f"{page_row['page_id']}.png"
    path = bundled if bundled.exists() else ROOT / str(page_row["image_path"])
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def group_systems(systems: pd.DataFrame, max_gap: float = 60.0, max_height: float = 85.0) -> list[list[int]]:
    """Group single staves into grand-staff systems.

    AdamA pages contain 76px single staves printed in pairs, Schumann grand
    staves are ~92px, and Beethoven systems are >100px. Only the 76px class is
    merged; the others stay on their own.
    """
    records = systems.sort_values("bbox_y0").to_dict("records")
    groups: list[list[dict]] = []
    index = 0
    while index < len(records):
        current = records[index]
        height = current["bbox_y1"] - current["bbox_y0"]
        group = [current]
        if height <= max_height and index + 1 < len(records):
            nxt = records[index + 1]
            if nxt["bbox_y0"] - current["bbox_y1"] <= max_gap:
                group.append(nxt)
                index += 1
        groups.append(group)
        index += 1
    return groups


def detect_barlines(crop: np.ndarray, dark_threshold: int = 150) -> list[int]:
    mask = crop < dark_threshold
    if mask.size == 0:
        return []
    fraction = mask.mean(axis=0)
    columns = np.flatnonzero(fraction >= 0.72)
    if columns.size == 0:
        return []

    runs: list[tuple[int, int]] = []
    start = previous = int(columns[0])
    for column in columns[1:]:
        column = int(column)
        if column - previous <= 2:
            previous = column
        else:
            runs.append((start, previous))
            start = previous = column
    runs.append((start, previous))

    centers = []
    for start, end in runs:
        width = end - start + 1
        if not 1 <= width <= 9:
            continue
        # Barlines are perfectly straight; braces and slurs drift sideways.
        centers_per_row = []
        for row in range(mask.shape[0]):
            segment = mask[row, start: end + 1]
            positions = np.flatnonzero(segment)
            if positions.size:
                centers_per_row.append(start + float(positions.mean()))
        if len(centers_per_row) < 0.6 * mask.shape[0]:
            continue
        if float(np.std(centers_per_row)) > 1.2:
            continue
        centers.append((start + end) // 2)

    # Merge lines closer than 6 px (double barlines / thick stems).
    merged: list[int] = []
    for center in centers:
        if merged and center - merged[-1] < 6:
            continue
        merged.append(center)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-dir", default=str(DEFAULT_DEMO))
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    demo = Path(args.demo_dir)
    systems = pd.read_parquet(demo / "systems_test.parquet")
    pages = pd.read_parquet(demo / "pages_test.parquet")

    result: dict[str, dict] = {}
    debug_dir = demo / "bars_debug"
    if args.debug:
        debug_dir.mkdir(parents=True, exist_ok=True)

    for piece, piece_pages in pages.sort_values(["piece", "page_num"]).groupby("piece"):
        page_rows = piece_pages.to_dict("records")
        bar_cursor = 1

        for position, page_row in enumerate(page_rows):
            gray = load_gray(page_row)
            page_systems = systems[systems["page_id"] == page_row["page_id"]]
            groups = group_systems(page_systems)

            overlay = None
            if args.debug:
                overlay = Image.fromarray(gray).convert("RGB")
                draw = ImageDraw.Draw(overlay)

            anchors = ANCHORS.get(page_row["page_id"])
            detections = []
            lines_per_group = []
            for group in groups:
                x0 = int(min(item["bbox_x0"] for item in group))
                x1 = int(max(item["bbox_x1"] for item in group))
                y0 = int(min(item["bbox_y0"] for item in group))
                y1 = int(max(item["bbox_y1"] for item in group))
                crop = gray[max(0, y0): y1, max(0, x0): x1]
                lines = detect_barlines(crop)
                lines_per_group.append(lines)
                detections.append(max(1, len(lines) - 1))

            use_anchors = bool(anchors) and len(anchors) == len(groups)
            if use_anchors:
                counts = [
                    max(1, anchors[index + 1] - anchors[index])
                    for index in range(len(anchors) - 1)
                ]
                # Last group: use the next page's first printed number, else detection.
                next_anchor = None
                if position + 1 < len(page_rows):
                    next_anchors = ANCHORS.get(page_rows[position + 1]["page_id"])
                    if next_anchors:
                        next_anchor = next_anchors[0]
                last_count = (next_anchor - anchors[-1]) if next_anchor else detections[-1]
                counts.append(max(1, last_count))
                bar_cursor = anchors[0]
                method = "printed_numbers+barline_detection"
            else:
                counts = detections
                method = "barline_detection"

            for group_index, group in enumerate(groups):
                n_bars = counts[group_index]
                bar_start = bar_cursor
                bar_end = bar_cursor + n_bars - 1
                bar_cursor = bar_end + 1
                lines = lines_per_group[group_index]

                for item in group:
                    result[item["system_id"]] = {
                        "bar_start": int(bar_start),
                        "bar_end": int(bar_end),
                        "n_bars": int(n_bars),
                        "n_barlines": int(len(lines)),
                        "detected_n_bars": int(detections[group_index]),
                        "group_size": int(len(group)),
                        "method": method,
                    }

                if overlay is not None:
                    x0 = int(min(item["bbox_x0"] for item in group))
                    y0 = int(min(item["bbox_y0"] for item in group))
                    for item in group:
                        draw.rectangle(
                            [item["bbox_x0"], item["bbox_y0"], item["bbox_x1"], item["bbox_y1"]],
                            outline=(255, 0, 128),
                            width=1,
                        )
                    draw.text(
                        (x0 + 2, y0 + 2),
                        f"bar {bar_start}-{bar_end}",
                        fill=(255, 0, 128),
                    )
                    for center in lines:
                        draw.line([(x0 + center, y0), (x0 + center, y1)], fill=(0, 90, 200), width=1)

            if overlay is not None:
                overlay.save(debug_dir / f"{page_row['page_id']}.png")

            matched = (
                "anchors" if use_anchors else "deteksi"
            )
            print(
                f"{piece} p{page_row['page_num']}: groups={len(groups)} "
                f"counts={counts} detected={detections} ({matched})",
                flush=True,
            )

    target = demo / "system_bars.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    total = len(result)
    estimated = sum(1 for value in result.values() if value["n_barlines"] <= 1)
    print(f"wrote {target} ({total} systems, {estimated} tanpa barline terdeteksi)")


if __name__ == "__main__":
    main()
