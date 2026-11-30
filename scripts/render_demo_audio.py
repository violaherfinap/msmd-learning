"""Render the demo audio clips (2.1 s per window) into the bundle.

    python scripts/render_demo_audio.py
    python scripts/render_demo_audio.py --demo-dir deploy/assets/demo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.audio import render_bundle_audio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo-dir",
        default=str(
            ROOT / "deploy" / "assets" / "demo"
            if (ROOT / "deploy" / "assets" / "demo" / "windows_test.parquet").exists()
            else ROOT / "data" / "demo_processed"
        ),
    )
    parser.add_argument("--raw-dir", default=str(ROOT / "msmd_aug_v1-1_no-audio"))
    parser.add_argument("--keep", action="store_true", help="Jangan timpa klip yang sudah ada")
    args = parser.parse_args()

    summary = render_bundle_audio(args.demo_dir, args.raw_dir, overwrite=not args.keep)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
