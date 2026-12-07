"""Embed the minimal runtime code into the full-dataset Kaggle notebooks.

The ``notebooks_full`` notebooks normally read the repository from a Kaggle
dataset (``MSMD_CODE`` / ``/kaggle/input/msmd-code``). This script makes them
self-contained instead: the required ``.py``/``.yaml`` files are packed into a
zip, base64-encoded, and injected into a bootstrap cell. On Kaggle the cell
extracts the bundle to ``/kaggle/working/msmd-learning`` before the rest of the
notebook runs.

Only the raw dataset (and the published processed dataset for training) then
needs to be attached; no ``msmd-code`` dataset is required.

Usage::

    python scripts/embed_notebook_code.py            # patch in place
    python scripts/embed_notebook_code.py --check     # only verify payloads
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import uuid
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks_full"

PREPROCESS_NOTEBOOK = NOTEBOOK_DIR / "00_preprocess_full.ipynb"
TASK1_NOTEBOOK = NOTEBOOK_DIR / "01_task1_full_gpu.ipynb"
TASK2_NOTEBOOK = NOTEBOOK_DIR / "02_task2_full_gpu.ipynb"

PREPROCESS_FILES = [
    "scripts/__init__.py",
    "scripts/build_dataset_inventory.py",
    "scripts/build_splits.py",
    "scripts/compute_norm_stats.py",
    "scripts/run_preprocessing.py",
    "scripts/build_manifest.py",
    "configs/preprocess.yaml",
    "configs/preprocess_kaggle.yaml",
    "requirements.txt",
]

TRAINING_FILES = [
    "scripts/__init__.py",
    "scripts/baseline_dorfer.py",
    "scripts/fulltrain_utils.py",
]


def _preprocess_sources() -> list[str]:
    return sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "src" / "msmd_preprocess").glob("*.py"))


def build_preprocess_payload() -> str:
    files = [*PREPROCESS_FILES, *_preprocess_sources()]
    return _build_payload(files)


def build_training_payload() -> str:
    return _build_payload(TRAINING_FILES)


def _build_payload(files: list[str]) -> str:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for relative in files:
            source = ROOT / relative
            if not source.exists():
                raise FileNotFoundError(f"Required file missing: {relative}")
            archive.write(source, arcname=relative)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def payload_literal(payload: str, width: int = 100) -> str:
    chunks = [payload[i : i + width] for i in range(0, len(payload), width)]
    return "\n".join(f'    "{chunk}"' for chunk in chunks)


PREPROCESS_BOOTSTRAP = '''import base64
import io
import os
import sys
import zipfile
from pathlib import Path

_PAYLOAD = (
__PAYLOAD__
)

def _extract_bundle(payload: str, marker: str) -> Path:
    target = Path(os.environ.get("MSMD_WORK", "/kaggle/working/msmd-learning"))
    if not target.parent.exists():
        target = (Path.cwd() / "msmd-learning").resolve()
    if not (target / marker).exists():
        target.mkdir(parents=True, exist_ok=True)
        archive_bytes = base64.b64decode(payload)
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            archive.extractall(target)
    return target

ROOT = _extract_bundle(_PAYLOAD, "scripts/build_dataset_inventory.py")
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
print("ROOT:", ROOT)
'''

TRAINING_BOOTSTRAP = '''import base64
import io
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_PAYLOAD = (
__PAYLOAD__
)

def _extract_bundle(payload: str, marker: str) -> Path:
    target = Path(os.environ.get("MSMD_WORK", "/kaggle/working/msmd-learning"))
    if not target.parent.exists():
        target = (Path.cwd() / "msmd-learning").resolve()
    if not (target / marker).exists():
        target.mkdir(parents=True, exist_ok=True)
        archive_bytes = base64.b64decode(payload)
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            archive.extractall(target)
    return target

ROOT = _extract_bundle(_PAYLOAD, "scripts/baseline_dorfer.py")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT_ROOT = Path(os.environ.get("MSMD_OUT", "/kaggle/working"))
print("ROOT:", ROOT)
print("OUT_ROOT:", OUT_ROOT)
'''

DEPENDENCIES_CELL = '''import importlib
import subprocess
import sys

required = {
    "numpy": "numpy>=2.4,<3",
    "pandas": "pandas>=3.0,<4",
    "pyarrow": "pyarrow>=24,<25",
    "yaml": "PyYAML>=6.0,<7",
    "PIL": "Pillow>=12.2,<13",
    "matplotlib": "matplotlib>=3.10,<4",
}
missing = []
for module in required:
    try:
        importlib.import_module(module)
    except Exception:
        missing.append(module)
print("missing:", missing)
if missing:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         *[required[module] for module in missing]],
        check=True,
    )
'''

RAW_CELL = '''import yaml

cfg_path = ROOT / "configs" / "preprocess_kaggle.yaml"
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

def looks_like_raw(path):
    path = Path(path)
    if not path.is_dir():
        return False
    hits = 0
    for child in path.iterdir():
        if child.is_dir() and ((child / "performances").is_dir() or (child / "scores").is_dir()):
            hits += 1
            if hits >= 20:
                return True
    return False

def find_raw(path, depth=2):
    path = Path(path)
    if looks_like_raw(path):
        return path
    if depth <= 0 or not path.is_dir():
        return None
    for child in path.iterdir():
        if child.is_dir():
            hit = find_raw(child, depth - 1)
            if hit is not None:
                return hit
    return None

dataset_candidates = []
input_root = Path("/kaggle/input")
if input_root.is_dir():
    for pattern in ("datasets/*/*/*", "datasets/*/*", "msmd*", "msmd*/*"):
        dataset_candidates.extend(sorted(str(p) for p in input_root.glob(pattern)))

candidates = [
    os.environ.get("MSMD_RAW"),
    cfg.get("raw_dir"),
    "/kaggle/input/msmd-aug-v1-1-no-audio",
    *dataset_candidates,
]
raw_dir = None
for cand in candidates:
    if not cand:
        continue
    hit = find_raw(cand, depth=2)
    if hit is not None:
        raw_dir = hit
        break
if raw_dir is None:
    raise RuntimeError(
        "Raw dataset not found. Set MSMD_RAW to the folder that directly "
        "contains <piece>/ dirs."
    )
cfg["raw_dir"] = str(raw_dir.resolve())
local_cfg = ROOT / "configs" / "preprocess_kaggle.local.yaml"
local_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print("raw_dir:", cfg["raw_dir"])
print("local config:", local_cfg)
'''

PUBLISH_CELL = '''import json
import shutil
import subprocess

user = os.environ.get("KAGGLE_USERNAME")
key = os.environ.get("KAGGLE_KEY")
proc_src = Path(cfg["processed_dir"]).resolve()

if not user or not key:
    print("KAGGLE_USERNAME/KAGGLE_KEY not set; skipping publish.")
else:
    if shutil.which("kaggle") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle"], check=True)
    kdir = Path.home() / ".kaggle"
    kdir.mkdir(parents=True, exist_ok=True)
    kaggle_json = kdir / "kaggle.json"
    kaggle_json.write_text(json.dumps({"username": user, "key": key}))
    os.chmod(kaggle_json, 0o600)

    prod = Path("/kaggle/tmp/msmd-proc-full")
    prod.mkdir(parents=True, exist_ok=True)
    target = prod / "processed"
    if not target.exists():
        if not proc_src.exists():
            raise FileNotFoundError(f"Processed dir not found: {proc_src}")
        os.replace(proc_src, target)

    total_bytes = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    free = shutil.disk_usage(prod).free
    print(f"processed: {total_bytes / 1e9:.2f} GB; free: {free / 1e9:.2f} GB")
    if free < total_bytes * 0.5:
        print("WARNING: low disk; set MSMD_PUBLISH_MODE=skip or publish per stage.")

    metadata = {
        "title": "msmd-proc-full",
        "id": f"{user}/msmd-proc-full",
        "licenses": [{"name": "CC0-1.0"}],
        "private": True,
    }
    (prod / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2))
    mode = os.environ.get("MSMD_PUBLISH_MODE", "zip")
    result = subprocess.run(
        ["kaggle", "datasets", "create", "-p", str(prod), "--dir-mode", mode],
        capture_output=True,
        text=True,
    )
    print(result.stdout, result.stderr)
    combined = result.stdout + result.stderr
    if "already exists" in combined.lower():
        subprocess.run(
            ["kaggle", "datasets", "version", "-p", str(prod),
             "-m", "full preprocessing", "--dir-mode", mode]
        )
    print("Same-session training can use MSMD_DATA=", target)
'''

T1_PUBLISH_CELL = '''import json
import shutil
import subprocess

_variant = globals().get("VARIANT", None)
user = os.environ.get("KAGGLE_USERNAME")
key = os.environ.get("KAGGLE_KEY")

if _variant != "C1":
    print("Skip publishing Task 1 checkpoint (only C1 is published).")
elif not user or not key:
    print("KAGGLE_USERNAME/KAGGLE_KEY not set; skipping T1 publish.")
elif not Path(CHECKPOINT_PATH).exists():
    print("Checkpoint not found:", CHECKPOINT_PATH)
else:
    if shutil.which("kaggle") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle"], check=True)
    kdir = Path.home() / ".kaggle"
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "kaggle.json").write_text(json.dumps({"username": user, "key": key}))
    os.chmod(kdir / "kaggle.json", 0o600)

    prod = Path("/kaggle/tmp/msmd-t1-full")
    run_dir = prod / RUN_ID
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CHECKPOINT_PATH, run_dir / "best.pt")
    metadata = {
        "title": "msmd-t1-full",
        "id": f"{user}/msmd-t1-full",
        "licenses": [{"name": "CC0-1.0"}],
        "private": True,
    }
    (prod / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2))
    result = subprocess.run(
        ["kaggle", "datasets", "create", "-p", str(prod), "--dir-mode", "zip"],
        capture_output=True,
        text=True,
    )
    print(result.stdout, result.stderr)
    combined = result.stdout + result.stderr
    if "already exists" in combined.lower():
        subprocess.run(
            ["kaggle", "datasets", "version", "-p", str(prod),
             "-m", "task1 checkpoint", "--dir-mode", "zip"]
        )
'''

TASK1_CKPT_OLD = '''TASK1_CKPT = OUT_ROOT / "checkpoints_full" / f"T1-C1_seed{SEED}-full" / "best.pt"
if not TASK1_CKPT.exists():
    alt = Path("/kaggle/input/msmd-t1-full") / f"T1-C1_seed{SEED}-full" / "best.pt"
    if alt.exists():
        TASK1_CKPT = alt
    else:
        raise FileNotFoundError(f"Task 1 full checkpoint not found: {TASK1_CKPT}")
'''

TASK1_CKPT_NEW = '''_run_name = f"T1-C1_seed{SEED}-full"
TASK1_CKPT = OUT_ROOT / "checkpoints_full" / _run_name / "best.pt"
if not TASK1_CKPT.exists():
    _ckpt_candidates = [Path("/kaggle/input/msmd-t1-full") / _run_name / "best.pt"]
    _input_root = Path("/kaggle/input")
    if _input_root.is_dir():
        for _pattern in (
            "datasets/*/*/" + _run_name + "/best.pt",
            "datasets/*/*/*/" + _run_name + "/best.pt",
            "*/" + _run_name + "/best.pt",
            "*/*/" + _run_name + "/best.pt",
        ):
            _ckpt_candidates.extend(sorted(_input_root.glob(_pattern)))
    for _candidate in _ckpt_candidates:
        if _candidate.exists():
            TASK1_CKPT = _candidate
            break
    else:
        raise FileNotFoundError(f"Task 1 full checkpoint not found: {TASK1_CKPT}")
'''

MARKDOWN_00 = """# 00 - Full-dataset preprocessing (Kaggle)

Turns the raw MSMD dataset into `msmd-proc-full`. The preprocessing code is
embedded in the first code cell, so **only the raw dataset needs to be
attached** (no `msmd-code` dataset).

**Prerequisites**
- Attach the raw MSMD Kaggle Dataset (e.g. `msmd-uploud`).
- Accelerator: **GPU T4 x2** (preprocessing is CPU-bound but this keeps the 12h session).
- Internet: **ON** (to install any missing packages and to publish the processed dataset).
- Optional secrets for publishing: `KAGGLE_USERNAME`, `KAGGLE_KEY`.

**Run order:** cells top-to-bottom. `core` -> `task1` -> `task2` can be run in
separate sessions; the processed folder lives in `/kaggle/tmp/processed_full`
(scratch). The last cell publishes it as the `msmd-proc-full` dataset.
"""

MARKDOWN_TRAIN = """# {title}

Self-contained notebook: the training code (`scripts/baseline_dorfer.py`,
`scripts/fulltrain_utils.py`) is embedded in the first code cell, so no
`msmd-code` dataset is required.

**Attach**
- `msmd-proc-full` (produced by notebook 00).{extra}

**Settings**
- Accelerator: **GPU T4 x2**.
- Resume is enabled by default across Kaggle sessions.
"""


def _source_text(cell: dict) -> str:
    return "".join(cell.get("source", []))


def _set_source(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def _find_cell(cells: list[dict], needle: str, cell_type: str = "code") -> int:
    for index, cell in enumerate(cells):
        if cell.get("cell_type") == cell_type and needle in _source_text(cell):
            return index
    raise KeyError(f"Cell with marker {needle!r} not found")


def _replace_cell(cells: list[dict], needle: str, text: str, cell_type: str = "code") -> None:
    index = _find_cell(cells, needle, cell_type)
    _set_source(cells[index], text)


def _append_code_cell(cells: list[dict], text: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "id": uuid.uuid4().hex[:8],
            "metadata": {},
            "outputs": [],
            "source": text.splitlines(keepends=True),
        }
    )


def load_notebook(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_notebook(path: Path, notebook: dict) -> None:
    path.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def patch_preprocess(path: Path, payload: str) -> None:
    notebook = load_notebook(path)
    cells = notebook["cells"]
    _set_source(cells[0], MARKDOWN_00)
    bootstrap = PREPROCESS_BOOTSTRAP.replace("__PAYLOAD__", payload_literal(payload))
    needle = "_PAYLOAD" if any("_PAYLOAD" in _source_text(c) for c in cells) else "def find_code_root"
    _replace_cell(cells, needle, bootstrap)
    _replace_cell(cells, "importlib", DEPENDENCIES_CELL)
    _replace_cell(cells, "def looks_like_raw", RAW_CELL)
    _replace_cell(cells, "/kaggle/tmp/msmd-proc-full", PUBLISH_CELL)
    save_notebook(path, notebook)


def patch_training(path: Path, payload: str, title: str, extra_note: str, add_t1_publish: bool) -> None:
    notebook = load_notebook(path)
    cells = notebook["cells"]
    _set_source(cells[0], MARKDOWN_TRAIN.format(title=title, extra=extra_note))
    bootstrap = TRAINING_BOOTSTRAP.replace("__PAYLOAD__", payload_literal(payload))
    needle = "_PAYLOAD" if any("_PAYLOAD" in _source_text(c) for c in cells) else "def _find_root"
    _replace_cell(cells, needle, bootstrap)
    if path == TASK2_NOTEBOOK:
        index = _find_cell(cells, "TASK1_CKPT")
        text = _source_text(cells[index])
        if TASK1_CKPT_OLD in text:
            _set_source(cells[index], text.replace(TASK1_CKPT_OLD, TASK1_CKPT_NEW))
        elif TASK1_CKPT_NEW not in text:
            raise ValueError("TASK1_CKPT block not recognized; refusing to guess")
    if add_t1_publish:
        if any("msmd-t1-full" in _source_text(c) for c in cells):
            _replace_cell(cells, "msmd-t1-full", T1_PUBLISH_CELL)
        else:
            _append_code_cell(cells, T1_PUBLISH_CELL)
    save_notebook(path, notebook)


def verify_payload(payload: str, expected: list[str]) -> None:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as archive:
        names = set(archive.namelist())
    missing = [name for name in expected if name not in names]
    if missing:
        raise AssertionError(f"Payload missing files: {missing}")
    print(f"  payload OK: {len(names)} files, {len(payload) / 1024:.1f} KB base64")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only verify payloads.")
    args = parser.parse_args()

    preprocess_payload = build_preprocess_payload()
    training_payload = build_training_payload()

    print("preprocess payload:")
    verify_payload(preprocess_payload, [*PREPROCESS_FILES, *_preprocess_sources()])
    print("training payload:")
    verify_payload(training_payload, TRAINING_FILES)

    if args.check:
        return 0

    patch_preprocess(PREPROCESS_NOTEBOOK, preprocess_payload)
    patch_training(
        TASK1_NOTEBOOK,
        training_payload,
        title="01 - Task 1 full-dataset training (Kaggle)",
        extra_note="",
        add_t1_publish=True,
    )
    patch_training(
        TASK2_NOTEBOOK,
        training_payload,
        title="02 - Task 2 full-dataset training (Kaggle)",
        extra_note="\n- `msmd-t1-full` (published by notebook 01) for the backbone checkpoint.",
        add_t1_publish=False,
    )
    print("patched:")
    for path in (PREPROCESS_NOTEBOOK, TASK1_NOTEBOOK, TASK2_NOTEBOOK):
        print("  ", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
