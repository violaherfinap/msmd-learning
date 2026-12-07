"""Run Task 2 configuration experiments (C1-C4) from the command line.

The experiments live in ``notebooks/06_task2_experiments.ipynb``. This runner
patches the parameter cell (``CONFIG_ID``, ``SEED``, ``OVERWRITE``,
``FAST_DEV``, ``REUSE_C1``), executes only the C1-C4 pipeline cells, and writes
per-config logs plus the executed notebook under ``logs/training/``.

Examples
--------
Run all four configs sequentially (reuse C1 baseline if its checkpoint exists)::

    python scripts/run_task2_configs.py

Run a subset and force retraining of C1 instead of reusing the baseline::

    python scripts/run_task2_configs.py --configs C1 C2 --no-reuse-c1

Smoke test on a tiny run before the full sweep::

    python scripts/run_task2_configs.py --configs C4 --mode smoke

Prerequisites
-------------
- ``data/processed/`` artifacts extracted (see ``reports/HANDOFF_TEMAN.md``).
- Task 1 backbone checkpoint ``checkpoints/T1-C1_seed42/best.pt``.
- Extra packages: ``pip install nbformat nbclient`` (plus torch and matplotlib).

The notebook is the source of truth for hyperparameters. This script never
edits the notebook on disk; it only patches an in-memory copy per run.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "06_task2_experiments.ipynb"
LOG_DIR = ROOT / "logs" / "training"
TASK1_CKPT = ROOT / "checkpoints" / "T1-C1_seed42" / "best.pt"
BASELINE_CKPT = ROOT / "checkpoints" / "T2-baseline_seed42" / "best.pt"

CONFIG_IDS = ("C1", "C2", "C3", "C4")
MODES = ("full", "overwrite", "smoke")

PARAM_CELL_MARKERS = ("CONFIG_ID =", "REUSE_C1")
GPU_MARKER = "GPU Training Inline"
DEFAULT_CELL_CUTOFF = 15


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Task 2 config experiments from notebook 06.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=CONFIG_IDS,
        default=list(CONFIG_IDS),
        help="Config subsets to run, in the given order.",
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="full",
        help=(
            "full: keep existing runs, error if present. "
            "overwrite: retrain and overwrite. "
            "smoke: fast_dev run that overwrites outputs."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--reuse-c1",
        dest="reuse_c1",
        action="store_true",
        default=True,
        help="Reuse the T2-baseline checkpoint for C1 when available.",
    )
    parser.add_argument(
        "--no-reuse-c1",
        dest="reuse_c1",
        action="store_false",
        help="Retrain C1 from the Task 1 backbone even if the baseline exists.",
    )
    parser.add_argument(
        "--notebook",
        type=Path,
        default=NOTEBOOK,
        help="Notebook to execute.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=LOG_DIR,
        help="Directory for per-run logs and executed notebooks.",
    )
    parser.add_argument(
        "--kernel",
        default="python311",
        help="Jupyter kernel name used to execute the notebook.",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Continue with the next config if one fails.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan and exit without executing.",
    )
    return parser.parse_args(argv)


def log(message: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def find_param_cell(nb: nbformat.NotebookNode) -> int:
    for index, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        source = "".join(cell.source)
        if all(marker in source for marker in PARAM_CELL_MARKERS):
            return index
    raise SystemExit(
        "Could not find the parameter cell (CONFIG_ID + REUSE_C1) in the notebook."
    )


def find_gpu_cell(nb: nbformat.NotebookNode) -> int | None:
    for index, cell in enumerate(nb.cells):
        if cell.cell_type == "code" and GPU_MARKER in "".join(cell.source):
            return index
    return None


def patch_param_cell(cell: nbformat.NotebookNode, values: dict[str, object]) -> None:
    lines: list[str] = []
    patched: set[str] = set()
    for line in cell.source.splitlines():
        stripped = line.strip()
        replaced = False
        for name, value in values.items():
            if stripped.startswith(f"{name} "):
                indent = line[: len(line) - len(line.lstrip())]
                lines.append(f"{indent}{name} = {value}")
                patched.add(name)
                replaced = True
                break
        if not replaced:
            lines.append(line)
    missing = set(values) - patched
    if missing:
        raise SystemExit(f"Could not patch parameter(s): {sorted(missing)}")
    cell.source = "\n".join(lines)


def build_notebook(path: Path, config_id: str, args: argparse.Namespace, reuse_c1: bool):
    nb = nbformat.read(path, as_version=4)
    param_index = find_param_cell(nb)
    patch_param_cell(
        nb.cells[param_index],
        {
            "CONFIG_ID": f'"{config_id}"',
            "SEED": args.seed,
            "OVERWRITE": args.mode in {"overwrite", "smoke"},
            "FAST_DEV": args.mode == "smoke",
            "REUSE_C1": reuse_c1,
        },
    )

    gpu_index = find_gpu_cell(nb)
    cutoff = gpu_index if gpu_index is not None else DEFAULT_CELL_CUTOFF
    nb.cells = nb.cells[:cutoff]
    return nb


def execute_notebook(nb, args: argparse.Namespace, log_path: Path) -> Path:
    from nbclient import NotebookClient

    def write_log(message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def on_cell_complete(cell, cell_index, **kwargs):
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream":
                for stream_line in output.get("text", "").splitlines():
                    if stream_line.strip():
                        write_log(f"  out[{cell_index}] {stream_line}")
            elif output.get("output_type") == "error":
                write_log(
                    f"  ERROR[{cell_index}] "
                    f"{output.get('ename')}: {output.get('evalue')}"
                )

    client = NotebookClient(
        nb,
        timeout=-1,
        kernel_name=args.kernel,
        resources={"metadata": {"path": str(ROOT)}},
        allow_errors=False,
    )
    client.on_cell_complete = on_cell_complete
    client.execute()

    executed_path = log_path.with_suffix(".executed.ipynb")
    try:
        nbformat.write(nb, executed_path)
    except Exception:  # pragma: no cover - best-effort artifact
        traceback.print_exc()
    return executed_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not args.notebook.exists():
        raise SystemExit(f"Notebook not found: {args.notebook}")
    if not (ROOT / "data" / "processed").exists():
        raise SystemExit(
            f"Missing data directory: {ROOT / 'data' / 'processed'}. "
            "Extract the preprocessing Release first (see reports/HANDOFF_TEMAN.md)."
        )
    if not TASK1_CKPT.exists():
        raise SystemExit(
            f"Missing Task 1 backbone checkpoint: {TASK1_CKPT}. "
            "Run notebooks/05_task1_experiments.ipynb with VARIANT='C1' first."
        )

    reuse_c1 = bool(args.reuse_c1 and BASELINE_CKPT.exists())
    if args.reuse_c1 and not BASELINE_CKPT.exists():
        log(
            "T2-baseline checkpoint not found; C1 will be retrained from the "
            "Task 1 backbone."
        )

    args.log_dir.mkdir(parents=True, exist_ok=True)

    log(f"Notebook : {args.notebook}")
    log(f"Configs  : {', '.join(args.configs)}")
    log(f"Mode     : {args.mode}")
    log(f"Seed     : {args.seed}")
    log(f"Reuse C1 : {reuse_c1}")
    log(f"Kernel   : {args.kernel}")
    log(f"Logs     : {args.log_dir}")

    if args.dry_run:
        for config_id in args.configs:
            log(f"  would run {config_id} (reuse_c1={reuse_c1 and config_id == 'C1'})")
        return 0

    failures: list[str] = []
    for config_id in args.configs:
        run_reuse = reuse_c1 if config_id == "C1" else False
        log_path = args.log_dir / f"t2_{config_id}_{args.mode}_seed{args.seed}.log"
        log_path.write_text("", encoding="utf-8")

        log(f"START config={config_id} reuse_c1={run_reuse} log={log_path}")
        started = time.time()
        try:
            nb = build_notebook(args.notebook, config_id, args, run_reuse)
            executed_path = execute_notebook(nb, args, log_path)
            elapsed = time.time() - started
            log(
                f"DONE config={config_id} in {elapsed / 60:.1f} min "
                f"(executed notebook: {executed_path})"
            )
        except Exception:
            elapsed = time.time() - started
            failures.append(config_id)
            log(f"FAILED config={config_id} after {elapsed / 60:.1f} min")
            traceback.print_exc()
            if not args.keep_going:
                log("Stopping on first failure (use --keep-going to continue).")
                return 1

    if failures:
        log(f"Finished with failures: {', '.join(failures)}")
        return 1

    log("All requested configs finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
