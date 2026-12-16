"""FastAPI app for the local MSMD deployment prototype.

Run:
    .venv-baseline\\Scripts\\python.exe -m uvicorn deploy.app.main:app --port 8000
"""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
import time
from collections import deque
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.inference import DemoStore, Task1Engine, Task2Engine
from src.msmd_models import get_entry, load_registry

ASSETS = ROOT / "deploy" / "assets"
PROCESSED_DIR = (
    ASSETS / "demo" if (ASSETS / "demo" / "windows_test.parquet").exists() else ROOT / "data" / "demo_processed"
)
PAGE_DIR = ASSETS / "pages"
REGISTRY_PATH = ASSETS / "model_registry.json"
STATIC_DIR = ROOT / "deploy" / "app" / "static"
REPORTS_DIR = ROOT / "training_outputs" / "reports" / "experiments_full"

app = FastAPI(title="MSMD Demo", version="0.2.0")

LATENCIES: deque[float] = deque(maxlen=100)


# ---------------------------------------------------------------------------
# Lazy singletons
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def store() -> DemoStore:
    return DemoStore(PROCESSED_DIR, split="test")


@lru_cache(maxsize=1)
def registry():
    return load_registry(REGISTRY_PATH)


@lru_cache(maxsize=16)
def task1_engine(config_id: str) -> Task1Engine:
    entry = get_entry(registry(), "task1", config_id)
    return Task1Engine(store(), entry.path)


@lru_cache(maxsize=16)
def task2_engine(config_id: str) -> Task2Engine:
    entry = get_entry(registry(), "task2", config_id)
    return Task2Engine(store(), entry.path)


def _record(started: float) -> float:
    elapsed = (time.perf_counter() - started) * 1000.0
    LATENCIES.append(elapsed)
    return round(elapsed, 1)


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

_BLUE_LUT = np.array(
    [
        [8, 19, 43],
        [16, 44, 84],
        [25, 76, 130],
        [47, 114, 176],
        [99, 158, 202],
        [166, 199, 226],
        [231, 242, 250],
    ],
    dtype=np.float32,
)


def _colormap(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 0.0, 1.0)
    positions = np.linspace(0.0, 1.0, len(_BLUE_LUT))
    channels = [np.interp(values, positions, _BLUE_LUT[:, channel]) for channel in range(3)]
    return np.stack(channels, axis=-1).astype(np.uint8)


def _spectrogram_png(array: np.ndarray, width: int = 320, height: int = 220) -> bytes:
    stats = store().norm_stats.get("audio", {})
    mean = np.asarray(stats.get("spec_mean", []), dtype=np.float32)
    std = np.asarray(stats.get("spec_std", []), dtype=np.float32)

    spec = np.asarray(array, dtype=np.float32)
    if spec.shape[0] == 92:
        spec = spec.T
    if mean.shape[0] == spec.shape[1]:
        spec = (spec - mean) / np.where(std < 1e-6, 1.0, std)

    low, high = np.percentile(spec, [1, 99])
    norm = (spec - low) / max(high - low, 1e-6)
    norm = np.clip(norm, 0.0, 1.0) ** 0.65
    image = _colormap(norm)
    image = np.transpose(image, (1, 0, 2))[::-1]

    pil = Image.fromarray(image, mode="RGB").resize((width, height), Image.BICUBIC)
    buffer = io.BytesIO()
    pil.save(buffer, format="PNG")
    return buffer.getvalue()


def _crop_png(array: np.ndarray, scale: int = 2) -> bytes:
    crop = np.asarray(array)
    if crop.ndim == 3:
        crop = crop[..., 0]
    if crop.dtype != np.uint8:
        crop = np.clip(crop, 0, 255).astype(np.uint8)
    pil = Image.fromarray(crop, mode="L")
    if scale != 1:
        pil = pil.resize((pil.width * scale, pil.height * scale), Image.BICUBIC)
    buffer = io.BytesIO()
    pil.save(buffer, format="PNG")
    return buffer.getvalue()


def _page_path(page_id: str) -> Path:
    bundled = PAGE_DIR / f"{page_id}.png"
    return bundled if bundled.exists() else store().page_image(page_id)


# ---------------------------------------------------------------------------
# Metrics / build info
# ---------------------------------------------------------------------------


def _read_csv(name: str) -> list[dict[str, str]]:
    path = REPORTS_DIR / name
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@lru_cache(maxsize=1)
def build_info() -> dict[str, str]:
    env_commit = os.environ.get("MSMD_BUILD_COMMIT", "").strip()
    env_date = os.environ.get("MSMD_BUILD_DATE", "").strip()
    if env_commit and env_commit != "unknown":
        return {"commit": env_commit, "date": env_date or date.today().isoformat()}

    commit, when = "unknown", date.today().isoformat()
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
        when = subprocess.check_output(
            ["git", "-C", str(ROOT), "log", "-1", "--format=%cs"], text=True
        ).strip()
    except Exception:  # noqa: BLE001 - git may be absent inside the container
        pass
    return {"commit": commit, "date": when}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class RankRequest(BaseModel):
    window_id: str
    config: str = "C1"
    scope: Literal["page", "five", "full"] = "page"
    top_k: int = 5


class ClassifyRequest(BaseModel):
    error_id: str
    config: str = "C1"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "torch": __import__("torch").__version__,
        "split": store().split,
        "build": build_info(),
        "registry": {
            task: [
                {
                    "config_id": entry.config_id,
                    "label": entry.label,
                    "short": entry.extra.get("short", entry.label),
                    "tag": entry.extra.get("tag", ""),
                    "run_id": entry.extra.get("run_id", ""),
                    "status": entry.status,
                    "available": entry.available,
                    "best": entry.extra.get("best", False),
                    "weights_mb": round(entry.path.stat().st_size / (1024 * 1024), 2)
                    if entry.path and entry.path.exists()
                    else None,
                }
                for entry in entries
            ]
            for task, entries in registry().items()
        },
    }


@app.get("/api/footer")
def footer() -> dict[str, Any]:
    info = build_info()
    average = round(float(np.mean(LATENCIES)), 1) if LATENCIES else None
    return {
        "dataset": "MSMD augmented v1.1 · msmd-proc-full-v2",
        "commit": info["commit"],
        "date": info["date"],
        "avg_latency_ms": average,
        "requests": len(LATENCIES),
    }


@app.get("/api/metrics/task1")
def metrics_task1() -> dict[str, Any]:
    rows = _read_csv("comparison_task1.csv")
    keys = ["val_mrr", "snippet_R1", "snippet_MRR", "page_R1", "full_R1", "full_MRR", "five_R1", "five_MRR"]
    return {
        row["variant"]: {
            "run_id": row["run_id"],
            "best_epoch": int(float(row["best_epoch"])),
            **{key: round(float(row[key]), 3) for key in keys},
        }
        for row in rows
    }


@app.get("/api/metrics/task2")
def metrics_task2() -> dict[str, Any]:
    rows = _read_csv("comparison_task2_full.csv")
    keys = ["val_macro_f1", "full_acc", "full_macro_f1", "pitch_macro_f1"]
    return {
        row["config"]: {
            "run_id": row["run_id"],
            "best_epoch": int(float(row["best_epoch"])),
            "n": int(float(row["n"])),
            **{key: round(float(row[key]), 3) for key in keys},
        }
        for row in rows
    }


@app.get("/api/demo/catalog")
def catalog(limit_windows: int = Query(16, ge=1, le=200)) -> dict[str, Any]:
    state = store()
    pieces = []
    for piece, group in state.pages.groupby("piece"):
        pieces.append(
            {
                "piece": piece,
                "label": piece.split("__")[-1].replace("-", " "),
                "pages": [
                    {
                        "page_id": row.page_id,
                        "page_num": int(row.page_num),
                        "n_systems": int(row.n_systems),
                    }
                    for row in group.itertuples()
                ],
            }
        )

    windows = state.windows_for_visual(limit=limit_windows)
    for window in windows:
        errors = state.errors_for_window(window["window_id"])
        seconds = float(window.get("onset_s", 0.0))
        window["onset_label"] = f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"
        window["variants"] = [
            {
                "error_id": error["error_id"],
                "class_name": error["class_name"],
                "pitch_delta": int(error["pitch_delta"]) if error["pitch_delta"] == error["pitch_delta"] else 0,
                "duration_ms": int(round(float(error.get("duration_frames") or 0) * 50)),
                "insert_offset_ms": int(round(float(error.get("insert_offset") or 0) * 50)),
            }
            for error in errors
        ]
    return {"pieces": pieces, "windows": windows}


@app.get("/api/page/{page_id}.png")
def page_image(page_id: str) -> FileResponse:
    state = store()
    if page_id not in set(state.pages["page_id"]):
        raise HTTPException(status_code=404, detail="page_id tidak dikenal")
    path = _page_path(page_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Citra tidak ditemukan: {path}")
    return FileResponse(path, media_type="image/png")


@app.get("/api/window/{window_id}/spectrogram.png")
def window_spectrogram(window_id: str, width: int = 320, height: int = 220) -> Response:
    row = store().window(window_id)
    array = np.asarray(store().audio_windows[int(row["window_row"])])
    return Response(_spectrogram_png(array, width=width, height=height), media_type="image/png")


@app.get("/api/error/{error_id}/spectrogram.png")
def error_spectrogram(error_id: str, width: int = 260, height: int = 180) -> Response:
    row = store().error(error_id)
    array = np.asarray(store().error_windows[int(row["error_row"])])
    return Response(_spectrogram_png(array, width=width, height=height), media_type="image/png")


@app.get("/api/notehead/{notehead_id}.png")
def notehead_png(notehead_id: str, scale: int = 2) -> Response:
    row = store().notehead(notehead_id)
    array = np.asarray(store().score_crops[int(row["crop_row"])])
    return Response(_crop_png(array, scale=scale), media_type="image/png")


@app.get("/api/audio/window/{window_id}.wav")
def window_audio(window_id: str) -> FileResponse:
    row = store().window(window_id)
    path = store().root / "audio" / f"w{int(row['window_row']):03d}.wav"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Klip audio belum dirender")
    return FileResponse(path, media_type="audio/wav")


@app.get("/api/notehead/{notehead_id}/context.png")
def notehead_context(notehead_id: str, half_width: int = 210, half_height: int = 64) -> Response:
    row = store().notehead(notehead_id)
    path = _page_path(str(row["page_id"]))
    if not path.exists():
        raise HTTPException(status_code=404, detail="Halaman tidak ditemukan")

    with Image.open(path) as page:
        image = page.convert("RGB")
        cx, cy = float(row["cx"]), float(row["cy"])
        left = max(0, int(cx - half_width))
        right = min(image.width, int(cx + half_width))
        top = max(0, int(cy - half_height))
        bottom = min(image.height, int(cy + half_height))
        crop = image.crop((left, top, right, bottom))
        draw = ImageDraw.Draw(crop)
        draw.rectangle(
            [
                float(row["box_left"]) - left,
                float(row["box_top"]) - top,
                float(row["box_left"]) + float(row["box_w"]) - left,
                float(row["box_top"]) + float(row["box_h"]) - top,
            ],
            outline=(232, 93, 158),
            width=2,
        )
        crop = crop.resize((crop.width * 2, crop.height * 2), Image.BICUBIC)

    buffer = io.BytesIO()
    crop.save(buffer, format="PNG")
    return Response(buffer.getvalue(), media_type="image/png")


@app.post("/api/task1/rank")
async def task1_rank(request: RankRequest) -> dict[str, Any]:
    started = time.perf_counter()
    engine = task1_engine(request.config)
    result = engine.rank(request.window_id, scope=request.scope, top_k=request.top_k)
    result["latency_ms"] = _record(started)
    result["config"] = request.config
    result["run_id"] = engine.run_id
    return result


@app.post("/api/task2/classify")
async def task2_classify(request: ClassifyRequest) -> dict[str, Any]:
    started = time.perf_counter()
    engine = task2_engine(request.config)
    result = engine.classify(request.error_id)
    result["latency_ms"] = _record(started)
    result["config"] = request.config
    result["run_id"] = engine.run_id
    return result


@app.get("/api/task2/batch")
async def task2_batch(config: str = "C1", limit: int = Query(24, ge=1, le=96)) -> dict[str, Any]:
    started = time.perf_counter()
    engine = task2_engine(config)
    ids = store().batch_errors(limit)
    results = engine.classify_many(ids)
    rows = []
    for result in results:
        rows.append(
            {
                "error_id": result["error_id"],
                "true_class": result["true_class"],
                "predicted_class": result["predicted_class"],
                "confidence": result["confidence"],
                "pitch_delta": result["pitch_delta"],
                "correct": result["predicted_class"] == result["true_class"],
            }
        )
    correct = sum(1 for row in rows if row["correct"])
    return {
        "config": config,
        "run_id": engine.run_id,
        "rows": rows,
        "n": len(rows),
        "correct": correct,
        "accuracy": round(100.0 * correct / max(1, len(rows)), 2),
        "latency_ms": _record(started),
    }


@app.get("/api/compare")
async def compare(
    task: Literal["task1", "task2"],
    window_id: str | None = None,
    error_id: str | None = None,
    scope: Literal["page", "five", "full"] = "page",
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    if task == "task1":
        if not window_id:
            raise HTTPException(status_code=400, detail="window_id wajib untuk task1")
        for entry in registry()["task1"]:
            if not entry.available:
                rows.append({"config": entry.config_id, "status": entry.status})
                continue
            started = time.perf_counter()
            result = task1_engine(entry.config_id).rank(window_id, scope=scope, top_k=1)
            top = result["candidates"][0] if result["candidates"] else None
            rows.append(
                {
                    "config": entry.config_id,
                    "label": entry.extra.get("short", entry.label),
                    "true_rank": result["true_rank"],
                    "top1_system": top["system_id"] if top else None,
                    "top1_score": top["score"] if top else None,
                    "top1_bars": top["bars"] if top else None,
                    "latency_ms": _record(started),
                    "status": "ready",
                }
            )
    else:
        if not error_id:
            raise HTTPException(status_code=400, detail="error_id wajib untuk task2")
        for entry in registry()["task2"]:
            if not entry.available:
                rows.append({"config": entry.config_id, "status": entry.status})
                continue
            started = time.perf_counter()
            result = task2_engine(entry.config_id).classify(error_id)
            rows.append(
                {
                    "config": entry.config_id,
                    "label": entry.extra.get("short", entry.label),
                    "predicted_class": result["predicted_class"],
                    "confidence": result["confidence"],
                    "true_class": result["true_class"],
                    "latency_ms": _record(started),
                    "status": "ready",
                }
            )
    return {"task": task, "rows": rows}


@app.get("/api/metrics")
def metrics() -> JSONResponse:
    return JSONResponse(
        {
            "task1": metrics_task1(),
            "task2": metrics_task2(),
            "build": build_info(),
        }
    )


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
