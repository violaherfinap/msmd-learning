"""Measure warm inference latency of the local demo service.

The service must already be running (``python -m uvicorn deploy.app.main:app``).
For every measured endpoint the script performs one warm-up call, then a fixed
number of repetitions, and reports the median together with the minimum and
maximum. Results are written to ``reports/deployment_latency.csv``.

    python scripts/measure_deploy_latency.py
    python scripts/measure_deploy_latency.py --reps 7 --batch-reps 5
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8000"
OUT = ROOT / "reports" / "deployment_latency.csv"


def _get(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def _post(path: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        BASE + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def _timed(call, reps: int) -> dict[str, float]:
    began = time.perf_counter()
    call()  # warm-up: reported as the cold call, not part of the repetitions
    cold = (time.perf_counter() - began) * 1000.0
    samples = []
    reported = []
    for _ in range(reps):
        started = time.perf_counter()
        result = call()
        samples.append((time.perf_counter() - started) * 1000.0)
        if isinstance(result, dict) and "latency_ms" in result:
            reported.append(float(result["latency_ms"]))
    return {
        "reps": reps,
        "cold_ms": round(cold, 1),
        "median_ms": round(statistics.median(samples), 1),
        "min_ms": round(min(samples), 1),
        "max_ms": round(max(samples), 1),
        "server_median_ms": round(statistics.median(reported), 1) if reported else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--batch-reps", type=int, default=3)
    args = parser.parse_args()

    catalog = _get("/api/demo/catalog")
    window_id = catalog["windows"][0]["window_id"]
    variant = catalog["windows"][0]["variants"][0]
    error_id = variant["error_id"]

    measurements = [
        (
            "task1_rank_page_C3",
            f"POST /api/task1/rank (page, C3)",
            lambda: _post(
                "/api/task1/rank",
                {"window_id": window_id, "config": "C3", "scope": "page", "top_k": 5},
            ),
            args.reps,
        ),
        (
            "task1_rank_full_C3",
            "POST /api/task1/rank (full, C3)",
            lambda: _post(
                "/api/task1/rank",
                {"window_id": window_id, "config": "C3", "scope": "full", "top_k": 5},
            ),
            args.reps,
        ),
        (
            "task2_classify_C4",
            "POST /api/task2/classify (C4)",
            lambda: _post("/api/task2/classify", {"error_id": error_id, "config": "C4"}),
            args.reps,
        ),
        (
            "task2_batch24_C4",
            "GET /api/task2/batch (24, C4)",
            lambda: _get("/api/task2/batch?config=C4&limit=24"),
            args.batch_reps,
        ),
        (
            "compare_task1",
            "GET /api/compare (task1)",
            lambda: _get(f"/api/compare?task=task1&window_id={urllib.parse.quote(window_id)}&scope=page"),
            args.batch_reps,
        ),
    ]

    rows = []
    for key, label, call, reps in measurements:
        result = _timed(call, reps)
        rows.append({"endpoint": key, "description": label, **result})
        print(f"{label:<42} cold {result['cold_ms']:>8.1f} ms  "
              f"median {result['median_ms']:>7.1f} ms  "
              f"(min {result['min_ms']:.1f}, max {result['max_ms']:.1f})")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()
