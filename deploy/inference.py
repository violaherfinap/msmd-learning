"""Inference engine for the MSMD deployment prototype.

Two tasks, both CPU-friendly:

* Task 1: rank score "systems" for a given audio window. Candidate score is the
  maximum cosine similarity over the noteheads that belong to the system, which
  mirrors ``scripts/fulltrain_utils.evaluate_task1``.
* Task 2: classify a performance-error window into the four canonical classes.

The engine reads artifacts produced by ``configs/preprocess_demo.yaml``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Normalized log-mel values produce subnormal floats, which make small CNN
# forwards ~200x slower on CPU. Flushing them keeps inference in milliseconds.
try:  # x86-only API
    torch.set_flush_denormal(True)
except Exception:  # noqa: BLE001 - not available on every platform
    pass

from src.msmd_models import (
    embed_audio_rows,
    embed_image_rows,
    load_task1_model,
    load_task2_model,
    preprocess_audio_array,
    preprocess_image_batch,
    project_cca,
)

CLASS_ORDER = ["clean", "wrong_pitch", "delete", "insert"]

# Used only when a checkpoint predates dataset provenance metadata.
FALLBACK_IMAGE_MEAN = 0.8936307257819602
FALLBACK_IMAGE_STD = 0.26513359410817494


def _image_stats(config: dict[str, Any]) -> tuple[float, float]:
    """Resolve the image normalization used when the checkpoint was trained.

    New checkpoints store the dataset statistics in ``config``. Checkpoints
    from before dataset provenance metadata fall back to the legacy constants
    that the old training code hardcoded.
    """
    mean = config.get("image_mean")
    std = config.get("image_std")
    if mean is not None and std is not None and float(std) > 0:
        return float(mean), float(std)
    return FALLBACK_IMAGE_MEAN, FALLBACK_IMAGE_STD


# ---------------------------------------------------------------------------
# Artifact store
# ---------------------------------------------------------------------------


class DemoStore:
    """Read-only access to the demo preprocessing artifacts."""

    def __init__(self, processed_dir: str | Path, split: str = "test") -> None:
        self.root = Path(processed_dir)
        self.split = split
        if not self.root.exists():
            raise FileNotFoundError(
                f"Artefak demo tidak ditemukan: {self.root}. "
                "Jalankan scripts/run_preprocessing.py --config configs/preprocess_demo.yaml"
            )

        self.pages = self._parquet(f"pages_{split}")
        self.systems = self._parquet(f"systems_{split}")
        self.noteheads = self._parquet(f"noteheads_{split}")
        self.notehead_systems = self._parquet(f"notehead_systems_{split}")
        self.windows = self._parquet(f"windows_{split}")
        self.task2_windows = self._parquet(f"task2_windows_{split}")

        self.pairs_system = self._parquet(f"pairs_system_{split}", required=False)

        self.class_map = json.loads(
            (self.root / "task2_class_map.json").read_text(encoding="utf-8")
        )
        self.norm_stats = json.loads(
            (self.root / "norm_stats.json").read_text(encoding="utf-8")
        )
        bars_path = self.root / "system_bars.json"
        self.system_bars = (
            json.loads(bars_path.read_text(encoding="utf-8")) if bars_path.exists() else {}
        )

        self._system_index = {
            system_id: index for index, system_id in enumerate(self.systems["system_id"])
        }
        self._page_systems: dict[str, list[str]] = {
            page_id: group["system_id"].tolist()
            for page_id, group in self.systems.groupby("page_id")
        }
        self._window_index = {
            window_id: index for index, window_id in enumerate(self.windows["window_id"])
        }
        self._error_index = {
            error_id: index
            for index, error_id in enumerate(self.task2_windows["error_id"])
        }
        self._notehead_index = {
            notehead_id: index
            for index, notehead_id in enumerate(self.noteheads["notehead_id"])
        }

        self.notehead_system = self.notehead_systems.set_index("notehead_id")["system_id"]
        self._system_noteheads: dict[str, np.ndarray] = {}
        for system_id, group in self.notehead_systems.groupby("system_id"):
            rows = self.noteheads.set_index("notehead_id").reindex(
                group["notehead_id"]
            )["crop_row"]
            self._system_noteheads[system_id] = rows.dropna().to_numpy(dtype=np.int64)

        self._pages_by_piece = {
            piece: group["page_id"].tolist()
            for piece, group in self.pages.groupby("piece")
        }
        self._array_cache: dict[str, np.ndarray] = {}

    # -- arrays ------------------------------------------------------------

    def _array(self, name: str) -> np.ndarray:
        """Load small arrays into RAM; keep large ones memory-mapped.

        Random access into the 35 MB notehead crop file dominates inference time
        when memory-mapped, so the deployment bundle is loaded eagerly.
        """
        if name not in self._array_cache:
            path = self.root / f"{name}_{self.split}.npy"
            size_mb = path.stat().st_size / (1024 * 1024)
            self._array_cache[name] = np.load(
                path, mmap_mode=None if size_mb <= 96 else "r"
            )
        return self._array_cache[name]

    # -- helpers -----------------------------------------------------------

    def _parquet(self, stem: str, required: bool = True) -> pd.DataFrame:
        path = self.root / f"{stem}.parquet"
        if not path.exists():
            if required:
                raise FileNotFoundError(f"Artefak hilang: {path}")
            return pd.DataFrame()
        return pd.read_parquet(path)

    @property
    def score_crops(self) -> np.ndarray:
        return self._array("score_crops")

    @property
    def audio_windows(self) -> np.ndarray:
        return self._array("audio_windows")

    @property
    def error_windows(self) -> np.ndarray:
        return self._array("error_windows")

    def window(self, window_id: str) -> pd.Series:
        try:
            return self.windows.iloc[self._window_index[window_id]]
        except KeyError as exc:
            raise KeyError(f"window_id tidak dikenal: {window_id}") from exc

    def error(self, error_id: str) -> pd.Series:
        try:
            return self.task2_windows.iloc[self._error_index[error_id]]
        except KeyError as exc:
            raise KeyError(f"error_id tidak dikenal: {error_id}") from exc

    def page_image(self, page_id: str) -> Path:
        row = self.pages.set_index("page_id").loc[page_id]
        return Path(str(row["image_path"]))

    def system_box(self, system_id: str) -> dict[str, float]:
        row = self.systems.set_index("system_id").loc[system_id]
        return {
            "x0": float(row["bbox_x0"]),
            "y0": float(row["bbox_y0"]),
            "x1": float(row["bbox_x1"]),
            "y1": float(row["bbox_y1"]),
        }

    def windows_for_visual(self, limit: int = 24) -> list[dict[str, Any]]:
        """Pick one window per (page, pitch) so the gallery stays readable."""
        seen: set[tuple[str, int]] = set()
        chosen: list[dict[str, Any]] = []
        for row in self.windows.itertuples(index=False):
            key = (row.page_id, int(row.pitch))
            if key in seen:
                continue
            seen.add(key)
            chosen.append(
                {
                    "window_id": row.window_id,
                    "notehead_id": row.notehead_id,
                    "page_id": row.page_id,
                    "piece": row.piece,
                    "pitch": int(row.pitch),
                    "soundfont": row.soundfont,
                    "tempo": float(row.tempo),
                    "onset_s": float(row.onset_s),
                }
            )
            if len(chosen) >= limit:
                break
        return chosen

    def errors_for_window(self, window_id: str) -> list[dict[str, Any]]:
        subset = self.task2_windows[self.task2_windows["source_window_id"] == window_id]
        return subset.sort_values("class_id").to_dict("records")

    def batch_errors(self, limit: int = 24) -> list[str]:
        """Deterministic batch spread across every demo piece and all classes."""
        n_sources = max(1, limit // 4)
        pieces = self.task2_windows["piece"].unique().tolist()
        per_piece = max(1, -(-n_sources // len(pieces)))

        picks: dict[str, list[str]] = {}
        for piece in pieces:
            subset = self.task2_windows[self.task2_windows["piece"] == piece]
            sources = subset["source_window_id"].unique()
            if len(sources) == 0:
                continue
            indices = np.linspace(0, len(sources) - 1, min(per_piece, len(sources))).astype(int)
            picks[piece] = sources[indices].tolist()

        chosen: list[str] = []
        for round_index in range(per_piece):
            for piece in pieces:
                piece_picks = picks.get(piece, [])
                if round_index < len(piece_picks):
                    chosen.append(piece_picks[round_index])

        frames = []
        for source_id in chosen:
            frames.append(self.task2_windows[self.task2_windows["source_window_id"] == source_id])
            if sum(len(frame) for frame in frames) >= limit:
                break
        if not frames:
            return []
        return pd.concat(frames).sort_values("class_id")["error_id"].head(limit).tolist()

    def notehead(self, notehead_id: str) -> pd.Series:
        index = self._notehead_index.get(notehead_id)
        if index is None:
            raise KeyError(f"notehead_id tidak dikenal: {notehead_id}")
        return self.noteheads.iloc[index]


# ---------------------------------------------------------------------------
# Task 1: system ranking
# ---------------------------------------------------------------------------


class Task1Engine:
    def __init__(
        self,
        store: DemoStore,
        checkpoint_path: str | Path,
        device: str = "cpu",
        cache_dir: str | Path | None = None,
    ) -> None:
        self.store = store
        self.device = torch.device(device)
        self.model, self.config, payload = load_task1_model(checkpoint_path, self.device)
        self.run_id = payload.get("config", {}).get("run_id", Path(checkpoint_path).parent.name)
        self.image_mean, self.image_std = _image_stats(self.config)
        # Run ids are reused across retraining, so the cache key must include
        # the checkpoint bytes; otherwise old embeddings are served silently.
        self.checkpoint_id = hashlib.sha256(
            Path(checkpoint_path).read_bytes()
        ).hexdigest()[:16]
        self._cache_dir = Path(cache_dir) if cache_dir else store.root / "cache"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._notehead_emb: torch.Tensor | None = None
        self._window_emb: torch.Tensor | None = None

    # -- embeddings --------------------------------------------------------

    def _cache_key(self, kind: str, n_rows: int) -> str:
        return f"{self.run_id}__{self.checkpoint_id}__{kind}__{n_rows}.npz"

    def _load_or_build(
        self,
        kind: str,
        path: Path,
        rows: np.ndarray,
        encoder: torch.nn.Module,
        mean: torch.Tensor | None,
        projection: torch.Tensor | None,
        is_audio: bool,
    ) -> torch.Tensor:
        cache_path = self._cache_dir / self._cache_key(kind, len(rows))
        if cache_path.exists():
            data = np.load(cache_path)
            if int(data["rows"].shape[0]) == len(rows) and np.array_equal(
                data["rows"], rows[: len(data["rows"])]
            ):
                return torch.from_numpy(data["emb"])

        if is_audio:
            hidden = embed_audio_rows(
                encoder, path, rows, batch_size=128, device=self.device
            )
        else:
            hidden = embed_image_rows(
                encoder,
                path,
                rows,
                batch_size=128,
                device=self.device,
                mean=self.image_mean,
                std=self.image_std,
            )
        hidden = hidden.to(self.device)
        if mean is not None and projection is not None:
            emb = project_cca(hidden, mean, projection).cpu()
        else:
            emb = F.normalize(hidden, dim=1).cpu()
        np.savez_compressed(cache_path, emb=emb.numpy(), rows=rows)
        return emb

    @property
    def notehead_embeddings(self) -> torch.Tensor:
        if self._notehead_emb is None:
            rows = self.store.noteheads.sort_values("crop_row")["crop_row"].to_numpy(
                dtype=np.int64
            )
            cca = self.model.cca
            self._notehead_emb = self._load_or_build(
                "sheet",
                self.store.root / f"score_crops_{self.store.split}.npy",
                rows,
                self.model.sheet,
                cca.mean1 if cca is not None else None,
                cca.U if cca is not None else None,
                is_audio=False,
            )
        return self._notehead_emb

    @property
    def window_embeddings(self) -> torch.Tensor:
        if self._window_emb is None:
            rows = self.store.windows.sort_values("window_row")["window_row"].to_numpy(
                dtype=np.int64
            )
            cca = self.model.cca
            self._window_emb = self._load_or_build(
                "audio",
                self.store.root / f"audio_windows_{self.store.split}.npy",
                rows,
                self.model.audio,
                cca.mean2 if cca is not None else None,
                cca.V if cca is not None else None,
                is_audio=True,
            )
        return self._window_emb

    # -- scoring -----------------------------------------------------------

    def _system_scores(self, query: torch.Tensor) -> pd.DataFrame:
        """Max cosine similarity over the noteheads of each system."""
        noteheads = self.store.noteheads.sort_values("crop_row")
        crop_rows = noteheads["crop_row"].to_numpy(dtype=np.int64)
        position = {int(row): index for index, row in enumerate(crop_rows)}
        sims = (self.notehead_embeddings @ query).numpy()

        scores: list[dict[str, Any]] = []
        for system_id, rows in self.store._system_noteheads.items():
            if len(rows) == 0:
                continue
            indices = [position[int(row)] for row in rows if int(row) in position]
            if not indices:
                continue
            scores.append({"system_id": system_id, "score": float(sims[indices].max())})
        frame = pd.DataFrame(scores)
        columns = ["system_id", "page_id"]
        if "n_noteheads" in self.store.systems.columns:
            columns.append("n_noteheads")
        frame = frame.merge(self.store.systems[columns], on="system_id", how="left")
        if "n_noteheads" not in frame.columns:
            frame["n_noteheads"] = 0
        return frame

    def rank(
        self,
        window_id: str,
        scope: str = "page",
        top_k: int = 5,
    ) -> dict[str, Any]:
        window = self.store.window(window_id)
        row = int(window["window_row"])
        query = self.window_embeddings[row]

        frame = self._system_scores(query)

        if scope == "page":
            frame = frame[frame["page_id"] == window["page_id"]]
        elif scope == "five":
            frame = self._five_candidates(window_id, frame)
        elif scope != "full":
            raise ValueError(f"scope tidak dikenal: {scope}")

        frame = frame.sort_values("score", ascending=False).reset_index(drop=True)
        frame["rank"] = np.arange(1, len(frame) + 1)

        true_system = self.store.notehead_system.get(window["notehead_id"])
        true_rank = None
        if isinstance(true_system, str):
            match = frame.index[frame["system_id"] == true_system]
            if len(match):
                true_rank = int(frame.loc[match[0], "rank"])

        top = frame.head(top_k)
        return {
            "window_id": window_id,
            "page_id": str(window["page_id"]),
            "scope": scope,
            "latency_ready": True,
            "candidates": [
                {
                    "rank": int(row_data["rank"]),
                    "system_id": str(row_data["system_id"]),
                    "score": round(float(row_data["score"]), 4),
                    "page_id": str(row_data["page_id"]),
                    "n_noteheads": int(row_data["n_noteheads"]),
                    "bbox": self.store.system_box(str(row_data["system_id"])),
                    "bars": self.store.system_bars.get(str(row_data["system_id"])),
                    "is_true": str(row_data["system_id"]) == str(true_system),
                }
                for _, row_data in top.iterrows()
            ],
            "n_candidates": int(len(frame)),
            "true_system_id": str(true_system) if isinstance(true_system, str) else None,
            "true_rank": true_rank,
        }

    def _five_candidates(self, window_id: str, frame: pd.DataFrame) -> pd.DataFrame:
        if self.store.pairs_system.empty:
            return frame.head(5)
        subset = self.store.pairs_system[
            self.store.pairs_system["window_id"] == window_id
        ]
        if subset.empty:
            return frame.head(5)
        return frame[frame["system_id"].isin(subset["candidate_system_id"])]


# ---------------------------------------------------------------------------
# Task 2: error classification
# ---------------------------------------------------------------------------


class Task2Engine:
    def __init__(
        self,
        store: DemoStore,
        checkpoint_path: str | Path,
        device: str = "cpu",
    ) -> None:
        self.store = store
        self.device = torch.device(device)
        self.model, self.config, payload = load_task2_model(checkpoint_path, self.device)
        self.run_id = payload.get("config", {}).get("run_id", Path(checkpoint_path).parent.name)
        self.image_mean, self.image_std = _image_stats(self.config)

    def classify(self, error_id: str) -> dict[str, Any]:
        row = self.store.error(error_id)
        notehead_row = int(
            self.store.noteheads.set_index("notehead_id").loc[row["notehead_id"], "crop_row"]
        )
        error_row = int(row["error_row"])

        image = np.asarray(self.store.score_crops[notehead_row])
        spec = np.asarray(self.store.error_windows[error_row])

        image_tensor = preprocess_image_batch(
            image[None, ...], mean=self.image_mean, std=self.image_std
        ).to(self.device)
        spec_tensor = (
            preprocess_audio_array(spec).unsqueeze(0).unsqueeze(1).to(self.device)
        )

        self.model.eval()
        with torch.no_grad():
            logits = self.model(image_tensor, spec_tensor)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]

        return self._result(row, probs)

    def classify_many(self, error_ids: list[str]) -> list[dict[str, Any]]:
        """One batched forward pass instead of N single-sample passes."""
        rows = [self.store.error(error_id) for error_id in error_ids]
        notehead_rows = [
            int(self.store.noteheads.set_index("notehead_id").loc[row["notehead_id"], "crop_row"])
            for row in rows
        ]
        images = np.stack([np.asarray(self.store.score_crops[item]) for item in notehead_rows])
        specs = np.stack(
            [np.asarray(self.store.error_windows[int(row["error_row"])]) for row in rows]
        ).astype(np.float32)

        image_tensor = preprocess_image_batch(
            images, mean=self.image_mean, std=self.image_std
        ).to(self.device)
        spec_tensor = torch.from_numpy(specs).permute(0, 2, 1).unsqueeze(1).to(self.device)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(image_tensor, spec_tensor)
            probabilities = F.softmax(logits, dim=1).cpu().numpy()

        return [self._result(row, probability) for row, probability in zip(rows, probabilities)]

    def _result(self, row: pd.Series, probs: np.ndarray) -> dict[str, Any]:
        order = [
            self.store.class_map["class_names"][str(index)] for index in range(probs.shape[0])
        ]
        ranked = sorted(zip(order, probs.tolist()), key=lambda item: -item[1])
        return {
            "error_id": str(row["error_id"]),
            "source_window_id": str(row["source_window_id"]),
            "notehead_id": str(row["notehead_id"]),
            "true_class": str(row["class_name"]),
            "pitch_delta": int(row["pitch_delta"]) if pd.notna(row["pitch_delta"]) else None,
            "predicted_class": ranked[0][0],
            "confidence": round(float(ranked[0][1]), 4),
            "probabilities": {name: round(float(value), 4) for name, value in ranked},
        }


@dataclass(frozen=True)
class Engines:
    store: DemoStore
    task1: Task1Engine
    task2: Task2Engine
