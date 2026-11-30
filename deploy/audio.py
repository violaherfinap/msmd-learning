"""Synthesize short audio clips from the dataset MIDI piano-roll.

MSMD augmented v1.1 (no-audio) does not ship recordings, only extracted
features. These helpers render a 2.1 s window (42 frames at 20 fps) from the
``midi`` piano-roll so the Task 1 query can be played with the timing and pitch
of the score.

The timbre is intentionally simple (three harmonics + exponential decay); it is
an illustration, not a reproduction of the original soundfont.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 22050
FPS = 20
WIN_FRAMES = 42


def midi_path(raw_dir: str | Path, piece: str, perf_name: str) -> Path:
    return (
        Path(raw_dir)
        / piece
        / "performances"
        / perf_name
        / "features"
        / f"{perf_name}.flac_midi.npy"
    )


def load_midi_roll(raw_dir: str | Path, piece: str, perf_name: str) -> np.ndarray:
    path = midi_path(raw_dir, piece, perf_name)
    if not path.exists():
        raise FileNotFoundError(f"MIDI roll tidak ditemukan: {path}")
    return np.load(path, mmap_mode="r")


def slice_window(roll: np.ndarray, start_frame: int, end_frame: int) -> np.ndarray:
    start = max(0, int(start_frame))
    end = min(roll.shape[1], int(end_frame))
    if end <= start:
        end = min(roll.shape[1], start + 1)
    return np.array(roll[:, start:end], dtype=np.uint8)


def render_roll(
    roll: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    fps: int = FPS,
) -> np.ndarray:
    """Additive synthesis of a piano-roll slice, normalized to ±0.85."""
    frames = roll.shape[1]
    total = int(np.ceil(frames / fps * sample_rate))
    if total <= 0:
        return np.zeros(1, dtype=np.float32)

    output = np.zeros(total, dtype=np.float64)
    pitches = np.flatnonzero(np.asarray(roll).any(axis=1))

    for pitch in pitches:
        row = np.asarray(roll[pitch])
        edges = np.diff(np.concatenate([[0], row, [0]]))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        frequency = 440.0 * 2.0 ** ((int(pitch) - 69) / 12.0)
        for start_frame, end_frame in zip(starts, ends):
            duration = max(1, int(round((end_frame - start_frame) / fps * sample_rate)))
            begin = int(round(start_frame / fps * sample_rate))
            end = min(total, begin + duration)
            if end <= begin:
                continue
            t = np.arange(end - begin) / sample_rate
            envelope = np.exp(-t / 0.45) * (1.0 - np.exp(-t / 0.006))
            tail = min(len(envelope), int(0.03 * sample_rate))
            if tail > 1:
                envelope[-tail:] *= np.linspace(1.0, 0.0, tail)
            wave = (
                np.sin(2 * np.pi * frequency * t)
                + 0.35 * np.sin(2 * np.pi * 2 * frequency * t)
                + 0.15 * np.sin(2 * np.pi * 3 * frequency * t)
            )
            output[begin:end] += wave * envelope

    peak = float(np.abs(output).max()) if output.size else 0.0
    if peak > 0:
        output = output / peak * 0.85
    fade = int(0.005 * sample_rate)
    if fade > 1 and output.size > 2 * fade:
        output[:fade] *= np.linspace(0.0, 1.0, fade)
        output[-fade:] *= np.linspace(1.0, 0.0, fade)
    return output.astype(np.float32)


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def render_bundle_audio(
    demo_dir: str | Path,
    raw_dir: str | Path,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Render one WAV per gallery window (Task 1 playback only)."""
    import pandas as pd

    demo = Path(demo_dir)
    raw = Path(raw_dir)
    windows = pd.read_parquet(demo / "windows_test.parquet").to_dict("records")
    cache: dict[tuple[str, str], np.ndarray] = {}

    def roll_for(row: dict[str, Any]) -> np.ndarray:
        key = (str(row["piece"]), str(row["perf_name"]))
        if key not in cache:
            cache[key] = np.load(midi_path(raw, key[0], key[1]), mmap_mode="r")
        return cache[key]

    out_dir = demo / "audio"
    written = 0
    for row in windows:
        target = out_dir / f"w{int(row['window_row']):03d}.wav"
        if target.exists() and not overwrite:
            continue
        roll = slice_window(roll_for(row), row["start_frame"], row["end_frame"])
        write_wav(target, render_roll(roll))
        written += 1

    total_bytes = sum(path.stat().st_size for path in out_dir.glob("w*.wav"))
    return {
        "clips": written,
        "windows": len(windows),
        "size_mb": round(total_bytes / (1024 * 1024), 2),
    }
