"""Helpers for full-dataset training on Kaggle.

Two responsibilities:

1. Portable path/device resolution (repo root, processed data, CUDA).
2. Memory-bounded (chunked) evaluation for Task 1. The original notebook
   computes a full ``N_windows x N_noteheads`` similarity matrix, which is not
   feasible at full-dataset scale. Everything here streams in blocks so peak
   memory stays bounded regardless of dataset size.

The chunked evaluator reproduces the metrics defined in
``notebooks/05_task1_experiments.ipynb`` (paired snippet retrieval, extended
retrieval, system localization, identification, per-piece, chance).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Path / device helpers
# ---------------------------------------------------------------------------


def resolve_root(start: str | Path | None = None) -> Path:
    """Locate the repository root in local and Kaggle environments."""
    env = os.environ.get("MSMD_ROOT")
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    candidates.extend(
        [
            Path("/kaggle/input/msmd-code"),
            Path("/kaggle/input/msmd-learning"),
            Path("/kaggle/working/msmd-learning"),
        ]
    )
    if start is not None:
        candidates.append(Path(start))
    candidates.append(Path.cwd())
    probe = Path.cwd()
    candidates.extend([probe, *probe.parents])

    seen: set[str] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        if (resolved / "scripts" / "baseline_dorfer.py").exists():
            return resolved
    raise RuntimeError(
        "Could not locate the repository root. Set MSMD_ROOT to the folder "
        "containing scripts/baseline_dorfer.py."
    )


def resolve_data_dir(root: str | Path, require: Sequence[str] = ()) -> Path:
    """Locate the processed artifact directory."""
    root = Path(root)
    env = os.environ.get("MSMD_DATA")
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    candidates.extend(
        [
            Path("/kaggle/input/msmd-proc-full/processed"),
            Path("/kaggle/input/msmd-proc-full"),
            root / "data" / "processed_full",
            root / "data" / "processed",
        ]
    )
    input_root = Path("/kaggle/input")
    if input_root.is_dir():
        for pattern in (
            "datasets/*/*/processed",
            "datasets/*/*/*/processed",
            "*/processed",
            "*/*/processed",
        ):
            candidates.extend(sorted(input_root.glob(pattern)))
    for candidate in candidates:
        if candidate.is_dir() and all((candidate / name).exists() for name in require):
            return candidate
    existing = [str(c) for c in candidates if c.is_dir()]
    raise RuntimeError(
        "Processed data directory not found. Set MSMD_DATA. Tried: "
        + ", ".join(existing)
    )


def require_cuda() -> Any:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "This notebook is configured for GPU full-dataset training but "
            "CUDA is not available. Select a GPU accelerator in Kaggle."
        )
    return torch.device("cuda")


# ---------------------------------------------------------------------------
# Resume helpers
# ---------------------------------------------------------------------------


def save_state(path: str | Path, payload: dict[str, Any]) -> None:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_state(path: str | Path) -> dict[str, Any] | None:
    import torch

    path = Path(path)
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


# ---------------------------------------------------------------------------
# Chunked retrieval primitives
# ---------------------------------------------------------------------------


def _auto_block(n_candidates: int, target_elements: int = 20_000_000) -> int:
    return int(max(1, min(1024, target_elements // max(n_candidates, 1))))


def chunked_rank_single(
    z_query: Any,
    z_candidates: Any,
    targets: Sequence[int] | np.ndarray,
    device: Any,
    block: int | None = None,
) -> np.ndarray:
    """Rank of one correct candidate per query, streamed in query blocks."""
    import torch

    n_query = len(z_query)
    targets = np.asarray(targets, dtype=np.int64)
    block = block or _auto_block(len(z_candidates))
    z_cand = z_candidates.to(device)
    ranks = np.empty(n_query, dtype=np.int64)
    for start in range(0, n_query, block):
        end = min(start + block, n_query)
        query = z_query[start:end].to(device)
        sims = query @ z_cand.T
        target = torch.as_tensor(targets[start:end], device=device)
        correct = sims.gather(1, target[:, None])
        ranks[start:end] = (sims > correct).sum(dim=1).cpu().numpy() + 1
    return ranks


def chunked_rank_multi(
    z_query: Any,
    z_candidates: Any,
    target_groups: Sequence[Sequence[int]],
    device: Any,
    block: int | None = None,
) -> np.ndarray:
    """Rank of the best correct target when a query has several valid targets."""
    import torch

    n_query = len(z_query)
    block = block or _auto_block(len(z_candidates), 10_000_000)
    z_cand = z_candidates.to(device)
    ranks = np.empty(n_query, dtype=np.int64)
    for start in range(0, n_query, block):
        end = min(start + block, n_query)
        sims = (z_query[start:end].to(device) @ z_cand.T).cpu().numpy()
        for local, global_index in enumerate(range(start, end)):
            targets = np.asarray(target_groups[global_index], dtype=np.int64)
            if targets.size == 0:
                ranks[global_index] = len(z_candidates) + 1
                continue
            correct = sims[local, targets].max()
            ranks[global_index] = int((sims[local] > correct).sum()) + 1
    return ranks


def chunked_topk(
    z_query: Any,
    z_candidates: Any,
    k: int,
    device: Any,
    block: int | None = None,
) -> np.ndarray:
    """Top-k candidate indices per query, streamed in query blocks."""
    import torch

    n_query = len(z_query)
    block = block or _auto_block(len(z_candidates), 10_000_000)
    z_cand = z_candidates.to(device)
    out = np.empty((n_query, k), dtype=np.int64)
    for start in range(0, n_query, block):
        end = min(start + block, n_query)
        sims = z_query[start:end].to(device) @ z_cand.T
        _, indices = torch.topk(sims, k=min(k, sims.shape[1]), dim=1)
        out[start:end] = indices.cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------


def _embed_task1(model: Any, data_dir: Path, noteheads: pd.DataFrame, windows: pd.DataFrame, config: dict, device: Any):
    import torch
    import torch.nn.functional as F

    from scripts.baseline_dorfer import embed_audio_rows, embed_image_rows, project_cca

    batch_size = int(config.get("eval_batch_size", 256))
    sheet_hidden = embed_image_rows(
        model.sheet,
        data_dir / "score_crops_test.npy",
        noteheads["crop_row"].to_numpy(),
        batch_size=batch_size,
        device=device,
    )
    audio_hidden = embed_audio_rows(
        model.audio,
        data_dir / "audio_windows_test.npy",
        windows["window_row"].to_numpy(),
        batch_size=batch_size,
        device=device,
    )
    if getattr(model, "cca", None) is not None:
        z_sheet = project_cca(
            sheet_hidden.to(device),
            model.cca.mean1.detach(),
            model.cca.U.detach(),
        ).cpu()
        z_audio = project_cca(
            audio_hidden.to(device),
            model.cca.mean2.detach(),
            model.cca.V.detach(),
        ).cpu()
    else:
        z_sheet = F.normalize(sheet_hidden, dim=1)
        z_audio = F.normalize(audio_hidden, dim=1)
    return z_sheet, z_audio


def evaluate_val_mrr(
    model: Any,
    data_dir: str | Path,
    frames_val: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    config: dict,
    device: Any,
    max_queries: int = 0,
) -> dict[str, Any]:
    """Chunked validation MRR (mirrors the notebook but memory-bounded)."""
    import torch
    import torch.nn.functional as F

    from scripts.baseline_dorfer import (
        build_positive_pairs,
        embed_audio_rows,
        embed_image_rows,
        one_window_per_notehead,
        project_cca,
    )

    data_dir = Path(data_dir)
    noteheads, windows, pairs = frames_val
    noteheads = noteheads.sort_values("crop_row").reset_index(drop=True)
    windows = windows.sort_values("window_row").reset_index(drop=True)
    positives = one_window_per_notehead(build_positive_pairs(pairs, noteheads, windows))
    if max_queries and len(positives) > max_queries:
        positives = positives.sample(n=max_queries, random_state=int(config.get("seed", 42))).reset_index(drop=True)

    notehead_to_index = {
        nid: i for i, nid in enumerate(noteheads["notehead_id"].tolist())
    }
    targets = positives["notehead_id"].map(notehead_to_index).to_numpy().astype(np.int64)
    window_rows = positives["window_row_eval"].to_numpy()

    notehead_rows = noteheads["crop_row"].to_numpy()
    window_all_rows = windows["window_row"].to_numpy()

    batch_size = int(config.get("eval_batch_size", 256))
    sheet_hidden = embed_image_rows(
        model.sheet,
        data_dir / "score_crops_val.npy",
        notehead_rows,
        batch_size=batch_size,
        device=device,
    )
    audio_hidden = embed_audio_rows(
        model.audio,
        data_dir / "audio_windows_val.npy",
        window_all_rows,
        batch_size=batch_size,
        device=device,
    )
    if getattr(model, "cca", None) is not None:
        z_sheet = project_cca(
            sheet_hidden.to(device), model.cca.mean1.detach(), model.cca.U.detach()
        ).cpu()
        z_audio = project_cca(
            audio_hidden.to(device), model.cca.mean2.detach(), model.cca.V.detach()
        ).cpu()
    else:
        z_sheet = F.normalize(sheet_hidden, dim=1)
        z_audio = F.normalize(audio_hidden, dim=1)

    ranks_a2s = chunked_rank_single(z_audio[window_rows], z_sheet, targets, device)
    if len(targets) == len(z_sheet):
        inverse = np.empty(len(z_sheet), dtype=np.int64)
        inverse[targets] = np.arange(len(targets))
        ranks_s2a = chunked_rank_single(z_sheet, z_audio[window_rows], inverse, device)
    else:
        # Subsample mode: query only the sampled noteheads.
        ranks_s2a = chunked_rank_single(
            z_sheet[targets], z_audio[window_rows], np.arange(len(targets)), device
        )

    mrr_a2s = float((1.0 / ranks_a2s).mean())
    mrr_s2a = float((1.0 / ranks_s2a).mean())
    return {
        "mrr_a2s": mrr_a2s,
        "mrr_s2a": mrr_s2a,
        "mrr_mean": 0.5 * (mrr_a2s + mrr_s2a),
        "n": int(len(targets)),
    }


def _vote_rank(labels_per_candidate, true_label, label_to_id, num_labels) -> int:
    votes = np.zeros(num_labels, dtype=np.int64)
    for label in labels_per_candidate:
        votes[label_to_id[label]] += 1
    true_id = label_to_id[true_label]
    order = np.argsort(-votes, kind="stable")
    return int(np.flatnonzero(order == true_id)[0]) + 1


# ---------------------------------------------------------------------------
# Task 1 evaluation
# ---------------------------------------------------------------------------


def evaluate_task1(
    model: Any,
    data_dir: str | Path,
    frames_test: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    config: dict,
    device: Any,
    block: int = 256,
    top_k: int = 25,
) -> dict[str, Any]:
    import torch

    from scripts.baseline_dorfer import (
        build_positive_pairs,
        hit_rate_at_k,
        one_window_per_notehead,
        retrieval_metrics,
    )

    data_dir = Path(data_dir)
    noteheads, windows, pairs = frames_test
    noteheads = noteheads.sort_values("crop_row").reset_index(drop=True)
    windows = windows.sort_values("window_row").reset_index(drop=True)
    if not np.array_equal(noteheads["crop_row"].to_numpy(), np.arange(len(noteheads))):
        raise ValueError("notehead crop_row is not contiguous")
    if not np.array_equal(windows["window_row"].to_numpy(), np.arange(len(windows))):
        raise ValueError("window window_row is not contiguous")

    notehead_ids = noteheads["notehead_id"].tolist()
    notehead_to_index = {nid: i for i, nid in enumerate(notehead_ids)}
    z_sheet, z_audio = _embed_task1(model, data_dir, noteheads, windows, config, device)

    n_windows = len(windows)
    n_noteheads = len(noteheads)
    window_targets = windows["notehead_id"].map(notehead_to_index).to_numpy()
    if np.isnan(window_targets).any():
        raise ValueError("window references unknown notehead")
    window_targets = window_targets.astype(np.int64)

    windows_of_notehead: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(n_noteheads)]
    order = np.argsort(window_targets, kind="stable")
    sorted_targets = window_targets[order]
    boundaries = np.searchsorted(sorted_targets, np.arange(n_noteheads + 1))
    for index in range(n_noteheads):
        windows_of_notehead[index] = order[boundaries[index]:boundaries[index + 1]]

    # Paired snippet view.
    paired = one_window_per_notehead(build_positive_pairs(pairs, noteheads, windows))
    paired_window_rows = paired["window_row_eval"].to_numpy()
    paired_targets = paired["notehead_id"].map(notehead_to_index).to_numpy().astype(np.int64)

    # System metadata.
    systems = pd.read_parquet(data_dir / "systems_test.parquet")
    system_ids = systems["system_id"].tolist()
    system_to_col = {sid: i for i, sid in enumerate(system_ids)}
    n_systems = len(system_ids)
    nh_systems = pd.read_parquet(data_dir / "notehead_systems_test.parquet")
    notehead_system = nh_systems.set_index("notehead_id")["system_id"]
    mapped_system = noteheads["notehead_id"].map(notehead_system)
    notehead_system_valid = mapped_system.notna().to_numpy()
    # Unassigned noteheads are routed to a dummy system column and ignored.
    notehead_system_col = np.where(
        notehead_system_valid,
        mapped_system.map(system_to_col).fillna(-1).to_numpy(),
        n_systems,
    ).astype(np.int64)

    page_to_system_cols = {
        page_id: np.asarray([system_to_col[s] for s in group])
        for page_id, group in systems.groupby("page_id")["system_id"].apply(list).items()
    }
    notehead_to_system_id = nh_systems.set_index("notehead_id")["system_id"].to_dict()
    window_true_system_col = (
        windows["notehead_id"].map(notehead_to_system_id).map(system_to_col)
    ).to_numpy()
    window_system_valid = ~pd.isna(window_true_system_col)
    window_true_system_col = np.where(
        window_system_valid, window_true_system_col, -1
    ).astype(np.int64)
    window_pages = windows["page_id"].to_numpy()

    # Five-candidate metadata per window row.
    pairs_system = pd.read_parquet(data_dir / "pairs_system_test.parquet")
    five_candidates: dict[int, tuple[np.ndarray, int]] = {}
    for _, group in pairs_system.groupby("query_id", sort=False):
        row = int(group["window_row"].iloc[0])
        cols = group["candidate_system_id"].map(system_to_col).to_numpy()
        positive_id = group.loc[group["label"] == 1, "candidate_system_id"].iloc[0]
        five_candidates[row] = (cols, int(system_to_col[positive_id]))

    # Pass A: extended a2s, system localization, identification a2s.
    ranks_extended_a2s = np.empty(n_windows, dtype=np.int64)
    ranks_system_full = np.empty(n_windows, dtype=np.int64)
    ranks_system_page = np.empty(n_windows, dtype=np.int64)
    ranks_system_five = np.full(n_windows, -1, dtype=np.int64)
    top_a2s = np.empty((n_windows, min(top_k, n_noteheads)), dtype=np.int64)

    z_sheet_dev = z_sheet.to(device)
    system_col_tensor = torch.as_tensor(notehead_system_col.copy(), device=device)
    n_system_cols = n_systems + 1  # +1 dummy column for unassigned noteheads
    for start in range(0, n_windows, block):
        end = min(start + block, n_windows)
        sims = z_audio[start:end].to(device) @ z_sheet_dev.T
        rows = end - start
        # extended a2s (single target)
        target = torch.as_tensor(window_targets[start:end], device=device)
        correct = sims.gather(1, target[:, None])
        ranks_extended_a2s[start:end] = (sims > correct).sum(dim=1).cpu().numpy() + 1
        # system scores = max over noteheads per system
        sys_scores = torch.full((rows, n_system_cols), float("-inf"), device=device)
        index = system_col_tensor.unsqueeze(0).expand(rows, -1)
        sys_scores = torch.scatter_reduce(
            sys_scores, 1, index, sims, reduce="amax", include_self=True
        )
        sys_scores_cpu = sys_scores.cpu().numpy()[:, :n_systems]
        # top-k noteheads for identification
        k = min(top_k, sims.shape[1])
        _, top_idx = torch.topk(sims, k=k, dim=1)
        top_a2s[start:end, :k] = top_idx.cpu().numpy()
        if k < top_a2s.shape[1]:
            top_a2s[start:end, k:] = top_idx[:, :1].cpu().numpy()
        for local, global_index in enumerate(range(start, end)):
            true_col = int(window_true_system_col[global_index])
            if true_col < 0:
                ranks_system_full[global_index] = 0
                ranks_system_page[global_index] = 0
                continue
            scores_row = sys_scores_cpu[local]
            ranks_system_full[global_index] = int((scores_row > scores_row[true_col]).sum()) + 1
            page_cols = page_to_system_cols[window_pages[global_index]]
            page_scores = scores_row[page_cols]
            ranks_system_page[global_index] = int((page_scores > scores_row[true_col]).sum()) + 1
            five = five_candidates.get(global_index)
            if five is not None:
                cols, pos_col = five
                five_scores = scores_row[cols]
                ranks_system_five[global_index] = int(
                    (five_scores > scores_row[pos_col]).sum()
                ) + 1

    # Pass B: paired snippet a2s and random-paired baseline.
    ranks_paired_a2s = chunked_rank_single(
        z_audio[paired_window_rows], z_sheet, paired_targets, device
    )
    rng = np.random.default_rng(int(config.get("seed", 42)))
    shuffled = rng.permutation(len(paired))
    ranks_random = chunked_rank_single(
        z_audio[paired_window_rows[shuffled]], z_sheet, paired_targets, device
    )

    # Pass C: extended s2a (multi-target) and identification s2a.
    ranks_extended_s2a = chunked_rank_multi(
        z_sheet, z_audio, windows_of_notehead, device
    )
    top_s2a = chunked_topk(z_sheet, z_audio, min(top_k, n_windows), device)

    # Paired s2a: sheet -> paired audio windows only (matches the notebook).
    if len(paired) != n_noteheads:
        raise ValueError(
            f"Paired retrieval expects one window per notehead "
            f"({len(paired)} paired vs {n_noteheads} noteheads)."
        )
    inverse_paired = np.empty(n_noteheads, dtype=np.int64)
    inverse_paired[paired_targets] = np.arange(len(paired))
    ranks_paired_s2a = chunked_rank_single(
        z_sheet, z_audio[paired_window_rows], inverse_paired, device
    )

    # Identification via top-k votes.
    notehead_piece = noteheads["piece"].to_numpy()
    notehead_page = noteheads["page_id"].to_numpy()
    window_piece = windows["piece"].to_numpy()
    window_page = windows["page_id"].to_numpy()
    piece_names = sorted(set(window_piece))
    piece_to_id = {name: i for i, name in enumerate(piece_names)}
    page_names = sorted(set(window_page))
    page_to_id = {name: i for i, name in enumerate(page_names)}

    ranks_piece_a2s, ranks_page_a2s = [], []
    for index in range(n_windows):
        candidate_ids = top_a2s[index]
        ranks_piece_a2s.append(
            _vote_rank(notehead_piece[candidate_ids], window_piece[index], piece_to_id, len(piece_names))
        )
        ranks_page_a2s.append(
            _vote_rank(notehead_page[candidate_ids], window_page[index], page_to_id, len(page_names))
        )
    ranks_piece_s2a, ranks_page_s2a = [], []
    for index in range(n_noteheads):
        candidate_ids = top_s2a[index]
        ranks_piece_s2a.append(
            _vote_rank(window_piece[candidate_ids], notehead_piece[index], piece_to_id, len(piece_names))
        )
        ranks_page_s2a.append(
            _vote_rank(window_page[candidate_ids], notehead_page[index], page_to_id, len(page_names))
        )

    snippet_metrics = {
        "paired_2018_audio_to_sheet": retrieval_metrics(ranks_paired_a2s),
        "paired_2018_sheet_to_audio": retrieval_metrics(ranks_paired_s2a),
        "extended_audio_to_sheet": retrieval_metrics(ranks_extended_a2s),
        "extended_sheet_to_audio": retrieval_metrics(ranks_extended_s2a),
        "random_paired_audio_to_sheet": retrieval_metrics(ranks_random),
    }
    window_system_valid = np.asarray(window_system_valid, dtype=bool)
    five_mask = (ranks_system_five > 0) & window_system_valid
    system_metrics = {
        "page_conditioned": retrieval_metrics(ranks_system_page[window_system_valid]),
        "full_collection": retrieval_metrics(ranks_system_full[window_system_valid]),
        "five_candidate": retrieval_metrics(ranks_system_five[five_mask]),
    }
    identification_metrics = {
        "piece_audio_to_sheet_top25": hit_rate_at_k(ranks_piece_a2s),
        "piece_sheet_to_audio_top25": hit_rate_at_k(ranks_piece_s2a),
        "page_audio_to_sheet_top25": hit_rate_at_k(ranks_page_a2s),
        "page_sheet_to_audio_top25": hit_rate_at_k(ranks_page_s2a),
    }

    per_piece = {}
    for piece_name in piece_names:
        result = {}
        paired_mask = paired["piece"].to_numpy() == piece_name
        if paired_mask.any():
            result["snippet_paired_a2s"] = retrieval_metrics(ranks_paired_a2s[paired_mask])
            result["snippet_paired_s2a"] = retrieval_metrics(ranks_paired_s2a[paired_mask])
        window_mask = (window_piece == piece_name) & window_system_valid
        notehead_mask = notehead_piece == piece_name
        if window_mask.any():
            result["system_full"] = retrieval_metrics(ranks_system_full[window_mask])
            result["system_page"] = retrieval_metrics(ranks_system_page[window_mask])
            result["identification_page_a2s"] = hit_rate_at_k(
                np.asarray(ranks_page_a2s)[window_mask]
            )
        if notehead_mask.any():
            result["identification_page_s2a"] = hit_rate_at_k(
                np.asarray(ranks_page_s2a)[notehead_mask]
            )
        five_piece_mask = np.zeros(n_windows, dtype=bool)
        for row in np.flatnonzero(five_mask):
            if windows["piece"].iloc[row] == piece_name:
                five_piece_mask[row] = True
        if five_piece_mask.any():
            result["system_five_candidate"] = retrieval_metrics(
                ranks_system_five[five_piece_mask]
            )
        per_piece[piece_name] = result

    chance = {
        "snippet_paired_a2s_r1": 1.0 / max(n_noteheads, 1),
        "system_full_r1": 1.0 / max(len(system_ids), 1),
        "system_five_candidate_r1": 1.0 / 5.0,
        "system_page_conditioned_r1": float(
            np.mean([1.0 / max(len(page_to_system_cols[p]), 1) for p in window_pages])
        ),
        "identification_piece_top25": 1.0 / max(len(piece_names), 1),
        "identification_page_top25": 1.0 / max(len(page_names), 1),
    }

    primary = {
        "snippet_paired_a2s_r1": snippet_metrics["paired_2018_audio_to_sheet"]["R@1"],
        "snippet_paired_a2s_mrr": snippet_metrics["paired_2018_audio_to_sheet"]["MRR"],
        "system_five_candidate_r1": system_metrics["five_candidate"]["R@1"]
        if system_metrics["five_candidate"].get("n_queries")
        else float("nan"),
        "system_full_mrr": system_metrics["full_collection"]["MRR"],
    }

    return {
        "n_noteheads": int(n_noteheads),
        "n_windows": int(n_windows),
        "snippet_retrieval": snippet_metrics,
        "system_localization": system_metrics,
        "identification": identification_metrics,
        "per_piece": per_piece,
        "chance": chance,
        "primary": primary,
    }
