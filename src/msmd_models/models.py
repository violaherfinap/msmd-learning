"""Importable model definitions for deployment.

The training code lives in ``scripts/baseline_dorfer.py`` (Task 1 + full-fusion
Task 2) and ``notebooks/06_task2_experiments.ipynb`` (basic fusion).  This
module re-exports the shared definitions and adds the missing Task 2 variant so
that a service can build every checkpoint without importing a notebook.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.baseline_dorfer import (  # noqa: F401  (re-exported)
    AudioEncoder,
    CCALayer,
    ConvStack,
    DualEncoder,
    FusionClassifier,
    HardNegativeRankingLoss,
    RankingLoss,
    SheetEncoder,
    Task2Model,
    embed_audio_rows,
    embed_image_rows,
    load_checkpoint,
    preprocess_audio_array,
    preprocess_image_array,
    preprocess_image_batch,
    project_cca,
)

CHANNELS_DEFAULT = (24, 48, 96, 96)
EMBED_DIM_DEFAULT = 32


class BasicFusionClassifier(nn.Module):
    """Concatenation-only fusion: ``[x, y]`` -> MLP -> classes."""

    def __init__(
        self,
        embed_dim: int = EMBED_DIM_DEFAULT,
        hidden_dim: int = 128,
        num_classes: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, sheet_emb: torch.Tensor, audio_emb: torch.Tensor) -> torch.Tensor:
        x = F.normalize(sheet_emb, dim=1)
        y = F.normalize(audio_emb, dim=1)
        return self.net(torch.cat([x, y], dim=1))


class BasicFusionTask2Model(nn.Module):
    """Task 2 model with basic (concatenation) fusion."""

    def __init__(
        self,
        sheet_encoder: nn.Module,
        audio_encoder: nn.Module,
        embed_dim: int = EMBED_DIM_DEFAULT,
        hidden_dim: int = 128,
        num_classes: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.sheet = sheet_encoder
        self.audio = audio_encoder
        self.classifier = BasicFusionClassifier(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward(self, score_image: torch.Tensor, audio_spec: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.sheet(score_image), self.audio(audio_spec))


def _channels(config: dict[str, Any]) -> tuple[int, ...]:
    return tuple(int(value) for value in config.get("channels", CHANNELS_DEFAULT))


def _cca_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    cca = config.get("cca") or {}
    allowed = ("r1", "r2", "rT", "alpha", "eps", "warmup_steps")
    return {key: cca[key] for key in allowed if key in cca}


def build_task1_model(config: dict[str, Any]) -> DualEncoder:
    return DualEncoder(
        embed_dim=int(config.get("embed_dim", EMBED_DIM_DEFAULT)),
        use_cca=bool(config.get("use_cca", True)),
        cca_kwargs=_cca_kwargs(config),
        channels=_channels(config),
        dropout=float(config.get("dropout", 0.0)),
    )


def build_task2_model(config: dict[str, Any]) -> nn.Module:
    embed_dim = int(config.get("embed_dim", EMBED_DIM_DEFAULT))
    channels = _channels(config)
    sheet = SheetEncoder(embed_dim=embed_dim, channels=channels)
    audio = AudioEncoder(embed_dim=embed_dim, channels=channels)
    kwargs = dict(
        embed_dim=embed_dim,
        hidden_dim=int(config.get("hidden_dim", 128)),
        num_classes=int(config.get("num_classes", 4)),
        dropout=float(config.get("dropout", 0.2)),
    )
    if str(config.get("fusion", "full")) == "basic":
        return BasicFusionTask2Model(sheet, audio, **kwargs)
    return Task2Model(sheet, audio, **kwargs)


def load_task1_model(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[DualEncoder, dict[str, Any], dict[str, Any]]:
    payload = load_checkpoint(checkpoint_path, map_location=device)
    config = payload.get("config", {})
    model = build_task1_model(config)
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()
    return model, config, payload


def load_task2_model(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any], dict[str, Any]]:
    payload = load_checkpoint(checkpoint_path, map_location=device)
    config = payload.get("config", {})
    model = build_task2_model(config)
    model.load_state_dict(payload["model_state"])
    if bool(config.get("freeze_encoders", False)):
        for parameter in model.sheet.parameters():
            parameter.requires_grad_(False)
        for parameter in model.audio.parameters():
            parameter.requires_grad_(False)
    model.to(device).eval()
    return model, config, payload


@torch.no_grad()
def embed_sheet(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Encode sheet crops with the fixed CCA (or plain L2) projection."""
    hidden = model.sheet(images)
    if getattr(model, "cca", None) is not None:
        return project_cca(hidden, model.cca.mean1, model.cca.U)
    return F.normalize(hidden, dim=1)


@torch.no_grad()
def embed_audio(model: nn.Module, specs: torch.Tensor) -> torch.Tensor:
    """Encode audio windows with the fixed CCA (or plain L2) projection."""
    hidden = model.audio(specs)
    if getattr(model, "cca", None) is not None:
        return project_cca(hidden, model.cca.mean2, model.cca.V)
    return F.normalize(hidden, dim=1)


def task2_probabilities(
    model: nn.Module,
    score_images: torch.Tensor,
    audio_specs: torch.Tensor,
) -> torch.Tensor:
    """Return class probabilities ``[B, 4]`` in the canonical class order."""
    model.eval()
    with torch.no_grad():
        logits = model(score_images, audio_specs)
        return F.softmax(logits, dim=1)
