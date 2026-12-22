"""Experiment configuration. Defaults reproduce the settings used in the paper."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

# Number of frames summarized by one feature vector (a "snippet").
SNIPPET_FRAMES = 16


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(_Strict):
    """How ``data/<dataset>`` is read and split."""

    # auto: annotations.toml if present, else the legacy gt_full.json layout.
    format: Literal["auto", "toml", "legacy"] = "auto"
    # The settings below apply to the toml format only. ub-MOJI has no official
    # split, so whole participants are held out (the split of rmuraix/tal-next).
    # Split files in the dataset directory take precedence.
    test_participants: list[int] = [8, 13, 15, 17]
    exclude_participants: list[int] = []
    # Keep only videos whose labels are all <= this id (45: the 46 basic kana).
    max_label_id: int | None = None


class EncoderConfig(_Strict):
    """Point-supervised contrastive learning of the VideoMAE v2 encoder."""

    model: str = "vit_base_patch16_224"
    batch_size: int = 8
    epochs: int = 30
    lr_model: float = 1e-4
    lr_proj: float = 1e-4
    temperature: float = 0.1
    bank_size: int = 65536
    num_negatives: int = 4096
    save_interval: int = 10
    num_workers: int = 8
    seed: int = 42


class HRProConfig(_Strict):
    """HR-Pro: stage 1 (snippet level) and stage 2 (instance level)."""

    seed: int = 0
    num_workers: int = 4
    tiou_thresholds: list[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

    # stage 1
    num_iters: int = 5000
    test_iter: int = 50
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 5e-4
    dropout: float = 0.7
    r_act: int = 8
    lambdas: list[float] = [0, 0.5, 1, 1]
    rab_layers: int = 2
    rab_dropout: float = 0.3
    rab_heads: int = 8
    rab_feedforward: int = 128

    # stage 2
    max_epochs: int = 20
    test_epoch: int = 1
    batch_size2: int = 10
    lr2: float = 5e-5
    weight_loss_score: float = 1.0
    weight_loss_reg: float = 1.0
    max_proposal: int = 1000

    # post processing
    scale: int = 2
    class_thresh: float = 0.5
    act_thresh_cas: list[float] = Field(
        default_factory=lambda: [round(0.025 * i, 3) for i in range(10)]
    )
    act_thresh_agnostic: list[float] = Field(
        default_factory=lambda: [round(0.5 + 0.025 * i, 3) for i in range(9)]
    )
    outer_ratio: float = 0.25
    gamma: float = 0.0


class Config(_Strict):
    data: DataConfig = DataConfig()
    encoder: EncoderConfig = EncoderConfig()
    hrpro: HRProConfig = HRProConfig()


def load_config(path: Path | None = None, overrides: list[str] | None = None) -> Config:
    """Build a config from an optional YAML file and ``section.key=value`` overrides."""
    raw: dict = {}
    if path is not None:
        raw = yaml.safe_load(path.read_text()) or {}
    for item in overrides or []:
        key, sep, value = item.partition("=")
        section, dot, name = key.partition(".")
        if not (sep and dot):
            raise ValueError(f"--set expects section.key=value, got {item!r}")
        if raw.get(section) is None:
            raw[section] = {}
        raw[section][name] = yaml.safe_load(value)
    return Config.model_validate(raw)
