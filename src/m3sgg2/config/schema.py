"""Single clean dataclass + YAML configuration system for M3SGG2."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal, Optional
import yaml


@dataclass
class DataConfig:
    dataset: Literal["action_genome", "pvsg", "easg"] = "action_genome"
    data_root: str = "/mnt/f/DATA/VIDEO/action_genome"
    annotation_format: Literal["coco", "ag_pkl"] = "coco"
    subset: Literal["full", "ag200"] = "full"
    num_workers: int = 4
    filter_small_boxes: bool = True


@dataclass
class ModelConfig:
    name: str = "rtaformer"
    family: Literal["one_stage", "two_stage"] = "one_stage"
    backbone: str = "vit_base_patch14_dinov2"
    stage: Literal["spatial", "temporal", "joint"] = "temporal"
    mode: Literal["predcls", "sgcls", "sgdet"] = "sgdet"
    hidden_dim: int = 256
    num_queries: int = 100
    dec_layers_hopd: int = 6
    dec_layers_interaction: int = 6
    num_ref_frames: int = 4
    pretrained: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DebiasingConfig:
    method: Literal["none", "impartail", "logit_adjust"] = "none"
    impartail_min_ratio: float = 0.1
    impartail_max_ratio: float = 1.0
    impartail_warmup_epochs: int = 1


@dataclass
class TrainConfig:
    epochs: int = 15
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 1e-4
    lr_drop: tuple[int, ...] = (7,)
    grad_clip_norm: float = 5.0
    seed: int = 42
    device: str = "auto"
    amp: bool = True
    output_dir: str = "outputs/default"


@dataclass
class ExperimentConfig:
    name: str = "rtaformer_vit_b14_ag"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    debiasing: DebiasingConfig = field(default_factory=DebiasingConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        train_raw = dict(raw.get("train", {}))
        if "lr_drop" in train_raw and isinstance(train_raw["lr_drop"], list):
            train_raw["lr_drop"] = tuple(train_raw["lr_drop"])
        return cls(
            name=raw.get("name", cls.name),
            data=DataConfig(**raw.get("data", {})),
            model=ModelConfig(**raw.get("model", {})),
            debiasing=DebiasingConfig(**raw.get("debiasing", {})),
            train=TrainConfig(**train_raw),
        )
