from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    source: str
    target_column: str
    feature_columns: list[str] | Literal["all"] = "all"
    test_size: float = Field(default=0.2, ge=0.0, lt=1.0)
    random_seed: int = 42
    scaler_key: str = "none"


class TrainingConfig(BaseModel):
    model_key: str
    trainer_key: str = "standard"
    model_params: dict[str, Any] = Field(default_factory=dict)
    loss_fn: str | None = None  # reserved for custom trainers (e.g. torch)


class ValidationConfig(BaseModel):
    validator_key: str = "holdout"
    n_splits: int = Field(default=5, gt=1)
    metrics: list[str] = Field(default_factory=lambda: ["mse", "mae", "r2"])


class ExperimentConfig(BaseModel):
    name: str
    description: str = ""
    data: DataConfig
    training: TrainingConfig
    validation: ValidationConfig
    output_dir: Path = Path("outputs")

    @classmethod
    def from_yaml(cls, path: Path) -> ExperimentConfig:
        raw = yaml.safe_load(path.read_text())
        return cls.model_validate(raw)
