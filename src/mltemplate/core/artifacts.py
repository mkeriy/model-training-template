from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib

from mltemplate.core.protocols import ModelProtocol, ScalerProtocol
from mltemplate.core.results import ValidationResult


def save_artifacts(
    model: ModelProtocol,
    scaler: ScalerProtocol,
    val_result: ValidationResult,
    config_path: Path,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "model.joblib")
    joblib.dump(scaler, output_dir / "scaler.joblib")
    (output_dir / "scaler_params.json").write_text(
        json.dumps(scaler.get_params(), indent=2)
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(val_result.metrics, indent=2)
    )
    shutil.copy(config_path, output_dir / "config.yaml")


def load_artifacts(output_dir: Path) -> tuple[ModelProtocol, ScalerProtocol]:
    model = joblib.load(output_dir / "model.joblib")
    scaler = joblib.load(output_dir / "scaler.joblib")
    return model, scaler
