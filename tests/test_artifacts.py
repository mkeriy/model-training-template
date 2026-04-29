import textwrap
from pathlib import Path

import numpy as np

from mltemplate.core.artifacts import load_artifacts, save_artifacts
from mltemplate.core.registry import model_registry, scaler_registry
from mltemplate.core.results import ValidationResult
from mltemplate.config.schemas import ExperimentConfig


def _make_config(tmp_path: Path) -> tuple[ExperimentConfig, Path]:
    yaml_text = textwrap.dedent("""
        name: artifact_test
        data:
          source: data/sample.csv
          target_column: target
          scaler_key: standard
        training:
          model_key: linear
        validation:
          validator_key: holdout
          metrics: [mse]
    """)
    cfg_file = tmp_path / "exp.yaml"
    cfg_file.write_text(yaml_text)
    return ExperimentConfig.from_yaml(cfg_file), cfg_file


def test_save_and_load_round_trip(tmp_path: Path, small_dataset) -> None:
    X, y = small_dataset
    model = model_registry.build("linear", alpha=1.0)
    scaler = scaler_registry.build("standard")
    X_scaled = scaler.fit_transform(X)
    model.fit(X_scaled, y)

    val_result = ValidationResult(validator_key="holdout", metrics={"mse": 0.01})
    exp, cfg_path = _make_config(tmp_path)
    output_dir = tmp_path / "outputs"

    save_artifacts(model, scaler, val_result, cfg_path, output_dir)

    assert (output_dir / "model.joblib").exists()
    assert (output_dir / "scaler.joblib").exists()
    assert (output_dir / "scaler_params.json").exists()
    assert (output_dir / "metrics.json").exists()
    assert (output_dir / "config.yaml").exists()

    loaded_model, loaded_scaler = load_artifacts(output_dir)
    preds_before = model.predict(scaler.transform(X))
    preds_after = loaded_model.predict(loaded_scaler.transform(X))
    np.testing.assert_allclose(preds_before, preds_after)
