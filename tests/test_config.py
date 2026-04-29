import textwrap
from pathlib import Path

import pytest

from mltemplate.config.schemas import ExperimentConfig


def test_from_yaml(tmp_path: Path) -> None:
    yaml_text = textwrap.dedent("""
        name: test_exp
        data:
          source: data/sample.csv
          target_column: target
          scaler_key: standard
        training:
          model_key: linear
          model_params:
            alpha: 0.5
        validation:
          validator_key: holdout
          metrics: [mse, r2]
    """)
    cfg_file = tmp_path / "exp.yaml"
    cfg_file.write_text(yaml_text)
    exp = ExperimentConfig.from_yaml(cfg_file)
    assert exp.name == "test_exp"
    assert exp.training.model_params["alpha"] == 0.5
    assert exp.data.scaler_key == "standard"
    assert "mse" in exp.validation.metrics


def test_invalid_test_size_raises():
    with pytest.raises(Exception):
        ExperimentConfig.model_validate({
            "name": "bad",
            "data": {"source": "x.csv", "target_column": "y", "test_size": 1.5},
            "training": {"model_key": "linear"},
            "validation": {},
        })
