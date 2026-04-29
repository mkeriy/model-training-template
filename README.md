# ML Model Training Template

A scalable scaffold for ML model training and validation. Clone it, rename the package, and extend by dropping files into the right directory — no central registry to update.

## Quickstart

```bash
# Install dependencies
uv sync

# See all registered components
uv run mltemplate list-components

# Run an experiment
uv run mltemplate train --config configs/experiment_default.yaml

# View results in MLflow
uv run mlflow ui
```

## Project Structure

```
src/mltemplate/
├── core/           # Protocols, registry, results, artifact save/load
├── config/         # Pydantic experiment schema (YAML → validated config)
├── data/           # CsvDataset (DatasetProtocol)
├── models/         # One file per model, auto-discovered
├── trainers/       # One file per trainer, auto-discovered
├── validators/     # One file per validator, auto-discovered
├── scalers/        # One file per scaler, auto-discovered
├── metrics/        # One function per metric, auto-discovered
└── cli/            # Typer CLI entry point
```

## Extending the Template

Every extension point follows the same pattern: **one new file + one decorator = one new capability**. Nothing else changes.

### Add a Model

```python
# src/mltemplate/models/my_model.py
from mltemplate.core.registry import model_registry

@model_registry.register("my_model")
class MyModel:
    def __init__(self, param: float = 1.0) -> None: ...
    def fit(self, X, y): ...
    def predict(self, X): ...
    def get_params(self) -> dict: ...
    def set_params(self, **params): ...
```

Then reference it in a config:

```yaml
training:
  model_key: my_model
  model_params:
    param: 0.5
```

Sklearn-compatible libraries (CatBoost, XGBoost, LightGBM) are thin wrappers — `StandardTrainer` handles them directly. For iterative training (PyTorch, JAX), add a new trainer instead.

### Add a Trainer

```python
# src/mltemplate/trainers/my_trainer.py
from mltemplate.core.registry import trainer_registry
from mltemplate.core.results import TrainResult

@trainer_registry.register("my_trainer")
class MyTrainer:
    def train(self, model, scaler, dataset, config) -> TrainResult: ...
```

### Add a Validator

```python
# src/mltemplate/validators/my_validator.py
from mltemplate.core.registry import validator_registry
from mltemplate.core.results import ValidationResult

@validator_registry.register("my_validator")
class MyValidator:
    def validate(self, model, scaler, dataset, config) -> ValidationResult: ...
```

### Add a Scaler

```python
# src/mltemplate/scalers/my_scaler.py
from mltemplate.core.registry import scaler_registry

@scaler_registry.register("my_scaler")
class MyScaler:
    def fit(self, X): ...
    def transform(self, X): ...
    def fit_transform(self, X): ...
    def inverse_transform(self, X): ...
    def get_params(self) -> dict: ...
```

### Add a Metric

```python
# src/mltemplate/metrics/my_metrics.py
import numpy as np
from mltemplate.core.registry import metric_registry

@metric_registry.register("my_metric")
def my_metric(y_true, y_pred) -> float:
    return float(...)
```

Then use it in any experiment config:

```yaml
validation:
  metrics: [mse, my_metric]
```

## Experiment Config

```yaml
name: my_experiment
description: Optional description

data:
  source: data/my_data.csv
  target_column: target
  feature_columns: all         # or a list: [col1, col2]
  test_size: 0.2
  random_seed: 42
  scaler_key: standard         # standard | minmax | none | <custom>

training:
  model_key: linear            # any registered model
  trainer_key: standard        # any registered trainer
  model_params:
    alpha: 1.0
  loss_fn: null                # reserved for custom trainers (e.g. torch)

validation:
  validator_key: holdout       # holdout | crossval | <custom>
  n_splits: 5                  # used by crossval
  metrics:
    - mse
    - mae
    - r2

output_dir: outputs
```

## CLI Reference

| Command | Description |
|---|---|
| `mltemplate train -c config.yaml` | Train, validate, log to MLflow, save artifacts |
| `mltemplate train -c config.yaml --dry-run` | Validate config only, no training |
| `mltemplate validate-config -c config.yaml` | Check config syntax and types |
| `mltemplate list-components` | Show all registered models/trainers/validators/scalers/metrics |

## Artifacts

Each run saves to `outputs/<experiment_name>/`:

```
outputs/my_experiment/
├── model.joblib        # serialized model
├── scaler.joblib       # serialized fitted scaler
├── scaler_params.json  # human-readable scaler state (mean, scale, etc.)
├── metrics.json        # validation metrics
└── config.yaml         # exact config used for reproducibility
```

Load for inference:

```python
from mltemplate.core.artifacts import load_artifacts
model, scaler = load_artifacts("outputs/my_experiment")
preds = model.predict(scaler.transform(X_new))
```

## MLflow

Runs are tracked locally in `./mlruns` by default.

```bash
uv run mlflow ui    # open http://localhost:5000
```

For a remote server (e.g. accessed via VSCode port forwarding), set in `.env`:

```bash
MLFLOW_TRACKING_URI=http://your-server:5000
```

## Development

```bash
uv sync             # install all dependencies
uv run pytest       # run tests
uv run ruff check src/
uv add <package>    # add a new dependency
```

## Using This Template

When copying this repo for a new project, run these four steps (replace `myproject` with your name):

```bash
# 1. Rename the package directory
mv src/mltemplate src/myproject

# 2. Replace all import references inside the package and tests
find src/ tests/ -name "*.py" -exec sed -i '' 's/mltemplate/myproject/g' {} +

# 3. Update pyproject.toml (name + entry point)
sed -i '' 's/name = "mltemplate"/name = "myproject"/' pyproject.toml
sed -i '' 's|mltemplate = "mltemplate|myproject = "myproject|' pyproject.toml

# 4. Reinstall
uv sync
```

Verify with:

```bash
uv run myproject list-components
uv run pytest
```
