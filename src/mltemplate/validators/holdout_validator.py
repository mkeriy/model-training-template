from __future__ import annotations

from sklearn.model_selection import train_test_split

from mltemplate.config.schemas import ValidationConfig
from mltemplate.core.protocols import DatasetProtocol, ModelProtocol, ScalerProtocol
from mltemplate.core.registry import metric_registry, validator_registry
from mltemplate.core.results import ValidationResult


@validator_registry.register("holdout")
class HoldoutValidator:
    """Train/test split validation. Scaler is already fit by the trainer."""

    def validate(
        self,
        model: ModelProtocol,
        scaler: ScalerProtocol,
        dataset: DatasetProtocol,
        config: ValidationConfig,
    ) -> ValidationResult:
        X, y = dataset.features(), dataset.targets()
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        X_test_scaled = scaler.transform(X_test)
        preds = model.predict(X_test_scaled)
        metrics = {
            name: metric_registry.build_fn(name)(y_test, preds)
            for name in config.metrics
        }
        return ValidationResult(validator_key="holdout", metrics=metrics)
