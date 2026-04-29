from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold

from mltemplate.config.schemas import ValidationConfig
from mltemplate.core.protocols import DatasetProtocol, ModelProtocol, ScalerProtocol
from mltemplate.core.registry import metric_registry, validator_registry
from mltemplate.core.results import ValidationResult


@validator_registry.register("crossval")
class CrossValValidator:
    """K-fold cross-validation. Re-fits scaler per fold to prevent leakage."""

    def validate(
        self,
        model: ModelProtocol,
        scaler: ScalerProtocol,
        dataset: DatasetProtocol,
        config: ValidationConfig,
    ) -> ValidationResult:
        X, y = dataset.features(), dataset.targets()
        kf = KFold(n_splits=config.n_splits, shuffle=True, random_state=42)
        fold_metrics: dict[str, list[float]] = {name: [] for name in config.metrics}

        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)

            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_val_scaled)

            for name in config.metrics:
                fold_metrics[name].append(metric_registry.build_fn(name)(y_val, preds))

        metrics = {name: float(np.mean(scores)) for name, scores in fold_metrics.items()}
        return ValidationResult(validator_key="crossval", metrics=metrics)
