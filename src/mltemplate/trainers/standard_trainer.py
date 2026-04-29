"""
Standard sklearn-compatible training loop.
For iterative training (PyTorch, etc.) add a new trainer in this directory.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from mltemplate.config.schemas import TrainingConfig
from mltemplate.core.protocols import DatasetProtocol, ModelProtocol, ScalerProtocol
from mltemplate.core.registry import trainer_registry
from mltemplate.core.results import TrainResult


@trainer_registry.register("standard")
class StandardTrainer:
    """Fits scaler on train split only, then fits model. Sklearn-compatible."""

    def train(
        self,
        model: ModelProtocol,
        scaler: ScalerProtocol,
        dataset: DatasetProtocol,
        config: TrainingConfig,
    ) -> TrainResult:
        X, y = dataset.features(), dataset.targets()
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        X_train_scaled = scaler.fit_transform(X_train)
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_train_scaled)
        loss = float(np.mean((preds - y_train) ** 2))
        return TrainResult(
            model_key=config.model_key,
            trainer_key=config.trainer_key,
            loss=loss,
        )
