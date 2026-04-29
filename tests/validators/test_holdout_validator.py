from mltemplate.config.schemas import TrainingConfig, ValidationConfig
from mltemplate.core.registry import model_registry, scaler_registry, trainer_registry, validator_registry


class _FakeDataset:
    def __init__(self, X, y):
        self._X, self._y = X, y

    def features(self):
        return self._X

    def targets(self):
        return self._y

    def __len__(self):
        return len(self._X)


def test_holdout_validator_returns_all_metrics(small_dataset) -> None:
    X, y = small_dataset
    dataset = _FakeDataset(X, y)
    model = model_registry.build("linear")
    scaler = scaler_registry.build("standard")
    trainer = trainer_registry.build("standard")
    trainer.train(model, scaler, dataset, TrainingConfig(model_key="linear"))

    config = ValidationConfig(validator_key="holdout", metrics=["mse", "mae", "r2"])
    validator = validator_registry.build("holdout")
    result = validator.validate(model, scaler, dataset, config)

    assert set(result.metrics.keys()) == {"mse", "mae", "r2"}
    assert result.metrics["r2"] <= 1.0


def test_crossval_validator_returns_averaged_metrics(small_dataset) -> None:
    X, y = small_dataset
    dataset = _FakeDataset(X, y)
    model = model_registry.build("linear")
    scaler = scaler_registry.build("none")

    config = ValidationConfig(validator_key="crossval", n_splits=3, metrics=["mse", "r2"])
    validator = validator_registry.build("crossval")
    result = validator.validate(model, scaler, dataset, config)

    assert set(result.metrics.keys()) == {"mse", "r2"}
    assert result.metrics["mse"] >= 0.0
