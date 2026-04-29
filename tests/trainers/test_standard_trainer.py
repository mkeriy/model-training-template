from mltemplate.config.schemas import TrainingConfig
from mltemplate.core.registry import model_registry, scaler_registry, trainer_registry


class _FakeDataset:
    def __init__(self, X, y):
        self._X, self._y = X, y

    def features(self):
        return self._X

    def targets(self):
        return self._y

    def __len__(self):
        return len(self._X)


def test_standard_trainer_returns_train_result(small_dataset) -> None:
    X, y = small_dataset
    model = model_registry.build("linear")
    scaler = scaler_registry.build("standard")
    trainer = trainer_registry.build("standard")
    config = TrainingConfig(model_key="linear")
    dataset = _FakeDataset(X, y)
    result = trainer.train(model, scaler, dataset, config)
    assert result.loss >= 0.0
    assert result.model_key == "linear"
