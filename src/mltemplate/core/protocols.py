from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from numpy.typing import NDArray

from mltemplate.config.schemas import TrainingConfig, ValidationConfig
from mltemplate.core.results import TrainResult, ValidationResult


@runtime_checkable
class ModelProtocol(Protocol):
    def fit(self, X: NDArray, y: NDArray) -> ModelProtocol: ...
    def predict(self, X: NDArray) -> NDArray: ...
    def get_params(self) -> dict[str, Any]: ...
    def set_params(self, **params: Any) -> ModelProtocol: ...


@runtime_checkable
class ScalerProtocol(Protocol):
    def fit(self, X: NDArray) -> ScalerProtocol: ...
    def transform(self, X: NDArray) -> NDArray: ...
    def fit_transform(self, X: NDArray) -> NDArray: ...
    def inverse_transform(self, X: NDArray) -> NDArray: ...
    def get_params(self) -> dict[str, Any]: ...


@runtime_checkable
class DatasetProtocol(Protocol):
    def load(self) -> DatasetProtocol: ...
    def features(self) -> NDArray: ...
    def targets(self) -> NDArray: ...
    def __len__(self) -> int: ...


@runtime_checkable
class TrainerProtocol(Protocol):
    def train(
        self,
        model: ModelProtocol,
        scaler: ScalerProtocol,
        dataset: DatasetProtocol,
        config: TrainingConfig,
    ) -> TrainResult: ...


@runtime_checkable
class ValidatorProtocol(Protocol):
    def validate(
        self,
        model: ModelProtocol,
        scaler: ScalerProtocol,
        dataset: DatasetProtocol,
        config: ValidationConfig,
    ) -> ValidationResult: ...


# A metric function: (y_true, y_pred) -> float
MetricFn = Any
