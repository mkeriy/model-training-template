from __future__ import annotations

from typing import Any

from numpy.typing import NDArray
from sklearn.preprocessing import MinMaxScaler as SklearnMinMaxScaler

from mltemplate.core.registry import scaler_registry


@scaler_registry.register("minmax")
class MinMaxScaler:
    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        self._scaler = SklearnMinMaxScaler(feature_range=feature_range)

    def fit(self, X: NDArray) -> MinMaxScaler:
        self._scaler.fit(X)
        return self

    def transform(self, X: NDArray) -> NDArray:
        return self._scaler.transform(X)  # type: ignore[return-value]

    def fit_transform(self, X: NDArray) -> NDArray:
        return self._scaler.fit_transform(X)  # type: ignore[return-value]

    def inverse_transform(self, X: NDArray) -> NDArray:
        return self._scaler.inverse_transform(X)  # type: ignore[return-value]

    def get_params(self) -> dict[str, Any]:
        if self._scaler.data_min_ is None:
            return {}
        return {
            "data_min_": self._scaler.data_min_.tolist(),
            "data_max_": self._scaler.data_max_.tolist(),
            "scale_": self._scaler.scale_.tolist(),
        }
