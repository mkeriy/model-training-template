from __future__ import annotations

from typing import Any

from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler as SklearnStandardScaler

from mltemplate.core.registry import scaler_registry


@scaler_registry.register("standard")
class StandardScaler:
    def __init__(self) -> None:
        self._scaler = SklearnStandardScaler()

    def fit(self, X: NDArray) -> StandardScaler:
        self._scaler.fit(X)
        return self

    def transform(self, X: NDArray) -> NDArray:
        return self._scaler.transform(X)  # type: ignore[return-value]

    def fit_transform(self, X: NDArray) -> NDArray:
        return self._scaler.fit_transform(X)  # type: ignore[return-value]

    def inverse_transform(self, X: NDArray) -> NDArray:
        return self._scaler.inverse_transform(X)  # type: ignore[return-value]

    def get_params(self) -> dict[str, Any]:
        if self._scaler.mean_ is None:
            return {}
        return {
            "mean_": self._scaler.mean_.tolist(),
            "scale_": self._scaler.scale_.tolist(),
        }
