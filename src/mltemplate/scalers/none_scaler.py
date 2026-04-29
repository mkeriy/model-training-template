from __future__ import annotations

from typing import Any

from numpy.typing import NDArray

from mltemplate.core.registry import scaler_registry


@scaler_registry.register("none")
class NoneScaler:
    """Passthrough scaler — returns features unchanged."""

    def fit(self, X: NDArray) -> NoneScaler:
        return self

    def transform(self, X: NDArray) -> NDArray:
        return X

    def fit_transform(self, X: NDArray) -> NDArray:
        return X

    def inverse_transform(self, X: NDArray) -> NDArray:
        return X

    def get_params(self) -> dict[str, Any]:
        return {}
