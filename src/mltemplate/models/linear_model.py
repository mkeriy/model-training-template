"""
Example model — copy this file to add a new model.
1. Rename the class and the register key.
2. Implement fit / predict / get_params / set_params.
3. Done. No other files need to change.
"""
from __future__ import annotations

from typing import Any

from numpy.typing import NDArray
from sklearn.linear_model import Ridge

from mltemplate.core.registry import model_registry


@model_registry.register("linear")
class LinearModel:
    """Ridge regression satisfying ModelProtocol structurally."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self._model = Ridge(alpha=alpha)

    def fit(self, X: NDArray, y: NDArray) -> LinearModel:
        self._model.fit(X, y)
        return self

    def predict(self, X: NDArray) -> NDArray:
        return self._model.predict(X)  # type: ignore[return-value]

    def get_params(self) -> dict[str, Any]:
        return {"alpha": self.alpha}

    def set_params(self, **params: Any) -> LinearModel:
        for k, v in params.items():
            setattr(self, k, v)
        self._model.set_params(**{k: v for k, v in params.items() if k in self._model.get_params()})
        return self
