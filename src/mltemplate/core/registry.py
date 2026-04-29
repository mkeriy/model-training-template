from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


class Registry[T]:
    """Generic decorator-based registry. One instance per capability type."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._store: dict[str, type] = {}

    def register(self, key: str) -> Callable[[type], type]:
        def decorator(cls: type) -> type:
            if key in self._store:
                raise ValueError(f"Key '{key}' already registered in {self._name!r}")
            self._store[key] = cls
            return cls

        return decorator

    def build(self, key: str, **kwargs: Any) -> Any:
        if key not in self._store:
            available = ", ".join(sorted(self._store)) or "<none>"
            raise KeyError(f"'{key}' not in {self._name!r}. Available: {available}")
        return self._store[key](**kwargs)

    def build_fn(self, key: str) -> Any:
        """Return the registered object directly (for functions, not classes)."""
        if key not in self._store:
            available = ", ".join(sorted(self._store)) or "<none>"
            raise KeyError(f"'{key}' not in {self._name!r}. Available: {available}")
        return self._store[key]

    def available(self) -> list[str]:
        return sorted(self._store.keys())

    def __repr__(self) -> str:
        return f"Registry({self._name!r}, keys={self.available()})"


# Module-level singletons — import these everywhere, never instantiate Registry directly.
from mltemplate.core.protocols import (  # noqa: E402
    MetricFn,
    ModelProtocol,
    ScalerProtocol,
    TrainerProtocol,
    ValidatorProtocol,
)

model_registry: Registry[ModelProtocol] = Registry("models")
trainer_registry: Registry[TrainerProtocol] = Registry("trainers")
validator_registry: Registry[ValidatorProtocol] = Registry("validators")
scaler_registry: Registry[ScalerProtocol] = Registry("scalers")
metric_registry: Registry[MetricFn] = Registry("metrics")
