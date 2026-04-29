"""
Regression metrics. Add new metrics here with @metric_registry.register("key").
Signature: (y_true: NDArray, y_pred: NDArray) -> float
"""
import numpy as np
from numpy.typing import NDArray

from mltemplate.core.registry import metric_registry


@metric_registry.register("mse")
def mse(y_true: NDArray, y_pred: NDArray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


@metric_registry.register("mae")
def mae(y_true: NDArray, y_pred: NDArray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


@metric_registry.register("r2")
def r2(y_true: NDArray, y_pred: NDArray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


@metric_registry.register("rmse")
def rmse(y_true: NDArray, y_pred: NDArray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
