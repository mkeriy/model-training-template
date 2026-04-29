"""
Ranking metrics. Add new metrics here with @metric_registry.register("key").
Signature: (y_true: NDArray, y_pred: NDArray) -> float
"""
import numpy as np
from numpy.typing import NDArray
from scipy.stats import spearmanr

from mltemplate.core.registry import metric_registry


@metric_registry.register("spearman")
def spearman(y_true: NDArray, y_pred: NDArray) -> float:
    corr, _ = spearmanr(y_true, y_pred)
    return float(corr)


@metric_registry.register("ndcg")
def ndcg(y_true: NDArray, y_pred: NDArray, k: int | None = None) -> float:
    """Normalized Discounted Cumulative Gain."""
    order = np.argsort(y_pred)[::-1]
    if k is not None:
        order = order[:k]
    gains = y_true[order]
    discounts = np.log2(np.arange(2, len(gains) + 2))
    dcg = float(np.sum(gains / discounts))
    ideal_order = np.argsort(y_true)[::-1]
    if k is not None:
        ideal_order = ideal_order[:k]
    ideal_gains = y_true[ideal_order]
    idcg = float(np.sum(ideal_gains / np.log2(np.arange(2, len(ideal_gains) + 2))))
    return dcg / idcg if idcg > 0 else 0.0
