import numpy as np
import pytest

from mltemplate.core.registry import metric_registry


@pytest.fixture
def perfect_preds():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    return y, y.copy()


def test_mse_perfect(perfect_preds) -> None:
    y, preds = perfect_preds
    assert metric_registry.build_fn("mse")(y, preds) == pytest.approx(0.0)


def test_mae_perfect(perfect_preds) -> None:
    y, preds = perfect_preds
    assert metric_registry.build_fn("mae")(y, preds) == pytest.approx(0.0)


def test_r2_perfect(perfect_preds) -> None:
    y, preds = perfect_preds
    assert metric_registry.build_fn("r2")(y, preds) == pytest.approx(1.0)


def test_rmse_known_value() -> None:
    y = np.array([0.0, 0.0])
    preds = np.array([3.0, 4.0])
    # mse = (9 + 16) / 2 = 12.5, rmse = sqrt(12.5)
    assert metric_registry.build_fn("rmse")(y, preds) == pytest.approx(np.sqrt(12.5))


def test_spearman_perfect_rank() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    preds = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    assert metric_registry.build_fn("spearman")(y, preds) == pytest.approx(1.0)
