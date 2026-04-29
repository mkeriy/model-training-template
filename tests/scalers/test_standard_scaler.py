import numpy as np

from mltemplate.core.registry import scaler_registry


def test_standard_scaler_fit_transform(small_dataset) -> None:
    X, _ = small_dataset
    scaler = scaler_registry.build("standard")
    X_scaled = scaler.fit_transform(X)
    np.testing.assert_allclose(X_scaled.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(X_scaled.std(axis=0), 1.0, atol=1e-10)


def test_standard_scaler_get_params(small_dataset) -> None:
    X, _ = small_dataset
    scaler = scaler_registry.build("standard")
    scaler.fit(X)
    params = scaler.get_params()
    assert "mean_" in params
    assert "scale_" in params
    assert len(params["mean_"]) == X.shape[1]


def test_none_scaler_is_passthrough(small_dataset) -> None:
    X, _ = small_dataset
    scaler = scaler_registry.build("none")
    np.testing.assert_array_equal(scaler.fit_transform(X), X)
    assert scaler.get_params() == {}


def test_minmax_scaler_range(small_dataset) -> None:
    X, _ = small_dataset
    scaler = scaler_registry.build("minmax")
    X_scaled = scaler.fit_transform(X)
    assert X_scaled.min() >= 0.0 - 1e-10
    assert X_scaled.max() <= 1.0 + 1e-10
