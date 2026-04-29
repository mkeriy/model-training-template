import numpy as np

from mltemplate.core.registry import model_registry


def test_linear_model_fit_predict(small_dataset) -> None:
    X, y = small_dataset
    model = model_registry.build("linear", alpha=1.0)
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == y.shape


def test_linear_model_get_params() -> None:
    model = model_registry.build("linear", alpha=0.5)
    params = model.get_params()
    assert params["alpha"] == 0.5


def test_linear_model_set_params() -> None:
    model = model_registry.build("linear", alpha=1.0)
    model.set_params(alpha=0.1)
    assert model.get_params()["alpha"] == 0.1
