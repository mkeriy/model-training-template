import pytest

from mltemplate.core.registry import (
    metric_registry,
    model_registry,
    scaler_registry,
    trainer_registry,
    validator_registry,
)


def test_model_registry_has_linear():
    assert "linear" in model_registry.available()


def test_trainer_registry_has_standard():
    assert "standard" in trainer_registry.available()


def test_validator_registry_has_holdout_and_crossval():
    assert "holdout" in validator_registry.available()
    assert "crossval" in validator_registry.available()


def test_scaler_registry_has_all_three():
    assert "standard" in scaler_registry.available()
    assert "minmax" in scaler_registry.available()
    assert "none" in scaler_registry.available()


def test_metric_registry_has_regression_metrics():
    for key in ("mse", "mae", "r2", "rmse"):
        assert key in metric_registry.available()


def test_metric_registry_has_ranking_metrics():
    for key in ("spearman", "ndcg"):
        assert key in metric_registry.available()


def test_registry_build_unknown_key_raises():
    with pytest.raises(KeyError, match="not in"):
        model_registry.build("does_not_exist")


def test_registry_duplicate_key_raises():
    from mltemplate.core.registry import Registry

    reg: Registry = Registry("test")

    @reg.register("foo")
    class Foo:
        pass

    with pytest.raises(ValueError, match="already registered"):
        @reg.register("foo")
        class Foo2:
            pass


def test_registry_available_is_sorted():
    keys = model_registry.available()
    assert keys == sorted(keys)
