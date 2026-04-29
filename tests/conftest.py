import numpy as np
import pytest

import mltemplate.metrics  # noqa: F401 — trigger metric auto-discovery
import mltemplate.models  # noqa: F401 — trigger model auto-discovery
import mltemplate.scalers  # noqa: F401 — trigger scaler auto-discovery
import mltemplate.trainers  # noqa: F401 — trigger trainer auto-discovery
import mltemplate.validators  # noqa: F401 — trigger validator auto-discovery


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def small_dataset(rng: np.random.Generator):
    """100-sample synthetic regression dataset."""
    X = rng.standard_normal((100, 5))
    coef = rng.standard_normal(5)
    y = X @ coef + rng.standard_normal(100) * 0.1
    return X, y
