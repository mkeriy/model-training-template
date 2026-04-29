from __future__ import annotations

import pandas as pd
from numpy.typing import NDArray

from mltemplate.config.schemas import DataConfig


class CsvDataset:
    """Loads a CSV file and satisfies DatasetProtocol structurally."""

    def __init__(self, config: DataConfig) -> None:
        self._config = config
        self._X: NDArray | None = None
        self._y: NDArray | None = None

    def load(self) -> CsvDataset:
        df = pd.read_csv(self._config.source)
        self._y = df[self._config.target_column].to_numpy(dtype=float)
        if self._config.feature_columns == "all":
            cols = [c for c in df.columns if c != self._config.target_column]
        else:
            cols = self._config.feature_columns
        self._X = df[cols].to_numpy(dtype=float)
        return self

    def features(self) -> NDArray:
        if self._X is None:
            raise RuntimeError("Call .load() before accessing features")
        return self._X

    def targets(self) -> NDArray:
        if self._y is None:
            raise RuntimeError("Call .load() before accessing targets")
        return self._y

    def __len__(self) -> int:
        if self._X is None:
            raise RuntimeError("Call .load() before accessing length")
        return len(self._X)
