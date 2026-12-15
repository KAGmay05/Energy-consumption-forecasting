import numpy as np
import pandas as pd
import pytest

from src.evaluation.panel import Panel
from src.generation.matrix import load_capacities, pv_matrix


def make_panel(customers, timestamps):
    shape = (len(customers), len(timestamps))
    return Panel(customers=np.asarray(customers), timestamps=timestamps,
                 present=np.ones(shape, dtype=bool), values={})


def test_pv_matrix_aligns_hours_and_scales_by_capacity():
    hours = pd.date_range("2012-01-01", periods=10, freq="h", tz="UTC")
    hourly_yield = pd.Series(np.arange(10, dtype=float), index=hours)
    matrix = pv_matrix(make_panel([1, 2], hours[3:8]), hourly_yield, [2.0, 5.0])
    assert matrix.shape == (2, 5)
    np.testing.assert_allclose(matrix[0], 2.0 * np.arange(3, 8))
    np.testing.assert_allclose(matrix[1], 5.0 * np.arange(3, 8))


def test_pv_matrix_rejects_hours_without_weather():
    hours = pd.date_range("2012-01-01", periods=5, freq="h", tz="UTC")
    hourly_yield = pd.Series(1.0, index=hours[:3])
    with pytest.raises(ValueError, match="no cubre"):
        pv_matrix(make_panel([1], hours), hourly_yield, [1.0])


def test_load_capacities_follows_panel_order(tmp_path):
    path = tmp_path / "joined.parquet"
    pd.DataFrame({
        "customer": [3, 3, 1, 1, 2, 2],
        "generator_capacity_kwp": [3.5, 3.5, 1.0, 1.0, 2.2, 2.2],
    }).to_parquet(path)
    np.testing.assert_allclose(load_capacities(np.array([1, 2, 3]), path), [1.0, 2.2, 3.5])