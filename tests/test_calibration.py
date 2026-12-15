import numpy as np
import pandas as pd

from src.generation.calibration import home_factors, load_home_factors


def test_home_factors_use_only_calibration_hours():
    total = 30 * 24
    bell = np.clip(np.sin(np.pi * (np.arange(24) - 6) / 12), 0, None)
    base = np.tile(bell, 30) * (1 + (np.arange(total) // 24) % 3)
    pv = np.vstack([base, base, base])
    gg = pv * np.array([[0.8], [1.2], [1.0]])
    gg[:, 25 * 24:] = 0.0  # fuera de la calibración: no debe influir
    gg[2] = np.nan  # hogar sin datos
    table = home_factors(pv, gg, np.arange(total) < 25 * 24, np.arange(total) // 24)
    np.testing.assert_allclose(table["factor"], [0.8, 1.2, 1.0])
    assert table["calibrated"].tolist() == [True, True, False]


def test_load_home_factors_follows_panel_order(tmp_path):
    path = tmp_path / "factors.parquet"
    pd.DataFrame({"factor": [0.9, 1.1, 1.0]}, index=pd.Index([3, 1, 2], name="customer")).to_parquet(path)
    np.testing.assert_allclose(load_home_factors(np.array([1, 2, 3]), path), [1.1, 1.0, 0.9])