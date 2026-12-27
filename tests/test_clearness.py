import numpy as np
import pandas as pd

from src.scenarios.clearness import clear_sky, daily_clearness, decompose


def test_clearness_is_one_under_clear_sky():
    times = pd.date_range("2012-01-10 14:00", periods=24 * 5, freq="h", tz="UTC")
    clear = clear_sky(times)
    index = daily_clearness(clear["ghi"], clear["ghi"]).dropna()
    assert len(index) >= 4
    assert np.allclose(index, 1.0)


def test_decomposition_has_no_night_and_closes_balance():
    times = pd.date_range("2012-06-10 14:00", periods=24 * 3, freq="h", tz="UTC")
    ghi = 0.6 * clear_sky(times)["ghi"]
    parts = decompose(ghi, model="erbs")
    night = ghi == 0
    assert (parts[night] == 0).all().all()
    assert (parts["direct_normal_irradiance"] >= 0).all()
    assert (parts["diffuse_radiation"] <= ghi + 1e-9).all()
