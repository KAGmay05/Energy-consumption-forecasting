import numpy as np
import pandas as pd

from src.evaluation.panel import Panel
from src.generation.validation import (clear_days, clear_sky_ghi, lag_test,
                                       local_day_ids, masked_generation, shift_hours, anomalous_generation_mask)


def test_clear_days_flags_cloudy_and_partial_days():
    hours = pd.date_range("2012-01-09", periods=24 * 7, freq="h", tz="UTC")
    weather = pd.DataFrame({"shortwave_radiation": clear_sky_ghi(hours).to_numpy()}, index=hours)
    days = local_day_ids(hours)
    weather.loc[days == days[84], "shortwave_radiation"] *= 0.3
    flags = clear_days(weather)
    assert not flags[days[84]]
    assert flags.sum() == 5  # seis días completos, uno nublado; los de los extremos no cuentan


def test_lag_test_finds_the_shift():
    hour = np.arange(24 * 10) % 24
    pv = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)[None, :]
    gg = shift_hours(pv, -1)  # GG llega una hora tarde: gg[t] = pv[t - 1]
    table = lag_test(pv, gg, [1.0], np.ones(pv.shape[1], dtype=bool), np.arange(pv.shape[1]) // 24)
    assert table.loc[table["median_nrmse"].idxmin(), "lag"] == 1


def test_masked_generation_excludes_unreliable_and_missing_hours():
    hours = pd.date_range("2012-01-01", periods=4, freq="h", tz="UTC")
    gg = np.array([[1.0, 2.0, 3.0, np.nan], [1.0, 2.0, 3.0, 4.0]])
    unreliable = np.array([[False, False, False, False], [True, True, True, True]])
    present = np.array([[True, False, True, False], [True, True, True, True]])
    panel = Panel(customers=np.array([1, 2]), timestamps=hours, present=present,
                  values={"gg_kwh": gg, "gg_unreliable": unreliable})
    masked = masked_generation(panel)
    np.testing.assert_array_equal(np.isfinite(masked), [[True, False, True, False], [False] * 4])


def test_anomalous_generation_flags_outage_and_expansion_months():
    month_keys = np.repeat([f"2012-{m:02d}" for m in range(1, 13)], 30 * 24)
    pv = np.ones((2, len(month_keys)))
    gg = pv.copy()
    gg[0, month_keys == "2012-05"] = 0.0  # avería
    gg[1, month_keys == "2012-03"] *= 3.0  # ampliación
    mask = anomalous_generation_mask(pv, gg, month_keys)
    assert set(month_keys[mask[0]]) == {"2012-05"}
    assert set(month_keys[mask[1]]) == {"2012-03"}