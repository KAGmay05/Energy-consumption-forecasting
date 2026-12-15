import numpy as np
import pandas as pd

from src.scenarios.forecast_error import daily_errors, error_summary


def synthetic(days=20, shift=2.0):
    index = pd.date_range("2024-03-01 14:00", periods=24 * days, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    era5 = pd.DataFrame({"temperature_2m": rng.normal(20, 3, len(index))}, index=index)
    archive = pd.DataFrame(
        {f"temperature_2m_previous_day{n}": era5["temperature_2m"] + shift * n for n in range(1, 8)},
        index=index,
    )
    return archive, era5


def test_error_grows_with_lead_and_matches_shift():
    archive, era5 = synthetic()
    summary = error_summary(archive, era5, "temperature_2m")
    assert np.allclose(summary["bias"], [2.0 * n for n in range(1, 8)])


def test_incomplete_days_are_dropped():
    archive, era5 = synthetic()
    assert len(daily_errors(archive, era5, "temperature_2m")) == 20
    archive.iloc[30:40] = np.nan
    assert len(daily_errors(archive, era5, "temperature_2m")) == 19
