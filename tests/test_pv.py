from dataclasses import replace

import numpy as np
import pandas as pd
import pvlib
import pytest

from src.generation.config import DEFAULT_CONFIG
from src.generation.pv import solar_position, specific_yield, validate_weather


def clear_weather(day, config=DEFAULT_CONFIG):
    """Un día local de cielo despejado: 24 horas desde las 12:00 UTC, con la convención de ERA5."""
    end_of_hour = pd.date_range(f"{day} 12:00", periods=24, freq="h", tz="UTC")
    location = pvlib.location.Location(config.latitude, config.longitude, altitude=config.altitude_m)
    mid_hour = end_of_hour - pd.Timedelta(minutes=30)
    sky = location.get_clearsky(mid_hour, model="ineichen", linke_turbidity=3.0).set_axis(end_of_hour)
    return pd.DataFrame({
        "temperature_2m": 25.0,
        "shortwave_radiation": sky["ghi"],
        "direct_normal_irradiance": sky["dni"],
        "diffuse_radiation": sky["dhi"],
        "wind_speed_10m_ms": 2.0,
    })


def test_night_is_zero_and_day_is_positive():
    weather = clear_weather("2024-01-15")
    result = specific_yield(weather)
    night = weather["shortwave_radiation"] == 0
    assert (result[night] == 0).all()
    assert (result[~night] > 0).any()


def test_clear_summer_day_energy_is_plausible():
    assert 4.5 < specific_yield(clear_weather("2024-01-15")).sum() < 7.5


def test_north_facing_beats_south_facing_in_winter():
    weather = clear_weather("2024-06-20")
    north = specific_yield(weather).sum()
    south = specific_yield(weather, replace(DEFAULT_CONFIG, surface_azimuth=180.0)).sum()
    assert north > 1.5 * south


def test_inverter_clips_at_its_rating():
    config = replace(DEFAULT_CONFIG, dc_ac_ratio=4.0)
    peak = specific_yield(clear_weather("2024-01-15"), config).max()
    assert peak == pytest.approx(config.inverter_efficiency / 4.0)


def test_solar_position_follows_era5_radiation_convention():
    weather = clear_weather("2024-01-15")
    daytime = weather["shortwave_radiation"] > 100

    def closure_error(shift_minutes):
        config = replace(DEFAULT_CONFIG, solar_position_shift_minutes=shift_minutes)
        cos_zenith = np.cos(np.radians(solar_position(weather.index, config)["apparent_zenith"]))
        estimated = weather["direct_normal_irradiance"] * cos_zenith + weather["diffuse_radiation"]
        return (estimated - weather["shortwave_radiation"])[daytime].abs().mean()

    assert closure_error(-30) < 0.2 * closure_error(0)


def test_validate_weather_rejects_bad_inputs():
    weather = clear_weather("2024-01-15")
    with pytest.raises(ValueError, match="faltan columnas"):
        validate_weather(weather.drop(columns="temperature_2m"))
    with pytest.raises(ValueError, match="UTC"):
        validate_weather(weather.tz_localize(None))
    with pytest.raises(ValueError, match="vacías"):
        validate_weather(weather.assign(temperature_2m=np.nan))