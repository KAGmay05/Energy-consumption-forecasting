"""Generación fotovoltaica con pvlib (docs/modelado/generacion.md).

specific_yield da la energía de un sistema de 1 kWp, en kWh por hora, a partir del clima de ERA5
(UTC, cada hora etiquetada con su final). La de cada hogar es ese valor por su capacidad.
"""
import numpy as np
import pandas as pd
import pvlib
from pvlib.temperature import TEMPERATURE_MODEL_PARAMETERS

from src.generation.config import DEFAULT_CONFIG

WEATHER_COLUMNS = [
    "temperature_2m",
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
    "wind_speed_10m_ms",
]
IAM_ASHRAE_B = 0.05
REFERENCE_CELL_TEMPERATURE_C = 25.0


def validate_weather(weather):
    """Comprueba columnas, índice UTC ordenado y sin duplicados, y celdas vacías."""
    errors = []
    missing = set(WEATHER_COLUMNS) - set(weather.columns)
    if missing:
        errors.append(f"faltan columnas: {sorted(missing)}")

    index = weather.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or str(index.tz) != "UTC":
        errors.append("el índice debe ser un DatetimeIndex en UTC")
    else:
        if not index.is_monotonic_increasing:
            errors.append("el índice no está ordenado")
        if index.has_duplicates:
            errors.append("hay marcas duplicadas")

    if not missing and weather[WEATHER_COLUMNS].isna().any().any():
        errors.append("hay celdas vacías")
    if errors:
        raise ValueError("Clima no válido para pvlib: " + "; ".join(errors))
    return weather


def solar_position(times_utc, config=DEFAULT_CONFIG):
    """Posición del Sol a mitad de la hora que termina en cada marca (marca más el desfase)."""
    shifted = times_utc + pd.Timedelta(minutes=config.solar_position_shift_minutes)
    position = pvlib.solarposition.get_solarposition(
        shifted, config.latitude, config.longitude, altitude=config.altitude_m)
    return position.set_axis(times_utc)


def plane_of_array(weather, config=DEFAULT_CONFIG):
    """Irradiancia en el plano de los paneles (W/m²): global y efectiva, tras la reflexión."""
    weather = validate_weather(weather)
    times = weather.index
    position = solar_position(times, config)
    shifted = times + pd.Timedelta(minutes=config.solar_position_shift_minutes)

    dni_extra = pd.Series(np.asarray(pvlib.irradiance.get_extra_radiation(shifted), dtype=float), index=times)
    airmass = pvlib.atmosphere.get_relative_airmass(position["apparent_zenith"])
    poa = pvlib.irradiance.get_total_irradiance(
        config.surface_tilt, config.surface_azimuth,
        position["apparent_zenith"], position["azimuth"],
        weather["direct_normal_irradiance"], weather["shortwave_radiation"], weather["diffuse_radiation"],
        dni_extra=dni_extra, airmass=airmass, albedo=config.albedo, model=config.transposition_model,
    ).fillna(0.0)  # sin Sol sobre el horizonte no hay masa de aire

    aoi = pvlib.irradiance.aoi(config.surface_tilt, config.surface_azimuth,
                               position["apparent_zenith"], position["azimuth"])
    iam = pvlib.iam.ashrae(aoi, b=IAM_ASHRAE_B).fillna(0.0)
    return pd.DataFrame({
        "poa_global": poa["poa_global"],
        "poa_effective": poa["poa_direct"] * iam + poa["poa_diffuse"],
    })


def specific_yield(weather, config=DEFAULT_CONFIG):
    """Energía en corriente alterna de 1 kWp, en kWh por hora, para cada hora del clima."""
    poa = plane_of_array(weather, config)
    params = TEMPERATURE_MODEL_PARAMETERS["sapm"][config.temperature_model]
    cell_temperature = pvlib.temperature.sapm_cell(
        poa["poa_global"], weather["temperature_2m"], weather["wind_speed_10m_ms"], **params)

    dc = pvlib.pvsystem.pvwatts_dc(
        poa["poa_effective"], cell_temperature, 1.0, config.gamma_pdc, temp_ref=REFERENCE_CELL_TEMPERATURE_C)
    dc = np.asarray(dc, dtype=float) * (1 - config.dc_losses)

    inverter_pdc0 = 1.0 / config.dc_ac_ratio  # kW de entrada del inversor para 1 kWp
    ac = pvlib.inverter.pvwatts(dc, inverter_pdc0, eta_inv_nom=config.inverter_efficiency)
    return pd.Series(ac, index=weather.index, name="specific_yield_kwh_per_kwp")