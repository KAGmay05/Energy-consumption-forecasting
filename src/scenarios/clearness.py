"""Cielo despejado, índice de claridad y descomposición de la radiación (docs/data/gaps.md, G9).

Los escenarios de clima perturban el índice de claridad (radiación global / radiación de cielo
despejado) y no la radiación, para que la noche siga en cero. pvlib necesita además la radiación
directa (DNI) y la difusa (DHI): se obtienen de la global con un modelo de descomposición.

Ejecutar con ``python -m src.scenarios.clearness`` para elegir la turbidez y comparar modelos.
"""
import numpy as np
import pandas as pd
import pvlib

from src.generation.config import DEFAULT_CONFIG
from src.generation.pv import solar_position, specific_yield
from src.scenarios.forecast_error import MIN_HOURS, local_day

LINKE_TURBIDITY = 2.0  # elegida con turbidity_sweep sobre ERA5 2010-2013
MAX_ZENITH = 87.0
DECOMPOSITION_MODELS = ("erbs", "disc", "boland")
DEFAULT_DECOMPOSITION = "disc"  # menor error diario frente a la DNI y DHI de ERA5


def clear_sky(times_utc, config=DEFAULT_CONFIG, linke_turbidity=LINKE_TURBIDITY):
    """Radiación de cielo despejado (ghi, dni, dhi) de cada hora, con el mismo desfase solar que pv.py."""
    location = pvlib.location.Location(config.latitude, config.longitude, altitude=config.altitude_m)
    shifted = times_utc + pd.Timedelta(minutes=config.solar_position_shift_minutes)
    clear = location.get_clearsky(shifted, model="ineichen", linke_turbidity=linke_turbidity)
    return clear.set_axis(times_utc)


def daily_clearness(ghi, clear_ghi):
    """Índice de claridad de cada día local: energía global entre energía de cielo despejado."""
    pair = pd.concat([ghi, clear_ghi], axis=1, keys=["ghi", "clear"]).dropna()
    days = local_day(pair.index)
    grouped = pair.groupby(days)
    total = grouped.sum()
    index = total["ghi"] / total["clear"].where(total["clear"] > 0)
    return index.where(grouped.size() >= MIN_HOURS)


def decompose(ghi, config=DEFAULT_CONFIG, model=DEFAULT_DECOMPOSITION):
    """DNI y DHI (W/m²) a partir de la radiación global horaria."""
    position = solar_position(ghi.index, config)
    zenith = position["zenith"]
    day = (ghi.index + pd.Timedelta(minutes=config.solar_position_shift_minutes)).day_of_year
    day = np.asarray(day)
    cos_zenith = np.cos(np.radians(zenith)).clip(lower=0)
    if model == "erbs":
        out = pvlib.irradiance.erbs(ghi, zenith, day, max_zenith=MAX_ZENITH)
        dni, dhi = out["dni"], out["dhi"]
    elif model == "boland":
        out = pvlib.irradiance.boland(ghi, zenith, day, max_zenith=MAX_ZENITH)
        dni, dhi = out["dni"], out["dhi"]
    elif model == "disc":
        out = pvlib.irradiance.disc(ghi, zenith, day, max_zenith=MAX_ZENITH)
        dni = out["dni"]
        dhi = ghi - dni * cos_zenith
    else:
        raise ValueError(f"Modelo de descomposición desconocido: {model}")
    dni = pd.Series(np.asarray(dni, dtype=float), index=ghi.index).fillna(0.0).clip(lower=0)
    dhi = pd.Series(np.asarray(dhi, dtype=float), index=ghi.index).fillna(0.0).clip(lower=0, upper=ghi)
    return pd.DataFrame({"direct_normal_irradiance": dni, "diffuse_radiation": dhi})


def decomposition_check(weather, config=DEFAULT_CONFIG, models=DECOMPOSITION_MODELS):
    """Compara el rendimiento con DNI y DHI descompuestos con el de ERA5 (kWh/kWp por día local)."""
    reference = specific_yield(weather, config)
    clear = clear_sky(weather.index, config)
    index = daily_clearness(weather["shortwave_radiation"], clear["ghi"])
    ref_daily = reference.groupby(local_day(reference.index)).sum()
    rows = {}
    for model in models:
        rebuilt = weather.copy()
        parts = decompose(weather["shortwave_radiation"], config, model)
        rebuilt[parts.columns] = parts
        daily = specific_yield(rebuilt, config).groupby(local_day(reference.index)).sum()
        diff = daily - ref_daily
        cloudy = index < 0.4
        clearer = index > 0.7
        rows[model] = {
            "total_ratio": daily.sum() / ref_daily.sum(),
            "daily_mae": diff.abs().mean(),
            "daily_rmse": float(np.sqrt((diff ** 2).mean())),
            "cloudy_ratio": daily[cloudy.reindex(daily.index, fill_value=False)].sum()
            / ref_daily[cloudy.reindex(daily.index, fill_value=False)].sum(),
            "clear_ratio": daily[clearer.reindex(daily.index, fill_value=False)].sum()
            / ref_daily[clearer.reindex(daily.index, fill_value=False)].sum(),
        }
    return pd.DataFrame(rows).T.rename_axis("model")


def turbidity_sweep(weather, config=DEFAULT_CONFIG, values=(2.0, 2.5, 3.0, 3.5, 4.0)):
    """Distribución del índice de claridad diario y de las horas con índice mayor que 1,05."""
    ghi = weather["shortwave_radiation"]
    rows = {}
    for value in values:
        clear = clear_sky(weather.index, config, value)
        index = daily_clearness(ghi, clear["ghi"]).dropna()
        high = (ghi > 1.05 * clear["ghi"]) & (clear["ghi"] > 100)
        rows[value] = {
            "p50": index.quantile(0.5), "p95": index.quantile(0.95),
            "p99": index.quantile(0.99), "max": index.max(),
            "hours_above_1.05_pct": 100 * high.sum() / (clear["ghi"] > 100).sum(),
        }
    return pd.DataFrame(rows).T.rename_axis("linke_turbidity")


if __name__ == "__main__":
    from src.generation.matrix import load_weather

    era5 = load_weather()
    print("Índice de claridad diario de ERA5 (2010-2013) según la turbidez de Linke")
    print(turbidity_sweep(era5).round(3).to_string())
    print(f"\nDescomposición frente a la DNI y DHI de ERA5 (turbidez {LINKE_TURBIDITY})")
    print(decomposition_check(era5).round(3).to_string())