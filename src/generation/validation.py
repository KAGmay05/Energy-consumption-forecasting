"""Herramientas para validar la generación FV contra GG (docs/modelado/generacion.md)."""
import numpy as np
import pandas as pd
import pvlib

from src.generation.config import DEFAULT_CONFIG

LOCAL_TZ = "Australia/Sydney"
CLEAR_SKY_TURBIDITY = 3.0
MIN_CLEAR_SKY_GHI = 200.0  # W/m²: horas con sol suficiente para medir la nubosidad
MIN_HOURS_PER_DAY = 23  # descarta los días incompletos de los extremos


def local_day_ids(timestamps, config=DEFAULT_CONFIG):
    """Día local de cada hora; la hora se ubica en el punto medio, t - 30 min."""
    shifted = timestamps + pd.Timedelta(minutes=config.solar_position_shift_minutes)
    return pd.DatetimeIndex(shifted.tz_convert(LOCAL_TZ).tz_localize(None).normalize())


def clear_sky_ghi(timestamps, config=DEFAULT_CONFIG):
    times = timestamps + pd.Timedelta(minutes=config.solar_position_shift_minutes)
    location = pvlib.location.Location(config.latitude, config.longitude, altitude=config.altitude_m)
    ghi = location.get_clearsky(times, model="ineichen", linke_turbidity=CLEAR_SKY_TURBIDITY)["ghi"]
    return pd.Series(ghi.to_numpy(), index=timestamps)


def daily_clearness(weather, config=DEFAULT_CONFIG):
    """Radiación de ERA5 frente a cielo despejado, por día local."""
    clear = clear_sky_ghi(weather.index, config)
    observed = pd.Series(weather["shortwave_radiation"].to_numpy(), index=weather.index)
    keys = local_day_ids(weather.index, config).to_numpy()
    hourly_ratio = (observed / clear.where(clear > MIN_CLEAR_SKY_GHI)).groupby(keys).min()
    return pd.DataFrame({
        "daily_ratio": observed.groupby(keys).sum() / clear.groupby(keys).sum(),
        "worst_hourly_ratio": hourly_ratio,
        "hours": observed.groupby(keys).size(),
    })


def clear_days(weather, min_daily_ratio=0.9, min_hourly_ratio=0.75, config=DEFAULT_CONFIG):
    """Días despejados según ERA5 (no según GG, para no validar con circularidad)."""
    clearness = daily_clearness(weather, config)
    return ((clearness["daily_ratio"] >= min_daily_ratio)
            & (clearness["worst_hourly_ratio"] >= min_hourly_ratio)
            & (clearness["hours"] >= MIN_HOURS_PER_DAY))


def hours_in_days(day_flags, timestamps, config=DEFAULT_CONFIG):
    """Marca booleana por hora a partir de una marca por día local."""
    days = local_day_ids(timestamps, config)
    return day_flags.reindex(days, fill_value=False).to_numpy(dtype=bool)


def masked_generation(panel):
    """GG con NaN donde no es fiable: sin datos, marcada o vacía."""
    gg = panel["gg_kwh"]
    valid = panel.present & ~panel["gg_unreliable"] & np.isfinite(gg)
    return np.where(valid, gg, np.nan)


ANOMALY_LOW = 0.5
ANOMALY_HIGH = 2.0


def anomalous_generation_mask(pv, gg, month_keys, reference=None, low=ANOMALY_LOW, high=ANOMALY_HIGH):
    """Horas de meses en que GG se aparta mucho de la FV del propio hogar (averías, cambios de capacidad)."""
    valid = np.isfinite(gg)
    gg_month = pd.DataFrame(np.where(valid, gg, 0.0).T).groupby(month_keys).sum()
    pv_month = pd.DataFrame(np.where(valid, pv, 0.0).T).groupby(month_keys).sum()
    ratio = gg_month / pv_month.where(pv_month > 0)
    typical = (ratio if reference is None else ratio[ratio.index.isin(reference)]).median()
    abnormal = (ratio < low * typical) | (ratio > high * typical)
    return abnormal.reindex(month_keys).to_numpy(dtype=bool).T


def clean_generation(panel, pv):
    """GG válida y sin los meses anómalos de cada hogar."""
    gg = masked_generation(panel)
    month_keys = local_day_ids(panel.timestamps).strftime("%Y-%m").to_numpy()
    return np.where(anomalous_generation_mask(pv, gg, month_keys), np.nan, gg)


def daily_totals(values, day_keys):
    """Energía diaria por hogar (días x hogares); NaN si el día está incompleto."""
    groups = pd.DataFrame(values.T).groupby(day_keys)
    size = groups.size()
    complete = groups.count().eq(size, axis=0) & (size >= MIN_HOURS_PER_DAY).to_numpy()[:, None]
    return groups.sum().where(complete)


def home_metrics(pv, gg, capacities_kwp, hours, day_keys):
    """Sesgo de energía diaria y nRMSE horario por hogar, en las horas elegidas.

    gg debe traer NaN donde no es válida (masked_generation). El nRMSE usa solo
    las horas con luz (FV o GG positivas) y se divide por la capacidad.
    """
    gg_selected = np.where(hours[None, :], gg, np.nan)
    pv_selected = np.where(np.isfinite(gg_selected), pv, np.nan)
    gg_days = daily_totals(gg_selected, day_keys)
    pv_days = daily_totals(pv_selected, day_keys)
    measured = gg_days.sum()
    bias_pct = 100 * (pv_days.sum() - measured) / measured
    daylight = np.isfinite(gg_selected) & ((pv_selected > 0) | (gg_selected > 0))
    squared = np.where(daylight, (pv_selected - gg_selected) ** 2, np.nan)
    rmse = np.sqrt(pd.DataFrame(squared.T).mean())
    return pd.DataFrame({
        "n_days": gg_days.count(),
        "bias_pct": bias_pct,
        "nrmse": rmse / np.asarray(capacities_kwp, dtype=float),
    })


def shift_hours(values, k):
    """Devuelve out[:, t] = values[:, t + k], con NaN en los extremos."""
    shifted = np.full(values.shape, np.nan)
    if k > 0:
        shifted[:, :-k] = values[:, k:]
    elif k < 0:
        shifted[:, -k:] = values[:, :k]
    else:
        shifted[:] = values
    return shifted


def lag_test(pv, gg, capacities_kwp, hours, day_keys, lags=range(-2, 3)):
    """Compara la FV en t con GG en t + k; el mínimo del nRMSE indica el desfase."""
    rows = []
    for k in lags:
        metrics = home_metrics(pv, shift_hours(gg, k), capacities_kwp, hours, day_keys)
        rows.append({"lag": k, "median_nrmse": metrics["nrmse"].median(),
                     "median_bias_pct": metrics["bias_pct"].median()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from src.generation.matrix import load_weather

    clearness = daily_clearness(load_weather())
    flags = clear_days(load_weather())
    print("Cociente diario ERA5 / cielo despejado (percentiles):")
    print(clearness["daily_ratio"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3).to_string())
    year = (flags.index + pd.DateOffset(months=6)).year
    print("Días despejados por año (termina en junio):")
    print(flags.groupby(year).agg(["sum", "size"]).to_string())