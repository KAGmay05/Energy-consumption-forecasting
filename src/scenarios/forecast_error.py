"""Error de los pronósticos archivados frente a ERA5, por día de antelación.

Lee los parquet de scripts/01_download_forecast_archive.py. Con ellos se calibra la perturbación
de ERA5 que simula un pronóstico real en 2010-2013 (docs/data/gaps.md, G9).

Ejecutar con ``python -m src.scenarios.forecast_error`` para ver el resumen de cada modelo.
"""
from pathlib import Path

import numpy as np
import pandas as pd

WEATHER_DIR = Path(__file__).resolve().parents[2] / "data" / "weather"
ERA5_PATH = WEATHER_DIR / "era5_sydney_recent.parquet"
LEADS = tuple(range(1, 8))
LOCAL_TZ = "Australia/Sydney"
MIN_HOURS = 23  # Un día local tiene 23, 24 o 25 horas por el cambio de horario


def archive_path(model):
    return WEATHER_DIR / f"forecast_archive_{model}_sydney.parquet"


def load_parquet(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró {path}. Ejecutar antes: python scripts/01_download_forecast_archive.py")
    return pd.read_parquet(path)


def local_day(index):
    """Día local de cada hora; la marca es el final de la hora, así que el día es el de su inicio."""
    return (index.tz_convert(LOCAL_TZ) - pd.Timedelta(hours=1)).normalize().tz_localize(None)


def daily_mean(series):
    """Media por día local; NaN en los días con horas faltantes."""
    series = series.dropna()
    days = local_day(series.index)
    grouped = series.groupby(days)
    return grouped.mean().where(grouped.size() >= MIN_HOURS)


def daily_errors(archive, era5, variable, leads=LEADS):
    """Pronóstico menos ERA5 de la media diaria, con una columna por antelación (1 a 7 días)."""
    truth = daily_mean(era5[variable])
    errors = {}
    for lead in leads:
        forecast = daily_mean(archive[f"{variable}_previous_day{lead}"])
        errors[lead] = (forecast - truth).dropna()
    return pd.DataFrame(errors)


def error_summary(archive, era5, variable, leads=LEADS):
    """Sesgo, MAE, RMSE, correlación con ERA5 y autocorrelación del error de un día al siguiente."""
    truth = daily_mean(era5[variable])
    errors = daily_errors(archive, era5, variable, leads)
    rows = {}
    for lead in errors.columns:
        error = errors[lead].dropna()
        forecast = daily_mean(archive[f"{variable}_previous_day{lead}"])
        rows[lead] = {
            "days": len(error),
            "bias": error.mean(),
            "mae": error.abs().mean(),
            "rmse": float(np.sqrt((error ** 2).mean())),
            "corr": forecast.corr(truth),
            "autocorr_1d": error.autocorr(lag=1),
        }
    return pd.DataFrame(rows).T.rename_axis("lead_day")


if __name__ == "__main__":
    era5 = load_parquet(ERA5_PATH)
    for model_name in ("ecmwf_ifs025", "gfs_seamless"):
        if not archive_path(model_name).is_file():
            continue
        model_archive = load_parquet(archive_path(model_name))
        for var in ("shortwave_radiation", "cloud_cover", "temperature_2m"):
            print(f"\n{model_name} | {var} (media diaria, error = pronóstico - ERA5)")
            print(error_summary(model_archive, era5, var).round(3).to_string())
