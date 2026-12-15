"""Descarga pronósticos archivados (Previous Runs API) y ERA5 reciente de Sídney.

Sirve para medir el error de un pronóstico real por antelación (de 1 a 7 días) y aplicarlo a
2010-2013, donde no hay pronósticos guardados (docs/data/gaps.md, G9). La Previous Runs API solo
tiene datos desde 2024, así que el error medido es el de los modelos actuales.

Uso:

    python scripts/01_download_forecast_archive.py

Guarda en data/weather/ un parquet por modelo y uno de ERA5 con el mismo periodo.
"""
import time
from pathlib import Path

import pandas as pd
import requests

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"
LAT, LON = -33.8688, 151.2093  # Mismo punto que ERA5 de 2010-2013
START, END = "2024-01-01", "2026-11-30"
MODELS = ["ecmwf_ifs025", "gfs_seamless"]
VARIABLES = ["shortwave_radiation", "temperature_2m", "cloud_cover"]
LEADS = range(1, 8)
CHUNK_MONTHS = 3
OUT_DIR = Path("data/weather")


def get_json(url, params, retries=5):
    """GET con reintentos si el servidor limita la tasa o falla."""
    for attempt in range(retries):
        resp = requests.get(url, params=params, timeout=120)
        if resp.status_code == 400:
            raise RuntimeError(f"Petición rechazada: {resp.json().get('reason', resp.text)}")
        if resp.status_code == 429 or resp.status_code >= 500:
            time.sleep(10 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"Sin respuesta tras {retries} intentos: {url}")


def date_chunks(start, end, months=CHUNK_MONTHS):
    """Tramos (inicio, fin) de unos meses, con ambos extremos incluidos."""
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    while first <= last:
        stop = min(first + pd.DateOffset(months=months) - pd.Timedelta(days=1), last)
        yield first.strftime("%Y-%m-%d"), stop.strftime("%Y-%m-%d")
        first = stop + pd.Timedelta(days=1)


def to_frame(payload, model=None):
    """Convierte la respuesta en un DataFrame horario en UTC; quita el sufijo del modelo si lo hay."""
    if "hourly" not in payload:
        raise RuntimeError(f"Respuesta inesperada: {payload.get('reason', payload)}")
    frame = pd.DataFrame(payload["hourly"])
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    frame = frame.set_index("time").sort_index()
    if model is not None:
        frame.columns = [c.removesuffix(f"_{model}") for c in frame.columns]
    return frame


def forecast_variables():
    names = []
    for variable in VARIABLES:
        names.append(variable)
        names += [f"{variable}_previous_day{n}" for n in LEADS]
    return names


def download(url, hourly, model=None):
    frames = []
    for first, last in date_chunks(START, END):
        params = {
            "latitude": LAT, "longitude": LON, "start_date": first, "end_date": last,
            "hourly": ",".join(hourly), "timezone": "UTC",
        }
        params["models"] = model if model else "era5"
        print(f"  {first} -> {last}")
        frames.append(to_frame(get_json(url, params), model))
        time.sleep(1)
    frame = pd.concat(frames)
    if not frame.index.is_unique:
        raise RuntimeError("Hay marcas de tiempo duplicadas")
    return frame


def report(name, frame):
    print(f"{name}: {len(frame):,} filas, {frame.index.min()} -> {frame.index.max()}")
    print((frame.notna().mean() * 100).round(1).rename("% con dato").to_string())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("ERA5")
    era5 = download(ERA5_URL, VARIABLES)
    era5.to_parquet(OUT_DIR / "era5_sydney_recent.parquet")
    report("era5", era5)
    for model in MODELS:
        print(model)
        archive = download(PREVIOUS_RUNS_URL, forecast_variables(), model)
        archive.to_parquet(OUT_DIR / f"forecast_archive_{model}_sydney.parquet")
        report(model, archive)


if __name__ == "__main__":
    main()
