"""Descarga ERA5 de Sídney de 1991 a junio de 2010, anterior al periodo de Ausgrid.

Sirve para ajustar la climatología de los escenarios de clima (docs/data/gaps.md, G9 y G10) con unos
19 años y sin usar ningún dato de los periodos de ajuste o evaluación de los pliegues.

Uso:

    python scripts/02_download_era5_climatology.py

Guarda data/weather/era5_sydney_1991_2010.parquet.
"""
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
LAT, LON = -33.8688, 151.2093  # Mismo punto que el resto de ERA5
FIRST_YEAR, LAST_DAY = 1991, "2010-06-30"
VARIABLES = ["shortwave_radiation", "temperature_2m"]
OUT = Path("data/weather/era5_sydney_1991_2010.parquet")


def get_json(params, retries=5):
    """GET con reintentos si el servidor limita la tasa o falla."""
    for attempt in range(retries):
        resp = requests.get(URL, params=params, timeout=120)
        if resp.status_code == 400:
            raise RuntimeError(f"Petición rechazada: {resp.json().get('reason', resp.text)}")
        if resp.status_code == 429 or resp.status_code >= 500:
            time.sleep(10 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"Sin respuesta tras {retries} intentos")


def main():
    frames = []
    for year in range(FIRST_YEAR, 2011):
        last = min(pd.Timestamp(f"{year}-12-31"), pd.Timestamp(LAST_DAY)).strftime("%Y-%m-%d")
        print(f"  {year}")
        payload = get_json({
            "latitude": LAT, "longitude": LON, "start_date": f"{year}-01-01", "end_date": last,
            "hourly": ",".join(VARIABLES), "models": "era5", "timezone": "UTC",
        })
        if "hourly" not in payload:
            raise RuntimeError(f"Respuesta inesperada: {payload.get('reason', payload)}")
        frame = pd.DataFrame(payload["hourly"])
        frame["time"] = pd.to_datetime(frame["time"], utc=True)
        frames.append(frame.set_index("time").sort_index())
        time.sleep(1)
    data = pd.concat(frames)
    if not data.index.is_unique:
        raise RuntimeError("Hay marcas de tiempo duplicadas")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(OUT)
    print(f"{OUT}: {len(data):,} filas, {data.index.min()} -> {data.index.max()}")
    print((data.notna().mean() * 100).round(2).rename("% con dato").to_string())


if __name__ == "__main__":
    main()
