"""Descarga ERA5 de Sídney del 1 de enero de 1981 al 30 de junio de 2010, para tener el clima normal.

Es el mismo punto, las mismas variables y la misma fuente que scripts/00_download_weather.py, para
los años anteriores a los datos de consumo. Como termina antes de que empiecen, se puede usar en
cualquier pliegue sin ver el futuro.

El archivo descargado queda congelado: su SHA-256 está en docs/data/MANIFEST.md. Volver a ejecutar el
script puede dar valores algo distintos si Open-Meteo cambia su ERA5, así que no sobrescribe el
archivo si ya existe.

    python -m scripts.01_download_climatology
"""
import hashlib
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
LAT, LON = -33.8688, 151.2093  # Sydney CBD
START, END = pd.Timestamp("1981-01-01"), pd.Timestamp("2010-06-30")
YEARS_PER_REQUEST = 1
VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "cloud_cover",
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
    "wind_speed_10m",
    "surface_pressure",
]
OUT = Path(__file__).resolve().parents[1] / "data" / "weather" / "era5_sydney_1981_2010.parquet"


def download(first_day, last_day, attempts=5):
    """Pide un tramo a Open-Meteo. Repite si se corta la conexión o si hay que esperar por el límite de peticiones."""
    params = {"latitude": LAT, "longitude": LON, "start_date": f"{first_day:%Y-%m-%d}",
              "end_date": f"{last_day:%Y-%m-%d}", "hourly": ",".join(VARIABLES), "models": "era5", "timezone": "UTC"}
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(URL, params=params, timeout=180)
            if response.status_code != 429 or attempt == attempts:
                break
            reason, wait = "límite de peticiones de Open-Meteo", 60
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            if attempt == attempts:
                raise
            reason, wait = "conexión cortada", 5
        print(f"{first_day:%Y-%m-%d}: {reason}, nueva prueba en {wait} s")
        time.sleep(wait)
    response.raise_for_status()
    data = response.json()
    if "hourly" not in data:
        raise RuntimeError(f"Respuesta inesperada: {data.get('reason', data)}")
    table = pd.DataFrame(data["hourly"])
    table["time"] = pd.to_datetime(table["time"], utc=True)
    return table.set_index("time")


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} ya existe y está congelado: borrarlo a mano si hay que volver a descargarlo")
    parts, first_day = [], START
    while first_day <= END:
        last_day = min(first_day + pd.DateOffset(years=YEARS_PER_REQUEST) - pd.Timedelta(days=1), END)
        parts.append(download(first_day, last_day))
        print(f"Descargado: {first_day:%Y-%m-%d} a {last_day:%Y-%m-%d}, {len(parts[-1])} horas")
        first_day = last_day + pd.Timedelta(days=1)
    data = pd.concat(parts).sort_index()

    expected = pd.date_range(START, END + pd.Timedelta(hours=23), freq="h", tz="UTC")
    if not data.index.equals(pd.DatetimeIndex(expected, name="time")):
        raise RuntimeError("Faltan horas o hay horas repetidas")
    if list(data.columns) != VARIABLES or data.isna().any().any():
        raise RuntimeError(f"Columnas o nulos inesperados:\n{data.isna().sum()}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(OUT)
    print(f"Guardado: {OUT} ({len(data)} horas)")
    print(f"SHA-256: {hashlib.sha256(OUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
