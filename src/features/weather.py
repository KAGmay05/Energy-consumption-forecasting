"""Variables de clima de cada hora a partir de la temperatura de ERA5 (docs/modelado/decisiones.md, pregunta 10).

Las usan los modelos que reciben el clima de la hora pronosticada. ERA5 es el tiempo que realmente
hizo, así que equivale a un pronóstico meteorológico perfecto (G9).

- temp: temperatura de la hora.
- temp_media_dia y temp_max_dia: media y máxima del día local.
- grados_frio y grados_calor: grados por debajo de COLD_C y por encima de HOT_C (EDA 5.1).
- humedad y humedad_media_dia: humedad relativa de la hora y media del día, si se pasa la humedad.
  No entran en la primera versión de LightGBM (resultados.md, sección 1.5).
- temp_media_168h: media de las 168 horas que terminan en cada marca. En un origen solo usa horas
  anteriores, así que sirve para comparar el día pronosticado con la semana previa.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.calendar import local_date

WEATHER_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "era5_processed.parquet"
# ERA5 anterior a los datos de consumo, para el clima normal (scripts/01_download_climatology.py)
CLIMATOLOGY_PATH = Path(__file__).resolve().parents[2] / "data" / "weather" / "era5_sydney_1981_2010.parquet"
CLIMATOLOGY_END = pd.Timestamp("2010-07-01", tz="UTC")
COLD_C = 17.0
HOT_C = 23.0
TEMPERATURE_HISTORY_HOURS = 168
WEATHER_FEATURES = ["temp", "temp_media_dia", "temp_max_dia", "grados_frio", "grados_calor"]
HUMIDITY_FEATURES = ["humedad", "humedad_media_dia"]


def load_temperature(path=WEATHER_PATH):
    """Temperatura horaria de ERA5 procesado, indexada por la marca UTC, con zona, del final de cada hora."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró {path}. Ejecutar antes: python -m src.preprocessing.weather")
    return pd.read_parquet(path, columns=["temperature_2m"])["temperature_2m"]


def load_climatology_temperature(path=CLIMATOLOGY_PATH):
    """Temperatura horaria de ERA5 de 1981 a junio de 2010, anterior a todos los datos de consumo."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró {path}. Descargarlo antes (docs/data/MANIFEST.md): "
                                "python -m scripts.01_download_climatology")
    temperature = pd.read_parquet(path, columns=["temperature_2m"])["temperature_2m"]
    if temperature.index.max() >= CLIMATOLOGY_END:
        raise ValueError("El clima normal no puede incluir días del periodo de los datos de consumo")
    return temperature


def weather_features(temperature, humidity=None):
    """Variables de clima de cada hora a partir de la temperatura horaria de ERA5.

    temperature es una Series indexada por la marca UTC, con zona, del final de cada hora; humidity,
    si se pasa, la humedad relativa con el mismo índice. El resultado está indexado por la misma marca
    en UTC sin zona, como ForecastGrid.target_utc.
    """
    days = np.asarray(local_date(temperature.index))
    by_day = temperature.groupby(days)
    frame = pd.DataFrame({
        "temp": temperature.to_numpy(),
        "temp_media_dia": by_day.transform("mean").to_numpy(),
        "temp_max_dia": by_day.transform("max").to_numpy(),
    }, index=pd.DatetimeIndex(temperature.index).tz_convert(None))
    frame["grados_frio"] = (COLD_C - frame["temp"]).clip(lower=0)
    frame["grados_calor"] = (frame["temp"] - HOT_C).clip(lower=0)
    # Media de las 168 horas que terminan en cada marca: en un origen, solo usa horas anteriores.
    frame["temp_media_168h"] = frame["temp"].rolling(TEMPERATURE_HISTORY_HOURS).mean()
    columns = [*WEATHER_FEATURES, "temp_media_168h"]
    if humidity is not None:
        frame["humedad"] = humidity.to_numpy()
        frame["humedad_media_dia"] = humidity.groupby(days).transform("mean").to_numpy()
        columns += HUMIDITY_FEATURES
    return frame[columns]


def load_weather_features(path=WEATHER_PATH):
    """Lee ERA5 procesado y devuelve weather_features, con la humedad."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró {path}. Ejecutar antes: python -m src.preprocessing.weather")
    era5 = pd.read_parquet(path, columns=["temperature_2m", "relative_humidity_2m"])
    return weather_features(era5["temperature_2m"], era5["relative_humidity_2m"])
