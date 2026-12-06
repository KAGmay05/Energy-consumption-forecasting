"""Matriz FV de los hogares (docs/modelado/generacion.md, sección 1).

Generar el rendimiento y guardarlo:

    python -m src.generation.matrix
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.panel import DATA_PATH, load_panel
from src.generation.pv import specific_yield
from src.generation.calibration import load_home_factors

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
WEATHER_PATH = PROCESSED_DIR / "era5_processed.parquet"
YIELD_PATH = PROCESSED_DIR / "pv_specific_yield.parquet"
YIELD_COLUMN = "specific_yield_kwh_per_kwp"


def load_weather(path=WEATHER_PATH):
    """Lee ERA5 procesado, con el índice en UTC y el viento en m/s."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró {path}. Ejecutar antes: python -m src.preprocessing.weather")
    return pd.read_parquet(path)


def load_capacities(customers, path=DATA_PATH):
    """Capacidad instalada (kWp) de cada hogar, en el orden de customers."""
    data = pd.read_parquet(path, columns=["customer", "generator_capacity_kwp"]).drop_duplicates()
    if data["customer"].duplicated().any():
        raise ValueError("Hay hogares con más de una capacidad")
    capacities = data.set_index("customer")["generator_capacity_kwp"].reindex(customers)
    if capacities.isna().any():
        raise ValueError("Faltan las capacidades de algunos hogares")
    return capacities.to_numpy(dtype=float)


def pv_matrix(panel, yield_kwh_per_kwp, capacities_kwp):
    """Generación FV en kWh por hora: matriz (hogares, horas) alineada con el panel."""
    hourly = yield_kwh_per_kwp.reindex(panel.timestamps)
    if hourly.isna().any():
        raise ValueError(f"El clima no cubre {int(hourly.isna().sum())} horas del panel")
    capacities = np.asarray(capacities_kwp, dtype=float)
    if capacities.shape != panel.customers.shape:
        raise ValueError("Debe haber una capacidad por hogar")
    return np.outer(capacities, hourly.to_numpy())


def save_specific_yield(yield_kwh_per_kwp, path=YIELD_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    yield_kwh_per_kwp.rename(YIELD_COLUMN).to_frame().to_parquet(path)


def load_specific_yield(path=YIELD_PATH):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró {path}. Ejecutar antes: python -m src.generation.matrix")
    return pd.read_parquet(path)[YIELD_COLUMN]


def load_pv_matrix(panel, yield_path=YIELD_PATH, data_path=DATA_PATH, calibrated=False):
    """Matriz FV de un panel; calibrated=True aplica el factor por hogar estimado con GG de 2010-11."""
    matrix = pv_matrix(panel, load_specific_yield(yield_path), load_capacities(panel.customers, data_path))
    if calibrated:
        matrix = matrix * load_home_factors(panel.customers)[:, None]
    return matrix


if __name__ == "__main__":
    hourly_yield = specific_yield(load_weather())
    save_specific_yield(hourly_yield)
    print(f"Guardado: {YIELD_PATH} ({len(hourly_yield):,} horas)")
    print("Rendimiento por año, de julio a junio (kWh/kWp):")
    print(hourly_yield.resample("YS-JUL").sum().round(0).to_string())

    panel = load_panel(columns=("demand_kwh",))
    matrix = load_pv_matrix(panel)
    print(f"Matriz FV: {matrix.shape}, mismo tamaño que demand_kwh: {matrix.shape == panel['demand_kwh'].shape}")
    print(f"Celdas vacías: {int(np.isnan(matrix).sum())} | máximo: {matrix.max():.2f} kWh/h")