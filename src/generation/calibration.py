"""Factor por hogar entre GG y la FV física (docs/modelado/generacion.md).

Se estima con todos los días de 2010-11, antes de los años de validación y prueba:

    python -m src.generation.calibration
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.generation.validation import (anomalous_generation_mask, daily_totals,
                                       local_day_ids, masked_generation)

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
FACTORS_PATH = PROCESSED_DIR / "pv_home_factors.parquet"
CALIBRATION_FIRST_DAY = pd.Timestamp("2010-07-01")
CALIBRATION_LAST_DAY = pd.Timestamp("2011-06-30")
MIN_DAYS = 20


def home_factors(pv, gg, hours, day_keys, min_days=MIN_DAYS):
    """Cociente GG / FV por hogar en las horas elegidas; 1 si hay pocos días válidos."""
    gg_selected = np.where(hours[None, :], gg, np.nan)
    pv_selected = np.where(np.isfinite(gg_selected), pv, np.nan)
    gg_days = daily_totals(gg_selected, day_keys)
    pv_days = daily_totals(pv_selected, day_keys)
    factors = (gg_days.sum() / pv_days.sum()).to_numpy()
    n_days = gg_days.count().to_numpy()
    calibrated = (n_days >= min_days) & np.isfinite(factors)
    return pd.DataFrame({"factor": np.where(calibrated, factors, 1.0),
                         "n_days": n_days, "calibrated": calibrated})


def estimate_home_factors(panel, pv):
    """Factores de cada hogar con GG de 2010-11, sin sus meses anómalos."""
    days = local_day_ids(panel.timestamps)
    month_keys = days.strftime("%Y-%m").to_numpy()
    hours = np.asarray((days >= CALIBRATION_FIRST_DAY) & (days <= CALIBRATION_LAST_DAY))
    gg = masked_generation(panel)
    anomalous = anomalous_generation_mask(pv, gg, month_keys, reference=np.unique(month_keys[hours]))
    table = home_factors(pv, np.where(anomalous, np.nan, gg), hours, days.to_numpy())
    table.index = pd.Index(panel.customers, name="customer")
    return table


def save_home_factors(table, path=FACTORS_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path)


def load_home_factors(customers, path=FACTORS_PATH):
    """Factor de cada hogar, en el orden de customers."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró {path}. Ejecutar antes: python -m src.generation.calibration")
    factors = pd.read_parquet(path)["factor"].reindex(customers)
    if factors.isna().any():
        raise ValueError("Faltan los factores de algunos hogares")
    return factors.to_numpy(dtype=float)


if __name__ == "__main__":
    from src.evaluation.panel import load_panel
    from src.generation.matrix import load_pv_matrix

    panel = load_panel(columns=("gg_kwh", "gg_unreliable"))
    table = estimate_home_factors(panel, load_pv_matrix(panel))
    save_home_factors(table)
    print(f"Guardado: {FACTORS_PATH}")
    print(f"Hogares calibrados: {int(table['calibrated'].sum())} de {len(table)}")
    print("Factor (percentiles 5/25/50/75/95):")
    print(table.loc[table["calibrated"], "factor"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3).to_string())