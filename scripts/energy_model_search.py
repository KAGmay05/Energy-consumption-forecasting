"""Elige la configuración del modelo de semanas y meses en el pliegue de validación.

Prueba todas las combinaciones de WEIGHTS y WINDOWS con las tres variantes de clima, y ordena por el
error medio de las ocho antelaciones (cada una, mediana de los hogares). Como la configuración se
elige y se mide en el mismo año, da también el error con validación cruzada por hogares: se elige con cuatro de cinco
grupos de hogares y se mide en el quinto. Eso detecta si la elección depende de los hogares, pero no
si depende del año, que solo se sabe con el test.

Variantes de clima: sin corregir por la época, con el clima de las mismas fechas del año anterior y
con el clima normal de 1981 a 2010.

    python -m scripts.energy_model_search
"""
from itertools import product

import numpy as np
import pandas as pd

from src.evaluation.metrics import energy_scale
from src.evaluation.panel import load_panel
from src.evaluation.runner import RESULTS_DIR
from src.evaluation.splits import VALIDATION
from src.features.weather import load_climatology_temperature, load_temperature
from src.models.energy_baselines import (
    BLOCK_DAYS, LEADS, block_forecasts, block_starts, daily_energy, estimated_cl_days,
)
from src.models.energy_model import Config, EnergyModel, blend, daily_degrees, household_groups, normal_degrees

WEIGHTS = list(product((0.6, 0.7, 0.8, 0.9, 1.0), (45.0, 60.0, 90.0, 120.0, 180.0)))  # (w0, tau)
WINDOWS = list(product((7, 14, 28, 42, 56), (14, 28, 42)))                          # (recent_days, smooth_days)
CV_FILE = "busqueda_energia_validacion_cruzada.parquet"


def household_errors(model, real, length, scale, seasonal):
    """Error absoluto medio de cada hogar, en %: (combinaciones, antelaciones, hogares), y las combinaciones."""
    starts = block_starts(model.days, VALIDATION, length)
    configs = [Config(w0, tau, recent, smooth, seasonal) for recent, smooth in WINDOWS for w0, tau in WEIGHTS]
    errors = np.empty((len(configs), len(LEADS), len(scale)))
    for j, lead in enumerate(LEADS):
        estimates = {}
        for i, config in enumerate(configs):
            windows = (config.recent_days, config.smooth_days)
            if windows not in estimates:
                estimates[windows] = model.estimates(starts, lead, length, config)
            predicted = length * blend(*estimates[windows], config.weight(lead))
            errors[i, j] = 100 * np.nanmean(np.abs(predicted - real), axis=1) / (length * scale)
    return errors, configs


def cross_validated(errors, groups):
    """Error por antelación cuando cada grupo de hogares usa la configuración elegida con los demás."""
    chosen = np.empty(errors.shape[1:])
    for group in np.unique(groups):
        others = groups != group
        best = np.median(errors[:, :, others], axis=2).mean(axis=1).argmin()
        chosen[:, ~others] = errors[best][:, ~others]
    return np.median(chosen, axis=1)


def main():
    panel = load_panel()
    energy, days = daily_energy(panel)
    target = np.where(estimated_cl_days(panel), np.nan, energy)
    scale = energy_scale(panel, VALIDATION)
    degrees = daily_degrees(load_temperature(), days)
    variants = {"sin ajuste": (False, None), "clima del año anterior": (True, None),
                "clima normal 1981-2010": (True, normal_degrees(load_climatology_temperature(), days))}

    groups = household_groups(len(scale))
    tables, summary = [], []
    for block, length in BLOCK_DAYS.items():
        real, _ = block_forecasts(energy, days, VALIDATION, length, 0, target)
        for variant, (seasonal, normals) in variants.items():
            model = EnergyModel(energy, days, degrees, normals)
            errors, configs = household_errors(model, real, length, scale, seasonal)
            by_lead = np.median(errors, axis=2)
            table = pd.DataFrame(by_lead, columns=[str(lead) for lead in LEADS])
            table.insert(0, "media", by_lead.mean(axis=1))
            for name in ("smooth_days", "recent_days", "tau", "w0"):
                table.insert(0, name, [getattr(config, name) for config in configs])
            table.insert(0, "variante", variant)
            table.insert(0, "bloque", block)
            tables.append(table)
            cv = cross_validated(errors, groups)
            summary.append({"bloque": block, "variante": variant, "media": cv.mean(), **dict(zip(LEADS, cv))})

    table = pd.concat(tables, ignore_index=True).sort_values(["bloque", "media"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "busqueda_energia_validacion.parquet"
    table.to_parquet(path, index=False)
    cv_table = pd.DataFrame(summary).rename(columns=str)
    cv_table.to_parquet(RESULTS_DIR / CV_FILE, index=False)
    pd.set_option("display.width", 200)
    for block in BLOCK_DAYS:
        print(f"\n{block}: las mejores combinaciones de cada variante, error en %")
        best = table[table["bloque"] == block].groupby("variante", sort=False).head(4)
        print(best.drop(columns="bloque").round(2).to_string(index=False))
    print("\nCon validación cruzada por hogares:")
    print(cv_table.round(2).to_string(index=False))
    print(f"\nGuardado: {path}")


if __name__ == "__main__":
    main()
