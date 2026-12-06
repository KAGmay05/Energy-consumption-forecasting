"""Experimento: factor por hogar con los días despejados o con todos los días (docs/modelado/generacion.md, 4.3).

El factor se estima con GG de 2010-11 y se evalúa en 2011-12 (validación) y 2012-13 (test), con la
misma limpieza que el resto: para el factor, los meses anómalos se buscan frente a la mediana de
2010-11, como en src/generation/calibration.py; para evaluar, frente a la de todos los meses, como en
scripts/validate_generation.py. La variante "factor todos" es la matriz calibrada.

    python -m scripts.calibration_experiment
"""
import numpy as np
import pandas as pd

from scripts.validate_generation import summarize
from src.evaluation.panel import load_panel
from src.generation.calibration import home_factors
from src.generation.matrix import load_capacities, load_pv_matrix, load_weather
from src.generation.validation import (anomalous_generation_mask, clean_generation, clear_days,
                                       home_metrics, hours_in_days, local_day_ids, masked_generation)

CALIBRATION_YEAR = 2011  # año julio-junio que termina en 2011
YEAR_LABELS = {2012: "2011-12 (validación)", 2013: "2012-13 (test)"}


def main():
    panel = load_panel(columns=("demand_kwh", "gg_kwh", "gg_unreliable"))
    pv = load_pv_matrix(panel)
    capacities = load_capacities(panel.customers)

    days = local_day_ids(panel.timestamps)
    day_keys = days.to_numpy()
    month_keys = days.strftime("%Y-%m").to_numpy()
    years = (days + pd.DateOffset(months=6)).year.to_numpy()
    fit_hours = years == CALIBRATION_YEAR
    raw = masked_generation(panel)
    gg_fit = np.where(anomalous_generation_mask(pv, raw, month_keys, reference=np.unique(month_keys[fit_hours])),
                      np.nan, raw)
    gg = clean_generation(panel, pv)
    clear_hours = hours_in_days(clear_days(load_weather()), panel.timestamps)
    all_hours = np.ones_like(clear_hours)

    variants = {"sin factor": np.ones(len(capacities))}
    for name, hours in (("factor despejados", clear_hours), ("factor todos", all_hours)):
        table = home_factors(pv, gg_fit, hours & fit_hours, day_keys)
        factors, enough = table["factor"].to_numpy(), table["calibrated"].to_numpy()
        variants[name] = factors
        percentiles = pd.Series(factors[enough]).quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3).tolist()
        print(f"{name}: {int(enough.sum())} hogares, percentiles 5/25/50/75/95: {percentiles}")

    rows = {}
    for label, factors in variants.items():
        matrix = pv * factors[:, None]
        for year, year_label in YEAR_LABELS.items():
            for kind, base in (("despejados", clear_hours), ("todos", all_hours)):
                rows[(label, year_label, kind)] = summarize(
                    home_metrics(matrix, gg, capacities, base & (years == year), day_keys))
    print("\nAños posteriores a la calibración")
    print(pd.DataFrame(rows).T.round(2).to_string())


if __name__ == "__main__":
    main()
