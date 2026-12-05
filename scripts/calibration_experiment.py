"""Experimento: factor por hogar estimado con GG de 2010-11 y evaluado en 2011-13.

    python -m scripts.calibration_experiment
"""
import numpy as np
import pandas as pd

from scripts.validate_generation import summarize
from src.evaluation.panel import load_panel
from src.generation.calibration import home_factors
from src.generation.matrix import load_capacities, load_pv_matrix, load_weather
from src.generation.validation import (clear_days, home_metrics, hours_in_days,
                                       local_day_ids, masked_generation)

CALIBRATION_YEAR = 2011  # año julio-junio que termina en 2011


def main():
    panel = load_panel(columns=("demand_kwh", "gg_kwh", "gg_unreliable"))
    pv = load_pv_matrix(panel)
    capacities = load_capacities(panel.customers)
    gg = masked_generation(panel)

    days = local_day_ids(panel.timestamps)
    day_keys = days.to_numpy()
    years = (days + pd.DateOffset(months=6)).year.to_numpy()
    clear_hours = hours_in_days(clear_days(load_weather()), panel.timestamps)
    all_hours = np.ones_like(clear_hours)

    variants = {"sin factor": np.ones(len(capacities))}
    for name, hours in (("factor despejados", clear_hours), ("factor todos", all_hours)):
        table = home_factors(pv, gg, hours & (years == CALIBRATION_YEAR), day_keys)
        factors, enough = table["factor"].to_numpy(), table["calibrated"].to_numpy()
        variants[name] = factors
        percentiles = pd.Series(factors[enough]).quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3).tolist()
        print(f"{name}: {int(enough.sum())} hogares, percentiles 5/25/50/75/95: {percentiles}")

    rows = {}
    for label, factors in variants.items():
        matrix = pv * factors[:, None]
        for year in (2012, 2013):
            for kind, base in (("despejados", clear_hours), ("todos", all_hours)):
                rows[(label, year, kind)] = summarize(
                    home_metrics(matrix, gg, capacities, base & (years == year), day_keys))
    print("\nSolo los años de validación (2012 y 2013)")
    print(pd.DataFrame(rows).T.round(2).to_string())


if __name__ == "__main__":
    main()