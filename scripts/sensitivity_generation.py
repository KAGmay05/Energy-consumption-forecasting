"""Sensibilidad de la FV a inclinación, azimut y pérdidas, solo con 2010-11.

    python -m scripts.sensitivity_generation
"""
from dataclasses import replace
from itertools import product

import pandas as pd

from scripts.validate_generation import MIN_DAYS, SEASONS
from src.evaluation.panel import load_panel
from src.generation.config import DEFAULT_CONFIG
from src.generation.matrix import load_capacities, load_weather, pv_matrix
from src.generation.pv import specific_yield
from src.generation.validation import (clear_days, home_metrics, hours_in_days,
                                       local_day_ids, clean_generation)

TILTS = (10, 15, 20, 30)  # 30°: el supuesto a priori
DC_LOSSES = (0.14, 0.18, 0.22)
AZIMUTHS = (45, 90, 270, 315)  # pvlib: 0 = norte, 90 = este, 270 = oeste
# Inclinación y pérdidas al norte, y los demás azimuts con la configuración elegida (10°, 14 %).
CONFIGS = [*((tilt, 0, losses) for tilt, losses in product(TILTS, DC_LOSSES)),
           *((10, azimuth, 0.14) for azimuth in AZIMUTHS)]
CALIBRATION_YEAR = 2011  # año julio-junio que termina en 2011


def evaluate(pv, gg, capacities, hours, day_keys):
    metrics = home_metrics(pv, gg, capacities, hours, day_keys)
    valid = metrics[metrics["n_days"] >= MIN_DAYS]
    return valid["bias_pct"].median(), valid["nrmse"].median()


def main():
    panel = load_panel(columns=("demand_kwh", "gg_kwh", "gg_unreliable"))
    capacities = load_capacities(panel.customers)
    weather = load_weather()

    days = local_day_ids(panel.timestamps)
    day_keys = days.to_numpy()
    in_year = (days + pd.DateOffset(months=6)).year.to_numpy() == CALIBRATION_YEAR
    seasons = days.month.to_series().map(SEASONS).to_numpy()
    clear = hours_in_days(clear_days(weather), panel.timestamps) & in_year

    rows = []
    for tilt, azimuth, losses in CONFIGS:
        config = replace(DEFAULT_CONFIG, surface_tilt=tilt, surface_azimuth=azimuth, dc_losses=losses)
        pv = pv_matrix(panel, specific_yield(weather, config), capacities)
        gg = clean_generation(panel, pv)
        bias, nrmse = evaluate(pv, gg, capacities, clear, day_keys)
        summer, _ = evaluate(pv, gg, capacities, in_year & (seasons == "verano"), day_keys)
        winter, _ = evaluate(pv, gg, capacities, in_year & (seasons == "invierno"), day_keys)
        all_days, _ = evaluate(pv, gg, capacities, in_year, day_keys)
        rows.append({"inclinacion": tilt, "azimut": azimuth, "perdidas": losses,
                     "sesgo_despejados": bias, "sesgo_todos": all_days,
                     "sesgo_verano_todos": summer, "sesgo_invierno_todos": winter,
                     "brecha": winter - summer, "nrmse": nrmse})
        print(f"Listo: {tilt}°, azimut {azimuth}, pérdidas {losses}", flush=True)

    table = pd.DataFrame(rows).sort_values("nrmse")
    print("\nSensibilidad con 2010-11 (sesgo mediano en %, nRMSE sobre capacidad)")
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()