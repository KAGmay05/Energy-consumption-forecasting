"""Simulación de referencia de la batería con el consumo real.

Es la simulación con la que se comparan los pronósticos (métrica de cadena, src/simulation/chain.py):
consumo medido (demand_kwh) y generación de pvlib, la matriz calibrada de src/generation/matrix.py.
Cada pliegue se dimensiona solo con su periodo de ajuste. La simulación recorre todas las horas
desde julio de 2010 con la batería llena al empezar, y los resultados se resumen para el periodo
evaluado. Los parámetros son los de REAL_DATA_CONFIG (notebooks/simulation/battery_parameters.ipynb).

Si no se pasa una matriz de generación, se usa la generación medida (gg_kwh), sin los hogares ni
las horas con generación no fiable. Así se hizo la primera simulación, antes de tener pvlib.

Ejecutar con ``python -m src.simulation.real_data`` para guardar los resultados diarios de
validación y test, con pvlib, en data/results/battery/.
"""
from pathlib import Path

import numpy as np

from src.evaluation.panel import DATA_PATH, Panel, load_panel
from src.evaluation.splits import FOLDS, Fold
from src.features.calendar import local_date
from src.simulation.battery import (
    BatteryConfig,
    fit_hours,
    simulate_households,
    size_households,
    summarize_daily,
)

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "results" / "battery"
REAL_DATA_CONFIG = BatteryConfig(pv_factor=2.0, battery_days=2.0)


def measured_generation(panel: Panel, fold: Fold):
    """Generación medida sin las horas no fiables, y los hogares que se pueden dimensionar con ella.

    Se excluyen los hogares sin ninguna hora de consumo y generación fiables en el periodo de ajuste.
    """
    demand = panel["demand_kwh"]
    generation = panel["gg_kwh"].copy()
    unreliable = panel["gg_unreliable"]
    fit_mask = fit_hours(panel.timestamps, fold)
    reliable_fit = fit_mask[None, :] & ~unreliable & np.isfinite(demand) & np.isfinite(generation)
    keep = reliable_fit.any(axis=1)
    if not keep.any():
        raise ValueError(f"No hay hogares con demanda y GG fiables para ajustar {fold.name}")
    generation[unreliable] = np.nan
    return generation, keep


def simulate_real_fold_hourly(panel: Panel, fold: Fold, config=REAL_DATA_CONFIG, generation=None):
    """Simula con el consumo real y devuelve los hogares simulados y el resultado hora a hora.

    generation es una matriz hogar × hora alineada con el panel, como la de pvlib. Si es None se
    usa la generación medida (measured_generation). El resultado cubre todas las horas del panel;
    simulate_real_fold lo resume por día y lo recorta al periodo evaluado.
    """
    demand = panel["demand_kwh"]
    if generation is None:
        generation, keep = measured_generation(panel, fold)
    else:
        generation = np.asarray(generation, dtype=float)
        if generation.shape != demand.shape:
            raise ValueError("La generación debe tener la misma forma que demand_kwh")
        keep = np.ones(len(panel.customers), dtype=bool)

    fit_mask = fit_hours(panel.timestamps, fold)
    sizing = size_households(demand[keep], generation[keep], fit_mask, config)
    result = simulate_households(demand[keep], generation[keep], sizing, config=config)
    return panel.customers[keep], result


def simulate_real_fold(panel: Panel, fold: Fold, config=REAL_DATA_CONFIG, generation=None):
    """Simula el periodo evaluado con el consumo real y devuelve sus resultados diarios."""
    dates = local_date(panel.timestamps)
    eval_mask = (dates >= fold.eval_first_day) & (dates <= fold.eval_last_day)
    if not eval_mask.any():
        raise ValueError(f"No hay horas del periodo evaluado para {fold.name}")

    customers, result = simulate_real_fold_hourly(panel, fold, config, generation)
    daily = summarize_daily(result, panel.timestamps, household_ids=customers)
    daily = daily.loc[
        (daily["date_local"] >= fold.eval_first_day)
        & (daily["date_local"] <= fold.eval_last_day)
    ].reset_index(drop=True)
    daily.insert(0, "fold", fold.name)
    return daily


def run_real_simulations(data_path=DATA_PATH, output_dir=OUTPUT_DIR):
    """Ejecuta ambos pliegues con la generación de pvlib y guarda una tabla diaria CSV para cada uno."""
    from src.generation.matrix import load_pv_matrix

    panel = load_panel(columns=("demand_kwh",), path=data_path)
    generation = load_pv_matrix(panel, data_path=data_path, calibrated=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for fold in FOLDS.values():
        daily = simulate_real_fold(panel, fold, generation=generation)
        output_path = output_dir / f"battery_real_{fold.name}_daily.csv"
        daily.to_csv(output_path, index=False)
        results[fold.name] = daily
        print(
            f"{fold.name}: {daily['household'].nunique()} hogares, "
            f"{daily['date_local'].nunique()} días; guardado en {output_path}"
        )

    return results


if __name__ == "__main__":
    run_real_simulations()
