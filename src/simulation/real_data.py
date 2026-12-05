"""Referencia de batería con demanda y perfil GG observados.

Ejecutar con ``python -m src.simulation.real_data`` para guardar los resultados diarios de
validación y test en data/results/battery/. Cada pliegue se dimensiona solo con su periodo de
ajuste. La simulación continua empieza con la batería llena al inicio del conjunto; los resultados
se resumen para el periodo evaluado. La GG se escala según el escenario elegido de 2,5× consumo.
"""
from pathlib import Path

import numpy as np
import pandas as pd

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
REAL_DATA_CONFIG = BatteryConfig(pv_factor=2.5)


def simulate_real_fold_hourly(panel: Panel, fold: Fold, config=REAL_DATA_CONFIG):
    """Simula con GG fiable y devuelve los hogares simulados y el resultado hora a hora.

    Se excluyen hogares sin ninguna hora de demanda y GG fiables en el periodo de ajuste. Para los
    demás hogares, las horas GG marcadas como no fiables se tratan como datos ausentes. El
    resultado cubre todas las horas del panel; simulate_real_fold lo resume por día y lo recorta
    al periodo evaluado.
    """
    demand = panel["demand_kwh"]
    generation = panel["gg_kwh"]
    unreliable = panel["gg_unreliable"]
    fit_mask = fit_hours(panel.timestamps, fold)

    reliable_fit = (
        fit_mask[None, :]
        & ~unreliable
        & np.isfinite(demand)
        & np.isfinite(generation)
    )
    keep = reliable_fit.any(axis=1)
    if not keep.any():
        raise ValueError(f"No hay hogares con demanda y GG fiables para ajustar {fold.name}")

    demand = demand[keep]
    generation = generation[keep].copy()
    unreliable = unreliable[keep]
    generation[unreliable] = np.nan

    sizing = size_households(demand, generation, fit_mask, config)
    result = simulate_households(demand, generation, sizing, config=config)
    return panel.customers[keep], result


def simulate_real_fold(panel: Panel, fold: Fold, config=REAL_DATA_CONFIG):
    """Simula el periodo evaluado con GG fiable y devuelve sus resultados diarios."""
    dates = local_date(panel.timestamps)
    eval_mask = (dates >= fold.eval_first_day) & (dates <= fold.eval_last_day)
    if not eval_mask.any():
        raise ValueError(f"No hay horas del periodo evaluado para {fold.name}")

    customers, result = simulate_real_fold_hourly(panel, fold, config)
    daily = summarize_daily(result, panel.timestamps, household_ids=customers)
    daily = daily.loc[
        (daily["date_local"] >= fold.eval_first_day)
        & (daily["date_local"] <= fold.eval_last_day)
    ].reset_index(drop=True)
    daily.insert(0, "fold", fold.name)
    return daily


def run_real_simulations(data_path=DATA_PATH, output_dir=OUTPUT_DIR):
    """Ejecuta ambos pliegues y guarda una tabla diaria CSV para cada uno."""
    panel = load_panel(
        columns=("demand_kwh", "gg_kwh", "gg_unreliable"),
        path=data_path,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for fold in FOLDS.values():
        daily = simulate_real_fold(panel, fold)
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
