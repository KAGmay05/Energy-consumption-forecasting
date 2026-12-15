"""Métrica de cadena: el error de un pronóstico de consumo medido en horas de suministro.

Para cada hogar y origen del pliegue se simula la batería durante el horizonte de 14 días dos veces,
con la misma generación y desde la misma carga inicial:

- con el consumo pronosticado;
- con el consumo real.

La carga inicial es la que tenía la batería en el origen t0 en la simulación de referencia
(src/simulation/real_data.py), que recorre todas las horas con el consumo real. El error de cadena
de cada hogar, origen y día de horizonte k es

    horas con suministro con el pronóstico − horas con suministro con el consumo real.

Es positivo si el pronóstico promete más horas de las que hubo (optimista) y negativo si promete
menos (pesimista). Solo se evalúan los días cuyas horas entran todas en la máscara de evaluación del
pliegue (src/evaluation/splits.py, evaluation_mask).

Ejecutar como módulo para evaluar la media de 7 días en el pliegue de validación:

    python -m src.simulation.chain
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.splits import HORIZON_DAYS, evaluation_mask, target_positions
from src.simulation.battery import Sizing, fit_hours, simulate_households, size_households
from src.simulation.real_data import OUTPUT_DIR, REAL_DATA_CONFIG


@dataclass(frozen=True)
class ChainResult:
    """Horas con suministro de cada hogar, origen y día de horizonte. Matrices (hogares, orígenes, 14).

    En los días que no se evalúan (evaluated = False) las horas y la energía son NaN.
    """
    customers: np.ndarray
    origins: pd.DatetimeIndex
    hours_forecast: np.ndarray      # horas con suministro simuladas con el pronóstico
    hours_actual: np.ndarray        # horas con suministro simuladas con el consumo real
    hours_in_day: np.ndarray        # horas del día (23, 24 o 25)
    unserved_forecast: np.ndarray   # energía no servida con el pronóstico, kWh
    unserved_actual: np.ndarray     # energía no servida con el consumo real, kWh
    evaluated: np.ndarray

    @property
    def error(self):
        """Error de cadena en horas: pronóstico − real. NaN en los días no evaluados."""
        return self.hours_forecast - self.hours_actual


def _repeat_sizing(sizing, origins):
    """Repite el tamaño de cada hogar para cada uno de sus orígenes (filas hogar × origen)."""
    return Sizing(*(np.repeat(np.asarray(vector, dtype=float), origins)
                    for vector in (sizing.e_min, sizing.e_max, sizing.charge_limit, sizing.pv_scale)))


def chain_hours(panel, generation, grid, y_pred, config=REAL_DATA_CONFIG, chunk_origins=30):
    """Simula el horizonte de cada origen con el pronóstico y con el consumo real.

    panel necesita demand_kwh y cl_estimated. generation es la matriz hogar × hora alineada con el
    panel, como la de pvlib. y_pred tiene forma (hogares, orígenes, MAX_STEPS), alineada con grid,
    como la devuelven los modelos de src/models. Los orígenes se procesan por bloques para no
    ocupar demasiada memoria.
    """
    demand = panel["demand_kwh"]
    generation = np.asarray(generation, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n_households, n_origins = len(panel.customers), len(grid.origins)
    if generation.shape != demand.shape:
        raise ValueError("La generación debe tener la misma forma que demand_kwh")
    if y_pred.shape != (n_households, n_origins, grid.target_utc.shape[1]):
        raise ValueError("y_pred debe tener forma (hogares, orígenes, MAX_STEPS) alineada con el grid")

    # Tamaños con el periodo de ajuste y simulación de referencia con el consumo real
    sizing = size_households(demand, generation, fit_hours(panel.timestamps, grid.fold), config)
    reference = simulate_households(demand, generation, sizing, config)
    start_energy = reference.energy[:, panel.positions(grid.origins)]  # (hogares, orígenes)

    positions = target_positions(grid, panel)
    mask = evaluation_mask(panel, grid)
    days = np.arange(1, HORIZON_DAYS + 1)
    day_onehot = (grid.day[:, :, None] == days[None, None, :]).astype("float64")  # (orígenes, pasos, 14)
    hours_in_day = day_onehot.sum(axis=1)                                          # (orígenes, 14)

    shape = (n_households, n_origins, HORIZON_DAYS)
    out = {name: np.full(shape, np.nan) for name in
           ("hours_forecast", "hours_actual", "unserved_forecast", "unserved_actual")}
    evaluated = np.zeros(shape, dtype=bool)

    for first in range(0, n_origins, chunk_origins):
        block = slice(first, min(first + chunk_origins, n_origins))
        n_block = block.stop - block.start
        in_horizon = grid.in_horizon[block]
        pos = positions[block]

        actual = demand[:, pos]
        actual[:, ~in_horizon] = np.nan
        forecast = y_pred[:, block].copy()
        forecast[:, ~in_horizon] = np.nan
        pv = generation[:, pos]
        pv[:, ~in_horizon] = np.nan

        sizing_block = _repeat_sizing(sizing, n_block)
        initial = start_energy[:, block].reshape(-1)
        onehot = day_onehot[block]
        for name, load in (("forecast", forecast), ("actual", actual)):
            result = simulate_households(load.reshape(n_households * n_block, -1),
                                         pv.reshape(n_households * n_block, -1),
                                         sizing_block, config, initial_energy=initial)
            supplied = result.supplied.reshape(n_households, n_block, -1).astype("float64")
            unserved = np.nan_to_num(result.unserved, nan=0.0).reshape(n_households, n_block, -1)
            out[f"hours_{name}"][:, block] = np.einsum("hos,osk->hok", supplied, onehot)
            out[f"unserved_{name}"][:, block] = np.einsum("hos,osk->hok", unserved, onehot)

        # Un día se evalúa si todas sus horas entran en la máscara y el pronóstico las tiene
        usable = mask[:, block] & np.isfinite(forecast)
        usable_hours = np.einsum("hos,osk->hok", usable.astype("float64"), onehot)
        evaluated[:, block] = usable_hours == hours_in_day[block][None, :, :]

    for values in out.values():
        values[~evaluated] = np.nan
    return ChainResult(customers=panel.customers, origins=grid.origins, hours_in_day=hours_in_day,
                       evaluated=evaluated, **out)


def chain_metrics(result):
    """Error de cadena por día de horizonte, resumido como el resto de métricas del equipo.

    Primero se calcula, para cada hogar, el error absoluto medio y el sesgo (error medio) en horas
    sobre sus orígenes; después se da la mediana y la media de los hogares. También la fracción de
    días con algún error y las horas sin suministro reales medias, como referencia.
    """
    error = result.error
    with np.errstate(invalid="ignore"):
        mae = np.nanmean(np.abs(error), axis=1)          # (hogares, 14)
        bias = np.nanmean(error, axis=1)
        wrong = np.nanmean(np.where(result.evaluated, error != 0, np.nan), axis=1)
        missing_hours = result.hours_in_day[None, :, :] - result.hours_actual
        actual_cut = np.nanmean(missing_hours, axis=1)
    table = pd.DataFrame({
        "dia": np.arange(1, HORIZON_DAYS + 1),
        "error_abs_horas_mediana": np.nanmedian(mae, axis=0),
        "error_abs_horas_media": np.nanmean(mae, axis=0),
        "sesgo_horas_mediana": np.nanmedian(bias, axis=0),
        "sesgo_horas_media": np.nanmean(bias, axis=0),
        "dias_con_error_media": np.nanmean(wrong, axis=0),
        "horas_sin_suministro_reales_media": np.nanmean(actual_cut, axis=0),
        "dias_evaluados": result.evaluated.sum(axis=(0, 1)),
    })
    return table.set_index("dia")


def to_long(result):
    """Tabla larga con una fila por hogar, origen y día de horizonte evaluado."""
    households, origins, days = np.nonzero(result.evaluated)
    return pd.DataFrame({
        "household": result.customers[households],
        "origin_utc": result.origins[origins],
        "dia": days + 1,
        "horas_pronostico": result.hours_forecast[households, origins, days].astype("int16"),
        "horas_real": result.hours_actual[households, origins, days].astype("int16"),
        "horas_del_dia": result.hours_in_day[origins, days].astype("int16"),
        "no_servida_pronostico_kwh": result.unserved_forecast[households, origins, days],
        "no_servida_real_kwh": result.unserved_actual[households, origins, days],
    })


def run_validation_baseline(output_dir=OUTPUT_DIR):
    """Evalúa la media de 7 días en el pliegue de validación y guarda la tabla larga y el resumen."""
    from src.evaluation.panel import load_panel
    from src.evaluation.splits import VALIDATION, forecast_grid
    from src.generation.matrix import load_pv_matrix
    from src.models.baselines import recent_days

    panel = load_panel(columns=("demand_kwh", "cl_estimated"))
    generation = load_pv_matrix(panel, calibrated=True)
    grid = forecast_grid(VALIDATION)
    result = chain_hours(panel, generation, grid, recent_days(panel, grid, 7, "mean"))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    to_long(result).to_parquet(output_dir / "cadena_validacion_media_7_dias.parquet", index=False)
    metrics = chain_metrics(result)
    metrics.to_parquet(output_dir / "cadena_validacion_media_7_dias_por_dia.parquet")
    print(metrics.round(3).to_string())
    return result, metrics


if __name__ == "__main__":
    run_validation_baseline()
