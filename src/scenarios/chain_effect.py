"""Efecto de un pronóstico FV imperfecto en las horas con suministro (docs/data/gaps.md, G9).

Con el consumo real, se simula la batería de cada hogar y origen con tres generaciones:

- la real (ERA5): referencia;
- la del pronóstico imperfecto de los escenarios: mide cuántas horas se desvía la respuesta por el
  error del pronóstico del clima (opción 3 de G9: la diferencia con ERA5 perfecto);
- la de unos pocos miembros: mide si el abanico de horas contiene lo que ocurrió.

Ejecutar con ``python -m src.scenarios.chain_effect`` tras generar los escenarios.
"""
import argparse
import warnings

import numpy as np
import pandas as pd

from src.evaluation.splits import FOLDS, HORIZON_DAYS, evaluation_mask, forecast_grid, target_positions
from src.scenarios.generator import OUTPUT_DIR
from src.simulation.battery import Sizing, fit_hours, simulate_households, size_households
from src.simulation.real_data import REAL_DATA_CONFIG

LEAD_GROUPS = {"1-3": (1, 3), "4-7": (4, 7), "8-14": (8, 14)}


def repeat_sizing(sizing, n):
    return Sizing(*(np.repeat(np.asarray(v, dtype=float), n)
                    for v in (sizing.e_min, sizing.e_max, sizing.charge_limit, sizing.pv_scale)))


def supplied_hours(demand, pv, sizing, initial, onehot, config):
    """Horas con suministro por día de horizonte. demand y pv son (hogares, orígenes, pasos)."""
    n_households, n_block, _ = demand.shape
    result = simulate_households(demand.reshape(n_households * n_block, -1), pv.reshape(n_households * n_block, -1),
                                 repeat_sizing(sizing, n_block), config, initial_energy=initial.reshape(-1))
    supplied = result.supplied.reshape(n_households, n_block, -1).astype("float64")
    return np.einsum("hos,osk->hok", supplied, onehot)


def run_chain_effect(panel, generation, capacity_factor, grid, data, config=REAL_DATA_CONFIG,
                     n_members=10, member_stride=7, chunk_origins=30):
    """Horas con suministro con la FV real, la del pronóstico y la de miembros; arreglos por día de horizonte.

    generation es la matriz FV real hogar × hora y capacity_factor, la capacidad por el factor de
    calibración de cada hogar: la FV de un escenario es capacity_factor por su rendimiento específico.
    """
    demand = panel["demand_kwh"]
    n_households, n_origins = len(panel.customers), len(grid.origins)
    sizing = size_households(demand, generation, fit_hours(panel.timestamps, grid.fold), config)
    reference = simulate_households(demand, generation, sizing, config)
    start_energy = reference.energy[:, panel.positions(grid.origins)]

    positions = target_positions(grid, panel)
    mask = evaluation_mask(panel, grid)
    days = np.arange(1, HORIZON_DAYS + 1)
    day_onehot = (grid.day[:, :, None] == days[None, None, :]).astype("float64")
    hours_in_day = day_onehot.sum(axis=1)

    shape = (n_households, n_origins, HORIZON_DAYS)
    actual, forecast = np.full(shape, np.nan), np.full(shape, np.nan)
    members_index = np.arange(0, n_origins, member_stride)
    members = np.full((n_households, len(members_index), n_members, HORIZON_DAYS), np.nan)
    forecast_yield, member_yield = data["forecast_yield"], data["member_yield"]
    evaluated = np.zeros(shape, dtype=bool)

    def block_inputs(index):
        outside = ~grid.in_horizon[index]
        load = demand[:, positions[index]]
        load[:, outside] = np.nan
        pv = generation[:, positions[index]]
        pv[:, outside] = np.nan
        return load, pv, outside

    def scenario_pv(yields, outside):
        pv = capacity_factor[:, None, None] * yields[None, :, :]
        pv[:, outside] = np.nan
        return pv

    for first in range(0, n_origins, chunk_origins):
        index = np.arange(first, min(first + chunk_origins, n_origins))
        load, pv, outside = block_inputs(index)
        onehot, initial = day_onehot[index], start_energy[:, index]
        actual[:, index] = supplied_hours(load, pv, sizing, initial, onehot, config)
        pv_forecast = scenario_pv(forecast_yield[index], outside)
        forecast[:, index] = supplied_hours(load, pv_forecast, sizing, initial, onehot, config)
        usable = mask[:, index] & np.isfinite(pv_forecast)
        usable_hours = np.einsum("hos,osk->hok", usable.astype("float64"), onehot)
        evaluated[:, index] = usable_hours == hours_in_day[index][None, :, :]
        print(f"  pronóstico: {index[-1] + 1}/{n_origins} orígenes")

    for first in range(0, len(members_index), chunk_origins):
        index = members_index[first:first + chunk_origins]
        load, _, outside = block_inputs(index)
        onehot, initial = day_onehot[index], start_energy[:, index]
        for r in range(n_members):
            pv_member = scenario_pv(member_yield[index, r], outside)
            members[:, first:first + len(index), r] = supplied_hours(load, pv_member, sizing, initial, onehot, config)
        print(f"  miembros: {first + len(index)}/{len(members_index)} orígenes")

    for values in (actual, forecast):
        values[~evaluated] = np.nan
    members[~evaluated[:, members_index][:, :, None, :].repeat(n_members, axis=2)] = np.nan
    return {"actual": actual, "forecast": forecast, "members": members, "members_index": members_index,
            "evaluated": evaluated, "hours_in_day": hours_in_day}


def forecast_table(result):
    """Error en horas del pronóstico imperfecto frente a ERA5, por grupo de antelación."""
    actual, forecast, hours = result["actual"], result["forecast"], result["hours_in_day"][None, :, :]
    error = forecast - actual
    cut = actual < hours
    rows = {}
    for name, (first, last) in LEAD_GROUPS.items():
        sl = slice(first - 1, last)
        e, c, ok = error[:, :, sl], cut[:, :, sl], np.isfinite(error[:, :, sl])
        rows[name] = {
            "dias": int(ok.sum()),
            "mae_horas": float(np.nanmean(np.abs(e))),
            "sesgo_horas": float(np.nanmean(e)),
            "dias_con_error_%": 100 * float(np.nanmean(np.where(ok, e != 0, np.nan))),
            "dias_con_corte_real_%": 100 * float((c & ok).sum() / ok.sum()),
            "sesgo_en_dias_con_corte": float(np.nanmean(np.where(c & ok, e, np.nan))),
            "corte_anticipado_%": 100 * float(np.nanmean(np.where(c & ok, forecast[:, :, sl] < hours[:, :, sl], np.nan))),
            "falsa_alarma_%": 100 * float(np.nanmean(np.where(~c & ok, forecast[:, :, sl] < hours[:, :, sl], np.nan))),
        }
    return pd.DataFrame(rows).T.rename_axis("antelacion_dias")


def member_quantile(members, q):
    """Cuantil entre miembros; NaN donde no hay ninguno."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanquantile(members, q, axis=2)


def members_table(result):
    """Si el abanico de miembros contiene lo ocurrido y qué probabilidad de corte da."""
    idx = result["members_index"]
    actual = result["actual"][:, idx]
    members = result["members"]
    hours = result["hours_in_day"][idx][None, :, :]
    p10, p90 = member_quantile(members, 0.10), member_quantile(members, 0.90)
    valid = np.isfinite(members)
    count = valid.sum(axis=2)
    cut = np.where(valid, members < hours[:, :, None, :], False).sum(axis=2)
    p_cut = np.divide(cut, count, out=np.full(count.shape, np.nan), where=count > 0)
    ok = np.isfinite(actual)
    cut = actual < hours
    rows = {}
    for name, (first, last) in LEAD_GROUPS.items():
        sl = slice(first - 1, last)
        inside = (actual[:, :, sl] >= p10[:, :, sl]) & (actual[:, :, sl] <= p90[:, :, sl])
        o, c = ok[:, :, sl], cut[:, :, sl]
        rows[name] = {
            "dias": int(o.sum()),
            "cobertura_p10_p90_%": 100 * float(inside[o].mean()),
            "p_corte_media_si_hubo_corte_%": 100 * float(np.nanmean(np.where(c & o, p_cut[:, :, sl], np.nan))),
            "p_corte_media_si_no_hubo_%": 100 * float(np.nanmean(np.where(~c & o, p_cut[:, :, sl], np.nan))),
        }
    return pd.DataFrame(rows).T.rename_axis("antelacion_dias")


def main():
    from src.evaluation.panel import load_panel
    from src.generation.calibration import load_home_factors
    from src.generation.matrix import load_capacities, load_pv_matrix

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folds", nargs="+", default=["validacion"], choices=list(FOLDS))
    parser.add_argument("--members", type=int, default=10)
    parser.add_argument("--stride", type=int, default=7)
    args = parser.parse_args()

    panel = load_panel(columns=("demand_kwh", "cl_estimated"))
    generation = load_pv_matrix(panel, calibrated=True)
    capacity_factor = load_capacities(panel.customers) * load_home_factors(panel.customers)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in args.folds:
        data = np.load(OUTPUT_DIR / f"pv_scenarios_{name}.npz")
        result = run_chain_effect(panel, generation, capacity_factor, forecast_grid(FOLDS[name]), data,
                                  n_members=min(args.members, data["member_yield"].shape[1]),
                                  member_stride=args.stride)
        forecast = forecast_table(result)
        members = members_table(result)
        print(f"\n===== {name}: FV del pronóstico imperfecto frente a ERA5, con el consumo real =====")
        print(forecast.round(3).to_string())
        print(f"\n===== {name}: abanico de {args.members} miembros (un origen de cada {args.stride}) =====")
        print(members.round(2).to_string())
        forecast.to_parquet(OUTPUT_DIR / f"chain_effect_{name}_forecast.parquet")
        members.to_parquet(OUTPUT_DIR / f"chain_effect_{name}_members.parquet")


if __name__ == "__main__":
    main()
