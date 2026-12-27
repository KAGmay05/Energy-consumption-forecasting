"""Comprobaciones de los escenarios de clima (docs/data/gaps.md, G9).

1. El error del pronóstico simulado, por día de antelación, se parece al medido en pronósticos reales.
2. La verdad (ERA5) cae dentro del abanico de miembros con la probabilidad nominal.
3. Los miembros reproducen las rachas de días nublados de ERA5 en invierno.
4. Los miembros reproducen la variabilidad diaria de invierno de ERA5.

Ejecutar con ``python -m src.scenarios.checks`` tras generar los escenarios.
"""
import numpy as np
import pandas as pd

from src.evaluation.panel import load_panel
from src.evaluation.splits import FOLDS, HORIZON_DAYS, forecast_grid
from src.features.calendar import LOCAL_TZ
from src.generation.matrix import load_capacities, load_pv_matrix, load_specific_yield
from src.generation.validation import clean_generation, daily_totals, local_day_ids
from src.scenarios.error_model import (
    ERA5_PATH, FIT_START, MODEL, daily_variables, forecast_daily, load_parquet,
)
from src.scenarios.forecast_error import LEADS, archive_path
from src.scenarios.generator import OUTPUT_DIR

CLOUDY_KT = 0.4
WINTER_MONTHS = (6, 7, 8)
INTERVALS = {"50%": (0.25, 0.75), "80%": (0.10, 0.90)}


def error_stats(forecast, truth):
    """Sesgo, MAE, RMSE y correlación de un pronóstico frente a la verdad (arreglos de la misma forma)."""
    error = forecast - truth
    return {
        "bias": float(np.nanmean(error)),
        "mae": float(np.nanmean(np.abs(error))),
        "rmse": float(np.sqrt(np.nanmean(error ** 2))),
        "corr": float(pd.Series(forecast).corr(pd.Series(truth))),
    }


def simulated_error_table(forecast, truth):
    """Estadísticos del error simulado por día de antelación; forecast y truth son (orígenes, 14)."""
    rows = {k + 1: error_stats(forecast[:, k], truth[:, k]) for k in range(forecast.shape[1])}
    return pd.DataFrame(rows).T.rename_axis("lead_day")


def measured_error_table(archive, era5, variable="kt", leads=LEADS):
    """Lo mismo con pronósticos archivados reales, desde FIT_START, frente a ERA5 de los mismos días."""
    truth = daily_variables(era5)[variable]
    rows = {}
    for lead in leads:
        forecast = forecast_daily(archive, variable, lead)
        pair = pd.concat([forecast, truth], axis=1, keys=["f", "y"]).dropna()
        rows[lead] = error_stats(pair["f"].to_numpy(), pair["y"].to_numpy())
    return pd.DataFrame(rows).T.rename_axis("lead_day")


def coverage_table(members, truth):
    """Porcentaje de días en que la verdad cae dentro de cada intervalo central, por antelación.

    members es (orígenes, miembros, 14) y truth, (orígenes, 14). Se espera 50 % y 80 %.
    """
    table = {}
    for name, (low, high) in INTERVALS.items():
        lower = np.nanquantile(members, low, axis=1)
        upper = np.nanquantile(members, high, axis=1)
        table[name] = 100 * ((truth >= lower) & (truth <= upper)).mean(axis=0)
    return pd.DataFrame(table, index=pd.RangeIndex(1, truth.shape[1] + 1, name="lead_day"))


def daily_sum(values, day):
    """Suma de values por día de horizonte. values acaba en el eje de pasos y day es (orígenes, pasos)."""
    out = []
    for k in range(1, HORIZON_DAYS + 1):
        mask = day == k
        masked = np.where(mask[:, None, :] if values.ndim == 3 else mask, np.nan_to_num(values), 0.0)
        out.append(masked.sum(axis=-1))
    return np.stack(out, axis=-1)


def longest_run(flags):
    """Racha más larga de True en cada fila de una matriz (filas, días)."""
    best = np.zeros(flags.shape[0], dtype=int)
    current = np.zeros(flags.shape[0], dtype=int)
    for k in range(flags.shape[1]):
        current = np.where(flags[:, k], current + 1, 0)
        best = np.maximum(best, current)
    return best


def cloudy_run_table(truth, forecast, members, winter):
    """Porcentaje de secuencias de 14 días de invierno con una racha de días nublados de 3 o más."""
    rows = {}
    series = {"ERA5": truth[winter], "pronóstico": forecast[winter],
              "miembros": members[winter].reshape(-1, members.shape[-1])}
    for name, kt in series.items():
        run = longest_run(kt < CLOUDY_KT)
        rows[name] = {f"racha>={n}": 100 * (run >= n).mean() for n in (2, 3, 4, 5)}
    return pd.DataFrame(rows).T


def coefficient_of_variation(values):
    """Desviación típica muestral entre la media; ignora NaN."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2 or values.mean() == 0:
        return np.nan
    return float(values.std(ddof=1) / values.mean())


def target_months(origin_dates, horizon=HORIZON_DAYS):
    """Mes de cada día de horizonte a partir del día local de origen."""
    dates = np.asarray(origin_dates, dtype="datetime64[D]")[:, None] + np.arange(horizon) * np.timedelta64(1, "D")
    return pd.DatetimeIndex(dates.ravel()).month.to_numpy().reshape(dates.shape)


def winter_cv_table(era5, forecast, members, months, measured):
    """CV de la energía diaria FV en invierno: ERA5, pronóstico, miembros y GG medida.

    era5 es (días), forecast (orígenes, 14), members (orígenes, miembros, 14), months (orígenes, 14)
    y measured, el CV de la generación medida.
    """
    winter = np.isin(months, WINTER_MONTHS)
    member_winter = np.broadcast_to(winter[:, None, :], members.shape)
    return pd.Series({
        "ERA5": coefficient_of_variation(era5),
        "pronóstico": coefficient_of_variation(np.asarray(forecast)[winter]),
        "miembros": coefficient_of_variation(np.asarray(members)[member_winter]),
        "medido": measured,
    }, name="cv")


def measured_daily_yield(panel):
    """Energía diaria medida de cada hogar (kWh/kWp), sin horas ni meses anómalos."""
    clean = clean_generation(panel, load_pv_matrix(panel))
    days = local_day_ids(panel.timestamps)
    return daily_totals(clean, days).div(load_capacities(panel.customers), axis=1)


def winter_days(index, fold):
    """Días de invierno dentro del periodo evaluado del pliegue."""
    return np.isin(index.month, WINTER_MONTHS) & (index >= fold.eval_first_day) & (index <= fold.eval_last_day)


def main():
    era5 = load_parquet(ERA5_PATH).loc[FIT_START:]
    archive = load_parquet(archive_path(MODEL)).loc[FIT_START:]
    measured = measured_error_table(archive, era5)
    truth_yield = load_specific_yield()
    local_days = truth_yield.index.tz_convert(LOCAL_TZ).normalize().tz_localize(None)
    daily_truth = truth_yield.groupby(local_days).sum()
    measured_yield = measured_daily_yield(load_panel(columns=("demand_kwh", "gg_kwh", "gg_unreliable")))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, fold in FOLDS.items():
        path = OUTPUT_DIR / f"pv_scenarios_{name}.npz"
        data = np.load(path)
        grid = forecast_grid(fold)
        n = len(data["origins"])
        dates = fold.origin_dates()[:n]
        print(f"\n===== {name} ({n} orígenes, {data['member_kt'].shape[1]} miembros) =====")

        simulated = simulated_error_table(data["forecast_kt"], data["truth_kt"])
        both = simulated[["mae", "rmse", "corr", "bias"]].add_suffix("_sim").join(
            measured[["mae", "rmse", "corr", "bias"]].add_suffix("_real"))
        print("\n1) Error del índice de claridad: pronóstico simulado y pronóstico real (ECMWF)")
        print(both.round(3).to_string())

        coverage_kt = coverage_table(data["member_kt"], data["truth_kt"])
        print("\n2a) Cobertura de la verdad por los miembros, índice de claridad (esperado 50 y 80)")
        print(coverage_kt.round(1).T.to_string())

        day = grid.day[:n]
        positions = truth_yield.index.get_indexer(pd.DatetimeIndex(grid.target_utc[:n].ravel()).tz_localize("UTC"))
        truth_hourly = np.where(positions >= 0, truth_yield.to_numpy()[positions], np.nan).reshape(day.shape)
        truth_energy = daily_sum(truth_hourly, day)
        forecast_energy = daily_sum(data["forecast_yield"], day)
        member_energy = daily_sum(data["member_yield"], day)
        coverage_energy = coverage_table(member_energy, truth_energy)
        print("\n2b) Cobertura de la energía diaria FV (kWh/kWp) frente al rendimiento de ERA5")
        print(coverage_energy.round(1).T.to_string())
        print(f"Energía diaria media (kWh/kWp): ERA5 {truth_energy.mean():.2f}, "
              f"pronóstico {forecast_energy.mean():.2f}, miembros {member_energy.mean():.2f}")

        winter = np.isin(dates.month, WINTER_MONTHS)
        cloudy = cloudy_run_table(data["truth_kt"], data["forecast_kt"], data["member_kt"], winter)
        print(f"\n3) Rachas de días con índice de claridad < {CLOUDY_KT} en secuencias de 14 días de invierno (%)")
        print(cloudy.round(1).to_string())

        measured_winter = measured_yield[winter_days(measured_yield.index, fold)]
        measured_cv = float(np.nanmean((measured_winter.std() / measured_winter.mean()).to_numpy()))
        winter_cv = winter_cv_table(
            daily_truth[winter_days(daily_truth.index, fold)].to_numpy(), forecast_energy, member_energy,
            target_months(dates), measured_cv,
        )
        print("\n4) Coeficiente de variación de la energía diaria FV en invierno (junio-agosto)")
        print(winter_cv.round(3).to_string())

        tables = {
            "error_kt": both, "cobertura_kt": coverage_kt, "cobertura_energia": coverage_energy,
            "rachas_invierno": cloudy, "variabilidad_invierno": winter_cv.to_frame(),
        }
        for key, table in tables.items():
            table.to_parquet(OUTPUT_DIR / f"checks_{name}_{key}.parquet")


if __name__ == "__main__":
    main()
