"""Escenarios climatológicos de semanas y meses (docs/data/gaps.md, G10).

Sin habilidad del pronóstico (ρ = 0), el clima de un bloque de 7 o 28 días se genera con la
climatología de ERA5 1991-2010. Se comparan tres métodos: climatología paramétrica en puntuaciones
normales, bloques de días análogos y una cadena de Markov de tipos de cielo. La validación compara
la distribución del rendimiento FV semanal y mensual de invierno con la observada en cada pliegue.

La climatología solo tiene radiación global y temperatura, así que el viento se fija en su media
de ERA5 (3 m/s): su efecto en el rendimiento diario es menor del 1 %.

Ejecutar con ``python -m src.scenarios.climatology`` tras ajustar los parámetros de error.
"""
import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.evaluation.splits import FOLDS, local_midnight_utc
from src.features.calendar import hour_start_local, local_date
from src.generation.matrix import load_specific_yield
from src.scenarios.clearness import clear_sky
from src.scenarios.error_model import (
    CLIMATOLOGY_PATH, VARIABLES, Climatology, daily_variables, load_params,
)
from src.scenarios.forecast_error import load_parquet
from src.scenarios.generator import KT_MAX, OUTPUT_DIR, rebuild_ghi, yield_from_weather

BLOCK_DAYS = {"semana": 7, "mes": 28}
METHODS = ("climatologia", "analogos", "markov")
WINTER_MONTHS = (6, 7, 8)
CLOUDY_KT = 0.35
CLEAR_KT = 0.60
SEASON_BY_MONTH = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0])
ANALOG_BLOCK_DAYS = 7
ANALOG_WINDOW_DAYS = 15
WIND_SPEED = 3.0
N_MEMBERS = 100
SEED = 0


@dataclass
class History:
    """Clima diario de ERA5 y perfiles horarios de los días locales completos de 24 horas."""
    daily: pd.DataFrame
    days: pd.DatetimeIndex
    daily_kt: np.ndarray
    daily_temperature: np.ndarray
    kt_hour: np.ndarray
    temperature_hour: np.ndarray


def build_history(weather):
    """Resume un clima horario en variables diarias y perfiles horarios por día local."""
    daily = daily_variables(weather)
    start = hour_start_local(weather.index)
    clear = clear_sky(weather.index)["ghi"].to_numpy()
    ghi = weather["shortwave_radiation"].to_numpy()
    kt = np.divide(ghi, clear, out=np.zeros(len(weather)), where=clear > 0)
    frame = pd.DataFrame({
        "day": start.tz_localize(None).normalize(),
        "hour": np.asarray(start.hour, dtype=int),
        "kt": np.clip(kt, 0, KT_MAX),
        "temperature": weather["temperature_2m"].to_numpy(),
    })
    counts = frame.groupby("day")["hour"].agg(["count", "nunique"])
    full = counts.index[(counts["count"] == 24) & (counts["nunique"] == 24)]
    subset = frame[frame["day"].isin(full)]
    kt_hour = subset.pivot(index="day", columns="hour", values="kt")
    temp_hour = subset.pivot(index="day", columns="hour", values="temperature")
    ok = (kt_hour.notna().all(axis=1) & temp_hour.notna().all(axis=1)
          & np.array_equal(kt_hour.columns.to_numpy(), np.arange(24)))
    kt_hour, temp_hour = kt_hour[ok], temp_hour[ok]
    days = pd.DatetimeIndex(kt_hour.index)
    return History(
        daily=daily, days=days,
        daily_kt=daily["kt"].reindex(days).to_numpy(),
        daily_temperature=daily["temperature"].reindex(days).to_numpy(),
        kt_hour=kt_hour.to_numpy(), temperature_hour=temp_hour.to_numpy(),
    )


def load_history(path=CLIMATOLOGY_PATH):
    """Lee el clima de ERA5 anterior a los datos de consumo y construye su historial diario."""
    return build_history(load_parquet(path))


def monthly_profiles(history):
    """Perfil horario medio de kt y anomalía horaria de temperatura para cada mes (12, 24)."""
    months = history.days.month.to_numpy()
    kt_profile = np.zeros((12, 24))
    temperature_profile = np.zeros((12, 24))
    anomaly = history.temperature_hour - history.daily_temperature[:, None]
    for month in range(1, 13):
        mask = months == month
        if mask.any():
            kt_profile[month - 1] = history.kt_hour[mask].mean(axis=0)
            temperature_profile[month - 1] = anomaly[mask].mean(axis=0)
    return kt_profile, temperature_profile


def sky_types(daily_kt):
    """Tipo de cielo de cada día: 0 cubierto, 1 parcialmente nublado, 2 despejado."""
    daily_kt = np.asarray(daily_kt, dtype=float)
    return np.where(daily_kt < CLOUDY_KT, 0, np.where(daily_kt < CLEAR_KT, 1, 2)).astype("int8")


def seasons(months):
    """Índice de estación de cada mes: 0 verano, 1 otoño, 2 invierno, 3 primavera."""
    return SEASON_BY_MONTH[np.asarray(months, dtype=int) - 1]


def normalize_probabilities(counts):
    """Normaliza probabilidades por la última dimensión; una fila sin casos queda uniforme."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=-1, keepdims=True)
    uniform = np.full_like(counts, 1.0 / counts.shape[-1])
    return np.divide(counts, total, out=uniform, where=total > 0)


def fit_markov(daily_kt):
    """Probabilidad inicial por mes (12, 3) y transiciones por estación (4, 3, 3)."""
    types = sky_types(daily_kt.to_numpy())
    months = daily_kt.index.month.to_numpy()
    initial = np.zeros((12, 3))
    for month in range(1, 13):
        initial[month - 1] = np.bincount(types[months == month], minlength=3)
    transitions = np.zeros((4, 3, 3))
    consecutive = np.diff(daily_kt.index.to_numpy()) == np.timedelta64(1, "D")
    prev, nxt = types[:-1][consecutive], types[1:][consecutive]
    target_season = seasons(months[1:])[consecutive]
    for season in range(4):
        mask = target_season == season
        np.add.at(transitions[season], (prev[mask], nxt[mask]), 1)
    return normalize_probabilities(initial), normalize_probabilities(transitions)


def simulate_types(initial, transitions, months, n_members, rng):
    """Tipos de cielo (miembros, días) de una cadena de Markov con la estación de cada día."""
    months = np.asarray(months, dtype=int)
    season = seasons(months)
    out = np.empty((n_members, len(months)), dtype="int8")
    cdf = np.cumsum(initial[months[0] - 1])
    cdf[-1] = 1.0
    out[:, 0] = (rng.random((n_members, 1)) > cdf).sum(axis=1)
    for day in range(1, len(months)):
        cdf = np.cumsum(transitions[season[day]], axis=1)
        cdf[:, -1] = 1.0
        out[:, day] = (rng.random((n_members, 1)) > cdf[out[:, day - 1]]).sum(axis=1)
    return out


def seasonal_normal_scores(phi, cross_monthly, months, n_members, rng):
    """Puntuaciones normales (2, miembros, días) con AR(1) y correlación kt-temperatura por mes."""
    months = np.asarray(months, dtype=int)
    cross = np.asarray(cross_monthly, dtype=float)[months - 1]
    phi = np.asarray(phi, dtype=float)
    z = np.empty((2, n_members, len(months)))
    for day in range(len(months)):
        first = rng.standard_normal(n_members)
        second = cross[day] * first + np.sqrt(1 - cross[day] ** 2) * rng.standard_normal(n_members)
        innovation = np.stack([first, second])
        if day == 0:
            z[:, :, day] = innovation
        else:
            z[:, :, day] = phi[:, None] * z[:, :, day - 1] + np.sqrt(1 - phi[:, None] ** 2) * innovation
    return z


def analog_candidates(history, length=ANALOG_BLOCK_DAYS):
    """Índices de inicio de bloques de días consecutivos completos y su día del año."""
    all_days = pd.date_range(history.days.min(), history.days.max(), freq="D")
    valid = pd.Series(np.isin(all_days, history.days), index=all_days).to_numpy()
    ok = np.convolve(valid.astype(int), np.ones(length, dtype=int), mode="valid") == length
    starts = all_days[:len(ok)][ok]
    positions = pd.Series(np.arange(len(history.days)), index=history.days)
    rows = positions.reindex(starts).to_numpy(dtype=int)
    return rows, starts.day_of_year.to_numpy()


def seasonal_pool(candidate_doy, target_doy, window=ANALOG_WINDOW_DAYS):
    """Posiciones de los candidatos a menos de `window` días del objetivo en el año."""
    diff = np.abs(np.asarray(candidate_doy) - target_doy) % 365
    distance = np.minimum(diff, 365 - diff)
    pool = np.flatnonzero(distance <= window)
    return pool if len(pool) else np.arange(len(candidate_doy))


def target_grid(start, n_days):
    """Marcas UTC, día de horizonte y hora local de cada hora de `n_days` días desde `start`."""
    start = pd.Timestamp(start).normalize()
    first = local_midnight_utc(pd.DatetimeIndex([start]))[0] + pd.Timedelta(hours=1)
    end = local_midnight_utc(pd.DatetimeIndex([start + pd.Timedelta(days=n_days)]))[0]
    times = pd.date_range(first, end, freq="h")
    local = hour_start_local(times)
    days = local.tz_localize(None).normalize()
    hours = np.asarray(local.hour, dtype=int)
    day_index = np.asarray((days - start).days + 1, dtype=int)
    months = days.month.to_numpy()
    day_months = pd.date_range(start, periods=n_days, freq="D").month.to_numpy()
    return times, day_index, hours, months, day_months


class ClimatologyScenarios:
    """Generador de escenarios horarios de rendimiento FV a partir de la climatología."""

    def __init__(self, params, history):
        self.climatology = {v: Climatology.from_dict(params["climatology"][v]) for v in VARIABLES}
        self.phi = np.array([params["variables"][v]["phi_climatology"] for v in VARIABLES], dtype=float)
        self.cross = np.asarray(params["cross_corr_by_month"], dtype=float)
        self.history = history
        self.kt_profile, self.temperature_profile = monthly_profiles(history)
        self.analog_rows, self.analog_doy = analog_candidates(history)
        self.initial, self.transitions = fit_markov(history.daily["kt"])
        types = sky_types(history.daily_kt)
        months = history.days.month.to_numpy()
        self.type_pools = {
            (month, sky): np.flatnonzero((months == month) & (types == sky))
            for month in range(1, 13) for sky in range(3)
        }
        self.sky_pools = {sky: np.flatnonzero(types == sky) for sky in range(3)}

    def _parametric(self, day_index, hours, months, day_months, clear_ghi, n_days, n_members, rng):
        z = seasonal_normal_scores(self.phi, self.cross, day_months, n_members, rng)
        daily = {}
        for i, variable in enumerate(VARIABLES):
            target_months = np.broadcast_to(day_months, z[i].shape)
            daily[variable] = self.climatology[variable].from_normal(z[i], target_months)
        base_kt = self.kt_profile[months - 1, hours]
        temp_profile = self.temperature_profile[months - 1, hours]
        ghi = rebuild_ghi(base_kt, clear_ghi, day_index, daily["kt"], n_days)
        temperature = daily["temperature"][:, day_index - 1] + temp_profile[None, :]
        return ghi, temperature, daily["kt"]

    def _analog_hourly(self, start, day_index, hours, clear_ghi, n_days, n_members, rng):
        target_days = pd.date_range(start, periods=n_days, freq="D")
        kt_shape = np.empty((n_members, len(day_index)))
        temperature = np.empty((n_members, len(day_index)))
        daily_kt = np.empty((n_members, n_days))
        for chunk in range(0, n_days, ANALOG_BLOCK_DAYS):
            pool = seasonal_pool(self.analog_doy, target_days[chunk].day_of_year)
            starts = rng.choice(self.analog_rows[pool], size=n_members, replace=True)
            for offset in range(min(ANALOG_BLOCK_DAYS, n_days - chunk)):
                day = chunk + offset
                mask = day_index == day + 1
                target_hours = hours[mask]
                rows = starts + offset
                kt_shape[:, mask] = self.history.kt_hour[rows[:, None], target_hours[None, :]]
                temperature[:, mask] = self.history.temperature_hour[rows[:, None], target_hours[None, :]]
                daily_kt[:, day] = self.history.daily_kt[rows]
        ghi = rebuild_ghi(kt_shape, clear_ghi, day_index, daily_kt, n_days)
        return ghi, temperature, daily_kt

    def _markov_hourly(self, day_index, hours, day_months, clear_ghi, n_days, n_members, rng):
        types = simulate_types(self.initial, self.transitions, day_months, n_members, rng)
        kt_shape = np.empty((n_members, len(day_index)))
        temperature = np.empty((n_members, len(day_index)))
        daily_kt = np.empty((n_members, n_days))
        for day in range(n_days):
            mask = day_index == day + 1
            target_hours = hours[mask]
            rows = np.empty(n_members, dtype=int)
            for sky in range(3):
                selected = types[:, day] == sky
                if not selected.any():
                    continue
                pool = self.type_pools[(int(day_months[day]), sky)]
                if not len(pool):
                    pool = self.sky_pools[sky]
                if not len(pool):
                    pool = np.arange(len(self.history.days))
                rows[selected] = rng.choice(pool, size=int(selected.sum()), replace=True)
            kt_shape[:, mask] = self.history.kt_hour[rows[:, None], target_hours[None, :]]
            temperature[:, mask] = self.history.temperature_hour[rows[:, None], target_hours[None, :]]
            daily_kt[:, day] = self.history.daily_kt[rows]
        ghi = rebuild_ghi(kt_shape, clear_ghi, day_index, daily_kt, n_days)
        return ghi, temperature, daily_kt

    def generate(self, start, n_days, n_members, method, rng):
        """Genera `n_members` escenarios horarios de `n_days` días desde el día local `start`.

        Devuelve marcas UTC, día de horizonte de cada hora, rendimiento específico (miembros, horas),
        kt diario (miembros, días) y temperatura horaria (miembros, horas).
        """
        if method not in METHODS:
            raise ValueError(f"Método desconocido: {method}")
        if n_days <= 0 or n_members <= 0:
            raise ValueError("n_days y n_members deben ser positivos")
        times, day_index, hours, months, day_months = target_grid(start, n_days)
        clear_ghi = clear_sky(times)["ghi"].to_numpy()
        if method == "climatologia":
            ghi, temperature, daily_kt = self._parametric(
                day_index, hours, months, day_months, clear_ghi, n_days, n_members, rng)
        elif method == "analogos":
            ghi, temperature, daily_kt = self._analog_hourly(
                pd.Timestamp(start).normalize(), day_index, hours, clear_ghi, n_days, n_members, rng)
        else:
            ghi, temperature, daily_kt = self._markov_hourly(
                day_index, hours, day_months, clear_ghi, n_days, n_members, rng)
        specific = yield_from_weather(times, ghi, temperature, WIND_SPEED)
        return {
            "times": times, "day_index": day_index, "specific_yield": specific,
            "daily_kt": daily_kt, "temperature": temperature,
        }


def generate_climatology(start, n_days, n_members, method, rng, generator=None):
    """Genera escenarios con un generador ya construido o con la climatología y parámetros guardados."""
    if generator is None:
        generator = ClimatologyScenarios(load_params(), load_history())
    return generator.generate(start, n_days, n_members, method, rng)


def daily_yield(result):
    """Rendimiento diario (miembros, días) a partir de la salida horaria de `generate`."""
    specific, day_index = result["specific_yield"], result["day_index"]
    n_days = int(day_index.max())
    return np.stack([specific[:, day_index == day].sum(axis=1) for day in range(1, n_days + 1)], axis=1)


def ks_distance(observed, simulated):
    """Distancia de Kolmogorov-Smirnov entre dos muestras."""
    observed = np.sort(np.asarray(observed, dtype=float))
    simulated = np.sort(np.asarray(simulated, dtype=float))
    grid = np.unique(np.concatenate([observed, simulated]))
    cdf_observed = np.searchsorted(observed, grid, side="right") / len(observed)
    cdf_simulated = np.searchsorted(simulated, grid, side="right") / len(simulated)
    return float(np.max(np.abs(cdf_observed - cdf_simulated)))


def distribution_summary(values):
    """Media, desviación, CV y cuantiles P10, P50 y P90 de una muestra."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    quantiles = np.quantile(values, [0.10, 0.50, 0.90])
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    return {
        "n": int(len(values)), "media": mean, "desv": std,
        "cv": std / mean if mean else np.nan,
        "p10": float(quantiles[0]), "p50": float(quantiles[1]), "p90": float(quantiles[2]),
    }


def distribution_table(observed, simulations):
    """Compara la distribución observada con la de cada método simulado."""
    observed = np.asarray(observed, dtype=float)
    observed = observed[np.isfinite(observed)]
    p10_observed = np.quantile(observed, 0.10)
    rows = {"observado": {
        **distribution_summary(observed), "bajo_p10_obs_%": 100 * float(np.mean(observed < p10_observed)),
        "ks": 0.0, "sesgo_media_%": 0.0,
    }}
    for name, values in simulations.items():
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        rows[name] = {
            **distribution_summary(values),
            "bajo_p10_obs_%": 100 * float(np.mean(values < p10_observed)),
            "ks": ks_distance(observed, values),
            "sesgo_media_%": 100 * (values.mean() - observed.mean()) / observed.mean(),
        }
    columns = ["n", "media", "desv", "cv", "p10", "p50", "p90", "bajo_p10_obs_%", "ks", "sesgo_media_%"]
    return pd.DataFrame(rows).T[columns].rename_axis("metodo")


def winter_starts(fold, length):
    """Días de inicio de invierno del periodo evaluado cuyo bloque de `length` días termina dentro."""
    dates = pd.date_range(fold.eval_first_day, fold.eval_last_day, freq="D")
    dates = dates[dates.month.isin(WINTER_MONTHS)]
    return dates[dates + pd.Timedelta(days=length - 1) <= fold.eval_last_day]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folds", nargs="+", default=list(FOLDS), choices=list(FOLDS))
    parser.add_argument("--members", type=int, default=N_MEMBERS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    params = load_params()
    generator = ClimatologyScenarios(params, load_history())
    specific_yield = load_specific_yield()
    daily_truth = specific_yield.groupby(local_date(specific_yield.index)).sum()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    max_days = max(BLOCK_DAYS.values())

    for fold_number, name in enumerate(args.folds):
        fold = FOLDS[name]
        starts = winter_starts(fold, min(BLOCK_DAYS.values()))
        simulated = {
            method: np.empty((len(starts), args.members, max_days)) for method in METHODS
        }
        print(f"\n===== {name}: rendimiento FV de invierno en bloques ({args.members} miembros) =====")
        for i, start in enumerate(starts):
            for j, method in enumerate(METHODS):
                rng = np.random.default_rng([args.seed, fold_number, i, j])
                result = generator.generate(start, max_days, args.members, method, rng)
                simulated[method][i] = daily_yield(result)
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(starts)} inicios")
        for key, length in BLOCK_DAYS.items():
            valid = winter_starts(fold, length)
            observed = np.array([
                daily_truth.loc[start:start + pd.Timedelta(days=length - 1)].sum() for start in valid
            ])
            positions = pd.Index(starts).get_indexer(valid)
            totals = {
                method: simulated[method][positions, :, :length].sum(axis=2).ravel()
                for method in METHODS
            }
            table = distribution_table(observed, totals)
            print(f"\n--- {key}: bloques de {length} días ({len(valid)} inicios) ---")
            print(table.round(3).to_string())
            table.to_parquet(OUTPUT_DIR / f"climatologia_{name}_{key}.parquet")


if __name__ == "__main__":
    main()
