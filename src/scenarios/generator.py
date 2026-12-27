"""Escenarios de clima y de rendimiento FV de cada origen (docs/data/gaps.md, G9, G10 y G11).

Para cada origen se generan dos capas, ambas con el modelo de error de src/scenarios/error_model.py:

1. Un pronóstico imperfecto f: ERA5 más un error que crece con la antelación y tiene memoria.
2. Miembros: posibles climas del horizonte dados f. Su distribución es la del clima real dado un
   pronóstico, así que la verdad cae dentro del abanico con la probabilidad nominal.

Se perturban el índice de claridad y la temperatura media de cada día. El resto de cada hora de ERA5
(forma del día, viento) se conserva. Cada escenario pasa por la descomposición DISC y por
specific_yield. La salida es el rendimiento específico en kWh por kWp, válido para los 300 hogares
(un solo punto, G12).

Ejecutar con ``python -m src.scenarios.generator`` para generar los dos pliegues.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.splits import FOLDS, MAX_STEPS, forecast_grid
from src.generation.matrix import load_weather
from src.generation.pv import specific_yield
from src.scenarios.clearness import clear_sky, decompose
from src.scenarios.error_model import VARIABLES, Climatology, daily_variables, load_params

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "results" / "scenarios"
KT_MAX = 1.1  # Tope del índice de claridad de una hora
BISECTION_STEPS = 40


class ScenarioModel:
    """Parámetros del modelo de error en arreglos, con una fila por variable (kt, temperatura)."""

    def __init__(self, params):
        self.horizon = params["horizon"]
        stack = lambda key: np.array([params["variables"][v][key] for v in VARIABLES], dtype=float)
        self.rho = stack("rho")
        self.phi_forecast = stack("phi_forecast")
        self.phi_member = stack("phi_member")
        self.cross_corr = np.asarray(params["cross_corr_by_month"], dtype=float)
        self.climatology = {v: Climatology.from_dict(params["climatology"][v]) for v in VARIABLES}


@dataclass
class OriginInputs:
    """Las horas del horizonte de un origen, con el clima de ERA5 (la verdad)."""
    times: pd.DatetimeIndex  # final de cada hora, UTC con zona
    clear_ghi: np.ndarray
    ghi: np.ndarray
    temperature: np.ndarray
    wind: np.ndarray
    day_index: np.ndarray  # día de horizonte de cada hora, de 1 a 14
    z_truth: np.ndarray  # (2, 14): puntuaciones normales de kt y temperatura de cada día
    months: np.ndarray  # (14,): mes de cada día


def ar_noise(innovations, phi):
    """Ruido de varianza 1 con memoria AR(1), con un coeficiente por día de antelación (último eje)."""
    noise = np.empty_like(innovations)
    noise[..., 0] = innovations[..., 0]
    for k in range(1, innovations.shape[-1]):
        noise[..., k] = phi[..., k] * noise[..., k - 1] + np.sqrt(1 - phi[..., k] ** 2) * innovations[..., k]
    return noise


def simulate_daily(model, z_truth, months, n_members, rng):
    """Puntuaciones normales diarias del pronóstico (2, H) y de los miembros (2, n, H)."""
    horizon = model.horizon
    cross = model.cross_corr[np.asarray(months) - 1]

    def innovations(n):
        first = rng.standard_normal((n, horizon))
        second = cross * first + np.sqrt(1 - cross ** 2) * rng.standard_normal((n, horizon))
        return np.stack([first, second])

    rho = model.rho[:, None, :]
    scale = np.sqrt(1 - rho ** 2)
    forecast = rho * z_truth[:, None, :] + scale * ar_noise(innovations(1), model.phi_forecast[:, None, :])
    members = rho * forecast + scale * ar_noise(innovations(n_members), model.phi_member[:, None, :])
    return forecast[:, 0, :], members


def rebuild_ghi(truth_kt, clear_ghi, day_index, target_kt, horizon):
    """Radiación horaria con el índice de claridad diario pedido y la forma del día de ERA5.

    A la forma de cada día (truth_kt, índice de claridad de cada hora) se le suma un desplazamiento,
    que se busca por bisección, para que la energía del día dé el índice de target_kt (filas, días).
    truth_kt puede ser una fila compartida o una forma por fila.
    """
    target_kt = np.asarray(target_kt, dtype=float)
    truth_kt = np.asarray(truth_kt, dtype=float)
    if truth_kt.ndim == 1:
        truth_kt = np.broadcast_to(truth_kt, (target_kt.shape[0], len(clear_ghi)))
    member = np.zeros((horizon, len(clear_ghi)))
    inside = day_index >= 1
    member[day_index[inside] - 1, np.flatnonzero(inside)] = 1.0
    clear_day = member @ clear_ghi
    day0 = np.clip(day_index - 1, 0, None)

    lo = np.full(target_kt.shape, -KT_MAX - 1.0)
    hi = np.full(target_kt.shape, KT_MAX + 1.0)
    for _ in range(BISECTION_STEPS):
        mid = (lo + hi) / 2
        kt = np.clip(truth_kt + mid[:, day0], 0, KT_MAX)
        energy = (kt * clear_ghi[None, :]) @ member.T / clear_day
        too_low = energy < target_kt
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)
    kt = np.clip(truth_kt + ((lo + hi) / 2)[:, day0], 0, KT_MAX)
    return kt * clear_ghi[None, :]


def yield_from_weather(times, ghi, temperature, wind):
    """Rendimiento FV (kWh/kWp) de varias filas de clima con las mismas horas (una fila por escenario)."""
    ghi, temperature = np.atleast_2d(ghi), np.atleast_2d(temperature)
    n_rows, n_hours = ghi.shape
    wind = np.broadcast_to(np.asarray(wind, dtype=float), (n_hours,))
    base = times.tz_convert(None).to_numpy().astype("datetime64[ns]")
    stamps = np.repeat(base, n_rows) + np.tile(np.arange(n_rows), n_hours).astype("timedelta64[ns]")
    index = pd.DatetimeIndex(stamps).tz_localize("UTC")
    flat = lambda a: a.T.ravel()
    ghi_series = pd.Series(flat(ghi), index=index)
    parts = decompose(ghi_series)
    weather = pd.DataFrame({
        "temperature_2m": flat(temperature),
        "shortwave_radiation": ghi_series,
        "direct_normal_irradiance": parts["direct_normal_irradiance"],
        "diffuse_radiation": parts["diffuse_radiation"],
        "wind_speed_10m_ms": np.repeat(wind, n_rows),
    }, index=index)
    return specific_yield(weather).to_numpy().reshape(n_hours, n_rows).T


def stacked_yield(inputs, ghi, temperature):
    """Rendimiento FV (kWh/kWp) de varios escenarios con un solo paso por specific_yield.

    Las marcas se repiten una vez por escenario y se desplazan 1 ns cada una para que sean únicas:
    el efecto sobre la posición solar es nulo.
    """
    return yield_from_weather(inputs.times, ghi, temperature, inputs.wind)


def generate_origin(model, inputs, n_members, rng):
    """Escenarios de un origen: la fila 0 es el pronóstico y las siguientes, los miembros."""
    horizon = model.horizon
    forecast_z, member_z = simulate_daily(model, inputs.z_truth, inputs.months, n_members, rng)
    z = np.concatenate([forecast_z[:, None, :], member_z], axis=1)  # (2, filas, H)
    months = np.broadcast_to(inputs.months, z.shape[1:])
    daily = {v: model.climatology[v].from_normal(z[i], months) for i, v in enumerate(VARIABLES)}

    inside = inputs.day_index >= 1
    day0 = np.clip(inputs.day_index - 1, 0, None)
    clear = np.where(inside, inputs.clear_ghi, 0.0)
    truth_kt = np.where(inputs.clear_ghi > 0, inputs.ghi / np.where(inputs.clear_ghi > 0, inputs.clear_ghi, 1), 0)
    truth_kt = np.clip(truth_kt, 0, KT_MAX)
    ghi = rebuild_ghi(truth_kt, clear, inputs.day_index, daily["kt"], horizon)

    member = np.zeros((horizon, len(clear)))
    member[day0[inside], np.flatnonzero(inside)] = 1.0
    truth_day_temperature = (member @ inputs.temperature) / member.sum(axis=1)
    temperature = inputs.temperature[None, :] + (daily["temperature"] - truth_day_temperature[None, :])[:, day0]

    return {
        "specific_yield": stacked_yield(inputs, ghi, temperature),
        "temperature": temperature,
        "kt_daily": daily["kt"],
        "temperature_daily": daily["temperature"],
    }


def load_inputs(weather, fold):
    """Datos de ERA5 alineados con el ForecastGrid del pliegue."""
    grid = forecast_grid(fold)
    clear = clear_sky(weather.index)["ghi"].to_numpy()
    positions = weather.index.get_indexer(pd.DatetimeIndex(grid.target_utc.ravel()).tz_localize("UTC"))
    positions = positions.reshape(grid.target_utc.shape)
    if (positions[grid.in_horizon] < 0).any():
        raise ValueError("ERA5 no cubre todas las horas del horizonte")

    return grid, positions, clear, daily_variables(weather)


def generate_fold(fold, params, n_members=100, seed=0, max_origins=None):
    """Genera los escenarios de todos los orígenes de un pliegue y los devuelve como arreglos."""
    model = ScenarioModel(params)
    weather = load_weather()
    grid, positions, clear, days = load_inputs(weather, fold)
    z_days = pd.DataFrame({v: model.climatology[v].to_normal(days[v]) for v in VARIABLES})

    n_origins = len(grid.origins) if max_origins is None else min(max_origins, len(grid.origins))
    shape = (n_origins, n_members, MAX_STEPS)
    out = {
        "forecast_yield": np.full((n_origins, MAX_STEPS), np.nan, dtype="float32"),
        "member_yield": np.full(shape, np.nan, dtype="float32"),
        "forecast_temperature": np.full((n_origins, MAX_STEPS), np.nan, dtype="float32"),
        "member_temperature": np.full(shape, np.nan, dtype="float32"),
        "forecast_kt": np.full((n_origins, model.horizon), np.nan, dtype="float32"),
        "member_kt": np.full((n_origins, n_members, model.horizon), np.nan, dtype="float32"),
        "truth_kt": np.full((n_origins, model.horizon), np.nan, dtype="float32"),
    }
    seeds = np.random.SeedSequence(seed).spawn(n_origins)
    origin_dates = fold.origin_dates()
    for o in range(n_origins):
        inside = grid.in_horizon[o]
        pos = positions[o][inside]
        dates = pd.date_range(origin_dates[o], periods=model.horizon, freq="D")
        z_truth = z_days.loc[dates, list(VARIABLES)].to_numpy().T
        if np.isnan(z_truth).any():
            raise ValueError(f"Faltan datos diarios de ERA5 en el horizonte del origen {origin_dates[o].date()}")
        inputs = OriginInputs(
            times=weather.index[pos], clear_ghi=clear[pos], ghi=weather["shortwave_radiation"].to_numpy()[pos],
            temperature=weather["temperature_2m"].to_numpy()[pos], wind=weather["wind_speed_10m_ms"].to_numpy()[pos],
            day_index=grid.day[o][inside].astype(int), z_truth=z_truth, months=dates.month.to_numpy(),
        )
        result = generate_origin(model, inputs, n_members, np.random.default_rng(seeds[o]))
        steps = np.flatnonzero(inside)
        out["forecast_yield"][o, steps] = result["specific_yield"][0]
        out["member_yield"][o][:, steps] = result["specific_yield"][1:]
        out["forecast_temperature"][o, steps] = result["temperature"][0]
        out["member_temperature"][o][:, steps] = result["temperature"][1:]
        out["forecast_kt"][o] = result["kt_daily"][0]
        out["member_kt"][o] = result["kt_daily"][1:]
        out["truth_kt"][o] = days.loc[dates, "kt"].to_numpy()
        if (o + 1) % 25 == 0:
            print(f"  {fold.name}: {o + 1}/{n_origins} orígenes")
    out["origins"] = grid.origins[:n_origins].tz_convert(None).to_numpy()
    return out


def save_fold(fold, arrays, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"pv_scenarios_{fold.name}.npz"
    np.savez(path, **arrays)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folds", nargs="+", default=list(FOLDS), choices=list(FOLDS))
    parser.add_argument("--members", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--origins", type=int, default=None, help="Solo los primeros N orígenes (prueba rápida)")
    args = parser.parse_args()
    params = load_params()
    for name in args.folds:
        arrays = generate_fold(FOLDS[name], params, args.members, args.seed, args.origins)
        path = save_fold(FOLDS[name], arrays)
        print(f"{name}: guardado en {path}")


if __name__ == "__main__":
    main()
