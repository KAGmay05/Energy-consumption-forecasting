"""Modelo de energía para semanas y meses (docs/modelado/semanas_meses.md).

Pronostica la energía de un bloque de 7 o 28 días que empieza `lead` días después del origen. Es una
media ponderada de dos estimaciones de la energía diaria del bloque:

    pronóstico = longitud · [w · reciente + (1 − w) · año anterior],   w = w0 · exp(−lead / tau)

- reciente: la media de los últimos días antes del origen.
- año anterior: la media del mismo bloque 364 días antes, ampliado smooth_days por cada lado para que
  no dependa de los días concretos de una sola semana. Si hay dos años anteriores, se promedian.

Las dos se corrigen por la época: la diferencia entre el frío y el calor normales de las fechas del
bloque (ERA5 de 1981 a 2010) y los que hubo en los días de los que sale cada una, según la respuesta
de cada hogar al clima. El peso de lo reciente baja con la antelación, porque una desviación del consumo dura semanas, no
meses (forecasting_eda.ipynb, sección 4.3).

Los cuantiles salen del error relativo del modelo en bloques ya conocidos: los cuantiles del cociente
real / pronóstico, por longitud y antelación, multiplican cada pronóstico.

**Solo usa días anteriores al origen**, también dentro del periodo de ajuste (decisiones.md, sección
8), y nunca el clima que hizo en el bloque.

Ejecutar como módulo para evaluarlo en validación y guardar las tablas y los pronósticos:

    python -m src.models.energy_model
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import energy_scale
from src.evaluation.panel import load_panel
from src.evaluation.quantile_metrics import INTERVALS, QUANTILES, household_quantile_sums, summarize_quantiles
from src.evaluation.runner import RESULTS_DIR, save_tables
from src.evaluation.splits import FOLDS, VALIDATION, local_midnight_utc
from src.features.calendar import day_calendar, local_date
from src.features.climate_response import HEAT_BASE_C, regression_slopes, shrink
from src.features.weather import COLD_C, load_climatology_temperature, load_temperature
from src.models.energy_baselines import (
    BLOCK_DAYS, LEADS, YEAR_DAYS, block_forecasts, block_starts, block_threshold, daily_energy,
    estimated_cl_days, evaluate_blocks,
)

REFIT_DAYS = 28        # cada cuántos días se reestima la respuesta de los hogares al clima
MIN_FIT_DAYS = 56      # historia mínima para estimarla
MIN_DEGREE_DAYS = 10   # días con frío (o con calor) que hacen falta para estimar la respuesta a él
MIN_WINDOW_DAYS = 5    # días con dato que necesita la media de una ventana
HOUSEHOLD_GROUPS = 5   # grupos de hogares con los que se calculan los cuantiles en validación
MIN_ADJUSTED = 0.2     # la corrección por la época no deja lo reciente por debajo de esta fracción


@dataclass(frozen=True)
class Config:
    """Parámetros de la fórmula. Los valores por defecto son los elegidos en validación, los mismos para
    la semana y el mes (scripts/energy_model_search.py)."""
    w0: float = 0.9           # peso de lo reciente con antelación 0
    tau: float = 180.0        # días en que ese peso se divide por e
    recent_days: int = 42     # días anteriores al origen que forman lo reciente
    smooth_days: int = 28     # días que se amplía por cada lado el bloque del año anterior
    seasonal: bool = True     # corregir las dos estimaciones por la época del bloque

    def __post_init__(self):
        if not 0 <= self.w0 <= 1 or not self.tau > 0:
            raise ValueError("w0 debe estar en [0, 1] y tau debe ser positivo")
        if self.recent_days < MIN_WINDOW_DAYS or self.smooth_days < 0:
            raise ValueError(f"recent_days debe ser al menos {MIN_WINDOW_DAYS}, y smooth_days, no negativo")

    def weight(self, lead):
        return self.w0 * np.exp(-lead / self.tau)


def daily_degrees(temperature, days):
    """Grados de frío y de calor de cada día local: matriz (2, días), alineada con days.

    temperature es la Series horaria de weather.load_temperature. El frío son los grados que le faltan
    a la media del día para llegar a COLD_C, y el calor, los que su máxima pasa de HEAT_BASE_C. Un día
    sin todas sus horas vale NaN.
    """
    by_day = temperature.groupby(np.asarray(local_date(temperature.index)))
    table = by_day.agg(["mean", "max", "count"]).reindex(days)
    hours = (local_midnight_utc(days + np.timedelta64(1, "D")) - local_midnight_utc(days)) / np.timedelta64(1, "h")
    degrees = np.stack([np.clip(COLD_C - table["mean"].to_numpy(), 0, None),
                        np.clip(table["max"].to_numpy() - HEAT_BASE_C, 0, None)])
    degrees[:, table["count"].to_numpy() != np.asarray(hours)] = np.nan
    return degrees


def normal_degrees(temperature, days, smooth_days=7):
    """Grados de frío y de calor normales de cada fecha, (2, días), según una serie larga de temperatura.

    Es la media, entre todos los años de la serie, de los grados de las mismas fechas y de los
    smooth_days anteriores y posteriores. Solo depende del día del año, así que también se conoce la de
    los días futuros. La serie tiene que acabar antes de los datos de consumo.
    """
    history = pd.date_range(local_date(temperature.index).min(), local_date(temperature.index).max())
    by_date = pd.DataFrame(daily_degrees(temperature, history).T).groupby(history.dayofyear).mean()
    by_date = by_date.reindex(range(1, 366))  # el 31 de diciembre bisiesto usa el valor del día 365
    padded = pd.concat([by_date.iloc[-smooth_days:], by_date, by_date.iloc[:smooth_days]]) if smooth_days else by_date
    smoothed = padded.rolling(2 * smooth_days + 1, center=True).mean().dropna().to_numpy()
    return smoothed[np.minimum(days.dayofyear.to_numpy(), 365) - 1].T


def window_means(values, first, last):
    """Media de cada fila en las ventanas de días [first, last), sin contar los días sin dato.

    values es (filas, días), y first y last, un vector con una posición por ventana. Una ventana con
    menos de MIN_WINDOW_DAYS días con dato vale NaN.
    """
    present = np.isfinite(values)
    zeros = np.zeros((len(values), 1))
    total = np.concatenate([zeros, np.cumsum(np.where(present, values, 0.0), axis=1)], axis=1)
    count = np.concatenate([zeros, np.cumsum(present, axis=1)], axis=1)
    n = count[:, last] - count[:, first]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n >= MIN_WINDOW_DAYS, (total[:, last] - total[:, first]) / n, np.nan)


class EnergyModel:
    """Pronóstico de bloques para todos los hogares.

    - energy y days: los de energy_baselines.daily_energy, (hogares, días) y sus fechas. days tiene que
      incluir los días de los bloques que se pronostican; si aún no han llegado, su energía es NaN.
    - degrees: los de daily_degrees, con NaN en los días que aún no han llegado.
    - normals: los de normal_degrees, (2, días). Si es None, el clima que se espera en el bloque es el
      de las mismas fechas de los años anteriores: es una variante descartada (semanas_meses.md, 3).

    Se llama con (starts, lead, length), como pide evaluate_blocks, y devuelve kWh (hogares, bloques).
    """

    def __init__(self, energy, days, degrees, normals=None, config=None):
        self.energy, self.days, self.degrees, self.normals = energy, days, degrees, normals
        self.config = config or Config()
        self._not_working = (~day_calendar(days)["laborable"].to_numpy()).astype("float64")
        self._response = {}

    def climate_response(self, day):
        """kWh por día y por grado de frío y de calor de cada hogar, (2, hogares), con los días anteriores a day.

        Regresión de la energía diaria de cada hogar frente a los grados del día y a si es laborable,
        contraída hacia la mediana de los hogares (climate_response.shrink). Si ha habido pocos días de
        frío o de calor, la respuesta a ellos es 0: aún no se puede estimar.
        """
        if day not in self._response:
            slopes = np.zeros((2, len(self.energy)))
            degrees = self.degrees[:, :day]
            enough = np.flatnonzero((degrees > 0).sum(axis=1) >= MIN_DEGREE_DAYS)
            if day >= MIN_FIT_DAYS and len(enough):
                use = np.isfinite(degrees).all(axis=0)
                history = self.energy[:, :day]
                level = np.nanmean(history, axis=1)
                design = np.column_stack([np.ones(use.sum()), self._not_working[:day][use], degrees[enough][:, use].T])
                coefs, errors = regression_slopes((history[:, use] / level[:, None]).T, design)
                for column, kind in enumerate(enough, start=2):
                    slopes[kind] = shrink(coefs[:, column], errors[:, column]) * level
            self._response[day] = slopes
        return self._response[day]

    def _seasonal_shift(self, origins, degrees_from, degrees_to):
        """kWh por día que cambia el consumo de cada hogar entre dos climas, (hogares, bloques)."""
        refits = origins // REFIT_DAYS * REFIT_DAYS  # nunca posterior al origen
        shift = np.zeros((len(self.energy), len(origins)))
        for day in np.unique(refits):
            blocks = refits == day
            shift[:, blocks] = self.climate_response(day).T @ (degrees_to - degrees_from)[:, blocks]
        return np.nan_to_num(shift, nan=0.0)  # sin clima de alguna de las dos épocas no se corrige

    def estimates(self, starts, lead, length, config=None):
        """Las dos estimaciones de la energía diaria del bloque, reciente y año anterior, (hogares, bloques)."""
        config = config or self.config
        starts = np.asarray(starts)
        origins = starts - lead
        if lead < 0 or origins.min() < MIN_WINDOW_DAYS:
            raise ValueError("Hay bloques sin historia suficiente antes del origen")
        first = np.maximum(origins - config.recent_days, 0)
        recent = window_means(self.energy, first, origins)
        recent_degrees = window_means(self.degrees, first, origins)

        years, years_degrees = [], []
        for shift in range(YEAR_DAYS, int(starts.max()) + 1, YEAR_DAYS):
            same_block = starts - shift
            usable = (same_block >= 0) & (same_block + length <= origins)
            first = np.clip(same_block - config.smooth_days, 0, origins)
            last = np.clip(same_block + length + config.smooth_days, 0, origins)  # nunca pasa del origen
            years.append(np.where(usable, window_means(self.energy, first, last), np.nan))
            years_degrees.append(np.where(usable, window_means(self.degrees, first, last), np.nan))
        previous, previous_degrees = nan_mean(years, recent.shape), nan_mean(years_degrees, recent_degrees.shape)

        if config.seasonal:
            if self.normals is None:
                expected = previous_degrees
            else:
                expected = window_means(self.normals, starts, starts + length)
                shift = self._seasonal_shift(origins, previous_degrees, expected)
                previous = np.maximum(previous + shift, MIN_ADJUSTED * previous)
            shift = self._seasonal_shift(origins, recent_degrees, expected)
            recent = np.maximum(recent + shift, MIN_ADJUSTED * recent)
        return recent, previous

    def __call__(self, starts, lead, length):
        return length * blend(*self.estimates(starts, lead, length), self.config.weight(lead))


def nan_mean(arrays, shape):
    """Media elemento a elemento sin contar los NaN, con NaN donde no hay ninguno."""
    if not arrays:
        return np.full(shape, np.nan)
    stacked = np.stack(arrays)
    n = np.isfinite(stacked).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n > 0, np.nansum(stacked, axis=0) / n, np.nan)


def blend(recent, previous, weight):
    """Media ponderada de las dos estimaciones. Si falta una, se usa la otra."""
    mixed = weight * recent + (1 - weight) * previous
    return np.where(np.isfinite(mixed), mixed, np.where(np.isfinite(recent), recent, previous))


def household_groups(n_households, seed=0):
    """Reparte los hogares al azar en HOUSEHOLD_GROUPS grupos del mismo tamaño."""
    return np.random.default_rng(seed).permutation(n_households) % HOUSEHOLD_GROUPS


def relative_quantiles(real, predicted, quantiles=QUANTILES):
    """Cuantiles del cociente real / pronóstico con todos los hogares y bloques juntos: (cuantiles,)."""
    use = np.isfinite(real) & np.isfinite(predicted) & (predicted > 0)
    if not use.any():
        raise ValueError("No hay bloques conocidos para calcular los cuantiles")
    return np.quantile(real[use] / predicted[use], quantiles)


def grouped_quantiles(real, predicted, groups, quantiles=QUANTILES):
    """Cuantiles de cada bloque cuando el error relativo de un hogar sale de los otros grupos de hogares.

    Es lo que se usa en validación, donde no hay un año anterior en el que medir el error del modelo.
    Ningún hogar interviene en sus propios cuantiles, pero sí los bloques de las mismas fechas, así que
    la cobertura que se mide es algo optimista. Devuelve (cuantiles, hogares, bloques).
    """
    y_q = np.empty((len(quantiles), *predicted.shape))
    for group in np.unique(groups):
        inside = groups == group
        ratios = relative_quantiles(real[~inside], predicted[~inside], quantiles)
        y_q[:, inside] = ratios[:, None, None] * predicted[inside]
    return y_q


def evaluate_block_quantiles(real, y_q, block_scale):
    """Tablas de cuantiles y de intervalos por antelación, y con todas las antelaciones juntas.

    real es (hogares, bloques, antelaciones) e y_q añade delante los cuantiles. Las métricas son las de
    quantile_metrics.py, con bloques en lugar de horas y en unidades de block_scale, la energía media de
    un bloque del hogar.
    """
    mask = np.isfinite(real) & np.isfinite(y_q).all(axis=0)
    by_lead = np.broadcast_to(np.arange(real.shape[2]), real.shape[1:])
    groupings = {"por_antelacion": (by_lead, pd.Index(LEADS, name="antelacion")),
                 "todas": (np.zeros_like(by_lead), pd.Index(["todas"], name="antelacion"))}
    sums = household_quantile_sums(real, y_q, mask, QUANTILES, INTERVALS,
                                   {name: (labels, len(index)) for name, (labels, index) in groupings.items()})
    tables = {}
    for name, (_, index) in groupings.items():
        q_table, i_table = summarize_quantiles(sums[name], block_scale, index, QUANTILES, INTERVALS)
        suffix = "" if name == "todas" else f"_{name}"
        for kind, table in (("cuantiles", q_table), ("intervalos", i_table)):
            table = table.rename(columns={"horas": "bloques"})
            tables[f"{kind}{suffix}"] = table.droplevel("antelacion") if name == "todas" else table
    return tables


def load_model(panel):
    """El modelo con la configuración elegida y los datos del proyecto."""
    energy, days = daily_energy(panel)
    return EnergyModel(energy, days, daily_degrees(load_temperature(), days),
                       normal_degrees(load_climatology_temperature(), days))


def save_blocks(path, y_q, mean, starts, customers):
    """Guarda los pronósticos en kWh para la simulación (docs/modelado/semanas_meses.md, sección 4).

    El archivo .npz tiene:
    - quantiles: los cuantiles, de menor a mayor.
    - y_q: float32 (cuantiles, hogares, bloques, antelaciones), energía de todo el bloque.
    - media: float32 (hogares, bloques, antelaciones), el pronóstico puntual.
    - inicios: día local en que empieza cada bloque.
    - antelaciones: días entre el origen y el inicio. El origen es inicio − antelación.
    - customers: número de hogar de cada fila.
    """
    np.savez_compressed(path, quantiles=np.array(QUANTILES), y_q=y_q.astype("float32"), media=mean.astype("float32"),
                        inicios=starts.to_numpy().astype("datetime64[D]"), antelaciones=np.array(LEADS),
                        customers=customers)


def load_blocks(path):
    """Lee un archivo de save_blocks como dict de arrays."""
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def run(fold, allow_test=False, output_dir=RESULTS_DIR):
    """Evalúa el modelo en un pliegue y guarda en output_dir las tablas y los pronósticos."""
    if fold.name == "test" and not allow_test:
        raise PermissionError("El pliegue de test se usa una sola vez por modelo: pasar allow_test=True")
    panel = load_panel()
    model = load_model(panel)
    scale = energy_scale(panel, fold)
    target = np.where(estimated_cl_days(panel), np.nan, model.energy)
    tables = {"bloques": evaluate_blocks(panel, fold, scale, models={"modelo": model})}

    # La referencia de los cuantiles es la que fija el umbral en validación
    validation = tables["bloques"]
    if fold is not VALIDATION:
        validation = evaluate_blocks(panel, VALIDATION, energy_scale(panel, VALIDATION))
    references = block_threshold(validation)["referencia"]
    groups = household_groups(len(panel.customers))

    def forecasts(block, length, lead, of_fold):
        real, candidates = block_forecasts(model.energy, model.days, of_fold, length, lead, target)
        return real, {"modelo": model(block_starts(model.days, of_fold, length), lead, length),
                      "referencia": candidates[references[block, lead]]}

    quantile_tables = {}
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for block, length in BLOCK_DAYS.items():
        real, mean, y_q = [], [], {"modelo": [], "referencia": []}
        for lead in LEADS:
            block_real, predicted = forecasts(block, length, lead, fold)
            real.append(block_real)
            mean.append(predicted["modelo"])
            if fold is not VALIDATION:  # los bloques conocidos son los del año de validación
                known_real, known = forecasts(block, length, lead, VALIDATION)
            for name, values in predicted.items():
                if fold is VALIDATION:
                    y_q[name].append(grouped_quantiles(block_real, values, groups))
                else:
                    y_q[name].append(relative_quantiles(known_real, known[name])[:, None, None] * values)
        real, mean = np.stack(real, axis=2), np.stack(mean, axis=2)
        y_q = {name: np.stack(values, axis=3) for name, values in y_q.items()}
        real = np.where(np.isfinite(y_q["referencia"]).all(axis=0), real, np.nan)  # los dos, en los mismos bloques
        for name, values in y_q.items():
            for table, rows in evaluate_block_quantiles(real, values, length * scale).items():
                quantile_tables.setdefault(table, {})[block, name] = rows
        path = Path(output_dir) / f"bloques_{block}_{fold.name}.npz"
        starts = model.days[block_starts(model.days, fold, length)]
        save_blocks(path, y_q["modelo"], mean, starts, panel.customers)
        print(f"Guardado: {path}")

    tables.update({name: pd.concat(parts, names=["bloque", "modelo"]) for name, parts in quantile_tables.items()})
    save_tables(tables, output_dir, f"energia_{fold.name}")
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evalúa el modelo de energía para semanas y meses")
    parser.add_argument("--fold", choices=list(FOLDS), default="validacion")
    parser.add_argument("--confirmo-test", action="store_true",
                        help="Necesario para evaluar en test, que se usa una sola vez (decisiones.md, sección 2)")
    args = parser.parse_args()

    results = run(FOLDS[args.fold], allow_test=args.confirmo_test)
    pd.set_option("display.width", 200)
    for title, column in (("Error", "error_mediana"), ("Sesgo total", "sesgo_total")):
        print(f"\n{title} por antelación, en %:")
        print(results["bloques"][column].unstack("antelacion").round(1).to_string())
    print("\nPinball media por antelación:")
    pinball = results["cuantiles_por_antelacion"].xs("media", level="cuantil")["pinball_mediana"]
    print(pinball.unstack("antelacion").round(4).to_string())
    print("\nIntervalos, con todas las antelaciones juntas:")
    print(results["intervalos"][["cobertura_total", "cobertura_mediana", "anchura_mediana", "winkler_mediana"]]
          .round(3).to_string())
