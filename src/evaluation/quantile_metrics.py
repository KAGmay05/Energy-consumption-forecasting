"""Métricas de cuantiles e intervalos de predicción (docs/modelado/decisiones.md, sección 3).

Sirve para cualquier modelo que dé cuantiles: el TFT, el LightGBM cuantílico con CQR de cmazorra o
las referencias. Los pronósticos son un array y_q de forma (cuantiles, hogares, orígenes, MAX_STEPS),
alineado con el ForecastGrid del pliegue, como las matrices y_pred de metrics.py. La máscara de
evaluation_mask indica qué horas cuentan. En cada hora, los cuantiles tienen que ir de menor a mayor:
si están cruzados, la evaluación da error, y basta con ordenarlos con np.sort(y_q, axis=0), lo que
nunca aumenta la pinball media.

Un intervalo es un par de cuantiles (inferior, superior). El de (0,1, 0,9) es un intervalo nominal
del 80 %. Para cada cuantil e intervalo se mide:

- Cobertura. De cuantil: % de horas con real ≤ cuantil, que debería ser 100·τ. De intervalo: % de
  horas con real dentro de [inferior, superior], que debería ser su cobertura nominal.
- Anchura. superior − inferior en kWh, y en unidades de la escala del MASE del hogar. A igual
  cobertura, menos anchura es mejor.
- Pinball (pérdida cuantílica), en unidades de la escala del MASE del hogar: 2 × la del cuantil 0,5
  es el MASE de la mediana. La fila «media» de las tablas de cuantiles promedia los cuantiles en cada
  hogar antes de resumir entre hogares. Aproxima el CRPS y es la cifra que ordena los modelos.
- Winkler (puntuación del intervalo). Anchura + (2/α)·(distancia a la que el real queda fuera). Junta
  cobertura y anchura en un número: menos es mejor.

Como en metrics.py, lo escalado se calcula en cada hogar y se resume con la mediana (y, en la
pinball, también la media) entre hogares, y lo "total" junta todas las horas en kWh. Las tablas se
desglosan con los mismos grupos que metrics.evaluate, salvo el paso: día de horizonte, hora local,
franja de día y noche y segmentos.
"""
import warnings

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluation_groupings

QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
INTERVALS = ((0.05, 0.95), (0.1, 0.9), (0.25, 0.75))


def interval_label(interval):
    """Nombre de un intervalo por su cobertura nominal: (0,1, 0,9) -> '80%'."""
    return f"{round(100 * (interval[1] - interval[0])):d}%"


def quantile_label(tau):
    return f"q{tau:g}"


def _interval_positions(quantiles, intervals):
    """Posición en `quantiles` de los extremos de cada intervalo."""
    quantiles = np.asarray(quantiles, dtype="float64")
    positions = []
    for low, high in intervals:
        found = [np.flatnonzero(np.isclose(quantiles, tau)) for tau in (low, high)]
        if any(len(f) != 1 for f in found):
            raise ValueError(f"El intervalo {(low, high)} no está en la lista de cuantiles {tuple(quantiles)}")
        if not low < high:
            raise ValueError(f"Intervalo mal ordenado: {(low, high)}")
        positions.append((found[0][0], found[1][0]))
    return positions


def _check(y_true, y_q, mask, quantiles):
    quantiles = np.asarray(quantiles, dtype="float64")
    if y_q.shape != (len(quantiles), *y_true.shape) or mask.shape != y_true.shape:
        raise ValueError(f"Formas incompatibles: y_q {y_q.shape}, y_true {y_true.shape}, mask {mask.shape}")
    if not (np.all(np.diff(quantiles) > 0) and quantiles[0] > 0 and quantiles[-1] < 1):
        raise ValueError("Los cuantiles deben estar en (0, 1) y ordenados de menor a mayor")
    if np.isnan(y_true[mask]).any():
        raise ValueError("Faltan valores reales en horas que se evalúan")
    for k in range(len(quantiles)):
        if np.isnan(y_q[k][mask]).any():
            raise ValueError(f"El modelo no da el cuantil {quantiles[k]} en horas que se evalúan")
    crossed = 0
    for customer in range(y_true.shape[0]):  # hogar a hogar, para no copiar y_q entero
        q = y_q[:, customer][:, mask[customer]]
        crossed += int((np.diff(q, axis=0) < 0).any(axis=0).sum())
    if crossed:
        raise ValueError(f"Hay {crossed} horas con cuantiles cruzados: ordenarlos antes de evaluar, "
                         "con np.sort(y_q, axis=0)")


def household_quantile_sums(y_true, y_q, mask, quantiles, intervals, groupings):
    """Sumas de cada hogar y grupo para varias agrupaciones, recorriendo cada hogar una sola vez.

    groupings es un dict nombre -> (labels, n_groups), como en metrics.household_sums_by_grouping.
    Devuelve nombre -> dict de matrices (hogares, n_groups[, cuantiles o intervalos]):
    horas, debajo, pinball, dentro, anchura y winkler.
    """
    _check(y_true, y_q, mask, quantiles)
    tau = np.asarray(quantiles, dtype="float64")[:, None]
    positions = _interval_positions(quantiles, intervals)
    alphas = np.array([1.0 - (high - low) for low, high in intervals])
    n_customers, n_q, n_i = y_true.shape[0], len(tau), len(intervals)

    prepared = {}
    for name, (labels, n_groups) in groupings.items():
        labels = np.broadcast_to(labels, y_true.shape)
        if labels.max() >= n_groups:
            raise ValueError(f"{name}: hay etiquetas mayores que el número de grupos")
        sums = {"horas": np.zeros((n_customers, n_groups)),
                "debajo": np.zeros((n_customers, n_groups, n_q)),
                "pinball": np.zeros((n_customers, n_groups, n_q)),
                "dentro": np.zeros((n_customers, n_groups, n_i)),
                "anchura": np.zeros((n_customers, n_groups, n_i)),
                "winkler": np.zeros((n_customers, n_groups, n_i))}
        prepared[name] = (labels, n_groups, sums)

    for customer in range(n_customers):
        use = mask[customer]
        real = y_true[customer][use].astype("float64")
        q = y_q[:, customer][:, use].astype("float64")  # (cuantiles, horas)
        diff = real[None, :] - q
        pinball = np.maximum(tau * diff, (tau - 1.0) * diff)
        below = (diff <= 0).astype("float64")
        inside, width, winkler = [], [], []
        for (i_low, i_high), alpha in zip(positions, alphas):
            low, high = q[i_low], q[i_high]
            inside.append(((real >= low) & (real <= high)).astype("float64"))
            width.append(high - low)
            winkler.append(high - low + (2.0 / alpha) * (np.maximum(low - real, 0) + np.maximum(real - high, 0)))
        per_hour = {"debajo": below, "pinball": pinball, "dentro": np.array(inside),
                    "anchura": np.array(width), "winkler": np.array(winkler)}
        for labels, n_groups, sums in prepared.values():
            groups = labels[customer][use].astype("int64")
            keep = groups >= 0
            groups = groups[keep]
            sums["horas"][customer] = np.bincount(groups, minlength=n_groups)
            for key, values in per_hour.items():
                for j in range(values.shape[0]):
                    sums[key][customer, :, j] = np.bincount(groups, weights=values[j][keep], minlength=n_groups)
    return {name: sums for name, (_, _, sums) in prepared.items()}


def _stack(columns, group_index, item_index):
    """DataFrame con índice (grupo, elemento) a partir de columnas de forma (grupos, elementos)."""
    index = pd.MultiIndex.from_product([group_index, item_index], names=[group_index.name, item_index.name])
    return pd.DataFrame({name: np.asarray(values).reshape(-1) for name, values in columns.items()}, index=index)


def _median_over_households(values):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # grupos sin ningún hogar
        return np.nanmedian(values, axis=0)


def _mean_over_households(values):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # grupos sin ningún hogar
        return np.nanmean(values, axis=0)


def _with_mean(values):
    """Añade al final del último eje la media de los cuantiles: el valor de la fila «media»."""
    return np.concatenate([values, values.mean(axis=-1, keepdims=True)], axis=-1)


def _with_nan(values):
    """Añade al final del último eje un NaN: lo que no tiene sentido en la fila «media»."""
    return np.concatenate([values, np.full((*values.shape[:-1], 1), np.nan)], axis=-1)


def summarize_quantiles(sums, scale, groups, quantiles, intervals):
    """Resume entre hogares las sumas de household_quantile_sums.

    Devuelve (tabla de cuantiles, tabla de intervalos), con índice (grupo, cuantil o intervalo). La
    tabla de cuantiles tiene, después de los cuantiles, la fila «media»: la pinball media de los
    cuantiles, calculada en cada hogar antes de resumir entre hogares.
    """
    groups = pd.Index(groups)
    hours = sums["horas"]
    total_hours = hours.sum(axis=0)
    households = (hours > 0).sum(axis=0)
    has = (hours > 0)[:, :, None]
    s = scale[:, None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        per_hour = lambda key: np.where(has, sums[key] / hours[:, :, None], np.nan)  # noqa: E731
        total = lambda key: sums[key].sum(axis=0) / total_hours[:, None]  # noqa: E731
        nominal_q = np.repeat(100 * np.asarray(quantiles)[None, :], len(groups), axis=0)
        q_items = pd.Index([quantile_label(t) for t in quantiles] + ["media"], name="cuantil")
        below = 100 * total("debajo")
        pinball = _with_mean(per_hour("pinball") / s)  # (hogares, grupos, cuantiles + media)
        q_table = _stack({
            "hogares": np.repeat(households[:, None], len(quantiles) + 1, axis=1),
            "horas": np.repeat(total_hours[:, None], len(quantiles) + 1, axis=1).astype("int64"),
            "nominal": _with_nan(nominal_q),
            "cobertura_total": _with_nan(below),
            "cobertura_mediana": _with_nan(100 * _median_over_households(per_hour("debajo"))),
            "error_cobertura": _with_nan(below - nominal_q),
            "pinball_kwh": _with_mean(total("pinball")),
            "pinball_mediana": _median_over_households(pinball),
            "pinball_media": _mean_over_households(pinball),
        }, groups, q_items)

        nominal_i = np.array([100 * (high - low) for low, high in intervals])[None, :]
        i_items = pd.Index([interval_label(i) for i in intervals], name="intervalo")
        inside = 100 * total("dentro")
        i_table = _stack({
            "hogares": np.repeat(households[:, None], len(intervals), axis=1),
            "horas": np.repeat(total_hours[:, None], len(intervals), axis=1).astype("int64"),
            "nominal": np.repeat(nominal_i, len(groups), axis=0),
            "cobertura_total": inside,
            "cobertura_mediana": 100 * _median_over_households(per_hour("dentro")),
            "error_cobertura": inside - nominal_i,
            "anchura_kwh": total("anchura"),
            "anchura_mediana": _median_over_households(per_hour("anchura") / s),
            "winkler_kwh": total("winkler"),
            "winkler_mediana": _median_over_households(per_hour("winkler") / s),
        }, groups, i_items)
    return q_table, i_table


def evaluate_quantiles(y_true, y_q, mask, grid, scale, quantiles=QUANTILES, intervals=INTERVALS, segments=None):
    """Todas las tablas de métricas de cuantiles de un modelo en un pliegue.

    grid necesita day y hora_local, como un ForecastGrid. Devuelve un dict de DataFrames:
    - cuantiles e intervalos: con todas las horas juntas.
    - cuantiles_<grupo> e intervalos_<grupo> para por_dia, por_hora y noche, los grupos de
      metrics.evaluate salvo el paso.
    - cuantiles_por_segmento e intervalos_por_segmento: si se pasan segmentos (segments.grid_segments),
      uno por segmento y valor.
    - resumen: una fila con las cifras para comparar modelos de un vistazo.
    """
    total = pd.Index(["todas"], name="grupo")
    groupings = {"todas": (np.zeros(grid.day.shape, dtype="int64"), total),
                 **evaluation_groupings(grid, segments, steps=False)}
    sums = household_quantile_sums(
        y_true, y_q, mask, quantiles, intervals,
        {name: (labels, len(index)) for name, (labels, index) in groupings.items()})

    tables = {}
    for name, (_, index) in groupings.items():
        if isinstance(name, tuple):
            continue
        q_table, i_table = summarize_quantiles(sums[name], scale, index, quantiles, intervals)
        if name == "todas":
            tables["cuantiles"], tables["intervalos"] = q_table.droplevel("grupo"), i_table.droplevel("grupo")
        else:
            tables[f"cuantiles_{name}"], tables[f"intervalos_{name}"] = q_table, i_table
    if segments:
        parts = {name: summarize_quantiles(sums[("segmento", name)], scale,
                                           groupings[("segmento", name)][1].rename("valor"), quantiles, intervals)
                 for name in segments}
        tables["cuantiles_por_segmento"] = pd.concat({name: q for name, (q, _) in parts.items()}, names=["segmento"])
        tables["intervalos_por_segmento"] = pd.concat({name: i for name, (_, i) in parts.items()}, names=["segmento"])

    q_t, i_t = tables["cuantiles"], tables["intervalos"]
    tables["resumen"] = pd.DataFrame([{
        "pinball_medio_mediana": q_t.loc["media", "pinball_mediana"],
        "pinball_medio_kwh": q_t.loc["media", "pinball_kwh"],
        "error_cobertura_abs_medio": i_t["error_cobertura"].abs().mean(),
        "anchura_media_mediana": i_t["anchura_mediana"].mean(),
        "winkler_medio_mediana": i_t["winkler_mediana"].mean(),
    }])
    return tables


def mean_from_quantiles(y_q, quantiles, right_tail="exponencial"):
    """Pronóstico puntual de la media a partir de los cuantiles: ∫ Q(τ) dτ entre 0 y 1.

    La mediana de un consumo asimétrico queda por debajo de la media (en validación, un 15 % menos
    de energía), y es la media lo que se compara con el umbral de decisiones.md y lo que suma la
    batería. y_q tiene forma (cuantiles, ...) y el resultado, la forma de y_q[0].

    - Entre el primer y el último cuantil, regla del trapecio.
    - Cola izquierda (τ < τ_primero): valores repartidos de forma uniforme entre
      max(q_primero − (q_segundo − q_primero), 0) y q_primero.
    - Cola derecha (τ > τ_último): con "exponencial", el exceso sobre el último cuantil decae de forma
      exponencial, con la tasa que dan los dos últimos cuantiles; con "simple", el exceso medio es
      igual a la distancia entre los dos últimos cuantiles.

    Es una aproximación: con distribuciones gamma y lognormal parecidas a las del consumo, el error
    de la media es de unos ±3 % (tests/test_quantile_metrics.py). Un NaN en cualquier cuantil da NaN.
    """
    tau = np.asarray(quantiles, dtype="float64")
    if len(tau) < 3 or y_q.shape[0] != len(tau):
        raise ValueError(f"Hacen falta al menos 3 cuantiles y y_q de forma (cuantiles, ...): {y_q.shape}")
    if right_tail not in ("exponencial", "simple"):
        raise ValueError(f"Cola derecha desconocida: {right_tail}")
    mean = np.zeros(y_q.shape[1:], dtype="float32")
    for i in range(len(tau) - 1):  # un cuantil cada vez: evita copias de todo el array
        mean += float(0.5 * (tau[i + 1] - tau[i])) * (y_q[i] + y_q[i + 1])
    mean += float(tau[0]) * np.maximum(y_q[0] - 0.5 * (y_q[1] - y_q[0]), 0.0)
    gap = y_q[-1] - y_q[-2]
    excess = gap / float(np.log((1 - tau[-2]) / (1 - tau[-1]))) if right_tail == "exponencial" else gap
    mean += float(1 - tau[-1]) * (y_q[-1] + excess)
    return mean


def evaluate_quantile_forecast(context, y_q, quantiles=QUANTILES, intervals=INTERVALS):
    """evaluate_quantiles con un EvaluationContext de runner.prepare."""
    return evaluate_quantiles(context.y_true, y_q, context.mask, context.grid, context.scale,
                              quantiles, intervals, context.segments)


def combine_quantile_tables(results):
    """Junta las tablas de varios modelos: dict modelo -> tablas pasa a dict tabla -> DataFrame con nivel modelo."""
    names = next(iter(results.values())).keys()
    return {table: pd.concat({model: tables[table] for model, tables in results.items()}, names=["modelo"])
            for table in names}
