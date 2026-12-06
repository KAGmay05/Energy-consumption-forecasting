"""Compara los cuantiles de varios modelos: TFT, LightGBM con CQR, etc. (docs/modelado/tft.md, sección 4).

Cada modelo entrega un archivo .npz con dos arrays, el contrato común:

    quantiles  (n_q,)                                   p. ej. [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    y_q        (n_q, hogares, orígenes, MAX_STEPS)      kWh, alineado con el ForecastGrid del pliegue

El TFT lo guarda como data/results/cuantiles_tft_<pliegue>.npz. El LightGBM con CQR de cmazorra debe
guardarlo igual (np.savez(ruta, quantiles=..., y_q=...)), con NaN fuera del horizonte.

Se evalúan solo los cuantiles e intervalos que tienen todos los modelos, sobre las mismas horas.

    python -m src.evaluation.comparar_cuantiles --fold validacion \
        --modelo tft=data/results/cuantiles_tft_validacion.npz \
        --modelo lightgbm_cqr=data/results/cuantiles_lightgbm_cqr_validacion.npz

El TFT calibrado con CQR es otro modelo más: tft_model.py guarda cuantiles_tft_cqr_<pliegue>.npz, ya
calibrado con los últimos 42 orígenes del periodo de ajuste (nunca con orígenes del año evaluado, cuyos
horizontes se solapan con los evaluados). Aquí no se calibra nada.

    ... --modelo tft=...cuantiles_tft_validacion.npz --modelo tft_cqr=...cuantiles_tft_cqr_validacion.npz \
        --modelo lightgbm_cqr=...
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.quantile_metrics import INTERVALS, combine_quantile_tables, evaluate_quantiles, interval_label
from src.evaluation.runner import RESULTS_DIR, prepare, save_tables
from src.evaluation.splits import FOLDS


def load_forecast(path):
    """Lee un .npz del contrato común y devuelve (quantiles, y_q)."""
    data = np.load(path)
    if "quantiles" not in data or "y_q" not in data:
        raise ValueError(f"{path}: el .npz necesita los arrays 'quantiles' y 'y_q'")
    return np.asarray(data["quantiles"], dtype="float64"), data["y_q"]


def common_quantiles(quantile_lists):
    """Cuantiles que están en todas las listas (con tolerancia), ordenados."""
    first = quantile_lists[0]
    return np.array([t for t in first if all(np.isclose(other, t).any() for other in quantile_lists[1:])])


def select(quantiles, y_q, wanted):
    """Se queda con los cuantiles de `wanted`, en su orden."""
    positions = [int(np.flatnonzero(np.isclose(quantiles, t))[0]) for t in wanted]
    return y_q[positions]


def common_intervals(quantiles, intervals=INTERVALS):
    return tuple(i for i in intervals if all(np.isclose(quantiles, tau).any() for tau in i))


def compare(context, forecasts, intervals=INTERVALS):
    """Tablas de métricas de cuantiles de varios modelos sobre las mismas horas.

    forecasts es un dict modelo -> (quantiles, y_q). Se evalúan los cuantiles e intervalos comunes.
    """
    quantiles = common_quantiles([q for q, _ in forecasts.values()])
    intervals = common_intervals(quantiles, intervals)
    if len(quantiles) < 3 or not intervals:
        raise ValueError(f"Los modelos no comparten cuantiles suficientes: {quantiles}")
    results = {name: evaluate_quantiles(context.y_true, select(q, y_q, quantiles), context.mask, context.grid,
                                        context.scale, quantiles, intervals, context.segments)
               for name, (q, y_q) in forecasts.items()}
    return combine_quantile_tables(results)


def headline(tables):
    """Tabla corta de comparación: una fila por modelo e intervalo, con lo que decide quién es mejor."""
    table = tables["intervalos"][["nominal", "cobertura_total", "error_cobertura", "anchura_mediana",
                                  "winkler_mediana"]].copy()
    table = table.join(tables["resumen"].droplevel(1)[["pinball_medio_mediana"]], on="modelo")
    return table.round(3)


def to_markdown(tables):
    """Texto en markdown para pegar en docs/modelado/resultados.md."""
    table = headline(tables).reset_index()
    columns = list(table.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compara cuantiles de varios modelos")
    parser.add_argument("--fold", choices=list(FOLDS), default="validacion")
    parser.add_argument("--confirmo-test", action="store_true")
    parser.add_argument("--modelo", action="append", required=True, metavar="NOMBRE=RUTA.npz")
    args = parser.parse_args()

    forecasts = {}
    for item in args.modelo:
        name, _, path = item.partition("=")
        forecasts[name] = load_forecast(path)

    context = prepare(FOLDS[args.fold], allow_test=args.confirmo_test)
    tables = compare(context, forecasts)
    pd.set_option("display.width", 220)
    print(headline(tables).to_string())
    save_tables(tables, RESULTS_DIR, f"comparacion_cuantiles_{args.fold}")
    path = Path(RESULTS_DIR) / f"comparacion_cuantiles_{args.fold}.md"
    path.write_text(to_markdown(tables) + "\n", encoding="utf-8")
    print(f"Guardado: {path}")
