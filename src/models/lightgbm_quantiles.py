"""LightGBM cuantílico calibrado con CQR, y residuos para el Monte Carlo (docs/modelado/decisiones.md, sección 3).

Parte de Config() de lightgbm_model.py sin cambiarla: mismas variables, filas, pesos e hiperparámetros.
Solo cambia la pérdida. El pronóstico puntual sigue siendo el del modelo L2 de lightgbm_model.py.

- Un modelo por cuantil de QUANTILES, con objective="quantile". Cada uno elige su número de árboles
  con la parada temprana de la v1.
- Los cuantiles de cada hora se ordenan, porque con un modelo por cuantil se pueden cruzar, y no bajan
  de 0, como en el TFT.
- CQR (cqr.py). Los modelos de la parada temprana, entrenados con los orígenes cuyo horizonte acaba
  antes del 7 de mayo, pronostican los 42 orígenes del 7 de mayo al 17 de junio, y de ahí salen las
  correcciones. Se aplican a los pronósticos de los modelos reentrenados con todo el periodo de ajuste.
  Son los mismos 42 orígenes de la parada temprana, así que no son del todo ajenos al modelo: de ellos
  depende el número de árboles, aunque ninguna de sus horas se usa para ajustar los árboles.
- Los residuos son los del modelo puntual (L2) de la parada temprana en esos mismos 42 orígenes: son
  fuera de muestra y no tocan el año evaluado.

Ejecutar como módulo:

    python -m src.models.lightgbm_quantiles

Guarda en data/results/ las tablas lightgbm_<pliegue>_*.parquet y lightgbm_cqr_<pliegue>_*.parquet,
los modelos, residuos_lightgbm_<pliegue>.npz y los dos archivos del contrato de cuantiles:
cuantiles_lightgbm_<pliegue>.npz, sin calibrar, y cuantiles_lightgbm_cqr_<pliegue>.npz, calibrado y
con el array correcciones. Estos dos ocupan 1 GB cada uno: --salida los guarda en otra carpeta.
"""
import argparse
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import cqr
from src.evaluation.panel import load_panel
from src.evaluation.quantile_metrics import INTERVALS, QUANTILES, evaluate_quantile_forecast
from src.evaluation.runner import RESULTS_DIR, prepare, save_tables
from src.evaluation.splits import FOLDS, HISTORY_DAYS, MAX_STEPS, evaluation_mask, forecast_grid, gather
from src.features.weather import load_weather_features
from src.models.baselines import recent_hours
from src.models.lightgbm_model import (Config, build_features, chunks, fit_period_fold, predict, split_origins,
                                       subgrid, training_data)

POINT = "puntual"  # clave del modelo L2 entre los modelos de la parada temprana


def _check_config(config):
    if config.target != "ratio" or config.log_target:
        raise ValueError("Los cuantiles solo están preparados para target='ratio' sin log_target")
    if config.early_stopping_days is None:
        raise ValueError("Hace falta early_stopping_days: esos orígenes son los de calibración")


def quantile_params(config, tau):
    return {**config.params, "seed": config.seed, "objective": "quantile", "alpha": tau}


def train_quantiles(panel, fold, weather, config=None, quantiles=QUANTILES):
    """Entrena un modelo por cuantil. Devuelve (modelos de la parada temprana, modelos reentrenados).

    Son dicts cuantil -> modelo. El primero incluye además el modelo puntual L2, con la clave POINT,
    que es el de la v1 antes de reentrenarse. Las filas son las mismas para todos los modelos, así que
    las variables se construyen una sola vez.
    """
    import lightgbm as lgb

    config = config or Config()
    _check_config(config)
    categorical = ["hogar"] if config.use_customer else []

    def dataset(origins=None, reference=None):
        X, y, w = training_data(panel, fold, weather, config, origins)
        data = lgb.Dataset(X, y, weight=w, feature_name=config.features, categorical_feature=categorical,
                           reference=reference, params={**config.params, "seed": config.seed})
        return data.construct()  # libera X

    params = {tau: quantile_params(config, tau) for tau in quantiles}
    params[POINT] = {**config.params, "seed": config.seed}

    train_origins, valid_origins = split_origins(forecast_grid(fit_period_fold(fold)), config.early_stopping_days)
    train_set = dataset(train_origins)
    valid_set = dataset(valid_origins, reference=train_set)
    stopped = {}
    for key, model_params in params.items():
        stopped[key] = lgb.train(
            model_params, train_set, num_boost_round=config.num_boost_round, valid_sets=[valid_set],
            callbacks=[lgb.early_stopping(config.early_stopping_rounds, verbose=False)])
        print(f"Parada temprana, {key}: {stopped[key].best_iteration} árboles", flush=True)
    if not config.refit:
        return stopped, {tau: stopped[tau] for tau in quantiles}

    del train_set, valid_set
    full_set = dataset()
    refitted = {}
    for tau in quantiles:
        refitted[tau] = lgb.train(params[tau], full_set, num_boost_round=stopped[tau].best_iteration)
        print(f"Reentrenado: {tau}", flush=True)
    return stopped, refitted


def predict_quantiles(models, panel, grid, weather, config=None, quantiles=QUANTILES):
    """Cuantiles ordenados en kWh: float32 (cuantiles, hogares, orígenes, MAX_STEPS), NaN fuera del horizonte."""
    config = config or Config()
    _check_config(config)
    y_q = np.full((len(quantiles), len(panel.customers), len(grid.origins), MAX_STEPS), np.nan, dtype="float32")
    for origins in chunks(len(grid.origins), config.origin_chunk):
        chunk = subgrid(grid, origins)
        X, scale = build_features(panel, chunk, weather, config)
        rows = X.reshape(-1, X.shape[-1])
        values = np.stack([models[tau].predict(rows).reshape(X.shape[:-1]) for tau in quantiles])
        values = np.sort(np.maximum(values, 0.0), axis=0) * scale[None, :, :, None]
        values[:, :, ~chunk.in_horizon] = np.nan
        y_q[:, :, origins] = values
    return y_q


def calibration_set(panel, fold, config):
    """Los orígenes de calibración, los mismos de la parada temprana: (ForecastGrid, real, máscara).

    La máscara es la de la evaluación: horas con dato, sin CL estimado y de pares hogar-origen completos.
    """
    full = forecast_grid(fit_period_fold(fold))
    _, origins = split_origins(full, config.early_stopping_days)
    grid = subgrid(full, origins)
    return grid, gather(panel, "demand_kwh", grid), evaluation_mask(panel, full)[:, origins]


def calibrate_in_place(y_q, day, scale, corrections, quantiles=QUANTILES, intervals=INTERVALS, chunk=20):
    """cqr.apply por bloques de orígenes sobre el mismo array, para no tener varias copias de 1 GB."""
    for origins in chunks(y_q.shape[2], chunk):
        block = slice(origins[0], origins[-1] + 1)
        y_q[:, :, block] = cqr.apply(y_q[:, :, block], day[block], scale, corrections, quantiles, intervals)
    return y_q


def save_residuals(path, y_true, forecast, mask, scale, panel, grid):
    """Guarda los residuos del pronóstico puntual para el Monte Carlo (docs/modelado/formato_residuos.md).

    El archivo .npz sigue el de save_forecast (lightgbm_model.py):
    - residuos: float32 (hogares, orígenes, MAX_STEPS), real − pronóstico en kWh, así que un escenario
      es pronóstico + residuo. NaN fuera del horizonte y en las horas que no se evalúan.
    - escala: (hogares, orígenes), el consumo medio del hogar en los 28 días anteriores al origen, en
      kWh por hora. residuos / escala da el residuo relativo, para llevarlo a otra época del año.
    - customers, origins, target_utc y day: como en save_forecast.
    """
    residuals = np.where(mask, y_true - forecast, np.nan)
    np.savez_compressed(path, residuos=residuals.astype("float32"), escala=scale.astype("float32"),
                        customers=panel.customers, origins=grid.origins.tz_convert(None).to_numpy(),
                        target_utc=grid.target_utc, day=grid.day)


def origin_scale(panel, grid):
    """La escala del modelo: consumo medio del hogar en los 28 días anteriores a cada origen."""
    scale = recent_hours(panel, grid, 24 * HISTORY_DAYS).mean(axis=2)
    return np.where(scale > 0, scale, np.nan)


def run(fold, allow_test=False, config=None, output_dir=RESULTS_DIR, quantile_dir=None):
    """Entrena, calibra, pronostica y evalúa en un pliegue. Devuelve {"lightgbm": tablas, "lightgbm_cqr": tablas}.

    quantile_dir es la carpeta de los dos .npz de cuantiles; por defecto, output_dir.
    """
    config = config or Config()
    output_dir = Path(output_dir)
    quantile_dir = Path(quantile_dir or output_dir)
    for folder in (output_dir, quantile_dir):
        folder.mkdir(parents=True, exist_ok=True)
    context = prepare(fold, allow_test=allow_test)
    if config.use_cl_history:
        context = dataclasses.replace(context, panel=load_panel(columns=("demand_kwh", "cl_estimated", "cl_kwh")))
    panel, weather = context.panel, load_weather_features()

    stopped, refitted = train_quantiles(panel, fold, weather, config)
    for suffix, models in (("parada", stopped), ("final", refitted)):
        for key, model in models.items():
            model.save_model(str(output_dir / f"lightgbm_cuantiles_{fold.name}_{suffix}_{key}.txt"))

    cal_grid, cal_true, cal_mask = calibration_set(panel, fold, config)
    cal_q = predict_quantiles(stopped, panel, cal_grid, weather, config)
    corrections = cqr.calibrate(cal_true, cal_q, cal_mask, cal_grid.day, context.scale, QUANTILES, INTERVALS)
    print("Correcciones del CQR (intervalos × días):\n", corrections.round(3), flush=True)

    path = output_dir / f"residuos_lightgbm_{fold.name}.npz"
    cal_forecast = predict(stopped[POINT], panel, cal_grid, weather, config)
    save_residuals(path, cal_true, cal_forecast, cal_mask, origin_scale(panel, cal_grid), panel, cal_grid)
    print(f"Guardado: {path}", flush=True)
    del cal_q, cal_true, cal_mask, cal_forecast

    y_q = predict_quantiles(refitted, panel, context.grid, weather, config)
    results = {}
    for label, extra in (("lightgbm", {}), ("lightgbm_cqr", {"correcciones": corrections})):
        if extra:
            calibrate_in_place(y_q, context.grid.day, context.scale, corrections)
        path = quantile_dir / f"cuantiles_{label}_{fold.name}.npz"
        np.savez(path, quantiles=np.array(QUANTILES), y_q=y_q, **extra)
        print(f"Guardado: {path}", flush=True)
        results[label] = evaluate_quantile_forecast(context, y_q)
        save_tables(results[label], output_dir, f"{label}_{fold.name}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena, calibra y evalúa LightGBM cuantílico")
    parser.add_argument("--fold", choices=list(FOLDS), default="validacion")
    parser.add_argument("--confirmo-test", action="store_true",
                        help="Necesario para evaluar en test, que se usa una sola vez (decisiones.md, sección 2)")
    parser.add_argument("--salida", default=None,
                        help="Carpeta de los dos .npz de cuantiles, de 1 GB cada uno (por defecto, data/results)")
    args = parser.parse_args()

    results = run(FOLDS[args.fold], allow_test=args.confirmo_test, quantile_dir=args.salida)
    pd.set_option("display.width", 200)
    for label, tables in results.items():
        print(f"\n===== {label} =====")
        print(tables["intervalos"].round(3).to_string())
        print(tables["cuantiles_por_dia"].xs("media", level="cuantil")["pinball_mediana"].round(4).to_string())
