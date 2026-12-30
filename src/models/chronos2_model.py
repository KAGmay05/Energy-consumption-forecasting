"""Chronos-2 sin entrenar para el consumo horario a 14 días (docs/modelado/chronos2.md).

Chronos-2 (Ansari et al., 2025) es un modelo fundacional de series temporales: viene entrenado con
muchas series de otros sitios y aquí se usa tal cual (zero-shot). En cada origen recibe el consumo
pasado de cada hogar y las covariables, y devuelve 21 cuantiles de cada hora. No se ajusta nada con
los datos de Ausgrid, salvo la corrección del CQR.

Responde al mismo planteamiento que LightGBM y el TFT (docs/modelado/decisiones.md, secciones 1 a 3):
origen diario a las 00:00 hora local, 337 pasos, los mismos pliegues y las mismas matrices de salida.

- Historia. Las últimas context_hours horas de demand_kwh hasta t0, sin normalizar: el modelo ya
  estandariza cada serie. Los huecos se pasan como NaN, que el modelo admite.
- Covariables, conocidas en la historia y en el futuro. El modelo no recibe las fechas, así que el
  calendario tiene que ir como covariable:
  - hora_local y tipo_dia, categóricas. La librería sustituye cada categoría por el consumo medio del
    propio hogar en ella, calculado solo con la historia que recibe el modelo (target encoding).
  - laborable, 0 o 1, con la definición de day_calendar, que excluye Navidad.
  - temp, temp_media_dia y temp_max_dia, de ERA5: un pronóstico del tiempo perfecto (G9), como en los
    demás modelos.
- Salida. De los 21 cuantiles, sin negativos y ordenados, se guardan los siete de QUANTILES. El
  pronóstico puntual es la media, calculada con los 21 (mean_from_quantiles). La columna "mean" o
  "predictions" que da la librería NO es la media: es la mediana, y subestima el consumo.
- CQR (cqr.py), con los mismos 42 orígenes del periodo de ajuste que los demás modelos. Como el modelo
  no se entrena, esos orígenes son ajenos a él. La media no se calibra: es la misma en los dos archivos.

Cada origen se guarda en disco al terminar (--tandas). Si la sesión se corta, al repetir la misma
orden se leen los ya hechos y se sigue por donde iba.

Ejecutar como módulo (desde la raíz del proyecto; conviene una GPU):

    python -m src.models.chronos2_model --piloto        # compara variantes en una parte de validación
    python -m src.models.chronos2_model                 # validación completa
    python -m src.models.chronos2_model --fold test --confirmo-test   # test: una sola vez

Guarda en data/results/ las tablas chronos2_<pliegue>_*.parquet y chronos2_cqr_<pliegue>_*.parquet, la
media en chronos2_<pliegue>_pronostico.npz (para la batería, como LightGBM), residuos_chronos2_<pliegue>.npz
(docs/modelado/formato_residuos.md) y los cuantiles, cuantiles_chronos2_<pliegue>.npz y
cuantiles_chronos2_cqr_<pliegue>.npz, de 1,1 GB cada uno: --salida los guarda en otra carpeta.
"""
import argparse
import dataclasses
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import cqr
from src.evaluation.comparar_cuantiles import select
from src.evaluation.quantile_metrics import (INTERVALS, QUANTILES, evaluate_quantile_forecast,
                                             mean_from_quantiles)
from src.evaluation.runner import RESULTS_DIR, evaluate_forecast, prepare, save_tables
from src.evaluation.splits import FOLDS, HORIZON_DAYS, MAX_STEPS
from src.features.calendar import hour_calendar
from src.features.weather import load_weather_features
from src.models.baselines import COVERAGE_BAND, THRESHOLD_INTERVAL, recent_days, recent_quantiles
from src.models.lightgbm_model import Config as LightGBMConfig
from src.models.lightgbm_model import save_forecast, subgrid
from src.models.lightgbm_quantiles import calibrate_in_place, calibration_set, origin_scale, save_residuals

CALENDAR_COVARIATES = ("hora_local", "tipo_dia", "laborable")
WEATHER_COVARIATES = ("temp", "temp_media_dia", "temp_max_dia")
VARIANTS = {
    "sin_covariables": (),
    "calendario": CALENDAR_COVARIATES,
    "calendario_temperatura": (*CALENDAR_COVARIATES, *WEATHER_COVARIATES),
}
BIAS_TOLERANCE = 2.0  # %, decisiones.md, sección 3


@dataclass(frozen=True)
class Config:
    """Configuración. variant y context_hours se eligen con el piloto, en validación."""
    model_id: str = "amazon/chronos-2"
    variant: str = "calendario_temperatura"
    context_hours: int = 2048
    dtype: str = "auto"  # auto: float16 en GPU y float32 en CPU
    batch_size: int = 512  # filas por lote: cuentan los hogares y también sus covariables

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"Variante desconocida: {self.variant}. Hay {list(VARIANTS)}")


# ── Modelo ────────────────────────────────────────────────────────────


def load_pipeline(config):
    """Descarga (la primera vez, unos 480 MB) y carga Chronos-2, en la GPU si hay."""
    try:
        import torch
        from chronos import Chronos2Pipeline
    except ImportError as error:
        raise ImportError("Falta chronos-forecasting: pip install -r requirements.txt") from error

    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = config.dtype if config.dtype != "auto" else ("float16" if device == "cuda" else "float32")
    pipeline = Chronos2Pipeline.from_pretrained(config.model_id, device_map=device, dtype=getattr(torch, name))
    print(f"Chronos-2 cargado en {device} con {name}", flush=True)
    return pipeline


# ── Entradas ──────────────────────────────────────────────────────────


def covariate_table(panel, weather, variant):
    """Covariables de cada hora del panel y de las MAX_STEPS siguientes: dict nombre -> vector.

    La posición es la del panel. Las horas posteriores a los datos de clima quedan en NaN: solo pasa
    en el paso 337 del último origen de test, que está fuera de su horizonte.
    """
    names = VARIANTS[variant]
    if not names:
        return {}
    stamps = pd.date_range(panel.timestamps[0], periods=len(panel.timestamps) + MAX_STEPS, freq="h")
    calendar = hour_calendar(stamps)
    table = {
        "hora_local": np.char.zfill(calendar["hora_local"].to_numpy().astype(str), 2),
        "tipo_dia": calendar["tipo_dia"].astype(str).to_numpy().astype("U"),
        "laborable": calendar["laborable"].to_numpy(dtype="float32"),
    }
    climate = weather[list(WEATHER_COVARIATES)].reindex(stamps.tz_convert(None))
    table.update({name: climate[name].to_numpy(dtype="float32") for name in WEATHER_COVARIATES})
    return {name: table[name] for name in names}


def origin_inputs(panel, covariates, position, context_hours, in_horizon):
    """Entradas de Chronos-2 para todos los hogares en un origen, que es la posición `position` del panel.

    La historia acaba en el origen, incluido. Del futuro solo entran las covariables, nunca el consumo.
    """
    past = slice(max(0, position - context_hours + 1), position + 1)
    future = slice(position + 1, position + 1 + MAX_STEPS)
    for name, values in covariates.items():
        if values.dtype.kind == "f" and (np.isnan(values[past]).any() or np.isnan(values[future][in_horizon]).any()):
            raise ValueError(f"Falta la covariable {name} en alguna hora de la historia o del horizonte")
    shared = {}
    if covariates:
        shared = {"past_covariates": {name: values[past] for name, values in covariates.items()},
                  "future_covariates": {name: values[future] for name, values in covariates.items()}}
    history = panel["demand_kwh"][:, past].astype("float32")
    return [{"target": row, **shared} for row in history]


# ── Pronóstico ────────────────────────────────────────────────────────


def forecast_origin(pipeline, inputs, batch_size):
    """Pronóstico de un origen: float32 (cuantiles + 1, hogares, MAX_STEPS). La última fila es la media."""
    predictions = pipeline.predict(inputs, prediction_length=MAX_STEPS, batch_size=batch_size)
    values = np.stack([np.asarray(p[0], dtype="float32") for p in predictions], axis=1)  # (21, hogares, pasos)
    values = np.sort(np.maximum(values, 0.0), axis=0)
    mean = mean_from_quantiles(values, pipeline.quantiles)
    return np.concatenate([select(np.asarray(pipeline.quantiles), values, QUANTILES), mean[None]])


def cache_folder(cache_dir, config, panel):
    """Subcarpeta propia de cada configuración y conjunto de hogares, para no mezclar pronósticos."""
    settings = {k: v for k, v in dataclasses.asdict(config).items() if k != "batch_size"}
    settings["hogares"] = [int(c) for c in panel.customers]
    settings["covariables"] = VARIANTS[config.variant]
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
    return Path(cache_dir) / f"{config.variant}_{config.context_hours}h_{len(panel.customers)}hogares_{digest}"


def read_cached(path, shape):
    """El pronóstico guardado de un origen, o None si no está o el archivo quedó a medias."""
    if not path.is_file():
        return None
    try:
        saved = np.load(path)
    except (ValueError, EOFError, OSError):
        return None
    return saved if saved.shape == shape else None


def forecast(pipeline, panel, grid, weather, config, cache_dir=None, log_every=10):
    """Pronostica todos los orígenes de grid. Devuelve (y_q, media).

    y_q es float32 (cuantiles, hogares, orígenes, MAX_STEPS) y media, (hogares, orígenes, MAX_STEPS), en
    kWh y con NaN fuera del horizonte. pipeline puede ser también una función sin argumentos que lo
    carga: así no se carga si todos los orígenes están ya en cache_dir.
    """
    n_customers, n_origins = len(panel.customers), len(grid.origins)
    out = np.full((len(QUANTILES) + 1, n_customers, n_origins, MAX_STEPS), np.nan, dtype="float32")
    covariates = covariate_table(panel, weather, config.variant)
    folder = None
    if cache_dir is not None:
        folder = cache_folder(cache_dir, config, panel)
        folder.mkdir(parents=True, exist_ok=True)

    computed, start = 0, time.time()
    for j, position in enumerate(panel.positions(grid.origins)):
        path = folder / f"origen_{pd.Timestamp(grid.fecha_local[j, 0]):%Y%m%d}.npy" if folder else None
        values = read_cached(path, (out.shape[0], n_customers, MAX_STEPS)) if path else None
        if values is None:
            if not hasattr(pipeline, "predict"):
                pipeline = pipeline()
                start = time.time()
            inputs = origin_inputs(panel, covariates, position, config.context_hours, grid.in_horizon[j])
            values = forecast_origin(pipeline, inputs, config.batch_size)
            if path:
                partial = path.with_suffix(".tmp")
                with open(partial, "wb") as file:
                    np.save(file, values)
                os.replace(partial, path)  # el archivo definitivo nunca queda a medias
            computed += 1
            if computed == 1 or computed % log_every == 0:
                pace = (time.time() - start) / computed
                print(f"Origen {j + 1} de {n_origins}: {pace:.1f} s por origen, "
                      f"faltan como mucho {pace * (n_origins - j - 1) / 60:.0f} min", flush=True)
        out[:, :, j] = values
    print(f"Pronosticados {n_origins} orígenes ({n_origins - computed} leídos del disco)", flush=True)
    out[:, :, ~grid.in_horizon] = np.nan
    return out[:-1], out[-1]


# ── Evaluación ────────────────────────────────────────────────────────


def evaluate_all(context, y_q, mean):
    """Tablas de cuantiles y, con los prefijos media_ y mediana_, las del pronóstico puntual, como el TFT."""
    tables = evaluate_quantile_forecast(context, y_q)
    for label, point in (("media", mean), ("mediana", y_q[QUANTILES.index(0.5)])):
        tables.update({f"{label}_{name}": table for name, table in evaluate_forecast(context, point).items()})
    return tables


def reference_tables(context):
    """Las dos referencias que fijan el umbral, sobre las mismas horas: media de 7 días y cuantiles de 28."""
    return evaluate_all(context, recent_quantiles(context.panel, context.grid),
                        recent_days(context.panel, context.grid, 7, "mean"))


def compare_with_threshold(tables, reference):
    """Una fila por día de horizonte con las cifras del modelo, las del umbral y si lo pasa (decisiones.md, sección 3)."""
    pinball = [t["cuantiles_por_dia"].xs("media", level="cuantil")["pinball_mediana"] for t in (tables, reference)]
    result = pd.DataFrame({
        "mase": tables["media_por_dia"]["mase_mediana"],
        "mase_umbral": reference["media_por_dia"]["mase_mediana"],
        "energia": tables["media_energia_diaria"]["error_energia_mediana"],
        "energia_umbral": reference["media_energia_diaria"]["error_energia_mediana"],
        "sesgo": tables["media_por_dia"]["sesgo_mediana"],
        "pinball": pinball[0],
        "pinball_umbral": pinball[1],
        "cobertura_80": tables["intervalos_por_dia"].xs(THRESHOLD_INTERVAL, level="intervalo")["cobertura_total"],
    })
    result["pasa_puntual"] = ((result["mase"] < result["mase_umbral"]) & (result["energia"] <= result["energia_umbral"])
                              & (result["sesgo"].abs() <= BIAS_TOLERANCE))
    result["pasa_pinball"] = result["pinball"] < result["pinball_umbral"]
    return result


def summary_row(tables, reference):
    """Las cifras de un modelo en una fila, con los 14 días juntos salvo que se diga otra cosa."""
    days = compare_with_threshold(tables, reference)
    coverage = tables["intervalos"].loc[THRESHOLD_INTERVAL, "cobertura_total"]
    return {
        "pinball": tables["cuantiles"].loc["media", "pinball_mediana"],
        "cobertura_80": coverage,
        "mase_dia_1": days.loc[1, "mase"],
        "mase_dia_14": days.loc[HORIZON_DAYS, "mase"],
        "energia_dia_1": days.loc[1, "energia"],
        "energia_dia_14": days.loc[HORIZON_DAYS, "energia"],
        "sesgo_min": days["sesgo"].min(),
        "sesgo_max": days["sesgo"].max(),
        "dias_pasa_puntual": int(days["pasa_puntual"].sum()),
        "dias_pasa_pinball": int(days["pasa_pinball"].sum()),
        "pasa_cobertura": bool(COVERAGE_BAND[0] <= coverage <= COVERAGE_BAND[1]),
    }


# ── Piloto ────────────────────────────────────────────────────────────


def subset_context(context, customers, origins):
    """El EvaluationContext con solo algunos hogares y orígenes (índices)."""
    panel = context.panel
    small = dataclasses.replace(panel, customers=panel.customers[customers], present=panel.present[customers],
                                values={name: values[customers] for name, values in panel.values.items()})
    pick = np.ix_(customers, origins)
    segments = {name: (codes[pick] if codes.ndim == 3 else codes[origins], categories)
                for name, (codes, categories) in context.segments.items()}
    return dataclasses.replace(context, panel=small, grid=subgrid(context.grid, origins),
                               y_true=context.y_true[pick], mask=context.mask[pick], scale=context.scale[customers],
                               energy_scale=context.energy_scale[customers], segments=segments)


def pilot_configs(base=None):
    """Lo que compara el piloto: las tres variantes con 2048 horas, y la completa con 8192, el máximo del modelo."""
    base = base or Config()
    configs = [dataclasses.replace(base, variant=name, context_hours=2048) for name in VARIANTS]
    return [*configs, dataclasses.replace(base, variant="calendario_temperatura", context_hours=8192)]


def pilot(context, configs=None, origin_step=8, customer_step=3, cache_dir=None, pipeline=None):
    """Compara configuraciones en uno de cada origin_step orígenes y uno de cada customer_step hogares.

    Solo admite el pliegue de validación, porque sirve para elegir. origin_step no es múltiplo de 7
    para que los orígenes recorran todos los días de la semana. Devuelve una fila por configuración,
    de menor a mayor pinball, y otra de las referencias.
    """
    if context.fold.name != "validacion":
        raise ValueError("El piloto sirve para elegir la configuración: solo con el pliegue de validación")
    configs = configs or pilot_configs()
    small = subset_context(context, np.arange(0, len(context.panel.customers), customer_step),
                           np.arange(0, len(context.grid.origins), origin_step))
    weather = load_weather_features()
    reference = reference_tables(small)
    if pipeline is None:
        pipeline = load_pipeline(configs[0])
    rows = {}
    for config in configs:
        print(f"\nPiloto: {config.variant}, {config.context_hours} h de historia", flush=True)
        y_q, mean = forecast(pipeline, small.panel, small.grid, weather, config, cache_dir)
        rows[(config.variant, config.context_hours)] = summary_row(evaluate_all(small, y_q, mean), reference)
    table = pd.DataFrame.from_dict(rows, orient="index").sort_values("pinball")
    table.loc[("referencias", 0), :] = pd.Series(summary_row(reference, reference))
    table.index = pd.MultiIndex.from_tuples(table.index, names=["variante", "historia"])
    return table


# ── Ejecución ─────────────────────────────────────────────────────────


def run(fold, config=None, allow_test=False, output_dir=RESULTS_DIR, quantile_dir=None, cache_dir=None,
        pipeline=None):
    """Pronostica, calibra y evalúa en un pliegue. Devuelve las tablas de chronos2, chronos2_cqr y referencias."""
    config = config or Config()
    output_dir = Path(output_dir)
    quantile_dir = Path(quantile_dir or output_dir)
    for folder in (output_dir, quantile_dir):
        folder.mkdir(parents=True, exist_ok=True)
    context = prepare(fold, allow_test=allow_test)
    panel, weather = context.panel, load_weather_features()
    pipeline = pipeline or (lambda: load_pipeline(config))

    print("Orígenes de calibración del CQR", flush=True)
    cal_grid, cal_true, cal_mask = calibration_set(panel, fold, LightGBMConfig())  # los mismos 42 de LightGBM
    cal_q, cal_mean = forecast(pipeline, panel, cal_grid, weather, config, cache_dir)
    corrections = cqr.calibrate(cal_true, cal_q, cal_mask, cal_grid.day, context.scale, QUANTILES, INTERVALS)
    save_residuals(output_dir / f"residuos_chronos2_{fold.name}.npz", cal_true, cal_mean, cal_mask,
                   origin_scale(panel, cal_grid), panel, cal_grid)
    del cal_q, cal_mean, cal_true, cal_mask

    print("Orígenes del año evaluado", flush=True)
    y_q, mean = forecast(pipeline, panel, context.grid, weather, config, cache_dir)
    save_forecast(output_dir / f"chronos2_{fold.name}_pronostico.npz", mean, panel, context.grid)
    (output_dir / f"chronos2_{fold.name}_config.json").write_text(json.dumps(dataclasses.asdict(config), indent=2))

    results = {}
    for label, extra in (("chronos2", {}), ("chronos2_cqr", {"correcciones": corrections})):
        if extra:
            calibrate_in_place(y_q, context.grid.day, context.scale, corrections)
        path = quantile_dir / f"cuantiles_{label}_{fold.name}.npz"
        np.savez(path, quantiles=np.array(QUANTILES), y_q=y_q, media=mean, **extra)
        print(f"Guardado: {path}", flush=True)
        results[label] = evaluate_all(context, y_q, mean)
        save_tables(results[label], output_dir, f"{label}_{fold.name}")
    del y_q, mean
    results["referencias"] = reference_tables(context)
    for label in ("chronos2", "chronos2_cqr"):
        save_tables({"umbral": compare_with_threshold(results[label], results["referencias"])}, output_dir,
                    f"{label}_{fold.name}")
    return results


# ── Filas para resultados.md ──────────────────────────────────────────


def _number(value, digits, sign=False, unit=""):
    text = f"{value:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    elif sign and value > 0:
        text = f"+{text}"
    return text.replace("-", "−").replace(".", ",") + unit


def _row(cells):
    return "| " + " | ".join(cells) + " |"


def results_markdown(results):
    """Las filas que pide docs/modelado/resultados.md, sección 3, listas para pegar en cada tabla."""
    raw = results["chronos2"]
    by_day, energy, night = raw["media_por_dia"], raw["media_energia_diaria"], raw["media_noche"]
    days = (1, 2, 7, 14)
    segments = [("tipo_dia", v) for v in ("laborable", "sábado", "domingo", "festivo")]
    segments += [("estacion", v) for v in ("verano", "otoño", "invierno", "primavera")]
    segments += [("navidad", "sí"), ("calor", "sí"), ("casa_vacia", "sí")]
    by_segment = raw["media_por_segmento"]
    names = {"chronos2": "Chronos-2", "chronos2_cqr": "Chronos-2 con CQR"}

    lines = ["Sección 1.1 (o la de error de la 1.7, si es test):", ""]
    lines += [_row(["Chronos-2", *(_number(by_day.loc[d, "mase_mediana"], 2) for d in days),
                    *(_number(energy.loc[d, "error_energia_mediana"], 1, unit=" %") for d in days)])]
    bias = [by_day.loc[1, "sesgo_mediana"], by_day.loc[14, "sesgo_mediana"], by_day.loc[1, "sesgo_total"],
            by_day.loc[14, "sesgo_total"], *(night.loc[n, "sesgo_total"] for n in ("de 06:00 a 18:00", "de 18:00 a 06:00"))]
    lines += ["", "Sección 1.2, sesgo:", "", _row(["Chronos-2", *(_number(b, 1, True, " %") for b in bias)])]
    lines += ["", "Sección 1.4, MASE por segmento:", "",
              _row(["Chronos-2", *(_number(by_segment.loc[s, "mase_mediana"], 2) for s in segments)])]
    lines += ["", "Sección 1.4, sesgo total por segmento:", "",
              _row(["Chronos-2", *(_number(by_segment.loc[s, "sesgo_total"], 1, True) for s in segments)])]
    lines += ["", "Sección 1.6, intervalos:", "",
              _row(["Modelo", "Intervalo", "Cobertura", "Cobertura, mediana de los hogares", "Anchura", "Winkler"]),
              "|---|---|---|---|---|---|"]
    for label, name in names.items():
        for interval, row in results[label]["intervalos"].iterrows():
            lines += [_row([name, interval.replace("%", " %"), _number(row["cobertura_total"], 1, unit=" %"),
                            _number(row["cobertura_mediana"], 1, unit=" %"), _number(row["anchura_mediana"], 2),
                            _number(row["winkler_mediana"], 2)])]
    lines += ["", "Sección 1.6, pinball media y cobertura, día a día:", "",
              _row(["Día", "Referencia", *names.values(), *(f"Cobertura del 80 %, {n}" for n in names.values())]),
              "|---|---|---|---|---|---|"]
    tables = {label: compare_with_threshold(results[label], results["referencias"]) for label in names}
    for day in range(1, HORIZON_DAYS + 1):
        lines += [_row([str(day), _number(tables["chronos2"].loc[day, "pinball_umbral"], 3),
                        *(_number(t.loc[day, "pinball"], 3) for t in tables.values()),
                        *(_number(t.loc[day, "cobertura_80"], 1, unit=" %") for t in tables.values())])]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pronostica y evalúa con Chronos-2, sin entrenar")
    parser.add_argument("--fold", choices=list(FOLDS), default="validacion")
    parser.add_argument("--confirmo-test", action="store_true",
                        help="Necesario para evaluar en test, que se usa una sola vez (decisiones.md, sección 2)")
    parser.add_argument("--piloto", action="store_true",
                        help="Compara las variantes en 45 orígenes y 100 hogares de validación, y sale")
    parser.add_argument("--variante", choices=list(VARIANTS), default=Config.variant)
    parser.add_argument("--historia", type=int, default=Config.context_hours, help="Horas de historia, hasta 8192")
    parser.add_argument("--modelo", default=Config.model_id, help="Nombre en Hugging Face o carpeta con los pesos")
    parser.add_argument("--dtype", default=Config.dtype, choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--batch-size", type=int, default=Config.batch_size,
                        help="Filas por lote, contando las covariables. Bajarlo si falta memoria en la GPU")
    parser.add_argument("--tandas", default=str(RESULTS_DIR / "chronos2_tandas"),
                        help="Carpeta donde se guarda cada origen, para poder seguir si se corta")
    parser.add_argument("--salida", default=None,
                        help="Carpeta de los dos .npz de cuantiles, de 1,1 GB cada uno (por defecto, data/results)")
    args = parser.parse_args()

    settings = Config(model_id=args.modelo, variant=args.variante, context_hours=args.historia, dtype=args.dtype,
                      batch_size=args.batch_size)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    if args.piloto:
        if args.fold != "validacion":
            parser.error("--piloto solo se usa con el pliegue de validación")
        summary = pilot(prepare(FOLDS["validacion"]), pilot_configs(settings), cache_dir=args.tandas)
        save_tables({"piloto": summary}, RESULTS_DIR, "chronos2_validacion")
        print(summary.round(3).to_string())
    else:
        output = run(FOLDS[args.fold], settings, allow_test=args.confirmo_test, quantile_dir=args.salida,
                     cache_dir=args.tandas)
        for model in ("chronos2", "chronos2_cqr"):
            print(f"\n===== {model} =====")
            print(compare_with_threshold(output[model], output["referencias"]).round(3).to_string())
            print(output[model]["intervalos"].round(2).to_string())
        text = results_markdown(output)
        path = RESULTS_DIR / f"chronos2_{args.fold}_resultados.md"
        path.write_text(text + "\n", encoding="utf-8")
        print(f"\nFilas para resultados.md, guardadas en {path}:\n\n{text}")
