"""Temporal Fusion Transformer (TFT) cuantílico para el consumo horario a 14 días (docs/modelado/tft.md).

Responde al mismo planteamiento que LightGBM (docs/modelado/decisiones.md, secciones 1 a 3):
origen diario a las 00:00 hora local, 337 pasos (14 días), pliegues de validación y test, y las
mismas matrices de salida alineadas con el ForecastGrid. La diferencia es que da varios cuantiles en
vez de un solo valor: se entrena con la pérdida cuantílica (pinball) de QuantileLoss.

Planteamiento
- Una ventana por (hogar, origen): 168 horas de historia (7 días, hasta t0) y 337 horas de futuro.
  Cada ventana es su propio grupo de pytorch-forecasting, con exactamente una muestra. Así el
  origen siempre es la medianoche local, como en la evaluación, y los cambios de horario no
  desalinean nada (las horas son siempre consecutivas en UTC).
- Objetivo: demand_kwh dividido por la escala del hogar, la media de sus 672 horas (28 días)
  anteriores al origen, igual que LightGBM. El pronóstico se multiplica de vuelta.
- Entradas conocidas en el futuro (decoder): hora local y estándar, día de la semana, festivo,
  Navidad y la temperatura ERA5 de la hora (pronóstico perfecto, G9), media y máxima del día, y
  grados bajo 17 °C y sobre 23 °C. La marca de casa vacía NUNCA entra.
- Entradas solo del pasado (encoder): el consumo y el CL de las últimas 168 horas.
- Estáticas: el hogar (categórica) y el logaritmo de su escala.
- Entrenamiento: ventanas de los orígenes del periodo de ajuste cuyo futuro (337 horas) termina antes
  del primer origen de los últimos `val_days` (42) orígenes del periodo. Esos 42 orígenes, que son los
  mismos que usa LightGBM para la parada temprana, sirven para la parada temprana y para calibrar
  el CQR. Ninguna hora evaluada ni de calibración se ve al entrenar.
- CQR (cqr.py): se calibra con esos 42 orígenes (del 7 de mayo al 17 de junio del periodo de ajuste) y
  se aplica a los pronósticos del año evaluado. No se calibra nunca con orígenes del año evaluado: sus
  horizontes se solapan con los que se evalúan y la cobertura saldría mejor de lo que es.
- Salida: los cuantiles de Config.quantiles, ordenados para que no se crucen y sin valores negativos,
  y su media (quantile_metrics.mean_from_quantiles). El pronóstico puntual que se compara con el umbral
  de decisiones.md es la MEDIA, no la mediana: el consumo es asimétrico y la mediana subestima la energía
  (en validación, −15 % frente a −1,2 %).

Ejecutar como módulo (desde la raíz del proyecto):

    python -m src.models.tft_model --dry-run           # solo prepara las ventanas, sin entrenar
    python -m src.models.tft_model                      # entrena y evalúa en validación
    python -m src.models.tft_model --fold test --confirmo-test   # test: una sola vez
    python -m src.models.tft_model --solo-evaluar       # reevalúa el .npz ya guardado, sin entrenar
    python -m src.models.tft_model --checkpoint RUTA.ckpt   # reutiliza un modelo entrenado y pronostica de nuevo

Guarda dos .npz (contrato de comparar_cuantiles.py, con la media en el array extra "media"):
cuantiles_tft_<pliegue>.npz sin calibrar y cuantiles_tft_cqr_<pliegue>.npz calibrado con CQR (con las
correcciones en "correcciones"). Y las tablas data/results/tft_<pliegue>_*.parquet y
tft_cqr_<pliegue>_*.parquet: cuantiles, y la media (media_*) y la mediana (mediana_*) como pronóstico puntual.
"""
import argparse
import dataclasses
import gc
import json
import shutil
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import cqr
from src.evaluation.panel import load_panel
from src.evaluation.quantile_metrics import (INTERVALS, QUANTILES, evaluate_quantile_forecast,
                                             mean_from_quantiles)
from src.evaluation.runner import RESULTS_DIR, evaluate_forecast, prepare, save_tables
from src.evaluation.segments import WEATHER_PATH
from src.evaluation.splits import (FOLDS, HISTORY_DAYS, MAX_STEPS, Fold, evaluable_pairs, evaluation_mask,
                                   forecast_grid, gather)
from src.features.calendar import LOCAL_TZ, hour_calendar

ENCODER_HOURS = 24 * 7
WINDOW = ENCODER_HOURS + MAX_STEPS  # 168 de historia + 337 de futuro
SCALE_HOURS = 24 * HISTORY_DAYS
SCALE_FLOOR = 0.02  # kWh/h: escala mínima, para no dividir por casi cero en hogares vacíos
COLD_C = 17.0
HOT_C = 23.0

KNOWN_CATEGORICALS = ["hora_local", "hora_estandar", "dia_semana", "festivo", "navidad"]
KNOWN_REALS = ["temp", "temp_media_dia", "temp_max_dia", "grados_frio", "grados_calor"]
PANEL_COLUMNS = ("demand_kwh", "cl_estimated", "cl_kwh")


@dataclass
class Config:
    """Configuración del modelo. Los valores son la propuesta inicial, POR DECIDIR con validación."""
    quantiles: tuple = QUANTILES
    # Modelo
    hidden_size: int = 32
    attention_heads: int = 4
    hidden_continuous_size: int = 16
    dropout: float = 0.1
    learning_rate: float = 1e-3
    gradient_clip_val: float = 0.1
    # Entrenamiento
    batch_size: int = 64
    max_epochs: int = 10
    patience: int = 3
    windows_per_customer: int = 40
    val_windows_per_customer: int = 4
    val_days: int = 42  # orígenes de parada temprana y de calibración del CQR (como LightGBM)
    min_scale_ratio: float = 0.25
    ratio_clip: float = 20.0
    # Predicción
    predict_chunk: int = 2400
    checkpoint: str = ""  # ruta de un .ckpt ya entrenado: se salta el entrenamiento
    # Sistema
    accelerator: str = "auto"
    num_workers: int = 0
    seed: int = 0

    def as_dict(self):
        return dataclasses.asdict(self)


# ── Variables por hora ────────────────────────────────────────────────


def load_temperature(path=WEATHER_PATH):
    """Temperatura horaria de ERA5, indexada por la marca UTC (sin zona) del final de la hora."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró {path}. Ejecutar antes: python -m src.preprocessing.weather")
    temperature = pd.read_parquet(path, columns=["temperature_2m"])["temperature_2m"]
    index = pd.DatetimeIndex(temperature.index)
    temperature.index = index.tz_convert(None) if index.tz is not None else index
    return temperature


def time_features(timestamps, temperature):
    """Calendario y clima de cada hora del panel, en el mismo orden que panel.timestamps.

    timestamps son las marcas UTC con zona del panel y temperature, la Series de load_temperature.
    Las categóricas son texto (así las pide pytorch-forecasting) y las reales, float32.
    """
    calendar = hour_calendar(timestamps)
    temp = temperature.reindex(timestamps.tz_convert(None)).to_numpy(dtype="float64")
    if np.isnan(temp).any():
        raise ValueError(f"Falta la temperatura de {int(np.isnan(temp).sum())} horas del panel")
    by_day = pd.Series(temp).groupby(calendar["fecha_local"].to_numpy())
    as_text = lambda values: np.asarray(values).astype(int).astype(str).astype(object)  # noqa: E731
    return {
        "hora_local": as_text(calendar["hora_local"]),
        "hora_estandar": as_text(calendar["hora_estandar"]),
        "dia_semana": as_text(calendar["dia_semana"]),
        "festivo": as_text(calendar["festivo"]),
        "navidad": as_text(calendar["navidad"]),
        "temp": temp.astype("float32"),
        "temp_media_dia": by_day.transform("mean").to_numpy("float32"),
        "temp_max_dia": by_day.transform("max").to_numpy("float32"),
        "grados_frio": np.clip(COLD_C - temp, 0, None).astype("float32"),
        "grados_calor": np.clip(temp - HOT_C, 0, None).astype("float32"),
    }


# ── Ventanas ──────────────────────────────────────────────────────────


def household_scales(demand, origin_pos):
    """Media de las 672 horas que terminan en cada origen: (hogares, orígenes). NaN si falta alguna."""
    origin_pos = np.asarray(origin_pos)
    if len(origin_pos) and origin_pos.min() < SCALE_HOURS - 1:
        raise ValueError("No hay 28 días de historia antes del primer origen")
    out = np.empty((demand.shape[0], len(origin_pos)))
    for j, pos in enumerate(origin_pos):  # un origen cada vez: evita una matriz de hogares × orígenes × 672
        out[:, j] = demand[:, pos - SCALE_HOURS + 1: pos + 1].mean(axis=1)
    return out


def complete_windows(demand, origin_pos, need_future=True):
    """(hogares, orígenes): la ventana de escala, la historia y, si need_future, el futuro no tienen NaN."""
    bad = np.concatenate([np.zeros((demand.shape[0], 1), dtype="int32"), np.cumsum(np.isnan(demand), axis=1,
                                                                                    dtype="int32")], axis=1)
    origin_pos = np.asarray(origin_pos)
    first = origin_pos - SCALE_HOURS + 1
    last = origin_pos + (MAX_STEPS if need_future else 0)
    return (bad[:, last + 1] - bad[:, first]) == 0


def window_frame(panel, features, customer_idx, origin_pos, scale, with_target, ratio_clip=20.0):
    """Tabla larga de pytorch-forecasting: una fila por hora de cada ventana (505 por ventana).

    customer_idx (posición del hogar en el panel), origin_pos (posición del origen) y scale son
    vectores de la misma longitud N, una entrada por ventana. La ventana n ocupa las posiciones
    origin_pos[n] − 167 a origin_pos[n] + 337: las 168 horas de historia terminan en el origen y
    las 337 siguientes son el futuro. El grupo de cada ventana es su número n (de 0 a N − 1): es
    solo una etiqueta, así que cualquier conjunto de hasta N ventanas reutiliza los mismos grupos.

    Con with_target=False (inferencia) el futuro del consumo y del CL se rellena con 0 y no se lee
    ningún valor posterior al origen.
    """
    customer_idx, origin_pos, scale = (np.asarray(a) for a in (customer_idx, origin_pos, scale))
    n = len(origin_pos)
    positions = origin_pos[:, None] + np.arange(-ENCODER_HOURS + 1, MAX_STEPS + 1)[None, :]
    last = len(panel.timestamps) - 1
    if positions.min() < 0 or (positions.max(axis=1) - last).max() > 1:
        raise ValueError("Hay ventanas fuera del periodo del panel")
    # El último origen de un pliegue de test termina el 30 de junio: su paso 337 cae una hora después
    # del último dato. Ese paso está fuera de su horizonte (336 horas, sin cambio de horario), no se
    # evalúa, y se rellena con la última hora.
    positions = np.minimum(positions, last)
    scale = np.maximum(scale, SCALE_FLOOR)

    def ratio(column):
        if column in panel.values:
            values = panel[column][customer_idx[:, None], positions]
        else:
            values = np.zeros(positions.shape)
        values = np.nan_to_num(values, nan=0.0) / scale[:, None]
        return np.clip(values, 0.0, ratio_clip).astype("float32")

    demand, cl = ratio("demand_kwh"), ratio("cl_kwh")
    if not with_target:
        demand[:, ENCODER_HOURS:] = 0.0
        cl[:, ENCODER_HOURS:] = 0.0

    flat = positions.ravel()
    frame = {
        "grupo": np.repeat(np.arange(n), WINDOW),
        "time_idx": np.tile(np.arange(WINDOW), n),
        "hogar": np.repeat(panel.customers[customer_idx].astype(int).astype(str).astype(object), WINDOW),
        "log_escala": np.repeat(np.log(scale).astype("float32"), WINDOW),
        "demand_ratio": demand.ravel(),
        "cl_ratio": cl.ravel(),
    }
    for name in [*KNOWN_CATEGORICALS, *KNOWN_REALS]:
        frame[name] = features[name][flat]
    return pd.DataFrame(frame)


def fit_period_fold(fold):
    """Pseudo-pliegue cuyos orígenes son los del periodo de ajuste con 28 días de historia y el horizonte dentro.

    Es el mismo de lightgbm_model.fit_period_fold.
    """
    first = fold.fit_first_day + pd.Timedelta(days=HISTORY_DAYS + 1)
    return Fold(f"{fold.name}_ajuste", fold.fit_first_day, fold.fit_last_day, first, fold.fit_last_day)


def fit_origins(panel, fold, config):
    """Orígenes de entrenamiento, de parada temprana y de calibración del periodo de ajuste.

    Parte de los orígenes del periodo de ajuste cuyo horizonte de 14 días cabe en él (los de
    fit_period_fold). Los últimos `val_days` son el conjunto de calibración, como en LightGBM
    (split_origins): en un periodo que acaba el 30 de junio, del 7 de mayo al 17 de junio.

    Devuelve (train, val, cal, grid). train y val son posiciones en el panel; cal, índices de los
    orígenes de calibración en grid, la rejilla del periodo de ajuste.
    - train: los orígenes cuyas 337 horas de futuro terminan en el origen de calibración más
      temprano o antes, así que ningún valor de calibración entra en el entrenamiento. (Con 337
      pasos y no 336, el último origen de entrenamiento es un día anterior al de LightGBM.)
    - val: los de calibración cuya ventana completa de 337 horas cabe en el periodo de ajuste, para
      la parada temprana. El último origen de calibración (17 de junio) queda fuera porque su paso
      337 cae ya en el año evaluado.
    """
    fit = np.flatnonzero(fold.fit_hours(panel.timestamps))
    first_fit, last_fit = fit.min(), fit.max()
    grid = forecast_grid(fit_period_fold(fold))
    dates = grid.origins.tz_convert(LOCAL_TZ).tz_localize(None).normalize()
    cal = np.flatnonzero(dates >= dates.max() - pd.Timedelta(days=config.val_days - 1))
    positions = panel.positions(grid.origins)
    train = positions[(positions + MAX_STEPS <= positions[cal[0]]) & (positions - SCALE_HOURS + 1 >= first_fit)]
    val = positions[cal][positions[cal] + MAX_STEPS <= last_fit]
    if len(train) == 0 or len(val) == 0:
        raise ValueError("No hay orígenes de entrenamiento o de validación: revisar val_days")
    return train, val, cal, grid


def calibration_set(panel, fold, grid, cal):
    """Lo que necesita cqr.calibrate de los orígenes de calibración (los de fit_origins).

    Devuelve un dict con origin_pos, pairs (hogar, origen evaluables), in_horizon, day, y_true y mask,
    con la misma forma que las matrices de evaluación pero solo para los orígenes de calibración. Todas
    sus horas caen dentro del periodo de ajuste.
    """
    part = dataclasses.replace(
        grid, origins=grid.origins[cal], target_utc=grid.target_utc[cal], fecha_local=grid.fecha_local[cal],
        hora_local=grid.hora_local[cal], day=grid.day[cal], in_horizon=grid.in_horizon[cal])
    return {
        "origin_pos": panel.positions(part.origins),
        "pairs": np.argwhere(evaluable_pairs(panel, grid.fold)[:, cal]),
        "in_horizon": part.in_horizon,
        "day": part.day,
        "y_true": gather(panel, "demand_kwh", part),
        "mask": evaluation_mask(panel, grid)[:, cal],
    }


def sample_windows(panel, origins, per_customer, config, rng, min_scale_ratio=None):
    """Elige al azar hasta per_customer ventanas completas de cada hogar entre los orígenes dados.

    Devuelve customer_idx, origin_pos y scale. Descarta las ventanas con escala menor que
    min_scale_ratio por la escala mediana del hogar (vuelta de una casa vacía): el cociente
    consumo/escala se dispara y domina la pérdida. Sin usar la marca de casa vacía.
    """
    demand = panel["demand_kwh"]
    scales = household_scales(demand, origins)
    valid = complete_windows(demand, origins) & np.isfinite(scales)
    if min_scale_ratio:
        typical = np.nanmedian(np.where(valid, scales, np.nan), axis=1, keepdims=True)
        valid &= scales >= min_scale_ratio * typical
    customers, chosen = [], []
    for customer in range(demand.shape[0]):
        candidates = np.flatnonzero(valid[customer])
        if len(candidates) == 0:
            continue
        take = rng.choice(candidates, size=min(per_customer, len(candidates)), replace=False)
        customers.append(np.full(len(take), customer))
        chosen.append(take)
    if not chosen:
        raise ValueError("Ningún hogar tiene ventanas completas")
    customers, chosen = np.concatenate(customers), np.concatenate(chosen)
    return customers, origins[chosen], scales[customers, chosen]


# ── pytorch-forecasting ───────────────────────────────────────────────


def _require_libraries():
    try:
        import lightning.pytorch as pl  # noqa: F401
        import pytorch_forecasting  # noqa: F401
        import torch  # noqa: F401
    except ImportError as error:
        raise ImportError("Faltan torch, lightning o pytorch-forecasting: pip install -r requirements.txt") from error


def make_dataset(frame, config, template=None):
    """TimeSeriesDataSet de las ventanas.

    template reutiliza los codificadores y escaladores de otro conjunto: puede ser ese TimeSeriesDataSet
    o sus parámetros (training.get_parameters()), que pesan casi nada y permiten soltar el original.
    """
    from pytorch_forecasting import TimeSeriesDataSet
    from pytorch_forecasting.data.encoders import NaNLabelEncoder, TorchNormalizer

    if isinstance(template, dict):
        return TimeSeriesDataSet.from_parameters(template, frame, predict=False, stop_randomization=True)
    if template is not None:
        return TimeSeriesDataSet.from_dataset(template, frame, predict=False, stop_randomization=True)
    return TimeSeriesDataSet(
        frame,
        time_idx="time_idx",
        target="demand_ratio",
        group_ids=["grupo"],
        min_encoder_length=ENCODER_HOURS, max_encoder_length=ENCODER_HOURS,
        min_prediction_length=MAX_STEPS, max_prediction_length=MAX_STEPS,
        static_categoricals=["hogar"],
        static_reals=["log_escala"],
        time_varying_known_categoricals=KNOWN_CATEGORICALS,
        time_varying_known_reals=KNOWN_REALS,
        time_varying_unknown_reals=["demand_ratio", "cl_ratio"],
        # El objetivo ya viene dividido por la escala del hogar: no se normaliza otra vez
        target_normalizer=TorchNormalizer(method="identity"),
        categorical_encoders={name: NaNLabelEncoder(add_nan=True) for name in ["hogar", *KNOWN_CATEGORICALS]},
        add_relative_time_idx=True,
        add_target_scales=False,
        add_encoder_length=False,
    )


def build_model(training, config):
    from pytorch_forecasting import TemporalFusionTransformer
    from pytorch_forecasting.metrics import QuantileLoss

    return TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=config.learning_rate,
        hidden_size=config.hidden_size,
        attention_head_size=config.attention_heads,
        dropout=config.dropout,
        hidden_continuous_size=config.hidden_continuous_size,
        loss=QuantileLoss(quantiles=list(config.quantiles)),
        log_interval=-1,
        reduce_on_plateau_patience=2,
    )


def train(training, validation, config, output_dir):
    """Entrena con parada temprana sobre la pérdida de validación y devuelve el mejor modelo."""
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from pytorch_forecasting import TemporalFusionTransformer

    pl.seed_everything(config.seed, workers=True)
    model = build_model(training, config)
    checkpoint = ModelCheckpoint(dirpath=Path(output_dir) / "checkpoints", monitor="val_loss", mode="min", save_top_k=1)
    trainer = pl.Trainer(
        max_epochs=config.max_epochs,
        accelerator=config.accelerator,
        gradient_clip_val=config.gradient_clip_val,
        callbacks=[EarlyStopping(monitor="val_loss", mode="min", patience=config.patience), checkpoint],
        logger=False,
        default_root_dir=str(output_dir),
    )
    trainer.fit(
        model,
        train_dataloaders=training.to_dataloader(train=True, batch_size=config.batch_size,
                                                 num_workers=config.num_workers),
        val_dataloaders=validation.to_dataloader(train=False, batch_size=config.batch_size * 2,
                                                 num_workers=config.num_workers),
    )
    print(f"Mejor modelo: {checkpoint.best_model_path} (val_loss = {float(checkpoint.best_model_score):.4f})")
    return TemporalFusionTransformer.load_from_checkpoint(checkpoint.best_model_path)


def predict_ratio(model, dataset, config):
    """Cuantiles del cociente consumo/escala de cada ventana: (ventanas, MAX_STEPS, cuantiles)."""
    dataloader = dataset.to_dataloader(train=False, batch_size=config.batch_size * 4, num_workers=config.num_workers)
    result = model.predict(dataloader, mode="quantiles", return_index=True,
                           trainer_kwargs={"accelerator": config.accelerator, "logger": False,
                                           "enable_progress_bar": False, "enable_model_summary": False})
    output = getattr(result, "output", None)
    index = getattr(result, "index", None)
    if output is None:
        output, index = result[0], result[1]
    output = output.detach().cpu().numpy()
    order = np.argsort(index["grupo"].to_numpy())  # una fila por grupo: de 0 a N − 1
    return output[order]


def forecast_quantiles(model, training, panel, features, origin_pos, pairs, in_horizon, config, max_groups,
                       cache_dir=None):
    """Cuantiles en kWh de las ventanas pedidas: (cuantiles, hogares, orígenes, MAX_STEPS).

    origin_pos son las posiciones de los orígenes y pairs, los pares (hogar, índice de origen) a pronosticar.

    Las horas sin pronóstico (pares hogar-origen no evaluables y pasos fuera del horizonte) quedan en NaN.
    max_groups es el número de ventanas de entrenamiento: los grupos de cada tanda (de 0 a N − 1) tienen
    que existir ya en el conjunto de entrenamiento, así que una tanda no puede tener más.
    training puede ser el conjunto de entrenamiento o sus parámetros (ver make_dataset).

    Con cache_dir cada tanda se guarda en disco al terminar y, si el proceso se corta, al repetir la
    ejecución las tandas ya hechas se leen en vez de recalcularse.
    """
    scales = household_scales(panel["demand_kwh"], origin_pos)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        typical = np.nanmedian(scales, axis=1)  # si falta alguna hora de la escala, la del hogar en general
    y_q = np.full((len(config.quantiles), len(panel.customers), len(origin_pos), MAX_STEPS), np.nan, dtype="float32")

    chunk = min(config.predict_chunk, max_groups)
    for start in range(0, len(pairs), chunk):
        part = pairs[start:start + chunk]
        customers, origins = part[:, 0], part[:, 1]
        done = min(start + chunk, len(pairs))
        cache_file = None if cache_dir is None else Path(cache_dir) / f"tanda_{start:07d}_{len(part)}.npy"
        if cache_file is not None and cache_file.exists():
            y_q[:, customers, origins, :] = np.load(cache_file)
            print(f"Pronosticadas {done:,} de {len(pairs):,} ventanas (leídas del disco)", flush=True)
            continue
        print(f"Pronosticando ventanas {start + 1:,} a {done:,} de {len(pairs):,}...", flush=True)
        scale = scales[customers, origins]
        scale = np.maximum(np.where(np.isfinite(scale), scale, typical[customers]), SCALE_FLOOR)
        frame = window_frame(panel, features, customers, origin_pos[origins], scale, with_target=False)
        ratio = predict_ratio(model, make_dataset(frame, config, template=training), config)
        kwh = np.sort(np.maximum(ratio * scale[:, None, None], 0.0).transpose(2, 0, 1), axis=0)
        y_q[:, customers, origins, :] = kwh  # (cuantiles, ventanas, pasos)
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, kwh.astype("float32"))
        del frame, ratio, kwh
        gc.collect()
        print(f"Pronosticadas {done:,} de {len(pairs):,} ventanas", flush=True)
    y_q[:, :, ~in_horizon] = np.nan
    return y_q


# ── Ejecución ─────────────────────────────────────────────────────────


def run(fold, config=None, allow_test=False, output_dir=RESULTS_DIR, dry_run=False):
    """Entrena el TFT con el periodo de ajuste del pliegue, pronostica, calibra con CQR y evalúa.

    Devuelve un dict con las tablas de "tft" (sin calibrar) y de "tft_cqr" (calibrado).
    """
    config = config or Config()
    output_dir = Path(output_dir)
    context = prepare(fold, allow_test=allow_test)
    panel = load_panel(columns=PANEL_COLUMNS)
    features = time_features(panel.timestamps, load_temperature())
    rng = np.random.default_rng(config.seed)

    train_origins, val_origins, cal, fit_grid = fit_origins(panel, fold, config)
    print(f"Orígenes de entrenamiento: {len(train_origins)}, de parada temprana: {len(val_origins)}, "
          f"de calibración del CQR: {len(cal)}")
    train_set = sample_windows(panel, train_origins, config.windows_per_customer, config, rng, config.min_scale_ratio)
    val_set = sample_windows(panel, val_origins, config.val_windows_per_customer, config, rng, config.min_scale_ratio)
    train_frame = window_frame(panel, features, *train_set, with_target=True, ratio_clip=config.ratio_clip)
    val_frame = window_frame(panel, features, *val_set, with_target=True, ratio_clip=config.ratio_clip)
    print(f"Ventanas: {len(train_set[0]):,} de entrenamiento ({len(train_frame):,} filas) "
          f"y {len(val_set[0]):,} de parada temprana")
    last_train = panel.timestamps[train_origins.max() + MAX_STEPS]
    first_cal = panel.timestamps[panel.positions(fit_grid.origins)[cal[0]]]
    print(f"Última hora de entrenamiento: {last_train}; primer origen de calibración: {first_cal}")
    assert last_train <= first_cal, "El entrenamiento llega al conjunto de calibración"
    if dry_run:
        print(train_frame.describe(include="all").T.to_string())
        return None

    _require_libraries()
    warnings.filterwarnings("ignore", category=UserWarning)
    name = f"tft_{fold.name}"
    training = make_dataset(train_frame, config)
    validation = make_dataset(val_frame, config, template=training)
    del train_frame, val_frame
    if config.checkpoint:
        from pytorch_forecasting import TemporalFusionTransformer
        model = TemporalFusionTransformer.load_from_checkpoint(config.checkpoint)
        print(f"Modelo cargado de {config.checkpoint}; no se entrena")
    else:
        model = train(training, validation, config, output_dir / name)
    max_groups = len(train_set[0])
    # Solo hacen falta los parámetros de codificación: se suelta el conjunto de entrenamiento (millones
    # de filas) para dejar memoria al pronóstico.
    parameters = training.get_parameters()
    del training, validation, train_set, val_set
    gc.collect()
    cache_root = None
    if config.checkpoint:
        ckpt = Path(config.checkpoint)
        info = ckpt.stat()
        cache_root = output_dir / name / "tandas" / f"{ckpt.stem}_{info.st_size}_{int(info.st_mtime)}_{config.predict_chunk}"

    print("Pronóstico del año evaluado")
    grid = forecast_grid(fold)
    y_q = forecast_quantiles(model, parameters, panel, features, panel.positions(grid.origins),
                             np.argwhere(evaluable_pairs(panel, fold)), grid.in_horizon, config, max_groups,
                             cache_dir=None if cache_root is None else cache_root / "evaluacion")
    print("Pronóstico de los orígenes de calibración")
    cal_set = calibration_set(panel, fold, fit_grid, cal)
    y_q_cal = forecast_quantiles(model, parameters, panel, features, cal_set["origin_pos"], cal_set["pairs"],
                                 cal_set["in_horizon"], config, max_groups,
                                 cache_dir=None if cache_root is None else cache_root / "calibracion")
    corrections = cqr.calibrate(cal_set["y_true"], y_q_cal, cal_set["mask"], cal_set["day"], context.scale,
                                config.quantiles, INTERVALS)
    del y_q_cal
    print("Correcciones CQR (unidades de la escala del hogar), por intervalo y día de horizonte 1, 7 y 14:")
    print(pd.DataFrame(corrections[:, [0, 6, 13]], index=[f"{round(100 * (b - a))}%" for a, b in INTERVALS],
                       columns=[1, 7, 14]).round(3).to_string())
    y_q_cqr = cqr.apply(y_q, grid.day, context.scale, corrections, config.quantiles, INTERVALS)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{name}_config.json").write_text(json.dumps(config.as_dict(), indent=2, default=str))
    results = {}
    for label, forecast, extra in (("tft", y_q, {}), ("tft_cqr", y_q_cqr, {"correcciones": corrections})):
        tables, mean = evaluate_all(context, forecast, config.quantiles)
        np.savez(output_dir / f"cuantiles_{label}_{fold.name}.npz", quantiles=np.asarray(config.quantiles),
                 y_q=forecast, media=mean, **extra)
        save_tables(tables, output_dir, f"{label}_{fold.name}")
        results[label] = tables
    if cache_root is not None:
        shutil.rmtree(cache_root, ignore_errors=True)  # ya está todo guardado en los .npz
    return results


def evaluate_all(context, y_q, quantiles):
    """Tablas de cuantiles y del pronóstico puntual (media y mediana). Devuelve (tablas, media)."""
    tables = evaluate_quantile_forecast(context, y_q, quantiles)
    mean = mean_from_quantiles(y_q, quantiles)
    median = y_q[int(np.flatnonzero(np.isclose(quantiles, 0.5))[0])]
    for label, forecast in (("media", mean), ("mediana", median)):
        tables.update({f"{label}_{key}": value for key, value in evaluate_forecast(context, forecast).items()})
    return tables, mean


def evaluate_saved(fold, allow_test=False, output_dir=RESULTS_DIR):
    """Reevalúa los .npz ya guardados de un pliegue (sin calibrar y con CQR), sin entrenar ni pronosticar."""
    output_dir = Path(output_dir)
    context = prepare(fold, allow_test=allow_test)
    results = {}
    for label in ("tft", "tft_cqr"):
        path = output_dir / f"cuantiles_{label}_{fold.name}.npz"
        if not path.is_file():
            continue
        saved = np.load(path)
        results[label], _ = evaluate_all(context, saved["y_q"], saved["quantiles"])
        save_tables(results[label], output_dir, f"{label}_{fold.name}")
    if not results:
        raise FileNotFoundError(f"No hay cuantiles_tft_{fold.name}.npz en {output_dir}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena y evalúa el TFT cuantílico")
    parser.add_argument("--fold", choices=list(FOLDS), default="validacion")
    parser.add_argument("--confirmo-test", action="store_true",
                        help="Necesario para evaluar en test, que se usa una sola vez (decisiones.md, sección 2)")
    parser.add_argument("--dry-run", action="store_true", help="Prepara las ventanas y sale, sin entrenar")
    parser.add_argument("--solo-evaluar", action="store_true",
                        help="Reevalúa el .npz ya guardado de este pliegue, sin entrenar ni pronosticar")
    for f in dataclasses.fields(Config):
        if f.name != "quantiles" and f.type in (int, float, str):
            parser.add_argument(f"--{f.name.replace('_', '-')}", type=f.type, default=f.default)
    args = vars(parser.parse_args())
    fold, test_ok, dry = FOLDS[args.pop("fold")], args.pop("confirmo_test"), args.pop("dry_run")
    if args.pop("solo_evaluar"):
        results = evaluate_saved(fold, allow_test=test_ok)
    else:
        results = run(fold, Config(**args), allow_test=test_ok, dry_run=dry)
    pd.set_option("display.width", 200)
    for label, tables in (results or {}).items():
        print(f"\n===== {label} =====")
        print("\nResumen de cuantiles:\n", tables["resumen"].round(3).to_string(index=False))
        print("\nCobertura de los intervalos:\n", tables["intervalos"].round(2).to_string())
        for point in ("media", "mediana"):
            print(f"\nPunto ({point}) por día:\n",
                  tables[f"{point}_por_dia"][["mase_mediana", "sesgo_total"]].round(3).to_string())
            print(f"\nPunto ({point}), energía diaria:\n",
                  tables[f"{point}_energia_diaria"][["error_energia_mediana", "sesgo_energia_total"]].round(2).to_string())