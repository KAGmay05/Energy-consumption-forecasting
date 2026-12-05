"""LightGBM global para el consumo horario a 14 días (docs/modelado/decisiones.md, secciones 1 a 3 y 9).

Config() es la primera versión, elegida con el pliegue de validación. Las cifras y los experimentos
están en docs/modelado/resultados.md, sección 1.5.

Planteamiento
- Un único modelo para los 300 hogares (pregunta 5) que recibe el paso h como variable: una fila
  por hogar, origen y paso.
- El objetivo es demand_kwh dividido por la media del hogar en los 28 días anteriores al origen, la
  escala. Los retardos se dividen por la misma escala. El pronóstico se multiplica de vuelta.
- Solo se usa el consumo de las horas que terminan en el origen t0 o antes. Los retardos son, por eso,
  relativos al origen: la misma hora de cada uno de los 7 días anteriores, la misma hora de la última
  semana, medias recientes y el CL de la misma hora (pregunta 4). Valen para todos los pasos.
- El clima de la hora pronosticada sale de ERA5 (pronóstico perfecto, G9): temperatura de la hora,
  media y máxima del día local, y grados por debajo de 17 °C y por encima de 23 °C. En lugar de la
  estación, la temperatura media de las 168 horas anteriores al origen y su diferencia con la media
  del día pronosticado (pregunta 10).
- El calendario de la hora pronosticada sale de src/features/calendar.py: hora local, hora estándar,
  día de la semana, festivo y Navidad. La marca de casa vacía nunca entra.
- Del hogar, su identificador como variable categórica y su respuesta al calor y al frío en el
  periodo de ajuste (climate_sensitivity). El identificador solo sirve para los hogares con los que se
  entrenó: para uno nuevo, use_customer=False, que pierde poco (resultados.md, sección 1.5).

Entrenamiento
- Se entrena con orígenes del periodo de ajuste del pliegue cuyo horizonte entero cae dentro de ese
  periodo, así que ninguna hora evaluada se ve al entrenar.
- Para limitar el tamaño se toma uno de cada `origin_stride` orígenes y una fracción `row_fraction`
  de las filas.
- Pérdida L2, con cada fila ponderada por su escala relativa a la del hogar (pregunta 3). Sin pesos,
  las filas con escala muy baja (vuelta de una casa vacía) tienen cocientes enormes que dominan la
  pérdida y sesgan el pronóstico hacia arriba.
- El número de árboles se elige con parada temprana sobre los orígenes de los últimos
  `early_stopping_days` días, y después se reentrena con todo el periodo (refit). Sin reentrenar, el
  modelo pierde la transición de estación que precede al año evaluado y subestima en invierno.

Otras opciones de Config, descartadas en validación: target="ancla" (aprender la corrección sobre la
media de 7 días), use_season=True, weight_power distinto de 1 y más hojas. La versión cuantílica
(segunda tarea) usará objective="quantile" con un modelo por cuantil.

Ejecutar como módulo para entrenar y evaluar en el pliegue de validación:

    python -m src.models.lightgbm_model
"""
import argparse
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.panel import load_panel
from src.evaluation.runner import RESULTS_DIR, evaluate_forecast, prepare, save_tables
from src.evaluation.segments import WEATHER_PATH
from src.evaluation.splits import FOLDS, HISTORY_DAYS, HORIZON_DAYS, MAX_STEPS, Fold, forecast_grid, gather
from src.features.calendar import LOCAL_TZ, day_calendar, hour_calendar, hour_start_local, local_date
from src.models.baselines import recent_hours, repeat_over_horizon

COLD_C = 17.0
HOT_C = 23.0
LAG_DAYS = 7

CALENDAR_FEATURES = ["paso", "dia_horizonte", "hora_local", "hora_estandar", "dia_semana", "festivo",
                     "navidad", "estacion"]
WEATHER_FEATURES = ["temp", "temp_media_dia", "temp_max_dia", "grados_frio", "grados_calor"]
HISTORY_FEATURES = [*(f"lag_dia_{d}" for d in range(1, LAG_DAYS + 1)), "media_7_dias", "lag_semana",
                    "media_24h", "media_168h"]
TEMPERATURE_HISTORY_FEATURES = ["temp_previa_7d", "dif_temp"]
CL_FEATURES = ["cl_lag_dia_1", "cl_media_7_dias"]
SENSITIVITY_FEATURES = ["sens_calor", "sens_frio"]
SLOPE_FEATURES = ["pend_calor", "pend_calor_tarde", "pend_frio"]
SENSITIVITY_METHODS = ("umbral", "pendiente")
HOT_DAY_C = 28.0
COLD_DAY_C = 13.0
HEAT_BASE_C = 25.0
AFTERNOON_HOURS = (15, 22)
TARGETS = ("ratio", "ancla")


@dataclass
class Config:
    """Configuración del modelo. Los valores son la propuesta inicial, POR DECIDIR con validación."""
    params: dict = field(default_factory=lambda: {
        "objective": "regression",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "verbosity": -1,
    })
    num_boost_round: int = 3000
    early_stopping_days: int | None = 42
    early_stopping_rounds: int = 50
    refit: bool = True
    log_target: bool = False
    origin_stride: int = 2
    row_fraction: float = 0.25
    use_customer: bool = True
    use_season: bool = False
    use_temperature_history: bool = True
    use_cl_history: bool = True
    use_climate_sensitivity: bool = True
    sensitivity_method: str = "umbral"
    target: str = "ratio"
    weight_power: float = 1.0
    weight_by_customer: bool = True
    origin_chunk: int = 20
    seed: int = 0

    def __post_init__(self):
        if self.target not in TARGETS:
            raise ValueError(f"Objetivo desconocido: {self.target}. Opciones: {TARGETS}")
        if self.log_target and self.target != "ratio":
            raise ValueError("log_target solo se puede usar con target='ratio'")
        if self.sensitivity_method not in SENSITIVITY_METHODS:
            raise ValueError(f"Método de sensibilidad desconocido: {self.sensitivity_method}. "
                             f"Opciones: {SENSITIVITY_METHODS}")
        if self.weight_power < 0:
            raise ValueError("weight_power no puede ser negativo")

    @property
    def features(self):
        calendar = [name for name in CALENDAR_FEATURES if self.use_season or name != "estacion"]
        extra = TEMPERATURE_HISTORY_FEATURES if self.use_temperature_history else []
        extra = [*extra, *CL_FEATURES] if self.use_cl_history else extra
        if self.use_climate_sensitivity:
            extra = [*extra, *(SENSITIVITY_FEATURES if self.sensitivity_method == "umbral" else SLOPE_FEATURES)]
        extra = [*extra, "hogar"] if self.use_customer else extra
        return [*calendar, *WEATHER_FEATURES, *HISTORY_FEATURES, *extra]


# ── Clima ─────────────────────────────────────────────────────────────


def weather_features(temperature):
    """Variables de clima de cada hora a partir de la temperatura horaria de ERA5.

    temperature es una Series indexada por la marca UTC, con zona, del final de cada hora. El
    resultado está indexado por la misma marca en UTC sin zona, como ForecastGrid.target_utc.
    """
    days = np.asarray(local_date(temperature.index))
    by_day = temperature.groupby(days)
    frame = pd.DataFrame({
        "temp": temperature.to_numpy(),
        "temp_media_dia": by_day.transform("mean").to_numpy(),
        "temp_max_dia": by_day.transform("max").to_numpy(),
    }, index=pd.DatetimeIndex(temperature.index).tz_convert(None))
    frame["grados_frio"] = (COLD_C - frame["temp"]).clip(lower=0)
    frame["grados_calor"] = (frame["temp"] - HOT_C).clip(lower=0)
    # Media de las 168 horas que terminan en cada marca: en un origen, solo usa horas anteriores.
    frame["temp_media_168h"] = frame["temp"].rolling(24 * LAG_DAYS).mean()
    return frame[[*WEATHER_FEATURES, "temp_media_168h"]]


def load_weather_features(path=WEATHER_PATH):
    """Lee ERA5 procesado y devuelve weather_features."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró {path}. Ejecutar antes: python -m src.preprocessing.weather")
    return weather_features(pd.read_parquet(path, columns=["temperature_2m"])["temperature_2m"])


# ── Variables ─────────────────────────────────────────────────────────


def subgrid(grid, origins):
    """El ForecastGrid restringido a algunos orígenes (índices o máscara)."""
    return dataclasses.replace(
        grid, origins=grid.origins[origins], target_utc=grid.target_utc[origins],
        fecha_local=grid.fecha_local[origins], hora_local=grid.hora_local[origins], day=grid.day[origins],
        in_horizon=grid.in_horizon[origins])


def target_features(grid, weather):
    """Calendario y clima de cada hora pronosticada: dict nombre -> (orígenes, MAX_STEPS), NaN fuera del horizonte."""
    targets = pd.DatetimeIndex(grid.target_utc[grid.in_horizon]).tz_localize("UTC")
    hours = hour_calendar(targets)
    climate = weather[WEATHER_FEATURES].reindex(targets.tz_convert(None))
    if climate.isna().any().any():
        raise ValueError("Falta el clima de alguna hora pronosticada")
    previous = weather["temp_media_168h"].reindex(grid.origins.tz_convert(None)).to_numpy()
    previous = np.broadcast_to(previous[:, None], grid.in_horizon.shape)

    columns = {
        "paso": np.broadcast_to(grid.steps, grid.in_horizon.shape),
        "dia_horizonte": grid.day,
        "hora_local": hours["hora_local"].to_numpy(),
        "hora_estandar": hours["hora_estandar"].to_numpy(),
        "dia_semana": hours["dia_semana"].to_numpy(),
        "festivo": hours["festivo"].to_numpy(),
        "navidad": hours["navidad"].to_numpy(),
        "estacion": hours["estacion"].cat.codes.to_numpy(),
        **{name: climate[name].to_numpy() for name in WEATHER_FEATURES},
        "temp_previa_7d": previous,
    }
    result = {}
    for name, values in columns.items():
        matrix = np.full(grid.in_horizon.shape, np.nan, dtype="float32")
        if values.shape == grid.in_horizon.shape:
            matrix[grid.in_horizon] = values[grid.in_horizon]
        else:
            matrix[grid.in_horizon] = values
        result[name] = matrix
    result["dif_temp"] = result["temp_media_dia"] - result["temp_previa_7d"]
    return result


def history_features(panel, grid, use_cl=False):
    """Retardos relativos al origen, divididos por la escala.

    Devuelve (dict nombre -> (hogares, orígenes, MAX_STEPS), escala (hogares, orígenes)). La escala es
    la media del hogar en los 28 días anteriores al origen; es NaN si falta alguna de esas horas.
    Con use_cl añade el CL de la misma hora del último día y su media de 7 días, también divididos
    por la escala del consumo total; el panel necesita entonces la columna cl_kwh.
    """
    recent = recent_hours(panel, grid, 24 * HISTORY_DAYS)
    scale = recent.mean(axis=2)
    scale = np.where(scale > 0, scale, np.nan)

    week = recent[:, :, -24 * LAG_DAYS:]
    days = week.reshape(week.shape[0], week.shape[1], LAG_DAYS, 24)
    result = {f"lag_dia_{d}": repeat_over_horizon(days[:, :, LAG_DAYS - d, :], grid, 24)
              for d in range(1, LAG_DAYS + 1)}
    result["media_7_dias"] = repeat_over_horizon(days.mean(axis=2), grid, 24)
    result["lag_semana"] = repeat_over_horizon(week, grid, 24 * LAG_DAYS)
    levels = {"media_24h": recent[:, :, -24:].mean(axis=2), "media_168h": week.mean(axis=2)}
    for name, level in levels.items():
        result[name] = np.broadcast_to(level[:, :, None], result["media_7_dias"].shape)
    if use_cl:
        cl = recent_hours(panel, grid, 24 * LAG_DAYS, "cl_kwh").reshape(week.shape[0], week.shape[1], LAG_DAYS, 24)
        result["cl_lag_dia_1"] = repeat_over_horizon(cl[:, :, -1, :], grid, 24)
        result["cl_media_7_dias"] = repeat_over_horizon(cl.mean(axis=2), grid, 24)
    return {name: (values / scale[:, :, None]).astype("float32") for name, values in result.items()}, scale


def climate_sensitivity(panel, fold, weather):
    """Respuesta de cada hogar al calor y al frío en el periodo de ajuste: dict nombre -> (hogares,).

    Con el consumo medio horario de cada día local, dividido por la media del hogar:
    - sens_calor: media de los días con máxima de HOT_DAY_C o más, entre la de los días templados, menos 1.
    - sens_frio: lo mismo con los días de media de COLD_DAY_C o menos.
    Los días templados tienen la media entre COLD_C y HOT_C y la máxima por debajo de HOT_DAY_C. Solo
    se usan días del periodo de ajuste, así que es una característica fija del hogar, sin información
    del periodo evaluado. Sirve para que el modelo global distinga, por ejemplo, los hogares con aire
    acondicionado.
    """
    fit = fold.fit_hours(panel.timestamps)
    dates = local_date(panel.timestamps[fit])
    daily = pd.DataFrame(panel["demand_kwh"][:, fit].T, index=dates).groupby(level=0).mean()
    daily = daily / daily.mean()

    climate = weather[["temp_media_dia", "temp_max_dia"]]
    climate = climate.groupby(np.asarray(local_date(climate.index.tz_localize("UTC")))).first()
    climate = climate.reindex(daily.index)
    hot = (climate["temp_max_dia"] >= HOT_DAY_C).to_numpy()
    cold = (climate["temp_media_dia"] <= COLD_DAY_C).to_numpy()
    mild = ((climate["temp_media_dia"] > COLD_C) & (climate["temp_media_dia"] < HOT_C)
            & (climate["temp_max_dia"] < HOT_DAY_C)).to_numpy()
    if min(hot.sum(), cold.sum(), mild.sum()) < 5:
        raise ValueError("Hay menos de 5 días calurosos, fríos o templados en el periodo de ajuste")
    base = daily[mild].mean().to_numpy()
    return {"sens_calor": daily[hot].mean().to_numpy() / base - 1,
            "sens_frio": daily[cold].mean().to_numpy() / base - 1}


def shrink(estimates, standard_errors):
    """Contracción empírica tipo Bayes hacia la mediana de los hogares.

    Cada estimación se acerca a la mediana en proporción a su incertidumbre: con varianza entre hogares
    tau², el peso propio es tau² / (tau² + se²). Un hogar con una pendiente muy incierta queda cerca de
    la mediana; uno con mucha evidencia conserva la suya.
    """
    center = np.nanmedian(estimates)
    # La mediana y no la media de se²: un solo hogar muy incierto no debe contraer a todos.
    tau2 = max(np.nanvar(estimates) - np.nanmedian(standard_errors ** 2), 1e-9)
    weight = tau2 / (tau2 + standard_errors ** 2)
    return np.where(np.isfinite(estimates), center + weight * (estimates - center), center)


def regression_slopes(y, design):
    """Coeficientes y errores estándar de MCO para cada columna de y (días × hogares), sin los NaN."""
    coefs = np.full((y.shape[1], design.shape[1]), np.nan)
    errors = np.full_like(coefs, np.nan)
    for j in range(y.shape[1]):
        ok = np.isfinite(y[:, j])
        X, target = design[ok], y[ok, j]
        if ok.sum() <= design.shape[1] + 5:
            continue
        beta, *_ = np.linalg.lstsq(X, target, rcond=None)
        residual = target - X @ beta
        sigma2 = residual @ residual / (len(target) - X.shape[1])
        covariance = sigma2 * np.linalg.pinv(X.T @ X)
        coefs[j], errors[j] = beta, np.sqrt(np.diag(covariance))
    return coefs, errors


def climate_slopes(panel, fold, weather):
    """Respuesta de cada hogar al calor y al frío como pendientes, con contracción: dict nombre -> (hogares,).

    Con el consumo medio horario de cada día local del periodo de ajuste, dividido por la media del
    hogar, se ajusta por hogar consumo = a + b_frío · grados de frío + b_calor · grados de calor +
    c · no laborable. Los grados de calor son la máxima del día por encima de HEAT_BASE_C y los de
    frío, la media por debajo de COLD_C. Usa todos los días, no solo los extremos, y el término de no
    laborable evita que el fin de semana se confunda con el clima.
    - pend_calor y pend_frio: las pendientes del día entero.
    - pend_calor_tarde: la de calor con solo las horas de AFTERNOON_HOURS, cuando se usa el aire
      acondicionado.
    Cada pendiente se contrae hacia la mediana de los hogares según su error estándar (shrink).
    """
    fit = fold.fit_hours(panel.timestamps)
    start = hour_start_local(panel.timestamps[fit])
    dates = start.tz_localize(None).normalize()
    hours = np.asarray(start.hour)
    values = panel["demand_kwh"][:, fit]

    def daily_mean(mask):
        frame = pd.DataFrame(values[:, mask].T, index=dates[mask]).groupby(level=0).mean()
        return frame / frame.mean()

    whole = daily_mean(np.ones(len(hours), dtype=bool))
    afternoon = daily_mean((hours >= AFTERNOON_HOURS[0]) & (hours < AFTERNOON_HOURS[1])).reindex(whole.index)

    climate = weather[["temp_media_dia", "temp_max_dia"]]
    climate = climate.groupby(np.asarray(local_date(climate.index.tz_localize("UTC")))).first().reindex(whole.index)
    if climate.isna().any().any():
        raise ValueError("Falta el clima de algún día del periodo de ajuste")
    not_working = ~day_calendar(whole.index)["laborable"].to_numpy()
    design = np.column_stack([np.ones(len(whole)),
                              np.clip(COLD_C - climate["temp_media_dia"].to_numpy(), 0, None),
                              np.clip(climate["temp_max_dia"].to_numpy() - HEAT_BASE_C, 0, None),
                              not_working.astype(float)])

    coefs, errors = regression_slopes(whole.to_numpy(), design)
    coefs_pm, errors_pm = regression_slopes(afternoon.to_numpy(), design)
    return {"pend_calor": shrink(coefs[:, 2], errors[:, 2]),
            "pend_calor_tarde": shrink(coefs_pm[:, 2], errors_pm[:, 2]),
            "pend_frio": shrink(coefs[:, 1], errors[:, 1])}


def build_features(panel, grid, weather, config):
    """Matriz de variables (hogares, orígenes, MAX_STEPS, variables) y la escala (hogares, orígenes)."""
    history, scale = history_features(panel, grid, use_cl=config.use_cl_history)
    target = target_features(grid, weather)
    shape = (len(panel.customers), *grid.in_horizon.shape)
    if config.use_climate_sensitivity:
        sensitivity = climate_sensitivity if config.sensitivity_method == "umbral" else climate_slopes
        for name, values in sensitivity(panel, grid.fold, weather).items():
            target[name] = values.astype("float32")[:, None, None]
    if config.use_customer:
        target["hogar"] = np.arange(len(panel.customers), dtype="float32")[:, None, None]
    columns = {**history, **target}
    X = np.empty((*shape, len(config.features)), dtype="float32")
    for i, name in enumerate(config.features):
        X[..., i] = np.broadcast_to(columns[name], shape)
    return X, scale


# ── Entrenamiento y pronóstico ────────────────────────────────────────


def anchor(X, config):
    """Lo que se resta al objetivo normalizado: 0 con "ratio", la media de 7 días con "ancla"."""
    if config.target == "ratio":
        return 0.0
    return X[..., config.features.index("media_7_dias")]


def fit_period_fold(fold):
    """Pseudo-pliegue cuyos orígenes son los del periodo de ajuste con 28 días de historia y el horizonte dentro."""
    first = fold.fit_first_day + pd.Timedelta(days=HISTORY_DAYS + 1)
    return Fold(f"{fold.name}_ajuste", fold.fit_first_day, fold.fit_last_day, first, fold.fit_last_day)


def chunks(n, size):
    for start in range(0, n, size):
        yield np.arange(start, min(start + size, n))


def split_origins(grid, early_stopping_days):
    """Índices de los orígenes de entrenamiento y de validación interna para la parada temprana.

    La validación interna son los orígenes de los últimos early_stopping_days días. Los de
    entrenamiento son los que terminan su horizonte antes del primer origen de validación, para que
    ninguna hora se use en las dos partes.
    """
    dates = grid.origins.tz_convert(LOCAL_TZ).tz_localize(None).normalize()
    first_valid = dates.max() - pd.Timedelta(days=early_stopping_days - 1)
    valid = np.flatnonzero(dates >= first_valid)
    train = np.flatnonzero(dates + pd.Timedelta(days=HORIZON_DAYS) <= first_valid)
    if len(train) == 0 or len(valid) == 0:
        raise ValueError("El periodo de ajuste es demasiado corto para esa validación interna")
    return train, valid


def training_data(panel, fold, weather, config, origins=None):
    """Filas de entrenamiento (X, y, w) con el objetivo normalizado, solo del periodo de ajuste.

    origins restringe los orígenes del periodo de ajuste (índices, antes de aplicar origin_stride).

    El peso w es la escala elevada a weight_power: 1 con 0, y con 2 la pérdida L2 sobre el cociente
    equivale al error en kWh². Con weight_by_customer, la escala se divide antes por la escala media
    del hogar, para que los hogares que más consumen no pesen más. Los pesos se dividen por su media.
    """
    rng = np.random.default_rng(config.seed)
    grid = forecast_grid(fit_period_fold(fold))
    if origins is not None:
        grid = subgrid(grid, origins)
    grid = subgrid(grid, np.arange(0, len(grid.origins), config.origin_stride))
    parts_X, parts_y, parts_w, parts_c = [], [], [], []
    for origins in chunks(len(grid.origins), config.origin_chunk):
        chunk = subgrid(grid, origins)
        X, scale = build_features(panel, chunk, weather, config)
        y = gather(panel, "demand_kwh", chunk) / scale[:, :, None] - anchor(X, config)
        if config.log_target:
            y = np.log1p(y)
        keep = chunk.in_horizon[None] & np.isfinite(y)
        if "cl_estimated" in panel.values:
            keep &= ~gather(panel, "cl_estimated", chunk)
        keep &= rng.random(keep.shape) < config.row_fraction
        parts_X.append(X[keep])
        parts_y.append(y[keep].astype("float32"))
        parts_w.append(np.broadcast_to(scale[:, :, None], keep.shape)[keep])
        parts_c.append(np.broadcast_to(np.arange(len(panel.customers))[:, None, None], keep.shape)[keep])
    X, y = np.concatenate(parts_X), np.concatenate(parts_y)
    if config.weight_power == 0:
        return X, y, np.ones(len(y), dtype="float32")
    scale, customer = np.concatenate(parts_w), np.concatenate(parts_c)
    if config.weight_by_customer:
        scale = scale / (np.bincount(customer, weights=scale) / np.maximum(np.bincount(customer), 1))[customer]
    w = scale ** config.weight_power
    return X, y, (w / w.mean()).astype("float32")


def train(panel, fold, weather, config=None):
    """Entrena el modelo con el periodo de ajuste del pliegue."""
    import lightgbm as lgb

    config = config or Config()
    categorical = ["hogar"] if config.use_customer else []
    params = {**config.params, "seed": config.seed}

    def dataset(origins=None, reference=None):
        X, y, w = training_data(panel, fold, weather, config, origins)
        return lgb.Dataset(X, y, weight=w, feature_name=config.features, categorical_feature=categorical,
                           reference=reference)

    if config.early_stopping_days is None:
        return lgb.train(params, dataset(), num_boost_round=config.num_boost_round)
    train_origins, valid_origins = split_origins(forecast_grid(fit_period_fold(fold)), config.early_stopping_days)
    train_set = dataset(train_origins)
    valid_set = dataset(valid_origins, reference=train_set)
    model = lgb.train(params, train_set, num_boost_round=config.num_boost_round, valid_sets=[valid_set],
                      callbacks=[lgb.early_stopping(config.early_stopping_rounds, verbose=False)])
    if not config.refit:
        return model
    # Con un solo año de ajuste, la validación interna quita al entrenamiento el final del periodo, que
    # es la transición de estación previa al año evaluado. Se reentrena con todo el periodo y el número
    # de árboles elegido.
    return lgb.train(params, dataset(), num_boost_round=model.best_iteration)


def predict(model, panel, grid, weather, config=None):
    """Pronóstico en kWh (hogares, orígenes, MAX_STEPS), con NaN fuera del horizonte."""
    config = config or Config()
    forecast = np.full((len(panel.customers), len(grid.origins), MAX_STEPS), np.nan)
    for origins in chunks(len(grid.origins), config.origin_chunk):
        chunk = subgrid(grid, origins)
        X, scale = build_features(panel, chunk, weather, config)
        values = model.predict(X.reshape(-1, X.shape[-1])).reshape(X.shape[:-1])
        if config.log_target:
            values = np.expm1(values)
        values = values + anchor(X, config)
        values = values * scale[:, :, None]
        values[:, ~chunk.in_horizon] = np.nan
        forecast[:, origins] = values
    return forecast


def save_forecast(path, forecast, panel, grid):
    """Guarda la matriz de pronósticos en kWh para usarla en la cadena (batería y horas de suministro).

    El archivo .npz tiene:
    - forecast: float32 (hogares, orígenes, MAX_STEPS), NaN fuera del horizonte. La columna j es el paso
      h = j + 1, la hora que termina en origen + h horas.
    - customers: número de hogar de cada fila.
    - origins: marca UTC, sin zona, de cada origen t0.
    - target_utc: marca UTC, sin zona, del final de cada hora pronosticada (orígenes, MAX_STEPS).
    - day: día de horizonte k de cada hora, de 1 a 14, y 0 fuera del horizonte.
    """
    np.savez_compressed(path, forecast=forecast.astype("float32"), customers=panel.customers,
                        origins=grid.origins.tz_convert(None).to_numpy(), target_utc=grid.target_utc,
                        day=grid.day)


def load_forecast(path):
    """Lee un archivo de save_forecast como dict de arrays."""
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def run(fold, allow_test=False, config=None, output_dir=RESULTS_DIR):
    """Entrena, pronostica y evalúa en un pliegue, y guarda en output_dir las tablas, el modelo y los pronósticos."""
    config = config or Config()
    context = prepare(fold, allow_test=allow_test)
    if config.use_cl_history:
        context = dataclasses.replace(context, panel=load_panel(columns=("demand_kwh", "cl_estimated", "cl_kwh")))
    weather = load_weather_features()
    model = train(context.panel, fold, weather, config)
    print("Entrenado")
    forecast = predict(model, context.panel, context.grid, weather, config)
    tables = evaluate_forecast(context, forecast)
    save_tables(tables, output_dir, f"lightgbm_{fold.name}")
    model.save_model(str(Path(output_dir) / f"lightgbm_{fold.name}.txt"))
    forecast_path = Path(output_dir) / f"lightgbm_{fold.name}_pronostico.npz"
    save_forecast(forecast_path, forecast, context.panel, context.grid)
    print(f"Guardado: {forecast_path}")
    return tables, model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena y evalúa LightGBM")
    parser.add_argument("--fold", choices=list(FOLDS), default="validacion")
    parser.add_argument("--confirmo-test", action="store_true",
                        help="Necesario para evaluar en test, que se usa una sola vez (decisiones.md, sección 2)")
    args = parser.parse_args()

    tables, _ = run(FOLDS[args.fold], allow_test=args.confirmo_test)
    by_day = tables["por_dia"]
    pd.set_option("display.width", 200)
    print("\nPor día de horizonte (mediana de los hogares):")
    print(by_day[["mase_mediana", "sesgo_total"]].round(3).to_string())
