"""Respuesta de cada hogar al calor y al frío en el periodo de ajuste (docs/modelado/decisiones.md, pregunta 5).

Son características fijas del hogar: solo usan días del periodo de ajuste del pliegue, así que no
tienen información del periodo evaluado. Sirven para que un modelo global distinga, por ejemplo, los
hogares con aire acondicionado.

- climate_sensitivity (la de la primera versión de LightGBM): sens_calor y sens_frio, el consumo de
  los días muy calurosos o muy fríos frente al de los templados.
- climate_slopes: pend_calor, pend_calor_tarde y pend_frio, pendientes frente a los grados de calor y
  de frío, contraídas hacia la mediana de los hogares. No mejoró en validación (resultados.md, 1.5).

weather es la tabla de src/features/weather.py: weather_features.
"""
import numpy as np
import pandas as pd

from src.features.calendar import day_calendar, hour_start_local, local_date
from src.features.weather import COLD_C, HOT_C

SENSITIVITY_FEATURES = ["sens_calor", "sens_frio"]
SLOPE_FEATURES = ["pend_calor", "pend_calor_tarde", "pend_frio"]
HOT_DAY_C = 28.0
COLD_DAY_C = 13.0
HEAT_BASE_C = 25.0
AFTERNOON_HOURS = (15, 22)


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
