"""CQR (Conformalized Quantile Regression, Romano et al. 2019) para intervalos ya calculados.

Dado un intervalo [inferior, superior] de cualquier modelo cuantílico, CQR lo ensancha (o estrecha)
lo justo para que cubra la cobertura nominal en un conjunto de calibración:

1. Puntuación de conformidad de cada hora de calibración: E = max(inferior − real, real − superior).
   Es negativa si el real cae dentro, y mide cuánto se sale si cae fuera.
2. Corrección Q = el cuantil ⌈(n + 1)(1 − α)⌉/n de las puntuaciones, con α = 1 − cobertura nominal.
3. Intervalo calibrado: [inferior − Q, superior + Q].

Aquí las puntuaciones se dividen por la escala del hogar (la del MASE) para que los hogares sean
comparables, y la corrección se calcula por día de horizonte, porque el error crece con el horizonte.
Sirve para dos cosas: calibrar el TFT con el mismo procedimiento que cmazorra usa con LightGBM, y así
comparar el modelo y no la calibración, y comprobar que el CQR de cmazorra hace lo que debe.

El conjunto de calibración sale del periodo de ajuste, nunca del año evaluado: los orígenes de sus
últimos 42 días, pronosticados con el modelo entrenado sin ellos (docs/modelado/decisiones.md,
sección 3).
"""
import numpy as np

from src.evaluation.quantile_metrics import _interval_positions
from src.evaluation.splits import HORIZON_DAYS


def conformity_scores(real, low, high):
    """E = max(inferior − real, real − superior)."""
    return np.maximum(low - real, real - high)


def conformal_quantile(scores, alpha):
    """Cuantil ⌈(n + 1)(1 − α)⌉/n de las puntuaciones. Si n es pequeño y el nivel pasa de 1, devuelve el máximo."""
    scores = np.asarray(scores, dtype="float64")
    scores = scores[np.isfinite(scores)]
    if scores.size == 0:
        raise ValueError("No hay puntuaciones para calibrar")
    level = min(1.0, np.ceil((scores.size + 1) * (1.0 - alpha)) / scores.size)
    return float(np.quantile(scores, level, method="inverted_cdf"))  # el k-ésimo valor, k = ⌈(n + 1)(1 − α)⌉


def calibrate(y_true, y_q, mask, day, scale, quantiles, intervals):
    """Correcciones CQR, en unidades de la escala del hogar, de forma (intervalos, HORIZON_DAYS).

    y_true, y_q, mask y day son los del conjunto de calibración (forma de metrics.py; day es
    ForecastGrid.day). Un día de horizonte sin horas de calibración da NaN.
    """
    positions = _interval_positions(quantiles, intervals)
    day = np.broadcast_to(day[None, :, :], y_true.shape)
    scaled_scale = np.broadcast_to(scale[:, None, None], y_true.shape)
    corrections = np.full((len(intervals), HORIZON_DAYS), np.nan)
    for i, ((low_tau, high_tau), (i_low, i_high)) in enumerate(zip(intervals, positions)):
        scores = conformity_scores(y_true, y_q[i_low], y_q[i_high]) / scaled_scale
        alpha = 1.0 - (high_tau - low_tau)
        for k in range(1, HORIZON_DAYS + 1):
            use = mask & (day == k)
            if use.any():
                corrections[i, k - 1] = conformal_quantile(scores[use], alpha)
    return corrections


def apply(y_q, day, scale, corrections, quantiles, intervals):
    """Devuelve una copia de y_q con los extremos de cada intervalo corregidos.

    Los extremos se mueven Q·escala del hogar. El inferior no baja de 0 (el consumo no es negativo)
    y, como los intervalos están anidados y sus correcciones difieren, se reordenan los cuantiles
    al final para que no se crucen. Las horas fuera del horizonte (day = 0) no se tocan.
    """
    positions = _interval_positions(quantiles, intervals)
    out = np.array(y_q, dtype="float32", copy=True)
    k = np.clip(day.astype("int64") - 1, 0, HORIZON_DAYS - 1)
    in_horizon = day > 0
    for i, (i_low, i_high) in enumerate(positions):
        if np.isnan(corrections[i]).any():
            raise ValueError("Hay días de horizonte sin corrección: calibrar con más orígenes")
        shift = (corrections[i][k] * in_horizon)[None, :, :] * scale[:, None, None]  # (hogares, orígenes, pasos)
        out[i_low] = np.maximum(out[i_low] - shift, 0.0)
        out[i_high] = out[i_high] + shift
    return np.sort(out, axis=0)
