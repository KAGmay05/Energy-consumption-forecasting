"""Pruebas de quantile_metrics.py y cqr.py con datos sintéticos."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation import cqr
from src.evaluation.metrics import energy_scale, evaluate, mase_scale
from src.evaluation.quantile_metrics import (INTERVALS, QUANTILES, evaluate_quantiles, interval_label,
                                             household_quantile_sums, mean_from_quantiles)
from src.evaluation.runner import save_tables
from src.evaluation.splits import VALIDATION, evaluation_mask, forecast_grid, gather

QUANTILES_3 = (0.1, 0.5, 0.9)
INTERVALS_3 = ((0.1, 0.9),)


def make_grid(n_origins, steps):
    """Un ForecastGrid de mentira: el día de horizonte 1 a 14 y la hora local de cada paso (24 pasos por día)."""
    day = np.tile(np.arange(steps) // 24 + 1, (n_origins, 1)).astype("int8")
    hora_local = np.tile(np.arange(steps) % 24, (n_origins, 1)).astype("int8")
    return SimpleNamespace(day=day, hora_local=hora_local)


def exponential_case(n_customers=4, n_origins=40, steps=48, seed=0, shrink=1.0):
    """Reales exponenciales y cuantiles teóricos (opcionalmente encogidos hacia la mediana)."""
    rng = np.random.default_rng(seed)
    y = rng.exponential(1.0, (n_customers, n_origins, steps))
    median = -np.log(0.5)
    y_q = np.stack([median + shrink * (-np.log(1 - tau) - median) for tau in QUANTILES])
    y_q = np.broadcast_to(y_q[:, None, None, None], (len(QUANTILES), *y.shape)).copy()
    return y, y_q


def test_pinball_and_interval_by_hand():
    y = np.full((1, 1, 4), 2.0)
    y_q = np.stack([np.full((1, 1, 4), v) for v in (1.0, 1.5, 3.0)])  # q10, q50, q90
    mask = np.ones(y.shape, dtype=bool)
    sums = household_quantile_sums(y, y_q, mask, QUANTILES_3, INTERVALS_3, {"t": (np.zeros(y.shape, "int64"), 1)})["t"]
    # y = 2 > q10 = 1: 0,1·1 = 0,1 por hora. y = 2 > q50 = 1,5: 0,5·0,5 = 0,25. y = 2 < q90 = 3: 0,1·1 = 0,1
    np.testing.assert_allclose(sums["pinball"][0, 0] / 4, [0.1, 0.25, 0.1])
    np.testing.assert_allclose(sums["debajo"][0, 0] / 4, [0.0, 0.0, 1.0])  # real ≤ cuantil
    assert sums["dentro"][0, 0, 0] == 4 and sums["anchura"][0, 0, 0] / 4 == pytest.approx(2.0)
    assert sums["winkler"][0, 0, 0] / 4 == pytest.approx(2.0)  # dentro: solo la anchura


def test_winkler_penalizes_misses():
    y = np.full((1, 1, 2), 5.0)  # fuera del intervalo [1, 3] por 2
    y_q = np.stack([np.full((1, 1, 2), v) for v in (1.0, 2.0, 3.0)])
    sums = household_quantile_sums(y, y_q, np.ones(y.shape, bool), QUANTILES_3, INTERVALS_3,
                                   {"t": (np.zeros(y.shape, "int64"), 1)})["t"]
    alpha = 0.2
    assert sums["dentro"].sum() == 0
    assert sums["winkler"][0, 0, 0] / 2 == pytest.approx(2.0 + 2.0 / alpha * 2.0)


def test_true_quantiles_are_calibrated():
    y, y_q = exponential_case()
    grid = make_grid(*y.shape[1:])
    tables = evaluate_quantiles(y, y_q, np.ones(y.shape, bool), grid, np.ones(y.shape[0]))
    assert tables["cuantiles"]["error_cobertura"].abs().max() < 2.0
    assert tables["intervalos"]["error_cobertura"].abs().max() < 2.0
    assert set(tables["intervalos"].index) == {interval_label(i) for i in INTERVALS}
    by_day = tables["intervalos_por_dia"]
    assert (by_day["horas"] > 0).sum() == 2 * len(INTERVALS)  # 2 días de horizonte en este caso
    assert tables["resumen"].shape == (1, 5)


def test_too_narrow_intervals_undercover_and_score_worse():
    y, good = exponential_case()
    _, narrow = exponential_case(shrink=0.3)
    grid, mask, scale = make_grid(*y.shape[1:]), np.ones(y.shape, bool), np.ones(y.shape[0])
    t_good = evaluate_quantiles(y, good, mask, grid, scale)
    t_narrow = evaluate_quantiles(y, narrow, mask, grid, scale)
    assert (t_narrow["intervalos"]["error_cobertura"] < -5).all()
    assert (t_narrow["intervalos"]["anchura_kwh"] < t_good["intervalos"]["anchura_kwh"]).all()
    assert t_narrow["resumen"]["winkler_medio_mediana"][0] > t_good["resumen"]["winkler_medio_mediana"][0]
    assert t_narrow["resumen"]["pinball_medio_mediana"][0] > t_good["resumen"]["pinball_medio_mediana"][0]


def test_mask_and_nan_handling():
    y, y_q = exponential_case(n_customers=2, n_origins=5, steps=24)
    grid, scale = make_grid(5, 24), np.ones(2)
    mask = np.ones(y.shape, bool)
    mask[:, :, 12:] = False
    y_q[:, :, :, 12:] = np.nan  # fuera de la máscara no se mira
    y_masked = y.copy()
    y_masked[:, :, 12:] = np.nan
    tables = evaluate_quantiles(y_masked, y_q, mask, grid, scale)
    assert tables["cuantiles"]["horas"].iloc[0] == 2 * 5 * 12
    mask[:, :, 0] = True
    y_q[:, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="no da el cuantil"):
        evaluate_quantiles(y_masked, y_q, mask, grid, scale)


def test_wrong_shapes_and_missing_interval_raise():
    y, y_q = exponential_case(n_customers=1, n_origins=2, steps=24)
    grid, mask, scale = make_grid(2, 24), np.ones(y.shape, bool), np.ones(1)
    with pytest.raises(ValueError, match="Formas incompatibles"):
        evaluate_quantiles(y, y_q[:-1], mask, grid, scale)
    with pytest.raises(ValueError, match="no está en la lista"):
        evaluate_quantiles(y, y_q, mask, grid, scale, intervals=((0.01, 0.99),))


def test_crossed_quantiles_raise_only_in_evaluated_hours():
    y, y_q = exponential_case(n_customers=1, n_origins=2, steps=24)
    grid, scale, mask = make_grid(2, 24), np.ones(1), np.ones(y.shape, bool)
    y_q[0, 0, 0, 5] = y_q[1, 0, 0, 5] + 1.0  # el cuantil 0,05 queda por encima del 0,1
    with pytest.raises(ValueError, match="cruzados"):
        evaluate_quantiles(y, y_q, mask, grid, scale)
    mask[0, 0, 5] = False
    evaluate_quantiles(y, y_q, mask, grid, scale)


def test_mean_row_averages_the_quantiles_in_each_household():
    # Real y cuantiles constantes en cada hogar. Pinball de cada hora:
    # hogar 1: y = 2, q = (1; 1,5; 3)   -> 0,1, 0,25 y 0,1 (media 0,15)
    # hogar 2: y = 0, q = (1; 2; 3)     -> 0,9, 1,0 y 0,3 (media 0,733)
    # hogar 3: y = 1, q = (0,5; 2; 2,5) -> 0,05, 0,5 y 0,15 (media 0,233)
    y = np.array([2.0, 0.0, 1.0])[:, None, None] * np.ones((3, 1, 24))
    levels = np.array([[1.0, 1.5, 3.0], [1.0, 2.0, 3.0], [0.5, 2.0, 2.5]])  # (hogares, cuantiles)
    y_q = levels.T[:, :, None, None] * np.ones((3, 3, 1, 24))
    tables = evaluate_quantiles(y, y_q, np.ones(y.shape, bool), make_grid(1, 24), np.ones(3), QUANTILES_3,
                                INTERVALS_3)
    media = tables["cuantiles"].loc["media"]
    # La mediana de las medias de cada hogar (0,233) no es la media de las medianas de cada cuantil (0,25)
    assert media["pinball_mediana"] == pytest.approx(0.7 / 3)
    assert media["pinball_media"] == pytest.approx((0.15 + 2.2 / 3 + 0.7 / 3) / 3)
    assert np.isnan(media["cobertura_total"])
    assert tables["resumen"]["pinball_medio_mediana"][0] == pytest.approx(0.7 / 3)


def test_median_pinball_is_half_the_mase(validation_panel):
    grid = forecast_grid(VALIDATION)
    y_true = gather(validation_panel, "demand_kwh", grid)
    mask = evaluation_mask(validation_panel, grid)
    scale = mase_scale(validation_panel, VALIDATION)
    factors = np.array([0.5, 0.7, 0.9, 1.1, 1.2, 1.4, 1.6])  # el cuantil 0,5 es 1,1 veces el real
    tables = evaluate_quantiles(y_true, factors[:, None, None, None] * y_true[None], mask, grid, scale)
    point = evaluate(y_true, 1.1 * y_true, mask, grid, scale, energy_scale(validation_panel, VALIDATION))

    median = tables["cuantiles_por_dia"].xs("q0.5", level="cuantil")
    np.testing.assert_allclose(2 * median["pinball_mediana"], point["por_dia"]["mase_mediana"])
    np.testing.assert_allclose(2 * median["pinball_media"], point["por_dia"]["mase_media"])
    assert len(tables["cuantiles_por_hora"]) == 24 * (len(QUANTILES) + 1)
    assert len(tables["intervalos_noche"]) == 2 * len(INTERVALS)
    assert tables["intervalos_por_hora"].xs("80%", level="intervalo")["horas"].sum() == mask.sum()


def test_segment_tables_and_saving(tmp_path):
    y, y_q = exponential_case(n_customers=2, n_origins=4, steps=48)
    grid = make_grid(4, 48)
    segments = {"paridad": (grid.day % 2, ["par", "impar"])}
    tables = evaluate_quantiles(y, y_q, np.ones(y.shape, bool), grid, np.ones(2), segments=segments)
    assert tables["cuantiles_por_segmento"].index.names == ["segmento", "valor", "cuantil"]
    assert tables["intervalos_por_segmento"].index.names == ["segmento", "valor", "intervalo"]
    assert tables["cuantiles_por_segmento"].xs("media", level="cuantil")["horas"].sum() == y.size
    save_tables(tables, tmp_path, "prueba")  # la fila «media» y sus NaN se guardan en parquet


# ── CQR ───────────────────────────────────────────────────────────────


def test_conformal_quantile_levels():
    scores = np.arange(1, 10, dtype=float)  # n = 9
    assert cqr.conformal_quantile(scores, alpha=0.2) == 8.0  # ⌈10·0,8⌉/9 = 8/9 -> 8º valor
    assert cqr.conformal_quantile(scores, alpha=0.01) == 9.0  # el nivel pasa de 1: el máximo
    with pytest.raises(ValueError):
        cqr.conformal_quantile([np.nan], 0.1)


def test_cqr_fixes_undercoverage_on_held_out_origins():
    n_customers, n_origins, steps = 3, 120, 336
    rng = np.random.default_rng(1)
    y = rng.exponential(1.0, (n_customers, n_origins, steps))
    _, narrow = exponential_case(n_customers, n_origins, steps, shrink=0.3)
    grid, scale = make_grid(n_origins, steps), np.ones(n_customers)
    day = grid.day
    mask = np.ones(y.shape, bool)

    cal = slice(0, 60)
    corrections = cqr.calibrate(y[:, cal], narrow[:, :, cal], mask[:, cal], day[cal], scale, QUANTILES, INTERVALS)
    assert corrections.shape == (len(INTERVALS), 14) and np.isfinite(corrections).all()
    fixed = cqr.apply(narrow, day, scale, corrections, QUANTILES, INTERVALS)

    held_out = mask.copy()
    held_out[:, cal] = False
    before = evaluate_quantiles(y, narrow, held_out, grid, scale)["intervalos"]["error_cobertura"]
    after = evaluate_quantiles(y, fixed, held_out, grid, scale)["intervalos"]["error_cobertura"]
    assert (before < -5).all()
    assert after.abs().max() < 2.5
    assert (np.diff(fixed, axis=0) >= 0).all()  # sin cruces
    assert fixed.min() >= 0


def test_cqr_leaves_out_of_horizon_untouched():
    y_q = np.sort(np.random.default_rng(0).random((len(QUANTILES), 1, 2, 4)).astype("float32"), axis=0)
    day = np.array([[1, 1, 0, 0], [2, 2, 0, 0]], dtype="int8")
    corrections = np.full((len(INTERVALS), 14), 0.5)
    out = cqr.apply(y_q, day, np.ones(1), corrections, QUANTILES, INTERVALS)
    np.testing.assert_array_equal(out[:, :, :, 2:], y_q[:, :, :, 2:])
    assert (out[0, :, :, :2] <= y_q[0, :, :, :2]).all() and (out[-1, :, :, :2] >= y_q[-1, :, :, :2]).all()


# ── Media a partir de los cuantiles ───────────────────────────────────


@pytest.mark.parametrize("right_tail", ["exponencial", "simple"])
@pytest.mark.parametrize("name,dist", [("gamma 4", "gamma:4"), ("gamma 1,5", "gamma:1.5"), ("gamma 0,8", "gamma:0.8"),
                                       ("lognormal 0,8", "lognorm:0.8"), ("lognormal 1,2", "lognorm:1.2")])
def test_mean_from_quantiles_is_close_to_the_true_mean(name, dist, right_tail):
    scipy_stats = pytest.importorskip("scipy.stats")
    family, parameter = dist.split(":")
    distribution = getattr(scipy_stats, family)(float(parameter))
    y_q = np.array([distribution.ppf(t) for t in QUANTILES], dtype="float32")[:, None]
    estimate = mean_from_quantiles(y_q, QUANTILES, right_tail)
    assert estimate[0] == pytest.approx(distribution.mean(), rel=0.06)


def test_mean_from_quantiles_is_above_the_median_for_skewed_data_and_scales_linearly():
    y_q = np.array([[0.2], [0.3], [0.5], [0.8], [1.2], [2.0], [2.6]], dtype="float32")  # asimétrica a la derecha
    mean = mean_from_quantiles(y_q, QUANTILES)
    assert mean[0] > y_q[3, 0]
    np.testing.assert_allclose(mean_from_quantiles(3 * y_q, QUANTILES), 3 * mean, rtol=1e-5)


def test_mean_from_quantiles_keeps_shape_and_nan_and_validates():
    y_q = np.sort(np.random.default_rng(0).random((len(QUANTILES), 2, 3, 4)).astype("float32"), axis=0)
    y_q[:, 0, 0, 0] = np.nan
    mean = mean_from_quantiles(y_q, QUANTILES)
    assert mean.shape == (2, 3, 4) and np.isnan(mean[0, 0, 0]) and np.isfinite(mean[1]).all()
    with pytest.raises(ValueError, match="cola derecha|Cola derecha"):
        mean_from_quantiles(y_q, QUANTILES, "otra")
    with pytest.raises(ValueError):
        mean_from_quantiles(y_q[:2], QUANTILES[:2])
