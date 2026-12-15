"""Pruebas del LightGBM cuantílico, su calibración con CQR y los residuos para el Monte Carlo."""
import dataclasses

import numpy as np
import pytest

pytest.importorskip("lightgbm")

from src.evaluation import cqr
from src.evaluation.comparar_cuantiles import load_forecast
from src.evaluation.metrics import mase_scale
from src.evaluation.quantile_metrics import INTERVALS, QUANTILES
from src.evaluation.splits import MAX_STEPS, forecast_grid, gather
from src.models.lightgbm_model import Config, fit_period_fold, history_features, predict, split_origins, train
from src.models.lightgbm_quantiles import (POINT, calibrate_in_place, calibration_set, origin_scale,
                                           predict_quantiles, quantile_params, save_residuals, train_quantiles)
from tests.test_lightgbm_model import FOLD, SMALL, panel, weather  # noqa: F401  (fixtures)

CONFIG = dataclasses.replace(SMALL, early_stopping_days=20, early_stopping_rounds=5, num_boost_round=150, refit=True)


@pytest.fixture(scope="module")
def full_panel(panel):  # noqa: F811
    """El panel sintético con la columna cl_estimated, que necesita la máscara de evaluación."""
    values = {**panel.values, "cl_estimated": np.zeros(panel.present.shape, dtype=bool)}
    return dataclasses.replace(panel, values=values)


@pytest.fixture(scope="module")
def models(full_panel, weather):  # noqa: F811
    return train_quantiles(full_panel, FOLD, weather, CONFIG)


def test_only_the_loss_changes():
    """Cada cuantil usa los parámetros de la v1, salvo la pérdida."""
    params = quantile_params(Config(), 0.1)
    assert params.pop("objective") == "quantile" and params.pop("alpha") == 0.1 and params.pop("seed") == 0
    assert params == {k: v for k, v in Config().params.items() if k != "objective"}


def test_invalid_config(full_panel, weather):  # noqa: F811
    for change in ({"target": "ancla"}, {"log_target": True}, {"early_stopping_days": None}):
        with pytest.raises(ValueError):
            train_quantiles(full_panel, FOLD, weather, dataclasses.replace(CONFIG, **change))


def test_models(models, full_panel, weather):  # noqa: F811
    """Los reentrenados conservan los árboles de la parada temprana, y el puntual es el de la v1 sin reentrenar."""
    stopped, refitted = models
    assert set(stopped) == {*QUANTILES, POINT} and set(refitted) == set(QUANTILES)
    for tau in QUANTILES:
        assert refitted[tau].current_iteration() == stopped[tau].best_iteration
    v1 = train(full_panel, FOLD, weather, dataclasses.replace(CONFIG, refit=False))
    grid = calibration_set(full_panel, FOLD, CONFIG)[0]
    np.testing.assert_allclose(predict(stopped[POINT], full_panel, grid, weather, CONFIG),
                               predict(v1, full_panel, grid, weather, CONFIG), rtol=1e-6)


def test_quantiles_are_sorted_and_cover(models, full_panel, weather):  # noqa: F811
    grid = forecast_grid(FOLD)
    y_q = predict_quantiles(models[1], full_panel, grid, weather, CONFIG)
    assert y_q.shape == (len(QUANTILES), 2, len(grid.origins), MAX_STEPS) and y_q.dtype == np.float32
    assert np.isnan(y_q[:, :, ~grid.in_horizon]).all()
    inside = y_q[:, :, grid.in_horizon]
    assert (inside >= 0).all() and (np.diff(inside, axis=0) >= 0).all()
    below = (gather(full_panel, "demand_kwh", grid)[:, grid.in_horizon] <= inside).mean(axis=(1, 2))
    np.testing.assert_allclose(below, QUANTILES, atol=0.12)


def test_calibration_origins_are_after_training(full_panel):
    """Ninguna hora de calibración se usa para entrenar ni cae en el año evaluado."""
    grid, y_true, mask = calibration_set(full_panel, FOLD, CONFIG)
    assert len(grid.origins) == 20 and y_true.shape == mask.shape == (2, 20, MAX_STEPS)
    full = forecast_grid(fit_period_fold(FOLD))
    train_origins, _ = split_origins(full, CONFIG.early_stopping_days)
    last_train = full.target_utc[train_origins][full.in_horizon[train_origins]].max()
    assert last_train < grid.target_utc[grid.in_horizon].min()
    assert grid.target_utc[grid.in_horizon].max() <= FOLD.origins()[0].tz_convert(None).to_datetime64()
    assert np.array_equal(mask, np.broadcast_to(grid.in_horizon, mask.shape))


def test_calibrate_in_place_equals_apply(full_panel):
    grid = forecast_grid(FOLD)
    rng = np.random.default_rng(0)
    y_q = np.sort(rng.random((len(QUANTILES), 2, *grid.day.shape)).astype("float32"), axis=0)
    y_q[:, :, ~grid.in_horizon] = np.nan
    corrections = rng.normal(0, 0.1, (len(INTERVALS), 14))
    scale = mase_scale(full_panel, FOLD)
    expected = cqr.apply(y_q, grid.day, scale, corrections, QUANTILES, INTERVALS)
    np.testing.assert_array_equal(calibrate_in_place(y_q, grid.day, scale, corrections, chunk=7), expected)


def test_residuals_file(models, full_panel, weather, tmp_path):  # noqa: F811
    """pronóstico + residuo devuelve el consumo real en las horas evaluadas."""
    grid, y_true, mask = calibration_set(full_panel, FOLD, CONFIG)
    forecast = predict(models[0][POINT], full_panel, grid, weather, CONFIG)
    mask = mask.copy()
    mask[0, 0, :5] = False
    scale = origin_scale(full_panel, grid)
    np.testing.assert_allclose(scale, history_features(full_panel, grid)[1])
    save_residuals(tmp_path / "r.npz", y_true, forecast, mask, scale, full_panel, grid)
    with np.load(tmp_path / "r.npz") as data:
        assert np.allclose((forecast + data["residuos"])[mask], y_true[mask], atol=1e-5)
        assert np.isnan(data["residuos"][~mask]).all()
        assert data["escala"].shape == (2, len(grid.origins)) and (data["escala"] > 0).all()
        assert np.array_equal(data["day"], grid.day) and np.array_equal(data["customers"], full_panel.customers)


def test_run_writes_the_contract(full_panel, weather, tmp_path, monkeypatch):  # noqa: F811
    """run guarda los dos archivos que lee comparar_cuantiles, el calibrado con sus correcciones."""
    from src.evaluation.metrics import energy_scale
    from src.evaluation.runner import EvaluationContext
    from src.evaluation.splits import evaluation_mask
    from src.models import lightgbm_quantiles as module

    grid = forecast_grid(FOLD)
    context = EvaluationContext(FOLD, full_panel, grid, gather(full_panel, "demand_kwh", grid),
                                evaluation_mask(full_panel, grid), mase_scale(full_panel, FOLD),
                                energy_scale(full_panel, FOLD), None)
    monkeypatch.setattr(module, "prepare", lambda fold, allow_test: context)
    monkeypatch.setattr(module, "load_weather_features", lambda: weather)
    results = module.run(FOLD, config=CONFIG, output_dir=tmp_path, quantile_dir=tmp_path / "grandes")

    raw_path, cqr_path = (tmp_path / "grandes" / f"cuantiles_{n}_{FOLD.name}.npz" for n in ("lightgbm", "lightgbm_cqr"))
    quantiles, raw = load_forecast(raw_path)
    _, calibrated = load_forecast(cqr_path)
    assert np.array_equal(quantiles, QUANTILES)
    corrections = np.load(cqr_path)["correcciones"]
    assert corrections.shape == (len(INTERVALS), 14) and "correcciones" not in np.load(raw_path)
    np.testing.assert_array_equal(
        calibrated, cqr.apply(raw, grid.day, context.scale, corrections, QUANTILES, INTERVALS))
    assert set(results) == {"lightgbm", "lightgbm_cqr"}
    assert (tmp_path / f"residuos_lightgbm_{FOLD.name}.npz").is_file()
    assert (tmp_path / f"lightgbm_cqr_{FOLD.name}_intervalos.parquet").is_file()
