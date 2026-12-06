import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from src.evaluation.panel import build_panel
from src.evaluation.splits import Fold, forecast_grid
from src.features.calendar import hour_calendar, local_date
from src.features.weather import weather_features
from src.models.lightgbm_model import (Config, build_features, fit_period_fold, predict, subgrid, train,
                                       training_data)
from tests.conftest import hours_between

FOLD = Fold("prueba", pd.Timestamp("2011-01-01"), pd.Timestamp("2011-04-30"),
            pd.Timestamp("2011-05-01"), pd.Timestamp("2011-06-15"))
STAMPS = hours_between(pd.Timestamp("2011-01-01"), pd.Timestamp("2011-06-15"))
# Los paneles sintéticos no tienen CL: los tests fijan las opciones que prueban.
SMALL = Config(num_boost_round=60, origin_stride=3, row_fraction=0.5, use_cl_history=False, weight_power=0.0,
               use_season=True, use_temperature_history=False, use_customer=False,
               use_climate_sensitivity=False, early_stopping_days=None,
               params={"objective": "regression", "learning_rate": 0.1, "num_leaves": 15,
                       "min_data_in_leaf": 20, "verbosity": -1})


@pytest.fixture(scope="module")
def weather():
    hours = hour_calendar(STAMPS)
    temperature = 20 + 6 * np.sin(2 * np.pi * hours["hora_local"].to_numpy() / 24)
    return weather_features(pd.Series(temperature, index=STAMPS))


@pytest.fixture(scope="module")
def panel():
    """Consumo con perfil diario y fin de semana, distinto nivel por hogar y algo de ruido."""
    hours = hour_calendar(STAMPS)
    profile = 1 + np.sin(2 * np.pi * hours["hora_local"].to_numpy() / 24) ** 2 + 0.5 * (hours["dia_semana"] >= 5)
    rng = np.random.default_rng(1)
    frames = [pd.DataFrame({"customer": c, "timestamp_utc": STAMPS,
                            "demand_kwh": level * profile * rng.gamma(20, 1 / 20, len(STAMPS))})
              for c, level in ((1, 0.5), (2, 2.0))]
    return build_panel(pd.concat(frames, ignore_index=True), ["demand_kwh"])


def test_weather_features(weather):
    assert (weather["grados_frio"] >= 0).all() and (weather["grados_calor"] >= 0).all()
    assert np.allclose(weather["grados_calor"] - weather["grados_frio"],
                       np.clip(weather["temp"] - 23, 0, None) - np.clip(17 - weather["temp"], 0, None))
    assert (weather["temp_max_dia"] >= weather["temp"]).all()


def test_features_do_not_read_after_origin(panel, weather):
    """Cambiar el consumo después del origen no cambia ninguna variable."""
    grid = subgrid(forecast_grid(FOLD), np.array([5]))
    X, scale = build_features(panel, grid, weather, SMALL)

    origin = panel.positions(grid.origins)[0]
    altered = {**panel.values, "demand_kwh": panel["demand_kwh"].copy()}
    altered["demand_kwh"][:, origin + 1:] *= 10
    X2, scale2 = build_features(type(panel)(panel.customers, panel.timestamps, panel.present, altered),
                                grid, weather, SMALL)
    assert np.array_equal(X, X2, equal_nan=True)
    assert np.array_equal(scale, scale2)


def test_features_are_normalized(panel, weather):
    """Los dos hogares tienen el mismo perfil con distinto nivel: tras dividir por la escala, sus retardos se parecen."""
    grid = subgrid(forecast_grid(FOLD), np.arange(3))
    X, scale = build_features(panel, grid, weather, SMALL)
    assert scale[1].mean() / scale[0].mean() == pytest.approx(4, rel=0.05)
    media = X[..., SMALL.features.index("media_7_dias")][:, grid.in_horizon]
    assert np.nanmean(media[0]) == pytest.approx(np.nanmean(media[1]), rel=0.05)


def test_training_stays_in_fit_period(panel, weather):
    grid = forecast_grid(fit_period_fold(FOLD))
    assert grid.target_utc[grid.in_horizon].max() <= np.datetime64("2011-05-01T00:00")
    X, y, w = training_data(panel, FOLD, weather, SMALL)
    assert X.shape == (len(y), len(SMALL.features))
    assert np.isfinite(y).all() and (w == 1).all()


@pytest.mark.parametrize("by_customer", [False, True])
def test_training_weights(panel, weather, by_customer):
    """Los pesos son positivos, de media 1, y con potencia 2 y sin relativizar el hogar 2, que consume
    4 veces más, pesa unas 16 veces más."""
    import dataclasses

    config = dataclasses.replace(SMALL, weight_power=2.0, weight_by_customer=by_customer)
    X, y, w = training_data(panel, FOLD, weather, config)
    assert len(w) == len(y) and (w > 0).all() and w.mean() == pytest.approx(1, rel=1e-4)
    big = w > np.median(w)
    ratio = w[big].mean() / w[~big].mean()
    if by_customer:
        assert ratio < 2
    else:
        assert ratio > 8


def test_train_and_predict(panel, weather):
    model = train(panel, FOLD, weather, SMALL)
    grid = forecast_grid(FOLD)
    forecast = predict(model, panel, grid, weather, SMALL)
    assert forecast.shape == (2, len(grid.origins), grid.in_horizon.shape[1])
    assert np.isnan(forecast[:, ~grid.in_horizon]).all()
    assert np.isfinite(forecast[:, grid.in_horizon]).all()

    # El perfil es aprendible: el pronóstico explica la mayor parte de la varianza.
    actual = panel["demand_kwh"][:, panel.positions(grid.target_utc[grid.in_horizon])]
    error = forecast[:, grid.in_horizon] - actual
    assert np.mean(error ** 2) < 0.3 * np.var(actual)


def test_anchor_target_without_season(panel, weather):
    """Con objetivo ancla y sin estación, entrena y predice; con cero árboles devuelve la media de 7 días."""
    import dataclasses

    from src.models.baselines import recent_days

    config = dataclasses.replace(SMALL, target="ancla", use_season=False, use_temperature_history=True,
                                 num_boost_round=1, params={**SMALL.params, "learning_rate": 1e-9})
    assert "estacion" not in config.features and "dif_temp" in config.features
    model = train(panel, FOLD, weather, config)
    grid = forecast_grid(FOLD)
    forecast = predict(model, panel, grid, weather, config)
    # Con una tasa de aprendizaje casi nula el modelo solo aporta la media del objetivo de entrenamiento.
    offset = forecast[:, grid.in_horizon] - recent_days(panel, grid)[:, grid.in_horizon]
    _, scale = build_features(panel, grid, weather, config)
    ratio = offset / np.repeat(scale, grid.in_horizon.sum(axis=1), axis=1)
    assert np.allclose(ratio, ratio.flat[0], atol=1e-4)


def test_invalid_config():
    with pytest.raises(ValueError):
        Config(target="otro")
    with pytest.raises(ValueError):
        Config(weight_power=-1)
    with pytest.raises(ValueError):
        Config(target="ancla", log_target=True)
    with pytest.raises(ValueError):
        Config(sensitivity_method="otro")
    with pytest.raises(ValueError):
        Config(target_column="otra")
    with pytest.raises(ValueError):
        Config(target_column="gc_kwh", target="ancla")


def test_cl_history_features(weather):
    """Con use_cl_history, las variables del CL copian el CL de la misma hora del último día."""
    import dataclasses

    hours = hour_calendar(STAMPS)
    cl = np.where(hours["hora_local"].to_numpy() < 3, 2.0, 0.0)
    frame = pd.DataFrame({"customer": 1, "timestamp_utc": STAMPS, "demand_kwh": 1.0 + cl, "cl_kwh": cl})
    panel = build_panel(frame, ["demand_kwh", "cl_kwh"])
    config = dataclasses.replace(SMALL, use_cl_history=True)
    grid = subgrid(forecast_grid(FOLD), np.arange(2))
    X, scale = build_features(panel, grid, weather, config)
    night = (grid.hora_local < 3) & grid.in_horizon
    for name in ("cl_lag_dia_1", "cl_media_7_dias"):
        values = X[0][..., config.features.index(name)] * scale[0][:, None]
        assert np.allclose(values[night], 2.0) and np.allclose(values[~night & grid.in_horizon], 0.0)


def test_climate_sensitivity(weather):
    """Un hogar que consume el doble los días de 28 °C o más tiene sens_calor cercana a 1; otro, cercana a 0."""
    from src.features.climate_response import climate_sensitivity

    stamps = hours_between(pd.Timestamp("2011-01-01"), pd.Timestamp("2011-06-15"))
    days = local_date(stamps)
    day_temp = pd.Series(np.random.default_rng(3).uniform(5, 35, len(pd.unique(days))), index=pd.unique(days))
    temperature = pd.Series(day_temp.reindex(days).to_numpy(), index=stamps)
    climate = weather_features(temperature)
    hot_day = np.asarray(climate["temp_max_dia"] >= 28)
    frame = pd.concat([pd.DataFrame({"customer": 1, "timestamp_utc": stamps, "demand_kwh": 1.0 + hot_day}),
                       pd.DataFrame({"customer": 2, "timestamp_utc": stamps, "demand_kwh": 1.0})])
    panel = build_panel(frame, ["demand_kwh"])
    sens = climate_sensitivity(panel, FOLD, climate)
    assert sens["sens_calor"][0] == pytest.approx(1.0, abs=1e-6)
    assert sens["sens_calor"][1] == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(sens["sens_frio"], 0.0)


def test_split_origins_do_not_overlap():
    from src.models.lightgbm_model import split_origins

    grid = forecast_grid(fit_period_fold(FOLD))
    train_idx, valid_idx = split_origins(grid, 20)
    last_train_target = grid.target_utc[train_idx][grid.in_horizon[train_idx]].max()
    first_valid_target = grid.target_utc[valid_idx][grid.in_horizon[valid_idx]].min()
    assert last_train_target < first_valid_target
    assert len(valid_idx) == 20


def test_early_stopping(panel, weather):
    import dataclasses

    config = dataclasses.replace(SMALL, early_stopping_days=20, early_stopping_rounds=5, num_boost_round=400,
                                 refit=False)
    stopped = train(panel, FOLD, weather, config)
    assert stopped.best_iteration < 400
    refitted = train(panel, FOLD, weather, dataclasses.replace(config, refit=True))
    assert refitted.current_iteration() == stopped.best_iteration


def test_log_target(panel, weather):
    """Con log_target el pronóstico sigue en kWh: positivo y del orden del consumo."""
    import dataclasses

    config = dataclasses.replace(SMALL, log_target=True)
    model = train(panel, FOLD, weather, config)
    grid = forecast_grid(FOLD)
    forecast = predict(model, panel, grid, weather, config)[:, grid.in_horizon]
    actual = panel["demand_kwh"][:, panel.positions(grid.target_utc[grid.in_horizon])]
    assert (forecast > 0).all()
    assert forecast.mean() == pytest.approx(actual.mean(), rel=0.15)


def test_save_and_load_forecast(panel, tmp_path):
    from src.models.lightgbm_model import load_forecast, save_forecast

    grid = subgrid(forecast_grid(FOLD), np.arange(3))
    forecast = np.random.default_rng(0).random((2, 3, grid.in_horizon.shape[1]))
    forecast[:, ~grid.in_horizon] = np.nan
    save_forecast(tmp_path / "f.npz", forecast, panel, grid)
    data = load_forecast(tmp_path / "f.npz")
    assert np.allclose(data["forecast"], forecast, equal_nan=True)
    assert np.array_equal(data["customers"], panel.customers)
    assert np.array_equal(data["target_utc"], grid.target_utc)
    assert np.array_equal(data["day"], grid.day)
    assert (data["origins"] == grid.origins.tz_convert(None).to_numpy()).all()


def test_shrink_pulls_uncertain_estimates_to_median():
    from src.features.climate_response import shrink

    estimates = np.array([0.1, 0.2, 0.3, 2.0])
    errors = np.array([0.01, 0.01, 0.01, 10.0])
    shrunk = shrink(estimates, errors)
    assert shrunk[:3] == pytest.approx(estimates[:3], abs=0.01)
    assert abs(shrunk[3] - np.median(estimates)) < 0.05


def test_climate_slopes_recover_heat_response():
    """Un hogar que sube un 5 % por grado por encima de 25 °C tiene pend_calor cercana a 0,05; otro, cercana a 0."""
    from src.features.climate_response import climate_slopes

    stamps = hours_between(pd.Timestamp("2011-01-01"), pd.Timestamp("2011-06-15"))
    days = local_date(stamps)
    unique_days = pd.unique(days)
    day_max = pd.Series(np.random.default_rng(4).uniform(15, 40, len(unique_days)), index=unique_days)
    temperature = pd.Series(day_max.reindex(days).to_numpy(), index=stamps)
    climate = weather_features(temperature)
    heat = np.clip(climate["temp_max_dia"].to_numpy() - 25, 0, None)
    frames = [pd.DataFrame({"customer": c, "timestamp_utc": stamps, "demand_kwh": 1.0 + slope * heat})
              for c, slope in ((1, 0.05), (2, 0.0), (3, 0.02))]
    panel = build_panel(pd.concat(frames), ["demand_kwh"])
    slopes = climate_slopes(panel, FOLD, climate)
    # Pendiente sobre el consumo dividido por su media: la del hogar 1 queda algo por debajo de 0,05.
    assert slopes["pend_calor"][0] > 2 * slopes["pend_calor"][2] > 0
    assert slopes["pend_calor"][1] == pytest.approx(0.0, abs=0.005)
    assert np.allclose(slopes["pend_frio"], 0.0, atol=0.005)


def test_humidity_features():
    """La humedad entra con su media del día local y solo si se pide en Config."""
    import dataclasses

    hours = hour_calendar(STAMPS)
    temperature = pd.Series(20.0, index=STAMPS)
    humidity = pd.Series(np.where(hours["hora_local"].to_numpy() < 12, 40.0, 80.0), index=STAMPS)
    weather = weather_features(temperature, humidity)
    assert np.allclose(weather["humedad_media_dia"].iloc[24 * 10: 24 * 20], 60.0)
    assert "humedad" not in SMALL.features
    config = dataclasses.replace(SMALL, use_humidity=True)
    assert {"humedad", "humedad_media_dia"} <= set(config.features)


def test_target_column_trains_on_one_part(weather):
    """Con target_column, el objetivo es esa columna dividida por la escala del consumo total."""
    import dataclasses

    hours = hour_calendar(STAMPS)
    cl = np.where(hours["hora_local"].to_numpy() < 3, 2.0, 0.0)
    frame = pd.DataFrame({"customer": 1, "timestamp_utc": STAMPS, "demand_kwh": 1.0 + cl, "gc_kwh": 1.0,
                          "cl_kwh": cl})
    panel = build_panel(frame, ["demand_kwh", "gc_kwh", "cl_kwh"])
    parts = {}
    for column in ("demand_kwh", "gc_kwh", "cl_kwh"):
        config = dataclasses.replace(SMALL, target_column=column, row_fraction=1.0)
        parts[column] = training_data(panel, FOLD, weather, config)[1]
    assert np.allclose(parts["gc_kwh"] + parts["cl_kwh"], parts["demand_kwh"])
    assert parts["gc_kwh"].std() < 1e-6
