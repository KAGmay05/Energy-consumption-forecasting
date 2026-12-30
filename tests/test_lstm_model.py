"""Pruebas del LSTM con datos sintéticos: ventanas, ausencia de fugas, reanudación y pronóstico."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.evaluation.panel import Panel  # noqa: E402
from src.evaluation.splits import MAX_STEPS, Fold, forecast_grid, gather  # noqa: E402
from src.features.weather import weather_features  # noqa: E402
from src.models import lstm_model as lstm  # noqa: E402
from src.models.baselines import persistence, recent_days  # noqa: E402
from src.models.lightgbm_model import fit_period_fold, split_origins, subgrid  # noqa: E402
from tests.conftest import GAP_DAY  # noqa: E402

FOLD = Fold("prueba", pd.Timestamp("2011-06-01"), pd.Timestamp("2012-04-30"),
            pd.Timestamp("2012-05-01"), pd.Timestamp("2012-06-30"))
CONFIG = lstm.Config(hidden_size=8, customer_dim=2, batch_size=64, max_epochs=2, early_stopping_days=20)
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def panel(validation_panel):
    cl = np.where(np.isnan(validation_panel["demand_kwh"]), np.nan, 0.1)
    return dataclasses.replace(validation_panel, values={**validation_panel.values, "cl_kwh": cl})


@pytest.fixture(scope="module")
def weather(panel):
    """Temperatura con ciclo anual y diario. Empieza una semana antes para tener la media de 168 horas."""
    stamps = pd.date_range(panel.timestamps[0] - pd.Timedelta(days=8), panel.timestamps[-1], freq="h")
    hours = np.arange(len(stamps))
    temperature = 18 - 9 * np.cos(2 * np.pi * (hours / 24 - 45) / 365) + 5 * np.sin(2 * np.pi * hours / 24)
    return weather_features(pd.Series(temperature, index=stamps))


def with_demand(panel, demand):
    return Panel(panel.customers, panel.timestamps, panel.present, {**panel.values, "demand_kwh": demand})


def untrained(panel):
    torch.manual_seed(0)
    return lstm.LSTMForecaster(len(panel.customers), CONFIG)


def perturbed(panel):
    """Un modelo cuya salida ya depende de todas las entradas."""
    model = untrained(panel)
    torch.nn.init.normal_(model.output.weight)
    return model


def test_untrained_model_is_the_seven_day_mean(panel, weather):
    grid = forecast_grid(FOLD)
    forecast = lstm.predict(untrained(panel), panel, grid, weather, CONFIG)
    np.testing.assert_allclose(forecast, recent_days(panel, grid, 7), rtol=1e-4)
    assert (np.isnan(forecast) == ~grid.in_horizon[None]).all()


def test_decoder_inputs_match_the_forecast_grid_and_baselines(panel, weather):
    grid = forecast_grid(FOLD)
    windows = lstm.make_windows(panel, grid, complete_horizon=False)
    data = lstm.WindowData(panel, FOLD, weather, CONFIG, CPU)
    rows = np.flatnonzero(windows.customer == 0)
    inputs = data.inputs(windows, rows)
    decoder = dict(zip(lstm.DECODER_FEATURES, np.moveaxis(inputs["decoder"].numpy(), -1, 0)))
    use, scale = grid.in_horizon, windows.scale[rows][:, None]
    angle = 2 * np.pi * grid.hora_local / 24
    np.testing.assert_allclose(decoder["hora_local_sen"][use], np.sin(angle)[use], atol=1e-6)
    np.testing.assert_allclose(decoder["hora_local_cos"][use], np.cos(angle)[use], atol=1e-6)
    for name, period in (("lag_dia_1", 24), ("lag_semana", 168)):
        expected = np.minimum(persistence(panel, grid, period)[0] / scale, CONFIG.input_clip)
        np.testing.assert_allclose(decoder[name][use], expected[use], rtol=1e-4)
    real, _ = data.targets(windows, rows)
    np.testing.assert_allclose((real.numpy() * scale)[use], gather(panel, "demand_kwh", grid)[0][use], rtol=1e-4)


def test_forecast_does_not_use_demand_after_the_origin(panel, weather):
    grid = forecast_grid(FOLD)
    origin = panel.positions(grid.origins)[10]
    demand = panel["demand_kwh"].copy()
    demand[:, origin + 1:] += 100.0
    model = perturbed(panel)
    before = lstm.predict(model, panel, grid, weather, CONFIG)
    after = lstm.predict(model, with_demand(panel, demand), grid, weather, CONFIG)
    np.testing.assert_array_equal(before[:, :11], after[:, :11])
    assert not np.allclose(before[:, 11:], after[:, 11:], equal_nan=True)


def test_training_does_not_use_the_evaluated_year(panel, weather):
    fit = FOLD.fit_hours(panel.timestamps)
    demand = np.where(fit, panel["demand_kwh"], panel["demand_kwh"] + 100.0)
    config = dataclasses.replace(CONFIG, max_epochs=1)
    first, _ = lstm.train(panel, FOLD, weather, config, CPU)
    second, _ = lstm.train(with_demand(panel, demand), FOLD, weather, config, CPU)
    for a, b in zip(first.state_dict().values(), second.state_dict().values()):
        assert torch.equal(a, b)


def test_training_hours_end_before_the_early_stopping_origins(panel):
    grid = forecast_grid(fit_period_fold(FOLD))
    train_origins, valid_origins = split_origins(grid, CONFIG.early_stopping_days)
    windows = lstm.make_windows(panel, subgrid(grid, train_origins), complete_horizon=True)
    last_hour = windows.origin + windows.in_horizon.sum(axis=1)
    assert last_hour.max() <= panel.positions(grid.origins)[valid_origins[0]]


def test_windows_with_missing_hours_are_dropped(panel):
    grid = forecast_grid(fit_period_fold(FOLD))
    windows = lstm.make_windows(panel, grid, complete_horizon=True)
    dates = pd.DatetimeIndex(grid.fold.origin_dates())
    touching = (dates > GAP_DAY - pd.Timedelta(days=14)) & (dates <= GAP_DAY + pd.Timedelta(days=28))
    counts = np.bincount(windows.customer)
    assert counts[0] == len(dates) and counts[1] == len(dates) - touching.sum()
    assert windows.weight.mean() == pytest.approx(1.0)


def test_estimated_cl_hours_have_no_weight(panel, weather):
    grid = forecast_grid(fit_period_fold(FOLD))
    windows = lstm.make_windows(panel, grid, complete_horizon=True)
    data = lstm.WindowData(panel, FOLD, weather, CONFIG, CPU)
    rows = np.flatnonzero(windows.customer == 0)
    _, weight = data.targets(windows, rows)
    estimated = gather(panel, "cl_estimated", grid)[0]
    assert estimated.any()
    np.testing.assert_array_equal(weight.numpy() > 0, grid.in_horizon & ~estimated)


def test_interrupted_training_resumes_to_the_same_model(panel, weather, tmp_path):
    grid = forecast_grid(fit_period_fold(FOLD))
    train_origins, valid_origins = split_origins(grid, CONFIG.early_stopping_days)
    windows = lstm.make_windows(panel, subgrid(grid, train_origins), complete_horizon=True)
    valid = lstm.make_windows(panel, subgrid(grid, valid_origins), complete_horizon=True)
    data = lstm.WindowData(panel, FOLD, weather, CONFIG, CPU)

    class Interrupted(lstm.WindowData):
        """Se corta en la segunda época."""
        def __init__(self, source, batches):
            self.__dict__.update(source.__dict__)
            self.left = batches

        def targets(self, windows, rows):
            self.left -= 1
            if self.left < 0:
                raise KeyboardInterrupt
            return super().targets(windows, rows)

    batches = int(np.ceil(len(windows) / CONFIG.batch_size)) + 2
    path = tmp_path / "estado.pt"
    whole, history = lstm.fit(data, 2, windows, CONFIG, 2, valid)
    with pytest.raises(KeyboardInterrupt):
        lstm.fit(Interrupted(data, batches), 2, windows, CONFIG, 2, valid, path)
    assert path.is_file()
    resumed, resumed_history = lstm.fit(data, 2, windows, CONFIG, 2, valid, path)
    assert [row["epoca"] for row in history] == [1, 2] and resumed_history == history
    for a, b in zip(whole.state_dict().values(), resumed.state_dict().values()):
        assert torch.equal(a, b)
    # Un estado de otra configuración no se reutiliza
    other = dataclasses.replace(CONFIG, learning_rate=0.01)
    _, fresh = lstm.fit(data, 2, windows, other, 1, valid, path)
    assert len(fresh) == 1 and fresh != history[:1]


def test_the_model_learns_a_pattern_the_seven_day_mean_misses(panel, weather, tmp_path):
    """Con el doble de consumo los fines de semana, el modelo entrenado mejora a la media de 7 días."""
    data_hours = lstm.hour_features(panel.timestamps, weather)
    weekend = data_hours[:, [lstm.HOUR_FEATURES.index(f"dia_semana_{d}") for d in (5, 6)]].any(axis=1)
    demand = np.where(np.isnan(panel["demand_kwh"]), np.nan, np.where(weekend, 2.0, 1.0))
    changed = with_demand(panel, demand)
    config = dataclasses.replace(CONFIG, hidden_size=16, max_epochs=6, batch_size=16, learning_rate=0.01, dropout=0.0)
    model, history = lstm.train(changed, FOLD, weather, config, CPU)
    grid = forecast_grid(FOLD)
    real, forecast = gather(changed, "demand_kwh", grid), lstm.predict(model, changed, grid, weather, config)
    error, reference = np.nanmean(abs(forecast - real)), np.nanmean(abs(recent_days(changed, grid, 7) - real))
    assert error < 0.5 * reference
    assert set(history["fase"]) == {"parada", "final"}

    lstm.save_model(tmp_path / "modelo.pt", model, config, changed.customers)
    loaded, loaded_config = lstm.load_model(tmp_path / "modelo.pt", CPU)
    assert loaded_config == config
    np.testing.assert_array_equal(lstm.predict(loaded, changed, grid, weather, config), forecast)


def test_last_origin_may_end_one_hour_after_the_panel(panel, weather):
    grid = forecast_grid(FOLD)
    assert panel.positions(grid.origins)[-1] + MAX_STEPS == len(panel.timestamps)
    forecast = lstm.predict(perturbed(panel), panel, grid, weather, CONFIG)
    assert np.isfinite(forecast[:, -1, :-1]).all() and np.isnan(forecast[:, -1, -1]).all()
