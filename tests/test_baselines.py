import numpy as np
import pandas as pd
import pytest

from src.evaluation.panel import Panel, build_panel
from src.evaluation.quantile_metrics import QUANTILES, evaluate_quantiles
from src.evaluation.runner import prepare
from src.evaluation.splits import TEST, Fold, forecast_grid, gather
from src.features.calendar import hour_calendar
from src.models.baselines import (BASELINES, climatology, hourly_threshold, persistence, quantile_threshold,
                                  recent_days, recent_quantiles)
from tests.conftest import hours_between

FOLD = Fold("prueba", pd.Timestamp("2011-01-01"), pd.Timestamp("2011-12-31"),
            pd.Timestamp("2012-01-01"), pd.Timestamp("2012-06-30"))
STAMPS = hours_between(pd.Timestamp("2011-01-01"), pd.Timestamp("2012-06-30"))


def calendar_demand(stamps):
    """Consumo que solo depende de la estación, el tipo de día y la hora local."""
    hours = hour_calendar(stamps)
    return (1 + hours["hora_local"].to_numpy() / 10 + 0.5 * ~hours["laborable"].to_numpy()
            + 0.2 * hours["estacion"].cat.codes.to_numpy())


def make_panel(demand_by_customer):
    frames = [pd.DataFrame({"customer": customer, "timestamp_utc": STAMPS, "demand_kwh": demand})
              for customer, demand in demand_by_customer.items()]
    return build_panel(pd.concat(frames, ignore_index=True), ["demand_kwh"])


@pytest.fixture(scope="module")
def grid():
    return forecast_grid(FOLD)


@pytest.fixture(scope="module")
def index_panel():
    """El consumo de cada hora es su posición en el panel: así se ve qué hora copia cada referencia."""
    position = np.arange(len(STAMPS), dtype="float64")
    return make_panel({1: position, 2: position + 0.5})


@pytest.fixture(scope="module")
def calendar_panel():
    demand = calendar_demand(STAMPS)
    return make_panel({1: demand, 2: 2 * demand})


def expected_source(index_panel, grid, period):
    steps = grid.steps
    origin = index_panel.positions(grid.origins)[:, None]
    return np.where(grid.in_horizon, origin + steps - period * np.ceil(steps / period), np.nan)


@pytest.mark.parametrize("period", [24, 168])
def test_persistence_copies_the_same_hour_of_the_last_period(index_panel, grid, period):
    forecast = persistence(index_panel, grid, period)
    np.testing.assert_array_equal(forecast[0], expected_source(index_panel, grid, period))
    np.testing.assert_array_equal(forecast[1], expected_source(index_panel, grid, period) + 0.5)


@pytest.mark.parametrize("statistic", ["mean", "median"])
def test_recent_days_summarize_the_same_hour_of_the_last_7_days(index_panel, grid, statistic):
    # Con el consumo igual a la posición, la misma hora de los 7 días es p, p − 24, ..., p − 144
    forecast = recent_days(index_panel, grid, 7, statistic)
    np.testing.assert_array_equal(forecast[0], expected_source(index_panel, grid, 24) - 72)


def test_climatology_recovers_a_calendar_pattern(calendar_panel, grid):
    forecast = climatology(calendar_panel, grid)
    target = pd.DatetimeIndex(grid.target_utc[grid.in_horizon]).tz_localize("UTC")
    np.testing.assert_allclose(forecast[0][grid.in_horizon], calendar_demand(target))
    np.testing.assert_allclose(forecast[1][grid.in_horizon], 2 * calendar_demand(target))
    assert np.isnan(forecast[:, ~grid.in_horizon]).all()


def hide(panel, hidden):
    """Copia del panel con NaN en las horas marcadas por hidden (vector sobre el eje de tiempo)."""
    values = panel["demand_kwh"].copy()
    values[:, hidden] = np.nan
    return Panel(panel.customers, panel.timestamps, panel.present, {"demand_kwh": values})


@pytest.mark.parametrize("name", [name for name in BASELINES if name != "climatologia"])
def test_no_baseline_reads_hours_after_the_origin(grid, name):
    noisy = make_panel({1: np.random.default_rng(1).gamma(2.0, 0.4, len(STAMPS))})
    forecast = BASELINES[name](noisy, grid)
    origins = noisy.positions(grid.origins)
    for row in [0, len(origins) // 2, len(origins) - 1]:
        without_future = hide(noisy, np.arange(len(STAMPS)) > origins[row])
        np.testing.assert_array_equal(BASELINES[name](without_future, grid)[:, row], forecast[:, row])
        assert not np.isnan(forecast[:, row][:, grid.in_horizon[row]]).any()


def test_climatology_only_reads_the_fit_period(calendar_panel, grid):
    outside_fit = ~FOLD.fit_hours(calendar_panel.timestamps)
    np.testing.assert_array_equal(climatology(hide(calendar_panel, outside_fit), grid),
                                  climatology(calendar_panel, grid))


def test_baselines_return_one_matrix_per_grid(index_panel, grid):
    for name, forecast in BASELINES.items():
        assert forecast(index_panel, grid).shape == (2,) + grid.day.shape, name


def test_hourly_threshold_takes_household_medians_of_the_mean_of_7_days():
    index = pd.MultiIndex.from_product([["media_7_dias", "mediana_7_dias"], [1, 2]], names=["modelo", "dia"])
    tables = {
        "por_dia": pd.DataFrame({"mase_mediana": [0.8, 0.9, 0.7, 0.75], "sesgo_mediana": [0.1, -0.2, -11.0, -12.0],
                                 "sesgo_total": [9.0, 9.0, 9.0, 9.0]}, index=index),
        "energia_diaria": pd.DataFrame({"error_energia_mediana": [18.0, 22.0, 19.0, 24.0]}, index=index),
    }
    table = hourly_threshold(tables)
    assert list(table.index) == [1, 2] and table.index.name == "dia"
    assert list(table["mase"]) == [0.8, 0.9] and list(table["sesgo"]) == [0.1, -0.2]
    assert list(table["error_energia"]) == [18.0, 22.0] and list(table["mase_mediana_7_dias"]) == [0.7, 0.75]


# ── Referencia de cuantiles ───────────────────────────────────────────


def test_recent_quantiles_of_the_same_hour_of_the_last_28_days(index_panel, grid):
    # Con el consumo igual a la posición, la misma hora de los 28 días es s, s − 24, ..., s − 648, con s la
    # hora del último día observado. Con interpolación lineal, el cuantil τ es s − 648·(1 − τ): la mediana, s − 324
    y_q = recent_quantiles(index_panel, grid)
    source = expected_source(index_panel, grid, 24)
    assert y_q.shape == (len(QUANTILES), 2) + grid.day.shape and y_q.dtype == np.float32
    for k, tau in enumerate(QUANTILES):
        np.testing.assert_allclose(y_q[k, 0], source - 648 * (1 - tau), rtol=1e-6)
        np.testing.assert_allclose(y_q[k, 1], source - 648 * (1 - tau) + 0.5, rtol=1e-6)


def test_recent_quantiles_do_not_read_hours_after_the_origin(grid):
    noisy = make_panel({1: np.random.default_rng(2).gamma(2.0, 0.4, len(STAMPS))})
    y_q = recent_quantiles(noisy, grid)
    origins = noisy.positions(grid.origins)
    for row in [0, len(origins) // 2, len(origins) - 1]:
        without_future = hide(noisy, np.arange(len(STAMPS)) > origins[row])
        np.testing.assert_array_equal(recent_quantiles(without_future, grid)[:, :, row], y_q[:, :, row])
        assert not np.isnan(y_q[:, :, row][:, :, grid.in_horizon[row]]).any()


def test_recent_quantiles_are_sorted_and_evaluable(grid):
    noisy = make_panel({1: np.random.default_rng(3).gamma(2.0, 0.4, len(STAMPS)),
                        2: np.random.default_rng(4).exponential(1.0, len(STAMPS))})
    y_q = recent_quantiles(noisy, grid, chunk=1)  # un hogar por bloque: los bloques se juntan bien
    np.testing.assert_array_equal(y_q, recent_quantiles(noisy, grid))
    assert np.isnan(y_q[:, :, ~grid.in_horizon]).all()
    assert (np.diff(y_q[:, :, grid.in_horizon], axis=0) >= 0).all()
    mask = np.broadcast_to(grid.in_horizon, (2,) + grid.day.shape)
    tables = evaluate_quantiles(gather(noisy, "demand_kwh", grid), y_q, mask, grid, np.ones(2))
    # Con n = 28 valores independientes, el intervalo entre los cuantiles interpolados τ1 y τ2 cubre de
    # media (τ2 − τ1)·(n − 1)/(n + 1): el del 80 %, un 74,5 %, aunque el consumo no cambie con el tiempo
    coverage = tables["intervalos"]["cobertura_total"]
    for label, nominal in (("90%", 90), ("80%", 80), ("50%", 50)):
        assert coverage[label] == pytest.approx(nominal * 27 / 29, abs=2.0), label


def test_recent_quantiles_need_28_days_of_history():
    short = Fold("corto", pd.Timestamp("2011-01-01"), pd.Timestamp("2011-01-15"),
                 pd.Timestamp("2011-01-20"), pd.Timestamp("2011-03-31"))
    with pytest.raises(ValueError, match="horas de historia"):
        recent_quantiles(make_panel({1: np.ones(len(STAMPS))}), forecast_grid(short))


def test_quantile_threshold_takes_the_mean_pinball_by_day_and_the_80_coverage():
    by_day = pd.MultiIndex.from_product([[1, 2], ["q0.1", "q0.9", "media"]], names=["dia", "cuantil"])
    tables = {
        "cuantiles_por_dia": pd.DataFrame({"pinball_mediana": [0.1, 0.3, 0.2, 0.2, 0.4, 0.25]}, index=by_day),
        "intervalos": pd.DataFrame({"cobertura_total": [88.0, 76.5]},
                                   index=pd.Index(["90%", "80%"], name="intervalo")),
    }
    threshold = quantile_threshold(tables)
    pinball = threshold["cuantiles_pinball"]
    assert list(pinball.index) == [1, 2] and pinball.index.name == "dia"
    assert list(pinball["pinball"]) == [0.2, 0.25]
    coverage = threshold["cuantiles_cobertura"].loc["80%"]
    assert (coverage["minima"], coverage["maxima"], coverage["referencia"]) == (75.0, 85.0, 76.5)


def test_test_fold_needs_explicit_permission():
    with pytest.raises(PermissionError):
        prepare(TEST)
