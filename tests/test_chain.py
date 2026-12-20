import numpy as np
import pandas as pd
import pytest

from src.evaluation.splits import VALIDATION, forecast_grid, gather
from src.features.calendar import hour_start_local
from src.simulation.battery import BatteryConfig, fit_hours, simulate_household_panel, summarize_daily
from src.simulation.chain import chain_hours, chain_metrics, to_long
from tests.conftest import GAP_DAY

# Batería pequeña para que se agote algunas noches con el consumo sintético
CONFIG = BatteryConfig(pv_factor=1.5, battery_days=0.5)


@pytest.fixture(scope="module")
def setup(validation_panel):
    """Panel sintético, generación solar sintética y grid del pliegue de validación."""
    hours = hour_start_local(validation_panel.timestamps).hour.to_numpy()
    sun = np.clip(np.sin(np.pi * (hours - 6) / 12), 0, None)
    generation = np.tile(sun, (len(validation_panel.customers), 1))
    grid = forecast_grid(VALIDATION)
    return validation_panel, generation, grid


def test_perfect_forecast_has_zero_chain_error(setup):
    panel, generation, grid = setup
    perfect = gather(panel, "demand_kwh", grid)

    result = chain_hours(panel, generation, grid, perfect, CONFIG)

    assert result.evaluated.any()
    assert np.nanmax(np.abs(result.error)) == 0


def test_actual_simulation_matches_reference_simulation_from_the_same_start(setup):
    panel, generation, grid = setup
    result = chain_hours(panel, generation, grid, gather(panel, "demand_kwh", grid), CONFIG)

    reference = simulate_household_panel(panel["demand_kwh"], generation,
                                         fit_hours(panel.timestamps, VALIDATION), CONFIG)
    daily = summarize_daily(reference, panel.timestamps, household_ids=panel.customers)
    reference_hours = daily.set_index(["household", "date_local"])["hours_with_supply"]

    long = to_long(result)
    origin_day = pd.Series(VALIDATION.origin_dates(), index=grid.origins)
    dates = origin_day.loc[long["origin_utc"]].to_numpy() + pd.to_timedelta(long["dia"] - 1, unit="D")
    expected = reference_hours.loc[list(zip(long["household"], dates))].to_numpy()
    assert (long["horas_real"].to_numpy() == expected).all()
    assert (reference_hours < 24).any()  # hay días con cortes, así que la comparación no es trivial


def test_overforecast_promises_fewer_hours_and_underforecast_more(setup):
    panel, generation, grid = setup
    actual = gather(panel, "demand_kwh", grid)

    high = chain_hours(panel, generation, grid, 3 * actual, CONFIG)
    low = chain_hours(panel, generation, grid, 0.3 * actual, CONFIG)

    assert np.nanmax(high.error) <= 0 and np.nanmin(high.error) < 0
    assert np.nanmin(low.error) >= 0 and np.nanmax(low.error) > 0


def test_days_without_complete_data_are_not_evaluated(setup):
    panel, generation, grid = setup
    result = chain_hours(panel, generation, grid, gather(panel, "demand_kwh", grid), CONFIG)

    origin_dates = VALIDATION.origin_dates().to_numpy()
    horizon_dates = origin_dates[:, None] + np.arange(14)[None, :] * np.timedelta64(1, "D")
    touches_gap = (horizon_dates == np.datetime64(GAP_DAY)).any(axis=1)
    household_2 = list(panel.customers).index(2)
    assert not result.evaluated[household_2, touches_gap].any()
    assert np.isnan(result.hours_actual[household_2, touches_gap]).all()


def test_metrics_table_has_one_row_per_horizon_day(setup):
    panel, generation, grid = setup
    actual = gather(panel, "demand_kwh", grid)

    metrics = chain_metrics(chain_hours(panel, generation, grid, 1.5 * actual, CONFIG))

    assert list(metrics.index) == list(range(1, 15))
    assert (metrics["sesgo_horas_mediana"] <= 0).all()
    assert (metrics["error_abs_horas_mediana"] >= 0).all()


def test_rejects_forecast_with_wrong_shape(setup):
    panel, generation, grid = setup

    with pytest.raises(ValueError, match="y_pred"):
        chain_hours(panel, generation, grid, np.ones((2, 3, 4)), CONFIG)
