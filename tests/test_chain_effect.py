import numpy as np
import pytest

from src.scenarios.chain_effect import forecast_table, members_table, repeat_sizing, supplied_hours
from src.simulation.battery import BatteryConfig, Sizing


def test_repeat_sizing_repeats_each_household_in_order():
    sizing = Sizing(
        e_min=np.array([1.0, 2.0]),
        e_max=np.array([10.0, 20.0]),
        charge_limit=np.array([0.5, 0.6]),
        pv_scale=np.array([1.1, 1.2]),
    )

    repeated = repeat_sizing(sizing, 3)

    assert repeated.e_min.tolist() == [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
    assert repeated.e_max.tolist() == [10.0] * 3 + [20.0] * 3
    assert repeated.charge_limit.tolist() == [0.5] * 3 + [0.6] * 3
    assert repeated.pv_scale.tolist() == [1.1] * 3 + [1.2] * 3


def test_supplied_hours_counts_hours_with_full_supply():
    config = BatteryConfig(pv_factor=1.0, battery_days=1.0, inverter_kwh=0.0)
    sizing = Sizing(
        e_min=np.full(2, 0.0),
        e_max=np.full(2, 10.0),
        charge_limit=np.full(2, 5.0),
        pv_scale=np.ones(2),
    )
    steps = 48
    onehot = np.zeros((1, steps, 14))
    onehot[:, :24, 0] = 1.0
    onehot[:, 24:, 1] = 1.0
    demand = np.full((2, 1, steps), 0.5)
    pv = np.full((2, 1, steps), 1.0)
    initial = np.array([[10.0], [10.0]])

    hours = supplied_hours(demand, pv, sizing, initial, onehot, config)

    assert hours.shape == (2, 1, 14)
    assert (hours[:, 0, :2] == 24).all()
    assert (hours[:, 0, 2:] == 0).all()


def test_supplied_hours_uses_each_block_initial_energy():
    config = BatteryConfig(
        pv_factor=1.0, battery_days=1.0, inverter_kwh=0.0,
        efficiency_charge=1.0, efficiency_discharge=1.0,
    )
    sizing = Sizing(
        e_min=np.array([0.0]),
        e_max=np.array([10.0]),
        charge_limit=np.array([0.0]),
        pv_scale=np.ones(1),
    )
    steps = 48
    onehot = np.zeros((2, steps, 14))
    onehot[:, :24, 0] = 1.0
    onehot[:, 24:, 1] = 1.0
    demand = np.ones((1, 2, steps))
    pv = np.zeros((1, 2, steps))
    initial = np.array([[2.0, 0.0]])

    hours = supplied_hours(demand, pv, sizing, initial, onehot, config)

    assert hours[0, 0, 0] == 2
    assert (hours[0, 0, 1:] == 0).all()
    assert (hours[0, 1, :] == 0).all()


def test_forecast_table_summarises_error_by_lead_group():
    hours = np.full((1, 14), 24.0)
    actual = np.full((1, 1, 14), 24.0)
    forecast = actual.copy()
    actual[0, 0, :3] = [20.0, 24.0, 24.0]
    forecast[0, 0, :3] = [22.0, 24.0, 23.0]
    actual[0, 0, [3, 7]] = 20.0
    forecast[0, 0, [3, 7]] = 20.0
    result = {"actual": actual, "forecast": forecast, "hours_in_day": hours}

    table = forecast_table(result)
    row = table.loc["1-3"]

    assert list(table.index) == ["1-3", "4-7", "8-14"]
    assert row["dias"] == 3
    assert row["mae_horas"] == pytest.approx(1.0)
    assert row["sesgo_horas"] == pytest.approx(1 / 3)
    assert row["dias_con_error_%"] == pytest.approx(100 * 2 / 3)
    assert row["dias_con_corte_real_%"] == pytest.approx(100 / 3)
    assert row["sesgo_en_dias_con_corte"] == pytest.approx(2.0)
    assert row["corte_anticipado_%"] == pytest.approx(100.0)
    assert row["falsa_alarma_%"] == pytest.approx(50.0)


def test_members_table_measures_coverage_and_cut_probability():
    actual = np.full((1, 1, 14), 24.0)
    actual[0, 0, [0, 2, 3, 7]] = 20.0
    members = np.full((1, 1, 3, 14), 24.0)
    members[0, 0, :, 0] = [18.0, 20.0, 22.0]
    members[0, 0, :, 1] = [22.0, 24.0, 24.0]
    members[0, 0, :, 2] = [22.0, 23.0, 24.0]
    members[0, 0, :, 3] = [18.0, 20.0, 22.0]
    members[0, 0, :, 7] = [18.0, 20.0, 22.0]
    actual[0, 0, 13] = np.nan
    members[0, 0, :, 13] = np.nan
    evaluated = np.ones((1, 1, 14), dtype=bool)
    evaluated[0, 0, 13] = False
    result = {
        "actual": actual,
        "members": members,
        "members_index": np.array([0]),
        "hours_in_day": np.full((1, 14), 24.0),
        "evaluated": evaluated,
    }

    table = members_table(result)
    row = table.loc["1-3"]

    assert list(table.index) == ["1-3", "4-7", "8-14"]
    assert row["dias"] == 3
    assert row["cobertura_p10_p90_%"] == pytest.approx(100 * 2 / 3)
    assert row["p_corte_media_si_hubo_corte_%"] == pytest.approx(100 * 5 / 6)
    assert row["p_corte_media_si_no_hubo_%"] == pytest.approx(100 / 3)
    assert table.loc["4-7", "cobertura_p10_p90_%"] == pytest.approx(100.0)
    assert table.loc["8-14", "cobertura_p10_p90_%"] == pytest.approx(100.0)
