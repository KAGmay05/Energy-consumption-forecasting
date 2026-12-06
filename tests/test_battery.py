import numpy as np
import pandas as pd
import pytest

from src.simulation.battery import (
    DEFAULT_CONFIG,
    BatteryConfig,
    Sizing,
    simulate,
    simulate_household_panel,
    size_households,
    summarize_daily,
)


def sizing(e_min=2.0, e_max=10.0, charge_limit=5.0, pv_scale=1.0, households=1):
    return Sizing(
        e_min=np.full(households, e_min),
        e_max=np.full(households, e_max),
        charge_limit=np.full(households, charge_limit),
        pv_scale=np.full(households, pv_scale),
    )


def test_surplus_charges_with_efficiency_and_clips_at_capacity():
    result = simulate(
        load=np.array([[0.0]]),
        pv=np.array([[4.0]]),
        sizing=sizing(),
        initial_energy=np.array([7.0]),
    )

    assert result.energy[0, 0] == pytest.approx(10.0)
    assert result.clipped[0, 0] == pytest.approx(4.0 - 3.0 / 0.95)
    assert result.unserved[0, 0] == pytest.approx(0.0)


def test_deficit_obeys_discharge_efficiency_and_minimum_energy():
    result = simulate(
        load=np.array([[2.0]]),
        pv=np.array([[0.0]]),
        sizing=sizing(),
        initial_energy=np.array([3.0]),
    )

    assert result.energy[0, 0] == pytest.approx(2.0)
    assert result.unserved[0, 0] == pytest.approx(2.0 - 0.95)
    assert result.clipped[0, 0] == pytest.approx(0.0)
    assert not result.supplied[0, 0]


def test_hourly_charge_is_limited_by_charge_rate():
    result = simulate(
        load=np.array([[0.0]]),
        pv=np.array([[8.0]]),
        sizing=sizing(charge_limit=2.0),
        initial_energy=np.array([2.0]),
    )

    assert result.energy[0, 0] == pytest.approx(2.0 + 2.0 * 0.95)
    assert result.clipped[0, 0] == pytest.approx(6.0)


def test_missing_hour_holds_energy_and_is_excluded_from_outputs():
    result = simulate(
        load=np.array([[0.0, np.nan, 3.0]]),
        pv=np.array([[3.0, 5.0, 0.0]]),
        sizing=sizing(),
        initial_energy=np.array([4.0]),
    )

    assert result.energy[0, 1] == pytest.approx(result.energy[0, 0])
    assert np.isnan(result.unserved[0, 1])
    assert np.isnan(result.clipped[0, 1])
    assert not result.valid[0, 1]
    assert not result.supplied[0, 1]


def test_household_sizing_uses_only_fit_hours():
    demand = np.array([[1.0, 1000.0, 3.0, 2000.0]])
    generation = np.array([[1.0, 10000.0, 1.0, 20000.0]])
    fit_mask = np.array([True, False, True, False])

    result = size_households(demand, generation, fit_mask)

    mean_load = 2.0 + 0.03
    assert result.e_max[0] == pytest.approx(2.0 * 24 * mean_load / 0.8)
    assert result.e_min[0] == pytest.approx(0.2 * result.e_max[0])
    assert result.charge_limit[0] == pytest.approx(0.5 * result.e_max[0])
    assert result.pv_scale[0] == pytest.approx(DEFAULT_CONFIG.pv_factor * mean_load)


def test_combined_panel_api_returns_sizing_and_simulation():
    demand = np.array([[1.0, 1000.0, 3.0, 2000.0]])
    generation = np.array([[1.0, 10000.0, 1.0, 20000.0]])
    fit_mask = np.array([True, False, True, False])

    result = simulate_household_panel(demand, generation, fit_mask)

    assert result.sizing.e_max[0] == pytest.approx(2.0 * 24 * 2.03 / 0.8)
    assert result.valid.all()
    assert result.load[0, 0] == pytest.approx(1.03)
    assert result.pv[0, 0] == pytest.approx(DEFAULT_CONFIG.pv_factor * 2.03)


def test_none_pv_factor_preserves_measured_generation():
    config = BatteryConfig(pv_factor=None)
    result = size_households(
        np.array([[1.0, 1.0]]),
        np.array([[0.5, 2.0]]),
        np.array([True, True]),
        config,
    )

    assert result.pv_scale[0] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"battery_days": 0},
        {"depth_of_discharge": 0},
        {"depth_of_discharge": 1.1},
        {"efficiency_charge": 0},
        {"efficiency_discharge": 1.1},
        {"charge_rate": -0.1},
        {"initial_soc": 1.1},
        {"inverter_kwh": -0.01},
        {"pv_factor": -1},
    ],
)
def test_invalid_battery_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        BatteryConfig(**kwargs)


def test_invalid_shapes_and_negative_energy_are_rejected():
    with pytest.raises(ValueError, match="misma forma"):
        simulate(np.zeros((1, 2)), np.zeros((2, 1)), sizing(), np.array([10.0]))
    with pytest.raises(ValueError, match="negativos"):
        simulate(np.array([[-0.1]]), np.zeros((1, 1)), sizing(), np.array([10.0]))
    with pytest.raises(ValueError, match="fit_mask"):
        size_households(np.zeros((1, 2)), np.ones((1, 2)), np.array([True]))


def test_three_clear_days_match_state_of_art_example():
    # The report specifies a sinusoidal 6:00–18:00 profile normalized to 16 kWh/day.
    # Sampling at hourly midpoints makes the continuous profile reproducible.
    daylight_hours = np.arange(6, 18)
    shape = np.sin(np.pi * (daylight_hours + 0.5 - 6) / 12)
    daylight = 16.0 * shape / shape.sum()
    daily_load = np.zeros(24)
    daily_load[0:6] = 0.30
    daily_load[6:9] = 0.60
    daily_load[9:18] = 0.45
    daily_load[18:22] = 0.90
    daily_load[22:24] = 0.50

    load = []
    pv = []
    for offset in range(72):
        absolute_hour = 18 + offset
        day, hour = divmod(absolute_hour, 24)
        load.append(daily_load[hour])
        pv.append(daylight[hour - 6] if day in (1, 2, 3) and 6 <= hour < 18 else 0.0)

    result = simulate(
        load=np.asarray(load, dtype=float)[None, :],
        pv=np.asarray(pv, dtype=float)[None, :],
        sizing=sizing(e_min=2.0, e_max=10.0, charge_limit=5.0),
        initial_energy=np.array([10.0]),
    )

    assert np.nansum(result.unserved) == pytest.approx(0.0)
    assert np.nansum(result.clipped) == pytest.approx(9.2, abs=0.5)


def test_daily_summary_aggregates_each_household_and_local_day():
    timestamps = pd.date_range("2020-01-01 13:00", periods=3, freq="h", tz="UTC")
    result = simulate(
        load=np.array([[2.0, 0.0, 2.0], [0.0, 0.0, np.nan]]),
        pv=np.array([[0.0, 10.0, 0.0], [0.0, 0.0, 0.0]]),
        sizing=sizing(households=2),
        initial_energy=np.array([3.0, 4.0]),
    )

    daily = summarize_daily(result, timestamps, household_ids=np.array([101, 202]))
    house_101_day_1 = daily[(daily["household"] == 101)
                            & (daily["date_local"] == pd.Timestamp("2020-01-01"))].iloc[0]
    house_101_day_2 = daily[(daily["household"] == 101)
                            & (daily["date_local"] == pd.Timestamp("2020-01-02"))].iloc[0]
    house_202_day_2 = daily[(daily["household"] == 202)
                            & (daily["date_local"] == pd.Timestamp("2020-01-02"))].iloc[0]

    assert house_101_day_1["hours_with_supply"] == 0
    assert house_101_day_1["unserved_kwh"] == pytest.approx(1.05)
    assert house_101_day_1["first_depletion_utc"] == timestamps[0]
    assert house_101_day_1["min_energy_kwh"] == pytest.approx(2.0)
    assert house_101_day_2["hours_in_panel"] == 2
    assert house_101_day_2["hours_with_supply"] == 2
    assert house_101_day_2["unserved_kwh"] == pytest.approx(0.0)
    assert pd.isna(house_101_day_2["first_depletion_utc"])
    assert house_101_day_2["clipped_kwh"] == pytest.approx(5.0)
    assert house_202_day_2["valid_hours"] == 1
    assert house_202_day_2["hours_with_supply"] == 1


def test_daily_summary_counts_25_hour_sydney_day_at_daylight_saving_transition():
    timestamps = pd.date_range("2020-04-04 14:00", "2020-04-05 14:00", freq="h", tz="UTC")
    result = simulate(
        load=np.zeros((1, len(timestamps))),
        pv=np.zeros((1, len(timestamps))),
        sizing=sizing(),
        initial_energy=np.array([4.0]),
    )

    daily = summarize_daily(result, timestamps)

    assert len(timestamps) == 25
    assert len(daily) == 1
    assert daily.loc[0, "date_local"] == pd.Timestamp("2020-04-05")
    assert daily.loc[0, "hours_in_panel"] == 25
    assert daily.loc[0, "hours_with_supply"] == 25


def test_daily_summary_marks_energy_metrics_missing_when_day_has_no_valid_hours():
    timestamps = pd.date_range("2020-01-01 13:00", periods=2, freq="h", tz="UTC")
    result = simulate(
        load=np.full((1, 2), np.nan),
        pv=np.zeros((1, 2)),
        sizing=sizing(),
        initial_energy=np.array([4.0]),
    )

    daily = summarize_daily(result, timestamps)

    assert daily.loc[0, "valid_hours"] == 0
    assert daily.loc[0, "hours_with_supply"] == 0
    assert pd.isna(daily.loc[0, "unserved_kwh"])
    assert pd.isna(daily.loc[0, "min_energy_kwh"])
    assert pd.isna(daily.loc[0, "clipped_kwh"])
    assert pd.isna(daily.loc[0, "first_depletion_utc"])


def test_daily_summary_rejects_naive_or_nonhourly_timestamps():
    result = simulate(
        load=np.zeros((1, 2)),
        pv=np.zeros((1, 2)),
        sizing=sizing(),
        initial_energy=np.array([4.0]),
    )

    with pytest.raises(ValueError, match="zona horaria"):
        summarize_daily(result, pd.date_range("2020-01-01", periods=2, freq="h"))
    with pytest.raises(ValueError, match="consecutivos"):
        summarize_daily(
            result,
            pd.DatetimeIndex(["2020-01-01T00:00Z", "2020-01-01T02:00Z"]),
        )
