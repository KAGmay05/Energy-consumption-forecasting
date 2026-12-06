import numpy as np
import pandas as pd
import pytest

from src.evaluation.panel import build_panel
from src.evaluation.splits import Fold
from src.simulation.battery import BatteryConfig
from src.simulation.real_data import REAL_DATA_CONFIG, simulate_real_fold


def synthetic_panel_and_fold():
    timestamps = pd.date_range("2020-01-01 11:00", periods=5, freq="h", tz="UTC")
    rows = []
    for customer, flags in ((10, [False] * 5), (20, [True] * 5), (30, [False] * 4 + [True])):
        for timestamp, unreliable in zip(timestamps, flags):
            rows.append({
                "customer": customer,
                "timestamp_utc": timestamp,
                "demand_kwh": 1.0,
                "gg_kwh": 0.5,
                "gg_unreliable": unreliable,
            })
    panel = build_panel(pd.DataFrame(rows), ["demand_kwh", "gg_kwh", "gg_unreliable"])
    fold = Fold(
        name="synthetic",
        fit_first_day=pd.Timestamp("2020-01-01"),
        fit_last_day=pd.Timestamp("2020-01-01"),
        eval_first_day=pd.Timestamp("2020-01-02"),
        eval_last_day=pd.Timestamp("2020-01-02"),
    )
    return panel, fold


def test_real_fold_excludes_unreliable_fit_households_masks_flagged_hours_and_keeps_state():
    panel, fold = synthetic_panel_and_fold()

    daily = simulate_real_fold(panel, fold, config=BatteryConfig(pv_factor=None))

    expected_capacity = 2.0 * 24 * 1.03 / 0.8
    discharge_per_hour = (1.03 - 0.5) / 0.95
    assert set(daily["household"]) == {10, 30}
    complete_house = daily.loc[daily["household"] == 10].iloc[0]
    partial_house = daily.loc[daily["household"] == 30].iloc[0]
    assert complete_house["hours_in_panel"] == 2
    assert complete_house["valid_hours"] == 2
    assert complete_house["min_energy_kwh"] == pytest.approx(
        expected_capacity - 5 * discharge_per_hour
    )
    assert partial_house["hours_in_panel"] == 2
    assert partial_house["valid_hours"] == 1
    assert partial_house["hours_with_supply"] == 1
    assert partial_house["min_energy_kwh"] == pytest.approx(
        expected_capacity - 4 * discharge_per_hour
    )


def test_real_fold_applies_selected_pv_factor_to_observed_generation():
    panel, fold = synthetic_panel_and_fold()

    daily = simulate_real_fold(panel, fold)

    assert set(daily["household"]) == {10, 30}
    complete_house = daily.loc[daily["household"] == 10].iloc[0]
    partial_house = daily.loc[daily["household"] == 30].iloc[0]
    assert complete_house["min_energy_kwh"] == pytest.approx(2.0 * 24 * 1.03 / 0.8)
    factor = REAL_DATA_CONFIG.pv_factor
    assert complete_house["clipped_kwh"] == pytest.approx(2 * (factor * 1.03 - 1.03))
    assert partial_house["clipped_kwh"] == pytest.approx(factor * 1.03 - 1.03)


def test_real_fold_with_generation_matrix_keeps_every_household_and_ignores_gg_flags():
    panel, fold = synthetic_panel_and_fold()
    generation = np.full(panel["demand_kwh"].shape, 0.5)

    daily = simulate_real_fold(panel, fold, config=BatteryConfig(pv_factor=None), generation=generation)

    assert set(daily["household"]) == {10, 20, 30}
    assert (daily["valid_hours"] == 2).all()
    expected_capacity = 2.0 * 24 * 1.03 / 0.8
    discharge_per_hour = (1.03 - 0.5) / 0.95
    assert daily["min_energy_kwh"].to_numpy() == pytest.approx(expected_capacity - 5 * discharge_per_hour)


def test_real_fold_rejects_generation_with_another_shape():
    panel, fold = synthetic_panel_and_fold()

    with pytest.raises(ValueError, match="misma forma"):
        simulate_real_fold(panel, fold, generation=np.ones((2, 2)))
