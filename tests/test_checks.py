import numpy as np

from src.scenarios.checks import (
    coefficient_of_variation, coverage_table, daily_sum, longest_run, target_months, winter_cv_table,
)


def test_coverage_of_calibrated_members_matches_nominal():
    rng = np.random.default_rng(0)
    center = rng.normal(size=(4000, 1, 14))
    members = center + rng.normal(size=(4000, 200, 14))
    truth = center[:, 0, :] + rng.normal(size=(4000, 14))
    table = coverage_table(members, truth)
    assert np.allclose(table["50%"], 50, atol=3.5)
    assert np.allclose(table["80%"], 80, atol=3.5)


def test_longest_run_and_daily_sum():
    flags = np.array([[1, 1, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0]], dtype=bool)
    assert longest_run(flags).tolist() == [3, 0]
    day = np.concatenate([np.repeat(np.arange(1, 15), 24), [0]])[None, :]
    assert (daily_sum(np.ones((1, 337)), day) == 24).all()


def test_coefficient_of_variation_ignores_nan_and_uses_sample_std():
    assert coefficient_of_variation([1.0, 2.0, 3.0, np.nan]) == 0.5
    assert np.isnan(coefficient_of_variation([1.0]))
    assert np.isnan(coefficient_of_variation([0.0, 0.0]))


def test_target_months_span_month_boundaries():
    months = target_months(["2012-05-25", "2012-08-25"], horizon=14)
    assert months[0].tolist() == [5] * 7 + [6] * 7
    assert months[1].tolist() == [8] * 7 + [9] * 7


def test_winter_cv_table_uses_only_winter_days():
    months = np.array([[6, 6, 7, 9], [5, 6, 8, 8]])
    forecast = np.array([[1.0, 2.0, 3.0, 100.0], [100.0, 4.0, 5.0, 6.0]])
    members = np.array([[[3.0, 2.0, 1.0, 100.0]], [[100.0, 6.0, 5.0, 4.0]]])
    era5 = np.array([1.0, 2.0, 3.0, 4.0])

    table = winter_cv_table(era5, forecast, members, months, measured=0.44)

    assert table["ERA5"] == coefficient_of_variation(era5)
    assert table["pronóstico"] == coefficient_of_variation([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert table["miembros"] == coefficient_of_variation([3.0, 2.0, 1.0, 6.0, 5.0, 4.0])
    assert table["medido"] == 0.44
