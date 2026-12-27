import numpy as np
import pandas as pd
import pytest

from src.evaluation.splits import FOLDS, Fold, local_midnight_utc
from src.features.calendar import hour_start_local, local_date
from src.scenarios.clearness import clear_sky
from src.scenarios.climatology import (
    ClimatologyScenarios, analog_candidates, build_history, daily_yield, distribution_summary,
    distribution_table, fit_markov, generate_climatology, ks_distance, monthly_profiles,
    seasonal_normal_scores, seasonal_pool, simulate_types, sky_types, target_grid, winter_starts,
)
from src.scenarios.generator import KT_MAX


@pytest.fixture(scope="module")
def synthetic():
    """Dos años de clima sintético con horizonte horario completo y variedad de tipos de cielo."""
    rng = np.random.default_rng(0)
    days = pd.date_range("1991-01-01", "1992-12-31", freq="D")
    times = pd.date_range(
        local_midnight_utc(days[:1])[0] + pd.Timedelta(hours=1),
        local_midnight_utc(days[-1:] + pd.Timedelta(days=1))[0], freq="h")
    local_days = local_date(times)
    hours = np.asarray(hour_start_local(times).hour)
    day_pos = pd.Index(days).get_indexer(local_days)
    day_of_year = days.day_of_year.to_numpy()
    seasonal = 0.55 + 0.2 * np.cos(2 * np.pi * (day_of_year - 20) / 365)
    daily_kt = np.clip(seasonal + rng.normal(0, 0.18, len(days)), 0.15, 0.95)
    clear = clear_sky(times)["ghi"].to_numpy()
    daily_temp = 18 + 6 * np.cos(2 * np.pi * (day_of_year - 30) / 365) + rng.normal(0, 2, len(days))
    weather = pd.DataFrame({
        "shortwave_radiation": daily_kt[day_pos] * clear,
        "temperature_2m": daily_temp[day_pos] + 5 * np.sin(2 * np.pi * (hours - 9) / 24),
    }, index=times)
    return weather, build_history(weather)


@pytest.fixture(scope="module")
def generator(synthetic):
    _, history = synthetic
    climatology = {
        v: {str(m): np.sort(g[v].to_numpy()).tolist() for m, g in history.daily.groupby(history.daily.index.month)}
        for v in ("kt", "temperature")
    }
    params = {
        "variables": {
            "kt": {"phi_climatology": 0.4},
            "temperature": {"phi_climatology": 0.6},
        },
        "cross_corr_by_month": [0.2] * 12,
        "climatology": climatology,
    }
    return ClimatologyScenarios(params, history)


def test_target_grid_covers_local_days_and_dst():
    times, day_index, hours, months, day_months = target_grid("1992-07-01", 7)
    assert len(times) == 7 * 24
    assert np.bincount(day_index)[1:].tolist() == [24] * 7
    assert hours.min() == 0 and hours.max() == 23
    assert day_months.tolist() == [7] * 7
    assert months[:3].tolist() == [7, 7, 7]
    first = hour_start_local(times[:1])[0]
    assert first == pd.Timestamp("1992-07-01 00:00", tz="Australia/Sydney")
    assert times[0] == first.tz_convert("UTC") + pd.Timedelta(hours=1)
    assert times[-1] == local_midnight_utc(pd.DatetimeIndex([pd.Timestamp("1992-07-08")]))[0]

    # 27/10/1991 tiene 23 horas y 01/03/1992 tiene 25 horas en Australia/Sydney.
    times, day_index, hours, _, _ = target_grid("1991-10-24", 7)
    assert len(times) == 7 * 24 - 1
    assert np.bincount(day_index)[1:].tolist() == [24, 24, 24, 23, 24, 24, 24]
    assert 2 not in hours[day_index == 4]
    times, day_index, hours, _, _ = target_grid("1992-02-27", 7)
    assert len(times) == 7 * 24 + 1
    assert np.bincount(day_index)[1:].tolist() == [24, 24, 24, 25, 24, 24, 24]
    assert (hours[day_index == 4] == 2).sum() == 2


def test_build_history_keeps_only_complete_local_days(synthetic):
    weather, history = synthetic
    assert history.kt_hour.shape == (len(history.days), 24)
    assert history.temperature_hour.shape == history.kt_hour.shape
    assert np.isfinite(history.kt_hour).all()
    assert (history.kt_hour >= 0).all() and (history.kt_hour <= KT_MAX).all()
    assert set(np.unique(sky_types(history.daily_kt))) == {0, 1, 2}

    dates = pd.date_range("1992-05-01", "1992-07-31", freq="D")
    small = weather[local_date(weather.index).isin(dates)]
    assert len(build_history(small).days) == len(dates)
    missing = pd.Timestamp("1992-07-10")
    kept = small.drop(small.index[(local_date(small.index) == missing)][:1])
    partial = build_history(kept)
    assert missing not in partial.days
    assert len(partial.days) == len(dates) - 1
    assert partial.kt_hour.shape == (len(partial.days), 24)


def test_monthly_profiles_average_history_by_month(synthetic):
    _, history = synthetic
    kt_profile, temp_profile = monthly_profiles(history)
    assert kt_profile.shape == (12, 24) and temp_profile.shape == (12, 24)
    july = history.days.month == 7
    assert np.allclose(kt_profile[6], history.kt_hour[july].mean(axis=0))
    anomaly = history.temperature_hour - history.daily_temperature[:, None]
    assert np.allclose(temp_profile[6], anomaly[july].mean(axis=0))


def test_sky_types_thresholds():
    assert sky_types([0.2, 0.35, 0.5, 0.6, 0.9]).tolist() == [0, 1, 1, 2, 2]


def test_fit_markov_normalizes_and_counts_consecutive_transitions():
    days = pd.date_range("2000-01-01", periods=60, freq="D")
    values = np.concatenate([np.full(30, 0.2), np.full(30, 0.8)])
    initial, transitions = fit_markov(pd.Series(values, index=days))
    assert np.allclose(initial.sum(axis=1), 1.0)
    assert np.allclose(transitions.sum(axis=2), 1.0)
    assert np.allclose(initial[0], [30 / 31, 0.0, 1 / 31])
    assert np.allclose(initial[1], [0.0, 0.0, 1.0])
    assert np.allclose(initial[5], [1 / 3] * 3)
    summer = transitions[0]
    assert np.allclose(summer[0], [29 / 30, 0.0, 1 / 30])
    assert np.allclose(summer[1], [1 / 3] * 3)
    assert np.allclose(summer[2], [0.0, 0.0, 1.0])


def test_simulate_types_respects_chain_and_seed():
    initial = np.tile([0.0, 1.0, 0.0], (12, 1))
    transitions = np.tile(np.eye(3), (4, 1, 1))
    months = np.array([1, 2, 2, 2])
    types = simulate_types(initial, transitions, months, 50, np.random.default_rng(0))
    assert types.shape == (50, 4)
    assert (types == 1).all()

    uniform = np.full((12, 3), 1 / 3)
    transitions = np.full((4, 3, 3), 1 / 3)
    a = simulate_types(uniform, transitions, np.array([6, 7, 8, 9]), 300, np.random.default_rng(2))
    b = simulate_types(uniform, transitions, np.array([6, 7, 8, 9]), 300, np.random.default_rng(2))
    assert np.array_equal(a, b)
    assert (np.bincount(a.ravel(), minlength=3) / a.size > 0.28).all()


def test_seasonal_normal_scores_ar1_and_monthly_cross_correlation():
    rng = np.random.default_rng(3)
    z = seasonal_normal_scores(np.array([0.7, 0.3]), [0.8] * 12, np.full(25, 1), 1500, rng)
    assert z.shape == (2, 1500, 25)
    assert abs(z.mean()) < 0.05 and abs(z.std() - 1) < 0.05
    for i, phi in enumerate([0.7, 0.3]):
        lag = np.corrcoef(z[i, :, :-1].ravel(), z[i, :, 1:].ravel())[0, 1]
        assert abs(lag - phi) < 0.03
    assert abs(np.corrcoef(z[0, :, 0], z[1, :, 0])[0, 1] - 0.8) < 0.04

    mixed = seasonal_normal_scores(
        np.zeros(2), [-0.8, 0.8] + [0.0] * 10, np.array([1, 2]), 3000, np.random.default_rng(4))
    assert np.corrcoef(mixed[0, :, 0], mixed[1, :, 0])[0, 1] < -0.75
    assert np.corrcoef(mixed[0, :, 1], mixed[1, :, 1])[0, 1] > 0.75


def test_analog_candidates_and_seasonal_pool():
    class History:
        days = pd.DatetimeIndex(
            [d for d in pd.date_range("2000-01-01", periods=20) if d != pd.Timestamp("2000-01-10")])

    rows, doy = analog_candidates(History, length=7)
    assert len(rows) == 7
    assert (doy == History.days[rows].day_of_year).all()
    for row in rows:
        block = History.days[row:row + 7]
        assert (np.diff(block.to_numpy()) == np.timedelta64(1, "D")).all()

    candidates = np.array([1, 15, 350])
    assert seasonal_pool(candidates, 355, window=10).tolist() == [2]
    assert seasonal_pool(candidates, 355, window=15).tolist() == [0, 2]
    assert seasonal_pool(np.array([1, 15]), 200, window=5).tolist() == [0, 1]


@pytest.mark.parametrize("method", ["climatologia", "analogos", "markov"])
def test_generate_shapes_night_zero_and_daily_yield(generator, method):
    result = generator.generate("1992-07-01", 7, 5, method, np.random.default_rng(0))
    n_days, n_members = 7, 5
    specific = result["specific_yield"]
    assert specific.shape == (n_members, 7 * 24)
    assert result["times"].shape[0] == 7 * 24
    assert result["daily_kt"].shape == (n_members, n_days)
    assert result["temperature"].shape == (n_members, 7 * 24)
    assert np.isfinite(specific).all() and (specific >= 0).all()
    night = clear_sky(result["times"])["ghi"].to_numpy() == 0
    assert (specific[:, night] == 0).all()
    assert np.isfinite(result["daily_kt"]).all()
    assert (result["daily_kt"] >= 0).all() and (result["daily_kt"] <= KT_MAX).all()
    assert np.isfinite(result["temperature"]).all()
    daily = daily_yield(result)
    assert daily.shape == (n_members, n_days)
    assert np.allclose(daily.sum(axis=1), specific.sum(axis=1))
    assert np.allclose(daily[:, 0], specific[:, result["day_index"] == 1].sum(axis=1))


@pytest.mark.parametrize("method", ["climatologia", "analogos", "markov"])
def test_generate_is_reproducible_and_handles_dst_days(generator, method):
    a = generator.generate("1992-07-01", 7, 4, method, np.random.default_rng(5))
    b = generator.generate("1992-07-01", 7, 4, method, np.random.default_rng(5))
    c = generator.generate("1992-07-01", 7, 4, method, np.random.default_rng(6))
    assert np.array_equal(a["specific_yield"], b["specific_yield"])
    assert np.array_equal(a["daily_kt"], b["daily_kt"])
    assert not np.array_equal(a["specific_yield"], c["specific_yield"])

    for start, expected_hours in (("1991-10-24", 7 * 24 - 1), ("1992-02-27", 7 * 24 + 1)):
        result = generator.generate(start, 7, 3, method, np.random.default_rng(7))
        assert result["specific_yield"].shape == (3, expected_hours)
        assert daily_yield(result).shape == (3, 7)
        assert np.isfinite(result["specific_yield"]).all()


def test_generate_validates_arguments(generator):
    with pytest.raises(ValueError):
        generator.generate("1992-07-01", 7, 2, "desconocido", np.random.default_rng(0))
    with pytest.raises(ValueError):
        generator.generate("1992-07-01", 0, 2, "markov", np.random.default_rng(0))
    with pytest.raises(ValueError):
        generator.generate("1992-07-01", 7, 0, "markov", np.random.default_rng(0))


def test_generate_climatology_uses_given_generator(generator):
    result = generate_climatology(
        "1992-07-01", 7, 3, "markov", np.random.default_rng(0), generator=generator)
    expected = generator.generate("1992-07-01", 7, 3, "markov", np.random.default_rng(0))
    assert np.array_equal(result["specific_yield"], expected["specific_yield"])


def test_distribution_table_and_ks_distance():
    observed = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert ks_distance(observed, observed) == 0.0
    assert ks_distance(observed, observed + 1) == pytest.approx(0.2)
    table = distribution_table(observed, {"igual": observed, "desplazado": observed + 10})
    assert list(table.index) == ["observado", "igual", "desplazado"]
    assert table.loc["observado", "ks"] == 0.0
    assert table.loc["igual", "ks"] == 0.0
    assert table.loc["igual", "sesgo_media_%"] == 0.0
    assert table.loc["igual", "bajo_p10_obs_%"] == pytest.approx(20.0)
    assert table.loc["desplazado", "ks"] == pytest.approx(1.0)
    assert table.loc["desplazado", "bajo_p10_obs_%"] == 0.0
    assert table.loc["desplazado", "media"] == pytest.approx(13.0)
    summary = distribution_summary(observed)
    assert summary["n"] == 5
    assert summary["media"] == pytest.approx(3.0)
    assert summary["cv"] == pytest.approx(summary["desv"] / 3.0)
    assert summary["p10"] < summary["p50"] < summary["p90"]


def test_winter_starts_fit_inside_the_fold():
    fold = Fold("sintetico", pd.Timestamp("2010-07-01"), pd.Timestamp("2011-06-30"),
                pd.Timestamp("2011-05-15"), pd.Timestamp("2011-09-02"))
    week, month = winter_starts(fold, 7), winter_starts(fold, 28)
    assert len(week) == 88 and len(month) == 67
    assert all(dates.month.isin([6, 7, 8]).all() for dates in (week, month))
    assert week.min() == pd.Timestamp("2011-06-01") == month.min()
    assert week.max() + pd.Timedelta(days=6) <= fold.eval_last_day
    assert month.max() + pd.Timedelta(days=27) <= fold.eval_last_day
    assert len(winter_starts(FOLDS["validacion"], 7)) == 86
    assert len(winter_starts(FOLDS["validacion"], 28)) == 65
