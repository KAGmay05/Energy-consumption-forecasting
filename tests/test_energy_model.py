import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import energy_scale
from src.evaluation.panel import build_panel
from src.evaluation.quantile_metrics import QUANTILES
from src.evaluation.splits import TEST, VALIDATION
from src.features.calendar import local_date
from src.features.weather import load_climatology_temperature
from src.models.energy_baselines import BLOCK_DAYS, LEADS, YEAR_DAYS, block_threshold, evaluate_blocks
from src.models import energy_model
from src.models.energy_model import (
    Config, EnergyModel, blend, daily_degrees, evaluate_block_quantiles, grouped_quantiles, household_groups,
    load_blocks, normal_degrees, relative_quantiles, run, save_blocks, window_means,
)
from tests.conftest import hours_between

DAYS = pd.date_range("2010-07-01", "2012-06-30")
FIRST_BLOCK = (VALIDATION.eval_first_day - DAYS[0]).days


def synthetic(n_households=6, seed=0):
    """Consumo diario con respuesta conocida al frío y al calor, y los grados de cada día.

    La respuesta del hogar j es (1 + j/10) kWh por grado de frío y la mitad por grado de calor.
    """
    rng = np.random.default_rng(seed)
    season = np.cos(2 * np.pi * (DAYS.dayofyear.to_numpy() - 197) / 365.25)  # máximo a mediados de julio
    weather = 8 * season + rng.normal(0, 2, len(DAYS))
    degrees = np.stack([np.clip(weather, 0, None), np.clip(-weather - 3, 0, None)])
    response = 1 + np.arange(n_households) / 10
    energy = 15 + response[:, None] * (degrees[0] + 0.5 * degrees[1]) + rng.normal(0, 0.5, (n_households, len(DAYS)))
    return energy, degrees, response


@pytest.mark.parametrize("length", BLOCK_DAYS.values())
@pytest.mark.parametrize("lead", LEADS)
@pytest.mark.parametrize("with_normals", [False, True])
def test_forecast_does_not_read_after_origin(length, lead, with_normals):
    energy, degrees, _ = synthetic()
    normals = np.roll(degrees, 3, axis=1) if with_normals else None  # son del calendario, no del tiempo que hizo
    starts = np.arange(FIRST_BLOCK, len(DAYS) - length + 1, 29)
    expected = EnergyModel(energy, DAYS, degrees, normals)(starts, lead, length)
    for i, start in enumerate(starts):
        altered_energy, altered_degrees = energy.copy(), degrees.copy()
        altered_energy[:, start - lead:] = np.nan if i % 2 else 1e6  # NaN: días que aún no han llegado
        altered_degrees[:, start - lead:] = np.nan if i % 2 else 1e3
        altered = EnergyModel(altered_energy, DAYS, altered_degrees, normals)(starts[i:i + 1], lead, length)
        np.testing.assert_allclose(altered[:, 0], expected[:, i])


def test_every_past_day_used_is_before_the_origin_but_the_last_one_counts():
    energy, degrees, _ = synthetic()
    start, lead = FIRST_BLOCK + 100, 14
    altered = energy.copy()
    altered[:, start - lead - 1] += 50  # el último día conocido sí cambia el pronóstico
    before, after = (EnergyModel(values, DAYS, degrees)([start], lead, 7) for values in (energy, altered))
    assert (after > before + 1).all()


def test_constant_consumption_has_no_error():
    stamps = hours_between(DAYS[0], DAYS[-1])
    days = pd.Series(local_date(stamps))
    demand = 1.0 / days.map(days.value_counts()).to_numpy()  # 1 kWh cada día, también los de 23 y 25 horas
    panel = build_panel(pd.DataFrame({"customer": 1, "timestamp_utc": stamps, "demand_kwh": demand,
                                      "cl_estimated": False}), ["demand_kwh", "cl_estimated"])
    _, degrees, _ = synthetic()
    model = EnergyModel(np.ones((1, len(DAYS))), DAYS, degrees)
    table = evaluate_blocks(panel, VALIDATION, energy_scale(panel, VALIDATION), models={"modelo": model})
    np.testing.assert_allclose(table.xs("modelo", level="referencia")["error_mediana"], 0, atol=1e-6)
    # El umbral no cambia por añadir un modelo
    assert set(block_threshold(table)["referencia"]) <= {"reciente", "año_anterior"}


def test_climate_response_is_recovered_and_needs_cold_and_hot_days():
    energy, degrees, response = synthetic()
    model = EnergyModel(energy, DAYS, degrees)
    np.testing.assert_allclose(model.climate_response(364), [response, response / 2], rtol=0.1)
    early = model.climate_response(84)  # de julio a septiembre no ha habido calor
    assert (early[0] > 0.5).all() and (early[1] == 0).all()
    assert (model.climate_response(28) == 0).all()


def test_seasonal_adjustment_helps_when_the_season_changes():
    energy, degrees, _ = synthetic()
    starts = np.arange(FIRST_BLOCK, len(DAYS) - 28 + 1)
    real = np.stack([energy[:, s:s + 28].sum(axis=1) for s in starts], axis=1)
    error = {seasonal: np.abs(EnergyModel(energy, DAYS, degrees, config=Config(1.0, 1e6, 28, 28, seasonal))(
        starts, 56, 28) - real).mean() for seasonal in (True, False)}
    assert error[True] < 0.5 * error[False]


def test_long_leads_tend_to_the_previous_year():
    energy, degrees, _ = synthetic()
    config = Config(tau=20.0, seasonal=False, smooth_days=0)
    starts = np.arange(FIRST_BLOCK + 1, len(DAYS) - 28 + 1)
    forecast = EnergyModel(energy, DAYS, degrees, config=config)(starts, 273, 28)
    previous = np.stack([energy[:, s - YEAR_DAYS:s - YEAR_DAYS + 28].sum(axis=1) for s in starts], axis=1)
    np.testing.assert_allclose(forecast, previous, rtol=1e-4)


def test_two_previous_years_are_averaged():
    days = pd.date_range("2010-07-01", "2013-06-30")
    energy = np.full((1, len(days)), 10.0)
    energy[:, YEAR_DAYS:2 * YEAR_DAYS] = 20.0
    config = Config(w0=0.0, seasonal=False, smooth_days=0)
    model = EnergyModel(energy, days, np.zeros((2, len(days))), config=config)
    np.testing.assert_allclose(model([YEAR_DAYS + 50, 2 * YEAR_DAYS + 50], 0, 7), [[70.0, 105.0]])
    # Con 360 días de antelación, el bloque del año anterior termina después del origen: solo cuenta el otro
    np.testing.assert_allclose(model([2 * YEAR_DAYS + 50], 360, 7), [[70.0]])


def test_a_gap_uses_the_other_estimate():
    energy, degrees, _ = synthetic()
    start = FIRST_BLOCK + 120
    recent_gap, previous_gap = energy.copy(), energy.copy()
    recent_gap[0, start - 60:start] = np.nan
    previous_gap[0, start - YEAR_DAYS - 40:start - YEAR_DAYS + 50] = np.nan
    for values in (recent_gap, previous_gap):
        forecast = EnergyModel(values, DAYS, degrees)([start], 0, 7)
        assert np.isfinite(forecast).all()
    np.testing.assert_allclose(blend(np.array([1.0, np.nan, 1.0]), np.array([3.0, 3.0, np.nan]), 0.5), [2.0, 3.0, 1.0])


def test_a_model_must_cover_the_blocks_of_the_references():
    stamps = hours_between(DAYS[0], DAYS[-1])
    panel = build_panel(pd.DataFrame({"customer": 1, "timestamp_utc": stamps, "demand_kwh": 1.0,
                                      "cl_estimated": False}), ["demand_kwh", "cl_estimated"])
    with pytest.raises(ValueError, match="faltan"):
        evaluate_blocks(panel, VALIDATION, energy_scale(panel, VALIDATION), leads=[0],
                        models={"vacio": lambda starts, lead, length: np.full((1, len(starts)), np.nan)})


def test_window_means_ignores_missing_days():
    values = np.array([[1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, np.nan, np.nan, np.nan]])
    np.testing.assert_allclose(window_means(values, np.array([0, 2]), np.array([7, 7])), [[26 / 6, 5.0]])
    assert np.isnan(window_means(values, np.array([4]), np.array([10]))).all()


def test_daily_degrees():
    stamps = hours_between(DAYS[0], DAYS[2])
    day = np.asarray(local_date(stamps))
    temperature = pd.Series(np.where(day == DAYS[0], 10.0, 30.0), index=stamps)
    temperature = temperature.iloc[:-1]  # al último día le falta una hora
    np.testing.assert_allclose(daily_degrees(temperature, DAYS[:3]), [[7.0, 0.0, np.nan], [0.0, 5.0, np.nan]])


def test_invalid_config():
    for kwargs in ({"w0": 1.5}, {"tau": 0.0}, {"recent_days": 2}, {"smooth_days": -1}):
        with pytest.raises(ValueError):
            Config(**kwargs)


def test_normals_replace_an_unusual_year():
    """Con un año anterior más frío de lo normal, el clima normal corrige el año anterior a la baja."""
    energy, degrees, response = synthetic()
    cold = degrees.copy()
    cold[0, :YEAR_DAYS] += 3
    energy = energy + response[:, None] * (cold - degrees)[0]
    start = FIRST_BLOCK + 20
    config = Config(w0=0.0)
    with_normals = EnergyModel(energy, DAYS, cold, degrees, config)([start], 0, 28)[:, 0] / 28
    without = EnergyModel(energy, DAYS, cold, None, config)([start], 0, 28)[:, 0] / 28
    np.testing.assert_allclose(without - with_normals, 3 * response, atol=1.2)
    assert (with_normals < without).all()


def test_normal_degrees_only_depend_on_the_date():
    stamps = hours_between(pd.Timestamp("2003-01-01"), pd.Timestamp("2006-12-31"))
    winter = np.isin(np.asarray(local_date(stamps).month), [6, 7, 8])
    temperature = pd.Series(np.where(winter, 12.0, 28.0), index=stamps)
    days = pd.DatetimeIndex(["2011-07-15", "2012-07-15", "2012-12-31", "2013-01-15"])
    np.testing.assert_allclose(normal_degrees(temperature, days), [[5, 5, 0, 0], [0, 0, 3, 3]], atol=1e-9)


def simulated_blocks(n_households=200, n_blocks=60, seed=0):
    rng = np.random.default_rng(seed)
    predicted = rng.uniform(50, 400, (n_households, n_blocks))
    return predicted * rng.lognormal(0.0, 0.25, predicted.shape), predicted


def test_quantiles_are_sorted_and_cover_the_nominal():
    real, predicted = simulated_blocks()
    y_q = grouped_quantiles(real, predicted, household_groups(len(real)))
    assert (np.diff(y_q, axis=0) > 0).all()
    below = (real[None] <= y_q).mean(axis=(1, 2))
    np.testing.assert_allclose(below, QUANTILES, atol=0.01)


def test_grouped_quantiles_do_not_use_the_household_itself():
    real, predicted = simulated_blocks(n_households=50)
    groups = household_groups(50)
    altered = real.copy()
    altered[groups == 0] *= 10
    before, after = (grouped_quantiles(values, predicted, groups) for values in (real, altered))
    np.testing.assert_allclose(after[:, groups == 0], before[:, groups == 0])
    assert not np.allclose(after[:, groups == 1], before[:, groups == 1])


def test_relative_quantiles_need_known_blocks():
    np.testing.assert_allclose(relative_quantiles(np.array([[1.0, np.nan, 3.0]]), np.array([[2.0, 2.0, 2.0]]), [0.5]), 1.0)
    with pytest.raises(ValueError):
        relative_quantiles(np.array([[np.nan]]), np.array([[1.0]]))


def test_block_quantile_tables():
    real, predicted = simulated_blocks()
    y_q = grouped_quantiles(real, predicted, household_groups(len(real)))
    real, y_q = (np.repeat(values[..., None], len(LEADS), axis=-1) for values in (real, y_q))
    real[:, :5, 0] = np.nan  # bloques que no se evalúan
    tables = evaluate_block_quantiles(real, y_q, np.full(len(real), 200.0))
    assert tables["intervalos"].loc["80%", "cobertura_total"] == pytest.approx(80, abs=1.5)
    by_lead = tables["cuantiles_por_antelacion"]["bloques"].xs("media", level="cuantil")
    assert by_lead[0] == 200 * 55 and by_lead[7] == 200 * 60


def test_save_and_load_blocks(tmp_path):
    rng = np.random.default_rng(0)
    y_q, mean = rng.random((len(QUANTILES), 2, 3, len(LEADS))), rng.random((2, 3, len(LEADS)))
    save_blocks(tmp_path / "bloques.npz", y_q, mean, DAYS[:3], np.array([1, 2]))
    data = load_blocks(tmp_path / "bloques.npz")
    np.testing.assert_allclose(data["y_q"], y_q, rtol=1e-6)
    np.testing.assert_allclose(data["media"], mean, rtol=1e-6)
    assert list(data["antelaciones"]) == LEADS and pd.Timestamp(data["inicios"][2]) == DAYS[2]


def test_test_fold_needs_confirmation():
    with pytest.raises(PermissionError):
        run(TEST)


def test_climatology_cannot_overlap_the_consumption_data(tmp_path):
    for last_day, valid in (("2010-06-30", True), ("2010-07-01", False)):
        index = pd.date_range("2010-06-29", f"{last_day} 23:00", freq="h", tz="UTC")
        path = tmp_path / f"{last_day}.parquet"
        pd.DataFrame({"temperature_2m": 15.0}, index=index).to_parquet(path)
        if valid:
            assert len(load_climatology_temperature(path)) == len(index)
        else:
            with pytest.raises(ValueError):
                load_climatology_temperature(path)
    with pytest.raises(FileNotFoundError):
        load_climatology_temperature(tmp_path / "no_existe.parquet")


@pytest.mark.parametrize("fold", [VALIDATION, TEST], ids=lambda fold: fold.name)
def test_run_with_synthetic_data(fold, monkeypatch, tmp_path):
    """Los dos pliegues se ejecutan enteros, con un hueco en el año de test como el del hogar 2."""
    stamps = hours_between(pd.Timestamp("2010-07-01"), pd.Timestamp("2013-06-30"))
    days = local_date(stamps)
    rng = np.random.default_rng(0)
    winter = np.cos(2 * np.pi * (days.dayofyear.to_numpy() - 197) / 365.25)
    temperature = pd.Series(18 - 6 * winter + rng.normal(0, 1, len(stamps)), index=stamps)
    frames = []
    for customer in range(1, 11):
        noise = rng.lognormal(0, 0.3, len(stamps)) * rng.uniform(0.7, 1.4)
        frame = pd.DataFrame({"customer": customer, "timestamp_utc": stamps, "demand_kwh": (0.6 + 0.2 * winter) * noise,
                              "cl_estimated": np.asarray(days == pd.Timestamp("2013-02-01")) & (customer == 1)})
        gap = (days >= pd.Timestamp("2012-10-12")) & (days <= pd.Timestamp("2012-12-31")) & (customer == 2)
        frames.append(frame.loc[~np.asarray(gap)])
    panel = build_panel(pd.concat(frames, ignore_index=True), ["demand_kwh", "cl_estimated"])
    past = hours_between(pd.Timestamp("2005-01-01"), pd.Timestamp("2008-12-31"))
    past_winter = np.cos(2 * np.pi * (local_date(past).dayofyear.to_numpy() - 197) / 365.25)
    monkeypatch.setattr(energy_model, "load_panel", lambda: panel)
    monkeypatch.setattr(energy_model, "load_temperature", lambda: temperature)
    monkeypatch.setattr(energy_model, "load_climatology_temperature", lambda: pd.Series(18 - 6 * past_winter, index=past))

    tables = run(fold, allow_test=True, output_dir=tmp_path)
    errors = tables["bloques"]["error_mediana"].unstack("referencia")
    assert errors.notna().all().all()
    assert (errors["modelo"] < errors["reciente"]).loc[("semana", 91)]
    counts = tables["cuantiles"]["bloques"].unstack("modelo")
    assert (counts["modelo"] == counts["referencia"]).all()  # los dos, en los mismos bloques
    saved = load_blocks(tmp_path / f"bloques_mes_{fold.name}.npz")
    assert saved["y_q"].shape == (len(QUANTILES), 10, len(saved["inicios"]), len(LEADS))
    assert np.isfinite(saved["y_q"]).all() and pd.Timestamp(saved["inicios"][0]) == fold.eval_first_day
