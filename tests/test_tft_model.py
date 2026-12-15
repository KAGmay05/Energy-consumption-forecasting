"""Pruebas de las ventanas del TFT (no necesitan torch) y una prueba de humo con pytorch-forecasting."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.splits import MAX_STEPS, Fold, forecast_grid
from src.models import tft_model as tft
from tests.conftest import GAP_DAY

FOLD = Fold("prueba", pd.Timestamp("2011-06-01"), pd.Timestamp("2012-04-30"),
            pd.Timestamp("2012-05-01"), pd.Timestamp("2012-06-30"))
CONFIG = tft.Config(val_days=20, windows_per_customer=5, val_windows_per_customer=2, min_scale_ratio=0.0)


@pytest.fixture(scope="module")
def features(validation_panel):
    stamps = validation_panel.timestamps.tz_convert(None)
    temperature = pd.Series(20 + 8 * np.sin(np.arange(len(stamps)) / 24 * 2 * np.pi / 30), index=stamps)
    return tft.time_features(validation_panel.timestamps, temperature)


def test_known_features_align_with_forecast_grid(validation_panel, features):
    grid = forecast_grid(FOLD)
    origin_pos = validation_panel.positions(grid.origins)
    for o in (0, 17, len(origin_pos) - 1):
        decoder = np.minimum(origin_pos[o] + 1 + np.arange(MAX_STEPS), len(validation_panel.timestamps) - 1)
        use = grid.in_horizon[o]
        np.testing.assert_array_equal(features["hora_local"][decoder].astype(int)[use], grid.hora_local[o][use])


def test_window_frame_layout_and_values(validation_panel, features):
    panel = validation_panel
    origin = panel.positions(forecast_grid(FOLD).origins)[3]
    customers, origins, scale = np.array([0, 1]), np.array([origin, origin]), np.array([2.0, 0.5])
    frame = tft.window_frame(panel, features, customers, origins, scale, with_target=True, ratio_clip=1e9)

    assert len(frame) == 2 * tft.WINDOW
    first = frame[frame["grupo"] == 0]
    assert first["time_idx"].tolist() == list(range(tft.WINDOW))
    assert (first["hogar"] == "1").all() and (frame[frame["grupo"] == 1]["hogar"] == "2").all()
    last_history, first_future = tft.ENCODER_HOURS - 1, tft.ENCODER_HOURS
    demand = panel["demand_kwh"]
    assert first["demand_ratio"].iloc[last_history] == pytest.approx(demand[0, origin] / 2.0, rel=1e-6)
    assert first["demand_ratio"].iloc[first_future] == pytest.approx(demand[0, origin + 1] / 2.0, rel=1e-6)
    assert first["demand_ratio"].iloc[-1] == pytest.approx(demand[0, origin + MAX_STEPS] / 2.0, rel=1e-6)
    assert first["demand_ratio"].iloc[0] == pytest.approx(demand[0, origin - tft.ENCODER_HOURS + 1] / 2.0, rel=1e-6)
    assert first["log_escala"].iloc[0] == pytest.approx(np.log(2.0))
    # El primer paso del futuro es la hora de 00:00 a 01:00 del día del origen
    assert first["hora_local"].iloc[first_future] == "0"


def test_last_origin_may_end_one_hour_after_the_panel(validation_panel, features):
    panel = validation_panel
    origin = len(panel.timestamps) - 1 - MAX_STEPS + 1  # el paso 337 cae una hora después del último dato
    frame = tft.window_frame(panel, features, np.array([0]), np.array([origin]), np.array([1.0]), with_target=False)
    assert len(frame) == tft.WINDOW
    with pytest.raises(ValueError, match="fuera del periodo"):
        tft.window_frame(panel, features, np.array([0]), np.array([origin + 1]), np.array([1.0]), with_target=False)


def test_inference_frame_hides_the_future(validation_panel, features):
    panel = validation_panel
    origin = panel.positions(forecast_grid(FOLD).origins)[0]
    args = (np.array([0]), np.array([origin]), np.array([1.0]))
    with_future = tft.window_frame(panel, features, *args, with_target=True)
    hidden = tft.window_frame(panel, features, *args, with_target=False)
    future = slice(tft.ENCODER_HOURS, None)
    assert (hidden["demand_ratio"].iloc[future] == 0).all() and (hidden["cl_ratio"].iloc[future] == 0).all()
    assert (with_future["demand_ratio"].iloc[future] > 0).any()
    pd.testing.assert_frame_equal(hidden.drop(columns=["demand_ratio", "cl_ratio"]),
                                  with_future.drop(columns=["demand_ratio", "cl_ratio"]))
    np.testing.assert_array_equal(hidden["demand_ratio"].iloc[:tft.ENCODER_HOURS],
                                  with_future["demand_ratio"].iloc[:tft.ENCODER_HOURS])


def test_changing_the_future_does_not_change_inference_frame(validation_panel, features):
    panel = validation_panel
    origin = panel.positions(forecast_grid(FOLD).origins)[0]
    args = (np.array([0]), np.array([origin]), np.array([1.0]))
    before = tft.window_frame(panel, features, *args, with_target=False)
    saved = panel.values["demand_kwh"].copy()
    panel.values["demand_kwh"][:, origin + 1:] += 100.0
    try:
        after = tft.window_frame(panel, features, *args, with_target=False)
    finally:
        panel.values["demand_kwh"][:] = saved
    pd.testing.assert_frame_equal(before, after)


def test_fit_origins_follow_the_lightgbm_early_stopping_split(validation_panel):
    panel = validation_panel
    train, val, cal, grid = tft.fit_origins(panel, FOLD, CONFIG)
    origin_pos = panel.positions(grid.origins)
    fit = np.flatnonzero(FOLD.fit_hours(panel.timestamps))
    # Calibración: los últimos val_days orígenes cuyo horizonte de 14 días cabe en el periodo de ajuste
    assert len(cal) == CONFIG.val_days and cal[-1] == len(grid.origins) - 1
    last_origin_date = grid.origins[-1].tz_convert("Australia/Sydney").tz_localize(None).normalize()
    assert last_origin_date == FOLD.fit_last_day - pd.Timedelta(days=13)
    # Ninguna hora de entrenamiento llega al primer origen de calibración (ni siquiera el paso 337)
    assert train.max() + MAX_STEPS <= origin_pos[cal[0]]
    assert train.min() - tft.SCALE_HOURS + 1 >= fit.min()
    # La parada temprana usa orígenes de calibración con la ventana de 337 horas dentro del ajuste
    assert set(val) <= set(origin_pos[cal]) and val.max() + MAX_STEPS <= fit.max()
    assert len(val) in (len(cal), len(cal) - 1)
    assert not set(train) & set(origin_pos[cal])


def test_calibration_set_stays_inside_the_fit_period(validation_panel):
    panel = validation_panel
    _, _, cal, grid = tft.fit_origins(panel, FOLD, CONFIG)
    cal_set = tft.calibration_set(panel, FOLD, grid, cal)
    n_origins = len(cal)
    assert cal_set["y_true"].shape == cal_set["mask"].shape == (len(panel.customers), n_origins, MAX_STEPS)
    assert cal_set["day"].shape == cal_set["in_horizon"].shape == (n_origins, MAX_STEPS)
    assert cal_set["day"].max() == 14 and cal_set["mask"].any()
    # Todas las horas que cuentan están en el periodo de ajuste: ninguna del año evaluado
    positions = panel.positions(grid.target_utc[cal][cal_set["in_horizon"]])
    assert FOLD.fit_hours(panel.timestamps)[positions].all()
    used = np.zeros(len(panel.timestamps), dtype=bool)
    for h, o in zip(*np.nonzero(cal_set["mask"].any(axis=2))):
        steps = cal_set["mask"][h, o]
        used[panel.positions(grid.target_utc[cal][o][steps])] = True
    assert FOLD.fit_hours(panel.timestamps)[used].all()


def test_sampled_windows_are_complete(validation_panel):
    panel = validation_panel
    rng = np.random.default_rng(0)
    train, _, _, _ = tft.fit_origins(panel, FOLD, CONFIG)
    customers, origins, scale = tft.sample_windows(panel, train, 5, CONFIG, rng)
    assert set(customers) == {0, 1} and np.isfinite(scale).all() and (scale > 0).all()
    assert all((customers == c).sum() <= 5 for c in (0, 1))
    for c, o in zip(customers, origins):
        assert panel.present[c, o - tft.SCALE_HOURS + 1: o + MAX_STEPS + 1].all()
    gap = np.flatnonzero(~panel.present[1])
    assert len(gap) == 24 and GAP_DAY  # el hogar 2 tiene un día sin datos: ninguna ventana lo incluye


def test_household_scale_is_mean_of_previous_28_days(validation_panel):
    panel = validation_panel
    origin = panel.positions(forecast_grid(FOLD).origins)[:2]
    scale = tft.household_scales(panel["demand_kwh"], origin)
    expected = np.nanmean(panel["demand_kwh"][0, origin[1] - 671: origin[1] + 1])
    assert scale[0, 1] == pytest.approx(expected)


# ── Prueba de humo con pytorch-forecasting ────────────────────────────


def test_smoke_train_and_predict(validation_panel, features, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("lightning")
    pytest.importorskip("pytorch_forecasting")
    config = tft.Config(hidden_size=8, attention_heads=1, hidden_continuous_size=4, batch_size=4, max_epochs=1,
                        val_days=20, windows_per_customer=3, val_windows_per_customer=1, min_scale_ratio=0.0,
                        predict_chunk=4, accelerator="cpu")
    panel, rng = validation_panel, np.random.default_rng(0)
    train_origins, val_origins, _, _ = tft.fit_origins(panel, FOLD, config)
    train_set = tft.sample_windows(panel, train_origins, 3, config, rng)
    val_set = tft.sample_windows(panel, val_origins, 1, config, rng)
    training = tft.make_dataset(tft.window_frame(panel, features, *train_set, with_target=True), config)
    validation = tft.make_dataset(tft.window_frame(panel, features, *val_set, with_target=True), config,
                                  template=training)
    model = tft.train(training, validation, config, tmp_path)

    customers, origins, scale = val_set
    frame = tft.window_frame(panel, features, customers, origins, scale, with_target=False)
    ratio = tft.predict_ratio(model, tft.make_dataset(frame, config, template=training), config)
    assert ratio.shape == (len(customers), MAX_STEPS, len(config.quantiles))
    assert np.isfinite(ratio).all()
