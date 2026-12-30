"""Pruebas de Chronos-2 con datos sintéticos. No descargan el modelo: usan uno falso o uno diminuto sin entrenar."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.evaluation.quantile_metrics import QUANTILES
from src.evaluation.runner import EvaluationContext
from src.evaluation.splits import MAX_STEPS, TEST, VALIDATION, evaluation_mask, forecast_grid, gather
from src.features.weather import weather_features
from src.models.chronos2_model import (VARIANTS, Config, _number, compare_with_threshold, covariate_table, evaluate_all,
                                       forecast, origin_inputs, pilot, reference_tables, results_markdown,
                                       subset_context, summary_row)
from src.models.lightgbm_model import subgrid

MODEL_QUANTILES = [0.01, *(round(0.05 * k, 2) for k in range(1, 20)), 0.99]


class FakePipeline:
    """Imita la salida de Chronos-2: cuantiles de una exponencial con la media de cada historia, desordenados."""
    quantiles = MODEL_QUANTILES

    def __init__(self):
        self.calls = 0

    def predict(self, inputs, prediction_length, batch_size):
        self.calls += 1
        levels = -np.log1p(-np.array(MODEL_QUANTILES))
        levels[[3, 4]] = levels[[4, 3]]  # dos cuantiles cruzados
        levels[0] = -0.1  # y uno negativo
        return [np.nanmean(item["target"]) * np.tile(levels[None, :, None], (1, 1, prediction_length))
                for item in inputs]


@pytest.fixture(scope="module")
def weather(validation_panel):
    stamps = validation_panel.timestamps
    return weather_features(pd.Series(15 + 10 * np.sin(np.arange(len(stamps)) / 24), index=stamps))


@pytest.fixture(scope="module")
def grid():
    return forecast_grid(VALIDATION)


@pytest.fixture(scope="module")
def context(validation_panel, grid):
    hours = np.broadcast_to(np.arange(2)[:, None, None], (2, *grid.day.shape)).astype("int8")
    return EvaluationContext(
        fold=VALIDATION, panel=validation_panel, grid=grid, y_true=gather(validation_panel, "demand_kwh", grid),
        mask=evaluation_mask(validation_panel, grid), scale=np.array([0.5, 0.6]), energy_scale=np.array([19.0, 20.0]),
        segments={"hogar": (hours, ["uno", "dos"]),
                  "primer_dia": ((grid.day == 1).astype("int8"), ["no", "sí"])})


def test_inputs_end_at_the_origin_and_never_include_future_demand(validation_panel, weather, grid):
    covariates = covariate_table(validation_panel, weather, "calendario_temperatura")
    position = validation_panel.positions(grid.origins)[60]
    inputs = origin_inputs(validation_panel, covariates, position, 500, grid.in_horizon[60])
    demand = validation_panel["demand_kwh"]
    assert len(inputs) == 2
    for row, item in enumerate(inputs):
        np.testing.assert_allclose(item["target"], demand[row, position - 499: position + 1], rtol=1e-6)
        assert set(item) == {"target", "past_covariates", "future_covariates"}
        assert set(item["future_covariates"]) == set(VARIANTS["calendario_temperatura"])
        assert all(len(v) == 500 for v in item["past_covariates"].values())
        assert all(len(v) == MAX_STEPS for v in item["future_covariates"].values())


def test_future_covariates_match_the_grid_in_every_origin(validation_panel, weather, grid):
    """También en los cambios de horario: la hora local de cada paso es la del ForecastGrid."""
    covariates = covariate_table(validation_panel, weather, "calendario_temperatura")
    for j, position in enumerate(validation_panel.positions(grid.origins)):
        future = origin_inputs(validation_panel, covariates, position, 48, grid.in_horizon[j])[0]["future_covariates"]
        use = grid.in_horizon[j]
        np.testing.assert_array_equal(future["hora_local"].astype(int)[use], grid.hora_local[j][use])
        expected = weather["temp"].reindex(pd.DatetimeIndex(grid.target_utc[j][use])).to_numpy()
        np.testing.assert_allclose(future["temp"][use], expected, rtol=1e-6)


def test_missing_weather_inside_the_horizon_is_an_error(validation_panel, weather, grid):
    covariates = covariate_table(validation_panel, weather.iloc[:-200], "calendario_temperatura")
    position = validation_panel.positions(grid.origins)[-1]
    with pytest.raises(ValueError, match="Falta la covariable"):
        origin_inputs(validation_panel, covariates, position, 48, grid.in_horizon[-1])


def test_forecast_is_sorted_non_negative_and_its_mean_is_not_the_median(validation_panel, weather, grid):
    small = subgrid(grid, np.array([0, 90, 200]))
    y_q, mean = forecast(FakePipeline(), validation_panel, small, weather, Config(context_hours=168))
    assert y_q.shape == (len(QUANTILES), 2, 3, MAX_STEPS) and y_q.dtype == np.float32
    inside = y_q[:, :, small.in_horizon]
    assert (inside >= 0).all() and (np.diff(inside, axis=0) >= 0).all()
    assert np.isnan(y_q[:, :, ~small.in_horizon]).all() and np.isnan(mean[:, ~small.in_horizon]).all()
    demand, position = validation_panel["demand_kwh"], validation_panel.positions(small.origins)[1]
    level = np.nanmean(demand[0, position - 167: position + 1])
    assert mean[0, 1, 0] == pytest.approx(level, rel=0.03)  # la media de una exponencial
    assert y_q[3, 0, 1, 0] == pytest.approx(level * np.log(2), rel=1e-4)  # y su mediana, un 31 % menor


def test_forecast_resumes_from_disk_and_repairs_broken_files(validation_panel, weather, grid, tmp_path):
    small, config, pipeline = subgrid(grid, np.arange(4)), Config(context_hours=168), FakePipeline()
    first = forecast(pipeline, validation_panel, small, weather, config, tmp_path)
    assert pipeline.calls == 4
    files = sorted(tmp_path.rglob("origen_*.npy"))
    assert [f.name for f in files][:2] == ["origen_20110701.npy", "origen_20110702.npy"]
    files[2].write_bytes(files[2].read_bytes()[:1000])

    again = forecast(pipeline, validation_panel, small, weather, config, tmp_path)
    assert pipeline.calls == 5  # solo el archivo roto
    np.testing.assert_array_equal(first[0], again[0])
    np.testing.assert_array_equal(first[1], again[1])

    def must_not_load():
        raise AssertionError("No debería cargar el modelo")

    forecast(must_not_load, validation_panel, small, weather, config, tmp_path)
    forecast(pipeline, validation_panel, small, weather, dataclasses.replace(config, variant="calendario"), tmp_path)
    assert pipeline.calls == 9  # otra configuración no reutiliza esos archivos


def test_subset_context_keeps_everything_aligned(context):
    customers, origins = np.array([1]), np.arange(0, 353, 8)
    small = subset_context(context, customers, origins)
    np.testing.assert_array_equal(small.y_true, gather(small.panel, "demand_kwh", small.grid))
    assert small.mask.shape == small.y_true.shape == (1, 45, MAX_STEPS)
    assert small.segments["hogar"][0].min() == 1 and small.segments["primer_dia"][0].shape == (45, MAX_STEPS)
    assert small.scale.tolist() == [0.6] and small.energy_scale.tolist() == [20.0]


def test_threshold_of_the_reference_against_itself(context):
    reference = reference_tables(context)
    table = compare_with_threshold(reference, reference)
    assert table.index.tolist() == list(range(1, 15))
    assert not table["pasa_puntual"].any() and not table["pasa_pinball"].any()  # hay que mejorar, no igualar
    better = {**reference, "media_por_dia": reference["media_por_dia"].assign(
        mase_mediana=lambda t: t["mase_mediana"] * 0.9, sesgo_mediana=[1.0] * 13 + [-2.5])}
    passes = compare_with_threshold(better, reference)["pasa_puntual"]
    assert passes.iloc[:13].all() and not passes.iloc[13]
    assert summary_row(better, reference)["dias_pasa_puntual"] == 13


def test_pilot_rejects_the_test_fold(context):
    with pytest.raises(ValueError, match="solo con el pliegue de validación"):
        pilot(dataclasses.replace(context, fold=TEST))


def test_results_rows(context, validation_panel, weather, grid):
    y_q, mean = forecast(FakePipeline(), validation_panel, grid, weather, Config(context_hours=168))
    tables = evaluate_all(context, y_q, mean)
    values = ["laborable", "sábado", "domingo", "festivo", "verano", "otoño", "invierno", "primavera"]
    index = [("tipo_dia", v) for v in values[:4]] + [("estacion", v) for v in values[4:]]
    index += [(name, "sí") for name in ("navidad", "calor", "casa_vacia")]
    tables["media_por_segmento"] = pd.DataFrame({"mase_mediana": 0.8, "sesgo_total": -1.0},
                                                index=pd.MultiIndex.from_tuples(index))
    text = results_markdown({"chronos2": tables, "chronos2_cqr": tables, "referencias": reference_tables(context)})
    assert "| Chronos-2 con CQR | 80 % |" in text and text.count("| 14 |") == 1
    assert "−1,0" in text


def test_number_format():
    assert _number(0.814, 2) == "0,81"
    assert _number(-1.26, 1, True, " %") == "−1,3 %"
    assert _number(0.12, 1, True, " %") == "+0,1 %"
    assert _number(-0.01, 1, True, " %") == "0,0 %"


def test_unknown_variant():
    with pytest.raises(ValueError, match="Variante desconocida"):
        Config(variant="otra")


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_real_library_with_a_tiny_untrained_model(variant, validation_panel, weather, grid):
    """La librería acepta las entradas, con huecos en la historia, y devuelve un pronóstico por hogar y en su orden."""
    torch = pytest.importorskip("torch")
    chronos2 = pytest.importorskip("chronos.chronos2")
    torch.manual_seed(0)
    settings = dict(context_length=512, output_patch_size=16, input_patch_size=16, input_patch_stride=16,
                    quantiles=MODEL_QUANTILES, use_reg_token=True, use_arcsinh=True, max_output_patches=64)
    core = chronos2.Chronos2CoreConfig(d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2, chronos_config=settings)
    pipeline = chronos2.Chronos2Pipeline(chronos2.Chronos2Model(core).eval())

    # El origen del 20 de diciembre tiene el hueco del hogar 2 (10 de diciembre) en su historia
    small = subgrid(grid, np.array([(pd.Timestamp("2011-12-20") - pd.Timestamp("2011-07-01")).days]))
    config = Config(variant=variant, context_hours=480)
    y_q, mean = forecast(pipeline, validation_panel, small, weather, config)
    assert np.isfinite(y_q[:, :, small.in_horizon]).all() and np.isfinite(mean[:, small.in_horizon]).all()
    # Con lotes de un hogar sale lo mismo: ni el orden ni los demás hogares del lote influyen
    one_by_one, _ = forecast(pipeline, validation_panel, small, weather, dataclasses.replace(config, batch_size=1))
    np.testing.assert_allclose(y_q, one_by_one, rtol=1e-3, atol=1e-5)
