import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.splits import local_midnight_utc
from src.features.calendar import LOCAL_TZ, hour_start_local, local_date
from src.features.weather import WEATHER_FEATURES, weather_features
from src.generation.pv import specific_yield, validate_weather
from src.scenarios.clearness import clear_sky
from src.scenarios.ensemble import (
    ENSEMBLE_URL, EXPECTED_UNITS, LAT, LON, MEMBERS, MODEL, VARIABLES,
    download_ensemble, fetch_ensemble, member_key, member_temperature, member_weather,
    parse_ensemble, read_ensemble, request_params, save_raw, select_horizon,
)

UNITS = {
    "temperature_2m": "°C",
    "cloud_cover": "%",
    "shortwave_radiation": "W/m²",
    "direct_normal_irradiance": "W/m²",
    "diffuse_radiation": "W/m²",
    "wind_speed_10m": "m/s",
}


def make_payload(start="2026-09-27", days=15):
    """Respuesta sintética del ensemble con 51 miembros y días locales completos."""
    first = local_midnight_utc([pd.Timestamp(start)])[0]
    last = local_midnight_utc([pd.Timestamp(start) + pd.Timedelta(days=days)])[0]
    starts = pd.date_range(first, last, freq="h", inclusive="left")
    times = starts + pd.Timedelta(hours=1)
    sky = clear_sky(times)
    hours = np.asarray(hour_start_local(times).hour, dtype=float)
    factors = np.linspace(0.60, 0.95, len(MEMBERS))
    values = {variable: [] for variable in VARIABLES}
    for factor in factors:
        values["temperature_2m"].append(18 + 12 * (factor - 0.6) + 5 * np.sin(2 * np.pi * (hours - 9) / 24))
        values["cloud_cover"].append(np.full(len(hours), 100 * (1 - factor)))
        values["shortwave_radiation"].append(factor * sky["ghi"].to_numpy())
        values["direct_normal_irradiance"].append(factor * sky["dni"].to_numpy())
        values["diffuse_radiation"].append(factor * sky["dhi"].to_numpy())
        values["wind_speed_10m"].append(2 + 3 * factor + 0.5 * np.sin(2 * np.pi * hours / 24))

    payload = {
        "latitude": LAT, "longitude": LON, "elevation": 86.0,
        "timezone": LOCAL_TZ, "timezone_abbreviation": "GMT+11",
        "hourly_units": {"time": "unixtime"},
        "hourly": {"time": [int(stamp.timestamp()) for stamp in starts]},
    }
    for row, member in enumerate(MEMBERS):
        for variable in VARIABLES:
            key = member_key(variable, member)
            payload["hourly_units"][key] = UNITS[variable]
            payload["hourly"][key] = np.asarray(values[variable][row], dtype=float).tolist()
    return payload


@pytest.fixture(scope="module")
def payload():
    return make_payload()


class FakeResponse:
    def __init__(self, status_code, payload=None, text=""):
        self.status_code = status_code
        self.payload = payload
        self.text = text

    def json(self):
        if self.payload is None:
            raise ValueError("sin JSON")
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise AssertionError("raise_for_status no debe llamarse en respuestas de error")


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append((url, dict(params), timeout))
        return self.responses.pop(0)


def test_parse_members_times_and_metadata(payload):
    forecast = parse_ensemble(payload, source="memoria")
    assert forecast.model == MODEL
    assert forecast.members == ("control", *(f"member{i:02d}" for i in range(1, 51)))
    assert len(forecast.members) == 51
    assert forecast.source == "memoria"
    assert forecast.latitude == pytest.approx(LAT)
    assert forecast.longitude == pytest.approx(LON)
    assert forecast.elevation == pytest.approx(86.0)
    assert forecast.units == {variable: UNITS[variable] for variable in VARIABLES}

    starts = pd.to_datetime(payload["hourly"]["time"], unit="s", utc=True)
    assert str(forecast.times.tz) == "UTC"
    assert forecast.times[0] == starts[0] + pd.Timedelta(hours=1)
    assert forecast.times[-1] == starts[-1] + pd.Timedelta(hours=1)
    assert len(forecast.times) == len(starts) == 359
    assert (forecast.times[1:] - forecast.times[:-1] == pd.Timedelta(hours=1)).all()
    assert local_date(forecast.times[:1])[0] == pd.Timestamp("2026-09-27")

    for variable in VARIABLES:
        assert forecast.data[variable].shape == (51, 359)
    assert np.allclose(forecast.data["shortwave_radiation"][0], payload["hourly"]["shortwave_radiation"])
    assert np.allclose(forecast.data["temperature_2m"][1], payload["hourly"]["temperature_2m_member01"])
    assert np.allclose(forecast.data["wind_speed_10m"][-1], payload["hourly"]["wind_speed_10m_member50"])


@pytest.mark.parametrize("unit", [None, "km/h"])
def test_parse_checks_units(payload, unit):
    data = copy.deepcopy(payload)
    data["hourly_units"]["wind_speed_10m"] = unit
    with pytest.raises(ValueError, match="Unidad inesperada para wind_speed_10m"):
        parse_ensemble(data)


def test_parse_rejects_missing_unexpected_or_truncated_series(payload):
    data = copy.deepcopy(payload)
    del data["hourly"]["shortwave_radiation_member37"]
    with pytest.raises(ValueError, match="Faltan miembros de shortwave_radiation"):
        parse_ensemble(data)

    data = copy.deepcopy(payload)
    data["hourly"]["temperature_2m_member51"] = data["hourly"]["temperature_2m"].copy()
    with pytest.raises(ValueError, match="Miembros inesperados de temperature_2m"):
        parse_ensemble(data)

    data = copy.deepcopy(payload)
    data["hourly"]["cloud_cover_member10"] = data["hourly"]["cloud_cover_member10"][:-1]
    with pytest.raises(ValueError, match="cloud_cover_member10 debe ser una lista de 359"):
        parse_ensemble(data)

    data = copy.deepcopy(payload)
    data["hourly"]["temperature_2m_member01"][5] = "no numérico"
    with pytest.raises(ValueError, match="Valores no numéricos"):
        parse_ensemble(data)


def test_parse_rejects_bad_times_values_and_response(payload):
    data = copy.deepcopy(payload)
    data["hourly"]["time"][10] = data["hourly"]["time"][9]
    with pytest.raises(ValueError, match="repetidos o desordenados"):
        parse_ensemble(data)

    data = copy.deepcopy(payload)
    data["hourly"]["time"][10:] = [stamp + 3600 for stamp in data["hourly"]["time"][10:]]
    with pytest.raises(ValueError, match="horas consecutivas"):
        parse_ensemble(data)

    data = copy.deepcopy(payload)
    data["hourly"]["shortwave_radiation_member02"][20] = -5.0
    with pytest.raises(ValueError, match="no puede ser negativo"):
        parse_ensemble(data)

    data = copy.deepcopy(payload)
    data["hourly"]["cloud_cover"][20] = 120.0
    with pytest.raises(ValueError, match="entre 0 y 100"):
        parse_ensemble(data)

    data = copy.deepcopy(payload)
    data["hourly"]["temperature_2m_member01"][20] = float("inf")
    with pytest.raises(ValueError, match="no finitos"):
        parse_ensemble(data)

    with pytest.raises(ValueError, match="Respuesta inesperada del ensemble: bad request"):
        parse_ensemble({"reason": "bad request"})


def test_nan_is_allowed_only_outside_the_selected_horizon(payload):
    data = copy.deepcopy(payload)
    data["hourly"]["shortwave_radiation_member05"][-1] = None  # último día, fuera del horizonte de 14
    forecast = parse_ensemble(data)
    horizon = forecast.horizon()
    assert len(horizon.times) == 335
    assert np.isfinite(horizon.data["shortwave_radiation"]).all()

    data = copy.deepcopy(payload)
    data["hourly"]["shortwave_radiation_member05"][50] = None
    forecast = parse_ensemble(data)
    with pytest.raises(ValueError, match="finitos"):
        forecast.horizon()
    with pytest.raises(ValueError, match="finitos"):
        member_weather(forecast, "member05")


def test_horizon_14_days_covers_local_days_and_dst_start(payload):
    forecast = parse_ensemble(payload)
    horizon = forecast.horizon()
    days = pd.DatetimeIndex(local_date(horizon.times))
    counts = pd.Series(days).value_counts()

    assert len(horizon.times) == 335
    assert len(counts) == 14
    assert days[0] == pd.Timestamp("2026-09-27")
    assert days[-1] == pd.Timestamp("2026-10-10")
    assert counts[pd.Timestamp("2026-10-04")] == 23  # empieza el horario de verano
    assert counts.drop(pd.Timestamp("2026-10-04")).eq(24).all()
    assert horizon.times[0] == forecast.times[0] and horizon.times[-1] == forecast.times[334]
    assert horizon.data["temperature_2m"].shape == (51, 335)
    assert forecast.data["temperature_2m"].shape == (51, 359)

    shifted = forecast.horizon("2026-09-28", 14)
    assert len(shifted.times) == 335
    assert local_date(shifted.times[:1])[0] == pd.Timestamp("2026-09-28")
    assert len(pd.DatetimeIndex(local_date(shifted.times)).unique()) == 14

    plain = parse_ensemble(make_payload("2026-10-05")).horizon()
    assert len(plain.times) == 336
    assert len(pd.DatetimeIndex(local_date(plain.times)).unique()) == 14


def test_horizon_14_days_handles_dst_end():
    forecast = parse_ensemble(make_payload("2027-03-28"))
    horizon = forecast.horizon()
    days = pd.DatetimeIndex(local_date(horizon.times))
    assert len(horizon.times) == 337
    assert pd.Series(days).value_counts()[pd.Timestamp("2027-04-04")] == 25
    assert len(days.unique()) == 14


def test_horizon_rejects_bad_arguments_and_incomplete_days(payload):
    forecast = parse_ensemble(payload)
    with pytest.raises(ValueError, match="entero positivo"):
        select_horizon(forecast, days=0)
    with pytest.raises(ValueError, match="entero positivo"):
        select_horizon(forecast, days=True)
    with pytest.raises(ValueError, match="sin zona horaria"):
        select_horizon(forecast, pd.Timestamp("2026-09-27", tz="UTC"))
    with pytest.raises(ValueError, match="no cubre los días locales"):
        select_horizon(forecast, "2026-10-12", 14)
    with pytest.raises(ValueError, match="no cubre los días locales"):
        select_horizon(forecast, days=16)

    data = copy.deepcopy(payload)
    data["hourly"]["time"] = data["hourly"]["time"][5:]
    for variable in VARIABLES:
        for member in MEMBERS:
            key = member_key(variable, member)
            data["hourly"][key] = data["hourly"][key][5:]
    partial = parse_ensemble(data)
    with pytest.raises(ValueError, match="Día local incompleto"):
        partial.horizon()


def test_member_weather_is_ready_for_pvlib(payload):
    horizon = parse_ensemble(payload).horizon()
    weather = member_weather(horizon, "member17")
    assert list(weather.columns) == [
        "temperature_2m", "shortwave_radiation", "direct_normal_irradiance",
        "diffuse_radiation", "wind_speed_10m_ms",
    ]
    assert weather.index.equals(horizon.times)
    assert weather.index.name == "time"
    assert np.allclose(weather["wind_speed_10m_ms"], horizon.data["wind_speed_10m"][17])
    validate_weather(weather)

    yield_ = specific_yield(weather)
    assert len(yield_) == len(weather)
    assert np.isfinite(yield_).all() and (yield_ >= 0).all()
    night = weather["shortwave_radiation"] == 0
    assert night.sum() > 0 and (yield_[night] == 0).all()
    assert yield_[~night].max() > 0

    other = specific_yield(member_weather(horizon, "member40"))
    assert other.sum() > yield_.sum()

    with pytest.raises(ValueError, match="Miembro desconocido"):
        member_weather(horizon, "member51")
    with pytest.raises(ValueError, match="Miembro desconocido"):
        member_temperature(horizon, "media")


def test_member_temperature_feeds_demand_features_with_previous_week(payload):
    horizon = parse_ensemble(payload).horizon()
    temperature = member_temperature(horizon, "member23")
    assert temperature.name == "temperature_2m"
    assert temperature.index.equals(horizon.times)
    assert len(temperature) == 335

    origin = horizon.times[0] - pd.Timedelta(hours=1)
    history_index = pd.date_range(origin - pd.Timedelta(hours=167), origin, freq="h")
    history = pd.Series(
        17 + 4 * np.sin(2 * np.pi * np.arange(len(history_index)) / 24),
        index=history_index, name="temperature_2m",
    )
    features = weather_features(pd.concat([history, temperature]))
    horizon_index = horizon.times.tz_convert(None)
    features = features.reindex(horizon_index)
    assert list(features.columns) == [*WEATHER_FEATURES, "temp_media_168h"]
    assert len(features) == len(horizon.times)
    assert np.isfinite(features.to_numpy()).all()

    other = weather_features(pd.concat([history, member_temperature(horizon, "member40")])).reindex(horizon_index)
    assert np.isfinite(other.to_numpy()).all()
    assert not np.allclose(features["temp"], other["temp"])


def test_fetch_ensemble_sends_params_and_retries(payload):
    session = FakeSession([FakeResponse(429), FakeResponse(500), FakeResponse(200, payload)])
    waits = []
    result = fetch_ensemble(session=session, timeout=30, retries=5, sleep=waits.append)
    assert result == payload
    assert len(session.calls) == 3
    url, params, timeout = session.calls[0]
    assert url == ENSEMBLE_URL and timeout == 30
    assert params == request_params()
    assert params["models"] == "ecmwf_ifs025"
    assert params["forecast_days"] == 15
    assert params["timezone"] == "Australia/Sydney"
    assert params["timeformat"] == "unixtime"
    assert params["wind_speed_unit"] == "ms"
    assert params["hourly"].split(",") == list(VARIABLES)
    assert waits == [10, 20]


def test_fetch_ensemble_reports_rejections_invalid_json_and_exhausted_retries():
    waits = []
    session = FakeSession([FakeResponse(400, {"reason": "modelo no disponible"}, "bad")])
    with pytest.raises(RuntimeError, match="modelo no disponible"):
        fetch_ensemble(session=session, sleep=waits.append)
    assert len(session.calls) == 1 and waits == []

    session = FakeSession([FakeResponse(429)] * 3)
    with pytest.raises(RuntimeError, match="tras 3 intentos"):
        fetch_ensemble(session=session, retries=3, sleep=waits.append)
    assert len(session.calls) == 3 and waits == [10, 20]

    with pytest.raises(RuntimeError, match="JSON válido"):
        fetch_ensemble(session=FakeSession([FakeResponse(200)]))
    with pytest.raises(RuntimeError, match="Respuesta inesperada"):
        fetch_ensemble(session=FakeSession([FakeResponse(200, {"reason": "sin hourly"})]))
    with pytest.raises(ValueError, match="retries"):
        fetch_ensemble(session=FakeSession([]), retries=0)


def test_download_saves_raw_and_refuses_to_overwrite(tmp_path, payload):
    session = FakeSession([FakeResponse(200, payload)])
    when = pd.Timestamp("2026-12-27 05:10:00", tz="UTC")
    path, forecast = download_ensemble(
        directory=tmp_path, session=session, when=when, sleep=lambda _: None,
    )
    assert path == tmp_path / "ecmwf_ifs025_20261227T051000Z.json"
    assert path.is_file()
    with path.open(encoding="utf-8") as handle:
        assert json.load(handle) == payload
    assert forecast.source == str(path)
    assert np.array_equal(forecast.data["temperature_2m"], parse_ensemble(payload).data["temperature_2m"])

    reread = read_ensemble(path)
    assert reread.source == str(path)
    assert np.array_equal(reread.data["shortwave_radiation"], forecast.data["shortwave_radiation"])

    calls = len(session.calls)
    with pytest.raises(FileExistsError, match="ya existe"):
        download_ensemble(directory=tmp_path, session=session, when=when)
    assert len(session.calls) == calls
    with pytest.raises(FileExistsError, match="ya existe"):
        save_raw(payload, path)
    with pytest.raises(FileNotFoundError, match="No se encontró"):
        read_ensemble(tmp_path / "no_existe.json")

    explicit = tmp_path / "subcarpeta" / "otra.json"
    path2, _ = download_ensemble(
        explicit, session=FakeSession([FakeResponse(200, payload)]), sleep=lambda _: None,
    )
    assert path2 == explicit and explicit.is_file()


def test_expected_units_are_declared_for_all_variables():
    assert set(VARIABLES) == set(EXPECTED_UNITS) == set(UNITS)
