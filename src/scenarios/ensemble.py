"""Lector del ensemble de ECMWF de Open-Meteo para horizontes de hasta 15 días (G11).

Una petición devuelve 51 miembros horarios (el control y los 50 perturbados) de temperatura,
nubosidad, irradiancia global, directa normal, difusa y viento. El lector:

- Descarga y guarda la respuesta bruta, porque Open-Meteo sustituye cada previsión por la siguiente.
- Convierte las épocas Unix de Open-Meteo (inicio de hora) al índice UTC de final de hora del
  proyecto, con la misma convención que ERA5, ForecastGrid y pvlib.
- Devuelve el horizonte de 14 días locales completos, con días de 23, 24 o 25 horas.
- Prepara el clima de cada miembro para specific_yield y su temperatura para weather_features.

Ejecutar la descarga con ``python -m scripts.03_download_ensemble``.
"""
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.evaluation.splits import HORIZON_DAYS, local_midnight_utc
from src.features.calendar import LOCAL_TZ, local_date

ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
MODEL = "ecmwf_ifs025"
LAT, LON = -33.8688, 151.2093  # Sydney CBD, mismo punto que ERA5
FORECAST_DAYS = 15
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "weather" / "ensemble"

VARIABLES = (
    "temperature_2m",
    "cloud_cover",
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
    "wind_speed_10m",
)
MEMBERS = ("control",) + tuple(f"member{i:02d}" for i in range(1, 51))
EXPECTED_UNITS = {
    "temperature_2m": ("°C",),
    "cloud_cover": ("%",),
    "shortwave_radiation": ("W/m²", "W/m2"),
    "direct_normal_irradiance": ("W/m²", "W/m2"),
    "diffuse_radiation": ("W/m²", "W/m2"),
    "wind_speed_10m": ("m/s",),
}
NONNEGATIVE = (
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
    "wind_speed_10m",
)
PV_COLUMNS = {
    "temperature_2m": "temperature_2m",
    "shortwave_radiation": "shortwave_radiation",
    "direct_normal_irradiance": "direct_normal_irradiance",
    "diffuse_radiation": "diffuse_radiation",
    "wind_speed_10m": "wind_speed_10m_ms",
}


@dataclass(frozen=True)
class EnsembleForecast:
    """Previsión por miembros del ensemble, con las horas indexadas al final de cada hora UTC."""
    model: str
    members: tuple[str, ...]
    times: pd.DatetimeIndex
    data: dict[str, np.ndarray]  # variable -> (miembros, horas), en las unidades de `units`
    units: dict[str, str]
    latitude: float
    longitude: float
    elevation: float | None = None
    source: str | None = None

    def horizon(self, start=None, days=HORIZON_DAYS):
        """Recorta los días locales completos que empiezan en `start` (por defecto, el primero)."""
        return select_horizon(self, start, days)


def member_key(variable, member):
    """Nombre de la variable en la respuesta JSON para un miembro."""
    return variable if member == "control" else f"{variable}_{member}"


def request_params(forecast_days=FORECAST_DAYS):
    """Parámetros de la petición al endpoint de ensemble de Open-Meteo."""
    return {
        "latitude": LAT,
        "longitude": LON,
        "hourly": ",".join(VARIABLES),
        "models": MODEL,
        "forecast_days": forecast_days,
        "timezone": LOCAL_TZ,
        "timeformat": "unixtime",
        "wind_speed_unit": "ms",
    }


def _check_values(values, variable, *, allow_nan):
    """Comprueba valores finitos (o solo descarta NaN si se permite) y sus límites físicos."""
    bad = ~np.isfinite(values) if not allow_nan else np.isinf(values)
    if bad.any():
        kind = "no finitos" if allow_nan else "finitos"
        raise ValueError(f"Hay valores {kind} en {variable}")
    finite = values[np.isfinite(values)]
    if variable in NONNEGATIVE and (finite < 0).any():
        raise ValueError(f"{variable} no puede ser negativo")
    if variable == "cloud_cover" and ((finite < 0) | (finite > 100)).any():
        raise ValueError("cloud_cover debe estar entre 0 y 100")


def _check_complete(forecast):
    """Exige valores finitos y válidos en todo el tramo del objeto."""
    expected_shape = (len(forecast.members), len(forecast.times))
    for variable, values in forecast.data.items():
        if values.shape != expected_shape:
            raise ValueError(f"Forma inesperada de {variable}: {values.shape}, se esperaba {expected_shape}")
        _check_values(values, variable, allow_nan=False)


def _parse_times(raw):
    """Épocas Unix de inicio de hora -> índice UTC de final de hora."""
    try:
        starts = pd.to_datetime(raw, unit="s", utc=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("Los tiempos del ensemble deben ser épocas Unix en segundos") from exc
    starts = pd.DatetimeIndex(starts)
    if len(starts) == 0:
        raise ValueError("La respuesta del ensemble no contiene horas")
    if starts.has_duplicates or not starts.is_monotonic_increasing:
        raise ValueError("Los tiempos del ensemble están repetidos o desordenados")
    if len(starts) > 1 and not (starts[1:] - starts[:-1] == pd.Timedelta(hours=1)).all():
        raise ValueError("Los tiempos del ensemble no son horas consecutivas")
    times = (starts.as_unit("ns") + pd.Timedelta(hours=1)).rename(None)
    return times


def parse_ensemble(payload, source=None):
    """Convierte una respuesta JSON del ensemble en EnsembleForecast.

    Admite NaN en días que no se vayan a usar, pero rechaza series ausentes, longitudes distintas,
    unidades incorrectas, infinitos y valores fuera de rango. select_horizon exige que el tramo
    elegido esté completo.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("hourly"), dict):
        reason = payload.get("reason") if isinstance(payload, dict) else payload
        raise ValueError(f"Respuesta inesperada del ensemble: {reason}")

    hourly = payload["hourly"]
    if "time" not in hourly:
        raise ValueError("La respuesta del ensemble no contiene 'time'")
    times = _parse_times(hourly["time"])
    n_hours = len(times)

    units_payload = payload.get("hourly_units")
    if not isinstance(units_payload, dict):
        raise ValueError("La respuesta del ensemble no contiene 'hourly_units'")
    units = {}
    for variable in VARIABLES:
        unit = units_payload.get(variable)
        if unit not in EXPECTED_UNITS[variable]:
            raise ValueError(f"Unidad inesperada para {variable}: {unit!r}. Se esperaba {EXPECTED_UNITS[variable]}")
        units[variable] = unit

    data = {}
    for variable in VARIABLES:
        expected = [member_key(variable, member) for member in MEMBERS]
        missing = [key for key in expected if key not in hourly]
        if missing:
            raise ValueError(f"Faltan miembros de {variable}: {', '.join(missing[:5])}")
        prefix = f"{variable}_member"
        unexpected = sorted(key for key in hourly if key.startswith(prefix) and key not in expected)
        if unexpected:
            raise ValueError(f"Miembros inesperados de {variable}: {', '.join(unexpected[:5])}")

        rows = []
        for key in expected:
            raw = hourly[key]
            if not isinstance(raw, list) or len(raw) != n_hours:
                raise ValueError(f"{key} debe ser una lista de {n_hours} valores horarios")
            try:
                values = np.asarray(raw, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Valores no numéricos en {key}") from exc
            if values.ndim != 1:
                raise ValueError(f"{key} debe contener valores escalares")
            _check_values(values, variable, allow_nan=True)
            rows.append(values)
        data[variable] = np.asarray(rows, dtype="float32")

    def number(name, default):
        value = payload.get(name, default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    return EnsembleForecast(
        model=MODEL,
        members=MEMBERS,
        times=times,
        data=data,
        units=units,
        latitude=number("latitude", LAT),
        longitude=number("longitude", LON),
        elevation=number("elevation", np.nan),
        source=source,
    )


def select_horizon(forecast, start=None, days=HORIZON_DAYS):
    """Recorta `days` días locales completos desde `start` (por defecto, el primer día disponible)."""
    if isinstance(days, bool) or not isinstance(days, (int, np.integer)) or days <= 0:
        raise ValueError("days debe ser un entero positivo")
    days = int(days)
    available = pd.DatetimeIndex(local_date(forecast.times)).unique().sort_values()
    if len(available) == 0:
        raise ValueError("El ensemble no contiene días locales")

    if start is None:
        start = available[0]
    else:
        start = pd.Timestamp(start)
        if start.tzinfo is not None:
            raise ValueError("start debe ser un día local sin zona horaria")
        start = start.normalize()
    end = start + pd.Timedelta(days=days)
    requested = pd.date_range(start, periods=days, freq="D")
    missing = requested.difference(available)
    if len(missing):
        raise ValueError(f"El ensemble no cubre los días locales: {', '.join(str(day.date()) for day in missing[:3])}")

    day_of_hour = pd.DatetimeIndex(local_date(forecast.times))
    inside = np.asarray((day_of_hour >= start) & (day_of_hour < end))
    selected_times = forecast.times[inside]
    selected_days = day_of_hour[inside]
    counts = pd.Series(selected_days).value_counts()
    boundaries = local_midnight_utc(pd.date_range(start, periods=days + 1, freq="D"))
    expected = ((boundaries[1:] - boundaries[:-1]) / pd.Timedelta(hours=1)).astype(int)
    for day, n_hours in zip(requested, expected):
        if counts.get(day, 0) != n_hours:
            raise ValueError(f"Día local incompleto en el ensemble: {day.date()} "
                             f"({counts.get(day, 0)} de {n_hours} horas)")

    result = replace(
        forecast,
        times=selected_times,
        data={variable: values[:, inside] for variable, values in forecast.data.items()},
    )
    _check_complete(result)
    return result


def _member_row(forecast, member):
    if member not in forecast.members:
        raise ValueError(f"Miembro desconocido: {member!r}. Use 'control' o 'member01' a 'member50'")
    return forecast.members.index(member)


def member_weather(forecast, member):
    """Clima de un miembro listo para pvlib y specific_yield (índice UTC de final de hora)."""
    row = _member_row(forecast, member)
    _check_complete(forecast)
    columns = {name: forecast.data[source][row] for source, name in PV_COLUMNS.items()}
    return pd.DataFrame(columns, index=forecast.times.rename("time"))


def member_temperature(forecast, member):
    """Temperatura horaria de un miembro, para concatenarla con la historia y llamar a weather_features."""
    row = _member_row(forecast, member)
    _check_complete(forecast)
    return pd.Series(forecast.data["temperature_2m"][row], index=forecast.times, name="temperature_2m")


def fetch_ensemble(*, session=None, timeout=60, retries=5, sleep=time.sleep):
    """Descarga la respuesta bruta del ensemble con reintentos ante límite de tasa o fallos del servidor."""
    if retries < 1:
        raise ValueError("retries debe ser al menos 1")
    session = requests if session is None else session
    params = request_params()
    for attempt in range(retries):
        resp = session.get(ENSEMBLE_URL, params=params, timeout=timeout)
        status = resp.status_code
        if 400 <= status < 500 and status != 429:
            try:
                reason = resp.json().get("reason", resp.text)
            except (ValueError, AttributeError):
                reason = getattr(resp, "text", "")
            raise RuntimeError(f"Petición rechazada por Open-Meteo ({status}): {reason}")
        if status == 429 or status >= 500:
            if attempt + 1 < retries:
                sleep(10 * (attempt + 1))
                continue
            raise RuntimeError(f"Sin respuesta válida de Open-Meteo tras {retries} intentos (HTTP {status})")
        resp.raise_for_status()
        try:
            payload = resp.json()
        except ValueError as exc:
            raise RuntimeError("Open-Meteo no devolvió JSON válido") from exc
        if not isinstance(payload, dict) or "hourly" not in payload:
            reason = payload.get("reason") if isinstance(payload, dict) else payload
            raise RuntimeError(f"Respuesta inesperada de Open-Meteo: {reason}")
        return payload


def default_raw_path(directory=RAW_DIR, when=None):
    """Ruta del JSON bruto con modelo y marca UTC, para no sobrescribir previsiones anteriores."""
    stamp = pd.Timestamp.now(tz="UTC") if when is None else pd.Timestamp(when)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return Path(directory) / f"{MODEL}_{stamp.strftime('%Y%m%dT%H%M%SZ')}.json"


def save_raw(payload, path, overwrite=False):
    """Guarda la respuesta bruta; por defecto no sobrescribe un archivo existente."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"El archivo ya existe: {path}. Use overwrite=True o elija otra ruta")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def read_raw(path):
    """Lee un JSON bruto guardado por save_raw o por scripts/03_download_ensemble.py."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró {path}. Ejecutar antes: python -m scripts.03_download_ensemble")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_ensemble(path):
    """Lee un JSON bruto del ensemble y devuelve su EnsembleForecast."""
    path = Path(path)
    return parse_ensemble(read_raw(path), source=str(path))


def download_ensemble(path=None, *, directory=RAW_DIR, session=None, when=None, retries=5,
                      timeout=60, sleep=time.sleep):
    """Descarga, valida, guarda el JSON bruto y devuelve (ruta, EnsembleForecast).

    No sobrescribe: si la ruta ya existe, falla antes de pedir la previsión.
    """
    target = Path(path) if path is not None else default_raw_path(directory, when)
    if target.exists():
        raise FileExistsError(f"El archivo ya existe: {target}. Use otra ruta")
    payload = fetch_ensemble(session=session, timeout=timeout, retries=retries, sleep=sleep)
    forecast = parse_ensemble(payload)
    save_raw(payload, target)
    return target, replace(forecast, source=str(target))
