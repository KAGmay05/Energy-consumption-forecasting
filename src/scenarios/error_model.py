"""Modelo del error de pronóstico en el espacio normal (docs/data/gaps.md, G9 y G10).

Cada variable diaria (índice de claridad y temperatura media) se pasa a puntuaciones normales con
su climatología de cada mes. En ese espacio, un pronóstico con antelación k y la verdad (ERA5) tienen
correlación rho_k, y el error tiene memoria de un día al siguiente (phi). Los parámetros salen de
pronósticos archivados de 2025 en adelante y la climatología, de ERA5 de 1991 a junio de 2010, así que
ningún periodo de los pliegues interviene en el ajuste.

Ejecutar con ``python -m src.scenarios.error_model`` para ajustar y guardar los parámetros.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from src.scenarios.clearness import clear_sky, daily_clearness
from src.scenarios.forecast_error import (
    ERA5_PATH, LEADS, WEATHER_DIR, archive_path, daily_mean, load_parquet,
)

CLIMATOLOGY_PATH = WEATHER_DIR / "era5_sydney_1991_2010.parquet"
PARAMS_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "scenario_params.json"
MODEL = "ecmwf_ifs025"
FIT_START = "2025-07-01"  # Antes de esa fecha, ECMWF a 6 y 7 días está mal archivado
HORIZON = 14
ZERO_SKILL_LEAD = 15  # Sin habilidad a partir de ahí: límite de predictibilidad
VARIABLES = ("kt", "temperature")
PROBABILITY_LIMIT = 1e-4


class Climatology:
    """Distribución empírica de una variable diaria en cada mes del año."""

    def __init__(self, sorted_values):
        self.sorted_values = {int(m): np.asarray(v, dtype=float) for m, v in sorted_values.items()}

    @classmethod
    def fit(cls, daily):
        daily = daily.dropna()
        return cls({m: np.sort(g.to_numpy()) for m, g in daily.groupby(daily.index.month)})

    @staticmethod
    def _positions(n):
        return (np.arange(n) + 0.5) / n

    def to_normal(self, daily):
        """Puntuación normal de cada valor diario con la distribución de su mes."""
        out = pd.Series(np.nan, index=daily.index, dtype=float)
        for month, values in self.sorted_values.items():
            mask = (daily.index.month == month) & daily.notna().to_numpy()
            if mask.any():
                p = np.interp(daily[mask].to_numpy(), values, self._positions(len(values)))
                out[mask] = ndtri(np.clip(p, PROBABILITY_LIMIT, 1 - PROBABILITY_LIMIT))
        return out

    def from_normal(self, z, months):
        """Valor diario de cada puntuación normal z, con la distribución del mes dado."""
        z, months = np.asarray(z, dtype=float), np.asarray(months)
        out = np.full(z.shape, np.nan)
        for month, values in self.sorted_values.items():
            mask = months == month
            if mask.any():
                out[mask] = np.interp(ndtr(z[mask]), self._positions(len(values)), values)
        return out

    def to_dict(self):
        return {str(m): v.tolist() for m, v in self.sorted_values.items()}

    @classmethod
    def from_dict(cls, data):
        return cls(data)


def daily_kt(weather):
    """Índice de claridad diario a partir de un clima horario con shortwave_radiation."""
    return daily_clearness(weather["shortwave_radiation"], clear_sky(weather.index)["ghi"])


def daily_variables(weather):
    """Índice de claridad y temperatura media de cada día local."""
    return pd.DataFrame({"kt": daily_kt(weather), "temperature": daily_mean(weather["temperature_2m"])})


def autocorr_daily(series):
    """Autocorrelación de un día al siguiente, con la serie en días consecutivos."""
    series = series.dropna()
    full = series.reindex(pd.date_range(series.index.min(), series.index.max(), freq="D"))
    return float(full.autocorr(lag=1))


def forecast_daily(archive, variable, lead):
    """Valor diario de un pronóstico archivado con una antelación de lead días."""
    if variable == "kt":
        column = f"shortwave_radiation_previous_day{lead}"
        return daily_kt(archive[[column]].rename(columns={column: "shortwave_radiation"}))
    return daily_mean(archive[f"temperature_2m_previous_day{lead}"])


def fit_lead(z_truth, z_forecast):
    """rho, memoria del error del pronóstico y memoria del error del miembro para una antelación."""
    pair = pd.concat([z_truth, z_forecast], axis=1, keys=["y", "f"]).dropna()
    f_std = (z_forecast - pair["f"].mean()) / pair["f"].std()
    rho = float(pair["y"].corr(pair["f"]))
    return {
        "rho": rho,
        "days": len(pair),
        "phi_forecast": autocorr_daily(f_std - rho * z_truth),
        "phi_member": autocorr_daily(z_truth - rho * f_std),
    }


def taper(measured, end_value, horizon=HORIZON, zero_lead=ZERO_SKILL_LEAD):
    """Valores de las antelaciones 1 a horizon: los medidos y, después, una recta hasta end_value en zero_lead."""
    measured = np.asarray(measured, dtype=float)
    n = len(measured)
    leads = np.arange(n + 1, horizon + 1)
    fraction = (leads - n) / (zero_lead - n)
    return np.concatenate([measured, measured[-1] + (end_value - measured[-1]) * fraction])


def extend_rho(measured, horizon=HORIZON):
    """rho de las antelaciones 1 a horizon: las medidas y, después, una recta hasta 0 en el día 15."""
    rho = np.minimum.accumulate(taper(measured, 0.0, horizon))
    return rho.clip(0, 0.999)


def fit_variable(climatology, truth_daily, forecast_by_lead, phi_climatology, horizon=HORIZON):
    """Parámetros de una variable: rho y memoria por antelación, de 1 a horizon."""
    z_truth = climatology.to_normal(truth_daily)
    fits = {lead: fit_lead(z_truth, climatology.to_normal(daily)) for lead, daily in forecast_by_lead.items()}
    measured = np.array([fits[lead]["rho"] for lead in sorted(fits)])
    n = len(measured)
    rho = extend_rho(measured, horizon)

    def memory(key):
        values = [fits[lead][key] for lead in sorted(fits)]
        return taper(values, phi_climatology, horizon).tolist()

    return {
        "measured_leads": n,
        "rho": rho.tolist(),
        "phi_forecast": memory("phi_forecast"),
        "phi_member": memory("phi_member"),
        "phi_climatology": phi_climatology,
        "days": [fits[lead]["days"] for lead in sorted(fits)],
    }


def monthly_cross_correlation(z_kt, z_temperature):
    """Correlación entre las puntuaciones de kt y de temperatura de cada mes, en la climatología."""
    pair = pd.concat([z_kt, z_temperature], axis=1, keys=["kt", "t"]).dropna()
    return [float(g["kt"].corr(g["t"])) for _, g in pair.groupby(pair.index.month)]


def fit_all():
    """Ajusta la climatología y los parámetros de error de todas las variables."""
    clim_days = daily_variables(load_parquet(CLIMATOLOGY_PATH))
    climatologies = {v: Climatology.fit(clim_days[v]) for v in VARIABLES}
    z_clim = {v: climatologies[v].to_normal(clim_days[v]) for v in VARIABLES}

    era5 = load_parquet(ERA5_PATH)
    archive = load_parquet(archive_path(MODEL))
    era5, archive = era5.loc[FIT_START:], archive.loc[FIT_START:]
    truth = daily_variables(era5)

    variables = {}
    for v in VARIABLES:
        forecasts = {lead: forecast_daily(archive, v, lead) for lead in LEADS}
        variables[v] = fit_variable(climatologies[v], truth[v], forecasts, autocorr_daily(z_clim[v]))
    return {
        "model": MODEL,
        "fit_start": FIT_START,
        "horizon": HORIZON,
        "variables": variables,
        "cross_corr_by_month": monthly_cross_correlation(z_clim["kt"], z_clim["temperature"]),
        "climatology": {v: climatologies[v].to_dict() for v in VARIABLES},
    }


def save_params(params, path=PARAMS_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(params))


def load_params(path=PARAMS_PATH):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró {path}. Ejecutar antes: python -m src.scenarios.error_model")
    return json.loads(path.read_text())


if __name__ == "__main__":
    fitted = fit_all()
    save_params(fitted)
    print(f"Guardado: {PARAMS_PATH}")
    for name, info in fitted["variables"].items():
        table = pd.DataFrame({
            "rho": info["rho"], "phi_forecast": info["phi_forecast"], "phi_member": info["phi_member"],
        }, index=pd.RangeIndex(1, fitted["horizon"] + 1, name="lead_day"))
        table["origin"] = ["medido"] * info["measured_leads"] + ["extrapolado"] * (fitted["horizon"] - info["measured_leads"])
        print(f"\n{name} (días de ajuste por antelación: {info['days']}; memoria de la climatología: "
              f"{info['phi_climatology']:.3f})")
        print(table.round(3).to_string())
    print("\nCorrelación kt-temperatura por mes (climatología):")
    print(pd.Series(fitted["cross_corr_by_month"], index=range(1, 13)).round(2).to_string())
