import numpy as np
import pandas as pd

from src.scenarios.error_model import Climatology, extend_rho, fit_lead


def daily_index(n):
    return pd.date_range("2000-01-01", periods=n, freq="D")


def test_climatology_roundtrip():
    rng = np.random.default_rng(0)
    series = pd.Series(rng.beta(5, 2, 3000), index=daily_index(3000))
    clim = Climatology.fit(series)
    z = clim.to_normal(series)
    back = clim.from_normal(z.to_numpy(), series.index.month)
    assert np.abs(back - series.to_numpy()).max() < 0.02
    assert abs(z.mean()) < 0.1 and abs(z.std() - 1) < 0.1


def test_fit_lead_recovers_rho_and_memory():
    rng = np.random.default_rng(1)
    n, rho, phi = 4000, 0.7, 0.4
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = phi * noise[t - 1] + np.sqrt(1 - phi ** 2) * rng.normal()
    truth = pd.Series(rng.normal(size=n), index=daily_index(n))
    forecast = rho * truth + np.sqrt(1 - rho ** 2) * pd.Series(noise, index=truth.index)
    fit = fit_lead(truth, forecast)
    assert abs(fit["rho"] - rho) < 0.04
    assert abs(fit["phi_forecast"] - phi) < 0.06


def test_extend_rho_tapers_to_zero_at_day_15():
    rho = extend_rho(np.array([0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6]))
    assert len(rho) == 14
    assert (np.diff(rho) <= 0).all()
    assert np.isclose(rho[13], 0.6 / 8)
