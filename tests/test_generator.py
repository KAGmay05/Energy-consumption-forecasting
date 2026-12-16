import numpy as np
import pandas as pd

from src.scenarios.clearness import clear_sky
from src.scenarios.generator import OriginInputs, ScenarioModel, generate_origin, rebuild_ghi, simulate_daily

HORIZON = 14


def fake_params(rho):
    clim = {v: {str(m): np.linspace(a, b, 200).tolist() for m in range(1, 13)}
            for v, (a, b) in {"kt": (0.1, 1.0), "temperature": (10.0, 28.0)}.items()}
    variable = {"rho": [rho] * HORIZON, "phi_forecast": [0.3] * HORIZON, "phi_member": [0.3] * HORIZON}
    return {"horizon": HORIZON, "variables": {"kt": variable, "temperature": variable},
            "cross_corr_by_month": [0.2] * 12, "climatology": clim}


def fake_inputs():
    times = pd.date_range("2012-01-09 14:00", periods=24 * HORIZON, freq="h", tz="UTC")
    clear = clear_sky(times)["ghi"].to_numpy()
    day_index = np.repeat(np.arange(1, HORIZON + 1), 24)
    return OriginInputs(
        times=times, clear_ghi=clear, ghi=0.6 * clear, temperature=np.full(len(times), 22.0),
        wind=np.full(len(times), 3.0), day_index=day_index,
        z_truth=np.zeros((2, HORIZON)), months=np.full(HORIZON, 1),
    )


def test_perfect_skill_reproduces_truth():
    model = ScenarioModel(fake_params(rho=1.0))
    z_truth = np.random.default_rng(0).normal(size=(2, HORIZON))
    forecast, members = simulate_daily(model, z_truth, np.full(HORIZON, 1), 5, np.random.default_rng(1))
    assert np.allclose(forecast, z_truth)
    assert np.allclose(members, z_truth[:, None, :])


def test_rebuild_ghi_matches_daily_clearness():
    inputs = fake_inputs()
    truth_kt = np.full(len(inputs.times), 0.6)
    target = np.tile([0.2, 0.5, 0.95], (2, 5))[:, :HORIZON]
    ghi = rebuild_ghi(truth_kt, inputs.clear_ghi, inputs.day_index, target, HORIZON)
    for k in range(HORIZON):
        day = inputs.day_index == k + 1
        assert np.allclose(ghi[:, day].sum(axis=1) / inputs.clear_ghi[day].sum(), target[:, k], atol=1e-3)
    assert (ghi <= 1.1 * inputs.clear_ghi + 1e-9).all()


def test_generate_origin_shapes_and_night_is_zero():
    model = ScenarioModel(fake_params(rho=0.5))
    inputs = fake_inputs()
    result = generate_origin(model, inputs, 4, np.random.default_rng(0))
    yield_ = result["specific_yield"]
    assert yield_.shape == (5, len(inputs.times))
    assert np.isfinite(yield_).all() and (yield_ >= 0).all()
    assert (yield_[:, inputs.clear_ghi == 0] == 0).all()
    assert yield_.sum(axis=1).std() > 0
