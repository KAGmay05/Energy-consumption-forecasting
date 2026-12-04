"""Validación de la FV contra GG (docs/modelado/generacion.md, sección 5).

    python -m scripts.validate_generation
"""
import numpy as np
import pandas as pd

from src.evaluation.panel import load_panel
from src.generation.matrix import load_capacities, load_pv_matrix, load_weather
from src.generation.validation import (LOCAL_TZ, clear_days, home_metrics, hours_in_days,
                                       lag_test, local_day_ids, masked_generation, clean_generation)

MIN_DAYS = 20
SEASONS = {12: "verano", 1: "verano", 2: "verano", 3: "otoño", 4: "otoño", 5: "otoño",
           6: "invierno", 7: "invierno", 8: "invierno", 9: "primavera", 10: "primavera", 11: "primavera"}


def summarize(metrics):
    valid = metrics[metrics["n_days"] >= MIN_DAYS]
    return pd.Series({
        "hogares": len(valid),
        "sesgo_p10": valid["bias_pct"].quantile(0.1),
        "sesgo_mediana": valid["bias_pct"].median(),
        "sesgo_p90": valid["bias_pct"].quantile(0.9),
        "nrmse_mediana": valid["nrmse"].median(),
    })


def main():
    panel = load_panel(columns=("demand_kwh", "gg_kwh", "gg_unreliable"))
    pv = load_pv_matrix(panel)
    capacities = load_capacities(panel.customers)
    raw = masked_generation(panel)
    gg = clean_generation(panel, pv)
    removed = np.isfinite(raw) & ~np.isfinite(gg)
    print(f"GG excluida por meses anómalos: {100 * removed.sum() / np.isfinite(raw).sum():.2f} % de las horas, "
        f"{int(removed.any(axis=1).sum())} hogares\n")

    days = local_day_ids(panel.timestamps)
    day_keys = days.to_numpy()
    years = (days + pd.DateOffset(months=6)).year.to_numpy()
    seasons = days.month.to_series().map(SEASONS).to_numpy()
    weather = load_weather()
    clear_hours = hours_in_days(clear_days(weather), panel.timestamps)
    all_hours = np.ones_like(clear_hours)

    print("1. Desfase (días despejados): mínimo del nRMSE = desfase real")
    print(lag_test(pv, gg, capacities, clear_hours, day_keys).round(4).to_string(index=False))

    print("\n2. Por año (julio a junio): sesgo de energía diaria en % y nRMSE horario")
    rows = {}
    for label, base in (("despejados", clear_hours), ("todos", all_hours)):
        for year in np.unique(years):
            rows[(label, year)] = summarize(home_metrics(pv, gg, capacities, base & (years == year), day_keys))
    print(pd.DataFrame(rows).T.round(2).to_string())

    print("\n3. Por estación (días despejados)")
    rows = {season: summarize(home_metrics(pv, gg, capacities, clear_hours & (seasons == season), day_keys))
            for season in ("verano", "otoño", "invierno", "primavera")}
    print(pd.DataFrame(rows).T.round(2).to_string())

    print("\n4. Perfil por hora local (días despejados), kWh por kWp")
    gg_clear = np.where(clear_hours[None, :], gg, np.nan)
    pv_clear = np.where(np.isfinite(gg_clear), pv, np.nan)
    cap = capacities[:, None]
    profile = pd.DataFrame({
        "pv": pd.DataFrame((pv_clear / cap).T).mean(axis=1).to_numpy(),
        "gg": pd.DataFrame((gg_clear / cap).T).mean(axis=1).to_numpy(),
    }, index=panel.timestamps.tz_convert(LOCAL_TZ).hour).groupby(level=0).mean()
    profile["pv_sobre_gg"] = profile["pv"] / profile["gg"]
    print(profile.round(3).to_string())

    print("\n5. Hogares con más sesgo (días despejados, todo el periodo)")
    metrics = home_metrics(pv, gg, capacities, clear_hours, day_keys)
    metrics.index = panel.customers
    metrics["capacidad_kwp"] = capacities
    metrics = metrics[metrics["n_days"] >= MIN_DAYS].sort_values("bias_pct")
    print(pd.concat([metrics.head(5), metrics.tail(5)]).round(2).to_string())

    print("\n6. Robustez al umbral de día despejado (diario / horario)")
    rows = {}
    for daily, hourly in ((0.9, 0.75), (0.95, 0.85)):
        hours = hours_in_days(clear_days(weather, daily, hourly), panel.timestamps)
        row = summarize(home_metrics(pv, gg, capacities, hours, day_keys))
        row["dias"] = int(hours.sum() // 24)
        rows[f"{daily} / {hourly}"] = row
    print(pd.DataFrame(rows).T.round(2).to_string())


if __name__ == "__main__":
    main()