"""Simulación de la batería de un sistema fotovoltaico aislado, hora a hora.

Convierte el consumo y la generación de cada hogar en la evolución de la energía guardada, la
energía no servida y la generación recortada (estado del arte, sección 5.4). Los parámetros se
eligieron en notebooks/simulation/battery_parameters.ipynb.

Los hogares de Ausgrid no tienen batería y sus paneles son pequeños (G1), así que cada hogar se
simula como si estuviera diseñado para vivir aislado:

- la batería guarda battery_days días de su consumo medio;
- la generación se multiplica para que la anual sea pv_factor veces su consumo anual.

Ambos tamaños se calculan solo con las horas del periodo de ajuste de cada pliegue.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.calendar import local_date


@dataclass(frozen=True)
class BatteryConfig:
    """Parámetros de escenario de la batería y del dimensionado (battery_parameters.ipynb, sección 7)."""
    pv_factor: float | None = 2.5      # None conserva la generación observada sin escalar
    battery_days: float = 2.0          # capacidad útil = battery_days × consumo diario medio
    depth_of_discharge: float = 0.8    # fracción de la capacidad nominal que se puede usar
    efficiency_charge: float = 0.95
    efficiency_discharge: float = 0.95
    charge_rate: float = 0.5           # excedente máximo de carga por hora, relativo a la capacidad
    inverter_kwh: float = 0.03         # consumo propio del inversor por hora: 30 W (G4)
    initial_soc: float = 1.0           # carga inicial, como fracción de la capacidad nominal

    def __post_init__(self):
        if self.pv_factor is not None and (not np.isfinite(self.pv_factor) or self.pv_factor < 0):
            raise ValueError("pv_factor debe ser finito y no negativo, o None")
        if not np.isfinite(self.battery_days) or self.battery_days <= 0:
            raise ValueError("battery_days debe ser finito y positivo")
        if not np.isfinite(self.depth_of_discharge) or not 0 < self.depth_of_discharge <= 1:
            raise ValueError("depth_of_discharge debe estar en (0, 1]")
        for name, value in (("efficiency_charge", self.efficiency_charge),
                            ("efficiency_discharge", self.efficiency_discharge)):
            if not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} debe estar en (0, 1]")
        if not np.isfinite(self.charge_rate) or self.charge_rate < 0:
            raise ValueError("charge_rate debe ser finito y no negativo")
        if not np.isfinite(self.inverter_kwh) or self.inverter_kwh < 0:
            raise ValueError("inverter_kwh debe ser finito y no negativo")
        if not np.isfinite(self.initial_soc) or not 0 <= self.initial_soc <= 1:
            raise ValueError("initial_soc debe estar en [0, 1]")


DEFAULT_CONFIG = BatteryConfig()


@dataclass(frozen=True)
class Sizing:
    """Tamaños de cada hogar. Todos son vectores con un valor por hogar, en kWh salvo pv_scale."""
    e_min: np.ndarray           # energía mínima: la batería no baja de aquí
    e_max: np.ndarray           # capacidad nominal: la batería no sube de aquí
    charge_limit: np.ndarray    # excedente máximo usado para cargar la batería en una hora
    pv_scale: np.ndarray        # factor por el que se multiplica la generación medida


@dataclass(frozen=True)
class SimulationResult:
    """Resultado hora a hora. Matrices hogar × hora, en kWh.

    energy es la energía guardada al final de cada hora. En las horas sin dato (valid = False)
    la batería conserva su carga y unserved y clipped son NaN.
    """
    load: np.ndarray        # consumo simulado: consumo medido + inversor
    pv: np.ndarray          # generación simulada: generación medida × pv_scale
    energy: np.ndarray
    unserved: np.ndarray    # consumo que no se pudo cubrir
    clipped: np.ndarray     # generación que no se pudo aprovechar
    valid: np.ndarray
    sizing: Sizing

    @property
    def supplied(self):
        """True en las horas en que se cubrió todo el consumo. False también en las horas sin dato."""
        return self.valid & (np.nan_to_num(self.unserved, nan=1.0) <= 1e-9)


def fit_hours(timestamps_utc, fold):
    """Máscara de las horas cuyo día local pertenece al periodo de ajuste del pliegue."""
    days = local_date(timestamps_utc)
    return np.asarray((days >= fold.fit_first_day) & (days <= fold.fit_last_day))


def size_households(demand, generation, fit_mask, config=DEFAULT_CONFIG):
    """Calcula los tamaños de cada hogar usando solo horas válidas de fit_mask.

    demand y generation son matrices hogar × hora en kWh, sin el inversor ni el factor de paneles.
    El dimensionado usa las horas con ambos valores observados. Los intervalos de GG marcados
    como poco fiables deben representarse como NaN antes de llamar a esta función.
    """
    demand = np.asarray(demand, dtype=float)
    generation = np.asarray(generation, dtype=float)
    if demand.ndim != 2 or generation.shape != demand.shape or 0 in demand.shape:
        raise ValueError("Consumo y generación deben ser matrices hogar × hora de la misma forma")
    if np.isinf(demand).any() or np.isinf(generation).any():
        raise ValueError("Consumo y generación no pueden contener valores infinitos")
    if ((demand < 0) & np.isfinite(demand)).any() or ((generation < 0) & np.isfinite(generation)).any():
        raise ValueError("Consumo y generación no pueden ser negativos")

    fit_mask = np.asarray(fit_mask)
    if fit_mask.ndim != 1 or fit_mask.size != demand.shape[1]:
        raise ValueError("fit_mask debe tener una posición booleana por hora")
    if fit_mask.dtype.kind != "b":
        if fit_mask.dtype.kind not in "iu" or not np.isin(fit_mask, [0, 1]).all():
            raise ValueError("fit_mask debe ser booleano")
        fit_mask = fit_mask.astype(bool)
    if not fit_mask.any():
        raise ValueError("fit_mask no contiene horas del periodo de ajuste")

    usable = fit_mask[None, :] & np.isfinite(demand) & np.isfinite(generation)
    if not usable.any(axis=1).all():
        raise ValueError("Hay hogares sin horas con datos en el periodo de ajuste")

    hours = usable.sum(axis=1)
    mean_load = np.where(usable, demand, 0).sum(axis=1) / hours + config.inverter_kwh
    mean_generation = np.where(usable, generation, 0).sum(axis=1) / hours
    if (mean_generation <= 0).any():
        raise ValueError("Hay hogares sin generación en el periodo de ajuste")

    usable_capacity = config.battery_days * 24 * mean_load
    nominal = usable_capacity / config.depth_of_discharge
    pv_scale = (np.ones_like(mean_load) if config.pv_factor is None
                else config.pv_factor * mean_load / mean_generation)
    return Sizing(
        e_min=(1 - config.depth_of_discharge) * nominal,
        e_max=nominal,
        charge_limit=config.charge_rate * nominal,
        pv_scale=pv_scale,
    )


def simulate(load, pv, sizing, initial_energy, config=DEFAULT_CONFIG):
    """Balance hora a hora para todos los hogares a la vez.

    load y pv son las matrices hogar × hora que se simulan tal cual, en kWh. En cada hora:

    - el excedente (pv - load) carga la batería con efficiency_charge, usando como máximo
      charge_limit kWh por hora y sin pasar de e_max; lo que sobra es generación recortada;
    - el déficit (load - pv) se toma de la batería con efficiency_discharge, sin bajar de e_min;
      lo que falta es energía no servida.
    """
    load = np.asarray(load, dtype=float)
    pv = np.asarray(pv, dtype=float)
    if load.ndim != 2 or load.shape != pv.shape or 0 in load.shape:
        raise ValueError("Consumo y generación deben ser matrices hogar × hora de la misma forma")
    if np.isinf(load).any() or np.isinf(pv).any():
        raise ValueError("Consumo y generación no pueden contener valores infinitos")
    if ((load < 0) & np.isfinite(load)).any() or ((pv < 0) & np.isfinite(pv)).any():
        raise ValueError("Consumo y generación no pueden ser negativos")

    n_households = load.shape[0]
    e_min, e_max, charge_limit, pv_scale = (
        np.asarray(vector, dtype=float)
        for vector in (sizing.e_min, sizing.e_max, sizing.charge_limit, sizing.pv_scale)
    )
    vectors = (e_min, e_max, charge_limit, pv_scale)
    if any(vector.shape != (n_households,) for vector in vectors):
        raise ValueError("Cada vector de dimensionado debe tener un valor por hogar")
    if (not all(np.isfinite(vector).all() for vector in vectors)
            or (e_min < 0).any()
            or (e_max < e_min).any()
            or (charge_limit < 0).any()
            or (pv_scale < 0).any()):
        raise ValueError("Los valores de dimensionado no son válidos")

    eta_c, eta_d = config.efficiency_charge, config.efficiency_discharge
    valid = np.isfinite(load) & np.isfinite(pv)
    energy = np.empty(load.shape)
    unserved = np.full(load.shape, np.nan)
    clipped = np.full(load.shape, np.nan)
    try:
        current = np.broadcast_to(np.asarray(initial_energy, dtype=float), (n_households,)).copy()
    except ValueError as exc:
        raise ValueError("initial_energy debe ser escalar o tener un valor por hogar") from exc
    if not np.isfinite(current).all():
        raise ValueError("initial_energy debe ser finita")
    if ((current < e_min - 1e-9) | (current > e_max + 1e-9)).any():
        raise ValueError("initial_energy debe estar entre e_min y e_max")
    current = np.clip(current, e_min, e_max)

    for t in range(load.shape[1]):
        ok = valid[:, t]
        net = np.where(ok, pv[:, t] - load[:, t], 0.0)
        surplus = np.clip(net, 0, None)
        deficit = np.clip(-net, 0, None)

        room = np.maximum(0.0, e_max - current)
        taken = np.minimum(surplus, np.minimum(charge_limit, room / eta_c))
        current = current + taken * eta_c
        delivered = np.minimum(deficit, (current - e_min) * eta_d)
        current = current - delivered / eta_d

        energy[:, t] = current
        clipped[ok, t] = (surplus - taken)[ok]
        unserved[ok, t] = (deficit - delivered)[ok]

    return SimulationResult(load=load, pv=pv, energy=energy, unserved=unserved, clipped=clipped,
                            valid=valid, sizing=sizing)


def simulate_households(demand, generation, sizing, config=DEFAULT_CONFIG, initial_energy=None):
    """Simula los hogares con su consumo medido más el inversor y su generación escalada.

    Si no se da initial_energy, la batería empieza con initial_soc de su capacidad nominal.
    """
    load = np.asarray(demand, dtype=float) + config.inverter_kwh
    pv = np.asarray(generation, dtype=float) * sizing.pv_scale[:, None]
    if initial_energy is None:
        initial_energy = np.maximum(config.initial_soc * sizing.e_max, sizing.e_min)
    return simulate(load, pv, sizing, initial_energy, config)


def simulate_household_panel(demand, generation, fit_mask, config=DEFAULT_CONFIG, initial_energy=None):
    """Dimensiona y simula matrices hogar × hora usando exclusivamente fit_mask para el ajuste."""
    sizing = size_households(demand, generation, fit_mask, config)
    return simulate_households(demand, generation, sizing, config, initial_energy)


def summarize_daily(result, timestamps_utc, household_ids=None):
    """Resume la simulación por hogar y día local de Sídney.

    hours_with_supply cuenta las horas válidas en que se cubrió toda la demanda. Las sumas de
    energía y la carga mínima solo consideran horas válidas. first_depletion_utc es el final de la
    primera hora válida del día en que la batería quedó en su energía mínima o por debajo.
    """
    timestamps = pd.DatetimeIndex(timestamps_utc)
    if timestamps.tz is None:
        raise ValueError("timestamps_utc debe incluir zona horaria")
    timestamps = timestamps.tz_convert("UTC")

    shape = result.energy.shape
    if len(shape) != 2 or shape[1] != len(timestamps):
        raise ValueError("timestamps_utc debe tener una marca por columna de la simulación")
    if len(timestamps) > 1 and not (timestamps[1:] - timestamps[:-1] == pd.Timedelta(hours=1)).all():
        raise ValueError("timestamps_utc debe avanzar en intervalos horarios consecutivos")
    if any(values.shape != shape for values in
           (result.valid, result.unserved, result.clipped, result.supplied)):
        raise ValueError("Las matrices del resultado deben tener la misma forma")

    n_households, n_hours = shape
    if household_ids is None:
        household_ids = np.arange(n_households)
    else:
        household_ids = np.asarray(household_ids)
        if household_ids.shape != (n_households,):
            raise ValueError("household_ids debe tener un identificador por hogar")
        ids = pd.Index(household_ids)
        if ids.hasnans or not ids.is_unique:
            raise ValueError("household_ids no puede contener valores ausentes o repetidos")

    valid = result.valid
    energy = result.energy
    depleted = valid & (energy <= result.sizing.e_min[:, None] + 1e-9)
    utc_hour_ends_ns = timestamps.tz_localize(None).to_numpy(dtype="datetime64[ns]").view("int64")
    hour_ends_ns = np.tile(utc_hour_ends_ns, n_households)
    hour_ends_ns[~depleted.ravel()] = np.iinfo(np.int64).min

    rows = pd.DataFrame({
        "household": np.repeat(household_ids, n_hours),
        "date_local": np.tile(local_date(timestamps).to_numpy(), n_households),
        "valid": valid.ravel(),
        "supplied": result.supplied.ravel(),
        "unserved_kwh": np.where(valid, result.unserved, np.nan).ravel(),
        "clipped_kwh": np.where(valid, result.clipped, np.nan).ravel(),
        "energy_kwh": np.where(valid, energy, np.nan).ravel(),
        "depletion_utc": pd.to_datetime(hour_ends_ns, utc=True),
    })
    grouped = rows.groupby(["household", "date_local"], sort=False)
    daily = grouped.agg(
        hours_in_panel=("valid", "size"),
        valid_hours=("valid", "sum"),
        hours_with_supply=("supplied", "sum"),
        unserved_kwh=("unserved_kwh", "sum"),
        first_depletion_utc=("depletion_utc", "min"),
        min_energy_kwh=("energy_kwh", "min"),
        clipped_kwh=("clipped_kwh", "sum"),
    ).reset_index()
    daily["valid_hours"] = daily["valid_hours"].astype("int64")
    daily["hours_with_supply"] = daily["hours_with_supply"].astype("int64")
    no_valid_hours = daily["valid_hours"] == 0
    daily.loc[no_valid_hours, ["unserved_kwh", "min_energy_kwh", "clipped_kwh"]] = np.nan
    return daily
