"""Supuestos del modelo fotovoltaico (docs/modelado/generacion.md).

Son valores a priori: Ausgrid no da la orientación ni las pérdidas de cada instalación.
"""
from dataclasses import dataclass

TRANSPOSITION_MODELS = ("isotropic", "haydavies", "perez")


@dataclass(frozen=True)
class PVConfig:
    latitude: float = -33.8688
    longitude: float = 151.2093
    altitude_m: float = 20.0
    surface_tilt: float = 10.0  # inclinación efectiva calibrada con GG de 2010-11
    surface_azimuth: float = 0.0  # pvlib: 0 = norte, 180 = sur
    albedo: float = 0.2
    transposition_model: str = "perez"
    temperature_model: str = "close_mount_glass_glass"  # parámetros SAPM de pvlib
    gamma_pdc: float = -0.004  # 1/°C
    dc_losses: float = 0.14
    inverter_efficiency: float = 0.96
    dc_ac_ratio: float = 1.2
    solar_position_shift_minutes: int = -30  # la radiación de ERA5 es el promedio de la hora anterior

    def __post_init__(self):
        checks = {
            "latitude": -90 <= self.latitude <= 90,
            "longitude": -180 <= self.longitude <= 180,
            "surface_tilt": 0 <= self.surface_tilt <= 90,
            "surface_azimuth": 0 <= self.surface_azimuth < 360,
            "albedo": 0 <= self.albedo <= 1,
            "transposition_model": self.transposition_model in TRANSPOSITION_MODELS,
            "gamma_pdc": self.gamma_pdc <= 0,
            "dc_losses": 0 <= self.dc_losses < 1,
            "inverter_efficiency": 0 < self.inverter_efficiency <= 1,
            "dc_ac_ratio": self.dc_ac_ratio > 0,
        }
        invalid = [name for name, ok in checks.items() if not ok]
        if invalid:
            raise ValueError(f"Valores fuera de rango en PVConfig: {invalid}")


DEFAULT_CONFIG = PVConfig()