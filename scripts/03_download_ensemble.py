"""Descarga una previsión del ensemble de ECMWF de Open-Meteo para Sídney (G11).

Guarda la respuesta bruta en data/weather/ensemble/ecmwf_ifs025_<UTC>.json y muestra un resumen.
El archivo no se sube a git: es una previsión viva y Open-Meteo la sustituye en cada actualización.

Uso:

    python -m scripts.03_download_ensemble
    python -m scripts.03_download_ensemble --salida data/weather/ensemble/mi_prevision.json
"""
import argparse
import sys
from pathlib import Path

# Permite ejecutar el script directamente además de con python -m.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.calendar import local_date
from src.scenarios.ensemble import download_ensemble


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--salida", type=Path, default=None,
                        help="Ruta del JSON bruto; por defecto, data/weather/ensemble/<modelo>_<UTC>.json")
    args = parser.parse_args()

    path, forecast = download_ensemble(args.salida)
    days = local_date(forecast.times).unique().sort_values()
    print(f"Guardado: {path}")
    print(f"{forecast.model}: {len(forecast.members)} miembros, {len(days)} días locales, "
          f"{len(forecast.times)} horas")
    print(f"Periodo local: {days[0].date()} -> {days[-1].date()}")
    print(f"Horizonte por defecto: {len(forecast.horizon().times)} horas")


if __name__ == "__main__":
    main()
