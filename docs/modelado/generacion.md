# Generación fotovoltaica

Equipo 3 · Diciembre de 2026

Estado: en desarrollo.

Estima la generación FV de los 300 hogares de Ausgrid con pvlib. No requiere entrenamiento: usa solo la capacidad instalada (`generator_capacity_kwp`) y el clima de ERA5. La matriz resultante alimenta la simulación de batería y el Monte Carlo.

## 1. Contrato de la matriz FV

| Aspecto | Definición |
|---|---|
| Forma | `(hogares, horas)`, igual que `Panel["demand_kwh"]` |
| Orden | Las filas siguen `Panel.customers` y las columnas siguen `Panel.timestamps` |
| Unidad | kWh por hora (equivale a kW promedio) |
| Qué mide | Potencia AC tras el inversor: generación potencial, sin recorte por batería |
| Etiqueta horaria | Final de la hora, en UTC |
| Celdas vacías | Ninguna. También cubre las horas en que un hogar no tiene datos (`Panel.present` marca los datos reales) |
| Tipo | `float64` |

La generación medida (GG) y su marca de calidad se cargan desde el panel: `load_panel(columns=("demand_kwh", "gg_kwh", "gg_unreliable"))`.

Para obtener la matriz, `python -m src.generation.matrix` guarda el rendimiento por kWp en `data/processed/pv_specific_yield.parquet`. Después, con `panel = load_panel(columns=("demand_kwh", "gg_kwh", "gg_unreliable"))`, la matriz sale de `load_pv_matrix(panel)` (`src/generation/matrix.py`).

## 2. Supuestos a priori

Ausgrid no da la orientación ni las pérdidas de cada instalación, así que se usan valores típicos para todos los hogares. Están en `PVConfig` (`src/generation/config.py`) y se revisan en la validación.

| Parámetro | Valor |
|---|---|
| Sitio | Sídney (−33,8688; 151,2093), 20 m de altitud |
| Orientación | Norte (azimut 0° en pvlib), inclinación de 30° |
| Albedo | 0,2 |
| Transposición | Perez |
| Reflexión (IAM) | ASHRAE, b = 0,05, solo sobre la radiación directa |
| Temperatura de celda | SAPM, `close_mount_glass_glass` |
| Coeficiente de temperatura | −0,4 %/°C |
| Pérdidas DC | 14 % |
| Inversor | Eficiencia 96 %, relación DC/AC de 1,2 (tope AC de 0,8 kW por kWp) |
| Posición solar | Se evalúa en t − 30 min |

La posición solar se evalúa media hora antes de la etiqueta porque la radiación de ERA5 es el promedio de la hora anterior. Temperatura y viento son instantáneos y no se corrigen.

## 3. Método

1. Posición solar en t − 30 min.
2. Radiación en el plano del panel con Perez (`dni_extra` y masa de aire relativa).
3. IAM ASHRAE sobre la radiación directa; se suma la difusa.
4. Temperatura de celda con SAPM.
5. Potencia DC con `pvwatts_dc` para 1 kWp, menos 14 % de pérdidas.
6. Inversor con `inverter.pvwatts`.
7. Se calcula una sola vez por kWp y se multiplica por la capacidad de cada hogar.

Limitación conocida: en las horas de amanecer y atardecer en que el Sol a media hora está bajo el horizonte pero ERA5 reporta radiación, la energía sale casi nula.

## 4. Resultados a priori

Rendimiento anual por kWp, de julio a junio:

| Año | kWh/kWp |
|---|---|
| 2010-11 | 1.381 |
| 2011-12 | 1.373 |
| 2012-13 | 1.457 |

La matriz tiene forma `(300, 26295)`, sin celdas vacías, con un máximo de 7,69 kWh/h.

## 5. Validación

Pendiente. Se compara con `gg_kwh` en días despejados, excluyendo `gg_unreliable`, y se comprueba que la radiación y GG corresponden a la misma hora.