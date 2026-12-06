# Generación fotovoltaica

Equipo 3 · Diciembre de 2026

Estado: implementada y validada.

Estima la generación FV de los 300 hogares de Ausgrid con pvlib. No requiere entrenar un modelo: usa la capacidad instalada (`generator_capacity_kwp`) y el clima de ERA5. La matriz resultante alimenta la simulación de batería y el Monte Carlo.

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

Hay dos versiones de la matriz:

- **Física** (`load_pv_matrix(panel)`, la de por defecto): solo capacidad y clima. No usa ninguna medida del hogar.
- **Calibrada** (`load_pv_matrix(panel, calibrated=True)`): la física multiplicada por un factor por hogar, estimado con la generación medida (GG) de julio de 2010 a junio de 2011. Para 2011-12 (validación) y 2012-13 (test) no usa ningún dato de esos años. Los 15 hogares sin factor (sección 4) quedan igual que en la física.

Para el simulador de batería sobre 2011-12 y 2012-13 se recomienda la **calibrada**, porque reduce el error entre hogares sin mirar el futuro. La física sirve cuando no se dispone de GG histórica de un hogar.

Para obtenerlas:

```
python -m src.preprocessing.weather
python -m src.generation.matrix
python -m src.generation.calibration
```

y después:

```python
panel = load_panel(columns=("demand_kwh", "gg_kwh", "gg_unreliable"))
physical = load_pv_matrix(panel)
calibrated = load_pv_matrix(panel, calibrated=True)
```

## 2. Supuestos

Ausgrid no da la orientación, la inclinación ni las pérdidas de cada instalación, así que todos los hogares comparten los mismos parámetros (`PVConfig`, `src/generation/config.py`).

| Parámetro | Valor | Origen |
|---|---|---|
| Sitio | Sídney (−33,8688; 151,2093), 20 m | a priori |
| Orientación | Norte (azimut 0° en pvlib) | a priori; confirmada en la sensibilidad |
| Inclinación | 10° | **calibrada** con GG de 2010-11 (sección 4); parámetro efectivo, no físico |
| Albedo | 0,2 | a priori |
| Transposición | Perez | a priori |
| Reflexión (IAM) | ASHRAE, b = 0,05, solo sobre la radiación directa | a priori |
| Temperatura de celda | SAPM, `close_mount_glass_glass` | a priori |
| Coeficiente de temperatura | −0,4 %/°C | a priori |
| Pérdidas DC | 14 % | a priori; confirmadas en la sensibilidad |
| Inversor | Eficiencia 96 %, relación DC/AC de 1,2 (tope AC de 0,8 kW por kWp) | a priori |
| Posición solar | En t − 30 min | La radiación de ERA5 es el promedio de la hora anterior |

La temperatura y el viento de ERA5 son instantáneos y no se corrigen.

## 3. Método

1. Posición solar en t − 30 min.
2. Radiación en el plano del panel con Perez (con `dni_extra` y masa de aire relativa).
3. IAM ASHRAE sobre la radiación directa; se suma la difusa.
4. Temperatura de celda con SAPM.
5. Potencia DC con `pvwatts_dc` para 1 kWp, menos 14 % de pérdidas.
6. Inversor con `inverter.pvwatts`.
7. Se calcula una sola vez por kWp y se multiplica por la capacidad de cada hogar.

Limitación conocida: en las horas de amanecer y atardecer en que el Sol a media hora está bajo el horizonte pero ERA5 reporta radiación, la energía sale casi nula.

Rendimiento anual de julio a junio: 1.284, 1.272 y 1.352 kWh/kWp para 2010-11, 2011-12 y 2012-13.

## 4. Calibración

### 4.1 Inclinación efectiva

Con los supuestos a priori (norte, 30°, 14 %), la FV sobreestimaba un 7,4 % en todos los días de 2010-11, y el sesgo iba de −6,7 % en verano a +26,7 % en invierno. La sensibilidad, con solo 2010-11 y la GG sin meses anómalos (`scripts/sensitivity_generation.py`; sesgos medianos entre hogares, en %; verano e invierno con todos los días):

| Inclinación | Pérdidas | Sesgo despejados | Sesgo todos | Sesgo verano | Sesgo invierno | Brecha | nRMSE |
|---|---|---|---|---|---|---|---|
| 30° | 14 % | 9,22 | 7,43 | −6,73 | 26,67 | 33,40 | 0,13 |
| 30° | 22 % | −0,96 | −2,63 | −15,48 | 14,84 | 30,32 | 0,13 |
| 20° | 14 % | 4,34 | 5,24 | −3,03 | 15,39 | 18,42 | 0,13 |
| 15° | 14 % | 0,72 | 3,03 | −1,96 | 8,32 | 10,28 | 0,13 |
| 20° | 18 % | −0,53 | 0,31 | −7,57 | 9,98 | 17,56 | 0,13 |
| 15° | 18 % | −3,98 | −1,79 | −6,55 | 3,24 | 9,79 | 0,13 |
| **10°** | **14 %** | **−3,68** | **0,34** | **−1,37** | **0,45** | **1,82** | **0,13** |
| 10° | 18 % | −8,18 | −4,36 | −5,99 | −4,27 | 1,72 | 0,14 |

Con 10° y 14 %, cualquier azimut distinto del norte empeora el nRMSE: 0,14 con 45° hacia el este o el oeste y 0,16 con el este o el oeste, frente a 0,13 al norte. Con 30°, subir las pérdidas al 22 % corrige el nivel (−1,0 % en días despejados) pero no la estacionalidad: la brecha entre invierno y verano sigue en 30 puntos. Se adoptó 10° al norte con 14 % de pérdidas. Los 10° absorben la mezcla de tejados poco inclinados, orientaciones distintas y sombras; no describen una inclinación física.

### 4.2 Meses anómalos de GG

`gg_unreliable` no marca las averías de meses ni los cambios de capacidad. Por ejemplo, el hogar 92 tiene la GG a cero de septiembre de 2011 a diciembre de 2012, el 138 de junio a octubre de 2012 y el 75 salta de un cociente de 0,24 a 1,1 en noviembre de 2010 (una ampliación). Estos meses falsean el factor y el sesgo de validación.

Se excluyen los meses en que el cociente mensual GG / FV física de un hogar baja de la mitad o sube del doble de su mediana (`anomalous_generation_mask`, `clean_generation`). Para el factor, la mediana se calcula solo con 2010-11. Se excluye el 2,03 % de las horas de GG, en 60 hogares.

La regla se ideó viendo un caso de 2012-13, que es el año de test ([decisiones.md](decisiones.md), sección 2): sin ella, el hogar 92 salía con +298 % de sesgo ese año. Además, al validar, la mediana de cada hogar se calcula con todos los meses, también los de 2012-13. No afecta a la evaluación del consumo, porque GG no se pronostica y la matriz calibrada solo usa 2010-11, pero las cifras de 2012-13 de la sección 5 no son del todo independientes de esta regla.

### 4.3 Factor por hogar

`src/generation/calibration.py` estima, para cada hogar, el cociente entre la GG y la FV física de todos los días de julio de 2010 a junio de 2011, sin los meses anómalos. Los factores se guardan en `data/processed/pv_home_factors.parquet`. Un hogar con menos de 20 días válidos queda con factor 1,0 (15 hogares: los de `gg_unreliable` en todas sus filas). Percentiles 5, 25, 50, 75 y 95 del factor: 0,746; 0,910; 0,997; 1,073; 1,145.

Se calculó con todos los días y no solo con los despejados, porque deja el sesgo medio cercano a cero en lo que ve la simulación (con los despejados, el sesgo en todos los días era de +4,9 % en 2011-12 y +5,3 % en 2012-13; `scripts/calibration_experiment.py`).

## 5. Validación

Se valida contra `gg_kwh`, sin las horas marcadas con `gg_unreliable`, las que no tienen datos y los meses anómalos. Un día es despejado si ERA5 lo indica (cociente diario ≥ 0,9 y el peor cociente horario ≥ 0,75 frente a cielo despejado de pvlib), no según GG. Hay 351 días despejados en 3 años. El sesgo es el de la energía diaria de cada hogar; el nRMSE es horario, de día, sobre la capacidad. Las cifras son medianas y percentiles 10 y 90 entre 285 hogares.

**Alineación horaria.** Comparar la FV en t con GG en t + k da el menor error en k = 0 (nRMSE 0,130, frente a 0,164 y 0,169 con ±1 y 0,240 y 0,246 con ±2).

**Sesgo (percentil 10 / mediana / percentil 90, en %).** Los años van de julio a junio. La inclinación y el factor se fijaron con 2010-11. 2011-12 es el año de validación y 2012-13 el de test ([decisiones.md](decisiones.md), sección 2): con ellos no se eligió ningún parámetro, salvo la regla de meses anómalos (sección 4.2). Las filas de la física salen de `scripts/validate_generation.py` y las de la calibrada, de `scripts/calibration_experiment.py`.

| Matriz | Días | 2011-12 | 2012-13 |
|---|---|---|---|
| Física | todos | −11,1 / 1,2 / 25,5 | −10,3 / 1,3 / 24,6 |
| Calibrada | todos | −2,1 / 0,4 / 3,7 | −2,7 / 0,8 / 4,9 |
| Física | despejados | −15,8 / −1,9 / 30,4 | −15,0 / −2,0 / 29,3 |
| Calibrada | despejados | −8,7 / −2,4 / 7,5 | −8,8 / −2,3 / 7,0 |

El nRMSE mediano es 0,13 en todos los casos, y 0,12 para la calibrada en días despejados. Los hogares con mayor sesgo tras calibrar van de −22 % a +27 %.

**Robustez.** Endurecer el umbral de día despejado a 0,95 y 0,85 cambia el sesgo mediano de la física de −2,6 % a −2,9 %.

## 6. Limitaciones

- La orientación, la inclinación y las pérdidas reales de cada instalación son desconocidas; los parámetros globales son efectivos.
- El factor es una constante anual por hogar: corrige el nivel, no la forma estacional. En un hogar con patrón estacional puede dejar la FV un 20 % corta en una estación y larga en otra.
- Si la instalación cambia después de 2010-11 de una forma que la regla de meses anómalos no detecta, el factor deja de valer.
- Los 15 hogares con GG por encima de 1,2 veces la capacidad declarada no tienen factor. Esa capacidad parece menor que la real.
- GG es generación bruta y no se sabe si es AC o DC; el factor absorbe esa diferencia.
- El perfil horario es menos fiable que el nivel diario: la FV queda un 6 a 8 % por debajo de GG al mediodía y un 25 a 60 % por encima al amanecer y al atardecer. Puede deberse a sombras con el sol bajo o a una pérdida angular mayor que la del IAM ASHRAE.
- No se modela sombreado, suciedad ni degradación.
- Hay un único punto climático (G12) y ERA5 se usa como pronóstico perfecto (G9).

## 7. Archivos

| Archivo | Contenido |
|---|---|
| `src/generation/config.py` | `PVConfig` y los supuestos |
| `src/generation/pv.py` | Modelo pvlib: rendimiento por kWp |
| `src/generation/matrix.py` | Matriz FV y su carga |
| `src/generation/calibration.py` | Factor por hogar |
| `src/generation/validation.py` | Días despejados, meses anómalos y métricas |
| `scripts/validate_generation.py` | Validación completa por año, estación, hora y hogar |
| `scripts/sensitivity_generation.py` | Sensibilidad a inclinación, azimut y pérdidas con 2010-11 |
| `scripts/calibration_experiment.py` | Factor con días despejados o con todos los días, y sesgo de la matriz calibrada |
| `notebooks/generation/generacion_pvlib.ipynb` | Validación con gráficos |