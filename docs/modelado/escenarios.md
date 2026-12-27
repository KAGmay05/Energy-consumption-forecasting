# Escenarios de clima y rendimiento FV

Equipo 3 · Diciembre de 2026

Estado: implementados el modelo de error, el generador de escenarios para 14 días, las comprobaciones, la climatología de semanas y meses y el lector del ensemble de ECMWF. El Monte Carlo que los usa está pendiente.

Los escenarios son futuros posibles del clima y del rendimiento FV. Para los 14 días del horizonte se generan a partir de ERA5 y de pronósticos recientes de Open-Meteo; para semanas y meses se generan a partir de la climatología de ERA5. Los dos primeros sustituyen al «pronóstico perfecto» de ERA5 en la simulación (G9 y G11) y el tercero cubre los horizontes sin habilidad del pronóstico (G10). El detalle de las decisiones está en [decisiones.md](decisiones.md) y la justificación en [gaps.md](../data/gaps.md).

- **Código:** `src/scenarios/`.
- **Descargas:** `scripts/01_download_forecast_archive.py`, `scripts/02_download_era5_climatology.py` y `scripts/03_download_ensemble.py`.
- **Cifras:** `data/results/scenarios/` (no se sube a git).
- **Datos:** [MANIFEST.md](../data/MANIFEST.md).
- **Pruebas:** `tests/test_forecast_error.py`, `test_clearness.py`, `test_error_model.py`, `test_generator.py`, `test_checks.py`, `test_chain_effect.py`, `test_climatology.py` y `test_ensemble.py`.

## 1. Qué se genera

| Capa | Horizonte | Módulo | Salida |
|---|---|---|---|
| Escenarios del pronóstico | 14 días locales | `src/scenarios/generator.py` | `pv_scenarios_<pliegue>.npz` |
| Climatología | Bloques de 7 o 28 días, o cualquier día local | `src/scenarios/climatology.py` | Escenarios en memoria; tablas `climatologia_<pliegue>_<bloque>.parquet` |
| Ensemble de ECMWF | Hasta 15 días del servidor; 14 días locales completos | `src/scenarios/ensemble.py` | JSON bruto en `data/weather/ensemble/` y `EnsembleForecast` |

Los escenarios del pronóstico tienen dos capas. La primera es un pronóstico imperfecto `f`: ERA5 más un error que crece con la antelación. La segunda son los miembros del ensemble: climas posibles del horizonte dado `f`. La verdad (ERA5) cae dentro del abanico de miembros con la probabilidad nominal. El generador produce 100 miembros por origen y usa una semilla reproducible.

La climatología no necesita un pronóstico: genera directamente miembros con la distribución histórica de cada época del año. Sirve para el Monte Carlo de semanas y meses, cuya respuesta es un agregado (horas de suministro esperadas, probabilidad de algún corte), no un pronóstico de horas concretas.

El lector del ensemble de Open-Meteo es la otra vía para horizontes de hasta 14 días: cada miembro trae una trayectoria coherente de temperatura, irradiancia, nubosidad y viento que puede alimentar a la vez al modelo de demanda y a pvlib (G11). Todavía no está conectado al Monte Carlo.

## 2. Datos y corte temporal

| Archivo en `data/weather/` | Papel | Cómo se obtiene |
|---|---|---|
| `era5_sydney_2010_2013.parquet` | Verdad de ERA5 en los pliegues | `scripts/00_download_weather.py` (congelado) |
| `era5_sydney_1991_2010.parquet` | Climatología mensual del modelo de error | `scripts/02_download_era5_climatology.py` |
| `era5_sydney_recent.parquet` | Verdad reciente para medir el error del pronóstico | `scripts/01_download_forecast_archive.py` |
| `forecast_archive_ecmwf_ifs025_sydney.parquet` | Pronósticos archivados con antelación de 1 a 7 días | `scripts/01_download_forecast_archive.py` |
| `forecast_archive_gfs_seamless_sydney.parquet` | Referencia de otro modelo | `scripts/01_download_forecast_archive.py` |
| `ensemble/ecmwf_ifs025_<UTC>.json` | Previsión viva del ensemble de ECMWF | `python -m scripts.03_download_ensemble` |

- **Ajuste sin datos de los pliegues.** La climatología usa ERA5 de 1991 al 30 de junio de 2010. El error del pronóstico se ajusta con pronósticos archivados desde el 1 de julio de 2025 y ERA5 de las mismas fechas. Ningún periodo de validación o test entra en el ajuste.
- **ECMWF es el modelo del error; GFS queda como comparación.** `src/scenarios/error_model.py` usa `ecmwf_ifs025`; `src/scenarios/forecast_error.py` muestra el resumen de los dos modelos para comprobar que el error tiene el mismo orden.
- **Descargas vivas.** Los pronósticos archivados y el ensemble se descargan con los scripts; no se versionan. Sus valores pueden cambiar si Open-Meteo actualiza el servicio, así que las cifras de este documento corresponden a los archivos descargados en diciembre de 2026.

## 3. Índice de claridad y descomposición

`src/scenarios/clearness.py` separa el ciclo diario de la nubosidad:

- **Cielo despejado.** pvlib calcula la radiación de cielo despejado con el modelo de Ineichen, la misma ubicación y el mismo desfase solar que `src/generation/pv.py`. La turbidez de Linke es 2,0, elegida con `turbidity_sweep` sobre ERA5 de 2010-2013.
- **Índice de claridad diario (`kt`).** Energía global del día local dividido por la energía global de cielo despejado, con días completos de 23, 24 o 25 horas.
- **Descomposición.** pvlib obtiene la directa normal (DNI) y la difusa (DHI) a partir de la global con el modelo DISC, que fue el de menor error diario frente a la DNI y DHI de ERA5. `erbs` y `boland` quedan disponibles para comparar. El tope del índice de claridad horario es 1,1.

El generador perturba el `kt` diario y la temperatura media diaria, no la radiación directamente: así la noche sigue en cero y se conserva la forma horaria del día. Después descompone la nueva radiación global con DISC y llama a `specific_yield`. El lector del ensemble de ECMWF no usa DISC: pide directamente `direct_normal_irradiance` y `diffuse_radiation` a Open-Meteo.

## 4. Modelo de error

`src/scenarios/error_model.py` transforma cada variable diaria a puntuaciones normales con la distribución empírica de su mes en la climatología de 1991-2010. En ese espacio:

- El pronóstico con antelación `k` tiene correlación `rho_k` con la verdad.
- El error del pronóstico y el de los miembros tienen memoria AR(1) de un día al siguiente (`phi_forecast` y `phi_member`).
- El `kt` y la temperatura tienen correlación cruzada distinta en cada mes (`cross_corr_by_month`).

Con los pronósticos archivados se miden `rho`, `phi_forecast` y `phi_member` para las antelaciones 1 a 7. Desde el día 7, `rho` baja en línea recta hasta 0 el día 15 (sin habilidad predictiva) y la memoria de los errores se lleva suavemente hasta la de la climatología. El resultado se guarda en `data/processed/scenario_params.json`:

```
python scripts/01_download_forecast_archive.py
python scripts/02_download_era5_climatology.py
python -m src.scenarios.error_model
```

El ajuste tarda poco y no usa los datos de 2010-2013. Los parámetros incluyen la climatología mensual, `rho`, las dos memorias, la memoria de la climatología y la correlación `kt`-temperatura de cada mes.

## 5. Generador de escenarios para 14 días

`src/scenarios/generator.py` recorre los orígenes de un pliegue y, para cada uno, genera:

1. Un pronóstico `f` a partir de la verdad diaria de ERA5 y del modelo de error.
2. Los miembros a partir de `f`, con la correlación y la memoria del modelo.
3. La radiación global horaria con la forma del día de ERA5 y el `kt` diario perturbado.
4. La temperatura horaria trasladando la anomalía diaria a la forma horaria de ERA5.
5. El rendimiento FV (kWh/kWp) con `specific_yield`, usando el viento de ERA5 y la descomposición DISC.

Cada origen usa un generador aleatorio derivado de la semilla global, así que la generación es reproducible. La salida es `data/results/scenarios/pv_scenarios_<pliegue>.npz`:

| Array | Forma | Contenido |
|---|---|---|
| `forecast_yield` | `(orígenes, 337)` | Rendimiento FV del pronóstico imperfecto, kWh/kWp |
| `member_yield` | `(orígenes, miembros, 337)` | Rendimiento FV de cada miembro |
| `forecast_temperature` | `(orígenes, 337)` | Temperatura horaria del pronóstico, °C |
| `member_temperature` | `(orígenes, miembros, 337)` | Temperatura horaria de cada miembro |
| `forecast_kt` | `(orígenes, 14)` | `kt` diario del pronóstico |
| `member_kt` | `(orígenes, miembros, 14)` | `kt` diario de cada miembro |
| `truth_kt` | `(orígenes, 14)` | `kt` diario de ERA5 |
| `origins` | `(orígenes,)` | Instante del origen en UTC, sin zona horaria |

Las 337 columnas cubren el horizonte máximo de 14 días, incluido el día de 25 horas; fuera del horizonte las celdas son NaN. El generador se ejecuta con:

```
python -m src.scenarios.generator
```

Acepta `--folds`, `--members`, `--seed` y `--origins` para reducir una prueba. Con 100 miembros y los dos pliegues completos tarda varios minutos y ocupa unos 100 MB por pliegue.

## 6. Comprobaciones de los escenarios

`src/scenarios/checks.py` compara los escenarios con ERA5 y con la generación medida. `src/scenarios/chain_effect.py` mide además el efecto en horas de suministro con la batería y el consumo real. Las tablas quedan en `data/results/scenarios/`.

```
python -m src.scenarios.checks
python -m src.scenarios.chain_effect
```

**Error del `kt`.** En validación, el error absoluto medio del pronóstico simulado va de 0,073 el día 1 a 0,161 el día 7, frente a 0,074 y 0,139 del pronóstico real de ECMWF. La correlación simulada va de 0,90 el día 1 a 0,56 el día 7, muy cerca de la medida (0,89 y 0,56).

**Cobertura de la verdad.** Los intervalos centrales de los miembros cubren la verdad cerca de lo nominal (esperado 50 % y 80 %):

| Pliegue | `kt`, 50 % / 80 % | Energía FV diaria, 50 % / 80 % |
|---|---|---|
| Validación | 49,7 % / 77,6 % | 50,9 % / 78,5 % |
| Test | 51,5 % / 80,5 % | 52,6 % / 81,5 % |

**Rachas de días nublados de invierno.** En secuencias de 14 días de junio a agosto, los miembros generan más rachas de dos días nublados que ERA5 (8,1 % frente a 2,5 % en validación; 5,4 % frente a 2,5 % en test). Las rachas de tres o más días son raras (0,5–0,9 %). El pronóstico puntual reproduce pocas rachas.

**Variabilidad diaria de invierno.** El coeficiente de variación de la energía FV diaria de los miembros en invierno es 0,306 en validación y 0,294 en test, parecido a ERA5 (0,320 y 0,316) y por debajo de la generación medida (0,435 y 0,419). La diferencia con la medida es la limitación conocida de ERA5 y de pvlib (G12, [simulacion.md](simulacion.md), sección 5).

**Efecto en horas de suministro.** Con el consumo real y la batería dimensionada, el error medio del pronóstico imperfecto por día de horizonte es de 0,15, 0,25 y 0,41 horas para las antelaciones 1-3, 4-7 y 8-14 en validación, y de 0,08, 0,15 y 0,31 horas en test. El intervalo P10-P90 de los miembros contiene las horas de suministro reales en el 97–99 % de los días.

## 7. Climatología para semanas y meses

`src/scenarios/climatology.py` genera escenarios horarios con la climatología de ERA5 de 1991-2010. La serie solo tiene radiación global y temperatura, así que el viento se fija en su media de ERA5 (3 m/s); su efecto en el rendimiento diario es menor del 1 %. Los tres métodos disponibles son:

- **`climatologia` (paramétrico).** Puntuaciones normales mensuales con memoria AR(1) y correlación `kt`-temperatura, como el modelo de error pero sin pronóstico. Perfil horario medio de `kt` y anomalía media de temperatura por mes. Es la base recomendada: es la más simple y comparte el modelo en puntuaciones normales con los escenarios de 14 días.
- **`analogos`.** Bloques de 7 días de días reales de la climatología, elegidos entre los cercanos en el calendario (ventana de 15 días).
- **`markov`.** Cadena de Markov de tres tipos de cielo (cubierto, parcialmente nublado, despejado) dentro de cada estación; después se elige un día real de la misma época y tipo.

La validación compara la distribución del rendimiento FV de bloques de invierno de 7 y 28 días con la observada en cada pliegue (`climatologia_<pliegue>_<bloque>.parquet`). Los tres métodos dan distribuciones parecidas; como referencia, la climatología paramétrica da:

| Pliegue | Bloque | CV observado | CV simulado | KS | Sesgo de la media |
|---|---|---|---|---|---|
| Validación | Semana | 0,185 | 0,209 | 0,167 | +6,6 % |
| Validación | Mes | 0,151 | 0,148 | 0,286 | +5,9 % |
| Test | Semana | 0,253 | 0,209 | 0,101 | −1,6 % |
| Test | Mes | 0,172 | 0,149 | 0,228 | −6,4 % |

Los análogos y Markov aparecen en las mismas tablas. El sesgo cambia de signo entre pliegues, como era de esperar en una climatología fija. La climatología no se usa todavía en el Monte Carlo de semanas y meses.

Para generar escenarios desde código:

```python
import numpy as np
from src.scenarios.climatology import daily_yield, generate_climatology

rng = np.random.default_rng(0)
result = generate_climatology("2012-07-01", 7, 100, "climatologia", rng)
result["specific_yield"].shape  # (100, horas de 7 días locales)
daily_yield(result).shape       # (100, 7): kWh/kWp de cada día
```

La tabla de validación se genera con:

```
python -m src.scenarios.climatology
```

Acepta `--folds`, `--members` y `--seed`.

## 8. Ensemble de Open-Meteo para 14 días

`src/scenarios/ensemble.py` lee la previsión de 51 miembros de ECMWF (`ecmwf_ifs025`) de la API de ensemble de Open-Meteo:

| Parámetro | Valor |
|---|---|
| Endpoint | `https://ensemble-api.open-meteo.com/v1/ensemble` |
| Modelo | `ecmwf_ifs025` |
| Miembros | `control`, `member01` … `member50` (51 series) |
| Coordenadas | `-33.8688, 151.2093` (Sydney CBD) |
| Días | `forecast_days=15` |
| Zona horaria | `Australia/Sydney` |
| Formato de tiempo | `timeformat=unixtime` |
| Viento | `wind_speed_unit=ms` |
| Variables | `temperature_2m`, `cloud_cover`, `shortwave_radiation`, `direct_normal_irradiance`, `diffuse_radiation`, `wind_speed_10m` |

- **Control y miembros.** El campo sin sufijo es el control, no la media; se etiqueta `control` y los 50 perturbados van de `member01` a `member50`.
- **Tiempo.** Open-Meteo devuelve el instante UTC de **inicio** de cada hora. El lector suma una hora para usar el índice UTC de **final** de hora del proyecto, la misma convención que ERA5, `ForecastGrid` y pvlib. El día local se obtiene de la hora local de inicio, así que el horizonte de 14 días locales tiene 335, 336 o 337 horas según haya cambio de horario.
- **Unidades.** Se validan °C para temperatura, % para nubosidad, W/m² para radiación y m/s para viento. No se derivan DNI ni difusa con DISC: se piden directamente a la API.
- **Horizonte.** `EnsembleForecast.horizon(start=None, days=14)` recorta días locales completos. `select_horizon` exige que el tramo esté completo y sin valores no finitos; los NaN de los días descartados no impiden usar el resto.
- **Caché bruta.** `python -m scripts.03_download_ensemble` guarda el JSON en `data/weather/ensemble/ecmwf_ifs025_<UTC>.json`, sin sobrescribir un archivo existente. Es una previsión viva: Open-Meteo la sustituye en cada actualización y el archivo no se sube a git.

Uso desde código:

```python
from src.scenarios.ensemble import read_ensemble, member_weather, member_temperature

forecast = read_ensemble("data/weather/ensemble/ecmwf_ifs025_20261227T052004Z.json")
horizon = forecast.horizon()                 # 14 días locales completos
weather = member_weather(horizon, "member01")  # listo para specific_yield
temperature = member_temperature(horizon, "member01")
```

`member_weather` devuelve un DataFrame con las columnas que necesita `specific_yield`, incluido el viento como `wind_speed_10m_ms`; `member_temperature` devuelve la serie de temperatura para `weather_features`. Para el modelo de demanda hay que anteponerle las 168 horas observadas anteriores al origen: el lector solo garantiza el índice y la serie correctos, no calcula el pronóstico. El Monte Carlo que una cada miembro con la demanda y la FV está pendiente.

Comprobación con la API real, fuera de `pytest`, el 27 de diciembre de 2026: la descarga devolvió 51 miembros, 15 días locales (360 horas), un horizonte de 14 días de 336 horas y rendimientos diarios por miembro entre 4,43 y 5,44 kWh/kWp/día en Sídney. Las pruebas de `tests/test_ensemble.py` no usan la red: parseo, miembros, unidades, horizontes con cambio de horario, rechazo de datos inválidos, adaptadores y descarga simulada.

## 9. Limitaciones y lo que falta

- **Calibración del error (G9).** Los parámetros salen de pronósticos de 2025-2026, no de 2010-2013, y suponen que la habilidad de ECMWF se mantiene. El sesgo del pronóstico simulado es pequeño (de −0,04 a +0,05 en `kt`) y cambia de signo entre pliegues; el medido se mantiene en +0,03 a +0,05. Es la mejor cota disponible sin un archivo histórico de pronósticos.
- **Climatología (G10).** Solo usa radiación global y temperatura; el viento se fija en 3 m/s. La respuesta de semanas y meses es un agregado, no una hora concreta. Los métodos están implementados, pero falta conectarlos al Monte Carlo.
- **Coherencia demanda-FV (G11).** El lector del ensemble ya prepara el clima de cada miembro para pvlib y para `weather_features`, pero el Monte Carlo debe anteponer 168 horas de historia y emparejar cada miembro con el modelo de demanda. Además, el bootstrap de residuos de LightGBM debe hacerse en bloques de 24 horas ([formato_residuos.md](formato_residuos.md)).
- **Un solo punto (G12).** Todos los hogares comparten el mismo clima y el mismo rendimiento específico; el único ajuste por hogar es la capacidad instalada y su factor de calibración.
- **Validación con la API viva.** La descarga del ensemble se comprueba con la API real y con respuestas sintéticas; Open-Meteo puede cambiar el modelo o el formato. El lector falla de forma explícita si faltan miembros, cambian las unidades o los días locales no están completos.

## 10. Archivos y comandos

| Archivo | Contenido |
|---|---|
| `src/scenarios/forecast_error.py` | Error de los pronósticos archivados por antelación |
| `src/scenarios/clearness.py` | Cielo despejado, índice de claridad y descomposición |
| `src/scenarios/error_model.py` | Ajuste de la climatología y del modelo de error |
| `src/scenarios/generator.py` | Escenarios de 14 días y rendimiento FV |
| `src/scenarios/checks.py` | Error, cobertura, rachas y variabilidad de invierno |
| `src/scenarios/chain_effect.py` | Efecto de los escenarios en horas de suministro |
| `src/scenarios/climatology.py` | Escenarios climatológicos de semanas y meses |
| `src/scenarios/ensemble.py` | Lector, descarga y adaptadores del ensemble de ECMWF |
| `scripts/01_download_forecast_archive.py` | Pronósticos archivados y ERA5 reciente |
| `scripts/02_download_era5_climatology.py` | ERA5 de 1991 a junio de 2010 |
| `scripts/03_download_ensemble.py` | Previsión bruta del ensemble |

Orden para reproducir las cifras de este documento:

```
python scripts/01_download_forecast_archive.py
python scripts/02_download_era5_climatology.py
python -m src.scenarios.error_model
python -m src.scenarios.generator
python -m src.scenarios.checks
python -m src.scenarios.chain_effect
python -m src.scenarios.climatology
python -m scripts.03_download_ensemble
```

Las salidas se guardan en `data/processed/scenario_params.json`, `data/results/scenarios/` y `data/weather/ensemble/`; git ignora esas carpetas.
