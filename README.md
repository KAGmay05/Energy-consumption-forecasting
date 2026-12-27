# Energy-consumption-forecasting

Proyecto de aprendizaje automático para predecir el consumo de portadores energéticos y estimar cuánto dura la autonomía energética a partir de la capacidad fotovoltaica y los datos meteorológicos.

**Estado (diciembre de 2026).** Los datos están preparados y la generación FV con pvlib, validada. La simulación de la batería y la métrica de cadena están hechas. LightGBM pasa el umbral, la media de 7 días, en validación y en test. LightGBM cuantílico y el TFT, los dos calibrados con CQR, están evaluados en validación: LightGBM da intervalos algo mejores y el TFT queda más cerca de la cobertura nominal. El modelo de semanas y meses baja su umbral en 15 de 16 casos, en validación y en test. Los escenarios de clima y rendimiento FV están implementados y validados, y el lector del ensemble de ECMWF está listo; lo siguiente es el Monte Carlo (paso 4 del [Plan](Plan.md#5-orden-de-implementación)). Las cifras de consumo están en [resultados.md](docs/modelado/resultados.md), las de generación FV en [generacion.md](docs/modelado/generacion.md), las de la batería en [simulacion.md](docs/modelado/simulacion.md) y las de los escenarios en [escenarios.md](docs/modelado/escenarios.md).

- [Mapa del proyecto](#mapa-del-proyecto)
- [Cómo preparar los datos](#cómo-preparar-los-datos)
- [Cómo se genera la FV](#cómo-se-genera-la-fv)
- [Cómo se simula la batería](#cómo-se-simula-la-batería)
- [Cómo se generan los escenarios de clima](#cómo-se-generan-los-escenarios-de-clima)
- [Cómo se evalúan los modelos](#cómo-se-evalúan-los-modelos)

## Mapa del proyecto

### Si es tu primera vez

1. Leer el [Plan](Plan.md): qué se va a hacer y en qué orden.
2. [Preparar los datos](#cómo-preparar-los-datos).
3. Ver con qué datos se trabaja, en [final_dataset.ipynb](notebooks/preprocessing/final_dataset.ipynb).
4. Leer las reglas comunes de los modelos, en [decisiones.md](docs/modelado/decisiones.md).
5. Mirar qué hay que superar, en [resultados.md](docs/modelado/resultados.md).

### Dónde está cada cosa

| Si buscas... | Está en |
|---|---|
| Qué modelos se harán y en qué orden | [Plan.md](Plan.md) |
| Por qué se eligieron esos métodos, según la literatura | [estado_del_arte.md](estado_del_arte.md) |
| De dónde sale cada archivo de datos, su ficha, su huella, sus columnas y su licencia | [docs/data/MANIFEST.md](docs/data/MANIFEST.md) |
| Qué les falta a los datos y cómo se trata (G1 a G17) | [docs/data/gaps.md](docs/data/gaps.md) |
| Cómo se miden los modelos y qué se ha decidido sobre ellos | [docs/modelado/decisiones.md](docs/modelado/decisiones.md) |
| Qué error tiene cada modelo y cuál hay que superar | [docs/modelado/resultados.md](docs/modelado/resultados.md) |
| Cómo se construyó LightGBM y qué se probó | [docs/modelado/lightgbm.md](docs/modelado/lightgbm.md) |
| Cómo se entrena el TFT y cómo se comparan los cuantiles de varios modelos | [docs/modelado/tft.md](docs/modelado/tft.md) |
| Cómo quedan los cuantiles del TFT frente a los de LightGBM, por día y por segmento | [docs/modelado/resultados_tft_vs_lightgbm.md](docs/modelado/resultados_tft_vs_lightgbm.md) |
| Qué formato tienen los residuos de LightGBM y cómo se usan en el Monte Carlo | [docs/modelado/formato_residuos.md](docs/modelado/formato_residuos.md) |
| Cómo se calcula la generación FV, su contrato y su validación | [docs/modelado/generacion.md](docs/modelado/generacion.md) |
| Cómo se simula la batería, sus parámetros y la métrica de cadena | [docs/modelado/simulacion.md](docs/modelado/simulacion.md) |
| Cómo se pronostica la energía de semanas y meses, y el formato de sus cuantiles | [docs/modelado/semanas_meses.md](docs/modelado/semanas_meses.md) |
| Cómo se generan los escenarios de clima y rendimiento FV para el Monte Carlo | [docs/modelado/escenarios.md](docs/modelado/escenarios.md) |

### Los cuadernos, en orden de lectura

| | Cuaderno | Contenido |
|---|---|---|
| Datos | [weather_exploration.ipynb](notebooks/preprocessing/weather_exploration.ipynb) | Revisión de ERA5 y justificación de los cambios de `weather.py` |
| Datos | [ausgrid_exploration.ipynb](notebooks/preprocessing/ausgrid_exploration.ipynb) | Revisión de Ausgrid y justificación de los cambios de `ausgrid.py` |
| Datos | [final_dataset.ipynb](notebooks/preprocessing/final_dataset.ipynb) | Descripción del conjunto final: filas, columnas, marcas de calidad y notas de uso |
| Modelado | [forecasting_eda.ipynb](notebooks/models/forecasting_eda.ipynb) | Análisis exploratorio para el pronóstico de la demanda (solo 2010-2011 y 2011-2012; 2012-2013 se reserva para el test): calendario, distribución del consumo, diferencias entre hogares, estacionalidades, dependencia temporal y relación con el clima. Sus preguntas abiertas se responden en [decisiones.md](docs/modelado/decisiones.md), sección 9 |
| Modelado | [baselines.ipynb](notebooks/models/baselines.ipynb) | Modelos de referencia y umbral de medición |
| Modelado | [modelo_lightgbm.ipynb](notebooks/models/modelo_lightgbm.ipynb) | LightGBM frente al umbral: error por paso y por día, sesgo, segmentos e importancia de las variables con SHAP |
| Modelado | [modelo_lightgbm_cuantiles.ipynb](notebooks/models/modelo_lightgbm_cuantiles.ipynb) | LightGBM cuantílico, con y sin CQR, frente al umbral de cuantiles, y comprobación de los residuos para el Monte Carlo |
| Modelado | [resultados_test.ipynb](notebooks/models/resultados_test.ipynb) | Resultados en test (2012-2013): LightGBM frente al umbral y la ola de calor de enero de 2013 |
| Modelado | [modelo_semanas_meses.ipynb](notebooks/models/modelo_semanas_meses.ipynb) | Energía de bloques de 7 y 28 días frente a su umbral: error por antelación y por época, variantes probadas e intervalos |
| Generación | [generacion_pvlib.ipynb](notebooks/generation/generacion_pvlib.ipynb) | Generación FV con pvlib: validación contra la generación medida, averías de GG y calibración por hogar |
| Simulación | [simulacion_parametros.ipynb](notebooks/simulation/simulacion_parametros.ipynb) | Parámetros de la batería y dimensionado de los paneles para la simulación |
| Simulación | [simulacion_ejemplo_casas.ipynb](notebooks/simulation/simulacion_ejemplo_casas.ipynb) | Recorrido de la simulación con tres casas y cinco días de invierno: tamaños, batería hora a hora y resumen diario |
| Simulación | [simulacion_metrica_cadena.ipynb](notebooks/simulation/simulacion_metrica_cadena.ipynb) | Métrica de cadena: el error de la media de 7 días medido en horas con suministro, por día de horizonte, según haya o no cortes y por mes |

### Las carpetas

```
docs/data/           Documentación de los datos
docs/modelado/       Decisiones y resultados de los modelos
notebooks/           Análisis, con una subcarpeta por cada carpeta de src/:
  preprocessing/     Revisión de los datos y descripción del conjunto final
  models/            Pronóstico del consumo
  generation/        Generación FV
  simulation/        Simulación de la batería
src/preprocessing/   Preparación de los datos
src/features/        Calendario, clima y marcas
src/evaluation/      Pliegues, métricas y segmentos
src/models/          Modelos
src/generation/      Generación FV con pvlib, calibración y validación
src/simulation/      Batería, simulación de referencia y métrica de cadena
src/scenarios/       Modelo de error, escenarios de clima y FV, climatología y ensemble
tests/               Pruebas del código
scripts/             Descarga de datos (ERA5, pronósticos archivados, climatología y ensemble),
                     validación, calibración y sensibilidad de la FV y elección de la
                     configuración de semanas y meses
data/                Datos y resultados. No se suben a git
```

### Dónde va lo nuevo

| Qué | Dónde |
|---|---|
| Un modelo de consumo | Código en `src/models/`, pruebas en `tests/`, cuaderno `notebooks/models/modelo_<nombre>.ipynb` y sus cifras en [resultados.md](docs/modelado/resultados.md#3-cómo-añadir-un-modelo) |
| Variables que usan varios modelos | `src/features/` |
| Una decisión que afecta a varios modelos | [decisiones.md](docs/modelado/decisiones.md). Si solo afecta a uno, en su cuaderno |
| La generación FV | `src/generation/`, `notebooks/generation/generacion_<nombre>.ipynb` y `docs/modelado/generacion.md` |
| La batería y Monte Carlo | `src/simulation/`, `notebooks/simulation/simulacion_<nombre>.ipynb` y `docs/modelado/simulacion.md` |
| Los escenarios de clima y rendimiento FV | `src/scenarios/`, `scripts/` y `docs/modelado/escenarios.md` |
| Un archivo de datos | [MANIFEST.md](docs/data/MANIFEST.md) |
| Una carencia de los datos | [gaps.md](docs/data/gaps.md), con el número siguiente (G18, G19...) |

Las carpetas y los documentos que aún no existen se crean al empezar esa parte.

## Cómo preparar los datos

Los datos no se suben al repositorio. Hay que descargarlos y ejecutar los scripts de preprocesamiento, que generan el conjunto final en `data/processed/`.

### 1. Instalar las dependencias

```
pip install -r requirements.txt
```

Para abrir los notebooks también hace falta Jupyter (`pip install jupyter`).

### 2. Descargar los datos originales

**Ausgrid (consumo y generación fotovoltaica).** Descargar `ausgrid.zip`, el archivo compartido del equipo, y extraer los tres CSV:
https://drive.google.com/file/d/1uF5bdWaEl-Q6VyxT9G-PVJkpbHZQEEcx/view?usp=sharing

También se puede obtener del espejo original, https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip, renombrando los CSV como se indica en [MANIFEST.md](docs/data/MANIFEST.md). Los tres archivos van en `data/raw/`:

```
data/raw/ausgrid_2010_2011.csv
data/raw/ausgrid_2011_2012.csv
data/raw/ausgrid_2012_2013.csv
```

**ERA5 (clima de Sídney).** Descargar `weather_task1.zip`, el archivo compartido del equipo:
https://drive.google.com/file/d/1Qde4yv6pQ_0q-lKonvf8FKOLE9zpr0bd/view?usp=sharing

y extraer el parquet en `data/weather/era5_sydney_2010_2013.parquet`. Este archivo es una versión congelada: no conviene volver a generarlo con `scripts/00_download_weather.py`, porque Open-Meteo puede devolver valores algo distintos y la huella dejaría de coincidir.

**Clima normal de 1981 a 2010.** Solo hace falta para el modelo de semanas y meses. Va en `data/weather/era5_sydney_1981_2010.parquet` y se descarga con `python -m scripts.01_download_climatology`, que tarda varios minutos (ficha y huella en [MANIFEST.md](docs/data/MANIFEST.md)).

**Datos para los escenarios de clima.** Los escenarios de 14 días y la climatología necesitan además `era5_sydney_1991_2010.parquet`, `era5_sydney_recent.parquet` y los pronósticos archivados; se descargan con `python scripts/02_download_era5_climatology.py` y `python scripts/01_download_forecast_archive.py`. El ensemble de ECMWF se descarga con `python -m scripts.03_download_ensemble`. Detalle en [escenarios.md](docs/modelado/escenarios.md) y fichas en [MANIFEST.md](docs/data/MANIFEST.md).

Los scripts de preprocesamiento comprueban la huella SHA-256 de cada archivo con la registrada en [MANIFEST.md](docs/data/MANIFEST.md) y se detienen si no coincide.

### 3. Ejecutar el preprocesamiento

Desde la raíz del proyecto y en este orden:

```
python -m src.preprocessing.weather
python -m src.preprocessing.ausgrid
python -m src.preprocessing.merge
```

**`weather.py`** valida ERA5, pasa el viento a m/s y lo recorta al período de Ausgrid.
- Lee: `data/weather/era5_sydney_2010_2013.parquet`
- Genera: `data/processed/era5_processed.parquet`

**`ausgrid.py`** une los tres años, convierte las fechas, resuelve el horario de verano, pasa a horas UTC, calcula el consumo total y añade las marcas de calidad.
- Lee: `data/raw/ausgrid_2010_2011.csv`, `ausgrid_2011_2012.csv` y `ausgrid_2012_2013.csv`
- Genera: `data/processed/ausgrid_processed.parquet`

**`merge.py`** une Ausgrid con ERA5 por hora UTC.
- Lee: los dos archivos anteriores
- Genera: `data/processed/ausgrid_era5_joined.parquet`

El proceso completo tarda alrededor de un minuto. **El archivo que se usa para los modelos es `ausgrid_era5_joined.parquet`**: una fila por hogar y hora, con el consumo, la generación, las marcas de calidad y el clima. Los otros dos son pasos intermedios.

## Cómo se genera la FV

Después del preprocesamiento, desde la raíz del proyecto:

```
python -m src.generation.matrix
python -m src.generation.calibration
```

`matrix.py` calcula con pvlib y ERA5 el rendimiento por kWp (`data/processed/pv_specific_yield.parquet`). `calibration.py` estima un factor por hogar con la generación medida de 2010-11 (`data/processed/pv_home_factors.parquet`). Después, la matriz FV se carga así:

```python
from src.evaluation.panel import load_panel
from src.generation.matrix import load_pv_matrix

panel = load_panel(columns=("demand_kwh",))
pv = load_pv_matrix(panel, calibrated=True)  # kWh por hora, (hogares, horas), igual que demand_kwh
```

La matriz física (sin `calibrated=True`) no usa ninguna medida de los hogares. El contrato, los supuestos y la validación están en [generacion.md](docs/modelado/generacion.md). Para repetir la validación: `python -m scripts.validate_generation`, o el cuaderno [generacion_pvlib.ipynb](notebooks/generation/generacion_pvlib.ipynb).

## Cómo se simula la batería

Después de generar la FV, desde la raíz del proyecto:

```
python -m src.simulation.real_data
python -m src.simulation.chain
```

`real_data.py` simula la batería de los 300 hogares con el consumo real y la FV de pvlib en los dos pliegues, y guarda el resumen diario en `data/results/battery/battery_real_*_daily.csv`. `chain.py` calcula la métrica de cadena de la media de 7 días en el pliegue de validación: el error de un pronóstico de consumo medido en horas con suministro. Cualquier modelo de consumo se evalúa igual:

```python
from src.simulation.chain import chain_hours, chain_metrics

result = chain_hours(panel, pv, grid, y_pred)  # panel con demand_kwh y cl_estimated
chain_metrics(result)  # error y sesgo en horas por día de horizonte
```

Los parámetros, los resultados y las limitaciones están en [simulacion.md](docs/modelado/simulacion.md).

## Cómo se generan los escenarios de clima

Los escenarios de clima y rendimiento FV se generan después de tener ERA5 y la matriz FV:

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

`error_model.py` ajusta la climatología y el modelo de error y guarda `data/processed/scenario_params.json`. `generator.py` crea `data/results/scenarios/pv_scenarios_<pliegue>.npz` (pronóstico y miembros para 14 días). `checks.py` y `chain_effect.py` validan los escenarios, y `climatology.py` compara los métodos de semanas y meses. `03_download_ensemble` guarda una previsión viva de 51 miembros del ensemble de ECMWF en `data/weather/ensemble/`. Las salidas de datos y resultados no se suben a git.

El método, el formato de los archivos, las cifras de validación y las limitaciones están en [escenarios.md](docs/modelado/escenarios.md). El Monte Carlo que usará estos escenarios está pendiente.

## Cómo se evalúan los modelos

Las reglas de evaluación están en [decisiones.md](docs/modelado/decisiones.md). El código que las aplica:

| Módulo | Contenido |
|---|---|
| `src/features/calendar.py` | Hora local y estándar, festivos de NSW, Navidad, tipo de día y estación |
| `src/features/vacancy.py` | Marca de casa vacía, solo para evaluar |
| `src/features/weather.py` | Clima de cada hora a partir de ERA5: temperatura, media y máxima del día, grados de frío y de calor. También lee el clima de 1981 a 2010 |
| `src/features/climate_response.py` | Respuesta de cada hogar al calor y al frío en el periodo de ajuste |
| `src/evaluation/panel.py` | Matrices hogar × hora a partir de `ausgrid_era5_joined.parquet` |
| `src/evaluation/splits.py` | Pliegues, orígenes, horizonte y horas que se evalúan |
| `src/evaluation/segments.py` | Segmentos: tipo de día, estación, Navidad, calor y casa vacía |
| `src/evaluation/metrics.py` | MASE, MAE, sesgo y error de la energía diaria |
| `src/evaluation/quantile_metrics.py` | Cobertura, anchura, pinball y Winkler de cuantiles e intervalos |
| `src/evaluation/cqr.py` | Calibración CQR de intervalos ya calculados |
| `src/evaluation/comparar_cuantiles.py` | Compara los cuantiles de varios modelos (TFT, LightGBM con CQR) |
| `src/evaluation/runner.py` | Prepara la evaluación de un pliegue y guarda las tablas |
| `src/models/baselines.py` | Los cinco modelos de referencia horarios y la referencia de cuantiles |
| `src/models/energy_baselines.py` | Referencias para semanas y meses: energía de bloques de 7 y 28 días |
| `src/models/energy_model.py` | Modelo de energía para semanas y meses, con cuantiles ([semanas_meses.md](docs/modelado/semanas_meses.md)) |
| `src/models/lightgbm_model.py` | LightGBM global para el consumo horario a 14 días |
| `src/models/lightgbm_quantiles.py` | LightGBM cuantílico calibrado con CQR, y residuos para el Monte Carlo |
| `src/models/tft_model.py` | TFT cuantílico a 14 días ([tft.md](docs/modelado/tft.md)) |

Las referencias se evalúan en el pliegue de validación con:

```
python -m src.models.baselines
```

Tarda unos minutos y guarda en `data/results/` las tablas (`referencias_validacion_*.parquet` y, de la referencia de cuantiles, `referencia_cuantiles_validacion_*.parquet`), sus cuantiles (`cuantiles_cuantiles_28_dias_validacion.npz`, para `comparar_cuantiles`) y los umbrales (`umbral_validacion_*.parquet`). El cuaderno [baselines.ipynb](notebooks/models/baselines.ipynb) los lee, y las cifras están en [resultados.md](docs/modelado/resultados.md). El pliegue de test solo se ejecuta si se pide de forma explícita, con `--fold test --confirmo-test`, y una sola vez por modelo ([decisiones.md](docs/modelado/decisiones.md), sección 2). Las referencias y LightGBM ya se han ejecutado en test: sus cifras están en [resultados.md](docs/modelado/resultados.md), secciones 1.7 y 2.1.

LightGBM se entrena y se evalúa igual:

```
python -m src.models.lightgbm_model
```

Tarda unos 6 minutos. Guarda las tablas en `data/results/lightgbm_validacion_*.parquet`, el modelo en `lightgbm_validacion.txt` y la matriz de pronósticos en kWh, para la simulación de la batería, en `lightgbm_validacion_pronostico.npz` (se lee con `load_forecast` de `src/models/lightgbm_model.py`).

Su versión cuantílica, calibrada con CQR:

```
python -m src.models.lightgbm_quantiles
```

Guarda en `data/results/` las tablas, los cuantiles sin calibrar y calibrados (`cuantiles_lightgbm_validacion.npz` y `cuantiles_lightgbm_cqr_validacion.npz`, de 1 GB cada uno; con `--salida` se guardan en otra carpeta) y los residuos para el Monte Carlo (`residuos_lightgbm_validacion.npz`, explicados en [formato_residuos.md](docs/modelado/formato_residuos.md)).

El modelo de semanas y meses no pronostica horas, sino la energía de bloques de 7 y 28 días. Necesita el clima normal de 1981 a 2010 ([sección 2](#2-descargar-los-datos-originales) de los datos):

```
python -m src.models.energy_model
```

Guarda en `data/results/` las tablas (`energia_validacion_*.parquet`) y los cuantiles de cada bloque (`bloques_semana_validacion.npz` y `bloques_mes_validacion.npz`, explicados en [semanas_meses.md](docs/modelado/semanas_meses.md)).

El TFT se entrena con PyTorch, y conviene usar una GPU:

```
python -m src.models.tft_model --dry-run
python -m src.models.tft_model
```

El primer comando solo comprueba los datos y prepara las ventanas, sin entrenar. El resto de las opciones, y cómo comparar sus cuantiles con los de LightGBM, están en [tft.md](docs/modelado/tft.md).

Cualquier otro modelo se evalúa entregando sus pronósticos como una matriz `y_pred` de forma (hogares, orígenes, 337), alineada con el `ForecastGrid` del pliegue:

```python
from src.evaluation.runner import evaluate_forecast, prepare
from src.evaluation.splits import VALIDATION

context = prepare(VALIDATION)  # panel, grid, valores reales, máscara, escalas y segmentos
tables = evaluate_forecast(context, y_pred)
```

`tables` es un diccionario de tablas: por paso, por día de horizonte, por hora, día y noche, energía diaria y por segmento.

Los tests no necesitan los datos. La prueba de entrenamiento del TFT se omite si no están instaladas sus bibliotecas. Se ejecutan desde la raíz del proyecto:

```
python -m pytest
```
