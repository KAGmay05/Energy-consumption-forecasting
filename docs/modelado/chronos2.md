# Chronos-2 sin entrenar

Equipo 3 · Diciembre de 2026

Este documento explica cómo se usa Chronos-2 para pronosticar el consumo y qué se ha decidido sobre él. El código está en [chronos2_model.py](../../src/models/chronos2_model.py), el análisis en [modelo_chronos2.ipynb](../../notebooks/models/modelo_chronos2.ipynb) y las cifras en [resultados.md](resultados.md). Las reglas de evaluación son las de [decisiones.md](decisiones.md) y no cambian.

## 1. Qué es y para qué se usa

Chronos-2 [17] es un modelo fundacional: un *transformer* de 120 millones de parámetros, entrenado por Amazon con series reales y sintéticas de muchos campos. Se usa **sin entrenar con nuestros datos** (*zero-shot*): en cada origen lee la historia del hogar y da el pronóstico.

Responde a una pregunta distinta de la de LightGBM y el TFT: cuánto se consigue sin entrenar nada. Si se acerca a ellos, serviría para un hogar nuevo con unas semanas de historia.

## 2. Qué recibe y qué devuelve

| | Contenido |
|---|---|
| Historia | `demand_kwh` del hogar en las horas que terminan en *t0* o antes. Se prueban 2048 horas (85 días) y 8192 (341 días), el máximo del modelo. Los huecos se pasan como NaN |
| Calendario | Hora local, tipo de día (laborable, sábado, domingo o festivo) y la marca de laborable, que excluye Navidad |
| Temperatura | La de la hora, y la media y la máxima del día. Es la de ERA5, un pronóstico perfecto (G9), como en los demás modelos |
| Salida | 21 cuantiles de cada una de las 337 horas, en una sola pasada. Se guardan los siete comunes y la media |

- **El modelo no recibe las fechas.** Solo ve posiciones: sin el calendario no sabe que mañana es domingo ni que ha cambiado el horario. Por eso va como covariable.
- **Hora y tipo de día son categorías.** La librería las cambia por el consumo medio del propio hogar en cada una, calculado solo con la historia que recibe el modelo. No se usa nada posterior al origen.
- **No se normaliza el consumo.** El modelo ya estandariza cada serie.
- **Cada hogar se pronostica por separado.** La opción de compartir información entre hogares (`cross_learning`) no se usa, porque el resultado dependería de qué hogares caen en el mismo lote.

## 3. Decisiones

- **El pronóstico puntual es la media, calculada con los 21 cuantiles** (`mean_from_quantiles`). La librería llama `mean` a la mediana, que subestima el consumo ([decisiones.md](decisiones.md), sección 3).
- **CQR con los mismos 42 orígenes que los demás modelos,** del 7 de mayo al 17 de junio. Como el modelo no se entrena, esos orígenes le son ajenos y no hace falta reservar datos ni reentrenar. Se entregan los cuantiles con y sin calibrar. La media no se calibra: es la misma en los dos archivos.
- **La configuración se elige con un piloto en validación:** 45 orígenes, uno de cada 8, y 100 hogares, uno de cada 3. Compara tres variantes (sin covariables, con calendario, y con calendario y temperatura) con 2048 horas, y la completa con 8192. Gana la de menos pinball media. La historia de 8192 horas cuesta unas cuatro veces más y solo se elige si baja la pinball al menos 0,003. El umbral se recalcula sobre esas mismas horas y hogares. **Elegida: calendario y temperatura con 2048 horas** ([resultados.md](resultados.md), sección 1.6).
- **Media precisión (`float16`) en GPU,** para ir más rápido. Con ocho series sintéticas, el pronóstico cambió como mucho 0,003 kWh respecto a `float32`, con un consumo medio de 0,45.

## 4. Cómo se ejecuta

Lo más cómodo es el [cuaderno](../../notebooks/models/modelo_chronos2.ipynb) en Google Colab, que lo hace todo. A mano, después de [preparar los datos](../../README.md#cómo-preparar-los-datos):

```
python -m src.models.chronos2_model --piloto
python -m src.models.chronos2_model --variante calendario_temperatura --historia 2048
```

La primera vez descarga el modelo de Hugging Face, unos 480 MB. En una T4 de Colab, cada origen con los 300 hogares tarda unos 8 segundos. Cada origen se guarda al terminar en `data/results/chronos2_tandas/` (o en `--tandas`): si se corta, la misma orden sigue por donde iba. Si a la GPU le falta memoria, bajar `--batch-size`.

El test se ejecuta una sola vez, con la configuración ya fijada, añadiendo `--fold test --confirmo-test`.

| Archivo de `data/results/` | Contenido |
|---|---|
| `chronos2_validacion_piloto.parquet` | La comparación del piloto |
| `cuantiles_chronos2_<pliegue>.npz` y `cuantiles_chronos2_cqr_<pliegue>.npz` | Los cuantiles, sin calibrar y con CQR, para `comparar_cuantiles`. 1,1 GB cada uno: `--salida` los guarda en otra carpeta |
| `chronos2_<pliegue>_pronostico.npz` | La media, para la simulación de la batería, en el formato de LightGBM |
| `residuos_chronos2_<pliegue>.npz` | Residuos de los orígenes de calibración para el Monte Carlo ([formato_residuos.md](formato_residuos.md)) |
| `chronos2_<pliegue>_*.parquet` y `chronos2_cqr_<pliegue>_*.parquet` | Las tablas de métricas. `umbral` tiene la comparación con las referencias, día a día |
| `chronos2_<pliegue>_resultados.md` | Las filas para pegar en [resultados.md](resultados.md) |

## 5. Limitaciones

- **Sobrestima el consumo.** La media tiene un sesgo de +1,5 % el día 1 y +4,2 % el día 14, así que no pasa el umbral puntual. Se deja como está: corregirlo sería otro modelo, y habría que ajustarlo sin mirar el año evaluado.
- **El clima es perfecto,** como en los demás modelos horarios (G9).
- **Da cuantiles por hora, no trayectorias.** No dice si una hora alta viene seguida de otra. Para el Monte Carlo hay que usar los residuos por bloques.
- **Datos de entrenamiento ajenos.** La lista de datos reales de entrenamiento del artículo incluye series de energía, como contadores de Londres, pero no nombra a Ausgrid.
- **Calibración de mayo y junio.** Los 42 orígenes no tienen días de calor, igual que en LightGBM y el TFT.

[17] Ansari, A. F. et al. (2025). Chronos-2: From Univariate to Universal Forecasting. [arXiv:2510.15821](https://arxiv.org/abs/2510.15821)
