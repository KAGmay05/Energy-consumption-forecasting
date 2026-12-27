# Decisiones de modelado

Equipo 3 · Noviembre de 2026

Este documento fija cómo se evalúan los modelos de consumo y responde a las preguntas abiertas que deja el análisis exploratorio, `notebooks/models/forecasting_eda.ipynb` (EDA). Las limitaciones de los datos (G1 a G17) están en `docs/data/gaps.md`.

Unas decisiones se toman ya porque las necesitan los modelos de referencia. Otras solo afectan a LightGBM: las preguntas 2, 3, 4, 5, 10 y 11 se han confirmado o cambiado con la primera versión de LightGBM en el pliegue de validación. La §9 indica cuáles son y las cifras están en [resultados.md](resultados.md), sección 1.5.

## 1. Planteamiento del pronóstico

- **Origen.** Se pronostica una vez al día, a las 00:00 hora local. El origen *t0* es la marca `timestamp_utc` de la hora que termina a esa medianoche: las 14:00 UTC en horario estándar y las 13:00 UTC en horario de verano.
- **Información disponible.** Desde *t0* solo se usa el consumo de las horas que terminan en *t0* o antes. El clima de las horas pronosticadas se toma de ERA5, el tiempo que realmente hizo. Equivale a un pronóstico meteorológico perfecto, así que el error medido es una cota inferior del real (G9).
- **Horizonte.** Los 14 días locales que empiezan en el origen, del día *d0* al *d0 + 13*. Catorce días quedan dentro del alcance del ensemble de Open-Meteo, de unos 15 días, del que saldrán los escenarios de la simulación. El horizonte tiene 336 horas, salvo cuando incluye un cambio de horario: 335 si empieza el horario de verano y 337 si termina.
- **Paso *h*.** Horas reales desde el origen: *h* = 1 es la hora de 00:00 a 01:00 del día *d0*.
- **Día de horizonte *k*.** Fecha local de la hora pronosticada menos *d0*, más 1. Va de 1 a 14, y es la unidad en que se dará la respuesta final (horas de suministro por día).

El modelo horario cubre estos 14 días. Las preguntas a semanas y meses se responden con la energía de periodos de 7 y 28 días, con un modelo aparte y su propio umbral (§8). Las referencias apoyan el corte en los 14 días: a esa distancia, el consumo de la última semana todavía da menos error que la climatología (`notebooks/models/baselines.ipynb`, sección 1).

## 2. Pliegues

| Pliegue | Periodo de ajuste | Orígenes | Número de orígenes | Uso |
|---|---|---|---|---|
| Validación | 2010-07-01 a 2011-06-30 | 2011-07-01 a 2012-06-17 | 353 | Elegir variables e hiperparámetros y comparar modelos durante el desarrollo |
| Test | 2010-07-01 a 2012-06-30 | 2012-07-01 a 2013-06-17 | 352 | Medición final |

- El último origen de cada pliegue es el último cuyos 14 días caen dentro del año. Ningún horizonte cruza de un año al siguiente.
- Todo lo que se ajusta, como la escala del MASE, la climatología de referencia o un modelo entrenado, se calcula solo con el periodo de ajuste del pliegue. En validación ese periodo es un año y en test son dos, así que en test la climatología y los modelos entrenados disponen de más datos.
- Las variables y los hiperparámetros se eligen **solo** con el pliegue de validación.
- El test se ejecuta **una sola vez por modelo**, cuando su configuración ya está fijada con validación. Las referencias se ejecutan en test a la vez que el primer LightGBM. Ya se han ejecutado las dos cosas, el 13 de diciembre de 2026, con LightGBM en la versión de la etiqueta `lightgbm-v1` de git ([resultados.md](resultados.md), secciones 1.7 y 2.1).
- Los modelos entrenados se entrenan una vez por pliegue con todo su periodo de ajuste. Si una parte del periodo se reserva para elegir hiperparámetros, como la parada temprana de LightGBM, el modelo se reentrena después con el periodo entero: con un solo año de ajuste, el final del periodo es la transición de estación que precede al año evaluado. Si conviene reentrenarlos durante el año, por ejemplo cada mes con ventana creciente, queda por decidir.
- En los cambios de horario, el retardo de 24 horas cae una hora antes o después en el reloj. Afecta a pocos orígenes de cada pliegue, los que tienen un cambio de horario en su horizonte o en la semana anterior, y se acepta porque el efecto es despreciable (EDA, introducción de la sección 4).

## 3. Métricas

Las métricas con las que se comparan los modelos se calculan **para cada hogar** y se resumen después entre los 300 hogares. Los niveles de consumo varían casi 6 veces de un hogar a otro (EDA 2.1): un error en kWh con todos los hogares juntos está dominado por los que más consumen. Las que juntan todos los hogares son agregadas y solo se dan como lectura.

| Métrica | Definición | Para qué |
|---|---|---|
| MASE | MAE del modelo en el hogar dividido por la escala del hogar. La escala es el MAE de la persistencia de 24 horas (copiar la hora de 24 horas antes) en todas las horas del periodo de ajuste | Métrica principal. Hace comparables los hogares |
| Sesgo | (Σ predicción − Σ real) / Σ real, en %. Positivo si el modelo sobrestima. Se da en cada hogar y agregado | Un sesgo negativo da más autonomía de la real |
| Error de la energía diaria | Para cada origen y día *k*, la energía pronosticada del día menos la real, dividida por la energía diaria media del hogar en el periodo de ajuste. En cada hogar se dan el error absoluto medio y el sesgo; el sesgo, también agregado | La batería suma horas: lo que importa es la energía acumulada |
| Sesgo nocturno | El sesgo en las horas de 18:00 a 06:00 hora local, con los 14 días juntos | Son las horas que cubre la batería sin sol |
| MAE | Error absoluto medio en kWh. Solo agregado | Lectura física del error |

- **Resumen entre hogares.** El resumen principal es la **mediana** de los 300 hogares, que no se deja arrastrar por los pocos con periodos atípicos (EDA 2.5). Del MASE y del error de la energía diaria se informa también la media, que sí recoge los hogares con más error.
- **Métricas agregadas.** `mae_kwh`, `sesgo_total` y `sesgo_energia_total` juntan las horas o los días de todos los hogares, así que pesan más los que más consumen. No entran en el umbral y pueden separarse bastante de la mediana de los hogares.
- **Escala del MASE.** Se usa la persistencia de 24 horas y no la de 168: tiene menos error (0,508 del consumo medio frente a 0,545, EDA 4.2), así que es una escala más exigente.
- **Desglose.** El MASE, el sesgo y el MAE se calculan para cada paso *h*, cada día de horizonte *k*, cada hora local, cada franja (de 06:00 a 18:00 y de 18:00 a 06:00) y cada segmento de la §5. El error de la energía diaria se calcula solo para cada día *k*.
- **Sin MAPE.** En el 10 % de los hogares más del 13 % de las horas está por debajo de 0,1 kWh, y en dos, más de la mitad (EDA 1.2). Ahí el error porcentual se dispara.

### El umbral de las referencias

El umbral se da para cada día de horizonte *k* con dos referencias del pliegue de validación. Las cifras están en [resultados.md](resultados.md) (sección 1.3). Las calcula `python -m src.models.baselines`, que las guarda en `data/results/umbral_validacion_horario.parquet`.

- **Umbral principal: la media de 7 días**, la mejor referencia sin sesgo. Un modelo aporta en el día *k* si cumple las tres condiciones, medidas con la mediana de los hogares:
  - su MASE es menor que el de la media de 7 días;
  - su error de la energía diaria no es mayor que el de la media de 7 días;
  - su sesgo está entre −2 % y +2 %.
- **Referencia del MAE: la mediana de 7 días.** Tiene menos MASE que la media, pero subestima el consumo, porque predice la mediana (pregunta 3, §9). Superarla en MASE no basta si es a costa del sesgo.

El sesgo se compara con una tolerancia fija y no con el de la media de 7 días, que es casi cero por construcción: promedia una semana entera del propio hogar. Exigir no empeorarlo dejaría fuera a un modelo con mucho menos error por unas décimas de sesgo. Los ±2 % son una convención, no salen de los datos.

### Pronósticos cuantílicos

LightGBM con CQR, el TFT y Chronos-2 dan cuantiles además del pronóstico puntual, y el Monte Carlo usa el P10, el P50 y el P90. Estas reglas son las mismas para todos, para poder compararlos. El código está en `src/evaluation/quantile_metrics.py`, `cqr.py` y `comparar_cuantiles.py`.

- **Cuantiles.** 0,05, 0,1, 0,25, 0,5, 0,75, 0,9 y 0,95 (`QUANTILES` en `quantile_metrics.py`). Forman tres intervalos centrales, del 90, el 80 y el 50 %, e incluyen el P10, el P50 y el P90. Un modelo puede dar más, pero estos siete son obligatorios: la comparación solo usa los que tienen todos los modelos.
- **Formato.** Cada modelo guarda un `.npz` por pliegue, `data/results/cuantiles_<modelo>_<pliegue>.npz`:

  | Array | Forma | Contenido |
  |---|---|---|
  | `quantiles` | (cuantiles,) | Los cuantiles, de menor a mayor |
  | `y_q` | (cuantiles, hogares, orígenes, 337) | kWh, alineado con el `ForecastGrid` del pliegue. NaN fuera del horizonte; en las horas que se evalúan no puede faltar ninguno |
  | `media` | (hogares, orígenes, 337) | Opcional: el pronóstico puntual, si el modelo lo da en el mismo archivo |

  ```python
  np.savez(ruta, quantiles=np.array(QUANTILES), y_q=y_q.astype("float32"))
  ```

  Con los siete cuantiles, `y_q` ocupa 1,0 GB en `float32`.
- **Cuantiles ordenados.** En cada hora, los cuantiles van de menor a mayor. La evaluación rechaza un pronóstico con cuantiles cruzados en alguna hora evaluada, así que cada modelo los ordena antes de entregarlos, con `np.sort(y_q, axis=0)`. Los cruces son habituales cuando se entrena un modelo por cuantil, como en LightGBM. Ordenar nunca aumenta la pinball media.
- **El pronóstico puntual es la media.** El `y_pred` que se compara con el umbral es la media, no la mediana (el cuantil 0,5). El consumo es asimétrico y la mediana lo subestima: la mediana de 7 días subestima el consumo un 11,8 % en total ([resultados.md](resultados.md), sección 1.2; pregunta 3, §9), muy fuera de los ±2 %. Un modelo cuantílico da su media aparte, con un modelo puntual entrenado con L2, como LightGBM, o estimándola a partir de sus cuantiles. En ese caso no vale el promedio simple de los siete, porque no están igual de espaciados ni cubren las colas por debajo de 0,05 y por encima de 0,95. La media se evalúa con `evaluate_forecast`, como cualquier `y_pred`.
- **Calibración con CQR.** La corrección del CQR se ajusta, así que sale del periodo de ajuste (§2) y nunca del año evaluado. Los orígenes de días consecutivos comparten 13 días de horizonte: calibrar con los primeros orígenes del año usaría el consumo real de horas que después se evalúan. Se calibra con los últimos 42 orígenes del periodo de ajuste cuyo horizonte cae entero dentro de él, que en los dos pliegues son los del 7 de mayo al 17 de junio. Se pronostican con el modelo entrenado solo con los orígenes cuyo horizonte acaba antes del 7 de mayo, para que ninguna hora sirva a la vez para entrenar y para calibrar. Son los mismos orígenes que LightGBM reserva para la parada temprana. Si después el modelo se reentrena con el periodo entero, se le aplican las mismas correcciones. Todos los modelos usan `cqr.py`, con una corrección por intervalo y día de horizonte en unidades de la escala del MASE del hogar, para que la comparación sea entre modelos y no entre calibraciones. Como esos orígenes son de mayo y junio, si la cobertura cambia con la estación, se verá en su segmento.

Los residuos de LightGBM que usa el Monte Carlo tienen su propio formato, en [formato_residuos.md](formato_residuos.md).

Las métricas están en `quantile_metrics.py`. Se calculan en cada hogar y se resumen con la mediana entre hogares, como las de esta sección, y se desglosan igual, salvo por paso: por día de horizonte, hora local, franja y segmento.

| Métrica | Definición | Mejor si |
|---|---|---|
| Pinball | τ·(*y* − *q*) si el real *y* queda por encima del cuantil *q*, y (1 − τ)·(*q* − *y*) si queda por debajo, dividida por la escala del MASE del hogar. Dos veces la del cuantil 0,5 es el MASE de la mediana | Es menor. La media de los siete cuantiles, calculada en cada hogar (la fila «media»), es la cifra que ordena los modelos |
| Cobertura | De un cuantil: % de horas con el real menor o igual que él, que debería ser 100·τ. De un intervalo: % de horas con el real dentro | Está cerca de la nominal |
| Anchura | Cuantil superior menos inferior, en kWh y en unidades de la escala del MASE | Es menor, a igual cobertura |
| Winkler | Anchura + (2/α) × lo que el real se sale del intervalo, con α = 1 − la cobertura nominal | Es menor. Junta cobertura y anchura |

#### El umbral de los pronósticos cuantílicos

La referencia son los **cuantiles de 28 días**: los siete cuantiles de la misma hora en los 28 días anteriores al origen (§7). Las cifras están en [resultados.md](resultados.md) (sección 1.6). Las calcula `python -m src.models.baselines`, que las guarda en `data/results/umbral_validacion_cuantiles_pinball.parquet` y `umbral_validacion_cuantiles_cobertura.parquet`. Un modelo cuantílico aporta si cumple las dos condiciones:

- **Pinball.** En cada día *k*, su pinball media de los siete cuantiles (la fila «media», mediana de los hogares) es menor que la de la referencia: de 0,235 el día 1 a 0,258 el día 14.
- **Cobertura.** Su intervalo del 80 % cubre entre el 75 y el 85 % de las horas, con todas las horas de los 14 días juntas.

Además, su pronóstico puntual, la media, tiene que pasar el umbral de las referencias, como cualquier otro modelo.

La pinball se exige día a día, como el MASE, porque mide a la vez el centro y la anchura, y es la cifra que ordena los modelos. La cobertura se mide con todas las horas juntas, porque la cobertura nominal se refiere a todas las horas y la de un solo hogar varía mucho. La de cada día y cada hogar se da como información: con CQR por día de horizonte, un modelo calibrado debería cumplir la banda también día a día. La banda de ±5 puntos es una convención, como los ±2 % del sesgo. La referencia no la cumple (70,9 %): con 28 valores, sus intervalos son estrechos de por sí (resultados.md, sección 1.6). Por eso la cobertura se compara con una banda fija y no con la de la referencia.

## 4. Qué horas se evalúan

- **Hueco del hogar 2.** Le faltan los días del 12 de octubre al 31 de diciembre de 2012 (G14). Un par hogar-origen se evalúa solo si los 28 días anteriores al origen y los 14 del horizonte están completos. Veintiocho días es la historia más larga que se prevé usar (la normalización de la pregunta 5, §9), así que todos los modelos se evalúan sobre las mismas horas. Quedan fuera 122 orígenes del hogar 2 en test, del 29 de septiembre de 2012 al 28 de enero de 2013. En validación no se excluye nada.
- **`CL` estimado.** Hay 570 días completos (13.680 horas) de 10 hogares, entre el 26 de enero y el 31 de marzo de 2013, en los que el `CL` se copió del año anterior (G15). Esas horas no se usan como valor real al medir el error, ni sus días en el error de energía diaria. Sí se pueden usar como historia para pronosticar, como indica `notebooks/preprocessing/final_dataset.ipynb`.
- **Casas vacías.** Se evalúan como cualquier otro día: un sistema real también tendrá periodos de casa vacía. Se informan además como segmento (§5). Tampoco se quita el hogar 146, el caso extremo de cambio de nivel (EDA 2.6).

## 5. Segmentos

Cada hora se asigna a un segmento según el día local en que cae.

| Segmento | Definición | Por qué |
|---|---|---|
| Tipo de día | Laborable, sábado, domingo o festivo | Los fines de semana y los festivos tienen otra forma y más error (EDA 3.1 y 4.2) |
| Estación | Verano (diciembre a febrero), otoño, invierno y primavera | El perfil cambia mucho con la estación (EDA 3.3) |
| Navidad | Del 23 de diciembre al 6 de enero | Los laborables se parecen a un fin de semana (EDA 3.2) |
| Calor | Días con máxima de ERA5 de 30 °C o más | Son los días de más consumo y los menos representados: 38 en los dos años de entrenamiento (EDA 5.1). El test incluye 44,8 °C, por encima del máximo de entrenamiento |
| Casa vacía | Días marcados con el criterio de la §6 | Comportamiento que el modelo no puede anticipar (EDA 2.5) |

## 6. Calendario y marcas

Estas reglas están en `src/features/calendar.py` y, la de casa vacía, en `src/features/vacancy.py`. El umbral de calor de la §5 está en `src/evaluation/segments.py`. Son las mismas para el entrenamiento, la evaluación y el año de test.

- **Hora local.** Hora local en que **empieza** cada intervalo: `timestamp_utc` menos una hora, pasado a `Australia/Sydney` (EDA 0.2).
- **Hora estándar.** La misma hora de inicio en UTC+10 todo el año, sin horario de verano. En casi la mitad de los hogares con carga controlada, el temporizador del `CL` sigue esta hora y no la local (EDA 4.5; pregunta 4, §9).
- **Festivos.** Los de Nueva Gales del Sur según la librería `holidays`, con dos cambios:
  - se añade el 28 de diciembre de 2010, festivo por proclamación que la librería no incluye (EDA 0.3);
  - se quita el *Bank Holiday* del 2 de agosto de 2010, que se consume como un laborable (EDA 3.2). La librería no lo incluye en los años siguientes.

  Para el año de test, la librería da 11 festivos entre julio de 2012 y junio de 2013, incluido el traslado de *Australia Day* al lunes 28 de enero de 2013. Navidad no cae en fin de semana, como en 2010, así que no hace falta añadir ningún día.
- **Día de la semana.** Se usan los siete días y no dos tipos de día, para que sábado y domingo queden separados (EDA 3.1).
- **Navidad.** Una marca del 23 de diciembre al 6 de enero (EDA 3.2).
- **Vacaciones escolares.** No se añaden. No se han podido comprobar las fechas de 2010 a 2013 (EDA 3.2), y su efecto puede recogerlo el consumo de los días anteriores.
- **Casa vacía.** Para cada hogar y día local, la *hora típica* es la mediana de sus horas de `GC`, y la *habitual* del hogar es la mediana de la hora típica en el periodo de ajuste del pliegue (§2). Un día se marca si su hora típica es menor que el 30 % de la habitual y forma parte de una racha de al menos 3 días seguidos así. Las rachas se buscan solo hasta el último día del pliegue, así que la marca de validación no depende del año de test. El análisis exploratorio, con la habitual de 2010-2012, marca 2.680 días de 85 hogares en esos dos años (EDA 2.5). En los hogares que cambian de nivel de un año a otro, la marca también recoge ese cambio. La marca se calcula después de conocer el consumo, así que sirve para evaluar y, como mucho, para probar a quitar esos días del entrenamiento. **Nunca es una variable de entrada.**

## 7. Modelos de referencia

Las referencias no se entrenan: cada pronóstico sale del consumo anterior al origen o de la climatología del periodo de ajuste. *y*(*t*) es el consumo de la hora que termina en *t*, y los retardos se cuentan en horas reales.

| Referencia | Pronóstico para la hora *t0* + *h* | Papel |
|---|---|---|
| Persistencia de 24 h | *y*(*t0* + *h* − 24·⌈*h*/24⌉): la misma hora del último día observado | Persistencia estacional del Plan |
| Persistencia de 168 h | *y*(*t0* + *h* − 168·⌈*h*/168⌉): la misma hora y el mismo día de la última semana observada | Complementaria. Los lunes acierta más que la de 24 horas (EDA 4.2) |
| Media de 7 días | Media de la misma hora en los 7 días anteriores al origen | Media estacional del Plan. Acierta más que las dos persistencias en 292 hogares (EDA 4.2) |
| Mediana de 7 días | La misma, con la mediana | Mide cuánto sesgo introduce predecir la mediana (pregunta 3, §9) |
| Climatología del hogar | Media del hogar en el periodo de ajuste para la misma estación, tipo de día y hora local. El tipo de día es laborable o no laborable: sábado, domingo, festivo o laborable de Navidad | Hacia ella converge cualquier modelo en los horizontes largos |

Todas predicen `demand_kwh`. Las referencias para semanas y meses están en la §8.

La referencia de los modelos cuantílicos, **cuantiles de 28 días**, da los siete cuantiles de `QUANTILES` de la misma hora en los 28 días anteriores al origen, con interpolación lineal. Igual que la media de 7 días, repite los mismos valores en los 14 días de horizonte. Fija el umbral de los pronósticos cuantílicos (§3).

## 8. Semanas y meses

A partir de unas dos semanas, el pronóstico deja de referirse a horas concretas y pasa a describir la energía de un periodo (estado del arte, sección 3.6). Para semanas y meses se pronostica la energía de un **bloque** de días seguidos:

- **Bloques.** La semana tiene 7 días y el mes, 28. Con cuatro semanas, cada bloque tiene los mismos días de la semana, y se puede comparar con el año anterior tomado 364 días antes.
- **Antelación.** Días entre el origen y el inicio del bloque: 0, 7, 14, 28, 56, 91, 182 y 273. Cada bloque del año evaluado se pronostica con todas las antelaciones, así que todas se miden sobre los mismos bloques.
- **Error.** En % de la energía media de un bloque del hogar en el periodo de ajuste, resumido con la mediana entre hogares, junto con el sesgo. Los bloques con algún día de `CL` estimado no se evalúan, aunque esos días sí sirven como historia.

Hay dos referencias (`src/models/energy_baselines.py`):

| Referencia | Pronóstico |
|---|---|
| Reciente | La energía diaria media de los 7 días anteriores al origen, por la longitud del bloque |
| Año anterior | La energía del mismo bloque 364 días antes. No depende de la antelación |

El umbral de cada antelación es el error de la mejor de las dos en validación. Las cifras están en [resultados.md](resultados.md) (sección 2) y en `data/results/umbral_validacion_bloques.parquet`.

El año anterior sobrestima el consumo, porque en 2011-2012 se consumió algo menos que en 2010-2011. El modelo de periodos corresponde al paso 5 del Plan. A estos plazos la respuesta no son horas concretas, sino la energía esperada y su distribución, que la simulación convierte en horas de suministro por día y en probabilidad de agotamiento (G10).

### Reglas del modelo de semanas y meses

Se fijaron antes de ajustar la versión definitiva del modelo (`src/models/energy_model.py`), para no elegirlas a la vista de sus resultados. La única excepción es el clima normal, que se comparó en validación con el del año anterior.

- **Solo se usan datos anteriores al origen, también dentro del periodo de ajuste.** Con 273 días de antelación, el bloque que empieza el 1 de julio de 2011 se pronostica desde el 1 de octubre de 2010. Usar todo el periodo de ajuste, como hace el modelo horario, sería usar consumo y clima posteriores a ese origen. La regla vale para todo lo que se calcula de cada hogar, incluida su respuesta al frío y al calor.
- **Lo común a todos los hogares se fija con el año de validación.** Son los parámetros de la fórmula y la dispersión del error que da los intervalos. En test vienen del año de validación, que es parte de su periodo de ajuste.
- **Clima.** El del bloque no se conoce a estos plazos, así que nunca se usa el que hizo de verdad, a diferencia del modelo horario (§1). Se usa el de las mismas fechas de años anteriores: la media de 1981 a junio de 2010, que en validación dio menos error que el clima de un solo año anterior ([semanas_meses.md](semanas_meses.md), sección 3).
- **Dos años anteriores.** Un año anterior se usa si su bloque está entero en los datos y termina antes del origen. Si hay dos, como en test, se promedian con el mismo peso. En validación solo hay uno, así que esta regla no se puede comprobar allí.
- **Qué hay que superar.** El umbral de arriba, en cada bloque y antelación. El sesgo se informa, pero no se corrige a mano: el +6 % del año anterior es de 2011-2012, y restarlo sería ajustar el modelo a ese año.
- **Cuantiles.** Los siete de la §3, para la energía de cada bloque. La referencia es la que fija el umbral en cada antelación, con intervalos construidos igual que los del modelo. El modelo aporta si su pinball media es menor en cada antelación y su intervalo del 80 % cubre entre el 75 y el 85 % de los bloques, con todas las antelaciones juntas.

## 9. Respuestas a las preguntas abiertas

Son las preguntas del final del EDA. Las que ya están decididas se responden en su sección: la 1 (métricas) en la §3; la 6 (periodos atípicos) en las §4, §5 y §6; la 7 (calendario) en la §6; la 8 (referencias) en la §7; los horizontes de la 9 en las §1 y §8, y la evaluación de los días de calor de la 11 en la §5.

Las demás solo afectan a LightGBM y se decidieron con la primera versión de LightGBM en el pliegue de validación ([resultados.md](resultados.md), sección 1.5):

| # | Pregunta | Decisión |
|---|---|---|
| 2 | Transformación `log1p` | Sin transformar. Con `log1p`, LightGBM baja el MASE (0,75 frente a 0,78 el día 1) pero subestima el consumo un 9 %: al deshacer la transformación predice algo cercano a la mediana, como se temía ([resultados.md](resultados.md), sección 1.5) |
| 3 | Función de pérdida | El sesgo y el error de energía diaria son obligatorios. La mediana de 7 días confirma el riesgo: tiene menos MASE que la media de 7 días, pero subestima el consumo un 11,8 %. Para LightGBM, L2 sobre el consumo dividido por la escala de la pregunta 5, **con cada fila ponderada por su escala, relativa a la escala media del hogar**. Sin pesos, el sesgo crecía con el horizonte, de +0,6 % el día 1 a +2,8 % el día 14: las filas con escala muy baja, como la vuelta de una casa vacía, tienen cocientes de 5 o 10 que dominan la pérdida y empujan el pronóstico hacia arriba. Con la escala al cuadrado, que equivale al error en kWh², el sesgo pasa a −2,4 %; con la escala sin elevar queda entre −0,3 % y +0,2 % y el MASE del día 14 baja de 0,89 a 0,86. La escala se toma relativa a la del hogar para que los hogares que más consumen no pesen más, igual que en las métricas. Se probaron Tweedie y L1: L1 predice la mediana y subestima un 17 %; Tweedie tiene algo menos de MASE pero subestima un 1 % en todo el horizonte. Las dos dan más autonomía de la real, así que se mantiene L2 ([resultados.md](resultados.md), sección 1.5) |
| 4 | Carga controlada | Se predice `demand_kwh`. LightGBM recibe la hora estándar además de la local, y **el `CL` de la misma hora del último día y su media de 7 días**, divididos por la escala del consumo total. Sin ellas, LightGBM era peor de noche que la media de 7 días (MASE de 0,798 frente a 0,788), sobre todo de 23:00 a 04:00, las horas del termo con temporizador: con el consumo total solo, el modelo suaviza ese patrón. Con ellas empata (0,789). En las horas del `CL` subestima un 3,1 % (sesgo mediano de los 128 hogares con `CL`), lo que según la propuesta inicial justificaba probar `GC` y `CL` por separado. Con un modelo para cada uno, sumados, el MASE empeora (0,805 frente a 0,781 el día 1, y 0,804 de noche), el sesgo mediano sube a +1,5 % – +1,9 % y las horas del `CL` siguen en −3,6 %, así que se descarta y queda como limitación conocida |
| 5 | Diferencias entre hogares | Las referencias son por hogar. LightGBM es un modelo global para los 300 hogares, con el objetivo dividido por la media del hogar en los 28 días anteriores al origen. Recibe además **el identificador del hogar como variable categórica y su respuesta al calor y al frío en el periodo de ajuste**: el consumo de los días con máxima de 28 °C o más, y el de los días con media de 13 °C o menos, frente al de los días templados. Sin ellas, el modelo aplicaba a todos los hogares la subida del aire acondicionado: con calor sobrestimaba al 79 % de ellos. El identificador solo sirve para los hogares del entrenamiento; la respuesta al clima se calcula para cualquier hogar con historia, así que un hogar nuevo usa el modelo sin identificador, que pierde 0,01 de MASE ([resultados.md](resultados.md), sección 1.5) |
| 9 | Retardos | Para LightGBM, la misma hora de cada uno de los 7 días anteriores al origen, su media, la semana anterior repetida hora a hora a lo largo del horizonte y el consumo medio de las últimas 24 y 168 horas, todo dividido por la escala de la pregunta 5. Con el origen a medianoche, las últimas horas antes del origen solo sirven para el principio del horizonte, y la información está sobre todo en la misma hora de los días anteriores (EDA 4.1) |
| 10 | Variables meteorológicas | Temperatura de la hora, media y máxima del día, y grados por debajo de 17 °C y por encima de 23 °C (EDA 5.1). Además, **la temperatura media de las 168 horas anteriores al origen y su diferencia con la media del día pronosticado, en lugar de la estación**. Con un solo año de ajuste, la estación hace que el modelo repita la evolución del nivel de ese año: con ella, LightGBM sobrestima un 1,9 % en invierno y subestima un 1,8 % en verano; sin ella y con la temperatura previa, +0,6 % y +0,8 %, con el mismo MASE. Como el objetivo es el consumo relativo al de las semanas anteriores, lo que explica su cambio es si hará más frío o más calor que esa semana, no la estación. La humedad, que no aporta en Sídney (EDA 5.5), se probó como variante y queda fuera: la humedad de la hora y la media del día empeoran un poco el MASE (0,790 frente a 0,781 el día 1) |
| 11 | Días de calor | Se evalúan como segmento aparte (§5). Con la respuesta de cada hogar al calor (pregunta 5), LightGBM baja su MASE esos días de 0,93 a 0,88, por encima de la media de 7 días (0,82). Se acepta para la primera versión: en la energía diaria empatan (21,5 % frente a 21,6 %) y su sesgo es de +2,5 % frente a −14,9 %. La diferencia de MASE viene de la asimetría del consumo con calor (la mayoría de los hogares apenas cambia y unos pocos se disparan), que castiga en error absoluto horario a un modelo que acierta la media; L1, que predice la mediana, tiene esos días un MASE de 0,77 y subestima un 19 %. Las temperaturas por encima de las de entrenamiento no tienen tratamiento especial: ningún día de validación supera la máxima del ajuste (40,6 °C), así que no se puede medir. Por encima de ella los árboles repiten el valor de la hoja más alta, así que se esperaba que se quedaran cortos; en los días de 35 a 40,6 °C, LightGBM sobreestima un 5,2 % y la media de 7 días subestima un 24,9 %. **En test ocurre lo contrario:** en los dos días que la superan (8 y 18 de enero de 2013, con 41,2 y 44,8 °C), LightGBM sobrestima un 11,8 % y la media de 7 días subestima un 42,7 %. El modelo no distingue el calor por encima de 40,6 °C, pero la respuesta que aprendió entre 38 y 40,6 °C, con solo dos días del ajuste, resulta demasiado alta. No se cambia el modelo, porque son dos días y el test no se usa para elegir (§2): queda como limitación conocida ([resultados.md](resultados.md), sección 1.7) |

## 10. Escenarios de clima

Los escenarios que alimentan el Monte Carlo se generan en `src/scenarios/`. El método completo, las cifras y las limitaciones están en [escenarios.md](escenarios.md). Las reglas comunes son:

- **Horizonte.** Los 14 días locales del pronóstico, con 335, 336 o 337 horas según el cambio de horario, y los bloques de 7 o 28 días para semanas y meses. Las horas mantienen la convención de final de hora del proyecto.
- **Dos capas para 14 días.** Un pronóstico imperfecto `f` (ERA5 más un error calibrado) y miembros condicionados a `f`; la verdad debe caer dentro del abanico con la probabilidad nominal. Se generan 100 miembros por origen con semilla reproducible.
- **Espacio normal.** El `kt` diario y la temperatura media diaria se transforman con la climatología empírica de su mes (ERA5 1991-2010). El error tiene correlación por antelación, memoria AR(1) y correlación cruzada `kt`-temperatura por mes. El ajuste usa pronósticos archivados de ECMWF desde 2025-07-01 y no usa ningún dato de los pliegues.
- **Sin habilidad a 15 días.** `rho` se extrapola a cero el día 15 y la memoria de los errores tiende a la de la climatología. El pronóstico no tiene sesgo sistemático.
- **Perturbación.** Se perturban el `kt` y la temperatura media diaria; se conserva la forma horaria de ERA5 y el viento. La radiación directa y difusa se obtienen con DISC (turbidez de Linke 2,0), y el rendimiento FV con `specific_yield`.
- **Semanas y meses.** Se compararon climatología paramétrica, análogos y Markov; se usa la paramétrica como base. El viento se fija en su media de ERA5 (3 m/s). La respuesta es un agregado, no un pronóstico de horas concretas.
- **Ensemble de Open-Meteo.** Para horizontes de hasta 14 días se lee el ensemble de ECMWF (`ecmwf_ifs025`): 51 miembros, 15 días del servidor, DNI y difusa directas de la API, caché bruta sin sobrescribir. El horizonte se recorta a 14 días locales completos.
- **Lo que falta.** El Monte Carlo que une los escenarios con el modelo de demanda y la batería, el emparejamiento de cada miembro del ensemble con los residuos de LightGBM y su bootstrap por bloques. Los escenarios no se usan aún para semanas y meses.
