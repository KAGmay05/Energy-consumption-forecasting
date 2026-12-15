# LightGBM para el consumo horario: trabajo y resultados

**La primera versión de LightGBM supera el umbral los 14 días del horizonte.** En el pliegue de validación, su MASE va de 0,781 el día 1 a 0,855 el día 14, frente a 0,814 y 0,902 de la media de 7 días. El error de la energía diaria baja del 18,4 al 16,8 % el día 1 y del 22,8 al 20,5 % el día 14, con un sesgo mediano entre −0,4 % y +0,2 %. En los días de calor empata en error de la energía diaria y casi no tiene sesgo, mientras que la referencia subestima un 15 %; solo pierde en MASE horario, por la asimetría del consumo esos días (sección 5).

**En test (2012-2013) también lo supera los 14 días:** MASE de 0,772 a 0,823, frente a 0,809 y 0,883 de la media de 7 días, error de la energía diaria del 16,7 al 20,0 % y sesgo mediano entre +0,1 % y +0,5 %.

Este documento reúne el trabajo de la tarea "LightGBM": qué se construyó, cómo se llegó a esta versión y qué resultados da. Las reglas de evaluación están en [decisiones.md](decisiones.md), las cifras de todos los modelos en [resultados.md](resultados.md) (sección 1.5 para LightGBM) y el análisis con gráficos en [modelo_lightgbm.ipynb](../../notebooks/models/modelo_lightgbm.ipynb). **Las cifras son de validación (2011-2012), salvo las que se indican como de test.** El test se ejecutó una sola vez, el 13 de diciembre de 2026, con la versión de la etiqueta `lightgbm-v1` de git. Sus cifras están en [resultados.md](resultados.md), sección 1.7, y su análisis, en [resultados_test.ipynb](../../notebooks/models/resultados_test.ipynb).

## 1. Resumen

| Métrica (mediana de los 300 hogares) | Media de 7 días | LightGBM |
|---|---|---|
| MASE día 1 | 0,814 | **0,781** |
| MASE día 7 | 0,872 | **0,830** |
| MASE día 14 | 0,902 | **0,855** |
| Error de la energía diaria, día 1 | 18,4 % | **16,8 %** |
| Error de la energía diaria, día 14 | 22,8 % | **20,5 %** |
| Sesgo, días 1 a 14 | entre −0,2 % y 0,0 % | entre −0,4 % y +0,2 % |
| MASE de noche (18:00 a 06:00) | 0,788 | **0,777** |
| MASE en días de calor | **0,823** | 0,884 |
| Error de la energía diaria en días de calor | 21,6 % | **21,5 %** |
| Sesgo total en días de calor | −14,9 % | **+2,5 %** |

- **La ventaja crece con el horizonte:** 0,032 de MASE el día 1 y 0,046 el día 14. Cuando la última semana pierde valor, al modelo le quedan el calendario y el clima del día pronosticado.
- **Los primeros intentos tenían un sesgo positivo** que crecía con el horizonte (+2,8 % el día 14). Su causa era la forma de entrenar, no los datos: se corrigió ponderando cada fila por su escala (sección 5).
- **El modelo es plausible:** parte de la media de 7 días y la corrige, y responde al calor más en los hogares que más responden a él (sección 6).

## 2. El encargo y el planteamiento

La segunda parte, LightGBM con pérdida cuantílica, calibrado con CQR y con los residuos para el Monte Carlo, está en [resultados.md](resultados.md), sección 1.6, y en [modelo_lightgbm_cuantiles.ipynb](../../notebooks/models/modelo_lightgbm_cuantiles.ipynb).

El planteamiento es el común a todos los modelos de consumo ([decisiones.md](decisiones.md), secciones 1 a 4):

- **Origen:** cada día a las 00:00 hora local de Sídney. Solo se usa el consumo de las horas que terminan en el origen o antes.
- **Horizonte:** los 14 días siguientes, 336 horas (335 o 337 si hay cambio de horario).
- **Objetivo:** `demand_kwh` de cada hogar y hora, la suma de `GC` y `CL`.
- **Clima:** ERA5, el tiempo que realmente hizo. Equivale a un pronóstico meteorológico perfecto, así que el error medido es una cota inferior del real (G9).
- **Pliegues:** validación con ajuste en 2010-2011 y orígenes en 2011-2012 (353 orígenes); test con ajuste en 2010-2012 y orígenes en 2012-2013, que se usa una sola vez por modelo.
- **Umbral:** la media de 7 días. Un modelo aporta en un día de horizonte si, con la mediana de los hogares, su MASE es menor, su error de la energía diaria no es mayor y su sesgo está entre −2 % y +2 %.

**Datos.** Se generaron con los scripts de `src/preprocessing` a partir de los archivos del [MANIFEST](../data/MANIFEST.md). El espejo de Ausgrid no respondía, así que los CSV y el ERA5 congelado se tomaron de las copias compartidas en Drive. Las cuatro huellas SHA-256 coinciden con el manifiesto.

## 3. El modelo

Un **único modelo global para los 300 hogares**: cada fila es un hogar, un origen y un paso *h* del horizonte, y el paso es una variable más. El código está en [lightgbm_model.py](../../src/models/lightgbm_model.py), y `Config()` es la configuración de esta versión.

### 3.1 Objetivo

El modelo predice el consumo dividido por la **escala** del hogar: su media en los 28 días anteriores al origen. Los retardos se dividen por la misma escala, y el pronóstico se multiplica de vuelta para pasar a kWh. Así, hogares que consumen hasta 6 veces más que otros comparten un mismo modelo.

### 3.2 Variables

| Grupo | Variables | Para qué |
|---|---|---|
| Historia, relativa al origen | Consumo a la misma hora de cada uno de los 7 días anteriores; su media; la misma hora de la última semana; medias de las últimas 24 y 168 horas | El nivel y la forma recientes del hogar |
| Carga controlada | `CL` a la misma hora del último día y su media de 7 días | El temporizador del termo, separado del resto del consumo |
| Horizonte | Paso *h* y día de horizonte *k* | La distancia al origen |
| Calendario de la hora pronosticada | Hora local, hora estándar, día de la semana, festivo, Navidad | El perfil diario y semanal. La hora estándar es la que sigue el `CL` de muchos hogares |
| Clima de la hora pronosticada | Temperatura de la hora, media y máxima del día, grados por debajo de 17 °C y por encima de 23 °C | Calefacción y aire acondicionado |
| Clima previo | Temperatura media de las 168 horas anteriores al origen y su diferencia con la media del día pronosticado | Si hará más frío o más calor que la semana pasada, en lugar de la estación |
| Hogar | Identificador (categórico); respuesta al calor y al frío en el periodo de ajuste | Qué hogares tienen aire acondicionado o calefacción eléctrica |

La **respuesta al calor** de un hogar es su consumo medio en los días con máxima de 28 °C o más del periodo de ajuste, dividido por el de los días templados, menos 1. La **respuesta al frío** es lo mismo con los días de media de 13 °C o menos. Solo usan el periodo de ajuste.

La marca de casa vacía **nunca** es una variable: se calcula conociendo el consumo y solo sirve para evaluar.

### 3.3 Entrenamiento

- **Datos:** orígenes del periodo de ajuste cuyo horizonte entero cae dentro de él. Ninguna hora evaluada se ve al entrenar. Se toma uno de cada dos orígenes y el 25 % de las filas.
- **Pérdida:** L2, con cada fila ponderada por su escala dividida por la escala media del hogar.
- **Número de árboles:** se elige con parada temprana sobre los orígenes de los últimos 42 días del periodo de ajuste. Después el modelo **se reentrena con todo el periodo** y ese número de árboles: 493 en validación.
- **Hiperparámetros:** 63 hojas, mínimo de 200 filas por hoja, tasa de aprendizaje 0,05, el 90 % de las variables y el 80 % de las filas en cada árbol.

Entrenar y evaluar un pliegue tarda unos 6 minutos.

## 4. Resultados en validación

### 4.1 Por día de horizonte

| Día | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MASE LightGBM | 0,781 | 0,802 | 0,811 | 0,819 | 0,824 | 0,826 | 0,830 | 0,836 | 0,840 | 0,846 | 0,849 | 0,850 | 0,852 | 0,855 |
| MASE media de 7 días | 0,814 | 0,824 | 0,836 | 0,844 | 0,855 | 0,863 | 0,872 | 0,876 | 0,881 | 0,884 | 0,888 | 0,893 | 0,897 | 0,902 |
| Energía diaria LightGBM | 16,8 % | 17,8 % | 18,1 % | 18,5 % | 18,8 % | 19,0 % | 19,4 % | 19,7 % | 19,8 % | 20,0 % | 20,1 % | 20,4 % | 20,5 % | 20,5 % |
| Energía diaria media de 7 días | 18,4 % | 19,2 % | 19,8 % | 20,2 % | 20,6 % | 21,0 % | 21,2 % | 21,6 % | 21,8 % | 22,1 % | 22,3 % | 22,6 % | 22,7 % | 22,8 % |
| Sesgo LightGBM, mediana de los hogares | +0,11 % | +0,09 % | +0,02 % | +0,21 % | +0,04 % | +0,06 % | −0,21 % | −0,32 % | −0,35 % | −0,24 % | −0,12 % | −0,06 % | −0,01 % | +0,01 % |
| Sesgo LightGBM, total | +0,07 % | +0,13 % | −0,04 % | +0,13 % | 0,00 % | 0,00 % | −0,17 % | −0,30 % | −0,32 % | −0,16 % | −0,07 % | −0,09 % | −0,04 % | −0,01 % |

LightGBM cumple el umbral todos los días: menos MASE, menos error de la energía diaria y un sesgo mediano que no pasa de 0,4 puntos, muy dentro de ±2 %. El total, con las horas de todos los hogares juntas, queda en ±0,3 %. La mediana de 7 días tiene aún menos MASE (de 0,763 a 0,844), pero solo porque predice la mediana y subestima el consumo un 11,8 %.

### 4.2 Por franja y hora del día

| Franja | MASE LightGBM | MASE media de 7 días | Sesgo total LightGBM |
|---|---|---|---|
| De 06:00 a 18:00 | 0,870 | 0,917 | −0,3 % |
| De 18:00 a 06:00 | 0,777 | 0,788 | +0,1 % |

La ganancia está sobre todo entre las 07:00 y las 22:00, entre 0,02 y 0,07 de MASE, cuando el clima y el día de la semana cambian el consumo. Entre las 00:00 y las 05:00 pierde hasta 0,02: son las horas del consumo de base y del termo con temporizador, que la media de 7 días copia casi exactamente.

### 4.3 Por segmento

Con los 14 días juntos. El sesgo es el total, con las horas de todos los hogares juntas.

| Segmento | MASE LightGBM | MASE media de 7 días | Sesgo LightGBM | Sesgo media de 7 días |
|---|---|---|---|---|
| Laborable | 0,804 | 0,833 | +0,3 % | +1,5 % |
| Sábado | 0,873 | 0,904 | +0,1 % | −1,2 % |
| Domingo | 0,900 | 0,932 | −1,1 % | −4,7 % |
| Festivo | 0,815 | 0,844 | −3,3 % | −6,8 % |
| Verano | 0,691 | 0,720 | 0,0 % | +0,2 % |
| Otoño | 0,749 | 0,773 | −4,0 % | −2,7 % |
| Invierno | 1,100 | 1,136 | +1,1 % | +0,5 % |
| Primavera | 0,772 | 0,810 | +2,6 % | +1,7 % |
| Navidad | 0,721 | 0,761 | −0,7 % | −2,2 % |
| Calor (máxima de 30 °C o más) | 0,884 | **0,823** | +2,5 % | −14,9 % |
| Casa vacía (66 hogares) | 0,830 | 0,829 | +87,5 % | +76,1 % |

- **Gana en todos los segmentos menos dos.**
- **Días de calor:** pierde en MASE horario, pero empata en error de la energía diaria (21,5 % frente a 21,6 %) y sobrestima un 2,5 % donde la referencia subestima un 14,9 %. Subestimar es el error que da más autonomía de la real. La sección 5 explica por qué el MASE no refleja esto.
- **Casas vacías:** empata (0,830 frente a 0,829, en los 66 hogares con algún periodo así). Los dos sobrestiman mucho, porque ningún modelo puede saber que el hogar se ha vaciado.

## 5. Cómo se llegó a esta versión

Cada fila parte de la anterior. La primera versión ya mejoraba el MASE (0,799 el día 1 y 0,890 el día 14), pero sobrestimaba el consumo de forma creciente con el horizonte y era peor de noche que la media de 7 días.

| Paso | MASE día 1 / día 14 | Sesgo día 1 / día 14 | MASE noche | Qué se aprendió |
|---|---|---|---|---|
| Primera versión: sin pesos, con la estación | 0,799 / 0,890 | +0,6 % / +2,8 % | 0,813 | Sesgo creciente con el horizonte, peor de noche |
| Pesos proporcionales a la escala | 0,792 / 0,861 | −0,4 % / −0,4 % | 0,795 | **Causa del sesgo** (ver abajo). Sin estación aún: +1,9 % en invierno y −1,8 % en verano |
| Temperatura previa en lugar de la estación | 0,794 / 0,865 | +0,1 % / 0,0 % | 0,798 | Quita el sesgo por estación: +0,6 % en invierno y +0,8 % en verano |
| `CL` del último día y su media de 7 días | 0,794 / 0,863 | +0,2 % / −0,1 % | 0,789 | La noche empata con la referencia |
| Respuesta del hogar al calor y al frío | 0,791 / 0,860 | +0,3 % / +0,2 % | 0,786 | Días de calor de 0,93 a 0,89 |
| Identificador del hogar, parada temprana y reentrenamiento | **0,781 / 0,855** | **+0,1 % / 0,0 %** | **0,777** | Versión final |

**La causa del sesgo.** El modelo aprende el cociente entre el consumo y la escala. Cuando un hogar vuelve de una semana fuera, su escala es muy baja y el cociente vale 5 o 10. Con pérdida L2 y todas las filas con el mismo peso, esos cocientes enormes dominan el entrenamiento y empujan el pronóstico hacia arriba, más cuanto más lejos está la hora. Ponderar cada fila por su escala resuelve el problema:

| Peso de cada fila | Sesgo día 1 | Sesgo día 14 | MASE día 14 |
|---|---|---|---|
| Ninguno | +0,6 % | +2,8 % | 0,890 |
| Escala elevada a 0,5 | +0,1 % | +0,8 % | 0,868 |
| **Escala** | **−0,4 %** | **−0,4 %** | **0,861** |
| Escala al cuadrado (error en kWh²) | −1,1 % | −2,4 % | 0,850 |

La escala se toma relativa a la del hogar, para que los hogares que más consumen no pesen más, igual que en las métricas.

**Hipótesis descartadas.** Antes de dar con esa causa se comprobaron con los datos tres explicaciones, y ninguna se sostiene:

- **La estación:** sin ella, el sesgo se repartía entre estaciones pero no bajaba.
- **Una deriva del nivel entre años:** el consumo real frente a la media de 7 días es plano en los dos años (±0,2 %).
- **Una reversión a la media distinta entre años:** el consumo vuelve hacia la media de 28 días de forma parecida en los dos.

**La parada temprana necesita reentrenar.** Sin reentrenar, el modelo subestimaba un 3 % el día 14 y un 4,4 % en invierno. Con un solo año de ajuste, reservar sus últimos 42 días (más los 14 del horizonte) le quita al entrenamiento la entrada del invierno, que es justo lo que precede al año evaluado.

**Variantes descartadas:**

| Variante | MASE día 1 / día 14 | Sesgo día 1 / día 14 | Por qué se descarta |
|---|---|---|---|
| Pérdida L1 | 0,721 / 0,784 | −16,7 % / −17,4 % | Predice la mediana y subestima el consumo |
| Objetivo con `log1p` | 0,754 / 0,813 | −8,7 % / −9,7 % | Al deshacer la transformación predice algo cercano a la mediana |
| Pérdida Tweedie (potencia 1,5) | 0,780 / 0,847 | −1,3 % / −1,0 % | Algo menos de MASE y mejor con calor (0,86), pero subestima en todo el horizonte |
| Aprender la corrección sobre la media de 7 días (ancla) | 0,793 / 0,863 | +0,1 % / 0,0 % | Mejoras de milésimas; se prefiere lo más simple |
| 127 hojas, o 255 con un mínimo de 1.000 filas por hoja | ±0,004 de MASE | — | No cambia el resultado |
| Humedad relativa de la hora y media del día (`use_humidity=True`) | 0,790 / 0,859 | mediano entre +0,1 % y +0,5 % | Empeora un poco, como anticipaba el EDA (5.5): no aporta en Sídney |
| `GC` y `CL` con un modelo cada uno, sumados (`target_column`) | 0,805 / 0,871 | mediano entre +1,5 % y +1,9 % | Peor en todo, también de noche (0,804), y no corrige la subestimación de las horas del `CL` |

L1, `log1p` y Tweedie bajan el MASE a cambio de subestimar el consumo. Subestimar da a la batería más autonomía de la real, así que se mantiene L2.

**Los días de calor.** Su MASE (0,88 frente a 0,82 de la media de 7 días) fue lo último que se investigó. Ningún cambio en el modelo lo mueve:

| Lo que se probó | MASE con calor | Resultado |
|---|---|---|
| Respuesta del hogar al calor por umbral (días de 28 °C o más) | de 0,93 a 0,88 | Se queda en la versión final |
| Respuesta como pendiente frente a los grados de calor, del día y de la tarde, contraída hacia la mediana de los hogares | 0,88 | Sin mejora; queda como opción (`sensitivity_method="pendiente"`) |
| Temperatura de cada zona en lugar de la del centro de Sídney | — | No se probó: con calor, los hogares de Sídney salen peor (81 % de ellos) que los de Central Coast (74 %) y Hunter (78 %), así que la distancia al punto de ERA5 no lo explica. Se mantiene la G12 |

La causa está en la métrica. Con calor, el consumo de cada hora es muy asimétrico: la mayoría de los hogares apenas cambia y unos pocos se disparan. Un modelo que acierta la media sube un poco el pronóstico de todos y paga en error absoluto horario; repetir la última semana, como la media de 7 días, sale mejor en MASE. Lo confirman dos hechos:

- **L1, que predice la mediana,** tiene un MASE con calor de 0,77, mejor que la referencia, pero subestima un 19 %.
- **En la energía diaria,** que es lo que suma la batería, LightGBM empata con la referencia (21,5 % frente a 21,6 %) y su sesgo es de +2,5 % frente a −14,9 %.

**Las horas del `CL`.** En los 128 hogares con `CL` se toman como sus horas las del día en que su `CL` medio del periodo de ajuste es al menos el 25 % de su consumo medio. En esas horas LightGBM subestima un 3,1 % y en las demás sobrestima un 2,2 % (sesgo mediano), mientras que la media de 7 días queda cerca de 0 en las dos. Aun así tiene menos MASE en ellas (1,24 frente a 1,26), y en la energía del día los dos errores se compensan. Es la condición que la pregunta 4 ponía para probar `GC` y `CL` por separado: se probó y no lo corrige (−3,6 %), así que queda como limitación conocida.

**Temperaturas por encima de las del entrenamiento.** Ningún día de validación supera la máxima del periodo de ajuste (40,6 °C), así que no se puede medir. En los días de 35 a 40,6 °C, los más calurosos que hay, LightGBM sobrestima un 5,2 % y la media de 7 días subestima un 24,9 % (sesgo total), con MASE de 1,00 y 0,85. Por encima de 40,6 °C un árbol no extrapola: repite la respuesta de la hoja más alta, así que se esperaba que con más calor el pronóstico se quedara corto. La primera versión no les da tratamiento especial.

**En test ocurre lo contrario.** Los dos días que superan los 40,6 °C, el 8 y el 18 de enero de 2013 (41,2 y 44,8 °C), LightGBM sobrestima un 11,8 % y la media de 7 días subestima un 42,7 %. El modelo no distingue el calor por encima de 40,6 °C, como se esperaba, pero la respuesta que aprendió entre 38 y 40,6 °C, con solo dos días del ajuste, resulta demasiado alta, sobre todo por la mañana. Queda como limitación conocida: son dos días y el test no se usa para cambiar el modelo.

## 6. Qué usa el modelo

**Importancia de las variables** (ganancia total):

| Variable | Ganancia |
|---|---|
| Media de 7 días a la misma hora | 51 % |
| Identificador del hogar | 19 % |
| Media de 7 días del `CL` | 6 % |
| Variables de clima, todas juntas | alrededor del 12 % |
| Paso y día de horizonte | casi nada |

El modelo parte de la media de 7 días y la corrige. No necesita saber a qué distancia está la hora porque toda la historia es relativa al origen.

**Comprobación de plausibilidad con SHAP** (60.000 horas de 40 orígenes de validación, en [modelo_lightgbm.ipynb](../../notebooks/models/modelo_lightgbm.ipynb), sección 4.2):

- **Calor.** Por encima de 23 °C, el calor sube el consumo previsto, y mucho más en los hogares con más respuesta al calor en 2010-2011. Con 18 grados por encima, sube 0,27 veces la escala del hogar en el cuartil más sensible y 0,10 en el menos sensible.
- **Cambio de temperatura.** Un día más frío que la semana anterior sube el consumo, por la calefacción. Uno entre 3 y 7 °C más templado lo baja, y uno mucho más caluroso vuelve a subirlo, por el aire acondicionado.

Las dos respuestas tienen el sentido físico esperado.

## 7. Decisiones de modelado que fija

Están en [decisiones.md](decisiones.md), sección 9, con su justificación.

| Pregunta | Decisión |
|---|---|
| 2. Transformación `log1p` | Sin transformar: con `log1p` el modelo subestima un 9 % |
| 3. Función de pérdida | L2 sobre el consumo normalizado, con cada fila ponderada por su escala relativa a la del hogar. Tweedie y L1 subestiman |
| 4. Carga controlada | Se predice `demand_kwh`; el modelo recibe además el `CL` del último día y su media de 7 días. Predecir `GC` y `CL` por separado empeora |
| 5. Diferencias entre hogares | Modelo global normalizado por la media de 28 días, con el identificador del hogar y su respuesta al calor y al frío |
| 10. Variables meteorológicas | Las de la hora y el día pronosticados, más la temperatura de los 7 días anteriores y su diferencia, en lugar de la estación. Sin humedad, que empeora |
| 11. Días de calor | Se aceptan: empatan en energía diaria con mucho menos sesgo, y la diferencia de MASE horario viene de la asimetría del consumo, no del modelo. Las temperaturas fuera de rango no tienen tratamiento especial: en validación no hay ninguna, y en los dos días de test que las tienen el modelo sobrestima un 11,8 % |

También se añadió una regla general: si una parte del periodo de ajuste se reserva para elegir hiperparámetros, el modelo se reentrena después con el periodo entero.

## 8. Entregables y cómo reproducir

Todo está en la rama `feat/lightgbm`:

| Archivo | Contenido |
|---|---|
| [src/models/lightgbm_model.py](../../src/models/lightgbm_model.py) | Retardos relativos al origen, entrenamiento, pronóstico, evaluación y guardado |
| [src/features/weather.py](../../src/features/weather.py) | Variables de clima de cada hora, comunes a los modelos que usan ERA5 |
| [src/features/climate_response.py](../../src/features/climate_response.py) | Respuesta de cada hogar al calor y al frío (umbral y pendientes) |
| [tests/test_lightgbm_model.py](../../tests/test_lightgbm_model.py) | 19 pruebas con datos sintéticos, entre ellas que ninguna variable lee consumo posterior al origen |
| [notebooks/models/modelo_lightgbm.ipynb](../../notebooks/models/modelo_lightgbm.ipynb) | Análisis con gráficos: error por paso y día, sesgo, segmentos, importancia y SHAP |
| [resultados.md](resultados.md) y [decisiones.md](decisiones.md) | Cifras en las tablas comunes y decisiones de la sección 9 |
| `requirements.txt` | Añade `lightgbm` |

Para reproducirlo, con los datos procesados en `data/processed` (README, "Cómo preparar los datos"):

```
python -m src.models.baselines
python -m src.models.lightgbm_model
```

El segundo comando guarda en `data/results/`:

- las tablas de métricas, `lightgbm_validacion_*.parquet`;
- el modelo, `lightgbm_validacion.txt`;
- la **matriz de pronósticos** en kWh, `lightgbm_validacion_pronostico.npz`.

**Para la simulación de la batería.** La matriz de pronósticos se lee con `load_forecast` y contiene:

- `forecast`: hogares × orígenes × 337 pasos, NaN fuera del horizonte;
- `customers`, `origins` y `target_utc`: el hogar, el origen y el final de cada hora en UTC;
- `day`: el día de horizonte de cada hora.

Es la entrada que necesita la métrica de cadena: horas de suministro simuladas con los pronósticos menos las simuladas con el consumo real.