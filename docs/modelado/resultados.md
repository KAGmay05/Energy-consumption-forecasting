# Resultados de los modelos

Equipo 3 · Noviembre de 2026

Este documento reúne las cifras de todos los modelos de consumo para compararlos en un solo sitio. Las reglas con las que se miden están en [decisiones.md](decisiones.md), y el análisis de cada modelo, en su cuaderno.

**Las cifras son de validación (2011-2012), salvo las de las secciones 1.7 y 2.1, que son de test (2012-2013).** En test se han ejecutado las referencias, LightGBM y el modelo de semanas y meses, una sola vez ([decisiones.md](decisiones.md), sección 2).

## En breve

- **El umbral es la media de 7 días.** Es la mejor referencia sin sesgo: MASE de 0,81 el día 1 a 0,90 el día 14 y error de la energía diaria del 18,4 al 22,8 %.
- **La mediana de 7 días tiene menos MASE, pero subestima el consumo un 11,8 % en total.** Superarla en MASE no basta si es a costa del sesgo.
- **El mayor error de la media de 7 días está en el invierno y los fines de semana.** Su mayor sesgo, aparte de las casas vacías, está en los días de 30 °C o más, en los que subestima el consumo un 14,9 % en total.
- **LightGBM, primera versión: pasa el umbral los 14 días.** MASE de 0,78 el día 1 y 0,86 el día 14, error de la energía diaria del 16,8 al 20,5 % y sesgo mediano entre −0,4 % y +0,2 %. De noche también gana (0,777 frente a 0,788). Los días de calor empata en error de la energía diaria con mucho menos sesgo, y solo pierde en MASE horario (sección 1.5).
- **LightGBM en test: también pasa el umbral los 14 días.** MASE de 0,77 el día 1 y 0,82 el día 14, frente a 0,81 y 0,88 de la media de 7 días, error de la energía diaria del 16,7 al 20,0 % y sesgo mediano entre +0,1 % y +0,5 %. En los dos días más calurosos que los del periodo de ajuste sobrestima el consumo un 11,8 % (sección 1.7).
- **Cuantiles: la referencia cubre menos de lo nominal.** Con los cuantiles de la misma hora en los 28 días anteriores, el intervalo del 80 % cubre el 70,9 % de las horas, y la pinball media va de 0,235 el día 1 a 0,258 el día 14. Un modelo cuantílico aporta si tiene menos pinball los 14 días y su intervalo del 80 % cubre entre el 75 y el 85 % (sección 1.6).
- **LightGBM cuantílico pasa ese umbral, con y sin CQR.** Pinball media de 0,222 el día 1 a 0,246 el día 14 sin calibrar, y de 0,223 a 0,247 con CQR. El intervalo del 80 % cubre el 77,6 y el 84,5 % (sección 1.6).
- **TFT cuantílico: intervalos algo peores que los de LightGBM, pero mejor calibrados.** Su pinball con los 14 días juntos es de 0,246, frente a 0,239 de LightGBM con CQR y 0,250 de la referencia. Con CQR, su intervalo del 80 % cubre el 82,2 %. Su media no pasa el umbral puntual los 14 días, porque en MASE solo bate a la media de 7 días en la segunda parte del horizonte (sección 1.6).
- **Chronos-2, sin entrenar: pasa el umbral de cuantiles con CQR, pero no el puntual.** Pinball media de 0,213 el día 1 a 0,246 el día 14, menor que la de LightGBM con CQR (0,223 a 0,247), y el intervalo del 80 % cubre el 82,0 % (el 73,8 % sin calibrar). Su media mejora el MASE (0,75 a 0,87) y la energía diaria (15,5 a 22,2 %) de la media de 7 días los 14 días, pero sobrestima entre un 1,5 y un 4,2 % y solo cumple la tolerancia del sesgo el día 1 (sección 1.6).
- **Semanas y meses.** El consumo reciente es la mejor referencia hasta 28 días de antelación en la semana y hasta 14 en el mes. Después lo es el año anterior, con un error del 23,1 % y del 17,8 %.
- **El modelo de semanas y meses baja ese umbral en 15 de 16 casos.** Error del 11,6 al 15,9 % en el mes y del 14,8 al 19,6 % en la semana a partir de 7 días de antelación. No lo baja en la semana que empieza hoy, que cubre LightGBM horario (sección 2).
- **El modelo de semanas y meses en test: también baja el umbral en 15 de 16 casos.** Error del 11,4 al 15,1 % en el mes y del 14,5 al 18,3 % en la semana a partir de 7 días de antelación. Su intervalo del 80 % cubre el 80,2 % de las semanas y el 79,2 % de los meses. A 273 días sobrestima un 6 %, en parte por promediar dos años anteriores que consumían más (sección 2.1).

## Estado

| Modelo | Validación | Test | Cuaderno |
|---|---|---|---|
| Referencias horarias | Hecha | Hecho (sección 1.7) | [baselines.ipynb](../../notebooks/models/baselines.ipynb) y, en test, [resultados_test.ipynb](../../notebooks/models/resultados_test.ipynb) |
| Referencias de semanas y meses | Hecha | Hecho (sección 2.1) | [baselines.ipynb](../../notebooks/models/baselines.ipynb), sección 4 |
| Referencia de cuantiles | Hecha | Hecho (sección 1.7) | |
| LightGBM | Hecha, primera versión | Hecho (sección 1.7) | [modelo_lightgbm.ipynb](../../notebooks/models/modelo_lightgbm.ipynb) y, en test, [resultados_test.ipynb](../../notebooks/models/resultados_test.ipynb) |
| LightGBM cuantílico | Hecha, con y sin CQR | Pendiente | [modelo_lightgbm_cuantiles.ipynb](../../notebooks/models/modelo_lightgbm_cuantiles.ipynb) |
| LSTM | Pendiente | Pendiente | |
| TFT | Hecha, con y sin CQR (sección 1.6) | Pendiente | Sin cuaderno. La comparación con LightGBM está en [resultados_tft_vs_lightgbm.md](resultados_tft_vs_lightgbm.md) |
| Chronos-2 | Hecha, con y sin CQR (sección 1.6) | Pendiente | [modelo_chronos2.ipynb](../../notebooks/models/modelo_chronos2.ipynb) |
| Modelo de semanas y meses | Hecha (sección 2) | Hecho (sección 2.1) | [modelo_semanas_meses.ipynb](../../notebooks/models/modelo_semanas_meses.ipynb) |

## Cómo leer las cifras

- **Día.** Día de horizonte: el 1 es el día del origen y el 14, trece días después.
- **MASE.** Error absoluto medio del hogar dividido por el de copiar la hora de 24 horas antes en el periodo de ajuste. Menos es mejor. Se da la mediana de los 300 hogares.
- **Energía diaria.** Error absoluto medio de la energía de un día, en % de la energía diaria media del hogar. Se da la mediana de los 300 hogares.
- **Sesgo.** En %. Es positivo si el modelo sobrestima el consumo. Un sesgo negativo da más autonomía de la real. Se da de dos formas: la mediana de los hogares, que es la que entra en el umbral, y el total, con las horas de todos los hogares juntas, donde pesan más los que más consumen.
- **Cuantiles.** Pinball, cobertura, anchura y Winkler ([decisiones.md](decisiones.md), sección 3). La pinball, la anchura y el Winkler están en unidades de la escala del MASE y se da la mediana de los hogares. La cobertura es el % de horas con el real dentro del intervalo, con todas las horas juntas.
- **En negrita**, la referencia que fija el umbral.

## 1. Consumo horario, hasta 14 días

### 1.1 Error

| Modelo | MASE día 1 | MASE día 2 | MASE día 7 | MASE día 14 | Energía día 1 | Energía día 2 | Energía día 7 | Energía día 14 |
|---|---|---|---|---|---|---|---|---|
| **Media de 7 días** | **0,81** | **0,82** | **0,87** | **0,90** | **18,4 %** | **19,2 %** | **21,2 %** | **22,8 %** |
| Mediana de 7 días | 0,76 | 0,78 | 0,82 | 0,84 | 19,5 % | 20,5 % | 22,4 % | 24,2 % |
| Persistencia de 24 h | 0,94 | 1,00 | 0,99 | 1,03 | 19,6 % | 22,0 % | 24,0 % | 26,0 % |
| Persistencia de 168 h | 0,99 | 0,99 | 0,99 | 1,03 | 24,0 % | 24,1 % | 24,0 % | 26,0 % |
| Climatología | 0,96 | 0,96 | 0,97 | 0,97 | 26,4 % | 26,4 % | 26,5 % | 26,4 % |
| LightGBM | 0,78 | 0,80 | 0,83 | 0,86 | 16,8 % | 17,8 % | 19,4 % | 20,5 % |
| Chronos-2 | 0,75 | 0,78 | 0,82 | 0,87 | 15,5 % | 17,5 % | 20,3 % | 22,2 % |

### 1.2 Sesgo

Las dos primeras columnas son la mediana de los hogares. Las demás son el sesgo total, y las dos últimas juntan los 14 días. La franja de 18:00 a 06:00 es la que cubre la batería sin sol.

| Modelo | Día 1 | Día 14 | Día 1, total | Día 14, total | De 06:00 a 18:00, total | De 18:00 a 06:00, total |
|---|---|---|---|---|---|---|
| **Media de 7 días** | **0,0 %** | **0,0 %** | **0,0 %** | **+0,1 %** | **−0,1 %** | **0,0 %** |
| Mediana de 7 días | −11,4 % | −11,7 % | −11,8 % | −11,8 % | −15,6 % | −8,5 % |
| Persistencia de 24 h | 0,0 % | 0,0 % | 0,0 % | 0,0 % | −0,1 % | 0,0 % |
| Persistencia de 168 h | 0,0 % | 0,0 % | 0,0 % | 0,0 % | −0,1 % | 0,0 % |
| Climatología | +5,0 % | +4,9 % | +6,3 % | +6,4 % | +6,7 % | +5,8 % |
| LightGBM | +0,1 % | 0,0 % | +0,1 % | 0,0 % | −0,3 % | +0,1 % |
| Chronos-2 | +1,5 % | +4,2 % | +1,7 % | +4,5 % | +4,7 % | +2,5 % |

### 1.3 El umbral, día a día

Cuándo aporta un modelo está en [decisiones.md](decisiones.md), sección 3. Las cifras son medianas de los hogares. El sesgo es solo informativo, porque la regla lo compara con una tolerancia fija, y la última columna es la referencia del MAE.

| Día | MASE | Sesgo | Energía diaria | MASE de la mediana de 7 días |
|---|---|---|---|---|
| 1 | 0,814 | −0,01 % | 18,4 % | 0,763 |
| 2 | 0,824 | +0,01 % | 19,2 % | 0,777 |
| 3 | 0,836 | −0,01 % | 19,8 % | 0,786 |
| 4 | 0,844 | −0,01 % | 20,2 % | 0,796 |
| 5 | 0,855 | −0,06 % | 20,6 % | 0,803 |
| 6 | 0,863 | −0,08 % | 21,0 % | 0,807 |
| 7 | 0,872 | −0,08 % | 21,2 % | 0,817 |
| 8 | 0,876 | −0,12 % | 21,6 % | 0,822 |
| 9 | 0,881 | −0,15 % | 21,8 % | 0,827 |
| 10 | 0,884 | −0,19 % | 22,1 % | 0,830 |
| 11 | 0,888 | −0,14 % | 22,3 % | 0,833 |
| 12 | 0,893 | −0,13 % | 22,6 % | 0,839 |
| 13 | 0,897 | −0,11 % | 22,7 % | 0,839 |
| 14 | 0,902 | −0,03 % | 22,8 % | 0,844 |

### 1.4 Por segmento

Con los 14 días juntos. Los segmentos se definen en [decisiones.md](decisiones.md), sección 5. La casa vacía solo aparece en 66 hogares.

**MASE**

| Modelo | Laborable | Sábado | Domingo | Festivo | Verano | Otoño | Invierno | Primavera | Navidad | Calor | Casa vacía |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Media de 7 días** | **0,83** | **0,90** | **0,93** | **0,84** | **0,72** | **0,77** | **1,14** | **0,81** | **0,76** | **0,82** | **0,83** |
| Mediana de 7 días | 0,77 | 0,86 | 0,90 | 0,81 | 0,67 | 0,72 | 1,08 | 0,75 | 0,73 | 0,79 | 0,67 |
| Persistencia de 24 h | 1,00 | 1,07 | 1,11 | 0,97 | 0,87 | 0,93 | 1,36 | 0,97 | 0,91 | 0,98 | 0,80 |
| Persistencia de 168 h | 0,97 | 1,07 | 1,10 | 1,00 | 0,86 | 0,89 | 1,31 | 0,95 | 0,90 | 0,95 | 0,89 |
| Climatología | 0,94 | 1,02 | 1,02 | 0,96 | 0,85 | 0,89 | 1,23 | 0,85 | 0,92 | 0,94 | 1,45 |
| LightGBM | 0,80 | 0,87 | 0,90 | 0,82 | 0,69 | 0,75 | 1,10 | 0,77 | 0,72 | 0,88 | 0,83 |
| Chronos-2 | 0,80 | 0,87 | 0,89 | 0,90 | 0,69 | 0,76 | 1,07 | 0,78 | 0,75 | 0,78 | 0,84 |

**Sesgo total (%)**

| Modelo | Laborable | Sábado | Domingo | Festivo | Verano | Otoño | Invierno | Primavera | Navidad | Calor | Casa vacía |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Media de 7 días** | **+1,5** | **−1,2** | **−4,7** | **−6,8** | **+0,2** | **−2,7** | **+0,5** | **+1,7** | **−2,2** | **−14,9** | **+76,1** |
| Mediana de 7 días | −10,5 | −12,9 | −16,0 | −17,4 | −12,1 | −14,0 | −10,7 | −10,7 | −13,9 | −25,2 | +49,8 |
| Persistencia de 24 h | +1,5 | −1,2 | −4,7 | −6,0 | 0,0 | −1,8 | +0,5 | +1,0 | −1,6 | −14,7 | +60,9 |
| Persistencia de 168 h | +0,3 | −0,2 | 0,0 | −6,0 | +0,2 | −2,7 | +0,6 | +1,7 | −2,9 | −16,4 | +76,5 |
| Climatología | +6,4 | +7,5 | +3,3 | +9,7 | +16,0 | +5,2 | +3,3 | +1,5 | +17,7 | −8,1 | +242,0 |
| LightGBM | +0,3 | +0,1 | −1,1 | −3,3 | 0,0 | −4,0 | +1,1 | +2,6 | −0,7 | +2,5 | +87,5 |
| Chronos-2 | +3,8 | +3,4 | +1,3 | +7,9 | +2,6 | +0,1 | +4,2 | +7,0 | +4,6 | −11,5 | +86,7 |

### 1.5 LightGBM

Modelo global para los 300 hogares, con el paso *h* como variable y el consumo dividido por la media del hogar en los 28 días anteriores al origen ([lightgbm_model.py](../../src/models/lightgbm_model.py)). Se ejecuta con `python -m src.models.lightgbm_model`, que guarda también la matriz de pronósticos para la simulación de la batería (`data/results/lightgbm_validacion_pronostico.npz`). El análisis está en [modelo_lightgbm.ipynb](../../notebooks/models/modelo_lightgbm.ipynb). Las decisiones que fija están en [decisiones.md](decisiones.md), sección 9 (preguntas 2, 3, 4, 5, 9, 10 y 11).

**Frente al umbral, día a día.** Cumple las tres condiciones los 14 días ([decisiones.md](decisiones.md), sección 3): menos MASE y menos error de la energía diaria que la media de 7 días, y un sesgo mediano entre −0,4 % y +0,2 %, muy dentro de ±2 %.

| Día | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MASE | 0,781 | 0,802 | 0,811 | 0,819 | 0,824 | 0,826 | 0,830 | 0,836 | 0,840 | 0,846 | 0,849 | 0,850 | 0,852 | 0,855 |
| MASE de la media de 7 días | 0,814 | 0,824 | 0,836 | 0,844 | 0,855 | 0,863 | 0,872 | 0,876 | 0,881 | 0,884 | 0,888 | 0,893 | 0,897 | 0,902 |
| Energía diaria | 16,8 % | 17,8 % | 18,1 % | 18,5 % | 18,8 % | 19,0 % | 19,4 % | 19,7 % | 19,8 % | 20,0 % | 20,1 % | 20,4 % | 20,5 % | 20,5 % |
| Energía diaria de la media de 7 días | 18,4 % | 19,2 % | 19,8 % | 20,2 % | 20,6 % | 21,0 % | 21,2 % | 21,6 % | 21,8 % | 22,1 % | 22,3 % | 22,6 % | 22,7 % | 22,8 % |
| Sesgo, mediana de los hogares | +0,11 % | +0,09 % | +0,02 % | +0,21 % | +0,04 % | +0,06 % | −0,21 % | −0,32 % | −0,35 % | −0,24 % | −0,12 % | −0,06 % | −0,01 % | +0,01 % |
| Sesgo total | +0,07 % | +0,13 % | −0,04 % | +0,13 % | 0,00 % | 0,00 % | −0,17 % | −0,30 % | −0,32 % | −0,16 % | −0,07 % | −0,09 % | −0,04 % | −0,01 % |

**De noche** (de 18:00 a 06:00), MASE de 0,777 frente a 0,788. Pierde entre 0,01 y 0,02 de 02:00 a 05:00 y gana entre 0,02 y 0,07 de 07:00 a 22:00.

**Qué se probó.** Todas las cifras son de validación, y cada fila parte de la anterior. La primera versión, con pesos iguales y la estación como variable, ya mejoraba el MASE, pero sobrestimaba el consumo de forma creciente con el horizonte (+0,6 % el día 1 y +2,8 % el día 14) y era peor de noche (0,813 frente a 0,788).

| Cambio | Resultado |
|---|---|
| Pesos proporcionales a la escala | **Causa del sesgo.** Sin pesos, las filas con escala muy baja, como la vuelta de una casa vacía, tienen cocientes enormes que dominan la pérdida L2. Con la escala al cuadrado (error en kWh²) el sesgo pasa a −2,4 %; con la escala sin elevar queda en −0,4 %, y el MASE del día 14 baja de 0,89 a 0,86. La escala se toma relativa a la del hogar, para que los hogares que más consumen no pesen más |
| Temperatura media de los 7 días anteriores y su diferencia con el día pronosticado, en lugar de la estación | Corrige el sesgo por estación (+1,9 % en invierno y −1,8 % en verano con la estación). Con un solo año de ajuste, la estación hace que el modelo repita la evolución de ese año |
| `CL` de la misma hora del último día y su media de 7 días | La noche pasa de 0,798 a 0,789: el modelo ve el temporizador del termo por separado del resto del consumo |
| Sensibilidad del hogar al calor y al frío en el periodo de ajuste | Los días de calor pasan de 0,93 a 0,89. Con calor, el modelo sobrestimaba al 79 % de los hogares (+10 % el hogar mediano): aplicaba a todos la subida del aire acondicionado |
| Identificador del hogar como variable categórica | MASE del día 1 de 0,79 a 0,78 y noche de 0,786 a 0,777. Solo sirve para los hogares del entrenamiento: para uno nuevo se quita (`use_customer=False`) y se vuelve a la fila anterior |
| Número de árboles con parada temprana (últimos 42 días del ajuste) y reentrenamiento con todo el periodo | Elige 493 árboles. Sin reentrenar, el modelo pierde la entrada del invierno, que es el final del periodo de ajuste, y subestima un 4,4 % en invierno |

Se descartaron:

- **Aprender la corrección sobre la media de 7 días (ancla):** mejoras de milésimas.
- **Más hojas (127, o 255 con un mínimo de 1.000 filas por hoja):** el MASE apenas cambia (±0,004).
- **Humedad** (de la hora y media del día): MASE de 0,790 el día 1 y 0,859 el día 14, algo peor.
- **`GC` y `CL` con un modelo cada uno, sumados:** MASE de 0,805 y 0,871, noche de 0,804 y sesgo mediano de +1,5 % a +1,9 %. Tampoco corrige las horas del `CL` (ver abajo).
- **Otras pérdidas.** Con L1 o con el objetivo transformado con `log1p`, el modelo predice algo cercano a la mediana: el MASE baja mucho (0,72 y 0,75 el día 1), pero subestima el consumo un 17 % y un 9 %, como la mediana de 7 días. Tweedie (potencia 1,5) tiene un MASE algo menor (0,847 el día 14) y es mejor con calor (0,86, sesgo −0,4 %), pero subestima un 1 % en todo el horizonte. Las tres dan más autonomía de la real, así que se mantiene L2.

| Pérdida | MASE día 1 | MASE día 14 | Sesgo día 1 | Sesgo día 14 | MASE con calor |
|---|---|---|---|---|---|
| **L2** | **0,781** | **0,855** | **+0,1 %** | **0,0 %** | **0,88** |
| Tweedie | 0,780 | 0,847 | −1,3 % | −1,0 % | 0,86 |
| L1 | 0,721 | 0,784 | −16,7 % | −17,4 % | 0,77 |
| L2 con `log1p` | 0,754 | 0,813 | −8,7 % | −9,7 % | 0,80 |
- **Deriva del nivel o reversión a la media distinta entre años, como causas del sesgo:** el consumo frente a la media de 7 días es plano en los dos años y la reversión es parecida.

**Días de calor.** MASE de 0,88 frente a 0,82 de la media de 7 días, pero el mismo error de la energía diaria (21,5 % frente a 21,6 %) y un sesgo de +2,5 % frente a −14,9 %. Con calor el consumo de cada hora es muy asimétrico: la mayoría de los hogares apenas cambia y unos pocos se disparan, así que acertar la media cuesta error absoluto horario. L1, que predice la mediana, tiene un MASE de 0,77 esos días y subestima un 19 %. Ningún cambio en el modelo movió ese MASE: la respuesta del hogar como pendiente con contracción da 0,88, y la temperatura por zona no se probó porque los hogares de Sídney salen peor que los de fuera.

**Las horas del `CL`.** En los 128 hogares con `CL` se toman como sus horas las del día en que su `CL` medio del periodo de ajuste es al menos el 25 % de su consumo medio. En esas horas LightGBM subestima un 3,1 % y en las demás sobrestima un 2,2 % (sesgo mediano), mientras que la media de 7 días queda cerca de 0 en las dos. Aun así tiene menos MASE en ellas (1,24 frente a 1,26), y en la energía del día los dos errores se compensan. Es la condición que la pregunta 4 ponía para probar `GC` y `CL` por separado: se probó y no lo corrige (−3,6 %), así que queda como limitación conocida.

**Temperaturas por encima de las del entrenamiento.** Ningún día de validación supera la máxima del periodo de ajuste (40,6 °C), así que no se puede medir. En los días de 35 a 40,6 °C, los más calurosos que hay, LightGBM sobrestima un 5,2 % y la media de 7 días subestima un 24,9 % (sesgo total), con MASE de 1,00 y 0,85. Por encima de 40,6 °C un árbol no extrapola: repite la respuesta de la hoja más alta, así que se esperaba que con más calor el pronóstico se quedara corto. El test sí tiene dos días así, en la ola de calor de enero de 2013, y ocurre lo contrario: sobrestima (sección 1.7). La primera versión no les da tratamiento especial.

**Pendiente.**

- **Festivos y otoño.** Sesgo de −3,3 % y −4,0 %, parecido al de la media de 7 días (−6,8 % y −2,7 %). En test, el de los festivos desaparece (+0,1 %) y el del otoño sigue (−3,2 %).

### 1.6 Cuantiles: la referencia y el umbral

La referencia de los modelos cuantílicos son los cuantiles de la misma hora en los 28 días anteriores al origen ([decisiones.md](decisiones.md), §7). Cuándo aporta un modelo cuantílico está en [decisiones.md](decisiones.md), sección 3. La pinball, la anchura y el Winkler están en unidades de la escala del MASE y son la mediana de los hogares. La cobertura junta todas las horas de todos los hogares.

| Intervalo | Cobertura | Cobertura, mediana de los hogares | Anchura | Winkler |
|---|---|---|---|---|
| 90 % | 80,2 % | 80,7 % | 2,82 | 5,32 |
| **80 %** | **70,9 %** | 71,4 % | 2,12 | 4,07 |
| 50 % | 43,7 % | 44,1 % | 1,03 | 2,65 |

**El umbral, día a día.** La pinball media de los siete cuantiles de la referencia (la fila «media») y, como información, la cobertura de su intervalo del 80 %.

| Día | Pinball media | Cobertura del 80 % |
|---|---|---|
| 1 | 0,235 | 73,0 % |
| 2 | 0,238 | 72,5 % |
| 3 | 0,241 | 72,1 % |
| 4 | 0,243 | 71,8 % |
| 5 | 0,245 | 71,4 % |
| 6 | 0,247 | 71,1 % |
| 7 | 0,249 | 70,8 % |
| 8 | 0,252 | 70,5 % |
| 9 | 0,253 | 70,3 % |
| 10 | 0,253 | 70,1 % |
| 11 | 0,255 | 69,9 % |
| 12 | 0,256 | 69,7 % |
| 13 | 0,258 | 69,5 % |
| 14 | 0,258 | 69,3 % |

- **La referencia cubre menos de lo nominal en los tres intervalos**, y menos cuanto más lejos está el día: el del 80 % cubre del 73,0 % el día 1 al 69,3 % el día 14. No pasaría su propio umbral de cobertura.
- **La mediana está bien centrada y fallan las colas.** El real queda por debajo del cuantil 0,5 en el 49,9 % de las horas, pero por debajo del 0,05 en el 10,6 % y por encima del 0,95 en el 9,2 %. Los intervalos son demasiado estrechos, no están desplazados.
- **Una parte se debe a tener solo 28 valores.** Con 28 valores independientes, el intervalo del 80 % entre cuantiles interpolados cubre de media 80 × 27/29 = 74,5 %, aunque el consumo no cambie con el tiempo (`test_recent_quantiles_are_sorted_and_evaluable`). El resto, hasta el 70,9 %, se debe a que el consumo cambia de un mes a otro, y crece con el horizonte.
- **Por segmento** (intervalo del 80 %). Cubre peor los festivos (66,4 %), el otoño (67,9 %) y los fines de semana (68,8 % el sábado y 69,0 % el domingo). El invierno tiene la mayor pinball (0,317, frente a 0,202 del verano). De noche cubre el 70,4 % y de día, el 71,3 %.
- **Casa vacía.** Cubre el 50,9 % de las horas, y la mediana de los 66 hogares con días vacíos, el 29,2 %. Los 28 días anteriores suelen ser con la casa ocupada, así que los cuantiles quedan muy por encima del consumo.

Las tablas completas están en `data/results/referencia_cuantiles_validacion_*.parquet`, el umbral en `umbral_validacion_cuantiles_pinball.parquet` y `umbral_validacion_cuantiles_cobertura.parquet`, y los cuantiles en `cuantiles_cuantiles_28_dias_validacion.npz`, para compararlos con `comparar_cuantiles`.

#### LightGBM cuantílico

Un modelo por cuantil con la configuración de la primera versión (sección 1.5), sin calibrar y calibrado con CQR ([lightgbm_quantiles.py](../../src/models/lightgbm_quantiles.py)). Se ejecuta con `python -m src.models.lightgbm_quantiles`. El análisis está en [modelo_lightgbm_cuantiles.ipynb](../../notebooks/models/modelo_lightgbm_cuantiles.ipynb). El pronóstico puntual sigue siendo el de la sección 1.5, que pasa su umbral.

**Las dos versiones pasan el umbral:** menos pinball que la referencia los 14 días y cobertura del intervalo del 80 % dentro de la banda del 75 al 85 %.

| Modelo | Intervalo | Cobertura | Cobertura, mediana de los hogares | Anchura | Winkler |
|---|---|---|---|---|---|
| LightGBM | 90 % | 87,9 % | 88,5 % | 3,28 | 5,01 |
| LightGBM | 80 % | 77,6 % | 78,2 % | 2,32 | 3,88 |
| LightGBM | 50 % | 48,0 % | 48,1 % | 1,10 | 2,54 |
| LightGBM con CQR | 90 % | 93,3 % | 93,7 % | 3,57 | 5,06 |
| LightGBM con CQR | 80 % | 84,5 % | 84,9 % | 2,49 | 3,91 |
| LightGBM con CQR | 50 % | 54,1 % | 54,0 % | 1,17 | 2,53 |

Pinball media y cobertura, día a día:

| Día | Referencia | LightGBM | LightGBM con CQR | Cobertura del 80 %, LightGBM | Cobertura del 80 %, con CQR |
|---|---|---|---|---|---|
| 1 | 0,235 | 0,222 | 0,223 | 78,6 % | 83,4 % |
| 2 | 0,238 | 0,227 | 0,227 | 78,3 % | 83,8 % |
| 3 | 0,241 | 0,230 | 0,230 | 78,2 % | 84,0 % |
| 4 | 0,243 | 0,231 | 0,232 | 78,0 % | 84,3 % |
| 5 | 0,245 | 0,233 | 0,234 | 77,9 % | 84,5 % |
| 6 | 0,247 | 0,235 | 0,236 | 77,8 % | 84,5 % |
| 7 | 0,249 | 0,238 | 0,239 | 77,5 % | 84,7 % |
| 8 | 0,252 | 0,241 | 0,241 | 77,4 % | 84,5 % |
| 9 | 0,253 | 0,242 | 0,243 | 77,3 % | 84,7 % |
| 10 | 0,253 | 0,243 | 0,244 | 77,3 % | 84,7 % |
| 11 | 0,255 | 0,244 | 0,245 | 77,2 % | 84,8 % |
| 12 | 0,256 | 0,245 | 0,246 | 77,2 % | 84,9 % |
| 13 | 0,258 | 0,245 | 0,246 | 77,1 % | 85,1 % |
| 14 | 0,258 | 0,246 | 0,247 | 76,9 % | 85,3 % |

- **La mejora viene del modelo, no de la calibración.** La pinball media con los 14 días juntos es de 0,238 sin calibrar y 0,239 con CQR, frente a 0,250 de la referencia.
- **El CQR ensancha de más.** El intervalo del 80 % pasa de cubrir el 77,6 % al 84,5 %, cerca del límite de la banda. En los orígenes de calibración, de mayo y junio, el modelo sin reentrenar se queda corto y el consumo se sale sobre todo por arriba: el 15,7 % de las horas supera el cuantil 0,9, pero el 10,4 % queda por debajo del 0,1. CQR corrige los dos lados por igual, así que el extremo inferior baja sin necesitarlo: con CQR, solo el 5,6 % de las horas evaluadas queda por debajo del cuantil 0,1.
- **Casa vacía.** Es donde más ayuda el CQR: la cobertura del 80 % sube del 56,4 al 75,7 %. En los demás segmentos, con CQR, está entre el 82,4 y el 85,5 %.
- **Residuos para el Monte Carlo.** Su formato y cómo usarlos están en [formato_residuos.md](formato_residuos.md). Hay que centrarlos antes: tal cual, inflan el consumo simulado un 14 %.

#### TFT cuantílico

El Temporal Fusion Transformer con pérdida cuantílica, sin calibrar y calibrado con el mismo CQR que LightGBM ([tft.md](tft.md), [tft_model.py](../../src/models/tft_model.py)). Se ejecuta con `python -m src.models.tft_model`. La comparación completa con LightGBM, por día de horizonte y por segmento, está en [resultados_tft_vs_lightgbm.md](resultados_tft_vs_lightgbm.md).

| Modelo | Intervalo | Cobertura | Anchura | Winkler |
|---|---|---|---|---|
| TFT | 90 % | 88,8 % | 3,32 | 5,11 |
| TFT | 80 % | 78,0 % | 2,39 | 4,05 |
| TFT | 50 % | 46,7 % | 1,07 | 2,64 |
| TFT con CQR | 90 % | 92,0 % | 3,47 | 5,13 |
| TFT con CQR | 80 % | 82,2 % | 2,48 | 4,05 |
| TFT con CQR | 50 % | 51,9 % | 1,13 | 2,64 |

- **Cobertura: pasa.** El intervalo del 80 % cubre el 78,0 % sin calibrar y el 82,2 % con CQR, dentro de la banda del 75 al 85 %.
- **Pinball: falta compararla día a día.** Con los 14 días juntos es de 0,246, con y sin CQR, por debajo de la de la referencia (0,250). Falta la tabla día a día frente al umbral de arriba (`cuantiles_por_dia`, fila `media`).
- **Frente a LightGBM con CQR, sus intervalos son algo peores.** Su pinball es un 3 % mayor (0,246 frente a 0,239) y su Winkler es mayor casi todos los días y en casi todos los segmentos. La diferencia es pequeña y baja con el horizonte: en el intervalo del 90 %, va del +1,8 % el día 1 al +0,5 % el día 14.
- **Queda más cerca de lo nominal.** Con CQR, el TFT se pasa unos 2 puntos en los tres intervalos, y LightGBM, de 3,3 a 4,5. Sus intervalos son algo más estrechos, en parte porque cubren menos.
- **Pierde en los días de calor y con la casa vacía.** Los días de calor, su Winkler del 90 % es un 6,5 % peor que el de LightGBM. Con la casa vacía, su intervalo del 90 % cubre el 80,3 % de las horas, frente al 86,1 % de LightGBM.
- **Pronóstico puntual: la media, no la mediana.** La mediana subestima el consumo entre un 16 y un 17 %. La media tiene un MASE de 0,824 a 0,880, un error de la energía diaria del 17,4 al 20,8 % y un sesgo de −0,4 a −1,1 %. Bate a la media de 7 días en energía diaria los 14 días, pero en MASE solo en la segunda parte del horizonte, así que no pasa el umbral de la sección 1.3 los 14 días. LightGBM (sección 1.5) sigue siendo el mejor pronóstico puntual.

Las tablas están en `data/results/tft_validacion_*.parquet` y `tft_cqr_validacion_*.parquet`, y los cuantiles, en `cuantiles_tft_validacion.npz` y `cuantiles_tft_cqr_validacion.npz`.

#### Chronos-2

Modelo fundacional usado sin entrenar con nuestros datos, con el calendario y la temperatura como covariables y 2048 horas de historia, sin calibrar y calibrado con el mismo CQR que los demás ([chronos2.md](chronos2.md), [chronos2_model.py](../../src/models/chronos2_model.py)). El análisis está en [modelo_chronos2.ipynb](../../notebooks/models/modelo_chronos2.ipynb), ejecutado en Google Colab con una GPU T4.

| Modelo | Intervalo | Cobertura | Cobertura, mediana de los hogares | Anchura | Winkler |
|---|---|---|---|---|---|
| Chronos-2 | 90 % | 85,4 % | 85,8 % | 3,21 | 5,02 |
| Chronos-2 | 80 % | 73,8 % | 74,2 % | 2,26 | 3,88 |
| Chronos-2 | 50 % | 45,2 % | 45,6 % | 1,06 | 2,52 |
| Chronos-2 con CQR | 90 % | 91,5 % | 91,5 % | 3,42 | 4,99 |
| Chronos-2 con CQR | 80 % | 82,0 % | 82,1 % | 2,41 | 3,87 |
| Chronos-2 con CQR | 50 % | 52,2 % | 52,0 % | 1,13 | 2,52 |

Pinball media y cobertura, día a día:

| Día | Referencia | Chronos-2 | Chronos-2 con CQR | Cobertura del 80 %, Chronos-2 | Cobertura del 80 %, con CQR |
|---|---|---|---|---|---|
| 1 | 0,235 | 0,213 | 0,213 | 75,6 % | 81,6 % |
| 2 | 0,238 | 0,222 | 0,222 | 74,1 % | 82,1 % |
| 3 | 0,241 | 0,227 | 0,226 | 74,8 % | 82,0 % |
| 4 | 0,243 | 0,231 | 0,231 | 73,7 % | 82,4 % |
| 5 | 0,245 | 0,233 | 0,233 | 74,3 % | 82,1 % |
| 6 | 0,247 | 0,236 | 0,235 | 73,1 % | 82,2 % |
| 7 | 0,249 | 0,238 | 0,238 | 73,8 % | 81,8 % |
| 8 | 0,252 | 0,240 | 0,239 | 72,9 % | 82,2 % |
| 9 | 0,253 | 0,240 | 0,240 | 74,0 % | 81,9 % |
| 10 | 0,253 | 0,242 | 0,241 | 73,1 % | 82,2 % |
| 11 | 0,255 | 0,243 | 0,242 | 74,0 % | 81,7 % |
| 12 | 0,256 | 0,244 | 0,244 | 72,9 % | 82,0 % |
| 13 | 0,258 | 0,245 | 0,245 | 73,9 % | 81,7 % |
| 14 | 0,258 | 0,247 | 0,246 | 73,2 % | 82,1 % |

- **Cuantiles: pasa el umbral con CQR.** Tiene menos pinball que la referencia los 14 días, con y sin calibrar. Sin CQR, el intervalo del 80 % cubre el 73,8 %, por debajo de la banda del 75 al 85 %; con CQR cubre el 82,0 %.
- **Frente a LightGBM, los dos con CQR, tiene menos pinball los 14 días.** La diferencia es de 0,010 el día 1 y de 0,001 a 0,003 desde el día 4. Sus intervalos son algo más estrechos (2,41 frente a 2,49 en el del 80 %), con un Winkler algo menor (3,87 frente a 3,91).
- **Sin calibrar falla sobre todo por abajo:** el 15,7 % de las horas queda por debajo del cuantil 0,1 y el 10,5 % por encima del 0,9. Con CQR, el 8,5 % y el 9,5 %.
- **Por segmento,** con CQR, el intervalo del 80 % cubre entre el 80,3 y el 83,5 %, salvo con la casa vacía (77,5 %).

**El pronóstico puntual (la media) no pasa el umbral de la sección 1.3.** Cumple las tres condiciones solo el día 1:

| Día | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MASE | 0,748 | 0,781 | 0,792 | 0,807 | 0,810 | 0,819 | 0,824 | 0,841 | 0,847 | 0,855 | 0,855 | 0,860 | 0,861 | 0,866 |
| MASE de la media de 7 días | 0,814 | 0,824 | 0,836 | 0,844 | 0,855 | 0,863 | 0,872 | 0,876 | 0,881 | 0,884 | 0,888 | 0,893 | 0,897 | 0,902 |
| Energía diaria | 15,5 % | 17,5 % | 18,3 % | 19,2 % | 19,6 % | 20,1 % | 20,3 % | 20,9 % | 21,0 % | 21,3 % | 21,3 % | 21,8 % | 22,0 % | 22,2 % |
| Energía diaria de la media de 7 días | 18,4 % | 19,2 % | 19,8 % | 20,2 % | 20,6 % | 21,0 % | 21,2 % | 21,6 % | 21,8 % | 22,1 % | 22,3 % | 22,6 % | 22,7 % | 22,8 % |
| Sesgo, mediana de los hogares | +1,5 % | +2,9 % | +2,7 % | +3,5 % | +3,0 % | +3,5 % | +2,9 % | +3,6 % | +3,4 % | +3,9 % | +3,6 % | +4,0 % | +3,9 % | +4,2 % |

- **Falla solo por el sesgo.** El MASE y el error de la energía diaria mejoran la media de 7 días los 14 días, pero sobrestima más de un 2 % desde el día 2. En el piloto, las cuatro configuraciones llegaron a sobrestimar entre un 5,4 y un 7,2 %, también sin covariables. No se ha corregido.
- **Frente a LightGBM,** tiene menos MASE hasta el día 7 y menos error de la energía diaria los días 1 y 2. Después es peor. LightGBM sigue siendo el mejor pronóstico puntual, porque pasa las tres condiciones.
- **Los días de calor** tiene menos MASE que la media de 7 días (0,78 frente a 0,82), pero subestima un 11,5 %. Donde más sobrestima, aparte de las casas vacías, es en los festivos (+7,9 %) y en primavera (+7,0 %).
- **La mediana no sirve como pronóstico puntual:** tiene menos MASE (0,69 el día 1 y 0,78 el 14), pero subestima entre un 13 y un 15 %.

**Piloto.** Con 45 orígenes y 100 hogares, para elegir la configuración:

| Covariables | Historia | Pinball media | Cobertura del 80 % | Sesgo, mínimo y máximo de los 14 días |
|---|---|---|---|---|
| **Calendario y temperatura** | **2048 h** | **0,241** | 74,2 % | +1,1 % y +5,4 % |
| Calendario y temperatura | 8192 h | 0,243 | 73,6 % | +1,7 % y +5,8 % |
| Ninguna | 2048 h | 0,243 | 74,4 % | −0,2 % y +6,2 % |
| Calendario | 2048 h | 0,243 | 75,6 % | −0,1 % y +7,2 % |
| Referencias (media de 7 días y cuantiles de 28 días) | | 0,253 | 71,0 % | −1,5 % y +1,5 % |

Las tablas están en `data/results/chronos2_validacion_*.parquet` y `chronos2_cqr_validacion_*.parquet`, y los cuantiles, en `cuantiles_chronos2_validacion.npz` y `cuantiles_chronos2_cqr_validacion.npz`.

### 1.7 Test (2012-2013)

El test se ejecuta una sola vez por modelo, con la configuración ya fijada en validación ([decisiones.md](decisiones.md), sección 2). Nada de esta sección sirve para cambiar un modelo. El periodo de ajuste son dos años, de julio de 2010 a junio de 2012, y hay 352 orígenes, de julio de 2012 a junio de 2013. Las referencias y LightGBM (etiqueta `lightgbm-v1` de git) se ejecutaron el 13 de diciembre de 2026. El análisis está en [resultados_test.ipynb](../../notebooks/models/resultados_test.ipynb).

**LightGBM cumple las tres condiciones del umbral los 14 días**, como en validación. Su ventaja en MASE sobre la media de 7 días es algo mayor: de 0,037 el día 1 a 0,060 el día 14, frente a 0,033 y 0,047.

**Error**

| Modelo | MASE día 1 | MASE día 2 | MASE día 7 | MASE día 14 | Energía día 1 | Energía día 2 | Energía día 7 | Energía día 14 |
|---|---|---|---|---|---|---|---|---|
| **Media de 7 días** | **0,81** | **0,82** | **0,85** | **0,88** | **18,6 %** | **19,5 %** | **21,5 %** | **23,3 %** |
| Mediana de 7 días | 0,76 | 0,77 | 0,81 | 0,83 | 20,0 % | 20,8 % | 22,3 % | 24,1 % |
| Persistencia de 24 h | 0,94 | 1,00 | 0,98 | 1,01 | 20,0 % | 22,7 % | 24,4 % | 25,9 % |
| Persistencia de 168 h | 0,98 | 0,98 | 0,98 | 1,01 | 24,4 % | 24,3 % | 24,4 % | 25,9 % |
| Climatología | 0,97 | 0,97 | 0,97 | 0,97 | 25,6 % | 25,6 % | 25,6 % | 25,7 % |
| LightGBM | 0,77 | 0,79 | 0,81 | 0,82 | 16,7 % | 17,6 % | 19,0 % | 20,0 % |

**Sesgo**

| Modelo | Día 1 | Día 14 | Día 1, total | Día 14, total | De 06:00 a 18:00, total | De 18:00 a 06:00, total |
|---|---|---|---|---|---|---|
| **Media de 7 días** | **+0,1 %** | **+0,1 %** | **+0,1 %** | **0,0 %** | **+0,2 %** | **+0,2 %** |
| Mediana de 7 días | −12,6 % | −12,6 % | −12,7 % | −12,7 % | −16,4 % | −9,3 % |
| Persistencia de 24 h | 0,0 % | 0,0 % | 0,0 % | −0,1 % | 0,0 % | 0,0 % |
| Persistencia de 168 h | +0,3 % | 0,0 % | +0,4 % | −0,1 % | +0,2 % | +0,2 % |
| Climatología | +6,7 % | +6,9 % | +6,4 % | +6,3 % | +6,6 % | +6,3 % |
| LightGBM | +0,3 % | +0,2 % | +0,6 % | +0,6 % | +0,9 % | +0,3 % |

**LightGBM frente al umbral, día a día**

| Día | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MASE | 0,772 | 0,786 | 0,796 | 0,803 | 0,803 | 0,804 | 0,807 | 0,812 | 0,815 | 0,819 | 0,819 | 0,820 | 0,820 | 0,823 |
| MASE de la media de 7 días | 0,809 | 0,823 | 0,834 | 0,842 | 0,846 | 0,852 | 0,854 | 0,856 | 0,863 | 0,866 | 0,870 | 0,872 | 0,877 | 0,883 |
| Energía diaria | 16,7 % | 17,6 % | 18,1 % | 18,4 % | 18,7 % | 18,9 % | 19,0 % | 19,1 % | 19,5 % | 19,5 % | 19,7 % | 19,8 % | 19,9 % | 20,0 % |
| Energía diaria de la media de 7 días | 18,6 % | 19,5 % | 20,0 % | 20,5 % | 21,0 % | 21,3 % | 21,5 % | 21,6 % | 21,7 % | 21,9 % | 22,1 % | 22,4 % | 22,9 % | 23,3 % |
| Sesgo, mediana de los hogares | +0,31 % | +0,47 % | +0,45 % | +0,51 % | +0,47 % | +0,29 % | +0,21 % | +0,45 % | +0,21 % | +0,30 % | +0,19 % | +0,17 % | +0,12 % | +0,24 % |
| Sesgo total | +0,60 % | +0,60 % | +0,55 % | +0,64 % | +0,62 % | +0,47 % | +0,48 % | +0,60 % | +0,51 % | +0,57 % | +0,56 % | +0,53 % | +0,52 % | +0,60 % |

**MASE por segmento.** Las demás referencias están en `data/results/referencias_test_por_segmento.parquet`.

| Modelo | Laborable | Sábado | Domingo | Festivo | Verano | Otoño | Invierno | Primavera | Navidad | Calor | Casa vacía |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Media de 7 días** | **0,83** | **0,94** | **0,92** | **0,83** | **0,80** | **0,75** | **1,10** | **0,76** | **0,80** | **0,88** | **0,85** |
| LightGBM | 0,78 | 0,92 | 0,89 | 0,81 | 0,75 | 0,72 | 1,06 | 0,72 | 0,80 | 0,89 | 0,92 |

**Sesgo total por segmento (%)**

| Modelo | Laborable | Sábado | Domingo | Festivo | Verano | Otoño | Invierno | Primavera | Navidad | Calor | Casa vacía |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Media de 7 días** | **+2,2** | **−4,5** | **−4,4** | **−1,7** | **+0,4** | **−2,3** | **+0,6** | **+1,9** | **−3,9** | **−13,3** | **+81,7** |
| LightGBM | +0,7 | +0,3 | +0,3 | +0,1 | +3,3 | −3,2 | −0,5 | +2,8 | +3,5 | +4,8 | +108,7 |

LightGBM solo pierde en MASE los días de calor y en las casas vacías, que en test aparecen en 70 hogares. De noche, de 18:00 a 06:00, gana (0,777 frente a 0,810).

**La ola de calor de enero de 2013.** Solo dos días superan la máxima del periodo de ajuste (40,6 °C): el 8 de enero, con 41,2 °C, y el 18 de enero, con 44,8 °C.

| Máxima del día | MASE, LightGBM | MASE, media de 7 días | Energía diaria, LightGBM | Energía diaria, media de 7 días | Sesgo total, LightGBM | Sesgo total, media de 7 días |
|---|---|---|---|---|---|---|
| Menos de 30 °C | 0,794 | 0,837 | 18,3 % | 20,7 % | +0,1 % | +1,8 % |
| De 30 a 35 °C | 0,807 | 0,805 | 19,9 % | 20,5 % | +5,3 % | −7,2 % |
| De 35 a 40,6 °C | 1,045 | 0,999 | 24,9 % | 27,8 % | −3,0 % | −27,5 % |
| Más de 40,6 °C | 1,670 | 1,685 | 43,0 % | 60,0 % | +11,8 % | −42,7 % |

- **Se esperaba que LightGBM se quedara corto esos dos días, y sobrestima.** El modelo no distingue el calor por encima de 40,6 °C: con la temperatura recortada a ese valor, el pronóstico casi no cambia. El exceso viene de la respuesta que aprendió entre 38 y 40,6 °C, con solo dos días del ajuste.
- **El exceso está sobre todo por la mañana.** De 08:00 a 13:00 sobrestima un 35 % y un 33 %, porque la temperatura sube antes que el consumo. De 13:00 a 19:00, las horas de más calor, sobrestima un 6 % y un 7 %.
- **Queda como limitación conocida.** Son dos días de un mismo verano, y el test no se usa para elegir. Para la batería es el lado prudente: promete menos autonomía de la que hubo.

**Cuantiles: la referencia.** Se comporta como en validación: cubre menos de lo nominal en los tres intervalos. Ningún modelo cuantílico se ha ejecutado todavía en test.

| Intervalo | Cobertura | Cobertura, mediana de los hogares | Anchura | Winkler |
|---|---|---|---|---|
| 90 % | 80,5 % | 81,1 % | 2,82 | 5,33 |
| **80 %** | **71,2 %** | 71,9 % | 2,13 | 4,02 |
| 50 % | 44,0 % | 44,4 % | 1,06 | 2,59 |

| Día | Pinball media | Cobertura del 80 % |
|---|---|---|
| 1 | 0,230 | 73,2 % |
| 2 | 0,234 | 72,8 % |
| 3 | 0,237 | 72,4 % |
| 4 | 0,239 | 72,1 % |
| 5 | 0,241 | 71,8 % |
| 6 | 0,242 | 71,5 % |
| 7 | 0,245 | 71,2 % |
| 8 | 0,246 | 70,9 % |
| 9 | 0,250 | 70,7 % |
| 10 | 0,251 | 70,5 % |
| 11 | 0,252 | 70,2 % |
| 12 | 0,252 | 70,0 % |
| 13 | 0,255 | 69,8 % |
| 14 | 0,257 | 69,6 % |

## 2. Semanas y meses

Energía de bloques de 7 días (semana) y de 28 días (mes), según los días de antelación entre el origen y el inicio del bloque ([decisiones.md](decisiones.md), sección 8). En negrita, la mejor referencia de cada antelación, que es el umbral.

**Error (% de la energía media de un bloque del hogar, mediana de los hogares)**

| Bloque y modelo | 0 | 7 | 14 | 28 | 56 | 91 | 182 | 273 |
|---|---|---|---|---|---|---|---|---|
| Semana: reciente | **13,5** | **16,4** | **17,9** | **20,7** | 25,0 | 28,0 | 30,6 | 31,8 |
| Semana: año anterior | 23,1 | 23,1 | 23,1 | 23,1 | **23,1** | **23,1** | **23,1** | **23,1** |
| Semana: modelo | 14,1 | 14,8 | 15,4 | 16,1 | 16,8 | 17,9 | 19,5 | 19,6 |
| Mes: reciente | **13,7** | **15,8** | **17,5** | 19,6 | 23,0 | 25,8 | 28,5 | 28,5 |
| Mes: año anterior | 17,8 | 17,8 | 17,8 | **17,8** | **17,8** | **17,8** | **17,8** | **17,8** |
| Mes: modelo | 11,6 | 12,1 | 12,7 | 12,8 | 14,1 | 14,7 | 15,9 | 15,4 |

**Sesgo (%, todos los bloques juntos)**

| Bloque y modelo | 0 | 7 | 14 | 28 | 56 | 91 | 182 | 273 |
|---|---|---|---|---|---|---|---|---|
| Semana: reciente | −0,2 | −0,1 | −0,1 | +0,1 | +1,0 | +1,5 | +4,9 | +5,1 |
| Semana: año anterior | +6,0 | +6,0 | +6,0 | +6,0 | +6,0 | +6,0 | +6,0 | +6,0 |
| Semana: modelo | +2,2 | +2,5 | +2,8 | +3,3 | +4,2 | +4,8 | +5,7 | +5,7 |
| Mes: reciente | +0,2 | +0,5 | +0,9 | +2,1 | +4,0 | +4,5 | +8,2 | +7,9 |
| Mes: año anterior | +6,5 | +6,5 | +6,5 | +6,5 | +6,5 | +6,5 | +6,5 | +6,5 |
| Mes: modelo | +2,9 | +3,3 | +3,7 | +4,2 | +4,8 | +5,4 | +6,3 | +6,0 |

**El modelo de semanas y meses** ([semanas_meses.md](semanas_meses.md)) combina el consumo de los últimos 42 días y el de las mismas fechas del año anterior, corregidos por la época con el clima normal de 1981 a 2010 ([energy_model.py](../../src/models/energy_model.py)). Se ejecuta con `python -m src.models.energy_model`.

- **Baja el umbral en 15 de los 16 casos:** entre 1,8 y 5,0 puntos en el mes y entre 1,6 y 6,3 en la semana a partir de 7 días de antelación.
- **No lo baja en la semana que empieza hoy** (14,1 % frente a 13,5 %). Esa semana y la siguiente le corresponden a LightGBM horario, que sumado tiene un error del 12,0 y del 13,9 %, aunque con clima perfecto.
- **Sobrestima entre un 2 y un 6 %.** A los plazos largos es el mismo sesgo del año anterior, porque en 2011-2012 se consumió menos que en 2010-2011. No se corrige a mano ([decisiones.md](decisiones.md), sección 8).
- **La salida del invierno es lo que peor acierta:** con 28 días de antelación sobrestima entre un 8 y un 14 % en agosto y septiembre.

**Cuantiles.** Pinball media de los siete cuantiles, en unidades de la energía media de un bloque del hogar (mediana de los hogares). La referencia es la que fija el umbral en cada antelación, con intervalos construidos igual.

| Bloque y modelo | 0 | 7 | 14 | 28 | 56 | 91 | 182 | 273 |
|---|---|---|---|---|---|---|---|---|
| Semana: referencia | 0,042 | 0,051 | 0,057 | 0,066 | 0,068 | 0,068 | 0,068 | 0,068 |
| Semana: modelo | 0,042 | 0,044 | 0,045 | 0,047 | 0,049 | 0,051 | 0,054 | 0,053 |
| Mes: referencia | 0,043 | 0,050 | 0,055 | 0,049 | 0,049 | 0,049 | 0,049 | 0,049 |
| Mes: modelo | 0,034 | 0,035 | 0,035 | 0,037 | 0,038 | 0,040 | 0,042 | 0,042 |

| Bloque y modelo | Cobertura del 80 % | Cobertura, mediana de los hogares | Anchura | Winkler |
|---|---|---|---|---|
| Semana: referencia | 80,0 % | 82,0 % | 0,68 | 1,01 |
| Semana: modelo | 80,0 % | 83,2 % | 0,56 | 0,77 |
| Mes: referencia | 80,0 % | 82,7 % | 0,58 | 0,82 |
| Mes: modelo | 79,9 % | 83,0 % | 0,46 | 0,60 |

El modelo cumple las dos condiciones de los cuantiles: menos pinball en todas las antelaciones, aunque en la semana con antelación 0 casi empatan (0,0417 frente a 0,0419), y cobertura dentro de la banda. La cobertura es optimista, porque el error con el que se construyen los intervalos sale de las mismas fechas que se evalúan.

### 2.1 Test (2012-2013)

Las referencias y el modelo de semanas y meses en el año de test. El modelo (etiqueta `months-weeks-v1` de git) se ejecutó el 20 de diciembre de 2026, una sola vez, y nada de esta sección sirve para cambiarlo. En negrita, la mejor referencia de cada antelación en ese año.

**Error (% de la energía media de un bloque del hogar, mediana de los hogares)**

| Bloque y modelo | 0 | 7 | 14 | 28 | 56 | 91 | 182 | 273 |
|---|---|---|---|---|---|---|---|---|
| Semana: reciente | **13,3** | **15,9** | **17,9** | **21,8** | 27,6 | 31,5 | 29,9 | 30,5 |
| Semana: año anterior | 21,9 | 21,9 | 21,9 | 21,9 | **21,9** | **21,9** | **21,9** | **21,9** |
| Semana: modelo | 13,5 | 14,5 | 15,2 | 16,2 | 17,7 | 17,7 | 18,0 | 18,3 |
| Mes: reciente | **13,9** | **16,1** | 18,0 | 21,2 | 26,3 | 30,0 | 27,1 | 26,9 |
| Mes: año anterior | 16,3 | 16,3 | **16,3** | **16,3** | **16,3** | **16,3** | **16,3** | **16,3** |
| Mes: modelo | 11,4 | 12,0 | 12,4 | 13,4 | 14,3 | 14,6 | 15,1 | 15,1 |

**Sesgo (%, todos los bloques juntos)**

| Bloque y modelo | 0 | 7 | 14 | 28 | 56 | 91 | 182 | 273 |
|---|---|---|---|---|---|---|---|---|
| Semana: reciente | −0,1 | +0,2 | +0,5 | +1,3 | +2,2 | +2,4 | +1,7 | +2,9 |
| Semana: año anterior | +3,1 | +3,1 | +3,1 | +3,1 | +3,1 | +3,1 | +3,1 | +3,1 |
| Semana: modelo | +0,6 | +1,0 | +1,3 | +1,9 | +2,8 | +3,9 | +5,3 | +6,1 |
| Mes: reciente | +0,8 | +1,3 | +1,8 | +3,4 | +5,1 | +5,4 | +4,2 | +5,4 |
| Mes: año anterior | +2,8 | +2,8 | +2,8 | +2,8 | +2,8 | +2,8 | +2,8 | +2,8 |
| Mes: modelo | +1,1 | +1,5 | +1,9 | +2,4 | +3,2 | +4,2 | +5,6 | +6,4 |

**Las referencias:**

- **En la semana no cambia cuál es la mejor**, aunque a 28 días de antelación casi empatan (21,8 % el consumo reciente y 21,9 % el año anterior).
- **En el mes, el año anterior ya es mejor a 14 días**, cuando en validación lo era a partir de 28.
- **El año anterior sobrestima menos que en validación:** +3,1 % en la semana y +2,8 % en el mes, frente a +6,0 % y +6,5 %.

**El modelo baja el umbral en 15 de los 16 casos, como en validación:**

- **Frente a la mejor referencia de test,** gana entre 1,2 y 4,1 puntos en el mes y entre 1,4 y 5,6 en la semana a partir de 7 días de antelación. Es más exigente que el umbral de validación, que en el mes a 14 días es el consumo reciente (18,0 % en test).
- **La semana que empieza hoy sigue sin bajarlo,** aunque por menos que en validación: 13,5 % frente a 13,3 %. Esa semana le corresponde a LightGBM horario.
- **Sobrestima más cuanto mayor es la antelación:** de +0,6 % a +6,4 %. A partir de 91 días sobrestima más que el año anterior (+3,1 % y +2,8 %).
- **Parte de ese sesgo viene de promediar dos años anteriores.** El consumo bajó los dos años: 19,1 kWh diarios por hogar en 2010-2011, 18,0 en 2011-2012 y 17,5 en 2012-2013. En test el modelo promedia los dos años anteriores ([decisiones.md](decisiones.md), sección 8), y el más antiguo consumía más. Se hizo un diagnóstico con solo el año anterior, que no cambia el modelo y cuyo código no está en el repositorio. En él, el sesgo a 273 días baja a +4,4 % en el mes y a +4,1 % en la semana, y el error, a 14,4 % y 17,7 %. La regla se fijó antes del test y no se podía comprobar en validación, así que queda como limitación conocida. Para la batería es el lado prudente.

**Cuantiles.** Pinball media de los siete cuantiles, en unidades de la energía media de un bloque del hogar (mediana de los hogares). La referencia es la que fija el umbral de validación en cada antelación, con intervalos construidos igual. Los dos construyen sus intervalos con el error relativo del año de validación, así que aquí la cobertura no es optimista: no comparte fechas con lo que se evalúa.

| Bloque y modelo | 0 | 7 | 14 | 28 | 56 | 91 | 182 | 273 |
|---|---|---|---|---|---|---|---|---|
| Semana: referencia | 0,042 | 0,050 | 0,056 | 0,068 | 0,066 | 0,066 | 0,066 | 0,066 |
| Semana: modelo | 0,041 | 0,043 | 0,045 | 0,048 | 0,050 | 0,052 | 0,051 | 0,051 |
| Mes: referencia | 0,044 | 0,051 | 0,056 | 0,047 | 0,047 | 0,047 | 0,047 | 0,047 |
| Mes: modelo | 0,033 | 0,034 | 0,035 | 0,037 | 0,040 | 0,040 | 0,040 | 0,040 |

| Bloque y modelo | Cobertura del 80 % | Cobertura, mediana de los hogares | Anchura | Winkler |
|---|---|---|---|---|
| Semana: referencia | 79,9 % | 81,3 % | 0,67 | 0,99 |
| Semana: modelo | 80,2 % | 83,2 % | 0,55 | 0,77 |
| Mes: referencia | 80,1 % | 83,2 % | 0,57 | 0,80 |
| Mes: modelo | 79,2 % | 82,5 % | 0,45 | 0,60 |

El modelo cumple las dos condiciones de los cuantiles en test. Tiene menos pinball en todas las antelaciones, también en la semana con antelación 0 (0,041 frente a 0,042), y su intervalo del 80 % cubre el 80,2 % de las semanas y el 79,2 % de los meses. Además es más estrecho que el de la referencia: 0,55 frente a 0,67 en la semana y 0,45 frente a 0,57 en el mes.

## 3. Cómo añadir un modelo

1. Evaluarlo en el pliegue de validación, como explica el [README](../../README.md#cómo-se-evalúan-los-modelos).
2. Añadir una fila a cada tabla con los valores de estas columnas:

| Tabla | De dónde sale |
|---|---|
| 1.1, MASE | `por_dia`, columna `mase_mediana` |
| 1.1, energía diaria | `energia_diaria`, columna `error_energia_mediana` |
| 1.2, días 1 y 14 | `por_dia`, columnas `sesgo_mediana` y `sesgo_total` |
| 1.2, franjas | `noche`, columna `sesgo_total` |
| 1.4, MASE y sesgo | `por_segmento`, columnas `mase_mediana` y `sesgo_total` |
| 2, error y sesgo | `evaluate_blocks` de `src/models/energy_baselines.py`, con el modelo en `models`: `error_mediana` y `sesgo_total` |

   Un modelo cuantílico añade además su fila en la sección 1.6, con las tablas de `evaluate_quantile_forecast` (`src/evaluation/quantile_metrics.py`). Su pronóstico puntual, la media, va en las tablas de arriba como cualquier otro modelo.

| Tabla | De dónde sale |
|---|---|
| 1.6, intervalos | `intervalos`, columnas `cobertura_total`, `cobertura_mediana`, `anchura_mediana` y `winkler_mediana` |
| 1.6, día a día | `cuantiles_por_dia`, fila `media`, columna `pinball_mediana`, e `intervalos_por_dia`, intervalo `80%`, columna `cobertura_total` |

3. Actualizar la tabla de estado con el enlace a su cuaderno. La comparación con el umbral en los 14 días (1.3, y 1.6 si es cuantílico) va en el cuaderno.
4. Cuando su configuración esté fijada y se ejecute en test, añadir sus filas a las tablas de la sección 1.7, o de la 2.1 si es de semanas y meses. Salen de las mismas columnas, en las tablas `*_test_*`.

Las tablas completas de las referencias y los umbrales se generan con `python -m src.models.baselines` y se guardan en `data/results/`, que no se sube a git.
