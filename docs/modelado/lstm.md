# LSTM para el consumo horario

Equipo 3 · Diciembre de 2026

Este documento explica cómo es el LSTM, por qué se hizo así y cómo se ejecuta. El código está en `src/models/lstm_model.py`, las pruebas en `tests/test_lstm_model.py` y el análisis en [modelo_lstm.ipynb](../../notebooks/models/modelo_lstm.ipynb). Las reglas de evaluación (origen, horizonte, pliegues, métricas y umbral) son las de [decisiones.md](decisiones.md) y no cambian.

## 1. El modelo

Son dos redes LSTM, una detrás de otra:

1. **El codificador** lee, hora a hora, los 7 días (168 horas) que terminan en el origen *t0*. Su estado final es un resumen de esa semana.
2. **El decodificador** parte de ese estado y recorre las 337 horas del horizonte. En cada una recibe lo que se conoce de antemano y da el consumo esperado.

La salida es la **corrección sobre la media de 7 días**, que es el umbral del proyecto:

```
pronóstico = (media de 7 días / escala + corrección de la red) × escala
```

La escala es el consumo medio del hogar en los 28 días anteriores al origen, como en LightGBM.

| Entrada | Codificador (pasado) | Decodificador (futuro) |
|---|---|---|
| Hora local y estándar (seno y coseno), día de la semana, festivo y Navidad | Sí | Sí |
| Temperatura de la hora, media y máxima del día, grados bajo 17 °C y sobre 23 °C | Sí | Sí |
| Consumo y `CL` de cada hora, divididos por la escala | Sí | No: no se conocen |
| Misma hora: media de 7 días, último día, última semana y media de 7 días del `CL` | No | Sí, calculadas antes del origen |
| Diferencia entre la temperatura media del día y la de los 7 días anteriores al origen, y el paso *h* | No | Sí |
| Hogar (vector aprendido), logaritmo de la escala y respuesta al calor y al frío | Sí | Sí |

El clima futuro es ERA5, un pronóstico perfecto, como en los demás modelos (G9). La marca de casa vacía nunca entra.

## 2. Por qué así

- **Los 14 días de una pasada.** El decodificador no recibe sus propios pronósticos. Si los recibiera, un error del primer día se arrastraría a los 13 siguientes.
- **Corregir la media de 7 días.** La última capa empieza en cero, así que antes de entrenar el modelo es exactamente la media de 7 días (`test_untrained_model_is_the_seven_day_mean`). La red dedica su capacidad a lo que esa media no ve: el día de la semana, los festivos y el cambio de temperatura.
- **Pérdida L2.** El pronóstico tiene que ser la media, porque la batería suma energía. Con L1 se predice la mediana, que subestima el consumo ([decisiones.md](decisiones.md), pregunta 3).
- **Pesos.** Cada ventana pesa según su escala relativa a la del hogar, igual que en LightGBM. Sin pesos, la vuelta de una casa vacía domina la pérdida y sesga el pronóstico hacia arriba.
- **Un solo modelo para los 300 hogares.** Un año de un solo hogar es poco para una red. El vector del hogar recoge lo que tiene de particular. Un hogar que no esté en el entrenamiento no tiene vector: es una limitación del modelo.
- **Pronóstico puntual.** Da la media y no cuantiles. Los intervalos del proyecto salen de LightGBM, el TFT y Chronos-2.

## 3. Entrenamiento

- **Ventanas.** Una por hogar y origen del periodo de ajuste cuyo horizonte cabe entero en él: 96.900 en validación.
- **Número de épocas.** Se elige con parada temprana sobre los orígenes de los últimos 42 días, los mismos que usa LightGBM. Las ventanas de entrenamiento terminan antes del primero de esos orígenes.
- **Reentrenamiento.** Después se entrena desde cero con todo el periodo ese número de épocas, como pide [decisiones.md](decisiones.md) (sección 2). Si no, el modelo no vería la entrada del invierno.
- **Sesiones cortadas.** Al acabar cada época se guarda el estado. El mismo comando sigue por la última época guardada, y en la misma máquina el resultado es el mismo que sin el corte. En una GPU puede haber diferencias mínimas de redondeo.

La configuración es la de `Config`: 64 unidades en cada LSTM, vector del hogar de 8, dropout de 0,1, lotes de 256 ventanas, AdamW con tasa de aprendizaje de 0,001 que baja un 15 % por época, y hasta 12 épocas con paciencia de 4. Es la primera configuración que se entrenó con el año completo y ya pasaba el umbral en validación, así que no se hizo una búsqueda de hiperparámetros.

## 4. Cómo se ejecuta

En un ordenador con los datos preparados, sin necesidad de GPU:

```
python -m pytest tests/test_lstm_model.py
python -m src.models.lstm_model --dry-run     # comprueba los datos, sin entrenar
python -m src.models.lstm_model               # entrena y evalúa en validación
```

En Google Colab, abrir [modelo_lstm.ipynb](../../notebooks/models/modelo_lstm.ipynb) y ejecutar todas las celdas: descarga los datos, entrena y evalúa.

Los campos de `Config` son opciones (`--hidden-size 128`, `--learning-rate 0.0005`...). Para probar una variante sin pisar los resultados, `--nombre lstm_prueba`. El test se ejecuta una sola vez, con la configuración ya fijada: `--fold test --confirmo-test`.

Guarda en `data/results/` (o en la carpeta de `--salida`):

| Archivo | Contenido |
|---|---|
| `lstm_<pliegue>_*.parquet` | Las tablas de métricas y el historial del entrenamiento |
| `lstm_<pliegue>_pronostico.npz` | Los pronósticos en kWh, para la simulación de la batería (`load_forecast` de `lightgbm_model.py`) |
| `lstm_<pliegue>.pt` | El modelo entrenado (`load_model`) |

## 5. Qué comprueban las pruebas

- **Sin fugas.** Cambiar el consumo posterior al origen no cambia el pronóstico, y cambiar el del año evaluado no cambia el modelo entrenado.
- **Alineación.** Las horas, los retardos y los valores reales coinciden con el `ForecastGrid` y con `baselines.py`, también en los cambios de horario.
- **Datos incompletos.** Las ventanas con horas sin dato se descartan y las horas con `CL` estimado no cuentan en la pérdida.
- **Reanudación.** Un entrenamiento cortado y reanudado da el mismo modelo que uno seguido.
- **Aprendizaje.** Con un patrón de fin de semana que la media de 7 días no ve, el modelo entrenado reduce el error a menos de la mitad.

## 6. Resultados

En validación pasa el umbral los 14 días: MASE de 0,798 el día 1 a 0,868 el día 14 (media de 7 días: 0,814 y 0,902), error de la energía diaria del 16,8 al 20,5 % y sesgo mediano entre +0,3 % y +0,9 %. No supera a LightGBM. Las tablas están en [resultados.md](resultados.md) (sección 1.8) y el análisis, en [modelo_lstm.ipynb](../../notebooks/models/modelo_lstm.ipynb). El test está pendiente.

**Cómo se obtuvieron.** Con `python -m src.models.lstm_model` en CPU (4 núcleos), sin GPU ni Colab. Tardó unos 31 minutos: 12 épocas de parada temprana, de las que la mejor fue la 10, y 10 de reentrenamiento. El cuaderno está preparado para Colab, pero aún no se ha ejecutado allí.

**Limitaciones**

- De noche es algo peor que la media de 7 días (MASE de 0,799 frente a 0,788). Pierde de 23:00 a 05:00.
- Con la casa vacía sobrestima más que la media de 7 días.
- Solo se ha entrenado una configuración con una semilla. No se sabe cuánto cambian las cifras de un entrenamiento a otro.
- Un hogar nuevo no tiene vector aprendido.
