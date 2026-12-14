# Formato de los residuos de LightGBM para el Monte Carlo

Equipo 3 · Diciembre de 2026

**Estado: propuesta.** Falta que la confirme Adriana, que los usa en el Monte Carlo. Si conviene otro formato, se cambia sin reentrenar nada.

El Monte Carlo construye cada futuro de consumo como **pronóstico + residuo** ([estado del arte](../../estado_del_arte.md), sección 5.5). El residuo es lo que se equivocó LightGBM en una hora pasada: **consumo real − pronóstico**. Si es positivo, el hogar consumió más de lo previsto.

## El archivo

`data/results/residuos_lightgbm_validacion.npz`. Lo genera `python -m src.models.lightgbm_quantiles`. Como todo `data/results/`, no se sube a git: hay que generarlo o pedirlo.

| Array | Forma | Contenido |
|---|---|---|
| `residuos` | (300, 42, 337) | Real − pronóstico, en kWh, por hogar, origen y paso. `float32`. NaN donde no hay residuo |
| `escala` | (300, 42) | Consumo medio del hogar en los 28 días anteriores al origen, en kWh por hora |
| `customers` | (300,) | Número de hogar de cada fila |
| `origins` | (42,) | Instante en que empieza cada pronóstico, las 00:00 de Sídney, en UTC |
| `target_utc` | (42, 337) | Final de cada hora pronosticada, en UTC |
| `day` | (42, 337) | Día de horizonte, de 1 a 14. 0 fuera del horizonte |

La columna `j` es el paso `j + 1`: la columna 0 es la hora de 00:00 a 01:00 del primer día. Las filas y las columnas siguen el mismo orden que el pronóstico, `lightgbm_validacion_pronostico.npz`.

**De dónde salen.** Son de los 42 orígenes del 7 de mayo al 17 de junio de 2011, pronosticados por el modelo puntual entrenado solo con datos anteriores al 7 de mayo. El modelo no vio esas horas al entrenar, y ninguna es del año que se evalúa (2011-2012).

## Cómo usarlos

```python
import numpy as np
from src.evaluation.panel import load_panel
from src.evaluation.splits import VALIDATION, forecast_grid
from src.models.lightgbm_quantiles import origin_scale

res = np.load("data/results/residuos_lightgbm_validacion.npz")
forecast = np.load("data/results/lightgbm_validacion_pronostico.npz")["forecast"]  # (300, 353, 337)

relativos = res["residuos"] / res["escala"][:, :, None]
relativos = relativos - np.nanmean(relativos, axis=(0, 1))  # imprescindible, ver abajo (avisa por el paso 337, sin residuos)
escala = origin_scale(load_panel(), forecast_grid(VALIDATION))  # (300, 353)

# Un futuro posible del hogar i desde el origen o:
rng = np.random.default_rng(0)
i, o = 0, 100
j = rng.integers(relativos.shape[1])  # uno de los 42 orígenes, al azar
consumo = np.maximum(forecast[i, o] + relativos[i, j] * escala[i, o], 0)
```

- **Restar antes la media de cada paso.** Los residuos no están centrados en 0: su media va de +0,07 kWh por hora el día 1 a +0,13 el día 14. El modelo que los genera no ha visto la entrada del invierno y se queda corto un 11,5 % en esas semanas. El pronóstico del año evaluado sale del modelo reentrenado, que no tiene ese sesgo. Sumados tal cual, los residuos inflan el consumo simulado un 14 %, y saldrían más cortes de los reales. Restando la media de cada paso, la desviación es del 0,2 %.
- **Tomar tramos seguidos, no horas sueltas.** El ejemplo toma los 14 días de un mismo origen. También valen bloques de 24 horas, siempre de la misma hora del día y, a ser posible, del mismo día de horizonte. Con horas sueltas los errores se compensarían dentro de cada noche y saldrían menos cortes de los reales.
- **Usar el residuo relativo.** Los residuos son de mayo y junio. Dividirlos por `escala` y multiplicarlos por la del origen simulado los adapta al nivel de consumo de cada época.
- **No bajar de 0.** Pronóstico + residuo puede salir negativo, y el consumo no puede serlo.

## Qué hay que tener en cuenta

- **El paso 337 siempre es NaN en los residuos.** Solo existe en los horizontes en que termina el horario de verano, y entre mayo y junio no hay ninguno. Para simular esos horizontes hay que rellenarlo, por ejemplo con el residuo del paso 313, 24 horas antes.
- **Son pocos casos independientes.** Los 42 orígenes son días seguidos y cada uno cubre 14 días, así que comparten casi todas sus horas: en total son 55 días distintos.
- **Solo cubren el final del otoño y el principio del invierno.** No incluyen días de calor, y la escala solo corrige el nivel de consumo. Los días de calor extremo pueden quedar con menos variación de la real.
- **Los futuros salen algo menos variados de lo debido.** Con el ejemplo de arriba, el rango entre el P10 y el P90 de los futuros contiene el consumo real el 74,5 % de las horas, en lugar del 80 %. La comprobación está en [modelo_lightgbm_cuantiles.ipynb](../../notebooks/models/modelo_lightgbm_cuantiles.ipynb), sección 3, con 20 orígenes de validación.
- **Hay algunos residuos relativos enormes,** de más de 10 veces la escala, en el 0,08 % de las horas. Se dan sobre todo en hogares que consumen poco. El archivo no los recorta.
- **La variación del clima no está incluida.** El pronóstico usó el tiempo que realmente hizo, así que los residuos recogen el comportamiento del hogar y el error del modelo. La del clima la ponen los escenarios de clima.
