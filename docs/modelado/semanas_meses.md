# Semanas y meses: energía de bloques de 7 y 28 días

Equipo 3 · Diciembre de 2026

**El modelo da la energía que consumirá un hogar en una semana (7 días) o un mes (28 días) que empieza hasta nueve meses después, con sus cuantiles.** En validación baja el umbral en 15 de los 16 casos: las ocho antelaciones del mes y siete de las ocho de la semana. La excepción es la semana que empieza hoy, que le corresponde al LightGBM horario. En test (2012-2013) se repite lo mismo, y sus intervalos cubren lo nominal ([resultados.md](resultados.md), sección 2.1).

Para usar los pronósticos en el Monte Carlo basta con la sección 4.

- **Código:** [energy_model.py](../../src/models/energy_model.py). Se ejecuta con `python -m src.models.energy_model`.
- **Cifras:** [resultados.md](resultados.md), sección 2.
- **Análisis con gráficos:** [modelo_semanas_meses.ipynb](../../notebooks/models/modelo_semanas_meses.ipynb).
- **Reglas de evaluación:** [decisiones.md](decisiones.md), sección 8.

## 1. Cómo funciona

Hay dos formas simples de estimar la energía de un bloque futuro: lo que el hogar consume últimamente o lo que consumió en las mismas fechas del año anterior. La primera acierta más a pocos días y la segunda, a varios meses. El modelo combina las dos:

> energía del bloque = días × [ *w* · reciente + (1 − *w*) · año anterior ],  con *w* = 0,9 · e^(−antelación / 180)

La **antelación** son los días entre el origen, el día en que se hace el pronóstico, y el inicio del bloque. El peso de lo reciente es 0,90 con antelación 0, 0,77 con 28 días, 0,54 con 91 y 0,20 con 273.

| Parte | Qué es | Por qué |
|---|---|---|
| Reciente | Media diaria de los 42 días anteriores al origen | El nivel actual del hogar |
| Año anterior | Media diaria del mismo bloque 364 días antes, ampliado 28 días por cada lado. Si hay dos años anteriores, se promedian | La época del año. Una semana suelta de hace un año tiene mucho ruido, y ampliarla lo reduce |
| Corrección por la época | A cada parte se le suma la respuesta del hogar al clima × (grados normales en las fechas del bloque − grados que hubo en los días de esa parte) | Desde abril, lo reciente se queda corto para julio, porque falta la calefacción |

- **Grados.** De frío: lo que le falta a la temperatura media del día para llegar a 17 °C. De calor: lo que la máxima pasa de 25 °C.
- **Grados normales.** La media de las mismas fechas en ERA5 de 1981 a junio de 2010. Esa serie acaba antes de los datos de consumo.
- **Respuesta del hogar al clima.** Los kWh diarios de más por cada grado, con una regresión sobre los días anteriores al origen que se repite cada 28 días. Los hogares con una estimación poco segura se acercan al hogar típico.

**Solo se usan días anteriores al origen**, y nunca el clima que hizo en el bloque. Lo comprueba `test_forecast_does_not_read_after_origin` en todas las antelaciones.

## 2. Los cuantiles

El error del modelo se mide como cociente real / pronóstico. Los siete cuantiles de ese cociente, para cada longitud y antelación, multiplican cada pronóstico nuevo.

- **En validación,** los cocientes de un hogar salen de los otros hogares, repartidos en cinco grupos.
- **En test,** saldrán del año de validación.

## 3. Qué se probó

Error medio de las ocho antelaciones, en % de la energía del bloque (mediana de los hogares). La configuración se elige con cuatro de cinco grupos de hogares y se mide en el quinto (`python -m scripts.energy_model_search`).

| Variante | Semana | Mes |
|---|---|---|
| Combinar las dos partes sin corregir por la época | 17,7 | 14,8 |
| Corregir solo lo reciente, con el clima del año anterior | 17,1 | 14,0 |
| **Corregir las dos, con el clima normal de 1981 a 2010** | **16,8** | **13,7** |

La semana y el mes comparten configuración: pierde menos de 0,1 puntos frente a la mejor de cada uno.

Otras dos ideas se descartaron en pruebas exploratorias, cuyo código no está en el repositorio:

- **Un LightGBM que pronostica el bloque directamente.** Iguala a la combinación simple hasta 14 días y después pierde: a 56 días, 20,7 % frente a 17,8 % en la semana y 18,7 % frente a 15,1 % en el mes. En validación solo puede aprender de un ciclo anual.
- **Intervalos más anchos en los hogares más variables.** La pinball media apenas cambia, menos de un 1 %.

## 4. El archivo para el Monte Carlo

`data/results/bloques_semana_<pliegue>.npz` y `bloques_mes_<pliegue>.npz`. Como todo `data/results/`, no se suben a git: hay que generarlos o pedirlos. Para validación:

| Array | Forma (semana / mes) | Contenido |
|---|---|---|
| `y_q` | (7, 300, 360, 8) / (7, 300, 339, 8) | Cuantiles de la energía **de todo el bloque**, en kWh: (cuantiles, hogares, bloques, antelaciones) |
| `media` | (300, 360, 8) / (300, 339, 8) | Pronóstico puntual, en kWh |
| `quantiles` | (7,) | 0,05, 0,1, 0,25, 0,5, 0,75, 0,9 y 0,95 |
| `inicios` | (360,) / (339,) | Día local en que empieza cada bloque |
| `antelaciones` | (8,) | 0, 7, 14, 28, 56, 91, 182 y 273 días |
| `customers` | (300,) | Número de hogar de cada fila |

```python
import numpy as np
from src.models.energy_model import load_blocks

data = load_blocks("data/results/bloques_mes_validacion.npz")
i = 10                                                                # hogar
j = np.flatnonzero(data["inicios"] == np.datetime64("2011-10-09"))[0]  # bloque del 9 de octubre al 5 de noviembre
k = np.flatnonzero(data["antelaciones"] == 28)[0]                     # pronosticado 28 días antes

data["media"][i, j, k]   # 431 kWh
data["y_q"][:, i, j, k]  # de 284 kWh (cuantil 0,05) a 572 kWh (cuantil 0,95)

# Mil energías posibles de ese mes
rng = np.random.default_rng(0)
energias = np.interp(rng.random(1000), data["quantiles"], data["y_q"][:, i, j, k])
```

- **Para un mes, sortear la energía del bloque de 28 días,** no la de cuatro semanas por separado. Las cuatro semanas de un mes se desvían juntas, y sortearlas como independientes daría meses demasiado parecidos entre sí.
- **Las colas se recortan.** `np.interp` no pasa del cuantil 0,05 ni del 0,95, así que los casos extremos quedan fuera.
- **Falta repartir la energía en horas.** El modelo da un total, y la batería necesita cada hora. Ese reparto es parte del Monte Carlo. Debe guardar la coherencia entre consumo y generación (G11), por ejemplo tomando días reales completos de la misma época, anteriores al origen, con su clima, y escalándolos a la energía sorteada.
- **Hasta el día 14, usar el LightGBM horario,** que acierta más.

## 5. Limitaciones

- **Todo se ha elegido y medido con un solo año.** En validación, la cobertura de los intervalos es optimista: el error relativo sale de otros hogares, pero de las mismas fechas. En test, con el error del año de validación, el intervalo del 80 % cubrió el 80,2 % de las semanas y el 79,2 % de los meses.
- **Promediar dos años anteriores añade sesgo si el consumo baja.** En test, a 273 días, sobrestima un 6 %, frente a un 3 % del año anterior, porque el consumo bajó dos años seguidos. Usar solo el año anterior le quitaría unos 2 puntos, pero la regla se fijó antes del test y no se cambia.
- **Sobrestima el consumo,** entre un 2 y un 6 % según la antelación. No se corrige, porque en buena parte es el descenso del consumo entre 2010-2011 y 2011-2012. Para la batería es el lado prudente.
- **La salida del invierno.** Con 28 días de antelación sobrestima entre un 8 y un 14 % en agosto y septiembre.
- **La cobertura varía entre hogares.** El intervalo del 80 % cubre el 80 % de los bloques en conjunto, pero en uno de cada diez hogares cubre menos del 60 %.
- **Solo sirve para hogares con historia.** Necesita al menos dos meses de datos para corregir por la época y un año para la parte del año anterior. Sin ese año, usa solo lo reciente.
