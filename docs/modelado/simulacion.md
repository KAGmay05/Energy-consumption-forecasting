# Simulación de la batería

Equipo 3 · Diciembre de 2026

Estado: simulación de referencia y métrica de cadena implementadas y probadas con la media de 7 días.

La simulación convierte el consumo y la generación FV de cada hogar en horas con suministro, que es la respuesta que pide el proyecto. Los hogares de Ausgrid están conectados a la red y no tienen batería (G1), así que cada hogar se simula como si fuera un sistema aislado con paneles y batería.

## 1. Balance hora a hora

`src/simulation/battery.py` aplica a todos los hogares a la vez el balance de la sección 5.4 del estado del arte:

- Si la generación supera al consumo, el excedente carga la batería con la eficiencia de carga, como mucho el límite de carga por hora y sin pasar de la capacidad nominal. Lo que no cabe es generación recortada.
- Si el consumo supera a la generación, el déficit se toma de la batería con la eficiencia de descarga, sin bajar de la energía mínima. Lo que falta es energía no servida (G2).
- Una hora tiene suministro si se cubre todo su consumo.
- En las horas sin dato la batería conserva su carga y la hora no cuenta.

`summarize_daily` resume cada hogar y día local: horas con suministro, energía no servida, primer agotamiento, energía mínima y generación recortada.

## 2. Parámetros

Se eligieron en `notebooks/simulation/simulacion_parametros.ipynb` y están en `REAL_DATA_CONFIG` (`src/simulation/real_data.py`).

| Parámetro | Valor | Motivo |
|---|---|---|
| Paneles | La FV de pvlib de cada hogar, multiplicada para que la generación anual sea 2 veces su consumo anual | Los paneles reales cubren un 28 % del consumo, así que casi nunca hay excedente para cargar la batería |
| Batería | Capacidad útil de 2 días del consumo medio del hogar | Mínimo de las guías de diseño de sistemas aislados (estado del arte, sección 5.1) |
| Profundidad de descarga | 80 % | Habitual en litio |
| Eficiencias de carga y descarga | 0,95 y 0,95 | Estado del arte, sección 5.4 |
| Límite de carga | 0,5 C | Habitual en litio |
| Límite de descarga | Ninguno | Limitarla añadiría cortes que no se deben a la falta de energía |
| Consumo del inversor | 30 W, sumados al consumo | G4 |
| Carga inicial | Llena al empezar, en julio de 2010 | La simulación de referencia recorre todas las horas desde ahí |
| Periodo para dimensionar | El periodo de ajuste de cada pliegue | Para no usar datos del año evaluado |

Con estos valores, la casa típica tiene unos 20 días de corte al año, el 81 % de ellos en invierno (de junio a agosto) y la mayoría en días de consumo alto. Con 2,5 veces el consumo los cortes bajan a unos 9 días, y con 2 veces y 1,5 días de batería suben a unos 31; esas dos combinaciones sirven como análisis de sensibilidad.

Se usa la matriz calibrada de pvlib. La física da exactamente la misma simulación, porque el factor de calibración de cada hogar se cancela al escalar la generación a un múltiplo de su consumo. El factor de los paneles se aplica dentro de la simulación, así que el conjunto de datos no cambia.

## 3. Simulación de referencia

`src/simulation/real_data.py` simula los 300 hogares con el consumo real y la FV de pvlib. Cada pliegue se dimensiona con su periodo de ajuste y la simulación recorre todas las horas desde julio de 2010.

| Pliegue | Hogares | Días con corte al año (mediana / p90) | Horas con suministro al día (mediana) |
|---|---|---|---|
| Validación (2011-12) | 300 | 23 / 57 | 23,55 |
| Test (2012-13) | 300 | 15 / 46 | 23,64 |

`notebooks/simulation/simulacion_ejemplo_casas.ipynb` sigue tres casas hora a hora durante cinco días de invierno.

## 4. Métrica de cadena

`src/simulation/chain.py` mide el error de un pronóstico de consumo en horas con suministro. Para cada hogar y origen del pliegue se simulan los 14 días del horizonte con la misma FV y desde la misma carga inicial, la que tenía la simulación de referencia en el origen:

> error = horas con suministro con el pronóstico − horas con suministro con el consumo real

Un error positivo indica que el pronóstico es optimista y promete más horas de las que hubo. Solo se evalúan los días cuyas horas entran todas en la máscara de evaluación (`decisiones.md`, sección 4). Con un pronóstico perfecto el error es cero en todos los días.

Resultados de la media de 7 días en el pliegue de validación (`notebooks/simulation/simulacion_metrica_cadena.ipynb`), en horas por día y como mediana de los hogares:

| Día de horizonte | 1 | 2 | 7 | 14 |
|---|---|---|---|---|
| Error absoluto | 0,12 | 0,24 | 0,32 | 0,39 |
| Sesgo | +0,02 | +0,02 | +0,08 | +0,15 |

- Casi todo el error está en el 7 % de días con algún corte real. En ellos, la media de 7 días promete de media 2,7 horas más de las que hubo y anticipa el corte en el 61 % de los casos.
- En los días sin corte real casi siempre acierta, con un error medio de −0,1 horas, y solo avisa de un corte que no ocurre en el 1,6 % de esos días.
- El error se concentra en junio y julio, con un error absoluto medio de 1,6 a 2,0 horas por día.

La media de 7 días suaviza los picos de consumo, y los cortes ocurren en los días de consumo alto. Por eso el error es asimétrico y optimista, y un modelo de consumo mejora en la cadena sobre todo si acierta esos días.

## 5. Limitaciones

- Los paneles y la batería son supuestos de diseño, no las instalaciones reales. El resultado responde a cuántas horas tendría suministro cada casa si estuviera diseñada para vivir aislada.
- La FV de pvlib sale de ERA5, que promedia las nubes en celdas de unos 31 km y usa un solo punto para toda Sídney (G12). Su energía diaria varía menos de un día a otro que la generación medida: en invierno, el coeficiente de variación es de 0,31 frente a 0,44. Los episodios de varios días nublados quedan algo suavizados y los cortes, algo por debajo de los reales.
- Una hora cuenta sin suministro aunque solo falte una fracción muy pequeña del consumo. Por ejemplo, una hora a la que le falta 0,001 kWh de 2,53 kWh cuenta igual que una sin nada de energía.
- En un sistema aislado real, el consumo baja cuando la batería está baja, porque el usuario se adapta. Con datos de red eso no se puede reproducir (G2).
- El clima del horizonte es ERA5, que equivale a un pronóstico perfecto (G9). Con un pronóstico meteorológico real, la FV también tendría error.

## 6. Archivos

| Archivo | Contenido |
|---|---|
| `src/simulation/battery.py` | Parámetros, dimensionado, balance hora a hora y resumen diario |
| `src/simulation/real_data.py` | Simulación de referencia con el consumo real |
| `src/simulation/chain.py` | Métrica de cadena |
| `notebooks/simulation/simulacion_parametros.ipynb` | Elección de los parámetros |
| `notebooks/simulation/simulacion_ejemplo_casas.ipynb` | Tres casas hora a hora |
| `notebooks/simulation/simulacion_metrica_cadena.ipynb` | Métrica de cadena de la media de 7 días |
