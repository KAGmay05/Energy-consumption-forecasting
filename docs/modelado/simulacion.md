# Simulación de la batería

Equipo 3 · Diciembre de 2026

Estado: simulación de referencia y métrica de cadena implementadas y probadas con la media de 7 días.

Convierte el consumo y la generación FV de cada hogar en **horas con suministro**, la respuesta que pide el proyecto. Los hogares de Ausgrid están conectados a la red y no tienen batería (G1), así que cada hogar se simula como si fuera un sistema aislado con paneles y batería.

## 1. Balance hora a hora

`src/simulation/battery.py` aplica, para todos los hogares a la vez, el balance de la sección 5.4 del estado del arte:

- Si la generación supera al consumo, el excedente carga la batería con la eficiencia de carga, como mucho el límite de carga por hora y sin pasar de la capacidad nominal. Lo que no cabe es **generación recortada**.
- Si el consumo supera a la generación, el déficit se toma de la batería con la eficiencia de descarga, sin bajar de la energía mínima. Lo que falta es **energía no servida** (G2).
- Una hora tiene **suministro** si se cubre todo su consumo.
- En las horas sin dato la batería conserva su carga y la hora no cuenta.

`summarize_daily` resume cada hogar y día local: horas con suministro, energía no servida, primer agotamiento, energía mínima y generación recortada.

## 2. Parámetros

Elegidos en `notebooks/simulation/battery_parameters.ipynb` (`REAL_DATA_CONFIG`, `src/simulation/real_data.py`).

| Parámetro | Valor | Motivo |
|---|---|---|
| Paneles | La FV de pvlib de cada hogar, multiplicada para que la generación anual sea 2 veces su consumo anual | Con los paneles reales, que cubren un 28 % del consumo, no hay autonomía: unas 7 horas de suministro al día |
| Batería | Capacidad útil de 2 días del consumo medio del hogar | Mínimo de las guías de diseño de sistemas aislados (estado del arte, sección 5.1) |
| Profundidad de descarga | 80 % | Habitual en litio |
| Eficiencias de carga y descarga | 0,95 y 0,95 | Estado del arte, sección 5.4 |
| Límite de carga | 0,5 C | Habitual en litio |
| Límite de descarga | Ninguno | Limitarla añadiría cortes que no se deben a la falta de energía |
| Consumo del inversor | 30 W, sumados al consumo | G4 |
| Carga inicial | Llena al empezar, en julio de 2010 | La simulación de referencia recorre todas las horas desde ahí |
| Periodo para dimensionar | El periodo de ajuste de cada pliegue | No usar datos del año evaluado |

Con estos valores, la casa típica tiene corte unos 20 días al año, casi todos en invierno y en días de consumo alto.

**Por qué 2 veces y no 2,5.** Con la generación medida (GG), la combinación de 2,5 veces y 2 días daba unos 25 días de corte. Con pvlib la misma combinación da solo 9, porque la FV de pvlib varía menos de un día a otro: en invierno su coeficiente de variación de la energía diaria es de 0,31, frente a 0,44 de la medida. ERA5 promedia las nubes en celdas de unos 31 km y usa un solo punto para toda Sídney (G12). Con 2 veces se recupera un sistema que funciona casi siempre pero se agota algunos días.

**Calibrada o física.** Da igual: la calibrada es la física por un factor fijo por hogar, y ese factor se cancela al escalar la FV a 2 veces el consumo. Las dos dan exactamente la misma simulación. Se usa la calibrada.

**El conjunto de datos no cambia.** El factor de los paneles se aplica dentro de la simulación.

## 3. Simulación de referencia

`src/simulation/real_data.py` simula los 300 hogares con el consumo real y la FV de pvlib. Cada pliegue se dimensiona con su periodo de ajuste y la simulación recorre todas las horas desde julio de 2010.

| Pliegue | Hogares | Días con corte al año (mediana / p90) | Horas con suministro al día (mediana) |
|---|---|---|---|
| Validación (2011-12) | 300 | 23 / 57 | 23,55 |
| Test (2012-13) | 300 | 15 / 46 | 23,64 |

`notebooks/simulation/battery_simulation_walkthrough.ipynb` sigue tres casas hora a hora durante cinco días de invierno.

## 4. Métrica de cadena

`src/simulation/chain.py` mide el error de un pronóstico de consumo en horas con suministro. Para cada hogar y origen del pliegue, se simulan los 14 días del horizonte con la misma FV y desde la misma carga inicial, la de la simulación de referencia en el origen:

> error = horas con suministro con el pronóstico − horas con suministro con el consumo real

Positivo es optimista: promete más horas de las que hubo. Solo se evalúan los días cuyas horas entran todas en la máscara de evaluación (`decisiones.md`, sección 4). Con un pronóstico perfecto el error es cero en todos los días.

**Media de 7 días, pliegue de validación** (`notebooks/simulation/chain_metric.ipynb`). Error absoluto y sesgo en horas por día, mediana de los hogares:

| Día de horizonte | 1 | 2 | 7 | 14 |
|---|---|---|---|---|
| Error absoluto | 0,12 | 0,24 | 0,32 | 0,39 |
| Sesgo | +0,02 | +0,02 | +0,08 | +0,15 |

- Casi todo el error está en el 7 % de días con algún corte real. En ellos, la media de 7 días promete de media 2,7 horas más de las que hubo y anticipa el corte en el 61 % de los casos.
- En los días sin corte real casi siempre acierta (error medio de −0,1 horas) y solo avisa de un corte falso en el 1,6 %.
- El error se concentra en junio y julio, con un error absoluto medio de 1,6 a 2,0 horas por día.

La media de 7 días suaviza los picos de consumo y los cortes ocurren en los días de consumo alto, así que el error es asimétrico y optimista. Un modelo de consumo mejora en la cadena si acierta esos días.

## 5. Limitaciones

- Los paneles y la batería son supuestos de diseño, no las instalaciones reales. El resultado responde a cuántas horas tendría suministro cada casa si estuviera diseñada para vivir aislada.
- La FV de pvlib es más suave que la real (sección 2), así que subestima los episodios de varios días nublados.
- Una hora cuenta sin suministro aunque solo falte una fracción muy pequeña del consumo. Por ejemplo, una hora a la que le falta 0,001 kWh de 2,53 kWh cuenta igual que una sin nada de energía.
- El consumo de un sistema aislado real baja cuando la batería está baja, porque el usuario se adapta. Con datos de red eso no se puede reproducir (G2).
- El clima del horizonte es ERA5, un pronóstico perfecto (G9). Con un pronóstico meteorológico real, la FV también tendría error.

## 6. Archivos

| Archivo | Contenido |
|---|---|
| `src/simulation/battery.py` | Parámetros, dimensionado, balance hora a hora y resumen diario |
| `src/simulation/real_data.py` | Simulación de referencia con el consumo real |
| `src/simulation/chain.py` | Métrica de cadena |
| `notebooks/simulation/battery_parameters.ipynb` | Elección de los parámetros |
| `notebooks/simulation/battery_simulation_walkthrough.ipynb` | Tres casas hora a hora |
| `notebooks/simulation/chain_metric.ipynb` | Métrica de cadena de la media de 7 días |
