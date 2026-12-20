# TFT cuantílico y comparación con CQR

Equipo 3 · Diciembre de 2026

Este documento recoge cómo se entrena el Temporal Fusion Transformer, cómo se miden sus cuantiles y cómo se compara con el LightGBM cuantílico calibrado con CQR. El código está en `src/models/tft_model.py`, `src/evaluation/quantile_metrics.py`, `src/evaluation/cqr.py` y `src/evaluation/comparar_cuantiles.py`. Las reglas de evaluación (origen, horizonte, pliegues, horas que cuentan) son las de [decisiones.md](decisiones.md) y no cambian.

## 1. El modelo

- **Una ventana por hogar y origen.** 168 horas de historia (7 días, hasta *t0*) y 337 de futuro (`MAX_STEPS`). Cada ventana es un grupo de `pytorch-forecasting` con una sola muestra, así el origen siempre es la medianoche local, como en la evaluación, y los cambios de horario no desalinean nada.
- **Objetivo.** `demand_kwh` dividido por la media del hogar en las 672 horas (28 días) anteriores al origen, igual que LightGBM. Se multiplica de vuelta al pronosticar. El cociente se recorta a 20 y se descartan las ventanas con escala menor que el 25 % de la mediana del hogar (vuelta de una casa vacía), porque su cociente se dispara y domina la pérdida (el mismo problema que LightGBM resuelve con pesos). No se usa la marca de casa vacía.
- **Entradas conocidas en el futuro.** Hora local y estándar, día de la semana, festivo, Navidad, temperatura de la hora, media y máxima del día, y grados bajo 17 °C y sobre 23 °C. El clima es el ERA5 real, un pronóstico perfecto (G9), como en los demás modelos.
- **Entradas del pasado.** Consumo y CL de las últimas 168 horas.
- **Estáticas.** El hogar y el logaritmo de su escala.
- **Pérdida.** `QuantileLoss` con los cuantiles de `quantile_metrics.QUANTILES`: 0,05, 0,1, 0,25, 0,5, 0,75, 0,9 y 0,95. Los tres intervalos que forman son del 90, 80 y 50 %.
- **Entrenamiento.** Muestra aleatoria de 40 ventanas por hogar de los orígenes del periodo de ajuste cuyo futuro termina antes de los últimos 42 orígenes del periodo. Esos 42 orígenes sirven para la parada temprana y para calibrar el CQR (sección 4), como en LightGBM, pero sin reentrenar después con todo el periodo. Ninguna hora evaluada ni de calibración se ve al entrenar.
- **Salida.** Los cuantiles en kWh, ordenados para que no se crucen y sin valores negativos.
- **Pronóstico puntual: la media, no la mediana.** En validación, la mediana del TFT subestimaba la energía un 15 % (el consumo es asimétrico: la mediana queda por debajo de la media) y su error de energía diaria era peor que el umbral. La media que implican los cuantiles (`quantile_metrics.mean_from_quantiles`, integral de los cuantiles con cola derecha exponencial) da un sesgo del −1,2 % y un error de energía diaria del 17,0 % el día 1 al 20,5 % el día 14, frente al 18,4 % y 22,8 % del umbral. Es una aproximación (error de ±3 % con distribuciones gamma y lognormales de prueba). Las tablas `media_*` y `mediana_*` de `data/results/` tienen las dos.

Los hiperparámetros de `Config` son una propuesta inicial, **por decidir con validación**. Solo se tocan mirando validación; el test se ejecuta una vez.

## 2. Contrato para comparar cuantiles

Todo modelo cuantílico guarda un `.npz` con:

| Array | Forma | Contenido |
|---|---|---|
| `quantiles` | (n_q,) | Los cuantiles, de menor a mayor |
| `y_q` | (n_q, hogares, orígenes, 337) | kWh, alineado con el `ForecastGrid` del pliegue, con NaN fuera del horizonte y en los pares hogar-origen no evaluables |

```python
np.savez("data/results/cuantiles_lightgbm_cqr_validacion.npz", quantiles=np.array(QUANTILES), y_q=y_q)
```

El TFT lo guarda solo como `data/results/cuantiles_tft_<pliegue>.npz`. Con `QUANTILES` de `quantile_metrics.py` se comparte la lista sin pensarlo; si el LightGBM usa otra, se comparan los cuantiles e intervalos comunes.

## 3. Métricas

Están en `quantile_metrics.py`, con el mismo criterio que `metrics.py`: por hogar, mediana entre hogares para lo escalado y "total" para todas las horas juntas en kWh.

| Métrica | Qué mide | Mejor si |
|---|---|---|
| Cobertura de cuantil | % de horas con real ≤ cuantil. Debe ser 100·τ | Está cerca de 100·τ |
| Cobertura de intervalo | % de horas con el real dentro de [inferior, superior]. Debe ser la nominal (90, 80, 50 %) | Está cerca de la nominal |
| Anchura | superior − inferior, en kWh y en unidades de la escala del MASE | Es menor, **a igual cobertura** |
| Pinball | Pérdida cuantílica por cuantil y media entre cuantiles (aproxima el CRPS) | Es menor |
| Winkler | Anchura + (2/α)·lo que el real se sale del intervalo. Junta cobertura y anchura | Es menor |

La cobertura sola no basta: un intervalo enorme cubre todo. La anchura sola tampoco. **Winkler y pinball** dan el veredicto cuando una cobertura es mejor y la otra, más estrecha. Todo se da también por día de horizonte y por segmento (laborable, estación, calor, casa vacía...).

## 4. Comparación con CQR

CQR (*Conformalized Quantile Regression*) corrige un intervalo [inferior, superior] con una constante *Q*, que es un cuantil de las puntuaciones `max(inferior − real, real − superior)` en un conjunto de calibración. `cqr.py` lo implementa con *Q* por día de horizonte y en unidades de la escala del hogar (`cqr.calibrate` y `cqr.apply`).

**Con qué se calibra.** Con los últimos 42 orígenes del periodo de ajuste cuyo horizonte de 14 días cabe en él: en los dos pliegues, del 7 de mayo al 17 de junio (de 2011 en validación, de 2012 en test). Son los mismos orígenes que usa LightGBM para la parada temprana. **Nunca** con orígenes del año evaluado: sus horizontes de 14 días se solapan con los que se evalúan (el origen 60 usa consumo real hasta once días después del origen 1 de la evaluación) y la cobertura saldría mejor de lo que es.

**Cómo se evita la fuga en el entrenamiento.** Las ventanas de entrenamiento son las de los orígenes cuyo futuro termina antes del primer origen de calibración (`fit_origins`): ninguna hora de esos 42 orígenes se usa para ajustar el modelo. Con ventanas de 337 pasos y no de 336, el último origen de entrenamiento es un día anterior al de LightGBM (si no, el paso 337 sería la primera hora del origen de calibración). `tft_model.py` lo comprueba al arrancar (imprime la última hora de entrenamiento y el primer origen de calibración, y se detiene si se solapan), y `tests/test_tft_model.py` también. Se usa el mismo modelo para calibrar y para evaluar, sin reentrenar con todo el periodo.

**Qué entrega.** Dos archivos con el contrato de la sección 2, que `comparar_cuantiles.py` compara como modelos distintos:

| Archivo | Contenido |
|---|---|
| `cuantiles_tft_<pliegue>.npz` | Cuantiles del TFT sin calibrar |
| `cuantiles_tft_cqr_<pliegue>.npz` | Los mismos, calibrados con CQR. Incluye las correcciones en el array `correcciones` (intervalos × 14 días) |

Hay tres cosas distintas que comparar y conviene no mezclarlas:

1. **TFT crudo.** Sus cuantiles tal como salen de la pérdida cuantílica.
2. **LightGBM + CQR.** El de cmazorra.
3. **TFT + CQR.** El TFT calibrado con el mismo procedimiento. Separa cuánto se debe al modelo y cuánto a la calibración.

```
python -m src.evaluation.comparar_cuantiles --fold validacion \
    --modelo tft=data/results/cuantiles_tft_validacion.npz \
    --modelo tft_cqr=data/results/cuantiles_tft_cqr_validacion.npz \
    --modelo lightgbm_cqr=data/results/cuantiles_lightgbm_cqr_validacion.npz
```

`comparar_cuantiles.py` no calibra nada: solo compara.

Cómo leer el resultado:

- TFT crudo con cobertura por debajo de la nominal y TFT + CQR cerca de ella: el TFT acierta el centro y subestima la dispersión, y la calibración lo arregla.
- TFT + CQR frente a LightGBM + CQR, con cobertura parecida: gana el de menor Winkler (anchura a igual cobertura).
- Cobertura mala en un segmento (calor, invierno, casa vacía): el CQR por día de horizonte no corrige lo que depende del segmento. Se anota como limitación.

## 5. Cómo se ejecuta

```
pip install -r requirements.txt
python -m pytest tests/test_quantile_metrics.py tests/test_tft_model.py     # la prueba de humo necesita torch
python -m src.models.tft_model --dry-run                                    # prepara las ventanas, sin entrenar
python -m src.models.tft_model                                              # entrena, calibra y evalúa en validación
python -m src.evaluation.comparar_cuantiles ...                             # compara con LightGBM (sección 4)
```

`--dry-run` comprueba los datos y las ventanas en segundos. Las opciones de `Config` son parámetros (`--max-epochs 3`, `--windows-per-customer 20`, `--accelerator cpu`...). En CPU conviene empezar con `--max-epochs 1 --windows-per-customer 10` para ver cuánto tarda.

## 6. Resultados

En validación están hechos, con y sin CQR. El resumen y la comparación con el umbral están en [resultados.md](resultados.md) (sección 1.6). El detalle frente a LightGBM, por día de horizonte y por segmento, está en [resultados_tft_vs_lightgbm.md](resultados_tft_vs_lightgbm.md). En test están pendientes.
