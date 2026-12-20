# Comparación de cuantiles: TFT frente a LightGBM (pliegue de validación)

Equipo 3 · Diciembre de 2026

## Qué se compara

Se comparan `tft` (TFT cuantílico) y `lightgbm` (LightGBM cuantílico), cada uno sin calibrar y calibrado con CQR (`tft_cqr` y `lightgbm_cqr`). Los datos son el año de validación (julio de 2011 a junio de 2012), con 300 hogares, orígenes diarios a las 00:00 locales y un horizonte de 14 días (337 horas). Los intervalos son el de 90 % (cuantiles 0,05 a 0,95), el de 80 % (0,10 a 0,90) y el de 50 % (0,25 a 0,75).

La calibración CQR es igual en los dos modelos. Se hace con los últimos 42 orígenes del periodo de ajuste cuyo horizonte cabe en él (del 7 de mayo al 17 de junio), con una corrección por intervalo y día de horizonte. No se usa ningún origen del año evaluado.

Las métricas son cuatro. La cobertura es el porcentaje de horas reales que caen dentro del intervalo, y lo ideal es el valor nominal. La anchura es el ancho medio del intervalo, y a igual cobertura es mejor tener menos. El Winkler es la anchura más una penalización proporcional a cuánto se sale el valor real, y menos es mejor. El pinball es el error de todos los cuantiles a la vez, y menos es mejor. La anchura, el Winkler y el pinball van en unidades de la escala del hogar (la media de sus 672 horas anteriores) y se resumen con la mediana entre hogares.

## Resultado global

| Modelo | Intervalo | Cobertura (%) | Error de cobertura | Anchura | Winkler | Pinball |
|---|---|---|---|---|---|---|
| tft | 90 % | 88,77 | −1,23 | 3,317 | 5,107 | 0,246 |
| tft | 80 % | 77,98 | −2,02 | 2,387 | 4,051 | 0,246 |
| tft | 50 % | 46,68 | −3,32 | 1,071 | 2,635 | 0,246 |
| tft_cqr | 90 % | 92,02 | +2,02 | 3,474 | 5,129 | 0,246 |
| tft_cqr | 80 % | 82,17 | +2,17 | 2,480 | 4,049 | 0,246 |
| tft_cqr | 50 % | 51,91 | +1,91 | 1,134 | 2,639 | 0,246 |
| lightgbm | 90 % | 87,88 | −2,12 | 3,281 | 5,014 | 0,238 |
| lightgbm | 80 % | 77,62 | −2,38 | 2,324 | 3,883 | 0,238 |
| lightgbm | 50 % | 48,03 | −1,98 | 1,102 | 2,535 | 0,238 |
| lightgbm_cqr | 90 % | 93,34 | +3,34 | 3,572 | 5,059 | 0,239 |
| lightgbm_cqr | 80 % | 84,51 | +4,51 | 2,488 | 3,910 | 0,239 |
| lightgbm_cqr | 50 % | 54,11 | +4,11 | 1,166 | 2,534 | 0,239 |

En calidad global, LightGBM es algo mejor, con un pinball de 0,238 (0,239 con CQR) frente a 0,246 del TFT, un 3 % menos. También tiene menor Winkler en los tres intervalos: con CQR, de 1,4 % (90 %) a 3,4 % (80 %) y 4,0 % (50 %) menos.

En calibración, sin CQR los dos se quedan cortos en los tres intervalos. Con CQR pasan a pasarse. El TFT queda a unos 2 puntos de lo nominal y LightGBM entre 3,3 y 4,5 puntos, con intervalos algo más conservadores.

En anchura, el TFT+CQR es algo más estrecho (3,474 frente a 3,572 en el 90 %). Parte de esa diferencia viene de que cubre menos, así que no es una ventaja limpia.

El CQR corrige la cobertura en los dos modelos y deja el Winkler casi igual. En el 90 % pasa de 5,107 a 5,129 en el TFT y de 5,014 a 5,059 en LightGBM.

## Por día de horizonte

Comparación de los modelos calibrados (los dos con CQR).

| Día | Winkler 90 %: LightGBM | Winkler 90 %: TFT | Diferencia TFT | Winkler 50 %: LightGBM | Winkler 50 %: TFT | Diferencia TFT | Cobertura 90 %: LightGBM | Cobertura 90 %: TFT |
|---|---|---|---|---|---|---|---|---|
| 1 | 4,737 | 4,823 | +1,8 % | 2,386 | 2,535 | +6,2 % | 92,6 | 91,1 |
| 3 | 4,891 | 4,992 | +2,1 % | 2,453 | 2,589 | +5,5 % | 93,2 | 91,8 |
| 7 | 5,062 | 5,105 | +0,8 % | 2,534 | 2,626 | +3,6 % | 93,4 | 92,1 |
| 10 | 5,170 | 5,202 | +0,6 % | 2,594 | 2,696 | +3,9 % | 93,5 | 92,1 |
| 13 | 5,253 | 5,249 | −0,1 % | 2,628 | 2,711 | +3,2 % | 93,6 | 92,3 |
| 14 | 5,268 | 5,292 | +0,5 % | 2,632 | 2,716 | +3,2 % | 93,8 | 92,5 |

LightGBM+CQR tiene menor Winkler casi todos los días, en el 90 % y en el 50 %. La excepción es un empate el día 13 del 90 %. Su ventaja se reduce con el horizonte: en el 90 % pasa de unos 2 % los primeros días a casi cero al final, y el TFT pierde más en el corto plazo.

La cobertura del TFT sin calibrar en el 90 % es 90,0 % el día 1 y 87,9 % el día 14. La de LightGBM sin calibrar es 89,1 % y 87,1 %. Los dos pierden cobertura con el horizonte. Con CQR, la cobertura del 90 % sube con el horizonte: de 91,1 a 92,5 % en el TFT y de 92,6 a 93,8 % en LightGBM.

## Por segmento

Modelos calibrados (los dos con CQR). La diferencia es el Winkler del TFT frente al de LightGBM en el intervalo del 90 %.

| Segmento | Valor | Winkler 90 %: LightGBM | Winkler 90 %: TFT | Diferencia TFT | Cobertura 90 %: LightGBM | Cobertura 90 %: TFT |
|---|---|---|---|---|---|---|
| calor | no | 5,031 | 5,082 | +1,0 % | 93,3 | 92,0 |
| calor | sí | 4,945 | 5,268 | +6,5 % | 93,4 | 92,8 |
| casa vacía | no | 5,059 | 5,153 | +1,9 % | 93,4 | 92,2 |
| casa vacía | sí | 3,969 | 4,222 | +6,4 % | 86,1 | 80,3 |
| estación | invierno | 6,396 | 6,543 | +2,3 % | 92,5 | 90,7 |
| estación | otoño | 4,790 | 4,847 | +1,2 % | 93,0 | 91,9 |
| estación | primavera | 4,801 | 4,870 | +1,4 % | 93,9 | 92,6 |
| estación | verano | 4,352 | 4,414 | +1,4 % | 93,8 | 92,6 |
| Navidad | no | 5,066 | 5,116 | +1,0 % | 93,4 | 92,0 |
| Navidad | sí | 4,334 | 4,478 | +3,3 % | 93,0 | 91,4 |
| tipo de día | laborable | 4,911 | 4,983 | +1,5 % | 93,5 | 92,1 |
| tipo de día | sábado | 5,248 | 5,336 | +1,7 % | 93,1 | 91,7 |
| tipo de día | domingo | 5,405 | 5,440 | +0,6 % | 93,0 | 92,0 |
| tipo de día | festivo | 4,969 | 5,114 | +2,9 % | 91,9 | 91,0 |

En días de calor el TFT pierde un 6,5 % de Winkler (también un 6 % en el intervalo del 50 %). Es coherente con el sesgo de −4 % que tenía su media en esos días.

La casa vacía es el único segmento donde el TFT queda claramente corto. Con CQR, su cobertura del intervalo del 90 % es 80,3 % frente al 86,1 % de LightGBM. En el intervalo del 50 % es 40,2 % frente al 50,5 %. Sin calibrar, los dos estaban en torno al 65 % en el 90 %. Una vivienda vacía es difícil de anticipar sin saber que lo está, porque la bandera de vacancia no se usa como entrada.

En invierno y festivos el TFT queda más cerca del valor nominal (90,7 % en invierno y 91,0 % en festivos, frente a 92,5 % y 91,9 %), aunque LightGBM sigue teniendo mejor Winkler. En el resto de segmentos la diferencia de Winkler es de 0,6 % a 3,3 %.

## Pronóstico puntual del TFT

Para obtener un valor único se usa la **media** del pronóstico, calculada a partir de los cuantiles (trapecios entre cuantiles, cola izquierda uniforme y cola derecha exponencial), no la mediana.

| | TFT, media | TFT, mediana |
|---|---|---|
| MASE (día 1 a 14) | 0,824 a 0,880 | 0,761 a 0,810 |
| Sesgo | −0,4 % a −1,1 % | −16,0 % a −17,3 % |
| Error de energía diaria | 17,4 % a 20,8 % | 20,6 % a 24,7 % |

La mediana tiene un sesgo de −16 % a −17 % porque la demanda es asimétrica, con una cola derecha larga. No se debe usar como pronóstico puntual de energía. La media sí supera el umbral de la media de los últimos 7 días (MASE 0,814 a 0,902 y error de energía 18,4 % a 22,8 %) en error de energía todos los días. En MASE solo la supera en la segunda parte del horizonte (comprobar día a día con `tft_cqr_validacion_media_por_dia.parquet` antes de citar un día concreto).

## Conclusiones

LightGBM+CQR da intervalos de mejor calidad que TFT+CQR: pinball un 3 % menor y Winkler menor casi todos los días y en casi todos los segmentos. La ventaja es pequeña (de 1 % a 4 %) y se reduce con el horizonte.

El TFT+CQR queda mejor calibrado en el global (cobertura cercana a la nominal) y algo más estrecho. LightGBM+CQR es más conservador.

El CQR cumple su función en los dos modelos: corrige la falta de cobertura sin empeorar el Winkler de forma apreciable. Los dos quedan por encima de lo nominal, probablemente porque la incertidumbre del periodo de calibración (mayo y junio) es mayor que la del año evaluado. No lo hemos comprobado.

Las debilidades del TFT son el calor (Winkler un 6,5 % peor) y la casa vacía (cobertura del 80,3 % en el intervalo del 90 %). Esta última es una limitación de ese tipo de hogares que ningún modelo resuelve sin la bandera de vacancia.

Como pronóstico puntual hay que usar la media del TFT y no la mediana.
