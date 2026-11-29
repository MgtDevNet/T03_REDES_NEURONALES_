# MLP global con ventanas de rezagos — metodología y cierre de resultados

**Alcance:** esta sección presenta el desarrollo, la evaluación y los resultados del MLP global con ventanas de rezagos. La siguiente etapa de modelamiento avanzado del Módulo 1 corresponde a DeepAR.

## 1. Problema y uso previsto

El objetivo es pronosticar `pasajeros_origen` por ruta y día para un horizonte directo de 30 días. El pronóstico puede apoyar la planeación de despachos y capacidad; no debe interpretarse como demanda ilimitada observada, porque los registros reflejan pasajeros que abordaron en la terminal y la demanda observada está condicionada por la oferta disponible. El sentido de regreso se modela como otra serie identificada por ruta.

El pronóstico se evalúa retrospectivamente sobre tres ventanas fijadas en octubre de 2025, noviembre de 2025 y marzo de 2026.

## 2. Datos y construcción temporal

- Unidad de observación: una fila por `ruta_id` y fecha dentro de `bloque_id`.
- Objetivo: `pasajeros_origen`.
- Predictores históricos (`window_size=56`): `pasajeros_origen`, `pasajeros_transito`, `dia_sin_registro_origen` y `dia_sin_registro_transito`.
- Variable estática: `dist_linea_recta_km`.
- Identidad de ruta: embedding aprendido de 16 dimensiones.
- Horizonte: 30 días directos. Desplazamiento entre ventanas de entrenamiento: 7 días.

Los días históricos sin registro no se borran: se conserva el valor agregado y la bandera de ausencia para que el modelo distinga una ausencia de registro de una observación ordinaria. En cambio, una ventana se descarta si cualquiera de los 30 días futuros no tiene registro de origen. Las ventanas tampoco cruzan bloques temporales. Esto evita completar artificialmente el objetivo futuro y respeta las discontinuidades de la fuente.

## 3. Particiones y control de fuga

| Partición | Periodo de fechas objetivo | Ventanas | Rutas |
|---|---|---:|---:|
| Entrenamiento | 2021-01-01 a 2023-12-31 y 2025-01-01 a 2025-07-31 | 116.137 | 844 |
| Validación | 2025-08-01 a 2025-09-30 | 3.039 | 790 |
| Prueba | W1: 2025-10-01 a 2025-10-30; W2: 2025-10-31 a 2025-11-29; W3: 2026-03-01 a 2026-03-30 | 2.174 | 819 |

Cada ejemplo se asigna según el intervalo completo de los 30 días objetivo; no basta con que solo el primer día caiga dentro del periodo. Las fechas de origen de prueba son fijas y no se solapan con validación. Las particiones se construyen por ruta y bloque, sin cruzar bloques. El esquema es de origen rodante con tres orígenes fijados; no es una evaluación exhaustiva con un nuevo origen cada día, por lo que la variabilidad entre fechas de origen es limitada.

El preprocesamiento se ajusta exclusivamente sobre entrenamiento. Conteos y distancia se transforman con `log1p`; luego se estandarizan usando medias y desviaciones de train. Las banderas binarias permanecen en 0/1. El objetivo también usa `log1p` y estandarización, y se devuelve a pasajeros con la transformación inversa. Los tests automatizados verifican el ajuste train-only, la inversión del objetivo, el orden de cuantiles y la separación temporal.

## 4. Arquitectura

El MLP es global: comparte pesos entre rutas e incorpora un embedding por ruta. La entrada concatena la historia aplanada (56 × 4 = 224 valores), la distancia (1) y el embedding (16), para un vector de 241 componentes. Para una capa oculta, la transformación es `a^(l) = ReLU(W^(l) a^(l-1) + b^(l))`, donde `ReLU(x)=max(0,x)`. Después de cada capa oculta se aplica dropout con `p=0,20`. En entrenamiento, para cada activación se toma `m_i ~ Bernoulli(1-p)` y se usa `a_tilde_i = m_i a_i/(1-p)`; este reescalamiento mantiene la esperanza de la activación. En evaluación se desactiva la máscara y se usa la red completa (Srivastava et al., 2014).

| Componente | Dimensiones |
|---|---:|
| Entrada histórica aplanada | 224 |
| Distancia estática | 1 |
| Embedding de ruta | 16 |
| Vector concatenado | 241 |
| Capas densas ocultas | 512 → 256 → 128 |
| Activación y regularización | ReLU y dropout 0,20 |
| Salida | 30 días × 6 cuantiles = 180 valores |
| Parámetros entrenables | **324.852** |

La cabeza produce P05, P10, P50, P75, P90 y P95 para cada día del horizonte. Para evitar cruces, el primer cuantil es libre y los siguientes se construyen sumando incrementos `softplus`, que son positivos: `q_1 = r_1` y `q_j = q_(j-1) + softplus(r_j)` para `j > 1`. Así la salida respeta el orden de cuantiles por construcción.

**Figura 1.** `figures/mlp/arquitectura_detallada.png` muestra dimensiones de entrada/salida, capas, mecanismo de ordenamiento y parámetros entrenables. Fuente: implementación `src/mlp/model.py` y configuración `configs/mlp.yaml`.

## 5. Entrenamiento y función de pérdida

Configuración final: `hidden_units=[512,256,128]`, `dropout=0.20`, `weight_decay=0.0001`, `learning_rate=0.001`, `batch_size=256`, máximo 100 épocas, paciencia 12, AdamW y clipping de gradiente 1.0. La pérdida es pinball promedio sobre seis cuantiles y los 30 pasos:

\[
\rho_q(y-\hat y_q)=\max\{q(y-\hat y_q),(q-1)(y-\hat y_q)\},\qquad
\mathcal L=\frac{1}{30\cdot 6}\sum_{h=1}^{30}\sum_{q\in Q}\rho_q(y_h-\hat y_{h,q}).
\]

La pérdida cuantílica es adecuada para pronóstico probabilístico porque estima cuantiles condicionales y penaliza de forma asimétrica sobre- y subestimaciones (Koenker & Bassett, 1978; Gneiting & Raftery, 2007). La transformación `log1p` mantiene definidos los ceros, comprime la asimetría de conteos grandes y hace que el ajuste se enfoque en errores relativos en la escala transformada; no convierte, sin embargo, al MLP en un modelo Poisson ni garantiza una distribución de conteo explícita. Los cuantiles se recuperan en la escala original mediante la transformación monótona inversa. **La pérdida de entrenamiento y la parada temprana se calculan en la escala estandarizada de `log1p(pasajeros_origen)`**, con parámetros ajustados solo en train. Al exportar pronósticos se aplica la transformación inversa `max(expm1(clip(σ z + μ, 0, 30)), 0)` para mantener la salida no negativa y evitar overflow numérico; MAE, RMSE, pinball final, cobertura y anchura se calculan entonces en la escala original de pasajeros. Por tanto, la pérdida de validación guardada no debe compararse numéricamente con la pérdida pinball de prueba expresada en pasajeros. P50 se usa como pronóstico puntual para MAE/RMSE. No se usa una verosimilitud Poisson en el MLP: la naturaleza de conteo se aborda con transformación `log1p`, salida no negativa tras la inversión y pérdida cuantílica; las salidas pueden ser decimales porque son cuantiles pronosticados, no conteos observados redondeados.

Se entrenaron 30 corridas independientes con semillas 42 a 71. La selección de época y parada temprana usa únicamente validación; el test no se usa para escoger la semilla. La mejor época de validación tuvo mediana 32,5 (promedio 34,4); se entrenaron en promedio 46,4 épocas por parada temprana. AdamW desacopla la contracción de pesos de la adaptación basada en gradientes. Para gradiente `g_t`, sus momentos son `m_t=β_1 m_(t-1)+(1-β_1)g_t` y `v_t=β_2 v_(t-1)+(1-β_2)g_t²`; con corrección de sesgo `mhat_t=m_t/(1-β_1^t)` y `vhat_t=v_t/(1-β_2^t)`, la actualización usada conceptualmente es `θ_t=(1-ηλ)θ_(t-1)-η mhat_t/(sqrt(vhat_t)+ε)`, donde `η` es la tasa de aprendizaje y `λ` el weight decay desacoplado (Loshchilov & Hutter, 2019). En esta implementación `η=0,001` y `λ=0,0001`; además, antes de actualizar se limita la norma global del gradiente a 1,0.

**Figura 2.** `figures/mlp/curvas_entrenamiento_30_semillas_con_parada.png` presenta curvas por semilla, la mediana de entrenamiento y validación y la mediana de la mejor época. Fuente: `results/mlp/historial_entrenamiento.csv`.

## 6. Comparación pareada con GLM

La comparación principal une por `ruta_id`, `fecha`, `ventana_test` y `horizonte`, valida que no existan duplicados y comprueba que el valor real sea idéntico en ambos modelos. La intersección resultante tiene **65.220 observaciones y 819 rutas**; es la muestra usada en esta sección. El GLM contiene 76.320 predicciones en total, por lo que sus filas que no tienen contraparte MLP no entran en la comparación pareada.

| Modelo / estrategia | MAE | RMSE | Corridas |
|---|---:|---:|---:|
| GLM Poisson específico por ruta | **65,34** | **153,50** | 1 |
| MLP: media de métricas de 30 semillas | 79,38 ± 3,09 | 188,37 ± 7,89 | 30 |
| MLP: ensamble de cuantiles de 30 semillas | 76,26 | 181,44 | 30 modelos combinados |

El resumen de las 30 semillas para MAE fue media 79,38, desviación 3,09, mínimo 74,03 (semilla 71) y máximo 84,40 (semilla 47). Para RMSE fue media 188,37, desviación 7,89, mínimo 175,87 (semilla 59) y máximo 202,81 (semilla 45). El MLP individual no superó al GLM en MAE ni RMSE en ninguna de las 30 semillas sobre la muestra común. Los mínimos son descriptivos y **no se selecciona una semilla por su resultado de test**. La elección de modelo no se debe basar en esos mínimos. El archivo `results/mlp/metricas_30_semillas_media_sd_min_max.csv` incluye también extremos y semillas correspondientes para cobertura y anchura de intervalos.

El ensamble reduce MAE en aproximadamente 3,93 % y RMSE en 3,68 % respecto al promedio de las métricas individuales; aun así, sus errores siguen siendo mayores que los del GLM en la muestra pareada. La combinación usada promedia por separado cada cuantil entre semillas. No es una mezcla de distribuciones ni un nuevo entrenamiento. El promedio de cuantiles ordenados preserva el orden, pero no debe interpretarse como combinación exacta de distribuciones predictivas.

## 7. Resultados probabilísticos

| Métrica | MLP ensamble | GLM |
|---|---:|---:|
| Pinball P05 | 10,685 | 10,342 |
| Pinball P10 | 16,521 | 16,038 |
| Pinball P50 | 38,129 | 32,672 |
| Pinball P75 | 32,102 | 28,855 |
| Pinball P90 | 19,564 | 18,779 |
| Pinball P95 | **12,412** | 12,433 |
| Cobertura P10–P90 (IC80) | **82,99 %** | 76,79 % |
| Anchura media P10–P90 | 221,65 | **179,91** |
| Cobertura P05–P95 (IC90) | **90,55 %** | 87,61 % |
| Anchura media P05–P95 | 329,51 | **258,11** |

El ensamble tiene coberturas empíricas más cercanas o superiores a los niveles nominales de 80 % y 90 %, pero también intervalos más anchos. Por tanto, una cobertura mayor no implica por sí sola mayor calidad: debe considerarse en conjunto con la amplitud y la pérdida cuantílica. El GLM tiene menor pinball en cinco de seis cuantiles; el MLP ensamble tiene una ventaja muy pequeña en P95.

Los cuantiles del GLM no son intervalos paramétricos directos de una Poisson: el código de referencia calibra cuantiles de residuos de validación en escala `log1p`, por terciles de volumen de ruta. La comparación probabilística debe describirse con esa precisión.

### Métrica de error escalado (MASE)

El MASE se calcula como la razón entre el MAE de prueba y el error absoluto medio del pronóstico ingenuo estacional con rezago 7 calculado exclusivamente sobre entrenamiento:

\[
\operatorname{MASE}=\frac{\operatorname{MAE}_{\text{prueba}}}
{\frac{1}{T-7}\sum_{t=8}^{T}|y_t-y_{t-7}|}.
\]

Para la comparación global pareada, el denominador estacional común es **66,0928 pasajeros**. Los tres enfoques se evalúan sobre las mismas 65.220 observaciones:

| Modelo / estrategia | MASE global |
|---|---:|
| GLM Poisson por ruta | **0,989** |
| MLP: media de las 30 semillas | 1,201 ± 0,047 |
| MLP: ensamble de 30 semillas | 1,154 |

El MASE inferior a 1 del GLM indica que su MAE de prueba es menor que el error absoluto medio del referente estacional de rezago 7. El ensamble MLP también mejora frente al promedio de las corridas individuales, aunque su MASE global permanece por encima del GLM.

Para el análisis macro por ruta se calcula el denominador estacional de cada ruta con sus observaciones de entrenamiento. En las 819 rutas evaluadas se obtuvo un denominador válido por ruta. El MASE promedio entre rutas fue 0,898 para GLM, 0,959 para el ensamble MLP y 0,998 para la media de las 30 semillas individuales; las medianas fueron 0,807, 0,888 y 0,922, respectivamente. Este resumen da el mismo peso a cada ruta, mientras que el MASE global usa un único denominador y pondera las observaciones de la muestra pareada.

Los resultados reproducibles se guardan en `results/mlp/mase_global_modelos_semillas.csv` y `results/mlp/mase_por_ruta_modelos.csv`; se regeneran con `python -m modulo1_demanda.src.mlp.recalcular_mase`.


## 8. Resultados por ventana y horizonte

| Ventana | MLP ensamble MAE | GLM MAE | MLP ensamble RMSE | GLM RMSE |
|---|---:|---:|---:|---:|
| W1 octubre 2025 | 68,58 | 61,03 | 168,77 | 147,17 |
| W2 noviembre 2025 | **64,12** | 65,05 | 151,89 | **143,37** |
| W3 marzo 2026 | 100,04 | **71,02** | 223,58 | **171,60** |

En W2 el ensamble reduce el MAE frente al GLM, pero no el RMSE; en W1 y W3 el GLM presenta menor MAE y RMSE. La ventana W3 concentra la mayor brecha de error. W1 está etiquetada como receso de octubre y el calendario procesado marca ocho días de ese periodo (`es_receso_octubre=1`); W2 está etiquetada como periodo de puentes. Como comprobación descriptiva, al restringir la comparación a las 564 rutas presentes en las tres ventanas, el promedio observado por ruta-día es 316,26 en W1, 306,67 en W2 y 296,44 en W3. W1 es el mayor de los tres periodos evaluados, por lo que aporta una ventana de receso dentro de prueba; aun así, esta comparación no identifica por sí sola un efecto causal del receso ni sustituye el análisis anual de estacionalidad del módulo.

**Figura 3.** `figures/mlp/mae_por_dia_horizonte_glm_mlp.png` compara MAE por día del horizonte para la media de semillas, el ensamble y el GLM, siempre sobre las claves comunes. **Figura 4.** `figures/mlp/pronostico_ejemplo_p50_p90_w1_receso.png` muestra P50 y P90 frente a la demanda real durante el receso de octubre (W1), en una ruta de alto volumen dentro de esa ventana. **Figura 5.** `figures/mlp/pronostico_ejemplo_p50_p90_w3.png` presenta un ejemplo complementario para marzo de 2026. **Figuras 6 y 7.** Los boxplots en `variabilidad_mae_30_semillas.png` y `variabilidad_rmse_30_semillas.png` muestran la dispersión entre las 30 semillas.

## 9. Diagnóstico y decisión sobre el MLP

La evidencia disponible no muestra superioridad del MLP sobre el GLM en precisión puntual agregada. El MLP ensamble mejora la estabilidad respecto a la media de corridas individuales y alcanza coberturas mayores, a costa de intervalos más amplios. El GLM específico por ruta es el mejor referente actual en MAE/RMSE sobre la muestra común. En 287 de las 819 rutas el ensamble tiene menor MAE; en las 532 restantes el GLM tiene menor MAE. Este recuento da el mismo peso a cada ruta y no reemplaza las métricas agregadas por observación.

No recomendamos eliminar el MLP: sirve como comparación neuronal global con cuantiles y como línea base de arquitectura densa para contrastar con DeepAR. El MLP se conserva como referencia neuronal global con cuantiles para la comparación con la siguiente arquitectura avanzada, DeepAR.

**Limitación de predictores:** aunque el EDA identificó calendario futuro conocido (día de semana, festivos, puentes y temporadas) como información útil y el GLM lo incorpora, la configuración final del MLP no incluye covariables futuras de calendario. El MLP usa rezagos históricos de pasajeros, indicadores de ausencia, distancia estática y embedding de ruta. Esto no constituye fuga de información, pero sí significa que la comparación MLP–GLM no iguala el conjunto de predictores. Debe considerarse como limitación de esta línea base y como decisión a revisar en DeepAR.

## 10. Reproducibilidad

La documentación ejecutable se divide en `notebooks/05_mlp_rezagos.ipynb` (datos, particiones, arquitectura y entrenamiento) y `notebooks/06_evaluacion_y_cierre_mlp.ipynb` (comparación, métricas, figuras y conclusiones). Ambos notebooks localizan la raíz del repositorio automáticamente.

Desde la raíz del repositorio:

```bash
pip install -r modulo1_demanda/requirements_mlp.txt
python -m unittest modulo1_demanda.tests.test_mlp_particiones modulo1_demanda.tests.test_mlp_preprocesamiento_evaluacion modulo1_demanda.tests.test_mlp_mase -v
python -m modulo1_demanda.src.mlp.train --config modulo1_demanda/configs/mlp.yaml
python -m modulo1_demanda.src.mlp.comparar_mlp_glm --mlp-results-dir modulo1_demanda/results/mlp
python -m modulo1_demanda.src.mlp.consolidar_ensamble
python -m modulo1_demanda.src.mlp.generar_figuras_resultados
```

La orden de entrenamiento vuelve a ajustar las 30 semillas; no es necesaria para consultar los resultados ya guardados. La consolidación y las figuras se regeneran desde los CSV guardados y no reentrenan redes. Los artefactos de esta entrega conservan los checkpoints y CSV de cada semilla. Para regenerar las tablas MASE, ejecutar `python -m modulo1_demanda.src.mlp.recalcular_mase`.

## Referencias de esta subsección (APA 7.ª edición)

Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association, 102*(477), 359–378. https://doi.org/10.1198/016214506000001437

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50. https://doi.org/10.2307/1913643

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. In *International Conference on Learning Representations*. https://openreview.net/forum?id=Bkg6RiCqY7

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*(56), 1929–1958. https://jmlr.org/papers/v15/srivastava14a.html
