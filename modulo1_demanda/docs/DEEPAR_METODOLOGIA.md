# DeepAR global autoregresivo para demanda diaria

## Objetivo y diseño

DeepAR pronostica `pasajeros_origen` para cada `ruta_id` con un único modelo global. Es una arquitectura secuencial LSTM autoregresiva: resume una ventana histórica de 56 días y produce la distribución del siguiente día; después usa el valor observado durante entrenamiento (teacher forcing) o un valor muestreado durante inferencia para producir el siguiente paso. El proceso se repite durante 30 días.

Se reutilizan las mismas series procesadas, reglas de ausencia, ventanas y particiones del MLP. La unidad de serie sigue siendo `ruta_id` y día; no se cruzan los bloques de una ruta y se descartan las ventanas cuyo objetivo futuro no tiene registro de origen, exactamente como hace `src/features.py`.

## Entradas

- **Historia dinámica:** `pasajeros_origen`, `pasajeros_transito`, `dia_sin_registro_origen` y `dia_sin_registro_transito` en los 56 días previos.
- **Variables estáticas:** `dist_linea_recta_km`, transformada con el preprocesador del MLP.
- **Identidad de serie:** embedding aprendido para `ruta_id`.
- **Covariables temporales conocidas:** seno/coseno de día de semana y día del año; fin de semana; festivos, vísperas, puentes, Semana Santa, receso escolar de octubre y temporadas de mitad/final de año. Se construyen desde `data/processed/calendario_diario.csv`, tanto para la historia como para los 30 días futuros. Son determinísticas y se conocen antes del origen del pronóstico.

El preprocesador de la historia, la distancia y el objetivo se ajusta únicamente con ventanas de entrenamiento y reutiliza las funciones `ajustar_preprocesador` y `transformar_particion` del MLP. El objetivo de la verosimilitud se conserva en la escala original de pasajeros.

## Arquitectura

El encoder LSTM recibe en cada paso la historia transformada, calendario histórico, distancia y embedding de ruta. Su último estado oculto y de celda inicializa el decoder LSTMCell. En cada día futuro, el decoder recibe el último valor de `pasajeros_origen` (observado durante entrenamiento y muestreado durante inferencia), calendario futuro, distancia y embedding de ruta.

El cabezal genera dos parámetros positivos de una binomial negativa:

\[
Y_{t+h} \mid \mathcal{F}_{t+h-1} \sim \operatorname{NegBin}(\mu_{t+h},\theta_{t+h}),
\qquad \operatorname{Var}(Y_{t+h})=\mu_{t+h}+\frac{\mu_{t+h}^2}{\theta_{t+h}}.
\]

En la parametrización usada por PyTorch, `total_count = theta` y `logits = log(mu) - log(theta)`, por lo que la media de la distribución es `mu`. Se minimiza la negative log-likelihood de la secuencia futura completa. Esta elección modela conteos no negativos y permite sobredispersión respecto a Poisson; no exige aproximar los conteos por una variable gaussiana.

## Pronóstico probabilístico

En inferencia se generan 500 trayectorias por ventana mediante muestreo recursivo. Para cada día, la muestra extraída de la binomial negativa alimenta el siguiente paso. Los cuantiles P05, P10, P50, P75, P90 y P95 se calculan empíricamente sobre las trayectorias; por construcción, el orden de los cuantiles es no decreciente.

Durante validación, el NLL se calcula con teacher forcing: cada paso futuro se condiciona en los conteos observados anteriores de esa misma secuencia. El NLL de validación sirve para parada temprana; las métricas de prueba se calculan sobre trayectorias autoregresivas muestreadas, no usando datos reales futuros como entrada.

## Diseño temporal y reproducibilidad

Las particiones son idénticas a `configs/mlp.yaml`:

| Partición | Fechas objetivo |
|---|---|
| Train B1 | 2021-01-01 a 2023-12-31 |
| Train B2 | 2025-01-01 a 2025-07-31 |
| Validación | 2025-08-01 a 2025-09-30 |
| W1 | 2025-10-01 a 2025-10-30; origen 2025-09-30 |
| W2 | 2025-10-31 a 2025-11-29; origen 2025-10-30 |
| W3 | 2026-03-01 a 2026-03-30; origen 2026-02-28 |

Se entrenan 30 corridas independientes con semillas 42–71, con AdamW, clipping de gradiente y parada temprana. Las rutas que aparecen en validación o prueba pero no tienen ventanas de entrenamiento se asignan a un embedding OOV fijo en cero; no reciben un vector aleatorio sin entrenar. La configuración reducida `deepar_demo.yaml` (cinco rutas, una semilla, tres épocas) sirve para probar el flujo; no reemplaza el experimento definitivo.

## Evaluación y comparación

Se reportan MAE, RMSE, MASE estacional `lag_7`, pinball loss y coberturas/ancho de IC80 e IC90 globales, por ruta, ventana y horizonte. Los denominadores MASE usan únicamente train y siguen el procedimiento del MLP/GLM. El ensamble final promedia por separado el cuantil correspondiente de cada una de las 30 semillas, tras comprobar que las claves y valores reales coincidan.

**Precaución comparativa:** MLP y DeepAR comparten objetivo, historia, distancia, embedding conceptual, construcción de ventanas y cortes temporales. DeepAR utiliza además covariables de calendario conocidas para el futuro, mientras que el MLP final no las incorpora. Por ello, la comparación empírica refleja simultáneamente diferencias de arquitectura y de información de entrada; no debe atribuirse toda diferencia de desempeño exclusivamente a LSTM frente a MLP.

## Artefactos

- `models/deepar/`: checkpoints por semilla, `metadata.json` y preprocesador train-only.
- `results/deepar/pronosticos_semillas/`: pronósticos de prueba por semilla.
- `results/deepar/`: ensamble, métricas por semilla, resumen, ventana, horizonte, ruta y MASE.
- `figures/deepar/curvas_entrenamiento.png`: NLL de entrenamiento y validación por semilla.

## Limitaciones

La demanda observada está condicionada por la oferta disponible: la ausencia de pasajeros observados puede reflejar falta de despacho/capacidad y no demanda potencial cero. Además, el modelo aprende patrones agregados compartidos entre rutas; no resuelve causalmente cambios abruptos de oferta ni eventos no incluidos en el calendario. El uso de calendario futuro supone que las fechas y variables determinísticas se conocen al origen del pronóstico.


La evaluación complementaria de validación autoregresiva usa `validation_num_samples` (100 por defecto) y resume las trayectorias con los cuantiles configurados. Sus métricas (MAE, RMSE, pinball y coberturas) se guardan en `results/deepar/metricas_validacion_autoregresiva_semillas.csv`. No reemplaza actualmente la parada temprana basada en NLL con teacher forcing; se incorpora para comparar configuraciones durante la futura búsqueda de hiperparámetros.
