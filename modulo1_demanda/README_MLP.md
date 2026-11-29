# MLP global con rezagos — ejecución, evaluación y cierre

El desarrollo del MLP queda organizado en dos notebooks, siguiendo la secuencia metodológica de los notebooks 01–04:

- **`notebooks/05_mlp_rezagos.ipynb`**: configuración, carga de datos, construcción y revisión de particiones, preprocesamiento train-only, arquitectura, inspección de entrenamiento y ejecución opcional.
- **`notebooks/06_evaluacion_y_cierre_mlp.ipynb`**: comparación pareada con el GLM, resultados por ventana y horizonte, métricas probabilísticas, MASE, variabilidad por semillas, figuras y conclusiones.

Los notebooks 01–06 localizan las rutas de datos y código a partir de la estructura del repositorio, sin depender de que Jupyter se abra desde una carpeta específica. En particular, los notebooks 05 y 06 encuentran automáticamente la raíz del proyecto y los resultados del MLP. El entrenamiento final no se ejecuta automáticamente: en el notebook 05 debe cambiarse deliberadamente `EJECUTAR_ENTRENAMIENTO = False` a `True` para volver a entrenar.

## Configuración final

`configs/mlp.yaml`: historia de 56 días, horizonte de 30, desplazamiento de ventanas de 7 días, embedding de ruta de 16 dimensiones, capas densas 512–256–128, ReLU, dropout 0,20, AdamW, tasa de aprendizaje 0,001, weight decay 0,0001, batch 256, máximo 100 épocas, paciencia 12, clipping 1,0, pérdida pinball y cuantiles P05/P10/P50/P75/P90/P95. Se entrenaron 30 semillas (42–71).

La pérdida de entrenamiento y la parada temprana se calculan sobre el objetivo estandarizado `log1p`; las métricas finales se calculan en pasajeros después de invertir la transformación. La configuración reducida `configs/mlp_demo.yaml` sirve para comprobar carga y entrenamiento en cinco rutas, una semilla y tres épocas; no sustituye los resultados definitivos.

## Reproducibilidad y comandos

Ejecutar los siguientes comandos desde la raíz del repositorio. Si se ejecuta desde otra carpeta, use rutas absolutas o relativas que existan desde el directorio actual; los notebooks resuelven su raíz automáticamente.

Instalar dependencias:

```bash
python -m pip install -r modulo1_demanda/requirements_mlp.txt
```

Pruebas unitarias:

```bash
python -m unittest modulo1_demanda.tests.test_mlp_particiones modulo1_demanda.tests.test_mlp_preprocesamiento_evaluacion modulo1_demanda.tests.test_mlp_mase -v
```

Configuración reducida de demostración:

```bash
python -m modulo1_demanda.src.mlp.train --config modulo1_demanda/configs/mlp_demo.yaml
```

Entrenamiento final con 30 semillas:

```bash
python -m modulo1_demanda.src.mlp.train --config modulo1_demanda/configs/mlp.yaml
```

Comparación MLP–GLM sobre las claves comunes:

```bash
python -m modulo1_demanda.src.mlp.comparar_mlp_glm --mlp-results-dir modulo1_demanda/results/mlp
```

Regenerar ensamble, métricas comparativas y auditoría desde las 30 salidas por semilla y el CSV GLM:

```bash
python -m modulo1_demanda.src.mlp.consolidar_ensamble
```

Regenerar figuras:

```bash
python -m modulo1_demanda.src.mlp.generar_figuras_resultados
```

Calcular MASE global y por ruta con el denominador estacional `lag_7`:

```bash
python -m modulo1_demanda.src.mlp.recalcular_mase
```

## Alcance y limitaciones

El MLP usa rezagos de pasajeros, indicadores históricos de ausencia, distancia y embedding de ruta. No incluye explícitamente covariables futuras de calendario (día de semana, festivos, puentes y temporadas) que sí se exploraron en el EDA y se usan en el GLM. Esta diferencia de predictores debe tenerse presente al interpretar la comparación. El MLP se conserva como línea base neuronal global con cuantiles; la siguiente etapa neuronal del Módulo 1 es DeepAR.

La metodología, fórmulas, resultados y referencias bibliográficas también se recogen en `docs/MLP_REZAGOS_METODOLOGIA.md`. La revisión técnica realizada para esta versión queda en `docs/AUDITORIA_MLP_CODIGO.md`.

## Siguiente arquitectura secuencial: DeepAR

El desarrollo de DeepAR está documentado por separado en `README_DEEPAR.md`, con código en `src/deepar/`, configuración final y de demostración, pruebas unitarias y notebooks 07–08. DeepAR comparte la construcción temporal del MLP, pero incorpora covariables calendario futuras y una verosimilitud binomial negativa. La comparación debe reconocer esa diferencia de información de entrada.
