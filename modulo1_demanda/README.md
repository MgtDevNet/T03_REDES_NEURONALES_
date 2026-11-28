# Módulo 1 — Pronóstico de demanda y planeación de la operación

Datos: «Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera» (Superintendencia de Transporte, datos.gov.co) y codificación DIVIPOLA (DANE). El enunciado del curso ubica este módulo en las páginas 2–4 del PDF del trabajo.

## MLP global con ventanas de rezagos

Esta sección documenta el modelo MLP global entrenado para pronosticar `pasajeros_origen` por ruta y día, con horizonte directo de 30 días. La evaluación se realiza sobre tres ventanas temporales de prueba y se compara con el GLM Poisson específico por ruta.

| Componente | Especificación |
|---|---|
| Unidad de serie | `ruta_id` y fecha |
| Variable objetivo | `pasajeros_origen` |
| Historia | 56 días |
| Horizonte | 30 días |
| Desplazamiento de ventanas de entrenamiento | 7 días |
| Entrenamiento | 2021–2023 y enero–julio de 2025 |
| Validación | agosto–septiembre de 2025 |
| Prueba | octubre de 2025, noviembre de 2025 y marzo de 2026 |
| Arquitectura | MLP global con embedding de ruta y capas 512–256–128 |
| Salida | P05, P10, P50, P75, P90 y P95 para cada día |
| Corridas independientes | 30 semillas (42–71) |

## Resultados principales

La comparación pareada GLM–MLP utiliza 65.220 observaciones comunes y 819 rutas. Las claves se verifican por ruta, fecha, ventana y horizonte, y los valores reales coinciden entre modelos.

| Estrategia | MAE | RMSE | MASE global |
|---|---:|---:|---:|
| GLM Poisson por ruta | **65,34** | **153,50** | **0,989** |
| MLP individual: media de 30 semillas | 79,38 | 188,37 | 1,201 ± 0,047 |
| MLP ensamble de 30 semillas | 76,26 | 181,44 | 1,154 |

El MLP ensamble reduce el error respecto al promedio de las corridas individuales. El GLM presenta menor error puntual agregado en esta evaluación. El ensamble obtiene coberturas empíricas de 82,99 % para P10–P90 y 90,55 % para P05–P95, con intervalos más amplios que los del GLM.

## Organización de artefactos

- `configs/mlp.yaml`: configuración del experimento final.
- `configs/mlp_demo.yaml`: configuración reducida para comprobar el flujo de ejecución.
- `src/mlp/`: arquitectura, datos, entrenamiento, comparación, ensamble, métricas y generación de figuras.
- `models/mlp/`: checkpoints y preprocesadores de las 30 semillas.
- `results/mlp/`: métricas globales y desagregadas, pronósticos por semilla, ensamble, comparación GLM–MLP y MASE.
- `figures/mlp/`: arquitectura, curvas de aprendizaje, variabilidad, error por horizonte y ejemplos de pronóstico.
- `docs/MLP_REZAGOS_METODOLOGIA.md`: desarrollo metodológico, formulación matemática, resultados e interpretación.
- `README_MLP.md`: instrucciones de ejecución y reproducibilidad.

## Diseño temporal y control de información

Cada ejemplo usa 56 días históricos y pronostica directamente los 30 días siguientes. Las ventanas se asignan según el intervalo completo del objetivo, sin cruzar bloques temporales. Los huecos históricos se conservan con indicadores de ausencia; se descartan ventanas cuyo objetivo futuro no tenga registro de origen. El preprocesamiento se ajusta exclusivamente con entrenamiento.

## Ejecución

Desde la raíz del repositorio, instalar dependencias y ejecutar las pruebas:

```bash
python -m pip install -r modulo1_demanda/requirements_mlp.txt
python -m unittest modulo1_demanda.tests.test_mlp_particiones modulo1_demanda.tests.test_mlp_preprocesamiento_evaluacion modulo1_demanda.tests.test_mlp_mase -v
```

Para regenerar los artefactos de evaluación:

```bash
python -m modulo1_demanda.src.mlp.comparar_mlp_glm --mlp-results-dir modulo1_demanda/results/mlp
python -m modulo1_demanda.src.mlp.consolidar_ensamble
python -m modulo1_demanda.src.mlp.generar_figuras_resultados
python -m modulo1_demanda.src.mlp.recalcular_mase
```

La configuración de demostración se ejecuta con:

```bash
python -m modulo1_demanda.src.mlp.train --config modulo1_demanda/configs/mlp_demo.yaml
```

La siguiente etapa de modelamiento avanzado del Módulo 1 es DeepAR.
