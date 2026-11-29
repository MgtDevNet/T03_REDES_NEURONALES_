# Optimización de hiperparámetros de DeepAR

## Objetivo

La búsqueda utiliza Optuna con el sampler TPE. Su función objetivo minimiza el
promedio simple del Pinball Loss de los cuantiles configurados, calculado con
pronósticos autoregresivos sobre la partición de validación. El tamaño de lote de
validación y el número de trayectorias Monte Carlo se mantienen fijos entre ensayos
para reducir variación artificial al comparar configuraciones. Cada trayectoria
simula sus propios valores pasados, de la misma forma que el pronóstico final.

La NLL binomial negativa con *teacher forcing* se conserva para entrenar y para
seleccionar la época mediante parada temprana. Por tanto, cada ensayo se entrena
con el procedimiento de DeepAR existente y su configuración se compara mediante
el Pinball Loss autoregresivo.

La partición de prueba no se utiliza para entrenar, seleccionar ni puntuar
ensayos. Se reserva para la evaluación final de la configuración seleccionada.

## Espacio de búsqueda

Los extremos son inclusivos. Las variables declaradas como `int` admiten todos
los enteros del intervalo; las declaradas como `float` se muestrean de manera
continua. Las tasas de aprendizaje y regularización utilizan escala logarítmica.

| Hiperparámetro | Tipo | Rango |
|---|---|---:|
| `hidden_size` | Entero | 32–256 |
| `num_layers` | Entero | 1–3 |
| `embedding_dim` | Entero | 4–64 |
| `dropout` | Continuo | 0,00–0,40 |
| `learning_rate` | Continuo logarítmico | 0,00001–0,005 |
| `weight_decay` | Continuo logarítmico | 0,0000001–0,01 |
| `batch_size` | Entero | 64–512 |
| `window_size` | Entero | 28–112 |
| `gradient_clip` | Continuo | 0,5–5,0 |

El resto de la especificación —horizonte, variables, covariables calendario,
distribución, particiones temporales, épocas máximas, paciencia y semillas— se
mantiene según la configuración base `deepar.yaml`, salvo la semilla de búsqueda
y el número de trayectorias de validación indicados en el YAML de optimización.

## Ejecución

Desde la raíz del repositorio:

```bash
python -m pip install -r modulo1_demanda/requirements_deepar.txt
python -m modulo1_demanda.src.deepar.optimizar --config modulo1_demanda/configs/deepar_optimizacion.yaml
```

La configuración inicial solicita 40 ensayos TPE y utiliza 12 ensayos de inicio.
Se pueden agregar ensayos con:

```bash
python -m modulo1_demanda.src.deepar.optimizar --config modulo1_demanda/configs/deepar_optimizacion.yaml --n-trials 20
```

La base SQLite conserva el estudio. Al volver a ejecutar el mismo nombre de
estudio se agregan ensayos; `--n-trials` representa el número de ensayos nuevos,
no el total acumulado.

## Artefactos

La búsqueda escribe en `modulo1_demanda/results/deepar/optimizacion/`:

- `optuna_deepar.db`: estudio persistente, útil para continuar la búsqueda.
- `historial_optuna.csv`: parámetros, valor objetivo y métricas de cada ensayo.
- `mejores_ensayos.csv`: hasta los diez ensayos completos mejor puntuados.
- `mejores_hiperparametros.yaml` y `.json`: parámetros y métricas de la mejor prueba.

También genera `modulo1_demanda/configs/deepar_optimizado.yaml`, listo para
entrenar el modelo definitivo. Sus directorios de salida son independientes:
`models/deepar_optimizado`, `results/deepar_optimizado` y
`figures/deepar_optimizado`; los resultados originales de DeepAR no se
sobrescriben.

## Interpretación

TPE no evalúa todas las combinaciones posibles de forma exhaustiva. Propone
ensayos adaptativos dentro de los intervalos definidos y aprende de los
resultados anteriores. Por tanto, 40 ensayos son una búsqueda inicial, no una
garantía matemática de haber encontrado el óptimo global. Después de la
búsqueda, conviene repetir la mejor configuración con varias semillas y
compararla en la evaluación final común con GLM y MLP.
