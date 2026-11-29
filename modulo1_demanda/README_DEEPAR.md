# DeepAR global — instalación, entrenamiento y evaluación

DeepAR es la segunda arquitectura neuronal secuencial del Módulo 1. Se implementa con PyTorch nativo: encoder LSTM, decoder autoregresivo LSTMCell y distribución binomial negativa para `pasajeros_origen`.

## 1. Instalar dependencias

Desde la raíz del repositorio:

```bash
python -m pip install -r modulo1_demanda/requirements_deepar.txt
```

El archivo reutiliza las dependencias del MLP, incluido PyTorch, Polars y PyArrow para leer el Parquet procesado.

## 2. Ejecutar prueba técnica

Primero comprueba que la carga de datos, las particiones, el entrenamiento, el muestreo y la exportación funcionan con cinco rutas, una semilla y tres épocas:

```bash
python -m unittest modulo1_demanda.tests.test_deepar -v
python -m modulo1_demanda.src.deepar.train --config modulo1_demanda/configs/deepar_demo.yaml
```

Los artefactos de demostración se escriben en `models/deepar_demo/` y `results/deepar_demo/`.

## 3. Entrenamiento final

Cuando la prueba técnica termine correctamente, ejecuta el experimento definitivo:

```bash
python -m modulo1_demanda.src.deepar.train --config modulo1_demanda/configs/deepar.yaml
```

La configuración final entrena 30 semillas (42–71), con ventana histórica de 56 días y horizonte de 30 días. El dispositivo es `auto`: usa CUDA si PyTorch la detecta; en caso contrario, CPU. El entrenamiento final puede ser largo por el número de ventanas, épocas y semillas. No se inicia automáticamente al importar el módulo.

## 4. Salidas

- `models/deepar/`: `deepar_semilla_42.pt` a `deepar_semilla_71.pt`, `metadata.json` y `preprocesador.json`.
- `results/deepar/pronosticos_semillas/`: un CSV por semilla.
- `results/deepar/pronosticos_ensamble_deepar_30_semillas.csv`: cuantiles promedio de las 30 semillas.
- `results/deepar/metricas_semillas.csv` y `metricas_resumen_30_semillas.csv`.
- `results/deepar/metricas_globales_ensamble.csv`, métricas por ventana/horizonte/ruta y tablas MASE.
- `figures/deepar/curvas_entrenamiento.png`.

## 5. Comparación con MLP y GLM

Después del entrenamiento final, genera la comparación pareada con:

```bash
python -m modulo1_demanda.src.deepar.comparar_deepar_glm_mlp
```

El script usa el ensamble DeepAR y `results/mlp/ensamble/pronosticos_ensamble_mlp_30_semillas.csv`. Antes de comparar valida que coincidan exactamente ruta, fecha, ventana, horizonte y valor real. Escribe resultados globales, por ventana, por horizonte, por ventana-horizonte y por ruta en `results/deepar/`. También calcula métricas probabilísticas y MASE con el denominador train-only `lag_7` compartido.

## 6. Reproducibilidad y metodología

La partición temporal se comparte con el MLP. DeepAR usa la binomial negativa con teacher forcing para entrenar y muestreo recursivo para evaluar. Las covariables de calendario futuras se conocen al origen y se derivan de `data/processed/calendario_diario.csv`. El MASE se calcula con el mismo denominador estacional `lag_7` train-only del MLP/GLM.

La especificación matemática, los predictores, el tratamiento probabilístico, el diseño temporal y las limitaciones se documentan en `docs/DEEPAR_METODOLOGIA.md`. El notebook `08_evaluacion_deepar.ipynb` incluye la evaluación y la comparación pareada final.


La ejecución también calcula métricas de validación autoregresiva (sin teacher forcing), con `validation_num_samples` trayectorias por ventana. Se guardan en `results/deepar/metricas_validacion_autoregresiva_semillas.csv`; la parada temprana sigue basada en NLL de validación con teacher forcing.

## 7. Optimización de hiperparámetros

Instala Optuna junto con las dependencias anteriores (ya está declarado en
`requirements_deepar.txt`) y ejecuta desde la raíz del repositorio:

```bash
python -m modulo1_demanda.src.deepar.optimizar --config modulo1_demanda/configs/deepar_optimizacion.yaml
```

La búsqueda usa TPE y minimiza el promedio del Pinball Loss de los cuantiles en
validación autoregresiva. Los rangos enteros y continuos están declarados en
`configs/deepar_optimizacion.yaml`. El estudio persiste en SQLite y puede
continuarse ejecutando el mismo comando; `--n-trials 20` agrega 20 ensayos más.

Los resultados quedan en `results/deepar/optimizacion/`. La mejor configuración
se escribe en `configs/deepar_optimizado.yaml`, con directorios de salida
separados de los resultados originales. Para entrenarla después de revisar la
búsqueda:

```bash
python -m modulo1_demanda.src.deepar.train --config modulo1_demanda/configs/deepar_optimizado.yaml
```

La búsqueda usa train y validación; no evalúa la partición test. TPE es una
búsqueda adaptativa en los rangos, no una enumeración exhaustiva de todas las
combinaciones posibles. Consulta `docs/DEEPAR_OPTIMIZACION.md` para los detalles.
