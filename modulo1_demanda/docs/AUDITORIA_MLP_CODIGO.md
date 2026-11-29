# Auditoría técnica del MLP global con rezagos

**Alcance revisado:** `modulo1_demanda/src/mlp/`, funciones temporales compartidas en `src/features.py`, métricas en `src/evaluation.py`, configuración YAML, pruebas unitarias, checkpoints, CSV de resultados y notebooks 01–05 para entender la secuencia metodológica. La carpeta `app/` no se modificó.

## Resumen de cambios

1. Se sustituyó el contenido de `notebooks/05_mlp_rezagos.ipynb` por un notebook metodológico completo: resolución robusta de rutas, configuración final, carga de particiones, controles temporales, preprocesamiento train-only, inspección de arquitectura, entrenamiento opcional y consulta de resultados de entrenamiento.
2. Se creó `notebooks/06_evaluacion_y_cierre_mlp.ipynb` para separar la evaluación y el cierre: comparación MLP–GLM pareada, métricas por ventana y horizonte, cuantiles, cobertura, anchura, MASE, resultados por ruta, figuras y conclusiones.
3. Se mejoró la legibilidad de `src/mlp/model.py` y se añadieron validaciones de dimensiones, cuantiles, capas y dropout. Se conservaron los nombres internos (`route_embedding`, `body`, `head`) para mantener la compatibilidad con los checkpoints existentes.
4. `src/mlp/train.py` ahora busca el YAML desde el directorio actual, la raíz del repositorio o el directorio del módulo, y valida parámetros esenciales antes de iniciar el entrenamiento.
5. `src/mlp/comparar_mlp_glm.py` y `src/mlp/diagnosticar_ventanas_test.py` resuelven también las rutas de configuración y entrada respecto del repositorio, reduciendo su dependencia del directorio desde el que se invocan.
6. Se ajustaron las rutas de lectura de datos/importación de código en los notebooks 01–04, conservando su contenido metodológico; se actualizó `README_MLP.md` y se precisó en la metodología que el MLP no usa explícitamente covariables futuras de calendario, a diferencia del GLM.

## Verificaciones realizadas

- Los 24 archivos Python del Módulo 1 se analizaron sintácticamente: no se detectaron errores de sintaxis.
- Se validó la estructura JSON/Notebook de los seis notebooks, se añadieron identificadores de celda donde faltaban y se compiló el código de todas sus celdas: no se detectaron errores sintácticos. Las celdas de rutas modificadas en 01–04 se probaron desde `modulo1_demanda/notebooks`.
- El notebook 06 se ejecutó de principio a fin contra los CSV y figuras guardados; las tablas, comparaciones y seis gráficos se generaron y quedaron guardados como salidas del notebook.
- Las nueve pruebas unitarias del MLP pasan: particiones temporales, tratamiento de huecos, preprocesamiento train-only, inversión del objetivo, orden de cuantiles y métricas probabilísticas/MASE.
- La arquitectura con `window_size=56`, cuatro variables históricas, una variable estática, 844 embeddings, tres capas 512–256–128 y seis cuantiles tiene **324.852 parámetros entrenables**. Una pasada de prueba devuelve forma `(2, 6, 30)` y cuantiles ordenados.
- La tabla `rutas.csv` tiene 848 rutas únicas y ningún `ruta_id` duplicado.
- Se encontraron 30 archivos de pronósticos, semillas 42–71. Cada archivo contiene 65.220 filas y 819 rutas; las claves y valores reales coinciden entre semillas.
- La intersección MLP–GLM tiene 65.220 observaciones y 819 rutas. No se encontraron claves MLP sin contraparte GLM ni claves duplicadas en el archivo GLM.
- No se detectaron pronósticos negativos ni cruces de cuantiles en los 30 archivos de semillas.
- Los resultados CSV son coherentes con el resumen metodológico: GLM MAE 65,34 / RMSE 153,50; media de semillas MLP MAE 79,38 / RMSE 188,37; ensamble MLP MAE 76,26 / RMSE 181,44. El denominador MASE global guardado es 66,092829.

## Aspectos que requieren ejecución en el equipo del proyecto

No fue posible ejecutar aquí la lectura del Parquet ni repetir el entrenamiento desde cero porque el entorno de auditoría no tiene instalados `polars` ni `pyarrow` y no tiene acceso al índice de paquetes para instalarlos. Por tanto, las pruebas permiten verificar lógica de particiones, preprocesamiento, métricas y red, y los artefactos guardados permiten auditar la consistencia del resultado; no equivalen a una ejecución integral fresca sobre `series_diarias.parquet`.

Para completar esa comprobación en el equipo local, instale `modulo1_demanda/requirements_mlp.txt`, ejecute las pruebas del README y abra los notebooks 05 y 06. En el notebook 05, la celda de reentrenamiento permanece desactivada por defecto para no sobrescribir los 30 checkpoints y CSV existentes.

## Observaciones metodológicas

- La partición final que usa el MLP no es la partición preliminar descrita en la tabla de recomendaciones del EDA. Se documenta el cambio: se incorporó enero–julio de 2025 al entrenamiento, agosto–septiembre de 2025 a validación y se mantuvieron las tres ventanas de prueba usadas en el notebook 04.
- El MLP no incluye variables futuras de calendario explícitas. La comparación con el GLM es pareada en observaciones y valores reales, pero no iguala la riqueza del conjunto de predictores.
- La prueba usa tres orígenes fijos; no es una evaluación rodante diaria exhaustiva.
- El promedio de cuantiles de las semillas es un ensamble operativo de cuantiles, no una mezcla exacta de distribuciones.

La carpeta `app/` se mantuvo intacta durante esta revisión.
