EVALUACION DEL ENSAMBLE MLP (30 SEMILLAS) FRENTE AL GLM

Procedimiento:
- Se leyeron los 30 archivos pronosticos_semillas/semilla_42.csv ... semilla_71.csv.
- Se validaron las claves ruta_id, fecha, ventana_test y horizonte, la unicidad y la coincidencia de valores reales.
- La muestra comun contiene 65.220 observaciones de 819 rutas.
- Para cada observacion y cada cuantil (p05, p10, p50, p75, p90, p95), se calculo el promedio aritmetico entre las 30 semillas.
- Las metricas se calcularon con las mismas definiciones de modulo1_demanda/src/evaluation.py.
- El GLM se compara sobre exactamente las mismas 65.220 observaciones.

Importante:
Este procedimiento es un ensamble por promedio de cuantiles. No debe confundirse con una mezcla probabilistica obtenida promediando las funciones de distribucion de las 30 redes. Las salidas son resultados derivados, exportados fuera del proyecto original; no se modifico ningun archivo del proyecto ni checkpoint.

Archivos:
- pronosticos_ensamble_mlp_30_semillas.csv: observaciones comunes, valor real, cuantiles del ensamble y cuantiles GLM.
- metricas_globales_ensamble.csv: metricas globales de la media de metricas individuales, ensamble y GLM.
- metricas_por_ventana_y_horizonte.csv: comparacion por ventana y por tramo del horizonte.
- metricas_por_ruta_ensamble_vs_glm.csv: MAE/RMSE por ruta para ensamble y GLM.
- metricas_individuales_30_semillas.csv: metricas de cada semilla sobre la muestra comun.
- auditoria_archivos_semillas.csv: recuento de filas y rutas por archivo.
- resumen_auditoria_y_diferencias.json: resumen numerico y auditoria.
