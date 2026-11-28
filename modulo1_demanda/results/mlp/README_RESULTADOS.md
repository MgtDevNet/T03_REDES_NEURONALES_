# Resultados del MLP global con rezagos

- `metricas_semillas.csv`: métricas globales de cada una de las 30 semillas.
- `metricas_resumen.csv` y `metricas_30_semillas_media_sd_min_max.csv`: media, desviación estándar, mínimo, máximo y semilla correspondiente.
- `metricas_por_ruta.csv`, `metricas_por_ventana.csv`, `metricas_por_horizonte.csv` y `metricas_por_bloque_horizonte.csv`: resultados desagregados.
- `historial_entrenamiento.csv`: pérdida de entrenamiento y validación por época.
- `pronosticos_semillas/`: pronósticos completos de cada semilla en las tres ventanas.
- `comparacion_pareada_semillas.csv`, `comparacion_resumen.csv`, `comparacion_por_segmento.csv`, `muestra_comparacion.csv` y `claves_comunes_comparacion.csv`: auditoría y comparación pareada con GLM.
- `comparacion_final_glm_mlp.csv`: cuadro sintético de MAE/RMSE sobre las 65.220 observaciones comunes.
- `pronosticos_30d_mlp_ensamble.csv`: pronósticos del ensamble para las tres ventanas de prueba.
- `ensamble/`: artefactos de la combinación de 30 semillas frente al GLM; se regeneran con `python -m modulo1_demanda.src.mlp.consolidar_ensamble`.
- `mase_global_modelos_semillas.csv`: MASE global del GLM, del ensamble y de cada semilla MLP, sobre las 65.220 observaciones comunes.
- `mase_por_ruta_modelos.csv`: MASE por ruta, con denominador estacional calculado por ruta sobre entrenamiento.

El denominador estacional global `lag_7` es 66,092829 pasajeros. El MASE global es 0,989 para GLM, 1,201 ± 0,047 como promedio de las 30 semillas MLP y 1,154 para el ensamble. El promedio macro por ruta es 0,898 para GLM, 0,959 para el ensamble MLP y 0,998 para la media de las 30 semillas individuales.

Las figuras principales se regeneran con `python -m modulo1_demanda.src.mlp.generar_figuras_resultados`.

La metodología, formulación matemática, resultados e interpretación se desarrollan en `modulo1_demanda/docs/MLP_REZAGOS_METODOLOGIA.md`.
